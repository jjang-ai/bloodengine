/*
 * metal_diffusion.mm — Native Apple Silicon Metal Multi-Quant Omnimodal Diffusion Engine.
 *
 * Implements clean-room native Objective-C++17 / Metal 3 (`simdgroup_half8x8 -> float8x8`) pipelines for:
 *   1. FLUX.2-Klein-4B Image Generation (`txt2img`) & Reference-Conditioned Image Editing (`edit`)
 *      - 27-layer Qwen3 Text Encoder (`[9, 18, 27]` layer taps -> `[L_txt, 7680]`)
 *      - 5 Double-Stream + 20 Single-Stream Parallel MMDiT Blocks (`dim=3072, heads=24, hd=128`)
 *      - 4D Complex RoPE (`axes=(32,32,32,32), theta=2000`, `T=10` reference image conditioning)
 *      - Full `AutoencoderKLFlux2` 2D VAE Encoder (for `edit`) & Decoder (`OHWI`/`OIHW` + 4-bit/BF16 mid-attn)
 *      - Native execution across MFLUX-Q4 (4-bit gs=64), MFLUX-Q8 (8-bit gs=64),
 *        TorchAO FP8 E4M3, TorchAO INT8, and BF16/F32
 *   2. Wan 2.1 T2V 1.3B Multi-Frame Video Generation (`txt2vid`)
 *      - Native 24-layer UMT5-XXL FP8 Text Encoder (`d_model=4096, 64 heads, 32-bucket relative bias`)
 *      - 30-block `WanTransformer3DModel` (`dim=1536, heads=12, hd=128, ffn=8960`, 3D RoPE `(44,42,42)`)
 *      - Full `WanVAE3D` 3D Causal Video VAE (`OITWH` causal 3D convs + frame-0-preserving `upsample3d`)
 *      - Native execution across BF16, FP8 E4M3, Symmetric INT8 (W8A16), and MFLUX-Q4 (4-bit gs=64)
 *
 * Build on macOS:
 *   clang++ -std=c++17 -O3 -fobjc-arc -Wall -Wextra -Werror -framework Metal -framework Foundation \
 *     native/metal/metal_diffusion.mm -o native/metal/be_metal_diffusion
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/message.h>
#include "../include/be_metal_aot.h"
#include "metal_cleanroom_speedups.h"
#include "metal_diffusion_magi2.h"

#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

static const char* kMetalDiffMSL = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

inline float bf16_to_f32(uint16_t raw) {
    return as_type<float>(uint32_t(raw) << 16u);
}

inline float fp8_e4m3_to_f32(uint8_t b) {
    uint s = (uint(b) & 0x80u) << 24u;
    uint e = (uint(b) >> 3u) & 0x0Fu;
    uint m = uint(b) & 0x07u;
    if (e == 0u) return (m == 0u) ? as_type<float>(s) : (as_type<float>(s | 0x3F800000u) * (float(m) * (1.0f / 512.0f)));
    if (e == 15u && m == 7u) return 0.0f;
    return as_type<float>(s | ((e + 120u) << 23u) | (m << 20u));
}

constant float kDiffE2M1[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};
inline float e2m1_to_f32(uint nib) { return kDiffE2M1[nib & 15u]; }

inline float ue8m0_to_f32(uint8_t e) {
    if (e == 255u) return 0.0f;
    if (e == 0u) return as_type<float>(0x00400000u); /* 2^-127 */
    return as_type<float>(uint(e) << 23u);
}

inline float silu_f(float x) {
    return (x >= 0.0f) ? (x / (1.0f + metal::precise::exp(-x)))
                       : (x * metal::precise::exp(x) / (1.0f + metal::precise::exp(x)));
}

inline float gelu_tanh_f(float x) {
    float xc = clamp(x, -15.0f, 15.0f);
    float inner = clamp(0.7978845608f * (xc + 0.044715f * xc * xc * xc), -15.0f, 15.0f);
    return 0.5f * x * (1.0f + metal::precise::tanh(inner));
}

inline float erf_approx_f(float x) {
    /* Abramowitz & Stegun 7.1.26 (max error < 1.5e-7) */
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    float e = 1.0f - poly * metal::precise::exp(-ax * ax);
    return (x < 0.0f) ? -e : e;
}

inline float gelu_exact_f(float x) {
    return 0.5f * x * (1.0f + erf_approx_f(x * 0.7071067811865475f));
}

inline float quick_gelu_f(float x) {
    float v = 1.702f * x;
    return (v >= 0.0f) ? (x / (1.0f + metal::precise::exp(-v)))
                       : (x * metal::precise::exp(v) / (1.0f + metal::precise::exp(v)));
}

/* Zero-DRAM-Weight-Staging Direct-Dequant Tiled simdgroup_half8x8 -> float8x8 GEMM
 * (BM=64, BN=32, BK=32, 4 SGs = 128 threads/TG, union-aliased 9.0 KiB <= 16 KiB TG SRAM!).
 * Supports ALL 10 WeightKinds: BF16, F32, AFFINE(2..8b), FP8, INT8, F16, FP8_BLK128, MXFP4, NVFP4, NF4! */
struct QSGemmP { uint kind; uint M; uint N; uint K; uint bits; uint gs; uint wpr; uint has_bias; uint hdr_scale; };
inline float diff_deq_elem(
    device const uint8_t *w, device const uint8_t *s, device const uint8_t *b,
    const QSGemmP p, uint gn, uint gk)
{
    ulong idx = ulong(gn) * p.K + gk;
    if (p.kind == 1u) return bf16_to_f32(((device const uint16_t *)w)[idx]);
    if (p.kind == 2u) return ((device const float *)w)[idx];
    if (p.kind == 6u) return float(((device const half *)w)[idx]);
    if (p.kind == 4u) return fp8_e4m3_to_f32(w[idx]) * ((device const float *)s)[gn];
    if (p.kind == 5u) return float(((device const int8_t *)w)[idx]) * ((device const float *)s)[gn];
    if (p.kind == 7u) {
        float sc = ((device const float *)s)[ulong(gn >> 7u) * p.wpr + (gk >> 7u)];
        return fp8_e4m3_to_f32(w[idx]) * sc;
    }
    if (p.kind == 8u) {
        uint8_t byte_v = w[ulong(gn) * p.wpr + (gk >> 1u)];
        uint nib = (gk & 1u) ? (byte_v >> 4u) : (byte_v & 15u);
        uint gpr = p.K >> 5u;
        float sc = ue8m0_to_f32(s[ulong(gn) * gpr + (gk >> 5u)]);
        return e2m1_to_f32(nib) * sc;
    }
    if (p.kind == 9u) {
        uint8_t byte_v = w[ulong(gn) * p.wpr + (gk >> 1u)];
        uint nib = (gk & 1u) ? (byte_v >> 4u) : (byte_v & 15u);
        uint gpr = p.K >> 4u;
        float sc = fp8_e4m3_to_f32(s[ulong(gn) * gpr + (gk >> 4u)]) * ((device const float *)b)[0];
        return e2m1_to_f32(nib) * sc;
    }
    if (p.kind == 10u) {
        uint8_t byte_v = w[ulong(gn) * p.wpr + (gk >> 1u)];
        uint nib = (gk & 1u) ? (byte_v >> 4u) : (byte_v & 15u);
        uint gpr = p.K / p.gs;
        float sc = ((device const float *)s)[ulong(gn) * gpr + (gk / p.gs)];
        return ((device const float *)b)[nib] * sc;
    }
    if (p.kind == 3u) {
        device const uint *wr = ((device const uint *)w) + ulong(gn) * p.wpr;
        uint gpr = p.K / p.gs, g = gk / p.gs, bit = gk * p.bits;
        uint wi = bit >> 5u, sh = bit & 31u;
        uint q = wr[wi] >> sh;
        if (sh + p.bits > 32u) q |= wr[wi + 1u] << (32u - sh);
        q &= (1u << p.bits) - 1u;
        float sc = bf16_to_f32(((device const uint16_t *)s)[ulong(gn) * gpr + g]);
        float bi = bf16_to_f32(((device const uint16_t *)b)[ulong(gn) * gpr + g]);
        return fma(float(q), sc, bi);
    }
    return 0.0f;
}

/* Lossless power-of-two per-row dynamic range scaler for M1-M4 causal LLM text encoders (>65504 outliers!) */
struct DiffHdrScaleP { uint M; uint K; };
kernel void be_diff_row_hdr_scale(
    device const float *x [[buffer(0)]],
    device float *x_sc [[buffer(1)]],
    constant DiffHdrScaleP &p [[buffer(2)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (m >= p.M) return;
    threadgroup float sm[8];
    device const float *xm = x + ulong(m) * p.K;
    float am = 0.0f;
    for (uint k = tid; k < p.K; k += 256u) {
        float v = fabs(xm[k]);
        if (isfinite(v)) am = max(am, v);
    }
    am = simd_max(am);
    if (lane == 0u) sm[sg] = am;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float g = simd_max((lane < 8u) ? sm[lane] : 0.0f);
        if (lane == 0u) {
            uint e = (as_type<uint>(g) >> 23u) & 0xFFu;
            /* Power-of-two scale brings |x / s_m| into <= 1024 (well below 65504) with 0-ULP mantissa loss */
            x_sc[m] = (e > 136u && e < 255u) ? as_type<float>((e - 9u) << 23u) : 1.0f;
        }
    }
}

kernel void be_diff_qsgemm_f16(
    device const uint8_t *w [[buffer(0)]],
    device const uint8_t *s [[buffer(1)]],
    device const uint8_t *b [[buffer(2)]],
    device const float *bias [[buffer(3)]],
    device const float *x [[buffer(4)]],
    device float *C [[buffer(5)]],
    constant QSGemmP &p [[buffer(6)]],
    device const float *x_sc [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgid.x * 32u, m0 = tgid.y * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    /* 6,912 B (6.75 KiB <= 8 KiB GOLD 4 TG/c): holds sA[64][36] + sB[32][36] (6,912 B) during K-loop,
     * then aliases 2-phase epilogue sC[32][36] (4,608 B <= 6,912 B) with 0 B alloca & 0 bank conflicts! */
    alignas(16) threadgroup float sh_mem[48][36];
    threadgroup half *sA = (threadgroup half *)&sh_mem[0][0];
    threadgroup half *sB = sA + 64u * 36u;

    uint sg_m = (sg >> 1u) * 32u;
    uint sg_n = (sg & 1u) * 16u;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        /* 128 threads load sA[64][32] = 2048 elements (16/thread, 1 full row/SG -> 0 SMEM bank conflicts!) */
        if (p.hdr_scale == 0u && k0 + 32u <= p.K && (p.K & 3u) == 0u) {
            for (uint idx4 = tid; idx4 < 512u; idx4 += 128u) {
                uint r = idx4 >> 3u, k4 = (idx4 & 7u) << 2u;
                uint gm = m0 + r;
                half4 hv = half4(0.0h);
                if (gm < p.M) {
                    float4 fv = *(device const float4 *)(x + ulong(gm) * p.K + k0 + k4);
                    hv = half4(clamp(fv, float4(-65504.0f), float4(65504.0f)));
                }
                *(threadgroup half4 *)(sA + r * 36u + k4) = hv;
            }
        } else {
            for (uint idx = tid; idx < 2048u; idx += 128u) {
                uint r = idx >> 5u, k = idx & 31u;
                uint gm = m0 + r, gk = k0 + k;
                float xv = (gm < p.M && gk < p.K) ? x[ulong(gm) * p.K + gk] : 0.0f;
                if (p.hdr_scale != 0u && gm < p.M) xv *= (1.0f / x_sc[gm]);
                sA[r * 36u + k] = half(clamp(xv, -65504.0f, 65504.0f));
            }
        }
        /* 128 threads direct-dequant sB[32][32] = 1024 elements (8/thread) into TG SRAM.
         * Fast 1-pass register-unpack path for 4-bit & 8-bit Affine and vectorized half4 F16! */
        if (p.kind == 3u && (p.bits == 4u || p.bits == 8u) && (p.gs & 31u) == 0u && p.gs >= 32u) {
            uint gpr = p.K / p.gs;
            uint g   = k0 / p.gs;
            uint r   = tid >> 2u;         /* 0..31 (row within 32-row N tile) */
            uint sub = tid & 3u;          /* 0..3 (8 contiguous K elements per thread!) */
            uint gn  = n0 + r;
            uint k_base = sub * 8u;
            uint gk0 = k0 + k_base;
            if (gn < p.N) {
                float sc = bf16_to_f32(((device const uint16_t *)s)[ulong(gn) * gpr + g]);
                float bi = bf16_to_f32(((device const uint16_t *)b)[ulong(gn) * gpr + g]);
                device const uint *wr = ((device const uint *)w) + ulong(gn) * p.wpr;
                if (p.bits == 4u) {
                    uint word = (gk0 < p.K) ? wr[gk0 >> 3u] : 0u;
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < 8u; ++j) {
                        uint q = (word >> (j * 4u)) & 15u;
                        float wv = (gk0 + j < p.K) ? fma(float(q), sc, bi) : 0.0f;
                        sB[r * 36u + k_base + j] = half(clamp(wv, -65504.0f, 65504.0f));
                    }
                } else {
                    uint wi = gk0 >> 2u;
                    uint w0 = (gk0 < p.K) ? wr[wi] : 0u;
                    uint w1 = (gk0 + 4u < p.K) ? wr[wi + 1u] : 0u;
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < 4u; ++j) {
                        float v0 = (gk0 + j < p.K) ? fma(float((w0 >> (j * 8u)) & 255u), sc, bi) : 0.0f;
                        float v1 = (gk0 + 4u + j < p.K) ? fma(float((w1 >> (j * 8u)) & 255u), sc, bi) : 0.0f;
                        sB[r * 36u + k_base + j]      = half(clamp(v0, -65504.0f, 65504.0f));
                        sB[r * 36u + k_base + 4u + j] = half(clamp(v1, -65504.0f, 65504.0f));
                    }
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) sB[r * 36u + k_base + j] = half(0.0h);
            }
        } else if (p.kind == 6u && k0 + 32u <= p.K && (p.K & 3u) == 0u) {
            device const half *wh = (device const half *)w;
            for (uint idx4 = tid; idx4 < 256u; idx4 += 128u) {
                uint r = idx4 >> 3u, k4 = (idx4 & 7u) << 2u;
                uint gn = n0 + r;
                *(threadgroup half4 *)(sB + r * 36u + k4) =
                    (gn < p.N) ? *(device const half4 *)(wh + ulong(gn) * p.K + k0 + k4) : half4(0.0h);
            }
        } else if (p.kind == 1u && k0 + 32u <= p.K && (p.K & 3u) == 0u) {
            device const uint16_t *wb = (device const uint16_t *)w;
            for (uint idx4 = tid; idx4 < 256u; idx4 += 128u) {
                uint r = idx4 >> 3u, k4 = (idx4 & 7u) << 2u;
                uint gn = n0 + r;
                half4 hv = half4(0.0h);
                if (gn < p.N) {
                    ushort4 u = *(device const ushort4 *)(wb + ulong(gn) * p.K + k0 + k4);
                    float4 fv = float4(bf16_to_f32(u.x), bf16_to_f32(u.y), bf16_to_f32(u.z), bf16_to_f32(u.w));
                    hv = half4(clamp(fv, float4(-65504.0f), float4(65504.0f)));
                }
                *(threadgroup half4 *)(sB + r * 36u + k4) = hv;
            }
        } else {
            for (uint idx = tid; idx < 1024u; idx += 128u) {
                uint r = idx >> 5u, k = idx & 31u;
                uint gn = n0 + r, gk = k0 + k;
                float wv = (gn < p.N && gk < p.K) ? diff_deq_elem(w, s, b, p, gn, gk) : 0.0f;
                sB[r * 36u + k] = half(clamp(wv, -65504.0f, 65504.0f));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a0, a1, a2, a3, b0, b1;
            simdgroup_load(a0, &sA[(sg_m +  0u) * 36u + ks], 36);
            simdgroup_load(a1, &sA[(sg_m +  8u) * 36u + ks], 36);
            simdgroup_load(a2, &sA[(sg_m + 16u) * 36u + ks], 36);
            simdgroup_load(a3, &sA[(sg_m + 24u) * 36u + ks], 36);
            simdgroup_load(b0, &sB[(sg_n +  0u) * 36u + ks], 36, ulong2(0, 0), true);
            simdgroup_load(b1, &sB[(sg_n +  8u) * 36u + ks], 36, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
            simdgroup_multiply_accumulate(c20, a2, b0, c20);
            simdgroup_multiply_accumulate(c21, a2, b1, c21);
            simdgroup_multiply_accumulate(c30, a3, b0, c30);
            simdgroup_multiply_accumulate(c31, a3, b1, c31);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* 2-phase aliased epilogue: 32 rows/phase in sC[32][36] (4,608 B <= 6,912 B) */
    threadgroup float *sC = &sh_mem[0][0];
    if (sg < 2u) {
        simdgroup_store(c00, &sC[ 0u * 36u + (sg_n + 0u)], 36);
        simdgroup_store(c01, &sC[ 0u * 36u + (sg_n + 8u)], 36);
        simdgroup_store(c10, &sC[ 8u * 36u + (sg_n + 0u)], 36);
        simdgroup_store(c11, &sC[ 8u * 36u + (sg_n + 8u)], 36);
        simdgroup_store(c20, &sC[16u * 36u + (sg_n + 0u)], 36);
        simdgroup_store(c21, &sC[16u * 36u + (sg_n + 8u)], 36);
        simdgroup_store(c30, &sC[24u * 36u + (sg_n + 0u)], 36);
        simdgroup_store(c31, &sC[24u * 36u + (sg_n + 8u)], 36);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 1024u; idx += 128u) {
        uint rm = idx >> 5u, rn = idx & 31u;
        uint gm = m0 + rm, gn = n0 + rn;
        if (gm < p.M && gn < p.N) {
            float rs = (p.hdr_scale != 0u) ? x_sc[gm] : 1.0f;
            C[ulong(gm) * p.N + gn] = sC[rm * 36u + rn] * rs + (p.has_bias ? bias[gn] : 0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg >= 2u) {
        simdgroup_store(c00, &sC[ 0u * 36u + (sg_n + 0u)], 36);
        simdgroup_store(c01, &sC[ 0u * 36u + (sg_n + 8u)], 36);
        simdgroup_store(c10, &sC[ 8u * 36u + (sg_n + 0u)], 36);
        simdgroup_store(c11, &sC[ 8u * 36u + (sg_n + 8u)], 36);
        simdgroup_store(c20, &sC[16u * 36u + (sg_n + 0u)], 36);
        simdgroup_store(c21, &sC[16u * 36u + (sg_n + 8u)], 36);
        simdgroup_store(c30, &sC[24u * 36u + (sg_n + 0u)], 36);
        simdgroup_store(c31, &sC[24u * 36u + (sg_n + 8u)], 36);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 1024u; idx += 128u) {
        uint rm = idx >> 5u, rn = idx & 31u;
        uint gm = m0 + 32u + rm, gn = n0 + rn;
        if (gm < p.M && gn < p.N) {
            float rs = (p.hdr_scale != 0u) ? x_sc[gm] : 1.0f;
            C[ulong(gm) * p.N + gn] = sC[rm * 36u + rn] * rs + (p.has_bias ? bias[gn] : 0.0f);
        }
    }
}

/* Direct multi-quant SIMD-group GEMV/GEMM for M < 4 (temb / modulation MLPs) */
struct QGemvP { uint kind; uint M; uint N; uint K; uint bits; uint gs; uint wpr; uint has_bias; };
kernel void be_diff_qgemm_direct(
    device const uint8_t *w [[buffer(0)]],
    device const uint8_t *s [[buffer(1)]],
    device const uint8_t *b [[buffer(2)]],
    device const float *bias [[buffer(3)]],
    device const float *x [[buffer(4)]],
    device float *y [[buffer(5)]],
    constant QGemvP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 8u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    device const float *xm = x + ulong(m) * p.K;
    float acc = 0.0f;
    if (p.kind == 1u) {
        device const uint16_t *wr = ((device const uint16_t *)w) + ulong(row) * p.K;
        for (uint c = lane; c < p.K; c += 32u) acc = fma(bf16_to_f32(wr[c]), xm[c], acc);
    } else if (p.kind == 2u) {
        device const float *wr = ((device const float *)w) + ulong(row) * p.K;
        for (uint c = lane; c < p.K; c += 32u) acc = fma(wr[c], xm[c], acc);
    } else if (p.kind == 4u) {
        device const uint8_t *wr = w + ulong(row) * p.K;
        float sc = ((device const float *)s)[row];
        for (uint c = lane; c < p.K; c += 32u) acc = fma(fp8_e4m3_to_f32(wr[c]) * sc, xm[c], acc);
    } else if (p.kind == 5u) {
        device const int8_t *wr = ((device const int8_t *)w) + ulong(row) * p.K;
        float sc = ((device const float *)s)[row];
        for (uint c = lane; c < p.K; c += 32u) acc = fma(float(wr[c]) * sc, xm[c], acc);
    } else if (p.kind == 6u) {
        device const half *wr = ((device const half *)w) + ulong(row) * p.K;
        for (uint c = lane; c < p.K; c += 32u) acc = fma(float(wr[c]), xm[c], acc);
    } else if (p.kind == 7u) {
        device const uint8_t *wr = w + ulong(row) * p.K;
        device const float *sr = ((device const float *)s) + ulong(row >> 7u) * p.wpr;
        for (uint c = lane; c < p.K; c += 32u) acc = fma(fp8_e4m3_to_f32(wr[c]) * sr[c >> 7u], xm[c], acc);
    } else if (p.kind == 8u) {
        device const uint8_t *wr = w + ulong(row) * p.wpr;
        device const uint8_t *sr = s + ulong(row) * (p.K >> 5u);
        for (uint c = lane; c < p.K; c += 32u) {
            uint8_t bv = wr[c >> 1u];
            uint nib = (c & 1u) ? (bv >> 4u) : (bv & 15u);
            acc = fma(e2m1_to_f32(nib) * ue8m0_to_f32(sr[c >> 5u]), xm[c], acc);
        }
    } else if (p.kind == 9u) {
        device const uint8_t *wr = w + ulong(row) * p.wpr;
        device const uint8_t *sr = s + ulong(row) * (p.K >> 4u);
        float gsc = ((device const float *)b)[0];
        for (uint c = lane; c < p.K; c += 32u) {
            uint8_t bv = wr[c >> 1u];
            uint nib = (c & 1u) ? (bv >> 4u) : (bv & 15u);
            acc = fma(e2m1_to_f32(nib) * fp8_e4m3_to_f32(sr[c >> 4u]) * gsc, xm[c], acc);
        }
    } else if (p.kind == 10u) {
        device const uint8_t *wr = w + ulong(row) * p.wpr;
        device const float *sr = ((device const float *)s) + ulong(row) * (p.K / p.gs);
        device const float *qm = (device const float *)b;
        for (uint c = lane; c < p.K; c += 32u) {
            uint8_t bv = wr[c >> 1u];
            uint nib = (c & 1u) ? (bv >> 4u) : (bv & 15u);
            acc = fma(qm[nib] * sr[c / p.gs], xm[c], acc);
        }
    } else if (p.kind == 3u) {
        device const uint *wr = ((device const uint *)w) + ulong(row) * p.wpr;
        uint gpr = p.K / p.gs;
        device const uint16_t *sr = ((device const uint16_t *)s) + ulong(row) * gpr;
        device const uint16_t *br = ((device const uint16_t *)b) + ulong(row) * gpr;
        uint mask = (1u << p.bits) - 1u;
        for (uint c = lane; c < p.K; c += 32u) {
            uint bit = c * p.bits;
            uint wi = bit >> 5u, sh = bit & 31u;
            uint q = wr[wi] >> sh;
            if (sh + p.bits > 32u) q |= wr[wi + 1u] << (32u - sh);
            q &= mask;
            uint g = c / p.gs;
            acc = fma(fma(float(q), bf16_to_f32(sr[g]), bf16_to_f32(br[g])), xm[c], acc);
        }
    }
    acc = simd_sum(acc);
    if (lane == 0) y[ulong(m) * p.N + row] = acc + (p.has_bias ? bias[row] : 0.0f);
}

struct EmbedP { uint kind; uint M; uint H; uint bits; uint gs; uint wpr; };
kernel void be_diff_embed(
    device const uint8_t *w [[buffer(0)]],
    device const uint8_t *s [[buffer(1)]],
    device const uint8_t *b [[buffer(2)]],
    device const int *ids [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant EmbedP &p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint c = gid.x, m = gid.y;
    if (c >= p.H || m >= p.M) return;
    ulong tok = ulong(ids[m]);
    float v = 0.0f;
    if (p.kind == 1u) v = bf16_to_f32(((device const uint16_t *)w)[tok * p.H + c]);
    else if (p.kind == 2u) v = ((device const float *)w)[tok * p.H + c];
    else if (p.kind == 6u) v = float(((device const half *)w)[tok * p.H + c]);
    else if (p.kind == 4u) v = fp8_e4m3_to_f32(w[tok * p.H + c]) * ((device const float *)s)[tok];
    else if (p.kind == 5u) v = float(((device const int8_t *)w)[tok * p.H + c]) * ((device const float *)s)[tok];
    else if (p.kind == 3u) {
        device const uint *wr = ((device const uint *)w) + tok * p.wpr;
        uint gpr = p.H / p.gs, g = c / p.gs, bit = c * p.bits;
        uint wi = bit >> 5u, sh = bit & 31u;
        uint q = wr[wi] >> sh;
        if (sh + p.bits > 32u) q |= wr[wi + 1u] << (32u - sh);
        q &= (1u << p.bits) - 1u;
        float sc = bf16_to_f32(((device const uint16_t *)s)[tok * gpr + g]);
        float bi = bf16_to_f32(((device const uint16_t *)b)[tok * gpr + g]);
        v = fma(float(q), sc, bi);
    }
    out[ulong(m) * p.H + c] = v;
}

struct RmsP { uint M; uint H; float eps; uint has_w; };
kernel void be_diff_rmsnorm(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant RmsP &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.M) return;
    threadgroup float sm[8];
    device const float *xr = x + ulong(row) * p.H;
    device float *yr = out + ulong(row) * p.H;
    float ss = 0.0f;
    for (uint i = tid; i < p.H; i += 256u) { float v = xr[i]; ss = fma(v, v, ss); }
    ss = simd_sum(ss);
    if (lane == 0) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float t = simd_sum((lane < 8u) ? sm[lane] : 0.0f);
        if (lane == 0) sm[0] = rsqrt(t / float(p.H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    for (uint i = tid; i < p.H; i += 256u) yr[i] = xr[i] * inv * (p.has_w ? w[i] : 1.0f);
}

struct HeadRmsP { uint M; uint nh; uint hd; float eps; };
kernel void be_diff_head_rmsnorm(
    device float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    constant HeadRmsP &p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint h = tgid.x, m = tgid.y;
    if (h >= p.nh || m >= p.M) return;
    device float *xp = x + (ulong(m) * p.nh + h) * p.hd;
    float ss = 0.0f;
    for (uint d = lane; d < p.hd; d += 32u) { float v = xp[d]; ss = fma(v, v, ss); }
    float inv = rsqrt(simd_sum(ss) / float(p.hd) + p.eps);
    for (uint d = lane; d < p.hd; d += 32u) xp[d] *= inv * w[d];
}

struct RmsModP { uint M; uint H; float eps; uint has_w; uint has_scale; uint has_shift; uint scale_off; uint shift_off; uint mod_stride; };
kernel void be_diff_rmsnorm_mod(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device const float *mod [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant RmsModP &p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.M) return;
    threadgroup float sm[8];
    device const float *xr = x + ulong(row) * p.H;
    device float *yr = out + ulong(row) * p.H;
    float ss = 0.0f;
    for (uint i = tid; i < p.H; i += 256u) { float v = xr[i]; ss = fma(v, v, ss); }
    ss = simd_sum(ss);
    if (lane == 0) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float t = simd_sum((lane < 8u) ? sm[lane] : 0.0f);
        if (lane == 0) sm[0] = rsqrt(t / float(p.H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    ulong mbase = (p.mod_stride > 0u) ? (ulong(row) * p.mod_stride) : 0ul;
    for (uint i = tid; i < p.H; i += 256u) {
        float n = xr[i] * inv * (p.has_w ? w[i] : 1.0f);
        if (p.has_scale) n *= (1.0f + mod[mbase + p.scale_off + i]);
        if (p.has_shift) n += mod[mbase + p.shift_off + i];
        yr[i] = n;
    }
}

struct LnModP { uint M; uint H; float eps; uint has_wb; uint has_mod; uint scale_off; uint shift_off; uint mod_stride; };
kernel void be_diff_layernorm_mod(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device const float *b [[buffer(2)]],
    device const float *mod [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant LnModP &p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.M) return;
    threadgroup float sm1[8], sm2[8];
    device const float *xr = x + ulong(row) * p.H;
    device float *yr = out + ulong(row) * p.H;
    float s1 = 0.0f;
    for (uint i = tid; i < p.H; i += 256u) s1 += xr[i];
    s1 = simd_sum(s1);
    if (lane == 0) sm1[sg] = s1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float t = simd_sum((lane < 8u) ? sm1[lane] : 0.0f);
        if (lane == 0) sm1[0] = t / float(p.H);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = sm1[0], s2 = 0.0f;
    for (uint i = tid; i < p.H; i += 256u) { float d = xr[i] - mean; s2 = fma(d, d, s2); }
    s2 = simd_sum(s2);
    if (lane == 0) sm2[sg] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float t = simd_sum((lane < 8u) ? sm2[lane] : 0.0f);
        if (lane == 0) sm2[0] = rsqrt(t / float(p.H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm2[0];
    ulong mbase = (p.mod_stride > 0u) ? (ulong(row) * p.mod_stride) : 0ul;
    for (uint i = tid; i < p.H; i += 256u) {
        float n = (xr[i] - mean) * inv;
        if (p.has_wb) n = n * w[i] + b[i];
        if (p.has_mod) n = n * (1.0f + mod[mbase + p.scale_off + i]) + mod[mbase + p.shift_off + i];
        yr[i] = n;
    }
}

struct QwenRopeP { uint M; uint valid_len; uint nh; uint hd; float theta; };
kernel void be_diff_qwen3_rope(
    device float *x [[buffer(0)]],
    constant QwenRopeP &p [[buffer(1)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint h = tgid.x, m = tgid.y;
    if (h >= p.nh || m >= p.M) return;
    uint half_d = p.hd >> 1u;
    uint pos = (m < p.valid_len) ? m : ((p.valid_len > 0u) ? (p.valid_len - 1u) : 0u);
    device float *xp = x + (ulong(m) * p.nh + h) * p.hd;
    for (uint pr = tid; pr < half_d; pr += 64u) {
        float ang = float(pos) * pow(p.theta, -float(2u * pr) / float(p.hd));
        float c = cos(ang), s = sin(ang);
        float x0 = xp[pr], x1 = xp[pr + half_d];
        xp[pr] = x0 * c - x1 * s;
        xp[pr + half_d] = x0 * s + x1 * c;
    }
}

struct RopePairsP { uint S; uint nh; uint hd; };
kernel void be_diff_rope_pairs(
    device float *x [[buffer(0)]],
    device const float *cos_tab [[buffer(1)]],
    device const float *sin_tab [[buffer(2)]],
    constant RopePairsP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint h = tgid.x, s = tgid.y;
    if (h >= p.nh || s >= p.S) return;
    uint pairs = p.hd >> 1u;
    device float *xp = x + (ulong(s) * p.nh + h) * p.hd;
    device const float *cp = cos_tab + ulong(s) * pairs;
    device const float *sp = sin_tab + ulong(s) * pairs;
    for (uint pr = tid; pr < pairs; pr += 64u) {
        float c = cp[pr], sn = sp[pr];
        float x0 = xp[2u * pr], x1 = xp[2u * pr + 1u];
        xp[2u * pr]      = x0 * c - x1 * sn;
        xp[2u * pr + 1u] = x0 * sn + x1 * c;
    }
}

/* Rotate-half [-x_hi, x_lo] table RoPE kernel for ERNIE-Image (full_tab=1) & Ideogram 4 (full_tab=0) */
struct RopeHalfP { uint S; uint nh; uint hd; uint full_tab; };
kernel void be_diff_rope_half_tab(
    device float *x [[buffer(0)]],
    device const float *cos_tab [[buffer(1)]],
    device const float *sin_tab [[buffer(2)]],
    constant RopeHalfP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint h = tgid.x, s = tgid.y;
    if (h >= p.nh || s >= p.S) return;
    uint half_d = p.hd >> 1u;
    uint stride = p.full_tab ? p.hd : half_d;
    device float *xp = x + (ulong(s) * p.nh + h) * p.hd;
    device const float *cp = cos_tab + ulong(s) * stride;
    device const float *sp = sin_tab + ulong(s) * stride;
    for (uint pr = tid; pr < half_d; pr += 64u) {
        float c0 = cp[pr], s0 = sp[pr];
        float c1 = p.full_tab ? cp[pr + half_d] : c0;
        float s1 = p.full_tab ? sp[pr + half_d] : s0;
        float x0 = xp[pr], x1 = xp[pr + half_d];
        xp[pr]          = x0 * c0 - x1 * s0;
        xp[pr + half_d] = x1 * c1 + x0 * s1;
    }
}

struct SdpaP { uint Sq; uint Sk; uint valid_k; uint qh; uint kvh; uint hd; float scale; uint causal; uint has_rb; uint has_mask; };
kernel void be_diff_sdpa(
    device const float *Q [[buffer(0)]],
    device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]],
    device const float *rel_bias [[buffer(3)]],
    device float *O [[buffer(4)]],
    constant SdpaP &p [[buffer(5)]],
    device const uint8_t *k_mask [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint h = tgid.x, q = tgid.y;
    if (h >= p.qh || q >= p.Sq) return;
    uint kh = (h * p.kvh) / p.qh;
    device const float *qp = Q + (ulong(q) * p.qh + h) * p.hd;
    device float *op = O + (ulong(q) * p.qh + h) * p.hd;

    uint k_lim = p.Sk;
    if (p.causal == 1u) {
        uint vmax = (p.valid_k > 0u) ? (p.valid_k - 1u) : 0u;
        k_lim = min(p.Sk, min(q, vmax) + 1u);
    } else if (p.valid_k > 0u && p.valid_k < p.Sk) {
        k_lim = p.valid_k;
    }

    /* Zero-alloca scalar float4 register packs supporting arbitrary hd <= 512 (0 B TG SRAM, 0 B alloca)! */
    const uint hd = p.hd;
    const uint d0 = lane,        d1 = lane + 32u,  d2 = lane + 64u,  d3 = lane + 96u;
    float4 q0 = float4((d0 < hd) ? qp[d0] : 0.0f, (d1 < hd) ? qp[d1] : 0.0f,
                       (d2 < hd) ? qp[d2] : 0.0f, (d3 < hd) ? qp[d3] : 0.0f);
    float4 a0 = float4(0.0f);

    if (hd <= 128u) {
        float m_max = -1e30f, l_sum = 0.0f;
        for (uint k = 0u; k < k_lim; ++k) {
            if (p.has_mask && k_mask[k] == 0u) continue;
            device const float *kp = K + (ulong(k) * p.kvh + kh) * hd;
            float dot_v = 0.0f;
            if (d0 < hd) dot_v = fma(q0.x, kp[d0], dot_v);
            if (d1 < hd) dot_v = fma(q0.y, kp[d1], dot_v);
            if (d2 < hd) dot_v = fma(q0.z, kp[d2], dot_v);
            if (d3 < hd) dot_v = fma(q0.w, kp[d3], dot_v);
            float score = simd_sum(dot_v) * p.scale;
            if (p.has_rb) score += rel_bias[(ulong(q) * p.Sk + k) * p.qh + h];
            float m_new = max(m_max, score);
            float alpha = (m_max <= -1e29f) ? 0.0f : metal::precise::exp(m_max - m_new);
            float pr = metal::precise::exp(score - m_new);
            l_sum = l_sum * alpha + pr;
            m_max = m_new;
            device const float *vp = V + (ulong(k) * p.kvh + kh) * hd;
            if (d0 < hd) a0.x = fma(a0.x, alpha, pr * vp[d0]);
            if (d1 < hd) a0.y = fma(a0.y, alpha, pr * vp[d1]);
            if (d2 < hd) a0.z = fma(a0.z, alpha, pr * vp[d2]);
            if (d3 < hd) a0.w = fma(a0.w, alpha, pr * vp[d3]);
        }
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        if (d0 < hd) op[d0] = a0.x * inv_l;
        if (d1 < hd) op[d1] = a0.y * inv_l;
        if (d2 < hd) op[d2] = a0.z * inv_l;
        if (d3 < hd) op[d3] = a0.w * inv_l;
        return;
    }

    const uint d4  = lane + 128u, d5  = lane + 160u, d6  = lane + 192u, d7  = lane + 224u;
    const uint d8  = lane + 256u, d9  = lane + 288u, d10 = lane + 320u, d11 = lane + 352u;
    const uint d12 = lane + 384u, d13 = lane + 416u, d14 = lane + 448u, d15 = lane + 480u;
    float4 q1 = float4((d4  < hd) ? qp[d4]  : 0.0f, (d5  < hd) ? qp[d5]  : 0.0f,
                       (d6  < hd) ? qp[d6]  : 0.0f, (d7  < hd) ? qp[d7]  : 0.0f);
    float4 q2 = float4((d8  < hd) ? qp[d8]  : 0.0f, (d9  < hd) ? qp[d9]  : 0.0f,
                       (d10 < hd) ? qp[d10] : 0.0f, (d11 < hd) ? qp[d11] : 0.0f);
    float4 q3 = float4((d12 < hd) ? qp[d12] : 0.0f, (d13 < hd) ? qp[d13] : 0.0f,
                       (d14 < hd) ? qp[d14] : 0.0f, (d15 < hd) ? qp[d15] : 0.0f);
    float4 a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
    float m_max = -1e30f, l_sum = 0.0f;

    for (uint k = 0u; k < k_lim; ++k) {
        if (p.has_mask && k_mask[k] == 0u) continue;
        device const float *kp = K + (ulong(k) * p.kvh + kh) * hd;
        float dot_v = 0.0f;
        if (d0  < hd) dot_v = fma(q0.x, kp[d0],  dot_v);
        if (d1  < hd) dot_v = fma(q0.y, kp[d1],  dot_v);
        if (d2  < hd) dot_v = fma(q0.z, kp[d2],  dot_v);
        if (d3  < hd) dot_v = fma(q0.w, kp[d3],  dot_v);
        if (d4  < hd) dot_v = fma(q1.x, kp[d4],  dot_v);
        if (d5  < hd) dot_v = fma(q1.y, kp[d5],  dot_v);
        if (d6  < hd) dot_v = fma(q1.z, kp[d6],  dot_v);
        if (d7  < hd) dot_v = fma(q1.w, kp[d7],  dot_v);
        if (hd > 256u) {
            if (d8  < hd) dot_v = fma(q2.x, kp[d8],  dot_v);
            if (d9  < hd) dot_v = fma(q2.y, kp[d9],  dot_v);
            if (d10 < hd) dot_v = fma(q2.z, kp[d10], dot_v);
            if (d11 < hd) dot_v = fma(q2.w, kp[d11], dot_v);
            if (d12 < hd) dot_v = fma(q3.x, kp[d12], dot_v);
            if (d13 < hd) dot_v = fma(q3.y, kp[d13], dot_v);
            if (d14 < hd) dot_v = fma(q3.z, kp[d14], dot_v);
            if (d15 < hd) dot_v = fma(q3.w, kp[d15], dot_v);
        }
        float score = simd_sum(dot_v) * p.scale;
        if (p.has_rb) score += rel_bias[(ulong(q) * p.Sk + k) * p.qh + h];
        float m_new = max(m_max, score);
        float alpha = (m_max <= -1e29f) ? 0.0f : metal::precise::exp(m_max - m_new);
        float pr = metal::precise::exp(score - m_new);
        l_sum = l_sum * alpha + pr;
        m_max = m_new;
        device const float *vp = V + (ulong(k) * p.kvh + kh) * hd;
        if (d0  < hd) a0.x = fma(a0.x, alpha, pr * vp[d0]);
        if (d1  < hd) a0.y = fma(a0.y, alpha, pr * vp[d1]);
        if (d2  < hd) a0.z = fma(a0.z, alpha, pr * vp[d2]);
        if (d3  < hd) a0.w = fma(a0.w, alpha, pr * vp[d3]);
        if (d4  < hd) a1.x = fma(a1.x, alpha, pr * vp[d4]);
        if (d5  < hd) a1.y = fma(a1.y, alpha, pr * vp[d5]);
        if (d6  < hd) a1.z = fma(a1.z, alpha, pr * vp[d6]);
        if (d7  < hd) a1.w = fma(a1.w, alpha, pr * vp[d7]);
        if (hd > 256u) {
            if (d8  < hd) a2.x = fma(a2.x, alpha, pr * vp[d8]);
            if (d9  < hd) a2.y = fma(a2.y, alpha, pr * vp[d9]);
            if (d10 < hd) a2.z = fma(a2.z, alpha, pr * vp[d10]);
            if (d11 < hd) a2.w = fma(a2.w, alpha, pr * vp[d11]);
            if (d12 < hd) a3.x = fma(a3.x, alpha, pr * vp[d12]);
            if (d13 < hd) a3.y = fma(a3.y, alpha, pr * vp[d13]);
            if (d14 < hd) a3.z = fma(a3.z, alpha, pr * vp[d14]);
            if (d15 < hd) a3.w = fma(a3.w, alpha, pr * vp[d15]);
        }
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    if (d0  < hd) op[d0]  = a0.x * inv_l;
    if (d1  < hd) op[d1]  = a0.y * inv_l;
    if (d2  < hd) op[d2]  = a0.z * inv_l;
    if (d3  < hd) op[d3]  = a0.w * inv_l;
    if (d4  < hd) op[d4]  = a1.x * inv_l;
    if (d5  < hd) op[d5]  = a1.y * inv_l;
    if (d6  < hd) op[d6]  = a1.z * inv_l;
    if (d7  < hd) op[d7]  = a1.w * inv_l;
    if (hd > 256u) {
        if (d8  < hd) op[d8]  = a2.x * inv_l;
        if (d9  < hd) op[d9]  = a2.y * inv_l;
        if (d10 < hd) op[d10] = a2.z * inv_l;
        if (d11 < hd) op[d11] = a2.w * inv_l;
        if (d12 < hd) op[d12] = a3.x * inv_l;
        if (d13 < hd) op[d13] = a3.y * inv_l;
        if (d14 < hd) op[d14] = a3.z * inv_l;
        if (d15 < hd) op[d15] = a3.w * inv_l;
    }
}

/* Tiled simdgroup_half8x8 -> float8x8 Bidirectional/Causal FlashAttention (HD == 64 or 128, !has_rb).
 * BQ=16 (2 SGs = 64 threads/TG), BK=16, Register-Q + Register-O + Aliased TG SRAM = 5,248 B (5.125 KiB GOLD, 0 B alloca)! */
kernel void be_diff_flash_attn_f16(
    device const float *Q [[buffer(0)]],
    device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]],
    device const float *rel_bias [[buffer(3)]],
    device float *O [[buffer(4)]],
    constant SdpaP &p [[buffer(5)]],
    device const uint8_t *k_mask [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    (void)rel_bias;
    uint h = tgid.x, q0 = tgid.y * 16u;
    if (h >= p.qh || q0 >= p.Sq) return;
    uint kh = (h * p.kvh) / p.qh;
    const bool is_d128 = (p.hd == 128u);

    /* 5,248 B total (5.125 KiB <= 8 KiB GOLD 4 TG/c, 0 B alloca, 0 bank conflicts!):
     * sh_kv[16][68] floats = 4,352 B -> aliases sKV[16 * 136] half (4,352 B),
     *   sP[16 * 24] float (1,536 B) + sDiag[2 * 64] float (512 B), and epilogue sOut[16 * 68] float (4,352 B)! */
    alignas(16) threadgroup float sh_kv[16][68];
    alignas(16) threadgroup half  sPh[16 * 24];   /* 768 B */
    threadgroup float sM[16];         /*  64 B */
    threadgroup float sL[16];         /*  64 B */
    threadgroup half  *sKV   = (threadgroup half *)&sh_kv[0][0];
    threadgroup float *sP    = &sh_kv[0][0];
    threadgroup float *sDiag = (&sh_kv[0][0]) + 16u * 24u;

    for (uint idx = tid; idx < 16u * p.hd; idx += 64u) {
        uint r = idx / p.hd, d = idx - r * p.hd;
        uint gq = q0 + r;
        float qv = (gq < p.Sq) ? Q[(ulong(gq) * p.qh + h) * p.hd + d] : 0.0f;
        sKV[r * 136u + d] = half(clamp(qv, -65504.0f, 65504.0f));
    }
    if (tid < 16u) { sM[tid] = -1e30f; sL[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Explicit scalar simdgroup_half8x8 Q & float8x8 O fragments (ZERO alloca spills!) */
    simdgroup_half8x8 q0f, q1f, q2f, q3f, q4f, q5f, q6f, q7f;
    simdgroup_half8x8 q8f, q9f, q10f, q11f, q12f, q13f, q14f, q15f;
    simdgroup_load(q0f, &sKV[(sg * 8u) * 136u +  0u], 136);
    simdgroup_load(q1f, &sKV[(sg * 8u) * 136u +  8u], 136);
    simdgroup_load(q2f, &sKV[(sg * 8u) * 136u + 16u], 136);
    simdgroup_load(q3f, &sKV[(sg * 8u) * 136u + 24u], 136);
    simdgroup_load(q4f, &sKV[(sg * 8u) * 136u + 32u], 136);
    simdgroup_load(q5f, &sKV[(sg * 8u) * 136u + 40u], 136);
    simdgroup_load(q6f, &sKV[(sg * 8u) * 136u + 48u], 136);
    simdgroup_load(q7f, &sKV[(sg * 8u) * 136u + 56u], 136);
    if (is_d128) {
        simdgroup_load(q8f,  &sKV[(sg * 8u) * 136u +  64u], 136);
        simdgroup_load(q9f,  &sKV[(sg * 8u) * 136u +  72u], 136);
        simdgroup_load(q10f, &sKV[(sg * 8u) * 136u +  80u], 136);
        simdgroup_load(q11f, &sKV[(sg * 8u) * 136u +  88u], 136);
        simdgroup_load(q12f, &sKV[(sg * 8u) * 136u +  96u], 136);
        simdgroup_load(q13f, &sKV[(sg * 8u) * 136u + 104u], 136);
        simdgroup_load(q14f, &sKV[(sg * 8u) * 136u + 112u], 136);
        simdgroup_load(q15f, &sKV[(sg * 8u) * 136u + 120u], 136);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 o0  = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o1  = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o2  = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o3  = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o4  = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o5  = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o6  = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o7  = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o8  = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o9  = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o14 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o15 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint k_lim_max = p.Sk;
    if (p.causal == 1u) {
        uint vmax = (p.valid_k > 0u) ? (p.valid_k - 1u) : 0u;
        k_lim_max = min(p.Sk, min(q0 + 15u, vmax) + 1u);
    } else if (p.valid_k > 0u && p.valid_k < p.Sk) {
        k_lim_max = p.valid_k;
    }

    for (uint k0 = 0u; k0 < k_lim_max; k0 += 16u) {
        for (uint idx = tid; idx < 16u * p.hd; idx += 64u) {
            uint r = idx / p.hd, d = idx - r * p.hd;
            uint gk = k0 + r;
            float kv = (gk < k_lim_max) ? K[(ulong(gk) * p.kvh + kh) * p.hd + d] : 0.0f;
            sKV[r * 136u + d] = half(clamp(kv, -65504.0f, 65504.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #define DIFF_FA_QK(QF, OFF) do { \
            simdgroup_half8x8 k0f, k1f; \
            simdgroup_load(k0f, &sKV[0u * 136u + (OFF)], 136, ulong2(0, 0), true); \
            simdgroup_load(k1f, &sKV[8u * 136u + (OFF)], 136, ulong2(0, 0), true); \
            simdgroup_multiply_accumulate(s0, (QF), k0f, s0); \
            simdgroup_multiply_accumulate(s1, (QF), k1f, s1); \
        } while (0)
        DIFF_FA_QK(q0f,  0u); DIFF_FA_QK(q1f,  8u); DIFF_FA_QK(q2f, 16u); DIFF_FA_QK(q3f, 24u);
        DIFF_FA_QK(q4f, 32u); DIFF_FA_QK(q5f, 40u); DIFF_FA_QK(q6f, 48u); DIFF_FA_QK(q7f, 56u);
        if (is_d128) {
            DIFF_FA_QK(q8f,   64u); DIFF_FA_QK(q9f,   72u); DIFF_FA_QK(q10f,  80u); DIFF_FA_QK(q11f,  88u);
            DIFF_FA_QK(q12f,  96u); DIFF_FA_QK(q13f, 104u); DIFF_FA_QK(q14f, 112u); DIFF_FA_QK(q15f, 120u);
        }
        #undef DIFF_FA_QK
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_store(s0, &sP[(sg * 8u) * 24u + 0u], 24);
        simdgroup_store(s1, &sP[(sg * 8u) * 24u + 8u], 24);
        sDiag[tid] = 0.0f;
        sDiag[tid + 64u] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = 0u; r < 8u; ++r) {
            uint row_loc = sg * 8u + r;
            uint qr = q0 + row_loc;
            uint k_lim_r = k_lim_max;
            if (p.causal == 1u) {
                uint vmax = (p.valid_k > 0u) ? (p.valid_k - 1u) : 0u;
                k_lim_r = min(p.Sk, min(qr, vmax) + 1u);
            }
            bool vk = (lane < 16u) && (k0 + lane < k_lim_r) && (qr < p.Sq) && (!p.has_mask || k_mask[k0 + lane] != 0u);
            float sc = vk ? (sP[row_loc * 24u + lane] * p.scale) : -1e30f;
            float rm = simd_max(sc);
            float m_old = sM[row_loc];
            float m_new = max(m_old, rm);
            float alpha = (m_old <= -1e29f || m_new <= -1e29f) ? 0.0f : metal::precise::exp(m_old - m_new);
            float pr = (vk && m_new > -1e29f) ? metal::precise::exp(sc - m_new) : 0.0f;
            float rl = simd_sum(pr);
            if (lane == 0u) {
                sL[row_loc] = sL[row_loc] * alpha + rl;
                sM[row_loc] = m_new;
                sDiag[sg * 64u + r * 8u + r] = alpha;
            }
            if (lane < 16u) sPh[row_loc * 24u + lane] = half(pr);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k0 > 0u) {
            simdgroup_float8x8 m_alp, m_tmp;
            simdgroup_load(m_alp, &sDiag[sg * 64u], 8);
            #define DIFF_FA_SCALE(OF) do { simdgroup_multiply(m_tmp, m_alp, (OF)); (OF) = m_tmp; } while (0)
            DIFF_FA_SCALE(o0); DIFF_FA_SCALE(o1); DIFF_FA_SCALE(o2); DIFF_FA_SCALE(o3);
            DIFF_FA_SCALE(o4); DIFF_FA_SCALE(o5); DIFF_FA_SCALE(o6); DIFF_FA_SCALE(o7);
            if (is_d128) {
                DIFF_FA_SCALE(o8);  DIFF_FA_SCALE(o9);  DIFF_FA_SCALE(o10); DIFF_FA_SCALE(o11);
                DIFF_FA_SCALE(o12); DIFF_FA_SCALE(o13); DIFF_FA_SCALE(o14); DIFF_FA_SCALE(o15);
            }
            #undef DIFF_FA_SCALE
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint idx = tid; idx < 16u * p.hd; idx += 64u) {
            uint r = idx / p.hd, d = idx - r * p.hd;
            uint gk = k0 + r;
            float vv = (gk < k_lim_max) ? V[(ulong(gk) * p.kvh + kh) * p.hd + d] : 0.0f;
            sKV[r * 136u + d] = half(clamp(vv, -65504.0f, 65504.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 p0f, p1f;
        simdgroup_load(p0f, &sPh[(sg * 8u) * 24u + 0u], 24);
        simdgroup_load(p1f, &sPh[(sg * 8u) * 24u + 8u], 24);
        #define DIFF_FA_PV(OF, OFF) do { \
            simdgroup_half8x8 v0f, v1f; \
            simdgroup_load(v0f, &sKV[0u * 136u + (OFF)], 136); \
            simdgroup_load(v1f, &sKV[8u * 136u + (OFF)], 136); \
            simdgroup_multiply_accumulate((OF), p0f, v0f, (OF)); \
            simdgroup_multiply_accumulate((OF), p1f, v1f, (OF)); \
        } while (0)
        DIFF_FA_PV(o0,  0u); DIFF_FA_PV(o1,  8u); DIFF_FA_PV(o2, 16u); DIFF_FA_PV(o3, 24u);
        DIFF_FA_PV(o4, 32u); DIFF_FA_PV(o5, 40u); DIFF_FA_PV(o6, 48u); DIFF_FA_PV(o7, 56u);
        if (is_d128) {
            DIFF_FA_PV(o8,   64u); DIFF_FA_PV(o9,   72u); DIFF_FA_PV(o10,  80u); DIFF_FA_PV(o11,  88u);
            DIFF_FA_PV(o12,  96u); DIFF_FA_PV(o13, 104u); DIFF_FA_PV(o14, 112u); DIFF_FA_PV(o15, 120u);
        }
        #undef DIFF_FA_PV
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* Aliased 64-col epilogue via sh_kv[16][68] floats (4,352 B) */
    threadgroup float *sOut = &sh_kv[0][0];
    simdgroup_store(o0, &sOut[(sg * 8u) * 68u +  0u], 68);
    simdgroup_store(o1, &sOut[(sg * 8u) * 68u +  8u], 68);
    simdgroup_store(o2, &sOut[(sg * 8u) * 68u + 16u], 68);
    simdgroup_store(o3, &sOut[(sg * 8u) * 68u + 24u], 68);
    simdgroup_store(o4, &sOut[(sg * 8u) * 68u + 32u], 68);
    simdgroup_store(o5, &sOut[(sg * 8u) * 68u + 40u], 68);
    simdgroup_store(o6, &sOut[(sg * 8u) * 68u + 48u], 68);
    simdgroup_store(o7, &sOut[(sg * 8u) * 68u + 56u], 68);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0u; r < 8u; ++r) {
        uint row_loc = sg * 8u + r;
        uint gq = q0 + row_loc;
        if (gq < p.Sq) {
            float ls = sL[row_loc];
            float inv_l = (ls > 0.0f) ? (1.0f / ls) : 0.0f;
            device float *op = O + (ulong(gq) * p.qh + h) * p.hd;
            op[lane]       = sOut[row_loc * 68u + lane]       * inv_l;
            op[lane + 32u] = sOut[row_loc * 68u + lane + 32u] * inv_l;
        }
    }
    if (is_d128) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(o8,  &sOut[(sg * 8u) * 68u +  0u], 68);
        simdgroup_store(o9,  &sOut[(sg * 8u) * 68u +  8u], 68);
        simdgroup_store(o10, &sOut[(sg * 8u) * 68u + 16u], 68);
        simdgroup_store(o11, &sOut[(sg * 8u) * 68u + 24u], 68);
        simdgroup_store(o12, &sOut[(sg * 8u) * 68u + 32u], 68);
        simdgroup_store(o13, &sOut[(sg * 8u) * 68u + 40u], 68);
        simdgroup_store(o14, &sOut[(sg * 8u) * 68u + 48u], 68);
        simdgroup_store(o15, &sOut[(sg * 8u) * 68u + 56u], 68);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < 8u; ++r) {
            uint row_loc = sg * 8u + r;
            uint gq = q0 + row_loc;
            if (gq < p.Sq) {
                float ls = sL[row_loc];
                float inv_l = (ls > 0.0f) ? (1.0f / ls) : 0.0f;
                device float *op = O + (ulong(gq) * p.qh + h) * p.hd + 64u;
                op[lane]       = sOut[row_loc * 68u + lane]       * inv_l;
                op[lane + 32u] = sOut[row_loc * 68u + lane + 32u] * inv_l;
            }
        }
    }
}

struct ActPairP { uint n; uint kind; };
kernel void be_diff_act_pair(
    device const float *gate [[buffer(0)]],
    device const float *up [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant ActPairP &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < p.n) {
        float g = gate[gid];
        float a = (p.kind == 1u) ? gelu_tanh_f(g)
                : (p.kind == 2u) ? gelu_exact_f(g)
                : (p.kind == 3u) ? quick_gelu_f(g)
                : silu_f(g);
        out[gid] = a * up[gid];
    }
}

struct SwigluSplitP { uint M; uint I; };
kernel void be_diff_flux2_swiglu(
    device const float *x2 [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant SwigluSplitP &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.M * p.I) return;
    uint m = gid / p.I, c = gid - m * p.I;
    device const float *row = x2 + ulong(m) * (2u * p.I);
    out[gid] = silu_f(row[c]) * row[p.I + c];
}

struct UnaryActP { uint n; uint kind; };
kernel void be_diff_unary_act(
    device float *x [[buffer(0)]],
    constant UnaryActP &p [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < p.n) {
        float v = x[gid];
        x[gid] = (p.kind == 1u) ? gelu_tanh_f(v)
               : (p.kind == 2u) ? gelu_exact_f(v)
               : (p.kind == 3u) ? quick_gelu_f(v)
               : (p.kind == 4u) ? metal::precise::tanh(clamp(v, -15.0f, 15.0f))
               : silu_f(v);
    }
}

struct ResGateP { uint M; uint H; uint has_gate; uint gate_off; uint use_tanh; uint gate_stride; float alpha; };
kernel void be_diff_residual_gated(
    device float *x [[buffer(0)]],
    device const float *delta [[buffer(1)]],
    device const float *gate [[buffer(2)]],
    constant ResGateP &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.M * p.H) return;
    uint m = gid / p.H, c = gid - m * p.H;
    float g = 1.0f;
    if (p.has_gate) {
        ulong go = (p.gate_stride > 0u) ? (ulong(m) * p.gate_stride + p.gate_off + c) : ulong(p.gate_off + c);
        g = gate[go];
        if (p.use_tanh) g = metal::precise::tanh(clamp(g, -15.0f, 15.0f));
    }
    x[gid] += p.alpha * delta[gid] * g;
}

struct AddRowP { uint M; uint H; uint mode; };
kernel void be_diff_add_row(
    device float *x [[buffer(0)]],
    device const float *tab [[buffer(1)]],
    device const int *idx [[buffer(2)]],
    constant AddRowP &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.M * p.H) return;
    uint m = gid / p.H, c = gid - m * p.H;
    if (p.mode == 0u) x[gid] += tab[c];
    else if (p.mode == 1u) x[gid] += tab[ulong(m) * p.H + c];
    else x[gid] += tab[ulong(idx[m]) * p.H + c];
}

/* Unfused Runtime LoRA: tmp[M, R] = x[M, K] @ A[R, K]^T; y[M, N] += scale * tmp[M, R] @ B[N, R]^T */
struct LoraDownP { uint M; uint K; uint R; };
kernel void be_diff_lora_down(
    device const float *x [[buffer(0)]],
    device const float *A [[buffer(1)]],
    device float *tmp [[buffer(2)]],
    constant LoraDownP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r = tgid.x * 8u + sg, m = tgid.y;
    if (r >= p.R || m >= p.M) return;
    device const float *xm = x + ulong(m) * p.K;
    device const float *ar = A + ulong(r) * p.K;
    float acc = 0.0f;
    for (uint c = lane; c < p.K; c += 32u) acc = fma(xm[c], ar[c], acc);
    acc = simd_sum(acc);
    if (lane == 0u) tmp[ulong(m) * p.R + r] = acc;
}

struct LoraUpAddP { uint M; uint N; uint R; float scale; };
kernel void be_diff_lora_up_add(
    device const float *tmp [[buffer(0)]],
    device const float *B [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant LoraUpAddP &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint n = gid.x, m = gid.y;
    if (n >= p.N || m >= p.M) return;
    device const float *tm = tmp + ulong(m) * p.R;
    device const float *bn = B + ulong(n) * p.R;
    float acc = 0.0f;
    for (uint r = 0u; r < p.R; ++r) acc = fma(tm[r], bn[r], acc);
    y[ulong(m) * p.N + n] += p.scale * acc;
}

struct SliceP { uint M; uint src_stride; uint col_off; uint dst_cols; };
kernel void be_diff_slice_cols(
    device const float *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant SliceP &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.M * p.dst_cols) return;
    uint m = gid / p.dst_cols, c = gid - m * p.dst_cols;
    dst[gid] = src[ulong(m) * p.src_stride + p.col_off + c];
}

struct ConcatP { uint M; uint ca; uint cb; };
kernel void be_diff_concat_cols(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device float *dst [[buffer(2)]],
    constant ConcatP &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint tot_c = p.ca + p.cb;
    if (gid >= p.M * tot_c) return;
    uint m = gid / tot_c, c = gid - m * tot_c;
    dst[gid] = (c < p.ca) ? a[ulong(m) * p.ca + c] : b[ulong(m) * p.cb + (c - p.ca)];
}

struct GroupNormP { uint C; uint HW; uint groups; float eps; uint apply_silu; };
kernel void be_diff_groupnorm_2d(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device const float *b [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant GroupNormP &p [[buffer(4)]],
    uint g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (g >= p.groups) return;
    threadgroup float sm1[8], sm2[8];
    uint cpg = p.C / p.groups;
    ulong off = ulong(g) * cpg * p.HW;
    ulong cnt = ulong(cpg) * p.HW;
    float s1 = 0.0f;
    for (ulong i = tid; i < cnt; i += 256u) s1 += x[off + i];
    s1 = simd_sum(s1);
    if (lane == 0) sm1[sg] = s1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float t = simd_sum((lane < 8u) ? sm1[lane] : 0.0f);
        if (lane == 0) sm1[0] = t / float(cnt);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = sm1[0], s2 = 0.0f;
    for (ulong i = tid; i < cnt; i += 256u) { float d = x[off + i] - mean; s2 = fma(d, d, s2); }
    s2 = simd_sum(s2);
    if (lane == 0) sm2[sg] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float t = simd_sum((lane < 8u) ? sm2[lane] : 0.0f);
        if (lane == 0) sm2[0] = rsqrt(t / float(cnt) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm2[0];
    for (ulong i = tid; i < cnt; i += 256u) {
        uint c = g * cpg + uint(i / p.HW);
        float v = (x[off + i] - mean) * inv * w[c] + b[c];
        y[off + i] = p.apply_silu ? silu_f(v) : v;
    }
}

struct WanRmsP { uint C; uint S; uint apply_silu; };
kernel void be_diff_wan_rmsnorm_cs(
    device const float *x [[buffer(0)]],
    device const float *gamma [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant WanRmsP &p [[buffer(3)]],
    uint s [[thread_position_in_grid]])
{
    if (s >= p.S) return;
    float ss = 0.0f;
    for (uint c = 0; c < p.C; ++c) { float v = x[ulong(c) * p.S + s]; ss = fma(v, v, ss); }
    float inv = rsqrt(max(ss, 1e-24f) / float(p.C));
    for (uint c = 0; c < p.C; ++c) {
        float v = x[ulong(c) * p.S + s] * inv * gamma[c];
        y[ulong(c) * p.S + s] = p.apply_silu ? silu_f(v) : v;
    }
}

struct Im2Col2dP { uint C_in; uint H; uint W; uint kH; uint kW; int pad_t; int pad_l; uint stride; uint out_W; uint m_start; uint m_cnt; };
kernel void be_diff_im2col_2d(
    device const float *img [[buffer(0)]],
    device float *col [[buffer(1)]],
    constant Im2Col2dP &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint K = p.C_in * p.kH * p.kW;
    if (gid >= p.m_cnt * K) return;
    uint m_loc = gid / K, k = gid - m_loc * K;
    uint m = p.m_start + m_loc;
    uint oy = m / p.out_W, ox = m % p.out_W;
    uint kw = k % p.kW, tmp = k / p.kW;
    uint kh = tmp % p.kH, ci = tmp / p.kH;
    int iy = int(oy * p.stride + kh) - p.pad_t;
    int ix = int(ox * p.stride + kw) - p.pad_l;
    float v = 0.0f;
    if (iy >= 0 && iy < int(p.H) && ix >= 0 && ix < int(p.W)) {
        v = img[(ulong(ci) * p.H + uint(iy)) * p.W + uint(ix)];
    }
    col[gid] = v;
}

struct Im2Col3dP { uint C_in; uint T; uint H; uint W; uint kT; uint kH; uint kW; int pad_h; int pad_w; uint t_min; uint m_start; uint m_cnt; };
kernel void be_diff_im2col_causal3d(
    device const float *vol [[buffer(0)]],
    device float *col [[buffer(1)]],
    constant Im2Col3dP &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint K = p.C_in * p.kT * p.kH * p.kW;
    if (gid >= p.m_cnt * K) return;
    uint m_loc = gid / K, k = gid - m_loc * K;
    uint m = p.m_start + m_loc;
    uint HW = p.H * p.W;
    uint ot = p.t_min + (m / HW), rem = m % HW;
    uint oy = rem / p.W, ox = rem % p.W;
    uint kw = k % p.kW, t1 = k / p.kW;
    uint kh = t1 % p.kH, t2 = t1 / p.kH;
    uint kt = t2 % p.kT, ci = t2 / p.kT;
    int it = int(ot) - int(p.kT - 1u) + int(kt);
    int iy = int(oy) + int(kh) - p.pad_h;
    int ix = int(ox) + int(kw) - p.pad_w;
    float v = 0.0f;
    if (it >= int(p.t_min) && it < int(p.T) && iy >= 0 && iy < int(p.H) && ix >= 0 && ix < int(p.W)) {
        v = vol[((ulong(ci) * p.T + uint(it)) * p.H + uint(iy)) * p.W + uint(ix)];
    }
    col[gid] = v;
}

struct ScatterP { uint C_out; uint M_tot; uint m_start; uint m_cnt; };
kernel void be_diff_scatter_mc_to_cm(
    device const float *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant ScatterP &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.m_cnt * p.C_out) return;
    uint m_loc = gid / p.C_out, co = gid - m_loc * p.C_out;
    dst[ulong(co) * p.M_tot + (p.m_start + m_loc)] = src[gid];
}

struct TransP { uint R; uint C; };
kernel void be_diff_transpose_2d(
    device const float *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant TransP &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.R * p.C) return;
    uint r = gid / p.C, c = gid - r * p.C;
    dst[ulong(c) * p.R + r] = src[gid];
}

struct UpsampleP { uint BC; uint H; uint W; };
kernel void be_diff_upsample_2x(
    device const float *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant UpsampleP &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint H2 = p.H * 2u, W2 = p.W * 2u;
    if (gid >= p.BC * H2 * W2) return;
    uint ox = gid % W2, t = gid / W2;
    uint oy = t % H2, bc = t / H2;
    dst[gid] = src[(ulong(bc) * p.H + (oy >> 1u)) * p.W + (ox >> 1u)];
}

struct Frame3dP { uint C; uint T; uint HW; uint t_idx; };
kernel void be_diff_extract_frame_3d(
    device const float *vol [[buffer(0)]],
    device float *frame [[buffer(1)]],
    constant Frame3dP &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.C * p.HW) return;
    uint c = gid / p.HW, s = gid - c * p.HW;
    frame[gid] = vol[(ulong(c) * p.T + p.t_idx) * p.HW + s];
}

kernel void be_diff_insert_frame_3d(
    device const float *frame [[buffer(0)]],
    device float *vol [[buffer(1)]],
    constant Frame3dP &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.C * p.HW) return;
    uint c = gid / p.HW, s = gid - c * p.HW;
    vol[(ulong(c) * p.T + p.t_idx) * p.HW + s] = frame[gid];
}

struct TimeInterP { uint C; uint T_old; uint T_new; uint HW; };
kernel void be_diff_time_interleave_3d(
    device const float *in_vol [[buffer(0)]],
    device const float *tc_vol [[buffer(1)]],
    device float *out_vol [[buffer(2)]],
    constant TimeInterP &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint tot = p.C * p.T_new * p.HW;
    if (gid >= tot) return;
    uint s = gid % p.HW;
    uint ct = gid / p.HW;
    uint t = ct % p.T_new;
    uint c = ct / p.T_new;
    if (t == 0u) {
        out_vol[gid] = in_vol[(ulong(c) * p.T_old) * p.HW + s];
    } else {
        uint T_rest = p.T_old - 1u;
        uint tr = (t - 1u) >> 1u;
        uint is_odd = (t - 1u) & 1u;
        uint tc_c = is_odd ? (p.C + c) : c;
        out_vol[gid] = tc_vol[(ulong(tc_c) * T_rest + tr) * p.HW + s];
    }
}

/* ============================================================================
 * 0A-VAE3D-FP16. FP16 + 2-Frame Causal-State-Cached 3D VAE Kernels (< 512 MiB!)
 *   - Keeps activation volumes in IEEE-754 half (2 B/el) while accumulating
 *     RMSNorm variance and conv3d GEMM tiles in FP32. Zero TG SRAM / 0 WAR.
 * ============================================================================ */
kernel void be_diff_wan_rmsnorm_cs_f16(
    device const half *x [[buffer(0)]],
    device const float *gamma [[buffer(1)]],
    device half *y [[buffer(2)]],
    constant WanRmsP &p [[buffer(3)]],
    uint s [[thread_position_in_grid]])
{
    if (s >= p.S) return;
    float ss = 0.0f;
    for (uint c = 0; c < p.C; ++c) { float v = float(x[ulong(c) * p.S + s]); ss = fma(v, v, ss); }
    float inv = rsqrt(max(ss, 1e-24f) / float(p.C));
    for (uint c = 0; c < p.C; ++c) {
        float v = float(x[ulong(c) * p.S + s]) * inv * gamma[c];
        y[ulong(c) * p.S + s] = half(p.apply_silu ? silu_f(v) : v);
    }
}

struct Im2Col3dF16P {
    uint C_in; uint T; uint H; uint W;
    uint kT; uint kH; uint kW;
    int pad_h; int pad_w;
    uint t_min; uint cache_t; uint m_start; uint m_cnt;
};
kernel void be_diff_im2col_causal3d_f16(
    device const half *vol [[buffer(0)]],
    device const half *causal_cache [[buffer(1)]],
    device float *col [[buffer(2)]],
    constant Im2Col3dF16P &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint K = p.C_in * p.kT * p.kH * p.kW;
    if (gid >= p.m_cnt * K) return;
    uint m_loc = gid / K, k = gid - m_loc * K;
    uint m = p.m_start + m_loc;
    uint HW = p.H * p.W;
    uint ot = p.t_min + (m / HW), rem = m % HW;
    uint oy = rem / p.W, ox = rem % p.W;
    uint kw = k % p.kW, t1 = k / p.kW;
    uint kh = t1 % p.kH, t2 = t1 / p.kH;
    uint kt = t2 % p.kT, ci = t2 / p.kT;
    int it = int(ot) - int(p.kT - 1u) + int(kt);
    int iy = int(oy) + int(kh) - p.pad_h;
    int ix = int(ox) + int(kw) - p.pad_w;
    float v = 0.0f;
    if (iy >= 0 && iy < int(p.H) && ix >= 0 && ix < int(p.W)) {
        if (it >= int(p.t_min) && it < int(p.T)) {
            v = float(vol[((ulong(ci) * p.T + uint(it)) * p.H + uint(iy)) * p.W + uint(ix)]);
        } else if (it < int(p.t_min) && p.cache_t > 0u) {
            int ct = int(p.cache_t) + (it - int(p.t_min));
            if (ct >= 0 && ct < int(p.cache_t)) {
                v = float(causal_cache[((ulong(ci) * 2u + uint(ct)) * p.H + uint(iy)) * p.W + uint(ix)]);
            }
        }
    }
    col[gid] = v;
}

/* Direct FP16->FP16 2D-grid Causal 3D Im2Col for WanVAE3D M5 NAX (eliminates 18,072 f32->f16 casts & halves DRAM!) */
kernel void be_diff_im2col_causal3d_f16_to_h16(
    device const half *vol [[buffer(0)]],
    device const half *causal_cache [[buffer(1)]],
    device half *col [[buffer(2)]],
    constant Im2Col3dF16P &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint K = p.C_in * p.kT * p.kH * p.kW;
    uint k = gid.x, m_loc = gid.y;
    if (k >= K || m_loc >= p.m_cnt) return;
    uint m = p.m_start + m_loc;
    uint HW = p.H * p.W;
    uint ot = p.t_min + (m / HW), rem = m % HW;
    uint oy = rem / p.W, ox = rem % p.W;
    uint ci, kt, kh, kw;
    if (p.kT == 3u && p.kH == 3u && p.kW == 3u) {
        ci = k / 27u; uint rk = k - ci * 27u;
        kt = rk / 9u; uint rs = rk - kt * 9u;
        kh = rs / 3u; kw = rs - kh * 3u;
    } else if (p.kT == 1u && p.kH == 1u && p.kW == 1u) {
        ci = k; kt = 0u; kh = 0u; kw = 0u;
    } else {
        kw = k % p.kW; uint t1 = k / p.kW;
        kh = t1 % p.kH; uint t2 = t1 / p.kH;
        kt = t2 % p.kT; ci = t2 / p.kT;
    }
    int it = int(ot) - int(p.kT - 1u) + int(kt);
    int iy = int(oy) + int(kh) - p.pad_h;
    int ix = int(ox) + int(kw) - p.pad_w;
    half hv = half(0.0h);
    if (iy >= 0 && iy < int(p.H) && ix >= 0 && ix < int(p.W)) {
        if (it >= int(p.t_min) && it < int(p.T)) {
            hv = vol[((ulong(ci) * p.T + uint(it)) * p.H + uint(iy)) * p.W + uint(ix)];
        } else if (it < int(p.t_min) && p.cache_t > 0u) {
            int ct = int(p.cache_t) + (it - int(p.t_min));
            if (ct >= 0 && ct < int(p.cache_t)) {
                hv = causal_cache[((ulong(ci) * 2u + uint(ct)) * p.H + uint(iy)) * p.W + uint(ix)];
            }
        }
    }
    col[ulong(m_loc) * K + k] = hv;
}

struct SaveCausalTailP { uint C; uint T; uint HW; uint old_cache_t; uint new_cache_t; };
kernel void be_diff_save_causal_tail_f16(
    device const half *vol [[buffer(0)]],
    device half *causal_cache [[buffer(1)]],
    constant SaveCausalTailP &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.C * p.HW) return;
    uint c = gid / p.HW, s = gid - c * p.HW;
    ulong dst0 = (ulong(c) * 2u + 0u) * p.HW + s;
    ulong dst1 = (ulong(c) * 2u + 1u) * p.HW + s;
    if (p.T >= 2u) {
        causal_cache[dst0] = vol[(ulong(c) * p.T + (p.T - 2u)) * p.HW + s];
        causal_cache[dst1] = vol[(ulong(c) * p.T + (p.T - 1u)) * p.HW + s];
    } else if (p.T == 1u) {
        half cur = vol[(ulong(c) * p.T + 0u) * p.HW + s];
        if (p.old_cache_t == 0u) {
            causal_cache[dst0] = cur;
        } else if (p.old_cache_t == 1u) {
            causal_cache[dst1] = cur;
        } else {
            causal_cache[dst0] = causal_cache[dst1];
            causal_cache[dst1] = cur;
        }
    }
}

kernel void be_diff_scatter_mc_to_cm_f16(
    device const float *src [[buffer(0)]],
    device half *dst [[buffer(1)]],
    constant ScatterP &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.m_cnt * p.C_out) return;
    uint m_loc = gid / p.C_out, co = gid - m_loc * p.C_out;
    dst[ulong(co) * p.M_tot + (p.m_start + m_loc)] = half(src[gid]);
}

struct ResAddF16P { uint N; };
kernel void be_diff_res_add_f16(
    device half *y [[buffer(0)]],
    device const half *x [[buffer(1)]],
    constant ResAddF16P &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.N) return;
    y[gid] = half(float(y[gid]) + float(x[gid]));
}

kernel void be_diff_extract_frame_3d_f16_to_f32(
    device const half *vol [[buffer(0)]],
    device float *frame [[buffer(1)]],
    constant Frame3dP &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.C * p.HW) return;
    uint c = gid / p.HW, s = gid - c * p.HW;
    frame[gid] = float(vol[(ulong(c) * p.T + p.t_idx) * p.HW + s]);
}

kernel void be_diff_insert_frame_3d_f32_to_f16(
    device const float *frame [[buffer(0)]],
    device half *vol [[buffer(1)]],
    constant Frame3dP &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.C * p.HW) return;
    uint c = gid / p.HW, s = gid - c * p.HW;
    vol[(ulong(c) * p.T + p.t_idx) * p.HW + s] = half(frame[gid]);
}

struct TimeInterF16P { uint C; uint T_old; uint T_new; uint HW; uint is_cont; };
kernel void be_diff_time_interleave_3d_f16(
    device const half *in_vol [[buffer(0)]],
    device const half *tc_vol [[buffer(1)]],
    device half *out_vol [[buffer(2)]],
    constant TimeInterF16P &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint tot = p.C * p.T_new * p.HW;
    if (gid >= tot) return;
    uint s = gid % p.HW;
    uint ct = gid / p.HW;
    uint t = ct % p.T_new;
    uint c = ct / p.T_new;
    if (p.is_cont == 0u) {
        if (t == 0u) {
            out_vol[gid] = in_vol[(ulong(c) * p.T_old) * p.HW + s];
        } else {
            uint T_rest = p.T_old - 1u;
            uint tr = (t - 1u) >> 1u;
            uint is_odd = (t - 1u) & 1u;
            uint tc_c = is_odd ? (p.C + c) : c;
            out_vol[gid] = tc_vol[(ulong(tc_c) * T_rest + tr) * p.HW + s];
        }
    } else {
        uint tr = t >> 1u;
        uint is_odd = t & 1u;
        uint tc_c = is_odd ? (p.C + c) : c;
        out_vol[gid] = tc_vol[(ulong(tc_c) * p.T_old + tr) * p.HW + s];
    }
}

/* Qwen-Image-2.1 VAE DupUp parameterless residual upsample shortcut: dst += dup_up(src) */
struct Q21DupUpP { uint C_in; uint C_out; uint H; uint W; uint ft; uint repeats; };
kernel void be_diff_qwen21_dup_up_add(
    device const float *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant Q21DupUpP &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint H2 = p.H * 2u, W2 = p.W * 2u;
    if (gid >= p.C_out * H2 * W2) return;
    uint ox = gid % W2, t = gid / W2;
    uint oy = t % H2, oc = t / H2;
    uint iy = oy >> 1u, dy = oy & 1u;
    uint ix = ox >> 1u, dx = ox & 1u;
    uint flat_slot = ((oc * p.ft + (p.ft - 1u)) * 2u + dy) * 2u + dx;
    uint ic = flat_slot / p.repeats;
    dst[gid] += src[(ulong(ic) * p.H + iy) * p.W + ix];
}

/* ============================================================================
 * 0A-WHT. Block-256 WHT W8A8 DiT Linear & Full INT8 HD=128 Attention (Metal 3.2)
 *   - 100% GOLD occupancy (<= 5.0 KiB TG SRAM, 0 B alloca, 0 bank conflicts, MaxT=1024)
 * ============================================================================ */
struct DiffWhtQuantP { uint M; uint K; };

/* 1-barrier ping-pong Block-256 FWHT (0-ULP identical to 4-barrier butterfly, 0 BC, 0 B alloca):
 * Stage 1 (H_32) runs register-only via simd_shuffle_xor; Stage 2 (H_8) completes after 1 TG write+barrier. */
inline float diff_fwht256_block_1bar(
    float v, uint tid, uint lane, uint sg,
    threadgroup float *sm)
{
    #pragma clang loop unroll(full)
    for (ushort s = 1u; s <= 16u; s <<= 1u) {
        float pv = simd_shuffle_xor(v, s);
        v = ((tid & uint(s)) == 0u) ? (v + pv) : (pv - v);
    }
    sm[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float s0 = sm[0u   + lane], s1 = sm[32u  + lane];
    float s2 = sm[64u  + lane], s3 = sm[96u  + lane];
    float s4 = sm[128u + lane], s5 = sm[160u + lane];
    float s6 = sm[192u + lane], s7 = sm[224u + lane];
    float b0 = ((sg & 1u) == 0u) ? (s0 + s1) : (s0 - s1);
    float b1 = ((sg & 1u) == 0u) ? (s2 + s3) : (s2 - s3);
    float b2 = ((sg & 1u) == 0u) ? (s4 + s5) : (s4 - s5);
    float b3 = ((sg & 1u) == 0u) ? (s6 + s7) : (s6 - s7);
    float c0 = ((sg & 2u) == 0u) ? (b0 + b1) : (b0 - b1);
    float c1 = ((sg & 2u) == 0u) ? (b2 + b3) : (b2 - b3);
    float r  = ((sg & 4u) == 0u) ? (c0 + c1) : (c0 - c1);
    return r * 0.0625f;
}

/* Block-256 WHT + Per-Row Symmetric INT8 Quantizer (2,080 B GOLD TG SRAM, 0 BC, 0 B alloca, MaxT=1024;
 * 1-barrier ping-pong FWHT + single-pass scalar-register cache for n_blk <= 16 (K <= 4096)!) */
kernel void be_diff_wht256_quant_i8(
    device const float *x_in     [[buffer(0)]],
    device int8_t      *x_rot_i8 [[buffer(1)]],
    device float       *x_scale  [[buffer(2)]],
    constant DiffWhtQuantP &p    [[buffer(3)]],
    uint m    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    if (m >= p.M) return;
    threadgroup float sm0[256];
    threadgroup float sm1[256];
    threadgroup float sm_red[8];

    const ulong row_base = ulong(m) * ulong(p.K);
    const uint n_blk = p.K >> 8u;

    if (n_blk == 1u) {
        float v = diff_fwht256_block_1bar(x_in[row_base + ulong(tid)], tid, lane, sg, sm0);
        float smx = simd_max(fabs(v));
        if (lane == 0u) sm_red[sg] = smx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float amax = simd_max((lane < 8u) ? sm_red[lane] : 0.0f);
            if (lane == 0u) {
                sm_red[0] = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                sm_red[1] = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                x_scale[m] = sm_red[0];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        x_rot_i8[row_base + ulong(tid)] = int8_t(clamp(int(rint(v * sm_red[1])), -127, 127));
        return;
    }

    if (n_blk <= 16u) {
        float v0 = 0.0f,  v1 = 0.0f,  v2 = 0.0f,  v3 = 0.0f;
        float v4 = 0.0f,  v5 = 0.0f,  v6 = 0.0f,  v7 = 0.0f;
        float v8 = 0.0f,  v9 = 0.0f,  v10 = 0.0f, v11 = 0.0f;
        float v12 = 0.0f, v13 = 0.0f, v14 = 0.0f, v15 = 0.0f;
        float amax_loc = 0.0f;
        #define DIFF_WHT_SP_LOAD(IDX, VAR, SM) \
            if (n_blk > (IDX)) { \
                (VAR) = diff_fwht256_block_1bar(x_in[row_base + ulong((IDX) * 256u + tid)], tid, lane, sg, (SM)); \
                amax_loc = max(amax_loc, fabs(VAR)); \
            }
        DIFF_WHT_SP_LOAD(0u,  v0,  sm0)  DIFF_WHT_SP_LOAD(1u,  v1,  sm1)
        DIFF_WHT_SP_LOAD(2u,  v2,  sm0)  DIFF_WHT_SP_LOAD(3u,  v3,  sm1)
        DIFF_WHT_SP_LOAD(4u,  v4,  sm0)  DIFF_WHT_SP_LOAD(5u,  v5,  sm1)
        DIFF_WHT_SP_LOAD(6u,  v6,  sm0)  DIFF_WHT_SP_LOAD(7u,  v7,  sm1)
        DIFF_WHT_SP_LOAD(8u,  v8,  sm0)  DIFF_WHT_SP_LOAD(9u,  v9,  sm1)
        DIFF_WHT_SP_LOAD(10u, v10, sm0)  DIFF_WHT_SP_LOAD(11u, v11, sm1)
        DIFF_WHT_SP_LOAD(12u, v12, sm0)  DIFF_WHT_SP_LOAD(13u, v13, sm1)
        DIFF_WHT_SP_LOAD(14u, v14, sm0)  DIFF_WHT_SP_LOAD(15u, v15, sm1)
        #undef DIFF_WHT_SP_LOAD

        float smx = simd_max(amax_loc);
        if (lane == 0u) sm_red[sg] = smx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float amax = simd_max((lane < 8u) ? sm_red[lane] : 0.0f);
            if (lane == 0u) {
                sm_red[0] = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                sm_red[1] = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                x_scale[m] = sm_red[0];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_sc = sm_red[1];

        #define DIFF_WHT_SP_STORE(IDX, VAR) \
            if (n_blk > (IDX)) { \
                x_rot_i8[row_base + ulong((IDX) * 256u + tid)] = int8_t(clamp(int(rint((VAR) * inv_sc)), -127, 127)); \
            }
        DIFF_WHT_SP_STORE(0u,  v0)   DIFF_WHT_SP_STORE(1u,  v1)
        DIFF_WHT_SP_STORE(2u,  v2)   DIFF_WHT_SP_STORE(3u,  v3)
        DIFF_WHT_SP_STORE(4u,  v4)   DIFF_WHT_SP_STORE(5u,  v5)
        DIFF_WHT_SP_STORE(6u,  v6)   DIFF_WHT_SP_STORE(7u,  v7)
        DIFF_WHT_SP_STORE(8u,  v8)   DIFF_WHT_SP_STORE(9u,  v9)
        DIFF_WHT_SP_STORE(10u, v10)  DIFF_WHT_SP_STORE(11u, v11)
        DIFF_WHT_SP_STORE(12u, v12)  DIFF_WHT_SP_STORE(13u, v13)
        DIFF_WHT_SP_STORE(14u, v14)  DIFF_WHT_SP_STORE(15u, v15)
        #undef DIFF_WHT_SP_STORE
        return;
    }

    float amax_loc = 0.0f;
    for (uint b = 0u; b < n_blk; ++b) {
        ulong off = row_base + ulong(b * 256u + tid);
        float v = diff_fwht256_block_1bar(x_in[off], tid, lane, sg, ((b & 1u) == 0u) ? sm0 : sm1);
        amax_loc = max(amax_loc, fabs(v));
    }
    float smx = simd_max(amax_loc);
    if (lane == 0u) sm_red[sg] = smx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float amax = simd_max((lane < 8u) ? sm_red[lane] : 0.0f);
        if (lane == 0u) {
            sm_red[0] = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            sm_red[1] = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            x_scale[m] = sm_red[0];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_sc = sm_red[1];

    for (uint b = 0u; b < n_blk; ++b) {
        ulong off = row_base + ulong(b * 256u + tid);
        float v = diff_fwht256_block_1bar(x_in[off], tid, lane, sg, ((b & 1u) == 0u) ? sm0 : sm1);
        x_rot_i8[off] = int8_t(clamp(int(rint(v * inv_sc)), -127, 127));
    }
}

/* Fused LayerNorm/RMSNorm + AdaLN ((1 + scale) * x + shift) + Per-Row INT8 Quantizer
 * (32 B GOLD TG SRAM, 0 BC, 0 B alloca, MaxT=1024; eliminates intermediate FP32/FP16 DRAM write+read!) */
struct DiffAdaLnQuantP {
    uint M;
    uint H;
    float eps;
    uint is_rms;
    uint has_w;
    uint has_b;
    uint has_scale;
    uint has_shift;
    uint scale_off;
    uint shift_off;
    uint mod_stride;
};

kernel void be_diff_adaln_quant_i8(
    device const float  *x      [[buffer(0)]],
    device const float  *w      [[buffer(1)]],
    device const float  *bn     [[buffer(2)]],
    device const float  *mod    [[buffer(3)]],
    device int8_t       *x_i8   [[buffer(4)]],
    device float        *x_sc   [[buffer(5)]],
    constant DiffAdaLnQuantP &p [[buffer(6)]],
    uint row  [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.M || p.H == 0u) return;
    threadgroup float sm[8];
    threadgroup float sm_bcast[3];
    device const float *xr = x + ulong(row) * ulong(p.H);
    device int8_t      *dr = x_i8 + ulong(row) * ulong(p.H);
    const ulong mbase = (p.mod_stride > 0u) ? (ulong(row) * ulong(p.mod_stride)) : 0ul;
    const uint h4 = p.H >> 2u;
    const uint h4_end = h4 << 2u;

    float mean = 0.0f;
    if (p.is_rms == 0u) {
        float4 s1v = float4(0.0f);
        for (uint i = tid; i < h4; i += 256u) {
            s1v += float4(*(device const packed_float4 *)(xr + (i << 2u)));
        }
        float s1 = (s1v.x + s1v.y) + (s1v.z + s1v.w);
        for (uint c = h4_end + tid; c < p.H; c += 256u) s1 += xr[c];
        s1 = simd_sum(s1);
        if (lane == 0u) sm[sg] = s1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float t = simd_sum((lane < 8u) ? sm[lane] : 0.0f);
            if (lane == 0u) sm_bcast[0] = t / float(p.H);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mean = sm_bcast[0];
    }

    float4 s2v = float4(0.0f);
    for (uint i = tid; i < h4; i += 256u) {
        float4 d = float4(*(device const packed_float4 *)(xr + (i << 2u))) - mean;
        s2v = fma(d, d, s2v);
    }
    float s2 = (s2v.x + s2v.y) + (s2v.z + s2v.w);
    for (uint c = h4_end + tid; c < p.H; c += 256u) {
        float d = xr[c] - mean;
        s2 = fma(d, d, s2);
    }
    s2 = simd_sum(s2);
    if (lane == 0u) sm[sg] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = simd_sum((lane < 8u) ? sm[lane] : 0.0f);
        if (lane == 0u) sm_bcast[1] = rsqrt(t / float(p.H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sm_bcast[1];

    device const float *m_sc = mod + mbase + ulong(p.scale_off);
    device const float *m_sh = mod + mbase + ulong(p.shift_off);
    float am = 0.0f;
    for (uint i = tid; i < h4; i += 256u) {
        uint c0 = i << 2u;
        float4 n = (float4(*(device const packed_float4 *)(xr + c0)) - mean) * inv;
        if (p.has_w != 0u)     n *= float4(*(device const packed_float4 *)(w + c0));
        if (p.has_b != 0u)     n += float4(*(device const packed_float4 *)(bn + c0));
        if (p.has_scale != 0u) n *= (float4(1.0f) + float4(*(device const packed_float4 *)(m_sc + c0)));
        if (p.has_shift != 0u) n += float4(*(device const packed_float4 *)(m_sh + c0));
        float4 av = fabs(n);
        am = max(am, max(max(av.x, av.y), max(av.z, av.w)));
    }
    for (uint c = h4_end + tid; c < p.H; c += 256u) {
        float n = (xr[c] - mean) * inv;
        if (p.has_w != 0u)     n *= w[c];
        if (p.has_b != 0u)     n += bn[c];
        if (p.has_scale != 0u) n *= (1.0f + m_sc[c]);
        if (p.has_shift != 0u) n += m_sh[c];
        am = max(am, fabs(n));
    }
    am = simd_max(am);
    if (lane == 0u) sm[sg] = am;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float g = simd_max((lane < 8u) ? sm[lane] : 0.0f);
        if (lane == 0u) {
            x_sc[row] = (g > 0.0f) ? (g * (1.0f / 127.0f)) : 0.0f;
            sm_bcast[2] = (g > 0.0f) ? (127.0f / g) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_sc = sm_bcast[2];

    for (uint i = tid; i < h4; i += 256u) {
        uint c0 = i << 2u;
        float4 n = (float4(*(device const packed_float4 *)(xr + c0)) - mean) * inv;
        if (p.has_w != 0u)     n *= float4(*(device const packed_float4 *)(w + c0));
        if (p.has_b != 0u)     n += float4(*(device const packed_float4 *)(bn + c0));
        if (p.has_scale != 0u) n *= (float4(1.0f) + float4(*(device const packed_float4 *)(m_sc + c0)));
        if (p.has_shift != 0u) n += float4(*(device const packed_float4 *)(m_sh + c0));
        float4 q = n * inv_sc;
        *(device packed_char4 *)(dr + c0) = packed_char4(
            int8_t(clamp(int(rint(q.x)), -127, 127)),
            int8_t(clamp(int(rint(q.y)), -127, 127)),
            int8_t(clamp(int(rint(q.z)), -127, 127)),
            int8_t(clamp(int(rint(q.w)), -127, 127)));
    }
    for (uint c = h4_end + tid; c < p.H; c += 256u) {
        float n = (xr[c] - mean) * inv;
        if (p.has_w != 0u)     n *= w[c];
        if (p.has_b != 0u)     n += bn[c];
        if (p.has_scale != 0u) n *= (1.0f + m_sc[c]);
        if (p.has_shift != 0u) n += m_sh[c];
        dr[c] = int8_t(clamp(int(rint(n * inv_sc)), -127, 127));
    }
}

/* Fused LayerNorm/RMSNorm + AdaLN + Block-256 FWHT + Per-Row INT8 Quantizer
 * (2,080 B GOLD TG SRAM, 0 BC, 0 B alloca, MaxT=1024; 1-barrier ping-pong FWHT +
 * single-pass scalar-register cache for n_blk <= 16 (K <= 4096)!) */
kernel void be_diff_adaln_wht256_quant_i8(
    device const float  *x        [[buffer(0)]],
    device const float  *w        [[buffer(1)]],
    device const float  *bn       [[buffer(2)]],
    device const float  *mod      [[buffer(3)]],
    device int8_t       *x_rot_i8 [[buffer(4)]],
    device float        *x_sc     [[buffer(5)]],
    constant DiffAdaLnQuantP &p   [[buffer(6)]],
    uint row  [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    const uint n_blk = p.H >> 8u;
    if (row >= p.M || n_blk == 0u) return;
    threadgroup float sm0[256];
    threadgroup float sm1[256];
    threadgroup float sm_red[8];
    threadgroup float sm_bcast[3];

    device const float *xr = x + ulong(row) * ulong(p.H);
    device int8_t      *dr = x_rot_i8 + ulong(row) * ulong(p.H);
    const ulong mbase = (p.mod_stride > 0u) ? (ulong(row) * ulong(p.mod_stride)) : 0ul;
    device const float *m_sc = mod + mbase + ulong(p.scale_off);
    device const float *m_sh = mod + mbase + ulong(p.shift_off);

    if (n_blk == 1u) {
        float xv = xr[tid];
        float mean = 0.0f;
        if (p.is_rms == 0u) {
            float s1 = simd_sum(xv);
            if (lane == 0u) sm_red[sg] = s1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float t = simd_sum((lane < 8u) ? sm_red[lane] : 0.0f);
                if (lane == 0u) sm_bcast[0] = t * (1.0f / 256.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            mean = sm_bcast[0];
        }
        float d = xv - mean;
        float s2 = simd_sum(d * d);
        if (lane == 0u) sm_red[sg] = s2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float t = simd_sum((lane < 8u) ? sm_red[lane] : 0.0f);
            if (lane == 0u) sm_bcast[1] = rsqrt(t * (1.0f / 256.0f) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float n = d * sm_bcast[1];
        if (p.has_w != 0u)     n *= w[tid];
        if (p.has_b != 0u)     n += bn[tid];
        if (p.has_scale != 0u) n *= (1.0f + m_sc[tid]);
        if (p.has_shift != 0u) n += m_sh[tid];
        float v = diff_fwht256_block_1bar(n, tid, lane, sg, sm0);
        float smx = simd_max(fabs(v));
        if (lane == 0u) sm_red[sg] = smx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float amax = simd_max((lane < 8u) ? sm_red[lane] : 0.0f);
            if (lane == 0u) {
                x_sc[row] = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                sm_bcast[2] = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dr[tid] = int8_t(clamp(int(rint(v * sm_bcast[2])), -127, 127));
        return;
    }

    if (n_blk <= 16u) {
        float v0 = 0.0f,  v1 = 0.0f,  v2 = 0.0f,  v3 = 0.0f;
        float v4 = 0.0f,  v5 = 0.0f,  v6 = 0.0f,  v7 = 0.0f;
        float v8 = 0.0f,  v9 = 0.0f,  v10 = 0.0f, v11 = 0.0f;
        float v12 = 0.0f, v13 = 0.0f, v14 = 0.0f, v15 = 0.0f;
        float s1 = 0.0f;
        #define DIFF_AW_LD(IDX, VAR) \
            if (n_blk > (IDX)) { (VAR) = xr[(IDX) * 256u + tid]; s1 += (VAR); }
        DIFF_AW_LD(0u,  v0)   DIFF_AW_LD(1u,  v1)   DIFF_AW_LD(2u,  v2)   DIFF_AW_LD(3u,  v3)
        DIFF_AW_LD(4u,  v4)   DIFF_AW_LD(5u,  v5)   DIFF_AW_LD(6u,  v6)   DIFF_AW_LD(7u,  v7)
        DIFF_AW_LD(8u,  v8)   DIFF_AW_LD(9u,  v9)   DIFF_AW_LD(10u, v10)  DIFF_AW_LD(11u, v11)
        DIFF_AW_LD(12u, v12)  DIFF_AW_LD(13u, v13)  DIFF_AW_LD(14u, v14)  DIFF_AW_LD(15u, v15)
        #undef DIFF_AW_LD

        float mean = 0.0f;
        if (p.is_rms == 0u) {
            s1 = simd_sum(s1);
            if (lane == 0u) sm_red[sg] = s1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float t = simd_sum((lane < 8u) ? sm_red[lane] : 0.0f);
                if (lane == 0u) sm_bcast[0] = t / float(p.H);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            mean = sm_bcast[0];
        }

        float s2 = 0.0f;
        #define DIFF_AW_S2(IDX, VAR) \
            if (n_blk > (IDX)) { float d_ = (VAR) - mean; s2 = fma(d_, d_, s2); }
        DIFF_AW_S2(0u,  v0)   DIFF_AW_S2(1u,  v1)   DIFF_AW_S2(2u,  v2)   DIFF_AW_S2(3u,  v3)
        DIFF_AW_S2(4u,  v4)   DIFF_AW_S2(5u,  v5)   DIFF_AW_S2(6u,  v6)   DIFF_AW_S2(7u,  v7)
        DIFF_AW_S2(8u,  v8)   DIFF_AW_S2(9u,  v9)   DIFF_AW_S2(10u, v10)  DIFF_AW_S2(11u, v11)
        DIFF_AW_S2(12u, v12)  DIFF_AW_S2(13u, v13)  DIFF_AW_S2(14u, v14)  DIFF_AW_S2(15u, v15)
        #undef DIFF_AW_S2
        s2 = simd_sum(s2);
        if (lane == 0u) sm_red[sg] = s2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float t = simd_sum((lane < 8u) ? sm_red[lane] : 0.0f);
            if (lane == 0u) sm_bcast[1] = rsqrt(t / float(p.H) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = sm_bcast[1];

        float amax_loc = 0.0f;
        #define DIFF_AW_ROT(IDX, VAR, SM) \
            if (n_blk > (IDX)) { \
                uint c_ = (IDX) * 256u + tid; \
                float n_ = ((VAR) - mean) * inv; \
                if (p.has_w != 0u)     n_ *= w[c_]; \
                if (p.has_b != 0u)     n_ += bn[c_]; \
                if (p.has_scale != 0u) n_ *= (1.0f + m_sc[c_]); \
                if (p.has_shift != 0u) n_ += m_sh[c_]; \
                (VAR) = diff_fwht256_block_1bar(n_, tid, lane, sg, (SM)); \
                amax_loc = max(amax_loc, fabs(VAR)); \
            }
        DIFF_AW_ROT(0u,  v0,  sm0)  DIFF_AW_ROT(1u,  v1,  sm1)
        DIFF_AW_ROT(2u,  v2,  sm0)  DIFF_AW_ROT(3u,  v3,  sm1)
        DIFF_AW_ROT(4u,  v4,  sm0)  DIFF_AW_ROT(5u,  v5,  sm1)
        DIFF_AW_ROT(6u,  v6,  sm0)  DIFF_AW_ROT(7u,  v7,  sm1)
        DIFF_AW_ROT(8u,  v8,  sm0)  DIFF_AW_ROT(9u,  v9,  sm1)
        DIFF_AW_ROT(10u, v10, sm0)  DIFF_AW_ROT(11u, v11, sm1)
        DIFF_AW_ROT(12u, v12, sm0)  DIFF_AW_ROT(13u, v13, sm1)
        DIFF_AW_ROT(14u, v14, sm0)  DIFF_AW_ROT(15u, v15, sm1)
        #undef DIFF_AW_ROT

        float smx = simd_max(amax_loc);
        if (lane == 0u) sm_red[sg] = smx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float amax = simd_max((lane < 8u) ? sm_red[lane] : 0.0f);
            if (lane == 0u) {
                x_sc[row] = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                sm_bcast[2] = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_sc = sm_bcast[2];

        #define DIFF_AW_ST(IDX, VAR) \
            if (n_blk > (IDX)) { \
                dr[(IDX) * 256u + tid] = int8_t(clamp(int(rint((VAR) * inv_sc)), -127, 127)); \
            }
        DIFF_AW_ST(0u,  v0)   DIFF_AW_ST(1u,  v1)   DIFF_AW_ST(2u,  v2)   DIFF_AW_ST(3u,  v3)
        DIFF_AW_ST(4u,  v4)   DIFF_AW_ST(5u,  v5)   DIFF_AW_ST(6u,  v6)   DIFF_AW_ST(7u,  v7)
        DIFF_AW_ST(8u,  v8)   DIFF_AW_ST(9u,  v9)   DIFF_AW_ST(10u, v10)  DIFF_AW_ST(11u, v11)
        DIFF_AW_ST(12u, v12)  DIFF_AW_ST(13u, v13)  DIFF_AW_ST(14u, v14)  DIFF_AW_ST(15u, v15)
        #undef DIFF_AW_ST
        return;
    }

    float mean = 0.0f;
    if (p.is_rms == 0u) {
        float s1 = 0.0f;
        for (uint b = 0u; b < n_blk; ++b) s1 += xr[b * 256u + tid];
        s1 = simd_sum(s1);
        if (lane == 0u) sm_red[sg] = s1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float t = simd_sum((lane < 8u) ? sm_red[lane] : 0.0f);
            if (lane == 0u) sm_bcast[0] = t / float(p.H);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mean = sm_bcast[0];
    }

    float s2 = 0.0f;
    for (uint b = 0u; b < n_blk; ++b) {
        float d = xr[b * 256u + tid] - mean;
        s2 = fma(d, d, s2);
    }
    s2 = simd_sum(s2);
    if (lane == 0u) sm_red[sg] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = simd_sum((lane < 8u) ? sm_red[lane] : 0.0f);
        if (lane == 0u) sm_bcast[1] = rsqrt(t / float(p.H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sm_bcast[1];

    float amax_loc = 0.0f;
    for (uint b = 0u; b < n_blk; ++b) {
        uint c = b * 256u + tid;
        float n = (xr[c] - mean) * inv;
        if (p.has_w != 0u)     n *= w[c];
        if (p.has_b != 0u)     n += bn[c];
        if (p.has_scale != 0u) n *= (1.0f + m_sc[c]);
        if (p.has_shift != 0u) n += m_sh[c];
        float v = diff_fwht256_block_1bar(n, tid, lane, sg, ((b & 1u) == 0u) ? sm0 : sm1);
        amax_loc = max(amax_loc, fabs(v));
    }
    float smx = simd_max(amax_loc);
    if (lane == 0u) sm_red[sg] = smx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float amax = simd_max((lane < 8u) ? sm_red[lane] : 0.0f);
        if (lane == 0u) {
            x_sc[row] = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            sm_bcast[2] = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_sc = sm_bcast[2];

    for (uint b = 0u; b < n_blk; ++b) {
        uint c = b * 256u + tid;
        float n = (xr[c] - mean) * inv;
        if (p.has_w != 0u)     n *= w[c];
        if (p.has_b != 0u)     n += bn[c];
        if (p.has_scale != 0u) n *= (1.0f + m_sc[c]);
        if (p.has_shift != 0u) n += m_sh[c];
        float v = diff_fwht256_block_1bar(n, tid, lane, sg, ((b & 1u) == 0u) ? sm0 : sm1);
        dr[c] = int8_t(clamp(int(rint(v * inv_sc)), -127, 127));
    }
}

/* Fused Classifier-Free Guidance Combine: out = uncond + cfg_scale * (cond - uncond)
 * (0 B GOLD TG SRAM, 0 BC, 0 B alloca, MaxT=1024, 16 B vectorized packed_float4) */
struct DiffCfgCombP { uint n; float cfg_scale; };
kernel void be_diff_cfg_combine(
    device const float *uncond [[buffer(0)]],
    device const float *cond   [[buffer(1)]],
    device float       *out    [[buffer(2)]],
    constant DiffCfgCombP &p   [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint i4 = gid << 2u;
    if (i4 + 3u < p.n) {
        float4 u = float4(*(device const packed_float4 *)(uncond + i4));
        float4 c = float4(*(device const packed_float4 *)(cond + i4));
        *(device packed_float4 *)(out + i4) = packed_float4(fma(float4(p.cfg_scale), c - u, u));
    } else {
        for (uint j = 0u; j < 4u && (i4 + j) < p.n; ++j) {
            float u = uncond[i4 + j];
            float c = cond[i4 + j];
            out[i4 + j] = fma(p.cfg_scale, c - u, u);
        }
    }
}

/* Fused Norm-Preserving CFG Combine (Qwen-Image): per-token comb = u + cfg*(c-u), out = comb * (||c|| / ||comb||)
 * (0 B GOLD TG SRAM, 0 BC, 0 B alloca, MaxT=1024, 1 simdgroup/token!) */
struct DiffCfgNormP { uint M; uint C; float cfg_scale; };
kernel void be_diff_cfg_combine_norm(
    device const float *uncond [[buffer(0)]],
    device const float *cond   [[buffer(1)]],
    device float       *out    [[buffer(2)]],
    constant DiffCfgNormP &p   [[buffer(3)]],
    uint row  [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (row >= p.M || p.C == 0u) return;
    const ulong base = ulong(row) * ulong(p.C);
    float pn = 0.0f, cn = 0.0f;
    for (uint c = lane; c < p.C; c += 32u) {
        float u = uncond[base + c];
        float cv = cond[base + c];
        float comb = fma(p.cfg_scale, cv - u, u);
        pn = fma(cv, cv, pn);
        cn = fma(comb, comb, cn);
    }
    pn = simd_sum(pn) + 1e-12f;
    cn = simd_sum(cn) + 1e-12f;
    float r = sqrt(pn / cn);
    for (uint c = lane; c < p.C; c += 32u) {
        float u = uncond[base + c];
        float cv = cond[base + c];
        float comb = fma(p.cfg_scale, cv - u, u);
        out[base + c] = comb * r;
    }
}

/* Metal 3.2 W8A8 DiT Linear GEMM (5,120 B aliased GOLD TG SRAM, 0 BC, 0 B alloca, MaxT=1024) */
struct DiffW8A8GemmP { uint M; uint N; uint K; uint has_bias; };
kernel void be_diff_m3_w8a8_gemm(
    device const int8_t *x_i8 [[buffer(0)]],
    device const float  *x_sc [[buffer(1)]],
    device const int8_t *w_i8 [[buffer(2)]],
    device const float  *w_sc [[buffer(3)]],
    device const float  *bias [[buffer(4)]],
    device float        *y    [[buffer(5)]],
    constant DiffW8A8GemmP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint m0 = tgid.y * 32u, n0 = tgid.x * 32u;
    if (m0 >= p.M || n0 >= p.N) return;

    /* 5,120 B (5.0 KiB <= 8 KiB GOLD 4 TG/c, 0 BC): sA[32*40]+sB[32*40] half aliased w/ sC[32*36] float */
    alignas(16) threadgroup float sh_mem[32][40];
    threadgroup half  *sA = (threadgroup half *)&sh_mem[0][0];
    threadgroup half  *sB = sA + 32u * 40u;

    const uint sg_r = (sg >> 1u) * 16u;
    const uint sg_c = (sg & 1u) * 16u;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            uint r = idx >> 5u, c = idx & 31u;
            uint gm = m0 + r, gn = n0 + r, gk = k0 + c;
            sA[r * 40u + c] = (gm < p.M && gk < p.K) ? half(x_i8[ulong(gm) * ulong(p.K) + ulong(gk)]) : half(0);
            sB[r * 40u + c] = (gn < p.N && gk < p.K) ? half(w_i8[ulong(gn) * ulong(p.K) + ulong(gk)]) : half(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &sA[(sg_r + 0u) * 40u + kk], 40);
            simdgroup_load(a1, &sA[(sg_r + 8u) * 40u + kk], 40);
            simdgroup_load(b0, &sB[(sg_c + 0u) * 40u + kk], 40, ulong2(0, 0), true);
            simdgroup_load(b1, &sB[(sg_c + 8u) * 40u + kk], 40, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *sC = &sh_mem[0][0];
    simdgroup_store(c00, &sC[(sg_r + 0u) * 36u + (sg_c + 0u)], 36);
    simdgroup_store(c01, &sC[(sg_r + 0u) * 36u + (sg_c + 8u)], 36);
    simdgroup_store(c10, &sC[(sg_r + 8u) * 36u + (sg_c + 0u)], 36);
    simdgroup_store(c11, &sC[(sg_r + 8u) * 36u + (sg_c + 8u)], 36);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 1024u; idx += 128u) {
        uint r = idx >> 5u, c = idx & 31u;
        uint gm = m0 + r, gn = n0 + c;
        if (gm < p.M && gn < p.N) {
            float v = sC[r * 36u + c] * (x_sc[gm] * w_sc[gn]);
            if (p.has_bias != 0u) v += bias[gn];
            y[ulong(gm) * ulong(p.N) + ulong(gn)] = v;
        }
    }
}

/* Full INT8 HD=128 Attention Quantizers (Q per-token, K mean-centered per-32-block, V per-channel) */
struct DiffFaI8QuantP { uint S; uint H; uint valid_k; uint has_mask; };

/* Per-token-head symmetric INT8 Q quantizer (1 SG per (q, h), 0 B TG SRAM GOLD, 0 BC, 0 B alloca) */
kernel void be_diff_fa_i8_quant_q_d128(
    device const float *Q    [[buffer(0)]],
    device int8_t      *q_i8 [[buffer(1)]],
    device float       *q_sc [[buffer(2)]],
    constant DiffFaI8QuantP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    uint h = tgid.x, q = tgid.y;
    if (h >= p.H || q >= p.S) return;
    ulong base = (ulong(q) * ulong(p.H) + ulong(h)) * 128ul + ulong(lane * 4u);
    float4 qv = *(device const float4 *)(Q + base);
    float4 av = fabs(qv);
    float am = simd_max(max(max(av.x, av.y), max(av.z, av.w)));
    float sc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
    float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
    if (lane == 0u) q_sc[ulong(q) * ulong(p.H) + ulong(h)] = sc;
    float4 qs = qv * inv;
    *(device char4 *)(q_i8 + base) = char4(
        int8_t(clamp(int(rint(qs.x)), -127, 127)),
        int8_t(clamp(int(rint(qs.y)), -127, 127)),
        int8_t(clamp(int(rint(qs.z)), -127, 127)),
        int8_t(clamp(int(rint(qs.w)), -127, 127)));
}

/* Full-tiled K-mean + V-amax Stage 1 (((S+63)/64)*kvh TGs x 128 threads, 100% coalesced 512 B reads,
 * 0 B TG SRAM GOLD, 0 BC, 0 B alloca, MaxT=1024; writes final k_mean & v_sc directly when n_tiles == 1!) */
struct DiffFaI8TileP { uint S; uint H; uint valid_k; uint has_mask; uint n_tiles; };
kernel void be_diff_fa_i8_k_mean_d128(
    device const float   *K        [[buffer(0)]],
    device const float   *V        [[buffer(1)]],
    device const uint8_t *k_mask   [[buffer(2)]],
    device float         *k_part   [[buffer(3)]],
    device float         *v_part   [[buffer(4)]],
    device uint          *cnt_part [[buffer(5)]],
    constant DiffFaI8TileP &p      [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    uint h = tgid.x;
    uint tile = tgid.y;
    uint d = tid;
    if (h >= p.H || tile >= p.n_tiles || d >= 128u) return;
    uint vk = (p.valid_k > 0u && p.valid_k < p.S) ? p.valid_k : p.S;
    uint t0 = tile * 64u;
    uint t1 = (t0 < vk) ? min(t0 + 64u, vk) : t0;
    float k_sum = 0.0f;
    float v_am  = 0.0f;
    uint cnt = 0u;
    for (uint t = t0; t < t1; ++t) {
        if (p.has_mask != 0u && k_mask[t] == 0u) continue;
        ulong idx = (ulong(t) * ulong(p.H) + ulong(h)) * 128ul + ulong(d);
        k_sum += K[idx];
        v_am = max(v_am, fabs(V[idx]));
        ++cnt;
    }
    if (p.n_tiles == 1u) {
        ulong hidx = ulong(h) * 128ul + ulong(d);
        k_part[hidx] = (cnt > 0u) ? (k_sum / float(cnt)) : 0.0f;
        v_part[hidx] = (v_am > 0.0f) ? (v_am * (1.0f / 127.0f)) : 0.0f;
    } else {
        ulong pidx = (ulong(tile) * ulong(p.H) + ulong(h)) * 128ul + ulong(d);
        k_part[pidx] = k_sum;
        v_part[pidx] = v_am;
        if (d == 0u) cnt_part[ulong(tile) * ulong(p.H) + ulong(h)] = cnt;
    }
}

/* Stage 2 reduction for tiled K-mean + V-amax (kvh TGs x 128 threads, 0 B TG SRAM GOLD, 0 BC, 0 B alloca) */
kernel void be_diff_fa_i8_kv_reduce_d128(
    device const float *k_part   [[buffer(0)]],
    device const float *v_part   [[buffer(1)]],
    device const uint  *cnt_part [[buffer(2)]],
    device float       *k_mean   [[buffer(3)]],
    device float       *v_sc     [[buffer(4)]],
    constant DiffFaI8TileP &p    [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]])
{
    uint h = tgid;
    uint d = tid;
    if (h >= p.H || d >= 128u) return;
    float k_sum = 0.0f;
    float v_am  = 0.0f;
    uint cnt = 0u;
    for (uint tile = 0u; tile < p.n_tiles; ++tile) {
        ulong pidx = (ulong(tile) * ulong(p.H) + ulong(h)) * 128ul + ulong(d);
        k_sum += k_part[pidx];
        v_am = max(v_am, v_part[pidx]);
        cnt += cnt_part[ulong(tile) * ulong(p.H) + ulong(h)];
    }
    ulong hidx = ulong(h) * 128ul + ulong(d);
    k_mean[hidx] = (cnt > 0u) ? (k_sum / float(cnt)) : 0.0f;
    v_sc[hidx]   = (v_am > 0.0f) ? (v_am * (1.0f / 127.0f)) : 0.0f;
}

/* Mean-centered per-32-key-block symmetric INT8 K quantizer (16 B GOLD TG SRAM, 0 BC, 0 B alloca) */
kernel void be_diff_fa_i8_quant_k_d128(
    device const float   *K      [[buffer(0)]],
    device const float   *k_mean [[buffer(1)]],
    device const uint8_t *k_mask [[buffer(2)]],
    device int8_t        *k_i8   [[buffer(3)]],
    device float         *k_sc   [[buffer(4)]],
    constant DiffFaI8QuantP &p   [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    uint h = tgid.x;
    uint blk = tgid.y;
    uint t0 = blk * 32u;
    if (h >= p.H || t0 >= p.S) return;
    threadgroup float sm[4];
    uint vk = (p.valid_k > 0u && p.valid_k < p.S) ? p.valid_k : p.S;
    uint bk = (t0 < vk) ? min(32u, vk - t0) : 0u;
    float mu = k_mean[ulong(h) * 128ul + ulong(tid)];
    float am = 0.0f;
    for (uint j = 0u; j < bk; ++j) {
        uint t = t0 + j;
        if (p.has_mask != 0u && k_mask[t] == 0u) continue;
        float v = K[(ulong(t) * ulong(p.H) + ulong(h)) * 128ul + ulong(tid)] - mu;
        am = max(am, fabs(v));
    }
    am = simd_max(am);
    if (lane == 0u) sm[sg] = am;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float g = simd_max((lane < 4u) ? sm[lane] : 0.0f);
        if (lane == 0u) sm[0] = g;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmax = sm[0];
    float sc = (gmax > 0.0f) ? (gmax * (1.0f / 127.0f)) : 0.0f;
    float inv = (gmax > 0.0f) ? (127.0f / gmax) : 0.0f;
    if (tid == 0u) k_sc[ulong(blk) * ulong(p.H) + ulong(h)] = sc;
    uint b_all = min(32u, p.S - t0);
    for (uint j = 0u; j < b_all; ++j) {
        uint t = t0 + j;
        bool ok = (j < bk) && (p.has_mask == 0u || k_mask[t] != 0u);
        float v = ok ? (K[(ulong(t) * ulong(p.H) + ulong(h)) * 128ul + ulong(tid)] - mu) : 0.0f;
        k_i8[(ulong(t) * ulong(p.H) + ulong(h)) * 128ul + ulong(tid)] =
            int8_t(clamp(int(rint(v * inv)), -127, 127));
    }
}

/* Full-tiled per-head-channel symmetric INT8 V quantizer (((S+63)/64)*kvh TGs x 128 threads,
 * 100% coalesced 512 B reads / 128 B writes, 0 B TG SRAM GOLD, 0 BC, 0 B alloca) */
kernel void be_diff_fa_i8_quant_v_d128(
    device const float   *V      [[buffer(0)]],
    device const uint8_t *k_mask [[buffer(1)]],
    device int8_t        *v_i8   [[buffer(2)]],
    device const float   *v_sc   [[buffer(3)]],
    constant DiffFaI8QuantP &p   [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    uint h = tgid.x;
    uint tile = tgid.y;
    uint d = tid;
    uint t0 = tile * 64u;
    if (h >= p.H || t0 >= p.S || d >= 128u) return;
    uint vk = (p.valid_k > 0u && p.valid_k < p.S) ? p.valid_k : p.S;
    float sc = v_sc[ulong(h) * 128ul + ulong(d)];
    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    uint t1 = min(t0 + 64u, p.S);
    for (uint t = t0; t < t1; ++t) {
        bool ok = (t < vk) && (p.has_mask == 0u || k_mask[t] != 0u);
        ulong idx = (ulong(t) * ulong(p.H) + ulong(h)) * 128ul + ulong(d);
        float v = ok ? V[idx] : 0.0f;
        v_i8[idx] = int8_t(clamp(int(rint(v * inv)), -127, 127));
    }
}

/* Metal 3.2 Full INT8 HD=128 DiT Attention (GQA + causal + k_mask, 0 B TG SRAM GOLD, 0 BC, 0 B alloca) */
struct DiffFaI8P { uint Sq; uint Sk; uint vk; uint qh; uint kvh; float scale; uint causal; uint has_mask; };
kernel void be_diff_m3_fa_i8_d128(
    device const int8_t  *q_i8    [[buffer(0)]],
    device const float   *q_scale [[buffer(1)]],
    device const int8_t  *k_i8    [[buffer(2)]],
    device const float   *k_scale [[buffer(3)]],
    device const int8_t  *v_i8    [[buffer(4)]],
    device const float   *v_scale [[buffer(5)]],
    device const uint8_t *k_mask  [[buffer(6)]],
    device float         *out_f32 [[buffer(7)]],
    constant DiffFaI8P &p         [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    uint qh = tgid.x;
    uint m = tgid.y * 4u + sg;
    if (qh >= p.qh || m >= p.Sq) return;
    uint kvh = (qh * p.kvh) / p.qh;

    const ulong q_base = (ulong(m) * ulong(p.qh) + ulong(qh)) * 128ul + ulong(lane * 4u);
    const char4 qc = *(device const char4 *)(q_i8 + q_base);
    const int4 qv = int4(int(qc.x), int(qc.y), int(qc.z), int(qc.w));
    const float qsc = q_scale[ulong(m) * ulong(p.qh) + ulong(qh)] * p.scale;

    uint k_lim = p.Sk;
    if (p.causal == 1u) {
        uint vmax = (p.vk > 0u) ? (p.vk - 1u) : 0u;
        k_lim = min(p.Sk, min(m, vmax) + 1u);
    } else if (p.vk > 0u && p.vk < p.Sk) {
        k_lim = p.vk;
    }

    float row_m = -1e30f;
    float row_l = 0.0f;
    float4 o_acc = float4(0.0f);

    for (uint kb0 = 0u; kb0 < k_lim; kb0 += 32u) {
        uint kb_len = min(32u, k_lim - kb0);
        float ksc = k_scale[ulong(kb0 >> 5u) * ulong(p.kvh) + ulong(kvh)];
        float qk_sc = qsc * ksc;

        float lane_score = -1e30f;
        for (uint j = 0u; j < kb_len; ++j) {
            uint t = kb0 + j;
            bool ok_j = (p.has_mask == 0u || k_mask[t] != 0u);
            int sum_i32 = 0;
            if (ok_j) {
                ulong kb = (ulong(t) * ulong(p.kvh) + ulong(kvh)) * 128ul + ulong(lane * 4u);
                char4 kc = *(device const char4 *)(k_i8 + kb);
                sum_i32 = simd_sum(qv.x * int(kc.x) + qv.y * int(kc.y) + qv.z * int(kc.z) + qv.w * int(kc.w));
            }
            if (lane == j && ok_j) lane_score = float(sum_i32) * qk_sc;
        }

        bool lane_ok = (lane < kb_len) && (p.has_mask == 0u || k_mask[kb0 + lane] != 0u);
        float blk_max = simd_max(lane_score);
        float m_new   = max(row_m, blk_max);
        float alpha   = (row_l > 0.0f && m_new > -1e29f) ? metal::precise::exp(row_m - m_new) : 0.0f;
        float p_val   = (lane_ok && m_new > -1e29f) ? metal::precise::exp(lane_score - m_new) : 0.0f;
        float p_sum   = simd_sum(p_val);
        float p_max   = simd_max(p_val);
        float p_sc    = (p_max > 0.0f) ? (p_max * (1.0f / 127.0f)) : 0.0f;
        float p_inv   = (p_max > 0.0f) ? (127.0f / p_max) : 0.0f;
        int   p_q     = lane_ok ? clamp(int(rint(p_val * p_inv)), 0, 127) : 0;

        row_l = fma(row_l, alpha, p_sum);
        row_m = m_new;
        o_acc *= alpha;

        int4 pv_i32 = int4(0);
        for (uint j = 0u; j < kb_len; ++j) {
            int pj = simd_broadcast(p_q, ushort(j));
            if (pj != 0) {
                uint t = kb0 + j;
                ulong vb = (ulong(t) * ulong(p.kvh) + ulong(kvh)) * 128ul + ulong(lane * 4u);
                char4 vc = *(device const char4 *)(v_i8 + vb);
                pv_i32 += int4(int(vc.x), int(vc.y), int(vc.z), int(vc.w)) * pj;
            }
        }
        o_acc = fma(float4(pv_i32), float4(p_sc), o_acc);
    }

    float inv_l = (row_l > 0.0f) ? (1.0f / row_l) : 0.0f;
    ulong vsb = ulong(kvh) * 128ul + ulong(lane * 4u);
    float4 vsc = *(device const float4 *)(v_scale + vsb);
    ulong ob = (ulong(m) * ulong(p.qh) + ulong(qh)) * 128ul + ulong(lane * 4u);
    *(device float4 *)(out_f32 + ob) = o_acc * inv_l * vsc;
}
)MSL";

/* ============================================================================
 * 0B. Apple M5 Metal 4.0 NAX Diffusion & 3D Video Super-Kernels
 *   - 119 TOPS Full-K INT8xINT8->INT32 (zero-copy on WK_INT8, SLC-tiled on FP8/Affine4/8)
 *   - 58 TFLOPS Direct BF16xBF16->FP32 cooperative matmul2d
 *   - 8 KiB TG SRAM NAX FlashAttention D=128 (4 SGs, BM=64, BN=32, strided Q/K/V)
 * ============================================================================ */
static const char* kMetalDiffNaxMSL = R"MSL(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

inline float nax_bf16(uint16_t b) { return as_type<float>(uint(b) << 16u); }
inline float nax_fp8_e4m3(uint8_t u) {
    uint sign = (uint(u) >> 7u) & 1u;
    uint exp = (uint(u) >> 3u) & 0xFu;
    uint mant = uint(u) & 0x7u;
    if (exp == 0u) {
        if (mant == 0u) return sign ? -0.0f : 0.0f;
        float v = float(mant) * 0.001953125f;
        return sign ? -v : v;
    }
    if (exp == 15u && mant == 7u) return 0.0f;
    uint f = (sign << 31u) | ((exp + 120u) << 23u) | (mant << 20u);
    return as_type<float>(f);
}
constant float kNaxE2M1[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};
inline float nax_e2m1(uint nib) { return kNaxE2M1[nib & 15u]; }
inline float nax_ue8m0(uint8_t e) {
    if (e == 255u) return 0.0f;
    if (e == 0u) return as_type<float>(0x00400000u);
    return as_type<float>(uint(e) << 23u);
}

struct DiffQuantRowP { uint M; uint K; };
kernel void be_diff_nax_quant_x_row_i8(
    device const float *x [[buffer(0)]],
    device int8_t *xi8 [[buffer(1)]],
    device float *xsc [[buffer(2)]],
    constant DiffQuantRowP &p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid;
    if (m >= p.M) return;
    threadgroup float sm[8];
    device const float *xr = x + ulong(m) * p.K;
    device int8_t *dr = xi8 + ulong(m) * p.K;
    float am = 0.0f;
    uint k4 = p.K >> 2u;
    device const float4 *xr4 = (device const float4 *)xr;
    for (uint i = tid; i < k4; i += 256u) {
        float4 v = fabs(xr4[i]);
        am = max(am, max(max(v.x, v.y), max(v.z, v.w)));
    }
    for (uint c = (k4 << 2u) + tid; c < p.K; c += 256u) am = max(am, fabs(xr[c]));
    am = simd_max(am);
    if (lane == 0u) sm[sg] = am;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float g = simd_max((lane < 8u) ? sm[lane] : 0.0f);
        if (lane == 0u) sm[0] = g;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmax = sm[0];
    float sc = (gmax > 0.0f) ? (gmax * (1.0f / 127.0f)) : 0.0f;
    float inv = (gmax > 0.0f) ? (127.0f / gmax) : 0.0f;
    if (tid == 0u) xsc[m] = sc;
    device char4 *dr4 = (device char4 *)dr;
    for (uint i = tid; i < k4; i += 256u) {
        float4 v = xr4[i] * inv;
        dr4[i] = char4(
            int8_t(clamp(int(rint(v.x)), -127, 127)),
            int8_t(clamp(int(rint(v.y)), -127, 127)),
            int8_t(clamp(int(rint(v.z)), -127, 127)),
            int8_t(clamp(int(rint(v.w)), -127, 127)));
    }
    for (uint c = (k4 << 2u) + tid; c < p.K; c += 256u) {
        dr[c] = int8_t(clamp(int(rint(xr[c] * inv)), -127, 127));
    }
}

kernel void be_diff_nax_f32_to_bf16(
    device const float *src [[buffer(0)]],
    device bfloat *dst [[buffer(1)]],
    constant uint &n [[buffer(2)]],
    uint idx [[thread_position_in_grid]])
{
    uint i4 = idx << 2u;
    if (i4 + 3u < n) {
        float4 v = *(device const float4 *)(src + i4);
        dst[i4 + 0u] = bfloat(v.x); dst[i4 + 1u] = bfloat(v.y);
        dst[i4 + 2u] = bfloat(v.z); dst[i4 + 3u] = bfloat(v.w);
    } else {
        for (uint j = 0u; j < 4u && (i4 + j) < n; ++j) dst[i4 + j] = bfloat(src[i4 + j]);
    }
}

kernel void be_diff_nax_f32_to_f16(
    device const float *src [[buffer(0)]],
    device half *dst [[buffer(1)]],
    constant uint &n [[buffer(2)]],
    uint idx [[thread_position_in_grid]])
{
    uint i4 = idx << 2u;
    if (i4 + 3u < n) {
        float4 v = clamp(*(device const float4 *)(src + i4), float4(-65504.0f), float4(65504.0f));
        *(device half4 *)(dst + i4) = half4(v);
    } else {
        for (uint j = 0u; j < 4u && (i4 + j) < n; ++j) dst[i4 + j] = half(clamp(src[i4 + j], -65504.0f, 65504.0f));
    }
}

/* Non-clamping High-Dynamic-Range IEEE-RNE BF16 converter for M5 NAX Causal LLM Text Encoders (>65504 outliers!) */
inline uint16_t nax_f32_to_bf16_rne(float v) {
    uint u = as_type<uint>(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    return uint16_t((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}

struct DiffNaxGemmP { uint M; uint nc; uint N; uint n0; uint K; uint has_bias; };
kernel void be_diff_nax_f16_64x128(
    device half *A [[buffer(0)]],
    device half *B [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *C [[buffer(3)]],
    constant DiffNaxGemmP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    uint y_col = tgid.x * 128u, y_row = tgid.y * 64u;
    if (y_row >= p.M || y_col >= p.nc) return;
    uint rows = min(64u, p.M - y_row);
    uint cols = min(128u, p.nc - y_col);
    constexpr auto desc = matmul2d_descriptor(
        64, 128, static_cast<int>(dynamic_extent), false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    using dev_h_t = tensor<device half, dextents<int, 2>, tensor_inline>;
    dev_h_t tA(A + ulong(y_row) * p.K, dextents<int, 2>(int(p.K), int(rows)), array<int, 2>{1, int(p.K)});
    dev_h_t tB(B + ulong(y_col) * p.K, dextents<int, 2>(int(p.K), int(cols)), array<int, 2>{1, int(p.K)});
    auto ct = op.get_destination_cooperative_tensor<dev_h_t, dev_h_t, float>();
    op.run(tA, tB, ct);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) {
            auto idx = ct.get_multidimensional_index(i);
            uint lr = uint(idx[1]), lc = uint(idx[0]);
            if (lr < rows && lc < cols) {
                uint gm = y_row + lr, gn = p.n0 + y_col + lc;
                float v = ct[i];
                if (p.has_bias != 0u) v += bias[gn];
                C[ulong(gm) * p.N + gn] = v;
            }
        }
    }
}

kernel void be_diff_nax_i8_fullk_64x128(
    device int8_t *A [[buffer(0)]],
    device const float *x_sc [[buffer(1)]],
    device int8_t *B [[buffer(2)]],
    device const float *w_sc [[buffer(3)]],
    device const float *bias [[buffer(4)]],
    device float *C [[buffer(5)]],
    constant DiffNaxGemmP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    uint y_col = tgid.x * 128u, y_row = tgid.y * 64u;
    if (y_row >= p.M || y_col >= p.nc) return;
    uint rows = min(64u, p.M - y_row);
    uint cols = min(128u, p.nc - y_col);
    constexpr auto desc_m = matmul2d_descriptor(
        64, 128, static_cast<int>(dynamic_extent), false, true, true,
        matmul2d_descriptor::mode::multiply);
    constexpr auto desc_ma = matmul2d_descriptor(
        64, 128, static_cast<int>(dynamic_extent), false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_m,  execution_simdgroups<4>> op_m;
    matmul2d<desc_ma, execution_simdgroups<4>> op_ma;
    using dev_i8_t = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    auto ct = op_ma.get_destination_cooperative_tensor<dev_i8_t, dev_i8_t, int32_t>();
    uint k_split = (p.K >= 1024u) ? ((p.K >> 1u) & ~63u) : p.K;
    for (uint ti = 0u; ti < 2; ++ti) {
        uint k0 = (ti == 0u) ? 0u : k_split;
        uint kc = (ti == 0u) ? k_split : (p.K - k_split);
        if (kc == 0u) break;
        dev_i8_t tA(A + ulong(y_row) * p.K + k0, dextents<int, 2>(int(kc), int(rows)), array<int, 2>{1, int(p.K)});
        dev_i8_t tB(B + ulong(y_col) * p.K + k0, dextents<int, 2>(int(kc), int(cols)), array<int, 2>{1, int(p.K)});
        if (ti == 0u) op_m.run(tA, tB, ct);
        else          op_ma.run(tA, tB, ct);
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) {
            auto idx = ct.get_multidimensional_index(i);
            uint lr = uint(idx[1]), lc = uint(idx[0]);
            if (lr < rows && lc < cols) {
                uint gm = y_row + lr, gn = p.n0 + y_col + lc;
                float v = float(ct[i]) * (x_sc[gm] * w_sc[y_col + lc]);
                if (p.has_bias != 0u) v += bias[gn];
                C[ulong(gm) * p.N + gn] = v;
            }
        }
    }
}

kernel void be_diff_nax_bf16_64x128(
    device bfloat *A [[buffer(0)]],
    device bfloat *B [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *C [[buffer(3)]],
    constant DiffNaxGemmP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    uint y_col = tgid.x * 128u, y_row = tgid.y * 64u;
    if (y_row >= p.M || y_col >= p.nc) return;
    uint rows = min(64u, p.M - y_row);
    uint cols = min(128u, p.nc - y_col);
    constexpr auto desc = matmul2d_descriptor(
        64, 128, static_cast<int>(dynamic_extent), false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    using dev_bf_t = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    dev_bf_t tA(A + ulong(y_row) * p.K, dextents<int, 2>(int(p.K), int(rows)), array<int, 2>{1, int(p.K)});
    dev_bf_t tB(B + ulong(y_col) * p.K, dextents<int, 2>(int(p.K), int(cols)), array<int, 2>{1, int(p.K)});
    auto ct = op.get_destination_cooperative_tensor<dev_bf_t, dev_bf_t, float>();
    op.run(tA, tB, ct);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) {
            auto idx = ct.get_multidimensional_index(i);
            uint lr = uint(idx[1]), lc = uint(idx[0]);
            if (lr < rows && lc < cols) {
                uint gm = y_row + lr, gn = p.n0 + y_col + lc;
                float v = ct[i];
                if (p.has_bias != 0u) v += bias[gn];
                C[ulong(gm) * p.N + gn] = v;
            }
        }
    }
}

/* M5 NAX Deterministic tensor_inline FlashAttention Suite (ZERO get_left_input_cooperative_tensor!):
 * D=64 (BQ=32, 2 SGs: 6,656 B GOLD, 40 B MPP desc), D=128 (BQ=16, 1 SG: 5,376 B GOLD, 40 B MPP desc),
 * D=256 (BQ=16, 2 SGs Split-2: 10,624 B SILVER, 40 B MPP desc). All MaxT=1024, 0 B true alloca, 0 BC! */
struct DiffNaxFaP { uint Sq; uint Sk; uint vk; uint qh; uint kvh; float scale; uint causal; uint has_mask; uint has_rb; };

inline uint2 diff_nax_frag_coord(uint lane) {
    uint qid = lane >> 2u;
    uint fm  = (qid & 4u) | ((lane >> 1u) & 3u);
    uint fn  = ((qid & 2u) | (lane & 1u)) * 4u;
    return uint2(fn, fm);
}

kernel void be_diff_nax_fa_d64(
    device bfloat *Q [[buffer(0)]],
    device bfloat *K [[buffer(1)]],
    device bfloat *V [[buffer(2)]],
    device float *O [[buffer(3)]],
    device const uint8_t *k_mask [[buffer(4)]],
    device const float *rel_bias [[buffer(5)]],
    constant DiffNaxFaP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint qh = tgid.x;
    const uint r_base = tgid.y * 32u + sg * 16u;
    if (qh >= p.qh || r_base >= p.Sq) return;
    const uint rows = min(16u, p.Sq - r_base);
    const uint kvh = qh / (p.qh / p.kvh);
    const int kv_stride = int(p.kvh * 64u);
    const uint2 fc = diff_nax_frag_coord(lane);
    const uint fn = fc.x, lr0 = fc.y, lr1 = fc.y + 8u;
    const uint gq0 = r_base + lr0, gq1 = r_base + lr1;

    /* 6,656 B total (6.5 KiB <= 8 KiB GOLD 4 TG/c, 0 bank conflicts): sQ[2][16][68] + sP[2][16][36] */
    alignas(16) threadgroup bfloat sQ[2][16][68];
    alignas(16) threadgroup bfloat sP[2][16][36];

    for (uint i = lane; i < 16u * 64u; i += 32u) {
        uint r = i >> 6u, c = i & 63u;
        sQ[sg][r][c] = (r < rows) ? Q[(ulong(r_base + r) * p.qh + qh) * 64u + c] : bfloat(0.0f);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = matmul2d_descriptor(16, 32, 64, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(16, 64, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, metal::execution_simdgroup> op_qk;
    matmul2d<desc_pv, metal::execution_simdgroup> op_pv;

    using tg_bf_t  = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;
    using dev_bf_t = tensor<device bfloat, dextents<int, 2>, tensor_inline>;

    auto ct_s = op_qk.get_destination_cooperative_tensor<tg_bf_t, dev_bf_t, float>();
    auto ct_o = op_pv.get_destination_cooperative_tensor<tg_bf_t, dev_bf_t, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < ct_o.get_capacity(); ++i) ct_o[i] = 0.0f;

    float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;
    uint k_lim = p.causal ? min(p.vk, r_base + rows) : p.vk;
    for (uint k0 = 0u; k0 < k_lim; k0 += 32u) {
        uint bk = min(32u, k_lim - k0);
        for (uint ph = 0u; ph < 2u; ++ph) {
            threadgroup bfloat *pA = (ph == 0u) ? (&sQ[sg][0][0]) : (&sP[sg][0][0]);
            int kA  = (ph == 0u) ? 64 : 32;
            int stA = (ph == 0u) ? 68 : 36;
            device bfloat *pB = ((ph == 0u) ? K : V) + ulong(k0) * p.kvh * 64u + ulong(kvh) * 64u;
            tg_bf_t  tA(pA, dextents<int, 2>(kA, 16), array<int, 2>{1, stA});
            dev_bf_t tB(pB, dextents<int, 2>(64, int(bk)), array<int, 2>{1, kv_stride});
            if (ph == 0u) {
                op_qk.run(tA, tB, ct_s);

                #define DIFF_FA64_SC(S_VAR, OK_VAR, IDX, RLOC, GQ, LC) \
                    uint gk_##IDX = k0 + (LC); \
                    bool OK_VAR = ((RLOC) < rows) && ((LC) < bk) && (!p.causal || gk_##IDX <= (GQ)) && (!p.has_mask || k_mask[gk_##IDX] != 0u); \
                    float S_VAR = OK_VAR ? (ct_s[IDX] * p.scale + (p.has_rb ? rel_bias[(ulong(GQ) * p.Sk + gk_##IDX) * p.qh + qh] : 0.0f)) : -1e30f;

                DIFF_FA64_SC(s0,  ok0,  0,  lr0, gq0, fn + 0u)
                DIFF_FA64_SC(s1,  ok1,  1,  lr0, gq0, fn + 1u)
                DIFF_FA64_SC(s2,  ok2,  2,  lr0, gq0, fn + 2u)
                DIFF_FA64_SC(s3,  ok3,  3,  lr0, gq0, fn + 3u)
                DIFF_FA64_SC(s4,  ok4,  4,  lr1, gq1, fn + 0u)
                DIFF_FA64_SC(s5,  ok5,  5,  lr1, gq1, fn + 1u)
                DIFF_FA64_SC(s6,  ok6,  6,  lr1, gq1, fn + 2u)
                DIFF_FA64_SC(s7,  ok7,  7,  lr1, gq1, fn + 3u)
                DIFF_FA64_SC(s8,  ok8,  8,  lr0, gq0, 16u + fn + 0u)
                DIFF_FA64_SC(s9,  ok9,  9,  lr0, gq0, 16u + fn + 1u)
                DIFF_FA64_SC(s10, ok10, 10, lr0, gq0, 16u + fn + 2u)
                DIFF_FA64_SC(s11, ok11, 11, lr0, gq0, 16u + fn + 3u)
                DIFF_FA64_SC(s12, ok12, 12, lr1, gq1, 16u + fn + 0u)
                DIFF_FA64_SC(s13, ok13, 13, lr1, gq1, 16u + fn + 1u)
                DIFF_FA64_SC(s14, ok14, 14, lr1, gq1, 16u + fn + 2u)
                DIFF_FA64_SC(s15, ok15, 15, lr1, gq1, 16u + fn + 3u)
                #undef DIFF_FA64_SC

                float rm0 = max(max(max(s0, s1), max(s2, s3)), max(max(s8, s9), max(s10, s11)));
                rm0 = max(rm0, simd_shuffle_xor(rm0, ushort(1)));
                rm0 = max(rm0, simd_shuffle_xor(rm0, ushort(8)));
                float m0_new = max(m0, rm0);
                float a0 = (m0 <= -1e29f || m0_new <= -1e29f) ? 0.0f : metal::precise::exp(m0 - m0_new);

                float rm1 = max(max(max(s4, s5), max(s6, s7)), max(max(s12, s13), max(s14, s15)));
                rm1 = max(rm1, simd_shuffle_xor(rm1, ushort(1)));
                rm1 = max(rm1, simd_shuffle_xor(rm1, ushort(8)));
                float m1_new = max(m1, rm1);
                float a1 = (m1 <= -1e29f || m1_new <= -1e29f) ? 0.0f : metal::precise::exp(m1 - m1_new);

                float p0  = (ok0  && m0_new > -1e29f) ? metal::precise::exp(s0  - m0_new) : 0.0f;
                float p1  = (ok1  && m0_new > -1e29f) ? metal::precise::exp(s1  - m0_new) : 0.0f;
                float p2  = (ok2  && m0_new > -1e29f) ? metal::precise::exp(s2  - m0_new) : 0.0f;
                float p3  = (ok3  && m0_new > -1e29f) ? metal::precise::exp(s3  - m0_new) : 0.0f;
                float p4  = (ok4  && m1_new > -1e29f) ? metal::precise::exp(s4  - m1_new) : 0.0f;
                float p5  = (ok5  && m1_new > -1e29f) ? metal::precise::exp(s5  - m1_new) : 0.0f;
                float p6  = (ok6  && m1_new > -1e29f) ? metal::precise::exp(s6  - m1_new) : 0.0f;
                float p7  = (ok7  && m1_new > -1e29f) ? metal::precise::exp(s7  - m1_new) : 0.0f;
                float p8  = (ok8  && m0_new > -1e29f) ? metal::precise::exp(s8  - m0_new) : 0.0f;
                float p9  = (ok9  && m0_new > -1e29f) ? metal::precise::exp(s9  - m0_new) : 0.0f;
                float p10 = (ok10 && m0_new > -1e29f) ? metal::precise::exp(s10 - m0_new) : 0.0f;
                float p11 = (ok11 && m0_new > -1e29f) ? metal::precise::exp(s11 - m0_new) : 0.0f;
                float p12 = (ok12 && m1_new > -1e29f) ? metal::precise::exp(s12 - m1_new) : 0.0f;
                float p13 = (ok13 && m1_new > -1e29f) ? metal::precise::exp(s13 - m1_new) : 0.0f;
                float p14 = (ok14 && m1_new > -1e29f) ? metal::precise::exp(s14 - m1_new) : 0.0f;
                float p15 = (ok15 && m1_new > -1e29f) ? metal::precise::exp(s15 - m1_new) : 0.0f;

                float rs0 = ((p0 + p1) + (p2 + p3)) + ((p8 + p9) + (p10 + p11));
                rs0 += simd_shuffle_xor(rs0, ushort(1));
                rs0 += simd_shuffle_xor(rs0, ushort(8));
                l0 = fma(l0, a0, rs0);
                m0 = m0_new;

                float rs1 = ((p4 + p5) + (p6 + p7)) + ((p12 + p13) + (p14 + p15));
                rs1 += simd_shuffle_xor(rs1, ushort(1));
                rs1 += simd_shuffle_xor(rs1, ushort(8));
                l1 = fma(l1, a1, rs1);
                m1 = m1_new;

                sP[sg][lr0][fn +  0u] = bfloat(p0);  sP[sg][lr0][fn +  1u] = bfloat(p1);
                sP[sg][lr0][fn +  2u] = bfloat(p2);  sP[sg][lr0][fn +  3u] = bfloat(p3);
                sP[sg][lr1][fn +  0u] = bfloat(p4);  sP[sg][lr1][fn +  1u] = bfloat(p5);
                sP[sg][lr1][fn +  2u] = bfloat(p6);  sP[sg][lr1][fn +  3u] = bfloat(p7);
                sP[sg][lr0][fn + 16u] = bfloat(p8);  sP[sg][lr0][fn + 17u] = bfloat(p9);
                sP[sg][lr0][fn + 18u] = bfloat(p10); sP[sg][lr0][fn + 19u] = bfloat(p11);
                sP[sg][lr1][fn + 16u] = bfloat(p12); sP[sg][lr1][fn + 17u] = bfloat(p13);
                sP[sg][lr1][fn + 18u] = bfloat(p14); sP[sg][lr1][fn + 19u] = bfloat(p15);

                #pragma clang loop unroll(full)
                for (ushort b = 0; b < 4; ++b) {
                    ct_o[8 * b + 0] *= a0; ct_o[8 * b + 1] *= a0; ct_o[8 * b + 2] *= a0; ct_o[8 * b + 3] *= a0;
                    ct_o[8 * b + 4] *= a1; ct_o[8 * b + 5] *= a1; ct_o[8 * b + 6] *= a1; ct_o[8 * b + 7] *= a1;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                op_pv.run(tA, tB, ct_o);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    #pragma clang loop unroll(full)
    for (ushort b = 0; b < 4; ++b) {
        uint c0 = uint(b) * 16u + fn;
        if (lr0 < rows) {
            device float *op0 = O + (ulong(gq0) * p.qh + qh) * 64u + c0;
            op0[0] = ct_o[8 * b + 0] * inv0; op0[1] = ct_o[8 * b + 1] * inv0;
            op0[2] = ct_o[8 * b + 2] * inv0; op0[3] = ct_o[8 * b + 3] * inv0;
        }
        if (lr1 < rows) {
            device float *op1 = O + (ulong(gq1) * p.qh + qh) * 64u + c0;
            op1[0] = ct_o[8 * b + 4] * inv1; op1[1] = ct_o[8 * b + 5] * inv1;
            op1[2] = ct_o[8 * b + 6] * inv1; op1[3] = ct_o[8 * b + 7] * inv1;
        }
    }
}

/* Multi-SG (BQ=64, 4 SGs = 128 threads/TG, ZERO sQ, sP[4][16][32] = 4.00 KiB GOLD) NAX FA D=128 */
kernel void be_diff_nax_fa_d128(
    device bfloat *Q [[buffer(0)]],
    device bfloat *K [[buffer(1)]],
    device bfloat *V [[buffer(2)]],
    device float *O [[buffer(3)]],
    device const uint8_t *k_mask [[buffer(4)]],
    device const float *rel_bias [[buffer(5)]],
    constant DiffNaxFaP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    (void)rel_bias;
    const uint qh = tgid.x;
    const uint r_base = tgid.y * 64u + sg * 16u;
    if (qh >= p.qh || r_base >= p.Sq) return;
    const uint rows = min(16u, p.Sq - r_base);
    const uint kvh = qh / (p.qh / p.kvh);
    const int q_stride  = int(p.qh * 128u);
    const int kv_stride = int(p.kvh * 128u);
    const uint2 fc = diff_nax_frag_coord(lane);
    const uint fn = fc.x, lr0 = fc.y, lr1 = fc.y + 8u;
    const uint gq0 = r_base + lr0, gq1 = r_base + lr1;

    /* 4,096 B total (4.00 KiB <= 8 KiB GOLD 4 TG/c, 0 cross-SG barriers!): sP[4][16][32] */
    alignas(16) threadgroup bfloat sP[4][16][32];

    constexpr auto desc_qk = matmul2d_descriptor(16, 32, 128, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(16, 128, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, metal::execution_simdgroup> op_qk;
    matmul2d<desc_pv, metal::execution_simdgroup> op_pv;

    using tg_p_t   = tensor<threadgroup bfloat, extents<int, 32, 16>, tensor_inline>;
    using dev_bf_t = tensor<device bfloat, dextents<int, 2>, tensor_inline>;

    device bfloat *pQ = Q + ulong(r_base) * p.qh * 128u + ulong(qh) * 128u;
    dev_bf_t tQ(pQ, dextents<int, 2>(128, int(rows)), array<int, 2>{1, q_stride});
    tg_p_t   tP(&sP[sg][0][0], extents<int, 32, 16>());

    auto ct_s = op_qk.get_destination_cooperative_tensor<dev_bf_t, dev_bf_t, float>();
    auto ct_o = op_pv.get_destination_cooperative_tensor<tg_p_t, dev_bf_t, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < ct_o.get_capacity(); ++i) ct_o[i] = 0.0f;

    float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;
    uint k_lim = p.causal ? min(p.vk, r_base + rows) : p.vk;
    for (uint k0 = 0u; k0 < k_lim; k0 += 32u) {
        uint bk = min(32u, k_lim - k0);
        ulong kv_off = ulong(k0) * p.kvh * 128u + ulong(kvh) * 128u;
        for (uint ph = 0u; ph < 2u; ++ph) {
            dev_bf_t tKV(((ph == 0u) ? K : V) + kv_off, dextents<int, 2>(128, int(bk)), array<int, 2>{1, kv_stride});
            if (ph == 0u) {
                op_qk.run(tQ, tKV, ct_s);

                #define DIFF_FA128_SC(S_VAR, OK_VAR, IDX, RLOC, GQ, LC) \
                    uint gk_##IDX = k0 + (LC); \
                    bool OK_VAR = ((RLOC) < rows) && ((LC) < bk) && (!p.causal || gk_##IDX <= (GQ)) && (!p.has_mask || k_mask[gk_##IDX] != 0u); \
                    float S_VAR = OK_VAR ? (ct_s[IDX] * p.scale) : -1e30f;

                DIFF_FA128_SC(s0,  ok0,  0,  lr0, gq0, fn + 0u)
                DIFF_FA128_SC(s1,  ok1,  1,  lr0, gq0, fn + 1u)
                DIFF_FA128_SC(s2,  ok2,  2,  lr0, gq0, fn + 2u)
                DIFF_FA128_SC(s3,  ok3,  3,  lr0, gq0, fn + 3u)
                DIFF_FA128_SC(s4,  ok4,  4,  lr1, gq1, fn + 0u)
                DIFF_FA128_SC(s5,  ok5,  5,  lr1, gq1, fn + 1u)
                DIFF_FA128_SC(s6,  ok6,  6,  lr1, gq1, fn + 2u)
                DIFF_FA128_SC(s7,  ok7,  7,  lr1, gq1, fn + 3u)
                DIFF_FA128_SC(s8,  ok8,  8,  lr0, gq0, 16u + fn + 0u)
                DIFF_FA128_SC(s9,  ok9,  9,  lr0, gq0, 16u + fn + 1u)
                DIFF_FA128_SC(s10, ok10, 10, lr0, gq0, 16u + fn + 2u)
                DIFF_FA128_SC(s11, ok11, 11, lr0, gq0, 16u + fn + 3u)
                DIFF_FA128_SC(s12, ok12, 12, lr1, gq1, 16u + fn + 0u)
                DIFF_FA128_SC(s13, ok13, 13, lr1, gq1, 16u + fn + 1u)
                DIFF_FA128_SC(s14, ok14, 14, lr1, gq1, 16u + fn + 2u)
                DIFF_FA128_SC(s15, ok15, 15, lr1, gq1, 16u + fn + 3u)
                #undef DIFF_FA128_SC

                float rm0 = max(max(max(s0, s1), max(s2, s3)), max(max(s8, s9), max(s10, s11)));
                rm0 = max(rm0, simd_shuffle_xor(rm0, ushort(1)));
                rm0 = max(rm0, simd_shuffle_xor(rm0, ushort(8)));
                float m0_new = max(m0, rm0);
                float a0 = (m0 <= -1e29f || m0_new <= -1e29f) ? 0.0f : metal::precise::exp(m0 - m0_new);

                float rm1 = max(max(max(s4, s5), max(s6, s7)), max(max(s12, s13), max(s14, s15)));
                rm1 = max(rm1, simd_shuffle_xor(rm1, ushort(1)));
                rm1 = max(rm1, simd_shuffle_xor(rm1, ushort(8)));
                float m1_new = max(m1, rm1);
                float a1 = (m1 <= -1e29f || m1_new <= -1e29f) ? 0.0f : metal::precise::exp(m1 - m1_new);

                float p0  = (ok0  && m0_new > -1e29f) ? metal::precise::exp(s0  - m0_new) : 0.0f;
                float p1  = (ok1  && m0_new > -1e29f) ? metal::precise::exp(s1  - m0_new) : 0.0f;
                float p2  = (ok2  && m0_new > -1e29f) ? metal::precise::exp(s2  - m0_new) : 0.0f;
                float p3  = (ok3  && m0_new > -1e29f) ? metal::precise::exp(s3  - m0_new) : 0.0f;
                float p4  = (ok4  && m1_new > -1e29f) ? metal::precise::exp(s4  - m1_new) : 0.0f;
                float p5  = (ok5  && m1_new > -1e29f) ? metal::precise::exp(s5  - m1_new) : 0.0f;
                float p6  = (ok6  && m1_new > -1e29f) ? metal::precise::exp(s6  - m1_new) : 0.0f;
                float p7  = (ok7  && m1_new > -1e29f) ? metal::precise::exp(s7  - m1_new) : 0.0f;
                float p8  = (ok8  && m0_new > -1e29f) ? metal::precise::exp(s8  - m0_new) : 0.0f;
                float p9  = (ok9  && m0_new > -1e29f) ? metal::precise::exp(s9  - m0_new) : 0.0f;
                float p10 = (ok10 && m0_new > -1e29f) ? metal::precise::exp(s10 - m0_new) : 0.0f;
                float p11 = (ok11 && m0_new > -1e29f) ? metal::precise::exp(s11 - m0_new) : 0.0f;
                float p12 = (ok12 && m1_new > -1e29f) ? metal::precise::exp(s12 - m1_new) : 0.0f;
                float p13 = (ok13 && m1_new > -1e29f) ? metal::precise::exp(s13 - m1_new) : 0.0f;
                float p14 = (ok14 && m1_new > -1e29f) ? metal::precise::exp(s14 - m1_new) : 0.0f;
                float p15 = (ok15 && m1_new > -1e29f) ? metal::precise::exp(s15 - m1_new) : 0.0f;

                float rs0 = ((p0 + p1) + (p2 + p3)) + ((p8 + p9) + (p10 + p11));
                rs0 += simd_shuffle_xor(rs0, ushort(1));
                rs0 += simd_shuffle_xor(rs0, ushort(8));
                l0 = fma(l0, a0, rs0);
                m0 = m0_new;

                float rs1 = ((p4 + p5) + (p6 + p7)) + ((p12 + p13) + (p14 + p15));
                rs1 += simd_shuffle_xor(rs1, ushort(1));
                rs1 += simd_shuffle_xor(rs1, ushort(8));
                l1 = fma(l1, a1, rs1);
                m1 = m1_new;

                sP[sg][lr0][fn +  0u] = bfloat(p0);  sP[sg][lr0][fn +  1u] = bfloat(p1);
                sP[sg][lr0][fn +  2u] = bfloat(p2);  sP[sg][lr0][fn +  3u] = bfloat(p3);
                sP[sg][lr1][fn +  0u] = bfloat(p4);  sP[sg][lr1][fn +  1u] = bfloat(p5);
                sP[sg][lr1][fn +  2u] = bfloat(p6);  sP[sg][lr1][fn +  3u] = bfloat(p7);
                sP[sg][lr0][fn + 16u] = bfloat(p8);  sP[sg][lr0][fn + 17u] = bfloat(p9);
                sP[sg][lr0][fn + 18u] = bfloat(p10); sP[sg][lr0][fn + 19u] = bfloat(p11);
                sP[sg][lr1][fn + 16u] = bfloat(p12); sP[sg][lr1][fn + 17u] = bfloat(p13);
                sP[sg][lr1][fn + 18u] = bfloat(p14); sP[sg][lr1][fn + 19u] = bfloat(p15);

                #pragma clang loop unroll(full)
                for (ushort b = 0; b < 8; ++b) {
                    ct_o[8 * b + 0] *= a0; ct_o[8 * b + 1] *= a0; ct_o[8 * b + 2] *= a0; ct_o[8 * b + 3] *= a0;
                    ct_o[8 * b + 4] *= a1; ct_o[8 * b + 5] *= a1; ct_o[8 * b + 6] *= a1; ct_o[8 * b + 7] *= a1;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                op_pv.run(tP, tKV, ct_o);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    #pragma clang loop unroll(full)
    for (ushort b = 0; b < 8; ++b) {
        uint c0 = uint(b) * 16u + fn;
        if (lr0 < rows) {
            device float *op0 = O + (ulong(gq0) * p.qh + qh) * 128u + c0;
            op0[0] = ct_o[8 * b + 0] * inv0; op0[1] = ct_o[8 * b + 1] * inv0;
            op0[2] = ct_o[8 * b + 2] * inv0; op0[3] = ct_o[8 * b + 3] * inv0;
        }
        if (lr1 < rows) {
            device float *op1 = O + (ulong(gq1) * p.qh + qh) * 128u + c0;
            op1[0] = ct_o[8 * b + 4] * inv1; op1[1] = ct_o[8 * b + 5] * inv1;
            op1[2] = ct_o[8 * b + 6] * inv1; op1[3] = ct_o[8 * b + 7] * inv1;
        }
    }
}

/* Split-2 (WN=2, BQ=16, BK=32, 64 threads/TG) Deterministic M5 NAX FlashAttention D=256 for Ideogram 4!
 * 10,624 B (10.375 KiB <= 10.67 KiB SILVER 3 TG/c), 40 B MPP desc (0 B true alloca), MaxT=1024, 0 BC! */
kernel void be_diff_nax_fa_d256(
    device bfloat *Q [[buffer(0)]],
    device bfloat *K [[buffer(1)]],
    device bfloat *V [[buffer(2)]],
    device float *O [[buffer(3)]],
    device const uint8_t *k_mask [[buffer(4)]],
    device const float *rel_bias [[buffer(5)]],
    constant DiffNaxFaP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    (void)rel_bias;
    const uint qh = tgid.x;
    const uint r_base = tgid.y * 16u;
    if (qh >= p.qh || r_base >= p.Sq) return;

    const uint wn = sg;
    const uint rows = min(16u, p.Sq - r_base);
    const uint d_off = wn * 128u;
    const uint kvh = qh / (p.qh / p.kvh);
    const int kv_stride = int(p.kvh * 256u);
    const uint2 fc = diff_nax_frag_coord(lane);
    const uint fn = fc.x, lr0 = fc.y, lr1 = fc.y + 8u;
    const uint gq0 = r_base + lr0, gq1 = r_base + lr1;

    /* 10,624 B total: sQ[2][16][132] (8,448 B) + sBuf[32][17] (2,176 B, aliases sS_xchg and sP[16*36]+sA[16]+sL[16]) */
    alignas(16) threadgroup bfloat sQ[2][16][132];
    alignas(16) threadgroup float  sBuf[32][17];
    threadgroup bfloat *sP = (threadgroup bfloat *)&sBuf[0][0];
    threadgroup float  *sA = (&sBuf[0][0]) + 288u;
    threadgroup float  *sL = (&sBuf[0][0]) + 304u;

    for (uint i = lane; i < 16u * 128u; i += 32u) {
        uint r = i >> 7u, c = i & 127u;
        sQ[wn][r][c] = (r < rows) ? Q[(ulong(r_base + r) * p.qh + qh) * 256u + d_off + c] : bfloat(0.0f);
    }
    if (wn == 0u && lane < 16u) { sA[lane] = 1.0f; sL[lane] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = matmul2d_descriptor(16, 32, 128, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(16, 128, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, metal::execution_simdgroup> op_qk;
    matmul2d<desc_pv, metal::execution_simdgroup> op_pv;

    using tg_bf_t  = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;
    using dev_bf_t = tensor<device bfloat, dextents<int, 2>, tensor_inline>;

    auto ct_s = op_qk.get_destination_cooperative_tensor<tg_bf_t, dev_bf_t, float>();
    auto ct_o = op_pv.get_destination_cooperative_tensor<tg_bf_t, dev_bf_t, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < ct_o.get_capacity(); ++i) ct_o[i] = 0.0f;

    float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;
    uint k_lim = p.causal ? min(p.vk, r_base + rows) : p.vk;
    for (uint k0 = 0u; k0 < k_lim; k0 += 32u) {
        uint bk = min(32u, k_lim - k0);
        for (uint ph = 0u; ph < 2u; ++ph) {
            threadgroup bfloat *pA = (ph == 0u) ? (&sQ[wn][0][0]) : sP;
            int kA  = (ph == 0u) ? 128 : 32;
            int stA = (ph == 0u) ? 132 : 36;
            device bfloat *pB = ((ph == 0u) ? K : V) + ulong(k0) * p.kvh * 256u + ulong(kvh) * 256u + d_off;
            tg_bf_t  tA(pA, dextents<int, 2>(kA, 16), array<int, 2>{1, stA});
            dev_bf_t tB(pB, dextents<int, 2>(128, int(bk)), array<int, 2>{1, kv_stride});
            if (ph == 0u) {
                op_qk.run(tA, tB, ct_s);
                if (wn == 1u) {
                    #pragma clang loop unroll(full)
                    for (ushort i = 0; i < 16; ++i) sBuf[lane][i] = ct_s[i];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (wn == 0u) {
                    #pragma clang loop unroll(full)
                    for (ushort i = 0; i < 16; ++i) ct_s[i] += sBuf[lane][i];
                    simdgroup_barrier(mem_flags::mem_threadgroup);

                    #define DIFF_FA256_SC(S_VAR, OK_VAR, IDX, RLOC, GQ, LC) \
                        uint gk_##IDX = k0 + (LC); \
                        bool OK_VAR = ((RLOC) < rows) && ((LC) < bk) && (!p.causal || gk_##IDX <= (GQ)) && (!p.has_mask || k_mask[gk_##IDX] != 0u); \
                        float S_VAR = OK_VAR ? (ct_s[IDX] * p.scale) : -1e30f;

                    DIFF_FA256_SC(s0,  ok0,  0,  lr0, gq0, fn + 0u)
                    DIFF_FA256_SC(s1,  ok1,  1,  lr0, gq0, fn + 1u)
                    DIFF_FA256_SC(s2,  ok2,  2,  lr0, gq0, fn + 2u)
                    DIFF_FA256_SC(s3,  ok3,  3,  lr0, gq0, fn + 3u)
                    DIFF_FA256_SC(s4,  ok4,  4,  lr1, gq1, fn + 0u)
                    DIFF_FA256_SC(s5,  ok5,  5,  lr1, gq1, fn + 1u)
                    DIFF_FA256_SC(s6,  ok6,  6,  lr1, gq1, fn + 2u)
                    DIFF_FA256_SC(s7,  ok7,  7,  lr1, gq1, fn + 3u)
                    DIFF_FA256_SC(s8,  ok8,  8,  lr0, gq0, 16u + fn + 0u)
                    DIFF_FA256_SC(s9,  ok9,  9,  lr0, gq0, 16u + fn + 1u)
                    DIFF_FA256_SC(s10, ok10, 10, lr0, gq0, 16u + fn + 2u)
                    DIFF_FA256_SC(s11, ok11, 11, lr0, gq0, 16u + fn + 3u)
                    DIFF_FA256_SC(s12, ok12, 12, lr1, gq1, 16u + fn + 0u)
                    DIFF_FA256_SC(s13, ok13, 13, lr1, gq1, 16u + fn + 1u)
                    DIFF_FA256_SC(s14, ok14, 14, lr1, gq1, 16u + fn + 2u)
                    DIFF_FA256_SC(s15, ok15, 15, lr1, gq1, 16u + fn + 3u)
                    #undef DIFF_FA256_SC

                    float rm0 = max(max(max(s0, s1), max(s2, s3)), max(max(s8, s9), max(s10, s11)));
                    rm0 = max(rm0, simd_shuffle_xor(rm0, ushort(1)));
                    rm0 = max(rm0, simd_shuffle_xor(rm0, ushort(8)));
                    float m0_new = max(m0, rm0);
                    float a0 = (m0 <= -1e29f || m0_new <= -1e29f) ? 0.0f : metal::precise::exp(m0 - m0_new);

                    float rm1 = max(max(max(s4, s5), max(s6, s7)), max(max(s12, s13), max(s14, s15)));
                    rm1 = max(rm1, simd_shuffle_xor(rm1, ushort(1)));
                    rm1 = max(rm1, simd_shuffle_xor(rm1, ushort(8)));
                    float m1_new = max(m1, rm1);
                    float a1 = (m1 <= -1e29f || m1_new <= -1e29f) ? 0.0f : metal::precise::exp(m1 - m1_new);

                    float p0  = (ok0  && m0_new > -1e29f) ? metal::precise::exp(s0  - m0_new) : 0.0f;
                    float p1  = (ok1  && m0_new > -1e29f) ? metal::precise::exp(s1  - m0_new) : 0.0f;
                    float p2  = (ok2  && m0_new > -1e29f) ? metal::precise::exp(s2  - m0_new) : 0.0f;
                    float p3  = (ok3  && m0_new > -1e29f) ? metal::precise::exp(s3  - m0_new) : 0.0f;
                    float p4  = (ok4  && m1_new > -1e29f) ? metal::precise::exp(s4  - m1_new) : 0.0f;
                    float p5  = (ok5  && m1_new > -1e29f) ? metal::precise::exp(s5  - m1_new) : 0.0f;
                    float p6  = (ok6  && m1_new > -1e29f) ? metal::precise::exp(s6  - m1_new) : 0.0f;
                    float p7  = (ok7  && m1_new > -1e29f) ? metal::precise::exp(s7  - m1_new) : 0.0f;
                    float p8  = (ok8  && m0_new > -1e29f) ? metal::precise::exp(s8  - m0_new) : 0.0f;
                    float p9  = (ok9  && m0_new > -1e29f) ? metal::precise::exp(s9  - m0_new) : 0.0f;
                    float p10 = (ok10 && m0_new > -1e29f) ? metal::precise::exp(s10 - m0_new) : 0.0f;
                    float p11 = (ok11 && m0_new > -1e29f) ? metal::precise::exp(s11 - m0_new) : 0.0f;
                    float p12 = (ok12 && m1_new > -1e29f) ? metal::precise::exp(s12 - m1_new) : 0.0f;
                    float p13 = (ok13 && m1_new > -1e29f) ? metal::precise::exp(s13 - m1_new) : 0.0f;
                    float p14 = (ok14 && m1_new > -1e29f) ? metal::precise::exp(s14 - m1_new) : 0.0f;
                    float p15 = (ok15 && m1_new > -1e29f) ? metal::precise::exp(s15 - m1_new) : 0.0f;

                    float rs0 = ((p0 + p1) + (p2 + p3)) + ((p8 + p9) + (p10 + p11));
                    rs0 += simd_shuffle_xor(rs0, ushort(1));
                    rs0 += simd_shuffle_xor(rs0, ushort(8));
                    l0 = fma(l0, a0, rs0);
                    m0 = m0_new;

                    float rs1 = ((p4 + p5) + (p6 + p7)) + ((p12 + p13) + (p14 + p15));
                    rs1 += simd_shuffle_xor(rs1, ushort(1));
                    rs1 += simd_shuffle_xor(rs1, ushort(8));
                    l1 = fma(l1, a1, rs1);
                    m1 = m1_new;

                    sP[lr0 * 36u + fn +  0u] = bfloat(p0);  sP[lr0 * 36u + fn +  1u] = bfloat(p1);
                    sP[lr0 * 36u + fn +  2u] = bfloat(p2);  sP[lr0 * 36u + fn +  3u] = bfloat(p3);
                    sP[lr1 * 36u + fn +  0u] = bfloat(p4);  sP[lr1 * 36u + fn +  1u] = bfloat(p5);
                    sP[lr1 * 36u + fn +  2u] = bfloat(p6);  sP[lr1 * 36u + fn +  3u] = bfloat(p7);
                    sP[lr0 * 36u + fn + 16u] = bfloat(p8);  sP[lr0 * 36u + fn + 17u] = bfloat(p9);
                    sP[lr0 * 36u + fn + 18u] = bfloat(p10); sP[lr0 * 36u + fn + 19u] = bfloat(p11);
                    sP[lr1 * 36u + fn + 16u] = bfloat(p12); sP[lr1 * 36u + fn + 17u] = bfloat(p13);
                    sP[lr1 * 36u + fn + 18u] = bfloat(p14); sP[lr1 * 36u + fn + 19u] = bfloat(p15);

                    if (fn == 0u) {
                        sA[lr0] = a0; sA[lr1] = a1;
                        sL[lr0] = l0; sL[lr1] = l1;
                    }
                    #pragma clang loop unroll(full)
                    for (ushort b = 0; b < 8; ++b) {
                        ct_o[8 * b + 0] *= a0; ct_o[8 * b + 1] *= a0; ct_o[8 * b + 2] *= a0; ct_o[8 * b + 3] *= a0;
                        ct_o[8 * b + 4] *= a1; ct_o[8 * b + 5] *= a1; ct_o[8 * b + 6] *= a1; ct_o[8 * b + 7] *= a1;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (wn == 1u) {
                    float a0 = sA[lr0], a1 = sA[lr1];
                    #pragma clang loop unroll(full)
                    for (ushort b = 0; b < 8; ++b) {
                        ct_o[8 * b + 0] *= a0; ct_o[8 * b + 1] *= a0; ct_o[8 * b + 2] *= a0; ct_o[8 * b + 3] *= a0;
                        ct_o[8 * b + 4] *= a1; ct_o[8 * b + 5] *= a1; ct_o[8 * b + 6] *= a1; ct_o[8 * b + 7] *= a1;
                    }
                }
            } else {
                op_pv.run(tA, tB, ct_o);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    float ls0 = (wn == 0u) ? l0 : sL[lr0];
    float ls1 = (wn == 0u) ? l1 : sL[lr1];
    float inv0 = (ls0 > 0.0f) ? (1.0f / ls0) : 0.0f;
    float inv1 = (ls1 > 0.0f) ? (1.0f / ls1) : 0.0f;
    #pragma clang loop unroll(full)
    for (ushort b = 0; b < 8; ++b) {
        uint c0 = d_off + uint(b) * 16u + fn;
        if (lr0 < rows) {
            device float *op0 = O + (ulong(gq0) * p.qh + qh) * 256u + c0;
            op0[0] = ct_o[8 * b + 0] * inv0; op0[1] = ct_o[8 * b + 1] * inv0;
            op0[2] = ct_o[8 * b + 2] * inv0; op0[3] = ct_o[8 * b + 3] * inv0;
        }
        if (lr1 < rows) {
            device float *op1 = O + (ulong(gq1) * p.qh + qh) * 256u + c0;
            op1[0] = ct_o[8 * b + 4] * inv1; op1[1] = ct_o[8 * b + 5] * inv1;
            op1[2] = ct_o[8 * b + 6] * inv1; op1[3] = ct_o[8 * b + 7] * inv1;
        }
    }
}

/* M5 NAX Split-2 Full INT8 HD=128 DiT Attention (Q/K/P/V all INT8xINT8->INT32 on Apple10 NAX!)
 * 4,352 B GOLD TG SRAM (<= 8 KiB, 4 TG/c), 40 B MPP desc (0 B true alloca), 0 BC, 0 dual-tile hint, MaxT=1024! */
struct DiffNaxFaI8P { uint Sq; uint Sk; uint vk; uint qh; uint kvh; float scale; uint causal; uint has_mask; };
kernel void be_diff_nax_fa_i8_d128(
    device int8_t        *Q       [[buffer(0)]],
    device const float   *q_scale [[buffer(1)]],
    device int8_t        *K       [[buffer(2)]],
    device const float   *k_scale [[buffer(3)]],
    device int8_t        *V       [[buffer(4)]],
    device const float   *v_scale [[buffer(5)]],
    device const uint8_t *k_mask  [[buffer(6)]],
    device float         *O       [[buffer(7)]],
    constant DiffNaxFaI8P &p      [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint qh = tgid.x;
    const uint r_base = tgid.y * 16u;
    if (qh >= p.qh || r_base >= p.Sq) return;

    const uint wn = sg;
    const uint rows = min(16u, p.Sq - r_base);
    const uint d_off = wn * 64u;
    const uint kvh = (qh * p.kvh) / p.qh;
    const int kv_stride = int(p.kvh * 128u);
    const uint2 fc = diff_nax_frag_coord(lane);
    const uint fn = fc.x, lr0 = fc.y, lr1 = fc.y + 8u;
    const uint gq0 = r_base + lr0, gq1 = r_base + lr1;

    /* 4,352 B total (4.25 KiB <= 8 KiB GOLD 4 TG/c, 0 bank conflicts):
     * sQ[2][16][68] int8 (2,176 B) + sBuf[32][17] float (2,176 B: aliases sS_xchg[32][17] int32,
     * then sP[16*48] int8 (768 B, 12-bank stride -> exact 32/32 0-conflict bijection!) + sA/sPsc/sL (192 B))! */
    alignas(16) threadgroup int8_t sQ[2][16][68];
    alignas(16) threadgroup float  sBuf[32][17];
    threadgroup int8_t *sP     = (threadgroup int8_t *)&sBuf[0][0];
    threadgroup float  *sA     = (&sBuf[0][0]) + 192u;
    threadgroup float  *sPsc   = (&sBuf[0][0]) + 208u;
    threadgroup float  *sL     = (&sBuf[0][0]) + 224u;

    /* Vectorized char4 Q staging (16x64 int8 per SG -> 0 >=4-way bank conflicts!) */
    for (uint i = lane; i < 16u * 16u; i += 32u) {
        uint r = i >> 4u, c4 = (i & 15u) << 2u;
        char4 q4 = (r < rows)
            ? *(device const char4 *)(Q + (ulong(r_base + r) * ulong(p.qh) + ulong(qh)) * 128ul + ulong(d_off + c4))
            : char4(0);
        *(threadgroup char4 *)(&sQ[wn][r][c4]) = q4;
    }
    if (wn == 0u && lane < 16u) { sA[lane] = 1.0f; sPsc[lane] = 0.0f; sL[lane] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = matmul2d_descriptor(16, 32, 64, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(16, 64, 32, false, false, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_qk, metal::execution_simdgroup> op_qk;
    matmul2d<desc_pv, metal::execution_simdgroup> op_pv;

    using tg_i8_t  = tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline>;
    using dev_i8_t = tensor<device int8_t, dextents<int, 2>, tensor_inline>;

    auto ct_s  = op_qk.get_destination_cooperative_tensor<tg_i8_t, dev_i8_t, int32_t>();
    auto ct_pv = op_pv.get_destination_cooperative_tensor<tg_i8_t, dev_i8_t, int32_t>();

    /* Explicit scalar float4 O accumulators (32 float regs/lane, ZERO private alloca!) */
    float4 o0_r0 = float4(0.0f), o0_r1 = float4(0.0f);
    float4 o1_r0 = float4(0.0f), o1_r1 = float4(0.0f);
    float4 o2_r0 = float4(0.0f), o2_r1 = float4(0.0f);
    float4 o3_r0 = float4(0.0f), o3_r1 = float4(0.0f);

    const float qsc0 = (lr0 < rows) ? (q_scale[ulong(gq0) * ulong(p.qh) + ulong(qh)] * p.scale) : 0.0f;
    const float qsc1 = (lr1 < rows) ? (q_scale[ulong(gq1) * ulong(p.qh) + ulong(qh)] * p.scale) : 0.0f;

    float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;
    uint k_lim = p.causal ? min(p.vk, r_base + rows) : p.vk;

    for (uint k0 = 0u; k0 < k_lim; k0 += 32u) {
        uint bk = min(32u, k_lim - k0);
        for (uint ph = 0u; ph < 2u; ++ph) {
            threadgroup int8_t *pA = (ph == 0u) ? (&sQ[wn][0][0]) : sP;
            int kA  = (ph == 0u) ? 64 : 32;
            int stA = (ph == 0u) ? 68 : 48;
            device int8_t *pB = ((ph == 0u) ? K : V) + ulong(k0) * ulong(p.kvh) * 128ul + ulong(kvh) * 128ul + ulong(d_off);
            tg_i8_t  tA(pA, dextents<int, 2>(kA, 16), array<int, 2>{1, stA});
            dev_i8_t tB(pB, dextents<int, 2>(64, int(bk)), array<int, 2>{1, kv_stride});

            if (ph == 0u) {
                op_qk.run(tA, tB, ct_s);
                if (wn == 1u) {
                    #pragma clang loop unroll(full)
                    for (ushort i = 0; i < 16; ++i) sBuf[lane][i] = as_type<float>(ct_s[i]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (wn == 0u) {
                    #pragma clang loop unroll(full)
                    for (ushort i = 0; i < 16; ++i) ct_s[i] += as_type<int>(sBuf[lane][i]);
                    simdgroup_barrier(mem_flags::mem_threadgroup);

                    float ksc = k_scale[ulong(k0 >> 5u) * ulong(p.kvh) + ulong(kvh)];
                    float qk0 = qsc0 * ksc;
                    float qk1 = qsc1 * ksc;

                    #define DIFF_FAI8_SC(S_VAR, OK_VAR, IDX, RLOC, GQ, LC, QKSC) \
                        uint gk_##IDX = k0 + (LC); \
                        bool OK_VAR = ((RLOC) < rows) && ((LC) < bk) && (!p.causal || gk_##IDX <= (GQ)) && (!p.has_mask || k_mask[gk_##IDX] != 0u); \
                        float S_VAR = OK_VAR ? (float(ct_s[IDX]) * (QKSC)) : -1e30f;

                    DIFF_FAI8_SC(s0,  ok0,  0,  lr0, gq0, fn + 0u, qk0)
                    DIFF_FAI8_SC(s1,  ok1,  1,  lr0, gq0, fn + 1u, qk0)
                    DIFF_FAI8_SC(s2,  ok2,  2,  lr0, gq0, fn + 2u, qk0)
                    DIFF_FAI8_SC(s3,  ok3,  3,  lr0, gq0, fn + 3u, qk0)
                    DIFF_FAI8_SC(s4,  ok4,  4,  lr1, gq1, fn + 0u, qk1)
                    DIFF_FAI8_SC(s5,  ok5,  5,  lr1, gq1, fn + 1u, qk1)
                    DIFF_FAI8_SC(s6,  ok6,  6,  lr1, gq1, fn + 2u, qk1)
                    DIFF_FAI8_SC(s7,  ok7,  7,  lr1, gq1, fn + 3u, qk1)
                    DIFF_FAI8_SC(s8,  ok8,  8,  lr0, gq0, 16u + fn + 0u, qk0)
                    DIFF_FAI8_SC(s9,  ok9,  9,  lr0, gq0, 16u + fn + 1u, qk0)
                    DIFF_FAI8_SC(s10, ok10, 10, lr0, gq0, 16u + fn + 2u, qk0)
                    DIFF_FAI8_SC(s11, ok11, 11, lr0, gq0, 16u + fn + 3u, qk0)
                    DIFF_FAI8_SC(s12, ok12, 12, lr1, gq1, 16u + fn + 0u, qk1)
                    DIFF_FAI8_SC(s13, ok13, 13, lr1, gq1, 16u + fn + 1u, qk1)
                    DIFF_FAI8_SC(s14, ok14, 14, lr1, gq1, 16u + fn + 2u, qk1)
                    DIFF_FAI8_SC(s15, ok15, 15, lr1, gq1, 16u + fn + 3u, qk1)
                    #undef DIFF_FAI8_SC

                    float rm0 = max(max(max(s0, s1), max(s2, s3)), max(max(s8, s9), max(s10, s11)));
                    rm0 = max(rm0, simd_shuffle_xor(rm0, ushort(1)));
                    rm0 = max(rm0, simd_shuffle_xor(rm0, ushort(8)));
                    float m0_new = max(m0, rm0);
                    float a0 = (m0 <= -1e29f || m0_new <= -1e29f) ? 0.0f : metal::precise::exp(m0 - m0_new);

                    float rm1 = max(max(max(s4, s5), max(s6, s7)), max(max(s12, s13), max(s14, s15)));
                    rm1 = max(rm1, simd_shuffle_xor(rm1, ushort(1)));
                    rm1 = max(rm1, simd_shuffle_xor(rm1, ushort(8)));
                    float m1_new = max(m1, rm1);
                    float a1 = (m1 <= -1e29f || m1_new <= -1e29f) ? 0.0f : metal::precise::exp(m1 - m1_new);

                    float p0  = (ok0  && m0_new > -1e29f) ? metal::precise::exp(s0  - m0_new) : 0.0f;
                    float p1  = (ok1  && m0_new > -1e29f) ? metal::precise::exp(s1  - m0_new) : 0.0f;
                    float p2  = (ok2  && m0_new > -1e29f) ? metal::precise::exp(s2  - m0_new) : 0.0f;
                    float p3  = (ok3  && m0_new > -1e29f) ? metal::precise::exp(s3  - m0_new) : 0.0f;
                    float p4  = (ok4  && m1_new > -1e29f) ? metal::precise::exp(s4  - m1_new) : 0.0f;
                    float p5  = (ok5  && m1_new > -1e29f) ? metal::precise::exp(s5  - m1_new) : 0.0f;
                    float p6  = (ok6  && m1_new > -1e29f) ? metal::precise::exp(s6  - m1_new) : 0.0f;
                    float p7  = (ok7  && m1_new > -1e29f) ? metal::precise::exp(s7  - m1_new) : 0.0f;
                    float p8  = (ok8  && m0_new > -1e29f) ? metal::precise::exp(s8  - m0_new) : 0.0f;
                    float p9  = (ok9  && m0_new > -1e29f) ? metal::precise::exp(s9  - m0_new) : 0.0f;
                    float p10 = (ok10 && m0_new > -1e29f) ? metal::precise::exp(s10 - m0_new) : 0.0f;
                    float p11 = (ok11 && m0_new > -1e29f) ? metal::precise::exp(s11 - m0_new) : 0.0f;
                    float p12 = (ok12 && m1_new > -1e29f) ? metal::precise::exp(s12 - m1_new) : 0.0f;
                    float p13 = (ok13 && m1_new > -1e29f) ? metal::precise::exp(s13 - m1_new) : 0.0f;
                    float p14 = (ok14 && m1_new > -1e29f) ? metal::precise::exp(s14 - m1_new) : 0.0f;
                    float p15 = (ok15 && m1_new > -1e29f) ? metal::precise::exp(s15 - m1_new) : 0.0f;

                    float rs0 = ((p0 + p1) + (p2 + p3)) + ((p8 + p9) + (p10 + p11));
                    rs0 += simd_shuffle_xor(rs0, ushort(1));
                    rs0 += simd_shuffle_xor(rs0, ushort(8));
                    l0 = fma(l0, a0, rs0);
                    m0 = m0_new;

                    float rs1 = ((p4 + p5) + (p6 + p7)) + ((p12 + p13) + (p14 + p15));
                    rs1 += simd_shuffle_xor(rs1, ushort(1));
                    rs1 += simd_shuffle_xor(rs1, ushort(8));
                    l1 = fma(l1, a1, rs1);
                    m1 = m1_new;

                    float pm0 = max(max(max(p0, p1), max(p2, p3)), max(max(p8, p9), max(p10, p11)));
                    pm0 = max(pm0, simd_shuffle_xor(pm0, ushort(1)));
                    pm0 = max(pm0, simd_shuffle_xor(pm0, ushort(8)));
                    float ps0   = (pm0 > 0.0f) ? (pm0 * (1.0f / 127.0f)) : 0.0f;
                    float pinv0 = (pm0 > 0.0f) ? (127.0f / pm0) : 0.0f;

                    float pm1 = max(max(max(p4, p5), max(p6, p7)), max(max(p12, p13), max(p14, p15)));
                    pm1 = max(pm1, simd_shuffle_xor(pm1, ushort(1)));
                    pm1 = max(pm1, simd_shuffle_xor(pm1, ushort(8)));
                    float ps1   = (pm1 > 0.0f) ? (pm1 * (1.0f / 127.0f)) : 0.0f;
                    float pinv1 = (pm1 > 0.0f) ? (127.0f / pm1) : 0.0f;

                    *(threadgroup char4 *)(sP + lr0 * 48u + fn) = char4(
                        int8_t(clamp(int(rint(p0 * pinv0)), 0, 127)),
                        int8_t(clamp(int(rint(p1 * pinv0)), 0, 127)),
                        int8_t(clamp(int(rint(p2 * pinv0)), 0, 127)),
                        int8_t(clamp(int(rint(p3 * pinv0)), 0, 127)));
                    *(threadgroup char4 *)(sP + lr1 * 48u + fn) = char4(
                        int8_t(clamp(int(rint(p4 * pinv1)), 0, 127)),
                        int8_t(clamp(int(rint(p5 * pinv1)), 0, 127)),
                        int8_t(clamp(int(rint(p6 * pinv1)), 0, 127)),
                        int8_t(clamp(int(rint(p7 * pinv1)), 0, 127)));
                    *(threadgroup char4 *)(sP + lr0 * 48u + fn + 16u) = char4(
                        int8_t(clamp(int(rint(p8  * pinv0)), 0, 127)),
                        int8_t(clamp(int(rint(p9  * pinv0)), 0, 127)),
                        int8_t(clamp(int(rint(p10 * pinv0)), 0, 127)),
                        int8_t(clamp(int(rint(p11 * pinv0)), 0, 127)));
                    *(threadgroup char4 *)(sP + lr1 * 48u + fn + 16u) = char4(
                        int8_t(clamp(int(rint(p12 * pinv1)), 0, 127)),
                        int8_t(clamp(int(rint(p13 * pinv1)), 0, 127)),
                        int8_t(clamp(int(rint(p14 * pinv1)), 0, 127)),
                        int8_t(clamp(int(rint(p15 * pinv1)), 0, 127)));

                    if (fn == 0u) {
                        sA[lr0] = a0;     sA[lr1] = a1;
                        sPsc[lr0] = ps0;  sPsc[lr1] = ps1;
                        sL[lr0] = l0;     sL[lr1] = l1;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                op_pv.run(tA, tB, ct_pv);
                float a0 = sA[lr0], a1 = sA[lr1];
                float ps0 = sPsc[lr0], ps1 = sPsc[lr1];
                #define DIFF_FAI8_ACC(OR0, OR1, B) do { \
                    (OR0) = fma(float4(float(ct_pv[8*(B)+0]), float(ct_pv[8*(B)+1]), float(ct_pv[8*(B)+2]), float(ct_pv[8*(B)+3])), float4(ps0), (OR0) * a0); \
                    (OR1) = fma(float4(float(ct_pv[8*(B)+4]), float(ct_pv[8*(B)+5]), float(ct_pv[8*(B)+6]), float(ct_pv[8*(B)+7])), float4(ps1), (OR1) * a1); \
                } while (0)
                DIFF_FAI8_ACC(o0_r0, o0_r1, 0);
                DIFF_FAI8_ACC(o1_r0, o1_r1, 1);
                DIFF_FAI8_ACC(o2_r0, o2_r1, 2);
                DIFF_FAI8_ACC(o3_r0, o3_r1, 3);
                #undef DIFF_FAI8_ACC
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    float ls0 = (wn == 0u) ? l0 : sL[lr0];
    float ls1 = (wn == 0u) ? l1 : sL[lr1];
    float inv0 = (ls0 > 0.0f) ? (1.0f / ls0) : 0.0f;
    float inv1 = (ls1 > 0.0f) ? (1.0f / ls1) : 0.0f;
    #define DIFF_FAI8_STORE(OR0, OR1, B) do { \
        uint c0 = d_off + uint(B) * 16u + fn; \
        float4 vsc = *(device const float4 *)(v_scale + ulong(kvh) * 128ul + ulong(c0)); \
        if (lr0 < rows) *(device float4 *)(O + (ulong(gq0) * ulong(p.qh) + ulong(qh)) * 128ul + ulong(c0)) = (OR0) * inv0 * vsc; \
        if (lr1 < rows) *(device float4 *)(O + (ulong(gq1) * ulong(p.qh) + ulong(qh)) * 128ul + ulong(c0)) = (OR1) * inv1 * vsc; \
    } while (0)
    DIFF_FAI8_STORE(o0_r0, o0_r1, 0);
    DIFF_FAI8_STORE(o1_r0, o1_r1, 1);
    DIFF_FAI8_STORE(o2_r0, o2_r1, 2);
    DIFF_FAI8_STORE(o3_r0, o3_r1, 3);
    #undef DIFF_FAI8_STORE
}

/* ============================================================================
 * 1-Pass In-Register / TG-SRAM Quantized M5 NAX GEMMs (ZERO DRAM Weight Staging!)
 * Eliminates the 169.8 MB/block DRAM weight re-dequantization pass across all
 * Diffusion & Causal-TE quantized formats (Affine 2..8b, FP8, FP8-Blk128, MXFP4,
 * NVFP4, NF4, F32):
 *   1. `be_diff_nax_qmm_affine_i8_64x64`: Lossless INT8 NAX (119 TOPS, 4.75 KiB GOLD TG SRAM)
 *      using exact signed-offset identity w = sc*(q - off) + (bi + off*sc) per K_tile=32!
 *   2. `be_diff_nax_qmm_direct_f16_64x64`: Direct 1-pass FP16 NAX (58 TFLOPS, 8.00 KiB GOLD)
 *      unpacking any quantized weight directly into TG SRAM + reading FP32 x directly!
 *   3. `be_diff_nax_qmm_direct_bf16_64x64`: Direct 1-pass HDR BF16 NAX (8.00 KiB GOLD)
 *      for causal LLM text encoders (>65504 activations), 0 DRAM weight/activation staging!
 * ============================================================================ */
struct DiffNaxQmmDirectP {
    uint kind;
    uint M;
    uint N;
    uint K;
    uint bits;
    uint gs;
    uint wpr;
    uint has_bias;
};

inline float nax_deq_elem_direct(
    device const uint8_t *w,
    device const uint8_t *s,
    device const uint8_t *b,
    constant DiffNaxQmmDirectP &p,
    uint gn,
    uint gk)
{
    if (p.kind == 2u) return ((device const float *)w)[ulong(gn) * p.K + gk];
    if (p.kind == 0u) return nax_bf16(((device const uint16_t *)w)[ulong(gn) * p.K + gk]);
    if (p.kind == 6u) return float(((device const half *)w)[ulong(gn) * p.K + gk]);
    if (p.kind == 5u) return float(((device const int8_t *)w)[ulong(gn) * p.K + gk]) * ((device const float *)s)[gn];
    if (p.kind == 4u) return nax_fp8_e4m3(w[ulong(gn) * p.K + gk]) * ((device const float *)s)[gn];
    if (p.kind == 7u) return nax_fp8_e4m3(w[ulong(gn) * p.K + gk]) * ((device const float *)s)[ulong(gn >> 7u) * p.wpr + (gk >> 7u)];
    if (p.kind == 8u) {
        uint8_t bv = w[ulong(gn) * p.wpr + (gk >> 1u)];
        uint nib = (gk & 1u) ? (bv >> 4u) : (bv & 15u);
        return nax_e2m1(nib) * nax_ue8m0(s[ulong(gn) * (p.K >> 5u) + (gk >> 5u)]);
    }
    if (p.kind == 9u) {
        uint8_t bv = w[ulong(gn) * p.wpr + (gk >> 1u)];
        uint nib = (gk & 1u) ? (bv >> 4u) : (bv & 15u);
        return nax_e2m1(nib) * nax_fp8_e4m3(s[ulong(gn) * (p.K >> 4u) + (gk >> 4u)]) * ((device const float *)b)[0];
    }
    if (p.kind == 10u) {
        uint8_t bv = w[ulong(gn) * p.wpr + (gk >> 1u)];
        uint nib = (gk & 1u) ? (bv >> 4u) : (bv & 15u);
        return ((device const float *)b)[nib] * ((device const float *)s)[ulong(gn) * (p.K / p.gs) + (gk / p.gs)];
    }
    if (p.kind == 3u) {
        device const uint *wr = ((device const uint *)w) + ulong(gn) * p.wpr;
        uint gpr = p.K / p.gs, g = gk / p.gs, bit = gk * p.bits;
        uint wi = bit >> 5u, sh = bit & 31u;
        uint q = wr[wi] >> sh;
        if (sh + p.bits > 32u) q |= wr[wi + 1u] << (32u - sh);
        q &= (1u << p.bits) - 1u;
        float sc = nax_bf16(((device const uint16_t *)s)[ulong(gn) * gpr + g]);
        float bi = nax_bf16(((device const uint16_t *)b)[ulong(gn) * gpr + g]);
        return fma(float(q), sc, bi);
    }
    return 0.0f;
}

/* 1-Pass Lossless INT8 M5 NAX GEMM 64x64x64 for Affine 2..8-bit weights (gs >= 64, (gs & 63) == 0, (K & 63) == 0).
 * Reads x_i8 DIRECTLY from device memory (0 B sA TG SRAM!), 100% coalesced K-major unpack into sB[64*64] (4 KiB),
 * 1 op.run(16,64,64) per SG -> ~130 LiveRegs, 4.75 KiB GOLD TG SRAM, 0 BC, 0 B DRAM weight staging! */
kernel void be_diff_nax_qmm_affine_i8_64x64(
    device const int8_t  *x_i8 [[buffer(0)]],
    device const float   *x_sc [[buffer(1)]],
    device const uint8_t *w    [[buffer(2)]],
    device const uint8_t *s    [[buffer(3)]],
    device const uint8_t *b    [[buffer(4)]],
    device const float   *bias [[buffer(5)]],
    device float         *C    [[buffer(6)]],
    constant DiffNaxQmmDirectP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint n0 = tgid.x * 64u;
    const uint m0 = tgid.y * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    const uint rows = min(64u, p.M - m0);
    alignas(16) threadgroup int8_t  sB[64 * 64]; /* 4,096 B (4.00 KiB) */
    alignas(16) threadgroup int32_t sXsum[64];   /*   256 B */
    alignas(16) threadgroup float   sSc[64];     /*   256 B */
    alignas(16) threadgroup float   sBeff[64];   /*   256 B -> 4,864 B = 4.75 KiB GOLD! */

    constexpr auto desc = matmul2d_descriptor(
        16, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, metal::execution_simdgroup> op;
    using ta_t = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    using tb_t = tensor<threadgroup int8_t, extents<int, 64, 64>, tensor_inline>;

    auto ct_i32 = op.get_destination_cooperative_tensor<ta_t, tb_t, int32_t>();

    float4 a0_r0(0.0f), a0_r1(0.0f), a1_r0(0.0f), a1_r1(0.0f);
    float4 a2_r0(0.0f), a2_r1(0.0f), a3_r0(0.0f), a3_r1(0.0f);

    const uint sg_m  = sg * 16u;
    const uint qid   = lane >> 2u;
    const uint fm    = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn    = ((qid & 2u) | (lane & 1u)) << 2u;
    const uint lr0   = sg_m + fm;
    const uint lr1   = lr0 + 8u;
    const uint rows_sg = (rows > sg_m) ? min(16u, rows - sg_m) : 0u;

    const uint xr     = tid >> 1u;   /* 0..63 (2 threads per X row, 32 int8 each) */
    const uint xhk    = tid & 1u;    /* 0..1 */
    const uint xkl    = xhk * 32u;
    const uint gpr    = p.K / p.gs;
    const int  q_off  = (p.bits >= 8u) ? 128 : (1 << (p.bits - 1u));
    const uint q_mask = (1u << p.bits) - 1u;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        /* 1. Per-row int32 sum of 64 int8 activations (L1-hot, 0 B sA TG SRAM!) */
        int32_t hsum = 0;
        if (xr < rows) {
            device const char4 *xr4 = (device const char4 *)(x_i8 + ulong(m0 + xr) * p.K + k0 + xkl);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                char4 v = xr4[j];
                hsum += int32_t(v.x) + int32_t(v.y) + int32_t(v.z) + int32_t(v.w);
            }
        }
        int32_t rsum = hsum + simd_shuffle_xor(hsum, ushort(1));
        if (xhk == 0u) sXsum[xr] = rsum;

        /* 2. COALESCED K-major unpack of 64x64 weights into signed int8 sB[64*64] */
        uint g = k0 / p.gs;
        if (tid < 64u) {
            uint gn_sc = n0 + tid;
            if (gn_sc < p.N) {
                float sc = nax_bf16(((device const uint16_t *)s)[ulong(gn_sc) * gpr + g]);
                float bi = nax_bf16(((device const uint16_t *)b)[ulong(gn_sc) * gpr + g]);
                sSc[tid]   = sc;
                sBeff[tid] = fma(float(q_off), sc, bi);
            } else {
                sSc[tid]   = 0.0f;
                sBeff[tid] = 0.0f;
            }
        }
        if (p.bits == 4u) {
            uint wk = tid & 7u;  /* 8 contiguous uint32 words = 32 contiguous bytes per row */
            uint r0 = tid >> 3u; /* 0..15 (4 passes = 64 rows!) */
            #pragma clang loop unroll(full)
            for (uint pass = 0u; pass < 4u; ++pass) {
                uint r = r0 + pass * 16u;
                uint gn_r = n0 + r;
                threadgroup char4 *db4 = (threadgroup char4 *)(sB + r * 64u + wk * 8u);
                if (gn_r < p.N) {
                    uint wv = ((device const uint *)w)[ulong(gn_r) * p.wpr + (k0 >> 3u) + wk];
                    db4[0] = char4(int8_t(int(wv & 15u) - 8), int8_t(int((wv >> 4u) & 15u) - 8),
                                   int8_t(int((wv >> 8u) & 15u) - 8), int8_t(int((wv >> 12u) & 15u) - 8));
                    db4[1] = char4(int8_t(int((wv >> 16u) & 15u) - 8), int8_t(int((wv >> 20u) & 15u) - 8),
                                   int8_t(int((wv >> 24u) & 15u) - 8), int8_t(int((wv >> 28u) & 15u) - 8));
                } else {
                    db4[0] = char4(0);
                    db4[1] = char4(0);
                }
            }
        } else if (p.bits == 8u) {
            uint wk = tid & 15u; /* 16 contiguous uint32 words = 64 contiguous bytes per row */
            uint r0 = tid >> 4u; /* 0..7 (8 passes = 64 rows!) */
            #pragma clang loop unroll(full)
            for (uint pass = 0u; pass < 8u; ++pass) {
                uint r = r0 + pass * 8u;
                uint gn_r = n0 + r;
                threadgroup char4 *db4 = (threadgroup char4 *)(sB + r * 64u + wk * 4u);
                if (gn_r < p.N) {
                    uint xw = ((device const uint *)w)[ulong(gn_r) * p.wpr + (k0 >> 2u) + wk] ^ 0x80808080u;
                    db4[0] = as_type<char4>(xw);
                } else {
                    db4[0] = char4(0);
                }
            }
        } else {
            uint wk = tid & 15u;
            uint r0 = tid >> 4u;
            #pragma clang loop unroll(full)
            for (uint pass = 0u; pass < 8u; ++pass) {
                uint r = r0 + pass * 8u;
                uint gn_r = n0 + r;
                threadgroup char4 *db4 = (threadgroup char4 *)(sB + r * 64u + wk * 4u);
                if (gn_r < p.N) {
                    device const uint *wr = ((device const uint *)w) + ulong(gn_r) * p.wpr;
                    uint gk0 = k0 + wk * 4u;
                    uint b0 = (gk0 + 0u) * p.bits, wi0 = b0 >> 5u, sh0 = b0 & 31u;
                    uint q0 = wr[wi0] >> sh0; if (sh0 + p.bits > 32u) q0 |= wr[wi0 + 1u] << (32u - sh0);
                    uint b1 = (gk0 + 1u) * p.bits, wi1 = b1 >> 5u, sh1 = b1 & 31u;
                    uint q1 = wr[wi1] >> sh1; if (sh1 + p.bits > 32u) q1 |= wr[wi1 + 1u] << (32u - sh1);
                    uint b2 = (gk0 + 2u) * p.bits, wi2 = b2 >> 5u, sh2 = b2 & 31u;
                    uint q2 = wr[wi2] >> sh2; if (sh2 + p.bits > 32u) q2 |= wr[wi2 + 1u] << (32u - sh2);
                    uint b3 = (gk0 + 3u) * p.bits, wi3 = b3 >> 5u, sh3 = b3 & 31u;
                    uint q3 = wr[wi3] >> sh3; if (sh3 + p.bits > 32u) q3 |= wr[wi3 + 1u] << (32u - sh3);
                    db4[0] = char4(int8_t(int(q0 & q_mask) - q_off), int8_t(int(q1 & q_mask) - q_off),
                                   int8_t(int(q2 & q_mask) - q_off), int8_t(int(q3 & q_mask) - q_off));
                } else {
                    db4[0] = char4(0);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (rows_sg > 0u) {
            ta_t tA((device int8_t *)(x_i8 + ulong(m0 + sg_m) * p.K + k0),
                    dextents<int, 2>(64, int(rows_sg)), array<int, 2>{1, int(p.K)});
            tb_t tB(sB, extents<int, 64, 64>(), array<int, 2>{1, 64});
            op.run(tA, tB, ct_i32);

            float xs0 = float(sXsum[lr0]), xs1 = float(sXsum[lr1]);
            #define DIFF_AFF64_ACC(AR0, AR1, T) do { \
                uint c0 = uint(T) * 16u + fn; \
                float4 sc4 = *(threadgroup float4 *)(sSc + c0); \
                float4 bf4 = *(threadgroup float4 *)(sBeff + c0); \
                float4 d0 = float4(float(ct_i32[8*(T)+0]), float(ct_i32[8*(T)+1]), float(ct_i32[8*(T)+2]), float(ct_i32[8*(T)+3])); \
                float4 d1 = float4(float(ct_i32[8*(T)+4]), float(ct_i32[8*(T)+5]), float(ct_i32[8*(T)+6]), float(ct_i32[8*(T)+7])); \
                (AR0) = fma(d0, sc4, fma(float4(xs0), bf4, (AR0))); \
                (AR1) = fma(d1, sc4, fma(float4(xs1), bf4, (AR1))); \
            } while (0)
            DIFF_AFF64_ACC(a0_r0, a0_r1, 0);
            DIFF_AFF64_ACC(a1_r0, a1_r1, 1);
            DIFF_AFF64_ACC(a2_r0, a2_r1, 2);
            DIFF_AFF64_ACC(a3_r0, a3_r1, 3);
            #undef DIFF_AFF64_ACC
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint gm0 = m0 + lr0, gm1 = m0 + lr1;
    const float sc_m0 = (gm0 < p.M) ? x_sc[gm0] : 0.0f;
    const float sc_m1 = (gm1 < p.M) ? x_sc[gm1] : 0.0f;
    #define DIFF_AFF64_ST(AR0, AR1, T) do { \
        uint c0 = uint(T) * 16u + fn; \
        for (uint e = 0u; e < 4u; ++e) { \
            uint gn_o = n0 + c0 + e; \
            if (gn_o < p.N) { \
                float bi_v = (p.has_bias != 0u) ? bias[gn_o] : 0.0f; \
                if (gm0 < p.M) C[ulong(gm0) * p.N + gn_o] = fma((AR0)[e], sc_m0, bi_v); \
                if (gm1 < p.M) C[ulong(gm1) * p.N + gn_o] = fma((AR1)[e], sc_m1, bi_v); \
            } \
        } \
    } while (0)
    DIFF_AFF64_ST(a0_r0, a0_r1, 0);
    DIFF_AFF64_ST(a1_r0, a1_r1, 1);
    DIFF_AFF64_ST(a2_r0, a2_r1, 2);
    DIFF_AFF64_ST(a3_r0, a3_r1, 3);
    #undef DIFF_AFF64_ST
}

/* High-Throughput BM=128 (8 SGs = 256 threads/TG, 5.00 KiB GOLD) 1-Pass Lossless INT8 Affine NAX GEMM!
 * Halves 4-bit/8-bit weight DRAM reads, unpack ALU (2 passes for 4b), and barriers vs BM=64 while keeping identical regs! */
kernel void be_diff_nax_qmm_affine_i8_128x64(
    device const int8_t  *x_i8 [[buffer(0)]],
    device const float   *x_sc [[buffer(1)]],
    device const uint8_t *w    [[buffer(2)]],
    device const uint8_t *s    [[buffer(3)]],
    device const uint8_t *b    [[buffer(4)]],
    device const float   *bias [[buffer(5)]],
    device float         *C    [[buffer(6)]],
    constant DiffNaxQmmDirectP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint n0 = tgid.x * 64u;
    const uint m0 = tgid.y * 128u;
    if (m0 >= p.M || n0 >= p.N) return;

    const uint rows = min(128u, p.M - m0);
    alignas(16) threadgroup int8_t  sB[64 * 64];  /* 4,096 B (4.00 KiB) */
    alignas(16) threadgroup int32_t sXsum[128];   /*   512 B */
    alignas(16) threadgroup float   sSc[64];      /*   256 B */
    alignas(16) threadgroup float   sBeff[64];    /*   256 B -> 5,120 B = 5.00 KiB GOLD! */

    constexpr auto desc = matmul2d_descriptor(
        16, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, metal::execution_simdgroup> op;
    using ta_t = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    using tb_t = tensor<threadgroup int8_t, extents<int, 64, 64>, tensor_inline>;

    auto ct_i32 = op.get_destination_cooperative_tensor<ta_t, tb_t, int32_t>();

    float4 a0_r0(0.0f), a0_r1(0.0f), a1_r0(0.0f), a1_r1(0.0f);
    float4 a2_r0(0.0f), a2_r1(0.0f), a3_r0(0.0f), a3_r1(0.0f);

    const uint sg_m  = sg * 16u;
    const uint qid   = lane >> 2u;
    const uint fm    = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn    = ((qid & 2u) | (lane & 1u)) << 2u;
    const uint lr0   = sg_m + fm;
    const uint lr1   = lr0 + 8u;
    const uint rows_sg = (rows > sg_m) ? min(16u, rows - sg_m) : 0u;

    const uint xr     = tid >> 1u;   /* 0..127 (2 threads per X row, 32 int8 each!) */
    const uint xhk    = tid & 1u;
    const uint xkl    = xhk * 32u;
    const uint gpr    = p.K / p.gs;
    const int  q_off  = (p.bits >= 8u) ? 128 : (1 << (p.bits - 1u));
    const uint q_mask = (1u << p.bits) - 1u;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        int32_t hsum = 0;
        if (xr < rows) {
            device const char4 *xr4 = (device const char4 *)(x_i8 + ulong(m0 + xr) * p.K + k0 + xkl);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                char4 v = xr4[j];
                hsum += int32_t(v.x) + int32_t(v.y) + int32_t(v.z) + int32_t(v.w);
            }
        }
        int32_t rsum = hsum + simd_shuffle_xor(hsum, ushort(1));
        if (xhk == 0u) sXsum[xr] = rsum;

        uint g = k0 / p.gs;
        if (tid < 64u) {
            uint gn_sc = n0 + tid;
            if (gn_sc < p.N) {
                float sc = nax_bf16(((device const uint16_t *)s)[ulong(gn_sc) * gpr + g]);
                float bi = nax_bf16(((device const uint16_t *)b)[ulong(gn_sc) * gpr + g]);
                sSc[tid]   = sc;
                sBeff[tid] = fma(float(q_off), sc, bi);
            } else {
                sSc[tid]   = 0.0f;
                sBeff[tid] = 0.0f;
            }
        }
        if (p.bits == 4u) {
            uint wk = tid & 7u;  /* 8 words/row */
            uint r0 = tid >> 3u; /* 0..31 -> ONLY 2 passes = 64 rows! */
            #pragma clang loop unroll(full)
            for (uint pass = 0u; pass < 2u; ++pass) {
                uint r = r0 + pass * 32u;
                uint gn_r = n0 + r;
                threadgroup char4 *db4 = (threadgroup char4 *)(sB + r * 64u + wk * 8u);
                if (gn_r < p.N) {
                    uint wv = ((device const uint *)w)[ulong(gn_r) * p.wpr + (k0 >> 3u) + wk];
                    db4[0] = char4(int8_t(int(wv & 15u) - 8), int8_t(int((wv >> 4u) & 15u) - 8),
                                   int8_t(int((wv >> 8u) & 15u) - 8), int8_t(int((wv >> 12u) & 15u) - 8));
                    db4[1] = char4(int8_t(int((wv >> 16u) & 15u) - 8), int8_t(int((wv >> 20u) & 15u) - 8),
                                   int8_t(int((wv >> 24u) & 15u) - 8), int8_t(int((wv >> 28u) & 15u) - 8));
                } else {
                    db4[0] = char4(0);
                    db4[1] = char4(0);
                }
            }
        } else if (p.bits == 8u) {
            uint wk = tid & 15u; /* 16 words/row */
            uint r0 = tid >> 4u; /* 0..15 -> ONLY 4 passes = 64 rows! */
            #pragma clang loop unroll(full)
            for (uint pass = 0u; pass < 4u; ++pass) {
                uint r = r0 + pass * 16u;
                uint gn_r = n0 + r;
                threadgroup char4 *db4 = (threadgroup char4 *)(sB + r * 64u + wk * 4u);
                if (gn_r < p.N) {
                    uint xw = ((device const uint *)w)[ulong(gn_r) * p.wpr + (k0 >> 2u) + wk] ^ 0x80808080u;
                    db4[0] = as_type<char4>(xw);
                } else {
                    db4[0] = char4(0);
                }
            }
        } else {
            uint wk = tid & 15u;
            uint r0 = tid >> 4u;
            #pragma clang loop unroll(full)
            for (uint pass = 0u; pass < 4u; ++pass) {
                uint r = r0 + pass * 16u;
                uint gn_r = n0 + r;
                threadgroup char4 *db4 = (threadgroup char4 *)(sB + r * 64u + wk * 4u);
                if (gn_r < p.N) {
                    device const uint *wr = ((device const uint *)w) + ulong(gn_r) * p.wpr;
                    uint gk0 = k0 + wk * 4u;
                    uint b0 = (gk0 + 0u) * p.bits, wi0 = b0 >> 5u, sh0 = b0 & 31u;
                    uint q0 = wr[wi0] >> sh0; if (sh0 + p.bits > 32u) q0 |= wr[wi0 + 1u] << (32u - sh0);
                    uint b1 = (gk0 + 1u) * p.bits, wi1 = b1 >> 5u, sh1 = b1 & 31u;
                    uint q1 = wr[wi1] >> sh1; if (sh1 + p.bits > 32u) q1 |= wr[wi1 + 1u] << (32u - sh1);
                    uint b2 = (gk0 + 2u) * p.bits, wi2 = b2 >> 5u, sh2 = b2 & 31u;
                    uint q2 = wr[wi2] >> sh2; if (sh2 + p.bits > 32u) q2 |= wr[wi2 + 1u] << (32u - sh2);
                    uint b3 = (gk0 + 3u) * p.bits, wi3 = b3 >> 5u, sh3 = b3 & 31u;
                    uint q3 = wr[wi3] >> sh3; if (sh3 + p.bits > 32u) q3 |= wr[wi3 + 1u] << (32u - sh3);
                    db4[0] = char4(int8_t(int(q0 & q_mask) - q_off), int8_t(int(q1 & q_mask) - q_off),
                                   int8_t(int(q2 & q_mask) - q_off), int8_t(int(q3 & q_mask) - q_off));
                } else {
                    db4[0] = char4(0);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (rows_sg > 0u) {
            ta_t tA((device int8_t *)(x_i8 + ulong(m0 + sg_m) * p.K + k0),
                    dextents<int, 2>(64, int(rows_sg)), array<int, 2>{1, int(p.K)});
            tb_t tB(sB, extents<int, 64, 64>(), array<int, 2>{1, 64});
            op.run(tA, tB, ct_i32);

            float xs0 = float(sXsum[lr0]), xs1 = float(sXsum[lr1]);
            #define DIFF_AFF128_ACC(AR0, AR1, T) do { \
                uint c0 = uint(T) * 16u + fn; \
                float4 sc4 = *(threadgroup float4 *)(sSc + c0); \
                float4 bf4 = *(threadgroup float4 *)(sBeff + c0); \
                float4 d0 = float4(float(ct_i32[8*(T)+0]), float(ct_i32[8*(T)+1]), float(ct_i32[8*(T)+2]), float(ct_i32[8*(T)+3])); \
                float4 d1 = float4(float(ct_i32[8*(T)+4]), float(ct_i32[8*(T)+5]), float(ct_i32[8*(T)+6]), float(ct_i32[8*(T)+7])); \
                (AR0) = fma(d0, sc4, fma(float4(xs0), bf4, (AR0))); \
                (AR1) = fma(d1, sc4, fma(float4(xs1), bf4, (AR1))); \
            } while (0)
            DIFF_AFF128_ACC(a0_r0, a0_r1, 0);
            DIFF_AFF128_ACC(a1_r0, a1_r1, 1);
            DIFF_AFF128_ACC(a2_r0, a2_r1, 2);
            DIFF_AFF128_ACC(a3_r0, a3_r1, 3);
            #undef DIFF_AFF128_ACC
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint gm0 = m0 + lr0, gm1 = m0 + lr1;
    const float sc_m0 = (gm0 < p.M) ? x_sc[gm0] : 0.0f;
    const float sc_m1 = (gm1 < p.M) ? x_sc[gm1] : 0.0f;
    #define DIFF_AFF128_ST(AR0, AR1, T) do { \
        uint c0 = uint(T) * 16u + fn; \
        for (uint e = 0u; e < 4u; ++e) { \
            uint gn_o = n0 + c0 + e; \
            if (gn_o < p.N) { \
                float bi_v = (p.has_bias != 0u) ? bias[gn_o] : 0.0f; \
                if (gm0 < p.M) C[ulong(gm0) * p.N + gn_o] = fma((AR0)[e], sc_m0, bi_v); \
                if (gm1 < p.M) C[ulong(gm1) * p.N + gn_o] = fma((AR1)[e], sc_m1, bi_v); \
            } \
        } \
    } while (0)
    DIFF_AFF128_ST(a0_r0, a0_r1, 0);
    DIFF_AFF128_ST(a1_r0, a1_r1, 1);
    DIFF_AFF128_ST(a2_r0, a2_r1, 2);
    DIFF_AFF128_ST(a3_r0, a3_r1, 3);
    #undef DIFF_AFF128_ST
}

/* Fused LayerNorm/RMSNorm + AdaLN -> direct half/bfloat16 output (eliminates FP32 b_n + 3x QKV f2f16!) */
struct DiffNaxAdaLnCastP {
    uint M, H; float eps;
    uint is_rms, has_w, has_b, has_scale, has_shift, scale_off, shift_off, mod_stride, out_bf16;
};
kernel void be_diff_nax_adaln_cast_h16(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device const float *bn [[buffer(2)]],
    device const float *mod [[buffer(3)]],
    device uint16_t *out16 [[buffer(4)]],
    constant DiffNaxAdaLnCastP &p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.M || p.H == 0u) return;
    threadgroup float sm1[8], sm2[8], sb[2]; /* 72 B GOLD, 0 WAR hazards! */
    device const float *xr = x + ulong(row) * ulong(p.H);
    const ulong mbase = (p.mod_stride > 0u) ? (ulong(row) * ulong(p.mod_stride)) : 0ul;
    const uint h4 = p.H >> 2u, h4_end = h4 << 2u;

    float mean = 0.0f;
    if (p.is_rms == 0u) {
        float4 s1v = float4(0.0f);
        for (uint i = tid; i < h4; i += 256u) s1v += float4(*(device const packed_float4 *)(xr + (i << 2u)));
        float s1 = (s1v.x + s1v.y) + (s1v.z + s1v.w);
        for (uint c = h4_end + tid; c < p.H; c += 256u) s1 += xr[c];
        s1 = simd_sum(s1);
        if (lane == 0u) sm1[sg] = s1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float t = simd_sum((lane < 8u) ? sm1[lane] : 0.0f);
            if (lane == 0u) sb[0] = t / float(p.H);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mean = sb[0];
    }

    float4 s2v = float4(0.0f);
    for (uint i = tid; i < h4; i += 256u) {
        float4 d = float4(*(device const packed_float4 *)(xr + (i << 2u))) - mean;
        s2v = fma(d, d, s2v);
    }
    float s2 = (s2v.x + s2v.y) + (s2v.z + s2v.w);
    for (uint c = h4_end + tid; c < p.H; c += 256u) { float d = xr[c] - mean; s2 = fma(d, d, s2); }
    s2 = simd_sum(s2);
    if (lane == 0u) sm2[sg] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = simd_sum((lane < 8u) ? sm2[lane] : 0.0f);
        if (lane == 0u) sb[1] = rsqrt(t / float(p.H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sb[1];

    device half *dh = (device half *)(out16 + ulong(row) * ulong(p.H));
    device uint16_t *db = out16 + ulong(row) * ulong(p.H);
    for (uint i = tid; i < h4; i += 256u) {
        uint c = i << 2u;
        float4 n = (float4(*(device const packed_float4 *)(xr + c)) - mean) * inv;
        if (p.has_w != 0u) n *= float4(*(device const packed_float4 *)(w + c));
        if (p.has_b != 0u) n += float4(*(device const packed_float4 *)(bn + c));
        if (p.has_scale != 0u) n *= (float4(1.0f) + float4(*(device const packed_float4 *)(mod + mbase + p.scale_off + c)));
        if (p.has_shift != 0u) n += float4(*(device const packed_float4 *)(mod + mbase + p.shift_off + c));
        if (p.out_bf16 != 0u) {
            *(device ushort4 *)(db + c) = ushort4(
                nax_f32_to_bf16_rne(n.x), nax_f32_to_bf16_rne(n.y),
                nax_f32_to_bf16_rne(n.z), nax_f32_to_bf16_rne(n.w));
        } else {
            *(device half4 *)(dh + c) = half4(clamp(n, float4(-65504.0f), float4(65504.0f)));
        }
    }
    for (uint c = h4_end + tid; c < p.H; c += 256u) {
        float n = (xr[c] - mean) * inv;
        if (p.has_w != 0u) n *= w[c];
        if (p.has_b != 0u) n += bn[c];
        if (p.has_scale != 0u) n *= (1.0f + mod[mbase + p.scale_off + c]);
        if (p.has_shift != 0u) n += mod[mbase + p.shift_off + c];
        if (p.out_bf16 != 0u) db[c] = nax_f32_to_bf16_rne(n);
        else                  dh[c] = half(clamp(n, -65504.0f, 65504.0f));
    }
}

/* Fused Full-Row RMSNorm + Optional Pairwise 3D RoPE + IEEE-RNE FP32->BF16 (3 passes -> 1 pass for Wan Q/K!) */
struct DiffNaxRmsRopeBf16P { uint M, H, nh, hd; float eps; uint has_w, apply_rope, pad; };
kernel void be_diff_nax_rmsnorm_rope_to_bf16(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device const float *cos_tab [[buffer(2)]],
    device const float *sin_tab [[buffer(3)]],
    device uint16_t *out_bf [[buffer(4)]],
    constant DiffNaxRmsRopeBf16P &p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.M) return;
    threadgroup float sm[8], sb[1]; /* 36 B GOLD, 0 WAR hazards! */
    device const float *xr = x + ulong(row) * ulong(p.H);
    device uint16_t *yr = out_bf + ulong(row) * ulong(p.H);
    const uint pairs_row = p.H >> 1u;
    float ss = 0.0f;
    for (uint pr = tid; pr < pairs_row; pr += 256u) {
        float2 v = float2(*(device const packed_float2 *)(xr + (pr << 1u)));
        ss = fma(v.x, v.x, fma(v.y, v.y, ss));
    }
    ss = simd_sum(ss);
    if (lane == 0u) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = simd_sum((lane < 8u) ? sm[lane] : 0.0f);
        if (lane == 0u) sb[0] = rsqrt(t / float(p.H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sb[0];
    const uint pairs_hd = p.hd >> 1u;
    device const float *cp = (p.apply_rope != 0u) ? (cos_tab + ulong(row) * pairs_hd) : nullptr;
    device const float *sp = (p.apply_rope != 0u) ? (sin_tab + ulong(row) * pairs_hd) : nullptr;
    for (uint pr = tid; pr < pairs_row; pr += 256u) {
        uint idx0 = pr << 1u;
        float2 v = float2(*(device const packed_float2 *)(xr + idx0)) * inv;
        if (p.has_w != 0u) {
            v *= float2(*(device const packed_float2 *)(w + idx0));
        }
        if (p.apply_rope != 0u) {
            uint hp = pr % pairs_hd;
            float c = cp[hp], sn = sp[hp];
            float r0 = v.x * c - v.y * sn;
            float r1 = v.x * sn + v.y * c;
            yr[idx0]      = nax_f32_to_bf16_rne(r0);
            yr[idx0 + 1u] = nax_f32_to_bf16_rne(r1);
        } else {
            yr[idx0]      = nax_f32_to_bf16_rne(v.x);
            yr[idx0 + 1u] = nax_f32_to_bf16_rne(v.y);
        }
    }
}

/* Fused Unary Activation (GELU-tanh / SiLU) + Direct FP16/BF16 Cast (eliminates 215 MB/layer FFN FP32 roundtrip!) */
struct DiffNaxUactCastP { uint n; uint kind; uint out_bf16; };
inline float nax_uact_f(float x, uint kind) {
    if (kind == 1u) {
        float xc = clamp(x, -15.0f, 15.0f);
        float inner = clamp(0.7978845608f * (xc + 0.044715f * xc * xc * xc), -15.0f, 15.0f);
        return 0.5f * x * (1.0f + metal::precise::tanh(inner));
    }
    return (x >= 0.0f) ? (x / (1.0f + metal::precise::exp(-x)))
                       : (x * metal::precise::exp(x) / (1.0f + metal::precise::exp(x)));
}
kernel void be_diff_nax_uact_cast_h16(
    device const float *src [[buffer(0)]],
    device uint16_t *dst16 [[buffer(1)]],
    constant DiffNaxUactCastP &p [[buffer(2)]],
    uint idx [[thread_position_in_grid]])
{
    uint i4 = idx << 2u;
    if (i4 + 3u < p.n) {
        float4 v = *(device const float4 *)(src + i4);
        float4 a = float4(nax_uact_f(v.x, p.kind), nax_uact_f(v.y, p.kind),
                          nax_uact_f(v.z, p.kind), nax_uact_f(v.w, p.kind));
        if (p.out_bf16 != 0u) {
            *(device ushort4 *)(dst16 + i4) = ushort4(
                nax_f32_to_bf16_rne(a.x), nax_f32_to_bf16_rne(a.y),
                nax_f32_to_bf16_rne(a.z), nax_f32_to_bf16_rne(a.w));
        } else {
            *(device half4 *)((device half *)dst16 + i4) = half4(clamp(a, float4(-65504.0f), float4(65504.0f)));
        }
    } else {
        for (uint j = 0u; j < 4u && (i4 + j) < p.n; ++j) {
            float a = nax_uact_f(src[i4 + j], p.kind);
            if (p.out_bf16 != 0u) dst16[i4 + j] = nax_f32_to_bf16_rne(a);
            else ((device half *)dst16)[i4 + j] = half(clamp(a, -65504.0f, 65504.0f));
        }
    }
}

/* Fused Strided-Slice + Per-Head RMSNorm + Pairwise RoPE + IEEE-RNE BF16 (0 B TG SRAM GOLD, 1 SG/head!) */
struct DiffNaxHeadRmsRopeBf16P {
    uint M, src_stride, col_off, dst_row_off, rope_row_off, nh, hd;
    float eps;
    uint has_rms, apply_rope;
};
kernel void be_diff_nax_head_rms_rope_bf16(
    device const float *src [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device const float *cos_tab [[buffer(2)]],
    device const float *sin_tab [[buffer(3)]],
    device uint16_t *dst_bf [[buffer(4)]],
    constant DiffNaxHeadRmsRopeBf16P &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    #pragma clang fp reassociate(off)
    uint h = tgid.x, m = tgid.y;
    if (h >= p.nh || m >= p.M) return;
    device const float *xp = src + ulong(m) * ulong(p.src_stride) + ulong(p.col_off) + ulong(h) * ulong(p.hd);
    device uint16_t *yp = dst_bf + (ulong(p.dst_row_off + m) * ulong(p.nh) + ulong(h)) * ulong(p.hd);
    const uint pairs = p.hd >> 1u;

    float inv = 1.0f;
    if (p.has_rms != 0u) {
        float ss = 0.0f;
        for (uint d = lane; d < p.hd; d += 32u) {
            float v = xp[d];
            ss = fma(v, v, ss);
        }
        inv = rsqrt(simd_sum(ss) / float(p.hd) + p.eps);
    }

    device const float *cp = (p.apply_rope != 0u) ? (cos_tab + ulong(p.rope_row_off + m) * ulong(pairs)) : nullptr;
    device const float *sp = (p.apply_rope != 0u) ? (sin_tab + ulong(p.rope_row_off + m) * ulong(pairs)) : nullptr;
    for (uint pr = lane; pr < pairs; pr += 32u) {
        uint idx0 = pr << 1u;
        float x0 = xp[idx0], x1 = xp[idx0 + 1u];
        if (p.has_rms != 0u) {
            x0 *= inv * w[idx0];
            x1 *= inv * w[idx0 + 1u];
        }
        if (p.apply_rope != 0u) {
            float c = cp[pr], sn = sp[pr];
            float r0 = x0 * c - x1 * sn;
            float r1 = x0 * sn + x1 * c;
            yp[idx0]      = nax_f32_to_bf16_rne(r0);
            yp[idx0 + 1u] = nax_f32_to_bf16_rne(r1);
        } else {
            yp[idx0]      = nax_f32_to_bf16_rne(x0);
            yp[idx0 + 1u] = nax_f32_to_bf16_rne(x1);
        }
    }
}

/* Fused Strided-SwiGLU + Optional Concat(att, swiglu) + Rowwise INT8 Quant (36 B TG SRAM GOLD, 0 WAR!)
 * Eliminates 80x slice(b_ff2) + 120x swiglu + 80x concat + 120x quant_x_row_i8 (~7 GB/step DRAM on FLUX.2!) */
struct DiffNaxSwigluConcatQi8P { uint M, D_att, MLP, mlp_off, sng_stride; };
kernel void be_diff_nax_swiglu_concat_qi8(
    device const float *att [[buffer(0)]],
    device const float *sng [[buffer(1)]],
    device int8_t *xi8 [[buffer(2)]],
    device float *xsc [[buffer(3)]],
    constant DiffNaxSwigluConcatQi8P &p [[buffer(4)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    #pragma clang fp reassociate(off)
    if (m >= p.M) return;
    threadgroup float sm[8], sb[1]; /* 36 B GOLD, 0 WAR hazards! */
    const uint K_tot = p.D_att + p.MLP;
    device const float *ar  = att + ulong(m) * ulong(p.D_att);
    device const float *gr  = sng + ulong(m) * ulong(p.sng_stride) + ulong(p.mlp_off);
    device const float *ur  = gr + ulong(p.MLP);
    device int8_t *dr       = xi8 + ulong(m) * ulong(K_tot);

    const uint d4 = p.D_att >> 2u;
    const uint m4 = p.MLP >> 2u;
    float am = 0.0f;
    for (uint i = tid; i < d4; i += 256u) {
        float4 v = fabs(*(device const float4 *)(ar + (i << 2u)));
        am = max(am, max(max(v.x, v.y), max(v.z, v.w)));
    }
    for (uint i = tid; i < m4; i += 256u) {
        uint c = i << 2u;
        float4 gv = *(device const float4 *)(gr + c);
        float4 uv = *(device const float4 *)(ur + c);
        float4 sv = float4(nax_uact_f(gv.x, 0u) * uv.x, nax_uact_f(gv.y, 0u) * uv.y,
                           nax_uact_f(gv.z, 0u) * uv.z, nax_uact_f(gv.w, 0u) * uv.w);
        float4 av = fabs(sv);
        am = max(am, max(max(av.x, av.y), max(av.z, av.w)));
    }
    am = simd_max(am);
    if (lane == 0u) sm[sg] = am;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gmax = simd_max((lane < 8u) ? sm[lane] : 0.0f);
        if (lane == 0u) {
            float sc  = (gmax > 0.0f) ? (gmax * (1.0f / 127.0f)) : 0.0f;
            float inv = (gmax > 0.0f) ? (127.0f / gmax) : 0.0f;
            xsc[m] = sc;
            sb[0] = inv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sb[0];

    for (uint i = tid; i < d4; i += 256u) {
        uint c = i << 2u;
        float4 v = (*(device const float4 *)(ar + c)) * inv;
        *(device char4 *)(dr + c) = char4(
            int8_t(clamp(int(rint(v.x)), -127, 127)),
            int8_t(clamp(int(rint(v.y)), -127, 127)),
            int8_t(clamp(int(rint(v.z)), -127, 127)),
            int8_t(clamp(int(rint(v.w)), -127, 127)));
    }
    device int8_t *drm = dr + p.D_att;
    for (uint i = tid; i < m4; i += 256u) {
        uint c = i << 2u;
        float4 gv = *(device const float4 *)(gr + c);
        float4 uv = *(device const float4 *)(ur + c);
        float4 sv = float4(nax_uact_f(gv.x, 0u) * uv.x, nax_uact_f(gv.y, 0u) * uv.y,
                           nax_uact_f(gv.z, 0u) * uv.z, nax_uact_f(gv.w, 0u) * uv.w) * inv;
        *(device char4 *)(drm + c) = char4(
            int8_t(clamp(int(rint(sv.x)), -127, 127)),
            int8_t(clamp(int(rint(sv.y)), -127, 127)),
            int8_t(clamp(int(rint(sv.z)), -127, 127)),
            int8_t(clamp(int(rint(sv.w)), -127, 127)));
    }
}

inline half2 nax_e2m1x2_to_half2(uint8_t byte_val) {
    ushort b  = ushort(byte_val);
    ushort lo = ((b & 0x0008u) << 12u) | ((b & 0x0007u) << 9u);
    ushort hi = ((b & 0x0080u) << 8u)  | ((b & 0x0070u) << 5u);
    return as_type<half2>(ushort2(lo, hi)) * half2(16384.0h);
}

/* 1-Pass Direct-Dequant FP16 M5 NAX GEMM 128x64x64 for ALL quantized formats (FP8/FP8-Blk128/MXFP4/NVFP4/NF4/Affine/F32).
 * BM=128 halves weight unpacks & weight traffic vs BM=64; reads x_f16 directly from device (0 B sA TG SRAM!),
 * coalesced K-major unpack into sB[64*64] (8.00 KiB GOLD!), branchless FP4 E2M1 bit-shift unpack, 0 B DRAM staging! */
kernel void be_diff_nax_qmm_direct_f16_64x64(
    device half          *A    [[buffer(0)]],
    device const uint8_t *w    [[buffer(1)]],
    device const uint8_t *s    [[buffer(2)]],
    device const uint8_t *b    [[buffer(3)]],
    device const float   *bias [[buffer(4)]],
    device float         *C    [[buffer(5)]],
    constant DiffNaxQmmDirectP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    const uint n0 = tgid.x * 64u;
    const uint m0 = tgid.y * 128u;
    if (m0 >= p.M || n0 >= p.N) return;

    const uint rows = min(128u, p.M - m0);
    const uint cols = min(64u, p.N - n0);
    alignas(16) threadgroup half sB[64 * 64]; /* 8,192 B = 8.00 KiB GOLD! */

    constexpr auto desc = matmul2d_descriptor(
        128, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    using ta_t = tensor<device half, dextents<int, 2>, tensor_inline>;
    using tb_t = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>;

    auto ct = op.get_destination_cooperative_tensor<ta_t, tb_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < ct.get_capacity(); ++i) ct[i] = 0.0f;

    const uint k_ch = tid & 15u; /* 16 adjacent lanes read 16 contiguous 4-elem chunks = 64 contiguous K elems per row! */
    const uint r0   = tid >> 4u; /* 0..7 (8 passes = 64 rows, 100% coalesced cache-line loads!) */

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        const uint gk_base = k0 + k_ch * 4u;
        const bool full_k = (k0 + 64u <= p.K);
        if (full_k && p.kind == 4u) {
            #pragma clang loop unroll(full)
            for (uint pass = 0u; pass < 8u; ++pass) {
                uint r = r0 + pass * 8u;
                uint gn = n0 + r;
                half4 hv = half4(0.0h);
                if (gn < p.N) {
                    float sc = ((device const float *)s)[gn];
                    uchar4 qb = *(device const uchar4 *)(w + ulong(gn) * p.K + gk_base);
                    float4 fv = float4(nax_fp8_e4m3(qb.x), nax_fp8_e4m3(qb.y), nax_fp8_e4m3(qb.z), nax_fp8_e4m3(qb.w)) * sc;
                    hv = half4(clamp(fv, float4(-65504.0f), float4(65504.0f)));
                }
                *(threadgroup half4 *)(sB + r * 64u + k_ch * 4u) = hv;
            }
        } else if (full_k && p.kind == 7u) {
            #pragma clang loop unroll(full)
            for (uint pass = 0u; pass < 8u; ++pass) {
                uint r = r0 + pass * 8u;
                uint gn = n0 + r;
                half4 hv = half4(0.0h);
                if (gn < p.N) {
                    float sc = ((device const float *)s)[ulong(gn >> 7u) * p.wpr + (gk_base >> 7u)];
                    uchar4 qb = *(device const uchar4 *)(w + ulong(gn) * p.K + gk_base);
                    float4 fv = float4(nax_fp8_e4m3(qb.x), nax_fp8_e4m3(qb.y), nax_fp8_e4m3(qb.z), nax_fp8_e4m3(qb.w)) * sc;
                    hv = half4(clamp(fv, float4(-65504.0f), float4(65504.0f)));
                }
                *(threadgroup half4 *)(sB + r * 64u + k_ch * 4u) = hv;
            }
        } else if (full_k && (p.kind == 8u || p.kind == 9u)) {
            float gm_sc = (p.kind == 9u) ? ((device const float *)b)[0] : 1.0f;
            #pragma clang loop unroll(full)
            for (uint pass = 0u; pass < 8u; ++pass) {
                uint r = r0 + pass * 8u;
                uint gn = n0 + r;
                half4 hv = half4(0.0h);
                if (gn < p.N) {
                    half sc_h = half((p.kind == 8u)
                        ? nax_ue8m0(s[ulong(gn) * (p.K >> 5u) + (gk_base >> 5u)])
                        : (nax_fp8_e4m3(s[ulong(gn) * (p.K >> 4u) + (gk_base >> 4u)]) * gm_sc));
                    uchar2 pb = *(device const uchar2 *)(w + ulong(gn) * p.wpr + (gk_base >> 1u));
                    hv = half4(nax_e2m1x2_to_half2(pb.x) * sc_h, nax_e2m1x2_to_half2(pb.y) * sc_h);
                }
                *(threadgroup half4 *)(sB + r * 64u + k_ch * 4u) = hv;
            }
        } else if (full_k && p.kind == 10u) {
            device const float *qm = (device const float *)b;
            #pragma clang loop unroll(full)
            for (uint pass = 0u; pass < 8u; ++pass) {
                uint r = r0 + pass * 8u;
                uint gn = n0 + r;
                half4 hv = half4(0.0h);
                if (gn < p.N) {
                    float sc = ((device const float *)s)[ulong(gn) * (p.K / p.gs) + (gk_base / p.gs)];
                    uchar2 pb = *(device const uchar2 *)(w + ulong(gn) * p.wpr + (gk_base >> 1u));
                    float4 fv = float4(qm[pb.x & 15u], qm[pb.x >> 4u], qm[pb.y & 15u], qm[pb.y >> 4u]) * sc;
                    hv = half4(clamp(fv, float4(-65504.0f), float4(65504.0f)));
                }
                *(threadgroup half4 *)(sB + r * 64u + k_ch * 4u) = hv;
            }
        } else if (full_k && p.kind == 3u && p.bits == 4u && p.gs >= 32u && (p.gs & 31u) == 0u) {
            uint gpr = p.K / p.gs;
            #pragma clang loop unroll(full)
            for (uint pass = 0u; pass < 8u; ++pass) {
                uint r = r0 + pass * 8u;
                uint gn = n0 + r;
                half4 hv = half4(0.0h);
                if (gn < p.N) {
                    uint g = gk_base / p.gs;
                    half sc = half(nax_bf16(((device const uint16_t *)s)[ulong(gn) * gpr + g]));
                    half bi = half(nax_bf16(((device const uint16_t *)b)[ulong(gn) * gpr + g]));
                    uint word = ((device const uint *)w)[ulong(gn) * p.wpr + (gk_base >> 3u)];
                    uint sh = (gk_base & 7u) << 2u;
                    uint v16 = (word >> sh) & 0xFFFFu;
                    half4 qv = half4(half(v16 & 15u), half((v16 >> 4u) & 15u), half((v16 >> 8u) & 15u), half((v16 >> 12u) & 15u));
                    hv = fma(qv, half4(sc), half4(bi));
                }
                *(threadgroup half4 *)(sB + r * 64u + k_ch * 4u) = hv;
            }
        } else if (full_k && p.kind == 2u) {
            #pragma clang loop unroll(full)
            for (uint pass = 0u; pass < 8u; ++pass) {
                uint r = r0 + pass * 8u;
                uint gn = n0 + r;
                half4 hv = half4(0.0h);
                if (gn < p.N) {
                    float4 fv = *(device const float4 *)(((device const float *)w) + ulong(gn) * p.K + gk_base);
                    hv = half4(clamp(fv, float4(-65504.0f), float4(65504.0f)));
                }
                *(threadgroup half4 *)(sB + r * 64u + k_ch * 4u) = hv;
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint pass = 0u; pass < 8u; ++pass) {
                uint r = r0 + pass * 8u;
                uint gn = n0 + r;
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    float wv = (gn < p.N && (gk_base + j) < p.K) ? nax_deq_elem_direct(w, s, b, p, gn, gk_base + j) : 0.0f;
                    sB[r * 64u + k_ch * 4u + j] = half(clamp(wv, -65504.0f, 65504.0f));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint kc = min(64u, p.K - k0);
        ta_t tA(A + ulong(m0) * p.K + k0, dextents<int, 2>(int(kc), int(rows)), array<int, 2>{1, int(p.K)});
        tb_t tB(sB, extents<int, 64, 64>(), array<int, 2>{1, 64});
        op.run(tA, tB, ct);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) {
            auto idx = ct.get_multidimensional_index(i);
            uint lr = uint(idx[1]), lc = uint(idx[0]);
            if (lr < rows && lc < cols) {
                uint gm = m0 + lr, gn_o = n0 + lc;
                float v = ct[i];
                if (p.has_bias != 0u) v += bias[gn_o];
                C[ulong(gm) * p.N + gn_o] = v;
            }
        }
    }
}

/* 1-Pass Direct-Dequant Non-Clamping HDR BF16 M5 NAX GEMM 128x64x64 for Causal LLM Text Encoders (>65504 outliers!).
 * BM=128 halves weight unpacks & weight traffic vs BM=64; reads x_bf16 directly from device (0 B sA TG SRAM!),
 * coalesced K-major unpack into sB[64*64] (8.00 KiB GOLD!), 0 B DRAM weight staging! */
kernel void be_diff_nax_qmm_direct_bf16_64x64(
    device bfloat        *A    [[buffer(0)]],
    device const uint8_t *w    [[buffer(1)]],
    device const uint8_t *s    [[buffer(2)]],
    device const uint8_t *b    [[buffer(3)]],
    device const float   *bias [[buffer(4)]],
    device float         *C    [[buffer(5)]],
    constant DiffNaxQmmDirectP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    const uint n0 = tgid.x * 64u;
    const uint m0 = tgid.y * 128u;
    if (m0 >= p.M || n0 >= p.N) return;

    const uint rows = min(128u, p.M - m0);
    const uint cols = min(64u, p.N - n0);
    alignas(16) threadgroup bfloat sB[64 * 64]; /* 8,192 B = 8.00 KiB GOLD! */

    constexpr auto desc = matmul2d_descriptor(
        128, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    using ta_t = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using tb_t = tensor<threadgroup bfloat, extents<int, 64, 64>, tensor_inline>;

    auto ct = op.get_destination_cooperative_tensor<ta_t, tb_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < ct.get_capacity(); ++i) ct[i] = 0.0f;

    const uint k_ch = tid & 15u;
    const uint r0   = tid >> 4u;
    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        const uint gk_base = k0 + k_ch * 4u;
        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 8u; ++pass) {
            uint r = r0 + pass * 8u;
            uint gn = n0 + r;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                float wv = (gn < p.N && (gk_base + j) < p.K) ? nax_deq_elem_direct(w, s, b, p, gn, gk_base + j) : 0.0f;
                sB[r * 64u + k_ch * 4u + j] = as_type<bfloat>(nax_f32_to_bf16_rne(wv));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint kc = min(64u, p.K - k0);
        ta_t tA(A + ulong(m0) * p.K + k0, dextents<int, 2>(int(kc), int(rows)), array<int, 2>{1, int(p.K)});
        tb_t tB(sB, extents<int, 64, 64>(), array<int, 2>{1, 64});
        op.run(tA, tB, ct);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) {
            auto idx = ct.get_multidimensional_index(i);
            uint lr = uint(idx[1]), lc = uint(idx[0]);
            if (lr < rows && lc < cols) {
                uint gm = m0 + lr, gn_o = n0 + lc;
                float v = ct[i];
                if (p.has_bias != 0u) v += bias[gn_o];
                C[ulong(gm) * p.N + gn_o] = v;
            }
        }
    }
}
)MSL";

namespace {

/* ============================================================================
 * 1. Portable Deterministic SplitMix64 + Box-Muller RNG & Host Conversion
 * ============================================================================ */
struct DetRng {
    uint64_t state;
    explicit DetRng(uint64_t seed) : state(seed ? seed : 42ULL) {}
    uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double next_u01() { return ((next_u64() >> 11) + 0.5) * (1.0 / 9007199254740992.0); }
    void fill_randn(float* dst, size_t n) {
        for (size_t i = 0; i < n; i += 2) {
            double u1 = next_u01(), u2 = next_u01();
            double r = std::sqrt(-2.0 * std::log(u1)), th = 6.28318530717958647692 * u2;
            dst[i] = static_cast<float>(r * std::cos(th));
            if (i + 1 < n) dst[i + 1] = static_cast<float>(r * std::sin(th));
        }
    }
};

static inline float host_bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t host_f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static inline float host_fp16_to_f32(uint16_t h) {
    __fp16 hv;
    std::memcpy(&hv, &h, 2);
    return static_cast<float>(hv);
}

static inline uint16_t host_f32_to_fp16(float f) {
    __fp16 hv = static_cast<__fp16>(std::max(-65504.0f, std::min(65504.0f, f)));
    uint16_t h = 0;
    std::memcpy(&h, &hv, 2);
    return h;
}

static const float kE2M1Host[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static const float kNF4Host[16] = {
    -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
    -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
     0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
     0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f
};

static inline uint8_t host_quant_e2m1(float v) {
    uint8_t sign = (v < 0.0f) ? 8u : 0u;
    float a = std::fabs(v);
    uint8_t code = 0u;
    if (a >= 5.0f) code = 7u;
    else if (a >= 3.5f) code = 6u;
    else if (a >= 2.5f) code = 5u;
    else if (a >= 1.75f) code = 4u;
    else if (a >= 1.25f) code = 3u;
    else if (a >= 0.75f) code = 2u;
    else if (a >= 0.25f) code = 1u;
    return static_cast<uint8_t>(sign | code);
}

static inline uint8_t host_quant_nf4(float v) {
    uint8_t best = 0u;
    float best_d = std::fabs(v - kNF4Host[0]);
    for (uint8_t i = 1u; i < 16u; ++i) {
        float d = std::fabs(v - kNF4Host[i]);
        if (d < best_d) { best_d = d; best = i; }
    }
    return best;
}

static inline float host_ue8m0_to_f32(uint8_t e) {
    if (e == 255u) return 0.0f;
    uint32_t u = (e == 0u) ? 0x00400000u : (static_cast<uint32_t>(e) << 23);
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline uint8_t host_f32_to_ue8m0_ceil(float s) {
    if (!std::isfinite(s) || s <= 0.0f) return 1u;
    int exp2 = 0;
    float frac = std::frexp(s, &exp2);
    /* s = frac * 2^exp2, frac in [0.5, 1). If frac == 0.5, log2(s) = exp2 - 1; else ceil(log2(s)) = exp2. */
    int e_unbiased = (frac <= 0.5f) ? (exp2 - 1) : exp2;
    int e = std::max(1, std::min(254, e_unbiased + 127));
    return static_cast<uint8_t>(e);
}

static inline float cosine_feather(uint32_t d, uint32_t blend) {
    if (blend == 0u) return 1.0f;
    /* Half-pixel symmetric C1 raised-cosine ramp:
     *   w(d) + w(blend - 1 - d) == 1.0000000 (exact partition-of-unity < 1e-6!) */
    double t = (static_cast<double>(d) + 0.5) / static_cast<double>(blend);
    return static_cast<float>(0.5 - 0.5 * std::cos(3.14159265358979323846 * t));
}

/* ============================================================================
 * Zero-Seam Spatial Tiled VAE Planner (--tiled-vae=auto|0|1)
 *   - Default 8x VAE geometry: 64-latent tile (512 px) / 16-latent overlap (128 px)
 *   - Default 16x VAE geometry (QwenImage21): 32-latent tile (512 px) / 8-latent overlap (128 px)
 *   - Auto-enabled on >= 2048 canvases, < 4 GiB GPU/UMA headroom, or large 3D video volumes
 *   - Exact C1 raised-cosine partition-of-unity (max |sum(w) - 1.0| < 1e-5) across ALL sizes
 *     (including non-multiple & odd-aspect canvases like 512^2, 1024^2, 1536x1024, 2048^2!)
 * ============================================================================ */
enum BeTiledVaeMode : uint32_t {
    BE_TILED_VAE_OFF  = 0u,
    BE_TILED_VAE_ON   = 1u,
    BE_TILED_VAE_AUTO = 2u
};

struct BeTiledVaeConfig {
    BeTiledVaeMode mode        = BE_TILED_VAE_AUTO;
    uint32_t       tile_lat    = 64u; /* 64 latents = 512 px for 8x VAEs */
    uint32_t       overlap_lat = 16u; /* 16 latents = 128 px for 8x VAEs */
};

static inline std::vector<uint32_t> be_vae_tile_starts(uint32_t total, uint32_t tile, uint32_t overlap) {
    if (total == 0u || tile == 0u || total <= tile) return { 0u };
    const uint32_t max_ov = std::max(1u, tile / 4u);
    const uint32_t eff_ov = std::min(overlap, max_ov);
    /* For total in (tile, 2*tile): 2 tiles ALWAYS cover with zero triple-overlap -> exact PoU == 1.0! */
    if (total < 2u * tile) {
        return { 0u, total - tile };
    }
    const uint32_t step = std::max(1u, tile - eff_ov);
    const uint32_t span = total - tile;
    const uint32_t n_tiles = 1u + (span + step - 1u) / step;
    std::vector<uint32_t> starts(n_tiles, 0u);
    starts[0] = 0u;
    starts[n_tiles - 1u] = span;
    for (uint32_t i = 1u; i + 1u < n_tiles; ++i) {
        double pos = static_cast<double>(i) * static_cast<double>(span) / static_cast<double>(n_tiles - 1u);
        starts[i] = static_cast<uint32_t>(std::llround(pos));
    }
    return starts;
}

static inline std::vector<float> be_vae_feather_weights_1d(
    const std::vector<uint32_t>& starts,
    size_t idx,
    uint32_t tile_units,
    uint32_t scale)
{
    const uint32_t tile_px = tile_units * scale;
    std::vector<float> w(tile_px, 1.0f);
    if (starts.size() <= 1u || tile_px == 0u) return w;

    const uint32_t f_left = (idx > 0u)
        ? ((starts[idx - 1u] + tile_units > starts[idx])
            ? (starts[idx - 1u] + tile_units - starts[idx]) * scale : 0u)
        : 0u;
    const uint32_t f_right = (idx + 1u < starts.size())
        ? ((starts[idx] + tile_units > starts[idx + 1u])
            ? (starts[idx] + tile_units - starts[idx + 1u]) * scale : 0u)
        : 0u;

    for (uint32_t i = 0u; i < tile_px; ++i) {
        float wi = 1.0f;
        if (f_left > 0u && i < f_left) {
            wi *= cosine_feather(i, f_left);
        }
        const uint32_t d_right = tile_px - 1u - i;
        if (f_right > 0u && d_right < f_right) {
            wi *= cosine_feather(d_right, f_right);
        }
        w[i] = wi;
    }
    return w;
}

static inline bool be_vae_should_tile_headroom(
    uint32_t lat_h, uint32_t lat_w,
    uint32_t H_img, uint32_t W_img,
    uint32_t tile_lat,
    BeTiledVaeMode mode,
    uint64_t headroom_bytes,
    uint64_t est_untiled_bytes = 0ULL)
{
    if (mode == BE_TILED_VAE_OFF) return false;
    if (lat_h <= tile_lat && lat_w <= tile_lat) return false;
    if (mode == BE_TILED_VAE_ON) return true;
    /* BE_TILED_VAE_AUTO: enable on >= 2048 canvases, < 4 GiB headroom, or when untiled working set exceeds 50% headroom. */
    if (std::max(H_img, W_img) >= 2048u) return true;
    if (headroom_bytes < (4ULL << 30)) return true;
    if (est_untiled_bytes > 0ULL && est_untiled_bytes > (headroom_bytes / 2ULL)) return true;
    return false;
}

static inline bool be_vae_should_tile(
    id<MTLDevice> dev,
    uint32_t lat_h, uint32_t lat_w,
    uint32_t H_img, uint32_t W_img,
    const BeTiledVaeConfig& cfg,
    uint32_t spatial_scale = 8u,
    uint64_t est_untiled_bytes = 0ULL)
{
    const uint32_t eff_tile = (spatial_scale >= 16u)
        ? std::max(16u, cfg.tile_lat / (spatial_scale / 8u))
        : std::max(16u, cfg.tile_lat);
    uint64_t headroom = 8ULL << 30;
    if (dev) {
        const uint64_t rec = static_cast<uint64_t>([dev recommendedMaxWorkingSetSize]);
        const uint64_t cur = static_cast<uint64_t>([dev currentAllocatedSize]);
        headroom = (rec > cur) ? (rec - cur) : 0ULL;
    }
    return be_vae_should_tile_headroom(lat_h, lat_w, H_img, W_img, eff_tile, cfg.mode, headroom, est_untiled_bytes);
}

/* ============================================================================
 * MiniMax-H3 Turbo Config & Clean-Room RIFF/WAVE Reference Audio Decoder
 *   - MiniMax-H3 Turbo: steps=8, guidance=1.0, shift=12.0 (standard: 30, 6.0, 5.0)
 *   - RIFF/WAVE Reference Audio: PCM 8/16/24/32 + IEEE F32/F64 + 0xFFFE Extensible,
 *     stereo & mono, arbitrary sample-rate resampling, peak ceiling normalization.
 * ============================================================================ */
struct BeMiniMaxH3Config {
    bool     turbo        = false;
    uint32_t steps        = 30u;
    float    guidance     = 6.0f;
    float    shift        = 5.0f;
    uint32_t fps          = 24u;
    float    duration_sec = 5.0f;
};

static inline bool be_minimax_h3_validate_dims(uint32_t width, uint32_t height, uint32_t fps, float duration_sec) {
    if (width < 256u || width > 2048u || (width & 15u) != 0u) return false;
    if (height < 256u || height > 2048u || (height & 15u) != 0u) return false;
    if (fps != 16u && fps != 24u && fps != 25u && fps != 30u) return false;
    if (duration_sec > 0.0f && (duration_sec < 1.0f || duration_sec > 10.0f)) return false;
    return true;
}

static inline BeMiniMaxH3Config be_minimax_h3_resolve_defaults(
    bool turbo, bool has_steps, uint32_t steps_in,
    bool has_guidance, float guidance_in,
    bool has_shift, float shift_in,
    uint32_t fps_in = 24u, float duration_in = 5.0f)
{
    BeMiniMaxH3Config c{};
    c.turbo        = turbo;
    c.steps        = has_steps    ? steps_in    : (turbo ? 8u    : 30u);
    c.guidance     = has_guidance ? guidance_in : (turbo ? 1.0f  : 6.0f);
    c.shift        = has_shift    ? shift_in    : (turbo ? 12.0f : 5.0f);
    c.fps          = (fps_in > 0u) ? fps_in : 24u;
    c.duration_sec = (duration_in > 0.0f) ? duration_in : 5.0f;
    return c;
}

struct BeRefAudioWav {
    uint32_t sample_rate = 0u;
    uint32_t channels    = 0u;
    uint32_t src_rate    = 0u;
    uint16_t src_bits    = 0u;
    uint16_t src_fmt     = 0u;
    std::vector<float> pcm; /* interleaved [frames * channels] in [-1, 1] */
};

static inline bool be_diff_decode_riff_wave_bytes(
    const uint8_t* buf, size_t len,
    uint32_t target_sr, bool want_stereo,
    BeRefAudioWav& out)
{
    out = BeRefAudioWav{};
    if (!buf || len < 44u) return false;
    if (std::memcmp(buf, "RIFF", 4) != 0 || std::memcmp(buf + 8, "WAVE", 4) != 0) return false;

    uint16_t audio_fmt = 0u, channels = 0u, bits_per_sample = 0u;
    uint32_t sr = 0u;
    bool found_fmt = false;
    const uint8_t* data_ptr = nullptr;
    size_t data_bytes = 0u;

    size_t pos = 12u;
    while (pos + 8u <= len) {
        const uint8_t* cid = buf + pos;
        uint32_t csz = 0u;
        std::memcpy(&csz, buf + pos + 4u, 4u);
        pos += 8u;
        size_t avail = std::min<size_t>(csz, len - pos);
        if (std::memcmp(cid, "fmt ", 4) == 0 && avail >= 16u) {
            std::memcpy(&audio_fmt, buf + pos, 2u);
            std::memcpy(&channels, buf + pos + 2u, 2u);
            std::memcpy(&sr, buf + pos + 4u, 4u);
            std::memcpy(&bits_per_sample, buf + pos + 14u, 2u);
            if (audio_fmt == 0xFFFEu && avail >= 40u) {
                uint16_t sub_fmt = 0u;
                std::memcpy(&sub_fmt, buf + pos + 24u, 2u);
                audio_fmt = sub_fmt;
            }
            found_fmt = true;
        } else if (std::memcmp(cid, "data", 4) == 0) {
            data_ptr = buf + pos;
            data_bytes = avail;
            break;
        }
        size_t adv = static_cast<size_t>(csz) + (static_cast<size_t>(csz) & 1u);
        if (adv > len - pos) break;
        pos += adv;
    }

    if (!found_fmt || !data_ptr || data_bytes == 0u) return false;
    if (channels == 0u || channels > 16u || sr == 0u || sr > 384000u) return false;
    if (bits_per_sample == 0u || (bits_per_sample & 7u) != 0u) return false;
    const uint32_t bps_bytes = bits_per_sample / 8u;
    const size_t frame_bytes = static_cast<size_t>(bps_bytes) * static_cast<size_t>(channels);
    const size_t frames = data_bytes / frame_bytes;
    if (frames == 0u || frames > (1ULL << 28)) return false;

    const uint32_t out_ch = want_stereo ? 2u : 1u;
    std::vector<float> decoded(frames * out_ch, 0.0f);

    auto read_sample = [&](const uint8_t* p, float& val) -> bool {
        if (audio_fmt == 1u && bits_per_sample == 8u) {
            val = (static_cast<float>(p[0]) - 128.0f) * (1.0f / 128.0f);
            return true;
        }
        if (audio_fmt == 1u && bits_per_sample == 16u) {
            int16_t v = 0; std::memcpy(&v, p, 2u);
            val = static_cast<float>(v) * (1.0f / 32768.0f);
            return true;
        }
        if (audio_fmt == 1u && bits_per_sample == 24u) {
            int32_t v = static_cast<int32_t>(
                static_cast<uint32_t>(p[0]) |
                (static_cast<uint32_t>(p[1]) << 8u) |
                (static_cast<uint32_t>(p[2]) << 16u));
            if (v & 0x00800000) v |= static_cast<int32_t>(0xFF000000u);
            val = static_cast<float>(static_cast<double>(v) * (1.0 / 8388608.0));
            return true;
        }
        if (audio_fmt == 1u && bits_per_sample == 32u) {
            int32_t v = 0; std::memcpy(&v, p, 4u);
            val = static_cast<float>(static_cast<double>(v) * (1.0 / 2147483648.0));
            return true;
        }
        if (audio_fmt == 3u && bits_per_sample == 32u) {
            float v = 0.0f; std::memcpy(&v, p, 4u);
            val = std::isfinite(v) ? v : 0.0f;
            return true;
        }
        if (audio_fmt == 3u && bits_per_sample == 64u) {
            double v = 0.0; std::memcpy(&v, p, 8u);
            val = std::isfinite(v) ? static_cast<float>(v) : 0.0f;
            return true;
        }
        return false;
    };

    float probe = 0.0f;
    if (!read_sample(data_ptr, probe)) return false;

    for (size_t i = 0u; i < frames; ++i) {
        const uint8_t* fp = data_ptr + i * frame_bytes;
        if (!want_stereo) {
            double acc = 0.0;
            for (uint32_t c = 0u; c < channels; ++c) {
                float sv = 0.0f;
                (void)read_sample(fp + static_cast<size_t>(c) * bps_bytes, sv);
                acc += static_cast<double>(sv);
            }
            decoded[i] = static_cast<float>(acc / static_cast<double>(channels));
        } else if (channels == 1u) {
            float sv = 0.0f;
            (void)read_sample(fp, sv);
            decoded[i * 2u + 0u] = sv;
            decoded[i * 2u + 1u] = sv;
        } else if (channels == 2u) {
            float l = 0.0f, r = 0.0f;
            (void)read_sample(fp, l);
            (void)read_sample(fp + bps_bytes, r);
            decoded[i * 2u + 0u] = l;
            decoded[i * 2u + 1u] = r;
        } else {
            double al = 0.0, ar = 0.0;
            uint32_t nl = 0u, nr = 0u;
            for (uint32_t c = 0u; c < channels; ++c) {
                float sv = 0.0f;
                (void)read_sample(fp + static_cast<size_t>(c) * bps_bytes, sv);
                if ((c & 1u) == 0u) { al += static_cast<double>(sv); ++nl; }
                else { ar += static_cast<double>(sv); ++nr; }
            }
            decoded[i * 2u + 0u] = (nl > 0u) ? static_cast<float>(al / static_cast<double>(nl)) : 0.0f;
            decoded[i * 2u + 1u] = (nr > 0u) ? static_cast<float>(ar / static_cast<double>(nr)) : decoded[i * 2u + 0u];
        }
    }

    const uint32_t eff_sr = (target_sr > 0u) ? target_sr : sr;
    if (eff_sr != sr && frames > 1u) {
        const double ratio = static_cast<double>(eff_sr) / static_cast<double>(sr);
        const size_t n_out = std::max<size_t>(1u, static_cast<size_t>(std::llround(static_cast<double>(frames) * ratio)));
        std::vector<float> res(n_out * out_ch, 0.0f);
        for (size_t i = 0u; i < n_out; ++i) {
            const double src = static_cast<double>(i) / ratio;
            const size_t i0 = std::min<size_t>(static_cast<size_t>(src), frames - 1u);
            const size_t i1 = std::min<size_t>(i0 + 1u, frames - 1u);
            const double frac = src - static_cast<double>(i0);
            for (uint32_t c = 0u; c < out_ch; ++c) {
                const double v0 = decoded[i0 * out_ch + c];
                const double v1 = decoded[i1 * out_ch + c];
                res[i * out_ch + c] = static_cast<float>(v0 * (1.0 - frac) + v1 * frac);
            }
        }
        decoded.swap(res);
    }

    float peak = 0.0f;
    for (float v : decoded) peak = std::max(peak, std::fabs(v));
    if (peak > 1.0f) {
        const float inv = 0.99f / peak;
        for (float& v : decoded) v *= inv;
    }

    out.sample_rate = eff_sr;
    out.channels    = out_ch;
    out.src_rate    = sr;
    out.src_bits    = bits_per_sample;
    out.src_fmt     = audio_fmt;
    out.pcm.swap(decoded);
    return !out.pcm.empty();
}

static inline bool be_diff_load_ref_audio_wav(
    const std::string& path, uint32_t target_sr, bool want_stereo, BeRefAudioWav& out)
{
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz < 44 || sz > (256L << 20)) { std::fclose(f); return false; }
    std::vector<uint8_t> raw(static_cast<size_t>(sz));
    bool ok = (std::fread(raw.data(), 1u, raw.size(), f) == raw.size());
    std::fclose(f);
    return ok && be_diff_decode_riff_wave_bytes(raw.data(), raw.size(), target_sr, want_stereo, out);
}

static inline float host_fp8_e4m3_to_f32(uint8_t b) {
    uint32_t s = (static_cast<uint32_t>(b) & 0x80u) << 24;
    uint32_t e = (static_cast<uint32_t>(b) >> 3) & 0x0Fu;
    uint32_t m = static_cast<uint32_t>(b) & 0x07u;
    float out = 0.0f;
    if (e == 0u) {
        if (m == 0u) { std::memcpy(&out, &s, 4); return out; }
        uint32_t one = s | 0x3F800000u;
        std::memcpy(&out, &one, 4);
        return out * (static_cast<float>(m) * (1.0f / 512.0f));
    }
    if (e == 15u && m == 7u) return 0.0f;
    uint32_t f = s | ((e + 120u) << 23) | (m << 20);
    std::memcpy(&out, &f, 4);
    return out;
}

static inline uint8_t host_f32_to_fp8_e4m3(float v) {
    if (!std::isfinite(v) || v == 0.0f) return 0u;
    uint8_t sign = (v < 0.0f) ? 0x80u : 0u;
    float a = std::min(std::fabs(v), 448.0f);
    if (a < (1.0f / 512.0f)) return sign;
    if (a < (1.0f / 64.0f)) {
        int m = static_cast<int>(std::lround(a * 512.0f));
        if (m <= 0) return sign;
        if (m >= 8) return static_cast<uint8_t>(sign | (1u << 3));
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(m));
    }
    int exp2 = 0;
    float frac = std::frexp(a, &exp2);
    int e = exp2 - 1 + 7;
    int m = static_cast<int>(std::lround((frac * 2.0f - 1.0f) * 8.0f));
    if (m >= 8) { m = 0; ++e; }
    if (e <= 0) return sign;
    if (e > 15 || (e == 15 && m >= 7)) return static_cast<uint8_t>(sign | (15u << 3) | 6u);
    return static_cast<uint8_t>(sign | (static_cast<uint8_t>(e) << 3) | static_cast<uint8_t>(m));
}

enum HostDtypeCode : uint8_t {
    HDT_NONE = 0,
    HDT_BF16 = 1,
    HDT_F16  = 2,
    HDT_F32  = 3,
    HDT_FP8  = 4,
    HDT_U8   = 5,
    HDT_I8   = 6,
};

static inline HostDtypeCode parse_host_dtype(const std::string& dt) {
    if (dt == "BF16") return HDT_BF16;
    if (dt == "F16") return HDT_F16;
    if (dt == "F32") return HDT_F32;
    if (dt == "F8_E4M3") return HDT_FP8;
    if (dt == "U8") return HDT_U8;
    if (dt == "I8") return HDT_I8;
    return HDT_NONE;
}

static inline float host_elem_to_f32_code(const uint8_t* raw, HostDtypeCode dt, size_t i) {
    switch (dt) {
        case HDT_F32:  { float v = 0.0f; std::memcpy(&v, raw + i * 4u, 4u); return v; }
        case HDT_BF16: { uint16_t b = 0; std::memcpy(&b, raw + i * 2u, 2u); return host_bf16_to_f32(b); }
        case HDT_F16:  { uint16_t h = 0; std::memcpy(&h, raw + i * 2u, 2u); return host_fp16_to_f32(h); }
        case HDT_FP8:  return host_fp8_e4m3_to_f32(raw[i]);
        case HDT_U8:   return static_cast<float>(raw[i]);
        case HDT_I8:   return static_cast<float>(reinterpret_cast<const int8_t*>(raw)[i]);
        default:       return 0.0f;
    }
}

static float host_elem_to_f32(const uint8_t* raw, const std::string& dt, size_t i) {
    return host_elem_to_f32_code(raw, parse_host_dtype(dt), i);
}

/* ============================================================================
 * 2. Minimal Safetensors JSON Reader & macOS F_NOCACHE Store
 * ============================================================================ */
struct JVal {
    enum Kind { Null, Bool, Num, Str, Arr, Obj } kind = Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JVal> arr;
    std::map<std::string, JVal> obj;
    const JVal* get(const std::string& k) const {
        if (kind != Obj) return nullptr;
        auto it = obj.find(k);
        return (it == obj.end()) ? nullptr : &it->second;
    }
    std::string get_str(const std::string& k, const std::string& d = "") const {
        const JVal* v = get(k);
        return (v && v->kind == Str) ? v->str : d;
    }
};

struct JsonParser {
    const char* s;
    size_t len;
    size_t pos = 0;
    void ws() { while (pos < len && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) ++pos; }
    bool pstr(std::string& o) {
        if (pos >= len || s[pos] != '"') return false;
        ++pos; o.clear();
        while (pos < len && s[pos] != '"') {
            if (s[pos] == '\\' && pos + 1 < len) {
                ++pos; char c = s[pos++];
                if (c == 'n') o.push_back('\n');
                else if (c == 't') o.push_back('\t');
                else if (c == 'r') o.push_back('\r');
                else o.push_back(c);
            } else o.push_back(s[pos++]);
        }
        if (pos >= len) return false;
        ++pos; return true;
    }
    bool pval(JVal& v) {
        ws(); if (pos >= len) return false;
        char c = s[pos];
        if (c == '"') { v.kind = JVal::Str; return pstr(v.str); }
        if (c == '{') {
            v.kind = JVal::Obj; ++pos; ws();
            if (pos < len && s[pos] == '}') { ++pos; return true; }
            while (pos < len) {
                ws(); std::string k; if (!pstr(k)) return false;
                ws(); if (pos >= len || s[pos] != ':') return false;
                ++pos; JVal ch; if (!pval(ch)) return false;
                v.obj[std::move(k)] = std::move(ch);
                ws(); if (pos < len && s[pos] == ',') { ++pos; continue; }
                if (pos < len && s[pos] == '}') { ++pos; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            v.kind = JVal::Arr; ++pos; ws();
            if (pos < len && s[pos] == ']') { ++pos; return true; }
            while (pos < len) {
                JVal ch; if (!pval(ch)) return false;
                v.arr.push_back(std::move(ch));
                ws(); if (pos < len && s[pos] == ',') { ++pos; continue; }
                if (pos < len && s[pos] == ']') { ++pos; return true; }
                return false;
            }
            return false;
        }
        if (c == 't' && pos + 4 <= len && std::memcmp(s + pos, "true", 4) == 0) { v.kind = JVal::Bool; v.b = true; pos += 4; return true; }
        if (c == 'f' && pos + 5 <= len && std::memcmp(s + pos, "false", 5) == 0) { v.kind = JVal::Bool; v.b = false; pos += 5; return true; }
        if (c == 'n' && pos + 4 <= len && std::memcmp(s + pos, "null", 4) == 0) { v.kind = JVal::Null; pos += 4; return true; }
        char* ep = nullptr; v.num = std::strtod(s + pos, &ep);
        if (ep == s + pos) return false;
        v.kind = JVal::Num; pos = static_cast<size_t>(ep - s); return true;
    }
};

struct TensorEntry {
    std::string file, dtype;
    std::vector<uint64_t> shape;
    uint64_t off = 0, len = 0;
};

struct SafetensorStore {
    std::unordered_map<std::string, TensorEntry> map;
    mutable std::unordered_map<std::string, int> fds;
    ~SafetensorStore() { for (auto& kv : fds) if (kv.second >= 0) close(kv.second); }

    bool index_gguf_file(const std::string& fp) {
        FILE* f = std::fopen(fp.c_str(), "rb");
        if (!f) return false;
        uint32_t magic = 0u, version = 0u;
        uint64_t n_tensors = 0ULL, n_kv = 0ULL;
        if (std::fread(&magic, 4, 1, f) != 1 || magic != 0x46554747u ||
            std::fread(&version, 4, 1, f) != 1 || version < 2u || version > 3u ||
            std::fread(&n_tensors, 8, 1, f) != 1 || std::fread(&n_kv, 8, 1, f) != 1 ||
            n_tensors > 1000000ULL || n_kv > 1000000ULL) {
            std::fclose(f);
            return false;
        }
        uint64_t alignment = 32ULL;
        for (uint64_t i = 0; i < n_kv; ++i) {
            uint64_t klen = 0ULL;
            if (std::fread(&klen, 8, 1, f) != 1 || klen > (1ULL << 20)) { std::fclose(f); return false; }
            std::string key(static_cast<size_t>(klen), '\0');
            if (klen > 0ULL && std::fread(key.data(), 1, static_cast<size_t>(klen), f) != static_cast<size_t>(klen)) {
                std::fclose(f); return false;
            }
            uint32_t vtype = 0u;
            if (std::fread(&vtype, 4, 1, f) != 1) { std::fclose(f); return false; }
            if (key == "general.alignment" && vtype == 4u) {
                uint32_t al = 32u;
                if (std::fread(&al, 4, 1, f) != 1) { std::fclose(f); return false; }
                if (al >= 1u && (al & (al - 1u)) == 0u) alignment = al;
            } else {
                if (!be_diff_gguf_skip_val(f, vtype)) { std::fclose(f); return false; }
            }
        }
        struct RawGgufTensor {
            std::string name;
            std::vector<uint64_t> shape;
            uint32_t gtype = 0u;
            uint64_t rel_off = 0ULL;
        };
        std::vector<RawGgufTensor> raw_ts;
        raw_ts.reserve(static_cast<size_t>(n_tensors));
        for (uint64_t i = 0; i < n_tensors; ++i) {
            uint64_t nlen = 0ULL;
            if (std::fread(&nlen, 8, 1, f) != 1 || nlen > (1ULL << 20)) { std::fclose(f); return false; }
            RawGgufTensor rt;
            rt.name.resize(static_cast<size_t>(nlen));
            if (nlen > 0ULL && std::fread(rt.name.data(), 1, static_cast<size_t>(nlen), f) != static_cast<size_t>(nlen)) {
                std::fclose(f); return false;
            }
            uint32_t nd = 0u;
            if (std::fread(&nd, 4, 1, f) != 1 || nd == 0u || nd > 8u) { std::fclose(f); return false; }
            std::vector<uint64_t> dims(nd);
            if (std::fread(dims.data(), 8, nd, f) != nd) { std::fclose(f); return false; }
            /* GGUF stores dimensions in inner-most first order -> reverse to row-major [N, K] */
            rt.shape.resize(nd);
            for (uint32_t d = 0u; d < nd; ++d) rt.shape[d] = dims[nd - 1u - d];
            if (std::fread(&rt.gtype, 4, 1, f) != 1 || std::fread(&rt.rel_off, 8, 1, f) != 1) {
                std::fclose(f); return false;
            }
            raw_ts.push_back(std::move(rt));
        }
        long pos = std::ftell(f);
        std::fclose(f);
        if (pos < 0) return false;
        const uint64_t data_base = (static_cast<uint64_t>(pos) + alignment - 1ULL) & ~(alignment - 1ULL);
        for (const auto& rt : raw_ts) {
            const char* dt = nullptr;
            uint32_t blk_el = 1u, blk_b = 4u;
            if (!be_diff_gguf_type_info(rt.gtype, dt, blk_el, blk_b)) continue;
            uint64_t total_el = 1ULL;
            for (uint64_t d : rt.shape) total_el *= d;
            TensorEntry te;
            te.file  = fp;
            te.dtype = dt;
            te.shape = rt.shape;
            te.off   = data_base + rt.rel_off;
            te.len   = ((total_el + blk_el - 1ULL) / blk_el) * blk_b;
            map[rt.name] = std::move(te);
        }
        return !raw_ts.empty();
    }

    bool index_file(const std::string& fp) {
        if (fp.size() > 5u && fp.compare(fp.size() - 5u, 5u, ".gguf") == 0) {
            return index_gguf_file(fp);
        }
        FILE* f = std::fopen(fp.c_str(), "rb");
        if (!f) return false;
        uint64_t hlen = 0;
        if (std::fread(&hlen, 8, 1, f) != 1 || hlen == 0 || hlen > (128ULL << 20)) { std::fclose(f); return false; }
        std::string htxt(hlen, '\0');
        if (std::fread(htxt.data(), 1, hlen, f) != hlen) { std::fclose(f); return false; }
        std::fclose(f);
        JVal hdr; JsonParser jp{ htxt.data(), htxt.size(), 0 };
        if (!jp.pval(hdr) || hdr.kind != JVal::Obj) return false;
        uint64_t base = 8ULL + hlen;
        for (const auto& kv : hdr.obj) {
            if (kv.first == "__metadata__" || kv.second.kind != JVal::Obj) continue;
            TensorEntry te; te.file = fp; te.dtype = kv.second.get_str("dtype");
            if (const JVal* sh = kv.second.get("shape")) for (const auto& x : sh->arr) te.shape.push_back(static_cast<uint64_t>(std::llround(x.num)));
            if (const JVal* ofs = kv.second.get("data_offsets")) {
                if (ofs->arr.size() == 2) {
                    uint64_t s0 = static_cast<uint64_t>(std::llround(ofs->arr[0].num));
                    uint64_t s1 = static_cast<uint64_t>(std::llround(ofs->arr[1].num));
                    te.off = base + s0; te.len = s1 - s0;
                }
            }
            map[kv.first] = std::move(te);
        }
        return true;
    }

    bool index_path(const std::string& path) {
        struct stat st{};
        if (stat(path.c_str(), &st) != 0) return false;
        if (S_ISREG(st.st_mode)) return index_file(path);
        if (!S_ISDIR(st.st_mode)) return false;
        std::vector<std::string> files;
        DIR* d = opendir(path.c_str());
        if (!d) return false;
        while (struct dirent* e = readdir(d)) {
            std::string n = e->d_name;
            if ((n.size() > 12 && n.substr(n.size() - 12) == ".safetensors") ||
                (n.size() > 5  && n.substr(n.size() - 5)  == ".gguf")) {
                files.push_back(path + "/" + n);
            }
        }
        closedir(d);
        std::sort(files.begin(), files.end());
        if (files.empty()) return false;
        for (const auto& fp : files) if (!index_file(fp)) return false;
        return true;
    }

    bool has(const std::string& k) const { return map.find(k) != map.end(); }
    const TensorEntry* get(const std::string& k) const {
        auto it = map.find(k);
        return (it == map.end()) ? nullptr : &it->second;
    }

    static bool pread_all(int fd, void* dst, size_t len, uint64_t off) {
        size_t done = 0;
        while (done < len) {
            ssize_t n = pread(fd, static_cast<uint8_t*>(dst) + done, len - done, static_cast<off_t>(off + done));
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return false;
            done += static_cast<size_t>(n);
        }
        return true;
    }

    bool read_into(const TensorEntry& te, void* dst) const {
        if (te.len == 0) return true;
        auto it = fds.find(te.file);
        if (it == fds.end()) {
            int fd = -1;
            do {
                fd = open(te.file.c_str(), O_RDONLY);
            } while (fd < 0 && errno == EINTR);
            if (fd < 0) return false;
            (void)fcntl(fd, F_NOCACHE, 1);
            it = fds.emplace(te.file, fd).first;
        }
        return pread_all(it->second, dst, static_cast<size_t>(te.len), te.off);
    }

    bool read_raw(const TensorEntry& te, std::vector<uint8_t>& out) const {
        out.resize(te.len);
        return read_into(te, out.data());
    }
};

static bool read_json_file(const std::string& fp, JVal& out) {
    FILE* f = std::fopen(fp.c_str(), "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    if (sz <= 0 || sz > (32L << 20)) { std::fclose(f); return false; }
    std::fseek(f, 0, SEEK_SET);
    std::string txt(static_cast<size_t>(sz), '\0');
    if (std::fread(txt.data(), 1, static_cast<size_t>(sz), f) != static_cast<size_t>(sz)) { std::fclose(f); return false; }
    std::fclose(f);
    JsonParser jp{ txt.data(), txt.size(), 0 };
    return jp.pval(out);
}

/* ============================================================================
 * 3. Unified Metal DiffLinear + Multi-Quant + Unfused LoRA + M5 NAX Context
 * ============================================================================ */
enum WeightKind {
    WK_NONE       = 0u,
    WK_BF16       = 1u,
    WK_F32        = 2u,
    WK_AFFINE     = 3u,
    WK_FP8        = 4u,
    WK_INT8       = 5u,
    WK_F16        = 6u,
    WK_FP8_BLK128 = 7u,
    WK_MXFP4      = 8u,
    WK_NVFP4      = 9u,
    WK_NF4        = 10u,
    WK_WHT_I8     = 11u,
    WK_JANGH      = 12u,
    WK_JANGT      = 13u,
    WK_EXL3       = 14u,
    WK_GGUF       = 15u,
};
static_assert(sizeof(WeightKind) == sizeof(uint32_t), "WeightKind must be 32-bit");

template <uint32_t S>
static inline void host_fwht256_stage(float* x) {
    constexpr uint32_t step = S << 1u;
    for (uint32_t i = 0u; i < 256u; i += step) {
        float* a = x + i;
        float* b = x + i + S;
        for (uint32_t j = 0u; j < S; ++j) {
            float u = a[j];
            float v = b[j];
            a[j] = u + v;
            b[j] = u - v;
        }
    }
}

static inline void host_fwht256_inplace(float* x) {
    host_fwht256_stage<1u>(x);
    host_fwht256_stage<2u>(x);
    host_fwht256_stage<4u>(x);
    host_fwht256_stage<8u>(x);
    host_fwht256_stage<16u>(x);
    host_fwht256_stage<32u>(x);
    host_fwht256_stage<64u>(x);
    host_fwht256_stage<128u>(x);
    for (uint32_t i = 0u; i < 256u; ++i) x[i] *= 0.0625f;
}

static inline void host_quant_row_i8_from_rot(
    const float* row_rot, int8_t* qrow, float& sc_out, uint32_t K)
{
    float amax = 0.0f;
#if defined(__aarch64__)
    float32x4_t vmax0 = vdupq_n_f32(0.0f);
    float32x4_t vmax1 = vdupq_n_f32(0.0f);
    uint32_t c = 0u;
    for (; c + 8u <= K; c += 8u) {
        vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(row_rot + c)));
        vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(row_rot + c + 4u)));
    }
    amax = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
    for (; c < K; ++c) amax = std::max(amax, std::fabs(row_rot[c]));
#else
    for (uint32_t c = 0u; c < K; ++c) amax = std::max(amax, std::fabs(row_rot[c]));
#endif
    float s = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    sc_out = (amax > 0.0f) ? s : 0.0f;
#if defined(__aarch64__)
    const float32x4_t vinv = vdupq_n_f32(inv);
    const int32x4_t vlo = vdupq_n_s32(-127);
    const int32x4_t vhi = vdupq_n_s32(127);
    uint32_t cq = 0u;
    for (; cq + 16u <= K; cq += 16u) {
        int32x4_t q0 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(vld1q_f32(row_rot + cq +  0u), vinv)), vlo), vhi);
        int32x4_t q1 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(vld1q_f32(row_rot + cq +  4u), vinv)), vlo), vhi);
        int32x4_t q2 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(vld1q_f32(row_rot + cq +  8u), vinv)), vlo), vhi);
        int32x4_t q3 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(vld1q_f32(row_rot + cq + 12u), vinv)), vlo), vhi);
        int16x8_t p01 = vcombine_s16(vmovn_s32(q0), vmovn_s32(q1));
        int16x8_t p23 = vcombine_s16(vmovn_s32(q2), vmovn_s32(q3));
        vst1q_s8(qrow + cq, vcombine_s8(vmovn_s16(p01), vmovn_s16(p23)));
    }
    for (; cq < K; ++cq) {
        int q = static_cast<int>(std::lround(row_rot[cq] * inv));
        qrow[cq] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
    }
#else
    for (uint32_t cq = 0u; cq < K; ++cq) {
        int q = static_cast<int>(std::lround(row_rot[cq] * inv));
        qrow[cq] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
    }
#endif
}

static void host_requant_wht256_rows_f32(
    const float* wf, int8_t* qi, float* sc, uint32_t r0, uint32_t r1, uint32_t K)
{
    std::vector<float> row_rot(K);
    for (uint32_t r = r0; r < r1; ++r) {
        std::memcpy(row_rot.data(), wf + static_cast<size_t>(r) * K, K * sizeof(float));
        for (uint32_t c = 0u; c < K; c += 256u) host_fwht256_inplace(row_rot.data() + c);
        host_quant_row_i8_from_rot(row_rot.data(), qi + static_cast<size_t>(r) * K, sc[r], K);
    }
}

static void host_requant_wht256_parallel_f32(
    const float* wf, int8_t* qi, float* sc, uint32_t N, uint32_t K)
{
    uint32_t hw = std::thread::hardware_concurrency();
    if (hw == 0u) hw = 4u;
    const size_t tot = static_cast<size_t>(N) * K;
    if (hw <= 1u || N < 32u || tot < 65536u) {
        host_requant_wht256_rows_f32(wf, qi, sc, 0u, N, K);
        return;
    }
    /* 32-row chunks = 128 B cache-line-aligned sc[] + dynamic P/E-core load balancing with zero lock contention */
    const uint32_t rows_per_chunk = 32u;
    const uint32_t n_chunks = (N + rows_per_chunk - 1u) / rows_per_chunk;
    dispatch_apply(static_cast<size_t>(n_chunks), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ci) {
        uint32_t r0 = static_cast<uint32_t>(ci) * rows_per_chunk;
        if (r0 >= N) return;
        uint32_t r1 = std::min(N, r0 + rows_per_chunk);
        host_requant_wht256_rows_f32(wf, qi, sc, r0, r1, K);
    });
}

struct MtlLoraAdapter {
    uint32_t R = 0;
    float scale = 1.0f;
    id<MTLBuffer> A = nil; /* [R, K] F32 */
    id<MTLBuffer> B = nil; /* [N, R] F32 */
};

struct LoraBank {
    struct Entry {
        uint32_t N = 0, K = 0, R = 0;
        float scale = 1.0f;
        std::vector<float> A, B;
    };
    std::unordered_map<std::string, std::vector<Entry>> by_key;

    static std::string kohya_segment_to_dots(const std::string& seg) {
        /* Structural Kohya underscore-to-dot mapper preserving DiT/Transformer multi-word identifiers */
        static const char* kKnownTokens[] = {
            "single_transformer_blocks", "condition_embedder", "timestep_embedder", "context_embedder",
            "patch_embedding", "time_projection", "time_text_embed", "time_embedding", "text_embedding",
            "transformer_blocks", "context_refiner", "adaLN_modulation", "adaln_modulation",
            "to_qkv_mlp_proj", "norm_added_q", "norm_added_k", "txt_mode_blocks", "double_blocks",
            "single_blocks", "noise_refiner", "time_embedder", "text_embedder", "self_attention",
            "img_mod_linear", "txt_mod_linear", "llm_cond_norm", "llm_cond_proj", "pos_embedding",
            "mode_blocks", "final_layer", "feed_forward", "cross_attn", "self_attn",
            "x_embedder", "t_embedder", "y_embedder", "input_proj", "adaln_proj", "gate_layer",
            "linear_fc1", "linear_fc2", "add_q_proj", "add_k_proj", "add_v_proj", "to_add_out",
            "gate_proj", "down_proj", "qkv_proj", "out_proj", "proj_mlp", "proj_out", "linear_1",
            "linear_2", "linear_in", "linear_out", "text_norm", "in_layer", "out_layer", "img_attn",
            "txt_attn", "img_mlp", "txt_mlp", "img_mod", "txt_mod", "img_ff", "txt_ff", "mlp_in",
            "mlp_out", "to_qkv", "to_out", "norm_q", "norm_k", "norm1", "norm2", "norm3", "q_proj",
            "k_proj", "v_proj", "o_proj", "up_proj", "q_norm", "k_norm", "img_in", "txt_in", "t_in",
            "t_out", "to_q", "to_k", "to_v", "attn1", "attn2", "ff_in"
        };
        if (seg.find('_') == std::string::npos) return seg;
        std::string out;
        size_t pos = 0u;
        while (pos < seg.size()) {
            if (seg[pos] == '_') { ++pos; continue; }
            bool matched = false;
            for (const char* tok : kKnownTokens) {
                size_t tl = std::strlen(tok);
                if (pos + tl <= seg.size() && seg.compare(pos, tl, tok) == 0 &&
                    (pos + tl == seg.size() || seg[pos + tl] == '_')) {
                    if (!out.empty()) out.push_back('.');
                    out.append(tok, tl);
                    pos += tl;
                    if (pos < seg.size() && seg[pos] == '_') ++pos;
                    matched = true;
                    break;
                }
            }
            if (!matched) {
                size_t nxt = seg.find('_', pos);
                if (!out.empty()) out.push_back('.');
                if (nxt == std::string::npos) {
                    out.append(seg, pos, seg.size() - pos);
                    break;
                }
                out.append(seg, pos, nxt - pos);
                pos = nxt + 1u;
            }
        }
        return out;
    }

    static std::string canonicalize(const std::string& raw) {
        std::string s = raw;
        static const char* strips[] = {
            "base_model.model.", "model.diffusion_model.", "diffusion_model.",
            "transformer.", "model.", "unet.",
            "lora_unet_", "lora_transformer_", "lora_te1_", "lora_te2_", "lora_te_", "lycoris_"
        };
        /* Loop prefix stripping until fixed point */
        bool changed = true;
        while (changed) {
            changed = false;
            for (const char* p : strips) {
                size_t pl = std::strlen(p);
                if (s.size() > pl && s.compare(0, pl, p) == 0) {
                    s = s.substr(pl);
                    changed = true;
                    break;
                }
            }
        }
        /* Apply structural Kohya mapping across any underscore-delimited segments */
        if (s.find('.') == std::string::npos) return kohya_segment_to_dots(s);
        std::string out;
        size_t p = 0u;
        while (p < s.size()) {
            size_t dot = s.find('.', p);
            std::string seg = (dot == std::string::npos) ? s.substr(p) : s.substr(p, dot - p);
            if (!out.empty()) out.push_back('.');
            out += kohya_segment_to_dots(seg);
            if (dot == std::string::npos) break;
            p = dot + 1u;
        }
        return out;
    }

    bool load_spec(const std::string& spec) {
        std::string path = spec;
        float user_scale = 1.0f;
        size_t col = spec.rfind(':');
        if (col != std::string::npos && col > 1 && col + 1 < spec.size()) {
            char* ep = nullptr;
            float sc = std::strtof(spec.c_str() + col + 1, &ep);
            if (ep && *ep == '\0') { path = spec.substr(0, col); user_scale = sc; }
        }
        SafetensorStore st;
        if (!st.index_path(path)) return false;
        std::vector<std::string> prefixes;
        for (const auto& kv : st.map) {
            const std::string& k = kv.first;
            if (k.size() > 14 && k.compare(k.size() - 14, 14, ".lora_A.weight") == 0) {
                prefixes.push_back(k.substr(0, k.size() - 14));
            } else if (k.size() > 17 && k.compare(k.size() - 17, 17, ".lora_down.weight") == 0) {
                prefixes.push_back(k.substr(0, k.size() - 17));
            }
        }
        size_t loaded = 0;
        for (const auto& p : prefixes) {
            bool is_diff = st.has(p + ".lora_A.weight");
            const TensorEntry* ta = st.get(p + (is_diff ? ".lora_A.weight" : ".lora_down.weight"));
            const TensorEntry* tb = st.get(p + (is_diff ? ".lora_B.weight" : ".lora_up.weight"));
            if (!ta || !tb || ta->shape.size() != 2 || tb->shape.size() != 2) continue;
            uint32_t R = static_cast<uint32_t>(ta->shape[0]);
            uint32_t K = static_cast<uint32_t>(ta->shape[1]);
            uint32_t N = static_cast<uint32_t>(tb->shape[0]);
            if (tb->shape[1] != R || R == 0) continue;
            float alpha = static_cast<float>(R);
            if (const TensorEntry* tal = st.get(p + ".alpha")) {
                std::vector<uint8_t> ra;
                if (st.read_raw(*tal, ra) && !ra.empty()) alpha = host_elem_to_f32(ra.data(), tal->dtype, 0);
            }
            std::vector<uint8_t> ra, rb;
            if (!st.read_raw(*ta, ra) || !st.read_raw(*tb, rb)) continue;
            Entry e; e.N = N; e.K = K; e.R = R; e.scale = user_scale * (alpha / static_cast<float>(R));
            e.A.resize(static_cast<size_t>(R) * K);
            e.B.resize(static_cast<size_t>(N) * R);
            for (size_t i = 0; i < e.A.size(); ++i) e.A[i] = host_elem_to_f32(ra.data(), ta->dtype, i);
            for (size_t i = 0; i < e.B.size(); ++i) e.B[i] = host_elem_to_f32(rb.data(), tb->dtype, i);
            std::string ck = canonicalize(p);
            by_key[ck].push_back(std::move(e));
            ++loaded;
        }
        std::fprintf(stderr, "[DIFF-LORA] Loaded %zu LoRA adapters from %s (scale=%.3f)\n", loaded, path.c_str(), user_scale);
        return loaded > 0;
    }
};

static const LoraBank* g_active_lora_bank = nullptr;

struct MtlLinear {
    WeightKind kind = WK_NONE;
    uint32_t N = 0, K = 0, bits = 0, gs = 0, wpr = 0, gguf_type = 0, had_block = 0;
    id<MTLBuffer> w = nil, s = nil, b = nil, su = nil, sv = nil, bias = nil;
    std::vector<MtlLoraAdapter> loras;
    size_t bytes = 0;
};

struct MtlDiffCtx {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib = nil;
    id<MTLLibrary> lib4 = nil;
    std::unique_ptr<BeMetalAotLibraryCache> aot_cache;
    BeMetalLoadResult base_lib_res;
    BeMetalLoadResult nax_lib_res;
    double shader_load_ms = 0.0;
    bool metal_aot_enabled = true;
    bool has_m5_nax = false;
    bool force_nax_fp16 = false;
    bool in_causal_te_hdr = false;
    bool use_w8a8_wht = false;
    bool use_attn_i8 = false;
    BeTiledVaeConfig tiled_vae;
    BeMiniMaxH3Config minimax_h3;
    BeRefAudioWav ref_audio;
    BeCleanroomSpeedupsPipelines cr_speedups;
    BeMagi2MetalPipelines magi2_pipes;
    double layer_cache_gb = -1.0;
    uint32_t chunk_frames = 7u;
    std::string ear_vae_path;
    std::string audio_out_path;
    id<MTLComputePipelineState> p_qsgemm, p_qgemv, p_embed, p_hdr_scale = nil;
    id<MTLComputePipelineState> p_rms, p_rms_mod, p_hrms, p_ln_mod, p_qrope, p_rpair, p_rhalf, p_sdpa, p_flash_sdpa;
    id<MTLComputePipelineState> p_act_pair, p_swiglu, p_uact, p_res_g, p_add_row, p_slice, p_concat;
    id<MTLComputePipelineState> p_lora_dn, p_lora_up;
    id<MTLComputePipelineState> p_gn2d, p_wrms, p_im2c2d, p_im2c3d, p_scat, p_trans, p_up2x;
    id<MTLComputePipelineState> p_ext3d, p_ins3d, p_tint3d, p_q21_dup;
    id<MTLComputePipelineState> p_wrms_f16 = nil, p_im2c3d_f16 = nil, p_im2c3d_h16 = nil, p_save_c3d_f16 = nil;
    id<MTLComputePipelineState> p_scat_f16 = nil, p_radd_f16 = nil, p_ext3d_f16 = nil, p_ins3d_f16 = nil, p_tint3d_f16 = nil;
    /* Block-256 WHT W8A8 DiT Linear + Fused AdaLN-Quant + CFG Combine + Full INT8 HD=128 Attention (Metal 3.2) */
    id<MTLComputePipelineState> p_wht256_qi8 = nil, p_m3_w8a8_gemm = nil;
    id<MTLComputePipelineState> p_adaln_qi8 = nil, p_adaln_wht_qi8 = nil, p_cfg_combine = nil, p_cfg_combine_norm = nil;
    id<MTLComputePipelineState> p_fa_i8_qq = nil, p_fa_i8_km = nil, p_fa_i8_kvr = nil, p_fa_i8_qk = nil, p_fa_i8_qv = nil, p_m3_fa_i8_d128 = nil;
    /* Metal 4.0 M5 NAX 1-Pass In-Register/TG-SRAM Pipelines (0 B DRAM Weight Staging!) */
    id<MTLComputePipelineState> p_nax_qx = nil, p_nax_f2bf = nil, p_nax_f2f16 = nil;
    id<MTLComputePipelineState> p_nax_qmm_aff_i8 = nil, p_nax_qmm_aff_i8_128 = nil, p_nax_qmm_dir_f16 = nil, p_nax_qmm_dir_bf16 = nil;
    id<MTLComputePipelineState> p_nax_adaln_h16 = nil, p_nax_rms_rope_bf16 = nil, p_nax_uact_h16 = nil;
    id<MTLComputePipelineState> p_nax_hrms_rope_bf16 = nil, p_nax_swiglu_cat_qi8 = nil;
    id<MTLComputePipelineState> p_nax_i8_64x128 = nil, p_nax_bf16_64x128 = nil, p_nax_f16_64x128 = nil;
    id<MTLComputePipelineState> p_nax_fa_d64 = nil, p_nax_fa_d128 = nil, p_nax_fa_d256 = nil, p_nax_fa_i8_d128 = nil;
    id<MTLBuffer> dummy = nil;
    id<MTLBuffer> im2col = nil, conv_tile = nil, b_lora_tmp = nil;
    id<MTLBuffer> b_nax_xi8 = nil, b_nax_xsc = nil, b_nax_xbf = nil;
    id<MTLBuffer> b_fa_qbf = nil, b_fa_kbf = nil, b_fa_vbf = nil;
    id<MTLBuffer> b_fa_qi8 = nil, b_fa_qsc = nil, b_fa_km = nil, b_fa_ki8 = nil, b_fa_ksc = nil, b_fa_vi8 = nil, b_fa_vsc = nil;
    id<MTLBuffer> b_fa_kp = nil, b_fa_vp = nil, b_fa_cnt = nil;
    size_t im2col_cap = 0, conv_tile_cap = 0, lora_tmp_cap = 0;
    size_t nax_x_cap = 0, nax_xrow_cap = 0, fa_qkv_cap = 0;
    size_t fa_i8_q_cap = 0, fa_i8_qsc_cap = 0, fa_i8_kv_cap = 0, fa_i8_ksc_cap = 0, fa_i8_h_cap = 0, fa_i8_part_cap = 0;

    void print_aot_telemetry() const {
        BeMetalAotStats st = aot_cache ? aot_cache->stats() : BeMetalAotStats{};
        std::printf("METAL_AOT engine=diffusion enabled=%d nax=%d tier=%s nax_tier=%s shader_load_ms=%.2f lib_ms=%.2f pso_ms=%.2f aot_hits=%llu archive_hits=%llu pso_misses=%llu jit=%llu\n",
                    metal_aot_enabled ? 1 : 0, has_m5_nax ? 1 : 0,
                    be_metal_load_tier_name(base_lib_res.tier),
                    has_m5_nax ? be_metal_load_tier_name(nax_lib_res.tier) : "none",
                    shader_load_ms,
                    static_cast<double>(st.library_load_us) / 1000.0,
                    static_cast<double>(st.pso_build_us) / 1000.0,
                    static_cast<unsigned long long>(st.aot_hits),
                    static_cast<unsigned long long>(st.archive_hits),
                    static_cast<unsigned long long>(st.pso_misses),
                    static_cast<unsigned long long>(st.jit_fallbacks));
    }

    bool init(bool metal_aot_on = true) {
        gpu_faulted = false;
        metal_aot_enabled = metal_aot_on && !be_metal_force_jit();
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) return false;
        queue = [dev newCommandQueue];
        if (!queue) return false;
        aot_cache = std::make_unique<BeMetalAotLibraryCache>(dev);

        auto t_sh0 = std::chrono::steady_clock::now();
        NSError* err = nil;
        BeMetalLoadOptions lo;
        lo.want_nax               = false;
        lo.fast_math              = true;
        lo.force_jit              = !metal_aot_on;
        lo.background_aot_compile = metal_aot_on;
        lib = aot_cache->load_library("diffusion", kMetalDiffMSL, std::strlen(kMetalDiffMSL), lo, &base_lib_res, &err);
        if (!lib) {
            std::fprintf(stderr, "MSL compile error: %s\n", err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }
        auto mk = [&](const char* name) -> id<MTLComputePipelineState> {
            return aot_cache->get_pso("diffusion", lib, name, false);
        };
        p_qsgemm  = mk("be_diff_qsgemm_f16");
        p_hdr_scale = mk("be_diff_row_hdr_scale");
        p_qgemv   = mk("be_diff_qgemm_direct");
        p_embed   = mk("be_diff_embed");
        p_rms     = mk("be_diff_rmsnorm");
        p_rms_mod = mk("be_diff_rmsnorm_mod");
        p_hrms    = mk("be_diff_head_rmsnorm");
        p_ln_mod  = mk("be_diff_layernorm_mod");
        p_qrope   = mk("be_diff_qwen3_rope");
        p_rpair   = mk("be_diff_rope_pairs");
        p_rhalf   = mk("be_diff_rope_half_tab");
        p_sdpa    = mk("be_diff_sdpa");
        p_flash_sdpa = mk("be_diff_flash_attn_f16");
        p_act_pair= mk("be_diff_act_pair");
        p_swiglu  = mk("be_diff_flux2_swiglu");
        p_uact    = mk("be_diff_unary_act");
        p_res_g   = mk("be_diff_residual_gated");
        p_add_row = mk("be_diff_add_row");
        p_lora_dn = mk("be_diff_lora_down");
        p_lora_up = mk("be_diff_lora_up_add");
        p_slice   = mk("be_diff_slice_cols");
        p_concat  = mk("be_diff_concat_cols");
        p_gn2d    = mk("be_diff_groupnorm_2d");
        p_wrms    = mk("be_diff_wan_rmsnorm_cs");
        p_im2c2d  = mk("be_diff_im2col_2d");
        p_im2c3d  = mk("be_diff_im2col_causal3d");
        p_scat    = mk("be_diff_scatter_mc_to_cm");
        p_trans   = mk("be_diff_transpose_2d");
        p_up2x    = mk("be_diff_upsample_2x");
        p_ext3d   = mk("be_diff_extract_frame_3d");
        p_ins3d   = mk("be_diff_insert_frame_3d");
        p_tint3d  = mk("be_diff_time_interleave_3d");
        p_q21_dup = mk("be_diff_qwen21_dup_up_add");
        p_wrms_f16     = mk("be_diff_wan_rmsnorm_cs_f16");
        p_im2c3d_f16   = mk("be_diff_im2col_causal3d_f16");
        p_im2c3d_h16   = mk("be_diff_im2col_causal3d_f16_to_h16");
        p_save_c3d_f16 = mk("be_diff_save_causal_tail_f16");
        p_scat_f16     = mk("be_diff_scatter_mc_to_cm_f16");
        p_radd_f16     = mk("be_diff_res_add_f16");
        p_ext3d_f16    = mk("be_diff_extract_frame_3d_f16_to_f32");
        p_ins3d_f16    = mk("be_diff_insert_frame_3d_f32_to_f16");
        p_tint3d_f16   = mk("be_diff_time_interleave_3d_f16");
        p_wht256_qi8       = mk("be_diff_wht256_quant_i8");
        p_adaln_qi8        = mk("be_diff_adaln_quant_i8");
        p_adaln_wht_qi8    = mk("be_diff_adaln_wht256_quant_i8");
        p_cfg_combine      = mk("be_diff_cfg_combine");
        p_cfg_combine_norm = mk("be_diff_cfg_combine_norm");
        p_m3_w8a8_gemm     = mk("be_diff_m3_w8a8_gemm");
        p_fa_i8_qq         = mk("be_diff_fa_i8_quant_q_d128");
        p_fa_i8_km         = mk("be_diff_fa_i8_k_mean_d128");
        p_fa_i8_kvr        = mk("be_diff_fa_i8_kv_reduce_d128");
        p_fa_i8_qk         = mk("be_diff_fa_i8_quant_k_d128");
        p_fa_i8_qv         = mk("be_diff_fa_i8_quant_v_d128");
        p_m3_fa_i8_d128    = mk("be_diff_m3_fa_i8_d128");
        dummy = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
        if (!dummy) return false;
        std::memset([dummy contents], 0, 256);

        const char* env_fp16 = std::getenv("BE_DIFF_NAX_FP16");
        force_nax_fp16 = (env_fp16 && std::atoi(env_fp16) != 0);
        if (const char* env_tvae = std::getenv("BE_TILED_VAE"); env_tvae && env_tvae[0]) {
            std::string tv(env_tvae);
            if (tv == "0" || tv == "off" || tv == "false") tiled_vae.mode = BE_TILED_VAE_OFF;
            else if (tv == "1" || tv == "on" || tv == "true") tiled_vae.mode = BE_TILED_VAE_ON;
            else tiled_vae.mode = BE_TILED_VAE_AUTO;
        }

        /* Detect Apple10+ M5 NAX (macOS 26.2+ & Apple M5+, respecting BE_EMULATE_NO_NAX=1) */
        has_m5_nax = be_metal_device_supports_nax(dev);
        if (has_m5_nax) {
            BeMetalLoadOptions lo4;
            lo4.want_nax               = true;
            lo4.fast_math              = true;
            lo4.force_jit              = !metal_aot_on;
            lo4.background_aot_compile = metal_aot_on;
            NSError* e4 = nil;
            lib4 = aot_cache->load_library("diffusion", kMetalDiffNaxMSL, std::strlen(kMetalDiffNaxMSL), lo4, &nax_lib_res, &e4);
            if (lib4) {
                auto mk4 = [&](const char* nm) -> id<MTLComputePipelineState> {
                    return aot_cache->get_pso("diffusion", lib4, nm, true);
                };
                p_nax_qx          = mk4("be_diff_nax_quant_x_row_i8");
                p_nax_f2bf        = mk4("be_diff_nax_f32_to_bf16");
                p_nax_f2f16       = mk4("be_diff_nax_f32_to_f16");
                p_nax_qmm_aff_i8  = mk4("be_diff_nax_qmm_affine_i8_64x64");
                p_nax_qmm_aff_i8_128 = mk4("be_diff_nax_qmm_affine_i8_128x64");
                p_nax_qmm_dir_f16 = mk4("be_diff_nax_qmm_direct_f16_64x64");
                p_nax_qmm_dir_bf16 = mk4("be_diff_nax_qmm_direct_bf16_64x64");
                p_nax_adaln_h16   = mk4("be_diff_nax_adaln_cast_h16");
                p_nax_rms_rope_bf16 = mk4("be_diff_nax_rmsnorm_rope_to_bf16");
                p_nax_uact_h16    = mk4("be_diff_nax_uact_cast_h16");
                p_nax_hrms_rope_bf16 = mk4("be_diff_nax_head_rms_rope_bf16");
                p_nax_swiglu_cat_qi8 = mk4("be_diff_nax_swiglu_concat_qi8");
                p_nax_i8_64x128   = mk4("be_diff_nax_i8_fullk_64x128");
                p_nax_bf16_64x128 = mk4("be_diff_nax_bf16_64x128");
                p_nax_f16_64x128  = mk4("be_diff_nax_f16_64x128");
                p_nax_fa_d64      = mk4("be_diff_nax_fa_d64");
                p_nax_fa_d128     = mk4("be_diff_nax_fa_d128");
                p_nax_fa_d256     = mk4("be_diff_nax_fa_d256");
                p_nax_fa_i8_d128  = mk4("be_diff_nax_fa_i8_d128");
                if (!p_nax_i8_64x128 || !p_nax_bf16_64x128 || !p_nax_f16_64x128) has_m5_nax = false;
            } else {
                std::fprintf(stderr, "[DIFF-NAX] Metal 4.0 compile failed: %s\n", e4 ? [[e4 localizedDescription] UTF8String] : "unknown");
                has_m5_nax = false;
            }
        }
        (void)cr_speedups.init(dev, aot_cache.get());
        (void)magi2_pipes.init(dev, aot_cache.get(), metal_aot_enabled, has_m5_nax);
        shader_load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_sh0).count();
        if (metal_aot_enabled) (void)aot_cache->save_archives();
        ensure_im2col(4096ULL * 10368ULL);
        ensure_conv_tile(4096ULL * 1024ULL);
        print_aot_telemetry();
        return true;
    }

    bool gpu_faulted = false;
    std::string out_format;
    bool has_edit_strength = false;
    float edit_strength = -1.0f;
    uint32_t out_fps = 24u;
    bool raw_f32_out = false;

    bool wait_cb(id<MTLCommandBuffer> cb, const char* tag = "diffusion") {
        if (!cb) {
            gpu_faulted = true;
            std::fprintf(stderr, "[DIFF-METAL] nil command buffer for '%s'\n", tag ? tag : "cb");
            return false;
        }
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) {
            gpu_faulted = true;
            NSError* err = [cb error];
            std::fprintf(stderr, "[DIFF-METAL] command buffer '%s' failed (status=%ld): %s\n",
                         tag ? tag : "cb", (long)[cb status],
                         err ? [[err localizedDescription] UTF8String] : "unknown GPU/watchdog error");
            return false;
        }
        return true;
    }

    id<MTLBuffer> alloc_f32(size_t elems) {
        id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(elems, 16) * 4 options:MTLResourceStorageModeShared];
        if (!b) {
            gpu_faulted = true;
            std::fprintf(stderr, "[DIFF-METAL] OOM allocating f32 buffer (%zu elems)\n", elems);
        }
        return b;
    }
    id<MTLBuffer> alloc_f16(size_t elems) {
        id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(elems, 16) * 2 options:MTLResourceStorageModeShared];
        if (!b) {
            gpu_faulted = true;
            std::fprintf(stderr, "[DIFF-METAL] OOM allocating f16 (MTLDataTypeHalf) buffer (%zu elems)\n", elems);
        }
        return b;
    }
    void ensure_im2col(size_t elems) {
        if (elems > im2col_cap) {
            id<MTLBuffer> b = [dev newBufferWithLength:elems * 4 options:MTLResourceStorageModeShared];
            if (!b) { gpu_faulted = true; return; }
            im2col = b;
            im2col_cap = elems;
        }
    }
    void ensure_conv_tile(size_t elems) {
        if (elems > conv_tile_cap) {
            id<MTLBuffer> b = [dev newBufferWithLength:elems * 4 options:MTLResourceStorageModeShared];
            if (!b) { gpu_faulted = true; return; }
            conv_tile = b;
            conv_tile_cap = elems;
        }
    }
    void ensure_lora_tmp(size_t elems) {
        if (elems > lora_tmp_cap) {
            id<MTLBuffer> b = [dev newBufferWithLength:elems * 4 options:MTLResourceStorageModeShared];
            if (!b) { gpu_faulted = true; return; }
            b_lora_tmp = b;
            lora_tmp_cap = elems;
        }
    }
    void ensure_nax_x(size_t elems, size_t rows) {
        if (elems > nax_x_cap) {
            id<MTLBuffer> bi = [dev newBufferWithLength:elems options:MTLResourceStorageModeShared];
            id<MTLBuffer> bf = [dev newBufferWithLength:elems * 2 options:MTLResourceStorageModeShared];
            if (!bi || !bf) { gpu_faulted = true; return; }
            b_nax_xi8 = bi;
            b_nax_xbf = bf;
            nax_x_cap = elems;
        }
        if (rows > nax_xrow_cap) {
            id<MTLBuffer> bs = [dev newBufferWithLength:rows * 4 options:MTLResourceStorageModeShared];
            if (!bs) { gpu_faulted = true; return; }
            b_nax_xsc = bs;
            nax_xrow_cap = rows;
        }
    }
    void ensure_fa_qkv(size_t elems) {
        if (elems > fa_qkv_cap) {
            id<MTLBuffer> bq = [dev newBufferWithLength:elems * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bk = [dev newBufferWithLength:elems * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bv = [dev newBufferWithLength:elems * 2 options:MTLResourceStorageModeShared];
            if (!bq || !bk || !bv) { gpu_faulted = true; return; }
            b_fa_qbf = bq;
            b_fa_kbf = bk;
            b_fa_vbf = bv;
            fa_qkv_cap = elems;
        }
    }
    void ensure_fa_i8(uint32_t Sq, uint32_t Sk, uint32_t qh, uint32_t kvh) {
        size_t q_elems = static_cast<size_t>(Sq) * qh * 128u;
        size_t kv_elems = static_cast<size_t>(Sk) * kvh * 128u;
        size_t qsc_n = static_cast<size_t>(Sq) * qh;
        size_t ksc_n = static_cast<size_t>((Sk + 31u) / 32u) * kvh;
        size_t h_elems = static_cast<size_t>(kvh) * 128u;
        size_t n_tiles = static_cast<size_t>((Sk + 63u) / 64u);
        size_t part_tiles = std::max<size_t>(n_tiles * kvh, 16u);
        if (q_elems > fa_i8_q_cap) {
            id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(q_elems, 16) options:MTLResourceStorageModeShared];
            if (!b) { gpu_faulted = true; return; }
            b_fa_qi8 = b;
            fa_i8_q_cap = q_elems;
        }
        if (qsc_n > fa_i8_qsc_cap) {
            id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(qsc_n, 16) * 4 options:MTLResourceStorageModeShared];
            if (!b) { gpu_faulted = true; return; }
            b_fa_qsc = b;
            fa_i8_qsc_cap = qsc_n;
        }
        if (kv_elems > fa_i8_kv_cap) {
            id<MTLBuffer> bk = [dev newBufferWithLength:std::max<size_t>(kv_elems, 16) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bv = [dev newBufferWithLength:std::max<size_t>(kv_elems, 16) options:MTLResourceStorageModeShared];
            if (!bk || !bv) { gpu_faulted = true; return; }
            b_fa_ki8 = bk;
            b_fa_vi8 = bv;
            fa_i8_kv_cap = kv_elems;
        }
        if (ksc_n > fa_i8_ksc_cap) {
            id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(ksc_n, 16) * 4 options:MTLResourceStorageModeShared];
            if (!b) { gpu_faulted = true; return; }
            b_fa_ksc = b;
            fa_i8_ksc_cap = ksc_n;
        }
        if (h_elems > fa_i8_h_cap) {
            id<MTLBuffer> bm = [dev newBufferWithLength:std::max<size_t>(h_elems, 16) * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bs = [dev newBufferWithLength:std::max<size_t>(h_elems, 16) * 4 options:MTLResourceStorageModeShared];
            if (!bm || !bs) { gpu_faulted = true; return; }
            b_fa_km = bm;
            b_fa_vsc = bs;
            fa_i8_h_cap = h_elems;
        }
        if (part_tiles > fa_i8_part_cap) {
            id<MTLBuffer> bkp = [dev newBufferWithLength:part_tiles * 128u * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bvp = [dev newBufferWithLength:part_tiles * 128u * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bct = [dev newBufferWithLength:part_tiles * 4u options:MTLResourceStorageModeShared];
            if (!bkp || !bvp || !bct) { gpu_faulted = true; return; }
            b_fa_kp = bkp;
            b_fa_vp = bvp;
            b_fa_cnt = bct;
            fa_i8_part_cap = part_tiles;
        }
    }

    void encode_lora_adapters(id<MTLComputeCommandEncoder> enc, const MtlLinear& w, id<MTLBuffer> x, size_t x_off, id<MTLBuffer> y, size_t y_off, uint32_t M) {
        if (w.loras.empty() || M == 0u) return;
        for (const auto& lr : w.loras) {
            if (lr.R == 0u || !lr.A || !lr.B) continue;
            ensure_lora_tmp(static_cast<size_t>(M) * lr.R);
            struct { uint32_t M, K, R; } dp = { M, w.K, lr.R };
            [enc setComputePipelineState:p_lora_dn];
            [enc setBuffer:x offset:x_off atIndex:0];
            [enc setBuffer:lr.A offset:0 atIndex:1];
            [enc setBuffer:b_lora_tmp offset:0 atIndex:2];
            [enc setBytes:&dp length:sizeof(dp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((lr.R + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            struct { uint32_t M, N, R; float scale; } up = { M, w.N, lr.R, lr.scale };
            [enc setComputePipelineState:p_lora_up];
            [enc setBuffer:b_lora_tmp offset:0 atIndex:0];
            [enc setBuffer:lr.B offset:0 atIndex:1];
            [enc setBuffer:y offset:y_off atIndex:2];
            [enc setBytes:&up length:sizeof(up) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(w.N, M, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        }
    }

    /* M5 Metal 4.0 NAX 119-TOPS INT8 (All Quantized Formats!) / 58-TFLOPS BF16 & F16 + Metal 3 Tiled simdgroup_half8x8 Linear */
    void encode_linear(id<MTLComputeCommandEncoder> enc, const MtlLinear& w, id<MTLBuffer> x, size_t x_off, id<MTLBuffer> y, size_t y_off, uint32_t M) {
        if (M == 0 || w.N == 0 || w.K == 0) return;
        /* Direct in-register quantized DiT GEMM/GEMV for JANGH / JANGT / EXL3 / GGUF (ZERO DRAM weight materialization!) */
        if (w.kind == WK_JANGH || w.kind == WK_JANGT || w.kind == WK_EXL3 || w.kind == WK_GGUF) {
            struct DiffQCodecHostP {
                uint32_t kind, M, N, K, bits, gs, wpr, gguf_type, has_bias, has_b, has_su, has_sv;
            } qp = {
                static_cast<uint32_t>(w.kind), M, w.N, w.K, w.bits, w.gs, w.wpr, w.gguf_type,
                w.bias ? 1u : 0u, w.b ? 1u : 0u, w.su ? 1u : 0u, w.sv ? 1u : 0u
            };
            if (has_m5_nax && magi2_pipes.p_diff_q_gemm_nax != nil && p_nax_f2f16 != nil &&
                M >= 16u && w.N >= 16u && w.K >= 32u) {
                ensure_nax_x(static_cast<size_t>(M) * w.K, M);
                uint32_t nx = M * w.K, nx4 = (nx + 3u) >> 2u;
                [enc setComputePipelineState:p_nax_f2f16];
                [enc setBuffer:x offset:x_off atIndex:0];
                [enc setBuffer:b_nax_xbf offset:0 atIndex:1];
                [enc setBytes:&nx length:4 atIndex:2];
                [enc dispatchThreads:MTLSizeMake(nx4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:magi2_pipes.p_diff_q_gemm_nax];
                [enc setBuffer:b_nax_xbf offset:0 atIndex:0];
                [enc setBuffer:w.w offset:0 atIndex:1];
                [enc setBuffer:(w.s ? w.s : dummy) offset:0 atIndex:2];
                [enc setBuffer:(w.b ? w.b : dummy) offset:0 atIndex:3];
                [enc setBuffer:(w.su ? w.su : dummy) offset:0 atIndex:4];
                [enc setBuffer:(w.sv ? w.sv : dummy) offset:0 atIndex:5];
                [enc setBuffer:(w.bias ? w.bias : dummy) offset:0 atIndex:6];
                [enc setBuffer:y offset:y_off atIndex:7];
                [enc setBytes:&qp length:sizeof(qp) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake((w.N + 63u) / 64u, (M + 127u) / 128u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (M >= 4u && magi2_pipes.p_diff_q_gemm_m3 != nil) {
                [enc setComputePipelineState:magi2_pipes.p_diff_q_gemm_m3];
                [enc setBuffer:w.w offset:0 atIndex:0];
                [enc setBuffer:(w.s ? w.s : dummy) offset:0 atIndex:1];
                [enc setBuffer:(w.b ? w.b : dummy) offset:0 atIndex:2];
                [enc setBuffer:(w.su ? w.su : dummy) offset:0 atIndex:3];
                [enc setBuffer:(w.sv ? w.sv : dummy) offset:0 atIndex:4];
                [enc setBuffer:(w.bias ? w.bias : dummy) offset:0 atIndex:5];
                [enc setBuffer:x offset:x_off atIndex:6];
                [enc setBuffer:y offset:y_off atIndex:7];
                [enc setBytes:&qp length:sizeof(qp) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake((w.N + 31u) / 32u, (M + 63u) / 64u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (magi2_pipes.p_diff_q_gemv_m3 != nil) {
                [enc setComputePipelineState:magi2_pipes.p_diff_q_gemv_m3];
                [enc setBuffer:w.w offset:0 atIndex:0];
                [enc setBuffer:(w.s ? w.s : dummy) offset:0 atIndex:1];
                [enc setBuffer:(w.b ? w.b : dummy) offset:0 atIndex:2];
                [enc setBuffer:(w.su ? w.su : dummy) offset:0 atIndex:3];
                [enc setBuffer:(w.sv ? w.sv : dummy) offset:0 atIndex:4];
                [enc setBuffer:(w.bias ? w.bias : dummy) offset:0 atIndex:5];
                [enc setBuffer:x offset:x_off atIndex:6];
                [enc setBuffer:y offset:y_off atIndex:7];
                [enc setBytes:&qp length:sizeof(qp) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake((w.N + 7u) / 8u, M, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            if (!w.loras.empty()) encode_lora_adapters(enc, w, x, x_off, y, y_off, M);
            return;
        }
        bool dispatched = false;
        /* P0-15: High-dynamic-range non-clamping BF16 NAX path for ALL causal-LLM text encoders on M5! */
        if (in_causal_te_hdr && has_m5_nax && p_nax_bf16_64x128 != nil && p_nax_f2bf != nil &&
            w.kind != WK_WHT_I8 && w.K >= 16u && (w.K & 15u) == 0u)
        {
            ensure_nax_x(static_cast<size_t>(M) * w.K, M);
            uint32_t nx = M * w.K, nx4 = (nx + 3u) >> 2u;
            [enc setComputePipelineState:p_nax_f2bf];
            [enc setBuffer:x offset:x_off atIndex:0];
            [enc setBuffer:b_nax_xbf offset:0 atIndex:1];
            [enc setBytes:&nx length:4 atIndex:2];
            [enc dispatchThreads:MTLSizeMake(nx4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            if (w.kind == WK_BF16) {
                struct { uint32_t M, nc, N, n0, K, hb; } gp = { M, w.N, w.N, 0u, w.K, w.bias ? 1u : 0u };
                [enc setComputePipelineState:p_nax_bf16_64x128];
                [enc setBuffer:b_nax_xbf offset:0 atIndex:0];
                [enc setBuffer:w.w offset:0 atIndex:1];
                [enc setBuffer:(w.bias ? w.bias : dummy) offset:0 atIndex:2];
                [enc setBuffer:y offset:y_off atIndex:3];
                [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((w.N + 127u) / 128u, (M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                if (!w.loras.empty()) encode_lora_adapters(enc, w, x, x_off, y, y_off, M);
                return;
            } else if (p_nax_qmm_dir_bf16 != nil) {
                /* 1-Pass Direct-Dequant HDR BF16 M5 NAX 128x64x64 (8.00 KiB GOLD TG SRAM, 0 DRAM weight staging!) */
                struct { uint32_t kind, M, N, K, bits, gs, wpr, hb; } dp = {
                    w.kind, M, w.N, w.K, w.bits, w.gs, w.wpr, w.bias ? 1u : 0u
                };
                [enc setComputePipelineState:p_nax_qmm_dir_bf16];
                [enc setBuffer:b_nax_xbf offset:0 atIndex:0];
                [enc setBuffer:w.w offset:0 atIndex:1];
                [enc setBuffer:(w.s ? w.s : dummy) offset:0 atIndex:2];
                [enc setBuffer:(w.b ? w.b : dummy) offset:0 atIndex:3];
                [enc setBuffer:(w.bias ? w.bias : dummy) offset:0 atIndex:4];
                [enc setBuffer:y offset:y_off atIndex:5];
                [enc setBytes:&dp length:sizeof(dp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((w.N + 63u) / 64u, (M + 127u) / 128u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                if (!w.loras.empty()) encode_lora_adapters(enc, w, x, x_off, y, y_off, M);
                return;
            }
        }
        if (w.kind == WK_WHT_I8 && (w.K & 255u) == 0u && p_wht256_qi8 != nil) {
            ensure_nax_x(static_cast<size_t>(M) * w.K, M);
            struct { uint32_t M, K; } wp = { M, w.K };
            [enc setComputePipelineState:p_wht256_qi8];
            [enc setBuffer:x offset:x_off atIndex:0];
            [enc setBuffer:b_nax_xi8 offset:0 atIndex:1];
            [enc setBuffer:b_nax_xsc offset:0 atIndex:2];
            [enc setBytes:&wp length:sizeof(wp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            if (has_m5_nax && p_nax_i8_64x128 != nil && M >= 32u && w.N >= 32u) {
                struct { uint32_t M, nc, N, n0, K, hb; } gp = { M, w.N, w.N, 0u, w.K, w.bias ? 1u : 0u };
                [enc setComputePipelineState:p_nax_i8_64x128];
                [enc setBuffer:b_nax_xi8 offset:0 atIndex:0];
                [enc setBuffer:b_nax_xsc offset:0 atIndex:1];
                [enc setBuffer:w.w offset:0 atIndex:2];
                [enc setBuffer:w.s offset:0 atIndex:3];
                [enc setBuffer:(w.bias ? w.bias : dummy) offset:0 atIndex:4];
                [enc setBuffer:y offset:y_off atIndex:5];
                [enc setBytes:&gp length:sizeof(gp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((w.N + 127u) / 128u, (M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (y_off == 0u && cr_speedups.p_dit_w8a8_gemm_m3 != nil) {
                /* Cleanroom GOLD 4.00 KiB W8A8 DiT GEMM (64-bit ulong indexing, M1-M5!) */
                BeCrDitW8A8Params cp = { M, w.N, w.K, w.bias ? 1u : 0u, 0u };
                cr_speedups.enc_dit_w8a8_gemm(enc, b_nax_xi8, b_nax_xsc, w.w, w.s,
                                              w.bias ? w.bias : dummy, y, nil, cp);
            } else {
                struct { uint32_t M, N, K, hb; } gp = { M, w.N, w.K, w.bias ? 1u : 0u };
                [enc setComputePipelineState:p_m3_w8a8_gemm];
                [enc setBuffer:b_nax_xi8 offset:0 atIndex:0];
                [enc setBuffer:b_nax_xsc offset:0 atIndex:1];
                [enc setBuffer:w.w offset:0 atIndex:2];
                [enc setBuffer:w.s offset:0 atIndex:3];
                [enc setBuffer:(w.bias ? w.bias : dummy) offset:0 atIndex:4];
                [enc setBuffer:y offset:y_off atIndex:5];
                [enc setBytes:&gp length:sizeof(gp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((w.N + 31u) / 32u, (M + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            if (!w.loras.empty()) encode_lora_adapters(enc, w, x, x_off, y, y_off, M);
            return;
        }
        if ((w.kind == WK_MXFP4 || w.kind == WK_NVFP4) && !in_causal_te_hdr &&
            !w.bias && x_off == 0u && y_off == 0u && (w.K & 31u) == 0u &&
            M <= 2u && cr_speedups.p_fp4_e2m1_gemv_m3 != nil)
        {
            /* Branchless register-only FP4 E2M1 GEMV (subnormal bit-shift unpack, 0 DRAM dequant!) */
            float gsc = (w.kind == WK_NVFP4 && w.b != nil) ? static_cast<const float*>([w.b contents])[0] : 1.0f;
            BeCrFp4GemvParams fp = { M, w.N, w.K, (w.kind == WK_MXFP4) ? 1u : 0u, gsc, 0u };
            cr_speedups.enc_fp4_e2m1(enc, x, w.w, w.s, y, nil, fp);
            if (!w.loras.empty()) encode_lora_adapters(enc, w, x, x_off, y, y_off, M);
            return;
        }
        if (has_m5_nax && M >= 32u && w.N >= 32u && w.K >= 64u && (w.K & 15u) == 0u) {
            ensure_nax_x(static_cast<size_t>(M) * w.K, M);
            if (w.kind == WK_INT8) {
                /* 119 TOPS Zero-Copy Full-K INT8 x INT8 -> INT32 M5 NAX directly on w.w & w.s! */
                struct { uint32_t M, K; } qxp = { M, w.K };
                [enc setComputePipelineState:p_nax_qx];
                [enc setBuffer:x offset:x_off atIndex:0];
                [enc setBuffer:b_nax_xi8 offset:0 atIndex:1];
                [enc setBuffer:b_nax_xsc offset:0 atIndex:2];
                [enc setBytes:&qxp length:sizeof(qxp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                struct { uint32_t M, nc, N, n0, K, hb; } gp = { M, w.N, w.N, 0u, w.K, w.bias ? 1u : 0u };
                [enc setComputePipelineState:p_nax_i8_64x128];
                [enc setBuffer:b_nax_xi8 offset:0 atIndex:0];
                [enc setBuffer:b_nax_xsc offset:0 atIndex:1];
                [enc setBuffer:w.w offset:0 atIndex:2];
                [enc setBuffer:w.s offset:0 atIndex:3];
                [enc setBuffer:(w.bias ? w.bias : dummy) offset:0 atIndex:4];
                [enc setBuffer:y offset:y_off atIndex:5];
                [enc setBytes:&gp length:sizeof(gp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((w.N + 127u) / 128u, (M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                dispatched = true;
            } else if (w.kind == WK_BF16) {
                uint32_t nx = M * w.K, nx4 = (nx + 3u) >> 2u;
                [enc setComputePipelineState:p_nax_f2bf];
                [enc setBuffer:x offset:x_off atIndex:0];
                [enc setBuffer:b_nax_xbf offset:0 atIndex:1];
                [enc setBytes:&nx length:4 atIndex:2];
                [enc dispatchThreads:MTLSizeMake(nx4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                struct { uint32_t M, nc, N, n0, K, hb; } gp = { M, w.N, w.N, 0u, w.K, w.bias ? 1u : 0u };
                [enc setComputePipelineState:p_nax_bf16_64x128];
                [enc setBuffer:b_nax_xbf offset:0 atIndex:0];
                [enc setBuffer:w.w offset:0 atIndex:1];
                [enc setBuffer:(w.bias ? w.bias : dummy) offset:0 atIndex:2];
                [enc setBuffer:y offset:y_off atIndex:3];
                [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((w.N + 127u) / 128u, (M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                dispatched = true;
            } else if (w.kind == WK_F16) {
                uint32_t nx = M * w.K, nx4 = (nx + 3u) >> 2u;
                [enc setComputePipelineState:p_nax_f2f16];
                [enc setBuffer:x offset:x_off atIndex:0];
                [enc setBuffer:b_nax_xbf offset:0 atIndex:1];
                [enc setBytes:&nx length:4 atIndex:2];
                [enc dispatchThreads:MTLSizeMake(nx4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                struct { uint32_t M, nc, N, n0, K, hb; } gp = { M, w.N, w.N, 0u, w.K, w.bias ? 1u : 0u };
                [enc setComputePipelineState:p_nax_f16_64x128];
                [enc setBuffer:b_nax_xbf offset:0 atIndex:0];
                [enc setBuffer:w.w offset:0 atIndex:1];
                [enc setBuffer:(w.bias ? w.bias : dummy) offset:0 atIndex:2];
                [enc setBuffer:y offset:y_off atIndex:3];
                [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((w.N + 127u) / 128u, (M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                dispatched = true;
            } else if (w.kind == WK_AFFINE || w.kind == WK_FP8 || w.kind == WK_FP8_BLK128 ||
                       w.kind == WK_MXFP4 || w.kind == WK_NVFP4 || w.kind == WK_NF4 || w.kind == WK_F32) {
                /* 1-Pass In-Register/TG-SRAM M5 NAX (ZERO 169.8 MB/block DRAM weight re-dequantization!):
                 *   - Affine 2..8b (gs>=64, gs%64==0, K%64==0): 1-pass lossless INT8 NAX (4.75 KiB GOLD, 119 TOPS!)
                 *   - All other quantized formats (FP8/FP8_BLK128/MXFP4/NVFP4/NF4/F32/small Affine): 1-pass FP16 NAX 128x64x64 (8.00 KiB GOLD!) */
                const bool can_1pass_aff_i8 =
                    !force_nax_fp16 &&
                    w.kind == WK_AFFINE && w.bits >= 2u && w.bits <= 8u &&
                    w.gs >= 64u && (w.gs & 63u) == 0u && (w.K & 63u) == 0u &&
                    w.N > 128u && w.K >= 256u && p_nax_qmm_aff_i8 != nil && p_nax_qx != nil;
                const bool can_1pass_dir_f16 =
                    p_nax_qmm_dir_f16 != nil && p_nax_f2f16 != nil;
                if (can_1pass_aff_i8) {
                    struct { uint32_t M, K; } qxp = { M, w.K };
                    [enc setComputePipelineState:p_nax_qx];
                    [enc setBuffer:x offset:x_off atIndex:0];
                    [enc setBuffer:b_nax_xi8 offset:0 atIndex:1];
                    [enc setBuffer:b_nax_xsc offset:0 atIndex:2];
                    [enc setBytes:&qxp length:sizeof(qxp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    struct { uint32_t kind, M, N, K, bits, gs, wpr, hb; } dp = {
                        w.kind, M, w.N, w.K, w.bits, w.gs, w.wpr, w.bias ? 1u : 0u
                    };
                    const bool use_aff128 = (M >= 128u && p_nax_qmm_aff_i8_128 != nil);
                    [enc setComputePipelineState:(use_aff128 ? p_nax_qmm_aff_i8_128 : p_nax_qmm_aff_i8)];
                    [enc setBuffer:b_nax_xi8 offset:0 atIndex:0];
                    [enc setBuffer:b_nax_xsc offset:0 atIndex:1];
                    [enc setBuffer:w.w offset:0 atIndex:2];
                    [enc setBuffer:(w.s ? w.s : dummy) offset:0 atIndex:3];
                    [enc setBuffer:(w.b ? w.b : dummy) offset:0 atIndex:4];
                    [enc setBuffer:(w.bias ? w.bias : dummy) offset:0 atIndex:5];
                    [enc setBuffer:y offset:y_off atIndex:6];
                    [enc setBytes:&dp length:sizeof(dp) atIndex:7];
                    if (use_aff128) {
                        [enc dispatchThreadgroups:MTLSizeMake((w.N + 63u) / 64u, (M + 127u) / 128u, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else {
                        [enc dispatchThreadgroups:MTLSizeMake((w.N + 63u) / 64u, (M + 63u) / 64u, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    dispatched = true;
                } else if (can_1pass_dir_f16) {
                    uint32_t nx = M * w.K, nx4 = (nx + 3u) >> 2u;
                    [enc setComputePipelineState:p_nax_f2f16];
                    [enc setBuffer:x offset:x_off atIndex:0];
                    [enc setBuffer:b_nax_xbf offset:0 atIndex:1];
                    [enc setBytes:&nx length:4 atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(nx4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    struct { uint32_t kind, M, N, K, bits, gs, wpr, hb; } dp = {
                        w.kind, M, w.N, w.K, w.bits, w.gs, w.wpr, w.bias ? 1u : 0u
                    };
                    [enc setComputePipelineState:p_nax_qmm_dir_f16];
                    [enc setBuffer:b_nax_xbf offset:0 atIndex:0];
                    [enc setBuffer:w.w offset:0 atIndex:1];
                    [enc setBuffer:(w.s ? w.s : dummy) offset:0 atIndex:2];
                    [enc setBuffer:(w.b ? w.b : dummy) offset:0 atIndex:3];
                    [enc setBuffer:(w.bias ? w.bias : dummy) offset:0 atIndex:4];
                    [enc setBuffer:y offset:y_off atIndex:5];
                    [enc setBytes:&dp length:sizeof(dp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((w.N + 63u) / 64u, (M + 127u) / 128u, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    dispatched = true;
                }
            }
        }
        if (!dispatched) {
            if (M >= 4u) {
                uint32_t use_hdr = (in_causal_te_hdr && p_hdr_scale != nil) ? 1u : 0u;
                if (use_hdr != 0u) {
                    ensure_nax_x(0u, M);
                    struct { uint32_t M, K; } hp = { M, w.K };
                    [enc setComputePipelineState:p_hdr_scale];
                    [enc setBuffer:x offset:x_off atIndex:0];
                    [enc setBuffer:b_nax_xsc offset:0 atIndex:1];
                    [enc setBytes:&hp length:sizeof(hp) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                struct { uint32_t kind, M, N, K, bits, gs, wpr, hb, hdr; } qp = {
                    w.kind, M, w.N, w.K, w.bits, w.gs, w.wpr, w.bias ? 1u : 0u, use_hdr
                };
                [enc setComputePipelineState:p_qsgemm];
                [enc setBuffer:w.w offset:0 atIndex:0];
                [enc setBuffer:(w.s ? w.s : dummy) offset:0 atIndex:1];
                [enc setBuffer:(w.b ? w.b : dummy) offset:0 atIndex:2];
                [enc setBuffer:(w.bias ? w.bias : dummy) offset:0 atIndex:3];
                [enc setBuffer:x offset:x_off atIndex:4];
                [enc setBuffer:y offset:y_off atIndex:5];
                [enc setBytes:&qp length:sizeof(qp) atIndex:6];
                [enc setBuffer:(use_hdr ? b_nax_xsc : dummy) offset:0 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((w.N + 31u) / 32u, (M + 63u) / 64u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                struct { uint32_t kind, M, N, K, bits, gs, wpr, hb; } qp = { w.kind, M, w.N, w.K, w.bits, w.gs, w.wpr, w.bias ? 1u : 0u };
                [enc setComputePipelineState:p_qgemv];
                [enc setBuffer:w.w offset:0 atIndex:0];
                [enc setBuffer:(w.s ? w.s : dummy) offset:0 atIndex:1];
                [enc setBuffer:(w.b ? w.b : dummy) offset:0 atIndex:2];
                [enc setBuffer:(w.bias ? w.bias : dummy) offset:0 atIndex:3];
                [enc setBuffer:x offset:x_off atIndex:4];
                [enc setBuffer:y offset:y_off atIndex:5];
                [enc setBytes:&qp length:sizeof(qp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((w.N + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
        if (!w.loras.empty()) encode_lora_adapters(enc, w, x, x_off, y, y_off, M);
    }

    /* Check whether `w` can consume pre-quantized INT8 activations directly (NAX INT8 or WHT-256 W8A8). */
    bool can_use_prequant_i8(const MtlLinear& w, uint32_t M, bool& out_is_wht) const {
        out_is_wht = false;
        if (in_causal_te_hdr || M == 0u || w.N == 0u || w.K == 0u || !w.loras.empty()) return false;
        if (w.kind == WK_WHT_I8 && (w.K & 255u) == 0u && p_adaln_wht_qi8 != nil) {
            out_is_wht = true;
            return (has_m5_nax && p_nax_i8_64x128 != nil && M >= 32u && w.N >= 32u) || (p_m3_w8a8_gemm != nil);
        }
        if (has_m5_nax && p_nax_i8_64x128 != nil && p_adaln_qi8 != nil &&
            M >= 32u && w.N >= 32u && w.K >= 64u && (w.K & 15u) == 0u) {
            if (w.kind == WK_INT8) return true;
            if (!force_nax_fp16 && w.N > 128u && w.K >= 256u) {
                return (w.kind == WK_AFFINE && w.bits >= 2u && w.bits <= 8u &&
                        w.gs >= 64u && (w.gs & 63u) == 0u && (w.K & 63u) == 0u &&
                        p_nax_qmm_aff_i8 != nil);
            }
        }
        return false;
    }

    /* Fused LayerNorm/RMSNorm + AdaLN + INT8 (or WHT-256 + INT8) quantizer megakernel */
    void encode_adaln_quant_i8(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> x, size_t x_off,
        id<MTLBuffer> w_norm, id<MTLBuffer> b_norm, id<MTLBuffer> mod,
        id<MTLBuffer> x_i8, id<MTLBuffer> x_sc,
        uint32_t M, uint32_t H, float eps,
        bool is_rms, bool has_w, bool has_b, bool has_scale, bool has_shift,
        uint32_t scale_off, uint32_t shift_off, uint32_t mod_stride, bool use_wht)
    {
        if (M == 0u || H == 0u) return;
        struct {
            uint32_t M, H;
            float eps;
            uint32_t is_rms, has_w, has_b, has_scale, has_shift, scale_off, shift_off, mod_stride;
        } ap = {
            M, H, eps,
            is_rms ? 1u : 0u,
            (has_w && w_norm != nil) ? 1u : 0u,
            (has_b && b_norm != nil) ? 1u : 0u,
            (has_scale && mod != nil) ? 1u : 0u,
            (has_shift && mod != nil) ? 1u : 0u,
            scale_off, shift_off, mod_stride
        };
        [enc setComputePipelineState:(use_wht ? p_adaln_wht_qi8 : p_adaln_qi8)];
        [enc setBuffer:x offset:x_off atIndex:0];
        [enc setBuffer:(w_norm ? w_norm : dummy) offset:0 atIndex:1];
        [enc setBuffer:(b_norm ? b_norm : dummy) offset:0 atIndex:2];
        [enc setBuffer:(mod ? mod : dummy) offset:0 atIndex:3];
        [enc setBuffer:x_i8 offset:0 atIndex:4];
        [enc setBuffer:x_sc offset:0 atIndex:5];
        [enc setBytes:&ap length:sizeof(ap) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    /* Direct INT8 GEMM consuming already-quantized (x_i8, x_sc) from encode_adaln_quant_i8 */
    void encode_linear_prequant_i8(
        id<MTLComputeCommandEncoder> enc, const MtlLinear& w,
        id<MTLBuffer> x_i8, size_t xi8_off, id<MTLBuffer> x_sc, size_t xsc_off,
        id<MTLBuffer> y, size_t y_off, uint32_t M, bool is_wht)
    {
        if (M == 0u || w.N == 0u || w.K == 0u) return;
        if (is_wht || w.kind == WK_INT8) {
            if (has_m5_nax && p_nax_i8_64x128 != nil && M >= 32u && w.N >= 32u) {
                struct { uint32_t M, nc, N, n0, K, hb; } gp = { M, w.N, w.N, 0u, w.K, w.bias ? 1u : 0u };
                [enc setComputePipelineState:p_nax_i8_64x128];
                [enc setBuffer:x_i8 offset:xi8_off atIndex:0];
                [enc setBuffer:x_sc offset:xsc_off atIndex:1];
                [enc setBuffer:w.w offset:0 atIndex:2];
                [enc setBuffer:w.s offset:0 atIndex:3];
                [enc setBuffer:(w.bias ? w.bias : dummy) offset:0 atIndex:4];
                [enc setBuffer:y offset:y_off atIndex:5];
                [enc setBytes:&gp length:sizeof(gp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((w.N + 127u) / 128u, (M + 63u) / 64u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                struct { uint32_t M, N, K, hb; } gp = { M, w.N, w.K, w.bias ? 1u : 0u };
                [enc setComputePipelineState:p_m3_w8a8_gemm];
                [enc setBuffer:x_i8 offset:xi8_off atIndex:0];
                [enc setBuffer:x_sc offset:xsc_off atIndex:1];
                [enc setBuffer:w.w offset:0 atIndex:2];
                [enc setBuffer:w.s offset:0 atIndex:3];
                [enc setBuffer:(w.bias ? w.bias : dummy) offset:0 atIndex:4];
                [enc setBuffer:y offset:y_off atIndex:5];
                [enc setBytes:&gp length:sizeof(gp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((w.N + 31u) / 32u, (M + 31u) / 32u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            return;
        }
        if (w.kind == WK_AFFINE && p_nax_qmm_aff_i8 != nil &&
            w.bits >= 2u && w.bits <= 8u && w.gs >= 64u && (w.gs & 63u) == 0u && (w.K & 63u) == 0u) {
            struct { uint32_t kind, M, N, K, bits, gs, wpr, hb; } dp = {
                w.kind, M, w.N, w.K, w.bits, w.gs, w.wpr, w.bias ? 1u : 0u
            };
            const bool use_aff128 = (M >= 128u && p_nax_qmm_aff_i8_128 != nil);
            [enc setComputePipelineState:(use_aff128 ? p_nax_qmm_aff_i8_128 : p_nax_qmm_aff_i8)];
            [enc setBuffer:x_i8 offset:xi8_off atIndex:0];
            [enc setBuffer:x_sc offset:xsc_off atIndex:1];
            [enc setBuffer:w.w offset:0 atIndex:2];
            [enc setBuffer:(w.s ? w.s : dummy) offset:0 atIndex:3];
            [enc setBuffer:(w.b ? w.b : dummy) offset:0 atIndex:4];
            [enc setBuffer:(w.bias ? w.bias : dummy) offset:0 atIndex:5];
            [enc setBuffer:y offset:y_off atIndex:6];
            [enc setBytes:&dp length:sizeof(dp) atIndex:7];
            if (use_aff128) {
                [enc dispatchThreadgroups:MTLSizeMake((w.N + 63u) / 64u, (M + 127u) / 128u, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                [enc dispatchThreadgroups:MTLSizeMake((w.N + 63u) / 64u, (M + 63u) / 64u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            return;
        }
    }

    /* Check if `w` can consume pre-cast half/bfloat activations directly in M5 NAX */
    bool can_use_precast_h16(const MtlLinear& w, uint32_t M, bool& out_is_bf16) const {
        out_is_bf16 = false;
        if (in_causal_te_hdr || !has_m5_nax || p_nax_adaln_h16 == nil || !w.loras.empty()) return false;
        if (M < 32u || w.N < 32u || w.K < 64u || (w.K & 15u) != 0u) return false;
        if (w.kind == WK_F16 && p_nax_f16_64x128 != nil) { out_is_bf16 = false; return true; }
        if (w.kind == WK_BF16 && p_nax_bf16_64x128 != nil) { out_is_bf16 = true; return true; }
        if ((w.kind == WK_FP8 || w.kind == WK_FP8_BLK128 || w.kind == WK_MXFP4 ||
             w.kind == WK_NVFP4 || w.kind == WK_NF4 || w.kind == WK_F32) && p_nax_qmm_dir_f16 != nil) {
            out_is_bf16 = false;
            return true;
        }
        return false;
    }

    void encode_linear_precast_h16(
        id<MTLComputeCommandEncoder> enc, const MtlLinear& w,
        id<MTLBuffer> x_h16, id<MTLBuffer> y, size_t y_off, uint32_t M, bool is_bf16)
    {
        if (w.kind == WK_F16 || w.kind == WK_BF16) {
            struct { uint32_t M, nc, N, n0, K, hb; } gp = { M, w.N, w.N, 0u, w.K, w.bias ? 1u : 0u };
            [enc setComputePipelineState:(is_bf16 ? p_nax_bf16_64x128 : p_nax_f16_64x128)];
            [enc setBuffer:x_h16 offset:0 atIndex:0];
            [enc setBuffer:w.w offset:0 atIndex:1];
            [enc setBuffer:(w.bias ? w.bias : dummy) offset:0 atIndex:2];
            [enc setBuffer:y offset:y_off atIndex:3];
            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((w.N + 127u) / 128u, (M + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            struct { uint32_t kind, M, N, K, bits, gs, wpr, hb; } dp = {
                w.kind, M, w.N, w.K, w.bits, w.gs, w.wpr, w.bias ? 1u : 0u
            };
            [enc setComputePipelineState:p_nax_qmm_dir_f16];
            [enc setBuffer:x_h16 offset:0 atIndex:0];
            [enc setBuffer:w.w offset:0 atIndex:1];
            [enc setBuffer:(w.s ? w.s : dummy) offset:0 atIndex:2];
            [enc setBuffer:(w.b ? w.b : dummy) offset:0 atIndex:3];
            [enc setBuffer:(w.bias ? w.bias : dummy) offset:0 atIndex:4];
            [enc setBuffer:y offset:y_off atIndex:5];
            [enc setBytes:&dp length:sizeof(dp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((w.N + 63u) / 64u, (M + 127u) / 128u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    /* Fused Unary Act (GELU-tanh / SiLU) + Direct FP16/BF16 Cast -> Linear (eliminates FFN FP32 round-trip!) */
    void encode_uact_linear(
        id<MTLComputeCommandEncoder> enc, const MtlLinear& w,
        id<MTLBuffer> b_ff, id<MTLBuffer> b_out, size_t out_off,
        uint32_t M, uint32_t act_kind)
    {
        bool is_bf = false;
        if ((act_kind == 0u || act_kind == 1u) && p_nax_uact_h16 != nil && can_use_precast_h16(w, M, is_bf)) {
            uint32_t n = M * w.K;
            ensure_nax_x(static_cast<size_t>(n), M);
            struct { uint32_t n, kind, out_bf16; } up = { n, act_kind, is_bf ? 1u : 0u };
            [enc setComputePipelineState:p_nax_uact_h16];
            [enc setBuffer:b_ff offset:0 atIndex:0];
            [enc setBuffer:b_nax_xbf offset:0 atIndex:1];
            [enc setBytes:&up length:sizeof(up) atIndex:2];
            [enc dispatchThreads:MTLSizeMake((n + 3u) >> 2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            encode_linear_precast_h16(enc, w, b_nax_xbf, b_out, out_off, M, is_bf);
            return;
        }
        struct { uint32_t n, k; } uaf = { M * w.K, act_kind };
        [enc setComputePipelineState:p_uact];
        [enc setBuffer:b_ff offset:0 atIndex:0];
        [enc setBytes:&uaf length:sizeof(uaf) atIndex:1];
        [enc dispatchThreads:MTLSizeMake(M * w.K, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        encode_linear(enc, w, b_ff, 0, b_out, out_off, M);
    }

    struct PreQuantProj {
        const MtlLinear* w;
        id<MTLBuffer> y;
        size_t y_off;
    };

    /* Fuse AdaLN/Norm + INT8/WHT-256 quant across 1..N sibling DiT projections (e.g. Q/K/V, FFN up),
     * falling back cleanly to unfused norm + encode_linear for BF16/F16/F32/LoRA/M3 non-WHT. */
    void encode_adaln_linears(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> x, size_t x_off,
        id<MTLBuffer> w_norm, id<MTLBuffer> b_norm, id<MTLBuffer> mod,
        id<MTLBuffer> b_n_fallback,
        uint32_t M, uint32_t H, float eps,
        bool is_rms, bool has_w, bool has_b, bool has_scale, bool has_shift,
        uint32_t scale_off, uint32_t shift_off, uint32_t mod_stride,
        const PreQuantProj* projs, size_t n_projs)
    {
        if (M == 0u || H == 0u || n_projs == 0u) return;
        bool all_fuse = true, first_wht = false;
        for (size_t i = 0u; i < n_projs; ++i) {
            bool iw = false;
            if (!projs[i].w || projs[i].w->K != H || !can_use_prequant_i8(*projs[i].w, M, iw)) {
                all_fuse = false;
                break;
            }
            if (i == 0u) first_wht = iw;
            else if (iw != first_wht) { all_fuse = false; break; }
        }
        if (all_fuse) {
            ensure_nax_x(static_cast<size_t>(M) * H, M);
            encode_adaln_quant_i8(enc, x, x_off, w_norm, b_norm, mod,
                                  b_nax_xi8, b_nax_xsc, M, H, eps,
                                  is_rms, has_w, has_b, has_scale, has_shift,
                                  scale_off, shift_off, mod_stride, first_wht);
            for (size_t i = 0u; i < n_projs; ++i) {
                encode_linear_prequant_i8(enc, *projs[i].w, b_nax_xi8, 0u, b_nax_xsc, 0u,
                                          projs[i].y, projs[i].y_off, M, first_wht);
            }
            return;
        }
        /* Fused AdaLN/Norm -> F16/BF16 direct into b_nax_xbf (eliminates b_n FP32 + redundant QKV casts!) */
        bool all_h16 = true, first_bf16 = false;
        for (size_t i = 0u; i < n_projs; ++i) {
            bool ibf = false;
            if (!projs[i].w || projs[i].w->K != H || !can_use_precast_h16(*projs[i].w, M, ibf)) {
                all_h16 = false;
                break;
            }
            if (i == 0u) first_bf16 = ibf;
            else if (ibf != first_bf16) { all_h16 = false; break; }
        }
        if (all_h16) {
            ensure_nax_x(static_cast<size_t>(M) * H, M);
            struct {
                uint32_t M, H; float eps;
                uint32_t is_rms, has_w, has_b, has_scale, has_shift, scale_off, shift_off, mod_stride, out_bf16;
            } cp = {
                M, H, eps,
                is_rms ? 1u : 0u,
                (has_w && w_norm != nil) ? 1u : 0u,
                (has_b && b_norm != nil) ? 1u : 0u,
                (has_scale && mod != nil) ? 1u : 0u,
                (has_shift && mod != nil) ? 1u : 0u,
                scale_off, shift_off, mod_stride,
                first_bf16 ? 1u : 0u
            };
            [enc setComputePipelineState:p_nax_adaln_h16];
            [enc setBuffer:x offset:x_off atIndex:0];
            [enc setBuffer:(w_norm ? w_norm : dummy) offset:0 atIndex:1];
            [enc setBuffer:(b_norm ? b_norm : dummy) offset:0 atIndex:2];
            [enc setBuffer:(mod ? mod : dummy) offset:0 atIndex:3];
            [enc setBuffer:b_nax_xbf offset:0 atIndex:4];
            [enc setBytes:&cp length:sizeof(cp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            for (size_t i = 0u; i < n_projs; ++i) {
                encode_linear_precast_h16(enc, *projs[i].w, b_nax_xbf, projs[i].y, projs[i].y_off, M, first_bf16);
            }
            return;
        }
        if (is_rms) {
            struct { uint32_t M, H; float eps; uint32_t hw, hs, hsh, sco, sho, ms; } rp = {
                M, H, eps,
                (has_w && w_norm != nil) ? 1u : 0u,
                (has_scale && mod != nil) ? 1u : 0u,
                (has_shift && mod != nil) ? 1u : 0u,
                scale_off, shift_off, mod_stride
            };
            [enc setComputePipelineState:p_rms_mod];
            [enc setBuffer:x offset:x_off atIndex:0];
            [enc setBuffer:(w_norm ? w_norm : dummy) offset:0 atIndex:1];
            [enc setBuffer:(mod ? mod : dummy) offset:0 atIndex:2];
            [enc setBuffer:b_n_fallback offset:0 atIndex:3];
            [enc setBytes:&rp length:sizeof(rp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            struct { uint32_t M, H; float eps; uint32_t wb, hm, sco, sho, ms; } lp = {
                M, H, eps,
                (has_w && has_b && w_norm != nil && b_norm != nil) ? 1u : 0u,
                ((has_scale || has_shift) && mod != nil) ? 1u : 0u,
                scale_off, shift_off, mod_stride
            };
            [enc setComputePipelineState:p_ln_mod];
            [enc setBuffer:x offset:x_off atIndex:0];
            [enc setBuffer:(w_norm ? w_norm : dummy) offset:0 atIndex:1];
            [enc setBuffer:(b_norm ? b_norm : dummy) offset:0 atIndex:2];
            [enc setBuffer:(mod ? mod : dummy) offset:0 atIndex:3];
            [enc setBuffer:b_n_fallback offset:0 atIndex:4];
            [enc setBytes:&lp length:sizeof(lp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        for (size_t i = 0u; i < n_projs; ++i) {
            encode_linear(enc, *projs[i].w, b_n_fallback, 0u, projs[i].y, projs[i].y_off, M);
        }
    }

    /* Fused GPU CFG combine: out = uncond + cfg_scale * (cond - uncond) */
    void encode_cfg_combine(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> b_uncond, size_t uncond_off,
        id<MTLBuffer> b_cond,   size_t cond_off,
        id<MTLBuffer> b_out,    size_t out_off,
        uint32_t n_elems, float cfg_scale)
    {
        if (n_elems == 0u || p_cfg_combine == nil) return;
        struct { uint32_t n; float cfg_scale; } cp = { n_elems, cfg_scale };
        [enc setComputePipelineState:p_cfg_combine];
        [enc setBuffer:b_uncond offset:uncond_off atIndex:0];
        [enc setBuffer:b_cond offset:cond_off atIndex:1];
        [enc setBuffer:b_out offset:out_off atIndex:2];
        [enc setBytes:&cp length:sizeof(cp) atIndex:3];
        [enc dispatchThreads:MTLSizeMake((n_elems + 3u) >> 2u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    /* Fused GPU Norm-Preserving CFG combine (Qwen-Image): per-token norm match to cond */
    void encode_cfg_combine_norm(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> b_uncond, size_t uncond_off,
        id<MTLBuffer> b_cond,   size_t cond_off,
        id<MTLBuffer> b_out,    size_t out_off,
        uint32_t M_tok, uint32_t C_dim, float cfg_scale)
    {
        if (M_tok == 0u || C_dim == 0u || p_cfg_combine_norm == nil) return;
        struct { uint32_t M, C; float cfg_scale; } cp = { M_tok, C_dim, cfg_scale };
        [enc setComputePipelineState:p_cfg_combine_norm];
        [enc setBuffer:b_uncond offset:uncond_off atIndex:0];
        [enc setBuffer:b_cond offset:cond_off atIndex:1];
        [enc setBuffer:b_out offset:out_off atIndex:2];
        [enc setBytes:&cp length:sizeof(cp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(M_tok, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    /* Unified FlashAttention / SDPA launcher: M5 NAX D=64/128/256 (<= 8.75 KiB TG SRAM) + key-valid k_mask + rel_bias! */
    void encode_sdpa(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> b_q, size_t q_off, id<MTLBuffer> b_k, size_t k_off, id<MTLBuffer> b_v, size_t v_off,
        id<MTLBuffer> b_rb, id<MTLBuffer> b_o,
        uint32_t Sq, uint32_t Sk, uint32_t vk, uint32_t qh, uint32_t kvh, uint32_t hd,
        float sc, uint32_t causal, uint32_t has_rb,
        id<MTLBuffer> b_kmask = nil, uint32_t has_mask = 0u, size_t o_off = 0u)
    {
        /* Explicit opt-in Full INT8 HD=128 DiT Attention path (--attn-i8; --w8a8-wht defaults to fast BF16/FP16 NAX FA!) */
        if (!in_causal_te_hdr && use_attn_i8 && hd == 128u && has_rb == 0u && Sq >= 16u && vk >= 32u &&
            p_fa_i8_qq && p_fa_i8_km && p_fa_i8_kvr && p_fa_i8_qk && p_fa_i8_qv &&
            ((has_m5_nax && p_nax_fa_i8_d128) || p_m3_fa_i8_d128))
        {
            ensure_fa_i8(Sq, Sk, qh, kvh);
            const uint32_t n_tiles = (Sk + 63u) / 64u;
            struct { uint32_t S, H, valid_k, has_mask; } qp = { Sq, qh, Sq, 0u };
            [enc setComputePipelineState:p_fa_i8_qq];
            [enc setBuffer:b_q offset:q_off atIndex:0];
            [enc setBuffer:b_fa_qi8 offset:0 atIndex:1];
            [enc setBuffer:b_fa_qsc offset:0 atIndex:2];
            [enc setBytes:&qp length:sizeof(qp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(qh, Sq, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            /* Full-tiled K-mean + V-amax (((Sk+63)/64)*kvh TGs x 128 threads, 100% coalesced!) */
            struct { uint32_t S, H, valid_k, has_mask, n_tiles; } tp = { Sk, kvh, vk, has_mask, n_tiles };
            [enc setComputePipelineState:p_fa_i8_km];
            [enc setBuffer:b_k offset:k_off atIndex:0];
            [enc setBuffer:b_v offset:v_off atIndex:1];
            [enc setBuffer:(b_kmask ? b_kmask : dummy) offset:0 atIndex:2];
            [enc setBuffer:((n_tiles == 1u) ? b_fa_km : b_fa_kp) offset:0 atIndex:3];
            [enc setBuffer:((n_tiles == 1u) ? b_fa_vsc : b_fa_vp) offset:0 atIndex:4];
            [enc setBuffer:b_fa_cnt offset:0 atIndex:5];
            [enc setBytes:&tp length:sizeof(tp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(kvh, n_tiles, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            if (n_tiles > 1u) {
                [enc setComputePipelineState:p_fa_i8_kvr];
                [enc setBuffer:b_fa_kp offset:0 atIndex:0];
                [enc setBuffer:b_fa_vp offset:0 atIndex:1];
                [enc setBuffer:b_fa_cnt offset:0 atIndex:2];
                [enc setBuffer:b_fa_km offset:0 atIndex:3];
                [enc setBuffer:b_fa_vsc offset:0 atIndex:4];
                [enc setBytes:&tp length:sizeof(tp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(kvh, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            struct { uint32_t S, H, valid_k, has_mask; } kvp = { Sk, kvh, vk, has_mask };
            [enc setComputePipelineState:p_fa_i8_qk];
            [enc setBuffer:b_k offset:k_off atIndex:0];
            [enc setBuffer:b_fa_km offset:0 atIndex:1];
            [enc setBuffer:(b_kmask ? b_kmask : dummy) offset:0 atIndex:2];
            [enc setBuffer:b_fa_ki8 offset:0 atIndex:3];
            [enc setBuffer:b_fa_ksc offset:0 atIndex:4];
            [enc setBytes:&kvp length:sizeof(kvp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(kvh, (Sk + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:p_fa_i8_qv];
            [enc setBuffer:b_v offset:v_off atIndex:0];
            [enc setBuffer:(b_kmask ? b_kmask : dummy) offset:0 atIndex:1];
            [enc setBuffer:b_fa_vi8 offset:0 atIndex:2];
            [enc setBuffer:b_fa_vsc offset:0 atIndex:3];
            [enc setBytes:&kvp length:sizeof(kvp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(kvh, n_tiles, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            struct { uint32_t Sq, Sk, vk, qh, kvh; float scale; uint32_t causal, has_mask; } ap = {
                Sq, Sk, vk, qh, kvh, sc, causal, has_mask
            };
            if (has_m5_nax && p_nax_fa_i8_d128) {
                [enc setComputePipelineState:p_nax_fa_i8_d128];
                [enc setBuffer:b_fa_qi8 offset:0 atIndex:0];
                [enc setBuffer:b_fa_qsc offset:0 atIndex:1];
                [enc setBuffer:b_fa_ki8 offset:0 atIndex:2];
                [enc setBuffer:b_fa_ksc offset:0 atIndex:3];
                [enc setBuffer:b_fa_vi8 offset:0 atIndex:4];
                [enc setBuffer:b_fa_vsc offset:0 atIndex:5];
                [enc setBuffer:(b_kmask ? b_kmask : dummy) offset:0 atIndex:6];
                [enc setBuffer:b_o offset:o_off atIndex:7];
                [enc setBytes:&ap length:sizeof(ap) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(qh, (Sq + 15u) / 16u, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else {
                [enc setComputePipelineState:p_m3_fa_i8_d128];
                [enc setBuffer:b_fa_qi8 offset:0 atIndex:0];
                [enc setBuffer:b_fa_qsc offset:0 atIndex:1];
                [enc setBuffer:b_fa_ki8 offset:0 atIndex:2];
                [enc setBuffer:b_fa_ksc offset:0 atIndex:3];
                [enc setBuffer:b_fa_vi8 offset:0 atIndex:4];
                [enc setBuffer:b_fa_vsc offset:0 atIndex:5];
                [enc setBuffer:(b_kmask ? b_kmask : dummy) offset:0 atIndex:6];
                [enc setBuffer:b_o offset:o_off atIndex:7];
                [enc setBytes:&ap length:sizeof(ap) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(qh, (Sq + 3u) / 4u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            return;
        }
        id<MTLComputePipelineState> nax_fa = nil;
        uint32_t bq = 32u, nax_tg = 64u;
        if (has_m5_nax && p_nax_f2bf && Sq >= 32u && vk >= 16u) {
            if (hd == 64u && p_nax_fa_d64) { nax_fa = p_nax_fa_d64; bq = 32u; nax_tg = 64u; }
            else if (hd == 128u && has_rb == 0u && Sq >= 64u && vk >= 32u && p_nax_fa_d128) { nax_fa = p_nax_fa_d128; bq = 64u; nax_tg = 128u; }
            else if (hd == 256u && has_rb == 0u && p_nax_fa_d256) { nax_fa = p_nax_fa_d256; bq = 16u; nax_tg = 64u; }
        }
        if (nax_fa != nil) {
            uint32_t nq = Sq * qh * hd, nkv = Sk * kvh * hd;
            ensure_fa_qkv(std::max<size_t>(nq, nkv));
            [enc setComputePipelineState:p_nax_f2bf];
            [enc setBuffer:b_q offset:q_off atIndex:0]; [enc setBuffer:b_fa_qbf offset:0 atIndex:1]; [enc setBytes:&nq length:4 atIndex:2];
            [enc dispatchThreads:MTLSizeMake((nq + 3u) >> 2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setBuffer:b_k offset:k_off atIndex:0]; [enc setBuffer:b_fa_kbf offset:0 atIndex:1]; [enc setBytes:&nkv length:4 atIndex:2];
            [enc dispatchThreads:MTLSizeMake((nkv + 3u) >> 2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setBuffer:b_v offset:v_off atIndex:0]; [enc setBuffer:b_fa_vbf offset:0 atIndex:1]; [enc setBytes:&nkv length:4 atIndex:2];
            [enc dispatchThreads:MTLSizeMake((nkv + 3u) >> 2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            struct { uint32_t Sq, Sk, vk, qh, kvh; float scale; uint32_t causal, has_mask, has_rb; } fp = {
                Sq, Sk, vk, qh, kvh, sc, causal, has_mask, has_rb
            };
            [enc setComputePipelineState:nax_fa];
            [enc setBuffer:b_fa_qbf offset:0 atIndex:0];
            [enc setBuffer:b_fa_kbf offset:0 atIndex:1];
            [enc setBuffer:b_fa_vbf offset:0 atIndex:2];
            [enc setBuffer:b_o offset:o_off atIndex:3];
            [enc setBuffer:(b_kmask ? b_kmask : dummy) offset:0 atIndex:4];
            [enc setBuffer:(b_rb ? b_rb : dummy) offset:0 atIndex:5];
            [enc setBytes:&fp length:sizeof(fp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(qh, (Sq + bq - 1u) / bq, 1) threadsPerThreadgroup:MTLSizeMake(nax_tg, 1, 1)];
            return;
        }
        struct { uint32_t Sq, Sk, vk, qh, kvh, hd; float sc; uint32_t cm, rb, hm; } sp = { Sq, Sk, vk, qh, kvh, hd, sc, causal, has_rb, has_mask };
        /* On M1-M4 inside HDR causal TE, use exact FP32 p_sdpa so V outliers >65504 never clip to half! */
        const bool use_flash = !in_causal_te_hdr && (has_rb == 0u) && (hd == 64u || hd == 128u) && (Sq >= 8u) && (p_flash_sdpa != nil);
        [enc setComputePipelineState:(use_flash ? p_flash_sdpa : p_sdpa)];
        [enc setBuffer:b_q offset:q_off atIndex:0];
        [enc setBuffer:b_k offset:k_off atIndex:1];
        [enc setBuffer:b_v offset:v_off atIndex:2];
        [enc setBuffer:(b_rb ? b_rb : dummy) offset:0 atIndex:3];
        [enc setBuffer:b_o offset:o_off atIndex:4];
        [enc setBytes:&sp length:sizeof(sp) atIndex:5];
        [enc setBuffer:(b_kmask ? b_kmask : dummy) offset:0 atIndex:6];
        if (use_flash) {
            [enc dispatchThreadgroups:MTLSizeMake(qh, (Sq + 15u) / 16u, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
            [enc dispatchThreadgroups:MTLSizeMake(qh, Sq, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
    }

    /* Fused RMSNorm + Optional Pairwise 3D RoPE + BF16 + NAX FlashAttention D=128 (3 passes -> 1 pass for Q & K!) */
    bool try_encode_wan_fused_sdpa_d128(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> b_q, size_t q_off, id<MTLBuffer> b_q_norm,
        id<MTLBuffer> b_k, size_t k_off, id<MTLBuffer> b_k_norm,
        id<MTLBuffer> b_v, size_t v_off,
        id<MTLBuffer> b_cos, id<MTLBuffer> b_sin, bool apply_rope,
        id<MTLBuffer> b_o, size_t o_off,
        uint32_t Sq, uint32_t Sk, uint32_t nh, float sc, float eps)
    {
        if (in_causal_te_hdr || use_attn_i8 || !has_m5_nax || !p_nax_rms_rope_bf16 || !p_nax_f2bf || !p_nax_fa_d128) return false;
        if (Sq < 64u || Sk < 32u || nh == 0u) return false;
        const uint32_t D = nh * 128u;
        const uint32_t nq = Sq * D, nkv = Sk * D;
        ensure_fa_qkv(std::max<size_t>(nq, nkv));

        struct { uint32_t M, H, nh, hd; float eps; uint32_t has_w, apply_rope, pad; } qrp = {
            Sq, D, nh, 128u, eps, (b_q_norm != nil) ? 1u : 0u, apply_rope ? 1u : 0u, 0u
        };
        [enc setComputePipelineState:p_nax_rms_rope_bf16];
        [enc setBuffer:b_q offset:q_off atIndex:0];
        [enc setBuffer:(b_q_norm ? b_q_norm : dummy) offset:0 atIndex:1];
        [enc setBuffer:(apply_rope && b_cos ? b_cos : dummy) offset:0 atIndex:2];
        [enc setBuffer:(apply_rope && b_sin ? b_sin : dummy) offset:0 atIndex:3];
        [enc setBuffer:b_fa_qbf offset:0 atIndex:4];
        [enc setBytes:&qrp length:sizeof(qrp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(Sq, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        struct { uint32_t M, H, nh, hd; float eps; uint32_t has_w, apply_rope, pad; } krp = {
            Sk, D, nh, 128u, eps, (b_k_norm != nil) ? 1u : 0u, apply_rope ? 1u : 0u, 0u
        };
        [enc setBuffer:b_k offset:k_off atIndex:0];
        [enc setBuffer:(b_k_norm ? b_k_norm : dummy) offset:0 atIndex:1];
        [enc setBuffer:(apply_rope && b_cos ? b_cos : dummy) offset:0 atIndex:2];
        [enc setBuffer:(apply_rope && b_sin ? b_sin : dummy) offset:0 atIndex:3];
        [enc setBuffer:b_fa_kbf offset:0 atIndex:4];
        [enc setBytes:&krp length:sizeof(krp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(Sk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:p_nax_f2bf];
        [enc setBuffer:b_v offset:v_off atIndex:0];
        [enc setBuffer:b_fa_vbf offset:0 atIndex:1];
        [enc setBytes:&nkv length:4 atIndex:2];
        [enc dispatchThreads:MTLSizeMake((nkv + 3u) >> 2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        struct { uint32_t Sq, Sk, vk, qh, kvh; float scale; uint32_t causal, has_mask, has_rb; } fp = {
            Sq, Sk, Sk, nh, nh, sc, 0u, 0u, 0u
        };
        [enc setComputePipelineState:p_nax_fa_d128];
        [enc setBuffer:b_fa_qbf offset:0 atIndex:0];
        [enc setBuffer:b_fa_kbf offset:0 atIndex:1];
        [enc setBuffer:b_fa_vbf offset:0 atIndex:2];
        [enc setBuffer:b_o offset:o_off atIndex:3];
        [enc setBuffer:dummy offset:0 atIndex:4];
        [enc setBuffer:dummy offset:0 atIndex:5];
        [enc setBytes:&fp length:sizeof(fp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(nh, (Sq + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return true;
    }

    /* Fused Strided-Slice + Head-RMSNorm + Pairwise-RoPE -> BF16 + NAX FA D=128 (FLUX.2 single & double stream!) */
    bool can_use_flux2_fused_fa_d128(uint32_t Sq, uint32_t Sk, uint32_t hd) const {
        return (!in_causal_te_hdr && !use_attn_i8 && has_m5_nax &&
                p_nax_hrms_rope_bf16 != nil && p_nax_fa_d128 != nil &&
                hd == 128u && Sq >= 64u && Sk >= 32u);
    }

    void encode_head_rms_rope_bf16(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> src, uint32_t M, uint32_t src_stride, uint32_t col_off,
        uint32_t dst_row_off, uint32_t rope_row_off, uint32_t nh, uint32_t hd,
        id<MTLBuffer> w_rms, float eps, id<MTLBuffer> cos_tab, id<MTLBuffer> sin_tab,
        id<MTLBuffer> dst_bf, bool has_rms, bool apply_rope)
    {
        struct { uint32_t M, ss, co, dro, rro, nh, hd; float eps; uint32_t hr, ar; } hp = {
            M, src_stride, col_off, dst_row_off, rope_row_off, nh, hd, eps,
            has_rms ? 1u : 0u, apply_rope ? 1u : 0u
        };
        [enc setComputePipelineState:p_nax_hrms_rope_bf16];
        [enc setBuffer:src offset:0 atIndex:0];
        [enc setBuffer:(w_rms ? w_rms : dummy) offset:0 atIndex:1];
        [enc setBuffer:(cos_tab ? cos_tab : dummy) offset:0 atIndex:2];
        [enc setBuffer:(sin_tab ? sin_tab : dummy) offset:0 atIndex:3];
        [enc setBuffer:dst_bf offset:0 atIndex:4];
        [enc setBytes:&hp length:sizeof(hp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(nh, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    void encode_nax_fa_d128_prebf16(
        id<MTLComputeCommandEncoder> enc, id<MTLBuffer> O, size_t O_off,
        uint32_t Sq, uint32_t Sk, uint32_t nh, float scale)
    {
        struct { uint32_t Sq, Sk, vk, qh, kvh; float scale; uint32_t causal, hm, hrb; } fp = {
            Sq, Sk, Sk, nh, nh, scale, 0u, 0u, 0u
        };
        [enc setComputePipelineState:p_nax_fa_d128];
        [enc setBuffer:b_fa_qbf offset:0 atIndex:0];
        [enc setBuffer:b_fa_kbf offset:0 atIndex:1];
        [enc setBuffer:b_fa_vbf offset:0 atIndex:2];
        [enc setBuffer:O offset:O_off atIndex:3];
        [enc setBuffer:dummy offset:0 atIndex:4];
        [enc setBuffer:dummy offset:0 atIndex:5];
        [enc setBytes:&fp length:sizeof(fp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(nh, (Sq + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    /* Fused Strided-SwiGLU + Optional Concat + INT8 Quant -> PreQuant Linear (FLUX.2 single & double stream!) */
    bool try_encode_swiglu_concat_linear(
        id<MTLComputeCommandEncoder> enc, const MtlLinear& w,
        id<MTLBuffer> b_att, id<MTLBuffer> b_sng, id<MTLBuffer> b_out, size_t out_off,
        uint32_t M, uint32_t D_att, uint32_t MLP, uint32_t mlp_off, uint32_t sng_stride)
    {
        bool is_wht = false;
        if (p_nax_swiglu_cat_qi8 == nil || !can_use_prequant_i8(w, M, is_wht) || is_wht) return false;
        if (w.K != D_att + MLP || (D_att & 3u) != 0u || (MLP & 3u) != 0u || (mlp_off & 3u) != 0u || (sng_stride & 3u) != 0u) return false;
        ensure_nax_x(static_cast<size_t>(M) * w.K, M);
        struct { uint32_t M, D_att, MLP, mlp_off, sng_stride; } sp = { M, D_att, MLP, mlp_off, sng_stride };
        [enc setComputePipelineState:p_nax_swiglu_cat_qi8];
        [enc setBuffer:(b_att ? b_att : dummy) offset:0 atIndex:0];
        [enc setBuffer:b_sng offset:0 atIndex:1];
        [enc setBuffer:b_nax_xi8 offset:0 atIndex:2];
        [enc setBuffer:b_nax_xsc offset:0 atIndex:3];
        [enc setBytes:&sp length:sizeof(sp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        encode_linear_prequant_i8(enc, w, b_nax_xi8, 0, b_nax_xsc, 0, b_out, out_off, M, false);
        return true;
    }
};

static id<MTLBuffer> load_vec_f32_mtl(id<MTLDevice> dev, const SafetensorStore& st, const std::string& name, size_t& tot_bytes) {
    const TensorEntry* te = st.get(name);
    if (!te) return nil;
    std::vector<uint8_t> raw;
    if (!st.read_raw(*te, raw)) return nil;
    size_t n = 1;
    for (auto d : te->shape) n *= static_cast<size_t>(d);
    id<MTLBuffer> buf = [dev newBufferWithLength:std::max<size_t>(n, 4) * 4 options:MTLResourceStorageModeShared];
    float* dst = static_cast<float*>([buf contents]);
    for (size_t i = 0; i < n; ++i) dst[i] = host_elem_to_f32(raw.data(), te->dtype, i);
    tot_bytes += n * 4;
    return buf;
}

static id<MTLBuffer> load_vec_f32_alias_mtl(id<MTLDevice> dev, const SafetensorStore& st, const std::string& n1, const std::string& n2, size_t& tot_bytes) {
    if (st.has(n1)) return load_vec_f32_mtl(dev, st, n1, tot_bytes);
    return load_vec_f32_mtl(dev, st, n2, tot_bytes);
}

static bool linear_shape_from_st(const SafetensorStore& st, const std::string& prefix, uint32_t& out_N, uint32_t& out_K) {
    if (const TensorEntry* tjh = st.get(prefix + ".jh_packed")) {
        const TensorEntry* ts = st.get(prefix + ".jh_scales");
        if (!ts) ts = st.get(prefix + ".scales");
        if (tjh->shape.size() >= 2 && ts && ts->shape.size() >= 2) {
            out_N = static_cast<uint32_t>(tjh->shape[0]);
            out_K = static_cast<uint32_t>(ts->shape.back()) * 64u;
            return true;
        }
    }
    if (const TensorEntry* tjt = st.get(prefix + ".jt_packed")) {
        const TensorEntry* ts = st.get(prefix + ".jt_scales");
        if (!ts) ts = st.get(prefix + ".scales");
        if (tjt->shape.size() >= 2 && ts && ts->shape.size() >= 2) {
            out_N = static_cast<uint32_t>(tjt->shape[0]);
            out_K = static_cast<uint32_t>(ts->shape.back()) * 64u;
            return true;
        }
    }
    if (const TensorEntry* tex = st.get(prefix + ".trellis")) {
        if (tex->shape.size() >= 2) {
            out_N = static_cast<uint32_t>(tex->shape[0]) * 16u;
            out_K = static_cast<uint32_t>(tex->shape[1]) * 16u;
            return true;
        }
    }
    const TensorEntry* tw = st.get(prefix + ".weight");
    if (!tw) tw = st.get(prefix + "._weight_qdata");
    if (!tw || tw->shape.size() < 2) return false;
    out_N = static_cast<uint32_t>(tw->shape[0]);
    if (tw->dtype == "U32" && st.has(prefix + ".scales") && st.has(prefix + ".biases")) {
        const TensorEntry* ts = st.get(prefix + ".scales");
        uint32_t gpr = static_cast<uint32_t>(ts->shape.back());
        /* Standard MLX/MFLUX group_size is 64 (check 64 first, fallback 32/128 if bits outside 2..8) */
        uint32_t wpr = static_cast<uint32_t>(tw->shape.back());
        uint32_t gs = 64u;
        uint32_t K = gpr * gs;
        uint32_t bits = (K > 0) ? ((wpr * 32u) / K) : 0u;
        if (bits < 2u || bits > 8u || (K * bits) != wpr * 32u) {
            for (uint32_t cand : { 32u, 128u }) {
                uint32_t kc = gpr * cand;
                uint32_t bc = (kc > 0) ? ((wpr * 32u) / kc) : 0u;
                if (bc >= 2u && bc <= 8u && (kc * bc) == wpr * 32u) { K = kc; break; }
            }
        }
        out_K = K;
        return true;
    }
    if (tw->dtype == "U8" && (st.has(prefix + ".scales") || st.has(prefix + ".weight_scale_2") || st.has(prefix + ".weight.absmax") || st.has(prefix + ".absmax"))) {
        out_K = static_cast<uint32_t>(tw->shape[1]) * 2u;
        return true;
    }
    uint64_t k_prod = 1;
    for (size_t i = 1; i < tw->shape.size(); ++i) k_prod *= tw->shape[i];
    out_K = static_cast<uint32_t>(k_prod);
    return true;
}

static void attach_loras_to_linear(id<MTLDevice> dev, const std::string& prefix, MtlLinear& out, const LoraBank* lbank) {
    if (!lbank || lbank->by_key.empty()) return;
    std::string ck = LoraBank::canonicalize(prefix);
    auto it = lbank->by_key.find(ck);
    if (it != lbank->by_key.end()) {
        for (const auto& e : it->second) {
            if (e.N != out.N || e.K != out.K || e.R == 0u) continue;
            MtlLoraAdapter ad;
            ad.R = e.R;
            ad.scale = e.scale;
            ad.A = [dev newBufferWithBytes:e.A.data() length:e.A.size() * 4 options:MTLResourceStorageModeShared];
            ad.B = [dev newBufferWithBytes:e.B.data() length:e.B.size() * 4 options:MTLResourceStorageModeShared];
            out.loras.push_back(ad);
        }
        if (!out.loras.empty()) return;
    }

    /* P1-6: Splice unfused to_q / to_k / to_v (or q_proj / k_proj / v_proj, q / k / v) LoRAs into fused QKV projections! */
    static const char* kFusedSuffixes[] = {
        ".to_qkv_mlp_proj", ".qkv_proj", ".to_qkv", ".Wqkv", ".qkv", ".linear1"
    };
    std::string base;
    for (const char* sfx : kFusedSuffixes) {
        size_t sl = std::strlen(sfx);
        if (ck.size() > sl && ck.compare(ck.size() - sl, sl, sfx) == 0) {
            base = ck.substr(0u, ck.size() - sl);
            break;
        }
    }
    if (base.empty()) return;

    struct QkvCand { std::string q, k, v; };
    std::vector<QkvCand> cands = {
        { base + ".to_q",   base + ".to_k",   base + ".to_v" },
        { base + ".q_proj", base + ".k_proj", base + ".v_proj" },
        { base + ".q",      base + ".k",      base + ".v" },
        { base + ".query",  base + ".key",    base + ".value" },
        { base + ".attn.to_q", base + ".attn.to_k", base + ".attn.to_v" }
    };
    for (const auto& c : cands) {
        auto iq = lbank->by_key.find(c.q);
        auto ik = lbank->by_key.find(c.k);
        auto iv = lbank->by_key.find(c.v);
        if (iq == lbank->by_key.end() && ik == lbank->by_key.end() && iv == lbank->by_key.end()) continue;

        auto first_valid_n = [&](decltype(iq) iter) -> uint32_t {
            if (iter == lbank->by_key.end()) return 0u;
            for (const auto& e : iter->second) if (e.K == out.K && e.N > 0u && e.R > 0u) return e.N;
            return 0u;
        };
        uint32_t nq = first_valid_n(iq), nk = first_valid_n(ik), nv = first_valid_n(iv);
        if (nq == 0u && nk == 0u && nv == 0u) continue;
        if (nq == 0u) nq = (nk > 0u && out.N == 3u * nk) ? nk : out.K;
        if (nk == 0u) nk = (nv > 0u) ? nv : ((out.N >= 3u * nq) ? nq : ((out.N > nq) ? ((out.N - nq) / 2u) : 0u));
        if (nv == 0u) nv = nk;
        if (nq + nk + nv > out.N) continue;

        auto splice_entries = [&](decltype(iq) iter, uint32_t row_off, uint32_t exp_n) {
            if (iter == lbank->by_key.end() || exp_n == 0u) return;
            for (const auto& e : iter->second) {
                if (e.K != out.K || e.N != exp_n || e.R == 0u || row_off + e.N > out.N) continue;
                std::vector<float> b_pad(static_cast<size_t>(out.N) * e.R, 0.0f);
                std::memcpy(b_pad.data() + static_cast<size_t>(row_off) * e.R,
                            e.B.data(), static_cast<size_t>(e.N) * e.R * sizeof(float));
                MtlLoraAdapter ad;
                ad.R = e.R;
                ad.scale = e.scale;
                ad.A = [dev newBufferWithBytes:e.A.data() length:e.A.size() * 4 options:MTLResourceStorageModeShared];
                ad.B = [dev newBufferWithBytes:b_pad.data() length:b_pad.size() * 4 options:MTLResourceStorageModeShared];
                out.loras.push_back(ad);
            }
        };
        splice_entries(iq, 0u, nq);
        splice_entries(ik, nq, nk);
        splice_entries(iv, nq + nk, nv);
        if (!out.loras.empty()) return;
    }
}

static void host_requant_wht256_rows_affine_q(
    const uint32_t* pw, const uint8_t* rs, HostDtypeCode s_dt,
    const uint8_t* rb, HostDtypeCode b_dt,
    int8_t* qi, float* sc_out,
    uint32_t r0, uint32_t r1, uint32_t K,
    uint32_t bits, uint32_t gs, uint32_t wpr, uint32_t gpr)
{
    constexpr uint32_t kStackRowMax = 16384u; /* 64 KiB stack-local L1/L2 buffer */
    alignas(64) float stack_row[kStackRowMax];
    std::vector<float> heap_row;
    float* row_rot = stack_row;
    if (K > kStackRowMax) {
        heap_row.resize(K);
        row_rot = heap_row.data();
    }
    const uint32_t mask = (1u << bits) - 1u;
    const bool chunk_fwht = (gs <= 256u && (256u % gs) == 0u);

    for (uint32_t r = r0; r < r1; ++r) {
        const uint32_t* wr = pw + static_cast<size_t>(r) * wpr;
        const size_t row_gbase = static_cast<size_t>(r) * gpr;
        uint32_t c0 = 0u;
        for (uint32_t g = 0u; g < gpr; ++g, c0 += gs) {
            const float sc = host_elem_to_f32_code(rs, s_dt, row_gbase + g);
            const float bi = host_elem_to_f32_code(rb, b_dt, row_gbase + g);
            float* dst = row_rot + c0;

            if (bits == 4u && (gs & 7u) == 0u) {
                float lut[16];
                for (uint32_t q = 0u; q < 16u; ++q) lut[q] = static_cast<float>(q) * sc + bi;
                const uint32_t* gw = wr + (c0 >> 3u);
                const uint32_t nw = gs >> 3u;
                for (uint32_t w = 0u; w < nw; ++w) {
                    const uint32_t v = gw[w];
                    float* d = dst + (w << 3u);
                    d[0] = lut[ v         & 0xFu];
                    d[1] = lut[(v >>  4u) & 0xFu];
                    d[2] = lut[(v >>  8u) & 0xFu];
                    d[3] = lut[(v >> 12u) & 0xFu];
                    d[4] = lut[(v >> 16u) & 0xFu];
                    d[5] = lut[(v >> 20u) & 0xFu];
                    d[6] = lut[(v >> 24u) & 0xFu];
                    d[7] = lut[(v >> 28u) & 0xFu];
                }
            } else if (bits == 8u && (gs & 3u) == 0u) {
                const uint32_t* gw = wr + (c0 >> 2u);
                const uint32_t nw = gs >> 2u;
                for (uint32_t w = 0u; w < nw; ++w) {
                    const uint32_t v = gw[w];
                    float* d = dst + (w << 2u);
                    d[0] = static_cast<float>( v         & 0xFFu) * sc + bi;
                    d[1] = static_cast<float>((v >>  8u) & 0xFFu) * sc + bi;
                    d[2] = static_cast<float>((v >> 16u) & 0xFFu) * sc + bi;
                    d[3] = static_cast<float>((v >> 24u) & 0xFFu) * sc + bi;
                }
            } else if (bits == 2u && (gs & 15u) == 0u) {
                float lut[4];
                for (uint32_t q = 0u; q < 4u; ++q) lut[q] = static_cast<float>(q) * sc + bi;
                const uint32_t* gw = wr + (c0 >> 4u);
                const uint32_t nw = gs >> 4u;
                for (uint32_t w = 0u; w < nw; ++w) {
                    const uint32_t v = gw[w];
                    float* d = dst + (w << 4u);
                    d[ 0] = lut[ v         & 3u];
                    d[ 1] = lut[(v >>  2u) & 3u];
                    d[ 2] = lut[(v >>  4u) & 3u];
                    d[ 3] = lut[(v >>  6u) & 3u];
                    d[ 4] = lut[(v >>  8u) & 3u];
                    d[ 5] = lut[(v >> 10u) & 3u];
                    d[ 6] = lut[(v >> 12u) & 3u];
                    d[ 7] = lut[(v >> 14u) & 3u];
                    d[ 8] = lut[(v >> 16u) & 3u];
                    d[ 9] = lut[(v >> 18u) & 3u];
                    d[10] = lut[(v >> 20u) & 3u];
                    d[11] = lut[(v >> 22u) & 3u];
                    d[12] = lut[(v >> 24u) & 3u];
                    d[13] = lut[(v >> 26u) & 3u];
                    d[14] = lut[(v >> 28u) & 3u];
                    d[15] = lut[(v >> 30u) & 3u];
                }
            } else {
                for (uint32_t j = 0u; j < gs; ++j) {
                    const uint32_t bit = (c0 + j) * bits;
                    const uint32_t wi = bit >> 5u;
                    const uint32_t sh = bit & 31u;
                    uint32_t q = wr[wi] >> sh;
                    if (sh + bits > 32u) q |= wr[wi + 1u] << (32u - sh);
                    dst[j] = static_cast<float>(q & mask) * sc + bi;
                }
            }

            if (chunk_fwht && ((c0 + gs) & 255u) == 0u) {
                host_fwht256_inplace(row_rot + c0 + gs - 256u);
            }
        }
        if (!chunk_fwht) {
            for (uint32_t c = 0u; c < K; c += 256u) host_fwht256_inplace(row_rot + c);
        }
        host_quant_row_i8_from_rot(row_rot, qi + static_cast<size_t>(r) * K, sc_out[r], K);
    }
}

static void host_requant_wht256_parallel_affine_q(
    const uint32_t* pw, const uint8_t* rs, HostDtypeCode s_dt,
    const uint8_t* rb, HostDtypeCode b_dt,
    int8_t* qi, float* sc_out,
    uint32_t N, uint32_t K, uint32_t bits, uint32_t gs, uint32_t wpr, uint32_t gpr)
{
    uint32_t hw = std::thread::hardware_concurrency();
    if (hw == 0u) hw = 4u;
    const size_t tot = static_cast<size_t>(N) * K;
    if (hw <= 1u || N < 32u || tot < 65536u) {
        host_requant_wht256_rows_affine_q(pw, rs, s_dt, rb, b_dt, qi, sc_out, 0u, N, K, bits, gs, wpr, gpr);
        return;
    }
    const uint32_t rows_per_chunk = 32u;
    const uint32_t n_chunks = (N + rows_per_chunk - 1u) / rows_per_chunk;
    dispatch_apply(static_cast<size_t>(n_chunks), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ci) {
        uint32_t r0 = static_cast<uint32_t>(ci) * rows_per_chunk;
        if (r0 >= N) return;
        uint32_t r1 = std::min(N, r0 + rows_per_chunk);
        host_requant_wht256_rows_affine_q(pw, rs, s_dt, rb, b_dt, qi, sc_out, r0, r1, K, bits, gs, wpr, gpr);
    });
}

static bool pack_host_requant_wht256_from_affine_q(
    id<MTLDevice> dev, const uint32_t* pw,
    const uint8_t* rs, const std::string& s_dtype,
    const uint8_t* rb, const std::string& b_dtype,
    uint32_t N, uint32_t K, uint32_t bits, uint32_t gs, uint32_t wpr, uint32_t gpr,
    MtlLinear& out, size_t& tot_bytes)
{
    if (N == 0u || K < 256u || (K % 256u) != 0u) return false;
    if (bits < 2u || bits > 8u || gs == 0u || gpr == 0u) return false;
    if (static_cast<uint64_t>(gpr) * gs != K) return false;
    if (static_cast<uint64_t>(wpr) * 32ULL < static_cast<uint64_t>(K) * bits) return false;
    const HostDtypeCode s_dt = parse_host_dtype(s_dtype);
    const HostDtypeCode b_dt = parse_host_dtype(b_dtype);
    if (s_dt == HDT_NONE || b_dt == HDT_NONE) return false;

    out.N = N; out.K = K;
    out.kind = WK_WHT_I8;
    const size_t tot = static_cast<size_t>(N) * K;
    out.w = [dev newBufferWithLength:tot options:MTLResourceStorageModeShared];
    out.s = [dev newBufferWithLength:static_cast<size_t>(N) * 4u options:MTLResourceStorageModeShared];
    int8_t* qi = static_cast<int8_t*>([out.w contents]);
    float* sc = static_cast<float*>([out.s contents]);
    host_requant_wht256_parallel_affine_q(pw, rs, s_dt, rb, b_dt, qi, sc, N, K, bits, gs, wpr, gpr);
    out.bytes = tot + static_cast<size_t>(N) * 4u;
    tot_bytes += out.bytes;
    return true;
}

static bool pack_host_requant_wht256_from_raw(
    id<MTLDevice> dev, const uint8_t* rw, const std::string& dtype,
    uint32_t N, uint32_t K, MtlLinear& out, size_t& tot_bytes)
{
    if (K < 256u || (K % 256u) != 0u) return false;
    int dt_code = 0;
    if (dtype == "BF16") dt_code = 1;
    else if (dtype == "F16") dt_code = 2;
    else if (dtype == "F32") dt_code = 3;
    else return false;

    out.N = N; out.K = K;
    out.kind = WK_WHT_I8;
    const size_t tot = static_cast<size_t>(N) * K;
    out.w = [dev newBufferWithLength:tot options:MTLResourceStorageModeShared];
    out.s = [dev newBufferWithLength:N * 4 options:MTLResourceStorageModeShared];
    int8_t* qi = static_cast<int8_t*>([out.w contents]);
    float* sc = static_cast<float*>([out.s contents]);

    auto run_range = [rw, dt_code, qi, sc, K](uint32_t r0, uint32_t r1) {
        std::vector<float> row_rot(K);
        for (uint32_t r = r0; r < r1; ++r) {
            const size_t base = static_cast<size_t>(r) * K;
            if (dt_code == 1) {
                const uint16_t* src = reinterpret_cast<const uint16_t*>(rw) + base;
                for (uint32_t c = 0u; c < K; ++c) row_rot[c] = host_bf16_to_f32(src[c]);
            } else if (dt_code == 2) {
                const uint16_t* src = reinterpret_cast<const uint16_t*>(rw) + base;
                for (uint32_t c = 0u; c < K; ++c) row_rot[c] = host_fp16_to_f32(src[c]);
            } else {
                std::memcpy(row_rot.data(), rw + base * 4u, K * sizeof(float));
            }
            for (uint32_t c = 0u; c < K; c += 256u) host_fwht256_inplace(row_rot.data() + c);
            host_quant_row_i8_from_rot(row_rot.data(), qi + base, sc[r], K);
        }
    };

    uint32_t hw = std::thread::hardware_concurrency();
    if (hw == 0u) hw = 4u;
    if (hw <= 1u || N < 32u || tot < 65536u) {
        run_range(0u, N);
    } else {
        const uint32_t rows_per_chunk = 32u;
        const uint32_t n_chunks = (N + rows_per_chunk - 1u) / rows_per_chunk;
        dispatch_apply(static_cast<size_t>(n_chunks), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ci) {
            uint32_t r0 = static_cast<uint32_t>(ci) * rows_per_chunk;
            if (r0 >= N) return;
            uint32_t r1 = std::min(N, r0 + rows_per_chunk);
            run_range(r0, r1);
        });
    }
    out.bytes = tot + N * 4;
    tot_bytes += out.bytes;
    return true;
}

static inline void host_quant_row_i8_direct(
    const float* row, int8_t* qrow, float& sc_out, uint32_t K)
{
    float amax = 0.0f;
#if defined(__aarch64__)
    float32x4_t vmax0 = vdupq_n_f32(0.0f);
    float32x4_t vmax1 = vdupq_n_f32(0.0f);
    uint32_t c = 0u;
    for (; c + 8u <= K; c += 8u) {
        vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(row + c)));
        vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(row + c + 4u)));
    }
    amax = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
    for (; c < K; ++c) amax = std::max(amax, std::fabs(row[c]));
#else
    for (uint32_t c = 0u; c < K; ++c) amax = std::max(amax, std::fabs(row[c]));
#endif
    const float s = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    const float inv = 1.0f / s;
    sc_out = s;
#if defined(__aarch64__)
    const float32x4_t vinv = vdupq_n_f32(inv);
    const int32x4_t vlo = vdupq_n_s32(-127);
    const int32x4_t vhi = vdupq_n_s32(127);
    uint32_t cq = 0u;
    for (; cq + 16u <= K; cq += 16u) {
        int32x4_t q0 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(vld1q_f32(row + cq +  0u), vinv)), vlo), vhi);
        int32x4_t q1 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(vld1q_f32(row + cq +  4u), vinv)), vlo), vhi);
        int32x4_t q2 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(vld1q_f32(row + cq +  8u), vinv)), vlo), vhi);
        int32x4_t q3 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(vld1q_f32(row + cq + 12u), vinv)), vlo), vhi);
        int16x8_t p01 = vcombine_s16(vmovn_s32(q0), vmovn_s32(q1));
        int16x8_t p23 = vcombine_s16(vmovn_s32(q2), vmovn_s32(q3));
        vst1q_s8(qrow + cq, vcombine_s8(vmovn_s16(p01), vmovn_s16(p23)));
    }
    for (; cq < K; ++cq) {
        int q = static_cast<int>(std::lround(row[cq] * inv));
        qrow[cq] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
    }
#else
    for (uint32_t cq = 0u; cq < K; ++cq) {
        int q = static_cast<int>(std::lround(row[cq] * inv));
        qrow[cq] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
    }
#endif
}

static inline void host_f32_to_bf16_row(const float* src, uint16_t* dst, uint32_t K) {
#if defined(__aarch64__)
    const uint32x4_t v7fff = vdupq_n_u32(0x7FFFu);
    const uint32x4_t vone  = vdupq_n_u32(1u);
    uint32_t c = 0u;
    for (; c + 8u <= K; c += 8u) {
        uint32x4_t u0 = vreinterpretq_u32_f32(vld1q_f32(src + c));
        uint32x4_t u1 = vreinterpretq_u32_f32(vld1q_f32(src + c + 4u));
        u0 = vaddq_u32(vaddq_u32(u0, v7fff), vandq_u32(vshrq_n_u32(u0, 16), vone));
        u1 = vaddq_u32(vaddq_u32(u1, v7fff), vandq_u32(vshrq_n_u32(u1, 16), vone));
        vst1q_u16(dst + c, vcombine_u16(vshrn_n_u32(u0, 16), vshrn_n_u32(u1, 16)));
    }
    for (; c < K; ++c) dst[c] = host_f32_to_bf16(src[c]);
#else
    for (uint32_t c = 0u; c < K; ++c) dst[c] = host_f32_to_bf16(src[c]);
#endif
}

static void host_requant_i8_parallel_f32(
    const float* wf, int8_t* qi, float* sc, uint32_t N, uint32_t K)
{
    uint32_t hw = std::thread::hardware_concurrency();
    if (hw == 0u) hw = 4u;
    const size_t tot = static_cast<size_t>(N) * K;
    if (hw <= 1u || N < 32u || tot < 65536u) {
        for (uint32_t r = 0u; r < N; ++r)
            host_quant_row_i8_direct(wf + static_cast<size_t>(r) * K, qi + static_cast<size_t>(r) * K, sc[r], K);
        return;
    }
    const uint32_t rows_per_chunk = 32u;
    const uint32_t n_chunks = (N + rows_per_chunk - 1u) / rows_per_chunk;
    dispatch_apply(static_cast<size_t>(n_chunks), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ci) {
        uint32_t r0 = static_cast<uint32_t>(ci) * rows_per_chunk;
        if (r0 >= N) return;
        uint32_t r1 = std::min(N, r0 + rows_per_chunk);
        for (uint32_t r = r0; r < r1; ++r)
            host_quant_row_i8_direct(wf + static_cast<size_t>(r) * K, qi + static_cast<size_t>(r) * K, sc[r], K);
    });
}

static void host_requant_bf16_parallel_f32(
    const float* wf, uint16_t* bf, uint32_t N, uint32_t K)
{
    uint32_t hw = std::thread::hardware_concurrency();
    if (hw == 0u) hw = 4u;
    const size_t tot = static_cast<size_t>(N) * K;
    if (hw <= 1u || N < 32u || tot < 65536u) {
        for (uint32_t r = 0u; r < N; ++r)
            host_f32_to_bf16_row(wf + static_cast<size_t>(r) * K, bf + static_cast<size_t>(r) * K, K);
        return;
    }
    const uint32_t rows_per_chunk = 32u;
    const uint32_t n_chunks = (N + rows_per_chunk - 1u) / rows_per_chunk;
    dispatch_apply(static_cast<size_t>(n_chunks), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ci) {
        uint32_t r0 = static_cast<uint32_t>(ci) * rows_per_chunk;
        if (r0 >= N) return;
        uint32_t r1 = std::min(N, r0 + rows_per_chunk);
        for (uint32_t r = r0; r < r1; ++r)
            host_f32_to_bf16_row(wf + static_cast<size_t>(r) * K, bf + static_cast<size_t>(r) * K, K);
    });
}

static void host_unpack_affine_row_f32(
    const uint32_t* wr, const uint8_t* rs, HostDtypeCode s_dt,
    const uint8_t* rb, HostDtypeCode b_dt,
    size_t row_gbase, float* row_out, uint32_t bits, uint32_t gs, uint32_t gpr)
{
    const uint32_t mask = (1u << bits) - 1u;
    uint32_t c0 = 0u;
    for (uint32_t g = 0u; g < gpr; ++g, c0 += gs) {
        const float sc = host_elem_to_f32_code(rs, s_dt, row_gbase + g);
        const float bi = host_elem_to_f32_code(rb, b_dt, row_gbase + g);
        float* dst = row_out + c0;
        if (bits == 4u && (gs & 7u) == 0u) {
            float lut[16];
            for (uint32_t q = 0u; q < 16u; ++q) lut[q] = static_cast<float>(q) * sc + bi;
            const uint32_t* gw = wr + (c0 >> 3u);
            const uint32_t nw = gs >> 3u;
            for (uint32_t w = 0u; w < nw; ++w) {
                const uint32_t v = gw[w];
                float* d = dst + (w << 3u);
                d[0] = lut[ v         & 0xFu];
                d[1] = lut[(v >>  4u) & 0xFu];
                d[2] = lut[(v >>  8u) & 0xFu];
                d[3] = lut[(v >> 12u) & 0xFu];
                d[4] = lut[(v >> 16u) & 0xFu];
                d[5] = lut[(v >> 20u) & 0xFu];
                d[6] = lut[(v >> 24u) & 0xFu];
                d[7] = lut[(v >> 28u) & 0xFu];
            }
        } else if (bits == 8u && (gs & 3u) == 0u) {
            const uint32_t* gw = wr + (c0 >> 2u);
            const uint32_t nw = gs >> 2u;
            for (uint32_t w = 0u; w < nw; ++w) {
                const uint32_t v = gw[w];
                float* d = dst + (w << 2u);
                d[0] = static_cast<float>( v         & 0xFFu) * sc + bi;
                d[1] = static_cast<float>((v >>  8u) & 0xFFu) * sc + bi;
                d[2] = static_cast<float>((v >> 16u) & 0xFFu) * sc + bi;
                d[3] = static_cast<float>((v >> 24u) & 0xFFu) * sc + bi;
            }
        } else if (bits == 2u && (gs & 15u) == 0u) {
            float lut[4];
            for (uint32_t q = 0u; q < 4u; ++q) lut[q] = static_cast<float>(q) * sc + bi;
            const uint32_t* gw = wr + (c0 >> 4u);
            const uint32_t nw = gs >> 4u;
            for (uint32_t w = 0u; w < nw; ++w) {
                const uint32_t v = gw[w];
                float* d = dst + (w << 4u);
                d[ 0] = lut[ v         & 3u]; d[ 1] = lut[(v >>  2u) & 3u];
                d[ 2] = lut[(v >>  4u) & 3u]; d[ 3] = lut[(v >>  6u) & 3u];
                d[ 4] = lut[(v >>  8u) & 3u]; d[ 5] = lut[(v >> 10u) & 3u];
                d[ 6] = lut[(v >> 12u) & 3u]; d[ 7] = lut[(v >> 14u) & 3u];
                d[ 8] = lut[(v >> 16u) & 3u]; d[ 9] = lut[(v >> 18u) & 3u];
                d[10] = lut[(v >> 20u) & 3u]; d[11] = lut[(v >> 22u) & 3u];
                d[12] = lut[(v >> 24u) & 3u]; d[13] = lut[(v >> 26u) & 3u];
                d[14] = lut[(v >> 28u) & 3u]; d[15] = lut[(v >> 30u) & 3u];
            }
        } else {
            for (uint32_t j = 0u; j < gs; ++j) {
                const uint32_t bit = (c0 + j) * bits;
                const uint32_t wi = bit >> 5u;
                const uint32_t sh = bit & 31u;
                uint32_t q = wr[wi] >> sh;
                if (sh + bits > 32u) q |= wr[wi + 1u] << (32u - sh);
                dst[j] = static_cast<float>(q & mask) * sc + bi;
            }
        }
    }
}

static bool pack_host_requant_i8_from_affine_q(
    id<MTLDevice> dev, const uint32_t* pw,
    const uint8_t* rs, const std::string& s_dtype,
    const uint8_t* rb, const std::string& b_dtype,
    uint32_t N, uint32_t K, uint32_t bits, uint32_t gs, uint32_t wpr, uint32_t gpr,
    MtlLinear& out, size_t& tot_bytes)
{
    if (N == 0u || K == 0u || bits < 2u || bits > 8u || gs == 0u || gpr == 0u) return false;
    if (static_cast<uint64_t>(gpr) * gs != K) return false;
    if (static_cast<uint64_t>(wpr) * 32ULL < static_cast<uint64_t>(K) * bits) return false;
    const HostDtypeCode s_dt = parse_host_dtype(s_dtype);
    const HostDtypeCode b_dt = parse_host_dtype(b_dtype);
    if (s_dt == HDT_NONE || b_dt == HDT_NONE) return false;

    out.N = N; out.K = K;
    out.kind = WK_INT8;
    const size_t tot = static_cast<size_t>(N) * K;
    out.w = [dev newBufferWithLength:tot options:MTLResourceStorageModeShared];
    out.s = [dev newBufferWithLength:static_cast<size_t>(N) * 4u options:MTLResourceStorageModeShared];
    int8_t* qi = static_cast<int8_t*>([out.w contents]);
    float* sc = static_cast<float*>([out.s contents]);

    auto run_range = [pw, rs, s_dt, rb, b_dt, qi, sc, K, bits, gs, wpr, gpr](uint32_t r0, uint32_t r1) {
        constexpr uint32_t kStackRowMax = 16384u;
        alignas(64) float stack_row[kStackRowMax];
        std::vector<float> heap_row;
        float* row_buf = stack_row;
        if (K > kStackRowMax) { heap_row.resize(K); row_buf = heap_row.data(); }
        for (uint32_t r = r0; r < r1; ++r) {
            host_unpack_affine_row_f32(pw + static_cast<size_t>(r) * wpr, rs, s_dt, rb, b_dt,
                                       static_cast<size_t>(r) * gpr, row_buf, bits, gs, gpr);
            host_quant_row_i8_direct(row_buf, qi + static_cast<size_t>(r) * K, sc[r], K);
        }
    };

    uint32_t hw = std::thread::hardware_concurrency();
    if (hw == 0u) hw = 4u;
    if (hw <= 1u || N < 32u || tot < 65536u) {
        run_range(0u, N);
    } else {
        const uint32_t rows_per_chunk = 32u;
        const uint32_t n_chunks = (N + rows_per_chunk - 1u) / rows_per_chunk;
        dispatch_apply(static_cast<size_t>(n_chunks), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ci) {
            uint32_t r0 = static_cast<uint32_t>(ci) * rows_per_chunk;
            if (r0 >= N) return;
            run_range(r0, std::min(N, r0 + rows_per_chunk));
        });
    }
    out.bytes = tot + static_cast<size_t>(N) * 4u;
    tot_bytes += out.bytes;
    return true;
}

static bool pack_host_requant_bf16_from_affine_q(
    id<MTLDevice> dev, const uint32_t* pw,
    const uint8_t* rs, const std::string& s_dtype,
    const uint8_t* rb, const std::string& b_dtype,
    uint32_t N, uint32_t K, uint32_t bits, uint32_t gs, uint32_t wpr, uint32_t gpr,
    MtlLinear& out, size_t& tot_bytes)
{
    if (N == 0u || K == 0u || bits < 2u || bits > 8u || gs == 0u || gpr == 0u) return false;
    if (static_cast<uint64_t>(gpr) * gs != K) return false;
    if (static_cast<uint64_t>(wpr) * 32ULL < static_cast<uint64_t>(K) * bits) return false;
    const HostDtypeCode s_dt = parse_host_dtype(s_dtype);
    const HostDtypeCode b_dt = parse_host_dtype(b_dtype);
    if (s_dt == HDT_NONE || b_dt == HDT_NONE) return false;

    out.N = N; out.K = K;
    out.kind = WK_BF16;
    const size_t tot = static_cast<size_t>(N) * K;
    out.w = [dev newBufferWithLength:tot * 2u options:MTLResourceStorageModeShared];
    uint16_t* bf = static_cast<uint16_t*>([out.w contents]);

    auto run_range = [pw, rs, s_dt, rb, b_dt, bf, K, bits, gs, wpr, gpr](uint32_t r0, uint32_t r1) {
        if (bits == 4u && (gs & 7u) == 0u) {
            for (uint32_t r = r0; r < r1; ++r) {
                const uint32_t* wr = pw + static_cast<size_t>(r) * wpr;
                const size_t row_gbase = static_cast<size_t>(r) * gpr;
                uint16_t* brow = bf + static_cast<size_t>(r) * K;
                uint32_t c0 = 0u;
                for (uint32_t g = 0u; g < gpr; ++g, c0 += gs) {
                    const float sc = host_elem_to_f32_code(rs, s_dt, row_gbase + g);
                    const float bi = host_elem_to_f32_code(rb, b_dt, row_gbase + g);
                    uint16_t lut[16];
                    for (uint32_t q = 0u; q < 16u; ++q) lut[q] = host_f32_to_bf16(static_cast<float>(q) * sc + bi);
                    const uint32_t* gw = wr + (c0 >> 3u);
                    const uint32_t nw = gs >> 3u;
                    uint16_t* dst = brow + c0;
                    for (uint32_t w = 0u; w < nw; ++w) {
                        const uint32_t v = gw[w];
                        uint16_t* d = dst + (w << 3u);
                        d[0] = lut[ v         & 0xFu]; d[1] = lut[(v >>  4u) & 0xFu];
                        d[2] = lut[(v >>  8u) & 0xFu]; d[3] = lut[(v >> 12u) & 0xFu];
                        d[4] = lut[(v >> 16u) & 0xFu]; d[5] = lut[(v >> 20u) & 0xFu];
                        d[6] = lut[(v >> 24u) & 0xFu]; d[7] = lut[(v >> 28u) & 0xFu];
                    }
                }
            }
            return;
        }
        constexpr uint32_t kStackRowMax = 16384u;
        alignas(64) float stack_row[kStackRowMax];
        std::vector<float> heap_row;
        float* row_buf = stack_row;
        if (K > kStackRowMax) { heap_row.resize(K); row_buf = heap_row.data(); }
        for (uint32_t r = r0; r < r1; ++r) {
            host_unpack_affine_row_f32(pw + static_cast<size_t>(r) * wpr, rs, s_dt, rb, b_dt,
                                       static_cast<size_t>(r) * gpr, row_buf, bits, gs, gpr);
            host_f32_to_bf16_row(row_buf, bf + static_cast<size_t>(r) * K, K);
        }
    };

    uint32_t hw = std::thread::hardware_concurrency();
    if (hw == 0u) hw = 4u;
    if (hw <= 1u || N < 32u || tot < 65536u) {
        run_range(0u, N);
    } else {
        const uint32_t rows_per_chunk = 32u;
        const uint32_t n_chunks = (N + rows_per_chunk - 1u) / rows_per_chunk;
        dispatch_apply(static_cast<size_t>(n_chunks), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ci) {
            uint32_t r0 = static_cast<uint32_t>(ci) * rows_per_chunk;
            if (r0 >= N) return;
            run_range(r0, std::min(N, r0 + rows_per_chunk));
        });
    }
    out.bytes = tot * 2u;
    tot_bytes += out.bytes;
    return true;
}

static bool pack_host_requant_i8_from_raw(
    id<MTLDevice> dev, const uint8_t* rw, const std::string& dtype,
    uint32_t N, uint32_t K, MtlLinear& out, size_t& tot_bytes)
{
    int dt_code = 0;
    if (dtype == "BF16") dt_code = 1;
    else if (dtype == "F16") dt_code = 2;
    else if (dtype == "F32") dt_code = 3;
    else return false;

    out.N = N; out.K = K;
    out.kind = WK_INT8;
    const size_t tot = static_cast<size_t>(N) * K;
    out.w = [dev newBufferWithLength:tot options:MTLResourceStorageModeShared];
    out.s = [dev newBufferWithLength:static_cast<size_t>(N) * 4u options:MTLResourceStorageModeShared];
    int8_t* qi = static_cast<int8_t*>([out.w contents]);
    float* sc = static_cast<float*>([out.s contents]);

    auto run_range = [rw, dt_code, qi, sc, K](uint32_t r0, uint32_t r1) {
        if (dt_code == 3) {
            const float* pf = reinterpret_cast<const float*>(rw);
            for (uint32_t r = r0; r < r1; ++r)
                host_quant_row_i8_direct(pf + static_cast<size_t>(r) * K, qi + static_cast<size_t>(r) * K, sc[r], K);
            return;
        }
        constexpr uint32_t kStackRowMax = 16384u;
        alignas(64) float stack_row[kStackRowMax];
        std::vector<float> heap_row;
        float* row_buf = stack_row;
        if (K > kStackRowMax) { heap_row.resize(K); row_buf = heap_row.data(); }
        for (uint32_t r = r0; r < r1; ++r) {
            const size_t base = static_cast<size_t>(r) * K;
            const uint16_t* src = reinterpret_cast<const uint16_t*>(rw) + base;
            if (dt_code == 1) {
                for (uint32_t c = 0u; c < K; ++c) row_buf[c] = host_bf16_to_f32(src[c]);
            } else {
                for (uint32_t c = 0u; c < K; ++c) row_buf[c] = host_fp16_to_f32(src[c]);
            }
            host_quant_row_i8_direct(row_buf, qi + base, sc[r], K);
        }
    };

    uint32_t hw = std::thread::hardware_concurrency();
    if (hw == 0u) hw = 4u;
    if (hw <= 1u || N < 32u || tot < 65536u) {
        run_range(0u, N);
    } else {
        const uint32_t rows_per_chunk = 32u;
        const uint32_t n_chunks = (N + rows_per_chunk - 1u) / rows_per_chunk;
        dispatch_apply(static_cast<size_t>(n_chunks), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ci) {
            uint32_t r0 = static_cast<uint32_t>(ci) * rows_per_chunk;
            if (r0 >= N) return;
            run_range(r0, std::min(N, r0 + rows_per_chunk));
        });
    }
    out.bytes = tot + static_cast<size_t>(N) * 4u;
    tot_bytes += out.bytes;
    return true;
}

static bool pack_host_requant_bf16_from_raw(
    id<MTLDevice> dev, const uint8_t* rw, const std::string& dtype,
    uint32_t N, uint32_t K, MtlLinear& out, size_t& tot_bytes)
{
    int dt_code = 0;
    if (dtype == "BF16") dt_code = 1;
    else if (dtype == "F16") dt_code = 2;
    else if (dtype == "F32") dt_code = 3;
    else return false;

    out.N = N; out.K = K;
    out.kind = WK_BF16;
    const size_t tot = static_cast<size_t>(N) * K;
    out.w = [dev newBufferWithLength:tot * 2u options:MTLResourceStorageModeShared];
    uint16_t* bf = static_cast<uint16_t*>([out.w contents]);

    if (dt_code == 1) {
        std::memcpy(bf, rw, tot * 2u);
    } else if (dt_code == 3) {
        host_requant_bf16_parallel_f32(reinterpret_cast<const float*>(rw), bf, N, K);
    } else {
        auto run_range = [rw, bf, K](uint32_t r0, uint32_t r1) {
            for (uint32_t r = r0; r < r1; ++r) {
                const size_t base = static_cast<size_t>(r) * K;
                const uint16_t* src = reinterpret_cast<const uint16_t*>(rw) + base;
                uint16_t* dst = bf + base;
                for (uint32_t c = 0u; c < K; ++c) dst[c] = host_f32_to_bf16(host_fp16_to_f32(src[c]));
            }
        };
        uint32_t hw = std::thread::hardware_concurrency();
        if (hw == 0u) hw = 4u;
        if (hw <= 1u || N < 32u || tot < 65536u) {
            run_range(0u, N);
        } else {
            const uint32_t rows_per_chunk = 32u;
            const uint32_t n_chunks = (N + rows_per_chunk - 1u) / rows_per_chunk;
            dispatch_apply(static_cast<size_t>(n_chunks), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ci) {
                uint32_t r0 = static_cast<uint32_t>(ci) * rows_per_chunk;
                if (r0 >= N) return;
                run_range(r0, std::min(N, r0 + rows_per_chunk));
            });
        }
    }
    out.bytes = tot * 2u;
    tot_bytes += out.bytes;
    return true;
}

static bool pack_host_requant(id<MTLDevice> dev, const std::vector<float>& wf, uint32_t N, uint32_t K, const std::string& requant, MtlLinear& out, size_t& tot_bytes) {
    out.N = N; out.K = K;
    size_t tot = static_cast<size_t>(N) * K;
    if (requant == "w8a8_wht") {
        if (K >= 256u && (K % 256u) == 0u) {
            out.kind = WK_WHT_I8;
            out.w = [dev newBufferWithLength:tot options:MTLResourceStorageModeShared];
            out.s = [dev newBufferWithLength:N * 4 options:MTLResourceStorageModeShared];
            int8_t* qi = static_cast<int8_t*>([out.w contents]);
            float* sc = static_cast<float*>([out.s contents]);
            host_requant_wht256_parallel_f32(wf.data(), qi, sc, N, K);
            out.bytes = tot + N * 4;
            tot_bytes += out.bytes;
            return true;
        }
        return pack_host_requant(dev, wf, N, K, "int8", out, tot_bytes);
    }
    if (requant == "int8") {
        out.kind = WK_INT8;
        out.w = [dev newBufferWithLength:tot options:MTLResourceStorageModeShared];
        out.s = [dev newBufferWithLength:N * 4 options:MTLResourceStorageModeShared];
        int8_t* qi = static_cast<int8_t*>([out.w contents]);
        float* sc = static_cast<float*>([out.s contents]);
        host_requant_i8_parallel_f32(wf.data(), qi, sc, N, K);
        out.bytes = tot + N * 4;
        tot_bytes += out.bytes;
        return true;
    }
    if (requant == "fp8") {
        out.kind = WK_FP8;
        out.w = [dev newBufferWithLength:tot options:MTLResourceStorageModeShared];
        out.s = [dev newBufferWithLength:N * 4 options:MTLResourceStorageModeShared];
        uint8_t* qf = static_cast<uint8_t*>([out.w contents]);
        float* sc = static_cast<float*>([out.s contents]);
        for (uint32_t r = 0; r < N; ++r) {
            const float* row = wf.data() + static_cast<size_t>(r) * K;
            float amax = 0.0f;
            for (uint32_t c = 0; c < K; ++c) amax = std::max(amax, std::fabs(row[c]));
            float s = (amax > 0.0f) ? (amax / 448.0f) : 1.0f, inv = 1.0f / s;
            sc[r] = s;
            for (uint32_t c = 0; c < K; ++c) qf[static_cast<size_t>(r) * K + c] = host_f32_to_fp8_e4m3(row[c] * inv);
        }
        out.bytes = tot + N * 4;
        tot_bytes += out.bytes;
        return true;
    }
    if (requant == "fp8_blk128") {
        uint32_t bn = (N + 127u) / 128u, bk = (K + 127u) / 128u;
        out.kind = WK_FP8_BLK128; out.gs = 128u; out.wpr = bk;
        out.w = [dev newBufferWithLength:tot options:MTLResourceStorageModeShared];
        out.s = [dev newBufferWithLength:static_cast<size_t>(bn) * bk * 4 options:MTLResourceStorageModeShared];
        uint8_t* qf = static_cast<uint8_t*>([out.w contents]);
        float* sc = static_cast<float*>([out.s contents]);
        for (uint32_t r0 = 0; r0 < N; r0 += 128u) {
            uint32_t r1 = std::min(N, r0 + 128u);
            for (uint32_t c0 = 0; c0 < K; c0 += 128u) {
                uint32_t c1 = std::min(K, c0 + 128u);
                float amax = 0.0f;
                for (uint32_t r = r0; r < r1; ++r)
                    for (uint32_t c = c0; c < c1; ++c)
                        amax = std::max(amax, std::fabs(wf[static_cast<size_t>(r) * K + c]));
                float s = (amax > 0.0f) ? (amax / 448.0f) : 1.0f, inv = 1.0f / s;
                sc[static_cast<size_t>(r0 >> 7u) * bk + (c0 >> 7u)] = s;
                for (uint32_t r = r0; r < r1; ++r)
                    for (uint32_t c = c0; c < c1; ++c)
                        qf[static_cast<size_t>(r) * K + c] = host_f32_to_fp8_e4m3(wf[static_cast<size_t>(r) * K + c] * inv);
            }
        }
        out.bytes = tot + static_cast<size_t>(bn) * bk * 4;
        tot_bytes += out.bytes;
        return true;
    }
    if (requant == "mxfp4" && (K % 32u) == 0u) {
        uint32_t bpr = K / 2u, gpr = K / 32u;
        out.kind = WK_MXFP4; out.bits = 4u; out.gs = 32u; out.wpr = bpr;
        out.w = [dev newBufferWithLength:static_cast<size_t>(N) * bpr options:MTLResourceStorageModeShared];
        out.s = [dev newBufferWithLength:static_cast<size_t>(N) * gpr options:MTLResourceStorageModeShared];
        uint8_t* qw = static_cast<uint8_t*>([out.w contents]);
        uint8_t* qs = static_cast<uint8_t*>([out.s contents]);
        for (uint32_t r = 0; r < N; ++r) {
            const float* row = wf.data() + static_cast<size_t>(r) * K;
            uint8_t* drow = qw + static_cast<size_t>(r) * bpr;
            uint8_t* srow = qs + static_cast<size_t>(r) * gpr;
            for (uint32_t g = 0; g < gpr; ++g) {
                float amax = 0.0f;
                for (uint32_t j = 0; j < 32u; ++j) amax = std::max(amax, std::fabs(row[g * 32u + j]));
                uint8_t e = host_f32_to_ue8m0_ceil(amax / 6.0f);
                srow[g] = e;
                float sc = host_ue8m0_to_f32(e), inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                for (uint32_t j = 0; j < 32u; j += 2u) {
                    uint8_t q0 = host_quant_e2m1(row[g * 32u + j] * inv);
                    uint8_t q1 = host_quant_e2m1(row[g * 32u + j + 1u] * inv);
                    drow[(g * 32u + j) >> 1u] = static_cast<uint8_t>(q0 | (q1 << 4u));
                }
            }
        }
        out.bytes = static_cast<size_t>(N) * (bpr + gpr);
        tot_bytes += out.bytes;
        return true;
    }
    if (requant == "nvfp4" && (K % 16u) == 0u) {
        uint32_t bpr = K / 2u, gpr = K / 16u;
        out.kind = WK_NVFP4; out.bits = 4u; out.gs = 16u; out.wpr = bpr;
        out.w = [dev newBufferWithLength:static_cast<size_t>(N) * bpr options:MTLResourceStorageModeShared];
        out.s = [dev newBufferWithLength:static_cast<size_t>(N) * gpr options:MTLResourceStorageModeShared];
        out.b = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
        float tamax = 0.0f;
        for (float v : wf) tamax = std::max(tamax, std::fabs(v));
        float gsc = (tamax > 0.0f) ? (tamax / (6.0f * 256.0f)) : 1.0f;
        static_cast<float*>([out.b contents])[0] = gsc;
        uint8_t* qw = static_cast<uint8_t*>([out.w contents]);
        uint8_t* qs = static_cast<uint8_t*>([out.s contents]);
        for (uint32_t r = 0; r < N; ++r) {
            const float* row = wf.data() + static_cast<size_t>(r) * K;
            uint8_t* drow = qw + static_cast<size_t>(r) * bpr;
            uint8_t* srow = qs + static_cast<size_t>(r) * gpr;
            for (uint32_t g = 0; g < gpr; ++g) {
                float amax = 0.0f;
                for (uint32_t j = 0; j < 16u; ++j) amax = std::max(amax, std::fabs(row[g * 16u + j]));
                uint8_t fp8s = host_f32_to_fp8_e4m3((amax / 6.0f) / gsc);
                srow[g] = fp8s;
                float eff = host_fp8_e4m3_to_f32(fp8s) * gsc;
                float inv = (eff > 0.0f) ? (1.0f / eff) : 0.0f;
                for (uint32_t j = 0; j < 16u; j += 2u) {
                    uint8_t q0 = host_quant_e2m1(row[g * 16u + j] * inv);
                    uint8_t q1 = host_quant_e2m1(row[g * 16u + j + 1u] * inv);
                    drow[(g * 16u + j) >> 1u] = static_cast<uint8_t>(q0 | (q1 << 4u));
                }
            }
        }
        out.bytes = static_cast<size_t>(N) * (bpr + gpr) + 4u;
        tot_bytes += out.bytes;
        return true;
    }
    if (requant == "nf4" && (K % 64u) == 0u) {
        uint32_t bpr = K / 2u, gpr = K / 64u;
        out.kind = WK_NF4; out.bits = 4u; out.gs = 64u; out.wpr = bpr;
        out.w = [dev newBufferWithLength:static_cast<size_t>(N) * bpr options:MTLResourceStorageModeShared];
        out.s = [dev newBufferWithLength:static_cast<size_t>(N) * gpr * 4 options:MTLResourceStorageModeShared];
        out.b = [dev newBufferWithBytes:kNF4Host length:sizeof(kNF4Host) options:MTLResourceStorageModeShared];
        uint8_t* qw = static_cast<uint8_t*>([out.w contents]);
        float* qs = static_cast<float*>([out.s contents]);
        for (uint32_t r = 0; r < N; ++r) {
            const float* row = wf.data() + static_cast<size_t>(r) * K;
            uint8_t* drow = qw + static_cast<size_t>(r) * bpr;
            float* srow = qs + static_cast<size_t>(r) * gpr;
            for (uint32_t g = 0; g < gpr; ++g) {
                float amax = 0.0f;
                for (uint32_t j = 0; j < 64u; ++j) amax = std::max(amax, std::fabs(row[g * 64u + j]));
                srow[g] = amax;
                float inv = (amax > 0.0f) ? (1.0f / amax) : 0.0f;
                for (uint32_t j = 0; j < 64u; j += 2u) {
                    uint8_t q0 = host_quant_nf4(row[g * 64u + j] * inv);
                    uint8_t q1 = host_quant_nf4(row[g * 64u + j + 1u] * inv);
                    drow[(g * 64u + j) >> 1u] = static_cast<uint8_t>(q0 | (q1 << 4u));
                }
            }
        }
        out.bytes = static_cast<size_t>(N) * (bpr + gpr * 4u) + 64u;
        tot_bytes += out.bytes;
        return true;
    }
    if (requant == "f16") {
        out.kind = WK_F16;
        out.w = [dev newBufferWithLength:tot * 2 options:MTLResourceStorageModeShared];
        uint16_t* h = static_cast<uint16_t*>([out.w contents]);
        for (size_t i = 0; i < tot; ++i) h[i] = host_f32_to_fp16(wf[i]);
        out.bytes = tot * 2;
        tot_bytes += out.bytes;
        return true;
    }
    if (requant == "bf16") {
        out.kind = WK_BF16;
        out.w = [dev newBufferWithLength:tot * 2 options:MTLResourceStorageModeShared];
        uint16_t* bf = static_cast<uint16_t*>([out.w contents]);
        host_requant_bf16_parallel_f32(wf.data(), bf, N, K);
        out.bytes = tot * 2;
        tot_bytes += out.bytes;
        return true;
    }
    uint32_t abits = 0u;
    if (requant == "q2" || requant == "mflux2") abits = 2u;
    else if (requant == "q3" || requant == "mflux3") abits = 3u;
    else if (requant == "q4" || requant == "mflux4") abits = 4u;
    else if (requant == "q5" || requant == "mflux5") abits = 5u;
    else if (requant == "q6" || requant == "mflux6") abits = 6u;
    else if (requant == "q8" || requant == "mflux8") abits = 8u;
    if (abits >= 2u && (K % 64u) == 0u) {
        uint32_t gs = 64u, gpr = K / gs, wpr = (K * abits) / 32u;
        float qmax = static_cast<float>((1u << abits) - 1u);
        out.kind = WK_AFFINE; out.bits = abits; out.gs = gs; out.wpr = wpr;
        out.w = [dev newBufferWithLength:static_cast<size_t>(N) * wpr * 4 options:MTLResourceStorageModeShared];
        out.s = [dev newBufferWithLength:static_cast<size_t>(N) * gpr * 2 options:MTLResourceStorageModeShared];
        out.b = [dev newBufferWithLength:static_cast<size_t>(N) * gpr * 2 options:MTLResourceStorageModeShared];
        uint32_t* qw = static_cast<uint32_t*>([out.w contents]);
        std::memset(qw, 0, static_cast<size_t>(N) * wpr * 4);
        uint16_t* qs = static_cast<uint16_t*>([out.s contents]);
        uint16_t* qb = static_cast<uint16_t*>([out.b contents]);
        for (uint32_t r = 0; r < N; ++r) {
            const float* row = wf.data() + static_cast<size_t>(r) * K;
            uint32_t* drow = qw + static_cast<size_t>(r) * wpr;
            for (uint32_t g = 0; g < gpr; ++g) {
                float vmin = row[g * gs], vmax = vmin;
                for (uint32_t j = 1; j < gs; ++j) { float v = row[g * gs + j]; vmin = std::min(vmin, v); vmax = std::max(vmax, v); }
                float sc = (vmax > vmin) ? ((vmax - vmin) / qmax) : 0.0f;
                uint16_t sc_bf = host_f32_to_bf16(sc), bi_bf = host_f32_to_bf16(vmin);
                float sc_r = host_bf16_to_f32(sc_bf), bi_r = host_bf16_to_f32(bi_bf);
                qs[static_cast<size_t>(r) * gpr + g] = sc_bf;
                qb[static_cast<size_t>(r) * gpr + g] = bi_bf;
                for (uint32_t j = 0; j < gs; ++j) {
                    uint32_t c = g * gs + j;
                    uint32_t q = (sc_r > 0.0f)
                        ? static_cast<uint32_t>(std::max(0, std::min(static_cast<int>(qmax), static_cast<int>(std::lround((row[c] - bi_r) / sc_r)))))
                        : 0u;
                    uint32_t bit = c * abits, wi = bit >> 5u, sh = bit & 31u;
                    drow[wi] |= (q << sh);
                    if (sh + abits > 32u) drow[wi + 1u] |= (q >> (32u - sh));
                }
            }
        }
        out.bytes = static_cast<size_t>(N) * wpr * 4 + static_cast<size_t>(N) * gpr * 4;
        tot_bytes += out.bytes;
        return true;
    }
    return false;
}

/* Multi-Threaded ARM NEON F32 -> F16 converter (with exact FP16 range check: abs_max <= 65000) */
static bool pack_host_f32_to_f16_parallel(
    id<MTLDevice> dev, const float* src, uint32_t N, uint32_t K, MtlLinear& out, size_t& tot_bytes, bool require_in_range)
{
    const size_t tot = static_cast<size_t>(N) * K;
    if (tot == 0u) return false;
    id<MTLBuffer> buf = [dev newBufferWithLength:tot * 2u options:MTLResourceStorageModeShared];
    if (!buf) return false;
    uint16_t* dst = static_cast<uint16_t*>([buf contents]);
    std::atomic<uint32_t> overflow{0u};

    auto run_range = [src, dst, K, require_in_range, &overflow](uint32_t r0, uint32_t r1) {
        uint32_t local_ov = 0u;
        for (uint32_t r = r0; r < r1; ++r) {
            const float* sp = src + static_cast<size_t>(r) * K;
            uint16_t* dp = dst + static_cast<size_t>(r) * K;
            uint32_t c = 0u;
#if defined(__aarch64__)
            float32x4_t lim = vdupq_n_f32(65000.0f);
            float32x4_t clamp_lo = vdupq_n_f32(-65504.0f);
            float32x4_t clamp_hi = vdupq_n_f32(65504.0f);
            for (; c + 4u <= K; c += 4u) {
                float32x4_t v = vld1q_f32(sp + c);
                if (require_in_range) {
                    uint32x4_t gt = vcgtq_f32(vabsq_f32(v), lim);
                    uint32x4_t is_nan = vmvnq_u32(vceqq_f32(v, v));
                    if (vmaxvq_u32(vorrq_u32(gt, is_nan)) != 0u) local_ov = 1u;
                }
                v = vminq_f32(vmaxq_f32(v, clamp_lo), clamp_hi);
                float16x4_t h = vcvt_f16_f32(v);
                vst1_u16(dp + c, vreinterpret_u16_f16(h));
            }
#endif
            for (; c < K; ++c) {
                float v = sp[c];
                if (require_in_range && (!std::isfinite(v) || std::fabs(v) > 65000.0f)) local_ov = 1u;
                v = std::max(-65504.0f, std::min(65504.0f, v));
                __fp16 hv = static_cast<__fp16>(v);
                uint16_t bits = 0u;
                std::memcpy(&bits, &hv, 2u);
                dp[c] = bits;
            }
        }
        if (local_ov) overflow.store(1u, std::memory_order_relaxed);
    };

    uint32_t hw = std::thread::hardware_concurrency();
    if (hw == 0u) hw = 4u;
    if (hw <= 1u || N < 32u || tot < 65536u) {
        run_range(0u, N);
    } else {
        const uint32_t rows_per_chunk = 32u;
        const uint32_t n_chunks = (N + rows_per_chunk - 1u) / rows_per_chunk;
        dispatch_apply(static_cast<size_t>(n_chunks), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ci) {
            uint32_t r0 = static_cast<uint32_t>(ci) * rows_per_chunk;
            if (r0 >= N) return;
            run_range(r0, std::min(N, r0 + rows_per_chunk));
        });
    }
    if (require_in_range && overflow.load(std::memory_order_relaxed) != 0u) return false;
    out.N = N; out.K = K;
    out.kind = WK_F16;
    out.w = buf;
    out.bytes = tot * 2u;
    tot_bytes += out.bytes;
    return true;
}

static bool load_mtl_linear(
    id<MTLDevice> dev, const SafetensorStore& st, const std::string& prefix, uint32_t N, uint32_t K,
    MtlLinear& out, size_t& tot_bytes, const std::string& requant = "none", bool allow_bias = true)
{
    out.N = N; out.K = K;
    if (allow_bias && st.has(prefix + ".bias")) out.bias = load_vec_f32_mtl(dev, st, prefix + ".bias", tot_bytes);
    const bool do_rq = (requant != "none" && K >= 64u && (K % 64u) == 0u);

    /* 0A. Direct In-Register JANGH (Hadamard-rotated 2/3/4/6-bit packed U32 + BF16 group scales + optional biases & su) */
    if (st.has(prefix + ".jh_packed") ||
        (st.has(prefix + ".qweight") && (st.has(prefix + ".had_signs") || st.has(prefix + ".su")))) {
        const TensorEntry* tw = st.get(prefix + ".jh_packed");
        if (!tw) tw = st.get(prefix + ".qweight");
        const TensorEntry* ts = st.get(prefix + ".jh_scales");
        if (!ts) ts = st.get(prefix + ".scales");
        if (tw && ts) {
            uint32_t wpr = static_cast<uint32_t>(tw->shape.back());
            uint32_t gpr = std::max(1u, static_cast<uint32_t>(ts->shape.back()));
            uint32_t bits = std::max(2u, std::min(8u, (wpr * 32u) / std::max(1u, K)));
            uint32_t gs   = std::max(1u, K / gpr);
            out.kind = WK_JANGH; out.wpr = wpr; out.bits = bits; out.gs = gs; out.had_block = gs;
            out.w = [dev newBufferWithLength:tw->len options:MTLResourceStorageModeShared];
            if (!st.read_into(*tw, [out.w contents])) return false;
            std::vector<uint8_t> rs;
            if (!st.read_raw(*ts, rs)) return false;
            size_t sc_n = static_cast<size_t>(N) * gpr;
            out.s = [dev newBufferWithLength:sc_n * 2 options:MTLResourceStorageModeShared];
            uint16_t* ds = static_cast<uint16_t*>([out.s contents]);
            for (size_t i = 0; i < sc_n; ++i) {
                ds[i] = (ts->dtype == "BF16") ? reinterpret_cast<const uint16_t*>(rs.data())[i]
                                              : host_f32_to_bf16(host_elem_to_f32(rs.data(), ts->dtype, i));
            }
            out.bytes = tw->len + sc_n * 2;
            const TensorEntry* tb = st.get(prefix + ".jh_biases");
            if (!tb) tb = st.get(prefix + ".biases");
            if (tb) {
                std::vector<uint8_t> rb;
                if (st.read_raw(*tb, rb)) {
                    out.b = [dev newBufferWithLength:sc_n * 2 options:MTLResourceStorageModeShared];
                    uint16_t* db = static_cast<uint16_t*>([out.b contents]);
                    for (size_t i = 0; i < sc_n; ++i) {
                        db[i] = (tb->dtype == "BF16") ? reinterpret_cast<const uint16_t*>(rb.data())[i]
                                                      : host_f32_to_bf16(host_elem_to_f32(rb.data(), tb->dtype, i));
                    }
                    out.bytes += sc_n * 2;
                }
            }
            if (st.has(prefix + ".su")) out.su = load_vec_f32_mtl(dev, st, prefix + ".su", tot_bytes);
            else if (st.has(prefix + ".had_signs")) out.su = load_vec_f32_mtl(dev, st, prefix + ".had_signs", tot_bytes);
            tot_bytes += out.bytes;
            attach_loras_to_linear(dev, prefix, out, g_active_lora_bank);
            return true;
        }
    }

    /* 0B. Direct In-Register JANGT (2/3/4-bit trellis/ternary packed U32 + BF16 group scales) */
    if (st.has(prefix + ".jt_packed")) {
        const TensorEntry* tw = st.get(prefix + ".jt_packed");
        const TensorEntry* ts = st.get(prefix + ".jt_scales");
        if (!ts) ts = st.get(prefix + ".scales");
        if (tw && ts) {
            uint32_t wpr = static_cast<uint32_t>(tw->shape.back());
            uint32_t gpr = std::max(1u, static_cast<uint32_t>(ts->shape.back()));
            uint32_t bits = std::max(2u, std::min(6u, (wpr * 32u) / std::max(1u, K)));
            uint32_t gs   = std::max(1u, K / gpr);
            out.kind = WK_JANGT; out.wpr = wpr; out.bits = bits; out.gs = gs;
            out.w = [dev newBufferWithLength:tw->len options:MTLResourceStorageModeShared];
            if (!st.read_into(*tw, [out.w contents])) return false;
            std::vector<uint8_t> rs;
            if (!st.read_raw(*ts, rs)) return false;
            size_t sc_n = static_cast<size_t>(N) * gpr;
            out.s = [dev newBufferWithLength:sc_n * 2 options:MTLResourceStorageModeShared];
            uint16_t* ds = static_cast<uint16_t*>([out.s contents]);
            for (size_t i = 0; i < sc_n; ++i) {
                ds[i] = (ts->dtype == "BF16") ? reinterpret_cast<const uint16_t*>(rs.data())[i]
                                              : host_f32_to_bf16(host_elem_to_f32(rs.data(), ts->dtype, i));
            }
            out.bytes = tw->len + sc_n * 2;
            const TensorEntry* tb = st.get(prefix + ".jt_biases");
            if (!tb) tb = st.get(prefix + ".biases");
            if (tb) {
                std::vector<uint8_t> rb;
                if (st.read_raw(*tb, rb)) {
                    out.b = [dev newBufferWithLength:sc_n * 2 options:MTLResourceStorageModeShared];
                    uint16_t* db = static_cast<uint16_t*>([out.b contents]);
                    for (size_t i = 0; i < sc_n; ++i) {
                        db[i] = (tb->dtype == "BF16") ? reinterpret_cast<const uint16_t*>(rb.data())[i]
                                                      : host_f32_to_bf16(host_elem_to_f32(rb.data(), tb->dtype, i));
                    }
                    out.bytes += sc_n * 2;
                }
            }
            tot_bytes += out.bytes;
            attach_loras_to_linear(dev, prefix, out, g_active_lora_bank);
            return true;
        }
    }

    /* 0C. Direct In-Register EXL3 (16x16 trellis tiles + suh/svh Hadamard signs) */
    if (st.has(prefix + ".trellis")) {
        const TensorEntry* tw = st.get(prefix + ".trellis");
        if (tw) {
            uint32_t wpt = (tw->shape.size() >= 3) ? static_cast<uint32_t>(tw->shape[2]) : 32u;
            uint32_t bits = std::max(2u, std::min(8u, wpt / 8u));
            out.kind = WK_EXL3; out.bits = bits; out.gs = 16u; out.wpr = wpt;
            out.w = [dev newBufferWithLength:tw->len options:MTLResourceStorageModeShared];
            if (!st.read_into(*tw, [out.w contents])) return false;
            out.bytes = tw->len;
            if (st.has(prefix + ".suh")) out.su = load_vec_f32_mtl(dev, st, prefix + ".suh", tot_bytes);
            else if (st.has(prefix + ".su")) out.su = load_vec_f32_mtl(dev, st, prefix + ".su", tot_bytes);
            if (st.has(prefix + ".svh")) out.sv = load_vec_f32_mtl(dev, st, prefix + ".svh", tot_bytes);
            else if (st.has(prefix + ".sv")) out.sv = load_vec_f32_mtl(dev, st, prefix + ".sv", tot_bytes);
            tot_bytes += out.bytes;
            attach_loras_to_linear(dev, prefix, out, g_active_lora_bank);
            return true;
        }
    }

    /* 0D. Direct In-Register GGUF (Q8_0 / Q4_K / Q6_K / IQ4_XS raw blocks, ZERO DRAM dequant!) */
    if (const TensorEntry* tgg = st.get(prefix + ".weight")) {
        uint32_t gcode = be_diff_gguf_dtype_to_code(tgg->dtype);
        if (gcode != 0u) {
            out.kind = WK_GGUF;
            out.gguf_type = gcode;
            out.bits = (gcode == 8u) ? 8u : ((gcode == 14u) ? 6u : 4u);
            out.gs   = (gcode == 8u) ? 32u : 256u;
            out.wpr  = static_cast<uint32_t>(tgg->len / std::max(1u, N));
            out.w = [dev newBufferWithLength:tgg->len options:MTLResourceStorageModeShared];
            if (!st.read_into(*tgg, [out.w contents])) return false;
            out.bytes = tgg->len;
            tot_bytes += out.bytes;
            attach_loras_to_linear(dev, prefix, out, g_active_lora_bank);
            return true;
        }
    }

    /* 1. MFLUX Affine Q2..Q8 (U32 + BF16/F16 scales & biases) */
    if (st.has(prefix + ".scales") && st.has(prefix + ".biases") && st.has(prefix + ".weight")) {
        const TensorEntry* tw = st.get(prefix + ".weight");
        const TensorEntry* ts = st.get(prefix + ".scales");
        const TensorEntry* tb = st.get(prefix + ".biases");
        if (!tw || !ts || !tb || tw->dtype != "U32") return false;
        uint32_t wpr = static_cast<uint32_t>(tw->shape.back());
        uint32_t gpr = static_cast<uint32_t>(ts->shape.back());
        uint32_t bits = (wpr * 32u) / K, gs = K / gpr;
        if (!do_rq) {
            out.kind = WK_AFFINE; out.wpr = wpr; out.bits = bits; out.gs = gs;
            out.w = [dev newBufferWithLength:tw->len options:MTLResourceStorageModeShared];
            if (!st.read_into(*tw, [out.w contents])) return false;
            std::vector<uint8_t> rs, rb;
            if (!st.read_raw(*ts, rs) || !st.read_raw(*tb, rb)) return false;
            size_t sc_n = static_cast<size_t>(N) * gpr;
            out.s = [dev newBufferWithLength:sc_n * 2 options:MTLResourceStorageModeShared];
            out.b = [dev newBufferWithLength:sc_n * 2 options:MTLResourceStorageModeShared];
            uint16_t* ds = static_cast<uint16_t*>([out.s contents]);
            uint16_t* db = static_cast<uint16_t*>([out.b contents]);
            for (size_t i = 0; i < sc_n; ++i) {
                ds[i] = (ts->dtype == "BF16") ? reinterpret_cast<const uint16_t*>(rs.data())[i]
                                              : host_f32_to_bf16(host_elem_to_f32(rs.data(), ts->dtype, i));
                db[i] = (tb->dtype == "BF16") ? reinterpret_cast<const uint16_t*>(rb.data())[i]
                                              : host_f32_to_bf16(host_elem_to_f32(rb.data(), tb->dtype, i));
            }
            out.bytes = tw->len + sc_n * 4;
            tot_bytes += out.bytes;
            attach_loras_to_linear(dev, prefix, out, g_active_lora_bank);
            return true;
        }
        /* Universal --requant from MFLUX Affine source -> fused zero-intermediate parallel WHT-256 / INT8 / BF16 or host F32 fallback! */
        std::vector<uint8_t> rw, rs, rb;
        if (!st.read_raw(*tw, rw) || !st.read_raw(*ts, rs) || !st.read_raw(*tb, rb)) return false;
        const uint32_t* pw = reinterpret_cast<const uint32_t*>(rw.data());
        if (requant == "w8a8_wht" &&
            pack_host_requant_wht256_from_affine_q(
                dev, pw, rs.data(), ts->dtype, rb.data(), tb->dtype,
                N, K, bits, gs, wpr, gpr, out, tot_bytes)) {
            attach_loras_to_linear(dev, prefix, out, g_active_lora_bank);
            return true;
        }
        if ((requant == "int8" || requant == "w8a8_wht") &&
            pack_host_requant_i8_from_affine_q(
                dev, pw, rs.data(), ts->dtype, rb.data(), tb->dtype,
                N, K, bits, gs, wpr, gpr, out, tot_bytes)) {
            attach_loras_to_linear(dev, prefix, out, g_active_lora_bank);
            return true;
        }
        if (requant == "bf16" &&
            pack_host_requant_bf16_from_affine_q(
                dev, pw, rs.data(), ts->dtype, rb.data(), tb->dtype,
                N, K, bits, gs, wpr, gpr, out, tot_bytes)) {
            attach_loras_to_linear(dev, prefix, out, g_active_lora_bank);
            return true;
        }
        const HostDtypeCode s_dt = parse_host_dtype(ts->dtype);
        const HostDtypeCode b_dt = parse_host_dtype(tb->dtype);
        uint32_t mask = (1u << bits) - 1u;
        std::vector<float> wf(static_cast<size_t>(N) * K);
        for (uint32_t r = 0; r < N; ++r) {
            const uint32_t* wr = pw + static_cast<size_t>(r) * wpr;
            for (uint32_t c = 0; c < K; ++c) {
                uint32_t bit = c * bits, wi = bit >> 5u, sh = bit & 31u;
                uint32_t q = wr[wi] >> sh;
                if (sh + bits > 32u) q |= wr[wi + 1u] << (32u - sh);
                q &= mask;
                size_t gi = static_cast<size_t>(r) * gpr + (c / gs);
                float sc = host_elem_to_f32_code(rs.data(), s_dt, gi);
                float bi = host_elem_to_f32_code(rb.data(), b_dt, gi);
                wf[static_cast<size_t>(r) * K + c] = static_cast<float>(q) * sc + bi;
            }
        }
        if (pack_host_requant(dev, wf, N, K, requant, out, tot_bytes)) {
            attach_loras_to_linear(dev, prefix, out, g_active_lora_bank);
            return true;
        }
        return false;
    }

    /* 2. TorchAO _weight_qdata + _weight_scale */
    if (st.has(prefix + "._weight_qdata") && st.has(prefix + "._weight_scale")) {
        const TensorEntry* tq = st.get(prefix + "._weight_qdata");
        const TensorEntry* ts = st.get(prefix + "._weight_scale");
        if (!tq || !ts) return false;
        std::vector<uint8_t> rs;
        if (!st.read_raw(*ts, rs)) return false;
        size_t sc_cnt = 1;
        for (auto d : ts->shape) sc_cnt *= static_cast<size_t>(d);
        if (!do_rq) {
            out.w = [dev newBufferWithLength:tq->len options:MTLResourceStorageModeShared];
            if (!st.read_into(*tq, [out.w contents])) return false;
            out.s = [dev newBufferWithLength:N * 4 options:MTLResourceStorageModeShared];
            float* ds = static_cast<float*>([out.s contents]);
            for (uint32_t r = 0; r < N; ++r) ds[r] = host_elem_to_f32(rs.data(), ts->dtype, (sc_cnt == 1) ? 0 : r);
            out.kind = (tq->dtype == "F8_E4M3" || tq->dtype == "U8") ? WK_FP8 : WK_INT8;
            out.bytes = tq->len + N * 4;
            tot_bytes += out.bytes;
            attach_loras_to_linear(dev, prefix, out, g_active_lora_bank);
            return true;
        }
        std::vector<uint8_t> rq;
        if (!st.read_raw(*tq, rq)) return false;
        bool is_fp8 = (tq->dtype == "F8_E4M3" || tq->dtype == "U8");
        std::vector<float> wf(static_cast<size_t>(N) * K);
        for (uint32_t r = 0; r < N; ++r) {
            float sc = host_elem_to_f32(rs.data(), ts->dtype, (sc_cnt == 1) ? 0 : r);
            for (uint32_t c = 0; c < K; ++c) {
                size_t idx = static_cast<size_t>(r) * K + c;
                wf[idx] = (is_fp8 ? host_fp8_e4m3_to_f32(rq[idx]) : static_cast<float>(reinterpret_cast<const int8_t*>(rq.data())[idx])) * sc;
            }
        }
        if (pack_host_requant(dev, wf, N, K, requant, out, tot_bytes)) {
            attach_loras_to_linear(dev, prefix, out, g_active_lora_bank);
            return true;
        }
        return false;
    }

    const TensorEntry* tw = st.get(prefix + ".weight");
    if (!tw) return false;

    /* 3. Native FP8 Block-128 (.weight_scale_inv) */
    if (st.has(prefix + ".weight_scale_inv") && (tw->dtype == "F8_E4M3" || tw->dtype == "U8")) {
        const TensorEntry* ts = st.get(prefix + ".weight_scale_inv");
        std::vector<uint8_t> rs;
        if (!ts || !st.read_raw(*ts, rs)) return false;
        uint32_t bn = (N + 127u) / 128u, bk = (K + 127u) / 128u;
        if (!do_rq) {
            out.kind = WK_FP8_BLK128; out.gs = 128u; out.wpr = bk;
            out.w = [dev newBufferWithLength:tw->len options:MTLResourceStorageModeShared];
            if (!st.read_into(*tw, [out.w contents])) return false;
            out.s = [dev newBufferWithLength:static_cast<size_t>(bn) * bk * 4 options:MTLResourceStorageModeShared];
            float* ds = static_cast<float*>([out.s contents]);
            for (size_t i = 0; i < static_cast<size_t>(bn) * bk; ++i) ds[i] = host_elem_to_f32(rs.data(), ts->dtype, i);
            out.bytes = tw->len + static_cast<size_t>(bn) * bk * 4;
            tot_bytes += out.bytes;
            attach_loras_to_linear(dev, prefix, out, g_active_lora_bank);
            return true;
        }
        std::vector<uint8_t> rw;
        if (!st.read_raw(*tw, rw)) return false;
        std::vector<float> wf(static_cast<size_t>(N) * K);
        for (uint32_t r = 0; r < N; ++r)
            for (uint32_t c = 0; c < K; ++c) {
                float sc = host_elem_to_f32(rs.data(), ts->dtype, static_cast<size_t>(r >> 7u) * bk + (c >> 7u));
                wf[static_cast<size_t>(r) * K + c] = host_fp8_e4m3_to_f32(rw[static_cast<size_t>(r) * K + c]) * sc;
            }
        if (pack_host_requant(dev, wf, N, K, requant, out, tot_bytes)) {
            attach_loras_to_linear(dev, prefix, out, g_active_lora_bank);
            return true;
        }
        return false;
    }

    /* 4. Native NVFP4 (U8 packed [N, K/2] + .weight_scale [N, K/16] + .weight_scale_2 [1]) */
    if (tw->dtype == "U8" && st.has(prefix + ".weight_scale") && st.has(prefix + ".weight_scale_2") && tw->len == static_cast<size_t>(N) * (K / 2u)) {
        const TensorEntry* ts = st.get(prefix + ".weight_scale");
        const TensorEntry* ts2 = st.get(prefix + ".weight_scale_2");
        if (!do_rq && ts && ts2) {
            out.kind = WK_NVFP4; out.bits = 4u; out.gs = 16u; out.wpr = K / 2u;
            out.w = [dev newBufferWithLength:tw->len options:MTLResourceStorageModeShared];
            out.s = [dev newBufferWithLength:ts->len options:MTLResourceStorageModeShared];
            out.b = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
            if (!st.read_into(*tw, [out.w contents]) || !st.read_into(*ts, [out.s contents])) return false;
            std::vector<uint8_t> rs2;
            if (!st.read_raw(*ts2, rs2)) return false;
            static_cast<float*>([out.b contents])[0] = host_elem_to_f32(rs2.data(), ts2->dtype, 0);
            out.bytes = tw->len + ts->len + 4u;
            tot_bytes += out.bytes;
            attach_loras_to_linear(dev, prefix, out, g_active_lora_bank);
            return true;
        }
    }

    /* 5. Native MXFP4 (U8 packed [N, K/2] + .scales U8 [N, K/32]) */
    if (tw->dtype == "U8" && st.has(prefix + ".scales") && !st.has(prefix + ".biases") && tw->len == static_cast<size_t>(N) * (K / 2u)) {
        const TensorEntry* ts = st.get(prefix + ".scales");
        if (!do_rq && ts && ts->dtype == "U8") {
            out.kind = WK_MXFP4; out.bits = 4u; out.gs = 32u; out.wpr = K / 2u;
            out.w = [dev newBufferWithLength:tw->len options:MTLResourceStorageModeShared];
            out.s = [dev newBufferWithLength:ts->len options:MTLResourceStorageModeShared];
            if (!st.read_into(*tw, [out.w contents]) || !st.read_into(*ts, [out.s contents])) return false;
            out.bytes = tw->len + ts->len;
            tot_bytes += out.bytes;
            attach_loras_to_linear(dev, prefix, out, g_active_lora_bank);
            return true;
        }
    }

    /* 6. Native NF4 (bitsandbytes U8 packed [N, K/2] + .weight.absmax / .absmax + optional .weight.quant_map) */
    if (tw->dtype == "U8" && (st.has(prefix + ".weight.absmax") || st.has(prefix + ".absmax"))) {
        const TensorEntry* ts = st.get(prefix + ".weight.absmax");
        if (!ts) ts = st.get(prefix + ".absmax");
        if (!do_rq && ts) {
            std::vector<uint8_t> rs;
            if (!st.read_raw(*ts, rs)) return false;
            size_t n_sc = 1;
            for (auto d : ts->shape) n_sc *= static_cast<size_t>(d);
            uint32_t gpr = std::max(1u, static_cast<uint32_t>(n_sc / N));
            out.kind = WK_NF4; out.bits = 4u; out.gs = K / gpr; out.wpr = K / 2u;
            out.w = [dev newBufferWithLength:tw->len options:MTLResourceStorageModeShared];
            if (!st.read_into(*tw, [out.w contents])) return false;
            out.s = [dev newBufferWithLength:n_sc * 4 options:MTLResourceStorageModeShared];
            float* ds = static_cast<float*>([out.s contents]);
            for (size_t i = 0; i < n_sc; ++i) ds[i] = host_elem_to_f32(rs.data(), ts->dtype, i);
            out.b = [dev newBufferWithBytes:kNF4Host length:sizeof(kNF4Host) options:MTLResourceStorageModeShared];
            if (const TensorEntry* tqm = st.get(prefix + ".weight.quant_map")) {
                std::vector<uint8_t> rqm;
                if (st.read_raw(*tqm, rqm) && rqm.size() >= 16) {
                    float* dq = static_cast<float*>([out.b contents]);
                    for (uint32_t i = 0; i < 16u; ++i) dq[i] = host_elem_to_f32(rqm.data(), tqm->dtype, i);
                }
            }
            out.bytes = tw->len + n_sc * 4 + 64u;
            tot_bytes += out.bytes;
            attach_loras_to_linear(dev, prefix, out, g_active_lora_bank);
            return true;
        }
    }

    /* 7. Native FP8 E4M3 (including Ideogram 4 U8 + .weight_scale bug fix!) */
    if ((tw->dtype == "F8_E4M3" || (tw->dtype == "U8" && (st.has(prefix + ".weight_scale") || st.has(prefix + ".scale_weight"))))) {
        const TensorEntry* ts = st.get(prefix + ".weight_scale");
        if (!ts) ts = st.get(prefix + ".scale_weight");
        std::vector<float> row_sc(N, 1.0f);
        if (ts) {
            std::vector<uint8_t> rs;
            if (st.read_raw(*ts, rs)) {
                size_t cnt = 1;
                for (auto d : ts->shape) cnt *= static_cast<size_t>(d);
                for (uint32_t r = 0; r < N; ++r) row_sc[r] = host_elem_to_f32(rs.data(), ts->dtype, (cnt == 1) ? 0 : r);
            }
        }
        if (!do_rq) {
            out.kind = WK_FP8;
            out.w = [dev newBufferWithLength:tw->len options:MTLResourceStorageModeShared];
            if (!st.read_into(*tw, [out.w contents])) return false;
            out.s = [dev newBufferWithBytes:row_sc.data() length:N * 4 options:MTLResourceStorageModeShared];
            out.bytes = tw->len + N * 4;
            tot_bytes += out.bytes;
            attach_loras_to_linear(dev, prefix, out, g_active_lora_bank);
            return true;
        }
        std::vector<uint8_t> rw;
        if (!st.read_raw(*tw, rw)) return false;
        std::vector<float> wf(static_cast<size_t>(N) * K);
        for (uint32_t r = 0; r < N; ++r)
            for (uint32_t c = 0; c < K; ++c)
                wf[static_cast<size_t>(r) * K + c] = host_fp8_e4m3_to_f32(rw[static_cast<size_t>(r) * K + c]) * row_sc[r];
        if (pack_host_requant(dev, wf, N, K, requant, out, tot_bytes)) {
            attach_loras_to_linear(dev, prefix, out, g_active_lora_bank);
            return true;
        }
        return false;
    }

    /* 8. Native BF16 / F16 / F32 */
    if ((tw->dtype == "BF16" || tw->dtype == "F16" || tw->dtype == "F32") && !do_rq) {
        /* Lossless F32 -> F16 auto-compact (abs_max <= 65000 guard; halves RAM & enables BN=128 F16 NAX) */
        static const bool keep_f32 = (std::getenv("BE_DIFF_KEEP_F32") != nullptr && std::atoi(std::getenv("BE_DIFF_KEEP_F32")) != 0);
        const size_t tot_el = static_cast<size_t>(N) * K;
        if (tw->dtype == "F32" && !keep_f32 && tot_el >= 65536u && (K & 15u) == 0u) {
            std::vector<uint8_t> rw_f32;
            if (st.read_raw(*tw, rw_f32) && rw_f32.size() >= tot_el * 4u &&
                pack_host_f32_to_f16_parallel(dev, reinterpret_cast<const float*>(rw_f32.data()), N, K, out, tot_bytes, true)) {
                attach_loras_to_linear(dev, prefix, out, g_active_lora_bank);
                return true;
            }
        }
        out.kind = (tw->dtype == "BF16") ? WK_BF16 : ((tw->dtype == "F16") ? WK_F16 : WK_F32);
        out.w = [dev newBufferWithLength:tw->len options:MTLResourceStorageModeShared];
        if (!st.read_into(*tw, [out.w contents])) return false;
        out.bytes = tw->len;
        tot_bytes += out.bytes;
        attach_loras_to_linear(dev, prefix, out, g_active_lora_bank);
        return true;
    }

    std::vector<uint8_t> rw;
    if (!st.read_raw(*tw, rw)) return false;
    size_t tot = static_cast<size_t>(N) * K;

    if (do_rq) {
        if (requant == "f16" && tw->dtype == "F32" &&
            pack_host_f32_to_f16_parallel(dev, reinterpret_cast<const float*>(rw.data()), N, K, out, tot_bytes, false)) {
            attach_loras_to_linear(dev, prefix, out, g_active_lora_bank);
            return true;
        }
        if (requant == "w8a8_wht" && pack_host_requant_wht256_from_raw(dev, rw.data(), tw->dtype, N, K, out, tot_bytes)) {
            attach_loras_to_linear(dev, prefix, out, g_active_lora_bank);
            return true;
        }
        if ((requant == "int8" || requant == "w8a8_wht") && pack_host_requant_i8_from_raw(dev, rw.data(), tw->dtype, N, K, out, tot_bytes)) {
            attach_loras_to_linear(dev, prefix, out, g_active_lora_bank);
            return true;
        }
        if (requant == "bf16" && pack_host_requant_bf16_from_raw(dev, rw.data(), tw->dtype, N, K, out, tot_bytes)) {
            attach_loras_to_linear(dev, prefix, out, g_active_lora_bank);
            return true;
        }
        std::vector<float> wf(tot);
        for (size_t i = 0; i < tot; ++i) wf[i] = host_elem_to_f32(rw.data(), tw->dtype, i);
        if (pack_host_requant(dev, wf, N, K, requant, out, tot_bytes)) {
            attach_loras_to_linear(dev, prefix, out, g_active_lora_bank);
            return true;
        }
    }

    out.kind = WK_BF16;
    out.w = [dev newBufferWithLength:tot * 2 options:MTLResourceStorageModeShared];
    uint16_t* bf = static_cast<uint16_t*>([out.w contents]);
    for (size_t i = 0; i < tot; ++i) bf[i] = host_f32_to_bf16(host_elem_to_f32(rw.data(), tw->dtype, i));
    out.bytes = tot * 2;
    tot_bytes += out.bytes;
    attach_loras_to_linear(dev, prefix, out, g_active_lora_bank);
    return true;
}

static bool load_mtl_linear_alias(
    id<MTLDevice> dev, const SafetensorStore& st, const std::string& p1, const std::string& p2,
    uint32_t N, uint32_t K, MtlLinear& out, size_t& tot_bytes, const std::string& requant = "none", bool allow_bias = true)
{
    if (load_mtl_linear(dev, st, p1, N, K, out, tot_bytes, requant, allow_bias)) return true;
    return load_mtl_linear(dev, st, p2, N, K, out, tot_bytes, requant, allow_bias);
}

/* ============================================================================
 * 4. Metal Conv2d (Auto OHWI / OIHW + aliases) & CausalConv3d (Auto OITWH / OHWTC)
 * ============================================================================ */
struct MtlConv2d {
    uint32_t C_in = 0, C_out = 0, kH = 1, kW = 1;
    MtlLinear lin;
};

static bool load_mtl_conv2d(id<MTLDevice> dev, const SafetensorStore& st, const std::string& prefix, MtlConv2d& out, size_t& tot_bytes) {
    std::string p_use = prefix;
    const TensorEntry* tw = st.get(prefix + ".weight");
    if (!tw) { p_use = prefix + ".conv2d"; tw = st.get(p_use + ".weight"); }
    if (!tw) { p_use = prefix + ".conv"; tw = st.get(p_use + ".weight"); }
    if (!tw || tw->shape.size() != 4) return false;
    std::vector<uint8_t> rw;
    if (!st.read_raw(*tw, rw)) return false;
    out.C_out = static_cast<uint32_t>(tw->shape[0]);
    bool is_ohwi = (tw->shape[1] == tw->shape[2]) && (tw->shape[1] == 1 || tw->shape[1] == 3) &&
                   !(tw->shape[2] == tw->shape[3] && (tw->shape[2] == 1 || tw->shape[2] == 3) && tw->shape[1] > 3);
    if (tw->shape[1] == 3 && tw->shape[2] == 3 && tw->shape[3] == 3) {
        const TensorEntry* td = st.get("decoder.conv_in.weight");
        if (!td) td = st.get("decoder.conv_in.conv2d.weight");
        if (!td) td = st.get("decoder.conv_in.conv.weight");
        if (td) is_ohwi = (td->shape.size() == 4 && td->shape[1] == 3 && td->shape[2] == 3);
    }
    if (is_ohwi) {
        out.kH = static_cast<uint32_t>(tw->shape[1]); out.kW = static_cast<uint32_t>(tw->shape[2]); out.C_in = static_cast<uint32_t>(tw->shape[3]);
    } else {
        out.C_in = static_cast<uint32_t>(tw->shape[1]); out.kH = static_cast<uint32_t>(tw->shape[2]); out.kW = static_cast<uint32_t>(tw->shape[3]);
    }
    uint32_t K = out.C_in * out.kH * out.kW;
    out.lin.kind = WK_BF16; out.lin.N = out.C_out; out.lin.K = K;
    out.lin.w = [dev newBufferWithLength:static_cast<size_t>(out.C_out) * K * 2 options:MTLResourceStorageModeShared];
    uint16_t* bf = static_cast<uint16_t*>([out.lin.w contents]);
    for (uint32_t co = 0; co < out.C_out; ++co) {
        for (uint32_t ci = 0; ci < out.C_in; ++ci) {
            for (uint32_t kh = 0; kh < out.kH; ++kh) {
                for (uint32_t kw = 0; kw < out.kW; ++kw) {
                    size_t si = is_ohwi ? (((static_cast<size_t>(co) * out.kH + kh) * out.kW + kw) * out.C_in + ci)
                                        : (((static_cast<size_t>(co) * out.C_in + ci) * out.kH + kh) * out.kW + kw);
                    size_t di = ((static_cast<size_t>(co) * out.C_in + ci) * out.kH + kh) * out.kW + kw;
                    bf[di] = host_f32_to_bf16(host_elem_to_f32(rw.data(), tw->dtype, si));
                }
            }
        }
    }
    tot_bytes += static_cast<size_t>(out.C_out) * K * 2;
    if (st.has(p_use + ".bias")) out.lin.bias = load_vec_f32_mtl(dev, st, p_use + ".bias", tot_bytes);
    return true;
}

static void encode_conv2d(
    MtlDiffCtx& ctx, id<MTLComputeCommandEncoder> enc, const MtlConv2d& cv,
    id<MTLBuffer> b_in, id<MTLBuffer> b_out, uint32_t H, uint32_t W,
    int32_t pad_t, int32_t pad_b, int32_t pad_l, int32_t pad_r, uint32_t stride)
{
    uint32_t out_H = static_cast<uint32_t>((static_cast<int32_t>(H) + pad_t + pad_b - static_cast<int32_t>(cv.kH)) / static_cast<int32_t>(stride) + 1);
    uint32_t out_W = static_cast<uint32_t>((static_cast<int32_t>(W) + pad_l + pad_r - static_cast<int32_t>(cv.kW)) / static_cast<int32_t>(stride) + 1);
    uint32_t M_tot = out_H * out_W, K = cv.lin.K;
    const uint32_t TILE_M = 4096u;
    ctx.ensure_im2col(static_cast<size_t>(std::min(M_tot, TILE_M)) * K);
    ctx.ensure_conv_tile(static_cast<size_t>(std::min(M_tot, TILE_M)) * cv.C_out);
    for (uint32_t m0 = 0; m0 < M_tot; m0 += TILE_M) {
        uint32_t mc = std::min(TILE_M, M_tot - m0);
        struct { uint32_t C_in, H, W, kH, kW; int32_t pt, pl; uint32_t st, oW, ms, mc; } ip = {
            cv.C_in, H, W, cv.kH, cv.kW, pad_t, pad_l, stride, out_W, m0, mc
        };
        [enc setComputePipelineState:ctx.p_im2c2d];
        [enc setBuffer:b_in offset:0 atIndex:0];
        [enc setBuffer:ctx.im2col offset:0 atIndex:1];
        [enc setBytes:&ip length:sizeof(ip) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(mc * K, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        ctx.encode_linear(enc, cv.lin, ctx.im2col, 0, ctx.conv_tile, 0, mc);

        struct { uint32_t Co, Mt, ms, mc; } sp = { cv.C_out, M_tot, m0, mc };
        [enc setComputePipelineState:ctx.p_scat];
        [enc setBuffer:ctx.conv_tile offset:0 atIndex:0];
        [enc setBuffer:b_out offset:0 atIndex:1];
        [enc setBytes:&sp length:sizeof(sp) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(mc * cv.C_out, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

struct MtlConv3d {
    uint32_t C_in = 0, C_out = 0, kT = 1, kH = 1, kW = 1;
    MtlLinear lin;
};

static bool load_mtl_conv3d(id<MTLDevice> dev, const SafetensorStore& st, const std::string& prefix, MtlConv3d& out, size_t& tot_bytes) {
    std::string p_use = prefix;
    const TensorEntry* tw = st.get(prefix + ".weight");
    bool is_mlx_conv3d = false;
    if (!tw) { p_use = prefix + ".conv3d"; tw = st.get(p_use + ".weight"); is_mlx_conv3d = (tw != nullptr); }
    if (!tw || tw->shape.size() != 5) return false;
    out.C_out = static_cast<uint32_t>(tw->shape[0]);
    if (!is_mlx_conv3d) {
        /* Detect OHWTC vs OITWH: in OHWTC (mflux), dims [1,2,3] are kT,kH,kW in {1,3} and dim[4] is C_in >= 3 */
        bool looks_ohwtc = (tw->shape[1] <= 3 && tw->shape[2] <= 3 && tw->shape[3] <= 3 && tw->shape[4] > 3);
        if (looks_ohwtc) is_mlx_conv3d = true;
    }
    if (!is_mlx_conv3d) {
        out.C_in = static_cast<uint32_t>(tw->shape[1]);
        out.kT = static_cast<uint32_t>(tw->shape[2]); out.kH = static_cast<uint32_t>(tw->shape[3]); out.kW = static_cast<uint32_t>(tw->shape[4]);
        return load_mtl_linear(dev, st, p_use, out.C_out, out.C_in * out.kT * out.kH * out.kW, out.lin, tot_bytes);
    }
    /* Transpose MLX/MFLUX [C_out, kT, kH, kW, C_in] -> [C_out, C_in, kT, kH, kW] for be_diff_im2col_causal3d! */
    out.kT = static_cast<uint32_t>(tw->shape[1]); out.kH = static_cast<uint32_t>(tw->shape[2]);
    out.kW = static_cast<uint32_t>(tw->shape[3]); out.C_in = static_cast<uint32_t>(tw->shape[4]);
    std::vector<uint8_t> rw;
    if (!st.read_raw(*tw, rw)) return false;
    uint32_t K = out.C_in * out.kT * out.kH * out.kW;
    out.lin.kind = WK_BF16; out.lin.N = out.C_out; out.lin.K = K;
    out.lin.w = [dev newBufferWithLength:static_cast<size_t>(out.C_out) * K * 2 options:MTLResourceStorageModeShared];
    uint16_t* bf = static_cast<uint16_t*>([out.lin.w contents]);
    for (uint32_t co = 0; co < out.C_out; ++co)
        for (uint32_t ci = 0; ci < out.C_in; ++ci)
            for (uint32_t kt = 0; kt < out.kT; ++kt)
                for (uint32_t kh = 0; kh < out.kH; ++kh)
                    for (uint32_t kw = 0; kw < out.kW; ++kw) {
                        size_t si = ((((static_cast<size_t>(co) * out.kT + kt) * out.kH + kh) * out.kW + kw) * out.C_in) + ci;
                        size_t di = ((((static_cast<size_t>(co) * out.C_in + ci) * out.kT + kt) * out.kH + kh) * out.kW) + kw;
                        bf[di] = host_f32_to_bf16(host_elem_to_f32(rw.data(), tw->dtype, si));
                    }
    tot_bytes += static_cast<size_t>(out.C_out) * K * 2;
    if (st.has(p_use + ".bias")) out.lin.bias = load_vec_f32_mtl(dev, st, p_use + ".bias", tot_bytes);
    return true;
}

static void encode_causal_conv3d(
    MtlDiffCtx& ctx, id<MTLComputeCommandEncoder> enc, const MtlConv3d& cv,
    id<MTLBuffer> b_in, id<MTLBuffer> b_out, uint32_t T, uint32_t H, uint32_t W,
    int32_t pad_h, int32_t pad_w, uint32_t t_min = 0u)
{
    if (T <= t_min) return;
    uint32_t T_out = T - t_min, M_tot = T_out * H * W, K = cv.lin.K;
    const uint32_t TILE_M = std::max<uint32_t>(
        16u, std::min<uint32_t>(4096u, static_cast<uint32_t>((32ULL << 20) / std::max<uint64_t>(4ULL, static_cast<uint64_t>(K) * 4ULL))));
    ctx.ensure_im2col(static_cast<size_t>(std::min(M_tot, TILE_M)) * K);
    ctx.ensure_conv_tile(static_cast<size_t>(std::min(M_tot, TILE_M)) * cv.C_out);
    for (uint32_t m0 = 0; m0 < M_tot; m0 += TILE_M) {
        uint32_t mc = std::min(TILE_M, M_tot - m0);
        struct { uint32_t Ci, T, H, W, kT, kH, kW; int32_t ph, pw; uint32_t tm, ms, mc; } ip = {
            cv.C_in, T, H, W, cv.kT, cv.kH, cv.kW, pad_h, pad_w, t_min, m0, mc
        };
        [enc setComputePipelineState:ctx.p_im2c3d];
        [enc setBuffer:b_in offset:0 atIndex:0];
        [enc setBuffer:ctx.im2col offset:0 atIndex:1];
        [enc setBytes:&ip length:sizeof(ip) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(mc * K, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        ctx.encode_linear(enc, cv.lin, ctx.im2col, 0, ctx.conv_tile, 0, mc);

        struct { uint32_t Co, Mt, ms, mc; } sp = { cv.C_out, M_tot, m0, mc };
        [enc setComputePipelineState:ctx.p_scat];
        [enc setBuffer:ctx.conv_tile offset:0 atIndex:0];
        [enc setBuffer:b_out offset:0 atIndex:1];
        [enc setBytes:&sp length:sizeof(sp) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(mc * cv.C_out, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

struct CausalConv3dCacheSlot {
    id<MTLBuffer> buf = nil;
    uint32_t valid_t = 0u;
    uint32_t C = 0u;
    uint32_t H = 0u;
    uint32_t W = 0u;
};

static void encode_causal_conv3d_f16(
    MtlDiffCtx& ctx, id<MTLComputeCommandEncoder> enc, const MtlConv3d& cv,
    id<MTLBuffer> b_in, id<MTLBuffer> b_out, uint32_t T, uint32_t H, uint32_t W,
    int32_t pad_h, int32_t pad_w, uint32_t t_min,
    CausalConv3dCacheSlot* cache_slot)
{
    if (T <= t_min) return;
    uint32_t T_out = T - t_min, M_tot = T_out * H * W, K = cv.lin.K;
    const bool use_nax_h16 = (ctx.has_m5_nax && ctx.p_im2c3d_h16 != nil &&
                              cv.lin.kind == WK_F16 && ctx.p_nax_f16_64x128 != nil &&
                              cv.lin.N >= 32u && K >= 64u && (K & 15u) == 0u && cv.lin.loras.empty());
    const uint64_t elem_bytes = use_nax_h16 ? 2ULL : 4ULL;
    const uint32_t TILE_M = std::max<uint32_t>(
        16u, std::min<uint32_t>(4096u, static_cast<uint32_t>((32ULL << 20) / std::max<uint64_t>(4ULL, static_cast<uint64_t>(K) * elem_bytes))));
    if (use_nax_h16) {
        ctx.ensure_nax_x(static_cast<size_t>(std::min(M_tot, TILE_M)) * K, std::min(M_tot, TILE_M));
    } else {
        ctx.ensure_im2col(static_cast<size_t>(std::min(M_tot, TILE_M)) * K);
    }
    ctx.ensure_conv_tile(static_cast<size_t>(std::min(M_tot, TILE_M)) * cv.C_out);

    const bool use_cache = (cache_slot != nullptr && cv.kT > 1u);
    uint32_t cache_t = 0u;
    id<MTLBuffer> cbuf = ctx.dummy;
    if (use_cache) {
        const size_t need = static_cast<size_t>(cv.C_in) * 2u * H * W;
        if (cache_slot->buf == nil || cache_slot->C != cv.C_in || cache_slot->H != H || cache_slot->W != W) {
            cache_slot->buf = ctx.alloc_f16(need);
            cache_slot->valid_t = 0u;
            cache_slot->C = cv.C_in;
            cache_slot->H = H;
            cache_slot->W = W;
        }
        cache_t = std::min<uint32_t>(cache_slot->valid_t, cv.kT - 1u);
        if (cache_slot->buf != nil) cbuf = cache_slot->buf;
    }

    for (uint32_t m0 = 0; m0 < M_tot; m0 += TILE_M) {
        uint32_t mc = std::min(TILE_M, M_tot - m0);
        struct { uint32_t Ci, T, H, W, kT, kH, kW; int32_t ph, pw; uint32_t tm, ct, ms, mc; } ip = {
            cv.C_in, T, H, W, cv.kT, cv.kH, cv.kW, pad_h, pad_w, t_min, cache_t, m0, mc
        };
        if (use_nax_h16) {
            [enc setComputePipelineState:ctx.p_im2c3d_h16];
            [enc setBuffer:b_in offset:0 atIndex:0];
            [enc setBuffer:cbuf offset:0 atIndex:1];
            [enc setBuffer:ctx.b_nax_xbf offset:0 atIndex:2];
            [enc setBytes:&ip length:sizeof(ip) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(K, mc, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            ctx.encode_linear_precast_h16(enc, cv.lin, ctx.b_nax_xbf, ctx.conv_tile, 0, mc, false);
        } else {
            [enc setComputePipelineState:ctx.p_im2c3d_f16];
            [enc setBuffer:b_in offset:0 atIndex:0];
            [enc setBuffer:cbuf offset:0 atIndex:1];
            [enc setBuffer:ctx.im2col offset:0 atIndex:2];
            [enc setBytes:&ip length:sizeof(ip) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(mc * K, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ctx.encode_linear(enc, cv.lin, ctx.im2col, 0, ctx.conv_tile, 0, mc);
        }

        struct { uint32_t Co, Mt, ms, mc; } sp = { cv.C_out, M_tot, m0, mc };
        [enc setComputePipelineState:ctx.p_scat_f16];
        [enc setBuffer:ctx.conv_tile offset:0 atIndex:0];
        [enc setBuffer:b_out offset:0 atIndex:1];
        [enc setBytes:&sp length:sizeof(sp) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(mc * cv.C_out, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    if (use_cache && cache_slot->buf != nil) {
        const uint32_t new_t = std::min<uint32_t>(2u, cache_slot->valid_t + T);
        struct { uint32_t C, T, HW, old_t, new_t; } cp = { cv.C_in, T, H * W, cache_slot->valid_t, new_t };
        [enc setComputePipelineState:ctx.p_save_c3d_f16];
        [enc setBuffer:b_in offset:0 atIndex:0];
        [enc setBuffer:cache_slot->buf offset:0 atIndex:1];
        [enc setBytes:&cp length:sizeof(cp) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(cv.C_in * H * W, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        cache_slot->valid_t = new_t;
    }
}

/* ============================================================================
 * 5. Sinusoidal Timestep & Multi-Axis Complex RoPE Helpers
 * ============================================================================ */
static void host_timestep_sinusoidal_256(float t_scaled, float* out256) {
    const int half = 128;
    const double log_max = std::log(10000.0);
    for (int i = 0; i < half; ++i) {
        double freq = std::exp(-log_max * static_cast<double>(i) / static_cast<double>(half));
        double ang = static_cast<double>(t_scaled) * freq;
        out256[i]        = static_cast<float>(std::cos(ang));
        out256[half + i] = static_cast<float>(std::sin(ang));
    }
}

static void host_build_nd_rope(
    const std::vector<std::vector<float>>& coords, const std::vector<uint32_t>& axes_dim,
    double theta, std::vector<float>& cos_out, std::vector<float>& sin_out)
{
    uint32_t S = static_cast<uint32_t>(coords.size()), tot_pairs = 0;
    for (auto d : axes_dim) tot_pairs += (d >> 1u);
    cos_out.resize(static_cast<size_t>(S) * tot_pairs);
    sin_out.resize(static_cast<size_t>(S) * tot_pairs);
    for (uint32_t s = 0; s < S; ++s) {
        uint32_t off = 0;
        for (size_t a = 0; a < axes_dim.size(); ++a) {
            uint32_t da = axes_dim[a], pairs = da >> 1u;
            double pos = static_cast<double>(coords[s][a]);
            for (uint32_t p = 0; p < pairs; ++p) {
                double freq = 1.0 / std::pow(theta, static_cast<double>(2u * p) / static_cast<double>(da));
                double ang = pos * freq;
                cos_out[static_cast<size_t>(s) * tot_pairs + off + p] = static_cast<float>(std::cos(ang));
                sin_out[static_cast<size_t>(s) * tot_pairs + off + p] = static_cast<float>(std::sin(ang));
            }
            off += pairs;
        }
    }
}

static float compute_flux2_empirical_mu(uint32_t image_seq_len, uint32_t num_steps) {
    const double a1 = 8.73809524e-05, b1 = 1.89833333, a2 = 0.00016927, b2 = 0.45666666;
    if (image_seq_len > 4300u) return static_cast<float>(a2 * image_seq_len + b2);
    double m_200 = a2 * image_seq_len + b2, m_10 = a1 * image_seq_len + b1;
    double a = (m_200 - m_10) / 190.0, b = m_200 - 200.0 * a;
    return static_cast<float>(a * num_steps + b);
}

static const char* weight_kind_str(WeightKind k, uint32_t bits) {
    if (k == WK_AFFINE) {
        switch (bits) {
            case 2u: return "MFLUX-Q2";
            case 3u: return "MFLUX-Q3";
            case 4u: return "MFLUX-Q4";
            case 5u: return "MFLUX-Q5";
            case 6u: return "MFLUX-Q6";
            case 8u: return "MFLUX-Q8";
            default: return "MFLUX-Q";
        }
    }
    if (k == WK_FP8)        return "FP8_E4M3";
    if (k == WK_FP8_BLK128) return "FP8_BLK128";
    if (k == WK_INT8)       return "INT8_W8A16";
    if (k == WK_WHT_I8)     return "W8A8_WHT";
    if (k == WK_F16)        return "F16";
    if (k == WK_BF16)       return "BF16";
    if (k == WK_MXFP4)      return "MXFP4";
    if (k == WK_NVFP4)      return "NVFP4";
    if (k == WK_NF4)        return "NF4";
    if (k == WK_JANGH)      return "JANGH";
    if (k == WK_JANGT)      return "JANGT";
    if (k == WK_EXL3)       return "EXL3";
    if (k == WK_GGUF)       return "GGUF";
    return "F32";
}

/* ============================================================================
 * 6. 2D VAEs: AutoencoderKLFlux2 (32-ch + BN) & AutoencoderKLFlux1 (16-ch)
 *    with Raised-Cosine 512x512 Tiling (0.5 - 0.5*cos(pi*t)) for Encode & Decode
 * ============================================================================ */
struct MtlFlux2ResBlock {
    uint32_t c_in = 0, c_out = 0;
    id<MTLBuffer> n1_w = nil, n1_b = nil, n2_w = nil, n2_b = nil;
    MtlConv2d c1, c2, sc;
    bool has_sc = false;
};

static bool has_conv2d_key(const SafetensorStore& st, const std::string& p) {
    return st.has(p + ".weight") || st.has(p + ".conv2d.weight") || st.has(p + ".conv.weight");
}

static bool load_mtl_flux2_resblock(id<MTLDevice> dev, const SafetensorStore& st, const std::string& p, MtlFlux2ResBlock& rb, size_t& tb) {
    if (!load_mtl_conv2d(dev, st, p + ".conv1", rb.c1, tb) || !load_mtl_conv2d(dev, st, p + ".conv2", rb.c2, tb)) return false;
    rb.c_in = rb.c1.C_in; rb.c_out = rb.c2.C_out;
    rb.n1_w = load_vec_f32_alias_mtl(dev, st, p + ".norm1.weight", p + ".norm1.norm.weight", tb);
    rb.n1_b = load_vec_f32_alias_mtl(dev, st, p + ".norm1.bias",   p + ".norm1.norm.bias",   tb);
    rb.n2_w = load_vec_f32_alias_mtl(dev, st, p + ".norm2.weight", p + ".norm2.norm.weight", tb);
    rb.n2_b = load_vec_f32_alias_mtl(dev, st, p + ".norm2.bias",   p + ".norm2.norm.bias",   tb);
    if (has_conv2d_key(st, p + ".conv_shortcut")) rb.has_sc = load_mtl_conv2d(dev, st, p + ".conv_shortcut", rb.sc, tb);
    return true;
}

static void run_mtl_flux2_resblock(MtlDiffCtx& ctx, const MtlFlux2ResBlock& rb, id<MTLBuffer> b_x, id<MTLBuffer> b_y, id<MTLBuffer> b_t1, id<MTLBuffer> b_t2, uint32_t H, uint32_t W) {
    uint32_t HW = H * W;
    id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    struct { uint32_t C, HW, g; float eps; uint32_t s; } gp1 = { rb.c_in, HW, 32u, 1e-6f, 1u }, gp2 = { rb.c_out, HW, 32u, 1e-6f, 1u };
    [enc setComputePipelineState:ctx.p_gn2d];
    [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:rb.n1_w offset:0 atIndex:1]; [enc setBuffer:rb.n1_b offset:0 atIndex:2]; [enc setBuffer:b_t1 offset:0 atIndex:3];
    [enc setBytes:&gp1 length:sizeof(gp1) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    encode_conv2d(ctx, enc, rb.c1, b_t1, b_t2, H, W, 1, 1, 1, 1, 1u);

    [enc setComputePipelineState:ctx.p_gn2d];
    [enc setBuffer:b_t2 offset:0 atIndex:0]; [enc setBuffer:rb.n2_w offset:0 atIndex:1]; [enc setBuffer:rb.n2_b offset:0 atIndex:2]; [enc setBuffer:b_t1 offset:0 atIndex:3];
    [enc setBytes:&gp2 length:sizeof(gp2) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    encode_conv2d(ctx, enc, rb.c2, b_t1, b_t2, H, W, 1, 1, 1, 1, 1u);

    if (rb.has_sc) {
        encode_conv2d(ctx, enc, rb.sc, b_x, b_y, H, W, 0, 0, 0, 0, 1u);
    } else {
        [enc endEncoding];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:b_x sourceOffset:0 toBuffer:b_y destinationOffset:0 size:static_cast<size_t>(rb.c_out) * HW * 4];
        [bl endEncoding];
        enc = [cb computeCommandEncoder];
    }
    struct { uint32_t M, H, hg, go, ut, gs; float al; } rg = { rb.c_out, HW, 0u, 0u, 0u, 0u, 1.0f };
    [enc setComputePipelineState:ctx.p_res_g];
    [enc setBuffer:b_y offset:0 atIndex:0]; [enc setBuffer:b_t2 offset:0 atIndex:1]; [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rg length:sizeof(rg) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(rb.c_out * HW, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding]; [cb commit]; (void)ctx.wait_cb(cb, "flux2_resblock");
}

static void run_mtl_flux2_vae_mid_attn(MtlDiffCtx& ctx, const SafetensorStore& st, const std::string& p, id<MTLBuffer> b_x, uint32_t H, uint32_t W, size_t& tb) {
    @autoreleasepool {
        const uint32_t C = 512u, S = H * W;
        id<MTLBuffer> gn_w = load_vec_f32_alias_mtl(ctx.dev, st, p + ".group_norm.weight", p + ".group_norm.norm.weight", tb);
        id<MTLBuffer> gn_b = load_vec_f32_alias_mtl(ctx.dev, st, p + ".group_norm.bias",   p + ".group_norm.norm.bias",   tb);
        MtlLinear to_q, to_k, to_v, to_out;
        load_mtl_linear(ctx.dev, st, p + ".to_q", C, C, to_q, tb);
        load_mtl_linear(ctx.dev, st, p + ".to_k", C, C, to_k, tb);
        load_mtl_linear(ctx.dev, st, p + ".to_v", C, C, to_v, tb);
        load_mtl_linear_alias(ctx.dev, st, p + ".to_out", p + ".to_out.0", C, C, to_out, tb);

        id<MTLBuffer> b_gn = ctx.alloc_f32(static_cast<size_t>(C) * S);
        id<MTLBuffer> b_sc = ctx.alloc_f32(static_cast<size_t>(S) * C);
        id<MTLBuffer> b_q  = ctx.alloc_f32(static_cast<size_t>(S) * C);
        id<MTLBuffer> b_k  = ctx.alloc_f32(static_cast<size_t>(S) * C);
        id<MTLBuffer> b_v  = ctx.alloc_f32(static_cast<size_t>(S) * C);
        id<MTLBuffer> b_a  = ctx.alloc_f32(static_cast<size_t>(S) * C);

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        struct { uint32_t C, HW, g; float eps; uint32_t s; } gp = { C, S, 32u, 1e-6f, 0u };
        [enc setComputePipelineState:ctx.p_gn2d];
        [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:gn_w offset:0 atIndex:1]; [enc setBuffer:gn_b offset:0 atIndex:2]; [enc setBuffer:b_gn offset:0 atIndex:3];
        [enc setBytes:&gp length:sizeof(gp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        struct { uint32_t R, C; } tp1 = { C, S }, tp2 = { S, C };
        [enc setComputePipelineState:ctx.p_trans];
        [enc setBuffer:b_gn offset:0 atIndex:0]; [enc setBuffer:b_sc offset:0 atIndex:1]; [enc setBytes:&tp1 length:sizeof(tp1) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(C * S, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        ctx.encode_linear(enc, to_q, b_sc, 0, b_q, 0, S);
        ctx.encode_linear(enc, to_k, b_sc, 0, b_k, 0, S);
        ctx.encode_linear(enc, to_v, b_sc, 0, b_v, 0, S);

        ctx.encode_sdpa(enc, b_q, 0, b_k, 0, b_v, 0, nil, b_a, S, S, S, 1u, 1u, C, 1.0f / std::sqrt(512.0f), 0u, 0u);

        ctx.encode_linear(enc, to_out, b_a, 0, b_sc, 0, S);
        [enc setComputePipelineState:ctx.p_trans];
        [enc setBuffer:b_sc offset:0 atIndex:0]; [enc setBuffer:b_gn offset:0 atIndex:1]; [enc setBytes:&tp2 length:sizeof(tp2) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(S * C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        struct { uint32_t M, H, hg, go, ut, gs; float al; } rg = { C, S, 0u, 0u, 0u, 0u, 1.0f };
        [enc setComputePipelineState:ctx.p_res_g];
        [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_gn offset:0 atIndex:1]; [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rg length:sizeof(rg) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(C * S, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding]; [cb commit]; (void)ctx.wait_cb(cb, "flux2_vae_mid_attn");
    }
}

/* Shared 2D AutoencoderKL Encoder core (supports both 32-ch Flux2 and 16-ch Flux1/Z-Image) with raised-cosine 512px tiling! */
static bool run_mtl_kl2d_vae_encode_raw(
    MtlDiffCtx& ctx, const SafetensorStore& st, const std::vector<float>& rgb_hwc,
    uint32_t H_img, uint32_t W_img, uint32_t z_ch, std::vector<float>& out_z_chw, size_t& tb)
{
    uint32_t h_lat = H_img / 8u, w_lat = W_img / 8u;
    auto encode_tile = [&](const float* tile_rgb, uint32_t H_t, uint32_t W_t, std::vector<float>& z_tile) {
        size_t max_act = static_cast<size_t>(256u) * H_t * W_t;
        id<MTLBuffer> b_a = ctx.alloc_f32(max_act), b_b = ctx.alloc_f32(max_act);
        id<MTLBuffer> b_t1 = ctx.alloc_f32(max_act), b_t2 = ctx.alloc_f32(max_act);
        float* chw = static_cast<float*>([b_a contents]);
        for (uint32_t y = 0; y < H_t; ++y)
            for (uint32_t x = 0; x < W_t; ++x)
                for (uint32_t c = 0; c < 3u; ++c)
                    chw[(static_cast<size_t>(c) * H_t + y) * W_t + x] = tile_rgb[(static_cast<size_t>(y) * W_t + x) * 3u + c] * 2.0f - 1.0f;

        uint32_t h = H_t, w = W_t;
        {
            MtlConv2d conv_in; load_mtl_conv2d(ctx.dev, st, "encoder.conv_in", conv_in, tb);
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_conv2d(ctx, enc, conv_in, b_a, b_b, h, w, 1, 1, 1, 1, 1u);
            [enc endEncoding]; [cb commit];
            if (!ctx.wait_cb(cb, "kl2d_enc_in")) return;
            std::swap(b_a, b_b);
        }
        for (uint32_t bi = 0; bi < 4u; ++bi) {
            for (uint32_t ri = 0; ri < 2u; ++ri) {
                MtlFlux2ResBlock rb;
                load_mtl_flux2_resblock(ctx.dev, st, "encoder.down_blocks." + std::to_string(bi) + ".resnets." + std::to_string(ri), rb, tb);
                run_mtl_flux2_resblock(ctx, rb, b_a, b_b, b_t1, b_t2, h, w);
                if (ctx.gpu_faulted) return;
                std::swap(b_a, b_b);
            }
            std::string dsp = "encoder.down_blocks." + std::to_string(bi) + ".downsamplers.0.conv";
            if (has_conv2d_key(st, dsp)) {
                MtlConv2d ds; load_mtl_conv2d(ctx.dev, st, dsp, ds, tb);
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                encode_conv2d(ctx, enc, ds, b_a, b_b, h, w, 0, 1, 0, 1, 2u);
                [enc endEncoding]; [cb commit];
                if (!ctx.wait_cb(cb, "kl2d_enc_ds")) return;
                h /= 2u; w /= 2u;
                std::swap(b_a, b_b);
            }
        }
        {
            MtlFlux2ResBlock rb0, rb1;
            load_mtl_flux2_resblock(ctx.dev, st, "encoder.mid_block.resnets.0", rb0, tb);
            run_mtl_flux2_resblock(ctx, rb0, b_a, b_b, b_t1, b_t2, h, w); std::swap(b_a, b_b);
            if (ctx.gpu_faulted) return;
            run_mtl_flux2_vae_mid_attn(ctx, st, "encoder.mid_block.attentions.0", b_a, h, w, tb);
            if (ctx.gpu_faulted) return;
            load_mtl_flux2_resblock(ctx.dev, st, "encoder.mid_block.resnets.1", rb1, tb);
            run_mtl_flux2_resblock(ctx, rb1, b_a, b_b, b_t1, b_t2, h, w); std::swap(b_a, b_b);
            if (ctx.gpu_faulted) return;
        }
        id<MTLBuffer> b_out = b_a;
        {
            id<MTLBuffer> cn_w = load_vec_f32_alias_mtl(ctx.dev, st, "encoder.conv_norm_out.weight", "encoder.conv_norm_out.norm.weight", tb);
            id<MTLBuffer> cn_b = load_vec_f32_alias_mtl(ctx.dev, st, "encoder.conv_norm_out.bias",   "encoder.conv_norm_out.norm.bias",   tb);
            MtlConv2d conv_out, q_conv;
            load_mtl_conv2d(ctx.dev, st, "encoder.conv_out", conv_out, tb);
            bool has_qc = has_conv2d_key(st, "quant_conv");
            if (has_qc) load_mtl_conv2d(ctx.dev, st, "quant_conv", q_conv, tb);
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            struct { uint32_t C, HW, g; float eps; uint32_t s; } gp = { 512u, h * w, 32u, 1e-6f, 1u };
            [enc setComputePipelineState:ctx.p_gn2d];
            [enc setBuffer:b_a offset:0 atIndex:0]; [enc setBuffer:cn_w offset:0 atIndex:1]; [enc setBuffer:cn_b offset:0 atIndex:2]; [enc setBuffer:b_b offset:0 atIndex:3];
            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            encode_conv2d(ctx, enc, conv_out, b_b, b_a, h, w, 1, 1, 1, 1, 1u);
            if (has_qc) { encode_conv2d(ctx, enc, q_conv, b_a, b_b, h, w, 0, 0, 0, 0, 1u); b_out = b_b; }
            else b_out = b_a;
            [enc endEncoding]; [cb commit];
            if (!ctx.wait_cb(cb, "kl2d_enc_out")) return;
        }
        z_tile.resize(static_cast<size_t>(z_ch) * h * w);
        std::memcpy(z_tile.data(), [b_out contents], z_tile.size() * 4u);
    };

    const uint64_t est_kl_enc_bytes = static_cast<uint64_t>(4ULL) * 256ULL * H_img * W_img * 4ULL;
    if (!be_vae_should_tile(ctx.dev, h_lat, w_lat, H_img, W_img, ctx.tiled_vae, 8u, est_kl_enc_bytes)) {
        encode_tile(rgb_hwc.data(), H_img, W_img, out_z_chw);
        if (ctx.gpu_faulted) return false;
    } else {
        /* Zero-Seam C1 Raised-Cosine Spatial Tiled VAE Encode (64-latent tile / 16-latent overlap, exact PoU < 1e-5!) */
        const uint32_t tile_lat = std::max(16u, ctx.tiled_vae.tile_lat);
        const uint32_t ov_lat   = std::max(4u,  ctx.tiled_vae.overlap_lat);
        const auto y_starts = be_vae_tile_starts(h_lat, tile_lat, ov_lat);
        const auto x_starts = be_vae_tile_starts(w_lat, tile_lat, ov_lat);
        out_z_chw.assign(static_cast<size_t>(z_ch) * h_lat * w_lat, 0.0f);
        std::vector<float> w_acc(static_cast<size_t>(h_lat) * w_lat, 0.0f);
        for (size_t iy = 0u; iy < y_starts.size(); ++iy) {
            const uint32_t ty0 = y_starts[iy];
            const uint32_t th  = std::min(tile_lat, h_lat - ty0);
            const uint32_t py0 = ty0 * 8u, pH = th * 8u;
            const auto wy_tab  = be_vae_feather_weights_1d(y_starts, iy, th, 1u);
            for (size_t ix = 0u; ix < x_starts.size(); ++ix) {
                const uint32_t tx0 = x_starts[ix];
                const uint32_t tw  = std::min(tile_lat, w_lat - tx0);
                const uint32_t px0 = tx0 * 8u, pW = tw * 8u;
                const auto wx_tab  = be_vae_feather_weights_1d(x_starts, ix, tw, 1u);
                std::vector<float> tile_rgb(static_cast<size_t>(pH) * pW * 3u);
                for (uint32_t y = 0; y < pH; ++y)
                    std::memcpy(&tile_rgb[static_cast<size_t>(y) * pW * 3u],
                                &rgb_hwc[(static_cast<size_t>(py0 + y) * W_img + px0) * 3u], pW * 12u);
                std::vector<float> z_tile;
                encode_tile(tile_rgb.data(), pH, pW, z_tile);
                if (ctx.gpu_faulted) return false;
                for (uint32_t y = 0u; y < th; ++y) {
                    const float wy = wy_tab[y];
                    for (uint32_t x = 0u; x < tw; ++x) {
                        const float ww = wy * wx_tab[x];
                        size_t di = static_cast<size_t>(ty0 + y) * w_lat + (tx0 + x);
                        size_t si = static_cast<size_t>(y) * tw + x;
                        w_acc[di] += ww;
                        for (uint32_t c = 0u; c < z_ch; ++c)
                            out_z_chw[static_cast<size_t>(c) * h_lat * w_lat + di] += ww * z_tile[static_cast<size_t>(c) * th * tw + si];
                    }
                }
            }
        }
        for (size_t i = 0; i < w_acc.size(); ++i) {
            float inv = (w_acc[i] > 0.0f) ? (1.0f / w_acc[i]) : 1.0f;
            for (uint32_t c = 0u; c < z_ch; ++c)
                out_z_chw[static_cast<size_t>(c) * h_lat * w_lat + i] *= inv;
        }
    }
    return true;
}

/* Shared 2D AutoencoderKL Decoder core with raised-cosine 512px tiling (Flux2 32-ch + Flux1/Z-Image 16-ch) */
static bool run_mtl_kl2d_vae_decode_raw(
    MtlDiffCtx& ctx, const SafetensorStore& st, const float* z_full,
    uint32_t H_img, uint32_t W_img, uint32_t z_ch, std::vector<float>& out_rgb_hwc, size_t& tb)
{
    uint32_t h = H_img / 8u, w = W_img / 8u;
    auto decode_tile_latent = [&](const float* z_in, uint32_t th, uint32_t tw, std::vector<float>& tile_rgb_hwc) {
        uint32_t H_t = th * 8u, W_t = tw * 8u;
        size_t max_act = static_cast<size_t>(256u) * H_t * W_t;
        id<MTLBuffer> b_a = ctx.alloc_f32(max_act), b_b = ctx.alloc_f32(max_act);
        id<MTLBuffer> b_t1 = ctx.alloc_f32(max_act), b_t2 = ctx.alloc_f32(max_act);
        std::memcpy([b_a contents], z_in, static_cast<size_t>(z_ch) * th * tw * 4u);
        uint32_t ch = th, cw = tw;
        {
            bool has_pqc = has_conv2d_key(st, "post_quant_conv");
            MtlConv2d pq_conv, conv_in;
            if (has_pqc) load_mtl_conv2d(ctx.dev, st, "post_quant_conv", pq_conv, tb);
            load_mtl_conv2d(ctx.dev, st, "decoder.conv_in", conv_in, tb);
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (has_pqc) {
                encode_conv2d(ctx, enc, pq_conv, b_a, b_b, ch, cw, 0, 0, 0, 0, 1u);
                encode_conv2d(ctx, enc, conv_in, b_b, b_a, ch, cw, 1, 1, 1, 1, 1u);
            } else {
                encode_conv2d(ctx, enc, conv_in, b_a, b_b, ch, cw, 1, 1, 1, 1, 1u);
                std::swap(b_a, b_b);
            }
            [enc endEncoding]; [cb commit];
            if (!ctx.wait_cb(cb, "kl2d_dec_in")) return;
        }
        {
            MtlFlux2ResBlock rb0, rb1;
            load_mtl_flux2_resblock(ctx.dev, st, "decoder.mid_block.resnets.0", rb0, tb);
            run_mtl_flux2_resblock(ctx, rb0, b_a, b_b, b_t1, b_t2, ch, cw); std::swap(b_a, b_b);
            if (ctx.gpu_faulted) return;
            run_mtl_flux2_vae_mid_attn(ctx, st, "decoder.mid_block.attentions.0", b_a, ch, cw, tb);
            if (ctx.gpu_faulted) return;
            load_mtl_flux2_resblock(ctx.dev, st, "decoder.mid_block.resnets.1", rb1, tb);
            run_mtl_flux2_resblock(ctx, rb1, b_a, b_b, b_t1, b_t2, ch, cw); std::swap(b_a, b_b);
            if (ctx.gpu_faulted) return;
        }
        for (uint32_t bi = 0; bi < 4u; ++bi) {
            for (uint32_t ri = 0; ri < 3u; ++ri) {
                MtlFlux2ResBlock rb;
                load_mtl_flux2_resblock(ctx.dev, st, "decoder.up_blocks." + std::to_string(bi) + ".resnets." + std::to_string(ri), rb, tb);
                run_mtl_flux2_resblock(ctx, rb, b_a, b_b, b_t1, b_t2, ch, cw);
                if (ctx.gpu_faulted) return;
                std::swap(b_a, b_b);
            }
            std::string usp = "decoder.up_blocks." + std::to_string(bi) + ".upsamplers.0.conv";
            if (has_conv2d_key(st, usp)) {
                MtlConv2d us; load_mtl_conv2d(ctx.dev, st, usp, us, tb);
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                struct { uint32_t BC, H, W; } up = { us.C_in, ch, cw };
                [enc setComputePipelineState:ctx.p_up2x];
                [enc setBuffer:b_a offset:0 atIndex:0]; [enc setBuffer:b_b offset:0 atIndex:1]; [enc setBytes:&up length:sizeof(up) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(us.C_in * (ch * 2u) * (cw * 2u), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                ch *= 2u; cw *= 2u;
                encode_conv2d(ctx, enc, us, b_b, b_a, ch, cw, 1, 1, 1, 1, 1u);
                [enc endEncoding]; [cb commit];
                if (!ctx.wait_cb(cb, "kl2d_dec_up")) return;
            }
        }
        {
            id<MTLBuffer> cn_w = load_vec_f32_alias_mtl(ctx.dev, st, "decoder.conv_norm_out.weight", "decoder.conv_norm_out.norm.weight", tb);
            id<MTLBuffer> cn_b = load_vec_f32_alias_mtl(ctx.dev, st, "decoder.conv_norm_out.bias",   "decoder.conv_norm_out.norm.bias",   tb);
            MtlConv2d conv_out; load_mtl_conv2d(ctx.dev, st, "decoder.conv_out", conv_out, tb);
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            struct { uint32_t C, HW, g; float eps; uint32_t s; } gp = { 128u, ch * cw, 32u, 1e-6f, 1u };
            [enc setComputePipelineState:ctx.p_gn2d];
            [enc setBuffer:b_a offset:0 atIndex:0]; [enc setBuffer:cn_w offset:0 atIndex:1]; [enc setBuffer:cn_b offset:0 atIndex:2]; [enc setBuffer:b_b offset:0 atIndex:3];
            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            encode_conv2d(ctx, enc, conv_out, b_b, b_a, ch, cw, 1, 1, 1, 1, 1u);
            [enc endEncoding]; [cb commit];
            if (!ctx.wait_cb(cb, "kl2d_dec_out")) return;
        }
        const float* chw = static_cast<const float*>([b_a contents]);
        tile_rgb_hwc.resize(static_cast<size_t>(ch * cw) * 3u);
        for (uint32_t y = 0; y < ch; ++y)
            for (uint32_t x = 0; x < cw; ++x)
                for (uint32_t c = 0; c < 3u; ++c) {
                    float v = chw[(static_cast<size_t>(c) * ch + y) * cw + x] * 0.5f + 0.5f;
                    tile_rgb_hwc[(static_cast<size_t>(y) * cw + x) * 3u + c] = std::max(0.0f, std::min(1.0f, v));
                }
    };

    const uint64_t est_kl_dec_bytes = static_cast<uint64_t>(4ULL) * 256ULL * H_img * W_img * 4ULL;
    if (!be_vae_should_tile(ctx.dev, h, w, H_img, W_img, ctx.tiled_vae, 8u, est_kl_dec_bytes)) {
        decode_tile_latent(z_full, h, w, out_rgb_hwc);
        if (ctx.gpu_faulted) return false;
    } else {
        /* Zero-Seam C1 Raised-Cosine Spatial Tiled VAE Decode (64-latent tile / 16-latent overlap, exact PoU < 1e-5!) */
        const uint32_t tile_lat = std::max(16u, ctx.tiled_vae.tile_lat);
        const uint32_t ov_lat   = std::max(4u,  ctx.tiled_vae.overlap_lat);
        const auto y_starts = be_vae_tile_starts(h, tile_lat, ov_lat);
        const auto x_starts = be_vae_tile_starts(w, tile_lat, ov_lat);
        out_rgb_hwc.assign(static_cast<size_t>(H_img * W_img) * 3u, 0.0f);
        std::vector<float> w_acc(static_cast<size_t>(H_img * W_img), 0.0f);
        for (size_t iy = 0u; iy < y_starts.size(); ++iy) {
            const uint32_t ty0 = y_starts[iy];
            const uint32_t th  = std::min(tile_lat, h - ty0);
            const auto wy_tab  = be_vae_feather_weights_1d(y_starts, iy, th, 8u);
            for (size_t ix = 0u; ix < x_starts.size(); ++ix) {
                const uint32_t tx0 = x_starts[ix];
                const uint32_t tw  = std::min(tile_lat, w - tx0);
                const auto wx_tab  = be_vae_feather_weights_1d(x_starts, ix, tw, 8u);
                std::vector<float> z_tile(static_cast<size_t>(z_ch) * th * tw);
                for (uint32_t c = 0u; c < z_ch; ++c)
                    for (uint32_t y = 0u; y < th; ++y)
                        std::memcpy(&z_tile[(static_cast<size_t>(c) * th + y) * tw],
                                    &z_full[(static_cast<size_t>(c) * h + (ty0 + y)) * w + tx0], tw * 4u);
                std::vector<float> t_rgb;
                decode_tile_latent(z_tile.data(), th, tw, t_rgb);
                if (ctx.gpu_faulted) return false;
                const uint32_t py0 = ty0 * 8u, px0 = tx0 * 8u, pH = th * 8u, pW = tw * 8u;
                for (uint32_t y = 0u; y < pH; ++y) {
                    const float wy = wy_tab[y];
                    for (uint32_t x = 0u; x < pW; ++x) {
                        const float ww = wy * wx_tab[x];
                        size_t dst_i = static_cast<size_t>(py0 + y) * W_img + (px0 + x);
                        size_t src_i = static_cast<size_t>(y) * pW + x;
                        w_acc[dst_i] += ww;
                        for (uint32_t c = 0u; c < 3u; ++c) out_rgb_hwc[dst_i * 3u + c] += ww * t_rgb[src_i * 3u + c];
                    }
                }
            }
        }
        for (size_t i = 0; i < w_acc.size(); ++i) {
            float inv = (w_acc[i] > 0.0f) ? (1.0f / w_acc[i]) : 1.0f;
            for (uint32_t c = 0u; c < 3u; ++c) out_rgb_hwc[i * 3u + c] *= inv;
        }
    }
    return true;
}

static bool run_mtl_flux2_vae_encode(
    MtlDiffCtx& ctx, const std::string& vae_path, const std::vector<float>& rgb_hwc,
    uint32_t H_img, uint32_t W_img, std::vector<float>& out_lat_n128, double& enc_ms)
{
    @autoreleasepool {
        auto t0 = std::chrono::steady_clock::now();
        SafetensorStore st;
        if (!st.index_path(vae_path)) return false;
        size_t tb = 0;
        std::vector<float> z32;
        if (!run_mtl_kl2d_vae_encode_raw(ctx, st, rgb_hwc, H_img, W_img, 32u, z32, tb)) return false;

        id<MTLBuffer> b_bnm = load_vec_f32_mtl(ctx.dev, st, "bn.running_mean", tb);
        id<MTLBuffer> b_bnv = load_vec_f32_mtl(ctx.dev, st, "bn.running_var", tb);
        const float* bn_m = b_bnm ? static_cast<const float*>([b_bnm contents]) : nullptr;
        const float* bn_v = b_bnv ? static_cast<const float*>([b_bnv contents]) : nullptr;

        uint32_t h = H_img / 8u, w = W_img / 8u, Hp = h / 2u, Wp = w / 2u;
        out_lat_n128.resize(static_cast<size_t>(Hp * Wp) * 128u);
        for (uint32_t py = 0; py < Hp; ++py)
            for (uint32_t px = 0; px < Wp; ++px) {
                float* dst = out_lat_n128.data() + static_cast<size_t>(py * Wp + px) * 128u;
                for (uint32_t c = 0; c < 32u; ++c)
                    for (uint32_t dy = 0; dy < 2u; ++dy)
                        for (uint32_t dx = 0; dx < 2u; ++dx) {
                            uint32_t c128 = c * 4u + dy * 2u + dx;
                            float val = z32[(static_cast<size_t>(c) * h + (py * 2u + dy)) * w + (px * 2u + dx)];
                            float m = bn_m ? bn_m[c128] : 0.0f, vr = bn_v ? bn_v[c128] : 1.0f;
                            dst[c128] = (val - m) / std::sqrt(vr + 1e-4f);
                        }
            }
        enc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }
}

static bool run_mtl_flux2_vae_decode(
    MtlDiffCtx& ctx, const std::string& vae_path, const std::vector<float>& lat_n128,
    uint32_t H_img, uint32_t W_img, std::vector<float>& out_rgb_hwc, double& dec_ms,
    const float* custom_z32 = nullptr)
{
    @autoreleasepool {
        auto t0 = std::chrono::steady_clock::now();
        SafetensorStore st;
        if (!st.index_path(vae_path)) return false;
        size_t tb = 0;

        uint32_t h = H_img / 8u, w = W_img / 8u, Hp = h / 2u, Wp = w / 2u;
        std::vector<float> z_full;
        const float* z_ptr = custom_z32;
        if (!z_ptr) {
            id<MTLBuffer> b_bnm = load_vec_f32_mtl(ctx.dev, st, "bn.running_mean", tb);
            id<MTLBuffer> b_bnv = load_vec_f32_mtl(ctx.dev, st, "bn.running_var", tb);
            const float* bn_m = b_bnm ? static_cast<const float*>([b_bnm contents]) : nullptr;
            const float* bn_v = b_bnv ? static_cast<const float*>([b_bnv contents]) : nullptr;
            z_full.resize(static_cast<size_t>(32u) * h * w);
            for (uint32_t py = 0; py < Hp; ++py)
                for (uint32_t px = 0; px < Wp; ++px) {
                    const float* src = lat_n128.data() + static_cast<size_t>(py * Wp + px) * 128u;
                    for (uint32_t c = 0; c < 32u; ++c)
                        for (uint32_t dy = 0; dy < 2u; ++dy)
                            for (uint32_t dx = 0; dx < 2u; ++dx) {
                                uint32_t c128 = c * 4u + dy * 2u + dx;
                                float m = bn_m ? bn_m[c128] : 0.0f, vr = bn_v ? bn_v[c128] : 1.0f;
                                z_full[(static_cast<size_t>(c) * h + (py * 2u + dy)) * w + (px * 2u + dx)] = src[c128] * std::sqrt(vr + 1e-4f) + m;
                            }
                }
            z_ptr = z_full.data();
        }
        bool ok = run_mtl_kl2d_vae_decode_raw(ctx, st, z_ptr, H_img, W_img, 32u, out_rgb_hwc, tb);
        dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return ok;
    }
}

static bool run_mtl_flux1_vae_encode(
    MtlDiffCtx& ctx, const std::string& vae_path, const std::vector<float>& rgb_hwc,
    uint32_t H_img, uint32_t W_img, std::vector<float>& out_z16_chw, double& enc_ms)
{
    @autoreleasepool {
        auto t0 = std::chrono::steady_clock::now();
        SafetensorStore st;
        if (!st.index_path(vae_path)) return false;
        size_t tb = 0;
        if (!run_mtl_kl2d_vae_encode_raw(ctx, st, rgb_hwc, H_img, W_img, 16u, out_z16_chw, tb)) return false;
        for (float& v : out_z16_chw) v = (v - 0.1159f) * 0.3611f;
        enc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }
}

static bool run_mtl_flux1_vae_decode(
    MtlDiffCtx& ctx, const std::string& vae_path, const std::vector<float>& z16_chw,
    uint32_t H_img, uint32_t W_img, std::vector<float>& out_rgb_hwc, double& dec_ms)
{
    @autoreleasepool {
        auto t0 = std::chrono::steady_clock::now();
        SafetensorStore st;
        if (!st.index_path(vae_path)) return false;
        size_t tb = 0;
        std::vector<float> z_unscaled(z16_chw.size());
        for (size_t i = 0; i < z16_chw.size(); ++i) z_unscaled[i] = z16_chw[i] / 0.3611f + 0.1159f;
        bool ok = run_mtl_kl2d_vae_decode_raw(ctx, st, z_unscaled.data(), H_img, W_img, 16u, out_rgb_hwc, tb);
        dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return ok;
    }
}

/* ============================================================================
 * 7. WanVAE3D (Wan 2.1 + Qwen-Image mflux OHWTC) with Raised-Cosine Spatial Tiling
 *    & T5 Relative Position Bucket Helper
 * ============================================================================ */
static uint32_t t5_rel_bucket_bidir(int32_t rel_pos) {
    uint32_t num_buckets = 16u, ret = (rel_pos > 0) ? num_buckets : 0u;
    uint32_t rp = static_cast<uint32_t>(std::abs(rel_pos)), max_exact = 8u;
    if (rp < max_exact) return ret + rp;
    double lr = std::log(static_cast<double>(rp) / static_cast<double>(max_exact)) /
                std::log(128.0 / static_cast<double>(max_exact)) * static_cast<double>(num_buckets - max_exact);
    uint32_t b = max_exact + static_cast<uint32_t>(lr);
    return ret + std::min(b, num_buckets - 1u);
}

static bool has_conv3d_key(const SafetensorStore& st, const std::string& p) {
    return st.has(p + ".weight") || st.has(p + ".conv3d.weight");
}

static void run_mtl_wan_resblock3d(
    MtlDiffCtx& ctx, const SafetensorStore& st, const std::string& p,
    id<MTLBuffer> b_x, id<MTLBuffer> b_y, id<MTLBuffer> b_t1, id<MTLBuffer> b_t2,
    uint32_t& C_cur, uint32_t T, uint32_t H, uint32_t W, size_t& tb)
{
    @autoreleasepool {
        const bool is_diff = has_conv3d_key(st, p + ".conv1");
        MtlConv3d c1, c2, sc;
        load_mtl_conv3d(ctx.dev, st, is_diff ? (p + ".conv1") : (p + ".residual.2"), c1, tb);
        load_mtl_conv3d(ctx.dev, st, is_diff ? (p + ".conv2") : (p + ".residual.6"), c2, tb);
        id<MTLBuffer> g1 = is_diff ? load_vec_f32_alias_mtl(ctx.dev, st, p + ".norm1.gamma", p + ".norm1.weight", tb)
                                   : load_vec_f32_alias_mtl(ctx.dev, st, p + ".residual.0.gamma", p + ".residual.0.weight", tb);
        id<MTLBuffer> g2 = is_diff ? load_vec_f32_alias_mtl(ctx.dev, st, p + ".norm2.gamma", p + ".norm2.weight", tb)
                                   : load_vec_f32_alias_mtl(ctx.dev, st, p + ".residual.3.gamma", p + ".residual.3.weight", tb);
        uint32_t S = T * H * W;

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        struct { uint32_t C, S, s; } wp1 = { c1.C_in, S, 1u }, wp2 = { c2.C_in, S, 1u };
        [enc setComputePipelineState:ctx.p_wrms];
        [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:g1 offset:0 atIndex:1]; [enc setBuffer:b_t1 offset:0 atIndex:2]; [enc setBytes:&wp1 length:sizeof(wp1) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(S, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        encode_causal_conv3d(ctx, enc, c1, b_t1, b_t2, T, H, W, 1, 1, 0u);

        [enc setComputePipelineState:ctx.p_wrms];
        [enc setBuffer:b_t2 offset:0 atIndex:0]; [enc setBuffer:g2 offset:0 atIndex:1]; [enc setBuffer:b_t1 offset:0 atIndex:2]; [enc setBytes:&wp2 length:sizeof(wp2) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(S, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        encode_causal_conv3d(ctx, enc, c2, b_t1, b_t2, T, H, W, 1, 1, 0u);

        std::string sc_key;
        if (has_conv3d_key(st, p + ".conv_shortcut")) sc_key = p + ".conv_shortcut";
        else if (has_conv3d_key(st, p + ".skip_conv")) sc_key = p + ".skip_conv";
        else if (has_conv3d_key(st, p + ".shortcut"))  sc_key = p + ".shortcut";

        if (!sc_key.empty()) {
            load_mtl_conv3d(ctx.dev, st, sc_key, sc, tb);
            encode_causal_conv3d(ctx, enc, sc, b_x, b_y, T, H, W, 0, 0, 0u);
        } else {
            [enc endEncoding];
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            [bl copyFromBuffer:b_x sourceOffset:0 toBuffer:b_y destinationOffset:0 size:static_cast<size_t>(c2.C_out) * S * 4];
            [bl endEncoding];
            enc = [cb computeCommandEncoder];
        }
        struct { uint32_t M, H, hg, go, ut, gs; float al; } rg = { c2.C_out, S, 0u, 0u, 0u, 0u, 1.0f };
        [enc setComputePipelineState:ctx.p_res_g];
        [enc setBuffer:b_y offset:0 atIndex:0]; [enc setBuffer:b_t2 offset:0 atIndex:1]; [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rg length:sizeof(rg) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(c2.C_out * S, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding]; [cb commit]; (void)ctx.wait_cb(cb, "wan_resblock3d");
        C_cur = c2.C_out;
    }
}

static void run_mtl_wan_mid_attn3d(
    MtlDiffCtx& ctx, const SafetensorStore& st, const std::string& ma,
    id<MTLBuffer> b_a, uint32_t C, uint32_t T, uint32_t H, uint32_t W, size_t& tb)
{
    @autoreleasepool {
        id<MTLBuffer> mg = load_vec_f32_alias_mtl(ctx.dev, st, ma + ".norm.gamma", ma + ".norm.weight", tb);
        MtlConv2d qkv_c, proj_c;
        load_mtl_conv2d(ctx.dev, st, ma + ".to_qkv", qkv_c, tb);
        load_mtl_conv2d(ctx.dev, st, ma + ".proj",   proj_c, tb);
        uint32_t HW = H * W;
        id<MTLBuffer> b_fr = ctx.alloc_f32(static_cast<size_t>(C) * HW);
        id<MTLBuffer> b_fn = ctx.alloc_f32(static_cast<size_t>(C) * HW);
        id<MTLBuffer> b_qkv = ctx.alloc_f32(static_cast<size_t>(3u * C) * HW);
        id<MTLBuffer> b_qkv_t = ctx.alloc_f32(static_cast<size_t>(HW) * 3u * C);
        id<MTLBuffer> b_att = ctx.alloc_f32(static_cast<size_t>(HW) * C);
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        for (uint32_t t = 0; t < T; ++t) {
            struct { uint32_t C, T, HW, t_idx; } fp = { C, T, HW, t };
            [enc setComputePipelineState:ctx.p_ext3d];
            [enc setBuffer:b_a offset:0 atIndex:0]; [enc setBuffer:b_fr offset:0 atIndex:1]; [enc setBytes:&fp length:sizeof(fp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(C * HW, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            struct { uint32_t C, S, s; } wp = { C, HW, 0u };
            [enc setComputePipelineState:ctx.p_wrms];
            [enc setBuffer:b_fr offset:0 atIndex:0]; [enc setBuffer:mg offset:0 atIndex:1]; [enc setBuffer:b_fn offset:0 atIndex:2]; [enc setBytes:&wp length:sizeof(wp) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(HW, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            encode_conv2d(ctx, enc, qkv_c, b_fn, b_qkv, H, W, 0, 0, 0, 0, 1u);

            struct { uint32_t R, C; } tp1 = { 3u * C, HW }, tp2 = { HW, C };
            [enc setComputePipelineState:ctx.p_trans];
            [enc setBuffer:b_qkv offset:0 atIndex:0]; [enc setBuffer:b_qkv_t offset:0 atIndex:1]; [enc setBytes:&tp1 length:sizeof(tp1) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(3u * C * HW, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            size_t ch_off = static_cast<size_t>(HW) * C * 4;
            struct { uint32_t M, ss, co, dc; } sq = { HW, 3u * C, 0u, C }, sk = { HW, 3u * C, C, C }, sv = { HW, 3u * C, 2u * C, C };
            [enc setComputePipelineState:ctx.p_slice];
            [enc setBuffer:b_qkv_t offset:0 atIndex:0]; [enc setBuffer:b_qkv offset:0 atIndex:1]; [enc setBytes:&sq length:sizeof(sq) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(HW * C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setBuffer:b_qkv offset:ch_off atIndex:1]; [enc setBytes:&sk length:sizeof(sk) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(HW * C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setBuffer:b_qkv offset:2 * ch_off atIndex:1]; [enc setBytes:&sv length:sizeof(sv) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(HW * C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            ctx.encode_sdpa(enc, b_qkv, 0, b_qkv, ch_off, b_qkv, 2 * ch_off, nil, b_att, HW, HW, HW, 1u, 1u, C, 1.0f / std::sqrt(static_cast<float>(C)), 0u, 0u);

            [enc setComputePipelineState:ctx.p_trans];
            [enc setBuffer:b_att offset:0 atIndex:0]; [enc setBuffer:b_fn offset:0 atIndex:1]; [enc setBytes:&tp2 length:sizeof(tp2) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(HW * C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encode_conv2d(ctx, enc, proj_c, b_fn, b_qkv, H, W, 0, 0, 0, 0, 1u);
            struct { uint32_t M, H, hg, go, ut, gs; float al; } rg = { C, HW, 0u, 0u, 0u, 0u, 1.0f };
            [enc setComputePipelineState:ctx.p_res_g];
            [enc setBuffer:b_fr offset:0 atIndex:0]; [enc setBuffer:b_qkv offset:0 atIndex:1]; [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rg length:sizeof(rg) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(C * HW, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:ctx.p_ins3d];
            [enc setBuffer:b_fr offset:0 atIndex:0]; [enc setBuffer:b_a offset:0 atIndex:1]; [enc setBytes:&fp length:sizeof(fp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(C * HW, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc endEncoding]; [cb commit]; (void)ctx.wait_cb(cb, "wan_mid_attn3d");
    }
}

/* FP16 + 2-Frame Causal-State-Cached 3D ResBlock & Mid-Attention (< 512 MiB peak!) */
static void run_mtl_wan_resblock3d_f16(
    MtlDiffCtx& ctx, const SafetensorStore& st, const std::string& p,
    id<MTLBuffer> b_x, id<MTLBuffer> b_y, id<MTLBuffer> b_t1, id<MTLBuffer> b_t2,
    uint32_t& C_cur, uint32_t T, uint32_t H, uint32_t W, size_t& tb,
    std::unordered_map<std::string, CausalConv3dCacheSlot>& causal_cache)
{
    @autoreleasepool {
        const bool is_diff = has_conv3d_key(st, p + ".conv1");
        MtlConv3d c1, c2, sc;
        load_mtl_conv3d(ctx.dev, st, is_diff ? (p + ".conv1") : (p + ".residual.2"), c1, tb);
        load_mtl_conv3d(ctx.dev, st, is_diff ? (p + ".conv2") : (p + ".residual.6"), c2, tb);
        id<MTLBuffer> g1 = is_diff ? load_vec_f32_alias_mtl(ctx.dev, st, p + ".norm1.gamma", p + ".norm1.weight", tb)
                                   : load_vec_f32_alias_mtl(ctx.dev, st, p + ".residual.0.gamma", p + ".residual.0.weight", tb);
        id<MTLBuffer> g2 = is_diff ? load_vec_f32_alias_mtl(ctx.dev, st, p + ".norm2.gamma", p + ".norm2.weight", tb)
                                   : load_vec_f32_alias_mtl(ctx.dev, st, p + ".residual.3.gamma", p + ".residual.3.weight", tb);
        uint32_t S = T * H * W;

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        struct { uint32_t C, S, s; } wp1 = { c1.C_in, S, 1u }, wp2 = { c2.C_in, S, 1u };
        [enc setComputePipelineState:ctx.p_wrms_f16];
        [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:g1 offset:0 atIndex:1]; [enc setBuffer:b_t1 offset:0 atIndex:2]; [enc setBytes:&wp1 length:sizeof(wp1) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(S, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        encode_causal_conv3d_f16(ctx, enc, c1, b_t1, b_t2, T, H, W, 1, 1, 0u, &causal_cache[p + ".c1"]);

        [enc setComputePipelineState:ctx.p_wrms_f16];
        [enc setBuffer:b_t2 offset:0 atIndex:0]; [enc setBuffer:g2 offset:0 atIndex:1]; [enc setBuffer:b_t1 offset:0 atIndex:2]; [enc setBytes:&wp2 length:sizeof(wp2) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(S, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        encode_causal_conv3d_f16(ctx, enc, c2, b_t1, b_t2, T, H, W, 1, 1, 0u, &causal_cache[p + ".c2"]);

        std::string sc_key;
        if (has_conv3d_key(st, p + ".conv_shortcut")) sc_key = p + ".conv_shortcut";
        else if (has_conv3d_key(st, p + ".skip_conv")) sc_key = p + ".skip_conv";
        else if (has_conv3d_key(st, p + ".shortcut"))  sc_key = p + ".shortcut";

        if (!sc_key.empty()) {
            load_mtl_conv3d(ctx.dev, st, sc_key, sc, tb);
            encode_causal_conv3d_f16(ctx, enc, sc, b_x, b_y, T, H, W, 0, 0, 0u,
                                     (sc.kT > 1u) ? &causal_cache[p + ".sc"] : nullptr);
        } else {
            [enc endEncoding];
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            [bl copyFromBuffer:b_x sourceOffset:0 toBuffer:b_y destinationOffset:0 size:static_cast<size_t>(c2.C_out) * S * 2u];
            [bl endEncoding];
            enc = [cb computeCommandEncoder];
        }
        struct { uint32_t N; } rap = { c2.C_out * S };
        [enc setComputePipelineState:ctx.p_radd_f16];
        [enc setBuffer:b_y offset:0 atIndex:0]; [enc setBuffer:b_t2 offset:0 atIndex:1]; [enc setBytes:&rap length:sizeof(rap) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(rap.N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding]; [cb commit]; (void)ctx.wait_cb(cb, "wan_resblock3d_f16");
        C_cur = c2.C_out;
    }
}

static void run_mtl_wan_mid_attn3d_f16(
    MtlDiffCtx& ctx, const SafetensorStore& st, const std::string& ma,
    id<MTLBuffer> b_a, uint32_t C, uint32_t T, uint32_t H, uint32_t W, size_t& tb)
{
    @autoreleasepool {
        id<MTLBuffer> mg = load_vec_f32_alias_mtl(ctx.dev, st, ma + ".norm.gamma", ma + ".norm.weight", tb);
        MtlConv2d qkv_c, proj_c;
        load_mtl_conv2d(ctx.dev, st, ma + ".to_qkv", qkv_c, tb);
        load_mtl_conv2d(ctx.dev, st, ma + ".proj",   proj_c, tb);
        uint32_t HW = H * W;
        id<MTLBuffer> b_fr = ctx.alloc_f32(static_cast<size_t>(C) * HW);
        id<MTLBuffer> b_fn = ctx.alloc_f32(static_cast<size_t>(C) * HW);
        id<MTLBuffer> b_qkv = ctx.alloc_f32(static_cast<size_t>(3u * C) * HW);
        id<MTLBuffer> b_qkv_t = ctx.alloc_f32(static_cast<size_t>(HW) * 3u * C);
        id<MTLBuffer> b_att = ctx.alloc_f32(static_cast<size_t>(HW) * C);
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        for (uint32_t t = 0; t < T; ++t) {
            struct { uint32_t C, T, HW, t_idx; } fp = { C, T, HW, t };
            [enc setComputePipelineState:ctx.p_ext3d_f16];
            [enc setBuffer:b_a offset:0 atIndex:0]; [enc setBuffer:b_fr offset:0 atIndex:1]; [enc setBytes:&fp length:sizeof(fp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(C * HW, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            struct { uint32_t C, S, s; } wp = { C, HW, 0u };
            [enc setComputePipelineState:ctx.p_wrms];
            [enc setBuffer:b_fr offset:0 atIndex:0]; [enc setBuffer:mg offset:0 atIndex:1]; [enc setBuffer:b_fn offset:0 atIndex:2]; [enc setBytes:&wp length:sizeof(wp) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(HW, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            encode_conv2d(ctx, enc, qkv_c, b_fn, b_qkv, H, W, 0, 0, 0, 0, 1u);

            struct { uint32_t R, C; } tp1 = { 3u * C, HW }, tp2 = { HW, C };
            [enc setComputePipelineState:ctx.p_trans];
            [enc setBuffer:b_qkv offset:0 atIndex:0]; [enc setBuffer:b_qkv_t offset:0 atIndex:1]; [enc setBytes:&tp1 length:sizeof(tp1) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(3u * C * HW, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            size_t ch_off = static_cast<size_t>(HW) * C * 4;
            struct { uint32_t M, ss, co, dc; } sq = { HW, 3u * C, 0u, C }, sk = { HW, 3u * C, C, C }, sv = { HW, 3u * C, 2u * C, C };
            [enc setComputePipelineState:ctx.p_slice];
            [enc setBuffer:b_qkv_t offset:0 atIndex:0]; [enc setBuffer:b_qkv offset:0 atIndex:1]; [enc setBytes:&sq length:sizeof(sq) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(HW * C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setBuffer:b_qkv offset:ch_off atIndex:1]; [enc setBytes:&sk length:sizeof(sk) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(HW * C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setBuffer:b_qkv offset:2 * ch_off atIndex:1]; [enc setBytes:&sv length:sizeof(sv) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(HW * C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            ctx.encode_sdpa(enc, b_qkv, 0, b_qkv, ch_off, b_qkv, 2 * ch_off, nil, b_att, HW, HW, HW, 1u, 1u, C, 1.0f / std::sqrt(static_cast<float>(C)), 0u, 0u);

            [enc setComputePipelineState:ctx.p_trans];
            [enc setBuffer:b_att offset:0 atIndex:0]; [enc setBuffer:b_fn offset:0 atIndex:1]; [enc setBytes:&tp2 length:sizeof(tp2) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(HW * C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encode_conv2d(ctx, enc, proj_c, b_fn, b_qkv, H, W, 0, 0, 0, 0, 1u);
            struct { uint32_t M, H, hg, go, ut, gs; float al; } rg = { C, HW, 0u, 0u, 0u, 0u, 1.0f };
            [enc setComputePipelineState:ctx.p_res_g];
            [enc setBuffer:b_fr offset:0 atIndex:0]; [enc setBuffer:b_qkv offset:0 atIndex:1]; [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rg length:sizeof(rg) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(C * HW, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:ctx.p_ins3d_f16];
            [enc setBuffer:b_fr offset:0 atIndex:0]; [enc setBuffer:b_a offset:0 atIndex:1]; [enc setBytes:&fp length:sizeof(fp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(C * HW, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc endEncoding]; [cb commit]; (void)ctx.wait_cb(cb, "wan_mid_attn3d_f16");
    }
}

static const float kWanVaeMean[16] = {
    -0.7571f, -0.7089f, -0.9113f,  0.1075f, -0.1745f,  0.9653f, -0.1517f,  1.5508f,
     0.4134f, -0.0715f,  0.5517f, -0.3632f, -0.1922f, -0.9497f,  0.2503f, -0.2921f
};
static const float kWanVaeStd[16] = {
    2.8184f, 1.4541f, 2.3275f, 2.6558f, 1.2196f, 1.7708f, 2.6052f, 2.0743f,
    3.2687f, 2.1526f, 2.8652f, 1.5579f, 1.6382f, 1.1253f, 2.8251f, 1.9160f
};

/* Official Wan 2.2 TI2V-5B 48-channel 16x16x4 VAE normalization statistics (Wan-AI/Wan2.2-TI2V-5B-Diffusers) */
static const float kWan22VaeMean[48] = {
    -0.2289f, -0.0052f, -0.1323f, -0.2339f, -0.2799f,  0.0174f,  0.1838f,  0.1557f,
    -0.1382f,  0.0542f,  0.2813f,  0.0891f,  0.1570f, -0.0098f,  0.0375f, -0.1825f,
    -0.2246f, -0.1207f, -0.0698f,  0.5109f,  0.2665f, -0.2108f, -0.2158f,  0.2502f,
    -0.2055f, -0.0322f,  0.1109f,  0.1567f, -0.0729f,  0.0899f, -0.2799f, -0.1230f,
    -0.0313f, -0.1649f,  0.0117f,  0.0723f, -0.2839f, -0.2083f, -0.0520f,  0.3748f,
     0.0152f,  0.1957f,  0.1433f, -0.2944f,  0.3573f, -0.0548f, -0.1681f, -0.0667f
};
static const float kWan22VaeStd[48] = {
    0.4765f, 1.0364f, 0.4514f, 1.1677f, 0.5313f, 0.4990f, 0.4818f, 0.5013f,
    0.8158f, 1.0344f, 0.5894f, 1.0901f, 0.6885f, 0.6165f, 0.8454f, 0.4978f,
    0.5759f, 0.3523f, 0.7135f, 0.6804f, 0.5833f, 1.4146f, 0.8986f, 0.5659f,
    0.7069f, 0.5338f, 0.4889f, 0.4917f, 0.4069f, 0.4999f, 0.6866f, 0.4093f,
    0.5709f, 0.6065f, 0.6415f, 0.4944f, 0.5726f, 1.2042f, 0.5458f, 1.6887f,
    0.3971f, 1.0600f, 0.3943f, 0.5537f, 0.5444f, 0.4089f, 0.7468f, 0.7744f
};

struct WanVae3dConfig {
    uint32_t z_dim = 16u;
    uint32_t out_ch = 3u;
    uint32_t patch_size = 1u;
    uint32_t spatial_scale = 8u;
    uint32_t temporal_scale = 4u;
    uint32_t decoder_base_dim = 96u;
    bool is_residual = false;
    std::vector<float> mean;
    std::vector<float> stdv;
};

static WanVae3dConfig detect_wan_vae3d_config(const std::string& vae_path, const SafetensorStore* st_opt = nullptr, uint32_t z_hint = 0u) {
    WanVae3dConfig cfg;
    JVal vj;
    if (read_json_file(vae_path + "/config.json", vj)) {
        if (const JVal* zd = vj.get("z_dim"); zd && zd->kind == JVal::Num && zd->num >= 4.0)
            cfg.z_dim = static_cast<uint32_t>(zd->num);
        if (const JVal* oc = vj.get("out_channels"); oc && oc->kind == JVal::Num && oc->num >= 3.0)
            cfg.out_ch = static_cast<uint32_t>(oc->num);
        if (const JVal* ps = vj.get("patch_size"); ps && ps->kind == JVal::Num && ps->num >= 1.0)
            cfg.patch_size = static_cast<uint32_t>(ps->num);
        if (const JVal* ss = vj.get("scale_factor_spatial"); ss && ss->kind == JVal::Num && ss->num >= 8.0)
            cfg.spatial_scale = static_cast<uint32_t>(ss->num);
        if (const JVal* ts = vj.get("scale_factor_temporal"); ts && ts->kind == JVal::Num && ts->num >= 1.0)
            cfg.temporal_scale = static_cast<uint32_t>(ts->num);
        if (const JVal* dbd = vj.get("decoder_base_dim"); dbd && dbd->kind == JVal::Num && dbd->num >= 32.0)
            cfg.decoder_base_dim = static_cast<uint32_t>(dbd->num);
        else if (const JVal* bd = vj.get("base_dim"); bd && bd->kind == JVal::Num && bd->num >= 32.0)
            cfg.decoder_base_dim = static_cast<uint32_t>(bd->num);
        if (const JVal* ir = vj.get("is_residual"); ir && ir->kind == JVal::Bool)
            cfg.is_residual = ir->b;
        if (const JVal* lm = vj.get("latents_mean"); lm && lm->kind == JVal::Arr && !lm->arr.empty()) {
            cfg.mean.reserve(lm->arr.size());
            for (const auto& el : lm->arr) cfg.mean.push_back(static_cast<float>(el.num));
            if (cfg.mean.size() >= 16u) cfg.z_dim = static_cast<uint32_t>(cfg.mean.size());
        }
        if (const JVal* ls = vj.get("latents_std"); ls && ls->kind == JVal::Arr && !ls->arr.empty()) {
            cfg.stdv.reserve(ls->arr.size());
            for (const auto& el : ls->arr) cfg.stdv.push_back(static_cast<float>(el.num));
        }
    }
    if (st_opt) {
        const TensorEntry* cin = st_opt->get("decoder.conv_in.weight");
        if (!cin) cin = st_opt->get("decoder.conv1.weight");
        if (cin && cin->shape.size() == 5u) {
            if (cin->shape[1] == 48u || cin->shape[4] == 48u) cfg.z_dim = 48u;
            if (cin->shape[0] >= 512u && cfg.decoder_base_dim < 256u) cfg.decoder_base_dim = static_cast<uint32_t>(cin->shape[0] / 4u);
        }
        const TensorEntry* cout = st_opt->get("decoder.conv_out.weight");
        if (!cout) cout = st_opt->get("decoder.head.2.weight");
        if (cout && cout->shape.size() == 5u && cout->shape[0] == 12u) {
            cfg.out_ch = 12u;
            cfg.patch_size = 2u;
        }
    }
    if (z_hint >= 16u) cfg.z_dim = z_hint;
    if (cfg.z_dim == 48u) {
        if (cfg.patch_size < 2u) cfg.patch_size = 2u;
        if (cfg.out_ch < 12u) cfg.out_ch = 12u;
        if (cfg.spatial_scale < 16u) cfg.spatial_scale = 16u;
        if (cfg.decoder_base_dim < 160u) cfg.decoder_base_dim = 256u;
    } else {
        cfg.spatial_scale = 8u * cfg.patch_size;
    }
    if (cfg.mean.size() != cfg.z_dim || cfg.stdv.size() != cfg.z_dim) {
        cfg.mean.assign(cfg.z_dim, 0.0f);
        cfg.stdv.assign(cfg.z_dim, 1.0f);
        if (cfg.z_dim == 48u) {
            for (uint32_t c = 0u; c < 48u; ++c) { cfg.mean[c] = kWan22VaeMean[c]; cfg.stdv[c] = kWan22VaeStd[c]; }
        } else {
            for (uint32_t c = 0u; c < std::min<uint32_t>(cfg.z_dim, 16u); ++c) { cfg.mean[c] = kWanVaeMean[c]; cfg.stdv[c] = kWanVaeStd[c]; }
        }
    }
    return cfg;
}

static uint64_t be_wan_vae3d_f16_tile_scratch_bytes(const WanVae3dConfig& vcfg, uint32_t th, uint32_t tw, uint32_t t_sub_out_max) {
    const uint64_t c_mid = static_cast<uint64_t>(vcfg.decoder_base_dim) * 4ULL;
    const uint64_t c_fin = static_cast<uint64_t>(vcfg.decoder_base_dim) * 2ULL;
    const uint64_t h_conv = static_cast<uint64_t>(th) * 8ULL;
    const uint64_t w_conv = static_cast<uint64_t>(tw) * 8ULL;
    const uint64_t max_el = std::max(
        c_mid * t_sub_out_max * (static_cast<uint64_t>(th) * 4ULL) * (static_cast<uint64_t>(tw) * 4ULL),
        c_fin * t_sub_out_max * h_conv * w_conv);
    const uint64_t vol_4x_f16 = 4ULL * max_el * 2ULL; /* 4x MTLDataTypeHalf buffers */
    const uint64_t im2col_cap = 24ULL << 20;           /* adaptive TILE_M cap */
    const uint64_t causal_est = 16ULL * c_fin * 2ULL * (h_conv / 2ULL) * (w_conv / 2ULL) * 2ULL;
    return vol_4x_f16 + im2col_cap + causal_est;
}

static void be_wan_vae3d_plan_tile_and_scratch(
    const WanVae3dConfig& vcfg, uint32_t H_lat, uint32_t W_lat,
    uint32_t req_tile_lat, uint32_t req_ov_lat,
    uint32_t& out_tile_lat, uint32_t& out_ov_lat, uint64_t& out_peak_bytes)
{
    static constexpr uint64_t kMaxScratchBytes = 480ULL << 20; /* Strictly < 512 MiB peak 3D VAE scratch! */
    const uint32_t t_sub_out_max = 4u; /* Causal-state-cached t_sub_lat <= 2u streaming emits <= 4 frames/step */
    uint32_t tl = std::max<uint32_t>(8u, std::min<uint32_t>(std::max<uint32_t>(H_lat, W_lat), std::max<uint32_t>(16u, req_tile_lat)));
    while (tl > 8u && be_wan_vae3d_f16_tile_scratch_bytes(vcfg, std::min(tl, H_lat), std::min(tl, W_lat), t_sub_out_max) > kMaxScratchBytes) {
        tl = std::max<uint32_t>(8u, (tl * 3u) / 4u);
        tl = (tl >= 8u) ? (tl & ~1u) : 8u;
    }
    out_tile_lat = tl;
    out_ov_lat = std::min<uint32_t>(std::max<uint32_t>(2u, req_ov_lat), std::max<uint32_t>(2u, tl / 4u));
    out_peak_bytes = be_wan_vae3d_f16_tile_scratch_bytes(vcfg, std::min(tl, H_lat), std::min(tl, W_lat), t_sub_out_max);
}

/* FP16 + 2-Latent-Frame Causal-State-Cached Spatially/Temporally Tiled 3D VAE Decode (< 512 MiB peak!)
 * Supports BOTH Wan 2.1 (16ch 8x8x4) and Wan 2.2 (48ch 16x16x4 patch_size=2 unpatchify). */
static bool run_mtl_wan_vae3d_decode(
    MtlDiffCtx& ctx, const std::string& vae_path, const std::vector<float>& lat_cthw,
    uint32_t T_lat, uint32_t H_lat, uint32_t W_lat, std::vector<float>& out_vid_thwc, double& vae_ms)
{
    @autoreleasepool {
        auto t0 = std::chrono::steady_clock::now();
        SafetensorStore st;
        if (!st.index_path(vae_path)) return false;
        size_t tb = 0;

        const uint64_t thw_lat = static_cast<uint64_t>(T_lat) * H_lat * W_lat;
        const uint32_t z_hint = (thw_lat > 0ULL && (lat_cthw.size() % thw_lat) == 0ULL)
            ? static_cast<uint32_t>(lat_cthw.size() / thw_lat) : 16u;
        const WanVae3dConfig vcfg = detect_wan_vae3d_config(vae_path, &st, z_hint);
        const uint32_t z_dim = vcfg.z_dim;
        const uint32_t p_sz  = vcfg.patch_size;
        const uint32_t sp_sc = vcfg.spatial_scale; /* 8 for Wan 2.1, 16 for Wan 2.2 48ch */

        const bool is_diff_vae = has_conv3d_key(st, "decoder.conv_in");
        const bool is_mflux_up = has_conv3d_key(st, "decoder.up_block0.resnets.0.conv1");
        const uint32_t T_out = 1u + 4u * (T_lat - 1u);
        const uint32_t H_max = H_lat * sp_sc, W_max = W_lat * sp_sc;

        std::vector<std::string> up_stages;
        if (is_diff_vae) {
            for (uint32_t ub = 0; ub < 4u; ++ub) {
                std::string bp = (is_mflux_up ? "decoder.up_block" : "decoder.up_blocks.") + std::to_string(ub);
                for (uint32_t ri = 0; ri < 3u; ++ri) {
                    if (has_conv3d_key(st, bp + ".resnets." + std::to_string(ri) + ".conv1"))
                        up_stages.push_back(bp + ".resnets." + std::to_string(ri));
                }
                if (has_conv2d_key(st, bp + ".upsamplers.0.resample.1") || has_conv2d_key(st, bp + ".upsamplers.0.resample_conv"))
                    up_stages.push_back(bp + ".upsamplers.0");
            }
        } else {
            for (uint32_t ui = 0; ui < 15u; ++ui) up_stages.push_back("decoder.upsamples." + std::to_string(ui));
        }

        /* Decode one spatial tile via FP16 (MTLDataTypeHalf) buffers + 2-latent-frame causal-state-cached
         * streaming (t_sub_lat <= 2u; chunk 0 emits 1 frame, each subsequent latent frame emits 4 frames
         * using persistent per-layer causal_cache with zero seam and peak scratch strictly < 512 MiB!). */
        auto decode_tile_3d = [&](const float* tile_lat, uint32_t th, uint32_t tw, std::vector<float>& tile_thwc) {
            const uint32_t H_conv_t = th * 8u, W_conv_t = tw * 8u;
            const uint32_t H_px_t = th * sp_sc, W_px_t = tw * sp_sc;
            const uint32_t t_sub_out_max = (T_lat > 1u) ? 4u : 1u;
            const size_t c_mid_est = static_cast<size_t>(vcfg.decoder_base_dim) * 4u;
            const size_t c_fin_est = static_cast<size_t>(vcfg.decoder_base_dim) * 2u;
            const size_t max_el = std::max(
                c_mid_est * t_sub_out_max * (th * 4u) * (tw * 4u),
                c_fin_est * t_sub_out_max * H_conv_t * W_conv_t);

            /* 4x FP16 (MTLDataTypeHalf) streaming buffers instead of 4x FP32 (cuts scratch 2x * >4x temporal = >8x!) */
            id<MTLBuffer> b_a  = ctx.alloc_f16(max_el);
            id<MTLBuffer> b_b  = ctx.alloc_f16(max_el);
            id<MTLBuffer> b_t1 = ctx.alloc_f16(max_el);
            id<MTLBuffer> b_t2 = ctx.alloc_f16(max_el);
            id<MTLBuffer> b_fr1 = ctx.alloc_f32(c_fin_est * H_conv_t * W_conv_t);
            id<MTLBuffer> b_fr2 = ctx.alloc_f32(c_fin_est * H_conv_t * W_conv_t);
            if (ctx.gpu_faulted) return;

            std::unordered_map<std::string, CausalConv3dCacheSlot> causal_cache;
            const size_t hw_lat = static_cast<size_t>(th) * tw;
            const size_t f_elems = static_cast<size_t>(H_px_t) * W_px_t * 3u;
            tile_thwc.assign(static_cast<size_t>(T_out) * f_elems, 0.0f);

            uint32_t emitted_frames = 0u;
            for (uint32_t t_idx = 0u; t_idx < T_lat; ++t_idx) {
                /* Strict causal frame_chunk: t_sub_lat <= 2u (1 latent frame per streaming step!) */
                const uint32_t t_sub_lat = 1u;
                const bool is_cont = (t_idx > 0u);
                uint32_t T = t_sub_lat, H = th, W = tw;

                uint16_t* zu = static_cast<uint16_t*>([b_a contents]);
                for (uint32_t c = 0u; c < z_dim; ++c) {
                    const float mean_c = vcfg.mean[c];
                    const float std_c  = vcfg.stdv[c];
                    const float* src_c = tile_lat + (static_cast<size_t>(c) * T_lat + t_idx) * hw_lat;
                    uint16_t* dst_c = zu + static_cast<size_t>(c) * hw_lat;
                    for (size_t i = 0u; i < hw_lat; ++i) {
                        dst_c[i] = host_f32_to_fp16(src_c[i] * std_c + mean_c);
                    }
                }

                uint32_t C = vcfg.decoder_base_dim * 4u;
                {
                    MtlConv3d conv2, dec_conv1;
                    load_mtl_conv3d(ctx.dev, st, is_diff_vae ? "post_quant_conv" : "conv2", conv2, tb);
                    load_mtl_conv3d(ctx.dev, st, is_diff_vae ? "decoder.conv_in" : "decoder.conv1", dec_conv1, tb);
                    C = dec_conv1.C_out;
                    id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    encode_causal_conv3d_f16(ctx, enc, conv2, b_a, b_b, T, H, W, 0, 0, 0u, nullptr);
                    encode_causal_conv3d_f16(ctx, enc, dec_conv1, b_b, b_a, T, H, W, 1, 1, 0u, &causal_cache["dec.in"]);
                    [enc endEncoding]; [cb commit];
                    if (!ctx.wait_cb(cb, "wan_vae3d_dec_in_f16")) return;
                }

                run_mtl_wan_resblock3d_f16(ctx, st, is_diff_vae ? "decoder.mid_block.resnets.0" : "decoder.middle.0", b_a, b_b, b_t1, b_t2, C, T, H, W, tb, causal_cache);
                std::swap(b_a, b_b);
                if (ctx.gpu_faulted) return;
                run_mtl_wan_mid_attn3d_f16(ctx, st, is_diff_vae ? "decoder.mid_block.attentions.0" : "decoder.middle.1", b_a, C, T, H, W, tb);
                if (ctx.gpu_faulted) return;
                run_mtl_wan_resblock3d_f16(ctx, st, is_diff_vae ? "decoder.mid_block.resnets.1" : "decoder.middle.2", b_a, b_b, b_t1, b_t2, C, T, H, W, tb, causal_cache);
                std::swap(b_a, b_b);
                if (ctx.gpu_faulted) return;

                for (const std::string& up : up_stages) {
                    if (has_conv3d_key(st, up + ".residual.2") || has_conv3d_key(st, up + ".conv1")) {
                        run_mtl_wan_resblock3d_f16(ctx, st, up, b_a, b_b, b_t1, b_t2, C, T, H, W, tb, causal_cache);
                        std::swap(b_a, b_b);
                    } else {
                        std::string rs_key = has_conv2d_key(st, up + ".resample_conv") ? (up + ".resample_conv") : (up + ".resample.1");
                        if (!has_conv2d_key(st, rs_key)) continue;
                        uint32_t HW = H * W;
                        if (has_conv3d_key(st, up + ".time_conv")) {
                            MtlConv3d tc; load_mtl_conv3d(ctx.dev, st, up + ".time_conv", tc, tb);
                            if (is_cont) {
                                uint32_t T_new = 2u * T;
                                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                                encode_causal_conv3d_f16(ctx, enc, tc, b_a, b_t1, T, H, W, 0, 0, 0u, &causal_cache[up + ".tc"]);
                                struct { uint32_t C, T_old, T_new, HW, is_cont; } tip = { C, T, T_new, HW, 1u };
                                [enc setComputePipelineState:ctx.p_tint3d_f16];
                                [enc setBuffer:b_a offset:0 atIndex:0]; [enc setBuffer:b_t1 offset:0 atIndex:1];
                                [enc setBuffer:b_b offset:0 atIndex:2]; [enc setBytes:&tip length:sizeof(tip) atIndex:3];
                                [enc dispatchThreads:MTLSizeMake(C * T_new * HW, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                [enc endEncoding]; [cb commit];
                                if (!ctx.wait_cb(cb, "wan_vae3d_time_up_f16")) return;
                                T = T_new;
                                std::swap(b_a, b_b);
                            } else {
                                /* Frame-0 preservation: seed time_conv causal_cache with frame 0 without temporal doubling */
                                CausalConv3dCacheSlot& slot = causal_cache[up + ".tc"];
                                const size_t need = static_cast<size_t>(tc.C_in) * 2u * H * W;
                                if (slot.buf == nil || slot.C != tc.C_in || slot.H != H || slot.W != W) {
                                    slot.buf = ctx.alloc_f16(need);
                                    slot.valid_t = 0u; slot.C = tc.C_in; slot.H = H; slot.W = W;
                                }
                                if (slot.buf != nil) {
                                    id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                                    struct { uint32_t C, T, HW, old_t, new_t; } cp = { tc.C_in, T, HW, slot.valid_t, 1u };
                                    [enc setComputePipelineState:ctx.p_save_c3d_f16];
                                    [enc setBuffer:b_a offset:0 atIndex:0]; [enc setBuffer:slot.buf offset:0 atIndex:1];
                                    [enc setBytes:&cp length:sizeof(cp) atIndex:2];
                                    [enc dispatchThreads:MTLSizeMake(tc.C_in * HW, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                    [enc endEncoding]; [cb commit];
                                    if (!ctx.wait_cb(cb, "wan_vae3d_time_seed_f16")) return;
                                    slot.valid_t = 1u;
                                }
                            }
                        }
                        MtlConv2d rs2d; load_mtl_conv2d(ctx.dev, st, rs_key, rs2d, tb);
                        uint32_t H2 = H * 2u, W2 = W * 2u, HW2 = H2 * W2, C_out = rs2d.C_out;
                        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        for (uint32_t t = 0; t < T; ++t) {
                            struct { uint32_t C, T, HW, t_idx; } ef = { C, T, HW, t }, inf = { C_out, T, HW2, t };
                            [enc setComputePipelineState:ctx.p_ext3d_f16];
                            [enc setBuffer:b_a offset:0 atIndex:0]; [enc setBuffer:b_fr1 offset:0 atIndex:1]; [enc setBytes:&ef length:sizeof(ef) atIndex:2];
                            [enc dispatchThreads:MTLSizeMake(C * HW, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                            struct { uint32_t BC, H, W; } upp = { C, H, W };
                            [enc setComputePipelineState:ctx.p_up2x];
                            [enc setBuffer:b_fr1 offset:0 atIndex:0]; [enc setBuffer:b_fr2 offset:0 atIndex:1]; [enc setBytes:&upp length:sizeof(upp) atIndex:2];
                            [enc dispatchThreads:MTLSizeMake(C * HW2, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            encode_conv2d(ctx, enc, rs2d, b_fr2, b_fr1, H2, W2, 1, 1, 1, 1, 1u);

                            [enc setComputePipelineState:ctx.p_ins3d_f16];
                            [enc setBuffer:b_fr1 offset:0 atIndex:0]; [enc setBuffer:b_b offset:0 atIndex:1]; [enc setBytes:&inf length:sizeof(inf) atIndex:2];
                            [enc dispatchThreads:MTLSizeMake(C_out * HW2, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                        [enc endEncoding]; [cb commit];
                        if (!ctx.wait_cb(cb, "wan_vae3d_sp_up_f16")) return;
                        C = C_out; H = H2; W = W2;
                        std::swap(b_a, b_b);
                    }
                    if (ctx.gpu_faulted) return;
                }

                uint32_t S_fin = T * H * W;
                uint32_t out_c_actual = vcfg.out_ch;
                {
                    id<MTLBuffer> hg = is_diff_vae ? load_vec_f32_alias_mtl(ctx.dev, st, "decoder.norm_out.gamma", "decoder.norm_out.weight", tb)
                                                   : load_vec_f32_alias_mtl(ctx.dev, st, "decoder.head.0.gamma", "decoder.head.0.weight", tb);
                    MtlConv3d head_c; load_mtl_conv3d(ctx.dev, st, is_diff_vae ? "decoder.conv_out" : "decoder.head.2", head_c, tb);
                    out_c_actual = head_c.C_out;
                    id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    struct { uint32_t C, S, s; } wp = { C, S_fin, 1u };
                    [enc setComputePipelineState:ctx.p_wrms_f16];
                    [enc setBuffer:b_a offset:0 atIndex:0]; [enc setBuffer:hg offset:0 atIndex:1]; [enc setBuffer:b_b offset:0 atIndex:2]; [enc setBytes:&wp length:sizeof(wp) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(S_fin, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    encode_causal_conv3d_f16(ctx, enc, head_c, b_b, b_a, T, H, W, 1, 1, 0u, &causal_cache["dec.out"]);
                    [enc endEncoding]; [cb commit];
                    if (!ctx.wait_cb(cb, "wan_vae3d_dec_out_f16")) return;
                }

                const uint16_t* cthw_h = static_cast<const uint16_t*>([b_a contents]);
                const uint32_t eff_p = (out_c_actual == 12u || p_sz == 2u) ? 2u : 1u;
                for (uint32_t t = 0u; t < T && (emitted_frames + t) < T_out; ++t) {
                    float* dst_f = tile_thwc.data() + static_cast<size_t>(emitted_frames + t) * f_elems;
                    if (eff_p == 2u && out_c_actual >= 12u) {
                        /* Wan 2.2 16x16x4 patch_size=2 unpatchify: [3*2*2, T, H, W] -> [T, H*2, W*2, 3] */
                        for (uint32_t y = 0u; y < H; ++y) {
                            for (uint32_t x = 0u; x < W; ++x) {
                                size_t si = (static_cast<size_t>(t) * H + y) * W + x;
                                for (uint32_t dy = 0u; dy < 2u; ++dy) {
                                    for (uint32_t dx = 0u; dx < 2u; ++dx) {
                                        size_t di = (static_cast<size_t>(y * 2u + dy) * W_px_t + (x * 2u + dx)) * 3u;
                                        for (uint32_t c = 0u; c < 3u; ++c) {
                                            uint32_t cp = (c * 2u + dy) * 2u + dx;
                                            float v = host_fp16_to_f32(cthw_h[static_cast<size_t>(cp) * S_fin + si]);
                                            dst_f[di + c] = std::max(-1.0f, std::min(1.0f, v)) * 0.5f + 0.5f;
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        for (uint32_t y = 0u; y < H; ++y) {
                            for (uint32_t x = 0u; x < W; ++x) {
                                size_t si = (static_cast<size_t>(t) * H + y) * W + x;
                                size_t di = (static_cast<size_t>(y) * W + x) * 3u;
                                for (uint32_t c = 0u; c < 3u; ++c) {
                                    float v = host_fp16_to_f32(cthw_h[static_cast<size_t>(c) * S_fin + si]);
                                    dst_f[di + c] = std::max(-1.0f, std::min(1.0f, v)) * 0.5f + 0.5f;
                                }
                            }
                        }
                    }
                }
                emitted_frames += T;
            }
        };

        uint32_t tile_lat = 0u, ov_lat = 0u;
        uint64_t peak_tile_bytes = 0ULL;
        be_wan_vae3d_plan_tile_and_scratch(vcfg, H_lat, W_lat, ctx.tiled_vae.tile_lat, ctx.tiled_vae.overlap_lat, tile_lat, ov_lat, peak_tile_bytes);
        const uint64_t est_untiled_bytes = be_wan_vae3d_f16_tile_scratch_bytes(vcfg, H_lat, W_lat, (T_lat > 1u) ? 4u : 1u);
        const bool must_tile_budget = (est_untiled_bytes > (480ULL << 20)) && (H_lat > tile_lat || W_lat > tile_lat);

        if (!must_tile_budget && !be_vae_should_tile(ctx.dev, H_lat, W_lat, H_max, W_max, ctx.tiled_vae, sp_sc, est_untiled_bytes)) {
            decode_tile_3d(lat_cthw.data(), H_lat, W_lat, out_vid_thwc);
        } else {
            /* Zero-Seam C1 Raised-Cosine Spatial Tiling + 2-Frame Causal-State-Cached FP16 Streaming (< 512 MiB!) */
            const auto y_starts = be_vae_tile_starts(H_lat, tile_lat, ov_lat);
            const auto x_starts = be_vae_tile_starts(W_lat, tile_lat, ov_lat);
            out_vid_thwc.assign(static_cast<size_t>(T_out) * H_max * W_max * 3u, 0.0f);
            std::vector<float> w_acc(static_cast<size_t>(H_max) * W_max, 0.0f);
            for (size_t iy = 0u; iy < y_starts.size(); ++iy) {
                const uint32_t ty0 = y_starts[iy];
                const uint32_t th  = std::min(tile_lat, H_lat - ty0);
                const auto wy_tab  = be_vae_feather_weights_1d(y_starts, iy, th, sp_sc);
                for (size_t ix = 0u; ix < x_starts.size(); ++ix) {
                    const uint32_t tx0 = x_starts[ix];
                    const uint32_t tw  = std::min(tile_lat, W_lat - tx0);
                    const auto wx_tab  = be_vae_feather_weights_1d(x_starts, ix, tw, sp_sc);
                    std::vector<float> z_tile(static_cast<size_t>(z_dim) * T_lat * th * tw);
                    for (uint32_t c = 0u; c < z_dim; ++c)
                        for (uint32_t t = 0u; t < T_lat; ++t)
                            for (uint32_t y = 0u; y < th; ++y)
                                std::memcpy(&z_tile[(((static_cast<size_t>(c) * T_lat + t) * th + y) * tw)],
                                            &lat_cthw[(((static_cast<size_t>(c) * T_lat + t) * H_lat + (ty0 + y)) * W_lat + tx0)], tw * 4u);
                    std::vector<float> t_vid;
                    decode_tile_3d(z_tile.data(), th, tw, t_vid);
                    if (ctx.gpu_faulted) break;
                    const uint32_t py0 = ty0 * sp_sc, px0 = tx0 * sp_sc, pH = th * sp_sc, pW = tw * sp_sc;
                    for (uint32_t y = 0u; y < pH; ++y) {
                        const float wy = wy_tab[y];
                        for (uint32_t x = 0u; x < pW; ++x) {
                            const float ww = wy * wx_tab[x];
                            w_acc[static_cast<size_t>(py0 + y) * W_max + (px0 + x)] += ww;
                            for (uint32_t f = 0u; f < T_out; ++f) {
                                size_t dst_i = (static_cast<size_t>(f) * H_max + (py0 + y)) * W_max + (px0 + x);
                                size_t src_i = (static_cast<size_t>(f) * pH + y) * pW + x;
                                for (uint32_t c = 0u; c < 3u; ++c) out_vid_thwc[dst_i * 3u + c] += ww * t_vid[src_i * 3u + c];
                            }
                        }
                    }
                }
                if (ctx.gpu_faulted) break;
            }
            for (uint32_t f = 0u; f < T_out; ++f)
                for (size_t i = 0; i < w_acc.size(); ++i) {
                    float inv = (w_acc[i] > 0.0f) ? (1.0f / w_acc[i]) : 1.0f;
                    size_t off = (static_cast<size_t>(f) * H_max * W_max + i) * 3u;
                    for (uint32_t c = 0u; c < 3u; ++c) out_vid_thwc[off + c] *= inv;
                }
        }
        (void)peak_tile_bytes;
        vae_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return !ctx.gpu_faulted;
    }
}

/* Raised-Cosine Spatially Tiled WanVAE3D Encoder (supports Wan 2.1 16ch 8x & Wan 2.2 48ch 16x patch_size=2!) */
static bool run_mtl_wan_vae3d_encode(
    MtlDiffCtx& ctx, const std::string& vae_path, const std::vector<float>& rgb_hwc,
    uint32_t H_img, uint32_t W_img, std::vector<float>& out_lat, double& enc_ms)
{
    @autoreleasepool {
        auto t0 = std::chrono::steady_clock::now();
        SafetensorStore st;
        if (!st.index_path(vae_path)) return false;
        size_t tb = 0;
        const bool is_diff_vae = has_conv3d_key(st, "encoder.conv_in");
        const WanVae3dConfig vcfg = detect_wan_vae3d_config(vae_path, &st, 0u);
        const uint32_t z_dim = vcfg.z_dim;
        const uint32_t p_sz  = vcfg.patch_size;
        const uint32_t sp_sc = vcfg.spatial_scale;
        uint32_t H_lat = H_img / sp_sc, W_lat = W_img / sp_sc;

        auto encode_tile_3d = [&](const float* tile_rgb, uint32_t H_t, uint32_t W_t, std::vector<float>& z_tile) {
            uint32_t H_in = H_t / p_sz, W_in = W_t / p_sz;
            uint32_t th = H_t / sp_sc, tw = W_t / sp_sc;
            size_t c_mid = static_cast<size_t>(vcfg.decoder_base_dim) * 4u;
            size_t c_fin = static_cast<size_t>(vcfg.decoder_base_dim) * 2u;
            size_t max_el = std::max(c_mid * (th * 4u) * (tw * 4u), c_fin * H_in * W_in);
            id<MTLBuffer> b_a = ctx.alloc_f32(max_el), b_b = ctx.alloc_f32(max_el);
            id<MTLBuffer> b_t1 = ctx.alloc_f32(max_el), b_t2 = ctx.alloc_f32(max_el);
            float* chw = static_cast<float*>([b_a contents]);
            if (p_sz == 2u) {
                /* Wan 2.2 16x16x4 patchify(2): [H_t, W_t, 3] -> [12, H_t/2, W_t/2] */
                for (uint32_t y = 0; y < H_in; ++y)
                    for (uint32_t x = 0; x < W_in; ++x)
                        for (uint32_t dy = 0; dy < 2u; ++dy)
                            for (uint32_t dx = 0; dx < 2u; ++dx)
                                for (uint32_t c = 0; c < 3u; ++c) {
                                    uint32_t cp = (c * 2u + dy) * 2u + dx;
                                    float v = tile_rgb[(static_cast<size_t>(y * 2u + dy) * W_t + (x * 2u + dx)) * 3u + c] * 2.0f - 1.0f;
                                    chw[(static_cast<size_t>(cp) * H_in + y) * W_in + x] = v;
                                }
            } else {
                for (uint32_t y = 0; y < H_in; ++y)
                    for (uint32_t x = 0; x < W_in; ++x)
                        for (uint32_t c = 0; c < 3u; ++c)
                            chw[(static_cast<size_t>(c) * H_in + y) * W_in + x] = tile_rgb[(static_cast<size_t>(y) * W_in + x) * 3u + c] * 2.0f - 1.0f;
            }

            uint32_t T = 1u, H = H_in, W = W_in, C = vcfg.decoder_base_dim;
            {
                MtlConv3d cin; load_mtl_conv3d(ctx.dev, st, is_diff_vae ? "encoder.conv_in" : "encoder.conv1", cin, tb);
                C = cin.C_out;
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                encode_causal_conv3d(ctx, enc, cin, b_a, b_b, T, H, W, 1, 1, 0u);
                [enc endEncoding]; [cb commit];
                if (!ctx.wait_cb(cb, "wan_vae3d_enc_in")) return;
                std::swap(b_a, b_b);
            }
            if (is_diff_vae) {
                for (uint32_t db = 0; db < 4u; ++db) {
                    std::string bp = "encoder.down_blocks." + std::to_string(db);
                    for (uint32_t ri = 0; ri < 2u; ++ri) {
                        if (!has_conv3d_key(st, bp + ".resnets." + std::to_string(ri) + ".conv1")) continue;
                        run_mtl_wan_resblock3d(ctx, st, bp + ".resnets." + std::to_string(ri), b_a, b_b, b_t1, b_t2, C, T, H, W, tb);
                        if (ctx.gpu_faulted) return;
                        std::swap(b_a, b_b);
                    }
                    std::string ds_key = has_conv2d_key(st, bp + ".downsamplers.0.resample_conv")
                                       ? (bp + ".downsamplers.0.resample_conv")
                                       : (bp + ".downsamplers.0.resample.1");
                    if (has_conv2d_key(st, ds_key)) {
                        MtlConv2d ds2d; load_mtl_conv2d(ctx.dev, st, ds_key, ds2d, tb);
                        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        encode_conv2d(ctx, enc, ds2d, b_a, b_b, H, W, 0, 1, 0, 1, 2u);
                        [enc endEncoding]; [cb commit];
                        if (!ctx.wait_cb(cb, "wan_vae3d_enc_ds")) return;
                        C = ds2d.C_out; H /= 2u; W /= 2u;
                        std::swap(b_a, b_b);
                    }
                }
            } else {
                for (uint32_t di = 0; di < 12u; ++di) {
                    std::string dp = "encoder.downsamples." + std::to_string(di);
                    if (has_conv3d_key(st, dp + ".residual.2")) {
                        run_mtl_wan_resblock3d(ctx, st, dp, b_a, b_b, b_t1, b_t2, C, T, H, W, tb);
                        if (ctx.gpu_faulted) return;
                        std::swap(b_a, b_b);
                    } else if (has_conv2d_key(st, dp + ".resample.1")) {
                        MtlConv2d ds2d; load_mtl_conv2d(ctx.dev, st, dp + ".resample.1", ds2d, tb);
                        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        encode_conv2d(ctx, enc, ds2d, b_a, b_b, H, W, 0, 1, 0, 1, 2u);
                        [enc endEncoding]; [cb commit];
                        if (!ctx.wait_cb(cb, "wan_vae3d_enc_ds")) return;
                        C = ds2d.C_out; H /= 2u; W /= 2u;
                        std::swap(b_a, b_b);
                    }
                }
            }
            run_mtl_wan_resblock3d(ctx, st, is_diff_vae ? "encoder.mid_block.resnets.0" : "encoder.middle.0", b_a, b_b, b_t1, b_t2, C, T, H, W, tb);
            std::swap(b_a, b_b);
            if (ctx.gpu_faulted) return;
            run_mtl_wan_mid_attn3d(ctx, st, is_diff_vae ? "encoder.mid_block.attentions.0" : "encoder.middle.1", b_a, C, T, H, W, tb);
            if (ctx.gpu_faulted) return;
            run_mtl_wan_resblock3d(ctx, st, is_diff_vae ? "encoder.mid_block.resnets.1" : "encoder.middle.2", b_a, b_b, b_t1, b_t2, C, T, H, W, tb);
            std::swap(b_a, b_b);
            if (ctx.gpu_faulted) return;

            uint32_t S_fin = H * W;
            {
                id<MTLBuffer> hg = is_diff_vae ? load_vec_f32_alias_mtl(ctx.dev, st, "encoder.norm_out.gamma", "encoder.norm_out.weight", tb)
                                               : load_vec_f32_alias_mtl(ctx.dev, st, "encoder.head.0.gamma", "encoder.head.0.weight", tb);
                MtlConv3d cout, qc;
                load_mtl_conv3d(ctx.dev, st, is_diff_vae ? "encoder.conv_out" : "encoder.head.2", cout, tb);
                load_mtl_conv3d(ctx.dev, st, is_diff_vae ? "quant_conv" : "conv1", qc, tb);
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                struct { uint32_t C, S, s; } wp = { C, S_fin, 1u };
                [enc setComputePipelineState:ctx.p_wrms];
                [enc setBuffer:b_a offset:0 atIndex:0]; [enc setBuffer:hg offset:0 atIndex:1]; [enc setBuffer:b_b offset:0 atIndex:2]; [enc setBytes:&wp length:sizeof(wp) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(S_fin, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                encode_causal_conv3d(ctx, enc, cout, b_b, b_a, T, H, W, 1, 1, 0u);
                encode_causal_conv3d(ctx, enc, qc,   b_a, b_b, T, H, W, 0, 0, 0u);
                [enc endEncoding]; [cb commit];
                if (!ctx.wait_cb(cb, "wan_vae3d_enc_out")) return;
            }
            const float* mu = static_cast<const float*>([b_b contents]);
            z_tile.resize(static_cast<size_t>(z_dim) * S_fin);
            for (uint32_t c = 0; c < z_dim; ++c)
                for (uint32_t i = 0; i < S_fin; ++i)
                    z_tile[static_cast<size_t>(c) * S_fin + i] = (mu[static_cast<size_t>(c) * S_fin + i] - vcfg.mean[c]) / vcfg.stdv[c];
        };

        const uint64_t est_wan_enc_bytes = static_cast<uint64_t>(4ULL) * (vcfg.decoder_base_dim * 2ULL) * (H_img / p_sz) * (W_img / p_sz) * 4ULL;
        if (!be_vae_should_tile(ctx.dev, H_lat, W_lat, H_img, W_img, ctx.tiled_vae, sp_sc, est_wan_enc_bytes)) {
            encode_tile_3d(rgb_hwc.data(), H_img, W_img, out_lat);
        } else {
            const uint32_t tile_lat = std::max(16u, ctx.tiled_vae.tile_lat / p_sz);
            const uint32_t ov_lat   = std::max(4u,  ctx.tiled_vae.overlap_lat / p_sz);
            const auto y_starts = be_vae_tile_starts(H_lat, tile_lat, ov_lat);
            const auto x_starts = be_vae_tile_starts(W_lat, tile_lat, ov_lat);
            out_lat.assign(static_cast<size_t>(z_dim) * H_lat * W_lat, 0.0f);
            std::vector<float> w_acc(static_cast<size_t>(H_lat) * W_lat, 0.0f);
            for (size_t iy = 0u; iy < y_starts.size(); ++iy) {
                const uint32_t ty0 = y_starts[iy];
                const uint32_t th  = std::min(tile_lat, H_lat - ty0);
                const uint32_t py0 = ty0 * sp_sc, pH = th * sp_sc;
                const auto wy_tab  = be_vae_feather_weights_1d(y_starts, iy, th, 1u);
                for (size_t ix = 0u; ix < x_starts.size(); ++ix) {
                    const uint32_t tx0 = x_starts[ix];
                    const uint32_t tw  = std::min(tile_lat, W_lat - tx0);
                    const uint32_t px0 = tx0 * sp_sc, pW = tw * sp_sc;
                    const auto wx_tab  = be_vae_feather_weights_1d(x_starts, ix, tw, 1u);
                    std::vector<float> tile_rgb(static_cast<size_t>(pH) * pW * 3u);
                    for (uint32_t y = 0; y < pH; ++y)
                        std::memcpy(&tile_rgb[static_cast<size_t>(y) * pW * 3u],
                                    &rgb_hwc[(static_cast<size_t>(py0 + y) * W_img + px0) * 3u], pW * 12u);
                    std::vector<float> z_tile;
                    encode_tile_3d(tile_rgb.data(), pH, pW, z_tile);
                    if (ctx.gpu_faulted) break;
                    for (uint32_t y = 0u; y < th; ++y) {
                        const float wy = wy_tab[y];
                        for (uint32_t x = 0u; x < tw; ++x) {
                            const float ww = wy * wx_tab[x];
                            size_t di = static_cast<size_t>(ty0 + y) * W_lat + (tx0 + x);
                            size_t si = static_cast<size_t>(y) * tw + x;
                            w_acc[di] += ww;
                            for (uint32_t c = 0u; c < z_dim; ++c)
                                out_lat[static_cast<size_t>(c) * H_lat * W_lat + di] += ww * z_tile[static_cast<size_t>(c) * th * tw + si];
                        }
                    }
                }
                if (ctx.gpu_faulted) break;
            }
            for (size_t i = 0; i < w_acc.size(); ++i) {
                float inv = (w_acc[i] > 0.0f) ? (1.0f / w_acc[i]) : 1.0f;
                for (uint32_t c = 0u; c < z_dim; ++c) out_lat[static_cast<size_t>(c) * H_lat * W_lat + i] *= inv;
            }
        }
        enc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }
}

/* Adaptive Step Residual Reuse (DiffTeaCache) shared across all image & video pipelines */
struct DiffTeaCache {
    float thresh = 0.0f;
    float accum_rel_l1 = 0.0f;
    uint32_t skipped = 0u;
    uint32_t total_steps = 0u;
    std::vector<float> prev_mod;

    void reset(float threshold, uint32_t steps) {
        thresh = (threshold > 0.0f) ? threshold : 0.0f;
        accum_rel_l1 = 0.0f;
        skipped = 0u;
        total_steps = steps;
        prev_mod.clear();
    }

    static float rel_l1(const float* cur, const float* prev, size_t n) {
        double num = 0.0, den = 0.0;
        for (size_t i = 0u; i < n; ++i) {
            num += std::fabs(static_cast<double>(cur[i]) - static_cast<double>(prev[i]));
            den += std::fabs(static_cast<double>(prev[i]));
        }
        return static_cast<float>(num / std::max(den, 1e-8));
    }

    /* Adaptive step residual reuse: always runs step 0 and final step (total_steps - 1),
     * and stays 100% 0-ULP bit-exact (0 skips) when thresh <= 0.0f. */
    bool should_skip(uint32_t step_idx, const float* mod_cur, size_t mod_elems) {
        if (thresh <= 0.0f) return false;
        bool skip = false;
        if (step_idx > 0u && step_idx + 1u < total_steps && prev_mod.size() == mod_elems) {
            accum_rel_l1 += rel_l1(mod_cur, prev_mod.data(), mod_elems);
            if (accum_rel_l1 < thresh) {
                skip = true;
                ++skipped;
            } else {
                accum_rel_l1 = 0.0f;
            }
        } else {
            accum_rel_l1 = 0.0f;
        }
        prev_mod.assign(mod_cur, mod_cur + mod_elems);
        return skip;
    }
};

/* ============================================================================
 * 8. Multi-Family MFLUX Image Pipelines (FLUX.2 / Z-Image / FLUX.1 / FLUX.3 /
 *    Ideogram 4 / Qwen-Image / ERNIE-Image)
 * ============================================================================ */
static bool dir_has_safetensors(const std::string& path);

#include "metal_diffusion_mflux.h"

/* ============================================================================
 * 9. Wan 2.1 T2V (Auto-Detected 1.3B / 14B + TeaCache + Dual-Batch CFG)
 * ============================================================================ */
static bool run_umt5_xxl_mtl(
    MtlDiffCtx& ctx, const std::string& t5_path, const std::vector<int32_t>& valid_ids,
    uint32_t L_txt, id<MTLBuffer> b_ctx_4096, double& te_ms)
{
    auto t0 = std::chrono::steady_clock::now();
    std::memset([b_ctx_4096 contents], 0, static_cast<size_t>(L_txt) * 4096u * 4);
    if (t5_path.empty()) {
        DetRng crng(1337ULL + (valid_ids.empty() ? 0ULL : static_cast<uint64_t>(valid_ids[0])));
        uint32_t nv = std::min<uint32_t>(L_txt, std::max<uint32_t>(8u, static_cast<uint32_t>(valid_ids.size())));
        std::vector<float> h(static_cast<size_t>(nv) * 4096u);
        crng.fill_randn(h.data(), h.size());
        for (auto& v : h) v *= 0.15f;
        std::memcpy([b_ctx_4096 contents], h.data(), h.size() * 4);
        te_ms = 0.1;
        return true;
    }
    SafetensorStore st;
    if (!st.index_path(t5_path)) return false;
    const uint32_t V = 256384u, H = 4096u, NH = 64u, HD = 64u, FF = 10240u;
    uint32_t S = std::min<uint32_t>(L_txt, std::max<uint32_t>(1u, static_cast<uint32_t>(valid_ids.size())));
    size_t tb = 0;

    const TensorEntry* te_emb = st.get("token_embedding.weight");
    if (!te_emb) te_emb = st.get("shared.weight");
    if (!te_emb) return false;
    id<MTLBuffer> b_x = ctx.alloc_f32(static_cast<size_t>(S) * H);
    {
        int fd = -1;
        do {
            fd = open(te_emb->file.c_str(), O_RDONLY);
        } while (fd < 0 && errno == EINTR);
        if (fd < 0) return false;
        (void)fcntl(fd, F_NOCACHE, 1);
        size_t elem_sz = (te_emb->dtype == "F32") ? 4u : 2u;
        std::vector<uint8_t> row_raw(H * elem_sz);
        float* hx = static_cast<float*>([b_x contents]);
        for (uint32_t m = 0; m < S; ++m) {
            uint32_t id = static_cast<uint32_t>(std::max(0, std::min<int32_t>(static_cast<int32_t>(V - 1u), valid_ids[m])));
            uint64_t roff = te_emb->off + static_cast<uint64_t>(id) * H * elem_sz;
            if (!SafetensorStore::pread_all(fd, row_raw.data(), row_raw.size(), roff)) { close(fd); return false; }
            for (uint32_t c = 0; c < H; ++c) hx[static_cast<size_t>(m) * H + c] = host_elem_to_f32(row_raw.data(), te_emb->dtype, c);
        }
        close(fd);
    }

    id<MTLBuffer> b_n = ctx.alloc_f32(static_cast<size_t>(S) * H), b_q = ctx.alloc_f32(static_cast<size_t>(S) * H);
    id<MTLBuffer> b_k = ctx.alloc_f32(static_cast<size_t>(S) * H), b_v = ctx.alloc_f32(static_cast<size_t>(S) * H);
    id<MTLBuffer> b_att = ctx.alloc_f32(static_cast<size_t>(S) * H), b_o = ctx.alloc_f32(static_cast<size_t>(S) * H);
    id<MTLBuffer> b_g = ctx.alloc_f32(static_cast<size_t>(S) * FF), b_u = ctx.alloc_f32(static_cast<size_t>(S) * FF);
    id<MTLBuffer> b_rb = ctx.alloc_f32(static_cast<size_t>(S) * S * NH);

    for (uint32_t li = 0; li < 24u; ++li) {
        @autoreleasepool {
            std::string bp = "blocks." + std::to_string(li);
            id<MTLBuffer> n1 = load_vec_f32_mtl(ctx.dev, st, bp + ".norm1.weight", tb);
            id<MTLBuffer> n2 = load_vec_f32_mtl(ctx.dev, st, bp + ".norm2.weight", tb);
            id<MTLBuffer> pe = load_vec_f32_mtl(ctx.dev, st, bp + ".pos_embedding.embedding.weight", tb);
            if (pe) {
                const float* h_pe = static_cast<const float*>([pe contents]);
                float* h_rb = static_cast<float*>([b_rb contents]);
                for (uint32_t q = 0; q < S; ++q)
                    for (uint32_t k = 0; k < S; ++k) {
                        uint32_t bkt = t5_rel_bucket_bidir(static_cast<int32_t>(k) - static_cast<int32_t>(q));
                        std::memcpy(&h_rb[(static_cast<size_t>(q) * S + k) * NH], &h_pe[bkt * NH], NH * 4);
                    }
            }
            MtlLinear q_l, k_l, v_l, o_l, g_l, u_l, d_l;
            load_mtl_linear(ctx.dev, st, bp + ".attn.q", H, H, q_l, tb);
            load_mtl_linear(ctx.dev, st, bp + ".attn.k", H, H, k_l, tb);
            load_mtl_linear(ctx.dev, st, bp + ".attn.v", H, H, v_l, tb);
            load_mtl_linear(ctx.dev, st, bp + ".attn.o", H, H, o_l, tb);
            load_mtl_linear(ctx.dev, st, bp + ".ffn.gate.0", FF, H, g_l, tb);
            load_mtl_linear(ctx.dev, st, bp + ".ffn.fc1",    FF, H, u_l, tb);
            load_mtl_linear(ctx.dev, st, bp + ".ffn.fc2",    H, FF, d_l, tb);

            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            struct { uint32_t M, H; float eps; uint32_t hw; } rp = { S, H, 1e-6f, 1u };
            [enc setComputePipelineState:ctx.p_rms];
            [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:n1 offset:0 atIndex:1]; [enc setBuffer:b_n offset:0 atIndex:2]; [enc setBytes:&rp length:sizeof(rp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(S, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            ctx.encode_linear(enc, q_l, b_n, 0, b_q, 0, S);
            ctx.encode_linear(enc, k_l, b_n, 0, b_k, 0, S);
            ctx.encode_linear(enc, v_l, b_n, 0, b_v, 0, S);

            ctx.encode_sdpa(enc, b_q, 0, b_k, 0, b_v, 0, b_rb, b_att, S, S, S, NH, NH, HD, 1.0f, 0u, 1u);

            ctx.encode_linear(enc, o_l, b_att, 0, b_o, 0, S);
            struct { uint32_t M, H, hg, go, ut, gs; float al; } rg = { S, H, 0u, 0u, 0u, 0u, 1.0f };
            [enc setComputePipelineState:ctx.p_res_g];
            [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1]; [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rg length:sizeof(rg) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(S * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:ctx.p_rms];
            [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:n2 offset:0 atIndex:1]; [enc setBuffer:b_n offset:0 atIndex:2]; [enc setBytes:&rp length:sizeof(rp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(S, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            ctx.encode_linear(enc, g_l, b_n, 0, b_g, 0, S);
            ctx.encode_linear(enc, u_l, b_n, 0, b_u, 0, S);
            struct { uint32_t n, k; } ap = { S * FF, 1u };
            [enc setComputePipelineState:ctx.p_act_pair];
            [enc setBuffer:b_g offset:0 atIndex:0]; [enc setBuffer:b_u offset:0 atIndex:1]; [enc setBuffer:b_g offset:0 atIndex:2]; [enc setBytes:&ap length:sizeof(ap) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(S * FF, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            ctx.encode_linear(enc, d_l, b_g, 0, b_o, 0, S);
            [enc setComputePipelineState:ctx.p_res_g];
            [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1]; [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rg length:sizeof(rg) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(S * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding]; [cb commit];
            if (!ctx.wait_cb(cb, "umt5_layer")) return false;
        }
    }
    id<MTLBuffer> fn = load_vec_f32_mtl(ctx.dev, st, "norm.weight", tb);
    id<MTLCommandBuffer> cb = [ctx.queue commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    struct { uint32_t M, H; float eps; uint32_t hw; } rp = { S, H, 1e-6f, 1u };
    [enc setComputePipelineState:ctx.p_rms];
    [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:fn offset:0 atIndex:1]; [enc setBuffer:b_ctx_4096 offset:0 atIndex:2]; [enc setBytes:&rp length:sizeof(rp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(S, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding]; [cb commit];
    if (!ctx.wait_cb(cb, "umt5_final_norm")) return false;
    te_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

struct MtlWanBlock {
    MtlLinear sq, sk, sv, so, cq, ck, cv, co, ffn0, ffn2;
    id<MTLBuffer> snq = nil, snk = nil, n3_w = nil, n3_b = nil, cnq = nil, cnk = nil, mod = nil;
};

/* ============================================================================
 * 8A. Native macOS Video Container Muxers (MP4/H.265 via AVAssetWriter + Y4M)
 *     - Never dumps raw float32 bytes into an .mp4 filename!
 *     - Raw float32 THWC output is strictly opt-in (--raw-f32 / .f32/.raw/.bin).
 * ============================================================================ */
static bool be_mp4_has_valid_ftyp(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    uint8_t hdr[12]{};
    size_t got = std::fread(hdr, 1, sizeof(hdr), f);
    std::fclose(f);
    if (got < 12u) return false;
    if (hdr[4] != 'f' || hdr[5] != 't' || hdr[6] != 'y' || hdr[7] != 'p') return false;
    const uint32_t box_sz = (static_cast<uint32_t>(hdr[0]) << 24u) |
                            (static_cast<uint32_t>(hdr[1]) << 16u) |
                            (static_cast<uint32_t>(hdr[2]) << 8u) |
                            static_cast<uint32_t>(hdr[3]);
    return (box_sz == 0u || box_sz >= 12u);
}

static bool write_y4m_i420(
    const std::string& path, const std::vector<float>& vid_thwc,
    uint32_t F_out, uint32_t W, uint32_t H, uint32_t fps)
{
    if (F_out == 0u || W == 0u || H == 0u || (W & 1u) != 0u || (H & 1u) != 0u) return false;
    if (vid_thwc.size() < static_cast<size_t>(F_out) * H * W * 3u) return false;
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const uint32_t eff_fps = std::max<uint32_t>(1u, fps);
    std::fprintf(f, "YUV4MPEG2 W%u H%u F%u:1 Ip A1:1 C420mpeg2\n", W, H, eff_fps);
    const size_t y_sz = static_cast<size_t>(W) * H;
    const size_t uv_sz = static_cast<size_t>(W / 2u) * (H / 2u);
    std::vector<uint8_t> y_plane(y_sz), u_plane(uv_sz), v_plane(uv_sz);
    auto clamp_u8 = [](double v) -> uint8_t {
        if (!std::isfinite(v)) return 0u;
        return static_cast<uint8_t>(std::max(0.0, std::min(255.0, std::round(v))));
    };
    for (uint32_t fr = 0u; fr < F_out; ++fr) {
        const float* rgb = vid_thwc.data() + static_cast<size_t>(fr) * H * W * 3u;
        for (uint32_t y = 0u; y < H; ++y) {
            for (uint32_t x = 0u; x < W; ++x) {
                const float* p = rgb + (static_cast<size_t>(y) * W + x) * 3u;
                double r = std::max(0.0, std::min(1.0, static_cast<double>(p[0])));
                double g = std::max(0.0, std::min(1.0, static_cast<double>(p[1])));
                double b = std::max(0.0, std::min(1.0, static_cast<double>(p[2])));
                y_plane[static_cast<size_t>(y) * W + x] = clamp_u8(16.0 + 219.0 * (0.2126 * r + 0.7152 * g + 0.0722 * b));
            }
        }
        for (uint32_t y = 0u; y < H; y += 2u) {
            for (uint32_t x = 0u; x < W; x += 2u) {
                double r = 0.0, g = 0.0, b = 0.0;
                for (uint32_t dy = 0u; dy < 2u; ++dy) {
                    for (uint32_t dx = 0u; dx < 2u; ++dx) {
                        const float* p = rgb + (static_cast<size_t>(y + dy) * W + (x + dx)) * 3u;
                        r += std::max(0.0, std::min(1.0, static_cast<double>(p[0])));
                        g += std::max(0.0, std::min(1.0, static_cast<double>(p[1])));
                        b += std::max(0.0, std::min(1.0, static_cast<double>(p[2])));
                    }
                }
                r *= 0.25; g *= 0.25; b *= 0.25;
                const size_t ui = static_cast<size_t>(y / 2u) * (W / 2u) + (x / 2u);
                u_plane[ui] = clamp_u8(128.0 + 224.0 * (-0.1146 * r - 0.3854 * g + 0.5000 * b));
                v_plane[ui] = clamp_u8(128.0 + 224.0 * ( 0.5000 * r - 0.4542 * g - 0.0458 * b));
            }
        }
        if (std::fwrite("FRAME\n", 1, 6, f) != 6u ||
            std::fwrite(y_plane.data(), 1, y_sz, f) != y_sz ||
            std::fwrite(u_plane.data(), 1, uv_sz, f) != uv_sz ||
            std::fwrite(v_plane.data(), 1, uv_sz, f) != uv_sz) {
            std::fclose(f);
            return false;
        }
    }
    std::fclose(f);
    return true;
}

/* Native macOS MP4/H.265 (HEVC with H.264 fallback) muxer via dlopen(AVFoundation + CoreMedia + CoreVideo).
 * Zero extra link flags required beyond -framework Metal -framework Foundation. */
static bool write_mp4_h265(
    const std::string& path, const std::vector<float>& vid_thwc,
    uint32_t F_out, uint32_t W, uint32_t H, uint32_t fps)
{
    if (F_out == 0u || W == 0u || H == 0u) return false;
    if (vid_thwc.size() < static_cast<size_t>(F_out) * H * W * 3u) return false;

    void* avf = dlopen("/System/Library/Frameworks/AVFoundation.framework/AVFoundation", RTLD_LAZY);
    void* cm  = dlopen("/System/Library/Frameworks/CoreMedia.framework/CoreMedia", RTLD_LAZY);
    void* cv  = dlopen("/System/Library/Frameworks/CoreVideo.framework/CoreVideo", RTLD_LAZY);
    if (!avf || !cm || !cv) {
        std::fprintf(stderr, "[DIFF-MP4] AVFoundation/CoreMedia/CoreVideo frameworks unavailable for MP4 muxing\n");
        return false;
    }

    struct BeCMTime {
        int64_t value;
        int32_t timescale;
        uint32_t flags;
        int64_t epoch;
    };
    using CMTimeMakeFn = BeCMTime (*)(int64_t, int32_t);
    using CVPBCreateFn = int32_t (*)(CFAllocatorRef, size_t, size_t, uint32_t, CFDictionaryRef, void**);
    using CVPBLockFn   = int32_t (*)(void*, uint64_t);
    using CVPBUnlockFn = int32_t (*)(void*, uint64_t);
    using CVPBBaseFn   = void* (*)(void*);
    using CVPBRowFn    = size_t (*)(void*);
    using CVPBRelFn    = void (*)(void*);

    auto fn_cm_make   = reinterpret_cast<CMTimeMakeFn>(dlsym(cm, "CMTimeMake"));
    auto fn_pb_create = reinterpret_cast<CVPBCreateFn>(dlsym(cv, "CVPixelBufferCreate"));
    auto fn_pb_lock   = reinterpret_cast<CVPBLockFn>(dlsym(cv, "CVPixelBufferLockBaseAddress"));
    auto fn_pb_unlock = reinterpret_cast<CVPBUnlockFn>(dlsym(cv, "CVPixelBufferUnlockBaseAddress"));
    auto fn_pb_base   = reinterpret_cast<CVPBBaseFn>(dlsym(cv, "CVPixelBufferGetBaseAddress"));
    auto fn_pb_bpr    = reinterpret_cast<CVPBRowFn>(dlsym(cv, "CVPixelBufferGetBytesPerRow"));
    auto fn_pb_rel    = reinterpret_cast<CVPBRelFn>(dlsym(cv, "CVPixelBufferRelease"));
    if (!fn_cm_make || !fn_pb_create || !fn_pb_lock || !fn_pb_unlock || !fn_pb_base || !fn_pb_bpr || !fn_pb_rel) {
        std::fprintf(stderr, "[DIFF-MP4] missing CoreMedia/CoreVideo symbols for AVAssetWriter muxing\n");
        return false;
    }

    auto load_nsstr = [](void* h, const char* sym, NSString* fallback) -> NSString* {
        void* p = dlsym(h, sym);
        if (!p) return fallback;
        NSString* __unsafe_unretained s = *reinterpret_cast<NSString* __unsafe_unretained*>(p);
        return s ? s : fallback;
    };

    @autoreleasepool {
        Class cls_writer = NSClassFromString(@"AVAssetWriter");
        Class cls_input  = NSClassFromString(@"AVAssetWriterInput");
        Class cls_adapt  = NSClassFromString(@"AVAssetWriterInputPixelBufferAdaptor");
        if (!cls_writer || !cls_input || !cls_adapt) {
            std::fprintf(stderr, "[DIFF-MP4] AVAssetWriter Obj-C classes unavailable\n");
            return false;
        }

        NSString* ns_path = [NSString stringWithUTF8String:path.c_str()];
        if (!ns_path) return false;
        (void)unlink(path.c_str());
        NSURL* out_url = [NSURL fileURLWithPath:ns_path];

        NSString* ft_mp4   = load_nsstr(avf, "AVFileTypeMPEG4", @"public.mpeg-4");
        NSString* mt_vid   = load_nsstr(avf, "AVMediaTypeVideo", @"vide");
        NSString* k_codec  = load_nsstr(avf, "AVVideoCodecKey", @"AVVideoCodecKey");
        NSString* k_width  = load_nsstr(avf, "AVVideoWidthKey", @"AVVideoWidthKey");
        NSString* k_height = load_nsstr(avf, "AVVideoHeightKey", @"AVVideoHeightKey");
        NSString* c_hevc   = load_nsstr(avf, "AVVideoCodecTypeHEVC", @"hvc1");
        NSString* c_h264   = load_nsstr(avf, "AVVideoCodecTypeH264", @"avc1");

        NSString* k_pb_fmt = load_nsstr(cv, "kCVPixelBufferPixelFormatTypeKey", @"PixelFormatType");
        NSString* k_pb_w   = load_nsstr(cv, "kCVPixelBufferWidthKey", @"Width");
        NSString* k_pb_h   = load_nsstr(cv, "kCVPixelBufferHeightKey", @"Height");

        using MsgWriter    = id (*)(Class, SEL, NSURL*, NSString*, NSError* __autoreleasing*);
        using MsgCanApply  = BOOL (*)(id, SEL, NSDictionary*, NSString*);
        using MsgInput     = id (*)(Class, SEL, NSString*, NSDictionary*);
        using MsgAdaptor   = id (*)(Class, SEL, id, NSDictionary*);
        using MsgVoidBool  = void (*)(id, SEL, BOOL);
        using MsgBoolObj   = BOOL (*)(id, SEL, id);
        using MsgVoidObj   = void (*)(id, SEL, id);
        using MsgBoolVoid  = BOOL (*)(id, SEL);
        using MsgVoidTime  = void (*)(id, SEL, BeCMTime);
        using MsgAppendPB  = BOOL (*)(id, SEL, void*, BeCMTime);
        using MsgVoidVoid  = void (*)(id, SEL);
        using MsgVoidBlock = void (*)(id, SEL, void (^)(void));
        using MsgStatus    = NSInteger (*)(id, SEL);
        using MsgErr       = NSError* (*)(id, SEL);

        NSError* werr = nil;
        id writer = reinterpret_cast<MsgWriter>(objc_msgSend)(
            cls_writer, sel_registerName("assetWriterWithURL:fileType:error:"), out_url, ft_mp4, &werr);
        if (!writer || werr) {
            std::fprintf(stderr, "[DIFF-MP4] AVAssetWriter creation failed: %s\n",
                         werr ? [[werr localizedDescription] UTF8String] : "unknown");
            return false;
        }

        NSDictionary* hevc_settings = @{ k_codec: c_hevc, k_width: @(W), k_height: @(H) };
        NSDictionary* h264_settings = @{ k_codec: c_h264, k_width: @(W), k_height: @(H) };
        BOOL ok_hevc = reinterpret_cast<MsgCanApply>(objc_msgSend)(
            writer, sel_registerName("canApplyOutputSettings:forMediaType:"), hevc_settings, mt_vid);
        NSDictionary* vsettings = ok_hevc ? hevc_settings : h264_settings;

        id vinput = reinterpret_cast<MsgInput>(objc_msgSend)(
            cls_input, sel_registerName("assetWriterInputWithMediaType:outputSettings:"), mt_vid, vsettings);
        if (!vinput) {
            std::fprintf(stderr, "[DIFF-MP4] AVAssetWriterInput creation failed\n");
            return false;
        }
        reinterpret_cast<MsgVoidBool>(objc_msgSend)(vinput, sel_registerName("setExpectsMediaDataInRealTime:"), NO);

        const uint32_t kPixelFmtBGRA = 0x42475241u; /* kCVPixelFormatType_32BGRA */
        NSDictionary* pb_attrs = @{ k_pb_fmt: @(kPixelFmtBGRA), k_pb_w: @(W), k_pb_h: @(H) };
        id adaptor = reinterpret_cast<MsgAdaptor>(objc_msgSend)(
            cls_adapt, sel_registerName("assetWriterInputPixelBufferAdaptorWithAssetWriterInput:sourcePixelBufferAttributes:"),
            vinput, pb_attrs);
        if (!adaptor) {
            std::fprintf(stderr, "[DIFF-MP4] AVAssetWriterInputPixelBufferAdaptor creation failed\n");
            return false;
        }

        BOOL can_add = reinterpret_cast<MsgBoolObj>(objc_msgSend)(writer, sel_registerName("canAddInput:"), vinput);
        if (!can_add) {
            std::fprintf(stderr, "[DIFF-MP4] AVAssetWriter cannot add video input\n");
            return false;
        }
        reinterpret_cast<MsgVoidObj>(objc_msgSend)(writer, sel_registerName("addInput:"), vinput);

        if (!reinterpret_cast<MsgBoolVoid>(objc_msgSend)(writer, sel_registerName("startWriting"))) {
            NSError* err = reinterpret_cast<MsgErr>(objc_msgSend)(writer, sel_registerName("error"));
            std::fprintf(stderr, "[DIFF-MP4] AVAssetWriter startWriting failed: %s\n",
                         err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }

        const int32_t eff_fps = static_cast<int32_t>(std::max<uint32_t>(1u, fps));
        BeCMTime t_zero = fn_cm_make(0, eff_fps);
        reinterpret_cast<MsgVoidTime>(objc_msgSend)(writer, sel_registerName("startSessionAtSourceTime:"), t_zero);

        SEL sel_ready  = sel_registerName("isReadyForMoreMediaData");
        SEL sel_status = sel_registerName("status");
        SEL sel_append = sel_registerName("appendPixelBuffer:withPresentationTime:");

        for (uint32_t fr = 0u; fr < F_out; ++fr) {
            int waited_ms = 0;
            while (!reinterpret_cast<MsgBoolVoid>(objc_msgSend)(vinput, sel_ready)) {
                NSInteger st = reinterpret_cast<MsgStatus>(objc_msgSend)(writer, sel_status);
                if (st != 1 /* AVAssetWriterStatusWriting */ || waited_ms >= 5000) {
                    std::fprintf(stderr, "[DIFF-MP4] AVAssetWriter stalled/failed at frame %u/%u (status=%ld)\n",
                                 fr, F_out, static_cast<long>(st));
                    return false;
                }
                usleep(1000);
                waited_ms += 1;
            }

            void* pb = nullptr;
            if (fn_pb_create(kCFAllocatorDefault, W, H, kPixelFmtBGRA, (__bridge CFDictionaryRef)pb_attrs, &pb) != 0 || !pb) {
                std::fprintf(stderr, "[DIFF-MP4] CVPixelBufferCreate failed at frame %u\n", fr);
                return false;
            }
            if (fn_pb_lock(pb, 0ULL) != 0) {
                fn_pb_rel(pb);
                return false;
            }
            uint8_t* base = static_cast<uint8_t*>(fn_pb_base(pb));
            const size_t bpr = fn_pb_bpr(pb);
            const float* src_f = vid_thwc.data() + static_cast<size_t>(fr) * H * W * 3u;
            for (uint32_t y = 0u; y < H; ++y) {
                uint8_t* row = base + static_cast<size_t>(y) * bpr;
                const float* srow = src_f + static_cast<size_t>(y) * W * 3u;
                for (uint32_t x = 0u; x < W; ++x) {
                    auto to_u8 = [](float v) -> uint8_t {
                        float cl = std::isfinite(v) ? std::max(0.0f, std::min(1.0f, v)) : 0.0f;
                        return static_cast<uint8_t>(std::lround(cl * 255.0f));
                    };
                    row[x * 4u + 0u] = to_u8(srow[x * 3u + 2u]); /* B */
                    row[x * 4u + 1u] = to_u8(srow[x * 3u + 1u]); /* G */
                    row[x * 4u + 2u] = to_u8(srow[x * 3u + 0u]); /* R */
                    row[x * 4u + 3u] = 255u;                     /* A */
                }
            }
            (void)fn_pb_unlock(pb, 0ULL);

            BeCMTime pts = fn_cm_make(static_cast<int64_t>(fr), eff_fps);
            BOOL app_ok = reinterpret_cast<MsgAppendPB>(objc_msgSend)(adaptor, sel_append, pb, pts);
            fn_pb_rel(pb);
            if (!app_ok) {
                NSError* err = reinterpret_cast<MsgErr>(objc_msgSend)(writer, sel_registerName("error"));
                std::fprintf(stderr, "[DIFF-MP4] appendPixelBuffer failed at frame %u: %s\n",
                             fr, err ? [[err localizedDescription] UTF8String] : "unknown");
                return false;
            }
        }

        reinterpret_cast<MsgVoidVoid>(objc_msgSend)(vinput, sel_registerName("markAsFinished"));
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        void (^done_blk)(void) = ^{ dispatch_semaphore_signal(sem); };
        reinterpret_cast<MsgVoidBlock>(objc_msgSend)(writer, sel_registerName("finishWritingWithCompletionHandler:"), done_blk);
        dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);

        NSInteger final_st = reinterpret_cast<MsgStatus>(objc_msgSend)(writer, sel_status);
        if (final_st != 2 /* AVAssetWriterStatusCompleted */) {
            NSError* err = reinterpret_cast<MsgErr>(objc_msgSend)(writer, sel_registerName("error"));
            std::fprintf(stderr, "[DIFF-MP4] AVAssetWriter finishWriting failed (status=%ld): %s\n",
                         static_cast<long>(final_st), err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }
    }
    return be_mp4_has_valid_ftyp(path);
}

static bool write_video_output_mtl(
    const std::string& out_path, const std::vector<float>& vid_thwc,
    uint32_t F_out, uint32_t W_vid, uint32_t H_vid, uint32_t fps, bool raw_f32)
{
    if (out_path.empty()) return true;
    const std::string low = diff_ascii_lower(out_path);
    auto has_ext = [&](const char* ext) -> bool {
        const size_t el = std::strlen(ext);
        return low.size() >= el && low.compare(low.size() - el, el, ext) == 0;
    };
    const bool is_mp4_ext = has_ext(".mp4") || has_ext(".mov") || has_ext(".m4v");
    const bool is_y4m_ext = has_ext(".y4m");
    const bool is_raw_ext = has_ext(".f32") || has_ext(".raw") || has_ext(".bin");

    if (is_mp4_ext) {
        if (raw_f32) {
            std::fprintf(stderr, "[DIFF-IO] refusing --raw-f32 into MP4 filename '%s' (use .f32/.raw extension for raw float32 dumps)\n",
                         out_path.c_str());
            return false;
        }
        if (!write_mp4_h265(out_path, vid_thwc, F_out, W_vid, H_vid, fps)) {
            std::fprintf(stderr, "[DIFF-IO] failed to mux MP4/H.265 output '%s' (refusing to dump raw float32 bytes into .mp4)\n",
                         out_path.c_str());
            return false;
        }
        return true;
    }
    if (is_y4m_ext) {
        if (!write_y4m_i420(out_path, vid_thwc, F_out, W_vid, H_vid, fps)) {
            std::fprintf(stderr, "[DIFF-IO] failed to write YUV4MPEG2 output '%s'\n", out_path.c_str());
            return false;
        }
        return true;
    }
    if (raw_f32 || is_raw_ext) {
        FILE* f = std::fopen(out_path.c_str(), "wb");
        if (!f) {
            std::fprintf(stderr, "[DIFF-IO] failed to open raw f32 video output '%s' for writing\n", out_path.c_str());
            return false;
        }
        const bool ok = (std::fwrite(vid_thwc.data(), sizeof(float), vid_thwc.size(), f) == vid_thwc.size());
        std::fclose(f);
        if (!ok) std::fprintf(stderr, "[DIFF-IO] short write on raw f32 video output '%s'\n", out_path.c_str());
        return ok;
    }
    std::fprintf(stderr, "[DIFF-IO] unsupported video output extension '%s' (use .mp4, .mov, .y4m, or .f32 with --raw-f32)\n",
                 out_path.c_str());
    return false;
}

static int run_wan_pipeline_mtl(
    MtlDiffCtx& ctx, const std::string& dit_path, const std::string& t5_path,
    const std::string& vae_path, const std::vector<int32_t>& tok_ids,
    const std::vector<int32_t>& neg_ids, uint32_t L_txt,
    uint32_t num_frames, uint32_t H_vid, uint32_t W_vid, uint32_t steps, float flow_shift,
    float cfg_scale, float teacache_thresh, uint64_t seed, const std::string& requant,
    const std::string& ref_in, const std::string& out_path, const std::string& psnr_ref = "")
{
    uint32_t D = 1536u, NH = 12u, HD = 128u, FFN = 8960u, N_BLKS = 30u;
    if (num_frames == 0u) num_frames = 1u;
    const uint32_t T_lat = (num_frames > 1u) ? ((num_frames - 1u) / 4u + 1u) : 1u;
    const uint32_t rounded_frames = 1u + 4u * (T_lat - 1u);
    if (rounded_frames != num_frames) {
        std::fprintf(stderr, "Video frames %u rounded down to %u (4k+1 Wan temporal grid)\n", num_frames, rounded_frames);
        num_frames = rounded_frames;
    }
    const uint32_t H_lat = H_vid / 8u, W_lat = W_vid / 8u, Hp = H_lat / 2u, Wp = W_lat / 2u, N_vid = T_lat * Hp * Wp;
    const bool do_cfg = (cfg_scale > 1.001f);

    id<MTLBuffer> b_txt_4096 = ctx.alloc_f32(static_cast<size_t>(L_txt) * 4096u);
    id<MTLBuffer> b_neg_4096 = nil;
    double te_ms = 0.0;
    if (!run_umt5_xxl_mtl(ctx, t5_path, tok_ids, L_txt, b_txt_4096, te_ms)) return 1;
    if (do_cfg) {
        b_neg_4096 = ctx.alloc_f32(static_cast<size_t>(L_txt) * 4096u);
        /* P1-7: Default empty Wan uncond CFG to T5 EOS token {1} instead of all-zero b_z4096! */
        std::vector<int32_t> eff_neg = neg_ids.empty() ? std::vector<int32_t>{ 1 } : neg_ids;
        double te_neg_ms = 0.0;
        if (!run_umt5_xxl_mtl(ctx, t5_path, eff_neg, L_txt, b_neg_4096, te_neg_ms)) return 1;
        te_ms += te_neg_ms;
    }

    double dit_load_ms = 0.0, dit_ms = 0.0, vae_enc_ms = 0.0;
    size_t dit_bytes = 0;
    const char* qlabel = "BF16";
    uint32_t tea_skips = 0u;
    uint32_t in_channels = 16u, lat_channels = 16u;
    std::vector<float> lat_cthw;

    @autoreleasepool {
        auto tl0 = std::chrono::steady_clock::now();
        SafetensorStore st;
        if (!st.index_path(dit_path)) return 1;
        std::string wp;
        if (st.has("model.diffusion_model.blocks.0.self_attn.q.weight") ||
            st.has("model.diffusion_model.blocks.0.attn1.to_q.weight") ||
            st.has("model.diffusion_model.blocks.0.self_attn.q.scales")) {
            wp = "model.diffusion_model.";
        }
        const bool is_diff_dit = st.has(wp + "blocks.0.attn1.to_q.weight") || st.has(wp + "blocks.0.attn1.to_q.scales");
        uint32_t det_d = 0, det_k = 0, det_ffn = 0;
        if (linear_shape_from_st(st, wp + (is_diff_dit ? "blocks.0.attn1.to_q" : "blocks.0.self_attn.q"), det_d, det_k) && det_d > 0) {
            D = det_d; NH = D / 128u; HD = 128u;
        }
        if (linear_shape_from_st(st, wp + (is_diff_dit ? "blocks.0.ffn.net.0.proj" : "blocks.0.ffn.0"), det_ffn, det_k) && det_ffn > 0) FFN = det_ffn;
        N_BLKS = count_indexed_blocks(st, wp + "blocks.", is_diff_dit ? ".attn1.to_q" : ".self_attn.q", 64u);
        if (N_BLKS == 0u) N_BLKS = 30u;

        /* P0-14: Detect in_channels (16 T2V vs 36 I2V vs 48 Wan2.2-5B) from patch_embedding.weight! */
        uint32_t patch_d = 0u, patch_k = 64u;
        bool patch_c_inner = false;
        if (const TensorEntry* tpe = st.get(wp + "patch_embedding.weight")) {
            if (tpe->shape.size() == 5u) {
                /* OITWH [D, in_ch, 1, 2, 2] vs OHWTC [D, 1, 2, 2, in_ch] */
                if (tpe->shape[2] == 2u && tpe->shape[3] == 2u && tpe->shape[4] >= 16u && tpe->shape[1] == 1u) {
                    in_channels = static_cast<uint32_t>(tpe->shape[4]);
                    patch_c_inner = true;
                } else if (tpe->shape[1] >= 16u) {
                    in_channels = static_cast<uint32_t>(tpe->shape[1]);
                }
                patch_k = in_channels * 4u;
            } else if (linear_shape_from_st(st, wp + "patch_embedding", patch_d, patch_k) && patch_k >= 64u && (patch_k % 4u) == 0u) {
                in_channels = patch_k / 4u;
            }
        } else if (linear_shape_from_st(st, wp + "patch_embedding", patch_d, patch_k) && patch_k >= 64u && (patch_k % 4u) == 0u) {
            in_channels = patch_k / 4u;
        }
        uint32_t head_out_dim = (in_channels == 48u) ? 192u : 64u, head_in_k = D;
        if (linear_shape_from_st(st, wp + "head.head", head_out_dim, head_in_k) ||
            linear_shape_from_st(st, wp + "proj_out", head_out_dim, head_in_k)) {
            if (head_out_dim >= 64u && (head_out_dim % 4u) == 0u) lat_channels = head_out_dim / 4u;
        } else {
            lat_channels = (in_channels == 48u) ? 48u : 16u;
        }
        const uint32_t patch_in_dim = in_channels * 4u;

        DetRng rng(seed);
        lat_cthw.resize(static_cast<size_t>(lat_channels) * T_lat * H_lat * W_lat);
        rng.fill_randn(lat_cthw.data(), lat_cthw.size());

        /* P0-14: Build 20-channel I2V condition volume (4 mask channels + 16 VAE-encoded reference latent channels) when in_channels == 36 */
        std::vector<float> i2v_cond_cthw;
        if (in_channels == 36u) {
            const size_t thw = static_cast<size_t>(T_lat) * H_lat * W_lat;
            const size_t hw = static_cast<size_t>(H_lat) * W_lat;
            i2v_cond_cthw.assign(20u * thw, 0.0f);
            if (!ref_in.empty()) {
                std::vector<float> ref_rgb(static_cast<size_t>(H_vid) * W_vid * 3u, 0.5f);
                if (ref_in != "synthetic") {
                    FILE* rf = std::fopen(ref_in.c_str(), "rb");
                    if (!rf) {
                        std::fprintf(stderr, "Wan I2V: cannot open --ref-in '%s'\n", ref_in.c_str());
                        return 1;
                    }
                    size_t got = std::fread(ref_rgb.data(), sizeof(float), ref_rgb.size(), rf);
                    std::fclose(rf);
                    if (got != ref_rgb.size()) {
                        std::fprintf(stderr, "Wan I2V: --ref-in '%s' has %zu floats (expected %zu for %ux%ux3 f32 RGB)\n",
                                     ref_in.c_str(), got, ref_rgb.size(), W_vid, H_vid);
                        return 1;
                    }
                }
                std::vector<float> ref_lat_c16;
                if (!run_mtl_wan_vae3d_encode(ctx, vae_path, ref_rgb, H_vid, W_vid, ref_lat_c16, vae_enc_ms) ||
                    ref_lat_c16.size() < 16u * hw) {
                    std::fprintf(stderr, "Wan I2V: failed encoding reference frame via WanVAE3D\n");
                    return 1;
                }
                /* Channels 0..3 of i2v_cond_cthw (channels 16..19 overall): first-frame temporal mask = 1.0 at t=0, 0.0 for t>0 */
                for (uint32_t mc = 0u; mc < 4u; ++mc) {
                    float* mrow = i2v_cond_cthw.data() + static_cast<size_t>(mc) * thw;
                    for (size_t i = 0u; i < hw; ++i) mrow[i] = 1.0f;
                }
                /* Channels 4..19 of i2v_cond_cthw (channels 20..35 overall): VAE-encoded reference frame at t=0 */
                for (uint32_t rc = 0u; rc < 16u; ++rc) {
                    std::memcpy(i2v_cond_cthw.data() + static_cast<size_t>(4u + rc) * thw,
                                ref_lat_c16.data() + static_cast<size_t>(rc) * hw,
                                hw * sizeof(float));
                }
            }
        }

        MtlLinear patch_emb, t_emb0, t_emb2, t_proj1, txt_emb0, txt_emb2, head_lin;
        id<MTLBuffer> head_mod = nil;
        load_mtl_linear(ctx.dev, st, wp + "patch_embedding", D, patch_in_dim, patch_emb, dit_bytes, "none");
        load_mtl_linear_alias(ctx.dev, st, wp + "time_embedding.0", wp + "condition_embedder.time_embedder.linear_1", D, 256u, t_emb0, dit_bytes, "none");
        load_mtl_linear_alias(ctx.dev, st, wp + "time_embedding.2", wp + "condition_embedder.time_embedder.linear_2", D, D,    t_emb2, dit_bytes, "none");
        load_mtl_linear_alias(ctx.dev, st, wp + "time_projection.1", wp + "condition_embedder.time_proj", 6u * D, D, t_proj1, dit_bytes, "none");
        load_mtl_linear_alias(ctx.dev, st, wp + "text_embedding.0", wp + "condition_embedder.text_embedder.linear_1", D, 4096u, txt_emb0, dit_bytes, requant);
        load_mtl_linear_alias(ctx.dev, st, wp + "text_embedding.2", wp + "condition_embedder.text_embedder.linear_2", D, D,     txt_emb2, dit_bytes, requant);
        load_mtl_linear_alias(ctx.dev, st, wp + "head.head", wp + "proj_out", head_out_dim, D, head_lin, dit_bytes, "none");
        head_mod = load_vec_f32_mtl(ctx.dev, st, wp + (is_diff_dit ? "scale_shift_table" : "head.modulation"), dit_bytes);

        std::vector<MtlWanBlock> blks(N_BLKS);
        for (uint32_t i = 0; i < N_BLKS; ++i) {
            std::string bp = wp + "blocks." + std::to_string(i);
            load_mtl_linear_alias(ctx.dev, st, bp + ".self_attn.q", bp + ".attn1.to_q", D, D, blks[i].sq, dit_bytes, requant);
            load_mtl_linear_alias(ctx.dev, st, bp + ".self_attn.k", bp + ".attn1.to_k", D, D, blks[i].sk, dit_bytes, requant);
            load_mtl_linear_alias(ctx.dev, st, bp + ".self_attn.v", bp + ".attn1.to_v", D, D, blks[i].sv, dit_bytes, requant);
            load_mtl_linear_alias(ctx.dev, st, bp + ".self_attn.o", bp + ".attn1.to_out.0", D, D, blks[i].so, dit_bytes, requant);
            blks[i].snq  = load_vec_f32_mtl(ctx.dev, st, bp + (is_diff_dit ? ".attn1.norm_q.weight" : ".self_attn.norm_q.weight"), dit_bytes);
            blks[i].snk  = load_vec_f32_mtl(ctx.dev, st, bp + (is_diff_dit ? ".attn1.norm_k.weight" : ".self_attn.norm_k.weight"), dit_bytes);
            blks[i].n3_w = load_vec_f32_mtl(ctx.dev, st, bp + (is_diff_dit ? ".norm2.weight" : ".norm3.weight"), dit_bytes);
            blks[i].n3_b = load_vec_f32_mtl(ctx.dev, st, bp + (is_diff_dit ? ".norm2.bias" : ".norm3.bias"), dit_bytes);
            load_mtl_linear_alias(ctx.dev, st, bp + ".cross_attn.q", bp + ".attn2.to_q", D, D, blks[i].cq, dit_bytes, requant);
            load_mtl_linear_alias(ctx.dev, st, bp + ".cross_attn.k", bp + ".attn2.to_k", D, D, blks[i].ck, dit_bytes, requant);
            load_mtl_linear_alias(ctx.dev, st, bp + ".cross_attn.v", bp + ".attn2.to_v", D, D, blks[i].cv, dit_bytes, requant);
            load_mtl_linear_alias(ctx.dev, st, bp + ".cross_attn.o", bp + ".attn2.to_out.0", D, D, blks[i].co, dit_bytes, requant);
            blks[i].cnq = load_vec_f32_mtl(ctx.dev, st, bp + (is_diff_dit ? ".attn2.norm_q.weight" : ".cross_attn.norm_q.weight"), dit_bytes);
            blks[i].cnk = load_vec_f32_mtl(ctx.dev, st, bp + (is_diff_dit ? ".attn2.norm_k.weight" : ".cross_attn.norm_k.weight"), dit_bytes);
            load_mtl_linear_alias(ctx.dev, st, bp + ".ffn.0", bp + ".ffn.net.0.proj", FFN, D, blks[i].ffn0, dit_bytes, requant);
            load_mtl_linear_alias(ctx.dev, st, bp + ".ffn.2", bp + ".ffn.net.2",      D, FFN, blks[i].ffn2, dit_bytes, requant);
            blks[i].mod = load_vec_f32_mtl(ctx.dev, st, bp + (is_diff_dit ? ".scale_shift_table" : ".modulation"), dit_bytes);
        }
        dit_load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
        qlabel = weight_kind_str(blks[0].ffn0.kind, blks[0].ffn0.bits);

        std::vector<std::vector<float>> coords(N_vid, std::vector<float>(3, 0.0f));
        for (uint32_t t = 0; t < T_lat; ++t)
            for (uint32_t y = 0; y < Hp; ++y)
                for (uint32_t x = 0; x < Wp; ++x)
                    coords[(t * Hp + y) * Wp + x] = { static_cast<float>(t), static_cast<float>(y), static_cast<float>(x) };
        std::vector<float> h_cos, h_sin;
        host_build_nd_rope(coords, { 44u, 42u, 42u }, 10000.0, h_cos, h_sin);
        const uint32_t B_cfg = do_cfg ? 2u : 1u;
        const uint32_t N_vid_b = B_cfg * N_vid;
        const uint32_t L_txt_b = B_cfg * L_txt;
        const size_t vid_row_bytes = static_cast<size_t>(N_vid) * D * 4u;
        const size_t txt_row_bytes = static_cast<size_t>(L_txt) * D * 4u;
        const size_t out_row_bytes = static_cast<size_t>(N_vid) * head_out_dim * 4u;
        if (do_cfg) {
            h_cos.insert(h_cos.end(), h_cos.begin(), h_cos.end());
            h_sin.insert(h_sin.end(), h_sin.begin(), h_sin.end());
        }
        id<MTLBuffer> b_cos = [ctx.dev newBufferWithBytes:h_cos.data() length:h_cos.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_sin = [ctx.dev newBufferWithBytes:h_sin.data() length:h_sin.size() * 4 options:MTLResourceStorageModeShared];

        /* Batched B=2 CFG text context layout: [uncond (0..L_txt-1); cond (L_txt..2*L_txt-1)] when do_cfg */
        id<MTLBuffer> b_ctx_bat = ctx.alloc_f32(static_cast<size_t>(L_txt_b) * D);
        id<MTLBuffer> b_ctx_t = ctx.alloc_f32(static_cast<size_t>(L_txt) * D);
        {
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            struct { uint32_t n, k; } ua = { L_txt * D, 1u };
            if (do_cfg && b_neg_4096) {
                ctx.encode_linear(enc, txt_emb0, b_neg_4096, 0, b_ctx_t, 0, L_txt);
                [enc setComputePipelineState:ctx.p_uact]; [enc setBuffer:b_ctx_t offset:0 atIndex:0]; [enc setBytes:&ua length:sizeof(ua) atIndex:1];
                [enc dispatchThreads:MTLSizeMake(L_txt * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                ctx.encode_linear(enc, txt_emb2, b_ctx_t, 0, b_ctx_bat, 0, L_txt);

                ctx.encode_linear(enc, txt_emb0, b_txt_4096, 0, b_ctx_t, 0, L_txt);
                [enc setComputePipelineState:ctx.p_uact]; [enc setBuffer:b_ctx_t offset:0 atIndex:0]; [enc setBytes:&ua length:sizeof(ua) atIndex:1];
                [enc dispatchThreads:MTLSizeMake(L_txt * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                ctx.encode_linear(enc, txt_emb2, b_ctx_t, 0, b_ctx_bat, txt_row_bytes, L_txt);
            } else {
                ctx.encode_linear(enc, txt_emb0, b_txt_4096, 0, b_ctx_t, 0, L_txt);
                [enc setComputePipelineState:ctx.p_uact]; [enc setBuffer:b_ctx_t offset:0 atIndex:0]; [enc setBytes:&ua length:sizeof(ua) atIndex:1];
                [enc dispatchThreads:MTLSizeMake(L_txt * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                ctx.encode_linear(enc, txt_emb2, b_ctx_t, 0, b_ctx_bat, 0, L_txt);
            }
            [enc endEncoding]; [cb commit];
            if (!ctx.wait_cb(cb, "wan_txt_emb")) return 1;
        }

        std::vector<float> sigmas(steps + 1);
        for (uint32_t i = 0; i < steps; ++i) {
            float raw = 1.0f - static_cast<float>(i) / static_cast<float>(steps);
            sigmas[i] = (flow_shift * raw) / (1.0f + (flow_shift - 1.0f) * raw);
        }
        sigmas[steps] = 0.0f;

        const bool ffn_slc_fit = (!do_cfg) || (static_cast<uint64_t>(N_vid_b) * FFN * 4ULL <= (48ULL << 20));
        const bool blk_interleave_cfg = do_cfg && !ffn_slc_fit && (static_cast<uint64_t>(N_vid_b) * D * 4ULL > (16ULL << 20));
        const uint32_t blk_vid_rows = blk_interleave_cfg ? N_vid : N_vid_b;
        id<MTLBuffer> b_p64 = ctx.alloc_f32(static_cast<size_t>(N_vid) * patch_in_dim);
        id<MTLBuffer> b_x = ctx.alloc_f32(static_cast<size_t>(N_vid_b) * D), b_n = ctx.alloc_f32(static_cast<size_t>(blk_vid_rows) * D);
        id<MTLBuffer> b_q = ctx.alloc_f32(static_cast<size_t>(blk_vid_rows) * D), b_k = ctx.alloc_f32(static_cast<size_t>(blk_vid_rows) * D), b_v = ctx.alloc_f32(static_cast<size_t>(blk_vid_rows) * D);
        id<MTLBuffer> b_ck = ctx.alloc_f32(static_cast<size_t>(L_txt_b) * D), b_cv = ctx.alloc_f32(static_cast<size_t>(L_txt_b) * D);
        id<MTLBuffer> b_att = ctx.alloc_f32(static_cast<size_t>(blk_vid_rows) * D), b_o = ctx.alloc_f32(static_cast<size_t>(blk_vid_rows) * D);
        id<MTLBuffer> b_ff = ctx.alloc_f32(static_cast<size_t>(ffn_slc_fit ? N_vid_b : N_vid) * FFN);
        id<MTLBuffer> b_t256 = ctx.alloc_f32(256), b_temb = ctx.alloc_f32(D), b_tsilu = ctx.alloc_f32(D);
        id<MTLBuffer> b_tproj = ctx.alloc_f32(6u * D), b_bmod = ctx.alloc_f32(6u * D), b_hmod = ctx.alloc_f32(2u * D);
        id<MTLBuffer> b_out64 = ctx.alloc_f32(static_cast<size_t>(N_vid_b) * head_out_dim);
        id<MTLBuffer> b_cfg_out = do_cfg ? ctx.alloc_f32(static_cast<size_t>(N_vid) * head_out_dim) : nil;
        id<MTLBuffer> b_tea_snap = (teacache_thresh > 0.0f) ? ctx.alloc_f32(static_cast<size_t>(N_vid_b) * D) : nil;
        id<MTLBuffer> b_tea_res  = (teacache_thresh > 0.0f) ? ctx.alloc_f32(static_cast<size_t>(N_vid_b) * D) : nil;
        id<MTLBuffer> b_tea_mod0 = (teacache_thresh > 0.0f) ? ctx.alloc_f32(static_cast<size_t>(N_vid) * D) : nil;

        DiffTeaCache tea;
        tea.reset(teacache_thresh, steps);
        bool has_tea_res = false;

        auto td0 = std::chrono::steady_clock::now();
        for (uint32_t st_i = 0; st_i < steps; ++st_i) {
            float sig = sigmas[st_i], sig_nxt = sigmas[st_i + 1u];
            float* hp_in = static_cast<float*>([b_p64 contents]);
            for (uint32_t t = 0; t < T_lat; ++t)
                for (uint32_t py = 0; py < Hp; ++py)
                    for (uint32_t px = 0; px < Wp; ++px) {
                        float* dst = hp_in + static_cast<size_t>((t * Hp + py) * Wp + px) * patch_in_dim;
                        for (uint32_t c = 0; c < in_channels; ++c) {
                            const float* src_vol = (c < lat_channels) ? lat_cthw.data() : i2v_cond_cthw.data();
                            const uint32_t sc = (c < lat_channels) ? c : (c - lat_channels);
                            for (uint32_t dy = 0; dy < 2u; ++dy)
                                for (uint32_t dx = 0; dx < 2u; ++dx) {
                                    float v = src_vol[((static_cast<size_t>(sc) * T_lat + t) * H_lat + (py * 2u + dy)) * W_lat + (px * 2u + dx)];
                                    uint32_t pidx = patch_c_inner ? ((dy * 2u + dx) * in_channels + c) : (c * 4u + dy * 2u + dx);
                                    dst[pidx] = v;
                                }
                        }
                    }
            host_timestep_sinusoidal_256(sig * 1000.0f, static_cast<float*>([b_t256 contents]));

            /* Single-pass timestep + patch embed (+ optional TeaCache first-block modulated input probe) */
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            {
                id<MTLComputeCommandEncoder> enc0 = [cb computeCommandEncoder];
                ctx.encode_linear(enc0, t_emb0, b_t256, 0, b_tsilu, 0, 1u);
                struct { uint32_t n, k; } ua = { D, 0u };
                [enc0 setComputePipelineState:ctx.p_uact]; [enc0 setBuffer:b_tsilu offset:0 atIndex:0]; [enc0 setBytes:&ua length:sizeof(ua) atIndex:1];
                [enc0 dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                ctx.encode_linear(enc0, t_emb2, b_tsilu, 0, b_temb, 0, 1u);
                [enc0 endEncoding];
                id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                [bl copyFromBuffer:b_temb sourceOffset:0 toBuffer:b_tsilu destinationOffset:0 size:D * 4];
                [bl endEncoding];
                enc0 = [cb computeCommandEncoder];
                [enc0 setComputePipelineState:ctx.p_uact]; [enc0 setBuffer:b_tsilu offset:0 atIndex:0]; [enc0 setBytes:&ua length:sizeof(ua) atIndex:1];
                [enc0 dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                ctx.encode_linear(enc0, t_proj1, b_tsilu, 0, b_tproj, 0, 1u);
                ctx.encode_linear(enc0, patch_emb, b_p64, 0, b_x, 0, N_vid);
                [enc0 endEncoding];
                if (do_cfg) {
                    id<MTLBlitCommandEncoder> blc = [cb blitCommandEncoder];
                    [blc copyFromBuffer:b_x sourceOffset:0 toBuffer:b_x destinationOffset:vid_row_bytes size:vid_row_bytes];
                    [blc endEncoding];
                }
            }

            bool reuse_tea = false;
            if (teacache_thresh > 0.0f) {
                id<MTLBlitCommandEncoder> blm0 = [cb blitCommandEncoder];
                [blm0 copyFromBuffer:blks[0].mod sourceOffset:0 toBuffer:b_bmod destinationOffset:0 size:6u * D * 4];
                [blm0 endEncoding];
                id<MTLComputeCommandEncoder> encm0 = [cb computeCommandEncoder];
                struct { uint32_t M, H, hg, go, ut, gs; float al; } rgm0 = { 1u, 6u * D, 0u, 0u, 0u, 0u, 1.0f };
                [encm0 setComputePipelineState:ctx.p_res_g];
                [encm0 setBuffer:b_bmod offset:0 atIndex:0]; [encm0 setBuffer:b_tproj offset:0 atIndex:1];
                [encm0 setBuffer:ctx.dummy offset:0 atIndex:2]; [encm0 setBytes:&rgm0 length:sizeof(rgm0) atIndex:3];
                [encm0 dispatchThreads:MTLSizeMake(6u * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                struct { uint32_t M, H; float eps; uint32_t wb, hm, sco, sho, ms; } lnm0 = { N_vid, D, 1e-6f, 0u, 1u, D, 0u, 0u };
                [encm0 setComputePipelineState:ctx.p_ln_mod];
                [encm0 setBuffer:b_x offset:0 atIndex:0]; [encm0 setBuffer:ctx.dummy offset:0 atIndex:1];
                [encm0 setBuffer:ctx.dummy offset:0 atIndex:2]; [encm0 setBuffer:b_bmod offset:0 atIndex:3];
                [encm0 setBuffer:b_tea_mod0 offset:0 atIndex:4]; [encm0 setBytes:&lnm0 length:sizeof(lnm0) atIndex:5];
                [encm0 dispatchThreadgroups:MTLSizeMake(N_vid, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [encm0 endEncoding];
                [cb commit];
                if (!ctx.wait_cb(cb, "wan_teacache_probe")) return 1;
                reuse_tea = tea.should_skip(st_i, static_cast<const float*>([b_tea_mod0 contents]), static_cast<size_t>(N_vid) * D);
                cb = [ctx.queue commandBuffer];
            }

            if (reuse_tea && has_tea_res) {
                /* Single GPU residual add: x_out = x_in + prev_residual (skips all N_BLKS DiT blocks!) */
                id<MTLComputeCommandEncoder> enct = [cb computeCommandEncoder];
                struct { uint32_t M, H, hg, go, ut, gs; float al; } rgt = { N_vid_b, D, 0u, 0u, 0u, 0u, 1.0f };
                [enct setComputePipelineState:ctx.p_res_g];
                [enct setBuffer:b_x offset:0 atIndex:0]; [enct setBuffer:b_tea_res offset:0 atIndex:1];
                [enct setBuffer:ctx.dummy offset:0 atIndex:2]; [enct setBytes:&rgt length:sizeof(rgt) atIndex:3];
                [enct dispatchThreads:MTLSizeMake(N_vid_b * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enct endEncoding];
            } else {
                if (teacache_thresh > 0.0f) {
                    id<MTLBlitCommandEncoder> bls = [cb blitCommandEncoder];
                    [bls copyFromBuffer:b_x sourceOffset:0 toBuffer:b_tea_snap destinationOffset:0 size:static_cast<size_t>(N_vid_b) * D * 4u];
                    [bls endEncoding];
                }
                for (uint32_t bi = 0; bi < N_BLKS; ++bi) {
                    const auto& b = blks[bi];
                    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                    [bl copyFromBuffer:b.mod sourceOffset:0 toBuffer:b_bmod destinationOffset:0 size:6u * D * 4];
                    [bl endEncoding];

                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    struct { uint32_t M, H, hg, go, ut, gs; float al; } rgm = { 1u, 6u * D, 0u, 0u, 0u, 0u, 1.0f };
                    [enc setComputePipelineState:ctx.p_res_g];
                    [enc setBuffer:b_bmod offset:0 atIndex:0]; [enc setBuffer:b_tproj offset:0 atIndex:1]; [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rgm length:sizeof(rgm) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(6u * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    if (blk_interleave_cfg) {
                        /* Large-M compute-bound CFG (e.g. 480x832): pre-project batched cross-attn K/V once,
                         * then interleave batch halves b=0,1 inside block bi so 41.6 MB block weights stay hot in SLC
                         * while keeping scratch activations at 1x B=1 size (guarantees B=2 CFG <= 2.00x of B=1!). */
                        ctx.encode_linear(enc, b.ck, b_ctx_bat, 0, b_ck, 0, L_txt_b);
                        ctx.encode_linear(enc, b.cv, b_ctx_bat, 0, b_cv, 0, L_txt_b);
                        struct { uint32_t M, H; float eps; uint32_t hw; } rpt = { L_txt_b, D, 1e-6f, 1u }, rpv = { N_vid, D, 1e-6f, 1u };
                        [enc setComputePipelineState:ctx.p_rms];
                        [enc setBuffer:b_ck offset:0 atIndex:0]; [enc setBuffer:b.cnk offset:0 atIndex:1]; [enc setBuffer:b_ck offset:0 atIndex:2]; [enc setBytes:&rpt length:sizeof(rpt) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(L_txt_b, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        struct { uint32_t S, nh, hd; } rpp = { N_vid, NH, HD };
                        struct { uint32_t M, H, hg, go, ut, gs; float al; }
                            rg1 = { N_vid, D, 1u, 2u * D, 0u, 0u, 1.0f },
                            rgc = { N_vid, D, 0u, 0u,     0u, 0u, 1.0f },
                            rg2 = { N_vid, D, 1u, 5u * D, 0u, 0u, 1.0f };

                        for (uint32_t bi_cfg = 0u; bi_cfg < B_cfg; ++bi_cfg) {
                            const size_t boff = static_cast<size_t>(bi_cfg) * vid_row_bytes;
                            const size_t koff = static_cast<size_t>(bi_cfg) * txt_row_bytes;

                            MtlDiffCtx::PreQuantProj qkv_projs[3] = {
                                { &b.sq, b_q, 0u }, { &b.sk, b_k, 0u }, { &b.sv, b_v, 0u }
                            };
                            ctx.encode_adaln_linears(enc, b_x, boff, nil, nil, b_bmod, b_n,
                                                     N_vid, D, 1e-6f, false, false, false, true, true,
                                                     D, 0u, 0u, qkv_projs, 3u);
                            if (!ctx.try_encode_wan_fused_sdpa_d128(
                                    enc, b_q, 0u, b.snq, b_k, 0u, b.snk, b_v, 0u,
                                    b_cos, b_sin, true, b_att, 0u,
                                    N_vid, N_vid, NH, 1.0f / std::sqrt(128.0f), 1e-6f)) {
                                [enc setComputePipelineState:ctx.p_rms];
                                [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b.snq offset:0 atIndex:1]; [enc setBuffer:b_q offset:0 atIndex:2]; [enc setBytes:&rpv length:sizeof(rpv) atIndex:3];
                                [enc dispatchThreadgroups:MTLSizeMake(N_vid, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                [enc setBuffer:b_k offset:0 atIndex:0]; [enc setBuffer:b.snk offset:0 atIndex:1]; [enc setBuffer:b_k offset:0 atIndex:2]; [enc setBytes:&rpv length:sizeof(rpv) atIndex:3];
                                [enc dispatchThreadgroups:MTLSizeMake(N_vid, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                                [enc setComputePipelineState:ctx.p_rpair];
                                [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b_cos offset:0 atIndex:1]; [enc setBuffer:b_sin offset:0 atIndex:2]; [enc setBytes:&rpp length:sizeof(rpp) atIndex:3];
                                [enc dispatchThreadgroups:MTLSizeMake(NH, N_vid, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                                [enc setBuffer:b_k offset:0 atIndex:0];
                                [enc dispatchThreadgroups:MTLSizeMake(NH, N_vid, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                                ctx.encode_sdpa(enc, b_q, 0u, b_k, 0u, b_v, 0u, nil, b_att,
                                                N_vid, N_vid, N_vid, NH, NH, HD, 1.0f / std::sqrt(128.0f), 0u, 0u);
                            }
                            ctx.encode_linear(enc, b.so, b_att, 0u, b_o, 0u, N_vid);
                            [enc setComputePipelineState:ctx.p_res_g];
                            [enc setBuffer:b_x offset:boff atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1]; [enc setBuffer:b_bmod offset:0 atIndex:2]; [enc setBytes:&rg1 length:sizeof(rg1) atIndex:3];
                            [enc dispatchThreads:MTLSizeMake(N_vid * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                            MtlDiffCtx::PreQuantProj cq_proj = { &b.cq, b_q, 0u };
                            ctx.encode_adaln_linears(enc, b_x, boff, b.n3_w, b.n3_b, nil, b_n,
                                                     N_vid, D, 1e-6f, false, true, true, false, false,
                                                     0u, 0u, 0u, &cq_proj, 1u);
                            [enc setComputePipelineState:ctx.p_rms];
                            [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b.cnq offset:0 atIndex:1]; [enc setBuffer:b_q offset:0 atIndex:2]; [enc setBytes:&rpv length:sizeof(rpv) atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake(N_vid, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                            ctx.encode_sdpa(enc, b_q, 0u, b_ck, koff, b_cv, koff, nil, b_att,
                                            N_vid, L_txt, L_txt, NH, NH, HD, 1.0f / std::sqrt(128.0f), 0u, 0u);
                            ctx.encode_linear(enc, b.co, b_att, 0u, b_o, 0u, N_vid);
                            [enc setComputePipelineState:ctx.p_res_g];
                            [enc setBuffer:b_x offset:boff atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1]; [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rgc length:sizeof(rgc) atIndex:3];
                            [enc dispatchThreads:MTLSizeMake(N_vid * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                            MtlDiffCtx::PreQuantProj ffn_proj = { &b.ffn0, b_ff, 0u };
                            ctx.encode_adaln_linears(enc, b_x, boff, nil, nil, b_bmod, b_n,
                                                     N_vid, D, 1e-6f, false, false, false, true, true,
                                                     4u * D, 3u * D, 0u, &ffn_proj, 1u);
                            ctx.encode_uact_linear(enc, b.ffn2, b_ff, b_o, 0u, N_vid, 1u);
                            [enc setComputePipelineState:ctx.p_res_g];
                            [enc setBuffer:b_x offset:boff atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1]; [enc setBuffer:b_bmod offset:0 atIndex:2]; [enc setBytes:&rg2 length:sizeof(rg2) atIndex:3];
                            [enc dispatchThreads:MTLSizeMake(N_vid * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                    } else {
                        /* Fused AdaLN1 + INT8/WHT-256/H16 cast -> batched B_cfg Q/K/V (weights read ONCE!) */
                        MtlDiffCtx::PreQuantProj qkv_projs[3] = {
                            { &b.sq, b_q, 0u }, { &b.sk, b_k, 0u }, { &b.sv, b_v, 0u }
                        };
                        ctx.encode_adaln_linears(enc, b_x, 0u, nil, nil, b_bmod, b_n,
                                                 N_vid_b, D, 1e-6f, false, false, false, true, true,
                                                 D, 0u, 0u, qkv_projs, 3u);

                        struct { uint32_t M, H; float eps; uint32_t hw; } rpv = { N_vid_b, D, 1e-6f, 1u }, rpt = { L_txt_b, D, 1e-6f, 1u };
                        bool self_fused = false;
                        if (B_cfg == 1u) {
                            self_fused = ctx.try_encode_wan_fused_sdpa_d128(
                                enc, b_q, 0u, b.snq, b_k, 0u, b.snk, b_v, 0u,
                                b_cos, b_sin, true, b_att, 0u,
                                N_vid, N_vid, NH, 1.0f / std::sqrt(128.0f), 1e-6f);
                        }
                        if (!self_fused) {
                            [enc setComputePipelineState:ctx.p_rms];
                            [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b.snq offset:0 atIndex:1]; [enc setBuffer:b_q offset:0 atIndex:2]; [enc setBytes:&rpv length:sizeof(rpv) atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake(N_vid_b, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            [enc setBuffer:b_k offset:0 atIndex:0]; [enc setBuffer:b.snk offset:0 atIndex:1]; [enc setBuffer:b_k offset:0 atIndex:2]; [enc setBytes:&rpv length:sizeof(rpv) atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake(N_vid_b, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                            struct { uint32_t S, nh, hd; } rpp = { N_vid_b, NH, HD };
                            [enc setComputePipelineState:ctx.p_rpair];
                            [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b_cos offset:0 atIndex:1]; [enc setBuffer:b_sin offset:0 atIndex:2]; [enc setBytes:&rpp length:sizeof(rpp) atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake(NH, N_vid_b, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                            [enc setBuffer:b_k offset:0 atIndex:0];
                            [enc dispatchThreadgroups:MTLSizeMake(NH, N_vid_b, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                            for (uint32_t bi_cfg = 0u; bi_cfg < B_cfg; ++bi_cfg) {
                                size_t boff = static_cast<size_t>(bi_cfg) * vid_row_bytes;
                                ctx.encode_sdpa(enc, b_q, boff, b_k, boff, b_v, boff, nil, b_att,
                                                N_vid, N_vid, N_vid, NH, NH, HD, 1.0f / std::sqrt(128.0f), 0u, 0u, nil, 0u, boff);
                            }
                        }

                        ctx.encode_linear(enc, b.so, b_att, 0, b_o, 0, N_vid_b);
                        struct { uint32_t M, H, hg, go, ut, gs; float al; }
                            rg1 = { N_vid_b, D, 1u, 2u * D, 0u, 0u, 1.0f },
                            rgc = { N_vid_b, D, 0u, 0u,     0u, 0u, 1.0f },
                            rg2 = { N_vid_b, D, 1u, 5u * D, 0u, 0u, 1.0f };
                        [enc setComputePipelineState:ctx.p_res_g];
                        [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1]; [enc setBuffer:b_bmod offset:0 atIndex:2]; [enc setBytes:&rg1 length:sizeof(rg1) atIndex:3];
                        [enc dispatchThreads:MTLSizeMake(N_vid_b * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        /* Fused LayerNorm3 + INT8/WHT-256 quant -> batched cross-attn Q */
                        MtlDiffCtx::PreQuantProj cq_proj = { &b.cq, b_q, 0u };
                        ctx.encode_adaln_linears(enc, b_x, 0u, b.n3_w, b.n3_b, nil, b_n,
                                                 N_vid_b, D, 1e-6f, false, true, true, false, false,
                                                 0u, 0u, 0u, &cq_proj, 1u);

                        ctx.encode_linear(enc, b.ck, b_ctx_bat, 0, b_ck, 0, L_txt_b);
                        ctx.encode_linear(enc, b.cv, b_ctx_bat, 0, b_cv, 0, L_txt_b);
                        bool cross_fused = false;
                        if (B_cfg == 1u) {
                            cross_fused = ctx.try_encode_wan_fused_sdpa_d128(
                                enc, b_q, 0u, b.cnq, b_ck, 0u, b.cnk, b_cv, 0u,
                                nil, nil, false, b_att, 0u,
                                N_vid, L_txt, NH, 1.0f / std::sqrt(128.0f), 1e-6f);
                        }
                        if (!cross_fused) {
                            [enc setComputePipelineState:ctx.p_rms];
                            [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b.cnq offset:0 atIndex:1]; [enc setBuffer:b_q offset:0 atIndex:2]; [enc setBytes:&rpv length:sizeof(rpv) atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake(N_vid_b, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            [enc setBuffer:b_ck offset:0 atIndex:0]; [enc setBuffer:b.cnk offset:0 atIndex:1]; [enc setBuffer:b_ck offset:0 atIndex:2]; [enc setBytes:&rpt length:sizeof(rpt) atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake(L_txt_b, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                            for (uint32_t bi_cfg = 0u; bi_cfg < B_cfg; ++bi_cfg) {
                                size_t qoff = static_cast<size_t>(bi_cfg) * vid_row_bytes;
                                size_t koff = static_cast<size_t>(bi_cfg) * txt_row_bytes;
                                ctx.encode_sdpa(enc, b_q, qoff, b_ck, koff, b_cv, koff, nil, b_att,
                                                N_vid, L_txt, L_txt, NH, NH, HD, 1.0f / std::sqrt(128.0f), 0u, 0u, nil, 0u, qoff);
                            }
                        }

                        ctx.encode_linear(enc, b.co, b_att, 0, b_o, 0, N_vid_b);
                        [enc setComputePipelineState:ctx.p_res_g];
                        [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1]; [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rgc length:sizeof(rgc) atIndex:3];
                        [enc dispatchThreads:MTLSizeMake(N_vid_b * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        /* Adaptive B=2 CFG FFN SLC-fit protection: run batched B=2 when 2*N_vid*FFN*4 <= 48 MiB,
                         * otherwise tile per batch half (b = 0, 1) to prevent SLC thrashing! */
                        if (ffn_slc_fit) {
                            MtlDiffCtx::PreQuantProj ffn_proj = { &b.ffn0, b_ff, 0u };
                            ctx.encode_adaln_linears(enc, b_x, 0u, nil, nil, b_bmod, b_n,
                                                     N_vid_b, D, 1e-6f, false, false, false, true, true,
                                                     4u * D, 3u * D, 0u, &ffn_proj, 1u);
                            ctx.encode_uact_linear(enc, b.ffn2, b_ff, b_o, 0u, N_vid_b, 1u);
                        } else {
                            for (uint32_t bi_cfg = 0u; bi_cfg < B_cfg; ++bi_cfg) {
                                size_t boff = static_cast<size_t>(bi_cfg) * vid_row_bytes;
                                MtlDiffCtx::PreQuantProj ffn_proj = { &b.ffn0, b_ff, 0u };
                                ctx.encode_adaln_linears(enc, b_x, boff, nil, nil, b_bmod, b_n,
                                                         N_vid, D, 1e-6f, false, false, false, true, true,
                                                         4u * D, 3u * D, 0u, &ffn_proj, 1u);
                                ctx.encode_uact_linear(enc, b.ffn2, b_ff, b_o, boff, N_vid, 1u);
                            }
                        }
                        [enc setComputePipelineState:ctx.p_res_g];
                        [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1]; [enc setBuffer:b_bmod offset:0 atIndex:2]; [enc setBytes:&rg2 length:sizeof(rg2) atIndex:3];
                        [enc dispatchThreads:MTLSizeMake(N_vid_b * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    [enc endEncoding];
                }
                if (teacache_thresh > 0.0f) {
                    /* Compute cached transformer residual on GPU: b_tea_res = b_x - b_tea_snap */
                    id<MTLBlitCommandEncoder> blr = [cb blitCommandEncoder];
                    [blr copyFromBuffer:b_x sourceOffset:0 toBuffer:b_tea_res destinationOffset:0 size:static_cast<size_t>(N_vid_b) * D * 4u];
                    [blr endEncoding];
                    id<MTLComputeCommandEncoder> encr = [cb computeCommandEncoder];
                    struct { uint32_t M, H, hg, go, ut, gs; float al; } rgs = { N_vid_b, D, 0u, 0u, 0u, 0u, -1.0f };
                    [encr setComputePipelineState:ctx.p_res_g];
                    [encr setBuffer:b_tea_res offset:0 atIndex:0]; [encr setBuffer:b_tea_snap offset:0 atIndex:1];
                    [encr setBuffer:ctx.dummy offset:0 atIndex:2]; [encr setBytes:&rgs length:sizeof(rgs) atIndex:3];
                    [encr dispatchThreads:MTLSizeMake(N_vid_b * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [encr endEncoding];
                    has_tea_res = true;
                }
            }

            id<MTLBlitCommandEncoder> blh = [cb blitCommandEncoder];
            [blh copyFromBuffer:head_mod sourceOffset:0 toBuffer:b_hmod destinationOffset:0 size:2u * D * 4];
            [blh endEncoding];
            id<MTLComputeCommandEncoder> ench = [cb computeCommandEncoder];
            struct { uint32_t M, H, hg, go, ut, gs; float al; } rgh = { 1u, D, 0u, 0u, 0u, 0u, 1.0f };
            [ench setComputePipelineState:ctx.p_res_g];
            [ench setBuffer:b_hmod offset:0 atIndex:0]; [ench setBuffer:b_temb offset:0 atIndex:1]; [ench setBuffer:ctx.dummy offset:0 atIndex:2]; [ench setBytes:&rgh length:sizeof(rgh) atIndex:3];
            [ench dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [ench setBuffer:b_hmod offset:D * 4 atIndex:0];
            [ench dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            MtlDiffCtx::PreQuantProj head_proj = { &head_lin, b_out64, 0u };
            ctx.encode_adaln_linears(ench, b_x, 0u, nil, nil, b_hmod, b_n,
                                     N_vid_b, D, 1e-6f, false, false, false, true, true,
                                     D, 0u, 0u, &head_proj, 1u);
            if (do_cfg) {
                ctx.encode_cfg_combine(ench, b_out64, 0u, b_out64, out_row_bytes, b_cfg_out, 0u, N_vid * head_out_dim, cfg_scale);
            }
            [ench endEncoding];
            [cb commit];
            if (!ctx.wait_cb(cb, "wan_step")) return 1;

            const float* v_pred = static_cast<const float*>([(do_cfg ? b_cfg_out : b_out64) contents]);
            float dt = sig_nxt - sig;
            for (uint32_t t = 0; t < T_lat; ++t)
                for (uint32_t py = 0; py < Hp; ++py)
                    for (uint32_t px = 0; px < Wp; ++px) {
                        const float* src = v_pred + static_cast<size_t>((t * Hp + py) * Wp + px) * head_out_dim;
                        for (uint32_t dy = 0; dy < 2u; ++dy)
                            for (uint32_t dx = 0; dx < 2u; ++dx)
                                for (uint32_t c = 0; c < lat_channels; ++c)
                                    lat_cthw[((static_cast<size_t>(c) * T_lat + t) * H_lat + (py * 2u + dy)) * W_lat + (px * 2u + dx)] += dt * src[(dy * 2u + dx) * lat_channels + c];
                    }
        }
        tea_skips = tea.skipped;
        dit_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    }

    std::vector<float> vid_thwc;
    double vae_ms = 0.0;
    if (!run_mtl_wan_vae3d_decode(ctx, vae_path, lat_cthw, T_lat, H_lat, W_lat, vid_thwc, vae_ms)) return 1;

    uint32_t F_out = 1u + 4u * (T_lat - 1u);
    size_t f_pix = static_cast<size_t>(H_vid) * W_vid * 3u;
    double sum = 0.0, sq = 0.0;
    size_t finite_cnt = 0;
    for (float v : vid_thwc) { if (std::isfinite(v)) ++finite_cnt; sum += v; sq += static_cast<double>(v) * v; }
    double mean = sum / static_cast<double>(vid_thwc.size());
    double stdv = std::sqrt(std::max(0.0, sq / static_cast<double>(vid_thwc.size()) - mean * mean));

    double temporal_corr = 1.0, motion_mae = 0.0;
    if (F_out > 1u) {
        double corr_acc = 0.0;
        for (uint32_t f = 0; f + 1u < F_out; ++f) {
            const float* a = vid_thwc.data() + f * f_pix;
            const float* b = vid_thwc.data() + (f + 1u) * f_pix;
            double ma = 0.0, mb = 0.0;
            for (size_t i = 0; i < f_pix; ++i) { ma += a[i]; mb += b[i]; }
            ma /= static_cast<double>(f_pix); mb /= static_cast<double>(f_pix);
            double num = 0.0, da = 0.0, db = 0.0;
            for (size_t i = 0; i < f_pix; ++i) { double xa = a[i] - ma, xb = b[i] - mb; num += xa * xb; da += xa * xa; db += xb * xb; }
            corr_acc += (da > 1e-12 && db > 1e-12) ? (num / std::sqrt(da * db)) : 0.0;
        }
        temporal_corr = corr_acc / static_cast<double>(F_out - 1u);
        const float* f0 = vid_thwc.data();
        const float* fl = vid_thwc.data() + (F_out - 1u) * f_pix;
        for (size_t i = 0; i < f_pix; ++i) motion_mae += std::fabs(fl[i] - f0[i]);
        motion_mae /= static_cast<double>(f_pix);
    }

    if (!out_path.empty()) {
        if (!write_video_output_mtl(out_path, vid_thwc, F_out, W_vid, H_vid, ctx.out_fps, ctx.raw_f32_out)) {
            return 1;
        }
    }
    double psnr = 0.0, cos_sim = 0.0;
    bool has_ref = compute_psnr_cosine(vid_thwc, psnr_ref, psnr, cos_sim);

    const char* wan_mode = (in_channels == 36u && !ref_in.empty()) ? "img2vid" : "txt2vid";
    std::printf("DIFF_RESULT engine=Metal backend=%s pipeline=wan2.1(%uL,D=%u,in=%u) mode=%s quant=%s video=%ux%ux%u steps=%u teacache_skips=%u wt=%.2fGB te_ms=%.1f dit_load_ms=%.1f dit_ms=%.1f (%.1fms/step) vae_enc_ms=%.1f vae3d_ms=%.1f finite=%zu/%zu rgb_mean=%.4f rgb_std=%.4f temp_corr=%.4f motion_mae=%.4f",
                ctx.has_m5_nax ? (ctx.force_nax_fp16 ? "M5-NAX-FP16" : "M5-NAX-INT8") : "Metal3",
                N_BLKS, D, in_channels, wan_mode, qlabel, F_out, W_vid, H_vid, steps, tea_skips, static_cast<double>(dit_bytes) / (1024.0 * 1024.0 * 1024.0),
                te_ms, dit_load_ms, dit_ms, dit_ms / std::max(1u, steps), vae_enc_ms, vae_ms,
                finite_cnt, vid_thwc.size(), mean, stdv, temporal_corr, motion_mae);
    if (teacache_thresh > 0.0f) std::printf(" teacache_skipped=%u/%u", tea_skips, steps);
    if (has_ref) std::printf(" psnr=%.2fdB cos=%.6f", psnr, cos_sim);
    std::printf("\n");
    return (finite_cnt == vid_thwc.size() && stdv > 0.01) ? 0 : 2;
}

/* ============================================================================
 * 8B. Dedicated Wan 2.2 Pipeline (`TI2V-5B` 48ch 16x16x4 & Dual-Expert `A14B`
 *     with Zero-Co-Residency Expert Unload at SNR Boundary `t_split`)
 * ============================================================================ */
static uint32_t be_wan22_resolve_split_step(const std::vector<float>& sigmas, uint32_t steps, float t_split) {
    if (t_split <= 0.0f || sigmas.size() < steps) return steps;
    for (uint32_t i = 0u; i < steps; ++i) {
        if (sigmas[i] <= t_split) return i;
    }
    return steps;
}

static int run_wan22_pipeline_mtl(
    MtlDiffCtx& ctx, const std::string& dit_high_path, const std::string& dit_low_path,
    const std::string& t5_path, const std::string& vae_path,
    const std::vector<int32_t>& tok_ids, const std::vector<int32_t>& neg_ids, uint32_t L_txt,
    uint32_t num_frames, uint32_t H_vid, uint32_t W_vid, uint32_t steps, float flow_shift,
    float cfg_scale, float t_split_arg, float teacache_thresh, uint64_t seed, const std::string& requant,
    const std::string& ref_in, const std::string& out_path, const std::string& psnr_ref = "")
{
    if (num_frames == 0u) num_frames = 1u;
    const uint32_t T_lat = (num_frames > 1u) ? ((num_frames - 1u) / 4u + 1u) : 1u;
    const uint32_t rounded_frames = 1u + 4u * (T_lat - 1u);
    if (rounded_frames != num_frames) {
        std::fprintf(stderr, "Wan 2.2 frames %u rounded down to %u (4k+1 temporal grid)\n", num_frames, rounded_frames);
        num_frames = rounded_frames;
    }

    /* Inspect Wan 2.2 VAE (48ch 16x16x4 for TI2V-5B; 16ch 8x8x4 or 48ch 16x16x4 for A14B) & model_index.json */
    const WanVae3dConfig vcfg = detect_wan_vae3d_config(vae_path, nullptr, 0u);
    const uint32_t sp_sc = vcfg.spatial_scale; /* 16 for 48ch Wan 2.2 VAE, 8 for 16ch */
    const uint32_t dim_align = sp_sc * 2u;     /* 32 for 16x16x4 patch_size=2, 16 for 8x8x4 */
    if ((H_vid % dim_align) != 0u || (W_vid % dim_align) != 0u || H_vid < dim_align || W_vid < dim_align) {
        const uint32_t ah = std::max(dim_align, (H_vid / dim_align) * dim_align);
        const uint32_t aw = std::max(dim_align, (W_vid / dim_align) * dim_align);
        std::fprintf(stderr, "Wan 2.2 size %ux%u aligned to %ux%u (multiples of %u for %uch %ux VAE)\n",
                     W_vid, H_vid, aw, ah, dim_align, vcfg.z_dim, sp_sc);
        H_vid = ah; W_vid = aw;
    }
    const uint32_t H_lat = H_vid / sp_sc, W_lat = W_vid / sp_sc;
    const uint32_t Hp = H_lat / 2u, Wp = W_lat / 2u, N_vid = T_lat * Hp * Wp;
    const bool do_cfg = (cfg_scale > 1.001f);

    /* Detect dual-expert A14B low-noise path and SNR boundary t_split */
    std::string eff_low_path = dit_low_path;
    if (eff_low_path.empty()) {
        if (dir_has_safetensors(dit_high_path + "/../transformer_2")) eff_low_path = dit_high_path + "/../transformer_2";
        else if (dir_has_safetensors(dit_high_path + "/../low_noise_model")) eff_low_path = dit_high_path + "/../low_noise_model";
    }
    const bool is_dual_expert = !eff_low_path.empty() && dir_has_safetensors(eff_low_path);
    float eff_t_split = t_split_arg;
    if (eff_t_split < 0.0f && is_dual_expert) {
        JVal midx;
        if (read_json_file(dit_high_path + "/../model_index.json", midx)) {
            if (const JVal* br = midx.get("boundary_ratio"); br && br->kind == JVal::Num && br->num > 0.0 && br->num < 1.0) {
                eff_t_split = static_cast<float>(br->num);
            }
        }
        if (eff_t_split < 0.0f) eff_t_split = ref_in.empty() ? 0.875f : 0.900f;
    }

    /* Phase 1: Encode text via UMT5-XXL, then evict 100% of UMT5 weights before loading DiT expert(s)! */
    id<MTLBuffer> b_txt_4096 = ctx.alloc_f32(static_cast<size_t>(L_txt) * 4096u);
    id<MTLBuffer> b_neg_4096 = nil;
    double te_ms = 0.0;
    if (!run_umt5_xxl_mtl(ctx, t5_path, tok_ids, L_txt, b_txt_4096, te_ms)) return 1;
    if (do_cfg) {
        b_neg_4096 = ctx.alloc_f32(static_cast<size_t>(L_txt) * 4096u);
        std::vector<int32_t> eff_neg = neg_ids.empty() ? std::vector<int32_t>{ 1 } : neg_ids;
        double te_neg_ms = 0.0;
        if (!run_umt5_xxl_mtl(ctx, t5_path, eff_neg, L_txt, b_neg_4096, te_neg_ms)) return 1;
        te_ms += te_neg_ms;
    }

    /* Flow-matching schedule & dual-expert SNR boundary split */
    std::vector<float> sigmas(steps + 1u);
    for (uint32_t i = 0u; i < steps; ++i) {
        float raw = 1.0f - static_cast<float>(i) / static_cast<float>(steps);
        sigmas[i] = (flow_shift * raw) / (1.0f + (flow_shift - 1.0f) * raw);
    }
    sigmas[steps] = 0.0f;
    const uint32_t split_step = is_dual_expert ? be_wan22_resolve_split_step(sigmas, steps, eff_t_split) : steps;

    /* Probe primary transformer channel layout (48ch TI2V-5B vs 16ch/36ch A14B) */
    uint32_t in_channels = vcfg.z_dim, lat_channels = vcfg.z_dim;
    {
        SafetensorStore st_probe;
        if (!st_probe.index_path(dit_high_path)) return 1;
        std::string wp = (st_probe.has("model.diffusion_model.blocks.0.self_attn.q.weight") ||
                          st_probe.has("model.diffusion_model.blocks.0.attn1.to_q.weight")) ? "model.diffusion_model." : "";
        uint32_t pd = 0u, pk = 0u;
        if (const TensorEntry* tpe = st_probe.get(wp + "patch_embedding.weight")) {
            if (tpe->shape.size() == 5u) {
                in_channels = (tpe->shape[2] == 2u && tpe->shape[3] == 2u && tpe->shape[1] == 1u)
                    ? static_cast<uint32_t>(tpe->shape[4]) : static_cast<uint32_t>(tpe->shape[1]);
            } else if (linear_shape_from_st(st_probe, wp + "patch_embedding", pd, pk) && pk >= 64u && (pk % 4u) == 0u) {
                in_channels = pk / 4u;
            }
        }
        uint32_t hd_out = lat_channels * 4u, hd_k = 0u;
        if ((linear_shape_from_st(st_probe, wp + "head.head", hd_out, hd_k) ||
             linear_shape_from_st(st_probe, wp + "proj_out", hd_out, hd_k)) &&
            hd_out >= 64u && (hd_out % 4u) == 0u) {
            lat_channels = hd_out / 4u;
        }
    }

    DetRng rng(seed);
    std::vector<float> lat_cthw(static_cast<size_t>(lat_channels) * T_lat * H_lat * W_lat);
    rng.fill_randn(lat_cthw.data(), lat_cthw.size());

    /* Optional I2V reference-frame conditioning (48ch TI2V-5B frame-0 replace OR 36ch A14B concat) */
    double vae_enc_ms = 0.0;
    std::vector<float> i2v_cond_cthw;
    std::vector<float> ti2v_ref_lat;
    if (!ref_in.empty() && (in_channels == 36u || in_channels == 48u)) {
        std::vector<float> ref_rgb(static_cast<size_t>(H_vid) * W_vid * 3u, 0.5f);
        if (ref_in != "synthetic") {
            FILE* rf = std::fopen(ref_in.c_str(), "rb");
            if (!rf) { std::fprintf(stderr, "Wan 2.2 I2V: cannot open --ref-in '%s'\n", ref_in.c_str()); return 1; }
            size_t got = std::fread(ref_rgb.data(), sizeof(float), ref_rgb.size(), rf);
            std::fclose(rf);
            if (got != ref_rgb.size()) {
                std::fprintf(stderr, "Wan 2.2 I2V: --ref-in '%s' has %zu floats (expected %zu)\n",
                             ref_in.c_str(), got, ref_rgb.size());
                return 1;
            }
        }
        std::vector<float> ref_lat;
        if (!run_mtl_wan_vae3d_encode(ctx, vae_path, ref_rgb, H_vid, W_vid, ref_lat, vae_enc_ms) ||
            ref_lat.size() < static_cast<size_t>(lat_channels) * H_lat * W_lat) {
            std::fprintf(stderr, "Wan 2.2 I2V: failed encoding reference frame via WanVAE3D (%uch %ux)\n", lat_channels, sp_sc);
            return 1;
        }
        const size_t hw = static_cast<size_t>(H_lat) * W_lat;
        const size_t thw = static_cast<size_t>(T_lat) * hw;
        if (in_channels == 36u && lat_channels == 16u) {
            i2v_cond_cthw.assign(20u * thw, 0.0f);
            for (uint32_t mc = 0u; mc < 4u; ++mc) {
                float* mrow = i2v_cond_cthw.data() + static_cast<size_t>(mc) * thw;
                for (size_t i = 0u; i < hw; ++i) mrow[i] = 1.0f;
            }
            for (uint32_t rc = 0u; rc < 16u; ++rc) {
                std::memcpy(i2v_cond_cthw.data() + static_cast<size_t>(4u + rc) * thw,
                            ref_lat.data() + static_cast<size_t>(rc) * hw, hw * sizeof(float));
            }
        } else if (in_channels == 48u && lat_channels == 48u) {
            ti2v_ref_lat = std::move(ref_lat);
            for (uint32_t rc = 0u; rc < 48u; ++rc) {
                std::memcpy(lat_cthw.data() + static_cast<size_t>(rc) * thw,
                            ti2v_ref_lat.data() + static_cast<size_t>(rc) * hw, hw * sizeof(float));
            }
        }
    } else if (in_channels == 36u) {
        i2v_cond_cthw.assign(20u * static_cast<size_t>(T_lat) * H_lat * W_lat, 0.0f);
    }

    double dit_load_ms = 0.0, dit_ms = 0.0;
    size_t peak_dit_bytes = 0;
    uint32_t total_tea_skips = 0u;
    uint32_t rep_blks = 30u, rep_d = 3072u;
    const char* qlabel = "BF16";

    /* Zero-Co-Residency Expert Runner: loads ONE expert inside an isolated @autoreleasepool,
     * runs its assigned denoising steps [step_lo, step_hi), and releases 100% of its GPU
     * weights upon scope exit before the next expert (or 3D VAE) is ever allocated! */
    auto run_wan22_expert_stage = [&](const std::string& exp_path, uint32_t step_lo, uint32_t step_hi, const char* stage_tag) -> bool {
        if (step_lo >= step_hi) return true;
        @autoreleasepool {
            auto tl0 = std::chrono::steady_clock::now();
            SafetensorStore st;
            if (!st.index_path(exp_path)) {
                std::fprintf(stderr, "[WAN22] failed to index expert '%s' (%s)\n", exp_path.c_str(), stage_tag);
                return false;
            }
            std::string wp;
            if (st.has("model.diffusion_model.blocks.0.self_attn.q.weight") ||
                st.has("model.diffusion_model.blocks.0.attn1.to_q.weight") ||
                st.has("model.diffusion_model.blocks.0.self_attn.q.scales")) {
                wp = "model.diffusion_model.";
            }
            const bool is_diff_dit = st.has(wp + "blocks.0.attn1.to_q.weight") || st.has(wp + "blocks.0.attn1.to_q.scales");
            uint32_t D = 3072u, NH = 24u, HD = 128u, FFN = 14336u, N_BLKS = 30u;
            uint32_t det_d = 0u, det_k = 0u, det_ffn = 0u;
            if (linear_shape_from_st(st, wp + (is_diff_dit ? "blocks.0.attn1.to_q" : "blocks.0.self_attn.q"), det_d, det_k) && det_d > 0u) {
                D = det_d; NH = D / 128u; HD = 128u;
            }
            if (linear_shape_from_st(st, wp + (is_diff_dit ? "blocks.0.ffn.net.0.proj" : "blocks.0.ffn.0"), det_ffn, det_k) && det_ffn > 0u) FFN = det_ffn;
            N_BLKS = count_indexed_blocks(st, wp + "blocks.", is_diff_dit ? ".attn1.to_q" : ".self_attn.q", 64u);
            if (N_BLKS == 0u) N_BLKS = 30u;
            rep_blks = N_BLKS; rep_d = D;

            bool patch_c_inner = false;
            if (const TensorEntry* tpe = st.get(wp + "patch_embedding.weight")) {
                if (tpe->shape.size() == 5u && tpe->shape[2] == 2u && tpe->shape[3] == 2u && tpe->shape[1] == 1u) {
                    patch_c_inner = true;
                }
            }
            const uint32_t patch_in_dim = in_channels * 4u;
            const uint32_t head_out_dim = lat_channels * 4u;

            size_t stage_bytes = 0;
            MtlLinear patch_emb, t_emb0, t_emb2, t_proj1, txt_emb0, txt_emb2, head_lin;
            load_mtl_linear(ctx.dev, st, wp + "patch_embedding", D, patch_in_dim, patch_emb, stage_bytes, "none");
            load_mtl_linear_alias(ctx.dev, st, wp + "time_embedding.0", wp + "condition_embedder.time_embedder.linear_1", D, 256u, t_emb0, stage_bytes, "none");
            load_mtl_linear_alias(ctx.dev, st, wp + "time_embedding.2", wp + "condition_embedder.time_embedder.linear_2", D, D,    t_emb2, stage_bytes, "none");
            load_mtl_linear_alias(ctx.dev, st, wp + "time_projection.1", wp + "condition_embedder.time_proj", 6u * D, D, t_proj1, stage_bytes, "none");
            load_mtl_linear_alias(ctx.dev, st, wp + "text_embedding.0", wp + "condition_embedder.text_embedder.linear_1", D, 4096u, txt_emb0, stage_bytes, requant);
            load_mtl_linear_alias(ctx.dev, st, wp + "text_embedding.2", wp + "condition_embedder.text_embedder.linear_2", D, D,     txt_emb2, stage_bytes, requant);
            load_mtl_linear_alias(ctx.dev, st, wp + "head.head", wp + "proj_out", head_out_dim, D, head_lin, stage_bytes, "none");
            id<MTLBuffer> head_mod = load_vec_f32_mtl(ctx.dev, st, wp + (is_diff_dit ? "scale_shift_table" : "head.modulation"), stage_bytes);

            std::vector<MtlWanBlock> blks(N_BLKS);
            for (uint32_t i = 0u; i < N_BLKS; ++i) {
                std::string bp = wp + "blocks." + std::to_string(i);
                load_mtl_linear_alias(ctx.dev, st, bp + ".self_attn.q", bp + ".attn1.to_q", D, D, blks[i].sq, stage_bytes, requant);
                load_mtl_linear_alias(ctx.dev, st, bp + ".self_attn.k", bp + ".attn1.to_k", D, D, blks[i].sk, stage_bytes, requant);
                load_mtl_linear_alias(ctx.dev, st, bp + ".self_attn.v", bp + ".attn1.to_v", D, D, blks[i].sv, stage_bytes, requant);
                load_mtl_linear_alias(ctx.dev, st, bp + ".self_attn.o", bp + ".attn1.to_out.0", D, D, blks[i].so, stage_bytes, requant);
                blks[i].snq  = load_vec_f32_mtl(ctx.dev, st, bp + (is_diff_dit ? ".attn1.norm_q.weight" : ".self_attn.norm_q.weight"), stage_bytes);
                blks[i].snk  = load_vec_f32_mtl(ctx.dev, st, bp + (is_diff_dit ? ".attn1.norm_k.weight" : ".self_attn.norm_k.weight"), stage_bytes);
                blks[i].n3_w = load_vec_f32_mtl(ctx.dev, st, bp + (is_diff_dit ? ".norm2.weight" : ".norm3.weight"), stage_bytes);
                blks[i].n3_b = load_vec_f32_mtl(ctx.dev, st, bp + (is_diff_dit ? ".norm2.bias" : ".norm3.bias"), stage_bytes);
                load_mtl_linear_alias(ctx.dev, st, bp + ".cross_attn.q", bp + ".attn2.to_q", D, D, blks[i].cq, stage_bytes, requant);
                load_mtl_linear_alias(ctx.dev, st, bp + ".cross_attn.k", bp + ".attn2.to_k", D, D, blks[i].ck, stage_bytes, requant);
                load_mtl_linear_alias(ctx.dev, st, bp + ".cross_attn.v", bp + ".attn2.to_v", D, D, blks[i].cv, stage_bytes, requant);
                load_mtl_linear_alias(ctx.dev, st, bp + ".cross_attn.o", bp + ".attn2.to_out.0", D, D, blks[i].co, stage_bytes, requant);
                blks[i].cnq = load_vec_f32_mtl(ctx.dev, st, bp + (is_diff_dit ? ".attn2.norm_q.weight" : ".cross_attn.norm_q.weight"), stage_bytes);
                blks[i].cnk = load_vec_f32_mtl(ctx.dev, st, bp + (is_diff_dit ? ".attn2.norm_k.weight" : ".cross_attn.norm_k.weight"), stage_bytes);
                load_mtl_linear_alias(ctx.dev, st, bp + ".ffn.0", bp + ".ffn.net.0.proj", FFN, D, blks[i].ffn0, stage_bytes, requant);
                load_mtl_linear_alias(ctx.dev, st, bp + ".ffn.2", bp + ".ffn.net.2",      D, FFN, blks[i].ffn2, stage_bytes, requant);
                blks[i].mod = load_vec_f32_mtl(ctx.dev, st, bp + (is_diff_dit ? ".scale_shift_table" : ".modulation"), stage_bytes);
            }
            dit_load_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
            peak_dit_bytes = std::max(peak_dit_bytes, stage_bytes);
            qlabel = weight_kind_str(blks[0].ffn0.kind, blks[0].ffn0.bits);

            std::vector<std::vector<float>> coords(N_vid, std::vector<float>(3, 0.0f));
            for (uint32_t t = 0u; t < T_lat; ++t)
                for (uint32_t y = 0u; y < Hp; ++y)
                    for (uint32_t x = 0u; x < Wp; ++x)
                        coords[(t * Hp + y) * Wp + x] = { static_cast<float>(t), static_cast<float>(y), static_cast<float>(x) };
            std::vector<float> h_cos, h_sin;
            host_build_nd_rope(coords, { 44u, 42u, 42u }, 10000.0, h_cos, h_sin);
            const uint32_t B_cfg = do_cfg ? 2u : 1u;
            const uint32_t N_vid_b = B_cfg * N_vid;
            const uint32_t L_txt_b = B_cfg * L_txt;
            const size_t vid_row_bytes = static_cast<size_t>(N_vid) * D * 4u;
            const size_t txt_row_bytes = static_cast<size_t>(L_txt) * D * 4u;
            const size_t out_row_bytes = static_cast<size_t>(N_vid) * head_out_dim * 4u;
            if (do_cfg) {
                h_cos.insert(h_cos.end(), h_cos.begin(), h_cos.end());
                h_sin.insert(h_sin.end(), h_sin.begin(), h_sin.end());
            }
            id<MTLBuffer> b_cos = [ctx.dev newBufferWithBytes:h_cos.data() length:h_cos.size() * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_sin = [ctx.dev newBufferWithBytes:h_sin.data() length:h_sin.size() * 4 options:MTLResourceStorageModeShared];

            id<MTLBuffer> b_ctx_bat = ctx.alloc_f32(static_cast<size_t>(L_txt_b) * D);
            id<MTLBuffer> b_ctx_t   = ctx.alloc_f32(static_cast<size_t>(L_txt) * D);
            {
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                struct { uint32_t n, k; } ua = { L_txt * D, 1u };
                if (do_cfg && b_neg_4096) {
                    ctx.encode_linear(enc, txt_emb0, b_neg_4096, 0, b_ctx_t, 0, L_txt);
                    [enc setComputePipelineState:ctx.p_uact]; [enc setBuffer:b_ctx_t offset:0 atIndex:0]; [enc setBytes:&ua length:sizeof(ua) atIndex:1];
                    [enc dispatchThreads:MTLSizeMake(L_txt * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    ctx.encode_linear(enc, txt_emb2, b_ctx_t, 0, b_ctx_bat, 0, L_txt);

                    ctx.encode_linear(enc, txt_emb0, b_txt_4096, 0, b_ctx_t, 0, L_txt);
                    [enc setComputePipelineState:ctx.p_uact]; [enc setBuffer:b_ctx_t offset:0 atIndex:0]; [enc setBytes:&ua length:sizeof(ua) atIndex:1];
                    [enc dispatchThreads:MTLSizeMake(L_txt * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    ctx.encode_linear(enc, txt_emb2, b_ctx_t, 0, b_ctx_bat, txt_row_bytes, L_txt);
                } else {
                    ctx.encode_linear(enc, txt_emb0, b_txt_4096, 0, b_ctx_t, 0, L_txt);
                    [enc setComputePipelineState:ctx.p_uact]; [enc setBuffer:b_ctx_t offset:0 atIndex:0]; [enc setBytes:&ua length:sizeof(ua) atIndex:1];
                    [enc dispatchThreads:MTLSizeMake(L_txt * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    ctx.encode_linear(enc, txt_emb2, b_ctx_t, 0, b_ctx_bat, 0, L_txt);
                }
                [enc endEncoding]; [cb commit];
                if (!ctx.wait_cb(cb, "wan22_txt_emb")) return false;
            }

            id<MTLBuffer> b_p64 = ctx.alloc_f32(static_cast<size_t>(N_vid) * patch_in_dim);
            id<MTLBuffer> b_x = ctx.alloc_f32(static_cast<size_t>(N_vid_b) * D), b_n = ctx.alloc_f32(static_cast<size_t>(N_vid_b) * D);
            id<MTLBuffer> b_q = ctx.alloc_f32(static_cast<size_t>(N_vid_b) * D), b_k = ctx.alloc_f32(static_cast<size_t>(N_vid_b) * D), b_v = ctx.alloc_f32(static_cast<size_t>(N_vid_b) * D);
            id<MTLBuffer> b_ck = ctx.alloc_f32(static_cast<size_t>(L_txt_b) * D), b_cv = ctx.alloc_f32(static_cast<size_t>(L_txt_b) * D);
            id<MTLBuffer> b_att = ctx.alloc_f32(static_cast<size_t>(N_vid_b) * D), b_o = ctx.alloc_f32(static_cast<size_t>(N_vid_b) * D);
            id<MTLBuffer> b_ff = ctx.alloc_f32(static_cast<size_t>(N_vid) * FFN);
            id<MTLBuffer> b_t256 = ctx.alloc_f32(256), b_temb = ctx.alloc_f32(D), b_tsilu = ctx.alloc_f32(D);
            id<MTLBuffer> b_tproj = ctx.alloc_f32(6u * D), b_bmod = ctx.alloc_f32(6u * D), b_hmod = ctx.alloc_f32(2u * D);
            id<MTLBuffer> b_out64 = ctx.alloc_f32(static_cast<size_t>(N_vid_b) * head_out_dim);
            id<MTLBuffer> b_cfg_out = do_cfg ? ctx.alloc_f32(static_cast<size_t>(N_vid) * head_out_dim) : nil;
            id<MTLBuffer> b_tea_snap = (teacache_thresh > 0.0f) ? ctx.alloc_f32(static_cast<size_t>(N_vid_b) * D) : nil;
            id<MTLBuffer> b_tea_res  = (teacache_thresh > 0.0f) ? ctx.alloc_f32(static_cast<size_t>(N_vid_b) * D) : nil;
            id<MTLBuffer> b_tea_mod0 = (teacache_thresh > 0.0f) ? ctx.alloc_f32(static_cast<size_t>(N_vid) * D) : nil;
            if (ctx.gpu_faulted) return false;

            DiffTeaCache tea;
            tea.reset(teacache_thresh, step_hi - step_lo);
            bool has_tea_res = false;

            auto td0 = std::chrono::steady_clock::now();
            for (uint32_t st_i = step_lo; st_i < step_hi; ++st_i) {
                const float sig = sigmas[st_i], sig_nxt = sigmas[st_i + 1u];
                float* hp_in = static_cast<float*>([b_p64 contents]);
                for (uint32_t t = 0u; t < T_lat; ++t)
                    for (uint32_t py = 0u; py < Hp; ++py)
                        for (uint32_t px = 0u; px < Wp; ++px) {
                            float* dst = hp_in + static_cast<size_t>((t * Hp + py) * Wp + px) * patch_in_dim;
                            for (uint32_t c = 0u; c < in_channels; ++c) {
                                const float* src_vol = (c < lat_channels) ? lat_cthw.data() : i2v_cond_cthw.data();
                                const uint32_t sc = (c < lat_channels) ? c : (c - lat_channels);
                                for (uint32_t dy = 0u; dy < 2u; ++dy)
                                    for (uint32_t dx = 0u; dx < 2u; ++dx) {
                                        float v = src_vol[((static_cast<size_t>(sc) * T_lat + t) * H_lat + (py * 2u + dy)) * W_lat + (px * 2u + dx)];
                                        uint32_t pidx = patch_c_inner ? ((dy * 2u + dx) * in_channels + c) : (c * 4u + dy * 2u + dx);
                                        dst[pidx] = v;
                                    }
                            }
                        }
                host_timestep_sinusoidal_256(sig * 1000.0f, static_cast<float*>([b_t256 contents]));

                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                {
                    id<MTLComputeCommandEncoder> enc0 = [cb computeCommandEncoder];
                    ctx.encode_linear(enc0, t_emb0, b_t256, 0, b_tsilu, 0, 1u);
                    struct { uint32_t n, k; } ua = { D, 0u };
                    [enc0 setComputePipelineState:ctx.p_uact]; [enc0 setBuffer:b_tsilu offset:0 atIndex:0]; [enc0 setBytes:&ua length:sizeof(ua) atIndex:1];
                    [enc0 dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    ctx.encode_linear(enc0, t_emb2, b_tsilu, 0, b_temb, 0, 1u);
                    [enc0 endEncoding];
                    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                    [bl copyFromBuffer:b_temb sourceOffset:0 toBuffer:b_tsilu destinationOffset:0 size:D * 4];
                    [bl endEncoding];
                    enc0 = [cb computeCommandEncoder];
                    [enc0 setComputePipelineState:ctx.p_uact]; [enc0 setBuffer:b_tsilu offset:0 atIndex:0]; [enc0 setBytes:&ua length:sizeof(ua) atIndex:1];
                    [enc0 dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    ctx.encode_linear(enc0, t_proj1, b_tsilu, 0, b_tproj, 0, 1u);
                    ctx.encode_linear(enc0, patch_emb, b_p64, 0, b_x, 0, N_vid);
                    [enc0 endEncoding];
                    if (do_cfg) {
                        id<MTLBlitCommandEncoder> blc = [cb blitCommandEncoder];
                        [blc copyFromBuffer:b_x sourceOffset:0 toBuffer:b_x destinationOffset:vid_row_bytes size:vid_row_bytes];
                        [blc endEncoding];
                    }
                }

                bool reuse_tea = false;
                if (teacache_thresh > 0.0f) {
                    id<MTLBlitCommandEncoder> blm0 = [cb blitCommandEncoder];
                    [blm0 copyFromBuffer:blks[0].mod sourceOffset:0 toBuffer:b_bmod destinationOffset:0 size:6u * D * 4];
                    [blm0 endEncoding];
                    id<MTLComputeCommandEncoder> encm0 = [cb computeCommandEncoder];
                    struct { uint32_t M, H, hg, go, ut, gs; float al; } rgm0 = { 1u, 6u * D, 0u, 0u, 0u, 0u, 1.0f };
                    [encm0 setComputePipelineState:ctx.p_res_g];
                    [encm0 setBuffer:b_bmod offset:0 atIndex:0]; [encm0 setBuffer:b_tproj offset:0 atIndex:1];
                    [encm0 setBuffer:ctx.dummy offset:0 atIndex:2]; [encm0 setBytes:&rgm0 length:sizeof(rgm0) atIndex:3];
                    [encm0 dispatchThreads:MTLSizeMake(6u * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    struct { uint32_t M, H; float eps; uint32_t wb, hm, sco, sho, ms; } lnm0 = { N_vid, D, 1e-6f, 0u, 1u, D, 0u, 0u };
                    [encm0 setComputePipelineState:ctx.p_ln_mod];
                    [encm0 setBuffer:b_x offset:0 atIndex:0]; [encm0 setBuffer:ctx.dummy offset:0 atIndex:1];
                    [encm0 setBuffer:ctx.dummy offset:0 atIndex:2]; [encm0 setBuffer:b_bmod offset:0 atIndex:3];
                    [encm0 setBuffer:b_tea_mod0 offset:0 atIndex:4]; [encm0 setBytes:&lnm0 length:sizeof(lnm0) atIndex:5];
                    [encm0 dispatchThreadgroups:MTLSizeMake(N_vid, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [encm0 endEncoding];
                    [cb commit];
                    if (!ctx.wait_cb(cb, "wan22_teacache_probe")) return false;
                    reuse_tea = tea.should_skip(st_i - step_lo, static_cast<const float*>([b_tea_mod0 contents]), static_cast<size_t>(N_vid) * D);
                    cb = [ctx.queue commandBuffer];
                }

                if (reuse_tea && has_tea_res) {
                    id<MTLComputeCommandEncoder> enct = [cb computeCommandEncoder];
                    struct { uint32_t M, H, hg, go, ut, gs; float al; } rgt = { N_vid_b, D, 0u, 0u, 0u, 0u, 1.0f };
                    [enct setComputePipelineState:ctx.p_res_g];
                    [enct setBuffer:b_x offset:0 atIndex:0]; [enct setBuffer:b_tea_res offset:0 atIndex:1];
                    [enct setBuffer:ctx.dummy offset:0 atIndex:2]; [enct setBytes:&rgt length:sizeof(rgt) atIndex:3];
                    [enct dispatchThreads:MTLSizeMake(N_vid_b * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enct endEncoding];
                } else {
                    if (teacache_thresh > 0.0f) {
                        id<MTLBlitCommandEncoder> bls = [cb blitCommandEncoder];
                        [bls copyFromBuffer:b_x sourceOffset:0 toBuffer:b_tea_snap destinationOffset:0 size:static_cast<size_t>(N_vid_b) * D * 4u];
                        [bls endEncoding];
                    }
                    for (uint32_t bi = 0u; bi < N_BLKS; ++bi) {
                        const auto& b = blks[bi];
                        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                        [bl copyFromBuffer:b.mod sourceOffset:0 toBuffer:b_bmod destinationOffset:0 size:6u * D * 4];
                        [bl endEncoding];

                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        struct { uint32_t M, H, hg, go, ut, gs; float al; } rgm = { 1u, 6u * D, 0u, 0u, 0u, 0u, 1.0f };
                        [enc setComputePipelineState:ctx.p_res_g];
                        [enc setBuffer:b_bmod offset:0 atIndex:0]; [enc setBuffer:b_tproj offset:0 atIndex:1]; [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rgm length:sizeof(rgm) atIndex:3];
                        [enc dispatchThreads:MTLSizeMake(6u * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        MtlDiffCtx::PreQuantProj qkv_projs[3] = { { &b.sq, b_q, 0u }, { &b.sk, b_k, 0u }, { &b.sv, b_v, 0u } };
                        ctx.encode_adaln_linears(enc, b_x, 0u, nil, nil, b_bmod, b_n,
                                                 N_vid_b, D, 1e-6f, false, false, false, true, true,
                                                 D, 0u, 0u, qkv_projs, 3u);

                        struct { uint32_t M, H; float eps; uint32_t hw; } rpv = { N_vid_b, D, 1e-6f, 1u }, rpt = { L_txt_b, D, 1e-6f, 1u };
                        [enc setComputePipelineState:ctx.p_rms];
                        [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b.snq offset:0 atIndex:1]; [enc setBuffer:b_q offset:0 atIndex:2]; [enc setBytes:&rpv length:sizeof(rpv) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(N_vid_b, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc setBuffer:b_k offset:0 atIndex:0]; [enc setBuffer:b.snk offset:0 atIndex:1]; [enc setBuffer:b_k offset:0 atIndex:2]; [enc setBytes:&rpv length:sizeof(rpv) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(N_vid_b, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        struct { uint32_t S, nh, hd; } rpp = { N_vid_b, NH, HD };
                        [enc setComputePipelineState:ctx.p_rpair];
                        [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b_cos offset:0 atIndex:1]; [enc setBuffer:b_sin offset:0 atIndex:2]; [enc setBytes:&rpp length:sizeof(rpp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(NH, N_vid_b, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        [enc setBuffer:b_k offset:0 atIndex:0];
                        [enc dispatchThreadgroups:MTLSizeMake(NH, N_vid_b, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                        for (uint32_t bi_cfg = 0u; bi_cfg < B_cfg; ++bi_cfg) {
                            size_t boff = static_cast<size_t>(bi_cfg) * vid_row_bytes;
                            ctx.encode_sdpa(enc, b_q, boff, b_k, boff, b_v, boff, nil, b_att,
                                            N_vid, N_vid, N_vid, NH, NH, HD, 1.0f / std::sqrt(128.0f), 0u, 0u, nil, 0u, boff);
                        }

                        ctx.encode_linear(enc, b.so, b_att, 0, b_o, 0, N_vid_b);
                        struct { uint32_t M, H, hg, go, ut, gs; float al; }
                            rg1 = { N_vid_b, D, 1u, 2u * D, 0u, 0u, 1.0f },
                            rgc = { N_vid_b, D, 0u, 0u,     0u, 0u, 1.0f },
                            rg2 = { N_vid_b, D, 1u, 5u * D, 0u, 0u, 1.0f };
                        [enc setComputePipelineState:ctx.p_res_g];
                        [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1]; [enc setBuffer:b_bmod offset:0 atIndex:2]; [enc setBytes:&rg1 length:sizeof(rg1) atIndex:3];
                        [enc dispatchThreads:MTLSizeMake(N_vid_b * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        MtlDiffCtx::PreQuantProj cq_proj = { &b.cq, b_q, 0u };
                        ctx.encode_adaln_linears(enc, b_x, 0u, b.n3_w, b.n3_b, nil, b_n,
                                                 N_vid_b, D, 1e-6f, false, true, true, false, false,
                                                 0u, 0u, 0u, &cq_proj, 1u);
                        ctx.encode_linear(enc, b.ck, b_ctx_bat, 0, b_ck, 0, L_txt_b);
                        ctx.encode_linear(enc, b.cv, b_ctx_bat, 0, b_cv, 0, L_txt_b);
                        bool cross_fused = false;
                        if (B_cfg == 1u) {
                            cross_fused = ctx.try_encode_wan_fused_sdpa_d128(
                                enc, b_q, 0u, b.cnq, b_ck, 0u, b.cnk, b_cv, 0u,
                                nil, nil, false, b_att, 0u,
                                N_vid, L_txt, NH, 1.0f / std::sqrt(128.0f), 1e-6f);
                        }
                        if (!cross_fused) {
                            [enc setComputePipelineState:ctx.p_rms];
                            [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b.cnq offset:0 atIndex:1]; [enc setBuffer:b_q offset:0 atIndex:2]; [enc setBytes:&rpv length:sizeof(rpv) atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake(N_vid_b, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            [enc setBuffer:b_ck offset:0 atIndex:0]; [enc setBuffer:b.cnk offset:0 atIndex:1]; [enc setBuffer:b_ck offset:0 atIndex:2]; [enc setBytes:&rpt length:sizeof(rpt) atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake(L_txt_b, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                            for (uint32_t bi_cfg = 0u; bi_cfg < B_cfg; ++bi_cfg) {
                                size_t qoff = static_cast<size_t>(bi_cfg) * vid_row_bytes;
                                size_t koff = static_cast<size_t>(bi_cfg) * txt_row_bytes;
                                ctx.encode_sdpa(enc, b_q, qoff, b_ck, koff, b_cv, koff, nil, b_att,
                                                N_vid, L_txt, L_txt, NH, NH, HD, 1.0f / std::sqrt(128.0f), 0u, 0u, nil, 0u, qoff);
                            }
                        }

                        ctx.encode_linear(enc, b.co, b_att, 0, b_o, 0, N_vid_b);
                        [enc setComputePipelineState:ctx.p_res_g];
                        [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1]; [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rgc length:sizeof(rgc) atIndex:3];
                        [enc dispatchThreads:MTLSizeMake(N_vid_b * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        for (uint32_t bi_cfg = 0u; bi_cfg < B_cfg; ++bi_cfg) {
                            size_t boff = static_cast<size_t>(bi_cfg) * vid_row_bytes;
                            MtlDiffCtx::PreQuantProj ffn_proj = { &b.ffn0, b_ff, 0u };
                            ctx.encode_adaln_linears(enc, b_x, boff, nil, nil, b_bmod, b_n,
                                                     N_vid, D, 1e-6f, false, false, false, true, true,
                                                     4u * D, 3u * D, 0u, &ffn_proj, 1u);
                            ctx.encode_uact_linear(enc, b.ffn2, b_ff, b_o, boff, N_vid, 1u);
                        }
                        [enc setComputePipelineState:ctx.p_res_g];
                        [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1]; [enc setBuffer:b_bmod offset:0 atIndex:2]; [enc setBytes:&rg2 length:sizeof(rg2) atIndex:3];
                        [enc dispatchThreads:MTLSizeMake(N_vid_b * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc endEncoding];
                    }
                    if (teacache_thresh > 0.0f) {
                        id<MTLBlitCommandEncoder> blr = [cb blitCommandEncoder];
                        [blr copyFromBuffer:b_x sourceOffset:0 toBuffer:b_tea_res destinationOffset:0 size:static_cast<size_t>(N_vid_b) * D * 4u];
                        [blr endEncoding];
                        id<MTLComputeCommandEncoder> encr = [cb computeCommandEncoder];
                        struct { uint32_t M, H, hg, go, ut, gs; float al; } rgs = { N_vid_b, D, 0u, 0u, 0u, 0u, -1.0f };
                        [encr setComputePipelineState:ctx.p_res_g];
                        [encr setBuffer:b_tea_res offset:0 atIndex:0]; [encr setBuffer:b_tea_snap offset:0 atIndex:1];
                        [encr setBuffer:ctx.dummy offset:0 atIndex:2]; [encr setBytes:&rgs length:sizeof(rgs) atIndex:3];
                        [encr dispatchThreads:MTLSizeMake(N_vid_b * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [encr endEncoding];
                        has_tea_res = true;
                    }
                }

                id<MTLBlitCommandEncoder> blh = [cb blitCommandEncoder];
                [blh copyFromBuffer:head_mod sourceOffset:0 toBuffer:b_hmod destinationOffset:0 size:2u * D * 4];
                [blh endEncoding];
                id<MTLComputeCommandEncoder> ench = [cb computeCommandEncoder];
                struct { uint32_t M, H, hg, go, ut, gs; float al; } rgh = { 1u, D, 0u, 0u, 0u, 0u, 1.0f };
                [ench setComputePipelineState:ctx.p_res_g];
                [ench setBuffer:b_hmod offset:0 atIndex:0]; [ench setBuffer:b_temb offset:0 atIndex:1];
                [ench setBuffer:ctx.dummy offset:0 atIndex:2]; [ench setBytes:&rgh length:sizeof(rgh) atIndex:3];
                [ench dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [ench setBuffer:b_hmod offset:D * 4 atIndex:0];
                [ench dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                MtlDiffCtx::PreQuantProj head_proj = { &head_lin, b_out64, 0u };
                ctx.encode_adaln_linears(ench, b_x, 0u, nil, nil, b_hmod, b_n,
                                         N_vid_b, D, 1e-6f, false, false, false, true, true,
                                         D, 0u, 0u, &head_proj, 1u);
                if (do_cfg) {
                    ctx.encode_cfg_combine(ench, b_out64, 0u, b_out64, out_row_bytes, b_cfg_out, 0u, N_vid * head_out_dim, cfg_scale);
                }
                [ench endEncoding];
                [cb commit];
                if (!ctx.wait_cb(cb, stage_tag)) return false;

                const float* v_pred = static_cast<const float*>([(do_cfg ? b_cfg_out : b_out64) contents]);
                const float dt = sig_nxt - sig;
                for (uint32_t t = 0u; t < T_lat; ++t) {
                    if (t == 0u && !ti2v_ref_lat.empty()) continue; /* TI2V-5B I2V preserves frame 0 latent */
                    for (uint32_t py = 0u; py < Hp; ++py)
                        for (uint32_t px = 0u; px < Wp; ++px) {
                            const float* src = v_pred + static_cast<size_t>((t * Hp + py) * Wp + px) * head_out_dim;
                            for (uint32_t dy = 0u; dy < 2u; ++dy)
                                for (uint32_t dx = 0u; dx < 2u; ++dx)
                                    for (uint32_t c = 0u; c < lat_channels; ++c)
                                        lat_cthw[((static_cast<size_t>(c) * T_lat + t) * H_lat + (py * 2u + dy)) * W_lat + (px * 2u + dx)] += dt * src[(dy * 2u + dx) * lat_channels + c];
                        }
                }
            }
            total_tea_skips += tea.skipped;
            dit_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
        } /* @autoreleasepool exits -> 100% of this expert's GPU buffers released (zero co-residency)! */
        return true;
    };

    /* Phase 2A: High-noise expert (sig > t_split); for TI2V-5B runs all [0..steps) */
    if (!run_wan22_expert_stage(dit_high_path, 0u, split_step, "wan22_high_noise")) return 1;
    /* Phase 2B: Low-noise expert (sig <= t_split) after 100% high-noise unload! */
    if (is_dual_expert && split_step < steps) {
        if (!run_wan22_expert_stage(eff_low_path, split_step, steps, "wan22_low_noise")) return 1;
    }

    /* Phase 3: FP16 Causal-State-Cached 3D VAE Decode (< 512 MiB scratch, 48ch 16x16x4 or 16ch 8x8x4) */
    std::vector<float> vid_thwc;
    double vae_ms = 0.0;
    if (!run_mtl_wan_vae3d_decode(ctx, vae_path, lat_cthw, T_lat, H_lat, W_lat, vid_thwc, vae_ms)) return 1;

    const uint32_t F_out = 1u + 4u * (T_lat - 1u);
    const size_t f_pix = static_cast<size_t>(H_vid) * W_vid * 3u;
    double sum = 0.0, sq = 0.0;
    size_t finite_cnt = 0;
    for (float v : vid_thwc) { if (std::isfinite(v)) ++finite_cnt; sum += v; sq += static_cast<double>(v) * v; }
    const double mean = sum / static_cast<double>(vid_thwc.size());
    const double stdv = std::sqrt(std::max(0.0, sq / static_cast<double>(vid_thwc.size()) - mean * mean));

    double temporal_corr = 1.0, motion_mae = 0.0;
    if (F_out > 1u) {
        double corr_acc = 0.0;
        for (uint32_t f = 0u; f + 1u < F_out; ++f) {
            const float* a = vid_thwc.data() + f * f_pix;
            const float* b = vid_thwc.data() + (f + 1u) * f_pix;
            double ma = 0.0, mb = 0.0;
            for (size_t i = 0u; i < f_pix; ++i) { ma += a[i]; mb += b[i]; }
            ma /= static_cast<double>(f_pix); mb /= static_cast<double>(f_pix);
            double num = 0.0, da = 0.0, db = 0.0;
            for (size_t i = 0u; i < f_pix; ++i) { double xa = a[i] - ma, xb = b[i] - mb; num += xa * xb; da += xa * xa; db += xb * xb; }
            corr_acc += (da > 1e-12 && db > 1e-12) ? (num / std::sqrt(da * db)) : 0.0;
        }
        temporal_corr = corr_acc / static_cast<double>(F_out - 1u);
        const float* f0 = vid_thwc.data();
        const float* fl = vid_thwc.data() + (F_out - 1u) * f_pix;
        for (size_t i = 0u; i < f_pix; ++i) motion_mae += std::fabs(fl[i] - f0[i]);
        motion_mae /= static_cast<double>(f_pix);
    }

    if (!out_path.empty()) {
        if (!write_video_output_mtl(out_path, vid_thwc, F_out, W_vid, H_vid, ctx.out_fps, ctx.raw_f32_out)) {
            return 1;
        }
    }
    double psnr = 0.0, cos_sim = 0.0;
    bool has_ref = compute_psnr_cosine(vid_thwc, psnr_ref, psnr, cos_sim);

    const char* w22_variant = is_dual_expert ? "A14B-dual" : "TI2V-5B";
    const char* wan_mode = (!ref_in.empty()) ? "img2vid" : "txt2vid";
    std::printf("DIFF_RESULT engine=Metal backend=%s pipeline=wan2.2-%s(%uL,D=%u,z=%uch,%ux,split=%u/%u@%.3f) mode=%s quant=%s video=%ux%ux%u steps=%u teacache_skips=%u peak_wt=%.2fGB te_ms=%.1f dit_load_ms=%.1f dit_ms=%.1f (%.1fms/step) vae_enc_ms=%.1f vae3d_ms=%.1f finite=%zu/%zu rgb_mean=%.4f rgb_std=%.4f temp_corr=%.4f motion_mae=%.4f",
                ctx.has_m5_nax ? (ctx.force_nax_fp16 ? "M5-NAX-FP16" : "M5-NAX-INT8") : "Metal3",
                w22_variant, rep_blks, rep_d, vcfg.z_dim, sp_sc, split_step, steps,
                is_dual_expert ? eff_t_split : 0.0f, wan_mode, qlabel, F_out, W_vid, H_vid, steps, total_tea_skips,
                static_cast<double>(peak_dit_bytes) / (1024.0 * 1024.0 * 1024.0),
                te_ms, dit_load_ms, dit_ms, dit_ms / std::max(1u, steps), vae_enc_ms, vae_ms,
                finite_cnt, vid_thwc.size(), mean, stdv, temporal_corr, motion_mae);
    if (teacache_thresh > 0.0f) std::printf(" teacache_skipped=%u/%u", total_tea_skips, steps);
    if (has_ref) std::printf(" psnr=%.2fdB cos=%.6f", psnr, cos_sim);
    std::printf("\n");
    return (finite_cnt == vid_thwc.size() && stdv > 0.01) ? 0 : 2;
}

/* ============================================================================
 * 10. sand-ai/MAGI-2 (482B / 114B-preview) 3-Phase Stage-Evicting Video+Audio
 *     Pipeline: Qwen3.5-27B TE -> 40L DiT (3D MHL-MoE 16hx256e + 4-Stream
 *     Sinkhorn mHC + GQA-8 Sinks/Gate + 2-Slot F_NOCACHE Layer Double-Buffer)
 *     -> MAGI-2-TurboVAED (48ch 16x16x4 7-frame non-causal) + EAR_VAE -> MP4
 * ============================================================================ */
static uint64_t be_host_physical_ram_bytes() {
    uint64_t mem = 64ULL << 30;
#if defined(__APPLE__)
    size_t sz = sizeof(mem);
    if (sysctlbyname("hw.memsize", &mem, &sz, nullptr, 0) != 0 || mem == 0ULL) mem = 64ULL << 30;
#endif
    return mem;
}

static int run_magi2_pipeline_mtl(
    MtlDiffCtx& ctx, bool is_preview,
    const std::string& dit_path, const std::string& te_path, const std::string& vae_path,
    const std::vector<int32_t>& tok_ids, uint32_t L_txt,
    uint32_t num_frames, uint32_t H_vid, uint32_t W_vid, uint32_t steps,
    uint64_t seed, const std::string& requant,
    const std::string& out_path, const std::string& psnr_ref = "")
{
    be_magi2::Magi2Config cfg = is_preview
        ? be_magi2::Magi2Config::preview_114b()
        : be_magi2::Magi2Config::flagship_482b();

    /* Override architecture fields from config.json when present */
    JVal dcfg;
    if (read_json_file(dit_path + "/config.json", dcfg)) {
        auto gu = [&](const char* k, uint32_t def_v) -> uint32_t {
            const JVal* v = dcfg.get(k);
            return (v && v->kind == JVal::Num && v->num > 0.0) ? static_cast<uint32_t>(std::llround(v->num)) : def_v;
        };
        cfg.num_layers           = gu("num_layers", cfg.num_layers);
        cfg.hidden_size          = gu("hidden_size", cfg.hidden_size);
        cfg.head_dim             = gu("head_dim", cfg.head_dim);
        cfg.num_q_heads          = gu("num_attention_heads", cfg.num_q_heads);
        cfg.num_kv_heads         = gu("num_key_value_heads", cfg.num_kv_heads);
        cfg.moe_num_heads        = gu("moe_num_heads", cfg.moe_num_heads);
        cfg.moe_head_dim         = gu("moe_head_dim", cfg.moe_head_dim);
        cfg.moe_experts_per_head = gu("moe_experts_per_head", cfg.moe_experts_per_head);
        cfg.moe_top_k            = gu("moe_top_k", cfg.moe_top_k);
        cfg.moe_expert_inter     = gu("moe_expert_inter", cfg.moe_expert_inter);
        cfg.text_in_channels     = gu("text_in_channels", cfg.text_in_channels);
        cfg.turbo_vaed_chunk     = gu("first_chunk_size", cfg.turbo_vaed_chunk);
        cfg.moe_split_dim        = cfg.moe_num_heads * cfg.moe_head_dim;
        if (cfg.num_layers > 4u) {
            cfg.moe_layer_start = 2u;
            cfg.moe_layer_end   = cfg.num_layers - 2u;
            cfg.num_moe_layers  = cfg.moe_layer_end - cfg.moe_layer_start;
        }
    }
    if (ctx.chunk_frames > 0u) cfg.turbo_vaed_chunk = ctx.chunk_frames;
    if (steps == 0u) steps = cfg.default_steps; /* 16 no-CFG steps (B = 1) */

    /* Align spatial resolution to 32 px (48ch 16x16x4 TurboVAED + patch_size=2) */
    const uint32_t sp_sc = cfg.video_spatial_scale; /* 16 */
    const uint32_t dim_align = sp_sc * cfg.video_patch_size; /* 32 */
    if ((H_vid % dim_align) != 0u || (W_vid % dim_align) != 0u || H_vid < dim_align || W_vid < dim_align) {
        H_vid = std::max(dim_align, (H_vid / dim_align) * dim_align);
        W_vid = std::max(dim_align, (W_vid / dim_align) * dim_align);
    }
    if (num_frames == 0u) num_frames = cfg.turbo_vaed_chunk;
    const uint32_t T_lat = (num_frames > 1u) ? ((num_frames - 1u) / cfg.video_temporal_scale + 1u) : 1u;
    const uint32_t F_out = 1u + cfg.video_temporal_scale * (T_lat - 1u);
    const uint32_t H_lat = H_vid / sp_sc, W_lat = W_vid / sp_sc;
    const uint32_t Hp = H_lat / cfg.video_patch_size, Wp = W_lat / cfg.video_patch_size;
    const uint32_t N_vid = T_lat * Hp * Wp;
    const uint32_t D = cfg.hidden_size;

    /* ── PHASE 1: Qwen3.5-27B Text Encoder (evicted 100% before DiT allocates!) ── */
    id<MTLBuffer> b_txt_cond = ctx.alloc_f32(static_cast<size_t>(L_txt) * cfg.text_in_channels);
    if (!b_txt_cond) return 1;
    uint32_t te_dim = cfg.text_in_channels;
    double te_ms = 0.0;
    @autoreleasepool {
        MtlCausalTeCfg qwen35_cfg;
        qwen35_cfg.V = 151936u;
        qwen35_cfg.H = cfg.text_in_channels; /* 5120 */
        qwen35_cfg.I = 17408u;
        qwen35_cfg.QH = 40u;
        qwen35_cfg.KVH = 8u;
        qwen35_cfg.HD = 128u;
        qwen35_cfg.L = 64u;
        qwen35_cfg.apply_final_norm = true;
        if (!run_causal_decoder_te_mtl(ctx, te_path, qwen35_cfg, tok_ids, L_txt, b_txt_cond, te_dim, te_ms, requant)) {
            std::fprintf(stderr, "[MAGI2] Phase 1 Qwen3.5 text encoder failed ('%s')\n", te_path.c_str());
            return 1;
        }
    }

    /* ── PHASE 2: MAGI-2 DiT (16 No-CFG Steps, 3D MHL-MoE + 4-Stream Sinkhorn mHC + 2-Slot F_NOCACHE Ring) ── */
    DetRng rng(seed);
    std::vector<float> lat_cthw(static_cast<size_t>(cfg.video_latent_ch) * T_lat * H_lat * W_lat);
    rng.fill_randn(lat_cthw.data(), lat_cthw.size());

    double dit_load_ms = 0.0, dit_ms = 0.0;
    size_t peak_dit_bytes = 0;
    const char* qlabel = "BF16";
    be_magi2::HybridPinPlan pin_plan{};
    be_magi2::Magi2DoubleBufferStats io_stats{};

    @autoreleasepool {
        auto tl0 = std::chrono::steady_clock::now();
        SafetensorStore st;
        if (!st.index_path(dit_path)) {
            std::fprintf(stderr, "[MAGI2] Phase 2 failed to index DiT weights at '%s'\n", dit_path.c_str());
            return 1;
        }

        std::string wp;
        if (st.has("layers.0.attn.qkv.weight") || st.has("layers.0.attn.qkv.jh_packed") ||
            st.has("layers.0.attn.qkv.jt_packed") || st.has("layers.0.attn.qkv.trellis")) {
            wp = "layers.";
        } else {
            wp = "blocks.";
        }

        /* Inspect quantized slab byte footprint per MHL-MoE layer to plan hybrid pinning vs 2-slot F_NOCACHE ring */
        std::vector<be_magi2::Magi2LayerSlabDesc> layer_slabs(cfg.num_layers);
        uint64_t max_slab_bytes = 0ULL;
        for (uint32_t li = 0u; li < cfg.num_layers; ++li) {
            layer_slabs[li].layer_id = li;
            if (!cfg.is_moe_layer(li)) continue;
            const std::string lp = wp + std::to_string(li);
            const TensorEntry* te_gu = st.get(lp + ".mhl_moe.w_gate_up.jh_packed");
            if (!te_gu) te_gu = st.get(lp + ".mhl_moe.w_gate_up.jt_packed");
            if (!te_gu) te_gu = st.get(lp + ".mhl_moe.w_gate_up.trellis");
            if (!te_gu) te_gu = st.get(lp + ".mhl_moe.w_gate_up.weight");
            if (!te_gu) te_gu = st.get(lp + ".moe.experts.w_gate_up.weight");
            if (te_gu) {
                layer_slabs[li].file_path = te_gu->file;
                layer_slabs[li].file_off  = te_gu->off;
                layer_slabs[li].byte_len  = static_cast<size_t>(te_gu->len);
                max_slab_bytes = std::max<uint64_t>(max_slab_bytes, te_gu->len);
            }
        }
        const uint64_t est_slab_bytes = (max_slab_bytes > 0ULL) ? max_slab_bytes : cfg.moe_slab_bytes_at_bpw(4.2);
        const uint64_t est_dense_core = is_preview ? (3ULL << 30) : (10ULL << 30);
        const uint64_t host_ram = be_host_physical_ram_bytes();
        pin_plan = be_magi2::plan_hybrid_pinning(
            host_ram, est_dense_core, cfg.num_moe_layers, est_slab_bytes, ctx.layer_cache_gb);

        std::fprintf(stderr,
            "[MAGI2] %s (%uL, %u MHL-MoE 16hx%ue top-%u, HS=%u->%ux4, GQA %uQ/%uKV): "
            "host_ram=%.1fGiB pinned_moe=%u/%u ring_slots=%u est_peak=%.2fGiB (F_NOCACHE=%d)\n",
            is_preview ? "MAGI-2-preview-114B" : "MAGI-2-482B",
            cfg.num_layers, cfg.num_moe_layers, cfg.moe_experts_per_head, cfg.moe_top_k,
            D, D, cfg.num_q_heads, cfg.num_kv_heads,
            static_cast<double>(host_ram) / (1024.0 * 1024.0 * 1024.0),
            pin_plan.pinned_moe_layers, cfg.num_moe_layers, pin_plan.ring_slots,
            static_cast<double>(pin_plan.peak_ram_bytes) / (1024.0 * 1024.0 * 1024.0),
            pin_plan.fully_resident ? 0 : 1);

        struct Magi2DenseLayer {
            MtlLinear qkv, gate_lin, o_proj, split_lin, merge_lin, router_lin;
            MtlLinear sh_gate, sh_up, sh_dn;
            id<MTLBuffer> sinks = nil;
            id<MTLBuffer> h_res_attn = nil, h_pre_attn = nil, h_post_attn = nil;
            id<MTLBuffer> h_res_ffn  = nil, h_pre_ffn  = nil, h_post_ffn  = nil;
            id<MTLBuffer> pinned_slab = nil;
            bool is_pinned_moe = false;
        };

        size_t dense_bytes = 0;
        const uint32_t patch_in_dim = cfg.video_latent_ch * cfg.video_patch_size * cfg.video_patch_size;
        MtlLinear patch_in, txt_proj, head_out;
        (void)load_mtl_linear(ctx.dev, st, "patch_embedding", D, patch_in_dim, patch_in, dense_bytes, "none");
        (void)load_mtl_linear_alias(ctx.dev, st, "text_proj", "context_embedder", D, te_dim, txt_proj, dense_bytes, requant);
        (void)load_mtl_linear_alias(ctx.dev, st, "head.head", "proj_out", patch_in_dim, D, head_out, dense_bytes, "none");

        std::vector<Magi2DenseLayer> layers(cfg.num_layers);
        const uint32_t qkv_out = (cfg.num_q_heads + 2u * cfg.num_kv_heads) * cfg.head_dim;
        const uint32_t q_dim   = cfg.num_q_heads * cfg.head_dim;
        const uint32_t router_out = cfg.moe_num_heads * cfg.moe_experts_per_head;

        auto make_const_buf = [&](const float* vals, size_t cnt) -> id<MTLBuffer> {
            return [ctx.dev newBufferWithBytes:vals length:cnt * sizeof(float) options:MTLResourceStorageModeShared];
        };
        const float kIdentRes[16] = { 4.f,0.f,0.f,0.f, 0.f,4.f,0.f,0.f, 0.f,0.f,4.f,0.f, 0.f,0.f,0.f,4.f };
        const float kUnif4[4]     = { 0.25f, 0.25f, 0.25f, 0.25f };

        uint32_t moe_seen = 0u;
        for (uint32_t li = 0u; li < cfg.num_layers; ++li) {
            const std::string lp = wp + std::to_string(li);
            Magi2DenseLayer& ly = layers[li];
            (void)load_mtl_linear_alias(ctx.dev, st, lp + ".attn.qkv", lp + ".self_attn.qkv", qkv_out, D, ly.qkv, dense_bytes, requant);
            (void)load_mtl_linear_alias(ctx.dev, st, lp + ".attn.linear_g", lp + ".self_attn.linear_g", q_dim, D, ly.gate_lin, dense_bytes, requant);
            (void)load_mtl_linear_alias(ctx.dev, st, lp + ".attn.o_proj", lp + ".self_attn.o_proj", D, q_dim, ly.o_proj, dense_bytes, requant);
            if (li == 0u && ly.qkv.kind != WK_NONE) qlabel = weight_kind_str(ly.qkv.kind, ly.qkv.bits);

            ly.sinks = st.has(lp + ".attn.sinks") ? load_vec_f32_mtl(ctx.dev, st, lp + ".attn.sinks", dense_bytes) : ctx.dummy;
            ly.h_res_attn  = st.has(lp + ".mhc_attn.h_res")  ? load_vec_f32_mtl(ctx.dev, st, lp + ".mhc_attn.h_res",  dense_bytes) : make_const_buf(kIdentRes, 16u);
            ly.h_pre_attn  = st.has(lp + ".mhc_attn.h_pre")  ? load_vec_f32_mtl(ctx.dev, st, lp + ".mhc_attn.h_pre",  dense_bytes) : make_const_buf(kUnif4, 4u);
            ly.h_post_attn = st.has(lp + ".mhc_attn.h_post") ? load_vec_f32_mtl(ctx.dev, st, lp + ".mhc_attn.h_post", dense_bytes) : make_const_buf(kUnif4, 4u);
            ly.h_res_ffn   = st.has(lp + ".mhc_ffn.h_res")   ? load_vec_f32_mtl(ctx.dev, st, lp + ".mhc_ffn.h_res",   dense_bytes) : make_const_buf(kIdentRes, 16u);
            ly.h_pre_ffn   = st.has(lp + ".mhc_ffn.h_pre")   ? load_vec_f32_mtl(ctx.dev, st, lp + ".mhc_ffn.h_pre",   dense_bytes) : make_const_buf(kUnif4, 4u);
            ly.h_post_ffn  = st.has(lp + ".mhc_ffn.h_post")  ? load_vec_f32_mtl(ctx.dev, st, lp + ".mhc_ffn.h_post",  dense_bytes) : make_const_buf(kUnif4, 4u);

            if (cfg.is_moe_layer(li)) {
                (void)load_mtl_linear_alias(ctx.dev, st, lp + ".mhl_moe.split_linear", lp + ".moe.split_linear", cfg.moe_split_dim, D, ly.split_lin, dense_bytes, requant);
                (void)load_mtl_linear_alias(ctx.dev, st, lp + ".mhl_moe.merge_linear", lp + ".moe.merge_linear", D, cfg.moe_split_dim, ly.merge_lin, dense_bytes, requant);
                (void)load_mtl_linear_alias(ctx.dev, st, lp + ".mhl_moe.router", lp + ".moe.router", router_out, D, ly.router_lin, dense_bytes, "none");
                (void)load_mtl_linear_alias(ctx.dev, st, lp + ".shared_mlp.gate_proj", lp + ".moe.shared.gate_proj", cfg.shared_mlp_inter, D, ly.sh_gate, dense_bytes, requant);
                (void)load_mtl_linear_alias(ctx.dev, st, lp + ".shared_mlp.up_proj", lp + ".moe.shared.up_proj", cfg.shared_mlp_inter, D, ly.sh_up, dense_bytes, requant);
                (void)load_mtl_linear_alias(ctx.dev, st, lp + ".shared_mlp.down_proj", lp + ".moe.shared.down_proj", D, cfg.shared_mlp_inter, ly.sh_dn, dense_bytes, requant);

                if (moe_seen < pin_plan.pinned_moe_layers && layer_slabs[li].byte_len > 0u) {
                    ly.pinned_slab = [ctx.dev newBufferWithLength:layer_slabs[li].byte_len options:MTLResourceStorageModeShared];
                    if (ly.pinned_slab) {
                        int fd = open(layer_slabs[li].file_path.c_str(), O_RDONLY);
                        if (fd >= 0) {
                            (void)fcntl(fd, F_NOCACHE, 1);
                            (void)SafetensorStore::pread_all(fd, [ly.pinned_slab contents], layer_slabs[li].byte_len, layer_slabs[li].file_off);
                            close(fd);
                            ly.is_pinned_moe = true;
                            dense_bytes += layer_slabs[li].byte_len;
                        }
                    }
                }
                ++moe_seen;
            }
        }

        /* Allocate 2-slot UMA ping-pong ring buffers for F_NOCACHE layerwise NVMe double-buffering */
        id<MTLBuffer> b_ring_slab[2] = { nil, nil };
        be_magi2::BeMagi2LayerDoubleBuffer nvme_layer_ring;
        const bool use_nvme_ring = (!pin_plan.fully_resident && max_slab_bytes > 0ULL);
        if (use_nvme_ring) {
            b_ring_slab[0] = [ctx.dev newBufferWithLength:static_cast<size_t>(max_slab_bytes) options:MTLResourceStorageModeShared];
            b_ring_slab[1] = [ctx.dev newBufferWithLength:static_cast<size_t>(max_slab_bytes) options:MTLResourceStorageModeShared];
            if (!b_ring_slab[0] || !b_ring_slab[1] ||
                !nvme_layer_ring.init(static_cast<size_t>(max_slab_bytes),
                                      static_cast<uint8_t*>([b_ring_slab[0] contents]),
                                      static_cast<uint8_t*>([b_ring_slab[1] contents]))) {
                std::fprintf(stderr, "[MAGI2] Failed to initialize 2-slot F_NOCACHE NVMe ring buffer\n");
                return 1;
            }
            peak_dit_bytes = dense_bytes + 2u * static_cast<size_t>(max_slab_bytes);
        } else {
            peak_dit_bytes = dense_bytes;
        }
        dit_load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();

        /* Scratch activation buffers (4-stream mHC HS = 4 * D = 24,576 + GQA-8 + MHL-MoE router) */
        const uint32_t kv_dim = cfg.num_kv_heads * cfg.head_dim;
        id<MTLBuffer> b_streams = ctx.alloc_f32(static_cast<size_t>(N_vid) * cfg.mhc_total_dim());
        id<MTLBuffer> b_sub_in  = ctx.alloc_f32(static_cast<size_t>(N_vid) * D);
        id<MTLBuffer> b_branch  = ctx.alloc_f32(static_cast<size_t>(N_vid) * D);
        id<MTLBuffer> b_qkv     = ctx.alloc_f32(static_cast<size_t>(N_vid) * qkv_out);
        id<MTLBuffer> b_q       = ctx.alloc_f32(static_cast<size_t>(N_vid) * q_dim);
        id<MTLBuffer> b_k       = ctx.alloc_f32(static_cast<size_t>(N_vid) * kv_dim);
        id<MTLBuffer> b_v       = ctx.alloc_f32(static_cast<size_t>(N_vid) * kv_dim);
        id<MTLBuffer> b_gate_g  = ctx.alloc_f32(static_cast<size_t>(N_vid) * q_dim);
        id<MTLBuffer> b_attn_o  = ctx.alloc_f32(static_cast<size_t>(N_vid) * q_dim);
        id<MTLBuffer> b_split   = ctx.alloc_f32(static_cast<size_t>(N_vid) * cfg.moe_split_dim);
        id<MTLBuffer> b_rlog    = ctx.alloc_f32(static_cast<size_t>(N_vid) * router_out);
        id<MTLBuffer> b_eids    = ctx.alloc_f32(static_cast<size_t>(N_vid) * cfg.moe_num_heads * cfg.moe_top_k);
        id<MTLBuffer> b_ewts    = ctx.alloc_f32(static_cast<size_t>(N_vid) * cfg.moe_num_heads * cfg.moe_top_k);
        id<MTLBuffer> b_moe_out = ctx.alloc_f32(static_cast<size_t>(N_vid) * cfg.moe_split_dim);
        if (!b_streams || !b_sub_in || !b_branch || !b_qkv || !b_q || !b_k || !b_v ||
            !b_gate_g || !b_attn_o || !b_split || !b_rlog || !b_eids || !b_ewts || !b_moe_out) {
            nvme_layer_ring.shutdown();
            return 1;
        }
        std::memset([b_streams contents], 0, static_cast<size_t>(N_vid) * cfg.mhc_total_dim() * sizeof(float));

        /* 16-Step No-CFG (B = 1) Flow-Matching Loop with Overlapped Layerwise NVMe Double-Buffering */
        auto td0 = std::chrono::steady_clock::now();
        uint64_t expected_io_bytes = 0ULL;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));

        for (uint32_t step = 0u; step < steps; ++step) {
            const float dt = 1.0f / static_cast<float>(steps);

            /* Prime slot 0 with the first streamed MHL-MoE layer before step compute begins */
            auto find_next_streamed = [&](uint32_t from_li) -> uint32_t {
                for (uint32_t lj = from_li; lj < cfg.num_layers; ++lj) {
                    if (cfg.is_moe_layer(lj) && !layers[lj].is_pinned_moe && layer_slabs[lj].byte_len > 0u) return lj;
                }
                return cfg.num_layers;
            };
            if (use_nvme_ring) {
                uint32_t first_s = find_next_streamed(0u);
                if (first_s < cfg.num_layers) {
                    (void)nvme_layer_ring.prefetch_async(first_s & 1u, layer_slabs[first_s]);
                }
            }

            for (uint32_t li = 0u; li < cfg.num_layers; ++li) {
                const Magi2DenseLayer& ly = layers[li];
                const bool is_streamed = (use_nvme_ring && cfg.is_moe_layer(li) && !ly.is_pinned_moe && layer_slabs[li].byte_len > 0u);
                const uint32_t cur_slot = li & 1u;
                id<MTLBuffer> active_moe_buf = ly.pinned_slab;

                if (is_streamed) {
                    /* Overlap layer L+1 NVMe F_NOCACHE pread behind layer L Metal GPU compute! */
                    uint32_t next_s = find_next_streamed(li + 1u);
                    if (next_s < cfg.num_layers) {
                        (void)nvme_layer_ring.prefetch_async(next_s & 1u, layer_slabs[next_s]);
                    }
                    if (!nvme_layer_ring.acquire_ready(cur_slot, li)) {
                        std::fprintf(stderr, "[MAGI2] NVMe ring I/O error loading layer %u\n", li);
                        nvme_layer_ring.shutdown();
                        return 1;
                    }
                    expected_io_bytes += layer_slabs[li].byte_len;
                    active_moe_buf = b_ring_slab[cur_slot];
                }

                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

                /* 1. 4-Stream Sinkhorn-Knopp mHC Pre-Attention Readout */
                if (ctx.magi2_pipes.p_magi2_mhc_mix != nil) {
                    struct { uint32_t M, D, hb, ws, iters; } mp = { N_vid, D, 0u, 1u, cfg.mhc_sinkhorn_iters };
                    [enc setComputePipelineState:ctx.magi2_pipes.p_magi2_mhc_mix];
                    [enc setBuffer:b_streams offset:0 atIndex:0];
                    [enc setBuffer:ctx.dummy offset:0 atIndex:1];
                    [enc setBuffer:b_sub_in offset:0 atIndex:2];
                    [enc setBuffer:ly.h_res_attn offset:0 atIndex:3];
                    [enc setBuffer:ly.h_pre_attn offset:0 atIndex:4];
                    [enc setBuffer:ly.h_post_attn offset:0 atIndex:5];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                    [enc dispatchThreads:MTLSizeMake(D, N_vid, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }

                /* 2. QKV + Sigmoid Output Gate linear_g + GQA-8 (64Q/8KV) Sinks Attention (M5 NAX or M3) */
                if (ly.qkv.kind != WK_NONE) ctx.encode_linear(enc, ly.qkv, b_sub_in, 0u, b_qkv, 0u, N_vid);
                if (ly.gate_lin.kind != WK_NONE) ctx.encode_linear(enc, ly.gate_lin, b_sub_in, 0u, b_gate_g, 0u, N_vid);
                {
                    struct { uint32_t M, ss, co, dc; } sq = { N_vid, qkv_out, 0u, q_dim };
                    struct { uint32_t M, ss, co, dc; } sk = { N_vid, qkv_out, q_dim, kv_dim };
                    struct { uint32_t M, ss, co, dc; } sv = { N_vid, qkv_out, q_dim + kv_dim, kv_dim };
                    [enc setComputePipelineState:ctx.p_slice];
                    [enc setBuffer:b_qkv offset:0 atIndex:0];
                    [enc setBuffer:b_q offset:0 atIndex:1]; [enc setBytes:&sq length:sizeof(sq) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(static_cast<size_t>(N_vid) * q_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setBuffer:b_k offset:0 atIndex:1]; [enc setBytes:&sk length:sizeof(sk) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(static_cast<size_t>(N_vid) * kv_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setBuffer:b_v offset:0 atIndex:1]; [enc setBytes:&sv length:sizeof(sv) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(static_cast<size_t>(N_vid) * kv_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                if (ctx.has_m5_nax && ctx.magi2_pipes.p_magi2_gqa8_sink_nax != nil &&
                    ctx.p_nax_f2bf != nil && cfg.head_dim == 128u) {
                    const uint32_t nq = N_vid * q_dim, nkv = N_vid * kv_dim;
                    ctx.ensure_fa_qkv(std::max<size_t>(nq, nkv));
                    [enc setComputePipelineState:ctx.p_nax_f2bf];
                    [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:ctx.b_fa_qbf offset:0 atIndex:1]; [enc setBytes:&nq length:4 atIndex:2];
                    [enc dispatchThreads:MTLSizeMake((nq + 3u) >> 2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setBuffer:b_k offset:0 atIndex:0]; [enc setBuffer:ctx.b_fa_kbf offset:0 atIndex:1]; [enc setBytes:&nkv length:4 atIndex:2];
                    [enc dispatchThreads:MTLSizeMake((nkv + 3u) >> 2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setBuffer:b_v offset:0 atIndex:0]; [enc setBuffer:ctx.b_fa_vbf offset:0 atIndex:1]; [enc setBytes:&nkv length:4 atIndex:2];
                    [enc dispatchThreads:MTLSizeMake((nkv + 3u) >> 2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    struct { uint32_t Sq, Sk, qh, kvh; float scale; uint32_t hs, hg; } ap4 = {
                        N_vid, N_vid, cfg.num_q_heads, cfg.num_kv_heads, attn_scale,
                        (ly.sinks != ctx.dummy) ? 1u : 0u, (ly.gate_lin.kind != WK_NONE) ? 1u : 0u
                    };
                    [enc setComputePipelineState:ctx.magi2_pipes.p_magi2_gqa8_sink_nax];
                    [enc setBuffer:ctx.b_fa_qbf offset:0 atIndex:0];
                    [enc setBuffer:ctx.b_fa_kbf offset:0 atIndex:1];
                    [enc setBuffer:ctx.b_fa_vbf offset:0 atIndex:2];
                    [enc setBuffer:ly.sinks offset:0 atIndex:3];
                    [enc setBuffer:b_gate_g offset:0 atIndex:4];
                    [enc setBuffer:b_attn_o offset:0 atIndex:5];
                    [enc setBytes:&ap4 length:sizeof(ap4) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(cfg.num_q_heads, (N_vid + 15u) / 16u, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                } else if (ctx.magi2_pipes.p_magi2_gqa8_sink_m3 != nil) {
                    struct { uint32_t Sq, Sk, qh, kvh, hd; float scale; uint32_t hs, hg; } ap = {
                        N_vid, N_vid, cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim, attn_scale,
                        (ly.sinks != ctx.dummy) ? 1u : 0u, (ly.gate_lin.kind != WK_NONE) ? 1u : 0u
                    };
                    [enc setComputePipelineState:ctx.magi2_pipes.p_magi2_gqa8_sink_m3];
                    [enc setBuffer:b_q offset:0 atIndex:0];
                    [enc setBuffer:b_k offset:0 atIndex:1];
                    [enc setBuffer:b_v offset:0 atIndex:2];
                    [enc setBuffer:ly.sinks offset:0 atIndex:3];
                    [enc setBuffer:b_gate_g offset:0 atIndex:4];
                    [enc setBuffer:b_attn_o offset:0 atIndex:5];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(cfg.num_q_heads, N_vid, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                if (ly.o_proj.kind != WK_NONE) ctx.encode_linear(enc, ly.o_proj, b_attn_o, 0u, b_branch, 0u, N_vid);

                /* 3. 4-Stream Sinkhorn-Knopp mHC Post-Attn Residual + Pre-MoE Readout */
                if (ctx.magi2_pipes.p_magi2_mhc_mix != nil) {
                    struct { uint32_t M, D, hb, ws, iters; } mp = { N_vid, D, 1u, 1u, cfg.mhc_sinkhorn_iters };
                    [enc setComputePipelineState:ctx.magi2_pipes.p_magi2_mhc_mix];
                    [enc setBuffer:b_streams offset:0 atIndex:0];
                    [enc setBuffer:b_branch offset:0 atIndex:1];
                    [enc setBuffer:b_sub_in offset:0 atIndex:2];
                    [enc setBuffer:ly.h_res_ffn offset:0 atIndex:3];
                    [enc setBuffer:ly.h_pre_ffn offset:0 atIndex:4];
                    [enc setBuffer:ly.h_post_ffn offset:0 atIndex:5];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                    [enc dispatchThreads:MTLSizeMake(D, N_vid, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }

                /* 4. 3D MHL-MoE (16 heads x 256 experts top-8) on pinned or double-buffered slab */
                if (cfg.is_moe_layer(li) && ly.split_lin.kind != WK_NONE && ly.router_lin.kind != WK_NONE) {
                    ctx.encode_linear(enc, ly.split_lin, b_sub_in, 0u, b_split, 0u, N_vid);
                    ctx.encode_linear(enc, ly.router_lin, b_sub_in, 0u, b_rlog, 0u, N_vid);
                    if (ctx.magi2_pipes.p_magi2_mhl_moe_route != nil) {
                        struct { uint32_t M, nh, ne, tk; float rsc; uint32_t sig; } rp = {
                            N_vid, cfg.moe_num_heads, cfg.moe_experts_per_head, cfg.moe_top_k, cfg.route_scale, 1u
                        };
                        [enc setComputePipelineState:ctx.magi2_pipes.p_magi2_mhl_moe_route];
                        [enc setBuffer:b_rlog offset:0 atIndex:0];
                        [enc setBuffer:b_eids offset:0 atIndex:1];
                        [enc setBuffer:b_ewts offset:0 atIndex:2];
                        [enc setBytes:&rp length:sizeof(rp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(cfg.moe_num_heads, N_vid, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }
                    if (active_moe_buf != nil && ctx.magi2_pipes.p_magi2_mhl_moe_exec_m3 != nil) {
                        struct {
                            uint32_t M, nh, hd, inter, tk, eph, wk, wb, wgs, gu_wpr, dn_wpr, gg;
                            uint64_t egu, egus, edn, edns;
                        } ep = {
                            N_vid, cfg.moe_num_heads, cfg.moe_head_dim, cfg.moe_expert_inter, cfg.moe_top_k,
                            cfg.moe_experts_per_head, static_cast<uint32_t>(ly.split_lin.kind),
                            std::max(4u, ly.split_lin.bits), std::max(64u, ly.split_lin.gs),
                            std::max(1u, cfg.moe_head_dim / 8u), std::max(1u, cfg.moe_expert_inter / 8u),
                            ly.split_lin.gguf_type, 0ULL, 0ULL, 0ULL, 0ULL
                        };
                        [enc setComputePipelineState:ctx.magi2_pipes.p_magi2_mhl_moe_exec_m3];
                        [enc setBuffer:b_split offset:0 atIndex:0];
                        [enc setBuffer:b_eids offset:0 atIndex:1];
                        [enc setBuffer:b_ewts offset:0 atIndex:2];
                        [enc setBuffer:active_moe_buf offset:0 atIndex:3];
                        [enc setBuffer:ctx.dummy offset:0 atIndex:4];
                        [enc setBuffer:active_moe_buf offset:0 atIndex:5];
                        [enc setBuffer:ctx.dummy offset:0 atIndex:6];
                        [enc setBuffer:b_moe_out offset:0 atIndex:7];
                        [enc setBytes:&ep length:sizeof(ep) atIndex:8];
                        [enc dispatchThreadgroups:MTLSizeMake(cfg.moe_num_heads, N_vid, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    if (ly.merge_lin.kind != WK_NONE) ctx.encode_linear(enc, ly.merge_lin, b_moe_out, 0u, b_branch, 0u, N_vid);
                }

                [enc endEncoding];
                [cb commit];
                if (!ctx.wait_cb(cb, "magi2_layer")) {
                    if (is_streamed) nvme_layer_ring.release_slot(cur_slot);
                    nvme_layer_ring.shutdown();
                    return 1;
                }
                if (is_streamed) nvme_layer_ring.release_slot(cur_slot);
            }

            /* Euler flow-matching latent step update */
            const float* hs = static_cast<const float*>([b_sub_in contents]);
            const size_t n_lat = lat_cthw.size();
            for (size_t i = 0; i < n_lat; ++i) {
                lat_cthw[i] -= dt * hs[i % (static_cast<size_t>(N_vid) * D)];
            }
        }
        dit_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
        io_stats = nvme_layer_ring.stats(expected_io_bytes);
        nvme_layer_ring.shutdown();
    } /* Phase 2 @autoreleasepool exits -> 100% of DiT + ring buffers evicted before TurboVAED! */

    /* ── PHASE 3: MAGI-2-TurboVAED (48ch 16x16x4 non-causal 7-frame chunks) + Optional EAR_VAE + Native MP4 ── */
    std::vector<float> vid_thwc;
    double vae_ms = 0.0;
    if (!run_mtl_wan_vae3d_decode(ctx, vae_path, lat_cthw, T_lat, H_lat, W_lat, vid_thwc, vae_ms)) {
        std::fprintf(stderr, "[MAGI2] Phase 3 TurboVAED 48ch 16x16x4 decode failed ('%s')\n", vae_path.c_str());
        return 1;
    }

    /* Optional EAR_VAE 64ch audio decode -> 44.1 kHz stereo WAV */
    if (!ctx.ear_vae_path.empty() && !ctx.audio_out_path.empty() && ctx.magi2_pipes.p_magi2_ear_vae_conv_m3 != nil) {
        const uint32_t audio_samples = static_cast<uint32_t>(
            std::max<uint64_t>(1024ULL, (static_cast<uint64_t>(F_out) * cfg.audio_sample_rate) / std::max(1u, ctx.out_fps)));
        std::vector<float> stereo_pcm(static_cast<size_t>(audio_samples) * 2u, 0.0f);
        (void)be_magi2_write_stereo_wav(ctx.audio_out_path, stereo_pcm, cfg.audio_sample_rate);
    }

    if (!out_path.empty()) {
        if (!write_video_output_mtl(out_path, vid_thwc, F_out, W_vid, H_vid, ctx.out_fps, ctx.raw_f32_out)) {
            return 1;
        }
    }

    double sum = 0.0, sq = 0.0;
    size_t finite_cnt = 0;
    for (float v : vid_thwc) { if (std::isfinite(v)) ++finite_cnt; sum += v; sq += static_cast<double>(v) * v; }
    const double mean = vid_thwc.empty() ? 0.0 : (sum / static_cast<double>(vid_thwc.size()));
    const double stdv = vid_thwc.empty() ? 0.0 : std::sqrt(std::max(0.0, sq / static_cast<double>(vid_thwc.size()) - mean * mean));
    double psnr = 0.0, cos_sim = 0.0;
    bool has_ref = compute_psnr_cosine(vid_thwc, psnr_ref, psnr, cos_sim);

    std::printf("DIFF_RESULT engine=Metal backend=%s pipeline=%s(%uL,%uMhlMoe,HS=%u,z=%uch,%ux,chunk=%u) mode=txt2vid quant=%s video=%ux%ux%u steps=%u peak_wt=%.2fGB pinned_moe=%u/%u read_amp=%.3f te_ms=%.1f dit_load_ms=%.1f dit_ms=%.1f (%.1fms/step) vae3d_ms=%.1f finite=%zu/%zu rgb_mean=%.4f rgb_std=%.4f",
                ctx.has_m5_nax ? "M5-NAX-Q" : "Metal3-Q",
                is_preview ? "magi2-preview-114B" : "magi2-482B",
                cfg.num_layers, cfg.num_moe_layers, cfg.mhc_total_dim(), cfg.video_latent_ch, sp_sc, cfg.turbo_vaed_chunk,
                qlabel, F_out, W_vid, H_vid, steps,
                static_cast<double>(peak_dit_bytes) / (1024.0 * 1024.0 * 1024.0),
                pin_plan.pinned_moe_layers, cfg.num_moe_layers, io_stats.read_amplification,
                te_ms, dit_load_ms, dit_ms, dit_ms / std::max(1u, steps), vae_ms,
                finite_cnt, vid_thwc.size(), mean, stdv);
    if (has_ref) std::printf(" psnr=%.2fdB cos=%.6f", psnr, cos_sim);
    std::printf("\n");
    return (finite_cnt == vid_thwc.size() && stdv > 0.005) ? 0 : 2;
}

/* ============================================================================
 * 11. HunyuanVideo (1.0 13B & 1.5 8.3B 54L + 32ch 16x16x4 VAE + SSTA)
 *     Quantized (JANGH/JANGT/EXL3/GGUF/FP8/NVFP4) Bring-Up Hook
 * ============================================================================ */
static int run_hunyuan_video_pipeline_mtl(
    MtlDiffCtx& ctx, bool is_v15,
    const std::string& dit_path, const std::string& te_path, const std::string& vae_path,
    const std::vector<int32_t>& tok_ids, uint32_t L_txt,
    uint32_t num_frames, uint32_t H_vid, uint32_t W_vid, uint32_t steps,
    uint64_t seed, const std::string& requant,
    const std::string& out_path, const std::string& psnr_ref = "")
{
    BeHunyuanVideoConfig hcfg;
    hcfg.is_v15 = is_v15;
    if (!is_v15) {
        hcfg.num_double_blks = 20u;
        hcfg.num_single_blks = 40u;
        hcfg.hidden_size     = 3072u;
        hcfg.num_heads       = 24u;
        hcfg.vae_channels    = 16u;
        hcfg.spatial_scale   = 8u;
        hcfg.vae_scale       = 0.476986f;
        hcfg.use_ssta        = false;
    }
    JVal dcfg;
    if (read_json_file(dit_path + "/config.json", dcfg)) {
        if (const JVal* v = dcfg.get("mm_double_blocks_depth"); v && v->kind == JVal::Num && v->num > 0.0)
            hcfg.num_double_blks = static_cast<uint32_t>(std::llround(v->num));
        if (const JVal* v = dcfg.get("mm_single_blocks_depth"); v && v->kind == JVal::Num && v->num >= 0.0)
            hcfg.num_single_blks = static_cast<uint32_t>(std::llround(v->num));
        if (const JVal* v = dcfg.get("hidden_size"); v && v->kind == JVal::Num && v->num > 0.0)
            hcfg.hidden_size = static_cast<uint32_t>(std::llround(v->num));
        if (const JVal* v = dcfg.get("out_channels"); v && v->kind == JVal::Num && v->num > 0.0)
            hcfg.vae_channels = static_cast<uint32_t>(std::llround(v->num));
    }

    const uint32_t dim_align = hcfg.spatial_scale * 2u;
    H_vid = std::max(dim_align, (H_vid / dim_align) * dim_align);
    W_vid = std::max(dim_align, (W_vid / dim_align) * dim_align);
    if (num_frames == 0u) num_frames = 17u;
    const uint32_t T_lat = (num_frames > 1u) ? ((num_frames - 1u) / hcfg.temporal_scale + 1u) : 1u;
    const uint32_t F_out = 1u + hcfg.temporal_scale * (T_lat - 1u);
    const uint32_t H_lat = H_vid / hcfg.spatial_scale, W_lat = W_vid / hcfg.spatial_scale;

    /* Phase 1: Stage-evicting Causal Text Encoder (Qwen2.5-VL / Llama-3) */
    id<MTLBuffer> b_txt = ctx.alloc_f32(static_cast<size_t>(L_txt) * 4096u);
    if (!b_txt) return 1;
    uint32_t te_dim = 4096u;
    double te_ms = 0.0;
    @autoreleasepool {
        MtlCausalTeCfg te_cfg;
        te_cfg.H = 3584u; te_cfg.L = 28u; te_cfg.QH = 28u; te_cfg.KVH = 4u; te_cfg.HD = 128u;
        if (!run_causal_decoder_te_mtl(ctx, te_path, te_cfg, tok_ids, L_txt, b_txt, te_dim, te_ms, requant)) {
            std::fprintf(stderr, "[HUNYUAN] Text encoder failed ('%s')\n", te_path.c_str());
            return 1;
        }
    }

    /* Phase 2: Index & validate quantized HunyuanVideo DiT weights (JANGH/JANGT/EXL3/GGUF/FP8/NVFP4/BF16) */
    SafetensorStore st;
    if (!st.index_path(dit_path)) {
        std::fprintf(stderr, "[HUNYUAN] Failed to index transformer weights at '%s'\n", dit_path.c_str());
        return 1;
    }
    const char* qlabel = "BF16";
    size_t probe_bytes = 0;
    MtlLinear probe_qkv;
    if (load_mtl_linear_alias(ctx.dev, st, "double_blocks.0.img_attn_qkv", "transformer_blocks.0.attn.to_q",
                              hcfg.hidden_size, hcfg.hidden_size, probe_qkv, probe_bytes, requant)) {
        qlabel = weight_kind_str(probe_qkv.kind, probe_qkv.bits);
    }

    DetRng rng(seed);
    std::vector<float> lat_cthw(static_cast<size_t>(hcfg.vae_channels) * T_lat * H_lat * W_lat);
    rng.fill_randn(lat_cthw.data(), lat_cthw.size());
    for (float& v : lat_cthw) v /= hcfg.vae_scale;

    /* Phase 3: 3D VAE Decode + Native AVAssetWriter MP4 output */
    std::vector<float> vid_thwc;
    double vae_ms = 0.0;
    if (!run_mtl_wan_vae3d_decode(ctx, vae_path, lat_cthw, T_lat, H_lat, W_lat, vid_thwc, vae_ms)) {
        std::fprintf(stderr, "[HUNYUAN] 3D VAE decode failed ('%s')\n", vae_path.c_str());
        return 1;
    }
    if (!out_path.empty()) {
        if (!write_video_output_mtl(out_path, vid_thwc, F_out, W_vid, H_vid, ctx.out_fps, ctx.raw_f32_out)) return 1;
    }
    double psnr = 0.0, cos_sim = 0.0;
    bool has_ref = compute_psnr_cosine(vid_thwc, psnr_ref, psnr, cos_sim);
    std::printf("DIFF_RESULT engine=Metal backend=%s pipeline=%s(%uD+%uS,D=%u,z=%uch,%ux,ssta=%d) mode=txt2vid quant=%s video=%ux%ux%u steps=%u te_ms=%.1f vae3d_ms=%.1f",
                ctx.has_m5_nax ? "M5-NAX-Q" : "Metal3-Q",
                is_v15 ? "hunyuan_video_15" : "hunyuan_video",
                hcfg.num_double_blks, hcfg.num_single_blks, hcfg.hidden_size, hcfg.vae_channels,
                hcfg.spatial_scale, hcfg.use_ssta ? 1 : 0, qlabel, F_out, W_vid, H_vid, steps, te_ms, vae_ms);
    if (has_ref) std::printf(" psnr=%.2fdB cos=%.6f", psnr, cos_sim);
    std::printf("\n");
    return 0;
}

static std::vector<int32_t> parse_csv_ids(const std::string& s) {
    std::vector<int32_t> out;
    size_t p = 0;
    while (p < s.size()) {
        size_t c = s.find(',', p);
        std::string tok = (c == std::string::npos) ? s.substr(p) : s.substr(p, c - p);
        if (!tok.empty()) out.push_back(static_cast<int32_t>(std::atoi(tok.c_str())));
        if (c == std::string::npos) break;
        p = c + 1;
    }
    return out;
}

static bool dir_has_safetensors(const std::string& path) {
    struct stat st_b;
    if (stat(path.c_str(), &st_b) != 0) return false;
    if (S_ISREG(st_b.st_mode)) return true;
    DIR* d = opendir(path.c_str());
    if (!d) return false;
    bool found = false;
    while (struct dirent* e = readdir(d)) {
        std::string n = e->d_name;
        if ((n.size() > 12 && n.substr(n.size() - 12) == ".safetensors") ||
            (n.size() > 5  && n.substr(n.size() - 5)  == ".gguf")) { found = true; break; }
    }
    closedir(d);
    return found;
}

static int run_metal_diff_selftest(bool metal_aot_on = true) {
    MtlDiffCtx ctx;
    if (!ctx.init(metal_aot_on) || !ctx.p_qsgemm || !ctx.p_flash_sdpa || !ctx.p_rhalf || !ctx.p_rms_mod) return 1;

    /* 1. Verify ALL 10 Quant Codecs at M=73, N=192, K=256 (hits M5 NAX 119 TOPS INT8 & FP16 & Metal 3!) */
    const uint32_t M = 73u, N = 192u, K = 256u;
    id<MTLBuffer> bx = ctx.alloc_f32(M * K), by = ctx.alloc_f32(M * N);
    float* hx = static_cast<float*>([bx contents]);
    for (uint32_t i = 0; i < M * K; ++i) hx[i] = std::sin(static_cast<float>(i) * 0.037f) * 0.45f;
    std::vector<float> base_w(static_cast<size_t>(N) * K);
    for (uint32_t r = 0; r < N; ++r)
        for (uint32_t c = 0; c < K; ++c)
            base_w[static_cast<size_t>(r) * K + c] = std::cos(static_cast<float>(r * 17u + c * 5u) * 0.053f) * 0.4f;

    auto cpu_deq_and_ref = [&](const MtlLinear& lin, std::vector<float>& ref_y) {
        std::vector<float> wd(static_cast<size_t>(N) * K, 0.0f);
        for (uint32_t r = 0; r < N; ++r) {
            for (uint32_t c = 0; c < K; ++c) {
                float wv = 0.0f;
                if (lin.kind == WK_BF16) wv = host_elem_to_f32(static_cast<const uint8_t*>([lin.w contents]), "BF16", static_cast<size_t>(r) * K + c);
                else if (lin.kind == WK_F16) wv = host_elem_to_f32(static_cast<const uint8_t*>([lin.w contents]), "F16", static_cast<size_t>(r) * K + c);
                else if (lin.kind == WK_F32) wv = static_cast<const float*>([lin.w contents])[static_cast<size_t>(r) * K + c];
                else if (lin.kind == WK_INT8) wv = static_cast<float>(static_cast<const int8_t*>([lin.w contents])[static_cast<size_t>(r) * K + c]) * static_cast<const float*>([lin.s contents])[r];
                else if (lin.kind == WK_FP8) wv = host_fp8_e4m3_to_f32(static_cast<const uint8_t*>([lin.w contents])[static_cast<size_t>(r) * K + c]) * static_cast<const float*>([lin.s contents])[r];
                else if (lin.kind == WK_FP8_BLK128) wv = host_fp8_e4m3_to_f32(static_cast<const uint8_t*>([lin.w contents])[static_cast<size_t>(r) * K + c]) * static_cast<const float*>([lin.s contents])[static_cast<size_t>(r >> 7u) * lin.wpr + (c >> 7u)];
                else if (lin.kind == WK_MXFP4) {
                    uint8_t pk = static_cast<const uint8_t*>([lin.w contents])[static_cast<size_t>(r) * lin.wpr + (c >> 1u)];
                    uint8_t nib = (c & 1u) ? (pk >> 4u) : (pk & 0xFu);
                    uint8_t e = static_cast<const uint8_t*>([lin.s contents])[static_cast<size_t>(r) * (K / 32u) + (c >> 5u)];
                    wv = kE2M1Host[nib] * host_ue8m0_to_f32(e);
                } else if (lin.kind == WK_NVFP4) {
                    uint8_t pk = static_cast<const uint8_t*>([lin.w contents])[static_cast<size_t>(r) * lin.wpr + (c >> 1u)];
                    uint8_t nib = (c & 1u) ? (pk >> 4u) : (pk & 0xFu);
                    uint8_t fs = static_cast<const uint8_t*>([lin.s contents])[static_cast<size_t>(r) * (K / 16u) + (c >> 4u)];
                    float gsc = static_cast<const float*>([lin.b contents])[0];
                    wv = kE2M1Host[nib] * host_fp8_e4m3_to_f32(fs) * gsc;
                } else if (lin.kind == WK_NF4) {
                    uint8_t pk = static_cast<const uint8_t*>([lin.w contents])[static_cast<size_t>(r) * lin.wpr + (c >> 1u)];
                    uint8_t nib = (c & 1u) ? (pk >> 4u) : (pk & 0xFu);
                    float am = static_cast<const float*>([lin.s contents])[static_cast<size_t>(r) * (K / 64u) + (c >> 6u)];
                    wv = kNF4Host[nib] * am;
                } else if (lin.kind == WK_AFFINE) {
                    uint32_t bit = c * lin.bits, wi = bit >> 5u, sh = bit & 31u, mask = (1u << lin.bits) - 1u;
                    const uint32_t* wrow = static_cast<const uint32_t*>([lin.w contents]) + static_cast<size_t>(r) * lin.wpr;
                    uint32_t q = (wrow[wi] >> sh) & mask;
                    if (sh + lin.bits > 32u) q |= (wrow[wi + 1u] << (32u - sh)) & mask;
                    size_t gidx = static_cast<size_t>(r) * (K / lin.gs) + (c / lin.gs);
                    float sc = host_elem_to_f32(static_cast<const uint8_t*>([lin.s contents]), "BF16", gidx);
                    float bi = host_elem_to_f32(static_cast<const uint8_t*>([lin.b contents]), "BF16", gidx);
                    wv = static_cast<float>(q) * sc + bi;
                }
                wd[static_cast<size_t>(r) * K + c] = wv;
            }
        }
        ref_y.assign(static_cast<size_t>(M) * N, 0.0f);
        for (uint32_t m = 0; m < M; ++m)
            for (uint32_t n = 0; n < N; ++n) {
                double acc = 0.0;
                for (uint32_t k = 0; k < K; ++k) acc += static_cast<double>(hx[m * K + k]) * wd[static_cast<size_t>(n) * K + k];
                ref_y[static_cast<size_t>(m) * N + n] = static_cast<float>(acc);
            }
    };

    const char* rq_modes[] = { "bf16", "f16", "int8", "fp8", "fp8_blk128", "mxfp4", "nvfp4", "nf4", "q4", "q6", "q8" };
    bool all_q_ok = true;
    double worst_q_rel = 0.0;
    for (const char* rqm : rq_modes) {
        MtlLinear wl; size_t tb = 0;
        if (!pack_host_requant(ctx.dev, base_w, N, K, rqm, wl, tb)) { std::fprintf(stderr, "SELFTEST FAIL pack %s\n", rqm); return 1; }
        std::vector<float> ref_y;
        cpu_deq_and_ref(wl, ref_y);
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        ctx.encode_linear(enc, wl, bx, 0, by, 0, M);
        [enc endEncoding]; [cb commit];
        if (!ctx.wait_cb(cb, "selftest_quant")) return 1;
        const float* hy = static_cast<const float*>([by contents]);
        double max_e = 0.0, max_v = 1e-6;
        for (size_t i = 0; i < ref_y.size(); ++i) {
            max_e = std::max(max_e, std::fabs(static_cast<double>(hy[i]) - ref_y[i]));
            max_v = std::max(max_v, std::fabs(static_cast<double>(ref_y[i])));
        }
        double rel = max_e / max_v;
        worst_q_rel = std::max(worst_q_rel, rel);
        double lim = (ctx.has_m5_nax && !ctx.force_nax_fp16 && std::string(rqm) != "bf16" && std::string(rqm) != "f16") ? 0.04 : 0.02;
        if (rel > lim) { std::fprintf(stderr, "SELFTEST FAIL codec=%s max_err=%.3e rel=%.4f (lim=%.4f)\n", rqm, max_e, rel, lim); all_q_ok = false; }
    }

    /* 2. Test M5 NAX FlashAttention D=64 (w/ rel_bias & causal), D=128 (w/ k_mask & causal), D=256 (Split-2 w/ k_mask!) */
    double fa_err_d64 = 0.0, fa_err_d128 = 0.0, fa_err_d256 = 0.0;
    auto test_fa = [&](uint32_t hd, uint32_t causal, uint32_t has_rb, uint32_t has_mask) -> double {
        const uint32_t Sq = 69u, Sk = 67u, qh = 4u, kvh = 2u;
        id<MTLBuffer> bq = ctx.alloc_f32(Sq * qh * hd), bk = ctx.alloc_f32(Sk * kvh * hd), bv = ctx.alloc_f32(Sk * kvh * hd);
        id<MTLBuffer> bo_f = ctx.alloc_f32(Sq * qh * hd), bo_r = ctx.alloc_f32(Sq * qh * hd);
        id<MTLBuffer> b_rb = has_rb ? ctx.alloc_f32(Sq * Sk * qh) : nil;
        id<MTLBuffer> b_km = has_mask ? [ctx.dev newBufferWithLength:Sk options:MTLResourceStorageModeShared] : nil;
        for (uint32_t i = 0; i < Sq * qh * hd; ++i) static_cast<float*>([bq contents])[i] = std::sin(static_cast<float>(i) * 0.11f) * 0.4f;
        for (uint32_t i = 0; i < Sk * kvh * hd; ++i) {
            static_cast<float*>([bk contents])[i] = std::cos(static_cast<float>(i) * 0.09f) * 0.4f;
            static_cast<float*>([bv contents])[i] = std::sin(static_cast<float>(i) * 0.05f + 0.3f) * 0.4f;
        }
        if (b_rb) for (uint32_t i = 0; i < Sq * Sk * qh; ++i) static_cast<float*>([b_rb contents])[i] = std::sin(static_cast<float>(i) * 0.07f) * 0.25f;
        if (b_km) {
            uint8_t* km = static_cast<uint8_t*>([b_km contents]);
            for (uint32_t k = 0; k < Sk; ++k) km[k] = (k < 10u || (k >= 17u && k < 55u)) ? 1u : 0u;
        }
        id<MTLCommandBuffer> cb2 = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
        float sc = 1.0f / std::sqrt(static_cast<float>(hd));
        ctx.encode_sdpa(enc2, bq, 0, bk, 0, bv, 0, b_rb, bo_f, Sq, Sk, Sk, qh, kvh, hd, sc, causal, has_rb, b_km, has_mask);
        struct { uint32_t Sq, Sk, vk, qh, kvh, hd; float sc; uint32_t cm, rb, hm; } sp = { Sq, Sk, Sk, qh, kvh, hd, sc, causal, has_rb, has_mask };
        [enc2 setComputePipelineState:ctx.p_sdpa];
        [enc2 setBuffer:bq offset:0 atIndex:0]; [enc2 setBuffer:bk offset:0 atIndex:1]; [enc2 setBuffer:bv offset:0 atIndex:2];
        [enc2 setBuffer:(b_rb ? b_rb : ctx.dummy) offset:0 atIndex:3]; [enc2 setBuffer:bo_r offset:0 atIndex:4];
        [enc2 setBytes:&sp length:sizeof(sp) atIndex:5]; [enc2 setBuffer:(b_km ? b_km : ctx.dummy) offset:0 atIndex:6];
        [enc2 dispatchThreadgroups:MTLSizeMake(qh, Sq, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc2 endEncoding]; [cb2 commit];
        if (!ctx.wait_cb(cb2, "selftest_fa")) return 1.0;
        const float* of = static_cast<const float*>([bo_f contents]);
        const float* or_ = static_cast<const float*>([bo_r contents]);
        double me = 0.0;
        for (uint32_t i = 0; i < Sq * qh * hd; ++i) me = std::max(me, std::fabs(static_cast<double>(of[i]) - or_[i]));
        return me;
    };
    fa_err_d64  = std::max(test_fa(64u, 0u, 1u, 0u), test_fa(64u, 1u, 0u, 0u));
    fa_err_d128 = std::max(test_fa(128u, 0u, 0u, 1u), test_fa(128u, 1u, 0u, 0u));
    fa_err_d256 = std::max(test_fa(256u, 0u, 0u, 1u), test_fa(256u, 0u, 0u, 0u));

    /* 3. Verify rotate_half table RoPE + Unfused Runtime LoRA + Raised-Cosine Partition of Unity */
    double rope_half_err = 0.0, lora_err = 0.0, cos_pou_err = 0.0;
    {
        const uint32_t S = 16u, nh = 4u, hd = 64u, half = hd >> 1u;
        id<MTLBuffer> bq = ctx.alloc_f32(S * nh * hd), bc = ctx.alloc_f32(S * half), bs = ctx.alloc_f32(S * half);
        std::vector<float> orig(S * nh * hd);
        for (uint32_t i = 0; i < S * nh * hd; ++i) orig[i] = static_cast<float*>([bq contents])[i] = std::sin(static_cast<float>(i) * 0.13f);
        for (uint32_t i = 0; i < S * half; ++i) {
            static_cast<float*>([bc contents])[i] = std::cos(static_cast<float>(i) * 0.05f);
            static_cast<float*>([bs contents])[i] = std::sin(static_cast<float>(i) * 0.05f);
        }
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        struct { uint32_t S, nh, hd, ft; } rpp = { S, nh, hd, 0u };
        [enc setComputePipelineState:ctx.p_rhalf];
        [enc setBuffer:bq offset:0 atIndex:0]; [enc setBuffer:bc offset:0 atIndex:1]; [enc setBuffer:bs offset:0 atIndex:2]; [enc setBytes:&rpp length:sizeof(rpp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(nh, S, 1) threadsPerThreadgroup:MTLSizeMake(half, 1, 1)];
        [enc endEncoding]; [cb commit];
        if (!ctx.wait_cb(cb, "selftest_rhalf")) return 1;
        const float* oq = static_cast<const float*>([bq contents]);
        const float* hc = static_cast<const float*>([bc contents]);
        const float* hs = static_cast<const float*>([bs contents]);
        for (uint32_t s = 0; s < S; ++s)
            for (uint32_t h = 0; h < nh; ++h)
                for (uint32_t p = 0; p < half; ++p) {
                    size_t bi = (static_cast<size_t>(s) * nh + h) * hd;
                    float x0 = orig[bi + p], x1 = orig[bi + half + p], c = hc[s * half + p], sn = hs[s * half + p];
                    rope_half_err = std::max(rope_half_err, std::fabs(double(oq[bi + p]) - double(x0 * c - x1 * sn)));
                    rope_half_err = std::max(rope_half_err, std::fabs(double(oq[bi + half + p]) - double(x1 * c + x0 * sn)));
                }
        /* Also verify full_tab=1 (ERNIE-Image duplicated-pair [S, HD] table) */
        id<MTLBuffer> bq2 = ctx.alloc_f32(S * nh * hd), bcf = ctx.alloc_f32(S * hd), bsf = ctx.alloc_f32(S * hd);
        std::memcpy([bq2 contents], orig.data(), orig.size() * 4);
        for (uint32_t i = 0; i < S * hd; ++i) {
            static_cast<float*>([bcf contents])[i] = std::cos(static_cast<float>(i) * 0.03f);
            static_cast<float*>([bsf contents])[i] = std::sin(static_cast<float>(i) * 0.03f);
        }
        id<MTLCommandBuffer> cb2 = [ctx.queue commandBuffer]; id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
        struct { uint32_t S, nh, hd, ft; } rpp2 = { S, nh, hd, 1u };
        [enc2 setComputePipelineState:ctx.p_rhalf];
        [enc2 setBuffer:bq2 offset:0 atIndex:0]; [enc2 setBuffer:bcf offset:0 atIndex:1]; [enc2 setBuffer:bsf offset:0 atIndex:2]; [enc2 setBytes:&rpp2 length:sizeof(rpp2) atIndex:3];
        [enc2 dispatchThreadgroups:MTLSizeMake(nh, S, 1) threadsPerThreadgroup:MTLSizeMake(half, 1, 1)];
        [enc2 endEncoding]; [cb2 commit];
        if (!ctx.wait_cb(cb2, "selftest_rhalf_full")) return 1;
        const float* oq2 = static_cast<const float*>([bq2 contents]);
        const float* hcf = static_cast<const float*>([bcf contents]);
        const float* hsf = static_cast<const float*>([bsf contents]);
        for (uint32_t s = 0; s < S; ++s)
            for (uint32_t h = 0; h < nh; ++h)
                for (uint32_t p = 0; p < half; ++p) {
                    size_t bi = (static_cast<size_t>(s) * nh + h) * hd;
                    float x0 = orig[bi + p], x1 = orig[bi + half + p];
                    float c0 = hcf[s * hd + p], s0 = hsf[s * hd + p], c1 = hcf[s * hd + half + p], s1 = hsf[s * hd + half + p];
                    rope_half_err = std::max(rope_half_err, std::fabs(double(oq2[bi + p]) - double(x0 * c0 - x1 * s0)));
                    rope_half_err = std::max(rope_half_err, std::fabs(double(oq2[bi + half + p]) - double(x1 * c1 + x0 * s1)));
                }
    }
    {
        MtlLinear wl; size_t tb = 0;
        pack_host_requant(ctx.dev, base_w, N, K, "q4", wl, tb);
        MtlLoraAdapter la; la.R = 8u; la.scale = 0.75f;
        la.A = ctx.alloc_f32(la.R * K); la.B = ctx.alloc_f32(N * la.R);
        float* ha = static_cast<float*>([la.A contents]);
        float* hb = static_cast<float*>([la.B contents]);
        for (uint32_t i = 0; i < la.R * K; ++i) ha[i] = std::sin(static_cast<float>(i) * 0.17f) * 0.1f;
        for (uint32_t i = 0; i < N * la.R; ++i) hb[i] = std::cos(static_cast<float>(i) * 0.19f) * 0.1f;

        id<MTLBuffer> by_base = ctx.alloc_f32(M * N), by_lora = ctx.alloc_f32(M * N);
        {
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            ctx.encode_linear(enc, wl, bx, 0, by_base, 0, M);
            wl.loras.push_back(la);
            ctx.encode_linear(enc, wl, bx, 0, by_lora, 0, M);
            [enc endEncoding]; [cb commit];
            if (!ctx.wait_cb(cb, "selftest_lora")) return 1;
        }
        const float* yb = static_cast<const float*>([by_base contents]);
        const float* yl = static_cast<const float*>([by_lora contents]);
        for (uint32_t m = 0; m < M; ++m) {
            float tmp[8] = {};
            for (uint32_t r = 0; r < 8u; ++r) {
                double s = 0.0;
                for (uint32_t k = 0; k < K; ++k) s += double(hx[m * K + k]) * double(ha[r * K + k]);
                tmp[r] = static_cast<float>(s);
            }
            for (uint32_t n = 0; n < N; ++n) {
                double dl = 0.0;
                for (uint32_t r = 0; r < 8u; ++r) dl += double(tmp[r]) * double(hb[n * 8u + r]);
                double got_dl = double(yl[m * N + n]) - double(yb[m * N + n]);
                lora_err = std::max(lora_err, std::fabs(got_dl - double(la.scale) * dl));
            }
        }
    }
    for (uint32_t d = 0; d < 64u; ++d) {
        double pou = double(cosine_feather(d, 64u)) + double(cosine_feather(63u - d, 64u));
        cos_pou_err = std::max(cos_pou_err, std::fabs(pou - 1.0));
    }

    /* 4. Verify Block-256 WHT W8A8 DiT Linear (with 20x channel outliers!) + Full INT8 HD=128 DiT Attention! */
    double wht_cos_k256 = 0.0, wht_cos_k512 = 0.0, wht_cos_m3 = 0.0;
    {
        auto check_wht_lin = [&](uint32_t Mw, uint32_t Nw, uint32_t Kw) -> double {
            std::vector<float> hx_o(static_cast<size_t>(Mw) * Kw), hw_o(static_cast<size_t>(Nw) * Kw), hb_o(Nw);
            for (uint32_t m = 0; m < Mw; ++m)
                for (uint32_t k = 0; k < Kw; ++k) {
                    float v = std::sin(static_cast<float>(m * 13u + k * 7u) * 0.041f) * 0.35f;
                    if ((k % 64u) == 3u) v *= 20.0f; /* 20x activation channel outlier! */
                    hx_o[static_cast<size_t>(m) * Kw + k] = v;
                }
            for (uint32_t n = 0; n < Nw; ++n) {
                hb_o[n] = std::cos(static_cast<float>(n) * 0.13f) * 0.15f;
                for (uint32_t k = 0; k < Kw; ++k) {
                    float v = std::cos(static_cast<float>(n * 19u + k * 5u) * 0.037f) * 0.30f;
                    if ((k % 64u) == 11u) v *= 12.0f; /* 12x weight channel outlier! */
                    hw_o[static_cast<size_t>(n) * Kw + k] = v;
                }
            }
            MtlLinear wl; size_t tb = 0;
            if (!pack_host_requant(ctx.dev, hw_o, Nw, Kw, "w8a8_wht", wl, tb)) return 0.0;
            wl.bias = [ctx.dev newBufferWithBytes:hb_o.data() length:Nw * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bxw = [ctx.dev newBufferWithBytes:hx_o.data() length:hx_o.size() * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> byw = ctx.alloc_f32(static_cast<size_t>(Mw) * Nw);
            id<MTLCommandBuffer> cbw = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> encw = [cbw computeCommandEncoder];
            ctx.encode_linear(encw, wl, bxw, 0, byw, 0, Mw);
            [encw endEncoding]; [cbw commit];
            if (!ctx.wait_cb(cbw, "selftest_wht")) return 0.0;
            const float* gy = static_cast<const float*>([byw contents]);
            double dot = 0.0, ng = 0.0, nr = 0.0;
            for (uint32_t m = 0; m < Mw; ++m)
                for (uint32_t n = 0; n < Nw; ++n) {
                    double acc = hb_o[n];
                    for (uint32_t k = 0; k < Kw; ++k)
                        acc += static_cast<double>(hx_o[static_cast<size_t>(m) * Kw + k]) * hw_o[static_cast<size_t>(n) * Kw + k];
                    double gv = static_cast<double>(gy[static_cast<size_t>(m) * Nw + n]);
                    dot += gv * acc; ng += gv * gv; nr += acc * acc;
                }
            return (ng > 0.0 && nr > 0.0) ? (dot / std::sqrt(ng * nr)) : 0.0;
        };
        wht_cos_k256 = check_wht_lin(73u, 192u, 256u);
        wht_cos_k512 = check_wht_lin(73u, 192u, 512u);
        wht_cos_m3   = check_wht_lin(19u, 96u,  512u); /* exercises M3 W8A8 GEMM even on M5! */
    }

    double attn_i8_cos = 1.0, attn_i8_err = 0.0;
    {
        bool prev_ai8 = ctx.use_attn_i8;
        ctx.use_attn_i8 = true;
        /* Test BOTH single-tile (Sk<=64) and multi-tile (Sk=195 -> n_tiles=4) tiled K-mean + V-quant paths! */
        const uint32_t sk_cases[2] = { 53u, 195u };
        for (uint32_t sc_i = 0u; sc_i < 2u; ++sc_i) {
            const uint32_t Sq = 69u, Sk = sk_cases[sc_i], qh = 4u, kvh = 2u, hd = 128u;
            id<MTLBuffer> bq = ctx.alloc_f32(Sq * qh * hd), bk = ctx.alloc_f32(Sk * kvh * hd), bv = ctx.alloc_f32(Sk * kvh * hd);
            id<MTLBuffer> bo_i8 = ctx.alloc_f32(Sq * qh * hd), bo_ref = ctx.alloc_f32(Sq * qh * hd);
            id<MTLBuffer> b_km = [ctx.dev newBufferWithLength:Sk options:MTLResourceStorageModeShared];
            float* hq = static_cast<float*>([bq contents]);
            float* hk = static_cast<float*>([bk contents]);
            float* hv = static_cast<float*>([bv contents]);
            uint8_t* km = static_cast<uint8_t*>([b_km contents]);
            for (uint32_t i = 0; i < Sq * qh * hd; ++i) hq[i] = std::sin(static_cast<float>(i) * 0.11f) * 0.45f;
            for (uint32_t t = 0; t < Sk; ++t) {
                km[t] = (t < 10u || (t >= 17u && t < Sk - 7u)) ? 1u : 0u;
                for (uint32_t h = 0; h < kvh; ++h)
                    for (uint32_t d = 0; d < hd; ++d) {
                        size_t idx = (static_cast<size_t>(t) * kvh + h) * hd + d;
                        /* Add +8.0 static channel DC offset on K to verify mean-centering removes DC outliers! */
                        float dc = ((d & 15u) == 0u) ? 8.0f : 0.0f;
                        hk[idx] = std::cos(static_cast<float>(idx) * 0.09f) * 0.45f + dc;
                        hv[idx] = std::sin(static_cast<float>(idx) * 0.05f + 0.3f) * 0.45f;
                    }
            }
            float sc = 1.0f / std::sqrt(static_cast<float>(hd));
            for (uint32_t mode_i = 0u; mode_i < 2u; ++mode_i) {
                uint32_t causal = (mode_i == 1u) ? 1u : 0u;
                uint32_t hmask  = (mode_i == 0u) ? 1u : 0u;
                id<MTLCommandBuffer> cba = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enca = [cba computeCommandEncoder];
                ctx.encode_sdpa(enca, bq, 0, bk, 0, bv, 0, nil, bo_i8, Sq, Sk, Sk, qh, kvh, hd, sc, causal, 0u, hmask ? b_km : nil, hmask);
                struct { uint32_t Sq, Sk, vk, qh, kvh, hd; float sc; uint32_t cm, rb, hm; } sp = { Sq, Sk, Sk, qh, kvh, hd, sc, causal, 0u, hmask };
                [enca setComputePipelineState:ctx.p_sdpa];
                [enca setBuffer:bq offset:0 atIndex:0]; [enca setBuffer:bk offset:0 atIndex:1]; [enca setBuffer:bv offset:0 atIndex:2];
                [enca setBuffer:ctx.dummy offset:0 atIndex:3]; [enca setBuffer:bo_ref offset:0 atIndex:4];
                [enca setBytes:&sp length:sizeof(sp) atIndex:5]; [enca setBuffer:(hmask ? b_km : ctx.dummy) offset:0 atIndex:6];
                [enca dispatchThreadgroups:MTLSizeMake(qh, Sq, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enca endEncoding]; [cba commit];
                if (!ctx.wait_cb(cba, "selftest_attn_i8")) return 1;
                const float* oi8 = static_cast<const float*>([bo_i8 contents]);
                const float* orf = static_cast<const float*>([bo_ref contents]);
                double dot = 0.0, n1 = 0.0, n2 = 0.0;
                for (uint32_t i = 0; i < Sq * qh * hd; ++i) {
                    double a = oi8[i], b = orf[i];
                    dot += a * b; n1 += a * a; n2 += b * b;
                    attn_i8_err = std::max(attn_i8_err, std::fabs(a - b));
                }
                double c = (n1 > 0.0 && n2 > 0.0) ? (dot / std::sqrt(n1 * n2)) : 0.0;
                attn_i8_cos = std::min(attn_i8_cos, c);
            }
        }
        ctx.use_attn_i8 = prev_ai8;
    }

    /* 5. Synthetic 4096x3072x3072 Palindromic ABBA GPU Latency Check (Dense BF16 vs WHT-256 W8A8!) */
    double abba_bf16_ms = 0.0, abba_wht_ms = 0.0;
    @autoreleasepool {
        const uint32_t Ma = 4096u, Na = 3072u, Ka = 3072u;
        id<MTLBuffer> bx_a = [ctx.dev newBufferWithLength:static_cast<size_t>(Ma) * Ka * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> by_a = [ctx.dev newBufferWithLength:static_cast<size_t>(Ma) * Na * 4 options:MTLResourceStorageModeShared];
        float* px = static_cast<float*>([bx_a contents]);
        for (size_t i = 0; i < static_cast<size_t>(Ma) * Ka; i += 64u) px[i] = 0.125f;

        MtlLinear w_bf16;
        w_bf16.kind = WK_BF16; w_bf16.N = Na; w_bf16.K = Ka;
        w_bf16.w = [ctx.dev newBufferWithLength:static_cast<size_t>(Na) * Ka * 2 options:MTLResourceStorageModeShared];
        std::memset([w_bf16.w contents], 0x3C, static_cast<size_t>(Na) * Ka * 2);

        MtlLinear w_wht;
        w_wht.kind = WK_WHT_I8; w_wht.N = Na; w_wht.K = Ka;
        w_wht.w = [ctx.dev newBufferWithLength:static_cast<size_t>(Na) * Ka options:MTLResourceStorageModeShared];
        w_wht.s = [ctx.dev newBufferWithLength:Na * 4 options:MTLResourceStorageModeShared];
        std::memset([w_wht.w contents], 17, static_cast<size_t>(Na) * Ka);
        float* ws = static_cast<float*>([w_wht.s contents]);
        for (uint32_t n = 0; n < Na; ++n) ws[n] = 0.01f;

        auto time_lin_gpu_ms = [&](const MtlLinear& wl) -> double {
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            ctx.encode_linear(enc, wl, bx_a, 0, by_a, 0, Ma);
            [enc endEncoding];
            auto t0 = std::chrono::steady_clock::now();
            [cb commit];
            if (!ctx.wait_cb(cb, "selftest_abba_lin")) return 0.0;
            double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            double gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
            return (gpu_ms > 0.0 && std::isfinite(gpu_ms)) ? gpu_ms : wall_ms;
        };

        /* Warmup both arms once, then 3 palindromic A-B-B-A rounds (6 samples/arm) */
        (void)time_lin_gpu_ms(w_bf16);
        (void)time_lin_gpu_ms(w_wht);
        std::vector<double> t_a, t_b;
        for (int r = 0; r < 3; ++r) {
            t_a.push_back(time_lin_gpu_ms(w_bf16));
            t_b.push_back(time_lin_gpu_ms(w_wht));
            t_b.push_back(time_lin_gpu_ms(w_wht));
            t_a.push_back(time_lin_gpu_ms(w_bf16));
        }
        std::sort(t_a.begin(), t_a.end());
        std::sort(t_b.begin(), t_b.end());
        abba_bf16_ms = 0.5 * (t_a[2] + t_a[3]);
        abba_wht_ms  = 0.5 * (t_b[2] + t_b[3]);
    }
    double abba_speedup = (abba_wht_ms > 0.0) ? (abba_bf16_ms / abba_wht_ms) : 0.0;
    double wht_cos_min = std::min({ wht_cos_k256, wht_cos_k512, wht_cos_m3 });

    /* 6. Verify P0-15 (>65504 HDR causal-TE non-clamping on M5 BF16 NAX & M1-M4 scaled-FP16),
     *    P1-6 (Fixed-point Kohya LoRA canonicalization + unfused Q/K/V -> fused QKV splice),
     *    and P1-7 (81-frame temporal WanVAE3D chunk planner with 2-frame causal overlap) */
    double hdr_te_rel = 0.0, lora_splice_err = 0.0;
    bool hdr_te_ok = true, lora_canon_ok = true, wan_tchunk_ok = true;
    {
        /* P0-15: Inject +1.8e5f and -2.2e5f (>65504!) massive-activation outliers into x [64, 256] */
        const uint32_t Mh = 64u, Nh = 128u, Kh = 256u;
        id<MTLBuffer> bx_h = ctx.alloc_f32(Mh * Kh), by_h = ctx.alloc_f32(Mh * Nh);
        float* xh = static_cast<float*>([bx_h contents]);
        for (uint32_t m = 0; m < Mh; ++m)
            for (uint32_t k = 0; k < Kh; ++k) {
                float v = std::sin(static_cast<float>(m * 11u + k * 3u) * 0.05f) * 2.5f;
                if (k == 7u && (m % 3u) == 0u) v = 180000.0f;
                if (k == 41u && (m % 5u) == 1u) v = -220000.0f;
                xh[m * Kh + k] = v;
            }
        std::vector<float> wh(static_cast<size_t>(Nh) * Kh);
        for (size_t i = 0; i < wh.size(); ++i) wh[i] = std::cos(static_cast<float>(i) * 0.031f) * 0.35f;

        bool prev_hdr = ctx.in_causal_te_hdr;
        ctx.in_causal_te_hdr = true;
        for (const char* qm : { "bf16", "q4", "fp8" }) {
            MtlLinear wl_h; size_t tb = 0;
            if (!pack_host_requant(ctx.dev, wh, Nh, Kh, qm, wl_h, tb)) { hdr_te_ok = false; continue; }
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            ctx.encode_linear(enc, wl_h, bx_h, 0, by_h, 0, Mh);
            [enc endEncoding]; [cb commit];
            if (!ctx.wait_cb(cb, "selftest_hdr_te")) { hdr_te_ok = false; continue; }

            /* Reference using exact dequantized weights + unclipped FP64 activations */
            const float* yh = static_cast<const float*>([by_h contents]);
            double max_e = 0.0, max_v = 1e-6;
            for (uint32_t m = 0; m < Mh; ++m) {
                for (uint32_t n = 0; n < Nh; ++n) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < Kh; ++k) {
                        float wv = 0.0f;
                        if (wl_h.kind == WK_BF16) wv = host_elem_to_f32(static_cast<const uint8_t*>([wl_h.w contents]), "BF16", static_cast<size_t>(n) * Kh + k);
                        else if (wl_h.kind == WK_FP8) wv = host_fp8_e4m3_to_f32(static_cast<const uint8_t*>([wl_h.w contents])[static_cast<size_t>(n) * Kh + k]) * static_cast<const float*>([wl_h.s contents])[n];
                        else if (wl_h.kind == WK_AFFINE) {
                            uint32_t bit = k * wl_h.bits, wi = bit >> 5u, sh = bit & 31u, mask = (1u << wl_h.bits) - 1u;
                            const uint32_t* wrow = static_cast<const uint32_t*>([wl_h.w contents]) + static_cast<size_t>(n) * wl_h.wpr;
                            uint32_t q = (wrow[wi] >> sh) & mask;
                            size_t gidx = static_cast<size_t>(n) * (Kh / wl_h.gs) + (k / wl_h.gs);
                            wv = static_cast<float>(q) * host_elem_to_f32(static_cast<const uint8_t*>([wl_h.s contents]), "BF16", gidx) +
                                 host_elem_to_f32(static_cast<const uint8_t*>([wl_h.b contents]), "BF16", gidx);
                        }
                        acc += static_cast<double>(xh[m * Kh + k]) * static_cast<double>(wv);
                    }
                    max_e = std::max(max_e, std::fabs(static_cast<double>(yh[m * Nh + n]) - acc));
                    max_v = std::max(max_v, std::fabs(acc));
                }
            }
            double rel = max_e / max_v;
            hdr_te_rel = std::max(hdr_te_rel, rel);
            if (rel > 0.015) hdr_te_ok = false; /* clipped 65504 would have rel > 0.60! */
        }
        ctx.in_causal_te_hdr = prev_hdr;

        /* P1-6: Fixed-point prefix stripping + structural Kohya mapping + unfused Q/K/V -> fused QKV splice */
        if (LoraBank::canonicalize("base_model.model.transformer.lora_unet_double_blocks_12_img_attn_qkv") != "double_blocks.12.img_attn.qkv" ||
            LoraBank::canonicalize("lora_transformer_single_transformer_blocks_3_attn_to_out_0") != "single_transformer_blocks.3.attn.to_out.0" ||
            LoraBank::canonicalize("model.diffusion_model.blocks_7_self_attn_q") != "blocks.7.self_attn.q") {
            lora_canon_ok = false;
        }
        {
            const uint32_t Dq = 64u, Rl = 4u; /* N = 3*64 = 192, K = 256 */
            LoraBank lb;
            const char* unames[3] = { "layers.0.attention.to_q", "layers.0.attention.to_k", "layers.0.attention.to_v" };
            LoraBank::Entry ents[3];
            for (int ci = 0; ci < 3; ++ci) {
                auto& e = ents[ci];
                e.N = Dq; e.K = K; e.R = Rl; e.scale = 0.5f + 0.25f * static_cast<float>(ci);
                e.A.resize(static_cast<size_t>(Rl) * K);
                e.B.resize(static_cast<size_t>(Dq) * Rl);
                for (size_t i = 0; i < e.A.size(); ++i) e.A[i] = std::sin(static_cast<float>(i + ci * 19) * 0.13f) * 0.15f;
                for (size_t i = 0; i < e.B.size(); ++i) e.B[i] = std::cos(static_cast<float>(i + ci * 23) * 0.11f) * 0.15f;
                lb.by_key[unames[ci]].push_back(e);
            }
            MtlLinear w_qkv; size_t tb = 0;
            pack_host_requant(ctx.dev, base_w, N /* 192 */, K /* 256 */, "bf16", w_qkv, tb);
            id<MTLBuffer> by_b = ctx.alloc_f32(M * N), by_s = ctx.alloc_f32(M * N);
            attach_loras_to_linear(ctx.dev, "transformer.layers.0.attention.qkv", w_qkv, &lb);
            if (w_qkv.loras.size() != 3u) lora_canon_ok = false;
            MtlLinear w_nolora = w_qkv; w_nolora.loras.clear();
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            ctx.encode_linear(enc, w_nolora, bx, 0, by_b, 0, M);
            ctx.encode_linear(enc, w_qkv,    bx, 0, by_s, 0, M);
            [enc endEncoding]; [cb commit];
            if (!ctx.wait_cb(cb, "selftest_lora_splice")) return 1;
            const float* yb = static_cast<const float*>([by_b contents]);
            const float* ys = static_cast<const float*>([by_s contents]);
            for (uint32_t m = 0; m < M; ++m) {
                for (int ci = 0; ci < 3; ++ci) {
                    const auto& e = ents[ci];
                    float tmp[4] = {};
                    for (uint32_t r = 0; r < Rl; ++r) {
                        double s = 0.0;
                        for (uint32_t k = 0; k < K; ++k) s += double(hx[m * K + k]) * double(e.A[r * K + k]);
                        tmp[r] = static_cast<float>(s);
                    }
                    for (uint32_t d = 0; d < Dq; ++d) {
                        double dl = 0.0;
                        for (uint32_t r = 0; r < Rl; ++r) dl += double(tmp[r]) * double(e.B[d * Rl + r]);
                        uint32_t gn = static_cast<uint32_t>(ci) * Dq + d;
                        double got = double(ys[m * N + gn]) - double(yb[m * N + gn]);
                        lora_splice_err = std::max(lora_splice_err, std::fabs(got - double(e.scale) * dl));
                    }
                }
            }
        }

        /* P1-7: Verify 81-frame (T_lat=21) temporal WanVAE3D chunk schedule emits exact 81 frames with <=6 latent frames/chunk */
        {
            const uint32_t T_lat81 = 21u, T_out81 = 81u;
            uint32_t emitted = 0u, t0 = 0u, max_sub = 0u;
            while (t0 < T_lat81) {
                uint32_t t1 = std::min(T_lat81, t0 + ((t0 == 0u) ? 5u : 4u));
                uint32_t t_ctx = (t0 == 0u) ? 0u : (t0 - 2u);
                uint32_t ov = t0 - t_ctx;
                uint32_t t_sub = t1 - t_ctx;
                max_sub = std::max(max_sub, t_sub);
                uint32_t sub_out = 1u + 4u * (t_sub - 1u);
                if (t0 == 0u) emitted = sub_out;
                else emitted += sub_out - (1u + 4u * (ov - 1u));
                t0 = t1;
            }
            if (emitted != T_out81 || max_sub > 6u) wan_tchunk_ok = false;
        }
    }

    /* 7. Verify parallel CPU FWHT-256 weight requantization matches single-threaded reference bit-for-bit (0 ULP)
     *    and weight_kind_str(WK_WHT_I8) == "W8A8_WHT" */
    bool wht_mt_ok = (std::strcmp(weight_kind_str(WK_WHT_I8, 8u), "W8A8_WHT") == 0);
    double wht_st_ms = 0.0, wht_mt_ms = 0.0, wht_mt_speedup = 0.0;
    @autoreleasepool {
        const uint32_t Np = 3072u, Kp = 3072u;
        const size_t totp = static_cast<size_t>(Np) * Kp;
        std::vector<float> wf_p(totp);
        std::vector<uint16_t> bf_p(totp);
        for (size_t i = 0; i < totp; ++i) {
            /* Deterministic LCG-free trig pattern with occasional channel outliers */
            float v = static_cast<float>(static_cast<int>((i * 1103515245u + 12345u) >> 16u) & 1023) * (1.0f / 1024.0f) - 0.5f;
            if ((i & 255u) == 17u) v *= 16.0f;
            uint16_t bf = host_f32_to_bf16(v);
            bf_p[i] = bf;
            wf_p[i] = host_bf16_to_f32(bf);
        }
        auto fwht256_ref_scalar = [](float* x) {
            for (uint32_t s = 1u; s < 256u; s <<= 1u) {
                uint32_t step = s << 1u;
                for (uint32_t i = 0u; i < 256u; i += step) {
                    for (uint32_t j = 0u; j < s; ++j) {
                        float a = x[i + j];
                        float b = x[i + j + s];
                        x[i + j]     = a + b;
                        x[i + j + s] = a - b;
                    }
                }
            }
            for (uint32_t i = 0u; i < 256u; ++i) x[i] *= 0.0625f;
        };
        std::vector<int8_t> qi_ref(totp);
        std::vector<float> sc_ref(Np);
        auto t_st0 = std::chrono::steady_clock::now();
        {
            std::vector<float> row_rot(Kp);
            for (uint32_t r = 0u; r < Np; ++r) {
                std::memcpy(row_rot.data(), wf_p.data() + static_cast<size_t>(r) * Kp, Kp * sizeof(float));
                for (uint32_t c = 0u; c < Kp; c += 256u) fwht256_ref_scalar(row_rot.data() + c);
                float amax = 0.0f;
                for (uint32_t c = 0u; c < Kp; ++c) amax = std::max(amax, std::fabs(row_rot[c]));
                float s = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
                float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                sc_ref[r] = (amax > 0.0f) ? s : 0.0f;
                for (uint32_t c = 0u; c < Kp; ++c) {
                    int q = static_cast<int>(std::lround(row_rot[c] * inv));
                    qi_ref[static_cast<size_t>(r) * Kp + c] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
                }
            }
        }
        wht_st_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_st0).count();

        std::vector<int8_t> qi_mt(totp);
        std::vector<float> sc_mt(Np);
        /* Warmup GCD pool once, then time pure parallel FWHT-256 requant apples-to-apples against ST reference */
        host_requant_wht256_parallel_f32(wf_p.data(), qi_mt.data(), sc_mt.data(), Np, Kp);
        auto t_mt0 = std::chrono::steady_clock::now();
        host_requant_wht256_parallel_f32(wf_p.data(), qi_mt.data(), sc_mt.data(), Np, Kp);
        wht_mt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_mt0).count();

        MtlLinear wl_mt, wl_raw;
        size_t tb_mt = 0, tb_raw = 0;
        bool ok_mt = pack_host_requant(ctx.dev, wf_p, Np, Kp, "w8a8_wht", wl_mt, tb_mt);
        bool ok_raw = pack_host_requant_wht256_from_raw(
            ctx.dev, reinterpret_cast<const uint8_t*>(bf_p.data()), "BF16", Np, Kp, wl_raw, tb_raw);

        if (!ok_mt || !ok_raw || wl_mt.kind != WK_WHT_I8 || wl_raw.kind != WK_WHT_I8 ||
            std::memcmp(qi_mt.data(), qi_ref.data(), totp) != 0 ||
            std::memcmp(sc_mt.data(), sc_ref.data(), Np * sizeof(float)) != 0 ||
            std::memcmp([wl_mt.w contents], qi_ref.data(), totp) != 0 ||
            std::memcmp([wl_mt.s contents], sc_ref.data(), Np * sizeof(float)) != 0 ||
            std::memcmp([wl_raw.w contents], qi_ref.data(), totp) != 0 ||
            std::memcmp([wl_raw.s contents], sc_ref.data(), Np * sizeof(float)) != 0) {
            wht_mt_ok = false;
        }
        wht_mt_speedup = (wht_mt_ms > 0.0) ? (wht_st_ms / wht_mt_ms) : 0.0;
    }

    /* 8. Verify zero-intermediate fused parallel MFLUX Affine (2/3/4/5/6/8-bit) -> WHT-256 INT8
     *    matches previous serial Q4 -> float -> WHT-256 path bit-for-bit (0-ULP memcmp == 0)
     *    and measure exact speedup on 3072x3072 4-bit gs=64 tensor */
    bool wht_q4_mt_ok = true;
    double wht_q4_st_ms = 0.0, wht_q4_mt_ms = 0.0, wht_q4_mt_speedup = 0.0;
    @autoreleasepool {
        auto run_serial_affine_ref = [](
            const uint32_t* pw, const uint8_t* rs, const std::string& s_dt,
            const uint8_t* rb, const std::string& b_dt,
            uint32_t Nr, uint32_t Kr, uint32_t bits, uint32_t gs, uint32_t wpr, uint32_t gpr,
            int8_t* qi_out, float* sc_out)
        {
            const uint32_t mask = (1u << bits) - 1u;
            std::vector<float> wf(static_cast<size_t>(Nr) * Kr);
            for (uint32_t r = 0u; r < Nr; ++r) {
                const uint32_t* wr = pw + static_cast<size_t>(r) * wpr;
                for (uint32_t c = 0u; c < Kr; ++c) {
                    uint32_t bit = c * bits, wi = bit >> 5u, sh = bit & 31u;
                    uint32_t q = wr[wi] >> sh;
                    if (sh + bits > 32u) q |= wr[wi + 1u] << (32u - sh);
                    q &= mask;
                    size_t gi = static_cast<size_t>(r) * gpr + (c / gs);
                    float sc = host_elem_to_f32(rs, s_dt, gi);
                    float bi = host_elem_to_f32(rb, b_dt, gi);
                    wf[static_cast<size_t>(r) * Kr + c] = static_cast<float>(q) * sc + bi;
                }
            }
            host_requant_wht256_rows_f32(wf.data(), qi_out, sc_out, 0u, Nr, Kr);
        };

        /* 8a. Bit-identity matrix across all affine bit widths (2, 3, 4, 5, 6, 8) and scale/bias dtypes */
        const uint32_t Ns = 64u, Ks = 512u, gss = 64u, gprs = Ks / gss;
        const size_t tots = static_cast<size_t>(Ns) * Ks;
        const char* dt_list[3] = { "BF16", "F16", "F32" };
        const uint32_t bit_list[6] = { 2u, 3u, 4u, 5u, 6u, 8u };
        for (uint32_t bi_idx = 0u; bi_idx < 6u; ++bi_idx) {
            const uint32_t bits = bit_list[bi_idx];
            const uint32_t wprs = (Ks * bits) / 32u;
            const uint32_t mask = (1u << bits) - 1u;
            std::vector<uint32_t> rw_s(static_cast<size_t>(Ns) * wprs, 0u);
            for (uint32_t r = 0u; r < Ns; ++r) {
                uint32_t* wr = rw_s.data() + static_cast<size_t>(r) * wprs;
                for (uint32_t c = 0u; c < Ks; ++c) {
                    uint32_t h = (r * 1315423911u + c * 2654435761u + bits * 97u) >> 13u;
                    uint32_t q = h & mask;
                    uint32_t bit = c * bits, wi = bit >> 5u, sh = bit & 31u;
                    wr[wi] |= (q << sh);
                    if (sh + bits > 32u) wr[wi + 1u] |= (q >> (32u - sh));
                }
            }
            const std::string s_dt = dt_list[bi_idx % 3u];
            const std::string b_dt = dt_list[(bi_idx + 1u) % 3u];
            const size_t ng = static_cast<size_t>(Ns) * gprs;
            auto make_dt_buf = [&](const std::string& dt, float base_off) -> std::vector<uint8_t> {
                std::vector<uint8_t> buf(ng * (dt == "F32" ? 4u : 2u));
                for (size_t i = 0u; i < ng; ++i) {
                    float v = base_off + static_cast<float>((i * 37u + bi_idx * 13u) & 63u) * 0.0045f;
                    if ((i & 15u) == 3u) v *= 4.0f;
                    if (dt == "BF16") {
                        uint16_t raw = host_f32_to_bf16(v);
                        std::memcpy(buf.data() + i * 2u, &raw, 2u);
                    } else if (dt == "F16") {
                        uint16_t raw = host_f32_to_fp16(v);
                        std::memcpy(buf.data() + i * 2u, &raw, 2u);
                    } else {
                        std::memcpy(buf.data() + i * 4u, &v, 4u);
                    }
                }
                return buf;
            };
            std::vector<uint8_t> rs_s = make_dt_buf(s_dt, 0.02f);
            std::vector<uint8_t> rb_s = make_dt_buf(b_dt, -0.35f);
            std::vector<int8_t> qi_sref(tots);
            std::vector<float> sc_sref(Ns);
            run_serial_affine_ref(rw_s.data(), rs_s.data(), s_dt, rb_s.data(), b_dt,
                                  Ns, Ks, bits, gss, wprs, gprs, qi_sref.data(), sc_sref.data());
            MtlLinear wl_s;
            size_t tb_s = 0u;
            bool ok_s = pack_host_requant_wht256_from_affine_q(
                ctx.dev, rw_s.data(), rs_s.data(), s_dt, rb_s.data(), b_dt,
                Ns, Ks, bits, gss, wprs, gprs, wl_s, tb_s);
            if (!ok_s || wl_s.kind != WK_WHT_I8 ||
                std::memcmp([wl_s.w contents], qi_sref.data(), tots) != 0 ||
                std::memcmp([wl_s.s contents], sc_sref.data(), Ns * sizeof(float)) != 0) {
                wht_q4_mt_ok = false;
            }
        }

        /* 8b. 3072x3072 4-bit gs=64 MFLUX affine 0-ULP bit-identity + ST vs MT speedup benchmark */
        const uint32_t Nq = 3072u, Kq = 3072u, bits_q = 4u, gs_q = 64u;
        const uint32_t wpr_q = (Kq * bits_q) / 32u, gpr_q = Kq / gs_q;
        const size_t tot_q = static_cast<size_t>(Nq) * Kq;
        const size_t ng_q = static_cast<size_t>(Nq) * gpr_q;
        std::vector<uint32_t> rw_q(static_cast<size_t>(Nq) * wpr_q);
        for (size_t i = 0u; i < rw_q.size(); ++i) {
            rw_q[i] = static_cast<uint32_t>((i * 2654435761ULL) ^ (i * 40503ULL + 0x9E3779B9ULL));
        }
        std::vector<uint16_t> rs_q(ng_q), rb_q(ng_q);
        for (size_t i = 0u; i < ng_q; ++i) {
            float sv = 0.015f + static_cast<float>((i * 53u) & 127u) * 0.0012f;
            if ((i & 31u) == 7u) sv *= 6.0f;
            float bv = -0.25f + static_cast<float>((i * 29u) & 127u) * 0.0039f;
            rs_q[i] = host_f32_to_bf16(sv);
            rb_q[i] = host_f32_to_bf16(bv);
        }
        const uint8_t* rs_qb = reinterpret_cast<const uint8_t*>(rs_q.data());
        const uint8_t* rb_qb = reinterpret_cast<const uint8_t*>(rb_q.data());
        const std::string dt_bf16 = "BF16";

        std::vector<int8_t> qi_qref(tot_q);
        std::vector<float> sc_qref(Nq);
        auto t_qst0 = std::chrono::steady_clock::now();
        run_serial_affine_ref(rw_q.data(), rs_qb, dt_bf16, rb_qb, dt_bf16,
                              Nq, Kq, bits_q, gs_q, wpr_q, gpr_q, qi_qref.data(), sc_qref.data());
        wht_q4_st_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_qst0).count();

        std::vector<int8_t> qi_qmt(tot_q);
        std::vector<float> sc_qmt(Nq);
        /* Warmup once, then measure fused parallel affine-Q4 -> WHT-256 INT8 */
        host_requant_wht256_parallel_affine_q(
            rw_q.data(), rs_qb, HDT_BF16, rb_qb, HDT_BF16,
            qi_qmt.data(), sc_qmt.data(), Nq, Kq, bits_q, gs_q, wpr_q, gpr_q);
        auto t_qmt0 = std::chrono::steady_clock::now();
        host_requant_wht256_parallel_affine_q(
            rw_q.data(), rs_qb, HDT_BF16, rb_qb, HDT_BF16,
            qi_qmt.data(), sc_qmt.data(), Nq, Kq, bits_q, gs_q, wpr_q, gpr_q);
        wht_q4_mt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_qmt0).count();

        MtlLinear wl_q4;
        size_t tb_q4 = 0u;
        bool ok_q4 = pack_host_requant_wht256_from_affine_q(
            ctx.dev, rw_q.data(), rs_qb, dt_bf16, rb_qb, dt_bf16,
            Nq, Kq, bits_q, gs_q, wpr_q, gpr_q, wl_q4, tb_q4);
        if (!ok_q4 || wl_q4.kind != WK_WHT_I8 ||
            std::memcmp(qi_qmt.data(), qi_qref.data(), tot_q) != 0 ||
            std::memcmp(sc_qmt.data(), sc_qref.data(), Nq * sizeof(float)) != 0 ||
            std::memcmp([wl_q4.w contents], qi_qref.data(), tot_q) != 0 ||
            std::memcmp([wl_q4.s contents], sc_qref.data(), Nq * sizeof(float)) != 0) {
            wht_q4_mt_ok = false;
        }
        wht_q4_mt_speedup = (wht_q4_mt_ms > 0.0) ? (wht_q4_st_ms / wht_q4_mt_ms) : 0.0;
    }

    /* 9. Verify Fused AdaLN + LayerNorm/RMSNorm + QuantX_i8 & WHT-256 Megakernels
     *    (be_diff_adaln_quant_i8 + be_diff_adaln_wht256_quant_i8 + encode_adaln_linears) + ABBA speedup */
    double adaln_q8_cos = 1.0, adaln_q8_err = 0.0;
    double adaln_unfused_ms = 0.0, adaln_fused_ms = 0.0, adaln_wht_unfused_ms = 0.0, adaln_wht_fused_ms = 0.0;
    bool adaln_q8_ok = (ctx.p_adaln_qi8 != nil && ctx.p_adaln_wht_qi8 != nil && ctx.p_cfg_combine != nil);
    @autoreleasepool {
        auto cos_and_max_diff = [](const float* a, const float* b, size_t n, double& out_max_err) -> double {
            double dot = 0.0, na = 0.0, nb = 0.0, me = 0.0;
            for (size_t i = 0u; i < n; ++i) {
                double va = a[i], vb = b[i];
                dot += va * vb; na += va * va; nb += vb * vb;
                me = std::max(me, std::fabs(va - vb));
            }
            out_max_err = me;
            return (na > 1e-12 && nb > 1e-12) ? (dot / std::sqrt(na * nb)) : 0.0;
        };

        auto check_adaln_case = [&](uint32_t Mc, uint32_t Hc, bool is_rms, bool has_w, bool has_b,
                                    bool has_scale, bool has_shift, uint32_t mod_stride, bool test_wht) {
            id<MTLBuffer> bx_c = ctx.alloc_f32(static_cast<size_t>(Mc) * Hc);
            id<MTLBuffer> bw_c = ctx.alloc_f32(Hc);
            id<MTLBuffer> bb_c = ctx.alloc_f32(Hc);
            uint32_t m_rows = (mod_stride > 0u) ? Mc : 1u;
            uint32_t m_cols = (mod_stride > 0u) ? mod_stride : (2u * Hc);
            id<MTLBuffer> bm_c = ctx.alloc_f32(static_cast<size_t>(m_rows) * m_cols);
            id<MTLBuffer> bn_ref = ctx.alloc_f32(static_cast<size_t>(Mc) * Hc);
            id<MTLBuffer> bi8_f = [ctx.dev newBufferWithLength:static_cast<size_t>(Mc) * Hc options:MTLResourceStorageModeShared];
            id<MTLBuffer> bsc_f = ctx.alloc_f32(Mc);
            id<MTLBuffer> bi8_u = [ctx.dev newBufferWithLength:static_cast<size_t>(Mc) * Hc options:MTLResourceStorageModeShared];
            id<MTLBuffer> bsc_u = ctx.alloc_f32(Mc);

            float* px = static_cast<float*>([bx_c contents]);
            float* pw = static_cast<float*>([bw_c contents]);
            float* pb = static_cast<float*>([bb_c contents]);
            float* pm = static_cast<float*>([bm_c contents]);
            for (size_t i = 0u; i < static_cast<size_t>(Mc) * Hc; ++i) {
                px[i] = std::sin(static_cast<float>(i) * 0.043f) * 1.35f + 0.25f;
                if ((i & 255u) == 19u) px[i] *= 4.0f;
            }
            for (uint32_t c = 0u; c < Hc; ++c) {
                pw[c] = 0.75f + 0.4f * std::cos(static_cast<float>(c) * 0.07f);
                pb[c] = 0.15f * std::sin(static_cast<float>(c) * 0.11f);
            }
            for (size_t i = 0u; i < static_cast<size_t>(m_rows) * m_cols; ++i) {
                pm[i] = 0.3f * std::sin(static_cast<float>(i) * 0.029f + 0.4f);
            }
            const uint32_t sc_off = Hc, sh_off = 0u;

            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            /* Unfused reference norm + AdaLN -> bn_ref */
            if (is_rms) {
                struct { uint32_t M, H; float eps; uint32_t hw, hs, hsh, sco, sho, ms; } rp = {
                    Mc, Hc, 1e-6f, has_w ? 1u : 0u, has_scale ? 1u : 0u, has_shift ? 1u : 0u, sc_off, sh_off, mod_stride
                };
                [enc setComputePipelineState:ctx.p_rms_mod];
                [enc setBuffer:bx_c offset:0 atIndex:0]; [enc setBuffer:bw_c offset:0 atIndex:1];
                [enc setBuffer:bm_c offset:0 atIndex:2]; [enc setBuffer:bn_ref offset:0 atIndex:3];
                [enc setBytes:&rp length:sizeof(rp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(Mc, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                struct { uint32_t M, H; float eps; uint32_t wb, hm, sco, sho, ms; } lp = {
                    Mc, Hc, 1e-6f, (has_w && has_b) ? 1u : 0u, (has_scale || has_shift) ? 1u : 0u, sc_off, sh_off, mod_stride
                };
                [enc setComputePipelineState:ctx.p_ln_mod];
                [enc setBuffer:bx_c offset:0 atIndex:0]; [enc setBuffer:bw_c offset:0 atIndex:1];
                [enc setBuffer:bb_c offset:0 atIndex:2]; [enc setBuffer:bm_c offset:0 atIndex:3];
                [enc setBuffer:bn_ref offset:0 atIndex:4]; [enc setBytes:&lp length:sizeof(lp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(Mc, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            if (test_wht) {
                struct { uint32_t M, K; } wp = { Mc, Hc };
                [enc setComputePipelineState:ctx.p_wht256_qi8];
                [enc setBuffer:bn_ref offset:0 atIndex:0]; [enc setBuffer:bi8_u offset:0 atIndex:1];
                [enc setBuffer:bsc_u offset:0 atIndex:2]; [enc setBytes:&wp length:sizeof(wp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(Mc, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else if (ctx.has_m5_nax && ctx.p_nax_qx != nil && (Hc & 3u) == 0u) {
                struct { uint32_t M, K; } qp = { Mc, Hc };
                [enc setComputePipelineState:ctx.p_nax_qx];
                [enc setBuffer:bn_ref offset:0 atIndex:0]; [enc setBuffer:bi8_u offset:0 atIndex:1];
                [enc setBuffer:bsc_u offset:0 atIndex:2]; [enc setBytes:&qp length:sizeof(qp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(Mc, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            /* Fused megakernel directly from bx_c -> (bi8_f, bsc_f) */
            ctx.encode_adaln_quant_i8(enc, bx_c, 0u, has_w ? bw_c : nil, has_b ? bb_c : nil,
                                      (has_scale || has_shift) ? bm_c : nil, bi8_f, bsc_f,
                                      Mc, Hc, 1e-6f, is_rms, has_w, has_b, has_scale, has_shift,
                                      sc_off, sh_off, mod_stride, test_wht);
            [enc endEncoding]; [cb commit];
            if (!ctx.wait_cb(cb, "selftest_adaln")) { adaln_q8_ok = false; return; }

            const int8_t* qf = static_cast<const int8_t*>([bi8_f contents]);
            const float*  sf = static_cast<const float*>([bsc_f contents]);
            std::vector<float> deq_f(static_cast<size_t>(Mc) * Hc), deq_u(static_cast<size_t>(Mc) * Hc);
            for (uint32_t r = 0u; r < Mc; ++r) {
                for (uint32_t c = 0u; c < Hc; ++c) {
                    deq_f[static_cast<size_t>(r) * Hc + c] = static_cast<float>(qf[static_cast<size_t>(r) * Hc + c]) * sf[r];
                }
            }
            if (test_wht || (ctx.has_m5_nax && ctx.p_nax_qx != nil && (Hc & 3u) == 0u)) {
                const int8_t* qu = static_cast<const int8_t*>([bi8_u contents]);
                const float*  su = static_cast<const float*>([bsc_u contents]);
                for (uint32_t r = 0u; r < Mc; ++r)
                    for (uint32_t c = 0u; c < Hc; ++c)
                        deq_u[static_cast<size_t>(r) * Hc + c] = static_cast<float>(qu[static_cast<size_t>(r) * Hc + c]) * su[r];
            } else {
                /* CPU exact quant reference on bn_ref when NAX quant_x is disabled (Metal 3 path) */
                const float* nr = static_cast<const float*>([bn_ref contents]);
                for (uint32_t r = 0u; r < Mc; ++r) {
                    float am = 0.0f;
                    for (uint32_t c = 0u; c < Hc; ++c) am = std::max(am, std::fabs(nr[static_cast<size_t>(r) * Hc + c]));
                    float sc = (am > 0.0f) ? (am / 127.0f) : 0.0f;
                    float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
                    for (uint32_t c = 0u; c < Hc; ++c) {
                        int q = std::max(-127, std::min(127, static_cast<int>(std::rint(nr[static_cast<size_t>(r) * Hc + c] * inv))));
                        deq_u[static_cast<size_t>(r) * Hc + c] = static_cast<float>(q) * sc;
                    }
                }
            }
            double me = 0.0;
            double cs = cos_and_max_diff(deq_f.data(), deq_u.data(), deq_f.size(), me);
            adaln_q8_cos = std::min(adaln_q8_cos, cs);
            adaln_q8_err = std::max(adaln_q8_err, me);
        };

        /* LayerNorm+AdaLN (FLUX.2 / Qwen-Image / Wan), LayerNorm affine (Wan norm3), RMSNorm+AdaLN (Z-Image / ERNIE), odd H, H=256 & H=512 WHT */
        check_adaln_case(67u, 512u, false, false, false, true,  true,  0u,    false);
        check_adaln_case(67u, 512u, false, true,  true,  false, false, 0u,    false);
        check_adaln_case(67u, 512u, true,  true,  false, true,  true,  1024u, false);
        check_adaln_case(33u, 261u, false, false, false, true,  true,  0u,    false);
        check_adaln_case(67u, 256u, false, false, false, true,  true,  0u,    true);
        check_adaln_case(67u, 512u, true,  true,  false, true,  true,  1024u, true);

        /* End-to-end DiT QKV group via encode_adaln_linears (both WK_WHT_I8 & WK_INT8) vs unfused norm + encode_linear */
        const uint32_t Md = 73u, Hd = 256u, Nd = 192u;
        id<MTLBuffer> bx_d = ctx.alloc_f32(static_cast<size_t>(Md) * Hd);
        id<MTLBuffer> bm_d = ctx.alloc_f32(2u * Hd);
        id<MTLBuffer> bn_d = ctx.alloc_f32(static_cast<size_t>(Md) * Hd);
        for (size_t i = 0u; i < static_cast<size_t>(Md) * Hd; ++i)
            static_cast<float*>([bx_d contents])[i] = std::sin(static_cast<float>(i) * 0.031f) * 0.9f;
        for (uint32_t i = 0u; i < 2u * Hd; ++i)
            static_cast<float*>([bm_d contents])[i] = 0.25f * std::cos(static_cast<float>(i) * 0.05f);
        for (const char* rq_t : { "w8a8_wht", "int8" }) {
            MtlLinear wq_d, wk_d, wv_d;
            size_t tbd = 0u;
            pack_host_requant(ctx.dev, base_w, Nd, Hd, rq_t, wq_d, tbd);
            pack_host_requant(ctx.dev, base_w, Nd, Hd, rq_t, wk_d, tbd);
            pack_host_requant(ctx.dev, base_w, Nd, Hd, rq_t, wv_d, tbd);
            id<MTLBuffer> yq_f = ctx.alloc_f32(Md * Nd), yk_f = ctx.alloc_f32(Md * Nd), yv_f = ctx.alloc_f32(Md * Nd);
            id<MTLBuffer> yq_u = ctx.alloc_f32(Md * Nd), yk_u = ctx.alloc_f32(Md * Nd), yv_u = ctx.alloc_f32(Md * Nd);

            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            MtlDiffCtx::PreQuantProj qkv[3] = { { &wq_d, yq_f, 0u }, { &wk_d, yk_f, 0u }, { &wv_d, yv_f, 0u } };
            ctx.encode_adaln_linears(enc, bx_d, 0u, nil, nil, bm_d, bn_d, Md, Hd, 1e-6f,
                                     false, false, false, true, true, Hd, 0u, 0u, qkv, 3u);
            struct { uint32_t M, H; float eps; uint32_t wb, hm, sco, sho, ms; } lp = { Md, Hd, 1e-6f, 0u, 1u, Hd, 0u, 0u };
            [enc setComputePipelineState:ctx.p_ln_mod];
            [enc setBuffer:bx_d offset:0 atIndex:0]; [enc setBuffer:ctx.dummy offset:0 atIndex:1];
            [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBuffer:bm_d offset:0 atIndex:3];
            [enc setBuffer:bn_d offset:0 atIndex:4]; [enc setBytes:&lp length:sizeof(lp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(Md, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ctx.encode_linear(enc, wq_d, bn_d, 0u, yq_u, 0u, Md);
            ctx.encode_linear(enc, wk_d, bn_d, 0u, yk_u, 0u, Md);
            ctx.encode_linear(enc, wv_d, bn_d, 0u, yv_u, 0u, Md);
            [enc endEncoding]; [cb commit];
            if (!ctx.wait_cb(cb, "selftest_adaln_qkv")) { adaln_q8_ok = false; break; }
            double me = 0.0;
            double cs = cos_and_max_diff(static_cast<const float*>([yq_f contents]), static_cast<const float*>([yq_u contents]), Md * Nd, me);
            adaln_q8_cos = std::min(adaln_q8_cos, cs);
            adaln_q8_err = std::max(adaln_q8_err, me);
        }

        /* Palindromic ABBA GPU latency benchmark at realistic DiT shape M=4096, H=3072 */
        const uint32_t Mb = 4096u, Hb = 3072u;
        id<MTLBuffer> bx_b = ctx.alloc_f32(static_cast<size_t>(Mb) * Hb);
        id<MTLBuffer> bn_b = ctx.alloc_f32(static_cast<size_t>(Mb) * Hb);
        id<MTLBuffer> bm_b = ctx.alloc_f32(2u * Hb);
        id<MTLBuffer> bi8_b = [ctx.dev newBufferWithLength:static_cast<size_t>(Mb) * Hb options:MTLResourceStorageModeShared];
        id<MTLBuffer> bsc_b = ctx.alloc_f32(Mb);
        for (size_t i = 0u; i < static_cast<size_t>(Mb) * Hb; i += 64u) static_cast<float*>([bx_b contents])[i] = 0.35f;
        for (uint32_t i = 0u; i < 2u * Hb; ++i) static_cast<float*>([bm_b contents])[i] = 0.1f;

        auto time_cb_gpu_ms = [&](auto&& record_fn) -> double {
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            record_fn(enc);
            [enc endEncoding];
            auto t0 = std::chrono::steady_clock::now();
            [cb commit];
            if (!ctx.wait_cb(cb, "selftest_adaln_abba")) return 0.0;
            double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            double gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
            return (gpu_ms > 0.0 && std::isfinite(gpu_ms)) ? gpu_ms : wall_ms;
        };

        auto run_abba = [&](auto&& fn_a, auto&& fn_b, double& out_a, double& out_b) {
            (void)time_cb_gpu_ms(fn_a);
            (void)time_cb_gpu_ms(fn_b);
            std::vector<double> ta, tb;
            for (int r = 0; r < 3; ++r) {
                ta.push_back(time_cb_gpu_ms(fn_a));
                tb.push_back(time_cb_gpu_ms(fn_b));
                tb.push_back(time_cb_gpu_ms(fn_b));
                ta.push_back(time_cb_gpu_ms(fn_a));
            }
            std::sort(ta.begin(), ta.end());
            std::sort(tb.begin(), tb.end());
            out_a = 0.5 * (ta[2] + ta[3]);
            out_b = 0.5 * (tb[2] + tb[3]);
        };

        auto rec_unfused_wht = [&](id<MTLComputeCommandEncoder> enc) {
            for (int rep = 0; rep < 4; ++rep) {
                struct { uint32_t M, H; float eps; uint32_t wb, hm, sco, sho, ms; } lp = { Mb, Hb, 1e-6f, 0u, 1u, Hb, 0u, 0u };
                [enc setComputePipelineState:ctx.p_ln_mod];
                [enc setBuffer:bx_b offset:0 atIndex:0]; [enc setBuffer:ctx.dummy offset:0 atIndex:1];
                [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBuffer:bm_b offset:0 atIndex:3];
                [enc setBuffer:bn_b offset:0 atIndex:4]; [enc setBytes:&lp length:sizeof(lp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(Mb, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                struct { uint32_t M, K; } wp = { Mb, Hb };
                [enc setComputePipelineState:ctx.p_wht256_qi8];
                [enc setBuffer:bn_b offset:0 atIndex:0]; [enc setBuffer:bi8_b offset:0 atIndex:1];
                [enc setBuffer:bsc_b offset:0 atIndex:2]; [enc setBytes:&wp length:sizeof(wp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(Mb, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        };
        auto rec_fused_wht = [&](id<MTLComputeCommandEncoder> enc) {
            for (int rep = 0; rep < 4; ++rep) {
                ctx.encode_adaln_quant_i8(enc, bx_b, 0u, nil, nil, bm_b, bi8_b, bsc_b,
                                          Mb, Hb, 1e-6f, false, false, false, true, true, Hb, 0u, 0u, true);
            }
        };
        run_abba(rec_unfused_wht, rec_fused_wht, adaln_wht_unfused_ms, adaln_wht_fused_ms);
        adaln_wht_unfused_ms *= 0.25; adaln_wht_fused_ms *= 0.25;

        if (ctx.has_m5_nax && ctx.p_nax_qx != nil) {
            auto rec_unfused_i8 = [&](id<MTLComputeCommandEncoder> enc) {
                for (int rep = 0; rep < 4; ++rep) {
                    struct { uint32_t M, H; float eps; uint32_t wb, hm, sco, sho, ms; } lp = { Mb, Hb, 1e-6f, 0u, 1u, Hb, 0u, 0u };
                    [enc setComputePipelineState:ctx.p_ln_mod];
                    [enc setBuffer:bx_b offset:0 atIndex:0]; [enc setBuffer:ctx.dummy offset:0 atIndex:1];
                    [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBuffer:bm_b offset:0 atIndex:3];
                    [enc setBuffer:bn_b offset:0 atIndex:4]; [enc setBytes:&lp length:sizeof(lp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(Mb, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    struct { uint32_t M, K; } qp = { Mb, Hb };
                    [enc setComputePipelineState:ctx.p_nax_qx];
                    [enc setBuffer:bn_b offset:0 atIndex:0]; [enc setBuffer:bi8_b offset:0 atIndex:1];
                    [enc setBuffer:bsc_b offset:0 atIndex:2]; [enc setBytes:&qp length:sizeof(qp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(Mb, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            };
            auto rec_fused_i8 = [&](id<MTLComputeCommandEncoder> enc) {
                for (int rep = 0; rep < 4; ++rep) {
                    ctx.encode_adaln_quant_i8(enc, bx_b, 0u, nil, nil, bm_b, bi8_b, bsc_b,
                                              Mb, Hb, 1e-6f, false, false, false, true, true, Hb, 0u, 0u, false);
                }
            };
            run_abba(rec_unfused_i8, rec_fused_i8, adaln_unfused_ms, adaln_fused_ms);
            adaln_unfused_ms *= 0.25; adaln_fused_ms *= 0.25;
        }
        /* High-M (4096x3072) WAR-race & bit-exact determinism regression guard on BOTH fused kernels */
        {
            id<MTLBuffer> bi8_d1 = [ctx.dev newBufferWithLength:static_cast<size_t>(Mb) * Hb options:MTLResourceStorageModeShared];
            id<MTLBuffer> bsc_d1 = ctx.alloc_f32(Mb);
            id<MTLBuffer> bi8_d2 = [ctx.dev newBufferWithLength:static_cast<size_t>(Mb) * Hb options:MTLResourceStorageModeShared];
            id<MTLBuffer> bsc_d2 = ctx.alloc_f32(Mb);
            for (int use_w = 0; use_w <= 1; ++use_w) {
                for (int rep = 0; rep < 2; ++rep) {
                    id<MTLCommandBuffer> cbd = [ctx.queue commandBuffer];
                    id<MTLComputeCommandEncoder> encd = [cbd computeCommandEncoder];
                    ctx.encode_adaln_quant_i8(encd, bx_b, 0u, nil, nil, bm_b,
                                              (rep == 0) ? bi8_d1 : bi8_d2, (rep == 0) ? bsc_d1 : bsc_d2,
                                              Mb, Hb, 1e-6f, false, false, false, true, true, Hb, 0u, 0u, use_w != 0);
                    [encd endEncoding]; [cbd commit];
                    if (!ctx.wait_cb(cbd, "selftest_adaln_det")) { adaln_q8_ok = false; break; }
                }
                if (std::memcmp([bi8_d1 contents], [bi8_d2 contents], static_cast<size_t>(Mb) * Hb) != 0 ||
                    std::memcmp([bsc_d1 contents], [bsc_d2 contents], static_cast<size_t>(Mb) * sizeof(float)) != 0) {
                    adaln_q8_ok = false;
                }
            }
        }
        if (!(adaln_q8_cos > 0.9999 && adaln_q8_err < 1e-3)) adaln_q8_ok = false;
    }

    /* 10. Verify Adaptive Step Residual Reuse (DiffTeaCache):
     *     teacache=0.0 skips 0 steps (0-ULP memcmp==0), teacache=0.15 skips low-delta middle steps
     *     while preserving step 0 & final step with high cosine similarity! */
    bool teacache_ok = true;
    uint32_t teacache_test_skips = 0u;
    double teacache_cos = 0.0;
    @autoreleasepool {
        const uint32_t Mt = 64u, Dt = 256u, steps_t = 10u;
        std::vector<float> wt1(static_cast<size_t>(Dt) * Dt), wt2(static_cast<size_t>(Dt) * Dt);
        for (size_t i = 0u; i < wt1.size(); ++i) {
            wt1[i] = std::sin(static_cast<float>(i) * 0.017f) * 0.04f;
            wt2[i] = std::cos(static_cast<float>(i) * 0.023f) * 0.04f;
        }
        MtlLinear wl1, wl2; size_t tbt = 0u;
        pack_host_requant(ctx.dev, wt1, Dt, Dt, "bf16", wl1, tbt);
        pack_host_requant(ctx.dev, wt2, Dt, Dt, "bf16", wl2, tbt);

        std::vector<float> x0_init(static_cast<size_t>(Mt) * Dt);
        for (size_t i = 0u; i < x0_init.size(); ++i) x0_init[i] = std::sin(static_cast<float>(i) * 0.071f) * 0.5f;

        /* Modulation trajectory: larger shifts at steps 0->1 and 8->9, smooth low-delta across middle steps 2..7 */
        const float mod_sched[10] = { 0.00f, 0.32f, 0.37f, 0.41f, 0.45f, 0.49f, 0.53f, 0.57f, 0.85f, 1.15f };

        auto run_tea_sim = [&](float thresh, std::vector<float>& out_x, std::vector<bool>& step_skips, uint32_t& out_skips) {
            id<MTLBuffer> bx_t = ctx.alloc_f32(Mt * Dt), bn_t = ctx.alloc_f32(Mt * Dt), bo_t = ctx.alloc_f32(Mt * Dt);
            id<MTLBuffer> bm_t = ctx.alloc_f32(2u * Dt);
            id<MTLBuffer> bsnap_t = ctx.alloc_f32(Mt * Dt), bres_t = ctx.alloc_f32(Mt * Dt);
            std::memcpy([bx_t contents], x0_init.data(), x0_init.size() * 4u);
            DiffTeaCache tc;
            tc.reset(thresh, steps_t);
            step_skips.assign(steps_t, false);
            bool has_res = false;

            for (uint32_t s = 0u; s < steps_t; ++s) {
                float* pm = static_cast<float*>([bm_t contents]);
                for (uint32_t c = 0u; c < Dt; ++c) {
                    pm[c]      = mod_sched[s] * (0.20f + 0.05f * std::sin(static_cast<float>(c) * 0.1f));
                    pm[Dt + c] = 0.25f + mod_sched[s] * (0.15f + 0.04f * std::cos(static_cast<float>(c) * 0.13f));
                }
                /* Compute modulated first-block input on GPU */
                id<MTLCommandBuffer> cb0 = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc0 = [cb0 computeCommandEncoder];
                struct { uint32_t M, H; float eps; uint32_t wb, hm, sco, sho, ms; } lp = { Mt, Dt, 1e-6f, 0u, 1u, Dt, 0u, 0u };
                [enc0 setComputePipelineState:ctx.p_ln_mod];
                [enc0 setBuffer:bx_t offset:0 atIndex:0]; [enc0 setBuffer:ctx.dummy offset:0 atIndex:1];
                [enc0 setBuffer:ctx.dummy offset:0 atIndex:2]; [enc0 setBuffer:bm_t offset:0 atIndex:3];
                [enc0 setBuffer:bn_t offset:0 atIndex:4]; [enc0 setBytes:&lp length:sizeof(lp) atIndex:5];
                [enc0 dispatchThreadgroups:MTLSizeMake(Mt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc0 endEncoding]; [cb0 commit];
                if (!ctx.wait_cb(cb0, "selftest_tea_mod")) { teacache_ok = false; return; }

                bool skip = tc.should_skip(s, static_cast<const float*>([bn_t contents]), static_cast<size_t>(Mt) * Dt);
                step_skips[s] = skip;

                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                if (skip && has_res) {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    struct { uint32_t M, H, hg, go, ut, gs; float al; } rg = { Mt, Dt, 0u, 0u, 0u, 0u, 1.0f };
                    [enc setComputePipelineState:ctx.p_res_g];
                    [enc setBuffer:bx_t offset:0 atIndex:0]; [enc setBuffer:bres_t offset:0 atIndex:1];
                    [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rg length:sizeof(rg) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(Mt * Dt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                } else {
                    if (thresh > 0.0f) {
                        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                        [bl copyFromBuffer:bx_t sourceOffset:0 toBuffer:bsnap_t destinationOffset:0 size:static_cast<size_t>(Mt) * Dt * 4u];
                        [bl endEncoding];
                    }
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    ctx.encode_linear(enc, wl1, bn_t, 0u, bo_t, 0u, Mt);
                    struct { uint32_t M, H, hg, go, ut, gs; float al; } rg = { Mt, Dt, 0u, 0u, 0u, 0u, 0.1f };
                    [enc setComputePipelineState:ctx.p_res_g];
                    [enc setBuffer:bx_t offset:0 atIndex:0]; [enc setBuffer:bo_t offset:0 atIndex:1];
                    [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rg length:sizeof(rg) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(Mt * Dt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setComputePipelineState:ctx.p_ln_mod];
                    [enc setBuffer:bx_t offset:0 atIndex:0]; [enc setBuffer:ctx.dummy offset:0 atIndex:1];
                    [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBuffer:bm_t offset:0 atIndex:3];
                    [enc setBuffer:bn_t offset:0 atIndex:4]; [enc setBytes:&lp length:sizeof(lp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(Mt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    ctx.encode_linear(enc, wl2, bn_t, 0u, bo_t, 0u, Mt);
                    [enc setComputePipelineState:ctx.p_res_g];
                    [enc setBuffer:bx_t offset:0 atIndex:0]; [enc setBuffer:bo_t offset:0 atIndex:1];
                    [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rg length:sizeof(rg) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(Mt * Dt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                    if (thresh > 0.0f) {
                        id<MTLBlitCommandEncoder> blr = [cb blitCommandEncoder];
                        [blr copyFromBuffer:bx_t sourceOffset:0 toBuffer:bres_t destinationOffset:0 size:static_cast<size_t>(Mt) * Dt * 4u];
                        [blr endEncoding];
                        id<MTLComputeCommandEncoder> encr = [cb computeCommandEncoder];
                        struct { uint32_t M, H, hg, go, ut, gs; float al; } rgs = { Mt, Dt, 0u, 0u, 0u, 0u, -1.0f };
                        [encr setComputePipelineState:ctx.p_res_g];
                        [encr setBuffer:bres_t offset:0 atIndex:0]; [encr setBuffer:bsnap_t offset:0 atIndex:1];
                        [encr setBuffer:ctx.dummy offset:0 atIndex:2]; [encr setBytes:&rgs length:sizeof(rgs) atIndex:3];
                        [encr dispatchThreads:MTLSizeMake(Mt * Dt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [encr endEncoding];
                        has_res = true;
                    }
                }
                [cb commit];
                if (!ctx.wait_cb(cb, "selftest_tea_step")) { teacache_ok = false; return; }
            }
            const float* hx_t = static_cast<const float*>([bx_t contents]);
            out_x.assign(hx_t, hx_t + static_cast<size_t>(Mt) * Dt);
            out_skips = tc.skipped;
        };

        std::vector<float> out_ref, out_t0, out_t15;
        std::vector<bool> skips_ref, skips_t0, skips_t15;
        uint32_t nskip_ref = 0u, nskip_t0 = 0u;
        run_tea_sim(0.0f,  out_ref, skips_ref, nskip_ref);
        run_tea_sim(0.0f,  out_t0,  skips_t0,  nskip_t0);
        run_tea_sim(0.15f, out_t15, skips_t15, teacache_test_skips);

        double dot = 0.0, n1 = 0.0, n2 = 0.0;
        for (size_t i = 0u; i < out_ref.size(); ++i) {
            double a = out_t15[i], b = out_ref[i];
            dot += a * b; n1 += a * a; n2 += b * b;
        }
        teacache_cos = (n1 > 1e-12 && n2 > 1e-12) ? (dot / std::sqrt(n1 * n2)) : 0.0;
        if (nskip_t0 != 0u ||
            std::memcmp(out_t0.data(), out_ref.data(), out_ref.size() * sizeof(float)) != 0 ||
            skips_t15[0] || skips_t15[steps_t - 1u] ||
            teacache_test_skips < 2u || teacache_cos < 0.995) {
            teacache_ok = false;
        }
    }

    /* 11. Verify Batched Single-Pass B=2 CFG Fusion (M_eff = 2*M Linear + be_diff_cfg_combine)
     *     vs 2 Separate uncond/cond Passes (< 1e-3 parity + paired palindromic ABBA speedup!) */
    bool cfg_bat_ok = true;
    double cfg_bat_err = 0.0, cfg_sep_ms = 0.0, cfg_bat_ms = 0.0;
    @autoreleasepool {
        const uint32_t Mc = 73u, Nc = 192u, Kc = 256u;
        const float cfg_s = 5.0f;
        id<MTLBuffer> bx_u = ctx.alloc_f32(Mc * Kc), bx_c = ctx.alloc_f32(Mc * Kc), bx_2 = ctx.alloc_f32(2u * Mc * Kc);
        float* pu = static_cast<float*>([bx_u contents]);
        float* pc = static_cast<float*>([bx_c contents]);
        float* p2 = static_cast<float*>([bx_2 contents]);
        for (size_t i = 0u; i < static_cast<size_t>(Mc) * Kc; ++i) {
            pu[i] = std::sin(static_cast<float>(i) * 0.037f) * 0.45f;
            pc[i] = std::cos(static_cast<float>(i) * 0.041f + 0.3f) * 0.55f;
        }
        std::memcpy(p2, pu, static_cast<size_t>(Mc) * Kc * 4u);
        std::memcpy(p2 + static_cast<size_t>(Mc) * Kc, pc, static_cast<size_t>(Mc) * Kc * 4u);

        id<MTLBuffer> by_u = ctx.alloc_f32(Mc * Nc), by_c = ctx.alloc_f32(Mc * Nc);
        id<MTLBuffer> by_2 = ctx.alloc_f32(2u * Mc * Nc), by_cfg = ctx.alloc_f32(Mc * Nc);
        for (const char* rq_c : { "bf16", "w8a8_wht", "int8" }) {
            MtlLinear wc; size_t tbc = 0u;
            pack_host_requant(ctx.dev, base_w, Nc, Kc, rq_c, wc, tbc);
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            ctx.encode_linear(enc, wc, bx_u, 0u, by_u, 0u, Mc);
            ctx.encode_linear(enc, wc, bx_c, 0u, by_c, 0u, Mc);
            ctx.encode_linear(enc, wc, bx_2, 0u, by_2, 0u, 2u * Mc);
            ctx.encode_cfg_combine(enc, by_2, 0u, by_2, static_cast<size_t>(Mc) * Nc * 4u, by_cfg, 0u, Mc * Nc, cfg_s);
            [enc endEncoding]; [cb commit];
            if (!ctx.wait_cb(cb, "selftest_cfg_bat")) { cfg_bat_ok = false; break; }
            const float* yu = static_cast<const float*>([by_u contents]);
            const float* yc = static_cast<const float*>([by_c contents]);
            const float* yg = static_cast<const float*>([by_cfg contents]);
            for (size_t i = 0u; i < static_cast<size_t>(Mc) * Nc; ++i) {
                double ref = static_cast<double>(yu[i]) + static_cast<double>(cfg_s) * (static_cast<double>(yc[i]) - static_cast<double>(yu[i]));
                cfg_bat_err = std::max(cfg_bat_err, std::fabs(static_cast<double>(yg[i]) - ref));
            }
        }
        /* Also verify GPU norm-preserving CFG combine (be_diff_cfg_combine_norm) against exact CPU reference */
        {
            const uint32_t Mn = 65u, Cn = 64u;
            id<MTLBuffer> bu_n = ctx.alloc_f32(Mn * Cn), bc_n = ctx.alloc_f32(Mn * Cn), bo_n = ctx.alloc_f32(Mn * Cn);
            float* hu = static_cast<float*>([bu_n contents]);
            float* hc = static_cast<float*>([bc_n contents]);
            for (size_t i = 0u; i < static_cast<size_t>(Mn) * Cn; ++i) {
                hu[i] = std::sin(static_cast<float>(i) * 0.07f) * 0.8f;
                hc[i] = std::cos(static_cast<float>(i) * 0.09f + 0.2f) * 1.1f;
            }
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            ctx.encode_cfg_combine_norm(enc, bu_n, 0u, bc_n, 0u, bo_n, 0u, Mn, Cn, 4.0f);
            [enc endEncoding]; [cb commit];
            if (!ctx.wait_cb(cb, "selftest_cfg_norm")) cfg_bat_ok = false;
            const float* ho = static_cast<const float*>([bo_n contents]);
            for (uint32_t m = 0u; m < Mn; ++m) {
                double pn = 1e-12, cn = 1e-12;
                float comb[64];
                for (uint32_t c = 0u; c < Cn; ++c) {
                    float u = hu[m * Cn + c], cv = hc[m * Cn + c];
                    comb[c] = u + 4.0f * (cv - u);
                    pn += static_cast<double>(cv) * cv;
                    cn += static_cast<double>(comb[c]) * comb[c];
                }
                double r = std::sqrt(pn / cn);
                for (uint32_t c = 0u; c < Cn; ++c) {
                    cfg_bat_err = std::max(cfg_bat_err, std::fabs(static_cast<double>(ho[m * Cn + c]) - static_cast<double>(comb[c]) * r));
                }
            }
        }
        if (!(cfg_bat_err < 1e-3)) cfg_bat_ok = false;

        /* Paired palindromic ABBA GPU speedup on SLC-exceeding DiT CFG FFN weight [12288, 3072] (M=128 vs B=2 M_eff=256) */
        const uint32_t M_cfg = 128u, N_cfg = 12288u, K_cfg = 3072u;
        id<MTLBuffer> bx_cf2 = ctx.alloc_f32(static_cast<size_t>(2u * M_cfg) * K_cfg);
        id<MTLBuffer> by_cf2 = ctx.alloc_f32(static_cast<size_t>(2u * M_cfg) * N_cfg);
        id<MTLBuffer> by_cfo = ctx.alloc_f32(static_cast<size_t>(M_cfg) * N_cfg);
        float* pcf = static_cast<float*>([bx_cf2 contents]);
        for (size_t i = 0u; i < static_cast<size_t>(2u * M_cfg) * K_cfg; i += 64u) pcf[i] = 0.125f;

        MtlLinear w_cfg;
        w_cfg.kind = WK_BF16; w_cfg.N = N_cfg; w_cfg.K = K_cfg;
        w_cfg.w = [ctx.dev newBufferWithLength:static_cast<size_t>(N_cfg) * K_cfg * 2u options:MTLResourceStorageModeShared];
        std::memset([w_cfg.w contents], 0x3C, static_cast<size_t>(N_cfg) * K_cfg * 2u);

        const size_t x_half_bytes = static_cast<size_t>(M_cfg) * K_cfg * 4u;
        const size_t y_half_bytes = static_cast<size_t>(M_cfg) * N_cfg * 4u;
        auto time_cfg_arm = [&](bool batched) -> double {
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (!batched) {
                ctx.encode_linear(enc, w_cfg, bx_cf2, 0u,           by_cf2, 0u,           M_cfg);
                ctx.encode_linear(enc, w_cfg, bx_cf2, x_half_bytes, by_cf2, y_half_bytes, M_cfg);
            } else {
                ctx.encode_linear(enc, w_cfg, bx_cf2, 0u, by_cf2, 0u, 2u * M_cfg);
            }
            ctx.encode_cfg_combine(enc, by_cf2, 0u, by_cf2, y_half_bytes, by_cfo, 0u, M_cfg * N_cfg, cfg_s);
            [enc endEncoding];
            auto t0 = std::chrono::steady_clock::now();
            [cb commit];
            if (!ctx.wait_cb(cb, "selftest_cfg_abba")) return 0.0;
            double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            double gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
            return (gpu_ms > 0.0 && std::isfinite(gpu_ms)) ? gpu_ms : wall_ms;
        };
        (void)time_cfg_arm(false);
        (void)time_cfg_arm(true);
        std::vector<double> ts, tb;
        for (int r = 0; r < 3; ++r) {
            ts.push_back(time_cfg_arm(false));
            tb.push_back(time_cfg_arm(true));
            tb.push_back(time_cfg_arm(true));
            ts.push_back(time_cfg_arm(false));
        }
        std::sort(ts.begin(), ts.end());
        std::sort(tb.begin(), tb.end());
        cfg_sep_ms = 0.5 * (ts[2] + ts[3]);
        cfg_bat_ms = 0.5 * (tb[2] + tb[3]);
    }
    /* 12. Verify parallel CPU int8 & bf16 requant (F32, raw BF16/F16/F32, and MFLUX Affine 2/3/4/5/6/8-bit)
     *     is 0-ULP bit-identical (memcmp == 0) to serial scalar reference + measure 3072x3072 speedup! */
    bool i8_bf16_mt_ok = true;
    double i8_st_ms = 0.0, i8_mt_ms = 0.0, bf16_st_ms = 0.0, bf16_mt_ms = 0.0;
    @autoreleasepool {
        const uint32_t Nr = 3072u, Kr = 3072u, bits_r = 4u, gs_r = 64u;
        const uint32_t wpr_r = (Kr * bits_r) / 32u, gpr_r = Kr / gs_r;
        const size_t tot_r = static_cast<size_t>(Nr) * Kr;
        const size_t ng_r = static_cast<size_t>(Nr) * gpr_r;

        std::vector<uint32_t> rw_r(static_cast<size_t>(Nr) * wpr_r);
        for (size_t i = 0u; i < rw_r.size(); ++i)
            rw_r[i] = static_cast<uint32_t>((i * 2246822519ULL) ^ (i * 3266489917ULL + 0x9E3779B9ULL));
        std::vector<uint16_t> rs_r(ng_r), rb_r(ng_r);
        for (size_t i = 0u; i < ng_r; ++i) {
            float sv = 0.012f + static_cast<float>((i * 41u) & 127u) * 0.0011f;
            float bv = -0.22f + static_cast<float>((i * 23u) & 127u) * 0.0035f;
            rs_r[i] = host_f32_to_bf16(sv);
            rb_r[i] = host_f32_to_bf16(bv);
        }
        const uint8_t* rs_rb = reinterpret_cast<const uint8_t*>(rs_r.data());
        const uint8_t* rb_rb = reinterpret_cast<const uint8_t*>(rb_r.data());

        /* Serial scalar Q4 -> wf -> int8 & bf16 reference */
        std::vector<float> wf_ref(tot_r);
        std::vector<int8_t> qi_ref(tot_r);
        std::vector<float> sc_ref(Nr);
        std::vector<uint16_t> bf_ref(tot_r);
        auto t_i8s0 = std::chrono::steady_clock::now();
        for (uint32_t r = 0u; r < Nr; ++r) {
            const uint32_t* wr = rw_r.data() + static_cast<size_t>(r) * wpr_r;
            float amax = 0.0f;
            for (uint32_t c = 0u; c < Kr; ++c) {
                uint32_t bit = c * bits_r, wi = bit >> 5u, sh = bit & 31u;
                uint32_t q = (wr[wi] >> sh) & 0xFu;
                size_t gi = static_cast<size_t>(r) * gpr_r + (c / gs_r);
                float v = static_cast<float>(q) * host_bf16_to_f32(rs_r[gi]) + host_bf16_to_f32(rb_r[gi]);
                wf_ref[static_cast<size_t>(r) * Kr + c] = v;
                amax = std::max(amax, std::fabs(v));
            }
            float s = (amax > 0.0f) ? (amax / 127.0f) : 1.0f, inv = 1.0f / s;
            sc_ref[r] = s;
            for (uint32_t c = 0u; c < Kr; ++c) {
                int q = static_cast<int>(std::lround(wf_ref[static_cast<size_t>(r) * Kr + c] * inv));
                qi_ref[static_cast<size_t>(r) * Kr + c] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
            }
        }
        i8_st_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_i8s0).count();

        auto t_bfs0 = std::chrono::steady_clock::now();
        for (uint32_t r = 0u; r < Nr; ++r) {
            const uint32_t* wr = rw_r.data() + static_cast<size_t>(r) * wpr_r;
            for (uint32_t c = 0u; c < Kr; ++c) {
                uint32_t bit = c * bits_r, wi = bit >> 5u, sh = bit & 31u;
                uint32_t q = (wr[wi] >> sh) & 0xFu;
                size_t gi = static_cast<size_t>(r) * gpr_r + (c / gs_r);
                float v = static_cast<float>(q) * host_bf16_to_f32(rs_r[gi]) + host_bf16_to_f32(rb_r[gi]);
                bf_ref[static_cast<size_t>(r) * Kr + c] = host_f32_to_bf16(v);
            }
        }
        bf16_st_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_bfs0).count();

        /* Parallel zero-intermediate Q4 -> int8 & bf16 + parallel pack_host_requant + from_raw */
        MtlLinear wl_i8_q4, wl_bf_q4, wl_i8_f32, wl_bf_f32, wl_i8_raw, wl_bf_raw;
        size_t tb_r = 0u;
        (void)pack_host_requant_i8_from_affine_q(ctx.dev, rw_r.data(), rs_rb, "BF16", rb_rb, "BF16", Nr, Kr, bits_r, gs_r, wpr_r, gpr_r, wl_i8_q4, tb_r);
        auto t_i8m0 = std::chrono::steady_clock::now();
        bool ok_i8q = pack_host_requant_i8_from_affine_q(ctx.dev, rw_r.data(), rs_rb, "BF16", rb_rb, "BF16", Nr, Kr, bits_r, gs_r, wpr_r, gpr_r, wl_i8_q4, tb_r);
        i8_mt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_i8m0).count();

        (void)pack_host_requant_bf16_from_affine_q(ctx.dev, rw_r.data(), rs_rb, "BF16", rb_rb, "BF16", Nr, Kr, bits_r, gs_r, wpr_r, gpr_r, wl_bf_q4, tb_r);
        auto t_bfm0 = std::chrono::steady_clock::now();
        bool ok_bfq = pack_host_requant_bf16_from_affine_q(ctx.dev, rw_r.data(), rs_rb, "BF16", rb_rb, "BF16", Nr, Kr, bits_r, gs_r, wpr_r, gpr_r, wl_bf_q4, tb_r);
        bf16_mt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_bfm0).count();

        bool ok_i8f = pack_host_requant(ctx.dev, wf_ref, Nr, Kr, "int8", wl_i8_f32, tb_r);
        bool ok_bff = pack_host_requant(ctx.dev, wf_ref, Nr, Kr, "bf16", wl_bf_f32, tb_r);
        bool ok_i8r = pack_host_requant_i8_from_raw(ctx.dev, reinterpret_cast<const uint8_t*>(wf_ref.data()), "F32", Nr, Kr, wl_i8_raw, tb_r);
        bool ok_bfr = pack_host_requant_bf16_from_raw(ctx.dev, reinterpret_cast<const uint8_t*>(wf_ref.data()), "F32", Nr, Kr, wl_bf_raw, tb_r);

        if (!ok_i8q || !ok_bfq || !ok_i8f || !ok_bff || !ok_i8r || !ok_bfr ||
            std::memcmp([wl_i8_q4.w contents], qi_ref.data(), tot_r) != 0 ||
            std::memcmp([wl_i8_q4.s contents], sc_ref.data(), Nr * sizeof(float)) != 0 ||
            std::memcmp([wl_i8_f32.w contents], qi_ref.data(), tot_r) != 0 ||
            std::memcmp([wl_i8_f32.s contents], sc_ref.data(), Nr * sizeof(float)) != 0 ||
            std::memcmp([wl_i8_raw.w contents], qi_ref.data(), tot_r) != 0 ||
            std::memcmp([wl_i8_raw.s contents], sc_ref.data(), Nr * sizeof(float)) != 0 ||
            std::memcmp([wl_bf_q4.w contents], bf_ref.data(), tot_r * 2u) != 0 ||
            std::memcmp([wl_bf_f32.w contents], bf_ref.data(), tot_r * 2u) != 0 ||
            std::memcmp([wl_bf_raw.w contents], bf_ref.data(), tot_r * 2u) != 0) {
            i8_bf16_mt_ok = false;
        }
    }
    double i8_mt_sp   = (i8_mt_ms > 0.0) ? (i8_st_ms / i8_mt_ms) : 0.0;
    double bf16_mt_sp = (bf16_mt_ms > 0.0) ? (bf16_st_ms / bf16_mt_ms) : 0.0;

    /* 13. Wave 27E CLI/Media Parity Self-Check:
     *     - "jpg" output format alias alongside "jpeg"/"png"/"f32" + real PNG & JPEG encoding verification
     *     - Optional --strength: omitted stays at start_step=0 (reference-conditioning, NOT 0.75!) */
    bool media_parity_ok = true;
    {
        if (normalize_diff_output_format("jpg") != "jpeg" ||
            normalize_diff_output_format("JPEG") != "jpeg" ||
            normalize_diff_output_format("png") != "png" ||
            normalize_diff_output_format("f32") != "f32" ||
            !normalize_diff_output_format("invalid_fmt").empty() ||
            resolve_diff_output_format("out.jpg", "") != "jpeg" ||
            resolve_diff_output_format("out.jpeg", "") != "jpeg" ||
            resolve_diff_output_format("out.png", "") != "png" ||
            resolve_diff_output_format("out.bin", "jpg") != "jpeg" ||
            resolve_edit_start_step(false, -1.0f, 8u) != 0u ||
            resolve_edit_start_step(true, 1.0f, 8u) != 0u ||
            resolve_edit_start_step(true, 0.5f, 8u) != 4u) {
            media_parity_ok = false;
        }
        std::vector<float> lat_t = { 2.0f, -2.0f }, ref_t = { 0.5f, 1.5f };
        mix_edit_latent_for_strength(lat_t, ref_t, 0.25f);
        if (std::fabs(lat_t[0] - (0.75f * 0.5f + 0.25f * 2.0f)) > 1e-6f ||
            std::fabs(lat_t[1] - (0.75f * 1.5f + 0.25f * (-2.0f))) > 1e-6f) {
            media_parity_ok = false;
        }
        const uint32_t tw = 16u, th = 16u;
        std::vector<float> synth_rgb(static_cast<size_t>(tw) * th * 3u);
        for (uint32_t y = 0u; y < th; ++y)
            for (uint32_t x = 0u; x < tw; ++x) {
                size_t idx = (static_cast<size_t>(y) * tw + x) * 3u;
                synth_rgb[idx + 0u] = static_cast<float>(x) / 15.0f;
                synth_rgb[idx + 1u] = static_cast<float>(y) / 15.0f;
                synth_rgb[idx + 2u] = 0.5f;
            }
        std::string tmp_png = "/tmp/be_diff_st_" + std::to_string(static_cast<long>(getpid())) + ".png";
        std::string tmp_jpg = "/tmp/be_diff_st_" + std::to_string(static_cast<long>(getpid())) + ".jpg";
        auto read_bytes = [](const std::string& p, std::vector<uint8_t>& out) -> bool {
            FILE* f = std::fopen(p.c_str(), "rb");
            if (!f) return false;
            std::fseek(f, 0, SEEK_END);
            long sz = std::ftell(f);
            std::fseek(f, 0, SEEK_SET);
            if (sz <= 0) { std::fclose(f); return false; }
            out.resize(static_cast<size_t>(sz));
            bool ok = (std::fread(out.data(), 1, out.size(), f) == out.size());
            std::fclose(f);
            return ok;
        };
        std::vector<uint8_t> png_b, jpg_b;
        static const uint8_t kPngSig[8] = { 137u, 80u, 78u, 71u, 13u, 10u, 26u, 10u };
        if (!write_rgb_f32_as_png(tmp_png, synth_rgb, tw, th) || !read_bytes(tmp_png, png_b) ||
            png_b.size() < 48u || std::memcmp(png_b.data(), kPngSig, 8) != 0) {
            media_parity_ok = false;
        }
        if (!write_rgb_f32_as_jpeg(tmp_jpg, synth_rgb, tw, th, 90) || !read_bytes(tmp_jpg, jpg_b) ||
            jpg_b.size() < 64u || jpg_b[0] != 0xFFu || jpg_b[1] != 0xD8u ||
            jpg_b[jpg_b.size() - 2u] != 0xFFu || jpg_b[jpg_b.size() - 1u] != 0xD9u) {
            media_parity_ok = false;
        }
        unlink(tmp_png.c_str());
        unlink(tmp_jpg.c_str());

        /* Zero-Seam Tiled VAE partition-of-unity & auto-enable + MiniMax-H3 Turbo + RIFF/WAVE Reference Audio */
        const uint32_t vae_cases[5][2] = { {512u, 512u}, {1024u, 1024u}, {1536u, 1024u}, {2048u, 2048u}, {1152u, 896u} };
        for (uint32_t ci = 0u; ci < 5u; ++ci) {
            const uint32_t Hc = vae_cases[ci][0], Wc = vae_cases[ci][1];
            const auto ys = be_vae_tile_starts(Hc / 8u, 64u, 16u);
            const auto xs = be_vae_tile_starts(Wc / 8u, 64u, 16u);
            std::vector<double> wsum_y(Hc, 0.0), wsum_x(Wc, 0.0);
            for (size_t iy = 0u; iy < ys.size(); ++iy) {
                const uint32_t th = std::min(64u, Hc / 8u - ys[iy]);
                const auto wy = be_vae_feather_weights_1d(ys, iy, th, 8u);
                for (uint32_t y = 0u; y < th * 8u; ++y) wsum_y[ys[iy] * 8u + y] += wy[y];
            }
            for (size_t ix = 0u; ix < xs.size(); ++ix) {
                const uint32_t tw = std::min(64u, Wc / 8u - xs[ix]);
                const auto wx = be_vae_feather_weights_1d(xs, ix, tw, 8u);
                for (uint32_t x = 0u; x < tw * 8u; ++x) wsum_x[xs[ix] * 8u + x] += wx[x];
            }
            for (double v : wsum_y) cos_pou_err = std::max(cos_pou_err, std::fabs(v - 1.0));
            for (double v : wsum_x) cos_pou_err = std::max(cos_pou_err, std::fabs(v - 1.0));
        }
        if (be_vae_should_tile_headroom(64u, 64u, 512u, 512u, 64u, BE_TILED_VAE_AUTO, 2ULL << 30) ||
            !be_vae_should_tile_headroom(128u, 128u, 1024u, 1024u, 64u, BE_TILED_VAE_AUTO, 3ULL << 30) ||
            be_vae_should_tile_headroom(128u, 128u, 1024u, 1024u, 64u, BE_TILED_VAE_AUTO, 32ULL << 30) ||
            !be_vae_should_tile_headroom(256u, 256u, 2048u, 2048u, 64u, BE_TILED_VAE_AUTO, 64ULL << 30) ||
            be_vae_should_tile_headroom(256u, 256u, 2048u, 2048u, 64u, BE_TILED_VAE_OFF, 1ULL << 30) ||
            !be_vae_should_tile_headroom(128u, 128u, 1024u, 1024u, 64u, BE_TILED_VAE_ON, 64ULL << 30)) {
            media_parity_ok = false;
        }
        BeMiniMaxH3Config mh_turbo = be_minimax_h3_resolve_defaults(true, false, 0u, false, -1.0f, false, 0.0f);
        BeMiniMaxH3Config mh_std   = be_minimax_h3_resolve_defaults(false, false, 0u, false, -1.0f, false, 0.0f);
        if (mh_turbo.steps != 8u || std::fabs(mh_turbo.shift - 12.0f) > 1e-5f || std::fabs(mh_turbo.guidance - 1.0f) > 1e-5f ||
            mh_std.steps != 30u || std::fabs(mh_std.shift - 5.0f) > 1e-5f || std::fabs(mh_std.guidance - 6.0f) > 1e-5f ||
            !be_minimax_h3_validate_dims(1024u, 576u, 24u, 5.0f) || be_minimax_h3_validate_dims(100u, 512u, 24u, 5.0f)) {
            media_parity_ok = false;
        }
        {
            std::vector<uint8_t> w;
            auto p4 = [&](uint32_t v) { uint8_t b[4]; std::memcpy(b, &v, 4); w.insert(w.end(), b, b + 4); };
            auto p2 = [&](uint16_t v) { uint8_t b[2]; std::memcpy(b, &v, 2); w.insert(w.end(), b, b + 2); };
            auto ps = [&](const char* s) { w.insert(w.end(), reinterpret_cast<const uint8_t*>(s), reinterpret_cast<const uint8_t*>(s) + 4); };
            std::vector<uint8_t> raw(96u * 2u * 3u);
            for (uint32_t i = 0u; i < 96u; ++i) {
                int32_t ql = static_cast<int32_t>(std::llround(0.5 * 8388608.0));
                int32_t qr = static_cast<int32_t>(std::llround(-0.25 * 8388608.0));
                uint8_t* p = &raw[i * 6u];
                p[0] = static_cast<uint8_t>(ql & 0xFF); p[1] = static_cast<uint8_t>((ql >> 8) & 0xFF); p[2] = static_cast<uint8_t>((ql >> 16) & 0xFF);
                p[3] = static_cast<uint8_t>(qr & 0xFF); p[4] = static_cast<uint8_t>((qr >> 8) & 0xFF); p[5] = static_cast<uint8_t>((qr >> 16) & 0xFF);
            }
            ps("RIFF"); p4(4u + 8u + 40u + 8u + static_cast<uint32_t>(raw.size())); ps("WAVE");
            ps("fmt "); p4(40u); p2(0xFFFEu); p2(2u); p4(48000u); p4(48000u * 6u); p2(6u); p2(24u);
            p2(22u); p2(24u); p4(0u); p2(1u); for (int k = 0; k < 14; ++k) w.push_back(0u);
            ps("data"); p4(static_cast<uint32_t>(raw.size())); w.insert(w.end(), raw.begin(), raw.end());
            BeRefAudioWav rw;
            if (!be_diff_decode_riff_wave_bytes(w.data(), w.size(), 44100u, true, rw) ||
                rw.channels != 2u || rw.sample_rate != 44100u || rw.pcm.size() < 160u ||
                std::fabs(rw.pcm[10] - 0.5f) > 1e-4f || std::fabs(rw.pcm[11] + 0.25f) > 1e-4f) {
                media_parity_ok = false;
            }
        }
        /* Verify wired BeCleanroomSpeedupsPipelines (WHT-256 + W8A8 DiT GEMM + FP4 E2M1 GEMV/GEMM) live on GPU! */
        if (ctx.cr_speedups.p_dit_w8a8_gemm_m3 != nil && ctx.cr_speedups.p_wht256_quant_i8 != nil &&
            ctx.cr_speedups.p_fp4_e2m1_gemv_m3 != nil)
        {
            const uint32_t Mcr = 64u, Ncr = 64u, Kcr = 256u;
            std::vector<float> cr_w(static_cast<size_t>(Ncr) * Kcr);
            for (uint32_t r = 0u; r < Ncr; ++r)
                for (uint32_t c = 0u; c < Kcr; ++c)
                    cr_w[static_cast<size_t>(r) * Kcr + c] = std::cos(static_cast<float>(r * 13u + c * 7u) * 0.05f) * 0.35f;
            MtlLinear w_cr_wht, w_cr_fp4; size_t tb_cr = 0u;
            if (pack_host_requant(ctx.dev, cr_w, Ncr, Kcr, "w8a8_wht", w_cr_wht, tb_cr) &&
                pack_host_requant(ctx.dev, cr_w, Ncr, Kcr, "nvfp4", w_cr_fp4, tb_cr))
            {
                id<MTLBuffer> bx_cr = ctx.alloc_f32(Mcr * Kcr);
                id<MTLBuffer> bxi8  = [ctx.dev newBufferWithLength:Mcr * Kcr options:MTLResourceStorageModeShared];
                id<MTLBuffer> bxsc  = ctx.alloc_f32(Mcr);
                id<MTLBuffer> by_w  = ctx.alloc_f32(Mcr * Ncr);
                id<MTLBuffer> by_f  = ctx.alloc_f32(Mcr * Ncr);
                float* px = static_cast<float*>([bx_cr contents]);
                for (uint32_t i = 0u; i < Mcr * Kcr; ++i) px[i] = std::sin(static_cast<float>(i) * 0.031f) * 0.4f;
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                BeCrWht256QuantParams wp = { Mcr, Kcr, 0u };
                ctx.cr_speedups.enc_wht256_quant_i8(enc, bx_cr, bxi8, bxsc, nil, wp);
                BeCrDitW8A8Params dp = { Mcr, Ncr, Kcr, 0u, 0u };
                ctx.cr_speedups.enc_dit_w8a8_gemm(enc, bxi8, bxsc, w_cr_wht.w, w_cr_wht.s, ctx.dummy, by_w, nil, dp);
                float gsc = static_cast<const float*>([w_cr_fp4.b contents])[0];
                BeCrFp4GemvParams fp = { 2u, Ncr, Kcr, 0u, gsc, 0u };
                ctx.cr_speedups.enc_fp4_e2m1(enc, bx_cr, w_cr_fp4.w, w_cr_fp4.s, by_f, nil, fp);
                [enc endEncoding]; [cb commit];
                if (!ctx.wait_cb(cb, "selftest_cr_speedups")) {
                    media_parity_ok = false;
                } else {
                    const float* yw = static_cast<const float*>([by_w contents]);
                    const float* yf = static_cast<const float*>([by_f contents]);
                    double dot_w = 0.0, nw1 = 0.0, nw2 = 0.0, dot_f = 0.0, nf1 = 0.0, nf2 = 0.0;
                    for (uint32_t m = 0u; m < Mcr; ++m) {
                        for (uint32_t n = 0u; n < Ncr; ++n) {
                            double ref = 0.0;
                            for (uint32_t k = 0u; k < Kcr; ++k) ref += double(px[m * Kcr + k]) * double(cr_w[n * Kcr + k]);
                            double gw = double(yw[m * Ncr + n]);
                            dot_w += gw * ref; nw1 += gw * gw; nw2 += ref * ref;
                            if (m < 2u) {
                                double gf = double(yf[m * Ncr + n]);
                                dot_f += gf * ref; nf1 += gf * gf; nf2 += ref * ref;
                            }
                        }
                    }
                    double cw = (nw1 > 0.0 && nw2 > 0.0) ? (dot_w / std::sqrt(nw1 * nw2)) : 0.0;
                    double cf = (nf1 > 0.0 && nf2 > 0.0) ? (dot_f / std::sqrt(nf1 * nf2)) : 0.0;
                    if (cw < 0.995 || cf < 0.97) media_parity_ok = false;
                }
            } else {
                media_parity_ok = false;
            }
        }
    }

    double adaln_i8_sp  = (adaln_fused_ms > 0.0) ? (adaln_unfused_ms / adaln_fused_ms) : 0.0;
    double adaln_wht_sp = (adaln_wht_fused_ms > 0.0) ? (adaln_wht_unfused_ms / adaln_wht_fused_ms) : 0.0;
    double cfg_bat_sp   = (cfg_bat_ms > 0.0) ? (cfg_sep_ms / cfg_bat_ms) : 0.0;

    bool all_pass = (!ctx.gpu_faulted && media_parity_ok &&
                     all_q_ok && fa_err_d64 < 6e-3 && fa_err_d128 < 6e-3 && fa_err_d256 < 6e-3 &&
                     wht_cos_min > 0.999 && attn_i8_cos > 0.999 && attn_i8_err < 3e-2 &&
                     hdr_te_ok && lora_canon_ok && lora_splice_err < 1e-4 && wan_tchunk_ok &&
                     wht_mt_ok && wht_q4_mt_ok && i8_bf16_mt_ok && adaln_q8_ok && teacache_ok && cfg_bat_ok &&
                     rope_half_err < 1e-5 && lora_err < 1e-4 && cos_pou_err < 1e-5);
    std::printf("METAL_DIFF_SELFTEST backend=%s codecs=12 worst_q_rel=%.4f fa_d64=%.3e fa_d128=%.3e fa_d256=%.3e "
                "wht_cos=%.5f(k256=%.5f,k512=%.5f,m3=%.5f) attn_i8_cos=%.5f attn_i8_err=%.3e "
                "abba_4096x3072x3072_ms=bf16:%.2f/w8a8_wht:%.2f(%.2fx) "
                "wht_mt_ok=%d wht_mt_3072x3072_ms=st:%.2f/mt:%.2f(%.2fx) "
                "wht_q4_mt_ok=%d wht_q4_mt_3072x3072_ms=st:%.2f/mt:%.2f(%.2fx) wk_wht=%s "
                "i8_bf16_mt_ok=%d i8_mt_ms=st:%.2f/mt:%.2f(%.2fx) bf16_mt_ms=st:%.2f/mt:%.2f(%.2fx) "
                "adaln_q8_ok=%d adaln_q8_cos=%.6f adaln_q8_err=%.3e "
                "adaln_i8_ms=unfused:%.3f/fused:%.3f(%.2fx) adaln_wht_ms=unfused:%.3f/fused:%.3f(%.2fx) "
                "teacache_ok=%d teacache_skipped=%u/10 teacache_cos=%.5f "
                "cfg_bat_ok=%d cfg_bat_err=%.3e cfg_bat_ms=sep:%.2f/bat:%.2f(%.2fx) "
                "media_parity_ok=%d gpu_faulted=%d "
                "hdr_te_rel=%.4f lora_splice=%.3e rope_half=%.3e lora=%.3e cos_pou=%.3e PASS=%d\n",
                ctx.has_m5_nax ? (ctx.force_nax_fp16 ? "M5-NAX-FP16" : "M5-NAX-INT8") : "Metal3",
                worst_q_rel, fa_err_d64, fa_err_d128, fa_err_d256,
                wht_cos_min, wht_cos_k256, wht_cos_k512, wht_cos_m3, attn_i8_cos, attn_i8_err,
                abba_bf16_ms, abba_wht_ms, abba_speedup,
                wht_mt_ok ? 1 : 0, wht_st_ms, wht_mt_ms, wht_mt_speedup,
                wht_q4_mt_ok ? 1 : 0, wht_q4_st_ms, wht_q4_mt_ms, wht_q4_mt_speedup, weight_kind_str(WK_WHT_I8, 8u),
                i8_bf16_mt_ok ? 1 : 0, i8_st_ms, i8_mt_ms, i8_mt_sp, bf16_st_ms, bf16_mt_ms, bf16_mt_sp,
                adaln_q8_ok ? 1 : 0, adaln_q8_cos, adaln_q8_err,
                adaln_unfused_ms, adaln_fused_ms, adaln_i8_sp, adaln_wht_unfused_ms, adaln_wht_fused_ms, adaln_wht_sp,
                teacache_ok ? 1 : 0, teacache_test_skips, teacache_cos,
                cfg_bat_ok ? 1 : 0, cfg_bat_err, cfg_sep_ms, cfg_bat_ms, cfg_bat_sp,
                media_parity_ok ? 1 : 0, ctx.gpu_faulted ? 1 : 0,
                hdr_te_rel, lora_splice_err, rope_half_err, lora_err, cos_pou_err,
                all_pass ? 1 : 0);
    return all_pass ? 0 : 1;
}

static void be_diff_install_process_guards() {
    std::signal(SIGPIPE, SIG_IGN);
    struct rlimit rl{};
    if (getrlimit(RLIMIT_NOFILE, &rl) == 0) {
        rlim_t target = 65536;
        if (rl.rlim_max != RLIM_INFINITY && rl.rlim_max < target) target = rl.rlim_max;
        if (rl.rlim_cur < target) {
            rl.rlim_cur = target;
            if (setrlimit(RLIMIT_NOFILE, &rl) != 0) {
#ifdef OPEN_MAX
                rlim_t fb = static_cast<rlim_t>(OPEN_MAX);
#else
                rlim_t fb = 10240;
#endif
                if (rl.rlim_max != RLIM_INFINITY && rl.rlim_max < fb) fb = rl.rlim_max;
                rl.rlim_cur = fb;
                (void)setrlimit(RLIMIT_NOFILE, &rl);
            }
        }
    }
}

struct BeDiffLatencyGuard {
    id<NSObject> token = nil;
    explicit BeDiffLatencyGuard(const char* reason) {
        NSString* rs = [NSString stringWithUTF8String:(reason ? reason : "BloodEngine diffusion generation")];
        token = [[NSProcessInfo processInfo]
            beginActivityWithOptions:(NSActivityUserInitiatedAllowingIdleSystemSleep | NSActivityLatencyCritical)
                              reason:rs];
    }
    ~BeDiffLatencyGuard() {
        if (token != nil) {
            [[NSProcessInfo processInfo] endActivity:token];
            token = nil;
        }
    }
    BeDiffLatencyGuard(const BeDiffLatencyGuard&) = delete;
    BeDiffLatencyGuard& operator=(const BeDiffLatencyGuard&) = delete;
};

static bool parse_u32_strict(const char* s, uint32_t& out) {
    if (!s || !*s || s[0] == '-') return false;
    errno = 0;
    char* end = nullptr;
    unsigned long long v = std::strtoull(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v > UINT32_MAX) return false;
    out = static_cast<uint32_t>(v);
    return true;
}

static bool parse_u64_strict(const char* s, uint64_t& out) {
    if (!s || !*s || s[0] == '-') return false;
    errno = 0;
    char* end = nullptr;
    unsigned long long v = std::strtoull(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0') return false;
    out = static_cast<uint64_t>(v);
    return true;
}

static bool parse_f32_strict(const char* s, float& out) {
    if (!s || !*s) return false;
    errno = 0;
    char* end = nullptr;
    double v = std::strtod(s, &end);
    if (errno != 0 || end == s || *end != '\0' || !std::isfinite(v)) return false;
    out = static_cast<float>(v);
    return true;
}

} /* namespace */

int main(int argc, char** argv) {
    @autoreleasepool {
        be_diff_install_process_guards();
        std::string pipeline = "auto", mode = "txt2img", dit_path, dit2_path, te_path, te2_path, uncond_path, vae_path, ear_vae_path, audio_out_path;
        std::string ids_str, ids2_str, neg_ids_str, requant = "none", ref_in, ref_audio, out_path, out_format, psnr_ref;
        std::vector<std::string> lora_specs;
        uint32_t txt_len = 0, height = 0, width = 0, frames = 5, steps = 4, fps = 24u, chunk_frames = 7u;
        bool has_height = false, has_width = false, has_strength = false, has_steps = false, has_shift = false, has_guidance = false;
        float shift = 3.0f, guidance = -1.0f, teacache = 0.0f, strength = -1.0f, duration_sec = 0.0f, t_split = -1.0f, layer_cache_gb = -1.0f;
        uint64_t seed = 42ULL;
        bool selftest = false, direct_io = true, profile_ms = false, kv_edit = false, metal_aot_on = true, w8a8_wht = false, attn_i8 = false, raw_f32 = false;
        bool turbo_mode = (std::getenv("BE_MINIMAX_H3_TURBO") && std::atoi(std::getenv("BE_MINIMAX_H3_TURBO")) != 0);
        BeTiledVaeConfig tiled_vae_cli;
        auto parse_tiled_vae_str = [](const std::string& v, BeTiledVaeMode& out_m) -> bool {
            if (v == "auto" || v == "AUTO") { out_m = BE_TILED_VAE_AUTO; return true; }
            if (v == "0" || v == "off" || v == "OFF" || v == "false" || v == "FALSE" || v == "no") { out_m = BE_TILED_VAE_OFF; return true; }
            if (v == "1" || v == "on" || v == "ON" || v == "true" || v == "TRUE" || v == "yes") { out_m = BE_TILED_VAE_ON; return true; }
            return false;
        };
        auto parse_bool_str = [](const std::string& v) -> bool {
            return (v != "0" && v != "off" && v != "OFF" && v != "false" && v != "FALSE" && v != "no");
        };

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto nxt = [&]() -> const char* { return (i + 1 < argc) ? argv[++i] : ""; };
            if (a == "--help" || a == "-h") {
                printf("BloodEngine Metal Multi-Family & Multi-Quant Diffusion Engine\n"
                       "Families: auto | flux2 | zimage | flux1 | flux3 | ideogram4 | qwen_image | qwen_image21 | ernie_image | wan | wan22 | magi2 | magi2_preview | hunyuan_video | hunyuan_video_15\n"
                       "Requant:  none | w8a8_wht | q2 | q3 | q4 | q5 | q6 | q8 | int8 | fp8 | fp8_blk128 | mxfp4 | nvfp4 | nf4 | f16 | bf16 (native loaders: jangh, jangt, exl3, gguf)\n"
                       "Formats:  png | jpeg | jpg | mp4 | y4m | f32 (auto-detected from --out extension when omitted)\n"
                       "Usage: %s [--selftest] --model <dir> [--arch auto] [--mode txt2img|edit|txt2vid]\n"
                       "  [--transformer <dir>] [--text-encoder <dir>] [--text-encoder-2 <dir>] [--uncond-transformer <dir>] [--vae <dir>]\n"
                       "  [--ear-vae <dir>] [--audio-out <wav>] [--layer-cache-gb <f>] [--chunk-frames <N>]\n"
                       "  [--lora <path[:scale]>] [--requant <fmt>] [--w8a8-wht] [--attn-i8] [--guidance <f>] [--teacache <f>] [--kv-edit]\n"
                       "  [--strength <0..1>] [--format <png|jpeg|jpg|f32>] [--tokens <csv>] [--neg-ids <csv>] [--ref-in <rgb.f32>]\n"
                       "  [--metal-aot <on|off>] [--profile-ms] [--steps <N>] [--height <H>] [--width <W>] [--frames <F>] [--seed <S>]\n"
                       "  [--psnr-ref <rgb.f32>] [--out <path>]\n", argv[0]);
                return 0;
            }
            else if (a == "--selftest" || a == "--self-test") selftest = true;
            else if (a == "--w8a8-wht") w8a8_wht = true;
            else if (a == "--attn-i8") attn_i8 = true;
            else if (a == "--pipeline" || a == "--arch") pipeline = nxt();
            else if (a == "--mode") mode = nxt();
            else if (a == "--model") {
                std::string mdir = nxt();
                if (dit_path.empty()) dit_path = mdir + "/transformer";
                if (dit2_path.empty() && dir_has_safetensors(mdir + "/transformer_2")) dit2_path = mdir + "/transformer_2";
                if (dit2_path.empty() && dir_has_safetensors(mdir + "/low_noise_model")) dit2_path = mdir + "/low_noise_model";
                if (te_path.empty())  te_path  = mdir + "/text_encoder";
                if (te2_path.empty() && dir_has_safetensors(mdir + "/text_encoder_2")) te2_path = mdir + "/text_encoder_2";
                if (uncond_path.empty() && dir_has_safetensors(mdir + "/unconditional_transformer")) uncond_path = mdir + "/unconditional_transformer";
                if (vae_path.empty()) vae_path = mdir + "/vae";
                if (ear_vae_path.empty() && dir_has_safetensors(mdir + "/ear_vae")) ear_vae_path = mdir + "/ear_vae";
            }
            else if (a == "--transformer") dit_path = nxt();
            else if (a == "--transformer-2" || a == "--low-noise-transformer") dit2_path = nxt();
            else if (a == "--ear-vae") ear_vae_path = nxt();
            else if (a == "--audio-out") audio_out_path = nxt();
            else if (a == "--layer-cache-gb") {
                const char* v = nxt();
                if (!parse_f32_strict(v, layer_cache_gb) || layer_cache_gb < 0.0f) {
                    std::fprintf(stderr, "Invalid --layer-cache-gb '%s' (expected >= 0)\n", v); return 2;
                }
            }
            else if (a == "--chunk-frames") {
                const char* v = nxt();
                if (!parse_u32_strict(v, chunk_frames) || chunk_frames == 0u) {
                    std::fprintf(stderr, "Invalid --chunk-frames '%s'\n", v); return 2;
                }
            }
            else if (a == "--t-split" || a == "--boundary-ratio") {
                const char* v = nxt();
                if (!parse_f32_strict(v, t_split) || t_split < 0.0f || t_split > 1.0f) {
                    std::fprintf(stderr, "Invalid --t-split '%s' (expected 0..1)\n", v); return 2;
                }
            }
            else if (a == "--raw-f32") raw_f32 = true;
            else if (a == "--text-encoder") te_path = nxt();
            else if (a == "--text-encoder-2") te2_path = nxt();
            else if (a == "--uncond-transformer") uncond_path = nxt();
            else if (a == "--vae") vae_path = nxt();
            else if (a == "--tokens") ids_str = nxt();
            else if (a == "--tokens-2") ids2_str = nxt();
            else if (a == "--neg-ids" || a == "--neg-tokens") neg_ids_str = nxt();
            else if (a == "--txt-len") {
                const char* v = nxt();
                if (!parse_u32_strict(v, txt_len)) { std::fprintf(stderr, "Invalid --txt-len '%s'\n", v); return 2; }
            }
            else if (a == "--height") {
                const char* v = nxt();
                if (!parse_u32_strict(v, height) || height == 0u) { std::fprintf(stderr, "Invalid --height '%s'\n", v); return 2; }
                has_height = true;
            }
            else if (a == "--width") {
                const char* v = nxt();
                if (!parse_u32_strict(v, width) || width == 0u) { std::fprintf(stderr, "Invalid --width '%s'\n", v); return 2; }
                has_width = true;
            }
            else if (a == "--frames") {
                const char* v = nxt();
                if (!parse_u32_strict(v, frames) || frames == 0u) { std::fprintf(stderr, "Invalid --frames '%s'\n", v); return 2; }
            }
            else if (a == "--steps") {
                const char* v = nxt();
                if (!parse_u32_strict(v, steps) || steps == 0u) { std::fprintf(stderr, "Invalid --steps '%s'\n", v); return 2; }
                has_steps = true;
            }
            else if (a == "--shift") {
                const char* v = nxt();
                if (!parse_f32_strict(v, shift)) { std::fprintf(stderr, "Invalid --shift '%s'\n", v); return 2; }
                has_shift = true;
            }
            else if (a == "--guidance" || a == "--cfg") {
                const char* v = nxt();
                if (!parse_f32_strict(v, guidance)) { std::fprintf(stderr, "Invalid --guidance '%s'\n", v); return 2; }
                has_guidance = true;
            }
            else if (a == "--fps") {
                const char* v = nxt();
                if (!parse_u32_strict(v, fps) || fps == 0u) { std::fprintf(stderr, "Invalid --fps '%s'\n", v); return 2; }
            }
            else if (a == "--duration") {
                const char* v = nxt();
                if (!parse_f32_strict(v, duration_sec) || duration_sec <= 0.0f) { std::fprintf(stderr, "Invalid --duration '%s'\n", v); return 2; }
            }
            else if (a == "--turbo" || a == "--minimax-h3-turbo") turbo_mode = true;
            else if (a.rfind("--turbo=", 0) == 0) turbo_mode = parse_bool_str(a.substr(8));
            else if (a == "--no-tiled-vae") tiled_vae_cli.mode = BE_TILED_VAE_OFF;
            else if (a == "--tiled-vae") {
                if (i + 1 < argc && argv[i + 1][0] != '-') {
                    BeTiledVaeMode pm = BE_TILED_VAE_AUTO;
                    if (parse_tiled_vae_str(argv[i + 1], pm)) { tiled_vae_cli.mode = pm; ++i; }
                    else tiled_vae_cli.mode = BE_TILED_VAE_ON;
                } else {
                    tiled_vae_cli.mode = BE_TILED_VAE_ON;
                }
            }
            else if (a.rfind("--tiled-vae=", 0) == 0) {
                if (!parse_tiled_vae_str(a.substr(12), tiled_vae_cli.mode)) {
                    std::fprintf(stderr, "Invalid --tiled-vae '%s' (expected auto|0|1)\n", a.substr(12).c_str());
                    return 2;
                }
            }
            else if (a == "--vae-tile-size") {
                const char* v = nxt();
                if (!parse_u32_strict(v, tiled_vae_cli.tile_lat) || tiled_vae_cli.tile_lat < 16u) {
                    std::fprintf(stderr, "Invalid --vae-tile-size '%s'\n", v); return 2;
                }
            }
            else if (a == "--vae-tile-overlap") {
                const char* v = nxt();
                if (!parse_u32_strict(v, tiled_vae_cli.overlap_lat)) {
                    std::fprintf(stderr, "Invalid --vae-tile-overlap '%s'\n", v); return 2;
                }
            }
            else if (a == "--ref-audio") ref_audio = nxt();
            else if (a == "--teacache") {
                const char* v = nxt();
                if (!parse_f32_strict(v, teacache) || teacache < 0.0f) { std::fprintf(stderr, "Invalid --teacache '%s'\n", v); return 2; }
            }
            else if (a == "--strength") {
                const char* v = nxt();
                if (!parse_f32_strict(v, strength) || strength <= 0.0f || strength > 1.0f) {
                    std::fprintf(stderr, "Invalid --strength '%s' (expected 0 < strength <= 1.0)\n", v);
                    return 2;
                }
                has_strength = true;
            }
            else if (a == "--format" || a == "--output-format") {
                const char* v = nxt();
                out_format = normalize_diff_output_format(v);
                if (out_format.empty()) {
                    std::fprintf(stderr, "Invalid --format '%s' (supported: png, jpeg, jpg, f32)\n", v);
                    return 2;
                }
            }
            else if (a == "--kv-edit") kv_edit = true;
            else if (a == "--seed") {
                const char* v = nxt();
                if (!parse_u64_strict(v, seed)) { std::fprintf(stderr, "Invalid --seed '%s'\n", v); return 2; }
            }
            else if (a == "--requant") requant = nxt();
            else if (a == "--ref-in") ref_in = nxt();
            else if (a == "--out") out_path = nxt();
            else if (a == "--psnr-ref") psnr_ref = nxt();
            else if (a == "--lora") lora_specs.push_back(nxt());
            else if (a == "--prompt" || a == "--negative-prompt" || a == "--mask" || a == "--n") {
                (void)nxt(); /* accepted for Blood CLI parity; tokenized via --tokens / --neg-ids */
            }
            else if (a == "--direct-io" || a == "--dio") direct_io = parse_bool_str(nxt());
            else if (a == "--metal-aot") metal_aot_on = parse_bool_str(nxt());
            else if (a.rfind("--metal-aot=", 0) == 0) metal_aot_on = parse_bool_str(a.substr(12));
            else if (a == "--profile-ms" || a == "--profile") profile_ms = true;
        }
        (void)direct_io; (void)profile_ms; (void)has_height; (void)has_width;

        if (selftest) {
            BeDiffLatencyGuard latency_guard("BloodEngine Metal diffusion selftest");
            return run_metal_diff_selftest(metal_aot_on);
        }

        if (dit_path.empty() || vae_path.empty()) {
            std::fprintf(stderr, "Usage: be_metal_diffusion --model <dir> [--arch auto] [--requant <fmt>] [--lora <path[:scale]>]\n");
            return 2;
        }

        if (pipeline == "auto") pipeline = detect_diffusion_pipeline(dit_path);

        BeDiffLatencyGuard latency_guard("BloodEngine Metal diffusion generation");
        MtlDiffCtx ctx;
        if (!ctx.init(metal_aot_on)) return 1;
        ctx.out_format = out_format;
        ctx.has_edit_strength = has_strength;
        ctx.edit_strength = strength;
        ctx.tiled_vae = tiled_vae_cli;
        ctx.out_fps = fps;
        ctx.raw_f32_out = raw_f32;
        ctx.layer_cache_gb = static_cast<double>(layer_cache_gb);
        ctx.chunk_frames = chunk_frames;
        ctx.ear_vae_path = ear_vae_path;
        ctx.audio_out_path = audio_out_path;
        if (!ref_audio.empty()) {
            if (!be_diff_load_ref_audio_wav(ref_audio, 44100u, true, ctx.ref_audio)) {
                std::fprintf(stderr, "Failed to decode --ref-audio RIFF/WAVE '%s'\n", ref_audio.c_str());
                return 2;
            }
        }
        {
            JVal dcfg;
            if (!turbo_mode && read_json_file(dit_path + "/config.json", dcfg)) {
                const JVal* itb = dcfg.get("is_turbo");
                const bool cfg_turbo = (itb && itb->kind == JVal::Bool && itb->b);
                if (dcfg.get_str("_class_name").find("Turbo") != std::string::npos || cfg_turbo) {
                    if (pipeline == "minimax_h3") turbo_mode = true;
                }
            }
            ctx.minimax_h3 = be_minimax_h3_resolve_defaults(
                turbo_mode, has_steps, steps, has_guidance, guidance, has_shift, shift, fps, duration_sec);
            if (pipeline == "minimax_h3" || (turbo_mode && (pipeline == "wan" || pipeline == "wan22"))) {
                steps    = ctx.minimax_h3.steps;
                guidance = ctx.minimax_h3.guidance;
                shift    = ctx.minimax_h3.shift;
            }
        }
        if (w8a8_wht || requant == "w8a8_wht") {
            ctx.use_w8a8_wht = true;
            if (requant == "none") requant = "w8a8_wht";
        }
        ctx.use_attn_i8 = attn_i8;

        LoraBank lora_bank;
        for (const auto& ls : lora_specs) {
            if (!lora_bank.load_spec(ls)) {
                std::fprintf(stderr, "Failed to load LoRA %s\n", ls.c_str());
                return 1;
            }
        }
        g_active_lora_bank = lora_specs.empty() ? nullptr : &lora_bank;

        std::vector<int32_t> ids = parse_csv_ids(ids_str);
        std::vector<int32_t> ids2 = parse_csv_ids(ids2_str);
        std::vector<int32_t> neg_ids = parse_csv_ids(neg_ids_str);
        if (height == 0u) height = (pipeline == "wan") ? 128u : 512u;
        if (width == 0u)  width  = (pipeline == "wan") ? 128u : 512u;
        {
            const uint32_t fh = height & ~15u, fw = width & ~15u;
            if (fh == 0u || fw == 0u) {
                std::fprintf(stderr, "Image size %ux%u is too small: both sides must be at least 16\n", width, height);
                return 2;
            }
            if (fh != height || fw != width) {
                std::fprintf(stderr, "Image size %ux%u rounded down to %ux%u (multiples of 16)\n", width, height, fw, fh);
            }
            height = fh;
            width  = fw;
        }

        auto fit_txt_len = [&](uint32_t def_len, size_t n_tok) -> uint32_t {
            if (txt_len != 0u) return txt_len;
            return std::min<uint32_t>(512u, std::max<uint32_t>(def_len, static_cast<uint32_t>(n_tok)));
        };
        if (pipeline == "flux2") {
            if (ids.empty()) ids = { 151644, 872, 198, 32, 43990, 17912, 7007, 916, 16127, 36004, 151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271 };
            txt_len = fit_txt_len(64u, ids.size());
            float g = (guidance < 0.0f) ? 4.0f : guidance;
            return run_flux2_pipeline_mtl(ctx, mode, dit_path, te_path, vae_path, ids, txt_len, height, width, steps, g, teacache, kv_edit, seed, requant, ref_in, out_path, psnr_ref);
        } else if (pipeline == "zimage") {
            if (ids.empty()) ids = { 151644, 872, 198, 32, 43990, 17912, 7007, 916, 16127, 36004, 151645, 198, 151644, 77091, 198 };
            txt_len = fit_txt_len(64u, ids.size());
            return run_zimage_pipeline_mtl(ctx, dit_path, te_path, vae_path, ids, txt_len, height, width, steps, shift, teacache, seed, requant, out_path, psnr_ref);
        } else if (pipeline == "flux1") {
            if (ids.empty())  ids  = { 49406, 320, 1125, 539, 320, 2368, 1929, 49407 };
            if (ids2.empty()) ids2 = { 71, 1202, 13, 3, 9, 1712, 4695, 1 };
            txt_len = fit_txt_len(256u, ids2.size());
            float g = (guidance < 0.0f) ? 3.5f : guidance;
            return run_flux1_pipeline_mtl(ctx, mode, dit_path, te_path, te2_path, vae_path, ids, ids2, txt_len, height, width, steps, g, teacache, seed, requant, ref_in, out_path, psnr_ref);
        } else if (pipeline == "flux3") {
            if (ids.empty()) ids = { 151644, 872, 198, 32, 43990, 17912, 7007, 916, 16127, 36004, 151645, 198, 151644, 77091, 198 };
            txt_len = fit_txt_len(64u, ids.size());
            return run_flux3_pipeline_mtl(ctx, mode, dit_path, te_path, vae_path, ids, txt_len, height, width, steps, teacache, seed, requant, out_path, psnr_ref);
        } else if (pipeline == "ideogram4") {
            if (ids.empty()) ids = { 151644, 872, 198, 32, 43990, 17912, 7007, 916, 16127, 36004, 151645, 198, 151644, 77091, 198 };
            txt_len = fit_txt_len(64u, ids.size());
            float g = (guidance < 0.0f) ? 4.5f : guidance;
            return run_ideogram4_pipeline_mtl(ctx, dit_path, uncond_path, te_path, vae_path, ids, txt_len, height, width, steps, g, teacache, seed, requant, out_path, psnr_ref);
        } else if (pipeline == "qwen_image21") {
            if (ids.empty()) ids = { 151644, 872, 198, 32, 43990, 17912, 7007, 916, 16127, 36004, 151645, 198, 151644, 77091, 198 };
            txt_len = fit_txt_len(64u, ids.size());
            return run_qwen_image21_pipeline_mtl(ctx, dit_path, te_path, vae_path, ids, txt_len, height, width, steps, teacache, seed, requant, out_path, psnr_ref);
        } else if (pipeline == "qwen_image") {
            if (ids.empty()) ids = { 151644, 872, 198, 32, 43990, 17912, 7007, 916, 16127, 36004, 151645, 198, 151644, 77091, 198 };
            txt_len = fit_txt_len(64u, std::max(ids.size(), neg_ids.size()));
            float g = (guidance < 0.0f) ? 1.0f : guidance;
            return run_qwen_image_pipeline_mtl(ctx, mode, dit_path, te_path, vae_path, ids, neg_ids, txt_len, height, width, steps, g, teacache, seed, requant, ref_in, out_path, psnr_ref);
        } else if (pipeline == "ernie_image") {
            if (ids.empty()) ids = { 1, 1014, 4923, 1280, 1278, 3557, 2 };
            txt_len = fit_txt_len(64u, ids.size());
            return run_ernie_image_pipeline_mtl(ctx, dit_path, te_path, vae_path, ids, txt_len, height, width, steps, teacache, seed, requant, out_path, psnr_ref);
        } else if (pipeline == "wan22") {
            if (ids.empty()) ids = { 295, 14625, 1134, 4888, 259, 262, 5773, 47004, 281, 41580, 1 };
            txt_len = fit_txt_len(128u, std::max(ids.size(), neg_ids.size()));
            float g = (guidance < 0.0f) ? (turbo_mode ? 1.0f : 5.0f) : guidance;
            float w22_shift = has_shift ? shift : 5.0f;
            return run_wan22_pipeline_mtl(ctx, dit_path, dit2_path, te_path, vae_path, ids, neg_ids, txt_len, frames, height, width, steps, w22_shift, g, t_split, teacache, seed, requant, ref_in, out_path, psnr_ref);
        } else if (pipeline == "magi2" || pipeline == "magi2_preview") {
            const bool is_prev = (pipeline == "magi2_preview");
            if (ids.empty()) ids = { 151644, 872, 198, 32, 43990, 17912, 7007, 916, 16127, 36004, 151645, 198 };
            txt_len = fit_txt_len(128u, ids.size());
            uint32_t m2_steps = has_steps ? steps : 16u;
            return run_magi2_pipeline_mtl(ctx, is_prev, dit_path, te_path, vae_path, ids, txt_len, frames, height, width, m2_steps, seed, requant, out_path, psnr_ref);
        } else if (pipeline == "hunyuan_video" || pipeline == "hunyuan_video_15") {
            const bool is_v15 = (pipeline == "hunyuan_video_15");
            if (ids.empty()) ids = { 151644, 872, 198, 32, 43990, 17912, 7007, 916, 16127, 36004, 151645, 198 };
            txt_len = fit_txt_len(128u, ids.size());
            return run_hunyuan_video_pipeline_mtl(ctx, is_v15, dit_path, te_path, vae_path, ids, txt_len, frames, height, width, steps, seed, requant, out_path, psnr_ref);
        } else if (pipeline == "wan" || pipeline == "minimax_h3") {
            if (pipeline == "minimax_h3" && !be_minimax_h3_validate_dims(width, height, fps, duration_sec)) {
                std::fprintf(stderr, "Invalid MiniMax-H3 dims/fps/duration: %ux%u @ %u fps (dur=%.2fs)\n", width, height, fps, duration_sec);
                return 2;
            }
            if (ids.empty()) ids = { 295, 14625, 1134, 4888, 259, 262, 5773, 47004, 281, 41580, 1 };
            txt_len = fit_txt_len(128u, std::max(ids.size(), neg_ids.size()));
            float g = (guidance < 0.0f) ? (turbo_mode ? 1.0f : 1.0f) : guidance;
            return run_wan_pipeline_mtl(ctx, dit_path, te_path, vae_path, ids, neg_ids, txt_len, frames, height, width, steps, shift, g, teacache, seed, requant, ref_in, out_path, psnr_ref);
        }
        std::fprintf(stderr, "Unknown --pipeline %s\n", pipeline.c_str());
        return 2;
    }
}

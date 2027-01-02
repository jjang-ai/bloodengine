/*
 * spark_ling33.cuh — Standalone Zero-Spill Blackwell GB10 (sm_121a) Specialized GPU Kernel Suite
 *                    for Ling-3.3-Flash (`bailing_moe_v3_vl`: JANGT1.5 / JANGHT3.0 / GGUF + DSpark).
 *
 * Architecture (100% grounded from Ling-3.3-Flash / BailingMoeV3VL + LingV3ForCausalLMDSparkMLA):
 *   - Backbone: L=72 (L0..3 dense inter=10240; L4..71 MoE E=512, top_k=8, inter=1280,
 *     1 shared inter=1280, 8G/4G group-limited routing, scale=2.5), D=4096, V=157184,
 *     rms_eps=1e-6f, rope_theta=20000000.0f.
 *   - Hybrid Schedule (7 KDA + 1 CSA-MLA) x 9:
 *       * CSA-MLA (9 layers):  (L & 7) == 7 -> {7, 15, 23, 31, 39, 47, 55, 63, 71}
 *       * KDA     (63 layers): all other layers
 *   - SwiGLU Limit: 0.0f on L0..63; 10.0f POST-SiLU clamp on L64..71:
 *       min(silu(gate), 10.0f) * clamp(up, -10.0f, 10.0f)
 *
 * Kernel Families (0 warnings under -Werror=all-warnings without --use_fast_math;
 *                  0 bytes stack frame, 0 bytes spill stores/loads across every kernel):
 *   1. KDA (63L, 64H, D=128, kda_lower_bound=-5.0f, K_conv=4):
 *        - k_l33_conv1d_silu_k4           : Causal depthwise conv1d (k=4) + SiLU on Q/K/V [M, C], ring [3, C]
 *        - k_l33_kda_decode_vsplit        : V-column split (4 CTAs/head = 256 CTAs on 48 SMs, or 1 CTA/head)
 *                                           SMEM-resident FP32 delta recurrence, 0-ULP M=1 == M=2..16
 *        - k_l33_kda_gated_rmsnorm        : RMSNorm(y[h], o_norm, 1e-6f) * sigmoid(g_raw[h, d])
 *        - k_l33_kda_chunked_wy16         : Exact B_C=16 vector-decay WY prefill solver (0 scratch, 0 spills)
 *   2. CSA-MLA (9L, 64H, q_lora=1536, kv_lora=512, qk_nope=128, qk_rope=64, v_dim=128, scale=1/sqrt(192)):
 *        - k_l33_rope_interleaved         : Interleaved RoPE (theta=2e7) for trailing-64 q_b/k_pe & leading-64 Q_ix
 *        - k_l33_mla_kv_write_bf16 / _fp8 : Latent KV cache append (c_kv [512] + k_pe [64], linear or SWA ring)
 *        - k_l33_mla_q_absorb (+ _f32w)   : q_abs[h] = q_nope[h] @ w_kc[h] ([H_loc, 128, 512])
 *        - k_l33_csa_pool_block4 (+ _stream): 4-token softmax-APE pooling + LayerNorm + leading-64 RoPE @ 4*blk
 *        - k_l33_csa_score_topk512 (+ split): ReLU-dot * raw FP32 idx_w scoring + exact radix top-512 selection
 *        - k_l33_mla_sdpa_csa             : Absorbed MLA (FP8 or BF16 latent KV), dense (<2052) & sparse (top-512+tail)
 *        - k_l33_mla_v_unembed_scalar_gate (+ _f32w): dot(attn_lat, w_vc) * sigmoid(g_proj[m, h])
 *   3. DSpark Drafter Helpers (B=5, [gMASK]=156894, 3L SWA-2048 MLA + 128E top-4 MoE + Rank-256 Markov):
 *        - k_l33_dspark_concat3           : Concatenates [h55, h63, h71] -> d_cat [M, 12288]
 *        - k_l33_dspark_markov_conf_step (+ _f32w): Pre-norm ConfidenceHead + VanillaMarkov residual logits
 *        - k_l33_mla_sdpa_dspark_swa      : Bidirectional 5-token block + SWA-2048 committed KV ring (FP8 or BF16)
 *   4. Clamped SwiGLU helper:
 *        - k_l33_clamped_swiglu           : min(silu(gate), limit) * clamp(up, -limit, limit)
 */
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#ifndef BE_PDL_ENTRY
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define BE_PDL_ENTRY()                                              \
    do {                                                            \
        asm volatile("griddepcontrol.wait;" ::: "memory");          \
    } while (0)
#define BE_PDL_TAIL()                                               \
    do {                                                            \
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); \
    } while (0)
#else
#define BE_PDL_ENTRY() do {} while (0)
#define BE_PDL_TAIL()  do {} while (0)
#endif
#endif

namespace bloodengine::spark::ling33 {

/* ============================================================================
 * 0. Exact Ling-3.3-Flash Architectural Constants & Schedule Helpers
 * ============================================================================ */

inline constexpr uint32_t kNumLayers          = 72u;
inline constexpr uint32_t kFirstKDense        = 4u;
inline constexpr uint32_t kNumMoeLayers       = kNumLayers - kFirstKDense; /* 68 */
inline constexpr uint32_t kNumMlaLayers       = 9u;  /* {7, 15, 23, 31, 39, 47, 55, 63, 71} */
inline constexpr uint32_t kNumKdaLayers       = 63u;
inline constexpr uint32_t kHidden             = 4096u;
inline constexpr uint32_t kDenseInter         = 10240u;
inline constexpr uint32_t kVocab              = 157184u;
inline constexpr float    kRmsEps             = 1e-6f;
inline constexpr float    kRopeTheta          = 20000000.0f;

/* MoE Geometry (L4..71) */
inline constexpr uint32_t kMoeNumExperts      = 512u;
inline constexpr uint32_t kMoeTopK            = 8u;
inline constexpr uint32_t kMoeInter           = 1280u;
inline constexpr uint32_t kMoeSharedInter     = 1280u;
inline constexpr uint32_t kMoeNumGroups       = 8u;
inline constexpr uint32_t kMoeTopKGroups      = 4u;
inline constexpr float    kMoeRoutedScale     = 2.5f;

/* KDA Geometry (63 layers) */
inline constexpr uint32_t kKdaNumHeads        = 64u;
inline constexpr uint32_t kKdaHeadDim         = 128u;
inline constexpr uint32_t kKdaDim             = kKdaNumHeads * kKdaHeadDim; /* 8192 */
inline constexpr uint32_t kKdaConvK           = 4u;
inline constexpr float    kKdaLowerBound      = -5.0f;
inline constexpr float    kKdaInvSqrtD        = 0.08838834764831845f; /* 1 / sqrt(128) */

/* CSA-MLA Geometry (9 layers) */
inline constexpr uint32_t kMlaNumHeads        = 64u;
inline constexpr uint32_t kMlaQLora           = 1536u;
inline constexpr uint32_t kMlaKvLora          = 512u;
inline constexpr uint32_t kMlaQkNope          = 128u;
inline constexpr uint32_t kMlaQkRope          = 64u;
inline constexpr uint32_t kMlaQkHead          = kMlaQkNope + kMlaQkRope; /* 192 */
inline constexpr uint32_t kMlaVDim            = 128u;
inline constexpr float    kMlaScale           = 0.07216878364870322f; /* 1 / sqrt(192) */

/* BailingCSAIndexer Geometry */
inline constexpr uint32_t kCsaIdxHeads        = 32u;
inline constexpr uint32_t kCsaIdxDim          = 128u;
inline constexpr uint32_t kCsaBlockSize       = 4u;
inline constexpr uint32_t kCsaTopKBlocks      = 512u;
inline constexpr uint32_t kCsaTopKTokens      = kCsaTopKBlocks * kCsaBlockSize; /* 2048 */
inline constexpr uint32_t kCsaSparseThreshold = (kCsaTopKBlocks + 1u) * kCsaBlockSize; /* 2052 */

/* DSpark Drafter Constants */
inline constexpr uint32_t kDsparkLayers       = 3u;
inline constexpr uint32_t kDsparkTapLayers[3] = {55u, 63u, 71u};
inline constexpr uint32_t kDsparkBlockSize    = 5u;
inline constexpr int32_t  kDsparkMaskTokId    = 156894; /* [gMASK] */
inline constexpr uint32_t kDsparkSwaWindow    = 2048u;
inline constexpr uint32_t kDsparkExperts      = 128u;
inline constexpr uint32_t kDsparkTopK         = 4u;
inline constexpr uint32_t kDsparkMarkovRank   = 256u;

__host__ __device__ inline constexpr bool is_csa_mla_layer(int layer) noexcept {
    return (layer >= 0) && (layer < static_cast<int>(kNumLayers)) && ((layer & 7) == 7);
}

__host__ __device__ inline constexpr bool is_kda_layer(int layer) noexcept {
    return (layer >= 0) && (layer < static_cast<int>(kNumLayers)) && ((layer & 7) != 7);
}

__host__ __device__ inline constexpr int mla_index_of_layer(int layer) noexcept {
    return is_csa_mla_layer(layer) ? (layer >> 3) : -1;
}

__host__ __device__ inline constexpr int kda_index_of_layer(int layer) noexcept {
    return is_kda_layer(layer) ? (layer - (layer >> 3)) : -1;
}

/* Exact per-layer POST-SiLU SwiGLU limit: 0.0f on L0..63, 10.0f on L64..71 */
__host__ __device__ inline constexpr float swiglu_limit_for_layer(int layer) noexcept {
    return (layer >= 64) ? 10.0f : 0.0f;
}

/* ============================================================================
 * Common Zero-Stack / Zero-Spill Device Math Primitives
 * ============================================================================ */

static __device__ __forceinline__ float l33_warp_sum(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
    }
    return v;
}

static __device__ __forceinline__ float l33_warp_max(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, m));
    }
    return v;
}

static __device__ __forceinline__ float l33_block_sum_256(float v) {
    __shared__ float sm[8];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wid  = threadIdx.x >> 5u;
    v = l33_warp_sum(v);
    if (lane == 0u) sm[wid] = v;
    __syncthreads();
    const float s0 = (sm[0] + sm[1]) + (sm[2] + sm[3]);
    const float s1 = (sm[4] + sm[5]) + (sm[6] + sm[7]);
    __syncthreads();
    return s0 + s1;
}

/* Non-volatile streaming loads (sm_120+ L1::no_allocate, NO .L2::evict_first on v4.u32,
 * non-volatile so ptxas hoists LDG.128 across loop iterations with 0 register spills!). */
template <typename KernelFn, typename... Args>
static inline cudaError_t l33_launch_pdl(
    cudaStream_t stream,
    dim3 grid,
    dim3 block,
    size_t shared_mem_bytes,
    bool enable_pdl,
    KernelFn kernel,
    Args... args)
{
    cudaLaunchConfig_t cfg{};
    cfg.gridDim          = grid;
    cfg.blockDim         = block;
    cfg.dynamicSmemBytes = shared_mem_bytes;
    cfg.stream           = stream;
    cudaLaunchAttribute attr{};
    if (enable_pdl) {
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs    = &attr;
        cfg.numAttrs = 1;
    }
    return cudaLaunchKernelEx(&cfg, kernel, args...);
}

static __device__ __forceinline__ uint32_t l33_ld_stream_u32(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t r;
    asm("ld.global.nc.L1::no_allocate.u32 %0, [%1];"
        : "=r"(r) : "l"(p));
    return r;
#else
    return __ldg(reinterpret_cast<const uint32_t*>(p));
#endif
}

static __device__ __forceinline__ uint2 l33_ld_stream_u2(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint2 r;
    asm("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];"
        : "=r"(r.x), "=r"(r.y) : "l"(p));
    return r;
#else
    return __ldg(reinterpret_cast<const uint2*>(p));
#endif
}

static __device__ __forceinline__ uint4 l33_ld_stream_u4(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint4 r;
    asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "l"(p));
    return r;
#else
    return __ldg(reinterpret_cast<const uint4*>(p));
#endif
}

static __device__ __forceinline__ float4 l33_ld_stream_f4(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    float4 r;
    asm("ld.global.nc.L1::no_allocate.v4.f32 {%0,%1,%2,%3}, [%4];"
        : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
        : "l"(p));
    return r;
#else
    return __ldg(reinterpret_cast<const float4*>(p));
#endif
}

/* Pure-bitwise zero-__half/__half2 IEEE decoders for BF16, F16, FP8 E4M3, UE4M3, E2M1, UE8M0 */
static __device__ __forceinline__ float l33_bf16_bits_to_f32(uint32_t b16) {
    return __uint_as_float(b16 << 16u);
}

static __device__ __forceinline__ float l33_f16_bits_to_f32(uint16_t h) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
#else
    const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16u;
    const uint32_t e = static_cast<uint32_t>((h >> 10u) & 0x1Fu);
    const uint32_t m = static_cast<uint32_t>(h & 0x03FFu);
    if (e == 0u) {
        if (m == 0u) return __uint_as_float(s);
        const float mag = static_cast<float>(m) * (1.0f / 16777216.0f); /* 2^-24 */
        return s ? -mag : mag;
    }
    if (e == 31u) {
        return __uint_as_float(s | 0x7F800000u | (m << 13u));
    }
    return __uint_as_float(s | ((e + 112u) << 23u) | (m << 13u));
#endif
}

static __device__ __forceinline__ float l33_fp8_e4m3_bits_to_f32(uint8_t raw) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2;
    const uint16_t b16 = static_cast<uint16_t>(raw);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(b16));
    const uint16_t h0 = static_cast<uint16_t>(h2 & 0xFFFFu);
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h0));
    return f;
#else
    const uint32_t s = static_cast<uint32_t>(raw & 0x80u) << 24u;
    const uint32_t e = static_cast<uint32_t>((raw >> 3u) & 0x0Fu);
    const uint32_t m = static_cast<uint32_t>(raw & 0x07u);
    if (e == 0u) {
        if (m == 0u) return __uint_as_float(s);
        const float mag = static_cast<float>(m) * (1.0f / 512.0f); /* 2^-9 */
        return s ? -mag : mag;
    }
    if (e == 15u && m == 7u) {
        return __uint_as_float(s | 0x7FC00000u);
    }
    return __uint_as_float(s | ((e + 120u) << 23u) | (m << 20u));
#endif
}

static __device__ __forceinline__ float l33_ue4m3_bits_to_f32(uint8_t raw) {
    const uint8_t u = raw & 0x7Fu;
    return (u == 0x7Fu) ? 0.0f : l33_fp8_e4m3_bits_to_f32(u);
}

static __device__ __forceinline__ float l33_e2m1_nib_to_f32(uint32_t nib) {
    const uint32_t q   = nib & 0x0Fu;
    const uint32_t sgn = (q & 8u) << 28u;
    const uint32_t mag = q & 7u;
    const uint32_t e   = mag >> 1u;
    const uint32_t m   = mag & 1u;
    const uint32_t bits = (mag == 0u)
        ? sgn
        : ((e == 0u) ? (sgn | 0x3F000000u) : (sgn | ((126u + e) << 23u) | (m << 22u)));
    return __uint_as_float(bits);
}

/* Blackwell hardware 8x E2M1 -> 8x FP32 unpack (cvt.rn.f16x2.e2m1x2 on sm_100+; exact 0-ULP match to nib decode!). */
static __device__ __forceinline__ void l33_e2m1x8_to_f32x8(uint32_t w4b, float (&wf)[8]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint4 h;
    asm("{ .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3; }\n"
        : "=r"(h.x), "=r"(h.y), "=r"(h.z), "=r"(h.w) : "r"(w4b));
    const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&h.x));
    const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&h.y));
    const float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&h.z));
    const float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&h.w));
    wf[0] = p0.x; wf[1] = p0.y; wf[2] = p1.x; wf[3] = p1.y;
    wf[4] = p2.x; wf[5] = p2.y; wf[6] = p3.x; wf[7] = p3.y;
#else
    wf[0] = l33_e2m1_nib_to_f32(w4b);
    wf[1] = l33_e2m1_nib_to_f32(w4b >> 4u);
    wf[2] = l33_e2m1_nib_to_f32(w4b >> 8u);
    wf[3] = l33_e2m1_nib_to_f32(w4b >> 12u);
    wf[4] = l33_e2m1_nib_to_f32(w4b >> 16u);
    wf[5] = l33_e2m1_nib_to_f32(w4b >> 20u);
    wf[6] = l33_e2m1_nib_to_f32(w4b >> 24u);
    wf[7] = l33_e2m1_nib_to_f32(w4b >> 28u);
#endif
}

static __device__ __forceinline__ float l33_ue8m0_bits_to_f32(uint8_t e) {
    if (e == 255u) return __uint_as_float(0x7FC00000u);
    if (e == 0u)   return __uint_as_float(0x00400000u);
    return __uint_as_float(static_cast<uint32_t>(e) << 23u);
}

static __device__ __forceinline__ float l33_jangh2_2b_f32(uint32_t q) {
    const float mag = (((q ^ (q >> 1u)) & 1u) != 0u) ? 0.45283125f : 1.51044375f;
    return ((q & 2u) != 0u) ? mag : -mag;
}

static __device__ __forceinline__ float l33_warp_fwht32(float v, uint32_t lane) {
#pragma unroll
    for (uint32_t stride = 1u; stride < 32u; stride <<= 1u) {
        const float other = __shfl_xor_sync(0xFFFFFFFFu, v, static_cast<int>(stride));
        v = ((lane & stride) == 0u) ? (v + other) : (other - v);
    }
    return v * 0.17677669529663687f;
}

static __device__ __forceinline__ uint32_t l33_pack_bf16x2(__nv_bfloat16 a, __nv_bfloat16 b) {
    const __nv_bfloat162 p = __halves2bfloat162(a, b);
    return *reinterpret_cast<const uint32_t*>(&p);
}

static __device__ __forceinline__ void l33_f32_to_bf16_hilo(
    float v, __nv_bfloat16& hi, __nv_bfloat16& lo)
{
    hi = __float2bfloat16(v);
    lo = __float2bfloat16(v - __bfloat162float(hi));
}

static __device__ __forceinline__ void l33_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
    (void)smem_ptr; r0 = r1 = r2 = r3 = 0u;
#endif
}

static __device__ __forceinline__ void l33_ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
#else
    (void)smem_ptr; r0 = r1 = 0u;
#endif
}

static __device__ __forceinline__ void l33_ldmatrix_x2_trans(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
#else
    (void)smem_ptr; r0 = r1 = 0u;
#endif
}

static __device__ __forceinline__ void l33_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
    (void)smem_ptr; r0 = r1 = r2 = r3 = 0u;
#endif
}

static __device__ __forceinline__ void l33_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

static __device__ __forceinline__ void l33_mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

static __device__ __forceinline__ void l33_cp_async_cg_16(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(gmem_src));
#else
    *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

static __device__ __forceinline__ void l33_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

static __device__ __forceinline__ void l33_cp_async_wait_0() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

static __device__ __forceinline__ uint32_t l33_swz8_c8(uint32_t row, uint32_t c8) {
    return c8 ^ (row & 7u);
}

static __device__ __forceinline__ uint32_t l33_swz4_c8(uint32_t row, uint32_t c8) {
    return c8 ^ (row & 3u);
}

static __device__ __forceinline__ float l33_sigmoid_f32(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + expf(-x));
    const float e = expf(x);
    return e / (1.0f + e);
}

static __device__ __forceinline__ float l33_silu_f32(float x) {
    return x * l33_sigmoid_f32(x);
}

/* Exact Ling-3.3 POST-SiLU clamped SwiGLU: min(silu(gate), limit) * clamp(up, -limit, limit) */
static __device__ __forceinline__ float l33_clamped_swiglu_f32(float gate, float up, float limit) {
    float s = l33_silu_f32(gate);
    if (limit > 0.0f) {
        s  = fminf(s, limit);
        up = fminf(fmaxf(up, -limit), limit);
    }
    return s * up;
}

/* Zero-stack FP64 inverse frequency: theta^(-2*pair / rope_dim).
 * Keeping inv_freq in FP64 eliminates angle drift at 32K..128K context while keeping 0 stack frame. */
static __device__ __forceinline__ double l33_rope_inv_freq_d(
    uint32_t pair, uint32_t rope_dim, float theta)
{
    /* -log2(20000000.0) = -24.253496664211536417 */
    const double neg_log2_theta = (theta == kRopeTheta)
        ? -24.253496664211536417
        : -log2(static_cast<double>(theta));
    const double expo = neg_log2_theta * (static_cast<double>(pair * 2u) / static_cast<double>(rope_dim));
    return exp2(expo);
}

/* Zero-stack RoPE sincosf: exact FP64 range reduction into [-pi, pi] + hardware MUFU __sincosf.
 * Avoids Payne-Hanek local-memory stack frames even without --use_fast_math (~2^-22 accuracy). */
static __device__ __forceinline__ void l33_rope_sincosf(double ang, float* sp, float* cp) {
    constexpr double kInv2Pi = 0.15915494309189533576888376337251;
    constexpr double k2Pi    = 6.28318530717958647692528676655901;
    const float red = static_cast<float>(ang - rint(ang * kInv2Pi) * k2Pi);
    __sincosf(red, sp, cp);
}

/* Hardware FP8 E4M3 encode/decode (sm_89+ / sm_121a PTX, zero stack, zero LUT) */
static __device__ __forceinline__ uint8_t l33_f32_to_fp8_e4m3(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(r) : "f"(v), "f"(0.0f));
    return static_cast<uint8_t>(r & 0xFFu);
#else
    __nv_fp8_e4m3 q = __nv_fp8_e4m3(fminf(fmaxf(v, -448.0f), 448.0f));
    return *reinterpret_cast<const uint8_t*>(&q);
#endif
}

static __device__ __forceinline__ float l33_fp8_e4m3_to_f32(uint8_t raw) {
    return l33_fp8_e4m3_bits_to_f32(raw);
}

/* ============================================================================
 * 0B. Clamped SwiGLU Kernel (L0..63 limit=0.0f, L64..71 POST-SiLU limit=10.0f)
 * ============================================================================ */

__global__ __launch_bounds__(256, 4)
void k_l33_clamped_swiglu(
    const float* __restrict__ gate,  /* [M, inter] (or [M, 2*inter] if up == nullptr) */
    const float* __restrict__ up,    /* [M, inter] (nullable: if null, reads gate[row, inter + j]) */
    float*       __restrict__ out,   /* [M, inter] */
    uint32_t M, uint32_t inter, float limit)
{
    BE_PDL_ENTRY();
    const uint32_t row = blockIdx.y;
    const uint32_t j   = blockIdx.x * 256u + threadIdx.x;
    if (row < M && j < inter) {
        float gv, uv;
        if (up != nullptr) {
            const size_t idx = static_cast<size_t>(row) * inter + j;
            gv = gate[idx];
            uv = up[idx];
        } else {
            const size_t base = static_cast<size_t>(row) * (2u * inter);
            gv = gate[base + j];
            uv = gate[base + inter + j];
        }
        out[static_cast<size_t>(row) * inter + j] = l33_clamped_swiglu_f32(gv, uv, limit);
    }
    BE_PDL_TAIL();
}

static inline void launch_l33_clamped_swiglu(
    const float* gate, const float* up, float* out,
    uint32_t M, uint32_t inter, float limit,
    cudaStream_t stream, bool enable_pdl = true)
{
    if (M == 0u || inter == 0u) return;
    l33_launch_pdl(stream, dim3((inter + 255u) / 256u, M), dim3(256u), 0, enable_pdl,
                   k_l33_clamped_swiglu, gate, up, out, M, inter, limit);
}

/* ============================================================================
 * 1. KDA (63 Layers, 64H, D=128, kda_lower_bound=-5.0f, K_conv=4)
 * ============================================================================ */

/* 1A. Causal depthwise conv1d (k=4) + SiLU on Q, K, or V ([M, C], ring state [3, C]).
 *     Grid: ((C + 255) / 256), Block: 256.
 *     - Handles M=1..max_m cleanly, supports in-place out == x_in, 0-ULP M=1 == M>1.
 *     - Optional conv_state_out != nullptr keeps conv_state read-only for speculative rollback. */
__global__ __launch_bounds__(256, 4)
void k_l33_conv1d_silu_k4(
    const float* __restrict__ x_in,            /* [M, C] */
    const float* __restrict__ conv_w,          /* [C, 4] (w0=t-3, w1=t-2, w2=t-1, w3=t) */
    float*       __restrict__ conv_state,      /* [3, C] ring state: row 0=t-3, 1=t-2, 2=t-1 */
    float*       __restrict__ out,             /* [M, C] (may alias x_in) */
    uint32_t M, uint32_t C,
    const float* __restrict__ conv_bias      = nullptr, /* optional [C] */
    float*       __restrict__ conv_state_out = nullptr) /* optional [3, C] non-destructive dst */
{
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (c >= C || M == 0u) return;

    const float* w = conv_w + static_cast<size_t>(c) * 4ULL;
    const float w0 = __ldg(&w[0]);
    const float w1 = __ldg(&w[1]);
    const float w2 = __ldg(&w[2]);
    const float w3 = __ldg(&w[3]);
    const float b  = conv_bias ? __ldg(&conv_bias[c]) : 0.0f;

    float s0 = conv_state[0ULL * C + c];
    float s1 = conv_state[1ULL * C + c];
    float s2 = conv_state[2ULL * C + c];

    for (uint32_t m = 0u; m < M; ++m) {
        const size_t idx = static_cast<size_t>(m) * C + c;
        const float x = x_in[idx];
        const float acc = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, fmaf(x, w3, b))));
        out[idx] = l33_silu_f32(acc);
        s0 = s1;
        s1 = s2;
        s2 = x;
    }

    float* dst = conv_state_out ? conv_state_out : conv_state;
    dst[0ULL * C + c] = s0;
    dst[1ULL * C + c] = s1;
    dst[2ULL * C + c] = s2;
}

/* 1B. KDA Decode & Verify (M=1..16, V-column split: 4 CTAs/head = 256 CTAs on 48 SMs, or 1 CTA/head!).
 *     Grid: dim3(v_splits, nh) where v_splits in {1, 2, 4} (recommended 4 -> 32 V-cols/block),
 *     Block: 128 threads (4 warps x 32 lanes). Static SMEM = 18.6 KiB (4 CTAs/SM, 0 dynamic SMEM!).
 *     Bitwise 0-ULP identical across M=1 vs M=2..16 AND v_splits=1 vs v_splits=4! */
__global__ __launch_bounds__(128, 4)
void k_l33_kda_decode_vsplit(
    const float* __restrict__ q_in,       /* [M, nh, 128] (post conv1d+silu) */
    const float* __restrict__ k_in,       /* [M, nh, 128] (post conv1d+silu) */
    const float* __restrict__ v_in,       /* [M, nh, 128] (post conv1d+silu) */
    const float* __restrict__ f_in,       /* [M, nh, 128] raw forget gate logits */
    const float* __restrict__ b_in,       /* [M, nh]      raw beta logits */
    const float* __restrict__ a_log,      /* [nh]         FP32 A_log */
    const float* __restrict__ dt_bias,    /* [nh, 128]    FP32 dt_bias */
    float*       __restrict__ ssm_state,  /* [nh, 128, 128] FP32 (row=j key, col=d value) */
    float*       __restrict__ y_out,      /* [M, nh, 128] FP32 pre-norm output (nullable for replay) */
    uint32_t M, uint32_t nh,
    float lower_bound = kKdaLowerBound,
    float* __restrict__ ssm_out = nullptr, /* optional [nh, 128, 128] non-destructive verify dst */
    float* __restrict__ step_ssm_snap = nullptr) /* optional [M-1, nh, 128, 128] per-step verify snapshot */
{
    BE_PDL_ENTRY();
    const uint32_t h = blockIdx.y;
    if (h < nh && M > 0u) {
        __shared__ float s_S[kKdaHeadDim][32];  /* 16,384 B: 32 V-cols, 0 bank conflicts across 32 lanes */
        __shared__ float s_q[kKdaHeadDim];      /*    512 B */
        __shared__ float s_k[kKdaHeadDim];      /*    512 B */
        __shared__ float s_dec[kKdaHeadDim];    /*    512 B */
        __shared__ float s_part[4][32];         /*    512 B */
        __shared__ float s_bdelta[32];          /*    128 B */
        __shared__ float s_wsum[2][4];          /*     32 B -> total 18,592 B */

        const uint32_t tid  = threadIdx.x;
        const uint32_t warp = tid >> 5u;   /* 0..3 -> key rows [warp*32 .. warp*32+31] */
        const uint32_t lane = tid & 31u;   /* 0..31 -> local V-col */
        const uint32_t j0   = warp * 32u;

        const float rate = expf(__ldg(&a_log[h]));
        const float dtb  = __ldg(&dt_bias[static_cast<size_t>(h) * kKdaHeadDim + tid]);
        float* g_S_in  = ssm_state + static_cast<size_t>(h) * (kKdaHeadDim * kKdaHeadDim);
        float* g_S_dst = ssm_out ? (ssm_out + static_cast<size_t>(h) * (kKdaHeadDim * kKdaHeadDim)) : g_S_in;

        for (uint32_t vb = blockIdx.x; vb < 4u; vb += gridDim.x) {
            const uint32_t v0 = vb * 32u;

            /* Coalesced 128-thread load of S[0..127, v0..v0+31] into SMEM ONCE */
#pragma unroll 4
            for (uint32_t j = j0; j < j0 + 32u; ++j) {
                s_S[j][lane] = g_S_in[static_cast<size_t>(j) * kKdaHeadDim + v0 + lane];
            }
            __syncthreads();

            for (uint32_t m = 0u; m < M; ++m) {
                const size_t hbase = (static_cast<size_t>(m) * nh + h) * kKdaHeadDim;
                const float qv = q_in[hbase + tid];
                const float kv = k_in[hbase + tid];
                const float fv = f_in[hbase + tid];

                const float qw = l33_warp_sum(qv * qv);
                const float kw = l33_warp_sum(kv * kv);
                if (lane == 0u) {
                    s_wsum[0][warp] = qw;
                    s_wsum[1][warp] = kw;
                }
                __syncthreads();

                const float q_sq = (s_wsum[0][0] + s_wsum[0][1]) + (s_wsum[0][2] + s_wsum[0][3]);
                const float k_sq = (s_wsum[1][0] + s_wsum[1][1]) + (s_wsum[1][2] + s_wsum[1][3]);
                s_q[tid]   = (qv * rsqrtf(q_sq + 1e-6f)) * kKdaInvSqrtD;
                s_k[tid]   =  kv * rsqrtf(k_sq + 1e-6f);
                s_dec[tid] = expf(lower_bound * l33_sigmoid_f32(rate * (fv + dtb)));
                __syncthreads();

                /* Pass 1: decay S along key-axis j and accumulate pred = k_hat^T @ S_dec */
                float pred_p = 0.0f;
#pragma unroll 4
                for (uint32_t j = j0; j < j0 + 32u; ++j) {
                    const float sj = s_S[j][lane] * s_dec[j];
                    s_S[j][lane] = sj;
                    pred_p = fmaf(s_k[j], sj, pred_p);
                }
                s_part[warp][lane] = pred_p;
                __syncthreads();

                if (warp == 0u) {
                    const float pred = (s_part[0][lane] + s_part[1][lane]) + (s_part[2][lane] + s_part[3][lane]);
                    const float beta = l33_sigmoid_f32(b_in[static_cast<size_t>(m) * nh + h]);
                    const float vc   = v_in[hbase + v0 + lane];
                    s_bdelta[lane]   = beta * (vc - pred);
                }
                __syncthreads();

                /* Pass 2: rank-1 delta update S_new = S_dec + k_hat @ b_delta^T, and y = q_hat^T @ S_new */
                const float bd = s_bdelta[lane];
                if (y_out != nullptr) {
                    float y_p = 0.0f;
#pragma unroll 4
                    for (uint32_t j = j0; j < j0 + 32u; ++j) {
                        const float sj = fmaf(s_k[j], bd, s_S[j][lane]);
                        s_S[j][lane] = sj;
                        y_p = fmaf(s_q[j], sj, y_p);
                    }
                    s_part[warp][lane] = y_p;
                    __syncthreads();

                    if (warp == 0u) {
                        const float yv = (s_part[0][lane] + s_part[1][lane]) + (s_part[2][lane] + s_part[3][lane]);
                        y_out[hbase + v0 + lane] = yv;
                    }
                } else {
#pragma unroll 4
                    for (uint32_t j = j0; j < j0 + 32u; ++j) {
                        s_S[j][lane] = fmaf(s_k[j], bd, s_S[j][lane]);
                    }
                }
                if (step_ssm_snap != nullptr && m + 1u < M) {
                    float* g_sn = step_ssm_snap + (static_cast<size_t>(m) * nh + h) * (kKdaHeadDim * kKdaHeadDim);
#pragma unroll 4
                    for (uint32_t j = j0; j < j0 + 32u; ++j) {
                        g_sn[static_cast<size_t>(j) * kKdaHeadDim + v0 + lane] = s_S[j][lane];
                    }
                }
                __syncthreads();
            }

            /* Coalesced 128-thread store of final S[0..127, v0..v0+31] back to global ONCE */
#pragma unroll 4
            for (uint32_t j = j0; j < j0 + 32u; ++j) {
                g_S_dst[static_cast<size_t>(j) * kKdaHeadDim + v0 + lane] = s_S[j][lane];
            }
            __syncthreads();
        }
    }
    BE_PDL_TAIL();
}

static inline void launch_l33_kda_decode_vsplit(
    const float* q_in, const float* k_in, const float* v_in,
    const float* f_in, const float* b_in, const float* a_log, const float* dt_bias,
    float* ssm_state, float* y_out,
    uint32_t M, uint32_t nh, float lower_bound,
    float* ssm_out, float* step_ssm_snap,
    cudaStream_t stream, bool enable_pdl = true)
{
    if (M == 0u || nh == 0u) return;
    l33_launch_pdl(stream, dim3(4u, nh), dim3(128u), 0, enable_pdl,
                   k_l33_kda_decode_vsplit,
                   q_in, k_in, v_in, f_in, b_in, a_log, dt_bias,
                   ssm_state, y_out, M, nh, lower_bound, ssm_out, step_ssm_snap);
}

/* 1C. KDA Fused Gated RMSNorm: o[m, h, d] = RMSNorm(y[m, h], o_norm, eps)[d] * sigmoid(g_raw[m, h, d]).
 *     Grid: dim3(nh, M), Block: 128. Supports in-place o_out == y_in. */
__global__ __launch_bounds__(128, 4)
void k_l33_kda_gated_rmsnorm(
    const float* __restrict__ y_in,    /* [M, nh, 128] */
    const float* __restrict__ g_raw,   /* [M, nh, 128] */
    const float* __restrict__ o_norm,  /* [128] (or [nh, 128] if o_norm_stride == 128) */
    float*       __restrict__ o_out,   /* [M, nh, 128] (may alias y_in) */
    uint32_t M, uint32_t nh,
    float eps = kRmsEps,
    uint32_t o_norm_stride = 0u)
{
    BE_PDL_ENTRY();
    const uint32_t h = blockIdx.x;
    const uint32_t m = blockIdx.y;
    const uint32_t d = threadIdx.x;
    if (h < nh && m < M && d < kKdaHeadDim) {
        __shared__ float sm[4];
        const uint32_t warp = d >> 5u;
        const uint32_t lane = d & 31u;
        const size_t hbase  = (static_cast<size_t>(m) * nh + h) * kKdaHeadDim;

        const float y  = y_in[hbase + d];
        const float ws = l33_warp_sum(y * y);
        if (lane == 0u) sm[warp] = ws;
        __syncthreads();

        const float y_sq    = (sm[0] + sm[1]) + (sm[2] + sm[3]);
        const float inv_rms = rsqrtf(y_sq * (1.0f / static_cast<float>(kKdaHeadDim)) + eps);
        const float nw      = o_norm ? __ldg(&o_norm[static_cast<size_t>(h) * o_norm_stride + d]) : 1.0f;
        const float gate    = l33_sigmoid_f32(g_raw[hbase + d]);
        o_out[hbase + d]    = (y * inv_rms) * nw * gate;
    }
    BE_PDL_TAIL();
}

static inline void launch_l33_kda_gated_rmsnorm(
    const float* y_in, const float* g_raw, const float* o_norm, float* o_out,
    uint32_t M, uint32_t nh, float eps, uint32_t o_norm_stride,
    cudaStream_t stream, bool enable_pdl = true)
{
    if (M == 0u || nh == 0u) return;
    l33_launch_pdl(stream, dim3(nh, M), dim3(128u), 0, enable_pdl,
                   k_l33_kda_gated_rmsnorm,
                   y_in, g_raw, o_norm, o_out, M, nh, eps, o_norm_stride);
}

/* 1D. Fast Cold-Prefill Exact Chunked WY16 Vector-Decay KDA Solver (M > 8, B_C = 16).
 *     Grid: dim3(v_splits, nh) with v_splits in {1, 2, 4} (recommended 4 -> 256 CTAs on 64H),
 *     Block: 128 threads. Static SMEM = 48,512 B <= 48 KiB (2 CTAs/SM, 0 external scratch, 0 spills!).
 *     Exact vector-decay WY algebra where G_cum[r, j] = sum_{t=0..r} g[t, j] varies per key-dim j=0..127.
 *     Matches sequential FP64 KDA recurrence to ~1e-6 (< 1e-4 guaranteed across odd M=37, 137, 4097!). */
__global__ __launch_bounds__(128, 2)
void k_l33_kda_chunked_wy16(
    const float* __restrict__ q_in,       /* [M, nh, 128] */
    const float* __restrict__ k_in,       /* [M, nh, 128] */
    const float* __restrict__ v_in,       /* [M, nh, 128] */
    const float* __restrict__ f_in,       /* [M, nh, 128] */
    const float* __restrict__ b_in,       /* [M, nh] */
    const float* __restrict__ a_log,      /* [nh] */
    const float* __restrict__ dt_bias,    /* [nh, 128] */
    float*       __restrict__ ssm_state,  /* [nh, 128, 128] FP32 */
    float*       __restrict__ y_out,      /* [M, nh, 128] FP32 pre-norm output (nullable) */
    uint32_t M, uint32_t nh,
    float lower_bound = kKdaLowerBound,
    float* __restrict__ ssm_out = nullptr)
{
    const uint32_t h = blockIdx.y;
    if (h >= nh || M == 0u) return;

    /* Total static SMEM: 16384 + 3*8256 + 2*2048 + 2*1088 + 64 + 512 + 512 = 48,512 B (< 49,152 B) */
    __shared__ float s_S[kKdaHeadDim][32];       /* 16,384 B: persistent FP32 state tile [128, 32] */
    __shared__ float s_q[16][kKdaHeadDim + 1];   /*  8,256 B: q_s -> q_dec = q_hat * exp(G) */
    __shared__ float s_k[16][kKdaHeadDim + 1];   /*  8,256 B: k_s -> k_dec = k_hat * exp(G) */
    __shared__ float s_ki[16][kKdaHeadDim + 1];  /*  8,256 B: G -> k_inv -> k_end = k_hat * exp(G_end - G) */
    __shared__ float s_u[16][32];                /*  2,048 B: Phase 1 wsum, Phase 4 rhs, Phase 5 u_eff */
    __shared__ float s_y[16][32];                /*  2,048 B: Phase 4 qp */
    __shared__ float s_wy[16][17];               /*  1,088 B: A -> wy_T = (I + A)^(-1) */
    __shared__ float s_mqk[16][17];              /*  1,088 B: M_qk */
    __shared__ float s_beta[16];                 /*     64 B */
    __shared__ float s_glast[kKdaHeadDim];       /*    512 B: exp(G_end[j]) */
    __shared__ float s_emid[kKdaHeadDim];        /*    512 B: exp(0.5 * G_end[j]) */

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u; /* 0..3 */
    const uint32_t lane = tid & 31u; /* 0..31 */
    const uint32_t j0   = warp * 32u;

    const float rate = expf(__ldg(&a_log[h]));
    const float dtb  = __ldg(&dt_bias[static_cast<size_t>(h) * kKdaHeadDim + tid]);
    float* g_S_in  = ssm_state + static_cast<size_t>(h) * (kKdaHeadDim * kKdaHeadDim);
    float* g_S_dst = ssm_out ? (ssm_out + static_cast<size_t>(h) * (kKdaHeadDim * kKdaHeadDim)) : g_S_in;

    for (uint32_t vb = blockIdx.x; vb < 4u; vb += gridDim.x) {
        const uint32_t v0 = vb * 32u;

        /* Load S[:, v0..v0+31] ONCE before chunk loop */
#pragma unroll 4
        for (uint32_t j = j0; j < j0 + 32u; ++j) {
            s_S[j][lane] = g_S_in[static_cast<size_t>(j) * kKdaHeadDim + v0 + lane];
        }
        __syncthreads();

        for (uint32_t c0 = 0u; c0 < M; c0 += 16u) {
            const uint32_t clen = (M - c0 < 16u) ? (M - c0) : 16u;

            /* Phase 1a: Load q, k, f, accumulate G_cum[r, d], and warp-reduce ||q||^2, ||k||^2 */
            float gc = 0.0f;
            for (uint32_t r = 0u; r < clen; ++r) {
                const size_t hbase = (static_cast<size_t>(c0 + r) * nh + h) * kKdaHeadDim;
                const float qv = q_in[hbase + tid];
                const float kv = k_in[hbase + tid];
                const float fv = f_in[hbase + tid];
                gc += lower_bound * l33_sigmoid_f32(rate * (fv + dtb));

                s_q[r][tid]  = qv;
                s_k[r][tid]  = kv;
                s_ki[r][tid] = gc;

                const float qw = l33_warp_sum(qv * qv);
                const float kw = l33_warp_sum(kv * kv);
                if (lane == 0u) {
                    s_u[r][warp]      = qw;
                    s_u[r][warp + 4u] = kw;
                }
                if (tid == 0u) {
                    s_beta[r] = l33_sigmoid_f32(b_in[static_cast<size_t>(c0 + r) * nh + h]);
                }
            }
            const float g_mid = 0.5f * gc;
            const float emid  = expf(g_mid);
            s_emid[tid]  = emid;
            s_glast[tid] = emid * emid; /* exp(G_end[d]) */
            __syncthreads();

            /* Phase 1b: L2-normalize q & k and shift by g_mid (|dg| <= 40 -> 0 overflow/underflow!) */
            for (uint32_t r = 0u; r < clen; ++r) {
                const float q_sq = (s_u[r][0] + s_u[r][1]) + (s_u[r][2] + s_u[r][3]);
                const float k_sq = (s_u[r][4] + s_u[r][5]) + (s_u[r][6] + s_u[r][7]);
                const float iq   = rsqrtf(q_sq + 1e-6f) * kKdaInvSqrtD;
                const float ik   = rsqrtf(k_sq + 1e-6f);

                const float dg = s_ki[r][tid] - g_mid;
                const float ep = expf(dg);
                const float em = 1.0f / ep;
                const float qh = s_q[r][tid] * iq;
                const float kh = s_k[r][tid] * ik;

                s_q[r][tid]  = qh * ep; /* q_hat[r, d] * exp(G[r, d] - g_mid[d]) */
                s_k[r][tid]  = kh * ep; /* k_hat[r, d] * exp(G[r, d] - g_mid[d]) */
                s_ki[r][tid] = kh * em; /* k_hat[r, d] * exp(g_mid[d] - G[r, d]) */
            }
            __syncthreads();

            /* Phase 2: Compute A[r, i] (r > i) and M_qk[r, i] (r >= i) across all 128 threads */
            for (uint32_t idx = tid; idx < clen * clen; idx += 128u) {
                const uint32_t r = idx / clen;
                const uint32_t i = idx - r * clen;
                if (r >= i) {
                    float d_qk = 0.0f;
                    float d_kk = 0.0f;
                    if (r > i) {
#pragma unroll 4
                        for (uint32_t j = 0u; j < kKdaHeadDim; ++j) {
                            const float kij = s_ki[i][j];
                            d_qk = fmaf(s_q[r][j], kij, d_qk);
                            d_kk = fmaf(s_k[r][j], kij, d_kk);
                        }
                        s_wy[r][i] = -s_beta[r] * d_kk; /* store -A[r, i] directly for inversion! */
                    } else {
#pragma unroll 4
                        for (uint32_t j = 0u; j < kKdaHeadDim; ++j) {
                            d_qk = fmaf(s_q[r][j], s_ki[i][j], d_qk);
                        }
                        s_wy[r][i] = 1.0f;
                    }
                    s_mqk[r][i] = d_qk;
                } else {
                    s_wy[r][i]  = 0.0f;
                    s_mqk[r][i] = 0.0f;
                }
            }
            __syncthreads();

            /* Phase 3a: Invert unit lower-triangular (I + A) in-place into wy_T = s_wy (Warp 0 lanes 0..15) */
            if (tid < 16u) {
                for (uint32_t r = 2u; r < clen; ++r) {
                    float acc = 0.0f;
                    if (tid < r) {
                        acc = s_wy[r][tid];
                        for (uint32_t k = tid + 1u; k < r; ++k) {
                            acc = fmaf(s_wy[r][k], s_wy[k][tid], acc);
                        }
                    }
                    __syncwarp(0x0000FFFFu);
                    if (tid < r) s_wy[r][tid] = acc;
                    __syncwarp(0x0000FFFFu);
                }
            }
            /* Phase 3b: Rescale s_q -> q_dec, s_k -> k_dec, s_ki -> k_end in parallel across all 128 threads */
            const float em_d = s_emid[tid];
            for (uint32_t r = 0u; r < clen; ++r) {
                s_q[r][tid]  *= em_d; /* q_hat[r, d] * exp(G[r, d]) */
                s_k[r][tid]  *= em_d; /* k_hat[r, d] * exp(G[r, d]) */
                s_ki[r][tid] *= em_d; /* k_hat[r, d] * exp(G_end[d] - G[r, d]) */
            }
            __syncthreads();

            /* Phase 4: kp[r, col] = sum_j k_dec[r, j] * S[j, col], qp[r, col] = sum_j q_dec[r, j] * S[j, col].
             * Warp `warp` owns 4 chunk rows r0=warp, r1=warp+4, r2=warp+8, r3=warp+12 across all 32 V-cols. */
            const uint32_t r0 = warp;
            const uint32_t r1 = warp + 4u;
            const uint32_t r2 = warp + 8u;
            const uint32_t r3 = warp + 12u;
            const bool ok0 = (r0 < clen);
            const bool ok1 = (r1 < clen);
            const bool ok2 = (r2 < clen);
            const bool ok3 = (r3 < clen);

            float kp0 = 0.0f, kp1 = 0.0f, kp2 = 0.0f, kp3 = 0.0f;
            float qp0 = 0.0f, qp1 = 0.0f, qp2 = 0.0f, qp3 = 0.0f;
#pragma unroll 4
            for (uint32_t j = 0u; j < kKdaHeadDim; ++j) {
                const float sv = s_S[j][lane];
                if (ok0) { kp0 = fmaf(s_k[r0][j], sv, kp0); qp0 = fmaf(s_q[r0][j], sv, qp0); }
                if (ok1) { kp1 = fmaf(s_k[r1][j], sv, kp1); qp1 = fmaf(s_q[r1][j], sv, qp1); }
                if (ok2) { kp2 = fmaf(s_k[r2][j], sv, kp2); qp2 = fmaf(s_q[r2][j], sv, qp2); }
                if (ok3) { kp3 = fmaf(s_k[r3][j], sv, kp3); qp3 = fmaf(s_q[r3][j], sv, qp3); }
            }
            if (ok0) {
                const float vr = v_in[(static_cast<size_t>(c0 + r0) * nh + h) * kKdaHeadDim + v0 + lane];
                s_u[r0][lane] = s_beta[r0] * (vr - kp0);
                s_y[r0][lane] = qp0;
            }
            if (ok1) {
                const float vr = v_in[(static_cast<size_t>(c0 + r1) * nh + h) * kKdaHeadDim + v0 + lane];
                s_u[r1][lane] = s_beta[r1] * (vr - kp1);
                s_y[r1][lane] = qp1;
            }
            if (ok2) {
                const float vr = v_in[(static_cast<size_t>(c0 + r2) * nh + h) * kKdaHeadDim + v0 + lane];
                s_u[r2][lane] = s_beta[r2] * (vr - kp2);
                s_y[r2][lane] = qp2;
            }
            if (ok3) {
                const float vr = v_in[(static_cast<size_t>(c0 + r3) * nh + h) * kKdaHeadDim + v0 + lane];
                s_u[r3][lane] = s_beta[r3] * (vr - kp3);
                s_y[r3][lane] = qp3;
            }
            __syncthreads();

            /* Phase 5: u_eff = wy_T @ rhs; y[t, col] = qp[t, col] + sum_{i<=t} M_qk[t, i] * u_eff[i, col] */
            float ue0 = 0.0f, ue1 = 0.0f, ue2 = 0.0f, ue3 = 0.0f;
            if (ok0) { for (uint32_t i = 0u; i <= r0; ++i) ue0 = fmaf(s_wy[r0][i], s_u[i][lane], ue0); }
            if (ok1) { for (uint32_t i = 0u; i <= r1; ++i) ue1 = fmaf(s_wy[r1][i], s_u[i][lane], ue1); }
            if (ok2) { for (uint32_t i = 0u; i <= r2; ++i) ue2 = fmaf(s_wy[r2][i], s_u[i][lane], ue2); }
            if (ok3) { for (uint32_t i = 0u; i <= r3; ++i) ue3 = fmaf(s_wy[r3][i], s_u[i][lane], ue3); }
            __syncthreads();

            if (ok0) s_u[r0][lane] = ue0;
            if (ok1) s_u[r1][lane] = ue1;
            if (ok2) s_u[r2][lane] = ue2;
            if (ok3) s_u[r3][lane] = ue3;
            __syncthreads();

            if (y_out != nullptr) {
                if (ok0) {
                    float yv = s_y[r0][lane];
                    for (uint32_t i = 0u; i <= r0; ++i) yv = fmaf(s_mqk[r0][i], s_u[i][lane], yv);
                    y_out[(static_cast<size_t>(c0 + r0) * nh + h) * kKdaHeadDim + v0 + lane] = yv;
                }
                if (ok1) {
                    float yv = s_y[r1][lane];
                    for (uint32_t i = 0u; i <= r1; ++i) yv = fmaf(s_mqk[r1][i], s_u[i][lane], yv);
                    y_out[(static_cast<size_t>(c0 + r1) * nh + h) * kKdaHeadDim + v0 + lane] = yv;
                }
                if (ok2) {
                    float yv = s_y[r2][lane];
                    for (uint32_t i = 0u; i <= r2; ++i) yv = fmaf(s_mqk[r2][i], s_u[i][lane], yv);
                    y_out[(static_cast<size_t>(c0 + r2) * nh + h) * kKdaHeadDim + v0 + lane] = yv;
                }
                if (ok3) {
                    float yv = s_y[r3][lane];
                    for (uint32_t i = 0u; i <= r3; ++i) yv = fmaf(s_mqk[r3][i], s_u[i][lane], yv);
                    y_out[(static_cast<size_t>(c0 + r3) * nh + h) * kKdaHeadDim + v0 + lane] = yv;
                }
            }

            /* Phase 6: Update state S[j, col] = S[j, col] * exp(G_end[j]) + sum_r k_end[r, j] * u_eff[r, col] */
#pragma unroll 2
            for (uint32_t j = j0; j < j0 + 32u; ++j) {
                float sv = s_S[j][lane] * s_glast[j];
                for (uint32_t r = 0u; r < clen; ++r) {
                    sv = fmaf(s_ki[r][j], s_u[r][lane], sv);
                }
                s_S[j][lane] = sv;
            }
            __syncthreads();
        }

        /* Store updated S[:, v0..v0+31] ONCE after all chunks */
#pragma unroll 4
        for (uint32_t j = j0; j < j0 + 32u; ++j) {
            g_S_dst[static_cast<size_t>(j) * kKdaHeadDim + v0 + lane] = s_S[j][lane];
        }
        __syncthreads();
    }
}

/* ============================================================================
 * 2. CSA-MLA (9 Layers {7,15,23,31,39,47,55,63,71}, 64H, q_lora=1536, kv_lora=512,
 *             qk_nope=128, qk_rope=64, v_dim=128, scale=1/sqrt(192))
 * ============================================================================ */

/* 2A. Interleaved RoPE (theta=2e7):
 *     - Trailing-64 on q_b [M, H_loc, 192] : pe_offset=128, head_stride=192, rope_dim=64
 *     - Trailing-64 on k_pe [M, 1, 576]    : pe_offset=512, head_stride=576, rope_dim=64 (or pe_offset=0, stride=64)
 *     - Leading-64 on CSA Q_ix [M, 32, 128]: pe_offset=0,   head_stride=128, rope_dim=64
 *     Grid: dim3((num_heads + 3) / 4, M), Block: 128 (4 heads x 32 pairs). */
__global__ __launch_bounds__(128, 4)
void k_l33_rope_interleaved(
    float*         __restrict__ x,          /* [M, num_heads, head_stride] rotated in-place */
    const float*   __restrict__ inv_freqs,  /* [rope_dim/2] nullable */
    uint32_t M, uint32_t num_heads, uint32_t head_stride,
    uint32_t pe_offset, uint32_t rope_dim,
    uint32_t pos0_host,
    const int32_t* __restrict__ d_pos_dev = nullptr,
    float theta = kRopeTheta)
{
    BE_PDL_ENTRY();
    const uint32_t m    = blockIdx.y;
    const uint32_t h    = blockIdx.x * 4u + (threadIdx.x >> 5u);
    const uint32_t lane = threadIdx.x & 31u;
    if (m >= M || h >= num_heads) return;

    const uint32_t half_r = rope_dim >> 1u;
    const uint32_t pos    = (d_pos_dev ? static_cast<uint32_t>(d_pos_dev[0]) : pos0_host) + m;
    float* xp = x + (static_cast<size_t>(m) * num_heads + h) * head_stride + pe_offset;

    for (uint32_t pair = lane; pair < half_r; pair += 32u) {
        const double inv = inv_freqs ? static_cast<double>(__ldg(&inv_freqs[pair]))
                                     : l33_rope_inv_freq_d(pair, rope_dim, theta);
        float s, c;
        l33_rope_sincosf(static_cast<double>(pos) * inv, &s, &c);
        const float xe = xp[pair * 2u + 0u];
        const float xo = xp[pair * 2u + 1u];
        xp[pair * 2u + 0u] = xe * c - xo * s;
        xp[pair * 2u + 1u] = xo * c + xe * s;
    }
}

/* 2B. Latent KV Cache Append Helpers (BF16 & FP8 E4M3 group-32; supports linear & circular SWA ring) */

/* BF16 latent KV write: stores c_kv [M, 512] & k_pe [M, 64] at slot = ring_cap ? (pos % ring_cap) : pos.
 * Grid: dim3(1, M), Block: 256. */
__global__ __launch_bounds__(256, 4)
void k_l33_mla_kv_write_bf16(
    const float*   __restrict__ c_kv_in,    /* [M, c_in_stride] (reads 0..511) */
    const float*   __restrict__ k_pe_in,    /* [M, k_in_stride] (reads 0..63) */
    __nv_bfloat16* __restrict__ c_kv_cache, /* [max_ctx, c_out_stride] */
    __nv_bfloat16* __restrict__ k_pe_cache, /* [max_ctx, k_out_stride] */
    uint32_t M, uint32_t pos0_host, uint32_t ring_cap,
    const int32_t* __restrict__ d_pos_dev    = nullptr,
    uint32_t c_in_stride  = kMlaKvLora,
    uint32_t k_in_stride  = kMlaQkRope,
    uint32_t c_out_stride = kMlaKvLora,
    uint32_t k_out_stride = kMlaQkRope)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.y;
    if (m >= M) return;
    const uint32_t pos  = (d_pos_dev ? static_cast<uint32_t>(d_pos_dev[0]) : pos0_host) + m;
    const uint32_t slot = (ring_cap > 0u) ? (pos % ring_cap) : pos;

    const float* cs = c_kv_in + static_cast<size_t>(m) * c_in_stride;
    __nv_bfloat16* cd = c_kv_cache + static_cast<size_t>(slot) * c_out_stride;
    for (uint32_t i = threadIdx.x; i < kMlaKvLora; i += 256u) {
        cd[i] = __float2bfloat16_rn(cs[i]);
    }
    if (threadIdx.x < kMlaQkRope) {
        const float* ks = k_pe_in + static_cast<size_t>(m) * k_in_stride;
        __nv_bfloat16* kd = k_pe_cache + static_cast<size_t>(slot) * k_out_stride;
        kd[threadIdx.x] = __float2bfloat16_rn(ks[threadIdx.x]);
    }
}

/* FP8 E4M3 group-32 latent KV write: quantizes c_kv [M, 512] -> uint8[512] + scale[16],
 * and k_pe [M, 64] -> uint8[64] + scale[2] (or BF16 if k_pe_fp8 == nullptr && k_pe_bf16 != nullptr).
 * Grid: dim3(18, M) (16 warps for c_kv + 2 warps for k_pe), Block: 32. */
__global__ __launch_bounds__(32, 8)
void k_l33_mla_kv_write_fp8(
    const float*   __restrict__ c_kv_in,      /* [M, c_in_stride] */
    const float*   __restrict__ k_pe_in,      /* [M, k_in_stride] */
    uint8_t*       __restrict__ c_kv_fp8,     /* [max_ctx, 512] */
    float*         __restrict__ c_kv_scale,   /* [max_ctx, 16] */
    uint8_t*       __restrict__ k_pe_fp8,     /* [max_ctx, 64] (nullable -> writes k_pe_bf16) */
    float*         __restrict__ k_pe_scale,   /* [max_ctx, 2]  (nullable if k_pe_fp8 == nullptr) */
    __nv_bfloat16* __restrict__ k_pe_bf16,    /* [max_ctx, 64] (optional lossless BF16 k_pe) */
    uint32_t M, uint32_t pos0_host, uint32_t ring_cap,
    const int32_t* __restrict__ d_pos_dev   = nullptr,
    uint32_t c_in_stride = kMlaKvLora,
    uint32_t k_in_stride = kMlaQkRope)
{
    BE_PDL_ENTRY();
    const uint32_t g    = blockIdx.x;
    const uint32_t m    = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    if (m >= M || g >= 18u) return;

    const uint32_t pos  = (d_pos_dev ? static_cast<uint32_t>(d_pos_dev[0]) : pos0_host) + m;
    const uint32_t slot = (ring_cap > 0u) ? (pos % ring_cap) : pos;

    if (g < 16u) {
        const uint32_t col = g * 32u + lane;
        const float v      = c_kv_in[static_cast<size_t>(m) * c_in_stride + col];
        const float amax   = l33_warp_max(fabsf(v));
        const float sc     = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
        const float inv    = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
        c_kv_fp8[static_cast<size_t>(slot) * kMlaKvLora + col] = l33_f32_to_fp8_e4m3(v * inv);
        if (lane == 0u) c_kv_scale[static_cast<size_t>(slot) * 16ULL + g] = sc;
    } else {
        const uint32_t kg  = g - 16u;
        const uint32_t col = kg * 32u + lane;
        const float v      = k_pe_in[static_cast<size_t>(m) * k_in_stride + col];
        if (k_pe_fp8 != nullptr && k_pe_scale != nullptr) {
            const float amax = l33_warp_max(fabsf(v));
            const float sc   = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
            const float inv  = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
            k_pe_fp8[static_cast<size_t>(slot) * kMlaQkRope + col] = l33_f32_to_fp8_e4m3(v * inv);
            if (lane == 0u) k_pe_scale[static_cast<size_t>(slot) * 2ULL + kg] = sc;
        } else if (k_pe_bf16 != nullptr) {
            k_pe_bf16[static_cast<size_t>(slot) * kMlaQkRope + col] = __float2bfloat16_rn(v);
        }
    }
}

/* 2C. Vectorized 128-bit Streaming MLA Q Absorption:
 *     q_abs[m, h, r] = sum_{d=0..127} q_nope[m, h, d] * w_kc[h, d, r].
 *     w_kc layout: [H_loc, 128, 512] BF16 (contiguous along r=0..511!).
 *     Grid: dim3(4, H_loc, (M + 3) / 4), Block: 128:
 *       - 16 col_lanes x 8 BF16s = 128 contiguous cols via non-volatile LDG.128.L1::no_allocate!
 *       - 8 k_grps split d=0..127 into 8x16 rows, then fixed-order SMEM reduction -> 0-ULP M=1 == M>1! */
__global__ __launch_bounds__(128, 4)
void k_l33_mla_q_absorb(
    const float*         __restrict__ q_in,   /* [M, H_loc, q_head_stride] (reads 0..127 = q_nope) */
    const __nv_bfloat16* __restrict__ w_kc,   /* [H_loc, 128, 512] BF16 */
    float*               __restrict__ q_abs,  /* [M, H_loc, 512] FP32 */
    uint32_t M, uint32_t H_loc,
    uint32_t q_head_stride = kMlaQkHead)
{
    BE_PDL_ENTRY();
    const uint32_t r_base = blockIdx.x * 128u;
    const uint32_t h      = blockIdx.y;
    const uint32_t m0     = blockIdx.z * 4u;
    if (h >= H_loc || m0 >= M || r_base >= kMlaKvLora) return;

    __shared__ float s_qn[4][kMlaQkNope];      /* 2,048 B */
    __shared__ float s_red[8][128];            /* 4,096 B -> 6,144 B total */

    const uint32_t tid      = threadIdx.x;
    const uint32_t col_lane = tid & 15u;       /* 0..15 -> 8 BF16 cols */
    const uint32_t k_grp    = tid >> 4u;       /* 0..7  -> 16 d rows */
    const uint32_t m_cnt    = (M - m0 < 4u) ? (M - m0) : 4u;

    s_qn[0][tid] = q_in[(static_cast<size_t>(m0 + 0u) * H_loc + h) * q_head_stride + tid];
    if (m_cnt > 1u) s_qn[1][tid] = q_in[(static_cast<size_t>(m0 + 1u) * H_loc + h) * q_head_stride + tid];
    if (m_cnt > 2u) s_qn[2][tid] = q_in[(static_cast<size_t>(m0 + 2u) * H_loc + h) * q_head_stride + tid];
    if (m_cnt > 3u) s_qn[3][tid] = q_in[(static_cast<size_t>(m0 + 3u) * H_loc + h) * q_head_stride + tid];
    __syncthreads();

    const __nv_bfloat16* w_head = w_kc + static_cast<size_t>(h) * (kMlaQkNope * kMlaKvLora) + r_base + (col_lane << 3u);
    const uint32_t d_beg = k_grp * 16u;

    if (m_cnt == 1u) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
#pragma unroll 4
        for (uint32_t d = d_beg; d < d_beg + 16u; ++d) {
            const uint4 wv = l33_ld_stream_u4(w_head + static_cast<size_t>(d) * kMlaKvLora);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
            const float q0 = s_qn[0][d];
            a0 = fmaf(q0, f0.x, a0); a1 = fmaf(q0, f0.y, a1);
            a2 = fmaf(q0, f1.x, a2); a3 = fmaf(q0, f1.y, a3);
            a4 = fmaf(q0, f2.x, a4); a5 = fmaf(q0, f2.y, a5);
            a6 = fmaf(q0, f3.x, a6); a7 = fmaf(q0, f3.y, a7);
        }
        float* sr = &s_red[k_grp][col_lane << 3u];
        sr[0] = a0; sr[1] = a1; sr[2] = a2; sr[3] = a3;
        sr[4] = a4; sr[5] = a5; sr[6] = a6; sr[7] = a7;
        __syncthreads();
        const float sum = ((s_red[0][tid] + s_red[1][tid]) + (s_red[2][tid] + s_red[3][tid])) +
                          ((s_red[4][tid] + s_red[5][tid]) + (s_red[6][tid] + s_red[7][tid]));
        q_abs[(static_cast<size_t>(m0) * H_loc + h) * kMlaKvLora + r_base + tid] = sum;
        return;
    }

    for (uint32_t mb = 0u; mb < m_cnt; ++mb) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
#pragma unroll 4
        for (uint32_t d = d_beg; d < d_beg + 16u; ++d) {
            const uint4 wv = l33_ld_stream_u4(w_head + static_cast<size_t>(d) * kMlaKvLora);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
            const float qm = s_qn[mb][d];
            a0 = fmaf(qm, f0.x, a0); a1 = fmaf(qm, f0.y, a1);
            a2 = fmaf(qm, f1.x, a2); a3 = fmaf(qm, f1.y, a3);
            a4 = fmaf(qm, f2.x, a4); a5 = fmaf(qm, f2.y, a5);
            a6 = fmaf(qm, f3.x, a6); a7 = fmaf(qm, f3.y, a7);
        }
        float* sr = &s_red[k_grp][col_lane << 3u];
        sr[0] = a0; sr[1] = a1; sr[2] = a2; sr[3] = a3;
        sr[4] = a4; sr[5] = a5; sr[6] = a6; sr[7] = a7;
        __syncthreads();
        const float sum = ((s_red[0][tid] + s_red[1][tid]) + (s_red[2][tid] + s_red[3][tid])) +
                          ((s_red[4][tid] + s_red[5][tid]) + (s_red[6][tid] + s_red[7][tid]));
        q_abs[(static_cast<size_t>(m0 + mb) * H_loc + h) * kMlaKvLora + r_base + tid] = sum;
        __syncthreads();
    }
}

__global__ __launch_bounds__(128, 4)
void k_l33_mla_q_absorb_f32w(
    const float* __restrict__ q_in,   /* [M, H_loc, q_head_stride] */
    const float* __restrict__ w_kc,   /* [H_loc, 128, 512] FP32 */
    float*       __restrict__ q_abs,  /* [M, H_loc, 512] FP32 */
    uint32_t M, uint32_t H_loc,
    uint32_t q_head_stride = kMlaQkHead)
{
    const uint32_t r  = blockIdx.x * 128u + threadIdx.x;
    const uint32_t h  = blockIdx.y;
    const uint32_t m0 = blockIdx.z * 4u;
    if (h >= H_loc || m0 >= M) return;

    __shared__ float s_qn[4][kMlaQkNope];
    const bool ok1 = (m0 + 1u < M);
    const bool ok2 = (m0 + 2u < M);
    const bool ok3 = (m0 + 3u < M);

    const uint32_t tid = threadIdx.x;
    s_qn[0][tid] = q_in[(static_cast<size_t>(m0 + 0u) * H_loc + h) * q_head_stride + tid];
    if (ok1) s_qn[1][tid] = q_in[(static_cast<size_t>(m0 + 1u) * H_loc + h) * q_head_stride + tid];
    if (ok2) s_qn[2][tid] = q_in[(static_cast<size_t>(m0 + 2u) * H_loc + h) * q_head_stride + tid];
    if (ok3) s_qn[3][tid] = q_in[(static_cast<size_t>(m0 + 3u) * H_loc + h) * q_head_stride + tid];
    __syncthreads();

    if (r >= kMlaKvLora) return;
    const float* w = w_kc + static_cast<size_t>(h) * (kMlaQkNope * kMlaKvLora) + r;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll 4
    for (uint32_t d = 0u; d < kMlaQkNope; ++d) {
        const float wv = __ldg(&w[static_cast<size_t>(d) * kMlaKvLora]);
        a0 = fmaf(s_qn[0][d], wv, a0);
        if (ok1) a1 = fmaf(s_qn[1][d], wv, a1);
        if (ok2) a2 = fmaf(s_qn[2][d], wv, a2);
        if (ok3) a3 = fmaf(s_qn[3][d], wv, a3);
    }
    q_abs[(static_cast<size_t>(m0 + 0u) * H_loc + h) * kMlaKvLora + r] = a0;
    if (ok1) q_abs[(static_cast<size_t>(m0 + 1u) * H_loc + h) * kMlaKvLora + r] = a1;
    if (ok2) q_abs[(static_cast<size_t>(m0 + 2u) * H_loc + h) * kMlaKvLora + r] = a2;
    if (ok3) q_abs[(static_cast<size_t>(m0 + 3u) * H_loc + h) * kMlaKvLora + r] = a3;
}

/* 2D. BailingCSAIndexer 4-Token Block Pooling + LayerNorm + Leading-64 Interleaved RoPE.
 *     Per 4-token block `blk`:
 *       w_j[d]    = softmax_{j=0..3}(wk_gate[4*blk+j, d] + ape[j, d])
 *       pooled[d] = sum_{j=0..3} w_j[d] * wk[4*blk+j, d]
 *       ln[d]     = ((pooled[d] - mean) * rsqrt(var + 1e-6f)) * k_norm_w[d] + k_norm_b[d]
 *       K_blk[blk, 0..63]   = InterleavedRoPE(ln[0..63], pos = 4 * blk, theta = 2e7)
 *       K_blk[blk, 64..127] = ln[64..127]
 */

/* Helper device block-pool body (128 threads = 1 block) */
static __device__ __forceinline__ void l33_csa_pool4_emit_block(
    float k0, float k1, float k2, float k3,
    float kg0, float kg1, float kg2, float kg3,
    float ape0, float ape1, float ape2, float ape3,
    float lnw, float lnb,
    uint32_t blk, float eps, float rope_theta,
    float* __restrict__ k_blk_dst,
    float* s_ln, float* s_red)
{
    const uint32_t d    = threadIdx.x;
    const uint32_t warp = d >> 5u;
    const uint32_t lane = d & 31u;

    const float g0 = kg0 + ape0;
    const float g1 = kg1 + ape1;
    const float g2 = kg2 + ape2;
    const float g3 = kg3 + ape3;
    const float gm = fmaxf(fmaxf(g0, g1), fmaxf(g2, g3));
    const float e0 = expf(g0 - gm);
    const float e1 = expf(g1 - gm);
    const float e2 = expf(g2 - gm);
    const float e3 = expf(g3 - gm);
    const float inv_z = 1.0f / (e0 + e1 + e2 + e3);
    const float pooled = (k0 * e0 + k1 * e1 + k2 * e2 + k3 * e3) * inv_z;

    /* Exact LayerNorm across 128 dims (mean + variance) */
    const float ws = l33_warp_sum(pooled);
    if (lane == 0u) s_red[warp] = ws;
    __syncthreads();
    const float mean = ((s_red[0] + s_red[1]) + (s_red[2] + s_red[3])) * (1.0f / 128.0f);
    __syncthreads();

    const float diff = pooled - mean;
    const float vs   = l33_warp_sum(diff * diff);
    if (lane == 0u) s_red[warp] = vs;
    __syncthreads();
    const float var = ((s_red[0] + s_red[1]) + (s_red[2] + s_red[3])) * (1.0f / 128.0f);
    __syncthreads();

    s_ln[d] = diff * rsqrtf(var + eps) * lnw + lnb;
    __syncthreads();

    /* Leading-64 interleaved RoPE at pos = 4 * blk */
    float out_v = s_ln[d];
    if (d < kMlaQkRope) {
        const uint32_t pair = d >> 1u;
        const double inv = l33_rope_inv_freq_d(pair, kMlaQkRope, rope_theta);
        float s, c;
        l33_rope_sincosf(static_cast<double>(blk * kCsaBlockSize) * inv, &s, &c);
        const float xe = s_ln[pair * 2u + 0u];
        const float xo = s_ln[pair * 2u + 1u];
        out_v = ((d & 1u) == 0u) ? (xe * c - xo * s) : (xo * c + xe * s);
    }
    k_blk_dst[static_cast<size_t>(blk) * kCsaIdxDim + d] = out_v;
    __syncthreads();
}

/* Parallel 1-CTA-per-block CSA block pooling (for prefill / complete 4-token blocks).
 * Grid: n_blks CTAs, Block: 128 threads. Block b reads wk[4*b..4*b+3] & writes K_blk[blk0 + b]. */
__global__ __launch_bounds__(128, 4)
void k_l33_csa_pool_block4(
    const float* __restrict__ wk,          /* [4 * n_blks, 128] */
    const float* __restrict__ wk_gate,     /* [4 * n_blks, 128] */
    const float* __restrict__ ape,         /* [4, 128] */
    const float* __restrict__ k_norm_w,    /* [128] */
    const float* __restrict__ k_norm_b,    /* [128] */
    float*       __restrict__ k_blk_cache, /* [max_blocks, 128] */
    uint32_t blk0, uint32_t n_blks, uint32_t max_blocks,
    float eps = kRmsEps,
    float rope_theta = kRopeTheta)
{
    BE_PDL_ENTRY();
    const uint32_t b = blockIdx.x;
    const uint32_t d = threadIdx.x;
    if (b >= n_blks || d >= kCsaIdxDim) return;
    const uint32_t blk = blk0 + b;
    if (blk >= max_blocks) return;

    __shared__ float s_ln[kCsaIdxDim];
    __shared__ float s_red[4];

    const size_t m0 = static_cast<size_t>(b) * 4ULL;
    const float k0  = __ldg(&wk[(m0 + 0ULL) * kCsaIdxDim + d]);
    const float k1  = __ldg(&wk[(m0 + 1ULL) * kCsaIdxDim + d]);
    const float k2  = __ldg(&wk[(m0 + 2ULL) * kCsaIdxDim + d]);
    const float k3  = __ldg(&wk[(m0 + 3ULL) * kCsaIdxDim + d]);
    const float kg0 = __ldg(&wk_gate[(m0 + 0ULL) * kCsaIdxDim + d]);
    const float kg1 = __ldg(&wk_gate[(m0 + 1ULL) * kCsaIdxDim + d]);
    const float kg2 = __ldg(&wk_gate[(m0 + 2ULL) * kCsaIdxDim + d]);
    const float kg3 = __ldg(&wk_gate[(m0 + 3ULL) * kCsaIdxDim + d]);
    const float ape0 = __ldg(&ape[0ULL * kCsaIdxDim + d]);
    const float ape1 = __ldg(&ape[1ULL * kCsaIdxDim + d]);
    const float ape2 = __ldg(&ape[2ULL * kCsaIdxDim + d]);
    const float ape3 = __ldg(&ape[3ULL * kCsaIdxDim + d]);
    const float lnw  = k_norm_w ? __ldg(&k_norm_w[d]) : 1.0f;
    const float lnb  = k_norm_b ? __ldg(&k_norm_b[d]) : 0.0f;

    l33_csa_pool4_emit_block(
        k0, k1, k2, k3, kg0, kg1, kg2, kg3, ape0, ape1, ape2, ape3,
        lnw, lnb, blk, eps, rope_theta, k_blk_cache, s_ln, s_red);
}

/* Streaming CSA block pooling (handles arbitrary pos0 & M=1..max_m with [4, 128] staging buffers,
 * CUDA-Graph safe via d_pos_dev). Grid: 1, Block: 128. */
__global__ __launch_bounds__(128, 4)
void k_l33_csa_pool_block4_stream(
    const float*   __restrict__ wk,          /* [M, 128] */
    const float*   __restrict__ wk_gate,     /* [M, 128] */
    const float*   __restrict__ ape,         /* [4, 128] */
    const float*   __restrict__ k_norm_w,    /* [128] */
    const float*   __restrict__ k_norm_b,    /* [128] */
    float*         __restrict__ k_stage,     /* [4, 128] partial block staging */
    float*         __restrict__ kg_stage,    /* [4, 128] partial block staging */
    float*         __restrict__ k_blk_cache, /* [max_blocks, 128] */
    uint32_t pos0_host, uint32_t M, uint32_t max_blocks,
    const int32_t* __restrict__ d_pos_dev = nullptr,
    float eps = kRmsEps,
    float rope_theta = kRopeTheta,
    float*         __restrict__ k_stage_snap  = nullptr, /* optional [M-1, 4, 128] */
    float*         __restrict__ kg_stage_snap = nullptr) /* optional [M-1, 4, 128] */
{
    BE_PDL_ENTRY();
    const uint32_t d = threadIdx.x;
    if (d >= kCsaIdxDim || M == 0u) return;

    __shared__ float s_ln[kCsaIdxDim];
    __shared__ float s_red[4];

    const uint32_t pos0 = d_pos_dev ? static_cast<uint32_t>(d_pos_dev[0]) : pos0_host;
    const float ape0 = __ldg(&ape[0ULL * kCsaIdxDim + d]);
    const float ape1 = __ldg(&ape[1ULL * kCsaIdxDim + d]);
    const float ape2 = __ldg(&ape[2ULL * kCsaIdxDim + d]);
    const float ape3 = __ldg(&ape[3ULL * kCsaIdxDim + d]);
    const float lnw  = k_norm_w ? __ldg(&k_norm_w[d]) : 1.0f;
    const float lnb  = k_norm_b ? __ldg(&k_norm_b[d]) : 0.0f;

    for (uint32_t m = 0u; m < M; ++m) {
        const uint32_t pos  = pos0 + m;
        const uint32_t slot = pos & 3u;
        k_stage [static_cast<size_t>(slot) * kCsaIdxDim + d] = wk     [static_cast<size_t>(m) * kCsaIdxDim + d];
        kg_stage[static_cast<size_t>(slot) * kCsaIdxDim + d] = wk_gate[static_cast<size_t>(m) * kCsaIdxDim + d];
        __syncthreads();

        if (slot == 3u) {
            const uint32_t blk = pos >> 2u;
            if (blk < max_blocks) {
                const float k0  = k_stage [0ULL * kCsaIdxDim + d];
                const float k1  = k_stage [1ULL * kCsaIdxDim + d];
                const float k2  = k_stage [2ULL * kCsaIdxDim + d];
                const float k3  = k_stage [3ULL * kCsaIdxDim + d];
                const float kg0 = kg_stage[0ULL * kCsaIdxDim + d];
                const float kg1 = kg_stage[1ULL * kCsaIdxDim + d];
                const float kg2 = kg_stage[2ULL * kCsaIdxDim + d];
                const float kg3 = kg_stage[3ULL * kCsaIdxDim + d];
                l33_csa_pool4_emit_block(
                    k0, k1, k2, k3, kg0, kg1, kg2, kg3, ape0, ape1, ape2, ape3,
                    lnw, lnb, blk, eps, rope_theta, k_blk_cache, s_ln, s_red);
            }
        }
        if (k_stage_snap != nullptr && kg_stage_snap != nullptr && m + 1u < M) {
            float* ks  = k_stage_snap  + static_cast<size_t>(m) * (4ULL * kCsaIdxDim);
            float* kgs = kg_stage_snap + static_cast<size_t>(m) * (4ULL * kCsaIdxDim);
#pragma unroll
            for (uint32_t sl = 0u; sl < 4u; ++sl) {
                ks [static_cast<size_t>(sl) * kCsaIdxDim + d] = k_stage [static_cast<size_t>(sl) * kCsaIdxDim + d];
                kgs[static_cast<size_t>(sl) * kCsaIdxDim + d] = kg_stage[static_cast<size_t>(sl) * kCsaIdxDim + d];
            }
        }
    }
}

/* 2E. BailingCSAIndexer Scoring & Exact Deterministic Radix Top-512 Selection.
 *     When total_len >= 2052:
 *       score[m, b] = sum_{h=0..31} max(dot(Q_ix[m, h], K_blk[b]), 0) * idx_w[m, h]
 *       (raw FP32 idx_w, NO extra 1/sqrt scale!), selects exact top-512 blocks in
 *       strictly ascending block index order with lowest-index tie-breaking! */

/* Sortable IEEE-754 unsigned key: +0/-0 tie at 0x80000000u, NaNs rank below -inf at 0. */
static __device__ __forceinline__ uint32_t l33_csa_score_key(float score) {
    const uint32_t u   = __float_as_uint(score);
    const uint32_t mag = u & 0x7FFFFFFFu;
    if (mag > 0x7F800000u) return 0u;
    if (mag == 0u) return 0x80000000u;
    return u ^ ((u >> 31u) ? 0xFFFFFFFFu : 0x80000000u);
}

static __device__ __forceinline__ bool l33_csa_refine_bin(
    const int* hist, int shift, uint32_t& cutoff, int& need)
{
    for (int bin = 255; bin >= 0; --bin) {
        const int count = hist[bin];
        if (count >= need) {
            cutoff |= static_cast<uint32_t>(bin) << shift;
            return count == need;
        }
        need -= count;
    }
    return false;
}

template <bool Write>
static __device__ __forceinline__ void l33_csa_scan_range(
    const float* sc, int32_t* dst, uint32_t begin, uint32_t end, uint32_t lane,
    uint32_t cutoff, int need, int& higher, int& tied)
{
    const uint32_t earlier = (1u << lane) - 1u;
    for (uint32_t base = begin; base < end; base += 32u) {
        const uint32_t b   = base + lane;
        const uint32_t key = (b < end) ? l33_csa_score_key(sc[b]) : 0u;
        const uint32_t gt  = __ballot_sync(0xFFFFFFFFu, key > cutoff);
        const uint32_t eq  = __ballot_sync(0xFFFFFFFFu, (b < end) && (key == cutoff));
        if constexpr (Write) {
            const int before = tied + __popc(eq & earlier);
            if (key > cutoff || ((b < end) && (key == cutoff) && (before < need))) {
                const int pos = higher + __popc(gt & earlier) + ((before < need) ? before : need);
                dst[pos] = static_cast<int32_t>(b);
            }
        }
        higher += __popc(gt);
        tied   += __popc(eq);
    }
}

static __device__ __forceinline__ void l33_csa_radix_select_topk512_block256(
    const float* __restrict__ sc,
    int32_t*     __restrict__ dst,
    uint32_t n_blks)
{
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;

    __shared__ int      hist[256];
    __shared__ uint32_t cutoff;
    __shared__ int      need;
    __shared__ int      done;
    __shared__ int      n_higher[8];
    __shared__ int      n_tied[8];

    if (tid == 0u) {
        cutoff = 0u;
        need   = static_cast<int>(kCsaTopKBlocks);
    }
    uint32_t mask = 0u;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        const uint32_t prefix = cutoff;
        for (uint32_t b = tid; b < n_blks; b += 256u) {
            const uint32_t key = l33_csa_score_key(sc[b]);
            if ((key & mask) == prefix) {
                const uint32_t bin = (key >> shift) & 255u;
                atomicAdd(&hist[bin], 1);
            }
        }
        __syncthreads();
        if (tid == 0u) done = l33_csa_refine_bin(hist, shift, cutoff, need) ? 1 : 0;
        __syncthreads();
        if (done != 0) break;
        mask |= 255u << shift;
    }

    const uint32_t begin = (n_blks * warp) / 8u;
    const uint32_t end   = (n_blks * (warp + 1u)) / 8u;
    int higher = 0, tied = 0;
    l33_csa_scan_range<false>(sc, dst, begin, end, lane, cutoff, need, higher, tied);
    if (lane == 0u) {
        n_higher[warp] = higher;
        n_tied[warp]   = tied;
    }
    __syncthreads();
    higher = 0;
    tied   = 0;
    for (uint32_t w = 0u; w < warp; ++w) {
        higher += n_higher[w];
        tied   += n_tied[w];
    }
    l33_csa_scan_range<true>(sc, dst, begin, end, lane, cutoff, need, higher, tied);
}

/* Single-launch fused CSA block scorer + exact radix top-512 selector.
 * Grid: M CTAs, Block: 256 threads (8 warps score blocks in parallel, then select top-512).
 * Set apply_q_rope=true to apply leading-64 interleaved RoPE to Q_ix on the fly without mutating Q_ix. */
__global__ __launch_bounds__(256, 2)
void k_l33_csa_score_topk512(
    const float*   __restrict__ q_ix,        /* [M, 32, 128] */
    const float*   __restrict__ idx_w,       /* [M, 32] raw FP32 weights (NO extra 1/sqrt scale!) */
    const float*   __restrict__ k_blk_cache, /* [max_blocks, 128] */
    float*         __restrict__ idx_scores,  /* [M, max_blocks] scratch / output scores */
    int32_t*       __restrict__ topk_blk,    /* [M, 512] selected block indices (ascending) */
    uint32_t pos0_host, uint32_t M, uint32_t max_blocks,
    const int32_t* __restrict__ d_pos_dev = nullptr,
    uint32_t apply_q_rope = 0u,
    float rope_theta = kRopeTheta)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.x;
    if (m >= M) return;

    const uint32_t pos   = (d_pos_dev ? static_cast<uint32_t>(d_pos_dev[0]) : pos0_host) + m;
    const uint32_t total = pos + 1u;
    if (total < kCsaSparseThreshold) return;

    const uint32_t complete_blks = total >> 2u;
    const uint32_t n_blks = (complete_blks < max_blocks) ? complete_blks : max_blocks;
    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5u;
    const uint32_t lane   = tid & 31u;

    /* Precompute optional leading-64 RoPE cos/sin BEFORE inner loop to keep registers minimal */
    float s0 = 0.0f, c0 = 1.0f, s1 = 0.0f, c1 = 1.0f;
    if (apply_q_rope != 0u && lane < 16u) {
        const double inv0 = l33_rope_inv_freq_d(lane * 2u + 0u, kMlaQkRope, rope_theta);
        const double inv1 = l33_rope_inv_freq_d(lane * 2u + 1u, kMlaQkRope, rope_theta);
        l33_rope_sincosf(static_cast<double>(pos) * inv0, &s0, &c0);
        l33_rope_sincosf(static_cast<double>(pos) * inv1, &s1, &c1);
    }

    const float* qm = q_ix  + static_cast<size_t>(m) * (kCsaIdxHeads * kCsaIdxDim);
    const float* wm = idx_w + static_cast<size_t>(m) * kCsaIdxHeads;
    float*       sc = idx_scores + static_cast<size_t>(m) * max_blocks;

    for (uint32_t b = warp; b < n_blks; b += 8u) {
        const float* kb = k_blk_cache + static_cast<size_t>(b) * kCsaIdxDim;
        const float k0 = __ldg(&kb[lane * 4u + 0u]);
        const float k1 = __ldg(&kb[lane * 4u + 1u]);
        const float k2 = __ldg(&kb[lane * 4u + 2u]);
        const float k3 = __ldg(&kb[lane * 4u + 3u]);

        float total_score = 0.0f;
#pragma unroll 1
        for (uint32_t h = 0u; h < kCsaIdxHeads; ++h) {
            const float* qh = qm + static_cast<size_t>(h) * kCsaIdxDim;
            float q0 = __ldg(&qh[lane * 4u + 0u]);
            float q1 = __ldg(&qh[lane * 4u + 1u]);
            float q2 = __ldg(&qh[lane * 4u + 2u]);
            float q3 = __ldg(&qh[lane * 4u + 3u]);
            if (apply_q_rope != 0u && lane < 16u) {
                const float rq0 = q0 * c0 - q1 * s0;
                const float rq1 = q1 * c0 + q0 * s0;
                const float rq2 = q2 * c1 - q3 * s1;
                const float rq3 = q3 * c1 + q2 * s1;
                q0 = rq0; q1 = rq1; q2 = rq2; q3 = rq3;
            }
            const float dot = l33_warp_sum(fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3))));
            if (lane == 0u && dot > 0.0f) {
                total_score = fmaf(dot, __ldg(&wm[h]), total_score);
            }
        }
        if (lane == 0u) sc[b] = total_score;
    }
    __syncthreads();

    int32_t* dst = topk_blk + static_cast<size_t>(m) * kCsaTopKBlocks;
    l33_csa_radix_select_topk512_block256(sc, dst, n_blks);
}

/* Multi-CTA split CSA scorer for long contexts at M=1 (Grid: dim3((max_blocks+3)/4, M), Block: 128).
 * Pair with k_l33_csa_select_topk512 for full 48-SM saturation at 64K-128K context! */
__global__ __launch_bounds__(128, 2)
void k_l33_csa_score_blocks(
    const float*   __restrict__ q_ix,        /* [M, 32, 128] */
    const float*   __restrict__ idx_w,       /* [M, 32] */
    const float*   __restrict__ k_blk_cache, /* [max_blocks, 128] */
    float*         __restrict__ idx_scores,  /* [M, max_blocks] */
    uint32_t pos0_host, uint32_t M, uint32_t max_blocks,
    const int32_t* __restrict__ d_pos_dev = nullptr,
    uint32_t apply_q_rope = 0u,
    float rope_theta = kRopeTheta)
{
    BE_PDL_ENTRY();
    const uint32_t m    = blockIdx.y;
    const uint32_t b    = blockIdx.x * 4u + (threadIdx.x >> 5u);
    const uint32_t lane = threadIdx.x & 31u;
    if (m >= M || b >= max_blocks) return;

    const uint32_t pos   = (d_pos_dev ? static_cast<uint32_t>(d_pos_dev[0]) : pos0_host) + m;
    const uint32_t total = pos + 1u;
    if (total < kCsaSparseThreshold) return;

    const uint32_t complete_blks = total >> 2u;
    if (b >= complete_blks) {
        if (lane == 0u) idx_scores[static_cast<size_t>(m) * max_blocks + b] = -CUDART_INF_F;
        return;
    }

    float s0 = 0.0f, c0 = 1.0f, s1 = 0.0f, c1 = 1.0f;
    if (apply_q_rope != 0u && lane < 16u) {
        const double inv0 = l33_rope_inv_freq_d(lane * 2u + 0u, kMlaQkRope, rope_theta);
        const double inv1 = l33_rope_inv_freq_d(lane * 2u + 1u, kMlaQkRope, rope_theta);
        l33_rope_sincosf(static_cast<double>(pos) * inv0, &s0, &c0);
        l33_rope_sincosf(static_cast<double>(pos) * inv1, &s1, &c1);
    }

    const float* kb = k_blk_cache + static_cast<size_t>(b) * kCsaIdxDim;
    const float k0 = __ldg(&kb[lane * 4u + 0u]);
    const float k1 = __ldg(&kb[lane * 4u + 1u]);
    const float k2 = __ldg(&kb[lane * 4u + 2u]);
    const float k3 = __ldg(&kb[lane * 4u + 3u]);

    const float* qm = q_ix  + static_cast<size_t>(m) * (kCsaIdxHeads * kCsaIdxDim);
    const float* wm = idx_w + static_cast<size_t>(m) * kCsaIdxHeads;
    float total_score = 0.0f;
#pragma unroll 1
    for (uint32_t h = 0u; h < kCsaIdxHeads; ++h) {
        const float* qh = qm + static_cast<size_t>(h) * kCsaIdxDim;
        float q0 = __ldg(&qh[lane * 4u + 0u]);
        float q1 = __ldg(&qh[lane * 4u + 1u]);
        float q2 = __ldg(&qh[lane * 4u + 2u]);
        float q3 = __ldg(&qh[lane * 4u + 3u]);
        if (apply_q_rope != 0u && lane < 16u) {
            const float rq0 = q0 * c0 - q1 * s0;
            const float rq1 = q1 * c0 + q0 * s0;
            const float rq2 = q2 * c1 - q3 * s1;
            const float rq3 = q3 * c1 + q2 * s1;
            q0 = rq0; q1 = rq1; q2 = rq2; q3 = rq3;
        }
        const float dot = l33_warp_sum(fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3))));
        if (lane == 0u && dot > 0.0f) {
            total_score = fmaf(dot, __ldg(&wm[h]), total_score);
        }
    }
    if (lane == 0u) idx_scores[static_cast<size_t>(m) * max_blocks + b] = total_score;
}

__global__ __launch_bounds__(256, 2)
void k_l33_csa_select_topk512(
    const float*   __restrict__ idx_scores, /* [M, max_blocks] */
    int32_t*       __restrict__ topk_blk,   /* [M, 512] */
    uint32_t pos0_host, uint32_t M, uint32_t max_blocks,
    const int32_t* __restrict__ d_pos_dev = nullptr)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const uint32_t pos   = (d_pos_dev ? static_cast<uint32_t>(d_pos_dev[0]) : pos0_host) + m;
    const uint32_t total = pos + 1u;
    if (total < kCsaSparseThreshold) return;
    const uint32_t complete_blks = total >> 2u;
    const uint32_t n_blks = (complete_blks < max_blocks) ? complete_blks : max_blocks;
    l33_csa_radix_select_topk512_block256(
        idx_scores + static_cast<size_t>(m) * max_blocks,
        topk_blk   + static_cast<size_t>(m) * kCsaTopKBlocks,
        n_blks);
}

/* 2F. Absorbed CSA-MLA SDPA over FP8 E4M3 or BF16 Latent KV Cache (c_kv [512], k_pe [64]).
 *     - scale = 1.0f / sqrtf(192.0f)
 *     - Dense causal when total_len < 2052 (or topk_blk == nullptr)
 *     - Sparse over topk_blk[m, 0..511] (2048 tokens) + incomplete tail [4*(total/4)..q_pos] when total_len >= 2052
 *     - Supports FP8 E4M3 (c_kv_fp8 != nullptr) OR BF16 (c_kv_bf16 != nullptr); also supports mixed
 *       FP8 c_kv + BF16 k_pe when k_pe_fp8 == nullptr && k_pe_bf16 != nullptr!
 *     Grid: dim3(H_loc, M), Block: 128 threads (4 latent dims/thread). */
__global__ __launch_bounds__(128, 4)
void k_l33_mla_sdpa_csa(
    const float*         __restrict__ q_abs,       /* [M, H_loc, 512] FP32 */
    const float*         __restrict__ q_rope,      /* [M, H_loc, q_rope_stride] FP32 (reads 0..63) */
    const __nv_bfloat16* __restrict__ c_kv_bf16,   /* [max_ctx, c_kv_stride] nullable if FP8 */
    const __nv_bfloat16* __restrict__ k_pe_bf16,   /* [max_ctx, k_pe_stride] nullable if FP8 */
    const uint8_t*       __restrict__ c_kv_fp8,    /* [max_ctx, 512] nullable if BF16 */
    const float*         __restrict__ c_kv_scale,  /* [max_ctx, 16]  nullable if BF16 */
    const uint8_t*       __restrict__ k_pe_fp8,    /* [max_ctx, 64]  nullable if BF16 */
    const float*         __restrict__ k_pe_scale,  /* [max_ctx, 2]   nullable if BF16 */
    const int32_t*       __restrict__ topk_blk,    /* [M, 512] nullable -> always dense */
    float*               __restrict__ attn_lat,    /* [M, H_loc, 512] FP32 output */
    uint32_t M, uint32_t H_loc, uint32_t pos0_host,
    const int32_t*       __restrict__ d_pos_dev     = nullptr,
    float    scale         = kMlaScale,
    uint32_t q_rope_stride = kMlaQkRope,
    uint32_t c_kv_stride   = kMlaKvLora,
    uint32_t k_pe_stride   = kMlaQkRope)
{
    BE_PDL_ENTRY();
    const uint32_t h   = blockIdx.x;
    const uint32_t m   = blockIdx.y;
    const uint32_t tid = threadIdx.x; /* 0..127 (each thread owns 4 latent dims!) */
    if (h >= H_loc || m >= M) return;

    const uint32_t pos0      = d_pos_dev ? static_cast<uint32_t>(d_pos_dev[0]) : pos0_host;
    const uint32_t q_pos     = pos0 + m;
    const uint32_t total_len = q_pos + 1u;

    const bool use_sparse    = (topk_blk != nullptr && total_len >= kCsaSparseThreshold);
    const uint32_t tail_start = (total_len >> 2u) << 2u;
    const uint32_t tail_len   = total_len - tail_start;
    const uint32_t num_items  = use_sparse ? (kCsaTopKTokens + tail_len) : total_len;
    const int32_t* my_blks    = use_sparse ? (topk_blk + static_cast<size_t>(m) * kCsaTopKBlocks) : nullptr;

    const float* qa = q_abs  + (static_cast<size_t>(m) * H_loc + h) * kMlaKvLora;
    const float* qr = q_rope + (static_cast<size_t>(m) * H_loc + h) * q_rope_stride;
    const float qa0 = qa[tid * 4u + 0u];
    const float qa1 = qa[tid * 4u + 1u];
    const float qa2 = qa[tid * 4u + 2u];
    const float qa3 = qa[tid * 4u + 3u];
    const float qr0 = (tid < kMlaQkRope) ? qr[tid] : 0.0f;

    __shared__ float s_red[4];
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t c_grp = tid >> 3u; /* 0..15 (8 threads x 4 dims = 32-dim FP8 group!) */
    const uint32_t p_grp = tid >> 5u; /* 0..1 for tid < 64 */
    const bool use_c_fp8 = (c_kv_fp8 != nullptr && c_kv_scale != nullptr);
    const bool use_p_fp8 = (k_pe_fp8 != nullptr && k_pe_scale != nullptr);

    float run_m = -CUDART_INF_F;
    float run_l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (uint32_t it = 0u; it < num_items; ++it) {
        uint32_t kv_pos;
        if (use_sparse) {
            if (it < kCsaTopKTokens) {
                kv_pos = static_cast<uint32_t>(my_blks[it >> 2u]) * kCsaBlockSize + (it & 3u);
            } else {
                kv_pos = tail_start + (it - kCsaTopKTokens);
            }
        } else {
            kv_pos = it;
        }

        float k0, k1, k2, k3;
        if (use_c_fp8) {
            const float csc = __ldg(&c_kv_scale[static_cast<size_t>(kv_pos) * 16ULL + c_grp]);
            const uint8_t* ck = c_kv_fp8 + static_cast<size_t>(kv_pos) * kMlaKvLora + tid * 4u;
            k0 = l33_fp8_e4m3_to_f32(__ldg(&ck[0])) * csc;
            k1 = l33_fp8_e4m3_to_f32(__ldg(&ck[1])) * csc;
            k2 = l33_fp8_e4m3_to_f32(__ldg(&ck[2])) * csc;
            k3 = l33_fp8_e4m3_to_f32(__ldg(&ck[3])) * csc;
        } else {
            const __nv_bfloat16* ck = c_kv_bf16 + static_cast<size_t>(kv_pos) * c_kv_stride + tid * 4u;
            k0 = __bfloat162float(__ldg(&ck[0]));
            k1 = __bfloat162float(__ldg(&ck[1]));
            k2 = __bfloat162float(__ldg(&ck[2]));
            k3 = __bfloat162float(__ldg(&ck[3]));
        }

        float dot = fmaf(qa0, k0, fmaf(qa1, k1, fmaf(qa2, k2, qa3 * k3)));
        if (tid < kMlaQkRope) {
            float kp = 0.0f;
            if (use_p_fp8) {
                const float psc = __ldg(&k_pe_scale[static_cast<size_t>(kv_pos) * 2ULL + p_grp]);
                kp = l33_fp8_e4m3_to_f32(__ldg(&k_pe_fp8[static_cast<size_t>(kv_pos) * kMlaQkRope + tid])) * psc;
            } else if (k_pe_bf16 != nullptr) {
                kp = __bfloat162float(__ldg(&k_pe_bf16[static_cast<size_t>(kv_pos) * k_pe_stride + tid]));
            }
            dot = fmaf(qr0, kp, dot);
        }

        const float wsum = l33_warp_sum(dot);
        if (lane == 0u) s_red[warp] = wsum;
        __syncthreads();
        const float s_val = ((s_red[0] + s_red[1]) + (s_red[2] + s_red[3])) * scale;
        __syncthreads();

        const float new_m = fmaxf(run_m, s_val);
        const float alpha = (run_m > -1e30f) ? expf(run_m - new_m) : 0.0f;
        const float p     = expf(s_val - new_m);
        run_l = run_l * alpha + p;
        run_m = new_m;
        o0 = fmaf(p, k0, o0 * alpha);
        o1 = fmaf(p, k1, o1 * alpha);
        o2 = fmaf(p, k2, o2 * alpha);
        o3 = fmaf(p, k3, o3 * alpha);
    }

    const float inv_l = (run_l > 0.0f) ? (1.0f / run_l) : 0.0f;
    float* dst = attn_lat + (static_cast<size_t>(m) * H_loc + h) * kMlaKvLora;
    dst[tid * 4u + 0u] = o0 * inv_l;
    dst[tid * 4u + 1u] = o1 * inv_l;
    dst[tid * 4u + 2u] = o2 * inv_l;
    dst[tid * 4u + 3u] = o3 * inv_l;
}

/* 2G. MLA V Unembed + Head-Wise Scalar Gate:
 *     o[m, h, d] = dot(attn_lat[m, h, :], w_vc[h, d, :]) * sigmoid(g_proj[m, h])
 *     w_vc layout: [H_loc, 128, 512] BF16 (or FP32 via _f32w).
 *     g_proj layout: [M, g_stride] FP32 (reads g_proj[m * g_stride + g_offset + h]; nullable -> 1.0f).
 *     Grid: dim3(32, H_loc, (M + 3) / 4), Block: 128 (4 warps x 32 lanes, coalesced 128-bit w_vc loads!).
 *     4-token weight reuse -> 0-ULP M=1 == M>1, 0 stack frame, 0 spills! */
__global__ __launch_bounds__(128, 4)
void k_l33_mla_v_unembed_scalar_gate(
    const float*         __restrict__ attn_lat, /* [M, H_loc, 512] FP32 */
    const __nv_bfloat16* __restrict__ w_vc,     /* [H_loc, 128, 512] BF16 */
    const float*         __restrict__ g_proj,   /* [M, g_stride] FP32 scalar gate per head (nullable) */
    float*               __restrict__ o_out,    /* [M, H_loc, 128] FP32 */
    uint32_t M, uint32_t H_loc,
    uint32_t g_stride = 0u, /* 0 -> defaults to H_loc */
    uint32_t g_offset = 0u) /* e.g. 2112 if reading directly from fused qkvg */
{
    BE_PDL_ENTRY();
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t d    = blockIdx.x * 4u + warp;
    const uint32_t h    = blockIdx.y;
    const uint32_t m0   = blockIdx.z * 4u;
    if (h >= H_loc || m0 >= M) return;

    __shared__ __align__(16) float s_lat[4][kMlaKvLora]; /* 8 KiB */
    const bool ok1 = (m0 + 1u < M);
    const bool ok2 = (m0 + 2u < M);
    const bool ok3 = (m0 + 3u < M);

    const float* lat0 = attn_lat + (static_cast<size_t>(m0 + 0u) * H_loc + h) * kMlaKvLora;
    const float* lat1 = ok1 ? (attn_lat + (static_cast<size_t>(m0 + 1u) * H_loc + h) * kMlaKvLora) : nullptr;
    const float* lat2 = ok2 ? (attn_lat + (static_cast<size_t>(m0 + 2u) * H_loc + h) * kMlaKvLora) : nullptr;
    const float* lat3 = ok3 ? (attn_lat + (static_cast<size_t>(m0 + 3u) * H_loc + h) * kMlaKvLora) : nullptr;
    for (uint32_t i = tid; i < kMlaKvLora; i += 128u) {
        s_lat[0][i] = lat0[i];
        if (ok1) s_lat[1][i] = lat1[i];
        if (ok2) s_lat[2][i] = lat2[i];
        if (ok3) s_lat[3][i] = lat3[i];
    }
    __syncthreads();
    if (d >= kMlaVDim) return;

    const __nv_bfloat16* wrow = w_vc + (static_cast<size_t>(h) * kMlaVDim + d) * kMlaKvLora;
    const uint4* w4 = reinterpret_cast<const uint4*>(wrow);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
    for (uint32_t it = 0u; it < 2u; ++it) {
        const uint32_t idx8 = it * 32u + lane;
        const uint4 wv = l33_ld_stream_u4(&w4[idx8]);
        const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
        const uint32_t c0 = idx8 << 3u;
        {
            const float4 x0 = *reinterpret_cast<const float4*>(&s_lat[0][c0]);
            const float4 x1 = *reinterpret_cast<const float4*>(&s_lat[0][c0 + 4u]);
            a0 = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, a0))));
            a0 = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, a0))));
        }
        if (ok1) {
            const float4 x0 = *reinterpret_cast<const float4*>(&s_lat[1][c0]);
            const float4 x1 = *reinterpret_cast<const float4*>(&s_lat[1][c0 + 4u]);
            a1 = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, a1))));
            a1 = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, a1))));
        }
        if (ok2) {
            const float4 x0 = *reinterpret_cast<const float4*>(&s_lat[2][c0]);
            const float4 x1 = *reinterpret_cast<const float4*>(&s_lat[2][c0 + 4u]);
            a2 = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, a2))));
            a2 = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, a2))));
        }
        if (ok3) {
            const float4 x0 = *reinterpret_cast<const float4*>(&s_lat[3][c0]);
            const float4 x1 = *reinterpret_cast<const float4*>(&s_lat[3][c0 + 4u]);
            a3 = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, a3))));
            a3 = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, a3))));
        }
    }

    const uint32_t gs = (g_stride > 0u) ? g_stride : H_loc;
    const float s0 = l33_warp_sum(a0);
    if (lane == 0u) {
        const float g0 = g_proj ? l33_sigmoid_f32(__ldg(&g_proj[static_cast<size_t>(m0 + 0u) * gs + g_offset + h])) : 1.0f;
        o_out[(static_cast<size_t>(m0 + 0u) * H_loc + h) * kMlaVDim + d] = s0 * g0;
    }
    if (ok1) {
        const float s1 = l33_warp_sum(a1);
        if (lane == 0u) {
            const float g1 = g_proj ? l33_sigmoid_f32(__ldg(&g_proj[static_cast<size_t>(m0 + 1u) * gs + g_offset + h])) : 1.0f;
            o_out[(static_cast<size_t>(m0 + 1u) * H_loc + h) * kMlaVDim + d] = s1 * g1;
        }
    }
    if (ok2) {
        const float s2 = l33_warp_sum(a2);
        if (lane == 0u) {
            const float g2 = g_proj ? l33_sigmoid_f32(__ldg(&g_proj[static_cast<size_t>(m0 + 2u) * gs + g_offset + h])) : 1.0f;
            o_out[(static_cast<size_t>(m0 + 2u) * H_loc + h) * kMlaVDim + d] = s2 * g2;
        }
    }
    if (ok3) {
        const float s3 = l33_warp_sum(a3);
        if (lane == 0u) {
            const float g3 = g_proj ? l33_sigmoid_f32(__ldg(&g_proj[static_cast<size_t>(m0 + 3u) * gs + g_offset + h])) : 1.0f;
            o_out[(static_cast<size_t>(m0 + 3u) * H_loc + h) * kMlaVDim + d] = s3 * g3;
        }
    }
}

__global__ __launch_bounds__(128, 4)
void k_l33_mla_v_unembed_scalar_gate_f32w(
    const float* __restrict__ attn_lat, /* [M, H_loc, 512] FP32 */
    const float* __restrict__ w_vc,     /* [H_loc, 128, 512] FP32 */
    const float* __restrict__ g_proj,   /* [M, g_stride] FP32 scalar gate per head (nullable) */
    float*       __restrict__ o_out,    /* [M, H_loc, 128] FP32 */
    uint32_t M, uint32_t H_loc,
    uint32_t g_stride = 0u,
    uint32_t g_offset = 0u)
{
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t d    = blockIdx.x * 4u + warp;
    const uint32_t h    = blockIdx.y;
    const uint32_t m0   = blockIdx.z * 4u;
    if (h >= H_loc || m0 >= M) return;

    __shared__ __align__(16) float s_lat[4][kMlaKvLora];
    const bool ok1 = (m0 + 1u < M);
    const bool ok2 = (m0 + 2u < M);
    const bool ok3 = (m0 + 3u < M);

    const float* lat0 = attn_lat + (static_cast<size_t>(m0 + 0u) * H_loc + h) * kMlaKvLora;
    const float* lat1 = ok1 ? (attn_lat + (static_cast<size_t>(m0 + 1u) * H_loc + h) * kMlaKvLora) : nullptr;
    const float* lat2 = ok2 ? (attn_lat + (static_cast<size_t>(m0 + 2u) * H_loc + h) * kMlaKvLora) : nullptr;
    const float* lat3 = ok3 ? (attn_lat + (static_cast<size_t>(m0 + 3u) * H_loc + h) * kMlaKvLora) : nullptr;
    for (uint32_t i = tid; i < kMlaKvLora; i += 128u) {
        s_lat[0][i] = lat0[i];
        if (ok1) s_lat[1][i] = lat1[i];
        if (ok2) s_lat[2][i] = lat2[i];
        if (ok3) s_lat[3][i] = lat3[i];
    }
    __syncthreads();
    if (d >= kMlaVDim) return;

    const float4* w4 = reinterpret_cast<const float4*>(w_vc + (static_cast<size_t>(h) * kMlaVDim + d) * kMlaKvLora);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
    for (uint32_t it = 0u; it < 4u; ++it) {
        const uint32_t idx4 = it * 32u + lane;
        const float4 wv = __ldg(&w4[idx4]);
        const uint32_t c0 = idx4 << 2u;
        {
            const float4 x0 = *reinterpret_cast<const float4*>(&s_lat[0][c0]);
            a0 = fmaf(wv.x, x0.x, fmaf(wv.y, x0.y, fmaf(wv.z, x0.z, fmaf(wv.w, x0.w, a0))));
        }
        if (ok1) {
            const float4 x1 = *reinterpret_cast<const float4*>(&s_lat[1][c0]);
            a1 = fmaf(wv.x, x1.x, fmaf(wv.y, x1.y, fmaf(wv.z, x1.z, fmaf(wv.w, x1.w, a1))));
        }
        if (ok2) {
            const float4 x2 = *reinterpret_cast<const float4*>(&s_lat[2][c0]);
            a2 = fmaf(wv.x, x2.x, fmaf(wv.y, x2.y, fmaf(wv.z, x2.z, fmaf(wv.w, x2.w, a2))));
        }
        if (ok3) {
            const float4 x3 = *reinterpret_cast<const float4*>(&s_lat[3][c0]);
            a3 = fmaf(wv.x, x3.x, fmaf(wv.y, x3.y, fmaf(wv.z, x3.z, fmaf(wv.w, x3.w, a3))));
        }
    }

    const uint32_t gs = (g_stride > 0u) ? g_stride : H_loc;
    const float s0 = l33_warp_sum(a0);
    if (lane == 0u) {
        const float g0 = g_proj ? l33_sigmoid_f32(__ldg(&g_proj[static_cast<size_t>(m0 + 0u) * gs + g_offset + h])) : 1.0f;
        o_out[(static_cast<size_t>(m0 + 0u) * H_loc + h) * kMlaVDim + d] = s0 * g0;
    }
    if (ok1) {
        const float s1 = l33_warp_sum(a1);
        if (lane == 0u) {
            const float g1 = g_proj ? l33_sigmoid_f32(__ldg(&g_proj[static_cast<size_t>(m0 + 1u) * gs + g_offset + h])) : 1.0f;
            o_out[(static_cast<size_t>(m0 + 1u) * H_loc + h) * kMlaVDim + d] = s1 * g1;
        }
    }
    if (ok2) {
        const float s2 = l33_warp_sum(a2);
        if (lane == 0u) {
            const float g2 = g_proj ? l33_sigmoid_f32(__ldg(&g_proj[static_cast<size_t>(m0 + 2u) * gs + g_offset + h])) : 1.0f;
            o_out[(static_cast<size_t>(m0 + 2u) * H_loc + h) * kMlaVDim + d] = s2 * g2;
        }
    }
    if (ok3) {
        const float s3 = l33_warp_sum(a3);
        if (lane == 0u) {
            const float g3 = g_proj ? l33_sigmoid_f32(__ldg(&g_proj[static_cast<size_t>(m0 + 3u) * gs + g_offset + h])) : 1.0f;
            o_out[(static_cast<size_t>(m0 + 3u) * H_loc + h) * kMlaVDim + d] = s3 * g3;
        }
    }
}

/* ============================================================================
 * 3. DSpark Drafter Helpers (B=5, [gMASK]=156894, Taps {55,63,71}, SWA-2048 MLA)
 * ============================================================================ */

/* 3A. Concatenate [h55, h63, h71] (3 x 4096 = 12288) -> d_cat [M, 12288].
 *     Grid: dim3((H + 255) / 256, M), Block: 256. Handles arbitrary H (even or odd). */
__global__ __launch_bounds__(256, 4)
void k_l33_dspark_concat3(
    const float* __restrict__ h55,   /* [M, H] */
    const float* __restrict__ h63,   /* [M, H] */
    const float* __restrict__ h71,   /* [M, H] */
    float*       __restrict__ d_cat, /* [M, 3 * H] */
    uint32_t M, uint32_t H = kHidden)
{
    const uint32_t m = blockIdx.y;
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (m >= M || i >= H) return;

    const size_t src_idx = static_cast<size_t>(m) * H + i;
    float* dst = d_cat + static_cast<size_t>(m) * (3ULL * H);
    dst[0ULL * H + i] = h55[src_idx];
    dst[1ULL * H + i] = h63[src_idx];
    dst[2ULL * H + i] = h71[src_idx];
}

/* 3B. DSpark Fused ConfidenceHead (pre-norm h_pre!) + VanillaMarkov Residual Logits:
 *       conf = sigmoid(dot(h_pre[s], conf_w[:hidden]) + dot(markov_w1[prev_tok], conf_w[hidden:]) + conf_b)
 *       logits[v] = base_logits[v] + dot(markov_w1[prev_tok], markov_w2[v])  (v = 0..vocab_loc-1)
 *     Grid: dim3(min((vocab_loc + 7) / 8, 512)), Block: 256 (8 warps = 8 vocab rows/CTA; block 0 also computes conf).
 *     Supports in-place logits_out == base_logits, nullable base_logits/h_pre/conf_out, and CUDA-Graph safe d_prev_tok! */
__global__ __launch_bounds__(256, 4)
void k_l33_dspark_markov_conf_step(
    const float*         __restrict__ base_logits, /* [vocab_loc] FP32 (nullable -> 0.0f) */
    const float*         __restrict__ h_pre,       /* [hidden] PRE-NORM hidden state for slot s (nullable) */
    const __nv_bfloat16* __restrict__ markov_w1,   /* [vocab_total, rank] BF16 */
    const __nv_bfloat16* __restrict__ markov_w2,   /* [vocab_loc, rank] BF16 */
    const float*         __restrict__ conf_w,      /* [hidden + rank] FP32 (nullable) */
    float                conf_b,
    int32_t              prev_tok_host,
    float*               __restrict__ logits_out,  /* [vocab_loc] FP32 (may alias base_logits) */
    float*               __restrict__ conf_out,    /* [1] FP32 (nullable) */
    uint32_t vocab_loc,
    const int32_t*       __restrict__ d_prev_tok  = nullptr,
    uint32_t vocab_total = kVocab,
    uint32_t hidden      = kHidden,
    uint32_t rank        = kDsparkMarkovRank)
{
    __shared__ __align__(16) float s_emb[kDsparkMarkovRank]; /* 1 KiB */

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    int32_t pt = d_prev_tok ? d_prev_tok[0] : prev_tok_host;
    if (pt < 0 || static_cast<uint32_t>(pt) >= vocab_total) pt = 0;
    const __nv_bfloat16* w1_row = markov_w1 + static_cast<size_t>(pt) * rank;

    if (rank <= kDsparkMarkovRank) {
        for (uint32_t k = tid; k < rank; k += 256u) {
            s_emb[k] = __bfloat162float(__ldg(&w1_row[k]));
        }
    }
    __syncthreads();

    /* Block 0 computes DSparkConfidenceHead using PRE-NORM h_pre + markov_w1[prev_tok] */
    if (blockIdx.x == 0u && conf_out != nullptr && h_pre != nullptr && conf_w != nullptr) {
        float acc = 0.0f;
        for (uint32_t i = tid; i < hidden; i += 256u) {
            acc = fmaf(h_pre[i], __ldg(&conf_w[i]), acc);
        }
        for (uint32_t k = tid; k < rank; k += 256u) {
            const float ek = (rank <= kDsparkMarkovRank) ? s_emb[k] : __bfloat162float(__ldg(&w1_row[k]));
            acc = fmaf(ek, __ldg(&conf_w[hidden + k]), acc);
        }
        const float tot = l33_block_sum_256(acc) + conf_b;
        if (tid == 0u) conf_out[0] = l33_sigmoid_f32(tot);
    }

    if (logits_out == nullptr) return;

    const bool fast_r256 = (rank == kDsparkMarkovRank) &&
                           ((reinterpret_cast<uintptr_t>(markov_w2) & 15ULL) == 0ULL);
    const uint32_t v_stride = gridDim.x * 8u;
    for (uint32_t v = blockIdx.x * 8u + warp; v < vocab_loc; v += v_stride) {
        const __nv_bfloat16* w2_row = markov_w2 + static_cast<size_t>(v) * rank;
        float acc = 0.0f;
        if (fast_r256) {
            /* 256 BF16 = 32 uint4 -> exactly 1 coalesced 128-bit load per lane */
            const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w2_row) + lane);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
            const float4 e0 = *reinterpret_cast<const float4*>(s_emb + (lane << 3u));
            const float4 e1 = *reinterpret_cast<const float4*>(s_emb + (lane << 3u) + 4u);
            acc = fmaf(f0.x, e0.x, fmaf(f0.y, e0.y, fmaf(f1.x, e0.z, fmaf(f1.y, e0.w, acc))));
            acc = fmaf(f2.x, e1.x, fmaf(f2.y, e1.y, fmaf(f3.x, e1.z, fmaf(f3.y, e1.w, acc))));
        } else {
            for (uint32_t k = lane; k < rank; k += 32u) {
                const float ek = (rank <= kDsparkMarkovRank) ? s_emb[k] : __bfloat162float(__ldg(&w1_row[k]));
                acc = fmaf(ek, __bfloat162float(__ldg(&w2_row[k])), acc);
            }
        }
        acc = l33_warp_sum(acc);
        if (lane == 0u) {
            const float base = base_logits ? base_logits[v] : 0.0f;
            logits_out[v] = base + acc;
        }
    }
}

/* FP32-weight companion for k_l33_dspark_markov_conf_step */
__global__ __launch_bounds__(256, 4)
void k_l33_dspark_markov_conf_step_f32w(
    const float*   __restrict__ base_logits, /* [vocab_loc] FP32 (nullable) */
    const float*   __restrict__ h_pre,       /* [hidden] PRE-NORM hidden state (nullable) */
    const float*   __restrict__ markov_w1,   /* [vocab_total, rank] FP32 */
    const float*   __restrict__ markov_w2,   /* [vocab_loc, rank] FP32 */
    const float*   __restrict__ conf_w,      /* [hidden + rank] FP32 (nullable) */
    float          conf_b,
    int32_t        prev_tok_host,
    float*         __restrict__ logits_out,  /* [vocab_loc] FP32 */
    float*         __restrict__ conf_out,    /* [1] FP32 (nullable) */
    uint32_t vocab_loc,
    const int32_t* __restrict__ d_prev_tok  = nullptr,
    uint32_t vocab_total = kVocab,
    uint32_t hidden      = kHidden,
    uint32_t rank        = kDsparkMarkovRank)
{
    __shared__ __align__(16) float s_emb[kDsparkMarkovRank];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    int32_t pt = d_prev_tok ? d_prev_tok[0] : prev_tok_host;
    if (pt < 0 || static_cast<uint32_t>(pt) >= vocab_total) pt = 0;
    const float* w1_row = markov_w1 + static_cast<size_t>(pt) * rank;

    if (rank <= kDsparkMarkovRank) {
        for (uint32_t k = tid; k < rank; k += 256u) {
            s_emb[k] = __ldg(&w1_row[k]);
        }
    }
    __syncthreads();

    if (blockIdx.x == 0u && conf_out != nullptr && h_pre != nullptr && conf_w != nullptr) {
        float acc = 0.0f;
        for (uint32_t i = tid; i < hidden; i += 256u) {
            acc = fmaf(h_pre[i], __ldg(&conf_w[i]), acc);
        }
        for (uint32_t k = tid; k < rank; k += 256u) {
            const float ek = (rank <= kDsparkMarkovRank) ? s_emb[k] : __ldg(&w1_row[k]);
            acc = fmaf(ek, __ldg(&conf_w[hidden + k]), acc);
        }
        const float tot = l33_block_sum_256(acc) + conf_b;
        if (tid == 0u) conf_out[0] = l33_sigmoid_f32(tot);
    }

    if (logits_out == nullptr) return;

    const uint32_t v_stride = gridDim.x * 8u;
    for (uint32_t v = blockIdx.x * 8u + warp; v < vocab_loc; v += v_stride) {
        const float* w2_row = markov_w2 + static_cast<size_t>(v) * rank;
        float acc = 0.0f;
        for (uint32_t k = lane; k < rank; k += 32u) {
            const float ek = (rank <= kDsparkMarkovRank) ? s_emb[k] : __ldg(&w1_row[k]);
            acc = fmaf(ek, __ldg(&w2_row[k]), acc);
        }
        acc = l33_warp_sum(acc);
        if (lane == 0u) {
            const float base = base_logits ? base_logits[v] : 0.0f;
            logits_out[v] = base + acc;
        }
    }
}

/* 3C. DSpark Absorbed MLA SDPA: Bidirectional within B-token block (B=5) + SWA-2048 Committed KV Ring!
 *     Every query token m in [0..B-1] attends bidirectionally to ALL positions:
 *       kv_pos in [start_pos .. kv_len + B - 1]
 *     where total_len = kv_len + B, start_pos = (swa_window > 0 && total_len > swa_window) ? (total_len - swa_window) : 0.
 *     Supports TWO clean modes:
 *       1. In-ring mode (blk_c_kv_f32 == nullptr): block KV [kv_len..kv_len+B-1] is already written into ring at (kv_pos % swa_window).
 *       2. Non-destructive mode (blk_c_kv_f32 != nullptr): committed tokens [start_pos..kv_len-1] are read from ring at (kv_pos % swa_window),
 *          while block tokens [kv_len..kv_len+B-1] are read directly from blk_c_kv_f32[b, 512] & blk_k_pe_f32[b, 64] (zero ring mutation!).
 *     Supports BOTH BF16 and FP8 E4M3 committed KV ring!
 *     Grid: dim3(H_loc, B), Block: 128 threads. */
__global__ __launch_bounds__(128, 4)
void k_l33_mla_sdpa_dspark_swa(
    const float*         __restrict__ q_abs,        /* [B, H_loc, 512] FP32 */
    const float*         __restrict__ q_rope,       /* [B, H_loc, q_rope_stride] FP32 */
    const __nv_bfloat16* __restrict__ c_kv_bf16,    /* [swa_window, c_kv_stride] nullable if FP8 */
    const __nv_bfloat16* __restrict__ k_pe_bf16,    /* [swa_window, k_pe_stride] nullable if FP8 */
    const uint8_t*       __restrict__ c_kv_fp8,     /* [swa_window, 512] nullable if BF16 */
    const float*         __restrict__ c_kv_scale,   /* [swa_window, 16]  nullable if BF16 */
    const uint8_t*       __restrict__ k_pe_fp8,     /* [swa_window, 64]  nullable if BF16 */
    const float*         __restrict__ k_pe_scale,   /* [swa_window, 2]   nullable if BF16 */
    float*               __restrict__ attn_lat,     /* [B, H_loc, 512] FP32 output */
    uint32_t B, uint32_t H_loc, uint32_t kv_len_host,
    uint32_t swa_window = kDsparkSwaWindow,
    const int32_t*       __restrict__ d_kv_len_dev  = nullptr,
    const float*         __restrict__ blk_c_kv_f32  = nullptr, /* optional [B, 512] non-destructive block KV */
    const float*         __restrict__ blk_k_pe_f32  = nullptr, /* optional [B, 64]  non-destructive block K_pe */
    float    scale         = kMlaScale,
    uint32_t q_rope_stride = kMlaQkRope,
    uint32_t c_kv_stride   = kMlaKvLora,
    uint32_t k_pe_stride   = kMlaQkRope)
{
    BE_PDL_ENTRY();
    const uint32_t h   = blockIdx.x;
    const uint32_t m   = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (h >= H_loc || m >= B) return;

    const uint32_t kv_len    = d_kv_len_dev ? static_cast<uint32_t>(d_kv_len_dev[0]) : kv_len_host;
    const uint32_t total_len = kv_len + B;
    const uint32_t start_pos = (swa_window > 0u && total_len > swa_window) ? (total_len - swa_window) : 0u;
    const uint32_t num_items = total_len - start_pos;

    const float* qa = q_abs  + (static_cast<size_t>(m) * H_loc + h) * kMlaKvLora;
    const float* qr = q_rope + (static_cast<size_t>(m) * H_loc + h) * q_rope_stride;
    const float qa0 = qa[tid * 4u + 0u];
    const float qa1 = qa[tid * 4u + 1u];
    const float qa2 = qa[tid * 4u + 2u];
    const float qa3 = qa[tid * 4u + 3u];
    const float qr0 = (tid < kMlaQkRope) ? qr[tid] : 0.0f;

    __shared__ float s_red[4];
    const uint32_t warp  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t c_grp = tid >> 3u;
    const uint32_t p_grp = tid >> 5u;
    const bool use_c_fp8 = (c_kv_fp8 != nullptr && c_kv_scale != nullptr);
    const bool use_p_fp8 = (k_pe_fp8 != nullptr && k_pe_scale != nullptr);
    const bool sep_blk   = (blk_c_kv_f32 != nullptr && blk_k_pe_f32 != nullptr);

    float run_m = -CUDART_INF_F;
    float run_l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (uint32_t it = 0u; it < num_items; ++it) {
        const uint32_t kv_pos = start_pos + it;
        float k0, k1, k2, k3;
        float kp = 0.0f;

        if (sep_blk && kv_pos >= kv_len) {
            const uint32_t b_idx = kv_pos - kv_len;
            const float* ck = blk_c_kv_f32 + static_cast<size_t>(b_idx) * kMlaKvLora + tid * 4u;
            k0 = ck[0]; k1 = ck[1]; k2 = ck[2]; k3 = ck[3];
            if (tid < kMlaQkRope) kp = blk_k_pe_f32[static_cast<size_t>(b_idx) * kMlaQkRope + tid];
        } else {
            const uint32_t slot = (swa_window > 0u) ? (kv_pos % swa_window) : kv_pos;
            if (use_c_fp8) {
                const float csc = __ldg(&c_kv_scale[static_cast<size_t>(slot) * 16ULL + c_grp]);
                const uint8_t* ck = c_kv_fp8 + static_cast<size_t>(slot) * kMlaKvLora + tid * 4u;
                k0 = l33_fp8_e4m3_to_f32(__ldg(&ck[0])) * csc;
                k1 = l33_fp8_e4m3_to_f32(__ldg(&ck[1])) * csc;
                k2 = l33_fp8_e4m3_to_f32(__ldg(&ck[2])) * csc;
                k3 = l33_fp8_e4m3_to_f32(__ldg(&ck[3])) * csc;
            } else {
                const __nv_bfloat16* ck = c_kv_bf16 + static_cast<size_t>(slot) * c_kv_stride + tid * 4u;
                k0 = __bfloat162float(__ldg(&ck[0]));
                k1 = __bfloat162float(__ldg(&ck[1]));
                k2 = __bfloat162float(__ldg(&ck[2]));
                k3 = __bfloat162float(__ldg(&ck[3]));
            }
            if (tid < kMlaQkRope) {
                if (use_p_fp8) {
                    const float psc = __ldg(&k_pe_scale[static_cast<size_t>(slot) * 2ULL + p_grp]);
                    kp = l33_fp8_e4m3_to_f32(__ldg(&k_pe_fp8[static_cast<size_t>(slot) * kMlaQkRope + tid])) * psc;
                } else if (k_pe_bf16 != nullptr) {
                    kp = __bfloat162float(__ldg(&k_pe_bf16[static_cast<size_t>(slot) * k_pe_stride + tid]));
                }
            }
        }

        float dot = fmaf(qa0, k0, fmaf(qa1, k1, fmaf(qa2, k2, qa3 * k3)));
        if (tid < kMlaQkRope) dot = fmaf(qr0, kp, dot);

        const float wsum = l33_warp_sum(dot);
        if (lane == 0u) s_red[warp] = wsum;
        __syncthreads();
        const float s_val = ((s_red[0] + s_red[1]) + (s_red[2] + s_red[3])) * scale;
        __syncthreads();

        const float new_m = fmaxf(run_m, s_val);
        const float alpha = (run_m > -1e30f) ? expf(run_m - new_m) : 0.0f;
        const float p     = expf(s_val - new_m);
        run_l = run_l * alpha + p;
        run_m = new_m;
        o0 = fmaf(p, k0, o0 * alpha);
        o1 = fmaf(p, k1, o1 * alpha);
        o2 = fmaf(p, k2, o2 * alpha);
        o3 = fmaf(p, k3, o3 * alpha);
    }

    const float inv_l = (run_l > 0.0f) ? (1.0f / run_l) : 0.0f;
    float* dst = attn_lat + (static_cast<size_t>(m) * H_loc + h) * kMlaKvLora;
    dst[tid * 4u + 0u] = o0 * inv_l;
    dst[tid * 4u + 1u] = o1 * inv_l;
    dst[tid * 4u + 2u] = o2 * inv_l;
    dst[tid * 4u + 3u] = o3 * inv_l;
}

/* ============================================================================
 * 4. Fused KDA Conv1D-QKV + GatedRMSNorm-to-Q8 + Multi-Projection 8b-g64 DP4A
 *    (Crushes M=1..16 QKV launch count & pushes 8-bit g64 to GB10 DRAM ceiling!)
 * ============================================================================ */

/* 4A. Single-launch 3-stream causal conv1d(k=4)+SiLU for Q, K, V simultaneously.
 *     Saves 126 kernel launches per decode step across all 63 KDA layers!
 *     Grid: dim3((C + 255) / 256, 3), Block: 256. Bitwise identical to 3x k_l33_conv1d_silu_k4! */
__global__ __launch_bounds__(256, 4)
void k_l33_conv1d_silu_k4_qkv(
    float* __restrict__ q_io, const float* __restrict__ q_w, float* __restrict__ q_st, const float* __restrict__ q_b,
    float* __restrict__ k_io, const float* __restrict__ k_w, float* __restrict__ k_st, const float* __restrict__ k_b,
    float* __restrict__ v_io, const float* __restrict__ v_w, float* __restrict__ v_st, const float* __restrict__ v_b,
    uint32_t M, uint32_t C,
    float* __restrict__ q_snap = nullptr,
    float* __restrict__ k_snap = nullptr,
    float* __restrict__ v_snap = nullptr)
{
    BE_PDL_ENTRY();
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    const uint32_t s = blockIdx.y; /* 0=Q, 1=K, 2=V */
    if (c < C && M > 0u && s < 3u) {
        float*       io = (s == 0u) ? q_io   : ((s == 1u) ? k_io   : v_io);
        const float* cw = (s == 0u) ? q_w    : ((s == 1u) ? k_w    : v_w);
        float*       st = (s == 0u) ? q_st   : ((s == 1u) ? k_st   : v_st);
        const float* cb = (s == 0u) ? q_b    : ((s == 1u) ? k_b    : v_b);
        float*       sn = (s == 0u) ? q_snap : ((s == 1u) ? k_snap : v_snap);

        const float* w = cw + static_cast<size_t>(c) * 4ULL;
        const float w0 = __ldg(&w[0]);
        const float w1 = __ldg(&w[1]);
        const float w2 = __ldg(&w[2]);
        const float w3 = __ldg(&w[3]);
        const float b  = cb ? __ldg(&cb[c]) : 0.0f;

        float s0 = st[0ULL * C + c];
        float s1 = st[1ULL * C + c];
        float s2 = st[2ULL * C + c];
        for (uint32_t m = 0u; m < M; ++m) {
            const size_t idx = static_cast<size_t>(m) * C + c;
            const float x = io[idx];
            const float acc = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, fmaf(x, w3, b))));
            io[idx] = l33_silu_f32(acc);
            s0 = s1; s1 = s2; s2 = x;
            if (sn != nullptr && m + 1u < M) {
                float* sd = sn + static_cast<size_t>(m) * (3ULL * C);
                sd[0ULL * C + c] = s0;
                sd[1ULL * C + c] = s1;
                sd[2ULL * C + c] = s2;
            }
        }
        st[0ULL * C + c] = s0;
        st[1ULL * C + c] = s1;
        st[2ULL * C + c] = s2;
    }
    BE_PDL_TAIL();
}

static inline void launch_l33_conv1d_silu_k4_qkv(
    float* q_io, const float* q_w, float* q_st, const float* q_b,
    float* k_io, const float* k_w, float* k_st, const float* k_b,
    float* v_io, const float* v_w, float* v_st, const float* v_b,
    uint32_t M, uint32_t C,
    float* q_snap, float* k_snap, float* v_snap,
    cudaStream_t stream, bool enable_pdl = true)
{
    if (M == 0u || C == 0u) return;
    l33_launch_pdl(stream, dim3((C + 255u) / 256u, 3u), dim3(256u), 0, enable_pdl,
                   k_l33_conv1d_silu_k4_qkv,
                   q_io, q_w, q_st, q_b, k_io, k_w, k_st, k_b, v_io, v_w, v_st, v_b,
                   M, C, q_snap, k_snap, v_snap);
}

/* Warp-level Q8-g64 quantizer matching spark_dp4a_decode.cuh exact bit layout.
 * 32 lanes hold v0 = x[0..31], v1 = x[32..63]. Writes 16 int32_t (= 64 int8_t), x_sc, x_sum. */
static __device__ __forceinline__ void l33_warp_quant_g64_store(
    float v0, float v1,
    int32_t* __restrict__ q_i32,
    float*   __restrict__ sc_ptr,
    float*   __restrict__ sum_ptr,
    uint32_t lane)
{
    const float amax   = l33_warp_max(fmaxf(fabsf(v0), fabsf(v1)));
    const float sc     = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q0 = (amax > 0.0f) ? __float2int_rn(fminf(fmaxf(v0 * inv_sc, -127.0f), 127.0f)) : 0;
    const int q1 = (amax > 0.0f) ? __float2int_rn(fminf(fmaxf(v1 * inv_sc, -127.0f), 127.0f)) : 0;

    int qsum = q0 + q1;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
    }

    const uint32_t b0_0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)));
    const uint32_t b0_1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__shfl_xor_sync(0xFFFFFFFFu, q0, 1))));
    const uint32_t b0_2 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__shfl_xor_sync(0xFFFFFFFFu, q0, 2))));
    const uint32_t b0_3 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__shfl_xor_sync(0xFFFFFFFFu, q0, 3))));
    const uint32_t b1_0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1)));
    const uint32_t b1_1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__shfl_xor_sync(0xFFFFFFFFu, q1, 1))));
    const uint32_t b1_2 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__shfl_xor_sync(0xFFFFFFFFu, q1, 2))));
    const uint32_t b1_3 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__shfl_xor_sync(0xFFFFFFFFu, q1, 3))));

    if ((lane & 3u) == 0u) {
        const uint32_t widx = lane >> 2u;
        q_i32[widx]      = static_cast<int32_t>(b0_0 | (b0_1 << 8u) | (b0_2 << 16u) | (b0_3 << 24u));
        q_i32[widx + 8u] = static_cast<int32_t>(b1_0 | (b1_1 << 8u) | (b1_2 << 16u) | (b1_3 << 24u));
    }
    if (lane == 0u) {
        *sc_ptr  = sc;
        *sum_ptr = sc * static_cast<float>(qsum);
    }
}

/* 4B. Fused KDA Gated RMSNorm -> Direct Q8-g64 emission for o_proj (saves 63 launches + DRAM roundtrip!).
 *     Grid: dim3(nh, M), Block: 128 threads (1 head = 128 dims = 2 groups of 64). Strict single-exit PDL. */
__global__ __launch_bounds__(128, 4)
void k_l33_kda_gated_rmsnorm_q8(
    const float* __restrict__ y_in,      /* [M, nh, 128] */
    const float* __restrict__ g_in,      /* [M, nh, 128] */
    const float* __restrict__ o_norm_w,  /* [128] or [nh, 128] */
    float*       __restrict__ y_out,     /* nullable [M, nh, 128] */
    int8_t*      __restrict__ x_q8,      /* [M, nh * 128] */
    float*       __restrict__ x_sc,      /* [M, nh * 2] */
    float*       __restrict__ x_sum,     /* [M, nh * 2] */
    uint32_t M, uint32_t nh,
    float eps = kRmsEps,
    uint32_t w_head_stride = 0u)
{
    BE_PDL_ENTRY();
    const uint32_t h   = blockIdx.x;
    const uint32_t m   = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (h < nh && m < M) {
        __shared__ float s_w[4];
        __shared__ float s_y[kKdaHeadDim];

        const size_t idx = (static_cast<size_t>(m) * nh + h) * kKdaHeadDim + tid;
        const float yv   = y_in[idx];
        const float gv   = g_in[idx];
        const float nw   = o_norm_w ? __ldg(&o_norm_w[static_cast<size_t>(h) * w_head_stride + tid]) : 1.0f;

        const uint32_t warp = tid >> 5u;
        const uint32_t lane = tid & 31u;
        const float wsq = l33_warp_sum(yv * yv);
        if (lane == 0u) s_w[warp] = wsq;
        __syncthreads();
        const float sq = (s_w[0] + s_w[1]) + (s_w[2] + s_w[3]);
        const float rinv = rsqrtf(sq * (1.0f / 128.0f) + eps);
        const float outv = (yv * rinv) * nw * l33_sigmoid_f32(gv);
        if (y_out != nullptr) y_out[idx] = outv;
        s_y[tid] = outv;
        __syncthreads();

        if (warp < 2u) {
            const uint32_t g_loc = h * 2u + warp;
            const uint32_t n_g64 = nh * 2u;
            const size_t g_idx   = static_cast<size_t>(m) * n_g64 + g_loc;
            int32_t* dst_q = reinterpret_cast<int32_t*>(x_q8) + g_idx * 16ULL;
            l33_warp_quant_g64_store(
                s_y[warp * 64u + lane], s_y[warp * 64u + lane + 32u],
                dst_q, x_sc + g_idx, x_sum + g_idx, lane);
        }
    }
    BE_PDL_TAIL();
}

static inline void launch_l33_kda_gated_rmsnorm_q8(
    const float* y_in, const float* g_in, const float* o_norm_w, float* y_out,
    int8_t* x_q8, float* x_sc, float* x_sum,
    uint32_t M, uint32_t nh, float eps, uint32_t w_head_stride,
    cudaStream_t stream, bool enable_pdl = true)
{
    if (M == 0u || nh == 0u) return;
    l33_launch_pdl(stream, dim3(nh, M), dim3(128u), 0, enable_pdl,
                   k_l33_kda_gated_rmsnorm_q8,
                   y_in, g_in, o_norm_w, y_out, x_q8, x_sc, x_sum, M, nh, eps, w_head_stride);
}

/* 4B2. Strict Single-Exit PDL Fused [Optional Residual Add] + RMSNorm + Optional Q8-g64 / FWHT-32.
 *      0-ULP bit-identical to separate k_eng_add_f32 + k_eng_rmsnorm_rows + k_dp4a_quant_f32_to_q8_g64!
 *      Grid: dim3(M), Block: 256. */
__global__ __launch_bounds__(256, 4)
void k_l33_rmsnorm_q8_g64_pdl(
    float*       __restrict__ x_io,       /* [M, H] (updated in-place if res_in != nullptr) */
    const float* __restrict__ res_in,     /* nullable [M, H] additive residual delta */
    const float* __restrict__ norm_w,     /* nullable [H] RMSNorm weight */
    float*       __restrict__ y_norm,     /* nullable [M, H] FP32 normalized output (for BF16 b_proj) */
    int8_t*      __restrict__ x_q8,       /* nullable [M, H] Q8-g64 output */
    float*       __restrict__ x_sc,       /* nullable [M, H/64] */
    float*       __restrict__ x_sum,      /* nullable [M, H/64] */
    uint32_t M, uint32_t H, float eps)
{
    BE_PDL_ENTRY();
    __shared__ float s_red[8];
    const uint32_t m = blockIdx.x;
    if (m < M && H > 0u) {
        const uint32_t tid  = threadIdx.x;
        const uint32_t warp = tid >> 5u;
        const uint32_t lane = tid & 31u;
        float* xr = x_io + static_cast<size_t>(m) * H;
        const float* dr = res_in ? (res_in + static_cast<size_t>(m) * H) : nullptr;
        float* yr = y_norm ? (y_norm + static_cast<size_t>(m) * H) : nullptr;

        float ss = 0.0f;
        if (dr != nullptr) {
            for (uint32_t i = tid; i < H; i += 256u) {
                const float v = xr[i] + dr[i];
                xr[i] = v;
                ss = fmaf(v, v, ss);
            }
        } else {
            for (uint32_t i = tid; i < H; i += 256u) {
                const float v = xr[i];
                ss = fmaf(v, v, ss);
            }
        }
        ss = l33_warp_sum(ss);
        if (lane == 0u) s_red[warp] = ss;
        __syncthreads();
        if (warp == 0u) {
            const float tot = l33_warp_sum((lane < 8u) ? s_red[lane] : 0.0f);
            if (lane == 0u) s_red[0] = rsqrtf(tot / static_cast<float>(H) + eps);
        }
        __syncthreads();
        const float inv = s_red[0];

        if (x_q8 != nullptr && x_sc != nullptr && x_sum != nullptr) {
            const uint32_t n_g64 = (H + 63u) >> 6u;
            int32_t* xq_row = reinterpret_cast<int32_t*>(x_q8) + static_cast<size_t>(m) * (static_cast<size_t>(n_g64) * 16ULL);
            float*   xs_row = x_sc  + static_cast<size_t>(m) * n_g64;
            float*   xm_row = x_sum + static_cast<size_t>(m) * n_g64;
            for (uint32_t g = warp; g < n_g64; g += 8u) {
                const uint32_t c0 = (g << 6u) + lane;
                const uint32_t c1 = c0 + 32u;
                float v0 = 0.0f, v1 = 0.0f;
                if (c0 < H) {
                    const float w0 = norm_w ? __ldg(&norm_w[c0]) : 1.0f;
                    v0 = xr[c0] * inv * w0;
                    if (yr != nullptr) yr[c0] = v0;
                }
                if (c1 < H) {
                    const float w1 = norm_w ? __ldg(&norm_w[c1]) : 1.0f;
                    v1 = xr[c1] * inv * w1;
                    if (yr != nullptr) yr[c1] = v1;
                }
                l33_warp_quant_g64_store(v0, v1, xq_row + static_cast<size_t>(g) * 16ULL, xs_row + g, xm_row + g, lane);
            }
        } else if (yr != nullptr) {
            for (uint32_t i = tid; i < H; i += 256u) {
                const float wi = norm_w ? __ldg(&norm_w[i]) : 1.0f;
                yr[i] = xr[i] * inv * wi;
            }
        }
    }
    BE_PDL_TAIL();
}

static inline void launch_l33_rmsnorm_q8_g64_pdl(
    float* x_io, const float* res_in, const float* norm_w, float* y_norm,
    int8_t* x_q8, float* x_sc, float* x_sum,
    uint32_t M, uint32_t H, float eps,
    cudaStream_t stream, bool enable_pdl = true)
{
    if (M == 0u || H == 0u) return;
    l33_launch_pdl(stream, dim3(M), dim3(256u), 0, enable_pdl,
                   k_l33_rmsnorm_q8_g64_pdl,
                   x_io, res_in, norm_w, y_norm, x_q8, x_sc, x_sum, M, H, eps);
}

/* Fused Clamped SwiGLU -> Direct Q8-g64 emission (zero SMEM, 0-ULP identical to separate swiglu + quant_q8!).
 * Grid: dim3((n_g64 + 7u) >> 3u, M), Block: 256 (8 warps = 8 groups of 64 cols). Strict single-exit PDL. */
__global__ __launch_bounds__(256, 4)
void k_l33_clamped_swiglu_q8_g64_pdl(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    int8_t*      __restrict__ x_q8,
    float*       __restrict__ x_sc,
    float*       __restrict__ x_sum,
    uint32_t M, uint32_t inter, float limit)
{
    BE_PDL_ENTRY();
    const uint32_t m     = blockIdx.y;
    const uint32_t warp  = threadIdx.x >> 5u;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t n_g64 = (inter + 63u) >> 6u;
    const uint32_t g     = blockIdx.x * 8u + warp;
    if (m < M && g < n_g64) {
        const size_t rbase = static_cast<size_t>(m) * inter;
        const uint32_t c0  = (g << 6u) + lane;
        const uint32_t c1  = c0 + 32u;
        const float v0 = (c0 < inter) ? l33_clamped_swiglu_f32(gate[rbase + c0], up[rbase + c0], limit) : 0.0f;
        const float v1 = (c1 < inter) ? l33_clamped_swiglu_f32(gate[rbase + c1], up[rbase + c1], limit) : 0.0f;
        const size_t g_idx = static_cast<size_t>(m) * n_g64 + g;
        int32_t* q_i32 = reinterpret_cast<int32_t*>(x_q8) + g_idx * 16ULL;
        l33_warp_quant_g64_store(v0, v1, q_i32, x_sc + g_idx, x_sum + g_idx, lane);
    }
    BE_PDL_TAIL();
}

static inline void launch_l33_clamped_swiglu_q8_g64_pdl(
    const float* gate, const float* up,
    int8_t* x_q8, float* x_sc, float* x_sum,
    uint32_t M, uint32_t inter, float limit,
    cudaStream_t stream, bool enable_pdl = true)
{
    if (M == 0u || inter == 0u) return;
    const uint32_t n_g64 = (inter + 63u) >> 6u;
    l33_launch_pdl(stream, dim3((n_g64 + 7u) >> 3u, M), dim3(256u), 0, enable_pdl,
                   k_l33_clamped_swiglu_q8_g64_pdl,
                   gate, up, x_q8, x_sc, x_sum, M, inter, limit);
}

/* Exact Sylvester FWHT-128 across 32 lanes x 4 floats/lane (0-ULP identical to be_quant_math.cuh warp_fwht128!) */
static __device__ __forceinline__ void l33_warp_fwht128(
    float& v0, float& v1, float& v2, float& v3, uint32_t lane)
{
    {
        const float a0 = __fadd_rn(v0, v1), b0 = __fsub_rn(v0, v1);
        const float a1 = __fadd_rn(v2, v3), b1 = __fsub_rn(v2, v3);
        v0 = a0; v1 = b0; v2 = a1; v3 = b1;
    }
    {
        const float a0 = __fadd_rn(v0, v2), b0 = __fsub_rn(v0, v2);
        const float a1 = __fadd_rn(v1, v3), b1 = __fsub_rn(v1, v3);
        v0 = a0; v1 = a1; v2 = b0; v3 = b1;
    }
#pragma unroll
    for (uint32_t mask = 1u; mask < 32u; mask <<= 1u) {
        const bool hi = (lane & mask) != 0u;
        const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, static_cast<int>(mask));
        const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, static_cast<int>(mask));
        const float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, static_cast<int>(mask));
        const float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, static_cast<int>(mask));
        v0 = hi ? __fsub_rn(p0, v0) : __fadd_rn(v0, p0);
        v1 = hi ? __fsub_rn(p1, v1) : __fadd_rn(v1, p1);
        v2 = hi ? __fsub_rn(p2, v2) : __fadd_rn(v2, p2);
        v3 = hi ? __fsub_rn(p3, v3) : __fadd_rn(v3, p3);
    }
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    v0 *= kInvSqrt128; v1 *= kInvSqrt128; v2 *= kInvSqrt128; v3 *= kInvSqrt128;
}

/* Fused 1-Launch Dual-Sign H128 Rotation for Gate+Up when O==0 && d_cs==nullptr (reads x ONCE, M rows instead of 2*M*top_k!)
 * Grid: dim3((K + 127u) >> 7u, M), Block: 32. Strict single-exit PDL, 0-ULP identical to k_moe3d_jangt_rot128_batch! */
__global__ __launch_bounds__(32, 8)
void k_l33_jangt_rot128_gu_pdl(
    const float* __restrict__ x,        /* [M, K] */
    const float* __restrict__ su_g,     /* [K] nullable */
    const float* __restrict__ su_u,     /* [K] nullable */
    float*       __restrict__ x_rot_g,  /* [M, K] */
    float*       __restrict__ x_rot_u,  /* [M, K] nullable (if nullptr, only gate rotated) */
    uint32_t M, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t blk128 = blockIdx.x;
    const uint32_t m      = blockIdx.y;
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t base   = blk128 * 128u + lane * 4u;
    if (m < M && blk128 * 128u < K) {
        const float* xm = x + static_cast<size_t>(m) * K;
        float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
        if (base + 4u <= K && ((reinterpret_cast<uintptr_t>(xm + base) & 15ULL) == 0ULL)) {
            const float4 xv = *reinterpret_cast<const float4*>(xm + base);
            x0 = xv.x; x1 = xv.y; x2 = xv.z; x3 = xv.w;
        } else {
            if (base + 0u < K) x0 = xm[base + 0u];
            if (base + 1u < K) x1 = xm[base + 1u];
            if (base + 2u < K) x2 = xm[base + 2u];
            if (base + 3u < K) x3 = xm[base + 3u];
        }
        auto rot_store = [&](const float* su, float* dst_base) {
            float v0 = x0, v1 = x1, v2 = x2, v3 = x3;
            if (su) {
                if (base + 4u <= K && ((reinterpret_cast<uintptr_t>(su + base) & 15ULL) == 0ULL)) {
                    const float4 sv = __ldg(reinterpret_cast<const float4*>(su + base));
                    v0 *= sv.x; v1 *= sv.y; v2 *= sv.z; v3 *= sv.w;
                } else {
                    if (base + 0u < K) v0 *= __ldg(&su[base + 0u]);
                    if (base + 1u < K) v1 *= __ldg(&su[base + 1u]);
                    if (base + 2u < K) v2 *= __ldg(&su[base + 2u]);
                    if (base + 3u < K) v3 *= __ldg(&su[base + 3u]);
                }
            }
            l33_warp_fwht128(v0, v1, v2, v3, lane);
            float* dst = dst_base + static_cast<size_t>(m) * K + base;
            if (base + 4u <= K && ((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL)) {
                *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
            } else {
                if (base + 0u < K) dst[0] = v0;
                if (base + 1u < K) dst[1] = v1;
                if (base + 2u < K) dst[2] = v2;
                if (base + 3u < K) dst[3] = v3;
            }
        };
        rot_store(su_g, x_rot_g);
        if (x_rot_u != nullptr && x_rot_u != x_rot_g) {
            rot_store(su_u, x_rot_u);
        }
    }
    BE_PDL_TAIL();
}

/* Fused [Optional Residual Add] + RMSNorm + 1-Shot FWHT-32 (for JANGH2 6-proj KDA). Strict single-exit PDL. */
__global__ __launch_bounds__(256, 4)
void k_l33_rmsnorm_fwht32_pdl(
    float*       __restrict__ x_io,
    const float* __restrict__ res_in,
    const float* __restrict__ norm_w,
    float*       __restrict__ y_norm, /* nullable [M, H] */
    float*       __restrict__ y_had,  /* [M, H] */
    uint32_t M, uint32_t H, float eps)
{
    BE_PDL_ENTRY();
    __shared__ float s_red[8];
    const uint32_t m = blockIdx.x;
    if (m < M && H > 0u) {
        const uint32_t tid  = threadIdx.x;
        const uint32_t warp = tid >> 5u;
        const uint32_t lane = tid & 31u;
        float* xr = x_io + static_cast<size_t>(m) * H;
        const float* dr = res_in ? (res_in + static_cast<size_t>(m) * H) : nullptr;
        float* yr = y_norm ? (y_norm + static_cast<size_t>(m) * H) : nullptr;
        float* hr = y_had  + static_cast<size_t>(m) * H;

        float ss = 0.0f;
        if (dr != nullptr) {
            for (uint32_t i = tid; i < H; i += 256u) {
                const float v = xr[i] + dr[i];
                xr[i] = v;
                ss = fmaf(v, v, ss);
            }
        } else {
            for (uint32_t i = tid; i < H; i += 256u) {
                const float v = xr[i];
                ss = fmaf(v, v, ss);
            }
        }
        ss = l33_warp_sum(ss);
        if (lane == 0u) s_red[warp] = ss;
        __syncthreads();
        if (warp == 0u) {
            const float tot = l33_warp_sum((lane < 8u) ? s_red[lane] : 0.0f);
            if (lane == 0u) s_red[0] = rsqrtf(tot / static_cast<float>(H) + eps);
        }
        __syncthreads();
        const float inv = s_red[0];

        const uint32_t n_b32 = (H + 31u) >> 5u;
        for (uint32_t b = warp; b < n_b32; b += 8u) {
            const uint32_t c = (b << 5u) + lane;
            float v = 0.0f;
            if (c < H) {
                const float wi = norm_w ? __ldg(&norm_w[c]) : 1.0f;
                v = xr[c] * inv * wi;
                if (yr != nullptr) yr[c] = v;
            }
            const float vh = l33_warp_fwht32(v, lane);
            if (c < H) hr[c] = vh;
        }
    }
    BE_PDL_TAIL();
}

static inline void launch_l33_rmsnorm_fwht32_pdl(
    float* x_io, const float* res_in, const float* norm_w, float* y_norm, float* y_had,
    uint32_t M, uint32_t H, float eps,
    cudaStream_t stream, bool enable_pdl = true)
{
    if (M == 0u || H == 0u) return;
    l33_launch_pdl(stream, dim3(M), dim3(256u), 0, enable_pdl,
                   k_l33_rmsnorm_fwht32_pdl, x_io, res_in, norm_w, y_norm, y_had, M, H, eps);
}

/* 4C. Fused 6-Projection KDA Megakernel: Streaming 8-bit g64 Affine DP4A + Optional Heterogeneous BF16!
 *     - ZERO SMEM, ZERO __syncthreads(), ZERO SHARED_MEM_BANK_HINT -> 4-6 CTAs/SM GOLD occupancy!
 *     - Coalesced warp-preload of BF16 scale/bias rows (K=4096: 1x LDG.32/lane; K=8192: 2x LDG.32/lane!)
 *     - 2x K-loop LDG.128.L1::no_allocate software pipelining for MB=1 -> peak GB10 LPDDR5X bandwidth!
 *     - Exact MB in {1, 2, 4, 6, 8} (no 96-reg MB=16 cliff; MB=6 exact match for DSpark B=5 verify!)
 *     - Optional BF16 tail projections (e.g. KDA b_proj) executed in the SAME single PDL launch!
 *     - Strict Law-7 0-ULP M=1 == M=2..16 parity AND 0-ULP identical to baseline! */
struct L33Affine8ProjDesc {
    const uint32_t*      w;
    const __nv_bfloat16* s;
    const __nv_bfloat16* b;
    float*               y;
    uint32_t             N;
    uint32_t             row_base; /* prefix sum of N */
    uint32_t             accum_y;  /* 0 = overwrite y, 1 = y += val (fuses shared_down add!) */
};

struct L33Affine8MultiParams {
    L33Affine8ProjDesc p[6];
    uint32_t           num_proj;
    uint32_t           total_N;
};

struct L33Bf16ProjDesc {
    const __nv_bfloat16* w;
    float*               y;
    uint32_t             N;
    uint32_t             row_base; /* prefix sum relative to bf16 segment */
};

struct L33Kda6Affine8Bf16Params {
    L33Affine8ProjDesc a[6];
    L33Bf16ProjDesc    bf[2];
    uint32_t           num_affine;
    uint32_t           num_bf16;
    uint32_t           affine_total_N;
    uint32_t           total_N;
};

template <int MB>
__device__ __forceinline__ void l33_bf16_tail_warp_body(
    const L33Bf16ProjDesc& bp,
    uint32_t lrow,
    const float* __restrict__ x_f32,
    uint32_t m0, uint32_t m_cnt, uint32_t K, uint32_t lane)
{
    const __nv_bfloat16* wr = bp.w + static_cast<size_t>(lrow) * K;
    const uint32_t k8 = K >> 3u;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(wr) & 15ULL) == 0ULL);
    float acc[MB];
#pragma unroll
    for (int u = 0; u < MB; ++u) acc[u] = 0.0f;

    if (aligned16 && k8 > 0u) {
        const uint4* w4 = reinterpret_cast<const uint4*>(wr);
#pragma unroll 1
        for (uint32_t c8 = lane; c8 < k8; c8 += 32u) {
            const uint4 v = l33_ld_stream_u4(&w4[c8]);
            const float w0 = __uint_as_float((v.x & 0xFFFFu) << 16u);
            const float w1 = __uint_as_float(v.x & 0xFFFF0000u);
            const float w2 = __uint_as_float((v.y & 0xFFFFu) << 16u);
            const float w3 = __uint_as_float(v.y & 0xFFFF0000u);
            const float w4f = __uint_as_float((v.z & 0xFFFFu) << 16u);
            const float w5 = __uint_as_float(v.z & 0xFFFF0000u);
            const float w6 = __uint_as_float((v.w & 0xFFFFu) << 16u);
            const float w7 = __uint_as_float(v.w & 0xFFFF0000u);
            const uint32_t base = c8 << 3u;
#pragma unroll
            for (int u = 0; u < MB; ++u) {
                const uint32_t mu = (static_cast<uint32_t>(u) < m_cnt) ? (m0 + static_cast<uint32_t>(u)) : m0;
                const float* xr = x_f32 + static_cast<size_t>(mu) * K + base;
                float a = acc[u];
                a = fmaf(w0, __ldg(&xr[0]), a);
                a = fmaf(w1, __ldg(&xr[1]), a);
                a = fmaf(w2, __ldg(&xr[2]), a);
                a = fmaf(w3, __ldg(&xr[3]), a);
                a = fmaf(w4f, __ldg(&xr[4]), a);
                a = fmaf(w5, __ldg(&xr[5]), a);
                a = fmaf(w6, __ldg(&xr[6]), a);
                a = fmaf(w7, __ldg(&xr[7]), a);
                acc[u] = a;
            }
        }
        for (uint32_t c = (k8 << 3u) + lane; c < K; c += 32u) {
            const float wv = __bfloat162float(__ldg(&wr[c]));
#pragma unroll
            for (int u = 0; u < MB; ++u) {
                const uint32_t mu = (static_cast<uint32_t>(u) < m_cnt) ? (m0 + static_cast<uint32_t>(u)) : m0;
                acc[u] = fmaf(wv, __ldg(&x_f32[static_cast<size_t>(mu) * K + c]), acc[u]);
            }
        }
    } else {
        for (uint32_t c = lane; c < K; c += 32u) {
            const float wv = __bfloat162float(__ldg(&wr[c]));
#pragma unroll
            for (int u = 0; u < MB; ++u) {
                const uint32_t mu = (static_cast<uint32_t>(u) < m_cnt) ? (m0 + static_cast<uint32_t>(u)) : m0;
                acc[u] = fmaf(wv, __ldg(&x_f32[static_cast<size_t>(mu) * K + c]), acc[u]);
            }
        }
    }

#pragma unroll
    for (int u = 0; u < MB; ++u) {
        const float sum = l33_warp_sum(acc[u]);
        if (lane == 0u && static_cast<uint32_t>(u) < m_cnt) {
            bp.y[static_cast<size_t>(m0 + u) * bp.N + lrow] = sum;
        }
    }
}

template <int MB>
__global__ __launch_bounds__(256, (MB <= 2) ? 4 : 2)
void k_l33_kda6_affine8_bf16_pdl(
    L33Kda6Affine8Bf16Params mp,
    const int8_t* __restrict__ x_q8,   /* [M, K] */
    const float*  __restrict__ x_sc,   /* [M, K/64] */
    const float*  __restrict__ x_sum,  /* [M, K/64] */
    const float*  __restrict__ x_f32,  /* nullable [M, K] FP32 (required when mp.num_bf16 > 0) */
    uint32_t M, uint32_t K)
{
    static_assert(MB == 1 || MB == 2 || MB == 4 || MB == 5 || MB == 6 || MB == 8, "MB must be 1, 2, 4, 5, 6, or 8");
    BE_PDL_ENTRY();

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;   /* 0..7: 8 rows per CTA */
    const uint32_t lane = tid & 31u;   /* 0..31: 8 groups x 4 contiguous uint4s = 512B burst */
    const uint32_t grow = blockIdx.x * 8u + warp;
    const uint32_t m0   = blockIdx.y * static_cast<uint32_t>(MB);

    if (grow < mp.total_N && m0 < M && K > 0u) {
        const uint32_t m_cnt = (M - m0 < static_cast<uint32_t>(MB)) ? (M - m0) : static_cast<uint32_t>(MB);

        if (grow < mp.affine_total_N) {
            const uint32_t g_in = lane >> 2u;  /* 0..7 */
            const uint32_t q    = lane & 3u;   /* 0..3 */

            uint32_t pid = 0u, lrow = 0u;
#pragma unroll
            for (uint32_t i = 0u; i < 6u; ++i) {
                if (i < mp.num_affine && grow >= mp.a[i].row_base) {
                    pid  = i;
                    lrow = grow - mp.a[i].row_base;
                }
            }
            const L33Affine8ProjDesc pr = mp.a[pid];
            const uint32_t n_g64 = K >> 6u;
            const uint32_t wpr   = K >> 2u;
            const uint4* w_u4    = reinterpret_cast<const uint4*>(pr.w + static_cast<size_t>(lrow) * wpr);
            const __nv_bfloat16* s_row = pr.s + static_cast<size_t>(lrow) * n_g64;
            const __nv_bfloat16* b_row = pr.b + static_cast<size_t>(lrow) * n_g64;
            const int4* x_i4 = reinterpret_cast<const int4*>(x_q8);

            const bool sb_aligned = ((reinterpret_cast<uintptr_t>(s_row) & 3ULL) == 0ULL) &&
                                    ((reinterpret_cast<uintptr_t>(b_row) & 3ULL) == 0ULL) &&
                                    ((n_g64 & 1u) == 0u);
            const uint32_t preload_mode = (!sb_aligned) ? 0u : ((n_g64 <= 64u) ? 1u : ((n_g64 <= 128u) ? 2u : 0u));
            uint32_t s_pk0 = 0u, b_pk0 = 0u, s_pk1 = 0u, b_pk1 = 0u;
            if (preload_mode != 0u) {
                const uint32_t* su32 = reinterpret_cast<const uint32_t*>(s_row);
                const uint32_t* bu32 = reinterpret_cast<const uint32_t*>(b_row);
                const uint32_t half_g = n_g64 >> 1u;
                if (lane < half_g) {
                    s_pk0 = __ldg(&su32[lane]);
                    b_pk0 = __ldg(&bu32[lane]);
                }
                if (preload_mode == 2u && (32u + lane) < half_g) {
                    s_pk1 = __ldg(&su32[32u + lane]);
                    b_pk1 = __ldg(&bu32[32u + lane]);
                }
            }

            auto fetch_sb = [&](uint32_t g, float& sc_out, float& bi_out) {
                if (preload_mode == 1u) {
                    const uint32_t sw = __shfl_sync(0xFFFFFFFFu, s_pk0, static_cast<int>(g >> 1u));
                    const uint32_t bw = __shfl_sync(0xFFFFFFFFu, b_pk0, static_cast<int>(g >> 1u));
                    const uint32_t sb = (g & 1u) ? (sw >> 16u) : (sw & 0xFFFFu);
                    const uint32_t bb = (g & 1u) ? (bw >> 16u) : (bw & 0xFFFFu);
                    sc_out = l33_bf16_bits_to_f32(sb);
                    bi_out = fmaf(128.0f, sc_out, l33_bf16_bits_to_f32(bb));
                } else if (preload_mode == 2u) {
                    const uint32_t src_s = (g < 64u) ? s_pk0 : s_pk1;
                    const uint32_t src_b = (g < 64u) ? b_pk0 : b_pk1;
                    const uint32_t sw = __shfl_sync(0xFFFFFFFFu, src_s, static_cast<int>((g & 63u) >> 1u));
                    const uint32_t bw = __shfl_sync(0xFFFFFFFFu, src_b, static_cast<int>((g & 63u) >> 1u));
                    const uint32_t sb = (g & 1u) ? (sw >> 16u) : (sw & 0xFFFFu);
                    const uint32_t bb = (g & 1u) ? (bw >> 16u) : (bw & 0xFFFFu);
                    sc_out = l33_bf16_bits_to_f32(sb);
                    bi_out = fmaf(128.0f, sc_out, l33_bf16_bits_to_f32(bb));
                } else if (g < n_g64 && q == 0u) {
                    sc_out = __bfloat162float(__ldg(&s_row[g]));
                    bi_out = fmaf(128.0f, sc_out, __bfloat162float(__ldg(&b_row[g])));
                }
            };

            float acc[MB];
#pragma unroll
            for (int u = 0; u < MB; ++u) acc[u] = 0.0f;

            if constexpr (MB == 1) {
                const int4*  xr_i4 = x_i4 + static_cast<size_t>(m0) * (static_cast<size_t>(n_g64) * 4ULL);
                const float* xr_sc = x_sc + static_cast<size_t>(m0) * n_g64;
                const float* xr_sm = x_sum + static_cast<size_t>(m0) * n_g64;
                const uint32_t g_pair_end = n_g64 & ~15u;

#pragma unroll 1
                for (uint32_t g0 = 0u; g0 < g_pair_end; g0 += 16u) {
                    const uint32_t ga = g0 + g_in;
                    const uint32_t gb = g0 + 8u + g_in;
                    const uint4 wa = l33_ld_stream_u4(&w_u4[ga * 4u + q]);
                    const uint4 wb = l33_ld_stream_u4(&w_u4[gb * 4u + q]);
                    const int4  xa = __ldg(&xr_i4[ga * 4u + q]);
                    const int4  xb = __ldg(&xr_i4[gb * 4u + q]);

                    int da = 0;
                    da = __dp4a(static_cast<int>(wa.x ^ 0x80808080u), xa.x, da);
                    da = __dp4a(static_cast<int>(wa.y ^ 0x80808080u), xa.y, da);
                    da = __dp4a(static_cast<int>(wa.z ^ 0x80808080u), xa.z, da);
                    da = __dp4a(static_cast<int>(wa.w ^ 0x80808080u), xa.w, da);
                    da += __shfl_xor_sync(0xFFFFFFFFu, da, 2);
                    da += __shfl_xor_sync(0xFFFFFFFFu, da, 1);

                    float sca = 0.0f, bia = 0.0f;
                    fetch_sb(ga, sca, bia);
                    if (q == 0u) {
                        acc[0] = fmaf(static_cast<float>(da), sca * __ldg(&xr_sc[ga]),
                                      fmaf(bia, __ldg(&xr_sm[ga]), acc[0]));
                    }

                    int db = 0;
                    db = __dp4a(static_cast<int>(wb.x ^ 0x80808080u), xb.x, db);
                    db = __dp4a(static_cast<int>(wb.y ^ 0x80808080u), xb.y, db);
                    db = __dp4a(static_cast<int>(wb.z ^ 0x80808080u), xb.z, db);
                    db = __dp4a(static_cast<int>(wb.w ^ 0x80808080u), xb.w, db);
                    db += __shfl_xor_sync(0xFFFFFFFFu, db, 2);
                    db += __shfl_xor_sync(0xFFFFFFFFu, db, 1);

                    float scb = 0.0f, bib = 0.0f;
                    fetch_sb(gb, scb, bib);
                    if (q == 0u) {
                        acc[0] = fmaf(static_cast<float>(db), scb * __ldg(&xr_sc[gb]),
                                      fmaf(bib, __ldg(&xr_sm[gb]), acc[0]));
                    }
                }
                for (uint32_t g0 = g_pair_end; g0 < n_g64; g0 += 8u) {
                    const uint32_t g = g0 + g_in;
                    const bool valid_g = (g < n_g64);
                    int dot = 0;
                    if (valid_g) {
                        const uint4 wv = l33_ld_stream_u4(&w_u4[g * 4u + q]);
                        const int4  xv = __ldg(&xr_i4[g * 4u + q]);
                        dot = __dp4a(static_cast<int>(wv.x ^ 0x80808080u), xv.x, dot);
                        dot = __dp4a(static_cast<int>(wv.y ^ 0x80808080u), xv.y, dot);
                        dot = __dp4a(static_cast<int>(wv.z ^ 0x80808080u), xv.z, dot);
                        dot = __dp4a(static_cast<int>(wv.w ^ 0x80808080u), xv.w, dot);
                    }
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
                    float sc = 0.0f, bi = 0.0f;
                    fetch_sb(valid_g ? g : 0u, sc, bi);
                    if (valid_g && q == 0u) {
                        acc[0] = fmaf(static_cast<float>(dot), sc * __ldg(&xr_sc[g]),
                                      fmaf(bi, __ldg(&xr_sm[g]), acc[0]));
                    }
                }
            } else {
                const size_t x_row_i4 = static_cast<size_t>(n_g64) * 4ULL;
#pragma unroll 1
                for (uint32_t g0 = 0u; g0 < n_g64; g0 += 8u) {
                    const uint32_t g = g0 + g_in;
                    const bool valid_g = (g < n_g64);
                    int iwx = 0, iwy = 0, iwz = 0, iww = 0;
                    if (valid_g) {
                        const uint4 wv = l33_ld_stream_u4(&w_u4[g * 4u + q]);
                        iwx = static_cast<int>(wv.x ^ 0x80808080u);
                        iwy = static_cast<int>(wv.y ^ 0x80808080u);
                        iwz = static_cast<int>(wv.z ^ 0x80808080u);
                        iww = static_cast<int>(wv.w ^ 0x80808080u);
                    }
                    float sc = 0.0f, bi = 0.0f;
                    fetch_sb(valid_g ? g : 0u, sc, bi);

#pragma unroll
                    for (int u = 0; u < MB; ++u) {
                        const uint32_t mu = (static_cast<uint32_t>(u) < m_cnt) ? (m0 + static_cast<uint32_t>(u)) : m0;
                        int dot = 0;
                        if (valid_g) {
                            const int4 xv = __ldg(&x_i4[static_cast<size_t>(mu) * x_row_i4 + g * 4u + q]);
                            dot = __dp4a(iwx, xv.x, dot);
                            dot = __dp4a(iwy, xv.y, dot);
                            dot = __dp4a(iwz, xv.z, dot);
                            dot = __dp4a(iww, xv.w, dot);
                        }
                        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
                        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
                        if (valid_g && q == 0u) {
                            const size_t xgi = static_cast<size_t>(mu) * n_g64 + g;
                            acc[u] = fmaf(static_cast<float>(dot), sc * __ldg(&x_sc[xgi]),
                                          fmaf(bi, __ldg(&x_sum[xgi]), acc[u]));
                        }
                    }
                }
            }

            /* Reduce the 8 group accumulators sitting on lanes {0, 4, 8, 12, 16, 20, 24, 28} */
#pragma unroll
            for (int u = 0; u < MB; ++u) {
                float v = (q == 0u) ? acc[u] : 0.0f;
                v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
                v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
                v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
                if (lane == 0u && static_cast<uint32_t>(u) < m_cnt) {
                    const L33Affine8ProjDesc& ep = mp.a[pid];
                    float* dst_p = &ep.y[static_cast<size_t>(m0 + u) * ep.N + lrow];
                    if (ep.accum_y != 0u) *dst_p += v;
                    else                  *dst_p  = v;
                }
            }
        } else if (x_f32 != nullptr && mp.num_bf16 > 0u) {
            const uint32_t b_grow = grow - mp.affine_total_N;
            uint32_t bid = 0u, brow = 0u;
            if (mp.num_bf16 > 1u && b_grow >= mp.bf[1].row_base) {
                bid  = 1u;
                brow = b_grow - mp.bf[1].row_base;
            } else {
                bid  = 0u;
                brow = b_grow - mp.bf[0].row_base;
            }
            l33_bf16_tail_warp_body<MB>(mp.bf[bid], brow, x_f32, m0, m_cnt, K, lane);
        }
    }
    BE_PDL_TAIL();
}

static inline void launch_l33_kda6_affine8_bf16_pdl(
    const L33Kda6Affine8Bf16Params& mp,
    const int8_t* x_q8, const float* x_sc, const float* x_sum, const float* x_f32,
    uint32_t M, uint32_t K, cudaStream_t stream, bool enable_pdl = true)
{
    if (mp.total_N == 0u || M == 0u || K == 0u) return;
    const uint32_t gx = (mp.total_N + 7u) >> 3u;
    if (M == 1u) {
        l33_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl,
                       k_l33_kda6_affine8_bf16_pdl<1>, mp, x_q8, x_sc, x_sum, x_f32, M, K);
    } else if (M == 2u) {
        l33_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl,
                       k_l33_kda6_affine8_bf16_pdl<2>, mp, x_q8, x_sc, x_sum, x_f32, M, K);
    } else if (M <= 4u) {
        l33_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl,
                       k_l33_kda6_affine8_bf16_pdl<4>, mp, x_q8, x_sc, x_sum, x_f32, M, K);
    } else if (M == 5u) {
        l33_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl,
                       k_l33_kda6_affine8_bf16_pdl<5>, mp, x_q8, x_sc, x_sum, x_f32, M, K);
    } else if (M == 6u) {
        l33_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl,
                       k_l33_kda6_affine8_bf16_pdl<6>, mp, x_q8, x_sc, x_sum, x_f32, M, K);
    } else {
        l33_launch_pdl(stream, dim3(gx, (M + 7u) >> 3u), dim3(256u), 0, enable_pdl,
                       k_l33_kda6_affine8_bf16_pdl<8>, mp, x_q8, x_sc, x_sum, x_f32, M, K);
    }
}

static inline void launch_l33_affine8_g64_multi_q8(
    const L33Affine8MultiParams& mp,
    const int8_t* x_q8, const float* x_sc, const float* x_sum,
    uint32_t M, uint32_t K, cudaStream_t stream, bool enable_pdl = true)
{
    if (mp.num_proj == 0u || mp.total_N == 0u || M == 0u) return;
    L33Kda6Affine8Bf16Params fp{};
    fp.num_affine     = mp.num_proj;
    fp.num_bf16       = 0u;
    fp.affine_total_N = mp.total_N;
    fp.total_N        = mp.total_N;
    for (uint32_t i = 0u; i < mp.num_proj && i < 6u; ++i) fp.a[i] = mp.p[i];
    launch_l33_kda6_affine8_bf16_pdl(fp, x_q8, x_sc, x_sum, nullptr, M, K, stream, enable_pdl);
}

/* 4D. Zero-Drift INT4-g32 Quantizer & Streaming DP4A GEMV (for 0-ULP-verified DSpark drafter
 *     & opt-in BE_L33_DECODE_BITS=4). Signed symmetric INT4 [-7..+7] stored as u4 = q + 8. */
__global__ __launch_bounds__(256, 4)
void k_l33_build_i4_g32_from_bf16(
    const __nv_bfloat16* __restrict__ w_bf16, /* [N, K] */
    uint32_t*            __restrict__ w_i4,   /* [N, K/8] packed 8 nibbles/u32 */
    __nv_bfloat16*       __restrict__ s_i4,   /* [N, K/32] BF16 group scales */
    uint32_t N, uint32_t K)
{
    const uint32_t g_idx = blockIdx.x * 8u + (threadIdx.x >> 5u);
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t gpr   = K >> 5u;
    const uint32_t row   = g_idx / gpr;
    const uint32_t g     = g_idx % gpr;
    if (row >= N) return;

    const float v = __bfloat162float(__ldg(&w_bf16[static_cast<size_t>(row) * K + (g << 5u) + lane]));
    const float amax = l33_warp_max(fabsf(v));
    const float sc   = (amax > 0.0f) ? (amax * (1.0f / 7.0f)) : 0.0f;
    const float inv  = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
    const int qi = (amax > 0.0f) ? max(-7, min(7, __float2int_rn(v * inv))) : 0;
    const uint32_t nib = static_cast<uint32_t>(qi + 8);

    uint32_t word = nib << ((lane & 7u) * 4u);
    word |= __shfl_xor_sync(0xFFFFFFFFu, word, 1);
    word |= __shfl_xor_sync(0xFFFFFFFFu, word, 2);
    word |= __shfl_xor_sync(0xFFFFFFFFu, word, 4);
    if ((lane & 7u) == 0u) {
        w_i4[static_cast<size_t>(row) * (K >> 3u) + (g << 2u) + (lane >> 3u)] = word;
    }
    if (lane == 0u) {
        s_i4[static_cast<size_t>(row) * gpr + g] = __float2bfloat16(sc);
    }
}

__global__ __launch_bounds__(256, 4)
void k_l33_build_i4_g32_from_affine8(
    const uint32_t*      __restrict__ w_u32,  /* [N, K/4] 8-bit unsigned */
    const __nv_bfloat16* __restrict__ s_aff,  /* [N, K/64] */
    const __nv_bfloat16* __restrict__ b_aff,  /* [N, K/64] */
    uint32_t*            __restrict__ w_i4,   /* [N, K/8] */
    __nv_bfloat16*       __restrict__ s_i4,   /* [N, K/32] */
    uint32_t N, uint32_t K)
{
    const uint32_t g_idx = blockIdx.x * 8u + (threadIdx.x >> 5u);
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t gpr   = K >> 5u;
    const uint32_t row   = g_idx / gpr;
    const uint32_t g     = g_idx % gpr;
    if (row >= N) return;

    const uint32_t k_idx = (g << 5u) + lane;
    const uint8_t  qw    = reinterpret_cast<const uint8_t*>(w_u32)[static_cast<size_t>(row) * K + k_idx];
    const size_t   sbi   = static_cast<size_t>(row) * (K >> 6u) + (g >> 1u);
    const float    v     = fmaf(static_cast<float>(qw), __bfloat162float(__ldg(&s_aff[sbi])),
                                __bfloat162float(__ldg(&b_aff[sbi])));
    const float amax = l33_warp_max(fabsf(v));
    const float sc   = (amax > 0.0f) ? (amax * (1.0f / 7.0f)) : 0.0f;
    const float inv  = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
    const int qi = (amax > 0.0f) ? max(-7, min(7, __float2int_rn(v * inv))) : 0;
    const uint32_t nib = static_cast<uint32_t>(qi + 8);

    uint32_t word = nib << ((lane & 7u) * 4u);
    word |= __shfl_xor_sync(0xFFFFFFFFu, word, 1);
    word |= __shfl_xor_sync(0xFFFFFFFFu, word, 2);
    word |= __shfl_xor_sync(0xFFFFFFFFu, word, 4);
    if ((lane & 7u) == 0u) {
        w_i4[static_cast<size_t>(row) * (K >> 3u) + (g << 2u) + (lane >> 3u)] = word;
    }
    if (lane == 0u) {
        s_i4[static_cast<size_t>(row) * gpr + g] = __float2bfloat16(sc);
    }
}

template <int MB>
__global__ __launch_bounds__(256, 4)
void k_l33_i4_g32_gemv_q8(
    const uint32_t*      __restrict__ w_i4,   /* [N, K/8] */
    const __nv_bfloat16* __restrict__ s_i4,   /* [N, K/32] */
    const int8_t*        __restrict__ x_q8,   /* [M, K] */
    const float*         __restrict__ x_sc,   /* [M, K/64] */
    float*               __restrict__ y_out,  /* [M, N] */
    uint32_t M, uint32_t N, uint32_t K)
{
    static_assert(MB == 1 || MB == 4 || MB == 8, "MB must be 1, 4, or 8");
    BE_PDL_ENTRY();
    const uint32_t tid   = threadIdx.x;
    const uint32_t hw    = tid >> 4u;
    const uint32_t hlane = tid & 15u;
    const uint32_t row   = blockIdx.x * 16u + hw;
    if (blockIdx.x * 16u < N && M > 0u) {
        const uint32_t safe_row = (row < N) ? row : (N - 1u);
        const uint32_t n_g32 = K >> 5u;
        const uint32_t n_g64 = K >> 6u;
        const uint4* w4 = reinterpret_cast<const uint4*>(w_i4 + static_cast<size_t>(safe_row) * (K >> 3u));
        const __nv_bfloat16* sr = s_i4 + static_cast<size_t>(safe_row) * n_g32;
        const int4* x_i4 = reinterpret_cast<const int4*>(x_q8);

        float acc[MB];
#pragma unroll
        for (int u = 0; u < MB; ++u) acc[u] = 0.0f;

        auto dot_u32_i4 = [](uint32_t pk, int32_t xa, int32_t xb, int& dot, int& xsum) {
            const int32_t q_lo = static_cast<int32_t>(
                (pk & 0xFu) | (((pk >> 4u) & 0xFu) << 8u) |
                (((pk >> 8u) & 0xFu) << 16u) | (((pk >> 12u) & 0xFu) << 24u));
            const int32_t q_hi = static_cast<int32_t>(
                ((pk >> 16u) & 0xFu) | (((pk >> 20u) & 0xFu) << 8u) |
                (((pk >> 24u) & 0xFu) << 16u) | (((pk >> 28u) & 0xFu) << 24u));
            dot  = __dp4a(q_lo, xa, dot);
            dot  = __dp4a(q_hi, xb, dot);
            xsum = __dp4a(0x01010101, xa, xsum);
            xsum = __dp4a(0x01010101, xb, xsum);
        };

        for (uint32_t g0 = 0u; g0 < n_g32; g0 += 16u) {
            const uint32_t g = g0 + hlane;
            if (g < n_g32) {
                const uint4 wv = l33_ld_stream_u4(&w4[g]);
                const float sc = __bfloat162float(__ldg(&sr[g]));
                const uint32_t g64 = g >> 1u;
#pragma unroll
                for (int u = 0; u < MB; ++u) {
                    if (static_cast<uint32_t>(u) < M) {
                        const size_t xb = (static_cast<size_t>(u) * n_g32 + g) * 2ULL;
                        const int4 x0 = __ldg(&x_i4[xb + 0u]);
                        const int4 x1 = __ldg(&x_i4[xb + 1u]);
                        int dot = 0, xsum = 0;
                        dot_u32_i4(wv.x, x0.x, x0.y, dot, xsum);
                        dot_u32_i4(wv.y, x0.z, x0.w, dot, xsum);
                        dot_u32_i4(wv.z, x1.x, x1.y, dot, xsum);
                        dot_u32_i4(wv.w, x1.z, x1.w, dot, xsum);
                        const float xsc = __ldg(&x_sc[static_cast<size_t>(u) * n_g64 + g64]);
                        acc[u] = fmaf(static_cast<float>(dot - 8 * xsum), sc * xsc, acc[u]);
                    }
                }
            }
        }
#pragma unroll
        for (int u = 0; u < MB; ++u) {
            float v = acc[u];
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
            if (row < N && hlane == 0u && static_cast<uint32_t>(u) < M) {
                y_out[static_cast<size_t>(u) * N + row] = v;
            }
        }
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * 5. 2-Phase mma.sync.aligned.m16n8k16 BF16 Ozaki-HiLo TC WY-16 KDA Prefill
 *    (All 63 KDA layers run on BF16 Tensor Cores with exact per-dim vector decay
 *     g_t[d] = lower_bound * sigmoid(exp(A_log[h]) * (f[t,d] + dt_bias[h,d]))!
 *     Every exponent is <= 0 -> zero overflow/underflow, rel_l2 < 1e-4 vs scalar!)
 * ============================================================================ */

inline constexpr uint32_t kKdaTcChunk      = 16u;
inline constexpr uint32_t kKdaTcStripeChks = 16u; /* 256 tok/stripe -> 4x fewer KDA launches & state reloads! */

struct L33KdaTcStripeBufs {
    __nv_bfloat16* d_W_hi;
    __nv_bfloat16* d_W_lo;
    __nv_bfloat16* d_Kq_hi;
    __nv_bfloat16* d_Kq_lo;
    __nv_bfloat16* d_Qi_hi;
    __nv_bfloat16* d_Qi_lo;
    float*         d_U;
    float*         d_L;
    float*         d_D;
};

static inline size_t l33_kda_tc_stripe_bytes(uint32_t max_chunks, uint32_t nh) {
    const size_t ch = static_cast<size_t>(max_chunks) * nh;
    return ch * (6ULL * 16ULL * 128ULL * sizeof(__nv_bfloat16) +
                 16ULL * 128ULL * sizeof(float) +
                 16ULL * 16ULL  * sizeof(float) +
                 128ULL         * sizeof(float));
}

static inline L33KdaTcStripeBufs l33_kda_tc_slice_bufs(void* base, uint32_t max_chunks, uint32_t nh) {
    uint8_t* p = static_cast<uint8_t*>(base);
    const size_t ch   = static_cast<size_t>(max_chunks) * nh;
    const size_t bf16 = ch * 16ULL * 128ULL * sizeof(__nv_bfloat16);
    L33KdaTcStripeBufs b{};
    b.d_W_hi  = reinterpret_cast<__nv_bfloat16*>(p); p += bf16;
    b.d_W_lo  = reinterpret_cast<__nv_bfloat16*>(p); p += bf16;
    b.d_Kq_hi = reinterpret_cast<__nv_bfloat16*>(p); p += bf16;
    b.d_Kq_lo = reinterpret_cast<__nv_bfloat16*>(p); p += bf16;
    b.d_Qi_hi = reinterpret_cast<__nv_bfloat16*>(p); p += bf16;
    b.d_Qi_lo = reinterpret_cast<__nv_bfloat16*>(p); p += bf16;
    b.d_U     = reinterpret_cast<float*>(p);         p += ch * 16ULL * 128ULL * sizeof(float);
    b.d_L     = reinterpret_cast<float*>(p);         p += ch * 16ULL * 16ULL  * sizeof(float);
    b.d_D     = reinterpret_cast<float*>(p);
    return b;
}

__global__ __launch_bounds__(128, 2)
void k_l33_kda_tc_prep(
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ f_in,
    const float* __restrict__ b_in,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    L33KdaTcStripeBufs bufs,
    uint32_t tok_start, uint32_t stripe_T, uint32_t n_chunks, uint32_t nh,
    float lower_bound = kKdaLowerBound)
{
    const uint32_t c   = blockIdx.x;
    const uint32_t h   = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (c >= n_chunks || h >= nh) return;

    const uint32_t t0  = c * kKdaTcChunk;
    const uint32_t len = (stripe_T - t0 < kKdaTcChunk) ? (stripe_T - t0) : kKdaTcChunk;

    __shared__ float s_q[16][128];
    __shared__ float s_k[16][128];
    __shared__ float s_G[16][128];
    __shared__ float s_v[16][128];
    __shared__ float s_beta[16];
    __shared__ float s_M[16][16];
    __shared__ float s_L[16][16];
    __shared__ float s_red[2][4];

    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const float rate = expf(__ldg(&a_log[h]));
    const float dtb  = __ldg(&dt_bias[static_cast<size_t>(h) * kKdaHeadDim + tid]);

    float g_acc = 0.0f;
    for (uint32_t r = 0u; r < 16u; ++r) {
        if (r < len) {
            const uint32_t t = tok_start + t0 + r;
            const size_t hb  = (static_cast<size_t>(t) * nh + h) * kKdaHeadDim;
            const float qv   = q_in[hb + tid];
            const float kv   = k_in[hb + tid];
            const float vv   = v_in[hb + tid];
            const float fv   = f_in[hb + tid];

            const float qw = l33_warp_sum(qv * qv);
            const float kw = l33_warp_sum(kv * kv);
            if (lane == 0u) { s_red[0][warp] = qw; s_red[1][warp] = kw; }
            __syncthreads();
            const float q_sq = (s_red[0][0] + s_red[0][1]) + (s_red[0][2] + s_red[0][3]);
            const float k_sq = (s_red[1][0] + s_red[1][1]) + (s_red[1][2] + s_red[1][3]);
            const float gr   = lower_bound * l33_sigmoid_f32(rate * (fv + dtb));
            g_acc += gr;
            s_q[r][tid] = (qv * rsqrtf(q_sq + 1e-6f)) * kKdaInvSqrtD;
            s_k[r][tid] =  kv * rsqrtf(k_sq + 1e-6f);
            s_v[r][tid] =  vv;
            s_G[r][tid] =  g_acc;
            if (tid == 0u) s_beta[r] = l33_sigmoid_f32(b_in[static_cast<size_t>(t) * nh + h]);
        } else {
            s_q[r][tid] = 0.0f;
            s_k[r][tid] = 0.0f;
            s_v[r][tid] = 0.0f;
            s_G[r][tid] = g_acc;
            if (tid == 0u) s_beta[r] = 0.0f;
        }
        __syncthreads();
    }

    for (uint32_t idx = tid; idx < 256u; idx += 128u) {
        s_M[idx >> 4u][idx & 15u] = ((idx >> 4u) == (idx & 15u)) ? 1.0f : 0.0f;
        s_L[idx >> 4u][idx & 15u] = 0.0f;
    }
    const float G_end = s_G[len - 1u][tid];
    const bool can_factor = (lower_bound >= -10.0f);
    const float G_mid = 0.5f * G_end;
    const float e_mid = can_factor ? expf(G_mid) : 0.0f;

    if (can_factor) {
        /* Midpoint-shifted exponential factorization: replaces ~17,408 expf calls/CTA with <= 17!
         * Since G_r in [-80, 0] and G_mid = 0.5 * G_end in [-40, 0], (G_r - G_mid) in [-40, +40],
         * keeping expf in [4e-18, 2e+17] (zero subnormals, zero overflow/underflow!). */
        for (uint32_t r = 0u; r < 16u; ++r) {
            const float e_sh = (r < len) ? expf(s_G[r][tid] - G_mid) : 0.0f;
            const float e_iv = (r < len) ? (1.0f / e_sh) : 0.0f;
            const float q_raw = s_q[r][tid];
            const float k_raw = s_k[r][tid];
            s_q[r][tid] = q_raw * e_sh;
            s_k[r][tid] = k_raw * e_sh;
            s_G[r][tid] = k_raw * e_iv;
        }
    }
    __syncthreads();

    if (can_factor) {
        const uint32_t n_pairs = (len * (len + 1u)) >> 1u;
        for (uint32_t p = warp; p < n_pairs; p += 4u) {
            uint32_t r = 0u;
            while (((r + 1u) * (r + 2u)) >> 1u <= p) ++r;
            const uint32_t j = p - ((r * (r + 1u)) >> 1u);
            float dot_kk = 0.0f;
            float dot_qk = 0.0f;
#pragma unroll
            for (uint32_t d = lane; d < kKdaHeadDim; d += 32u) {
                const float kj_inv = s_G[j][d];
                if (j < r) dot_kk = fmaf(s_k[r][d], kj_inv, dot_kk);
                dot_qk = fmaf(s_q[r][d], kj_inv, dot_qk);
            }
            dot_kk = l33_warp_sum(dot_kk);
            dot_qk = l33_warp_sum(dot_qk);
            if (lane == 0u) {
                if (j < r) s_M[r][j] = s_beta[r] * dot_kk;
                s_L[r][j] = dot_qk;
            }
        }
    } else {
        for (uint32_t r = 0u; r < len; ++r) {
            for (uint32_t j = warp; j <= r; j += 4u) {
                float dot_kk = 0.0f;
                float dot_qk = 0.0f;
#pragma unroll
                for (uint32_t d = lane; d < kKdaHeadDim; d += 32u) {
                    const float dg = expf(s_G[r][d] - s_G[j][d]);
                    const float kj = s_k[j][d] * dg;
                    if (j < r) dot_kk = fmaf(s_k[r][d], kj, dot_kk);
                    dot_qk = fmaf(s_q[r][d], kj, dot_qk);
                }
                dot_kk = l33_warp_sum(dot_kk);
                dot_qk = l33_warp_sum(dot_qk);
                if (lane == 0u) {
                    if (j < r) s_M[r][j] = s_beta[r] * dot_kk;
                    s_L[r][j] = dot_qk;
                }
            }
        }
    }
    __syncthreads();

    if (tid < 16u) {
        const uint32_t j = tid;
        for (uint32_t r = 1u; r < len; ++r) {
            if (j < r) {
                float sum = -s_M[r][j];
                for (uint32_t m = j + 1u; m < r; ++m) {
                    sum = fmaf(-s_M[r][m], s_M[m][j], sum);
                }
                s_M[r][j] = sum;
            }
            __syncwarp(0xFFFFu);
        }
    }
    __syncthreads();

    const size_t slot  = static_cast<size_t>(h) * n_chunks + c;
    const size_t off16 = slot * (16ULL * kKdaHeadDim);

    /* Reuse s_q[j][tid] / s_v[j][tid] in SMEM (instead of 32-reg local arrays -> 0 spills!) */
    for (uint32_t j = 0u; j < 16u; ++j) {
        const float bj = s_beta[j];
        float k_init_j, v_sc_j, kq_val, qi_val;
        if (can_factor) {
            k_init_j = (j < len) ? (bj * s_k[j][tid] * e_mid) : 0.0f;
            v_sc_j   = (j < len) ? (bj * s_v[j][tid])         : 0.0f;
            kq_val   = (j < len) ? (s_G[j][tid] * e_mid)      : 0.0f;
            qi_val   = (j < len) ? (s_q[j][tid] * e_mid)      : 0.0f;
        } else {
            k_init_j = (j < len) ? (bj * s_k[j][tid] * expf(s_G[j][tid])) : 0.0f;
            v_sc_j   = (j < len) ? (bj * s_v[j][tid]) : 0.0f;
            kq_val   = (j < len) ? (s_k[j][tid] * expf(G_end - s_G[j][tid])) : 0.0f;
            qi_val   = (j < len) ? (s_q[j][tid] * expf(s_G[j][tid]))         : 0.0f;
        }
        __nv_bfloat16 kq_hi, kq_lo, qi_hi, qi_lo;
        l33_f32_to_bf16_hilo(kq_val, kq_hi, kq_lo);
        l33_f32_to_bf16_hilo(qi_val, qi_hi, qi_lo);
        const size_t idx = off16 + static_cast<size_t>(j) * kKdaHeadDim + tid;
        bufs.d_Kq_hi[idx] = kq_hi; bufs.d_Kq_lo[idx] = kq_lo;
        bufs.d_Qi_hi[idx] = qi_hi; bufs.d_Qi_lo[idx] = qi_lo;
        s_q[j][tid] = k_init_j;
        s_v[j][tid] = v_sc_j;
    }
    __syncthreads();

    for (uint32_t r = 0u; r < 16u; ++r) {
        float w_val = 0.0f, u_val = 0.0f;
        if (r < len) {
            for (uint32_t j = 0u; j <= r; ++j) {
                const float mrj = s_M[r][j];
                w_val = fmaf(mrj, s_q[j][tid], w_val);
                u_val = fmaf(mrj, s_v[j][tid], u_val);
            }
        }
        __nv_bfloat16 w_hi, w_lo;
        l33_f32_to_bf16_hilo(w_val, w_hi, w_lo);
        const size_t idx = off16 + static_cast<size_t>(r) * kKdaHeadDim + tid;
        bufs.d_W_hi[idx] = w_hi;
        bufs.d_W_lo[idx] = w_lo;
        bufs.d_U   [idx] = u_val;
    }

    bufs.d_D[slot * kKdaHeadDim + tid] = can_factor ? (e_mid * e_mid) : expf(G_end);
    for (uint32_t idx = tid; idx < 256u; idx += 128u) {
        bufs.d_L[slot * 256ULL + idx] = s_L[idx >> 4u][idx & 15u];
    }
}

__global__ __launch_bounds__(128, 2)
void k_l33_kda_tc_scan(
    L33KdaTcStripeBufs bufs,
    float* __restrict__ ssm_state,
    float* __restrict__ y_out,
    uint32_t tok_start, uint32_t stripe_T, uint32_t n_chunks, uint32_t nh)
{
    const uint32_t vb = blockIdx.x;
    const uint32_t h  = blockIdx.y;
    if (vb >= 4u || h >= nh || n_chunks == 0u) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t v0   = vb * 32u;

    __shared__ __align__(16) __nv_bfloat16 s_S_hi[128][32];
    __shared__ __align__(16) __nv_bfloat16 s_S_lo[128][32];
    __shared__ __align__(16) __nv_bfloat16 s_A_hi[16][128];
    __shared__ __align__(16) __nv_bfloat16 s_A_lo[16][128];
    __shared__ __align__(16) __nv_bfloat16 s_V_hi[16][32];
    __shared__ __align__(16) __nv_bfloat16 s_V_lo[16][32];
    __shared__ __align__(16) __nv_bfloat16 s_L_hi[16][16];
    __shared__ __align__(16) __nv_bfloat16 s_L_lo[16][16];
    __shared__ float s_D[128];

    const uint32_t g    = lane >> 2u;
    const uint32_t t    = lane & 3u;
    const uint32_t la_r = lane & 15u;
    const uint32_t la_c = lane >> 4u;

    float* g_S = ssm_state + static_cast<size_t>(h) * (kKdaHeadDim * kKdaHeadDim);
    for (uint32_t r = warp * 32u; r < warp * 32u + 32u; ++r) {
        const float sv = g_S[static_cast<size_t>(r) * kKdaHeadDim + v0 + lane];
        __nv_bfloat16 hi, lo;
        l33_f32_to_bf16_hilo(sv, hi, lo);
        const uint32_t col = (l33_swz4_c8(r, lane >> 3u) << 3u) | (lane & 7u);
        s_S_hi[r][col] = hi;
        s_S_lo[r][col] = lo;
    }
    __syncthreads();

    auto load_A16x128 = [&](const __nv_bfloat16* g_hi, const __nv_bfloat16* g_lo) {
#pragma unroll
        for (uint32_t it = 0u; it < 2u; ++it) {
            const uint32_t idx = tid + it * 128u;
            const uint32_t r   = idx >> 4u;
            const uint32_t c8  = idx & 15u;
            const uint32_t sc8 = l33_swz8_c8(r, c8);
            *reinterpret_cast<uint4*>(&s_A_hi[r][sc8 << 3u]) =
                *reinterpret_cast<const uint4*>(&g_hi[r * 128u + (c8 << 3u)]);
            *reinterpret_cast<uint4*>(&s_A_lo[r][sc8 << 3u]) =
                *reinterpret_cast<const uint4*>(&g_lo[r * 128u + (c8 << 3u)]);
        }
    };

    auto hmma_A_S = [&](float& c0, float& c1, float& c2, float& c3) {
        c0 = 0.0f; c1 = 0.0f; c2 = 0.0f; c3 = 0.0f;
#pragma unroll 4
        for (uint32_t k0 = 0u; k0 < 128u; k0 += 16u) {
            const uint32_t kc8 = (k0 >> 3u) + la_c;
            uint32_t ah0, ah1, ah2, ah3, al0, al1, al2, al3;
            l33_ldmatrix_x4(ah0, ah1, ah2, ah3, &s_A_hi[la_r][l33_swz8_c8(la_r, kc8) << 3u]);
            l33_ldmatrix_x4(al0, al1, al2, al3, &s_A_lo[la_r][l33_swz8_c8(la_r, kc8) << 3u]);

            const uint32_t br  = k0 + la_r;
            const uint32_t bc8 = l33_swz4_c8(br, warp);
            uint32_t bh0, bh1, bl0, bl1;
            l33_ldmatrix_x2_trans(bh0, bh1, &s_S_hi[br][bc8 << 3u]);
            l33_ldmatrix_x2_trans(bl0, bl1, &s_S_lo[br][bc8 << 3u]);

            l33_mma_m16n8k16_bf16(c0, c1, c2, c3, ah0, ah1, ah2, ah3, bh0, bh1);
            l33_mma_m16n8k16_bf16(c0, c1, c2, c3, ah0, ah1, ah2, ah3, bl0, bl1);
            l33_mma_m16n8k16_bf16(c0, c1, c2, c3, al0, al1, al2, al3, bh0, bh1);
        }
    };

    for (uint32_t c = 0u; c < n_chunks; ++c) {
        const uint32_t t0  = c * kKdaTcChunk;
        const uint32_t len = (stripe_T - t0 < kKdaTcChunk) ? (stripe_T - t0) : kKdaTcChunk;
        const size_t slot  = static_cast<size_t>(h) * n_chunks + c;
        const size_t off16 = slot * (16ULL * kKdaHeadDim);

        load_A16x128(bufs.d_W_hi + off16, bufs.d_W_lo + off16);
        __syncthreads();

        float ws0, ws1, ws2, ws3;
        hmma_A_S(ws0, ws1, ws2, ws3);

        const float* gU = bufs.d_U + off16;
        const uint32_t vc0 = warp * 8u + t * 2u;
        const float vn0 = gU[static_cast<size_t>(g)      * kKdaHeadDim + v0 + vc0 + 0u] - ws0;
        const float vn1 = gU[static_cast<size_t>(g)      * kKdaHeadDim + v0 + vc0 + 1u] - ws1;
        const float vn2 = gU[static_cast<size_t>(g + 8u) * kKdaHeadDim + v0 + vc0 + 0u] - ws2;
        const float vn3 = gU[static_cast<size_t>(g + 8u) * kKdaHeadDim + v0 + vc0 + 1u] - ws3;

        {
            __nv_bfloat16 h0, l0, h1, l1, h2, l2, h3, l3;
            l33_f32_to_bf16_hilo(vn0, h0, l0);
            l33_f32_to_bf16_hilo(vn1, h1, l1);
            l33_f32_to_bf16_hilo(vn2, h2, l2);
            l33_f32_to_bf16_hilo(vn3, h3, l3);
            const uint32_t c_lo = (l33_swz4_c8(g,      warp) << 3u) + t * 2u;
            const uint32_t c_hi = (l33_swz4_c8(g + 8u, warp) << 3u) + t * 2u;
            s_V_hi[g     ][c_lo + 0u] = h0; s_V_hi[g     ][c_lo + 1u] = h1;
            s_V_lo[g     ][c_lo + 0u] = l0; s_V_lo[g     ][c_lo + 1u] = l1;
            s_V_hi[g + 8u][c_hi + 0u] = h2; s_V_hi[g + 8u][c_hi + 1u] = h3;
            s_V_lo[g + 8u][c_hi + 0u] = l2; s_V_lo[g + 8u][c_hi + 1u] = l3;
        }
        __syncthreads();
        load_A16x128(bufs.d_Qi_hi + off16, bufs.d_Qi_lo + off16);
        for (uint32_t idx = tid; idx < 256u; idx += 128u) {
            const float lv = bufs.d_L[slot * 256ULL + idx];
            __nv_bfloat16 lh, ll;
            l33_f32_to_bf16_hilo(lv, lh, ll);
            s_L_hi[idx >> 4u][idx & 15u] = lh;
            s_L_lo[idx >> 4u][idx & 15u] = ll;
        }
        s_D[tid] = bufs.d_D[slot * kKdaHeadDim + tid];
        __syncthreads();

        float y0, y1, y2, y3;
        hmma_A_S(y0, y1, y2, y3);
        {
            uint32_t lh0, lh1, lh2, lh3, ll0, ll1, ll2, ll3;
            l33_ldmatrix_x4(lh0, lh1, lh2, lh3, &s_L_hi[la_r][la_c << 3u]);
            l33_ldmatrix_x4(ll0, ll1, ll2, ll3, &s_L_lo[la_r][la_c << 3u]);
            uint32_t vh0, vh1, vl0, vl1;
            const uint32_t vc8 = l33_swz4_c8(la_r, warp);
            l33_ldmatrix_x2_trans(vh0, vh1, &s_V_hi[la_r][vc8 << 3u]);
            l33_ldmatrix_x2_trans(vl0, vl1, &s_V_lo[la_r][vc8 << 3u]);
            l33_mma_m16n8k16_bf16(y0, y1, y2, y3, lh0, lh1, lh2, lh3, vh0, vh1);
            l33_mma_m16n8k16_bf16(y0, y1, y2, y3, lh0, lh1, lh2, lh3, vl0, vl1);
            l33_mma_m16n8k16_bf16(y0, y1, y2, y3, ll0, ll1, ll2, ll3, vh0, vh1);
        }
        if (y_out != nullptr) {
            if (g < len) {
                const size_t yb = (static_cast<size_t>(tok_start + t0 + g) * nh + h) * kKdaHeadDim + v0 + vc0;
                y_out[yb + 0u] = y0;
                y_out[yb + 1u] = y1;
            }
            if (g + 8u < len) {
                const size_t yb = (static_cast<size_t>(tok_start + t0 + g + 8u) * nh + h) * kKdaHeadDim + v0 + vc0;
                y_out[yb + 0u] = y2;
                y_out[yb + 1u] = y3;
            }
        }
        __syncthreads();

        load_A16x128(bufs.d_Kq_hi + off16, bufs.d_Kq_lo + off16);
        __syncthreads();

        uint32_t vh0, vh1, vl0, vl1;
        {
            const uint32_t vc8 = l33_swz4_c8(la_r, warp);
            l33_ldmatrix_x2_trans(vh0, vh1, &s_V_hi[la_r][vc8 << 3u]);
            l33_ldmatrix_x2_trans(vl0, vl1, &s_V_lo[la_r][vc8 << 3u]);
        }

#pragma unroll 4
        for (uint32_t d0 = 0u; d0 < 128u; d0 += 16u) {
            const uint32_t kc8_0 = (d0 >> 3u);
            const uint32_t kc8_1 = kc8_0 + 1u;
            const uint32_t sr_r = ((lane >> 4u) << 3u) + (lane & 7u);
            const uint32_t sr_c = ((lane >> 3u) & 1u) ? kc8_1 : kc8_0;
            uint32_t kh0, kh1, kh2, kh3, kl0, kl1, kl2, kl3;
            l33_ldmatrix_x4_trans(kh0, kh1, kh2, kh3, &s_A_hi[sr_r][l33_swz8_c8(sr_r, sr_c) << 3u]);
            l33_ldmatrix_x4_trans(kl0, kl1, kl2, kl3, &s_A_lo[sr_r][l33_swz8_c8(sr_r, sr_c) << 3u]);

            float ds0 = 0.0f, ds1 = 0.0f, ds2 = 0.0f, ds3 = 0.0f;
            l33_mma_m16n8k16_bf16(ds0, ds1, ds2, ds3, kh0, kh1, kh2, kh3, vh0, vh1);
            l33_mma_m16n8k16_bf16(ds0, ds1, ds2, ds3, kh0, kh1, kh2, kh3, vl0, vl1);
            l33_mma_m16n8k16_bf16(ds0, ds1, ds2, ds3, kl0, kl1, kl2, kl3, vh0, vh1);

            const uint32_t r_lo = d0 + g;
            const uint32_t r_hi = d0 + g + 8u;
            const uint32_t c_lo = (l33_swz4_c8(r_lo, warp) << 3u) + t * 2u;
            const uint32_t c_hi = (l33_swz4_c8(r_hi, warp) << 3u) + t * 2u;
            const float d_lo = s_D[r_lo];
            const float d_hi = s_D[r_hi];

            const float ns0 = fmaf(d_lo, __bfloat162float(s_S_hi[r_lo][c_lo + 0u]) + __bfloat162float(s_S_lo[r_lo][c_lo + 0u]), ds0);
            const float ns1 = fmaf(d_lo, __bfloat162float(s_S_hi[r_lo][c_lo + 1u]) + __bfloat162float(s_S_lo[r_lo][c_lo + 1u]), ds1);
            const float ns2 = fmaf(d_hi, __bfloat162float(s_S_hi[r_hi][c_hi + 0u]) + __bfloat162float(s_S_lo[r_hi][c_hi + 0u]), ds2);
            const float ns3 = fmaf(d_hi, __bfloat162float(s_S_hi[r_hi][c_hi + 1u]) + __bfloat162float(s_S_lo[r_hi][c_hi + 1u]), ds3);

            __nv_bfloat16 nh0, nl0, nh1, nl1, nh2, nl2, nh3, nl3;
            l33_f32_to_bf16_hilo(ns0, nh0, nl0);
            l33_f32_to_bf16_hilo(ns1, nh1, nl1);
            l33_f32_to_bf16_hilo(ns2, nh2, nl2);
            l33_f32_to_bf16_hilo(ns3, nh3, nl3);
            s_S_hi[r_lo][c_lo + 0u] = nh0; s_S_lo[r_lo][c_lo + 0u] = nl0;
            s_S_hi[r_lo][c_lo + 1u] = nh1; s_S_lo[r_lo][c_lo + 1u] = nl1;
            s_S_hi[r_hi][c_hi + 0u] = nh2; s_S_lo[r_hi][c_hi + 0u] = nl2;
            s_S_hi[r_hi][c_hi + 1u] = nh3; s_S_lo[r_hi][c_hi + 1u] = nl3;
        }
        __syncthreads();
    }

    for (uint32_t r = warp * 32u; r < warp * 32u + 32u; ++r) {
        const uint32_t col = (l33_swz4_c8(r, lane >> 3u) << 3u) | (lane & 7u);
        g_S[static_cast<size_t>(r) * kKdaHeadDim + v0 + lane] =
            __bfloat162float(s_S_hi[r][col]) + __bfloat162float(s_S_lo[r][col]);
    }
}

/* ============================================================================
 * 6. Multi-CTA Split-KV CSA-MLA Decode (M=1..16, constant n_splits -> 0-ULP!)
 *    + Fast BF16 TC FlashAttention CSA-MLA Prefill (mma.sync.aligned.m16n8k16!)
 * ============================================================================ */

inline constexpr uint32_t kMlaSplitKMax = 16u;

__global__ __launch_bounds__(128, 4)
void k_l33_mla_sdpa_csa_splitk_part(
    const float*         __restrict__ q_abs,
    const float*         __restrict__ q_rope,
    const __nv_bfloat16* __restrict__ c_kv_bf16,
    const __nv_bfloat16* __restrict__ k_pe_bf16,
    const uint8_t*       __restrict__ c_kv_fp8,
    const float*         __restrict__ c_kv_scale,
    const int32_t*       __restrict__ topk_blk,
    float*               __restrict__ part_o,
    float*               __restrict__ part_m,
    float*               __restrict__ part_l,
    uint32_t M, uint32_t H_loc, uint32_t n_splits,
    uint32_t pos0_host,
    const int32_t*       __restrict__ d_pos_dev     = nullptr,
    float    scale         = kMlaScale,
    uint32_t q_rope_stride = kMlaQkRope)
{
    BE_PDL_ENTRY();
    const uint32_t h   = blockIdx.x;
    const uint32_t sp  = blockIdx.y;
    const uint32_t m   = blockIdx.z;
    const uint32_t tid = threadIdx.x;
    if (h >= H_loc || sp >= n_splits || m >= M) return;

    const uint32_t pos        = (d_pos_dev ? static_cast<uint32_t>(d_pos_dev[0]) : pos0_host) + m;
    const uint32_t total_len  = pos + 1u;
    const bool     use_sparse = (topk_blk != nullptr) && (total_len >= kCsaSparseThreshold);
    const uint32_t tail_start = (total_len >> 2u) << 2u;
    const uint32_t tail_len   = total_len - tail_start;
    const uint32_t num_items  = use_sparse ? (kCsaTopKTokens + tail_len) : total_len;

    const uint32_t chunk = (num_items + n_splits - 1u) / n_splits;
    const uint32_t it0   = sp * chunk;
    const uint32_t it1   = (it0 + chunk < num_items) ? (it0 + chunk) : num_items;

    const size_t sp_idx = (static_cast<size_t>(m) * H_loc + h) * n_splits + sp;
    if (it0 >= it1) {
        if (tid == 0u) {
            part_m[sp_idx] = -CUDART_INF_F;
            part_l[sp_idx] = 0.0f;
        }
        return;
    }

    const int32_t* my_blks = use_sparse ? (topk_blk + static_cast<size_t>(m) * kCsaTopKBlocks) : nullptr;
    const float* qa = q_abs  + (static_cast<size_t>(m) * H_loc + h) * kMlaKvLora;
    const float* qr = q_rope + (static_cast<size_t>(m) * H_loc + h) * q_rope_stride;
    const float4 qv = *reinterpret_cast<const float4*>(qa + tid * 4u);
    const float qr0 = (tid < kMlaQkRope) ? qr[tid] : 0.0f;

    __shared__ float s_red[4];
    const uint32_t warp  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t c_grp = tid >> 3u;
    const bool use_c_fp8 = (c_kv_fp8 != nullptr && c_kv_scale != nullptr);

    float run_m = -CUDART_INF_F;
    float run_l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (uint32_t it = it0; it < it1; ++it) {
        uint32_t kv_pos;
        if (use_sparse) {
            kv_pos = (it < kCsaTopKTokens)
                ? (static_cast<uint32_t>(my_blks[it >> 2u]) * kCsaBlockSize + (it & 3u))
                : (tail_start + (it - kCsaTopKTokens));
        } else {
            kv_pos = it;
        }

        float k0, k1, k2, k3;
        if (use_c_fp8) {
            const float csc = __ldg(&c_kv_scale[static_cast<size_t>(kv_pos) * 16ULL + c_grp]);
            const uint32_t pk4 = *reinterpret_cast<const uint32_t*>(c_kv_fp8 + static_cast<size_t>(kv_pos) * kMlaKvLora + tid * 4u);
            k0 = l33_fp8_e4m3_to_f32(static_cast<uint8_t>( pk4         & 0xFFu)) * csc;
            k1 = l33_fp8_e4m3_to_f32(static_cast<uint8_t>((pk4 >>  8u) & 0xFFu)) * csc;
            k2 = l33_fp8_e4m3_to_f32(static_cast<uint8_t>((pk4 >> 16u) & 0xFFu)) * csc;
            k3 = l33_fp8_e4m3_to_f32(static_cast<uint8_t>((pk4 >> 24u) & 0xFFu)) * csc;
        } else {
            const uint2 b4 = *reinterpret_cast<const uint2*>(c_kv_bf16 + static_cast<size_t>(kv_pos) * kMlaKvLora + tid * 4u);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b4.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b4.y));
            k0 = f0.x; k1 = f0.y; k2 = f1.x; k3 = f1.y;
        }

        float dot = fmaf(qv.x, k0, fmaf(qv.y, k1, fmaf(qv.z, k2, qv.w * k3)));
        if (tid < kMlaQkRope && k_pe_bf16 != nullptr) {
            dot = fmaf(qr0, __bfloat162float(__ldg(&k_pe_bf16[static_cast<size_t>(kv_pos) * kMlaQkRope + tid])), dot);
        }

        const float wsum = l33_warp_sum(dot);
        if (lane == 0u) s_red[warp] = wsum;
        __syncthreads();
        const float s_val = ((s_red[0] + s_red[1]) + (s_red[2] + s_red[3])) * scale;
        __syncthreads();

        const float new_m = fmaxf(run_m, s_val);
        const float alpha = (run_m > -1e30f) ? expf(run_m - new_m) : 0.0f;
        const float p     = expf(s_val - new_m);
        run_l = run_l * alpha + p;
        run_m = new_m;
        o0 = fmaf(p, k0, o0 * alpha);
        o1 = fmaf(p, k1, o1 * alpha);
        o2 = fmaf(p, k2, o2 * alpha);
        o3 = fmaf(p, k3, o3 * alpha);
    }

    if (tid == 0u) {
        part_m[sp_idx] = run_m;
        part_l[sp_idx] = run_l;
    }
    float* po = part_o + sp_idx * kMlaKvLora;
    *reinterpret_cast<float4*>(po + tid * 4u) = make_float4(o0, o1, o2, o3);
}

__global__ __launch_bounds__(128, 4)
void k_l33_mla_sdpa_csa_splitk_reduce(
    const float* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    float*       __restrict__ attn_lat,
    uint32_t M, uint32_t H_loc, uint32_t n_splits)
{
    BE_PDL_ENTRY();
    const uint32_t h   = blockIdx.x;
    const uint32_t m   = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (h >= H_loc || m >= M) return;

    __shared__ float s_w[kMlaSplitKMax];
    __shared__ float s_inv_l;

    const size_t base = (static_cast<size_t>(m) * H_loc + h) * n_splits;
    if (tid < 32u) {
        const bool ok  = (tid < n_splits);
        const float lv = ok ? part_l[base + tid] : 0.0f;
        const bool has = (lv > 0.0f);
        const float mv = has ? part_m[base + tid] : -CUDART_INF_F;
        const float gm = l33_warp_max(mv);
        const float w  = has ? expf(mv - gm) : 0.0f;
        const float gl = l33_warp_sum(lv * w);
        if (tid < kMlaSplitKMax) s_w[tid] = w;
        if (tid == 0u) s_inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    }
    __syncthreads();

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (uint32_t sp = 0u; sp < n_splits; ++sp) {
        const float w = s_w[sp];
        if (w > 0.0f) {
            const float4 pv = *reinterpret_cast<const float4*>(part_o + (base + sp) * kMlaKvLora + tid * 4u);
            o0 = fmaf(w, pv.x, o0);
            o1 = fmaf(w, pv.y, o1);
            o2 = fmaf(w, pv.z, o2);
            o3 = fmaf(w, pv.w, o3);
        }
    }
    const float inv_l = s_inv_l;
    float* dst = attn_lat + (static_cast<size_t>(m) * H_loc + h) * kMlaKvLora;
    *reinterpret_cast<float4*>(dst + tid * 4u) = make_float4(o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l);
}

/* 2H. The FP32 products of the absorbed attention on the tensor cores, for prompts.
 *     Same sums as k_l33_mla_q_absorb, k_l33_csa_score_blocks and k_l33_mla_v_unembed_scalar_gate, with BF16 inputs.
 *     Block: 4 warps, 64 rows x 128 columns; each warp owns 32 rows x 64 columns. The row strides of the
 *     two tiles give every lane its own bank when it loads the 32-bit words of its mma fragment. */
constexpr uint32_t kL33TcRows = 64u, kL33TcCols = 128u, kL33TcK = 128u;
constexpr uint32_t kL33TcStrideA = 68u, kL33TcStrideB = 136u;

/* A[row][k / 2]: k = 0..127 of up to 64 rows; row r starts at src + r * stride. */
static __device__ __forceinline__ void l33_tc_load_a(
    uint32_t (&s_a)[kL33TcRows][kL33TcStrideA], const float* __restrict__ src, size_t stride, uint32_t rows)
{
    const uint32_t lane = threadIdx.x & 31u;
#pragma unroll 4
    for (uint32_t r = threadIdx.x >> 5u; r < kL33TcRows; r += 4u) {
        uint2 w = make_uint2(0u, 0u);
        if (r < rows) {
            const float4 f = *reinterpret_cast<const float4*>(src + static_cast<size_t>(r) * stride + lane * 4u);
            w = make_uint2(l33_pack_bf16x2(__float2bfloat16(f.x), __float2bfloat16(f.y)),
                           l33_pack_bf16x2(__float2bfloat16(f.z), __float2bfloat16(f.w)));
        }
        *reinterpret_cast<uint2*>(&s_a[r][lane * 2u]) = w;
    }
}

/* acc += A * B, B[k / 2][column] holding k and k + 1 of one column in a word.
 * acc[mb][nb][0..3]: rows mb * 16 + (lane >> 2) and + 8, columns nb * 8 + (lane & 3) * 2 and + 1. */
static __device__ __forceinline__ void l33_tc_mac(
    float (&acc)[2][8][4], const uint32_t (&s_a)[kL33TcRows][kL33TcStrideA],
    const uint32_t (&s_b)[kL33TcK / 2u][kL33TcStrideB])
{
    const uint32_t warp = threadIdx.x >> 5u, g = (threadIdx.x & 31u) >> 2u, t = threadIdx.x & 3u;
    const uint32_t r0 = (warp & 1u) * 32u + g, c0 = (warp >> 1u) * 64u + g;
#pragma unroll 1
    for (uint32_t k = 0u; k < kL33TcK / 2u; k += 8u) {
        uint32_t a[2][4];
#pragma unroll
        for (uint32_t mb = 0u; mb < 2u; ++mb) {
            const uint32_t r = r0 + mb * 16u;
            a[mb][0] = s_a[r][k + t];
            a[mb][1] = s_a[r + 8u][k + t];
            a[mb][2] = s_a[r][k + 4u + t];
            a[mb][3] = s_a[r + 8u][k + 4u + t];
        }
#pragma unroll
        for (uint32_t nb = 0u; nb < 8u; ++nb) {
            const uint32_t b0 = s_b[k + t][c0 + nb * 8u], b1 = s_b[k + 4u + t][c0 + nb * 8u];
#pragma unroll
            for (uint32_t mb = 0u; mb < 2u; ++mb) {
                l33_mma_m16n8k16_bf16(acc[mb][nb][0], acc[mb][nb][1], acc[mb][nb][2], acc[mb][nb][3],
                                      a[mb][0], a[mb][1], a[mb][2], a[mb][3], b0, b1);
            }
        }
    }
}

static __device__ __forceinline__ void l33_tc_zero(float (&acc)[2][8][4])
{
#pragma unroll
    for (uint32_t mb = 0u; mb < 2u; ++mb)
#pragma unroll
        for (uint32_t nb = 0u; nb < 8u; ++nb)
            acc[mb][nb][0] = acc[mb][nb][1] = acc[mb][nb][2] = acc[mb][nb][3] = 0.0f;
}

/* Grid: dim3(4, H_loc, (M + 63) / 64), Block: 128. */
__global__ __launch_bounds__(128, 4)
void k_l33_mla_q_absorb_tc(
    const float*         __restrict__ q_in,   /* [M, H_loc, q_head_stride] (reads 0..127) */
    const __nv_bfloat16* __restrict__ w_kc,   /* [H_loc, 128, 512] BF16 */
    float*               __restrict__ q_abs,  /* [M, H_loc, 512] FP32 */
    uint32_t M, uint32_t H_loc, uint32_t q_head_stride)
{
    BE_PDL_ENTRY();
    const uint32_t c0 = blockIdx.x * kL33TcCols, h = blockIdx.y, m0 = blockIdx.z * kL33TcRows;
    if (h >= H_loc || m0 >= M || c0 >= kMlaKvLora) return;
    __shared__ __align__(16) uint32_t s_a[kL33TcRows][kL33TcStrideA];
    __shared__ __align__(16) uint32_t s_b[kL33TcK / 2u][kL33TcStrideB];
    const uint32_t tid = threadIdx.x;

    l33_tc_load_a(s_a, q_in + (static_cast<size_t>(m0) * H_loc + h) * q_head_stride,
                  static_cast<size_t>(H_loc) * q_head_stride, M - m0);
    const __nv_bfloat16* w = w_kc + static_cast<size_t>(h) * (kMlaQkNope * kMlaKvLora) + c0 + (tid & 15u) * 8u;
    for (uint32_t p = tid >> 4u; p < kL33TcK / 2u; p += 8u) {
        const uint4 x = l33_ld_stream_u4(w + static_cast<size_t>(p * 2u) * kMlaKvLora);
        const uint4 y = l33_ld_stream_u4(w + static_cast<size_t>(p * 2u + 1u) * kMlaKvLora);
        uint4* dst = reinterpret_cast<uint4*>(&s_b[p][(tid & 15u) * 8u]);
        dst[0] = make_uint4((x.x & 0xFFFFu) | (y.x << 16u), (x.x >> 16u) | (y.x & 0xFFFF0000u),
                            (x.y & 0xFFFFu) | (y.y << 16u), (x.y >> 16u) | (y.y & 0xFFFF0000u));
        dst[1] = make_uint4((x.z & 0xFFFFu) | (y.z << 16u), (x.z >> 16u) | (y.z & 0xFFFF0000u),
                            (x.w & 0xFFFFu) | (y.w << 16u), (x.w >> 16u) | (y.w & 0xFFFF0000u));
    }
    __syncthreads();

    float acc[2][8][4];
    l33_tc_zero(acc);
    l33_tc_mac(acc, s_a, s_b);

    const uint32_t warp = tid >> 5u, g = (tid & 31u) >> 2u, t = tid & 3u;
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t m = m0 + (warp & 1u) * 32u + i * 8u + g;
        if (m >= M) continue;
        float* dst = q_abs + (static_cast<size_t>(m) * H_loc + h) * kMlaKvLora + c0 + (warp >> 1u) * 64u + t * 2u;
#pragma unroll
        for (uint32_t nb = 0u; nb < 8u; ++nb)
            *reinterpret_cast<float2*>(dst + nb * 8u) =
                make_float2(acc[i >> 1u][nb][(i & 1u) * 2u], acc[i >> 1u][nb][(i & 1u) * 2u + 1u]);
    }
}

/* Scores of 128 key blocks for 2 tokens: sum over the 32 heads of max(0, q . k) * w.
 * Grid: dim3((n_blks + 127) / 128, (M + 1) / 2), Block: 128. Pair with k_l33_csa_select_topk512. */
__global__ __launch_bounds__(128, 4)
void k_l33_csa_score_blocks_tc(
    const float* __restrict__ q_ix,        /* [M, 32, 128] */
    const float* __restrict__ idx_w,       /* [M, 32] */
    const float* __restrict__ k_blk_cache, /* [max_blocks, 128] */
    float*       __restrict__ idx_scores,  /* [M, max_blocks] */
    uint32_t M, uint32_t n_blks, uint32_t max_blocks)
{
    BE_PDL_ENTRY();
    const uint32_t b0 = blockIdx.x * kL33TcCols, m0 = blockIdx.y * 2u;
    if (m0 >= M || b0 >= n_blks) return;
    __shared__ __align__(16) uint32_t s_a[kL33TcRows][kL33TcStrideA];
    __shared__ __align__(16) uint32_t s_b[kL33TcK / 2u][kL33TcStrideB];
    const uint32_t tid = threadIdx.x, lane = tid & 31u;

    l33_tc_load_a(s_a, q_ix + static_cast<size_t>(m0) * (kCsaIdxHeads * kCsaIdxDim), kCsaIdxDim, (M - m0) * kCsaIdxHeads);
    for (uint32_t c = tid >> 5u; c < kL33TcCols; c += 4u) {
        float4 f = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (b0 + c < n_blks) f = *reinterpret_cast<const float4*>(k_blk_cache + static_cast<size_t>(b0 + c) * kCsaIdxDim + lane * 4u);
        s_b[lane * 2u][c]      = l33_pack_bf16x2(__float2bfloat16(f.x), __float2bfloat16(f.y));
        s_b[lane * 2u + 1u][c] = l33_pack_bf16x2(__float2bfloat16(f.z), __float2bfloat16(f.w));
    }
    __syncthreads();

    float acc[2][8][4];
    l33_tc_zero(acc);
    l33_tc_mac(acc, s_a, s_b);

    const uint32_t warp = tid >> 5u, g = lane >> 2u, t = lane & 3u, m = m0 + (warp & 1u);
    if (m >= M) return;
    float hw[4];
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) hw[i] = __ldg(&idx_w[static_cast<size_t>(m) * kCsaIdxHeads + i * 8u + g]);
#pragma unroll
    for (uint32_t nb = 0u; nb < 8u; ++nb) {
        float s[2];
#pragma unroll
        for (uint32_t j = 0u; j < 2u; ++j) {
            s[j] = (fmaxf(acc[0][nb][j], 0.0f) * hw[0] + fmaxf(acc[0][nb][2u + j], 0.0f) * hw[1]) +
                   (fmaxf(acc[1][nb][j], 0.0f) * hw[2] + fmaxf(acc[1][nb][2u + j], 0.0f) * hw[3]);
            s[j] += __shfl_xor_sync(0xFFFFFFFFu, s[j], 16);
            s[j] += __shfl_xor_sync(0xFFFFFFFFu, s[j], 8);
            s[j] += __shfl_xor_sync(0xFFFFFFFFu, s[j], 4);
        }
        const uint32_t b = b0 + (warp >> 1u) * 64u + nb * 8u + t * 2u;
        if (g == 0u) {
            float* dst = idx_scores + static_cast<size_t>(m) * max_blocks + b;
            if (b < n_blks) dst[0] = s[0];
            if (b + 1u < n_blks) dst[1] = s[1];
        }
    }
}

/* Grid: dim3(H_loc, (M + 63) / 64), Block: 128. The 512 latent columns go through in four steps of 128. */
__global__ __launch_bounds__(128, 4)
void k_l33_mla_v_unembed_scalar_gate_tc(
    const float*         __restrict__ attn_lat, /* [M, H_loc, 512] FP32 */
    const __nv_bfloat16* __restrict__ w_vc,     /* [H_loc, 128, 512] BF16 */
    const float*         __restrict__ g_proj,   /* [M, H_loc] FP32 scalar gate per head (nullable) */
    float*               __restrict__ o_out,    /* [M, H_loc, 128] FP32 */
    uint32_t M, uint32_t H_loc)
{
    BE_PDL_ENTRY();
    const uint32_t h = blockIdx.x, m0 = blockIdx.y * kL33TcRows;
    if (h >= H_loc || m0 >= M) return;
    __shared__ __align__(16) uint32_t s_a[kL33TcRows][kL33TcStrideA];
    __shared__ __align__(16) uint32_t s_b[kL33TcK / 2u][kL33TcStrideB];
    const uint32_t tid = threadIdx.x;
    const float* lat = attn_lat + (static_cast<size_t>(m0) * H_loc + h) * kMlaKvLora;
    const __nv_bfloat16* w = w_vc + static_cast<size_t>(h) * (kMlaVDim * kMlaKvLora);

    float acc[2][8][4];
    l33_tc_zero(acc);
#pragma unroll 1
    for (uint32_t k0 = 0u; k0 < kMlaKvLora; k0 += kL33TcK) {
        l33_tc_load_a(s_a, lat + k0, static_cast<size_t>(H_loc) * kMlaKvLora, M - m0);
        for (uint32_t i = tid; i < kL33TcCols * (kL33TcK / 8u); i += 128u) {
            const uint32_t c = ((i >> 5u) & 7u) * 16u + ((i & 31u) >> 1u);          /* 16 columns a warp, */
            const uint32_t k8 = (i >> 8u) * 2u + (i & 1u);                          /* 16 values of k each */
            const uint4 x = l33_ld_stream_u4(w + static_cast<size_t>(c) * kMlaKvLora + k0 + k8 * 8u);
            s_b[k8 * 4u + 0u][c] = x.x;
            s_b[k8 * 4u + 1u][c] = x.y;
            s_b[k8 * 4u + 2u][c] = x.z;
            s_b[k8 * 4u + 3u][c] = x.w;
        }
        __syncthreads();
        l33_tc_mac(acc, s_a, s_b);
        __syncthreads();
    }

    const uint32_t warp = tid >> 5u, g = (tid & 31u) >> 2u, t = tid & 3u;
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t m = m0 + (warp & 1u) * 32u + i * 8u + g;
        if (m >= M) continue;
        const float gate = g_proj ? l33_sigmoid_f32(__ldg(&g_proj[static_cast<size_t>(m) * H_loc + h])) : 1.0f;
        float* dst = o_out + (static_cast<size_t>(m) * H_loc + h) * kMlaVDim + (warp >> 1u) * 64u + t * 2u;
#pragma unroll
        for (uint32_t nb = 0u; nb < 8u; ++nb)
            *reinterpret_cast<float2*>(dst + nb * 8u) =
                make_float2(acc[i >> 1u][nb][(i & 1u) * 2u] * gate, acc[i >> 1u][nb][(i & 1u) * 2u + 1u] * gate);
    }
}

__global__ __launch_bounds__(256, 2)
void k_l33_mla_sdpa_csa_tc(
    const float*         __restrict__ q_abs,
    const float*         __restrict__ q_rope,
    const __nv_bfloat16* __restrict__ c_kv_bf16,
    const __nv_bfloat16* __restrict__ k_pe_bf16,
    const uint8_t*       __restrict__ c_kv_fp8,
    const float*         __restrict__ c_kv_scale,
    const int32_t*       __restrict__ topk_blk,
    float*               __restrict__ attn_lat,
    uint32_t M, uint32_t H_loc, uint32_t pos0_host,
    const int32_t*       __restrict__ d_pos_dev     = nullptr,
    float    scale         = kMlaScale,
    uint32_t q_rope_stride = kMlaQkRope)
{
    BE_PDL_ENTRY();
    constexpr uint32_t BM = 16u;
    constexpr uint32_t BN = 32u;
    constexpr uint32_t D_QK = 576u;

    const uint32_t m      = blockIdx.x;
    const uint32_t h_base = blockIdx.y * BM;
    if (m >= M || h_base >= H_loc) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t wg   = warp >> 2u;
    const uint32_t wq   = warp & 3u;
    const uint32_t g    = lane >> 2u;
    const uint32_t t    = lane & 3u;

    const uint32_t pos        = (d_pos_dev ? static_cast<uint32_t>(d_pos_dev[0]) : pos0_host) + m;
    const uint32_t total_len  = pos + 1u;
    const bool     use_sparse = (topk_blk != nullptr) && (total_len >= kCsaSparseThreshold);
    const uint32_t tail_start = (total_len >> 2u) << 2u;
    const uint32_t tail_len   = total_len - tail_start;
    const uint32_t num_items  = use_sparse ? (kCsaTopKTokens + tail_len) : total_len;
    const int32_t* my_blks    = use_sparse ? (topk_blk + static_cast<size_t>(m) * kCsaTopKBlocks) : nullptr;
    const bool     use_c_fp8  = (c_kv_fp8 != nullptr && c_kv_scale != nullptr);

    __shared__ __align__(16) __nv_bfloat16 s_kv[BN][D_QK];
    __shared__               float         s_part[4][BM][BN];
    __shared__ __align__(16) __nv_bfloat16 s_p[BM][BN + 8u];
    __shared__               float         s_max[BM];
    __shared__               float         s_sum[BM];
    __shared__               float         s_alpha[BM];
    __shared__               uint8_t       s_valid[BN];

    for (uint32_t idx = tid; idx < BM * 72u; idx += 256u) {
        const uint32_t hr  = idx / 72u;
        const uint32_t c8  = idx % 72u;
        const uint32_t sc8 = l33_swz8_c8(hr, c8);
        uint4 b8 = make_uint4(0u, 0u, 0u, 0u);
        if (h_base + hr < H_loc) {
            const float* src = (c8 < 64u)
                ? (q_abs  + (static_cast<size_t>(m) * H_loc + h_base + hr) * kMlaKvLora + (c8 << 3u))
                : (q_rope + (static_cast<size_t>(m) * H_loc + h_base + hr) * q_rope_stride + ((c8 - 64u) << 3u));
            const float4 f0 = *reinterpret_cast<const float4*>(src + 0u);
            const float4 f1 = *reinterpret_cast<const float4*>(src + 4u);
            b8 = make_uint4(
                l33_pack_bf16x2(__float2bfloat16(f0.x), __float2bfloat16(f0.y)),
                l33_pack_bf16x2(__float2bfloat16(f0.z), __float2bfloat16(f0.w)),
                l33_pack_bf16x2(__float2bfloat16(f1.x), __float2bfloat16(f1.y)),
                l33_pack_bf16x2(__float2bfloat16(f1.z), __float2bfloat16(f1.w)));
        }
        *reinterpret_cast<uint4*>(&s_kv[hr][sc8 << 3u]) = b8;
    }
    if (tid < BM) {
        s_max[tid] = -1e30f;
        s_sum[tid] = 0.0f;
    }
    __syncthreads();

    const uint32_t la_r = lane & 15u;
    const uint32_t la_c = lane >> 4u;
    const uint32_t lb_r = ((lane >> 4u) << 3u) + (lane & 7u);
    const uint32_t lb_c = (lane >> 3u) & 1u;

    uint32_t q_reg[9][4];
    const uint32_t c8_lo = wq * 18u;
#pragma unroll
    for (uint32_t ki = 0u; ki < 9u; ++ki) {
        l33_ldmatrix_x4(q_reg[ki][0], q_reg[ki][1], q_reg[ki][2], q_reg[ki][3],
                        &s_kv[la_r][l33_swz8_c8(la_r, c8_lo + ki * 2u + la_c) << 3u]);
    }
    __syncthreads();

    float o_acc[8][4];
#pragma unroll
    for (uint32_t di = 0u; di < 8u; ++di) {
        o_acc[di][0] = 0.0f; o_acc[di][1] = 0.0f; o_acc[di][2] = 0.0f; o_acc[di][3] = 0.0f;
    }

    for (uint32_t tb = 0u; tb < num_items; tb += BN) {
        if (tid < BN) s_valid[tid] = (tb + tid < num_items) ? 1u : 0u;
        for (uint32_t idx = tid; idx < BN * 72u; idx += 256u) {
            const uint32_t kb  = idx / 72u;
            const uint32_t c8  = idx % 72u;
            const uint32_t sc8 = l33_swz8_c8(kb, c8);
            uint4 b8 = make_uint4(0u, 0u, 0u, 0u);
            const uint32_t it = tb + kb;
            if (it < num_items) {
                uint32_t kv_pos;
                if (use_sparse) {
                    kv_pos = (it < kCsaTopKTokens)
                        ? (static_cast<uint32_t>(my_blks[it >> 2u]) * kCsaBlockSize + (it & 3u))
                        : (tail_start + (it - kCsaTopKTokens));
                } else {
                    kv_pos = it;
                }
                if (c8 < 64u) {
                    if (use_c_fp8) {
                        const float csc = __ldg(&c_kv_scale[static_cast<size_t>(kv_pos) * 16ULL + (c8 >> 2u)]);
                        const uint2 pk8 = *reinterpret_cast<const uint2*>(c_kv_fp8 + static_cast<size_t>(kv_pos) * kMlaKvLora + (c8 << 3u));
                        const uint32_t p0 = pk8.x, p1 = pk8.y;
                        b8 = make_uint4(
                            l33_pack_bf16x2(__float2bfloat16(l33_fp8_e4m3_to_f32(p0 & 0xFFu) * csc),
                                            __float2bfloat16(l33_fp8_e4m3_to_f32((p0 >> 8u) & 0xFFu) * csc)),
                            l33_pack_bf16x2(__float2bfloat16(l33_fp8_e4m3_to_f32((p0 >> 16u) & 0xFFu) * csc),
                                            __float2bfloat16(l33_fp8_e4m3_to_f32((p0 >> 24u) & 0xFFu) * csc)),
                            l33_pack_bf16x2(__float2bfloat16(l33_fp8_e4m3_to_f32(p1 & 0xFFu) * csc),
                                            __float2bfloat16(l33_fp8_e4m3_to_f32((p1 >> 8u) & 0xFFu) * csc)),
                            l33_pack_bf16x2(__float2bfloat16(l33_fp8_e4m3_to_f32((p1 >> 16u) & 0xFFu) * csc),
                                            __float2bfloat16(l33_fp8_e4m3_to_f32((p1 >> 24u) & 0xFFu) * csc)));
                    } else {
                        b8 = l33_ld_stream_u4(c_kv_bf16 + static_cast<size_t>(kv_pos) * kMlaKvLora + (c8 << 3u));
                    }
                } else if (k_pe_bf16 != nullptr) {
                    b8 = l33_ld_stream_u4(k_pe_bf16 + static_cast<size_t>(kv_pos) * kMlaQkRope + ((c8 - 64u) << 3u));
                }
            }
            *reinterpret_cast<uint4*>(&s_kv[kb][sc8 << 3u]) = b8;
        }
        __syncthreads();

        const uint32_t k_base = wg * 16u;
        float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
        float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
#pragma unroll
        for (uint32_t ki = 0u; ki < 9u; ++ki) {
            uint32_t b0_0, b0_1, b1_0, b1_1;
            const uint32_t kb = k_base + lb_r;
            l33_ldmatrix_x4(b0_0, b0_1, b1_0, b1_1, &s_kv[kb][l33_swz8_c8(kb, c8_lo + ki * 2u + lb_c) << 3u]);
            l33_mma_m16n8k16_bf16(s0_0, s0_1, s0_2, s0_3, q_reg[ki][0], q_reg[ki][1], q_reg[ki][2], q_reg[ki][3], b0_0, b0_1);
            l33_mma_m16n8k16_bf16(s1_0, s1_1, s1_2, s1_3, q_reg[ki][0], q_reg[ki][1], q_reg[ki][2], q_reg[ki][3], b1_0, b1_1);
        }
        s_part[wq][g     ][k_base + t * 2u + 0u]      = s0_0;
        s_part[wq][g     ][k_base + t * 2u + 1u]      = s0_1;
        s_part[wq][g + 8u][k_base + t * 2u + 0u]      = s0_2;
        s_part[wq][g + 8u][k_base + t * 2u + 1u]      = s0_3;
        s_part[wq][g     ][k_base + 8u + t * 2u + 0u] = s1_0;
        s_part[wq][g     ][k_base + 8u + t * 2u + 1u] = s1_1;
        s_part[wq][g + 8u][k_base + 8u + t * 2u + 0u] = s1_2;
        s_part[wq][g + 8u][k_base + 8u + t * 2u + 1u] = s1_3;
        __syncthreads();

        {
            const uint32_t hh = tid >> 4u;
            const uint32_t kp = tid & 15u;
            const uint32_t k0 = kp * 2u;
            const uint32_t k1 = k0 + 1u;
            const bool v0 = (s_valid[k0] != 0u);
            const bool v1 = (s_valid[k1] != 0u);
            const float sc0 = v0 ? (((s_part[0][hh][k0] + s_part[1][hh][k0]) + (s_part[2][hh][k0] + s_part[3][hh][k0])) * scale) : -1e30f;
            const float sc1 = v1 ? (((s_part[0][hh][k1] + s_part[1][hh][k1]) + (s_part[2][hh][k1] + s_part[3][hh][k1])) * scale) : -1e30f;
            float nm = fmaxf(s_max[hh], fmaxf(sc0, sc1));
            nm = fmaxf(nm, __shfl_xor_sync(0xFFFFFFFFu, nm, 8));
            nm = fmaxf(nm, __shfl_xor_sync(0xFFFFFFFFu, nm, 4));
            nm = fmaxf(nm, __shfl_xor_sync(0xFFFFFFFFu, nm, 2));
            nm = fmaxf(nm, __shfl_xor_sync(0xFFFFFFFFu, nm, 1));
            const float w0 = v0 ? expf(sc0 - nm) : 0.0f;
            const float w1 = v1 ? expf(sc1 - nm) : 0.0f;
            s_p[hh][k0] = __float2bfloat16(w0);
            s_p[hh][k1] = __float2bfloat16(w1);
            float se = w0 + w1;
            se += __shfl_xor_sync(0xFFFFFFFFu, se, 8);
            se += __shfl_xor_sync(0xFFFFFFFFu, se, 4);
            se += __shfl_xor_sync(0xFFFFFFFFu, se, 2);
            se += __shfl_xor_sync(0xFFFFFFFFu, se, 1);
            if (kp == 0u) {
                const float al = (s_sum[hh] > 0.0f) ? expf(s_max[hh] - nm) : 0.0f;
                s_max[hh]   = nm;
                s_sum[hh]   = s_sum[hh] * al + se;
                s_alpha[hh] = al;
            }
        }
        __syncthreads();

        const float al_lo = s_alpha[g];
        const float al_hi = s_alpha[g + 8u];
#pragma unroll
        for (uint32_t di = 0u; di < 8u; ++di) {
            o_acc[di][0] *= al_lo; o_acc[di][1] *= al_lo;
            o_acc[di][2] *= al_hi; o_acc[di][3] *= al_hi;
        }
        const uint32_t c8_dw = warp * 8u;
#pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            const uint32_t koff = ks * 16u;
            uint32_t pa0, pa1, pa2, pa3;
            l33_ldmatrix_x4(pa0, pa1, pa2, pa3, &s_p[la_r][koff + (la_c << 3u)]);
            const uint32_t vr = koff + la_r;
#pragma unroll
            for (uint32_t dp = 0u; dp < 4u; ++dp) {
                const uint32_t di0 = dp * 2u;
                const uint32_t di1 = di0 + 1u;
                uint32_t v0_0, v0_1, v1_0, v1_1;
                l33_ldmatrix_x4_trans(v0_0, v0_1, v1_0, v1_1,
                                      &s_kv[vr][l33_swz8_c8(vr, c8_dw + di0 + la_c) << 3u]);
                l33_mma_m16n8k16_bf16(o_acc[di0][0], o_acc[di0][1], o_acc[di0][2], o_acc[di0][3],
                                      pa0, pa1, pa2, pa3, v0_0, v0_1);
                l33_mma_m16n8k16_bf16(o_acc[di1][0], o_acc[di1][1], o_acc[di1][2], o_acc[di1][3],
                                      pa0, pa1, pa2, pa3, v1_0, v1_1);
            }
        }
        __syncthreads();
    }

    const float inv_lo = (s_sum[g]      > 0.0f) ? (1.0f / s_sum[g])      : 0.0f;
    const float inv_hi = (s_sum[g + 8u] > 0.0f) ? (1.0f / s_sum[g + 8u]) : 0.0f;
    const bool ok_lo = (h_base + g < H_loc);
    const bool ok_hi = (h_base + g + 8u < H_loc);
    float* dst_lo = ok_lo ? (attn_lat + (static_cast<size_t>(m) * H_loc + h_base + g)      * kMlaKvLora + warp * 64u) : nullptr;
    float* dst_hi = ok_hi ? (attn_lat + (static_cast<size_t>(m) * H_loc + h_base + g + 8u) * kMlaKvLora + warp * 64u) : nullptr;
#pragma unroll
    for (uint32_t di = 0u; di < 8u; ++di) {
        const uint32_t col = di * 8u + t * 2u;
        if (ok_lo) *reinterpret_cast<float2*>(&dst_lo[col]) = make_float2(o_acc[di][0] * inv_lo, o_acc[di][1] * inv_lo);
        if (ok_hi) *reinterpret_cast<float2*>(&dst_hi[col]) = make_float2(o_acc[di][2] * inv_hi, o_acc[di][3] * inv_hi);
    }
}

/* ============================================================================
 * 7. Exact 67x Cauchy-Schwarz Pruned DSpark Markov + ConfidenceHead
 *    (100% bitwise identical argmax to full BF16 Markov, cuts markov_w2 DRAM
 *     reads from 322 MB -> ~5 MB per 4-slot proposal; supports TP=1 & TP=2 B16!)
 * ============================================================================ */

__global__ __launch_bounds__(256, 4)
void k_l33_dspark_markov_w2_l2(
    const __nv_bfloat16* __restrict__ w2,
    float*               __restrict__ w2_l2,
    uint32_t vocab_loc, uint32_t rank)
{
    const uint32_t v = blockIdx.x * 8u + (threadIdx.x >> 5u);
    const uint32_t lane = threadIdx.x & 31u;
    if (v >= vocab_loc) return;
    const __nv_bfloat16* row = w2 + static_cast<size_t>(v) * rank;
    float sq = 0.0f;
    for (uint32_t k = lane; k < rank; k += 32u) {
        const float x = __bfloat162float(__ldg(&row[k]));
        sq = fmaf(x, x, sq);
    }
    sq = l33_warp_sum(sq);
    if (lane == 0u) w2_l2[v] = sqrtf(fmaxf(sq, 0.0f));
}

__global__ __launch_bounds__(256, 2)
void k_l33_dspark_confidence_step(
    const float*         __restrict__ h_pre,
    const int32_t*       __restrict__ prev_tok,
    const __nv_bfloat16* __restrict__ markov_w1,
    const float*         __restrict__ conf_w,
    float conf_b,
    float*               __restrict__ conf_out,
    uint32_t vocab_full, uint32_t hidden, uint32_t rank)
{
    BE_PDL_ENTRY();
    const uint32_t tid = threadIdx.x;
    int32_t pt = prev_tok[0];
    if (pt < 0 || static_cast<uint32_t>(pt) >= vocab_full) pt = 0;
    const __nv_bfloat16* w1_row = markov_w1 + static_cast<size_t>(pt) * rank;
    float acc = 0.0f;
    for (uint32_t i = tid; i < hidden; i += 256u) {
        acc = fmaf(h_pre[i], __ldg(&conf_w[i]), acc);
    }
    for (uint32_t k = tid; k < rank; k += 256u) {
        acc = fmaf(__bfloat162float(__ldg(&w1_row[k])), __ldg(&conf_w[hidden + k]), acc);
    }
    const float tot = l33_block_sum_256(acc) + conf_b;
    if (tid == 0u) conf_out[0] = l33_sigmoid_f32(tot);
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 2)
void k_l33_dspark_markov_seed(
    const float*         __restrict__ base_logits,
    const int32_t*       __restrict__ prev_tok,
    const __nv_bfloat16* __restrict__ markov_w1,
    const __nv_bfloat16* __restrict__ markov_w2,
    float*               __restrict__ part_val,
    uint32_t vocab_loc, uint32_t vocab_full, uint32_t rank)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) float s_emb[kDsparkMarkovRank];
    __shared__ float   s_v[8];
    __shared__ int32_t s_i[8];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    int32_t pt = prev_tok[0];
    if (pt < 0 || static_cast<uint32_t>(pt) >= vocab_full) pt = 0;
    const __nv_bfloat16* w1_row = markov_w1 + static_cast<size_t>(pt) * rank;
    const float ev = (tid < rank) ? __bfloat162float(__ldg(&w1_row[tid])) : 0.0f;
    if (tid < kDsparkMarkovRank) s_emb[tid] = ev;

    float   best_v = -CUDART_INF_F;
    int32_t best_i = 0;
    const uint32_t n4 = vocab_loc >> 2u;
    const float4* row4 = reinterpret_cast<const float4*>(base_logits);
    for (uint32_t i = tid; i < n4; i += 256u) {
        const float4 f = __ldg(row4 + i);
        const int32_t base = static_cast<int32_t>(i << 2u);
        if (f.x > best_v || (f.x == best_v && base + 0 < best_i)) { best_v = f.x; best_i = base + 0; }
        if (f.y > best_v || (f.y == best_v && base + 1 < best_i)) { best_v = f.y; best_i = base + 1; }
        if (f.z > best_v || (f.z == best_v && base + 2 < best_i)) { best_v = f.z; best_i = base + 2; }
        if (f.w > best_v || (f.w == best_v && base + 3 < best_i)) { best_v = f.w; best_i = base + 3; }
    }
    for (uint32_t i = (n4 << 2u) + tid; i < vocab_loc; i += 256u) {
        const float v = __ldg(base_logits + i);
        const int32_t ii = static_cast<int32_t>(i);
        if (v > best_v || (v == best_v && ii < best_i)) { best_v = v; best_i = ii; }
    }

    const float emb_sq = l33_block_sum_256(ev * ev);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0u) { s_v[warp] = best_v; s_i[warp] = best_i; }
    __syncthreads();

    if (warp == 0u) {
        float   bv = (lane < 8u) ? s_v[lane] : -CUDART_INF_F;
        int32_t bi = (lane < 8u) ? s_i[lane] : 0;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        const int32_t v_seed = __shfl_sync(0xFFFFFFFFu, bi, 0);
        const __nv_bfloat16* w2_row = markov_w2 + static_cast<size_t>(v_seed) * rank;
        float acc = 0.0f;
        for (uint32_t k = lane; k < rank; k += 32u) {
            acc = fmaf(__bfloat162float(__ldg(&w2_row[k])), s_emb[k], acc);
        }
        acc = l33_warp_sum(acc);
        if (lane == 0u) {
            part_val[192] = __ldg(&base_logits[v_seed]) + acc - 1e-4f;
            part_val[193] = sqrtf(fmaxf(emb_sq, 0.0f)) * 1.0005f;
        }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4)
void k_l33_dspark_markov_argmax_pruned(
    const float*         __restrict__ base_logits,
    const int32_t*       __restrict__ prev_tok,
    const __nv_bfloat16* __restrict__ markov_w1,
    const __nv_bfloat16* __restrict__ markov_w2,
    const float*         __restrict__ w2_l2,
    float*               __restrict__ part_val,
    int32_t*             __restrict__ part_id,
    uint32_t vocab_loc, uint32_t vocab_full, uint32_t rank)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) float s_emb[kDsparkMarkovRank];
    __shared__ float   s_wv[8];
    __shared__ int32_t s_wi[8];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    int32_t pt = prev_tok[0];
    if (pt < 0 || static_cast<uint32_t>(pt) >= vocab_full) pt = 0;
    const __nv_bfloat16* w1_row = markov_w1 + static_cast<size_t>(pt) * rank;
    if (tid < kDsparkMarkovRank) s_emb[tid] = (tid < rank) ? __bfloat162float(__ldg(&w1_row[tid])) : 0.0f;
    __syncthreads();

    const float lb     = part_val[192];
    const float emb_l2 = part_val[193];
    float   best_v = -CUDART_INF_F;
    int32_t best_i = 0;

    const uint32_t v_stride = gridDim.x * 256u;
    for (uint32_t v_base = blockIdx.x * 256u + warp * 32u; v_base < vocab_loc; v_base += v_stride) {
        const uint32_t v = v_base + lane;
        const bool pass = (v < vocab_loc) &&
                          (__ldg(&base_logits[v]) + emb_l2 * __ldg(&w2_l2[v]) >= lb);
        uint32_t mask = __ballot_sync(0xFFFFFFFFu, pass);
        while (mask != 0u) {
            const uint32_t bit = static_cast<uint32_t>(__ffs(static_cast<int>(mask)) - 1);
            mask &= (mask - 1u);
            const uint32_t vh = v_base + bit;
            float acc = 0.0f;
            if (rank == kDsparkMarkovRank) {
                const uint4* w2_u4 = reinterpret_cast<const uint4*>(markov_w2 + static_cast<size_t>(vh) * kDsparkMarkovRank);
                const uint4 wv = l33_ld_stream_u4(&w2_u4[lane]);
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
                const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
                const float4 e0 = *reinterpret_cast<const float4*>(s_emb + (lane << 3u));
                const float4 e1 = *reinterpret_cast<const float4*>(s_emb + (lane << 3u) + 4u);
                acc = fmaf(f0.x, e0.x, fmaf(f0.y, e0.y, fmaf(f1.x, e0.z, fmaf(f1.y, e0.w, 0.0f))));
                acc = fmaf(f2.x, e1.x, fmaf(f2.y, e1.y, fmaf(f3.x, e1.z, fmaf(f3.y, e1.w, acc))));
            } else {
                const __nv_bfloat16* w2_row = markov_w2 + static_cast<size_t>(vh) * rank;
                for (uint32_t k = lane; k < rank; k += 32u) {
                    acc = fmaf(__bfloat162float(__ldg(&w2_row[k])), s_emb[k], acc);
                }
            }
            acc = l33_warp_sum(acc);
            if (lane == 0u) {
                const float tot = __ldg(&base_logits[vh]) + acc;
                const int32_t vi = static_cast<int32_t>(vh);
                if (tot > best_v || (tot == best_v && vi < best_i)) {
                    best_v = tot;
                    best_i = vi;
                }
            }
        }
    }
    if (lane == 0u) { s_wv[warp] = best_v; s_wi[warp] = best_i; }
    __syncthreads();
    if (warp == 0u) {
        float   bv = (lane < 8u) ? s_wv[lane] : -CUDART_INF_F;
        int32_t bi = (lane < 8u) ? s_wi[lane] : 0;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) {
            part_val[blockIdx.x] = bv;
            part_id [blockIdx.x] = bi;
        }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 2)
void k_l33_dspark_markov_argmax_reduce(
    const float*   __restrict__ part_val,
    const int32_t* __restrict__ part_id,
    int32_t*       __restrict__ out_tok,
    uint64_t*      __restrict__ out_b16_u64,
    uint32_t n_parts, uint32_t tp_rank, uint32_t tp_ws,
    int32_t*       __restrict__ out_slot_dst = nullptr)
{
    BE_PDL_ENTRY();
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    float   bv = (tid < n_parts) ? part_val[tid] : -CUDART_INF_F;
    int32_t bi = (tid < n_parts) ? part_id [tid] : 0;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float   s_v[8];
    __shared__ int32_t s_i[8];
    if (lane == 0u) { s_v[warp] = bv; s_i[warp] = bi; }
    __syncthreads();
    if (warp == 0u) {
        bv = (lane < 8u) ? s_v[lane] : -CUDART_INF_F;
        bi = (lane < 8u) ? s_i[lane] : 0;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) {
            const uint32_t local_id  = static_cast<uint32_t>(bi);
            const uint32_t global_id = (tp_ws > 1u)
                ? ((((local_id >> 4u) * tp_ws + tp_rank) << 4u) | (local_id & 15u))
                : local_id;
            if (out_b16_u64 != nullptr) {
                const uint32_t fb = static_cast<uint32_t>(__float_as_uint(bv));
                out_b16_u64[0] = static_cast<uint64_t>(fb) | (static_cast<uint64_t>(global_id) << 32ULL);
            }
            if (out_tok != nullptr) {
                out_tok[0] = static_cast<int32_t>(global_id);
            }
            if (out_slot_dst != nullptr) {
                out_slot_dst[0] = static_cast<int32_t>(global_id);
            }
        }
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * 8. Fused Multi-Projection 128-bit Streaming FP8_PB_WO (128x128 Block-FP8)
 *    Decode/Verify Kernel + BF16->4-bit g64 MoE Quantizer + w_vc Transpose
 * ============================================================================ */

static __device__ __forceinline__ float4 l33_fp8x4_to_f4(uint32_t word) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h0, h1;
    const uint16_t lo = static_cast<uint16_t>(word & 0xFFFFu);
    const uint16_t hi = static_cast<uint16_t>(word >> 16u);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(lo));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"(hi));
    float f0, f1, f2, f3;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(static_cast<uint16_t>(h0 & 0xFFFFu)));
    asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(static_cast<uint16_t>(h0 >> 16u)));
    asm("cvt.f32.f16 %0, %1;" : "=f"(f2) : "h"(static_cast<uint16_t>(h1 & 0xFFFFu)));
    asm("cvt.f32.f16 %0, %1;" : "=f"(f3) : "h"(static_cast<uint16_t>(h1 >> 16u)));
    return make_float4(f0, f1, f2, f3);
#else
    return make_float4(
        l33_fp8_e4m3_bits_to_f32(static_cast<uint8_t>( word         & 0xFFu)),
        l33_fp8_e4m3_bits_to_f32(static_cast<uint8_t>((word >>  8u) & 0xFFu)),
        l33_fp8_e4m3_bits_to_f32(static_cast<uint8_t>((word >> 16u) & 0xFFu)),
        l33_fp8_e4m3_bits_to_f32(static_cast<uint8_t>((word >> 24u) & 0xFFu)));
#endif
}

struct L33Fp8Pb128ProjDesc {
    const uint8_t* w;
    const float*   s;
    float*         y;
    uint32_t       N;
    uint32_t       row_base;
    uint32_t       blk_n;
    uint32_t       blk_k;
};

struct L33Fp8Pb128MultiParams {
    L33Fp8Pb128ProjDesc p[6];
    L33Bf16ProjDesc     bf[2];
    uint32_t            num_proj;
    uint32_t            num_bf16;
    uint32_t            fp8_total_N;
    uint32_t            total_N;
};

/* 100% Coalesced 1-warp-per-row, ZERO SMEM, ZERO __half2, Strict Single-Exit PDL Block-FP8 + BF16 KDA6!
 *   - Fuses ALL 6 KDA projections (q+k+v+f/f_a+g/g_a+b) in ONE launch!
 *   - Exact identical FMA + warp reduction order across MB in {1, 4, 6, 8} => strict 0-ULP Law-7 M=1 == M=2..16! */
template <int MB>
__global__ __launch_bounds__(256, 2)
void k_l33_kda6_fp8_pb128_pdl(
    L33Fp8Pb128MultiParams mp,
    const float* __restrict__ x_in, /* [M, K] FP32 */
    uint32_t M, uint32_t K)
{
    static_assert(MB == 1 || MB == 4 || MB == 6 || MB == 8, "MB must be 1, 4, 6, or 8");
    BE_PDL_ENTRY();
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;   /* 0..7: 8 rows/CTA */
    const uint32_t lane = tid & 31u;   /* 0..31: 16 weights/lane -> 512 weights/step */
    const uint32_t grow = blockIdx.x * 8u + warp;
    const uint32_t m0   = blockIdx.y * static_cast<uint32_t>(MB);
    const uint32_t fp8_lim = (mp.fp8_total_N > 0u || mp.num_bf16 > 0u) ? mp.fp8_total_N : mp.total_N;

    if (grow < mp.total_N && m0 < M && K > 0u) {
        const uint32_t m_cnt = (M - m0 < static_cast<uint32_t>(MB)) ? (M - m0) : static_cast<uint32_t>(MB);
        if (grow < fp8_lim) {
            uint32_t pid = 0u, lrow = 0u;
#pragma unroll
            for (uint32_t i = 0u; i < 6u; ++i) {
                if (i < mp.num_proj && grow >= mp.p[i].row_base) {
                    pid  = i;
                    lrow = grow - mp.p[i].row_base;
                }
            }
            const L33Fp8Pb128ProjDesc pr = mp.p[pid];
            const uint32_t k_blks = (K + pr.blk_k - 1u) / pr.blk_k;
            const uint8_t* w_row  = pr.w + static_cast<size_t>(lrow) * K;
            const float*   s_row  = pr.s + static_cast<size_t>(lrow / pr.blk_n) * k_blks;
            const uint32_t k16    = K >> 4u;
            const bool aligned16  = ((reinterpret_cast<uintptr_t>(w_row) & 15ULL) == 0ULL);

            float acc[MB];
#pragma unroll
            for (int u = 0; u < MB; ++u) acc[u] = 0.0f;

            if (aligned16 && k16 > 0u) {
                const uint4* w_u4 = reinterpret_cast<const uint4*>(w_row);
                const bool x_vec4 = ((K & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(x_in) & 15ULL) == 0ULL);
#pragma unroll 1
                for (uint32_t c16 = lane; c16 < k16; c16 += 32u) {
                    const uint32_t col0 = c16 << 4u;
                    const uint4  wv = l33_ld_stream_u4(&w_u4[c16]);
                    const float  sc = __ldg(&s_row[col0 / pr.blk_k]);
#pragma unroll 1
                    for (uint32_t wi = 0u; wi < 4u; ++wi) {
                        const uint32_t ww = (wi == 0u) ? wv.x : ((wi == 1u) ? wv.y : ((wi == 2u) ? wv.z : wv.w));
                        const float4 d = l33_fp8x4_to_f4(ww);
                        const uint32_t col = col0 + (wi << 2u);
#pragma unroll
                        for (int u = 0; u < MB; ++u) {
                            const uint32_t mu = (static_cast<uint32_t>(u) < m_cnt) ? (m0 + static_cast<uint32_t>(u)) : m0;
                            const float* xr = x_in + static_cast<size_t>(mu) * K + col;
                            float p = 0.0f;
                            if (x_vec4) {
                                const float4 xv = __ldg(reinterpret_cast<const float4*>(xr));
                                p = fmaf(d.x, xv.x, p);
                                p = fmaf(d.y, xv.y, p);
                                p = fmaf(d.z, xv.z, p);
                                p = fmaf(d.w, xv.w, p);
                            } else {
                                p = fmaf(d.x, __ldg(&xr[0]), p);
                                p = fmaf(d.y, __ldg(&xr[1]), p);
                                p = fmaf(d.z, __ldg(&xr[2]), p);
                                p = fmaf(d.w, __ldg(&xr[3]), p);
                            }
                            acc[u] = fmaf(p, sc, acc[u]);
                        }
                    }
                }
                for (uint32_t col = (k16 << 4u) + lane; col < K; col += 32u) {
                    const float dw = l33_fp8_e4m3_bits_to_f32(__ldg(&w_row[col])) * __ldg(&s_row[col / pr.blk_k]);
#pragma unroll
                    for (int u = 0; u < MB; ++u) {
                        const uint32_t mu = (static_cast<uint32_t>(u) < m_cnt) ? (m0 + static_cast<uint32_t>(u)) : m0;
                        acc[u] = fmaf(dw, __ldg(&x_in[static_cast<size_t>(mu) * K + col]), acc[u]);
                    }
                }
            } else {
                for (uint32_t col = lane; col < K; col += 32u) {
                    const float dw = l33_fp8_e4m3_bits_to_f32(__ldg(&w_row[col])) * __ldg(&s_row[col / pr.blk_k]);
#pragma unroll
                    for (int u = 0; u < MB; ++u) {
                        const uint32_t mu = (static_cast<uint32_t>(u) < m_cnt) ? (m0 + static_cast<uint32_t>(u)) : m0;
                        acc[u] = fmaf(dw, __ldg(&x_in[static_cast<size_t>(mu) * K + col]), acc[u]);
                    }
                }
            }

#pragma unroll
            for (int u = 0; u < MB; ++u) {
                const float sum = l33_warp_sum(acc[u]);
                if (lane == 0u && static_cast<uint32_t>(u) < m_cnt) {
                    pr.y[static_cast<size_t>(m0 + u) * pr.N + lrow] = sum;
                }
            }
        } else if (mp.num_bf16 > 0u) {
            const uint32_t b_grow = grow - fp8_lim;
            uint32_t bid = 0u, brow = 0u;
            if (mp.num_bf16 > 1u && b_grow >= mp.bf[1].row_base) {
                bid  = 1u;
                brow = b_grow - mp.bf[1].row_base;
            } else {
                bid  = 0u;
                brow = b_grow - mp.bf[0].row_base;
            }
            l33_bf16_tail_warp_body<MB>(mp.bf[bid], brow, x_in, m0, m_cnt, K, lane);
        }
    }
    BE_PDL_TAIL();
}

static inline void launch_l33_fp8_pb128_multi(
    const L33Fp8Pb128MultiParams& mp,
    const float* x_in,
    uint32_t M, uint32_t K, cudaStream_t stream, bool enable_pdl = true)
{
    if ((mp.num_proj == 0u && mp.num_bf16 == 0u) || mp.total_N == 0u || M == 0u || K == 0u) return;
    const uint32_t gx = (mp.total_N + 7u) >> 3u;
    if (M == 1u) {
        l33_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl,
                       k_l33_kda6_fp8_pb128_pdl<1>, mp, x_in, M, K);
    } else if (M <= 4u) {
        l33_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl,
                       k_l33_kda6_fp8_pb128_pdl<4>, mp, x_in, M, K);
    } else if (M <= 6u) {
        l33_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl,
                       k_l33_kda6_fp8_pb128_pdl<6>, mp, x_in, M, K);
    } else {
        l33_launch_pdl(stream, dim3(gx, (M + 7u) >> 3u), dim3(256u), 0, enable_pdl,
                       k_l33_kda6_fp8_pb128_pdl<8>, mp, x_in, M, K);
    }
}

static __device__ __forceinline__ float l33_warp_min(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        v = fminf(v, __shfl_xor_sync(0xFFFFFFFFu, v, m));
    }
    return v;
}

/* Fast GPU BF16 -> 4-bit Unsigned Affine g64 Quantizer (for 12.86 GB BF16 DSpark -> 3.2/1.1/0.8 GiB MOE3D_AFFINE!).
 * Each warp quantizes ONE group of 64 elements (2 elements/lane -> 8 u32 words + 1 BF16 scale + 1 BF16 bias).
 * Grid: ((total_rows * (K/64) + 7) / 8), Block: 256 (8 warps/CTA). */
__global__ __launch_bounds__(256, 4)
void k_l33_quant_bf16_to_aff4_g64(
    const __nv_bfloat16* __restrict__ w_bf16, /* [num_rows, K] */
    uint32_t*            __restrict__ w_u32,  /* [num_rows, K/8] */
    __nv_bfloat16*       __restrict__ s_bf16, /* [num_rows, K/64] */
    __nv_bfloat16*       __restrict__ b_bf16, /* [num_rows, K/64] */
    uint32_t num_rows, uint32_t K)
{
    const uint32_t g_idx = blockIdx.x * 8u + (threadIdx.x >> 5u);
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t gpr   = K >> 6u;
    const uint32_t row   = g_idx / gpr;
    const uint32_t g     = g_idx - row * gpr;
    if (row >= num_rows) return;

    const __nv_bfloat16* src = w_bf16 + static_cast<size_t>(row) * K + (static_cast<size_t>(g) << 6u);
    const float v0 = __bfloat162float(__ldg(&src[lane]));
    const float v1 = __bfloat162float(__ldg(&src[lane + 32u]));

    const float vmin = l33_warp_min(fminf(v0, v1));
    const float vmax = l33_warp_max(fmaxf(v0, v1));
    const float raw_s = (vmax > vmin) ? ((vmax - vmin) * (1.0f / 15.0f)) : 0.0f;
    const __nv_bfloat16 bf_s = __float2bfloat16_rn(raw_s);
    const __nv_bfloat16 bf_b = __float2bfloat16_rn(vmin);
    const float eff_s = __bfloat162float(bf_s);
    const float eff_b = __bfloat162float(bf_b);
    const float inv_s = (eff_s > 0.0f) ? (1.0f / eff_s) : 0.0f;

    const uint32_t q0 = (eff_s > 0.0f) ? static_cast<uint32_t>(max(0, min(15, __float2int_rn((v0 - eff_b) * inv_s)))) : 0u;
    const uint32_t q1 = (eff_s > 0.0f) ? static_cast<uint32_t>(max(0, min(15, __float2int_rn((v1 - eff_b) * inv_s)))) : 0u;

    const uint32_t sh = (lane & 7u) * 4u;
    uint32_t p0 = q0 << sh;
    p0 |= __shfl_xor_sync(0xFFFFFFFFu, p0, 1);
    p0 |= __shfl_xor_sync(0xFFFFFFFFu, p0, 2);
    p0 |= __shfl_xor_sync(0xFFFFFFFFu, p0, 4);

    uint32_t p1 = q1 << sh;
    p1 |= __shfl_xor_sync(0xFFFFFFFFu, p1, 1);
    p1 |= __shfl_xor_sync(0xFFFFFFFFu, p1, 2);
    p1 |= __shfl_xor_sync(0xFFFFFFFFu, p1, 4);

    if ((lane & 7u) == 0u) {
        const uint32_t wpr = K >> 3u;
        uint32_t* dst = w_u32 + static_cast<size_t>(row) * wpr + (static_cast<size_t>(g) << 3u);
        dst[lane >> 3u]      = p0;
        dst[4u + (lane >> 3u)] = p1;
    }
    if (lane == 0u) {
        const size_t si = static_cast<size_t>(row) * gpr + g;
        s_bf16[si] = bf_s;
        b_bf16[si] = bf_b;
    }
}

/* Fast GPU BF16 -> 2-bit Unsigned Affine g64 Quantizer (for tight 1x GB10 UMA with 98GB JANGT1.5:
 * 12.86 GB BF16 DSpark -> 1.80 GiB MOE3D_AFFINE!). 16 values/u32 -> 4 u32 words per 64-elem group! */
__global__ __launch_bounds__(256, 4)
void k_l33_quant_bf16_to_aff2_g64(
    const __nv_bfloat16* __restrict__ w_bf16, /* [num_rows, K] */
    uint32_t*            __restrict__ w_u32,  /* [num_rows, K/16] */
    __nv_bfloat16*       __restrict__ s_bf16, /* [num_rows, K/64] */
    __nv_bfloat16*       __restrict__ b_bf16, /* [num_rows, K/64] */
    uint32_t num_rows, uint32_t K)
{
    const uint32_t g_idx = blockIdx.x * 8u + (threadIdx.x >> 5u);
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t gpr   = K >> 6u;
    const uint32_t row   = g_idx / gpr;
    const uint32_t g     = g_idx - row * gpr;
    if (row >= num_rows) return;

    const __nv_bfloat16* src = w_bf16 + static_cast<size_t>(row) * K + (static_cast<size_t>(g) << 6u);
    const float v0 = __bfloat162float(__ldg(&src[lane]));
    const float v1 = __bfloat162float(__ldg(&src[lane + 32u]));

    const float vmin = l33_warp_min(fminf(v0, v1));
    const float vmax = l33_warp_max(fmaxf(v0, v1));
    const float raw_s = (vmax > vmin) ? ((vmax - vmin) * (1.0f / 3.0f)) : 0.0f;
    const __nv_bfloat16 bf_s = __float2bfloat16_rn(raw_s);
    const __nv_bfloat16 bf_b = __float2bfloat16_rn(vmin);
    const float eff_s = __bfloat162float(bf_s);
    const float eff_b = __bfloat162float(bf_b);
    const float inv_s = (eff_s > 0.0f) ? (1.0f / eff_s) : 0.0f;

    const uint32_t q0 = (eff_s > 0.0f) ? static_cast<uint32_t>(max(0, min(3, __float2int_rn((v0 - eff_b) * inv_s)))) : 0u;
    const uint32_t q1 = (eff_s > 0.0f) ? static_cast<uint32_t>(max(0, min(3, __float2int_rn((v1 - eff_b) * inv_s)))) : 0u;

    const uint32_t sh = (lane & 15u) * 2u;
    uint32_t p0 = q0 << sh;
    p0 |= __shfl_xor_sync(0xFFFFFFFFu, p0, 1);
    p0 |= __shfl_xor_sync(0xFFFFFFFFu, p0, 2);
    p0 |= __shfl_xor_sync(0xFFFFFFFFu, p0, 4);
    p0 |= __shfl_xor_sync(0xFFFFFFFFu, p0, 8);

    uint32_t p1 = q1 << sh;
    p1 |= __shfl_xor_sync(0xFFFFFFFFu, p1, 1);
    p1 |= __shfl_xor_sync(0xFFFFFFFFu, p1, 2);
    p1 |= __shfl_xor_sync(0xFFFFFFFFu, p1, 4);
    p1 |= __shfl_xor_sync(0xFFFFFFFFu, p1, 8);

    if ((lane & 15u) == 0u) {
        const uint32_t wpr = K >> 4u;
        uint32_t* dst = w_u32 + static_cast<size_t>(row) * wpr + (static_cast<size_t>(g) << 2u);
        dst[lane >> 4u]        = p0;
        dst[2u + (lane >> 4u)] = p1;
    }
    if (lane == 0u) {
        const size_t si = static_cast<size_t>(row) * gpr + g;
        s_bf16[si] = bf_s;
        b_bf16[si] = bf_b;
    }
}

/* Transpose Cyber NVFP4 pre-split w_vc [H_loc, 512, 128] -> [H_loc, 128, 512] BF16 on GPU.
 * Grid: dim3(H_loc, 128), Block: 256. */
__global__ __launch_bounds__(256, 4)
void k_l33_transpose_w_vc_bf16(
    const __nv_bfloat16* __restrict__ src_h_512_128, /* [H_loc, 512, 128] */
    __nv_bfloat16*       __restrict__ dst_h_128_512, /* [H_loc, 128, 512] */
    uint32_t H_loc)
{
    const uint32_t h = blockIdx.x;
    const uint32_t d = blockIdx.y; /* 0..127 */
    if (h >= H_loc || d >= kMlaVDim) return;
    const __nv_bfloat16* sh = src_h_512_128 + static_cast<size_t>(h) * (kMlaKvLora * kMlaVDim);
    __nv_bfloat16*       dh = dst_h_128_512 + (static_cast<size_t>(h) * kMlaVDim + d) * kMlaKvLora;
    for (uint32_t r = threadIdx.x; r < kMlaKvLora; r += 256u) {
        dh[r] = __ldg(&sh[static_cast<size_t>(r) * kMlaVDim + d]);
    }
}

/* ============================================================================
 * 9. Complete Multi-Codec Fused 6-Projection KDA Megakernel Suite
 *    (BF16, NVFP4/MXFP4, MXFP8, JANGH2, JANGT, Arbitrary/Mixed-Bit Affine)
 *    - ZERO SMEM, ZERO __half2, LDG.128.NA streaming, strict single-exit PDL
 *    - Strict Law-7 0-ULP M=1 == M=2..16 parity, handles odd/unaligned N & K!
 * ============================================================================ */

/* 9A. Fused 1..6 BF16 Projections */
struct L33Kda6Bf16Params {
    L33Bf16ProjDesc p[6];
    uint32_t        num_proj;
    uint32_t        total_N;
};

template <int MB>
__global__ __launch_bounds__(256, (MB <= 4) ? 4 : 2)
void k_l33_kda6_bf16_pdl(
    L33Kda6Bf16Params mp,
    const float* __restrict__ x_in,
    uint32_t M, uint32_t K)
{
    static_assert(MB == 1 || MB == 4 || MB == 6 || MB == 8, "MB must be 1, 4, 6, or 8");
    BE_PDL_ENTRY();
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t grow = blockIdx.x * 8u + warp;
    const uint32_t m0   = blockIdx.y * static_cast<uint32_t>(MB);
    if (grow < mp.total_N && m0 < M && K > 0u) {
        const uint32_t m_cnt = (M - m0 < static_cast<uint32_t>(MB)) ? (M - m0) : static_cast<uint32_t>(MB);
        uint32_t pid = 0u, lrow = 0u;
#pragma unroll
        for (uint32_t i = 0u; i < 6u; ++i) {
            if (i < mp.num_proj && grow >= mp.p[i].row_base) {
                pid  = i;
                lrow = grow - mp.p[i].row_base;
            }
        }
        l33_bf16_tail_warp_body<MB>(mp.p[pid], lrow, x_in, m0, m_cnt, K, lane);
    }
    BE_PDL_TAIL();
}

static inline void launch_l33_kda6_bf16_pdl(
    const L33Kda6Bf16Params& mp, const float* x_in,
    uint32_t M, uint32_t K, cudaStream_t stream, bool enable_pdl = true)
{
    if (mp.num_proj == 0u || mp.total_N == 0u || M == 0u || K == 0u) return;
    const uint32_t gx = (mp.total_N + 7u) >> 3u;
    if (M == 1u) {
        l33_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl, k_l33_kda6_bf16_pdl<1>, mp, x_in, M, K);
    } else if (M <= 4u) {
        l33_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl, k_l33_kda6_bf16_pdl<4>, mp, x_in, M, K);
    } else if (M <= 6u) {
        l33_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl, k_l33_kda6_bf16_pdl<6>, mp, x_in, M, K);
    } else {
        l33_launch_pdl(stream, dim3(gx, (M + 7u) >> 3u), dim3(256u), 0, enable_pdl, k_l33_kda6_bf16_pdl<8>, mp, x_in, M, K);
    }
}

/* 9B. Fused 1..6 NVFP4 / MXFP4 Micro-Scaled Projections + Optional BF16 Tail */
struct L33Nvfp4ProjDesc {
    const uint8_t* w;           /* [N, (K+1)/2] packed 2xE2M1 */
    const uint8_t* s;           /* [N, K/16] UE4M3 (is_nvfp4=1) or [N, K/32] UE8M0 (is_nvfp4=0) */
    float*         y;
    uint32_t       N;
    uint32_t       row_base;
    uint32_t       is_nvfp4;    /* 1=NVFP4 g16 UE4M3, 0=MXFP4 g32 UE8M0 */
    float          global_mult;
};

struct L33Kda6Nvfp4Params {
    L33Nvfp4ProjDesc p[6];
    L33Bf16ProjDesc  bf[2];
    uint32_t         num_proj;
    uint32_t         num_bf16;
    uint32_t         primary_total_N;
    uint32_t         total_N;
};

template <int MB>
__global__ __launch_bounds__(256, 2)
void k_l33_kda6_nvfp4_pdl(
    L33Kda6Nvfp4Params mp,
    const float* __restrict__ x_in,
    uint32_t M, uint32_t K)
{
    static_assert(MB == 1 || MB == 4 || MB == 6 || MB == 8, "MB must be 1, 4, 6, or 8");
    BE_PDL_ENTRY();
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t grow = blockIdx.x * 8u + warp;
    const uint32_t m0   = blockIdx.y * static_cast<uint32_t>(MB);

    if (grow < mp.total_N && m0 < M && K > 0u) {
        const uint32_t m_cnt = (M - m0 < static_cast<uint32_t>(MB)) ? (M - m0) : static_cast<uint32_t>(MB);
        if (grow < mp.primary_total_N) {
            uint32_t pid = 0u, lrow = 0u;
#pragma unroll
            for (uint32_t i = 0u; i < 6u; ++i) {
                if (i < mp.num_proj && grow >= mp.p[i].row_base) {
                    pid  = i;
                    lrow = grow - mp.p[i].row_base;
                }
            }
            const L33Nvfp4ProjDesc pr = mp.p[pid];
            const uint32_t bpr = (K + 1u) >> 1u;
            const uint32_t gpr = pr.is_nvfp4 ? ((K + 15u) >> 4u) : ((K + 31u) >> 5u);
            const uint8_t* wr  = pr.w + static_cast<size_t>(lrow) * bpr;
            const uint8_t* sr  = pr.s + static_cast<size_t>(lrow) * gpr;
            const bool vec32   = ((K & 31u) == 0u) && ((reinterpret_cast<uintptr_t>(wr) & 15ULL) == 0ULL);

            float acc[MB];
#pragma unroll
            for (int u = 0; u < MB; ++u) acc[u] = 0.0f;

            if (vec32) {
                const uint4* w4 = reinterpret_cast<const uint4*>(wr);
                const uint32_t n32 = K >> 5u;
                const bool x_vec4 = ((reinterpret_cast<uintptr_t>(x_in) & 15ULL) == 0ULL);
#pragma unroll 1
                for (uint32_t i32 = lane; i32 < n32; i32 += 32u) {
                    const uint4 v = l33_ld_stream_u4(&w4[i32]);
                    float s0, s1;
                    if (pr.is_nvfp4) {
                        s0 = l33_ue4m3_bits_to_f32(__ldg(&sr[i32 * 2u + 0u]));
                        s1 = l33_ue4m3_bits_to_f32(__ldg(&sr[i32 * 2u + 1u]));
                    } else {
                        s0 = l33_ue8m0_bits_to_f32(__ldg(&sr[i32]));
                        s1 = s0;
                    }
                    const uint32_t base = i32 << 5u;
#pragma unroll 1
                    for (uint32_t wi = 0u; wi < 4u; ++wi) {
                        const uint32_t ww = (wi == 0u) ? v.x : ((wi == 1u) ? v.y : ((wi == 2u) ? v.z : v.w));
                        const float sc = (wi < 2u) ? s0 : s1;
                        float wf[8];
                        l33_e2m1x8_to_f32x8(ww, wf);
                        const uint32_t col = base + (wi << 3u);
#pragma unroll
                        for (int u = 0; u < MB; ++u) {
                            const uint32_t mu = (static_cast<uint32_t>(u) < m_cnt) ? (m0 + static_cast<uint32_t>(u)) : m0;
                            const float* xr = x_in + static_cast<size_t>(mu) * K + col;
                            float p = 0.0f;
                            if (x_vec4) {
                                const float4 x0 = __ldg(reinterpret_cast<const float4*>(xr));
                                const float4 x1 = __ldg(reinterpret_cast<const float4*>(xr + 4u));
                                p = fmaf(wf[0], x0.x, p); p = fmaf(wf[1], x0.y, p);
                                p = fmaf(wf[2], x0.z, p); p = fmaf(wf[3], x0.w, p);
                                p = fmaf(wf[4], x1.x, p); p = fmaf(wf[5], x1.y, p);
                                p = fmaf(wf[6], x1.z, p); p = fmaf(wf[7], x1.w, p);
                            } else {
                                p = fmaf(wf[0], __ldg(&xr[0]), p); p = fmaf(wf[1], __ldg(&xr[1]), p);
                                p = fmaf(wf[2], __ldg(&xr[2]), p); p = fmaf(wf[3], __ldg(&xr[3]), p);
                                p = fmaf(wf[4], __ldg(&xr[4]), p); p = fmaf(wf[5], __ldg(&xr[5]), p);
                                p = fmaf(wf[6], __ldg(&xr[6]), p); p = fmaf(wf[7], __ldg(&xr[7]), p);
                            }
                            acc[u] = fmaf(p, sc, acc[u]);
                        }
                    }
                }
            } else {
                for (uint32_t c = lane; c < K; c += 32u) {
                    const uint8_t by = __ldg(&wr[c >> 1u]);
                    const uint32_t nib = (c & 1u) ? (by >> 4u) : (by & 0x0Fu);
                    const float sc = pr.is_nvfp4 ? l33_ue4m3_bits_to_f32(__ldg(&sr[c >> 4u]))
                                                 : l33_ue8m0_bits_to_f32(__ldg(&sr[c >> 5u]));
                    const float wv = l33_e2m1_nib_to_f32(nib) * sc;
#pragma unroll
                    for (int u = 0; u < MB; ++u) {
                        const uint32_t mu = (static_cast<uint32_t>(u) < m_cnt) ? (m0 + static_cast<uint32_t>(u)) : m0;
                        acc[u] = fmaf(wv, __ldg(&x_in[static_cast<size_t>(mu) * K + c]), acc[u]);
                    }
                }
            }

#pragma unroll
            for (int u = 0; u < MB; ++u) {
                const float sum = l33_warp_sum(acc[u]) * pr.global_mult;
                if (lane == 0u && static_cast<uint32_t>(u) < m_cnt) {
                    pr.y[static_cast<size_t>(m0 + u) * pr.N + lrow] = sum;
                }
            }
        } else if (mp.num_bf16 > 0u) {
            const uint32_t b_grow = grow - mp.primary_total_N;
            const uint32_t bid = (mp.num_bf16 > 1u && b_grow >= mp.bf[1].row_base) ? 1u : 0u;
            l33_bf16_tail_warp_body<MB>(mp.bf[bid], b_grow - mp.bf[bid].row_base, x_in, m0, m_cnt, K, lane);
        }
    }
    BE_PDL_TAIL();
}

static inline void launch_l33_kda6_nvfp4_pdl(
    const L33Kda6Nvfp4Params& mp, const float* x_in,
    uint32_t M, uint32_t K, cudaStream_t stream, bool enable_pdl = true)
{
    if (mp.total_N == 0u || M == 0u || K == 0u) return;
    const uint32_t gx = (mp.total_N + 7u) >> 3u;
    if (M == 1u) {
        l33_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl, k_l33_kda6_nvfp4_pdl<1>, mp, x_in, M, K);
    } else if (M <= 4u) {
        l33_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl, k_l33_kda6_nvfp4_pdl<4>, mp, x_in, M, K);
    } else if (M <= 6u) {
        l33_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl, k_l33_kda6_nvfp4_pdl<6>, mp, x_in, M, K);
    } else {
        l33_launch_pdl(stream, dim3(gx, (M + 7u) >> 3u), dim3(256u), 0, enable_pdl, k_l33_kda6_nvfp4_pdl<8>, mp, x_in, M, K);
    }
}

/* 9C. Fused 1..6 OCP MXFP8 Projections + Optional BF16 Tail */
struct L33Mxfp8ProjDesc {
    const uint8_t* w; /* [N, K] F8_E4M3 */
    const uint8_t* s; /* [N, (K+31)/32] UE8M0 */
    float*         y;
    uint32_t       N;
    uint32_t       row_base;
};

struct L33Kda6Mxfp8Params {
    L33Mxfp8ProjDesc p[6];
    L33Bf16ProjDesc  bf[2];
    uint32_t         num_proj;
    uint32_t         num_bf16;
    uint32_t         primary_total_N;
    uint32_t         total_N;
};

template <int MB>
__global__ __launch_bounds__(256, 2)
void k_l33_kda6_mxfp8_pdl(
    L33Kda6Mxfp8Params mp,
    const float* __restrict__ x_in,
    uint32_t M, uint32_t K)
{
    static_assert(MB == 1 || MB == 4 || MB == 6 || MB == 8, "MB must be 1, 4, 6, or 8");
    BE_PDL_ENTRY();
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t grow = blockIdx.x * 8u + warp;
    const uint32_t m0   = blockIdx.y * static_cast<uint32_t>(MB);

    if (grow < mp.total_N && m0 < M && K > 0u) {
        const uint32_t m_cnt = (M - m0 < static_cast<uint32_t>(MB)) ? (M - m0) : static_cast<uint32_t>(MB);
        if (grow < mp.primary_total_N) {
            uint32_t pid = 0u, lrow = 0u;
#pragma unroll
            for (uint32_t i = 0u; i < 6u; ++i) {
                if (i < mp.num_proj && grow >= mp.p[i].row_base) {
                    pid  = i;
                    lrow = grow - mp.p[i].row_base;
                }
            }
            const L33Mxfp8ProjDesc pr = mp.p[pid];
            const uint32_t gpr = (K + 31u) >> 5u;
            const uint8_t* wr  = pr.w + static_cast<size_t>(lrow) * K;
            const uint8_t* sr  = pr.s + static_cast<size_t>(lrow) * gpr;
            const uint32_t k16 = K >> 4u;
            const bool aligned16 = ((reinterpret_cast<uintptr_t>(wr) & 15ULL) == 0ULL);

            float acc[MB];
#pragma unroll
            for (int u = 0; u < MB; ++u) acc[u] = 0.0f;

            if (aligned16 && k16 > 0u) {
                const uint4* w_u4 = reinterpret_cast<const uint4*>(wr);
                const bool x_vec4 = ((K & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(x_in) & 15ULL) == 0ULL);
#pragma unroll 1
                for (uint32_t c16 = lane; c16 < k16; c16 += 32u) {
                    const uint32_t col0 = c16 << 4u;
                    const uint4  wv = l33_ld_stream_u4(&w_u4[c16]);
                    const float  sc = l33_ue8m0_bits_to_f32(__ldg(&sr[c16 >> 1u]));
#pragma unroll 1
                    for (uint32_t wi = 0u; wi < 4u; ++wi) {
                        const uint32_t ww = (wi == 0u) ? wv.x : ((wi == 1u) ? wv.y : ((wi == 2u) ? wv.z : wv.w));
                        const float4 d = l33_fp8x4_to_f4(ww);
                        const uint32_t col = col0 + (wi << 2u);
#pragma unroll
                        for (int u = 0; u < MB; ++u) {
                            const uint32_t mu = (static_cast<uint32_t>(u) < m_cnt) ? (m0 + static_cast<uint32_t>(u)) : m0;
                            const float* xr = x_in + static_cast<size_t>(mu) * K + col;
                            float p = 0.0f;
                            if (x_vec4) {
                                const float4 xv = __ldg(reinterpret_cast<const float4*>(xr));
                                p = fmaf(d.x, xv.x, p); p = fmaf(d.y, xv.y, p);
                                p = fmaf(d.z, xv.z, p); p = fmaf(d.w, xv.w, p);
                            } else {
                                p = fmaf(d.x, __ldg(&xr[0]), p); p = fmaf(d.y, __ldg(&xr[1]), p);
                                p = fmaf(d.z, __ldg(&xr[2]), p); p = fmaf(d.w, __ldg(&xr[3]), p);
                            }
                            acc[u] = fmaf(p, sc, acc[u]);
                        }
                    }
                }
                for (uint32_t col = (k16 << 4u) + lane; col < K; col += 32u) {
                    const float wv = l33_fp8_e4m3_bits_to_f32(__ldg(&wr[col])) * l33_ue8m0_bits_to_f32(__ldg(&sr[col >> 5u]));
#pragma unroll
                    for (int u = 0; u < MB; ++u) {
                        const uint32_t mu = (static_cast<uint32_t>(u) < m_cnt) ? (m0 + static_cast<uint32_t>(u)) : m0;
                        acc[u] = fmaf(wv, __ldg(&x_in[static_cast<size_t>(mu) * K + col]), acc[u]);
                    }
                }
            } else {
                for (uint32_t col = lane; col < K; col += 32u) {
                    const float wv = l33_fp8_e4m3_bits_to_f32(__ldg(&wr[col])) * l33_ue8m0_bits_to_f32(__ldg(&sr[col >> 5u]));
#pragma unroll
                    for (int u = 0; u < MB; ++u) {
                        const uint32_t mu = (static_cast<uint32_t>(u) < m_cnt) ? (m0 + static_cast<uint32_t>(u)) : m0;
                        acc[u] = fmaf(wv, __ldg(&x_in[static_cast<size_t>(mu) * K + col]), acc[u]);
                    }
                }
            }

#pragma unroll
            for (int u = 0; u < MB; ++u) {
                const float sum = l33_warp_sum(acc[u]);
                if (lane == 0u && static_cast<uint32_t>(u) < m_cnt) {
                    pr.y[static_cast<size_t>(m0 + u) * pr.N + lrow] = sum;
                }
            }
        } else if (mp.num_bf16 > 0u) {
            const uint32_t b_grow = grow - mp.primary_total_N;
            const uint32_t bid = (mp.num_bf16 > 1u && b_grow >= mp.bf[1].row_base) ? 1u : 0u;
            l33_bf16_tail_warp_body<MB>(mp.bf[bid], b_grow - mp.bf[bid].row_base, x_in, m0, m_cnt, K, lane);
        }
    }
    BE_PDL_TAIL();
}

static inline void launch_l33_kda6_mxfp8_pdl(
    const L33Kda6Mxfp8Params& mp, const float* x_in,
    uint32_t M, uint32_t K, cudaStream_t stream, bool enable_pdl = true)
{
    if (mp.total_N == 0u || M == 0u || K == 0u) return;
    const uint32_t gx = (mp.total_N + 7u) >> 3u;
    if (M == 1u) {
        l33_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl, k_l33_kda6_mxfp8_pdl<1>, mp, x_in, M, K);
    } else if (M <= 4u) {
        l33_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl, k_l33_kda6_mxfp8_pdl<4>, mp, x_in, M, K);
    } else if (M <= 6u) {
        l33_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl, k_l33_kda6_mxfp8_pdl<6>, mp, x_in, M, K);
    } else {
        l33_launch_pdl(stream, dim3(gx, (M + 7u) >> 3u), dim3(256u), 0, enable_pdl, k_l33_kda6_mxfp8_pdl<8>, mp, x_in, M, K);
    }
}

/* 9D. Fused 1..6 JANGH2 (2-bit H32 on shared x_had) + Optional BF16 Tail (on x_f32) */
struct L33Jangh2ProjDesc {
    const uint32_t* w;        /* [N, wpr] 2-bit packed (16 weights/u32) */
    const uint16_t* s_f16;    /* [N] raw IEEE-754 F16 per-row scale (pure bitwise decode!) */
    float*          y;
    uint32_t        N;
    uint32_t        row_base;
    uint32_t        wpr;
};

struct L33Kda6Jangh2Params {
    L33Jangh2ProjDesc p[6];
    L33Bf16ProjDesc   bf[2];
    uint32_t          num_proj;
    uint32_t          num_bf16;
    uint32_t          primary_total_N;
    uint32_t          total_N;
};

template <int MB>
__global__ __launch_bounds__(256, (MB <= 4) ? 4 : 2)
void k_l33_kda6_jangh2_pdl(
    L33Kda6Jangh2Params mp,
    const float* __restrict__ x_had, /* [M, K] FWHT-32 transformed input */
    const float* __restrict__ x_f32, /* nullable [M, K] FP32 normalized input (for BF16 tail) */
    uint32_t M, uint32_t K)
{
    static_assert(MB == 1 || MB == 4 || MB == 6 || MB == 8, "MB must be 1, 4, 6, or 8");
    BE_PDL_ENTRY();
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t grow = blockIdx.x * 8u + warp;
    const uint32_t m0   = blockIdx.y * static_cast<uint32_t>(MB);

    if (grow < mp.total_N && m0 < M && K > 0u) {
        const uint32_t m_cnt = (M - m0 < static_cast<uint32_t>(MB)) ? (M - m0) : static_cast<uint32_t>(MB);
        if (grow < mp.primary_total_N) {
            uint32_t pid = 0u, lrow = 0u;
#pragma unroll
            for (uint32_t i = 0u; i < 6u; ++i) {
                if (i < mp.num_proj && grow >= mp.p[i].row_base) {
                    pid  = i;
                    lrow = grow - mp.p[i].row_base;
                }
            }
            const L33Jangh2ProjDesc pr = mp.p[pid];
            const uint32_t* wr = pr.w + static_cast<size_t>(lrow) * pr.wpr;
            const float row_sc = l33_f16_bits_to_f32(__ldg(&pr.s_f16[lrow]));
            const uint32_t nw  = K >> 4u;

            float acc[MB];
#pragma unroll
            for (int u = 0; u < MB; ++u) acc[u] = 0.0f;

#pragma unroll 1
            for (uint32_t wi = lane; wi < nw; wi += 32u) {
                const uint32_t pk   = l33_ld_stream_u32(&wr[wi]);
                const uint32_t base = wi << 4u;
#pragma unroll
                for (int u = 0; u < MB; ++u) {
                    const uint32_t mu = (static_cast<uint32_t>(u) < m_cnt) ? (m0 + static_cast<uint32_t>(u)) : m0;
                    const float* xr = x_had + static_cast<size_t>(mu) * K + base;
                    float a = acc[u];
#pragma unroll
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        a = fmaf(l33_jangh2_2b_f32((pk >> (k * 2u)) & 3u), __ldg(&xr[k]), a);
                    }
                    acc[u] = a;
                }
            }
            for (uint32_t c = (nw << 4u) + lane; c < K; c += 32u) {
                const uint32_t pk = l33_ld_stream_u32(&wr[c >> 4u]);
                const float wv = l33_jangh2_2b_f32((pk >> ((c & 15u) * 2u)) & 3u);
#pragma unroll
                for (int u = 0; u < MB; ++u) {
                    const uint32_t mu = (static_cast<uint32_t>(u) < m_cnt) ? (m0 + static_cast<uint32_t>(u)) : m0;
                    acc[u] = fmaf(wv, __ldg(&x_had[static_cast<size_t>(mu) * K + c]), acc[u]);
                }
            }

#pragma unroll
            for (int u = 0; u < MB; ++u) {
                const float sum = l33_warp_sum(acc[u]) * row_sc;
                if (lane == 0u && static_cast<uint32_t>(u) < m_cnt) {
                    pr.y[static_cast<size_t>(m0 + u) * pr.N + lrow] = sum;
                }
            }
        } else if (x_f32 != nullptr && mp.num_bf16 > 0u) {
            const uint32_t b_grow = grow - mp.primary_total_N;
            const uint32_t bid = (mp.num_bf16 > 1u && b_grow >= mp.bf[1].row_base) ? 1u : 0u;
            l33_bf16_tail_warp_body<MB>(mp.bf[bid], b_grow - mp.bf[bid].row_base, x_f32, m0, m_cnt, K, lane);
        }
    }
    BE_PDL_TAIL();
}

static inline void launch_l33_kda6_jangh2_pdl(
    const L33Kda6Jangh2Params& mp, const float* x_had, const float* x_f32,
    uint32_t M, uint32_t K, cudaStream_t stream, bool enable_pdl = true)
{
    if (mp.total_N == 0u || M == 0u || K == 0u) return;
    const uint32_t gx = (mp.total_N + 7u) >> 3u;
    if (M == 1u) {
        l33_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl, k_l33_kda6_jangh2_pdl<1>, mp, x_had, x_f32, M, K);
    } else if (M <= 4u) {
        l33_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl, k_l33_kda6_jangh2_pdl<4>, mp, x_had, x_f32, M, K);
    } else if (M <= 6u) {
        l33_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl, k_l33_kda6_jangh2_pdl<6>, mp, x_had, x_f32, M, K);
    } else {
        l33_launch_pdl(stream, dim3(gx, (M + 7u) >> 3u), dim3(256u), 0, enable_pdl, k_l33_kda6_jangh2_pdl<8>, mp, x_had, x_f32, M, K);
    }
}

/* 9E. Fused 1..6 JANGT (H128 Trellis + optional outlier cols) + Optional BF16 Tail */
struct L33JangtParams {
    uint32_t mul;
    uint32_t b2;
    float    mu0;
    float    inv_sd0;
    float    mu1;
    float    inv_sd1;
};

struct L33JangtProjDesc {
    const uint32_t* jt_packed;
    const float*    jt_scale;
    const int32_t*  jt_ocol;     /* nullable [O] */
    const uint16_t* jt_wout_f16; /* nullable [N, O] raw IEEE-754 F16 */
    const float*    x_rot;       /* [M, K] (may point to shared or per-proj rotated x) */
    float*          y;
    uint32_t        N;
    uint32_t        row_base;
    uint32_t        W;
    uint32_t        O;
    L33JangtParams  jp;
};

struct L33Kda6JangtParams {
    L33JangtProjDesc p[6];
    L33Bf16ProjDesc  bf[2];
    uint32_t         num_proj;
    uint32_t         num_bf16;
    uint32_t         primary_total_N;
    uint32_t         total_N;
};

template <int MB>
__global__ __launch_bounds__(256, (MB <= 4) ? 4 : 2)
void k_l33_kda6_jangt_pdl(
    L33Kda6JangtParams mp,
    const float* __restrict__ x_orig, /* [M, K] FP32 normalized input */
    uint32_t M, uint32_t K)
{
    static_assert(MB == 1 || MB == 4 || MB == 6 || MB == 8, "MB must be 1, 4, 6, or 8");
    BE_PDL_ENTRY();
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t grow = blockIdx.x * 8u + warp;
    const uint32_t m0   = blockIdx.y * static_cast<uint32_t>(MB);

    if (grow < mp.total_N && m0 < M && K > 0u) {
        const uint32_t m_cnt = (M - m0 < static_cast<uint32_t>(MB)) ? (M - m0) : static_cast<uint32_t>(MB);
        if (grow < mp.primary_total_N) {
            uint32_t pid = 0u, lrow = 0u;
#pragma unroll
            for (uint32_t i = 0u; i < 6u; ++i) {
                if (i < mp.num_proj && grow >= mp.p[i].row_base) {
                    pid  = i;
                    lrow = grow - mp.p[i].row_base;
                }
            }
            const L33JangtProjDesc pr = mp.p[pid];
            const uint32_t* wr = pr.jt_packed + static_cast<size_t>(lrow) * pr.W;
            const float row_sc = __ldg(&pr.jt_scale[lrow]);
            const uint32_t half_k = K >> 1u;

            float acc[MB];
            float out_s[MB];
#pragma unroll
            for (int u = 0; u < MB; ++u) { acc[u] = 0.0f; out_s[u] = 0.0f; }

#pragma unroll 1
            for (uint32_t t = lane; t < half_k; t += 32u) {
                const uint32_t off = t * pr.jp.b2 - ((pr.jp.b2 & 1u) * (t & 1u));
                const uint32_t wi  = off >> 5u;
                const uint32_t sh  = off & 31u;
                uint32_t st = l33_ld_stream_u32(&wr[wi]) >> sh;
                if (sh > 20u && (wi + 1u) < pr.W) st |= l33_ld_stream_u32(&wr[wi + 1u]) << (32u - sh);
                st &= 0xFFFu;
                const uint32_t p = ((st * pr.jp.mul) & 0x8FFF8FFFu) | 0x30003000u;
                const float a0 = (l33_f16_bits_to_f32(static_cast<uint16_t>(p & 0xFFFFu)) - pr.jp.mu0) * pr.jp.inv_sd0;
                const float a1 = (l33_f16_bits_to_f32(static_cast<uint16_t>(p >> 16u))    - pr.jp.mu1) * pr.jp.inv_sd1;
#pragma unroll
                for (int u = 0; u < MB; ++u) {
                    const uint32_t mu = (static_cast<uint32_t>(u) < m_cnt) ? (m0 + static_cast<uint32_t>(u)) : m0;
                    const float* xr = pr.x_rot + static_cast<size_t>(mu) * K;
                    acc[u] = fmaf(a0, __ldg(&xr[2u * t]), fmaf(a1, __ldg(&xr[2u * t + 1u]), acc[u]));
                }
            }
            if (pr.jt_ocol != nullptr && pr.jt_wout_f16 != nullptr && pr.O > 0u) {
                const uint16_t* wor = pr.jt_wout_f16 + static_cast<size_t>(lrow) * pr.O;
                for (uint32_t o = lane; o < pr.O; o += 32u) {
                    const int32_t col = __ldg(&pr.jt_ocol[o]);
                    if (col >= 0 && static_cast<uint32_t>(col) < K) {
                        const float wo = l33_f16_bits_to_f32(__ldg(&wor[o]));
#pragma unroll
                        for (int u = 0; u < MB; ++u) {
                            const uint32_t mu = (static_cast<uint32_t>(u) < m_cnt) ? (m0 + static_cast<uint32_t>(u)) : m0;
                            out_s[u] = fmaf(__ldg(&x_orig[static_cast<size_t>(mu) * K + static_cast<uint32_t>(col)]), wo, out_s[u]);
                        }
                    }
                }
            }

#pragma unroll
            for (int u = 0; u < MB; ++u) {
                const float tot = l33_warp_sum(acc[u]) * row_sc + l33_warp_sum(out_s[u]);
                if (lane == 0u && static_cast<uint32_t>(u) < m_cnt) {
                    pr.y[static_cast<size_t>(m0 + u) * pr.N + lrow] = tot;
                }
            }
        } else if (mp.num_bf16 > 0u) {
            const uint32_t b_grow = grow - mp.primary_total_N;
            const uint32_t bid = (mp.num_bf16 > 1u && b_grow >= mp.bf[1].row_base) ? 1u : 0u;
            l33_bf16_tail_warp_body<MB>(mp.bf[bid], b_grow - mp.bf[bid].row_base, x_orig, m0, m_cnt, K, lane);
        }
    }
    BE_PDL_TAIL();
}

static inline void launch_l33_kda6_jangt_pdl(
    const L33Kda6JangtParams& mp, const float* x_orig,
    uint32_t M, uint32_t K, cudaStream_t stream, bool enable_pdl = true)
{
    if (mp.total_N == 0u || M == 0u || K == 0u) return;
    const uint32_t gx = (mp.total_N + 7u) >> 3u;
    if (M == 1u) {
        l33_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl, k_l33_kda6_jangt_pdl<1>, mp, x_orig, M, K);
    } else if (M <= 4u) {
        l33_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl, k_l33_kda6_jangt_pdl<4>, mp, x_orig, M, K);
    } else if (M <= 6u) {
        l33_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl, k_l33_kda6_jangt_pdl<6>, mp, x_orig, M, K);
    } else {
        l33_launch_pdl(stream, dim3(gx, (M + 7u) >> 3u), dim3(256u), 0, enable_pdl, k_l33_kda6_jangt_pdl<8>, mp, x_orig, M, K);
    }
}

/* 9F. Fused 1..6 Arbitrary/Mixed-Bit Unsigned Affine (2/4/6/8-bit, g32/g64/g128) + Optional BF16 Tail */
struct L33AffineAnyProjDesc {
    const uint32_t*      w;
    const __nv_bfloat16* s;
    const __nv_bfloat16* b;
    float*               y;
    uint32_t             N;
    uint32_t             row_base;
    uint32_t             bits;
    uint32_t             gs;
    uint32_t             wpr;
};

struct L33Kda6AffineAnyParams {
    L33AffineAnyProjDesc p[6];
    L33Bf16ProjDesc      bf[2];
    uint32_t             num_proj;
    uint32_t             num_bf16;
    uint32_t             primary_total_N;
    uint32_t             total_N;
};

template <int MB>
__global__ __launch_bounds__(256, (MB <= 4) ? 4 : 2)
void k_l33_kda6_affine_any_pdl(
    L33Kda6AffineAnyParams mp,
    const float* __restrict__ x_in,
    uint32_t M, uint32_t K)
{
    static_assert(MB == 1 || MB == 4 || MB == 6 || MB == 8, "MB must be 1, 4, 6, or 8");
    BE_PDL_ENTRY();
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t grow = blockIdx.x * 8u + warp;
    const uint32_t m0   = blockIdx.y * static_cast<uint32_t>(MB);

    if (grow < mp.total_N && m0 < M && K > 0u) {
        const uint32_t m_cnt = (M - m0 < static_cast<uint32_t>(MB)) ? (M - m0) : static_cast<uint32_t>(MB);
        if (grow < mp.primary_total_N) {
            uint32_t pid = 0u, lrow = 0u;
#pragma unroll
            for (uint32_t i = 0u; i < 6u; ++i) {
                if (i < mp.num_proj && grow >= mp.p[i].row_base) {
                    pid  = i;
                    lrow = grow - mp.p[i].row_base;
                }
            }
            const L33AffineAnyProjDesc pr = mp.p[pid];
            const uint32_t gpr  = (K + pr.gs - 1u) / pr.gs;
            const uint32_t mask = (1u << pr.bits) - 1u;
            const uint32_t* wr  = pr.w + static_cast<size_t>(lrow) * pr.wpr;
            const __nv_bfloat16* sr = pr.s + static_cast<size_t>(lrow) * gpr;
            const __nv_bfloat16* br = pr.b + static_cast<size_t>(lrow) * gpr;

            float acc[MB];
#pragma unroll
            for (int u = 0; u < MB; ++u) acc[u] = 0.0f;

#pragma unroll 1
            for (uint32_t c = lane; c < K; c += 32u) {
                const uint32_t bit_off = c * pr.bits;
                const uint32_t wi = bit_off >> 5u;
                const uint32_t sh = bit_off & 31u;
                uint32_t q = l33_ld_stream_u32(&wr[wi]) >> sh;
                if (sh + pr.bits > 32u && (wi + 1u) < pr.wpr) {
                    q |= l33_ld_stream_u32(&wr[wi + 1u]) << (32u - sh);
                }
                q &= mask;
                const uint32_t g = c / pr.gs;
                const float wv = fmaf(static_cast<float>(q), __bfloat162float(__ldg(&sr[g])),
                                      __bfloat162float(__ldg(&br[g])));
#pragma unroll
                for (int u = 0; u < MB; ++u) {
                    const uint32_t mu = (static_cast<uint32_t>(u) < m_cnt) ? (m0 + static_cast<uint32_t>(u)) : m0;
                    acc[u] = fmaf(wv, __ldg(&x_in[static_cast<size_t>(mu) * K + c]), acc[u]);
                }
            }

#pragma unroll
            for (int u = 0; u < MB; ++u) {
                const float sum = l33_warp_sum(acc[u]);
                if (lane == 0u && static_cast<uint32_t>(u) < m_cnt) {
                    pr.y[static_cast<size_t>(m0 + u) * pr.N + lrow] = sum;
                }
            }
        } else if (mp.num_bf16 > 0u) {
            const uint32_t b_grow = grow - mp.primary_total_N;
            const uint32_t bid = (mp.num_bf16 > 1u && b_grow >= mp.bf[1].row_base) ? 1u : 0u;
            l33_bf16_tail_warp_body<MB>(mp.bf[bid], b_grow - mp.bf[bid].row_base, x_in, m0, m_cnt, K, lane);
        }
    }
    BE_PDL_TAIL();
}

static inline void launch_l33_kda6_affine_any_pdl(
    const L33Kda6AffineAnyParams& mp, const float* x_in,
    uint32_t M, uint32_t K, cudaStream_t stream, bool enable_pdl = true)
{
    if (mp.total_N == 0u || M == 0u || K == 0u) return;
    const uint32_t gx = (mp.total_N + 7u) >> 3u;
    if (M == 1u) {
        l33_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl, k_l33_kda6_affine_any_pdl<1>, mp, x_in, M, K);
    } else if (M <= 4u) {
        l33_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl, k_l33_kda6_affine_any_pdl<4>, mp, x_in, M, K);
    } else if (M <= 6u) {
        l33_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl, k_l33_kda6_affine_any_pdl<6>, mp, x_in, M, K);
    } else {
        l33_launch_pdl(stream, dim3(gx, (M + 7u) >> 3u), dim3(256u), 0, enable_pdl, k_l33_kda6_affine_any_pdl<8>, mp, x_in, M, K);
    }
}

/* ============================================================================
 * 10. Strata GPU Slot-Indirect MoE Kernels (NVFP4, MXFP8, BF16, Affine)
 *     - Reads cold experts directly from `SparkStrataGpuPool` fixed-ceiling slots
 *       via `d_active_ptrs[M * top_k]` with ZERO host copies, ZERO FP32 atomics,
 *       strict single-exit PDL, LDG.128.NA streaming, odd-shape safe, and 0-ULP
 *       exact parity against VRAM-resident slabs!
 * ============================================================================ */

inline constexpr uint32_t kL33StrataCodecNvfp4  = 0u;
inline constexpr uint32_t kL33StrataCodecMxfp8  = 1u;
inline constexpr uint32_t kL33StrataCodecBf16   = 2u;
inline constexpr uint32_t kL33StrataCodecAffine = 3u;
inline constexpr uint32_t kL33StrataNoOffset    = 0xFFFFFFFFu;

struct L33StrataSlotLayout {
    uint32_t codec;                /* 0=NVFP4, 1=MXFP8, 2=BF16, 3=AFFINE */
    uint32_t I_loc;                /* gate/up N, down K */
    uint32_t H;                    /* gate/up K, down N */
    uint32_t bits;                 /* Affine bits (2/4/6/8) */
    uint32_t gs;                   /* Affine group size (32/64/128) */
    uint32_t wpr_gu;               /* Affine u32 words/row for gate & up */
    uint32_t wpr_dn;               /* Affine u32 words/row for down */
    uint32_t invert_global_scale;  /* NVFP4: 0=ModelOpt direct scale_2, 1=CT inverted global_scale */
    uint32_t off_gw;               /* byte offset of gate weight inside GPU slot */
    uint32_t off_gs;               /* byte offset of gate scales (or kL33StrataNoOffset) */
    uint32_t off_gb;               /* byte offset of gate biases or NVFP4 F32 scale_2 */
    uint32_t off_uw;               /* byte offset of up weight inside GPU slot */
    uint32_t off_us;               /* byte offset of up scales */
    uint32_t off_ub;               /* byte offset of up biases or NVFP4 F32 scale_2 */
    uint32_t off_dw;               /* byte offset of down weight inside GPU slot */
    uint32_t off_ds;               /* byte offset of down scales */
    uint32_t off_db;               /* byte offset of down biases or NVFP4 F32 scale_2 */
};

static __device__ __forceinline__ float l33_strata_read_nvfp4_gmult(
    const uint8_t* slot_base, uint32_t off_scale2, uint32_t invert)
{
    if (off_scale2 == kL33StrataNoOffset) return 1.0f;
    const float raw = __ldg(reinterpret_cast<const float*>(slot_base + off_scale2));
    if (invert != 0u) return (raw != 0.0f) ? (1.0f / raw) : 1.0f;
    return raw;
}

static __device__ __forceinline__ float l33_strata_dot_row(
    uint32_t codec, uint32_t bits, uint32_t gs, uint32_t wpr, uint32_t invert_gs,
    const uint8_t* slot_base, uint32_t off_w, uint32_t off_s, uint32_t off_b,
    uint32_t row, uint32_t K, const float* __restrict__ xr, uint32_t lane)
{
    float acc = 0.0f;
    const bool x_vec4 = ((K & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(xr) & 15ULL) == 0ULL);
    if (codec == kL33StrataCodecNvfp4) {
        const uint32_t bpr = (K + 1u) >> 1u;
        const uint32_t gpr = (K + 15u) >> 4u;
        const uint8_t* wr  = slot_base + off_w + static_cast<size_t>(row) * bpr;
        const uint8_t* sr  = slot_base + off_s + static_cast<size_t>(row) * gpr;
        const float gmult  = l33_strata_read_nvfp4_gmult(slot_base, off_b, invert_gs);
        if ((K & 31u) == 0u && ((reinterpret_cast<uintptr_t>(wr) & 15ULL) == 0ULL)) {
            const uint4* w4 = reinterpret_cast<const uint4*>(wr);
            const uint32_t n32 = K >> 5u;
#pragma unroll 1
            for (uint32_t i32 = lane; i32 < n32; i32 += 32u) {
                const uint4 v = l33_ld_stream_u4(&w4[i32]);
                const float s0 = l33_ue4m3_bits_to_f32(__ldg(&sr[i32 * 2u + 0u]));
                const float s1 = l33_ue4m3_bits_to_f32(__ldg(&sr[i32 * 2u + 1u]));
                const uint32_t base = i32 << 5u;
                float wf[8];
                float p0 = 0.0f, p1 = 0.0f;
                auto dot8 = [&](uint32_t ww, uint32_t off, float p_in) -> float {
                    l33_e2m1x8_to_f32x8(ww, wf);
                    if (x_vec4) {
                        const float4 x0 = __ldg(reinterpret_cast<const float4*>(xr + off));
                        const float4 x1 = __ldg(reinterpret_cast<const float4*>(xr + off + 4u));
                        p_in = fmaf(wf[0], x0.x, p_in); p_in = fmaf(wf[1], x0.y, p_in);
                        p_in = fmaf(wf[2], x0.z, p_in); p_in = fmaf(wf[3], x0.w, p_in);
                        p_in = fmaf(wf[4], x1.x, p_in); p_in = fmaf(wf[5], x1.y, p_in);
                        p_in = fmaf(wf[6], x1.z, p_in); p_in = fmaf(wf[7], x1.w, p_in);
                    } else {
#pragma unroll
                        for (uint32_t k = 0u; k < 8u; ++k) p_in = fmaf(wf[k], __ldg(&xr[off + k]), p_in);
                    }
                    return p_in;
                };
                p0 = dot8(v.x, base +  0u, p0);
                p0 = dot8(v.y, base +  8u, p0);
                p1 = dot8(v.z, base + 16u, p1);
                p1 = dot8(v.w, base + 24u, p1);
                acc = fmaf(p1, s1, fmaf(p0, s0, acc));
            }
        } else {
            for (uint32_t c = lane; c < K; c += 32u) {
                const uint8_t by = __ldg(&wr[c >> 1u]);
                const uint32_t nib = (c & 1u) ? (by >> 4u) : (by & 0x0Fu);
                const float sc = l33_ue4m3_bits_to_f32(__ldg(&sr[c >> 4u]));
                acc = fmaf(l33_e2m1_nib_to_f32(nib) * sc, __ldg(&xr[c]), acc);
            }
        }
        return l33_warp_sum(acc) * gmult;
    } else if (codec == kL33StrataCodecMxfp8) {
        const uint32_t gpr = (K + 31u) >> 5u;
        const uint8_t* wr  = slot_base + off_w + static_cast<size_t>(row) * K;
        const uint8_t* sr  = slot_base + off_s + static_cast<size_t>(row) * gpr;
        const uint32_t k16 = K >> 4u;
        if (k16 > 0u && ((reinterpret_cast<uintptr_t>(wr) & 15ULL) == 0ULL)) {
            const uint4* w4 = reinterpret_cast<const uint4*>(wr);
#pragma unroll 1
            for (uint32_t c16 = lane; c16 < k16; c16 += 32u) {
                const uint4  wv = l33_ld_stream_u4(&w4[c16]);
                const float  sc = l33_ue8m0_bits_to_f32(__ldg(&sr[c16 >> 1u]));
                const float4 d0 = l33_fp8x4_to_f4(wv.x);
                const float4 d1 = l33_fp8x4_to_f4(wv.y);
                const float4 d2 = l33_fp8x4_to_f4(wv.z);
                const float4 d3 = l33_fp8x4_to_f4(wv.w);
                const uint32_t base = c16 << 4u;
                float p = 0.0f;
                if (x_vec4) {
                    const float4 x0 = __ldg(reinterpret_cast<const float4*>(xr + base +  0u));
                    const float4 x1 = __ldg(reinterpret_cast<const float4*>(xr + base +  4u));
                    const float4 x2 = __ldg(reinterpret_cast<const float4*>(xr + base +  8u));
                    const float4 x3 = __ldg(reinterpret_cast<const float4*>(xr + base + 12u));
                    p = fmaf(d0.x, x0.x, p); p = fmaf(d0.y, x0.y, p); p = fmaf(d0.z, x0.z, p); p = fmaf(d0.w, x0.w, p);
                    p = fmaf(d1.x, x1.x, p); p = fmaf(d1.y, x1.y, p); p = fmaf(d1.z, x1.z, p); p = fmaf(d1.w, x1.w, p);
                    p = fmaf(d2.x, x2.x, p); p = fmaf(d2.y, x2.y, p); p = fmaf(d2.z, x2.z, p); p = fmaf(d2.w, x2.w, p);
                    p = fmaf(d3.x, x3.x, p); p = fmaf(d3.y, x3.y, p); p = fmaf(d3.z, x3.z, p); p = fmaf(d3.w, x3.w, p);
                } else {
                    p = fmaf(d0.x, __ldg(&xr[base +  0u]), p); p = fmaf(d0.y, __ldg(&xr[base +  1u]), p);
                    p = fmaf(d0.z, __ldg(&xr[base +  2u]), p); p = fmaf(d0.w, __ldg(&xr[base +  3u]), p);
                    p = fmaf(d1.x, __ldg(&xr[base +  4u]), p); p = fmaf(d1.y, __ldg(&xr[base +  5u]), p);
                    p = fmaf(d1.z, __ldg(&xr[base +  6u]), p); p = fmaf(d1.w, __ldg(&xr[base +  7u]), p);
                    p = fmaf(d2.x, __ldg(&xr[base +  8u]), p); p = fmaf(d2.y, __ldg(&xr[base +  9u]), p);
                    p = fmaf(d2.z, __ldg(&xr[base + 10u]), p); p = fmaf(d2.w, __ldg(&xr[base + 11u]), p);
                    p = fmaf(d3.x, __ldg(&xr[base + 12u]), p); p = fmaf(d3.y, __ldg(&xr[base + 13u]), p);
                    p = fmaf(d3.z, __ldg(&xr[base + 14u]), p); p = fmaf(d3.w, __ldg(&xr[base + 15u]), p);
                }
                acc = fmaf(p, sc, acc);
            }
            for (uint32_t c = (k16 << 4u) + lane; c < K; c += 32u) {
                const float sc = l33_ue8m0_bits_to_f32(__ldg(&sr[c >> 5u]));
                acc = fmaf(l33_fp8_e4m3_bits_to_f32(__ldg(&wr[c])) * sc, __ldg(&xr[c]), acc);
            }
        } else {
            for (uint32_t c = lane; c < K; c += 32u) {
                const float sc = l33_ue8m0_bits_to_f32(__ldg(&sr[c >> 5u]));
                acc = fmaf(l33_fp8_e4m3_bits_to_f32(__ldg(&wr[c])) * sc, __ldg(&xr[c]), acc);
            }
        }
        return l33_warp_sum(acc);
    } else if (codec == kL33StrataCodecBf16) {
        const __nv_bfloat16* wr = reinterpret_cast<const __nv_bfloat16*>(slot_base + off_w) + static_cast<size_t>(row) * K;
        const uint32_t k8 = K >> 3u;
        if (k8 > 0u && ((reinterpret_cast<uintptr_t>(wr) & 15ULL) == 0ULL)) {
            const uint4* w4 = reinterpret_cast<const uint4*>(wr);
#pragma unroll 1
            for (uint32_t c8 = lane; c8 < k8; c8 += 32u) {
                const uint4 v = l33_ld_stream_u4(&w4[c8]);
                const uint32_t base = c8 << 3u;
                if (x_vec4) {
                    const float4 x0 = __ldg(reinterpret_cast<const float4*>(xr + base + 0u));
                    const float4 x1 = __ldg(reinterpret_cast<const float4*>(xr + base + 4u));
                    acc = fmaf(__uint_as_float((v.x & 0xFFFFu) << 16u), x0.x, acc);
                    acc = fmaf(__uint_as_float(v.x & 0xFFFF0000u),      x0.y, acc);
                    acc = fmaf(__uint_as_float((v.y & 0xFFFFu) << 16u), x0.z, acc);
                    acc = fmaf(__uint_as_float(v.y & 0xFFFF0000u),      x0.w, acc);
                    acc = fmaf(__uint_as_float((v.z & 0xFFFFu) << 16u), x1.x, acc);
                    acc = fmaf(__uint_as_float(v.z & 0xFFFF0000u),      x1.y, acc);
                    acc = fmaf(__uint_as_float((v.w & 0xFFFFu) << 16u), x1.z, acc);
                    acc = fmaf(__uint_as_float(v.w & 0xFFFF0000u),      x1.w, acc);
                } else {
                    acc = fmaf(__uint_as_float((v.x & 0xFFFFu) << 16u), __ldg(&xr[base + 0u]), acc);
                    acc = fmaf(__uint_as_float(v.x & 0xFFFF0000u),      __ldg(&xr[base + 1u]), acc);
                    acc = fmaf(__uint_as_float((v.y & 0xFFFFu) << 16u), __ldg(&xr[base + 2u]), acc);
                    acc = fmaf(__uint_as_float(v.y & 0xFFFF0000u),      __ldg(&xr[base + 3u]), acc);
                    acc = fmaf(__uint_as_float((v.z & 0xFFFFu) << 16u), __ldg(&xr[base + 4u]), acc);
                    acc = fmaf(__uint_as_float(v.z & 0xFFFF0000u),      __ldg(&xr[base + 5u]), acc);
                    acc = fmaf(__uint_as_float((v.w & 0xFFFFu) << 16u), __ldg(&xr[base + 6u]), acc);
                    acc = fmaf(__uint_as_float(v.w & 0xFFFF0000u),      __ldg(&xr[base + 7u]), acc);
                }
            }
            for (uint32_t c = (k8 << 3u) + lane; c < K; c += 32u) {
                acc = fmaf(__bfloat162float(__ldg(&wr[c])), __ldg(&xr[c]), acc);
            }
        } else {
            for (uint32_t c = lane; c < K; c += 32u) {
                acc = fmaf(__bfloat162float(__ldg(&wr[c])), __ldg(&xr[c]), acc);
            }
        }
        return l33_warp_sum(acc);
    } else {
        /* kL33StrataCodecAffine (2/4/6/8-bit g32/g64/g128) */
        const uint32_t gpr  = (K + gs - 1u) / gs;
        const uint32_t mask = (1u << bits) - 1u;
        const uint32_t*      wr = reinterpret_cast<const uint32_t*>(slot_base + off_w) + static_cast<size_t>(row) * wpr;
        const __nv_bfloat16* sr = reinterpret_cast<const __nv_bfloat16*>(slot_base + off_s) + static_cast<size_t>(row) * gpr;
        const __nv_bfloat16* br = reinterpret_cast<const __nv_bfloat16*>(slot_base + off_b) + static_cast<size_t>(row) * gpr;
        for (uint32_t c = lane; c < K; c += 32u) {
            const uint32_t bit_off = c * bits;
            const uint32_t wi = bit_off >> 5u;
            const uint32_t sh = bit_off & 31u;
            uint32_t q = l33_ld_stream_u32(&wr[wi]) >> sh;
            if (sh + bits > 32u && (wi + 1u) < wpr) q |= l33_ld_stream_u32(&wr[wi + 1u]) << (32u - sh);
            q &= mask;
            const uint32_t g = c / gs;
            const float wv = fmaf(static_cast<float>(q), __bfloat162float(__ldg(&sr[g])),
                                  __bfloat162float(__ldg(&br[g])));
            acc = fmaf(wv, __ldg(&xr[c]), acc);
        }
        return l33_warp_sum(acc);
    }
}

/* Single-pass fused Gate+Up row dot (reads x_in ONCE via float4 LDG.128, exact 0-ULP match to l33_strata_dot_row!). */
static __device__ __forceinline__ void l33_strata_dot_row_pair(
    const L33StrataSlotLayout& layout, const uint8_t* slot_base,
    uint32_t row, uint32_t K, const float* __restrict__ xr, uint32_t lane,
    float& out_g, float& out_u)
{
    const bool x_vec4 = ((K & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(xr) & 15ULL) == 0ULL);
    if (layout.codec == kL33StrataCodecNvfp4 && (K & 31u) == 0u && x_vec4) {
        const uint32_t bpr = K >> 1u;
        const uint32_t gpr = K >> 4u;
        const uint8_t* gwr = slot_base + layout.off_gw + static_cast<size_t>(row) * bpr;
        const uint8_t* uwr = slot_base + layout.off_uw + static_cast<size_t>(row) * bpr;
        if (((reinterpret_cast<uintptr_t>(gwr) & 15ULL) == 0ULL) &&
            ((reinterpret_cast<uintptr_t>(uwr) & 15ULL) == 0ULL)) {
            const uint4* gw4 = reinterpret_cast<const uint4*>(gwr);
            const uint4* uw4 = reinterpret_cast<const uint4*>(uwr);
            const uint8_t* gsr = slot_base + layout.off_gs + static_cast<size_t>(row) * gpr;
            const uint8_t* usr = slot_base + layout.off_us + static_cast<size_t>(row) * gpr;
            const float gmult_g = l33_strata_read_nvfp4_gmult(slot_base, layout.off_gb, layout.invert_global_scale);
            const float gmult_u = l33_strata_read_nvfp4_gmult(slot_base, layout.off_ub, layout.invert_global_scale);
            const uint32_t n32 = K >> 5u;
            float acc_g = 0.0f, acc_u = 0.0f;
#pragma unroll 1
            for (uint32_t i32 = lane; i32 < n32; i32 += 32u) {
                const uint4 gv = l33_ld_stream_u4(&gw4[i32]);
                const uint4 uv = l33_ld_stream_u4(&uw4[i32]);
                const float gs0 = l33_ue4m3_bits_to_f32(__ldg(&gsr[i32 * 2u + 0u]));
                const float gs1 = l33_ue4m3_bits_to_f32(__ldg(&gsr[i32 * 2u + 1u]));
                const float us0 = l33_ue4m3_bits_to_f32(__ldg(&usr[i32 * 2u + 0u]));
                const float us1 = l33_ue4m3_bits_to_f32(__ldg(&usr[i32 * 2u + 1u]));
                const uint32_t base = i32 << 5u;
                float gp0 = 0.0f, gp1 = 0.0f, up0 = 0.0f, up1 = 0.0f;
                float wf[8];
                auto dot8_pair = [&](uint32_t gww, uint32_t uww, uint32_t off, float& gp, float& up) {
                    const float4 x0 = __ldg(reinterpret_cast<const float4*>(xr + off));
                    const float4 x1 = __ldg(reinterpret_cast<const float4*>(xr + off + 4u));
                    l33_e2m1x8_to_f32x8(gww, wf);
                    gp = fmaf(wf[0], x0.x, gp); gp = fmaf(wf[1], x0.y, gp); gp = fmaf(wf[2], x0.z, gp); gp = fmaf(wf[3], x0.w, gp);
                    gp = fmaf(wf[4], x1.x, gp); gp = fmaf(wf[5], x1.y, gp); gp = fmaf(wf[6], x1.z, gp); gp = fmaf(wf[7], x1.w, gp);
                    l33_e2m1x8_to_f32x8(uww, wf);
                    up = fmaf(wf[0], x0.x, up); up = fmaf(wf[1], x0.y, up); up = fmaf(wf[2], x0.z, up); up = fmaf(wf[3], x0.w, up);
                    up = fmaf(wf[4], x1.x, up); up = fmaf(wf[5], x1.y, up); up = fmaf(wf[6], x1.z, up); up = fmaf(wf[7], x1.w, up);
                };
                dot8_pair(gv.x, uv.x, base +  0u, gp0, up0);
                dot8_pair(gv.y, uv.y, base +  8u, gp0, up0);
                dot8_pair(gv.z, uv.z, base + 16u, gp1, up1);
                dot8_pair(gv.w, uv.w, base + 24u, gp1, up1);
                acc_g = fmaf(gp1, gs1, fmaf(gp0, gs0, acc_g));
                acc_u = fmaf(up1, us1, fmaf(up0, us0, acc_u));
            }
            out_g = l33_warp_sum(acc_g) * gmult_g;
            out_u = l33_warp_sum(acc_u) * gmult_u;
            return;
        }
    } else if (layout.codec == kL33StrataCodecMxfp8 && (K & 15u) == 0u && x_vec4) {
        const uint32_t gpr = (K + 31u) >> 5u;
        const uint8_t* gwr = slot_base + layout.off_gw + static_cast<size_t>(row) * K;
        const uint8_t* uwr = slot_base + layout.off_uw + static_cast<size_t>(row) * K;
        if (((reinterpret_cast<uintptr_t>(gwr) & 15ULL) == 0ULL) &&
            ((reinterpret_cast<uintptr_t>(uwr) & 15ULL) == 0ULL)) {
            const uint4* gw4 = reinterpret_cast<const uint4*>(gwr);
            const uint4* uw4 = reinterpret_cast<const uint4*>(uwr);
            const uint8_t* gsr = slot_base + layout.off_gs + static_cast<size_t>(row) * gpr;
            const uint8_t* usr = slot_base + layout.off_us + static_cast<size_t>(row) * gpr;
            const uint32_t k16 = K >> 4u;
            float acc_g = 0.0f, acc_u = 0.0f;
#pragma unroll 1
            for (uint32_t c16 = lane; c16 < k16; c16 += 32u) {
                const uint4 gv = l33_ld_stream_u4(&gw4[c16]);
                const uint4 uv = l33_ld_stream_u4(&uw4[c16]);
                const float gsc = l33_ue8m0_bits_to_f32(__ldg(&gsr[c16 >> 1u]));
                const float usc = l33_ue8m0_bits_to_f32(__ldg(&usr[c16 >> 1u]));
                const uint32_t base = c16 << 4u;
                const float4 x0 = __ldg(reinterpret_cast<const float4*>(xr + base +  0u));
                const float4 x1 = __ldg(reinterpret_cast<const float4*>(xr + base +  4u));
                const float4 x2 = __ldg(reinterpret_cast<const float4*>(xr + base +  8u));
                const float4 x3 = __ldg(reinterpret_cast<const float4*>(xr + base + 12u));
                const float4 gd0 = l33_fp8x4_to_f4(gv.x), gd1 = l33_fp8x4_to_f4(gv.y);
                const float4 gd2 = l33_fp8x4_to_f4(gv.z), gd3 = l33_fp8x4_to_f4(gv.w);
                float pg = 0.0f;
                pg = fmaf(gd0.x, x0.x, pg); pg = fmaf(gd0.y, x0.y, pg); pg = fmaf(gd0.z, x0.z, pg); pg = fmaf(gd0.w, x0.w, pg);
                pg = fmaf(gd1.x, x1.x, pg); pg = fmaf(gd1.y, x1.y, pg); pg = fmaf(gd1.z, x1.z, pg); pg = fmaf(gd1.w, x1.w, pg);
                pg = fmaf(gd2.x, x2.x, pg); pg = fmaf(gd2.y, x2.y, pg); pg = fmaf(gd2.z, x2.z, pg); pg = fmaf(gd2.w, x2.w, pg);
                pg = fmaf(gd3.x, x3.x, pg); pg = fmaf(gd3.y, x3.y, pg); pg = fmaf(gd3.z, x3.z, pg); pg = fmaf(gd3.w, x3.w, pg);
                acc_g = fmaf(pg, gsc, acc_g);
                const float4 ud0 = l33_fp8x4_to_f4(uv.x), ud1 = l33_fp8x4_to_f4(uv.y);
                const float4 ud2 = l33_fp8x4_to_f4(uv.z), ud3 = l33_fp8x4_to_f4(uv.w);
                float pu = 0.0f;
                pu = fmaf(ud0.x, x0.x, pu); pu = fmaf(ud0.y, x0.y, pu); pu = fmaf(ud0.z, x0.z, pu); pu = fmaf(ud0.w, x0.w, pu);
                pu = fmaf(ud1.x, x1.x, pu); pu = fmaf(ud1.y, x1.y, pu); pu = fmaf(ud1.z, x1.z, pu); pu = fmaf(ud1.w, x1.w, pu);
                pu = fmaf(ud2.x, x2.x, pu); pu = fmaf(ud2.y, x2.y, pu); pu = fmaf(ud2.z, x2.z, pu); pu = fmaf(ud2.w, x2.w, pu);
                pu = fmaf(ud3.x, x3.x, pu); pu = fmaf(ud3.y, x3.y, pu); pu = fmaf(ud3.z, x3.z, pu); pu = fmaf(ud3.w, x3.w, pu);
                acc_u = fmaf(pu, usc, acc_u);
            }
            out_g = l33_warp_sum(acc_g);
            out_u = l33_warp_sum(acc_u);
            return;
        }
    }
    out_g = l33_strata_dot_row(
        layout.codec, layout.bits, layout.gs, layout.wpr_gu, layout.invert_global_scale,
        slot_base, layout.off_gw, layout.off_gs, layout.off_gb, row, K, xr, lane);
    out_u = l33_strata_dot_row(
        layout.codec, layout.bits, layout.gs, layout.wpr_gu, layout.invert_global_scale,
        slot_base, layout.off_uw, layout.off_us, layout.off_ub, row, K, xr, lane);
}

/* Strata GPU Slot-Indirect Gate + Up + Clamped SwiGLU (L0..63 limit=0.0f, L64..71 POST-SiLU limit=10.0f).
 * Grid: dim3((I_loc + 7) >> 3, M * top_k), Block: 256 (8 warps x 32 lanes). Strict single-exit PDL. */
__global__ __launch_bounds__(256, 4)
void k_l33_strata_moe_gu_act_pdl(
    L33StrataSlotLayout layout,
    const uint8_t* const* __restrict__ d_active_ptrs, /* [M * top_k] GPU slot base ptrs (nullable for EP skip) */
    const float*          __restrict__ x_in,          /* [M, H] */
    float*                __restrict__ act_out,       /* [M * top_k, I_loc] */
    uint32_t M, uint32_t top_k, float swiglu_limit)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 8u + warp;
    const uint32_t ms   = blockIdx.y;
    if (row < layout.I_loc && ms < M * top_k) {
        const uint8_t* slot_base = d_active_ptrs[ms];
        float outv = 0.0f;
        if (slot_base != nullptr) {
            const uint32_t m = ms / top_k;
            const float* xr = x_in + static_cast<size_t>(m) * layout.H;
            float ag = 0.0f, au = 0.0f;
            l33_strata_dot_row_pair(layout, slot_base, row, layout.H, xr, lane, ag, au);
            outv = l33_clamped_swiglu_f32(ag, au, swiglu_limit);
        }
        if (lane == 0u) {
            act_out[static_cast<size_t>(ms) * layout.I_loc + row] = outv;
        }
    }
    BE_PDL_TAIL();
}

/* Strata GPU Slot-Indirect Down + Canonical Deterministic Weighted Combine (ZERO FP32 atomics!).
 * Grid: dim3((H + 7) >> 3, M), Block: 256 (8 warps x 32 lanes). Strict single-exit PDL. */
__global__ __launch_bounds__(256, 4)
void k_l33_strata_moe_down_combine_pdl(
    L33StrataSlotLayout layout,
    const uint8_t* const* __restrict__ d_active_ptrs, /* [M * top_k] GPU slot base ptrs */
    const float*          __restrict__ top_w,         /* [M * top_k] routing weights */
    const float*          __restrict__ act_in,        /* [M * top_k, I_loc] */
    float*                __restrict__ y_out,         /* [M, H] */
    uint32_t M, uint32_t top_k, uint32_t accum_into_y)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 8u + warp;
    const uint32_t m    = blockIdx.y;
    if (row < layout.H && m < M) {
        const size_t m_base = static_cast<size_t>(m) * top_k;
        float tot = 0.0f;
        for (uint32_t s = 0u; s < top_k; ++s) {
            const size_t ms = m_base + s;
            const uint8_t* slot_base = d_active_ptrs[ms];
            if (slot_base == nullptr) continue;
            const float* ar = act_in + ms * layout.I_loc;
            const float dot = l33_strata_dot_row(
                layout.codec, layout.bits, layout.gs, layout.wpr_dn, layout.invert_global_scale,
                slot_base, layout.off_dw, layout.off_ds, layout.off_db, row, layout.I_loc, ar, lane);
            if (lane == 0u) tot = fmaf(dot, __ldg(&top_w[ms]), tot);
        }
        if (lane == 0u) {
            const size_t out_idx = static_cast<size_t>(m) * layout.H + row;
            y_out[out_idx] = (accum_into_y != 0u) ? (y_out[out_idx] + tot) : tot;
        }
    }
    BE_PDL_TAIL();
}

static inline void launch_l33_strata_moe_gu_act_pdl(
    const L33StrataSlotLayout& layout,
    const uint8_t* const* d_active_ptrs,
    const float* x_in, float* act_out,
    uint32_t M, uint32_t top_k, float swiglu_limit,
    cudaStream_t stream, bool enable_pdl = true)
{
    if (M == 0u || top_k == 0u || layout.I_loc == 0u || layout.H == 0u) return;
    l33_launch_pdl(stream, dim3((layout.I_loc + 7u) >> 3u, M * top_k), dim3(256u), 0, enable_pdl,
                   k_l33_strata_moe_gu_act_pdl, layout, d_active_ptrs, x_in, act_out, M, top_k, swiglu_limit);
}

static inline void launch_l33_strata_moe_down_combine_pdl(
    const L33StrataSlotLayout& layout,
    const uint8_t* const* d_active_ptrs,
    const float* top_w, const float* act_in, float* y_out,
    uint32_t M, uint32_t top_k, uint32_t accum_into_y,
    cudaStream_t stream, bool enable_pdl = true)
{
    if (M == 0u || top_k == 0u || layout.I_loc == 0u || layout.H == 0u) return;
    l33_launch_pdl(stream, dim3((layout.H + 7u) >> 3u, M), dim3(256u), 0, enable_pdl,
                   k_l33_strata_moe_down_combine_pdl, layout, d_active_ptrs, top_w, act_in, y_out, M, top_k, accum_into_y);
}

/* ============================================================================
 * 11. Coalesced LDG.128 MoE Decode / Verify (M=1..16) + Fused Router/TopK/Dedup
 *     - Eliminates 5.3x scalar LDG.32 overfetch on JANGT1.5 (W=192 / W=60) via
 *       warp-coalesced `ld.global.nc.L1::no_allocate.v4.u32` into warp-private
 *       SMEM (ZERO CTA barriers in K-loop, 4 CTAs/SM, 0 spills, 0-ULP M=1==M=2..16!)
 *     - Fuses Exact FP32 Sigmoid+Bias 8G/4G Router + M=2..16 Dedup into 1 PDL launch!
 *     - Also provides coalesced LDG.128 NVFP4 (UE4M3 g16) & MXFP4 (UE8M0 g32) decode!
 * ============================================================================ */

struct L33MoeJangtProj {
    const uint32_t* d_w;        /* [E, stride_n, W] packed trellis u32 */
    const float*    d_s;        /* [E, stride_n] row scales */
    const int32_t*  d_ocol;     /* nullable [E, O] outlier col indices */
    const uint16_t* d_wout_f16; /* nullable [E, stride_n, O] IEEE-754 F16 outlier weights */
    const float*    d_su;       /* nullable [K] */
    const float*    d_cs;       /* nullable [E, K] */
    uint32_t        E;
    uint32_t        N;
    uint32_t        K;
    uint32_t        stride_n;
    uint32_t        row_offset;
    uint32_t        W;
    uint32_t        O;
    L33JangtParams  jp;
};

struct L33MoeFp4Proj {
    const uint8_t* d_w;        /* [E, stride_n, K/2] packed E2M1 */
    const uint8_t* d_s;        /* [E, stride_n, K/16] UE4M3 (NVFP4) or [E, stride_n, K/32] UE8M0 (MXFP4) */
    const float*   d_gscale;   /* nullable [E] global scale multiplier */
    uint32_t       E;
    uint32_t       N;
    uint32_t       K;
    uint32_t       stride_n;
    uint32_t       row_offset;
    uint32_t       is_mxfp4;   /* 0 = NVFP4 (UE4M3 g16), 1 = MXFP4 (UE8M0 g32) */
};

/* Binary layout identical to Moe3DUniqueExp so Ling33 reuses moe_sc.d_uniq with 0 extra VRAM! */
/* Binary layout identical to Moe3DUniqueExp so Ling33 reuses moe_sc.d_unique with 0 extra VRAM! */
struct L33MoeUniqueExp {
    uint32_t local_e;
    uint32_t count;
    uint16_t slots[16];
};

/* Binary layout identical to Moe3DTileDesc so Ling33 reuses moe_sc.d_pf_tiles with 0 extra VRAM! */
struct L33MoeTileDesc {
    uint32_t local_expert;
    uint32_t slot_start;
    uint16_t m_len;
    uint16_t pad;
};

static __device__ __forceinline__ void l33_jangt_decode_state12_fast(
    uint32_t st, uint32_t mul,
    float inv0, float neg_mu0_inv0,
    float inv1, float neg_mu1_inv1,
    float& w0, float& w1)
{
    const uint32_t p = (((st & 0xFFFu) * mul) & 0x8FFF8FFFu) | 0x30003000u;
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&p));
    w0 = fmaf(f.x, inv0, neg_mu0_inv0);
    w1 = fmaf(f.y, inv1, neg_mu1_inv1);
}

/* Fused 1-Launch Exact FP32 Sigmoid+Bias 8G/4G Group-TopK Router + M=2..16 Deduplication!
 * - Warp-per-token parallel path for M<=8, E==512, ng==8 (identical code for M=1 & M=2..8 -> 0-ULP guaranteed,
 *   ZERO __syncthreads() during routing!) + parallel ballot dedup (n_mk<=64) cutting 38us -> ~5us!
 * - Grid: dim3(1), Block: dim3(256). Strict single-exit PDL, WAR=0, 0 spills, 0-ULP match! */
__global__ __launch_bounds__(256, 2)
void k_l33_moe_route_dedup_pdl(
    const float*     __restrict__ logits,       /* [M, E] */
    const float*     __restrict__ bias,         /* [E] nullable */
    int32_t*         __restrict__ out_ids,      /* [M, top_k] */
    float*           __restrict__ out_w,        /* [M, top_k] */
    L33MoeUniqueExp* __restrict__ out_uniq,     /* nullable [M * top_k] (when M >= 2) */
    uint32_t*        __restrict__ out_n_uniq,   /* nullable [1] */
    uint32_t M, uint32_t E, uint32_t top_k,
    uint32_t n_group, uint32_t topk_group, float route_scale,
    uint32_t E_loc, uint32_t ep_start, uint32_t ep_end)
{
    BE_PDL_ENTRY();
    __shared__ union {
        float    score_m[8][512];  /* 16 KiB: warp-parallel M<=8, E==512 */
        uint64_t emask[512];       /* 4 KiB:  parallel ballot dedup (n_mk<=64) */
        struct {
            float    score[512];
            float    prob[512];
            float    gscore[64];
            uint8_t  gkeep[64];
            uint16_t ecnt[512];
            uint16_t euid[512];
            uint16_t ecur[512];
        } gen;
    } sm;
    __shared__ float    s_red[8];
    __shared__ int32_t  s_red_i[8];
    __shared__ float    s_wsum;
    __shared__ int32_t  s_all_ids[256];
    __shared__ uint32_t s_wcnt[16];
    __shared__ uint32_t s_woff[16];

    if (M > 0u && M <= 16u && E > 0u && E <= 512u && top_k > 0u && top_k <= 16u) {
        const uint32_t tid   = threadIdx.x;
        const uint32_t lane  = tid & 31u;
        const uint32_t warp  = tid >> 5u;
        const uint32_t k_lim = (top_k < E) ? top_k : E;
        const uint32_t ng    = (n_group > 0u && n_group <= 64u && n_group <= E && (E % n_group) == 0u) ? n_group : 1u;
        const uint32_t tkg   = (topk_group > 0u && topk_group < ng) ? topk_group : ng;
        const uint32_t gsize = E / ng;
        const bool fast_warp = (M <= 8u && E == 512u && ng == 8u);

        if (fast_warp) {
            if (warp < M) {
                const float* row = logits + static_cast<size_t>(warp) * 512u;
                int32_t* dst_ids = out_ids + static_cast<size_t>(warp) * top_k;
                float*   dst_w   = out_w   + static_cast<size_t>(warp) * top_k;

                for (uint32_t i = 0u; i < 16u; ++i) {
                    const uint32_t e = (i << 5u) + lane;
                    const float r = l33_sigmoid_f32(row[e]);
                    sm.score_m[warp][e] = r + (bias ? __ldg(&bias[e]) : 0.0f);
                }
                __syncwarp();

                if (tkg < 8u) {
                    /* 4 lanes per group (g = lane >> 2, sub = lane & 3), 16 elements/lane -> 4x faster! */
                    const uint32_t g0 = (lane >> 2u) * 64u + (lane & 3u) * 16u;
                    float m1 = -INFINITY, m2 = -INFINITY;
#pragma unroll 4
                    for (uint32_t j = 0u; j < 16u; ++j) {
                        const float v = sm.score_m[warp][g0 + j];
                        if (v > m1) { m2 = m1; m1 = v; }
                        else if (v > m2) { m2 = v; }
                    }
                    auto merge_top2 = [](float& a1, float& a2, float b1, float b2) {
                        if (b1 > a1) { a2 = fmaxf(a1, b2); a1 = b1; }
                        else if (b1 > a2) { a2 = b1; }
                    };
                    merge_top2(m1, m2, __shfl_xor_sync(0xFFFFFFFFu, m1, 2), __shfl_xor_sync(0xFFFFFFFFu, m2, 2));
                    merge_top2(m1, m2, __shfl_xor_sync(0xFFFFFFFFu, m1, 1), __shfl_xor_sync(0xFFFFFFFFu, m2, 1));
                    const float my_gsum = m1 + m2;
                    float my_gv = __shfl_sync(0xFFFFFFFFu, my_gsum, static_cast<int>((lane & 7u) << 2u));
                    if (lane >= 8u) my_gv = -INFINITY;
                    uint32_t keep_mask = 0u;
                    for (uint32_t k = 0u; k < tkg; ++k) {
                        float bv = my_gv;
                        int32_t bi = static_cast<int32_t>(lane);
#pragma unroll
                        for (int off = 4; off > 0; off >>= 1) {
                            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                        }
                        const int32_t best_g = __shfl_sync(0xFFFFFFFFu, bi, 0);
                        if (best_g >= 0 && best_g < 8) {
                            keep_mask |= (1u << static_cast<uint32_t>(best_g));
                            if (static_cast<int32_t>(lane) == best_g) my_gv = -INFINITY;
                        }
                    }
                    for (uint32_t i = 0u; i < 16u; ++i) {
                        const uint32_t e = (i << 5u) + lane;
                        if (((keep_mask >> (e >> 6u)) & 1u) == 0u) sm.score_m[warp][e] = -INFINITY;
                    }
                    __syncwarp();
                }

                float wsum = 0.0f;
                for (uint32_t k = 0u; k < k_lim; ++k) {
                    float bv = -INFINITY;
                    int32_t bi = 0x7fffffff;
                    for (uint32_t i = 0u; i < 16u; ++i) {
                        const uint32_t e = (i << 5u) + lane;
                        const float v = sm.score_m[warp][e];
                        if (v > bv || (v == bv && static_cast<int32_t>(e) < bi)) {
                            bv = v;
                            bi = static_cast<int32_t>(e);
                        }
                    }
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                    }
                    const int32_t chosen = (bi < 512) ? bi : 0;
                    if (lane == 0u) {
                        dst_ids[k] = chosen;
                        s_all_ids[warp * top_k + k] = chosen;
                        const float wp = l33_sigmoid_f32(row[chosen]);
                        dst_w[k] = wp;
                        wsum += wp;
                        sm.score_m[warp][chosen] = -INFINITY;
                    }
                    __syncwarp();
                }
                wsum = __shfl_sync(0xFFFFFFFFu, wsum, 0);
                if (lane < k_lim) {
                    const float inv = (wsum > 1e-20f) ? (route_scale / wsum) : 0.0f;
                    dst_w[lane] *= inv;
                }
            }
            __syncthreads();
        } else {
            for (uint32_t m = 0u; m < M; ++m) {
                const float* row = logits + static_cast<size_t>(m) * E;
                int32_t* dst_ids = out_ids + static_cast<size_t>(m) * top_k;
                float*   dst_w   = out_w   + static_cast<size_t>(m) * top_k;

                for (uint32_t e = tid; e < E; e += 256u) {
                    const float r = l33_sigmoid_f32(row[e]);
                    sm.gen.prob[e]  = r;
                    sm.gen.score[e] = r + (bias ? __ldg(&bias[e]) : 0.0f);
                }
                __syncthreads();

                if (tkg < ng) {
                    for (uint32_t g = tid; g < ng; g += 256u) {
                        float m1 = -INFINITY, m2 = -INFINITY;
                        const uint32_t g0 = g * gsize;
                        for (uint32_t i = 0u; i < gsize; ++i) {
                            const float v = sm.gen.score[g0 + i];
                            if (v > m1) { m2 = m1; m1 = v; }
                            else if (v > m2) { m2 = v; }
                        }
                        sm.gen.gscore[g] = (gsize >= 2u) ? (m1 + m2) : m1;
                        sm.gen.gkeep[g]  = 0u;
                    }
                    __syncthreads();
                    if (tid == 0u) {
                        for (uint32_t k = 0u; k < tkg; ++k) {
                            int32_t best_g = -1;
                            float best_gv = -INFINITY;
                            for (uint32_t g = 0u; g < ng; ++g) {
                                const float gv = sm.gen.gscore[g];
                                if (gv > best_gv) { best_gv = gv; best_g = static_cast<int32_t>(g); }
                            }
                            if (best_g >= 0) {
                                sm.gen.gkeep[best_g]  = 1u;
                                sm.gen.gscore[best_g] = -INFINITY;
                            }
                        }
                    }
                    __syncthreads();
                    for (uint32_t e = tid; e < E; e += 256u) {
                        if (sm.gen.gkeep[e / gsize] == 0u) sm.gen.score[e] = -INFINITY;
                    }
                    __syncthreads();
                }

                if (tid == 0u) s_wsum = 0.0f;
                __syncthreads();

                for (uint32_t k = 0u; k < k_lim; ++k) {
                    float bv = -INFINITY;
                    int32_t bi = 0x7fffffff;
                    for (uint32_t e = tid; e < E; e += 256u) {
                        const float v = sm.gen.score[e];
                        if (v > bv || (v == bv && static_cast<int32_t>(e) < bi)) {
                            bv = v;
                            bi = static_cast<int32_t>(e);
                        }
                    }
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                    }
                    if (lane == 0u) {
                        s_red[warp]   = bv;
                        s_red_i[warp] = bi;
                    }
                    __syncthreads();
                    if (tid == 0u) {
                        float fv = -INFINITY;
                        int32_t fi = 0x7fffffff;
                        for (uint32_t w = 0u; w < 8u; ++w) {
                            const float wv = s_red[w];
                            const int32_t wi = s_red_i[w];
                            if (wv > fv || (wv == fv && wi < fi)) { fv = wv; fi = wi; }
                        }
                        const int32_t chosen = (fi < static_cast<int32_t>(E)) ? fi : 0;
                        dst_ids[k] = chosen;
                        s_all_ids[m * top_k + k] = chosen;
                        const float wp = sm.gen.prob[chosen];
                        dst_w[k] = wp;
                        s_wsum += wp;
                        sm.gen.score[chosen] = -INFINITY;
                    }
                    __syncthreads();
                }

                if (tid < k_lim) {
                    const float inv = (s_wsum > 1e-20f) ? (route_scale / s_wsum) : 0.0f;
                    dst_w[tid] *= inv;
                }
                __syncthreads();
            }
        }

        if (M >= 2u && out_uniq != nullptr && out_n_uniq != nullptr) {
            const uint32_t n_mk  = M * top_k;
            const uint32_t e_lim = (E_loc <= 512u) ? E_loc : 512u;
            if (n_mk <= 64u) {
                /* Parallel 64-bit bitmask + warp-ballot dedup (16-item prefix sum vs 512 serial!) */
                for (uint32_t e = tid; e < e_lim; e += 256u) sm.emask[e] = 0ULL;
                __syncthreads();
                if (tid < n_mk) {
                    const int32_t gid = s_all_ids[tid];
                    if (gid >= static_cast<int32_t>(ep_start) && gid < static_cast<int32_t>(ep_end)) {
                        const uint32_t le = static_cast<uint32_t>(gid) - ep_start;
                        if (le < e_lim) {
                            atomicOr(reinterpret_cast<unsigned long long*>(&sm.emask[le]), 1ULL << tid);
                        }
                    }
                }
                __syncthreads();
                const uint32_t e0 = tid;
                const uint32_t e1 = tid + 256u;
                const uint64_t b0 = (e0 < e_lim) ? sm.emask[e0] : 0ULL;
                const uint64_t b1 = (e1 < e_lim) ? sm.emask[e1] : 0ULL;
                const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, b0 != 0ULL);
                const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, b1 != 0ULL);
                const uint32_t lane_lo = (1u << lane) - 1u;
                const uint32_t r0 = __popc(m0 & lane_lo);
                const uint32_t r1 = __popc(m1 & lane_lo);
                if (lane == 0u) {
                    s_wcnt[warp]      = __popc(m0);
                    s_wcnt[8u + warp] = __popc(m1);
                }
                __syncthreads();
                if (tid == 0u) {
                    uint32_t run = 0u;
                    for (uint32_t i = 0u; i < 16u; ++i) {
                        s_woff[i] = run;
                        run += s_wcnt[i];
                    }
                    *out_n_uniq = run;
                }
                __syncthreads();
                auto emit_u = [&](uint32_t e, uint64_t bm, uint32_t uid) {
                    const uint32_t cnt = min(16u, static_cast<uint32_t>(__popcll(bm)));
                    out_uniq[uid].local_e = static_cast<uint16_t>(e);
                    out_uniq[uid].count   = static_cast<uint16_t>(cnt);
                    uint32_t pos = 0u;
                    while (bm != 0ULL && pos < 16u) {
                        const uint32_t bit = static_cast<uint32_t>(__ffsll(static_cast<long long>(bm)) - 1);
                        out_uniq[uid].slots[pos++] = static_cast<uint16_t>(bit);
                        bm &= (bm - 1ULL);
                    }
                };
                if (b0 != 0ULL) emit_u(e0, b0, s_woff[warp] + r0);
                if (b1 != 0ULL) emit_u(e1, b1, s_woff[8u + warp] + r1);
                __syncthreads();
            } else {
                for (uint32_t e = tid; e < e_lim; e += 256u) {
                    sm.gen.ecnt[e] = 0u;
                    sm.gen.euid[e] = 0xFFFFu;
                    sm.gen.ecur[e] = 0u;
                }
                __syncthreads();
                if (tid == 0u) {
                    uint32_t n_u = 0u;
                    for (uint32_t p = 0u; p < n_mk; ++p) {
                        const int32_t gid = s_all_ids[p];
                        if (gid >= static_cast<int32_t>(ep_start) && gid < static_cast<int32_t>(ep_end)) {
                            const uint32_t le = static_cast<uint32_t>(gid) - ep_start;
                            if (le < e_lim) sm.gen.ecnt[le]++;
                        }
                    }
                    for (uint32_t e = 0u; e < e_lim; ++e) {
                        const uint32_t c = sm.gen.ecnt[e];
                        if (c > 0u) {
                            const uint32_t uid = n_u++;
                            sm.gen.euid[e] = static_cast<uint16_t>(uid);
                            out_uniq[uid].local_e = static_cast<uint16_t>(e);
                            out_uniq[uid].count   = static_cast<uint16_t>(c > 16u ? 16u : c);
                        }
                    }
                    *out_n_uniq = n_u;
                    for (uint32_t p = 0u; p < n_mk; ++p) {
                        const int32_t gid = s_all_ids[p];
                        if (gid >= static_cast<int32_t>(ep_start) && gid < static_cast<int32_t>(ep_end)) {
                            const uint32_t le = static_cast<uint32_t>(gid) - ep_start;
                            if (le < e_lim && sm.gen.euid[le] != 0xFFFFu) {
                                const uint32_t pos = sm.gen.ecur[le]++;
                                if (pos < 16u) out_uniq[sm.gen.euid[le]].slots[pos] = static_cast<uint16_t>(p);
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }
    }
    BE_PDL_TAIL();
}

/* Pure-integer 3-op JANGT 12-bit state -> native packed FP16x2 (uint32_t)!
 * Zero F2F, zero BF16 conversion, 10-bit mantissa precision vs BF16's 7-bit! */
static __device__ __forceinline__ uint32_t l33_jangt_state12_to_h2_u32(uint32_t st, uint32_t mul) {
    return (((st & 0xFFFu) * mul) & 0x8FFF8FFFu) | 0x30003000u;
}

static __device__ __forceinline__ __half2 l33_jangt_state12_to_h2_raw(uint32_t st, uint32_t mul) {
    const uint32_t p = l33_jangt_state12_to_h2_u32(st, mul);
    return *reinterpret_cast<const __half2*>(&p);
}

/* Cooperative 128-thread CTA loader for JANGT rotated activations into SMEM half2 (pre-scaled by inv_sd / amax)
 * + exact algebraic mu_bias so inner weight loop has ZERO inv/mu FMAs and ZERO global x_rot loads! */
static __device__ __forceinline__ void l33_jangt_load_xh_cta(
    const float* __restrict__ x_row, uint32_t K, const L33JangtParams& jp,
    __half2* s_xh, float& s_xmax, float& s_mubias, float (&s_red)[4][2], uint32_t tid)
{
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t n2   = K >> 1u;
    const float c_mu0   = -jp.mu0 * jp.inv_sd0;
    const float c_mu1   = -jp.mu1 * jp.inv_sd1;
    const float2* x2    = reinterpret_cast<const float2*>(x_row);

    float lmax = 0.0f;
    float lmu  = 0.0f;
    for (uint32_t t = tid; t < n2; t += 128u) {
        const float2 v = __ldg(&x2[t]);
        lmax = fmaxf(lmax, fmaxf(fabsf(v.x), fabsf(v.y)));
        lmu  = fmaf(c_mu0, v.x, fmaf(c_mu1, v.y, lmu));
    }
    lmax = l33_warp_max(lmax);
    lmu  = l33_warp_sum(lmu);
    if (lane == 0u) {
        s_red[warp][0] = lmax;
        s_red[warp][1] = lmu;
    }
    __syncthreads();
    if (tid == 0u) {
        float mx = fmaxf(fmaxf(s_red[0][0], s_red[1][0]), fmaxf(s_red[2][0], s_red[3][0]));
        if (mx < 1e-12f) mx = 1.0f;
        s_xmax   = mx;
        s_mubias = (s_red[0][1] + s_red[1][1]) + (s_red[2][1] + s_red[3][1]);
    }
    __syncthreads();
    const float sc0 = jp.inv_sd0 / s_xmax;
    const float sc1 = jp.inv_sd1 / s_xmax;
    for (uint32_t t = tid; t < n2; t += 128u) {
        const float2 v = __ldg(&x2[t]);
        s_xh[t] = __floats2half2_rn(v.x * sc0, v.y * sc1);
    }
    __syncthreads();
}

/* Ultra-fast b2 in {2, 3, 4, 5} coalesced LDG.128 + HFMA2 micro-accumulated dot (C in {1, 2})!
 * - Covers ALL JANGT1.0 (b2=2, W<=130), JANGT1.5 (b2=3, W<=194), JANGT2.0 (b2=4, W<=258),
 *   and JANGT2.5 (b2=5, W<=102) layers in Ling-3.3-Flash!
 * - Reads entire row (W <= 258 words) in 1-2 coalesced LDG.128.NA waves with ONE __syncwarp().
 * - 8x fewer F2F instructions, ZERO global x_rot loads, ZERO inv/mu FMAs, ZERO integer divides!
 * - 0-ULP bitwise identical between C=1 (AR) and C=2 (DSpark Verify)! */
template <int C>
static __device__ __forceinline__ void l33_jangt_dot_h2_any(
    const L33MoeJangtProj& p, uint32_t local_e, size_t erow, uint32_t lane,
    uint32_t (&sw)[260],
    const __half2* __restrict__ s_xh0,
    const __half2* __restrict__ s_xh1,
    float xmax0, float xmax1,
    float mubias0, float mubias1,
    const float* __restrict__ x_orig,
    const uint16_t* s_orig_rows,
    uint32_t s0, uint32_t cnt,
    float (&out)[C])
{
    const uint32_t W   = p.W; /* <= 258 */
    const uint32_t* wr = p.d_w + erow * W;
    const float sc     = __ldg(&p.d_s[erow]);
    const uint32_t b2  = p.jp.b2;
    const uint32_t mul = p.jp.mul;
    const bool aligned_u4 = ((reinterpret_cast<uintptr_t>(wr) & 15ULL) == 0ULL);

    /* Coalesced 128-bit streaming load of the full row (1 wave for W<=128, 2 waves for W<=256, +tail for W<=258) */
    const uint32_t wi0 = lane << 2u;
    if (wi0 < W) {
        if (aligned_u4 && (wi0 + 3u < W)) {
            const uint4 v = l33_ld_stream_u4(wr + wi0);
            sw[wi0 + 0u] = v.x; sw[wi0 + 1u] = v.y; sw[wi0 + 2u] = v.z; sw[wi0 + 3u] = v.w;
        } else {
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) sw[wi0 + j] = (wi0 + j < W) ? l33_ld_stream_u32(wr + wi0 + j) : 0u;
        }
    }
    if (W > 128u) {
        const uint32_t wi1 = 128u + (lane << 2u);
        if (wi1 < W) {
            if (aligned_u4 && (wi1 + 3u < W)) {
                const uint4 v = l33_ld_stream_u4(wr + wi1);
                sw[wi1 + 0u] = v.x; sw[wi1 + 1u] = v.y; sw[wi1 + 2u] = v.z; sw[wi1 + 3u] = v.w;
            } else {
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) sw[wi1 + j] = (wi1 + j < W) ? l33_ld_stream_u32(wr + wi1 + j) : 0u;
            }
        }
    }
    if (W > 256u) {
        const uint32_t wi2 = 256u + lane;
        if (wi2 < W) sw[wi2] = l33_ld_stream_u32(wr + wi2);
    }
    if (lane == 0u) {
        sw[W]      = 0u;
        sw[W + 1u] = 0u;
    }
    __syncwarp();

#pragma unroll
    for (int u = 0; u < C; ++u) out[u] = 0.0f;

    auto mac8_xh = [&](const __half2 w0, const __half2 w1, const __half2 w2, const __half2 w3,
                       const __half2 w4, const __half2 w5, const __half2 w6, const __half2 w7,
                       uint32_t xbase) {
        {
            const uint4 xv0 = *reinterpret_cast<const uint4*>(&s_xh0[xbase + 0u]);
            const uint4 xv1 = *reinterpret_cast<const uint4*>(&s_xh0[xbase + 4u]);
            __half2 h0 = __hmul2(w0, *reinterpret_cast<const __half2*>(&xv0.x));
            h0 = __hfma2(w1, *reinterpret_cast<const __half2*>(&xv0.y), h0);
            h0 = __hfma2(w2, *reinterpret_cast<const __half2*>(&xv0.z), h0);
            h0 = __hfma2(w3, *reinterpret_cast<const __half2*>(&xv0.w), h0);
            __half2 h1 = __hmul2(w4, *reinterpret_cast<const __half2*>(&xv1.x));
            h1 = __hfma2(w5, *reinterpret_cast<const __half2*>(&xv1.y), h1);
            h1 = __hfma2(w6, *reinterpret_cast<const __half2*>(&xv1.z), h1);
            h1 = __hfma2(w7, *reinterpret_cast<const __half2*>(&xv1.w), h1);
            const float2 f = __half22float2(__hadd2(h0, h1));
            out[0] += f.x + f.y;
        }
        if constexpr (C == 2) {
            const uint4 xv0 = *reinterpret_cast<const uint4*>(&s_xh1[xbase + 0u]);
            const uint4 xv1 = *reinterpret_cast<const uint4*>(&s_xh1[xbase + 4u]);
            __half2 h0 = __hmul2(w0, *reinterpret_cast<const __half2*>(&xv0.x));
            h0 = __hfma2(w1, *reinterpret_cast<const __half2*>(&xv0.y), h0);
            h0 = __hfma2(w2, *reinterpret_cast<const __half2*>(&xv0.z), h0);
            h0 = __hfma2(w3, *reinterpret_cast<const __half2*>(&xv0.w), h0);
            __half2 h1 = __hmul2(w4, *reinterpret_cast<const __half2*>(&xv1.x));
            h1 = __hfma2(w5, *reinterpret_cast<const __half2*>(&xv1.y), h1);
            h1 = __hfma2(w6, *reinterpret_cast<const __half2*>(&xv1.z), h1);
            h1 = __hfma2(w7, *reinterpret_cast<const __half2*>(&xv1.w), h1);
            const float2 f = __half22float2(__hadd2(h0, h1));
            out[1] += f.x + f.y;
        }
    };

    if (b2 == 2u) {
        /* 1.0 bpw: 16 pairs (32 weights) per uint32 word (shifts 0..14 on lo and hi) */
        const uint32_t n_w = p.K >> 5u;
#pragma unroll 1
        for (uint32_t wi = lane; wi < n_w; wi += 32u) {
            const uint32_t lo = sw[wi];
            const uint32_t hi = __funnelshift_r(lo, sw[wi + 1u], 16u);
            const uint32_t xbase = wi << 4u;
            mac8_xh(
                l33_jangt_state12_to_h2_raw(lo,        mul), l33_jangt_state12_to_h2_raw(lo >>  2u, mul),
                l33_jangt_state12_to_h2_raw(lo >>  4u, mul), l33_jangt_state12_to_h2_raw(lo >>  6u, mul),
                l33_jangt_state12_to_h2_raw(lo >>  8u, mul), l33_jangt_state12_to_h2_raw(lo >> 10u, mul),
                l33_jangt_state12_to_h2_raw(lo >> 12u, mul), l33_jangt_state12_to_h2_raw(lo >> 14u, mul),
                xbase);
            mac8_xh(
                l33_jangt_state12_to_h2_raw(hi,        mul), l33_jangt_state12_to_h2_raw(hi >>  2u, mul),
                l33_jangt_state12_to_h2_raw(hi >>  4u, mul), l33_jangt_state12_to_h2_raw(hi >>  6u, mul),
                l33_jangt_state12_to_h2_raw(hi >>  8u, mul), l33_jangt_state12_to_h2_raw(hi >> 10u, mul),
                l33_jangt_state12_to_h2_raw(hi >> 12u, mul), l33_jangt_state12_to_h2_raw(hi >> 14u, mul),
                xbase + 8u);
        }
    } else if (b2 == 3u) {
        /* 1.5 bpw: 8 pairs (16 weights) per 24-bit (3-byte) sub-block */
        const uint32_t n_sb = p.K >> 4u;
#pragma unroll 1
        for (uint32_t sb = lane; sb < n_sb; sb += 32u) {
            const uint32_t t3 = sb * 3u;
            const uint32_t wi = t3 >> 2u;
            const uint32_t sh = (t3 & 3u) << 3u;
            const uint32_t bw = __funnelshift_r(sw[wi], sw[wi + 1u], sh);
            mac8_xh(
                l33_jangt_state12_to_h2_raw(bw,        mul), l33_jangt_state12_to_h2_raw(bw >>  2u, mul),
                l33_jangt_state12_to_h2_raw(bw >>  6u, mul), l33_jangt_state12_to_h2_raw(bw >>  8u, mul),
                l33_jangt_state12_to_h2_raw(bw >> 12u, mul), l33_jangt_state12_to_h2_raw(bw >> 14u, mul),
                l33_jangt_state12_to_h2_raw(bw >> 18u, mul), l33_jangt_state12_to_h2_raw(bw >> 20u, mul),
                sb << 3u);
        }
    } else if (b2 == 4u) {
        /* 2.0 bpw: 8 pairs (16 weights) per uint32 word */
        const uint32_t n_w = p.K >> 4u;
#pragma unroll 1
        for (uint32_t wi = lane; wi < n_w; wi += 32u) {
            const uint32_t lo = sw[wi];
            const uint32_t hi = __funnelshift_r(lo, sw[wi + 1u], 16u);
            mac8_xh(
                l33_jangt_state12_to_h2_raw(lo,        mul), l33_jangt_state12_to_h2_raw(lo >>  4u, mul),
                l33_jangt_state12_to_h2_raw(lo >>  8u, mul), l33_jangt_state12_to_h2_raw(lo >> 12u, mul),
                l33_jangt_state12_to_h2_raw(hi,        mul), l33_jangt_state12_to_h2_raw(hi >>  4u, mul),
                l33_jangt_state12_to_h2_raw(hi >>  8u, mul), l33_jangt_state12_to_h2_raw(hi >> 12u, mul),
                wi << 3u);
        }
    } else {
        /* 2.5 bpw (b2 == 5): 8 pairs (16 weights) = two 20-bit sub-blocks */
        const uint32_t n_sb = p.K >> 4u;
#pragma unroll 1
        for (uint32_t sb = lane; sb < n_sb; sb += 32u) {
            const uint32_t bit0 = sb * 40u;
            const uint32_t wi_a = bit0 >> 5u;
            const uint32_t bw_a = __funnelshift_r(sw[wi_a], sw[wi_a + 1u], bit0 & 31u);
            const uint32_t bit1 = bit0 + 20u;
            const uint32_t wi_b = bit1 >> 5u;
            const uint32_t bw_b = __funnelshift_r(sw[wi_b], sw[wi_b + 1u], bit1 & 31u);
            mac8_xh(
                l33_jangt_state12_to_h2_raw(bw_a,        mul), l33_jangt_state12_to_h2_raw(bw_a >>  4u, mul),
                l33_jangt_state12_to_h2_raw(bw_a >> 10u, mul), l33_jangt_state12_to_h2_raw(bw_a >> 14u, mul),
                l33_jangt_state12_to_h2_raw(bw_b,        mul), l33_jangt_state12_to_h2_raw(bw_b >>  4u, mul),
                l33_jangt_state12_to_h2_raw(bw_b >> 10u, mul), l33_jangt_state12_to_h2_raw(bw_b >> 14u, mul),
                sb << 3u);
        }
    }
    __syncwarp();

    out[0] = fmaf(l33_warp_sum(out[0]), xmax0, mubias0) * sc;
    if constexpr (C == 2) {
        out[1] = fmaf(l33_warp_sum(out[1]), xmax1, mubias1) * sc;
    }

    if (p.d_ocol != nullptr && p.d_wout_f16 != nullptr && p.O > 0u) {
        float oacc[C];
#pragma unroll
        for (int u = 0; u < C; ++u) oacc[u] = 0.0f;
        const int32_t*  e_oc = p.d_ocol + static_cast<size_t>(local_e) * p.O;
        const uint16_t* wor  = p.d_wout_f16 + erow * p.O;
        for (uint32_t o = lane; o < p.O; o += 32u) {
            const int32_t col = __ldg(&e_oc[o]);
            if (col >= 0 && static_cast<uint32_t>(col) < p.K) {
                const float wv = l33_f16_bits_to_f32(__ldg(&wor[o]));
#pragma unroll
                for (int u = 0; u < C; ++u) {
                    const uint32_t ow = s_orig_rows[(s0 + static_cast<uint32_t>(u) < cnt) ? (s0 + static_cast<uint32_t>(u)) : s0];
                    oacc[u] = fmaf(__ldg(&x_orig[static_cast<size_t>(ow) * p.K + static_cast<uint32_t>(col)]), wv, oacc[u]);
                }
            }
        }
#pragma unroll
        for (int u = 0; u < C; ++u) out[u] += l33_warp_sum(oacc[u]);
    }
}

/* Warp-coalesced LDG.128 JANGT dot across C in {1,2} tokens simultaneously (general b2 fallback) */
template <int C>
static __device__ __forceinline__ void l33_jangt_dot_ldg128_c(
    const L33MoeJangtProj& p, uint32_t local_e, size_t erow, uint32_t lane,
    uint32_t (&sw)[260],
    const float* __restrict__ x_orig,
    const float* __restrict__ x_rot,
    const uint16_t* s_orig_rows, const uint16_t* s_rot_rows,
    uint32_t s0, uint32_t cnt,
    float (&out)[C])
{
    const uint32_t W   = p.W;
    const uint32_t* wr = p.d_w + erow * W;
    const float sc     = __ldg(&p.d_s[erow]);
    const uint32_t b2  = p.jp.b2;
    const uint32_t mul = p.jp.mul;
    const float inv0   = p.jp.inv_sd0, neg_mu0_inv0 = -p.jp.mu0 * inv0;
    const float inv1   = p.jp.inv_sd1, neg_mu1_inv1 = -p.jp.mu1 * inv1;
    const uint32_t n_ch = p.K >> 3u;
    const bool aligned_u4 = ((reinterpret_cast<uintptr_t>(wr) & 15ULL) == 0ULL);

#pragma unroll
    for (int u = 0; u < C; ++u) out[u] = 0.0f;

    for (uint32_t w0 = 0u; w0 < W; w0 += 128u) {
        const uint32_t wi_base = w0 + (lane << 2u);
        if (aligned_u4 && (wi_base + 3u < W)) {
            const uint4 v = l33_ld_stream_u4(wr + wi_base);
            sw[(lane << 2u) + 0u] = v.x;
            sw[(lane << 2u) + 1u] = v.y;
            sw[(lane << 2u) + 2u] = v.z;
            sw[(lane << 2u) + 3u] = v.w;
        } else {
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                sw[(lane << 2u) + j] = (wi_base + j < W) ? l33_ld_stream_u32(wr + wi_base + j) : 0u;
            }
        }
        if (lane == 0u) {
            sw[128] = (w0 + 128u < W) ? l33_ld_stream_u32(wr + w0 + 128u) : 0u;
            sw[129] = (w0 + 129u < W) ? l33_ld_stream_u32(wr + w0 + 129u) : 0u;
        }
        __syncwarp();

        const uint32_t ch_lo = (w0 == 0u) ? 0u : ((w0 * 8u + b2 - 1u) / b2);
        uint32_t ch_hi = ((w0 + 128u) * 8u + b2 - 1u) / b2;
        if (ch_hi > n_ch) ch_hi = n_ch;

#pragma unroll 1
        for (uint32_t ch = ch_lo + lane; ch < ch_hi; ch += 32u) {
            const uint32_t off0 = (ch << 2u) * b2;
            const uint32_t wi   = (off0 >> 5u) - w0;
            const uint32_t sh   = off0 & 31u;
            const uint32_t bw   = __funnelshift_r(sw[wi], sw[wi + 1u], sh);
            const size_t   b4   = static_cast<size_t>(ch) << 1u;

            float w0f, w1f, w2f, w3f;
            l33_jangt_decode_state12_fast(bw,               mul, inv0, neg_mu0_inv0, inv1, neg_mu1_inv1, w0f, w1f);
            l33_jangt_decode_state12_fast(bw >> (b2 & ~1u), mul, inv0, neg_mu0_inv0, inv1, neg_mu1_inv1, w2f, w3f);
#pragma unroll
            for (int u = 0; u < C; ++u) {
                const uint32_t rw = s_rot_rows[(s0 + static_cast<uint32_t>(u) < cnt) ? (s0 + static_cast<uint32_t>(u)) : s0];
                const float4 a0 = __ldg(&reinterpret_cast<const float4*>(x_rot + static_cast<size_t>(rw) * p.K)[b4 + 0u]);
                out[u] = fmaf(w2f, a0.z, fmaf(w3f, a0.w, fmaf(w0f, a0.x, fmaf(w1f, a0.y, out[u]))));
            }

            l33_jangt_decode_state12_fast(bw >> (2u * b2),             mul, inv0, neg_mu0_inv0, inv1, neg_mu1_inv1, w0f, w1f);
            l33_jangt_decode_state12_fast(bw >> (3u * b2 - (b2 & 1u)), mul, inv0, neg_mu0_inv0, inv1, neg_mu1_inv1, w2f, w3f);
#pragma unroll
            for (int u = 0; u < C; ++u) {
                const uint32_t rw = s_rot_rows[(s0 + static_cast<uint32_t>(u) < cnt) ? (s0 + static_cast<uint32_t>(u)) : s0];
                const float4 a1 = __ldg(&reinterpret_cast<const float4*>(x_rot + static_cast<size_t>(rw) * p.K)[b4 + 1u]);
                out[u] = fmaf(w2f, a1.z, fmaf(w3f, a1.w, fmaf(w0f, a1.x, fmaf(w1f, a1.y, out[u]))));
            }
        }
        __syncwarp();
    }

#pragma unroll
    for (int u = 0; u < C; ++u) {
        out[u] = l33_warp_sum(out[u]) * sc;
    }

    if (p.d_ocol != nullptr && p.d_wout_f16 != nullptr && p.O > 0u) {
        float oacc[C];
#pragma unroll
        for (int u = 0; u < C; ++u) oacc[u] = 0.0f;
        const int32_t*  e_oc = p.d_ocol + static_cast<size_t>(local_e) * p.O;
        const uint16_t* wor  = p.d_wout_f16 + erow * p.O;
        for (uint32_t o = lane; o < p.O; o += 32u) {
            const int32_t col = __ldg(&e_oc[o]);
            if (col >= 0 && static_cast<uint32_t>(col) < p.K) {
                const float wv = l33_f16_bits_to_f32(__ldg(&wor[o]));
#pragma unroll
                for (int u = 0; u < C; ++u) {
                    const uint32_t ow = s_orig_rows[(s0 + static_cast<uint32_t>(u) < cnt) ? (s0 + static_cast<uint32_t>(u)) : s0];
                    oacc[u] = fmaf(__ldg(&x_orig[static_cast<size_t>(ow) * p.K + static_cast<uint32_t>(col)]), wv, oacc[u]);
                }
            }
        }
#pragma unroll
        for (int u = 0; u < C; ++u) {
            out[u] += l33_warp_sum(oacc[u]);
        }
    }
}

/* Coalesced LDG.128 JANGT MoE Gate+Up+ClampedSwiGLU (M=1 AR AND M=2..16 Deduplicated DSpark Verify!)
 * Grid: dim3((gate.N + 31) >> 5, y_grid), Block: 128 (4 warps x 8 rows/warp = 32 rows/CTA -> 8x amortized s_xh!). */
__global__ __launch_bounds__(128, 4)
void k_l33_moe_gu_jangt_ldg128_pdl(
    L33MoeJangtProj gate, L33MoeJangtProj up,
    const L33MoeUniqueExp* __restrict__ d_uniq,
    const uint32_t*        __restrict__ d_n_uniq,
    const int32_t*         __restrict__ top_ids,
    const float*           __restrict__ x_orig,
    const float*           __restrict__ x_rot_g,
    const float*           __restrict__ x_rot_u,
    float*                 __restrict__ act_out,
    uint32_t top_k, float swiglu_limit, uint32_t ep_start, uint32_t ep_end,
    uint32_t g_per_slot = 1u, uint32_t u_per_slot = 1u)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) __half2 s_xh[2][2048];
    __shared__ uint32_t s_w[4][260];
    __shared__ uint16_t s_slots[16];
    __shared__ uint16_t s_orig_rows[16];
    __shared__ float    s_gv[4][8][2];
    __shared__ float    s_xmax[2];
    __shared__ float    s_mubias[2];
    __shared__ float    s_red[4][2];
    __shared__ uint32_t s_meta[2]; /* [0]=local_e, [1]=cnt (0=skip, 0xFFFFFFFF=zero_out) */

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5u;
    const uint32_t lane     = tid & 31u;
    const uint32_t row_base = blockIdx.x * 32u + warp * 8u;
    const uint32_t u        = blockIdx.y;
    const float*   xru      = x_rot_u ? x_rot_u : x_rot_g;

    if (d_uniq != nullptr) {
        if (tid == 0u) {
            if (u < *d_n_uniq) {
                s_meta[0] = d_uniq[u].local_e;
                s_meta[1] = d_uniq[u].count;
            } else {
                s_meta[0] = 0u;
                s_meta[1] = 0u;
            }
        }
        if (u < *d_n_uniq && tid < 16u) {
            const uint16_t ms = d_uniq[u].slots[tid];
            s_slots[tid]      = ms;
            s_orig_rows[tid]  = static_cast<uint16_t>(ms / top_k);
        }
    } else {
        if (tid == 0u) {
            if (u < top_k) {
                const int32_t gid = top_ids[u];
                if (gid >= static_cast<int32_t>(ep_start) && gid < static_cast<int32_t>(ep_end)) {
                    const uint32_t le = static_cast<uint32_t>(gid) - ep_start;
                    if (le < gate.E && le < up.E) {
                        s_meta[0] = le;
                        s_meta[1] = 1u;
                        s_slots[0] = static_cast<uint16_t>(u);
                        s_orig_rows[0] = 0u;
                    } else {
                        s_meta[0] = 0u;
                        s_meta[1] = 0xFFFFFFFFu;
                    }
                } else {
                    s_meta[0] = 0u;
                    s_meta[1] = 0xFFFFFFFFu;
                }
            } else {
                s_meta[0] = 0u;
                s_meta[1] = 0u;
            }
        }
    }
    __syncthreads();

    const uint32_t local_e = s_meta[0];
    const uint32_t cnt     = s_meta[1];
    if (cnt == 0xFFFFFFFFu) {
        if (lane == 0u) {
            for (uint32_t rr = 0u; rr < 8u; ++rr) {
                if (row_base + rr < gate.N) act_out[static_cast<size_t>(u) * gate.N + row_base + rr] = 0.0f;
            }
        }
    } else if (cnt > 0u) {
        const size_t base_g = static_cast<size_t>(local_e) * gate.stride_n + gate.row_offset;
        const size_t base_u = static_cast<size_t>(local_e) * up.stride_n   + up.row_offset;
        const bool fast_h2  = (gate.jp.b2 >= 2u && gate.jp.b2 <= 5u &&
                               up.jp.b2   >= 2u && up.jp.b2   <= 5u &&
                               gate.K <= 4096u && (gate.K & 63u) == 0u &&
                               gate.W <= 258u && up.W <= 258u);
        const bool share_xh = (xru == x_rot_g && g_per_slot == u_per_slot &&
                               gate.jp.inv_sd0 == up.jp.inv_sd0 && gate.jp.inv_sd1 == up.jp.inv_sd1 &&
                               gate.jp.mu0 == up.jp.mu0 && gate.jp.mu1 == up.jp.mu1);
        const uint16_t* g_rot_rows = g_per_slot ? s_slots : s_orig_rows;
        const uint16_t* u_rot_rows = u_per_slot ? s_slots : s_orig_rows;

        for (uint32_t s0 = 0u; s0 < cnt; s0 += 2u) {
            const uint32_t rem = min(2u, cnt - s0);
            if (fast_h2) {
                if (rem == 1u) {
                    /* Dual-bank preload: s_xh[0] = gate, s_xh[1] = up (eliminates mid-CTA barrier + s_gv!) */
                    l33_jangt_load_xh_cta(x_rot_g + static_cast<size_t>(g_rot_rows[s0]) * gate.K,
                                          gate.K, gate.jp, s_xh[0], s_xmax[0], s_mubias[0], s_red, tid);
                    if (!share_xh) {
                        l33_jangt_load_xh_cta(xru + static_cast<size_t>(u_rot_rows[s0]) * up.K,
                                              up.K, up.jp, s_xh[1], s_xmax[1], s_mubias[1], s_red, tid);
                    }
                    const uint32_t us = share_xh ? 0u : 1u;
                    for (uint32_t rr = 0u; rr < 8u; ++rr) {
                        const uint32_t row = row_base + rr;
                        if (row >= gate.N) break;
                        float gv[1], uv[1];
                        l33_jangt_dot_h2_any<1>(gate, local_e, base_g + row, lane, s_w[warp],
                                                s_xh[0], nullptr, s_xmax[0], 0.0f, s_mubias[0], 0.0f,
                                                x_orig, s_orig_rows, s0, cnt, gv);
                        l33_jangt_dot_h2_any<1>(up,   local_e, base_u + row, lane, s_w[warp],
                                                s_xh[us], nullptr, s_xmax[us], 0.0f, s_mubias[us], 0.0f,
                                                x_orig, s_orig_rows, s0, cnt, uv);
                        if (lane == 0u) {
                            act_out[static_cast<size_t>(s_slots[s0]) * gate.N + row] =
                                l33_clamped_swiglu_f32(gv[0], uv[0], swiglu_limit);
                        }
                    }
                } else {
                    for (uint32_t j = 0u; j < 2u; ++j) {
                        l33_jangt_load_xh_cta(x_rot_g + static_cast<size_t>(g_rot_rows[s0 + j]) * gate.K,
                                              gate.K, gate.jp, s_xh[j], s_xmax[j], s_mubias[j], s_red, tid);
                    }
                    for (uint32_t rr = 0u; rr < 8u; ++rr) {
                        const uint32_t row = row_base + rr;
                        if (row >= gate.N) break;
                        float gv[2];
                        l33_jangt_dot_h2_any<2>(gate, local_e, base_g + row, lane, s_w[warp],
                                                s_xh[0], s_xh[1], s_xmax[0], s_xmax[1], s_mubias[0], s_mubias[1],
                                                x_orig, s_orig_rows, s0, cnt, gv);
                        if (lane == 0u) { s_gv[warp][rr][0] = gv[0]; s_gv[warp][rr][1] = gv[1]; }
                    }
                    if (!share_xh) {
                        __syncthreads();
                        for (uint32_t j = 0u; j < 2u; ++j) {
                            l33_jangt_load_xh_cta(xru + static_cast<size_t>(u_rot_rows[s0 + j]) * up.K,
                                                  up.K, up.jp, s_xh[j], s_xmax[j], s_mubias[j], s_red, tid);
                        }
                    }
                    for (uint32_t rr = 0u; rr < 8u; ++rr) {
                        const uint32_t row = row_base + rr;
                        if (row >= gate.N) break;
                        float uv[2];
                        l33_jangt_dot_h2_any<2>(up, local_e, base_u + row, lane, s_w[warp],
                                                s_xh[0], s_xh[1], s_xmax[0], s_xmax[1], s_mubias[0], s_mubias[1],
                                                x_orig, s_orig_rows, s0, cnt, uv);
                        if (lane == 0u) {
                            act_out[static_cast<size_t>(s_slots[s0 + 0u]) * gate.N + row] = l33_clamped_swiglu_f32(s_gv[warp][rr][0], uv[0], swiglu_limit);
                            act_out[static_cast<size_t>(s_slots[s0 + 1u]) * gate.N + row] = l33_clamped_swiglu_f32(s_gv[warp][rr][1], uv[1], swiglu_limit);
                        }
                    }
                }
                if (s0 + 2u < cnt) __syncthreads();
            } else {
                for (uint32_t rr = 0u; rr < 8u; ++rr) {
                    const uint32_t row = row_base + rr;
                    if (row >= gate.N) break;
                    if (rem == 1u) {
                        float gv[1], uv[1];
                        l33_jangt_dot_ldg128_c<1>(gate, local_e, base_g + row, lane, s_w[warp], x_orig, x_rot_g, s_orig_rows, g_rot_rows, s0, cnt, gv);
                        if (lane == 0u) s_gv[warp][rr][0] = gv[0];
                        l33_jangt_dot_ldg128_c<1>(up,   local_e, base_u + row, lane, s_w[warp], x_orig, xru,     s_orig_rows, u_rot_rows, s0, cnt, uv);
                        if (lane == 0u) act_out[static_cast<size_t>(s_slots[s0]) * gate.N + row] = l33_clamped_swiglu_f32(s_gv[warp][rr][0], uv[0], swiglu_limit);
                    } else {
                        float gv[2], uv[2];
                        l33_jangt_dot_ldg128_c<2>(gate, local_e, base_g + row, lane, s_w[warp], x_orig, x_rot_g, s_orig_rows, g_rot_rows, s0, cnt, gv);
                        if (lane == 0u) { s_gv[warp][rr][0] = gv[0]; s_gv[warp][rr][1] = gv[1]; }
                        l33_jangt_dot_ldg128_c<2>(up,   local_e, base_u + row, lane, s_w[warp], x_orig, xru,     s_orig_rows, u_rot_rows, s0, cnt, uv);
                        if (lane == 0u) {
                            act_out[static_cast<size_t>(s_slots[s0 + 0u]) * gate.N + row] = l33_clamped_swiglu_f32(s_gv[warp][rr][0], uv[0], swiglu_limit);
                            act_out[static_cast<size_t>(s_slots[s0 + 1u]) * gate.N + row] = l33_clamped_swiglu_f32(s_gv[warp][rr][1], uv[1], swiglu_limit);
                        }
                    }
                }
            }
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* Coalesced LDG.128 JANGT MoE Down (Unified Parallel Slot Writer for BOTH M=1 AR AND M=2..16 DSpark Verify!)
 * Grid: dim3((down.N + 63) >> 6, y_grid), Block: 128 (4 warps x 16 rows/warp = 64 rows/CTA -> 16x amortized s_xh!).
 * Pair with k_moe3d_combine_slots_m16 for guaranteed 0-ULP M=1 == M=2..16 parity and full 48-SM saturation! */
__global__ __launch_bounds__(128, 4)
void k_l33_moe_down_jangt_ldg128_pdl(
    L33MoeJangtProj down,
    const L33MoeUniqueExp* __restrict__ d_uniq,
    const uint32_t*        __restrict__ d_n_uniq,
    const int32_t*         __restrict__ top_ids,
    const float*           __restrict__ top_w,
    const float*           __restrict__ act_orig,
    const float*           __restrict__ act_rot,
    float*                 __restrict__ dst_slots,
    uint32_t top_k, uint32_t ep_start, uint32_t ep_end)
{
    BE_PDL_ENTRY();
    (void)top_w;
    __shared__ __align__(16) __half2 s_xh[2][2048];
    __shared__ uint32_t s_w[4][260];
    __shared__ uint16_t s_slots[16];
    __shared__ float    s_xmax[2];
    __shared__ float    s_mubias[2];
    __shared__ float    s_red[4][2];
    __shared__ uint32_t s_meta[2]; /* [0]=local_e, [1]=cnt */

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5u;
    const uint32_t lane     = tid & 31u;
    const uint32_t row_base = blockIdx.x * 64u + warp * 16u;
    const uint32_t u        = blockIdx.y;
    const float*   ar       = act_rot ? act_rot : act_orig;
    const bool fast_h2      = (down.jp.b2 >= 2u && down.jp.b2 <= 5u &&
                               down.K <= 4096u && (down.K & 63u) == 0u && down.W <= 258u);

    if (d_uniq != nullptr) {
        if (tid == 0u) {
            if (u < *d_n_uniq) {
                s_meta[0] = d_uniq[u].local_e;
                s_meta[1] = d_uniq[u].count;
            } else {
                s_meta[0] = 0u;
                s_meta[1] = 0u;
            }
        }
        if (u < *d_n_uniq && tid < 16u) s_slots[tid] = d_uniq[u].slots[tid];
    } else {
        if (tid == 0u) {
            if (u < top_k) {
                const int32_t gid = top_ids[u];
                if (gid >= static_cast<int32_t>(ep_start) && gid < static_cast<int32_t>(ep_end)) {
                    const uint32_t le = static_cast<uint32_t>(gid) - ep_start;
                    if (le < down.E) {
                        s_meta[0] = le;
                        s_meta[1] = 1u;
                        s_slots[0] = static_cast<uint16_t>(u);
                    } else {
                        s_meta[0] = 0u;
                        s_meta[1] = 0u;
                    }
                } else {
                    s_meta[0] = 0u;
                    s_meta[1] = 0u;
                }
            } else {
                s_meta[0] = 0u;
                s_meta[1] = 0u;
            }
        }
    }
    __syncthreads();

    const uint32_t local_e = s_meta[0];
    const uint32_t cnt     = s_meta[1];
    if (cnt > 0u) {
        const size_t base_r = static_cast<size_t>(local_e) * down.stride_n + down.row_offset;
        for (uint32_t s0 = 0u; s0 < cnt; s0 += 2u) {
            const uint32_t rem = min(2u, cnt - s0);
            if (fast_h2) {
                for (uint32_t j = 0u; j < rem; ++j) {
                    l33_jangt_load_xh_cta(ar + static_cast<size_t>(s_slots[s0 + j]) * down.K,
                                          down.K, down.jp, s_xh[j], s_xmax[j], s_mubias[j], s_red, tid);
                }
                for (uint32_t rr = 0u; rr < 16u; ++rr) {
                    const uint32_t row = row_base + rr;
                    if (row >= down.N) break;
                    if (rem == 1u) {
                        float dv[1];
                        l33_jangt_dot_h2_any<1>(down, local_e, base_r + row, lane, s_w[warp],
                                                s_xh[0], nullptr, s_xmax[0], 0.0f, s_mubias[0], 0.0f,
                                                act_orig, s_slots, s0, cnt, dv);
                        if (lane == 0u) dst_slots[static_cast<size_t>(s_slots[s0]) * down.N + row] = dv[0];
                    } else {
                        float dv[2];
                        l33_jangt_dot_h2_any<2>(down, local_e, base_r + row, lane, s_w[warp],
                                                s_xh[0], s_xh[1], s_xmax[0], s_xmax[1], s_mubias[0], s_mubias[1],
                                                act_orig, s_slots, s0, cnt, dv);
                        if (lane == 0u) {
                            dst_slots[static_cast<size_t>(s_slots[s0 + 0u]) * down.N + row] = dv[0];
                            dst_slots[static_cast<size_t>(s_slots[s0 + 1u]) * down.N + row] = dv[1];
                        }
                    }
                }
                if (s0 + 2u < cnt) __syncthreads();
            } else {
                for (uint32_t rr = 0u; rr < 16u; ++rr) {
                    const uint32_t row = row_base + rr;
                    if (row >= down.N) break;
                    if (rem == 1u) {
                        float dv[1];
                        l33_jangt_dot_ldg128_c<1>(down, local_e, base_r + row, lane, s_w[warp], act_orig, ar, s_slots, s_slots, s0, cnt, dv);
                        if (lane == 0u) dst_slots[static_cast<size_t>(s_slots[s0]) * down.N + row] = dv[0];
                    } else {
                        float dv[2];
                        l33_jangt_dot_ldg128_c<2>(down, local_e, base_r + row, lane, s_w[warp], act_orig, ar, s_slots, s_slots, s0, cnt, dv);
                        if (lane == 0u) {
                            dst_slots[static_cast<size_t>(s_slots[s0 + 0u]) * down.N + row] = dv[0];
                            dst_slots[static_cast<size_t>(s_slots[s0 + 1u]) * down.N + row] = dv[1];
                        }
                    }
                }
            }
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* Coalesced LDG.128 NVFP4 (UE4M3 g16) / MXFP4 (UE8M0 g32) dot for M=1..16 (hardware cvt.rn.f16x2.e2m1x2!) */
template <int C>
static __device__ __forceinline__ void l33_fp4_dot_ldg128_c(
    const L33MoeFp4Proj& p, uint32_t local_e, size_t erow, uint32_t lane,
    const float* __restrict__ x_in,
    const uint16_t* s_rows, uint32_t s0, uint32_t cnt,
    float (&out)[C])
{
    const uint32_t bpr  = p.K >> 1u;
    const uint32_t gpr  = p.is_mxfp4 ? (p.K >> 5u) : (p.K >> 4u);
    const uint4*   w4   = reinterpret_cast<const uint4*>(p.d_w + erow * bpr);
    const uint8_t* sr   = p.d_s + erow * gpr;
    const float    gsc  = (p.d_gscale != nullptr) ? __ldg(&p.d_gscale[local_e]) : 1.0f;
    const uint32_t n32  = p.K >> 5u;

#pragma unroll
    for (int u = 0; u < C; ++u) out[u] = 0.0f;

#pragma unroll 1
    for (uint32_t i32 = lane; i32 < n32; i32 += 32u) {
        const uint4 v = l33_ld_stream_u4(&w4[i32]);
        float s0f, s1f;
        if (p.is_mxfp4) {
            const float sm = l33_ue8m0_bits_to_f32(__ldg(&sr[i32]));
            s0f = sm; s1f = sm;
        } else {
            s0f = l33_ue4m3_bits_to_f32(__ldg(&sr[i32 * 2u + 0u]));
            s1f = l33_ue4m3_bits_to_f32(__ldg(&sr[i32 * 2u + 1u]));
        }
        const uint32_t base = i32 << 5u;
        float wf[8];
        float pt[C];

        auto acc8 = [&](uint32_t ww, uint32_t off) {
            l33_e2m1x8_to_f32x8(ww, wf);
#pragma unroll
            for (int u = 0; u < C; ++u) {
                const uint32_t rw = s_rows[(s0 + static_cast<uint32_t>(u) < cnt) ? (s0 + static_cast<uint32_t>(u)) : s0];
                const float* xr = x_in + static_cast<size_t>(rw) * p.K + off;
                const float4 x0 = __ldg(reinterpret_cast<const float4*>(xr));
                const float4 x1 = __ldg(reinterpret_cast<const float4*>(xr + 4u));
                float a = pt[u];
                a = fmaf(wf[0], x0.x, a); a = fmaf(wf[1], x0.y, a); a = fmaf(wf[2], x0.z, a); a = fmaf(wf[3], x0.w, a);
                a = fmaf(wf[4], x1.x, a); a = fmaf(wf[5], x1.y, a); a = fmaf(wf[6], x1.z, a); a = fmaf(wf[7], x1.w, a);
                pt[u] = a;
            }
        };
#pragma unroll
        for (int u = 0; u < C; ++u) pt[u] = 0.0f;
        acc8(v.x, base +  0u);
        acc8(v.y, base +  8u);
#pragma unroll
        for (int u = 0; u < C; ++u) { out[u] = fmaf(pt[u], s0f, out[u]); pt[u] = 0.0f; }
        acc8(v.z, base + 16u);
        acc8(v.w, base + 24u);
#pragma unroll
        for (int u = 0; u < C; ++u) out[u] = fmaf(pt[u], s1f, out[u]);
    }

#pragma unroll
    for (int u = 0; u < C; ++u) {
        out[u] = l33_warp_sum(out[u]) * gsc;
    }
}

__global__ __launch_bounds__(128, 4)
void k_l33_moe_gu_fp4_ldg128_pdl(
    L33MoeFp4Proj gate, L33MoeFp4Proj up,
    const L33MoeUniqueExp* __restrict__ d_uniq,
    const uint32_t*        __restrict__ d_n_uniq,
    const int32_t*         __restrict__ top_ids,
    const float*           __restrict__ x_in,
    float*                 __restrict__ act_out,
    uint32_t top_k, float swiglu_limit, uint32_t ep_start, uint32_t ep_end)
{
    BE_PDL_ENTRY();
    __shared__ uint16_t s_slots[16];
    __shared__ uint16_t s_rows[16];
    __shared__ float    s_gv[4][4];
    __shared__ uint32_t s_meta[2];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    const uint32_t u    = blockIdx.y;

    if (d_uniq != nullptr) {
        if (tid == 0u) {
            if (u < *d_n_uniq) {
                s_meta[0] = d_uniq[u].local_e;
                s_meta[1] = d_uniq[u].count;
            } else {
                s_meta[0] = 0u;
                s_meta[1] = 0u;
            }
        }
        if (u < *d_n_uniq && tid < 16u) {
            const uint16_t ms = d_uniq[u].slots[tid];
            s_slots[tid] = ms;
            s_rows[tid]  = static_cast<uint16_t>(ms / top_k);
        }
    } else {
        if (tid == 0u) {
            if (u < top_k) {
                const int32_t gid = top_ids[u];
                if (gid >= static_cast<int32_t>(ep_start) && gid < static_cast<int32_t>(ep_end)) {
                    const uint32_t le = static_cast<uint32_t>(gid) - ep_start;
                    if (le < gate.E && le < up.E) {
                        s_meta[0] = le;
                        s_meta[1] = 1u;
                        s_slots[0] = static_cast<uint16_t>(u);
                        s_rows[0]  = 0u;
                    } else {
                        s_meta[0] = 0u;
                        s_meta[1] = 0xFFFFFFFFu;
                    }
                } else {
                    s_meta[0] = 0u;
                    s_meta[1] = 0xFFFFFFFFu;
                }
            } else {
                s_meta[0] = 0u;
                s_meta[1] = 0u;
            }
        }
    }
    __syncthreads();

    const uint32_t local_e = s_meta[0];
    const uint32_t cnt     = s_meta[1];
    if (cnt == 0xFFFFFFFFu) {
        if (row < gate.N && lane == 0u) act_out[static_cast<size_t>(u) * gate.N + row] = 0.0f;
    } else if (cnt > 0u && row < gate.N) {
        const size_t erow_g = static_cast<size_t>(local_e) * gate.stride_n + gate.row_offset + row;
        const size_t erow_u = static_cast<size_t>(local_e) * up.stride_n   + up.row_offset   + row;
        for (uint32_t s0 = 0u; s0 < cnt; s0 += 2u) {
            const uint32_t rem = min(2u, cnt - s0);
            if (rem == 1u) {
                float gv[1], uv[1];
                l33_fp4_dot_ldg128_c<1>(gate, local_e, erow_g, lane, x_in, s_rows, s0, cnt, gv);
                if (lane == 0u) s_gv[warp][0] = gv[0];
                l33_fp4_dot_ldg128_c<1>(up,   local_e, erow_u, lane, x_in, s_rows, s0, cnt, uv);
                if (lane == 0u) act_out[static_cast<size_t>(s_slots[s0]) * gate.N + row] = l33_clamped_swiglu_f32(s_gv[warp][0], uv[0], swiglu_limit);
            } else {
                float gv[2], uv[2];
                l33_fp4_dot_ldg128_c<2>(gate, local_e, erow_g, lane, x_in, s_rows, s0, cnt, gv);
                if (lane == 0u) { s_gv[warp][0] = gv[0]; s_gv[warp][1] = gv[1]; }
                l33_fp4_dot_ldg128_c<2>(up,   local_e, erow_u, lane, x_in, s_rows, s0, cnt, uv);
                if (lane == 0u) {
                    act_out[static_cast<size_t>(s_slots[s0 + 0u]) * gate.N + row] = l33_clamped_swiglu_f32(s_gv[warp][0], uv[0], swiglu_limit);
                    act_out[static_cast<size_t>(s_slots[s0 + 1u]) * gate.N + row] = l33_clamped_swiglu_f32(s_gv[warp][1], uv[1], swiglu_limit);
                }
            }
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(128, 4)
void k_l33_moe_down_fp4_ldg128_pdl(
    L33MoeFp4Proj down,
    const L33MoeUniqueExp* __restrict__ d_uniq,
    const uint32_t*        __restrict__ d_n_uniq,
    const int32_t*         __restrict__ top_ids,
    const float*           __restrict__ top_w,
    const float*           __restrict__ act_in,
    float*                 __restrict__ dst_out,
    uint32_t top_k, uint32_t ep_start, uint32_t ep_end)
{
    BE_PDL_ENTRY();
    __shared__ uint16_t s_slots[16];
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;

    if (d_uniq == nullptr) {
        if (tid < 16u) s_slots[tid] = static_cast<uint16_t>(tid);
        __syncthreads();
        if (row < down.N) {
            float tot = 0.0f;
            for (uint32_t slot = 0u; slot < top_k; ++slot) {
                const int32_t gid = top_ids[slot];
                if (gid < static_cast<int32_t>(ep_start) || gid >= static_cast<int32_t>(ep_end)) continue;
                const uint32_t le = static_cast<uint32_t>(gid) - ep_start;
                if (le >= down.E) continue;
                const size_t erow = static_cast<size_t>(le) * down.stride_n + down.row_offset + row;
                float dv[1];
                l33_fp4_dot_ldg128_c<1>(down, le, erow, lane, act_in, s_slots, slot, top_k, dv);
                if (lane == 0u) tot = fmaf(dv[0], top_w[slot], tot);
            }
            if (lane == 0u) dst_out[row] = tot;
        }
    } else {
        const uint32_t u = blockIdx.y;
        if (u < *d_n_uniq) {
            const L33MoeUniqueExp& ue = d_uniq[u];
            const uint32_t local_e = ue.local_e;
            const uint32_t cnt     = ue.count;
            if (tid < 16u) s_slots[tid] = ue.slots[tid];
            __syncthreads();
            if (row < down.N) {
                const size_t erow = static_cast<size_t>(local_e) * down.stride_n + down.row_offset + row;
                for (uint32_t s0 = 0u; s0 < cnt; s0 += 2u) {
                    const uint32_t rem = min(2u, cnt - s0);
                    if (rem == 1u) {
                        float dv[1];
                        l33_fp4_dot_ldg128_c<1>(down, local_e, erow, lane, act_in, s_slots, s0, cnt, dv);
                        if (lane == 0u) dst_out[static_cast<size_t>(s_slots[s0]) * down.N + row] = dv[0];
                    } else {
                        float dv[2];
                        l33_fp4_dot_ldg128_c<2>(down, local_e, erow, lane, act_in, s_slots, s0, cnt, dv);
                        if (lane == 0u) {
                            dst_out[static_cast<size_t>(s_slots[s0 + 0u]) * down.N + row] = dv[0];
                            dst_out[static_cast<size_t>(s_slots[s0 + 1u]) * down.N + row] = dv[1];
                        }
                    }
                }
            }
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* ============================================================================
 * 12. Adaptive BM=16 / BM=64 Grouped Tensor-Core MoE Prefill (M >= 17)
 *     - Specifically crushes Ling-3.3 512E/8 high-fanout cold prefill (mean 8 tok/exp
 *       at M=512!): routes m_len<=16 experts to ultra-lean BM=16 (4 CTAs/SM, 22 KiB
 *       SMEM, 6x less wasted MMA vs BM=96!) and hotter experts to BM=64 (2 CTAs/SM)!
 *     - Coalesced LDG.128 JANGT weight loader + fast __half22float2 + fmaf!
 *     - Native Blackwell OMMA.SF (`mxf4nvf4.block_scale.m16n8k64`) for NVFP4/MXFP4
 *       on sm_120a/sm_121a + HMMA BF16 fallback on sm_100a/sm_103a!
 *     - ZERO host syncs, ZERO hot allocs, ZERO FP32 atomics, strict single-exit PDL!
 * ============================================================================ */

__global__ __launch_bounds__(256, 2)
void k_l33_moe_pf_build_tiles_16_64_pdl(
    const int32_t*  __restrict__ top_ids,          /* [M * top_k] */
    const float*    __restrict__ top_w,            /* [M * top_k] */
    int32_t*        __restrict__ out_slot_tok,     /* [total_loc] */
    float*          __restrict__ out_slot_wt,      /* [total_loc] */
    uint16_t*       __restrict__ out_slot_le,      /* [total_loc] */
    L33MoeTileDesc* __restrict__ out_tiles,        /* [max_tiles]: [0..n_big-1]=BM64, [n_big..n_big+n_sml-1]=BM16 */
    uint32_t*       __restrict__ out_counters,     /* [0]=n_big(BM64), [1]=total_loc, [2]=n_sml(BM16) */
    int32_t*        __restrict__ out_pair_to_slot, /* [M * top_k] */
    uint32_t M, uint32_t top_k, uint32_t E_loc, uint32_t ep_start, uint32_t ep_end)
{
    BE_PDL_ENTRY();
    __shared__ uint32_t s_cnt[1024];
    __shared__ uint32_t s_off[1024];
    __shared__ uint32_t s_cur[1024];
    __shared__ uint32_t s_boff[1024];
    __shared__ uint32_t s_soff[1024];

    const uint32_t tid   = threadIdx.x;
    const uint32_t total = M * top_k;
    const uint32_t e_lim = (E_loc <= 1024u) ? E_loc : 1024u;

    for (uint32_t e = tid; e < e_lim; e += 256u) s_cnt[e] = 0u;
    __syncthreads();

    for (uint32_t p = tid; p < total; p += 256u) {
        const int32_t gid = top_ids[p];
        if (gid >= static_cast<int32_t>(ep_start) && gid < static_cast<int32_t>(ep_end)) {
            const uint32_t le = static_cast<uint32_t>(gid) - ep_start;
            if (le < e_lim) atomicAdd(&s_cnt[le], 1u);
        }
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t acc = 0u, n_big = 0u, n_sml = 0u;
        for (uint32_t e = 0u; e < e_lim; ++e) {
            const uint32_t c = s_cnt[e];
            s_off[e]  = acc;
            s_cur[e]  = acc;
            s_boff[e] = n_big;
            s_soff[e] = n_sml;
            acc += c;
            if (c > 0u) {
                const uint32_t full64 = c >> 6u;
                const uint32_t rem    = c & 63u;
                const uint32_t add_big = full64 + ((rem > 16u) ? 1u : 0u);
                const uint32_t add_sml = (rem > 0u && rem <= 16u) ? 1u : 0u;
                n_big += add_big;
                n_sml += add_sml;
            }
        }
        out_counters[0] = n_big;
        out_counters[1] = acc;
        out_counters[2] = n_sml;
    }
    __syncthreads();

    for (uint32_t p = tid; p < total; p += 256u) {
        const int32_t gid = top_ids[p];
        int32_t assigned = -1;
        if (gid >= static_cast<int32_t>(ep_start) && gid < static_cast<int32_t>(ep_end)) {
            const uint32_t le = static_cast<uint32_t>(gid) - ep_start;
            if (le < e_lim) {
                const uint32_t dst = atomicAdd(&s_cur[le], 1u);
                out_slot_tok[dst] = static_cast<int32_t>(p / top_k);
                out_slot_wt[dst]  = top_w[p];
                out_slot_le[dst]  = static_cast<uint16_t>(le);
                assigned = static_cast<int32_t>(dst);
            }
        }
        if (out_pair_to_slot != nullptr) out_pair_to_slot[p] = assigned;
    }

    const uint32_t big_base = out_counters[0];
    for (uint32_t e = tid; e < e_lim; e += 256u) {
        const uint32_t c = s_cnt[e];
        if (c == 0u) continue;
        const uint32_t p0 = s_off[e];
        uint32_t bi = s_boff[e];
        uint32_t si = s_soff[e];
        uint32_t pos = 0u;
        while (pos < c) {
            const uint32_t rem = c - pos;
            const uint32_t len = (rem >= 64u) ? 64u : rem;
            L33MoeTileDesc td{};
            td.local_expert = e;
            td.slot_start   = p0 + pos;
            td.m_len        = static_cast<uint16_t>(len);
            td.pad          = 0u;
            if (len <= 16u) {
                out_tiles[big_base + si++] = td;
            } else {
                out_tiles[bi++] = td;
            }
            pos += len;
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

static __device__ __forceinline__ uint32_t l33_pf_pack_bf16x2(float a, float b) {
    return l33_pack_bf16x2(__float2bfloat16_rn(a), __float2bfloat16_rn(b));
}

/* Pure-register 8-word selector (0 B local stack frame, compiles to SASS SEL!) */
static __device__ __forceinline__ uint32_t l33_pick8(
    uint32_t idx, uint4 v0, uint4 v1)
{
    const uint32_t lo = (idx & 2u) ? ((idx & 1u) ? v0.w : v0.z) : ((idx & 1u) ? v0.y : v0.x);
    const uint32_t hi = (idx & 2u) ? ((idx & 1u) ? v1.w : v1.z) : ((idx & 1u) ? v1.y : v1.x);
    return (idx & 4u) ? hi : lo;
}

static __device__ __forceinline__ uint32_t l33_pf_pack_h2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

/* Fused 1-Launch JANGT Prefill Gather + H128 + Pre-Scaled FP16 ([-64,+64]) + Exact Mu Bias!
 * Eliminates 40x redundant sA scaling & warp-shuffle mu reductions across every N-tile in GU!
 * Optional dual output (d_out_u != nullptr when !same_x_gu && !per_slot) reads x_in ONCE!
 * Grid: dim3(per_slot ? n_mk : M), Block: 128 (4 warps, 16 KiB SMEM, 4 CTAs/SM). Strict single-exit PDL. */
__global__ __launch_bounds__(128, 4)
void k_l33_moe_pf_gather_jangt_fp16_pdl(
    const float*    __restrict__ d_x_in,     /* [M, K] */
    const int32_t*  __restrict__ d_slot_tok, /* [total_loc] nullable when !per_slot */
    const uint16_t* __restrict__ d_slot_le,  /* [total_loc] nullable when !per_slot */
    const uint32_t* __restrict__ d_counters, /* [3] nullable when !per_slot */
    const float*    __restrict__ su_g,       /* [K] nullable */
    const float*    __restrict__ cs_g,       /* [E_loc, K] nullable */
    const int32_t*  __restrict__ ocol_g,     /* [E_loc, O_g] nullable */
    L33JangtParams  jp_g,
    uint16_t*       __restrict__ d_out_g,    /* [nr, K] FP16 */
    float*          __restrict__ d_sc_g,     /* [nr] */
    float*          __restrict__ d_mu_g,     /* [nr] */
    const float*    __restrict__ su_u,       /* [K] nullable (dual mode when d_out_u != nullptr) */
    L33JangtParams  jp_u,
    uint16_t*       __restrict__ d_out_u,    /* [M, K] FP16 nullable (only valid when !per_slot) */
    float*          __restrict__ d_sc_u,     /* [M] nullable */
    float*          __restrict__ d_mu_u,     /* [M] nullable */
    uint32_t M, uint32_t K, uint32_t O_g, uint32_t per_slot)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) float s_y[4096];
    __shared__ float s_red[4][2];
    __shared__ float s_inv_xs;

    const uint32_t ridx   = blockIdx.x;
    const uint32_t n_rows = per_slot ? d_counters[1] : M;
    if (ridx < n_rows && K > 0u && K <= 4096u && (K & 127u) == 0u) {
        const uint32_t tid  = threadIdx.x;
        const uint32_t warp = tid >> 5u;
        const uint32_t lane = tid & 31u;
        const uint32_t tok  = per_slot ? static_cast<uint32_t>(d_slot_tok[ridx]) : ridx;
        const float*   xm   = d_x_in + static_cast<size_t>(tok) * K;
        const uint32_t le   = per_slot ? static_cast<uint32_t>(d_slot_le[ridx]) : 0u;
        const float*   e_cs = (cs_g && per_slot) ? (cs_g + static_cast<size_t>(le) * K) : nullptr;
        const int32_t* e_oc = (ocol_g && O_g > 0u && per_slot) ? (ocol_g + static_cast<size_t>(le) * O_g) : nullptr;
        const bool     alg4 = ((reinterpret_cast<uintptr_t>(xm) & 15ULL) == 0ULL);

        auto run_one = [&](const float* su, const float* cs, const int32_t* oc, uint32_t O,
                           const L33JangtParams& jp, uint16_t* dst_fp16, float* dst_sc, float* dst_mu) {
            const float inv0  = jp.inv_sd0;
            const float inv1  = jp.inv_sd1;
            const float c_mu0 = -jp.mu0 * inv0;
            const float c_mu1 = -jp.mu1 * inv1;
            float lmax = 0.0f;
            float lmu  = 0.0f;

            if (oc != nullptr) {
                const uint32_t n4 = K >> 2u;
                for (uint32_t i4 = tid; i4 < n4; i4 += 128u) {
                    const uint32_t c = i4 << 2u;
                    *reinterpret_cast<float4*>(&s_y[c]) = alg4
                        ? __ldg(reinterpret_cast<const float4*>(xm + c))
                        : make_float4(xm[c], xm[c + 1u], xm[c + 2u], xm[c + 3u]);
                }
                __syncthreads();
                for (uint32_t o = tid; o < O; o += 128u) {
                    const int32_t col = __ldg(&oc[o]);
                    if (col >= 0 && static_cast<uint32_t>(col) < K) s_y[col] = 0.0f;
                }
                __syncthreads();
                for (uint32_t c_blk = warp * 128u; c_blk < K; c_blk += 512u) {
                    const uint32_t base = c_blk + (lane << 2u);
                    float4 xv = *reinterpret_cast<const float4*>(&s_y[base]);
                    if (su) {
                        const float4 sv = __ldg(reinterpret_cast<const float4*>(su + base));
                        xv.x *= sv.x; xv.y *= sv.y; xv.z *= sv.z; xv.w *= sv.w;
                    }
                    if (cs) {
                        const float4 cv = __ldg(reinterpret_cast<const float4*>(cs + base));
                        xv.x *= cv.x; xv.y *= cv.y; xv.z *= cv.z; xv.w *= cv.w;
                    }
                    float v0 = xv.x, v1 = xv.y, v2 = xv.z, v3 = xv.w;
                    l33_warp_fwht128(v0, v1, v2, v3, lane);
                    lmu = fmaf(c_mu0, v0 + v2, fmaf(c_mu1, v1 + v3, lmu));
                    const float y0 = v0 * inv0, y1 = v1 * inv1, y2 = v2 * inv0, y3 = v3 * inv1;
                    lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))));
                    *reinterpret_cast<float4*>(&s_y[base]) = make_float4(y0, y1, y2, y3);
                }
            } else {
                for (uint32_t c_blk = warp * 128u; c_blk < K; c_blk += 512u) {
                    const uint32_t base = c_blk + (lane << 2u);
                    float4 xv = alg4
                        ? __ldg(reinterpret_cast<const float4*>(xm + base))
                        : make_float4(xm[base], xm[base + 1u], xm[base + 2u], xm[base + 3u]);
                    if (su) {
                        const float4 sv = __ldg(reinterpret_cast<const float4*>(su + base));
                        xv.x *= sv.x; xv.y *= sv.y; xv.z *= sv.z; xv.w *= sv.w;
                    }
                    if (cs) {
                        const float4 cv = __ldg(reinterpret_cast<const float4*>(cs + base));
                        xv.x *= cv.x; xv.y *= cv.y; xv.z *= cv.z; xv.w *= cv.w;
                    }
                    float v0 = xv.x, v1 = xv.y, v2 = xv.z, v3 = xv.w;
                    l33_warp_fwht128(v0, v1, v2, v3, lane);
                    lmu = fmaf(c_mu0, v0 + v2, fmaf(c_mu1, v1 + v3, lmu));
                    const float y0 = v0 * inv0, y1 = v1 * inv1, y2 = v2 * inv0, y3 = v3 * inv1;
                    lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))));
                    *reinterpret_cast<float4*>(&s_y[base]) = make_float4(y0, y1, y2, y3);
                }
            }

            lmax = l33_warp_max(lmax);
            lmu  = l33_warp_sum(lmu);
            if (lane == 0u) {
                s_red[warp][0] = lmax;
                s_red[warp][1] = lmu;
            }
            __syncthreads();
            if (tid == 0u) {
                const float mx = fmaxf(fmaxf(s_red[0][0], s_red[1][0]), fmaxf(s_red[2][0], s_red[3][0]));
                const float tm = (s_red[0][1] + s_red[1][1]) + (s_red[2][1] + s_red[3][1]);
                const bool nz  = (mx > 1e-30f);
                dst_sc[ridx]   = nz ? (mx * (1.0f / 64.0f)) : 1.0f;
                dst_mu[ridx]   = tm;
                s_inv_xs       = nz ? (64.0f / mx) : 0.0f;
            }
            __syncthreads();

            const float inv_xs = s_inv_xs;
            const uint32_t n8  = K >> 3u;
            uint4* dst4 = reinterpret_cast<uint4*>(dst_fp16 + static_cast<size_t>(ridx) * K);
            for (uint32_t c8 = tid; c8 < n8; c8 += 128u) {
                const uint32_t c = c8 << 3u;
                const float4 a = *reinterpret_cast<const float4*>(&s_y[c]);
                const float4 b = *reinterpret_cast<const float4*>(&s_y[c + 4u]);
                uint4 out;
                out.x = l33_pf_pack_h2(a.x * inv_xs, a.y * inv_xs);
                out.y = l33_pf_pack_h2(a.z * inv_xs, a.w * inv_xs);
                out.z = l33_pf_pack_h2(b.x * inv_xs, b.y * inv_xs);
                out.w = l33_pf_pack_h2(b.z * inv_xs, b.w * inv_xs);
                dst4[c8] = out;
            }
        };

        run_one(su_g, e_cs, e_oc, O_g, jp_g, d_out_g, d_sc_g, d_mu_g);
        if (!per_slot && d_out_u != nullptr && d_out_u != d_out_g) {
            __syncthreads();
            run_one(su_u, nullptr, nullptr, 0u, jp_u, d_out_u, d_sc_u, d_mu_u);
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* Fused 1-Launch JANGT Down H128 + Pre-Scaled FP16 ([-64,+64]) + Exact Mu Bias on BF16 Activations!
 * Eliminates 32x redundant sA scaling & warp-shuffle mu reductions across every N-tile in Down!
 * Grid: dim3(n_mk), Block: 128 (4 warps, 16 KiB SMEM, 4 CTAs/SM). Strict single-exit PDL. */
__global__ __launch_bounds__(128, 4)
void k_l33_moe_pf_rot128_down_fp16_pdl(
    const __nv_bfloat16* __restrict__ d_in_bf16,  /* [total_loc, K] */
    const uint16_t*      __restrict__ d_slot_le,  /* [total_loc] */
    const uint32_t*      __restrict__ d_counters, /* [3] */
    const float*         __restrict__ su,         /* [K] nullable */
    const float*         __restrict__ cs,         /* [E_loc, K] nullable */
    const int32_t*       __restrict__ ocol,       /* [E_loc, O] nullable */
    L33JangtParams       jp,
    uint16_t*            __restrict__ d_out_fp16, /* [total_loc, K] FP16 */
    float*               __restrict__ d_out_sc,   /* [total_loc] */
    float*               __restrict__ d_out_mu,   /* [total_loc] */
    uint32_t K, uint32_t O)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) float s_y[4096];
    __shared__ float s_red[4][2];
    __shared__ float s_inv_xs;

    const uint32_t slot = blockIdx.x;
    if (slot < d_counters[1] && K > 0u && K <= 4096u && (K & 127u) == 0u) {
        const uint32_t tid   = threadIdx.x;
        const uint32_t warp  = tid >> 5u;
        const uint32_t lane  = tid & 31u;
        const uint32_t le    = static_cast<uint32_t>(d_slot_le[slot]);
        const __nv_bfloat16* xr = d_in_bf16 + static_cast<size_t>(slot) * K;
        const float*   e_cs  = cs ? (cs + static_cast<size_t>(le) * K) : nullptr;
        const int32_t* e_oc  = (ocol && O > 0u) ? (ocol + static_cast<size_t>(le) * O) : nullptr;
        const float    inv0  = jp.inv_sd0;
        const float    inv1  = jp.inv_sd1;
        const float    c_mu0 = -jp.mu0 * inv0;
        const float    c_mu1 = -jp.mu1 * inv1;
        float lmax = 0.0f;
        float lmu  = 0.0f;

        if (e_oc != nullptr) {
            const uint32_t n4 = K >> 2u;
            const uint2* x2 = reinterpret_cast<const uint2*>(xr);
            for (uint32_t i4 = tid; i4 < n4; i4 += 128u) {
                const uint2 v2 = __ldg(&x2[i4]);
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v2.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v2.y));
                *reinterpret_cast<float4*>(&s_y[i4 << 2u]) = make_float4(f0.x, f0.y, f1.x, f1.y);
            }
            __syncthreads();
            for (uint32_t o = tid; o < O; o += 128u) {
                const int32_t col = __ldg(&e_oc[o]);
                if (col >= 0 && static_cast<uint32_t>(col) < K) s_y[col] = 0.0f;
            }
            __syncthreads();
            for (uint32_t c_blk = warp * 128u; c_blk < K; c_blk += 512u) {
                const uint32_t base = c_blk + (lane << 2u);
                float4 xv = *reinterpret_cast<const float4*>(&s_y[base]);
                if (su) {
                    const float4 sv = __ldg(reinterpret_cast<const float4*>(su + base));
                    xv.x *= sv.x; xv.y *= sv.y; xv.z *= sv.z; xv.w *= sv.w;
                }
                if (e_cs) {
                    const float4 cv = __ldg(reinterpret_cast<const float4*>(e_cs + base));
                    xv.x *= cv.x; xv.y *= cv.y; xv.z *= cv.z; xv.w *= cv.w;
                }
                float v0 = xv.x, v1 = xv.y, v2 = xv.z, v3 = xv.w;
                l33_warp_fwht128(v0, v1, v2, v3, lane);
                lmu = fmaf(c_mu0, v0 + v2, fmaf(c_mu1, v1 + v3, lmu));
                const float y0 = v0 * inv0, y1 = v1 * inv1, y2 = v2 * inv0, y3 = v3 * inv1;
                lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))));
                *reinterpret_cast<float4*>(&s_y[base]) = make_float4(y0, y1, y2, y3);
            }
        } else {
            const uint2* x2 = reinterpret_cast<const uint2*>(xr);
            for (uint32_t c_blk = warp * 128u; c_blk < K; c_blk += 512u) {
                const uint32_t base = c_blk + (lane << 2u);
                const uint2 pk = __ldg(&x2[base >> 2u]);
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pk.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pk.y));
                float4 xv = make_float4(f0.x, f0.y, f1.x, f1.y);
                if (su) {
                    const float4 sv = __ldg(reinterpret_cast<const float4*>(su + base));
                    xv.x *= sv.x; xv.y *= sv.y; xv.z *= sv.z; xv.w *= sv.w;
                }
                if (e_cs) {
                    const float4 cv = __ldg(reinterpret_cast<const float4*>(e_cs + base));
                    xv.x *= cv.x; xv.y *= cv.y; xv.z *= cv.z; xv.w *= cv.w;
                }
                float v0 = xv.x, v1 = xv.y, v2 = xv.z, v3 = xv.w;
                l33_warp_fwht128(v0, v1, v2, v3, lane);
                lmu = fmaf(c_mu0, v0 + v2, fmaf(c_mu1, v1 + v3, lmu));
                const float y0 = v0 * inv0, y1 = v1 * inv1, y2 = v2 * inv0, y3 = v3 * inv1;
                lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))));
                *reinterpret_cast<float4*>(&s_y[base]) = make_float4(y0, y1, y2, y3);
            }
        }

        lmax = l33_warp_max(lmax);
        lmu  = l33_warp_sum(lmu);
        if (lane == 0u) {
            s_red[warp][0] = lmax;
            s_red[warp][1] = lmu;
        }
        __syncthreads();
        if (tid == 0u) {
            const float mx = fmaxf(fmaxf(s_red[0][0], s_red[1][0]), fmaxf(s_red[2][0], s_red[3][0]));
            const float tm = (s_red[0][1] + s_red[1][1]) + (s_red[2][1] + s_red[3][1]);
            const bool nz  = (mx > 1e-30f);
            d_out_sc[slot] = nz ? (mx * (1.0f / 64.0f)) : 1.0f;
            d_out_mu[slot] = tm;
            s_inv_xs       = nz ? (64.0f / mx) : 0.0f;
        }
        __syncthreads();

        const float inv_xs = s_inv_xs;
        const uint32_t n8  = K >> 3u;
        uint4* dst4 = reinterpret_cast<uint4*>(d_out_fp16 + static_cast<size_t>(slot) * K);
        for (uint32_t c8 = tid; c8 < n8; c8 += 128u) {
            const uint32_t c = c8 << 3u;
            const float4 a = *reinterpret_cast<const float4*>(&s_y[c]);
            const float4 b = *reinterpret_cast<const float4*>(&s_y[c + 4u]);
            uint4 out;
            out.x = l33_pf_pack_h2(a.x * inv_xs, a.y * inv_xs);
            out.y = l33_pf_pack_h2(a.z * inv_xs, a.w * inv_xs);
            out.z = l33_pf_pack_h2(b.x * inv_xs, b.y * inv_xs);
            out.w = l33_pf_pack_h2(b.z * inv_xs, b.w * inv_xs);
            dst4[c8] = out;
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* Pure-register, 0-stack, 0-F2F coalesced LDG.128 JANGT sB[64][136] cooperative native FP16x2 loader!
 * - Decodes raw codebook states directly into native packed FP16x2 in 3 integer instructions (3.6x less ALU than BF16!).
 * - Zero-overfetch warp-shuffle unrolled paths for ALL b2 in {2, 3, 4, 5} + general fallback!
 * - inv_sd0/inv_sd1/mu0/mu1 are pre-hoisted into pre-scaled FP16 sA + x_mu for ZERO K-loop overhead! */
template <uint32_t N_THREADS>
static __device__ __forceinline__ void l33_pf_load_sB_jangt_ldg128(
    uint16_t (&sB)[64][136],
    const L33MoeJangtProj& proj, uint32_t local_e, uint32_t bn_sub, uint32_t k0, uint32_t tid)
{
    constexpr uint32_t T_PER_ROW  = N_THREADS / 64u; /* 2 for BM16, 4 for BM64 */
    constexpr uint32_t COLS_PER_T = 128u / T_PER_ROW; /* 64 or 32 */
    constexpr uint32_t N_CHUNKS   = COLS_PER_T >> 5u; /* 2 for BM16, 1 for BM64 */
    const uint32_t r = tid / T_PER_ROW;
    const uint32_t q = tid % T_PER_ROW;
    const uint32_t col_start = k0 + q * COLS_PER_T;
    const uint32_t K = proj.K;

    const uint32_t W   = proj.W;
    const uint32_t b2  = proj.jp.b2;
    const uint32_t mul = proj.jp.mul;

    auto emit16_raw = [&](uint32_t bw, uint32_t off) {
        uint4 o0, o1;
        o0.x = l33_jangt_state12_to_h2_u32(bw,        mul);
        o0.y = l33_jangt_state12_to_h2_u32(bw >>  2u, mul);
        o0.z = l33_jangt_state12_to_h2_u32(bw >>  6u, mul);
        o0.w = l33_jangt_state12_to_h2_u32(bw >>  8u, mul);
        o1.x = l33_jangt_state12_to_h2_u32(bw >> 12u, mul);
        o1.y = l33_jangt_state12_to_h2_u32(bw >> 14u, mul);
        o1.z = l33_jangt_state12_to_h2_u32(bw >> 18u, mul);
        o1.w = l33_jangt_state12_to_h2_u32(bw >> 20u, mul);
        *reinterpret_cast<uint4*>(&sB[r][off + 0u]) = o0;
        *reinterpret_cast<uint4*>(&sB[r][off + 8u]) = o1;
    };
    auto emit32_b2_raw = [&](uint32_t w_lo, uint32_t w_hi, uint32_t off) {
        const uint32_t hi = __funnelshift_r(w_lo, w_hi, 16u);
        uint4 o0, o1, o2, o3;
        o0.x = l33_jangt_state12_to_h2_u32(w_lo,        mul);
        o0.y = l33_jangt_state12_to_h2_u32(w_lo >>  2u, mul);
        o0.z = l33_jangt_state12_to_h2_u32(w_lo >>  4u, mul);
        o0.w = l33_jangt_state12_to_h2_u32(w_lo >>  6u, mul);
        o1.x = l33_jangt_state12_to_h2_u32(w_lo >>  8u, mul);
        o1.y = l33_jangt_state12_to_h2_u32(w_lo >> 10u, mul);
        o1.z = l33_jangt_state12_to_h2_u32(w_lo >> 12u, mul);
        o1.w = l33_jangt_state12_to_h2_u32(w_lo >> 14u, mul);
        o2.x = l33_jangt_state12_to_h2_u32(hi,          mul);
        o2.y = l33_jangt_state12_to_h2_u32(hi   >>  2u, mul);
        o2.z = l33_jangt_state12_to_h2_u32(hi   >>  4u, mul);
        o2.w = l33_jangt_state12_to_h2_u32(hi   >>  6u, mul);
        o3.x = l33_jangt_state12_to_h2_u32(hi   >>  8u, mul);
        o3.y = l33_jangt_state12_to_h2_u32(hi   >> 10u, mul);
        o3.z = l33_jangt_state12_to_h2_u32(hi   >> 12u, mul);
        o3.w = l33_jangt_state12_to_h2_u32(hi   >> 14u, mul);
        *reinterpret_cast<uint4*>(&sB[r][off +  0u]) = o0;
        *reinterpret_cast<uint4*>(&sB[r][off +  8u]) = o1;
        *reinterpret_cast<uint4*>(&sB[r][off + 16u]) = o2;
        *reinterpret_cast<uint4*>(&sB[r][off + 24u]) = o3;
    };
    auto emit16_b4_raw = [&](uint32_t w_lo, uint32_t w_hi, uint32_t off) {
        const uint32_t hi = __funnelshift_r(w_lo, w_hi, 16u);
        uint4 o0, o1;
        o0.x = l33_jangt_state12_to_h2_u32(w_lo,        mul);
        o0.y = l33_jangt_state12_to_h2_u32(w_lo >>  4u, mul);
        o0.z = l33_jangt_state12_to_h2_u32(w_lo >>  8u, mul);
        o0.w = l33_jangt_state12_to_h2_u32(w_lo >> 12u, mul);
        o1.x = l33_jangt_state12_to_h2_u32(hi,          mul);
        o1.y = l33_jangt_state12_to_h2_u32(hi   >>  4u, mul);
        o1.z = l33_jangt_state12_to_h2_u32(hi   >>  8u, mul);
        o1.w = l33_jangt_state12_to_h2_u32(hi   >> 12u, mul);
        *reinterpret_cast<uint4*>(&sB[r][off + 0u]) = o0;
        *reinterpret_cast<uint4*>(&sB[r][off + 8u]) = o1;
    };
    auto emit8_b5_raw = [&](uint32_t bw, uint32_t off) {
        uint4 o0;
        o0.x = l33_jangt_state12_to_h2_u32(bw,        mul);
        o0.y = l33_jangt_state12_to_h2_u32(bw >>  4u, mul);
        o0.z = l33_jangt_state12_to_h2_u32(bw >> 10u, mul);
        o0.w = l33_jangt_state12_to_h2_u32(bw >> 14u, mul);
        *reinterpret_cast<uint4*>(&sB[r][off]) = o0;
    };

    /* Ultra-fast ZERO-OVERFETCH warp-shuffle paths for b2 in {2, 3, 4, 5}!
     * All run before any per-row early exit so all 32 lanes converge for 0xFFFFFFFFu warp shuffles even on odd N! */
    if (b2 == 2u && (k0 + 128u <= K)) {
        /* 1.0 bpw (56/68 GU + 31/68 Down layers): 128 weights = 4 uint32 (1 uint4) + 1 lookahead word! */
        const uint32_t ws_row = (k0 >> 7u) * 4u;
        const bool row_ok     = (bn_sub + r < proj.N);
        const size_t erow_s   = row_ok ? (static_cast<size_t>(local_e) * proj.stride_n + proj.row_offset + (bn_sub + r)) : 0ULL;
        const uint32_t* wrs   = proj.d_w + erow_s * W;
        const bool alg_s      = ((reinterpret_cast<uintptr_t>(wrs) & 15ULL) == 0ULL);

        if constexpr (COLS_PER_T == 64u) {
            uint4 v_my = make_uint4(0u, 0u, 0u, 0u);
            uint32_t w4_my = 0u;
            if (row_ok) {
                if (q == 0u) {
                    if (alg_s && (ws_row + 3u < W)) {
                        v_my = l33_ld_stream_u4(wrs + ws_row);
                    } else {
                        v_my.x = (ws_row + 0u < W) ? l33_ld_stream_u32(wrs + ws_row + 0u) : 0u;
                        v_my.y = (ws_row + 1u < W) ? l33_ld_stream_u32(wrs + ws_row + 1u) : 0u;
                        v_my.z = (ws_row + 2u < W) ? l33_ld_stream_u32(wrs + ws_row + 2u) : 0u;
                        v_my.w = (ws_row + 3u < W) ? l33_ld_stream_u32(wrs + ws_row + 3u) : 0u;
                    }
                } else {
                    w4_my = (ws_row + 4u < W) ? l33_ld_stream_u32(wrs + ws_row + 4u) : 0u;
                }
            }
            const uint32_t vz = __shfl_xor_sync(0xFFFFFFFFu, v_my.z, 1);
            const uint32_t vw = __shfl_xor_sync(0xFFFFFFFFu, v_my.w, 1);
            if (!row_ok) {
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    *reinterpret_cast<uint4*>(&sB[r][q * 64u + j * 8u]) = make_uint4(0u, 0u, 0u, 0u);
                }
                return;
            }
            if (q == 0u) {
                emit32_b2_raw(v_my.x, v_my.y,  0u);
                emit32_b2_raw(v_my.y, v_my.z, 32u);
            } else {
                emit32_b2_raw(vz, vw,     64u);
                emit32_b2_raw(vw, w4_my,  96u);
            }
            return;
        } else {
            uint4 v_my = make_uint4(0u, 0u, 0u, 0u);
            uint32_t w4_my = 0u;
            if (row_ok) {
                if (q == 0u) {
                    if (alg_s && (ws_row + 3u < W)) {
                        v_my = l33_ld_stream_u4(wrs + ws_row);
                    } else {
                        v_my.x = (ws_row + 0u < W) ? l33_ld_stream_u32(wrs + ws_row + 0u) : 0u;
                        v_my.y = (ws_row + 1u < W) ? l33_ld_stream_u32(wrs + ws_row + 1u) : 0u;
                        v_my.z = (ws_row + 2u < W) ? l33_ld_stream_u32(wrs + ws_row + 2u) : 0u;
                        v_my.w = (ws_row + 3u < W) ? l33_ld_stream_u32(wrs + ws_row + 3u) : 0u;
                    }
                } else if (q == 3u) {
                    w4_my = (ws_row + 4u < W) ? l33_ld_stream_u32(wrs + ws_row + 4u) : 0u;
                }
            }
            const uint32_t base_lane = (tid & 31u) & ~3u;
            const uint32_t w0 = __shfl_sync(0xFFFFFFFFu, v_my.x, base_lane);
            const uint32_t w1 = __shfl_sync(0xFFFFFFFFu, v_my.y, base_lane);
            const uint32_t w2 = __shfl_sync(0xFFFFFFFFu, v_my.z, base_lane);
            const uint32_t w3 = __shfl_sync(0xFFFFFFFFu, v_my.w, base_lane);
            if (!row_ok) {
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    *reinterpret_cast<uint4*>(&sB[r][q * 32u + j * 8u]) = make_uint4(0u, 0u, 0u, 0u);
                }
                return;
            }
            const uint32_t wl = (q == 0u) ? w0 : ((q == 1u) ? w1 : ((q == 2u) ? w2 : w3));
            const uint32_t wh = (q == 0u) ? w1 : ((q == 1u) ? w2 : ((q == 2u) ? w3 : w4_my));
            emit32_b2_raw(wl, wh, q * 32u);
            return;
        }
    }

    if (b2 == 4u && (k0 + 128u <= K)) {
        /* 2.0 bpw (1/68 GU + 16/68 Down layers): 128 weights = 8 uint32 (2 uint4) + 1 lookahead word! */
        const uint32_t ws_row = (k0 >> 7u) * 8u;
        const bool row_ok     = (bn_sub + r < proj.N);
        const size_t erow_s   = row_ok ? (static_cast<size_t>(local_e) * proj.stride_n + proj.row_offset + (bn_sub + r)) : 0ULL;
        const uint32_t* wrs   = proj.d_w + erow_s * W;
        const bool alg_s      = ((reinterpret_cast<uintptr_t>(wrs) & 15ULL) == 0ULL);

        if constexpr (COLS_PER_T == 64u) {
            uint4 v_my = make_uint4(0u, 0u, 0u, 0u);
            uint32_t w8_my = 0u;
            if (row_ok) {
                const uint32_t my_w = ws_row + (q << 2u);
                if (alg_s && (my_w + 3u < W)) {
                    v_my = l33_ld_stream_u4(wrs + my_w);
                } else {
                    v_my.x = (my_w + 0u < W) ? l33_ld_stream_u32(wrs + my_w + 0u) : 0u;
                    v_my.y = (my_w + 1u < W) ? l33_ld_stream_u32(wrs + my_w + 1u) : 0u;
                    v_my.z = (my_w + 2u < W) ? l33_ld_stream_u32(wrs + my_w + 2u) : 0u;
                    v_my.w = (my_w + 3u < W) ? l33_ld_stream_u32(wrs + my_w + 3u) : 0u;
                }
                if (q == 1u && (ws_row + 8u < W)) w8_my = l33_ld_stream_u32(wrs + ws_row + 8u);
            }
            const uint32_t peer_x = __shfl_xor_sync(0xFFFFFFFFu, v_my.x, 1);
            if (!row_ok) {
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    *reinterpret_cast<uint4*>(&sB[r][q * 64u + j * 8u]) = make_uint4(0u, 0u, 0u, 0u);
                }
                return;
            }
            const uint32_t w_next = (q == 0u) ? peer_x : w8_my;
            const uint32_t sb_base = q * 64u;
            emit16_b4_raw(v_my.x, v_my.y, sb_base +  0u);
            emit16_b4_raw(v_my.y, v_my.z, sb_base + 16u);
            emit16_b4_raw(v_my.z, v_my.w, sb_base + 32u);
            emit16_b4_raw(v_my.w, w_next, sb_base + 48u);
            return;
        } else {
            uint4 v_my = make_uint4(0u, 0u, 0u, 0u);
            uint32_t w8_my = 0u;
            if (row_ok) {
                if (q < 2u) {
                    const uint32_t my_w = ws_row + (q << 2u);
                    if (alg_s && (my_w + 3u < W)) {
                        v_my = l33_ld_stream_u4(wrs + my_w);
                    } else {
                        v_my.x = (my_w + 0u < W) ? l33_ld_stream_u32(wrs + my_w + 0u) : 0u;
                        v_my.y = (my_w + 1u < W) ? l33_ld_stream_u32(wrs + my_w + 1u) : 0u;
                        v_my.z = (my_w + 2u < W) ? l33_ld_stream_u32(wrs + my_w + 2u) : 0u;
                        v_my.w = (my_w + 3u < W) ? l33_ld_stream_u32(wrs + my_w + 3u) : 0u;
                    }
                } else if (q == 3u && (ws_row + 8u < W)) {
                    w8_my = l33_ld_stream_u32(wrs + ws_row + 8u);
                }
            }
            const uint32_t base_lane = (tid & 31u) & ~3u;
            uint4 v0, v1;
            v0.x = __shfl_sync(0xFFFFFFFFu, v_my.x, base_lane + 0u);
            v0.y = __shfl_sync(0xFFFFFFFFu, v_my.y, base_lane + 0u);
            v0.z = __shfl_sync(0xFFFFFFFFu, v_my.z, base_lane + 0u);
            v0.w = __shfl_sync(0xFFFFFFFFu, v_my.w, base_lane + 0u);
            v1.x = __shfl_sync(0xFFFFFFFFu, v_my.x, base_lane + 1u);
            v1.y = __shfl_sync(0xFFFFFFFFu, v_my.y, base_lane + 1u);
            v1.z = __shfl_sync(0xFFFFFFFFu, v_my.z, base_lane + 1u);
            v1.w = __shfl_sync(0xFFFFFFFFu, v_my.w, base_lane + 1u);
            if (!row_ok) {
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    *reinterpret_cast<uint4*>(&sB[r][q * 32u + j * 8u]) = make_uint4(0u, 0u, 0u, 0u);
                }
                return;
            }
            const uint32_t sb_base = q * 32u;
            if (q == 0u)      { emit16_b4_raw(v0.x, v0.y, sb_base); emit16_b4_raw(v0.y, v0.z,  sb_base + 16u); }
            else if (q == 1u) { emit16_b4_raw(v0.z, v0.w, sb_base); emit16_b4_raw(v0.w, v1.x,  sb_base + 16u); }
            else if (q == 2u) { emit16_b4_raw(v1.x, v1.y, sb_base); emit16_b4_raw(v1.y, v1.z,  sb_base + 16u); }
            else              { emit16_b4_raw(v1.z, v1.w, sb_base); emit16_b4_raw(v1.w, w8_my, sb_base + 16u); }
            return;
        }
    }

    if (b2 == 5u && (k0 + 128u <= K)) {
        /* 2.5 bpw (5/68 Down layers): 128 weights = 10 uint32 + 1 lookahead word (periodic every 5 words = 64 weights)! */
        const uint32_t ws_row = (k0 >> 7u) * 10u;
        const uint32_t ws_al  = ws_row & ~3u;
        const bool odd_k      = ((ws_row & 2u) != 0u);
        const bool row_ok     = (bn_sub + r < proj.N);
        const size_t erow_s   = row_ok ? (static_cast<size_t>(local_e) * proj.stride_n + proj.row_offset + (bn_sub + r)) : 0ULL;
        const uint32_t* wrs   = proj.d_w + erow_s * W;
        const bool alg_s      = ((reinterpret_cast<uintptr_t>(wrs) & 15ULL) == 0ULL);

        auto ld_u4 = [&](uint32_t off) -> uint4 {
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (!row_ok) return v;
            if (alg_s && (off + 3u < W)) return l33_ld_stream_u4(wrs + off);
            v.x = (off + 0u < W) ? l33_ld_stream_u32(wrs + off + 0u) : 0u;
            v.y = (off + 1u < W) ? l33_ld_stream_u32(wrs + off + 1u) : 0u;
            v.z = (off + 2u < W) ? l33_ld_stream_u32(wrs + off + 2u) : 0u;
            v.w = (off + 3u < W) ? l33_ld_stream_u32(wrs + off + 3u) : 0u;
            return v;
        };

        if constexpr (COLS_PER_T == 64u) {
            const uint4 va = ld_u4(ws_al + (q << 2u));
            const uint4 vb = (q == 0u) ? ld_u4(ws_al + 8u) : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t w12 = (row_ok && odd_k && q == 1u && (ws_al + 12u < W)) ? l33_ld_stream_u32(wrs + ws_al + 12u) : 0u;
            uint4 va_p, vb_p;
            va_p.x = __shfl_xor_sync(0xFFFFFFFFu, va.x, 1);
            va_p.y = __shfl_xor_sync(0xFFFFFFFFu, va.y, 1);
            va_p.z = __shfl_xor_sync(0xFFFFFFFFu, va.z, 1);
            va_p.w = __shfl_xor_sync(0xFFFFFFFFu, va.w, 1);
            vb_p.x = __shfl_xor_sync(0xFFFFFFFFu, vb.x, 1);
            vb_p.y = __shfl_xor_sync(0xFFFFFFFFu, vb.y, 1);
            vb_p.z = __shfl_xor_sync(0xFFFFFFFFu, vb.z, 1);
            vb_p.w = __shfl_xor_sync(0xFFFFFFFFu, vb.w, 1);
            if (!row_ok) {
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    *reinterpret_cast<uint4*>(&sB[r][q * 64u + j * 8u]) = make_uint4(0u, 0u, 0u, 0u);
                }
                return;
            }
            const uint4 v0 = (q == 0u) ? va   : va_p;
            const uint4 v1 = (q == 0u) ? va_p : va;
            const uint4 v2 = (q == 0u) ? vb   : vb_p;
            uint32_t a0, a1, a2, a3, a4, a5;
            if (!odd_k) {
                if (q == 0u) { a0 = v0.x; a1 = v0.y; a2 = v0.z; a3 = v0.w; a4 = v1.x; a5 = v1.y; }
                else         { a0 = v1.y; a1 = v1.z; a2 = v1.w; a3 = v2.x; a4 = v2.y; a5 = v2.z; }
            } else {
                if (q == 0u) { a0 = v0.z; a1 = v0.w; a2 = v1.x; a3 = v1.y; a4 = v1.z; a5 = v1.w; }
                else         { a0 = v1.w; a1 = v2.x; a2 = v2.y; a3 = v2.z; a4 = v2.w; a5 = w12;  }
            }
            const uint32_t sb_base = q * 64u;
            emit8_b5_raw(a0,                           sb_base +  0u);
            emit8_b5_raw(__funnelshift_r(a0, a1, 20u), sb_base +  8u);
            emit8_b5_raw(__funnelshift_r(a1, a2,  8u), sb_base + 16u);
            emit8_b5_raw(__funnelshift_r(a1, a2, 28u), sb_base + 24u);
            emit8_b5_raw(__funnelshift_r(a2, a3, 16u), sb_base + 32u);
            emit8_b5_raw(__funnelshift_r(a3, a4,  4u), sb_base + 40u);
            emit8_b5_raw(__funnelshift_r(a3, a4, 24u), sb_base + 48u);
            emit8_b5_raw(__funnelshift_r(a4, a5, 12u), sb_base + 56u);
            return;
        } else {
            const uint4 v_my = (q < 3u) ? ld_u4(ws_al + (q << 2u)) : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t w12 = (row_ok && odd_k && q == 3u && (ws_al + 12u < W)) ? l33_ld_stream_u32(wrs + ws_al + 12u) : 0u;
            const uint32_t base_lane = (tid & 31u) & ~3u;
            uint4 v0, v1, v2;
            v0.x = __shfl_sync(0xFFFFFFFFu, v_my.x, base_lane + 0u);
            v0.y = __shfl_sync(0xFFFFFFFFu, v_my.y, base_lane + 0u);
            v0.z = __shfl_sync(0xFFFFFFFFu, v_my.z, base_lane + 0u);
            v0.w = __shfl_sync(0xFFFFFFFFu, v_my.w, base_lane + 0u);
            v1.x = __shfl_sync(0xFFFFFFFFu, v_my.x, base_lane + 1u);
            v1.y = __shfl_sync(0xFFFFFFFFu, v_my.y, base_lane + 1u);
            v1.z = __shfl_sync(0xFFFFFFFFu, v_my.z, base_lane + 1u);
            v1.w = __shfl_sync(0xFFFFFFFFu, v_my.w, base_lane + 1u);
            v2.x = __shfl_sync(0xFFFFFFFFu, v_my.x, base_lane + 2u);
            v2.y = __shfl_sync(0xFFFFFFFFu, v_my.y, base_lane + 2u);
            v2.z = __shfl_sync(0xFFFFFFFFu, v_my.z, base_lane + 2u);
            v2.w = __shfl_sync(0xFFFFFFFFu, v_my.w, base_lane + 2u);
            if (!row_ok) {
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    *reinterpret_cast<uint4*>(&sB[r][q * 32u + j * 8u]) = make_uint4(0u, 0u, 0u, 0u);
                }
                return;
            }
            uint32_t a0, a1, a2, a3, a4, a5;
            if (!odd_k) {
                if (q < 2u) { a0 = v0.x; a1 = v0.y; a2 = v0.z; a3 = v0.w; a4 = v1.x; a5 = v1.y; }
                else        { a0 = v1.y; a1 = v1.z; a2 = v1.w; a3 = v2.x; a4 = v2.y; a5 = v2.z; }
            } else {
                if (q < 2u) { a0 = v0.z; a1 = v0.w; a2 = v1.x; a3 = v1.y; a4 = v1.z; a5 = v1.w; }
                else        { a0 = v1.w; a1 = v2.x; a2 = v2.y; a3 = v2.z; a4 = v2.w; a5 = w12;  }
            }
            const uint32_t sb_base = q * 32u;
            if ((q & 1u) == 0u) {
                emit8_b5_raw(a0,                           sb_base +  0u);
                emit8_b5_raw(__funnelshift_r(a0, a1, 20u), sb_base +  8u);
                emit8_b5_raw(__funnelshift_r(a1, a2,  8u), sb_base + 16u);
                emit8_b5_raw(__funnelshift_r(a1, a2, 28u), sb_base + 24u);
            } else {
                emit8_b5_raw(__funnelshift_r(a2, a3, 16u), sb_base +  0u);
                emit8_b5_raw(__funnelshift_r(a3, a4,  4u), sb_base +  8u);
                emit8_b5_raw(__funnelshift_r(a3, a4, 24u), sb_base + 16u);
                emit8_b5_raw(__funnelshift_r(a4, a5, 12u), sb_base + 24u);
            }
            return;
        }
    }

    /* Ultra-fast b2==3 (JANGT1.5) ZERO-OVERFETCH warp-shuffle periodic 24-bit unrolled path!
     * Runs before any per-row early exit so ALL 32 lanes converge for 0xFFFFFFFFu warp shuffles even on odd N! */
    if (b2 == 3u && (k0 + 128u <= K)) {
        const uint32_t ws_row = (k0 >> 7u) * 6u; /* 0, 6, 12, 18... */
        const uint32_t ws_al  = ws_row & ~3u;    /* 0, 4, 12, 16... */
        const bool odd_k      = ((ws_row & 2u) != 0u);
        const bool row_ok     = (bn_sub + r < proj.N);

        if constexpr (COLS_PER_T == 64u) {
            const size_t erow_s = row_ok ? (static_cast<size_t>(local_e) * proj.stride_n + proj.row_offset + (bn_sub + r)) : 0ULL;
            const uint32_t* wrs = proj.d_w + erow_s * W;
            const bool alg_s    = ((reinterpret_cast<uintptr_t>(wrs) & 15ULL) == 0ULL);
            const uint32_t my_w = ws_al + (q << 2u);
            uint4 v_my = make_uint4(0u, 0u, 0u, 0u);
            uint32_t w8 = 0u;
            if (row_ok) {
                if (alg_s && (my_w + 3u < W)) {
                    v_my = l33_ld_stream_u4(wrs + my_w);
                } else {
                    v_my.x = (my_w + 0u < W) ? l33_ld_stream_u32(wrs + my_w + 0u) : 0u;
                    v_my.y = (my_w + 1u < W) ? l33_ld_stream_u32(wrs + my_w + 1u) : 0u;
                    v_my.z = (my_w + 2u < W) ? l33_ld_stream_u32(wrs + my_w + 2u) : 0u;
                    v_my.w = (my_w + 3u < W) ? l33_ld_stream_u32(wrs + my_w + 3u) : 0u;
                }
                if (odd_k && q == 1u && (ws_al + 8u < W)) {
                    w8 = l33_ld_stream_u32(wrs + ws_al + 8u);
                }
            }
            uint4 v_peer;
            v_peer.x = __shfl_xor_sync(0xFFFFFFFFu, v_my.x, 1);
            v_peer.y = __shfl_xor_sync(0xFFFFFFFFu, v_my.y, 1);
            v_peer.z = __shfl_xor_sync(0xFFFFFFFFu, v_my.z, 1);
            v_peer.w = __shfl_xor_sync(0xFFFFFFFFu, v_my.w, 1);
            if (!row_ok) {
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    *reinterpret_cast<uint4*>(&sB[r][q * 64u + j * 8u]) = make_uint4(0u, 0u, 0u, 0u);
                }
                return;
            }
            const uint4 v0 = (q == 0u) ? v_my : v_peer;
            const uint4 v1 = (q == 0u) ? v_peer : v_my;
            uint32_t u0, u1, u2, u3;
            if (!odd_k) {
                if (q == 0u) { u0 = v0.x; u1 = v0.y; u2 = v0.z; u3 = v0.w; }
                else         { u0 = v0.w; u1 = v1.x; u2 = v1.y; u3 = v1.z; }
            } else {
                if (q == 0u) { u0 = v0.z; u1 = v0.w; u2 = v1.x; u3 = v1.y; }
                else         { u0 = v1.y; u1 = v1.z; u2 = v1.w; u3 = w8;   }
            }
            const uint32_t sb_base = q * 64u;
            emit16_raw(u0,                           sb_base +  0u);
            emit16_raw(__funnelshift_r(u0, u1, 24u), sb_base + 16u);
            emit16_raw(__funnelshift_r(u1, u2, 16u), sb_base + 32u);
            emit16_raw(__funnelshift_r(u2, u3,  8u), sb_base + 48u);
            return;
        } else {
            /* BM64 (N_THREADS==256, q in {0..3}, 4 threads/row): q=0 loads v0, q=1 loads v1, q=3 loads w8, broadcast via 4-lane shfl! */
            const size_t erow_s = row_ok ? (static_cast<size_t>(local_e) * proj.stride_n + proj.row_offset + (bn_sub + r)) : 0ULL;
            const uint32_t* wrs = proj.d_w + erow_s * W;
            const bool alg_s    = ((reinterpret_cast<uintptr_t>(wrs) & 15ULL) == 0ULL);
            uint4 v_my = make_uint4(0u, 0u, 0u, 0u);
            if (row_ok && q < 2u) {
                const uint32_t my_w = ws_al + (q << 2u);
                if (alg_s && (my_w + 3u < W)) {
                    v_my = l33_ld_stream_u4(wrs + my_w);
                } else {
                    v_my.x = (my_w + 0u < W) ? l33_ld_stream_u32(wrs + my_w + 0u) : 0u;
                    v_my.y = (my_w + 1u < W) ? l33_ld_stream_u32(wrs + my_w + 1u) : 0u;
                    v_my.z = (my_w + 2u < W) ? l33_ld_stream_u32(wrs + my_w + 2u) : 0u;
                    v_my.w = (my_w + 3u < W) ? l33_ld_stream_u32(wrs + my_w + 3u) : 0u;
                }
            }
            const uint32_t w8 = (row_ok && odd_k && q == 3u && (ws_al + 8u < W)) ? l33_ld_stream_u32(wrs + ws_al + 8u) : 0u;
            const uint32_t base_lane = (tid & 31u) & ~3u;
            uint4 v0, v1;
            v0.x = __shfl_sync(0xFFFFFFFFu, v_my.x, base_lane + 0u);
            v0.y = __shfl_sync(0xFFFFFFFFu, v_my.y, base_lane + 0u);
            v0.z = __shfl_sync(0xFFFFFFFFu, v_my.z, base_lane + 0u);
            v0.w = __shfl_sync(0xFFFFFFFFu, v_my.w, base_lane + 0u);
            v1.x = __shfl_sync(0xFFFFFFFFu, v_my.x, base_lane + 1u);
            v1.y = __shfl_sync(0xFFFFFFFFu, v_my.y, base_lane + 1u);
            v1.z = __shfl_sync(0xFFFFFFFFu, v_my.z, base_lane + 1u);
            v1.w = __shfl_sync(0xFFFFFFFFu, v_my.w, base_lane + 1u);
            if (!row_ok) {
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    *reinterpret_cast<uint4*>(&sB[r][q * 32u + j * 8u]) = make_uint4(0u, 0u, 0u, 0u);
                }
                return;
            }
            const uint32_t sb_base = q * 32u;
            if (!odd_k) {
                if (q == 0u)      { emit16_raw(v0.x, sb_base); emit16_raw(__funnelshift_r(v0.x, v0.y, 24u), sb_base + 16u); }
                else if (q == 1u) { emit16_raw(__funnelshift_r(v0.y, v0.z, 16u), sb_base); emit16_raw(__funnelshift_r(v0.z, v0.w, 8u), sb_base + 16u); }
                else if (q == 2u) { emit16_raw(v0.w, sb_base); emit16_raw(__funnelshift_r(v0.w, v1.x, 24u), sb_base + 16u); }
                else              { emit16_raw(__funnelshift_r(v1.x, v1.y, 16u), sb_base); emit16_raw(__funnelshift_r(v1.y, v1.z, 8u), sb_base + 16u); }
            } else {
                if (q == 0u)      { emit16_raw(v0.z, sb_base); emit16_raw(__funnelshift_r(v0.z, v0.w, 24u), sb_base + 16u); }
                else if (q == 1u) { emit16_raw(__funnelshift_r(v0.w, v1.x, 16u), sb_base); emit16_raw(__funnelshift_r(v1.x, v1.y, 8u), sb_base + 16u); }
                else if (q == 2u) { emit16_raw(v1.y, sb_base); emit16_raw(__funnelshift_r(v1.y, v1.z, 24u), sb_base + 16u); }
                else              { emit16_raw(__funnelshift_r(v1.z, v1.w, 16u), sb_base); emit16_raw(__funnelshift_r(v1.w, w8, 8u), sb_base + 16u); }
            }
            return;
        }
    }

    if (bn_sub + r >= proj.N || col_start >= K) {
#pragma unroll
        for (uint32_t j = 0u; j < (COLS_PER_T >> 3u); ++j) {
            *reinterpret_cast<uint4*>(&sB[r][q * COLS_PER_T + j * 8u]) = make_uint4(0u, 0u, 0u, 0u);
        }
        return;
    }

    const size_t erow  = static_cast<size_t>(local_e) * proj.stride_n + proj.row_offset + (bn_sub + r);
    const uint32_t* wr = proj.d_w + erow * W;
    const bool alg4    = ((reinterpret_cast<uintptr_t>(wr) & 15ULL) == 0ULL);

#pragma unroll
    for (uint32_t ch = 0u; ch < N_CHUNKS; ++ch) {
        const uint32_t col_base = col_start + (ch << 5u);
        const uint32_t sb_off   = q * COLS_PER_T + (ch << 5u);
        if (col_base >= K) {
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                *reinterpret_cast<uint4*>(&sB[r][sb_off + (j << 3u)]) = make_uint4(0u, 0u, 0u, 0u);
            }
            continue;
        }
        const uint32_t bit0  = (col_base >> 1u) * b2;
        const uint32_t ws    = bit0 >> 5u;
        const uint32_t ws_al = ws & ~3u;
        const uint32_t rel0  = ((ws - ws_al) << 5u) + (bit0 & 31u);
        const uint32_t need  = ((rel0 + 16u * b2 + 12u) >> 5u) + 1u;

        uint4 v0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 v1 = make_uint4(0u, 0u, 0u, 0u);
        if (alg4 && (ws_al + 3u < W)) {
            v0 = l33_ld_stream_u4(wr + ws_al);
            if (need > 4u) {
                if (ws_al + 7u < W) {
                    v1 = l33_ld_stream_u4(wr + ws_al + 4u);
                } else {
                    v1.x = (ws_al + 4u < W) ? l33_ld_stream_u32(wr + ws_al + 4u) : 0u;
                    v1.y = (ws_al + 5u < W) ? l33_ld_stream_u32(wr + ws_al + 5u) : 0u;
                    v1.z = (ws_al + 6u < W) ? l33_ld_stream_u32(wr + ws_al + 6u) : 0u;
                    v1.w = (ws_al + 7u < W) ? l33_ld_stream_u32(wr + ws_al + 7u) : 0u;
                }
            }
        } else {
            v0.x = (ws_al + 0u < W) ? l33_ld_stream_u32(wr + ws_al + 0u) : 0u;
            v0.y = (ws_al + 1u < W) ? l33_ld_stream_u32(wr + ws_al + 1u) : 0u;
            v0.z = (ws_al + 2u < W) ? l33_ld_stream_u32(wr + ws_al + 2u) : 0u;
            v0.w = (ws_al + 3u < W) ? l33_ld_stream_u32(wr + ws_al + 3u) : 0u;
            if (need > 4u) {
                v1.x = (ws_al + 4u < W) ? l33_ld_stream_u32(wr + ws_al + 4u) : 0u;
                v1.y = (ws_al + 5u < W) ? l33_ld_stream_u32(wr + ws_al + 5u) : 0u;
                v1.z = (ws_al + 6u < W) ? l33_ld_stream_u32(wr + ws_al + 6u) : 0u;
                v1.w = (ws_al + 7u < W) ? l33_ld_stream_u32(wr + ws_al + 7u) : 0u;
            }
        }

        auto dec_pair = [&](uint32_t p) -> uint32_t {
            const uint32_t c = col_base + (p << 1u);
            if (c >= K) return 0u;
            const uint32_t rel = rel0 + p * b2 - ((b2 & 1u) * (p & 1u));
            const uint32_t idx = rel >> 5u;
            const uint32_t sh  = rel & 31u;
            const uint32_t wl  = l33_pick8(idx, v0, v1);
            const uint32_t wh  = l33_pick8(idx + 1u, v0, v1);
            const uint32_t st  = __funnelshift_r(wl, wh, sh);
            uint32_t rbits = l33_jangt_state12_to_h2_u32(st, mul);
            if (c + 1u >= K) rbits &= 0xFFFFu;
            return rbits;
        };

#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            uint4 out;
            out.x = dec_pair(j * 4u + 0u);
            out.y = dec_pair(j * 4u + 1u);
            out.z = dec_pair(j * 4u + 2u);
            out.w = dec_pair(j * 4u + 3u);
            *reinterpret_cast<uint4*>(&sB[r][sb_off + (j << 3u)]) = out;
        }
    }
}

/* Lean High-Occupancy BM=16 Native FP16 Grouped TC JANGT Gate+Up+ClampedSwiGLU (128 threads, 4 CTAs/SM, 22 KiB SMEM!)
 * - Pure uint4 pre-scaled FP16 sA loads (ZERO K-loop scaling/shuffles!) + 3-op FP16 sB + mma.f16.f16.f32!
 * - Grid: dim3((gate.N + 63) >> 6, max_small_tiles), Block: 128. Strict single-exit PDL, 0 spills! */
template <bool SAME_ROT>
__global__ __launch_bounds__(128, 4)
void k_l33_moe_pf_gu_jangt_bm16_pdl(
    L33MoeJangtProj gate, L33MoeJangtProj up,
    const uint16_t*       __restrict__ x_fp16_g,
    const float*          __restrict__ x_scale_g,
    const float*          __restrict__ x_mu_g,
    const uint16_t*       __restrict__ x_fp16_u,
    const float*          __restrict__ x_scale_u,
    const float*          __restrict__ x_mu_u,
    const float*          __restrict__ x_orig_f32,
    const int32_t*        __restrict__ d_slot_tok,
    const L33MoeTileDesc* __restrict__ d_tiles,
    const uint32_t*       __restrict__ d_counters,
    __nv_bfloat16*        __restrict__ d_act_bf16,
    float swiglu_limit, uint32_t xg_per_slot, uint32_t xu_per_slot)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) union {
        struct { uint16_t sA[16][136]; uint16_t sB[64][136]; } ab;
        uint16_t s_act[16][64];
    } smem;
    __shared__ int32_t s_tok[16];
    __shared__ int32_t s_row_g[16];
    __shared__ int32_t s_row_u[16];
    __shared__ float   s_xsc_g[16];
    __shared__ float   s_xsc_u[16];
    __shared__ float   s_mu_g[16];
    __shared__ float   s_mu_u[16];

    const uint32_t tile_idx = blockIdx.y;
    const uint32_t bn       = blockIdx.x * 64u;
    if (tile_idx < d_counters[2] && bn < gate.N) {
        const L33MoeTileDesc tl   = d_tiles[d_counters[0] + tile_idx];
        const uint32_t local_e    = tl.local_expert;
        const uint32_t slot_start = tl.slot_start;
        const uint32_t m_len      = tl.m_len; /* 1..16 */
        const uint32_t tid        = threadIdx.x;
        const uint32_t warp       = tid >> 5u; /* 0..3 -> N subtile warp*16 */
        const uint32_t lane       = tid & 31u;

        if (tid < 16u) {
            const int32_t tok = (tid < m_len) ? d_slot_tok[slot_start + tid] : 0;
            const int32_t rg  = xg_per_slot ? static_cast<int32_t>(slot_start + tid) : tok;
            const int32_t ru  = xu_per_slot ? static_cast<int32_t>(slot_start + tid) : tok;
            s_tok[tid]   = tok;
            s_row_g[tid] = rg;
            s_row_u[tid] = ru;
            s_xsc_g[tid] = (tid < m_len && x_scale_g) ? x_scale_g[rg] : 1.0f;
            s_xsc_u[tid] = (tid < m_len && x_scale_u) ? x_scale_u[ru] : 1.0f;
            s_mu_g[tid]  = (tid < m_len && x_mu_g)    ? x_mu_g[rg]    : 0.0f;
            s_mu_u[tid]  = (tid < m_len && x_mu_u)    ? x_mu_u[ru]    : 0.0f;
        }
        /* Zero padded sA rows [m_len..15] once */
        for (uint32_t idx = tid; idx < 16u * 16u; idx += 128u) {
            const uint32_t r = idx >> 4u;
            if (r >= m_len) *reinterpret_cast<uint4*>(&smem.ab.sA[r][(idx & 15u) << 3u]) = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        const uint32_t K = gate.K;
        const bool fast_ag = ((K & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(x_fp16_g) & 15ULL) == 0ULL);
        const bool fast_au = ((K & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(x_fp16_u) & 15ULL) == 0ULL);

        auto load_sA16 = [&](const uint16_t* x_fp, const int32_t (&s_rw)[16], uint32_t k0, bool fast) {
#pragma unroll
            for (uint32_t p = 0u; p < 2u; ++p) {
                const uint32_t idx = tid + p * 128u;
                const uint32_t r  = idx >> 4u;
                const uint32_t c8 = idx & 15u;
                if (r < m_len) {
                    const uint32_t col = k0 + (c8 << 3u);
                    if (fast && col + 8u <= K) {
                        l33_cp_async_cg_16(&smem.ab.sA[r][c8 << 3u], x_fp + static_cast<size_t>(s_rw[r]) * K + col);
                    } else {
                        uint16_t tmp[8];
#pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            tmp[j] = (col + j < K) ? __ldg(&x_fp[static_cast<size_t>(s_rw[r]) * K + col + j]) : 0u;
                        }
                        *reinterpret_cast<uint4*>(&smem.ab.sA[r][c8 << 3u]) = *reinterpret_cast<const uint4*>(tmp);
                    }
                }
            }
            if (fast) l33_cp_async_commit();
        };

        float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
        float ag4 = 0.0f, ag5 = 0.0f, ag6 = 0.0f, ag7 = 0.0f;
        float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
        float au4 = 0.0f, au5 = 0.0f, au6 = 0.0f, au7 = 0.0f;

        const uint32_t n_base = warp * 16u;
        for (uint32_t k0 = 0u; k0 < K; k0 += 128u) {
            load_sA16(x_fp16_g, s_row_g, k0, fast_ag);
            l33_pf_load_sB_jangt_ldg128<128u>(smem.ab.sB, gate, local_e, bn, k0, tid);
            if (fast_ag) l33_cp_async_wait_0();
            __syncthreads();
#pragma unroll
            for (uint32_t ks = 0u; ks < 128u; ks += 16u) {
                uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
                l33_ldmatrix_x4(a0, a1, a2, a3, &smem.ab.sA[lane & 15u][ks + ((lane >> 4u) << 3u)]);
                l33_ldmatrix_x4(b0, b1, b2, b3, &smem.ab.sB[n_base + (lane & 7u) + ((lane >> 4u) << 3u)][ks + (((lane >> 3u) & 1u) << 3u)]);
                l33_mma_m16n8k16_f16(ag0, ag1, ag2, ag3, a0, a1, a2, a3, b0, b1);
                l33_mma_m16n8k16_f16(ag4, ag5, ag6, ag7, a0, a1, a2, a3, b2, b3);
            }
            __syncthreads();

            if constexpr (!SAME_ROT) {
                load_sA16(x_fp16_u, s_row_u, k0, fast_au);
            }
            l33_pf_load_sB_jangt_ldg128<128u>(smem.ab.sB, up, local_e, bn, k0, tid);
            if constexpr (!SAME_ROT) {
                if (fast_au) l33_cp_async_wait_0();
            }
            __syncthreads();
#pragma unroll
            for (uint32_t ks = 0u; ks < 128u; ks += 16u) {
                uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
                l33_ldmatrix_x4(a0, a1, a2, a3, &smem.ab.sA[lane & 15u][ks + ((lane >> 4u) << 3u)]);
                l33_ldmatrix_x4(b0, b1, b2, b3, &smem.ab.sB[n_base + (lane & 7u) + ((lane >> 4u) << 3u)][ks + (((lane >> 3u) & 1u) << 3u)]);
                l33_mma_m16n8k16_f16(au0, au1, au2, au3, a0, a1, a2, a3, b0, b1);
                l33_mma_m16n8k16_f16(au4, au5, au6, au7, a0, a1, a2, a3, b2, b3);
            }
            if (k0 + 128u < K) __syncthreads();
        }

        const uint32_t g = lane >> 2u;
        const uint32_t t = lane & 3u;
        const uint32_t c00 = bn + n_base + t * 2u;
        const float* sgp = gate.d_s + static_cast<size_t>(local_e) * gate.stride_n + gate.row_offset;
        const float* sup = up.d_s   + static_cast<size_t>(local_e) * up.stride_n   + up.row_offset;
        auto rd_s = [&](const float* p, uint32_t col, uint32_t nlim) -> float {
            return (col < nlim) ? __ldg(&p[col]) : 0.0f;
        };
        const float g0 = rd_s(sgp, c00, gate.N),      g1 = rd_s(sgp, c00 + 1u, gate.N);
        const float g2 = rd_s(sgp, c00 + 8u, gate.N), g3 = rd_s(sgp, c00 + 9u, gate.N);
        const float u0 = rd_s(sup, c00, up.N),        u1 = rd_s(sup, c00 + 1u, up.N);
        const float u2 = rd_s(sup, c00 + 8u, up.N),   u3 = rd_s(sup, c00 + 9u, up.N);
        const float xsg0 = s_xsc_g[g], xsg1 = s_xsc_g[g + 8u];
        const float xsu0 = SAME_ROT ? xsg0 : s_xsc_u[g];
        const float xsu1 = SAME_ROT ? xsg1 : s_xsc_u[g + 8u];
        const float mg0  = s_mu_g[g],  mg1  = s_mu_g[g + 8u];
        const float mu0  = SAME_ROT ? mg0  : s_mu_u[g];
        const float mu1  = SAME_ROT ? mg1  : s_mu_u[g + 8u];

        ag0 = fmaf(ag0, xsg0, mg0) * g0; ag1 = fmaf(ag1, xsg0, mg0) * g1;
        ag2 = fmaf(ag2, xsg1, mg1) * g0; ag3 = fmaf(ag3, xsg1, mg1) * g1;
        ag4 = fmaf(ag4, xsg0, mg0) * g2; ag5 = fmaf(ag5, xsg0, mg0) * g3;
        ag6 = fmaf(ag6, xsg1, mg1) * g2; ag7 = fmaf(ag7, xsg1, mg1) * g3;
        au0 = fmaf(au0, xsu0, mu0) * u0; au1 = fmaf(au1, xsu0, mu0) * u1;
        au2 = fmaf(au2, xsu1, mu1) * u0; au3 = fmaf(au3, xsu1, mu1) * u1;
        au4 = fmaf(au4, xsu0, mu0) * u2; au5 = fmaf(au5, xsu0, mu0) * u3;
        au6 = fmaf(au6, xsu1, mu1) * u2; au7 = fmaf(au7, xsu1, mu1) * u3;

        auto add_out = [&](const L33MoeJangtProj& pr,
                           float& c0, float& c1, float& c2, float& c3,
                           float& c4, float& c5, float& c6, float& c7) {
            if (!pr.d_ocol || !pr.d_wout_f16 || pr.O == 0u) return;
            const int32_t* e_oc = pr.d_ocol + static_cast<size_t>(local_e) * pr.O;
            const size_t base_r = static_cast<size_t>(local_e) * pr.stride_n + pr.row_offset;
            const uint16_t* wp0 = (c00      < pr.N) ? (pr.d_wout_f16 + (base_r + c00)      * pr.O) : nullptr;
            const uint16_t* wp1 = (c00 + 1u < pr.N) ? (pr.d_wout_f16 + (base_r + c00 + 1u) * pr.O) : nullptr;
            const uint16_t* wp2 = (c00 + 8u < pr.N) ? (pr.d_wout_f16 + (base_r + c00 + 8u) * pr.O) : nullptr;
            const uint16_t* wp3 = (c00 + 9u < pr.N) ? (pr.d_wout_f16 + (base_r + c00 + 9u) * pr.O) : nullptr;
            for (uint32_t o = 0u; o < pr.O; ++o) {
                const int32_t oc = __ldg(&e_oc[o]);
                if (oc < 0 || static_cast<uint32_t>(oc) >= pr.K) continue;
                const uint32_t uoc = static_cast<uint32_t>(oc);
                const float w0 = wp0 ? l33_f16_bits_to_f32(__ldg(&wp0[o])) : 0.0f;
                const float w1 = wp1 ? l33_f16_bits_to_f32(__ldg(&wp1[o])) : 0.0f;
                const float w2 = wp2 ? l33_f16_bits_to_f32(__ldg(&wp2[o])) : 0.0f;
                const float w3 = wp3 ? l33_f16_bits_to_f32(__ldg(&wp3[o])) : 0.0f;
                const float x0 = (g      < m_len) ? __ldg(&x_orig_f32[static_cast<size_t>(s_tok[g])      * pr.K + uoc]) : 0.0f;
                const float x1 = (g + 8u < m_len) ? __ldg(&x_orig_f32[static_cast<size_t>(s_tok[g + 8u]) * pr.K + uoc]) : 0.0f;
                c0 = fmaf(w0, x0, c0); c1 = fmaf(w1, x0, c1); c2 = fmaf(w0, x1, c2); c3 = fmaf(w1, x1, c3);
                c4 = fmaf(w2, x0, c4); c5 = fmaf(w3, x0, c5); c6 = fmaf(w2, x1, c6); c7 = fmaf(w3, x1, c7);
            }
        };
        add_out(gate, ag0, ag1, ag2, ag3, ag4, ag5, ag6, ag7);
        add_out(up,   au0, au1, au2, au3, au4, au5, au6, au7);

        __syncthreads();
        *reinterpret_cast<uint32_t*>(&smem.s_act[g][n_base + t * 2u])      = l33_pf_pack_bf16x2(l33_clamped_swiglu_f32(ag0, au0, swiglu_limit), l33_clamped_swiglu_f32(ag1, au1, swiglu_limit));
        *reinterpret_cast<uint32_t*>(&smem.s_act[g + 8u][n_base + t * 2u]) = l33_pf_pack_bf16x2(l33_clamped_swiglu_f32(ag2, au2, swiglu_limit), l33_clamped_swiglu_f32(ag3, au3, swiglu_limit));
        *reinterpret_cast<uint32_t*>(&smem.s_act[g][n_base + 8u + t * 2u]) = l33_pf_pack_bf16x2(l33_clamped_swiglu_f32(ag4, au4, swiglu_limit), l33_clamped_swiglu_f32(ag5, au5, swiglu_limit));
        *reinterpret_cast<uint32_t*>(&smem.s_act[g + 8u][n_base + 8u + t * 2u]) = l33_pf_pack_bf16x2(l33_clamped_swiglu_f32(ag6, au6, swiglu_limit), l33_clamped_swiglu_f32(ag7, au7, swiglu_limit));
        __syncthreads();

        /* Coalesced 128-bit store to d_act_bf16[slot, bn..bn+63] */
        const uint32_t r  = tid >> 3u; /* 0..15 */
        const uint32_t c8 = tid & 7u;  /* 0..7 -> 8 BF16 each = 64 cols */
        if (r < m_len) {
            const uint32_t col = bn + (c8 << 3u);
            const size_t dst_off = static_cast<size_t>(slot_start + r) * gate.N + col;
            if (col + 8u <= gate.N && ((reinterpret_cast<uintptr_t>(d_act_bf16 + dst_off) & 15ULL) == 0ULL)) {
                *reinterpret_cast<uint4*>(d_act_bf16 + dst_off) = *reinterpret_cast<const uint4*>(&smem.s_act[r][c8 << 3u]);
            } else {
                for (uint32_t j = 0u; j < 8u && col + j < gate.N; ++j) {
                    *reinterpret_cast<uint16_t*>(&d_act_bf16[dst_off + j]) = smem.s_act[r][(c8 << 3u) + j];
                }
            }
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* Lean High-Occupancy BM=16 Native FP16 Grouped TC JANGT Down (BN=128, BF16 slots -> 1-strip M=4096 + 2x less DRAM!)
 * Grid: dim3((down.N + 127) >> 7, max_small_tiles), Block: 128. Strict single-exit PDL, 0 spills! */
__global__ __launch_bounds__(128, 4)
void k_l33_moe_pf_down_jangt_bm16_pdl(
    L33MoeJangtProj down,
    const uint16_t*       __restrict__ x_rot_fp16,
    const float*          __restrict__ x_scale,
    const float*          __restrict__ x_mu,
    const __nv_bfloat16*  __restrict__ x_orig_bf16,
    const float*          __restrict__ d_slot_wt,
    const L33MoeTileDesc* __restrict__ d_tiles,
    const uint32_t*       __restrict__ d_counters,
    __nv_bfloat16*        __restrict__ d_down_slots_bf16)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) union {
        struct { uint16_t sA[16][136]; uint16_t sB[64][136]; } ab;
        uint16_t s_out[16][64];
    } smem;
    __shared__ float s_wt[16];
    __shared__ float s_xsc[16];
    __shared__ float s_mu[16];

    const uint32_t tile_idx = blockIdx.y;
    const uint32_t bn       = blockIdx.x * 128u;
    if (tile_idx < d_counters[2] && bn < down.N) {
        const L33MoeTileDesc tl   = d_tiles[d_counters[0] + tile_idx];
        const uint32_t local_e    = tl.local_expert;
        const uint32_t slot_start = tl.slot_start;
        const uint32_t m_len      = tl.m_len;
        const uint32_t tid        = threadIdx.x;
        const uint32_t warp       = tid >> 5u;
        const uint32_t lane       = tid & 31u;

        if (tid < 16u) {
            s_wt[tid]  = (tid < m_len) ? d_slot_wt[slot_start + tid] : 0.0f;
            s_xsc[tid] = (tid < m_len && x_scale) ? x_scale[slot_start + tid] : 1.0f;
            s_mu[tid]  = (tid < m_len && x_mu)    ? x_mu[slot_start + tid]    : 0.0f;
        }
        for (uint32_t idx = tid; idx < 16u * 16u; idx += 128u) {
            const uint32_t r = idx >> 4u;
            if (r >= m_len) *reinterpret_cast<uint4*>(&smem.ab.sA[r][(idx & 15u) << 3u]) = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        const uint32_t K = down.K;
        const bool fast_a = ((K & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(x_rot_fp16) & 15ULL) == 0ULL);
        const bool has_n1 = (bn + 64u < down.N);

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        float b0_acc = 0.0f, b1_acc = 0.0f, b2_acc = 0.0f, b3_acc = 0.0f;
        float b4_acc = 0.0f, b5_acc = 0.0f, b6_acc = 0.0f, b7_acc = 0.0f;

        const uint32_t n_base = warp * 16u;
        for (uint32_t k0 = 0u; k0 < K; k0 += 128u) {
#pragma unroll
            for (uint32_t p = 0u; p < 2u; ++p) {
                const uint32_t idx = tid + p * 128u;
                const uint32_t r  = idx >> 4u;
                const uint32_t c8 = idx & 15u;
                if (r < m_len) {
                    const uint32_t col = k0 + (c8 << 3u);
                    if (fast_a && col + 8u <= K) {
                        l33_cp_async_cg_16(&smem.ab.sA[r][c8 << 3u], x_rot_fp16 + static_cast<size_t>(slot_start + r) * K + col);
                    } else {
                        uint16_t tmp[8];
#pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            tmp[j] = (col + j < K) ? __ldg(&x_rot_fp16[static_cast<size_t>(slot_start + r) * K + col + j]) : 0u;
                        }
                        *reinterpret_cast<uint4*>(&smem.ab.sA[r][c8 << 3u]) = *reinterpret_cast<const uint4*>(tmp);
                    }
                }
            }
            if (fast_a) l33_cp_async_commit();
            l33_pf_load_sB_jangt_ldg128<128u>(smem.ab.sB, down, local_e, bn, k0, tid);
            if (fast_a) l33_cp_async_wait_0();
            __syncthreads();
#pragma unroll
            for (uint32_t ks = 0u; ks < 128u; ks += 16u) {
                uint32_t fa0, fa1, fa2, fa3, fb0, fb1, fb2, fb3;
                l33_ldmatrix_x4(fa0, fa1, fa2, fa3, &smem.ab.sA[lane & 15u][ks + ((lane >> 4u) << 3u)]);
                l33_ldmatrix_x4(fb0, fb1, fb2, fb3, &smem.ab.sB[n_base + (lane & 7u) + ((lane >> 4u) << 3u)][ks + (((lane >> 3u) & 1u) << 3u)]);
                l33_mma_m16n8k16_f16(a0, a1, a2, a3, fa0, fa1, fa2, fa3, fb0, fb1);
                l33_mma_m16n8k16_f16(a4, a5, a6, a7, fa0, fa1, fa2, fa3, fb2, fb3);
            }
            if (has_n1) {
                __syncthreads();
                l33_pf_load_sB_jangt_ldg128<128u>(smem.ab.sB, down, local_e, bn + 64u, k0, tid);
                __syncthreads();
#pragma unroll
                for (uint32_t ks = 0u; ks < 128u; ks += 16u) {
                    uint32_t fa0, fa1, fa2, fa3, fb0, fb1, fb2, fb3;
                    l33_ldmatrix_x4(fa0, fa1, fa2, fa3, &smem.ab.sA[lane & 15u][ks + ((lane >> 4u) << 3u)]);
                    l33_ldmatrix_x4(fb0, fb1, fb2, fb3, &smem.ab.sB[n_base + (lane & 7u) + ((lane >> 4u) << 3u)][ks + (((lane >> 3u) & 1u) << 3u)]);
                    l33_mma_m16n8k16_f16(b0_acc, b1_acc, b2_acc, b3_acc, fa0, fa1, fa2, fa3, fb0, fb1);
                    l33_mma_m16n8k16_f16(b4_acc, b5_acc, b6_acc, b7_acc, fa0, fa1, fa2, fa3, fb2, fb3);
                }
            }
            if (k0 + 128u < K) __syncthreads();
        }

        const uint32_t g = lane >> 2u;
        const uint32_t t = lane & 3u;
        const float* sp = down.d_s + static_cast<size_t>(local_e) * down.stride_n + down.row_offset;
        auto rd_s = [&](uint32_t col) -> float { return (col < down.N) ? __ldg(&sp[col]) : 0.0f; };

        auto emit_half = [&](uint32_t bn_sub,
                             float c0, float c1, float c2, float c3,
                             float c4, float c5, float c6, float c7) {
            const uint32_t c00 = bn_sub + n_base + t * 2u;
            const float s0 = rd_s(c00), s1 = rd_s(c00 + 1u), s2 = rd_s(c00 + 8u), s3 = rd_s(c00 + 9u);
            const float xs0 = s_xsc[g], xs1 = s_xsc[g + 8u];
            const float m0 = s_mu[g], m1 = s_mu[g + 8u];
            c0 = fmaf(c0, xs0, m0) * s0; c1 = fmaf(c1, xs0, m0) * s1;
            c2 = fmaf(c2, xs1, m1) * s0; c3 = fmaf(c3, xs1, m1) * s1;
            c4 = fmaf(c4, xs0, m0) * s2; c5 = fmaf(c5, xs0, m0) * s3;
            c6 = fmaf(c6, xs1, m1) * s2; c7 = fmaf(c7, xs1, m1) * s3;

            if (down.d_ocol && down.d_wout_f16 && down.O > 0u) {
                const int32_t* e_oc = down.d_ocol + static_cast<size_t>(local_e) * down.O;
                const size_t base_r = static_cast<size_t>(local_e) * down.stride_n + down.row_offset;
                const uint16_t* wp0 = (c00      < down.N) ? (down.d_wout_f16 + (base_r + c00)      * down.O) : nullptr;
                const uint16_t* wp1 = (c00 + 1u < down.N) ? (down.d_wout_f16 + (base_r + c00 + 1u) * down.O) : nullptr;
                const uint16_t* wp2 = (c00 + 8u < down.N) ? (down.d_wout_f16 + (base_r + c00 + 8u) * down.O) : nullptr;
                const uint16_t* wp3 = (c00 + 9u < down.N) ? (down.d_wout_f16 + (base_r + c00 + 9u) * down.O) : nullptr;
                for (uint32_t o = 0u; o < down.O; ++o) {
                    const int32_t oc = __ldg(&e_oc[o]);
                    if (oc < 0 || static_cast<uint32_t>(oc) >= down.K) continue;
                    const uint32_t uoc = static_cast<uint32_t>(oc);
                    const float w0 = wp0 ? l33_f16_bits_to_f32(__ldg(&wp0[o])) : 0.0f;
                    const float w1 = wp1 ? l33_f16_bits_to_f32(__ldg(&wp1[o])) : 0.0f;
                    const float w2 = wp2 ? l33_f16_bits_to_f32(__ldg(&wp2[o])) : 0.0f;
                    const float w3 = wp3 ? l33_f16_bits_to_f32(__ldg(&wp3[o])) : 0.0f;
                    const float x0 = (g      < m_len) ? __bfloat162float(__ldg(&x_orig_bf16[static_cast<size_t>(slot_start + g)      * down.K + uoc])) : 0.0f;
                    const float x1 = (g + 8u < m_len) ? __bfloat162float(__ldg(&x_orig_bf16[static_cast<size_t>(slot_start + g + 8u) * down.K + uoc])) : 0.0f;
                    c0 = fmaf(w0, x0, c0); c1 = fmaf(w1, x0, c1); c2 = fmaf(w0, x1, c2); c3 = fmaf(w1, x1, c3);
                    c4 = fmaf(w2, x0, c4); c5 = fmaf(w3, x0, c5); c6 = fmaf(w2, x1, c6); c7 = fmaf(w3, x1, c7);
                }
            }

            const float w0m = s_wt[g], w1m = s_wt[g + 8u];
            __syncthreads();
            *reinterpret_cast<uint32_t*>(&smem.s_out[g][n_base + t * 2u])           = l33_pf_pack_bf16x2(c0 * w0m, c1 * w0m);
            *reinterpret_cast<uint32_t*>(&smem.s_out[g + 8u][n_base + t * 2u])      = l33_pf_pack_bf16x2(c2 * w1m, c3 * w1m);
            *reinterpret_cast<uint32_t*>(&smem.s_out[g][n_base + 8u + t * 2u])      = l33_pf_pack_bf16x2(c4 * w0m, c5 * w0m);
            *reinterpret_cast<uint32_t*>(&smem.s_out[g + 8u][n_base + 8u + t * 2u]) = l33_pf_pack_bf16x2(c6 * w1m, c7 * w1m);
            __syncthreads();

            /* Coalesced 128-bit store (8 BF16) to d_down_slots_bf16[slot, bn_sub..bn_sub+63] */
            const uint32_t r  = tid >> 3u; /* 0..15 */
            const uint32_t c8 = tid & 7u;  /* 0..7 -> 8 BF16 each = 64 cols */
            if (r < m_len) {
                const uint32_t col = bn_sub + (c8 << 3u);
                const size_t dst_off = static_cast<size_t>(slot_start + r) * down.N + col;
                if (col + 8u <= down.N && ((reinterpret_cast<uintptr_t>(d_down_slots_bf16 + dst_off) & 15ULL) == 0ULL)) {
                    *reinterpret_cast<uint4*>(d_down_slots_bf16 + dst_off) = *reinterpret_cast<const uint4*>(&smem.s_out[r][c8 << 3u]);
                } else {
                    for (uint32_t j = 0u; j < 8u && col + j < down.N; ++j) {
                        *reinterpret_cast<uint16_t*>(&d_down_slots_bf16[dst_off + j]) = smem.s_out[r][(c8 << 3u) + j];
                    }
                }
            }
        };

        emit_half(bn, a0, a1, a2, a3, a4, a5, a6, a7);
        if (has_n1) {
            emit_half(bn + 64u, b0_acc, b1_acc, b2_acc, b3_acc, b4_acc, b5_acc, b6_acc, b7_acc);
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* Balanced BM=64 Native FP16 Grouped TC JANGT Gate+Up+ClampedSwiGLU (256 threads, 2 CTAs/SM, 35.6 KiB SMEM!) */
template <bool SAME_ROT>
__global__ __launch_bounds__(256, 2)
void k_l33_moe_pf_gu_jangt_bm64_pdl(
    L33MoeJangtProj gate, L33MoeJangtProj up,
    const uint16_t*       __restrict__ x_fp16_g,
    const float*          __restrict__ x_scale_g,
    const float*          __restrict__ x_mu_g,
    const uint16_t*       __restrict__ x_fp16_u,
    const float*          __restrict__ x_scale_u,
    const float*          __restrict__ x_mu_u,
    const float*          __restrict__ x_orig_f32,
    const int32_t*        __restrict__ d_slot_tok,
    const L33MoeTileDesc* __restrict__ d_tiles,
    const uint32_t*       __restrict__ d_counters,
    __nv_bfloat16*        __restrict__ d_act_bf16,
    float swiglu_limit, uint32_t xg_per_slot, uint32_t xu_per_slot)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) union {
        struct { uint16_t sA[64][136]; uint16_t sB[64][136]; } ab;
        uint16_t s_act[64][64];
    } smem;
    __shared__ int32_t s_tok[64];
    __shared__ int32_t s_row_g[64];
    __shared__ int32_t s_row_u[64];
    __shared__ float   s_xsc_g[64];
    __shared__ float   s_xsc_u[64];
    __shared__ float   s_mu_g[64];
    __shared__ float   s_mu_u[64];

    const uint32_t tile_idx = blockIdx.y;
    const uint32_t bn       = blockIdx.x * 64u;
    if (tile_idx < d_counters[0] && bn < gate.N) {
        const L33MoeTileDesc tl   = d_tiles[tile_idx];
        const uint32_t local_e    = tl.local_expert;
        const uint32_t slot_start = tl.slot_start;
        const uint32_t m_len      = tl.m_len; /* 17..64 */
        const uint32_t tid        = threadIdx.x;
        const uint32_t warp       = tid >> 5u;
        const uint32_t lane       = tid & 31u;
        const uint32_t m_warp     = warp >> 2u; /* 0..1 -> rows [0..31] / [32..63] */
        const uint32_t n_base     = (warp & 3u) * 16u;

        if (tid < 64u) {
            const int32_t tok = (tid < m_len) ? d_slot_tok[slot_start + tid] : 0;
            const int32_t rg  = xg_per_slot ? static_cast<int32_t>(slot_start + tid) : tok;
            const int32_t ru  = xu_per_slot ? static_cast<int32_t>(slot_start + tid) : tok;
            s_tok[tid]   = tok;
            s_row_g[tid] = rg;
            s_row_u[tid] = ru;
            s_xsc_g[tid] = (tid < m_len && x_scale_g) ? x_scale_g[rg] : 1.0f;
            s_xsc_u[tid] = (tid < m_len && x_scale_u) ? x_scale_u[ru] : 1.0f;
            s_mu_g[tid]  = (tid < m_len && x_mu_g)    ? x_mu_g[rg]    : 0.0f;
            s_mu_u[tid]  = (tid < m_len && x_mu_u)    ? x_mu_u[ru]    : 0.0f;
        }
        for (uint32_t idx = tid; idx < 64u * 16u; idx += 256u) {
            const uint32_t r = idx >> 4u;
            if (r >= m_len) *reinterpret_cast<uint4*>(&smem.ab.sA[r][(idx & 15u) << 3u]) = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        const uint32_t K = gate.K;
        const bool fast_ag = ((K & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(x_fp16_g) & 15ULL) == 0ULL);
        const bool fast_au = ((K & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(x_fp16_u) & 15ULL) == 0ULL);

        auto load_sA64 = [&](const uint16_t* x_fp, const int32_t (&s_rw)[64], uint32_t k0, bool fast) {
#pragma unroll
            for (uint32_t p = 0u; p < 4u; ++p) {
                const uint32_t idx = tid + p * 256u;
                const uint32_t r  = idx >> 4u;
                const uint32_t c8 = idx & 15u;
                if (r < m_len) {
                    const uint32_t col = k0 + (c8 << 3u);
                    if (fast && col + 8u <= K) {
                        l33_cp_async_cg_16(&smem.ab.sA[r][c8 << 3u], x_fp + static_cast<size_t>(s_rw[r]) * K + col);
                    } else {
                        uint16_t tmp[8];
#pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            tmp[j] = (col + j < K) ? __ldg(&x_fp[static_cast<size_t>(s_rw[r]) * K + col + j]) : 0u;
                        }
                        *reinterpret_cast<uint4*>(&smem.ab.sA[r][c8 << 3u]) = *reinterpret_cast<const uint4*>(tmp);
                    }
                }
            }
            if (fast) l33_cp_async_commit();
        };

        float ag[2][8]{};
        float au[2][8]{};
        const uint32_t m0 = m_warp * 32u;

        for (uint32_t k0 = 0u; k0 < K; k0 += 128u) {
            load_sA64(x_fp16_g, s_row_g, k0, fast_ag);
            l33_pf_load_sB_jangt_ldg128<256u>(smem.ab.sB, gate, local_e, bn, k0, tid);
            if (fast_ag) l33_cp_async_wait_0();
            __syncthreads();
#pragma unroll
            for (uint32_t ks = 0u; ks < 128u; ks += 16u) {
                uint32_t b0, b1, b2, b3;
                l33_ldmatrix_x4(b0, b1, b2, b3, &smem.ab.sB[n_base + (lane & 7u) + ((lane >> 4u) << 3u)][ks + (((lane >> 3u) & 1u) << 3u)]);
#pragma unroll
                for (uint32_t mi = 0u; mi < 2u; ++mi) {
                    uint32_t a0, a1, a2, a3;
                    l33_ldmatrix_x4(a0, a1, a2, a3, &smem.ab.sA[m0 + mi * 16u + (lane & 15u)][ks + ((lane >> 4u) << 3u)]);
                    l33_mma_m16n8k16_f16(ag[mi][0], ag[mi][1], ag[mi][2], ag[mi][3], a0, a1, a2, a3, b0, b1);
                    l33_mma_m16n8k16_f16(ag[mi][4], ag[mi][5], ag[mi][6], ag[mi][7], a0, a1, a2, a3, b2, b3);
                }
            }
            __syncthreads();

            if constexpr (!SAME_ROT) {
                load_sA64(x_fp16_u, s_row_u, k0, fast_au);
            }
            l33_pf_load_sB_jangt_ldg128<256u>(smem.ab.sB, up, local_e, bn, k0, tid);
            if constexpr (!SAME_ROT) {
                if (fast_au) l33_cp_async_wait_0();
            }
            __syncthreads();
#pragma unroll
            for (uint32_t ks = 0u; ks < 128u; ks += 16u) {
                uint32_t b0, b1, b2, b3;
                l33_ldmatrix_x4(b0, b1, b2, b3, &smem.ab.sB[n_base + (lane & 7u) + ((lane >> 4u) << 3u)][ks + (((lane >> 3u) & 1u) << 3u)]);
#pragma unroll
                for (uint32_t mi = 0u; mi < 2u; ++mi) {
                    uint32_t a0, a1, a2, a3;
                    l33_ldmatrix_x4(a0, a1, a2, a3, &smem.ab.sA[m0 + mi * 16u + (lane & 15u)][ks + ((lane >> 4u) << 3u)]);
                    l33_mma_m16n8k16_f16(au[mi][0], au[mi][1], au[mi][2], au[mi][3], a0, a1, a2, a3, b0, b1);
                    l33_mma_m16n8k16_f16(au[mi][4], au[mi][5], au[mi][6], au[mi][7], a0, a1, a2, a3, b2, b3);
                }
            }
            if (k0 + 128u < K) __syncthreads();
        }

        const uint32_t g = lane >> 2u;
        const uint32_t t = lane & 3u;
        const uint32_t c00 = bn + n_base + t * 2u;
        const float* sgp = gate.d_s + static_cast<size_t>(local_e) * gate.stride_n + gate.row_offset;
        const float* sup = up.d_s   + static_cast<size_t>(local_e) * up.stride_n   + up.row_offset;
        auto rd_s = [&](const float* p, uint32_t col, uint32_t nlim) -> float {
            return (col < nlim) ? __ldg(&p[col]) : 0.0f;
        };
        const float gs0 = rd_s(sgp, c00, gate.N),      gs1 = rd_s(sgp, c00 + 1u, gate.N);
        const float gs2 = rd_s(sgp, c00 + 8u, gate.N), gs3 = rd_s(sgp, c00 + 9u, gate.N);
        const float us0 = rd_s(sup, c00, up.N),        us1 = rd_s(sup, c00 + 1u, up.N);
        const float us2 = rd_s(sup, c00 + 8u, up.N),   us3 = rd_s(sup, c00 + 9u, up.N);

#pragma unroll
        for (uint32_t mi = 0u; mi < 2u; ++mi) {
            const uint32_t r0 = m0 + mi * 16u + g;
            const uint32_t r1 = r0 + 8u;
            const float xsg0 = s_xsc_g[r0], xsg1 = s_xsc_g[r1];
            const float xsu0 = SAME_ROT ? xsg0 : s_xsc_u[r0];
            const float xsu1 = SAME_ROT ? xsg1 : s_xsc_u[r1];
            const float mg0  = s_mu_g[r0],  mg1  = s_mu_g[r1];
            const float mu0  = SAME_ROT ? mg0  : s_mu_u[r0];
            const float mu1  = SAME_ROT ? mg1  : s_mu_u[r1];
            ag[mi][0] = fmaf(ag[mi][0], xsg0, mg0) * gs0; ag[mi][1] = fmaf(ag[mi][1], xsg0, mg0) * gs1;
            ag[mi][2] = fmaf(ag[mi][2], xsg1, mg1) * gs0; ag[mi][3] = fmaf(ag[mi][3], xsg1, mg1) * gs1;
            ag[mi][4] = fmaf(ag[mi][4], xsg0, mg0) * gs2; ag[mi][5] = fmaf(ag[mi][5], xsg0, mg0) * gs3;
            ag[mi][6] = fmaf(ag[mi][6], xsg1, mg1) * gs2; ag[mi][7] = fmaf(ag[mi][7], xsg1, mg1) * gs3;
            au[mi][0] = fmaf(au[mi][0], xsu0, mu0) * us0; au[mi][1] = fmaf(au[mi][1], xsu0, mu0) * us1;
            au[mi][2] = fmaf(au[mi][2], xsu1, mu1) * us0; au[mi][3] = fmaf(au[mi][3], xsu1, mu1) * us1;
            au[mi][4] = fmaf(au[mi][4], xsu0, mu0) * us2; au[mi][5] = fmaf(au[mi][5], xsu0, mu0) * us3;
            au[mi][6] = fmaf(au[mi][6], xsu1, mu1) * us2; au[mi][7] = fmaf(au[mi][7], xsu1, mu1) * us3;
        }

        auto add_out64 = [&](const L33MoeJangtProj& pr, float (&acc)[2][8]) {
            if (!pr.d_ocol || !pr.d_wout_f16 || pr.O == 0u) return;
            const int32_t* e_oc = pr.d_ocol + static_cast<size_t>(local_e) * pr.O;
            const size_t base_r = static_cast<size_t>(local_e) * pr.stride_n + pr.row_offset;
            const uint16_t* wp0 = (c00      < pr.N) ? (pr.d_wout_f16 + (base_r + c00)      * pr.O) : nullptr;
            const uint16_t* wp1 = (c00 + 1u < pr.N) ? (pr.d_wout_f16 + (base_r + c00 + 1u) * pr.O) : nullptr;
            const uint16_t* wp2 = (c00 + 8u < pr.N) ? (pr.d_wout_f16 + (base_r + c00 + 8u) * pr.O) : nullptr;
            const uint16_t* wp3 = (c00 + 9u < pr.N) ? (pr.d_wout_f16 + (base_r + c00 + 9u) * pr.O) : nullptr;
            for (uint32_t o = 0u; o < pr.O; ++o) {
                const int32_t oc = __ldg(&e_oc[o]);
                if (oc < 0 || static_cast<uint32_t>(oc) >= pr.K) continue;
                const uint32_t uoc = static_cast<uint32_t>(oc);
                const float w0 = wp0 ? l33_f16_bits_to_f32(__ldg(&wp0[o])) : 0.0f;
                const float w1 = wp1 ? l33_f16_bits_to_f32(__ldg(&wp1[o])) : 0.0f;
                const float w2 = wp2 ? l33_f16_bits_to_f32(__ldg(&wp2[o])) : 0.0f;
                const float w3 = wp3 ? l33_f16_bits_to_f32(__ldg(&wp3[o])) : 0.0f;
#pragma unroll
                for (uint32_t mi = 0u; mi < 2u; ++mi) {
                    const uint32_t r0 = m0 + mi * 16u + g;
                    const uint32_t r1 = r0 + 8u;
                    const float x0 = (r0 < m_len) ? __ldg(&x_orig_f32[static_cast<size_t>(s_tok[r0]) * pr.K + uoc]) : 0.0f;
                    const float x1 = (r1 < m_len) ? __ldg(&x_orig_f32[static_cast<size_t>(s_tok[r1]) * pr.K + uoc]) : 0.0f;
                    acc[mi][0] = fmaf(w0, x0, acc[mi][0]); acc[mi][1] = fmaf(w1, x0, acc[mi][1]);
                    acc[mi][2] = fmaf(w0, x1, acc[mi][2]); acc[mi][3] = fmaf(w1, x1, acc[mi][3]);
                    acc[mi][4] = fmaf(w2, x0, acc[mi][4]); acc[mi][5] = fmaf(w3, x0, acc[mi][5]);
                    acc[mi][6] = fmaf(w2, x1, acc[mi][6]); acc[mi][7] = fmaf(w3, x1, acc[mi][7]);
                }
            }
        };
        add_out64(gate, ag);
        add_out64(up,   au);

        __syncthreads();
#pragma unroll
        for (uint32_t mi = 0u; mi < 2u; ++mi) {
            const uint32_t r0 = m0 + mi * 16u + g;
            const uint32_t r1 = r0 + 8u;
            *reinterpret_cast<uint32_t*>(&smem.s_act[r0][n_base + t * 2u])      = l33_pf_pack_bf16x2(l33_clamped_swiglu_f32(ag[mi][0], au[mi][0], swiglu_limit), l33_clamped_swiglu_f32(ag[mi][1], au[mi][1], swiglu_limit));
            *reinterpret_cast<uint32_t*>(&smem.s_act[r1][n_base + t * 2u])      = l33_pf_pack_bf16x2(l33_clamped_swiglu_f32(ag[mi][2], au[mi][2], swiglu_limit), l33_clamped_swiglu_f32(ag[mi][3], au[mi][3], swiglu_limit));
            *reinterpret_cast<uint32_t*>(&smem.s_act[r0][n_base + 8u + t * 2u]) = l33_pf_pack_bf16x2(l33_clamped_swiglu_f32(ag[mi][4], au[mi][4], swiglu_limit), l33_clamped_swiglu_f32(ag[mi][5], au[mi][5], swiglu_limit));
            *reinterpret_cast<uint32_t*>(&smem.s_act[r1][n_base + 8u + t * 2u]) = l33_pf_pack_bf16x2(l33_clamped_swiglu_f32(ag[mi][6], au[mi][6], swiglu_limit), l33_clamped_swiglu_f32(ag[mi][7], au[mi][7], swiglu_limit));
        }
        __syncthreads();

        for (uint32_t idx = tid; idx < m_len * 8u; idx += 256u) {
            const uint32_t r  = idx >> 3u;
            const uint32_t c8 = idx & 7u;
            const uint32_t col = bn + (c8 << 3u);
            const size_t dst_off = static_cast<size_t>(slot_start + r) * gate.N + col;
            if (col + 8u <= gate.N && ((reinterpret_cast<uintptr_t>(d_act_bf16 + dst_off) & 15ULL) == 0ULL)) {
                *reinterpret_cast<uint4*>(d_act_bf16 + dst_off) = *reinterpret_cast<const uint4*>(&smem.s_act[r][c8 << 3u]);
            } else {
                for (uint32_t j = 0u; j < 8u && col + j < gate.N; ++j) {
                    *reinterpret_cast<uint16_t*>(&d_act_bf16[dst_off + j]) = smem.s_act[r][(c8 << 3u) + j];
                }
            }
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* Balanced BM=64 Native FP16 Grouped TC JANGT Down (BN=128, BF16 slots -> 1-strip M=4096 + 2x less DRAM!) */
__global__ __launch_bounds__(256, 2)
void k_l33_moe_pf_down_jangt_bm64_pdl(
    L33MoeJangtProj down,
    const uint16_t*       __restrict__ x_rot_fp16,
    const float*          __restrict__ x_scale,
    const float*          __restrict__ x_mu,
    const __nv_bfloat16*  __restrict__ x_orig_bf16,
    const float*          __restrict__ d_slot_wt,
    const L33MoeTileDesc* __restrict__ d_tiles,
    const uint32_t*       __restrict__ d_counters,
    __nv_bfloat16*        __restrict__ d_down_slots_bf16)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) union {
        struct { uint16_t sA[64][136]; uint16_t sB[64][136]; } ab;
        uint16_t s_out[64][64];
    } smem;
    __shared__ float s_wt[64];
    __shared__ float s_xsc[64];
    __shared__ float s_mu[64];

    const uint32_t tile_idx = blockIdx.y;
    const uint32_t bn       = blockIdx.x * 128u;
    if (tile_idx < d_counters[0] && bn < down.N) {
        const L33MoeTileDesc tl   = d_tiles[tile_idx];
        const uint32_t local_e    = tl.local_expert;
        const uint32_t slot_start = tl.slot_start;
        const uint32_t m_len      = tl.m_len;
        const uint32_t tid        = threadIdx.x;
        const uint32_t warp       = tid >> 5u;
        const uint32_t lane       = tid & 31u;
        const uint32_t m_warp     = warp >> 2u;
        const uint32_t n_base     = (warp & 3u) * 16u;
        const uint32_t m0         = m_warp * 32u;

        if (tid < 64u) {
            s_wt[tid]  = (tid < m_len) ? d_slot_wt[slot_start + tid] : 0.0f;
            s_xsc[tid] = (tid < m_len && x_scale) ? x_scale[slot_start + tid] : 1.0f;
            s_mu[tid]  = (tid < m_len && x_mu)    ? x_mu[slot_start + tid]    : 0.0f;
        }
        for (uint32_t idx = tid; idx < 64u * 16u; idx += 256u) {
            const uint32_t r = idx >> 4u;
            if (r >= m_len) *reinterpret_cast<uint4*>(&smem.ab.sA[r][(idx & 15u) << 3u]) = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        const uint32_t K = down.K;
        const bool fast_a = ((K & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(x_rot_fp16) & 15ULL) == 0ULL);
        const bool has_n1 = (bn + 64u < down.N);

        float a0[2][8]{};
        float a1[2][8]{};

        for (uint32_t k0 = 0u; k0 < K; k0 += 128u) {
#pragma unroll
            for (uint32_t p = 0u; p < 4u; ++p) {
                const uint32_t idx = tid + p * 256u;
                const uint32_t r  = idx >> 4u;
                const uint32_t c8 = idx & 15u;
                if (r < m_len) {
                    const uint32_t col = k0 + (c8 << 3u);
                    if (fast_a && col + 8u <= K) {
                        l33_cp_async_cg_16(&smem.ab.sA[r][c8 << 3u], x_rot_fp16 + static_cast<size_t>(slot_start + r) * K + col);
                    } else {
                        uint16_t tmp[8];
#pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            tmp[j] = (col + j < K) ? __ldg(&x_rot_fp16[static_cast<size_t>(slot_start + r) * K + col + j]) : 0u;
                        }
                        *reinterpret_cast<uint4*>(&smem.ab.sA[r][c8 << 3u]) = *reinterpret_cast<const uint4*>(tmp);
                    }
                }
            }
            if (fast_a) l33_cp_async_commit();
            l33_pf_load_sB_jangt_ldg128<256u>(smem.ab.sB, down, local_e, bn, k0, tid);
            if (fast_a) l33_cp_async_wait_0();
            __syncthreads();
#pragma unroll
            for (uint32_t ks = 0u; ks < 128u; ks += 16u) {
                uint32_t b0, b1, b2, b3;
                l33_ldmatrix_x4(b0, b1, b2, b3, &smem.ab.sB[n_base + (lane & 7u) + ((lane >> 4u) << 3u)][ks + (((lane >> 3u) & 1u) << 3u)]);
#pragma unroll
                for (uint32_t mi = 0u; mi < 2u; ++mi) {
                    uint32_t fa0, fa1, fa2, fa3;
                    l33_ldmatrix_x4(fa0, fa1, fa2, fa3, &smem.ab.sA[m0 + mi * 16u + (lane & 15u)][ks + ((lane >> 4u) << 3u)]);
                    l33_mma_m16n8k16_f16(a0[mi][0], a0[mi][1], a0[mi][2], a0[mi][3], fa0, fa1, fa2, fa3, b0, b1);
                    l33_mma_m16n8k16_f16(a0[mi][4], a0[mi][5], a0[mi][6], a0[mi][7], fa0, fa1, fa2, fa3, b2, b3);
                }
            }
            if (has_n1) {
                __syncthreads();
                l33_pf_load_sB_jangt_ldg128<256u>(smem.ab.sB, down, local_e, bn + 64u, k0, tid);
                __syncthreads();
#pragma unroll
                for (uint32_t ks = 0u; ks < 128u; ks += 16u) {
                    uint32_t b0, b1, b2, b3;
                    l33_ldmatrix_x4(b0, b1, b2, b3, &smem.ab.sB[n_base + (lane & 7u) + ((lane >> 4u) << 3u)][ks + (((lane >> 3u) & 1u) << 3u)]);
#pragma unroll
                    for (uint32_t mi = 0u; mi < 2u; ++mi) {
                        uint32_t fa0, fa1, fa2, fa3;
                        l33_ldmatrix_x4(fa0, fa1, fa2, fa3, &smem.ab.sA[m0 + mi * 16u + (lane & 15u)][ks + ((lane >> 4u) << 3u)]);
                        l33_mma_m16n8k16_f16(a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3], fa0, fa1, fa2, fa3, b0, b1);
                        l33_mma_m16n8k16_f16(a1[mi][4], a1[mi][5], a1[mi][6], a1[mi][7], fa0, fa1, fa2, fa3, b2, b3);
                    }
                }
            }
            if (k0 + 128u < K) __syncthreads();
        }

        const uint32_t g = lane >> 2u;
        const uint32_t t = lane & 3u;
        const float* sp = down.d_s + static_cast<size_t>(local_e) * down.stride_n + down.row_offset;
        auto rd_s = [&](uint32_t col) -> float { return (col < down.N) ? __ldg(&sp[col]) : 0.0f; };

        auto emit_half64 = [&](uint32_t bn_sub, float (&acc)[2][8]) {
            const uint32_t c00 = bn_sub + n_base + t * 2u;
            const float s0 = rd_s(c00), s1 = rd_s(c00 + 1u), s2 = rd_s(c00 + 8u), s3 = rd_s(c00 + 9u);
#pragma unroll
            for (uint32_t mi = 0u; mi < 2u; ++mi) {
                const uint32_t r0 = m0 + mi * 16u + g;
                const uint32_t r1 = r0 + 8u;
                const float xs0 = s_xsc[r0], xs1 = s_xsc[r1];
                const float m0v = s_mu[r0], m1v = s_mu[r1];
                acc[mi][0] = fmaf(acc[mi][0], xs0, m0v) * s0; acc[mi][1] = fmaf(acc[mi][1], xs0, m0v) * s1;
                acc[mi][2] = fmaf(acc[mi][2], xs1, m1v) * s0; acc[mi][3] = fmaf(acc[mi][3], xs1, m1v) * s1;
                acc[mi][4] = fmaf(acc[mi][4], xs0, m0v) * s2; acc[mi][5] = fmaf(acc[mi][5], xs0, m0v) * s3;
                acc[mi][6] = fmaf(acc[mi][6], xs1, m1v) * s2; acc[mi][7] = fmaf(acc[mi][7], xs1, m1v) * s3;
            }
            if (down.d_ocol && down.d_wout_f16 && down.O > 0u) {
                const int32_t* e_oc = down.d_ocol + static_cast<size_t>(local_e) * down.O;
                const size_t base_r = static_cast<size_t>(local_e) * down.stride_n + down.row_offset;
                const uint16_t* wp0 = (c00      < down.N) ? (down.d_wout_f16 + (base_r + c00)      * down.O) : nullptr;
                const uint16_t* wp1 = (c00 + 1u < down.N) ? (down.d_wout_f16 + (base_r + c00 + 1u) * down.O) : nullptr;
                const uint16_t* wp2 = (c00 + 8u < down.N) ? (down.d_wout_f16 + (base_r + c00 + 8u) * down.O) : nullptr;
                const uint16_t* wp3 = (c00 + 9u < down.N) ? (down.d_wout_f16 + (base_r + c00 + 9u) * down.O) : nullptr;
                for (uint32_t o = 0u; o < down.O; ++o) {
                    const int32_t oc = __ldg(&e_oc[o]);
                    if (oc < 0 || static_cast<uint32_t>(oc) >= down.K) continue;
                    const uint32_t uoc = static_cast<uint32_t>(oc);
                    const float w0 = wp0 ? l33_f16_bits_to_f32(__ldg(&wp0[o])) : 0.0f;
                    const float w1 = wp1 ? l33_f16_bits_to_f32(__ldg(&wp1[o])) : 0.0f;
                    const float w2 = wp2 ? l33_f16_bits_to_f32(__ldg(&wp2[o])) : 0.0f;
                    const float w3 = wp3 ? l33_f16_bits_to_f32(__ldg(&wp3[o])) : 0.0f;
#pragma unroll
                    for (uint32_t mi = 0u; mi < 2u; ++mi) {
                        const uint32_t r0 = m0 + mi * 16u + g;
                        const uint32_t r1 = r0 + 8u;
                        const float x0 = (r0 < m_len) ? __bfloat162float(__ldg(&x_orig_bf16[static_cast<size_t>(slot_start + r0) * down.K + uoc])) : 0.0f;
                        const float x1 = (r1 < m_len) ? __bfloat162float(__ldg(&x_orig_bf16[static_cast<size_t>(slot_start + r1) * down.K + uoc])) : 0.0f;
                        acc[mi][0] = fmaf(w0, x0, acc[mi][0]); acc[mi][1] = fmaf(w1, x0, acc[mi][1]);
                        acc[mi][2] = fmaf(w0, x1, acc[mi][2]); acc[mi][3] = fmaf(w1, x1, acc[mi][3]);
                        acc[mi][4] = fmaf(w2, x0, acc[mi][4]); acc[mi][5] = fmaf(w3, x0, acc[mi][5]);
                        acc[mi][6] = fmaf(w2, x1, acc[mi][6]); acc[mi][7] = fmaf(w3, x1, acc[mi][7]);
                    }
                }
            }
            __syncthreads();
#pragma unroll
            for (uint32_t mi = 0u; mi < 2u; ++mi) {
                const uint32_t r0 = m0 + mi * 16u + g;
                const uint32_t r1 = r0 + 8u;
                const float w0m = s_wt[r0], w1m = s_wt[r1];
                *reinterpret_cast<uint32_t*>(&smem.s_out[r0][n_base + t * 2u])      = l33_pf_pack_bf16x2(acc[mi][0] * w0m, acc[mi][1] * w0m);
                *reinterpret_cast<uint32_t*>(&smem.s_out[r1][n_base + t * 2u])      = l33_pf_pack_bf16x2(acc[mi][2] * w1m, acc[mi][3] * w1m);
                *reinterpret_cast<uint32_t*>(&smem.s_out[r0][n_base + 8u + t * 2u]) = l33_pf_pack_bf16x2(acc[mi][4] * w0m, acc[mi][5] * w0m);
                *reinterpret_cast<uint32_t*>(&smem.s_out[r1][n_base + 8u + t * 2u]) = l33_pf_pack_bf16x2(acc[mi][6] * w1m, acc[mi][7] * w1m);
            }
            __syncthreads();
            for (uint32_t idx = tid; idx < m_len * 8u; idx += 256u) {
                const uint32_t r  = idx >> 3u;
                const uint32_t c8 = idx & 7u;
                const uint32_t col = bn_sub + (c8 << 3u);
                const size_t dst_off = static_cast<size_t>(slot_start + r) * down.N + col;
                if (col + 8u <= down.N && ((reinterpret_cast<uintptr_t>(d_down_slots_bf16 + dst_off) & 15ULL) == 0ULL)) {
                    *reinterpret_cast<uint4*>(d_down_slots_bf16 + dst_off) = *reinterpret_cast<const uint4*>(&smem.s_out[r][c8 << 3u]);
                } else {
                    for (uint32_t j = 0u; j < 8u && col + j < down.N; ++j) {
                        *reinterpret_cast<uint16_t*>(&d_down_slots_bf16[dst_off + j]) = smem.s_out[r][(c8 << 3u) + j];
                    }
                }
            }
        };

        emit_half64(bn, a0);
        if (has_n1) {
            emit_half64(bn + 64u, a1);
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* Native Blackwell OMMA.SF helper for NVFP4 (UE4M3 g16) & MXFP4 (UE8M0 g32) Grouped MoE Prefill */
static __device__ __forceinline__ void l33_mma_nvfp4_m16n8k64(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

/* Coalesced LDG.128 FP4 (NVFP4 / MXFP4) sB[64][136] BF16 loader for BM=16/BM=64 Grouped TC Prefill */
template <uint32_t N_THREADS>
static __device__ __forceinline__ void l33_pf_load_sB_fp4_ldg128(
    uint16_t (&sB)[64][136],
    const L33MoeFp4Proj& proj, uint32_t local_e, uint32_t bn_sub, uint32_t k0, uint32_t tid)
{
    constexpr uint32_t T_PER_ROW = N_THREADS / 64u; /* 2 or 4 */
    constexpr uint32_t COLS_PER_T = 128u / T_PER_ROW;
    const uint32_t r = tid / T_PER_ROW;
    const uint32_t q = tid % T_PER_ROW;
    const uint32_t col_base = k0 + q * COLS_PER_T;
    const uint32_t K = proj.K;

    if (bn_sub + r >= proj.N || col_base >= K) {
#pragma unroll
        for (uint32_t j = 0u; j < (COLS_PER_T >> 3u); ++j) {
            *reinterpret_cast<uint4*>(&sB[r][q * COLS_PER_T + j * 8u]) = make_uint4(0u, 0u, 0u, 0u);
        }
        return;
    }

    const size_t erow  = static_cast<size_t>(local_e) * proj.stride_n + proj.row_offset + (bn_sub + r);
    const uint32_t bpr = (K + 1u) >> 1u;
    const uint32_t gpr = proj.is_mxfp4 ? ((K + 31u) >> 5u) : ((K + 15u) >> 4u);
    const uint8_t* wr  = proj.d_w + erow * bpr;
    const uint8_t* sr  = proj.d_s + erow * gpr;

    for (uint32_t off = 0u; off < COLS_PER_T; off += 32u) {
        const uint32_t c = col_base + off;
        if (c >= K) {
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) *reinterpret_cast<uint4*>(&sB[r][q * COLS_PER_T + off + j * 8u]) = make_uint4(0u, 0u, 0u, 0u);
            continue;
        }
        const uint4 pk = l33_ld_stream_u4(wr + (c >> 1u));
        const float s0 = proj.is_mxfp4 ? l33_ue8m0_bits_to_f32(__ldg(&sr[c >> 5u])) : l33_ue4m3_bits_to_f32(__ldg(&sr[c >> 4u]));
        const float s1 = proj.is_mxfp4 ? s0 : l33_ue4m3_bits_to_f32(__ldg(&sr[(c >> 4u) + 1u]));
        const uint32_t words[4] = { pk.x, pk.y, pk.z, pk.w };
#pragma unroll
        for (uint32_t wi = 0u; wi < 4u; ++wi) {
            float wf[8];
            l33_e2m1x8_to_f32x8(words[wi], wf);
            const float sc = (wi < 2u) ? s0 : s1;
            uint4 out;
            out.x = l33_pf_pack_bf16x2(wf[0] * sc, wf[1] * sc);
            out.y = l33_pf_pack_bf16x2(wf[2] * sc, wf[3] * sc);
            out.z = l33_pf_pack_bf16x2(wf[4] * sc, wf[5] * sc);
            out.w = l33_pf_pack_bf16x2(wf[6] * sc, wf[7] * sc);
            *reinterpret_cast<uint4*>(&sB[r][q * COLS_PER_T + off + wi * 8u]) = out;
        }
    }
}

/* Lean High-Occupancy BM=16 Grouped TC NVFP4/MXFP4 Gate+Up+ClampedSwiGLU (128 threads, 4 CTAs/SM, 0 spills!) */
__global__ __launch_bounds__(128, 4)
void k_l33_moe_pf_gu_fp4_bm16_pdl(
    L33MoeFp4Proj gate, L33MoeFp4Proj up,
    const __nv_bfloat16*  __restrict__ x_bf16,
    const float*          __restrict__ x_scale,
    const int32_t*        __restrict__ d_slot_tok,
    const L33MoeTileDesc* __restrict__ d_tiles,
    const uint32_t*       __restrict__ d_counters,
    __nv_bfloat16*        __restrict__ d_act_bf16,
    float swiglu_limit)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) union {
        struct { uint16_t sA[16][136]; uint16_t sB[64][136]; } ab;
        uint16_t s_act[16][64];
    } smem;
    __shared__ int32_t s_tok[16];
    __shared__ float   s_xsc[16];

    const uint32_t tile_idx = blockIdx.y;
    const uint32_t bn       = blockIdx.x * 64u;
    if (tile_idx < d_counters[2] && bn < gate.N) {
        const L33MoeTileDesc tl   = d_tiles[d_counters[0] + tile_idx];
        const uint32_t local_e    = tl.local_expert;
        const uint32_t slot_start = tl.slot_start;
        const uint32_t m_len      = tl.m_len;
        const uint32_t tid        = threadIdx.x;
        const uint32_t warp       = tid >> 5u;
        const uint32_t lane       = tid & 31u;
        const uint32_t n_base     = warp * 16u;

        if (tid < 16u) {
            const int32_t tok = (tid < m_len) ? d_slot_tok[slot_start + tid] : 0;
            s_tok[tid] = tok;
            s_xsc[tid] = (tid < m_len && x_scale) ? x_scale[tok] : 1.0f;
        }
        for (uint32_t idx = tid; idx < 16u * 16u; idx += 128u) {
            const uint32_t r = idx >> 4u;
            if (r >= m_len) *reinterpret_cast<uint4*>(&smem.ab.sA[r][(idx & 15u) << 3u]) = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        const uint32_t K = gate.K;
        float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f, ag4 = 0.0f, ag5 = 0.0f, ag6 = 0.0f, ag7 = 0.0f;
        float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f, au4 = 0.0f, au5 = 0.0f, au6 = 0.0f, au7 = 0.0f;

        for (uint32_t k0 = 0u; k0 < K; k0 += 128u) {
#pragma unroll
            for (uint32_t p = 0u; p < 2u; ++p) {
                const uint32_t idx = tid + p * 128u;
                const uint32_t r  = idx >> 4u;
                const uint32_t c8 = idx & 15u;
                if (r < m_len) {
                    const uint32_t col = k0 + (c8 << 3u);
                    if (col + 8u <= K) {
                        *reinterpret_cast<uint4*>(&smem.ab.sA[r][c8 << 3u]) =
                            __ldg(reinterpret_cast<const uint4*>(x_bf16 + static_cast<size_t>(s_tok[r]) * K + col));
                    } else {
                        *reinterpret_cast<uint4*>(&smem.ab.sA[r][c8 << 3u]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
            l33_pf_load_sB_fp4_ldg128<128u>(smem.ab.sB, gate, local_e, bn, k0, tid);
            __syncthreads();
#pragma unroll
            for (uint32_t ks = 0u; ks < 128u; ks += 16u) {
                uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
                l33_ldmatrix_x4(a0, a1, a2, a3, &smem.ab.sA[lane & 15u][ks + ((lane >> 4u) << 3u)]);
                l33_ldmatrix_x4(b0, b1, b2, b3, &smem.ab.sB[n_base + (lane & 7u) + ((lane >> 4u) << 3u)][ks + (((lane >> 3u) & 1u) << 3u)]);
                l33_mma_m16n8k16_bf16(ag0, ag1, ag2, ag3, a0, a1, a2, a3, b0, b1);
                l33_mma_m16n8k16_bf16(ag4, ag5, ag6, ag7, a0, a1, a2, a3, b2, b3);
            }
            __syncthreads();
            l33_pf_load_sB_fp4_ldg128<128u>(smem.ab.sB, up, local_e, bn, k0, tid);
            __syncthreads();
#pragma unroll
            for (uint32_t ks = 0u; ks < 128u; ks += 16u) {
                uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
                l33_ldmatrix_x4(a0, a1, a2, a3, &smem.ab.sA[lane & 15u][ks + ((lane >> 4u) << 3u)]);
                l33_ldmatrix_x4(b0, b1, b2, b3, &smem.ab.sB[n_base + (lane & 7u) + ((lane >> 4u) << 3u)][ks + (((lane >> 3u) & 1u) << 3u)]);
                l33_mma_m16n8k16_bf16(au0, au1, au2, au3, a0, a1, a2, a3, b0, b1);
                l33_mma_m16n8k16_bf16(au4, au5, au6, au7, a0, a1, a2, a3, b2, b3);
            }
            if (k0 + 128u < K) __syncthreads();
        }

        const uint32_t g = lane >> 2u;
        const uint32_t t = lane & 3u;
        const float gs = (gate.d_gscale != nullptr) ? __ldg(&gate.d_gscale[local_e]) : 1.0f;
        const float us = (up.d_gscale   != nullptr) ? __ldg(&up.d_gscale[local_e])   : 1.0f;
        const float xs0 = s_xsc[g], xs1 = s_xsc[g + 8u];
        const float mg0 = xs0 * gs, mg1 = xs1 * gs, mu0 = xs0 * us, mu1 = xs1 * us;
        __syncthreads();
        *reinterpret_cast<uint32_t*>(&smem.s_act[g][n_base + t * 2u])           = l33_pf_pack_bf16x2(l33_clamped_swiglu_f32(ag0 * mg0, au0 * mu0, swiglu_limit), l33_clamped_swiglu_f32(ag1 * mg0, au1 * mu0, swiglu_limit));
        *reinterpret_cast<uint32_t*>(&smem.s_act[g + 8u][n_base + t * 2u])      = l33_pf_pack_bf16x2(l33_clamped_swiglu_f32(ag2 * mg1, au2 * mu1, swiglu_limit), l33_clamped_swiglu_f32(ag3 * mg1, au3 * mu1, swiglu_limit));
        *reinterpret_cast<uint32_t*>(&smem.s_act[g][n_base + 8u + t * 2u])      = l33_pf_pack_bf16x2(l33_clamped_swiglu_f32(ag4 * mg0, au4 * mu0, swiglu_limit), l33_clamped_swiglu_f32(ag5 * mg0, au5 * mu0, swiglu_limit));
        *reinterpret_cast<uint32_t*>(&smem.s_act[g + 8u][n_base + 8u + t * 2u]) = l33_pf_pack_bf16x2(l33_clamped_swiglu_f32(ag6 * mg1, au6 * mu1, swiglu_limit), l33_clamped_swiglu_f32(ag7 * mg1, au7 * mu1, swiglu_limit));
        __syncthreads();

        const uint32_t r  = tid >> 3u;
        const uint32_t c8 = tid & 7u;
        if (r < m_len) {
            const uint32_t col = bn + (c8 << 3u);
            const size_t dst_off = static_cast<size_t>(slot_start + r) * gate.N + col;
            if (col + 8u <= gate.N && ((reinterpret_cast<uintptr_t>(d_act_bf16 + dst_off) & 15ULL) == 0ULL)) {
                *reinterpret_cast<uint4*>(d_act_bf16 + dst_off) = *reinterpret_cast<const uint4*>(&smem.s_act[r][c8 << 3u]);
            } else {
                for (uint32_t j = 0u; j < 8u && col + j < gate.N; ++j) {
                    *reinterpret_cast<uint16_t*>(&d_act_bf16[dst_off + j]) = smem.s_act[r][(c8 << 3u) + j];
                }
            }
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* Lean High-Occupancy BM=16 Grouped TC NVFP4/MXFP4 Down (BN=128, 128 threads, 4 CTAs/SM, 0 spills!) */
__global__ __launch_bounds__(128, 4)
void k_l33_moe_pf_down_fp4_bm16_pdl(
    L33MoeFp4Proj down,
    const __nv_bfloat16*  __restrict__ x_bf16,
    const float*          __restrict__ d_slot_wt,
    const L33MoeTileDesc* __restrict__ d_tiles,
    const uint32_t*       __restrict__ d_counters,
    float*                __restrict__ d_down_slots)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) union {
        struct { uint16_t sA[16][136]; uint16_t sB[64][136]; } ab;
        float s_out[16][68];
    } smem;
    __shared__ float s_wt[16];

    const uint32_t tile_idx = blockIdx.y;
    const uint32_t bn       = blockIdx.x * 128u;
    if (tile_idx < d_counters[2] && bn < down.N) {
        const L33MoeTileDesc tl   = d_tiles[d_counters[0] + tile_idx];
        const uint32_t local_e    = tl.local_expert;
        const uint32_t slot_start = tl.slot_start;
        const uint32_t m_len      = tl.m_len;
        const uint32_t tid        = threadIdx.x;
        const uint32_t warp       = tid >> 5u;
        const uint32_t lane       = tid & 31u;
        const uint32_t n_base     = warp * 16u;

        if (tid < 16u) s_wt[tid] = (tid < m_len) ? d_slot_wt[slot_start + tid] : 0.0f;
        for (uint32_t idx = tid; idx < 16u * 16u; idx += 128u) {
            const uint32_t r = idx >> 4u;
            if (r >= m_len) *reinterpret_cast<uint4*>(&smem.ab.sA[r][(idx & 15u) << 3u]) = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        const uint32_t K = down.K;
        const bool has_n1 = (bn + 64u < down.N);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;

        for (uint32_t k0 = 0u; k0 < K; k0 += 128u) {
#pragma unroll
            for (uint32_t p = 0u; p < 2u; ++p) {
                const uint32_t idx = tid + p * 128u;
                const uint32_t r  = idx >> 4u;
                const uint32_t c8 = idx & 15u;
                if (r < m_len) {
                    const uint32_t col = k0 + (c8 << 3u);
                    if (col + 8u <= K) {
                        *reinterpret_cast<uint4*>(&smem.ab.sA[r][c8 << 3u]) =
                            __ldg(reinterpret_cast<const uint4*>(x_bf16 + static_cast<size_t>(slot_start + r) * K + col));
                    } else {
                        *reinterpret_cast<uint4*>(&smem.ab.sA[r][c8 << 3u]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
            l33_pf_load_sB_fp4_ldg128<128u>(smem.ab.sB, down, local_e, bn, k0, tid);
            __syncthreads();
#pragma unroll
            for (uint32_t ks = 0u; ks < 128u; ks += 16u) {
                uint32_t fa0, fa1, fa2, fa3, fb0, fb1, fb2, fb3;
                l33_ldmatrix_x4(fa0, fa1, fa2, fa3, &smem.ab.sA[lane & 15u][ks + ((lane >> 4u) << 3u)]);
                l33_ldmatrix_x4(fb0, fb1, fb2, fb3, &smem.ab.sB[n_base + (lane & 7u) + ((lane >> 4u) << 3u)][ks + (((lane >> 3u) & 1u) << 3u)]);
                l33_mma_m16n8k16_bf16(a0, a1, a2, a3, fa0, fa1, fa2, fa3, fb0, fb1);
                l33_mma_m16n8k16_bf16(a4, a5, a6, a7, fa0, fa1, fa2, fa3, fb2, fb3);
            }
            if (has_n1) {
                __syncthreads();
                l33_pf_load_sB_fp4_ldg128<128u>(smem.ab.sB, down, local_e, bn + 64u, k0, tid);
                __syncthreads();
#pragma unroll
                for (uint32_t ks = 0u; ks < 128u; ks += 16u) {
                    uint32_t fa0, fa1, fa2, fa3, fb0, fb1, fb2, fb3;
                    l33_ldmatrix_x4(fa0, fa1, fa2, fa3, &smem.ab.sA[lane & 15u][ks + ((lane >> 4u) << 3u)]);
                    l33_ldmatrix_x4(fb0, fb1, fb2, fb3, &smem.ab.sB[n_base + (lane & 7u) + ((lane >> 4u) << 3u)][ks + (((lane >> 3u) & 1u) << 3u)]);
                    l33_mma_m16n8k16_bf16(b0, b1, b2, b3, fa0, fa1, fa2, fa3, fb0, fb1);
                    l33_mma_m16n8k16_bf16(b4, b5, b6, b7, fa0, fa1, fa2, fa3, fb2, fb3);
                }
            }
            if (k0 + 128u < K) __syncthreads();
        }

        const uint32_t g = lane >> 2u;
        const uint32_t t = lane & 3u;
        const float ds = (down.d_gscale != nullptr) ? __ldg(&down.d_gscale[local_e]) : 1.0f;
        const float w0m = s_wt[g] * ds, w1m = s_wt[g + 8u] * ds;
        auto emit_h = [&](uint32_t bn_sub, float c0, float c1, float c2, float c3, float c4, float c5, float c6, float c7) {
            __syncthreads();
            smem.s_out[g][n_base + t * 2u]                = c0 * w0m;
            smem.s_out[g][n_base + t * 2u + 1u]           = c1 * w0m;
            smem.s_out[g + 8u][n_base + t * 2u]           = c2 * w1m;
            smem.s_out[g + 8u][n_base + t * 2u + 1u]      = c3 * w1m;
            smem.s_out[g][n_base + 8u + t * 2u]           = c4 * w0m;
            smem.s_out[g][n_base + 8u + t * 2u + 1u]      = c5 * w0m;
            smem.s_out[g + 8u][n_base + 8u + t * 2u]      = c6 * w1m;
            smem.s_out[g + 8u][n_base + 8u + t * 2u + 1u] = c7 * w1m;
            __syncthreads();
            for (uint32_t idx = tid; idx < m_len * 16u; idx += 128u) {
                const uint32_t r  = idx >> 4u;
                const uint32_t c4 = idx & 15u;
                const uint32_t col = bn_sub + (c4 << 2u);
                const size_t dst_off = static_cast<size_t>(slot_start + r) * down.N + col;
                if (col + 4u <= down.N && ((reinterpret_cast<uintptr_t>(d_down_slots + dst_off) & 15ULL) == 0ULL)) {
                    *reinterpret_cast<float4*>(d_down_slots + dst_off) = *reinterpret_cast<const float4*>(&smem.s_out[r][c4 << 2u]);
                } else {
                    for (uint32_t j = 0u; j < 4u && col + j < down.N; ++j) {
                        d_down_slots[dst_off + j] = smem.s_out[r][(c4 << 2u) + j];
                    }
                }
            }
        };
        emit_h(bn, a0, a1, a2, a3, a4, a5, a6, a7);
        if (has_n1) emit_h(bn + 64u, b0, b1, b2, b3, b4, b5, b6, b7);
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* Deterministic 0-Atomic Coalesced float4 N-Strip Down Combiner (unlocks M=4096/8192 single-pass grouped TC MoE!).
 * Combines d_down_slots[slot, 0..n_len) -> d_y_out[m, n_off..n_off+n_len) in exact ascending k=0..top_k-1 order.
 * Grid: dim3((n_len + 1023u) >> 10u, M) when 16B/4-elem aligned else dim3((n_len + 255u) >> 8u, M), Block: 256. */
__global__ __launch_bounds__(256, 4)
void k_l33_moe_pf_combine_strip_pdl(
    const float*   __restrict__ d_down_slots,   /* [total_loc, n_len] */
    const int32_t* __restrict__ d_pair_to_slot, /* [M * top_k] (-1 for remote EP expert) */
    float*         __restrict__ d_y_out,        /* [M, H_total] */
    uint32_t M, uint32_t top_k, uint32_t H_total,
    uint32_t n_off, uint32_t n_len)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.y;
    const bool vec4_ok = ((n_len & 3u) == 0u) && ((n_off & 3u) == 0u) && ((H_total & 3u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(d_down_slots) & 15ULL) == 0ULL) &&
                         ((reinterpret_cast<uintptr_t>(d_y_out) & 15ULL) == 0ULL);
    if (m < M) {
        const size_t pair_base = static_cast<size_t>(m) * top_k;
        if (vec4_ok) {
            const uint32_t col4 = blockIdx.x * 256u + threadIdx.x;
            const uint32_t col  = col4 << 2u;
            if (col < n_len && (n_off + col) < H_total) {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                const uint32_t n4  = n_len >> 2u;
                const float4* src4 = reinterpret_cast<const float4*>(d_down_slots);
                for (uint32_t k = 0u; k < top_k; ++k) {
                    const int32_t slot = __ldg(&d_pair_to_slot[pair_base + k]);
                    if (slot >= 0) {
                        const float4 v = __ldg(&src4[static_cast<size_t>(slot) * n4 + col4]);
                        a0 += v.x; a1 += v.y; a2 += v.z; a3 += v.w;
                    }
                }
                *reinterpret_cast<float4*>(d_y_out + static_cast<size_t>(m) * H_total + n_off + col) =
                    make_float4(a0, a1, a2, a3);
            }
        } else {
            const uint32_t col = blockIdx.x * 256u + threadIdx.x;
            if (col < n_len && (n_off + col) < H_total) {
                float acc = 0.0f;
                for (uint32_t k = 0u; k < top_k; ++k) {
                    const int32_t slot = __ldg(&d_pair_to_slot[pair_base + k]);
                    if (slot >= 0) {
                        acc += d_down_slots[static_cast<size_t>(slot) * n_len + col];
                    }
                }
                d_y_out[static_cast<size_t>(m) * H_total + n_off + col] = acc;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Deterministic 0-Atomic Coalesced BF16->FP32 N-Strip Down Combiner (2x less DRAM & 1-strip M=4096 inside 256 MiB!).
 * Grid: dim3((n_len + 2047u) >> 11u, M) when 8-elem/16B aligned else dim3((n_len + 255u) >> 8u, M), Block: 256. */
__global__ __launch_bounds__(256, 4)
void k_l33_moe_pf_combine_strip_bf16_pdl(
    const __nv_bfloat16* __restrict__ d_down_slots,   /* [total_loc, n_len] BF16 */
    const int32_t*       __restrict__ d_pair_to_slot, /* [M * top_k] (-1 for remote EP expert) */
    float*               __restrict__ d_y_out,        /* [M, H_total] FP32 */
    uint32_t M, uint32_t top_k, uint32_t H_total,
    uint32_t n_off, uint32_t n_len)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.y;
    const bool vec8_ok = ((n_len & 7u) == 0u) && ((n_off & 7u) == 0u) && ((H_total & 7u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(d_down_slots) & 15ULL) == 0ULL) &&
                         ((reinterpret_cast<uintptr_t>(d_y_out) & 15ULL) == 0ULL);
    if (m < M) {
        const size_t pair_base = static_cast<size_t>(m) * top_k;
        if (vec8_ok) {
            const uint32_t col8 = blockIdx.x * 256u + threadIdx.x;
            const uint32_t col  = col8 << 3u;
            if (col < n_len && (n_off + col) < H_total) {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
                const uint32_t n8 = n_len >> 3u;
                const uint4* src8 = reinterpret_cast<const uint4*>(d_down_slots);
                for (uint32_t k = 0u; k < top_k; ++k) {
                    const int32_t slot = __ldg(&d_pair_to_slot[pair_base + k]);
                    if (slot >= 0) {
                        const uint4 pk = __ldg(&src8[static_cast<size_t>(slot) * n8 + col8]);
                        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pk.x));
                        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pk.y));
                        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pk.z));
                        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pk.w));
                        a0 += f0.x; a1 += f0.y; a2 += f1.x; a3 += f1.y;
                        a4 += f2.x; a5 += f2.y; a6 += f3.x; a7 += f3.y;
                    }
                }
                float* dst = d_y_out + static_cast<size_t>(m) * H_total + n_off + col;
                *reinterpret_cast<float4*>(dst)      = make_float4(a0, a1, a2, a3);
                *reinterpret_cast<float4*>(dst + 4u) = make_float4(a4, a5, a6, a7);
            }
        } else {
            const uint32_t col = blockIdx.x * 256u + threadIdx.x;
            if (col < n_len && (n_off + col) < H_total) {
                float acc = 0.0f;
                for (uint32_t k = 0u; k < top_k; ++k) {
                    const int32_t slot = __ldg(&d_pair_to_slot[pair_base + k]);
                    if (slot >= 0) {
                        acc += __bfloat162float(__ldg(&d_down_slots[static_cast<size_t>(slot) * n_len + col]));
                    }
                }
                d_y_out[static_cast<size_t>(m) * H_total + n_off + col] = acc;
            }
        }
    }
    BE_PDL_TAIL();
}

} // namespace bloodengine::spark::ling33

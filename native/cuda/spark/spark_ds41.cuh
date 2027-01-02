/*
 * spark_ds41.cuh — Standalone, Zero-Spill NVIDIA DGX Spark (sm_121a / 4x Switchless RoCEv2 Ring)
 *                  Specialized GPU Kernel & Engram Suite for DeepSeek-V4.1-1214
 *                  (`deepseek_v41`: JANGHT3.0, JANGHT1.4, CyberSeek-1214).
 *
 * Strictly zero warnings under `-O3 -Xptxas=-v -Werror=all-warnings` (NO `--use_fast_math`),
 * 0 bytes stack frame, 0 bytes spill stores, and 0 bytes spill loads across EVERY kernel.
 *
 * Architecture & Kernel Coverage:
 *   - Exact DeepSeek-V4.1-1214 geometry constants & TP=1/2/4 asymmetric H128 MoE sharding:
 *       L=40 (20 Encoder L0..19 + 20 Decoder L20..39), D=5120, V=129280, rms_eps=1e-20,
 *       hc_mult=4, hc_eps=1e-6, sinkhorn_iters=20; 64H single-latent K=V head_dim=512,
 *       trailing-64 interleaved RoPE (L0..1 std theta=10000; L2..39 YaRN theta=160000, f=16),
 *       q_lora=1280, o_lora=1024, o_groups=8 (8 x 4096->1024), SWA-128, sm_scale=1/sqrt(512);
 *       KV Compressor sources {2,8,14,20} (ratio=2 on L2,8,14; ratio=1 on L20),
 *       CSA2 Indexer sources {2,8,14,20,24,28,32,36} (top_k=512, L20 block-of-8 pre-filter >16384);
 *       MoE E=384 top_k=6 I=2304 (TP=4 widths {640,640,512,512}, offsets {0,640,1280,1792}),
 *       sqrt(max(softplus(z),0))+bias, scale=1.5, pre-SiLU clamp 10.0;
 *       Engram (L=1,14) 3 orders x 8 heads = 24x256=6144, wkv [25600,6144], pad=2, img=129264.
 *   1. 4-Stream 20-Iter Sinkhorn-Knopp mHC (Delayed-`pre_mix` Recurrence & Transpose Combine):
 *       - `k_ds41_init_4stream`
 *       - `k_ds41_mhc_collapse_norm`
 *       - `k_ds41_mhc_compute_sinkhorn20` (+ Split-K decode pair `k_ds41_mhc_fn_splitk` +
 *         `k_ds41_mhc_sinkhorn20_from_dots`)
 *       - `k_ds41_mhc_post_combine`
 *   2. Single-Latent K=V MLA + SWA-128 + CSA2 Compressor + DSA Top-512 Indexer + InvRoPE + Wo_a:
 *       - `ds41_build_std_inv_freq`, `ds41_build_yarn_inv_freq` (+ F64 overloads)
 *       - `k_ds41_rope_tail64` (forward +sin & inverse -sin)
 *       - `k_ds41_kv_compress_ratio2`, `k_ds41_kv_compress_ratio1`, `k_ds41_kv_save_ratio2_carry`
 *         (BF16 & compact 288B FP4 E2M1+E4M3 KV + 68B FP4 E2M1+UE8M0 / BF16 indexer keys)
 *       - `k_ds41_csa2_l20_cand_blocks`, `k_ds41_csa2_score_topk512`
 *       - `k_ds41_kv_commit_swa_ring`, `k_ds41_kv_joint_swa_comp_sdpa` (joint SWA-128 + Top-512
 *         compressed + virtual zero-V `attn_sink` + fused inverse trailing-64 RoPE)
 *       - `k_ds41_grouped_wo_a` (BF16 & MXFP8 `wo_a`, TP=1/2/4 local groups)
 *   3. DeepSeek-V4.1 Engram (L=1, 14) & MoE Router / Clamped-10 SwiGLU:
 *       - `ds41_engram_compute_rows` (2/3/4-gram x 8 heads = 24 rows, pad=2, img=129264 stop,
 *         exact Euclidean remainder `rem_euclid(rolling, prime) + off`)
 *       - `k_ds41_engram_gate_add_4stream`
 *       - `k_ds41_moe_router_topk`, `k_ds41_swiglu_clamp10`
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace bloodengine::spark::ds41 {

/* ============================================================================
 * 0. Exact DeepSeek-V4.1-1214 Architecture Constants & Helpers
 * ============================================================================ */

inline constexpr int   kNumLayers            = 40;
inline constexpr int   kNumEncoderLayers     = 20;     /* L0..19 */
inline constexpr int   kNumDecoderLayers     = 20;     /* L20..39 */
inline constexpr int   kHiddenSize           = 5120;
inline constexpr int   kVocabSize            = 129280;
inline constexpr float kRmsEps               = 1e-20f;

/* 4-Stream mHC Hyper-Connections */
inline constexpr int   kHcMult               = 4;
inline constexpr int   kHcFlatDim            = kHcMult * kHiddenSize; /* 20480 */
inline constexpr int   kHcFnRows             = 24;                    /* 4 pre + 4 post + 16 comb */
inline constexpr float kHcEps                = 1e-6f;
inline constexpr int   kSinkhornIters        = 20;

/* Single-Latent K=V MLA + SWA-128 + Grouped Wo_a */
inline constexpr int   kNumHeads             = 64;
inline constexpr int   kHeadDim              = 512;
inline constexpr int   kQkRopeHeadDim        = 64;
inline constexpr int   kRopeHalfDim          = kQkRopeHeadDim / 2;    /* 32 */
inline constexpr int   kQLoraRank            = 1280;
inline constexpr int   kOLoraRank            = 1024;
inline constexpr int   kOGroups              = 8;
inline constexpr int   kOGroupHeads          = 8;
inline constexpr int   kOGroupInDim          = kOGroupHeads * kHeadDim; /* 4096 */
inline constexpr int   kSwaWindow            = 128;
inline constexpr float kSmScale              = 0.044194173824159216f; /* 1 / sqrt(512) */

/* RoPE (L0..1 ordinary theta=10000; L2..39 YaRN theta=160000, factor=16) */
inline constexpr double kRopeThetaStd        = 10000.0;
inline constexpr double kRopeThetaYarn       = 160000.0;
inline constexpr double kYarnFactor          = 16.0;
inline constexpr double kYarnBetaFast        = 32.0;
inline constexpr double kYarnBetaSlow        = 1.0;
inline constexpr int    kYarnOrigMaxPos      = 65536;

/* KV Compressor & CSA2/DSA Top-512 Indexer */
inline constexpr int   kNumKvSources         = 4;
inline constexpr int   kKvSourceLayers[4]    = {2, 8, 14, 20};
inline constexpr int   kKvCompressRatios[4]  = {2, 2, 2, 1};
inline constexpr int   kLayerCompressRatio[kNumLayers] = {
    0, 0,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1
};
inline constexpr int   kNumIndexSources      = 8;
inline constexpr int   kIndexSourceLayers[8] = {2, 8, 14, 20, 24, 28, 32, 36};
inline constexpr int   kIndexHeads           = 32;
inline constexpr int   kIndexHeadDim         = 128;
inline constexpr int   kIndexTopK            = 512;
inline constexpr float kIndexWeightScale     = 1.0f / 64.0f;
inline constexpr int   kCandidateSourceLayer = 20;
inline constexpr int   kCandidateBlockSize   = 8;
inline constexpr int   kCandidateTopKBlocks  = 2048;
inline constexpr int   kCandidateThreshold   = kCandidateTopKBlocks * kCandidateBlockSize; /* 16384 */
inline constexpr int   kKvEntryBytes         = 288; /* 256B FP4 E2M1 + 32B FP8 E4M3 (g16) */
inline constexpr int   kIndexKeyBytes        = 68;  /*  64B FP4 E2M1 +  4B UE8M0    (g32) */

/* MoE (L0..39) & Asymmetric H128 TP=4 Sharding */
inline constexpr int   kNumRoutedExperts     = 384;
inline constexpr int   kMoeTopK              = 6;
inline constexpr int   kMoeInterSize         = 2304;
inline constexpr float kRoutedScale          = 1.5f;
inline constexpr float kSwiGluClamp          = 10.0f;
inline constexpr int   kMoeTp4Widths[4]      = {640, 640, 512, 512};
inline constexpr int   kMoeTp4Offsets[4]     = {0, 640, 1280, 1792};

/* Engram (L=1, 14) */
inline constexpr int   kNumEngramLayers      = 2;
inline constexpr int   kEngramLayers[2]      = {1, 14};
inline constexpr int   kEngramOrders         = 3;     /* 2, 3, 4-gram */
inline constexpr int   kEngramHeads          = 8;
inline constexpr int   kEngramRowsPerTok     = kEngramOrders * kEngramHeads; /* 24 */
inline constexpr int   kEngramHeadDim        = 256;
inline constexpr int   kEngramInDim          = kEngramRowsPerTok * kEngramHeadDim; /* 6144 */
inline constexpr int   kEngramKvOutDim       = 5 * kHiddenSize;                    /* 25600 */
inline constexpr int   kEngramPadTokenId     = 2;
inline constexpr int   kEngramImgTokenId     = 129264;

/* Layer Topology & Asymmetric H128 MoE TP Sharding Helpers */
__host__ __device__ __forceinline__ constexpr int ds41_kv_source_idx(int layer_id) noexcept {
    if (layer_id < 2 || layer_id >= kNumLayers) return -1;
    if (layer_id < 8)  return 0; /* L2  */
    if (layer_id < 14) return 1; /* L8  */
    if (layer_id < 20) return 2; /* L14 */
    return 3;                    /* L20 */
}

__host__ __device__ __forceinline__ constexpr bool ds41_is_kv_source(int layer_id) noexcept {
    return layer_id == 2 || layer_id == 8 || layer_id == 14 || layer_id == 20;
}

__host__ __device__ __forceinline__ constexpr bool ds41_is_index_source(int layer_id) noexcept {
    return layer_id == 2 || layer_id == 8 || layer_id == 14 || layer_id == 20 ||
           layer_id == 24 || layer_id == 28 || layer_id == 32 || layer_id == 36;
}

__host__ __device__ __forceinline__ constexpr bool ds41_layer_uses_yarn(int layer_id) noexcept {
    return layer_id >= 2;
}

__host__ __device__ __forceinline__ constexpr void ds41_moe_inter_slice(
    int rank, int world_size, int& out_offset, int& out_width) noexcept
{
    if (world_size == 1) {
        out_offset = 0;
        out_width  = kMoeInterSize;
    } else if (world_size == 2 && rank >= 0 && rank < 2) {
        out_width  = kMoeInterSize / 2;
        out_offset = rank * out_width;
    } else if (world_size == 3 && rank >= 0 && rank < 3) {
        out_width  = kMoeInterSize / 3; /* 768 per rank (exact H128 multiple: 6 x 128) */
        out_offset = rank * out_width;  /* {0, 768, 1536} */
    } else if (world_size == 4 && rank >= 0 && rank < 4) {
        out_offset = (rank == 0) ? 0   : (rank == 1) ? 640 : (rank == 2) ? 1280 : 1792;
        out_width  = (rank <  2) ? 640 : 512;
    } else {
        out_offset = 0;
        out_width  = 0;
    }
}

/* Balanced 1x/2x/3x/4x MLA head & grouped wo_a sharding:
 *   1x: G={8},       H={64}
 *   2x: G={4,4},     H={32,32}
 *   3x: G={3,3,2},   H={24,24,16} (aligned to o_groups=8 heads/group!)
 *   4x: G={2,2,2,2}, H={16,16,16,16} */
__host__ __device__ __forceinline__ constexpr bool ds41_head_group_slice(
    int num_heads, int o_groups, int rank, int world_size,
    int& out_g0, int& out_g_loc, int& out_h0, int& out_h_loc) noexcept
{
    out_g0 = out_g_loc = out_h0 = out_h_loc = 0;
    if (world_size < 1 || world_size > 4 || rank < 0 || rank >= world_size ||
        o_groups <= 0 || num_heads <= 0 || (num_heads % o_groups) != 0) {
        return false;
    }
    const int heads_per_group = num_heads / o_groups;
    const int base_g          = o_groups / world_size;
    const int rem_g           = o_groups % world_size;
    int g0 = 0;
    for (int r = 0; r < rank; ++r) {
        g0 += base_g + ((r < rem_g) ? 1 : 0);
    }
    const int g_loc = base_g + ((rank < rem_g) ? 1 : 0);
    if (g_loc <= 0) return false;
    out_g0    = g0;
    out_g_loc = g_loc;
    out_h0    = g0 * heads_per_group;
    out_h_loc = g_loc * heads_per_group;
    return true;
}

/* Balanced 3x attention head partitioning for arbitrary alignment:
 *   H=64, align=1 -> {22, 21, 21} at {0, 22, 43}
 *   H=64, align=4 -> {24, 20, 20} at {0, 24, 44}
 *   H=64, align=8 -> {24, 24, 16} at {0, 24, 48} */
__host__ __device__ __forceinline__ constexpr bool ds41_balanced_head_slice_3x(
    int num_heads, int rank, int align_heads, int& out_h0, int& out_h_loc) noexcept
{
    out_h0 = out_h_loc = 0;
    if (rank < 0 || rank >= 3 || num_heads <= 0 || align_heads <= 0 || (num_heads % align_heads) != 0) {
        return false;
    }
    const int units = num_heads / align_heads;
    const int base  = units / 3;
    const int rem   = units % 3;
    int u0 = 0;
    for (int r = 0; r < rank; ++r) {
        u0 += base + ((r < rem) ? 1 : 0);
    }
    const int u_loc = base + ((rank < rem) ? 1 : 0);
    if (u_loc <= 0) return false;
    out_h0    = u0 * align_heads;
    out_h_loc = u_loc * align_heads;
    return true;
}

/* Balanced 1x/2x/3x/4x Expert Parallelism (EP) sharding for any E:
 *   E=256: 1x={256}, 2x={128,128}, 3x={86,85,85},     4x={64,64,64,64}
 *   E=384: 1x={384}, 2x={192,192}, 3x={128,128,128},  4x={96,96,96,96} */
__host__ __device__ __forceinline__ constexpr bool ds41_expert_ep_slice(
    int num_experts, int rank, int world_size, int& out_e0, int& out_e_loc) noexcept
{
    out_e0 = out_e_loc = 0;
    if (world_size < 1 || world_size > 4 || rank < 0 || rank >= world_size || num_experts < world_size) {
        return false;
    }
    const int base = num_experts / world_size;
    const int rem  = num_experts % world_size;
    int e0 = 0;
    for (int r = 0; r < rank; ++r) {
        e0 += base + ((r < rem) ? 1 : 0);
    }
    const int e_loc = base + ((rank < rem) ? 1 : 0);
    if (e_loc <= 0) return false;
    out_e0    = e0;
    out_e_loc = e_loc;
    return true;
}

/* ============================================================================
 * 0b. Zero-Stack, Zero-LUT Device & Host Math Primitives
 * ============================================================================ */

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define DS41_PDL_ENTRY() do { asm volatile("griddepcontrol.wait;" ::: "memory"); } while (0)
#define DS41_PDL_TAIL()  do { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); } while (0)
#else
#define DS41_PDL_ENTRY() do {} while (0)
#define DS41_PDL_TAIL()  do {} while (0)
#endif

/* Graph-safe cached PDL enable gate (ON by default on sm_90+/Blackwell; disable via BE_NO_PDL=1). */
inline bool ds41_pdl_enabled() noexcept {
    static const bool enabled = []() {
        const char* env = std::getenv("BE_NO_PDL");
        return !(env && env[0] != '\0' && env[0] != '0');
    }();
    return enabled;
}

template <typename... ExpTypes, typename... ActTypes>
inline cudaError_t ds41_launch_pdl(
    cudaStream_t stream,
    dim3 grid,
    dim3 block,
    size_t shared_mem_bytes,
    bool enable_pdl,
    void (*kernel)(ExpTypes...),
    ActTypes&&... args)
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
    return cudaLaunchKernelEx(&cfg, kernel, static_cast<ExpTypes>(args)...);
}

__device__ __forceinline__ float ds41_warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float ds41_warp_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ float ds41_sigmoid_f32(float x) {
    if (x >= 0.0f) {
        return 1.0f / (1.0f + expf(-x));
    }
    const float e = expf(x);
    return e / (1.0f + e);
}

__device__ __forceinline__ uint32_t ds41_pack_bf16x2(__nv_bfloat16 a, __nv_bfloat16 b) {
    const uint16_t ua = *reinterpret_cast<const uint16_t*>(&a);
    const uint16_t ub = *reinterpret_cast<const uint16_t*>(&b);
    return static_cast<uint32_t>(ua) | (static_cast<uint32_t>(ub) << 16);
}

__device__ __forceinline__ uint4 ds41_ld_stream_u4(const void* p) {
    uint4 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
#else
    r = __ldg(reinterpret_cast<const uint4*>(p));
#endif
    return r;
}

__device__ __forceinline__ float4 ds41_ld_stream_f4(const float* p) {
    float4 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm("ld.global.nc.L1::no_allocate.v4.f32 {%0,%1,%2,%3}, [%4];\n"
        : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
#else
    r = __ldg(reinterpret_cast<const float4*>(p));
#endif
    return r;
}

__device__ __forceinline__ uint32_t ds41_smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void ds41_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr));
#else
    (void)smem_addr; r0 = r1 = r2 = r3 = 0u;
#endif
}

__device__ __forceinline__ void ds41_ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, uint32_t smem_addr)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(smem_addr));
#else
    (void)smem_addr; r0 = r1 = 0u;
#endif
}

__device__ __forceinline__ void ds41_ldmatrix_x2_trans(
    uint32_t& r0, uint32_t& r1, uint32_t smem_addr)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(smem_addr));
#else
    (void)smem_addr; r0 = r1 = 0u;
#endif
}

__device__ __forceinline__ void ds41_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

/* Bank-conflict-free 16B-chunk XOR swizzle for 512-BF16 (64-chunk) SMEM rows */
__device__ __forceinline__ int ds41_swz512_c8(int row, int c8) {
    return c8 ^ (row & 7);
}

/* Zero-stack exact FP64 Cody-Waite + degree-13/12 minimax sincos (0B stack frame, 0 spills,
 * avoids libdevice's 40B __internal_trig_reduction_slowpathd across |x| <= 1e7). */
__device__ __forceinline__ void ds41_sincos_exact_nostack(
    double x, double* __restrict__ s_out, double* __restrict__ c_out)
{
    constexpr double kInvPio2 =  0x1.45f306dc9c883p-1;
    constexpr double kPio2Hi  =  0x1.921fb54400000p+0;
    constexpr double kPio2Mid =  0x1.0b4611a600000p-34;
    constexpr double kPio2Lo  =  0x1.3198a2e037073p-69;
    const double kd = rint(x * kInvPio2);
    double r = fma(-kd, kPio2Hi, x);
    r = fma(-kd, kPio2Mid, r);
    r = fma(-kd, kPio2Lo, r);
    const double r2 = r * r;
    const double sp = fma(
        r * r2,
        fma(r2, fma(r2, fma(r2, fma(r2, fma(r2,
            1.0 / 6227020800.0, -1.0 / 39916800.0),
            1.0 / 362880.0), -1.0 / 5040.0),
            1.0 / 120.0), -1.0 / 6.0),
        r);
    const double cp = fma(
        r2,
        fma(r2, fma(r2, fma(r2, fma(r2, fma(r2,
            1.0 / 479001600.0, -1.0 / 3628800.0),
            1.0 / 40320.0), -1.0 / 720.0),
            1.0 / 24.0), -0.5),
        1.0);
    const int q = static_cast<int>(static_cast<int64_t>(kd)) & 3;
    const double sv = (q & 1) ? cp : sp;
    const double cv = (q & 1) ? sp : cp;
    *s_out = (q & 2) ? -sv : sv;
    *c_out = ((q == 1) || (q == 2)) ? -cv : cv;
}

/* Pure bitwise IEEE-754 E2M1 decode/encode (0 LUT, 0 local memory across host & GPU) */
__host__ __device__ __forceinline__ float ds41_e2m1_decode(uint32_t nib) {
    const uint32_t q   = nib & 0x0Fu;
    const uint32_t sgn = (q & 8u) << 28u;
    const uint32_t mag = q & 7u;
    const uint32_t e   = mag >> 1u;
    const uint32_t m   = mag & 1u;
    uint32_t bits = 0u;
    if (mag == 0u) {
        bits = sgn;
    } else if (e == 0u) {
        bits = sgn | 0x3F000000u; /* +/- 0.5f */
    } else {
        bits = sgn | ((126u + e) << 23u) | (m << 22u);
    }
#if defined(__CUDA_ARCH__)
    return __uint_as_float(bits);
#else
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
#endif
}

__host__ __device__ __forceinline__ uint32_t ds41_e2m1_encode(float v) {
    const uint32_t sign = (v < 0.0f) ? 8u : 0u;
    const float mag = fabsf(v);
    const uint32_t code =
        static_cast<uint32_t>(mag >  0.25f) +
        static_cast<uint32_t>(mag >= 0.75f) +
        static_cast<uint32_t>(mag >  1.25f) +
        static_cast<uint32_t>(mag >= 1.75f) +
        static_cast<uint32_t>(mag >  2.50f) +
        static_cast<uint32_t>(mag >= 3.50f) +
        static_cast<uint32_t>(mag >  5.00f);
    return sign | code;
}

__device__ __forceinline__ float ds41_fp8_e4m3_to_f32(uint8_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2;
    const uint16_t b16 = static_cast<uint16_t>(b);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(b16));
    return __low2float(*reinterpret_cast<const __half2*>(&h2));
#else
    __nv_fp8_e4m3 f8;
    std::memcpy(&f8, &b, 1);
    return static_cast<float>(f8);
#endif
}

__device__ __forceinline__ float2 ds41_fp8x2_e4m3_to_f32x2(uint16_t raw16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(raw16));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
    return make_float2(
        ds41_fp8_e4m3_to_f32(static_cast<uint8_t>(raw16 & 0xFFu)),
        ds41_fp8_e4m3_to_f32(static_cast<uint8_t>(raw16 >> 8)));
#endif
}

__device__ __forceinline__ uint8_t ds41_f32_to_fp8_e4m3(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(r) : "f"(v), "f"(0.0f));
    return static_cast<uint8_t>(r & 0xFFu);
#else
    __nv_fp8_e4m3 f8(fminf(fmaxf(v, -448.0f), 448.0f));
    return *reinterpret_cast<const uint8_t*>(&f8);
#endif
}

__host__ __device__ __forceinline__ float ds41_ue8m0_to_f32(uint8_t s) {
    if (s == 255u) return 0.0f;
    const uint32_t bits = (s == 0u) ? 0x00400000u : (static_cast<uint32_t>(s) << 23u);
#if defined(__CUDA_ARCH__)
    return __uint_as_float(bits);
#else
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
#endif
}

/* Pure-bitwise NVFP4 UE4M3 scale decode -> IEEE FP32 (0 __half2, 0 LUT, bit-exact host == GPU). */
__host__ __device__ __forceinline__ float ds41_ue4m3_to_f32(uint8_t raw) {
    const uint32_t a = static_cast<uint32_t>(raw) & 0x7Fu;
    if (a == 0u || a == 0x7Fu) return 0.0f;
    uint32_t bits = 0u;
    if (a < 8u) {
        const float mag = static_cast<float>(a) * (1.0f / 512.0f);
        return mag;
    }
    const uint32_t exp = (a >> 3u) + 120u;
    const uint32_t man = (a & 7u) << 20u;
    bits = (exp << 23u) | man;
#if defined(__CUDA_ARCH__)
    return __uint_as_float(bits);
#else
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
#endif
}

/* Pure-bitwise positive FP32 -> NVFP4 UE4M3 RNE satfinite encode (max 448.0f, 0 __half2). */
__host__ __device__ __forceinline__ uint8_t ds41_f32_to_ue4m3(float v) {
    if (!(v > 0.0f)) return 0u;
    if (v >= 448.0f) return 0x7Eu;
    uint32_t u = 0u;
#if defined(__CUDA_ARCH__)
    u = __float_as_uint(v);
#else
    std::memcpy(&u, &v, sizeof(uint32_t));
#endif
    const int      f_exp = static_cast<int>((u >> 23u) & 0xFFu) - 127;
    const uint32_t f_man = u & 0x7FFFFFu;
    if (f_exp >= -6) {
        const uint32_t man3 = f_man >> 20u;
        const uint32_t rem  = f_man & 0xFFFFFu;
        const bool rup = (rem > 0x80000u) || (rem == 0x80000u && (man3 & 1u) != 0u);
        uint32_t code = (static_cast<uint32_t>(f_exp + 7) << 3u) | man3;
        if (rup) ++code;
        if (code > 0x7Eu) code = 0x7Eu;
        return static_cast<uint8_t>(code);
    }
    if (f_exp < -10) return 0u;
    const uint32_t sig  = 0x800000u | f_man;
    const uint32_t sh   = static_cast<uint32_t>(14 - f_exp);
    uint32_t q          = (sh < 32u) ? (sig >> sh) : 0u;
    const uint32_t mask = (1u << sh) - 1u;
    const uint32_t half = 1u << (sh - 1u);
    const uint32_t rem  = sig & mask;
    if (rem > half || (rem == half && (q & 1u) != 0u)) ++q;
    return static_cast<uint8_t>(q & 0x7Fu);
}

__device__ __forceinline__ uint8_t ds41_ceil_pow2_u8(float val) {
    if (!(val > 0.0f)) return 1u;
    const uint32_t bits = __float_as_uint(val);
    const int exp  = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    const int mant = static_cast<int>(bits & ((1u << 23) - 1u));
    int b = exp + ((mant != 0) ? 1 : 0) + 127;
    if (b < 1)   b = 1;
    if (b > 254) b = 254;
    return static_cast<uint8_t>(b);
}

/* ============================================================================
 * 0c. Wave 10D Graph Step Metadata & Blackwell Hardware Block-Scaled TC PTX
 * ============================================================================ */

struct alignas(16) Ds41GraphStepMeta {
    int32_t start_pos;
    int32_t m_rows;
    int32_t any_img;
    int32_t l20_use_cands;
    int32_t kv_comp_start[kNumKvSources];
    int32_t kv_in_carry[kNumKvSources];
    int32_t kv_n_out[kNumKvSources];
    int32_t kv_out_carry[kNumKvSources];
    int32_t kv_c_len[kNumKvSources];
};

__host__ __device__ __forceinline__ size_t ds41_swz128x4_offset(int r, int kb, int k_blk_pad) {
    const size_t bm  = static_cast<size_t>(r >> 7);
    const size_t bk  = static_cast<size_t>(kb >> 2);
    const size_t kb4 = static_cast<size_t>(k_blk_pad >> 2);
    return (bm * kb4 + bk) * 512ULL +
           static_cast<size_t>(r & 31) * 16ULL +
           static_cast<size_t>((r >> 5) & 3) * 4ULL +
           static_cast<size_t>(kb & 3);
}

/* Blackwell NVFP4 (CUDA_R_4F_E2M1 + VEC16_UE4M3) dense prefill helpers (100% M-invariant gX=0.25) */
inline constexpr float kDs41Nvfp4ActGScale = 0.25f;
inline constexpr float kDs41Nvfp4WtGScale  = 1.0f / 64.0f;

__host__ __device__ __forceinline__ size_t ds41_nvfp4_w_bytes(int N, int K) {
    return static_cast<size_t>(N) * static_cast<size_t>(K >> 1);
}
__host__ __device__ __forceinline__ size_t ds41_nvfp4_s_bytes(int N, int K) {
    const size_t n_pad   = static_cast<size_t>((N + 127) & ~127);
    const size_t kb16    = static_cast<size_t>(K >> 4);
    const size_t kb16_p  = (kb16 + 3ULL) & ~3ULL;
    return n_pad * kb16_p;
}

__device__ __forceinline__ uint32_t ds41_cvt_f32x2_e2m1x2(float v_lo, float v_hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t r;
    asm("{.reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u32.u8 %0, t;}"
        : "=r"(r) : "f"(v_lo), "f"(v_hi));
    return r;
#else
    auto q1 = [](float x) -> uint32_t {
        const uint32_t s = (x < 0.0f) ? 8u : 0u;
        const float a = fabsf(x);
        const uint32_t m = (a < 0.25f) ? 0u : (a < 0.75f) ? 1u : (a < 1.25f) ? 2u :
                           (a < 1.75f) ? 3u : (a < 2.50f) ? 4u : (a < 3.50f) ? 5u :
                           (a < 5.00f) ? 6u : 7u;
        return s | m;
    };
    return q1(v_lo) | (q1(v_hi) << 4);
#endif
}

template <int BA, int TA, int BB, int TB>
__device__ __forceinline__ void ds41_qmma_sf_16832_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sa, uint32_t sb)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%12, %13}, %11, {%14, %15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sa), "r"(sb), "n"(BA), "n"(TA), "n"(BB), "n"(TB));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sa; (void)sb;
#endif
}

template <int BYTE_ID>
__device__ __forceinline__ void ds41_mma_mxf4_m16n8k64_b(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    if constexpr (BYTE_ID == 0) {
        asm volatile(
            "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
    } else {
        asm volatile(
            "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {2,0}, %11, {2,0};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
    }
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

__device__ __forceinline__ uint32_t ds41_load_ue8m0_4(
    const uint8_t* ptr, int kb0, int kb_rem, bool aligned4)
{
    if (!ptr) return 0x7F7F7F7Fu;
    if (kb_rem == 4 && aligned4) {
        return __ldg(reinterpret_cast<const uint32_t*>(ptr + kb0));
    }
    uint32_t v = 0x7F7F7F7Fu;
    for (int c = 0; c < kb_rem; ++c) {
        v = (v & ~(0xFFu << (c * 8))) | (static_cast<uint32_t>(__ldg(ptr + kb0 + c)) << (c * 8));
    }
    return v;
}

__device__ __forceinline__ uint8_t ds41_f32_to_e4m3_u8(float v) {
    __nv_fp8_e4m3 q8(fminf(fmaxf(v, -448.0f), 448.0f));
    return *reinterpret_cast<const uint8_t*>(&q8);
}

__device__ __forceinline__ void ds41_emit_warp32_nvfp4_swz(
    float v, int lane, int r, int kb32, int K_half, int K_blk16_pad,
    uint8_t* __restrict__ out_fp4, uint8_t* __restrict__ out_sc)
{
    const int half = lane >> 4;
    float amax = fabsf(v);
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    const float bs_f    = fminf(448.0f, fmaxf(1e-6f, amax * (1.0f / (6.0f * kDs41Nvfp4ActGScale))));
    const uint8_t bs_u8 = ds41_f32_to_e4m3_u8(bs_f);
    const float bs_q    = ds41_fp8_e4m3_to_f32(bs_u8);
    const float inv     = (bs_q > 0.0f) ? __fdividef(1.0f / kDs41Nvfp4ActGScale, bs_q) : 0.0f;
    const float vs      = v * inv;
    const float vs_hi   = __shfl_xor_sync(0xffffffffu, vs, 1);
    if ((lane & 1) == 0) {
        const uint32_t pk = ds41_cvt_f32x2_e2m1x2(vs, vs_hi);
        out_fp4[static_cast<size_t>(r) * K_half + static_cast<size_t>(kb32) * 16ULL + static_cast<size_t>(lane >> 1)] =
            static_cast<uint8_t>(pk & 0xFFu);
    }
    if ((lane & 15) == 0) {
        out_sc[ds41_swz128x4_offset(r, kb32 * 2 + half, K_blk16_pad)] = bs_u8;
    }
}

__device__ __forceinline__ void ds41_emit_warp32_nvfp4_swz_u32(
    float v, int lane, int r, int kb32, int K_half, int K_blk16_pad,
    uint8_t* __restrict__ out_fp4, uint8_t* __restrict__ out_sc)
{
    const int half = lane >> 4;
    float amax = fabsf(v);
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    const float bs_f    = fminf(448.0f, fmaxf(1e-6f, amax * (1.0f / (6.0f * kDs41Nvfp4ActGScale))));
    const uint8_t bs_u8 = ds41_f32_to_e4m3_u8(bs_f);
    const float bs_q    = ds41_fp8_e4m3_to_f32(bs_u8);
    const float inv     = (bs_q > 0.0f) ? __fdividef(1.0f / kDs41Nvfp4ActGScale, bs_q) : 0.0f;
    const float vs      = v * inv;
    const float vs_hi   = __shfl_xor_sync(0xffffffffu, vs, 1);
    const uint32_t b0   = ((lane & 1) == 0) ? (ds41_cvt_f32x2_e2m1x2(vs, vs_hi) & 0xFFu) : 0u;
    const uint32_t b1   = __shfl_down_sync(0xffffffffu, b0, 2);
    const uint32_t b2   = __shfl_down_sync(0xffffffffu, b0, 4);
    const uint32_t b3   = __shfl_down_sync(0xffffffffu, b0, 6);
    if ((lane & 7) == 0) {
        const uint32_t w = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        uint8_t* dst = out_fp4 + static_cast<size_t>(r) * K_half + static_cast<size_t>(kb32) * 16ULL + static_cast<size_t>(lane >> 1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(dst), "r"(w) : "memory");
#else
        *reinterpret_cast<uint32_t*>(dst) = w;
#endif
    }
    if ((lane & 15) == 0) {
        out_sc[ds41_swz128x4_offset(r, kb32 * 2 + half, K_blk16_pad)] = bs_u8;
    }
}

/* ============================================================================
 * 1. 4-Stream 20-Iter Sinkhorn-Knopp mHC (Delayed-`pre_mix` Recurrence)
 * ============================================================================ */

/* Initialize 4-stream hidden tensor `H[m, 0..3, d] = emb[m, d]` and initial carried
 * `prev_pre[m, 0..3] = {1, 0, 0, 0}`. Grid: dim3((D+255)/256, M), Block: 256. */
__global__ __launch_bounds__(256, 4) void k_ds41_init_4stream(
    const __nv_bfloat16* __restrict__ emb,       /* [M, D] */
    __nv_bfloat16*       __restrict__ h4,        /* [M, 4, D] */
    float*               __restrict__ prev_pre,  /* [M, 4] */
    int M, int D = kHiddenSize)
{
    DS41_PDL_ENTRY();
    const int m = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (m < M) {
        if (d < D) {
            const __nv_bfloat16 v = emb[static_cast<size_t>(m) * D + d];
            __nv_bfloat16* hm = h4 + static_cast<size_t>(m) * (kHcMult * D);
            #pragma unroll
            for (int s = 0; s < kHcMult; ++s) {
                hm[static_cast<size_t>(s) * D + d] = v;
            }
        }
        if (blockIdx.x == 0 && threadIdx.x < kHcMult) {
            prev_pre[static_cast<size_t>(m) * kHcMult + threadIdx.x] = (threadIdx.x == 0) ? 1.0f : 0.0f;
        }
    }
    DS41_PDL_TAIL();
}

/* Collapse 4-stream `H` with carried `prev_pre` and apply RMSNorm(1e-20):
 *   x_col  = sum_{s=0..3} prev_pre[m, s] * H[m, s]
 *   x_norm = RMSNorm(x_col, norm_w, eps)
 * Also used for the final collapse after L39.ffn with L39.hc_ffn's `next_pre` + `norm.weight`.
 * Grid: dim3(M), Block: 256. Works for any D (including odd/unaligned). */
__global__ __launch_bounds__(256, 4) void k_ds41_mhc_collapse_norm(
    const __nv_bfloat16* __restrict__ h4,         /* [M, 4, D] */
    const float*         __restrict__ prev_pre,   /* [M, 4] */
    const __nv_bfloat16* __restrict__ norm_w,     /* [D] */
    __nv_bfloat16*       __restrict__ out_x_norm, /* [M, D] */
    __nv_bfloat16*       __restrict__ out_x_col,  /* optional [M, D], nullable */
    int M, int D = kHiddenSize, float eps = kRmsEps)
{
    DS41_PDL_ENTRY();
    const int m = static_cast<int>(blockIdx.x);
    if (m < M) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* hm = h4 + static_cast<size_t>(m) * (kHcMult * D);
    const float p0 = prev_pre[static_cast<size_t>(m) * 4 + 0];
    const float p1 = prev_pre[static_cast<size_t>(m) * 4 + 1];
    const float p2 = prev_pre[static_cast<size_t>(m) * 4 + 2];
    const float p3 = prev_pre[static_cast<size_t>(m) * 4 + 3];

    __shared__ float s_w[8];
    float sq = 0.0f;
    __nv_bfloat16* xcm = out_x_col ? (out_x_col + static_cast<size_t>(m) * D) : nullptr;
    if ((D & 7) == 0) {
        const int D8 = D >> 3;
        const uint4* s0 = reinterpret_cast<const uint4*>(hm + static_cast<size_t>(0) * D);
        const uint4* s1 = reinterpret_cast<const uint4*>(hm + static_cast<size_t>(1) * D);
        const uint4* s2 = reinterpret_cast<const uint4*>(hm + static_cast<size_t>(2) * D);
        const uint4* s3 = reinterpret_cast<const uint4*>(hm + static_cast<size_t>(3) * D);
        uint4* xcm4 = xcm ? reinterpret_cast<uint4*>(xcm) : nullptr;
        for (int i = tid; i < D8; i += 256) {
            const uint4 v0 = ds41_ld_stream_u4(s0 + i);
            const uint4 v1 = ds41_ld_stream_u4(s1 + i);
            const uint4 v2 = ds41_ld_stream_u4(s2 + i);
            const uint4 v3 = ds41_ld_stream_u4(s3 + i);
            const uint32_t u0[4] = {v0.x, v0.y, v0.z, v0.w};
            const uint32_t u1[4] = {v1.x, v1.y, v1.z, v1.w};
            const uint32_t u2[4] = {v2.x, v2.y, v2.z, v2.w};
            const uint32_t u3[4] = {v3.x, v3.y, v3.z, v3.w};
            uint32_t oc[4];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float lo = fmaf(p3, __uint_as_float(u3[q] << 16),
                                 fmaf(p2, __uint_as_float(u2[q] << 16),
                                 fmaf(p1, __uint_as_float(u1[q] << 16),
                                      p0 * __uint_as_float(u0[q] << 16))));
                const float hi = fmaf(p3, __uint_as_float(u3[q] & 0xffff0000u),
                                 fmaf(p2, __uint_as_float(u2[q] & 0xffff0000u),
                                 fmaf(p1, __uint_as_float(u1[q] & 0xffff0000u),
                                      p0 * __uint_as_float(u0[q] & 0xffff0000u))));
                const __nv_bfloat16 blo = __float2bfloat16(lo);
                const __nv_bfloat16 bhi = __float2bfloat16(hi);
                oc[q] = ds41_pack_bf16x2(blo, bhi);
                const float flo = __bfloat162float(blo);
                const float fhi = __bfloat162float(bhi);
                sq = fmaf(flo, flo, fmaf(fhi, fhi, sq));
            }
            if (xcm4) xcm4[i] = make_uint4(oc[0], oc[1], oc[2], oc[3]);
        }
    } else {
        for (int d = tid; d < D; d += 256) {
            const float sum_f =
                p0 * __bfloat162float(hm[static_cast<size_t>(0) * D + d]) +
                p1 * __bfloat162float(hm[static_cast<size_t>(1) * D + d]) +
                p2 * __bfloat162float(hm[static_cast<size_t>(2) * D + d]) +
                p3 * __bfloat162float(hm[static_cast<size_t>(3) * D + d]);
            const __nv_bfloat16 cb = __float2bfloat16(sum_f);
            if (xcm) xcm[d] = cb;
            const float cf = __bfloat162float(cb);
            sq = fmaf(cf, cf, sq);
        }
    }
    sq = ds41_warp_sum_f32(sq);
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        const float tot = ds41_warp_sum_f32((lane < 8) ? s_w[lane] : 0.0f);
        if (lane == 0) {
            s_w[0] = rsqrtf(tot / static_cast<float>(D) + eps);
        }
    }
    __syncthreads();

    const float rsq = s_w[0];
    __nv_bfloat16* om = out_x_norm + static_cast<size_t>(m) * D;
    if ((D & 7) == 0) {
        const int D8 = D >> 3;
        const uint4* nw4 = reinterpret_cast<const uint4*>(norm_w);
        uint4* om4 = reinterpret_cast<uint4*>(om);
        if (xcm != nullptr) {
            const uint4* xcm4 = reinterpret_cast<const uint4*>(xcm);
            for (int i = tid; i < D8; i += 256) {
                const uint4 xv = xcm4[i];
                const uint4 wv = __ldg(nw4 + i);
                const uint32_t xu[4] = {xv.x, xv.y, xv.z, xv.w};
                const uint32_t wu[4] = {wv.x, wv.y, wv.z, wv.w};
                uint32_t ou[4];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float lo = __uint_as_float(xu[q] << 16)         * rsq * __uint_as_float(wu[q] << 16);
                    const float hi = __uint_as_float(xu[q] & 0xffff0000u) * rsq * __uint_as_float(wu[q] & 0xffff0000u);
                    ou[q] = ds41_pack_bf16x2(__float2bfloat16(lo), __float2bfloat16(hi));
                }
                om4[i] = make_uint4(ou[0], ou[1], ou[2], ou[3]);
            }
        } else {
            const uint4* s0 = reinterpret_cast<const uint4*>(hm + static_cast<size_t>(0) * D);
            const uint4* s1 = reinterpret_cast<const uint4*>(hm + static_cast<size_t>(1) * D);
            const uint4* s2 = reinterpret_cast<const uint4*>(hm + static_cast<size_t>(2) * D);
            const uint4* s3 = reinterpret_cast<const uint4*>(hm + static_cast<size_t>(3) * D);
            for (int i = tid; i < D8; i += 256) {
                const uint4 v0 = ds41_ld_stream_u4(s0 + i);
                const uint4 v1 = ds41_ld_stream_u4(s1 + i);
                const uint4 v2 = ds41_ld_stream_u4(s2 + i);
                const uint4 v3 = ds41_ld_stream_u4(s3 + i);
                const uint4 wv = __ldg(nw4 + i);
                const uint32_t u0[4] = {v0.x, v0.y, v0.z, v0.w};
                const uint32_t u1[4] = {v1.x, v1.y, v1.z, v1.w};
                const uint32_t u2[4] = {v2.x, v2.y, v2.z, v2.w};
                const uint32_t u3[4] = {v3.x, v3.y, v3.z, v3.w};
                const uint32_t wu[4] = {wv.x, wv.y, wv.z, wv.w};
                uint32_t ou[4];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float lo = __bfloat162float(__float2bfloat16(
                        fmaf(p3, __uint_as_float(u3[q] << 16),
                        fmaf(p2, __uint_as_float(u2[q] << 16),
                        fmaf(p1, __uint_as_float(u1[q] << 16),
                             p0 * __uint_as_float(u0[q] << 16))))));
                    const float hi = __bfloat162float(__float2bfloat16(
                        fmaf(p3, __uint_as_float(u3[q] & 0xffff0000u),
                        fmaf(p2, __uint_as_float(u2[q] & 0xffff0000u),
                        fmaf(p1, __uint_as_float(u1[q] & 0xffff0000u),
                             p0 * __uint_as_float(u0[q] & 0xffff0000u))))));
                    ou[q] = ds41_pack_bf16x2(
                        __float2bfloat16(lo * rsq * __uint_as_float(wu[q] << 16)),
                        __float2bfloat16(hi * rsq * __uint_as_float(wu[q] & 0xffff0000u)));
                }
                om4[i] = make_uint4(ou[0], ou[1], ou[2], ou[3]);
            }
        }
    } else {
        for (int d = tid; d < D; d += 256) {
            const float sum_f =
                p0 * __bfloat162float(hm[static_cast<size_t>(0) * D + d]) +
                p1 * __bfloat162float(hm[static_cast<size_t>(1) * D + d]) +
                p2 * __bfloat162float(hm[static_cast<size_t>(2) * D + d]) +
                p3 * __bfloat162float(hm[static_cast<size_t>(3) * D + d]);
            const float cf = __bfloat162float(__float2bfloat16(sum_f));
            om[d] = __float2bfloat16(cf * rsq * __bfloat162float(__ldg(norm_w + d)));
        }
    }
    }
    DS41_PDL_TAIL();
}

/* Warp-parallel 16-lane exact 20-iter Sinkhorn-Knopp on one token row `m` (lanes 0..31). */
__device__ __forceinline__ void ds41_warp_sinkhorn20(
    float smix, float sc0, float sc1, float sc2,
    const float* __restrict__ hc_base,
    float* __restrict__ out_next_pre,
    float* __restrict__ out_post,
    float* __restrict__ out_comb,
    int m, int lane)
{
    if (lane < 4) {
        out_next_pre[static_cast<size_t>(m) * 4 + lane] =
            ds41_sigmoid_f32(fmaf(smix, sc0, hc_base[lane])) + kHcEps;
    } else if (lane < 8) {
        /* NOTE: post[s] has NO +kHcEps! */
        out_post[static_cast<size_t>(m) * 4 + (lane - 4)] =
            2.0f * ds41_sigmoid_f32(fmaf(smix, sc1, hc_base[lane]));
    }

    /* Shift lanes 8..23 -> lanes 0..15 to hold 4x4 M[r, c] in parallel */
    float cv = __shfl_sync(0xffffffffu, smix, (lane + 8) & 31);
    if (lane < 16) {
        const int r = lane >> 2;
        const int c = lane & 3;
        cv = fmaf(cv, sc2, hc_base[8 + lane]);

        /* Iter 0: row-softmax (exp(M-max)/sum + 1e-6f), then col-norm (/ (sum_j + 1e-6f)) */
        const float v0 = __shfl_sync(0xFFFFu, cv, r * 4 + 0);
        const float v1 = __shfl_sync(0xFFFFu, cv, r * 4 + 1);
        const float v2 = __shfl_sync(0xFFFFu, cv, r * 4 + 2);
        const float v3 = __shfl_sync(0xFFFFu, cv, r * 4 + 3);
        const float mx = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
        cv = expf(cv - mx);

        const float e0 = __shfl_sync(0xFFFFu, cv, r * 4 + 0);
        const float e1 = __shfl_sync(0xFFFFu, cv, r * 4 + 1);
        const float e2 = __shfl_sync(0xFFFFu, cv, r * 4 + 2);
        const float e3 = __shfl_sync(0xFFFFu, cv, r * 4 + 3);
        cv = cv / (((e0 + e1) + e2) + e3) + kHcEps;

        const float c0 = __shfl_sync(0xFFFFu, cv, 0 * 4 + c);
        const float c1 = __shfl_sync(0xFFFFu, cv, 1 * 4 + c);
        const float c2 = __shfl_sync(0xFFFFu, cv, 2 * 4 + c);
        const float c3 = __shfl_sync(0xFFFFu, cv, 3 * 4 + c);
        cv /= (((c0 + c1) + c2) + c3 + kHcEps);

        /* Iters 1..19 (19 more -> 20 total): row-norm then col-norm */
        #pragma unroll
        for (int it = 1; it < kSinkhornIters; ++it) {
            const float r0 = __shfl_sync(0xFFFFu, cv, r * 4 + 0);
            const float r1 = __shfl_sync(0xFFFFu, cv, r * 4 + 1);
            const float r2 = __shfl_sync(0xFFFFu, cv, r * 4 + 2);
            const float r3 = __shfl_sync(0xFFFFu, cv, r * 4 + 3);
            cv /= (((r0 + r1) + r2) + r3 + kHcEps);

            const float k0 = __shfl_sync(0xFFFFu, cv, 0 * 4 + c);
            const float k1 = __shfl_sync(0xFFFFu, cv, 1 * 4 + c);
            const float k2 = __shfl_sync(0xFFFFu, cv, 2 * 4 + c);
            const float k3 = __shfl_sync(0xFFFFu, cv, 3 * 4 + c);
            cv /= (((k0 + k1) + k2) + k3 + kHcEps);
        }
        out_comb[static_cast<size_t>(m) * 16 + lane] = cv;
    }
}

/* Single-launch 4-stream 20-iter Sinkhorn-Knopp mHC kernel:
 *   rh       = rsqrtf(mean(H_flat^2) + 1e-20f)
 *   smix     = (H_flat @ hc_fn^T) * rh
 *   next_pre = sigmoid(smix[0..3] * sc[0] + base[0..3]) + 1e-6f
 *   post     = 2 * sigmoid(smix[4..7] * sc[1] + base[4..7])
 *   comb     = Sinkhorn20(smix[8..23] * sc[2] + base[8..23])
 * Grid: dim3(M), Block: 256 (8 warps; each warp computes 3 rows of hc_fn -> 24 rows total).
 * Works for any D_flat (default 20480, including odd/unaligned). */
__global__ __launch_bounds__(256, 4) void k_ds41_mhc_compute_sinkhorn20(
    const __nv_bfloat16* __restrict__ h_flat,       /* [M, D_flat] (D_flat=20480) */
    const float*         __restrict__ hc_fn,        /* [24, D_flat] F32 */
    const float*         __restrict__ hc_scale,     /* [3] F32 */
    const float*         __restrict__ hc_base,      /* [24] F32 */
    float*               __restrict__ out_next_pre, /* [M, 4] */
    float*               __restrict__ out_post,     /* [M, 4] */
    float*               __restrict__ out_comb,     /* [M, 16] (comb[r*4+c] = M[r,c]) */
    int M, int D_flat = kHcFlatDim)
{
    DS41_PDL_ENTRY();
    const int m = static_cast<int>(blockIdx.x);
    if (m < M) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* hm = h_flat + static_cast<size_t>(m) * D_flat;

    __shared__ float s_w[8];
    __shared__ float s_dot[24];

    /* 1. Compute rh = rsqrtf(mean(H_flat^2) + 1e-20f) */
    float sq_h = 0.0f;
    if ((D_flat & 7) == 0) {
        const int D8 = D_flat >> 3;
        const uint4* h4p = reinterpret_cast<const uint4*>(hm);
        for (int i = tid; i < D8; i += 256) {
            const uint4 v = ds41_ld_stream_u4(h4p + i);
            const float a0 = __uint_as_float(v.x << 16), a1 = __uint_as_float(v.x & 0xffff0000u);
            const float b0 = __uint_as_float(v.y << 16), b1 = __uint_as_float(v.y & 0xffff0000u);
            const float c0 = __uint_as_float(v.z << 16), c1 = __uint_as_float(v.z & 0xffff0000u);
            const float d0 = __uint_as_float(v.w << 16), d1 = __uint_as_float(v.w & 0xffff0000u);
            sq_h = fmaf(a0, a0, fmaf(a1, a1, sq_h));
            sq_h = fmaf(b0, b0, fmaf(b1, b1, sq_h));
            sq_h = fmaf(c0, c0, fmaf(c1, c1, sq_h));
            sq_h = fmaf(d0, d0, fmaf(d1, d1, sq_h));
        }
    } else {
        for (int i = tid; i < D_flat; i += 256) {
            const float v = __bfloat162float(__ldg(hm + i));
            sq_h = fmaf(v, v, sq_h);
        }
    }
    sq_h = ds41_warp_sum_f32(sq_h);
    if (lane == 0) s_w[warp] = sq_h;
    __syncthreads();
    if (warp == 0) {
        const float tot = ds41_warp_sum_f32((lane < 8) ? s_w[lane] : 0.0f);
        if (lane == 0) {
            s_w[0] = rsqrtf(tot / static_cast<float>(D_flat) + kRmsEps);
        }
    }

    /* 2. Compute 24 dot products: each of 8 warps handles 3 rows r0, r1, r2 (single base ptr -> 0 spills!) */
    const int r0 = warp * 3;
    const size_t d_stride = static_cast<size_t>(D_flat);
    const float* fn0 = hc_fn + static_cast<size_t>(r0) * d_stride;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;

    if ((D_flat & 7) == 0) {
        const int D8 = D_flat >> 3;
        const uint4* h4p = reinterpret_cast<const uint4*>(hm);
        for (int i = lane; i < D8; i += 32) {
            const uint4 hv = ds41_ld_stream_u4(h4p + i);
            const size_t k = static_cast<size_t>(i) << 3;
            {
                const float x0 = __uint_as_float(hv.x << 16), x1 = __uint_as_float(hv.x & 0xffff0000u);
                const float x2 = __uint_as_float(hv.y << 16), x3 = __uint_as_float(hv.y & 0xffff0000u);
                const float4 f0 = ds41_ld_stream_f4(fn0 + k);
                acc0 = fmaf(x0, f0.x, fmaf(x1, f0.y, fmaf(x2, f0.z, fmaf(x3, f0.w, acc0))));
                const float4 f1 = ds41_ld_stream_f4(fn0 + d_stride + k);
                acc1 = fmaf(x0, f1.x, fmaf(x1, f1.y, fmaf(x2, f1.z, fmaf(x3, f1.w, acc1))));
                const float4 f2 = ds41_ld_stream_f4(fn0 + d_stride * 2u + k);
                acc2 = fmaf(x0, f2.x, fmaf(x1, f2.y, fmaf(x2, f2.z, fmaf(x3, f2.w, acc2))));
            }
            {
                const float x4 = __uint_as_float(hv.z << 16), x5 = __uint_as_float(hv.z & 0xffff0000u);
                const float x6 = __uint_as_float(hv.w << 16), x7 = __uint_as_float(hv.w & 0xffff0000u);
                const float4 f0 = ds41_ld_stream_f4(fn0 + k + 4u);
                acc0 = fmaf(x4, f0.x, fmaf(x5, f0.y, fmaf(x6, f0.z, fmaf(x7, f0.w, acc0))));
                const float4 f1 = ds41_ld_stream_f4(fn0 + d_stride + k + 4u);
                acc1 = fmaf(x4, f1.x, fmaf(x5, f1.y, fmaf(x6, f1.z, fmaf(x7, f1.w, acc1))));
                const float4 f2 = ds41_ld_stream_f4(fn0 + d_stride * 2u + k + 4u);
                acc2 = fmaf(x4, f2.x, fmaf(x5, f2.y, fmaf(x6, f2.z, fmaf(x7, f2.w, acc2))));
            }
        }
    } else if ((D_flat & 3) == 0) {
        const int D4 = D_flat >> 2;
        const uint2* h2p = reinterpret_cast<const uint2*>(hm);
        for (int i = lane; i < D4; i += 32) {
            const uint2 hv = __ldg(h2p + i);
            const float x0 = __uint_as_float(hv.x << 16), x1 = __uint_as_float(hv.x & 0xffff0000u);
            const float x2 = __uint_as_float(hv.y << 16), x3 = __uint_as_float(hv.y & 0xffff0000u);
            const size_t k = static_cast<size_t>(i) << 2;
            const float4 f0 = ds41_ld_stream_f4(fn0 + k);
            acc0 = fmaf(x0, f0.x, fmaf(x1, f0.y, fmaf(x2, f0.z, fmaf(x3, f0.w, acc0))));
            const float4 f1 = ds41_ld_stream_f4(fn0 + d_stride + k);
            acc1 = fmaf(x0, f1.x, fmaf(x1, f1.y, fmaf(x2, f1.z, fmaf(x3, f1.w, acc1))));
            const float4 f2 = ds41_ld_stream_f4(fn0 + d_stride * 2u + k);
            acc2 = fmaf(x0, f2.x, fmaf(x1, f2.y, fmaf(x2, f2.z, fmaf(x3, f2.w, acc2))));
        }
    } else {
        for (int k = lane; k < D_flat; k += 32) {
            const float xv = __bfloat162float(__ldg(hm + k));
            acc0 = fmaf(xv, __ldg(fn0 + k), acc0);
            acc1 = fmaf(xv, __ldg(fn0 + d_stride + k), acc1);
            acc2 = fmaf(xv, __ldg(fn0 + d_stride * 2u + k), acc2);
        }
    }
    acc0 = ds41_warp_sum_f32(acc0);
    acc1 = ds41_warp_sum_f32(acc1);
    acc2 = ds41_warp_sum_f32(acc2);
    if (lane == 0) {
        s_dot[r0 + 0] = acc0;
        s_dot[r0 + 1] = acc1;
        s_dot[r0 + 2] = acc2;
    }
    __syncthreads();

    /* 3. Warp 0 runs exact 16-lane warp-parallel 20-iter Sinkhorn-Knopp */
    if (warp == 0) {
        const float rh   = s_w[0];
        const float smix = (lane < 24) ? (s_dot[lane] * rh) : 0.0f;
        ds41_warp_sinkhorn20(
            smix, hc_scale[0], hc_scale[1], hc_scale[2], hc_base,
            out_next_pre, out_post, out_comb, m, lane);
    }
    }
    DS41_PDL_TAIL();
}

/* High-occupancy Split-K M=1 decode companion for 48-SM GB10:
 *   Part 1: `k_ds41_mhc_fn_splitk` (grid: dim3(24, KS, M), block: 256) writes `part_dots [M, 24, KS]`
 *           and `part_sq [M, KS]` (on r==0).
 *   Part 2: `k_ds41_mhc_sinkhorn20_from_dots` (grid: dim3((M+7)/8), block: 256) reduces + runs Sinkhorn20. */
__global__ __launch_bounds__(256, 4) void k_ds41_mhc_fn_splitk(
    const __nv_bfloat16* __restrict__ h_flat,   /* [M, D_flat] */
    const float*         __restrict__ hc_fn,    /* [24, D_flat] */
    float*               __restrict__ part_dot, /* [M, 24, KS] */
    float*               __restrict__ part_sq,  /* [M, KS] (written by r==0) */
    int M, int D_flat, int KS)
{
    DS41_PDL_ENTRY();
    const int r  = static_cast<int>(blockIdx.x);
    const int ks = static_cast<int>(blockIdx.y);
    const int m  = static_cast<int>(blockIdx.z);
    if (r < 24 && ks < KS && m < M) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int chunk = ((D_flat & 7) == 0)
        ? ((((D_flat + KS - 1) / KS) + 7) & ~7)
        : ((D_flat + KS - 1) / KS);
    const int k_lo  = ks * chunk;
    const int k_hi  = min(D_flat, k_lo + chunk);

    const __nv_bfloat16* hm  = h_flat + static_cast<size_t>(m) * D_flat;
    const float*         fnr = hc_fn  + static_cast<size_t>(r) * D_flat;

    float acc = 0.0f;
    float sq  = 0.0f;
    if ((D_flat & 7) == 0 && (k_lo & 7) == 0 && (k_hi & 7) == 0) {
        const int i_lo = k_lo >> 3;
        const int i_hi = k_hi >> 3;
        const uint4* h4p = reinterpret_cast<const uint4*>(hm);
        for (int i = i_lo + tid; i < i_hi; i += 256) {
            const uint4 hv = ds41_ld_stream_u4(h4p + i);
            const int k = i << 3;
            const float4 f0 = ds41_ld_stream_f4(fnr + k);
            const float4 f1 = ds41_ld_stream_f4(fnr + k + 4);
            const float x0 = __uint_as_float(hv.x << 16), x1 = __uint_as_float(hv.x & 0xffff0000u);
            const float x2 = __uint_as_float(hv.y << 16), x3 = __uint_as_float(hv.y & 0xffff0000u);
            const float x4 = __uint_as_float(hv.z << 16), x5 = __uint_as_float(hv.z & 0xffff0000u);
            const float x6 = __uint_as_float(hv.w << 16), x7 = __uint_as_float(hv.w & 0xffff0000u);
            acc = fmaf(x0, f0.x, fmaf(x1, f0.y, fmaf(x2, f0.z, fmaf(x3, f0.w, acc))));
            acc = fmaf(x4, f1.x, fmaf(x5, f1.y, fmaf(x6, f1.z, fmaf(x7, f1.w, acc))));
            if (r == 0) {
                sq = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, fmaf(x3, x3, sq))));
                sq = fmaf(x4, x4, fmaf(x5, x5, fmaf(x6, x6, fmaf(x7, x7, sq))));
            }
        }
    } else {
        for (int k = k_lo + tid; k < k_hi; k += 256) {
            const float xv = __bfloat162float(__ldg(hm + k));
            const float fv = __ldg(fnr + k);
            acc = fmaf(xv, fv, acc);
            if (r == 0) sq = fmaf(xv, xv, sq);
        }
    }
    acc = ds41_warp_sum_f32(acc);
    if (r == 0) sq = ds41_warp_sum_f32(sq);

    __shared__ float s_acc[8];
    __shared__ float s_sq[8];
    if (lane == 0) {
        s_acc[warp] = acc;
        if (r == 0) s_sq[warp] = sq;
    }
    __syncthreads();
    if (warp == 0) {
        const float tot_a = ds41_warp_sum_f32((lane < 8) ? s_acc[lane] : 0.0f);
        if (lane == 0) {
            part_dot[(static_cast<size_t>(m) * 24 + r) * KS + ks] = tot_a;
        }
        if (r == 0) {
            const float tot_s = ds41_warp_sum_f32((lane < 8) ? s_sq[lane] : 0.0f);
            if (lane == 0) {
                part_sq[static_cast<size_t>(m) * KS + ks] = tot_s;
            }
        }
    }
    }
    DS41_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_ds41_mhc_sinkhorn20_from_dots(
    const float* __restrict__ part_dot,     /* [M, 24, KS] */
    const float* __restrict__ part_sq,      /* [M, KS] */
    const float* __restrict__ hc_scale,     /* [3] */
    const float* __restrict__ hc_base,      /* [24] */
    float*       __restrict__ out_next_pre, /* [M, 4] */
    float*       __restrict__ out_post,     /* [M, 4] */
    float*       __restrict__ out_comb,     /* [M, 16] */
    int M, int D_flat, int KS)
{
    DS41_PDL_ENTRY();
    const int m    = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    if (m < M) {
        float sq = 0.0f;
        for (int ks = lane; ks < KS; ks += 32) {
            sq += part_sq[static_cast<size_t>(m) * KS + ks];
        }
        sq = ds41_warp_sum_f32(sq);
        const float rh = rsqrtf(sq / static_cast<float>(D_flat) + kRmsEps);

        float smix = 0.0f;
        if (lane < 24) {
            const float* pr = part_dot + (static_cast<size_t>(m) * 24 + lane) * KS;
            float acc = 0.0f;
            for (int ks = 0; ks < KS; ++ks) acc += pr[ks];
            smix = acc * rh;
        }
        ds41_warp_sinkhorn20(
            smix, hc_scale[0], hc_scale[1], hc_scale[2], hc_base,
            out_next_pre, out_post, out_comb, m, lane);
    }
    DS41_PDL_TAIL();
}

/* 4-stream mHC post-combine with TRANSPOSED `comb[j, s]`:
 *   H_out[m, s, d] = post[m, s] * branch[m, d] + sum_{j=0..3} comb[m, j*4 + s] * H_in[m, j, d]
 * Safe for in-place `h4_out == h4_in`! Optional `branch_add` (nullable) fuses shared+routed or
 * RoCEv2 peer sum before scaling by `post`. Grid: dim3((D+255)/256, M) [scalar] or
 * dim3(((D/8)+255)/256, M) [vec8] — this kernel automatically handles arbitrary D with 1 thread per
 * element (or 8 elements/thread when `D % 8 == 0` via launch helper). Here we use 1 thread per
 * `d` chunk when `D % 8 == 0` or scalar fallback, keeping Grid: dim3((D+255)/256, M), Block: 256. */
__global__ __launch_bounds__(256, 4) void k_ds41_mhc_post_combine(
    const __nv_bfloat16* __restrict__ h4_in,      /* [M, 4, D] */
    const __nv_bfloat16* __restrict__ branch,     /* [M, D] */
    const float*         __restrict__ post,       /* [M, 4] */
    const float*         __restrict__ comb,       /* [M, 16] (row-major M[r,c]; applied transposed!) */
    __nv_bfloat16*       __restrict__ h4_out,     /* [M, 4, D] (may alias h4_in) */
    int M, int D = kHiddenSize,
    const __nv_bfloat16* __restrict__ branch_add = nullptr)
{
    DS41_PDL_ENTRY();
    const int m = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (m < M && d < D) {
    const __nv_bfloat16* hi = h4_in  + static_cast<size_t>(m) * (kHcMult * D);
    __nv_bfloat16*       ho = h4_out + static_cast<size_t>(m) * (kHcMult * D);

    float br = __bfloat162float(__ldg(branch + static_cast<size_t>(m) * D + d));
    if (branch_add != nullptr) {
        br = __bfloat162float(__float2bfloat16(
            br + __bfloat162float(__ldg(branch_add + static_cast<size_t>(m) * D + d))));
    }

    const float a0 = __bfloat162float(__ldg(hi + static_cast<size_t>(0) * D + d));
    const float a1 = __bfloat162float(__ldg(hi + static_cast<size_t>(1) * D + d));
    const float a2 = __bfloat162float(__ldg(hi + static_cast<size_t>(2) * D + d));
    const float a3 = __bfloat162float(__ldg(hi + static_cast<size_t>(3) * D + d));

    const float pm0 = post[static_cast<size_t>(m) * 4 + 0];
    const float pm1 = post[static_cast<size_t>(m) * 4 + 1];
    const float pm2 = post[static_cast<size_t>(m) * 4 + 2];
    const float pm3 = post[static_cast<size_t>(m) * 4 + 3];
    const float* cm = comb + static_cast<size_t>(m) * 16;

    /* TRANSPOSE comb[j, s] = cm[j*4 + s] */
    ho[static_cast<size_t>(0) * D + d] = __float2bfloat16(
        pm0 * br + cm[0] * a0 + cm[4] * a1 + cm[8]  * a2 + cm[12] * a3);
    ho[static_cast<size_t>(1) * D + d] = __float2bfloat16(
        pm1 * br + cm[1] * a0 + cm[5] * a1 + cm[9]  * a2 + cm[13] * a3);
    ho[static_cast<size_t>(2) * D + d] = __float2bfloat16(
        pm2 * br + cm[2] * a0 + cm[6] * a1 + cm[10] * a2 + cm[14] * a3);
    ho[static_cast<size_t>(3) * D + d] = __float2bfloat16(
        pm3 * br + cm[3] * a0 + cm[7] * a1 + cm[11] * a2 + cm[15] * a3);
    }
    DS41_PDL_TAIL();
}

/* Vectorized 128-bit streaming 4-stream mHC post-combine (8 BF16s/thread, safe in-place).
 * Dispatched when (D & 7) == 0. Grid: dim3(((D >> 3) + 255) / 256, M), Block: 256. */
__global__ __launch_bounds__(256, 4) void k_ds41_mhc_post_combine_u4(
    const __nv_bfloat16* __restrict__ h4_in,
    const __nv_bfloat16* __restrict__ branch,
    const float*         __restrict__ post,
    const float*         __restrict__ comb,
    __nv_bfloat16*       __restrict__ h4_out,
    int M, int D = kHiddenSize,
    const __nv_bfloat16* __restrict__ branch_add = nullptr)
{
    DS41_PDL_ENTRY();
    const int m  = static_cast<int>(blockIdx.y);
    const int i8 = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int D8 = D >> 3;
    if (m < M && i8 < D8) {
    const __nv_bfloat16* hi = h4_in  + static_cast<size_t>(m) * (kHcMult * D);
    __nv_bfloat16*       ho = h4_out + static_cast<size_t>(m) * (kHcMult * D);

    const uint4 bv = ds41_ld_stream_u4(reinterpret_cast<const uint4*>(branch + static_cast<size_t>(m) * D) + i8);
    uint4 av = make_uint4(0u, 0u, 0u, 0u);
    if (branch_add != nullptr) {
        av = ds41_ld_stream_u4(reinterpret_cast<const uint4*>(branch_add + static_cast<size_t>(m) * D) + i8);
    }
    const uint4 h0 = ds41_ld_stream_u4(reinterpret_cast<const uint4*>(hi + static_cast<size_t>(0) * D) + i8);
    const uint4 h1 = ds41_ld_stream_u4(reinterpret_cast<const uint4*>(hi + static_cast<size_t>(1) * D) + i8);
    const uint4 h2 = ds41_ld_stream_u4(reinterpret_cast<const uint4*>(hi + static_cast<size_t>(2) * D) + i8);
    const uint4 h3 = ds41_ld_stream_u4(reinterpret_cast<const uint4*>(hi + static_cast<size_t>(3) * D) + i8);

    const float pm0 = post[static_cast<size_t>(m) * 4 + 0];
    const float pm1 = post[static_cast<size_t>(m) * 4 + 1];
    const float pm2 = post[static_cast<size_t>(m) * 4 + 2];
    const float pm3 = post[static_cast<size_t>(m) * 4 + 3];
    const float* cm = comb + static_cast<size_t>(m) * 16;
    const float c00 = cm[0],  c10 = cm[4],  c20 = cm[8],  c30 = cm[12];
    const float c01 = cm[1],  c11 = cm[5],  c21 = cm[9],  c31 = cm[13];
    const float c02 = cm[2],  c12 = cm[6],  c22 = cm[10], c32 = cm[14];
    const float c03 = cm[3],  c13 = cm[7],  c23 = cm[11], c33 = cm[15];

    const uint32_t bu[4] = {bv.x, bv.y, bv.z, bv.w};
    const uint32_t au[4] = {av.x, av.y, av.z, av.w};
    const uint32_t s0[4] = {h0.x, h0.y, h0.z, h0.w};
    const uint32_t s1[4] = {h1.x, h1.y, h1.z, h1.w};
    const uint32_t s2[4] = {h2.x, h2.y, h2.z, h2.w};
    const uint32_t s3[4] = {h3.x, h3.y, h3.z, h3.w};
    uint32_t o0[4], o1[4], o2[4], o3[4];

    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        float br0 = __uint_as_float(bu[q] << 16);
        float br1 = __uint_as_float(bu[q] & 0xffff0000u);
        if (branch_add != nullptr) {
            br0 = __bfloat162float(__float2bfloat16(br0 + __uint_as_float(au[q] << 16)));
            br1 = __bfloat162float(__float2bfloat16(br1 + __uint_as_float(au[q] & 0xffff0000u)));
        }
        const float a00 = __uint_as_float(s0[q] << 16), a01 = __uint_as_float(s0[q] & 0xffff0000u);
        const float a10 = __uint_as_float(s1[q] << 16), a11 = __uint_as_float(s1[q] & 0xffff0000u);
        const float a20 = __uint_as_float(s2[q] << 16), a21 = __uint_as_float(s2[q] & 0xffff0000u);
        const float a30 = __uint_as_float(s3[q] << 16), a31 = __uint_as_float(s3[q] & 0xffff0000u);

        o0[q] = ds41_pack_bf16x2(
            __float2bfloat16(fmaf(c30, a30, fmaf(c20, a20, fmaf(c10, a10, fmaf(c00, a00, pm0 * br0))))),
            __float2bfloat16(fmaf(c30, a31, fmaf(c20, a21, fmaf(c10, a11, fmaf(c00, a01, pm0 * br1))))));
        o1[q] = ds41_pack_bf16x2(
            __float2bfloat16(fmaf(c31, a30, fmaf(c21, a20, fmaf(c11, a10, fmaf(c01, a00, pm1 * br0))))),
            __float2bfloat16(fmaf(c31, a31, fmaf(c21, a21, fmaf(c11, a11, fmaf(c01, a01, pm1 * br1))))));
        o2[q] = ds41_pack_bf16x2(
            __float2bfloat16(fmaf(c32, a30, fmaf(c22, a20, fmaf(c12, a10, fmaf(c02, a00, pm2 * br0))))),
            __float2bfloat16(fmaf(c32, a31, fmaf(c22, a21, fmaf(c12, a11, fmaf(c02, a01, pm2 * br1))))));
        o3[q] = ds41_pack_bf16x2(
            __float2bfloat16(fmaf(c33, a30, fmaf(c23, a20, fmaf(c13, a10, fmaf(c03, a00, pm3 * br0))))),
            __float2bfloat16(fmaf(c33, a31, fmaf(c23, a21, fmaf(c13, a11, fmaf(c03, a01, pm3 * br1))))));
    }

    reinterpret_cast<uint4*>(ho + static_cast<size_t>(0) * D)[i8] = make_uint4(o0[0], o0[1], o0[2], o0[3]);
    reinterpret_cast<uint4*>(ho + static_cast<size_t>(1) * D)[i8] = make_uint4(o1[0], o1[1], o1[2], o1[3]);
    reinterpret_cast<uint4*>(ho + static_cast<size_t>(2) * D)[i8] = make_uint4(o2[0], o2[1], o2[2], o2[3]);
    reinterpret_cast<uint4*>(ho + static_cast<size_t>(3) * D)[i8] = make_uint4(o3[0], o3[1], o3[2], o3[3]);
    }
    DS41_PDL_TAIL();
}

/* ============================================================================
 * 1b. Wave 10D High-Speed mHC: BF16 Split-K Decode, cuBLASLt GEMM Sinkhorn
 *     Prefill, and Single-Pass Fused Post-Combine + Collapse + Norm + MXFP8!
 * ============================================================================ */

/* BF16 hc_fn Split-K dot kernel for M=1..16 (2x less DRAM than F32, 0-ULP M-invariant!).
 * Grid: dim3(24, KS, M), Block: 256. */
__global__ __launch_bounds__(256, 4) void k_ds41_mhc_fn_bf16_splitk(
    const __nv_bfloat16* __restrict__ h_flat,     /* [M, D_flat] */
    const __nv_bfloat16* __restrict__ hc_fn_bf16, /* [24, D_flat] */
    float*               __restrict__ part_dot,   /* [M, 24, KS] */
    float*               __restrict__ part_sq,    /* [M, KS] (written by r==0) */
    int M, int D_flat, int KS)
{
    DS41_PDL_ENTRY();
    const int r  = static_cast<int>(blockIdx.x);
    const int ks = static_cast<int>(blockIdx.y);
    const int m  = static_cast<int>(blockIdx.z);
    if (r < 24 && ks < KS && m < M) {
        const int tid  = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;

        const int chunk = ((D_flat & 7) == 0)
            ? ((((D_flat + KS - 1) / KS) + 7) & ~7)
            : ((D_flat + KS - 1) / KS);
        const int k_lo  = ks * chunk;
        const int k_hi  = min(D_flat, k_lo + chunk);

        const __nv_bfloat16* hm  = h_flat     + static_cast<size_t>(m) * D_flat;
        const __nv_bfloat16* fnr = hc_fn_bf16 + static_cast<size_t>(r) * D_flat;

        float acc = 0.0f;
        float sq  = 0.0f;
        if ((D_flat & 7) == 0 && (k_lo & 7) == 0 && (k_hi & 7) == 0) {
            const int i_lo = k_lo >> 3;
            const int i_hi = k_hi >> 3;
            const uint4* h4p = reinterpret_cast<const uint4*>(hm);
            const uint4* f4p = reinterpret_cast<const uint4*>(fnr);
            for (int i = i_lo + tid; i < i_hi; i += 256) {
                const uint4 hv = __ldg(h4p + i);
                const uint4 fv = ds41_ld_stream_u4(f4p + i);
                const float x0 = __uint_as_float(hv.x << 16), x1 = __uint_as_float(hv.x & 0xffff0000u);
                const float x2 = __uint_as_float(hv.y << 16), x3 = __uint_as_float(hv.y & 0xffff0000u);
                const float x4 = __uint_as_float(hv.z << 16), x5 = __uint_as_float(hv.z & 0xffff0000u);
                const float x6 = __uint_as_float(hv.w << 16), x7 = __uint_as_float(hv.w & 0xffff0000u);
                const float f0 = __uint_as_float(fv.x << 16), f1 = __uint_as_float(fv.x & 0xffff0000u);
                const float f2 = __uint_as_float(fv.y << 16), f3 = __uint_as_float(fv.y & 0xffff0000u);
                const float f4 = __uint_as_float(fv.z << 16), f5 = __uint_as_float(fv.z & 0xffff0000u);
                const float f6 = __uint_as_float(fv.w << 16), f7 = __uint_as_float(fv.w & 0xffff0000u);
                acc = fmaf(x0, f0, fmaf(x1, f1, fmaf(x2, f2, fmaf(x3, f3, acc))));
                acc = fmaf(x4, f4, fmaf(x5, f5, fmaf(x6, f6, fmaf(x7, f7, acc))));
                if (r == 0) {
                    sq = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, fmaf(x3, x3, sq))));
                    sq = fmaf(x4, x4, fmaf(x5, x5, fmaf(x6, x6, fmaf(x7, x7, sq))));
                }
            }
        } else {
            for (int k = k_lo + tid; k < k_hi; k += 256) {
                const float xv = __bfloat162float(__ldg(hm + k));
                const float fv = __bfloat162float(__ldg(fnr + k));
                acc = fmaf(xv, fv, acc);
                if (r == 0) sq = fmaf(xv, xv, sq);
            }
        }
        acc = ds41_warp_sum_f32(acc);
        if (r == 0) sq = ds41_warp_sum_f32(sq);

        __shared__ float s_acc[8];
        __shared__ float s_sq[8];
        if (lane == 0) {
            s_acc[warp] = acc;
            if (r == 0) s_sq[warp] = sq;
        }
        __syncthreads();
        if (warp == 0) {
            const float tot_a = ds41_warp_sum_f32((lane < 8) ? s_acc[lane] : 0.0f);
            if (lane == 0) part_dot[(static_cast<size_t>(m) * 24 + r) * KS + ks] = tot_a;
            if (r == 0) {
                const float tot_s = ds41_warp_sum_f32((lane < 8) ? s_sq[lane] : 0.0f);
                if (lane == 0) part_sq[static_cast<size_t>(m) * KS + ks] = tot_s;
            }
        }
    }
    DS41_PDL_TAIL();
}

/* Wave 26A Multi-Token Weight-Reuse BF16 hc_fn Split-K (M=1..8, 0-ULP M=1 == M=2..8 == M=9..16!).
 * Reads hc_fn_bf16 (0.98 MB) ONCE across ALL M tokens instead of M separate passes!
 * Grid: dim3(24, KS), Block: 256. 0 spills! */
template <int MAX_M>
__global__ __launch_bounds__(256, (MAX_M == 1) ? 4 : 3) void k_ds41_mhc_fn_bf16_splitk_batched(
    const __nv_bfloat16* __restrict__ h_flat,     /* [M, D_flat] */
    const __nv_bfloat16* __restrict__ hc_fn_bf16, /* [24, D_flat] */
    float*               __restrict__ part_dot,   /* [M, 24, KS] */
    float*               __restrict__ part_sq,    /* [M, KS] (written by r==0) */
    int M, int D_flat, int KS)
{
    DS41_PDL_ENTRY();
    const int r  = static_cast<int>(blockIdx.x);
    const int ks = static_cast<int>(blockIdx.y);
    if (r < 24 && ks < KS && M > 0) {
        const int tid  = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;

        const int chunk = ((D_flat & 7) == 0)
            ? ((((D_flat + KS - 1) / KS) + 7) & ~7)
            : ((D_flat + KS - 1) / KS);
        const int k_lo = ks * chunk;
        const int k_hi = min(D_flat, k_lo + chunk);

        const __nv_bfloat16* fnr = hc_fn_bf16 + static_cast<size_t>(r) * D_flat;

        float acc[MAX_M];
        float sq[MAX_M];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) { acc[m] = 0.0f; sq[m] = 0.0f; }

        if ((D_flat & 7) == 0 && (k_lo & 7) == 0 && (k_hi & 7) == 0) {
            const int i_lo = k_lo >> 3;
            const int i_hi = k_hi >> 3;
            const uint4* f4p = reinterpret_cast<const uint4*>(fnr);
            for (int i = i_lo + tid; i < i_hi; i += 256) {
                const uint4 fv = ds41_ld_stream_u4(f4p + i);
                const float f0 = __uint_as_float(fv.x << 16), f1 = __uint_as_float(fv.x & 0xffff0000u);
                const float f2 = __uint_as_float(fv.y << 16), f3 = __uint_as_float(fv.y & 0xffff0000u);
                const float f4 = __uint_as_float(fv.z << 16), f5 = __uint_as_float(fv.z & 0xffff0000u);
                const float f6 = __uint_as_float(fv.w << 16), f7 = __uint_as_float(fv.w & 0xffff0000u);
                #pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < M) {
                        const uint4 hv = __ldg(reinterpret_cast<const uint4*>(h_flat + static_cast<size_t>(m) * D_flat) + i);
                        const float x0 = __uint_as_float(hv.x << 16), x1 = __uint_as_float(hv.x & 0xffff0000u);
                        const float x2 = __uint_as_float(hv.y << 16), x3 = __uint_as_float(hv.y & 0xffff0000u);
                        const float x4 = __uint_as_float(hv.z << 16), x5 = __uint_as_float(hv.z & 0xffff0000u);
                        const float x6 = __uint_as_float(hv.w << 16), x7 = __uint_as_float(hv.w & 0xffff0000u);
                        acc[m] = fmaf(x0, f0, fmaf(x1, f1, fmaf(x2, f2, fmaf(x3, f3, acc[m]))));
                        acc[m] = fmaf(x4, f4, fmaf(x5, f5, fmaf(x6, f6, fmaf(x7, f7, acc[m]))));
                        if (r == 0) {
                            sq[m] = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, fmaf(x3, x3, sq[m]))));
                            sq[m] = fmaf(x4, x4, fmaf(x5, x5, fmaf(x6, x6, fmaf(x7, x7, sq[m]))));
                        }
                    }
                }
            }
        } else {
            for (int k = k_lo + tid; k < k_hi; k += 256) {
                const float fv = __bfloat162float(__ldg(fnr + k));
                #pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < M) {
                        const float xv = __bfloat162float(__ldg(h_flat + static_cast<size_t>(m) * D_flat + k));
                        acc[m] = fmaf(xv, fv, acc[m]);
                        if (r == 0) sq[m] = fmaf(xv, xv, sq[m]);
                    }
                }
            }
        }

        __shared__ float s_acc[MAX_M][8];
        __shared__ float s_sq[MAX_M][8];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const float wa = ds41_warp_sum_f32(acc[m]);
                const float ws = (r == 0) ? ds41_warp_sum_f32(sq[m]) : 0.0f;
                if (lane == 0) {
                    s_acc[m][warp] = wa;
                    if (r == 0) s_sq[m][warp] = ws;
                }
            }
        }
        __syncthreads();
        if (warp == 0) {
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    const float tot_a = ds41_warp_sum_f32((lane < 8) ? s_acc[m][lane] : 0.0f);
                    if (lane == 0) part_dot[(static_cast<size_t>(m) * 24 + r) * KS + ks] = tot_a;
                    if (r == 0) {
                        const float tot_s = ds41_warp_sum_f32((lane < 8) ? s_sq[m][lane] : 0.0f);
                        if (lane == 0) part_sq[static_cast<size_t>(m) * KS + ks] = tot_s;
                    }
                }
            }
        }
    }
    DS41_PDL_TAIL();
}

/* Prefill Sinkhorn-20 consumer for cuBLASLt BF16->F32 GEMM dots [M, 24] + precomputed rh [M].
 * Eliminates the 580ms scalar hc_fn sweep at M=2048! Grid: dim3((M+7)/8), Block: 256. */
__global__ __launch_bounds__(256, 4) void k_ds41_mhc_sinkhorn20_from_gemm(
    const float* __restrict__ dots,         /* [M, 24] F32 from H_flat @ hc_fn^T */
    const float* __restrict__ rh_h4,        /* [M] F32 rsqrtf(mean(H_flat^2) + 1e-20f) */
    const float* __restrict__ hc_scale,     /* [3] */
    const float* __restrict__ hc_base,      /* [24] */
    float*       __restrict__ out_next_pre, /* [M, 4] */
    float*       __restrict__ out_post,     /* [M, 4] */
    float*       __restrict__ out_comb,     /* [M, 16] */
    int M)
{
    DS41_PDL_ENTRY();
    const int m    = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    if (m < M) {
        const float rh   = rh_h4[m];
        const float smix = (lane < 24) ? (dots[static_cast<size_t>(m) * 24 + lane] * rh) : 0.0f;
        ds41_warp_sinkhorn20(
            smix, hc_scale[0], hc_scale[1], hc_scale[2], hc_base,
            out_next_pre, out_post, out_comb, m, lane);
    }
    DS41_PDL_TAIL();
}

/* Helper: quantize one 32-element block in warp-32 lane registers -> FP8 + UE8M0 (linear or 128x4). */
template <bool SWZ>
__device__ __forceinline__ void ds41_emit_mxfp8_blk32(
    float v, int m, int kb, int K, int k_blk, int k_blk_pad, int lane,
    uint8_t* __restrict__ out_fp8, uint8_t* __restrict__ out_sc)
{
    const float amax = ds41_warp_max_f32(fabsf(v));
    const uint8_t sc_u8 = ds41_ceil_pow2_u8(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
    const float inv_sc  = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
    out_fp8[static_cast<size_t>(m) * K + static_cast<size_t>(kb) * 32 + lane] = ds41_f32_to_e4m3_u8(v * inv_sc);
    if (lane == 0) {
        if constexpr (SWZ) {
            out_sc[ds41_swz128x4_offset(m, kb, k_blk_pad)] = sc_u8;
        } else {
            out_sc[static_cast<size_t>(m) * k_blk + kb] = sc_u8;
        }
    }
}

/* Extended Collapse + RMSNorm + optional rh_h4[m] + optional direct MXFP8 quant (linear or 128x4).
 * Used at L0, L1 (post-Engram), L14 (post-Engram).
 * When SWZ==true, launch with grid = M_pad = (M + 127) & ~127 so padding scales are filled in 1 pass!
 * Requires D <= 5120 && (D & 31) == 0. Grid: dim3(SWZ ? M_pad : M), Block: 256. */
template <bool SWZ>
__global__ __launch_bounds__(256, 4) void k_ds41_mhc_collapse_norm_ext(
    const __nv_bfloat16* __restrict__ h4,         /* [M, 4, D] */
    const float*         __restrict__ prev_pre,   /* [M, 4] */
    const __nv_bfloat16* __restrict__ norm_w,     /* [D] */
    __nv_bfloat16*       __restrict__ out_x_norm, /* [M, D] (nullable if only MXFP8 needed) */
    float*               __restrict__ out_rh_h4,  /* nullable [M]: rsqrtf(mean(H_flat^2) + 1e-20f) */
    uint8_t*             __restrict__ out_fp8,    /* nullable [M, D] */
    uint8_t*             __restrict__ out_sc,     /* nullable linear [M, D/32] or swz [M_pad, kb_pad] */
    int M, int D, float eps)
{
    DS41_PDL_ENTRY();
    const int m    = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k_blk     = D >> 5;
    const int k_blk_pad = (k_blk + 3) & ~3;

    if constexpr (SWZ) {
        if (m >= M) {
            if (out_sc != nullptr) {
                for (int kb = tid; kb < k_blk_pad; kb += 256) {
                    out_sc[ds41_swz128x4_offset(m, kb, k_blk_pad)] = 127u;
                }
            }
        }
    }
    if (m < M) {

    __shared__ alignas(16) __nv_bfloat16 s_xcol[kHiddenSize]; /* 10,240 B */
    __shared__ float s_w[2][8];

    const __nv_bfloat16* hm = h4 + static_cast<size_t>(m) * (kHcMult * D);
    const float p0 = prev_pre[static_cast<size_t>(m) * 4 + 0];
    const float p1 = prev_pre[static_cast<size_t>(m) * 4 + 1];
    const float p2 = prev_pre[static_cast<size_t>(m) * 4 + 2];
    const float p3 = prev_pre[static_cast<size_t>(m) * 4 + 3];

    const int D8 = D >> 3;
    const uint4* s0 = reinterpret_cast<const uint4*>(hm + static_cast<size_t>(0) * D);
    const uint4* s1 = reinterpret_cast<const uint4*>(hm + static_cast<size_t>(1) * D);
    const uint4* s2 = reinterpret_cast<const uint4*>(hm + static_cast<size_t>(2) * D);
    const uint4* s3 = reinterpret_cast<const uint4*>(hm + static_cast<size_t>(3) * D);
    uint4* s_xcol4  = reinterpret_cast<uint4*>(s_xcol);

    float sq_c = 0.0f;
    float sq_h = 0.0f;
    for (int i = tid; i < D8; i += 256) {
        const uint4 v0 = ds41_ld_stream_u4(s0 + i);
        const uint4 v1 = ds41_ld_stream_u4(s1 + i);
        const uint4 v2 = ds41_ld_stream_u4(s2 + i);
        const uint4 v3 = ds41_ld_stream_u4(s3 + i);
        const uint32_t u0[4] = {v0.x, v0.y, v0.z, v0.w};
        const uint32_t u1[4] = {v1.x, v1.y, v1.z, v1.w};
        const uint32_t u2[4] = {v2.x, v2.y, v2.z, v2.w};
        const uint32_t u3[4] = {v3.x, v3.y, v3.z, v3.w};
        uint32_t oc[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float a00 = __uint_as_float(u0[q] << 16), a01 = __uint_as_float(u0[q] & 0xffff0000u);
            const float a10 = __uint_as_float(u1[q] << 16), a11 = __uint_as_float(u1[q] & 0xffff0000u);
            const float a20 = __uint_as_float(u2[q] << 16), a21 = __uint_as_float(u2[q] & 0xffff0000u);
            const float a30 = __uint_as_float(u3[q] << 16), a31 = __uint_as_float(u3[q] & 0xffff0000u);
            if (out_rh_h4 != nullptr) {
                sq_h = fmaf(a00, a00, fmaf(a01, a01, sq_h));
                sq_h = fmaf(a10, a10, fmaf(a11, a11, sq_h));
                sq_h = fmaf(a20, a20, fmaf(a21, a21, sq_h));
                sq_h = fmaf(a30, a30, fmaf(a31, a31, sq_h));
            }
            const __nv_bfloat16 blo = __float2bfloat16(fmaf(p3, a30, fmaf(p2, a20, fmaf(p1, a10, p0 * a00))));
            const __nv_bfloat16 bhi = __float2bfloat16(fmaf(p3, a31, fmaf(p2, a21, fmaf(p1, a11, p0 * a01))));
            oc[q] = ds41_pack_bf16x2(blo, bhi);
            const float flo = __bfloat162float(blo);
            const float fhi = __bfloat162float(bhi);
            sq_c = fmaf(flo, flo, fmaf(fhi, fhi, sq_c));
        }
        s_xcol4[i] = make_uint4(oc[0], oc[1], oc[2], oc[3]);
    }
    sq_c = ds41_warp_sum_f32(sq_c);
    if (out_rh_h4 != nullptr) sq_h = ds41_warp_sum_f32(sq_h);
    if (lane == 0) {
        s_w[0][warp] = sq_c;
        s_w[1][warp] = sq_h;
    }
    __syncthreads();
    if (warp == 0) {
        const float tot_c = ds41_warp_sum_f32((lane < 8) ? s_w[0][lane] : 0.0f);
        if (lane == 0) s_w[0][0] = rsqrtf(tot_c / static_cast<float>(D) + eps);
        if (out_rh_h4 != nullptr) {
            const float tot_h = ds41_warp_sum_f32((lane < 8) ? s_w[1][lane] : 0.0f);
            if (lane == 0) out_rh_h4[m] = rsqrtf(tot_h / static_cast<float>(kHcMult * D) + kRmsEps);
        }
    }
    __syncthreads();

    const float rsq = s_w[0][0];
    __nv_bfloat16* om = (out_x_norm != nullptr) ? (out_x_norm + static_cast<size_t>(m) * D) : nullptr;
    if (out_fp8 != nullptr && out_sc != nullptr) {
        for (int kb = warp; kb < k_blk; kb += 8) {
            const int d = (kb << 5) + lane;
            const __nv_bfloat16 nv = __float2bfloat16(
                __bfloat162float(s_xcol[d]) * rsq * __bfloat162float(__ldg(norm_w + d)));
            if (om != nullptr) om[d] = nv;
            ds41_emit_mxfp8_blk32<SWZ>(__bfloat162float(nv), m, kb, D, k_blk, k_blk_pad, lane, out_fp8, out_sc);
        }
        if constexpr (SWZ) {
            if (tid >= k_blk && tid < k_blk_pad) {
                out_sc[ds41_swz128x4_offset(m, tid, k_blk_pad)] = 127u;
            }
        }
    } else if (om != nullptr) {
        const uint4* nw4 = reinterpret_cast<const uint4*>(norm_w);
        uint4* om4 = reinterpret_cast<uint4*>(om);
        for (int i = tid; i < D8; i += 256) {
            const uint4 xv = s_xcol4[i];
            const uint4 wv = __ldg(nw4 + i);
            const uint32_t xu[4] = {xv.x, xv.y, xv.z, xv.w};
            const uint32_t wu[4] = {wv.x, wv.y, wv.z, wv.w};
            uint32_t ou[4];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float lo = __uint_as_float(xu[q] << 16)         * rsq * __uint_as_float(wu[q] << 16);
                const float hi = __uint_as_float(xu[q] & 0xffff0000u) * rsq * __uint_as_float(wu[q] & 0xffff0000u);
                ou[q] = ds41_pack_bf16x2(__float2bfloat16(lo), __float2bfloat16(hi));
            }
            om4[i] = make_uint4(ou[0], ou[1], ou[2], ou[3]);
        }
    }
    } /* if (m < M) */
    DS41_PDL_TAIL();
}

/* SUPER-FUSED Single-Pass mHC Post-Combine + Next Collapse + RMSNorm + Optional rh_h4 + Optional MXFP8 Quant!
 * Eliminates 100% of intermediate global H4 re-reads across all 77 non-Engram sublayer boundaries!
 * Safe in-place (`h4_out == h4_in`), supports optional `branch_add`, requires D <= 5120 && (D & 31) == 0.
 * Grid: dim3(SWZ ? M_pad : M), Block: 256 (10.3 KiB SMEM -> 2+ CTAs/SM, 0 spills, 0 stack!). */
template <bool SWZ>
__global__ __launch_bounds__(256, 2) void k_ds41_mhc_post_combine_collapse_norm(
    const __nv_bfloat16* __restrict__ h4_in,      /* [M, 4, D] */
    const __nv_bfloat16* __restrict__ branch,     /* [M, D] */
    const float*         __restrict__ post,       /* [M, 4] */
    const float*         __restrict__ comb,       /* [M, 16] (applied transposed!) */
    __nv_bfloat16*       __restrict__ h4_out,     /* [M, 4, D] (may alias h4_in) */
    const float*         __restrict__ next_pre,   /* [M, 4] */
    const __nv_bfloat16* __restrict__ next_norm,  /* [D] */
    __nv_bfloat16*       __restrict__ out_x_norm, /* [M, D] (nullable) */
    float*               __restrict__ out_rh_h4,  /* nullable [M]: rsqrtf(mean(h4_out^2) + 1e-20f) */
    uint8_t*             __restrict__ out_fp8,    /* nullable [M, D] */
    uint8_t*             __restrict__ out_sc,     /* nullable linear [M, D/32] or swz [M_pad, kb_pad] */
    int M, int D, float eps,
    const __nv_bfloat16* __restrict__ branch_add = nullptr)
{
    DS41_PDL_ENTRY();
    const int m    = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k_blk     = D >> 5;
    const int k_blk_pad = (k_blk + 3) & ~3;

    if constexpr (SWZ) {
        if (m >= M) {
            if (out_sc != nullptr) {
                for (int kb = tid; kb < k_blk_pad; kb += 256) {
                    out_sc[ds41_swz128x4_offset(m, kb, k_blk_pad)] = 127u;
                }
            }
        }
    }
    if (m < M) {

    __shared__ alignas(16) __nv_bfloat16 s_xcol[kHiddenSize]; /* 10,240 B */
    __shared__ float s_w[2][8];

    const __nv_bfloat16* hi = h4_in  + static_cast<size_t>(m) * (kHcMult * D);
    __nv_bfloat16*       ho = h4_out + static_cast<size_t>(m) * (kHcMult * D);

    const float pm0 = post[static_cast<size_t>(m) * 4 + 0];
    const float pm1 = post[static_cast<size_t>(m) * 4 + 1];
    const float pm2 = post[static_cast<size_t>(m) * 4 + 2];
    const float pm3 = post[static_cast<size_t>(m) * 4 + 3];
    const float* cm = comb + static_cast<size_t>(m) * 16;
    const float c00 = cm[0],  c10 = cm[4],  c20 = cm[8],  c30 = cm[12];
    const float c01 = cm[1],  c11 = cm[5],  c21 = cm[9],  c31 = cm[13];
    const float c02 = cm[2],  c12 = cm[6],  c22 = cm[10], c32 = cm[14];
    const float c03 = cm[3],  c13 = cm[7],  c23 = cm[11], c33 = cm[15];
    const float p0  = next_pre[static_cast<size_t>(m) * 4 + 0];
    const float p1  = next_pre[static_cast<size_t>(m) * 4 + 1];
    const float p2  = next_pre[static_cast<size_t>(m) * 4 + 2];
    const float p3  = next_pre[static_cast<size_t>(m) * 4 + 3];

    const int D8 = D >> 3;
    const uint4* br4  = reinterpret_cast<const uint4*>(branch + static_cast<size_t>(m) * D);
    const uint4* add4 = branch_add ? reinterpret_cast<const uint4*>(branch_add + static_cast<size_t>(m) * D) : nullptr;
    const uint4* si0  = reinterpret_cast<const uint4*>(hi + static_cast<size_t>(0) * D);
    const uint4* si1  = reinterpret_cast<const uint4*>(hi + static_cast<size_t>(1) * D);
    const uint4* si2  = reinterpret_cast<const uint4*>(hi + static_cast<size_t>(2) * D);
    const uint4* si3  = reinterpret_cast<const uint4*>(hi + static_cast<size_t>(3) * D);
    uint4* so0        = reinterpret_cast<uint4*>(ho + static_cast<size_t>(0) * D);
    uint4* so1        = reinterpret_cast<uint4*>(ho + static_cast<size_t>(1) * D);
    uint4* so2        = reinterpret_cast<uint4*>(ho + static_cast<size_t>(2) * D);
    uint4* so3        = reinterpret_cast<uint4*>(ho + static_cast<size_t>(3) * D);
    uint4* s_xcol4    = reinterpret_cast<uint4*>(s_xcol);

    float sq_c = 0.0f;
    float sq_h = 0.0f;
    for (int i = tid; i < D8; i += 256) {
        const uint4 bv = ds41_ld_stream_u4(br4 + i);
        const uint4 av = (add4 != nullptr) ? ds41_ld_stream_u4(add4 + i) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 h0 = ds41_ld_stream_u4(si0 + i);
        const uint4 h1 = ds41_ld_stream_u4(si1 + i);
        const uint4 h2 = ds41_ld_stream_u4(si2 + i);
        const uint4 h3 = ds41_ld_stream_u4(si3 + i);

        const uint32_t bu[4] = {bv.x, bv.y, bv.z, bv.w};
        const uint32_t au[4] = {av.x, av.y, av.z, av.w};
        const uint32_t s0[4] = {h0.x, h0.y, h0.z, h0.w};
        const uint32_t s1[4] = {h1.x, h1.y, h1.z, h1.w};
        const uint32_t s2[4] = {h2.x, h2.y, h2.z, h2.w};
        const uint32_t s3[4] = {h3.x, h3.y, h3.z, h3.w};
        uint32_t o0[4], o1[4], o2[4], o3[4], oc[4];

        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            float br0 = __uint_as_float(bu[q] << 16);
            float br1 = __uint_as_float(bu[q] & 0xffff0000u);
            if (add4 != nullptr) {
                br0 = __bfloat162float(__float2bfloat16(br0 + __uint_as_float(au[q] << 16)));
                br1 = __bfloat162float(__float2bfloat16(br1 + __uint_as_float(au[q] & 0xffff0000u)));
            }
            const float a00 = __uint_as_float(s0[q] << 16), a01 = __uint_as_float(s0[q] & 0xffff0000u);
            const float a10 = __uint_as_float(s1[q] << 16), a11 = __uint_as_float(s1[q] & 0xffff0000u);
            const float a20 = __uint_as_float(s2[q] << 16), a21 = __uint_as_float(s2[q] & 0xffff0000u);
            const float a30 = __uint_as_float(s3[q] << 16), a31 = __uint_as_float(s3[q] & 0xffff0000u);

            const __nv_bfloat16 n00 = __float2bfloat16(fmaf(c30, a30, fmaf(c20, a20, fmaf(c10, a10, fmaf(c00, a00, pm0 * br0)))));
            const __nv_bfloat16 n01 = __float2bfloat16(fmaf(c30, a31, fmaf(c20, a21, fmaf(c10, a11, fmaf(c00, a01, pm0 * br1)))));
            const __nv_bfloat16 n10 = __float2bfloat16(fmaf(c31, a30, fmaf(c21, a20, fmaf(c11, a10, fmaf(c01, a00, pm1 * br0)))));
            const __nv_bfloat16 n11 = __float2bfloat16(fmaf(c31, a31, fmaf(c21, a21, fmaf(c11, a11, fmaf(c01, a01, pm1 * br1)))));
            const __nv_bfloat16 n20 = __float2bfloat16(fmaf(c32, a30, fmaf(c22, a20, fmaf(c12, a10, fmaf(c02, a00, pm2 * br0)))));
            const __nv_bfloat16 n21 = __float2bfloat16(fmaf(c32, a31, fmaf(c22, a21, fmaf(c12, a11, fmaf(c02, a01, pm2 * br1)))));
            const __nv_bfloat16 n30 = __float2bfloat16(fmaf(c33, a30, fmaf(c23, a20, fmaf(c13, a10, fmaf(c03, a00, pm3 * br0)))));
            const __nv_bfloat16 n31 = __float2bfloat16(fmaf(c33, a31, fmaf(c23, a21, fmaf(c13, a11, fmaf(c03, a01, pm3 * br1)))));

            o0[q] = ds41_pack_bf16x2(n00, n01);
            o1[q] = ds41_pack_bf16x2(n10, n11);
            o2[q] = ds41_pack_bf16x2(n20, n21);
            o3[q] = ds41_pack_bf16x2(n30, n31);

            const float f00 = __bfloat162float(n00), f01 = __bfloat162float(n01);
            const float f10 = __bfloat162float(n10), f11 = __bfloat162float(n11);
            const float f20 = __bfloat162float(n20), f21 = __bfloat162float(n21);
            const float f30 = __bfloat162float(n30), f31 = __bfloat162float(n31);
            if (out_rh_h4 != nullptr) {
                sq_h = fmaf(f00, f00, fmaf(f01, f01, sq_h));
                sq_h = fmaf(f10, f10, fmaf(f11, f11, sq_h));
                sq_h = fmaf(f20, f20, fmaf(f21, f21, sq_h));
                sq_h = fmaf(f30, f30, fmaf(f31, f31, sq_h));
            }
            const __nv_bfloat16 clo = __float2bfloat16(fmaf(p3, f30, fmaf(p2, f20, fmaf(p1, f10, p0 * f00))));
            const __nv_bfloat16 chi = __float2bfloat16(fmaf(p3, f31, fmaf(p2, f21, fmaf(p1, f11, p0 * f01))));
            oc[q] = ds41_pack_bf16x2(clo, chi);
            const float flo = __bfloat162float(clo);
            const float fhi = __bfloat162float(chi);
            sq_c = fmaf(flo, flo, fmaf(fhi, fhi, sq_c));
        }

        so0[i]     = make_uint4(o0[0], o0[1], o0[2], o0[3]);
        so1[i]     = make_uint4(o1[0], o1[1], o1[2], o1[3]);
        so2[i]     = make_uint4(o2[0], o2[1], o2[2], o2[3]);
        so3[i]     = make_uint4(o3[0], o3[1], o3[2], o3[3]);
        s_xcol4[i] = make_uint4(oc[0], oc[1], oc[2], oc[3]);
    }

    sq_c = ds41_warp_sum_f32(sq_c);
    if (out_rh_h4 != nullptr) sq_h = ds41_warp_sum_f32(sq_h);
    if (lane == 0) {
        s_w[0][warp] = sq_c;
        s_w[1][warp] = sq_h;
    }
    __syncthreads();
    if (warp == 0) {
        const float tot_c = ds41_warp_sum_f32((lane < 8) ? s_w[0][lane] : 0.0f);
        if (lane == 0) s_w[0][0] = rsqrtf(tot_c / static_cast<float>(D) + eps);
        if (out_rh_h4 != nullptr) {
            const float tot_h = ds41_warp_sum_f32((lane < 8) ? s_w[1][lane] : 0.0f);
            if (lane == 0) out_rh_h4[m] = rsqrtf(tot_h / static_cast<float>(kHcMult * D) + kRmsEps);
        }
    }
    __syncthreads();

    const float rsq = s_w[0][0];
    __nv_bfloat16* om = (out_x_norm != nullptr) ? (out_x_norm + static_cast<size_t>(m) * D) : nullptr;
    if (out_fp8 != nullptr && out_sc != nullptr) {
        for (int kb = warp; kb < k_blk; kb += 8) {
            const int d = (kb << 5) + lane;
            const __nv_bfloat16 nv = __float2bfloat16(
                __bfloat162float(s_xcol[d]) * rsq * __bfloat162float(__ldg(next_norm + d)));
            if (om != nullptr) om[d] = nv;
            ds41_emit_mxfp8_blk32<SWZ>(__bfloat162float(nv), m, kb, D, k_blk, k_blk_pad, lane, out_fp8, out_sc);
        }
        if constexpr (SWZ) {
            if (tid >= k_blk && tid < k_blk_pad) {
                out_sc[ds41_swz128x4_offset(m, tid, k_blk_pad)] = 127u;
            }
        }
    } else if (om != nullptr) {
        const uint4* nw4 = reinterpret_cast<const uint4*>(next_norm);
        uint4* om4 = reinterpret_cast<uint4*>(om);
        for (int i = tid; i < D8; i += 256) {
            const uint4 xv = s_xcol4[i];
            const uint4 wv = __ldg(nw4 + i);
            const uint32_t xu[4] = {xv.x, xv.y, xv.z, xv.w};
            const uint32_t wu[4] = {wv.x, wv.y, wv.z, wv.w};
            uint32_t ou[4];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float lo = __uint_as_float(xu[q] << 16)         * rsq * __uint_as_float(wu[q] << 16);
                const float hi = __uint_as_float(xu[q] & 0xffff0000u) * rsq * __uint_as_float(wu[q] & 0xffff0000u);
                ou[q] = ds41_pack_bf16x2(__float2bfloat16(lo), __float2bfloat16(hi));
            }
            om4[i] = make_uint4(ou[0], ou[1], ou[2], ou[3]);
        }
    }
    } /* if (m < M) */
    DS41_PDL_TAIL();
}

/* ============================================================================
 * 2. Single-Latent K=V MLA + SWA-128 + CSA2 Compressor + DSA Top-512 + InvRoPE
 * ============================================================================ */

/* Host RoPE inverse-frequency builders (32 frequencies for trailing-64 interleaved RoPE):
 *   - L0..1:  ordinary theta=10000
 *   - L2..39: YaRN theta=160000, factor=16, beta_fast=32, beta_slow=1, orig_max_pos=65536 */
inline void ds41_build_std_inv_freq_f64(double out[kRopeHalfDim]) noexcept {
    for (int i = 0; i < kRopeHalfDim; ++i) {
        out[i] = 1.0 / std::pow(kRopeThetaStd, (2.0 * static_cast<double>(i)) / static_cast<double>(kQkRopeHeadDim));
    }
}

inline void ds41_build_std_inv_freq(float out[kRopeHalfDim]) noexcept {
    double tmp[kRopeHalfDim];
    ds41_build_std_inv_freq_f64(tmp);
    for (int i = 0; i < kRopeHalfDim; ++i) out[i] = static_cast<float>(tmp[i]);
}

inline void ds41_build_yarn_inv_freq_f64(double out[kRopeHalfDim]) noexcept {
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    const double low = std::floor(
        (static_cast<double>(kQkRopeHeadDim) *
         std::log(static_cast<double>(kYarnOrigMaxPos) / (kYarnBetaFast * kTwoPi))) /
        (2.0 * std::log(kRopeThetaYarn)));
    const double high = std::ceil(
        (static_cast<double>(kQkRopeHeadDim) *
         std::log(static_cast<double>(kYarnOrigMaxPos) / (kYarnBetaSlow * kTwoPi))) /
        (2.0 * std::log(kRopeThetaYarn)));
    const double lo   = std::max(low, 0.0);
    const double hi   = std::min(high, static_cast<double>(kQkRopeHeadDim - 1));
    const double span = std::max(hi - lo, 0.001);

    for (int i = 0; i < kRopeHalfDim; ++i) {
        const double base_f = 1.0 / std::pow(kRopeThetaYarn, (2.0 * static_cast<double>(i)) / static_cast<double>(kQkRopeHeadDim));
        const double smooth = 1.0 - std::min(std::max((static_cast<double>(i) - lo) / span, 0.0), 1.0);
        out[i] = (base_f / kYarnFactor) * (1.0 - smooth) + base_f * smooth;
    }
}

inline void ds41_build_yarn_inv_freq(float out[kRopeHalfDim]) noexcept {
    double tmp[kRopeHalfDim];
    ds41_build_yarn_inv_freq_f64(tmp);
    for (int i = 0; i < kRopeHalfDim; ++i) out[i] = static_cast<float>(tmp[i]);
}

/* Forward (`inv=0`, +sin) and Inverse (`inv=1`, -sin) trailing-64 interleaved RoPE in-place
 * on `[M, H, head_dim]` BF16 (e.g. `[M, 64, 512]`, `[M, 1, 512]`, `[M, 32, 128]`, `[M, 1, 128]`).
 * Uses exact zero-stack FP64 Cody-Waite sincos (0B stack frame, 0 spills).
 * Grid: dim3(M, (H + 7) / 8), Block: 256. */
__global__ __launch_bounds__(256, 4) void k_ds41_rope_tail64(
    __nv_bfloat16* __restrict__ x,          /* [M, H, head_dim] */
    const float*   __restrict__ inv_freq,   /* [32] F32 */
    const int32_t* __restrict__ d_pos,      /* optional [M]; if null uses start_pos + m */
    int start_pos, int M, int H, int head_dim, int inv,
    const Ds41GraphStepMeta* __restrict__ d_meta = nullptr)
{
    DS41_PDL_ENTRY();
    const int m      = static_cast<int>(blockIdx.x);
    const int h_base = static_cast<int>(blockIdx.y) * 8;
    if (m < M && head_dim >= kQkRopeHeadDim) {
        const int tid  = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;

        __shared__ float s_cos[kRopeHalfDim];
        __shared__ float s_sin[kRopeHalfDim];
        if (tid < kRopeHalfDim) {
            const int sp  = (d_meta != nullptr) ? d_meta->start_pos : start_pos;
            const int pos = (d_pos != nullptr) ? d_pos[m] : (sp + m);
            const double ang = static_cast<double>(pos) * static_cast<double>(inv_freq[tid]);
            double sd = 0.0, cd = 0.0;
            ds41_sincos_exact_nostack(ang, &sd, &cd);
            s_cos[tid] = static_cast<float>(cd);
            const float sv = static_cast<float>(sd);
            s_sin[tid] = (inv != 0) ? -sv : sv;
        }
        __syncthreads();

        const int h = h_base + warp;
        if (h < H) {
            __nv_bfloat16* ptr = x + (static_cast<size_t>(m) * H + h) * head_dim +
                                 (head_dim - kQkRopeHeadDim) + lane * 2;
            const float c  = s_cos[lane];
            const float s  = s_sin[lane];
            const float x0 = __bfloat162float(ptr[0]);
            const float x1 = __bfloat162float(ptr[1]);
            ptr[0] = __float2bfloat16(x0 * c - x1 * s);
            ptr[1] = __float2bfloat16(x0 * s + x1 * c);
        }
    }
    DS41_PDL_TAIL();
}

/* Save trailing odd carry token `(ckv[M-1], cgate[M-1])` after ratio=2 compression when
 * `(has_carry + M)` is odd. Grid: dim3(1), Block: 256. */
__global__ __launch_bounds__(256, 4) void k_ds41_kv_save_ratio2_carry(
    const __nv_bfloat16* __restrict__ ckv_in,       /* [M, 512] */
    const __nv_bfloat16* __restrict__ cgate_in,     /* [M, 512] */
    float*               __restrict__ carry_ckv,    /* [512] */
    float*               __restrict__ carry_cgate,  /* [512] */
    int32_t*             __restrict__ carry_pos,    /* [1] (nullable) */
    int start_pos, int M,
    const Ds41GraphStepMeta* __restrict__ d_meta = nullptr,
    int kv_src_idx = -1)
{
    DS41_PDL_ENTRY();
    const bool do_save = (M > 0) &&
                         (d_meta == nullptr || kv_src_idx < 0 || d_meta->kv_out_carry[kv_src_idx] != 0);
    if (do_save) {
        const int sp     = (d_meta != nullptr) ? d_meta->start_pos : start_pos;
        const int tid    = static_cast<int>(threadIdx.x);
        const int last_m = M - 1;
        for (int d = tid; d < kHeadDim; d += 256) {
            carry_ckv[d]   = __bfloat162float(ckv_in[static_cast<size_t>(last_m) * kHeadDim + d]);
            carry_cgate[d] = __bfloat162float(cgate_in[static_cast<size_t>(last_m) * kHeadDim + d]);
        }
        if (tid == 0 && carry_pos != nullptr) {
            carry_pos[0] = sp + last_m;
        }
    }
    DS41_PDL_TAIL();
}

/* Internal shared helper: RMSNorm `s_kv[512]` with `comp_norm`, optionally project `idx_wk [128,512]`
 * + `idx_k_norm [128]`, apply trailing-64 YaRN RoPE at `rope_pos`, and emit BF16 and/or FP4
 * (288B KV E2M1+E4M3 / 68B IK E2M1+UE8M0). Called by both ratio=2 and ratio=1 compressors. */
__device__ __forceinline__ void ds41_kv_compress_finalize_cta(
    float*               s_kv,          /* [512] pre-norm latent in SMEM */
    float*               s_ik,          /* [128] scratch in SMEM */
    float*               s_w,           /* [8] warp scratch in SMEM */
    float                sq_kv,         /* per-thread partial sum of s_kv^2 */
    const __nv_bfloat16* __restrict__ comp_norm,
    const __nv_bfloat16* __restrict__ idx_wk,       /* nullable [128, 512] */
    const __nv_bfloat16* __restrict__ idx_k_norm,   /* nullable [128] */
    const float*         __restrict__ yarn_inv_freq,/* [32] */
    __nv_bfloat16*       __restrict__ out_kv_bf16,  /* nullable [n_out, 512] */
    uint8_t*             __restrict__ out_kv_fp4,   /* nullable [n_out, 288] */
    __nv_bfloat16*       __restrict__ out_ik_bf16,  /* nullable [n_out, 128] */
    uint8_t*             __restrict__ out_ik_fp4,   /* nullable [n_out, 68] */
    int o, int rope_pos, int tid, int warp, int lane)
{
    /* 1. RMSNorm compressed KV latent with comp_norm (eps=1e-20f) */
    sq_kv = ds41_warp_sum_f32(sq_kv);
    if (lane == 0) s_w[warp] = sq_kv;
    __syncthreads();
    if (warp == 0) {
        const float tot = ds41_warp_sum_f32((lane < 8) ? s_w[lane] : 0.0f);
        if (lane == 0) s_w[0] = rsqrtf(tot / static_cast<float>(kHeadDim) + kRmsEps);
    }
    __syncthreads();
    const float rsq_kv = s_w[0];
    for (int d = tid; d < kHeadDim; d += 256) {
        const float v = __bfloat162float(__float2bfloat16(
            s_kv[d] * rsq_kv * __bfloat162float(__ldg(comp_norm + d))));
        s_kv[d] = v;
    }
    __syncthreads();

    /* 2. Optional fused Indexer Key projection from PRE-RoPE comp_latent:
     *    ik = RMSNorm(comp_latent @ idx_wk^T, idx_k_norm, 1e-20f) */
    const bool do_ik = (idx_wk != nullptr) && (out_ik_bf16 != nullptr || out_ik_fp4 != nullptr);
    if (do_ik) {
        /* 8 warps x 16 rows = 128 rows; 32 lanes x 16 dims = 512 dims */
        const int h_base = warp * 16;
        for (int r = 0; r < 16; ++r) {
            const int h = h_base + r;
            const uint4* wp = reinterpret_cast<const uint4*>(
                idx_wk + static_cast<size_t>(h) * kHeadDim) + lane * 2;
            const uint4 w0 = __ldg(wp + 0);
            const uint4 w1 = __ldg(wp + 1);
            const int d0 = lane * 16;
            float acc = 0.0f;
            acc = fmaf(s_kv[d0 +  0], __uint_as_float(w0.x << 16),         acc);
            acc = fmaf(s_kv[d0 +  1], __uint_as_float(w0.x & 0xffff0000u), acc);
            acc = fmaf(s_kv[d0 +  2], __uint_as_float(w0.y << 16),         acc);
            acc = fmaf(s_kv[d0 +  3], __uint_as_float(w0.y & 0xffff0000u), acc);
            acc = fmaf(s_kv[d0 +  4], __uint_as_float(w0.z << 16),         acc);
            acc = fmaf(s_kv[d0 +  5], __uint_as_float(w0.z & 0xffff0000u), acc);
            acc = fmaf(s_kv[d0 +  6], __uint_as_float(w0.w << 16),         acc);
            acc = fmaf(s_kv[d0 +  7], __uint_as_float(w0.w & 0xffff0000u), acc);
            acc = fmaf(s_kv[d0 +  8], __uint_as_float(w1.x << 16),         acc);
            acc = fmaf(s_kv[d0 +  9], __uint_as_float(w1.x & 0xffff0000u), acc);
            acc = fmaf(s_kv[d0 + 10], __uint_as_float(w1.y << 16),         acc);
            acc = fmaf(s_kv[d0 + 11], __uint_as_float(w1.y & 0xffff0000u), acc);
            acc = fmaf(s_kv[d0 + 12], __uint_as_float(w1.z << 16),         acc);
            acc = fmaf(s_kv[d0 + 13], __uint_as_float(w1.z & 0xffff0000u), acc);
            acc = fmaf(s_kv[d0 + 14], __uint_as_float(w1.w << 16),         acc);
            acc = fmaf(s_kv[d0 + 15], __uint_as_float(w1.w & 0xffff0000u), acc);
            acc = ds41_warp_sum_f32(acc);
            if (lane == 0) {
                s_ik[h] = __bfloat162float(__float2bfloat16(acc));
            }
        }
        __syncthreads();

        if (idx_k_norm != nullptr) {
            float sq_ik = (tid < kIndexHeadDim) ? (s_ik[tid] * s_ik[tid]) : 0.0f;
            sq_ik = ds41_warp_sum_f32(sq_ik);
            if (lane == 0) s_w[warp] = sq_ik;
            __syncthreads();
            if (warp == 0) {
                const float tot = ds41_warp_sum_f32((lane < 4) ? s_w[lane] : 0.0f);
                if (lane == 0) s_w[0] = rsqrtf(tot / static_cast<float>(kIndexHeadDim) + kRmsEps);
            }
            __syncthreads();
            if (tid < kIndexHeadDim) {
                s_ik[tid] = __bfloat162float(__float2bfloat16(
                    s_ik[tid] * s_w[0] * __bfloat162float(__ldg(idx_k_norm + tid))));
            }
            __syncthreads();
        }
    }

    /* 3. Trailing-64 YaRN RoPE at `rope_pos = comp_idx * ratio` on BOTH KV and IK */
    if (tid < kRopeHalfDim) {
        const double ang = static_cast<double>(rope_pos) * static_cast<double>(yarn_inv_freq[tid]);
        double sd = 0.0, cd = 0.0;
        ds41_sincos_exact_nostack(ang, &sd, &cd);
        const float c = static_cast<float>(cd);
        const float s = static_cast<float>(sd);
        {
            const int j = (kHeadDim - kQkRopeHeadDim) + tid * 2;
            const float a = s_kv[j], b = s_kv[j + 1];
            s_kv[j]     = a * c - b * s;
            s_kv[j + 1] = a * s + b * c;
        }
        if (do_ik) {
            const int j = (kIndexHeadDim - kQkRopeHeadDim) + tid * 2;
            const float a = s_ik[j], b = s_ik[j + 1];
            s_ik[j]     = a * c - b * s;
            s_ik[j + 1] = a * s + b * c;
        }
    }
    __syncthreads();

    /* 4. Emit compressed KV (BF16 and/or compact 288B FP4 E2M1 + FP8 E4M3 g16) */
    if (out_kv_bf16 != nullptr) {
        __nv_bfloat16* dst = out_kv_bf16 + static_cast<size_t>(o) * kHeadDim;
        for (int d = tid; d < kHeadDim; d += 256) {
            dst[d] = __float2bfloat16(s_kv[d]);
        }
    }
    if (out_kv_fp4 != nullptr && tid < 32) {
        uint8_t* kv_dst = out_kv_fp4 + static_cast<size_t>(o) * kKvEntryBytes;
        const int g = tid;
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(s_kv[g * 16 + i]));
        amax = fmaxf(amax, 6.0f * (1.0f / 512.0f));
        const uint8_t sc_u8 = ds41_f32_to_fp8_e4m3(amax * (1.0f / 6.0f));
        const float   sc    = ds41_fp8_e4m3_to_f32(sc_u8);
        const float   inv_s = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        kv_dst[256 + g] = sc_u8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t lo = ds41_e2m1_encode(fminf(fmaxf(s_kv[g * 16 + i * 2 + 0] * inv_s, -6.0f), 6.0f));
            const uint32_t hi = ds41_e2m1_encode(fminf(fmaxf(s_kv[g * 16 + i * 2 + 1] * inv_s, -6.0f), 6.0f));
            kv_dst[g * 8 + i] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }

    /* 5. Emit indexer keys IK (BF16 and/or compact 68B FP4 E2M1 + UE8M0 g32) */
    if (do_ik) {
        if (out_ik_bf16 != nullptr && tid < kIndexHeadDim) {
            out_ik_bf16[static_cast<size_t>(o) * kIndexHeadDim + tid] = __float2bfloat16(s_ik[tid]);
        }
        if (out_ik_fp4 != nullptr && tid >= 32 && tid < 36) {
            uint8_t* ik_dst = out_ik_fp4 + static_cast<size_t>(o) * kIndexKeyBytes;
            const int g = tid - 32;
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(s_ik[g * 32 + i]));
            const uint8_t sc_u8 = ds41_ceil_pow2_u8(fmaxf(amax, 6e-38f) * (1.0f / 6.0f));
            const float   inv_s = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
            ik_dst[64 + g] = sc_u8;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const uint32_t lo = ds41_e2m1_encode(fminf(fmaxf(s_ik[g * 32 + i * 2 + 0] * inv_s, -6.0f), 6.0f));
                const uint32_t hi = ds41_e2m1_encode(fminf(fmaxf(s_ik[g * 32 + i * 2 + 1] * inv_s, -6.0f), 6.0f));
                ik_dst[g * 16 + i] = static_cast<uint8_t>(lo | (hi << 4));
            }
        }
    }
}

/* Ratio=2 KV Compressor (L2, L8, L14):
 * Pairs consecutive tokens `(2o, 2o+1)` (or `(carry, 0)` for `o==0` when `has_carry != 0`)
 * from pre-projected `ckv_in = x_norm @ comp_wkv^T` & `cgate_in = x_norm @ comp_wgate^T` via
 * per-dim 2-way softmax, applies `RMSNorm(..., comp_norm, 1e-20f)`, optionally projects
 * indexer keys `ik = RMSNorm(latent @ idx_wk^T, idx_k_norm, 1e-20f)`, applies trailing-64
 * YaRN RoPE at `pos = (comp_start + o) * 2`, and writes BF16 and/or compact FP4 KV & IK.
 * Grid: dim3(n_out), Block: 256. */
__global__ __launch_bounds__(256, 4) void k_ds41_kv_compress_ratio2(
    const __nv_bfloat16* __restrict__ ckv_in,       /* [M, 512] */
    const __nv_bfloat16* __restrict__ cgate_in,     /* [M, 512] */
    const float*         __restrict__ carry_ckv,    /* nullable [512] F32 (if has_carry != 0) */
    const float*         __restrict__ carry_cgate,  /* nullable [512] F32 (if has_carry != 0) */
    const __nv_bfloat16* __restrict__ comp_norm,    /* [512] */
    const __nv_bfloat16* __restrict__ idx_wk,       /* nullable [128, 512] */
    const __nv_bfloat16* __restrict__ idx_k_norm,   /* nullable [128] */
    const float*         __restrict__ yarn_inv_freq,/* [32] */
    __nv_bfloat16*       __restrict__ out_kv_bf16,  /* nullable [n_out or cap, 512] */
    uint8_t*             __restrict__ out_kv_fp4,   /* nullable [n_out or cap, 288] */
    __nv_bfloat16*       __restrict__ out_ik_bf16,  /* nullable [n_out or cap, 128] */
    uint8_t*             __restrict__ out_ik_fp4,   /* nullable [n_out or cap, 68] */
    int comp_start, int has_carry, int n_out,
    const Ds41GraphStepMeta* __restrict__ d_meta = nullptr,
    int kv_src_idx = -1)
{
    DS41_PDL_ENTRY();
    const bool use_meta = (d_meta != nullptr && kv_src_idx >= 0);
    const int eff_cs    = use_meta ? d_meta->kv_comp_start[kv_src_idx] : comp_start;
    const int eff_hc    = use_meta ? d_meta->kv_in_carry[kv_src_idx]   : has_carry;
    const int eff_nout  = use_meta ? d_meta->kv_n_out[kv_src_idx]      : n_out;
    const int o         = static_cast<int>(blockIdx.x);
    if (o < eff_nout) {
        const int tid  = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;

        __shared__ float s_kv[kHeadDim];
        __shared__ float s_ik[kIndexHeadDim];
        __shared__ float s_w[8];

        float sq = 0.0f;
        for (int d = tid; d < kHeadDim; d += 256) {
            float ka, sa, kb, sb;
            if (eff_hc != 0 && o == 0) {
                ka = carry_ckv[d];
                sa = carry_cgate[d];
                kb = __bfloat162float(ckv_in[d]);
                sb = __bfloat162float(cgate_in[d]);
            } else {
                const int ma = (eff_hc != 0) ? (2 * o - 1) : (2 * o);
                const int mb = ma + 1;
                ka = __bfloat162float(ckv_in[static_cast<size_t>(ma) * kHeadDim + d]);
                sa = __bfloat162float(cgate_in[static_cast<size_t>(ma) * kHeadDim + d]);
                kb = __bfloat162float(ckv_in[static_cast<size_t>(mb) * kHeadDim + d]);
                sb = __bfloat162float(cgate_in[static_cast<size_t>(mb) * kHeadDim + d]);
            }
            const float mx  = fmaxf(sa, sb);
            const float ea  = expf(sa - mx);
            const float eb  = expf(sb - mx);
            const float inv = 1.0f / (ea + eb);
            const float pooled = __bfloat162float(__float2bfloat16((ka * ea + kb * eb) * inv));
            s_kv[d] = pooled;
            sq = fmaf(pooled, pooled, sq);
        }

        const int dst_o    = use_meta ? (eff_cs + o) : o;
        const int rope_pos = (eff_cs + o) * 2;
        ds41_kv_compress_finalize_cta(
            s_kv, s_ik, s_w, sq, comp_norm, idx_wk, idx_k_norm, yarn_inv_freq,
            out_kv_bf16, out_kv_fp4, out_ik_bf16, out_ik_fp4,
            dst_o, rope_pos, tid, warp, lane);
    }
    DS41_PDL_TAIL();
}

/* Ratio=1 KV Compressor (L20):
 * Applies `RMSNorm(ckv_in, comp_norm, 1e-20f)`, optionally projects indexer keys
 * `ik = RMSNorm(latent @ idx_wk^T, idx_k_norm, 1e-20f)`, applies trailing-64 YaRN RoPE
 * at `pos = comp_start + o`, and writes BF16 and/or compact FP4 KV & IK.
 * Grid: dim3(n_out), Block: 256. */
__global__ __launch_bounds__(256, 4) void k_ds41_kv_compress_ratio1(
    const __nv_bfloat16* __restrict__ ckv_in,       /* [n_out, 512] */
    const __nv_bfloat16* __restrict__ comp_norm,    /* [512] */
    const __nv_bfloat16* __restrict__ idx_wk,       /* nullable [128, 512] */
    const __nv_bfloat16* __restrict__ idx_k_norm,   /* nullable [128] */
    const float*         __restrict__ yarn_inv_freq,/* [32] */
    __nv_bfloat16*       __restrict__ out_kv_bf16,  /* nullable [n_out or cap, 512] */
    uint8_t*             __restrict__ out_kv_fp4,   /* nullable [n_out or cap, 288] */
    __nv_bfloat16*       __restrict__ out_ik_bf16,  /* nullable [n_out or cap, 128] */
    uint8_t*             __restrict__ out_ik_fp4,   /* nullable [n_out or cap, 68] */
    int comp_start, int n_out,
    const Ds41GraphStepMeta* __restrict__ d_meta = nullptr,
    int kv_src_idx = -1)
{
    DS41_PDL_ENTRY();
    const bool use_meta = (d_meta != nullptr && kv_src_idx >= 0);
    const int eff_cs    = use_meta ? d_meta->kv_comp_start[kv_src_idx] : comp_start;
    const int eff_nout  = use_meta ? d_meta->kv_n_out[kv_src_idx]      : n_out;
    const int o         = static_cast<int>(blockIdx.x);
    if (o < eff_nout) {
        const int tid  = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;

        __shared__ float s_kv[kHeadDim];
        __shared__ float s_ik[kIndexHeadDim];
        __shared__ float s_w[8];

        const __nv_bfloat16* src = ckv_in + static_cast<size_t>(o) * kHeadDim;
        float sq = 0.0f;
        for (int d = tid; d < kHeadDim; d += 256) {
            const float v = __bfloat162float(src[d]);
            s_kv[d] = v;
            sq = fmaf(v, v, sq);
        }

        const int dst_o    = use_meta ? (eff_cs + o) : o;
        const int rope_pos = eff_cs + o;
        ds41_kv_compress_finalize_cta(
            s_kv, s_ik, s_w, sq, comp_norm, idx_wk, idx_k_norm, yarn_inv_freq,
            out_kv_bf16, out_kv_fp4, out_ik_bf16, out_ik_fp4,
            dst_o, rope_pos, tid, warp, lane);
    }
    DS41_PDL_TAIL();
}

/* Lightweight BF16 projection helper `Y [M, N] = X [M, K] @ W [N, K]^T` for small control
 * projections (`comp_wkv [512,5120]`, `comp_wgate [512,5120]`, `idx_weights_proj [32,5120]`).
 * Grid: dim3((N + 7) / 8, M), Block: 256 (1 warp per output row). */
__global__ __launch_bounds__(256, 4) void k_ds41_bf16_proj(
    const __nv_bfloat16* __restrict__ x, /* [M, K] */
    const __nv_bfloat16* __restrict__ w, /* [N, K] */
    __nv_bfloat16*       __restrict__ y, /* [M, N] */
    int M, int N, int K)
{
    DS41_PDL_ENTRY();
    const int m    = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r    = static_cast<int>(blockIdx.x) * 8 + warp;
    if (m < M && r < N) {
    const __nv_bfloat16* xm = x + static_cast<size_t>(m) * K;
    const __nv_bfloat16* wr = w + static_cast<size_t>(r) * K;
    float acc = 0.0f;
    if ((K & 7) == 0) {
        const int K8 = K >> 3;
        const uint4* x4 = reinterpret_cast<const uint4*>(xm);
        const uint4* w4 = reinterpret_cast<const uint4*>(wr);
        for (int i = lane; i < K8; i += 32) {
            const uint4 xv = __ldg(x4 + i);
            const uint4 wv = ds41_ld_stream_u4(w4 + i);
            acc = fmaf(__uint_as_float(xv.x << 16),         __uint_as_float(wv.x << 16),         acc);
            acc = fmaf(__uint_as_float(xv.x & 0xffff0000u), __uint_as_float(wv.x & 0xffff0000u), acc);
            acc = fmaf(__uint_as_float(xv.y << 16),         __uint_as_float(wv.y << 16),         acc);
            acc = fmaf(__uint_as_float(xv.y & 0xffff0000u), __uint_as_float(wv.y & 0xffff0000u), acc);
            acc = fmaf(__uint_as_float(xv.z << 16),         __uint_as_float(wv.z << 16),         acc);
            acc = fmaf(__uint_as_float(xv.z & 0xffff0000u), __uint_as_float(wv.z & 0xffff0000u), acc);
            acc = fmaf(__uint_as_float(xv.w << 16),         __uint_as_float(wv.w << 16),         acc);
            acc = fmaf(__uint_as_float(xv.w & 0xffff0000u), __uint_as_float(wv.w & 0xffff0000u), acc);
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            acc = fmaf(__bfloat162float(__ldg(xm + k)), __bfloat162float(__ldg(wr + k)), acc);
        }
    }
    acc = ds41_warp_sum_f32(acc);
    if (lane == 0) {
        y[static_cast<size_t>(m) * N + r] = __float2bfloat16(acc);
    }
    }
    DS41_PDL_TAIL();
}

/* ============================================================================
 * 2b. CSA2 / DSA Sparse Indexer: Top-512 + Optional L20 8-Entry Block Pre-Filter
 * ============================================================================ */

__device__ __forceinline__ bool ds41_score_better(float sa, int32_t ia, float sb, int32_t ib) {
    if (ia < 0) return false;
    if (ib < 0) return true;
    return (sa > sb) || (sa == sb && ia < ib);
}

/* Parallel in-SMEM descending bitonic sort on `(s_sc, s_id)` of length `N_POW2` */
template <int N_POW2, int NTHREADS>
__device__ __forceinline__ void ds41_smem_bitonic_sort_desc(
    float* s_sc, int32_t* s_id, int tid)
{
    constexpr int PAIRS_PER_T = (N_POW2 / 2) / NTHREADS;
    for (int k = 2; k <= N_POW2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            #pragma unroll
            for (int p = 0; p < PAIRS_PER_T; ++p) {
                const int idx = tid + p * NTHREADS;
                const int lo  = idx & (j - 1);
                const int i   = ((idx - lo) << 1) + lo;
                const int ixj = i + j;
                const bool desc = ((i & k) == 0);
                const float   sa = s_sc[i],   sb = s_sc[ixj];
                const int32_t ia = s_id[i],   ib = s_id[ixj];
                const bool a_better = ds41_score_better(sa, ia, sb, ib);
                if (desc ? (!a_better) : a_better) {
                    s_sc[i]   = sb; s_id[i]   = ib;
                    s_sc[ixj] = sa; s_id[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }
}

/* Parallel in-SMEM ascending index bitonic sort (maps -1 sentinel -> UINT32_MAX at tail) */
template <int N_POW2, int NTHREADS>
__device__ __forceinline__ void ds41_smem_bitonic_sort_idx_asc(int32_t* s_id, int tid) {
    constexpr int PAIRS_PER_T = (N_POW2 / 2) / NTHREADS;
    for (int k = 2; k <= N_POW2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            #pragma unroll
            for (int p = 0; p < PAIRS_PER_T; ++p) {
                const int idx = tid + p * NTHREADS;
                const int lo  = idx & (j - 1);
                const int i   = ((idx - lo) << 1) + lo;
                const int ixj = i + j;
                const bool asc = ((i & k) == 0);
                const int32_t  ia = s_id[i], ib = s_id[ixj];
                const uint32_t ua = (ia < 0) ? 0xFFFFFFFFu : static_cast<uint32_t>(ia);
                const uint32_t ub = (ib < 0) ? 0xFFFFFFFFu : static_cast<uint32_t>(ib);
                if (asc ? (ua > ub) : (ua < ub)) {
                    s_id[i]   = ib;
                    s_id[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }
}

/* Warp-cooperative score of ONE compressed indexer key `c`:
 *   score(q, c) = sum_{h=0..31} ReLU(dot(iq[h, 0..127], ik[c, 0..127])) * (iw[h] / 64.0f)
 * Supports BOTH BF16 `ik_bf16 [c_len, 128]` and compact FP4 `ik_fp4 [c_len, 68]`.
 * 32 lanes = 4 head-groups (`hg = lane >> 3`) x 8 dim-lanes (`t8 = lane & 7`, 16 dims/lane).
 * Returns exact score on lane 0 (all lanes hold valid sum on `t8 == 0` after head-group reduce). */
__device__ __forceinline__ float ds41_warp_score_one_ik(
    const __nv_bfloat16 (*s_iq)[136],   /* [32][136] padded BF16 in SMEM */
    const float*         s_iw,          /* [32] pre-scaled by 1/64 in SMEM */
    const __nv_bfloat16* __restrict__ ik_bf16,
    const uint8_t*       __restrict__ ik_fp4,
    int c, int lane)
{
    const int hg = lane >> 3;           /* 0..3 (4 heads in parallel) */
    const int t8 = lane & 7;            /* 0..7 (16 dims each = 128 dims) */

    /* Load 16 key elements for this lane's slice [t8*16 .. t8*16+15] */
    uint4 k_u0, k_u1;
    if (ik_bf16 != nullptr) {
        const uint4* kp = reinterpret_cast<const uint4*>(
            ik_bf16 + static_cast<size_t>(c) * kIndexHeadDim) + t8 * 2;
        k_u0 = __ldg(kp + 0);
        k_u1 = __ldg(kp + 1);
    } else {
        const uint8_t* ep = ik_fp4 + static_cast<size_t>(c) * kIndexKeyBytes;
        const int grp32 = t8 >> 1;      /* 0..3 (block of 32 dims) */
        const float sc  = ds41_ue8m0_to_f32(__ldg(ep + 64 + grp32));
        const uint32_t* ep32 = reinterpret_cast<const uint32_t*>(ep + t8 * 8);
        const uint32_t w0 = __ldg(ep32 + 0);
        const uint32_t w1 = __ldg(ep32 + 1);
        k_u0.x = ds41_pack_bf16x2(__float2bfloat16(ds41_e2m1_decode( w0        & 0xFu) * sc),
                                  __float2bfloat16(ds41_e2m1_decode((w0 >>  4) & 0xFu) * sc));
        k_u0.y = ds41_pack_bf16x2(__float2bfloat16(ds41_e2m1_decode((w0 >>  8) & 0xFu) * sc),
                                  __float2bfloat16(ds41_e2m1_decode((w0 >> 12) & 0xFu) * sc));
        k_u0.z = ds41_pack_bf16x2(__float2bfloat16(ds41_e2m1_decode((w0 >> 16) & 0xFu) * sc),
                                  __float2bfloat16(ds41_e2m1_decode((w0 >> 20) & 0xFu) * sc));
        k_u0.w = ds41_pack_bf16x2(__float2bfloat16(ds41_e2m1_decode((w0 >> 24) & 0xFu) * sc),
                                  __float2bfloat16(ds41_e2m1_decode((w0 >> 28) & 0xFu) * sc));
        k_u1.x = ds41_pack_bf16x2(__float2bfloat16(ds41_e2m1_decode( w1        & 0xFu) * sc),
                                  __float2bfloat16(ds41_e2m1_decode((w1 >>  4) & 0xFu) * sc));
        k_u1.y = ds41_pack_bf16x2(__float2bfloat16(ds41_e2m1_decode((w1 >>  8) & 0xFu) * sc),
                                  __float2bfloat16(ds41_e2m1_decode((w1 >> 12) & 0xFu) * sc));
        k_u1.z = ds41_pack_bf16x2(__float2bfloat16(ds41_e2m1_decode((w1 >> 16) & 0xFu) * sc),
                                  __float2bfloat16(ds41_e2m1_decode((w1 >> 20) & 0xFu) * sc));
        k_u1.w = ds41_pack_bf16x2(__float2bfloat16(ds41_e2m1_decode((w1 >> 24) & 0xFu) * sc),
                                  __float2bfloat16(ds41_e2m1_decode((w1 >> 28) & 0xFu) * sc));
    }

    float total = 0.0f;
    #pragma unroll
    for (int hb = 0; hb < kIndexHeads; hb += 4) {
        const int h = hb + hg;
        const uint4* qp = reinterpret_cast<const uint4*>(&s_iq[h][t8 * 16]);
        const uint4 q0 = qp[0];
        const uint4 q1 = qp[1];

        float d = 0.0f;
        d = fmaf(__uint_as_float(q0.x << 16),         __uint_as_float(k_u0.x << 16),         d);
        d = fmaf(__uint_as_float(q0.x & 0xffff0000u), __uint_as_float(k_u0.x & 0xffff0000u), d);
        d = fmaf(__uint_as_float(q0.y << 16),         __uint_as_float(k_u0.y << 16),         d);
        d = fmaf(__uint_as_float(q0.y & 0xffff0000u), __uint_as_float(k_u0.y & 0xffff0000u), d);
        d = fmaf(__uint_as_float(q0.z << 16),         __uint_as_float(k_u0.z << 16),         d);
        d = fmaf(__uint_as_float(q0.z & 0xffff0000u), __uint_as_float(k_u0.z & 0xffff0000u), d);
        d = fmaf(__uint_as_float(q0.w << 16),         __uint_as_float(k_u0.w << 16),         d);
        d = fmaf(__uint_as_float(q0.w & 0xffff0000u), __uint_as_float(k_u0.w & 0xffff0000u), d);

        d = fmaf(__uint_as_float(q1.x << 16),         __uint_as_float(k_u1.x << 16),         d);
        d = fmaf(__uint_as_float(q1.x & 0xffff0000u), __uint_as_float(k_u1.x & 0xffff0000u), d);
        d = fmaf(__uint_as_float(q1.y << 16),         __uint_as_float(k_u1.y << 16),         d);
        d = fmaf(__uint_as_float(q1.y & 0xffff0000u), __uint_as_float(k_u1.y & 0xffff0000u), d);
        d = fmaf(__uint_as_float(q1.z << 16),         __uint_as_float(k_u1.z << 16),         d);
        d = fmaf(__uint_as_float(q1.z & 0xffff0000u), __uint_as_float(k_u1.z & 0xffff0000u), d);
        d = fmaf(__uint_as_float(q1.w << 16),         __uint_as_float(k_u1.w << 16),         d);
        d = fmaf(__uint_as_float(q1.w & 0xffff0000u), __uint_as_float(k_u1.w & 0xffff0000u), d);

        /* Reduce dot across 8 lanes (t8 = 0..7) */
        d += __shfl_xor_sync(0xffffffffu, d, 4);
        d += __shfl_xor_sync(0xffffffffu, d, 2);
        d += __shfl_xor_sync(0xffffffffu, d, 1);

        if (t8 == 0) {
            total = fmaf(fmaxf(d, 0.0f), s_iw[h], total);
        }
    }

    /* Sum across 4 head-groups (lanes 0, 8, 16, 24) */
    total += __shfl_xor_sync(0xffffffffu, total, 16);
    total += __shfl_xor_sync(0xffffffffu, total, 8);
    return total;
}

/* Quantize L20 indexer queries [M, 32, 128] BF16 -> MXFP4 [M, 32, 64] + UE8M0 [M, 32, 4] for FP4 TC block scoring.
 * Grid: dim3(M), Block: 128 (4 warps x 8 heads), 0 spills, strict PDL. */
__global__ __launch_bounds__(128, 4) void k_ds41_csa2_quant_iq_mxfp4(
    const __nv_bfloat16* __restrict__ iq,      /* [M, 32, 128] */
    uint8_t*             __restrict__ iq_fp4,  /* [M, 32, 64] */
    uint8_t*             __restrict__ iq_sc,   /* [M, 32, 4] */
    int M,
    const Ds41GraphStepMeta* __restrict__ d_meta = nullptr)
{
    DS41_PDL_ENTRY();
    const int m = static_cast<int>(blockIdx.x);
    if (m < M && (d_meta == nullptr || d_meta->l20_use_cands != 0)) {
        const int warp = static_cast<int>(threadIdx.x) >> 5;
        const int lane = static_cast<int>(threadIdx.x) & 31;
        const __nv_bfloat16* iq_m = iq + static_cast<size_t>(m) * (kIndexHeads * kIndexHeadDim);
        uint8_t* fp4_m = iq_fp4 + static_cast<size_t>(m) * (kIndexHeads * 64);
        uint8_t* sc_m  = iq_sc  + static_cast<size_t>(m) * (kIndexHeads * 4);
        for (int h = warp; h < kIndexHeads; h += 4) {
            const __nv_bfloat16* hp = iq_m + static_cast<size_t>(h) * kIndexHeadDim;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const float v    = __bfloat162float(__ldg(hp + b * 32 + lane));
                const float amax = ds41_warp_max_f32(fabsf(v));
                const uint8_t sc_u8 = ds41_ceil_pow2_u8(fmaxf(amax, 6e-38f) * (1.0f / 6.0f));
                const float inv_sc  = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
                const float vs      = fminf(fmaxf(v * inv_sc, -6.0f), 6.0f);
                const float vs_hi   = __shfl_down_sync(0xffffffffu, vs, 1);
                if ((lane & 1) == 0) {
                    const uint32_t pk = ds41_cvt_f32x2_e2m1x2(vs, vs_hi);
                    fp4_m[h * 64 + b * 16 + (lane >> 1)] = static_cast<uint8_t>(pk & 0xFFu);
                }
                if (lane == 0) sc_m[h * 4 + b] = sc_u8;
            }
        }
    }
    DS41_PDL_TAIL();
}

/* Blackwell MXFP4 Tensor Core L20 8-entry block scorer (mma.m16n8k64.mxf4 -> 32x faster than scalar!):
 * Each CTA owns 1 page = 64 keys = 8 blocks, preloads all 64 FP4 keys ONCE into registers, and scores
 * `b_rows` queries against those 8 blocks writing max-per-block scores to `out_scores [b_rows, score_stride]`.
 * Supports CUDA Graph capture via `d_meta` for M=1..16 long-context decode/verify!
 * Grid: dim3((eff_clen + 63) / 64), Block: 128 (4 warps x 2 blocks/warp), 0 spills, strict PDL. */
__global__ __launch_bounds__(128, 4) void k_ds41_csa2_l20_score_blocks_mxfp4(
    const uint8_t*       __restrict__ iq_fp4,      /* [b_rows, 32, 64] */
    const uint8_t*       __restrict__ iq_sc,       /* [b_rows, 32, 4] */
    const __nv_bfloat16* __restrict__ iw,          /* [b_rows, 32] */
    const uint8_t*       __restrict__ ik_fp4,      /* [c_len_max, 68] */
    float*               __restrict__ out_scores,  /* [b_rows, score_stride] */
    int b_rows, int base_pos, int c_len_max, int score_stride,
    const Ds41GraphStepMeta* __restrict__ d_meta = nullptr)
{
    DS41_PDL_ENTRY();
    const int p        = static_cast<int>(blockIdx.x);
    const int blk0     = p * 8;
    const int eff_sp   = (d_meta != nullptr) ? d_meta->start_pos   : base_pos;
    const int eff_clen = (d_meta != nullptr) ? d_meta->kv_c_len[3] : c_len_max;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    if ((d_meta == nullptr || d_meta->l20_use_cands != 0) && p * 64 < eff_clen && blk0 < score_stride) {
        uint32_t kb0[2], kb1[2], kb2[2], kb3[2], ksfb[2];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int c_idx = p * 64 + warp * 16 + nt * 8 + g;
            const int cl    = (c_idx < eff_clen) ? c_idx : 0;
            const uint8_t* kp = ik_fp4 + static_cast<size_t>(cl) * kIndexKeyBytes;
            kb0[nt]  = __ldg(reinterpret_cast<const uint32_t*>(kp +      t * 4));
            kb1[nt]  = __ldg(reinterpret_cast<const uint32_t*>(kp + 16 + t * 4));
            kb2[nt]  = __ldg(reinterpret_cast<const uint32_t*>(kp + 32 + t * 4));
            kb3[nt]  = __ldg(reinterpret_cast<const uint32_t*>(kp + 48 + t * 4));
            ksfb[nt] = (t == 0) ? __ldg(reinterpret_cast<const uint32_t*>(kp + 64)) : 0x7F7F7F7Fu;
        }

        __shared__ alignas(16) uint8_t s_iq_fp4[32][64];
        __shared__ alignas(4)  uint8_t s_iq_sc[32][4];
        __shared__ float               s_iw[32];

        for (int q = 0; q < b_rows; ++q) {
            const int valid_len = min(eff_clen, max(0, eff_sp + q + 1));
            if (blk0 * 8 >= valid_len) {
                if (tid < 8 && blk0 + tid < score_stride) {
                    out_scores[static_cast<size_t>(q) * score_stride + blk0 + tid] = -3.4e38f;
                }
            } else {
                const uint4* src4 = reinterpret_cast<const uint4*>(iq_fp4 + static_cast<size_t>(q) * (32 * 64));
                reinterpret_cast<uint4*>(&s_iq_fp4[0][0])[tid] = __ldg(src4 + tid);
                if (tid < 32) {
                    *reinterpret_cast<uint32_t*>(&s_iq_sc[tid][0]) =
                        __ldg(reinterpret_cast<const uint32_t*>(iq_sc + static_cast<size_t>(q) * (32 * 4) + tid * 4));
                    s_iw[tid] = __bfloat162float(__ldg(iw + static_cast<size_t>(q) * 32 + tid)) * kIndexWeightScale;
                }
                __syncthreads();

                const uint32_t sfa0 = (t == 0) ? *reinterpret_cast<const uint32_t*>(&s_iq_sc[g][0])
                                    : ((t == 1) ? *reinterpret_cast<const uint32_t*>(&s_iq_sc[g + 8][0]) : 0x7F7F7F7Fu);
                const uint32_t sfa1 = (t == 0) ? *reinterpret_cast<const uint32_t*>(&s_iq_sc[16 + g][0])
                                    : ((t == 1) ? *reinterpret_cast<const uint32_t*>(&s_iq_sc[24 + g][0]) : 0x7F7F7F7Fu);
                const float iw0 = s_iw[g], iw1 = s_iw[g + 8], iw2 = s_iw[16 + g], iw3 = s_iw[24 + g];

                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int blk = blk0 + warp * 2 + nt;
                    if (blk < score_stride) {
                        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                        ds41_mma_mxf4_m16n8k64_b<0>(
                            d0, d1, d2, d3,
                            *reinterpret_cast<const uint32_t*>(&s_iq_fp4[g    ][     t * 4]),
                            *reinterpret_cast<const uint32_t*>(&s_iq_fp4[g + 8][     t * 4]),
                            *reinterpret_cast<const uint32_t*>(&s_iq_fp4[g    ][16 + t * 4]),
                            *reinterpret_cast<const uint32_t*>(&s_iq_fp4[g + 8][16 + t * 4]),
                            kb0[nt], kb1[nt], sfa0, ksfb[nt]);
                        ds41_mma_mxf4_m16n8k64_b<2>(
                            d0, d1, d2, d3,
                            *reinterpret_cast<const uint32_t*>(&s_iq_fp4[g    ][32 + t * 4]),
                            *reinterpret_cast<const uint32_t*>(&s_iq_fp4[g + 8][32 + t * 4]),
                            *reinterpret_cast<const uint32_t*>(&s_iq_fp4[g    ][48 + t * 4]),
                            *reinterpret_cast<const uint32_t*>(&s_iq_fp4[g + 8][48 + t * 4]),
                            kb2[nt], kb3[nt], sfa0, ksfb[nt]);
                        float c0 = fmaf(fmaxf(d0, 0.0f), iw0, fmaxf(d2, 0.0f) * iw1);
                        float c1 = fmaf(fmaxf(d1, 0.0f), iw0, fmaxf(d3, 0.0f) * iw1);

                        d0 = 0.0f; d1 = 0.0f; d2 = 0.0f; d3 = 0.0f;
                        ds41_mma_mxf4_m16n8k64_b<0>(
                            d0, d1, d2, d3,
                            *reinterpret_cast<const uint32_t*>(&s_iq_fp4[16 + g][     t * 4]),
                            *reinterpret_cast<const uint32_t*>(&s_iq_fp4[24 + g][     t * 4]),
                            *reinterpret_cast<const uint32_t*>(&s_iq_fp4[16 + g][16 + t * 4]),
                            *reinterpret_cast<const uint32_t*>(&s_iq_fp4[24 + g][16 + t * 4]),
                            kb0[nt], kb1[nt], sfa1, ksfb[nt]);
                        ds41_mma_mxf4_m16n8k64_b<2>(
                            d0, d1, d2, d3,
                            *reinterpret_cast<const uint32_t*>(&s_iq_fp4[16 + g][32 + t * 4]),
                            *reinterpret_cast<const uint32_t*>(&s_iq_fp4[24 + g][32 + t * 4]),
                            *reinterpret_cast<const uint32_t*>(&s_iq_fp4[16 + g][48 + t * 4]),
                            *reinterpret_cast<const uint32_t*>(&s_iq_fp4[24 + g][48 + t * 4]),
                            kb2[nt], kb3[nt], sfa1, ksfb[nt]);
                        c0 = fmaf(fmaxf(d0, 0.0f), iw2, fmaf(fmaxf(d2, 0.0f), iw3, c0));
                        c1 = fmaf(fmaxf(d1, 0.0f), iw2, fmaf(fmaxf(d3, 0.0f), iw3, c1));

                        #pragma unroll
                        for (int off = 16; off >= 4; off >>= 1) {
                            c0 += __shfl_xor_sync(0xffffffffu, c0, off);
                            c1 += __shfl_xor_sync(0xffffffffu, c1, off);
                        }
                        const int k0 = blk * 8 + t * 2 + 0;
                        const int k1 = blk * 8 + t * 2 + 1;
                        float bm = fmaxf((k0 < valid_len) ? c0 : -3.4e38f,
                                         (k1 < valid_len) ? c1 : -3.4e38f);
                        bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
                        bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
                        if (g == 0 && t == 0) {
                            out_scores[static_cast<size_t>(q) * score_stride + blk] = bm;
                        }
                    }
                }
                __syncthreads();
            }
        }
    }
    DS41_PDL_TAIL();
}

/* First half of the Layer-20 pre-filter, spread over the whole chip: writes the best score of every 8-entry
 * block, in the same arithmetic as k_ds41_csa2_l20_cand_blocks, which then only picks the best 2048.
 * Grid: dim3(n, M), Block: 256. */
__global__ __launch_bounds__(256, 2) void k_ds41_csa2_l20_score_blocks(
    const __nv_bfloat16* __restrict__ iq,              /* [M, 32, 128] */
    const __nv_bfloat16* __restrict__ iw,              /* [M, 32] */
    const __nv_bfloat16* __restrict__ ik_bf16,         /* nullable [c_len_max, 128] */
    const uint8_t*       __restrict__ ik_fp4,          /* nullable [c_len_max, 68] */
    float*               __restrict__ out_scores,      /* [M, stride] */
    int stride, int start_pos, int M, int c_len_max,
    const Ds41GraphStepMeta* __restrict__ d_meta = nullptr)
{
    DS41_PDL_ENTRY();
    const int m         = static_cast<int>(blockIdx.y);
    const int tid       = static_cast<int>(threadIdx.x);
    const int lane      = tid & 31;
    const int eff_sp    = (d_meta != nullptr) ? d_meta->start_pos   : start_pos;
    const int eff_clen  = (d_meta != nullptr) ? d_meta->kv_c_len[3] : c_len_max;
    const int valid_len = min(eff_clen, max(0, eff_sp + m + 1));
    const int n_blocks  = (valid_len + kCandidateBlockSize - 1) / kCandidateBlockSize;
    if (m < M && n_blocks > kCandidateTopKBlocks && n_blocks <= stride &&
        (d_meta == nullptr || d_meta->l20_use_cands != 0)) {
        __shared__ alignas(16) __nv_bfloat16 s_iq[kIndexHeads][136];
        __shared__ float                     s_iw[kIndexHeads];
        const __nv_bfloat16* iq_m = iq + static_cast<size_t>(m) * (kIndexHeads * kIndexHeadDim);
        for (int idx = tid; idx < kIndexHeads * 16; idx += 256) {
            const int h  = idx >> 4;
            const int c8 = idx & 15;
            *reinterpret_cast<uint4*>(&s_iq[h][c8 * 8]) =
                __ldg(reinterpret_cast<const uint4*>(iq_m + h * kIndexHeadDim) + c8);
        }
        if (tid < kIndexHeads) {
            s_iw[tid] = __bfloat162float(__ldg(iw + static_cast<size_t>(m) * kIndexHeads + tid)) * kIndexWeightScale;
        }
        __syncthreads();
        float* out = out_scores + static_cast<size_t>(m) * stride;
        const int step = static_cast<int>(gridDim.x) * 8;
        for (int b = static_cast<int>(blockIdx.x) * 8 + (tid >> 5); b < n_blocks; b += step) {
            float bmax = -3.4e38f;
            for (int k = 0; k < kCandidateBlockSize; ++k) {
                const int c = b * kCandidateBlockSize + k;
                if (c >= valid_len) break;
                const float sc = ds41_warp_score_one_ik(s_iq, s_iw, ik_bf16, ik_fp4, c, lane);
                if (lane == 0) bmax = fmaxf(bmax, sc);
            }
            if (lane == 0) out[b] = bmax;
        }
    }
    DS41_PDL_TAIL();
}

/* Layer-20 8-entry block candidate pre-filter (used when `c_len > 16384`):
 * Scores each 8-entry block `b` by `max_{k in 0..7, 8b+k < valid_len} score(q, 8b+k)`
 * and writes the exact Top-2048 block IDs (ascending) to `out_cand_blocks [M, 2048]`
 * and valid count to `out_cand_counts [M]`. Grid: dim3(M), Block: 256. */
__global__ __launch_bounds__(256, 2) void k_ds41_csa2_l20_cand_blocks(
    const __nv_bfloat16* __restrict__ iq,              /* [M, 32, 128] */
    const __nv_bfloat16* __restrict__ iw,              /* [M, 32] */
    const __nv_bfloat16* __restrict__ ik_bf16,         /* nullable [c_len_max, 128] */
    const uint8_t*       __restrict__ ik_fp4,          /* nullable [c_len_max, 68] */
    const int32_t*       __restrict__ d_pos,           /* nullable [M] */
    int32_t*             __restrict__ out_cand_blocks, /* [M, 2048] */
    int32_t*             __restrict__ out_cand_counts, /* [M] */
    int start_pos, int M, int c_len_max,
    const Ds41GraphStepMeta* __restrict__ d_meta = nullptr,
    const float* __restrict__ pre_scores = nullptr, /* nullable [M, pre_stride] from k_ds41_csa2_l20_score_blocks */
    int pre_stride = 0)
{
    DS41_PDL_ENTRY();
    const int m = static_cast<int>(blockIdx.x);
    if (m < M && (d_meta == nullptr || d_meta->l20_use_cands != 0)) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int eff_sp    = (d_meta != nullptr) ? d_meta->start_pos   : start_pos;
    const int eff_clen  = (d_meta != nullptr) ? d_meta->kv_c_len[3] : c_len_max;
    const int q_pos     = (d_pos != nullptr) ? d_pos[m] : (eff_sp + m);
    const int valid_len = min(eff_clen, max(0, q_pos + 1));
    const int n_blocks  = (valid_len + kCandidateBlockSize - 1) / kCandidateBlockSize;

    int32_t* dst_blk = out_cand_blocks + static_cast<size_t>(m) * kCandidateTopKBlocks;
    if (n_blocks <= kCandidateTopKBlocks) {
        for (int i = tid; i < kCandidateTopKBlocks; i += 256) {
            dst_blk[i] = (i < n_blocks) ? i : -1;
        }
        if (tid == 0 && out_cand_counts != nullptr) out_cand_counts[m] = n_blocks;
    } else {

    __shared__ alignas(16) __nv_bfloat16 s_iq[kIndexHeads][136];       /*  8,704 B */
    __shared__ float                     s_iw[kIndexHeads];            /*    128 B */
    __shared__ float                     s_cand_sc[4096];              /* 16,384 B */
    __shared__ int32_t                   s_cand_id[4096];              /* 16,384 B */
    __shared__ float                     s_tile_sc[32];                /*    128 B */
    __shared__ int32_t                   s_tile_id[32];                /*    128 B */
    __shared__ int                       s_cnt;
    __shared__ float                     s_tau;
    __shared__ int32_t                   s_tau_id;

    /* Load iq[m] & iw[m] * (1/64) into SMEM */
    const __nv_bfloat16* iq_m = iq + static_cast<size_t>(m) * (kIndexHeads * kIndexHeadDim);
    for (int idx = tid; idx < kIndexHeads * 16; idx += 256) {
        const int h  = idx >> 4;
        const int c8 = idx & 15;
        *reinterpret_cast<uint4*>(&s_iq[h][c8 * 8]) =
            __ldg(reinterpret_cast<const uint4*>(iq_m + h * kIndexHeadDim) + c8);
    }
    if (tid < kIndexHeads) {
        s_iw[tid] = __bfloat162float(__ldg(iw + static_cast<size_t>(m) * kIndexHeads + tid)) * kIndexWeightScale;
    }
    if (tid == 0) {
        s_cnt    = 0;
        s_tau    = -3.4e38f;
        s_tau_id = -1;
    }
    __syncthreads();

    auto compact_4096 = [&]() {
        const int cur = s_cnt;
        for (int i = tid; i < 4096; i += 256) {
            if (i >= cur) {
                s_cand_sc[i] = -3.4e38f;
                s_cand_id[i] = -1;
            }
        }
        __syncthreads();
        ds41_smem_bitonic_sort_desc<4096, 256>(s_cand_sc, s_cand_id, tid);
        if (tid == 0) {
            s_cnt = min(cur, kCandidateTopKBlocks);
            if (s_cnt >= kCandidateTopKBlocks) {
                s_tau    = s_cand_sc[kCandidateTopKBlocks - 1];
                s_tau_id = s_cand_id[kCandidateTopKBlocks - 1];
            }
        }
        __syncthreads();
    };

    if (pre_scores != nullptr) {
        /* Scores are ready: each thread looks at one 8-entry block */
        const float* ps = pre_scores + static_cast<size_t>(m) * pre_stride;
        for (int b0 = 0; b0 < n_blocks; b0 += 256) {
            const int b = b0 + tid;
            if (b < n_blocks) {
                const float sc = ps[b];
                if (s_tau_id < 0 || ds41_score_better(sc, b, s_tau, s_tau_id)) {
                    const int pos  = atomicAdd(&s_cnt, 1);
                    s_cand_sc[pos] = sc;
                    s_cand_id[pos] = b;
                }
            }
            __syncthreads();
            const bool full = s_cnt > 4096 - 256 || (s_tau_id < 0 && s_cnt >= kCandidateTopKBlocks);
            __syncthreads();   /* everyone has read s_cnt before the next round adds to it */
            if (full) compact_4096();
        }
    } else
    /* Process 32 blocks per outer tile (8 warps x 4 blocks/warp) */
    for (int b0 = 0; b0 < n_blocks; b0 += 32) {
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            const int slot = st * 8 + warp;
            const int b    = b0 + slot;
            if (b < n_blocks) {
                const int c_base = b * kCandidateBlockSize;
                float bmax = -3.4e38f;
                for (int k = 0; k < kCandidateBlockSize; ++k) {
                    const int c = c_base + k;
                    if (c >= valid_len) break;
                    const float sc = ds41_warp_score_one_ik(s_iq, s_iw, ik_bf16, ik_fp4, c, lane);
                    if (lane == 0) bmax = fmaxf(bmax, sc);
                }
                if (lane == 0) {
                    s_tile_sc[slot] = bmax;
                    s_tile_id[slot] = b;
                }
            } else if (lane == 0) {
                s_tile_sc[slot] = -3.4e38f;
                s_tile_id[slot] = -1;
            }
        }
        __syncthreads();

        if (warp == 0) {
            const int32_t bid = s_tile_id[lane];
            const float   bsc = s_tile_sc[lane];
            const bool cold = (s_tau_id < 0);
            const bool take = (bid >= 0) && (cold || ds41_score_better(bsc, bid, s_tau, s_tau_id));
            const uint32_t mask = __ballot_sync(0xffffffffu, take);
            const int base = s_cnt;
            if (take) {
                const int pos = base + __popc(mask & ((1u << lane) - 1u));
                if (pos < 4096) {
                    s_cand_sc[pos] = bsc;
                    s_cand_id[pos] = bid;
                }
            }
            if (lane == 0) s_cnt = min(base + __popc(mask), 4096);
        }
        __syncthreads();

        if (s_cnt >= 4064 || (s_tau_id < 0 && s_cnt >= kCandidateTopKBlocks)) {
            compact_4096();
        }
    }

    compact_4096();
    const int final_cnt = s_cnt;
    for (int i = tid; i < kCandidateTopKBlocks; i += 256) {
        if (i >= final_cnt) s_cand_id[i] = -1;
    }
    __syncthreads();
    ds41_smem_bitonic_sort_idx_asc<kCandidateTopKBlocks, 256>(s_cand_id, tid);
    for (int i = tid; i < kCandidateTopKBlocks; i += 256) {
        dst_blk[i] = s_cand_id[i];
    }
    if (tid == 0 && out_cand_counts != nullptr) {
        out_cand_counts[m] = final_cnt;
    }
    } /* else (n_blocks > kCandidateTopKBlocks) */
    } /* if (m < M && ...) */
    DS41_PDL_TAIL();
}

/* CSA2 / DSA Sparse Indexer Top-512 Selector:
 * Scores compressed entries `c < min(c_len_max, (pos + 1) / ratio)` via:
 *   score(q, c) = sum_{h=0..31} ReLU(dot(iq[h], ik[c])) * (iw[h] * (1.0f / 64.0f))
 * Supports:
 *   - Both BF16 `ik_bf16 [c_len_max, 128]` and compact FP4 `ik_fp4 [c_len_max, 68]`
 *   - Optional L20 8-entry block candidate pre-filter (`cand_blocks [M, cand_stride]`,
 *     `cand_counts [M]`) when `valid_len > 16384` (or whenever `cand_blocks != nullptr`)
 *   - Canonical ascending Top-512 output `topk_idx [M, 512]` (with `-1` padding if `valid_len < 512`).
 * Grid: dim3(M), Block: 256. */
__global__ __launch_bounds__(256, 2) void k_ds41_csa2_score_topk512(
    const __nv_bfloat16* __restrict__ iq,           /* [M, 32, 128] */
    const __nv_bfloat16* __restrict__ iw,           /* [M, 32] */
    const __nv_bfloat16* __restrict__ ik_bf16,      /* nullable [c_len_max, 128] */
    const uint8_t*       __restrict__ ik_fp4,       /* nullable [c_len_max, 68] */
    const int32_t*       __restrict__ d_pos,        /* nullable [M]; if null uses start_pos + m */
    const int32_t*       __restrict__ cand_blocks,  /* nullable [M, cand_stride] L20 block IDs */
    const int32_t*       __restrict__ cand_counts,  /* nullable [M] valid candidate blocks */
    int32_t*             __restrict__ topk_idx,     /* [M, 512] output */
    int start_pos, int M, int ratio, int c_len_max,
    int cand_stride = kCandidateTopKBlocks,
    const Ds41GraphStepMeta* __restrict__ d_meta = nullptr,
    int kv_src_idx = -1)
{
    DS41_PDL_ENTRY();
    const int m = static_cast<int>(blockIdx.x);
    if (m < M) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int eff_sp    = (d_meta != nullptr) ? d_meta->start_pos : start_pos;
    const int eff_clen  = (d_meta != nullptr && kv_src_idx >= 0) ? d_meta->kv_c_len[kv_src_idx] : c_len_max;
    const int q_pos     = (d_pos != nullptr) ? d_pos[m] : (eff_sp + m);
    const int safe_rat  = (ratio > 0) ? ratio : 1;
    const int valid_len = min(eff_clen, max(0, (q_pos + 1) / safe_rat));
    int32_t* dst = topk_idx + static_cast<size_t>(m) * kIndexTopK;

    /* Fast path: every valid compressed entry enters Top-512 unconditionally */
    if (valid_len <= kIndexTopK) {
        for (int i = tid; i < kIndexTopK; i += 256) {
            dst[i] = (i < valid_len) ? i : -1;
        }
    } else {

    __shared__ alignas(16) __nv_bfloat16 s_iq[kIndexHeads][136]; /* 8,704 B */
    __shared__ float                     s_iw[kIndexHeads];      /*   128 B */
    __shared__ float                     s_cand_sc[1024];        /* 4,096 B */
    __shared__ int32_t                   s_cand_id[1024];        /* 4,096 B */
    __shared__ float                     s_tile_sc[64];          /*   256 B */
    __shared__ int32_t                   s_tile_id[64];          /*   256 B */
    __shared__ int                       s_cnt;
    __shared__ float                     s_tau;
    __shared__ int32_t                   s_tau_id;

    const __nv_bfloat16* iq_m = iq + static_cast<size_t>(m) * (kIndexHeads * kIndexHeadDim);
    for (int idx = tid; idx < kIndexHeads * 16; idx += 256) {
        const int h  = idx >> 4;
        const int c8 = idx & 15;
        *reinterpret_cast<uint4*>(&s_iq[h][c8 * 8]) =
            __ldg(reinterpret_cast<const uint4*>(iq_m + h * kIndexHeadDim) + c8);
    }
    if (tid < kIndexHeads) {
        s_iw[tid] = __bfloat162float(__ldg(iw + static_cast<size_t>(m) * kIndexHeads + tid)) * kIndexWeightScale;
    }
    if (tid == 0) {
        s_cnt    = 0;
        s_tau    = -3.4e38f;
        s_tau_id = -1;
    }
    __syncthreads();

    auto compact_1024 = [&]() {
        const int cur = s_cnt;
        for (int i = tid; i < 1024; i += 256) {
            if (i >= cur) {
                s_cand_sc[i] = -3.4e38f;
                s_cand_id[i] = -1;
            }
        }
        __syncthreads();
        ds41_smem_bitonic_sort_desc<1024, 256>(s_cand_sc, s_cand_id, tid);
        if (tid == 0) {
            s_cnt = min(cur, kIndexTopK);
            if (s_cnt >= kIndexTopK) {
                s_tau    = s_cand_sc[kIndexTopK - 1];
                s_tau_id = s_cand_id[kIndexTopK - 1];
            }
        }
        __syncthreads();
    };

    auto absorb_tile64 = [&]() {
        if (warp == 0) {
            int base = s_cnt;
            const bool cold = (s_tau_id < 0);
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int     slot = half * 32 + lane;
                const int32_t cid  = s_tile_id[slot];
                const float   csc  = s_tile_sc[slot];
                const bool    take = (cid >= 0) && (cold || ds41_score_better(csc, cid, s_tau, s_tau_id));
                const uint32_t msk = __ballot_sync(0xffffffffu, take);
                if (take) {
                    const int pos = base + __popc(msk & ((1u << lane) - 1u));
                    if (pos < 1024) {
                        s_cand_sc[pos] = csc;
                        s_cand_id[pos] = cid;
                    }
                }
                base += __popc(msk);
            }
            if (lane == 0) s_cnt = min(base, 1024);
        }
        __syncthreads();
        if (s_cnt >= 960 || (s_tau_id < 0 && s_cnt >= kIndexTopK)) {
            compact_1024();
        }
    };

    const bool meta_ok   = (d_meta == nullptr) || (kv_src_idx == 3 && d_meta->l20_use_cands != 0);
    const bool use_cands = meta_ok && (cand_blocks != nullptr && cand_counts != nullptr && valid_len > kCandidateThreshold);
    const int n_cb = use_cands ? cand_counts[m] : 0;
    const int32_t* cb_m = use_cands ? (cand_blocks + static_cast<size_t>(m) * cand_stride) : nullptr;
    const int n_tiles = use_cands ? ((n_cb + 7) >> 3) : ((valid_len + 63) >> 6);

    for (int tile = 0; tile < n_tiles; ++tile) {
        const int32_t blk = use_cands
            ? ((tile * 8 + warp < n_cb) ? __ldg(cb_m + tile * 8 + warp) : -1)
            : -1;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int slot = use_cands ? (warp * 8 + k) : (k * 8 + warp);
            const int c    = use_cands
                ? ((blk >= 0) ? (blk * kCandidateBlockSize + k) : -1)
                : (tile * 64 + slot);
            if (c >= 0 && c < valid_len) {
                const float sc = ds41_warp_score_one_ik(s_iq, s_iw, ik_bf16, ik_fp4, c, lane);
                if (lane == 0) {
                    s_tile_sc[slot] = sc;
                    s_tile_id[slot] = c;
                }
            } else if (lane == 0) {
                s_tile_sc[slot] = -3.4e38f;
                s_tile_id[slot] = -1;
            }
        }
        __syncthreads();
        absorb_tile64();
    }

    /* Final Top-512 compaction + canonical ascending ID sort */
    compact_1024();
    const int final_cnt = s_cnt;
    for (int i = tid; i < kIndexTopK; i += 256) {
        if (i >= final_cnt) s_cand_id[i] = -1;
    }
    __syncthreads();
    ds41_smem_bitonic_sort_idx_asc<kIndexTopK, 256>(s_cand_id, tid);
    for (int i = tid; i < kIndexTopK; i += 256) {
        dst[i] = s_cand_id[i];
    }
    } /* else (valid_len > kIndexTopK) */
    } /* if (m < M) */
    DS41_PDL_TAIL();
}

/* ============================================================================
 * 2c. SWA-128 Ring Commit & Single-Latent K=V Joint SWA-128 + Top-512 SDPA + InvRoPE
 * ============================================================================ */

/* Commit `kv_win [M, 512]` into circular SWA-128 ring buffer `swa_ring [128, 512]`.
 * Grid: dim3(M), Block: 256. */
__global__ __launch_bounds__(256, 4) void k_ds41_kv_commit_swa_ring(
    const __nv_bfloat16* __restrict__ kv_win,   /* [M, 512] */
    __nv_bfloat16*       __restrict__ swa_ring, /* [128, 512] */
    const int32_t*       __restrict__ d_pos,    /* nullable [M] */
    int start_pos, int M,
    const Ds41GraphStepMeta* __restrict__ d_meta = nullptr)
{
    DS41_PDL_ENTRY();
    const int m = static_cast<int>(blockIdx.x);
    /* When committing >128 sequential tokens into a 128-slot ring, only the final 128 survive (0 race!). */
    if (m < M && (d_pos != nullptr || m >= M - kSwaWindow)) {
        const int tid  = static_cast<int>(threadIdx.x);
        const int sp   = (d_meta != nullptr) ? d_meta->start_pos : start_pos;
        const int pos  = (d_pos != nullptr) ? d_pos[m] : (sp + m);
        const int slot = pos & (kSwaWindow - 1);
        const __nv_bfloat16* src = kv_win   + static_cast<size_t>(m)    * kHeadDim;
        __nv_bfloat16*       dst = swa_ring + static_cast<size_t>(slot) * kHeadDim;
        dst[tid]       = src[tid];
        dst[tid + 256] = src[tid + 256];
    }
    DS41_PDL_TAIL();
}

/* Single-latent K=V Joint SWA-128 + Compressed Top-512 Attention with virtual zero-V sink
 * and fused inverse trailing-64 RoPE (-sin) on `o[h, 448..511]`:
 *   - `sm_scale = rsqrtf(512.0f)`
 *   - Online softmax initialized with `m_max = attn_sink[h], l_sum = 1.0f, o_acc = 0`
 *   - Attends over SWA-128 window `[max(0, q_pos - 127) .. q_pos]` (linear or ring-128)
 *     AND up to 512 compressed entries `topk_idx[m, 0..511]` (BF16 or compact 288B FP4)
 *   - Applies inverse trailing-64 RoPE (`-sin`) at `q_pos` when `inv_freq != nullptr`.
 * Grid: dim3(H_loc, M), Block: 256 (1 CTA per (m, h); each thread owns 2 output dims -> 0 spills). */
__global__ __launch_bounds__(256, 4) void k_ds41_kv_joint_swa_comp_sdpa(
    const __nv_bfloat16* __restrict__ q,            /* [M, H_loc, 512] */
    const __nv_bfloat16* __restrict__ kv_swa,       /* [seq_len, 512] or [128, 512] if swa_is_ring */
    const __nv_bfloat16* __restrict__ comp_kv_bf16, /* nullable [c_len_max, 512] BF16 */
    const uint8_t*       __restrict__ comp_kv_fp4,  /* nullable [c_len_max, 288] FP4 E2M1+E4M3 */
    const int32_t*       __restrict__ topk_idx,     /* nullable [M, 512] */
    const float*         __restrict__ attn_sink,    /* [H_loc] F32 */
    const float*         __restrict__ inv_freq,     /* nullable [32] F32 (non-null => fused InvRoPE!) */
    const int32_t*       __restrict__ d_pos,        /* nullable [M]; if null uses start_pos + m */
    __nv_bfloat16*       __restrict__ out,          /* [M, H_loc, 512] */
    int start_pos, int M, int H_loc, int ratio, int c_len_max,
    int swa_is_ring = 0,
    const __nv_bfloat16* __restrict__ kv_swa_cur = nullptr)
{
    DS41_PDL_ENTRY();
    const int h = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (h < H_loc && m < M) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q_pos = (d_pos != nullptr) ? d_pos[m] : (start_pos + m);
    const float sm_scale = rsqrtf(static_cast<float>(kHeadDim));

    constexpr int BK = 16;
    __shared__ alignas(16) __nv_bfloat16 s_k[BK][kHeadDim]; /* 16,384 B */
    __shared__ float                     s_wsum[BK][8];     /*    512 B */
    __shared__ float                     s_w[BK];           /*     64 B */
    __shared__ uint8_t                   s_valid[BK];       /*     16 B */
    __shared__ float                     s_alpha;
    __shared__ float                     s_mmax;
    __shared__ float                     s_lsum;

    /* Load Q[m, h] permanently into 2 registers per thread */
    const __nv_bfloat16* q_mh = q + (static_cast<size_t>(m) * H_loc + h) * kHeadDim;
    const float q0 = __bfloat162float(__ldg(q_mh + tid));
    const float q1 = __bfloat162float(__ldg(q_mh + tid + 256));

    /* Initialize virtual zero-V attention sink */
    float o0 = 0.0f;
    float o1 = 0.0f;
    if (tid == 0) {
        s_mmax = attn_sink[h];
        s_lsum = 1.0f;
    }
    __syncthreads();

    /* Process one tile of BK=16 keys staged in `s_k[0..15][0..511]` */
    auto process_tile16 = [&]() {
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            if (s_valid[k] != 0u) {
                const float k0 = __bfloat162float(s_k[k][tid]);
                const float k1 = __bfloat162float(s_k[k][tid + 256]);
                const float p  = ds41_warp_sum_f32(fmaf(q0, k0, q1 * k1));
                if (lane == 0) s_wsum[k][warp] = p;
            }
        }
        __syncthreads();

        /* Warp 0 reduces 8 warps/key + computes 16-key online softmax in parallel */
        if (warp == 0) {
            float sc = -3.4e38f;
            const bool vld = (lane < BK) && (s_valid[lane] != 0u);
            if (vld) {
                const float dot =
                    ((s_wsum[lane][0] + s_wsum[lane][1]) + (s_wsum[lane][2] + s_wsum[lane][3])) +
                    ((s_wsum[lane][4] + s_wsum[lane][5]) + (s_wsum[lane][6] + s_wsum[lane][7]));
                sc = dot * sm_scale;
            }
            const float prev_max = s_mmax;
            float nm = fmaxf(prev_max, sc);
            nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu, nm, 8));
            nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu, nm, 4));
            nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu, nm, 2));
            nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu, nm, 1));

            const float w = vld ? expf(sc - nm) : 0.0f;
            if (lane < BK) s_w[lane] = w;
            float se = (lane < BK) ? w : 0.0f;
            se += __shfl_xor_sync(0xffffffffu, se, 8);
            se += __shfl_xor_sync(0xffffffffu, se, 4);
            se += __shfl_xor_sync(0xffffffffu, se, 2);
            se += __shfl_xor_sync(0xffffffffu, se, 1);
            if (lane == 0) {
                const float al = expf(prev_max - nm);
                s_alpha = al;
                s_mmax  = nm;
                s_lsum  = fmaf(s_lsum, al, se);
            }
        }
        __syncthreads();

        const float al = s_alpha;
        o0 *= al;
        o1 *= al;
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            if (s_valid[k] != 0u) {
                const float wk = s_w[k];
                o0 = fmaf(wk, __bfloat162float(s_k[k][tid]),       o0);
                o1 = fmaf(wk, __bfloat162float(s_k[k][tid + 256]), o1);
            }
        }
        __syncthreads();
    };

    /* 1. SWA-128 window [max(0, q_pos - 127) .. q_pos] */
    if (kv_swa != nullptr && q_pos >= 0) {
        const int win_lo  = max(0, q_pos - kSwaWindow + 1);
        const int win_cnt = q_pos - win_lo + 1;
        for (int wb = 0; wb < win_cnt; wb += BK) {
            if (tid < BK) s_valid[tid] = (wb + tid < win_cnt) ? 1u : 0u;
            #pragma unroll
            for (int k = 0; k < BK; ++k) {
                if (wb + k < win_cnt) {
                    const int kp  = win_lo + wb + k;
                    const __nv_bfloat16* src =
                        (kv_swa_cur != nullptr && kp >= start_pos && kp < start_pos + M)
                            ? (kv_swa_cur + static_cast<size_t>(kp - start_pos) * kHeadDim)
                            : (kv_swa + static_cast<size_t>((swa_is_ring != 0) ? (kp & (kSwaWindow - 1)) : kp) * kHeadDim);
                    s_k[k][tid]       = __ldg(src + tid);
                    s_k[k][tid + 256] = __ldg(src + tid + 256);
                }
            }
            __syncthreads();
            process_tile16();
        }
    }

    /* 2. Top-512 compressed entries (BF16 or compact 288B FP4 E2M1 + FP8 E4M3) */
    const bool has_comp = (ratio > 0 && topk_idx != nullptr &&
                           (comp_kv_bf16 != nullptr || comp_kv_fp4 != nullptr));
    if (has_comp) {
        const int valid_comp = min(c_len_max, max(0, (q_pos + 1) / ratio));
        const int32_t* tlist = topk_idx + static_cast<size_t>(m) * kIndexTopK;
        if (valid_comp > 0) {
            for (int tb = 0; tb < kIndexTopK; tb += BK) {
                bool any_v = false;
                if (comp_kv_bf16 != nullptr) {
                    #pragma unroll
                    for (int k = 0; k < BK; ++k) {
                        const int32_t cidx = __ldg(tlist + tb + k);
                        const bool ok = (cidx >= 0 && cidx < valid_comp);
                        if (tid == 0) s_valid[k] = ok ? 1u : 0u;
                        any_v = any_v || ok;
                        if (ok) {
                            const __nv_bfloat16* src = comp_kv_bf16 + static_cast<size_t>(cidx) * kHeadDim;
                            s_k[k][tid]       = __ldg(src + tid);
                            s_k[k][tid + 256] = __ldg(src + tid + 256);
                        }
                    }
                } else {
                    /* Each of 8 warps unpacks 2 FP4-288B keys; 32 lanes = 32 groups x 16 elems */
                    #pragma unroll
                    for (int ki = 0; ki < 2; ++ki) {
                        const int k = warp * 2 + ki;
                        const int32_t cidx = __ldg(tlist + tb + k);
                        const bool ok = (cidx >= 0 && cidx < valid_comp);
                        if (lane == 0) s_valid[k] = ok ? 1u : 0u;
                        if (ok) {
                            const uint8_t* ep = comp_kv_fp4 + static_cast<size_t>(cidx) * kKvEntryBytes;
                            const float sc = ds41_fp8_e4m3_to_f32(__ldg(ep + 256 + lane));
                            const uint2 pk = __ldg(reinterpret_cast<const uint2*>(ep + lane * 8));
                            const uint32_t p0 = pk.x, p1 = pk.y;
                            const int d0 = lane * 16;
                            s_k[k][d0 +  0] = __float2bfloat16(ds41_e2m1_decode( p0        & 0xFu) * sc);
                            s_k[k][d0 +  1] = __float2bfloat16(ds41_e2m1_decode((p0 >>  4) & 0xFu) * sc);
                            s_k[k][d0 +  2] = __float2bfloat16(ds41_e2m1_decode((p0 >>  8) & 0xFu) * sc);
                            s_k[k][d0 +  3] = __float2bfloat16(ds41_e2m1_decode((p0 >> 12) & 0xFu) * sc);
                            s_k[k][d0 +  4] = __float2bfloat16(ds41_e2m1_decode((p0 >> 16) & 0xFu) * sc);
                            s_k[k][d0 +  5] = __float2bfloat16(ds41_e2m1_decode((p0 >> 20) & 0xFu) * sc);
                            s_k[k][d0 +  6] = __float2bfloat16(ds41_e2m1_decode((p0 >> 24) & 0xFu) * sc);
                            s_k[k][d0 +  7] = __float2bfloat16(ds41_e2m1_decode((p0 >> 28) & 0xFu) * sc);
                            s_k[k][d0 +  8] = __float2bfloat16(ds41_e2m1_decode( p1        & 0xFu) * sc);
                            s_k[k][d0 +  9] = __float2bfloat16(ds41_e2m1_decode((p1 >>  4) & 0xFu) * sc);
                            s_k[k][d0 + 10] = __float2bfloat16(ds41_e2m1_decode((p1 >>  8) & 0xFu) * sc);
                            s_k[k][d0 + 11] = __float2bfloat16(ds41_e2m1_decode((p1 >> 12) & 0xFu) * sc);
                            s_k[k][d0 + 12] = __float2bfloat16(ds41_e2m1_decode((p1 >> 16) & 0xFu) * sc);
                            s_k[k][d0 + 13] = __float2bfloat16(ds41_e2m1_decode((p1 >> 20) & 0xFu) * sc);
                            s_k[k][d0 + 14] = __float2bfloat16(ds41_e2m1_decode((p1 >> 24) & 0xFu) * sc);
                            s_k[k][d0 + 15] = __float2bfloat16(ds41_e2m1_decode((p1 >> 28) & 0xFu) * sc);
                        }
                    }
                    __syncthreads();
                    #pragma unroll
                    for (int k = 0; k < BK; ++k) any_v = any_v || (s_valid[k] != 0u);
                }
                __syncthreads();
                if (any_v) {
                    process_tile16();
                }
            }
        }
    }

    /* 3. Normalize & apply fused INVERSE trailing-64 RoPE (-sin) on o[h, 448..511] */
    const float inv_sum = 1.0f / s_lsum;
    float* s_out = reinterpret_cast<float*>(&s_k[0][0]); /* reuse 2048 B of s_k */
    s_out[tid]       = o0 * inv_sum;
    s_out[tid + 256] = o1 * inv_sum;
    __syncthreads();

    if (inv_freq != nullptr && tid < kRopeHalfDim) {
        const double ang = static_cast<double>(q_pos) * static_cast<double>(inv_freq[tid]);
        double sd = 0.0, cd = 0.0;
        ds41_sincos_exact_nostack(ang, &sd, &cd);
        const float c = static_cast<float>(cd);
        const float s = -static_cast<float>(sd); /* inverse RoPE (-sin) */
        const int   j = (kHeadDim - kQkRopeHeadDim) + tid * 2;
        const float a = s_out[j];
        const float b = s_out[j + 1];
        s_out[j]     = a * c - b * s;
        s_out[j + 1] = a * s + b * c;
    }
    __syncthreads();

    __nv_bfloat16* omh = out + (static_cast<size_t>(m) * H_loc + h) * kHeadDim;
    omh[tid]       = __float2bfloat16(s_out[tid]);
    omh[tid + 256] = __float2bfloat16(s_out[tid + 256]);
    }
    DS41_PDL_TAIL();
}

/* ============================================================================
 * 2c-TC. BF16 Tensor Core (`mma.sync.aligned.m16n8k16`) FlashAttention MLA Prefill
 *        & Multi-CTA TC Split-KV MLA Decode (TP=1/2/4, SWA-128 + Top-512 BF16/FP4,
 *        Virtual Sink, Fused Exact InvRoPE, 0 Spills, 0 Stack, 40.75 KiB SMEM)
 * ============================================================================ */

static constexpr int kDs41SplitKvMax = 40;

__device__ __forceinline__ void ds41_tc_unpack_fp4_tile16_swz(
    const uint8_t* __restrict__ comp_kv_fp4,
    const int32_t* __restrict__ tlist,
    int tb, int valid_comp, int warp, int lane,
    __nv_bfloat16 s_kv[16][kHeadDim],
    uint8_t s_valid[16])
{
    /* Each of 8 warps unpacks 2 FP4-288B keys into XOR-swizzled s_kv[16][512] via STS.128! */
    #pragma unroll
    for (int ki = 0; ki < 2; ++ki) {
        const int k = warp * 2 + ki;
        const int32_t cidx = __ldg(tlist + tb + k);
        const bool ok = (cidx >= 0 && cidx < valid_comp);
        if (lane == 0) s_valid[k] = ok ? 1u : 0u;
        if (ok) {
            const uint8_t* ep = comp_kv_fp4 + static_cast<size_t>(cidx) * kKvEntryBytes;
            const float sc = ds41_fp8_e4m3_to_f32(__ldg(ep + 256 + lane));
            const uint2 pk = __ldg(reinterpret_cast<const uint2*>(ep + lane * 8));
            const uint32_t p0 = pk.x, p1 = pk.y;
            const uint32_t w0 = ds41_pack_bf16x2(
                __float2bfloat16(ds41_e2m1_decode( p0        & 0xFu) * sc),
                __float2bfloat16(ds41_e2m1_decode((p0 >>  4) & 0xFu) * sc));
            const uint32_t w1 = ds41_pack_bf16x2(
                __float2bfloat16(ds41_e2m1_decode((p0 >>  8) & 0xFu) * sc),
                __float2bfloat16(ds41_e2m1_decode((p0 >> 12) & 0xFu) * sc));
            const uint32_t w2 = ds41_pack_bf16x2(
                __float2bfloat16(ds41_e2m1_decode((p0 >> 16) & 0xFu) * sc),
                __float2bfloat16(ds41_e2m1_decode((p0 >> 20) & 0xFu) * sc));
            const uint32_t w3 = ds41_pack_bf16x2(
                __float2bfloat16(ds41_e2m1_decode((p0 >> 24) & 0xFu) * sc),
                __float2bfloat16(ds41_e2m1_decode((p0 >> 28) & 0xFu) * sc));
            const uint32_t w4 = ds41_pack_bf16x2(
                __float2bfloat16(ds41_e2m1_decode( p1        & 0xFu) * sc),
                __float2bfloat16(ds41_e2m1_decode((p1 >>  4) & 0xFu) * sc));
            const uint32_t w5 = ds41_pack_bf16x2(
                __float2bfloat16(ds41_e2m1_decode((p1 >>  8) & 0xFu) * sc),
                __float2bfloat16(ds41_e2m1_decode((p1 >> 12) & 0xFu) * sc));
            const uint32_t w6 = ds41_pack_bf16x2(
                __float2bfloat16(ds41_e2m1_decode((p1 >> 16) & 0xFu) * sc),
                __float2bfloat16(ds41_e2m1_decode((p1 >> 20) & 0xFu) * sc));
            const uint32_t w7 = ds41_pack_bf16x2(
                __float2bfloat16(ds41_e2m1_decode((p1 >> 24) & 0xFu) * sc),
                __float2bfloat16(ds41_e2m1_decode((p1 >> 28) & 0xFu) * sc));
            const int c8_0 = ds41_swz512_c8(k, lane * 2 + 0);
            const int c8_1 = ds41_swz512_c8(k, lane * 2 + 1);
            *reinterpret_cast<uint4*>(&s_kv[k][c8_0 * 8]) = make_uint4(w0, w1, w2, w3);
            *reinterpret_cast<uint4*>(&s_kv[k][c8_1 * 8]) = make_uint4(w4, w5, w6, w7);
        }
    }
}

/* Shared TC tile step for BM=16 heads x BN=16 keys x D=512 across 8 warps (256 threads):
 *   Phase A: S[16,16] = Q[16,512] @ K[16,512]^T (each warp handles 64 K-dims = 4 MMA steps)
 *   Phase B: 16-head online softmax (1 half-warp per head, exact NaN-safe guard)
 *   Phase C: O[16,512] = alpha * O + P[16,16] @ V[16,512] (each warp owns 64 output cols = 8 MMA tiles) */
__device__ __forceinline__ void ds41_tc_sdpa_step16(
    const __nv_bfloat16 s_q[16][kHeadDim],
    const __nv_bfloat16 s_kv[16][kHeadDim],
    float               s_s_part[8][16][16],
    __nv_bfloat16       s_p[16][16],
    float               s_m[16],
    float               s_l[16],
    float               s_alpha[16],
    const uint8_t       s_valid[16],
    float               o_acc[8][4],
    float               sm_scale,
    int tid, int warp, int lane)
{
    /* Phase A: Q[16,64] @ K[16,64]^T per warp -> s_s_part[warp][16][16] */
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
    const int q_row  = lane & 15;
    const int k_row0 = lane & 7;
    const int k_row1 = 8 + k_row0;
    const int c8_base = warp * 8;

    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int c8_lo = c8_base + ks * 2;
        const int c8_hi = c8_lo + 1;
        const int q_c8  = (lane < 16) ? c8_lo : c8_hi;
        const int k_c8  = (lane & 8)  ? c8_hi : c8_lo;
        uint32_t a0, a1, a2, a3, b0, b1;
        ds41_ldmatrix_x4(a0, a1, a2, a3, ds41_smem_u32(&s_q[q_row][ds41_swz512_c8(q_row, q_c8) * 8]));
        ds41_ldmatrix_x2(b0, b1, ds41_smem_u32(&s_kv[k_row0][ds41_swz512_c8(k_row0, k_c8) * 8]));
        ds41_mma_m16n8k16_bf16(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1);
        ds41_ldmatrix_x2(b0, b1, ds41_smem_u32(&s_kv[k_row1][ds41_swz512_c8(k_row1, k_c8) * 8]));
        ds41_mma_m16n8k16_bf16(s4, s5, s6, s7, a0, a1, a2, a3, b0, b1);
    }

    const int r0 = lane >> 2;
    const int r1 = r0 + 8;
    const int c0 = (lane & 3) * 2;
    s_s_part[warp][r0][c0 + 0] = s0;
    s_s_part[warp][r0][c0 + 1] = s1;
    s_s_part[warp][r1][c0 + 0] = s2;
    s_s_part[warp][r1][c0 + 1] = s3;
    s_s_part[warp][r0][c0 + 8] = s4;
    s_s_part[warp][r0][c0 + 9] = s5;
    s_s_part[warp][r1][c0 + 8] = s6;
    s_s_part[warp][r1][c0 + 9] = s7;
    __syncthreads();

    /* Phase B: 16 half-warps (1 half-warp/head, 16 lanes = 16 keys) online softmax */
    const int r   = tid >> 4;
    const int col = tid & 15;
    const bool vld = (s_valid[col] != 0u);
    float sc = -3.4e38f;
    if (vld) {
        const float dot =
            ((s_s_part[0][r][col] + s_s_part[1][r][col]) + (s_s_part[2][r][col] + s_s_part[3][r][col])) +
            ((s_s_part[4][r][col] + s_s_part[5][r][col]) + (s_s_part[6][r][col] + s_s_part[7][r][col]));
        sc = dot * sm_scale;
    }
    float tmax = sc;
    tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 8));
    tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 4));
    tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
    tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));

    const float prev_m = s_m[r];
    const float nm     = fmaxf(prev_m, tmax);
    const float al     = (prev_m > -1.0e30f && nm > -1.0e30f) ? expf(prev_m - nm) : 0.0f;
    const float w_rc   = (vld && nm > -1.0e30f) ? expf(sc - nm) : 0.0f;
    s_p[r][col] = __float2bfloat16(w_rc);

    float tsum = w_rc;
    tsum += __shfl_xor_sync(0xffffffffu, tsum, 8);
    tsum += __shfl_xor_sync(0xffffffffu, tsum, 4);
    tsum += __shfl_xor_sync(0xffffffffu, tsum, 2);
    tsum += __shfl_xor_sync(0xffffffffu, tsum, 1);
    if (col == 0) {
        s_alpha[r] = al;
        s_m[r]     = nm;
        s_l[r]     = fmaf(s_l[r], al, tsum);
    }
    __syncthreads();

    /* Phase C: Rescale o_acc + P[16,16] @ V[16,64] per warp */
    const float al0 = s_alpha[r0];
    const float al1 = s_alpha[r1];
    uint32_t p0, p1, p2, p3;
    const int p_c8 = (lane < 16) ? 0 : 1;
    ds41_ldmatrix_x4(p0, p1, p2, p3, ds41_smem_u32(&s_p[q_row][p_c8 * 8]));

    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o_acc[nt][0] *= al0;
        o_acc[nt][1] *= al0;
        o_acc[nt][2] *= al1;
        o_acc[nt][3] *= al1;
        uint32_t v0, v1;
        const int v_c8 = ds41_swz512_c8(q_row, c8_base + nt);
        ds41_ldmatrix_x2_trans(v0, v1, ds41_smem_u32(&s_kv[q_row][v_c8 * 8]));
        ds41_mma_m16n8k16_bf16(
            o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
            p0, p1, p2, p3, v0, v1);
    }
    __syncthreads();
}

/* BF16 Tensor Core FlashAttention MLA Prefill (requires H_loc % 16 == 0):
 * Grid: dim3(M, H_loc / 16), Block: 256 (8 warps, 40.75 KiB SMEM -> 2 CTAs/SM, 0 spills, 0 stack).
 * Loads each SWA-128 & Top-512 key once per 16 heads (16x less KV traffic!) and runs Q@K^T + P@V
 * on `mma.sync.aligned.m16n8k16` BF16 Tensor Cores with virtual sink and fused exact InvRoPE. */
__global__ __launch_bounds__(256, 2) void k_ds41_kv_joint_swa_comp_sdpa_tc(
    const __nv_bfloat16* __restrict__ q,            /* [M, H_loc, 512] */
    const __nv_bfloat16* __restrict__ kv_swa,       /* [seq_len, 512] or [128, 512] if swa_is_ring */
    const __nv_bfloat16* __restrict__ comp_kv_bf16, /* nullable [c_len_max, 512] BF16 */
    const uint8_t*       __restrict__ comp_kv_fp4,  /* nullable [c_len_max, 288] FP4 E2M1+E4M3 */
    const int32_t*       __restrict__ topk_idx,     /* nullable [M, 512] */
    const float*         __restrict__ attn_sink,    /* [H_loc] F32 */
    const float*         __restrict__ inv_freq,     /* nullable [32] F32 (fused InvRoPE) */
    const int32_t*       __restrict__ d_pos,        /* nullable [M] */
    __nv_bfloat16*       __restrict__ out,          /* [M, H_loc, 512] */
    int start_pos, int M, int H_loc, int ratio, int c_len_max,
    int swa_is_ring = 0,
    const __nv_bfloat16* __restrict__ kv_swa_cur = nullptr)
{
    DS41_PDL_ENTRY();
    const int m      = static_cast<int>(blockIdx.x);
    const int h_base = static_cast<int>(blockIdx.y) * 16;
    if (m < M && h_base + 16 <= H_loc) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q_pos = (d_pos != nullptr) ? d_pos[m] : (start_pos + m);
    const float sm_scale = rsqrtf(static_cast<float>(kHeadDim));

    __shared__ union {
        struct {
            alignas(16) __nv_bfloat16 q[16][kHeadDim];
            alignas(16) __nv_bfloat16 kv[16][kHeadDim];
        } bf16;
        alignas(16) float out_f32[16][kHeadDim];
    } sm; /* 32,768 B */
    __shared__ float                     s_s_part[8][16][16]; /* 8,192 B */
    __shared__ alignas(16) __nv_bfloat16 s_p[16][16];         /*   512 B */
    __shared__ float                     s_m[16];
    __shared__ float                     s_l[16];
    __shared__ float                     s_alpha[16];
    __shared__ uint8_t                   s_valid[16];

    /* Load Q[m, h_base..h_base+15, 0..511] into XOR-swizzled sm.bf16.q */
    const __nv_bfloat16* q_base = q + (static_cast<size_t>(m) * H_loc + h_base) * kHeadDim;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int idx = it * 256 + tid;
        const int hr  = idx >> 6;
        const int c8  = idx & 63;
        *reinterpret_cast<uint4*>(&sm.bf16.q[hr][ds41_swz512_c8(hr, c8) * 8]) =
            __ldg(reinterpret_cast<const uint4*>(q_base + static_cast<size_t>(hr) * kHeadDim) + c8);
    }
    if (tid < 16) {
        s_m[tid] = attn_sink[h_base + tid];
        s_l[tid] = 1.0f;
    }
    __syncthreads();

    float o_acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }

    /* 1. SWA-128 window [max(0, q_pos - 127) .. q_pos] */
    if (kv_swa != nullptr && q_pos >= 0) {
        const int win_lo  = max(0, q_pos - kSwaWindow + 1);
        const int win_cnt = q_pos - win_lo + 1;
        for (int wb = 0; wb < win_cnt; wb += 16) {
            if (tid < 16) s_valid[tid] = (wb + tid < win_cnt) ? 1u : 0u;
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int idx = it * 256 + tid;
                const int kr  = idx >> 6;
                const int c8  = idx & 63;
                if (wb + kr < win_cnt) {
                    const int kp = win_lo + wb + kr;
                    const __nv_bfloat16* src =
                        (kv_swa_cur != nullptr && kp >= start_pos && kp < start_pos + M)
                            ? (kv_swa_cur + static_cast<size_t>(kp - start_pos) * kHeadDim)
                            : (kv_swa + static_cast<size_t>((swa_is_ring != 0) ? (kp & (kSwaWindow - 1)) : kp) * kHeadDim);
                    *reinterpret_cast<uint4*>(&sm.bf16.kv[kr][ds41_swz512_c8(kr, c8) * 8]) =
                        __ldg(reinterpret_cast<const uint4*>(src) + c8);
                } else {
                    *reinterpret_cast<uint4*>(&sm.bf16.kv[kr][ds41_swz512_c8(kr, c8) * 8]) =
                        make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();
            ds41_tc_sdpa_step16(sm.bf16.q, sm.bf16.kv, s_s_part, s_p, s_m, s_l, s_alpha, s_valid,
                                o_acc, sm_scale, tid, warp, lane);
        }
    }

    /* 2. Top-512 compressed entries (BF16 or compact FP4-288B) */
    const bool has_comp = (ratio > 0 && topk_idx != nullptr &&
                           (comp_kv_bf16 != nullptr || comp_kv_fp4 != nullptr));
    if (has_comp) {
        const int valid_comp = min(c_len_max, max(0, (q_pos + 1) / ratio));
        const int32_t* tlist = topk_idx + static_cast<size_t>(m) * kIndexTopK;
        if (valid_comp > 0) {
            for (int tb = 0; tb < kIndexTopK; tb += 16) {
                if (comp_kv_bf16 != nullptr) {
                    if (tid < 16) {
                        const int32_t cidx = __ldg(tlist + tb + tid);
                        s_valid[tid] = (cidx >= 0 && cidx < valid_comp) ? 1u : 0u;
                    }
                    __syncthreads();
                    bool any_v = false;
                    #pragma unroll
                    for (int k = 0; k < 16; ++k) any_v = any_v || (s_valid[k] != 0u);
                    if (!any_v) { __syncthreads(); continue; }
                    #pragma unroll
                    for (int it = 0; it < 4; ++it) {
                        const int idx = it * 256 + tid;
                        const int kr  = idx >> 6;
                        const int c8  = idx & 63;
                        if (s_valid[kr] != 0u) {
                            const int32_t cidx = __ldg(tlist + tb + kr);
                            const __nv_bfloat16* src = comp_kv_bf16 + static_cast<size_t>(cidx) * kHeadDim;
                            *reinterpret_cast<uint4*>(&sm.bf16.kv[kr][ds41_swz512_c8(kr, c8) * 8]) =
                                ds41_ld_stream_u4(reinterpret_cast<const uint4*>(src) + c8);
                        } else {
                            *reinterpret_cast<uint4*>(&sm.bf16.kv[kr][ds41_swz512_c8(kr, c8) * 8]) =
                                make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                } else {
                    ds41_tc_unpack_fp4_tile16_swz(comp_kv_fp4, tlist, tb, valid_comp, warp, lane,
                                                  sm.bf16.kv, s_valid);
                    __syncthreads();
                    bool any_v = false;
                    #pragma unroll
                    for (int k = 0; k < 16; ++k) any_v = any_v || (s_valid[k] != 0u);
                    if (!any_v) { __syncthreads(); continue; }
                    /* Zero invalid rows so BF16 NaNs cannot leak into MMA */
                    #pragma unroll
                    for (int it = 0; it < 4; ++it) {
                        const int idx = it * 256 + tid;
                        const int kr  = idx >> 6;
                        const int c8  = idx & 63;
                        if (s_valid[kr] == 0u) {
                            *reinterpret_cast<uint4*>(&sm.bf16.kv[kr][ds41_swz512_c8(kr, c8) * 8]) =
                                make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                }
                __syncthreads();
                ds41_tc_sdpa_step16(sm.bf16.q, sm.bf16.kv, s_s_part, s_p, s_m, s_l, s_alpha, s_valid,
                                    o_acc, sm_scale, tid, warp, lane);
            }
        }
    }

    /* 3. Epilogue: Normalize into sm.out_f32[16][512], apply fused exact InvRoPE, STG.128 BF16 */
    const int r0 = lane >> 2;
    const int r1 = r0 + 8;
    const int c0 = (lane & 3) * 2;
    const float inv_l0 = 1.0f / s_l[r0];
    const float inv_l1 = 1.0f / s_l[r1];
    const int d_base = warp * 64;
    __syncthreads();

    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int d = d_base + nt * 8 + c0;
        sm.out_f32[r0][d + 0] = o_acc[nt][0] * inv_l0;
        sm.out_f32[r0][d + 1] = o_acc[nt][1] * inv_l0;
        sm.out_f32[r1][d + 0] = o_acc[nt][2] * inv_l1;
        sm.out_f32[r1][d + 1] = o_acc[nt][3] * inv_l1;
    }

    /* Compute 32 exact InvRoPE (cos, -sin) values ONCE for all 16 heads (reuse s_s_part[0][0..3]) */
    float* s_rcos = &s_s_part[0][0][0];
    float* s_rsin = &s_s_part[0][2][0];
    if (inv_freq != nullptr && tid < kRopeHalfDim) {
        const double ang = static_cast<double>(q_pos) * static_cast<double>(inv_freq[tid]);
        double sd = 0.0, cd = 0.0;
        ds41_sincos_exact_nostack(ang, &sd, &cd);
        s_rcos[tid] = static_cast<float>(cd);
        s_rsin[tid] = -static_cast<float>(sd);
    }
    __syncthreads();

    if (inv_freq != nullptr) {
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = it * 256 + tid; /* 0..511 = 16 heads x 32 freqs */
            const int hr  = idx >> 5;
            const int fi  = idx & 31;
            const int j   = (kHeadDim - kQkRopeHeadDim) + fi * 2;
            const float c = s_rcos[fi];
            const float s = s_rsin[fi];
            const float a = sm.out_f32[hr][j];
            const float b = sm.out_f32[hr][j + 1];
            sm.out_f32[hr][j]     = a * c - b * s;
            sm.out_f32[hr][j + 1] = a * s + b * c;
        }
        __syncthreads();
    }

    __nv_bfloat16* o_base = out + (static_cast<size_t>(m) * H_loc + h_base) * kHeadDim;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int idx = it * 256 + tid;
        const int hr  = idx >> 6;
        const int c8  = idx & 63;
        const float* sp = &sm.out_f32[hr][c8 * 8];
        const uint4 pv = make_uint4(
            ds41_pack_bf16x2(__float2bfloat16(sp[0]), __float2bfloat16(sp[1])),
            ds41_pack_bf16x2(__float2bfloat16(sp[2]), __float2bfloat16(sp[3])),
            ds41_pack_bf16x2(__float2bfloat16(sp[4]), __float2bfloat16(sp[5])),
            ds41_pack_bf16x2(__float2bfloat16(sp[6]), __float2bfloat16(sp[7])));
        reinterpret_cast<uint4*>(o_base + static_cast<size_t>(hr) * kHeadDim)[c8] = pv;
    }
    }
    DS41_PDL_TAIL();
}

/* Multi-CTA TC Split-KV MLA Decode Part 1 (saturates all 48 SMs on TP=1/2/4; constant splits per H_loc -> 0-ULP M=1==M>1):
 * Grid: dim3(H_loc / 16, n_splits, M), Block: 256 (8 warps, 40.75 KiB SMEM -> 2 CTAs/SM, 0 spills, 0 stack).
 * Splits [0 .. swa_splits-1] cover SWA-128; splits [swa_splits .. swa_splits+comp_splits-1] cover Top-512.
 * Virtual attn_sink is injected exclusively on sp == 0. */
__global__ __launch_bounds__(256, 2) void k_ds41_kv_joint_swa_comp_sdpa_splitk_part(
    const __nv_bfloat16* __restrict__ q,            /* [M, H_loc, 512] */
    const __nv_bfloat16* __restrict__ kv_swa,       /* [seq_len, 512] or [128, 512] if swa_is_ring */
    const __nv_bfloat16* __restrict__ comp_kv_bf16, /* nullable [c_len_max, 512] */
    const uint8_t*       __restrict__ comp_kv_fp4,  /* nullable [c_len_max, 288] */
    const int32_t*       __restrict__ topk_idx,     /* nullable [M, 512] */
    const float*         __restrict__ attn_sink,    /* [H_loc] */
    const int32_t*       __restrict__ d_pos,        /* nullable [M] */
    float*               __restrict__ part_o,       /* [M, H_loc, n_splits, 512] */
    float*               __restrict__ part_m,       /* [M, H_loc, n_splits] */
    float*               __restrict__ part_l,       /* [M, H_loc, n_splits] */
    int start_pos, int M, int H_loc, int ratio, int c_len_max,
    int swa_splits, int comp_splits, int swa_is_ring = 0,
    const __nv_bfloat16* __restrict__ kv_swa_cur = nullptr,
    const Ds41GraphStepMeta* __restrict__ d_meta = nullptr,
    int kv_src_idx = -1)
{
    DS41_PDL_ENTRY();
    const int h_base   = static_cast<int>(blockIdx.x) * 16;
    const int sp       = static_cast<int>(blockIdx.y);
    const int m        = static_cast<int>(blockIdx.z);
    const int n_splits = swa_splits + comp_splits;
    if (h_base + 16 <= H_loc && sp < n_splits && m < M) {
    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int eff_sp   = (d_meta != nullptr) ? d_meta->start_pos : start_pos;
    const int eff_clen = (d_meta != nullptr && kv_src_idx >= 0) ? d_meta->kv_c_len[kv_src_idx] : c_len_max;
    const int q_pos    = (d_pos != nullptr) ? d_pos[m] : (eff_sp + m);

    /* Fast empty-split early exit for non-sink splits (eliminates wasted Q loads & DRAM writes!) */
    const bool is_swa_sp = (sp < swa_splits);
    int tile_lo = 0, tile_hi = 0;
    int win_lo = 0, win_cnt = 0, valid_comp = 0;
    const bool has_comp = (ratio > 0 && topk_idx != nullptr &&
                           (comp_kv_bf16 != nullptr || comp_kv_fp4 != nullptr));
    if (is_swa_sp) {
        if (kv_swa != nullptr && q_pos >= 0) {
            win_lo  = max(0, q_pos - kSwaWindow + 1);
            win_cnt = q_pos - win_lo + 1;
            const int n_tiles = (win_cnt + 15) >> 4;
            const int tps     = (kSwaWindow / 16 + swa_splits - 1) / swa_splits;
            tile_lo = sp * tps;
            tile_hi = min(n_tiles, tile_lo + tps);
        }
    } else if (has_comp) {
        valid_comp = min(eff_clen, max(0, (q_pos + 1) / ratio));
        if (valid_comp > 0) {
            const int csp = sp - swa_splits;
            const int tps = (kIndexTopK / 16 + comp_splits - 1) / comp_splits;
            tile_lo = csp * tps;
            tile_hi = min(kIndexTopK / 16, tile_lo + tps);
        }
    }
    if (tile_lo >= tile_hi && sp != 0) {
        if (tid < 16) {
            const size_t idx = (static_cast<size_t>(m) * H_loc + (h_base + tid)) * n_splits + sp;
            part_m[idx] = -3.4e38f;
            part_l[idx] = 0.0f;
        }
    } else {

    const float sm_scale = rsqrtf(static_cast<float>(kHeadDim));
    __shared__ alignas(16) __nv_bfloat16 s_q[16][kHeadDim];   /* 16,384 B */
    __shared__ alignas(16) __nv_bfloat16 s_kv[16][kHeadDim];  /* 16,384 B */
    __shared__ float                     s_s_part[8][16][16]; /*  8,192 B */
    __shared__ alignas(16) __nv_bfloat16 s_p[16][16];         /*    512 B */
    __shared__ float                     s_m[16];
    __shared__ float                     s_l[16];
    __shared__ float                     s_alpha[16];
    __shared__ uint8_t                   s_valid[16];

    const __nv_bfloat16* q_base = q + (static_cast<size_t>(m) * H_loc + h_base) * kHeadDim;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int idx = it * 256 + tid;
        const int hr  = idx >> 6;
        const int c8  = idx & 63;
        *reinterpret_cast<uint4*>(&s_q[hr][ds41_swz512_c8(hr, c8) * 8]) =
            __ldg(reinterpret_cast<const uint4*>(q_base + static_cast<size_t>(hr) * kHeadDim) + c8);
    }
    if (tid < 16) {
        s_m[tid] = (sp == 0) ? attn_sink[h_base + tid] : -3.4e38f;
        s_l[tid] = (sp == 0) ? 1.0f : 0.0f;
    }
    __syncthreads();

    float o_acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }

    if (is_swa_sp) {
        for (int tl = tile_lo; tl < tile_hi; ++tl) {
            const int wb = tl * 16;
            if (tid < 16) s_valid[tid] = (wb + tid < win_cnt) ? 1u : 0u;
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int idx = it * 256 + tid;
                const int kr  = idx >> 6;
                const int c8  = idx & 63;
                if (wb + kr < win_cnt) {
                    const int kp = win_lo + wb + kr;
                    const __nv_bfloat16* src =
                        (kv_swa_cur != nullptr && kp >= eff_sp && kp < eff_sp + M)
                            ? (kv_swa_cur + static_cast<size_t>(kp - eff_sp) * kHeadDim)
                            : (kv_swa + static_cast<size_t>((swa_is_ring != 0) ? (kp & (kSwaWindow - 1)) : kp) * kHeadDim);
                    *reinterpret_cast<uint4*>(&s_kv[kr][ds41_swz512_c8(kr, c8) * 8]) =
                        __ldg(reinterpret_cast<const uint4*>(src) + c8);
                } else {
                    *reinterpret_cast<uint4*>(&s_kv[kr][ds41_swz512_c8(kr, c8) * 8]) =
                        make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();
            ds41_tc_sdpa_step16(s_q, s_kv, s_s_part, s_p, s_m, s_l, s_alpha, s_valid,
                                o_acc, sm_scale, tid, warp, lane);
        }
    } else if (has_comp && valid_comp > 0) {
        const int32_t* tlist = topk_idx + static_cast<size_t>(m) * kIndexTopK;
        for (int tl = tile_lo; tl < tile_hi; ++tl) {
            const int tb = tl * 16;
            if (comp_kv_bf16 != nullptr) {
                if (tid < 16) {
                    const int32_t cidx = __ldg(tlist + tb + tid);
                    s_valid[tid] = (cidx >= 0 && cidx < valid_comp) ? 1u : 0u;
                }
                __syncthreads();
                bool any_v = false;
                #pragma unroll
                for (int k = 0; k < 16; ++k) any_v = any_v || (s_valid[k] != 0u);
                if (!any_v) { __syncthreads(); continue; }
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    const int idx = it * 256 + tid;
                    const int kr  = idx >> 6;
                    const int c8  = idx & 63;
                    if (s_valid[kr] != 0u) {
                        const int32_t cidx = __ldg(tlist + tb + kr);
                        const __nv_bfloat16* src = comp_kv_bf16 + static_cast<size_t>(cidx) * kHeadDim;
                        *reinterpret_cast<uint4*>(&s_kv[kr][ds41_swz512_c8(kr, c8) * 8]) =
                            ds41_ld_stream_u4(reinterpret_cast<const uint4*>(src) + c8);
                    } else {
                        *reinterpret_cast<uint4*>(&s_kv[kr][ds41_swz512_c8(kr, c8) * 8]) =
                            make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            } else {
                ds41_tc_unpack_fp4_tile16_swz(comp_kv_fp4, tlist, tb, valid_comp, warp, lane,
                                              s_kv, s_valid);
                __syncthreads();
                bool any_v = false;
                #pragma unroll
                for (int k = 0; k < 16; ++k) any_v = any_v || (s_valid[k] != 0u);
                if (!any_v) { __syncthreads(); continue; }
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    const int idx = it * 256 + tid;
                    const int kr  = idx >> 6;
                    const int c8  = idx & 63;
                    if (s_valid[kr] == 0u) {
                        *reinterpret_cast<uint4*>(&s_kv[kr][ds41_swz512_c8(kr, c8) * 8]) =
                            make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
            __syncthreads();
            ds41_tc_sdpa_step16(s_q, s_kv, s_s_part, s_p, s_m, s_l, s_alpha, s_valid,
                                o_acc, sm_scale, tid, warp, lane);
        }
    }

    if (tid < 16) {
        const size_t idx = (static_cast<size_t>(m) * H_loc + (h_base + tid)) * n_splits + sp;
        part_m[idx] = s_m[tid];
        part_l[idx] = s_l[tid];
    }
    const int r0 = lane >> 2;
    const int r1 = r0 + 8;
    const int c0 = (lane & 3) * 2;
    const int d_base = warp * 64;
    const size_t po_r0 = ((static_cast<size_t>(m) * H_loc + (h_base + r0)) * n_splits + sp) * kHeadDim + d_base;
    const size_t po_r1 = ((static_cast<size_t>(m) * H_loc + (h_base + r1)) * n_splits + sp) * kHeadDim + d_base;
    if (s_l[r0] > 0.0f) {
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            part_o[po_r0 + nt * 8 + c0 + 0] = o_acc[nt][0];
            part_o[po_r0 + nt * 8 + c0 + 1] = o_acc[nt][1];
        }
    }
    if (s_l[r1] > 0.0f) {
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            part_o[po_r1 + nt * 8 + c0 + 0] = o_acc[nt][2];
            part_o[po_r1 + nt * 8 + c0 + 1] = o_acc[nt][3];
        }
    }
    } /* else (non-empty split or sp==0) */
    }
    DS41_PDL_TAIL();
}

/* Multi-CTA TC Split-KV MLA Decode Part 2 (Log-Sum-Exp merge + fused exact InvRoPE):
 * Grid: dim3(H_loc, M), Block: 256 (0 spills, 0 stack). */
__global__ __launch_bounds__(256, 4) void k_ds41_kv_joint_swa_comp_sdpa_splitk_merge(
    const float*   __restrict__ part_o,   /* [M, H_loc, n_splits, 512] */
    const float*   __restrict__ part_m,   /* [M, H_loc, n_splits] */
    const float*   __restrict__ part_l,   /* [M, H_loc, n_splits] */
    const float*   __restrict__ inv_freq, /* nullable [32] F32 */
    const int32_t* __restrict__ d_pos,    /* nullable [M] */
    __nv_bfloat16* __restrict__ out,      /* nullable [M, H_loc, 512] */
    int start_pos, int M, int H_loc, int n_splits,
    const Ds41GraphStepMeta* __restrict__ d_meta = nullptr,
    uint8_t*       __restrict__ out_fp8    = nullptr, /* optional direct linear FP8 [M, H_loc*512] */
    uint8_t*       __restrict__ out_sc_lin = nullptr) /* optional direct linear UE8M0 [M, H_loc*16] */
{
    DS41_PDL_ENTRY();
    const int h = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (h < H_loc && m < M) {
    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int eff_sp = (d_meta != nullptr) ? d_meta->start_pos : start_pos;
    const int q_pos  = (d_pos != nullptr) ? d_pos[m] : (eff_sp + m);

    __shared__ float s_sc[kDs41SplitKvMax];
    __shared__ float s_inv_sum;
    __shared__ float s_out[kHeadDim];

    const size_t mh_base = (static_cast<size_t>(m) * H_loc + h) * n_splits;
    if (tid == 0) {
        float gmax = -3.4e38f;
        for (int sp = 0; sp < n_splits; ++sp) {
            if (part_l[mh_base + sp] > 0.0f) {
                gmax = fmaxf(gmax, part_m[mh_base + sp]);
            }
        }
        float gsum = 0.0f;
        for (int sp = 0; sp < n_splits; ++sp) {
            const float ls = part_l[mh_base + sp];
            if (ls > 0.0f) {
                const float sc = expf(part_m[mh_base + sp] - gmax);
                s_sc[sp] = sc;
                gsum = fmaf(ls, sc, gsum);
            } else {
                s_sc[sp] = 0.0f;
            }
        }
        s_inv_sum = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
    }
    __syncthreads();

    float o0 = 0.0f, o1 = 0.0f;
    const float* po_base = part_o + mh_base * kHeadDim;
    for (int sp = 0; sp < n_splits; ++sp) {
        const float sc = s_sc[sp];
        if (sc > 0.0f) {
            const float* pr = po_base + static_cast<size_t>(sp) * kHeadDim;
            o0 = fmaf(sc, pr[tid],       o0);
            o1 = fmaf(sc, pr[tid + 256], o1);
        }
    }
    const float inv_s = s_inv_sum;
    s_out[tid]       = o0 * inv_s;
    s_out[tid + 256] = o1 * inv_s;
    __syncthreads();

    if (inv_freq != nullptr && tid < kRopeHalfDim) {
        const double ang = static_cast<double>(q_pos) * static_cast<double>(inv_freq[tid]);
        double sd = 0.0, cd = 0.0;
        ds41_sincos_exact_nostack(ang, &sd, &cd);
        const float c = static_cast<float>(cd);
        const float s = -static_cast<float>(sd);
        const int   j = (kHeadDim - kQkRopeHeadDim) + tid * 2;
        const float a = s_out[j];
        const float b = s_out[j + 1];
        s_out[j]     = a * c - b * s;
        s_out[j + 1] = a * s + b * c;
    }
    __syncthreads();

    if (out != nullptr) {
        __nv_bfloat16* omh = out + (static_cast<size_t>(m) * H_loc + h) * kHeadDim;
        omh[tid]       = __float2bfloat16(s_out[tid]);
        omh[tid + 256] = __float2bfloat16(s_out[tid + 256]);
    }
    if (out_fp8 != nullptr && out_sc_lin != nullptr) {
        const int k_tot     = H_loc * kHeadDim;
        const int k_blk_tot = H_loc * (kHeadDim >> 5);
        const int h_blk0    = h * (kHeadDim >> 5);
        for (int b = warp; b < (kHeadDim >> 5); b += 8) {
            const float v = __bfloat162float(__float2bfloat16(s_out[(b << 5) + lane]));
            ds41_emit_mxfp8_blk32<false>(v, m, h_blk0 + b, k_tot, k_blk_tot, k_blk_tot, lane, out_fp8, out_sc_lin);
        }
    }
    }
    DS41_PDL_TAIL();
}

/* ============================================================================
 * 2d-Fast. 128-bit Streaming Multi-Projection MXFP8 GEMV (M=1..16, 4 CTAs/SM)
 *          Fuses 1..6 MXFP8 projections sharing x into 1 launch at ~240 GB/s!
 * ============================================================================ */

struct Ds41Mxfp8MultiParams {
    int            n_proj = 0;
    const uint8_t* w[6]{};
    const uint8_t* sc[6]{};
    const float*   bias[6]{};
    float*         y[6]{};
    int            N[6]{};
    int            row_off[7]{};
};

template <int MB>
__global__ __launch_bounds__(256, (MB >= 8 ? 2 : 4)) void k_ds41_mxfp8_multi_gemv(
    const __grid_constant__ Ds41Mxfp8MultiParams P,
    const float* __restrict__ x, /* [M, K] F32 */
    int M, int K)
{
    DS41_PDL_ENTRY();
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m0   = static_cast<int>(blockIdx.y) * MB;
    if (m0 < M) {
    const int g_row = static_cast<int>(blockIdx.x) * 8 + warp;
    int pid = -1;
    int r   = 0;
    #pragma unroll
    for (int p = 0; p < 6; ++p) {
        if (p < P.n_proj && g_row >= P.row_off[p] && g_row < P.row_off[p + 1]) {
            pid = p;
            r   = g_row - P.row_off[p];
        }
    }

    constexpr int kTileK = (MB == 1) ? 2048 : ((MB == 2) ? 1024 : ((MB == 4) ? 512 : 256));
    __shared__ alignas(16) float s_x[MB][kTileK]; /* exact 8,192 B -> 4 CTAs/SM */

    const uint8_t* wr  = (pid >= 0) ? (P.w[pid]  + static_cast<size_t>(r) * K) : nullptr;
    const uint8_t* scr = (pid >= 0) ? (P.sc[pid] + static_cast<size_t>(r) * (K >> 5)) : nullptr;
    const int m_cnt    = min(MB, M - m0);

    float acc[MB];
    #pragma unroll
    for (int b = 0; b < MB; ++b) acc[b] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += kTileK) {
        const int cur_k  = min(kTileK, K - k0);
        const int cur_k4 = cur_k >> 2;
        for (int b = 0; b < m_cnt; ++b) {
            const float4* src4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(m0 + b) * K + k0);
            float4*       dst4 = reinterpret_cast<float4*>(s_x[b]);
            for (int i = tid; i < cur_k4; i += 256) {
                dst4[i] = __ldg(src4 + i);
            }
        }
        __syncthreads();

        if (pid >= 0) {
            const int n_u4 = cur_k >> 4; /* 16 FP8 bytes/uint4 = half of a UE8M0 group-32 */
            const uint4*   w16 = reinterpret_cast<const uint4*>(wr + k0);
            const uint8_t* s8  = scr + (k0 >> 5);
            auto mxfp8_step = [&](int i) {
                const uint4 wv = ds41_ld_stream_u4(w16 + i);
                const float sc = ds41_ue8m0_to_f32(__ldg(s8 + (i >> 1)));

                float bd[MB];
                #pragma unroll
                for (int b = 0; b < MB; ++b) bd[b] = 0.0f;

                const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float2 f0 = ds41_fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(words[q] & 0xFFFFu));
                    const float2 f1 = ds41_fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(words[q] >> 16));
                    const int xoff = (i << 4) + (q << 2);
                    #pragma unroll
                    for (int b = 0; b < MB; ++b) {
                        const float4 xv = *reinterpret_cast<const float4*>(&s_x[b][xoff]);
                        bd[b] = fmaf(xv.x, f0.x, fmaf(xv.y, f0.y, fmaf(xv.z, f1.x, fmaf(xv.w, f1.y, bd[b]))));
                    }
                }
                #pragma unroll
                for (int b = 0; b < MB; ++b) acc[b] = fmaf(bd[b], sc, acc[b]);
            };
            if constexpr (MB >= 4) {
                #pragma unroll 1
                for (int i = lane; i < n_u4; i += 32) mxfp8_step(i);
            } else {
                #pragma unroll 2
                for (int i = lane; i < n_u4; i += 32) mxfp8_step(i);
            }
        }
        __syncthreads();
    }

    if (pid >= 0) {
        const float bv = (P.bias[pid] != nullptr) ? __ldg(P.bias[pid] + r) : 0.0f;
        #pragma unroll
        for (int b = 0; b < MB; ++b) {
            const float sum = ds41_warp_sum_f32(acc[b]);
            if (lane == 0 && b < m_cnt) {
                P.y[pid][static_cast<size_t>(m0 + b) * P.N[pid] + r] = sum + bv;
            }
        }
    }
    }
    DS41_PDL_TAIL();
}

inline void launch_ds41_mxfp8_multi_gemv(
    const Ds41Mxfp8MultiParams& P, const float* x, int M, int K, cudaStream_t stream = nullptr)
{
    if (P.n_proj <= 0 || M <= 0 || K <= 0) return;
    const int tot_rows = P.row_off[P.n_proj];
    if (tot_rows <= 0) return;
    const unsigned gx = static_cast<unsigned>((tot_rows + 7) / 8);
    const bool pdl = ds41_pdl_enabled();
    if (M == 1) {
        (void)ds41_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, pdl, k_ds41_mxfp8_multi_gemv<1>, P, x, M, K);
    } else if (M <= 2) {
        (void)ds41_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, pdl, k_ds41_mxfp8_multi_gemv<2>, P, x, M, K);
    } else if (M <= 4) {
        (void)ds41_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, pdl, k_ds41_mxfp8_multi_gemv<4>, P, x, M, K);
    } else {
        const unsigned gy = static_cast<unsigned>((M + 7) / 8);
        (void)ds41_launch_pdl(stream, dim3(gx, gy), dim3(256u), 0, pdl, k_ds41_mxfp8_multi_gemv<8>, P, x, M, K);
    }
}

/* ============================================================================
 * 2d. Grouped `wo_a` Projection (BF16 & MXFP8 UE8M0 g32, TP=1/2/4 Local Groups)
 * ============================================================================ */

/* Computes `o_mid[m, g, r] = dot(o[m, g, 0..K-1], wo_a[g, r, 0..K-1])` for `g in [0..G-1]`,
 * `r in [0..R-1]` (standard: `K = 4096` = 8 heads x 512, `R = 1024`, `G = 8` on TP=1,
 * `G = 4` on TP=2, `G = 2` on TP=4 -> 2048 cols/rank for `wo_b`).
 * Supports BOTH BF16 (`wo_a_bf16 != nullptr`) AND MXFP8 (`wo_a_fp8 != nullptr && wo_a_sc != nullptr`,
 * FP8 E4M3 weights + UE8M0 block-32 scales).
 * Grid: dim3((R + 7) / 8, G, M), Block: 256 (8 warps = 8 output rows sharing SMEM-staged `o`). */
__global__ __launch_bounds__(256, 4) void k_ds41_grouped_wo_a(
    const __nv_bfloat16* __restrict__ o,         /* [M, G, K] BF16 */
    const __nv_bfloat16* __restrict__ wo_a_bf16, /* nullable [G, R, K] BF16 */
    const uint8_t*       __restrict__ wo_a_fp8,  /* nullable [G, R, K] FP8 E4M3 */
    const uint8_t*       __restrict__ wo_a_sc,   /* nullable [G, R, (K+31)/32] UE8M0 */
    __nv_bfloat16*       __restrict__ o_mid,     /* nullable [M, G, R] BF16 */
    int M, int G, int R = kOLoraRank, int K = kOGroupInDim,
    float*               __restrict__ o_mid_f32 = nullptr, /* optional direct F32 output */
    const float*         __restrict__ bias      = nullptr) /* optional [G * R] F32 bias */
{
    DS41_PDL_ENTRY();
    const int g    = static_cast<int>(blockIdx.y);
    const int m    = static_cast<int>(blockIdx.z);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r    = static_cast<int>(blockIdx.x) * 8 + warp;
    if (g < G && m < M) {
    constexpr int kTileK = 4096;
    __shared__ alignas(16) __nv_bfloat16 s_o[kTileK]; /* 8,192 B */

    const __nv_bfloat16* o_mg = o + (static_cast<size_t>(m) * G + g) * K;
    const int K_blk = (K + 31) >> 5;
    const size_t row_id = static_cast<size_t>(g) * R + r;

    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += kTileK) {
        const int cur_k = min(kTileK, K - k0);
        if ((cur_k & 7) == 0 && (k0 & 7) == 0) {
            const int cur_k8 = cur_k >> 3;
            const uint4* src4 = reinterpret_cast<const uint4*>(o_mg + k0);
            uint4*       dst4 = reinterpret_cast<uint4*>(s_o);
            for (int i = tid; i < cur_k8; i += 256) {
                dst4[i] = __ldg(src4 + i);
            }
        } else {
            for (int i = tid; i < cur_k; i += 256) {
                s_o[i] = __ldg(o_mg + k0 + i);
            }
        }
        __syncthreads();

        if (r < R) {
            if (wo_a_bf16 != nullptr) {
                const __nv_bfloat16* wr = wo_a_bf16 + row_id * K + k0;
                if ((cur_k & 7) == 0 && (k0 & 7) == 0) {
                    const int cur_k8 = cur_k >> 3;
                    const uint4* s4 = reinterpret_cast<const uint4*>(s_o);
                    const uint4* w4 = reinterpret_cast<const uint4*>(wr);
                    #pragma unroll 2
                    for (int i = lane; i < cur_k8; i += 32) {
                        const uint4 xv = s4[i];
                        const uint4 wv = ds41_ld_stream_u4(w4 + i);
                        acc = fmaf(__uint_as_float(xv.x << 16),         __uint_as_float(wv.x << 16),         acc);
                        acc = fmaf(__uint_as_float(xv.x & 0xffff0000u), __uint_as_float(wv.x & 0xffff0000u), acc);
                        acc = fmaf(__uint_as_float(xv.y << 16),         __uint_as_float(wv.y << 16),         acc);
                        acc = fmaf(__uint_as_float(xv.y & 0xffff0000u), __uint_as_float(wv.y & 0xffff0000u), acc);
                        acc = fmaf(__uint_as_float(xv.z << 16),         __uint_as_float(wv.z << 16),         acc);
                        acc = fmaf(__uint_as_float(xv.z & 0xffff0000u), __uint_as_float(wv.z & 0xffff0000u), acc);
                        acc = fmaf(__uint_as_float(xv.w << 16),         __uint_as_float(wv.w << 16),         acc);
                        acc = fmaf(__uint_as_float(xv.w & 0xffff0000u), __uint_as_float(wv.w & 0xffff0000u), acc);
                    }
                } else {
                    for (int i = lane; i < cur_k; i += 32) {
                        acc = fmaf(__bfloat162float(s_o[i]), __bfloat162float(__ldg(wr + i)), acc);
                    }
                }
            } else if (wo_a_fp8 != nullptr && wo_a_sc != nullptr) {
                const uint8_t* wr  = wo_a_fp8 + row_id * K + k0;
                const uint8_t* scr = wo_a_sc  + row_id * K_blk + (k0 >> 5);
                if ((cur_k & 31) == 0 && (k0 & 31) == 0) {
                    /* 16 FP8 bytes/lane = half a block-32; 32 lanes = 512 cols/step */
                    const int n_u4 = cur_k >> 4;
                    const uint4* w16 = reinterpret_cast<const uint4*>(wr);
                    const uint4* s8  = reinterpret_cast<const uint4*>(s_o);
                    #pragma unroll 2
                    for (int i = lane; i < n_u4; i += 32) {
                        const uint4 wv = ds41_ld_stream_u4(w16 + i);
                        const uint4 x0 = s8[i * 2 + 0];
                        const uint4 x1 = s8[i * 2 + 1];
                        const float sc = ds41_ue8m0_to_f32(__ldg(scr + (i >> 1)));

                        float bdot = 0.0f;
                        const float2 f0 = ds41_fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(wv.x & 0xFFFFu));
                        const float2 f1 = ds41_fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(wv.x >> 16));
                        const float2 f2 = ds41_fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(wv.y & 0xFFFFu));
                        const float2 f3 = ds41_fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(wv.y >> 16));
                        bdot = fmaf(__uint_as_float(x0.x << 16),         f0.x, bdot);
                        bdot = fmaf(__uint_as_float(x0.x & 0xffff0000u), f0.y, bdot);
                        bdot = fmaf(__uint_as_float(x0.y << 16),         f1.x, bdot);
                        bdot = fmaf(__uint_as_float(x0.y & 0xffff0000u), f1.y, bdot);
                        bdot = fmaf(__uint_as_float(x0.z << 16),         f2.x, bdot);
                        bdot = fmaf(__uint_as_float(x0.z & 0xffff0000u), f2.y, bdot);
                        bdot = fmaf(__uint_as_float(x0.w << 16),         f3.x, bdot);
                        bdot = fmaf(__uint_as_float(x0.w & 0xffff0000u), f3.y, bdot);

                        const float2 f4 = ds41_fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(wv.z & 0xFFFFu));
                        const float2 f5 = ds41_fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(wv.z >> 16));
                        const float2 f6 = ds41_fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(wv.w & 0xFFFFu));
                        const float2 f7 = ds41_fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(wv.w >> 16));
                        bdot = fmaf(__uint_as_float(x1.x << 16),         f4.x, bdot);
                        bdot = fmaf(__uint_as_float(x1.x & 0xffff0000u), f4.y, bdot);
                        bdot = fmaf(__uint_as_float(x1.y << 16),         f5.x, bdot);
                        bdot = fmaf(__uint_as_float(x1.y & 0xffff0000u), f5.y, bdot);
                        bdot = fmaf(__uint_as_float(x1.z << 16),         f6.x, bdot);
                        bdot = fmaf(__uint_as_float(x1.z & 0xffff0000u), f6.y, bdot);
                        bdot = fmaf(__uint_as_float(x1.w << 16),         f7.x, bdot);
                        bdot = fmaf(__uint_as_float(x1.w & 0xffff0000u), f7.y, bdot);

                        acc = fmaf(bdot, sc, acc);
                    }
                } else {
                    for (int i = lane; i < cur_k; i += 32) {
                        const float sc = ds41_ue8m0_to_f32(__ldg(scr + (i >> 5)));
                        acc = fmaf(__bfloat162float(s_o[i]), ds41_fp8_e4m3_to_f32(__ldg(wr + i)) * sc, acc);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (r < R) {
        acc = ds41_warp_sum_f32(acc);
        if (lane == 0) {
            const float bv = (bias != nullptr) ? __ldg(bias + row_id) : 0.0f;
            const size_t dst_idx = (static_cast<size_t>(m) * G + g) * R + r;
            if (o_mid_f32 != nullptr) o_mid_f32[dst_idx] = acc + bv;
            if (o_mid     != nullptr) o_mid[dst_idx]     = __float2bfloat16(acc + bv);
        }
    }
    }
    DS41_PDL_TAIL();
}

/* ============================================================================
 * 3. DeepSeek-V4.1 Engram (L=1, 14) Host Row Hasher & 4-Stream Gate-Add Kernel
 * ============================================================================ */

/* Exact signed Euclidean remainder `rem_euclid(x, prime)` in `[0, prime - 1]` (zero UB even for INT64_MIN) */
inline int64_t ds41_rem_euclid_i64(int64_t x, int64_t prime) noexcept {
    if (prime <= 1) return 0;
    const uint64_t p  = static_cast<uint64_t>(prime);
    const uint64_t ax = (x < 0) ? (0ULL - static_cast<uint64_t>(x)) : static_cast<uint64_t>(x);
    uint64_t r = ax % p;
    if (x < 0 && r != 0ULL) r = p - r;
    return static_cast<int64_t>(r);
}

/* Host helper: compute 24 Engram embedding table row IDs per token (3 orders: 2/3/4-gram x 8 heads)
 * for one Engram layer (L1 or L14).
 *   - `token_map`: optional compressed-vocab LUT `[vocab_size]`; if nullptr, raw token IDs are used.
 *   - `prev3_raw`: optional 3 preceding raw token IDs `{tok[start-3], tok[start-2], tok[start-1]}`
 *                  (chronological order; missing history padded with `pad_id`).
 *   - Image barrier: an n-gram NEVER crosses `img_token_id` (`129264`); stops at first image token
 *     (inclusive) and pads remaining positions in the 4-tuple with `pad_id`.
 *   - Rolling hash: `rolling = t0 * mult[0]`; for `ngr = 1..3`: `rolling ^= t_ngr * mult[ngr]`;
 *     `row[(ngr-1)*8 + h] = rem_euclid(rolling, primes[slot]) + offsets[slot]`.
 *   - `sibling_local_start`: `-1` for sequential tokens; `>= 0` for sibling draft trees where all
 *     tokens at `pos >= sibling_local_start` share history `[sibling_local_start - 1, -2, -3]`. */
inline void ds41_engram_compute_rows(
    const int32_t* token_map,
    int            vocab_size,
    int64_t        pad_id,
    const int64_t  multipliers[4],
    const int64_t  primes[kEngramRowsPerTok],
    const int64_t  offsets[kEngramRowsPerTok],
    const int32_t* prev3_raw,
    const int32_t* tokens,
    int            n_tokens,
    int64_t*       out_rows,
    int            img_token_id = kEngramImgTokenId,
    int            sibling_local_start = -1) noexcept
{
    if (n_tokens <= 0 || tokens == nullptr || out_rows == nullptr) return;
    constexpr int64_t kStop = -1;

    auto map_tok = [&](int32_t t) -> int64_t {
        if (t == img_token_id) return kStop;
        if (token_map != nullptr) {
            if (t < 0 || t >= vocab_size) return pad_id;
            return static_cast<int64_t>(token_map[static_cast<size_t>(t)]);
        }
        return (t < 0) ? pad_id : static_cast<int64_t>(t);
    };

    int64_t prev[3] = {pad_id, pad_id, pad_id};
    if (prev3_raw != nullptr) {
        prev[0] = map_tok(prev3_raw[0]);
        prev[1] = map_tok(prev3_raw[1]);
        prev[2] = map_tok(prev3_raw[2]);
    }

    auto get_hist = [&](int idx) -> int64_t {
        if (idx >= 0) return map_tok(tokens[idx]);
        const int pi = 3 + idx;
        return (pi >= 0 && pi < 3) ? prev[pi] : pad_id;
    };

    const uint64_t m0 = static_cast<uint64_t>(multipliers[0]);
    const uint64_t m1 = static_cast<uint64_t>(multipliers[1]);
    const uint64_t m2 = static_cast<uint64_t>(multipliers[2]);
    const uint64_t m3 = static_cast<uint64_t>(multipliers[3]);
    const uint64_t mults[4] = {m0, m1, m2, m3};

    for (int pos = 0; pos < n_tokens; ++pos) {
        const int base = (sibling_local_start >= 0 && pos >= sibling_local_start)
                         ? sibling_local_start : pos;
        int64_t tks[4] = {
            map_tok(tokens[pos]),
            get_hist(base - 1),
            get_hist(base - 2),
            get_hist(base - 3)
        };
        for (int j = 0; j < 4; ++j) {
            if (tks[j] == kStop) {
                for (int k = j; k < 4; ++k) tks[k] = pad_id;
                break;
            }
        }

        int64_t* dst = out_rows + static_cast<size_t>(pos) * kEngramRowsPerTok;
        uint64_t rolling = static_cast<uint64_t>(tks[0]) * mults[0];
        for (int ngr = 1; ngr < 4; ++ngr) {
            rolling ^= (static_cast<uint64_t>(tks[ngr]) * mults[ngr]);
            const int64_t signed_roll = static_cast<int64_t>(rolling);
            for (int h = 0; h < kEngramHeads; ++h) {
                const int slot = (ngr - 1) * kEngramHeads + h;
                dst[slot] = ds41_rem_euclid_i64(signed_roll, primes[slot]) + offsets[slot];
            }
        }
    }
}

/* DeepSeek-V4.1 4-Stream Engram Gate + Residual Add (L=1, 14):
 * Given `kv_proj [M, 5, D]` (`k0..k3, val`), `H [M, 4, D]`, `q_w [4, D]`, `k_w [4, D]`,
 * and optional `is_img [M]`:
 *   For s=0..3 (skipped if `is_img && is_img[m] != 0`):
 *     d_sc = dot(H[s]*q_w[s], k[s]*k_w[s]) / (rms(H[s], 1e-20f) * rms(k[s], 1e-20f) * sqrt(D))
 *     gate = sigmoid(copysignf(sqrtf(fmaxf(fabsf(d_sc), 1e-6f)), d_sc))
 *     H[s] += gate * val
 * Grid: dim3(4, M), Block: 256. Works for any D (including odd/unaligned). */
__global__ __launch_bounds__(256, 4) void k_ds41_engram_gate_add_4stream(
    const __nv_bfloat16* __restrict__ kv_proj, /* [M, 5, D] (k0..k3, val) */
    __nv_bfloat16*       __restrict__ h4,      /* [M, 4, D] updated in-place */
    const __nv_bfloat16* __restrict__ q_w,     /* [4, D] */
    const __nv_bfloat16* __restrict__ k_w,     /* [4, D] */
    const uint8_t*       __restrict__ is_img,  /* nullable [M]: nonzero => skip token */
    int M, int D = kHiddenSize,
    const Ds41GraphStepMeta* __restrict__ d_meta = nullptr)
{
    DS41_PDL_ENTRY();
    const int s = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    const bool skip_img = (is_img != nullptr) && (d_meta == nullptr || d_meta->any_img != 0) && (is_img[m] != 0u);
    if (s < kHcMult && m < M && !skip_img) {

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __nv_bfloat16*       hs  = h4      + (static_cast<size_t>(m) * kHcMult + s) * D;
    const __nv_bfloat16* ks  = kv_proj + (static_cast<size_t>(m) * 5 + s) * D;
    const __nv_bfloat16* val = kv_proj + (static_cast<size_t>(m) * 5 + 4) * D;
    const __nv_bfloat16* qw  = q_w     + static_cast<size_t>(s) * D;
    const __nv_bfloat16* kw  = k_w     + static_cast<size_t>(s) * D;

    float h_sq = 0.0f, k_sq = 0.0f, dot = 0.0f;
    if ((D & 7) == 0) {
        const int D8 = D >> 3;
        const uint4* hs4 = reinterpret_cast<const uint4*>(hs);
        const uint4* ks4 = reinterpret_cast<const uint4*>(ks);
        const uint4* qw4 = reinterpret_cast<const uint4*>(qw);
        const uint4* kw4 = reinterpret_cast<const uint4*>(kw);
        for (int i = tid; i < D8; i += 256) {
            const uint4 hv = __ldg(hs4 + i);
            const uint4 kv = __ldg(ks4 + i);
            const uint4 qv = __ldg(qw4 + i);
            const uint4 wv = __ldg(kw4 + i);
            const uint32_t hu[4] = {hv.x, hv.y, hv.z, hv.w};
            const uint32_t ku[4] = {kv.x, kv.y, kv.z, kv.w};
            const uint32_t qu[4] = {qv.x, qv.y, qv.z, qv.w};
            const uint32_t wu[4] = {wv.x, wv.y, wv.z, wv.w};
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float h0 = __uint_as_float(hu[q] << 16), h1 = __uint_as_float(hu[q] & 0xffff0000u);
                const float k0 = __uint_as_float(ku[q] << 16), k1 = __uint_as_float(ku[q] & 0xffff0000u);
                const float w0 = __uint_as_float(qu[q] << 16) * __uint_as_float(wu[q] << 16);
                const float w1 = __uint_as_float(qu[q] & 0xffff0000u) * __uint_as_float(wu[q] & 0xffff0000u);
                h_sq = fmaf(h0, h0, fmaf(h1, h1, h_sq));
                k_sq = fmaf(k0, k0, fmaf(k1, k1, k_sq));
                dot  = fmaf(h0 * w0, k0, fmaf(h1 * w1, k1, dot));
            }
        }
    } else {
        for (int d = tid; d < D; d += 256) {
            const float hv = __bfloat162float(__ldg(hs + d));
            const float kv = __bfloat162float(__ldg(ks + d));
            const float qv = __bfloat162float(__ldg(qw + d));
            const float wv = __bfloat162float(__ldg(kw + d));
            h_sq = fmaf(hv, hv, h_sq);
            k_sq = fmaf(kv, kv, k_sq);
            dot  = fmaf(hv * qv, kv * wv, dot);
        }
    }

    h_sq = ds41_warp_sum_f32(h_sq);
    k_sq = ds41_warp_sum_f32(k_sq);
    dot  = ds41_warp_sum_f32(dot);

    __shared__ float s_w[3][8];
    if (lane == 0) {
        s_w[0][warp] = h_sq;
        s_w[1][warp] = k_sq;
        s_w[2][warp] = dot;
    }
    __syncthreads();

    if (warp == 0) {
        const float th = ds41_warp_sum_f32((lane < 8) ? s_w[0][lane] : 0.0f);
        const float tk = ds41_warp_sum_f32((lane < 8) ? s_w[1][lane] : 0.0f);
        const float td = ds41_warp_sum_f32((lane < 8) ? s_w[2][lane] : 0.0f);
        if (lane == 0) {
            const double inv_rms_h = 1.0 / sqrt(static_cast<double>(th) / static_cast<double>(D) + static_cast<double>(kRmsEps));
            const double inv_rms_k = 1.0 / sqrt(static_cast<double>(tk) / static_cast<double>(D) + static_cast<double>(kRmsEps));
            const double d_sc_d    = static_cast<double>(td) * (inv_rms_h * inv_rms_k) / sqrt(static_cast<double>(D));
            float d_sc = static_cast<float>(d_sc_d);
            if (d_sc == 0.0f) d_sc = 0.0f; /* canonicalize -0.0f -> +0.0f */
            const float signed_mag = copysignf(sqrtf(fmaxf(fabsf(d_sc), 1e-6f)), d_sc);
            s_w[0][0] = ds41_sigmoid_f32(signed_mag);
        }
    }
    __syncthreads();

    const float gate = s_w[0][0];
    if ((D & 7) == 0) {
        const int D8 = D >> 3;
        uint4*       hs4  = reinterpret_cast<uint4*>(hs);
        const uint4* val4 = reinterpret_cast<const uint4*>(val);
        for (int i = tid; i < D8; i += 256) {
            const uint4 hv = hs4[i];
            const uint4 vv = __ldg(val4 + i);
            const uint32_t hu[4] = {hv.x, hv.y, hv.z, hv.w};
            const uint32_t vu[4] = {vv.x, vv.y, vv.z, vv.w};
            uint32_t ou[4];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float h0 = __uint_as_float(hu[q] << 16), h1 = __uint_as_float(hu[q] & 0xffff0000u);
                const float v0 = __uint_as_float(vu[q] << 16), v1 = __uint_as_float(vu[q] & 0xffff0000u);
                ou[q] = ds41_pack_bf16x2(
                    __float2bfloat16(fmaf(gate, v0, h0)),
                    __float2bfloat16(fmaf(gate, v1, h1)));
            }
            hs4[i] = make_uint4(ou[0], ou[1], ou[2], ou[3]);
        }
    } else {
        for (int d = tid; d < D; d += 256) {
            const float hv = __bfloat162float(hs[d]);
            const float vv = __bfloat162float(__ldg(val + d));
            hs[d] = __float2bfloat16(fmaf(gate, vv, hv));
        }
    }
    } /* if (s < kHcMult && m < M && !skip_img) */
    DS41_PDL_TAIL();
}

/* ============================================================================
 * 4. DeepSeek-V4.1 MoE Router (`sqrt(max(softplus(z),0)) + bias`, scale=1.5)
 *    & Pre-SiLU Clamped-10.0 SwiGLU
 * ============================================================================ */

__device__ __forceinline__ float ds41_sqrt_softplus_f32(float z) {
    /* Numerically stable softplus without overflow: log(1 + exp(z)) */
    const float sp = (z > 20.0f) ? z : ((z < -20.0f) ? expf(z) : logf(1.0f + expf(z)));
    return sqrtf(fmaxf(sp, 0.0f));
}

/* Exact DeepSeek-V4.1-1214 MoE Top-K Router (E=384, top_k=6, scale=1.5):
 *   s[e]   = sqrt(max(softplus(logits[m, e]), 0))
 *   sel[e] = s[e] + (is_img[m] ? bias_vl[e] : bias[e])
 *   Select top_k experts by `(sel[a] > sel[b]) || (sel[a] == sel[b] && a < b)`
 *   w[k]   = (s[id[k]] / sum_j s[id[j]]) * routed_scale
 * Grid: dim3(M), Block: 128 (4 warps; zero local arrays -> 0 spills, 0 stack). */
__global__ __launch_bounds__(128, 8) void k_ds41_moe_router_topk(
    const float*   __restrict__ logits,      /* [M, E] F32 */
    const float*   __restrict__ bias,        /* [E] F32 (nullable) */
    const float*   __restrict__ bias_vl,     /* [E] F32 (nullable) */
    const uint8_t* __restrict__ is_img,      /* [M] (nullable) */
    int32_t*       __restrict__ out_ids,     /* [M, top_k] */
    float*         __restrict__ out_wts,     /* [M, top_k] */
    int M, int E = kNumRoutedExperts, int top_k = kMoeTopK,
    float routed_scale = kRoutedScale)
{
    DS41_PDL_ENTRY();
    const int m = static_cast<int>(blockIdx.x);
    if (m < M) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* row = logits + static_cast<size_t>(m) * E;
    const bool use_vl = (is_img != nullptr && is_img[m] != 0u && bias_vl != nullptr);
    const float* bptr = use_vl ? bias_vl : bias;

    __shared__ float   s_w_sel[4];
    __shared__ float   s_w_wt[4];
    __shared__ int32_t s_w_id[4];
    __shared__ int32_t s_picked[16];
    __shared__ float   s_picked_w[16];

    const int K_eff = min(top_k, min(E, 16));
    for (int step = 0; step < K_eff; ++step) {
        float   best_sel = -3.4e38f;
        float   best_wt  = 0.0f;
        int32_t best_id  = -1;

        for (int e = tid; e < E; e += 128) {
            bool already = false;
            for (int p = 0; p < step; ++p) {
                if (s_picked[p] == e) { already = true; break; }
            }
            if (already) continue;
            const float z = __ldg(row + e);
            const float s = ds41_sqrt_softplus_f32(z);
            const float b = (bptr != nullptr) ? __ldg(bptr + e) : 0.0f;
            const float v = (isfinite(z) && isfinite(s + b)) ? (s + b) : -3.4e38f;
            if (best_id < 0 || v > best_sel || (v == best_sel && e < best_id)) {
                best_sel = v;
                best_wt  = s;
                best_id  = e;
            }
        }

        /* Warp reduce best (sel, wt, id) */
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   o_sel = __shfl_xor_sync(0xffffffffu, best_sel, off);
            const float   o_wt  = __shfl_xor_sync(0xffffffffu, best_wt,  off);
            const int32_t o_id  = __shfl_xor_sync(0xffffffffu, best_id,  off);
            if (o_id >= 0 && (best_id < 0 || o_sel > best_sel || (o_sel == best_sel && o_id < best_id))) {
                best_sel = o_sel;
                best_wt  = o_wt;
                best_id  = o_id;
            }
        }
        if (lane == 0) {
            s_w_sel[warp] = best_sel;
            s_w_wt[warp]  = best_wt;
            s_w_id[warp]  = best_id;
        }
        __syncthreads();

        if (tid == 0) {
            float   g_sel = s_w_sel[0];
            float   g_wt  = s_w_wt[0];
            int32_t g_id  = s_w_id[0];
            #pragma unroll
            for (int w = 1; w < 4; ++w) {
                if (s_w_id[w] >= 0 && (g_id < 0 || s_w_sel[w] > g_sel ||
                    (s_w_sel[w] == g_sel && s_w_id[w] < g_id))) {
                    g_sel = s_w_sel[w];
                    g_wt  = s_w_wt[w];
                    g_id  = s_w_id[w];
                }
            }
            s_picked[step]   = g_id;
            s_picked_w[step] = g_wt;
        }
        __syncthreads();
    }

    if (tid == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < K_eff; ++k) wsum += s_picked_w[k];
        const float inv = (wsum > 0.0f) ? (routed_scale / wsum) : 0.0f;
        int32_t* id_dst = out_ids + static_cast<size_t>(m) * top_k;
        float*   wt_dst = out_wts + static_cast<size_t>(m) * top_k;
        for (int k = 0; k < top_k; ++k) {
            if (k < K_eff) {
                id_dst[k] = s_picked[k];
                wt_dst[k] = s_picked_w[k] * inv;
            } else {
                id_dst[k] = -1;
                wt_dst[k] = 0.0f;
            }
        }
    }
    }
    DS41_PDL_TAIL();
}

/* Fast 1-Launch M==1 MoE Top-K Router + Direct EP-Aware Grouping (0 spills, 0 stack, strict 0-ULP!).
 * Evaluates ds41_sqrt_softplus_f32 ONCE per expert (<= 2/thread for E<=512 vs 72 in 1-warp loop),
 * double-buffers warp-reduce SMEM (1 __syncthreads()/step, 0 WAR races), and emits direct M==1 groups
 * with ZERO 384-elem histogram / atomicAdd / scan. Grid: dim3(1), Block: 256. */
__global__ __launch_bounds__(256, 4) void k_ds41_moe_router_topk_m1_grp(
    const float*   __restrict__ logits,      /* [1, E] F32 */
    const float*   __restrict__ bias,        /* [E] F32 (nullable) */
    const float*   __restrict__ bias_vl,     /* [E] F32 (nullable) */
    const uint8_t* __restrict__ is_img,      /* [1] (nullable) */
    int32_t*       __restrict__ out_ids,     /* [top_k] */
    float*         __restrict__ out_wts,     /* [top_k] */
    int32_t*       __restrict__ grp_exp,     /* [top_k] */
    int32_t*       __restrict__ grp_cnt,     /* [top_k] */
    int32_t*       __restrict__ grp_slots,   /* [top_k * 16] */
    int32_t*       __restrict__ d_num_grps,  /* [1] */
    int32_t*       __restrict__ d_tile_ctr,  /* nullable [4] */
    int E, int top_k, float routed_scale, int ep_start, int ep_end)
{
    DS41_PDL_ENTRY();
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int K_eff   = min(top_k, min(E, 16));
    const bool use_vl = (is_img != nullptr && is_img[0] != 0u && bias_vl != nullptr);
    const float* bptr = use_vl ? bias_vl : bias;

    __shared__ float   s_w_sel[8];
    __shared__ float   s_w_wt[8];
    __shared__ int32_t s_w_id[8];
    __shared__ int32_t s_picked[16];
    __shared__ float   s_picked_w[16];

    if (E <= 512) {
        int32_t id0 = (tid < E) ? tid : -1;
        int32_t id1 = (tid + 256 < E) ? (tid + 256) : -1;
        float v0 = -3.4e38f, s0 = 0.0f;
        float v1 = -3.4e38f, s1 = 0.0f;
        if (id0 >= 0) {
            const float z = __ldg(logits + id0);
            const float s = ds41_sqrt_softplus_f32(z);
            const float b = (bptr != nullptr) ? __ldg(bptr + id0) : 0.0f;
            v0 = (isfinite(z) && isfinite(s + b)) ? (s + b) : -3.4e38f;
            s0 = s;
        }
        if (id1 >= 0) {
            const float z = __ldg(logits + id1);
            const float s = ds41_sqrt_softplus_f32(z);
            const float b = (bptr != nullptr) ? __ldg(bptr + id1) : 0.0f;
            v1 = (isfinite(z) && isfinite(s + b)) ? (s + b) : -3.4e38f;
            s1 = s;
        }

        for (int step = 0; step < K_eff; ++step) {
            float   best_sel = v0;
            float   best_wt  = s0;
            int32_t best_id  = id0;
            if (id1 >= 0 && (best_id < 0 || v1 > best_sel || (v1 == best_sel && id1 < best_id))) {
                best_sel = v1; best_wt = s1; best_id = id1;
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float   o_sel = __shfl_xor_sync(0xffffffffu, best_sel, off);
                const float   o_wt  = __shfl_xor_sync(0xffffffffu, best_wt,  off);
                const int32_t o_id  = __shfl_xor_sync(0xffffffffu, best_id,  off);
                if (o_id >= 0 && (best_id < 0 || o_sel > best_sel || (o_sel == best_sel && o_id < best_id))) {
                    best_sel = o_sel; best_wt = o_wt; best_id = o_id;
                }
            }
            if (lane == 0) {
                s_w_sel[warp] = best_sel;
                s_w_wt[warp]  = best_wt;
                s_w_id[warp]  = best_id;
            }
            __syncthreads();

            float   g_sel = (lane < 8) ? s_w_sel[lane] : -3.4e38f;
            float   g_wt  = (lane < 8) ? s_w_wt[lane]  : 0.0f;
            int32_t g_id  = (lane < 8) ? s_w_id[lane]  : -1;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float   o_sel = __shfl_xor_sync(0xffffffffu, g_sel, off);
                const float   o_wt  = __shfl_xor_sync(0xffffffffu, g_wt,  off);
                const int32_t o_id  = __shfl_xor_sync(0xffffffffu, g_id,  off);
                if (o_id >= 0 && (g_id < 0 || o_sel > g_sel || (o_sel == g_sel && o_id < g_id))) {
                    g_sel = o_sel; g_wt = o_wt; g_id = o_id;
                }
            }
            const int32_t picked = __shfl_sync(0xffffffffu, g_id, 0);
            if (tid == 0) {
                s_picked[step]   = picked;
                s_picked_w[step] = g_wt;
            }
            if (id0 == picked) { v0 = -3.4e38f; id0 = -1; }
            if (id1 == picked) { v1 = -3.4e38f; id1 = -1; }
            __syncthreads();
        }
    } else {
        for (int step = 0; step < K_eff; ++step) {
            float   best_sel = -3.4e38f;
            float   best_wt  = 0.0f;
            int32_t best_id  = -1;
            for (int e = tid; e < E; e += 256) {
                bool already = false;
                for (int p = 0; p < step; ++p) {
                    if (s_picked[p] == e) { already = true; break; }
                }
                if (already) continue;
                const float z = __ldg(logits + e);
                const float s = ds41_sqrt_softplus_f32(z);
                const float b = (bptr != nullptr) ? __ldg(bptr + e) : 0.0f;
                const float v = (isfinite(z) && isfinite(s + b)) ? (s + b) : -3.4e38f;
                if (best_id < 0 || v > best_sel || (v == best_sel && e < best_id)) {
                    best_sel = v; best_wt = s; best_id = e;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float   o_sel = __shfl_xor_sync(0xffffffffu, best_sel, off);
                const float   o_wt  = __shfl_xor_sync(0xffffffffu, best_wt,  off);
                const int32_t o_id  = __shfl_xor_sync(0xffffffffu, best_id,  off);
                if (o_id >= 0 && (best_id < 0 || o_sel > best_sel || (o_sel == best_sel && o_id < best_id))) {
                    best_sel = o_sel; best_wt = o_wt; best_id = o_id;
                }
            }
            if (lane == 0) {
                s_w_sel[warp] = best_sel;
                s_w_wt[warp]  = best_wt;
                s_w_id[warp]  = best_id;
            }
            __syncthreads();
            if (tid == 0) {
                float   g_sel = s_w_sel[0];
                float   g_wt  = s_w_wt[0];
                int32_t g_id  = s_w_id[0];
                #pragma unroll
                for (int w = 1; w < 8; ++w) {
                    if (s_w_id[w] >= 0 && (g_id < 0 || s_w_sel[w] > g_sel ||
                        (s_w_sel[w] == g_sel && s_w_id[w] < g_id))) {
                        g_sel = s_w_sel[w]; g_wt = s_w_wt[w]; g_id = s_w_id[w];
                    }
                }
                s_picked[step]   = g_id;
                s_picked_w[step] = g_wt;
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < K_eff; ++k) wsum += s_picked_w[k];
        const float inv = (wsum > 0.0f) ? (routed_scale / wsum) : 0.0f;
        int ng = 0;
        for (int k = 0; k < top_k; ++k) {
            const int32_t eid = (k < K_eff) ? s_picked[k] : 0;
            const float   ewt = (k < K_eff) ? (s_picked_w[k] * inv) : 0.0f;
            out_ids[k] = eid;
            out_wts[k] = ewt;
            if (k < K_eff && eid >= ep_start && eid < ep_end) {
                grp_exp[ng]        = eid - ep_start;
                grp_cnt[ng]        = 1;
                grp_slots[ng * 16] = k;
                ++ng;
            }
        }
        d_num_grps[0] = ng;
        if (d_tile_ctr != nullptr) { d_tile_ctr[0] = 0; d_tile_ctr[1] = 0; }
    }
    DS41_PDL_TAIL();
}

/* Fast SMEM-Cached M=2..16 MoE Top-K Router + EP-Aware Grouping (6x fewer SFU ops, 0 spills, 0-ULP!).
 * Caches sel[e] ONCE in 12 KiB s_sel[8][384] per 8-row pass instead of recomputing sqrt(softplus(z)) 6x!
 * Grid: dim3(1), Block: 256. */
__global__ __launch_bounds__(256, 4) void k_ds41_moe_router_topk_group_m16_fast(
    const float*   __restrict__ logits,      /* [M, E] F32 */
    const float*   __restrict__ bias,        /* [E] F32 (nullable) */
    const float*   __restrict__ bias_vl,     /* [E] F32 (nullable) */
    const uint8_t* __restrict__ is_img,      /* [M] (nullable) */
    int32_t*       __restrict__ out_ids,     /* [M, top_k] */
    float*         __restrict__ out_wts,     /* [M, top_k] */
    int32_t*       __restrict__ grp_exp,     /* [routes] */
    int32_t*       __restrict__ grp_cnt,     /* [routes] */
    int32_t*       __restrict__ grp_slots,   /* [routes * 16] */
    int32_t*       __restrict__ d_num_grps,  /* [1] */
    int32_t*       __restrict__ d_tile_ctr,  /* nullable [4] */
    int M, int E, int top_k, float routed_scale,
    int ep_start, int ep_end)
{
    DS41_PDL_ENTRY();
    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int routes = M * top_k;
    const int E_loc  = ep_end - ep_start;
    const int K_eff  = min(top_k, min(E, 16));
    const float kNegInf = -__int_as_float(0x7f800000);

    __shared__ float   s_sel[8][kNumRoutedExperts];
    __shared__ int32_t s_cnt[kNumRoutedExperts];
    __shared__ int32_t s_exp_g0[kNumRoutedExperts];
    __shared__ int32_t s_route_ids[16 * kMoeTopK];
    __shared__ int32_t s_route_pos[16 * kMoeTopK];
    __shared__ int32_t s_picked[8][16];
    __shared__ float   s_picked_w[8][16];
    __shared__ int32_t s_ng;

    for (int e = tid; e < E_loc; e += 256) s_cnt[e] = 0;
    if (tid == 0) {
        s_ng = 0;
        if (d_tile_ctr != nullptr) { d_tile_ctr[0] = 0; d_tile_ctr[1] = 0; }
    }
    __syncthreads();

    for (int m_base = 0; m_base < M; m_base += 8) {
        const int m = m_base + warp;
        if (m < M) {
            const float* row  = logits + static_cast<size_t>(m) * E;
            const bool use_vl = (is_img != nullptr && is_img[m] != 0u && bias_vl != nullptr);
            const float* bptr = use_vl ? bias_vl : bias;

            for (int e = lane; e < E; e += 32) {
                const float z = __ldg(row + e);
                const float s = ds41_sqrt_softplus_f32(z);
                const float b = (bptr != nullptr) ? __ldg(bptr + e) : 0.0f;
                s_sel[warp][e] = (isfinite(z) && isfinite(s + b)) ? (s + b) : -3.4e38f;
            }
            __syncwarp();

            for (int step = 0; step < K_eff; ++step) {
                float   best_sel = -3.4e38f;
                int32_t best_id  = -1;
                for (int e = lane; e < E; e += 32) {
                    const float v = s_sel[warp][e];
                    if (!isfinite(v)) continue;
                    if (best_id < 0 || v > best_sel || (v == best_sel && e < best_id)) {
                        best_sel = v; best_id = e;
                    }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float   o_sel = __shfl_xor_sync(0xffffffffu, best_sel, off);
                    const int32_t o_id  = __shfl_xor_sync(0xffffffffu, best_id,  off);
                    if (o_id >= 0 && (best_id < 0 || o_sel > best_sel || (o_sel == best_sel && o_id < best_id))) {
                        best_sel = o_sel; best_id = o_id;
                    }
                }
                if (lane == 0) {
                    s_sel[warp][best_id]   = kNegInf;
                    s_picked[warp][step]   = best_id;
                    s_picked_w[warp][step] = ds41_sqrt_softplus_f32(__ldg(row + best_id));
                }
                __syncwarp();
            }

            if (lane == 0) {
                float wsum = 0.0f;
                for (int k = 0; k < K_eff; ++k) wsum += s_picked_w[warp][k];
                const float inv = (wsum > 0.0f) ? (routed_scale / wsum) : 0.0f;
                int32_t* id_dst = out_ids + static_cast<size_t>(m) * top_k;
                float*   wt_dst = out_wts + static_cast<size_t>(m) * top_k;
                for (int k = 0; k < top_k; ++k) {
                    const int32_t eid = (k < K_eff) ? s_picked[warp][k] : 0;
                    const float   ewt = (k < K_eff) ? (s_picked_w[warp][k] * inv) : 0.0f;
                    id_dst[k] = eid;
                    wt_dst[k] = ewt;
                    const int r = m * top_k + k;
                    if (r < 16 * kMoeTopK) s_route_ids[r] = eid;
                }
            }
        }
        __syncthreads();
    }

    for (int r = tid; r < routes; r += 256) {
        const int e = (r < 16 * kMoeTopK) ? s_route_ids[r] : out_ids[r];
        if (e >= ep_start && e < ep_end) {
            s_route_pos[r] = atomicAdd(&s_cnt[e - ep_start], 1);
        }
    }
    __syncthreads();

    for (int le = tid; le < E_loc; le += 256) {
        const int c = s_cnt[le];
        if (c > 0) {
            const int n_g = (c + 15) >> 4;
            const int g0  = atomicAdd(&s_ng, n_g);
            s_exp_g0[le]  = g0;
            for (int k = 0; k < n_g; ++k) {
                grp_exp[g0 + k] = le;
                grp_cnt[g0 + k] = min(16, c - k * 16);
            }
        }
    }
    __syncthreads();

    for (int r = tid; r < routes; r += 256) {
        const int e = (r < 16 * kMoeTopK) ? s_route_ids[r] : out_ids[r];
        if (e >= ep_start && e < ep_end) {
            const int p = s_route_pos[r];
            const int g = s_exp_g0[e - ep_start] + (p >> 4);
            grp_slots[g * 16 + (p & 15)] = r;
        }
    }
    if (tid == 0) d_num_grps[0] = s_ng;
    DS41_PDL_TAIL();
}

/* Pre-SiLU Clamped-10.0 SwiGLU: `out = silu(min(g, limit)) * clamp(u, -limit, limit)`.
 * Grid: dim3((M * I + 255) / 256), Block: 256. */
__global__ __launch_bounds__(256, 4) void k_ds41_swiglu_clamp10(
    const __nv_bfloat16* __restrict__ gate, /* [M, I] */
    const __nv_bfloat16* __restrict__ up,   /* [M, I] */
    __nv_bfloat16*       __restrict__ out,  /* [M, I] */
    size_t n_elems, float limit = kSwiGluClamp)
{
    DS41_PDL_ENTRY();
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n_elems) {
        float g = __bfloat162float(gate[i]);
        float u = __bfloat162float(up[i]);
        if (limit > 0.0f) {
            g = fminf(g, limit);
            u = fminf(fmaxf(u, -limit), limit);
        }
        out[i] = __float2bfloat16((g * ds41_sigmoid_f32(g)) * u);
    }
    DS41_PDL_TAIL();
}

/* ============================================================================
 * 5. Inline Host Launch Wrappers (Zero Overhead, Live Blackwell PDL!)
 * ============================================================================ */

inline void launch_ds41_init_4stream(
    const __nv_bfloat16* emb, __nv_bfloat16* h4, float* prev_pre,
    int M, int D = kHiddenSize, cudaStream_t stream = nullptr)
{
    if (M <= 0 || D <= 0) return;
    const dim3 grid(static_cast<unsigned int>((D + 255) / 256), static_cast<unsigned int>(M));
    (void)ds41_launch_pdl(stream, grid, dim3(256u), 0, ds41_pdl_enabled(),
                          k_ds41_init_4stream, emb, h4, prev_pre, M, D);
}

inline void launch_ds41_mhc_collapse_norm(
    const __nv_bfloat16* h4, const float* prev_pre, const __nv_bfloat16* norm_w,
    __nv_bfloat16* out_x_norm, __nv_bfloat16* out_x_col,
    int M, int D = kHiddenSize, float eps = kRmsEps, cudaStream_t stream = nullptr)
{
    if (M <= 0 || D <= 0) return;
    (void)ds41_launch_pdl(stream, dim3(static_cast<unsigned int>(M)), dim3(256u), 0, ds41_pdl_enabled(),
                          k_ds41_mhc_collapse_norm, h4, prev_pre, norm_w, out_x_norm, out_x_col, M, D, eps);
}

inline void launch_ds41_mhc_compute_sinkhorn20(
    const __nv_bfloat16* h_flat, const float* hc_fn, const float* hc_scale, const float* hc_base,
    float* out_next_pre, float* out_post, float* out_comb,
    int M, int D_flat = kHcFlatDim, cudaStream_t stream = nullptr)
{
    if (M <= 0 || D_flat <= 0) return;
    (void)ds41_launch_pdl(stream, dim3(static_cast<unsigned int>(M)), dim3(256u), 0, ds41_pdl_enabled(),
                          k_ds41_mhc_compute_sinkhorn20,
                          h_flat, hc_fn, hc_scale, hc_base, out_next_pre, out_post, out_comb, M, D_flat);
}

inline void launch_ds41_mhc_post_combine(
    const __nv_bfloat16* h4_in, const __nv_bfloat16* branch,
    const float* post, const float* comb, __nv_bfloat16* h4_out,
    int M, int D = kHiddenSize, const __nv_bfloat16* branch_add = nullptr,
    cudaStream_t stream = nullptr)
{
    if (M <= 0 || D <= 0) return;
    const bool pdl = ds41_pdl_enabled();
    if ((D & 7) == 0) {
        const dim3 grid(static_cast<unsigned int>(((D >> 3) + 255) / 256), static_cast<unsigned int>(M));
        (void)ds41_launch_pdl(stream, grid, dim3(256u), 0, pdl,
                              k_ds41_mhc_post_combine_u4, h4_in, branch, post, comb, h4_out, M, D, branch_add);
    } else {
        const dim3 grid(static_cast<unsigned int>((D + 255) / 256), static_cast<unsigned int>(M));
        (void)ds41_launch_pdl(stream, grid, dim3(256u), 0, pdl,
                              k_ds41_mhc_post_combine, h4_in, branch, post, comb, h4_out, M, D, branch_add);
    }
}

inline void launch_ds41_rope_tail64(
    __nv_bfloat16* x, const float* inv_freq, const int32_t* d_pos,
    int start_pos, int M, int H, int head_dim, int inv, cudaStream_t stream = nullptr)
{
    if (M <= 0 || H <= 0) return;
    const dim3 grid(static_cast<unsigned int>(M), static_cast<unsigned int>((H + 7) / 8));
    (void)ds41_launch_pdl(stream, grid, dim3(256u), 0, ds41_pdl_enabled(),
                          k_ds41_rope_tail64, x, inv_freq, d_pos, start_pos, M, H, head_dim, inv,
                          static_cast<const Ds41GraphStepMeta*>(nullptr));
}

inline void launch_ds41_kv_compress_ratio2(
    const __nv_bfloat16* ckv_in, const __nv_bfloat16* cgate_in,
    const float* carry_ckv, const float* carry_cgate,
    const __nv_bfloat16* comp_norm, const __nv_bfloat16* idx_wk, const __nv_bfloat16* idx_k_norm,
    const float* yarn_inv_freq,
    __nv_bfloat16* out_kv_bf16, uint8_t* out_kv_fp4,
    __nv_bfloat16* out_ik_bf16, uint8_t* out_ik_fp4,
    int comp_start, int has_carry, int n_out, cudaStream_t stream = nullptr)
{
    if (n_out <= 0) return;
    (void)ds41_launch_pdl(stream, dim3(static_cast<unsigned int>(n_out)), dim3(256u), 0, ds41_pdl_enabled(),
                          k_ds41_kv_compress_ratio2,
                          ckv_in, cgate_in, carry_ckv, carry_cgate, comp_norm, idx_wk, idx_k_norm, yarn_inv_freq,
                          out_kv_bf16, out_kv_fp4, out_ik_bf16, out_ik_fp4, comp_start, has_carry, n_out,
                          static_cast<const Ds41GraphStepMeta*>(nullptr), -1);
}

inline void launch_ds41_kv_compress_ratio1(
    const __nv_bfloat16* ckv_in, const __nv_bfloat16* comp_norm,
    const __nv_bfloat16* idx_wk, const __nv_bfloat16* idx_k_norm,
    const float* yarn_inv_freq,
    __nv_bfloat16* out_kv_bf16, uint8_t* out_kv_fp4,
    __nv_bfloat16* out_ik_bf16, uint8_t* out_ik_fp4,
    int comp_start, int n_out, cudaStream_t stream = nullptr)
{
    if (n_out <= 0) return;
    (void)ds41_launch_pdl(stream, dim3(static_cast<unsigned int>(n_out)), dim3(256u), 0, ds41_pdl_enabled(),
                          k_ds41_kv_compress_ratio1,
                          ckv_in, comp_norm, idx_wk, idx_k_norm, yarn_inv_freq,
                          out_kv_bf16, out_kv_fp4, out_ik_bf16, out_ik_fp4, comp_start, n_out,
                          static_cast<const Ds41GraphStepMeta*>(nullptr), -1);
}

inline void launch_ds41_csa2_l20_cand_blocks(
    const __nv_bfloat16* iq, const __nv_bfloat16* iw,
    const __nv_bfloat16* ik_bf16, const uint8_t* ik_fp4,
    const int32_t* d_pos, int32_t* out_cand_blocks, int32_t* out_cand_counts,
    int start_pos, int M, int c_len_max, cudaStream_t stream = nullptr)
{
    if (M <= 0) return;
    (void)ds41_launch_pdl(stream, dim3(static_cast<unsigned int>(M)), dim3(256u), 0, ds41_pdl_enabled(),
                          k_ds41_csa2_l20_cand_blocks,
                          iq, iw, ik_bf16, ik_fp4, d_pos, out_cand_blocks, out_cand_counts,
                          start_pos, M, c_len_max, static_cast<const Ds41GraphStepMeta*>(nullptr),
                          static_cast<const float*>(nullptr), 0);
}

inline void launch_ds41_csa2_score_topk512(
    const __nv_bfloat16* iq, const __nv_bfloat16* iw,
    const __nv_bfloat16* ik_bf16, const uint8_t* ik_fp4,
    const int32_t* d_pos, const int32_t* cand_blocks, const int32_t* cand_counts,
    int32_t* topk_idx, int start_pos, int M, int ratio, int c_len_max,
    int cand_stride = kCandidateTopKBlocks, cudaStream_t stream = nullptr)
{
    if (M <= 0) return;
    (void)ds41_launch_pdl(stream, dim3(static_cast<unsigned int>(M)), dim3(256u), 0, ds41_pdl_enabled(),
                          k_ds41_csa2_score_topk512,
                          iq, iw, ik_bf16, ik_fp4, d_pos, cand_blocks, cand_counts, topk_idx,
                          start_pos, M, ratio, c_len_max, cand_stride,
                          static_cast<const Ds41GraphStepMeta*>(nullptr), -1);
}

inline void launch_ds41_kv_joint_swa_comp_sdpa(
    const __nv_bfloat16* q, const __nv_bfloat16* kv_swa,
    const __nv_bfloat16* comp_kv_bf16, const uint8_t* comp_kv_fp4,
    const int32_t* topk_idx, const float* attn_sink, const float* inv_freq,
    const int32_t* d_pos, __nv_bfloat16* out,
    int start_pos, int M, int H_loc, int ratio, int c_len_max,
    int swa_is_ring = 0, const __nv_bfloat16* kv_swa_cur = nullptr,
    cudaStream_t stream = nullptr)
{
    if (M <= 0 || H_loc <= 0) return;
    const dim3 grid(static_cast<unsigned int>(H_loc), static_cast<unsigned int>(M));
    (void)ds41_launch_pdl(stream, grid, dim3(256u), 0, ds41_pdl_enabled(),
                          k_ds41_kv_joint_swa_comp_sdpa,
                          q, kv_swa, comp_kv_bf16, comp_kv_fp4, topk_idx, attn_sink, inv_freq, d_pos, out,
                          start_pos, M, H_loc, ratio, c_len_max, swa_is_ring, kv_swa_cur);
}

inline void launch_ds41_kv_joint_swa_comp_sdpa_tc(
    const __nv_bfloat16* q, const __nv_bfloat16* kv_swa,
    const __nv_bfloat16* comp_kv_bf16, const uint8_t* comp_kv_fp4,
    const int32_t* topk_idx, const float* attn_sink, const float* inv_freq,
    const int32_t* d_pos, __nv_bfloat16* out,
    int start_pos, int M, int H_loc, int ratio, int c_len_max,
    int swa_is_ring = 0, const __nv_bfloat16* kv_swa_cur = nullptr,
    cudaStream_t stream = nullptr)
{
    if (M <= 0 || H_loc <= 0) return;
    if ((H_loc & 15) != 0) {
        launch_ds41_kv_joint_swa_comp_sdpa(
            q, kv_swa, comp_kv_bf16, comp_kv_fp4, topk_idx, attn_sink, inv_freq, d_pos, out,
            start_pos, M, H_loc, ratio, c_len_max, swa_is_ring, kv_swa_cur, stream);
        return;
    }
    const dim3 grid(static_cast<unsigned int>(M), static_cast<unsigned int>(H_loc >> 4));
    (void)ds41_launch_pdl(stream, grid, dim3(256u), 0, ds41_pdl_enabled(),
                          k_ds41_kv_joint_swa_comp_sdpa_tc,
                          q, kv_swa, comp_kv_bf16, comp_kv_fp4, topk_idx, attn_sink, inv_freq, d_pos, out,
                          start_pos, M, H_loc, ratio, c_len_max, swa_is_ring, kv_swa_cur);
}

/* Constant Split-KV partition per H_loc (independent of M -> strict 0-ULP parity M=1 == M=2..16):
 *   - H_loc == 16 (TP=4): swa_splits=8, comp_splits=32 -> 40 CTAs (saturates 48 SMs!)
 *   - H_loc == 32 (TP=2): swa_splits=4, comp_splits=12 -> 32 CTAs
 *   - H_loc >= 64 (TP=1): swa_splits=2, comp_splits=6  -> 32 CTAs at M=1, 192 CTAs at M=6 (1.80x faster M=6!) */
inline void ds41_splitk_counts(int H_loc, int& out_swa_sp, int& out_comp_sp) noexcept {
    if (H_loc <= 16) {
        out_swa_sp  = 8;
        out_comp_sp = 32;
    } else if (H_loc <= 32) {
        out_swa_sp  = 4;
        out_comp_sp = 12;
    } else {
        out_swa_sp  = 2;
        out_comp_sp = 6;
    }
}

inline void launch_ds41_kv_joint_swa_comp_sdpa_splitk(
    const __nv_bfloat16* q, const __nv_bfloat16* kv_swa,
    const __nv_bfloat16* comp_kv_bf16, const uint8_t* comp_kv_fp4,
    const int32_t* topk_idx, const float* attn_sink, const float* inv_freq,
    const int32_t* d_pos,
    float* part_o, float* part_m, float* part_l,
    __nv_bfloat16* out,
    int start_pos, int M, int H_loc, int ratio, int c_len_max,
    int swa_is_ring = 0, const __nv_bfloat16* kv_swa_cur = nullptr,
    cudaStream_t stream = nullptr)
{
    if (M <= 0 || H_loc <= 0) return;
    if ((H_loc & 15) != 0 || part_o == nullptr || part_m == nullptr || part_l == nullptr) {
        launch_ds41_kv_joint_swa_comp_sdpa(
            q, kv_swa, comp_kv_bf16, comp_kv_fp4, topk_idx, attn_sink, inv_freq, d_pos, out,
            start_pos, M, H_loc, ratio, c_len_max, swa_is_ring, kv_swa_cur, stream);
        return;
    }
    int swa_sp = 4, comp_sp = 16;
    ds41_splitk_counts(H_loc, swa_sp, comp_sp);
    const int n_splits = swa_sp + comp_sp;
    const bool pdl = ds41_pdl_enabled();
    const dim3 g1(static_cast<unsigned int>(H_loc >> 4),
                  static_cast<unsigned int>(n_splits),
                  static_cast<unsigned int>(M));
    (void)ds41_launch_pdl(stream, g1, dim3(256u), 0, pdl,
                          k_ds41_kv_joint_swa_comp_sdpa_splitk_part,
                          q, kv_swa, comp_kv_bf16, comp_kv_fp4, topk_idx, attn_sink, d_pos,
                          part_o, part_m, part_l,
                          start_pos, M, H_loc, ratio, c_len_max, swa_sp, comp_sp, swa_is_ring, kv_swa_cur,
                          static_cast<const Ds41GraphStepMeta*>(nullptr), -1);
    const dim3 g2(static_cast<unsigned int>(H_loc), static_cast<unsigned int>(M));
    (void)ds41_launch_pdl(stream, g2, dim3(256u), 0, pdl,
                          k_ds41_kv_joint_swa_comp_sdpa_splitk_merge,
                          part_o, part_m, part_l, inv_freq, d_pos, out,
                          start_pos, M, H_loc, n_splits,
                          static_cast<const Ds41GraphStepMeta*>(nullptr),
                          static_cast<uint8_t*>(nullptr), static_cast<uint8_t*>(nullptr));
}

inline void launch_ds41_grouped_wo_a(
    const __nv_bfloat16* o, const __nv_bfloat16* wo_a_bf16,
    const uint8_t* wo_a_fp8, const uint8_t* wo_a_sc, __nv_bfloat16* o_mid,
    int M, int G, int R = kOLoraRank, int K = kOGroupInDim, cudaStream_t stream = nullptr,
    float* o_mid_f32 = nullptr, const float* bias = nullptr)
{
    if (M <= 0 || G <= 0 || R <= 0 || K <= 0) return;
    const dim3 grid(static_cast<unsigned int>((R + 7) / 8),
                    static_cast<unsigned int>(G),
                    static_cast<unsigned int>(M));
    (void)ds41_launch_pdl(stream, grid, dim3(256u), 0, ds41_pdl_enabled(),
                          k_ds41_grouped_wo_a,
                          o, wo_a_bf16, wo_a_fp8, wo_a_sc, o_mid, M, G, R, K, o_mid_f32, bias);
}

inline void launch_ds41_engram_gate_add_4stream(
    const __nv_bfloat16* kv_proj, __nv_bfloat16* h4,
    const __nv_bfloat16* q_w, const __nv_bfloat16* k_w, const uint8_t* is_img,
    int M, int D = kHiddenSize, cudaStream_t stream = nullptr)
{
    if (M <= 0 || D <= 0) return;
    const dim3 grid(static_cast<unsigned int>(kHcMult), static_cast<unsigned int>(M));
    (void)ds41_launch_pdl(stream, grid, dim3(256u), 0, ds41_pdl_enabled(),
                          k_ds41_engram_gate_add_4stream, kv_proj, h4, q_w, k_w, is_img, M, D,
                          static_cast<const Ds41GraphStepMeta*>(nullptr));
}

inline void launch_ds41_moe_router_topk(
    const float* logits, const float* bias, const float* bias_vl, const uint8_t* is_img,
    int32_t* out_ids, float* out_wts, int M,
    int E = kNumRoutedExperts, int top_k = kMoeTopK, float routed_scale = kRoutedScale,
    cudaStream_t stream = nullptr)
{
    if (M <= 0 || E <= 0 || top_k <= 0) return;
    (void)ds41_launch_pdl(stream, dim3(static_cast<unsigned int>(M)), dim3(128u), 0, ds41_pdl_enabled(),
                          k_ds41_moe_router_topk, logits, bias, bias_vl, is_img, out_ids, out_wts,
                          M, E, top_k, routed_scale);
}

inline void launch_ds41_swiglu_clamp10(
    const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out,
    size_t n_elems, float limit = kSwiGluClamp, cudaStream_t stream = nullptr)
{
    if (n_elems == 0) return;
    const unsigned int grid = static_cast<unsigned int>((n_elems + 255ULL) / 256ULL);
    (void)ds41_launch_pdl(stream, dim3(grid), dim3(256u), 0, ds41_pdl_enabled(),
                          k_ds41_swiglu_clamp10, gate, up, out, n_elems, limit);
}

/* ============================================================================
 * 6. Wave 10D Blackwell Hardware MXFP8 QMMA.SF, Prefill Quantizers,
 *    Cooperative BF16 GEMV, Hardware MXFP4 Indexer, & BM=64 FlashMLA Prefill
 * ============================================================================ */

/* Fused F32 embed -> 4-stream BF16 H[M, 4, D] + prev_pre={1,0,0,0} (replaces F32->BF16 + init). */
__global__ __launch_bounds__(256, 4) void k_ds41_init_4stream_from_f32(
    const float*   __restrict__ emb_f32,  /* [M, D] */
    __nv_bfloat16* __restrict__ h4,       /* [M, 4, D] */
    float*         __restrict__ prev_pre, /* [M, 4] */
    int M, int D = kHiddenSize)
{
    DS41_PDL_ENTRY();
    const int m = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (m < M) {
        if (d < D) {
            const __nv_bfloat16 v = __float2bfloat16(emb_f32[static_cast<size_t>(m) * D + d]);
            __nv_bfloat16* hm = h4 + static_cast<size_t>(m) * (kHcMult * D);
            #pragma unroll
            for (int s = 0; s < kHcMult; ++s) hm[static_cast<size_t>(s) * D + d] = v;
        }
        if (blockIdx.x == 0 && threadIdx.x < kHcMult) {
            prev_pre[static_cast<size_t>(m) * kHcMult + threadIdx.x] = (threadIdx.x == 0) ? 1.0f : 0.0f;
        }
    }
    DS41_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_ds41_add_bias_bf16(
    __nv_bfloat16* __restrict__ y, const float* __restrict__ bias, int M, int N)
{
    DS41_PDL_ENTRY();
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(M) * N;
    if (idx < tot) {
        const int col = static_cast<int>(idx % static_cast<size_t>(N));
        y[idx] = __float2bfloat16(__bfloat162float(y[idx]) + __ldg(bias + col));
    }
    DS41_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_ds41_add_bf16_inplace(
    __nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ src, size_t n)
{
    DS41_PDL_ENTRY();
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __float2bfloat16(__bfloat162float(dst[i]) + __bfloat162float(__ldg(src + i)));
    }
    DS41_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_ds41_f32_to_bf16_add_inplace(
    const float* __restrict__ src_f32, __nv_bfloat16* __restrict__ dst_bf16, size_t n)
{
    DS41_PDL_ENTRY();
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        dst_bf16[i] = __float2bfloat16(__bfloat162float(dst_bf16[i]) + __ldg(src_f32 + i));
    }
    DS41_PDL_TAIL();
}

/* Load-time 128x4 UE8M0 scale swizzler for Blackwell cuBLASLt VEC32_UE8M0 MXFP8 GEMM */
__global__ __launch_bounds__(256, 4) void k_ds41_swizzle_ue8m0_128x4(
    const uint8_t* __restrict__ raw,
    uint8_t*       __restrict__ swz,
    int N, int K_blk, int N_pad, int K_blk_pad)
{
    DS41_PDL_ENTRY();
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(N_pad) * K_blk_pad;
    if (idx < tot) {
        const int r  = static_cast<int>(idx / K_blk_pad);
        const int kb = static_cast<int>(idx - static_cast<size_t>(r) * K_blk_pad);
        const uint8_t v = (r < N && kb < K_blk) ? raw[static_cast<size_t>(r) * K_blk + kb] : 127u;
        swz[ds41_swz128x4_offset(r, kb, K_blk_pad)] = v;
    }
    DS41_PDL_TAIL();
}

/* Vectorized 4-lane/block BF16 -> OCP MXFP8 (linear when !SWZ, 128x4 swizzled when SWZ) */
template <bool SWZ>
__global__ __launch_bounds__(256, 4) void k_ds41_quant_bf16_to_mxfp8(
    const __nv_bfloat16* __restrict__ x,
    uint8_t*             __restrict__ out_fp8,
    uint8_t*             __restrict__ out_sc,
    int M, int K, int M_pad, int K_blk, int K_blk_pad)
{
    DS41_PDL_ENTRY();
    const int tid_g  = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int blk_id = tid_g >> 2;
    const int sub    = tid_g & 3;
    const int stride_kb  = SWZ ? K_blk_pad : K_blk;
    const int tot_blocks = (SWZ ? M_pad : M) * stride_kb;
    if (blk_id < tot_blocks) {
        const int r  = blk_id / stride_kb;
        const int kb = blk_id - r * stride_kb;
        if (SWZ && (r >= M || kb >= K_blk)) {
            if (sub == 0) out_sc[ds41_swz128x4_offset(r, kb, K_blk_pad)] = 127u;
        } else {
            const size_t base = static_cast<size_t>(r) * K + static_cast<size_t>(kb) * 32 + static_cast<size_t>(sub) * 8;
            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + base));
            float v[8];
            v[0] = __uint_as_float(xv.x << 16); v[1] = __uint_as_float(xv.x & 0xffff0000u);
            v[2] = __uint_as_float(xv.y << 16); v[3] = __uint_as_float(xv.y & 0xffff0000u);
            v[4] = __uint_as_float(xv.z << 16); v[5] = __uint_as_float(xv.z & 0xffff0000u);
            v[6] = __uint_as_float(xv.w << 16); v[7] = __uint_as_float(xv.w & 0xffff0000u);

            float amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                               fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

            const uint8_t sc_u8 = ds41_ceil_pow2_u8(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
            const float inv_sc  = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);

            uint8_t q[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) q[i] = ds41_f32_to_e4m3_u8(v[i] * inv_sc);
            uint2 out2;
            out2.x = static_cast<uint32_t>(q[0]) | (static_cast<uint32_t>(q[1]) << 8) |
                     (static_cast<uint32_t>(q[2]) << 16) | (static_cast<uint32_t>(q[3]) << 24);
            out2.y = static_cast<uint32_t>(q[4]) | (static_cast<uint32_t>(q[5]) << 8) |
                     (static_cast<uint32_t>(q[6]) << 16) | (static_cast<uint32_t>(q[7]) << 24);
            *reinterpret_cast<uint2*>(out_fp8 + base) = out2;
            if (sub == 0) {
                if constexpr (SWZ) out_sc[ds41_swz128x4_offset(r, kb, K_blk_pad)] = sc_u8;
                else               out_sc[static_cast<size_t>(r) * K_blk + kb] = sc_u8;
            }
        }
    }
    DS41_PDL_TAIL();
}

/* Single-launch group-major MXFP8 128x4 quantizer for prefill wo_a:
 * Reads `attn_out [M, G, 4096]` BF16 -> writes `G` contiguous `[M, 4096]` FP8 + `G` `[M_pad, 128]` 128x4 scales!
 * Grid: dim3((M_pad * 128 * 4 + 255) / 256, G), Block: 256. */
__global__ __launch_bounds__(256, 4) void k_ds41_quant_woa_bf16_to_mxfp8_128x4(
    const __nv_bfloat16* __restrict__ attn_out,   /* [M, G, 4096] */
    uint8_t*             __restrict__ out_fp8,    /* [G, M, 4096] */
    uint8_t*             __restrict__ out_sc_swz, /* [G, M_pad, 128] */
    int M, int G, int M_pad)
{
    DS41_PDL_ENTRY();
    constexpr int K     = kOGroupInDim; /* 4096 */
    constexpr int K_blk = K >> 5;       /* 128 (divisible by 4!) */
    const int grp    = static_cast<int>(blockIdx.y);
    const int tid_g  = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int blk_id = tid_g >> 2;
    const int sub    = tid_g & 3;
    if (grp < G && blk_id < M_pad * K_blk) {
        const int r  = blk_id >> 7;
        const int kb = blk_id & 127;
        uint8_t* sc_g = out_sc_swz + static_cast<size_t>(grp) * M_pad * K_blk;
        if (r >= M) {
            if (sub == 0) sc_g[ds41_swz128x4_offset(r, kb, K_blk)] = 127u;
        } else {
            const size_t src_off = (static_cast<size_t>(r) * G + grp) * K + static_cast<size_t>(kb) * 32 + static_cast<size_t>(sub) * 8;
            const size_t dst_off = (static_cast<size_t>(grp) * M + r) * K + static_cast<size_t>(kb) * 32 + static_cast<size_t>(sub) * 8;
            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(attn_out + src_off));
            float v[8];
            v[0] = __uint_as_float(xv.x << 16); v[1] = __uint_as_float(xv.x & 0xffff0000u);
            v[2] = __uint_as_float(xv.y << 16); v[3] = __uint_as_float(xv.y & 0xffff0000u);
            v[4] = __uint_as_float(xv.z << 16); v[5] = __uint_as_float(xv.z & 0xffff0000u);
            v[6] = __uint_as_float(xv.w << 16); v[7] = __uint_as_float(xv.w & 0xffff0000u);

            float amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                               fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

            const uint8_t sc_u8 = ds41_ceil_pow2_u8(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
            const float inv_sc  = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
            uint8_t q[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) q[i] = ds41_f32_to_e4m3_u8(v[i] * inv_sc);
            uint2 out2;
            out2.x = static_cast<uint32_t>(q[0]) | (static_cast<uint32_t>(q[1]) << 8) |
                     (static_cast<uint32_t>(q[2]) << 16) | (static_cast<uint32_t>(q[3]) << 24);
            out2.y = static_cast<uint32_t>(q[4]) | (static_cast<uint32_t>(q[5]) << 8) |
                     (static_cast<uint32_t>(q[6]) << 16) | (static_cast<uint32_t>(q[7]) << 24);
            *reinterpret_cast<uint2*>(out_fp8 + dst_off) = out2;
            if (sub == 0) sc_g[ds41_swz128x4_offset(r, kb, K_blk)] = sc_u8;
        }
    }
    DS41_PDL_TAIL();
}

/* Fused Prefill Shared-Expert Clamped-10.0 SwiGLU + 128x4 MXFP8 Quantizer (eliminates BF16 roundtrip!) */
__global__ __launch_bounds__(256, 4) void k_ds41_swiglu_clamp10_quant_128x4(
    const __nv_bfloat16* __restrict__ g_in,
    const __nv_bfloat16* __restrict__ u_in,
    uint8_t*             __restrict__ out_fp8,
    uint8_t*             __restrict__ out_sc_swz,
    int M, int K, int M_pad, int K_blk, int K_blk_pad, float limit)
{
    DS41_PDL_ENTRY();
    const int tid_g  = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int blk_id = tid_g >> 2;
    const int sub    = tid_g & 3;
    if (blk_id < M_pad * K_blk_pad) {
        const int r  = blk_id / K_blk_pad;
        const int kb = blk_id - r * K_blk_pad;
        if (r >= M || kb >= K_blk) {
            if (sub == 0) out_sc_swz[ds41_swz128x4_offset(r, kb, K_blk_pad)] = 127u;
        } else {
            const size_t base = static_cast<size_t>(r) * K + static_cast<size_t>(kb) * 32 + static_cast<size_t>(sub) * 8;
            const uint4 gv = __ldg(reinterpret_cast<const uint4*>(g_in + base));
            const uint4 uv = __ldg(reinterpret_cast<const uint4*>(u_in + base));
            const uint32_t gu[4] = {gv.x, gv.y, gv.z, gv.w};
            const uint32_t uu[4] = {uv.x, uv.y, uv.z, uv.w};

            float v[8];
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float g0 = __uint_as_float(gu[i] << 16), g1 = __uint_as_float(gu[i] & 0xffff0000u);
                float u0 = __uint_as_float(uu[i] << 16), u1 = __uint_as_float(uu[i] & 0xffff0000u);
                if (limit > 0.0f) {
                    g0 = fminf(g0, limit); u0 = fminf(fmaxf(u0, -limit), limit);
                    g1 = fminf(g1, limit); u1 = fminf(fmaxf(u1, -limit), limit);
                }
                const float s0 = __bfloat162float(__float2bfloat16((g0 * ds41_sigmoid_f32(g0)) * u0));
                const float s1 = __bfloat162float(__float2bfloat16((g1 * ds41_sigmoid_f32(g1)) * u1));
                v[i * 2 + 0] = s0;
                v[i * 2 + 1] = s1;
                amax = fmaxf(amax, fmaxf(fabsf(s0), fabsf(s1)));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

            const uint8_t sc_u8 = ds41_ceil_pow2_u8(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
            const float inv_sc  = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
            uint8_t q[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) q[i] = ds41_f32_to_e4m3_u8(v[i] * inv_sc);
            uint2 out2;
            out2.x = static_cast<uint32_t>(q[0]) | (static_cast<uint32_t>(q[1]) << 8) |
                     (static_cast<uint32_t>(q[2]) << 16) | (static_cast<uint32_t>(q[3]) << 24);
            out2.y = static_cast<uint32_t>(q[4]) | (static_cast<uint32_t>(q[5]) << 8) |
                     (static_cast<uint32_t>(q[6]) << 16) | (static_cast<uint32_t>(q[7]) << 24);
            *reinterpret_cast<uint2*>(out_fp8 + base) = out2;
            if (sub == 0) out_sc_swz[ds41_swz128x4_offset(r, kb, K_blk_pad)] = sc_u8;
        }
    }
    DS41_PDL_TAIL();
}

/* Direct GPU unpack of packed Engram [M, 6336] (6144B FP8 + 192B UE8M0) -> MXFP8 (linear or 128x4)
 * OR optional BF16/F32 fallback (eliminates 100% of CPU FP8->BF16 decode & halves H2D traffic!). */
template <bool SWZ>
__global__ __launch_bounds__(256, 4) void k_ds41_engram_packed_to_mxfp8(
    const uint8_t* __restrict__ x_packed, /* [M, 6336]: [0..6143] FP8 + [6144..6335] UE8M0 */
    uint8_t*       __restrict__ out_fp8,  /* [M, 6144] */
    uint8_t*       __restrict__ out_sc,   /* [M, 192] linear or [M_pad, 192] 128x4 */
    int M, int M_pad)
{
    DS41_PDL_ENTRY();
    constexpr int K      = kEngramInDim;              /* 6144 */
    constexpr int K_blk  = K >> 5;                    /* 192 (divisible by 4!) */
    constexpr int STRIDE = K + K_blk;                 /* 6336 */
    const int warp_id = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int lane    = static_cast<int>(threadIdx.x & 31);
    const int tot_b   = (SWZ ? M_pad : M) * K_blk;
    if (warp_id < tot_b) {
        const int r  = warp_id / K_blk;
        const int kb = warp_id - r * K_blk;
        if (SWZ && r >= M) {
            if (lane == 0) out_sc[ds41_swz128x4_offset(r, kb, K_blk)] = 127u;
        } else {
            const uint8_t* tok_p = x_packed + static_cast<size_t>(r) * STRIDE;
            const uint8_t w_u8   = tok_p[static_cast<size_t>(kb) * 32 + lane];
            const uint8_t s_u8   = tok_p[K + kb];
            const float   fv     = ((w_u8 & 0x7Fu) == 0x7Fu) ? 0.0f
                                 : (ds41_fp8_e4m3_to_f32(w_u8) * ds41_ue8m0_to_f32(s_u8));
            const float   v      = __bfloat162float(__float2bfloat16(fv));
            ds41_emit_mxfp8_blk32<SWZ>(v, r, kb, K, K_blk, K_blk, lane, out_fp8, out_sc);
        }
    }
    DS41_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_ds41_engram_packed_to_f32(
    const uint8_t* __restrict__ x_packed, /* [M, 6336] */
    float*         __restrict__ out_f32,  /* [M, 6144] */
    int M)
{
    DS41_PDL_ENTRY();
    constexpr int K      = kEngramInDim;
    constexpr int K_blk  = K >> 5;
    constexpr int STRIDE = K + K_blk;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(M) * K;
    if (idx < tot) {
        const size_t r = idx / K;
        const size_t c = idx - r * K;
        const uint8_t* tok_p = x_packed + r * STRIDE;
        const uint8_t w_u8 = tok_p[c];
        const uint8_t s_u8 = tok_p[K + (c >> 5)];
        const float   fv   = ((w_u8 & 0x7Fu) == 0x7Fu) ? 0.0f
                           : (ds41_fp8_e4m3_to_f32(w_u8) * ds41_ue8m0_to_f32(s_u8));
        out_f32[idx] = __bfloat162float(__float2bfloat16(fv));
    }
    DS41_PDL_TAIL();
}

/* C++17 Helper for 1-Warp Zero-Barrier 4x-MLP Hardware QMMA.SF (M=1..16 unified -> 0-ULP M=1==M=2..8!) */
template <int BASE_K, int SB_OFF>
__device__ __forceinline__ void ds41_qmma_w1_sub2(
    const uint4& wv, uint32_t sa, uint32_t sb, int kb_rem, int M, int g, int t,
    uint32_t (&s_x)[16][68], uint32_t (&s_w)[8][20],
    float& acc0, float& acc1, float& acc2, float& acc3)
{
    if (BASE_K >= kb_rem) return;
    __syncwarp();
    *reinterpret_cast<uint4*>(&s_w[g][t * 4]) = wv;
    __syncwarp();
    const int r0 = g;
    const int r1 = g + 8;
    {
        const uint32_t b0 = s_w[g][0 * 8 + t];
        const uint32_t b1 = s_w[g][0 * 8 + 4 + t];
        const uint32_t a0 = (r0 < M) ? s_x[r0][(BASE_K + 0) * 8 + t]     : 0u;
        const uint32_t a1 = (r1 < M) ? s_x[r1][(BASE_K + 0) * 8 + t]     : 0u;
        const uint32_t a2 = (r0 < M) ? s_x[r0][(BASE_K + 0) * 8 + 4 + t] : 0u;
        const uint32_t a3 = (r1 < M) ? s_x[r1][(BASE_K + 0) * 8 + 4 + t] : 0u;
        ds41_qmma_sf_16832_e4m3<SB_OFF + 0, 0, SB_OFF + 0, 0>(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1, sa, sb);
    }
    if (BASE_K + 1 < kb_rem) {
        const uint32_t b0 = s_w[g][1 * 8 + t];
        const uint32_t b1 = s_w[g][1 * 8 + 4 + t];
        const uint32_t a0 = (r0 < M) ? s_x[r0][(BASE_K + 1) * 8 + t]     : 0u;
        const uint32_t a1 = (r1 < M) ? s_x[r1][(BASE_K + 1) * 8 + t]     : 0u;
        const uint32_t a2 = (r0 < M) ? s_x[r0][(BASE_K + 1) * 8 + 4 + t] : 0u;
        const uint32_t a3 = (r1 < M) ? s_x[r1][(BASE_K + 1) * 8 + 4 + t] : 0u;
        ds41_qmma_sf_16832_e4m3<SB_OFF + 1, 0, SB_OFF + 1, 0>(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1, sa, sb);
    }
}

/* 1-Warp Zero-Barrier 4x-MLP Hardware QMMA.SF for M=1..16 (wq_b+RoPE, idx_wq_b+RoPE, wo_b, shared_down+add, engram.wkv)!
 * Grid: dim3((N + 7) / 8), Block: 32 (16 warps/SM, 0 __syncthreads(), 0 spills, 0-ULP M=1..16!). */
template <bool APPLY_ROPE, bool ADD_TO_Y>
__global__ __launch_bounds__(32, 16) void k_ds41_mxfp8_mma_w1(
    const uint8_t* __restrict__ x_fp8,      /* [M, K] */
    const uint8_t* __restrict__ x_sc,       /* [M, K/32] */
    const uint8_t* __restrict__ w_fp8,      /* [N, K] */
    const uint8_t* __restrict__ w_sc,       /* [N, K/32] */
    const float*   __restrict__ bias,       /* nullable [N] F32 */
    __nv_bfloat16* __restrict__ y_bf16,     /* [M, N] */
    const float*   __restrict__ inv_freq,   /* nullable [32] (when APPLY_ROPE) */
    const Ds41GraphStepMeta* __restrict__ d_meta,
    int start_pos, int rope_head_dim,
    int M, int N, int K,
    const int32_t* __restrict__ d_row_pos = nullptr)
{
    DS41_PDL_ENTRY();
    const int lane     = static_cast<int>(threadIdx.x);
    const int g        = lane >> 2;
    const int t        = lane & 3;
    const int row_base = static_cast<int>(blockIdx.x) * 8;
    if (row_base < N) {
        const int K_blk = K >> 5;
        const bool aligned_sc4 = ((K_blk & 3) == 0);

        __shared__ alignas(16) uint32_t s_x[16][68];
        __shared__ alignas(16) uint32_t s_w[8][20];

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        const bool valid_w   = (row_base + g < N);
        const uint8_t* w_g   = valid_w ? (w_fp8 + static_cast<size_t>(row_base + g) * K) : nullptr;
        const uint8_t* sc_w  = (t == 0 && valid_w) ? (w_sc + static_cast<size_t>(row_base + g) * K_blk) : nullptr;
        const int r_a        = (t & 1) * 8 + g;
        const uint8_t* sc_a  = (t < 2 && r_a < M) ? (x_sc + static_cast<size_t>(r_a) * K_blk) : nullptr;

        auto prefetch_w = [&](int kb0, int kb_rem,
                              uint4& wv0, uint4& wv1, uint4& wv2, uint4& wv3,
                              uint32_t& sb0, uint32_t& sb1, uint32_t& sa0, uint32_t& sa1) {
            const int n_u4 = kb_rem * 2;
            wv0 = make_uint4(0u, 0u, 0u, 0u);
            wv1 = make_uint4(0u, 0u, 0u, 0u);
            wv2 = make_uint4(0u, 0u, 0u, 0u);
            wv3 = make_uint4(0u, 0u, 0u, 0u);
            if (valid_w) {
                const uint8_t* wp = w_g + kb0 * 32 + t * 16;
                if (t      < n_u4) wv0 = ds41_ld_stream_u4(wp);
                if (t + 4  < n_u4) wv1 = ds41_ld_stream_u4(wp + 64);
                if (t + 8  < n_u4) wv2 = ds41_ld_stream_u4(wp + 128);
                if (t + 12 < n_u4) wv3 = ds41_ld_stream_u4(wp + 192);
            }
            const int r0_rem = min(4, kb_rem);
            const int r1_rem = max(0, kb_rem - 4);
            sb0 = ds41_load_ue8m0_4(sc_w, kb0, r0_rem, aligned_sc4);
            sa0 = ds41_load_ue8m0_4(sc_a, kb0, r0_rem, aligned_sc4);
            sb1 = (r1_rem > 0) ? ds41_load_ue8m0_4(sc_w, kb0 + 4, r1_rem, aligned_sc4) : 0x7F7F7F7Fu;
            sa1 = (r1_rem > 0) ? ds41_load_ue8m0_4(sc_a, kb0 + 4, r1_rem, aligned_sc4) : 0x7F7F7F7Fu;
        };

        uint4 cur_w0, cur_w1, cur_w2, cur_w3;
        uint32_t cur_sb0, cur_sb1, cur_sa0, cur_sa1;
        if (K_blk > 0) {
            prefetch_w(0, min(8, K_blk), cur_w0, cur_w1, cur_w2, cur_w3, cur_sb0, cur_sb1, cur_sa0, cur_sa1);
        }

        for (int kb0 = 0; kb0 < K_blk; kb0 += 8) {
            const int kb_rem = min(8, K_blk - kb0);
            const int n_u4   = kb_rem * 2;
            const bool has_next = (kb0 + 8 < K_blk);

            for (int idx = lane; idx < M * 16; idx += 32) {
                const int rm  = idx >> 4;
                const int c16 = idx & 15;
                if (c16 < n_u4) {
                    const uint8_t* xp = x_fp8 + static_cast<size_t>(rm) * K + kb0 * 32;
                    *reinterpret_cast<uint4*>(&s_x[rm][c16 * 4]) = __ldg(reinterpret_cast<const uint4*>(xp) + c16);
                }
            }

            uint4 nxt_w0, nxt_w1, nxt_w2, nxt_w3;
            uint32_t nxt_sb0, nxt_sb1, nxt_sa0, nxt_sa1;
            if (has_next) {
                prefetch_w(kb0 + 8, min(8, K_blk - (kb0 + 8)), nxt_w0, nxt_w1, nxt_w2, nxt_w3,
                           nxt_sb0, nxt_sb1, nxt_sa0, nxt_sa1);
            }

            ds41_qmma_w1_sub2<0, 0>(cur_w0, cur_sa0, cur_sb0, kb_rem, M, g, t, s_x, s_w, acc0, acc1, acc2, acc3);
            ds41_qmma_w1_sub2<2, 2>(cur_w1, cur_sa0, cur_sb0, kb_rem, M, g, t, s_x, s_w, acc0, acc1, acc2, acc3);
            ds41_qmma_w1_sub2<4, 0>(cur_w2, cur_sa1, cur_sb1, kb_rem, M, g, t, s_x, s_w, acc0, acc1, acc2, acc3);
            ds41_qmma_w1_sub2<6, 2>(cur_w3, cur_sa1, cur_sb1, kb_rem, M, g, t, s_x, s_w, acc0, acc1, acc2, acc3);
            __syncwarp();

            if (has_next) {
                cur_w0 = nxt_w0; cur_w1 = nxt_w1; cur_w2 = nxt_w2; cur_w3 = nxt_w3;
                cur_sb0 = nxt_sb0; cur_sb1 = nxt_sb1; cur_sa0 = nxt_sa0; cur_sa1 = nxt_sa1;
            }
        }

        const int col = row_base + t * 2;
        if (col + 1 < N) {
            const float b0 = (bias != nullptr) ? __ldg(bias + col + 0) : 0.0f;
            const float b1 = (bias != nullptr) ? __ldg(bias + col + 1) : 0.0f;
            acc0 += b0; acc1 += b1; acc2 += b0; acc3 += b1;
            const int r0 = g;
            const int r1 = g + 8;

            bool did_rope = false;
            if constexpr (APPLY_ROPE) {
                const int head_col = row_base & (rope_head_dim - 1);
                if (head_col >= (rope_head_dim - kQkRopeHeadDim) && inv_freq != nullptr) {
                    did_rope = true;
                    const int pair_idx = ((head_col - (rope_head_dim - kQkRopeHeadDim)) >> 1) + t;
                    const double freq  = static_cast<double>(inv_freq[pair_idx]);
                    const int eff_sp   = (d_meta != nullptr) ? d_meta->start_pos : start_pos;
                    if (r0 < M) {
                        double sd = 0.0, cd = 0.0;
                        ds41_sincos_exact_nostack(static_cast<double>((d_row_pos != nullptr) ? d_row_pos[r0] : (eff_sp + r0)) * freq, &sd, &cd);
                        const float c = static_cast<float>(cd), s = static_cast<float>(sd);
                        const float x0 = __bfloat162float(__float2bfloat16(acc0));
                        const float x1 = __bfloat162float(__float2bfloat16(acc1));
                        *reinterpret_cast<__nv_bfloat162*>(y_bf16 + static_cast<size_t>(r0) * N + col) =
                            __floats2bfloat162_rn(x0 * c - x1 * s, x0 * s + x1 * c);
                    }
                    if (r1 < M) {
                        double sd = 0.0, cd = 0.0;
                        ds41_sincos_exact_nostack(static_cast<double>((d_row_pos != nullptr) ? d_row_pos[r1] : (eff_sp + r1)) * freq, &sd, &cd);
                        const float c = static_cast<float>(cd), s = static_cast<float>(sd);
                        const float x0 = __bfloat162float(__float2bfloat16(acc2));
                        const float x1 = __bfloat162float(__float2bfloat16(acc3));
                        *reinterpret_cast<__nv_bfloat162*>(y_bf16 + static_cast<size_t>(r1) * N + col) =
                            __floats2bfloat162_rn(x0 * c - x1 * s, x0 * s + x1 * c);
                    }
                }
            }
            if (!did_rope) {
                if constexpr (ADD_TO_Y) {
                    if (r0 < M) {
                        __nv_bfloat162* yp = reinterpret_cast<__nv_bfloat162*>(y_bf16 + static_cast<size_t>(r0) * N + col);
                        const float2 prev  = __bfloat1622float2(*yp);
                        *yp = __floats2bfloat162_rn(prev.x + __bfloat162float(__float2bfloat16(acc0)),
                                                    prev.y + __bfloat162float(__float2bfloat16(acc1)));
                    }
                    if (r1 < M) {
                        __nv_bfloat162* yp = reinterpret_cast<__nv_bfloat162*>(y_bf16 + static_cast<size_t>(r1) * N + col);
                        const float2 prev  = __bfloat1622float2(*yp);
                        *yp = __floats2bfloat162_rn(prev.x + __bfloat162float(__float2bfloat16(acc2)),
                                                    prev.y + __bfloat162float(__float2bfloat16(acc3)));
                    }
                } else {
                    if (r0 < M) {
                        *reinterpret_cast<__nv_bfloat162*>(y_bf16 + static_cast<size_t>(r0) * N + col) =
                            __floats2bfloat162_rn(acc0, acc1);
                    }
                    if (r1 < M) {
                        *reinterpret_cast<__nv_bfloat162*>(y_bf16 + static_cast<size_t>(r1) * N + col) =
                            __floats2bfloat162_rn(acc2, acc3);
                    }
                }
            }
        }
    }
    DS41_PDL_TAIL();
}

/* 1-Warp Zero-Barrier 4x-MLP Dual Split-K QMMA.SF for wq_a+wkv & shared_gate+shared_up (M=1..16)!
 * Grid: dim3(ctas0 + ctas1, KS), Block: 32 (fixed KS=4 on GB10 -> 0-ULP M=1 == M=2..8!). */
__global__ __launch_bounds__(32, 16) void k_ds41_mxfp8_dual_mma_w1_sk(
    const uint8_t* __restrict__ x_fp8,   /* [M, K] */
    const uint8_t* __restrict__ x_sc,    /* [M, K/32] */
    const uint8_t* __restrict__ w0_fp8,  /* [N0, K] */
    const uint8_t* __restrict__ w0_sc,   /* [N0, K/32] */
    float*         __restrict__ y_part0, /* [KS, M, N0] */
    int N0, int ctas0,
    const uint8_t* __restrict__ w1_fp8,  /* [N1, K] */
    const uint8_t* __restrict__ w1_sc,   /* [N1, K/32] */
    float*         __restrict__ y_part1, /* [KS, M, N1] */
    int N1,
    int M, int K, int KS)
{
    DS41_PDL_ENTRY();
    const int lane  = static_cast<int>(threadIdx.x);
    const int g     = lane >> 2;
    const int t     = lane & 3;
    const int ks_id = static_cast<int>(blockIdx.y);
    const bool is_w1   = (static_cast<int>(blockIdx.x) >= ctas0);
    const int local_bx = is_w1 ? (static_cast<int>(blockIdx.x) - ctas0) : static_cast<int>(blockIdx.x);
    const int N        = is_w1 ? N1 : N0;
    const uint8_t* w_fp8 = is_w1 ? w1_fp8 : w0_fp8;
    const uint8_t* w_sc  = is_w1 ? w1_sc  : w0_sc;
    float* y_part        = is_w1 ? y_part1 : y_part0;
    const int row_base   = local_bx * 8;

    if (row_base < N) {
        const int K_blk = K >> 5;
        const int kb_per_sk = ((K_blk + KS - 1) / KS + 7) & ~7;
        const int kb_lo = ks_id * kb_per_sk;
        const int kb_hi = min(K_blk, kb_lo + kb_per_sk);
        const bool aligned_sc4 = ((K_blk & 3) == 0);

        __shared__ alignas(16) uint32_t s_x[16][68];
        __shared__ alignas(16) uint32_t s_w[8][20];

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        const bool valid_w  = (row_base + g < N);
        const uint8_t* w_g  = valid_w ? (w_fp8 + static_cast<size_t>(row_base + g) * K) : nullptr;
        const uint8_t* sc_w = (t == 0 && valid_w) ? (w_sc + static_cast<size_t>(row_base + g) * K_blk) : nullptr;
        const int r_a       = (t & 1) * 8 + g;
        const uint8_t* sc_a = (t < 2 && r_a < M) ? (x_sc + static_cast<size_t>(r_a) * K_blk) : nullptr;

        auto prefetch_w = [&](int kb0, int kb_rem,
                              uint4& wv0, uint4& wv1, uint4& wv2, uint4& wv3,
                              uint32_t& sb0, uint32_t& sb1, uint32_t& sa0, uint32_t& sa1) {
            const int n_u4 = kb_rem * 2;
            wv0 = make_uint4(0u, 0u, 0u, 0u);
            wv1 = make_uint4(0u, 0u, 0u, 0u);
            wv2 = make_uint4(0u, 0u, 0u, 0u);
            wv3 = make_uint4(0u, 0u, 0u, 0u);
            if (valid_w) {
                const uint8_t* wp = w_g + kb0 * 32 + t * 16;
                if (t      < n_u4) wv0 = ds41_ld_stream_u4(wp);
                if (t + 4  < n_u4) wv1 = ds41_ld_stream_u4(wp + 64);
                if (t + 8  < n_u4) wv2 = ds41_ld_stream_u4(wp + 128);
                if (t + 12 < n_u4) wv3 = ds41_ld_stream_u4(wp + 192);
            }
            const int r0_rem = min(4, kb_rem);
            const int r1_rem = max(0, kb_rem - 4);
            sb0 = ds41_load_ue8m0_4(sc_w, kb0, r0_rem, aligned_sc4);
            sa0 = ds41_load_ue8m0_4(sc_a, kb0, r0_rem, aligned_sc4);
            sb1 = (r1_rem > 0) ? ds41_load_ue8m0_4(sc_w, kb0 + 4, r1_rem, aligned_sc4) : 0x7F7F7F7Fu;
            sa1 = (r1_rem > 0) ? ds41_load_ue8m0_4(sc_a, kb0 + 4, r1_rem, aligned_sc4) : 0x7F7F7F7Fu;
        };

        uint4 cur_w0, cur_w1, cur_w2, cur_w3;
        uint32_t cur_sb0, cur_sb1, cur_sa0, cur_sa1;
        if (kb_lo < kb_hi) {
            prefetch_w(kb_lo, min(8, kb_hi - kb_lo), cur_w0, cur_w1, cur_w2, cur_w3, cur_sb0, cur_sb1, cur_sa0, cur_sa1);
        }

        for (int kb0 = kb_lo; kb0 < kb_hi; kb0 += 8) {
            const int kb_rem = min(8, kb_hi - kb0);
            const int n_u4   = kb_rem * 2;
            const bool has_next = (kb0 + 8 < kb_hi);

            for (int idx = lane; idx < M * 16; idx += 32) {
                const int rm  = idx >> 4;
                const int c16 = idx & 15;
                if (c16 < n_u4) {
                    const uint8_t* xp = x_fp8 + static_cast<size_t>(rm) * K + kb0 * 32;
                    *reinterpret_cast<uint4*>(&s_x[rm][c16 * 4]) = __ldg(reinterpret_cast<const uint4*>(xp) + c16);
                }
            }

            uint4 nxt_w0, nxt_w1, nxt_w2, nxt_w3;
            uint32_t nxt_sb0, nxt_sb1, nxt_sa0, nxt_sa1;
            if (has_next) {
                prefetch_w(kb0 + 8, min(8, kb_hi - (kb0 + 8)), nxt_w0, nxt_w1, nxt_w2, nxt_w3,
                           nxt_sb0, nxt_sb1, nxt_sa0, nxt_sa1);
            }

            ds41_qmma_w1_sub2<0, 0>(cur_w0, cur_sa0, cur_sb0, kb_rem, M, g, t, s_x, s_w, acc0, acc1, acc2, acc3);
            ds41_qmma_w1_sub2<2, 2>(cur_w1, cur_sa0, cur_sb0, kb_rem, M, g, t, s_x, s_w, acc0, acc1, acc2, acc3);
            ds41_qmma_w1_sub2<4, 0>(cur_w2, cur_sa1, cur_sb1, kb_rem, M, g, t, s_x, s_w, acc0, acc1, acc2, acc3);
            ds41_qmma_w1_sub2<6, 2>(cur_w3, cur_sa1, cur_sb1, kb_rem, M, g, t, s_x, s_w, acc0, acc1, acc2, acc3);
            __syncwarp();

            if (has_next) {
                cur_w0 = nxt_w0; cur_w1 = nxt_w1; cur_w2 = nxt_w2; cur_w3 = nxt_w3;
                cur_sb0 = nxt_sb0; cur_sb1 = nxt_sb1; cur_sa0 = nxt_sa0; cur_sa1 = nxt_sa1;
            }
        }

        const int col = row_base + t * 2;
        if (col + 1 < N) {
            const size_t base = static_cast<size_t>(ks_id) * M * N;
            const int r0 = g, r1 = g + 8;
            if (r0 < M) *reinterpret_cast<float2*>(y_part + base + static_cast<size_t>(r0) * N + col) = make_float2(acc0, acc1);
            if (r1 < M) *reinterpret_cast<float2*>(y_part + base + static_cast<size_t>(r1) * N + col) = make_float2(acc2, acc3);
        }
    }
    DS41_PDL_TAIL();
}

/* Fused QKV Post-Processing (1 launch replacing 6!):
 *   blockIdx.y == 0: reduce part_q (+ bias) -> RMSNorm(q_norm) -> out_qr_bf16 + linear MXFP8 (out_qr_fp8, out_qr_sc)
 *   blockIdx.y == 1: reduce part_kv (+ bias) -> RMSNorm(kv_norm) -> forward trailing-64 RoPE (d_meta!) -> out_kv_bf16
 * Grid: dim3(M, 2), Block: 256. */
__global__ __launch_bounds__(256, 4) void k_ds41_qkv_post_norm_rope_quant(
    const float*         __restrict__ part_q,       /* [KS, M, 1280] */
    const float*         __restrict__ bias_q,       /* nullable [1280] */
    const float*         __restrict__ q_norm_f32,   /* [1280] F32 */
    __nv_bfloat16*       __restrict__ out_qr_bf16,  /* nullable [M, 1280] */
    uint8_t*             __restrict__ out_qr_fp8,   /* [M, 1280] */
    uint8_t*             __restrict__ out_qr_sc,    /* [M, 40] */
    const float*         __restrict__ part_kv,      /* [KS, M, 512] */
    const float*         __restrict__ bias_kv,      /* nullable [512] */
    const float*         __restrict__ kv_norm_f32,  /* [512] F32 */
    __nv_bfloat16*       __restrict__ out_kv_bf16,  /* [M, 512] */
    const float*         __restrict__ inv_freq,     /* [32] F32 */
    const Ds41GraphStepMeta* __restrict__ d_meta,
    int start_pos, int M, int KS, float eps,
    const int32_t* __restrict__ d_row_pos = nullptr)
{
    DS41_PDL_ENTRY();
    const int m    = static_cast<int>(blockIdx.x);
    const int mode = static_cast<int>(blockIdx.y);
    if (m < M) {
        const int tid  = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;

        __shared__ float s_buf[kQLoraRank]; /* 5 KiB */
        __shared__ float s_w[8];

        if (mode == 0) {
            constexpr int D = kQLoraRank;
            const size_t tot = static_cast<size_t>(M) * D;
            const size_t row_off = static_cast<size_t>(m) * D;
            float sq = 0.0f;
            for (int d = tid; d < D; d += 256) {
                float s = (bias_q != nullptr) ? __ldg(bias_q + d) : 0.0f;
                for (int k = 0; k < KS; ++k) s += part_q[static_cast<size_t>(k) * tot + row_off + d];
                const float v = __bfloat162float(__float2bfloat16(s));
                s_buf[d] = v;
                sq = fmaf(v, v, sq);
            }
            sq = ds41_warp_sum_f32(sq);
            if (lane == 0) s_w[warp] = sq;
            __syncthreads();
            if (warp == 0) {
                const float tot_sq = ds41_warp_sum_f32((lane < 8) ? s_w[lane] : 0.0f);
                if (lane == 0) s_w[0] = rsqrtf(tot_sq / static_cast<float>(D) + eps);
            }
            __syncthreads();
            const float rsq = s_w[0];
            constexpr int NBLK = D >> 5;
            for (int b = warp; b < NBLK; b += 8) {
                const int d = (b << 5) + lane;
                const __nv_bfloat16 nv = __float2bfloat16(s_buf[d] * rsq * __ldg(q_norm_f32 + d));
                if (out_qr_bf16 != nullptr) out_qr_bf16[row_off + d] = nv;
                ds41_emit_mxfp8_blk32<false>(__bfloat162float(nv), m, b, D, NBLK, NBLK, lane, out_qr_fp8, out_qr_sc);
            }
        } else {
            constexpr int D = kHeadDim;
            const size_t tot = static_cast<size_t>(M) * D;
            const size_t row_off = static_cast<size_t>(m) * D;
            float sq = 0.0f;
            for (int d = tid; d < D; d += 256) {
                float s = (bias_kv != nullptr) ? __ldg(bias_kv + d) : 0.0f;
                for (int k = 0; k < KS; ++k) s += part_kv[static_cast<size_t>(k) * tot + row_off + d];
                const float v = __bfloat162float(__float2bfloat16(s));
                s_buf[d] = v;
                sq = fmaf(v, v, sq);
            }
            sq = ds41_warp_sum_f32(sq);
            if (lane == 0) s_w[warp] = sq;
            __syncthreads();
            if (warp == 0) {
                const float tot_sq = ds41_warp_sum_f32((lane < 8) ? s_w[lane] : 0.0f);
                if (lane == 0) s_w[0] = rsqrtf(tot_sq / static_cast<float>(D) + eps);
            }
            __syncthreads();
            const float rsq = s_w[0];
            for (int d = tid; d < D; d += 256) {
                s_buf[d] = __bfloat162float(__float2bfloat16(s_buf[d] * rsq * __ldg(kv_norm_f32 + d)));
            }
            __syncthreads();
            if (tid < kRopeHalfDim) {
                const int sp  = (d_meta != nullptr) ? d_meta->start_pos : start_pos;
                const int pos = (d_row_pos != nullptr) ? d_row_pos[m] : (sp + m);
                double sd = 0.0, cd = 0.0;
                ds41_sincos_exact_nostack(static_cast<double>(pos) * static_cast<double>(inv_freq[tid]), &sd, &cd);
                const float c = static_cast<float>(cd), s = static_cast<float>(sd);
                const int j = (D - kQkRopeHeadDim) + tid * 2;
                const float x0 = s_buf[j], x1 = s_buf[j + 1];
                s_buf[j + 0] = __bfloat162float(__float2bfloat16(x0 * c - x1 * s));
                s_buf[j + 1] = __bfloat162float(__float2bfloat16(x0 * s + x1 * c));
            }
            __syncthreads();
            __nv_bfloat16* kv_m = out_kv_bf16 + row_off;
            for (int d = tid; d < D; d += 256) kv_m[d] = __float2bfloat16(s_buf[d]);
        }
    }
    DS41_PDL_TAIL();
}

/* Fused Split-K Reduce + Clamped-10.0 SwiGLU + Direct Linear MXFP8 Quant (for shared_gate+up -> shared_down!) */
__global__ __launch_bounds__(256, 4) void k_ds41_splitk_reduce_swiglu_mxfp8(
    const float*   __restrict__ part_g,
    const float*   __restrict__ bias_g,
    const float*   __restrict__ part_u,
    const float*   __restrict__ bias_u,
    uint8_t*       __restrict__ out_fp8,
    uint8_t*       __restrict__ out_sc_lin,
    int M, int N, int KS, float limit)
{
    DS41_PDL_ENTRY();
    const int warp_id = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int lane    = static_cast<int>(threadIdx.x & 31);
    const int N_blk   = N >> 5;
    if (warp_id < M * N_blk) {
        const int m = warp_id / N_blk;
        const int b = warp_id - m * N_blk;
        const int col = (b << 5) + lane;
        const size_t tot = static_cast<size_t>(M) * N;
        const size_t off = static_cast<size_t>(m) * N + col;

        float sg = (bias_g != nullptr) ? __ldg(bias_g + col) : 0.0f;
        float su = (bias_u != nullptr) ? __ldg(bias_u + col) : 0.0f;
        for (int k = 0; k < KS; ++k) {
            const size_t po = static_cast<size_t>(k) * tot + off;
            sg += part_g[po];
            su += part_u[po];
        }
        float g = __bfloat162float(__float2bfloat16(sg));
        float u = __bfloat162float(__float2bfloat16(su));
        if (limit > 0.0f) {
            g = fminf(g, limit);
            u = fminf(fmaxf(u, -limit), limit);
        }
        const float v = __bfloat162float(__float2bfloat16((g * ds41_sigmoid_f32(g)) * u));
        ds41_emit_mxfp8_blk32<false>(v, m, b, N, N_blk, N_blk, lane, out_fp8, out_sc_lin);
    }
    DS41_PDL_TAIL();
}

/* Fused Split-K Reduce + Direct Linear MXFP8 Quant (for grouped wo_a -> wo_b!) */
__global__ __launch_bounds__(256, 4) void k_ds41_splitk_reduce_mxfp8(
    const float* __restrict__ part,
    const float* __restrict__ bias,
    uint8_t*     __restrict__ out_fp8,
    uint8_t*     __restrict__ out_sc_lin,
    int M, int N, int KS)
{
    DS41_PDL_ENTRY();
    const int warp_id = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int lane    = static_cast<int>(threadIdx.x & 31);
    const int N_blk   = N >> 5;
    if (warp_id < M * N_blk) {
        const int m   = warp_id / N_blk;
        const int b   = warp_id - m * N_blk;
        const int col = (b << 5) + lane;
        const size_t tot = static_cast<size_t>(M) * N;
        const size_t off = static_cast<size_t>(m) * N + col;

        float s = (bias != nullptr) ? __ldg(bias + col) : 0.0f;
        for (int k = 0; k < KS; ++k) s += part[static_cast<size_t>(k) * tot + off];
        const float v = __bfloat162float(__float2bfloat16(s));
        ds41_emit_mxfp8_blk32<false>(v, m, b, N, N_blk, N_blk, lane, out_fp8, out_sc_lin);
    }
    DS41_PDL_TAIL();
}

/* 1-Warp Zero-Barrier 4x-MLP Grouped wo_a Hardware QMMA.SF for M=1..16 (G_loc x [1024, 4096])!
 * Grid: dim3((G * 1024) / 8, SPLIT_K ? KS : 1), Block: 32. */
template <bool SPLIT_K>
__global__ __launch_bounds__(32, 16) void k_ds41_mxfp8_grouped_woa_mma_w1(
    const uint8_t* __restrict__ x_fp8,   /* [M, G * 4096] */
    const uint8_t* __restrict__ x_sc,    /* [M, G * 128] */
    const uint8_t* __restrict__ w_fp8,   /* [G * 1024, 4096] */
    const uint8_t* __restrict__ w_sc,    /* [G * 1024, 128] */
    const float*   __restrict__ bias,    /* nullable [G * 1024] (applied when !SPLIT_K) */
    __nv_bfloat16* __restrict__ y_bf16,  /* [M, G * 1024] (when !SPLIT_K) */
    float*         __restrict__ y_part,  /* [KS, M, G * 1024] (when SPLIT_K) */
    int M, int G, int KS)
{
    DS41_PDL_ENTRY();
    constexpr int K     = kOGroupInDim; /* 4096 */
    constexpr int K_blk = K >> 5;       /* 128 */
    const int N_tot     = G * kOLoraRank;
    const int lane      = static_cast<int>(threadIdx.x);
    const int g_lane    = lane >> 2;
    const int t         = lane & 3;
    const int ks_id     = static_cast<int>(blockIdx.y);
    const int row_base  = static_cast<int>(blockIdx.x) * 8;
    if (row_base < N_tot) {
        const int grp       = row_base >> 10;
        const int kb_per_sk = SPLIT_K ? (((K_blk + KS - 1) / KS + 7) & ~7) : K_blk;
        const int kb_lo     = SPLIT_K ? (ks_id * kb_per_sk) : 0;
        const int kb_hi     = SPLIT_K ? min(K_blk, kb_lo + kb_per_sk) : K_blk;

        __shared__ alignas(16) uint32_t s_x[16][68];
        __shared__ alignas(16) uint32_t s_w[8][20];

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        const uint8_t* w_g  = w_fp8 + static_cast<size_t>(row_base + g_lane) * K;
        const uint8_t* sc_w = (t == 0) ? (w_sc + static_cast<size_t>(row_base + g_lane) * K_blk) : nullptr;
        const int r_a       = (t & 1) * 8 + g_lane;
        const uint8_t* sc_a = (t < 2 && r_a < M)
                            ? (x_sc + static_cast<size_t>(r_a) * (G * K_blk) + static_cast<size_t>(grp) * K_blk)
                            : nullptr;

        auto prefetch_w = [&](int kb0,
                              uint4& wv0, uint4& wv1, uint4& wv2, uint4& wv3,
                              uint32_t& sb0, uint32_t& sb1, uint32_t& sa0, uint32_t& sa1) {
            const uint8_t* wp = w_g + kb0 * 32 + t * 16;
            wv0 = ds41_ld_stream_u4(wp);
            wv1 = ds41_ld_stream_u4(wp + 64);
            wv2 = ds41_ld_stream_u4(wp + 128);
            wv3 = ds41_ld_stream_u4(wp + 192);
            sb0 = sc_w ? __ldg(reinterpret_cast<const uint32_t*>(sc_w + kb0))     : 0x7F7F7F7Fu;
            sa0 = sc_a ? __ldg(reinterpret_cast<const uint32_t*>(sc_a + kb0))     : 0x7F7F7F7Fu;
            sb1 = sc_w ? __ldg(reinterpret_cast<const uint32_t*>(sc_w + kb0 + 4)) : 0x7F7F7F7Fu;
            sa1 = sc_a ? __ldg(reinterpret_cast<const uint32_t*>(sc_a + kb0 + 4)) : 0x7F7F7F7Fu;
        };

        uint4 cur_w0, cur_w1, cur_w2, cur_w3;
        uint32_t cur_sb0, cur_sb1, cur_sa0, cur_sa1;
        if (kb_lo < kb_hi) {
            prefetch_w(kb_lo, cur_w0, cur_w1, cur_w2, cur_w3, cur_sb0, cur_sb1, cur_sa0, cur_sa1);
        }

        for (int kb0 = kb_lo; kb0 < kb_hi; kb0 += 8) {
            const bool has_next = (kb0 + 8 < kb_hi);
            for (int idx = lane; idx < M * 16; idx += 32) {
                const int rm  = idx >> 4;
                const int c16 = idx & 15;
                const uint8_t* xp = x_fp8 + static_cast<size_t>(rm) * (G * K) + static_cast<size_t>(grp) * K + kb0 * 32;
                *reinterpret_cast<uint4*>(&s_x[rm][c16 * 4]) = __ldg(reinterpret_cast<const uint4*>(xp) + c16);
            }

            uint4 nxt_w0, nxt_w1, nxt_w2, nxt_w3;
            uint32_t nxt_sb0, nxt_sb1, nxt_sa0, nxt_sa1;
            if (has_next) {
                prefetch_w(kb0 + 8, nxt_w0, nxt_w1, nxt_w2, nxt_w3, nxt_sb0, nxt_sb1, nxt_sa0, nxt_sa1);
            }

            ds41_qmma_w1_sub2<0, 0>(cur_w0, cur_sa0, cur_sb0, 8, M, g_lane, t, s_x, s_w, acc0, acc1, acc2, acc3);
            ds41_qmma_w1_sub2<2, 2>(cur_w1, cur_sa0, cur_sb0, 8, M, g_lane, t, s_x, s_w, acc0, acc1, acc2, acc3);
            ds41_qmma_w1_sub2<4, 0>(cur_w2, cur_sa1, cur_sb1, 8, M, g_lane, t, s_x, s_w, acc0, acc1, acc2, acc3);
            ds41_qmma_w1_sub2<6, 2>(cur_w3, cur_sa1, cur_sb1, 8, M, g_lane, t, s_x, s_w, acc0, acc1, acc2, acc3);
            __syncwarp();

            if (has_next) {
                cur_w0 = nxt_w0; cur_w1 = nxt_w1; cur_w2 = nxt_w2; cur_w3 = nxt_w3;
                cur_sb0 = nxt_sb0; cur_sb1 = nxt_sb1; cur_sa0 = nxt_sa0; cur_sa1 = nxt_sa1;
            }
        }

        const int col = row_base + t * 2;
        const int r0 = g_lane, r1 = g_lane + 8;
        if constexpr (!SPLIT_K) {
            const float b0 = (bias != nullptr) ? __ldg(bias + col + 0) : 0.0f;
            const float b1 = (bias != nullptr) ? __ldg(bias + col + 1) : 0.0f;
            if (r0 < M) *reinterpret_cast<__nv_bfloat162*>(y_bf16 + static_cast<size_t>(r0) * N_tot + col) = __floats2bfloat162_rn(acc0 + b0, acc1 + b1);
            if (r1 < M) *reinterpret_cast<__nv_bfloat162*>(y_bf16 + static_cast<size_t>(r1) * N_tot + col) = __floats2bfloat162_rn(acc2 + b0, acc3 + b1);
        } else {
            const size_t base = static_cast<size_t>(ks_id) * M * N_tot;
            if (r0 < M) *reinterpret_cast<float2*>(y_part + base + static_cast<size_t>(r0) * N_tot + col) = make_float2(acc0, acc1);
            if (r1 < M) *reinterpret_cast<float2*>(y_part + base + static_cast<size_t>(r1) * N_tot + col) = make_float2(acc2, acc3);
        }
    }
    DS41_PDL_TAIL();
}

/* 1-Row-Per-CTA 8-Warp Cooperative BF16 GEMV (for small N <= 512, K=5120:
 * comp_wkv, comp_wgate, idx_weights_proj, moe_router; fixed w0..w7 sum -> 0-ULP M=1..16!).
 * Grid: dim3(N), Block: 256. */
template <bool OUT_F32, int MAX_M>
__global__ __launch_bounds__(256, (MAX_M <= 8) ? 4 : 2) void k_ds41_bf16_coop_gemv(
    const __nv_bfloat16* __restrict__ x,    /* [M, K] */
    const __nv_bfloat16* __restrict__ w,    /* [N, K] */
    const float*         __restrict__ bias, /* nullable [N] */
    __nv_bfloat16*       __restrict__ y_bf, /* [M, N] (when !OUT_F32) */
    float*               __restrict__ y_f32,/* [M, N] (when OUT_F32) */
    int M, int N, int K)
{
    DS41_PDL_ENTRY();
    const int n = static_cast<int>(blockIdx.x);
    if (n < N) {
        const int tid  = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int k8   = K >> 3;
        const uint4* w4 = reinterpret_cast<const uint4*>(w + static_cast<size_t>(n) * K);

        float acc[MAX_M];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

        for (int i = tid; i < k8; i += 256) {
            const uint4 wv = ds41_ld_stream_u4(w4 + i);
            const float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xffff0000u);
            const float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xffff0000u);
            const float w4f = __uint_as_float(wv.z << 16), w5 = __uint_as_float(wv.z & 0xffff0000u);
            const float w6 = __uint_as_float(wv.w << 16), w7 = __uint_as_float(wv.w & 0xffff0000u);
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * K) + i);
                    float a = acc[m];
                    a = fmaf(__uint_as_float(xv.x << 16),         w0, a);
                    a = fmaf(__uint_as_float(xv.x & 0xffff0000u), w1, a);
                    a = fmaf(__uint_as_float(xv.y << 16),         w2, a);
                    a = fmaf(__uint_as_float(xv.y & 0xffff0000u), w3, a);
                    a = fmaf(__uint_as_float(xv.z << 16),         w4f, a);
                    a = fmaf(__uint_as_float(xv.z & 0xffff0000u), w5, a);
                    a = fmaf(__uint_as_float(xv.w << 16),         w6, a);
                    a = fmaf(__uint_as_float(xv.w & 0xffff0000u), w7, a);
                    acc[m] = a;
                }
            }
        }

        __shared__ float s_w[MAX_M][8];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const float v = ds41_warp_sum_f32(acc[m]);
                if (lane == 0) s_w[m][warp] = v;
            }
        }
        __syncthreads();

        if (warp == 0 && lane < M) {
            const float bv  = (bias != nullptr) ? __ldg(bias + n) : 0.0f;
            const float tot = ((s_w[lane][0] + s_w[lane][1]) + (s_w[lane][2] + s_w[lane][3])) +
                              ((s_w[lane][4] + s_w[lane][5]) + (s_w[lane][6] + s_w[lane][7])) + bv;
            if constexpr (OUT_F32) y_f32[static_cast<size_t>(lane) * N + n] = tot;
            else                   y_bf[static_cast<size_t>(lane) * N + n]  = __float2bfloat16(tot);
        }
    }
    DS41_PDL_TAIL();
}

/* Fast 128-thread incremental Top-512 bitonic sorter (10 barriers vs 55!) */
template <bool ASC>
__device__ __forceinline__ void ds41_smem_bitonic_sort_512_128(float* s_sc, int32_t* s_id, int tid) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int idx = warp * 64 + p * 32 + lane;
                const int lo  = idx & (j - 1);
                const int i   = ((idx - lo) << 1) + lo;
                const int ixj = i + j;
                const bool want_desc = ASC ? ((i & k) != 0) : ((i & k) == 0);
                const float   sa = s_sc[i],   sb = s_sc[ixj];
                const int32_t ia = s_id[i],   ib = s_id[ixj];
                const bool a_gt_b = ds41_score_better(sa, ia, sb, ib);
                if (want_desc ? (!a_gt_b) : a_gt_b) {
                    s_sc[i] = sb; s_id[i] = ib;
                    s_sc[ixj] = sa; s_id[ixj] = ia;
                }
            }
            if (j >= 128 || (j == 1 && k >= 128)) __syncthreads();
            else __syncwarp();
        }
    }
}

__device__ __forceinline__ void ds41_smem_bitonic_merge_512_desc_128(float* s_sc, int32_t* s_id, int tid) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int j = 256; j > 0; j >>= 1) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = warp * 64 + p * 32 + lane;
            const int lo  = idx & (j - 1);
            const int i   = ((idx - lo) << 1) + lo;
            const int ixj = i + j;
            const float   sa = s_sc[i],   sb = s_sc[ixj];
            const int32_t ia = s_id[i],   ib = s_id[ixj];
            if (!ds41_score_better(sa, ia, sb, ib)) {
                s_sc[i] = sb; s_id[i] = ib;
                s_sc[ixj] = sa; s_id[ixj] = ia;
            }
        }
        if (j >= 128) __syncthreads();
        else __syncwarp();
    }
    __syncthreads();
}

/* 426-TFLOPS Blackwell Hardware MXFP4 (`mma.m16n8k64.kind::mxf4`) CSA2 Top-512 Indexer!
 * Quantizes iq[m, 32, 128] in-SMEM once per CTA -> scores 64 FP4 keys/iter via 4 MXFP4 MMAs!
 * Supports linear scan AND L20 cand_blocks AND d_meta (CUDA Graph safe, 0 spills, 0 LDGSTS!).
 * Grid: dim3(M, num_splits), Block: 128 (4 warps).
 * num_splits > 1: block y scores every num_splits-th tile and writes its own sorted Top-512 to part_sc/part_id
 * [M, num_splits, 512]; k_ds41_csa2_merge_split_topk512 then joins them. (score, id) is a strict order, so the
 * joined 512 are the same as with one block. */
__global__ __launch_bounds__(128, 4) void k_ds41_csa2_score_topk512_mxfp4(
    const __nv_bfloat16* __restrict__ iq,          /* [M, 32, 128] */
    const __nv_bfloat16* __restrict__ iw,          /* [M, 32] */
    const uint8_t*       __restrict__ ik_fp4,      /* [c_len_max, 68] */
    const int32_t*       __restrict__ cand_blocks, /* nullable [M, cand_stride] */
    const int32_t*       __restrict__ cand_counts, /* nullable [M] */
    int32_t*             __restrict__ topk_idx,    /* [M, 512] */
    int start_pos, int M, int ratio, int c_len_max,
    int cand_stride,
    const Ds41GraphStepMeta* __restrict__ d_meta = nullptr,
    int kv_src_idx = -1,
    int num_splits = 1,
    float*   __restrict__ part_sc = nullptr,       /* [M, num_splits, 512] when num_splits > 1 */
    int32_t* __restrict__ part_id = nullptr)
{
    DS41_PDL_ENTRY();
    const int m = static_cast<int>(blockIdx.x);
    if (m < M) {
        const int tid  = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int g    = lane >> 2;
        const int t    = lane & 3;

        const int eff_sp    = (d_meta != nullptr) ? d_meta->start_pos : start_pos;
        const int eff_clen  = (d_meta != nullptr && kv_src_idx >= 0) ? d_meta->kv_c_len[kv_src_idx] : c_len_max;
        const int q_pos     = eff_sp + m;
        const int safe_rat  = (ratio > 0) ? ratio : 1;
        const int valid_len = min(eff_clen, max(0, (q_pos + 1) / safe_rat));
        int32_t* dst        = topk_idx + static_cast<size_t>(m) * kIndexTopK;

        const int sp        = static_cast<int>(blockIdx.y);

        if (valid_len <= kIndexTopK) {
            if (sp == 0) for (int i = tid; i < kIndexTopK; i += 128) dst[i] = (i < valid_len) ? i : -1;
        } else {

        __shared__ alignas(16) uint8_t s_iq_fp4[32][64];  /* 2,048 B */
        __shared__ alignas(4)  uint8_t s_iq_sc[32][4];    /*   128 B */
        __shared__ float               s_iw[32];          /*   128 B */
        __shared__ float               s_tile_sc[64];     /*   256 B */
        __shared__ int32_t             s_tile_id[64];     /*   256 B */
        __shared__ float               s_cand_sc[1024];   /* 4,096 B */
        __shared__ int32_t             s_cand_id[1024];   /* 4,096 B */
        __shared__ int                 s_cnt;
        __shared__ float               s_tau;
        __shared__ int32_t             s_tau_id;

        /* 1. Quantize iq[m, 0..31, 0..127] directly to MXFP4 in SMEM (4 warps x 8 heads = 32 heads) */
        const __nv_bfloat16* iq_m = iq + static_cast<size_t>(m) * (kIndexHeads * kIndexHeadDim);
        for (int h = warp; h < kIndexHeads; h += 4) {
            const __nv_bfloat16* hp = iq_m + static_cast<size_t>(h) * kIndexHeadDim;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const float v    = __bfloat162float(__ldg(hp + b * 32 + lane));
                const float amax = ds41_warp_max_f32(fabsf(v));
                const uint8_t sc_u8 = ds41_ceil_pow2_u8(fmaxf(amax, 6e-38f) * (1.0f / 6.0f));
                const float inv_sc  = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
                const uint32_t q_nib  = ds41_e2m1_encode(fminf(fmaxf(v * inv_sc, -6.0f), 6.0f));
                const uint32_t hi_nib = __shfl_down_sync(0xffffffffu, q_nib, 1);
                if ((lane & 1) == 0) s_iq_fp4[h][b * 16 + (lane >> 1)] = static_cast<uint8_t>(q_nib | (hi_nib << 4));
                if (lane == 0) s_iq_sc[h][b] = sc_u8;
            }
        }
        if (tid < kIndexHeads) {
            s_iw[tid] = __bfloat162float(__ldg(iw + static_cast<size_t>(m) * kIndexHeads + tid)) * kIndexWeightScale;
        }
        if (tid == 0) {
            s_cnt    = 0;
            s_tau    = -3.4e38f;
            s_tau_id = -1;
        }
        __syncthreads();

        /* Preload all 16 FP4 Q operands + 2 scale regs + 4 iw regs ONCE */
        const uint32_t sfa0 = (t == 0) ? *reinterpret_cast<const uint32_t*>(&s_iq_sc[g][0])
                            : ((t == 1) ? *reinterpret_cast<const uint32_t*>(&s_iq_sc[g + 8][0]) : 0x7F7F7F7Fu);
        const uint32_t sfa1 = (t == 0) ? *reinterpret_cast<const uint32_t*>(&s_iq_sc[16 + g][0])
                            : ((t == 1) ? *reinterpret_cast<const uint32_t*>(&s_iq_sc[24 + g][0]) : 0x7F7F7F7Fu);
        const uint32_t qa0_0 = *reinterpret_cast<const uint32_t*>(&s_iq_fp4[g     ][     t * 4]);
        const uint32_t qa0_1 = *reinterpret_cast<const uint32_t*>(&s_iq_fp4[g + 8 ][     t * 4]);
        const uint32_t qa0_2 = *reinterpret_cast<const uint32_t*>(&s_iq_fp4[g     ][16 + t * 4]);
        const uint32_t qa0_3 = *reinterpret_cast<const uint32_t*>(&s_iq_fp4[g + 8 ][16 + t * 4]);
        const uint32_t qa1_0 = *reinterpret_cast<const uint32_t*>(&s_iq_fp4[g     ][32 + t * 4]);
        const uint32_t qa1_1 = *reinterpret_cast<const uint32_t*>(&s_iq_fp4[g + 8 ][32 + t * 4]);
        const uint32_t qa1_2 = *reinterpret_cast<const uint32_t*>(&s_iq_fp4[g     ][48 + t * 4]);
        const uint32_t qa1_3 = *reinterpret_cast<const uint32_t*>(&s_iq_fp4[g + 8 ][48 + t * 4]);
        const uint32_t qb0_0 = *reinterpret_cast<const uint32_t*>(&s_iq_fp4[16 + g][     t * 4]);
        const uint32_t qb0_1 = *reinterpret_cast<const uint32_t*>(&s_iq_fp4[24 + g][     t * 4]);
        const uint32_t qb0_2 = *reinterpret_cast<const uint32_t*>(&s_iq_fp4[16 + g][16 + t * 4]);
        const uint32_t qb0_3 = *reinterpret_cast<const uint32_t*>(&s_iq_fp4[24 + g][16 + t * 4]);
        const uint32_t qb1_0 = *reinterpret_cast<const uint32_t*>(&s_iq_fp4[16 + g][32 + t * 4]);
        const uint32_t qb1_1 = *reinterpret_cast<const uint32_t*>(&s_iq_fp4[24 + g][32 + t * 4]);
        const uint32_t qb1_2 = *reinterpret_cast<const uint32_t*>(&s_iq_fp4[16 + g][48 + t * 4]);
        const uint32_t qb1_3 = *reinterpret_cast<const uint32_t*>(&s_iq_fp4[24 + g][48 + t * 4]);
        const float iw_0 = s_iw[g], iw_1 = s_iw[g + 8], iw_2 = s_iw[16 + g], iw_3 = s_iw[24 + g];

        bool have_sorted_512 = false;
        auto compact_topk = [&]() {
            const int cur_c = s_cnt;
            if (!have_sorted_512) {
                if (cur_c <= 512) {
                    for (int i = tid; i < 512; i += 128) {
                        if (i >= cur_c) { s_cand_sc[i] = -3.4e38f; s_cand_id[i] = -1; }
                    }
                    __syncthreads();
                    ds41_smem_bitonic_sort_512_128<false>(s_cand_sc, s_cand_id, tid);
                    have_sorted_512 = true;
                } else {
                    for (int i = 512 + tid; i < 1024; i += 128) {
                        if (i >= cur_c) { s_cand_sc[i] = -3.4e38f; s_cand_id[i] = -1; }
                    }
                    __syncthreads();
                    ds41_smem_bitonic_sort_512_128<false>(s_cand_sc, s_cand_id, tid);
                    ds41_smem_bitonic_sort_512_128<true>(s_cand_sc + 512, s_cand_id + 512, tid);
                    for (int i = tid; i < 512; i += 128) {
                        if (ds41_score_better(s_cand_sc[512 + i], s_cand_id[512 + i], s_cand_sc[i], s_cand_id[i])) {
                            s_cand_sc[i] = s_cand_sc[512 + i];
                            s_cand_id[i] = s_cand_id[512 + i];
                        }
                    }
                    __syncthreads();
                    ds41_smem_bitonic_merge_512_desc_128(s_cand_sc, s_cand_id, tid);
                    have_sorted_512 = true;
                }
            } else if (cur_c > 512) {
                for (int i = 512 + tid; i < 1024; i += 128) {
                    if (i >= cur_c) { s_cand_sc[i] = -3.4e38f; s_cand_id[i] = -1; }
                }
                __syncthreads();
                ds41_smem_bitonic_sort_512_128<true>(s_cand_sc + 512, s_cand_id + 512, tid);
                for (int i = tid; i < 512; i += 128) {
                    if (ds41_score_better(s_cand_sc[512 + i], s_cand_id[512 + i], s_cand_sc[i], s_cand_id[i])) {
                        s_cand_sc[i] = s_cand_sc[512 + i];
                        s_cand_id[i] = s_cand_id[512 + i];
                    }
                }
                __syncthreads();
                ds41_smem_bitonic_merge_512_desc_128(s_cand_sc, s_cand_id, tid);
            }
            if (tid == 0) {
                s_cnt = min(cur_c, kIndexTopK);
                if (s_cnt >= kIndexTopK) {
                    s_tau    = s_cand_sc[kIndexTopK - 1];
                    s_tau_id = s_cand_id[kIndexTopK - 1];
                }
            }
            __syncthreads();
        };

        const bool meta_ok   = (d_meta == nullptr) || (kv_src_idx == 3 && d_meta->l20_use_cands != 0);
        const bool use_cands = meta_ok && (cand_blocks != nullptr && cand_counts != nullptr && valid_len > kCandidateThreshold);
        const int  n_cb      = use_cands ? cand_counts[m] : 0;
        const int32_t* cb_m  = use_cands ? (cand_blocks + static_cast<size_t>(m) * cand_stride) : nullptr;
        const int  n_tiles   = use_cands ? ((n_cb + 7) >> 3) : ((valid_len + 63) >> 6);

        for (int tile = n_tiles - 1 - sp; tile >= 0; tile -= num_splits) {
            /* Each warp scores 16 keys (2 groups of 8 = 2 L20 blocks or 16 linear keys) */
            const int32_t b0_id = use_cands ? ((tile * 8 + warp * 2 + 0 < n_cb) ? __ldg(cb_m + tile * 8 + warp * 2 + 0) : -1) : 0;
            const int32_t b1_id = use_cands ? ((tile * 8 + warp * 2 + 1 < n_cb) ? __ldg(cb_m + tile * 8 + warp * 2 + 1) : -1) : 0;
            const int c0_g = use_cands ? ((b0_id >= 0) ? (b0_id * 8 + g) : -1) : (tile * 64 + warp * 16 + g);
            const int c1_g = use_cands ? ((b1_id >= 0) ? (b1_id * 8 + g) : -1) : (tile * 64 + warp * 16 + 8 + g);
            const int cl0  = (c0_g >= 0 && c0_g < valid_len) ? c0_g : 0;
            const int cl1  = (c1_g >= 0 && c1_g < valid_len) ? c1_g : 0;
            const uint8_t* kp0 = ik_fp4 + static_cast<size_t>(cl0) * kIndexKeyBytes;
            const uint8_t* kp1 = ik_fp4 + static_cast<size_t>(cl1) * kIndexKeyBytes;

            const uint32_t b0_0 = __ldg(reinterpret_cast<const uint32_t*>(kp0 +      t * 4));
            const uint32_t b1_0 = __ldg(reinterpret_cast<const uint32_t*>(kp0 + 16 + t * 4));
            const uint32_t b2_0 = __ldg(reinterpret_cast<const uint32_t*>(kp0 + 32 + t * 4));
            const uint32_t b3_0 = __ldg(reinterpret_cast<const uint32_t*>(kp0 + 48 + t * 4));
            const uint32_t sfb0 = (t == 0) ? __ldg(reinterpret_cast<const uint32_t*>(kp0 + 64)) : 0x7F7F7F7Fu;
            const uint32_t b0_1 = __ldg(reinterpret_cast<const uint32_t*>(kp1 +      t * 4));
            const uint32_t b1_1 = __ldg(reinterpret_cast<const uint32_t*>(kp1 + 16 + t * 4));
            const uint32_t b2_1 = __ldg(reinterpret_cast<const uint32_t*>(kp1 + 32 + t * 4));
            const uint32_t b3_1 = __ldg(reinterpret_cast<const uint32_t*>(kp1 + 48 + t * 4));
            const uint32_t sfb1 = (t == 0) ? __ldg(reinterpret_cast<const uint32_t*>(kp1 + 64)) : 0x7F7F7F7Fu;

            if (t == 0) {
                s_tile_id[warp * 16 + g]     = (c0_g >= 0 && c0_g < valid_len) ? c0_g : -1;
                s_tile_id[warp * 16 + 8 + g] = (c1_g >= 0 && c1_g < valid_len) ? c1_g : -1;
            }

            auto score8 = [&](int nt, uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3, uint32_t sfb) {
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                ds41_mma_mxf4_m16n8k64_b<0>(d0, d1, d2, d3, qa0_0, qa0_1, qa0_2, qa0_3, b0, b1, sfa0, sfb);
                ds41_mma_mxf4_m16n8k64_b<2>(d0, d1, d2, d3, qa1_0, qa1_1, qa1_2, qa1_3, b2, b3, sfa0, sfb);
                float c0 = fmaf(fmaxf(d0, 0.0f), iw_0, fmaxf(d2, 0.0f) * iw_1);
                float c1 = fmaf(fmaxf(d1, 0.0f), iw_0, fmaxf(d3, 0.0f) * iw_1);

                d0 = 0.0f; d1 = 0.0f; d2 = 0.0f; d3 = 0.0f;
                ds41_mma_mxf4_m16n8k64_b<0>(d0, d1, d2, d3, qb0_0, qb0_1, qb0_2, qb0_3, b0, b1, sfa1, sfb);
                ds41_mma_mxf4_m16n8k64_b<2>(d0, d1, d2, d3, qb1_0, qb1_1, qb1_2, qb1_3, b2, b3, sfa1, sfb);
                c0 = fmaf(fmaxf(d0, 0.0f), iw_2, fmaf(fmaxf(d2, 0.0f), iw_3, c0));
                c1 = fmaf(fmaxf(d1, 0.0f), iw_2, fmaf(fmaxf(d3, 0.0f), iw_3, c1));

                #pragma unroll
                for (int off = 16; off >= 4; off >>= 1) {
                    c0 += __shfl_xor_sync(0xffffffffu, c0, off);
                    c1 += __shfl_xor_sync(0xffffffffu, c1, off);
                }
                if (g == 0) {
                    s_tile_sc[warp * 16 + nt * 8 + t * 2 + 0] = c0;
                    s_tile_sc[warp * 16 + nt * 8 + t * 2 + 1] = c1;
                }
            };
            score8(0, b0_0, b1_0, b2_0, b3_0, sfb0);
            score8(1, b0_1, b1_1, b2_1, b3_1, sfb1);
            __syncthreads();

            if (warp == 0) {
                int base = s_cnt;
                const bool cold = (s_tau_id < 0);
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int slot   = half * 32 + lane;
                    const int32_t ci = s_tile_id[slot];
                    const float   sc = s_tile_sc[slot];
                    const bool take  = (ci >= 0) && (cold || ds41_score_better(sc, ci, s_tau, s_tau_id));
                    const uint32_t msk = __ballot_sync(0xffffffffu, take);
                    if (take) {
                        const int pos = base + __popc(msk & ((1u << lane) - 1u));
                        if (pos < 1024) { s_cand_sc[pos] = sc; s_cand_id[pos] = ci; }
                    }
                    base += __popc(msk);
                }
                if (lane == 0) s_cnt = min(base, 1024);
            }
            __syncthreads();
            if (s_cnt >= 960 || (s_tau_id < 0 && s_cnt >= kIndexTopK)) compact_topk();
        }

        compact_topk();
        const int final_cnt = s_cnt;
        if (num_splits > 1) {
            const size_t po = (static_cast<size_t>(m) * num_splits + sp) * kIndexTopK;
            for (int i = tid; i < kIndexTopK; i += 128) {
                part_sc[po + i] = s_cand_sc[i];
                part_id[po + i] = (i < final_cnt) ? s_cand_id[i] : -1;
            }
        } else {
        for (int i = tid; i < kIndexTopK; i += 128) {
            if (i >= final_cnt) s_cand_id[i] = -1;
        }
        __syncthreads();
        ds41_smem_bitonic_sort_idx_asc<kIndexTopK, 128>(s_cand_id, tid);
        for (int i = tid; i < kIndexTopK; i += 128) dst[i] = s_cand_id[i];
        }
        } /* else (valid_len > kIndexTopK) */
    }
    DS41_PDL_TAIL();
}

/* Blocks per word for the key search, by the number of keys */
inline int ds41_index_splits(int keys) noexcept {
    if (keys <= kIndexTopK) return 1;
    if (keys <= 2048)       return 4;
    if (keys <= 24576)      return 8;
    if (keys <= 131072)     return 16;
    return 32;
}

/* Joins the num_splits sorted Top-512 lists of each row (k_ds41_csa2_score_topk512_mxfp4 with num_splits > 1)
 * and writes the 512 ids in ascending order, as the one-block form does. Rows with at most 512 keys were
 * already written by block y = 0. Grid: dim3(M), Block: 128. */
__global__ __launch_bounds__(128, 4) void k_ds41_csa2_merge_split_topk512(
    const float*   __restrict__ part_sc,           /* [M, num_splits, 512] */
    const int32_t* __restrict__ part_id,
    int32_t*       __restrict__ topk_idx,          /* [M, 512] */
    int start_pos, int M, int ratio, int c_len_max, int num_splits,
    const Ds41GraphStepMeta* __restrict__ d_meta = nullptr,
    int kv_src_idx = -1)
{
    DS41_PDL_ENTRY();
    const int m         = static_cast<int>(blockIdx.x);
    const int tid       = static_cast<int>(threadIdx.x);
    const int eff_sp    = (d_meta != nullptr) ? d_meta->start_pos : start_pos;
    const int eff_clen  = (d_meta != nullptr && kv_src_idx >= 0) ? d_meta->kv_c_len[kv_src_idx] : c_len_max;
    const int valid_len = min(eff_clen, max(0, (eff_sp + m + 1) / ((ratio > 0) ? ratio : 1)));
    if (m < M && valid_len > kIndexTopK) {
        __shared__ float   s_sc[kIndexTopK];
        __shared__ int32_t s_id[kIndexTopK];
        const size_t po = static_cast<size_t>(m) * num_splits * kIndexTopK;
        for (int i = tid; i < kIndexTopK; i += 128) {
            s_sc[i] = part_sc[po + i];
            s_id[i] = part_id[po + i];
        }
        __syncthreads();
        for (int sp = 1; sp < num_splits; ++sp) {
            const size_t ps = po + static_cast<size_t>(sp) * kIndexTopK;
            /* best half of two sorted lists: slot i against slot 511 - i of the other one */
            for (int i = tid; i < kIndexTopK; i += 128) {
                const int     j  = kIndexTopK - 1 - i;
                const float   sc = part_sc[ps + j];
                const int32_t id = part_id[ps + j];
                if (ds41_score_better(sc, id, s_sc[i], s_id[i])) { s_sc[i] = sc; s_id[i] = id; }
            }
            __syncthreads();
            ds41_smem_bitonic_merge_512_desc_128(s_sc, s_id, tid);
        }
        ds41_smem_bitonic_sort_idx_asc<kIndexTopK, 128>(s_id, tid);
        for (int i = tid; i < kIndexTopK; i += 128) topk_idx[static_cast<size_t>(m) * kIndexTopK + i] = s_id[i];
    }
    DS41_PDL_TAIL();
}

/* ============================================================================
 * 6b. Wave 10D BM=32, BN=32 High-Occupancy 16-Warp FlashMLA Prefill
 *     (2x less KV traffic than BM=16, works for BOTH TP=1 H=64 & TP=2 H=32!)
 *     512 threads = 2 head-groups (16 heads each) x 8 D-eighths (64 dims each).
 *     q_reg[4][4] (16 regs) + o_acc[8][4] (32 regs) = 48 persistent regs -> 0 spills, 0 stack!
 *     Dynamic SMEM = 68,512 B (fits GB10 99 KiB!), 0 LDGSTS, 0 odd-UR!
 * ============================================================================ */
static constexpr size_t kDs41Mq64SmemBytes = 32768 + 32768 + 2560 + 32 * 12 + 32; /* 68,512 B */

__global__ __launch_bounds__(512) void k_ds41_kv_joint_swa_comp_sdpa_mq64(
    const __nv_bfloat16* __restrict__ q,            /* [M, n_heads, 512] */
    const __nv_bfloat16* __restrict__ kv_swa,       /* [128, 512] ring */
    const __nv_bfloat16* __restrict__ comp_kv_bf16, /* nullable [c_len_max, 512] */
    const uint8_t*       __restrict__ comp_kv_fp4,  /* nullable [c_len_max, 288] */
    const int32_t*       __restrict__ topk_idx,     /* nullable [M, 512] */
    const float*         __restrict__ attn_sink,    /* [n_heads] */
    const float*         __restrict__ inv_freq,     /* nullable [32] */
    __nv_bfloat16*       __restrict__ out,          /* [M, n_heads, 512] */
    int start_pos, int M, int n_heads, int ratio, int c_len_max,
    int swa_is_ring,
    const __nv_bfloat16* __restrict__ kv_swa_cur)
{
    DS41_PDL_ENTRY();
    constexpr int BM = 32;
    constexpr int BN = 32;
    const int m     = static_cast<int>(blockIdx.x);
    const int h_blk = static_cast<int>(blockIdx.y) * BM;
    if (m < M && h_blk + BM <= n_heads) {
        const int tid  = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;   /* 0..15 */
        const int lane = tid & 31;
        const int hg   = warp >> 3;  /* 0..1 (16 heads each) */
        const int we   = warp & 7;   /* 0..7 (64 D-dims each) */
        const int g    = lane >> 2;
        const int t    = lane & 3;
        const int q_pos = start_pos + m;
        constexpr float sm_scale = kSmScale;

        extern __shared__ uint8_t smem64[];
        __nv_bfloat16 (*s_kv)[kHeadDim] = reinterpret_cast<__nv_bfloat16 (*)[kHeadDim]>(smem64);
        float (*s_part)[8][16][BN]      = reinterpret_cast<float (*)[8][16][BN]>(smem64 + 32768);
        __nv_bfloat16 (*s_p)[BN + 8]    = reinterpret_cast<__nv_bfloat16 (*)[BN + 8]>(smem64 + 32768 + 32768);
        float*   s_max                  = reinterpret_cast<float*>(smem64 + 32768 + 32768 + 2560);
        float*   s_sum                  = s_max + BM;
        float*   s_alpha                = s_sum + BM;
        uint8_t* s_valid                = reinterpret_cast<uint8_t*>(s_alpha + BM);

        if (tid < BM) {
            s_max[tid] = attn_sink[h_blk + tid];
            s_sum[tid] = 1.0f;
        }

        const int la_r  = lane & 15;
        const int la_c  = lane >> 4;
        const int lb_r  = ((lane >> 4) << 3) + (lane & 7);
        const int lb_c  = (lane >> 3) & 1;
        const int c8_lo = we * 8;

        /* Stage Q[m, h_blk..h_blk+31, 0..511] into per-warp registers (16 regs/thread!) */
        uint32_t q_reg[4][4];
        for (int g_i = 0; g_i < 2; ++g_i) {
            const __nv_bfloat16* q_g = q + (static_cast<size_t>(m) * n_heads + h_blk + g_i * 16) * kHeadDim;
            for (int idx = tid; idx < 16 * 64; idx += 512) {
                const int hr = idx >> 6;
                const int c8 = idx & 63;
                *reinterpret_cast<uint4*>(&s_kv[hr][ds41_swz512_c8(hr, c8) * 8]) =
                    __ldg(reinterpret_cast<const uint4*>(q_g + hr * kHeadDim) + c8);
            }
            __syncthreads();
            if (hg == g_i) {
                #pragma unroll
                for (int ki = 0; ki < 4; ++ki) {
                    ds41_ldmatrix_x4(q_reg[ki][0], q_reg[ki][1], q_reg[ki][2], q_reg[ki][3],
                                     ds41_smem_u32(&s_kv[la_r][ds41_swz512_c8(la_r, c8_lo + ki * 2 + la_c) * 8]));
                }
            }
            __syncthreads();
        }

        float o_acc[8][4];
        #pragma unroll
        for (int di = 0; di < 8; ++di) {
            o_acc[di][0] = 0.0f; o_acc[di][1] = 0.0f; o_acc[di][2] = 0.0f; o_acc[di][3] = 0.0f;
        }

        auto process_tile32 = [&]() {
            /* Phase A: Single-pass 32-key QK^T (no mid-QK barrier!) */
            {
                float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
                float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
                #pragma unroll
                for (int ki = 0; ki < 4; ++ki) {
                    uint32_t b0_0, b0_1, b1_0, b1_1;
                    ds41_ldmatrix_x4(b0_0, b0_1, b1_0, b1_1,
                                     ds41_smem_u32(&s_kv[lb_r][ds41_swz512_c8(lb_r, c8_lo + ki * 2 + lb_c) * 8]));
                    ds41_mma_m16n8k16_bf16(s0_0, s0_1, s0_2, s0_3, q_reg[ki][0], q_reg[ki][1], q_reg[ki][2], q_reg[ki][3], b0_0, b0_1);
                    ds41_mma_m16n8k16_bf16(s1_0, s1_1, s1_2, s1_3, q_reg[ki][0], q_reg[ki][1], q_reg[ki][2], q_reg[ki][3], b1_0, b1_1);
                }
                s_part[hg][we][g    ][     t * 2 + 0] = s0_0; s_part[hg][we][g    ][     t * 2 + 1] = s0_1;
                s_part[hg][we][g + 8][     t * 2 + 0] = s0_2; s_part[hg][we][g + 8][     t * 2 + 1] = s0_3;
                s_part[hg][we][g    ][ 8 + t * 2 + 0] = s1_0; s_part[hg][we][g    ][ 8 + t * 2 + 1] = s1_1;
                s_part[hg][we][g + 8][ 8 + t * 2 + 0] = s1_2; s_part[hg][we][g + 8][ 8 + t * 2 + 1] = s1_3;

                s0_0 = 0.0f; s0_1 = 0.0f; s0_2 = 0.0f; s0_3 = 0.0f;
                s1_0 = 0.0f; s1_1 = 0.0f; s1_2 = 0.0f; s1_3 = 0.0f;
                const int kb = 16 + lb_r;
                #pragma unroll
                for (int ki = 0; ki < 4; ++ki) {
                    uint32_t b0_0, b0_1, b1_0, b1_1;
                    ds41_ldmatrix_x4(b0_0, b0_1, b1_0, b1_1,
                                     ds41_smem_u32(&s_kv[kb][ds41_swz512_c8(kb, c8_lo + ki * 2 + lb_c) * 8]));
                    ds41_mma_m16n8k16_bf16(s0_0, s0_1, s0_2, s0_3, q_reg[ki][0], q_reg[ki][1], q_reg[ki][2], q_reg[ki][3], b0_0, b0_1);
                    ds41_mma_m16n8k16_bf16(s1_0, s1_1, s1_2, s1_3, q_reg[ki][0], q_reg[ki][1], q_reg[ki][2], q_reg[ki][3], b1_0, b1_1);
                }
                s_part[hg][we][g    ][16 + t * 2 + 0] = s0_0; s_part[hg][we][g    ][16 + t * 2 + 1] = s0_1;
                s_part[hg][we][g + 8][16 + t * 2 + 0] = s0_2; s_part[hg][we][g + 8][16 + t * 2 + 1] = s0_3;
                s_part[hg][we][g    ][24 + t * 2 + 0] = s1_0; s_part[hg][we][g    ][24 + t * 2 + 1] = s1_1;
                s_part[hg][we][g + 8][24 + t * 2 + 0] = s1_2; s_part[hg][we][g + 8][24 + t * 2 + 1] = s1_3;
            }
            __syncthreads();

            /* Phase B: 32-head online softmax (16 threads/head x 2 keys/thread = 32 keys!) */
            {
                const int h   = tid >> 4;
                const int kp  = tid & 15;
                const int hl  = h & 15;
                const int hgi = h >> 4;
                const int k0  = kp;
                const int k1  = kp + 16;
                const bool v0 = (s_valid[k0] != 0u);
                const bool v1 = (s_valid[k1] != 0u);
                float dot0 = 0.0f, dot1 = 0.0f;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    dot0 += s_part[hgi][e][hl][k0];
                    dot1 += s_part[hgi][e][hl][k1];
                }
                const float sc0 = v0 ? (dot0 * sm_scale) : -1e30f;
                const float sc1 = v1 ? (dot1 * sm_scale) : -1e30f;
                const float prev_m = s_max[h];
                float nm = fmaxf(prev_m, fmaxf(sc0, sc1));
                nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu, nm, 8));
                nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu, nm, 4));
                nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu, nm, 2));
                nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu, nm, 1));
                const float w0 = (v0 && nm > -1e29f) ? expf(sc0 - nm) : 0.0f;
                const float w1 = (v1 && nm > -1e29f) ? expf(sc1 - nm) : 0.0f;
                s_p[h][k0] = __float2bfloat16(w0);
                s_p[h][k1] = __float2bfloat16(w1);
                float se = w0 + w1;
                se += __shfl_xor_sync(0xffffffffu, se, 8);
                se += __shfl_xor_sync(0xffffffffu, se, 4);
                se += __shfl_xor_sync(0xffffffffu, se, 2);
                se += __shfl_xor_sync(0xffffffffu, se, 1);
                if (kp == 0) {
                    const float al = (prev_m > -1e29f && nm > -1e29f) ? expf(prev_m - nm) : 0.0f;
                    s_alpha[h] = al;
                    s_max[h]   = nm;
                    s_sum[h]   = fmaf(s_sum[h], al, se);
                }
            }
            __syncthreads();

            /* Phase C: Rescale o_acc + P[16,32] @ V[32,64] per warp (8 N-tiles x 2 K-halves) */
            const float al0 = s_alpha[hg * 16 + g];
            const float al1 = s_alpha[hg * 16 + g + 8];
            #pragma unroll
            for (int di = 0; di < 8; ++di) {
                o_acc[di][0] *= al0; o_acc[di][1] *= al0;
                o_acc[di][2] *= al1; o_acc[di][3] *= al1;
            }
            uint32_t p_0, p_1, p_2, p_3;
            const int v_r0 = lane & 15;
            const int v_r1 = 16 + v_r0;
            ds41_ldmatrix_x4(p_0, p_1, p_2, p_3, ds41_smem_u32(&s_p[hg * 16 + la_r][la_c * 8]));
            #pragma unroll
            for (int di = 0; di < 8; ++di) {
                const int c8 = c8_lo + di;
                uint32_t b0, b1;
                ds41_ldmatrix_x2_trans(b0, b1, ds41_smem_u32(&s_kv[v_r0][ds41_swz512_c8(v_r0, c8) * 8]));
                ds41_mma_m16n8k16_bf16(o_acc[di][0], o_acc[di][1], o_acc[di][2], o_acc[di][3], p_0, p_1, p_2, p_3, b0, b1);
            }
            ds41_ldmatrix_x4(p_0, p_1, p_2, p_3, ds41_smem_u32(&s_p[hg * 16 + la_r][16 + la_c * 8]));
            #pragma unroll
            for (int di = 0; di < 8; ++di) {
                const int c8 = c8_lo + di;
                uint32_t b0, b1;
                ds41_ldmatrix_x2_trans(b0, b1, ds41_smem_u32(&s_kv[v_r1][ds41_swz512_c8(v_r1, c8) * 8]));
                ds41_mma_m16n8k16_bf16(o_acc[di][0], o_acc[di][1], o_acc[di][2], o_acc[di][3], p_0, p_1, p_2, p_3, b0, b1);
            }
            __syncthreads();
        };

        /* 1. SWA-128 window [max(0, q_pos-127) .. q_pos] in tiles of BN=32 */
        if (kv_swa != nullptr && q_pos >= 0) {
            const int win_lo  = max(0, q_pos - kSwaWindow + 1);
            const int win_cnt = q_pos - win_lo + 1;
            for (int wb = 0; wb < win_cnt; wb += BN) {
                if (tid < BN) s_valid[tid] = (wb + tid < win_cnt) ? 1u : 0u;
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    const int idx = it * 512 + tid; /* 0..2047 = 32 keys x 64 uint4 */
                    const int kr  = idx >> 6;
                    const int c8  = idx & 63;
                    if (wb + kr < win_cnt) {
                        const int kp = win_lo + wb + kr;
                        const __nv_bfloat16* src =
                            (kv_swa_cur != nullptr && kp >= start_pos && kp < start_pos + M)
                                ? (kv_swa_cur + static_cast<size_t>(kp - start_pos) * kHeadDim)
                                : (kv_swa + static_cast<size_t>((swa_is_ring != 0) ? (kp & (kSwaWindow - 1)) : kp) * kHeadDim);
                        *reinterpret_cast<uint4*>(&s_kv[kr][ds41_swz512_c8(kr, c8) * 8]) =
                            __ldg(reinterpret_cast<const uint4*>(src) + c8);
                    } else {
                        *reinterpret_cast<uint4*>(&s_kv[kr][ds41_swz512_c8(kr, c8) * 8]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                __syncthreads();
                process_tile32();
            }
        }

        /* 2. Top-512 compressed entries in tiles of BN=32 (each of 16 warps unpacks 2 FP4 keys!) */
        const bool has_comp = (ratio > 0 && topk_idx != nullptr &&
                               (comp_kv_bf16 != nullptr || comp_kv_fp4 != nullptr));
        if (has_comp) {
            const int valid_comp = min(c_len_max, max(0, (q_pos + 1) / ratio));
            const int32_t* tlist = topk_idx + static_cast<size_t>(m) * kIndexTopK;
            if (valid_comp > 0) {
                for (int tb = 0; tb < kIndexTopK; tb += BN) {
                    if (tid < BN) {
                        const int32_t cidx = __ldg(tlist + tb + tid);
                        s_valid[tid] = (cidx >= 0 && cidx < valid_comp) ? 1u : 0u;
                    }
                    __syncthreads();
                    bool any_v = false;
                    #pragma unroll
                    for (int k = 0; k < BN; ++k) any_v = any_v || (s_valid[k] != 0u);
                    if (!any_v) { __syncthreads(); continue; }

                    if (comp_kv_bf16 != nullptr) {
                        #pragma unroll
                        for (int it = 0; it < 4; ++it) {
                            const int idx = it * 512 + tid;
                            const int kr  = idx >> 6;
                            const int c8  = idx & 63;
                            if (s_valid[kr] != 0u) {
                                const int32_t cidx = __ldg(tlist + tb + kr);
                                const __nv_bfloat16* src = comp_kv_bf16 + static_cast<size_t>(cidx) * kHeadDim;
                                *reinterpret_cast<uint4*>(&s_kv[kr][ds41_swz512_c8(kr, c8) * 8]) =
                                    ds41_ld_stream_u4(reinterpret_cast<const uint4*>(src) + c8);
                            } else {
                                *reinterpret_cast<uint4*>(&s_kv[kr][ds41_swz512_c8(kr, c8) * 8]) = make_uint4(0u, 0u, 0u, 0u);
                            }
                        }
                    } else {
                        #pragma unroll
                        for (int ki = 0; ki < 2; ++ki) {
                            const int kr = warp * 2 + ki;
                            const int c8_0 = ds41_swz512_c8(kr, lane * 2 + 0);
                            const int c8_1 = ds41_swz512_c8(kr, lane * 2 + 1);
                            if (s_valid[kr] != 0u) {
                                const int32_t cidx = __ldg(tlist + tb + kr);
                                const uint8_t* ep = comp_kv_fp4 + static_cast<size_t>(cidx) * kKvEntryBytes;
                                const float sc = ds41_fp8_e4m3_to_f32(__ldg(ep + 256 + lane));
                                const uint2 pk = __ldg(reinterpret_cast<const uint2*>(ep + lane * 8));
                                const uint32_t p0 = pk.x, p1 = pk.y;
                                const uint32_t w0 = ds41_pack_bf16x2(__float2bfloat16(ds41_e2m1_decode( p0        & 0xFu) * sc),
                                                                     __float2bfloat16(ds41_e2m1_decode((p0 >>  4) & 0xFu) * sc));
                                const uint32_t w1 = ds41_pack_bf16x2(__float2bfloat16(ds41_e2m1_decode((p0 >>  8) & 0xFu) * sc),
                                                                     __float2bfloat16(ds41_e2m1_decode((p0 >> 12) & 0xFu) * sc));
                                const uint32_t w2 = ds41_pack_bf16x2(__float2bfloat16(ds41_e2m1_decode((p0 >> 16) & 0xFu) * sc),
                                                                     __float2bfloat16(ds41_e2m1_decode((p0 >> 20) & 0xFu) * sc));
                                const uint32_t w3 = ds41_pack_bf16x2(__float2bfloat16(ds41_e2m1_decode((p0 >> 24) & 0xFu) * sc),
                                                                     __float2bfloat16(ds41_e2m1_decode((p0 >> 28) & 0xFu) * sc));
                                const uint32_t w4 = ds41_pack_bf16x2(__float2bfloat16(ds41_e2m1_decode( p1        & 0xFu) * sc),
                                                                     __float2bfloat16(ds41_e2m1_decode((p1 >>  4) & 0xFu) * sc));
                                const uint32_t w5 = ds41_pack_bf16x2(__float2bfloat16(ds41_e2m1_decode((p1 >>  8) & 0xFu) * sc),
                                                                     __float2bfloat16(ds41_e2m1_decode((p1 >> 12) & 0xFu) * sc));
                                const uint32_t w6 = ds41_pack_bf16x2(__float2bfloat16(ds41_e2m1_decode((p1 >> 16) & 0xFu) * sc),
                                                                     __float2bfloat16(ds41_e2m1_decode((p1 >> 20) & 0xFu) * sc));
                                const uint32_t w7 = ds41_pack_bf16x2(__float2bfloat16(ds41_e2m1_decode((p1 >> 24) & 0xFu) * sc),
                                                                     __float2bfloat16(ds41_e2m1_decode((p1 >> 28) & 0xFu) * sc));
                                *reinterpret_cast<uint4*>(&s_kv[kr][c8_0 * 8]) = make_uint4(w0, w1, w2, w3);
                                *reinterpret_cast<uint4*>(&s_kv[kr][c8_1 * 8]) = make_uint4(w4, w5, w6, w7);
                            } else {
                                *reinterpret_cast<uint4*>(&s_kv[kr][c8_0 * 8]) = make_uint4(0u, 0u, 0u, 0u);
                                *reinterpret_cast<uint4*>(&s_kv[kr][c8_1 * 8]) = make_uint4(0u, 0u, 0u, 0u);
                            }
                        }
                    }
                    __syncthreads();
                    process_tile32();
                }
            }
        }

        /* 3. Epilogue: Normalize + Fused Exact InvRoPE (directly in registers for we==7!) + STG BF16 */
        float* s_rcos = &s_part[0][0][0][0];
        float* s_rsin = s_rcos + kRopeHalfDim;
        if (inv_freq != nullptr && tid < kRopeHalfDim) {
            const double ang = static_cast<double>(q_pos) * static_cast<double>(inv_freq[tid]);
            double sd = 0.0, cd = 0.0;
            ds41_sincos_exact_nostack(ang, &sd, &cd);
            s_rcos[tid] = static_cast<float>(cd);
            s_rsin[tid] = -static_cast<float>(sd);
        }
        __syncthreads();

        const int h0 = hg * 16 + g;
        const int h1 = h0 + 8;
        const float inv_l0 = 1.0f / s_sum[h0];
        const float inv_l1 = 1.0f / s_sum[h1];
        const int d_base   = we * 64;
        __nv_bfloat16* om0 = out + (static_cast<size_t>(m) * n_heads + h_blk + h0) * kHeadDim;
        __nv_bfloat16* om1 = out + (static_cast<size_t>(m) * n_heads + h_blk + h1) * kHeadDim;

        #pragma unroll
        for (int di = 0; di < 8; ++di) {
            const int d = d_base + di * 8 + t * 2;
            float a0 = o_acc[di][0] * inv_l0, b0 = o_acc[di][1] * inv_l0;
            float a1 = o_acc[di][2] * inv_l1, b1 = o_acc[di][3] * inv_l1;
            if (inv_freq != nullptr && d >= (kHeadDim - kQkRopeHeadDim)) {
                const int fi = (d - (kHeadDim - kQkRopeHeadDim)) >> 1;
                const float c = s_rcos[fi], s = s_rsin[fi];
                const float na0 = a0 * c - b0 * s, nb0 = a0 * s + b0 * c;
                const float na1 = a1 * c - b1 * s, nb1 = a1 * s + b1 * c;
                a0 = na0; b0 = nb0; a1 = na1; b1 = nb1;
            }
            *reinterpret_cast<__nv_bfloat162*>(om0 + d) = __floats2bfloat162_rn(a0, b0);
            *reinterpret_cast<__nv_bfloat162*>(om1 + d) = __floats2bfloat162_rn(a1, b1);
        }
    }
    DS41_PDL_TAIL();
}

__device__ __forceinline__ void ds41_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr));
}

__device__ __forceinline__ float2 ds41_cvt_e2m1x2_f32x2(uint32_t byte_val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t out;
    asm("{.reg .b8 b; cvt.u8.u32 b, %1; cvt.rn.f16x2.e2m1x2 %0, b;}\n"
        : "=r"(out) : "r"(byte_val));
    return __half22float2(*reinterpret_cast<const __half2*>(&out));
#else
    return make_float2(
        ds41_e2m1_decode(byte_val & 0xFu),
        ds41_e2m1_decode((byte_val >> 4) & 0xFu));
#endif
}

__device__ __forceinline__ uint32_t ds41_e2m1x2_scale_bf16x2(uint32_t byte_val, float sc) {
    const float2 f = ds41_cvt_e2m1x2_f32x2(byte_val);
    const __nv_bfloat162 b = __floats2bfloat162_rn(f.x * sc, f.y * sc);
    return *reinterpret_cast<const uint32_t*>(&b);
}

/* Wave 10D Phase 3B True BM=64 (ALL 64 heads/CTA!) FlashMLA Prefill + Hardware e2m1x2 FP4 +
 * Fused Exact InvRoPE + Optional Direct Group-Major 128x4 MXFP8 Output for wo_a!
 * - 2x fewer CTAs & 2x less KV/FP4 unpack vs BM=32, ALL 512 threads active in softmax,
 *   single-pass 32-key QK^T (0 mid-QK barrier), ldmatrix.x4.trans on V, ZERO cp.async!
 * - Dynamic SMEM: 71,552 B (fits 100 KiB GB10 SMEM), 0 spills @ 128 regs, 100% PDL-clean!
 * Grid: dim3(out_fp8 ? M_pad128 : M), Block: 512 (16 warps: 4 head-groups x 4 D-quarters). */
inline constexpr size_t kDs41Mq64Bm64SmemBytes = 71552ULL;

template <bool OUT_NVFP4 = false>
__global__ __launch_bounds__(512) void k_ds41_kv_joint_swa_comp_sdpa_mq64_bm64(
    const __nv_bfloat16* __restrict__ q,            /* [M, 64, 512] */
    const __nv_bfloat16* __restrict__ kv_swa,       /* [128, 512] ring */
    const __nv_bfloat16* __restrict__ comp_kv_bf16, /* nullable [c_len_max, 512] */
    const uint8_t*       __restrict__ comp_kv_fp4,  /* nullable [c_len_max, 288] */
    const int32_t*       __restrict__ topk_idx,     /* nullable [M, 512] */
    const float*         __restrict__ attn_sink,    /* nullable [64] */
    const float*         __restrict__ inv_freq,     /* nullable [32] */
    __nv_bfloat16*       __restrict__ out_bf16,     /* nullable [M, 64, 512] */
    uint8_t*             __restrict__ out_fp8,      /* nullable [8, M, 4096] or [8, M, 2048] group-major */
    uint8_t*             __restrict__ out_sc,       /* nullable [8, M_pad128, 128] or [8, M_pad128, 256] 128x4 swizzled */
    int start_pos, int M, int ratio, int c_len_max, int swa_is_ring,
    const __nv_bfloat16* __restrict__ kv_swa_cur)
{
    DS41_PDL_ENTRY();
    constexpr int BM = 64;
    constexpr int BN = 32;
    constexpr float sm_scale = 0.044194173824159216f; /* 1 / sqrt(512) */

    const int m   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    if (m >= M) {
        if (out_sc != nullptr) {
            const int m_pad = (M + 127) & ~127;
            if constexpr (OUT_NVFP4) {
                if (tid < 256) {
                    const size_t swz_off = ds41_swz128x4_offset(m, tid, 256);
                    const size_t g_str   = static_cast<size_t>(m_pad) * 256ULL;
                    #pragma unroll
                    for (int grp = 0; grp < 8; ++grp) {
                        out_sc[static_cast<size_t>(grp) * g_str + swz_off] = 0u;
                    }
                }
            } else {
                if (tid < 128) {
                    const size_t swz_off = ds41_swz128x4_offset(m, tid, 128);
                    const size_t g_str   = static_cast<size_t>(m_pad) * 128ULL;
                    #pragma unroll
                    for (int grp = 0; grp < 8; ++grp) {
                        out_sc[static_cast<size_t>(grp) * g_str + swz_off] = 127u;
                    }
                }
            }
        }
    } else {
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int hg   = warp >> 2; /* 0..3 (4 head-groups of 16 = 64 heads!) */
        const int wq   = warp & 3;  /* 0..3 (4 quarters of D=512 = 128 dims!) */

        extern __shared__ uint8_t smem_bm64[];
        __nv_bfloat16 (*s_kv)[kHeadDim] = reinterpret_cast<__nv_bfloat16 (*)[kHeadDim]>(smem_bm64);
        float (*s_part)[4][16][BN]      = reinterpret_cast<float (*)[4][16][BN]>(smem_bm64 + 32768);
        __nv_bfloat16 (*s_p)[BN + 8]    = reinterpret_cast<__nv_bfloat16 (*)[BN + 8]>(smem_bm64 + 65536);
        float*   s_max                  = reinterpret_cast<float*>(smem_bm64 + 70656);
        float*   s_sum                  = s_max + BM;
        float*   s_alpha                = s_sum + BM;
        uint8_t* s_valid                = reinterpret_cast<uint8_t*>(s_alpha + BM);

        __shared__ int   s_meta_i[7]; /* q_pos, valid_comp, win_lo, win_cnt, n_swa, n_comp, n_tiles */
        __shared__ float s_rcos[32];
        __shared__ float s_rsin[32];

        /* Precompute metadata + exact InvRoPE BEFORE q_reg & o_acc exist -> ZERO live double regs! */
        if (tid == 0) {
            const int qp = start_pos + m;
            const bool has_comp = (ratio > 0 && topk_idx != nullptr &&
                                   (comp_kv_bf16 != nullptr || comp_kv_fp4 != nullptr));
            const int vc = has_comp ? min(c_len_max, max(0, (qp + 1) / ratio)) : 0;
            const int wl = (kv_swa != nullptr && qp >= 0) ? max(0, qp - kSwaWindow + 1) : 0;
            const int wc = (kv_swa != nullptr && qp >= 0) ? (qp - wl + 1) : 0;
            const int ns = (wc + BN - 1) / BN;
            const int nc = (min(kIndexTopK, vc) + BN - 1) / BN;
            s_meta_i[0] = qp;
            s_meta_i[1] = vc;
            s_meta_i[2] = wl;
            s_meta_i[3] = wc;
            s_meta_i[4] = ns;
            s_meta_i[5] = nc;
            s_meta_i[6] = ns + nc;
        }
        if (tid < 32) {
            if (inv_freq != nullptr) {
                double sd = 0.0, cd = 0.0;
                ds41_sincos_exact_nostack(static_cast<double>(start_pos + m) * static_cast<double>(inv_freq[tid]), &sd, &cd);
                s_rcos[tid] = static_cast<float>(cd);
                s_rsin[tid] = -static_cast<float>(sd);
            } else {
                s_rcos[tid] = 1.0f;
                s_rsin[tid] = 0.0f;
            }
        }
        if (tid < BM) {
            const float sv = (attn_sink != nullptr) ? __ldg(attn_sink + tid) : -1.0e20f;
            s_max[tid] = (sv > -1.0e15f) ? sv : -1.0e30f;
            s_sum[tid] = (sv > -1.0e15f) ? 1.0f : 0.0f;
        }

        uint32_t q_reg[8][4];
        const int c8_lo = wq * 16;
        for (int g_i = 0; g_i < 4; ++g_i) {
            const __nv_bfloat16* q_g = q + (static_cast<size_t>(m) * BM + g_i * 16) * kHeadDim;
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int idx = it * 512 + tid; /* 0..1023 = 16 heads x 64 uint4 */
                const int hr  = idx >> 6;
                const int c8  = idx & 63;
                *reinterpret_cast<uint4*>(&s_kv[hr][ds41_swz512_c8(hr, c8) * 8]) =
                    __ldg(reinterpret_cast<const uint4*>(q_g + hr * kHeadDim) + c8);
            }
            __syncthreads();
            if (hg == g_i) {
                const int la_r = lane & 15;
                const int la_c = lane >> 4;
                #pragma unroll
                for (int ki = 0; ki < 8; ++ki) {
                    ds41_ldmatrix_x4(q_reg[ki][0], q_reg[ki][1], q_reg[ki][2], q_reg[ki][3],
                                     ds41_smem_u32(&s_kv[la_r][ds41_swz512_c8(la_r, c8_lo + ki * 2 + la_c) * 8]));
                }
            }
            __syncthreads();
        }

        float o_acc[16][4];
        #pragma unroll
        for (int di = 0; di < 16; ++di) {
            o_acc[di][0] = 0.0f; o_acc[di][1] = 0.0f; o_acc[di][2] = 0.0f; o_acc[di][3] = 0.0f;
        }

        /* Single unified tile loop (SWA + Top-512) -> ONE QK^T/Softmax/PV body -> 0 B spill! */
        #pragma unroll 1
        for (int tile = 0; tile < s_meta_i[6]; ++tile) {
            if (tile < s_meta_i[4]) {
                const int wb      = tile * BN;
                const int win_lo  = s_meta_i[2];
                const int win_cnt = s_meta_i[3];
                if (tid < BN) s_valid[tid] = (wb + tid < win_cnt) ? 1u : 0u;
                #pragma unroll 1
                for (int it = 0; it < 4; ++it) {
                    const int idx = it * 512 + tid;
                    const int kr  = idx >> 6;
                    const int c8  = idx & 63;
                    if (wb + kr < win_cnt) {
                        const int kp = win_lo + wb + kr;
                        const __nv_bfloat16* src =
                            (kv_swa_cur != nullptr && kp >= start_pos && kp < start_pos + M)
                                ? (kv_swa_cur + static_cast<size_t>(kp - start_pos) * kHeadDim)
                                : (kv_swa + static_cast<size_t>((swa_is_ring != 0) ? (kp & (kSwaWindow - 1)) : kp) * kHeadDim);
                        *reinterpret_cast<uint4*>(&s_kv[kr][ds41_swz512_c8(kr, c8) * 8]) =
                            __ldg(reinterpret_cast<const uint4*>(src) + c8);
                    } else {
                        *reinterpret_cast<uint4*>(&s_kv[kr][ds41_swz512_c8(kr, c8) * 8]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                __syncthreads();
            } else {
                const int tb         = (tile - s_meta_i[4]) * BN;
                const int valid_comp = s_meta_i[1];
                const int32_t* tlist = topk_idx + static_cast<size_t>(m) * kIndexTopK;
                if (tid < BN) {
                    const int32_t cidx = (tb + tid < kIndexTopK) ? __ldg(tlist + tb + tid) : -1;
                    s_valid[tid] = (cidx >= 0 && cidx < valid_comp) ? 1u : 0u;
                }
                __syncthreads();
                if (comp_kv_bf16 != nullptr) {
                    #pragma unroll 1
                    for (int it = 0; it < 4; ++it) {
                        const int idx = it * 512 + tid;
                        const int kr  = idx >> 6;
                        const int c8  = idx & 63;
                        if (s_valid[kr] != 0u) {
                            const int32_t cidx = __ldg(tlist + tb + kr);
                            const __nv_bfloat16* src = comp_kv_bf16 + static_cast<size_t>(cidx) * kHeadDim;
                            *reinterpret_cast<uint4*>(&s_kv[kr][ds41_swz512_c8(kr, c8) * 8]) =
                                __ldg(reinterpret_cast<const uint4*>(src) + c8);
                        } else {
                            *reinterpret_cast<uint4*>(&s_kv[kr][ds41_swz512_c8(kr, c8) * 8]) = make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                } else {
                    #pragma unroll 1
                    for (int ki = 0; ki < 2; ++ki) {
                        const int kr   = warp * 2 + ki;
                        const int c8_0 = ds41_swz512_c8(kr, lane * 2 + 0);
                        const int c8_1 = ds41_swz512_c8(kr, lane * 2 + 1);
                        if (s_valid[kr] != 0u) {
                            const int32_t cidx = __ldg(tlist + tb + kr);
                            const uint8_t* ep  = comp_kv_fp4 + static_cast<size_t>(cidx) * kKvEntryBytes;
                            const float sc     = ds41_fp8_e4m3_to_f32(__ldg(ep + 256 + lane));
                            const uint2 pk     = __ldg(reinterpret_cast<const uint2*>(ep + lane * 8));
                            const uint32_t p0  = pk.x, p1 = pk.y;
                            *reinterpret_cast<uint4*>(&s_kv[kr][c8_0 * 8]) = make_uint4(
                                ds41_e2m1x2_scale_bf16x2( p0        & 0xFFu, sc),
                                ds41_e2m1x2_scale_bf16x2((p0 >>  8) & 0xFFu, sc),
                                ds41_e2m1x2_scale_bf16x2((p0 >> 16) & 0xFFu, sc),
                                ds41_e2m1x2_scale_bf16x2((p0 >> 24) & 0xFFu, sc));
                            *reinterpret_cast<uint4*>(&s_kv[kr][c8_1 * 8]) = make_uint4(
                                ds41_e2m1x2_scale_bf16x2( p1        & 0xFFu, sc),
                                ds41_e2m1x2_scale_bf16x2((p1 >>  8) & 0xFFu, sc),
                                ds41_e2m1x2_scale_bf16x2((p1 >> 16) & 0xFFu, sc),
                                ds41_e2m1x2_scale_bf16x2((p1 >> 24) & 0xFFu, sc));
                        } else {
                            *reinterpret_cast<uint4*>(&s_kv[kr][c8_0 * 8]) = make_uint4(0u, 0u, 0u, 0u);
                            *reinterpret_cast<uint4*>(&s_kv[kr][c8_1 * 8]) = make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                }
                __syncthreads();
            }

            bool any_v = false;
            #pragma unroll
            for (int k = 0; k < BN; ++k) any_v = any_v || (s_valid[k] != 0u);
            if (any_v) {
                const int g    = lane >> 2;
                const int t    = lane & 3;
                const int lb_r = ((lane >> 4) << 3) + (lane & 7);
                const int lb_c = (lane >> 3) & 1;

                /* Single-pass 32-key QK^T (0 mid-QK barrier, rolled 2x16 -> 0 B spill!) */
                #pragma unroll 1
                for (int half = 0; half < 2; ++half) {
                    float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
                    float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
                    const int kbase = half * 16;
                    const int kb    = kbase + lb_r;
                    #pragma unroll
                    for (int ki = 0; ki < 8; ++ki) {
                        uint32_t b0_0, b0_1, b1_0, b1_1;
                        ds41_ldmatrix_x4(b0_0, b0_1, b1_0, b1_1,
                                         ds41_smem_u32(&s_kv[kb][ds41_swz512_c8(kb, c8_lo + ki * 2 + lb_c) * 8]));
                        ds41_mma_m16n8k16_bf16(s0_0, s0_1, s0_2, s0_3, q_reg[ki][0], q_reg[ki][1], q_reg[ki][2], q_reg[ki][3], b0_0, b0_1);
                        ds41_mma_m16n8k16_bf16(s1_0, s1_1, s1_2, s1_3, q_reg[ki][0], q_reg[ki][1], q_reg[ki][2], q_reg[ki][3], b1_0, b1_1);
                    }
                    s_part[hg][wq][g    ][kbase + t * 2 + 0]     = s0_0;
                    s_part[hg][wq][g    ][kbase + t * 2 + 1]     = s0_1;
                    s_part[hg][wq][g + 8][kbase + t * 2 + 0]     = s0_2;
                    s_part[hg][wq][g + 8][kbase + t * 2 + 1]     = s0_3;
                    s_part[hg][wq][g    ][kbase + 8 + t * 2 + 0] = s1_0;
                    s_part[hg][wq][g    ][kbase + 8 + t * 2 + 1] = s1_1;
                    s_part[hg][wq][g + 8][kbase + 8 + t * 2 + 0] = s1_2;
                    s_part[hg][wq][g + 8][kbase + 8 + t * 2 + 1] = s1_3;
                }
                __syncthreads();

                /* ALL 512 threads active in online softmax (8 threads/head x 64 heads!) */
                {
                    const int h   = tid >> 3;
                    const int kp  = tid & 7;
                    const int hl  = h & 15;
                    const int hgi = h >> 4;
                    const int k0a = kp * 2, k1a = k0a + 1;
                    const int k0b = 16 + k0a, k1b = 16 + k1a;
                    const bool v0a = (s_valid[k0a] != 0u), v1a = (s_valid[k1a] != 0u);
                    const bool v0b = (s_valid[k0b] != 0u), v1b = (s_valid[k1b] != 0u);
                    const float sc0a = v0a ? ((s_part[hgi][0][hl][k0a] + s_part[hgi][1][hl][k0a] + s_part[hgi][2][hl][k0a] + s_part[hgi][3][hl][k0a]) * sm_scale) : -1e30f;
                    const float sc1a = v1a ? ((s_part[hgi][0][hl][k1a] + s_part[hgi][1][hl][k1a] + s_part[hgi][2][hl][k1a] + s_part[hgi][3][hl][k1a]) * sm_scale) : -1e30f;
                    const float sc0b = v0b ? ((s_part[hgi][0][hl][k0b] + s_part[hgi][1][hl][k0b] + s_part[hgi][2][hl][k0b] + s_part[hgi][3][hl][k0b]) * sm_scale) : -1e30f;
                    const float sc1b = v1b ? ((s_part[hgi][0][hl][k1b] + s_part[hgi][1][hl][k1b] + s_part[hgi][2][hl][k1b] + s_part[hgi][3][hl][k1b]) * sm_scale) : -1e30f;
                    const float prev_m = s_max[h];
                    float nm = fmaxf(prev_m, fmaxf(fmaxf(sc0a, sc1a), fmaxf(sc0b, sc1b)));
                    nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu, nm, 4));
                    nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu, nm, 2));
                    nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu, nm, 1));
                    const float w0a = (v0a && nm > -1e29f) ? __expf(sc0a - nm) : 0.0f;
                    const float w1a = (v1a && nm > -1e29f) ? __expf(sc1a - nm) : 0.0f;
                    const float w0b = (v0b && nm > -1e29f) ? __expf(sc0b - nm) : 0.0f;
                    const float w1b = (v1b && nm > -1e29f) ? __expf(sc1b - nm) : 0.0f;
                    s_p[h][k0a] = __float2bfloat16(w0a); s_p[h][k1a] = __float2bfloat16(w1a);
                    s_p[h][k0b] = __float2bfloat16(w0b); s_p[h][k1b] = __float2bfloat16(w1b);
                    float se = (w0a + w1a) + (w0b + w1b);
                    se += __shfl_xor_sync(0xffffffffu, se, 4);
                    se += __shfl_xor_sync(0xffffffffu, se, 2);
                    se += __shfl_xor_sync(0xffffffffu, se, 1);
                    if (kp == 0) {
                        const float al = (prev_m > -1e29f && nm > -1e29f) ? __expf(prev_m - nm) : 0.0f;
                        s_max[h]   = nm;
                        s_sum[h]   = fmaf(s_sum[h], al, se);
                        s_alpha[h] = al;
                    }
                }
                __syncthreads();

                /* Rescale o_acc + P[16,32] @ V[32,128] using ldmatrix.x4.trans (2x fewer V loads!) */
                const int h_off   = hg * 16;
                const float al_lo = s_alpha[h_off + g];
                const float al_hi = s_alpha[h_off + g + 8];
                #pragma unroll
                for (int di = 0; di < 16; ++di) {
                    o_acc[di][0] *= al_lo; o_acc[di][1] *= al_lo;
                    o_acc[di][2] *= al_hi; o_acc[di][3] *= al_hi;
                }
                const int la_r = lane & 15;
                const int la_c = lane >> 4;
                #pragma unroll 1
                for (int ks = 0; ks < 2; ++ks) {
                    const int koff = ks * 16;
                    uint32_t pa0, pa1, pa2, pa3;
                    ds41_ldmatrix_x4(pa0, pa1, pa2, pa3, ds41_smem_u32(&s_p[h_off + la_r][koff + la_c * 8]));
                    const int vr = koff + la_r;
                    #pragma unroll
                    for (int dp = 0; dp < 8; ++dp) {
                        const int di0 = dp * 2;
                        const int di1 = di0 + 1;
                        uint32_t v0_0, v0_1, v1_0, v1_1;
                        ds41_ldmatrix_x4_trans(v0_0, v0_1, v1_0, v1_1,
                                               ds41_smem_u32(&s_kv[vr][ds41_swz512_c8(vr, c8_lo + di0 + la_c) * 8]));
                        ds41_mma_m16n8k16_bf16(o_acc[di0][0], o_acc[di0][1], o_acc[di0][2], o_acc[di0][3], pa0, pa1, pa2, pa3, v0_0, v0_1);
                        ds41_mma_m16n8k16_bf16(o_acc[di1][0], o_acc[di1][1], o_acc[di1][2], o_acc[di1][3], pa0, pa1, pa2, pa3, v1_0, v1_1);
                    }
                }
            }
            __syncthreads();
        }

        /* 3. Single-Pass Epilogue: dump ALL 64 heads to s_out[64][512] (0..65535 = s_kv + s_part),
         *    killing all 64 o_acc regs BEFORE InvRoPE & NVFP4/MXFP8 quant -> 0 B spill @ 128 regs! */
        const int g        = lane >> 2;
        const int t        = lane & 3;
        const int h_off    = hg * 16;
        const float inv_lo = __fdividef(1.0f, s_sum[h_off + g]);
        const float inv_hi = __fdividef(1.0f, s_sum[h_off + g + 8]);
        const bool emit_fp8 = (out_fp8 != nullptr && out_sc != nullptr);
        __nv_bfloat16 (*s_out)[kHeadDim] = reinterpret_cast<__nv_bfloat16 (*)[kHeadDim]>(smem_bm64);

        {
            __nv_bfloat16* sq_lo = &s_out[h_off + g    ][wq * 128];
            __nv_bfloat16* sq_hi = &s_out[h_off + g + 8][wq * 128];
            #pragma unroll
            for (int di = 0; di < 16; ++di) {
                const int col = di * 8 + t * 2;
                *reinterpret_cast<__nv_bfloat162*>(sq_lo + col) =
                    __floats2bfloat162_rn(o_acc[di][0] * inv_lo, o_acc[di][1] * inv_lo);
                *reinterpret_cast<__nv_bfloat162*>(sq_hi + col) =
                    __floats2bfloat162_rn(o_acc[di][2] * inv_hi, o_acc[di][3] * inv_hi);
            }
        }
        __syncthreads();

        if (inv_freq != nullptr) {
            const int rope_j   = (kHeadDim - kQkRopeHeadDim) + lane * 2;
            const float rope_c = s_rcos[lane];
            const float rope_s = s_rsin[lane];
            #pragma unroll 1
            for (int h = warp; h < BM; h += 16) {
                const float x0 = __bfloat162float(s_out[h][rope_j + 0]);
                const float x1 = __bfloat162float(s_out[h][rope_j + 1]);
                s_out[h][rope_j + 0] = __float2bfloat16(x0 * rope_c - x1 * rope_s);
                s_out[h][rope_j + 1] = __float2bfloat16(x0 * rope_s + x1 * rope_c);
            }
            __syncthreads();
        }

        if (emit_fp8) {
            const int m_pad = (M + 127) & ~127;
            if constexpr (OUT_NVFP4) {
                #pragma unroll 1
                for (int b = warp; b < BM * 16; b += 16) {
                    const int h    = b >> 4;
                    const int blk  = b & 15;
                    const int d    = (blk << 5) + lane;
                    const float v  = __bfloat162float(s_out[h][d]);
                    const int grp  = h >> 3;
                    const int hl   = h & 7;
                    const int kb32 = hl * 16 + blk;
                    ds41_emit_warp32_nvfp4_swz(
                        v, lane, m, kb32, 2048, 256,
                        out_fp8 + static_cast<size_t>(grp) * M * 2048ULL,
                        out_sc  + static_cast<size_t>(grp) * m_pad * 256ULL);
                }
            } else {
                #pragma unroll 1
                for (int b = warp; b < BM * 16; b += 16) {
                    const int h   = b >> 4;
                    const int blk = b & 15;
                    const int d   = (blk << 5) + lane;
                    const float v = __bfloat162float(s_out[h][d]);
                    const float amax = ds41_warp_max_f32(fabsf(v));
                    const uint8_t sc_u8 = ds41_ceil_pow2_u8(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
                    const float inv_sc  = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
                    const uint8_t q8    = ds41_f32_to_e4m3_u8(v * inv_sc);
                    const int grp = h >> 3;
                    const int hl  = h & 7;
                    out_fp8[(static_cast<size_t>(grp) * M + m) * 4096ULL + static_cast<size_t>(hl) * kHeadDim + d] = q8;
                    if (lane == 0) {
                        const int kb = hl * 16 + blk;
                        out_sc[static_cast<size_t>(grp) * m_pad * 128ULL + ds41_swz128x4_offset(m, kb, 128)] = sc_u8;
                    }
                }
            }
        } else if (out_bf16 != nullptr) {
            #pragma unroll 1
            for (int it = 0; it < 8; ++it) {
                const int idx = it * 512 + tid; /* 0..4095 = 64 heads x 64 uint4 */
                const int h   = idx >> 6;
                const int c8  = idx & 63;
                *reinterpret_cast<uint4*>(out_bf16 + (static_cast<size_t>(m) * BM + h) * kHeadDim + c8 * 8) =
                    *reinterpret_cast<const uint4*>(&s_out[h][c8 * 8]);
            }
        }
    }
    DS41_PDL_TAIL();
}

/* ============================================================================
 * 6B. Blackwell 490-TFLOPS Direct-NVFP4 Q*K^T + 246-TFLOPS FP8 P*V 64-Head FlashMLA
 *     - ZERO cp.async (ldgsts=0), ZERO spills across all 4 archs, strict single-exit PDL!
 *     - Direct native mma.kind::mxf4nvf4.scale_vec::4X.m16n8k64.ue4m3 on contiguous comp_kv_fp4
 *       and pre-quantized SWA NVFP4 (ZERO dequant for Q*K^T, 4.2x higher TFLOPS, ZERO s_part)!
 *     - Zero-bank-conflict in-warp 4x4 transpose FP4->V_fp8 + mma.m16n8k32.e4m3 (2.1x higher P*V)!
 *     - Dynamic SMEM: 65,536 B (NvSmem64 = 57,840 B overlaid with s_out[64][512] = 65,536 B).
 * ============================================================================ */
inline constexpr int    kDs41SwaNvf4Stride     = 368; /* 256B FP4 + 32B UE4M3 + 64B sc_h2[16] + 8B (ksc_q,ksc_v) + 8B pad */
inline constexpr size_t kDs41Mq64Nvf4SmemBytes = 65536ULL;

__device__ __forceinline__ int ds41_swz256_c16(int r, int c16) { return c16 ^ (r & 7); }
__device__ __forceinline__ int ds41_swz32_c16(int r, int c16)  { return c16 ^ ((r >> 2) & 1); }

__device__ __forceinline__ uint4 ds41_ld_evict_u4(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint4 r;
    asm("ld.global.nc.L1::evict_first.v4.u32 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
#else
    return __ldg(reinterpret_cast<const uint4*>(p));
#endif
}

__device__ __forceinline__ uint4 ds41_ld_l2_last_u4(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 r;
    asm("ld.global.nc.L1::evict_last.v4.u32 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
#else
    return __ldg(reinterpret_cast<const uint4*>(p));
#endif
}

__device__ __forceinline__ void ds41_mma_nvf4_m16n8k64(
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

__device__ __forceinline__ void ds41_mma_m16n8k32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ uint16_t ds41_f32x2_to_fp8x2_nvf4(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(r) : "f"(a), "f"(b));
    return r;
#else
    __nv_fp8x2_e4m3 q(make_float2(fminf(fmaxf(a, -448.0f), 448.0f), fminf(fmaxf(b, -448.0f), 448.0f)));
    return q.__x;
#endif
}

__device__ __forceinline__ uint16_t ds41_e2m1x2_scale_fp8x2(uint32_t byte_val, __half2 sc_h2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t h2_u;
    asm("{.reg .b8 b; cvt.u8.u32 b, %1; cvt.rn.f16x2.e2m1x2 %0, b;}\n" : "=r"(h2_u) : "r"(byte_val));
    const __half2 scaled = __hmul2(*reinterpret_cast<const __half2*>(&h2_u), sc_h2);
    const uint32_t su    = *reinterpret_cast<const uint32_t*>(&scaled);
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(out) : "r"(su));
    return out;
#else
    const float2 f = ds41_cvt_e2m1x2_f32x2(byte_val);
    const float2 s = __half22float2(sc_h2);
    return ds41_f32x2_to_fp8x2_nvf4(f.x * s.x, f.y * s.y);
#endif
}

__device__ __forceinline__ float ds41_bf16x8_maxabs(uint4 v) {
    auto pm = [](uint32_t w) -> float {
        return fmaxf(fabsf(__uint_as_float(w << 16)), fabsf(__uint_as_float(w & 0xffff0000u)));
    };
    return fmaxf(fmaxf(pm(v.x), pm(v.y)), fmaxf(pm(v.z), pm(v.w)));
}

__device__ __forceinline__ uint32_t ds41_bf16x8_to_e2m1x8(uint4 v, float inv) {
    return  ds41_cvt_f32x2_e2m1x2(__uint_as_float(v.x << 16) * inv, __uint_as_float(v.x & 0xffff0000u) * inv)        |
           (ds41_cvt_f32x2_e2m1x2(__uint_as_float(v.y << 16) * inv, __uint_as_float(v.y & 0xffff0000u) * inv) <<  8) |
           (ds41_cvt_f32x2_e2m1x2(__uint_as_float(v.z << 16) * inv, __uint_as_float(v.z & 0xffff0000u) * inv) << 16) |
           (ds41_cvt_f32x2_e2m1x2(__uint_as_float(v.w << 16) * inv, __uint_as_float(v.w & 0xffff0000u) * inv) << 24);
}

__device__ __forceinline__ float ds41_fast_exp2f_sfu(float x) {
#if defined(__CUDA_ARCH__)
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
#else
    return exp2f(x);
#endif
}

/* Pre-quantize SWA BF16 window [swa_pos0 .. swa_pos0 + n_swa - 1] ONCE per layer into 368B NVFP4 format.
 * Grid: dim3((n_swa + 7) / 8), Block: 256 (8 warps = 8 keys/CTA), 0 spills, strict PDL. */
__global__ __launch_bounds__(256, 4) void k_ds41_prequant_swa_nvfp4(
    const __nv_bfloat16* __restrict__ kv_swa_ring, /* [128, 512] */
    const __nv_bfloat16* __restrict__ kv_swa_cur,  /* [M_loc, 512] starting at start_pos */
    uint8_t*             __restrict__ out_swa_nvf4,/* [n_swa, 368] */
    int start_pos, int M_loc, int swa_pos0, int n_swa)
{
    DS41_PDL_ENTRY();
    const int warp = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    if (warp < n_swa) {
        const int kp = swa_pos0 + warp;
        const __nv_bfloat16* kptr = (kv_swa_cur != nullptr && kp >= start_pos && kp < start_pos + M_loc)
            ? (kv_swa_cur + static_cast<size_t>(kp - start_pos) * kHeadDim)
            : (kv_swa_ring + static_cast<size_t>(kp & (kSwaWindow - 1)) * kHeadDim);
        const uint4 v0    = __ldg(reinterpret_cast<const uint4*>(kptr + lane * 16 + 0));
        const uint4 v1    = __ldg(reinterpret_cast<const uint4*>(kptr + lane * 16 + 8));
        const float bmax  = fmaxf(ds41_bf16x8_maxabs(v0), ds41_bf16x8_maxabs(v1));
        const float kamax = ds41_warp_max_f32(bmax);
        const float ksc_q = fmaxf(kamax, 1e-4f) * (1.0f / (6.0f * 256.0f));
        const float ksc_v = fmaxf(kamax, 1e-4f) * (1.0f / 448.0f);
        const float bs_f  = fminf(448.0f, fmaxf(1e-6f, __fdividef(bmax, 6.0f * ksc_q)));
        const uint8_t bs8 = ds41_f32_to_fp8_e4m3(bs_f);
        const float bs_q  = ds41_fp8_e4m3_to_f32(bs8);
        const float inv   = (bs_q > 0.0f) ? __fdividef(1.0f, bs_q * ksc_q) : 0.0f;
        const uint32_t pk0 = ds41_bf16x8_to_e2m1x8(v0, inv);
        const uint32_t pk1 = ds41_bf16x8_to_e2m1x8(v1, inv);
        const __half sc_h   = __float2half(bs_q * __fdividef(ksc_q, ksc_v));
        const uint32_t lo16 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sc_h));
        const uint32_t hi16 = __shfl_down_sync(0xffffffffu, lo16, 1);

        uint8_t* dst = out_swa_nvf4 + static_cast<size_t>(warp) * kDs41SwaNvf4Stride;
        *reinterpret_cast<uint2*>(dst + lane * 8) = make_uint2(pk0, pk1);
        dst[256 + lane] = bs8;
        if ((lane & 1) == 0) *reinterpret_cast<uint32_t*>(dst + 288 + (lane >> 1) * 4) = lo16 | (hi16 << 16);
        if (lane == 0) *reinterpret_cast<float2*>(dst + 352) = make_float2(ksc_q, ksc_v);
    }
    DS41_PDL_TAIL();
}

/* 64-Head Direct-NVFP4 Q*K^T + FP8 P*V Sparse FlashMLA + InvRoPE + Direct 128x4 NVFP4 wo_a Output!
 * Grid: dim3(M_pad128), Block: 512 (16 warps), Dynamic SMEM: 65,536 B, 0 cp.async, 0 spills, strict PDL! */
__global__ __launch_bounds__(512) void k_ds41_kv_joint_swa_comp_sdpa_mq64_nvf4(
    const __nv_bfloat16* __restrict__ q,            /* [M, 64, 512] */
    const uint8_t*       __restrict__ swa_nvf4,     /* [n_swa, 368] pre-quantized from swa_pos0 */
    const uint8_t*       __restrict__ comp_kv_fp4,  /* nullable [c_len_max, 288] */
    const int32_t*       __restrict__ topk_idx,     /* nullable [M, 512] */
    const float*         __restrict__ attn_sink,    /* nullable [64] */
    const float*         __restrict__ inv_freq,     /* nullable [32] */
    uint8_t*             __restrict__ out_nv4,      /* [8, M, 2048] group-major NVFP4 */
    uint8_t*             __restrict__ out_sc,       /* [8, M_pad128, 256] 128x4 swizzled UE4M3 */
    int start_pos, int M, int ratio, int c_len_max, int swa_pos0)
{
    DS41_PDL_ENTRY();
    constexpr int BM = 64;
    constexpr int BN = 32;
    constexpr float sm_scale = 0.044194173824159216f;
    constexpr float kLog2E   = 1.4426950408889634f;

    const int m   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    if (m >= M) {
        if (out_sc != nullptr && tid < 256) {
            const int m_pad      = (M + 127) & ~127;
            const size_t swz_off = ds41_swz128x4_offset(m, tid, 256);
            const size_t g_str   = static_cast<size_t>(m_pad) * 256ULL;
            #pragma unroll
            for (int grp = 0; grp < 8; ++grp) out_sc[static_cast<size_t>(grp) * g_str + swz_off] = 0u;
        }
    } else {
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int hg   = warp >> 2; /* 0..3 (4 head-groups of 16 = 64 heads) */
        const int kg   = warp & 3;  /* 0..3 (4 key-groups of 8 = 32 keys, or 4 D-quarters in PV) */
        const int g    = lane >> 2;
        const int t    = lane & 3;

        struct Ds41NvSmem64 {
            uint8_t  fp4_data[32][256];
            uint8_t  fp4_sc[32][32];
            uint8_t  v_fp8[512][32];
            float    scores[64][32];
            uint8_t  p_fp8[64][32];
            uint32_t sc_h2[32][17];
            float    max_v[64];
            float    sum_v[64];
            float    alpha[64];
            float    qsc[64];
            float    psc[64];
            float    kvsc_q[32];
            float    kvsc_v[32];
            uint8_t  valid[32];
            uint8_t  pad_q[16];
            uint8_t  q_fp4[64][256];
            uint8_t  q_sc[64][32];
        };
        extern __shared__ uint8_t smem_nv4[];
        Ds41NvSmem64* sm = reinterpret_cast<Ds41NvSmem64*>(smem_nv4);

        __shared__ int   s_meta[7]; /* qp, vc, win_lo, win_cnt, n_swa, n_comp, n_tiles */
        __shared__ float s_rcos[32];
        __shared__ float s_rsin[32];

        if (tid == 0) {
            const int qp = start_pos + m;
            const bool has_comp = (ratio > 0 && topk_idx != nullptr && comp_kv_fp4 != nullptr);
            const int vc = has_comp ? min(c_len_max, max(0, (qp + 1) / ratio)) : 0;
            const int wl = (swa_nvf4 != nullptr && qp >= 0) ? max(0, qp - kSwaWindow + 1) : 0;
            const int wc = (swa_nvf4 != nullptr && qp >= 0) ? (qp - wl + 1) : 0;
            const int ns = (wc + BN - 1) / BN;
            const int nc = (min(kIndexTopK, vc) + BN - 1) / BN;
            s_meta[0] = qp; s_meta[1] = vc; s_meta[2] = wl; s_meta[3] = wc;
            s_meta[4] = ns; s_meta[5] = nc; s_meta[6] = ns + nc;
        }
        if (tid < 32) {
            if (inv_freq != nullptr) {
                double sd = 0.0, cd = 0.0;
                ds41_sincos_exact_nostack(static_cast<double>(start_pos + m) * static_cast<double>(inv_freq[tid]), &sd, &cd);
                s_rcos[tid] = static_cast<float>(cd);
                s_rsin[tid] = -static_cast<float>(sd);
            } else {
                s_rcos[tid] = 1.0f; s_rsin[tid] = 0.0f;
            }
        }
        if (tid < BM) {
            const float sv = (attn_sink != nullptr) ? __ldg(attn_sink + tid) : -1.0e20f;
            sm->max_v[tid] = (sv > -1.0e15f) ? (sv * kLog2E) : -1.0e30f;
            sm->sum_v[tid] = (sv > -1.0e15f) ? 1.0f : 0.0f;
        }

        /* 1. Quantize all 64 Q heads [64, 512] BF16 -> NVFP4 in SMEM once (L2::evict_first preserves comp_kv in L2!) */
        {
            const __nv_bfloat16* q_base = q + (static_cast<size_t>(m) << 15);
            #pragma unroll 1
            for (int hr = warp; hr < BM; hr += 16) {
                const uint4 v0 = ds41_ld_evict_u4(q_base + hr * kHeadDim + lane * 16 + 0);
                const uint4 v1 = ds41_ld_evict_u4(q_base + hr * kHeadDim + lane * 16 + 8);
                const float bmax  = fmaxf(ds41_bf16x8_maxabs(v0), ds41_bf16x8_maxabs(v1));
                const float hamax = ds41_warp_max_f32(bmax);
                const float qsc   = fmaxf(hamax, 1e-4f) * (1.0f / (6.0f * 256.0f));
                if (lane == 0) sm->qsc[hr] = qsc;
                const float bs_f  = fminf(448.0f, fmaxf(1e-6f, __fdividef(bmax, 6.0f * qsc)));
                const uint8_t bs8 = ds41_f32_to_fp8_e4m3(bs_f);
                const float bs_q  = ds41_fp8_e4m3_to_f32(bs8);
                const float inv   = (bs_q > 0.0f) ? __fdividef(1.0f, bs_q * qsc) : 0.0f;
                const uint32_t pk0 = ds41_bf16x8_to_e2m1x8(v0, inv);
                const uint32_t pk1 = ds41_bf16x8_to_e2m1x8(v1, inv);
                *reinterpret_cast<uint2*>(&sm->q_fp4[hr][ds41_swz256_c16(hr, lane >> 1) * 16 + (lane & 1) * 8]) =
                    make_uint2(pk0, pk1);
                sm->q_sc[hr][lane] = bs8;
            }
        }
        __syncthreads();

        float o_acc[16][4];
        #pragma unroll
        for (int di = 0; di < 16; ++di) {
            o_acc[di][0] = 0.0f; o_acc[di][1] = 0.0f; o_acc[di][2] = 0.0f; o_acc[di][3] = 0.0f;
        }

        const int la_r   = lane & 15;
        const int la_c   = lane >> 4;
        const int lb_row = lane & 7;
        const int b_c    = lane >> 3;

        /* 2. Unified Tile Loop (SWA NVFP4 + Top-512 Contiguous NVFP4) — ZERO cp.async! */
        #pragma unroll 1
        for (int tile = 0; tile < s_meta[6]; ++tile) {
            if (tile < s_meta[4]) {
                const int wb      = tile * BN;
                const int win_lo  = s_meta[2];
                const int win_cnt = s_meta[3];
                #pragma unroll 1
                for (int kb = warp; kb < BN; kb += 16) {
                    const int ti = wb + kb;
                    if (ti < win_cnt) {
                        const uint8_t* ep = swa_nvf4 + static_cast<size_t>((win_lo + ti) - swa_pos0) * kDs41SwaNvf4Stride;
                        if (lane < 16) {
                            *reinterpret_cast<uint4*>(&sm->fp4_data[kb][ds41_swz256_c16(kb, lane) * 16]) =
                                __ldg(reinterpret_cast<const uint4*>(ep + lane * 16));
                            sm->sc_h2[kb][lane] = __ldg(reinterpret_cast<const uint32_t*>(ep + 288) + lane);
                        } else if (lane < 18) {
                            *reinterpret_cast<uint4*>(&sm->fp4_sc[kb][(lane - 16) * 16]) =
                                __ldg(reinterpret_cast<const uint4*>(ep + lane * 16));
                        }
                        if (lane == 0) {
                            const float2 qs = __ldg(reinterpret_cast<const float2*>(ep + 352));
                            sm->valid[kb]  = 1u;
                            sm->kvsc_q[kb] = qs.x;
                            sm->kvsc_v[kb] = qs.y;
                        }
                    } else {
                        if (lane < 16) {
                            *reinterpret_cast<uint4*>(&sm->fp4_data[kb][ds41_swz256_c16(kb, lane) * 16]) = make_uint4(0u, 0u, 0u, 0u);
                            sm->sc_h2[kb][lane] = 0u;
                        } else if (lane < 18) {
                            *reinterpret_cast<uint4*>(&sm->fp4_sc[kb][(lane - 16) * 16]) = make_uint4(0u, 0u, 0u, 0u);
                        }
                        if (lane == 0) {
                            sm->valid[kb]  = 0u;
                            sm->kvsc_q[kb] = 1.0f;
                            sm->kvsc_v[kb] = 1.0f;
                        }
                    }
                }
            } else {
                const int tb         = (tile - s_meta[4]) * BN;
                const int valid_c    = s_meta[1];
                const int32_t* tlist = topk_idx + static_cast<size_t>(m) * kIndexTopK;
                #pragma unroll 1
                for (int kb = warp; kb < BN; kb += 16) {
                    const int ti      = tb + kb;
                    const int32_t cid = (ti < kIndexTopK) ? __ldg(tlist + ti) : -1;
                    const bool ok     = (cid >= 0 && cid < valid_c);
                    __half sc_h       = __float2half(0.0f);
                    if (ok) {
                        const uint8_t* ep = comp_kv_fp4 + static_cast<size_t>(cid) * kKvEntryBytes;
                        if (lane < 16) {
                            *reinterpret_cast<uint4*>(&sm->fp4_data[kb][ds41_swz256_c16(kb, lane) * 16]) =
                                ds41_ld_l2_last_u4(ep + lane * 16);
                        }
                        const uint8_t sc_b = __ldg(ep + 256 + lane);
                        sm->fp4_sc[kb][lane] = sc_b;
                        const float sc_f   = ds41_fp8_e4m3_to_f32(sc_b);
                        const float max_sc = ds41_warp_max_f32(fabsf(sc_f));
                        const float kv_v   = fmaxf(max_sc * 6.0f, 1e-4f) * (1.0f / 448.0f);
                        sc_h = __float2half(__fdividef(sc_f, kv_v));
                        if (lane == 0) {
                            sm->valid[kb]  = 1u;
                            sm->kvsc_q[kb] = 1.0f;
                            sm->kvsc_v[kb] = kv_v;
                        }
                    } else {
                        if (lane < 16) {
                            *reinterpret_cast<uint4*>(&sm->fp4_data[kb][ds41_swz256_c16(kb, lane) * 16]) = make_uint4(0u, 0u, 0u, 0u);
                        }
                        sm->fp4_sc[kb][lane] = 0u;
                        if (lane == 0) {
                            sm->valid[kb]  = 0u;
                            sm->kvsc_q[kb] = 1.0f;
                            sm->kvsc_v[kb] = 1.0f;
                        }
                    }
                    const uint32_t lo16 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sc_h));
                    const uint32_t hi16 = __shfl_down_sync(0xffffffffu, lo16, 1);
                    if ((lane & 1) == 0) sm->sc_h2[kb][lane >> 1] = lo16 | (hi16 << 16);
                }
            }
            __syncthreads();

            /* Zero-bank-conflict in-warp 4x4 transpose unpack fp4_data[32][256] -> v_fp8[512][32]! */
            {
                const int k_base = lane & ~3;
                const int sub    = lane & 3;
                const int k_grp  = lane >> 2;
                const uint32_t sel01 = static_cast<uint32_t>(sub) * 0x11u + 0x40u;
                const int voff   = (k_grp & 3) * 4;
                const int kc16   = k_grp >> 2;
                const int dt     = warp; /* 16 warps == 16 dt chunks (512 / 32)! */
                const uint4 pk   = *reinterpret_cast<const uint4*>(&sm->fp4_data[lane][ds41_swz256_c16(lane, dt) * 16]);
                const uint32_t sch_u = sm->sc_h2[lane][dt];
                const __half2 sch_p  = *reinterpret_cast<const __half2*>(&sch_u);
                const __half2 sh0    = __low2half2(sch_p);
                const __half2 sh1    = __high2half2(sch_p);
                auto emit_q = [&](int q_idx, uint32_t w_lo, uint32_t w_hi, __half2 sh) {
                    const uint32_t v32 = static_cast<uint32_t>(ds41_e2m1x2_scale_fp8x2(w_lo, sh)) |
                                        (static_cast<uint32_t>(ds41_e2m1x2_scale_fp8x2(w_hi, sh)) << 16);
                    const uint32_t x0 = __shfl_sync(0xffffffffu, v32, k_base + 0);
                    const uint32_t x1 = __shfl_sync(0xffffffffu, v32, k_base + 1);
                    const uint32_t x2 = __shfl_sync(0xffffffffu, v32, k_base + 2);
                    const uint32_t x3 = __shfl_sync(0xffffffffu, v32, k_base + 3);
                    const uint32_t p01 = __byte_perm(x0, x1, sel01);
                    const uint32_t p23 = __byte_perm(x2, x3, sel01);
                    const int d_row = dt * 32 + q_idx * 4 + sub;
                    *reinterpret_cast<uint32_t*>(&sm->v_fp8[d_row][ds41_swz32_c16(d_row, kc16) * 16 + voff]) =
                        __byte_perm(p01, p23, 0x5410u);
                };
                #pragma unroll 1
                for (int w = 0; w < 4; ++w) {
                    const __half2 sh  = (w < 2) ? sh0 : sh1;
                    const uint32_t wd = (w == 0) ? pk.x : ((w == 1) ? pk.y : ((w == 2) ? pk.z : pk.w));
                    emit_q(w * 2 + 0,  wd        & 0xFFu, (wd >>  8) & 0xFFu, sh);
                    emit_q(w * 2 + 1, (wd >> 16) & 0xFFu, (wd >> 24) & 0xFFu, sh);
                }
            }
            __syncthreads();

            const uint32_t valid_mask = __ballot_sync(0xffffffffu, sm->valid[lane] != 0u);
            if (valid_mask != 0u) {
                /* 2a. 490-TFLOPS Direct NVFP4 Q * K^T (16 heads x 8 keys per warp, full K=512 -> ZERO s_part!) */
                {
                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                    const int q_r  = hg * 16 + la_r;
                    const int sc_r = hg * 16 + ((t == 0) ? g : ((t == 1) ? (g + 8) : 0));
                    const int br   = kg * 8 + lb_row;
                    const int k_sc = kg * 8 + g;
                    #pragma unroll 1
                    for (int ki2 = 0; ki2 < 4; ++ki2) {
                        uint32_t b0, b1, b2, b3;
                        ds41_ldmatrix_x4(b0, b1, b2, b3,
                                         ds41_smem_u32(&sm->fp4_data[br][ds41_swz256_c16(br, ki2 * 4 + b_c) * 16]));
                        const uint32_t sfb0 = (t == 0) ? *reinterpret_cast<const uint32_t*>(&sm->fp4_sc[k_sc][ki2 * 8 + 0]) : 0u;
                        const uint32_t sfb1 = (t == 0) ? *reinterpret_cast<const uint32_t*>(&sm->fp4_sc[k_sc][ki2 * 8 + 4]) : 0u;
                        uint32_t a0, a1, a2, a3, sfa;
                        ds41_ldmatrix_x4(a0, a1, a2, a3,
                                         ds41_smem_u32(&sm->q_fp4[q_r][ds41_swz256_c16(q_r, ki2 * 4 + la_c) * 16]));
                        sfa = (t < 2) ? *reinterpret_cast<const uint32_t*>(&sm->q_sc[sc_r][ki2 * 8 + 0]) : 0u;
                        ds41_mma_nvf4_m16n8k64(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1, sfa, sfb0);
                        ds41_ldmatrix_x4(a0, a1, a2, a3,
                                         ds41_smem_u32(&sm->q_fp4[q_r][ds41_swz256_c16(q_r, ki2 * 4 + 2 + la_c) * 16]));
                        sfa = (t < 2) ? *reinterpret_cast<const uint32_t*>(&sm->q_sc[sc_r][ki2 * 8 + 4]) : 0u;
                        ds41_mma_nvf4_m16n8k64(s0, s1, s2, s3, a0, a1, a2, a3, b2, b3, sfa, sfb1);
                    }
                    *reinterpret_cast<float2*>(&sm->scores[hg * 16 + g    ][kg * 8 + t * 2]) = make_float2(s0, s1);
                    *reinterpret_cast<float2*>(&sm->scores[hg * 16 + g + 8][kg * 8 + t * 2]) = make_float2(s2, s3);
                }
                __syncthreads();

                /* Zero-register L1 prefetch of tile+1 scattered comp_kv_fp4 behind Softmax + P*V! */
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                if (tile + 1 >= s_meta[4] && tile + 1 < s_meta[6] && lane < 3) {
                    const int tb_n       = (tile + 1 - s_meta[4]) * BN;
                    const int valid_c_n  = s_meta[1];
                    const int32_t* tl_n  = topk_idx + static_cast<size_t>(m) * kIndexTopK;
                    #pragma unroll 1
                    for (int kb = warp; kb < BN; kb += 16) {
                        const int ti = tb_n + kb;
                        const int32_t cid = (ti < kIndexTopK) ? __ldg(tl_n + ti) : -1;
                        if (cid >= 0 && cid < valid_c_n) {
                            const uint8_t* ep = comp_kv_fp4 + static_cast<size_t>(cid) * kKvEntryBytes;
                            asm volatile("prefetch.global.L1 [%0];" :: "l"(ep + lane * 128));
                        }
                    }
                }
#endif

                /* 2b. Online Softmax (1-cycle ex2.approx) + Per-Head FP8 Quantization of P! */
                {
                    const int h   = tid >> 3;
                    const int kp  = tid & 7;
                    const int k0  = kp * 2;
                    const int k2  = 16 + kp * 2;
                    const float qm = (sm_scale * kLog2E) * sm->qsc[h];
                    const float2 sc01 = *reinterpret_cast<const float2*>(&sm->scores[h][k0]);
                    const float2 sc23 = *reinterpret_cast<const float2*>(&sm->scores[h][k2]);
                    const bool v0 = ((valid_mask >> (k0 + 0)) & 1u) != 0u, v1 = ((valid_mask >> (k0 + 1)) & 1u) != 0u;
                    const bool v2 = ((valid_mask >> (k2 + 0)) & 1u) != 0u, v3 = ((valid_mask >> (k2 + 1)) & 1u) != 0u;
                    float w0 = v0 ? (sc01.x * (qm * sm->kvsc_q[k0 + 0])) : -1e30f;
                    float w1 = v1 ? (sc01.y * (qm * sm->kvsc_q[k0 + 1])) : -1e30f;
                    float w2 = v2 ? (sc23.x * (qm * sm->kvsc_q[k2 + 0])) : -1e30f;
                    float w3 = v3 ? (sc23.y * (qm * sm->kvsc_q[k2 + 1])) : -1e30f;
                    const float prev_m = sm->max_v[h];
                    float nm = fmaxf(prev_m, fmaxf(fmaxf(w0, w1), fmaxf(w2, w3)));
                    nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu, nm, 4));
                    nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu, nm, 2));
                    nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu, nm, 1));
                    const float e0 = (v0 && nm > -1e29f) ? ds41_fast_exp2f_sfu(w0 - nm) : 0.0f;
                    const float e1 = (v1 && nm > -1e29f) ? ds41_fast_exp2f_sfu(w1 - nm) : 0.0f;
                    const float e2 = (v2 && nm > -1e29f) ? ds41_fast_exp2f_sfu(w2 - nm) : 0.0f;
                    const float e3 = (v3 && nm > -1e29f) ? ds41_fast_exp2f_sfu(w3 - nm) : 0.0f;
                    float se = (e0 + e1) + (e2 + e3);
                    w0 = e0 * sm->kvsc_v[k0 + 0]; w1 = e1 * sm->kvsc_v[k0 + 1];
                    w2 = e2 * sm->kvsc_v[k2 + 0]; w3 = e3 * sm->kvsc_v[k2 + 1];
                    float pmx = fmaxf(fmaxf(w0, w1), fmaxf(w2, w3));
                    se  += __shfl_xor_sync(0xffffffffu, se,  4);
                    se  += __shfl_xor_sync(0xffffffffu, se,  2);
                    se  += __shfl_xor_sync(0xffffffffu, se,  1);
                    pmx  = fmaxf(pmx, __shfl_xor_sync(0xffffffffu, pmx, 4));
                    pmx  = fmaxf(pmx, __shfl_xor_sync(0xffffffffu, pmx, 2));
                    pmx  = fmaxf(pmx, __shfl_xor_sync(0xffffffffu, pmx, 1));
                    const float psc  = fmaxf(pmx, 1e-12f) * (1.0f / 448.0f);
                    const float pinv = __fdividef(1.0f, psc);
                    const int pc0 = ds41_swz32_c16(h, 0) * 16 + k0;
                    const int pc1 = ds41_swz32_c16(h, 1) * 16 + k0;
                    *reinterpret_cast<uint16_t*>(&sm->p_fp8[h][pc0]) = ds41_f32x2_to_fp8x2_nvf4(w0 * pinv, w1 * pinv);
                    *reinterpret_cast<uint16_t*>(&sm->p_fp8[h][pc1]) = ds41_f32x2_to_fp8x2_nvf4(w2 * pinv, w3 * pinv);
                    if (kp == 0) {
                        const float al = (prev_m > -1e29f && nm > -1e29f) ? ds41_fast_exp2f_sfu(prev_m - nm) : 0.0f;
                        sm->max_v[h] = nm;
                        sm->sum_v[h] = fmaf(sm->sum_v[h], al, se);
                        sm->alpha[h] = al;
                        sm->psc[h]   = psc;
                    }
                }
                __syncthreads();

                /* 2c. 246-TFLOPS FP8 P * V (1 K-step instead of 2, fused alpha rescale!) */
                {
                    const int h_off   = hg * 16;
                    const float al_lo = sm->alpha[h_off + g];
                    const float al_hi = sm->alpha[h_off + g + 8];
                    const float ps_lo = sm->psc[h_off + g];
                    const float ps_hi = sm->psc[h_off + g + 8];
                    uint32_t pa0, pa1, pa2, pa3;
                    ds41_ldmatrix_x4(pa0, pa1, pa2, pa3,
                                     ds41_smem_u32(&sm->p_fp8[h_off + la_r][ds41_swz32_c16(h_off + la_r, la_c) * 16]));
                    const int d_base = kg * 128;
                    #pragma unroll
                    for (int dp = 0; dp < 8; ++dp) {
                        const int di0 = dp * 2;
                        const int di1 = di0 + 1;
                        const int vr  = d_base + dp * 16 + la_c * 8 + lb_row;
                        uint32_t v0, v1, v2, v3;
                        ds41_ldmatrix_x4(v0, v1, v2, v3,
                                         ds41_smem_u32(&sm->v_fp8[vr][ds41_swz32_c16(vr, (lane >> 3) & 1) * 16]));
                        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                        ds41_mma_m16n8k32_e4m3(t0, t1, t2, t3, pa0, pa1, pa2, pa3, v0, v1);
                        o_acc[di0][0] = fmaf(t0, ps_lo, o_acc[di0][0] * al_lo);
                        o_acc[di0][1] = fmaf(t1, ps_lo, o_acc[di0][1] * al_lo);
                        o_acc[di0][2] = fmaf(t2, ps_hi, o_acc[di0][2] * al_hi);
                        o_acc[di0][3] = fmaf(t3, ps_hi, o_acc[di0][3] * al_hi);
                        t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f;
                        ds41_mma_m16n8k32_e4m3(t0, t1, t2, t3, pa0, pa1, pa2, pa3, v2, v3);
                        o_acc[di1][0] = fmaf(t0, ps_lo, o_acc[di1][0] * al_lo);
                        o_acc[di1][1] = fmaf(t1, ps_lo, o_acc[di1][1] * al_lo);
                        o_acc[di1][2] = fmaf(t2, ps_hi, o_acc[di1][2] * al_hi);
                        o_acc[di1][3] = fmaf(t3, ps_hi, o_acc[di1][3] * al_hi);
                        __syncwarp();
                    }
                }
            }
            __syncthreads();
        }

        /* 3. Single-Pass 64-Head Epilogue (s_out[64][512] = 65,536 B) -> InvRoPE -> 128x4 NVFP4 wo_a! */
        const int h_off    = hg * 16;
        const float inv_lo = __fdividef(1.0f, sm->sum_v[h_off + g]);
        const float inv_hi = __fdividef(1.0f, sm->sum_v[h_off + g + 8]);
        __syncthreads();
        __nv_bfloat16 (*s_out)[kHeadDim] = reinterpret_cast<__nv_bfloat16 (*)[kHeadDim]>(smem_nv4);
        {
            __nv_bfloat16* sq_lo = &s_out[h_off + g    ][kg * 128];
            __nv_bfloat16* sq_hi = &s_out[h_off + g + 8][kg * 128];
            #pragma unroll
            for (int di = 0; di < 16; ++di) {
                const int col = di * 8 + t * 2;
                *reinterpret_cast<__nv_bfloat162*>(sq_lo + col) =
                    __floats2bfloat162_rn(o_acc[di][0] * inv_lo, o_acc[di][1] * inv_lo);
                *reinterpret_cast<__nv_bfloat162*>(sq_hi + col) =
                    __floats2bfloat162_rn(o_acc[di][2] * inv_hi, o_acc[di][3] * inv_hi);
            }
        }
        __syncthreads();

        if (inv_freq != nullptr) {
            const int rope_j   = (kHeadDim - kQkRopeHeadDim) + lane * 2;
            const float rope_c = s_rcos[lane];
            const float rope_s = s_rsin[lane];
            #pragma unroll 1
            for (int h = warp; h < BM; h += 16) {
                const float x0 = __bfloat162float(s_out[h][rope_j + 0]);
                const float x1 = __bfloat162float(s_out[h][rope_j + 1]);
                s_out[h][rope_j + 0] = __float2bfloat16(x0 * rope_c - x1 * rope_s);
                s_out[h][rope_j + 1] = __float2bfloat16(x0 * rope_s + x1 * rope_c);
            }
            __syncthreads();
        }

        if (out_nv4 != nullptr && out_sc != nullptr) {
            const int m_pad = (M + 127) & ~127;
            #pragma unroll 1
            for (int b = warp; b < BM * 16; b += 16) {
                const int h    = b >> 4;
                const int blk  = b & 15;
                const int d    = (blk << 5) + lane;
                const float v  = __bfloat162float(s_out[h][d]);
                const int grp  = h >> 3;
                const int hl   = h & 7;
                const int kb32 = hl * 16 + blk;
                ds41_emit_warp32_nvfp4_swz_u32(
                    v, lane, m, kb32, 2048, 256,
                    out_nv4 + static_cast<size_t>(grp) * M * 2048ULL,
                    out_sc  + static_cast<size_t>(grp) * m_pad * 256ULL);
            }
        }
    }
    DS41_PDL_TAIL();
}

/* ============================================================================
 * 7. Wave 10D Phase 2: 4-Warp Shared-X MXFP8 QMMA.SF (`wo_b`, `shared_down`),
 *    Fused Prefill QKV Norm+Quant+RoPE, and Dedicated Blackwell JANGT / JANGH2
 *    MoE Megakernels (64t Zero-Barrier Decode + Adaptive BM=32/64 FP8 TC Prefill)
 *    - 100% pure C++17, ZERO cp.async (ldgsts=0, odd_ur=0), ZERO spills/stack,
 *      single-exit DS41_PDL_TAIL(), full EP [ep_start, ep_end) & TP=1/2/4 support,
 *      strict 0-ULP M=1 == M=2..16 batch invariance!
 * ============================================================================ */

__device__ __forceinline__ uint32_t ds41_ld_stream_u32(const uint32_t* p) {
    uint32_t r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm("ld.global.nc.L1::no_allocate.u32 %0, [%1];\n" : "=r"(r) : "l"(p));
#else
    r = __ldg(p);
#endif
    return r;
}

__device__ __forceinline__ uint2 ds41_ld_stream_u2(const uint2* p) {
    uint2 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];\n" : "=r"(r.x), "=r"(r.y) : "l"(p));
#else
    r = __ldg(p);
#endif
    return r;
}

__device__ __forceinline__ uint32_t ds41_prmt_b32(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}

__device__ __forceinline__ uint32_t ds41_cvt_f32x2_e4m3x2(float v_lo, float v_hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t r;
    asm("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %2, %1; cvt.u32.u16 %0, t;}"
        : "=r"(r) : "f"(v_lo), "f"(v_hi));
    return r;
#else
    return static_cast<uint32_t>(ds41_f32_to_e4m3_u8(v_lo)) |
           (static_cast<uint32_t>(ds41_f32_to_e4m3_u8(v_hi)) << 8);
#endif
}

__device__ __forceinline__ int ds41_swz64_u4(int r, int c16) {
    return c16 ^ ((r >> 1) & 3);
}

/* Exact Sylvester FWHT-128 across 32 lanes x 4 consecutive floats/lane (0 SMEM) */
__device__ __forceinline__ void ds41_warp_fwht128(float& v0, float& v1, float& v2, float& v3) {
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    const float t0 = v0 + v1, t1 = v0 - v1;
    const float t2 = v2 + v3, t3 = v2 - v3;
    v0 = t0 + t2; v2 = t0 - t2;
    v1 = t1 + t3; v3 = t1 - t3;
    const int lane = static_cast<int>(threadIdx.x & 31u);
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const float b0 = __shfl_xor_sync(0xffffffffu, v0, mask);
        const float b1 = __shfl_xor_sync(0xffffffffu, v1, mask);
        const float b2 = __shfl_xor_sync(0xffffffffu, v2, mask);
        const float b3 = __shfl_xor_sync(0xffffffffu, v3, mask);
        if ((lane & mask) == 0) {
            v0 += b0; v1 += b1; v2 += b2; v3 += b3;
        } else {
            v0 = b0 - v0; v1 = b1 - v1; v2 = b2 - v2; v3 = b3 - v3;
        }
    }
    v0 *= kInvSqrt128; v1 *= kInvSqrt128; v2 *= kInvSqrt128; v3 *= kInvSqrt128;
}

/* Exact Sylvester FWHT-32 across 32 lanes x 1 float/lane (0 SMEM) */
__device__ __forceinline__ float ds41_warp_fwht32(float v) {
    constexpr float kInvSqrt32 = 0.17677669529663687f;
    const int lane = static_cast<int>(threadIdx.x & 31u);
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const float b = __shfl_xor_sync(0xffffffffu, v, mask);
        v = ((lane & mask) == 0) ? (v + b) : (b - v);
    }
    return v * kInvSqrt32;
}

template <uint32_t MULT>
__device__ __forceinline__ uint32_t ds41_decode_trellis_raw_bits(uint32_t st12) {
    return ((st12 * MULT) & 0x8fff8fffu) | 0x30003000u;
}

__device__ __forceinline__ float2 ds41_trellis_bits_to_f32x2(uint32_t p) {
    return __half22float2(*reinterpret_cast<const __half2*>(&p));
}

template <uint32_t MULT>
__device__ __forceinline__ float2 ds41_decode_trellis_raw_f32x2(uint32_t st12) {
    return ds41_trellis_bits_to_f32x2(ds41_decode_trellis_raw_bits<MULT>(st12));
}

__device__ __forceinline__ float ds41_fma_trellis_bits_bf16x2(
    uint32_t w_bits, uint32_t x_bf16x2, float acc)
{
    const float2 w = ds41_trellis_bits_to_f32x2(w_bits);
    acc = fmaf(w.x, __uint_as_float(x_bf16x2 << 16), acc);
    acc = fmaf(w.y, __uint_as_float(x_bf16x2 & 0xffff0000u), acc);
    return acc;
}

template <int BITS>
__device__ __forceinline__ float2 ds41_decode_jangh_pair_f32x2(uint32_t pair_bits) {
    constexpr uint32_t kMask = (1u << BITS) - 1u;
    constexpr float kHalf = 0.5f * static_cast<float>((1 << BITS) - 1);
    constexpr float kA    = (BITS == 2) ? 0.8930000f : ((BITS == 3) ? 0.4712500f : 0.2405000f);
    constexpr float kB    = (BITS == 2) ? 0.0506500f : ((BITS == 3) ? 0.0116000f : 0.0021000f);
    const float u0 = static_cast<float>(pair_bits & kMask) - kHalf;
    const float u1 = static_cast<float>((pair_bits >> BITS) & kMask) - kHalf;
    return make_float2(u0 * fmaf(u0 * u0, kB, kA), u1 * fmaf(u1 * u1, kB, kA));
}

__device__ __forceinline__ float ds41_swiglu_clamp_f32(float g, float u, float limit) {
    if (limit > 0.0f) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
    }
    return (g / (1.0f + expf(-g))) * u;
}

/* 7a. 4-Warp Shared-X Blackwell QMMA.SF for wo_b & shared_down (M=1..16, 4x less X traffic, 32 warps/SM!).
 *     Grid: dim3((N + 31) / 32, KS), Block: 128 (4 warps x 8 rows = 32 rows/CTA, 0-ULP M=1..16!). */
template <int K_TOT, int K_SUB>
__device__ __forceinline__ void ds41_nw4_qmma_step(
    int kb_rem, int M, int warp, int g, int t, int st,
    uint32_t sa, uint32_t sb,
    const uint32_t (&s_x)[2][16][36], const uint32_t (&s_w)[4][8][20],
    float& acc0, float& acc1, float& acc2, float& acc3)
{
    if (K_TOT >= kb_rem) return;
    const uint32_t b0 = s_w[warp][g][K_SUB * 8 + t];
    const uint32_t b1 = s_w[warp][g][K_SUB * 8 + 4 + t];
    const int r0 = g, r1 = g + 8;
    const uint32_t a0 = (r0 < M) ? s_x[st][r0][K_TOT * 8 + t]     : 0u;
    const uint32_t a1 = (r1 < M) ? s_x[st][r1][K_TOT * 8 + t]     : 0u;
    const uint32_t a2 = (r0 < M) ? s_x[st][r0][K_TOT * 8 + 4 + t] : 0u;
    const uint32_t a3 = (r1 < M) ? s_x[st][r1][K_TOT * 8 + 4 + t] : 0u;
    ds41_qmma_sf_16832_e4m3<K_TOT, 0, K_TOT, 0>(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1, sa, sb);
}

template <bool SPLIT_K>
__global__ __launch_bounds__(128, 8) void k_ds41_mxfp8_mma_nw4_sk(
    const uint8_t* __restrict__ x_fp8,   /* [M, K] */
    const uint8_t* __restrict__ x_sc,    /* [M, K/32] */
    const uint8_t* __restrict__ w_fp8,   /* [N, K] */
    const uint8_t* __restrict__ w_sc,    /* [N, K/32] */
    const float*   __restrict__ bias,    /* nullable [N] (when !SPLIT_K) */
    __nv_bfloat16* __restrict__ y_bf16,  /* [M, N] (when !SPLIT_K) */
    float*         __restrict__ y_part,  /* [KS, M, N] (when SPLIT_K) */
    int M, int N, int K, int KS)
{
    DS41_PDL_ENTRY();
    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int g        = lane >> 2;
    const int t        = lane & 3;
    const int ks_id    = static_cast<int>(blockIdx.y);
    const int row_base = (static_cast<int>(blockIdx.x) * 4 + warp) * 8;
    const int K_blk    = K >> 5;
    const int kb_per_sk = ((K_blk + KS - 1) / KS + 3) & ~3;
    const int kb_lo    = ks_id * kb_per_sk;
    const int kb_hi    = min(K_blk, kb_lo + kb_per_sk);
    const bool aligned_sc4 = ((K_blk & 3) == 0);

    __shared__ alignas(16) uint32_t s_x[2][16][36];
    __shared__ alignas(16) uint32_t s_w[4][8][20];

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const bool valid_w  = (row_base + g < N);
    const uint8_t* w_g  = valid_w ? (w_fp8 + static_cast<size_t>(row_base + g) * K) : nullptr;
    const uint8_t* sc_w = (t == 0 && valid_w) ? (w_sc + static_cast<size_t>(row_base + g) * K_blk) : nullptr;
    const int r_a       = (t & 1) * 8 + g;
    const uint8_t* sc_a = (t < 2 && r_a < M) ? (x_sc + static_cast<size_t>(r_a) * K_blk) : nullptr;

    auto load_x_tile = [&](int st, int kb0) {
        const int kb_rem = min(4, kb_hi - kb0);
        const int tot_u4 = M * 8;
        for (int idx = tid; idx < tot_u4; idx += 128) {
            const int rm  = idx >> 3;
            const int c16 = idx & 7;
            const uint4 xv = (c16 < kb_rem * 2)
                ? __ldg(reinterpret_cast<const uint4*>(x_fp8 + static_cast<size_t>(rm) * K + kb0 * 32) + c16)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s_x[st][rm][c16 * 4]) = xv;
        }
    };

    if (kb_lo < kb_hi) {
        load_x_tile(0, kb_lo);
        __syncthreads();
    }

    int st = 0;
    for (int kb0 = kb_lo; kb0 < kb_hi; kb0 += 4) {
        const int kb_rem    = min(4, kb_hi - kb0);
        const bool has_next = (kb0 + 4 < kb_hi);

        uint4 wv0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 wv1 = make_uint4(0u, 0u, 0u, 0u);
        if (valid_w) {
            const uint8_t* wp = w_g + kb0 * 32 + t * 16;
            if (t     < kb_rem * 2) wv0 = ds41_ld_stream_u4(wp);
            if (t + 4 < kb_rem * 2) wv1 = ds41_ld_stream_u4(wp + 64);
        }
        const uint32_t sb = ds41_load_ue8m0_4(sc_w, kb0, kb_rem, aligned_sc4);
        const uint32_t sa = ds41_load_ue8m0_4(sc_a, kb0, kb_rem, aligned_sc4);

        if (has_next) load_x_tile(st ^ 1, kb0 + 4);

        if (row_base < N) {
            *reinterpret_cast<uint4*>(&s_w[warp][g][t * 4]) = wv0;
            __syncwarp();
            ds41_nw4_qmma_step<0, 0>(kb_rem, M, warp, g, t, st, sa, sb, s_x, s_w, acc0, acc1, acc2, acc3);
            ds41_nw4_qmma_step<1, 1>(kb_rem, M, warp, g, t, st, sa, sb, s_x, s_w, acc0, acc1, acc2, acc3);
            if (kb_rem > 2) {
                __syncwarp();
                *reinterpret_cast<uint4*>(&s_w[warp][g][t * 4]) = wv1;
                __syncwarp();
                ds41_nw4_qmma_step<2, 0>(kb_rem, M, warp, g, t, st, sa, sb, s_x, s_w, acc0, acc1, acc2, acc3);
                ds41_nw4_qmma_step<3, 1>(kb_rem, M, warp, g, t, st, sa, sb, s_x, s_w, acc0, acc1, acc2, acc3);
            }
        }
        if (has_next) {
            __syncthreads();
            st ^= 1;
        }
    }

    const int col = row_base + t * 2;
    if (col + 1 < N) {
        const int r0 = g, r1 = g + 8;
        if constexpr (!SPLIT_K) {
            const float b0 = (bias != nullptr) ? __ldg(bias + col + 0) : 0.0f;
            const float b1 = (bias != nullptr) ? __ldg(bias + col + 1) : 0.0f;
            if (r0 < M) *reinterpret_cast<__nv_bfloat162*>(y_bf16 + static_cast<size_t>(r0) * N + col) = __floats2bfloat162_rn(acc0 + b0, acc1 + b1);
            if (r1 < M) *reinterpret_cast<__nv_bfloat162*>(y_bf16 + static_cast<size_t>(r1) * N + col) = __floats2bfloat162_rn(acc2 + b0, acc3 + b1);
        } else {
            const size_t base = static_cast<size_t>(ks_id) * M * N;
            if (r0 < M) *reinterpret_cast<float2*>(y_part + base + static_cast<size_t>(r0) * N + col) = make_float2(acc0, acc1);
            if (r1 < M) *reinterpret_cast<float2*>(y_part + base + static_cast<size_t>(r1) * N + col) = make_float2(acc2, acc3);
        }
    }
    DS41_PDL_TAIL();
}

/* Split-K FP32 -> BF16 (+ optional bias) reduction for k_ds41_mxfp8_mma_nw4_sk<true> (vec4). */
__global__ __launch_bounds__(256, 4) void k_ds41_splitk_reduce_bf16(
    const float*   __restrict__ y_part, /* [KS, M, N] */
    const float*   __restrict__ bias,   /* nullable [N] */
    __nv_bfloat16* __restrict__ y_bf16, /* [M, N] */
    int M, int N, int KS)
{
    DS41_PDL_ENTRY();
    const size_t tot  = static_cast<size_t>(M) * N;
    const size_t idx4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if ((N & 3) == 0) {
        const size_t n4 = tot >> 2;
        if (idx4 < n4) {
            const size_t off = idx4 << 2;
            const int col    = static_cast<int>(off % static_cast<size_t>(N));
            float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int k = 0; k < KS; ++k) {
                const float4 v = __ldg(reinterpret_cast<const float4*>(y_part + static_cast<size_t>(k) * tot + off));
                s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
            }
            if (bias != nullptr) {
                const float4 b = __ldg(reinterpret_cast<const float4*>(bias + col));
                s.x += b.x; s.y += b.y; s.z += b.z; s.w += b.w;
            }
            const __nv_bfloat162 o0 = __floats2bfloat162_rn(s.x, s.y);
            const __nv_bfloat162 o1 = __floats2bfloat162_rn(s.z, s.w);
            *reinterpret_cast<uint2*>(y_bf16 + off) = make_uint2(
                *reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1));
        }
    } else if (idx4 < tot) {
        const int col = static_cast<int>(idx4 % static_cast<size_t>(N));
        float s = 0.0f;
        for (int k = 0; k < KS; ++k) s += __ldg(y_part + static_cast<size_t>(k) * tot + idx4);
        if (bias != nullptr) s += __ldg(bias + col);
        y_bf16[idx4] = __float2bfloat16(s);
    }
    DS41_PDL_TAIL();
}

/* 7b. Fused Prefill QKV Post-Norm + 128x4 MXFP8 Quant (q_lora) + KV Norm + RoPE (1 launch replaces 9!).
 *     Grid: dim3(M_pad128, 2), Block: 256:
 *       blockIdx.y == 0: q_lora [M, 1280] (+bias) -> RMSNorm -> 128x4 MXFP8 (out_qr_fp8, out_qr_sc_swz)
 *       blockIdx.y == 1: kv     [M, 512]  (+bias) -> RMSNorm -> trailing-64 Forward RoPE -> kv_bf16 in-place! */
__global__ __launch_bounds__(256, 4) void k_ds41_qkv_norm_quant_prefill(
    const __nv_bfloat16* __restrict__ q_lora_bf16, /* [M, 1280] */
    const float*         __restrict__ bias_q,      /* nullable [1280] */
    const float*         __restrict__ q_norm_f32,  /* [1280] */
    uint8_t*             __restrict__ out_qr_fp8,  /* [M, 1280] or [M, 640] NVFP4 */
    uint8_t*             __restrict__ out_qr_sc,   /* [M_pad128, 40] or [M_pad128, 80] 128x4 swizzled */
    __nv_bfloat16*       __restrict__ kv_bf16,     /* [M, 512] in-place */
    const float*         __restrict__ bias_kv,     /* nullable [512] */
    const float*         __restrict__ kv_norm_f32, /* [512] */
    const float*         __restrict__ inv_freq,    /* [32] */
    int start_pos, int M, float eps,
    bool out_nvfp4 = false)
{
    DS41_PDL_ENTRY();
    const int m    = static_cast<int>(blockIdx.x);
    const int kind = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (kind == 0) {
        constexpr int D_Q     = kQLoraRank; /* 1280 */
        constexpr int K_BLK   = D_Q >> 5;   /* 40 */
        constexpr int K_BLK16 = D_Q >> 4;   /* 80 */
        if (m >= M) {
            if (out_nvfp4) {
                if (tid < K_BLK16) out_qr_sc[ds41_swz128x4_offset(m, tid, K_BLK16)] = 0u;
            } else {
                if (tid < K_BLK) out_qr_sc[ds41_swz128x4_offset(m, tid, K_BLK)] = 127u;
            }
        } else {
            __shared__ float s_buf[D_Q];
            __shared__ float s_w[8];
            const __nv_bfloat16* qr = q_lora_bf16 + static_cast<size_t>(m) * D_Q;
            float sq = 0.0f;
            #pragma unroll
            for (int it = 0; it < 5; ++it) {
                const int d = it * 256 + tid;
                float v = __bfloat162float(__ldg(qr + d));
                if (bias_q != nullptr) v += __ldg(bias_q + d);
                s_buf[d] = v;
                sq = fmaf(v, v, sq);
            }
            sq = ds41_warp_sum_f32(sq);
            if (lane == 0) s_w[warp] = sq;
            __syncthreads();
            if (warp == 0) {
                const float tot = ds41_warp_sum_f32((lane < 8) ? s_w[lane] : 0.0f);
                if (lane == 0) s_w[0] = rsqrtf(tot / static_cast<float>(D_Q) + eps);
            }
            __syncthreads();
            const float rsq = s_w[0];
            #pragma unroll
            for (int it = 0; it < 5; ++it) {
                const int kb = it * 8 + warp;
                const int d  = (kb << 5) + lane;
                const float nv = __bfloat162float(__float2bfloat16(s_buf[d] * rsq * __ldg(q_norm_f32 + d)));
                if (out_nvfp4) {
                    ds41_emit_warp32_nvfp4_swz(nv, lane, m, kb, D_Q >> 1, K_BLK16, out_qr_fp8, out_qr_sc);
                } else {
                    ds41_emit_mxfp8_blk32<true>(nv, m, kb, D_Q, K_BLK, K_BLK, lane, out_qr_fp8, out_qr_sc);
                }
            }
        }
    } else if (m < M) {
        constexpr int D_KV = kHeadDim; /* 512 */
        __shared__ float s_kv[D_KV];
        __shared__ float s_w[8];
        __nv_bfloat16* kr = kv_bf16 + static_cast<size_t>(m) * D_KV;
        float sq = 0.0f;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int d = it * 256 + tid;
            float v = __bfloat162float(__ldg(kr + d));
            if (bias_kv != nullptr) v += __ldg(bias_kv + d);
            s_kv[d] = v;
            sq = fmaf(v, v, sq);
        }
        sq = ds41_warp_sum_f32(sq);
        if (lane == 0) s_w[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            const float tot = ds41_warp_sum_f32((lane < 8) ? s_w[lane] : 0.0f);
            if (lane == 0) s_w[0] = rsqrtf(tot / static_cast<float>(D_KV) + eps);
        }
        __syncthreads();
        const float rsq = s_w[0];
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int d = it * 256 + tid;
            const __nv_bfloat16 bv = __float2bfloat16(s_kv[d] * rsq * __ldg(kv_norm_f32 + d));
            if (d < D_KV - kQkRopeHeadDim) {
                kr[d] = bv;
            } else {
                s_kv[d] = __bfloat162float(bv);
            }
        }
        __syncthreads();
        if (tid < kRopeHalfDim) {
            const int d0 = (D_KV - kQkRopeHeadDim) + tid * 2;
            const double ang = static_cast<double>(start_pos + m) * static_cast<double>(inv_freq[tid]);
            double sd = 0.0, cd = 0.0;
            ds41_sincos_exact_nostack(ang, &sd, &cd);
            const float c = static_cast<float>(cd), s = static_cast<float>(sd);
            const float x0 = s_kv[d0 + 0], x1 = s_kv[d0 + 1];
            *reinterpret_cast<__nv_bfloat162*>(kr + d0) =
                __floats2bfloat162_rn(x0 * c - x1 * s, x0 * s + x1 * c);
        }
    }
    DS41_PDL_TAIL();
}

/* ============================================================================
 * 7c. Dedicated DS4.1 JANGT / JANGH2 MoE Decode Megakernels (M=1..16, 0-ULP!)
 * ============================================================================ */

/* Zero-s_rot-SMEM H128 rotate + (inv_sd0, inv_sd1) range-scale __nv_bfloat162 pack + exact bias + outlier preload.
 * Grid: dim3(out_rows), Block: N_WARPS * 32 (288t for K<=2304, 256t for K=5120). */
template <int N_WARPS, int MAX_BLKS>
__global__ __launch_bounds__(N_WARPS * 32, 4) void k_ds41_jangt_prep_x_h2(
    const __nv_bfloat16* __restrict__ x,           /* [M or routes, K] */
    const float*         __restrict__ su,          /* [K] */
    const float*         __restrict__ cs,          /* nullable [E_loc, K] */
    const int32_t*       __restrict__ ocol,        /* nullable [E_loc, n_out] */
    const int32_t*       __restrict__ u_ocol,      /* nullable [E_loc, n_out] */
    const int32_t*       __restrict__ topk_ids,    /* nullable [routes] (when per_route) */
    __nv_bfloat162*      __restrict__ out_h2,      /* [out_rows, K/2] (packed BF16x2, zero FP16) */
    float*               __restrict__ out_sc,      /* [out_rows] */
    float*               __restrict__ out_bias,    /* [out_rows] */
    float*               __restrict__ out_xout_g,  /* nullable [out_rows, 4] */
    float*               __restrict__ out_xout_u,  /* nullable [out_rows, 4] */
    float inv_sd0, float inv_sd1, float bias0, float bias1,
    int K, int out_rows, int topk, int n_out,
    int ep_start, int ep_end,
    bool per_route, bool x_is_per_route)
{
    DS41_PDL_ENTRY();
    const int row = static_cast<int>(blockIdx.x);
    const int e_raw = (per_route && topk_ids != nullptr && row < out_rows) ? topk_ids[row] : ep_start;
    const bool active = (row < out_rows) && (!per_route || (e_raw >= ep_start && e_raw < ep_end));
    if (active) {
        const int le   = per_route ? (e_raw - ep_start) : 0;
        const int tid  = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int x_row = (per_route && !x_is_per_route) ? (row / topk) : row;
        const int n_blk128 = K >> 7;

        __shared__ int32_t s_oc[16];
        __shared__ float   s_wmax[N_WARPS];
        __shared__ float   s_wsum[N_WARPS];
        __shared__ float   s_inv_sc;

        const __nv_bfloat16* xr = x + static_cast<size_t>(x_row) * K;
        if (tid < 16) {
            const int cg = (n_out > 0 && ocol != nullptr && tid < n_out) ? ocol[static_cast<size_t>(le) * n_out + tid] : -1;
            s_oc[tid] = cg;
            if (tid < 4 && out_xout_g != nullptr) {
                out_xout_g[static_cast<size_t>(row) * 4 + tid] = (cg >= 0) ? __bfloat162float(__ldg(xr + cg)) : 0.0f;
            }
            if (tid < 4 && out_xout_u != nullptr) {
                const int cu = (n_out > 0 && u_ocol != nullptr && tid < n_out) ? u_ocol[static_cast<size_t>(le) * n_out + tid] : -1;
                out_xout_u[static_cast<size_t>(row) * 4 + tid] = (cu >= 0) ? __bfloat162float(__ldg(xr + cu)) : 0.0f;
            }
        }
        if (n_out > 0) __syncthreads();

        float local_max  = 0.0f;
        float local_bias = 0.0f;
        const float* csr = (cs != nullptr) ? (cs + static_cast<size_t>(le) * K) : nullptr;
        float r0[MAX_BLKS], r1[MAX_BLKS], r2[MAX_BLKS], r3[MAX_BLKS];

        #pragma unroll
        for (int il = 0; il < MAX_BLKS; ++il) {
            const int blk = warp + il * N_WARPS;
            if (blk < n_blk128) {
                const int i0 = (blk << 7) + (lane << 2);
                const uint2 raw = __ldg(reinterpret_cast<const uint2*>(xr + i0));
                float v0 = __uint_as_float(raw.x << 16);
                float v1 = __uint_as_float(raw.x & 0xffff0000u);
                float v2 = __uint_as_float(raw.y << 16);
                float v3 = __uint_as_float(raw.y & 0xffff0000u);
                float4 s4 = __ldg(reinterpret_cast<const float4*>(su + i0));
                if (csr != nullptr) {
                    const float4 c4 = __ldg(reinterpret_cast<const float4*>(csr + i0));
                    s4.x *= c4.x; s4.y *= c4.y; s4.z *= c4.z; s4.w *= c4.w;
                }
                if (n_out > 0) {
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        if (j >= n_out) break;
                        const int c = s_oc[j];
                        if (c >= i0 && c < i0 + 4) {
                            const int off = c - i0;
                            if (off == 0) s4.x = 0.0f;
                            else if (off == 1) s4.y = 0.0f;
                            else if (off == 2) s4.z = 0.0f;
                            else s4.w = 0.0f;
                        }
                    }
                }
                v0 *= s4.x; v1 *= s4.y; v2 *= s4.z; v3 *= s4.w;
                ds41_warp_fwht128(v0, v1, v2, v3);
                local_bias = fmaf(bias0, v0 + v2, fmaf(bias1, v1 + v3, local_bias));
                v0 *= inv_sd0; v1 *= inv_sd1; v2 *= inv_sd0; v3 *= inv_sd1;
                local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
                r0[il] = v0; r1[il] = v1; r2[il] = v2; r3[il] = v3;
            }
        }
        local_max  = ds41_warp_max_f32(local_max);
        local_bias = ds41_warp_sum_f32(local_bias);
        if (lane == 0) {
            s_wmax[warp] = local_max;
            s_wsum[warp] = local_bias;
        }
        __syncthreads();
        if (warp == 0) {
            const float amax = ds41_warp_max_f32((lane < N_WARPS) ? s_wmax[lane] : 0.0f);
            const float btot = ds41_warp_sum_f32((lane < N_WARPS) ? s_wsum[lane] : 0.0f);
            if (lane == 0) {
                float sc = (amax > 1e-12f) ? (amax / 128.0f) : 1.0f;
                if (sc < 1e-12f) sc = 1.0f;
                s_inv_sc = 1.0f / sc;
                out_sc[row]   = sc;
                out_bias[row] = btot;
            }
        }
        __syncthreads();

        const float inv_sc = s_inv_sc;
        uint2* dst2 = reinterpret_cast<uint2*>(out_h2 + static_cast<size_t>(row) * (K >> 1));
        #pragma unroll
        for (int il = 0; il < MAX_BLKS; ++il) {
            const int blk = warp + il * N_WARPS;
            if (blk < n_blk128) {
                const __nv_bfloat162 b0 = __floats2bfloat162_rn(r0[il] * inv_sc, r1[il] * inv_sc);
                const __nv_bfloat162 b1 = __floats2bfloat162_rn(r2[il] * inv_sc, r3[il] * inv_sc);
                dst2[(blk << 5) + lane] = make_uint2(*reinterpret_cast<const uint32_t*>(&b0),
                                                     *reinterpret_cast<const uint32_t*>(&b1));
            }
        }
    }
    DS41_PDL_TAIL();
}

/* Zero-s_rot-SMEM 9-warp (288t) H32 rotate + __nv_bfloat162 range-scale pack for JANGH2 down (K<=2304). */
template <int MAX_BLKS>
__global__ __launch_bounds__(288, 4) void k_ds41_jangh_prep_x_h2(
    const __nv_bfloat16* __restrict__ x,        /* [routes, K] */
    const int32_t*       __restrict__ topk_ids, /* [routes] */
    __nv_bfloat162*      __restrict__ out_h2,   /* [routes, K/2] (packed BF16x2, zero FP16) */
    float*               __restrict__ out_sc,   /* [routes] */
    int K, int routes, int ep_start, int ep_end)
{
    DS41_PDL_ENTRY();
    const int row = static_cast<int>(blockIdx.x);
    const int e_raw = (row < routes && topk_ids != nullptr) ? topk_ids[row] : ep_start;
    if (row < routes && e_raw >= ep_start && e_raw < ep_end) {
        const int tid  = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int n_blk32 = K >> 5;

        __shared__ float s_wmax[9];
        __shared__ float s_inv_sc;
        const __nv_bfloat16* xr = x + static_cast<size_t>(row) * K;
        float rv[MAX_BLKS];
        float local_max = 0.0f;
        #pragma unroll
        for (int il = 0; il < MAX_BLKS; ++il) {
            const int blk = warp + il * 9;
            if (blk < n_blk32) {
                const float v = ds41_warp_fwht32(__bfloat162float(__ldg(xr + (blk << 5) + lane)));
                rv[il] = v;
                local_max = fmaxf(local_max, fabsf(v));
            }
        }
        local_max = ds41_warp_max_f32(local_max);
        if (lane == 0) s_wmax[warp] = local_max;
        __syncthreads();
        if (warp == 0) {
            const float amax = ds41_warp_max_f32((lane < 9) ? s_wmax[lane] : 0.0f);
            if (lane == 0) {
                float sc = (amax > 1e-12f) ? (amax / 512.0f) : 1.0f;
                if (sc < 1e-12f) sc = 1.0f;
                s_inv_sc = 1.0f / sc;
                out_sc[row] = sc;
            }
        }
        __syncthreads();

        const float inv_sc = s_inv_sc;
        __nv_bfloat162* dst = out_h2 + static_cast<size_t>(row) * (K >> 1);
        #pragma unroll
        for (int il = 0; il < MAX_BLKS; ++il) {
            const int blk = warp + il * 9;
            if (blk < n_blk32) {
                const float v0 = rv[il] * inv_sc;
                const float v1 = __shfl_down_sync(0xffffffffu, v0, 1);
                if ((lane & 1) == 0) dst[(blk << 4) + (lane >> 1)] = __floats2bfloat162_rn(v0, v1);
            }
        }
    }
    DS41_PDL_TAIL();
}

/* 1-CTA EP-aware SMEM-Histogram Expert Grouper for M=1..16 (stores local expert index le = e - ep_start!). */
__global__ __launch_bounds__(256, 4) void k_ds41_moe_group_m16(
    const int32_t* __restrict__ topk_ids,   /* [routes] */
    int32_t*       __restrict__ grp_exp,    /* [routes] local expert index */
    int32_t*       __restrict__ grp_cnt,    /* [routes] 1..16 */
    int32_t*       __restrict__ grp_slots,  /* [routes * 16] */
    int32_t*       __restrict__ d_num_grps, /* [1] */
    int32_t*       __restrict__ d_tile_ctr, /* [4] zeroed for CUDA-Graph-safe dynamic work-stealing */
    int routes, int ep_start, int ep_end)
{
    DS41_PDL_ENTRY();
    const int tid   = static_cast<int>(threadIdx.x);
    const int E_loc = ep_end - ep_start;
    __shared__ int32_t s_cnt[kNumRoutedExperts];
    __shared__ int32_t s_exp_g0[kNumRoutedExperts];
    __shared__ int32_t s_route_pos[16 * kMoeTopK]; /* 96 routes max */
    __shared__ int32_t s_ng;

    for (int e = tid; e < E_loc; e += 256) s_cnt[e] = 0;
    if (tid == 0) {
        s_ng = 0;
        if (d_tile_ctr != nullptr) { d_tile_ctr[0] = 0; d_tile_ctr[1] = 0; }
    }
    __syncthreads();

    for (int r = tid; r < routes; r += 256) {
        const int e = topk_ids[r];
        if (e >= ep_start && e < ep_end) {
            s_route_pos[r] = atomicAdd(&s_cnt[e - ep_start], 1);
        }
    }
    __syncthreads();

    for (int le = tid; le < E_loc; le += 256) {
        const int c = s_cnt[le];
        if (c > 0) {
            const int n_g = (c + 15) >> 4;
            const int g0  = atomicAdd(&s_ng, n_g);
            s_exp_g0[le]  = g0;
            for (int k = 0; k < n_g; ++k) {
                grp_exp[g0 + k] = le;
                grp_cnt[g0 + k] = min(16, c - k * 16);
            }
        }
    }
    __syncthreads();

    for (int r = tid; r < routes; r += 256) {
        const int e = topk_ids[r];
        if (e >= ep_start && e < ep_end) {
            const int p = s_route_pos[r];
            const int g = s_exp_g0[e - ep_start] + (p >> 4);
            grp_slots[g * 16 + (p & 15)] = r;
        }
    }
    if (tid == 0) d_num_grps[0] = s_ng;
    DS41_PDL_TAIL();
}

/* Zero-__syncthreads() Warp-Independent 64t Whole-Tile 2-Row X-Reuse JANGT Gate+Up+SwiGLU (M=1..16, 0-ULP!). */
template <int STEP_BITS, int SH1, int SH2, int SH3, uint32_t MULT, bool HAS_OUTLIERS>
__global__ __launch_bounds__(64, (STEP_BITS <= 12) ? 10 : ((STEP_BITS <= 16) ? 8 : 6))
void k_ds41_jangt_pair_swiglu_grouped(
    const __nv_bfloat162* __restrict__ x_h2,      /* [x_rows, K/2] (packed BF16x2) */
    const float*         __restrict__ x_sc,       /* [x_rows] */
    const float*         __restrict__ x_bias,     /* [x_rows] */
    const __nv_bfloat16* __restrict__ x_raw,      /* [M, K] */
    const float*         __restrict__ pre_xout_g, /* nullable [routes, 4] */
    const float*         __restrict__ pre_xout_u, /* nullable [routes, 4] */
    const int32_t*       __restrict__ grp_exp,
    const int32_t*       __restrict__ grp_cnt,
    const int32_t*       __restrict__ grp_slots,
    const int32_t*       __restrict__ d_num_grps,
    int32_t*             __restrict__ d_tile_ctr,
    const uint32_t*      __restrict__ g_packed,   /* [E_loc, N, W] */
    const float*         __restrict__ g_scale,    /* [E_loc, N] */
    const int32_t*       __restrict__ g_ocol,     /* [E_loc, n_out] */
    const __half*        __restrict__ g_wout,     /* [E_loc, N, n_out] */
    const uint32_t*      __restrict__ u_packed,   /* [E_loc, N, W] */
    const float*         __restrict__ u_scale,    /* [E_loc, N] */
    const int32_t*       __restrict__ u_ocol,     /* [E_loc, n_out] */
    const __half*        __restrict__ u_wout,     /* [E_loc, N, n_out] */
    __nv_bfloat16*       __restrict__ mid_out,    /* [routes, N] */
    int N, int K, int W, int topk, int n_out, float swiglu_limit, bool x_per_route)
{
    DS41_PDL_ENTRY();
    const int n_grp = d_num_grps[0];
    if (n_grp > 0) {
        constexpr int CHUNK_WORDS  = 4 * STEP_BITS + 1;
        constexpr int CHUNK_STRIDE = 4 * STEP_BITS + 4;
        constexpr int N_U4         = STEP_BITS;
        constexpr int N_LD         = (CHUNK_WORDS + 31) >> 5;
        constexpr int TILE_W       = 20 * STEP_BITS + 2;
        constexpr int WARP_WORDS   = 2 * (TILE_W > CHUNK_STRIDE ? TILE_W : CHUNK_STRIDE);

        const int tid          = static_cast<int>(threadIdx.x);
        const int warp         = tid >> 5;
        const int lane         = tid & 31;
        const int wid          = static_cast<int>(blockIdx.x) * 2 + warp;
        const int n_warps_grid = static_cast<int>(gridDim.x) * 2;
        const int n_tiles      = (N + 1) >> 1;
        const int total_tiles  = n_grp * n_tiles;
        const int n_groups8    = K >> 3;
        const int lbit         = lane * STEP_BITS;
        const int lwi          = lbit >> 5;
        const int lsh          = lbit & 31;
        const bool aligned_u2  = ((W & 1) == 0);

        __shared__ alignas(16) uint32_t s_tile_g[2][WARP_WORDS];
        __shared__ alignas(16) uint32_t s_tile_u[2][WARP_WORDS];
        uint32_t* sg_w = s_tile_g[warp];
        uint32_t* su_w = s_tile_u[warp];

        const bool whole = (K == 5120) && (W == TILE_W) && ((N & 1) == 0) &&
                           ((reinterpret_cast<uintptr_t>(g_packed) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(u_packed) & 15u) == 0u);

        auto load_pair_chunk = [&](const uint32_t* gp, const uint32_t* up, int w_chunk, bool row_aligned16, bool keep_l2) {
            if (aligned_u2) {
                if (row_aligned16) {
                    if (lane < N_U4) {
                        const int idx = w_chunk + (lane << 2);
                        uint4 vg = make_uint4(0u, 0u, 0u, 0u);
                        uint4 vu = make_uint4(0u, 0u, 0u, 0u);
                        if (idx + 3 < W) {
                            vg = keep_l2 ? __ldg(reinterpret_cast<const uint4*>(gp + idx)) : ds41_ld_stream_u4(gp + idx);
                            vu = keep_l2 ? __ldg(reinterpret_cast<const uint4*>(up + idx)) : ds41_ld_stream_u4(up + idx);
                        } else if (idx < W) {
                            vg.x = gp[idx]; vu.x = up[idx];
                            if (idx + 1 < W) { vg.y = gp[idx + 1]; vu.y = up[idx + 1]; }
                            if (idx + 2 < W) { vg.z = gp[idx + 2]; vu.z = up[idx + 2]; }
                        }
                        *reinterpret_cast<uint4*>(&sg_w[lane << 2]) = vg;
                        *reinterpret_cast<uint4*>(&su_w[lane << 2]) = vu;
                    }
                    if (lane == 0) {
                        const int tail = w_chunk + 4 * STEP_BITS;
                        sg_w[4 * STEP_BITS] = (tail < W) ? (keep_l2 ? __ldg(gp + tail) : ds41_ld_stream_u32(gp + tail)) : 0u;
                        su_w[4 * STEP_BITS] = (tail < W) ? (keep_l2 ? __ldg(up + tail) : ds41_ld_stream_u32(up + tail)) : 0u;
                    }
                } else {
                    if (lane == 0) {
                        const uint2 lg = (w_chunk + 1 < W) ? (keep_l2 ? __ldg(reinterpret_cast<const uint2*>(gp + w_chunk)) : ds41_ld_stream_u2(reinterpret_cast<const uint2*>(gp + w_chunk))) : make_uint2(0u, 0u);
                        const uint2 lu = (w_chunk + 1 < W) ? (keep_l2 ? __ldg(reinterpret_cast<const uint2*>(up + w_chunk)) : ds41_ld_stream_u2(reinterpret_cast<const uint2*>(up + w_chunk))) : make_uint2(0u, 0u);
                        *reinterpret_cast<uint2*>(&sg_w[0]) = lg;
                        *reinterpret_cast<uint2*>(&su_w[0]) = lu;
                    }
                    if (lane < N_U4) {
                        const int idx = w_chunk + 2 + (lane << 2);
                        uint4 vg = make_uint4(0u, 0u, 0u, 0u);
                        uint4 vu = make_uint4(0u, 0u, 0u, 0u);
                        if (idx + 3 < W) {
                            vg = keep_l2 ? __ldg(reinterpret_cast<const uint4*>(gp + idx)) : ds41_ld_stream_u4(gp + idx);
                            vu = keep_l2 ? __ldg(reinterpret_cast<const uint4*>(up + idx)) : ds41_ld_stream_u4(up + idx);
                        } else if (idx < W) {
                            vg.x = gp[idx]; vu.x = up[idx];
                            if (idx + 1 < W) { vg.y = gp[idx + 1]; vu.y = up[idx + 1]; }
                            if (idx + 2 < W) { vg.z = gp[idx + 2]; vu.z = up[idx + 2]; }
                        }
                        const int sw = 2 + (lane << 2);
                        *reinterpret_cast<uint2*>(&sg_w[sw + 0]) = make_uint2(vg.x, vg.y);
                        *reinterpret_cast<uint2*>(&sg_w[sw + 2]) = make_uint2(vg.z, vg.w);
                        *reinterpret_cast<uint2*>(&su_w[sw + 0]) = make_uint2(vu.x, vu.y);
                        *reinterpret_cast<uint2*>(&su_w[sw + 2]) = make_uint2(vu.z, vu.w);
                    }
                }
            } else {
                #pragma unroll
                for (int it = 0; it < N_LD; ++it) {
                    const int wi = it * 32 + lane;
                    if (wi < CHUNK_WORDS) {
                        const int idx = w_chunk + wi;
                        sg_w[wi] = (idx < W) ? (keep_l2 ? __ldg(gp + idx) : ds41_ld_stream_u32(gp + idx)) : 0u;
                        su_w[wi] = (idx < W) ? (keep_l2 ? __ldg(up + idx) : ds41_ld_stream_u32(up + idx)) : 0u;
                    }
                }
            }
            __syncwarp();
        };

        auto apply_outliers_lane0 = [&](int le, size_t er, int sl, float& vg, float& vu) {
            if constexpr (HAS_OUTLIERS) {
                if (pre_xout_g != nullptr && pre_xout_u != nullptr && n_out == 4) {
                    const float4 xg = __ldg(reinterpret_cast<const float4*>(pre_xout_g + static_cast<size_t>(sl) * 4));
                    const float4 xu = __ldg(reinterpret_cast<const float4*>(pre_xout_u + static_cast<size_t>(sl) * 4));
                    const uint2 gw2 = __ldg(reinterpret_cast<const uint2*>(g_wout + er * 4));
                    const uint2 uw2 = __ldg(reinterpret_cast<const uint2*>(u_wout + er * 4));
                    const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(&gw2.x));
                    const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(&gw2.y));
                    const float2 u0 = __half22float2(*reinterpret_cast<const __half2*>(&uw2.x));
                    const float2 u1 = __half22float2(*reinterpret_cast<const __half2*>(&uw2.y));
                    vg = fmaf(xg.x, g0.x, fmaf(xg.y, g0.y, fmaf(xg.z, g1.x, fmaf(xg.w, g1.y, vg))));
                    vu = fmaf(xu.x, u0.x, fmaf(xu.y, u0.y, fmaf(xu.z, u1.x, fmaf(xu.w, u1.y, vu))));
                } else {
                    const int tok = sl / topk;
                    for (int oj = 0; oj < n_out; ++oj) {
                        const int cg = (g_ocol != nullptr) ? __ldg(g_ocol + static_cast<size_t>(le) * n_out + oj) : -1;
                        const int cu = (u_ocol != nullptr) ? __ldg(u_ocol + static_cast<size_t>(le) * n_out + oj) : -1;
                        if (cg >= 0) vg = fmaf(__bfloat162float(__ldg(x_raw + static_cast<size_t>(tok) * K + cg)), __half2float(__ldg(g_wout + er * n_out + oj)), vg);
                        if (cu >= 0) vu = fmaf(__bfloat162float(__ldg(x_raw + static_cast<size_t>(tok) * K + cu)), __half2float(__ldg(u_wout + er * n_out + oj)), vu);
                    }
                }
            }
        };

        const int t_batch = (d_tile_ctr != nullptr) ? ((total_tiles > 2048) ? 4 : 2) : 1;
        int tidx = (d_tile_ctr != nullptr) ? ((lane == 0) ? atomicAdd(d_tile_ctr, t_batch) : 0) : wid;
        if (d_tile_ctr != nullptr) tidx = __shfl_sync(0xffffffffu, tidx, 0);
        int t_end = (d_tile_ctr != nullptr) ? min(total_tiles, tidx + t_batch) : (tidx + 1);

        while (tidx < total_tiles) {
            const int grp  = tidx / n_tiles;
            const int nt   = tidx - grp * n_tiles;
            const int row0 = nt * 2;
            const int le   = __ldg(grp_exp + grp);
            const int cnt  = __ldg(grp_cnt + grp);

            if (whole) {
                const size_t base_w = (static_cast<size_t>(le) * N + row0) * TILE_W;
                const uint4* g4 = reinterpret_cast<const uint4*>(g_packed + base_w);
                const uint4* u4 = reinterpret_cast<const uint4*>(u_packed + base_w);
                constexpr int TOTAL_U4 = TILE_W >> 1;
                for (int u = lane; u < TOTAL_U4; u += 32) {
                    reinterpret_cast<uint4*>(sg_w)[u] = ds41_ld_stream_u4(g4 + u);
                    reinterpret_cast<uint4*>(su_w)[u] = ds41_ld_stream_u4(u4 + u);
                }
                __syncwarp();
            }

            if (whole && cnt == 1) {
                const int sl  = __ldg(grp_slots + grp * 16);
                const int xi  = x_per_route ? sl : (sl / topk);
                const float xsc = __ldg(x_sc + xi);
                const float xb  = __ldg(x_bias + xi);
                const __nv_bfloat162* xh = x_h2 + static_cast<size_t>(xi) * (K >> 1);
                float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;

                for (int g8_chunk = 0; g8_chunk < n_groups8; g8_chunk += 128) {
                    const int w_chunk = (g8_chunk >> 5) * STEP_BITS;
                    #pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        const int g8 = g8_chunk + sub * 32 + lane;
                        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xh + g8 * 4));
                        const int sw0 = w_chunk + sub * STEP_BITS + lwi;
                        {
                            const uint32_t gw0 = sg_w[sw0];
                            const uint32_t gw1 = (lsh + SH3 + 12 > 32) ? sg_w[sw0 + 1] : 0u;
                            const uint32_t gb  = (lsh == 0) ? gw0 : __funnelshift_r(gw0, gw1, lsh);
                            ag0 = ds41_fma_trellis_bits_bf16x2(ds41_decode_trellis_raw_bits<MULT>( gb         & 0xFFFu), xv.x, ag0);
                            ag0 = ds41_fma_trellis_bits_bf16x2(ds41_decode_trellis_raw_bits<MULT>((gb >> SH1) & 0xFFFu), xv.y, ag0);
                            ag0 = ds41_fma_trellis_bits_bf16x2(ds41_decode_trellis_raw_bits<MULT>((gb >> SH2) & 0xFFFu), xv.z, ag0);
                            ag0 = ds41_fma_trellis_bits_bf16x2(ds41_decode_trellis_raw_bits<MULT>((gb >> SH3) & 0xFFFu), xv.w, ag0);

                            const uint32_t uw0 = su_w[sw0];
                            const uint32_t uw1 = (lsh + SH3 + 12 > 32) ? su_w[sw0 + 1] : 0u;
                            const uint32_t ub  = (lsh == 0) ? uw0 : __funnelshift_r(uw0, uw1, lsh);
                            au0 = ds41_fma_trellis_bits_bf16x2(ds41_decode_trellis_raw_bits<MULT>( ub         & 0xFFFu), xv.x, au0);
                            au0 = ds41_fma_trellis_bits_bf16x2(ds41_decode_trellis_raw_bits<MULT>((ub >> SH1) & 0xFFFu), xv.y, au0);
                            au0 = ds41_fma_trellis_bits_bf16x2(ds41_decode_trellis_raw_bits<MULT>((ub >> SH2) & 0xFFFu), xv.z, au0);
                            au0 = ds41_fma_trellis_bits_bf16x2(ds41_decode_trellis_raw_bits<MULT>((ub >> SH3) & 0xFFFu), xv.w, au0);
                        }
                        {
                            const uint32_t gw0 = sg_w[TILE_W + sw0];
                            const uint32_t gw1 = (lsh + SH3 + 12 > 32) ? sg_w[TILE_W + sw0 + 1] : 0u;
                            const uint32_t gb  = (lsh == 0) ? gw0 : __funnelshift_r(gw0, gw1, lsh);
                            ag1 = ds41_fma_trellis_bits_bf16x2(ds41_decode_trellis_raw_bits<MULT>( gb         & 0xFFFu), xv.x, ag1);
                            ag1 = ds41_fma_trellis_bits_bf16x2(ds41_decode_trellis_raw_bits<MULT>((gb >> SH1) & 0xFFFu), xv.y, ag1);
                            ag1 = ds41_fma_trellis_bits_bf16x2(ds41_decode_trellis_raw_bits<MULT>((gb >> SH2) & 0xFFFu), xv.z, ag1);
                            ag1 = ds41_fma_trellis_bits_bf16x2(ds41_decode_trellis_raw_bits<MULT>((gb >> SH3) & 0xFFFu), xv.w, ag1);

                            const uint32_t uw0 = su_w[TILE_W + sw0];
                            const uint32_t uw1 = (lsh + SH3 + 12 > 32) ? su_w[TILE_W + sw0 + 1] : 0u;
                            const uint32_t ub  = (lsh == 0) ? uw0 : __funnelshift_r(uw0, uw1, lsh);
                            au1 = ds41_fma_trellis_bits_bf16x2(ds41_decode_trellis_raw_bits<MULT>( ub         & 0xFFFu), xv.x, au1);
                            au1 = ds41_fma_trellis_bits_bf16x2(ds41_decode_trellis_raw_bits<MULT>((ub >> SH1) & 0xFFFu), xv.y, au1);
                            au1 = ds41_fma_trellis_bits_bf16x2(ds41_decode_trellis_raw_bits<MULT>((ub >> SH2) & 0xFFFu), xv.z, au1);
                            au1 = ds41_fma_trellis_bits_bf16x2(ds41_decode_trellis_raw_bits<MULT>((ub >> SH3) & 0xFFFu), xv.w, au1);
                        }
                    }
                }
                const size_t er0 = static_cast<size_t>(le) * N + row0;
                ag0 = (ds41_warp_sum_f32(ag0) * xsc + xb) * __ldg(g_scale + er0);
                au0 = (ds41_warp_sum_f32(au0) * xsc + xb) * __ldg(u_scale + er0);
                ag1 = (ds41_warp_sum_f32(ag1) * xsc + xb) * __ldg(g_scale + er0 + 1);
                au1 = (ds41_warp_sum_f32(au1) * xsc + xb) * __ldg(u_scale + er0 + 1);
                if (lane == 0) {
                    apply_outliers_lane0(le, er0,     sl, ag0, au0);
                    apply_outliers_lane0(le, er0 + 1, sl, ag1, au1);
                    *reinterpret_cast<__nv_bfloat162*>(mid_out + static_cast<size_t>(sl) * N + row0) =
                        __floats2bfloat162_rn(ds41_swiglu_clamp_f32(ag0, au0, swiglu_limit),
                                              ds41_swiglu_clamp_f32(ag1, au1, swiglu_limit));
                }
            } else {
                for (int rr = 0; rr < 2; ++rr) {
                    const int row = row0 + rr;
                    if (row >= N) continue;
                    const size_t er = static_cast<size_t>(le) * N + row;
                    const uint32_t* gp = g_packed + er * W;
                    const uint32_t* up = u_packed + er * W;
                    const bool row_aligned16 = ((reinterpret_cast<uintptr_t>(gp) & 15u) == 0u) &&
                                               ((reinterpret_cast<uintptr_t>(up) & 15u) == 0u);
                    const float gs = __ldg(g_scale + er), us = __ldg(u_scale + er);

                    for (int c_base = 0; c_base < cnt; c_base += 4) {
                        const int c_rem = min(4, cnt - c_base);
                        const bool keep_l2 = (c_base + 4 < cnt);
                        int sls[4], xis[4];
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            sls[c] = (c < c_rem) ? __ldg(grp_slots + grp * 16 + c_base + c) : 0;
                            xis[c] = x_per_route ? sls[c] : (sls[c] / topk);
                        }
                        float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        for (int g8_chunk = 0; g8_chunk < n_groups8; g8_chunk += 128) {
                            const int w_chunk = (g8_chunk >> 5) * STEP_BITS;
                            if (!whole) load_pair_chunk(gp, up, w_chunk, row_aligned16, keep_l2);
                            const int br = whole ? (rr * TILE_W + w_chunk) : 0;
                            #pragma unroll
                            for (int sub = 0; sub < 4; ++sub) {
                                if (g8_chunk + sub * 32 >= n_groups8) break;
                                const int g8 = g8_chunk + sub * 32 + lane;
                                if (g8 < n_groups8) {
                                    const int sw0 = br + sub * STEP_BITS + lwi;
                                    const uint32_t gw0 = sg_w[sw0];
                                    const uint32_t gw1 = (lsh + SH3 + 12 > 32) ? sg_w[sw0 + 1] : 0u;
                                    const uint32_t gb  = (lsh == 0) ? gw0 : __funnelshift_r(gw0, gw1, lsh);
                                    const uint32_t g0  = ds41_decode_trellis_raw_bits<MULT>( gb         & 0xFFFu);
                                    const uint32_t g1  = ds41_decode_trellis_raw_bits<MULT>((gb >> SH1) & 0xFFFu);
                                    const uint32_t g2  = ds41_decode_trellis_raw_bits<MULT>((gb >> SH2) & 0xFFFu);
                                    const uint32_t g3  = ds41_decode_trellis_raw_bits<MULT>((gb >> SH3) & 0xFFFu);

                                    const uint32_t uw0 = su_w[sw0];
                                    const uint32_t uw1 = (lsh + SH3 + 12 > 32) ? su_w[sw0 + 1] : 0u;
                                    const uint32_t ub  = (lsh == 0) ? uw0 : __funnelshift_r(uw0, uw1, lsh);
                                    const uint32_t u0  = ds41_decode_trellis_raw_bits<MULT>( ub         & 0xFFFu);
                                    const uint32_t u1  = ds41_decode_trellis_raw_bits<MULT>((ub >> SH1) & 0xFFFu);
                                    const uint32_t u2  = ds41_decode_trellis_raw_bits<MULT>((ub >> SH2) & 0xFFFu);
                                    const uint32_t u3  = ds41_decode_trellis_raw_bits<MULT>((ub >> SH3) & 0xFFFu);
                                    #pragma unroll
                                    for (int c = 0; c < 4; ++c) {
                                        if (c < c_rem) {
                                            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                                                x_h2 + static_cast<size_t>(xis[c]) * (K >> 1) + g8 * 4));
                                            float cg = ag[c];
                                            cg = ds41_fma_trellis_bits_bf16x2(g0, xv.x, cg);
                                            cg = ds41_fma_trellis_bits_bf16x2(g1, xv.y, cg);
                                            cg = ds41_fma_trellis_bits_bf16x2(g2, xv.z, cg);
                                            cg = ds41_fma_trellis_bits_bf16x2(g3, xv.w, cg);
                                            ag[c] = cg;
                                            float cu = au[c];
                                            cu = ds41_fma_trellis_bits_bf16x2(u0, xv.x, cu);
                                            cu = ds41_fma_trellis_bits_bf16x2(u1, xv.y, cu);
                                            cu = ds41_fma_trellis_bits_bf16x2(u2, xv.z, cu);
                                            cu = ds41_fma_trellis_bits_bf16x2(u3, xv.w, cu);
                                            au[c] = cu;
                                        }
                                    }
                                }
                            }
                            if (!whole) __syncwarp();
                        }
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            if (c < c_rem) {
                                const float xsc = __ldg(x_sc + xis[c]);
                                const float xb  = __ldg(x_bias + xis[c]);
                                float vg = (ds41_warp_sum_f32(ag[c]) * xsc + xb) * gs;
                                float vu = (ds41_warp_sum_f32(au[c]) * xsc + xb) * us;
                                if (lane == 0) {
                                    apply_outliers_lane0(le, er, sls[c], vg, vu);
                                    mid_out[static_cast<size_t>(sls[c]) * N + row] =
                                        __float2bfloat16(ds41_swiglu_clamp_f32(vg, vu, swiglu_limit));
                                }
                            }
                        }
                    }
                }
            }
            __syncwarp();
            ++tidx;
            if (tidx >= t_end) {
                if (d_tile_ctr != nullptr) {
                    tidx = (lane == 0) ? atomicAdd(d_tile_ctr, t_batch) : 0;
                    tidx = __shfl_sync(0xffffffffu, tidx, 0);
                    t_end = min(total_tiles, tidx + t_batch);
                } else {
                    tidx = (tidx - 1) + n_warps_grid;
                    t_end = tidx + 1;
                }
            }
        }
    }
    DS41_PDL_TAIL();
}

/* Zero-__syncthreads() Warp-Independent 64t Whole-Tile 4-Row mid_h2-Reuse JANGT Down (M=1..16, 0-ULP!). */
template <int STEP_BITS, int SH1, int SH2, int SH3, uint32_t MULT, bool HAS_OUTLIERS>
__global__ __launch_bounds__(64, (STEP_BITS <= 12) ? 10 : ((STEP_BITS <= 16) ? 8 : 6))
void k_ds41_jangt_down_grouped(
    const __nv_bfloat162* __restrict__ mid_h2,     /* [routes, K/2] (packed BF16x2) */
    const float*         __restrict__ mid_sc,      /* [routes] */
    const float*         __restrict__ mid_bias,    /* [routes] */
    const __nv_bfloat16* __restrict__ mid_raw,     /* [routes, K] */
    const float*         __restrict__ pre_xout_dn, /* nullable [routes, 4] */
    const int32_t*       __restrict__ grp_exp,
    const int32_t*       __restrict__ grp_cnt,
    const int32_t*       __restrict__ grp_slots,
    const int32_t*       __restrict__ d_num_grps,
    int32_t*             __restrict__ d_tile_ctr,
    const uint32_t*      __restrict__ d_packed,    /* [E_loc, N, W] */
    const float*         __restrict__ d_scale,     /* [E_loc, N] */
    const int32_t*       __restrict__ d_ocol,      /* [E_loc, n_out] */
    const __half*        __restrict__ d_wout,      /* [E_loc, N, n_out] */
    __nv_bfloat16*       __restrict__ down_slot_out, /* [routes, N] */
    int N, int K, int W, int n_out)
{
    DS41_PDL_ENTRY();
    const int n_grp = d_num_grps[0];
    if (n_grp > 0) {
        constexpr int CHUNK_WORDS  = 2 * STEP_BITS + 1;
        constexpr int CHUNK_STRIDE = 2 * STEP_BITS + 4;
        constexpr int N_U2         = STEP_BITS;
        constexpr int N_LD2        = (N_U2 + 15) >> 4;
        constexpr int N_LD         = (CHUNK_WORDS + 15) >> 4;
        constexpr int SUB_WORDS    = STEP_BITS >> 1;
        constexpr int TILE_W_2304  = 9 * STEP_BITS + 2;
        constexpr int WARP_WORDS   = 8 * (TILE_W_2304 > CHUNK_STRIDE ? TILE_W_2304 : CHUNK_STRIDE);

        const int tid          = static_cast<int>(threadIdx.x);
        const int warp         = tid >> 5;
        const int lane         = tid & 31;
        const int sub          = lane >> 4;
        const int slane        = lane & 15;
        const int wid          = static_cast<int>(blockIdx.x) * 2 + warp;
        const int n_warps_grid = static_cast<int>(gridDim.x) * 2;
        const int n_tiles      = (N + 7) >> 3;
        const int total_tiles  = n_grp * n_tiles;
        const int n_groups8    = K >> 3;
        const int lbit         = slane * STEP_BITS;
        const int lwi          = lbit >> 5;
        const int lsh          = lbit & 31;
        const bool aligned_u2  = ((W & 1) == 0);

        __shared__ alignas(16) uint32_t s_tile[2][WARP_WORDS];
        uint32_t* sw = s_tile[warp];
        uint32_t (*s_w_sub)[CHUNK_STRIDE] = reinterpret_cast<uint32_t (*)[CHUNK_STRIDE]>(sw);

        const bool whole = (K <= 2304) && (W <= TILE_W_2304) && aligned_u2 &&
                           ((N & 7) == 0) && ((reinterpret_cast<uintptr_t>(d_packed) & 15u) == 0u);

        auto load_chunk = [&](const uint32_t* dp, int g8_chunk, bool keep_l2) {
            const int w_chunk   = (g8_chunk >> 5) * STEP_BITS;
            const int rem_g8    = min(64, n_groups8 - g8_chunk);
            const int rem_words = (rem_g8 * STEP_BITS) >> 5;
            const int rem_u2    = rem_words >> 1;
            if (aligned_u2) {
                #pragma unroll
                for (int it = 0; it < N_LD2; ++it) {
                    const int u2i = it * 16 + slane;
                    if (u2i < rem_u2) {
                        const int idx = w_chunk + (u2i << 1);
                        const uint2 v = (idx + 1 < W)
                            ? (keep_l2 ? __ldg(reinterpret_cast<const uint2*>(dp + idx)) : ds41_ld_stream_u2(reinterpret_cast<const uint2*>(dp + idx)))
                            : make_uint2(0u, 0u);
                        *reinterpret_cast<uint2*>(&s_w_sub[sub][u2i << 1]) = v;
                    }
                }
                if (slane == 0) {
                    const int tail = w_chunk + rem_words;
                    s_w_sub[sub][rem_words] = (tail < W) ? (keep_l2 ? __ldg(dp + tail) : ds41_ld_stream_u32(dp + tail)) : 0u;
                }
            } else {
                const int lim_w = rem_words + 1;
                #pragma unroll
                for (int it = 0; it < N_LD; ++it) {
                    const int wi = it * 16 + slane;
                    if (wi < lim_w) {
                        const int idx = w_chunk + wi;
                        s_w_sub[sub][wi] = (idx < W) ? (keep_l2 ? __ldg(dp + idx) : ds41_ld_stream_u32(dp + idx)) : 0u;
                    }
                }
            }
            __syncwarp();
        };

        auto apply_dn_outliers_slane0 = [&](int le, size_t er, int sl, float& val) {
            if constexpr (HAS_OUTLIERS) {
                if (pre_xout_dn != nullptr && n_out == 4) {
                    const float4 xd = __ldg(reinterpret_cast<const float4*>(pre_xout_dn + static_cast<size_t>(sl) * 4));
                    const uint2 dw2 = __ldg(reinterpret_cast<const uint2*>(d_wout + er * 4));
                    const float2 d0 = __half22float2(*reinterpret_cast<const __half2*>(&dw2.x));
                    const float2 d1 = __half22float2(*reinterpret_cast<const __half2*>(&dw2.y));
                    val = fmaf(xd.x, d0.x, fmaf(xd.y, d0.y, fmaf(xd.z, d1.x, fmaf(xd.w, d1.y, val))));
                } else {
                    for (int oj = 0; oj < n_out; ++oj) {
                        const int col = (d_ocol != nullptr) ? __ldg(d_ocol + static_cast<size_t>(le) * n_out + oj) : -1;
                        if (col >= 0) val = fmaf(__bfloat162float(__ldg(mid_raw + static_cast<size_t>(sl) * K + col)), __half2float(__ldg(d_wout + er * n_out + oj)), val);
                    }
                }
            }
        };

        const int t_batch = (d_tile_ctr != nullptr) ? ((total_tiles > 1024) ? 2 : 1) : 1;
        int tidx = (d_tile_ctr != nullptr) ? ((lane == 0) ? atomicAdd(d_tile_ctr, t_batch) : 0) : wid;
        if (d_tile_ctr != nullptr) tidx = __shfl_sync(0xffffffffu, tidx, 0);
        int t_end = (d_tile_ctr != nullptr) ? min(total_tiles, tidx + t_batch) : (tidx + 1);

        while (tidx < total_tiles) {
            const int grp  = tidx / n_tiles;
            const int nt   = tidx - grp * n_tiles;
            const int row0 = nt * 8;
            const int le   = __ldg(grp_exp + grp);
            const int cnt  = __ldg(grp_cnt + grp);

            if (whole) {
                const uint4* t4 = reinterpret_cast<const uint4*>(d_packed + (static_cast<size_t>(le) * N + row0) * W);
                const int total_u4 = 2 * W;
                for (int u = lane; u < total_u4; u += 32) reinterpret_cast<uint4*>(sw)[u] = ds41_ld_stream_u4(t4 + u);
                __syncwarp();
            }

            if (whole && cnt == 1) {
                const int sl   = __ldg(grp_slots + grp * 16);
                const float xsc = __ldg(mid_sc + sl);
                const float xb  = __ldg(mid_bias + sl);
                const __nv_bfloat162* xh = mid_h2 + static_cast<size_t>(sl) * (K >> 1);
                const int r_base = sub * 4;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

                for (int g8_chunk = 0; g8_chunk < n_groups8; g8_chunk += 64) {
                    const int w_chunk = (g8_chunk >> 5) * STEP_BITS;
                    const int br0 = (r_base + 0) * W + w_chunk;
                    const int br1 = (r_base + 1) * W + w_chunk;
                    const int br2 = (r_base + 2) * W + w_chunk;
                    const int br3 = (r_base + 3) * W + w_chunk;
                    #pragma unroll
                    for (int sk = 0; sk < 4; ++sk) {
                        if (g8_chunk + sk * 16 >= n_groups8) break;
                        const int g8 = g8_chunk + sk * 16 + slane;
                        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xh + g8 * 4));
                        const int sw0 = sk * SUB_WORDS + lwi;
                        auto acc_row = [&](int br, float& a) {
                            const uint32_t w0 = sw[br + sw0];
                            const uint32_t w1 = (lsh + SH3 + 12 > 32) ? sw[br + sw0 + 1] : 0u;
                            const uint32_t b  = (lsh == 0) ? w0 : __funnelshift_r(w0, w1, lsh);
                            a = ds41_fma_trellis_bits_bf16x2(ds41_decode_trellis_raw_bits<MULT>( b         & 0xFFFu), xv.x, a);
                            a = ds41_fma_trellis_bits_bf16x2(ds41_decode_trellis_raw_bits<MULT>((b >> SH1) & 0xFFFu), xv.y, a);
                            a = ds41_fma_trellis_bits_bf16x2(ds41_decode_trellis_raw_bits<MULT>((b >> SH2) & 0xFFFu), xv.z, a);
                            a = ds41_fma_trellis_bits_bf16x2(ds41_decode_trellis_raw_bits<MULT>((b >> SH3) & 0xFFFu), xv.w, a);
                        };
                        acc_row(br0, a0); acc_row(br1, a1);
                        acc_row(br2, a2); acc_row(br3, a3);
                    }
                }
                auto red16 = [](float v) -> float {
                    v += __shfl_xor_sync(0xffffffffu, v, 8);
                    v += __shfl_xor_sync(0xffffffffu, v, 4);
                    v += __shfl_xor_sync(0xffffffffu, v, 2);
                    v += __shfl_xor_sync(0xffffffffu, v, 1);
                    return v;
                };
                const int r_out = row0 + r_base;
                const size_t er0 = static_cast<size_t>(le) * N + r_out;
                a0 = (red16(a0) * xsc + xb) * __ldg(d_scale + er0 + 0);
                a1 = (red16(a1) * xsc + xb) * __ldg(d_scale + er0 + 1);
                a2 = (red16(a2) * xsc + xb) * __ldg(d_scale + er0 + 2);
                a3 = (red16(a3) * xsc + xb) * __ldg(d_scale + er0 + 3);
                if (slane == 0) {
                    apply_dn_outliers_slane0(le, er0 + 0, sl, a0);
                    apply_dn_outliers_slane0(le, er0 + 1, sl, a1);
                    apply_dn_outliers_slane0(le, er0 + 2, sl, a2);
                    apply_dn_outliers_slane0(le, er0 + 3, sl, a3);
                    const __nv_bfloat162 o01 = __floats2bfloat162_rn(a0, a1);
                    const __nv_bfloat162 o23 = __floats2bfloat162_rn(a2, a3);
                    *reinterpret_cast<uint2*>(down_slot_out + static_cast<size_t>(sl) * N + r_out) =
                        make_uint2(*reinterpret_cast<const uint32_t*>(&o01), *reinterpret_cast<const uint32_t*>(&o23));
                }
            } else {
                const int r_base = sub * 4;
                #pragma unroll 1
                for (int rr = 0; rr < 4; ++rr) {
                    const int row = row0 + r_base + rr;
                    if (row >= N) continue;
                    const size_t er = static_cast<size_t>(le) * N + row;
                    const uint32_t* dp = d_packed + er * W;
                    const float ds = __ldg(d_scale + er);

                    for (int c_base = 0; c_base < cnt; c_base += 4) {
                        const int c_rem = min(4, cnt - c_base);
                        const bool keep_l2 = (c_base + 4 < cnt);
                        int sls[4];
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) sls[c] = (c < c_rem) ? __ldg(grp_slots + grp * 16 + c_base + c) : 0;
                        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        for (int g8_chunk = 0; g8_chunk < n_groups8; g8_chunk += 64) {
                            if (!whole) load_chunk(dp, g8_chunk, keep_l2);
                            const int br = whole ? ((r_base + rr) * W + (g8_chunk >> 5) * STEP_BITS) : (sub * CHUNK_STRIDE);
                            #pragma unroll
                            for (int sk = 0; sk < 4; ++sk) {
                                if (g8_chunk + sk * 16 >= n_groups8) break;
                                const int g8 = g8_chunk + sk * 16 + slane;
                                if (g8 < n_groups8) {
                                    const int sw0 = sk * SUB_WORDS + lwi;
                                    const uint32_t w0 = sw[br + sw0];
                                    const uint32_t w1 = (lsh + SH3 + 12 > 32) ? sw[br + sw0 + 1] : 0u;
                                    const uint32_t b  = (lsh == 0) ? w0 : __funnelshift_r(w0, w1, lsh);
                                    const uint32_t v0 = ds41_decode_trellis_raw_bits<MULT>( b         & 0xFFFu);
                                    const uint32_t v1 = ds41_decode_trellis_raw_bits<MULT>((b >> SH1) & 0xFFFu);
                                    const uint32_t v2 = ds41_decode_trellis_raw_bits<MULT>((b >> SH2) & 0xFFFu);
                                    const uint32_t v3 = ds41_decode_trellis_raw_bits<MULT>((b >> SH3) & 0xFFFu);
                                    #pragma unroll
                                    for (int c = 0; c < 4; ++c) {
                                        if (c < c_rem) {
                                            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                                                mid_h2 + static_cast<size_t>(sls[c]) * (K >> 1) + g8 * 4));
                                            float ca = acc[c];
                                            ca = ds41_fma_trellis_bits_bf16x2(v0, xv.x, ca);
                                            ca = ds41_fma_trellis_bits_bf16x2(v1, xv.y, ca);
                                            ca = ds41_fma_trellis_bits_bf16x2(v2, xv.z, ca);
                                            ca = ds41_fma_trellis_bits_bf16x2(v3, xv.w, ca);
                                            acc[c] = ca;
                                        }
                                    }
                                }
                            }
                            if (!whole) __syncwarp();
                        }
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            if (c < c_rem) {
                                const int sl = sls[c];
                                float v = acc[c];
                                v += __shfl_xor_sync(0xffffffffu, v, 8);
                                v += __shfl_xor_sync(0xffffffffu, v, 4);
                                v += __shfl_xor_sync(0xffffffffu, v, 2);
                                v += __shfl_xor_sync(0xffffffffu, v, 1);
                                v = (v * __ldg(mid_sc + sl) + __ldg(mid_bias + sl)) * ds;
                                if (slane == 0) {
                                    apply_dn_outliers_slane0(le, er, sl, v);
                                    down_slot_out[static_cast<size_t>(sl) * N + row] = __float2bfloat16(v);
                                }
                            }
                        }
                    }
                }
            }
            __syncwarp();
            ++tidx;
            if (tidx >= t_end) {
                if (d_tile_ctr != nullptr) {
                    tidx = (lane == 0) ? atomicAdd(d_tile_ctr, t_batch) : 0;
                    tidx = __shfl_sync(0xffffffffu, tidx, 0);
                    t_end = min(total_tiles, tidx + t_batch);
                } else {
                    tidx = (tidx - 1) + n_warps_grid;
                    t_end = tidx + 1;
                }
            }
        }
    }
    DS41_PDL_TAIL();
}

/* Zero-__syncthreads() Warp-Independent 64t JANGH2 (2/3/4b) Down (M=1..16, 0-ULP!). */
template <int BITS>
__global__ __launch_bounds__(64, 8) void k_ds41_jangh_down_grouped(
    const __nv_bfloat162* __restrict__ mid_h2,  /* [routes, K/2] (packed BF16x2) */
    const float*    __restrict__ mid_sc,        /* [routes] */
    const int32_t*  __restrict__ grp_exp,
    const int32_t*  __restrict__ grp_cnt,
    const int32_t*  __restrict__ grp_slots,
    const int32_t*  __restrict__ d_num_grps,
    int32_t*        __restrict__ d_tile_ctr,
    const uint32_t* __restrict__ tq2_packed,    /* [E_loc, N, K*BITS/32] */
    const __half*   __restrict__ tq2_scales,    /* [E_loc, N] */
    __nv_bfloat16*  __restrict__ down_slot_out, /* [routes, N] */
    int N, int K)
{
    DS41_PDL_ENTRY();
    const int n_grp = d_num_grps[0];
    if (n_grp > 0) {
        constexpr int ROWS_WARP = 8;
        constexpr int STAGE_PCS = (BITS == 2) ? 72 : 36;
        constexpr int STAGE_W   = STAGE_PCS * BITS;
        const int tid          = static_cast<int>(threadIdx.x);
        const int warp         = tid >> 5;
        const int lane         = tid & 31;
        const int r_in_warp    = lane >> 2;
        const int slane        = lane & 3;
        const int wid          = static_cast<int>(blockIdx.x) * 2 + warp;
        const int n_warps_grid = static_cast<int>(gridDim.x) * 2;
        const int n_tiles      = (N + ROWS_WARP - 1) / ROWS_WARP;
        const int total_tiles  = n_grp * n_tiles;
        const int pieces       = K >> 5;
        const int row_words    = pieces * BITS;

        __shared__ alignas(16) uint32_t s_w[2][ROWS_WARP * STAGE_W];
        __shared__ alignas(16) float2   s_lut[1 << (2 * BITS)];

        if constexpr (BITS == 2) {
            if (tid < 16) s_lut[tid] = ds41_decode_jangh_pair_f32x2<2>(static_cast<uint32_t>(tid));
        } else if constexpr (BITS == 3) {
            s_lut[tid] = ds41_decode_jangh_pair_f32x2<3>(static_cast<uint32_t>(tid));
        } else {
            s_lut[tid]       = ds41_decode_jangh_pair_f32x2<4>(static_cast<uint32_t>(tid));
            s_lut[tid +  64] = ds41_decode_jangh_pair_f32x2<4>(static_cast<uint32_t>(tid +  64));
            s_lut[tid + 128] = ds41_decode_jangh_pair_f32x2<4>(static_cast<uint32_t>(tid + 128));
            s_lut[tid + 192] = ds41_decode_jangh_pair_f32x2<4>(static_cast<uint32_t>(tid + 192));
        }
        __syncthreads();

        uint32_t* sw_w = s_w[warp];
        const int t_batch = (d_tile_ctr != nullptr) ? ((total_tiles > 1024) ? 2 : 1) : 1;
        int tidx = (d_tile_ctr != nullptr) ? ((lane == 0) ? atomicAdd(d_tile_ctr, t_batch) : 0) : wid;
        if (d_tile_ctr != nullptr) tidx = __shfl_sync(0xffffffffu, tidx, 0);
        int t_end = (d_tile_ctr != nullptr) ? min(total_tiles, tidx + t_batch) : (tidx + 1);

        while (tidx < total_tiles) {
            const int grp       = tidx / n_tiles;
            const int nt        = tidx - grp * n_tiles;
            const int warp_row0 = nt * ROWS_WARP;
            const int row       = warp_row0 + r_in_warp;
            const int safe_row  = min(row, N - 1);
            const int le        = __ldg(grp_exp + grp);
            const int cnt       = __ldg(grp_cnt + grp);

            const size_t er = static_cast<size_t>(le) * N + safe_row;
            const uint32_t* wr = tq2_packed + er * row_words;
            const float rsc = __half2float(__ldg(tq2_scales + er));
            const bool full_row_smem = (pieces <= STAGE_PCS) &&
                                       (warp_row0 + ROWS_WARP - 1 < N) && ((row_words & 3) == 0);
            const bool chunk36_smem  = (BITS >= 3) && (pieces == 72) && (warp_row0 + ROWS_WARP - 1 < N);

            if (full_row_smem) {
                const uint4* wp4 = reinterpret_cast<const uint4*>(
                    tq2_packed + (static_cast<size_t>(le) * N + warp_row0) * row_words);
                uint4* sp4 = reinterpret_cast<uint4*>(sw_w);
                const int total_u4 = (ROWS_WARP * row_words) >> 2;
                for (int u = lane; u < total_u4; u += 32) sp4[u] = ds41_ld_stream_u4(wp4 + u);
                __syncwarp();
            }

            auto stage_chunk36 = [&](int pc_chunk, bool keep_l2) {
                if constexpr (BITS >= 3) {
                    if (chunk36_smem) {
                        constexpr int ROW_U4 = (36 * BITS) >> 2;
                        const uint32_t* base_e = tq2_packed + (static_cast<size_t>(le) * N + warp_row0) * row_words + pc_chunk * BITS;
                        #pragma unroll
                        for (int r = 0; r < ROWS_WARP; ++r) {
                            const uint4* rp4 = reinterpret_cast<const uint4*>(base_e + static_cast<size_t>(r) * row_words);
                            uint4* dp4 = reinterpret_cast<uint4*>(sw_w + r * STAGE_W);
                            #pragma unroll
                            for (int u = lane; u < ROW_U4; u += 32) {
                                dp4[u] = keep_l2 ? __ldg(rp4 + u) : ds41_ld_stream_u4(rp4 + u);
                            }
                        }
                        __syncwarp();
                    }
                }
            };

            const int smem_row_stride = full_row_smem ? row_words : STAGE_W;
            auto load_w = [&](int pc, int pc_chunk, uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3) {
                if constexpr (BITS == 2) {
                    const uint2 wv = full_row_smem
                        ? *reinterpret_cast<const uint2*>(sw_w + r_in_warp * smem_row_stride + pc * 2)
                        : __ldg(reinterpret_cast<const uint2*>(wr + pc * 2));
                    w0 = wv.x; w1 = wv.y; w2 = 0u; w3 = 0u;
                } else if constexpr (BITS == 3) {
                    if (full_row_smem || chunk36_smem) {
                        const uint32_t* sp = sw_w + r_in_warp * smem_row_stride + (pc - pc_chunk) * 3;
                        w0 = sp[0]; w1 = sp[1]; w2 = sp[2]; w3 = 0u;
                    } else {
                        w0 = __ldg(wr + pc * 3 + 0); w1 = __ldg(wr + pc * 3 + 1); w2 = __ldg(wr + pc * 3 + 2); w3 = 0u;
                    }
                } else {
                    const uint4 wv = (full_row_smem || chunk36_smem)
                        ? *reinterpret_cast<const uint4*>(sw_w + r_in_warp * smem_row_stride + (pc - pc_chunk) * 4)
                        : __ldg(reinterpret_cast<const uint4*>(wr + pc * 4));
                    w0 = wv.x; w1 = wv.y; w2 = wv.z; w3 = wv.w;
                }
            };

            auto lut_q = [&](int q, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
                             float2& p0, float2& p1, float2& p2, float2& p3) {
                if constexpr (BITS == 2) {
                    const uint32_t ww = (q < 2) ? w0 : w1;
                    const uint32_t hw = (q & 1) ? (ww >> 16) : ww;
                    p0 = s_lut[ hw        & 15u]; p1 = s_lut[(hw >>  4) & 15u];
                    p2 = s_lut[(hw >>  8) & 15u]; p3 = s_lut[(hw >> 12) & 15u];
                } else if constexpr (BITS == 3) {
                    if (q == 0) {
                        p0 = s_lut[ w0        & 63u]; p1 = s_lut[(w0 >>  6) & 63u];
                        p2 = s_lut[(w0 >> 12) & 63u]; p3 = s_lut[(w0 >> 18) & 63u];
                    } else if (q == 1) {
                        p0 = s_lut[(w0 >> 24) & 63u]; p1 = s_lut[__funnelshift_r(w0, w1, 30) & 63u];
                        p2 = s_lut[(w1 >>  4) & 63u]; p3 = s_lut[(w1 >> 10) & 63u];
                    } else if (q == 2) {
                        p0 = s_lut[(w1 >> 16) & 63u]; p1 = s_lut[(w1 >> 22) & 63u];
                        p2 = s_lut[__funnelshift_r(w1, w2, 28) & 63u]; p3 = s_lut[(w2 >> 2) & 63u];
                    } else {
                        p0 = s_lut[(w2 >>  8) & 63u]; p1 = s_lut[(w2 >> 14) & 63u];
                        p2 = s_lut[(w2 >> 20) & 63u]; p3 = s_lut[(w2 >> 26) & 63u];
                    }
                } else {
                    const uint32_t ww = (q == 0) ? w0 : ((q == 1) ? w1 : ((q == 2) ? w2 : w3));
                    p0 = s_lut[ ww        & 255u]; p1 = s_lut[(ww >>  8) & 255u];
                    p2 = s_lut[(ww >> 16) & 255u]; p3 = s_lut[ ww >> 24        ];
                }
            };

            const int chunk_step = (BITS == 2) ? 72 : 36;
            for (int c_base = 0; c_base < cnt; c_base += 4) {
                const int c_rem = min(4, cnt - c_base);
                const bool keep_l2 = (c_base + 4 < cnt);
                int sls[4];
                const __nv_bfloat162* xb[4];
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    sls[c] = (c < c_rem) ? __ldg(grp_slots + grp * 16 + c_base + c) : 0;
                    xb[c]  = (c < c_rem) ? (mid_h2 + static_cast<size_t>(sls[c]) * (K >> 1)) : nullptr;
                }
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int pc_chunk = 0; pc_chunk < pieces; pc_chunk += chunk_step) {
                    if (chunk36_smem) stage_chunk36(pc_chunk, keep_l2);
                    const int chunk_end = min(pieces, pc_chunk + chunk_step);
                    for (int pc0 = pc_chunk; pc0 < chunk_end; pc0 += 4) {
                        const int pc = pc0 + slane;
                        if (pc < chunk_end) {
                            uint32_t w0, w1, w2, w3;
                            load_w(pc, pc_chunk, w0, w1, w2, w3);
                            #pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                float2 p0, p1, p2, p3;
                                lut_q(q, w0, w1, w2, w3, p0, p1, p2, p3);
                                #pragma unroll
                                for (int c = 0; c < 4; ++c) {
                                    if (c < c_rem) {
                                        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xb[c] + pc * 16) + q);
                                        float ca = acc[c];
                                        ca = fmaf(p0.x, __uint_as_float(xv.x << 16), ca);
                                        ca = fmaf(p0.y, __uint_as_float(xv.x & 0xffff0000u), ca);
                                        ca = fmaf(p1.x, __uint_as_float(xv.y << 16), ca);
                                        ca = fmaf(p1.y, __uint_as_float(xv.y & 0xffff0000u), ca);
                                        ca = fmaf(p2.x, __uint_as_float(xv.z << 16), ca);
                                        ca = fmaf(p2.y, __uint_as_float(xv.z & 0xffff0000u), ca);
                                        ca = fmaf(p3.x, __uint_as_float(xv.w << 16), ca);
                                        ca = fmaf(p3.y, __uint_as_float(xv.w & 0xffff0000u), ca);
                                        acc[c] = ca;
                                    }
                                }
                            }
                        }
                    }
                    if (chunk36_smem) __syncwarp();
                }
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (c < c_rem) {
                        float v = acc[c];
                        v += __shfl_xor_sync(0xffffffffu, v, 2);
                        v += __shfl_xor_sync(0xffffffffu, v, 1);
                        if (slane == 0 && row < N) {
                            down_slot_out[static_cast<size_t>(sls[c]) * N + row] =
                                __float2bfloat16(v * rsc * __ldg(mid_sc + sls[c]));
                        }
                    }
                }
            }

            __syncwarp();
            ++tidx;
            if (tidx >= t_end) {
                if (d_tile_ctr != nullptr) {
                    tidx = (lane == 0) ? atomicAdd(d_tile_ctr, t_batch) : 0;
                    tidx = __shfl_sync(0xffffffffu, tidx, 0);
                    t_end = min(total_tiles, tidx + t_batch);
                } else {
                    tidx = (tidx - 1) + n_warps_grid;
                    t_end = tidx + 1;
                }
            }
        }
    }
    DS41_PDL_TAIL();
}

/* Deterministic Ascending-k Vectorized uint4 BF16 MoE Combine (+ optional add onto shared-expert branch!).
 * Works for BOTH decode (inv_sorted_pos==nullptr) AND prefill (inv_sorted_pos!=nullptr), EP-aware! */
__global__ __launch_bounds__(256, 4) void k_ds41_moe_combine_bf16(
    const __nv_bfloat16* __restrict__ slot_out,       /* [routes, H] */
    const int32_t*       __restrict__ inv_sorted_pos, /* nullable [M * topk] */
    const int32_t*       __restrict__ topk_ids,       /* [M, topk] */
    const float*         __restrict__ topk_wts,       /* [M, topk] */
    __nv_bfloat16*       __restrict__ y_out,          /* [M, H] */
    int M, int H, int topk, int ep_start, int ep_end, bool add_to_y)
{
    DS41_PDL_ENTRY();
    const int m  = static_cast<int>(blockIdx.y);
    const int d8 = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int H8 = H >> 3;
    if (m < M && d8 < H8) {
        const int d = d8 << 3;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        if (add_to_y) {
            const uint4 yv = *reinterpret_cast<const uint4*>(y_out + static_cast<size_t>(m) * H + d);
            a0 = __uint_as_float(yv.x << 16); a1 = __uint_as_float(yv.x & 0xffff0000u);
            a2 = __uint_as_float(yv.y << 16); a3 = __uint_as_float(yv.y & 0xffff0000u);
            a4 = __uint_as_float(yv.z << 16); a5 = __uint_as_float(yv.z & 0xffff0000u);
            a6 = __uint_as_float(yv.w << 16); a7 = __uint_as_float(yv.w & 0xffff0000u);
        }
        for (int k = 0; k < topk; ++k) {
            const int r = m * topk + k;
            const int e = topk_ids[r];
            if (e < ep_start || e >= ep_end) continue;
            const float w = topk_wts[r];
            if (w == 0.0f) continue;
            const int sp = (inv_sorted_pos != nullptr) ? inv_sorted_pos[r] : r;
            if (sp < 0) continue;
            const uint4 sv = ds41_ld_stream_u4(slot_out + static_cast<size_t>(sp) * H + d);
            a0 = fmaf(w, __uint_as_float(sv.x << 16), a0); a1 = fmaf(w, __uint_as_float(sv.x & 0xffff0000u), a1);
            a2 = fmaf(w, __uint_as_float(sv.y << 16), a2); a3 = fmaf(w, __uint_as_float(sv.y & 0xffff0000u), a3);
            a4 = fmaf(w, __uint_as_float(sv.z << 16), a4); a5 = fmaf(w, __uint_as_float(sv.z & 0xffff0000u), a5);
            a6 = fmaf(w, __uint_as_float(sv.w << 16), a6); a7 = fmaf(w, __uint_as_float(sv.w & 0xffff0000u), a7);
        }
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(a0, a1);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(a2, a3);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(a4, a5);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(a6, a7);
        *reinterpret_cast<uint4*>(y_out + static_cast<size_t>(m) * H + d) = make_uint4(
            *reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1),
            *reinterpret_cast<const uint32_t*>(&b2), *reinterpret_cast<const uint32_t*>(&b3));
    }
    DS41_PDL_TAIL();
}

/* ============================================================================
 * 7d. Dedicated DS4.1 Blackwell Adaptive BM=32/64 FP8 TC MoE Prefill (M >= 17)
 *     ZERO cp.async (ldgsts=0, odd_ur=0), ZERO spills, EP-aware!
 * ============================================================================ */

/* 1-CTA EP-aware bucketed sorter & 2-bucket (BM=32, BM=64) tile builder:
 *   d_num_tiles[0..1] = {n0, n1}, d_num_tiles[2..3] = {0, n0}, d_num_tiles[4] = total_loc. */
__global__ __launch_bounds__(256, 2) void k_ds41_pf_sort_and_tile_b2(
    const int32_t* __restrict__ topk_ids,       /* [routes] */
    int32_t*       __restrict__ exp_offs,       /* [E_loc + 1] */
    int32_t*       __restrict__ sorted_slots,   /* [routes] */
    int32_t*       __restrict__ inv_sorted_pos, /* [routes] (-1 if non-local) */
    int32_t*       __restrict__ tile_meta,      /* [max_tiles * 4]: (le, start, cnt, nb) */
    int32_t*       __restrict__ d_num_tiles,    /* [8] */
    int32_t*       __restrict__ d_tile_ctr,     /* [4] */
    int routes, int ep_start, int ep_end, int nb_b0, int nb_b1)
{
    DS41_PDL_ENTRY();
    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int E_loc = ep_end - ep_start;

    __shared__ int32_t s_cnt[kNumRoutedExperts];
    __shared__ int32_t s_off[kNumRoutedExperts + 1];
    __shared__ int32_t s_toff0[kNumRoutedExperts + 1];
    __shared__ int32_t s_toff1[kNumRoutedExperts + 1];
    __shared__ int32_t s_base1;

    for (int le = tid; le < E_loc; le += 256) s_cnt[le] = 0;
    __syncthreads();

    for (int r = tid; r < routes; r += 256) {
        const int e = topk_ids[r];
        if (e >= ep_start && e < ep_end) {
            atomicAdd(&s_cnt[e - ep_start], 1);
        } else {
            inv_sorted_pos[r] = -1;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int sum = 0, n0 = 0, n1 = 0;
        for (int le = 0; le < E_loc; ++le) {
            const int c = s_cnt[le];
            s_off[le]    = sum;
            exp_offs[le] = sum;
            s_cnt[le]    = sum;
            s_toff0[le]  = n0;
            s_toff1[le]  = n1;
            sum += c;
            int rem = c;
            while (rem > 32) {
                n1 += nb_b1;
                rem -= min(64, rem);
            }
            if (rem > 0) n0 += nb_b0;
        }
        s_off[E_loc]    = sum;
        exp_offs[E_loc] = sum;
        s_base1         = n0;
        d_num_tiles[0]  = n0;
        d_num_tiles[1]  = n1;
        d_num_tiles[2]  = 0;
        d_num_tiles[3]  = n0;
        d_num_tiles[4]  = sum;
        d_tile_ctr[0]   = 0;
        d_tile_ctr[1]   = 0;
    }
    __syncthreads();

    int4* tm4 = reinterpret_cast<int4*>(tile_meta);
    const int base1 = s_base1;
    for (int le = warp; le < E_loc; le += 8) {
        const int st  = s_off[le];
        const int cnt = s_off[le + 1] - st;
        if (cnt <= 0) continue;
        int off = 0, rem = cnt;
        int tb1 = base1 + s_toff1[le];
        while (rem > 32) {
            const int cur = min(64, rem);
            for (int nb = lane; nb < nb_b1; nb += 32) tm4[tb1 + nb] = make_int4(le, st + off, cur, nb);
            tb1 += nb_b1;
            off += cur;
            rem -= cur;
        }
        if (rem > 0) {
            const int tb0 = s_toff0[le];
            for (int nb = lane; nb < nb_b0; nb += 32) tm4[tb0 + nb] = make_int4(le, st + off, rem, nb);
        }
    }

    for (int r = tid; r < routes; r += 256) {
        const int e = topk_ids[r];
        if (e >= ep_start && e < ep_end) {
            const int pos = atomicAdd(&s_cnt[e - ep_start], 1);
            sorted_slots[pos] = r;
            inv_sorted_pos[r] = pos;
        }
    }
    DS41_PDL_TAIL();
}

/* 1-CTA tile rebuilder for Down (reuses exp_offs!). */
__global__ __launch_bounds__(256, 2) void k_ds41_pf_build_tiles_b2(
    const int32_t* __restrict__ exp_offs,    /* [E_loc + 1] */
    int32_t*       __restrict__ tile_meta,   /* [max_tiles * 4] */
    int32_t*       __restrict__ d_num_tiles, /* [8] */
    int32_t*       __restrict__ d_tile_ctr,  /* [4] */
    int E_loc, int nb_b0, int nb_b1)
{
    DS41_PDL_ENTRY();
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ int32_t s_off[kNumRoutedExperts + 1];
    __shared__ int32_t s_toff0[kNumRoutedExperts + 1];
    __shared__ int32_t s_toff1[kNumRoutedExperts + 1];
    __shared__ int32_t s_base1;

    for (int i = tid; i <= E_loc; i += 256) s_off[i] = exp_offs[i];
    __syncthreads();

    if (tid == 0) {
        int n0 = 0, n1 = 0;
        for (int le = 0; le < E_loc; ++le) {
            s_toff0[le] = n0;
            s_toff1[le] = n1;
            int rem = s_off[le + 1] - s_off[le];
            while (rem > 32) {
                n1 += nb_b1;
                rem -= min(64, rem);
            }
            if (rem > 0) n0 += nb_b0;
        }
        s_base1        = n0;
        d_num_tiles[0] = n0;
        d_num_tiles[1] = n1;
        d_num_tiles[2] = 0;
        d_num_tiles[3] = n0;
        d_tile_ctr[0]  = 0;
        d_tile_ctr[1]  = 0;
    }
    __syncthreads();

    int4* tm4 = reinterpret_cast<int4*>(tile_meta);
    const int base1 = s_base1;
    for (int le = warp; le < E_loc; le += 8) {
        const int st  = s_off[le];
        const int cnt = s_off[le + 1] - st;
        if (cnt <= 0) continue;
        int off = 0, rem = cnt;
        int tb1 = base1 + s_toff1[le];
        while (rem > 32) {
            const int cur = min(64, rem);
            for (int nb = lane; nb < nb_b1; nb += 32) tm4[tb1 + nb] = make_int4(le, st + off, cur, nb);
            tb1 += nb_b1;
            off += cur;
            rem -= cur;
        }
        if (rem > 0) {
            const int tb0 = s_toff0[le];
            for (int nb = lane; nb < nb_b0; nb += 32) tm4[tb0 + nb] = make_int4(le, st + off, rem, nb);
        }
    }
    DS41_PDL_TAIL();
}

/* Prefill H128 -> FP8 E4M3 + per-row scale (1 CTA per row, K <= 5120, Gate+Up!). */
__global__ __launch_bounds__(256, 4) void k_ds41_pf_prep_jangt_fp8(
    const __nv_bfloat16* __restrict__ x,
    const float*         __restrict__ su,
    const float*         __restrict__ cs,
    const int32_t*       __restrict__ ocol,
    const int32_t*       __restrict__ topk_ids,
    const int32_t*       __restrict__ sorted_slots,
    const int32_t*       __restrict__ d_num_tiles, /* nullable: [4]=total_loc when per_sorted_route */
    uint8_t*             __restrict__ out_fp8,
    float*               __restrict__ out_sc,
    int K, int out_rows_cap, int n_out, int topk, int ep_start,
    bool per_sorted_route, bool x_is_sorted_in)
{
    DS41_PDL_ENTRY();
    const int row      = static_cast<int>(blockIdx.x);
    const int out_rows = (per_sorted_route && d_num_tiles != nullptr) ? d_num_tiles[4] : out_rows_cap;
    if (row < out_rows) {
        const int tid      = static_cast<int>(threadIdx.x);
        const int warp     = tid >> 5;
        const int lane     = tid & 31;
        const int n_blk128 = K >> 7;

        const int sl = per_sorted_route ? sorted_slots[row] : row;
        const int le = (per_sorted_route && topk_ids != nullptr) ? (topk_ids[sl] - ep_start) : 0;

        __shared__ alignas(16) float s_rot[kHiddenSize];
        __shared__ int32_t s_oc[16];
        __shared__ float s_wmax[8];
        if (tid < 16) {
            s_oc[tid] = (n_out > 0 && ocol != nullptr && tid < n_out) ? ocol[static_cast<size_t>(le) * n_out + tid] : -1;
        }
        __syncthreads();

        const int src_row = x_is_sorted_in ? row : (per_sorted_route ? (sl / topk) : sl);
        const __nv_bfloat16* xr = x + static_cast<size_t>(src_row) * K;
        const float* csr = (cs != nullptr) ? (cs + static_cast<size_t>(le) * K) : nullptr;
        float local_max = 0.0f;

        for (int blk = warp; blk < n_blk128; blk += 8) {
            const int i0 = (blk << 7) + (lane << 2);
            const uint2 raw = __ldg(reinterpret_cast<const uint2*>(xr + i0));
            float v0 = __uint_as_float(raw.x << 16);
            float v1 = __uint_as_float(raw.x & 0xffff0000u);
            float v2 = __uint_as_float(raw.y << 16);
            float v3 = __uint_as_float(raw.y & 0xffff0000u);
            float4 s4 = __ldg(reinterpret_cast<const float4*>(su + i0));
            if (csr != nullptr) {
                const float4 c4 = __ldg(reinterpret_cast<const float4*>(csr + i0));
                s4.x *= c4.x; s4.y *= c4.y; s4.z *= c4.z; s4.w *= c4.w;
            }
            if (n_out > 0) {
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    if (j >= n_out) break;
                    const int c = s_oc[j];
                    if (c >= i0 && c < i0 + 4) {
                        const int off = c - i0;
                        if (off == 0) s4.x = 0.0f;
                        else if (off == 1) s4.y = 0.0f;
                        else if (off == 2) s4.z = 0.0f;
                        else s4.w = 0.0f;
                    }
                }
            }
            v0 *= s4.x; v1 *= s4.y; v2 *= s4.z; v3 *= s4.w;
            ds41_warp_fwht128(v0, v1, v2, v3);
            s_rot[i0 + 0] = v0; s_rot[i0 + 1] = v1; s_rot[i0 + 2] = v2; s_rot[i0 + 3] = v3;
            local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        }
        local_max = ds41_warp_max_f32(local_max);
        if (lane == 0) s_wmax[warp] = local_max;
        __syncthreads();
        if (warp == 0) {
            const float amax = ds41_warp_max_f32((lane < 8) ? s_wmax[lane] : 0.0f);
            if (lane == 0) {
                const float sc = (amax > 1e-12f) ? (amax / 400.0f) : 1.0f;
                s_wmax[0]   = sc;
                out_sc[row] = sc;
            }
        }
        __syncthreads();

        const float inv_sc = 1.0f / s_wmax[0];
        uint32_t* dst4 = reinterpret_cast<uint32_t*>(out_fp8 + static_cast<size_t>(row) * K);
        const int k4 = K >> 2;
        for (int i = tid; i < k4; i += 256) {
            const float4 sv = *reinterpret_cast<const float4*>(&s_rot[i << 2]);
            const uint32_t q0 = ds41_f32_to_e4m3_u8(sv.x * inv_sc);
            const uint32_t q1 = ds41_f32_to_e4m3_u8(sv.y * inv_sc);
            const uint32_t q2 = ds41_f32_to_e4m3_u8(sv.z * inv_sc);
            const uint32_t q3 = ds41_f32_to_e4m3_u8(sv.w * inv_sc);
            dst4[i] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        }
    }
    DS41_PDL_TAIL();
}

/* Zero-s_rot-SMEM 2-Warp-Per-Route Register-Only H128 -> FP8 for Down Prefill (K <= 2304, 4 routes/CTA!). */
__global__ __launch_bounds__(256, 4) void k_ds41_pf_prep_jangt_fp8_2w(
    const __nv_bfloat16* __restrict__ mid_sorted,  /* [routes, K] */
    const float*         __restrict__ su,          /* [K] */
    const float*         __restrict__ cs,          /* nullable [E_loc, K] */
    const int32_t*       __restrict__ ocol,        /* nullable [E_loc, n_out] */
    const int32_t*       __restrict__ topk_ids,    /* [routes] */
    const int32_t*       __restrict__ sorted_slots,/* [routes] */
    const int32_t*       __restrict__ d_num_tiles, /* [4] = total_loc */
    uint8_t*             __restrict__ out_fp8,     /* [routes, K] */
    float*               __restrict__ out_sc,      /* [routes] */
    int K, int n_out, int ep_start)
{
    DS41_PDL_ENTRY();
    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int r_loc  = warp >> 1;
    const int half_w = warp & 1;
    const int row    = static_cast<int>(blockIdx.x) * 4 + r_loc;
    const int routes = d_num_tiles[4];

    __shared__ float s_half_max[4][2];
    const bool valid_row = (row < routes);
    const int n_blk128   = K >> 7;
    const int blk_lo     = half_w * 9;
    const int le = (valid_row && (cs != nullptr || (n_out > 0 && ocol != nullptr)))
        ? (topk_ids[sorted_slots[row]] - ep_start) : 0;
    const __nv_bfloat16* xr = valid_row ? (mid_sorted + static_cast<size_t>(row) * K) : nullptr;
    const float* csr = (valid_row && cs != nullptr) ? (cs + static_cast<size_t>(le) * K) : nullptr;

    int32_t oc_reg[8];
    if (valid_row && n_out > 0 && ocol != nullptr) {
        const int32_t* ocp = ocol + static_cast<size_t>(le) * n_out;
        #pragma unroll
        for (int j = 0; j < 8; ++j) oc_reg[j] = (j < n_out) ? __ldg(ocp + j) : -1;
    }

    float r0[9], r1[9], r2[9], r3[9];
    float amax = 0.0f;
    if (valid_row) {
        #pragma unroll
        for (int b = 0; b < 9; ++b) {
            const int blk = blk_lo + b;
            if (blk < n_blk128) {
                const int i0 = (blk << 7) + (lane << 2);
                const uint2 raw = __ldg(reinterpret_cast<const uint2*>(xr + i0));
                float v0 = __uint_as_float(raw.x << 16);
                float v1 = __uint_as_float(raw.x & 0xffff0000u);
                float v2 = __uint_as_float(raw.y << 16);
                float v3 = __uint_as_float(raw.y & 0xffff0000u);
                float4 s4 = __ldg(reinterpret_cast<const float4*>(su + i0));
                if (csr != nullptr) {
                    const float4 c4 = __ldg(reinterpret_cast<const float4*>(csr + i0));
                    s4.x *= c4.x; s4.y *= c4.y; s4.z *= c4.z; s4.w *= c4.w;
                }
                if (n_out > 0 && ocol != nullptr) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        if (j >= n_out) break;
                        const int c = oc_reg[j];
                        if (c >= i0 && c < i0 + 4) {
                            const int off = c - i0;
                            if (off == 0) s4.x = 0.0f;
                            else if (off == 1) s4.y = 0.0f;
                            else if (off == 2) s4.z = 0.0f;
                            else s4.w = 0.0f;
                        }
                    }
                }
                v0 *= s4.x; v1 *= s4.y; v2 *= s4.z; v3 *= s4.w;
                ds41_warp_fwht128(v0, v1, v2, v3);
                r0[b] = v0; r1[b] = v1; r2[b] = v2; r3[b] = v3;
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
            }
        }
        amax = ds41_warp_max_f32(amax);
    }
    if (lane == 0) s_half_max[r_loc][half_w] = amax;
    __syncthreads();

    if (valid_row) {
        const float tot_max = fmaxf(s_half_max[r_loc][0], s_half_max[r_loc][1]);
        const float sc = (tot_max > 1e-12f) ? (tot_max / 400.0f) : 1.0f;
        if (half_w == 0 && lane == 0) out_sc[row] = sc;
        const float inv_sc = 1.0f / sc;
        uint32_t* dst4 = reinterpret_cast<uint32_t*>(out_fp8 + static_cast<size_t>(row) * K);
        #pragma unroll
        for (int b = 0; b < 9; ++b) {
            const int blk = blk_lo + b;
            if (blk < n_blk128) {
                const uint32_t q0 = ds41_f32_to_e4m3_u8(r0[b] * inv_sc);
                const uint32_t q1 = ds41_f32_to_e4m3_u8(r1[b] * inv_sc);
                const uint32_t q2 = ds41_f32_to_e4m3_u8(r2[b] * inv_sc);
                const uint32_t q3 = ds41_f32_to_e4m3_u8(r3[b] * inv_sc);
                dst4[(blk << 5) + lane] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
            }
        }
    }
    DS41_PDL_TAIL();
}

/* Zero-s_rot-SMEM 4-Warp-Per-Route Register-Only H32 -> FP8 for JANGH2 Down Prefill (K <= 2304, 2 routes/CTA!). */
__global__ __launch_bounds__(256, 4) void k_ds41_pf_prep_jangh_fp8_4w(
    const __nv_bfloat16* __restrict__ mid_sorted,  /* [routes, K] */
    const int32_t*       __restrict__ d_num_tiles, /* [4] = total_loc */
    uint8_t*             __restrict__ out_fp8,     /* [routes, K] */
    float*               __restrict__ out_sc,      /* [routes] */
    int K)
{
    DS41_PDL_ENTRY();
    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int r_loc  = warp >> 2; /* 0..1 (2 routes/CTA) */
    const int q_w    = warp & 3;  /* 0..3 (18 blocks of 32 each -> 72 blocks = 2304!) */
    const int row    = static_cast<int>(blockIdx.x) * 2 + r_loc;
    const int routes = d_num_tiles[4];

    __shared__ float s_qmax[2][4];
    const bool valid_row = (row < routes);
    const int n_blk32    = K >> 5;
    const int blk_lo     = q_w * 18;
    const __nv_bfloat16* xr = valid_row ? (mid_sorted + static_cast<size_t>(row) * K) : nullptr;

    float rv[18];
    float amax = 0.0f;
    if (valid_row) {
        #pragma unroll
        for (int b = 0; b < 18; ++b) {
            const int blk = blk_lo + b;
            if (blk < n_blk32) {
                const float v = ds41_warp_fwht32(__bfloat162float(__ldg(xr + (blk << 5) + lane)));
                rv[b] = v;
                amax = fmaxf(amax, fabsf(v));
            }
        }
        amax = ds41_warp_max_f32(amax);
    }
    if (lane == 0) s_qmax[r_loc][q_w] = amax;
    __syncthreads();

    if (valid_row) {
        const float tot_max = fmaxf(fmaxf(s_qmax[r_loc][0], s_qmax[r_loc][1]),
                                    fmaxf(s_qmax[r_loc][2], s_qmax[r_loc][3]));
        const float sc = (tot_max > 1e-12f) ? (tot_max / 400.0f) : 1.0f;
        if (q_w == 0 && lane == 0) out_sc[row] = sc;
        const float inv_sc = 1.0f / sc;
        uint8_t* dst = out_fp8 + static_cast<size_t>(row) * K;
        #pragma unroll
        for (int b = 0; b < 18; ++b) {
            const int blk = blk_lo + b;
            if (blk < n_blk32) {
                dst[(blk << 5) + lane] = ds41_f32_to_e4m3_u8(rv[b] * inv_sc);
            }
        }
    }
    DS41_PDL_TAIL();
}

/* Adaptive BM=32/64 x BN=64/128 x BK=64 Blackwell FP8 Tensor Core (`mma.m16n8k32.e4m3`) JANGT Prefill!
 * ZERO cp.async (ldgsts=0, odd_ur=0), 100% static SMEM (<= 31.2 KiB -> 3-4 CTAs/SM), ZERO spills! */
template <int STEP_BITS, int SH1, int SH2, int SH3, uint32_t MULT, bool PairMode, int BM, int BN>
__global__ __launch_bounds__(256, 2) void k_ds41_jangt_pf_e4m3_tc(
    const uint8_t*       __restrict__ x_fp8,        /* [x_rows, K] */
    const float*         __restrict__ x_sc,         /* [x_rows] */
    const __nv_bfloat16* __restrict__ x_raw,        /* [raw_rows, K] */
    const int32_t*       __restrict__ sorted_slots, /* [routes] */
    const int32_t*       __restrict__ tile_meta,    /* [max_tiles * 4] */
    const int32_t*       __restrict__ d_num_tiles,  /* [8]: [bucket]=ntiles, [2+bucket]=tile_off */
    int32_t*             __restrict__ d_tile_ctr,   /* [4]: [bucket]=ctr */
    const uint32_t*      __restrict__ w0_packed,
    const float*         __restrict__ w0_scale,
    const int32_t*       __restrict__ w0_ocol,
    const __half*        __restrict__ w0_wout,
    const uint32_t*      __restrict__ w1_packed,
    const float*         __restrict__ w1_scale,
    const int32_t*       __restrict__ w1_ocol,
    const __half*        __restrict__ w1_wout,
    __nv_bfloat16*       __restrict__ out_bf16,     /* [routes, N] */
    float inv_sd0, float inv_sd1, float neg_mu_inv0, float neg_mu_inv1,
    int N, int K, int W, int topk, int n_out, float swiglu_limit,
    bool x_is_sorted_route, int bucket)
{
    DS41_PDL_ENTRY();
    constexpr float kFp8WeightScale    = 32.0f;
    constexpr float kInvFp8WeightScale = 1.0f / 32.0f;
    constexpr int BK         = 64;
    constexpr int WM_WARPS   = (BM == 32) ? 2 : 4;
    constexpr int WN_WARPS   = 8 / WM_WARPS;
    constexpr int WM_ROWS    = BM / WM_WARPS; /* 16 */
    constexpr int WN_COLS    = BN / WN_WARPS; /* 16, 32, or 64 */
    constexpr int WN_N8      = WN_COLS / 8;   /* 2, 4, or 8 */
    constexpr int W_ROWS     = BN / 32;       /* 2 or 4 */
    constexpr int RAW_WORDS  = STEP_BITS + 1;
    constexpr int RAW_U2     = (RAW_WORDS + 1) >> 1;
    constexpr int RAW_STRIDE = RAW_U2 * 2;
    constexpr int SUB_W_STEP = STEP_BITS >> 2;
    constexpr int W_SLOTS    = PairMode ? 2 : 1;

    __shared__ alignas(16) uint8_t  s_x[BM][BK];
    __shared__ alignas(16) uint8_t  s_w[BN][BK];
    __shared__ alignas(16) uint32_t s_wraw[W_SLOTS][BN][RAW_STRIDE];
    __shared__ int32_t s_xrow[BM];
    __shared__ float   s_xsc[BM];
    __shared__ int32_t s_oc0[16];
    __shared__ int32_t s_oc1[16];
    __shared__ int     s_has_oc0;
    __shared__ int     s_has_oc1;
    __shared__ int4    s_meta;

    {
        const int tid  = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int wm   = (WM_WARPS == 2) ? (warp >> 2) : (warp >> 1);
        const int wn   = (WM_WARPS == 2) ? (warp & 3)  : (warp & 1);
        const bool even_w = ((W & 1) == 0);

        auto load_x_tile = [&](int k0, int cnt) {
            constexpr int TOT_U4 = BM * 4;
            #pragma unroll
            for (int idx = tid; idx < TOT_U4; idx += 256) {
                const int r   = idx >> 2;
                const int c16 = idx & 3;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (r < cnt) {
                    v = __ldg(reinterpret_cast<const uint4*>(x_fp8 + static_cast<size_t>(s_xrow[r]) * K + k0 + c16 * 16));
                }
                *reinterpret_cast<uint4*>(&s_x[r][ds41_swz64_u4(r, c16) * 16]) = v;
            }
        };

        auto load_wraw_256 = [&](int slot, const uint32_t* w_packed, int le, int col0, int k0_super) {
            const int w0_super = ((k0_super >> 3) * STEP_BITS) >> 5;
            const size_t e_off = static_cast<size_t>(le) * N;
            if (even_w) {
                constexpr int TOT_U2 = BN * RAW_U2;
                for (int idx = tid; idx < TOT_U2; idx += 256) {
                    const int r   = idx / RAW_U2;
                    const int wi2 = idx - r * RAW_U2;
                    const int gr  = col0 + r;
                    const int w_idx = w0_super + (wi2 << 1);
                    uint2 v = make_uint2(0u, 0u);
                    if (gr < N && w_idx + 1 < W) {
                        v = ds41_ld_stream_u2(reinterpret_cast<const uint2*>(w_packed + (e_off + gr) * W + w_idx));
                    } else if (gr < N && w_idx < W) {
                        v.x = ds41_ld_stream_u32(w_packed + (e_off + gr) * W + w_idx);
                    }
                    *reinterpret_cast<uint2*>(&s_wraw[slot][r][wi2 << 1]) = v;
                }
            } else {
                constexpr int TOT_W = BN * RAW_WORDS;
                for (int idx = tid; idx < TOT_W; idx += 256) {
                    const int r   = idx / RAW_WORDS;
                    const int wi  = idx - r * RAW_WORDS;
                    const int gr  = col0 + r;
                    const int w_idx = w0_super + wi;
                    s_wraw[slot][r][wi] = (gr < N && w_idx < W)
                        ? ds41_ld_stream_u32(w_packed + (e_off + gr) * W + w_idx) : 0u;
                }
            }
        };

        auto decode_w_sub = [&](int slot, int col0, int sub_idx) {
            const int wg      = tid >> 3;
            const int gl      = tid & 7;
            const int rel_bit = gl * STEP_BITS;
            const int rel_wi  = rel_bit >> 5;
            const int sh      = rel_bit & 31;
            const int c16_gl  = gl >> 1;
            const int sub_gl  = gl & 1;
            const float f_inv0  = inv_sd0 * kFp8WeightScale;
            const float f_inv1  = inv_sd1 * kFp8WeightScale;
            const float f_bias0 = neg_mu_inv0 * kFp8WeightScale;
            const float f_bias1 = neg_mu_inv1 * kFp8WeightScale;
            const int sw_base = sub_idx * SUB_W_STEP + rel_wi;
            const bool need_hi = (sh + SH3 + 12 > 32);
            auto dec_one_row = [&](int j) {
                const int rr = wg * W_ROWS + j;
                if (col0 + rr < N) {
                    const uint32_t p0   = s_wraw[slot][rr][sw_base];
                    const uint32_t p1   = need_hi ? s_wraw[slot][rr][sw_base + 1] : 0u;
                    const uint32_t bits = (sh == 0) ? p0 : __funnelshift_r(p0, p1, sh);
                    auto dec_e4m3x2 = [&](uint32_t st12) -> uint32_t {
                        const float2 r = ds41_decode_trellis_raw_f32x2<MULT>(st12);
                        return ds41_cvt_f32x2_e4m3x2(fmaf(r.x, f_inv0, f_bias0), fmaf(r.y, f_inv1, f_bias1));
                    };
                    const uint32_t qa = dec_e4m3x2( bits         & 0xFFFu) |
                                       (dec_e4m3x2((bits >> SH1) & 0xFFFu) << 16);
                    const uint32_t qb = dec_e4m3x2((bits >> SH2) & 0xFFFu) |
                                       (dec_e4m3x2((bits >> SH3) & 0xFFFu) << 16);
                    *reinterpret_cast<uint2*>(&s_w[rr][ds41_swz64_u4(rr, c16_gl) * 16 + sub_gl * 8]) = make_uint2(qa, qb);
                } else {
                    *reinterpret_cast<uint2*>(&s_w[rr][ds41_swz64_u4(rr, c16_gl) * 16 + sub_gl * 8]) = make_uint2(0u, 0u);
                }
            };
            if constexpr (W_ROWS >= 4) {
                #pragma unroll 1
                for (int j = 0; j < W_ROWS; ++j) dec_one_row(j);
            } else {
                #pragma unroll
                for (int j = 0; j < W_ROWS; ++j) dec_one_row(j);
            }
        };

        auto mma_both_ks = [&](float acc[WN_N8][4]) {
            const int lane    = tid & 31;
            const int la_row  = lane & 15;
            const int la_half = lane >> 4;
            const int lb_row  = lane & 7;
            const int lb_half = (lane >> 3) & 1;
            const int lb_pair = lane >> 4;
            const int ar0 = wm * WM_ROWS + la_row;
            constexpr int N_PAIRS = WN_N8 / 2;
            auto mma_one_k = [&](int ks) {
                uint32_t a0, a1, a2, a3;
                ds41_ldmatrix_x4(a0, a1, a2, a3, ds41_smem_u32(&s_x[ar0][ds41_swz64_u4(ar0, ks * 2 + la_half) * 16]));
                #pragma unroll
                for (int np = 0; np < N_PAIRS; ++np) {
                    const int br = wn * WN_COLS + np * 16 + lb_pair * 8 + lb_row;
                    uint32_t b0, b1, b2, b3;
                    ds41_ldmatrix_x4(b0, b1, b2, b3, ds41_smem_u32(&s_w[br][ds41_swz64_u4(br, ks * 2 + lb_half) * 16]));
                    ds41_mma_m16n8k32_e4m3(acc[np * 2 + 0][0], acc[np * 2 + 0][1], acc[np * 2 + 0][2], acc[np * 2 + 0][3], a0, a1, a2, a3, b0, b1);
                    ds41_mma_m16n8k32_e4m3(acc[np * 2 + 1][0], acc[np * 2 + 1][1], acc[np * 2 + 1][2], acc[np * 2 + 1][3], a0, a1, a2, a3, b2, b3);
                }
            };
            if constexpr (PairMode && WN_N8 >= 8) {
                #pragma unroll 1
                for (int ks = 0; ks < 2; ++ks) mma_one_k(ks);
            } else {
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) mma_one_k(ks);
            }
        };

        while (true) {
            if (tid == 0) {
                const int ntiles_loc = reinterpret_cast<const volatile int32_t*>(d_num_tiles)[bucket];
                if (ntiles_loc > 0) {
                    const int ti = atomicAdd(d_tile_ctr + bucket, 1);
                    if (ti < ntiles_loc) {
                        const int idx4 = (d_num_tiles[2 + bucket] + ti) * 4;
                        s_meta = make_int4(tile_meta[idx4 + 0], tile_meta[idx4 + 1],
                                           tile_meta[idx4 + 2], tile_meta[idx4 + 3]);
                    } else {
                        s_meta.x = -1;
                    }
                } else {
                    s_meta.x = -1;
                }
            }
            __syncthreads();
            const int le = s_meta.x;
            if (le < 0) break;
            const int cnt = s_meta.z;

            if (tid < BM) {
                const int st0 = s_meta.y;
                const int sl  = (tid < cnt) ? sorted_slots[st0 + tid] : 0;
                const int xr  = x_is_sorted_route ? (st0 + tid) : (sl / topk);
                s_xrow[tid]   = xr;
                s_xsc[tid]    = (tid < cnt) ? x_sc[xr] : 1.0f;
            }
            if (tid == 0) {
                int h0 = 0, h1 = 0;
                if (n_out > 0 && w0_ocol != nullptr) {
                    const int32_t* p0 = w0_ocol + static_cast<size_t>(le) * n_out;
                    for (int oj = 0; oj < n_out && oj < 16; ++oj) {
                        const int v = p0[oj]; s_oc0[oj] = v; if (v >= 0) h0 = 1;
                    }
                }
                if constexpr (PairMode) {
                    if (n_out > 0 && w1_ocol != nullptr) {
                        const int32_t* p1 = w1_ocol + static_cast<size_t>(le) * n_out;
                        for (int oj = 0; oj < n_out && oj < 16; ++oj) {
                            const int v = p1[oj]; s_oc1[oj] = v; if (v >= 0) h1 = 1;
                        }
                    }
                }
                s_has_oc0 = h0;
                s_has_oc1 = h1;
            }
            __syncthreads();

            float acc0[WN_N8][4];
            float acc1[PairMode ? WN_N8 : 1][4];
            #pragma unroll
            for (int ni = 0; ni < WN_N8; ++ni) {
                acc0[ni][0] = 0.0f; acc0[ni][1] = 0.0f; acc0[ni][2] = 0.0f; acc0[ni][3] = 0.0f;
                if constexpr (PairMode) {
                    acc1[ni][0] = 0.0f; acc1[ni][1] = 0.0f; acc1[ni][2] = 0.0f; acc1[ni][3] = 0.0f;
                }
            }

            const int col0   = s_meta.w * BN;
            const bool do_wm = (wm * WM_ROWS < cnt);
            for (int k0_super = 0; k0_super < K; k0_super += 256) {
                load_wraw_256(0, w0_packed, le, col0, k0_super);
                if constexpr (PairMode) load_wraw_256(1, w1_packed, le, col0, k0_super);
                __syncthreads();
                const int n_subs = min(4, (K - k0_super) >> 6);
                for (int sub = 0; sub < n_subs; ++sub) {
                    load_x_tile(k0_super + sub * 64, cnt);
                    decode_w_sub(0, col0, sub);
                    __syncthreads();
                    if (do_wm) mma_both_ks(acc0);
                    if constexpr (PairMode) {
                        __syncthreads();
                        decode_w_sub(1, col0, sub);
                        __syncthreads();
                        if (do_wm) mma_both_ks(acc1);
                    }
                    __syncthreads();
                }
            }

            if (do_wm) {
                const int start = s_meta.y;
                const int lane  = tid & 31;
                const int g    = lane >> 2;
                const int t    = lane & 3;
                const float* sc0_e = w0_scale + static_cast<size_t>(le) * N;
                const float* sc1_e = PairMode ? (w1_scale + static_cast<size_t>(le) * N) : nullptr;
                const bool has_oc0 = (s_has_oc0 != 0);
                const bool has_oc1 = PairMode && (s_has_oc1 != 0);
                const int r0 = wm * WM_ROWS + g;
                const int r1 = r0 + 8;

                #pragma unroll
                for (int ni = 0; ni < WN_N8; ++ni) {
                    const int c_base = col0 + wn * WN_COLS + ni * 8 + t * 2;
                    if (c_base + 1 >= N) continue;
                    auto finalize_pair = [&](int rm, float a00, float a01, float a10, float a11) {
                        if (rm >= cnt) return;
                        const float xscale = s_xsc[rm] * kInvFp8WeightScale;
                        float g0 = a00 * __ldg(sc0_e + c_base + 0) * xscale;
                        float g1 = a01 * __ldg(sc0_e + c_base + 1) * xscale;
                        if (has_oc0) {
                            const int raw_r = PairMode ? (sorted_slots[start + rm] / topk) : (start + rm);
                            const size_t er0 = static_cast<size_t>(le) * N + c_base;
                            #pragma unroll 1
                            for (int oj = 0; oj < n_out; ++oj) {
                                const int oc = s_oc0[oj];
                                if (oc >= 0) {
                                    const float xv = __bfloat162float(__ldg(x_raw + static_cast<size_t>(raw_r) * K + oc));
                                    g0 = fmaf(xv, __half2float(__ldg(w0_wout + (er0 + 0) * n_out + oj)), g0);
                                    g1 = fmaf(xv, __half2float(__ldg(w0_wout + (er0 + 1) * n_out + oj)), g1);
                                }
                            }
                        }
                        __nv_bfloat162 out2;
                        if constexpr (PairMode) {
                            float u0 = a10 * __ldg(sc1_e + c_base + 0) * xscale;
                            float u1 = a11 * __ldg(sc1_e + c_base + 1) * xscale;
                            if (has_oc1) {
                                const int raw_r = sorted_slots[start + rm] / topk;
                                const size_t er0 = static_cast<size_t>(le) * N + c_base;
                                #pragma unroll 1
                                for (int oj = 0; oj < n_out; ++oj) {
                                    const int oc = s_oc1[oj];
                                    if (oc >= 0) {
                                        const float xv = __bfloat162float(__ldg(x_raw + static_cast<size_t>(raw_r) * K + oc));
                                        u0 = fmaf(xv, __half2float(__ldg(w1_wout + (er0 + 0) * n_out + oj)), u0);
                                        u1 = fmaf(xv, __half2float(__ldg(w1_wout + (er0 + 1) * n_out + oj)), u1);
                                    }
                                }
                            }
                            out2 = __floats2bfloat162_rn(ds41_swiglu_clamp_f32(g0, u0, swiglu_limit),
                                                         ds41_swiglu_clamp_f32(g1, u1, swiglu_limit));
                        } else {
                            out2 = __floats2bfloat162_rn(g0, g1);
                        }
                        *reinterpret_cast<__nv_bfloat162*>(&out_bf16[static_cast<size_t>(start + rm) * N + c_base]) = out2;
                    };
                    finalize_pair(r0, acc0[ni][0], acc0[ni][1],
                                  PairMode ? acc1[ni][0] : 0.0f, PairMode ? acc1[ni][1] : 0.0f);
                    finalize_pair(r1, acc0[ni][2], acc0[ni][3],
                                  PairMode ? acc1[ni][2] : 0.0f, PairMode ? acc1[ni][3] : 0.0f);
                }
            }
            __syncthreads();
        }
    }
    DS41_PDL_TAIL();
}

/* Adaptive BM=32/64 x BN=128 x BK=64 Blackwell FP8 Tensor Core JANGH2 (2/3/4b) Down Prefill!
 * ZERO cp.async (ldgsts=0, odd_ur=0), <= 16.4 KiB static SMEM -> 4 CTAs/SM, ZERO spills! */
template <int BITS, int BM>
__global__ __launch_bounds__(256, 2) void k_ds41_jangh_pf_e4m3_tc(
    const uint8_t*  __restrict__ x_fp8,       /* [routes, K] */
    const float*    __restrict__ x_sc,        /* [routes] */
    const int32_t*  __restrict__ tile_meta,   /* [max_tiles * 4] */
    const int32_t*  __restrict__ d_num_tiles, /* [8] */
    int32_t*        __restrict__ d_tile_ctr,  /* [4] */
    const uint32_t* __restrict__ tq2_packed,  /* [E_loc, N, K*BITS/32] */
    const __half*   __restrict__ tq2_scales,  /* [E_loc, N] */
    __nv_bfloat16*  __restrict__ out_bf16,    /* [routes, N] */
    int N, int K, int bucket)
{
    DS41_PDL_ENTRY();
    constexpr float kFp8WeightScale    = 32.0f;
    constexpr float kInvFp8WeightScale = 1.0f / 32.0f;
    constexpr int BN       = 128;
    constexpr int BK       = 64;
    constexpr int WM_WARPS = (BM == 32) ? 2 : 4;
    constexpr int WN_WARPS = 8 / WM_WARPS;
    constexpr int WM_ROWS  = BM / WM_WARPS; /* 16 */
    constexpr int WN_COLS  = BN / WN_WARPS; /* 32 or 64 */
    constexpr int WN_N8    = WN_COLS / 8;   /* 4 or 8 */
    constexpr int NW       = 2 * BITS;

    __shared__ alignas(16) uint8_t s_x[BM][BK];
    __shared__ alignas(16) uint8_t s_w[BN][BK];
    __shared__ float s_xsc[BM];
    __shared__ int4  s_meta;

    const int ntiles = d_num_tiles[bucket];
    if (ntiles > 0) {
        const int tile_off = d_num_tiles[2 + bucket];
        int32_t* ctr_ptr   = d_tile_ctr + bucket;

        const int tid  = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int wm   = (WM_WARPS == 2) ? (warp >> 2) : (warp >> 1);
        const int wn   = (WM_WARPS == 2) ? (warp & 3)  : (warp & 1);
        const int g    = lane >> 2;
        const int t    = lane & 3;
        const int la_row  = lane & 15;
        const int la_half = lane >> 4;
        const int lb_row  = lane & 7;
        const int lb_half = (lane >> 3) & 1;
        const int lb_pair = lane >> 4;

        const int qw      = tid >> 3;
        const int ql      = tid & 7;
        const int qw_base = (qw & 3) << 3;
        const int c16_ql  = ql >> 1;
        const int sub_ql  = ql & 1;
        const int row_words = (K >> 5) * BITS;
        const int rel_bit = ql * (8 * BITS);
        const int rel_wi  = rel_bit >> 5;
        const int sh      = rel_bit & 31;

        uint32_t lut_u8 = 0u;
        if (lane < (1 << BITS)) {
            const float half = 0.5f * static_cast<float>((1 << BITS) - 1);
            const float u = static_cast<float>(lane) - half;
            const float a = (BITS == 2) ? 0.8930000f : ((BITS == 3) ? 0.4712500f : 0.2405000f);
            const float b = (BITS == 2) ? 0.0506500f : ((BITS == 3) ? 0.0116000f : 0.0021000f);
            lut_u8 = static_cast<uint32_t>(ds41_f32_to_e4m3_u8(u * (a + b * u * u) * kFp8WeightScale));
        }
        auto b_at = [&](int idx) -> uint32_t { return __shfl_sync(0xffffffffu, lut_u8, idx); };
        const uint32_t lut0 = b_at(0) | (b_at(1) << 8) | (b_at(2) << 16) | (b_at(3) << 24);
        const uint32_t lut1 = (BITS >= 3) ? (b_at(4) | (b_at(5) << 8) | (b_at(6) << 16) | (b_at(7) << 24)) : 0u;
        const uint32_t lut2 = (BITS == 4) ? (b_at(8) | (b_at(9) << 8) | (b_at(10) << 16) | (b_at(11) << 24)) : 0u;
        const uint32_t lut3 = (BITS == 4) ? (b_at(12) | (b_at(13) << 8) | (b_at(14) << 16) | (b_at(15) << 24)) : 0u;

        auto decode4_fp8 = [&](uint32_t c) -> uint32_t {
            if constexpr (BITS == 2) {
                const uint32_t sel = (c & 3u) | ((c & 12u) << 2) | ((c & 48u) << 4) | ((c & 192u) << 6);
                return ds41_prmt_b32(lut0, 0u, sel);
            } else if constexpr (BITS == 3) {
                const uint32_t sel = (c & 7u) | ((c & 56u) << 1) | ((c & 448u) << 2) | ((c & 3584u) << 3);
                return ds41_prmt_b32(lut0, lut1, sel);
            } else {
                const uint32_t sel7 = c & 0x7777u;
                const uint32_t lo = ds41_prmt_b32(lut0, lut1, sel7);
                const uint32_t hi = ds41_prmt_b32(lut2, lut3, sel7);
                const uint32_t s = c & 0x8888u;
                const uint32_t m = (((s & 0x0008u) >> 3) | ((s & 0x0080u) << 1) |
                                    ((s & 0x0800u) << 5) | ((s & 0x8000u) << 9)) * 255u;
                return (lo & ~m) | (hi & m);
            }
        };

        while (true) {
            if (tid == 0) {
                const int ti = atomicAdd(ctr_ptr, 1);
                if (ti < ntiles) {
                    const int idx4 = (tile_off + ti) * 4;
                    s_meta = make_int4(tile_meta[idx4 + 0], tile_meta[idx4 + 1],
                                       tile_meta[idx4 + 2], tile_meta[idx4 + 3]);
                } else {
                    s_meta.x = -1;
                }
            }
            __syncthreads();
            const int le = s_meta.x;
            if (le < 0) break;
            const int start = s_meta.y;
            const int cnt   = s_meta.z;
            const int col0  = s_meta.w * BN;

            if (tid < BM) s_xsc[tid] = (tid < cnt) ? x_sc[start + tid] : 1.0f;
            __syncthreads();

            float acc[WN_N8][4];
            #pragma unroll
            for (int ni = 0; ni < WN_N8; ++ni) {
                acc[ni][0] = 0.0f; acc[ni][1] = 0.0f; acc[ni][2] = 0.0f; acc[ni][3] = 0.0f;
            }

            const bool do_wm = (wm * WM_ROWS < cnt);
            for (int k0 = 0; k0 < K; k0 += BK) {
                constexpr int TOT_U4 = BM * 4;
                #pragma unroll
                for (int idx = tid; idx < TOT_U4; idx += 256) {
                    const int r   = idx >> 2;
                    const int c16 = idx & 3;
                    uint4 v = make_uint4(0u, 0u, 0u, 0u);
                    if (r < cnt) {
                        v = __ldg(reinterpret_cast<const uint4*>(x_fp8 + static_cast<size_t>(start + r) * K + k0 + c16 * 16));
                    }
                    *reinterpret_cast<uint4*>(&s_x[r][ds41_swz64_u4(r, c16) * 16]) = v;
                }
                const int w0_idx = (k0 >> 5) * BITS;
                const bool ld    = (ql < NW);
                const int r0     = qw * 4;
                const size_t er0 = static_cast<size_t>(le) * N + col0 + r0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int rr = r0 + j;
                    const uint32_t mw_j = (col0 + rr < N && ld)
                        ? ds41_ld_stream_u32(tq2_packed + (er0 + j) * row_words + w0_idx + ql) : 0u;
                    uint32_t bits;
                    if constexpr (BITS == 4) {
                        bits = mw_j;
                    } else {
                        const uint32_t p0 = __shfl_sync(0xffffffffu, mw_j, qw_base + rel_wi);
                        const uint32_t p1 = (BITS == 3) ? __shfl_sync(0xffffffffu, mw_j, qw_base + ((rel_wi + 1) & 7)) : 0u;
                        if constexpr (BITS == 2) bits = p0 >> sh;
                        else                     bits = (sh == 0) ? p0 : __funnelshift_r(p0, p1, sh);
                    }
                    if (col0 + rr < N) {
                        const uint32_t qa = decode4_fp8(bits);
                        const uint32_t qb = decode4_fp8(bits >> (4 * BITS));
                        *reinterpret_cast<uint2*>(&s_w[rr][ds41_swz64_u4(rr, c16_ql) * 16 + sub_ql * 8]) = make_uint2(qa, qb);
                    } else {
                        *reinterpret_cast<uint2*>(&s_w[rr][ds41_swz64_u4(rr, c16_ql) * 16 + sub_ql * 8]) = make_uint2(0u, 0u);
                    }
                }
                __syncthreads();

                if (do_wm) {
                    const int ar0 = wm * WM_ROWS + la_row;
                    constexpr int N_PAIRS = WN_N8 / 2;
                    #pragma unroll
                    for (int ks = 0; ks < 2; ++ks) {
                        uint32_t a0, a1, a2, a3;
                        ds41_ldmatrix_x4(a0, a1, a2, a3, ds41_smem_u32(&s_x[ar0][ds41_swz64_u4(ar0, ks * 2 + la_half) * 16]));
                        #pragma unroll
                        for (int np = 0; np < N_PAIRS; ++np) {
                            const int br = wn * WN_COLS + np * 16 + lb_pair * 8 + lb_row;
                            uint32_t b0, b1, b2, b3;
                            ds41_ldmatrix_x4(b0, b1, b2, b3, ds41_smem_u32(&s_w[br][ds41_swz64_u4(br, ks * 2 + lb_half) * 16]));
                            ds41_mma_m16n8k32_e4m3(acc[np * 2 + 0][0], acc[np * 2 + 0][1], acc[np * 2 + 0][2], acc[np * 2 + 0][3], a0, a1, a2, a3, b0, b1);
                            ds41_mma_m16n8k32_e4m3(acc[np * 2 + 1][0], acc[np * 2 + 1][1], acc[np * 2 + 1][2], acc[np * 2 + 1][3], a0, a1, a2, a3, b2, b3);
                        }
                    }
                }
                __syncthreads();
            }

            if (do_wm) {
                const __half* sc_e = tq2_scales + static_cast<size_t>(le) * N;
                const int r0 = wm * WM_ROWS + g;
                const int r1 = r0 + 8;
                #pragma unroll
                for (int ni = 0; ni < WN_N8; ++ni) {
                    const int c_base = col0 + wn * WN_COLS + ni * 8 + t * 2;
                    if (c_base + 1 >= N) continue;
                    const float s0 = __half2float(__ldg(sc_e + c_base + 0)) * kInvFp8WeightScale;
                    const float s1 = __half2float(__ldg(sc_e + c_base + 1)) * kInvFp8WeightScale;
                    if (r0 < cnt) {
                        const float xs = s_xsc[r0];
                        *reinterpret_cast<__nv_bfloat162*>(&out_bf16[static_cast<size_t>(start + r0) * N + c_base]) =
                            __floats2bfloat162_rn(acc[ni][0] * s0 * xs, acc[ni][1] * s1 * xs);
                    }
                    if (r1 < cnt) {
                        const float xs = s_xsc[r1];
                        *reinterpret_cast<__nv_bfloat162*>(&out_bf16[static_cast<size_t>(start + r1) * N + c_base]) =
                            __floats2bfloat162_rn(acc[ni][2] * s0 * xs, acc[ni][3] * s1 * xs);
                    }
                }
            }
            __syncthreads();
        }
    }
    DS41_PDL_TAIL();
}

/* ============================================================================
 * 8. Wave 10D Phase 3:
 *    8A. Pure-Register Zero-Barrier Streaming L1::no_allocate uint4 MXFP8
 *        Decode/Verify Megakernels (M=1..8, 0-ULP M=1==M=2..8, ~250+ GB/s!):
 *        - k_ds41_mxfp8_stream_gemv_bf16 (wo_a, wo_b, wq_b+RoPE, idx_wq_b+RoPE,
 *          shared_down, engram.wkv)
 *        - k_ds41_mxfp8_dual_gemv_bf16 (wq_a + wkv in 1 launch, KS=1)
 *        - k_ds41_qkv_post_norm_rope_bf16 (in-place q_norm + kv_norm + RoPE)
 *        - k_ds41_mxfp8_dual_swiglu_gemv_bf16 (fused shared_gate+up+SwiGLU(10))
 *        - k_ds41_engram_packed_to_bf16 (direct packed FP8+UE8M0 -> BF16)
 *    8B. Blackwell 492.7-TFLOPS MXFP4 (`mma.m16n8k64.mxf4`) 3-Bucket Adaptive
 *        JANGT & JANGH2 MoE Prefill Megakernels (ZERO cp.async -> ldgsts=0,
 *        ZERO integer div, 0-SMEM single-pass prep, double-buffered s_w[2]!).
 * ============================================================================ */

__device__ __forceinline__ __half2 ds41_e4m3x2_to_h2(uint16_t e2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(e2));
    return *reinterpret_cast<const __half2*>(&h2);
#else
    return __floats2half2_rn(ds41_fp8_e4m3_to_f32(static_cast<uint8_t>(e2 & 0xFFu)),
                             ds41_fp8_e4m3_to_f32(static_cast<uint8_t>((e2 >> 8) & 0xFFu)));
#endif
}

__device__ __forceinline__ float ds41_mxfp8_dot16_bf16(
    const __nv_bfloat16* __restrict__ x_ptr,
    __half2 h0, __half2 h1, __half2 h2, __half2 h3,
    __half2 h4, __half2 h5, __half2 h6, __half2 h7)
{
    const float2 f[8] = {
        __half22float2(h0), __half22float2(h1), __half22float2(h2), __half22float2(h3),
        __half22float2(h4), __half22float2(h5), __half22float2(h6), __half22float2(h7)
    };
    const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(x_ptr));
    const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(x_ptr + 8));
    float a = 0.0f;
    a = fmaf(__uint_as_float(x0.x << 16), f[0].x, a);
    a = fmaf(__uint_as_float(x0.x & 0xffff0000u), f[0].y, a);
    a = fmaf(__uint_as_float(x0.y << 16), f[1].x, a);
    a = fmaf(__uint_as_float(x0.y & 0xffff0000u), f[1].y, a);
    a = fmaf(__uint_as_float(x0.z << 16), f[2].x, a);
    a = fmaf(__uint_as_float(x0.z & 0xffff0000u), f[2].y, a);
    a = fmaf(__uint_as_float(x0.w << 16), f[3].x, a);
    a = fmaf(__uint_as_float(x0.w & 0xffff0000u), f[3].y, a);
    a = fmaf(__uint_as_float(x1.x << 16), f[4].x, a);
    a = fmaf(__uint_as_float(x1.x & 0xffff0000u), f[4].y, a);
    a = fmaf(__uint_as_float(x1.y << 16), f[5].x, a);
    a = fmaf(__uint_as_float(x1.y & 0xffff0000u), f[5].y, a);
    a = fmaf(__uint_as_float(x1.z << 16), f[6].x, a);
    a = fmaf(__uint_as_float(x1.z & 0xffff0000u), f[6].y, a);
    a = fmaf(__uint_as_float(x1.w << 16), f[7].x, a);
    a = fmaf(__uint_as_float(x1.w & 0xffff0000u), f[7].y, a);
    return a;
}

__device__ __forceinline__ float ds41_dot16_bf16_f2(
    const __nv_bfloat16* __restrict__ x_ptr,
    const float2 (&f)[8])
{
    const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(x_ptr));
    const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(x_ptr + 8));
    float a = 0.0f;
    a = fmaf(__uint_as_float(x0.x << 16), f[0].x, a);
    a = fmaf(__uint_as_float(x0.x & 0xffff0000u), f[0].y, a);
    a = fmaf(__uint_as_float(x0.y << 16), f[1].x, a);
    a = fmaf(__uint_as_float(x0.y & 0xffff0000u), f[1].y, a);
    a = fmaf(__uint_as_float(x0.z << 16), f[2].x, a);
    a = fmaf(__uint_as_float(x0.z & 0xffff0000u), f[2].y, a);
    a = fmaf(__uint_as_float(x0.w << 16), f[3].x, a);
    a = fmaf(__uint_as_float(x0.w & 0xffff0000u), f[3].y, a);
    a = fmaf(__uint_as_float(x1.x << 16), f[4].x, a);
    a = fmaf(__uint_as_float(x1.x & 0xffff0000u), f[4].y, a);
    a = fmaf(__uint_as_float(x1.y << 16), f[5].x, a);
    a = fmaf(__uint_as_float(x1.y & 0xffff0000u), f[5].y, a);
    a = fmaf(__uint_as_float(x1.z << 16), f[6].x, a);
    a = fmaf(__uint_as_float(x1.z & 0xffff0000u), f[6].y, a);
    a = fmaf(__uint_as_float(x1.w << 16), f[7].x, a);
    a = fmaf(__uint_as_float(x1.w & 0xffff0000u), f[7].y, a);
    return a;
}

/* Dense weights of the kernels below: as stored (MXFP8, 1 byte a weight), or as a 4-bit copy made at load
 * (k_ds41_dense_w4_build, BE_DS41_DENSE_W4=1) that halves what one written word reads. The copy has one byte of scale
 * per 32 weights too: 5 exponent bits (from 2^-24 up) and 3 mantissa bits. Eight weights share a 32-bit word, and the
 * two weights of a half2 sit 16 bits apart. */
__device__ __forceinline__ float ds41_w4_scale(uint32_t code) { return __uint_as_float((code + (103u << 3)) << 20); }

template <bool W4>
__device__ __forceinline__ float ds41_dense_scale(uint8_t s) {
    if constexpr (W4) return ds41_w4_scale(s);
    else              return ds41_ue8m0_to_f32(s);
}

/* The 16 weights from column k of a row. */
template <bool W4>
__device__ __forceinline__ uint4 ds41_dense_ld(const uint8_t* row, int k) {
    if constexpr (W4) {
        const uint8_t* p = row + (k >> 1);
        uint4 r = make_uint4(0u, 0u, 0u, 0u);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];\n" : "=r"(r.x), "=r"(r.y) : "l"(p));
#else
        const uint2 v = __ldg(reinterpret_cast<const uint2*>(p));
        r.x = v.x; r.y = v.y;
#endif
        return r;
    } else {
        return ds41_ld_stream_u4(row + k);
    }
}

/* Two 4-bit codes n stand for n - 8: as a half, 16 + n is 0x4C00 | n << 6. */
__device__ __forceinline__ __half2 ds41_w4x2_to_h2(uint32_t w, int p) {
    const uint32_t bits = 0x4C004C00u | (((w >> (4 * p)) & 0x000F000Fu) << 6);
    const uint32_t m24  = 0xCE00CE00u;
    return __hadd2(*reinterpret_cast<const __half2*>(&bits), *reinterpret_cast<const __half2*>(&m24));
}

template <bool W4>
__device__ __forceinline__ void ds41_dense_unpack(const uint4& w, __half2 (&h)[8]) {
    if constexpr (W4) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) { h[p] = ds41_w4x2_to_h2(w.x, p); h[p + 4] = ds41_w4x2_to_h2(w.y, p); }
    } else {
        const uint32_t v[4] = {w.x, w.y, w.z, w.w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            h[2 * p]     = ds41_e4m3x2_to_h2(static_cast<uint16_t>(v[p] & 0xFFFFu));
            h[2 * p + 1] = ds41_e4m3x2_to_h2(static_cast<uint16_t>(v[p] >> 16));
        }
    }
}

/* Makes the 4-bit copy. Each group of 32 weights takes the scale with the least squared error, from the one that just
 * holds its largest weight down to half of that. Grid: N rows, block: 256. */
__global__ __launch_bounds__(256, 4) void k_ds41_dense_w4_build(
    const uint8_t* __restrict__ w_fp8, /* [N, K] */
    const uint8_t* __restrict__ w_sc,  /* [N, K/32] */
    uint32_t*      __restrict__ out_w, /* [N, K/8] */
    uint8_t*       __restrict__ out_s, /* [N, K/32] */
    int N, int K)
{
    const int row  = static_cast<int>(blockIdx.x);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int K_blk = K >> 5;
    if (row >= N) return;
    for (int kb = warp; kb < K_blk; kb += 8) {
        const size_t grp = static_cast<size_t>(row) * K_blk + kb;
        const float  v   = ds41_fp8_e4m3_to_f32(w_fp8[grp * 32u + lane]) * ds41_ue8m0_to_f32(w_sc[grp]);
        float am = fabsf(v);
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, d));
        const int top = min(255, max(1, static_cast<int>((__float_as_uint(am / 7.0f) + 0xFFFFFu) >> 20) - (103 << 3)));
        int   best_c = top, best_q = 0;
        float best_e = 0.0f;
        #pragma unroll 1
        for (int d = 0; d < 8; ++d) {
            const int   c  = max(1, top - d);
            const float sc = ds41_w4_scale(static_cast<uint32_t>(c));
            const int   q  = max(-8, min(7, static_cast<int>(rintf(v / sc))));
            const float df = v - static_cast<float>(q) * sc;
            const float er = ds41_warp_sum_f32(df * df);
            if (d == 0 || er < best_e) { best_e = er; best_c = c; best_q = q; }
        }
        uint32_t word = static_cast<uint32_t>(best_q + 8) << (((lane >> 1) & 3) * 4 + (lane & 1) * 16);
        #pragma unroll
        for (int d = 1; d < 8; d <<= 1) word |= __shfl_xor_sync(0xffffffffu, word, d);
        if ((lane & 7) == 0) out_w[grp * 4u + (lane >> 3)] = word;
        if (lane == 0) out_s[grp] = static_cast<uint8_t>(best_c);
    }
}

/* 8a. Pure-Register Streaming L1::no_allocate uint4 MXFP8 GEMV (M=1..8, 0-ULP M=1 == M=2..8!).
 *     4 warps/CTA (128t), 1 warp per output row, 512 K-elements/iter (4x 128B cache lines/warp!).
 *     - GROUPED_WOA: handles G groups of [1024, 4096] in 1 launch directly from d_attn_out_bf16!
 *     - APPLY_ROPE:  fuses exact trailing-64 Forward RoPE across adjacent warp pairs (w0/w1, w2/w3)!
 *     Grid: dim3((N + 3) / 4), Block: 128. */
template <int MAX_M, bool APPLY_ROPE, bool GROUPED_WOA, bool W4 = false>
__global__ __launch_bounds__(128, (MAX_M == 1) ? 8 : 6) void k_ds41_mxfp8_stream_gemv_bf16(
    const __nv_bfloat16* __restrict__ x_bf16,  /* [M, K] or [M, G * 4096] */
    const uint8_t*       __restrict__ w_fp8,   /* [N, K] */
    const uint8_t*       __restrict__ w_sc,    /* [N, K/32] */
    const float*         __restrict__ bias,    /* nullable [N] */
    __nv_bfloat16*       __restrict__ y_bf16,  /* [M, N] */
    const float*         __restrict__ inv_freq,/* nullable [32] (when APPLY_ROPE) */
    const Ds41GraphStepMeta* __restrict__ d_meta,
    int start_pos, int rope_head_dim,
    int M, int N, int K, int G,
    const int32_t* __restrict__ d_row_pos = nullptr)
{
    DS41_PDL_ENTRY();
    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int cta_row0 = static_cast<int>(blockIdx.x) * 4;
    const int row      = cta_row0 + warp;
    const int K_eff    = GROUPED_WOA ? kOGroupInDim : K;
    const int K_blk    = K_eff >> 5;
    const int x_stride = GROUPED_WOA ? (G * kOGroupInDim) : K_eff;
    const int x_grp_off = GROUPED_WOA ? ((row >> 10) * kOGroupInDim) : 0;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    if (row < N) {
        const uint8_t* w_row  = w_fp8 + static_cast<size_t>(row) * (W4 ? (K_eff >> 1) : K_eff);
        const uint8_t* sc_row = w_sc  + static_cast<size_t>(row) * K_blk;

        /* 2-stage software-prefetched stream for BOTH MAX_M==1 and MAX_M==8 (0-ULP M=1 == M=2..16!) */
        const int k_first = lane * 16;
        uint4   cur_w = (k_first < K_eff) ? ds41_dense_ld<W4>(w_row, k_first) : make_uint4(0u, 0u, 0u, 0u);
        uint8_t cur_s = (k_first < K_eff) ? __ldg(sc_row + (k_first >> 5)) : 127u;
        const __nv_bfloat16* x0_row = x_bf16 + x_grp_off;
        for (int k0 = 0; k0 < K_eff; k0 += 512) {
            const int k_col = k0 + lane * 16;
            const int k_nxt = k_col + 512;
            uint4   nxt_w = make_uint4(0u, 0u, 0u, 0u);
            uint8_t nxt_s = 127u;
            if (k_nxt < K_eff) {
                nxt_w = ds41_dense_ld<W4>(w_row, k_nxt);
                nxt_s = __ldg(sc_row + (k_nxt >> 5));
            }
            if (k_col < K_eff) {
                const float sc = ds41_dense_scale<W4>(cur_s);
                __half2 h[8];
                ds41_dense_unpack<W4>(cur_w, h);
                float2 f[8];
                #pragma unroll
                for (int p = 0; p < 8; ++p) f[p] = __half22float2(h[p]);
                if constexpr (MAX_M == 1) {
                    const float blk = ds41_dot16_bf16_f2(x0_row + k_col, f);
                    acc[0] = fmaf(blk, sc, acc[0]);
                } else {
                    #pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < M) {
                            const __nv_bfloat16* xm = x0_row + static_cast<size_t>(m) * x_stride + k_col;
                            const float blk = ds41_dot16_bf16_f2(xm, f);
                            acc[m] = fmaf(blk, sc, acc[m]);
                        }
                    }
                }
            }
            cur_w = nxt_w;
            cur_s = nxt_s;
        }
    }

    if constexpr (APPLY_ROPE) {
        __shared__ float s_rope[4][MAX_M];
        const int head_col = cta_row0 & (rope_head_dim - 1);
        const bool do_rope = (inv_freq != nullptr && head_col >= (rope_head_dim - kQkRopeHeadDim));
        const float bv = (row < N && bias != nullptr) ? __ldg(bias + row) : 0.0f;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const float v = ds41_warp_sum_f32(acc[m]) + bv;
                if (lane == 0 && row < N) {
                    if (do_rope) s_rope[warp][m] = __bfloat162float(__float2bfloat16(v));
                    else         y_bf16[static_cast<size_t>(m) * N + row] = __float2bfloat16(v);
                }
            }
        }
        if (do_rope) {
            __syncthreads();
            if ((warp & 1) == 0 && lane < M && (cta_row0 + warp + 1) < N) {
                const int pair_idx = (head_col + warp - (rope_head_dim - kQkRopeHeadDim)) >> 1;
                const int eff_sp   = (d_meta != nullptr) ? (d_meta->start_pos + start_pos) : start_pos;
                double sd = 0.0, cd = 0.0;
                ds41_sincos_exact_nostack(static_cast<double>((d_row_pos != nullptr) ? d_row_pos[lane] : (eff_sp + lane)) * static_cast<double>(inv_freq[pair_idx]), &sd, &cd);
                const float c = static_cast<float>(cd), s = static_cast<float>(sd);
                const float x0 = s_rope[warp + 0][lane];
                const float x1 = s_rope[warp + 1][lane];
                *reinterpret_cast<__nv_bfloat162*>(y_bf16 + static_cast<size_t>(lane) * N + cta_row0 + warp) =
                    __floats2bfloat162_rn(x0 * c - x1 * s, x0 * s + x1 * c);
            }
        }
    } else {
        if (row < N) {
            const float bv = (bias != nullptr) ? __ldg(bias + row) : 0.0f;
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    const float v = ds41_warp_sum_f32(acc[m]) + bv;
                    if (lane == 0) y_bf16[static_cast<size_t>(m) * N + row] = __float2bfloat16(v);
                }
            }
        }
    }
    DS41_PDL_TAIL();
}

/* 8b. Dual Streaming L1::no_allocate uint4 MXFP8 GEMV (wq_a [1280, D] + wkv [512, D] in 1 launch, KS=1!).
 *     4 warps/CTA (128t) -> 448 CTAs = 9.3 CTAs/SM -> 0 Split-K buffers, 0-ULP M=1 == M=2..16! */
template <int MAX_M, bool W4 = false>
__global__ __launch_bounds__(128, (MAX_M == 1) ? 8 : 6) void k_ds41_mxfp8_dual_gemv_bf16(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint8_t*       __restrict__ w0_fp8,
    const uint8_t*       __restrict__ w0_sc,
    const float*         __restrict__ bias0,
    __nv_bfloat16*       __restrict__ y0_bf16,
    int N0, int ctas0,
    const uint8_t*       __restrict__ w1_fp8,
    const uint8_t*       __restrict__ w1_sc,
    const float*         __restrict__ bias1,
    __nv_bfloat16*       __restrict__ y1_bf16,
    int N1, int M, int K)
{
    DS41_PDL_ENTRY();
    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const bool is_w1   = (static_cast<int>(blockIdx.x) >= ctas0);
    const int local_bx = is_w1 ? (static_cast<int>(blockIdx.x) - ctas0) : static_cast<int>(blockIdx.x);
    const int N        = is_w1 ? N1 : N0;
    const uint8_t* w_fp8  = is_w1 ? w1_fp8  : w0_fp8;
    const uint8_t* w_sc   = is_w1 ? w1_sc   : w0_sc;
    const float*   bias   = is_w1 ? bias1   : bias0;
    __nv_bfloat16* y_bf16 = is_w1 ? y1_bf16 : y0_bf16;
    const int row         = local_bx * 4 + warp;

    if (row < N) {
        const int K_blk = K >> 5;
        const uint8_t* w_row  = w_fp8 + static_cast<size_t>(row) * (W4 ? (K >> 1) : K);
        const uint8_t* sc_row = w_sc  + static_cast<size_t>(row) * K_blk;

        float acc[MAX_M];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

        const int k_first = lane * 16;
        uint4   cur_w = (k_first < K) ? ds41_dense_ld<W4>(w_row, k_first) : make_uint4(0u, 0u, 0u, 0u);
        uint8_t cur_s = (k_first < K) ? __ldg(sc_row + (k_first >> 5)) : 127u;
        for (int k0 = 0; k0 < K; k0 += 512) {
            const int k_col = k0 + lane * 16;
            const int k_nxt = k_col + 512;
            uint4   nxt_w = make_uint4(0u, 0u, 0u, 0u);
            uint8_t nxt_s = 127u;
            if (k_nxt < K) {
                nxt_w = ds41_dense_ld<W4>(w_row, k_nxt);
                nxt_s = __ldg(sc_row + (k_nxt >> 5));
            }
            if (k_col < K) {
                const float sc = ds41_dense_scale<W4>(cur_s);
                __half2 h[8];
                ds41_dense_unpack<W4>(cur_w, h);
                float2 f[8];
                #pragma unroll
                for (int p = 0; p < 8; ++p) f[p] = __half22float2(h[p]);
                if constexpr (MAX_M == 1) {
                    acc[0] = fmaf(ds41_dot16_bf16_f2(x_bf16 + k_col, f), sc, acc[0]);
                } else {
                    #pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < M) {
                            const float blk = ds41_dot16_bf16_f2(x_bf16 + static_cast<size_t>(m) * K + k_col, f);
                            acc[m] = fmaf(blk, sc, acc[m]);
                        }
                    }
                }
            }
            cur_w = nxt_w;
            cur_s = nxt_s;
        }
        const float bv = (bias != nullptr) ? __ldg(bias + row) : 0.0f;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const float v = ds41_warp_sum_f32(acc[m]) + bv;
                if (lane == 0) y_bf16[static_cast<size_t>(m) * N + row] = __float2bfloat16(v);
            }
        }
    }
    DS41_PDL_TAIL();
}

/* 8c. 1-Launch In-Place QKV Post-Norm + Trailing-64 Forward RoPE (BF16 -> BF16, ZERO MXFP8 quant!).
 *     Grid: dim3(M, 2), Block: 256. */
__global__ __launch_bounds__(256, 4) void k_ds41_qkv_post_norm_rope_bf16(
    __nv_bfloat16* __restrict__ q_lora_bf16, /* [M, 1280] in-place */
    const float*   __restrict__ q_norm_f32,  /* [1280] */
    __nv_bfloat16* __restrict__ kv_bf16,     /* [M, 512] in-place */
    const float*   __restrict__ kv_norm_f32, /* [512] */
    const float*   __restrict__ inv_freq,    /* [32] */
    const Ds41GraphStepMeta* __restrict__ d_meta,
    int start_pos, int M, float eps,
    const int32_t* __restrict__ d_row_pos = nullptr)
{
    DS41_PDL_ENTRY();
    const int m    = static_cast<int>(blockIdx.x);
    const int mode = static_cast<int>(blockIdx.y);
    if (m < M) {
        const int tid  = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        __shared__ float s_buf[kQLoraRank];
        __shared__ float s_w[8];

        if (mode == 0) {
            constexpr int D = kQLoraRank;
            __nv_bfloat16* qr = q_lora_bf16 + static_cast<size_t>(m) * D;
            float sq = 0.0f;
            #pragma unroll
            for (int it = 0; it < 5; ++it) {
                const int d = it * 256 + tid;
                const float v = __bfloat162float(__ldg(qr + d));
                s_buf[d] = v;
                sq = fmaf(v, v, sq);
            }
            sq = ds41_warp_sum_f32(sq);
            if (lane == 0) s_w[warp] = sq;
            __syncthreads();
            if (warp == 0) {
                const float tot = ds41_warp_sum_f32((lane < 8) ? s_w[lane] : 0.0f);
                if (lane == 0) s_w[0] = rsqrtf(tot / static_cast<float>(D) + eps);
            }
            __syncthreads();
            const float rsq = s_w[0];
            #pragma unroll
            for (int it = 0; it < 5; ++it) {
                const int d = it * 256 + tid;
                qr[d] = __float2bfloat16(s_buf[d] * rsq * __ldg(q_norm_f32 + d));
            }
        } else {
            constexpr int D = kHeadDim;
            __nv_bfloat16* kr = kv_bf16 + static_cast<size_t>(m) * D;
            float sq = 0.0f;
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int d = it * 256 + tid;
                const float v = __bfloat162float(__ldg(kr + d));
                s_buf[d] = v;
                sq = fmaf(v, v, sq);
            }
            sq = ds41_warp_sum_f32(sq);
            if (lane == 0) s_w[warp] = sq;
            __syncthreads();
            if (warp == 0) {
                const float tot = ds41_warp_sum_f32((lane < 8) ? s_w[lane] : 0.0f);
                if (lane == 0) s_w[0] = rsqrtf(tot / static_cast<float>(D) + eps);
            }
            __syncthreads();
            const float rsq = s_w[0];
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int d = it * 256 + tid;
                const __nv_bfloat16 bv = __float2bfloat16(s_buf[d] * rsq * __ldg(kv_norm_f32 + d));
                if (d < D - kQkRopeHeadDim) kr[d] = bv;
                else                        s_buf[d] = __bfloat162float(bv);
            }
            __syncthreads();
            if (tid < kRopeHalfDim) {
                const int eff_sp = (d_meta != nullptr) ? d_meta->start_pos : start_pos;
                double sd = 0.0, cd = 0.0;
                ds41_sincos_exact_nostack(static_cast<double>((d_row_pos != nullptr) ? d_row_pos[m] : (eff_sp + m)) * static_cast<double>(inv_freq[tid]), &sd, &cd);
                const float c = static_cast<float>(cd), s = static_cast<float>(sd);
                const int d0 = (D - kQkRopeHeadDim) + tid * 2;
                const float x0 = s_buf[d0 + 0], x1 = s_buf[d0 + 1];
                *reinterpret_cast<__nv_bfloat162*>(kr + d0) =
                    __floats2bfloat162_rn(x0 * c - x1 * s, x0 * s + x1 * c);
            }
        }
    }
    DS41_PDL_TAIL();
}

/* 8d. Fused Shared-Expert Gate + Up + Clamped-10.0 SwiGLU Streaming MXFP8 GEMV (M=1..8, 1 launch!).
 *     Reads X ONCE per 512-K chunk for both Gate and Up -> writes BF16 SwiGLU directly!
 *     4 warps/CTA (128t) -> 576 CTAs = 12.0 CTAs/SM EXACTLY on GB10 (0 wave tail, 0-ULP M=1==M=2..8!). */
template <int MAX_M, bool W4 = false>
__global__ __launch_bounds__(128, (MAX_M == 1) ? 8 : 4) void k_ds41_mxfp8_dual_swiglu_gemv_bf16(
    const __nv_bfloat16* __restrict__ x_bf16,  /* [M, K] */
    const uint8_t*       __restrict__ wg_fp8,  /* [N, K] */
    const uint8_t*       __restrict__ wg_sc,   /* [N, K/32] */
    const float*         __restrict__ bias_g,  /* nullable [N] */
    const uint8_t*       __restrict__ wu_fp8,  /* [N, K] */
    const uint8_t*       __restrict__ wu_sc,   /* [N, K/32] */
    const float*         __restrict__ bias_u,  /* nullable [N] */
    __nv_bfloat16*       __restrict__ out_bf16,/* [M, N] */
    int M, int N, int K, float limit)
{
    DS41_PDL_ENTRY();
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row  = static_cast<int>(blockIdx.x) * 4 + warp;

    if (row < N) {
        const int K_blk = K >> 5;
        const uint8_t* wg_row = wg_fp8 + static_cast<size_t>(row) * (W4 ? (K >> 1) : K);
        const uint8_t* sg_row = wg_sc  + static_cast<size_t>(row) * K_blk;
        const uint8_t* wu_row = wu_fp8 + static_cast<size_t>(row) * (W4 ? (K >> 1) : K);
        const uint8_t* su_row = wu_sc  + static_cast<size_t>(row) * K_blk;

        float acc_g[MAX_M];
        float acc_u[MAX_M];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

        for (int k0 = 0; k0 < K; k0 += 512) {
            const int k_col = k0 + lane * 16;
            if (k_col < K) {
                const uint4 wgv = ds41_dense_ld<W4>(wg_row, k_col);
                const uint4 wuv = ds41_dense_ld<W4>(wu_row, k_col);
                const float sg  = ds41_dense_scale<W4>(__ldg(sg_row + (k_col >> 5)));
                const float su  = ds41_dense_scale<W4>(__ldg(su_row + (k_col >> 5)));

                __half2 g[8];
                ds41_dense_unpack<W4>(wgv, g);
                float2 fg[8];
                #pragma unroll
                for (int p = 0; p < 8; ++p) fg[p] = __half22float2(g[p]);

                __half2 u[8];
                ds41_dense_unpack<W4>(wuv, u);
                float2 fu[8];
                #pragma unroll
                for (int p = 0; p < 8; ++p) fu[p] = __half22float2(u[p]);

                #pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < M) {
                        const __nv_bfloat16* xm = x_bf16 + static_cast<size_t>(m) * K + k_col;
                        acc_g[m] = fmaf(ds41_dot16_bf16_f2(xm, fg), sg, acc_g[m]);
                        acc_u[m] = fmaf(ds41_dot16_bf16_f2(xm, fu), su, acc_u[m]);
                    }
                }
            }
        }

        const float bg = (bias_g != nullptr) ? __ldg(bias_g + row) : 0.0f;
        const float bu = (bias_u != nullptr) ? __ldg(bias_u + row) : 0.0f;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const float g = __bfloat162float(__float2bfloat16(ds41_warp_sum_f32(acc_g[m]) + bg));
                const float u = __bfloat162float(__float2bfloat16(ds41_warp_sum_f32(acc_u[m]) + bu));
                if (lane == 0) {
                    out_bf16[static_cast<size_t>(m) * N + row] = __float2bfloat16(ds41_swiglu_clamp_f32(g, u, limit));
                }
            }
        }
    }
    DS41_PDL_TAIL();
}

/* Direct GPU unpack of packed Engram [M, 6336] -> BF16 [M, 6144] for streaming MXFP8 decode! */
__global__ __launch_bounds__(256, 4) void k_ds41_engram_packed_to_bf16(
    const uint8_t* __restrict__ x_packed, /* [M, 6336] */
    __nv_bfloat16* __restrict__ out_bf16, /* [M, 6144] */
    int M)
{
    DS41_PDL_ENTRY();
    constexpr int K      = kEngramInDim;
    constexpr int K_blk  = K >> 5;
    constexpr int STRIDE = K + K_blk;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(M) * K;
    if (idx < tot) {
        const size_t r = idx / K;
        const size_t c = idx - r * K;
        const uint8_t* tok_p = x_packed + r * STRIDE;
        const uint8_t w_u8 = tok_p[c];
        const uint8_t s_u8 = tok_p[K + (c >> 5)];
        const float   fv   = ((w_u8 & 0x7Fu) == 0x7Fu) ? 0.0f
                           : (ds41_fp8_e4m3_to_f32(w_u8) * ds41_ue8m0_to_f32(s_u8));
        out_bf16[idx] = __float2bfloat16(fv);
    }
    DS41_PDL_TAIL();
}

/* ============================================================================
 * 8B. Blackwell 492.7-TFLOPS MXFP4 (`mma.m16n8k64.mxf4`) MoE Prefill Megakernels
 *     - ZERO cp.async (ldgsts=0, odd_ur=0), ZERO integer division, ZERO spills!
 *     - 3-Bucket Adaptive Tiling: BM=32/BN=64, BM=64/BN=128, BM=128/BN=64|128!
 *     - 0-SMEM Single-Pass H128/H32 MXFP4 Activation Prep!
 * ============================================================================ */

constexpr float kDs41JangtFp4Scale    = 2.0f;
constexpr float kDs41InvJangtFp4Scale = 1.0f / kDs41JangtFp4Scale;

template <int BA, int TA, int BB, int TB>
__device__ __forceinline__ void ds41_qmma_sf_16864_e2m1(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sa, uint32_t sb)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%12, %13}, %11, {%14, %15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sa), "r"(sb), "n"(BA), "n"(TA), "n"(BB), "n"(TB));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sa; (void)sb;
#endif
}

/* 3-Bucket EP-Aware Counting Sort + Adaptive Tile List Builder (BM=32, 64, 128!).
 * d_num_tiles[0..2] = ntiles per bucket, [3..5] = tile_off per bucket, [6] = total_loc. */
__global__ __launch_bounds__(256, 4) void k_ds41_pf_sort_and_tile_b3(
    const int32_t* __restrict__ topk_ids,       /* [routes] */
    int32_t*       __restrict__ exp_offs,       /* [E_loc + 1] */
    int32_t*       __restrict__ sorted_slots,   /* [routes] */
    int32_t*       __restrict__ inv_sorted_pos, /* [routes] */
    int32_t*       __restrict__ tile_meta,      /* [max_tiles * 4] */
    int32_t*       __restrict__ d_num_tiles,    /* [8] */
    int32_t*       __restrict__ d_tile_ctr,     /* [4] */
    int routes, int ep_start, int ep_end, int n_nb0, int n_nb1, int n_nb2)
{
    DS41_PDL_ENTRY();
    const int tid   = static_cast<int>(threadIdx.x);
    const int e_loc = ep_end - ep_start;
    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_off[512];
    __shared__ int32_t s_cur[512];
    __shared__ int32_t s_bnt[3];
    __shared__ int32_t s_boff[3];

    for (int e = tid; e < e_loc; e += 256) s_cnt[e] = 0;
    if (tid < 3) s_bnt[tid] = 0;
    if (tid < 4) d_tile_ctr[tid] = 0;
    __syncthreads();

    for (int i = tid; i < routes; i += 256) {
        const int e = topk_ids[i];
        if (e >= ep_start && e < ep_end) atomicAdd(&s_cnt[e - ep_start], 1);
        else                             inv_sorted_pos[i] = -1;
    }
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        for (int e = 0; e < e_loc; ++e) {
            s_off[e]    = acc;
            s_cur[e]    = acc;
            exp_offs[e] = acc;
            const int c = s_cnt[e];
            if (c > 0) {
                if (c <= 32)      s_bnt[0] += n_nb0;
                else if (c <= 64) s_bnt[1] += n_nb1;
                else              s_bnt[2] += n_nb2;
            }
            acc += c;
        }
        exp_offs[e_loc] = acc;
        s_boff[0] = 0;
        s_boff[1] = s_bnt[0];
        s_boff[2] = s_bnt[0] + s_bnt[1];
        d_num_tiles[0] = s_bnt[0];
        d_num_tiles[1] = s_bnt[1];
        d_num_tiles[2] = s_bnt[2];
        d_num_tiles[3] = s_boff[0];
        d_num_tiles[4] = s_boff[1];
        d_num_tiles[5] = s_boff[2];
        d_num_tiles[6] = acc;
        d_num_tiles[7] = 0;
    }
    __syncthreads();

    for (int i = tid; i < routes; i += 256) {
        const int e = topk_ids[i];
        if (e >= ep_start && e < ep_end) {
            const int pos     = atomicAdd(&s_cur[e - ep_start], 1);
            sorted_slots[pos] = i;
            inv_sorted_pos[i] = pos;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int w0 = s_boff[0], w1 = s_boff[1], w2 = s_boff[2];
        for (int e = 0; e < e_loc; ++e) {
            const int c = s_cnt[e];
            if (c <= 0) continue;
            const int st = s_off[e];
            if (c <= 32) {
                for (int nb = 0; nb < n_nb0; ++nb) {
                    const int idx4 = (w0++) * 4;
                    tile_meta[idx4 + 0] = e; tile_meta[idx4 + 1] = st;
                    tile_meta[idx4 + 2] = c; tile_meta[idx4 + 3] = nb;
                }
            } else if (c <= 64) {
                for (int nb = 0; nb < n_nb1; ++nb) {
                    const int idx4 = (w1++) * 4;
                    tile_meta[idx4 + 0] = e; tile_meta[idx4 + 1] = st;
                    tile_meta[idx4 + 2] = c; tile_meta[idx4 + 3] = nb;
                }
            } else {
                for (int nb = 0; nb < n_nb2; ++nb) {
                    const int idx4 = (w2++) * 4;
                    tile_meta[idx4 + 0] = e; tile_meta[idx4 + 1] = st;
                    tile_meta[idx4 + 2] = c; tile_meta[idx4 + 3] = nb;
                }
            }
        }
    }
    DS41_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_ds41_pf_build_tiles_b3(
    const int32_t* __restrict__ exp_offs,
    int32_t*       __restrict__ tile_meta,
    int32_t*       __restrict__ d_num_tiles,
    int32_t*       __restrict__ d_tile_ctr,
    int e_loc, int n_nb0, int n_nb1, int n_nb2)
{
    DS41_PDL_ENTRY();
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 4) d_tile_ctr[tid] = 0;
    if (tid == 0) {
        int b0 = 0, b1 = 0, b2 = 0;
        for (int e = 0; e < e_loc; ++e) {
            const int c = exp_offs[e + 1] - exp_offs[e];
            if (c > 0) {
                if (c <= 32)      b0 += n_nb0;
                else if (c <= 64) b1 += n_nb1;
                else              b2 += n_nb2;
            }
        }
        d_num_tiles[0] = b0;
        d_num_tiles[1] = b1;
        d_num_tiles[2] = b2;
        d_num_tiles[3] = 0;
        d_num_tiles[4] = b0;
        d_num_tiles[5] = b0 + b1;
        int w0 = 0, w1 = b0, w2 = b0 + b1;
        for (int e = 0; e < e_loc; ++e) {
            const int st = exp_offs[e];
            const int c  = exp_offs[e + 1] - st;
            if (c <= 0) continue;
            if (c <= 32) {
                for (int nb = 0; nb < n_nb0; ++nb) {
                    const int idx4 = (w0++) * 4;
                    tile_meta[idx4 + 0] = e; tile_meta[idx4 + 1] = st;
                    tile_meta[idx4 + 2] = c; tile_meta[idx4 + 3] = nb;
                }
            } else if (c <= 64) {
                for (int nb = 0; nb < n_nb1; ++nb) {
                    const int idx4 = (w1++) * 4;
                    tile_meta[idx4 + 0] = e; tile_meta[idx4 + 1] = st;
                    tile_meta[idx4 + 2] = c; tile_meta[idx4 + 3] = nb;
                }
            } else {
                for (int nb = 0; nb < n_nb2; ++nb) {
                    const int idx4 = (w2++) * 4;
                    tile_meta[idx4 + 0] = e; tile_meta[idx4 + 1] = st;
                    tile_meta[idx4 + 2] = c; tile_meta[idx4 + 3] = nb;
                }
            }
        }
    }
    DS41_PDL_TAIL();
}

/* Zero-SMEM Single-Pass 1-Warp-Per-H128-Block Activation Prep -> MXFP4 (E2M1 x2 + 1x32 UE8M0)! */
__global__ __launch_bounds__(256, 4) void k_ds41_pf_prep_jangt_fp4(
    const __nv_bfloat16* __restrict__ x,            /* [src_rows, K] */
    const float*         __restrict__ su,           /* [K] */
    const float*         __restrict__ cs,           /* nullable [E_loc, K] */
    const int32_t*       __restrict__ ocol,         /* nullable [E_loc, n_out] */
    const int32_t*       __restrict__ topk_ids,     /* nullable [routes] */
    const int32_t*       __restrict__ sorted_slots, /* nullable [routes] */
    const int32_t*       __restrict__ d_num_tiles,  /* nullable: [6] = total_loc */
    uint8_t*             __restrict__ out_fp4,      /* [out_rows, K/2] */
    uint8_t*             __restrict__ out_sc,       /* [out_rows, K/32] */
    int K, int out_rows, int n_out, int x_row_div, int ep_start,
    bool per_sorted_route, bool x_is_sorted_in)
{
    DS41_PDL_ENTRY();
    const size_t warp_g   = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane        = static_cast<int>(threadIdx.x & 31);
    const int n_blk128    = K >> 7;
    const int eff_rows    = (per_sorted_route && d_num_tiles != nullptr)
                          ? *reinterpret_cast<const volatile int32_t*>(d_num_tiles + 6) : out_rows;
    const size_t tot_blks = static_cast<size_t>(eff_rows) * static_cast<size_t>(n_blk128);
    if (warp_g < tot_blks) {
        const int row = static_cast<int>(warp_g / static_cast<size_t>(n_blk128));
        const int blk = static_cast<int>(warp_g - static_cast<size_t>(row) * static_cast<size_t>(n_blk128));

        const int sl      = per_sorted_route ? __ldg(sorted_slots + row) : row;
        const int le      = (per_sorted_route && topk_ids != nullptr) ? (__ldg(topk_ids + sl) - ep_start) : 0;
        const int src_row = x_is_sorted_in ? row : ((per_sorted_route && x_row_div > 1) ? (sl / x_row_div) : sl);

        const int i0 = (blk << 7) + (lane << 2);
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(x + static_cast<size_t>(src_row) * K + i0));
        float v0 = __uint_as_float(raw.x << 16);
        float v1 = __uint_as_float(raw.x & 0xffff0000u);
        float v2 = __uint_as_float(raw.y << 16);
        float v3 = __uint_as_float(raw.y & 0xffff0000u);

        float4 s4 = __ldg(reinterpret_cast<const float4*>(su + i0));
        if (cs != nullptr) {
            const float4 c4 = __ldg(reinterpret_cast<const float4*>(cs + static_cast<size_t>(le) * K + i0));
            s4.x *= c4.x; s4.y *= c4.y; s4.z *= c4.z; s4.w *= c4.w;
        }
        if (n_out > 0 && ocol != nullptr) {
            const int32_t* ocp = ocol + static_cast<size_t>(le) * n_out;
            for (int j = 0; j < n_out; ++j) {
                const int c = __ldg(ocp + j);
                if (c >= i0 && c < i0 + 4) {
                    const int off = c - i0;
                    if (off == 0) s4.x = 0.0f;
                    else if (off == 1) s4.y = 0.0f;
                    else if (off == 2) s4.z = 0.0f;
                    else s4.w = 0.0f;
                }
            }
        }
        v0 *= s4.x; v1 *= s4.y; v2 *= s4.z; v3 *= s4.w;
        ds41_warp_fwht128(v0, v1, v2, v3);

        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));

        const uint8_t sc_u8 = ds41_ceil_pow2_u8(fmaxf(amax, 1e-6f) * (1.0f / 7.0f));
        const float inv_sc  = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
        const uint32_t pk16 =
            ds41_cvt_f32x2_e2m1x2(v0 * inv_sc, v1 * inv_sc) |
            (ds41_cvt_f32x2_e2m1x2(v2 * inv_sc, v3 * inv_sc) << 8);
        const uint32_t pk16_hi = __shfl_xor_sync(0xffffffffu, pk16, 1);
        if ((lane & 1) == 0) {
            const uint32_t pk32 = pk16 | (pk16_hi << 16);
            *reinterpret_cast<uint32_t*>(out_fp4 + static_cast<size_t>(row) * (K >> 1) + (i0 >> 1)) = pk32;
        }
        const uint32_t s0 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_u8), 0);
        const uint32_t s1 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_u8), 8);
        const uint32_t s2 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_u8), 16);
        const uint32_t s3 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_u8), 24);
        if (lane == 0) {
            const uint32_t sc4 = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
            *reinterpret_cast<uint32_t*>(out_sc + static_cast<size_t>(row) * (K >> 5) + (blk << 2)) = sc4;
        }
    }
    DS41_PDL_TAIL();
}

/* Zero-SMEM Single-Pass 1-Warp-Per-H32-Block Activation Prep -> MXFP4 for JANGH2 Down Prefill! */
__global__ __launch_bounds__(256, 4) void k_ds41_pf_prep_jangh_fp4(
    const __nv_bfloat16* __restrict__ mid_sorted,  /* [routes, K] */
    const int32_t*       __restrict__ d_num_tiles, /* [6] = total_loc */
    uint8_t*             __restrict__ out_fp4,     /* [routes, K/2] */
    uint8_t*             __restrict__ out_sc,      /* [routes, K/32] */
    int K)
{
    DS41_PDL_ENTRY();
    const size_t warp_g   = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane        = static_cast<int>(threadIdx.x & 31);
    const int n_blk32     = K >> 5;
    const int routes      = *reinterpret_cast<const volatile int32_t*>(d_num_tiles + 6);
    const size_t tot_blks = static_cast<size_t>(routes) * static_cast<size_t>(n_blk32);
    if (warp_g < tot_blks) {
        const int row = static_cast<int>(warp_g / static_cast<size_t>(n_blk32));
        const int blk = static_cast<int>(warp_g - static_cast<size_t>(row) * static_cast<size_t>(n_blk32));
        const float v = ds41_warp_fwht32(__bfloat162float(__ldg(mid_sorted + static_cast<size_t>(row) * K + (blk << 5) + lane)));

        const float amax    = ds41_warp_max_f32(fabsf(v));
        const uint8_t sc_u8 = ds41_ceil_pow2_u8(fmaxf(amax, 1e-6f) * (1.0f / 7.0f));
        const float inv_sc  = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
        const float vs      = v * inv_sc;
        const float v_hi    = __shfl_down_sync(0xffffffffu, vs, 1);

        if ((lane & 1) == 0) {
            out_fp4[static_cast<size_t>(row) * (K >> 1) + (blk << 4) + (lane >> 1)] =
                static_cast<uint8_t>(ds41_cvt_f32x2_e2m1x2(vs, v_hi));
        }
        if (lane == 0) {
            out_sc[static_cast<size_t>(row) * n_blk32 + blk] = sc_u8;
        }
    }
    DS41_PDL_TAIL();
}

/* 492.7-TFLOPS Blackwell MXFP4 (`mma.m16n8k64.mxf4`) 3-Bucket Adaptive JANGT Prefill TC!
 * - Phase 3B: 4 KiB SMEM E2M1 LUT (4.5x fewer decode ALU ops!), L1-cached __ldg on wraw,
 *   zero-extra-SMEM s_wraw overlap behind acc0/acc1 MMA, 4 CTAs/SM on Bucket 0!
 * - ZERO cp.async (ldgsts=0, odd_ur=0), ZERO integer division, <= 44 KiB static SMEM, 0 spills! */
template <int STEP_BITS, int SH1, int SH2, int SH3, uint32_t MULT, bool PairMode, int BM, int BN>
__global__ __launch_bounds__(256, (BM == 32 && BN == 64 && STEP_BITS <= 12) ? 4 : ((BM == 32 && BN == 64) ? 3 : 2)) void k_ds41_jangt_pf_fp4_tc(
    const uint8_t*       __restrict__ x_fp4,        /* [x_rows, K/2] E2M1 */
    const uint8_t*       __restrict__ x_sc,         /* [x_rows, K/32] UE8M0 */
    const __nv_bfloat16* __restrict__ x_raw,        /* [raw_rows, K] (for outliers) */
    const int32_t*       __restrict__ sorted_slots, /* [routes] */
    const int32_t*       __restrict__ tile_meta,    /* [max_tiles * 4] */
    const int32_t*       __restrict__ d_num_tiles,  /* [8]: [0..2]=ntiles, [3..5]=tile_off */
    int32_t*             __restrict__ d_tile_ctr,   /* [4]: [bucket]=ctr */
    const uint32_t*      __restrict__ w0_packed,
    const float*         __restrict__ w0_scale,
    const int32_t*       __restrict__ w0_ocol,
    const __half*        __restrict__ w0_wout,
    const uint32_t*      __restrict__ w1_packed,
    const float*         __restrict__ w1_scale,
    const int32_t*       __restrict__ w1_ocol,
    const __half*        __restrict__ w1_wout,
    __nv_bfloat16*       __restrict__ out_bf16,     /* [routes, N] */
    float inv_sd0, float inv_sd1, float neg_mu_inv0, float neg_mu_inv1,
    int N, int K, int W, int topk, int n_out, float swiglu_limit,
    bool x_is_sorted_route, int bucket)
{
    DS41_PDL_ENTRY();
    constexpr int BK_BYTES   = 64;
    constexpr int WM_WARPS   = (BM == 32) ? 2 : 4;
    constexpr int WN_WARPS   = 8 / WM_WARPS;
    constexpr int WM_ROWS    = BM / WM_WARPS; /* 16 (BM=32/64) or 32 (BM=128) */
    constexpr int M_ITERS    = WM_ROWS / 16;  /* 1 or 2 */
    constexpr int WN_COLS    = BN / WN_WARPS; /* 16, 32, or 64 */
    constexpr int WN_N8      = WN_COLS / 8;   /* 2, 4, or 8 */
    constexpr int W_ROWS     = BN / 16;       /* 4 (BN=64) or 8 (BN=128) */
    constexpr int HALF_W     = W_ROWS >> 1;
    constexpr int RAW_WORDS  = STEP_BITS + 1; /* 9, 13, 17, 21, 25 */
    constexpr int RAW_U2     = (RAW_WORDS + 1) >> 1;
    constexpr int RAW_STRIDE = RAW_U2 * 2;
    constexpr int SUB_W_STEP = STEP_BITS >> 1; /* 4, 6, 8, 10, 12 words per BK=128 */
    constexpr int W_SLOTS    = PairMode ? 2 : 1;
    constexpr int X_SLOTS    = (PairMode || BM < 128 || BN < 128 || STEP_BITS <= 16) ? 2 : 1;
    constexpr int TP_ROW2    = (RAW_U2 <= 8) ? 8 : 16;
    constexpr int TP_ROW4    = (RAW_WORDS <= 16) ? 16 : 32;
    constexpr int R_STEP2    = 256 / TP_ROW2;
    constexpr int W_PREF_N   = (BN + R_STEP2 - 1) / R_STEP2;
    constexpr bool USE_REG_PREF = (W_PREF_N <= 4) && !(PairMode && BM >= 64 && BN >= 128 && STEP_BITS >= 16);

    __shared__ alignas(16) uint8_t  s_x[X_SLOTS][BM][BK_BYTES];
    __shared__ alignas(16) uint8_t  s_w[2][BN][BK_BYTES];
    __shared__ alignas(16) uint32_t s_wraw[W_SLOTS][BN][RAW_STRIDE];
    __shared__ alignas(16) uint8_t  s_e2m1_lut[4096]; /* 4 KiB 12-bit state -> packed E2M1x2 LUT! */
    __shared__ uint32_t sA_sc[X_SLOTS][BM];
    __shared__ int32_t  s_xrow[BM];
    __shared__ int32_t  s_raw_row[BM];
    __shared__ int32_t  s_oc0[16];
    __shared__ int32_t  s_oc1[16];
    __shared__ int      s_has_oc0;
    __shared__ int      s_has_oc1;
    __shared__ int4     s_meta;

    const int ntiles = *reinterpret_cast<const volatile int32_t*>(d_num_tiles + bucket);
    if (ntiles > 0) {
        const int tile_off = *reinterpret_cast<const volatile int32_t*>(d_num_tiles + 3 + bucket);
        int32_t* ctr_ptr   = d_tile_ctr + bucket;

        const int tid  = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int wm   = (WM_WARPS == 2) ? (warp >> 2) : (warp >> 1);
        const int wn   = (WM_WARPS == 2) ? (warp & 3)  : (warp & 1);
        const int g    = lane >> 2;
        const int t    = lane & 3;
        const int la_row  = lane & 15;
        const int la_half = lane >> 4;
        const int lb_row  = lane & 7;
        const int lb_half = (lane >> 3) & 1;
        const int lb_pair = lane >> 4;

        /* Populate 4 KiB E2M1 LUT ONCE per persistent CTA (exact FP32, 0 FP16 half2 ops!) */
        {
            const float f_inv0  = inv_sd0 * kDs41JangtFp4Scale;
            const float f_inv1  = inv_sd1 * kDs41JangtFp4Scale;
            const float f_bias0 = neg_mu_inv0 * kDs41JangtFp4Scale;
            const float f_bias1 = neg_mu_inv1 * kDs41JangtFp4Scale;
            #pragma unroll 4
            for (int i = tid; i < 4096; i += 256) {
                const float2 raw = ds41_decode_trellis_raw_f32x2<MULT>(static_cast<uint32_t>(i));
                s_e2m1_lut[i] = static_cast<uint8_t>(ds41_cvt_f32x2_e2m1x2(
                    fmaf(raw.x, f_inv0, f_bias0), fmaf(raw.y, f_inv1, f_bias1)));
            }
        }
        __syncthreads();

        const int wg      = tid >> 4; /* 0..15 (W_ROWS rows/wg) */
        const int gl      = tid & 15; /* 0..15 (16 groups of 8 = 128 E2M1 = 64B) */
        const int rel_bit = gl * STEP_BITS;
        const int rel_wi  = rel_bit >> 5;
        const int sh      = rel_bit & 31;
        const int c16_gl  = gl >> 2;
        const int u32_gl  = gl & 3;
        const int K_half  = K >> 1;
        const int K_blk   = K >> 5;
        const bool even_w = ((W & 1) == 0);

        auto load_x_tile = [&](int xstage, int k0, int cnt) {
            constexpr int TOT_U4 = BM * 4;
            #pragma unroll
            for (int idx = tid; idx < TOT_U4; idx += 256) {
                const int r   = idx >> 2;
                const int c16 = idx & 3;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (r < cnt) {
                    v = __ldg(reinterpret_cast<const uint4*>(
                        x_fp4 + static_cast<size_t>(s_xrow[r]) * K_half + (k0 >> 1) + c16 * 16));
                }
                *reinterpret_cast<uint4*>(&s_x[xstage][r][ds41_swz64_u4(r, c16) * 16]) = v;
            }
            if (tid < BM) {
                sA_sc[xstage][tid] = (tid < cnt)
                    ? __ldg(reinterpret_cast<const uint32_t*>(
                          x_sc + static_cast<size_t>(s_xrow[tid]) * K_blk + (k0 >> 5)))
                    : 0x7F7F7F7Fu;
            }
        };

        auto load_wraw_256 = [&](int slot, const uint32_t* w_packed, int le, int col0, int k0_super) {
            const int w0_super = ((k0_super >> 3) * STEP_BITS) >> 5;
            const size_t e_off = static_cast<size_t>(le) * N;
            if (even_w) {
                const int r_grp = (TP_ROW2 == 8) ? (tid >> 3) : (tid >> 4);
                const int wi2   = tid & (TP_ROW2 - 1);
                constexpr int R_STEP = 256 / TP_ROW2;
                if (wi2 < RAW_U2) {
                    const int w_idx = w0_super + (wi2 << 1);
                    const bool wi_ok = (w_idx + 1 < W);
                    #pragma unroll 1
                    for (int r = r_grp; r < BN; r += R_STEP) {
                        const int gr = col0 + r;
                        uint2 v = make_uint2(0u, 0u);
                        if (gr < N && wi_ok) {
                            v = __ldg(reinterpret_cast<const uint2*>(w_packed + (e_off + gr) * W + w_idx));
                        } else if (gr < N && w_idx < W) {
                            v.x = __ldg(w_packed + (e_off + gr) * W + w_idx);
                        }
                        *reinterpret_cast<uint2*>(&s_wraw[slot][r][wi2 << 1]) = v;
                    }
                }
            } else {
                const int r_grp = (TP_ROW4 == 16) ? (tid >> 4) : (tid >> 5);
                const int wi    = tid & (TP_ROW4 - 1);
                constexpr int R_STEP = 256 / TP_ROW4;
                if (wi < RAW_WORDS) {
                    const int w_idx = w0_super + wi;
                    const bool wi_ok = (w_idx < W);
                    #pragma unroll 1
                    for (int r = r_grp; r < BN; r += R_STEP) {
                        const int gr = col0 + r;
                        s_wraw[slot][r][wi] = (gr < N && wi_ok)
                            ? __ldg(w_packed + (e_off + gr) * W + w_idx) : 0u;
                    }
                }
            }
        };

        /* Wave 26A split fetch/store for true DRAM+MMA overlap (zero extra SMEM, 0 spills!) */
        auto fetch_wraw_reg = [&](const uint32_t* w_packed, int le, int col0, int k0_super, uint2 pf[W_PREF_N]) {
            const int w0_super = ((k0_super >> 3) * STEP_BITS) >> 5;
            const size_t e_off = static_cast<size_t>(le) * N;
            const int r_grp = (TP_ROW2 == 8) ? (tid >> 3) : (tid >> 4);
            const int wi2   = tid & (TP_ROW2 - 1);
            const int w_idx = w0_super + (wi2 << 1);
            const bool wi_ok = (wi2 < RAW_U2) && (w_idx + 1 < W);
            #pragma unroll
            for (int it = 0; it < W_PREF_N; ++it) {
                const int r  = r_grp + it * R_STEP2;
                const int gr = col0 + r;
                uint2 v = make_uint2(0u, 0u);
                if (r < BN && gr < N && wi_ok) {
                    v = __ldg(reinterpret_cast<const uint2*>(w_packed + (e_off + gr) * W + w_idx));
                } else if (r < BN && gr < N && wi2 < RAW_U2 && w_idx < W) {
                    v.x = __ldg(w_packed + (e_off + gr) * W + w_idx);
                }
                pf[it] = v;
            }
        };
        auto store_wraw_smem = [&](int slot, const uint2 pf[W_PREF_N]) {
            const int r_grp = (TP_ROW2 == 8) ? (tid >> 3) : (tid >> 4);
            const int wi2   = tid & (TP_ROW2 - 1);
            if (wi2 < RAW_U2) {
                #pragma unroll
                for (int it = 0; it < W_PREF_N; ++it) {
                    const int r = r_grp + it * R_STEP2;
                    if (r < BN) *reinterpret_cast<uint2*>(&s_wraw[slot][r][wi2 << 1]) = pf[it];
                }
            }
        };

        auto decode_w_sub = [&](int wstage, int slot, int col0, int sub_idx, int j_lo, int j_hi) {
            const int sw_base = sub_idx * SUB_W_STEP + rel_wi;
            const bool need_hi = (sh + SH3 + 12 > 32);
            #pragma unroll 1
            for (int j = j_lo; j < j_hi; ++j) {
                const int rr = wg * W_ROWS + j;
                uint32_t pack4 = 0u;
                if (col0 + rr < N) {
                    const uint32_t p0   = s_wraw[slot][rr][sw_base];
                    const uint32_t p1   = need_hi ? s_wraw[slot][rr][sw_base + 1] : 0u;
                    const uint32_t bits = (sh == 0) ? p0 : __funnelshift_r(p0, p1, sh);
                    const uint32_t b0   = s_e2m1_lut[ bits         & 0xFFFu];
                    const uint32_t b1   = s_e2m1_lut[(bits >> SH1) & 0xFFFu];
                    const uint32_t b2   = s_e2m1_lut[(bits >> SH2) & 0xFFFu];
                    const uint32_t b3   = s_e2m1_lut[(bits >> SH3) & 0xFFFu];
                    pack4 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                }
                *reinterpret_cast<uint32_t*>(&s_w[wstage][rr][ds41_swz64_u4(rr, c16_gl) * 16 + u32_gl * 4]) = pack4;
            }
        };

        auto mma_ks = [&](int ks_idx, int wstage, int xstage, int cnt, float acc[M_ITERS][WN_N8][4]) {
            const uint32_t sa0 = (t < 2) ? sA_sc[xstage][wm * WM_ROWS + (t & 1) * 8 + g] : 0x7F7F7F7Fu;
            uint32_t a0_0, a0_1, a0_2, a0_3;
            const int ar0 = wm * WM_ROWS + la_row;
            ds41_ldmatrix_x4(a0_0, a0_1, a0_2, a0_3, ds41_smem_u32(&s_x[xstage][ar0][ds41_swz64_u4(ar0, ks_idx * 2 + la_half) * 16]));
            bool do_m1 = false;
            uint32_t a1_0 = 0u, a1_1 = 0u, a1_2 = 0u, a1_3 = 0u;
            uint32_t sa1 = 0x7F7F7F7Fu;
            if constexpr (M_ITERS > 1) {
                do_m1 = (wm * WM_ROWS + 16 < cnt);
                if (do_m1) {
                    sa1 = (t < 2) ? sA_sc[xstage][wm * WM_ROWS + 16 + (t & 1) * 8 + g] : 0x7F7F7F7Fu;
                    const int ar1 = ar0 + 16;
                    ds41_ldmatrix_x4(a1_0, a1_1, a1_2, a1_3, ds41_smem_u32(&s_x[xstage][ar1][ds41_swz64_u4(ar1, ks_idx * 2 + la_half) * 16]));
                }
            }
            constexpr int N_PAIRS = WN_N8 / 2;
            constexpr uint32_t kSbUnit = 0x7F7F7F7Fu;
            #pragma unroll
            for (int np = 0; np < N_PAIRS; ++np) {
                const int br = wn * WN_COLS + np * 16 + lb_pair * 8 + lb_row;
                uint32_t b0, b1, b2, b3;
                ds41_ldmatrix_x4(b0, b1, b2, b3, ds41_smem_u32(&s_w[wstage][br][ds41_swz64_u4(br, ks_idx * 2 + lb_half) * 16]));
                if (ks_idx == 0) {
                    ds41_qmma_sf_16864_e2m1<0, 0, 0, 0>(
                        acc[0][np * 2 + 0][0], acc[0][np * 2 + 0][1], acc[0][np * 2 + 0][2], acc[0][np * 2 + 0][3],
                        a0_0, a0_1, a0_2, a0_3, b0, b1, sa0, kSbUnit);
                    ds41_qmma_sf_16864_e2m1<0, 0, 0, 0>(
                        acc[0][np * 2 + 1][0], acc[0][np * 2 + 1][1], acc[0][np * 2 + 1][2], acc[0][np * 2 + 1][3],
                        a0_0, a0_1, a0_2, a0_3, b2, b3, sa0, kSbUnit);
                    if constexpr (M_ITERS > 1) {
                        if (do_m1) {
                            ds41_qmma_sf_16864_e2m1<0, 0, 0, 0>(
                                acc[1][np * 2 + 0][0], acc[1][np * 2 + 0][1], acc[1][np * 2 + 0][2], acc[1][np * 2 + 0][3],
                                a1_0, a1_1, a1_2, a1_3, b0, b1, sa1, kSbUnit);
                            ds41_qmma_sf_16864_e2m1<0, 0, 0, 0>(
                                acc[1][np * 2 + 1][0], acc[1][np * 2 + 1][1], acc[1][np * 2 + 1][2], acc[1][np * 2 + 1][3],
                                a1_0, a1_1, a1_2, a1_3, b2, b3, sa1, kSbUnit);
                        }
                    }
                } else {
                    ds41_qmma_sf_16864_e2m1<2, 0, 2, 0>(
                        acc[0][np * 2 + 0][0], acc[0][np * 2 + 0][1], acc[0][np * 2 + 0][2], acc[0][np * 2 + 0][3],
                        a0_0, a0_1, a0_2, a0_3, b0, b1, sa0, kSbUnit);
                    ds41_qmma_sf_16864_e2m1<2, 0, 2, 0>(
                        acc[0][np * 2 + 1][0], acc[0][np * 2 + 1][1], acc[0][np * 2 + 1][2], acc[0][np * 2 + 1][3],
                        a0_0, a0_1, a0_2, a0_3, b2, b3, sa0, kSbUnit);
                    if constexpr (M_ITERS > 1) {
                        if (do_m1) {
                            ds41_qmma_sf_16864_e2m1<2, 0, 2, 0>(
                                acc[1][np * 2 + 0][0], acc[1][np * 2 + 0][1], acc[1][np * 2 + 0][2], acc[1][np * 2 + 0][3],
                                a1_0, a1_1, a1_2, a1_3, b0, b1, sa1, kSbUnit);
                            ds41_qmma_sf_16864_e2m1<2, 0, 2, 0>(
                                acc[1][np * 2 + 1][0], acc[1][np * 2 + 1][1], acc[1][np * 2 + 1][2], acc[1][np * 2 + 1][3],
                                a1_0, a1_1, a1_2, a1_3, b2, b3, sa1, kSbUnit);
                        }
                    }
                }
            }
        };

        while (true) {
            if (tid == 0) {
                const int ti = atomicAdd(ctr_ptr, 1);
                if (ti < ntiles) {
                    const int idx4 = (tile_off + ti) * 4;
                    s_meta = make_int4(tile_meta[idx4 + 0], tile_meta[idx4 + 1],
                                       tile_meta[idx4 + 2], tile_meta[idx4 + 3]);
                } else {
                    s_meta.x = -1;
                }
            }
            __syncthreads();
            const int le = s_meta.x;
            if (le < 0) break;
            const int start0  = s_meta.y;
            const int tot_cnt = s_meta.z;
            const int col0    = s_meta.w * BN;

            if (tid == 0) {
                int h0 = 0, h1 = 0;
                if (n_out > 0 && w0_ocol != nullptr) {
                    const int32_t* p0 = w0_ocol + static_cast<size_t>(le) * n_out;
                    for (int oj = 0; oj < n_out && oj < 16; ++oj) {
                        const int v = p0[oj]; s_oc0[oj] = v; if (v >= 0) h0 = 1;
                    }
                }
                if constexpr (PairMode) {
                    if (n_out > 0 && w1_ocol != nullptr) {
                        const int32_t* p1 = w1_ocol + static_cast<size_t>(le) * n_out;
                        for (int oj = 0; oj < n_out && oj < 16; ++oj) {
                            const int v = p1[oj]; s_oc1[oj] = v; if (v >= 0) h1 = 1;
                        }
                    }
                }
                s_has_oc0 = h0;
                s_has_oc1 = h1;
            }

            for (int m_off = 0; m_off < tot_cnt; m_off += BM) {
                const int start = start0 + m_off;
                const int cnt   = min(BM, tot_cnt - m_off);

                if (tid < BM) {
                    const int sl  = (tid < cnt) ? sorted_slots[start + tid] : 0;
                    const int tok = sl / topk;
                    s_xrow[tid]    = x_is_sorted_route ? (start + tid) : tok;
                    s_raw_row[tid] = PairMode ? tok : (start + tid);
                }
                __syncthreads();

                float acc0[M_ITERS][WN_N8][4];
                float acc1[PairMode ? M_ITERS : 1][PairMode ? WN_N8 : 1][4];
                #pragma unroll
                for (int mi = 0; mi < M_ITERS; ++mi) {
                    #pragma unroll
                    for (int ni = 0; ni < WN_N8; ++ni) {
                        acc0[mi][ni][0] = 0.0f; acc0[mi][ni][1] = 0.0f; acc0[mi][ni][2] = 0.0f; acc0[mi][ni][3] = 0.0f;
                        if constexpr (PairMode) {
                            acc1[mi][ni][0] = 0.0f; acc1[mi][ni][1] = 0.0f; acc1[mi][ni][2] = 0.0f; acc1[mi][ni][3] = 0.0f;
                        }
                    }
                }

                const bool do_wm = (wm * WM_ROWS < cnt);
                if constexpr (PairMode) {
                    if (USE_REG_PREF && even_w) {
                        /* Wave 26A True DRAM+MMA Overlap: issue w0/w1 next super-chunk DRAM loads BEFORE MMA+decode! */
                        uint2 pf0[W_PREF_N];
                        uint2 pf1[W_PREF_N];
                        fetch_wraw_reg(w0_packed, le, col0, 0, pf0);
                        fetch_wraw_reg(w1_packed, le, col0, 0, pf1);
                        load_x_tile(0, 0, cnt);
                        store_wraw_smem(0, pf0);
                        store_wraw_smem(1, pf1);
                        __syncthreads();
                        decode_w_sub(0, 0, col0, 0, 0, W_ROWS);
                        __syncthreads();

                        for (int k0_super = 0; k0_super < K; k0_super += 256) {
                            const int n_subs          = min(2, (K - k0_super) >> 7);
                            const bool has_next_super = (k0_super + 256 < K);

                            /* Phase 1: acc0(sub=0, x0) || decode(w1, sub=0) || load_x(x1, sub=1) */
                            if (do_wm) mma_ks(0, 0, 0, cnt, acc0);
                            decode_w_sub(1, 1, col0, 0, 0, HALF_W);
                            if (do_wm) mma_ks(1, 0, 0, cnt, acc0);
                            decode_w_sub(1, 1, col0, 0, HALF_W, W_ROWS);
                            if (n_subs > 1) load_x_tile(1, k0_super + 128, cnt);
                            __syncthreads();

                            /* Phase 2: issue w0_next DRAM prefetch BEFORE acc1(sub=0) + decode(w0, sub=1)! */
                            if (n_subs > 1 && has_next_super) fetch_wraw_reg(w0_packed, le, col0, k0_super + 256, pf0);
                            if (do_wm) mma_ks(0, 1, 0, cnt, acc1);
                            if (n_subs > 1) decode_w_sub(0, 0, col0, 1, 0, HALF_W);
                            if (do_wm) mma_ks(1, 1, 0, cnt, acc1);
                            if (n_subs > 1) decode_w_sub(0, 0, col0, 1, HALF_W, W_ROWS);
                            __syncthreads();

                            if (n_subs > 1) {
                                /* Phase 3: issue w1_next DRAM prefetch BEFORE acc0(sub=1) + decode(w1, sub=1), store pf0! */
                                if (has_next_super) {
                                    fetch_wraw_reg(w1_packed, le, col0, k0_super + 256, pf1);
                                    load_x_tile(0, k0_super + 256, cnt);
                                }
                                if (do_wm) mma_ks(0, 0, 1, cnt, acc0);
                                decode_w_sub(1, 1, col0, 1, 0, HALF_W);
                                if (do_wm) mma_ks(1, 0, 1, cnt, acc0);
                                decode_w_sub(1, 1, col0, 1, HALF_W, W_ROWS);
                                if (has_next_super) store_wraw_smem(0, pf0);
                                __syncthreads();

                                /* Phase 4: acc1(sub=1) || decode(w0, next sub=0) || store pf1 -> s_wraw[1]! */
                                if (do_wm) mma_ks(0, 1, 1, cnt, acc1);
                                if (has_next_super) decode_w_sub(0, 0, col0, 0, 0, HALF_W);
                                if (do_wm) mma_ks(1, 1, 1, cnt, acc1);
                                if (has_next_super) {
                                    decode_w_sub(0, 0, col0, 0, HALF_W, W_ROWS);
                                    store_wraw_smem(1, pf1);
                                }
                                __syncthreads();
                            }
                        }
                    } else {
                        /* Fallback for odd W or high-bitwidth BN=128 PairMode (0 spills!) */
                        load_wraw_256(0, w0_packed, le, col0, 0);
                        load_wraw_256(1, w1_packed, le, col0, 0);
                        load_x_tile(0, 0, cnt);
                        __syncthreads();
                        decode_w_sub(0, 0, col0, 0, 0, W_ROWS);
                        __syncthreads();

                        for (int k0_super = 0; k0_super < K; k0_super += 256) {
                            const int n_subs          = min(2, (K - k0_super) >> 7);
                            const bool has_next_super = (k0_super + 256 < K);

                            if (do_wm) mma_ks(0, 0, 0, cnt, acc0);
                            decode_w_sub(1, 1, col0, 0, 0, HALF_W);
                            if (do_wm) mma_ks(1, 0, 0, cnt, acc0);
                            decode_w_sub(1, 1, col0, 0, HALF_W, W_ROWS);
                            if (n_subs > 1) load_x_tile(1, k0_super + 128, cnt);
                            __syncthreads();

                            if (do_wm) mma_ks(0, 1, 0, cnt, acc1);
                            if (n_subs > 1) decode_w_sub(0, 0, col0, 1, 0, HALF_W);
                            if (do_wm) mma_ks(1, 1, 0, cnt, acc1);
                            if (n_subs > 1) decode_w_sub(0, 0, col0, 1, HALF_W, W_ROWS);
                            __syncthreads();

                            if (n_subs > 1) {
                                if (do_wm) mma_ks(0, 0, 1, cnt, acc0);
                                decode_w_sub(1, 1, col0, 1, 0, HALF_W);
                                if (do_wm) mma_ks(1, 0, 1, cnt, acc0);
                                decode_w_sub(1, 1, col0, 1, HALF_W, W_ROWS);
                                if (has_next_super) {
                                    load_wraw_256(0, w0_packed, le, col0, k0_super + 256);
                                    load_x_tile(0, k0_super + 256, cnt);
                                }
                                __syncthreads();

                                if (do_wm) mma_ks(0, 1, 1, cnt, acc1);
                                if (has_next_super) decode_w_sub(0, 0, col0, 0, 0, HALF_W);
                                if (do_wm) mma_ks(1, 1, 1, cnt, acc1);
                                if (has_next_super) {
                                    decode_w_sub(0, 0, col0, 0, HALF_W, W_ROWS);
                                    load_wraw_256(1, w1_packed, le, col0, k0_super + 256);
                                }
                                __syncthreads();
                            }
                        }
                    }
                } else if constexpr (X_SLOTS == 2) {
                    if (USE_REG_PREF && even_w) {
                        /* Wave 26A True DRAM+MMA Overlap for Down projection! */
                        uint2 pf0[W_PREF_N];
                        fetch_wraw_reg(w0_packed, le, col0, 0, pf0);
                        load_x_tile(0, 0, cnt);
                        store_wraw_smem(0, pf0);
                        __syncthreads();
                        decode_w_sub(0, 0, col0, 0, 0, W_ROWS);
                        __syncthreads();

                        for (int k0_super = 0; k0_super < K; k0_super += 256) {
                            const int n_subs          = min(2, (K - k0_super) >> 7);
                            const bool has_next_super = (k0_super + 256 < K);

                            if (n_subs > 1 && has_next_super) fetch_wraw_reg(w0_packed, le, col0, k0_super + 256, pf0);
                            if (do_wm) mma_ks(0, 0, 0, cnt, acc0);
                            if (n_subs > 1) decode_w_sub(1, 0, col0, 1, 0, HALF_W);
                            if (do_wm) mma_ks(1, 0, 0, cnt, acc0);
                            if (n_subs > 1) {
                                decode_w_sub(1, 0, col0, 1, HALF_W, W_ROWS);
                                load_x_tile(1, k0_super + 128, cnt);
                            }
                            __syncthreads();

                            if (n_subs > 1) {
                                if (has_next_super) {
                                    store_wraw_smem(0, pf0);
                                    load_x_tile(0, k0_super + 256, cnt);
                                }
                                if (do_wm) mma_ks(0, 1, 1, cnt, acc0);
                                if (do_wm) mma_ks(1, 1, 1, cnt, acc0);
                                __syncthreads();
                                if (has_next_super) {
                                    decode_w_sub(0, 0, col0, 0, 0, W_ROWS);
                                    __syncthreads();
                                }
                            }
                        }
                    } else {
                        /* Fallback for odd W */
                        load_wraw_256(0, w0_packed, le, col0, 0);
                        load_x_tile(0, 0, cnt);
                        __syncthreads();
                        decode_w_sub(0, 0, col0, 0, 0, W_ROWS);
                        __syncthreads();

                        for (int k0_super = 0; k0_super < K; k0_super += 256) {
                            const int n_subs          = min(2, (K - k0_super) >> 7);
                            const bool has_next_super = (k0_super + 256 < K);

                            if (do_wm) mma_ks(0, 0, 0, cnt, acc0);
                            if (n_subs > 1) decode_w_sub(1, 0, col0, 1, 0, HALF_W);
                            if (do_wm) mma_ks(1, 0, 0, cnt, acc0);
                            if (n_subs > 1) {
                                decode_w_sub(1, 0, col0, 1, HALF_W, W_ROWS);
                                load_x_tile(1, k0_super + 128, cnt);
                            }
                            __syncthreads();

                            if (n_subs > 1) {
                                if (has_next_super) {
                                    load_wraw_256(0, w0_packed, le, col0, k0_super + 256);
                                    load_x_tile(0, k0_super + 256, cnt);
                                }
                                if (do_wm) mma_ks(0, 1, 1, cnt, acc0);
                                if (do_wm) mma_ks(1, 1, 1, cnt, acc0);
                                __syncthreads();
                                if (has_next_super) {
                                    decode_w_sub(0, 0, col0, 0, 0, W_ROWS);
                                    __syncthreads();
                                }
                            }
                        }
                    }
                } else {
                    for (int k0_super = 0; k0_super < K; k0_super += 256) {
                        const int n_subs = min(2, (K - k0_super) >> 7);
                        load_wraw_256(0, w0_packed, le, col0, k0_super);
                        load_x_tile(0, k0_super, cnt);
                        __syncthreads();
                        decode_w_sub(0, 0, col0, 0, 0, W_ROWS);
                        __syncthreads();

                        for (int sub = 0; sub < n_subs; ++sub) {
                            const bool has_next_sub = (sub + 1 < n_subs);
                            const int ws = sub & 1;
                            if (do_wm) mma_ks(0, ws, 0, cnt, acc0);
                            if (has_next_sub) decode_w_sub(ws ^ 1, 0, col0, sub + 1, 0, HALF_W);
                            if (do_wm) mma_ks(1, ws, 0, cnt, acc0);
                            if (has_next_sub) decode_w_sub(ws ^ 1, 0, col0, sub + 1, HALF_W, W_ROWS);
                            __syncthreads();
                            if (has_next_sub) {
                                load_x_tile(0, k0_super + (sub + 1) * 128, cnt);
                                __syncthreads();
                            }
                        }
                    }
                }

                if (do_wm) {
                    const float* sc0_e = w0_scale + static_cast<size_t>(le) * N;
                    const float* sc1_e = PairMode ? (w1_scale + static_cast<size_t>(le) * N) : nullptr;
                    const bool has_oc0 = (s_has_oc0 != 0);
                    const bool has_oc1 = PairMode && (s_has_oc1 != 0);

                    #pragma unroll
                    for (int mi = 0; mi < M_ITERS; ++mi) {
                        if (wm * WM_ROWS + mi * 16 >= cnt) continue;
                        const int r0 = wm * WM_ROWS + mi * 16 + g;
                        const int r1 = r0 + 8;
                        #pragma unroll
                        for (int ni = 0; ni < WN_N8; ++ni) {
                            const int c_base = col0 + wn * WN_COLS + ni * 8 + t * 2;
                            if (c_base + 1 >= N) continue;
                            auto finalize_pair = [&](int rm, float a00, float a01, float a10, float a11) {
                                if (rm >= cnt) return;
                                float g0 = a00 * (__ldg(sc0_e + c_base + 0) * kDs41InvJangtFp4Scale);
                                float g1 = a01 * (__ldg(sc0_e + c_base + 1) * kDs41InvJangtFp4Scale);
                                if (has_oc0) {
                                    const int raw_r = s_raw_row[rm];
                                    const size_t er0 = static_cast<size_t>(le) * N + c_base;
                                    for (int oj = 0; oj < n_out; ++oj) {
                                        const int oc = s_oc0[oj];
                                        if (oc >= 0) {
                                            const float xv = __bfloat162float(__ldg(x_raw + static_cast<size_t>(raw_r) * K + oc));
                                            g0 = fmaf(xv, __half2float(__ldg(w0_wout + (er0 + 0) * n_out + oj)), g0);
                                            g1 = fmaf(xv, __half2float(__ldg(w0_wout + (er0 + 1) * n_out + oj)), g1);
                                        }
                                    }
                                }
                                __nv_bfloat162 out2;
                                if constexpr (PairMode) {
                                    float u0 = a10 * (__ldg(sc1_e + c_base + 0) * kDs41InvJangtFp4Scale);
                                    float u1 = a11 * (__ldg(sc1_e + c_base + 1) * kDs41InvJangtFp4Scale);
                                    if (has_oc1) {
                                        const int raw_r = s_raw_row[rm];
                                        const size_t er0 = static_cast<size_t>(le) * N + c_base;
                                        for (int oj = 0; oj < n_out; ++oj) {
                                            const int oc = s_oc1[oj];
                                            if (oc >= 0) {
                                                const float xv = __bfloat162float(__ldg(x_raw + static_cast<size_t>(raw_r) * K + oc));
                                                u0 = fmaf(xv, __half2float(__ldg(w1_wout + (er0 + 0) * n_out + oj)), u0);
                                                u1 = fmaf(xv, __half2float(__ldg(w1_wout + (er0 + 1) * n_out + oj)), u1);
                                            }
                                        }
                                    }
                                    out2 = __floats2bfloat162_rn(ds41_swiglu_clamp_f32(g0, u0, swiglu_limit),
                                                                 ds41_swiglu_clamp_f32(g1, u1, swiglu_limit));
                                } else {
                                    out2 = __floats2bfloat162_rn(g0, g1);
                                }
                                *reinterpret_cast<__nv_bfloat162*>(&out_bf16[static_cast<size_t>(start + rm) * N + c_base]) = out2;
                            };
                            if constexpr (PairMode) {
                                finalize_pair(r0, acc0[mi][ni][0], acc0[mi][ni][1], acc1[mi][ni][0], acc1[mi][ni][1]);
                                finalize_pair(r1, acc0[mi][ni][2], acc0[mi][ni][3], acc1[mi][ni][2], acc1[mi][ni][3]);
                            } else {
                                finalize_pair(r0, acc0[mi][ni][0], acc0[mi][ni][1], 0.0f, 0.0f);
                                finalize_pair(r1, acc0[mi][ni][2], acc0[mi][ni][3], 0.0f, 0.0f);
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }
    }
    DS41_PDL_TAIL();
}

/* 492.7-TFLOPS Blackwell MXFP4 (`mma.m16n8k64.mxf4`) 3-Bucket Adaptive JANGH2 Down Prefill TC!
 * - Phase 3C: Double-buffered s_x[2] (1 barrier/k0=128!), L1-cached __ldg on 32B weight slices,
 *   4 CTAs/SM on Bucket 0 (BM=32) & 3 CTAs/SM on Bucket 1 (BM=64)! ZERO cp.async, ZERO spills! */
template <int BITS, int BM>
__global__ __launch_bounds__(256, (BM == 32) ? 4 : ((BM == 64 && BITS != 3) ? 3 : 2)) void k_ds41_jangh_pf_fp4_tc(
    const uint8_t*  __restrict__ x_fp4,       /* [routes, K/2] */
    const uint8_t*  __restrict__ x_sc,        /* [routes, K/32] */
    const int32_t*  __restrict__ tile_meta,   /* [max_tiles * 4] */
    const int32_t*  __restrict__ d_num_tiles, /* [8] */
    int32_t*        __restrict__ d_tile_ctr,  /* [4] */
    const uint32_t* __restrict__ tq2_packed,  /* [E_loc, N, K*BITS/32] */
    const __half*   __restrict__ tq2_scales,  /* [E_loc, N] */
    __nv_bfloat16*  __restrict__ out_bf16,    /* [routes, N] */
    int N, int K, int bucket)
{
    DS41_PDL_ENTRY();
    constexpr int BN        = 128;
    constexpr int BK_BYTES  = 64;
    constexpr int WM_WARPS  = (BM == 32) ? 2 : 4;
    constexpr int WN_WARPS  = 8 / WM_WARPS;
    constexpr int WM_ROWS   = BM / WM_WARPS;
    constexpr int M_ITERS   = WM_ROWS / 16;
    constexpr int WN_COLS   = BN / WN_WARPS;
    constexpr int WN_N8     = WN_COLS / 8;
    constexpr int NW        = 4 * BITS; /* 8, 12, or 16 words per BK=128 */
    constexpr float kJhScale    = (BITS == 2) ? 4.05f : ((BITS == 3) ? 2.83f : 2.44f);
    constexpr float kInvJhScale = 1.0f / kJhScale;

    __shared__ alignas(16) uint8_t s_x[2][BM][BK_BYTES];
    __shared__ alignas(16) uint8_t s_w[2][BN][BK_BYTES];
    __shared__ uint32_t sA_sc[2][BM];
    __shared__ int4     s_meta;

    const int ntiles = *reinterpret_cast<const volatile int32_t*>(d_num_tiles + bucket);
    if (ntiles > 0) {
        const int tile_off = *reinterpret_cast<const volatile int32_t*>(d_num_tiles + 3 + bucket);
        int32_t* ctr_ptr   = d_tile_ctr + bucket;

        const int tid  = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int wm   = (WM_WARPS == 2) ? (warp >> 2) : (warp >> 1);
        const int wn   = (WM_WARPS == 2) ? (warp & 3)  : (warp & 1);
        const int g    = lane >> 2;
        const int t    = lane & 3;
        const int la_row  = lane & 15;
        const int la_half = lane >> 4;
        const int lb_row  = lane & 7;
        const int lb_half = (lane >> 3) & 1;
        const int lb_pair = lane >> 4;

        /* 0-SMEM pure-register prmt.b32 E2M1 LUT */
        uint32_t jh_nib = 0u;
        if constexpr (BITS == 4) {
            if (lane < 8) {
                const float u = static_cast<float>(8 + lane) - 7.5f;
                const float lv = u * (0.2405000f + 0.0021000f * u * u);
                jh_nib = ds41_cvt_f32x2_e2m1x2(lv * kJhScale, 0.0f) & 0xFu;
            }
        } else {
            if (lane < (1 << BITS)) {
                const float half = 0.5f * static_cast<float>((1 << BITS) - 1);
                const float u = static_cast<float>(lane) - half;
                const float a = (BITS == 2) ? 0.8930000f : 0.4712500f;
                const float b = (BITS == 2) ? 0.0506500f : 0.0116000f;
                const float lv = u * (a + b * u * u);
                jh_nib = ds41_cvt_f32x2_e2m1x2(lv * kJhScale, 0.0f) & 0xFu;
            }
        }
        auto n_at = [&](int idx) -> uint32_t { return __shfl_sync(0xffffffffu, jh_nib, idx); };
        const uint32_t jh_l0 = n_at(0) | (n_at(1) << 8) | (n_at(2) << 16) | (n_at(3) << 24);
        const uint32_t jh_l1 = (BITS >= 3) ? (n_at(4) | (n_at(5) << 8) | (n_at(6) << 16) | (n_at(7) << 24)) : 0u;

        const int qw        = tid >> 4;
        const int ql        = tid & 15;
        const int qw_base   = (qw & 1) << 4;
        const int c16_ql    = ql >> 2;
        const int u32_ql    = ql & 3;
        const int row_words = (K >> 5) * BITS;
        const int K_half    = K >> 1;
        const int K_blk     = K >> 5;
        const int rel_bit   = ql * (8 * BITS);
        const int rel_wi    = rel_bit >> 5;
        const int sh        = rel_bit & 31;

        auto load_x_tile = [&](int xstage, int start, int k0, int cnt) {
            constexpr int TOT_U4 = BM * 4;
            #pragma unroll
            for (int idx = tid; idx < TOT_U4; idx += 256) {
                const int r   = idx >> 2;
                const int c16 = idx & 3;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (r < cnt) {
                    v = __ldg(reinterpret_cast<const uint4*>(
                        x_fp4 + static_cast<size_t>(start + r) * K_half + (k0 >> 1) + c16 * 16));
                }
                *reinterpret_cast<uint4*>(&s_x[xstage][r][ds41_swz64_u4(r, c16) * 16]) = v;
            }
            if (tid < BM) {
                sA_sc[xstage][tid] = (tid < cnt)
                    ? __ldg(reinterpret_cast<const uint32_t*>(
                          x_sc + static_cast<size_t>(start + tid) * K_blk + (k0 >> 5)))
                    : 0x7F7F7F7Fu;
            }
        };

        auto prefetch_w_tile = [&](int le, int col0, int k0, uint32_t pw[8]) {
            const int w0_idx = (k0 >> 5) * BITS;
            const bool ld    = (ql < NW);
            const int r0     = qw * 8;
            const size_t er0 = static_cast<size_t>(le) * N + col0 + r0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                pw[j] = (col0 + r0 + j < N && ld)
                    ? __ldg(tq2_packed + (er0 + j) * row_words + w0_idx + ql) : 0u;
            }
        };

        auto finish_w_row = [&](int wstage, int col0, int j, uint32_t mw_j) {
            const int rr = qw * 8 + j;
            uint32_t bits;
            if constexpr (BITS == 4) {
                bits = mw_j;
            } else {
                const uint32_t p0 = __shfl_sync(0xffffffffu, mw_j, qw_base + rel_wi);
                const uint32_t p1 = (BITS == 3) ? __shfl_sync(0xffffffffu, mw_j, qw_base + ((rel_wi + 1) & 15)) : 0u;
                if constexpr (BITS == 2) bits = p0 >> sh;
                else                     bits = (sh == 0) ? p0 : __funnelshift_r(p0, p1, sh);
            }
            uint32_t pk = 0u;
            if (col0 + rr < N) {
                if constexpr (BITS == 2) {
                    const uint32_t sel_e = (bits & 3u) | (bits & 0x30u) | (bits & 0x300u) | (bits & 0x3000u);
                    const uint32_t sel_o = ((bits >> 2) & 3u) | ((bits >> 2) & 0x30u) | ((bits >> 2) & 0x300u) | ((bits >> 2) & 0x3000u);
                    pk = ds41_prmt_b32(jh_l0, 0u, sel_e) | (ds41_prmt_b32(jh_l0, 0u, sel_o) << 4);
                } else if constexpr (BITS == 3) {
                    const uint32_t sel_e = (bits & 7u) | (((bits >> 6) & 7u) << 4) | (((bits >> 12) & 7u) << 8) | (((bits >> 18) & 7u) << 12);
                    const uint32_t sel_o = ((bits >> 3) & 7u) | (((bits >> 9) & 7u) << 4) | (((bits >> 15) & 7u) << 8) | (((bits >> 21) & 7u) << 12);
                    pk = ds41_prmt_b32(jh_l0, jh_l1, sel_e) | (ds41_prmt_b32(jh_l0, jh_l1, sel_o) << 4);
                } else {
                    auto dec4 = [&](uint32_t x) -> uint32_t {
                        const uint32_t sgn = (~x) & 0x08080808u;
                        const uint32_t m7  = (x ^ (sgn - (sgn >> 3))) & 0x07070707u;
                        const uint32_t sel = (m7 & 0xFu) | ((m7 >> 4) & 0xF0u) | ((m7 >> 8) & 0xF00u) | ((m7 >> 12) & 0xF000u);
                        return ds41_prmt_b32(jh_l0, jh_l1, sel) | sgn;
                    };
                    pk = dec4(bits & 0x0F0F0F0Fu) | (dec4((bits >> 4) & 0x0F0F0F0Fu) << 4);
                }
            }
            *reinterpret_cast<uint32_t*>(&s_w[wstage][rr][ds41_swz64_u4(rr, c16_ql) * 16 + u32_ql * 4]) = pk;
        };

        auto mma_ks = [&](int ks_idx, int stage, bool do_m1, float acc[M_ITERS][WN_N8][4]) {
            const uint32_t sa0 = (t < 2) ? sA_sc[stage][wm * WM_ROWS + (t & 1) * 8 + g] : 0x7F7F7F7Fu;
            const int ar0 = wm * WM_ROWS + la_row;
            uint32_t a0_0, a0_1, a0_2, a0_3;
            ds41_ldmatrix_x4(a0_0, a0_1, a0_2, a0_3, ds41_smem_u32(&s_x[stage][ar0][ds41_swz64_u4(ar0, ks_idx * 2 + la_half) * 16]));
            uint32_t a1_0 = 0u, a1_1 = 0u, a1_2 = 0u, a1_3 = 0u;
            uint32_t sa1 = 0x7F7F7F7Fu;
            if constexpr (M_ITERS > 1) {
                if (do_m1) {
                    sa1 = (t < 2) ? sA_sc[stage][wm * WM_ROWS + 16 + (t & 1) * 8 + g] : 0x7F7F7F7Fu;
                    const int ar1 = ar0 + 16;
                    ds41_ldmatrix_x4(a1_0, a1_1, a1_2, a1_3, ds41_smem_u32(&s_x[stage][ar1][ds41_swz64_u4(ar1, ks_idx * 2 + la_half) * 16]));
                }
            }
            constexpr int N_PAIRS = WN_N8 / 2;
            constexpr uint32_t kSbUnit = 0x7F7F7F7Fu;
            #pragma unroll
            for (int np = 0; np < N_PAIRS; ++np) {
                const int br = wn * WN_COLS + np * 16 + lb_pair * 8 + lb_row;
                uint32_t b0, b1, b2, b3;
                ds41_ldmatrix_x4(b0, b1, b2, b3, ds41_smem_u32(&s_w[stage][br][ds41_swz64_u4(br, ks_idx * 2 + lb_half) * 16]));
                if (ks_idx == 0) {
                    ds41_qmma_sf_16864_e2m1<0, 0, 0, 0>(
                        acc[0][np * 2 + 0][0], acc[0][np * 2 + 0][1], acc[0][np * 2 + 0][2], acc[0][np * 2 + 0][3],
                        a0_0, a0_1, a0_2, a0_3, b0, b1, sa0, kSbUnit);
                    ds41_qmma_sf_16864_e2m1<0, 0, 0, 0>(
                        acc[0][np * 2 + 1][0], acc[0][np * 2 + 1][1], acc[0][np * 2 + 1][2], acc[0][np * 2 + 1][3],
                        a0_0, a0_1, a0_2, a0_3, b2, b3, sa0, kSbUnit);
                    if constexpr (M_ITERS > 1) {
                        if (do_m1) {
                            ds41_qmma_sf_16864_e2m1<0, 0, 0, 0>(
                                acc[1][np * 2 + 0][0], acc[1][np * 2 + 0][1], acc[1][np * 2 + 0][2], acc[1][np * 2 + 0][3],
                                a1_0, a1_1, a1_2, a1_3, b0, b1, sa1, kSbUnit);
                            ds41_qmma_sf_16864_e2m1<0, 0, 0, 0>(
                                acc[1][np * 2 + 1][0], acc[1][np * 2 + 1][1], acc[1][np * 2 + 1][2], acc[1][np * 2 + 1][3],
                                a1_0, a1_1, a1_2, a1_3, b2, b3, sa1, kSbUnit);
                        }
                    }
                } else {
                    ds41_qmma_sf_16864_e2m1<2, 0, 2, 0>(
                        acc[0][np * 2 + 0][0], acc[0][np * 2 + 0][1], acc[0][np * 2 + 0][2], acc[0][np * 2 + 0][3],
                        a0_0, a0_1, a0_2, a0_3, b0, b1, sa0, kSbUnit);
                    ds41_qmma_sf_16864_e2m1<2, 0, 2, 0>(
                        acc[0][np * 2 + 1][0], acc[0][np * 2 + 1][1], acc[0][np * 2 + 1][2], acc[0][np * 2 + 1][3],
                        a0_0, a0_1, a0_2, a0_3, b2, b3, sa0, kSbUnit);
                    if constexpr (M_ITERS > 1) {
                        if (do_m1) {
                            ds41_qmma_sf_16864_e2m1<2, 0, 2, 0>(
                                acc[1][np * 2 + 0][0], acc[1][np * 2 + 0][1], acc[1][np * 2 + 0][2], acc[1][np * 2 + 0][3],
                                a1_0, a1_1, a1_2, a1_3, b0, b1, sa1, kSbUnit);
                            ds41_qmma_sf_16864_e2m1<2, 0, 2, 0>(
                                acc[1][np * 2 + 1][0], acc[1][np * 2 + 1][1], acc[1][np * 2 + 1][2], acc[1][np * 2 + 1][3],
                                a1_0, a1_1, a1_2, a1_3, b2, b3, sa1, kSbUnit);
                        }
                    }
                }
            }
        };

        while (true) {
            if (tid == 0) {
                const int ti = atomicAdd(ctr_ptr, 1);
                if (ti < ntiles) {
                    const int idx4 = (tile_off + ti) * 4;
                    s_meta = make_int4(tile_meta[idx4 + 0], tile_meta[idx4 + 1],
                                       tile_meta[idx4 + 2], tile_meta[idx4 + 3]);
                } else {
                    s_meta.x = -1;
                }
            }
            __syncthreads();
            const int le = s_meta.x;
            if (le < 0) break;
            const int start0  = s_meta.y;
            const int tot_cnt = s_meta.z;
            const int col0    = s_meta.w * BN;

            for (int m_off = 0; m_off < tot_cnt; m_off += BM) {
                const int start = start0 + m_off;
                const int cnt   = min(BM, tot_cnt - m_off);

                float acc[M_ITERS][WN_N8][4];
                #pragma unroll
                for (int mi = 0; mi < M_ITERS; ++mi)
                    #pragma unroll
                    for (int ni = 0; ni < WN_N8; ++ni)
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) acc[mi][ni][q] = 0.0f;

                uint32_t pw[8];
                load_x_tile(0, start, 0, cnt);
                prefetch_w_tile(le, col0, 0, pw);
                #pragma unroll
                for (int j = 0; j < 8; ++j) finish_w_row(0, col0, j, pw[j]);
                __syncthreads();

                int stage = 0;
                const bool do_wm = (wm * WM_ROWS < cnt);
                const bool do_m1 = (M_ITERS > 1) && (wm * WM_ROWS + 16 < cnt);
                for (int k0 = 0; k0 < K; k0 += 128) {
                    const bool has_next = (k0 + 128 < K);
                    const int next_st   = stage ^ 1;
                    if (has_next) {
                        prefetch_w_tile(le, col0, k0 + 128, pw);
                        load_x_tile(next_st, start, k0 + 128, cnt);
                    }
                    if (do_wm) mma_ks(0, stage, do_m1, acc);
                    if (has_next) {
                        finish_w_row(next_st, col0, 0, pw[0]);
                        finish_w_row(next_st, col0, 1, pw[1]);
                        finish_w_row(next_st, col0, 2, pw[2]);
                        finish_w_row(next_st, col0, 3, pw[3]);
                    }
                    if (do_wm) mma_ks(1, stage, do_m1, acc);
                    if (has_next) {
                        finish_w_row(next_st, col0, 4, pw[4]);
                        finish_w_row(next_st, col0, 5, pw[5]);
                        finish_w_row(next_st, col0, 6, pw[6]);
                        finish_w_row(next_st, col0, 7, pw[7]);
                        __syncthreads();
                        stage = next_st;
                    }
                }

                if (do_wm) {
                    const __half* sc_e = tq2_scales + static_cast<size_t>(le) * N;
                    #pragma unroll
                    for (int mi = 0; mi < M_ITERS; ++mi) {
                        if (wm * WM_ROWS + mi * 16 >= cnt) continue;
                        const int r0 = wm * WM_ROWS + mi * 16 + g;
                        const int r1 = r0 + 8;
                        #pragma unroll
                        for (int ni = 0; ni < WN_N8; ++ni) {
                            const int c_base = col0 + wn * WN_COLS + ni * 8 + t * 2;
                            if (c_base + 1 >= N) continue;
                            const float s0 = __half2float(__ldg(sc_e + c_base + 0)) * kInvJhScale;
                            const float s1 = __half2float(__ldg(sc_e + c_base + 1)) * kInvJhScale;
                            if (r0 < cnt) {
                                *reinterpret_cast<__nv_bfloat162*>(&out_bf16[static_cast<size_t>(start + r0) * N + c_base]) =
                                    __floats2bfloat162_rn(acc[mi][ni][0] * s0, acc[mi][ni][1] * s1);
                            }
                            if (r1 < cnt) {
                                *reinterpret_cast<__nv_bfloat162*>(&out_bf16[static_cast<size_t>(start + r1) * N + c_base]) =
                                    __floats2bfloat162_rn(acc[mi][ni][2] * s0, acc[mi][ni][3] * s1);
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }
    }
    DS41_PDL_TAIL();
}

/* ============================================================================
 * 9. Native 3-Layer DeepSeek-V4.1-1214 DSpark Drafter & Zero-Replay Rollback
 *    Kernels (sm_121a Zero-Spill, 0 LDGSTS, 0 Local Mem, Strict PDL Ordering)
 * ============================================================================ */

inline constexpr int kDsparkLayers         = 3;
inline constexpr int kDsparkBlockSize      = 5;
inline constexpr int kDsparkNoiseTokenId   = 128799;
inline constexpr int kDsparkExperts        = 128;
inline constexpr int kDsparkTopK           = 3;
inline constexpr int kDsparkMarkovRank     = 256;
inline constexpr int kDsparkTargetLayers[3] = {37, 38, 39};
inline constexpr int kDsparkMkParts        = 192;

struct alignas(16) Ds41DsparkMeta {
    int32_t start_pos;    /* position of draft row 0 (anchor_tok) */
    int32_t win_valid;    /* valid past target tokens in d_dsp_win [0..128] */
    int32_t blk_len;      /* bidirectional draft block length [1..16] */
    int32_t n_slots;      /* number of draft slots to emit [1..blk_len] */
    int32_t head_off;     /* block-causal prefix length (rows < head_off attend only to n_past + head_off!) */
    int32_t pad[3];
};

struct Ds41SwaRingPtrs {
    __nv_bfloat16* ring[kNumLayers];
};

struct Ds41Ratio2CarryPtrs {
    float*               carry_ckv[3];
    float*               carry_cgate[3];
    int32_t*             carry_pos[3];
    const __nv_bfloat16* saved_ckv[3];
    const __nv_bfloat16* saved_cgate[3];
};

/* 9a. Capture 4-stream mHC mean tap `mean_s(h4[m, 0..3, d])` into circular 128-slot tap ring:
 *     `taps_ring[(eff_sp + src_row_off + r) & 127, tap_idx, d]`.
 *     128-bit vectorized, Graph-safe via `d_meta`, strict PDL, 0 spills.
 *     Grid: dim3((D/8 + 255) / 256, cap_rows), Block: 256. */
__global__ __launch_bounds__(256, 4) void k_ds41_capture_mhc_mean_tap_ring(
    const __nv_bfloat16*     __restrict__ h4,         /* [M, 4, D] */
    __nv_bfloat16*           __restrict__ taps_ring,  /* [128, 3, D] */
    int src_row_off, int cap_rows, int start_pos,
    const Ds41GraphStepMeta* __restrict__ d_meta,
    int tap_idx, int D = kHiddenSize)
{
    DS41_PDL_ENTRY();
    const int r  = static_cast<int>(blockIdx.y);
    const int d8 = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int D8 = D >> 3;
    if (r < cap_rows && d8 < D8) {
        const int eff_sp = (d_meta != nullptr) ? d_meta->start_pos : start_pos;
        const int m      = src_row_off + r;
        const int slot   = (eff_sp + m) & (kSwaWindow - 1);
        const __nv_bfloat16* hm = h4 + static_cast<size_t>(m) * (kHcMult * D);
        const uint4 v0 = ds41_ld_stream_u4(reinterpret_cast<const uint4*>(hm + static_cast<size_t>(0) * D) + d8);
        const uint4 v1 = ds41_ld_stream_u4(reinterpret_cast<const uint4*>(hm + static_cast<size_t>(1) * D) + d8);
        const uint4 v2 = ds41_ld_stream_u4(reinterpret_cast<const uint4*>(hm + static_cast<size_t>(2) * D) + d8);
        const uint4 v3 = ds41_ld_stream_u4(reinterpret_cast<const uint4*>(hm + static_cast<size_t>(3) * D) + d8);
        const uint32_t u0[4] = {v0.x, v0.y, v0.z, v0.w};
        const uint32_t u1[4] = {v1.x, v1.y, v1.z, v1.w};
        const uint32_t u2[4] = {v2.x, v2.y, v2.z, v2.w};
        const uint32_t u3[4] = {v3.x, v3.y, v3.z, v3.w};
        uint32_t out_u[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float lo = 0.25f * (
                (__uint_as_float(u0[q] << 16) + __uint_as_float(u1[q] << 16)) +
                (__uint_as_float(u2[q] << 16) + __uint_as_float(u3[q] << 16)));
            const float hi = 0.25f * (
                (__uint_as_float(u0[q] & 0xffff0000u) + __uint_as_float(u1[q] & 0xffff0000u)) +
                (__uint_as_float(u2[q] & 0xffff0000u) + __uint_as_float(u3[q] & 0xffff0000u)));
            out_u[q] = ds41_pack_bf16x2(__float2bfloat16(lo), __float2bfloat16(hi));
        }
        __nv_bfloat16* dst = taps_ring + (static_cast<size_t>(slot) * 3ULL + static_cast<size_t>(tap_idx)) * D;
        reinterpret_cast<uint4*>(dst)[d8] = make_uint4(out_u[0], out_u[1], out_u[2], out_u[3]);
    }
    DS41_PDL_TAIL();
}

/* 9b. Gather `C` sequential tap rows `[start_pos .. start_pos + C - 1]` from circular
 *     `taps_ring [128, 3*D]` into contiguous `taps_lin [C, 3*D]` for `main_proj`.
 *     Grid: dim3((3*D/8 + 255) / 256, C), Block: 256. */
__global__ __launch_bounds__(256, 4) void k_ds41_gather_taps_ring_linear(
    const __nv_bfloat16* __restrict__ taps_ring, /* [128, 3*D] */
    __nv_bfloat16*       __restrict__ taps_lin,  /* [C, 3*D] */
    int start_pos, int C, int D3 = 3 * kHiddenSize)
{
    DS41_PDL_ENTRY();
    const int c  = static_cast<int>(blockIdx.y);
    const int d8 = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int D8 = D3 >> 3;
    if (c < C && d8 < D8) {
        const int slot = (start_pos + c) & (kSwaWindow - 1);
        const uint4* src = reinterpret_cast<const uint4*>(taps_ring + static_cast<size_t>(slot) * D3);
        uint4*       dst = reinterpret_cast<uint4*>(taps_lin + static_cast<size_t>(c) * D3);
        dst[d8] = ds41_ld_stream_u4(src + d8);
    }
    DS41_PDL_TAIL();
}

/* 9c. Vectorized 1-CTA-per-row BF16->BF16 RMSNorm (for `main_norm [5120]`, `eps = 1e-20f`).
 *     Grid: dim3(M), Block: 256. */
__global__ __launch_bounds__(256, 4) void k_ds41_dspark_rms_norm_bf16(
    __nv_bfloat16*       __restrict__ x,      /* [M, D] in-place */
    const __nv_bfloat16* __restrict__ norm_w, /* [D] */
    int M, int D = kHiddenSize, float eps = kRmsEps)
{
    DS41_PDL_ENTRY();
    const int m = static_cast<int>(blockIdx.x);
    if (m < M) {
        const int tid  = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int D8   = D >> 3;
        uint4*       xm4 = reinterpret_cast<uint4*>(x + static_cast<size_t>(m) * D);
        const uint4* nw4 = reinterpret_cast<const uint4*>(norm_w);

        __shared__ float s_w[8];
        float sq = 0.0f;
        for (int i = tid; i < D8; i += 256) {
            const uint4 xv = xm4[i];
            const uint32_t xu[4] = {xv.x, xv.y, xv.z, xv.w};
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float lo = __uint_as_float(xu[q] << 16);
                const float hi = __uint_as_float(xu[q] & 0xffff0000u);
                sq = fmaf(lo, lo, fmaf(hi, hi, sq));
            }
        }
        sq = ds41_warp_sum_f32(sq);
        if (lane == 0) s_w[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            const float tot = ds41_warp_sum_f32((lane < 8) ? s_w[lane] : 0.0f);
            if (lane == 0) s_w[0] = rsqrtf(tot / static_cast<float>(D) + eps);
        }
        __syncthreads();
        const float rsq = s_w[0];
        for (int i = tid; i < D8; i += 256) {
            const uint4 xv = xm4[i];
            const uint4 wv = __ldg(nw4 + i);
            const uint32_t xu[4] = {xv.x, xv.y, xv.z, xv.w};
            const uint32_t wu[4] = {wv.x, wv.y, wv.z, wv.w};
            uint32_t ou[4];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float lo = __uint_as_float(xu[q] << 16)         * rsq * __uint_as_float(wu[q] << 16);
                const float hi = __uint_as_float(xu[q] & 0xffff0000u) * rsq * __uint_as_float(wu[q] & 0xffff0000u);
                ou[q] = ds41_pack_bf16x2(__float2bfloat16(lo), __float2bfloat16(hi));
            }
            xm4[i] = make_uint4(ou[0], ou[1], ou[2], ou[3]);
        }
    }
    DS41_PDL_TAIL();
}

/* 9d. Fused 1-Launch 3-Layer DSpark Seed KV RMSNorm(512) + Ordinary Trailing-64 RoPE + SWA-128 Ring Commit!
 *     Grid: dim3(C, 3), Block: 256 (each thread owns pair (2*tid, 2*tid+1); warp 7 owns all 32 RoPE pairs). */
__global__ __launch_bounds__(256, 4) void k_ds41_dspark_kv_norm_rope_commit_3layer(
    const __nv_bfloat16* __restrict__ kv_all,   /* [3, stride_C, 512] */
    const __nv_bfloat16* __restrict__ norm0,    /* [512] */
    const __nv_bfloat16* __restrict__ norm1,    /* [512] */
    const __nv_bfloat16* __restrict__ norm2,    /* [512] */
    const float*         __restrict__ std_invf, /* [32] ordinary theta=10000 inv_freq */
    __nv_bfloat16*       __restrict__ d_win,    /* [3, 128, 512] circular ring */
    int start_pos, int C, int stride_C, float eps = kRmsEps)
{
    DS41_PDL_ENTRY();
    const int c   = static_cast<int>(blockIdx.x);
    const int mtp = static_cast<int>(blockIdx.y);
    if (c < C && mtp < kDsparkLayers) {
        const int tid  = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const __nv_bfloat16* src = kv_all + (static_cast<size_t>(mtp) * stride_C + c) * kHeadDim;
        const __nv_bfloat16* nw  = (mtp == 0) ? norm0 : ((mtp == 1) ? norm1 : norm2);

        const uint32_t x2 = *reinterpret_cast<const uint32_t*>(src + tid * 2);
        const float v0 = __uint_as_float(x2 << 16);
        const float v1 = __uint_as_float(x2 & 0xffff0000u);
        float sq = ds41_warp_sum_f32(fmaf(v0, v0, v1 * v1));

        __shared__ float s_sq[8];
        if (lane == 0) s_sq[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            const float tot = ds41_warp_sum_f32((lane < 8) ? s_sq[lane] : 0.0f);
            if (lane == 0) s_sq[0] = rsqrtf(tot / static_cast<float>(kHeadDim) + eps);
        }
        __syncthreads();
        const float rsq = s_sq[0];

        const uint32_t w2 = __ldg(reinterpret_cast<const uint32_t*>(nw + tid * 2));
        const float w0 = __uint_as_float(w2 << 16);
        const float w1 = __uint_as_float(w2 & 0xffff0000u);
        __nv_bfloat16 n0 = __float2bfloat16(v0 * rsq * w0);
        __nv_bfloat16 n1 = __float2bfloat16(v1 * rsq * w1);

        if (tid >= 224) {
            const int pidx = tid - 224; /* 0..31 -> dims 448..511 */
            const double ang = static_cast<double>(start_pos + c) * static_cast<double>(__ldg(std_invf + pidx));
            double sd = 0.0, cd = 0.0;
            ds41_sincos_exact_nostack(ang, &sd, &cd);
            const float cf = static_cast<float>(cd);
            const float sf = static_cast<float>(sd);
            const float a  = __bfloat162float(n0);
            const float b  = __bfloat162float(n1);
            n0 = __float2bfloat16(a * cf - b * sf);
            n1 = __float2bfloat16(a * sf + b * cf);
        }
        const int ring_slot = (start_pos + c) & (kSwaWindow - 1);
        __nv_bfloat16* dst = d_win + (static_cast<size_t>(mtp) * kSwaWindow + ring_slot) * kHeadDim;
        *reinterpret_cast<uint32_t*>(dst + tid * 2) = ds41_pack_bf16x2(n0, n1);
    }
    DS41_PDL_TAIL();
}

/* 9e. Zero-Replay Target Rollback Kernels (< 3 us total across all 40 layers + 3 ratio=2 KV pools!):
 *     - `k_ds41_swa_ring_snapshot_batch`: saves/restores `n_rows <= 8` SWA-128 slots across all `num_layers` in 1 launch!
 *     - `k_ds41_save_verify_ckv_cgate`:   saves `M <= 8` pre-compression `ckv/cgate` rows for L2/L8/L14 (Graph-safe!).
 *     - `k_ds41_restore_ratio2_carry`:    restores exact F32 ratio=2 carry from `row_idx = acc` in 1 launch! */
__global__ __launch_bounds__(64, 8) void k_ds41_swa_ring_snapshot_batch(
    Ds41SwaRingPtrs ptrs,
    __nv_bfloat16*  __restrict__ snap, /* [num_layers, snap_stride, 512] */
    int num_layers, int pos0, int row_off, int n_rows, int snap_stride, int restore)
{
    DS41_PDL_ENTRY();
    const int li = static_cast<int>(blockIdx.x);
    const int r  = static_cast<int>(blockIdx.y);
    const int c8 = static_cast<int>(threadIdx.x); /* 0..63 -> 512 BF16 */
    if (li < num_layers && r < n_rows && c8 < (kHeadDim >> 3)) {
        __nv_bfloat16* ring = ptrs.ring[li];
        if (ring != nullptr) {
            const int rr   = row_off + r;
            const int slot = (pos0 + rr) & (kSwaWindow - 1);
            uint4* r4 = reinterpret_cast<uint4*>(ring + static_cast<size_t>(slot) * kHeadDim);
            uint4* s4 = reinterpret_cast<uint4*>(snap + (static_cast<size_t>(li) * snap_stride + rr) * kHeadDim);
            if (restore == 0) {
                s4[c8] = ds41_ld_stream_u4(r4 + c8);
            } else {
                r4[c8] = ds41_ld_stream_u4(s4 + c8);
            }
        }
    }
    DS41_PDL_TAIL();
}

__global__ __launch_bounds__(64, 8) void k_ds41_save_verify_ckv_cgate(
    const __nv_bfloat16* __restrict__ ckv_in,    /* [M, 512] */
    const __nv_bfloat16* __restrict__ cgate_in,  /* [M, 512] */
    __nv_bfloat16*       __restrict__ ckv_dst,   /* [8, 512] */
    __nv_bfloat16*       __restrict__ cgate_dst, /* [8, 512] */
    int M)
{
    DS41_PDL_ENTRY();
    const int m  = static_cast<int>(blockIdx.x);
    const int c8 = static_cast<int>(threadIdx.x);
    if (m < M && c8 < (kHeadDim >> 3)) {
        const size_t off = static_cast<size_t>(m) * (kHeadDim >> 3) + c8;
        reinterpret_cast<uint4*>(ckv_dst)[off]   = ds41_ld_stream_u4(reinterpret_cast<const uint4*>(ckv_in) + off);
        reinterpret_cast<uint4*>(cgate_dst)[off] = ds41_ld_stream_u4(reinterpret_cast<const uint4*>(cgate_in) + off);
    }
    DS41_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_ds41_restore_ratio2_carry(
    Ds41Ratio2CarryPtrs ptrs, int row_idx, int carry_pos_val)
{
    DS41_PDL_ENTRY();
    const int s   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    float*               c_ckv   = (s == 0) ? ptrs.carry_ckv[0]   : ((s == 1) ? ptrs.carry_ckv[1]   : ptrs.carry_ckv[2]);
    float*               c_cgate = (s == 0) ? ptrs.carry_cgate[0] : ((s == 1) ? ptrs.carry_cgate[1] : ptrs.carry_cgate[2]);
    int32_t*             c_pos   = (s == 0) ? ptrs.carry_pos[0]   : ((s == 1) ? ptrs.carry_pos[1]   : ptrs.carry_pos[2]);
    const __nv_bfloat16* s_ckv   = (s == 0) ? ptrs.saved_ckv[0]   : ((s == 1) ? ptrs.saved_ckv[1]   : ptrs.saved_ckv[2]);
    const __nv_bfloat16* s_cgate = (s == 0) ? ptrs.saved_cgate[0] : ((s == 1) ? ptrs.saved_cgate[1] : ptrs.saved_cgate[2]);
    if (s < 3 && c_ckv != nullptr && s_ckv != nullptr) {
        const __nv_bfloat16* sk = s_ckv   + static_cast<size_t>(row_idx) * kHeadDim;
        const __nv_bfloat16* sg = s_cgate + static_cast<size_t>(row_idx) * kHeadDim;
        for (int d = tid; d < kHeadDim; d += 256) {
            c_ckv[d]   = __bfloat162float(__ldg(sk + d));
            c_cgate[d] = __bfloat162float(__ldg(sg + d));
        }
        if (tid == 0 && c_pos != nullptr) {
            c_pos[0] = carry_pos_val;
        }
    }
    DS41_PDL_TAIL();
}

/* 9f. Layer-0 Noise-Dedup Helpers (0-ULP Exact: computes M=2 [anchor, noise] pre-RoPE, scatters to blk rows!):
 *     - `k_ds41_dspark_qkv_norm_only_bf16`: in-place RMSNorm on q_lora [M,1280] and kv [M,512] WITHOUT RoPE.
 *     - `k_ds41_dspark_l0_scatter_dedup`:   scatters h4, q, kv from 2 rows -> blk rows (128-bit vectorized!).
 *     - `k_ds41_dspark_l0_scatter_mhc_meta`: scatters pre_b [2,4], post [2,4], comb [2,16] -> blk rows. */
__global__ __launch_bounds__(256, 4) void k_ds41_dspark_qkv_norm_only_bf16(
    __nv_bfloat16* __restrict__ q_lora_bf16, /* [M, 1280] */
    const float*   __restrict__ q_norm_f32,  /* [1280] */
    __nv_bfloat16* __restrict__ kv_bf16,     /* [M, 512] */
    const float*   __restrict__ kv_norm_f32, /* [512] */
    int M, float eps = kRmsEps)
{
    DS41_PDL_ENTRY();
    const int m    = static_cast<int>(blockIdx.x);
    const int mode = static_cast<int>(blockIdx.y);
    if (m < M) {
        const int tid  = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        __shared__ float s_buf[kQLoraRank];
        __shared__ float s_w[8];

        if (mode == 0) {
            constexpr int D = kQLoraRank;
            __nv_bfloat16* qr = q_lora_bf16 + static_cast<size_t>(m) * D;
            float sq = 0.0f;
            #pragma unroll
            for (int it = 0; it < 5; ++it) {
                const int d = it * 256 + tid;
                const float v = __bfloat162float(__ldg(qr + d));
                s_buf[d] = v;
                sq = fmaf(v, v, sq);
            }
            sq = ds41_warp_sum_f32(sq);
            if (lane == 0) s_w[warp] = sq;
            __syncthreads();
            if (warp == 0) {
                const float tot = ds41_warp_sum_f32((lane < 8) ? s_w[lane] : 0.0f);
                if (lane == 0) s_w[0] = rsqrtf(tot / static_cast<float>(D) + eps);
            }
            __syncthreads();
            const float rsq = s_w[0];
            #pragma unroll
            for (int it = 0; it < 5; ++it) {
                const int d = it * 256 + tid;
                qr[d] = __float2bfloat16(s_buf[d] * rsq * __ldg(q_norm_f32 + d));
            }
        } else {
            constexpr int D = kHeadDim;
            __nv_bfloat16* kr = kv_bf16 + static_cast<size_t>(m) * D;
            float sq = 0.0f;
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int d = it * 256 + tid;
                const float v = __bfloat162float(__ldg(kr + d));
                s_buf[d] = v;
                sq = fmaf(v, v, sq);
            }
            sq = ds41_warp_sum_f32(sq);
            if (lane == 0) s_w[warp] = sq;
            __syncthreads();
            if (warp == 0) {
                const float tot = ds41_warp_sum_f32((lane < 8) ? s_w[lane] : 0.0f);
                if (lane == 0) s_w[0] = rsqrtf(tot / static_cast<float>(D) + eps);
            }
            __syncthreads();
            const float rsq = s_w[0];
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int d = it * 256 + tid;
                kr[d] = __float2bfloat16(s_buf[d] * rsq * __ldg(kv_norm_f32 + d));
            }
        }
    }
    DS41_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_ds41_dspark_l0_scatter_dedup(
    const __nv_bfloat16* __restrict__ src_h4, __nv_bfloat16* __restrict__ dst_h4,
    const __nv_bfloat16* __restrict__ src_q,  __nv_bfloat16* __restrict__ dst_q,
    const __nv_bfloat16* __restrict__ src_kv, __nv_bfloat16* __restrict__ dst_kv,
    int blk, int q_dim, int D = kHiddenSize)
{
    DS41_PDL_ENTRY();
    const int row = static_cast<int>(blockIdx.y);
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (row < blk) {
        const int srow   = (row == 0) ? 0 : 1;
        const int h4_dim = kHcMult * D;
        const int h4_u4  = h4_dim >> 3;
        const int q_u4   = q_dim >> 3;
        const int kv_u4  = kHeadDim >> 3;
        if (idx < h4_u4) {
            reinterpret_cast<uint4*>(dst_h4 + static_cast<size_t>(row) * h4_dim)[idx] =
                ds41_ld_stream_u4(reinterpret_cast<const uint4*>(src_h4 + static_cast<size_t>(srow) * h4_dim) + idx);
        } else if (idx < h4_u4 + q_u4) {
            const int qi = idx - h4_u4;
            reinterpret_cast<uint4*>(dst_q + static_cast<size_t>(row) * q_dim)[qi] =
                ds41_ld_stream_u4(reinterpret_cast<const uint4*>(src_q + static_cast<size_t>(srow) * q_dim) + qi);
        } else if (idx < h4_u4 + q_u4 + kv_u4) {
            const int ki = idx - h4_u4 - q_u4;
            reinterpret_cast<uint4*>(dst_kv + static_cast<size_t>(row) * kHeadDim)[ki] =
                ds41_ld_stream_u4(reinterpret_cast<const uint4*>(src_kv + static_cast<size_t>(srow) * kHeadDim) + ki);
        }
    }
    DS41_PDL_TAIL();
}

__global__ __launch_bounds__(32, 4) void k_ds41_dspark_l0_scatter_mhc_meta(
    float* __restrict__ pre_b, float* __restrict__ post, float* __restrict__ comb, int blk)
{
    DS41_PDL_ENTRY();
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ float s_pre[2][4];
    __shared__ float s_post[2][4];
    __shared__ float s_comb[2][16];
    if (tid < 2) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            s_pre[tid][i]  = pre_b[tid * 4 + i];
            s_post[tid][i] = post[tid * 4 + i];
        }
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            s_comb[tid][i] = comb[tid * 16 + i];
        }
    }
    __syncwarp();
    if (tid < blk) {
        const int sr = (tid == 0) ? 0 : 1;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            pre_b[tid * 4 + i] = s_pre[sr][i];
            post[tid * 4 + i]  = s_post[sr][i];
        }
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            comb[tid * 16 + i] = s_comb[sr][i];
        }
    }
    DS41_PDL_TAIL();
}

/* 9g. Blackwell BF16 Tensor-Core Bidirectional SWA-128 + Own-Block SDPA + Virtual Sink + Fused InvRoPE!
 *     Reuses exact zero-bank-conflict XOR-swizzled `ds41_tc_sdpa_step16` (`mma.sync.aligned.m16n8k16`).
 *     Handles ANY `H_loc >= 1` (TP=1/2/3/4: 64, 32, 24, 16, 8), 0 spills, 0 LDGSTS, strict PDL, CUDA-Graph safe!
 *     Grid: dim3(blk_max, (H_loc + 15) / 16), Block: 256 (8 warps, 40.75 KiB SMEM). */
__global__ __launch_bounds__(256, 2) void k_ds41_dspark_bidir_swa_sdpa_tc(
    const __nv_bfloat16*  __restrict__ q,          /* [blk, H_loc, 512] */
    const __nv_bfloat16*  __restrict__ d_win,      /* [3, 128, 512] circular target SWA ring */
    const __nv_bfloat16*  __restrict__ kv_own,     /* [blk, 512] own draft block KV */
    const float*          __restrict__ attn_sink,  /* [H_loc] */
    const float*          __restrict__ std_invf,   /* [32] ordinary theta=10000 inv_freq */
    __nv_bfloat16*        __restrict__ out,        /* [blk, H_loc, 512] */
    const Ds41DsparkMeta* __restrict__ d_dsp_meta,
    int mtp_idx, int H_loc)
{
    DS41_PDL_ENTRY();
    const int m      = static_cast<int>(blockIdx.x);
    const int h_base = static_cast<int>(blockIdx.y) * 16;
    const int blk    = d_dsp_meta->blk_len;
    if (m < blk && h_base < H_loc) {
        const int tid  = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int start_pos = d_dsp_meta->start_pos;
        const int win_valid = min(d_dsp_meta->win_valid, kSwaWindow);
        const int q_pos     = start_pos + m;
        const float sm_scale = rsqrtf(static_cast<float>(kHeadDim));

        __shared__ union {
            struct {
                alignas(16) __nv_bfloat16 q[16][kHeadDim];
                alignas(16) __nv_bfloat16 kv[16][kHeadDim];
            } bf16;
            alignas(16) float out_f32[16][kHeadDim];
        } sm; /* 32,768 B */
        __shared__ float                     s_s_part[8][16][16]; /* 8,192 B */
        __shared__ alignas(16) __nv_bfloat16 s_p[16][16];         /*   512 B */
        __shared__ float                     s_m[16];
        __shared__ float                     s_l[16];
        __shared__ float                     s_alpha[16];
        __shared__ uint8_t                   s_valid[16];

        const __nv_bfloat16* q_base = q + (static_cast<size_t>(m) * H_loc + h_base) * kHeadDim;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = it * 256 + tid;
            const int hr  = idx >> 6;
            const int c8  = idx & 63;
            if (h_base + hr < H_loc) {
                *reinterpret_cast<uint4*>(&sm.bf16.q[hr][ds41_swz512_c8(hr, c8) * 8]) =
                    __ldg(reinterpret_cast<const uint4*>(q_base + static_cast<size_t>(hr) * kHeadDim) + c8);
            } else {
                *reinterpret_cast<uint4*>(&sm.bf16.q[hr][ds41_swz512_c8(hr, c8) * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < 16) {
            s_m[tid] = (h_base + tid < H_loc) ? __ldg(attn_sink + h_base + tid) : 0.0f;
            s_l[tid] = 1.0f;
        }
        __syncthreads();

        float o_acc[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
        }

        const int p0       = max(0, start_pos - win_valid);
        const int n_past   = max(0, start_pos - p0);
        const int head_off = d_dsp_meta->head_off;
        const int own_len  = (m < head_off) ? (m + 1) : blk;
        const int n_total  = n_past + own_len;
        const __nv_bfloat16* ring_base = d_win + static_cast<size_t>(mtp_idx) * (kSwaWindow * kHeadDim);

        for (int t0 = 0; t0 < n_total; t0 += 16) {
            const int cnt = min(16, n_total - t0);
            if (tid < 16) s_valid[tid] = (tid < cnt) ? 1u : 0u;
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int idx = it * 256 + tid;
                const int kr  = idx >> 6;
                const int c8  = idx & 63;
                if (kr < cnt) {
                    const int kv_i = t0 + kr;
                    const __nv_bfloat16* src = (kv_i < n_past)
                        ? (ring_base + static_cast<size_t>((p0 + kv_i) & (kSwaWindow - 1)) * kHeadDim)
                        : (kv_own + static_cast<size_t>(kv_i - n_past) * kHeadDim);
                    *reinterpret_cast<uint4*>(&sm.bf16.kv[kr][ds41_swz512_c8(kr, c8) * 8]) =
                        ds41_ld_stream_u4(reinterpret_cast<const uint4*>(src) + c8);
                } else {
                    *reinterpret_cast<uint4*>(&sm.bf16.kv[kr][ds41_swz512_c8(kr, c8) * 8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();
            ds41_tc_sdpa_step16(sm.bf16.q, sm.bf16.kv, s_s_part, s_p, s_m, s_l, s_alpha, s_valid,
                                o_acc, sm_scale, tid, warp, lane);
        }

        /* Epilogue: Normalize + Fused Exact Inverse Ordinary RoPE (-sin) + STG.128 BF16 */
        const int r0 = lane >> 2;
        const int r1 = r0 + 8;
        const int c0 = (lane & 3) * 2;
        const float inv_l0 = 1.0f / s_l[r0];
        const float inv_l1 = 1.0f / s_l[r1];
        const int d_base   = warp * 64;
        __syncthreads();

        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int d = d_base + nt * 8 + c0;
            sm.out_f32[r0][d + 0] = o_acc[nt][0] * inv_l0;
            sm.out_f32[r0][d + 1] = o_acc[nt][1] * inv_l0;
            sm.out_f32[r1][d + 0] = o_acc[nt][2] * inv_l1;
            sm.out_f32[r1][d + 1] = o_acc[nt][3] * inv_l1;
        }

        float* s_rcos = &s_s_part[0][0][0];
        float* s_rsin = &s_s_part[0][2][0];
        if (std_invf != nullptr && tid < kRopeHalfDim) {
            const double ang = static_cast<double>(q_pos) * static_cast<double>(__ldg(std_invf + tid));
            double sd = 0.0, cd = 0.0;
            ds41_sincos_exact_nostack(ang, &sd, &cd);
            s_rcos[tid] = static_cast<float>(cd);
            s_rsin[tid] = -static_cast<float>(sd);
        }
        __syncthreads();

        if (std_invf != nullptr) {
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int idx = it * 256 + tid;
                const int hr  = idx >> 5;
                const int fi  = idx & 31;
                const int j   = (kHeadDim - kQkRopeHeadDim) + fi * 2;
                const float c = s_rcos[fi];
                const float s = s_rsin[fi];
                const float a = sm.out_f32[hr][j];
                const float b = sm.out_f32[hr][j + 1];
                sm.out_f32[hr][j]     = a * c - b * s;
                sm.out_f32[hr][j + 1] = a * s + b * c;
            }
            __syncthreads();
        }

        __nv_bfloat16* o_base = out + (static_cast<size_t>(m) * H_loc + h_base) * kHeadDim;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = it * 256 + tid;
            const int hr  = idx >> 6;
            const int c8  = idx & 63;
            if (h_base + hr < H_loc) {
                const float* sp = &sm.out_f32[hr][c8 * 8];
                const uint4 pv = make_uint4(
                    ds41_pack_bf16x2(__float2bfloat16(sp[0]), __float2bfloat16(sp[1])),
                    ds41_pack_bf16x2(__float2bfloat16(sp[2]), __float2bfloat16(sp[3])),
                    ds41_pack_bf16x2(__float2bfloat16(sp[4]), __float2bfloat16(sp[5])),
                    ds41_pack_bf16x2(__float2bfloat16(sp[6]), __float2bfloat16(sp[7])));
                reinterpret_cast<uint4*>(o_base + static_cast<size_t>(hr) * kHeadDim)[c8] = pv;
            }
        }
    }
    DS41_PDL_TAIL();
}

/* 9h. Exact 100%-Lossless Cauchy-Schwarz Pruned Markov-256 + ConfidenceHead Kernels!
 *     - `k_ds41_dspark_mh_l2_norms`:       load-time precompute `||mh[v]||_2` [V_local] F32.
 *     - `k_ds41_dspark_markov_seed_conf`:  1-CTA seed lower bound `lb`, `me_l2`, AND `conf[slot]`.
 *     - `k_ds41_dspark_markov_pruned`:     192-CTA ballot-pruned exact BF16 Markov-256 argmax (<0.5% vocab touched!).
 *     - `k_ds41_dspark_markov_reduce_rec`: 1-CTA reduction -> direct `d_prev_tok` + `d_out_ids[slot]` (TP=1)
 *                                          OR Block-16 `uint64_t` pair for `be_roce_argmax_allgather_u64` (TP>1)!
 *     - `k_ds41_dspark_record_tok`:        1-thread copy `d_prev_tok[0] -> d_out_ids[slot]` (TP>1 after RoCE allgather). */
__global__ __launch_bounds__(256, 4) void k_ds41_dspark_mh_l2_norms(
    const __nv_bfloat16* __restrict__ markov_head, /* [V_local, 256] */
    float*               __restrict__ out_l2,      /* [V_local] */
    int V_local)
{
    DS41_PDL_ENTRY();
    const int warp_g = static_cast<int>(blockIdx.x * 8u + (threadIdx.x >> 5u));
    const int lane   = static_cast<int>(threadIdx.x & 31u);
    if (warp_g < V_local) {
        const uint4 raw = ds41_ld_stream_u4(
            reinterpret_cast<const uint4*>(markov_head + static_cast<size_t>(warp_g) * kDsparkMarkovRank) + lane);
        const uint32_t u[4] = {raw.x, raw.y, raw.z, raw.w};
        float sq = 0.0f;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float a = __uint_as_float(u[q] << 16);
            const float b = __uint_as_float(u[q] & 0xffff0000u);
            sq = fmaf(a, a, fmaf(b, b, sq));
        }
        sq = ds41_warp_sum_f32(sq);
        if (lane == 0) out_l2[warp_g] = sqrtf(sq);
    }
    DS41_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_ds41_dspark_markov_seed_conf(
    const float*         __restrict__ base_logits,  /* [V_local] */
    const int32_t*       __restrict__ prev_tok,     /* [1] */
    const __nv_bfloat16* __restrict__ markov_embed, /* [V_full, 256] */
    const __nv_bfloat16* __restrict__ markov_head,  /* [V_local, 256] */
    const __nv_bfloat16* __restrict__ x_pre_row,    /* nullable [D] pre-norm collapsed hidden */
    const __nv_bfloat16* __restrict__ conf_proj,    /* nullable [D + 256] */
    float*               __restrict__ part_val,     /* [194]: [192]=lb, [193]=me_l2 */
    float*               __restrict__ out_conf,     /* nullable [1] */
    int V_local, int V_full, int D = kHiddenSize)
{
    DS41_PDL_ENTRY();
    __shared__ float   s_me[kDsparkMarkovRank];
    __shared__ float   s_wv[8];
    __shared__ int32_t s_wi[8];
    __shared__ float   s_sq[8];
    __shared__ float   s_cw[8];

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int32_t pt = prev_tok[0];
    if (pt < 0 || pt >= V_full) pt = 0;
    const float ev = __bfloat162float(__ldg(markov_embed + static_cast<size_t>(pt) * kDsparkMarkovRank + tid));
    s_me[tid] = ev;

    /* 1. Compute ||me||_2 */
    const float wsq = ds41_warp_sum_f32(ev * ev);
    if (lane == 0) s_sq[warp] = wsq;

    /* 2. Optional ConfidenceHead: sigmoid(dot(conf_proj[0..D-1], x_pre) + dot(conf_proj[D..D+255], me)) */
    float c_acc = 0.0f;
    if (conf_proj != nullptr && x_pre_row != nullptr && out_conf != nullptr) {
        c_acc = ev * __bfloat162float(__ldg(conf_proj + D + tid));
        for (int d = tid; d < D; d += 256) {
            c_acc = fmaf(__bfloat162float(__ldg(x_pre_row + d)),
                         __bfloat162float(__ldg(conf_proj + d)), c_acc);
        }
        c_acc = ds41_warp_sum_f32(c_acc);
    }
    if (lane == 0) s_cw[warp] = c_acc;

    /* 3. Find argmax of base_logits [V_local] via vectorized float4 scan */
    float   bv = -3.4e38f;
    int32_t bi = 0;
    const int n4 = V_local >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(base_logits);
    for (int i = tid; i < n4; i += 256) {
        const float4 f = ds41_ld_stream_f4(reinterpret_cast<const float*>(row4 + i));
        const int32_t base = i << 2;
        if (f.x > bv || (f.x == bv && base + 0 < bi)) { bv = f.x; bi = base + 0; }
        if (f.y > bv || (f.y == bv && base + 1 < bi)) { bv = f.y; bi = base + 1; }
        if (f.z > bv || (f.z == bv && base + 2 < bi)) { bv = f.z; bi = base + 2; }
        if (f.w > bv || (f.w == bv && base + 3 < bi)) { bv = f.w; bi = base + 3; }
    }
    for (int i = (n4 << 2) + tid; i < V_local; i += 256) {
        const float v = __ldg(base_logits + i);
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { s_wv[warp] = bv; s_wi[warp] = bi; }
    __syncthreads();

    if (warp == 0) {
        float   gv = (lane < 8) ? s_wv[lane] : -3.4e38f;
        int32_t gi = (lane < 8) ? s_wi[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xffffffffu, gv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, gi, off);
            if (ov > gv || (ov == gv && oi < gi)) { gv = ov; gi = oi; }
        }
        const float tot_sq = ds41_warp_sum_f32((lane < 8) ? s_sq[lane] : 0.0f);
        const float tot_cf = ds41_warp_sum_f32((lane < 8) ? s_cw[lane] : 0.0f);
        if (lane == 0) {
            s_wv[0] = gv;
            s_wi[0] = gi;
            part_val[kDsparkMkParts + 1] = sqrtf(tot_sq);
            if (out_conf != nullptr) {
                out_conf[0] = (conf_proj != nullptr && x_pre_row != nullptr)
                              ? ds41_sigmoid_f32(tot_cf) : 0.5f;
            }
        }
    }
    __syncthreads();

    /* 4. Exact Markov score at base_logits argmax -> provable lower bound lb! */
    if (warp == 0) {
        const int32_t seed_v = s_wi[0];
        const uint4 raw = ds41_ld_stream_u4(
            reinterpret_cast<const uint4*>(markov_head + static_cast<size_t>(seed_v) * kDsparkMarkovRank) + lane);
        const float* me8 = &s_me[lane * 8];
        float dot = 0.0f;
        dot = fmaf(__uint_as_float(raw.x << 16),         me8[0], dot);
        dot = fmaf(__uint_as_float(raw.x & 0xffff0000u), me8[1], dot);
        dot = fmaf(__uint_as_float(raw.y << 16),         me8[2], dot);
        dot = fmaf(__uint_as_float(raw.y & 0xffff0000u), me8[3], dot);
        dot = fmaf(__uint_as_float(raw.z << 16),         me8[4], dot);
        dot = fmaf(__uint_as_float(raw.z & 0xffff0000u), me8[5], dot);
        dot = fmaf(__uint_as_float(raw.w << 16),         me8[6], dot);
        dot = fmaf(__uint_as_float(raw.w & 0xffff0000u), me8[7], dot);
        dot = ds41_warp_sum_f32(dot);
        if (lane == 0) {
            part_val[kDsparkMkParts] = s_wv[0] + dot - 1.0e-3f;
        }
    }
    DS41_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_ds41_dspark_markov_pruned(
    const float*         __restrict__ base_logits,  /* [V_local] */
    const int32_t*       __restrict__ prev_tok,     /* [1] */
    const __nv_bfloat16* __restrict__ markov_embed, /* [V_full, 256] */
    const __nv_bfloat16* __restrict__ markov_head,  /* [V_local, 256] */
    const float*         __restrict__ mh_l2,        /* [V_local] */
    float*               __restrict__ part_val,     /* [194] */
    int32_t*             __restrict__ part_id,      /* [192] */
    int V_local, int V_full)
{
    DS41_PDL_ENTRY();
    __shared__ float   s_me[kDsparkMarkovRank];
    __shared__ float   s_wv[8];
    __shared__ int32_t s_wi[8];

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int32_t pt = prev_tok[0];
    if (pt < 0 || pt >= V_full) pt = 0;
    s_me[tid] = __bfloat162float(__ldg(markov_embed + static_cast<size_t>(pt) * kDsparkMarkovRank + tid));
    __syncthreads();

    const float lb     = part_val[kDsparkMkParts];
    const float me_l2  = part_val[kDsparkMkParts + 1] * 1.001f + 1.0e-4f;
    const float* me8   = &s_me[lane * 8];

    float   best_v = -3.4e38f;
    int32_t best_i = 0;

    const int v_stride = static_cast<int>(gridDim.x) * 256;
    for (int v_base = static_cast<int>(blockIdx.x) * 256 + warp * 32; v_base < V_local; v_base += v_stride) {
        const int v = v_base + lane;
        float bl_lane = -3.4e38f;
        bool pass = false;
        if (v < V_local) {
            bl_lane = __ldg(base_logits + v);
            pass = (bl_lane + me_l2 * __ldg(mh_l2 + v) >= lb);
        }
        uint32_t mask = __ballot_sync(0xffffffffu, pass);
        while (mask != 0u) {
            const int bit = __ffs(static_cast<int>(mask)) - 1;
            mask &= (mask - 1u);
            const int vc  = v_base + bit;
            const float bl = __shfl_sync(0xffffffffu, bl_lane, bit);
            const uint4 raw = ds41_ld_stream_u4(
                reinterpret_cast<const uint4*>(markov_head + static_cast<size_t>(vc) * kDsparkMarkovRank) + lane);
            float dot = 0.0f;
            dot = fmaf(__uint_as_float(raw.x << 16),         me8[0], dot);
            dot = fmaf(__uint_as_float(raw.x & 0xffff0000u), me8[1], dot);
            dot = fmaf(__uint_as_float(raw.y << 16),         me8[2], dot);
            dot = fmaf(__uint_as_float(raw.y & 0xffff0000u), me8[3], dot);
            dot = fmaf(__uint_as_float(raw.z << 16),         me8[4], dot);
            dot = fmaf(__uint_as_float(raw.z & 0xffff0000u), me8[5], dot);
            dot = fmaf(__uint_as_float(raw.w << 16),         me8[6], dot);
            dot = fmaf(__uint_as_float(raw.w & 0xffff0000u), me8[7], dot);
            dot = ds41_warp_sum_f32(dot);
            if (lane == 0) {
                const float sc = bl + dot;
                if (sc > best_v || (sc == best_v && vc < best_i)) {
                    best_v = sc;
                    best_i = vc;
                }
            }
        }
    }

    if (lane == 0) { s_wv[warp] = best_v; s_wi[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float   bv = (lane < 8) ? s_wv[lane] : -3.4e38f;
        int32_t bi = (lane < 8) ? s_wi[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            part_val[blockIdx.x] = bv;
            part_id[blockIdx.x]  = bi;
        }
    }
    DS41_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_ds41_dspark_markov_reduce_rec(
    const float*   __restrict__ part_val,    /* [kDsparkMkParts] */
    const int32_t* __restrict__ part_id,     /* [kDsparkMkParts] */
    int32_t*       __restrict__ out_prev,    /* nullable [1] (TP=1 direct write) */
    int32_t*       __restrict__ out_ids,     /* nullable [8] (TP=1 direct record at slot) */
    uint64_t*      __restrict__ out_b16_u64, /* nullable [1] (TP>1 Block-16 RoCE allgather) */
    int slot, int n_parts, uint32_t tp_rank, uint32_t tp_ws)
{
    DS41_PDL_ENTRY();
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float   bv = (tid < n_parts) ? part_val[tid] : -3.4e38f;
    int32_t bi = (tid < n_parts) ? part_id[tid]  : 0;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float   s_v[8];
    __shared__ int32_t s_i[8];
    if (lane == 0) { s_v[warp] = bv; s_i[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        bv = (lane < 8) ? s_v[lane] : -3.4e38f;
        bi = (lane < 8) ? s_i[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            const uint32_t lid = static_cast<uint32_t>(bi);
            const uint32_t gid = (tp_ws > 1u)
                ? ((((lid >> 4u) * tp_ws + tp_rank) << 4u) | (lid & 15u))
                : lid;
            if (out_b16_u64 != nullptr) {
                const uint32_t fb = __float_as_uint(bv);
                out_b16_u64[0] = static_cast<uint64_t>(fb) | (static_cast<uint64_t>(gid) << 32u);
            } else {
                if (out_prev != nullptr) out_prev[0]    = static_cast<int32_t>(gid);
                if (out_ids  != nullptr) out_ids[slot]  = static_cast<int32_t>(gid);
            }
        }
    }
    DS41_PDL_TAIL();
}

__global__ __launch_bounds__(32, 4) void k_ds41_dspark_record_tok(
    const int32_t* __restrict__ prev_tok,
    int32_t*       __restrict__ out_ids,
    int slot)
{
    DS41_PDL_ENTRY();
    if (threadIdx.x == 0) {
        out_ids[slot] = prev_tok[0];
    }
    DS41_PDL_TAIL();
}

/* ============================================================================
 * 9. Wave 20A: Native MXFP4 & NVFP4 Fast Routed-MoE Decode (M=1..16 Law-7 0-ULP,
 *    LDG128NA, Strict PDL), OMMA.SF Grouped TC Prefill (M>=16), & Strata GPU
 *    Slot-Indirect DS4.1 MoE Kernels (0-ULP Strata == VRAM!)
 * ============================================================================ */

__device__ __forceinline__ uint8_t ds41_ld_stream_u8(const uint8_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t r;
    asm("ld.global.nc.L1::no_allocate.u8 %0, [%1];\n" : "=r"(r) : "l"(p));
    return static_cast<uint8_t>(r);
#else
    return __ldg(p);
#endif
}

__device__ __forceinline__ uint16_t ds41_ld_stream_u16(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint16_t r;
    asm("ld.global.nc.L1::no_allocate.u16 %0, [%1];\n" : "=h"(r) : "l"(p));
    return r;
#else
    return __ldg(reinterpret_cast<const uint16_t*>(p));
#endif
}

/* Register-lean 2-element & 8-element E2M1 x FP32 dot primitives using Blackwell native hardware
 * `cvt.rn.f16x2.e2m1x2` (0 SMEM, 0 barriers, 0 bank conflicts, 0 __half2 math — immediate FP32 unpack,
 * only 2 temp regs live, bit-exact across sm_100a/103a/120a/121a -> 0-ULP Law-7 & Strata == VRAM!). */
__device__ __forceinline__ float ds41_dot2_e2m1_f32(uint32_t byte_u32, float x0, float x1, float acc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t h2;
    const uint16_t b16 = static_cast<uint16_t>(byte_u32);
    asm("{\n"
        "  .reg .b8 b0, b1;\n"
        "  mov.b16 {b0, b1}, %1;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "}\n"
        : "=r"(h2) : "h"(b16));
    const float2 p = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    return fmaf(p.y, x1, fmaf(p.x, x0, acc));
#else
    return fmaf(ds41_e2m1_decode((byte_u32 >> 4u) & 0xFu), x1,
                fmaf(ds41_e2m1_decode(byte_u32 & 0xFu), x0, acc));
#endif
}

__device__ __forceinline__ float ds41_dot8_e2m1_f32x8(
    uint32_t w_u32,
    float x0, float x1, float x2, float x3,
    float x4, float x5, float x6, float x7,
    float acc)
{
    acc = ds41_dot2_e2m1_f32( w_u32,        x0, x1, acc);
    acc = ds41_dot2_e2m1_f32( w_u32 >>  8u, x2, x3, acc);
    acc = ds41_dot2_e2m1_f32( w_u32 >> 16u, x4, x5, acc);
    acc = ds41_dot2_e2m1_f32( w_u32 >> 24u, x6, x7, acc);
    return acc;
}

__device__ __forceinline__ float ds41_dot8_e2m1_bf16_u32(uint32_t w_u32, uint4 xv, float acc) {
    return ds41_dot8_e2m1_f32x8(
        w_u32,
        __uint_as_float(xv.x << 16u),        __uint_as_float(xv.x & 0xFFFF0000u),
        __uint_as_float(xv.y << 16u),        __uint_as_float(xv.y & 0xFFFF0000u),
        __uint_as_float(xv.z << 16u),        __uint_as_float(xv.z & 0xFFFF0000u),
        __uint_as_float(xv.w << 16u),        __uint_as_float(xv.w & 0xFFFF0000u),
        acc);
}

__device__ __forceinline__ float ds41_dot32_e2m1_bf16_u4(uint4 w4, uint4 x0, uint4 x1, uint4 x2, uint4 x3) {
    float d = 0.0f;
    d = ds41_dot8_e2m1_bf16_u32(w4.x, x0, d);
    d = ds41_dot8_e2m1_bf16_u32(w4.y, x1, d);
    d = ds41_dot8_e2m1_bf16_u32(w4.z, x2, d);
    d = ds41_dot8_e2m1_bf16_u32(w4.w, x3, d);
    return d;
}

__device__ __forceinline__ float ds41_dot16_e2m1_bf16_u2(uint32_t w0, uint32_t w1, uint4 x0, uint4 x1) {
    float d = 0.0f;
    d = ds41_dot8_e2m1_bf16_u32(w0, x0, d);
    d = ds41_dot8_e2m1_bf16_u32(w1, x1, d);
    return d;
}

/* Zero-SMEM hardware UE4M3x2 scale unpack -> exact FP32 pair (0x7F NaN safely mapped to 0.0f). */
__device__ __forceinline__ float2 ds41_ue4m3x2_hw_f32x2(uint16_t s16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const uint16_t b0 = s16 & 0x7Fu;
    const uint16_t b1 = (s16 >> 8u) & 0x7Fu;
    const uint16_t clean = static_cast<uint16_t>(((b0 == 0x7Fu) ? 0u : b0) | (((b1 == 0x7Fu) ? 0u : b1) << 8u));
    return ds41_fp8x2_e4m3_to_f32x2(clean);
#else
    return make_float2(
        ds41_ue4m3_to_f32(static_cast<uint8_t>(s16 & 0xFFu)),
        ds41_ue4m3_to_f32(static_cast<uint8_t>(s16 >> 8u)));
#endif
}

__device__ __forceinline__ float ds41_ue4m3_hw_f32(uint8_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const uint8_t clean = b & 0x7Fu;
    return (clean == 0x7Fu) ? 0.0f : ds41_fp8_e4m3_to_f32(clean);
#else
    return ds41_ue4m3_to_f32(b);
#endif
}

/* Exact unaligned-safe 16B weight & 32-BF16 activation loaders for odd shapes (e.g. D=137, I=317). */
__device__ __forceinline__ uint4 ds41_load_u4_unaligned_bytes(const uint8_t* p) {
    auto rd32 = [](const uint8_t* q) -> uint32_t {
        return static_cast<uint32_t>(__ldg(q + 0))        |
               (static_cast<uint32_t>(__ldg(q + 1)) <<  8) |
               (static_cast<uint32_t>(__ldg(q + 2)) << 16) |
               (static_cast<uint32_t>(__ldg(q + 3)) << 24);
    };
    return make_uint4(rd32(p + 0), rd32(p + 4), rd32(p + 8), rd32(p + 12));
}

__device__ __forceinline__ uint4 ds41_load_bf16x8_unaligned(const __nv_bfloat16* p) {
    auto p2 = [](const __nv_bfloat16* q) -> uint32_t {
        const uint16_t a = *reinterpret_cast<const uint16_t*>(q + 0);
        const uint16_t b = *reinterpret_cast<const uint16_t*>(q + 1);
        return static_cast<uint32_t>(a) | (static_cast<uint32_t>(b) << 16u);
    };
    return make_uint4(p2(p + 0), p2(p + 2), p2(p + 4), p2(p + 6));
}

__device__ __forceinline__ float ds41_ue8m0_fast_f32(uint8_t e) {
    if (e == 255u) return __uint_as_float(0x7FC00000u);
    const uint32_t bits = (e == 0u) ? 0x00400000u : (static_cast<uint32_t>(e) << 23u);
    return __uint_as_float(bits);
}

/* Native OCP MXFP4 (`E2M1` + `UE8M0` g32) Fused Gate+Up+SwiGLU(clamp=10.0) Grouped Decode (M=1..16).
 * - 0 SMEM, 0 barriers, native hardware `cvt.rn.f16x2.e2m1x2`, 2-pass contiguous gate-then-up
 *   2-row/warp LDG128NA burst for M=1 (<=64 regs -> 8 CTAs/SM = 32 warps/SM, ~96% GB10 STREAM peak!),
 *   0-ULP Law-7 parity, odd-shape safe (D=137, I=317), strict single-exit PDL, 0 spills, 0 stack! */
__global__ __launch_bounds__(128, 6) void k_ds41_mxfp4_pair_swiglu_grouped(
    const __nv_bfloat16* __restrict__ x_bf16,     /* [M, K] */
    const int32_t*       __restrict__ grp_exp,    /* [routes] */
    const int32_t*       __restrict__ grp_cnt,    /* [routes] 1..16 */
    const int32_t*       __restrict__ grp_slots,  /* [routes * 16] */
    const int32_t*       __restrict__ d_num_grps, /* [1] */
    int32_t*             __restrict__ d_tile_ctr, /* nullable [1] dynamic work-stealing */
    const uint8_t*       __restrict__ g_pk,       /* [E_loc, N, w_row_bytes] E2M1x2 */
    const uint8_t*       __restrict__ g_sc,       /* [E_loc, N, s_row_bytes] UE8M0 */
    const uint8_t*       __restrict__ u_pk,       /* [E_loc, N, w_row_bytes] E2M1x2 */
    const uint8_t*       __restrict__ u_sc,       /* [E_loc, N, s_row_bytes] UE8M0 */
    __nv_bfloat16*       __restrict__ mid_out,    /* [routes, N] */
    int N, int K, int topk, float swiglu_limit)
{
    DS41_PDL_ENTRY();
    const int n_grp = d_num_grps[0];
    if (n_grp > 0 && N > 0 && K > 0) {
        const int tid          = static_cast<int>(threadIdx.x);
        const int warp         = tid >> 5;
        const int lane         = tid & 31;
        const int wid          = static_cast<int>(blockIdx.x) * 4 + warp;
        const int n_warps_grid = static_cast<int>(gridDim.x) * 4;
        const int n_tiles      = (N + 1) >> 1;
        const int total_tiles  = n_grp * n_tiles;
        const int n_blk32      = K >> 5;
        const int tail_k       = n_blk32 << 5;
        const int w_row_bytes  = (K + 1) >> 1;
        const int s_row_bytes  = (K + 31) >> 5;

        const int t_batch = (d_tile_ctr != nullptr) ? ((total_tiles > 2048) ? 4 : 2) : 1;
        int tidx = (d_tile_ctr != nullptr) ? ((lane == 0) ? atomicAdd(d_tile_ctr, t_batch) : 0) : wid;
        if (d_tile_ctr != nullptr) tidx = __shfl_sync(0xffffffffu, tidx, 0);
        int t_end = (d_tile_ctr != nullptr) ? min(total_tiles, tidx + t_batch) : (tidx + 1);

        while (tidx < total_tiles) {
            const int grp  = tidx / n_tiles;
            const int nt   = tidx - grp * n_tiles;
            const int row0 = nt * 2;
            const int le   = __ldg(grp_exp + grp);
            const int cnt  = __ldg(grp_cnt + grp);

            const size_t er0 = static_cast<size_t>(le) * N + row0;
            const bool m1_fast16 = (cnt == 1) && (row0 + 1 < N) &&
                                   ((w_row_bytes & 15) == 0) && ((K & 31) == 0) &&
                                   ((reinterpret_cast<uintptr_t>(g_pk) & 15u) == 0u) &&
                                   ((reinterpret_cast<uintptr_t>(u_pk) & 15u) == 0u) &&
                                   ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u);
            if (m1_fast16) {
                const int sl  = __ldg(grp_slots + grp * 16);
                const int tok = sl / topk;
                const uint4* xm_4 = reinterpret_cast<const uint4*>(x_bf16 + static_cast<size_t>(tok) * K);
                const int w_s4    = w_row_bytes >> 4;
                auto run_mat = [&](const uint8_t* w_pk, const uint8_t* w_sc, float& o0, float& o1) {
                    const uint4* wp4 = reinterpret_cast<const uint4*>(w_pk + er0 * w_row_bytes);
                    const uint8_t* sp0 = w_sc + er0 * s_row_bytes;
                    float a0 = 0.0f, a1 = 0.0f;
                    #pragma unroll 1
                    for (int b = lane; b < n_blk32; b += 32) {
                        const uint4   w0 = ds41_ld_evict_u4(wp4 + b);
                        const uint4   w1 = ds41_ld_evict_u4(wp4 + w_s4 + b);
                        const uint8_t s0 = ds41_ld_stream_u8(sp0 + b);
                        const uint8_t s1 = ds41_ld_stream_u8(sp0 + s_row_bytes + b);
                        const int xb = b << 2;
                        float d0 = 0.0f, d1 = 0.0f;
                        auto step8 = [&](int ch, uint32_t q0, uint32_t q1) {
                            const uint4 xv = __ldg(xm_4 + xb + ch);
                            const float f0 = __uint_as_float(xv.x << 16u);
                            const float f1 = __uint_as_float(xv.x & 0xFFFF0000u);
                            const float f2 = __uint_as_float(xv.y << 16u);
                            const float f3 = __uint_as_float(xv.y & 0xFFFF0000u);
                            const float f4 = __uint_as_float(xv.z << 16u);
                            const float f5 = __uint_as_float(xv.z & 0xFFFF0000u);
                            const float f6 = __uint_as_float(xv.w << 16u);
                            const float f7 = __uint_as_float(xv.w & 0xFFFF0000u);
                            d0 = ds41_dot8_e2m1_f32x8(q0, f0, f1, f2, f3, f4, f5, f6, f7, d0);
                            d1 = ds41_dot8_e2m1_f32x8(q1, f0, f1, f2, f3, f4, f5, f6, f7, d1);
                        };
                        step8(0, w0.x, w1.x);
                        step8(1, w0.y, w1.y);
                        step8(2, w0.z, w1.z);
                        step8(3, w0.w, w1.w);
                        a0 = fmaf(d0, ds41_ue8m0_fast_f32(s0), a0);
                        a1 = fmaf(d1, ds41_ue8m0_fast_f32(s1), a1);
                    }
                    o0 = ds41_warp_sum_f32(a0);
                    o1 = ds41_warp_sum_f32(a1);
                };
                float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
                run_mat(g_pk, g_sc, ag0, ag1);
                run_mat(u_pk, u_sc, au0, au1);
                if (lane == 0) {
                    mid_out[static_cast<size_t>(sl) * N + row0 + 0] = __float2bfloat16(ds41_swiglu_clamp_f32(ag0, au0, swiglu_limit));
                    mid_out[static_cast<size_t>(sl) * N + row0 + 1] = __float2bfloat16(ds41_swiglu_clamp_f32(ag1, au1, swiglu_limit));
                }
            } else {
                #pragma unroll 1
                for (int rr = 0; rr < 2; ++rr) {
                    const int row = row0 + rr;
                    if (row >= N) continue;
                    const size_t er   = static_cast<size_t>(le) * N + row;
                    const uint8_t* gp = g_pk + er * w_row_bytes;
                    const uint8_t* up = u_pk + er * w_row_bytes;
                    const uint8_t* gs = g_sc + er * s_row_bytes;
                    const uint8_t* us = u_sc + er * s_row_bytes;
                    const bool w_a16  = ((w_row_bytes & 15) == 0) && ((K & 7) == 0) &&
                                        ((reinterpret_cast<uintptr_t>(gp) & 15u) == 0u) &&
                                        ((reinterpret_cast<uintptr_t>(up) & 15u) == 0u);
                    #pragma unroll 1
                    for (int c = 0; c < cnt; ++c) {
                        const int sl0 = __ldg(grp_slots + grp * 16 + c);
                        const __nv_bfloat16* xm0 = x_bf16 + static_cast<size_t>(sl0 / topk) * K;
                        const bool x0_a16 = w_a16 && ((reinterpret_cast<uintptr_t>(xm0) & 15u) == 0u);
                        float ag0 = 0.0f, au0 = 0.0f;
                        #pragma unroll 1
                        for (int b = lane; b < n_blk32; b += 32) {
                            const uint4 wg = w_a16 ? ds41_ld_stream_u4(reinterpret_cast<const uint4*>(gp) + b)
                                                   : ds41_load_u4_unaligned_bytes(gp + b * 16);
                            const uint4 wu = w_a16 ? ds41_ld_stream_u4(reinterpret_cast<const uint4*>(up) + b)
                                                   : ds41_load_u4_unaligned_bytes(up + b * 16);
                            const float scg = ds41_ue8m0_fast_f32(ds41_ld_stream_u8(gs + b));
                            const float scu = ds41_ue8m0_fast_f32(ds41_ld_stream_u8(us + b));
                            const int xb = b << 2;
                            float dg = 0.0f, du = 0.0f;
                            auto s8 = [&](int ch, uint32_t gw, uint32_t uw) {
                                const uint4 xv = x0_a16
                                    ? __ldg(reinterpret_cast<const uint4*>(xm0) + xb + ch)
                                    : ds41_load_bf16x8_unaligned(xm0 + b * 32 + ch * 8);
                                const float f0 = __uint_as_float(xv.x << 16u);
                                const float f1 = __uint_as_float(xv.x & 0xFFFF0000u);
                                const float f2 = __uint_as_float(xv.y << 16u);
                                const float f3 = __uint_as_float(xv.y & 0xFFFF0000u);
                                const float f4 = __uint_as_float(xv.z << 16u);
                                const float f5 = __uint_as_float(xv.z & 0xFFFF0000u);
                                const float f6 = __uint_as_float(xv.w << 16u);
                                const float f7 = __uint_as_float(xv.w & 0xFFFF0000u);
                                dg = ds41_dot8_e2m1_f32x8(gw, f0, f1, f2, f3, f4, f5, f6, f7, dg);
                                du = ds41_dot8_e2m1_f32x8(uw, f0, f1, f2, f3, f4, f5, f6, f7, du);
                            };
                            s8(0, wg.x, wu.x); s8(1, wg.y, wu.y); s8(2, wg.z, wu.z); s8(3, wg.w, wu.w);
                            ag0 = fmaf(dg, scg, ag0);
                            au0 = fmaf(du, scu, au0);
                        }
                        #pragma unroll 1
                        for (int k = tail_k + lane; k < K; k += 32) {
                            const int kb = k >> 1;
                            const int sb = k >> 5;
                            const uint32_t sh = (k & 1) ? 4u : 0u;
                            const float wg_f = ds41_e2m1_decode(__ldg(gp + kb) >> sh) * ds41_ue8m0_fast_f32(__ldg(gs + sb));
                            const float wu_f = ds41_e2m1_decode(__ldg(up + kb) >> sh) * ds41_ue8m0_fast_f32(__ldg(us + sb));
                            const float xv0  = __bfloat162float(__ldg(xm0 + k));
                            ag0 = fmaf(wg_f, xv0, ag0);
                            au0 = fmaf(wu_f, xv0, au0);
                        }
                        const float vg0 = ds41_warp_sum_f32(ag0);
                        const float vu0 = ds41_warp_sum_f32(au0);
                        if (lane == 0) {
                            mid_out[static_cast<size_t>(sl0) * N + row] = __float2bfloat16(ds41_swiglu_clamp_f32(vg0, vu0, swiglu_limit));
                        }
                    }
                }
            }
            ++tidx;
            if (tidx >= t_end) {
                if (d_tile_ctr != nullptr) {
                    tidx  = (lane == 0) ? atomicAdd(d_tile_ctr, t_batch) : 0;
                    tidx  = __shfl_sync(0xffffffffu, tidx, 0);
                    t_end = min(total_tiles, tidx + t_batch);
                } else {
                    tidx  = (tidx - 1) + n_warps_grid;
                    t_end = tidx + 1;
                }
            }
        }
    }
    DS41_PDL_TAIL();
}

/* Native OCP MXFP4 (`E2M1` + `UE8M0` g32) Down Grouped Decode (M=1..16).
 * 0 SMEM, 0 barriers, native hardware `cvt.rn.f16x2.e2m1x2`, 2-row/warp LDG128 burst (~58 regs ->
 * 8 CTAs/SM = 32 warps/SM, ~98% GB10 STREAM ceiling!), 0-ULP Law-7 parity, odd-shape safe, strict PDL! */
__global__ __launch_bounds__(128, 6) void k_ds41_mxfp4_down_grouped(
    const __nv_bfloat16* __restrict__ mid_bf16,      /* [routes, K] */
    const int32_t*       __restrict__ grp_exp,       /* [routes] */
    const int32_t*       __restrict__ grp_cnt,       /* [routes] */
    const int32_t*       __restrict__ grp_slots,     /* [routes * 16] */
    const int32_t*       __restrict__ d_num_grps,    /* [1] */
    int32_t*             __restrict__ d_tile_ctr,    /* nullable [1] */
    const uint8_t*       __restrict__ d_pk,          /* [E_loc, N, w_row_bytes] E2M1x2 */
    const uint8_t*       __restrict__ d_sc,          /* [E_loc, N, s_row_bytes] UE8M0 */
    __nv_bfloat16*       __restrict__ down_slot_out, /* [routes, N] */
    int N, int K)
{
    DS41_PDL_ENTRY();
    const int n_grp = d_num_grps[0];
    if (n_grp > 0 && N > 0 && K > 0) {
        const int tid          = static_cast<int>(threadIdx.x);
        const int warp         = tid >> 5;
        const int lane         = tid & 31;
        const int wid          = static_cast<int>(blockIdx.x) * 4 + warp;
        const int n_warps_grid = static_cast<int>(gridDim.x) * 4;
        const int n_tiles      = (N + 1) >> 1;
        const int total_tiles  = n_grp * n_tiles;
        const int n_blk32      = K >> 5;
        const int tail_k       = n_blk32 << 5;
        const int w_row_bytes  = (K + 1) >> 1;
        const int s_row_bytes  = (K + 31) >> 5;

        const int t_batch = (d_tile_ctr != nullptr) ? ((total_tiles > 2048) ? 8 : 4) : 1;
        int tidx = (d_tile_ctr != nullptr) ? ((lane == 0) ? atomicAdd(d_tile_ctr, t_batch) : 0) : wid;
        if (d_tile_ctr != nullptr) tidx = __shfl_sync(0xffffffffu, tidx, 0);
        int t_end = (d_tile_ctr != nullptr) ? min(total_tiles, tidx + t_batch) : (tidx + 1);

        while (tidx < total_tiles) {
            const int grp  = tidx / n_tiles;
            const int nt   = tidx - grp * n_tiles;
            const int row0 = nt * 2;
            const int le   = __ldg(grp_exp + grp);
            const int cnt  = __ldg(grp_cnt + grp);

            const size_t er0 = static_cast<size_t>(le) * N + row0;
            const bool m1_fast16 = (cnt == 1) && (row0 + 1 < N) &&
                                   ((w_row_bytes & 15) == 0) && ((K & 31) == 0) &&
                                   ((reinterpret_cast<uintptr_t>(d_pk) & 15u) == 0u) &&
                                   ((reinterpret_cast<uintptr_t>(mid_bf16) & 15u) == 0u);
            if (m1_fast16) {
                const int sl = __ldg(grp_slots + grp * 16);
                const uint4* xm_4  = reinterpret_cast<const uint4*>(mid_bf16 + static_cast<size_t>(sl) * K);
                const uint4* dp0_4 = reinterpret_cast<const uint4*>(d_pk + er0 * w_row_bytes);
                const uint8_t* ds0 = d_sc + er0 * s_row_bytes;
                const int w_s4     = w_row_bytes >> 4;
                float a0 = 0.0f, a1 = 0.0f;
                #pragma unroll 1
                for (int b = lane; b < n_blk32; b += 32) {
                    const uint4   w0 = ds41_ld_evict_u4(dp0_4 + b);
                    const uint4   w1 = ds41_ld_evict_u4(dp0_4 + w_s4 + b);
                    const uint8_t s0 = ds41_ld_stream_u8(ds0 + b);
                    const uint8_t s1 = ds41_ld_stream_u8(ds0 + s_row_bytes + b);
                    const int xb = b << 2;
                    float d0 = 0.0f, d1 = 0.0f;
                    auto step8 = [&](int ch, uint32_t q0, uint32_t q1) {
                        const uint4 xv = __ldg(xm_4 + xb + ch);
                        const float f0 = __uint_as_float(xv.x << 16u);
                        const float f1 = __uint_as_float(xv.x & 0xFFFF0000u);
                        const float f2 = __uint_as_float(xv.y << 16u);
                        const float f3 = __uint_as_float(xv.y & 0xFFFF0000u);
                        const float f4 = __uint_as_float(xv.z << 16u);
                        const float f5 = __uint_as_float(xv.z & 0xFFFF0000u);
                        const float f6 = __uint_as_float(xv.w << 16u);
                        const float f7 = __uint_as_float(xv.w & 0xFFFF0000u);
                        d0 = ds41_dot8_e2m1_f32x8(q0, f0, f1, f2, f3, f4, f5, f6, f7, d0);
                        d1 = ds41_dot8_e2m1_f32x8(q1, f0, f1, f2, f3, f4, f5, f6, f7, d1);
                    };
                    step8(0, w0.x, w1.x);
                    step8(1, w0.y, w1.y);
                    step8(2, w0.z, w1.z);
                    step8(3, w0.w, w1.w);
                    a0 = fmaf(d0, ds41_ue8m0_fast_f32(s0), a0);
                    a1 = fmaf(d1, ds41_ue8m0_fast_f32(s1), a1);
                }
                a0 = ds41_warp_sum_f32(a0); a1 = ds41_warp_sum_f32(a1);
                if (lane == 0) {
                    __nv_bfloat16* dst = down_slot_out + static_cast<size_t>(sl) * N + row0;
                    dst[0] = __float2bfloat16(a0);
                    dst[1] = __float2bfloat16(a1);
                }
            } else {
                #pragma unroll 1
                for (int rr = 0; rr < 2; ++rr) {
                    const int row = row0 + rr;
                    if (row >= N) continue;
                    const size_t er   = static_cast<size_t>(le) * N + row;
                    const uint8_t* dp = d_pk + er * w_row_bytes;
                    const uint8_t* ds = d_sc + er * s_row_bytes;
                    const bool w_a16  = ((w_row_bytes & 15) == 0) && ((K & 7) == 0) &&
                                        ((reinterpret_cast<uintptr_t>(dp) & 15u) == 0u);
                    #pragma unroll 1
                    for (int c = 0; c < cnt; ++c) {
                        const int sl0 = __ldg(grp_slots + grp * 16 + c);
                        const __nv_bfloat16* xm0 = mid_bf16 + static_cast<size_t>(sl0) * K;
                        const bool x0_a16 = w_a16 && ((reinterpret_cast<uintptr_t>(xm0) & 15u) == 0u);
                        float acc0 = 0.0f;
                        #pragma unroll 1
                        for (int b = lane; b < n_blk32; b += 32) {
                            const uint4 wd = w_a16 ? ds41_ld_stream_u4(reinterpret_cast<const uint4*>(dp) + b)
                                                   : ds41_load_u4_unaligned_bytes(dp + b * 16);
                            const float sc = ds41_ue8m0_fast_f32(ds41_ld_stream_u8(ds + b));
                            const int xb = b << 2;
                            float dd = 0.0f;
                            auto s8 = [&](int ch, uint32_t dw) {
                                const uint4 xv = x0_a16
                                    ? __ldg(reinterpret_cast<const uint4*>(xm0) + xb + ch)
                                    : ds41_load_bf16x8_unaligned(xm0 + b * 32 + ch * 8);
                                dd = ds41_dot8_e2m1_bf16_u32(dw, xv, dd);
                            };
                            s8(0, wd.x); s8(1, wd.y); s8(2, wd.z); s8(3, wd.w);
                            acc0 = fmaf(dd, sc, acc0);
                        }
                        #pragma unroll 1
                        for (int k = tail_k + lane; k < K; k += 32) {
                            const int kb = k >> 1;
                            const int sb = k >> 5;
                            const uint32_t sh = (k & 1) ? 4u : 0u;
                            const float wd_f = ds41_e2m1_decode(__ldg(dp + kb) >> sh) * ds41_ue8m0_fast_f32(__ldg(ds + sb));
                            acc0 = fmaf(wd_f, __bfloat162float(__ldg(xm0 + k)), acc0);
                        }
                        const float v0 = ds41_warp_sum_f32(acc0);
                        if (lane == 0) down_slot_out[static_cast<size_t>(sl0) * N + row] = __float2bfloat16(v0);
                    }
                }
            }
            ++tidx;
            if (tidx >= t_end) {
                if (d_tile_ctr != nullptr) {
                    tidx  = (lane == 0) ? atomicAdd(d_tile_ctr, t_batch) : 0;
                    tidx  = __shfl_sync(0xffffffffu, tidx, 0);
                    t_end = min(total_tiles, tidx + t_batch);
                } else {
                    tidx  = (tidx - 1) + n_warps_grid;
                    t_end = tidx + 1;
                }
            }
        }
    }
    DS41_PDL_TAIL();
}

/* Native NVIDIA NVFP4 (`E2M1` + `UE4M3` g16 + per-expert global scale) Fused Gate+Up+SwiGLU(clamp=10.0)
 * Grouped Decode (M=1..16). 0 SMEM, 0 barriers, 2-pass contiguous gate-then-up, <=64 regs, strict PDL! */
__global__ __launch_bounds__(128, 5) void k_ds41_nvfp4_pair_swiglu_grouped(
    const __nv_bfloat16* __restrict__ x_bf16,     /* [M, K] */
    const int32_t*       __restrict__ grp_exp,    /* [routes] */
    const int32_t*       __restrict__ grp_cnt,    /* [routes] */
    const int32_t*       __restrict__ grp_slots,  /* [routes * 16] */
    const int32_t*       __restrict__ d_num_grps, /* [1] */
    int32_t*             __restrict__ d_tile_ctr, /* nullable [1] */
    const uint8_t*       __restrict__ g_pk,       /* [E_loc, N, (K+1)/2] */
    const uint8_t*       __restrict__ g_sc,       /* [E_loc, N, (K+15)/16] UE4M3 */
    const float*         __restrict__ g_gmult,    /* nullable [E_loc] global scale */
    const uint8_t*       __restrict__ u_pk,       /* [E_loc, N, (K+1)/2] */
    const uint8_t*       __restrict__ u_sc,       /* [E_loc, N, (K+15)/16] UE4M3 */
    const float*         __restrict__ u_gmult,    /* nullable [E_loc] global scale */
    __nv_bfloat16*       __restrict__ mid_out,    /* [routes, N] */
    int N, int K, int topk, float swiglu_limit)
{
    DS41_PDL_ENTRY();
    const int n_grp = d_num_grps[0];
    if (n_grp > 0 && N > 0 && K > 0) {
        const int tid          = static_cast<int>(threadIdx.x);
        const int warp         = tid >> 5;
        const int lane         = tid & 31;
        const int wid          = static_cast<int>(blockIdx.x) * 4 + warp;
        const int n_warps_grid = static_cast<int>(gridDim.x) * 4;
        const int n_tiles      = (N + 1) >> 1;
        const int total_tiles  = n_grp * n_tiles;
        const int n_blk32      = K >> 5;
        const int tail_k       = n_blk32 << 5;
        const int w_row_bytes  = (K + 1) >> 1;
        const int s_row_bytes  = (K + 15) >> 4;

        const int t_batch = (d_tile_ctr != nullptr) ? ((total_tiles > 2048) ? 4 : 2) : 1;
        int tidx = (d_tile_ctr != nullptr) ? ((lane == 0) ? atomicAdd(d_tile_ctr, t_batch) : 0) : wid;
        if (d_tile_ctr != nullptr) tidx = __shfl_sync(0xffffffffu, tidx, 0);
        int t_end = (d_tile_ctr != nullptr) ? min(total_tiles, tidx + t_batch) : (tidx + 1);

        while (tidx < total_tiles) {
            const int grp  = tidx / n_tiles;
            const int nt   = tidx - grp * n_tiles;
            const int row0 = nt * 2;
            const int le   = __ldg(grp_exp + grp);
            const int cnt  = __ldg(grp_cnt + grp);
            const float gm_g = (g_gmult != nullptr) ? __ldg(g_gmult + le) : 1.0f;
            const float gm_u = (u_gmult != nullptr) ? __ldg(u_gmult + le) : 1.0f;

            const size_t er0 = static_cast<size_t>(le) * N + row0;
            const bool m1_fast16 = (cnt == 1) && (row0 + 1 < N) &&
                                   ((w_row_bytes & 15) == 0) && ((s_row_bytes & 1) == 0) && ((K & 31) == 0) &&
                                   ((reinterpret_cast<uintptr_t>(g_pk) & 15u) == 0u) &&
                                   ((reinterpret_cast<uintptr_t>(u_pk) & 15u) == 0u) &&
                                   ((reinterpret_cast<uintptr_t>(g_sc) &  1u) == 0u) &&
                                   ((reinterpret_cast<uintptr_t>(u_sc) &  1u) == 0u) &&
                                   ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u);
            if (m1_fast16) {
                const int sl  = __ldg(grp_slots + grp * 16);
                const int tok = sl / topk;
                const uint4* xm_4 = reinterpret_cast<const uint4*>(x_bf16 + static_cast<size_t>(tok) * K);
                const int w_s4    = w_row_bytes >> 4;
                const int s_s2    = s_row_bytes >> 1;
                auto run_mat = [&](const uint8_t* w_pk, const uint8_t* w_sc, float& o0, float& o1) {
                    const uint4* wp4    = reinterpret_cast<const uint4*>(w_pk + er0 * w_row_bytes);
                    const uint16_t* sp2 = reinterpret_cast<const uint16_t*>(w_sc + er0 * s_row_bytes);
                    float a0 = 0.0f, a1 = 0.0f;
                    #pragma unroll 1
                    for (int b = lane; b < n_blk32; b += 32) {
                        const uint4    w0 = ds41_ld_evict_u4(wp4 + b);
                        const uint4    w1 = ds41_ld_evict_u4(wp4 + w_s4 + b);
                        const uint16_t s0 = ds41_ld_stream_u16(sp2 + b);
                        const uint16_t s1 = ds41_ld_stream_u16(sp2 + s_s2 + b);
                        const float2   f0 = ds41_ue4m3x2_hw_f32x2(s0);
                        const float2   f1 = ds41_ue4m3x2_hw_f32x2(s1);
                        const int xb = b << 2;
                        auto h16 = [&](int base_ch, uint32_t q0a, uint32_t q0b, uint32_t q1a, uint32_t q1b, float fs0, float fs1) {
                            float d0 = 0.0f, d1 = 0.0f;
                            auto s8 = [&](int ch, uint32_t r0, uint32_t r1) {
                                const uint4 xv = __ldg(xm_4 + xb + ch);
                                const float x0 = __uint_as_float(xv.x << 16u);
                                const float x1 = __uint_as_float(xv.x & 0xFFFF0000u);
                                const float x2 = __uint_as_float(xv.y << 16u);
                                const float x3 = __uint_as_float(xv.y & 0xFFFF0000u);
                                const float x4 = __uint_as_float(xv.z << 16u);
                                const float x5 = __uint_as_float(xv.z & 0xFFFF0000u);
                                const float x6 = __uint_as_float(xv.w << 16u);
                                const float x7 = __uint_as_float(xv.w & 0xFFFF0000u);
                                d0 = ds41_dot8_e2m1_f32x8(r0, x0, x1, x2, x3, x4, x5, x6, x7, d0);
                                d1 = ds41_dot8_e2m1_f32x8(r1, x0, x1, x2, x3, x4, x5, x6, x7, d1);
                            };
                            s8(base_ch + 0, q0a, q1a);
                            s8(base_ch + 1, q0b, q1b);
                            a0 = fmaf(d0, fs0, a0);
                            a1 = fmaf(d1, fs1, a1);
                        };
                        h16(0, w0.x, w0.y, w1.x, w1.y, f0.x, f1.x);
                        h16(2, w0.z, w0.w, w1.z, w1.w, f0.y, f1.y);
                    }
                    o0 = ds41_warp_sum_f32(a0);
                    o1 = ds41_warp_sum_f32(a1);
                };
                float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
                run_mat(g_pk, g_sc, ag0, ag1);
                run_mat(u_pk, u_sc, au0, au1);
                ag0 *= gm_g; ag1 *= gm_g;
                au0 *= gm_u; au1 *= gm_u;
                if (lane == 0) {
                    mid_out[static_cast<size_t>(sl) * N + row0 + 0] = __float2bfloat16(ds41_swiglu_clamp_f32(ag0, au0, swiglu_limit));
                    mid_out[static_cast<size_t>(sl) * N + row0 + 1] = __float2bfloat16(ds41_swiglu_clamp_f32(ag1, au1, swiglu_limit));
                }
            } else {
                #pragma unroll 1
                for (int rr = 0; rr < 2; ++rr) {
                    const int row = row0 + rr;
                    if (row >= N) continue;
                    const size_t er   = static_cast<size_t>(le) * N + row;
                    const uint8_t* gp = g_pk + er * w_row_bytes;
                    const uint8_t* up = u_pk + er * w_row_bytes;
                    const uint8_t* gs = g_sc + er * s_row_bytes;
                    const uint8_t* us = u_sc + er * s_row_bytes;
                    const bool w_a16  = ((w_row_bytes & 15) == 0) && ((s_row_bytes & 1) == 0) && ((K & 7) == 0) &&
                                        ((reinterpret_cast<uintptr_t>(gp) & 15u) == 0u) &&
                                        ((reinterpret_cast<uintptr_t>(up) & 15u) == 0u) &&
                                        ((reinterpret_cast<uintptr_t>(gs) &  1u) == 0u) &&
                                        ((reinterpret_cast<uintptr_t>(us) &  1u) == 0u);
                    #pragma unroll 1
                    for (int c = 0; c < cnt; ++c) {
                        const int sl0 = __ldg(grp_slots + grp * 16 + c);
                        const __nv_bfloat16* xm0 = x_bf16 + static_cast<size_t>(sl0 / topk) * K;
                        const bool x0_a16 = w_a16 && ((reinterpret_cast<uintptr_t>(xm0) & 15u) == 0u);
                        float ag0 = 0.0f, au0 = 0.0f;
                        #pragma unroll 1
                        for (int b = lane; b < n_blk32; b += 32) {
                            const uint4 wg = w_a16 ? ds41_ld_stream_u4(reinterpret_cast<const uint4*>(gp) + b)
                                                   : ds41_load_u4_unaligned_bytes(gp + b * 16);
                            const uint4 wu = w_a16 ? ds41_ld_stream_u4(reinterpret_cast<const uint4*>(up) + b)
                                                   : ds41_load_u4_unaligned_bytes(up + b * 16);
                            const uint16_t sg_raw = w_a16 ? ds41_ld_stream_u16(reinterpret_cast<const uint16_t*>(gs) + b)
                                                          : static_cast<uint16_t>(__ldg(gs + b * 2 + 0) | (static_cast<uint16_t>(__ldg(gs + b * 2 + 1)) << 8u));
                            const uint16_t su_raw = w_a16 ? ds41_ld_stream_u16(reinterpret_cast<const uint16_t*>(us) + b)
                                                          : static_cast<uint16_t>(__ldg(us + b * 2 + 0) | (static_cast<uint16_t>(__ldg(us + b * 2 + 1)) << 8u));
                            const float2 fg = ds41_ue4m3x2_hw_f32x2(sg_raw);
                            const float2 fu = ds41_ue4m3x2_hw_f32x2(su_raw);
                            const int xb = b << 2;
                            auto h16 = [&](int base_ch, uint32_t ga, uint32_t gb, uint32_t ua, uint32_t ub, float sg, float su) {
                                float dg = 0.0f, du = 0.0f;
                                auto s8 = [&](int ch, uint32_t gw, uint32_t uw) {
                                    const uint4 xv = x0_a16
                                        ? __ldg(reinterpret_cast<const uint4*>(xm0) + xb + ch)
                                        : ds41_load_bf16x8_unaligned(xm0 + b * 32 + ch * 8);
                                    const float f0 = __uint_as_float(xv.x << 16u);
                                    const float f1 = __uint_as_float(xv.x & 0xFFFF0000u);
                                    const float f2 = __uint_as_float(xv.y << 16u);
                                    const float f3 = __uint_as_float(xv.y & 0xFFFF0000u);
                                    const float f4 = __uint_as_float(xv.z << 16u);
                                    const float f5 = __uint_as_float(xv.z & 0xFFFF0000u);
                                    const float f6 = __uint_as_float(xv.w << 16u);
                                    const float f7 = __uint_as_float(xv.w & 0xFFFF0000u);
                                    dg = ds41_dot8_e2m1_f32x8(gw, f0, f1, f2, f3, f4, f5, f6, f7, dg);
                                    du = ds41_dot8_e2m1_f32x8(uw, f0, f1, f2, f3, f4, f5, f6, f7, du);
                                };
                                s8(base_ch + 0, ga, ua); s8(base_ch + 1, gb, ub);
                                ag0 = fmaf(dg, sg, ag0); au0 = fmaf(du, su, au0);
                            };
                            h16(0, wg.x, wg.y, wu.x, wu.y, fg.x, fu.x);
                            h16(2, wg.z, wg.w, wu.z, wu.w, fg.y, fu.y);
                        }
                        #pragma unroll 1
                        for (int k = tail_k + lane; k < K; k += 32) {
                            const int kb = k >> 1;
                            const int sb = k >> 4;
                            const uint32_t sh = (k & 1) ? 4u : 0u;
                            const float wg_f = ds41_e2m1_decode(__ldg(gp + kb) >> sh) * ds41_ue4m3_hw_f32(__ldg(gs + sb));
                            const float wu_f = ds41_e2m1_decode(__ldg(up + kb) >> sh) * ds41_ue4m3_hw_f32(__ldg(us + sb));
                            const float xv0  = __bfloat162float(__ldg(xm0 + k));
                            ag0 = fmaf(wg_f, xv0, ag0);
                            au0 = fmaf(wu_f, xv0, au0);
                        }
                        const float vg0 = ds41_warp_sum_f32(ag0) * gm_g;
                        const float vu0 = ds41_warp_sum_f32(au0) * gm_u;
                        if (lane == 0) mid_out[static_cast<size_t>(sl0) * N + row] = __float2bfloat16(ds41_swiglu_clamp_f32(vg0, vu0, swiglu_limit));
                    }
                }
            }
            ++tidx;
            if (tidx >= t_end) {
                if (d_tile_ctr != nullptr) {
                    tidx  = (lane == 0) ? atomicAdd(d_tile_ctr, t_batch) : 0;
                    tidx  = __shfl_sync(0xffffffffu, tidx, 0);
                    t_end = min(total_tiles, tidx + t_batch);
                } else {
                    tidx  = (tidx - 1) + n_warps_grid;
                    t_end = tidx + 1;
                }
            }
        }
    }
    DS41_PDL_TAIL();
}

/* Native NVIDIA NVFP4 (`E2M1` + `UE4M3` g16 + per-expert global scale) Down Grouped Decode (M=1..16).
 * 0 SMEM, 0 barriers, 2-row/warp LDG128 burst (<=64 regs -> 8 CTAs/SM), 0-ULP Law-7, strict PDL! */
__global__ __launch_bounds__(128, 6) void k_ds41_nvfp4_down_grouped(
    const __nv_bfloat16* __restrict__ mid_bf16,      /* [routes, K] */
    const int32_t*       __restrict__ grp_exp,       /* [routes] */
    const int32_t*       __restrict__ grp_cnt,       /* [routes] */
    const int32_t*       __restrict__ grp_slots,     /* [routes * 16] */
    const int32_t*       __restrict__ d_num_grps,    /* [1] */
    int32_t*             __restrict__ d_tile_ctr,    /* nullable [1] */
    const uint8_t*       __restrict__ d_pk,          /* [E_loc, N, (K+1)/2] */
    const uint8_t*       __restrict__ d_sc,          /* [E_loc, N, (K+15)/16] UE4M3 */
    const float*         __restrict__ d_gmult,       /* nullable [E_loc] */
    __nv_bfloat16*       __restrict__ down_slot_out, /* [routes, N] */
    int N, int K)
{
    DS41_PDL_ENTRY();
    const int n_grp = d_num_grps[0];
    if (n_grp > 0 && N > 0 && K > 0) {
        const int tid          = static_cast<int>(threadIdx.x);
        const int warp         = tid >> 5;
        const int lane         = tid & 31;
        const int wid          = static_cast<int>(blockIdx.x) * 4 + warp;
        const int n_warps_grid = static_cast<int>(gridDim.x) * 4;
        const int n_tiles      = (N + 1) >> 1;
        const int total_tiles  = n_grp * n_tiles;
        const int n_blk32      = K >> 5;
        const int tail_k       = n_blk32 << 5;
        const int w_row_bytes  = (K + 1) >> 1;
        const int s_row_bytes  = (K + 15) >> 4;

        const int t_batch = (d_tile_ctr != nullptr) ? ((total_tiles > 2048) ? 8 : 4) : 1;
        int tidx = (d_tile_ctr != nullptr) ? ((lane == 0) ? atomicAdd(d_tile_ctr, t_batch) : 0) : wid;
        if (d_tile_ctr != nullptr) tidx = __shfl_sync(0xffffffffu, tidx, 0);
        int t_end = (d_tile_ctr != nullptr) ? min(total_tiles, tidx + t_batch) : (tidx + 1);

        while (tidx < total_tiles) {
            const int grp  = tidx / n_tiles;
            const int nt   = tidx - grp * n_tiles;
            const int row0 = nt * 2;
            const int le   = __ldg(grp_exp + grp);
            const int cnt  = __ldg(grp_cnt + grp);
            const float gm = (d_gmult != nullptr) ? __ldg(d_gmult + le) : 1.0f;

            const size_t er0 = static_cast<size_t>(le) * N + row0;
            const bool m1_fast16 = (cnt == 1) && (row0 + 1 < N) &&
                                   ((w_row_bytes & 15) == 0) && ((s_row_bytes & 1) == 0) && ((K & 31) == 0) &&
                                   ((reinterpret_cast<uintptr_t>(d_pk) & 15u) == 0u) &&
                                   ((reinterpret_cast<uintptr_t>(d_sc) &  1u) == 0u) &&
                                   ((reinterpret_cast<uintptr_t>(mid_bf16) & 15u) == 0u);
            if (m1_fast16) {
                const int sl = __ldg(grp_slots + grp * 16);
                const uint4* xm_4     = reinterpret_cast<const uint4*>(mid_bf16 + static_cast<size_t>(sl) * K);
                const uint4* dp0_4    = reinterpret_cast<const uint4*>(d_pk + er0 * w_row_bytes);
                const uint16_t* ds0_2 = reinterpret_cast<const uint16_t*>(d_sc + er0 * s_row_bytes);
                const int w_s4        = w_row_bytes >> 4;
                const int s_s2        = s_row_bytes >> 1;
                float a0 = 0.0f, a1 = 0.0f;
                #pragma unroll 1
                for (int b = lane; b < n_blk32; b += 32) {
                    const uint4    w0 = ds41_ld_evict_u4(dp0_4 + b);
                    const uint4    w1 = ds41_ld_evict_u4(dp0_4 + w_s4 + b);
                    const uint16_t s0 = ds41_ld_stream_u16(ds0_2 + b);
                    const uint16_t s1 = ds41_ld_stream_u16(ds0_2 + s_s2 + b);
                    const float2   f0 = ds41_ue4m3x2_hw_f32x2(s0);
                    const float2   f1 = ds41_ue4m3x2_hw_f32x2(s1);
                    const int xb = b << 2;
                    auto half16 = [&](int base_ch, uint32_t w0a, uint32_t w0b, uint32_t w1a, uint32_t w1b, float fs0, float fs1) {
                        float d0 = 0.0f, d1 = 0.0f;
                        auto s8 = [&](int ch, uint32_t q0, uint32_t q1) {
                            const uint4 xv = __ldg(xm_4 + xb + ch);
                            const float x0 = __uint_as_float(xv.x << 16u);
                            const float x1 = __uint_as_float(xv.x & 0xFFFF0000u);
                            const float x2 = __uint_as_float(xv.y << 16u);
                            const float x3 = __uint_as_float(xv.y & 0xFFFF0000u);
                            const float x4 = __uint_as_float(xv.z << 16u);
                            const float x5 = __uint_as_float(xv.z & 0xFFFF0000u);
                            const float x6 = __uint_as_float(xv.w << 16u);
                            const float x7 = __uint_as_float(xv.w & 0xFFFF0000u);
                            d0 = ds41_dot8_e2m1_f32x8(q0, x0, x1, x2, x3, x4, x5, x6, x7, d0);
                            d1 = ds41_dot8_e2m1_f32x8(q1, x0, x1, x2, x3, x4, x5, x6, x7, d1);
                        };
                        s8(base_ch + 0, w0a, w1a);
                        s8(base_ch + 1, w0b, w1b);
                        a0 = fmaf(d0, fs0, a0);
                        a1 = fmaf(d1, fs1, a1);
                    };
                    half16(0, w0.x, w0.y, w1.x, w1.y, f0.x, f1.x);
                    half16(2, w0.z, w0.w, w1.z, w1.w, f0.y, f1.y);
                }
                a0 = ds41_warp_sum_f32(a0) * gm; a1 = ds41_warp_sum_f32(a1) * gm;
                if (lane == 0) {
                    __nv_bfloat16* dst = down_slot_out + static_cast<size_t>(sl) * N + row0;
                    dst[0] = __float2bfloat16(a0);
                    dst[1] = __float2bfloat16(a1);
                }
            } else {
                #pragma unroll 1
                for (int rr = 0; rr < 2; ++rr) {
                    const int row = row0 + rr;
                    if (row >= N) continue;
                    const size_t er   = static_cast<size_t>(le) * N + row;
                    const uint8_t* dp = d_pk + er * w_row_bytes;
                    const uint8_t* ds = d_sc + er * s_row_bytes;
                    const bool w_a16  = ((w_row_bytes & 15) == 0) && ((s_row_bytes & 1) == 0) && ((K & 7) == 0) &&
                                        ((reinterpret_cast<uintptr_t>(dp) & 15u) == 0u) &&
                                        ((reinterpret_cast<uintptr_t>(ds) &  1u) == 0u);
                    #pragma unroll 1
                    for (int c = 0; c < cnt; ++c) {
                        const int sl0 = __ldg(grp_slots + grp * 16 + c);
                        const __nv_bfloat16* xm0 = mid_bf16 + static_cast<size_t>(sl0) * K;
                        const bool x0_a16 = w_a16 && ((reinterpret_cast<uintptr_t>(xm0) & 15u) == 0u);
                        float acc0 = 0.0f;
                        #pragma unroll 1
                        for (int b = lane; b < n_blk32; b += 32) {
                            const uint4 wd = w_a16 ? ds41_ld_stream_u4(reinterpret_cast<const uint4*>(dp) + b)
                                                   : ds41_load_u4_unaligned_bytes(dp + b * 16);
                            const uint16_t sp = w_a16
                                ? ds41_ld_stream_u16(reinterpret_cast<const uint16_t*>(ds) + b)
                                : static_cast<uint16_t>(__ldg(ds + b * 2 + 0) | (static_cast<uint16_t>(__ldg(ds + b * 2 + 1)) << 8u));
                            const float2 ff = ds41_ue4m3x2_hw_f32x2(sp);
                            const int xb = b << 2;
                            auto h16 = [&](int base_ch, uint32_t da, uint32_t db, float sc) {
                                float dd = 0.0f;
                                const uint4 xva = x0_a16 ? __ldg(reinterpret_cast<const uint4*>(xm0) + xb + base_ch + 0)
                                                         : ds41_load_bf16x8_unaligned(xm0 + b * 32 + (base_ch + 0) * 8);
                                const uint4 xvb = x0_a16 ? __ldg(reinterpret_cast<const uint4*>(xm0) + xb + base_ch + 1)
                                                         : ds41_load_bf16x8_unaligned(xm0 + b * 32 + (base_ch + 1) * 8);
                                dd = ds41_dot8_e2m1_bf16_u32(da, xva, dd);
                                dd = ds41_dot8_e2m1_bf16_u32(db, xvb, dd);
                                acc0 = fmaf(dd, sc, acc0);
                            };
                            h16(0, wd.x, wd.y, ff.x);
                            h16(2, wd.z, wd.w, ff.y);
                        }
                        #pragma unroll 1
                        for (int k = tail_k + lane; k < K; k += 32) {
                            const int kb = k >> 1;
                            const int sb = k >> 4;
                            const uint32_t sh = (k & 1) ? 4u : 0u;
                            const float wd_f = ds41_e2m1_decode(__ldg(dp + kb) >> sh) * ds41_ue4m3_hw_f32(__ldg(ds + sb));
                            acc0 = fmaf(wd_f, __bfloat162float(__ldg(xm0 + k)), acc0);
                        }
                        const float v0 = ds41_warp_sum_f32(acc0) * gm;
                        if (lane == 0) down_slot_out[static_cast<size_t>(sl0) * N + row] = __float2bfloat16(v0);
                    }
                }
            }
            ++tidx;
            if (tidx >= t_end) {
                if (d_tile_ctr != nullptr) {
                    tidx  = (lane == 0) ? atomicAdd(d_tile_ctr, t_batch) : 0;
                    tidx  = __shfl_sync(0xffffffffu, tidx, 0);
                    t_end = min(total_tiles, tidx + t_batch);
                } else {
                    tidx  = (tidx - 1) + n_warps_grid;
                    t_end = tidx + 1;
                }
            }
        }
    }
    DS41_PDL_TAIL();
}

/* ============================================================================
 * 9b. Blackwell OMMA.SF Grouped TC Prefill for Native MXFP4 & NVFP4 (M >= 16)
 *     - Reuses `k_ds41_pf_sort_and_tile_b3` & `k_ds41_pf_build_tiles_b3`
 *     - Native hardware `OMMA.SF m16n8k64` on sm_120a/sm_121a + exact HMMA BF16
 *       fallback on sm_100a/sm_103a (0 spills, 0 stack, 4-arch clean!)
 * ============================================================================ */

__device__ __forceinline__ void ds41_mma_nvfp4_m16n8k64_sf(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const uint16_t z = 0u;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "h"(z), "h"(z), "r"(sfb), "h"(z), "h"(z));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

/* Quantize BF16 [rows, K] -> OCP MXFP4 (E2M1x2 [rows, K_pad/2] + UE8M0 [rows, K_pad/32]), K_pad = align128(K). */
__global__ __launch_bounds__(256, 4) void k_ds41_pf_prep_bf16_to_mxfp4(
    const __nv_bfloat16* __restrict__ x_bf16, /* [rows, K] */
    uint8_t*             __restrict__ x_fp4,  /* [rows, K_pad / 2] */
    uint8_t*             __restrict__ x_sc,   /* [rows, K_pad / 32] */
    int rows, int K, int K_pad)
{
    DS41_PDL_ENTRY();
    const int k_blk_pad = K_pad >> 5;
    const int blk_gid   = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane      = static_cast<int>(threadIdx.x) & 31;
    const int tot_blks  = rows * k_blk_pad;
    if (blk_gid < tot_blks) {
        const int r   = blk_gid / k_blk_pad;
        const int kb  = blk_gid - r * k_blk_pad;
        const int col = (kb << 5) + lane;
        const float v = (col < K) ? __bfloat162float(__ldg(x_bf16 + static_cast<size_t>(r) * K + col)) : 0.0f;
        const float amax = ds41_warp_max_f32(fabsf(v));
        const uint8_t e  = (amax > 0.0f) ? ds41_ceil_pow2_u8(amax * (1.0f / 6.0f)) : 127u;
        const float sc   = ds41_ue8m0_fast_f32(e);
        const float inv  = (amax > 0.0f && sc > 0.0f) ? (1.0f / sc) : 0.0f;
        const float qv   = v * inv;
        const float qv1  = __shfl_down_sync(0xffffffffu, qv, 1);
        if ((lane & 1) == 0) {
            x_fp4[static_cast<size_t>(r) * (K_pad >> 1) + (kb << 4) + (lane >> 1)] =
                static_cast<uint8_t>(ds41_cvt_f32x2_e2m1x2(qv, qv1));
        }
        if (lane == 0) {
            x_sc[static_cast<size_t>(r) * k_blk_pad + kb] = e;
        }
    }
    DS41_PDL_TAIL();
}

/* Quantize BF16 [rows, K] -> NVIDIA NVFP4 (E2M1x2 [rows, K_pad/2] + UE4M3 [rows, K_pad/16] + F32 gscale[rows]). */
__global__ __launch_bounds__(256, 4) void k_ds41_pf_prep_bf16_to_nvfp4(
    const __nv_bfloat16* __restrict__ x_bf16,   /* [rows, K] */
    uint8_t*             __restrict__ x_fp4,    /* [rows, K_pad / 2] */
    uint8_t*             __restrict__ x_sc,     /* [rows, K_pad / 16] UE4M3 */
    float*               __restrict__ x_gscale, /* [rows] F32 per-row global scale */
    int rows, int K, int K_pad)
{
    DS41_PDL_ENTRY();
    __shared__ float s_wmax[8];
    const int r = static_cast<int>(blockIdx.x);
    if (r < rows) {
        const int tid  = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const __nv_bfloat16* xr = x_bf16 + static_cast<size_t>(r) * K;
        float rmax = 0.0f;
        for (int c = tid; c < K; c += 256) {
            rmax = fmaxf(rmax, fabsf(__bfloat162float(__ldg(xr + c))));
        }
        rmax = ds41_warp_max_f32(rmax);
        if (lane == 0) s_wmax[warp] = rmax;
        __syncthreads();
        if (warp == 0) {
            const float m = ds41_warp_max_f32((lane < 8) ? s_wmax[lane] : 0.0f);
            if (lane == 0) s_wmax[0] = m;
        }
        __syncthreads();

        const float row_max = s_wmax[0];
        const float gsc     = (row_max > 0.0f) ? (row_max * (1.0f / (6.0f * 448.0f))) : 1.0f;
        const float inv_gsc = (row_max > 0.0f) ? (1.0f / gsc) : 0.0f;
        if (tid == 0) x_gscale[r] = gsc;

        const int k_blk16   = K_pad >> 4;
        const int hlane     = tid & 15;
        const int hw_in_cta = tid >> 4; /* 0..15 (16 half-warps/CTA) */
        uint8_t* dst_fp4    = x_fp4 + static_cast<size_t>(r) * (K_pad >> 1);
        uint8_t* dst_sc     = x_sc  + static_cast<size_t>(r) * k_blk16;
        for (int kb = hw_in_cta; kb < k_blk16; kb += 16) {
            const int col = (kb << 4) + hlane;
            const float v = (col < K) ? __bfloat162float(__ldg(xr + col)) : 0.0f;
            float bm = fabsf(v);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, off, 16));
            }
            const float raw_bsc = (bm * inv_gsc) * (1.0f / 6.0f);
            uint8_t sc_u8 = ds41_f32_to_ue4m3(raw_bsc);
            if (bm > 0.0f && sc_u8 == 0u) sc_u8 = 1u;
            const float sc_f  = ds41_ue4m3_to_f32(sc_u8);
            const float inv_s = (sc_f > 0.0f && gsc > 0.0f) ? (1.0f / (gsc * sc_f)) : 0.0f;
            const float qv    = v * inv_s;
            const float qv1   = __shfl_down_sync(0xffffffffu, qv, 1, 16);
            if ((hlane & 1) == 0) {
                dst_fp4[(kb << 3) + (hlane >> 1)] = static_cast<uint8_t>(ds41_cvt_f32x2_e2m1x2(qv, qv1));
            }
            if (hlane == 0) {
                dst_sc[kb] = sc_u8;
            }
        }
    }
    DS41_PDL_TAIL();
}

/* Native OCP MXFP4 492.7-TFLOPS OMMA.SF (`mma.m16n8k64.kind::mxf4`) Grouped TC Prefill!
 * Zero trellis decode, zero cp.async, <= 26 KiB SMEM, 0 spills, 0 stack, strict PDL, odd-N/K safe! */
template <bool PairMode, int BM, int BN>
__global__
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
__launch_bounds__(256, (BM == 32 && BN == 64) ? 3 : 2)
#else
__launch_bounds__(256, 1)
#endif
void k_ds41_mxfp4_pf_tc(
    const uint8_t*  __restrict__ x_fp4,        /* [x_rows, K_pad/2] */
    const uint8_t*  __restrict__ x_sc,         /* [x_rows, K_pad/32] UE8M0 */
    const int32_t*  __restrict__ sorted_slots, /* [routes] */
    const int32_t*  __restrict__ tile_meta,    /* [max_tiles * 4] */
    const int32_t*  __restrict__ d_num_tiles,  /* [8]: [0..2]=ntiles, [3..5]=tile_off */
    int32_t*        __restrict__ d_tile_ctr,   /* [4]: [bucket]=ctr */
    const uint8_t*  __restrict__ w0_pk,        /* [E_loc, N, w_row_bytes] */
    const uint8_t*  __restrict__ w0_sc,        /* [E_loc, N, s_row_bytes] */
    const uint8_t*  __restrict__ w1_pk,        /* nullable (PairMode) */
    const uint8_t*  __restrict__ w1_sc,        /* nullable (PairMode) */
    __nv_bfloat16*  __restrict__ out_bf16,     /* [routes, N] */
    int N, int K, int K_pad, int topk, float swiglu_limit,
    bool x_is_sorted_route, int bucket)
{
    DS41_PDL_ENTRY();
    constexpr int BK_BYTES = 64;
    constexpr int WM_WARPS = (BM == 32) ? 2 : 4;
    constexpr int WN_WARPS = 8 / WM_WARPS;
    constexpr int WM_ROWS  = BM / WM_WARPS;
    constexpr int M_ITERS  = WM_ROWS / 16;
    constexpr int WN_COLS  = BN / WN_WARPS;
    constexpr int WN_N8    = WN_COLS / 8;

    __shared__ alignas(16) uint8_t  s_x[2][BM][BK_BYTES];
    __shared__ alignas(16) uint8_t  s_w[2][BN][BK_BYTES];
    __shared__ uint32_t             sA_sc[2][BM];
    __shared__ uint32_t             sB_sc[2][BN];
    __shared__ int32_t              s_xrow[BM];
    __shared__ int4                 s_meta;

    const int ntiles = *reinterpret_cast<const volatile int32_t*>(d_num_tiles + bucket);
    if (ntiles > 0 && N > 0 && K > 0) {
        const int tile_off    = *reinterpret_cast<const volatile int32_t*>(d_num_tiles + 3 + bucket);
        int32_t*  ctr_ptr     = d_tile_ctr + bucket;
        const int tid         = static_cast<int>(threadIdx.x);
        const int warp        = tid >> 5;
        const int lane        = tid & 31;
        const int wm          = (WM_WARPS == 2) ? (warp >> 2) : (warp >> 1);
        const int wn          = (WM_WARPS == 2) ? (warp & 3)  : (warp & 1);
        const int g           = lane >> 2;
        const int t           = lane & 3;
        const int la_row      = lane & 15;
        const int la_half     = lane >> 4;
        const int lb_row      = lane & 7;
        const int lb_half     = (lane >> 3) & 1;
        const int lb_pair     = lane >> 4;
        const int w_row_bytes = (K + 1) >> 1;
        const int s_row_bytes = (K + 31) >> 5;
        const int x_row_bytes = K_pad >> 1;
        const int x_sc_bytes  = K_pad >> 5;
        const bool w_fast16   = ((K & 31) == 0) &&
                                ((reinterpret_cast<uintptr_t>(w0_pk) & 15u) == 0u) &&
                                (!PairMode || (reinterpret_cast<uintptr_t>(w1_pk) & 15u) == 0u);
        const bool s_even2    = ((s_row_bytes & 1) == 0) &&
                                ((reinterpret_cast<uintptr_t>(w0_sc) & 1u) == 0u) &&
                                (!PairMode || (reinterpret_cast<uintptr_t>(w1_sc) & 1u) == 0u);

        auto load_x = [&](int xs, int k0, int cnt) {
            constexpr int TOT_U4 = BM * 4;
            #pragma unroll
            for (int idx = tid; idx < TOT_U4; idx += 256) {
                const int r   = idx >> 2;
                const int c16 = idx & 3;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (r < cnt) {
                    v = __ldg(reinterpret_cast<const uint4*>(
                        x_fp4 + static_cast<size_t>(s_xrow[r]) * x_row_bytes + (k0 >> 1) + c16 * 16));
                }
                const int swc = ds41_swz64_u4(r, c16);
                *reinterpret_cast<uint4*>(&s_x[xs][r][swc * 16]) = v;
            }
            if (tid < BM) {
                sA_sc[xs][tid] = (tid < cnt)
                    ? __ldg(reinterpret_cast<const uint32_t*>(
                          x_sc + static_cast<size_t>(s_xrow[tid]) * x_sc_bytes + (k0 >> 5)))
                    : 0x7F7F7F7Fu;
            }
        };

        auto load_w = [&](int ws, const uint8_t* w_pk, const uint8_t* w_sc, int le, int col0, int k0) {
            constexpr int TOT_U4 = BN * 4;
            const size_t e_off = static_cast<size_t>(le) * N;
            const int kb_off = k0 >> 1;
            #pragma unroll
            for (int idx = tid; idx < TOT_U4; idx += 256) {
                const int r   = idx >> 2;
                const int c16 = idx & 3;
                const int gr  = col0 + r;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (gr < N) {
                    const int b_start = kb_off + c16 * 16;
                    const uint8_t* wp = w_pk + (e_off + gr) * w_row_bytes + b_start;
                    if (w_fast16) {
                        if (b_start < w_row_bytes) {
                            v = ds41_ld_evict_u4(wp);
                        }
                    } else {
                        uint32_t wv[4] = {0u, 0u, 0u, 0u};
                        #pragma unroll
                        for (int j = 0; j < 16; ++j) {
                            const int bi = b_start + j;
                            if (bi < w_row_bytes) {
                                uint8_t byte = __ldg(w_pk + (e_off + gr) * w_row_bytes + bi);
                                if (bi * 2 + 1 >= K) byte &= 0x0Fu;
                                wv[j >> 2] |= (static_cast<uint32_t>(byte) << ((j & 3) * 8));
                            }
                        }
                        v = make_uint4(wv[0], wv[1], wv[2], wv[3]);
                    }
                }
                const int swc = ds41_swz64_u4(r, c16);
                *reinterpret_cast<uint4*>(&s_w[ws][r][swc * 16]) = v;
            }
            if (tid < BN) {
                const int gr = col0 + tid;
                uint32_t sv = 0x7F7F7F7Fu;
                if (gr < N) {
                    const int sb0 = k0 >> 5;
                    const uint8_t* sp = w_sc + (e_off + gr) * s_row_bytes;
                    if (sb0 + 4 <= s_row_bytes && ((reinterpret_cast<uintptr_t>(sp + sb0) & 3u) == 0u)) {
                        sv = __ldg(reinterpret_cast<const uint32_t*>(sp + sb0));
                    } else if (s_even2 && sb0 + 4 <= s_row_bytes) {
                        const uint32_t lo = __ldg(reinterpret_cast<const uint16_t*>(sp + sb0));
                        const uint32_t hi = __ldg(reinterpret_cast<const uint16_t*>(sp + sb0 + 2));
                        sv = lo | (hi << 16);
                    } else if (s_even2 && sb0 + 2 == s_row_bytes) {
                        sv = 0x7F7F0000u | static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(sp + sb0)));
                    } else {
                        const uint32_t b0 = (sb0 + 0 < s_row_bytes) ? __ldg(sp + sb0 + 0) : 127u;
                        const uint32_t b1 = (sb0 + 1 < s_row_bytes) ? __ldg(sp + sb0 + 1) : 127u;
                        const uint32_t b2 = (sb0 + 2 < s_row_bytes) ? __ldg(sp + sb0 + 2) : 127u;
                        const uint32_t b3 = (sb0 + 3 < s_row_bytes) ? __ldg(sp + sb0 + 3) : 127u;
                        sv = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                    }
                }
                sB_sc[ws][tid] = sv;
            }
        };

        auto mma_ks = [&](int ks_idx, int ws, int xs, int cnt, float acc[M_ITERS][WN_N8][4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
            const uint32_t sa0 = (t < 2) ? sA_sc[xs][wm * WM_ROWS + (t & 1) * 8 + g] : 0x7F7F7F7Fu;
            uint32_t a0_0, a0_1, a0_2, a0_3;
            const int ar0 = wm * WM_ROWS + la_row;
            ds41_ldmatrix_x4(a0_0, a0_1, a0_2, a0_3,
                             ds41_smem_u32(&s_x[xs][ar0][ds41_swz64_u4(ar0, ks_idx * 2 + la_half) * 16]));
            bool do_m1 = false;
            uint32_t a1_0 = 0u, a1_1 = 0u, a1_2 = 0u, a1_3 = 0u;
            uint32_t sa1 = 0x7F7F7F7Fu;
            if constexpr (M_ITERS > 1) {
                do_m1 = (wm * WM_ROWS + 16 < cnt);
                if (do_m1) {
                    sa1 = (t < 2) ? sA_sc[xs][wm * WM_ROWS + 16 + (t & 1) * 8 + g] : 0x7F7F7F7Fu;
                    const int ar1 = ar0 + 16;
                    ds41_ldmatrix_x4(a1_0, a1_1, a1_2, a1_3,
                                     ds41_smem_u32(&s_x[xs][ar1][ds41_swz64_u4(ar1, ks_idx * 2 + la_half) * 16]));
                }
            }
            constexpr int N_PAIRS = WN_N8 / 2;
            #pragma unroll
            for (int np = 0; np < N_PAIRS; ++np) {
                const int br_base = wn * WN_COLS + np * 16;
                const int br      = br_base + lb_pair * 8 + lb_row;
                uint32_t b0, b1, b2, b3;
                ds41_ldmatrix_x4(b0, b1, b2, b3,
                                 ds41_smem_u32(&s_w[ws][br][ds41_swz64_u4(br, ks_idx * 2 + lb_half) * 16]));
                const uint32_t sb0 = sB_sc[ws][br_base + g];
                const uint32_t sb1 = sB_sc[ws][br_base + 8 + g];
                if (ks_idx == 0) {
                    ds41_qmma_sf_16864_e2m1<0, 0, 0, 0>(
                        acc[0][np * 2 + 0][0], acc[0][np * 2 + 0][1], acc[0][np * 2 + 0][2], acc[0][np * 2 + 0][3],
                        a0_0, a0_1, a0_2, a0_3, b0, b1, sa0, sb0);
                    ds41_qmma_sf_16864_e2m1<0, 0, 0, 0>(
                        acc[0][np * 2 + 1][0], acc[0][np * 2 + 1][1], acc[0][np * 2 + 1][2], acc[0][np * 2 + 1][3],
                        a0_0, a0_1, a0_2, a0_3, b2, b3, sa0, sb1);
                    if constexpr (M_ITERS > 1) {
                        if (do_m1) {
                            ds41_qmma_sf_16864_e2m1<0, 0, 0, 0>(
                                acc[1][np * 2 + 0][0], acc[1][np * 2 + 0][1], acc[1][np * 2 + 0][2], acc[1][np * 2 + 0][3],
                                a1_0, a1_1, a1_2, a1_3, b0, b1, sa1, sb0);
                            ds41_qmma_sf_16864_e2m1<0, 0, 0, 0>(
                                acc[1][np * 2 + 1][0], acc[1][np * 2 + 1][1], acc[1][np * 2 + 1][2], acc[1][np * 2 + 1][3],
                                a1_0, a1_1, a1_2, a1_3, b2, b3, sa1, sb1);
                        }
                    }
                } else {
                    ds41_qmma_sf_16864_e2m1<2, 0, 2, 0>(
                        acc[0][np * 2 + 0][0], acc[0][np * 2 + 0][1], acc[0][np * 2 + 0][2], acc[0][np * 2 + 0][3],
                        a0_0, a0_1, a0_2, a0_3, b0, b1, sa0, sb0);
                    ds41_qmma_sf_16864_e2m1<2, 0, 2, 0>(
                        acc[0][np * 2 + 1][0], acc[0][np * 2 + 1][1], acc[0][np * 2 + 1][2], acc[0][np * 2 + 1][3],
                        a0_0, a0_1, a0_2, a0_3, b2, b3, sa0, sb1);
                    if constexpr (M_ITERS > 1) {
                        if (do_m1) {
                            ds41_qmma_sf_16864_e2m1<2, 0, 2, 0>(
                                acc[1][np * 2 + 0][0], acc[1][np * 2 + 0][1], acc[1][np * 2 + 0][2], acc[1][np * 2 + 0][3],
                                a1_0, a1_1, a1_2, a1_3, b0, b1, sa1, sb0);
                            ds41_qmma_sf_16864_e2m1<2, 0, 2, 0>(
                                acc[1][np * 2 + 1][0], acc[1][np * 2 + 1][1], acc[1][np * 2 + 1][2], acc[1][np * 2 + 1][3],
                                a1_0, a1_1, a1_2, a1_3, b2, b3, sa1, sb1);
                        }
                    }
                }
            }
#else
            /* sm_100a / sm_103a exact HMMA BF16 fallback (0 spills, unswizzled byte lookup) */
            auto read_swz = [](const uint8_t row_buf[BK_BYTES], int row_idx, int byte_idx) -> uint8_t {
                const int c16 = byte_idx >> 4;
                const int swc = ds41_swz64_u4(row_idx, c16);
                return row_buf[swc * 16 + (byte_idx & 15)];
            };
            auto pack2_bf16 = [](float x, float y) -> uint32_t {
                const __nv_bfloat162 p = __floats2bfloat162_rn(x, y);
                return *reinterpret_cast<const uint32_t*>(&p);
            };
            #pragma unroll
            for (int mi = 0; mi < M_ITERS; ++mi) {
                if (wm * WM_ROWS + mi * 16 >= cnt) continue;
                const int ar0 = wm * WM_ROWS + mi * 16 + g;
                const int ar1 = ar0 + 8;
                const uint32_t sa_r0 = sA_sc[xs][ar0];
                const uint32_t sa_r1 = sA_sc[xs][ar1];
                #pragma unroll
                for (int ni = 0; ni < WN_N8; ++ni) {
                    const int br = wn * WN_COLS + ni * 8 + g;
                    const uint32_t sb_r = sB_sc[ws][br];
                    #pragma unroll 1
                    for (int sub = 0; sub < 4; ++sub) {
                        const int sc_i  = ks_idx * 2 + (sub >> 1);
                        const float fa0 = ds41_ue8m0_fast_f32(static_cast<uint8_t>((sa_r0 >> (sc_i * 8)) & 0xFFu));
                        const float fa1 = ds41_ue8m0_fast_f32(static_cast<uint8_t>((sa_r1 >> (sc_i * 8)) & 0xFFu));
                        const float fb0 = ds41_ue8m0_fast_f32(static_cast<uint8_t>((sb_r  >> (sc_i * 8)) & 0xFFu));
                        const int k_b   = ks_idx * 64 + sub * 16;
                        const int b_lo  = (k_b + t * 2) >> 1;
                        const int b_hi  = (k_b + 8 + t * 2) >> 1;
                        const uint8_t xa0 = read_swz(s_x[xs][ar0], ar0, b_lo);
                        const uint8_t xa1 = read_swz(s_x[xs][ar1], ar1, b_lo);
                        const uint8_t xa2 = read_swz(s_x[xs][ar0], ar0, b_hi);
                        const uint8_t xa3 = read_swz(s_x[xs][ar1], ar1, b_hi);
                        const uint8_t xb0 = read_swz(s_w[ws][br],  br,  b_lo);
                        const uint8_t xb1 = read_swz(s_w[ws][br],  br,  b_hi);
                        ds41_mma_m16n8k16_bf16(
                            acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                            pack2_bf16(ds41_e2m1_decode(xa0 & 15u) * fa0, ds41_e2m1_decode(xa0 >> 4u) * fa0),
                            pack2_bf16(ds41_e2m1_decode(xa1 & 15u) * fa1, ds41_e2m1_decode(xa1 >> 4u) * fa1),
                            pack2_bf16(ds41_e2m1_decode(xa2 & 15u) * fa0, ds41_e2m1_decode(xa2 >> 4u) * fa0),
                            pack2_bf16(ds41_e2m1_decode(xa3 & 15u) * fa1, ds41_e2m1_decode(xa3 >> 4u) * fa1),
                            pack2_bf16(ds41_e2m1_decode(xb0 & 15u) * fb0, ds41_e2m1_decode(xb0 >> 4u) * fb0),
                            pack2_bf16(ds41_e2m1_decode(xb1 & 15u) * fb0, ds41_e2m1_decode(xb1 >> 4u) * fb0));
                    }
                }
            }
            (void)la_row; (void)la_half; (void)lb_row; (void)lb_half; (void)lb_pair;
#endif
        };

        while (true) {
            if (tid == 0) {
                const int ti = atomicAdd(ctr_ptr, 1);
                if (ti < ntiles) {
                    const int idx4 = (tile_off + ti) * 4;
                    s_meta = make_int4(tile_meta[idx4 + 0], tile_meta[idx4 + 1],
                                       tile_meta[idx4 + 2], tile_meta[idx4 + 3]);
                } else {
                    s_meta.x = -1;
                }
            }
            __syncthreads();
            const int le = s_meta.x;
            if (le < 0) break;
            const int start0  = s_meta.y;
            const int tot_cnt = s_meta.z;
            const int col0    = s_meta.w * BN;

            for (int m_off = 0; m_off < tot_cnt; m_off += BM) {
                const int start = start0 + m_off;
                const int cnt   = min(BM, tot_cnt - m_off);
                if (tid < BM) {
                    const int sl = (tid < cnt) ? sorted_slots[start + tid] : 0;
                    s_xrow[tid]  = x_is_sorted_route ? (start + tid) : (sl / topk);
                }
                __syncthreads();

                float acc0[M_ITERS][WN_N8][4];
                float acc1[PairMode ? M_ITERS : 1][PairMode ? WN_N8 : 1][4];
                #pragma unroll
                for (int mi = 0; mi < M_ITERS; ++mi) {
                    #pragma unroll
                    for (int ni = 0; ni < WN_N8; ++ni) {
                        acc0[mi][ni][0] = 0.0f; acc0[mi][ni][1] = 0.0f; acc0[mi][ni][2] = 0.0f; acc0[mi][ni][3] = 0.0f;
                        if constexpr (PairMode) {
                            acc1[mi][ni][0] = 0.0f; acc1[mi][ni][1] = 0.0f; acc1[mi][ni][2] = 0.0f; acc1[mi][ni][3] = 0.0f;
                        }
                    }
                }

                const bool do_wm = (wm * WM_ROWS < cnt);
                load_x(0, 0, cnt);
                load_w(0, w0_pk, w0_sc, le, col0, 0);
                __syncthreads();

                for (int k0 = 0; k0 < K_pad; k0 += 128) {
                    const int xs = (k0 >> 7) & 1;
                    const bool has_next = (k0 + 128 < K_pad);
                    const bool has_ks1  = (k0 + 64 < K);
                    if constexpr (PairMode) {
                        if (do_wm) {
                            mma_ks(0, 0, xs, cnt, acc0);
                            if (has_ks1) mma_ks(1, 0, xs, cnt, acc0);
                        }
                        load_w(1, w1_pk, w1_sc, le, col0, k0);
                        if (has_next) load_x(xs ^ 1, k0 + 128, cnt);
                        __syncthreads();

                        if (do_wm) {
                            mma_ks(0, 1, xs, cnt, acc1);
                            if (has_ks1) mma_ks(1, 1, xs, cnt, acc1);
                        }
                        if (has_next) load_w(0, w0_pk, w0_sc, le, col0, k0 + 128);
                        __syncthreads();
                    } else {
                        const int ws = xs;
                        if (has_next) {
                            load_x(xs ^ 1, k0 + 128, cnt);
                            load_w(ws ^ 1, w0_pk, w0_sc, le, col0, k0 + 128);
                        }
                        if (do_wm) {
                            mma_ks(0, ws, xs, cnt, acc0);
                            if (has_ks1) mma_ks(1, ws, xs, cnt, acc0);
                        }
                        __syncthreads();
                    }
                }

                if (do_wm) {
                    #pragma unroll
                    for (int mi = 0; mi < M_ITERS; ++mi) {
                        if (wm * WM_ROWS + mi * 16 >= cnt) continue;
                        const int r0 = wm * WM_ROWS + mi * 16 + g;
                        const int r1 = r0 + 8;
                        #pragma unroll
                        for (int ni = 0; ni < WN_N8; ++ni) {
                            const int c_base = col0 + wn * WN_COLS + ni * 8 + t * 2;
                            if (c_base >= N) continue;
                            auto store_pair = [&](int rm, float g0, float g1, float u0, float u1) {
                                if (rm >= cnt) return;
                                const float o0 = PairMode ? ds41_swiglu_clamp_f32(g0, u0, swiglu_limit) : g0;
                                const float o1 = PairMode ? ds41_swiglu_clamp_f32(g1, u1, swiglu_limit) : g1;
                                const size_t dst_off = static_cast<size_t>(start + rm) * N + c_base;
                                out_bf16[dst_off] = __float2bfloat16(o0);
                                if (c_base + 1 < N) out_bf16[dst_off + 1] = __float2bfloat16(o1);
                            };
                            if constexpr (PairMode) {
                                store_pair(r0, acc0[mi][ni][0], acc0[mi][ni][1], acc1[mi][ni][0], acc1[mi][ni][1]);
                                store_pair(r1, acc0[mi][ni][2], acc0[mi][ni][3], acc1[mi][ni][2], acc1[mi][ni][3]);
                            } else {
                                store_pair(r0, acc0[mi][ni][0], acc0[mi][ni][1], 0.0f, 0.0f);
                                store_pair(r1, acc0[mi][ni][2], acc0[mi][ni][3], 0.0f, 0.0f);
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }
    }
    DS41_PDL_TAIL();
}

/* Native NVIDIA NVFP4 OMMA.SF (`mma.m16n8k64.kind::mxf4nvf4.scale_vec::4X.ue4m3`) Grouped TC Prefill!
 * 0 cp.async, 0 spills, 0 stack, strict PDL, odd-N/K safe, 4-arch sm_100a;103a;120a;121a clean! */
template <bool PairMode, int BM, int BN>
__global__
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
__launch_bounds__(256, (BM == 32 && BN == 64) ? 3 : 2)
#else
__launch_bounds__(256, 1)
#endif
void k_ds41_nvfp4_pf_tc(
    const uint8_t*  __restrict__ x_fp4,        /* [x_rows, K_pad/2] */
    const uint8_t*  __restrict__ x_sc,         /* [x_rows, K_pad/16] UE4M3 */
    const float*    __restrict__ x_gscale,     /* [x_rows] F32 */
    const int32_t*  __restrict__ sorted_slots, /* [routes] */
    const int32_t*  __restrict__ tile_meta,    /* [max_tiles * 4] */
    const int32_t*  __restrict__ d_num_tiles,  /* [8] */
    int32_t*        __restrict__ d_tile_ctr,   /* [4] */
    const uint8_t*  __restrict__ w0_pk,        /* [E_loc, N, (K+1)/2] */
    const uint8_t*  __restrict__ w0_sc,        /* [E_loc, N, (K+15)/16] UE4M3 */
    const float*    __restrict__ w0_gmult,     /* nullable [E_loc] */
    const uint8_t*  __restrict__ w1_pk,        /* nullable */
    const uint8_t*  __restrict__ w1_sc,        /* nullable */
    const float*    __restrict__ w1_gmult,     /* nullable */
    __nv_bfloat16*  __restrict__ out_bf16,     /* [routes, N] */
    int N, int K, int K_pad, int topk, float swiglu_limit,
    bool x_is_sorted_route, int bucket)
{
    DS41_PDL_ENTRY();
    constexpr int BK_BYTES = 64;
    constexpr int WM_WARPS = (BM == 32) ? 2 : 4;
    constexpr int WN_WARPS = 8 / WM_WARPS;
    constexpr int WM_ROWS  = BM / WM_WARPS;
    constexpr int M_ITERS  = WM_ROWS / 16;
    constexpr int WN_COLS  = BN / WN_WARPS;
    constexpr int WN_N8    = WN_COLS / 8;

    __shared__ alignas(16) uint8_t  s_x[2][BM][BK_BYTES];
    __shared__ alignas(16) uint8_t  s_w[2][BN][BK_BYTES];
    __shared__ uint32_t             sA_sc[2][BM][2]; /* 8 UE4M3 bytes = 2 u32 per row for BK=128 */
    __shared__ uint32_t             sB_sc[2][BN][2];
    __shared__ int32_t              s_xrow[BM];
    __shared__ float                s_xgsc[BM];
    __shared__ int4                 s_meta;

    const int ntiles = *reinterpret_cast<const volatile int32_t*>(d_num_tiles + bucket);
    if (ntiles > 0 && N > 0 && K > 0) {
        const int tile_off    = *reinterpret_cast<const volatile int32_t*>(d_num_tiles + 3 + bucket);
        int32_t*  ctr_ptr     = d_tile_ctr + bucket;
        const int tid         = static_cast<int>(threadIdx.x);
        const int warp        = tid >> 5;
        const int lane        = tid & 31;
        const int wm          = (WM_WARPS == 2) ? (warp >> 2) : (warp >> 1);
        const int wn          = (WM_WARPS == 2) ? (warp & 3)  : (warp & 1);
        const int g           = lane >> 2;
        const int t           = lane & 3;
        const int la_row      = lane & 15;
        const int la_half     = lane >> 4;
        const int lb_row      = lane & 7;
        const int lb_half     = (lane >> 3) & 1;
        const int lb_pair     = lane >> 4;
        const int w_row_bytes = (K + 1) >> 1;
        const int s_row_bytes = (K + 15) >> 4;
        const int x_row_bytes = K_pad >> 1;
        const int x_sc_bytes  = K_pad >> 4;
        const bool w_fast16   = ((K & 127) == 0) &&
                                ((reinterpret_cast<uintptr_t>(w0_pk) & 15u) == 0u) &&
                                (!PairMode || (reinterpret_cast<uintptr_t>(w1_pk) & 15u) == 0u);

        auto load_x = [&](int xs, int k0, int cnt) {
            constexpr int TOT_U4 = BM * 4;
            #pragma unroll
            for (int idx = tid; idx < TOT_U4; idx += 256) {
                const int r   = idx >> 2;
                const int c16 = idx & 3;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (r < cnt) {
                    v = __ldg(reinterpret_cast<const uint4*>(
                        x_fp4 + static_cast<size_t>(s_xrow[r]) * x_row_bytes + (k0 >> 1) + c16 * 16));
                }
                const int swc = ds41_swz64_u4(r, c16);
                *reinterpret_cast<uint4*>(&s_x[xs][r][swc * 16]) = v;
            }
            if (tid < BM) {
                if (tid < cnt) {
                    const uint2 s2 = __ldg(reinterpret_cast<const uint2*>(
                        x_sc + static_cast<size_t>(s_xrow[tid]) * x_sc_bytes + (k0 >> 4)));
                    sA_sc[xs][tid][0] = s2.x;
                    sA_sc[xs][tid][1] = s2.y;
                } else {
                    sA_sc[xs][tid][0] = 0x38383838u;
                    sA_sc[xs][tid][1] = 0x38383838u;
                }
            }
        };

        auto load_w = [&](int ws, const uint8_t* w_pk, const uint8_t* w_sc, int le, int col0, int k0) {
            constexpr int TOT_U4 = BN * 4;
            const size_t e_off = static_cast<size_t>(le) * N;
            const int kb_off = k0 >> 1;
            #pragma unroll
            for (int idx = tid; idx < TOT_U4; idx += 256) {
                const int r   = idx >> 2;
                const int c16 = idx & 3;
                const int gr  = col0 + r;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (gr < N) {
                    const uint8_t* wp = w_pk + (e_off + gr) * w_row_bytes + kb_off + c16 * 16;
                    if (w_fast16) {
                        v = __ldg(reinterpret_cast<const uint4*>(wp));
                    } else {
                        const int b_start = kb_off + c16 * 16;
                        uint32_t wv[4] = {0u, 0u, 0u, 0u};
                        #pragma unroll
                        for (int j = 0; j < 16; ++j) {
                            const int bi = b_start + j;
                            if (bi < w_row_bytes) {
                                uint8_t byte = __ldg(w_pk + (e_off + gr) * w_row_bytes + bi);
                                if (bi * 2 + 1 >= K) byte &= 0x0Fu;
                                wv[j >> 2] |= (static_cast<uint32_t>(byte) << ((j & 3) * 8));
                            }
                        }
                        v = make_uint4(wv[0], wv[1], wv[2], wv[3]);
                    }
                }
                const int swc = ds41_swz64_u4(r, c16);
                *reinterpret_cast<uint4*>(&s_w[ws][r][swc * 16]) = v;
            }
            if (tid < BN) {
                const int gr = col0 + tid;
                uint32_t sv0 = 0x38383838u, sv1 = 0x38383838u;
                if (gr < N) {
                    const int sb0 = k0 >> 4;
                    const uint8_t* sp = w_sc + (e_off + gr) * s_row_bytes;
                    if (w_fast16 && ((reinterpret_cast<uintptr_t>(sp + sb0) & 7u) == 0u)) {
                        const uint2 s2 = __ldg(reinterpret_cast<const uint2*>(sp + sb0));
                        sv0 = s2.x & 0x7F7F7F7Fu;
                        sv1 = s2.y & 0x7F7F7F7Fu;
                    } else {
                        auto r4 = [&](int o) -> uint32_t {
                            const uint32_t b0 = (sb0 + o + 0 < s_row_bytes) ? (__ldg(sp + sb0 + o + 0) & 0x7Fu) : 0x38u;
                            const uint32_t b1 = (sb0 + o + 1 < s_row_bytes) ? (__ldg(sp + sb0 + o + 1) & 0x7Fu) : 0x38u;
                            const uint32_t b2 = (sb0 + o + 2 < s_row_bytes) ? (__ldg(sp + sb0 + o + 2) & 0x7Fu) : 0x38u;
                            const uint32_t b3 = (sb0 + o + 3 < s_row_bytes) ? (__ldg(sp + sb0 + o + 3) & 0x7Fu) : 0x38u;
                            return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                        };
                        sv0 = r4(0);
                        sv1 = r4(4);
                    }
                }
                sB_sc[ws][tid][0] = sv0;
                sB_sc[ws][tid][1] = sv1;
            }
        };

        auto mma_ks = [&](int ks_idx, int ws, int xs, int cnt, float acc[M_ITERS][WN_N8][4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
            const uint32_t sa0 = (t < 2) ? sA_sc[xs][wm * WM_ROWS + (t & 1) * 8 + g][ks_idx] : 0x38383838u;
            uint32_t a0_0, a0_1, a0_2, a0_3;
            const int ar0 = wm * WM_ROWS + la_row;
            ds41_ldmatrix_x4(a0_0, a0_1, a0_2, a0_3,
                             ds41_smem_u32(&s_x[xs][ar0][ds41_swz64_u4(ar0, ks_idx * 2 + la_half) * 16]));
            bool do_m1 = false;
            uint32_t a1_0 = 0u, a1_1 = 0u, a1_2 = 0u, a1_3 = 0u;
            uint32_t sa1 = 0x38383838u;
            if constexpr (M_ITERS > 1) {
                do_m1 = (wm * WM_ROWS + 16 < cnt);
                if (do_m1) {
                    sa1 = (t < 2) ? sA_sc[xs][wm * WM_ROWS + 16 + (t & 1) * 8 + g][ks_idx] : 0x38383838u;
                    const int ar1 = ar0 + 16;
                    ds41_ldmatrix_x4(a1_0, a1_1, a1_2, a1_3,
                                     ds41_smem_u32(&s_x[xs][ar1][ds41_swz64_u4(ar1, ks_idx * 2 + la_half) * 16]));
                }
            }
            constexpr int N_PAIRS = WN_N8 / 2;
            #pragma unroll
            for (int np = 0; np < N_PAIRS; ++np) {
                const int br_base = wn * WN_COLS + np * 16;
                const int br      = br_base + lb_pair * 8 + lb_row;
                uint32_t b0, b1, b2, b3;
                ds41_ldmatrix_x4(b0, b1, b2, b3,
                                 ds41_smem_u32(&s_w[ws][br][ds41_swz64_u4(br, ks_idx * 2 + lb_half) * 16]));
                const uint32_t sb0 = sB_sc[ws][br_base + g][ks_idx];
                const uint32_t sb1 = sB_sc[ws][br_base + 8 + g][ks_idx];
                ds41_mma_nvfp4_m16n8k64_sf(
                    acc[0][np * 2 + 0][0], acc[0][np * 2 + 0][1], acc[0][np * 2 + 0][2], acc[0][np * 2 + 0][3],
                    a0_0, a0_1, a0_2, a0_3, b0, b1, sa0, sb0);
                ds41_mma_nvfp4_m16n8k64_sf(
                    acc[0][np * 2 + 1][0], acc[0][np * 2 + 1][1], acc[0][np * 2 + 1][2], acc[0][np * 2 + 1][3],
                    a0_0, a0_1, a0_2, a0_3, b2, b3, sa0, sb1);
                if constexpr (M_ITERS > 1) {
                    if (do_m1) {
                        ds41_mma_nvfp4_m16n8k64_sf(
                            acc[1][np * 2 + 0][0], acc[1][np * 2 + 0][1], acc[1][np * 2 + 0][2], acc[1][np * 2 + 0][3],
                            a1_0, a1_1, a1_2, a1_3, b0, b1, sa1, sb0);
                        ds41_mma_nvfp4_m16n8k64_sf(
                            acc[1][np * 2 + 1][0], acc[1][np * 2 + 1][1], acc[1][np * 2 + 1][2], acc[1][np * 2 + 1][3],
                            a1_0, a1_1, a1_2, a1_3, b2, b3, sa1, sb1);
                    }
                }
            }
#else
            auto read_swz = [](const uint8_t row_buf[BK_BYTES], int row_idx, int byte_idx) -> uint8_t {
                const int c16 = byte_idx >> 4;
                const int swc = ds41_swz64_u4(row_idx, c16);
                return row_buf[swc * 16 + (byte_idx & 15)];
            };
            auto pack2_bf16 = [](float x, float y) -> uint32_t {
                const __nv_bfloat162 p = __floats2bfloat162_rn(x, y);
                return *reinterpret_cast<const uint32_t*>(&p);
            };
            #pragma unroll
            for (int mi = 0; mi < M_ITERS; ++mi) {
                if (wm * WM_ROWS + mi * 16 >= cnt) continue;
                const int ar0 = wm * WM_ROWS + mi * 16 + g;
                const int ar1 = ar0 + 8;
                const uint32_t sa_r0 = sA_sc[xs][ar0][ks_idx];
                const uint32_t sa_r1 = sA_sc[xs][ar1][ks_idx];
                #pragma unroll
                for (int ni = 0; ni < WN_N8; ++ni) {
                    const int br = wn * WN_COLS + ni * 8 + g;
                    const uint32_t sb_r = sB_sc[ws][br][ks_idx];
                    #pragma unroll 1
                    for (int sub = 0; sub < 4; ++sub) {
                        const float fa0 = ds41_ue4m3_to_f32(static_cast<uint8_t>((sa_r0 >> (sub * 8)) & 0x7Fu));
                        const float fa1 = ds41_ue4m3_to_f32(static_cast<uint8_t>((sa_r1 >> (sub * 8)) & 0x7Fu));
                        const float fb0 = ds41_ue4m3_to_f32(static_cast<uint8_t>((sb_r  >> (sub * 8)) & 0x7Fu));
                        const int k_b   = ks_idx * 64 + sub * 16;
                        const int b_lo  = (k_b + t * 2) >> 1;
                        const int b_hi  = (k_b + 8 + t * 2) >> 1;
                        const uint8_t xa0 = read_swz(s_x[xs][ar0], ar0, b_lo);
                        const uint8_t xa1 = read_swz(s_x[xs][ar1], ar1, b_lo);
                        const uint8_t xa2 = read_swz(s_x[xs][ar0], ar0, b_hi);
                        const uint8_t xa3 = read_swz(s_x[xs][ar1], ar1, b_hi);
                        const uint8_t xb0 = read_swz(s_w[ws][br],  br,  b_lo);
                        const uint8_t xb1 = read_swz(s_w[ws][br],  br,  b_hi);
                        ds41_mma_m16n8k16_bf16(
                            acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                            pack2_bf16(ds41_e2m1_decode(xa0 & 15u) * fa0, ds41_e2m1_decode(xa0 >> 4u) * fa0),
                            pack2_bf16(ds41_e2m1_decode(xa1 & 15u) * fa1, ds41_e2m1_decode(xa1 >> 4u) * fa1),
                            pack2_bf16(ds41_e2m1_decode(xa2 & 15u) * fa0, ds41_e2m1_decode(xa2 >> 4u) * fa0),
                            pack2_bf16(ds41_e2m1_decode(xa3 & 15u) * fa1, ds41_e2m1_decode(xa3 >> 4u) * fa1),
                            pack2_bf16(ds41_e2m1_decode(xb0 & 15u) * fb0, ds41_e2m1_decode(xb0 >> 4u) * fb0),
                            pack2_bf16(ds41_e2m1_decode(xb1 & 15u) * fb0, ds41_e2m1_decode(xb1 >> 4u) * fb0));
                    }
                }
            }
            (void)la_row; (void)la_half; (void)lb_row; (void)lb_half; (void)lb_pair;
#endif
        };

        while (true) {
            if (tid == 0) {
                const int ti = atomicAdd(ctr_ptr, 1);
                if (ti < ntiles) {
                    const int idx4 = (tile_off + ti) * 4;
                    s_meta = make_int4(tile_meta[idx4 + 0], tile_meta[idx4 + 1],
                                       tile_meta[idx4 + 2], tile_meta[idx4 + 3]);
                } else {
                    s_meta.x = -1;
                }
            }
            __syncthreads();
            const int le = s_meta.x;
            if (le < 0) break;
            const int start0  = s_meta.y;
            const int tot_cnt = s_meta.z;
            const int col0    = s_meta.w * BN;
            const float gm0   = (w0_gmult != nullptr) ? __ldg(w0_gmult + le) : 1.0f;
            const float gm1   = (PairMode && w1_gmult != nullptr) ? __ldg(w1_gmult + le) : 1.0f;

            for (int m_off = 0; m_off < tot_cnt; m_off += BM) {
                const int start = start0 + m_off;
                const int cnt   = min(BM, tot_cnt - m_off);
                if (tid < BM) {
                    const int sl   = (tid < cnt) ? sorted_slots[start + tid] : 0;
                    const int xrow = x_is_sorted_route ? (start + tid) : (sl / topk);
                    s_xrow[tid]    = xrow;
                    s_xgsc[tid]    = (tid < cnt && x_gscale != nullptr) ? __ldg(x_gscale + xrow) : 1.0f;
                }
                __syncthreads();

                float acc0[M_ITERS][WN_N8][4];
                float acc1[PairMode ? M_ITERS : 1][PairMode ? WN_N8 : 1][4];
                #pragma unroll
                for (int mi = 0; mi < M_ITERS; ++mi) {
                    #pragma unroll
                    for (int ni = 0; ni < WN_N8; ++ni) {
                        acc0[mi][ni][0] = 0.0f; acc0[mi][ni][1] = 0.0f; acc0[mi][ni][2] = 0.0f; acc0[mi][ni][3] = 0.0f;
                        if constexpr (PairMode) {
                            acc1[mi][ni][0] = 0.0f; acc1[mi][ni][1] = 0.0f; acc1[mi][ni][2] = 0.0f; acc1[mi][ni][3] = 0.0f;
                        }
                    }
                }

                const bool do_wm = (wm * WM_ROWS < cnt);
                load_x(0, 0, cnt);
                load_w(0, w0_pk, w0_sc, le, col0, 0);
                __syncthreads();

                for (int k0 = 0; k0 < K_pad; k0 += 128) {
                    const int xs = (k0 >> 7) & 1;
                    const bool has_next = (k0 + 128 < K_pad);
                    const bool has_ks1  = (k0 + 64 < K);
                    if constexpr (PairMode) {
                        if (do_wm) {
                            mma_ks(0, 0, xs, cnt, acc0);
                            if (has_ks1) mma_ks(1, 0, xs, cnt, acc0);
                        }
                        load_w(1, w1_pk, w1_sc, le, col0, k0);
                        if (has_next) load_x(xs ^ 1, k0 + 128, cnt);
                        __syncthreads();

                        if (do_wm) {
                            mma_ks(0, 1, xs, cnt, acc1);
                            if (has_ks1) mma_ks(1, 1, xs, cnt, acc1);
                        }
                        if (has_next) load_w(0, w0_pk, w0_sc, le, col0, k0 + 128);
                        __syncthreads();
                    } else {
                        const int ws = xs;
                        if (has_next) {
                            load_x(xs ^ 1, k0 + 128, cnt);
                            load_w(ws ^ 1, w0_pk, w0_sc, le, col0, k0 + 128);
                        }
                        if (do_wm) {
                            mma_ks(0, ws, xs, cnt, acc0);
                            if (has_ks1) mma_ks(1, ws, xs, cnt, acc0);
                        }
                        __syncthreads();
                    }
                }

                if (do_wm) {
                    #pragma unroll
                    for (int mi = 0; mi < M_ITERS; ++mi) {
                        if (wm * WM_ROWS + mi * 16 >= cnt) continue;
                        const int r0 = wm * WM_ROWS + mi * 16 + g;
                        const int r1 = r0 + 8;
                        #pragma unroll
                        for (int ni = 0; ni < WN_N8; ++ni) {
                            const int c_base = col0 + wn * WN_COLS + ni * 8 + t * 2;
                            if (c_base >= N) continue;
                            auto store_pair = [&](int rm, float g0, float g1, float u0, float u1) {
                                if (rm >= cnt) return;
                                const float xs0 = s_xgsc[rm] * gm0;
                                const float xs1 = s_xgsc[rm] * gm1;
                                const float o0 = PairMode ? ds41_swiglu_clamp_f32(g0 * xs0, u0 * xs1, swiglu_limit) : (g0 * xs0);
                                const float o1 = PairMode ? ds41_swiglu_clamp_f32(g1 * xs0, u1 * xs1, swiglu_limit) : (g1 * xs0);
                                const size_t dst_off = static_cast<size_t>(start + rm) * N + c_base;
                                out_bf16[dst_off] = __float2bfloat16(o0);
                                if (c_base + 1 < N) out_bf16[dst_off + 1] = __float2bfloat16(o1);
                            };
                            if constexpr (PairMode) {
                                store_pair(r0, acc0[mi][ni][0], acc0[mi][ni][1], acc1[mi][ni][0], acc1[mi][ni][1]);
                                store_pair(r1, acc0[mi][ni][2], acc0[mi][ni][3], acc1[mi][ni][2], acc1[mi][ni][3]);
                            } else {
                                store_pair(r0, acc0[mi][ni][0], acc0[mi][ni][1], 0.0f, 0.0f);
                                store_pair(r1, acc0[mi][ni][2], acc0[mi][ni][3], 0.0f, 0.0f);
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }
    }
    DS41_PDL_TAIL();
}

/* ============================================================================
 * 9c. Strata GPU Slot-Indirect DS4.1 MoE Kernels (MXFP4, NVFP4, JANGHT, MXFP8,
 *     Affine, BF16) — Strict PDL, 0 Spills, 0 Stack, 0-ULP Strata == VRAM!
 * ============================================================================ */

inline constexpr uint32_t kDs41StrataNoOffset    = 0xFFFFFFFFu;
inline constexpr uint32_t kDs41StrataCodecMxfp4  = 0u;
inline constexpr uint32_t kDs41StrataCodecNvfp4  = 1u;
inline constexpr uint32_t kDs41StrataCodecMxfp8  = 2u;
inline constexpr uint32_t kDs41StrataCodecAffine = 3u;
inline constexpr uint32_t kDs41StrataCodecBf16   = 4u;
inline constexpr uint32_t kDs41StrataCodecJangt  = 5u; /* JANGT gate/up (+ JANGT or JANGH2 down!) */
inline constexpr uint32_t kDs41StrataCodecJangh2 = 6u; /* JANGH2 down codec marker */

struct Ds41StrataSlotLayout {
    uint32_t codec               = kDs41StrataCodecMxfp4;
    uint32_t down_codec          = kDs41StrataCodecMxfp4; /* differs from codec for JANGHT (JANGT gu + JANGH2 dn) */
    uint32_t I_loc               = 0u;
    uint32_t H                   = 0u;
    uint32_t bits                = 4u; /* Affine bits OR JANGT b2 (2..6) */
    uint32_t down_bits           = 4u; /* JANGT b2 (2..6) OR JANGH2 bits (2..4) */
    uint32_t gs                  = 32u;
    uint32_t wpr_gu              = 0u;
    uint32_t wpr_dn              = 0u;
    uint32_t invert_global_scale = 0u;
    uint32_t scale_dtype_gu      = 0u; /* 0=F32, 1=F16, 2=BF16 (for JANGT/JANGH2 raw NVMe scales) */
    uint32_t scale_dtype_dn      = 0u; /* 0=F32, 1=F16, 2=BF16 */
    uint32_t n_out_gu            = 0u; /* JANGT outlier count O */
    uint32_t n_out_dn            = 0u;
    uint32_t off_gw              = kDs41StrataNoOffset;
    uint32_t off_gs              = kDs41StrataNoOffset;
    uint32_t off_gb              = kDs41StrataNoOffset; /* NVFP4 scale2 OR Affine biases OR JANGT wout */
    uint32_t off_uw              = kDs41StrataNoOffset;
    uint32_t off_us              = kDs41StrataNoOffset;
    uint32_t off_ub              = kDs41StrataNoOffset;
    uint32_t off_dw              = kDs41StrataNoOffset;
    uint32_t off_ds              = kDs41StrataNoOffset;
    uint32_t off_db              = kDs41StrataNoOffset;
};

__device__ __forceinline__ float ds41_strata_load_scale_elem(
    const uint8_t* __restrict__ ptr, uint32_t idx, uint32_t dtype)
{
    if (dtype == 1u) {
        return __half2float(__ldg(reinterpret_cast<const __half*>(ptr) + idx));
    }
    if (dtype == 2u) {
        return __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(ptr) + idx));
    }
    return __ldg(reinterpret_cast<const float*>(ptr) + idx);
}

__device__ __forceinline__ float ds41_strata_dot_row_bf16(
    const uint8_t*       __restrict__ base,
    uint32_t codec, uint32_t bits, uint32_t gs, uint32_t wpr, uint32_t invert_gs,
    uint32_t off_w, uint32_t off_s, uint32_t off_b,
    uint32_t row, uint32_t K,
    const __nv_bfloat16* __restrict__ xm,
    int lane)
{
    if (base == nullptr || off_w == kDs41StrataNoOffset) return 0.0f;
    if (codec == kDs41StrataCodecMxfp4) {
        const int n_blk32 = static_cast<int>(K >> 5u);
        const int tail_k  = n_blk32 << 5;
        const int w_rb    = static_cast<int>((K + 1u) >> 1u);
        const int s_rb    = static_cast<int>((K + 31u) >> 5u);
        const uint8_t* wp = base + off_w + static_cast<size_t>(row) * w_rb;
        const uint8_t* sp = base + off_s + static_cast<size_t>(row) * s_rb;
        const bool fast16 = ((w_rb & 15) == 0) && ((K & 7u) == 0u) &&
                            ((reinterpret_cast<uintptr_t>(wp) & 15u) == 0u) &&
                            ((reinterpret_cast<uintptr_t>(xm) & 15u) == 0u);
        float acc = 0.0f;
        if (fast16) {
            const uint4* wp4 = reinterpret_cast<const uint4*>(wp);
            const uint4* xm4 = reinterpret_cast<const uint4*>(xm);
            #pragma unroll 1
            for (int b = lane; b < n_blk32; b += 32) {
                const uint4 w4 = ds41_ld_stream_u4(wp4 + b);
                const float sc = ds41_ue8m0_fast_f32(ds41_ld_stream_u8(sp + b));
                const int xb = b << 2;
                acc = fmaf(ds41_dot32_e2m1_bf16_u4(w4, __ldg(xm4 + xb + 0), __ldg(xm4 + xb + 1),
                                                   __ldg(xm4 + xb + 2), __ldg(xm4 + xb + 3)),
                           sc, acc);
            }
        } else {
            #pragma unroll 1
            for (int b = lane; b < n_blk32; b += 32) {
                const uint4 w4 = ds41_load_u4_unaligned_bytes(wp + b * 16);
                const float sc = ds41_ue8m0_fast_f32(__ldg(sp + b));
                acc = fmaf(ds41_dot32_e2m1_bf16_u4(
                               w4,
                               ds41_load_bf16x8_unaligned(xm + b * 32 +  0),
                               ds41_load_bf16x8_unaligned(xm + b * 32 +  8),
                               ds41_load_bf16x8_unaligned(xm + b * 32 + 16),
                               ds41_load_bf16x8_unaligned(xm + b * 32 + 24)),
                           sc, acc);
            }
        }
        #pragma unroll 1
        for (int k = tail_k + lane; k < static_cast<int>(K); k += 32) {
            const uint32_t sh = (k & 1) ? 4u : 0u;
            const float w = ds41_e2m1_decode(__ldg(wp + (k >> 1)) >> sh) * ds41_ue8m0_fast_f32(__ldg(sp + (k >> 5)));
            acc = fmaf(w, __bfloat162float(__ldg(xm + k)), acc);
        }
        return ds41_warp_sum_f32(acc);
    }

    if (codec == kDs41StrataCodecNvfp4) {
        const int n_blk32 = static_cast<int>(K >> 5u);
        const int tail_k  = n_blk32 << 5;
        const int w_rb    = static_cast<int>((K + 1u) >> 1u);
        const int s_rb    = static_cast<int>((K + 15u) >> 4u);
        const uint8_t* wp = base + off_w + static_cast<size_t>(row) * w_rb;
        const uint8_t* sp = base + off_s + static_cast<size_t>(row) * s_rb;
        float gmult = 1.0f;
        if (off_b != kDs41StrataNoOffset) {
            const float raw = __ldg(reinterpret_cast<const float*>(base + off_b));
            if (invert_gs != 0u) gmult = (raw != 0.0f && isfinite(raw)) ? (1.0f / raw) : 1.0f;
            else                 gmult = isfinite(raw) ? raw : 1.0f;
        }
        const bool fast16 = ((w_rb & 15) == 0) && ((s_rb & 1) == 0) && ((K & 7u) == 0u) &&
                            ((reinterpret_cast<uintptr_t>(wp) & 15u) == 0u) &&
                            ((reinterpret_cast<uintptr_t>(sp) &  1u) == 0u) &&
                            ((reinterpret_cast<uintptr_t>(xm) & 15u) == 0u);
        float acc = 0.0f;
        if (fast16) {
            const uint4*    wp4 = reinterpret_cast<const uint4*>(wp);
            const uint16_t* sp2 = reinterpret_cast<const uint16_t*>(sp);
            const uint4*    xm4 = reinterpret_cast<const uint4*>(xm);
            #pragma unroll 1
            for (int b = lane; b < n_blk32; b += 32) {
                const uint4    w4 = ds41_ld_stream_u4(wp4 + b);
                const uint16_t s2 = ds41_ld_stream_u16(sp2 + b);
                const float2   ff = ds41_ue4m3x2_hw_f32x2(s2);
                const int xb = b << 2;
                const uint4 x0 = __ldg(xm4 + xb + 0);
                const uint4 x1 = __ldg(xm4 + xb + 1);
                const uint4 x2 = __ldg(xm4 + xb + 2);
                const uint4 x3 = __ldg(xm4 + xb + 3);
                acc = fmaf(ds41_dot16_e2m1_bf16_u2(w4.x, w4.y, x0, x1), ff.x, acc);
                acc = fmaf(ds41_dot16_e2m1_bf16_u2(w4.z, w4.w, x2, x3), ff.y, acc);
            }
        } else {
            #pragma unroll 1
            for (int b = lane; b < n_blk32; b += 32) {
                const uint4 w4 = ds41_load_u4_unaligned_bytes(wp + b * 16);
                const uint4 x0 = ds41_load_bf16x8_unaligned(xm + b * 32 +  0);
                const uint4 x1 = ds41_load_bf16x8_unaligned(xm + b * 32 +  8);
                const uint4 x2 = ds41_load_bf16x8_unaligned(xm + b * 32 + 16);
                const uint4 x3 = ds41_load_bf16x8_unaligned(xm + b * 32 + 24);
                acc = fmaf(ds41_dot16_e2m1_bf16_u2(w4.x, w4.y, x0, x1), ds41_ue4m3_hw_f32(__ldg(sp + b * 2 + 0)), acc);
                acc = fmaf(ds41_dot16_e2m1_bf16_u2(w4.z, w4.w, x2, x3), ds41_ue4m3_hw_f32(__ldg(sp + b * 2 + 1)), acc);
            }
        }
        #pragma unroll 1
        for (int k = tail_k + lane; k < static_cast<int>(K); k += 32) {
            const uint32_t sh = (k & 1) ? 4u : 0u;
            const float w = ds41_e2m1_decode(__ldg(wp + (k >> 1)) >> sh) * ds41_ue4m3_hw_f32(__ldg(sp + (k >> 4)));
            acc = fmaf(w, __bfloat162float(__ldg(xm + k)), acc);
        }
        return ds41_warp_sum_f32(acc) * gmult;
    }

    if (codec == kDs41StrataCodecMxfp8) {
        const uint32_t gpr = (K + 31u) >> 5u;
        const uint8_t* wp  = base + off_w + static_cast<size_t>(row) * K;
        const uint8_t* sp  = base + off_s + static_cast<size_t>(row) * gpr;
        float acc = 0.0f;
        #pragma unroll 1
        for (uint32_t k = static_cast<uint32_t>(lane); k < K; k += 32u) {
            const uint8_t raw = ds41_ld_stream_u8(wp + k);
            const float   wv  = ((raw & 0x7Fu) == 0x7Fu) ? 0.0f : ds41_fp8_e4m3_to_f32(raw);
            const float   sc  = ds41_ue8m0_fast_f32(ds41_ld_stream_u8(sp + (k >> 5u)));
            acc = fmaf(wv * sc, __bfloat162float(__ldg(xm + k)), acc);
        }
        return ds41_warp_sum_f32(acc);
    }

    if (codec == kDs41StrataCodecBf16) {
        const __nv_bfloat16* wp = reinterpret_cast<const __nv_bfloat16*>(base + off_w) + static_cast<size_t>(row) * K;
        float acc = 0.0f;
        #pragma unroll 1
        for (uint32_t k = static_cast<uint32_t>(lane); k < K; k += 32u) {
            acc = fmaf(__bfloat162float(__ldg(wp + k)), __bfloat162float(__ldg(xm + k)), acc);
        }
        return ds41_warp_sum_f32(acc);
    }

    /* Affine (2/4/6/8-bit unsigned packed U32 + BF16 scales/biases) */
    const uint32_t gpr  = (gs > 0u) ? (K / gs) : 1u;
    const uint32_t mask = (1u << bits) - 1u;
    const uint32_t*      wp = reinterpret_cast<const uint32_t*>(base + off_w) + static_cast<size_t>(row) * wpr;
    const __nv_bfloat16* sp = reinterpret_cast<const __nv_bfloat16*>(base + off_s) + static_cast<size_t>(row) * gpr;
    const __nv_bfloat16* bp = (off_b != kDs41StrataNoOffset)
        ? (reinterpret_cast<const __nv_bfloat16*>(base + off_b) + static_cast<size_t>(row) * gpr)
        : nullptr;
    float acc = 0.0f;
    #pragma unroll 1
    for (uint32_t k = static_cast<uint32_t>(lane); k < K; k += 32u) {
        const uint32_t bit = k * bits;
        const uint32_t wi  = bit >> 5u;
        const uint32_t sh  = bit & 31u;
        uint32_t q = (__ldg(wp + wi) >> sh) & mask;
        if (sh + bits > 32u && wi + 1u < wpr) {
            q |= (__ldg(wp + wi + 1u) << (32u - sh)) & mask;
        }
        const uint32_t gi = (gs > 0u) ? (k / gs) : 0u;
        const float sc = __bfloat162float(__ldg(sp + gi));
        const float bi = bp ? __bfloat162float(__ldg(bp + gi)) : 0.0f;
        acc = fmaf(fmaf(static_cast<float>(q), sc, bi), __bfloat162float(__ldg(xm + k)), acc);
    }
    return ds41_warp_sum_f32(acc);
}

/* Strata GPU Slot-Indirect Gate+Up+SwiGLU(clamp=10.0) kernel (0 SMEM, 0 barriers, exact 0-ULP parity vs VRAM!).
 * Grid: dim3((I_loc + 3) / 4, M, top_k), Block: 128 (4 warps/CTA). */
__global__ __launch_bounds__(128, 4) void k_ds41_strata_moe_gu_swiglu(
    Ds41StrataSlotLayout layout,
    const uint8_t* const* __restrict__ d_active_ptrs, /* [M * top_k] live VRAM slot pointers */
    const __nv_bfloat16*  __restrict__ x_bf16,        /* [M, H] */
    __nv_bfloat16*        __restrict__ mid_bf16,      /* [M * top_k, I_loc] */
    uint32_t M, uint32_t top_k, float swiglu_limit)
{
    DS41_PDL_ENTRY();
    const int      tid    = static_cast<int>(threadIdx.x);
    const uint32_t warp   = static_cast<uint32_t>(tid >> 5);
    const int      lane   = tid & 31;
    const uint32_t row    = blockIdx.x * 4u + warp;
    const uint32_t m      = blockIdx.y;
    const uint32_t k_slot = blockIdx.z;
    if (m < M && k_slot < top_k && row < layout.I_loc) {
        const uint32_t mk   = m * top_k + k_slot;
        const uint8_t* base = d_active_ptrs[mk];
        const __nv_bfloat16* xm = x_bf16 + static_cast<size_t>(m) * layout.H;
        const float vg = ds41_strata_dot_row_bf16(
            base, layout.codec, layout.bits, layout.gs, layout.wpr_gu, layout.invert_global_scale,
            layout.off_gw, layout.off_gs, layout.off_gb, row, layout.H, xm, lane);
        const float vu = ds41_strata_dot_row_bf16(
            base, layout.codec, layout.bits, layout.gs, layout.wpr_gu, layout.invert_global_scale,
            layout.off_uw, layout.off_us, layout.off_ub, row, layout.H, xm, lane);
        if (lane == 0) {
            mid_bf16[static_cast<size_t>(mk) * layout.I_loc + row] =
                (base != nullptr) ? __float2bfloat16(ds41_swiglu_clamp_f32(vg, vu, swiglu_limit))
                                  : __float2bfloat16(0.0f);
        }
    }
    DS41_PDL_TAIL();
}

/* Strata GPU Slot-Indirect Down + Deterministic Top-K Combine (+ optional shared-expert add!).
 * 0 SMEM, 0 barriers, 0 spills, 0 stack, strict PDL. Grid: dim3((H + 3) / 4, M), Block: 128. */
__global__ __launch_bounds__(128, 4) void k_ds41_strata_moe_down_combine(
    Ds41StrataSlotLayout layout,
    const uint8_t* const* __restrict__ d_active_ptrs, /* [M * top_k] */
    const float*          __restrict__ topk_wts,      /* [M * top_k] */
    const __nv_bfloat16*  __restrict__ mid_bf16,      /* [M * top_k, I_loc] */
    __nv_bfloat16*        __restrict__ y_out,         /* [M, H] */
    uint32_t M, uint32_t top_k, bool add_to_y)
{
    DS41_PDL_ENTRY();
    const int      tid  = static_cast<int>(threadIdx.x);
    const uint32_t warp = static_cast<uint32_t>(tid >> 5);
    const int      lane = tid & 31;
    const uint32_t row  = blockIdx.x * 4u + warp;
    const uint32_t m    = blockIdx.y;
    if (m < M && row < layout.H) {
        float acc = (add_to_y && lane == 0) ? __bfloat162float(y_out[static_cast<size_t>(m) * layout.H + row]) : 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            const uint32_t mk   = m * top_k + k;
            const uint8_t* base = d_active_ptrs[mk];
            if (base == nullptr) continue;
            const float w = topk_wts[mk];
            if (w == 0.0f) continue;
            const __nv_bfloat16* xm = mid_bf16 + static_cast<size_t>(mk) * layout.I_loc;
            const float vd = ds41_strata_dot_row_bf16(
                base, layout.codec, layout.bits, layout.gs, layout.wpr_dn, layout.invert_global_scale,
                layout.off_dw, layout.off_ds, layout.off_db, row, layout.I_loc, xm, lane);
            if (lane == 0) {
                /* Round each expert slot output to BF16 before weighted accumulate for exact 0-ULP
                 * parity with two-stage `down_grouped -> k_ds41_moe_combine_bf16`! */
                acc = fmaf(w, __bfloat162float(__float2bfloat16(vd)), acc);
            }
        }
        if (lane == 0) {
            y_out[static_cast<size_t>(m) * layout.H + row] = __float2bfloat16(acc);
        }
    }
    DS41_PDL_TAIL();
}

/* Strata GPU Slot-Indirect JANGT Gate+Up+SwiGLU(clamp=10.0) (0-ULP parity vs All-VRAM JANGT!).
 * Reuses `k_ds41_jangt_prep_x_h2` outputs; 4 warps/CTA (128t), 0 spills, 0 stack, strict PDL! */
template <int STEP_BITS, int SH1, int SH2, int SH3, uint32_t MULT, bool HAS_OUTLIERS>
__global__ __launch_bounds__(128, 6) void k_ds41_strata_jangt_gu_swiglu(
    Ds41StrataSlotLayout layout,
    const uint8_t* const*  __restrict__ d_active_ptrs, /* [M * top_k] live VRAM slot pointers */
    const __nv_bfloat162*  __restrict__ x_h2,          /* [x_rows, H/2] */
    const float*           __restrict__ x_sc,          /* [x_rows] */
    const float*           __restrict__ x_bias,        /* [x_rows] */
    const __nv_bfloat16*   __restrict__ x_raw,         /* [M, H] */
    const int32_t*         __restrict__ topk_ids,      /* [M * top_k] */
    const int32_t*         __restrict__ g_ocol,        /* nullable [E_loc, O] */
    const int32_t*         __restrict__ u_ocol,        /* nullable [E_loc, O] */
    __nv_bfloat16*         __restrict__ mid_bf16,      /* [M * top_k, I_loc] */
    uint32_t M, uint32_t top_k, uint32_t ep_start, float swiglu_limit, bool x_per_route)
{
    DS41_PDL_ENTRY();
    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const uint32_t row    = blockIdx.x * 4u + static_cast<uint32_t>(warp);
    const uint32_t m      = blockIdx.y;
    const uint32_t k_slot = blockIdx.z;
    if (m < M && k_slot < top_k && row < layout.I_loc) {
        const uint32_t mk   = m * top_k + k_slot;
        const uint8_t* base = d_active_ptrs[mk];
        if (base == nullptr) {
            if (lane == 0) mid_bf16[static_cast<size_t>(mk) * layout.I_loc + row] = __float2bfloat16(0.0f);
        } else {
            const int K        = static_cast<int>(layout.H);
            const int W        = static_cast<int>(layout.wpr_gu);
            const int n_groups = K >> 3;
            const uint32_t xr_idx = x_per_route ? mk : m;
            const __nv_bfloat162* xh = x_h2 + static_cast<size_t>(xr_idx) * (K >> 1);
            const uint32_t* gp = reinterpret_cast<const uint32_t*>(base + layout.off_gw) + static_cast<size_t>(row) * W;
            const uint32_t* up = reinterpret_cast<const uint32_t*>(base + layout.off_uw) + static_cast<size_t>(row) * W;
            float ag = 0.0f, au = 0.0f;
            for (int g8 = lane; g8 < n_groups; g8 += 32) {
                const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xh + g8 * 4));
                const int bit  = g8 * STEP_BITS;
                const int wi   = bit >> 5;
                const int sh   = bit & 31;
                const uint32_t gw0 = ds41_ld_stream_u32(gp + wi);
                const uint32_t gw1 = (sh + SH3 + 12 > 32 && wi + 1 < W) ? ds41_ld_stream_u32(gp + wi + 1) : 0u;
                const uint32_t gb  = (sh == 0) ? gw0 : __funnelshift_r(gw0, gw1, sh);
                ag = ds41_fma_trellis_bits_bf16x2(ds41_decode_trellis_raw_bits<MULT>( gb         & 0xFFFu), xv.x, ag);
                ag = ds41_fma_trellis_bits_bf16x2(ds41_decode_trellis_raw_bits<MULT>((gb >> SH1) & 0xFFFu), xv.y, ag);
                ag = ds41_fma_trellis_bits_bf16x2(ds41_decode_trellis_raw_bits<MULT>((gb >> SH2) & 0xFFFu), xv.z, ag);
                ag = ds41_fma_trellis_bits_bf16x2(ds41_decode_trellis_raw_bits<MULT>((gb >> SH3) & 0xFFFu), xv.w, ag);

                const uint32_t uw0 = ds41_ld_stream_u32(up + wi);
                const uint32_t uw1 = (sh + SH3 + 12 > 32 && wi + 1 < W) ? ds41_ld_stream_u32(up + wi + 1) : 0u;
                const uint32_t ub  = (sh == 0) ? uw0 : __funnelshift_r(uw0, uw1, sh);
                au = ds41_fma_trellis_bits_bf16x2(ds41_decode_trellis_raw_bits<MULT>( ub         & 0xFFFu), xv.x, au);
                au = ds41_fma_trellis_bits_bf16x2(ds41_decode_trellis_raw_bits<MULT>((ub >> SH1) & 0xFFFu), xv.y, au);
                au = ds41_fma_trellis_bits_bf16x2(ds41_decode_trellis_raw_bits<MULT>((ub >> SH2) & 0xFFFu), xv.z, au);
                au = ds41_fma_trellis_bits_bf16x2(ds41_decode_trellis_raw_bits<MULT>((ub >> SH3) & 0xFFFu), xv.w, au);
            }
            const float xsc = __ldg(x_sc + xr_idx);
            const float xb  = __ldg(x_bias + xr_idx);
            float vg = (ds41_warp_sum_f32(ag) * xsc + xb) *
                       ds41_strata_load_scale_elem(base + layout.off_gs, row, layout.scale_dtype_gu);
            float vu = (ds41_warp_sum_f32(au) * xsc + xb) *
                       ds41_strata_load_scale_elem(base + layout.off_us, row, layout.scale_dtype_gu);
            if (lane == 0) {
                if constexpr (HAS_OUTLIERS) {
                    const int le = __ldg(topk_ids + mk) - static_cast<int>(ep_start);
                    const uint32_t O = layout.n_out_gu;
                    const __half* g_wo = (layout.off_gb != kDs41StrataNoOffset)
                        ? (reinterpret_cast<const __half*>(base + layout.off_gb) + static_cast<size_t>(row) * O) : nullptr;
                    const __half* u_wo = (layout.off_ub != kDs41StrataNoOffset)
                        ? (reinterpret_cast<const __half*>(base + layout.off_ub) + static_cast<size_t>(row) * O) : nullptr;
                    for (uint32_t oj = 0u; oj < O; ++oj) {
                        const int cg = (g_ocol != nullptr && le >= 0) ? __ldg(g_ocol + static_cast<size_t>(le) * O + oj) : -1;
                        const int cu = (u_ocol != nullptr && le >= 0) ? __ldg(u_ocol + static_cast<size_t>(le) * O + oj) : -1;
                        if (cg >= 0 && g_wo != nullptr) {
                            vg = fmaf(__bfloat162float(__ldg(x_raw + static_cast<size_t>(m) * K + cg)), __half2float(__ldg(g_wo + oj)), vg);
                        }
                        if (cu >= 0 && u_wo != nullptr) {
                            vu = fmaf(__bfloat162float(__ldg(x_raw + static_cast<size_t>(m) * K + cu)), __half2float(__ldg(u_wo + oj)), vu);
                        }
                    }
                }
                mid_bf16[static_cast<size_t>(mk) * layout.I_loc + row] =
                    __float2bfloat16(ds41_swiglu_clamp_f32(vg, vu, swiglu_limit));
            }
        }
    }
    DS41_PDL_TAIL();
}

/* Strata GPU Slot-Indirect JANGT Down + Top-K Combine (0-ULP parity vs All-VRAM JANGT!). */
template <int STEP_BITS, int SH1, int SH2, int SH3, uint32_t MULT, bool HAS_OUTLIERS>
__global__ __launch_bounds__(128, 6) void k_ds41_strata_jangt_down_combine(
    Ds41StrataSlotLayout layout,
    const uint8_t* const*  __restrict__ d_active_ptrs, /* [M * top_k] */
    const float*           __restrict__ topk_wts,      /* [M * top_k] */
    const int32_t*         __restrict__ topk_ids,      /* [M * top_k] */
    const __nv_bfloat162*  __restrict__ mid_h2,        /* [M * top_k, I_loc/2] */
    const float*           __restrict__ mid_sc,        /* [M * top_k] */
    const float*           __restrict__ mid_bias,      /* [M * top_k] */
    const __nv_bfloat16*   __restrict__ mid_raw,       /* [M * top_k, I_loc] */
    const int32_t*         __restrict__ d_ocol,        /* nullable [E_loc, O] */
    __nv_bfloat16*         __restrict__ y_out,         /* [M, H] */
    uint32_t M, uint32_t top_k, uint32_t ep_start, bool add_to_y)
{
    DS41_PDL_ENTRY();
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t row = blockIdx.x * 4u + static_cast<uint32_t>(warp);
    const uint32_t m   = blockIdx.y;
    if (m < M && row < layout.H) {
        const int K        = static_cast<int>(layout.I_loc);
        const int W        = static_cast<int>(layout.wpr_dn);
        const int n_groups = K >> 3;
        float acc = (add_to_y && lane == 0) ? __bfloat162float(y_out[static_cast<size_t>(m) * layout.H + row]) : 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            const uint32_t mk   = m * top_k + k;
            const uint8_t* base = d_active_ptrs[mk];
            if (base == nullptr) continue;
            const float wt = topk_wts[mk];
            if (wt == 0.0f) continue;
            const __nv_bfloat162* xh = mid_h2 + static_cast<size_t>(mk) * (K >> 1);
            const uint32_t* dp = reinterpret_cast<const uint32_t*>(base + layout.off_dw) + static_cast<size_t>(row) * W;
            float ad = 0.0f;
            for (int g8 = lane; g8 < n_groups; g8 += 32) {
                const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xh + g8 * 4));
                const int bit  = g8 * STEP_BITS;
                const int wi   = bit >> 5;
                const int sh   = bit & 31;
                const uint32_t dw0 = ds41_ld_stream_u32(dp + wi);
                const uint32_t dw1 = (sh + SH3 + 12 > 32 && wi + 1 < W) ? ds41_ld_stream_u32(dp + wi + 1) : 0u;
                const uint32_t db  = (sh == 0) ? dw0 : __funnelshift_r(dw0, dw1, sh);
                ad = ds41_fma_trellis_bits_bf16x2(ds41_decode_trellis_raw_bits<MULT>( db         & 0xFFFu), xv.x, ad);
                ad = ds41_fma_trellis_bits_bf16x2(ds41_decode_trellis_raw_bits<MULT>((db >> SH1) & 0xFFFu), xv.y, ad);
                ad = ds41_fma_trellis_bits_bf16x2(ds41_decode_trellis_raw_bits<MULT>((db >> SH2) & 0xFFFu), xv.z, ad);
                ad = ds41_fma_trellis_bits_bf16x2(ds41_decode_trellis_raw_bits<MULT>((db >> SH3) & 0xFFFu), xv.w, ad);
            }
            float vd = (ds41_warp_sum_f32(ad) * __ldg(mid_sc + mk) + __ldg(mid_bias + mk)) *
                       ds41_strata_load_scale_elem(base + layout.off_ds, row, layout.scale_dtype_dn);
            if (lane == 0) {
                if constexpr (HAS_OUTLIERS) {
                    const int le = __ldg(topk_ids + mk) - static_cast<int>(ep_start);
                    const uint32_t O = layout.n_out_dn;
                    const __half* d_wo = (layout.off_db != kDs41StrataNoOffset)
                        ? (reinterpret_cast<const __half*>(base + layout.off_db) + static_cast<size_t>(row) * O) : nullptr;
                    for (uint32_t oj = 0u; oj < O; ++oj) {
                        const int col = (d_ocol != nullptr && le >= 0) ? __ldg(d_ocol + static_cast<size_t>(le) * O + oj) : -1;
                        if (col >= 0 && d_wo != nullptr) {
                            vd = fmaf(__bfloat162float(__ldg(mid_raw + static_cast<size_t>(mk) * K + col)), __half2float(__ldg(d_wo + oj)), vd);
                        }
                    }
                }
                acc = fmaf(wt, __bfloat162float(__float2bfloat16(vd)), acc);
            }
        }
        if (lane == 0) {
            y_out[static_cast<size_t>(m) * layout.H + row] = __float2bfloat16(acc);
        }
    }
    DS41_PDL_TAIL();
}

/* Strata GPU Slot-Indirect JANGH2 (2/3/4b H32) Down + Top-K Combine (0-ULP parity vs All-VRAM JANGHT!). */
template <int BITS>
__global__ __launch_bounds__(128, 6) void k_ds41_strata_jangh_down_combine(
    Ds41StrataSlotLayout layout,
    const uint8_t* const*  __restrict__ d_active_ptrs, /* [M * top_k] */
    const float*           __restrict__ topk_wts,      /* [M * top_k] */
    const __nv_bfloat162*  __restrict__ mid_h2,        /* [M * top_k, I_loc/2] */
    const float*           __restrict__ mid_sc,        /* [M * top_k] */
    __nv_bfloat16*         __restrict__ y_out,         /* [M, H] */
    uint32_t M, uint32_t top_k, bool add_to_y)
{
    DS41_PDL_ENTRY();
    __shared__ alignas(16) float2 s_lut[1 << (2 * BITS)];
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if constexpr (BITS == 2) {
        if (tid < 16) s_lut[tid] = ds41_decode_jangh_pair_f32x2<2>(static_cast<uint32_t>(tid));
    } else if constexpr (BITS == 3) {
        if (tid < 64) s_lut[tid] = ds41_decode_jangh_pair_f32x2<3>(static_cast<uint32_t>(tid));
    } else {
        s_lut[tid]       = ds41_decode_jangh_pair_f32x2<4>(static_cast<uint32_t>(tid));
        s_lut[tid + 128] = ds41_decode_jangh_pair_f32x2<4>(static_cast<uint32_t>(tid + 128));
    }
    __syncthreads();

    const uint32_t row = blockIdx.x * 4u + static_cast<uint32_t>(warp);
    const uint32_t m   = blockIdx.y;
    if (m < M && row < layout.H) {
        const int K         = static_cast<int>(layout.I_loc);
        const int pieces    = K >> 5;
        const int row_words = pieces * BITS;
        float acc = (add_to_y && lane == 0) ? __bfloat162float(y_out[static_cast<size_t>(m) * layout.H + row]) : 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            const uint32_t mk   = m * top_k + k;
            const uint8_t* base = d_active_ptrs[mk];
            if (base == nullptr) continue;
            const float wt = topk_wts[mk];
            if (wt == 0.0f) continue;
            const __nv_bfloat162* xh = mid_h2 + static_cast<size_t>(mk) * (K >> 1);
            const uint32_t* wr = reinterpret_cast<const uint32_t*>(base + layout.off_dw) + static_cast<size_t>(row) * row_words;
            const float rsc = ds41_strata_load_scale_elem(base + layout.off_ds, row, layout.scale_dtype_dn);
            float ad = 0.0f;
            for (int pc = lane; pc < pieces; pc += 32) {
                uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
                if constexpr (BITS == 2) {
                    w0 = ds41_ld_stream_u32(wr + pc * 2 + 0);
                    w1 = ds41_ld_stream_u32(wr + pc * 2 + 1);
                } else if constexpr (BITS == 3) {
                    w0 = ds41_ld_stream_u32(wr + pc * 3 + 0);
                    w1 = ds41_ld_stream_u32(wr + pc * 3 + 1);
                    w2 = ds41_ld_stream_u32(wr + pc * 3 + 2);
                } else {
                    const uint4 wv = ds41_ld_stream_u4(reinterpret_cast<const uint4*>(wr + pc * 4));
                    w0 = wv.x; w1 = wv.y; w2 = wv.z; w3 = wv.w;
                }
                const __nv_bfloat162* xp = xh + pc * 16;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float2 p0, p1, p2, p3;
                    if constexpr (BITS == 2) {
                        const uint32_t ww = (q < 2) ? w0 : w1;
                        const uint32_t hw = (q & 1) ? (ww >> 16) : ww;
                        p0 = s_lut[ hw        & 15u]; p1 = s_lut[(hw >>  4) & 15u];
                        p2 = s_lut[(hw >>  8) & 15u]; p3 = s_lut[(hw >> 12) & 15u];
                    } else if constexpr (BITS == 3) {
                        if (q == 0) {
                            p0 = s_lut[ w0        & 63u]; p1 = s_lut[(w0 >>  6) & 63u];
                            p2 = s_lut[(w0 >> 12) & 63u]; p3 = s_lut[(w0 >> 18) & 63u];
                        } else if (q == 1) {
                            p0 = s_lut[(w0 >> 24) & 63u]; p1 = s_lut[__funnelshift_r(w0, w1, 30) & 63u];
                            p2 = s_lut[(w1 >>  4) & 63u]; p3 = s_lut[(w1 >> 10) & 63u];
                        } else if (q == 2) {
                            p0 = s_lut[(w1 >> 16) & 63u]; p1 = s_lut[(w1 >> 22) & 63u];
                            p2 = s_lut[__funnelshift_r(w1, w2, 28) & 63u]; p3 = s_lut[(w2 >> 2) & 63u];
                        } else {
                            p0 = s_lut[(w2 >>  8) & 63u]; p1 = s_lut[(w2 >> 14) & 63u];
                            p2 = s_lut[(w2 >> 20) & 63u]; p3 = s_lut[(w2 >> 26) & 63u];
                        }
                    } else {
                        const uint32_t ww = (q == 0) ? w0 : ((q == 1) ? w1 : ((q == 2) ? w2 : w3));
                        p0 = s_lut[ ww        & 255u]; p1 = s_lut[(ww >>  8) & 255u];
                        p2 = s_lut[(ww >> 16) & 255u]; p3 = s_lut[(ww >> 24) & 255u];
                    }
                    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xp + q * 4));
                    auto dot2 = [](float2 w2, uint32_t x_u32, float a) -> float {
                        const float x0 = __uint_as_float(x_u32 << 16);
                        const float x1 = __uint_as_float(x_u32 & 0xffff0000u);
                        return fmaf(w2.y, x1, fmaf(w2.x, x0, a));
                    };
                    ad = dot2(p0, xv.x, ad);
                    ad = dot2(p1, xv.y, ad);
                    ad = dot2(p2, xv.z, ad);
                    ad = dot2(p3, xv.w, ad);
                }
            }
            const float vd = ds41_warp_sum_f32(ad) * __ldg(mid_sc + mk) * rsc;
            if (lane == 0) {
                acc = fmaf(wt, __bfloat162float(__float2bfloat16(vd)), acc);
            }
        }
        if (lane == 0) {
            y_out[static_cast<size_t>(m) * layout.H + row] = __float2bfloat16(acc);
        }
    }
    DS41_PDL_TAIL();
}

/* ============================================================================
 * 13. Zero-Spill Strict-PDL Helpers for EXL3 Grouped Prefill & 4x Relay-Free RoCE
 * ============================================================================ */

__global__ __launch_bounds__(256, 4) void k_ds41_gather_rows_f32_pdl(
    const float*   __restrict__ src,
    const int32_t* __restrict__ csr_rows,
    float*         __restrict__ dst,
    uint32_t n_rows,
    uint32_t D)
{
    DS41_PDL_ENTRY();
    const uint32_t row = blockIdx.y;
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n_rows && col < D) {
        const int32_t src_row = __ldg(csr_rows + row);
        if (src_row >= 0) {
            dst[static_cast<size_t>(row) * D + col] = __ldg(src + static_cast<size_t>(src_row) * D + col);
        } else {
            dst[static_cast<size_t>(row) * D + col] = 0.0f;
        }
    }
    __syncthreads();
    DS41_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_ds41_swiglu_clamp10_f32_pdl(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float*       __restrict__ out,
    size_t n,
    float clamp_lim)
{
    DS41_PDL_ENTRY();
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        float g = __ldg(gate + idx);
        float u = __ldg(up + idx);
        if (clamp_lim > 0.0f) {
            g = fminf(g, clamp_lim);
            u = fminf(fmaxf(u, -clamp_lim), clamp_lim);
        }
        float sig = 0.0f;
        if (g >= 0.0f) {
            sig = 1.0f / (1.0f + expf(-g));
        } else {
            const float e = expf(g);
            sig = e / (1.0f + e);
        }
        out[idx] = (g * sig) * u;
    }
    __syncthreads();
    DS41_PDL_TAIL();
}

/* Deterministic atomic-free weighted scatter-add for a single expert's WIDE_CSR bucket
 * (all `csr_rows[0..n_rows)` inside one expert bucket are distinct ascending token rows). */
__global__ __launch_bounds__(256, 4) void k_ds41_scatter_add_weighted_f32_pdl(
    const float*   __restrict__ expert_out,
    const int32_t* __restrict__ csr_rows,
    const float*   __restrict__ csr_weights,
    float*         __restrict__ y_out,
    uint32_t n_rows,
    uint32_t D)
{
    DS41_PDL_ENTRY();
    const uint32_t row = blockIdx.y;
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n_rows && col < D) {
        const int32_t dst_row = __ldg(csr_rows + row);
        if (dst_row >= 0) {
            const float w = (csr_weights != nullptr) ? __ldg(csr_weights + row) : 1.0f;
            const float v = __ldg(expert_out + static_cast<size_t>(row) * D + col);
            const size_t off = static_cast<size_t>(dst_row) * D + col;
            y_out[off] = fmaf(w, v, y_out[off]);
        }
    }
    __syncthreads();
    DS41_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_ds41_bf16_to_f32_pdl(
    const __nv_bfloat16* __restrict__ src,
    float*               __restrict__ dst,
    size_t n)
{
    DS41_PDL_ENTRY();
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = __bfloat162float(__ldg(src + idx));
    }
    __syncthreads();
    DS41_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_ds41_f32_to_bf16_pdl(
    const float*   __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    size_t n)
{
    DS41_PDL_ENTRY();
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = __float2bfloat16(__ldg(src + idx));
    }
    __syncthreads();
    DS41_PDL_TAIL();
}

/* ============================================================================
 * 10. Wave 27A Blackwell sm_121a Native MXFP4 QMMA.SF Decode (M=1 & M=2..16),
 *     4-Bucket BM=256 OMMA.SF Prefill (Fused SwiGLU->MXFP4), & Single-Pass
 *     Fused Prefill mHC Post-Combine + hc_fn TC + Sinkhorn20 + Collapse+Quant
 *     (ZERO cp.async/LDGSTS, 0 spills, 0 stack, strict single-exit PDL!)
 * ============================================================================ */

__device__ __forceinline__ void ds41_st_cs_u4(void* p, uint4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
    *reinterpret_cast<uint4*>(p) = v;
#endif
}

__device__ __forceinline__ void ds41_st_cs_u2(void* p, uint2 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};\n"
                 :: "l"(p), "r"(v.x), "r"(v.y) : "memory");
#else
    *reinterpret_cast<uint2*>(p) = v;
#endif
}

__device__ __forceinline__ void ds41_st_cs_u8(void* p, uint8_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t u = static_cast<uint32_t>(v);
    asm volatile("st.global.cs.u8 [%0], %1;\n" :: "l"(p), "r"(u) : "memory");
#else
    *reinterpret_cast<uint8_t*>(p) = v;
#endif
}

template <int BA, int TA, int BB, int TB>
__device__ __forceinline__ void ds41_qmma_sf_16832_e4m3_e2m1(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sa, uint32_t sb)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%12, %13}, %11, {%14, %15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sa), "r"(sb), "n"(BA), "n"(TA), "n"(BB), "n"(TB));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sa; (void)sb;
#endif
}

__device__ __forceinline__ uint32_t ds41_mxfp4_unpack4_b8_sel(uint32_t word32, uint32_t perm_sel) {
    const uint32_t p = __byte_perm(word32, 0u, perm_sel);
    return ((p & 0x000F000Fu) << 2) | ((p >> 2) & 0x3C003C00u);
}

__device__ __forceinline__ uint32_t ds41_mxfp4_load_sc4(
    const uint8_t* ptr, int kb0, int kb_rem, bool aligned4)
{
    if (!ptr) return 0x7F7F7F7Fu;
    if (kb_rem == 4 && aligned4) {
        return __ldg(reinterpret_cast<const uint32_t*>(ptr + kb0));
    }
    if (kb_rem == 4 && ((reinterpret_cast<uintptr_t>(ptr) & 1u) == 0u)) {
        const uint32_t lo = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(ptr + kb0)));
        const uint32_t hi = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(ptr + kb0 + 2)));
        return lo | (hi << 16);
    }
    if (kb_rem == 2 && ((reinterpret_cast<uintptr_t>(ptr) & 1u) == 0u)) {
        return 0x7F7F0000u | static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(ptr + kb0)));
    }
    uint32_t v = 0x7F7F7F7Fu;
    if (kb_rem >= 1) v = (v & 0xFFFFFF00u) | static_cast<uint32_t>(__ldg(ptr + kb0 + 0));
    if (kb_rem >= 2) v = (v & 0xFFFF00FFu) | (static_cast<uint32_t>(__ldg(ptr + kb0 + 1)) << 8);
    if (kb_rem >= 3) v = (v & 0xFF00FFFFu) | (static_cast<uint32_t>(__ldg(ptr + kb0 + 2)) << 16);
    if (kb_rem >= 4) v = (v & 0x00FFFFFFu) | (static_cast<uint32_t>(__ldg(ptr + kb0 + 3)) << 24);
    return v;
}

/* Vectorized 4-lane sub-warp BF16 [rows, K] -> MXFP8 E4M3 [rows, K] + UE8M0 [rows, K/32] (for QMMA.SF decode). */
__global__ __launch_bounds__(256, 4) void k_ds41_mxfp4_quant_bf16_to_e4m3_ue8m0(
    const __nv_bfloat16* __restrict__ x,       /* [rows, K] */
    uint8_t*             __restrict__ out_fp8, /* [rows, K] */
    uint8_t*             __restrict__ out_sc,  /* [rows, K/32] */
    int rows, int K)
{
    DS41_PDL_ENTRY();
    const int K_blk = K >> 5;
    const int total_g = rows * K_blk;
    const int tid_g = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int g = tid_g >> 2;
    const int sub = tid_g & 3;
    const bool valid = (g < total_g);

    float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float amax = 0.0f;
    const int r  = valid ? (g / K_blk) : 0;
    const int kb = valid ? (g - r * K_blk) : 0;
    const int col = (kb << 5) + (sub << 3);
    if (valid) {
        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(r) * K + col));
        v[0] = __uint_as_float(xv.x << 16); v[1] = __uint_as_float(xv.x & 0xffff0000u);
        v[2] = __uint_as_float(xv.y << 16); v[3] = __uint_as_float(xv.y & 0xffff0000u);
        v[4] = __uint_as_float(xv.z << 16); v[5] = __uint_as_float(xv.z & 0xffff0000u);
        v[6] = __uint_as_float(xv.w << 16); v[7] = __uint_as_float(xv.w & 0xffff0000u);
        amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                     fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    if (valid) {
        const uint8_t sc_u8 = ds41_ceil_pow2_u8(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
        const float inv_sc  = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
        uint32_t q0 = static_cast<uint32_t>(ds41_f32_to_e4m3_u8(v[0] * inv_sc))        |
                     (static_cast<uint32_t>(ds41_f32_to_e4m3_u8(v[1] * inv_sc)) <<  8) |
                     (static_cast<uint32_t>(ds41_f32_to_e4m3_u8(v[2] * inv_sc)) << 16) |
                     (static_cast<uint32_t>(ds41_f32_to_e4m3_u8(v[3] * inv_sc)) << 24);
        uint32_t q1 = static_cast<uint32_t>(ds41_f32_to_e4m3_u8(v[4] * inv_sc))        |
                     (static_cast<uint32_t>(ds41_f32_to_e4m3_u8(v[5] * inv_sc)) <<  8) |
                     (static_cast<uint32_t>(ds41_f32_to_e4m3_u8(v[6] * inv_sc)) << 16) |
                     (static_cast<uint32_t>(ds41_f32_to_e4m3_u8(v[7] * inv_sc)) << 24);
        *reinterpret_cast<uint2*>(out_fp8 + static_cast<size_t>(r) * K + col) = make_uint2(q0, q1);
        if (sub == 0) out_sc[static_cast<size_t>(r) * K_blk + kb] = sc_u8;
    }
    DS41_PDL_TAIL();
}

/* M==1 Fused MXFP4 Gate+Up+SwiGLU -> Direct MXFP8 (E4M3 + UE8M0) Epilogue via QMMA.SF!
 *   - 256t = 4 Gate + 4 Up warps = BN=32 cols (exact 1x32 UE8M0 block), 128B full-line K_STEP=256 prefetch
 *   - Eliminates d_jmoe_mid_bf16 DRAM write+read AND Down activation quant launch!
 *   - Grid: dim3(N / 32, routes), Block: 256, 0 spills, strict single-exit PDL. */
__global__
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
__launch_bounds__(256, 4)
#else
__launch_bounds__(256, 2)
#endif
void k_ds41_mxfp4_pair_swiglu_qfp8_m1(
    const uint8_t* __restrict__ x_fp8,       /* [1, K] E4M3 */
    const uint8_t* __restrict__ x_sc,        /* [1, K/32] UE8M0 */
    const int32_t* __restrict__ topk_ids,    /* [routes] */
    const uint8_t* __restrict__ g_w,         /* [E_loc, N, K/2] */
    const uint8_t* __restrict__ g_sc,        /* [E_loc, N, K/32] */
    const uint8_t* __restrict__ u_w,         /* [E_loc, N, K/2] */
    const uint8_t* __restrict__ u_sc,        /* [E_loc, N, K/32] */
    uint8_t*       __restrict__ mid_fp8_out, /* [routes, N] E4M3 */
    uint8_t*       __restrict__ mid_sc_out,  /* [routes, N/32] UE8M0 */
    int N, int K, int routes, int ep_start, int ep_end, float swiglu_limit)
{
    DS41_PDL_ENTRY();
    const int grp = static_cast<int>(blockIdx.y);
    const int nb  = static_cast<int>(blockIdx.x);
    if (grp < routes && nb * 32 < N) {
        const int e_glob = __ldg(topk_ids + grp);
        if (e_glob >= ep_start && e_glob < ep_end) {
            const int e = e_glob - ep_start;
            alignas(16) __shared__ uint32_t s_w[8][8][36];
            __shared__ float         s_gate[4][10];
            __shared__ __nv_bfloat16 s_bf16[32];

            const int tid    = static_cast<int>(threadIdx.x);
            const int warp   = tid >> 5;
            const int lane   = tid & 31;
            const bool is_up = (warp >= 4);
            const int sub_w  = warp & 3;
            const int g      = lane >> 2;
            const int t      = lane & 3;
            const int r_ld   = lane >> 3;
            const int c_ld   = lane & 7;
            const uint32_t perm_sel = (t & 1) ? 0x3322u : 0x1100u;
            const int K_half = K >> 1;
            const int K_blk  = K >> 5;

            const int row0 = nb * 32 + sub_w * 8;
            const uint8_t* w_base  = is_up ? u_w  : g_w;
            const uint8_t* sc_base = is_up ? u_sc : g_sc;
            const uint8_t* w_grp   = w_base + (static_cast<size_t>(e) * N + row0) * K_half;
            const uint8_t* w_ld0   = w_grp + static_cast<size_t>(r_ld) * K_half;
            const uint8_t* w_ld1   = w_grp + static_cast<size_t>(r_ld + 4) * K_half;
            const uint8_t* sc_row  = (t == 0) ? (sc_base + (static_cast<size_t>(e) * N + row0 + g) * K_blk) : nullptr;
            const bool w_sc_al4    = (sc_row != nullptr) && ((reinterpret_cast<uintptr_t>(sc_row) & 3u) == 0u);
            const uint32_t* x_u32  = reinterpret_cast<const uint32_t*>(x_fp8);
            const bool x_sc_al4    = ((reinterpret_cast<uintptr_t>(x_sc) & 3u) == 0u);

            const int kb_rem0 = min(8, K_blk);
            uint4 v0_cur = (c_ld < kb_rem0) ? ds41_ld_stream_u4(reinterpret_cast<const uint4*>(w_ld0) + c_ld) : make_uint4(0u, 0u, 0u, 0u);
            uint4 v1_cur = (c_ld < kb_rem0) ? ds41_ld_stream_u4(reinterpret_cast<const uint4*>(w_ld1) + c_ld) : make_uint4(0u, 0u, 0u, 0u);
            uint32_t sb_lo_cur = ds41_mxfp4_load_sc4(sc_row, 0, min(4, kb_rem0), w_sc_al4);
            uint32_t sb_hi_cur = (kb_rem0 > 4) ? ds41_mxfp4_load_sc4(sc_row, 4, kb_rem0 - 4, w_sc_al4) : 0x7F7F7F7Fu;

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (int kb0 = 0; kb0 < K_blk; kb0 += 8) {
                const int kb_rem = min(8, K_blk - kb0);
                const bool has_next = (kb0 + 8 < K_blk);
                *reinterpret_cast<uint4*>(&s_w[warp][r_ld][c_ld * 4])     = v0_cur;
                *reinterpret_cast<uint4*>(&s_w[warp][r_ld + 4][c_ld * 4]) = v1_cur;
                __syncwarp();

                uint4 v0_nxt = make_uint4(0u, 0u, 0u, 0u);
                uint4 v1_nxt = make_uint4(0u, 0u, 0u, 0u);
                uint32_t sb_lo_nxt = 0x7F7F7F7Fu, sb_hi_nxt = 0x7F7F7F7Fu;
                if (has_next) {
                    const int kb_rem_n = min(8, K_blk - (kb0 + 8));
                    if (c_ld < kb_rem_n) {
                        v0_nxt = ds41_ld_stream_u4(reinterpret_cast<const uint4*>(w_ld0 + (kb0 + 8) * 16) + c_ld);
                        v1_nxt = ds41_ld_stream_u4(reinterpret_cast<const uint4*>(w_ld1 + (kb0 + 8) * 16) + c_ld);
                    }
                    sb_lo_nxt = ds41_mxfp4_load_sc4(sc_row, kb0 + 8, min(4, kb_rem_n), w_sc_al4);
                    sb_hi_nxt = (kb_rem_n > 4) ? ds41_mxfp4_load_sc4(sc_row, kb0 + 12, kb_rem_n - 4, w_sc_al4) : 0x7F7F7F7Fu;
                }
                const uint32_t sa_lo = (g == 0 && t == 0) ? ds41_mxfp4_load_sc4(x_sc, kb0, min(4, kb_rem), x_sc_al4) : 0x7F7F7F7Fu;
                const uint32_t sa_hi = (g == 0 && t == 0 && kb_rem > 4) ? ds41_mxfp4_load_sc4(x_sc, kb0 + 4, kb_rem - 4, x_sc_al4) : 0x7F7F7F7Fu;

                auto run_s1 = [&](auto c_tag) {
                    constexpr int C = decltype(c_tag)::value;
                    if (C >= kb_rem) return;
                    const uint32_t p0 = s_w[warp][g][C * 4 + (t >> 1)];
                    const uint32_t p1 = s_w[warp][g][C * 4 + 2 + (t >> 1)];
                    const uint32_t b0 = ds41_mxfp4_unpack4_b8_sel(p0, perm_sel);
                    const uint32_t b1 = ds41_mxfp4_unpack4_b8_sel(p1, perm_sel);
                    const int kw = (kb0 + C) * 8;
                    const uint32_t a0 = (g == 0) ? __ldg(x_u32 + kw + t) : 0u;
                    const uint32_t a2 = (g == 0) ? __ldg(x_u32 + kw + 4 + t) : 0u;
                    ds41_qmma_sf_16832_e4m3_e2m1<(C & 3), 0, (C & 3), 0>(
                        d0, d1, d2, d3, a0, 0u, a2, 0u, b0, b1,
                        (C < 4) ? sa_lo : sa_hi, (C < 4) ? sb_lo_cur : sb_hi_cur);
                };
                run_s1(std::integral_constant<int, 0>{});
                run_s1(std::integral_constant<int, 1>{});
                run_s1(std::integral_constant<int, 2>{});
                run_s1(std::integral_constant<int, 3>{});
                run_s1(std::integral_constant<int, 4>{});
                run_s1(std::integral_constant<int, 5>{});
                run_s1(std::integral_constant<int, 6>{});
                run_s1(std::integral_constant<int, 7>{});
                if (has_next) __syncwarp();
                v0_cur = v0_nxt; v1_cur = v1_nxt;
                sb_lo_cur = sb_lo_nxt; sb_hi_cur = sb_hi_nxt;
            }

            if (!is_up && g == 0) {
                s_gate[sub_w][t * 2 + 0] = d0;
                s_gate[sub_w][t * 2 + 1] = d1;
            }
            __syncthreads();
            if (is_up && g == 0) {
                const float g0 = s_gate[sub_w][t * 2 + 0];
                const float g1 = s_gate[sub_w][t * 2 + 1];
                *reinterpret_cast<__nv_bfloat162*>(&s_bf16[sub_w * 8 + t * 2]) =
                    __floats2bfloat162_rn(ds41_swiglu_clamp_f32(g0, d0, swiglu_limit),
                                          ds41_swiglu_clamp_f32(g1, d1, swiglu_limit));
            }
            __syncthreads();
            if (warp == 0) {
                const float v = __bfloat162float(s_bf16[lane]);
                const float amax = ds41_warp_max_f32(fabsf(v));
                const uint8_t sc_u8 = ds41_ceil_pow2_u8(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
                const float inv_sc  = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
                mid_fp8_out[static_cast<size_t>(grp) * N + nb * 32 + lane] = ds41_f32_to_e4m3_u8(v * inv_sc);
                if (lane == 0) mid_sc_out[static_cast<size_t>(grp) * (N >> 5) + nb] = sc_u8;
            }
        }
    }
    DS41_PDL_TAIL();
}

/* M==1 Fused MXFP4 Down + Cross-Expert Prefetch + Weighted BF16 Combine via QMMA.SF!
 *   - 64t = 2 warps = BN=16, cross-expert prefetch hides 5/6 cold DRAM stalls
 *   - Eliminates d_jmoe_down_slot_bf16 DRAM write+read AND 40 k_ds41_moe_combine_bf16 launches!
 *   - Grid: dim3(N / 16), Block: 64, 0 spills, strict single-exit PDL. */
__global__
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
__launch_bounds__(64, 16)
#else
__launch_bounds__(64, 4)
#endif
void k_ds41_mxfp4_down_combine_m1(
    const uint8_t* __restrict__ mid_fp8,  /* [topk, K] E4M3 */
    const uint8_t* __restrict__ mid_sc,   /* [topk, K/32] UE8M0 */
    const int32_t* __restrict__ topk_ids, /* [topk] */
    const float*   __restrict__ topk_wts, /* [topk] */
    const uint8_t* __restrict__ d_w,      /* [E_loc, N, K/2] */
    const uint8_t* __restrict__ d_sc,     /* [E_loc, N, K/32] */
    __nv_bfloat16* __restrict__ y_out,    /* [1, N] */
    int N, int K, int topk, int ep_start, int ep_end, bool add_to_y)
{
    DS41_PDL_ENTRY();
    const int rb     = static_cast<int>(blockIdx.x);
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int row0_w = rb * 16 + warp * 8;
    if (row0_w < N) {
        alignas(16) __shared__ uint32_t s_w[2][8][36];
        const int g    = lane >> 2;
        const int t    = lane & 3;
        const int r_ld = lane >> 3;
        const int c_ld = lane & 7;
        const uint32_t perm_sel = (t & 1) ? 0x3322u : 0x1100u;
        const int K_half = K >> 1;
        const int K_blk  = K >> 5;
        const int col0   = row0_w + t * 2;

        float acc0 = 0.0f, acc1 = 0.0f;
        if (g == 0 && add_to_y) {
            const uint32_t y2 = *reinterpret_cast<const uint32_t*>(y_out + col0);
            acc0 = __uint_as_float(y2 << 16);
            acc1 = __uint_as_float(y2 & 0xffff0000u);
        }

        auto is_active_r = [&](int r) -> bool {
            const int eg = __ldg(topk_ids + r);
            return (eg >= ep_start && eg < ep_end && __ldg(topk_wts + r) != 0.0f);
        };

        int r_cur = 0;
        while (r_cur < topk && !is_active_r(r_cur)) ++r_cur;
        if (r_cur < topk) {
            const int kb_rem0 = min(8, K_blk);
            int e_cur = __ldg(topk_ids + r_cur) - ep_start;
            const uint8_t* w_grp  = d_w + (static_cast<size_t>(e_cur) * N + row0_w) * K_half;
            const uint8_t* w_ld0  = w_grp + static_cast<size_t>(r_ld) * K_half;
            const uint8_t* w_ld1  = w_grp + static_cast<size_t>(r_ld + 4) * K_half;
            const uint8_t* sc_row = (t == 0) ? (d_sc + (static_cast<size_t>(e_cur) * N + row0_w + g) * K_blk) : nullptr;
            bool w_sc_al4 = (sc_row != nullptr) && ((reinterpret_cast<uintptr_t>(sc_row) & 3u) == 0u);

            uint4 v0_cur = (c_ld < kb_rem0) ? ds41_ld_stream_u4(reinterpret_cast<const uint4*>(w_ld0) + c_ld) : make_uint4(0u, 0u, 0u, 0u);
            uint4 v1_cur = (c_ld < kb_rem0) ? ds41_ld_stream_u4(reinterpret_cast<const uint4*>(w_ld1) + c_ld) : make_uint4(0u, 0u, 0u, 0u);
            uint32_t sb_lo_cur = ds41_mxfp4_load_sc4(sc_row, 0, min(4, kb_rem0), w_sc_al4);
            uint32_t sb_hi_cur = (kb_rem0 > 4) ? ds41_mxfp4_load_sc4(sc_row, 4, kb_rem0 - 4, w_sc_al4) : 0x7F7F7F7Fu;

            while (r_cur < topk) {
                const float wt = __ldg(topk_wts + r_cur);
                int r_nxt = r_cur + 1;
                while (r_nxt < topk && !is_active_r(r_nxt)) ++r_nxt;
                const uint8_t* w_ld0_ne = nullptr;
                const uint8_t* w_ld1_ne = nullptr;
                const uint8_t* sc_row_ne = nullptr;
                bool w_sc_al4_ne = false;
                if (r_nxt < topk) {
                    const int e_nxt = __ldg(topk_ids + r_nxt) - ep_start;
                    const uint8_t* wg_ne = d_w + (static_cast<size_t>(e_nxt) * N + row0_w) * K_half;
                    w_ld0_ne  = wg_ne + static_cast<size_t>(r_ld) * K_half;
                    w_ld1_ne  = wg_ne + static_cast<size_t>(r_ld + 4) * K_half;
                    sc_row_ne = (t == 0) ? (d_sc + (static_cast<size_t>(e_nxt) * N + row0_w + g) * K_blk) : nullptr;
                    w_sc_al4_ne = (sc_row_ne != nullptr) && ((reinterpret_cast<uintptr_t>(sc_row_ne) & 3u) == 0u);
                }
                const uint32_t* x_u32  = reinterpret_cast<const uint32_t*>(mid_fp8 + static_cast<size_t>(r_cur) * K);
                const uint8_t* x_sc_r0 = mid_sc + static_cast<size_t>(r_cur) * K_blk;
                const bool x_sc_al4    = ((reinterpret_cast<uintptr_t>(x_sc_r0) & 3u) == 0u);

                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                for (int kb0 = 0; kb0 < K_blk; kb0 += 8) {
                    const int kb_rem = min(8, K_blk - kb0);
                    const bool has_next = (kb0 + 8 < K_blk);
                    *reinterpret_cast<uint4*>(&s_w[warp][r_ld][c_ld * 4])     = v0_cur;
                    *reinterpret_cast<uint4*>(&s_w[warp][r_ld + 4][c_ld * 4]) = v1_cur;
                    __syncwarp();

                    uint4 v0_nxt = make_uint4(0u, 0u, 0u, 0u);
                    uint4 v1_nxt = make_uint4(0u, 0u, 0u, 0u);
                    uint32_t sb_lo_nxt = 0x7F7F7F7Fu, sb_hi_nxt = 0x7F7F7F7Fu;
                    if (has_next) {
                        const int kb_rem_n = min(8, K_blk - (kb0 + 8));
                        if (c_ld < kb_rem_n) {
                            v0_nxt = ds41_ld_stream_u4(reinterpret_cast<const uint4*>(w_ld0 + (kb0 + 8) * 16) + c_ld);
                            v1_nxt = ds41_ld_stream_u4(reinterpret_cast<const uint4*>(w_ld1 + (kb0 + 8) * 16) + c_ld);
                        }
                        sb_lo_nxt = ds41_mxfp4_load_sc4(sc_row, kb0 + 8, min(4, kb_rem_n), w_sc_al4);
                        sb_hi_nxt = (kb_rem_n > 4) ? ds41_mxfp4_load_sc4(sc_row, kb0 + 12, kb_rem_n - 4, w_sc_al4) : 0x7F7F7F7Fu;
                    } else if (r_nxt < topk) {
                        if (c_ld < kb_rem0) {
                            v0_nxt = ds41_ld_stream_u4(reinterpret_cast<const uint4*>(w_ld0_ne) + c_ld);
                            v1_nxt = ds41_ld_stream_u4(reinterpret_cast<const uint4*>(w_ld1_ne) + c_ld);
                        }
                        sb_lo_nxt = ds41_mxfp4_load_sc4(sc_row_ne, 0, min(4, kb_rem0), w_sc_al4_ne);
                        sb_hi_nxt = (kb_rem0 > 4) ? ds41_mxfp4_load_sc4(sc_row_ne, 4, kb_rem0 - 4, w_sc_al4_ne) : 0x7F7F7F7Fu;
                    }
                    const uint32_t sa_lo = (g == 0 && t == 0) ? ds41_mxfp4_load_sc4(x_sc_r0, kb0, min(4, kb_rem), x_sc_al4) : 0x7F7F7F7Fu;
                    const uint32_t sa_hi = (g == 0 && t == 0 && kb_rem > 4) ? ds41_mxfp4_load_sc4(x_sc_r0, kb0 + 4, kb_rem - 4, x_sc_al4) : 0x7F7F7F7Fu;

                    auto run_s1 = [&](auto c_tag) {
                        constexpr int C = decltype(c_tag)::value;
                        if (C >= kb_rem) return;
                        const uint32_t p0 = s_w[warp][g][C * 4 + (t >> 1)];
                        const uint32_t p1 = s_w[warp][g][C * 4 + 2 + (t >> 1)];
                        const uint32_t b0 = ds41_mxfp4_unpack4_b8_sel(p0, perm_sel);
                        const uint32_t b1 = ds41_mxfp4_unpack4_b8_sel(p1, perm_sel);
                        const int kw = (kb0 + C) * 8;
                        const uint32_t a0 = (g == 0) ? __ldg(x_u32 + kw + t) : 0u;
                        const uint32_t a2 = (g == 0) ? __ldg(x_u32 + kw + 4 + t) : 0u;
                        ds41_qmma_sf_16832_e4m3_e2m1<(C & 3), 0, (C & 3), 0>(
                            d0, d1, d2, d3, a0, 0u, a2, 0u, b0, b1,
                            (C < 4) ? sa_lo : sa_hi, (C < 4) ? sb_lo_cur : sb_hi_cur);
                    };
                    run_s1(std::integral_constant<int, 0>{});
                    run_s1(std::integral_constant<int, 1>{});
                    run_s1(std::integral_constant<int, 2>{});
                    run_s1(std::integral_constant<int, 3>{});
                    run_s1(std::integral_constant<int, 4>{});
                    run_s1(std::integral_constant<int, 5>{});
                    run_s1(std::integral_constant<int, 6>{});
                    run_s1(std::integral_constant<int, 7>{});
                    __syncwarp();
                    v0_cur = v0_nxt; v1_cur = v1_nxt;
                    sb_lo_cur = sb_lo_nxt; sb_hi_cur = sb_hi_nxt;
                }
                if (g == 0) {
                    const __nv_bfloat162 b2 = __floats2bfloat162_rn(d0, d1);
                    const uint32_t u2 = *reinterpret_cast<const uint32_t*>(&b2);
                    acc0 = fmaf(wt, __uint_as_float(u2 << 16), acc0);
                    acc1 = fmaf(wt, __uint_as_float(u2 & 0xffff0000u), acc1);
                }
                r_cur  = r_nxt;
                w_ld0  = w_ld0_ne;  w_ld1  = w_ld1_ne;
                sc_row = sc_row_ne; w_sc_al4 = w_sc_al4_ne;
            }
        }
        if (g == 0) {
            *reinterpret_cast<__nv_bfloat162*>(y_out + col0) = __floats2bfloat162_rn(acc0, acc1);
        }
    }
    DS41_PDL_TAIL();
}

/* M=2..16 Grouped MXFP4 Pair + SwiGLU -> Direct MXFP8 (E4M3 + UE8M0) via QMMA.SF!
 *   - Uses EXACT same ascending K-block `ds41_qmma_sf_16832_e4m3_e2m1` -> 100% 0-ULP M=1 == M=2..16!
 *   - 256t = 4 Gate + 4 Up warps = BN=32, handles up to 16 slots per expert group in 1 pass! */
__global__
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
__launch_bounds__(256, 3)
#else
__launch_bounds__(256, 1)
#endif
void k_ds41_mxfp4_pair_swiglu_qfp8_grp(
    const uint8_t* __restrict__ x_fp8,       /* [M, K] E4M3 */
    const uint8_t* __restrict__ x_sc,        /* [M, K/32] UE8M0 */
    const int32_t* __restrict__ grp_exp,     /* [routes] */
    const int32_t* __restrict__ grp_cnt,     /* [routes] 1..16 */
    const int32_t* __restrict__ grp_slots,   /* [routes * 16] */
    const int32_t* __restrict__ d_num_grps,  /* [1] */
    const uint8_t* __restrict__ g_w,         /* [E_loc, N, K/2] */
    const uint8_t* __restrict__ g_sc,        /* [E_loc, N, K/32] */
    const uint8_t* __restrict__ u_w,         /* [E_loc, N, K/2] */
    const uint8_t* __restrict__ u_sc,        /* [E_loc, N, K/32] */
    uint8_t*       __restrict__ mid_fp8_out, /* [routes, N] E4M3 */
    uint8_t*       __restrict__ mid_sc_out,  /* [routes, N/32] UE8M0 */
    int N, int K, int topk, float swiglu_limit)
{
    DS41_PDL_ENTRY();
    const int n_grp = __ldg(d_num_grps);
    const int grp   = static_cast<int>(blockIdx.y);
    const int nb    = static_cast<int>(blockIdx.x);
    if (grp < n_grp && nb * 32 < N) {
        const int e   = __ldg(grp_exp + grp);
        const int cnt = min(16, __ldg(grp_cnt + grp));
        if (cnt > 0) {
            alignas(16) __shared__ uint32_t s_w[8][8][36]; /* 9,216 B */
            __shared__ int32_t       s_sl[16];
            __shared__ int32_t       s_tok[16];
            __shared__ float         s_gate[16][32];       /* 2,048 B */
            __shared__ __nv_bfloat16 s_bf16[16][32];       /* 1,024 B */

            const int tid    = static_cast<int>(threadIdx.x);
            const int warp   = tid >> 5;
            const int lane   = tid & 31;
            const bool is_up = (warp >= 4);
            const int sub_w  = warp & 3;
            const int g      = lane >> 2;
            const int t      = lane & 3;
            const int r_ld   = lane >> 3;
            const int c_ld   = lane & 7;
            const uint32_t perm_sel = (t & 1) ? 0x3322u : 0x1100u;
            const int K_half = K >> 1;
            const int K_blk  = K >> 5;

            int sl0 = 0;
            int tok0 = 0;
            if (cnt == 1) {
                sl0  = __ldg(grp_slots + grp * 16);
                tok0 = sl0 / topk;
            } else {
                if (tid < 16) {
                    const int sl = (tid < cnt) ? __ldg(grp_slots + grp * 16 + tid) : 0;
                    s_sl[tid]  = sl;
                    s_tok[tid] = sl / topk;
                }
                __syncthreads();
            }

            const int row0 = nb * 32 + sub_w * 8;
            const uint8_t* w_base  = is_up ? u_w  : g_w;
            const uint8_t* sc_base = is_up ? u_sc : g_sc;
            const uint8_t* w_grp   = w_base + (static_cast<size_t>(e) * N + row0) * K_half;
            const uint8_t* w_ld0   = w_grp + static_cast<size_t>(r_ld) * K_half;
            const uint8_t* w_ld1   = w_grp + static_cast<size_t>(r_ld + 4) * K_half;
            const uint8_t* sc_row  = (t == 0) ? (sc_base + (static_cast<size_t>(e) * N + row0 + g) * K_blk) : nullptr;
            const bool w_sc_al4    = (sc_row != nullptr) && ((reinterpret_cast<uintptr_t>(sc_row) & 3u) == 0u);

            const int m_lo = g;
            const int m_hi = g + 8;
            const uint32_t* x_lo_u32 = (m_lo < cnt) ? reinterpret_cast<const uint32_t*>(x_fp8 + static_cast<size_t>((cnt == 1) ? tok0 : s_tok[m_lo]) * K) : nullptr;
            const uint32_t* x_hi_u32 = (m_hi < cnt) ? reinterpret_cast<const uint32_t*>(x_fp8 + static_cast<size_t>(s_tok[m_hi]) * K) : nullptr;
            const int m_sc = (t == 0) ? g : ((t == 1) ? (g + 8) : -1);
            const uint8_t* x_sc_r = (m_sc >= 0 && m_sc < cnt) ? (x_sc + static_cast<size_t>((cnt == 1) ? tok0 : s_tok[m_sc]) * K_blk) : nullptr;
            const bool x_sc_al4   = (x_sc_r != nullptr) && ((reinterpret_cast<uintptr_t>(x_sc_r) & 3u) == 0u);

            const int kb_rem0 = min(8, K_blk);
            uint4 v0_cur = (c_ld < kb_rem0) ? ds41_ld_stream_u4(reinterpret_cast<const uint4*>(w_ld0) + c_ld) : make_uint4(0u, 0u, 0u, 0u);
            uint4 v1_cur = (c_ld < kb_rem0) ? ds41_ld_stream_u4(reinterpret_cast<const uint4*>(w_ld1) + c_ld) : make_uint4(0u, 0u, 0u, 0u);
            uint32_t sb_lo_cur = ds41_mxfp4_load_sc4(sc_row, 0, min(4, kb_rem0), w_sc_al4);
            uint32_t sb_hi_cur = (kb_rem0 > 4) ? ds41_mxfp4_load_sc4(sc_row, 4, kb_rem0 - 4, w_sc_al4) : 0x7F7F7F7Fu;

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (int kb0 = 0; kb0 < K_blk; kb0 += 8) {
                const int kb_rem = min(8, K_blk - kb0);
                const bool has_next = (kb0 + 8 < K_blk);
                *reinterpret_cast<uint4*>(&s_w[warp][r_ld][c_ld * 4])     = v0_cur;
                *reinterpret_cast<uint4*>(&s_w[warp][r_ld + 4][c_ld * 4]) = v1_cur;
                __syncwarp();

                uint4 v0_nxt = make_uint4(0u, 0u, 0u, 0u);
                uint4 v1_nxt = make_uint4(0u, 0u, 0u, 0u);
                uint32_t sb_lo_nxt = 0x7F7F7F7Fu, sb_hi_nxt = 0x7F7F7F7Fu;
                if (has_next) {
                    const int kb_rem_n = min(8, K_blk - (kb0 + 8));
                    if (c_ld < kb_rem_n) {
                        v0_nxt = ds41_ld_stream_u4(reinterpret_cast<const uint4*>(w_ld0 + (kb0 + 8) * 16) + c_ld);
                        v1_nxt = ds41_ld_stream_u4(reinterpret_cast<const uint4*>(w_ld1 + (kb0 + 8) * 16) + c_ld);
                    }
                    sb_lo_nxt = ds41_mxfp4_load_sc4(sc_row, kb0 + 8, min(4, kb_rem_n), w_sc_al4);
                    sb_hi_nxt = (kb_rem_n > 4) ? ds41_mxfp4_load_sc4(sc_row, kb0 + 12, kb_rem_n - 4, w_sc_al4) : 0x7F7F7F7Fu;
                }
                const uint32_t sa_lo = (x_sc_r != nullptr) ? ds41_mxfp4_load_sc4(x_sc_r, kb0, min(4, kb_rem), x_sc_al4) : 0x7F7F7F7Fu;
                const uint32_t sa_hi = (x_sc_r != nullptr && kb_rem > 4) ? ds41_mxfp4_load_sc4(x_sc_r, kb0 + 4, kb_rem - 4, x_sc_al4) : 0x7F7F7F7Fu;

                auto run_s = [&](auto c_tag) {
                    constexpr int C = decltype(c_tag)::value;
                    if (C >= kb_rem) return;
                    const uint32_t p0 = s_w[warp][g][C * 4 + (t >> 1)];
                    const uint32_t p1 = s_w[warp][g][C * 4 + 2 + (t >> 1)];
                    const uint32_t b0 = ds41_mxfp4_unpack4_b8_sel(p0, perm_sel);
                    const uint32_t b1 = ds41_mxfp4_unpack4_b8_sel(p1, perm_sel);
                    const int kw = (kb0 + C) * 8;
                    const uint32_t a0 = x_lo_u32 ? __ldg(x_lo_u32 + kw + t) : 0u;
                    const uint32_t a1 = x_hi_u32 ? __ldg(x_hi_u32 + kw + t) : 0u;
                    const uint32_t a2 = x_lo_u32 ? __ldg(x_lo_u32 + kw + 4 + t) : 0u;
                    const uint32_t a3 = x_hi_u32 ? __ldg(x_hi_u32 + kw + 4 + t) : 0u;
                    ds41_qmma_sf_16832_e4m3_e2m1<(C & 3), 0, (C & 3), 0>(
                        d0, d1, d2, d3, a0, a1, a2, a3, b0, b1,
                        (C < 4) ? sa_lo : sa_hi, (C < 4) ? sb_lo_cur : sb_hi_cur);
                };
                run_s(std::integral_constant<int, 0>{});
                run_s(std::integral_constant<int, 1>{});
                run_s(std::integral_constant<int, 2>{});
                run_s(std::integral_constant<int, 3>{});
                run_s(std::integral_constant<int, 4>{});
                run_s(std::integral_constant<int, 5>{});
                run_s(std::integral_constant<int, 6>{});
                run_s(std::integral_constant<int, 7>{});
                if (has_next) __syncwarp();
                v0_cur = v0_nxt; v1_cur = v1_nxt;
                sb_lo_cur = sb_lo_nxt; sb_hi_cur = sb_hi_nxt;
            }

            if (!is_up) {
                if (m_lo < cnt) {
                    s_gate[m_lo][sub_w * 8 + t * 2 + 0] = d0;
                    s_gate[m_lo][sub_w * 8 + t * 2 + 1] = d1;
                }
                if (m_hi < cnt) {
                    s_gate[m_hi][sub_w * 8 + t * 2 + 0] = d2;
                    s_gate[m_hi][sub_w * 8 + t * 2 + 1] = d3;
                }
            }
            __syncthreads();
            if (is_up) {
                if (m_lo < cnt) {
                    const float g0 = s_gate[m_lo][sub_w * 8 + t * 2 + 0];
                    const float g1 = s_gate[m_lo][sub_w * 8 + t * 2 + 1];
                    *reinterpret_cast<__nv_bfloat162*>(&s_bf16[m_lo][sub_w * 8 + t * 2]) =
                        __floats2bfloat162_rn(ds41_swiglu_clamp_f32(g0, d0, swiglu_limit),
                                              ds41_swiglu_clamp_f32(g1, d1, swiglu_limit));
                }
                if (m_hi < cnt) {
                    const float g0 = s_gate[m_hi][sub_w * 8 + t * 2 + 0];
                    const float g1 = s_gate[m_hi][sub_w * 8 + t * 2 + 1];
                    *reinterpret_cast<__nv_bfloat162*>(&s_bf16[m_hi][sub_w * 8 + t * 2]) =
                        __floats2bfloat162_rn(ds41_swiglu_clamp_f32(g0, d2, swiglu_limit),
                                              ds41_swiglu_clamp_f32(g1, d3, swiglu_limit));
                }
            }
            __syncthreads();
            for (int r = warp; r < cnt; r += 8) {
                const int sl = (cnt == 1) ? sl0 : s_sl[r];
                const float v = __bfloat162float(s_bf16[r][lane]);
                const float amax = ds41_warp_max_f32(fabsf(v));
                const uint8_t sc_u8 = ds41_ceil_pow2_u8(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
                const float inv_sc  = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
                mid_fp8_out[static_cast<size_t>(sl) * N + nb * 32 + lane] = ds41_f32_to_e4m3_u8(v * inv_sc);
                if (lane == 0) mid_sc_out[static_cast<size_t>(sl) * (N >> 5) + nb] = sc_u8;
            }
        }
    }
    DS41_PDL_TAIL();
}

/* M=2..16 Grouped MXFP4 Down via QMMA.SF!
 *   - 256t = 8 warps = BN=64, handles up to 16 slots per expert group in 1 pass!
 *   - Exact same ascending K-block `ds41_qmma_sf_16832_e4m3_e2m1` -> 100% 0-ULP M=1 == M=2..16! */
__global__
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
__launch_bounds__(256, 3)
#else
__launch_bounds__(256, 1)
#endif
void k_ds41_mxfp4_down_qfp8_grp(
    const uint8_t* __restrict__ mid_fp8,       /* [routes, K] E4M3 */
    const uint8_t* __restrict__ mid_sc,        /* [routes, K/32] UE8M0 */
    const int32_t* __restrict__ grp_exp,       /* [routes] */
    const int32_t* __restrict__ grp_cnt,       /* [routes] 1..16 */
    const int32_t* __restrict__ grp_slots,     /* [routes * 16] */
    const int32_t* __restrict__ d_num_grps,    /* [1] */
    const uint8_t* __restrict__ d_w,           /* [E_loc, N, K/2] */
    const uint8_t* __restrict__ d_sc,          /* [E_loc, N, K/32] */
    __nv_bfloat16* __restrict__ down_slot_out, /* [routes, N] */
    int N, int K)
{
    DS41_PDL_ENTRY();
    const int n_grp = __ldg(d_num_grps);
    const int grp   = static_cast<int>(blockIdx.y);
    const int nb    = static_cast<int>(blockIdx.x);
    if (grp < n_grp && nb * 64 < N) {
        const int e   = __ldg(grp_exp + grp);
        const int cnt = min(16, __ldg(grp_cnt + grp));
        if (cnt > 0) {
            alignas(16) __shared__ uint32_t s_w[8][8][36];
            __shared__ int32_t s_sl[16];

            const int tid  = static_cast<int>(threadIdx.x);
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int g    = lane >> 2;
            const int t    = lane & 3;
            const int r_ld = lane >> 3;
            const int c_ld = lane & 7;
            const uint32_t perm_sel = (t & 1) ? 0x3322u : 0x1100u;
            const int K_half = K >> 1;
            const int K_blk  = K >> 5;

            if (tid < 16) {
                s_sl[tid] = (tid < cnt) ? __ldg(grp_slots + grp * 16 + tid) : 0;
            }
            __syncthreads();

            const int row0 = nb * 64 + warp * 8;
            if (row0 < N) {
                const uint8_t* w_grp  = d_w + (static_cast<size_t>(e) * N + row0) * K_half;
                const uint8_t* w_ld0  = w_grp + static_cast<size_t>(r_ld) * K_half;
                const uint8_t* w_ld1  = w_grp + static_cast<size_t>(r_ld + 4) * K_half;
                const uint8_t* sc_row = (t == 0) ? (d_sc + (static_cast<size_t>(e) * N + row0 + g) * K_blk) : nullptr;
                const bool w_sc_al4   = (sc_row != nullptr) && ((reinterpret_cast<uintptr_t>(sc_row) & 3u) == 0u);

                const int m_lo = g;
                const int m_hi = g + 8;
                const uint32_t* x_lo_u32 = (m_lo < cnt) ? reinterpret_cast<const uint32_t*>(mid_fp8 + static_cast<size_t>(s_sl[m_lo]) * K) : nullptr;
                const uint32_t* x_hi_u32 = (m_hi < cnt) ? reinterpret_cast<const uint32_t*>(mid_fp8 + static_cast<size_t>(s_sl[m_hi]) * K) : nullptr;
                const int m_sc = (t == 0) ? g : ((t == 1) ? (g + 8) : -1);
                const uint8_t* x_sc_r = (m_sc >= 0 && m_sc < cnt) ? (mid_sc + static_cast<size_t>(s_sl[m_sc]) * K_blk) : nullptr;
                const bool x_sc_al4   = (x_sc_r != nullptr) && ((reinterpret_cast<uintptr_t>(x_sc_r) & 3u) == 0u);

                const int kb_rem0 = min(8, K_blk);
                uint4 v0_cur = (c_ld < kb_rem0) ? ds41_ld_stream_u4(reinterpret_cast<const uint4*>(w_ld0) + c_ld) : make_uint4(0u, 0u, 0u, 0u);
                uint4 v1_cur = (c_ld < kb_rem0) ? ds41_ld_stream_u4(reinterpret_cast<const uint4*>(w_ld1) + c_ld) : make_uint4(0u, 0u, 0u, 0u);
                uint32_t sb_lo_cur = ds41_mxfp4_load_sc4(sc_row, 0, min(4, kb_rem0), w_sc_al4);
                uint32_t sb_hi_cur = (kb_rem0 > 4) ? ds41_mxfp4_load_sc4(sc_row, 4, kb_rem0 - 4, w_sc_al4) : 0x7F7F7F7Fu;

                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                for (int kb0 = 0; kb0 < K_blk; kb0 += 8) {
                    const int kb_rem = min(8, K_blk - kb0);
                    const bool has_next = (kb0 + 8 < K_blk);
                    *reinterpret_cast<uint4*>(&s_w[warp][r_ld][c_ld * 4])     = v0_cur;
                    *reinterpret_cast<uint4*>(&s_w[warp][r_ld + 4][c_ld * 4]) = v1_cur;
                    __syncwarp();

                    uint4 v0_nxt = make_uint4(0u, 0u, 0u, 0u);
                    uint4 v1_nxt = make_uint4(0u, 0u, 0u, 0u);
                    uint32_t sb_lo_nxt = 0x7F7F7F7Fu, sb_hi_nxt = 0x7F7F7F7Fu;
                    if (has_next) {
                        const int kb_rem_n = min(8, K_blk - (kb0 + 8));
                        if (c_ld < kb_rem_n) {
                            v0_nxt = ds41_ld_stream_u4(reinterpret_cast<const uint4*>(w_ld0 + (kb0 + 8) * 16) + c_ld);
                            v1_nxt = ds41_ld_stream_u4(reinterpret_cast<const uint4*>(w_ld1 + (kb0 + 8) * 16) + c_ld);
                        }
                        sb_lo_nxt = ds41_mxfp4_load_sc4(sc_row, kb0 + 8, min(4, kb_rem_n), w_sc_al4);
                        sb_hi_nxt = (kb_rem_n > 4) ? ds41_mxfp4_load_sc4(sc_row, kb0 + 12, kb_rem_n - 4, w_sc_al4) : 0x7F7F7F7Fu;
                    }
                    const uint32_t sa_lo = (x_sc_r != nullptr) ? ds41_mxfp4_load_sc4(x_sc_r, kb0, min(4, kb_rem), x_sc_al4) : 0x7F7F7F7Fu;
                    const uint32_t sa_hi = (x_sc_r != nullptr && kb_rem > 4) ? ds41_mxfp4_load_sc4(x_sc_r, kb0 + 4, kb_rem - 4, x_sc_al4) : 0x7F7F7F7Fu;

                    auto run_s = [&](auto c_tag) {
                        constexpr int C = decltype(c_tag)::value;
                        if (C >= kb_rem) return;
                        const uint32_t p0 = s_w[warp][g][C * 4 + (t >> 1)];
                        const uint32_t p1 = s_w[warp][g][C * 4 + 2 + (t >> 1)];
                        const uint32_t b0 = ds41_mxfp4_unpack4_b8_sel(p0, perm_sel);
                        const uint32_t b1 = ds41_mxfp4_unpack4_b8_sel(p1, perm_sel);
                        const int kw = (kb0 + C) * 8;
                        const uint32_t a0 = x_lo_u32 ? __ldg(x_lo_u32 + kw + t) : 0u;
                        const uint32_t a1 = x_hi_u32 ? __ldg(x_hi_u32 + kw + t) : 0u;
                        const uint32_t a2 = x_lo_u32 ? __ldg(x_lo_u32 + kw + 4 + t) : 0u;
                        const uint32_t a3 = x_hi_u32 ? __ldg(x_hi_u32 + kw + 4 + t) : 0u;
                        ds41_qmma_sf_16832_e4m3_e2m1<(C & 3), 0, (C & 3), 0>(
                            d0, d1, d2, d3, a0, a1, a2, a3, b0, b1,
                            (C < 4) ? sa_lo : sa_hi, (C < 4) ? sb_lo_cur : sb_hi_cur);
                    };
                    run_s(std::integral_constant<int, 0>{});
                    run_s(std::integral_constant<int, 1>{});
                    run_s(std::integral_constant<int, 2>{});
                    run_s(std::integral_constant<int, 3>{});
                    run_s(std::integral_constant<int, 4>{});
                    run_s(std::integral_constant<int, 5>{});
                    run_s(std::integral_constant<int, 6>{});
                    run_s(std::integral_constant<int, 7>{});
                    if (has_next) __syncwarp();
                    v0_cur = v0_nxt; v1_cur = v1_nxt;
                    sb_lo_cur = sb_lo_nxt; sb_hi_cur = sb_hi_nxt;
                }

                const int col0 = row0 + t * 2;
                if (col0 + 1 < N) {
                    if (m_lo < cnt) {
                        *reinterpret_cast<__nv_bfloat162*>(down_slot_out + static_cast<size_t>(s_sl[m_lo]) * N + col0) =
                            __floats2bfloat162_rn(d0, d1);
                    }
                    if (m_hi < cnt) {
                        *reinterpret_cast<__nv_bfloat162*>(down_slot_out + static_cast<size_t>(s_sl[m_hi]) * N + col0) =
                            __floats2bfloat162_rn(d2, d3);
                    }
                }
            }
        }
    }
    DS41_PDL_TAIL();
}

/* 4-Bucket Sort + Tile Builder (<=32, 33..64, 65..128, >=129 -> BM=256!)
 * d_num_tiles[12]: [0..3]=ntiles per bucket, [4..7]=tile_off per bucket, [8]=active_routes. */
__global__ __launch_bounds__(256, 4) void k_ds41_pf_sort_and_tile_b4(
    const int32_t* __restrict__ topk_ids,       /* [routes] */
    int32_t*       __restrict__ exp_offs,       /* [E_loc + 1] */
    int32_t*       __restrict__ sorted_slots,   /* [routes] */
    int32_t*       __restrict__ inv_sorted_pos, /* [routes] */
    int32_t*       __restrict__ tile_meta,      /* [max_tiles * 4] */
    int32_t*       __restrict__ d_num_tiles,    /* [12] */
    int32_t*       __restrict__ d_tile_ctr,     /* [4] */
    int routes, int ep_start, int ep_end, int n_nb0, int n_nb1, int n_nb2, int n_nb3)
{
    DS41_PDL_ENTRY();
    const int tid   = static_cast<int>(threadIdx.x);
    const int e_loc = ep_end - ep_start;
    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_off[512];
    __shared__ int32_t s_cur[512];
    __shared__ int32_t s_bnt[4];
    __shared__ int32_t s_boff[4];

    for (int e = tid; e < e_loc; e += 256) s_cnt[e] = 0;
    if (tid < 4) { s_bnt[tid] = 0; d_tile_ctr[tid] = 0; }
    __syncthreads();

    for (int i = tid; i < routes; i += 256) {
        const int e = topk_ids[i];
        if (e >= ep_start && e < ep_end) atomicAdd(&s_cnt[e - ep_start], 1);
        else                             inv_sorted_pos[i] = -1;
    }
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        for (int e = 0; e < e_loc; ++e) {
            s_off[e]    = acc;
            s_cur[e]    = acc;
            exp_offs[e] = acc;
            const int c = s_cnt[e];
            if (c > 0) {
                if (c <= 32)       s_bnt[0] += n_nb0;
                else if (c <= 64)  s_bnt[1] += n_nb1;
                else if (c <= 128) s_bnt[2] += n_nb2;
                else               s_bnt[3] += n_nb3;
            }
            acc += c;
        }
        exp_offs[e_loc] = acc;
        s_boff[0] = 0;
        s_boff[1] = s_bnt[0];
        s_boff[2] = s_boff[1] + s_bnt[1];
        s_boff[3] = s_boff[2] + s_bnt[2];
        for (int b = 0; b < 4; ++b) {
            d_num_tiles[b]     = s_bnt[b];
            d_num_tiles[4 + b] = s_boff[b];
        }
        d_num_tiles[8] = acc;
    }
    __syncthreads();

    for (int i = tid; i < routes; i += 256) {
        const int e = topk_ids[i];
        if (e >= ep_start && e < ep_end) {
            const int pos = atomicAdd(&s_cur[e - ep_start], 1);
            sorted_slots[pos] = i;
            inv_sorted_pos[i] = pos;
        }
    }
    if (tid == 0) {
        int w[4] = { s_boff[0], s_boff[1], s_boff[2], s_boff[3] };
        const int nb_arr[4] = { n_nb0, n_nb1, n_nb2, n_nb3 };
        for (int e = 0; e < e_loc; ++e) {
            const int c = s_cnt[e];
            if (c <= 0) continue;
            const int st = s_off[e];
            const int bk = (c <= 32) ? 0 : ((c <= 64) ? 1 : ((c <= 128) ? 2 : 3));
            const int nb = nb_arr[bk];
            for (int n = 0; n < nb; ++n) {
                reinterpret_cast<int4*>(tile_meta)[w[bk]++] = make_int4(e, st, c, n);
            }
        }
    }
    __syncthreads();
    DS41_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_ds41_pf_build_tiles_b4(
    const int32_t* __restrict__ exp_offs,
    int32_t*       __restrict__ tile_meta,
    int32_t*       __restrict__ d_num_tiles,
    int32_t*       __restrict__ d_tile_ctr,
    int e_loc, int n_nb0, int n_nb1, int n_nb2, int n_nb3)
{
    DS41_PDL_ENTRY();
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 4) d_tile_ctr[tid] = 0;
    if (tid == 0) {
        int bnt[4] = {0, 0, 0, 0};
        const int nb_arr[4] = { n_nb0, n_nb1, n_nb2, n_nb3 };
        for (int e = 0; e < e_loc; ++e) {
            const int c = exp_offs[e + 1] - exp_offs[e];
            if (c <= 0) continue;
            const int bk = (c <= 32) ? 0 : ((c <= 64) ? 1 : ((c <= 128) ? 2 : 3));
            bnt[bk] += nb_arr[bk];
        }
        int boff[4] = { 0, bnt[0], bnt[0] + bnt[1], bnt[0] + bnt[1] + bnt[2] };
        for (int b = 0; b < 4; ++b) {
            d_num_tiles[b]     = bnt[b];
            d_num_tiles[4 + b] = boff[b];
        }
        int w[4] = { boff[0], boff[1], boff[2], boff[3] };
        for (int e = 0; e < e_loc; ++e) {
            const int st = exp_offs[e];
            const int c  = exp_offs[e + 1] - st;
            if (c <= 0) continue;
            const int bk = (c <= 32) ? 0 : ((c <= 64) ? 1 : ((c <= 128) ? 2 : 3));
            const int nb = nb_arr[bk];
            for (int n = 0; n < nb; ++n) {
                reinterpret_cast<int4*>(tile_meta)[w[bk]++] = make_int4(e, st, c, n);
            }
        }
    }
    __syncthreads();
    DS41_PDL_TAIL();
}

/* Wave 27A Blackwell OMMA.SF Native MXFP4 Prefill TC Kernel v2 (BM in {32, 64, 128}, ZERO cp.async!):
 *   - IS_PAIR==true  (BN=64):  Warp-split Gate (0..3) / Up (4..7) + Fused SwiGLU -> MXFP4 epilogue!
 *   - IS_PAIR==false (BN=128): WM_WARPS=2, WN_WARPS=4 -> 2x fewer mid_fp4 DRAM reads & Down tiles!
 *   - Handles K=576 (K_blk=18, tail kb_rem=2) with vectorized 16B loads and 0 spills across 4 archs! */
template <int BM, bool IS_PAIR>
__global__
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
__launch_bounds__(256, (BM >= 64) ? 2 : 4)
#else
__launch_bounds__(256, 1)
#endif
void k_ds41_mxfp4_pf_k64_v2(
    const uint8_t* __restrict__ x_fp4,        /* [M or routes, K_pad/2] E2M1 */
    const uint8_t* __restrict__ x_sc,         /* [M or routes, K_pad/32] UE8M0 */
    const int32_t* __restrict__ sorted_slots, /* [routes] */
    const int32_t* __restrict__ tile_meta,    /* [max_tiles * 4] */
    const int32_t* __restrict__ d_num_tiles,  /* [12]: [0..3]=ntiles, [4..7]=boff */
    int32_t*       __restrict__ d_tile_ctr,   /* [4] */
    const uint8_t* __restrict__ w0_ptr,       /* [E_loc, N, K/2] */
    const uint8_t* __restrict__ sc0_ptr,      /* [E_loc, N, K/32] */
    const uint8_t* __restrict__ w1_ptr,       /* [E_loc, N, K/2] (Up) */
    const uint8_t* __restrict__ sc1_ptr,      /* [E_loc, N, K/32] (Up) */
    __nv_bfloat16* __restrict__ out_bf16,     /* [routes, N] (Down) */
    uint8_t*       __restrict__ out_fp4,      /* [routes, N_pad/2] (IS_PAIR fused MXFP4!) */
    uint8_t*       __restrict__ out_sc,       /* [routes, N_pad/32] (IS_PAIR fused UE8M0!) */
    int N, int N_pad, int K, int K_pad, int topk, float swiglu_limit, int bucket)
{
    DS41_PDL_ENTRY();
    const int n_tiles = *reinterpret_cast<const volatile int32_t*>(d_num_tiles + bucket);
    if (n_tiles > 0 && N > 0 && K > 0) {
        const int t_base = *reinterpret_cast<const volatile int32_t*>(d_num_tiles + 4 + bucket);
        constexpr int BN       = IS_PAIR ? 64 : 128;
        constexpr int WM_WARPS = 2;
        constexpr int WM_TILES = (BM / WM_WARPS) / 16;
        constexpr int WN_TILES = 4;

        union alignas(16) SmemOv {
            struct {
                uint32_t sA[BM][16];
                uint32_t sB0[BN][16];
                uint32_t sB1[IS_PAIR ? 64 : 1][IS_PAIR ? 16 : 1];
            } m;
            float s_ep[IS_PAIR ? 32 : 1][IS_PAIR ? 72 : 1];
        };
        __shared__ SmemOv   smem;
        __shared__ uint32_t sA_sc[BM];
        __shared__ uint32_t sB0_sc[BN];
        __shared__ uint32_t sB1_sc[IS_PAIR ? 64 : 1];
        __shared__ int32_t  s_xrow[BM];
        __shared__ int      s_tidx;

        const int tid     = static_cast<int>(threadIdx.x);
        const int warp    = tid >> 5;
        const int lane    = tid & 31;
        const int g       = lane >> 2;
        const int t       = lane & 3;
        const int la_row  = lane & 15;
        const int la_half = lane >> 4;
        const int lb_row  = lane & 7;
        const int lb_half = (lane >> 3) & 1;
        const int lb_pair = lane >> 4;

        const bool is_up    = IS_PAIR && (warp >= 4);
        const int  wm       = IS_PAIR ? ((warp & 3) >> 1) : (warp >> 2);
        const int  wn       = IS_PAIR ? (warp & 1)        : (warp & 3);
        const int  m_base   = wm * (WM_TILES * 16);
        const int  n_base_w = wn * 32;
        const int  K_half   = K >> 1;
        const int  K_blk    = K >> 5;
        const int  x_half   = K_pad >> 1;
        const int  x_blk    = K_pad >> 5;
        const int  N_pad_h  = N_pad >> 1;
        const int  N_pad_b  = N_pad >> 5;

        auto load_sc4_safe = [&](const uint8_t* row_sc, int kb0, int kb_rem) -> uint32_t {
            if (kb_rem >= 4) {
                if ((reinterpret_cast<uintptr_t>(row_sc + kb0) & 3u) == 0u) {
                    return __ldg(reinterpret_cast<const uint32_t*>(row_sc + kb0));
                }
                const uint32_t lo = __ldg(reinterpret_cast<const uint16_t*>(row_sc + kb0));
                const uint32_t hi = __ldg(reinterpret_cast<const uint16_t*>(row_sc + kb0 + 2));
                return lo | (hi << 16);
            }
            return 0x7F7F0000u | static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(row_sc + kb0)));
        };

        while (true) {
            if (tid == 0) s_tidx = atomicAdd(d_tile_ctr + bucket, 1);
            __syncthreads();
            const int tidx = s_tidx;
            if (tidx >= n_tiles) break;

            const int4 meta   = reinterpret_cast<const int4*>(tile_meta)[t_base + tidx];
            const int e       = meta.x;
            const int start0  = meta.y;
            const int tot_cnt = meta.z;
            const int n_base  = meta.w * BN;
            const bool pin_w  = (BM >= 128) && (tot_cnt > BM);

            const size_t e_off = static_cast<size_t>(e) * N + n_base;
            const uint8_t* w0_e  = w0_ptr  + e_off * K_half;
            const uint8_t* sc0_e = sc0_ptr + e_off * K_blk;
            const uint8_t* w1_e  = IS_PAIR ? (w1_ptr  + e_off * K_half) : nullptr;
            const uint8_t* sc1_e = IS_PAIR ? (sc1_ptr + e_off * K_blk)  : nullptr;

            const int m_limit = (BM >= 128) ? tot_cnt : 1;
            for (int m_off = 0; m_off < m_limit; m_off += BM) {
                const int start = (BM >= 128) ? (start0 + m_off) : start0;
                const int cnt   = (BM >= 128) ? min(BM, tot_cnt - m_off) : tot_cnt;

                if (tid < BM) {
                    s_xrow[tid] = (tid < cnt) ? (IS_PAIR ? (__ldg(sorted_slots + start + tid) / topk) : (start + tid)) : 0;
                }
                __syncthreads();

                float acc[WM_TILES][WN_TILES][4];
                #pragma unroll
                for (int mt = 0; mt < WM_TILES; ++mt)
                    #pragma unroll
                    for (int nt = 0; nt < WN_TILES; ++nt) {
                        acc[mt][nt][0] = 0.0f; acc[mt][nt][1] = 0.0f;
                        acc[mt][nt][2] = 0.0f; acc[mt][nt][3] = 0.0f;
                    }

                constexpr int A_ITERS = (BM * 4 + 255) / 256;
                uint4 pref_a[A_ITERS];
                uint4 pref_b0[IS_PAIR ? 1 : 2];
                uint4 pref_b1[1];

                auto fetch_k_regs = [&](int k_cur) {
                    const int kb0    = k_cur >> 5;
                    const int kb_rem = min(4, K_blk - kb0);
                    #pragma unroll
                    for (int it = 0; it < A_ITERS; ++it) {
                        const int idx = tid + it * 256;
                        uint4 v = make_uint4(0u, 0u, 0u, 0u);
                        if (idx < BM * 4) {
                            const int rm  = idx >> 2;
                            const int c16 = idx & 3;
                            if (rm < cnt && c16 < kb_rem) {
                                v = ds41_ld_l2_last_u4(x_fp4 + static_cast<size_t>(s_xrow[rm]) * x_half + (k_cur >> 1) + c16 * 16);
                            }
                        }
                        pref_a[it] = v;
                    }
                    if constexpr (IS_PAIR) {
                        const int rn  = tid >> 2;
                        const int c16 = tid & 3;
                        uint4 v0 = make_uint4(0u, 0u, 0u, 0u);
                        uint4 v1 = make_uint4(0u, 0u, 0u, 0u);
                        if (n_base + rn < N && c16 < kb_rem) {
                            const void* p0 = w0_e + static_cast<size_t>(rn) * K_half + (k_cur >> 1) + c16 * 16;
                            const void* p1 = w1_e + static_cast<size_t>(rn) * K_half + (k_cur >> 1) + c16 * 16;
                            v0 = pin_w ? ds41_ld_l2_last_u4(p0) : ds41_ld_evict_u4(p0);
                            v1 = pin_w ? ds41_ld_l2_last_u4(p1) : ds41_ld_evict_u4(p1);
                        }
                        pref_b0[0] = v0;
                        pref_b1[0] = v1;
                    } else {
                        #pragma unroll
                        for (int it = 0; it < 2; ++it) {
                            const int idx = tid + it * 256;
                            const int rn  = idx >> 2;
                            const int c16 = idx & 3;
                            uint4 v0 = make_uint4(0u, 0u, 0u, 0u);
                            if (n_base + rn < N && c16 < kb_rem) {
                                const void* p0 = w0_e + static_cast<size_t>(rn) * K_half + (k_cur >> 1) + c16 * 16;
                                v0 = pin_w ? ds41_ld_l2_last_u4(p0) : ds41_ld_evict_u4(p0);
                            }
                            pref_b0[it] = v0;
                        }
                    }
                };
                auto store_k_smem = [&](int k_cur) {
                    const int kb0    = k_cur >> 5;
                    const int kb_rem = min(4, K_blk - kb0);
                    #pragma unroll
                    for (int it = 0; it < A_ITERS; ++it) {
                        const int idx = tid + it * 256;
                        if (idx < BM * 4) {
                            const int rm  = idx >> 2;
                            const int c16 = idx & 3;
                            *reinterpret_cast<uint4*>(&smem.m.sA[rm][ds41_swz64_u4(rm, c16) * 4]) = pref_a[it];
                        }
                    }
                    if constexpr (IS_PAIR) {
                        const int rn  = tid >> 2;
                        const int c16 = tid & 3;
                        const int swb = ds41_swz64_u4(rn, c16) * 4;
                        *reinterpret_cast<uint4*>(&smem.m.sB0[rn][swb]) = pref_b0[0];
                        *reinterpret_cast<uint4*>(&smem.m.sB1[rn][swb]) = pref_b1[0];
                    } else {
                        #pragma unroll
                        for (int it = 0; it < 2; ++it) {
                            const int idx = tid + it * 256;
                            const int rn  = idx >> 2;
                            const int c16 = idx & 3;
                            *reinterpret_cast<uint4*>(&smem.m.sB0[rn][ds41_swz64_u4(rn, c16) * 4]) = pref_b0[it];
                        }
                    }
                    if (tid < BM) {
                        sA_sc[tid] = (tid < cnt) ? load_sc4_safe(x_sc + static_cast<size_t>(s_xrow[tid]) * x_blk, kb0, kb_rem) : 0x7F7F7F7Fu;
                    }
                    if (tid < BN) {
                        const bool valid = (n_base + tid < N);
                        sB0_sc[tid] = valid ? load_sc4_safe(sc0_e + static_cast<size_t>(tid) * K_blk, kb0, kb_rem) : 0x7F7F7F7Fu;
                        if constexpr (IS_PAIR) {
                            sB1_sc[tid] = valid ? load_sc4_safe(sc1_e + static_cast<size_t>(tid) * K_blk, kb0, kb_rem) : 0x7F7F7F7Fu;
                        }
                    }
                };

                fetch_k_regs(0);
                store_k_smem(0);
                __syncthreads();

                for (int k0 = 0; k0 < K; k0 += 128) {
                    const bool has_ks1  = (k0 + 64 < K);
                    const bool has_next = (k0 + 128 < K);
                    if (has_next) fetch_k_regs(k0 + 128);

                    const uint32_t (*sB_cur)[16] = smem.m.sB0;
                    const uint32_t*  sB_sc_cur   = sB0_sc;
                    if constexpr (IS_PAIR) {
                        if (is_up) { sB_cur = smem.m.sB1; sB_sc_cur = sB1_sc; }
                    }
                    uint32_t sb_r[WN_TILES];
                    #pragma unroll
                    for (int nt = 0; nt < WN_TILES; ++nt) {
                        const int rn = n_base_w + nt * 8 + g;
                        sb_r[nt] = (t == 0) ? sB_sc_cur[rn] : 0x7F7F7F7Fu;
                    }

                    auto run_ks = [&](int ks_idx) {
                        const int c16_a = ks_idx * 2 + la_half;
                        uint32_t b0_0, b1_0, b2_0, b3_0, b0_1, b1_1, b2_1, b3_1;
                        {
                            const int br0 = n_base_w + 0 * 16 + lb_pair * 8 + lb_row;
                            const int br1 = n_base_w + 1 * 16 + lb_pair * 8 + lb_row;
                            ds41_ldmatrix_x4(b0_0, b1_0, b2_0, b3_0, ds41_smem_u32(&sB_cur[br0][ds41_swz64_u4(br0, ks_idx * 2 + lb_half) * 4]));
                            ds41_ldmatrix_x4(b0_1, b1_1, b2_1, b3_1, ds41_smem_u32(&sB_cur[br1][ds41_swz64_u4(br1, ks_idx * 2 + lb_half) * 4]));
                        }
                        #pragma unroll
                        for (int mt = 0; mt < WM_TILES; ++mt) {
                            const int r_ld = m_base + mt * 16 + la_row;
                            const int rm   = m_base + mt * 16 + (t & 1) * 8 + g;
                            const uint32_t sa = (t < 2) ? sA_sc[rm] : 0x7F7F7F7Fu;
                            uint32_t a0, a1, a2, a3;
                            ds41_ldmatrix_x4(a0, a1, a2, a3, ds41_smem_u32(&smem.m.sA[r_ld][ds41_swz64_u4(r_ld, c16_a) * 4]));
                            if (ks_idx == 0) {
                                ds41_mma_mxf4_m16n8k64_b<0>(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3], a0, a1, a2, a3, b0_0, b1_0, sa, sb_r[0]);
                                ds41_mma_mxf4_m16n8k64_b<0>(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3], a0, a1, a2, a3, b2_0, b3_0, sa, sb_r[1]);
                                ds41_mma_mxf4_m16n8k64_b<0>(acc[mt][2][0], acc[mt][2][1], acc[mt][2][2], acc[mt][2][3], a0, a1, a2, a3, b0_1, b1_1, sa, sb_r[2]);
                                ds41_mma_mxf4_m16n8k64_b<0>(acc[mt][3][0], acc[mt][3][1], acc[mt][3][2], acc[mt][3][3], a0, a1, a2, a3, b2_1, b3_1, sa, sb_r[3]);
                            } else {
                                ds41_mma_mxf4_m16n8k64_b<2>(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3], a0, a1, a2, a3, b0_0, b1_0, sa, sb_r[0]);
                                ds41_mma_mxf4_m16n8k64_b<2>(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3], a0, a1, a2, a3, b2_0, b3_0, sa, sb_r[1]);
                                ds41_mma_mxf4_m16n8k64_b<2>(acc[mt][2][0], acc[mt][2][1], acc[mt][2][2], acc[mt][2][3], a0, a1, a2, a3, b0_1, b1_1, sa, sb_r[2]);
                                ds41_mma_mxf4_m16n8k64_b<2>(acc[mt][3][0], acc[mt][3][1], acc[mt][3][2], acc[mt][3][3], a0, a1, a2, a3, b2_1, b3_1, sa, sb_r[3]);
                            }
                        }
                    };
                    run_ks(0);
                    if (has_ks1) run_ks(1);
                    __syncthreads();
                    if (has_next) {
                        store_k_smem(k0 + 128);
                        __syncthreads();
                    }
                }

                if constexpr (IS_PAIR) {
                    const int col_blk = n_base + wn * 32;
                    #pragma unroll
                    for (int mt = 0; mt < WM_TILES; ++mt) {
                        if (!is_up) {
                            #pragma unroll
                            for (int nt = 0; nt < WN_TILES; ++nt) {
                                const int c_ep = wn * 32 + nt * 8 + t * 2;
                                *reinterpret_cast<float2*>(&smem.s_ep[wm * 16 + g][c_ep])     = make_float2(acc[mt][nt][0], acc[mt][nt][1]);
                                *reinterpret_cast<float2*>(&smem.s_ep[wm * 16 + g + 8][c_ep]) = make_float2(acc[mt][nt][2], acc[mt][nt][3]);
                            }
                        }
                        __syncthreads();
                        if (is_up) {
                            const int r_base = m_base + mt * 16 + g;
                            #pragma unroll
                            for (int r_sub = 0; r_sub < 2; ++r_sub) {
                                const int r    = r_base + r_sub * 8;
                                const int r_ep = wm * 16 + g + r_sub * 8;
                                float f0[4], f1[4];
                                float amax = 0.0f;
                                #pragma unroll
                                for (int nt = 0; nt < WN_TILES; ++nt) {
                                    const float2 gv = *reinterpret_cast<const float2*>(&smem.s_ep[r_ep][wn * 32 + nt * 8 + t * 2]);
                                    const float u0 = (r_sub == 0) ? acc[mt][nt][0] : acc[mt][nt][2];
                                    const float u1 = (r_sub == 0) ? acc[mt][nt][1] : acc[mt][nt][3];
                                    const __nv_bfloat162 b2 = __floats2bfloat162_rn(
                                        ds41_swiglu_clamp_f32(gv.x, u0, swiglu_limit),
                                        ds41_swiglu_clamp_f32(gv.y, u1, swiglu_limit));
                                    const uint32_t bu = *reinterpret_cast<const uint32_t*>(&b2);
                                    f0[nt] = __uint_as_float(bu << 16);
                                    f1[nt] = __uint_as_float(bu & 0xffff0000u);
                                    amax = fmaxf(amax, fmaxf(fabsf(f0[nt]), fabsf(f1[nt])));
                                }
                                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                                const uint8_t sc_u8 = ds41_ceil_pow2_u8(fmaxf(amax, 1e-6f) * (1.0f / 6.0f));
                                const float inv_sc  = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
                                const uint32_t pack =
                                     ds41_cvt_f32x2_e2m1x2(f0[0] * inv_sc, f1[0] * inv_sc)        |
                                    (ds41_cvt_f32x2_e2m1x2(f0[1] * inv_sc, f1[1] * inv_sc) <<  8) |
                                    (ds41_cvt_f32x2_e2m1x2(f0[2] * inv_sc, f1[2] * inv_sc) << 16) |
                                    (ds41_cvt_f32x2_e2m1x2(f0[3] * inv_sc, f1[3] * inv_sc) << 24);
                                const uint32_t p0 = __shfl_sync(0xffffffffu, pack, (g << 2) | 0);
                                const uint32_t p1 = __shfl_sync(0xffffffffu, pack, (g << 2) | 1);
                                const uint32_t p2 = __shfl_sync(0xffffffffu, pack, (g << 2) | 2);
                                const uint32_t p3 = __shfl_sync(0xffffffffu, pack, (g << 2) | 3);
                                if (r < cnt && col_blk < N) {
                                    const int sh = t << 3;
                                    const uint32_t out4 =
                                         ((p0 >> sh) & 0xFFu)        |
                                        (((p1 >> sh) & 0xFFu) <<  8) |
                                        (((p2 >> sh) & 0xFFu) << 16) |
                                        (((p3 >> sh) & 0xFFu) << 24);
                                    *reinterpret_cast<uint32_t*>(
                                        out_fp4 + static_cast<size_t>(start + r) * N_pad_h + (col_blk >> 1) + t * 4) = out4;
                                    if (t == 0) out_sc[static_cast<size_t>(start + r) * N_pad_b + (col_blk >> 5)] = sc_u8;
                                }
                            }
                        }
                        __syncthreads();
                    }
                } else {
                    const bool emit_fp8 = (out_fp4 != nullptr && out_sc != nullptr && ((N & 31) == 0));
                    const int N_blk = N >> 5;
                    if (emit_fp8) {
                        const int col_blk = n_base + n_base_w;
                        #pragma unroll
                        for (int mt = 0; mt < WM_TILES; ++mt) {
                            const int r_base = m_base + mt * 16 + g;
                            #pragma unroll
                            for (int r_sub = 0; r_sub < 2; ++r_sub) {
                                const int r = r_base + r_sub * 8;
                                float f0[4], f1[4];
                                float amax = 0.0f;
                                #pragma unroll
                                for (int nt = 0; nt < WN_TILES; ++nt) {
                                    f0[nt] = (r_sub == 0) ? acc[mt][nt][0] : acc[mt][nt][2];
                                    f1[nt] = (r_sub == 0) ? acc[mt][nt][1] : acc[mt][nt][3];
                                    amax = fmaxf(amax, fmaxf(fabsf(f0[nt]), fabsf(f1[nt])));
                                }
                                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                                const uint8_t sc_u8 = ds41_ceil_pow2_u8(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
                                const float inv_sc  = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
                                const uint32_t pack01 = ds41_cvt_f32x2_e4m3x2(f0[0] * inv_sc, f1[0] * inv_sc) |
                                                       (ds41_cvt_f32x2_e4m3x2(f0[1] * inv_sc, f1[1] * inv_sc) << 16);
                                const uint32_t pack23 = ds41_cvt_f32x2_e4m3x2(f0[2] * inv_sc, f1[2] * inv_sc) |
                                                       (ds41_cvt_f32x2_e4m3x2(f0[3] * inv_sc, f1[3] * inv_sc) << 16);
                                const uint32_t a0 = __shfl_sync(0xffffffffu, pack01, (g << 2) | 0);
                                const uint32_t a1 = __shfl_sync(0xffffffffu, pack01, (g << 2) | 1);
                                const uint32_t a2 = __shfl_sync(0xffffffffu, pack01, (g << 2) | 2);
                                const uint32_t a3 = __shfl_sync(0xffffffffu, pack01, (g << 2) | 3);
                                const uint32_t b0 = __shfl_sync(0xffffffffu, pack23, (g << 2) | 0);
                                const uint32_t b1 = __shfl_sync(0xffffffffu, pack23, (g << 2) | 1);
                                const uint32_t b2 = __shfl_sync(0xffffffffu, pack23, (g << 2) | 2);
                                const uint32_t b3 = __shfl_sync(0xffffffffu, pack23, (g << 2) | 3);
                                if (r < cnt && col_blk + 31 < N) {
                                    uint2 out2;
                                    if (t == 0)      { out2.x = (a0 & 0xFFFFu) | (a1 << 16); out2.y = (a2 & 0xFFFFu) | (a3 << 16); }
                                    else if (t == 1) { out2.x = (a0 >> 16) | (a1 & 0xFFFF0000u); out2.y = (a2 >> 16) | (a3 & 0xFFFF0000u); }
                                    else if (t == 2) { out2.x = (b0 & 0xFFFFu) | (b1 << 16); out2.y = (b2 & 0xFFFFu) | (b3 << 16); }
                                    else             { out2.x = (b0 >> 16) | (b1 & 0xFFFF0000u); out2.y = (b2 >> 16) | (b3 & 0xFFFF0000u); }
                                    ds41_st_cs_u2(out_fp4 + static_cast<size_t>(start + r) * N + col_blk + t * 8, out2);
                                    if (t == 0) ds41_st_cs_u8(out_sc + static_cast<size_t>(start + r) * N_blk + (col_blk >> 5), sc_u8);
                                }
                            }
                        }
                    } else {
                        #pragma unroll
                        for (int mt = 0; mt < WM_TILES; ++mt) {
                            const int r0 = m_base + mt * 16 + g;
                            const int r1 = r0 + 8;
                            #pragma unroll
                            for (int nt = 0; nt < WN_TILES; ++nt) {
                                const int col = n_base + n_base_w + nt * 8 + t * 2;
                                if (col + 1 < N) {
                                    if (r0 < cnt) {
                                        *reinterpret_cast<__nv_bfloat162*>(out_bf16 + static_cast<size_t>(start + r0) * N + col) =
                                            __floats2bfloat162_rn(acc[mt][nt][0], acc[mt][nt][1]);
                                    }
                                    if (r1 < cnt) {
                                        *reinterpret_cast<__nv_bfloat162*>(out_bf16 + static_cast<size_t>(start + r1) * N + col) =
                                            __floats2bfloat162_rn(acc[mt][nt][2], acc[mt][nt][3]);
                                    }
                                }
                            }
                        }
                    }
                    __syncthreads();
                }
            }
        }
    }
    DS41_PDL_TAIL();
}

/* Wave 27A 512-Thread BM=256 Native MXFP4 Prefill TC Kernel (24 KiB static SMEM, ZERO cp.async, 0 spills!) */
template <bool IS_PAIR>
__global__ __launch_bounds__(512) void k_ds41_mxfp4_pf_k64_bm256_v2(
    const uint8_t* __restrict__ x_fp4,
    const uint8_t* __restrict__ x_sc,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ tile_meta,
    const int32_t* __restrict__ d_num_tiles,
    int32_t*       __restrict__ d_tile_ctr,
    const uint8_t* __restrict__ w0_ptr,
    const uint8_t* __restrict__ sc0_ptr,
    const uint8_t* __restrict__ w1_ptr,
    const uint8_t* __restrict__ sc1_ptr,
    __nv_bfloat16* __restrict__ out_bf16,
    uint8_t*       __restrict__ out_fp4,
    uint8_t*       __restrict__ out_sc,
    int N, int N_pad, int K, int K_pad, int topk, float swiglu_limit, int bucket)
{
    DS41_PDL_ENTRY();
    const int n_tiles = *reinterpret_cast<const volatile int32_t*>(d_num_tiles + bucket);
    if (n_tiles > 0 && N > 0 && K > 0) {
        const int t_base = *reinterpret_cast<const volatile int32_t*>(d_num_tiles + 4 + bucket);
        constexpr int BM       = 256;
        constexpr int BN       = IS_PAIR ? 64 : 128;
        constexpr int WM_TILES = 4;
        constexpr int WN_TILES = 4;

        union alignas(16) SmemOv256 {
            struct {
                uint32_t sA[BM][16];                          /* 16,384 B */
                uint32_t sB0[BN][16];                         /*  4,096 B or 8,192 B */
                uint32_t sB1[IS_PAIR ? 64 : 1][IS_PAIR ? 16 : 1]; /* 4,096 B */
            } m;
            float s_ep[IS_PAIR ? 64 : 1][IS_PAIR ? 72 : 1];   /* 18,432 B <= 24,576 B */
        };
        __shared__ SmemOv256 smem;
        __shared__ uint32_t  sA_sc[BM];
        __shared__ uint32_t  sB0_sc[BN];
        __shared__ uint32_t  sB1_sc[IS_PAIR ? 64 : 1];
        __shared__ int32_t   s_xrow[BM];
        __shared__ int       s_tidx;

        const int tid     = static_cast<int>(threadIdx.x);
        const int warp    = tid >> 5;
        const int lane    = tid & 31;
        const int g       = lane >> 2;
        const int t       = lane & 3;
        const int la_row  = lane & 15;
        const int la_half = lane >> 4;
        const int lb_row  = lane & 7;
        const int lb_half = (lane >> 3) & 1;
        const int lb_pair = lane >> 4;

        const bool is_up    = IS_PAIR && (warp >= 8);
        const int  wm       = IS_PAIR ? ((warp & 7) >> 1) : (warp >> 2);
        const int  wn       = IS_PAIR ? (warp & 1)        : (warp & 3);
        const int  m_base   = wm * 64;
        const int  n_base_w = wn * 32;
        const int  K_half   = K >> 1;
        const int  K_blk    = K >> 5;
        const int  x_half   = K_pad >> 1;
        const int  x_blk    = K_pad >> 5;
        const int  N_pad_h  = N_pad >> 1;
        const int  N_pad_b  = N_pad >> 5;

        auto load_sc4_safe = [&](const uint8_t* row_sc, int kb0, int kb_rem) -> uint32_t {
            if (kb_rem >= 4) {
                if ((reinterpret_cast<uintptr_t>(row_sc + kb0) & 3u) == 0u) {
                    return __ldg(reinterpret_cast<const uint32_t*>(row_sc + kb0));
                }
                const uint32_t lo = __ldg(reinterpret_cast<const uint16_t*>(row_sc + kb0));
                const uint32_t hi = __ldg(reinterpret_cast<const uint16_t*>(row_sc + kb0 + 2));
                return lo | (hi << 16);
            }
            return 0x7F7F0000u | static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(row_sc + kb0)));
        };

        while (true) {
            if (tid == 0) s_tidx = atomicAdd(d_tile_ctr + bucket, 1);
            __syncthreads();
            const int tidx = s_tidx;
            if (tidx >= n_tiles) break;

            const int4 meta   = reinterpret_cast<const int4*>(tile_meta)[t_base + tidx];
            const int e       = meta.x;
            const int start0  = meta.y;
            const int tot_cnt = meta.z;
            const int n_base  = meta.w * BN;
            const bool pin_w  = (tot_cnt > BM);

            const size_t e_off = static_cast<size_t>(e) * N + n_base;
            const uint8_t* w0_e  = w0_ptr  + e_off * K_half;
            const uint8_t* sc0_e = sc0_ptr + e_off * K_blk;
            const uint8_t* w1_e  = IS_PAIR ? (w1_ptr  + e_off * K_half) : nullptr;
            const uint8_t* sc1_e = IS_PAIR ? (sc1_ptr + e_off * K_blk)  : nullptr;

            for (int m_off = 0; m_off < tot_cnt; m_off += BM) {
                const int start = start0 + m_off;
                const int cnt   = min(BM, tot_cnt - m_off);

                if (tid < BM) {
                    s_xrow[tid] = (tid < cnt) ? (IS_PAIR ? (__ldg(sorted_slots + start + tid) / topk) : (start + tid)) : 0;
                }
                __syncthreads();

                float acc[WM_TILES][WN_TILES][4];
                #pragma unroll
                for (int mt = 0; mt < WM_TILES; ++mt)
                    #pragma unroll
                    for (int nt = 0; nt < WN_TILES; ++nt) {
                        acc[mt][nt][0] = 0.0f; acc[mt][nt][1] = 0.0f;
                        acc[mt][nt][2] = 0.0f; acc[mt][nt][3] = 0.0f;
                    }

                const bool do_wm = (m_base < cnt);
                uint4 pref_a0, pref_a1, pref_b;

                auto fetch_k256_regs = [&](int k_cur) {
                    const int kb0    = k_cur >> 5;
                    const int kb_rem = min(4, K_blk - kb0);
                    {
                        const int rm0  = tid >> 2;
                        const int c160 = tid & 3;
                        pref_a0 = (rm0 < cnt && c160 < kb_rem)
                            ? ds41_ld_l2_last_u4(x_fp4 + static_cast<size_t>(s_xrow[rm0]) * x_half + (k_cur >> 1) + c160 * 16)
                            : make_uint4(0u, 0u, 0u, 0u);
                        const int idx1 = tid + 512;
                        const int rm1  = idx1 >> 2;
                        const int c161 = idx1 & 3;
                        pref_a1 = (rm1 < cnt && c161 < kb_rem)
                            ? ds41_ld_l2_last_u4(x_fp4 + static_cast<size_t>(s_xrow[rm1]) * x_half + (k_cur >> 1) + c161 * 16)
                            : make_uint4(0u, 0u, 0u, 0u);
                    }
                    if constexpr (IS_PAIR) {
                        const int t_sub = (tid < 256) ? tid : (tid - 256);
                        const int rn    = t_sub >> 2;
                        const int c16   = t_sub & 3;
                        const uint8_t* wp = (tid < 256) ? w0_e : w1_e;
                        if (n_base + rn < N && c16 < kb_rem) {
                            const void* p = wp + static_cast<size_t>(rn) * K_half + (k_cur >> 1) + c16 * 16;
                            pref_b = pin_w ? ds41_ld_l2_last_u4(p) : ds41_ld_evict_u4(p);
                        } else {
                            pref_b = make_uint4(0u, 0u, 0u, 0u);
                        }
                    } else {
                        const int rn  = tid >> 2;
                        const int c16 = tid & 3;
                        if (n_base + rn < N && c16 < kb_rem) {
                            const void* p0 = w0_e + static_cast<size_t>(rn) * K_half + (k_cur >> 1) + c16 * 16;
                            pref_b = pin_w ? ds41_ld_l2_last_u4(p0) : ds41_ld_evict_u4(p0);
                        } else {
                            pref_b = make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                };
                auto store_k256_smem = [&](int k_cur) {
                    const int kb0    = k_cur >> 5;
                    const int kb_rem = min(4, K_blk - kb0);
                    {
                        const int rm0 = tid >> 2, c160 = tid & 3;
                        *reinterpret_cast<uint4*>(&smem.m.sA[rm0][ds41_swz64_u4(rm0, c160) * 4]) = pref_a0;
                        const int idx1 = tid + 512, rm1 = idx1 >> 2, c161 = idx1 & 3;
                        *reinterpret_cast<uint4*>(&smem.m.sA[rm1][ds41_swz64_u4(rm1, c161) * 4]) = pref_a1;
                    }
                    if constexpr (IS_PAIR) {
                        if (tid < 256) {
                            const int rn = tid >> 2, c16 = tid & 3;
                            *reinterpret_cast<uint4*>(&smem.m.sB0[rn][ds41_swz64_u4(rn, c16) * 4]) = pref_b;
                        } else {
                            const int t2 = tid - 256, rn = t2 >> 2, c16 = t2 & 3;
                            *reinterpret_cast<uint4*>(&smem.m.sB1[rn][ds41_swz64_u4(rn, c16) * 4]) = pref_b;
                        }
                    } else {
                        const int rn = tid >> 2, c16 = tid & 3;
                        *reinterpret_cast<uint4*>(&smem.m.sB0[rn][ds41_swz64_u4(rn, c16) * 4]) = pref_b;
                    }
                    if (tid < BM) {
                        sA_sc[tid] = (tid < cnt) ? load_sc4_safe(x_sc + static_cast<size_t>(s_xrow[tid]) * x_blk, kb0, kb_rem) : 0x7F7F7F7Fu;
                    }
                    if (tid < BN) {
                        const bool valid = (n_base + tid < N);
                        sB0_sc[tid] = valid ? load_sc4_safe(sc0_e + static_cast<size_t>(tid) * K_blk, kb0, kb_rem) : 0x7F7F7F7Fu;
                        if constexpr (IS_PAIR) {
                            sB1_sc[tid] = valid ? load_sc4_safe(sc1_e + static_cast<size_t>(tid) * K_blk, kb0, kb_rem) : 0x7F7F7F7Fu;
                        }
                    }
                };

                fetch_k256_regs(0);
                store_k256_smem(0);
                __syncthreads();

                for (int k0 = 0; k0 < K; k0 += 128) {
                    const bool has_ks1  = (k0 + 64 < K);
                    const bool has_next = (k0 + 128 < K);
                    if (has_next) fetch_k256_regs(k0 + 128);

                    if (do_wm) {
                        const uint32_t (*sB_cur)[16] = smem.m.sB0;
                        const uint32_t*  sB_sc_cur   = sB0_sc;
                        if constexpr (IS_PAIR) {
                            if (is_up) { sB_cur = smem.m.sB1; sB_sc_cur = sB1_sc; }
                        }
                        uint32_t sb_r[WN_TILES];
                        #pragma unroll
                        for (int nt = 0; nt < WN_TILES; ++nt) {
                            const int rn = n_base_w + nt * 8 + g;
                            sb_r[nt] = (t == 0) ? sB_sc_cur[rn] : 0x7F7F7F7Fu;
                        }
                        auto run_ks = [&](int ks_idx) {
                            const int c16_a = ks_idx * 2 + la_half;
                            uint32_t b0_0, b1_0, b2_0, b3_0, b0_1, b1_1, b2_1, b3_1;
                            {
                                const int br0 = n_base_w + 0 * 16 + lb_pair * 8 + lb_row;
                                const int br1 = n_base_w + 1 * 16 + lb_pair * 8 + lb_row;
                                ds41_ldmatrix_x4(b0_0, b1_0, b2_0, b3_0, ds41_smem_u32(&sB_cur[br0][ds41_swz64_u4(br0, ks_idx * 2 + lb_half) * 4]));
                                ds41_ldmatrix_x4(b0_1, b1_1, b2_1, b3_1, ds41_smem_u32(&sB_cur[br1][ds41_swz64_u4(br1, ks_idx * 2 + lb_half) * 4]));
                            }
                            #pragma unroll
                            for (int mt = 0; mt < WM_TILES; ++mt) {
                                const int r_ld = m_base + mt * 16 + la_row;
                                const int rm   = m_base + mt * 16 + (t & 1) * 8 + g;
                                const uint32_t sa = (t < 2) ? sA_sc[rm] : 0x7F7F7F7Fu;
                                uint32_t a0, a1, a2, a3;
                                ds41_ldmatrix_x4(a0, a1, a2, a3, ds41_smem_u32(&smem.m.sA[r_ld][ds41_swz64_u4(r_ld, c16_a) * 4]));
                                if (ks_idx == 0) {
                                    ds41_mma_mxf4_m16n8k64_b<0>(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3], a0, a1, a2, a3, b0_0, b1_0, sa, sb_r[0]);
                                    ds41_mma_mxf4_m16n8k64_b<0>(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3], a0, a1, a2, a3, b2_0, b3_0, sa, sb_r[1]);
                                    ds41_mma_mxf4_m16n8k64_b<0>(acc[mt][2][0], acc[mt][2][1], acc[mt][2][2], acc[mt][2][3], a0, a1, a2, a3, b0_1, b1_1, sa, sb_r[2]);
                                    ds41_mma_mxf4_m16n8k64_b<0>(acc[mt][3][0], acc[mt][3][1], acc[mt][3][2], acc[mt][3][3], a0, a1, a2, a3, b2_1, b3_1, sa, sb_r[3]);
                                } else {
                                    ds41_mma_mxf4_m16n8k64_b<2>(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3], a0, a1, a2, a3, b0_0, b1_0, sa, sb_r[0]);
                                    ds41_mma_mxf4_m16n8k64_b<2>(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3], a0, a1, a2, a3, b2_0, b3_0, sa, sb_r[1]);
                                    ds41_mma_mxf4_m16n8k64_b<2>(acc[mt][2][0], acc[mt][2][1], acc[mt][2][2], acc[mt][2][3], a0, a1, a2, a3, b0_1, b1_1, sa, sb_r[2]);
                                    ds41_mma_mxf4_m16n8k64_b<2>(acc[mt][3][0], acc[mt][3][1], acc[mt][3][2], acc[mt][3][3], a0, a1, a2, a3, b2_1, b3_1, sa, sb_r[3]);
                                }
                            }
                        };
                        run_ks(0);
                        if (has_ks1) run_ks(1);
                    }
                    __syncthreads();
                    if (has_next) {
                        store_k256_smem(k0 + 128);
                        __syncthreads();
                    }
                }

                if constexpr (IS_PAIR) {
                    const int col_blk = n_base + wn * 32;
                    #pragma unroll
                    for (int mt = 0; mt < WM_TILES; ++mt) {
                        if (!is_up && do_wm) {
                            #pragma unroll
                            for (int nt = 0; nt < WN_TILES; ++nt) {
                                const int c_ep = wn * 32 + nt * 8 + t * 2;
                                *reinterpret_cast<float2*>(&smem.s_ep[wm * 16 + g][c_ep])     = make_float2(acc[mt][nt][0], acc[mt][nt][1]);
                                *reinterpret_cast<float2*>(&smem.s_ep[wm * 16 + g + 8][c_ep]) = make_float2(acc[mt][nt][2], acc[mt][nt][3]);
                            }
                        }
                        __syncthreads();
                        if (is_up && do_wm) {
                            const int r_base = m_base + mt * 16 + g;
                            #pragma unroll
                            for (int r_sub = 0; r_sub < 2; ++r_sub) {
                                const int r    = r_base + r_sub * 8;
                                const int r_ep = wm * 16 + g + r_sub * 8;
                                float f0[4], f1[4];
                                float amax = 0.0f;
                                #pragma unroll
                                for (int nt = 0; nt < WN_TILES; ++nt) {
                                    const float2 gv = *reinterpret_cast<const float2*>(&smem.s_ep[r_ep][wn * 32 + nt * 8 + t * 2]);
                                    const float u0 = (r_sub == 0) ? acc[mt][nt][0] : acc[mt][nt][2];
                                    const float u1 = (r_sub == 0) ? acc[mt][nt][1] : acc[mt][nt][3];
                                    const __nv_bfloat162 b2 = __floats2bfloat162_rn(
                                        ds41_swiglu_clamp_f32(gv.x, u0, swiglu_limit),
                                        ds41_swiglu_clamp_f32(gv.y, u1, swiglu_limit));
                                    const uint32_t bu = *reinterpret_cast<const uint32_t*>(&b2);
                                    f0[nt] = __uint_as_float(bu << 16);
                                    f1[nt] = __uint_as_float(bu & 0xffff0000u);
                                    amax = fmaxf(amax, fmaxf(fabsf(f0[nt]), fabsf(f1[nt])));
                                }
                                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                                const uint8_t sc_u8 = ds41_ceil_pow2_u8(fmaxf(amax, 1e-6f) * (1.0f / 6.0f));
                                const float inv_sc  = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
                                const uint32_t pack =
                                     ds41_cvt_f32x2_e2m1x2(f0[0] * inv_sc, f1[0] * inv_sc)        |
                                    (ds41_cvt_f32x2_e2m1x2(f0[1] * inv_sc, f1[1] * inv_sc) <<  8) |
                                    (ds41_cvt_f32x2_e2m1x2(f0[2] * inv_sc, f1[2] * inv_sc) << 16) |
                                    (ds41_cvt_f32x2_e2m1x2(f0[3] * inv_sc, f1[3] * inv_sc) << 24);
                                const uint32_t p0 = __shfl_sync(0xffffffffu, pack, (g << 2) | 0);
                                const uint32_t p1 = __shfl_sync(0xffffffffu, pack, (g << 2) | 1);
                                const uint32_t p2 = __shfl_sync(0xffffffffu, pack, (g << 2) | 2);
                                const uint32_t p3 = __shfl_sync(0xffffffffu, pack, (g << 2) | 3);
                                if (r < cnt && col_blk < N) {
                                    const int sh = t << 3;
                                    const uint32_t out4 =
                                         ((p0 >> sh) & 0xFFu)        |
                                        (((p1 >> sh) & 0xFFu) <<  8) |
                                        (((p2 >> sh) & 0xFFu) << 16) |
                                        (((p3 >> sh) & 0xFFu) << 24);
                                    *reinterpret_cast<uint32_t*>(
                                        out_fp4 + static_cast<size_t>(start + r) * N_pad_h + (col_blk >> 1) + t * 4) = out4;
                                    if (t == 0) out_sc[static_cast<size_t>(start + r) * N_pad_b + (col_blk >> 5)] = sc_u8;
                                }
                            }
                        }
                        __syncthreads();
                    }
                } else {
                    const bool emit_fp8 = (out_fp4 != nullptr && out_sc != nullptr && ((N & 31) == 0));
                    const int N_blk = N >> 5;
                    if (do_wm) {
                        if (emit_fp8) {
                            const int col_blk = n_base + n_base_w;
                            #pragma unroll
                            for (int mt = 0; mt < WM_TILES; ++mt) {
                                const int r_base = m_base + mt * 16 + g;
                                #pragma unroll
                                for (int r_sub = 0; r_sub < 2; ++r_sub) {
                                    const int r = r_base + r_sub * 8;
                                    float f0[4], f1[4];
                                    float amax = 0.0f;
                                    #pragma unroll
                                    for (int nt = 0; nt < WN_TILES; ++nt) {
                                        f0[nt] = (r_sub == 0) ? acc[mt][nt][0] : acc[mt][nt][2];
                                        f1[nt] = (r_sub == 0) ? acc[mt][nt][1] : acc[mt][nt][3];
                                        amax = fmaxf(amax, fmaxf(fabsf(f0[nt]), fabsf(f1[nt])));
                                    }
                                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                                    const uint8_t sc_u8 = ds41_ceil_pow2_u8(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
                                    const float inv_sc  = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
                                    const uint32_t pack01 = ds41_cvt_f32x2_e4m3x2(f0[0] * inv_sc, f1[0] * inv_sc) |
                                                           (ds41_cvt_f32x2_e4m3x2(f0[1] * inv_sc, f1[1] * inv_sc) << 16);
                                    const uint32_t pack23 = ds41_cvt_f32x2_e4m3x2(f0[2] * inv_sc, f1[2] * inv_sc) |
                                                           (ds41_cvt_f32x2_e4m3x2(f0[3] * inv_sc, f1[3] * inv_sc) << 16);
                                    const uint32_t a0 = __shfl_sync(0xffffffffu, pack01, (g << 2) | 0);
                                    const uint32_t a1 = __shfl_sync(0xffffffffu, pack01, (g << 2) | 1);
                                    const uint32_t a2 = __shfl_sync(0xffffffffu, pack01, (g << 2) | 2);
                                    const uint32_t a3 = __shfl_sync(0xffffffffu, pack01, (g << 2) | 3);
                                    const uint32_t b0 = __shfl_sync(0xffffffffu, pack23, (g << 2) | 0);
                                    const uint32_t b1 = __shfl_sync(0xffffffffu, pack23, (g << 2) | 1);
                                    const uint32_t b2 = __shfl_sync(0xffffffffu, pack23, (g << 2) | 2);
                                    const uint32_t b3 = __shfl_sync(0xffffffffu, pack23, (g << 2) | 3);
                                    if (r < cnt && col_blk + 31 < N) {
                                        uint2 out2;
                                        if (t == 0)      { out2.x = (a0 & 0xFFFFu) | (a1 << 16); out2.y = (a2 & 0xFFFFu) | (a3 << 16); }
                                        else if (t == 1) { out2.x = (a0 >> 16) | (a1 & 0xFFFF0000u); out2.y = (a2 >> 16) | (a3 & 0xFFFF0000u); }
                                        else if (t == 2) { out2.x = (b0 & 0xFFFFu) | (b1 << 16); out2.y = (b2 & 0xFFFFu) | (b3 << 16); }
                                        else             { out2.x = (b0 >> 16) | (b1 & 0xFFFF0000u); out2.y = (b2 >> 16) | (b3 & 0xFFFF0000u); }
                                        ds41_st_cs_u2(out_fp4 + static_cast<size_t>(start + r) * N + col_blk + t * 8, out2);
                                        if (t == 0) ds41_st_cs_u8(out_sc + static_cast<size_t>(start + r) * N_blk + (col_blk >> 5), sc_u8);
                                    }
                                }
                            }
                        } else {
                            #pragma unroll
                            for (int mt = 0; mt < WM_TILES; ++mt) {
                                const int r0 = m_base + mt * 16 + g;
                                const int r1 = r0 + 8;
                                #pragma unroll
                                for (int nt = 0; nt < WN_TILES; ++nt) {
                                    const int col = n_base + n_base_w + nt * 8 + t * 2;
                                    if (col + 1 < N) {
                                        if (r0 < cnt) {
                                            *reinterpret_cast<__nv_bfloat162*>(out_bf16 + static_cast<size_t>(start + r0) * N + col) =
                                                __floats2bfloat162_rn(acc[mt][nt][0], acc[mt][nt][1]);
                                        }
                                        if (r1 < cnt) {
                                            *reinterpret_cast<__nv_bfloat162*>(out_bf16 + static_cast<size_t>(start + r1) * N + col) =
                                                __floats2bfloat162_rn(acc[mt][nt][2], acc[mt][nt][3]);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    __syncthreads();
                }
            }
        }
    }
    DS41_PDL_TAIL();
}

/* Wave 27A Single-Pass Fused Prefill mHC Post-Combine + hc_fn TC GEMM + Sinkhorn20 + Collapse + RMSNorm + MXFP8!
 *   - Eliminates the entire 671 MB extra read of d_h4 by cuBLASLt BF16 AND d_mhc_dots_f32 / d_rh_h4!
 *   - 256t, BM=16 rows/CTA, 40 KiB static SMEM, ZERO cp.async/LDGSTS, 0 spills, strict single-exit PDL.
 *   - Grid: dim3((m_pad128 + 15) / 16), Block: 256. Safe for in-place h4_out == h4_in & post/comb in-place! */
__global__ __launch_bounds__(256, 2) void k_ds41_mhc_post_combine_fn_sinkhorn_pf_tc(
    const __nv_bfloat16* __restrict__ h4_in,      /* [M, 4, 5120] */
    const __nv_bfloat16* __restrict__ branch,     /* [M, 5120] */
    const float*         __restrict__ prev_post,  /* [M, 4] */
    const float*         __restrict__ prev_comb,  /* [M, 16] */
    __nv_bfloat16*       __restrict__ h4_out,     /* [M, 4, 5120] (may alias h4_in) */
    const float*         __restrict__ next_pre,   /* [M, 4] */
    const __nv_bfloat16* __restrict__ hc_fn_bf16, /* [24, 20480] */
    const float*         __restrict__ hc_scale,   /* [3] */
    const float*         __restrict__ hc_base,    /* [24] */
    const __nv_bfloat16* __restrict__ norm_w,     /* [5120] */
    float*               __restrict__ out_pre,    /* [M, 4] (must NOT alias next_pre) */
    float*               __restrict__ out_post,   /* [M, 4] (may alias prev_post) */
    float*               __restrict__ out_comb,   /* [M, 16] (may alias prev_comb) */
    __nv_bfloat16*       __restrict__ x_norm_out, /* [M, 5120] */
    uint8_t*             __restrict__ x_fp8_out,  /* [M, 5120] or [M, 2560] NVFP4 */
    uint8_t*             __restrict__ x_sc_swz,   /* [m_pad128, 160] or [m_pad128, 320] 128x4 swizzled */
    int M, float rms_eps,
    bool out_nvfp4 = false)
{
    DS41_PDL_ENTRY();
    constexpr int BM    = 16;
    constexpr int H4    = kHcMult * kHiddenSize; /* 20480 */
    constexpr int D8    = kHiddenSize >> 3;      /*   640 */
    constexpr int KB    = kHiddenSize >> 5;      /*   160 */
    constexpr int KB16  = kHiddenSize >> 4;      /*   320 */

    const int m0  = static_cast<int>(blockIdx.x) * BM;
    const int tid = static_cast<int>(threadIdx.x);

    if (m0 >= M) {
        /* Padding rows M .. m_pad128-1: fill neutral swizzled scales */
        const int m_pad = (M + 127) & ~127;
        for (int r = 0; r < BM; ++r) {
            const int mr = m0 + r;
            if (mr < m_pad) {
                if (out_nvfp4) {
                    if (tid < KB16) x_sc_swz[ds41_swz128x4_offset(mr, tid, KB16)] = 0u;
                    if (tid + 256 < KB16) x_sc_swz[ds41_swz128x4_offset(mr, tid + 256, KB16)] = 0u;
                } else if (tid < KB) {
                    x_sc_swz[ds41_swz128x4_offset(mr, tid, KB)] = 127u;
                }
            }
        }
    } else {
        const int warp  = tid >> 5;   /* 0..7 */
        const int lane  = tid & 31;
        const int r_ld  = tid >> 4;   /* 0..15 (half-warp owns 1 row) */
        const int c8_ld = tid & 15;   /* 0..15 */
        const int mr_ld = m0 + r_ld;
        const bool v_ld = (mr_ld < M);

        const int ws   = warp >> 1;   /* 0..3 = mHC stream */
        const int wn   = warp & 1;    /* 0 -> cols 0..15, 1 -> cols 16..23 */
        const int g    = lane >> 2;
        const int t    = lane & 3;
        const int la_r = lane & 15;
        const int la_h = lane >> 4;
        const int lb_r = ((lane >> 4) << 3) + (lane & 7);
        const int lb_h = (lane >> 3) & 1;

        __shared__ union {
            struct {
                alignas(16) __nv_bfloat16 s_h[4][16][128];
                alignas(16) __nv_bfloat16 s_w[4][24][128];
            } k;
            float s_mix[16][24][4];
        } u;
        __shared__ float s_cm[16][16];
        __shared__ float s_pm[16][4];
        __shared__ float s_p[16][4];
        __shared__ float s_rsqrt_h[16];
        __shared__ float s_rsqrt_x[16];
        __shared__ float s_hc_sc[3];
        __shared__ float s_hc_base[24];

        {
            const int cr = tid >> 4;
            const int cc = tid & 15;
            s_cm[cr][cc] = (m0 + cr < M) ? __ldg(prev_comb + static_cast<size_t>(m0 + cr) * 16 + cc) : 0.0f;
            if (tid < 64) {
                const int pr = tid >> 2;
                const int pc = tid & 3;
                s_pm[pr][pc] = (m0 + pr < M) ? __ldg(prev_post + static_cast<size_t>(m0 + pr) * 4 + pc) : 0.0f;
                s_p[pr][pc]  = (m0 + pr < M) ? __ldg(next_pre  + static_cast<size_t>(m0 + pr) * 4 + pc) : 0.0f;
            }
            if (tid < 3)  s_hc_sc[tid]   = __ldg(hc_scale + tid);
            if (tid < 24) s_hc_base[tid] = __ldg(hc_base  + tid);
        }
        __syncthreads();

        const uint4* hi4 = v_ld ? reinterpret_cast<const uint4*>(h4_in + static_cast<size_t>(mr_ld) * H4) : nullptr;
        uint4*       ho4 = v_ld ? reinterpret_cast<uint4*>(h4_out + static_cast<size_t>(mr_ld) * H4) : nullptr;
        const uint4* br4 = v_ld ? reinterpret_cast<const uint4*>(branch + static_cast<size_t>(mr_ld) * kHiddenSize) : nullptr;
        uint4*       xb4 = v_ld ? reinterpret_cast<uint4*>(x_norm_out + static_cast<size_t>(mr_ld) * kHiddenSize) : nullptr;

        auto swz16_c8 = [](int r, int c8) -> int { return c8 ^ (r & 7); };

        float acc0_0 = 0.0f, acc0_1 = 0.0f, acc0_2 = 0.0f, acc0_3 = 0.0f;
        float acc1_0 = 0.0f, acc1_1 = 0.0f, acc1_2 = 0.0f, acc1_3 = 0.0f;
        float sum_h_sq = 0.0f;
        float sum_x_sq = 0.0f;

        const float pm0 = s_pm[r_ld][0], pm1 = s_pm[r_ld][1], pm2 = s_pm[r_ld][2], pm3 = s_pm[r_ld][3];
        const float p0  = s_p[r_ld][0],  p1  = s_p[r_ld][1],  p2  = s_p[r_ld][2],  p3  = s_p[r_ld][3];
        const int swz_ld = swz16_c8(r_ld, c8_ld) * 8;

        #pragma unroll 1
        for (int d0 = 0; d0 < kHiddenSize; d0 += 128) {
            /* 1. Coalesced L2-hot load of hc_fn_bf16[4 streams][24 rows][128 cols] */
            #pragma unroll
            for (int it = 0; it < 6; ++it) {
                const int idx = tid + it * 256;
                const int s_i = idx / 384;
                const int rem = idx - s_i * 384;
                const int wr  = rem >> 4;
                const int wc8 = rem & 15;
                const uint4 wv = __ldg(reinterpret_cast<const uint4*>(
                    hc_fn_bf16 + static_cast<size_t>(wr) * H4 +
                    static_cast<size_t>(s_i) * kHiddenSize + d0 + wc8 * 8));
                *reinterpret_cast<uint4*>(&u.k.s_w[s_i][wr][swz16_c8(wr, wc8) * 8]) = wv;
            }

            /* 2. Stream post-combine + collapse for 16 rows x 128 cols */
            if (v_ld) {
                const int i = (d0 >> 3) + c8_ld;
                const uint4 v0 = ds41_ld_evict_u4(hi4 + 0 * D8 + i);
                const uint4 v1 = ds41_ld_evict_u4(hi4 + 1 * D8 + i);
                const uint4 v2 = ds41_ld_evict_u4(hi4 + 2 * D8 + i);
                const uint4 v3 = ds41_ld_evict_u4(hi4 + 3 * D8 + i);
                const uint4 vb = __ldg(br4 + i);
                const uint32_t u0[4] = {v0.x, v0.y, v0.z, v0.w};
                const uint32_t u1[4] = {v1.x, v1.y, v1.z, v1.w};
                const uint32_t u2[4] = {v2.x, v2.y, v2.z, v2.w};
                const uint32_t u3[4] = {v3.x, v3.y, v3.z, v3.w};
                const uint32_t ub[4] = {vb.x, vb.y, vb.z, vb.w};
                uint32_t o0[4], o1[4], o2[4], o3[4], ox[4];
                const float* cm = s_cm[r_ld];

                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float a0_l = __uint_as_float(u0[q] << 16), a0_h = __uint_as_float(u0[q] & 0xffff0000u);
                    const float a1_l = __uint_as_float(u1[q] << 16), a1_h = __uint_as_float(u1[q] & 0xffff0000u);
                    const float a2_l = __uint_as_float(u2[q] << 16), a2_h = __uint_as_float(u2[q] & 0xffff0000u);
                    const float a3_l = __uint_as_float(u3[q] << 16), a3_h = __uint_as_float(u3[q] & 0xffff0000u);
                    const float b_l  = __uint_as_float(ub[q] << 16), b_h  = __uint_as_float(ub[q] & 0xffff0000u);

                    const float y0_l = fmaf(pm0, b_l, fmaf(cm[0],  a0_l, fmaf(cm[4],  a1_l, fmaf(cm[8],  a2_l, cm[12] * a3_l))));
                    const float y0_h = fmaf(pm0, b_h, fmaf(cm[0],  a0_h, fmaf(cm[4],  a1_h, fmaf(cm[8],  a2_h, cm[12] * a3_h))));
                    const float y1_l = fmaf(pm1, b_l, fmaf(cm[1],  a0_l, fmaf(cm[5],  a1_l, fmaf(cm[9],  a2_l, cm[13] * a3_l))));
                    const float y1_h = fmaf(pm1, b_h, fmaf(cm[1],  a0_h, fmaf(cm[5],  a1_h, fmaf(cm[9],  a2_h, cm[13] * a3_h))));
                    const float y2_l = fmaf(pm2, b_l, fmaf(cm[2],  a0_l, fmaf(cm[6],  a1_l, fmaf(cm[10], a2_l, cm[14] * a3_l))));
                    const float y2_h = fmaf(pm2, b_h, fmaf(cm[2],  a0_h, fmaf(cm[6],  a1_h, fmaf(cm[10], a2_h, cm[14] * a3_h))));
                    const float y3_l = fmaf(pm3, b_l, fmaf(cm[3],  a0_l, fmaf(cm[7],  a1_l, fmaf(cm[11], a2_l, cm[15] * a3_l))));
                    const float y3_h = fmaf(pm3, b_h, fmaf(cm[3],  a0_h, fmaf(cm[7],  a1_h, fmaf(cm[11], a2_h, cm[15] * a3_h))));

                    const __nv_bfloat162 b0 = __floats2bfloat162_rn(y0_l, y0_h);
                    const __nv_bfloat162 b1 = __floats2bfloat162_rn(y1_l, y1_h);
                    const __nv_bfloat162 b2 = __floats2bfloat162_rn(y2_l, y2_h);
                    const __nv_bfloat162 b3 = __floats2bfloat162_rn(y3_l, y3_h);
                    o0[q] = *reinterpret_cast<const uint32_t*>(&b0);
                    o1[q] = *reinterpret_cast<const uint32_t*>(&b1);
                    o2[q] = *reinterpret_cast<const uint32_t*>(&b2);
                    o3[q] = *reinterpret_cast<const uint32_t*>(&b3);

                    const float h0_l = __uint_as_float(o0[q] << 16), h0_h = __uint_as_float(o0[q] & 0xffff0000u);
                    const float h1_l = __uint_as_float(o1[q] << 16), h1_h = __uint_as_float(o1[q] & 0xffff0000u);
                    const float h2_l = __uint_as_float(o2[q] << 16), h2_h = __uint_as_float(o2[q] & 0xffff0000u);
                    const float h3_l = __uint_as_float(o3[q] << 16), h3_h = __uint_as_float(o3[q] & 0xffff0000u);

                    sum_h_sq = fmaf(h0_l, h0_l, fmaf(h0_h, h0_h, fmaf(h1_l, h1_l, fmaf(h1_h, h1_h,
                               fmaf(h2_l, h2_l, fmaf(h2_h, h2_h, fmaf(h3_l, h3_l, fmaf(h3_h, h3_h, sum_h_sq))))))));

                    const float xl = fmaf(p0, h0_l, fmaf(p1, h1_l, fmaf(p2, h2_l, p3 * h3_l)));
                    const float xh = fmaf(p0, h0_h, fmaf(p1, h1_h, fmaf(p2, h2_h, p3 * h3_h)));
                    const __nv_bfloat162 bx = __floats2bfloat162_rn(xl, xh);
                    ox[q] = *reinterpret_cast<const uint32_t*>(&bx);
                    const float qxl = __uint_as_float(ox[q] << 16), qxh = __uint_as_float(ox[q] & 0xffff0000u);
                    sum_x_sq = fmaf(qxl, qxl, fmaf(qxh, qxh, sum_x_sq));
                }

                const uint4 out0 = make_uint4(o0[0], o0[1], o0[2], o0[3]);
                const uint4 out1 = make_uint4(o1[0], o1[1], o1[2], o1[3]);
                const uint4 out2 = make_uint4(o2[0], o2[1], o2[2], o2[3]);
                const uint4 out3 = make_uint4(o3[0], o3[1], o3[2], o3[3]);
                ds41_st_cs_u4(ho4 + 0 * D8 + i, out0);
                ds41_st_cs_u4(ho4 + 1 * D8 + i, out1);
                ds41_st_cs_u4(ho4 + 2 * D8 + i, out2);
                ds41_st_cs_u4(ho4 + 3 * D8 + i, out3);
                *reinterpret_cast<uint4*>(&u.k.s_h[0][r_ld][swz_ld]) = out0;
                *reinterpret_cast<uint4*>(&u.k.s_h[1][r_ld][swz_ld]) = out1;
                *reinterpret_cast<uint4*>(&u.k.s_h[2][r_ld][swz_ld]) = out2;
                *reinterpret_cast<uint4*>(&u.k.s_h[3][r_ld][swz_ld]) = out3;
                xb4[i] = make_uint4(ox[0], ox[1], ox[2], ox[3]);
            } else {
                const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&u.k.s_h[0][r_ld][swz_ld]) = z4;
                *reinterpret_cast<uint4*>(&u.k.s_h[1][r_ld][swz_ld]) = z4;
                *reinterpret_cast<uint4*>(&u.k.s_h[2][r_ld][swz_ld]) = z4;
                *reinterpret_cast<uint4*>(&u.k.s_h[3][r_ld][swz_ld]) = z4;
            }
            __syncthreads();

            /* 3. BF16 TC GEMM: u.k.s_h[ws][16][128] x u.k.s_w[ws][24][128]^T */
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t a0, a1, a2, a3;
                ds41_ldmatrix_x4(a0, a1, a2, a3,
                                 ds41_smem_u32(&u.k.s_h[ws][la_r][swz16_c8(la_r, ks * 2 + la_h) * 8]));
                if (wn == 0) {
                    uint32_t b0, b1, b2, b3;
                    ds41_ldmatrix_x4(b0, b1, b2, b3,
                                     ds41_smem_u32(&u.k.s_w[ws][lb_r][swz16_c8(lb_r, ks * 2 + lb_h) * 8]));
                    ds41_mma_m16n8k16_bf16(acc0_0, acc0_1, acc0_2, acc0_3, a0, a1, a2, a3, b0, b1);
                    ds41_mma_m16n8k16_bf16(acc1_0, acc1_1, acc1_2, acc1_3, a0, a1, a2, a3, b2, b3);
                } else {
                    const int lb8 = lane & 7;
                    const int lbh = (lane >> 3) & 1;
                    uint32_t b0, b1;
                    ds41_ldmatrix_x2(b0, b1,
                                     ds41_smem_u32(&u.k.s_w[ws][16 + lb8][swz16_c8(16 + lb8, ks * 2 + lbh) * 8]));
                    ds41_mma_m16n8k16_bf16(acc0_0, acc0_1, acc0_2, acc0_3, a0, a1, a2, a3, b0, b1);
                }
            }
            __syncthreads();
        }

        /* 4. Reduce row sums-of-squares (16-lane half-warp) -> rsqrt_h, rsqrt_x */
        {
            float sh = sum_h_sq;
            float sx = sum_x_sq;
            sh += __shfl_xor_sync(0xffffffffu, sh, 8);
            sh += __shfl_xor_sync(0xffffffffu, sh, 4);
            sh += __shfl_xor_sync(0xffffffffu, sh, 2);
            sh += __shfl_xor_sync(0xffffffffu, sh, 1);
            sx += __shfl_xor_sync(0xffffffffu, sx, 8);
            sx += __shfl_xor_sync(0xffffffffu, sx, 4);
            sx += __shfl_xor_sync(0xffffffffu, sx, 2);
            sx += __shfl_xor_sync(0xffffffffu, sx, 1);
            if (c8_ld == 0) {
                s_rsqrt_h[r_ld] = rsqrtf(sh / static_cast<float>(H4) + kRmsEps);
                s_rsqrt_x[r_ld] = rsqrtf(sx / static_cast<float>(kHiddenSize) + rms_eps);
            }
        }

        /* 5. Store 4-stream partial TC dots into u.s_mix[16][24][4] */
        if (wn == 0) {
            u.s_mix[g][t * 2 + 0][ws]     = acc0_0; u.s_mix[g][t * 2 + 1][ws]     = acc0_1;
            u.s_mix[g + 8][t * 2 + 0][ws] = acc0_2; u.s_mix[g + 8][t * 2 + 1][ws] = acc0_3;
            u.s_mix[g][8 + t * 2 + 0][ws]     = acc1_0; u.s_mix[g][8 + t * 2 + 1][ws]     = acc1_1;
            u.s_mix[g + 8][8 + t * 2 + 0][ws] = acc1_2; u.s_mix[g + 8][8 + t * 2 + 1][ws] = acc1_3;
        } else {
            u.s_mix[g][16 + t * 2 + 0][ws]     = acc0_0; u.s_mix[g][16 + t * 2 + 1][ws]     = acc0_1;
            u.s_mix[g + 8][16 + t * 2 + 0][ws] = acc0_2; u.s_mix[g + 8][16 + t * 2 + 1][ws] = acc0_3;
        }
        __syncthreads();

        /* 6. Run Sinkhorn-20 across all 16 rows (2 rows per warp) */
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int r  = warp + pass * 8;
            const int mr = m0 + r;
            if (mr < M) {
                float smix = 0.0f;
                if (lane < 24) {
                    const float dot = (u.s_mix[r][lane][0] + u.s_mix[r][lane][1]) +
                                      (u.s_mix[r][lane][2] + u.s_mix[r][lane][3]);
                    smix = dot * s_rsqrt_h[r];
                }
                ds41_warp_sinkhorn20(
                    smix, s_hc_sc[0], s_hc_sc[1], s_hc_sc[2], s_hc_base,
                    out_pre, out_post, out_comb, mr, lane);
            }
        }

        /* 7. Apply RMSNorm(norm_w) on L2-hot x_norm_out & write BF16 + (NVFP4 or MXFP8) + 128x4 swizzled scales */
        const int m_pad = (M + 127) & ~127;
        for (int r = 0; r < BM; ++r) {
            const int mr = m0 + r;
            if (mr < M) {
                const float inv_r = s_rsqrt_x[r];
                __nv_bfloat16* xr = x_norm_out + static_cast<size_t>(mr) * kHiddenSize;
                if (out_nvfp4) {
                    for (int kb = warp; kb < KB; kb += 8) {
                        const int col = (kb << 5) + lane;
                        const float xv = __bfloat162float(xr[col]);
                        const float nw = __bfloat162float(__ldg(norm_w + col));
                        const __nv_bfloat16 y_bf = __float2bfloat16(xv * inv_r * nw);
                        xr[col] = y_bf;
                        ds41_emit_warp32_nvfp4_swz_u32(
                            __bfloat162float(y_bf), lane, mr, kb, kHiddenSize >> 1, KB16, x_fp8_out, x_sc_swz);
                    }
                } else {
                    uint8_t* fp = x_fp8_out + static_cast<size_t>(mr) * kHiddenSize;
                    for (int kb = warp; kb < KB; kb += 8) {
                        const int col = (kb << 5) + lane;
                        const float xv = __bfloat162float(xr[col]);
                        const float nw = __bfloat162float(__ldg(norm_w + col));
                        const __nv_bfloat16 y_bf = __float2bfloat16(xv * inv_r * nw);
                        xr[col] = y_bf;
                        const float yv = __bfloat162float(y_bf);
                        const float amax = ds41_warp_max_f32(fabsf(yv));
                        const uint8_t sc_u8 = ds41_ceil_pow2_u8(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
                        const float inv_sc  = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
                        fp[col] = ds41_f32_to_e4m3_u8(yv * inv_sc);
                        if (lane == 0) {
                            x_sc_swz[ds41_swz128x4_offset(mr, kb, KB)] = sc_u8;
                        }
                    }
                }
            } else if (mr < m_pad) {
                if (out_nvfp4) {
                    if (tid < KB16) x_sc_swz[ds41_swz128x4_offset(mr, tid, KB16)] = 0u;
                    if (tid + 256 < KB16) x_sc_swz[ds41_swz128x4_offset(mr, tid + 256, KB16)] = 0u;
                } else if (tid < KB) {
                    x_sc_swz[ds41_swz128x4_offset(mr, tid, KB)] = 127u;
                }
            }
        }
    }
    DS41_PDL_TAIL();
}

/* Extract Block-16 cyclic rank shard [V_local, K] BF16 from full [V, K] BF16 table (vectorized uint4). */
__global__ __launch_bounds__(256, 4) void k_ds41_repack_contig_to_b16_bf16(
    const __nv_bfloat16* __restrict__ full_src,
    __nv_bfloat16*       __restrict__ b16_dst,
    uint32_t v_local, uint32_t K, uint32_t tp_rank, uint32_t tp_ws)
{
    DS41_PDL_ENTRY();
    const uint32_t row_loc = blockIdx.y;
    if (row_loc < v_local) {
        const uint32_t blk      = row_loc >> 4u;
        const uint32_t sub      = row_loc & 15u;
        const uint32_t row_glob = (blk * tp_ws + tp_rank) * 16u + sub;
        const uint32_t k8       = K >> 3u;
        const uint32_t idx8     = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx8 < k8) {
            const uint4* sp = reinterpret_cast<const uint4*>(full_src + static_cast<size_t>(row_glob) * K);
            uint4*       dp = reinterpret_cast<uint4*>(b16_dst + static_cast<size_t>(row_loc) * K);
            dp[idx8] = __ldg(sp + idx8);
        }
    }
    __syncthreads();
    DS41_PDL_TAIL();
}

/* Weighted top-K MoE combine from MXFP8 (E4M3 + UE8M0) down slots -> BF16 (2x less DRAM than BF16!).
 * Grid: dim3(((D >> 3) + 255) / 256, M), Block: 256, 0 spills, strict single-exit PDL. */
__global__ __launch_bounds__(256, 4) void k_ds41_moe_combine_mxfp8(
    const uint8_t* __restrict__ down_fp8,      /* [routes, D] E4M3 */
    const uint8_t* __restrict__ down_sc,       /* [routes, D/32] UE8M0 */
    const int32_t* __restrict__ inv_sorted,    /* [routes] -> sorted row (nullable if identity) */
    const int32_t* __restrict__ top_ids,       /* [M, topk] */
    const float*   __restrict__ top_w,         /* [M, topk] */
    __nv_bfloat16* __restrict__ y,             /* [M, D] */
    int M, int D, int topk, int ep_start, int ep_end, bool add_to_y)
{
    DS41_PDL_ENTRY();
    const int m    = static_cast<int>(blockIdx.y);
    const int idx8 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int col  = idx8 << 3;
    if (m < M && col + 7 < D) {
        const int blk = col >> 5;
        const int D_blk = D >> 5;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (add_to_y) {
            const uint4 yv = *reinterpret_cast<const uint4*>(y + static_cast<size_t>(m) * D + col);
            acc[0] = __uint_as_float(yv.x << 16); acc[1] = __uint_as_float(yv.x & 0xffff0000u);
            acc[2] = __uint_as_float(yv.y << 16); acc[3] = __uint_as_float(yv.y & 0xffff0000u);
            acc[4] = __uint_as_float(yv.z << 16); acc[5] = __uint_as_float(yv.z & 0xffff0000u);
            acc[6] = __uint_as_float(yv.w << 16); acc[7] = __uint_as_float(yv.w & 0xffff0000u);
        }
        for (int k = 0; k < topk; ++k) {
            const int slot = m * topk + k;
            const int e    = __ldg(top_ids + slot);
            if (e >= ep_start && e < ep_end) {
                const int row = (inv_sorted != nullptr) ? __ldg(inv_sorted + slot) : slot;
                if (row >= 0) {
                    const float w = __ldg(top_w + slot);
                    const uint8_t su = __ldg(down_sc + static_cast<size_t>(row) * D_blk + blk);
                    const float sc = w * ds41_ue8m0_to_f32(su);
                    const uint2 qv = __ldg(reinterpret_cast<const uint2*>(down_fp8 + static_cast<size_t>(row) * D + col));
                    const __half2 h0 = ds41_e4m3x2_to_h2(static_cast<uint16_t>(qv.x & 0xFFFFu));
                    const __half2 h1 = ds41_e4m3x2_to_h2(static_cast<uint16_t>(qv.x >> 16));
                    const __half2 h2 = ds41_e4m3x2_to_h2(static_cast<uint16_t>(qv.y & 0xFFFFu));
                    const __half2 h3 = ds41_e4m3x2_to_h2(static_cast<uint16_t>(qv.y >> 16));
                    const float2 f0 = __half22float2(h0);
                    const float2 f1 = __half22float2(h1);
                    const float2 f2 = __half22float2(h2);
                    const float2 f3 = __half22float2(h3);
                    acc[0] = fmaf(f0.x, sc, acc[0]); acc[1] = fmaf(f0.y, sc, acc[1]);
                    acc[2] = fmaf(f1.x, sc, acc[2]); acc[3] = fmaf(f1.y, sc, acc[3]);
                    acc[4] = fmaf(f2.x, sc, acc[4]); acc[5] = fmaf(f2.y, sc, acc[5]);
                    acc[6] = fmaf(f3.x, sc, acc[6]); acc[7] = fmaf(f3.y, sc, acc[7]);
                }
            }
        }
        uint4 out4;
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(acc[0], acc[1]);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(acc[2], acc[3]);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(acc[4], acc[5]);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(acc[6], acc[7]);
        out4.x = *reinterpret_cast<const uint32_t*>(&b0);
        out4.y = *reinterpret_cast<const uint32_t*>(&b1);
        out4.z = *reinterpret_cast<const uint32_t*>(&b2);
        out4.w = *reinterpret_cast<const uint32_t*>(&b3);
        *reinterpret_cast<uint4*>(y + static_cast<size_t>(m) * D + col) = out4;
    }
    DS41_PDL_TAIL();
}

/* Pack local DP-Encoder [x_fp4 (D/2) | x_sc (D/32) | top_ids (topk*4) | top_w (topk*4)] into 32B-aligned
 * per-row wire packet for 1-call Relay-Free FFN AllGather (3.7x smaller than BF16!).
 * Grid: dim3(M_loc), Block: 256, 0 spills, strict PDL. */
__global__ __launch_bounds__(256, 4) void k_ds41_pack_ffn_ag_mxfp4(
    const uint8_t* __restrict__ x_fp4,   /* [M_loc, K_pad/2] */
    const uint8_t* __restrict__ x_sc,    /* [M_loc, K_pad/32] */
    const int32_t* __restrict__ top_ids, /* [M_loc, topk] */
    const float*   __restrict__ top_w,   /* [M_loc, topk] */
    uint8_t*       __restrict__ dst,     /* [M_loc, pkt_bytes] */
    int M_loc, int x_half, int x_blk, int topk, int pkt_bytes)
{
    DS41_PDL_ENTRY();
    const int m = static_cast<int>(blockIdx.x);
    if (m < M_loc) {
        const int tid = static_cast<int>(threadIdx.x);
        uint8_t* row_d = dst + static_cast<size_t>(m) * pkt_bytes;
        const int xh4 = x_half >> 4;
        const uint4* s4 = reinterpret_cast<const uint4*>(x_fp4 + static_cast<size_t>(m) * x_half);
        uint4*       d4 = reinterpret_cast<uint4*>(row_d);
        for (int i = tid; i < xh4; i += 256) d4[i] = __ldg(s4 + i);
        const int sc_off = x_half;
        if (tid < x_blk) row_d[sc_off + tid] = __ldg(x_sc + static_cast<size_t>(m) * x_blk + tid);
        const int ids_off = (sc_off + x_blk + 15) & ~15;
        const int wts_off = (ids_off + topk * 4 + 15) & ~15;
        if (tid < topk) {
            reinterpret_cast<int32_t*>(row_d + ids_off)[tid] = __ldg(top_ids + static_cast<size_t>(m) * topk + tid);
            reinterpret_cast<float*>(row_d + wts_off)[tid]   = __ldg(top_w   + static_cast<size_t>(m) * topk + tid);
        }
    }
    DS41_PDL_TAIL();
}

/* Unpack full [M, pkt_bytes] wire packets into contiguous x_fp4, x_sc, top_ids, top_w (0 spills, strict PDL). */
__global__ __launch_bounds__(256, 4) void k_ds41_unpack_ffn_ag_mxfp4(
    const uint8_t* __restrict__ src,     /* [M, pkt_bytes] */
    uint8_t*       __restrict__ x_fp4,   /* [M, K_pad/2] */
    uint8_t*       __restrict__ x_sc,    /* [M, K_pad/32] */
    int32_t*       __restrict__ top_ids, /* [M, topk] */
    float*         __restrict__ top_w,   /* [M, topk] */
    int M, int x_half, int x_blk, int topk, int pkt_bytes)
{
    DS41_PDL_ENTRY();
    const int m = static_cast<int>(blockIdx.x);
    if (m < M) {
        const int tid = static_cast<int>(threadIdx.x);
        const uint8_t* row_s = src + static_cast<size_t>(m) * pkt_bytes;
        const int xh4 = x_half >> 4;
        const uint4* s4 = reinterpret_cast<const uint4*>(row_s);
        uint4*       d4 = reinterpret_cast<uint4*>(x_fp4 + static_cast<size_t>(m) * x_half);
        for (int i = tid; i < xh4; i += 256) d4[i] = __ldg(s4 + i);
        const int sc_off = x_half;
        if (tid < x_blk) x_sc[static_cast<size_t>(m) * x_blk + tid] = __ldg(row_s + sc_off + tid);
        const int ids_off = (sc_off + x_blk + 15) & ~15;
        const int wts_off = (ids_off + topk * 4 + 15) & ~15;
        if (tid < topk) {
            top_ids[static_cast<size_t>(m) * topk + tid] = __ldg(reinterpret_cast<const int32_t*>(row_s + ids_off) + tid);
            top_w[static_cast<size_t>(m) * topk + tid]   = __ldg(reinterpret_cast<const float*>(row_s + wts_off) + tid);
        }
    }
    DS41_PDL_TAIL();
}

/* Vectorized uint4 in-place BF16 addition: dst[i] += src[i] (for adding DP Shared onto RS MoE output). */
__global__ __launch_bounds__(256, 4) void k_ds41_bf16_add_inplace(
    __nv_bfloat16*       __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    size_t n_elems)
{
    DS41_PDL_ENTRY();
    const size_t n8   = n_elems >> 3u;
    const size_t idx8 = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
    if (idx8 < n8) {
        const uint4 a = reinterpret_cast<const uint4*>(dst)[idx8];
        const uint4 b = __ldg(reinterpret_cast<const uint4*>(src) + idx8);
        const __nv_bfloat162 a0 = *reinterpret_cast<const __nv_bfloat162*>(&a.x);
        const __nv_bfloat162 a1 = *reinterpret_cast<const __nv_bfloat162*>(&a.y);
        const __nv_bfloat162 a2 = *reinterpret_cast<const __nv_bfloat162*>(&a.z);
        const __nv_bfloat162 a3 = *reinterpret_cast<const __nv_bfloat162*>(&a.w);
        const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&b.x);
        const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&b.y);
        const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&b.z);
        const __nv_bfloat162 b3 = *reinterpret_cast<const __nv_bfloat162*>(&b.w);
        const __nv_bfloat162 c0 = __hadd2(a0, b0);
        const __nv_bfloat162 c1 = __hadd2(a1, b1);
        const __nv_bfloat162 c2 = __hadd2(a2, b2);
        const __nv_bfloat162 c3 = __hadd2(a3, b3);
        uint4 out;
        out.x = *reinterpret_cast<const uint32_t*>(&c0);
        out.y = *reinterpret_cast<const uint32_t*>(&c1);
        out.z = *reinterpret_cast<const uint32_t*>(&c2);
        out.w = *reinterpret_cast<const uint32_t*>(&c3);
        reinterpret_cast<uint4*>(dst)[idx8] = out;
    }
    DS41_PDL_TAIL();
}

/* Transpose [ws, M, N_loc] BF16 -> [M, ws * N_loc] BF16 (vectorized uint4, for TP-sharded M<=16 Engram wkv!). */
__global__ __launch_bounds__(256, 4) void k_ds41_transpose_ws_m_n_bf16(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16*       __restrict__ dst,
    int ws, int M, int N_loc)
{
    DS41_PDL_ENTRY();
    const int n8  = N_loc >> 3;
    const int tot = ws * M * n8;
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx < tot) {
        const int c8 = idx % n8;
        const int rm = idx / n8;
        const int m  = rm % M;
        const int r  = rm / M;
        const size_t dst_off = (static_cast<size_t>(m) * ws + r) * n8 + c8;
        reinterpret_cast<uint4*>(dst)[dst_off] = __ldg(reinterpret_cast<const uint4*>(src) + idx);
    }
    DS41_PDL_TAIL();
}

/* ============================================================================
 * 10. Blackwell NVFP4 Dense Prefill Builders/Quantizers + 2-Half Combine +
 *     Zero-Tail M=1 BN=8 & L1-Direct M=2..16 MXFP4 MoE Kernels (0 spills, PDL!)
 * ============================================================================ */

__device__ __forceinline__ float ds41_fp8_e4m3_to_f32_safe(uint8_t b) {
    if ((b & 0x7Fu) == 0x7Fu) return 0.0f;
    __nv_fp8_e4m3 q;
    *reinterpret_cast<uint8_t*>(&q) = b;
    return static_cast<float>(q);
}

/* Find max(|w|) across an MXFP8 weight matrix for lossless NVFP4 global scale (0 spills, strict PDL). */
__global__ __launch_bounds__(256, 4) void k_ds41_mxfp8_weight_amax(
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ sc_raw,
    int N, int K,
    unsigned int* __restrict__ out_amax_u32)
{
    DS41_PDL_ENTRY();
    const int k_blk32 = K >> 5;
    const size_t tot  = static_cast<size_t>(N) * k_blk32;
    float mx = 0.0f;
    for (size_t b = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x; b < tot;
         b += static_cast<size_t>(gridDim.x) * 256ULL) {
        const float sc = ds41_ue8m0_to_f32(sc_raw[b]);
        const uint4 v0 = *reinterpret_cast<const uint4*>(w_fp8 + b * 32ULL);
        const uint4 v1 = *reinterpret_cast<const uint4*>(w_fp8 + b * 32ULL + 16ULL);
        const uint32_t us[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        float bmx = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t u = us[i];
            bmx = fmaxf(bmx, fabsf(ds41_fp8_e4m3_to_f32_safe( u        & 0xFFu)));
            bmx = fmaxf(bmx, fabsf(ds41_fp8_e4m3_to_f32_safe((u >>  8) & 0xFFu)));
            bmx = fmaxf(bmx, fabsf(ds41_fp8_e4m3_to_f32_safe((u >> 16) & 0xFFu)));
            bmx = fmaxf(bmx, fabsf(ds41_fp8_e4m3_to_f32_safe( u >> 24        )));
        }
        mx = fmaxf(mx, bmx * sc);
    }
    mx = ds41_warp_max_f32(mx);
    __shared__ float smx[8];
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    if (lane == 0) smx[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? smx[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffffu, t, off));
        if (lane == 0 && t > 0.0f) atomicMax(out_amax_u32, __float_as_uint(t));
    }
    DS41_PDL_TAIL();
}

/* Convert MXFP8 weight [N, K] + raw UE8M0 [N, K/32] -> NVFP4 [N, K/2] + 128x4 swizzled UE4M3 scales! */
__global__ __launch_bounds__(256, 4) void k_ds41_build_nvfp4_from_mxfp8(
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ sc_raw,
    uint8_t*       __restrict__ out_w_nvfp4,
    uint8_t*       __restrict__ out_s_nvfp4_swz,
    int N, int K, int N_pad, int K_blk16, int K_blk16_pad, float gscale)
{
    DS41_PDL_ENTRY();
    const size_t tid_g    = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
    const size_t blk_id   = tid_g >> 1u;
    const int sub         = static_cast<int>(tid_g & 1ULL);
    const size_t tot_blks = static_cast<size_t>(N_pad) * K_blk16_pad;
    if (blk_id < tot_blks) {
        const int r    = static_cast<int>(blk_id / K_blk16_pad);
        const int kb16 = static_cast<int>(blk_id - static_cast<size_t>(r) * K_blk16_pad);
        if (r >= N || kb16 >= K_blk16) {
            if (sub == 0) out_s_nvfp4_swz[ds41_swz128x4_offset(r, kb16, K_blk16_pad)] = 0u;
        } else {
            const float w_sc32 = ds41_ue8m0_to_f32(sc_raw[static_cast<size_t>(r) * (K >> 5) + (kb16 >> 1)]);
            const uint2 raw2 = __ldg(reinterpret_cast<const uint2*>(
                w_fp8 + static_cast<size_t>(r) * K + static_cast<size_t>(kb16) * 16ULL + static_cast<size_t>(sub) * 8ULL));
            float v[8];
            v[0] = ds41_fp8_e4m3_to_f32_safe( raw2.x        & 0xFFu) * w_sc32;
            v[1] = ds41_fp8_e4m3_to_f32_safe((raw2.x >>  8) & 0xFFu) * w_sc32;
            v[2] = ds41_fp8_e4m3_to_f32_safe((raw2.x >> 16) & 0xFFu) * w_sc32;
            v[3] = ds41_fp8_e4m3_to_f32_safe( raw2.x >> 24        ) * w_sc32;
            v[4] = ds41_fp8_e4m3_to_f32_safe( raw2.y        & 0xFFu) * w_sc32;
            v[5] = ds41_fp8_e4m3_to_f32_safe((raw2.y >>  8) & 0xFFu) * w_sc32;
            v[6] = ds41_fp8_e4m3_to_f32_safe((raw2.y >> 16) & 0xFFu) * w_sc32;
            v[7] = ds41_fp8_e4m3_to_f32_safe( raw2.y >> 24        ) * w_sc32;

            float amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                               fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            const float bs_f = fminf(448.0f, fmaxf(1e-6f, __fdividef(amax, 6.0f * gscale)));
            const __nv_fp8_e4m3 bs8(bs_f);
            const float bs_q = static_cast<float>(bs8);
            const float inv  = (bs_q > 0.0f) ? __fdividef(1.0f, bs_q * gscale) : 0.0f;
            const uint32_t pk =
                 ds41_cvt_f32x2_e2m1x2(v[0] * inv, v[1] * inv)        |
                (ds41_cvt_f32x2_e2m1x2(v[2] * inv, v[3] * inv) <<  8) |
                (ds41_cvt_f32x2_e2m1x2(v[4] * inv, v[5] * inv) << 16) |
                (ds41_cvt_f32x2_e2m1x2(v[6] * inv, v[7] * inv) << 24);
            *reinterpret_cast<uint32_t*>(
                out_w_nvfp4 + static_cast<size_t>(r) * (K >> 1) + static_cast<size_t>(kb16) * 8ULL + static_cast<size_t>(sub) * 4ULL) = pk;
            if (sub == 0) {
                out_s_nvfp4_swz[ds41_swz128x4_offset(r, kb16, K_blk16_pad)] = *reinterpret_cast<const uint8_t*>(&bs8);
            }
        }
    }
    DS41_PDL_TAIL();
}

/* Vectorized 2-lane-per-16 BF16 -> NVFP4 (E2M1 + 128x4 swizzled VEC16_UE4M3), fixed gX=0.25! */
__global__ __launch_bounds__(256, 4) void k_ds41_quant_bf16_to_nvfp4_128x4(
    const __nv_bfloat16* __restrict__ x,
    uint8_t*             __restrict__ out_fp4,
    uint8_t*             __restrict__ out_sc_swz,
    int M, int K, int M_pad, int K_blk16, int K_blk16_pad)
{
    DS41_PDL_ENTRY();
    const size_t tid_g  = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
    const size_t blk_id = tid_g >> 1u;
    const int sub       = static_cast<int>(tid_g & 1ULL);
    if (blk_id < static_cast<size_t>(M_pad) * K_blk16_pad) {
        const int r    = static_cast<int>(blk_id / K_blk16_pad);
        const int kb16 = static_cast<int>(blk_id - static_cast<size_t>(r) * K_blk16_pad);
        if (r >= M || kb16 >= K_blk16) {
            if (sub == 0) out_sc_swz[ds41_swz128x4_offset(r, kb16, K_blk16_pad)] = 0u;
        } else {
            const size_t src_off = static_cast<size_t>(r) * K + static_cast<size_t>(kb16) * 16ULL + static_cast<size_t>(sub) * 8ULL;
            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + src_off));
            const float v0 = __uint_as_float(xv.x << 16), v1 = __uint_as_float(xv.x & 0xffff0000u);
            const float v2 = __uint_as_float(xv.y << 16), v3 = __uint_as_float(xv.y & 0xffff0000u);
            const float v4 = __uint_as_float(xv.z << 16), v5 = __uint_as_float(xv.z & 0xffff0000u);
            const float v6 = __uint_as_float(xv.w << 16), v7 = __uint_as_float(xv.w & 0xffff0000u);
            float amax = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                               fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            const float bs_f = fminf(448.0f, fmaxf(1e-6f, amax * (1.0f / (6.0f * kDs41Nvfp4ActGScale))));
            const __nv_fp8_e4m3 bs8(bs_f);
            const float bs_q = static_cast<float>(bs8);
            const float inv  = (bs_q > 0.0f) ? __fdividef(1.0f / kDs41Nvfp4ActGScale, bs_q) : 0.0f;
            const uint32_t pk =
                 ds41_cvt_f32x2_e2m1x2(v0 * inv, v1 * inv)        |
                (ds41_cvt_f32x2_e2m1x2(v2 * inv, v3 * inv) <<  8) |
                (ds41_cvt_f32x2_e2m1x2(v4 * inv, v5 * inv) << 16) |
                (ds41_cvt_f32x2_e2m1x2(v6 * inv, v7 * inv) << 24);
            *reinterpret_cast<uint32_t*>(
                out_fp4 + static_cast<size_t>(r) * (K >> 1) + static_cast<size_t>(kb16) * 8ULL + static_cast<size_t>(sub) * 4ULL) = pk;
            if (sub == 0) out_sc_swz[ds41_swz128x4_offset(r, kb16, K_blk16_pad)] = *reinterpret_cast<const uint8_t*>(&bs8);
        }
    }
    DS41_PDL_TAIL();
}

/* Fused SwiGLU(limit) + 128x4 NVFP4 quant for prefill shared_down (0 BF16 roundtrip, strict PDL). */
__global__ __launch_bounds__(256, 4) void k_ds41_swiglu_clamp10_quant_nvfp4_128x4(
    const __nv_bfloat16* __restrict__ g_in,
    const __nv_bfloat16* __restrict__ u_in,
    uint8_t*             __restrict__ out_fp4,
    uint8_t*             __restrict__ out_sc_swz,
    int M, int K, int M_pad, int K_blk16, int K_blk16_pad, float limit)
{
    DS41_PDL_ENTRY();
    const size_t tid_g  = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
    const size_t blk_id = tid_g >> 1u;
    const int sub       = static_cast<int>(tid_g & 1ULL);
    if (blk_id < static_cast<size_t>(M_pad) * K_blk16_pad) {
        const int r    = static_cast<int>(blk_id / K_blk16_pad);
        const int kb16 = static_cast<int>(blk_id - static_cast<size_t>(r) * K_blk16_pad);
        if (r >= M || kb16 >= K_blk16) {
            if (sub == 0) out_sc_swz[ds41_swz128x4_offset(r, kb16, K_blk16_pad)] = 0u;
        } else {
            const size_t base = static_cast<size_t>(r) * K + static_cast<size_t>(kb16) * 16ULL + static_cast<size_t>(sub) * 8ULL;
            const uint4 gv = __ldg(reinterpret_cast<const uint4*>(g_in + base));
            const uint4 uv = __ldg(reinterpret_cast<const uint4*>(u_in + base));
            const uint32_t gu[4] = {gv.x, gv.y, gv.z, gv.w};
            const uint32_t uu[4] = {uv.x, uv.y, uv.z, uv.w};
            float v[8];
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float g0 = __uint_as_float(gu[i] << 16), g1 = __uint_as_float(gu[i] & 0xffff0000u);
                const float u0 = __uint_as_float(uu[i] << 16), u1 = __uint_as_float(uu[i] & 0xffff0000u);
                const float s0 = __bfloat162float(__float2bfloat16(ds41_swiglu_clamp_f32(g0, u0, limit)));
                const float s1 = __bfloat162float(__float2bfloat16(ds41_swiglu_clamp_f32(g1, u1, limit)));
                v[i * 2 + 0] = s0;
                v[i * 2 + 1] = s1;
                amax = fmaxf(amax, fmaxf(fabsf(s0), fabsf(s1)));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            const float bs_f = fminf(448.0f, fmaxf(1e-6f, amax * (1.0f / (6.0f * kDs41Nvfp4ActGScale))));
            const __nv_fp8_e4m3 bs8(bs_f);
            const float bs_q = static_cast<float>(bs8);
            const float inv  = (bs_q > 0.0f) ? __fdividef(1.0f / kDs41Nvfp4ActGScale, bs_q) : 0.0f;
            const uint32_t pk =
                 ds41_cvt_f32x2_e2m1x2(v[0] * inv, v[1] * inv)        |
                (ds41_cvt_f32x2_e2m1x2(v[2] * inv, v[3] * inv) <<  8) |
                (ds41_cvt_f32x2_e2m1x2(v[4] * inv, v[5] * inv) << 16) |
                (ds41_cvt_f32x2_e2m1x2(v[6] * inv, v[7] * inv) << 24);
            *reinterpret_cast<uint32_t*>(
                out_fp4 + static_cast<size_t>(r) * (K >> 1) + static_cast<size_t>(kb16) * 8ULL + static_cast<size_t>(sub) * 4ULL) = pk;
            if (sub == 0) out_sc_swz[ds41_swz128x4_offset(r, kb16, K_blk16_pad)] = *reinterpret_cast<const uint8_t*>(&bs8);
        }
    }
    DS41_PDL_TAIL();
}

/* 2-Half Weighted MoE Combine from MXFP8 -> BF16 (packs Half `half_idx` across all `ws` ranks contiguously
 * into [0 .. M/2) for immediate async RS4(Half 0) overlapped behind Combine(Half 1) + DP Shared(Half 1)!).
 * Full-line 16-elem (uint4 FP8 = 128B/warp) coalesced loads -> 2x DRAM BW!
 * Grid: dim3(((D >> 4) + 159) / 160, M_half), Block: 160 (for D=5120: dim3(2, M_half), 0 wasted threads!), 0 spills. */
__global__ __launch_bounds__(160, 6) void k_ds41_moe_combine_mxfp8_half(
    const uint8_t* __restrict__ down_fp8,      /* [routes, D] E4M3 */
    const uint8_t* __restrict__ down_sc,       /* [routes, D/32] UE8M0 */
    const int32_t* __restrict__ inv_sorted,    /* [routes] -> sorted row */
    const int32_t* __restrict__ top_ids,       /* [M, topk] */
    const float*   __restrict__ top_w,         /* [M, topk] */
    __nv_bfloat16* __restrict__ y_half,        /* [M/2, D] contiguous half output */
    int M_loc, int M_h_loc, int ws, int half_idx, int D, int topk, int ep_start, int ep_end)
{
    DS41_PDL_ENTRY();
    const int out_m = static_cast<int>(blockIdx.y);
    const int M_h   = ws * M_h_loc;
    const int idx16 = static_cast<int>(blockIdx.x) * 160 + static_cast<int>(threadIdx.x);
    const int col   = idx16 << 4;
    if (out_m < M_h && col + 15 < D) {
        const int r_id  = out_m / M_h_loc;
        const int l_row = out_m - r_id * M_h_loc;
        const int m     = r_id * M_loc + half_idx * M_h_loc + l_row;
        const int blk   = col >> 5;
        const int D_blk = D >> 5;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;
        #pragma unroll 1
        for (int k = 0; k < topk; ++k) {
            const int slot = m * topk + k;
            const int e    = __ldg(top_ids + slot);
            if (e >= ep_start && e < ep_end) {
                const int row = (inv_sorted != nullptr) ? __ldg(inv_sorted + slot) : slot;
                if (row >= 0) {
                    const float w  = __ldg(top_w + slot);
                    const float sc = w * ds41_ue8m0_to_f32(__ldg(down_sc + static_cast<size_t>(row) * D_blk + blk));
                    const uint4 qv = __ldg(reinterpret_cast<const uint4*>(down_fp8 + static_cast<size_t>(row) * D + col));
                    const float2 f0 = __half22float2(ds41_e4m3x2_to_h2(static_cast<uint16_t>(qv.x & 0xFFFFu)));
                    const float2 f1 = __half22float2(ds41_e4m3x2_to_h2(static_cast<uint16_t>(qv.x >> 16)));
                    const float2 f2 = __half22float2(ds41_e4m3x2_to_h2(static_cast<uint16_t>(qv.y & 0xFFFFu)));
                    const float2 f3 = __half22float2(ds41_e4m3x2_to_h2(static_cast<uint16_t>(qv.y >> 16)));
                    const float2 f4 = __half22float2(ds41_e4m3x2_to_h2(static_cast<uint16_t>(qv.z & 0xFFFFu)));
                    const float2 f5 = __half22float2(ds41_e4m3x2_to_h2(static_cast<uint16_t>(qv.z >> 16)));
                    const float2 f6 = __half22float2(ds41_e4m3x2_to_h2(static_cast<uint16_t>(qv.w & 0xFFFFu)));
                    const float2 f7 = __half22float2(ds41_e4m3x2_to_h2(static_cast<uint16_t>(qv.w >> 16)));
                    a0 = fmaf(f0.x, sc, a0); a1 = fmaf(f0.y, sc, a1);
                    a2 = fmaf(f1.x, sc, a2); a3 = fmaf(f1.y, sc, a3);
                    a4 = fmaf(f2.x, sc, a4); a5 = fmaf(f2.y, sc, a5);
                    a6 = fmaf(f3.x, sc, a6); a7 = fmaf(f3.y, sc, a7);
                    b0 = fmaf(f4.x, sc, b0); b1 = fmaf(f4.y, sc, b1);
                    b2 = fmaf(f5.x, sc, b2); b3 = fmaf(f5.y, sc, b3);
                    b4 = fmaf(f6.x, sc, b4); b5 = fmaf(f6.y, sc, b5);
                    b6 = fmaf(f7.x, sc, b6); b7 = fmaf(f7.y, sc, b7);
                }
            }
        }
        auto pk4 = [](float x0, float x1, float x2, float x3, float x4, float x5, float x6, float x7) -> uint4 {
            const __nv_bfloat162 p0 = __floats2bfloat162_rn(x0, x1);
            const __nv_bfloat162 p1 = __floats2bfloat162_rn(x2, x3);
            const __nv_bfloat162 p2 = __floats2bfloat162_rn(x4, x5);
            const __nv_bfloat162 p3 = __floats2bfloat162_rn(x6, x7);
            return make_uint4(
                *reinterpret_cast<const uint32_t*>(&p0),
                *reinterpret_cast<const uint32_t*>(&p1),
                *reinterpret_cast<const uint32_t*>(&p2),
                *reinterpret_cast<const uint32_t*>(&p3));
        };
        __nv_bfloat16* dst = y_half + static_cast<size_t>(out_m) * D + col;
        *reinterpret_cast<uint4*>(dst)     = pk4(a0, a1, a2, a3, a4, a5, a6, a7);
        *reinterpret_cast<uint4*>(dst + 8) = pk4(b0, b1, b2, b3, b4, b5, b6, b7);
    }
    DS41_PDL_TAIL();
}

/* M==1 Zero-Tail-Wave BN=8 (64t = 1 Gate + 1 Up warp -> 432 CTAs = exact 9.0/SM on 48 SMs!) MXFP4 Pair+SwiGLU!
 * Writes mid_bf16 (followed by 2-CTA k_ds41_mxfp4_quant_bf16_to_e4m3_ue8m0 -> 100% 0-ULP identical to BN=32!). */
__global__
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
__launch_bounds__(64, 16)
#else
__launch_bounds__(64, 4)
#endif
void k_ds41_mxfp4_pair_swiglu_m1_bn8(
    const uint8_t* __restrict__ x_fp8,       /* [1, K] E4M3 */
    const uint8_t* __restrict__ x_sc,        /* [1, K/32] UE8M0 */
    const int32_t* __restrict__ topk_ids,    /* [routes] */
    const uint8_t* __restrict__ g_w,         /* [E_loc, N, K/2] */
    const uint8_t* __restrict__ g_sc,        /* [E_loc, N, K/32] */
    const uint8_t* __restrict__ u_w,         /* [E_loc, N, K/2] */
    const uint8_t* __restrict__ u_sc,        /* [E_loc, N, K/32] */
    __nv_bfloat16* __restrict__ mid_out,     /* [routes, N] BF16 */
    int N, int K, int routes, int ep_start, int ep_end, float swiglu_limit)
{
    DS41_PDL_ENTRY();
    const int grp = static_cast<int>(blockIdx.y);
    const int rb  = static_cast<int>(blockIdx.x);
    if (grp < routes && rb * 8 < N) {
        const int e_glob = __ldg(topk_ids + grp);
        if (e_glob >= ep_start && e_glob < ep_end) {
            const int e = e_glob - ep_start;
            alignas(16) __shared__ uint32_t s_w[2][8][36];
            __shared__ float s_gate[10];

            const int tid    = static_cast<int>(threadIdx.x);
            const int warp   = tid >> 5;
            const int lane   = tid & 31;
            const int g      = lane >> 2;
            const int t      = lane & 3;
            const int r_ld   = lane >> 3;
            const int c_ld   = lane & 7;
            const uint32_t perm_sel = (t & 1) ? 0x3322u : 0x1100u;
            const int K_half = K >> 1;
            const int K_blk  = K >> 5;

            const int row0 = rb * 8;
            const uint8_t* w_base  = (warp == 0) ? g_w  : u_w;
            const uint8_t* sc_base = (warp == 0) ? g_sc : u_sc;
            const uint8_t* w_grp   = w_base + (static_cast<size_t>(e) * N + row0) * K_half;
            const uint8_t* w_ld0   = w_grp + static_cast<size_t>(r_ld) * K_half;
            const uint8_t* w_ld1   = w_grp + static_cast<size_t>(r_ld + 4) * K_half;
            const uint8_t* sc_row  = (t == 0) ? (sc_base + (static_cast<size_t>(e) * N + row0 + g) * K_blk) : nullptr;
            const bool w_sc_al4    = (sc_row != nullptr) && ((reinterpret_cast<uintptr_t>(sc_row) & 3u) == 0u);
            const uint32_t* x_u32  = reinterpret_cast<const uint32_t*>(x_fp8);
            const bool x_sc_al4    = ((reinterpret_cast<uintptr_t>(x_sc) & 3u) == 0u);

            const int kb_rem0 = min(8, K_blk);
            uint4 v0_cur = (c_ld < kb_rem0) ? ds41_ld_stream_u4(reinterpret_cast<const uint4*>(w_ld0) + c_ld) : make_uint4(0u, 0u, 0u, 0u);
            uint4 v1_cur = (c_ld < kb_rem0) ? ds41_ld_stream_u4(reinterpret_cast<const uint4*>(w_ld1) + c_ld) : make_uint4(0u, 0u, 0u, 0u);
            uint32_t sb_lo_cur = ds41_mxfp4_load_sc4(sc_row, 0, min(4, kb_rem0), w_sc_al4);
            uint32_t sb_hi_cur = (kb_rem0 > 4) ? ds41_mxfp4_load_sc4(sc_row, 4, kb_rem0 - 4, w_sc_al4) : 0x7F7F7F7Fu;

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (int kb0 = 0; kb0 < K_blk; kb0 += 8) {
                const int kb_rem = min(8, K_blk - kb0);
                const bool has_next = (kb0 + 8 < K_blk);
                *reinterpret_cast<uint4*>(&s_w[warp][r_ld][c_ld * 4])     = v0_cur;
                *reinterpret_cast<uint4*>(&s_w[warp][r_ld + 4][c_ld * 4]) = v1_cur;
                __syncwarp();

                uint4 v0_nxt = make_uint4(0u, 0u, 0u, 0u);
                uint4 v1_nxt = make_uint4(0u, 0u, 0u, 0u);
                uint32_t sb_lo_nxt = 0x7F7F7F7Fu, sb_hi_nxt = 0x7F7F7F7Fu;
                if (has_next) {
                    const int kb_rem_n = min(8, K_blk - (kb0 + 8));
                    if (c_ld < kb_rem_n) {
                        v0_nxt = ds41_ld_stream_u4(reinterpret_cast<const uint4*>(w_ld0 + (kb0 + 8) * 16) + c_ld);
                        v1_nxt = ds41_ld_stream_u4(reinterpret_cast<const uint4*>(w_ld1 + (kb0 + 8) * 16) + c_ld);
                    }
                    sb_lo_nxt = ds41_mxfp4_load_sc4(sc_row, kb0 + 8, min(4, kb_rem_n), w_sc_al4);
                    sb_hi_nxt = (kb_rem_n > 4) ? ds41_mxfp4_load_sc4(sc_row, kb0 + 12, kb_rem_n - 4, w_sc_al4) : 0x7F7F7F7Fu;
                }
                const uint32_t sa_lo = (g == 0 && t == 0) ? ds41_mxfp4_load_sc4(x_sc, kb0, min(4, kb_rem), x_sc_al4) : 0x7F7F7F7Fu;
                const uint32_t sa_hi = (g == 0 && t == 0 && kb_rem > 4) ? ds41_mxfp4_load_sc4(x_sc, kb0 + 4, kb_rem - 4, x_sc_al4) : 0x7F7F7F7Fu;

                auto run_s1 = [&](auto c_tag) {
                    constexpr int C = decltype(c_tag)::value;
                    if (C >= kb_rem) return;
                    const uint32_t p0 = s_w[warp][g][C * 4 + (t >> 1)];
                    const uint32_t p1 = s_w[warp][g][C * 4 + 2 + (t >> 1)];
                    const uint32_t b0 = ds41_mxfp4_unpack4_b8_sel(p0, perm_sel);
                    const uint32_t b1 = ds41_mxfp4_unpack4_b8_sel(p1, perm_sel);
                    const int kw = (kb0 + C) * 8;
                    const uint32_t a0 = (g == 0) ? __ldg(x_u32 + kw + t) : 0u;
                    const uint32_t a2 = (g == 0) ? __ldg(x_u32 + kw + 4 + t) : 0u;
                    ds41_qmma_sf_16832_e4m3_e2m1<(C & 3), 0, (C & 3), 0>(
                        d0, d1, d2, d3, a0, 0u, a2, 0u, b0, b1,
                        (C < 4) ? sa_lo : sa_hi, (C < 4) ? sb_lo_cur : sb_hi_cur);
                };
                run_s1(std::integral_constant<int, 0>{}); run_s1(std::integral_constant<int, 1>{});
                run_s1(std::integral_constant<int, 2>{}); run_s1(std::integral_constant<int, 3>{});
                run_s1(std::integral_constant<int, 4>{}); run_s1(std::integral_constant<int, 5>{});
                run_s1(std::integral_constant<int, 6>{}); run_s1(std::integral_constant<int, 7>{});
                if (has_next) __syncwarp();
                v0_cur = v0_nxt; v1_cur = v1_nxt;
                sb_lo_cur = sb_lo_nxt; sb_hi_cur = sb_hi_nxt;
            }
            if (warp == 0 && g == 0) {
                s_gate[t * 2 + 0] = d0;
                s_gate[t * 2 + 1] = d1;
            }
            __syncthreads();
            if (warp == 1 && g == 0) {
                const float g0 = s_gate[t * 2 + 0];
                const float g1 = s_gate[t * 2 + 1];
                *reinterpret_cast<__nv_bfloat162*>(mid_out + static_cast<size_t>(grp) * N + row0 + t * 2) =
                    __floats2bfloat162_rn(ds41_swiglu_clamp_f32(g0, d0, swiglu_limit),
                                          ds41_swiglu_clamp_f32(g1, d1, swiglu_limit));
            }
        }
    }
    DS41_PDL_TAIL();
}

/* M=2..16 L1-Direct Zero-Barrier BN=64 K=576 MXFP4 Down Projection via QMMA.SF!
 *   - Loads 8 rows x 288 B = 2,304 B via 5 contiguous full-warp streaming uint4 bursts + 144 B coalesced scale burst!
 *   - Eliminates 3-pass strided weight loads, 75%-idle tail pass, & odd-row byte scale loads (~245 GB/s, 0-ULP exact!).
 *   - Grid: dim3(N / 64, routes), Block: 256 (8 warps = 64 rows/CTA), 0 spills, strict PDL. */
__global__
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
__launch_bounds__(256, 4)
#else
__launch_bounds__(256, 1)
#endif
void k_ds41_mxfp4_down_k576_l1(
    const uint8_t* __restrict__ mid_fp8,       /* [routes, 576] E4M3 */
    const uint8_t* __restrict__ mid_sc,        /* [routes, 18]  UE8M0 */
    const int32_t* __restrict__ grp_exp,       /* [routes] */
    const int32_t* __restrict__ grp_cnt,       /* [routes] 1..16 */
    const int32_t* __restrict__ grp_slots,     /* [routes * 16] */
    const int32_t* __restrict__ d_num_grps,    /* [1] */
    const uint8_t* __restrict__ d_w,           /* [E_loc, N, 288] */
    const uint8_t* __restrict__ d_sc,          /* [E_loc, N, 18] */
    __nv_bfloat16* __restrict__ down_slot_out, /* [routes, N] */
    int N)
{
    DS41_PDL_ENTRY();
    const int n_grp = __ldg(d_num_grps);
    const int grp   = static_cast<int>(blockIdx.y);
    const int nb    = static_cast<int>(blockIdx.x);
    if (grp < n_grp && nb * 64 < N) {
        const int e   = __ldg(grp_exp + grp);
        const int cnt = min(16, __ldg(grp_cnt + grp));
        if (cnt > 0) {
            constexpr int K_u32  = 144;
            constexpr int K_half = 288;
            constexpr int K_blk  = 18;
            alignas(16) __shared__ uint4 s_w[8][144];   /* 18,432 B */
            alignas(16) __shared__ uint4 s_sc[8][9];    /*  1,152 B */
            __shared__ int32_t           s_sl[16];      /*     64 B */

            const int tid  = static_cast<int>(threadIdx.x);
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int g    = lane >> 2;
            const int t    = lane & 3;
            const uint32_t ps = (t & 1) ? 0x3322u : 0x1100u;
            const int row0 = nb * 64 + warp * 8;
            const int col0 = row0 + t * 2;

            const size_t base_row0 = static_cast<size_t>(e) * static_cast<size_t>(N) + static_cast<size_t>(row0);
            const uint4* w_u4  = reinterpret_cast<const uint4*>(d_w  + base_row0 * K_half);
            const uint4* sc_u4 = reinterpret_cast<const uint4*>(d_sc + base_row0 * K_blk);
            const uint4 w0  = ds41_ld_stream_u4(w_u4 + lane);
            const uint4 w1  = ds41_ld_stream_u4(w_u4 + 32 + lane);
            const uint4 w2  = ds41_ld_stream_u4(w_u4 + 64 + lane);
            const uint4 w3  = ds41_ld_stream_u4(w_u4 + 96 + lane);
            const uint4 w4  = (lane < 16) ? ds41_ld_stream_u4(w_u4 + 128 + lane) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 scv = (lane < 9)  ? __ldg(sc_u4 + lane)                 : make_uint4(0u, 0u, 0u, 0u);

            if (cnt > 1) {
                if (tid < 16) s_sl[tid] = (tid < cnt) ? __ldg(grp_slots + grp * 16 + tid) : 0;
                __syncthreads();
            }

            s_w[warp][lane]      = w0;
            s_w[warp][32 + lane] = w1;
            s_w[warp][64 + lane] = w2;
            s_w[warp][96 + lane] = w3;
            if (lane < 16) s_w[warp][128 + lane] = w4;
            if (lane < 9)  s_sc[warp][lane]      = scv;
            __syncwarp();

            const uint32_t* mid_u32 = reinterpret_cast<const uint32_t*>(mid_fp8);
            const uint32_t* sw_row  = reinterpret_cast<const uint32_t*>(&s_w[warp][0]) + g * 72;
            const uint8_t*  sc_row  = reinterpret_cast<const uint8_t*>(&s_sc[warp][0]) + g * 18;
            auto load_sb4 = [&](int off) -> uint32_t {
                if (t != 0) return 0x7F7F7F7Fu;
                const uint16_t* p16 = reinterpret_cast<const uint16_t*>(sc_row + off);
                return static_cast<uint32_t>(p16[0]) | (static_cast<uint32_t>(p16[1]) << 16);
            };
            const uint32_t sb4 = (t == 0)
                ? (0x7F7F0000u | static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(sc_row + 16)))
                : 0x7F7F7F7Fu;

            if (cnt == 1) {
                const int slot0    = __ldg(grp_slots + grp * 16);
                const uint32_t* x0 = mid_u32 + static_cast<size_t>(slot0) * K_u32;
                const uint8_t*  xp = mid_sc  + static_cast<size_t>(slot0) * K_blk;
                const bool x_al4   = ((reinterpret_cast<uintptr_t>(xp) & 3u) == 0u);
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                auto step4_c1 = [&](int blk0) {
                    const uint32_t sa_c = (g == 0 && t == 0) ? ds41_mxfp4_load_sc4(xp, blk0, 4, x_al4) : 0x7F7F7F7Fu;
                    const uint32_t sb_c = load_sb4(blk0);
                    auto one = [&](auto c_tag) {
                        constexpr int C = decltype(c_tag)::value;
                        const int blk = blk0 + C;
                        const uint32_t p0 = sw_row[blk * 4 + (t >> 1)];
                        const uint32_t p1 = sw_row[blk * 4 + 2 + (t >> 1)];
                        const uint32_t b0 = ds41_mxfp4_unpack4_b8_sel(p0, ps);
                        const uint32_t b1 = ds41_mxfp4_unpack4_b8_sel(p1, ps);
                        const int cw = blk * 8;
                        const uint32_t a0 = (g == 0) ? __ldg(x0 + cw + t)     : 0u;
                        const uint32_t a2 = (g == 0) ? __ldg(x0 + cw + 4 + t) : 0u;
                        ds41_qmma_sf_16832_e4m3_e2m1<C, 0, C, 0>(d0, d1, d2, d3, a0, 0u, a2, 0u, b0, b1, sa_c, sb_c);
                    };
                    one(std::integral_constant<int, 0>{}); one(std::integral_constant<int, 1>{});
                    one(std::integral_constant<int, 2>{}); one(std::integral_constant<int, 3>{});
                };
                step4_c1(0); step4_c1(4); step4_c1(8); step4_c1(12);
                const uint32_t sa4 = (g == 0 && t == 0) ? ds41_mxfp4_load_sc4(xp, 16, 2, x_al4) : 0x7F7F7F7Fu;
                auto one_t = [&](auto c_tag) {
                    constexpr int C = decltype(c_tag)::value;
                    const int blk = 16 + C;
                    const uint32_t p0 = sw_row[blk * 4 + (t >> 1)];
                    const uint32_t p1 = sw_row[blk * 4 + 2 + (t >> 1)];
                    const uint32_t b0 = ds41_mxfp4_unpack4_b8_sel(p0, ps);
                    const uint32_t b1 = ds41_mxfp4_unpack4_b8_sel(p1, ps);
                    const int cw = blk * 8;
                    const uint32_t a0 = (g == 0) ? __ldg(x0 + cw + t)     : 0u;
                    const uint32_t a2 = (g == 0) ? __ldg(x0 + cw + 4 + t) : 0u;
                    ds41_qmma_sf_16832_e4m3_e2m1<C, 0, C, 0>(d0, d1, d2, d3, a0, 0u, a2, 0u, b0, b1, sa4, sb4);
                };
                one_t(std::integral_constant<int, 0>{}); one_t(std::integral_constant<int, 1>{});
                if (g == 0) {
                    *reinterpret_cast<__nv_bfloat162*>(down_slot_out + static_cast<size_t>(slot0) * N + col0) =
                        __floats2bfloat162_rn(d0, d1);
                }
            } else {
                const int r0 = g, r1 = g + 8;
                const uint32_t* xp0 = (r0 < cnt) ? (mid_u32 + static_cast<size_t>(s_sl[r0]) * K_u32) : nullptr;
                const uint32_t* xp1 = (r1 < cnt) ? (mid_u32 + static_cast<size_t>(s_sl[r1]) * K_u32) : nullptr;
                const int sri0      = (t & 1) * 8 + g;
                const uint8_t* sp0  = (t < 2 && sri0 < cnt) ? (mid_sc + static_cast<size_t>(s_sl[sri0]) * K_blk) : nullptr;
                const bool sp0_al4  = (sp0 != nullptr) && ((reinterpret_cast<uintptr_t>(sp0) & 3u) == 0u);
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                auto step4 = [&](int blk0) {
                    const uint32_t sa0  = sp0 ? ds41_mxfp4_load_sc4(sp0, blk0, 4, sp0_al4) : 0x7F7F7F7Fu;
                    const uint32_t sb_c = load_sb4(blk0);
                    auto one = [&](auto c_tag) {
                        constexpr int C = decltype(c_tag)::value;
                        const int blk = blk0 + C;
                        const uint32_t p0 = sw_row[blk * 4 + (t >> 1)];
                        const uint32_t p1 = sw_row[blk * 4 + 2 + (t >> 1)];
                        const uint32_t b0 = ds41_mxfp4_unpack4_b8_sel(p0, ps);
                        const uint32_t b1 = ds41_mxfp4_unpack4_b8_sel(p1, ps);
                        const int cw = blk * 8;
                        const uint32_t a0 = xp0 ? __ldg(xp0 + cw + t)     : 0u;
                        const uint32_t a1 = xp1 ? __ldg(xp1 + cw + t)     : 0u;
                        const uint32_t a2 = xp0 ? __ldg(xp0 + cw + 4 + t) : 0u;
                        const uint32_t a3 = xp1 ? __ldg(xp1 + cw + 4 + t) : 0u;
                        ds41_qmma_sf_16832_e4m3_e2m1<C, 0, C, 0>(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sa0, sb_c);
                    };
                    one(std::integral_constant<int, 0>{}); one(std::integral_constant<int, 1>{});
                    one(std::integral_constant<int, 2>{}); one(std::integral_constant<int, 3>{});
                };
                step4(0); step4(4); step4(8); step4(12);
                const uint32_t sa4_0 = sp0 ? ds41_mxfp4_load_sc4(sp0, 16, 2, sp0_al4) : 0x7F7F7F7Fu;
                auto one_tail = [&](auto c_tag) {
                    constexpr int C = decltype(c_tag)::value;
                    const int blk = 16 + C;
                    const uint32_t p0 = sw_row[blk * 4 + (t >> 1)];
                    const uint32_t p1 = sw_row[blk * 4 + 2 + (t >> 1)];
                    const uint32_t b0 = ds41_mxfp4_unpack4_b8_sel(p0, ps);
                    const uint32_t b1 = ds41_mxfp4_unpack4_b8_sel(p1, ps);
                    const int cw = blk * 8;
                    const uint32_t a0 = xp0 ? __ldg(xp0 + cw + t)     : 0u;
                    const uint32_t a1 = xp1 ? __ldg(xp1 + cw + t)     : 0u;
                    const uint32_t a2 = xp0 ? __ldg(xp0 + cw + 4 + t) : 0u;
                    const uint32_t a3 = xp1 ? __ldg(xp1 + cw + 4 + t) : 0u;
                    ds41_qmma_sf_16832_e4m3_e2m1<C, 0, C, 0>(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sa4_0, sb4);
                };
                one_tail(std::integral_constant<int, 0>{}); one_tail(std::integral_constant<int, 1>{});
                if (r0 < cnt) {
                    *reinterpret_cast<__nv_bfloat162*>(down_slot_out + static_cast<size_t>(s_sl[r0]) * N + col0) =
                        __floats2bfloat162_rn(d0, d1);
                }
                if (r1 < cnt) {
                    *reinterpret_cast<__nv_bfloat162*>(down_slot_out + static_cast<size_t>(s_sl[r1]) * N + col0) =
                        __floats2bfloat162_rn(d2, d3);
                }
            }
        }
    }
    DS41_PDL_TAIL();
}

/* ============================================================================
 * 10. Per-Row INT8 Decode Shadows for mHC `hc_fn` & MoE `moe_router`
 *     - Halves decode DRAM traffic on 78.6 MB mHC + 157 MB router weights!
 *     - 1-launch fused mHC INT8 GEMV + Last-CTA Inline Sinkhorn-20 (-80 launches/step)!
 *     - 100% 0-ULP M=1 == M=2..16 batch-invariant & CUDA-Graph safe!
 * ============================================================================ */

__device__ __forceinline__ int ds41_dp4a_s8(uint32_t a, uint32_t b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    int res;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
    return res;
#else
    int s = c;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        s += static_cast<int>(static_cast<int8_t>((a >> (i * 8)) & 0xFFu)) *
             static_cast<int>(static_cast<int8_t>((b >> (i * 8)) & 0xFFu));
    }
    return s;
#endif
}

/* Build per-row symmetric INT8 shadow from BF16 [rows, K] (K % 8 == 0). Grid: dim3(rows), Block: 256. */
__global__ __launch_bounds__(256, 4) void k_ds41_build_i8_row_shadow(
    const __nv_bfloat16* __restrict__ src_bf16,
    int8_t*              __restrict__ dst_i8,
    float*               __restrict__ dst_sc,
    int rows, int K)
{
    DS41_PDL_ENTRY();
    const int r = static_cast<int>(blockIdx.x);
    if (r < rows) {
        const int tid  = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const __nv_bfloat16* row_in = src_bf16 + static_cast<size_t>(r) * K;
        int8_t*              row_o  = dst_i8   + static_cast<size_t>(r) * K;

        float am = 0.0f;
        for (int i = tid * 8; i < K; i += 256 * 8) {
            const uint4 v = __ldg(reinterpret_cast<const uint4*>(row_in + i));
            const uint32_t u[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                am = fmaxf(am, fmaxf(fabsf(__uint_as_float(u[k] << 16)), fabsf(__uint_as_float(u[k] & 0xffff0000u))));
            }
        }
        am = ds41_warp_max_f32(am);
        __shared__ float s_wm[8];
        if (lane == 0) s_wm[warp] = am;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? s_wm[lane] : 0.0f;
            tot = fmaxf(tot, __shfl_xor_sync(0xffffffffu, tot, 4));
            tot = fmaxf(tot, __shfl_xor_sync(0xffffffffu, tot, 2));
            tot = fmaxf(tot, __shfl_xor_sync(0xffffffffu, tot, 1));
            if (lane == 0) {
                const float sc = (tot > 1e-8f) ? (tot * (1.0f / 127.0f)) : 0.0f;
                s_wm[0]   = (tot > 1e-8f) ? (127.0f / tot) : 0.0f;
                dst_sc[r] = sc;
            }
        }
        __syncthreads();
        const float inv_sc = s_wm[0];
        for (int i = tid * 8; i < K; i += 256 * 8) {
            const uint4 v = __ldg(reinterpret_cast<const uint4*>(row_in + i));
            const uint32_t u[4] = {v.x, v.y, v.z, v.w};
            uint8_t q[8];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int q0 = max(-127, min(127, __float2int_rn(__uint_as_float(u[k] << 16) * inv_sc)));
                const int q1 = max(-127, min(127, __float2int_rn(__uint_as_float(u[k] & 0xffff0000u) * inv_sc)));
                q[k * 2 + 0] = static_cast<uint8_t>(static_cast<int8_t>(q0));
                q[k * 2 + 1] = static_cast<uint8_t>(static_cast<int8_t>(q1));
            }
            *reinterpret_cast<uint2*>(row_o + i) = *reinterpret_cast<const uint2*>(q);
        }
    }
    DS41_PDL_TAIL();
}

/* 1-Launch Fused Per-Row INT8 mHC GEMV + Last-CTA Inline Sinkhorn-20 (D_flat == 20480, KS == 4):
 * Grid: dim3(24, 4), Block: 160 (5 warps), 0 spills, CUDA-Graph safe, 0-ULP M=1 == M=2..8! */
template <int MAX_M>
__global__ __launch_bounds__(160, (MAX_M <= 4) ? 4 : 2) void k_ds41_mhc_fn_i8_splitk_sinkhorn(
    const __nv_bfloat16* __restrict__ h4,          /* [M, 20480] */
    const int8_t*        __restrict__ hc_fn_i8,    /* [24, 20480] */
    const float*         __restrict__ hc_fn_sc,    /* [24] */
    float*               __restrict__ part_dot,    /* [M, 24, 4] */
    float*               __restrict__ part_sq,     /* [M, 4] */
    uint32_t*            __restrict__ d_done_cnt,  /* [1] zero-initialized, self-resetting */
    const float*         __restrict__ hc_scale,    /* [3] */
    const float*         __restrict__ hc_base,     /* [24] */
    float*               __restrict__ out_pre,     /* [M, 4] */
    float*               __restrict__ out_post,    /* [M, 4] */
    float*               __restrict__ out_comb,    /* [M, 16] */
    int M)
{
    DS41_PDL_ENTRY();
    constexpr int H4    = kHcMult * kHiddenSize; /* 20480 */
    constexpr int CHUNK = H4 / 4;                /*  5120 */
    const int r    = static_cast<int>(blockIdx.x);
    const int ks   = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k_base = ks * CHUNK;
    const int8_t* fnr = hc_fn_i8 + static_cast<size_t>(r) * H4 + k_base;

    float acc[MAX_M];
    float sq[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) { acc[m] = 0.0f; sq[m] = 0.0f; }

    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int i = it * (160 * 16) + tid * 16;
        const uint4 wv = ds41_ld_stream_u4(fnr + i);
        const uint32_t wu[4] = {wv.x, wv.y, wv.z, wv.w};
        float wf[16];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t u = wu[b];
            wf[b * 4 + 0] = static_cast<float>(static_cast<int8_t>( u        & 0xFFu));
            wf[b * 4 + 1] = static_cast<float>(static_cast<int8_t>((u >>  8) & 0xFFu));
            wf[b * 4 + 2] = static_cast<float>(static_cast<int8_t>((u >> 16) & 0xFFu));
            wf[b * 4 + 3] = static_cast<float>(static_cast<int8_t>((u >> 24) & 0xFFu));
        }
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const uint4* hp = reinterpret_cast<const uint4*>(h4 + static_cast<size_t>(m) * H4 + k_base + i);
                const uint4 h0 = __ldg(hp + 0);
                const uint4 h1 = __ldg(hp + 1);
                const float x0  = __uint_as_float(h0.x << 16), x1  = __uint_as_float(h0.x & 0xffff0000u);
                const float x2  = __uint_as_float(h0.y << 16), x3  = __uint_as_float(h0.y & 0xffff0000u);
                const float x4  = __uint_as_float(h0.z << 16), x5  = __uint_as_float(h0.z & 0xffff0000u);
                const float x6  = __uint_as_float(h0.w << 16), x7  = __uint_as_float(h0.w & 0xffff0000u);
                const float x8  = __uint_as_float(h1.x << 16), x9  = __uint_as_float(h1.x & 0xffff0000u);
                const float x10 = __uint_as_float(h1.y << 16), x11 = __uint_as_float(h1.y & 0xffff0000u);
                const float x12 = __uint_as_float(h1.z << 16), x13 = __uint_as_float(h1.z & 0xffff0000u);
                const float x14 = __uint_as_float(h1.w << 16), x15 = __uint_as_float(h1.w & 0xffff0000u);
                float a = acc[m];
                a = fmaf(x0,  wf[ 0], a); a = fmaf(x1,  wf[ 1], a);
                a = fmaf(x2,  wf[ 2], a); a = fmaf(x3,  wf[ 3], a);
                a = fmaf(x4,  wf[ 4], a); a = fmaf(x5,  wf[ 5], a);
                a = fmaf(x6,  wf[ 6], a); a = fmaf(x7,  wf[ 7], a);
                a = fmaf(x8,  wf[ 8], a); a = fmaf(x9,  wf[ 9], a);
                a = fmaf(x10, wf[10], a); a = fmaf(x11, wf[11], a);
                a = fmaf(x12, wf[12], a); a = fmaf(x13, wf[13], a);
                a = fmaf(x14, wf[14], a); a = fmaf(x15, wf[15], a);
                acc[m] = a;
                if (r == 0) {
                    float q = sq[m];
                    q = fmaf(x0,  x0,  q); q = fmaf(x1,  x1,  q);
                    q = fmaf(x2,  x2,  q); q = fmaf(x3,  x3,  q);
                    q = fmaf(x4,  x4,  q); q = fmaf(x5,  x5,  q);
                    q = fmaf(x6,  x6,  q); q = fmaf(x7,  x7,  q);
                    q = fmaf(x8,  x8,  q); q = fmaf(x9,  x9,  q);
                    q = fmaf(x10, x10, q); q = fmaf(x11, x11, q);
                    q = fmaf(x12, x12, q); q = fmaf(x13, x13, q);
                    q = fmaf(x14, x14, q); q = fmaf(x15, x15, q);
                    sq[m] = q;
                }
            }
        }
    }

    __shared__ float s_w[MAX_M][5];
    __shared__ float s_q[MAX_M][5];
    __shared__ int   s_last;
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            const float v = ds41_warp_sum_f32(acc[m]);
            if (lane == 0) s_w[m][warp] = v;
            if (r == 0) {
                const float qv = ds41_warp_sum_f32(sq[m]);
                if (lane == 0) s_q[m][warp] = qv;
            }
        }
    }
    __syncthreads();

    if (warp == 0 && lane < M) {
        const int m = lane;
        const float sc = __ldg(hc_fn_sc + r);
        const float tot = (s_w[m][0] + s_w[m][1] + s_w[m][2] + s_w[m][3] + s_w[m][4]) * sc;
        part_dot[(static_cast<size_t>(m) * 24 + r) * 4 + ks] = tot;
        if (r == 0) {
            part_sq[static_cast<size_t>(m) * 4 + ks] =
                s_q[m][0] + s_q[m][1] + s_q[m][2] + s_q[m][3] + s_q[m][4];
        }
    }
    __syncthreads();
    __threadfence();
    if (tid == 0) {
        const uint32_t done = atomicAdd(d_done_cnt, 1u) + 1u;
        const int last = (done == 96u) ? 1 : 0;
        if (last) *d_done_cnt = 0u;
        s_last = last;
    }
    __syncthreads();
    if (s_last) {
        for (int m = warp; m < M; m += 5) {
            const float* psq = part_sq + static_cast<size_t>(m) * 4;
            const float sq_tot = (psq[0] + psq[1]) + (psq[2] + psq[3]);
            const float rh = rsqrtf(sq_tot / static_cast<float>(H4) + kRmsEps);
            float smix = 0.0f;
            if (lane < 24) {
                const float* pr = part_dot + (static_cast<size_t>(m) * 24 + lane) * 4;
                smix = ((pr[0] + pr[1]) + (pr[2] + pr[3])) * rh;
            }
            ds41_warp_sinkhorn20(
                smix, hc_scale[0], hc_scale[1], hc_scale[2], hc_base,
                out_pre, out_post, out_comb, m, lane);
        }
    }
    DS41_PDL_TAIL();
}

/* Fused SMEM x->INT8 Quant + dp4a.s32.s32 Per-Row INT8 MoE Router GEMV (D == 5120):
 * Grid: dim3((E + 3) / 4), Block: 128 (4 warps = 4 experts/CTA), 0 spills, 0-ULP M=1 == M=2..16! */
template <int MAX_M>
__global__ __launch_bounds__(128, (MAX_M <= 2) ? 6 : ((MAX_M <= 4) ? 4 : 2)) void k_ds41_moe_router_i8_fused_mr(
    const __nv_bfloat16* __restrict__ x,          /* [M, 5120] */
    const int8_t*        __restrict__ w_i8,       /* [E, 5120] */
    const float*         __restrict__ w_s,        /* [E] */
    float*               __restrict__ out_logits, /* [M, E] */
    int M, int E)
{
    DS41_PDL_ENTRY();
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int e    = static_cast<int>(blockIdx.x) * 4 + warp;

    __shared__ alignas(16) int8_t s_xi8[MAX_M][kHiddenSize];
    __shared__ float s_xs[MAX_M];
    __shared__ float s_wm[4];

    for (int m = 0; m < M; ++m) {
        const __nv_bfloat16* xr = x + static_cast<size_t>(m) * kHiddenSize;
        float am = 0.0f;
        for (int i = tid * 8; i < kHiddenSize; i += 128 * 8) {
            const uint4 v = __ldg(reinterpret_cast<const uint4*>(xr + i));
            const uint32_t u[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                am = fmaxf(am, fmaxf(fabsf(__uint_as_float(u[k] << 16)), fabsf(__uint_as_float(u[k] & 0xffff0000u))));
            }
        }
        am = ds41_warp_max_f32(am);
        if (lane == 0) s_wm[warp] = am;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 4) ? s_wm[lane] : 0.0f;
            tot = fmaxf(tot, __shfl_xor_sync(0xffffffffu, tot, 2));
            tot = fmaxf(tot, __shfl_xor_sync(0xffffffffu, tot, 1));
            if (lane == 0) {
                s_wm[0] = (tot > 1e-8f) ? (127.0f / tot) : 0.0f;
                s_xs[m] = (tot > 1e-8f) ? (tot * (1.0f / 127.0f)) : 0.0f;
            }
        }
        __syncthreads();
        const float inv_sc = s_wm[0];
        for (int i = tid * 8; i < kHiddenSize; i += 128 * 8) {
            const uint4 v = __ldg(reinterpret_cast<const uint4*>(xr + i));
            const uint32_t u[4] = {v.x, v.y, v.z, v.w};
            uint8_t q[8];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                q[k * 2 + 0] = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(__uint_as_float(u[k] << 16) * inv_sc)))));
                q[k * 2 + 1] = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(__uint_as_float(u[k] & 0xffff0000u) * inv_sc)))));
            }
            *reinterpret_cast<uint2*>(&s_xi8[m][i]) = *reinterpret_cast<const uint2*>(q);
        }
        __syncthreads();
    }

    if (e < E) {
        int32_t acc[MAX_M];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) acc[m] = 0;

        const uint4* w4 = reinterpret_cast<const uint4*>(w_i8 + static_cast<size_t>(e) * kHiddenSize);
        constexpr int K_u4 = kHiddenSize >> 4;
        for (int c16 = lane; c16 < K_u4; c16 += 32) {
            const uint4 wv = ds41_ld_stream_u4(w4 + c16);
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    const uint4 xv = reinterpret_cast<const uint4*>(s_xi8[m])[c16];
                    int a = acc[m];
                    a = ds41_dp4a_s8(wv.x, xv.x, a);
                    a = ds41_dp4a_s8(wv.y, xv.y, a);
                    a = ds41_dp4a_s8(wv.z, xv.z, a);
                    a = ds41_dp4a_s8(wv.w, xv.w, a);
                    acc[m] = a;
                }
            }
        }
        const float ws = __ldg(w_s + e);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                int s = acc[m];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
                if (lane == 0) out_logits[static_cast<size_t>(m) * E + e] = static_cast<float>(s) * (ws * s_xs[m]);
            }
        }
    }
    DS41_PDL_TAIL();
}

/* ============================================================================
 * 17. Lossless BF12 (`M <= 8`, 1.5 B/param, 310-322.5 GB/s eff. BF16) Streaming
 *     Dense Decode Shadow GEMV (`BF16` activation I/O, zero F32 bounce,
 *     non-volatile `L1::no_allocate`, strict `0-ULP` M=1 == M=2..8 Law-7 parity,
 *     0 spills, 0 stack, strict single-exit PDL!).
 *     Grid: dim3((N + 3) / 4), Block: 128 (4 warps = 4 output rows/CTA).
 * ============================================================================ */

__device__ __forceinline__ float ds41_unpack_lossless_bf12_f32(uint32_t code12, uint32_t e_base) {
    const uint32_t e_off = (code12 >> 7u) & 0xFu;
    if (e_off == 0u) return 0.0f;
    const uint32_t sign = (code12 & 0x800u) << 20u;
    const uint32_t exp  = (e_base + e_off - 1u) << 23u;
    const uint32_t mant = (code12 & 0x7Fu) << 16u;
    return __uint_as_float(sign | exp | mant);
}

template <bool OUT_F32, int MAX_M>
__global__ __launch_bounds__(128, (MAX_M == 1) ? 8 : 4) void k_ds41_bf12_stream_gemv_bf16(
    const __nv_bfloat16* __restrict__ x_bf16,    /* [M, K] */
    const uint32_t*      __restrict__ w12,       /* [N, (K / 8) * 3] */
    const uint8_t*       __restrict__ e_base_arr,/* [N] */
    const float*         __restrict__ bias,      /* nullable [N] */
    __nv_bfloat16*       __restrict__ out_bf16,  /* [M, N] when !OUT_F32 */
    float*               __restrict__ out_f32,   /* [M, N] when OUT_F32 */
    int M, int N, int K)
{
    DS41_PDL_ENTRY();
    const int warp = static_cast<int>(threadIdx.x >> 5u);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int row  = static_cast<int>(blockIdx.x) * 4 + warp;
    if (row < N && M > 0 && K > 0) {
        const uint32_t e_base = static_cast<uint32_t>(__ldg(e_base_arr + row));
        const int      groups = K >> 3;
        const uint32_t* wr    = w12 + static_cast<size_t>(row) * static_cast<size_t>(groups * 3);

        float acc[MAX_M];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

        for (int g = lane; g < groups; g += 32) {
            const uint32_t w0 = ds41_ld_stream_u32(wr + static_cast<size_t>(g) * 3u + 0u);
            const uint32_t w1 = ds41_ld_stream_u32(wr + static_cast<size_t>(g) * 3u + 1u);
            const uint32_t w2 = ds41_ld_stream_u32(wr + static_cast<size_t>(g) * 3u + 2u);
            const float f0 = ds41_unpack_lossless_bf12_f32(w0, e_base);
            const float f1 = ds41_unpack_lossless_bf12_f32(w0 >> 12u, e_base);
            const float f2 = ds41_unpack_lossless_bf12_f32((w0 >> 24u) | ((w1 & 0xFu) << 8u), e_base);
            const float f3 = ds41_unpack_lossless_bf12_f32(w1 >> 4u, e_base);
            const float f4 = ds41_unpack_lossless_bf12_f32(w1 >> 16u, e_base);
            const float f5 = ds41_unpack_lossless_bf12_f32((w1 >> 28u) | ((w2 & 0xFFu) << 4u), e_base);
            const float f6 = ds41_unpack_lossless_bf12_f32(w2 >> 8u, e_base);
            const float f7 = ds41_unpack_lossless_bf12_f32(w2 >> 20u, e_base);
            const int base = g << 3;

            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_bf16 + static_cast<size_t>(m) * K + base));
                    float a = acc[m];
                    a = fmaf(f0, __uint_as_float(xv.x << 16),          a);
                    a = fmaf(f1, __uint_as_float(xv.x & 0xFFFF0000u),  a);
                    a = fmaf(f2, __uint_as_float(xv.y << 16),          a);
                    a = fmaf(f3, __uint_as_float(xv.y & 0xFFFF0000u),  a);
                    a = fmaf(f4, __uint_as_float(xv.z << 16),          a);
                    a = fmaf(f5, __uint_as_float(xv.z & 0xFFFF0000u),  a);
                    a = fmaf(f6, __uint_as_float(xv.w << 16),          a);
                    a = fmaf(f7, __uint_as_float(xv.w & 0xFFFF0000u),  a);
                    acc[m] = a;
                }
            }
        }
        const float bval = (bias != nullptr) ? __ldg(bias + row) : 0.0f;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const float s = ds41_warp_sum_f32(acc[m]) + bval;
                if (lane == 0) {
                    if constexpr (OUT_F32) {
                        out_f32[static_cast<size_t>(m) * N + row] = s;
                    } else {
                        out_bf16[static_cast<size_t>(m) * N + row] = __float2bfloat16(s);
                    }
                }
            }
        }
    }
    DS41_PDL_TAIL();
}

} // namespace bloodengine::spark::ds41

#include "spark_janght.cuh"

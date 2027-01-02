/*
 * spark_moe_3d.cuh — Zero-spill 3D stacked MoE kernels for NVIDIA DGX Spark GB10 (sm_121a):
 *   - Unified Law-7 0-ULP Cooperative Weight-Sharing M=1..16 Decode/Verify:
 *     * 0-sync on-device deduplication (`k_moe3d_dedup_m16`), C in {1,2,4,8} single-pass
 *       weight sharing up to W=8 DFly2.1 & 2-pass up to W=16 DFlash2
 *     * NVFP4: 16-row/CTA, zero-barrier direct-L1 for C=1 + bank-conflict-free SMEM s_x for C=2..8
 *     * AFFINE DP4A Q8-g64 (4b/6b/8b): 8-row/CTA direct-L1 zero-barrier 4 CTAs/SM
 *     * JANGT / JANGH2: 4-row/CTA direct-L1 zero-barrier 4 CTAs/SM
 *   - Zero-Sync 5-Launch GPU-Native Tile-Scheduled Grouped BF16 Tensor-Core Prefill
 *     (M >= 17, BM=96, BN=64 GU / BN=128 Down, BK=128, 256t = 2 CTAs/SM, 44 KB static SMEM,
 *      overlapped register-prefetched sA + L1/L2::evict_first streaming weight pipeline +
 *      BOS-spike overflow-free FP32 -> cvt.rn.bf16x2.f32 unpack + ldmatrix.x4 +
 *      mma.m16n8k16.bf16 + coalesced STG.128 cs epilogue + coalesced 32-lane SMEM-staged
 *      atomicAdd scatter, all 5 codecs x all 4 activations, immune to 65,504 FP16 NaN/clip!)
 *   - Legacy expert-to-BF16 / expert-to-FP8 dequantizers & batch kernels preserved
 *
 * Unified coverage across all 4 frontier MoE families:
 *   1. Qwen4-35B-A3B     (E=256, K=8,  H=2048, I=512;  JANGT/JANGH2/Affine, EP=2/4, Softmax Top-K)
 *   2. Hy4.1-Flash       (E=512, K=16, H=1536, I=1536; NVFP4 / fused gate_up Affine / JANGH2,
 *                         Pre-SiLU clamp 10.0, Sigmoid+Bias Top-K, scale=3.998)
 *   3. Ling-3.3-Flash    (E=512, K=8,  H=4096, I=1280; JANGT 1.5/2/3b + opt jt_cs [E,K], JANGH2 2/3/4b,
 *                         Group-Limited n_group=8 topk_group=4, Post-SiLU clamp 10.0, scale=2.5)
 *   4. DeepSeek-V4.1-1214(E=384, K=6,  H=5120, I=2304; JANGT + JANGH2 + NVFP4, asymmetric TP=4
 *                         {640,640,512,512}, sqrt(max(softplus(z),0))+bias router, Pre-SiLU clamp 10.0,
 *                         scale=1.5)
 *
 * Engineering guarantees:
 *   - 0 warnings under `-gencode arch=compute_121a,code=sm_121a -O3 -std=c++17 -Xptxas=-v -Werror=all-warnings`
 *   - 0 bytes stack frame, 0 bytes spill stores/loads, 0 STL/LDL, 0 odd-UR LDGSTS across every kernel
 *   - Non-volatile streaming L1::no_allocate 128-bit loads (`load_u4_l1_noalloc`)
 *   - Programmatic Dependent Launch (`BE_PDL_ENTRY()` / `BE_PDL_TAIL()`) on every kernel
 *   - Strict Law-7 identical FP32 reduction order across M=1..16 (0-ULP batch invariance)
 *   - Full EP=2/4 ownership filtering `[ep_start, ep_end)` and fused `gate_up_proj` (`row_offset`/`stride_n`)
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdlib>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <vector>

#include "../common/be_quant_math.cuh"
#include "../../common/be_gguf_iq_grids.h"
#include "spark_compact_scales_l2_moe.cuh"
#include "spark_kimi31_situ.cuh"

namespace bloodengine::spark::moe3d {

using namespace bloodengine::cuda_math;

/* ============================================================================
 * 1. Core Enums, Descriptors & Scratch Structs
 * ============================================================================ */

enum Moe3DKind : uint32_t {
    MOE3D_NONE   = 0,
    MOE3D_JANGT  = 1, /* 1.0/1.5/2.0/2.5/3.0b H128 trellis: jt_packed U32 [E,N,W], jt_scale F32 [E,N], jt_su F32 [K], opt jt_cs F32 [E,K], opt jt_ocol I32 [E,O], opt jt_wout F16 [E,N,O] */
    MOE3D_JANGH2 = 2, /* 2/3/4b H32 OddCubicV2: tq2_packed U32 [E,N,W], tq2_scales F16 [E,N] */
    MOE3D_AFFINE = 3, /* 2/3/4/6/8b unsigned affine: q U32 [E,N,W], s BF16 [E,N,K/gs], b BF16 [E,N,K/gs] */
    MOE3D_NVFP4  = 4, /* E2M1 U8 [E,N,K/2] + UE4M3 U8 [E,N,K/16] + global_mult F32 [E] */
    MOE3D_MXFP8  = 5, /* OCP MXFP8: F8_E4M3 U8 [E,N,K] + UE8M0 U8 [E,N,K/32], group_size=32, scale=exp2(u8-127) */
    MOE3D_EXL3   = 6, /* Native 3D EXL3 trellis: U16 [E,K_pad/16,N_pad/16,8*bits2] + d_s=sv F32 [E,N] + d_su F32 [K] or [E,K] */
};

enum Moe3DRouteKind : uint32_t {
    ROUTE_SOFTMAX_TOPK           = 0, /* Qwen4: full E-way FP32 softmax BEFORE top-k, renorm sum=1 */
    ROUTE_SIGMOID_BIAS_TOPK      = 1, /* Hy4.1: r=sigmoid(z), top-k by r+bias, w=(r/(sum_r+1e-20))*scale */
    ROUTE_SIGMOID_GROUP_TOPK     = 2, /* Ling-3.3: n_group groups, top-2 sum per group -> topk_group -> top-k, w=(r/(sum_r+1e-20))*scale */
    ROUTE_SQRTSOFTPLUS_BIAS_TOPK = 3, /* DS4.1: s=sqrt(max(softplus(z),0)), top-k by s+bias, w=(s/sum_s)*scale */
};

enum Moe3DActKind : uint32_t {
    ACT_SWIGLU           = 0, /* silu(g) * u */
    ACT_GEGLU            = 1, /* gelu_tanh(g) * u */
    ACT_PRESILU_CLAMP10  = 2, /* Hy4.1 / DS4.1: g=min(g, limit), u=clamp(u, -limit, limit), silu(g)*u */
    ACT_POSTSILU_CLAMP10 = 3, /* Ling-3.3 L64..71: min(silu(g), limit) * clamp(u, -limit, limit) */
    ACT_SITU             = 4, /* Kimi K3.1 experts */
};

/* Specialize only the gate/up paths. Other models still pass a single
 * float clamp and run the original activation without a SiTU branch. */
struct Moe3DSitu {
    float beta, linear_beta;
};

struct Moe3DProj {
    Moe3DKind kind = MOE3D_NONE;
    uint32_t E = 0, N = 0, K = 0; /* local E (when EP), local N, local K */
    uint32_t bits = 0, gs = 0, wpr = 0, O = 0;
    BeJangtParams jp{};
    const void*    d_w    = nullptr; /* U32 packed or U8 NVFP4 */
    const void*    d_s    = nullptr; /* F32 jt_scale / F16 tq2_scales / BF16 affine scales / U8 FP8 NVFP4 scales */
    const void*    d_b    = nullptr; /* F16 jt_wout / BF16 affine biases / F32 NVFP4 inv_global_scale [E] */
    const float*   d_su   = nullptr; /* JANGT [K] */
    const float*   d_cs   = nullptr; /* JANGT optional [E, K] */
    const int32_t* d_ocol = nullptr; /* JANGT optional [E, O] */
    uint32_t row_offset = 0;         /* For fused gate_up_proj [E, 2*N, ...]: gate uses 0, up uses N, stride_n = 2*N! */
    uint32_t stride_n   = 0;         /* Total rows per expert in d_w/d_s/d_b (0 => N) */
    bloodengine::spark::w15b::BeCompactUe8m0View compact_s{}; /* Optional 0-ULP 1b/2b UE8M0 compact scale view (MOE3D_MXFP8) */
    uint32_t compact_s_owned = 0u;   /* 1 when compact_s GPU buffers are owned by this Moe3DProj */
    uint32_t exl3_bits2         = 0u; /* MOE3D_EXL3 half-bits (3=1.5b,4=2b,5=2.5b,6=3b,7=3.5b,8=4b,12=6b,16=8b; 0=>bits*2) */
    uint32_t exl3_variant       = 2u; /* MOE3D_EXL3 codebook variant: 0=QTIP, 1=MCG, 2=MUL1 */
    uint32_t exl3_n_pad         = 0u; /* MOE3D_EXL3 padded N (multiple of 128; 0 => round_up_128(N)) */
    uint32_t exl3_k_pad         = 0u; /* MOE3D_EXL3 padded K (multiple of 128; 0 => round_up_128(K)) */
    uint32_t exl3_su_per_expert = 0u; /* MOE3D_EXL3: 0 => shared d_su[K], 1 => per-expert d_su[E, K] */

    __host__ __device__ __forceinline__ uint32_t eff_stride_n() const {
        return (stride_n != 0u) ? stride_n : N;
    }

    __host__ __device__ __forceinline__ uint32_t eff_exl3_bits2() const {
        return (exl3_bits2 != 0u) ? exl3_bits2 : (bits << 1u);
    }

    __host__ __device__ __forceinline__ uint32_t eff_exl3_n_pad() const {
        return (exl3_n_pad != 0u) ? exl3_n_pad : ((N + 127u) & ~127u);
    }

    __host__ __device__ __forceinline__ uint32_t eff_exl3_k_pad() const {
        return (exl3_k_pad != 0u) ? exl3_k_pad : ((K + 127u) & ~127u);
    }

    __host__ __device__ __forceinline__ size_t eff_exl3_expert_u16_stride() const {
        const size_t tk = static_cast<size_t>(eff_exl3_k_pad() >> 4u);
        const size_t tn = static_cast<size_t>(eff_exl3_n_pad() >> 4u);
        const size_t w  = static_cast<size_t>(eff_exl3_bits2() << 3u);
        return tk * tn * w;
    }

    __host__ __device__ __forceinline__ bool has_compact_ue8m0() const {
        return (kind == MOE3D_MXFP8)
            && (compact_s.sb_modes != nullptr)
            && (compact_s.sb_byte_offset != nullptr)
            && (compact_s.row_min_e != nullptr)
            && (compact_s.payload != nullptr)
            && (compact_s.rows >= E * eff_stride_n())
            && (compact_s.groups_per_row == ((K + 31u) >> 5u));
    }

    __host__ __device__ __forceinline__ uint32_t eff_wpr() const {
        if (wpr != 0u) return wpr;
        if (kind == MOE3D_JANGT) {
            if (K < 2u) return 0u;
            const uint32_t t_last = (K >> 1u) - 1u;
            const uint32_t off_last = t_last * jp.b2 - ((jp.b2 & 1u) * (t_last & 1u));
            return ((off_last + 12u + 31u) >> 5u) + 1u;
        }
        if (kind == MOE3D_NVFP4) return (K + 1u) >> 1u;
        if (kind == MOE3D_MXFP8) return K;
        return (K * bits + 31u) >> 5u;
    }

    /* Safe host helper (NOTE: caller owns shared pointers if fused gate_up) */
    void free_gpu() {
        if (d_w)    { cudaFree(const_cast<void*>(d_w));       d_w    = nullptr; }
        if (d_s)    { cudaFree(const_cast<void*>(d_s));       d_s    = nullptr; }
        if (d_b)    { cudaFree(const_cast<void*>(d_b));       d_b    = nullptr; }
        if (d_su)   { cudaFree(const_cast<float*>(d_su));     d_su   = nullptr; }
        if (d_cs)   { cudaFree(const_cast<float*>(d_cs));     d_cs   = nullptr; }
        if (d_ocol) { cudaFree(const_cast<int32_t*>(d_ocol)); d_ocol = nullptr; }
        if (compact_s_owned != 0u) {
            if (compact_s.sb_modes)       { cudaFree(const_cast<uint32_t*>(compact_s.sb_modes)); }
            if (compact_s.sb_byte_offset) { cudaFree(const_cast<uint64_t*>(compact_s.sb_byte_offset)); }
            if (compact_s.row_min_e)      { cudaFree(const_cast<uint8_t*>(compact_s.row_min_e)); }
            if (compact_s.payload)        { cudaFree(const_cast<uint8_t*>(compact_s.payload)); }
            compact_s_owned = 0u;
        }
        compact_s = bloodengine::spark::w15b::BeCompactUe8m0View{};
        kind = MOE3D_NONE;
        E = N = K = bits = gs = wpr = O = row_offset = stride_n = 0u;
        exl3_bits2 = exl3_n_pad = exl3_k_pad = exl3_su_per_expert = 0u;
        exl3_variant = 2u;
    }
};

using SparkCompactUe8m0Table = bloodengine::spark::w15b::BeCompactUe8m0Scales;

/* Opt-in Wave 15B Compact 1b/2b UE8M0 scale side-table gate (default OFF; enable via BE_MOE_COMPACT_UE8M0=1). */
inline bool moe3d_compact_ue8m0_enabled() {
    static const bool enabled = []() {
        const char* env = std::getenv("BE_MOE_COMPACT_UE8M0");
        return (env != nullptr && env[0] != '\0' && env[0] != '0');
    }();
    return enabled;
}

/* Opt-in Wave 15B Persisting-L2 N-Slab MoE down_proj gate (default OFF; enable via BE_MOE_L2_SLAB=1). */
inline bool moe3d_l2_slab_enabled() {
    static const bool enabled = []() {
        const char* env = std::getenv("BE_MOE_L2_SLAB");
        return (env != nullptr && env[0] != '\0' && env[0] != '0');
    }();
    return enabled;
}

inline bloodengine::spark::w15b::BeL2SlabDownConfig moe3d_l2_slab_config() {
    static const bloodengine::spark::w15b::BeL2SlabDownConfig cfg = []() {
        bloodengine::spark::w15b::BeL2SlabDownConfig c{};
        c.n_align = 128u; /* Matches BN=128 MXFP8 TC / 8x16-row decode alignment */
        if (const char* mb_env = std::getenv("BE_MOE_L2_SLAB_MB"); mb_env && mb_env[0] != '\0') {
            const long mb = std::strtol(mb_env, nullptr, 10);
            if (mb >= 8 && mb <= 18) {
                c.target_l2_bytes = static_cast<size_t>(mb) << 20u;
            }
        }
        return c;
    }();
    return cfg;
}

/* Lossless 0-ULP 1b/2b UE8M0 compact side-table packer for an already-loaded MOE3D_MXFP8 projection.
 * Verifies exact bit-for-bit decode parity on host before uploading and only commits when compact
 * representation strictly saves bytes vs raw UE8M0 scales. */
inline bool moe3d_try_pack_compact_ue8m0(
    Moe3DProj& proj,
    const uint8_t* h_raw_scales_opt,
    bool free_raw_d_s,
    cudaStream_t stream = nullptr,
    bloodengine::spark::w15b::BeCompactUe8m0Stats* out_stats = nullptr)
{
    using namespace bloodengine::spark::w15b;
    if (proj.kind != MOE3D_MXFP8 || proj.E == 0u || proj.N == 0u || proj.K == 0u) return false;
    if (h_raw_scales_opt == nullptr && proj.d_s == nullptr) return false;

    const uint32_t total_rows = proj.E * proj.eff_stride_n();
    const uint32_t gpr        = (proj.K + 31u) >> 5u;
    if (total_rows == 0u || gpr == 0u) return false;

    std::vector<uint8_t> h_tmp;
    const uint8_t* raw_ptr = h_raw_scales_opt;
    if (raw_ptr == nullptr) {
        h_tmp.resize(static_cast<size_t>(total_rows) * gpr);
        if (cudaMemcpy(h_tmp.data(), proj.d_s, h_tmp.size(), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return false;
        }
        raw_ptr = h_tmp.data();
    }

    SparkCompactUe8m0Table packed{};
    const BeCompactUe8m0Stats st = be_compact_ue8m0_pack(raw_ptr, total_rows, gpr, packed);
    if (out_stats != nullptr) *out_stats = st;

    /* Commit only when compact representation strictly reduces scale footprint. */
    if (st.total_compressed_bytes >= st.raw_bytes) return false;

    /* Built-in lossless 0-ULP round-trip verification across every (row, group). */
    const BeCompactUe8m0View hview = packed.host_view();
    for (uint32_t r = 0u; r < total_rows; ++r) {
        const uint8_t* row_raw = raw_ptr + static_cast<size_t>(r) * gpr;
        for (uint32_t g = 0u; g < gpr; ++g) {
            if (be_compact_ue8m0_decode_u8(hview, r, g) != row_raw[g]) {
                return false;
            }
        }
    }

    if (packed.upload_to_gpu(stream) != cudaSuccess) {
        return false;
    }
    if (stream != nullptr) {
        cudaStreamSynchronize(stream);
    } else {
        cudaDeviceSynchronize();
    }

    if (proj.compact_s_owned != 0u) {
        if (proj.compact_s.sb_modes)       cudaFree(const_cast<uint32_t*>(proj.compact_s.sb_modes));
        if (proj.compact_s.sb_byte_offset) cudaFree(const_cast<uint64_t*>(proj.compact_s.sb_byte_offset));
        if (proj.compact_s.row_min_e)      cudaFree(const_cast<uint8_t*>(proj.compact_s.row_min_e));
        if (proj.compact_s.payload)        cudaFree(const_cast<uint8_t*>(proj.compact_s.payload));
    }

    /* Transfer ownership of GPU device buffers from `packed` into `proj.compact_s`. */
    proj.compact_s       = packed.device_view();
    proj.compact_s_owned = 1u;
    packed.d_sb_modes       = nullptr;
    packed.d_sb_byte_offset = nullptr;
    packed.d_row_min_e      = nullptr;
    packed.d_payload        = nullptr;

    if (free_raw_d_s && proj.d_s != nullptr) {
        cudaFree(const_cast<void*>(proj.d_s));
        proj.d_s = nullptr;
    }
    return true;
}

/* Compact tile descriptor for zero-sync GPU-native Grouped TC Prefill (BM = 96) */
struct Moe3DTileDesc {
    uint32_t local_expert;
    uint32_t slot_start;
    uint16_t m_len; /* 1..96 */
    uint16_t pad;
};

/* Deduplicated expert work item for cooperative 0-ULP M=2..16 Decode/Verify */
struct Moe3DUniqueExp {
    uint32_t local_e;
    uint32_t count;     /* 1..16 */
    uint16_t slots[16]; /* ascending flat ms = m * top_k + k */
};

struct Moe3DScratch {
    int32_t* d_top_ids = nullptr; /* [M, top_k] */
    float*   d_top_w   = nullptr; /* [M, top_k] */
    float*   d_x_rot_g = nullptr; /* JANGT: [M, top_k, H], JANGH2: [M, H], else nullptr */
    float*   d_x_rot_u = nullptr; /* JANGT (if distinct from gate): [M, top_k, H], JANGH2: [M, H], else nullptr */
    float*   d_act     = nullptr; /* [M, top_k, I] */
    float*   d_act_rot = nullptr; /* Down JANGT/JANGH2: [M, top_k, I] (may alias d_act for JANGH2) */
    float*   d_up_tmp  = nullptr; /* Fallback only when gate.kind != up.kind: [M, top_k, I] */

    /* Cooperative M=2..16 0-ULP dedup & DP4A Q8-g64 scratch (Graph-safe, pre-allocated) */
    Moe3DUniqueExp* d_uniq       = nullptr;
    uint32_t*       d_n_uniq     = nullptr; /* [1] */
    float*          d_down_slots = nullptr; /* [M * top_k, H_out] */
    int8_t*         d_xq8        = nullptr; /* [M, K_pad64] */
    float*          d_xsc        = nullptr; /* [M, K_pad64 / 64] */
    float*          d_xsum32     = nullptr; /* [M, K_pad64 / 32] */
    int8_t*         d_act_q8     = nullptr; /* [M * top_k, I_pad64] */
    float*          d_act_sc     = nullptr; /* [M * top_k, I_pad64 / 64] */
    float*          d_act_sum32  = nullptr; /* [M * top_k, I_pad64 / 32] */
    size_t cap_uniq       = 0u;
    size_t cap_down_slots = 0u;
    size_t cap_xq8        = 0u;
    size_t cap_act_q8     = 0u;

    /* Zero-sync GPU-native Grouped BF16 TC Prefill (M >= 17) scratch (overflow-free +-3.38e38 BF16) */
    Moe3DTileDesc* d_pf_tiles        = nullptr;
    uint32_t*      d_pf_counters     = nullptr; /* [0]=BM96 tiles, [1]=total_loc, optional [2]=BM32 tiles */
    int32_t*       d_pf_slot_tok     = nullptr; /* [M * top_k] */
    float*         d_pf_slot_wt      = nullptr; /* [M * top_k] */
    uint16_t*      d_pf_slot_le      = nullptr; /* [M * top_k] */
    int32_t*       d_pf_pair_to_slot = nullptr; /* [M * top_k] deterministic pair->sorted_slot map */
    float*         d_pf_down_f32     = nullptr; /* [M * top_k, H_out] atomic-free deterministic down slots */
    __nv_bfloat16* d_pf_x_bf16_g     = nullptr; /* BF16 [M or M*top_k, K_in] */
    __nv_bfloat16* d_pf_x_bf16_u     = nullptr; /* BF16 [M or M*top_k, K_in] (only when !same_rot) */
    __nv_bfloat16* d_pf_act_bf16     = nullptr; /* BF16 [M * top_k, I_loc] */
    __nv_bfloat16* d_pf_act_rot_bf16 = nullptr; /* BF16 [M * top_k, I_loc] (only when down is JANGT) */
    float*         d_pf_gate_f32     = nullptr; /* [M * top_k, I_loc] (only when gate.kind != up.kind) */
    float*         d_pf_up_f32       = nullptr; /* [M * top_k, I_loc] (only when gate.kind != up.kind) */
    float*         d_pf_x_scale_g    = nullptr; /* [M or M*top_k] FP32 per-row scale for BF16 x_g */
    float*         d_pf_x_scale_u    = nullptr; /* [M or M*top_k] FP32 per-row scale for BF16 x_u */
    float*         d_pf_act_scale    = nullptr; /* [M * top_k]    FP32 per-slot scale for BF16 act_rot */
    size_t cap_pf_tiles   = 0u;
    size_t cap_pf_slots   = 0u;
    size_t cap_pf_down    = 0u;
    size_t cap_pf_xg      = 0u;
    size_t cap_pf_xu      = 0u;
    size_t cap_pf_act     = 0u;
    size_t cap_pf_act_rot = 0u;
    size_t cap_pf_gu_f32  = 0u;
    size_t cap_pf_xsc_g   = 0u;
    size_t cap_pf_xsc_u   = 0u;
    size_t cap_pf_act_sc  = 0u;

    /* Optional Wave 15B Persisting-L2 N-Slab accumulator buffer (BE_MOE_L2_SLAB=1) */
    float* d_l2_slab      = nullptr;
    size_t cap_l2_slab    = 0u; /* capacity in floats */
    bool pf_mixed_jangt   = false; /* Ling base model, set before allocating scratch */
};

/* Helper to grow persisting-L2 N-slab scratch buffer (idempotent, monotonic; returns false on OOM). */
inline bool moe3d_ensure_l2_slab(Moe3DScratch& sc, size_t need_floats) {
    if (need_floats == 0u) return true;
    if (need_floats <= sc.cap_l2_slab && sc.d_l2_slab != nullptr) return true;
    if (sc.d_l2_slab != nullptr) {
        cudaFree(sc.d_l2_slab);
        sc.d_l2_slab   = nullptr;
        sc.cap_l2_slab = 0u;
    }
    if (cudaMalloc(&sc.d_l2_slab, need_floats * sizeof(float)) != cudaSuccess || sc.d_l2_slab == nullptr) {
        sc.d_l2_slab   = nullptr;
        sc.cap_l2_slab = 0u;
        return false;
    }
    sc.cap_l2_slab = need_floats;
    return true;
}

/* Helper to allocate cooperative M=1..16 extra scratch (idempotent, monotonic growth) */
inline void moe3d_ensure_coop_scratch(
    Moe3DScratch& sc, uint32_t M, uint32_t top_k, uint32_t K_in, uint32_t I_loc, uint32_t H_out)
{
    const size_t n_mk = static_cast<size_t>(M) * top_k;
    if (n_mk > sc.cap_uniq) {
        if (sc.d_uniq) cudaFree(sc.d_uniq);
        cudaMalloc(&sc.d_uniq, n_mk * sizeof(Moe3DUniqueExp));
        sc.cap_uniq = n_mk;
    }
    if (!sc.d_n_uniq) {
        cudaMalloc(&sc.d_n_uniq, sizeof(uint32_t));
    }
    const size_t need_ds = n_mk * H_out;
    if (need_ds > sc.cap_down_slots) {
        if (sc.d_down_slots) cudaFree(sc.d_down_slots);
        cudaMalloc(&sc.d_down_slots, need_ds * sizeof(float));
        sc.cap_down_slots = need_ds;
    }
    const size_t k_pad64 = (static_cast<size_t>(K_in) + 63ULL) & ~63ULL;
    const size_t need_xq = static_cast<size_t>(M) * k_pad64;
    if (need_xq > sc.cap_xq8) {
        if (sc.d_xq8)    cudaFree(sc.d_xq8);
        if (sc.d_xsc)    cudaFree(sc.d_xsc);
        if (sc.d_xsum32) cudaFree(sc.d_xsum32);
        cudaMalloc(&sc.d_xq8,    need_xq * sizeof(int8_t));
        cudaMalloc(&sc.d_xsc,    (need_xq >> 6u) * sizeof(float));
        cudaMalloc(&sc.d_xsum32, (need_xq >> 5u) * sizeof(float));
        sc.cap_xq8 = need_xq;
    }
    const size_t i_pad64 = (static_cast<size_t>(I_loc) + 63ULL) & ~63ULL;
    const size_t need_aq = n_mk * i_pad64;
    if (need_aq > sc.cap_act_q8) {
        if (sc.d_act_q8)    cudaFree(sc.d_act_q8);
        if (sc.d_act_sc)    cudaFree(sc.d_act_sc);
        if (sc.d_act_sum32) cudaFree(sc.d_act_sum32);
        cudaMalloc(&sc.d_act_q8,    need_aq * sizeof(int8_t));
        cudaMalloc(&sc.d_act_sc,    (need_aq >> 6u) * sizeof(float));
        cudaMalloc(&sc.d_act_sum32, (need_aq >> 5u) * sizeof(float));
        sc.cap_act_q8 = need_aq;
    }
    if (moe3d_l2_slab_enabled() && H_out > 0u && n_mk > 0u) {
        const auto l2_cfg = moe3d_l2_slab_config();
        const auto plan = bloodengine::spark::w15b::be_l2_slab_plan(
            static_cast<uint32_t>(n_mk), H_out, l2_cfg);
        const size_t full_bytes = n_mk * ((static_cast<size_t>(H_out) + 3ULL) & ~3ULL) * sizeof(float);
        const size_t cap_bytes  = l2_cfg.clamped_window_bytes();
        size_t need_bytes = (full_bytes < cap_bytes) ? full_bytes : cap_bytes;
        if (plan.slab_bytes > need_bytes) need_bytes = plan.slab_bytes;
        if (need_bytes > 0ULL) {
            (void)moe3d_ensure_l2_slab(sc, (need_bytes + sizeof(float) - 1ULL) / sizeof(float));
        }
    }
}

/* Helper to allocate zero-sync Grouped TC Prefill scratch (idempotent, monotonic growth) */
inline void moe3d_ensure_prefill_scratch(
    Moe3DScratch& sc,
    uint32_t M, uint32_t E_loc, uint32_t top_k, uint32_t K_in, uint32_t I_loc,
    bool xg_per_slot, bool need_xu, bool xu_per_slot, bool need_act_rot, bool need_gu_f32,
    uint32_t H_out_det = 0u)
{
    const size_t n_mk = static_cast<size_t>(M) * top_k;
    const size_t max_tiles = (n_mk >> 6u) + ((E_loc < n_mk) ? static_cast<size_t>(E_loc) : n_mk) + 1ULL;
    if (max_tiles > sc.cap_pf_tiles) {
        if (sc.d_pf_tiles) cudaFree(sc.d_pf_tiles);
        cudaMalloc(&sc.d_pf_tiles, max_tiles * sizeof(Moe3DTileDesc));
        sc.cap_pf_tiles = max_tiles;
    }
    if (!sc.d_pf_counters) {
        cudaMalloc(&sc.d_pf_counters, (sc.pf_mixed_jangt ? 3u : 2u) * sizeof(uint32_t));
    }
    if (n_mk > sc.cap_pf_slots) {
        if (sc.d_pf_slot_tok)     cudaFree(sc.d_pf_slot_tok);
        if (sc.d_pf_slot_wt)      cudaFree(sc.d_pf_slot_wt);
        if (sc.d_pf_slot_le)      cudaFree(sc.d_pf_slot_le);
        if (sc.d_pf_pair_to_slot) cudaFree(sc.d_pf_pair_to_slot);
        cudaMalloc(&sc.d_pf_slot_tok,     n_mk * sizeof(int32_t));
        cudaMalloc(&sc.d_pf_slot_wt,      n_mk * sizeof(float));
        cudaMalloc(&sc.d_pf_slot_le,      n_mk * sizeof(uint16_t));
        cudaMalloc(&sc.d_pf_pair_to_slot, n_mk * sizeof(int32_t));
        sc.cap_pf_slots = n_mk;
    }
    if (H_out_det > 0u) {
        const size_t need_dn = n_mk * H_out_det;
        /* Cap deterministic down-slot buffer at 256 MiB (covers all M<=512 chunks across every frontier model) */
        if (need_dn > sc.cap_pf_down && need_dn * sizeof(float) <= (256ULL << 20)) {
            if (sc.d_pf_down_f32) { cudaFree(sc.d_pf_down_f32); sc.d_pf_down_f32 = nullptr; sc.cap_pf_down = 0u; }
            if (cudaMalloc(&sc.d_pf_down_f32, need_dn * sizeof(float)) == cudaSuccess) {
                sc.cap_pf_down = need_dn;
            } else {
                sc.d_pf_down_f32 = nullptr;
                sc.cap_pf_down   = 0u;
            }
        }
    }
    const size_t nr_g = xg_per_slot ? n_mk : static_cast<size_t>(M);
    const size_t need_xg = nr_g * K_in;
    if (need_xg > sc.cap_pf_xg) {
        if (sc.d_pf_x_bf16_g) cudaFree(sc.d_pf_x_bf16_g);
        cudaMalloc(&sc.d_pf_x_bf16_g, need_xg * sizeof(uint16_t));
        sc.cap_pf_xg = need_xg;
    }
    if (nr_g > sc.cap_pf_xsc_g) {
        if (sc.d_pf_x_scale_g) cudaFree(sc.d_pf_x_scale_g);
        cudaMalloc(&sc.d_pf_x_scale_g, nr_g * sizeof(float));
        sc.cap_pf_xsc_g = nr_g;
    }
    if (need_xu) {
        const size_t nr_u = xu_per_slot ? n_mk : static_cast<size_t>(M);
        const size_t need_xu_elems = nr_u * K_in;
        if (need_xu_elems > sc.cap_pf_xu) {
            if (sc.d_pf_x_bf16_u) cudaFree(sc.d_pf_x_bf16_u);
            cudaMalloc(&sc.d_pf_x_bf16_u, need_xu_elems * sizeof(uint16_t));
            sc.cap_pf_xu = need_xu_elems;
        }
        if (nr_u > sc.cap_pf_xsc_u) {
            if (sc.d_pf_x_scale_u) cudaFree(sc.d_pf_x_scale_u);
            cudaMalloc(&sc.d_pf_x_scale_u, nr_u * sizeof(float));
            sc.cap_pf_xsc_u = nr_u;
        }
    }
    const size_t need_act = n_mk * I_loc;
    if (need_act > sc.cap_pf_act) {
        if (sc.d_pf_act_bf16) cudaFree(sc.d_pf_act_bf16);
        cudaMalloc(&sc.d_pf_act_bf16, need_act * sizeof(uint16_t));
        sc.cap_pf_act = need_act;
    }
    if (need_act_rot) {
        if (need_act > sc.cap_pf_act_rot) {
            if (sc.d_pf_act_rot_bf16) cudaFree(sc.d_pf_act_rot_bf16);
            cudaMalloc(&sc.d_pf_act_rot_bf16, need_act * sizeof(uint16_t));
            sc.cap_pf_act_rot = need_act;
        }
        if (n_mk > sc.cap_pf_act_sc) {
            if (sc.d_pf_act_scale) cudaFree(sc.d_pf_act_scale);
            cudaMalloc(&sc.d_pf_act_scale, n_mk * sizeof(float));
            sc.cap_pf_act_sc = n_mk;
        }
    }
    if (need_gu_f32 && need_act > sc.cap_pf_gu_f32) {
        if (sc.d_pf_gate_f32) cudaFree(sc.d_pf_gate_f32);
        if (sc.d_pf_up_f32)   cudaFree(sc.d_pf_up_f32);
        cudaMalloc(&sc.d_pf_gate_f32, need_act * sizeof(float));
        cudaMalloc(&sc.d_pf_up_f32,   need_act * sizeof(float));
        sc.cap_pf_gu_f32 = need_act;
    }
}

inline void moe3d_free_extra_scratch(Moe3DScratch& sc) {
    if (sc.d_uniq)            { cudaFree(sc.d_uniq);            sc.d_uniq            = nullptr; }
    if (sc.d_n_uniq)          { cudaFree(sc.d_n_uniq);          sc.d_n_uniq          = nullptr; }
    if (sc.d_down_slots)      { cudaFree(sc.d_down_slots);      sc.d_down_slots      = nullptr; }
    if (sc.d_xq8)             { cudaFree(sc.d_xq8);             sc.d_xq8             = nullptr; }
    if (sc.d_xsc)             { cudaFree(sc.d_xsc);             sc.d_xsc             = nullptr; }
    if (sc.d_xsum32)          { cudaFree(sc.d_xsum32);          sc.d_xsum32          = nullptr; }
    if (sc.d_act_q8)          { cudaFree(sc.d_act_q8);          sc.d_act_q8          = nullptr; }
    if (sc.d_act_sc)          { cudaFree(sc.d_act_sc);          sc.d_act_sc          = nullptr; }
    if (sc.d_act_sum32)       { cudaFree(sc.d_act_sum32);       sc.d_act_sum32       = nullptr; }
    if (sc.d_pf_tiles)        { cudaFree(sc.d_pf_tiles);        sc.d_pf_tiles        = nullptr; }
    if (sc.d_pf_counters)     { cudaFree(sc.d_pf_counters);     sc.d_pf_counters     = nullptr; }
    if (sc.d_pf_slot_tok)     { cudaFree(sc.d_pf_slot_tok);     sc.d_pf_slot_tok     = nullptr; }
    if (sc.d_pf_slot_wt)      { cudaFree(sc.d_pf_slot_wt);      sc.d_pf_slot_wt      = nullptr; }
    if (sc.d_pf_slot_le)      { cudaFree(sc.d_pf_slot_le);      sc.d_pf_slot_le      = nullptr; }
    if (sc.d_pf_pair_to_slot) { cudaFree(sc.d_pf_pair_to_slot); sc.d_pf_pair_to_slot = nullptr; }
    if (sc.d_pf_down_f32)     { cudaFree(sc.d_pf_down_f32);     sc.d_pf_down_f32     = nullptr; }
    if (sc.d_pf_x_bf16_g)     { cudaFree(sc.d_pf_x_bf16_g);     sc.d_pf_x_bf16_g     = nullptr; }
    if (sc.d_pf_x_bf16_u)     { cudaFree(sc.d_pf_x_bf16_u);     sc.d_pf_x_bf16_u     = nullptr; }
    if (sc.d_pf_act_bf16)     { cudaFree(sc.d_pf_act_bf16);     sc.d_pf_act_bf16     = nullptr; }
    if (sc.d_pf_act_rot_bf16) { cudaFree(sc.d_pf_act_rot_bf16); sc.d_pf_act_rot_bf16 = nullptr; }
    if (sc.d_pf_gate_f32)     { cudaFree(sc.d_pf_gate_f32);     sc.d_pf_gate_f32     = nullptr; }
    if (sc.d_pf_up_f32)       { cudaFree(sc.d_pf_up_f32);       sc.d_pf_up_f32       = nullptr; }
    if (sc.d_pf_x_scale_g)    { cudaFree(sc.d_pf_x_scale_g);    sc.d_pf_x_scale_g    = nullptr; }
    if (sc.d_pf_x_scale_u)    { cudaFree(sc.d_pf_x_scale_u);    sc.d_pf_x_scale_u    = nullptr; }
    if (sc.d_pf_act_scale)    { cudaFree(sc.d_pf_act_scale);    sc.d_pf_act_scale    = nullptr; }
    if (sc.d_l2_slab)         { cudaFree(sc.d_l2_slab);         sc.d_l2_slab         = nullptr; }
    sc.cap_uniq = sc.cap_down_slots = sc.cap_xq8 = sc.cap_act_q8 = 0u;
    sc.cap_pf_tiles = sc.cap_pf_slots = sc.cap_pf_down = sc.cap_pf_xg = sc.cap_pf_xu = 0u;
    sc.cap_pf_act = sc.cap_pf_act_rot = sc.cap_pf_gu_f32 = 0u;
    sc.cap_pf_xsc_g = sc.cap_pf_xsc_u = sc.cap_pf_act_sc = 0u;
    sc.cap_l2_slab = 0u;
}

/* ============================================================================
 * 2. Low-Level Streaming Load, PTX, Scalar Math & Decode Primitives
 * ============================================================================ */

static __device__ __forceinline__ uint64_t load_u64_l1_noalloc(const uint64_t* base, size_t idx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint64_t out;
    asm("ld.global.nc.L1::no_allocate.u64 %0, [%1];"
        : "=l"(out) : "l"(base + idx));
    return out;
#else
    return __ldg(base + idx);
#endif
}

static __device__ __forceinline__ void moe3d_st_u4_cs(uint4* dst, uint4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
#else
    *dst = v;
#endif
}

/* BOS-safe UE4M3x2 scale unpack directly to IEEE float2 (masks 0x7F NaN to 0; zero __half2 arithmetic). */
static __device__ __forceinline__ float2 moe3d_ue4m3x2_to_f32x2(uint16_t s2) {
    uint32_t b0 = s2 & 0x7Fu; if (b0 == 0x7Fu) b0 = 0u;
    uint32_t b1 = (s2 >> 8u) & 0x7Fu; if (b1 == 0x7Fu) b1 = 0u;
    const uint16_t clean = static_cast<uint16_t>(b0 | (b1 << 8u));
    return fp8_e4m3x2_to_f32x2(clean);
}

/* BOS-safe NVFP4 E2M1x8 * float scale -> BF16x8 (uint4): unpacks bare E2M1 ([-6,+6]) to FP32,
 * multiplies in IEEE FP32, and packs directly to __nv_bfloat162 (+-3.38e38, zero __half2/__hmul2!). */
static __device__ __forceinline__ uint4 moe3d_e2m1x8_scaled_to_bf16x8(uint32_t word, float sc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t h0, h1, h2, h3;
    asm("{ .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3; }\n"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
        : "r"(word));
    auto cvt_scale = [&](uint32_t pk) -> uint32_t {
        __half a, b;
        const uint16_t lo = static_cast<uint16_t>(pk & 0xFFFFu);
        const uint16_t hi = static_cast<uint16_t>(pk >> 16u);
        memcpy(&a, &lo, sizeof(uint16_t));
        memcpy(&b, &hi, sizeof(uint16_t));
        return pack_bf16x2_u32(__half2float(a) * sc, __half2float(b) * sc);
    };
    h0 = cvt_scale(h0);
    h1 = cvt_scale(h1);
    h2 = cvt_scale(h2);
    h3 = cvt_scale(h3);
    return make_uint4(h0, h1, h2, h3);
#else
    auto db = [&](uint32_t bv) -> uint32_t {
        return pack_bf16x2_u32(
            decode_e2m1_f32(bv & 0x0Fu) * sc,
            decode_e2m1_f32((bv >> 4u) & 0x0Fu) * sc);
    };
    return make_uint4(
        db(word & 0xFFu), db((word >> 8u) & 0xFFu),
        db((word >> 16u) & 0xFFu), db((word >> 24u) & 0xFFu));
#endif
}

static __device__ __forceinline__ float4 moe3d_e4m3x4_to_f4(uint32_t word) {
    const float2 f0 = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(word & 0xFFFFu));
    const float2 f1 = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(word >> 16u));
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

static __device__ __forceinline__ int moe3d_dp4a_u8s8(uint32_t u, int32_t s, int32_t acc) {
    int out;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(u), "r"(s), "r"(acc));
    return out;
}

static __device__ __forceinline__ void moe3d_ldmatrix_x4(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, const void* smem_ptr)
{
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
        : "r"(smem_addr));
}

static __device__ __forceinline__ void moe3d_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
}

static __device__ __forceinline__ float moe3d_hw16_reduce_sum(float v) {
    const unsigned mask = ((threadIdx.x & 16u) != 0u) ? 0xFFFF0000u : 0x0000FFFFu;
    v += __shfl_xor_sync(mask, v, 8);
    v += __shfl_xor_sync(mask, v, 4);
    v += __shfl_xor_sync(mask, v, 2);
    v += __shfl_xor_sync(mask, v, 1);
    return v;
}

static __device__ __forceinline__ float moe3d_softplus_f32(float x) {
    return (x > 0.0f) ? (x + log1pf(expf(-x))) : log1pf(expf(x));
}

static __device__ __forceinline__ float moe3d_ue4m3_to_f32(uint8_t raw) {
    const uint8_t u = raw & 0x7Fu;
    return (u == 0x7Fu) ? 0.0f : fp8_e4m3_to_f32(u);
}

static __device__ __forceinline__ float moe3d_jangh2_2b(uint32_t q) {
    const float mag = (((q ^ (q >> 1u)) & 1u) != 0u) ? 0.45283125f : 1.51044375f;
    return ((q & 2u) != 0u) ? mag : -mag;
}

static __device__ __forceinline__ float moe3d_apply_act(
    float g, float u, uint32_t act_kind, float clamp_limit)
{
    if (act_kind == ACT_SWIGLU) {
        return silu_f32(g) * u;
    }
    if (act_kind == ACT_GEGLU) {
        return gelu_tanh_f32(g) * u;
    }
    if (act_kind == ACT_PRESILU_CLAMP10) {
        if (clamp_limit > 0.0f) {
            g = fminf(g, clamp_limit);
            u = fminf(fmaxf(u, -clamp_limit), clamp_limit);
        }
        return silu_f32(g) * u;
    }
    /* ACT_POSTSILU_CLAMP10 (Ling-3.3 L64..71) */
    float s = silu_f32(g);
    if (clamp_limit > 0.0f) {
        s = fminf(s, clamp_limit);
        u = fminf(fmaxf(u, -clamp_limit), clamp_limit);
    }
    return s * u;
}

static __device__ __forceinline__ float moe3d_apply_act(
    float g, float u, uint32_t /*act_kind*/, Moe3DSitu situ)
{
    const float inv_linear = situ.linear_beta > 0.0f ? 1.0f / situ.linear_beta : 0.0f;
    return bloodengine::spark::kimi31::k31_situ_f32(
        g, u, situ.beta, 1.0f / situ.beta, situ.linear_beta, inv_linear);
}

static __device__ __forceinline__ void moe3d_store_bf16x4(
    __nv_bfloat16* __restrict__ dst_row, uint32_t base, uint32_t K,
    float v0, float v1, float v2, float v3)
{
    if (base + 4u <= K && ((reinterpret_cast<uintptr_t>(dst_row + base) & 7ULL) == 0ULL)) {
        const uint32_t u0 = pack_bf16x2_u32(v0, v1);
        const uint32_t u1 = pack_bf16x2_u32(v2, v3);
        *reinterpret_cast<uint2*>(dst_row + base) = make_uint2(u0, u1);
    } else {
        if (base + 0u < K) dst_row[base + 0u] = __float2bfloat16_rn(v0);
        if (base + 1u < K) dst_row[base + 1u] = __float2bfloat16_rn(v1);
        if (base + 2u < K) dst_row[base + 2u] = __float2bfloat16_rn(v2);
        if (base + 3u < K) dst_row[base + 3u] = __float2bfloat16_rn(v3);
    }
}

static __device__ __forceinline__ void moe3d_jangt_decode_pair(
    const uint32_t* __restrict__ wr, uint32_t W, uint32_t t,
    const BeJangtParams& jp, float& w0, float& w1)
{
    const uint32_t off = t * jp.b2 - ((jp.b2 & 1u) * (t & 1u));
    const uint32_t wi  = off >> 5u;
    const uint32_t sh  = off & 31u;
    uint32_t st = load_u32_l1_noalloc(wr, wi) >> sh;
    if (sh > 20u && (wi + 1u) < W) {
        st |= load_u32_l1_noalloc(wr, wi + 1u) << (32u - sh);
    }
    const uint32_t pk = (((st & 0xFFFu) * jp.mul) & 0x8FFF8FFFu) | 0x30003000u;
    const uint16_t lo = static_cast<uint16_t>(pk & 0xFFFFu);
    const uint16_t hi = static_cast<uint16_t>(pk >> 16u);
    __half h0, h1;
    memcpy(&h0, &lo, sizeof(uint16_t));
    memcpy(&h1, &hi, sizeof(uint16_t));
    w0 = (__half2float(h0) - jp.mu0) * jp.inv_sd0;
    w1 = (__half2float(h1) - jp.mu1) * jp.inv_sd1;
}

static __device__ __forceinline__ void moe3d_jangt_decode_state12(
    uint32_t st12, uint32_t mul, float mu0, float mu1, float inv_sd0, float inv_sd1,
    float& w0, float& w1)
{
    const uint32_t pk = (((st12 & 0xFFFu) * mul) & 0x8FFF8FFFu) | 0x30003000u;
    const uint16_t lo = static_cast<uint16_t>(pk & 0xFFFFu);
    const uint16_t hi = static_cast<uint16_t>(pk >> 16u);
    __half h0, h1;
    memcpy(&h0, &lo, sizeof(uint16_t));
    memcpy(&h1, &hi, sizeof(uint16_t));
    w0 = (__half2float(h0) - mu0) * inv_sd0;
    w1 = (__half2float(h1) - mu1) * inv_sd1;
}

static __device__ __forceinline__ int4 moe3d_i4_to_eo(int4 v) {
    int4 eo;
    eo.x = static_cast<int32_t>(__byte_perm(static_cast<uint32_t>(v.x), static_cast<uint32_t>(v.y), 0x6420u));
    eo.y = static_cast<int32_t>(__byte_perm(static_cast<uint32_t>(v.x), static_cast<uint32_t>(v.y), 0x7531u));
    eo.z = static_cast<int32_t>(__byte_perm(static_cast<uint32_t>(v.z), static_cast<uint32_t>(v.w), 0x6420u));
    eo.w = static_cast<int32_t>(__byte_perm(static_cast<uint32_t>(v.z), static_cast<uint32_t>(v.w), 0x7531u));
    return eo;
}

static __device__ __forceinline__ uint32_t moe3d_unpack4_6b_u32(uint32_t v24) {
    return (v24 & 0x3Fu)
         | ((v24 & 0xFC0u) << 2u)
         | ((v24 & 0x3F000u) << 4u)
         | ((v24 & 0xFC0000u) << 6u);
}

/* ============================================================================
 * 3. Zero-Spill Multi-Token Scalar Register Accumulators & SMEM-Staged Dot Primitives
 *    (Strict Law-7 0-ULP invariance across C in {1, 2, 4, 8} — ZERO local arrays!)
 * ============================================================================ */

template <int C>
struct Moe3DAcc {
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    float v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
};

template <int C>
struct Moe3DXOff {
    uint32_t o0 = 0u, o1 = 0u, o2 = 0u, o3 = 0u;
    uint32_t o4 = 0u, o5 = 0u, o6 = 0u, o7 = 0u;
};

#define MOE3D_APPLY_C(C_VAL, FN) \
    do { \
        if constexpr ((C_VAL) > 0) { FN(0, v0, o0); } \
        if constexpr ((C_VAL) > 1) { FN(1, v1, o1); } \
        if constexpr ((C_VAL) > 2) { FN(2, v2, o2); } \
        if constexpr ((C_VAL) > 3) { FN(3, v3, o3); } \
        if constexpr ((C_VAL) > 4) { FN(4, v4, o4); } \
        if constexpr ((C_VAL) > 5) { FN(5, v5, o5); } \
        if constexpr ((C_VAL) > 6) { FN(6, v6, o6); } \
        if constexpr ((C_VAL) > 7) { FN(7, v7, o7); } \
    } while (0)

#define MOE3D_APPLY_C_SPLIT(C_VAL, ACC_VAR, FN) \
    do { \
        if constexpr ((C_VAL) > 0) { FN(0, v0, o0); } \
        if constexpr ((C_VAL) > 1) { FN(1, v1, o1); } \
        if constexpr ((C_VAL) > 2) { FN(2, v2, o2); } \
        if constexpr ((C_VAL) > 3) { FN(3, v3, o3); } \
        if constexpr ((C_VAL) > 4) { \
            asm volatile("" : "+f"((ACC_VAR).v0), "+f"((ACC_VAR).v1), "+f"((ACC_VAR).v2), "+f"((ACC_VAR).v3)); \
            FN(4, v4, o4); \
        } \
        if constexpr ((C_VAL) > 5) { FN(5, v5, o5); } \
        if constexpr ((C_VAL) > 6) { FN(6, v6, o6); } \
        if constexpr ((C_VAL) > 7) { FN(7, v7, o7); } \
    } while (0)

template <int C>
static __device__ __forceinline__ Moe3DXOff<C> moe3d_build_xoff(
    const uint16_t* s_slots, uint32_t s0, uint32_t cnt, uint32_t top_k, uint32_t stride_elems, bool per_slot)
{
    Moe3DXOff<C> out{};
    auto get_off = [&](uint32_t j) -> uint32_t {
        const uint32_t idx = (s0 + j < cnt) ? (s0 + j) : s0;
        const uint32_t ms  = s_slots[idx];
        const uint32_t row = per_slot ? ms : (ms / top_k);
        return row * stride_elems;
    };
    if constexpr (C > 0) out.o0 = get_off(0u);
    if constexpr (C > 1) out.o1 = get_off(1u);
    if constexpr (C > 2) out.o2 = get_off(2u);
    if constexpr (C > 3) out.o3 = get_off(3u);
    if constexpr (C > 4) out.o4 = get_off(4u);
    if constexpr (C > 5) out.o5 = get_off(5u);
    if constexpr (C > 6) out.o6 = get_off(6u);
    if constexpr (C > 7) out.o7 = get_off(7u);
    return out;
}

template <int C>
static __device__ __forceinline__ void moe3d_save_gv_c(float* gv_smem, const Moe3DAcc<C>& gv) {
    if constexpr (C > 0) gv_smem[0] = gv.v0;
    if constexpr (C > 1) gv_smem[1] = gv.v1;
    if constexpr (C > 2) gv_smem[2] = gv.v2;
    if constexpr (C > 3) gv_smem[3] = gv.v3;
    if constexpr (C > 4) gv_smem[4] = gv.v4;
    if constexpr (C > 5) gv_smem[5] = gv.v5;
    if constexpr (C > 6) gv_smem[6] = gv.v6;
    if constexpr (C > 7) gv_smem[7] = gv.v7;
}

template <int C, class ActParams>
static __device__ __forceinline__ void moe3d_store_gu_act_c(
    float* __restrict__ act_out, const uint16_t* s_slots, uint32_t s0, uint32_t cnt,
    uint32_t N, uint32_t row, const float* gv_smem, const Moe3DAcc<C>& uv,
    uint32_t act_kind, ActParams act_params)
{
    #define ST_GU(IDX, VFIELD, OFIELD) \
        if (s0 + (IDX) < cnt) { \
            const uint32_t ms = s_slots[s0 + (IDX)]; \
            act_out[static_cast<size_t>(ms) * N + row] = moe3d_apply_act(gv_smem[(IDX)], uv.VFIELD, act_kind, act_params); \
        }
    MOE3D_APPLY_C(C, ST_GU);
    #undef ST_GU
}

template <int C>
static __device__ __forceinline__ void moe3d_store_slots_c(
    float* __restrict__ dst_out, const uint16_t* s_slots, uint32_t s0, uint32_t cnt,
    uint32_t N, uint32_t row, const Moe3DAcc<C>& val)
{
    #define ST_SL(IDX, VFIELD, OFIELD) \
        if (s0 + (IDX) < cnt) { \
            const uint32_t ms = s_slots[s0 + (IDX)]; \
            dst_out[static_cast<size_t>(ms) * N + row] = val.VFIELD; \
        }
    MOE3D_APPLY_C(C, ST_SL);
    #undef ST_SL
}

/* Bank-conflict-free SMEM FP32 tile loaders for Cooperative M=1..16 (256 threads/CTA):
 *   NVFP4 : 16 lanes x 32 floats -> s_x[8][16][36] (stride 36 floats = 4-bank mod 32 -> 0 LDS.128 conflicts!)
 *   JANGT : 32 lanes x  8 floats -> s_x[8][32][12] (stride 12 floats -> 0 LDS.128 conflicts!)
 *   JANGH2: 32 lanes x 16 floats -> s_x[8][32][20] (stride 20 floats -> 0 LDS.128 conflicts!) */
template <int C, uint32_t LANES, uint32_t ELEMS_PER_LANE, uint32_t STRIDE_F>
static __device__ __forceinline__ void moe3d_coop_load_sx_f32(
    float (&s_x)[8][LANES][STRIDE_F],
    const float* __restrict__ x_base,
    const uint16_t* s_slots, uint32_t s0, uint32_t cnt, uint32_t top_k,
    uint32_t K, uint32_t k0, bool per_slot, uint32_t tid)
{
    constexpr uint32_t BK      = LANES * ELEMS_PER_LANE;
    constexpr uint32_t F4_PER  = ELEMS_PER_LANE / 4u;
    constexpr uint32_t BK_F4   = BK / 4u;
    const uint32_t active_c    = (cnt - s0 < static_cast<uint32_t>(C)) ? (cnt - s0) : static_cast<uint32_t>(C);
    const bool aligned_x       = ((K & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(x_base) & 15ULL) == 0ULL);
    const uint32_t total_f4    = active_c * BK_F4;

    for (uint32_t i = tid; i < total_f4; i += 256u) {
        const uint32_t j    = i / BK_F4;
        const uint32_t f4i  = i - j * BK_F4;
        const uint32_t ln   = f4i / F4_PER;
        const uint32_t sub  = f4i - ln * F4_PER;
        const uint32_t c_gl = k0 + f4i * 4u;
        const uint32_t ms   = s_slots[s0 + j];
        const uint32_t row  = per_slot ? ms : (ms / top_k);
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (c_gl + 4u <= K && aligned_x) {
            v = *reinterpret_cast<const float4*>(x_base + static_cast<size_t>(row) * K + c_gl);
        } else if (c_gl < K) {
            const float* src = x_base + static_cast<size_t>(row) * K + c_gl;
            v.x = src[0];
            if (c_gl + 1u < K) v.y = src[1];
            if (c_gl + 2u < K) v.z = src[2];
            if (c_gl + 3u < K) v.w = src[3];
        }
        *reinterpret_cast<float4*>(&s_x[j][ln][sub * 4u]) = v;
    }
}

/* 3a. SMEM-staged NVFP4 step over 1 BK=512 chunk (16 lanes x 32 weights, 0-ULP Law-7!) */
template <int C>
static __device__ __forceinline__ void moe3d_nvfp4_smem_step(
    const uint4* __restrict__ w4p, const uint16_t* __restrict__ sr16,
    uint32_t g2, uint32_t hw_lane,
    const float (&s_x)[8][16][36],
    const float (&s_e2m1)[16], const float (&s_ue4m3)[128],
    Moe3DAcc<C>& acc)
{
    const uint4    w4 = load_u4_l1_noalloc(w4p, g2);
    const uint16_t s2 = __ldg(&sr16[g2]);
    if constexpr (C == 1) {
        #pragma unroll
        for (uint32_t half = 0u; half < 2u; ++half) {
            const uint32_t w_lo = (half == 0u) ? w4.x : w4.z;
            const uint32_t w_hi = (half == 0u) ? w4.y : w4.w;
            const float    sc   = s_ue4m3[(half == 0u) ? (s2 & 0x7Fu) : ((s2 >> 8u) & 0x7Fu)];
            float dg = 0.0f;
            #pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) {
                const uint32_t word   = (q < 2u) ? w_lo : w_hi;
                const uint32_t nibs16 = ((q & 1u) == 0u) ? word : (word >> 16u);
                const float d0 = s_e2m1[(nibs16 >>  0u) & 0xFu];
                const float d1 = s_e2m1[(nibs16 >>  4u) & 0xFu];
                const float d2 = s_e2m1[(nibs16 >>  8u) & 0xFu];
                const float d3 = s_e2m1[(nibs16 >> 12u) & 0xFu];
                const float4 a = *reinterpret_cast<const float4*>(&s_x[0][hw_lane][half * 16u + q * 4u]);
                dg = fmaf(d0, a.x, dg);
                dg = fmaf(d1, a.y, dg);
                dg = fmaf(d2, a.z, dg);
                dg = fmaf(d3, a.w, dg);
            }
            acc.v0 = fmaf(dg, sc, acc.v0);
        }
    } else {
        #pragma unroll 1
        for (uint32_t half = 0u; half < 2u; ++half) {
            const uint32_t w_lo = (half == 0u) ? w4.x : w4.z;
            const uint32_t w_hi = (half == 0u) ? w4.y : w4.w;
            const float    sc   = s_ue4m3[(half == 0u) ? (s2 & 0x7Fu) : ((s2 >> 8u) & 0x7Fu)];
            Moe3DAcc<C> dg{};
            #pragma unroll 1
            for (uint32_t q = 0u; q < 4u; ++q) {
                const uint32_t word   = (q < 2u) ? w_lo : w_hi;
                const uint32_t nibs16 = ((q & 1u) == 0u) ? word : (word >> 16u);
                const float d0 = s_e2m1[(nibs16 >>  0u) & 0xFu];
                const float d1 = s_e2m1[(nibs16 >>  4u) & 0xFu];
                const float d2 = s_e2m1[(nibs16 >>  8u) & 0xFu];
                const float d3 = s_e2m1[(nibs16 >> 12u) & 0xFu];
                const uint32_t col = half * 16u + q * 4u;
                #define NVF_SMEM_FMA(IDX, VFIELD, OFIELD) \
                    { \
                        const float4 a = *reinterpret_cast<const float4*>(&s_x[(IDX)][hw_lane][col]); \
                        float r = dg.VFIELD; \
                        r = fmaf(d0, a.x, r); \
                        r = fmaf(d1, a.y, r); \
                        r = fmaf(d2, a.z, r); \
                        r = fmaf(d3, a.w, r); \
                        dg.VFIELD = r; \
                    }
                MOE3D_APPLY_C(C, NVF_SMEM_FMA);
                #undef NVF_SMEM_FMA
            }
            #define NVF_SMEM_FOLD(IDX, VFIELD, OFIELD) \
                acc.VFIELD = fmaf(dg.VFIELD, sc, acc.VFIELD);
            MOE3D_APPLY_C(C, NVF_SMEM_FOLD);
            #undef NVF_SMEM_FOLD
        }
    }
}

/* 3a-2. SMEM-staged OCP MXFP8 step over 1 BK=512 chunk (16 lanes x 32 weights = 1 MXFP8 group/lane, 0-ULP Law-7!) */
template <int C>
static __device__ __forceinline__ void moe3d_mxfp8_smem_step(
    const uint4* __restrict__ w4p, uint8_t scale_e,
    uint32_t g, uint32_t hw_lane,
    const float (&s_x)[8][16][36],
    Moe3DAcc<C>& acc)
{
    const uint4 w_lo = load_u4_l1_noalloc(w4p, static_cast<size_t>(g) * 2ULL + 0ULL);
    const uint4 w_hi = load_u4_l1_noalloc(w4p, static_cast<size_t>(g) * 2ULL + 1ULL);
    const float sc   = decode_ue8m0_f32(scale_e);
    if constexpr (C == 1) {
        float dg = 0.0f;
        #pragma unroll
        for (uint32_t q = 0u; q < 8u; ++q) {
            const uint32_t word = (q == 0u) ? w_lo.x : ((q == 1u) ? w_lo.y : ((q == 2u) ? w_lo.z : ((q == 3u) ? w_lo.w
                                : ((q == 4u) ? w_hi.x : ((q == 5u) ? w_hi.y : ((q == 6u) ? w_hi.z : w_hi.w))))));
            const float4 d = moe3d_e4m3x4_to_f4(word);
            const float4 a = *reinterpret_cast<const float4*>(&s_x[0][hw_lane][q * 4u]);
            dg = fmaf(d.x, a.x, dg);
            dg = fmaf(d.y, a.y, dg);
            dg = fmaf(d.z, a.z, dg);
            dg = fmaf(d.w, a.w, dg);
        }
        acc.v0 = fmaf(dg, sc, acc.v0);
    } else {
        Moe3DAcc<C> dg{};
        #pragma unroll 1
        for (uint32_t q = 0u; q < 8u; ++q) {
            const uint32_t word = (q == 0u) ? w_lo.x : ((q == 1u) ? w_lo.y : ((q == 2u) ? w_lo.z : ((q == 3u) ? w_lo.w
                                : ((q == 4u) ? w_hi.x : ((q == 5u) ? w_hi.y : ((q == 6u) ? w_hi.z : w_hi.w))))));
            const float4 d = moe3d_e4m3x4_to_f4(word);
            const uint32_t col = q * 4u;
            #define MX8_SMEM_FMA(IDX, VFIELD, OFIELD) \
                { \
                    const float4 a = *reinterpret_cast<const float4*>(&s_x[(IDX)][hw_lane][col]); \
                    float r = dg.VFIELD; \
                    r = fmaf(d.x, a.x, r); \
                    r = fmaf(d.y, a.y, r); \
                    r = fmaf(d.z, a.z, r); \
                    r = fmaf(d.w, a.w, r); \
                    dg.VFIELD = r; \
                }
            MOE3D_APPLY_C(C, MX8_SMEM_FMA);
            #undef MX8_SMEM_FMA
        }
        #define MX8_SMEM_FOLD(IDX, VFIELD, OFIELD) \
            acc.VFIELD = fmaf(dg.VFIELD, sc, acc.VFIELD);
        MOE3D_APPLY_C(C, MX8_SMEM_FOLD);
        #undef MX8_SMEM_FOLD
    }
}

/* 3b. Direct-L1 Zero-Barrier AFFINE DP4A Q8-g64 dot (16 lanes x 64 weights, C in {1,2,4,8}, 0 spills!)
 * Uses broadcast SMEM s_rows[16] instead of 24 live offset registers -> ZERO register spills! */
template <int C, int BITS>
static __device__ __forceinline__ Moe3DAcc<C> moe3d_dot_aff_q8_direct_multi(
    const Moe3DProj& p, size_t erow, uint32_t hw_lane,
    const int8_t* __restrict__ xq8_base,
    const float*  __restrict__ xsc_base,
    const float*  __restrict__ xsm_base,
    const uint16_t* s_rows, uint32_t s0, uint32_t cnt)
{
    static_assert(BITS == 4 || BITS == 6 || BITS == 8, "BITS must be 4, 6, or 8");
    const uint32_t W    = p.eff_wpr();
    const uint32_t gs   = p.gs;
    const uint32_t gpr  = p.K / gs;
    const uint32_t ng64 = p.K >> 6u;
    const bool is_gs32  = (gs == 32u);
    const uint32_t gsh  = (gs == 32u) ? 5u : ((gs == 64u) ? 6u : 7u);
    const uint4*   w4p  = reinterpret_cast<const uint4*>(reinterpret_cast<const uint32_t*>(p.d_w) + erow * W);
    const __nv_bfloat16* sr = reinterpret_cast<const __nv_bfloat16*>(p.d_s) + erow * gpr;
    const __nv_bfloat16* br = p.d_b ? (reinterpret_cast<const __nv_bfloat16*>(p.d_b) + erow * gpr) : nullptr;
    Moe3DAcc<C> acc{};

    #pragma unroll 1
    for (uint32_t g = hw_lane; g < ng64; g += 16u) {
        const uint32_t g0 = (g << 6u) >> gsh;
        const uint32_t g1 = ((g << 6u) + 32u) >> gsh;
        const float sc0 = __bfloat162float(__ldg(&sr[g0]));
        const float bi0 = br ? __bfloat162float(__ldg(&br[g0])) : 0.0f;
        const float sc1 = is_gs32 ? __bfloat162float(__ldg(&sr[g1])) : sc0;
        const float bi1 = is_gs32 ? (br ? __bfloat162float(__ldg(&br[g1])) : 0.0f) : bi0;

        if constexpr (BITS == 4) {
            const uint4 w0 = load_u4_l1_noalloc(w4p, static_cast<size_t>(g) * 2u + 0u);
            const uint4 w1 = load_u4_l1_noalloc(w4p, static_cast<size_t>(g) * 2u + 1u);
            #define AFF4_DL(IDX, VFIELD, OFIELD) \
                { \
                    const uint32_t rw = s_rows[(s0 + (IDX) < cnt) ? (s0 + (IDX)) : s0]; \
                    const int4* x4 = reinterpret_cast<const int4*>(xq8_base + static_cast<size_t>(rw) * p.K) + static_cast<size_t>(g) * 4u; \
                    int d0 = 0, d1 = 0; \
                    { \
                        const int4 q0 = moe3d_i4_to_eo(x4[0]); \
                        d0 = __dp4a(static_cast<int>(w0.x & 0x0F0F0F0Fu), q0.x, d0); \
                        d0 = __dp4a(static_cast<int>((w0.x >> 4u) & 0x0F0F0F0Fu), q0.y, d0); \
                        d0 = __dp4a(static_cast<int>(w0.y & 0x0F0F0F0Fu), q0.z, d0); \
                        d0 = __dp4a(static_cast<int>((w0.y >> 4u) & 0x0F0F0F0Fu), q0.w, d0); \
                        const int4 q1 = moe3d_i4_to_eo(x4[1]); \
                        d0 = __dp4a(static_cast<int>(w0.z & 0x0F0F0F0Fu), q1.x, d0); \
                        d0 = __dp4a(static_cast<int>((w0.z >> 4u) & 0x0F0F0F0Fu), q1.y, d0); \
                        d0 = __dp4a(static_cast<int>(w0.w & 0x0F0F0F0Fu), q1.z, d0); \
                        d0 = __dp4a(static_cast<int>((w0.w >> 4u) & 0x0F0F0F0Fu), q1.w, d0); \
                    } \
                    { \
                        const int4 q2 = moe3d_i4_to_eo(x4[2]); \
                        d1 = __dp4a(static_cast<int>(w1.x & 0x0F0F0F0Fu), q2.x, d1); \
                        d1 = __dp4a(static_cast<int>((w1.x >> 4u) & 0x0F0F0F0Fu), q2.y, d1); \
                        d1 = __dp4a(static_cast<int>(w1.y & 0x0F0F0F0Fu), q2.z, d1); \
                        d1 = __dp4a(static_cast<int>((w1.y >> 4u) & 0x0F0F0F0Fu), q2.w, d1); \
                        const int4 q3 = moe3d_i4_to_eo(x4[3]); \
                        d1 = __dp4a(static_cast<int>(w1.z & 0x0F0F0F0Fu), q3.x, d1); \
                        d1 = __dp4a(static_cast<int>((w1.z >> 4u) & 0x0F0F0F0Fu), q3.y, d1); \
                        d1 = __dp4a(static_cast<int>(w1.w & 0x0F0F0F0Fu), q3.z, d1); \
                        d1 = __dp4a(static_cast<int>((w1.w >> 4u) & 0x0F0F0F0Fu), q3.w, d1); \
                    } \
                    const float xsc = xsc_base[rw * ng64 + g]; \
                    const float sm0 = xsm_base[rw * (ng64 * 2u) + g * 2u + 0u]; \
                    const float sm1 = xsm_base[rw * (ng64 * 2u) + g * 2u + 1u]; \
                    float r = acc.VFIELD; \
                    if (is_gs32) { \
                        r = fmaf(static_cast<float>(d0) * xsc, sc0, fmaf(sm0, bi0, r)); \
                        r = fmaf(static_cast<float>(d1) * xsc, sc1, fmaf(sm1, bi1, r)); \
                    } else { \
                        r = fmaf(static_cast<float>(d0 + d1) * xsc, sc0, fmaf(sm0 + sm1, bi0, r)); \
                    } \
                    acc.VFIELD = r; \
                }
            MOE3D_APPLY_C(C, AFF4_DL);
            #undef AFF4_DL
        } else if constexpr (BITS == 8) {
            const uint4 w0 = load_u4_l1_noalloc(w4p, static_cast<size_t>(g) * 4u + 0u);
            const uint4 w1 = load_u4_l1_noalloc(w4p, static_cast<size_t>(g) * 4u + 1u);
            const uint4 w2 = load_u4_l1_noalloc(w4p, static_cast<size_t>(g) * 4u + 2u);
            const uint4 w3 = load_u4_l1_noalloc(w4p, static_cast<size_t>(g) * 4u + 3u);
            #define AFF8_DL(IDX, VFIELD, OFIELD) \
                { \
                    const uint32_t rw = s_rows[(s0 + (IDX) < cnt) ? (s0 + (IDX)) : s0]; \
                    const int4* x4 = reinterpret_cast<const int4*>(xq8_base + static_cast<size_t>(rw) * p.K) + static_cast<size_t>(g) * 4u; \
                    int d0 = 0, d1 = 0; \
                    { \
                        const int4 q0 = x4[0], q1 = x4[1]; \
                        d0 = moe3d_dp4a_u8s8(w0.x, q0.x, d0); d0 = moe3d_dp4a_u8s8(w0.y, q0.y, d0); \
                        d0 = moe3d_dp4a_u8s8(w0.z, q0.z, d0); d0 = moe3d_dp4a_u8s8(w0.w, q0.w, d0); \
                        d0 = moe3d_dp4a_u8s8(w1.x, q1.x, d0); d0 = moe3d_dp4a_u8s8(w1.y, q1.y, d0); \
                        d0 = moe3d_dp4a_u8s8(w1.z, q1.z, d0); d0 = moe3d_dp4a_u8s8(w1.w, q1.w, d0); \
                    } \
                    { \
                        const int4 q2 = x4[2], q3 = x4[3]; \
                        d1 = moe3d_dp4a_u8s8(w2.x, q2.x, d1); d1 = moe3d_dp4a_u8s8(w2.y, q2.y, d1); \
                        d1 = moe3d_dp4a_u8s8(w2.z, q2.z, d1); d1 = moe3d_dp4a_u8s8(w2.w, q2.w, d1); \
                        d1 = moe3d_dp4a_u8s8(w3.x, q3.x, d1); d1 = moe3d_dp4a_u8s8(w3.y, q3.y, d1); \
                        d1 = moe3d_dp4a_u8s8(w3.z, q3.z, d1); d1 = moe3d_dp4a_u8s8(w3.w, q3.w, d1); \
                    } \
                    const float xsc = xsc_base[rw * ng64 + g]; \
                    const float sm0 = xsm_base[rw * (ng64 * 2u) + g * 2u + 0u]; \
                    const float sm1 = xsm_base[rw * (ng64 * 2u) + g * 2u + 1u]; \
                    float r = acc.VFIELD; \
                    if (is_gs32) { \
                        r = fmaf(static_cast<float>(d0) * xsc, sc0, fmaf(sm0, bi0, r)); \
                        r = fmaf(static_cast<float>(d1) * xsc, sc1, fmaf(sm1, bi1, r)); \
                    } else { \
                        r = fmaf(static_cast<float>(d0 + d1) * xsc, sc0, fmaf(sm0 + sm1, bi0, r)); \
                    } \
                    acc.VFIELD = r; \
                }
            MOE3D_APPLY_C_SPLIT(C, acc, AFF8_DL);
            #undef AFF8_DL
        } else {
            const uint4 v0 = load_u4_l1_noalloc(w4p, static_cast<size_t>(g) * 3u + 0u);
            const uint4 v1 = load_u4_l1_noalloc(w4p, static_cast<size_t>(g) * 3u + 1u);
            const uint4 v2 = load_u4_l1_noalloc(w4p, static_cast<size_t>(g) * 3u + 2u);
            auto eval_16 = [&](uint32_t a, uint32_t b, uint32_t c, int4 q, int d) -> int {
                d = __dp4a(static_cast<int>(moe3d_unpack4_6b_u32(a)),                      q.x, d);
                d = __dp4a(static_cast<int>(moe3d_unpack4_6b_u32((a >> 24u) | (b << 8u))), q.y, d);
                d = __dp4a(static_cast<int>(moe3d_unpack4_6b_u32((b >> 16u) | (c << 16u))), q.z, d);
                d = __dp4a(static_cast<int>(moe3d_unpack4_6b_u32(c >> 8u)),               q.w, d);
                return d;
            };
            #define AFF6_DL(IDX, VFIELD, OFIELD) \
                { \
                    const uint32_t rw = s_rows[(s0 + (IDX) < cnt) ? (s0 + (IDX)) : s0]; \
                    const int4* x4 = reinterpret_cast<const int4*>(xq8_base + static_cast<size_t>(rw) * p.K) + static_cast<size_t>(g) * 4u; \
                    int d0 = eval_16(v0.x, v0.y, v0.z, x4[0], 0); \
                    d0     = eval_16(v0.w, v1.x, v1.y, x4[1], d0); \
                    int d1 = eval_16(v1.z, v1.w, v2.x, x4[2], 0); \
                    d1     = eval_16(v2.y, v2.z, v2.w, x4[3], d1); \
                    const float xsc = xsc_base[rw * ng64 + g]; \
                    const float sm0 = xsm_base[rw * (ng64 * 2u) + g * 2u + 0u]; \
                    const float sm1 = xsm_base[rw * (ng64 * 2u) + g * 2u + 1u]; \
                    float r = acc.VFIELD; \
                    if (is_gs32) { \
                        r = fmaf(static_cast<float>(d0) * xsc, sc0, fmaf(sm0, bi0, r)); \
                        r = fmaf(static_cast<float>(d1) * xsc, sc1, fmaf(sm1, bi1, r)); \
                    } else { \
                        r = fmaf(static_cast<float>(d0 + d1) * xsc, sc0, fmaf(sm0 + sm1, bi0, r)); \
                    } \
                    acc.VFIELD = r; \
                }
            MOE3D_APPLY_C(C, AFF6_DL);
            #undef AFF6_DL
        }
    }

    Moe3DAcc<C> res{};
    #define AFFQ_DL_RED(IDX, VFIELD, OFIELD) \
        res.VFIELD = moe3d_hw16_reduce_sum(acc.VFIELD);
    MOE3D_APPLY_C(C, AFFQ_DL_RED);
    #undef AFFQ_DL_RED
    return res;
}

/* 3c. Direct-L1 Zero-Barrier JANGT dot (32 lanes x 8 weights/iter, C in {1,2,4,8}, 0 spills, 0-ULP Law-7!) */
template <int C>
static __device__ __forceinline__ Moe3DAcc<C> moe3d_dot_jangt_direct_multi(
    const Moe3DProj& p, uint32_t local_e, size_t erow, uint32_t lane,
    const float* __restrict__ x_orig,
    const float* __restrict__ x_rot,
    const uint16_t* s_orig_rows, const uint16_t* s_rot_rows, uint32_t s0, uint32_t cnt)
{
    const uint32_t W   = p.eff_wpr();
    const uint32_t* wr = reinterpret_cast<const uint32_t*>(p.d_w) + erow * W;
    const float sc     = __ldg(&reinterpret_cast<const float*>(p.d_s)[erow]);
    const uint32_t b2  = p.jp.b2;
    const uint32_t mul = p.jp.mul;
    const float mu0 = p.jp.mu0, mu1 = p.jp.mu1, inv0 = p.jp.inv_sd0, inv1 = p.jp.inv_sd1;
    const uint32_t n_ch = p.K >> 3u;
    Moe3DAcc<C> acc{};

    #pragma unroll 1
    for (uint32_t ch = lane; ch < n_ch; ch += 32u) {
        const uint32_t off0 = (ch << 2u) * b2;
        const uint32_t wi   = off0 >> 5u;
        const uint32_t sh   = off0 & 31u;
        const uint32_t wl   = load_u32_l1_noalloc(wr, wi);
        const uint32_t wh   = (wi + 1u < W) ? load_u32_l1_noalloc(wr, wi + 1u) : 0u;
        const uint32_t bw   = __funnelshift_r(wl, wh, sh);
        const size_t   b4   = static_cast<size_t>(ch) << 1u;
        float w0, w1, w2, w3;
        moe3d_jangt_decode_state12(bw,                     mul, mu0, mu1, inv0, inv1, w0, w1);
        moe3d_jangt_decode_state12(bw >> (b2 & ~1u),       mul, mu0, mu1, inv0, inv1, w2, w3);
        #define JT_DL_A(IDX, VFIELD, OFIELD) \
            { \
                const uint32_t rw = s_rot_rows[(s0 + (IDX) < cnt) ? (s0 + (IDX)) : s0]; \
                const float4 a0 = reinterpret_cast<const float4*>(x_rot + static_cast<size_t>(rw) * p.K)[b4 + 0u]; \
                acc.VFIELD = fmaf(w2, a0.z, fmaf(w3, a0.w, fmaf(w0, a0.x, fmaf(w1, a0.y, acc.VFIELD)))); \
            }
        MOE3D_APPLY_C_SPLIT(C, acc, JT_DL_A);
        #undef JT_DL_A
        moe3d_jangt_decode_state12(bw >> (2u * b2),              mul, mu0, mu1, inv0, inv1, w0, w1);
        moe3d_jangt_decode_state12(bw >> (3u * b2 - (b2 & 1u)),  mul, mu0, mu1, inv0, inv1, w2, w3);
        #define JT_DL_B(IDX, VFIELD, OFIELD) \
            { \
                const uint32_t rw = s_rot_rows[(s0 + (IDX) < cnt) ? (s0 + (IDX)) : s0]; \
                const float4 a1 = reinterpret_cast<const float4*>(x_rot + static_cast<size_t>(rw) * p.K)[b4 + 1u]; \
                acc.VFIELD = fmaf(w2, a1.z, fmaf(w3, a1.w, fmaf(w0, a1.x, fmaf(w1, a1.y, acc.VFIELD)))); \
            }
        MOE3D_APPLY_C_SPLIT(C, acc, JT_DL_B);
        #undef JT_DL_B
    }

    Moe3DAcc<C> out_sum{};
    if (p.d_ocol && p.d_b && p.O > 0u) {
        const int32_t* e_ocol = p.d_ocol + static_cast<size_t>(local_e) * p.O;
        const __half*  wor    = reinterpret_cast<const __half*>(p.d_b) + erow * p.O;
        for (uint32_t o = lane; o < p.O; o += 32u) {
            const int32_t col = __ldg(&e_ocol[o]);
            if (col >= 0 && static_cast<uint32_t>(col) < p.K) {
                const float wv = __half2float(__ldg(&wor[o]));
                #define JTD_OUT(IDX, VFIELD, OFIELD) \
                    { \
                        const uint32_t ow = s_orig_rows[(s0 + (IDX) < cnt) ? (s0 + (IDX)) : s0]; \
                        out_sum.VFIELD = fmaf((x_orig + static_cast<size_t>(ow) * p.K)[col], wv, out_sum.VFIELD); \
                    }
                MOE3D_APPLY_C_SPLIT(C, out_sum, JTD_OUT);
                #undef JTD_OUT
            }
        }
    }

    Moe3DAcc<C> res{};
    #define JTD_RED(IDX, VFIELD, OFIELD) \
        res.VFIELD = warp_reduce_sum(acc.VFIELD) * sc + warp_reduce_sum(out_sum.VFIELD);
    MOE3D_APPLY_C(C, JTD_RED);
    #undef JTD_RED
    return res;
}

/* 3d. Direct-L1 Zero-Barrier JANGH2 2-bit dot (32 lanes x 16 weights/iter, C in {1,2,4,8}, 0 spills, 0-ULP Law-7!) */
template <int C>
static __device__ __forceinline__ Moe3DAcc<C> moe3d_dot_jangh2_2b_direct_multi(
    const Moe3DProj& p, size_t erow, uint32_t lane,
    const float* __restrict__ x_rot,
    const uint16_t* s_rows, uint32_t s0, uint32_t cnt)
{
    const uint32_t W  = p.eff_wpr();
    const uint32_t* wr = reinterpret_cast<const uint32_t*>(p.d_w) + erow * W;
    const float sc    = __half2float(__ldg(&reinterpret_cast<const __half*>(p.d_s)[erow]));
    const uint32_t nw = p.K >> 4u;
    Moe3DAcc<C> acc{};

    #pragma unroll 1
    for (uint32_t wi = lane; wi < nw; wi += 32u) {
        const uint32_t w  = load_u32_l1_noalloc(wr, wi);
        const size_t   b4 = static_cast<size_t>(wi) << 2u;
        auto do_j = [&](uint32_t j) {
            const uint32_t s  = j << 3u;
            const float d0 = moe3d_jangh2_2b((w >> (s + 0u)) & 3u);
            const float d1 = moe3d_jangh2_2b((w >> (s + 2u)) & 3u);
            const float d2 = moe3d_jangh2_2b((w >> (s + 4u)) & 3u);
            const float d3 = moe3d_jangh2_2b((w >> (s + 6u)) & 3u);
            #define JH2_DL(IDX, VFIELD, OFIELD) \
                { \
                    const uint32_t rw = s_rows[(s0 + (IDX) < cnt) ? (s0 + (IDX)) : s0]; \
                    const float4 a = reinterpret_cast<const float4*>(x_rot + static_cast<size_t>(rw) * p.K)[b4 + j]; \
                    float r = acc.VFIELD; \
                    r = fmaf(d0, a.x, r); \
                    r = fmaf(d1, a.y, r); \
                    r = fmaf(d2, a.z, r); \
                    r = fmaf(d3, a.w, r); \
                    acc.VFIELD = r; \
                }
            MOE3D_APPLY_C_SPLIT(C, acc, JH2_DL);
            #undef JH2_DL
        };
        if constexpr (C <= 4) {
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) do_j(j);
        } else {
            #pragma unroll 1
            for (uint32_t j = 0u; j < 4u; ++j) do_j(j);
        }
    }

    Moe3DAcc<C> res{};
    #define JH2D_RED(IDX, VFIELD, OFIELD) \
        res.VFIELD = warp_reduce_sum(acc.VFIELD) * sc;
    MOE3D_APPLY_C(C, JH2D_RED);
    #undef JH2D_RED
    return res;
}

/* 3e. Generic fallback dot primitives (non-aligned K, 2b/3b affine, 3b/4b JANGH2, legacy batch kernels) */
template <int C>
static __device__ __forceinline__ Moe3DAcc<C> moe3d_dot_jangt_generic_multi(
    const Moe3DProj& p, uint32_t local_e, size_t erow,
    const float* __restrict__ x_orig_base, const Moe3DXOff<C>& xo_off,
    const float* __restrict__ x_rot_base,  const Moe3DXOff<C>& xr_off, uint32_t lane)
{
    const uint32_t W = p.eff_wpr();
    const uint32_t* wr = reinterpret_cast<const uint32_t*>(p.d_w) + erow * W;
    const float sc = __ldg(&reinterpret_cast<const float*>(p.d_s)[erow]);
    Moe3DAcc<C> acc{};
    const uint32_t half_k = p.K >> 1u;
    for (uint32_t t = lane; t < half_k; t += 32u) {
        float w0 = 0.0f, w1 = 0.0f;
        moe3d_jangt_decode_pair(wr, W, t, p.jp, w0, w1);
        #define JTG_FMA(IDX, VFIELD, OFIELD) \
            { \
                const float* xr = x_rot_base + xr_off.OFIELD; \
                acc.VFIELD = fmaf(w0, xr[2u * t], fmaf(w1, xr[2u * t + 1u], acc.VFIELD)); \
            }
        MOE3D_APPLY_C(C, JTG_FMA);
        #undef JTG_FMA
    }
    Moe3DAcc<C> out_sum{};
    if (p.d_ocol && p.d_b && p.O > 0u) {
        const int32_t* e_ocol = p.d_ocol + static_cast<size_t>(local_e) * p.O;
        const __half*  wor    = reinterpret_cast<const __half*>(p.d_b) + erow * p.O;
        for (uint32_t o = lane; o < p.O; o += 32u) {
            const int32_t col = __ldg(&e_ocol[o]);
            if (col >= 0 && static_cast<uint32_t>(col) < p.K) {
                const float wv = __half2float(__ldg(&wor[o]));
                #define JTG_OUT(IDX, VFIELD, OFIELD) \
                    out_sum.VFIELD = fmaf((x_orig_base + xo_off.OFIELD)[col], wv, out_sum.VFIELD);
                MOE3D_APPLY_C(C, JTG_OUT);
                #undef JTG_OUT
            }
        }
    }
    Moe3DAcc<C> res{};
    #define JTG_RED(IDX, VFIELD, OFIELD) \
        res.VFIELD = warp_reduce_sum(acc.VFIELD) * sc + warp_reduce_sum(out_sum.VFIELD);
    MOE3D_APPLY_C(C, JTG_RED);
    #undef JTG_RED
    return res;
}

template <int C>
static __device__ __forceinline__ Moe3DAcc<C> moe3d_dot_jangh2_generic_multi(
    const Moe3DProj& p, size_t erow,
    const float* __restrict__ x_rot_base, const Moe3DXOff<C>& xr_off, uint32_t lane)
{
    const uint32_t W = p.eff_wpr();
    const uint32_t* wr = reinterpret_cast<const uint32_t*>(p.d_w) + erow * W;
    const float sc = __half2float(__ldg(&reinterpret_cast<const __half*>(p.d_s)[erow]));
    const uint32_t mask = (1u << p.bits) - 1u;
    const float center = 0.5f * static_cast<float>(mask);
    float alpha = 0.0f, beta = 0.0f;
    be_jangh_cubic_params(p.bits, &alpha, &beta);
    Moe3DAcc<C> acc{};
    for (uint32_t c = lane; c < p.K; c += 32u) {
        const uint32_t bit = c * p.bits;
        const uint32_t wi  = bit >> 5u;
        const uint32_t sh  = bit & 31u;
        uint32_t q = load_u32_l1_noalloc(wr, wi) >> sh;
        if (sh + p.bits > 32u && (wi + 1u) < W) q |= load_u32_l1_noalloc(wr, wi + 1u) << (32u - sh);
        const float wv = (p.bits == 2u)
            ? moe3d_jangh2_2b(q & 3u)
            : ((static_cast<float>(q & mask) - center) * fmaf(beta, (static_cast<float>(q & mask) - center) * (static_cast<float>(q & mask) - center), alpha));
        #define JH2G_FMA(IDX, VFIELD, OFIELD) \
            acc.VFIELD = fmaf(wv, (x_rot_base + xr_off.OFIELD)[c], acc.VFIELD);
        MOE3D_APPLY_C(C, JH2G_FMA);
        #undef JH2G_FMA
    }
    Moe3DAcc<C> res{};
    #define JH2G_RED(IDX, VFIELD, OFIELD) \
        res.VFIELD = warp_reduce_sum(acc.VFIELD) * sc;
    MOE3D_APPLY_C(C, JH2G_RED);
    #undef JH2G_RED
    return res;
}

template <int C>
static __device__ __forceinline__ Moe3DAcc<C> moe3d_dot_affine_f32_row_multi(
    const Moe3DProj& p, size_t erow,
    const float* __restrict__ x_base, const Moe3DXOff<C>& x_off, uint32_t lane)
{
    const uint32_t W   = p.eff_wpr();
    const uint32_t gs  = (p.gs > 0u) ? p.gs : p.K;
    const uint32_t gpr = (p.K + gs - 1u) / gs;
    const bool pow2_gs = (gs & (gs - 1u)) == 0u;
    const uint32_t gsh = pow2_gs ? static_cast<uint32_t>(__ffs(static_cast<int>(gs)) - 1) : 0u;
    const uint32_t* wr = reinterpret_cast<const uint32_t*>(p.d_w) + erow * W;
    const __nv_bfloat16* sr = reinterpret_cast<const __nv_bfloat16*>(p.d_s) + erow * gpr;
    const __nv_bfloat16* br = p.d_b ? (reinterpret_cast<const __nv_bfloat16*>(p.d_b) + erow * gpr) : nullptr;
    const uint32_t mask = (1u << p.bits) - 1u;
    Moe3DAcc<C> acc{};

    if (p.bits == 2u && (p.K & 15u) == 0u && pow2_gs && gs >= 16u && ((reinterpret_cast<uintptr_t>(x_base) & 15ULL) == 0ULL)) {
        const uint32_t nw = p.K >> 4u;
        #pragma unroll 1
        for (uint32_t wi = lane; wi < nw; wi += 32u) {
            const uint32_t w = load_u32_l1_noalloc(wr, wi);
            const uint32_t g = (wi << 4u) >> gsh;
            const float sc = __bfloat162float(__ldg(&sr[g]));
            const float bi = br ? __bfloat162float(__ldg(&br[g])) : 0.0f;
            const size_t b4 = static_cast<size_t>(wi) << 2u;
            Moe3DAcc<C> qx{}, sx{};
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t s = j << 3u;
                const float q0 = static_cast<float>((w >> (s + 0u)) & 3u);
                const float q1 = static_cast<float>((w >> (s + 2u)) & 3u);
                const float q2 = static_cast<float>((w >> (s + 4u)) & 3u);
                const float q3 = static_cast<float>((w >> (s + 6u)) & 3u);
                #define AFF2_FMA(IDX, VFIELD, OFIELD) \
                    { \
                        const float4 a = reinterpret_cast<const float4*>(x_base + x_off.OFIELD)[b4 + j]; \
                        sx.VFIELD += (a.x + a.y) + (a.z + a.w); \
                        float r = qx.VFIELD; \
                        r = fmaf(q0, a.x, r); r = fmaf(q1, a.y, r); \
                        r = fmaf(q2, a.z, r); r = fmaf(q3, a.w, r); \
                        qx.VFIELD = r; \
                    }
                MOE3D_APPLY_C(C, AFF2_FMA);
                #undef AFF2_FMA
            }
            #define AFF2_FOLD(IDX, VFIELD, OFIELD) \
                acc.VFIELD += fmaf(qx.VFIELD, sc, sx.VFIELD * bi);
            MOE3D_APPLY_C(C, AFF2_FOLD);
            #undef AFF2_FOLD
        }
    } else {
        for (uint32_t c = lane; c < p.K; c += 32u) {
            const uint32_t bit = c * p.bits;
            const uint32_t wi  = bit >> 5u;
            const uint32_t sh  = bit & 31u;
            uint32_t q = load_u32_l1_noalloc(wr, wi) >> sh;
            if (sh + p.bits > 32u && (wi + 1u) < W) q |= load_u32_l1_noalloc(wr, wi + 1u) << (32u - sh);
            const uint32_t g = pow2_gs ? (c >> gsh) : (c / gs);
            const float sc = __bfloat162float(__ldg(&sr[g]));
            const float bi = br ? __bfloat162float(__ldg(&br[g])) : 0.0f;
            const float wv = fmaf(static_cast<float>(q & mask), sc, bi);
            #define AFFG_FMA(IDX, VFIELD, OFIELD) \
                acc.VFIELD = fmaf(wv, (x_base + x_off.OFIELD)[c], acc.VFIELD);
            MOE3D_APPLY_C(C, AFFG_FMA);
            #undef AFFG_FMA
        }
    }
    Moe3DAcc<C> res{};
    #define AFFG_RED(IDX, VFIELD, OFIELD) \
        res.VFIELD = warp_reduce_sum(acc.VFIELD);
    MOE3D_APPLY_C(C, AFFG_RED);
    #undef AFFG_RED
    return res;
}

static __device__ __forceinline__ float moe3d_dot_nvfp4_row(
    const Moe3DProj& p, uint32_t local_e, size_t erow, const float* __restrict__ x, uint32_t lane)
{
    const uint32_t bpr  = (p.K + 1u) >> 1u;
    const uint32_t gpr  = (p.K + 15u) >> 4u;
    const uint8_t* wr_b = reinterpret_cast<const uint8_t*>(p.d_w) + erow * bpr;
    const uint8_t* sr   = reinterpret_cast<const uint8_t*>(p.d_s) + erow * gpr;
    const float inv_gs  = p.d_b ? __ldg(&reinterpret_cast<const float*>(p.d_b)[local_e]) : 1.0f;
    float acc = 0.0f;
    for (uint32_t c = lane; c < p.K; c += 32u) {
        const uint8_t byte = __ldg(&wr_b[c >> 1u]);
        const uint32_t nib = (c & 1u) ? (byte >> 4u) : (byte & 0x0Fu);
        const float sc     = moe3d_ue4m3_to_f32(__ldg(&sr[c >> 4u]));
        acc = fmaf(decode_e2m1_f32(nib) * sc, x[c], acc);
    }
    return warp_reduce_sum(acc) * inv_gs;
}

static __device__ __forceinline__ float moe3d_dot_mxfp8_row(
    const Moe3DProj& p, size_t erow, const float* __restrict__ x, uint32_t lane)
{
    const uint32_t gpr     = (p.K + 31u) >> 5u;
    const uint8_t* wr_b    = reinterpret_cast<const uint8_t*>(p.d_w) + erow * p.K;
    const bool use_compact = p.has_compact_ue8m0();
    const uint8_t* sr      = (!use_compact && p.d_s != nullptr)
        ? (reinterpret_cast<const uint8_t*>(p.d_s) + erow * gpr)
        : nullptr;
    uint8_t  c_mode = 0u, c_min_e = 0u;
    uint64_t c_off  = 0ULL;
    if (use_compact) {
        bloodengine::spark::w15b::be_compact_ue8m0_row_info(
            p.compact_s, static_cast<uint32_t>(erow), &c_mode, &c_min_e, &c_off);
    }
    float acc = 0.0f;
    for (uint32_t c = lane; c < p.K; c += 32u) {
        const uint32_t g = c >> 5u;
        const uint8_t sb = use_compact
            ? bloodengine::spark::w15b::be_compact_ue8m0_decode_from_row_u8(
                  p.compact_s.payload, c_off, c_mode, c_min_e, g)
            : __ldg(&sr[g]);
        const float sc = decode_ue8m0_f32(sb);
        acc = fmaf(fp8_e4m3_to_f32(__ldg(&wr_b[c])) * sc, x[c], acc);
    }
    return warp_reduce_sum(acc);
}

static __device__ __forceinline__ float moe3d_dot_row_dispatch(
    const Moe3DProj& p, uint32_t local_e, size_t erow,
    const float* __restrict__ x_orig, const float* __restrict__ x_rot, uint32_t lane)
{
    Moe3DXOff<1> z{};
    switch (p.kind) {
        case MOE3D_JANGT:  return moe3d_dot_jangt_generic_multi<1>(p, local_e, erow, x_orig, z, x_rot, z, lane).v0;
        case MOE3D_JANGH2: return moe3d_dot_jangh2_generic_multi<1>(p, erow, x_rot, z, lane).v0;
        case MOE3D_AFFINE: return moe3d_dot_affine_f32_row_multi<1>(p, erow, x_orig, z, lane).v0;
        case MOE3D_NVFP4:  return moe3d_dot_nvfp4_row(p, local_e, erow, x_orig, lane);
        case MOE3D_MXFP8:  return moe3d_dot_mxfp8_row(p, erow, x_orig, lane);
        default:           return 0.0f;
    }
}

/* ============================================================================
 * 4. Kernel 1: Unified Exact FP32 Batched Router (Parallel 256-Thread Top-K!)
 * ============================================================================ */

static __global__ __launch_bounds__(256, 2) void k_moe3d_route_batch(
    const float* __restrict__ logits,      /* [M, E] */
    const float* __restrict__ bias,        /* [E] nullable */
    int32_t*     __restrict__ out_ids,     /* [M, top_k] */
    float*       __restrict__ out_w,       /* [M, top_k] */
    uint32_t M, uint32_t E, uint32_t top_k,
    uint32_t route_kind,                   /* Moe3DRouteKind */
    uint32_t n_group,                      /* Ling-3.3: e.g. 8 */
    uint32_t topk_group,                   /* Ling-3.3: e.g. 4 */
    float route_scale)                     /* Qwen4: 1.0, Hy4.1: 3.998, Ling-3.3: 2.5, DS4.1: 1.5 */
{
    const uint32_t m = blockIdx.x;
    BE_PDL_ENTRY();
    __shared__ float   s_score[512];
    __shared__ float   s_prob[512];
    __shared__ float   s_gscore[512];
    __shared__ uint8_t s_gkeep[512];
    __shared__ float   s_red[8];
    __shared__ int32_t s_red_i[8];
    __shared__ float   s_wsum;

    if (m < M && E > 0u && E <= 512u && top_k > 0u) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;
    const float* row    = logits + static_cast<size_t>(m) * E;
    int32_t* dst_ids    = out_ids + static_cast<size_t>(m) * top_k;
    float*   dst_w      = out_w   + static_cast<size_t>(m) * top_k;
    const uint32_t k_lim = (top_k < E) ? top_k : E;

    if (route_kind == ROUTE_SOFTMAX_TOPK) {
        float mx = -INFINITY;
        for (uint32_t e = tid; e < E; e += 256u) mx = fmaxf(mx, row[e]);
        mx = warp_reduce_max(mx);
        if (lane == 0u) s_red[warp] = mx;
        __syncthreads();
        if (warp == 0u) {
            float t = (lane < 8u) ? s_red[lane] : -INFINITY;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) t = fmaxf(t, __shfl_xor_sync(0xFFFFFFFFu, t, off));
            if (lane == 0u) s_red[0] = t;
        }
        __syncthreads();
        const float gmax = s_red[0];
        __syncthreads();

        float sm = 0.0f;
        for (uint32_t e = tid; e < E; e += 256u) {
            const float ex = expf(row[e] - gmax);
            s_prob[e] = ex;
            sm += ex;
        }
        sm = warp_reduce_sum(sm);
        if (lane == 0u) s_red[warp] = sm;
        __syncthreads();
        if (warp == 0u) {
            float t = (lane < 8u) ? s_red[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) t += __shfl_xor_sync(0xFFFFFFFFu, t, off);
            if (lane == 0u) s_red[0] = (t > 0.0f) ? (1.0f / t) : 0.0f;
        }
        __syncthreads();
        const float inv_s = s_red[0];
        for (uint32_t e = tid; e < E; e += 256u) {
            const float p = s_prob[e] * inv_s;
            s_prob[e]  = p;
            s_score[e] = p;
        }
        __syncthreads();
    } else if (route_kind == ROUTE_SQRTSOFTPLUS_BIAS_TOPK) {
        for (uint32_t e = tid; e < E; e += 256u) {
            const float sp = moe3d_softplus_f32(row[e]);
            const float s  = sqrtf(fmaxf(sp, 0.0f));
            s_prob[e]  = s;
            s_score[e] = s + (bias ? bias[e] : 0.0f);
        }
        __syncthreads();
    } else {
        for (uint32_t e = tid; e < E; e += 256u) {
            const float r = sigmoid_f32(row[e]);
            s_prob[e]  = r;
            s_score[e] = r + (bias ? bias[e] : 0.0f);
        }
        __syncthreads();

        if (route_kind == ROUTE_SIGMOID_GROUP_TOPK) {
            const uint32_t ng    = (n_group > 0u && n_group <= E && (E % n_group) == 0u) ? n_group : 1u;
            const uint32_t tkg   = (topk_group > 0u && topk_group < ng) ? topk_group : ng;
            const uint32_t gsize = E / ng;
            if (tkg < ng) {
                for (uint32_t g = tid; g < ng; g += 256u) {
                    float m1 = -INFINITY, m2 = -INFINITY;
                    const uint32_t g0 = g * gsize;
                    for (uint32_t i = 0u; i < gsize; ++i) {
                        const float v = s_score[g0 + i];
                        if (v > m1) { m2 = m1; m1 = v; }
                        else if (v > m2) { m2 = v; }
                    }
                    s_gscore[g] = (gsize >= 2u) ? (m1 + m2) : m1;
                    s_gkeep[g]  = 0u;
                }
                __syncthreads();
                if (tid == 0u) {
                    for (uint32_t k = 0u; k < tkg; ++k) {
                        int32_t best_g = -1;
                        float best_gv = -INFINITY;
                        for (uint32_t g = 0u; g < ng; ++g) {
                            const float gv = s_gscore[g];
                            if (gv > best_gv) { best_gv = gv; best_g = static_cast<int32_t>(g); }
                        }
                        if (best_g >= 0) {
                            s_gkeep[best_g]  = 1u;
                            s_gscore[best_g] = -INFINITY;
                        }
                    }
                }
                __syncthreads();
                for (uint32_t e = tid; e < E; e += 256u) {
                    if (s_gkeep[e / gsize] == 0u) s_score[e] = -INFINITY;
                }
                __syncthreads();
            }
        }
    }

    if (tid == 0u) s_wsum = 0.0f;
    __syncthreads();

    for (uint32_t k = 0u; k < k_lim; ++k) {
        float bv = -INFINITY;
        int32_t bi = 0x7fffffff;
        for (uint32_t e = tid; e < E; e += 256u) {
            const float v = s_score[e];
            if (v > bv || (v == bv && static_cast<int32_t>(e) < bi)) {
                bv = v;
                bi = static_cast<int32_t>(e);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) { s_red[warp] = bv; s_red_i[warp] = bi; }
        __syncthreads();
        if (warp == 0u) {
            float   wv = (lane < 8u) ? s_red[lane]   : -INFINITY;
            int32_t wi = (lane < 8u) ? s_red_i[lane] : 0x7fffffff;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float   ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (lane == 0u) {
                if (wi < static_cast<int32_t>(E) && wv > -INFINITY) {
                    dst_ids[k] = wi;
                    const float w = s_prob[wi];
                    dst_w[k] = w;
                    s_wsum += w;
                    s_score[wi] = -INFINITY;
                } else {
                    dst_ids[k] = 0;
                    dst_w[k]   = 0.0f;
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0u) {
        const float wsum = s_wsum;
        if (route_kind == ROUTE_SIGMOID_BIAS_TOPK || route_kind == ROUTE_SIGMOID_GROUP_TOPK) {
            const float denom = wsum + 1e-20f;
            for (uint32_t k = 0u; k < k_lim; ++k) dst_w[k] = (dst_w[k] / denom) * route_scale;
        } else {
            for (uint32_t k = 0u; k < k_lim; ++k) dst_w[k] = (wsum > 0.0f) ? ((dst_w[k] / wsum) * route_scale) : 0.0f;
        }
        for (uint32_t k = k_lim; k < top_k; ++k) { dst_ids[k] = 0; dst_w[k] = 0.0f; }
    }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* ============================================================================
 * 5. Input Transform & Quantization Kernels (JANGT H128, JANGH2 H32, Q8-g64)
 * ============================================================================ */

static __global__ __launch_bounds__(32, 8) void k_moe3d_jangt_rot128_batch(
    const float*   __restrict__ x,       /* [M, K] if x_per_slot == 0, else [M, top_k, K] */
    const float*   __restrict__ su,      /* [K] nullable */
    const float*   __restrict__ cs,      /* [E_loc, K] nullable */
    const int32_t* __restrict__ ocol,    /* [E_loc, O] nullable */
    const int32_t* __restrict__ top_ids, /* [M, top_k] global expert ids */
    float*         __restrict__ x_rot,   /* [M, top_k, K] */
    uint32_t M, uint32_t top_k, uint32_t K, uint32_t O,
    uint32_t ep_start, uint32_t ep_end,
    uint32_t x_per_slot)
{
    const uint32_t blk128 = blockIdx.x;
    const uint32_t ms     = blockIdx.y;
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t base   = blk128 * 128u + lane * 4u;
    BE_PDL_ENTRY();
    if (ms < M * top_k && blk128 * 128u < K) {
        const int32_t gid = top_ids[ms];
        float* dst = x_rot + static_cast<size_t>(ms) * K + base;
        if (gid < static_cast<int32_t>(ep_start) || gid >= static_cast<int32_t>(ep_end)) {
            if (base + 0u < K) dst[0] = 0.0f;
            if (base + 1u < K) dst[1] = 0.0f;
            if (base + 2u < K) dst[2] = 0.0f;
            if (base + 3u < K) dst[3] = 0.0f;
        } else {
            const uint32_t local_e  = static_cast<uint32_t>(gid) - ep_start;
            const uint32_t src_row  = x_per_slot ? ms : (ms / top_k);
            const float*   xm       = x + static_cast<size_t>(src_row) * K;
            const float*   e_cs     = cs ? (cs + static_cast<size_t>(local_e) * K) : nullptr;
            const int32_t* e_ocol   = (ocol && O > 0u) ? (ocol + static_cast<size_t>(local_e) * O) : nullptr;

            uint32_t out_mask = 0u;
            if (e_ocol) {
                for (uint32_t o = 0u; o < O; ++o) {
                    const int32_t c = __ldg(&e_ocol[o]);
                    if (c >= static_cast<int32_t>(base) && c < static_cast<int32_t>(base + 4u)) {
                        out_mask |= (1u << (static_cast<uint32_t>(c) - base));
                    }
                }
            }

            auto load_v = [&](uint32_t r) -> float {
                const uint32_t k = base + r;
                if (k >= K || ((out_mask >> r) & 1u) != 0u) return 0.0f;
                float v = xm[k];
                if (su)   v *= __ldg(&su[k]);
                if (e_cs) v *= __ldg(&e_cs[k]);
                return v;
            };
            float v0 = load_v(0u), v1 = load_v(1u), v2 = load_v(2u), v3 = load_v(3u);

            warp_fwht128(v0, v1, v2, v3, lane);

            if (base + 4u <= K && ((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL)) {
                *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
            } else {
                if (base + 0u < K) dst[0] = v0;
                if (base + 1u < K) dst[1] = v1;
                if (base + 2u < K) dst[2] = v2;
                if (base + 3u < K) dst[3] = v3;
            }
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(128, 4) void k_moe3d_fwht32_batch(
    const float* __restrict__ x,      /* [num_rows, K] */
    float*       __restrict__ x_had,  /* [num_rows, K] (may alias x) */
    uint32_t num_rows, uint32_t K)
{
    const uint32_t warp  = threadIdx.x >> 5u;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t blk32 = blockIdx.x * 4u + warp;
    const uint32_t row   = blockIdx.y;
    const uint32_t c0    = blk32 << 5u;
    BE_PDL_ENTRY();
    if (row < num_rows && c0 < K) {
        const uint32_t c = c0 + lane;
        const size_t off = static_cast<size_t>(row) * K + c;
        const float v    = (c < K) ? x[off] : 0.0f;
        const float hv   = warp_fwht32(v, lane);
        if (c < K) x_had[off] = hv;
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4) void k_moe3d_quant_q8_g64(
    const float* __restrict__ x,       /* [num_rows, K] */
    int8_t*      __restrict__ x_q8,    /* [num_rows, K] */
    float*       __restrict__ x_sc,    /* [num_rows, K/64] */
    float*       __restrict__ x_sum32, /* [num_rows, K/32] */
    uint32_t num_rows, uint32_t K)
{
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t ng64 = K >> 6u;
    const uint32_t g    = blockIdx.x * 8u + warp;
    const uint32_t row  = blockIdx.y;
    BE_PDL_ENTRY();
    if (row < num_rows && g < ng64) {
        const float* xr = x + static_cast<size_t>(row) * K + (static_cast<size_t>(g) << 6u);
        const float v0  = xr[lane];
        const float v1  = xr[lane + 32u];
        const float amax = warp_reduce_max(fmaxf(fabsf(v0), fabsf(v1)));
        const float sc     = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q0 = (amax > 0.0f) ? __float2int_rn(fminf(fmaxf(v0 * inv_sc, -127.0f), 127.0f)) : 0;
        const int q1 = (amax > 0.0f) ? __float2int_rn(fminf(fmaxf(v1 * inv_sc, -127.0f), 127.0f)) : 0;

        int s0 = q0, s1 = q1;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            s0 += __shfl_xor_sync(0xffffffffu, s0, off);
            s1 += __shfl_xor_sync(0xffffffffu, s1, off);
        }

        const uint32_t sh = (lane & 3u) << 3u;
        uint32_t p0 = (static_cast<uint32_t>(q0) & 0xFFu) << sh;
        p0 |= __shfl_xor_sync(0xffffffffu, p0, 1);
        p0 |= __shfl_xor_sync(0xffffffffu, p0, 2);
        uint32_t p1 = (static_cast<uint32_t>(q1) & 0xFFu) << sh;
        p1 |= __shfl_xor_sync(0xffffffffu, p1, 1);
        p1 |= __shfl_xor_sync(0xffffffffu, p1, 2);

        if ((lane & 3u) == 0u) {
            int32_t* dst = reinterpret_cast<int32_t*>(x_q8)
                         + static_cast<size_t>(row) * (static_cast<size_t>(ng64) * 16ULL)
                         + static_cast<size_t>(g) * 16ULL;
            const uint32_t widx = lane >> 2u;
            dst[widx]      = static_cast<int32_t>(p0);
            dst[8u + widx] = static_cast<int32_t>(p1);
        }
        if (lane == 0u) {
            x_sc[static_cast<size_t>(row) * ng64 + g]                     = sc;
            x_sum32[static_cast<size_t>(row) * (ng64 * 2u) + g * 2u + 0u] = sc * static_cast<float>(s0);
            x_sum32[static_cast<size_t>(row) * (ng64 * 2u) + g * 2u + 1u] = sc * static_cast<float>(s1);
        }
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * 6. Cooperative Weight-Sharing M=1..16 Kernels (0-Sync Dedup + SMEM s_x + C=8!)
 *    Strict Law-7 0-ULP Parity across M=1 vs M=2, 5, 8, 16!
 * ============================================================================ */

static __global__ __launch_bounds__(256, 1) void k_moe3d_dedup_m16(
    const int32_t*  __restrict__ top_ids,  /* [M * top_k] */
    Moe3DUniqueExp* __restrict__ out_uniq, /* [M * top_k] */
    uint32_t*       __restrict__ out_n,    /* [1] */
    uint32_t total_slots, uint32_t E_loc, uint32_t ep_start, uint32_t ep_end)
{
    BE_PDL_ENTRY();
    __shared__ uint16_t s_map[1024];
    __shared__ int32_t  s_ids[512];
    __shared__ uint32_t s_le[512];
    __shared__ uint16_t s_cnt[512];
    __shared__ uint16_t s_slots[512][16];
    __shared__ uint32_t s_n_uniq;

    const uint32_t tid = threadIdx.x;
    const uint32_t map_lim = (E_loc <= 1024u) ? E_loc : 1024u;
    for (uint32_t i = tid; i < map_lim; i += 256u) s_map[i] = 0xFFFFu;
    const uint32_t p_lim = (total_slots <= 512u) ? total_slots : 512u;
    for (uint32_t p = tid; p < p_lim; p += 256u) s_ids[p] = top_ids[p];
    __syncthreads();

    if (tid == 0u) {
        uint32_t n_u = 0u;
        for (uint32_t p = 0u; p < p_lim; ++p) {
            const int32_t gid = s_ids[p];
            if (gid < static_cast<int32_t>(ep_start) || gid >= static_cast<int32_t>(ep_end)) continue;
            const uint32_t le = static_cast<uint32_t>(gid) - ep_start;
            if (le >= E_loc) continue;
            uint32_t u = 0xFFFFu;
            if (le < 1024u) {
                const uint16_t cur = s_map[le];
                if (cur != 0xFFFFu && s_cnt[cur] < 16u) u = cur;
            } else {
                for (uint32_t q = 0u; q < n_u; ++q) {
                    if (s_le[q] == le && s_cnt[q] < 16u) { u = q; break; }
                }
            }
            if (u == 0xFFFFu) {
                u = n_u++;
                if (le < 1024u) s_map[le] = static_cast<uint16_t>(u);
                s_le[u]  = le;
                s_cnt[u] = 0u;
            }
            const uint16_t idx = s_cnt[u]++;
            s_slots[u][idx] = static_cast<uint16_t>(p);
        }
        s_n_uniq = n_u;
        *out_n   = n_u;
    }
    __syncthreads();

    const uint32_t n_u = s_n_uniq;
    for (uint32_t u = tid; u < n_u; u += 256u) {
        Moe3DUniqueExp item{};
        item.local_e = s_le[u];
        const uint32_t cnt = s_cnt[u];
        item.count = cnt;
        #pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) item.slots[j] = (j < cnt) ? s_slots[u][j] : 0u;
        out_uniq[u] = item;
    }
    BE_PDL_TAIL();
}

/* --- 6a. Cooperative M=1..16 NVFP4 (256 threads = 16 rows/CTA, SMEM s_x + C=1..8, 0-ULP Law-7!) --- */
template <int C>
static __device__ __forceinline__ Moe3DAcc<C> moe3d_nvfp4_smem_run(
    const Moe3DProj& p, uint32_t local_e, uint32_t row, uint32_t hw_lane, uint32_t tid,
    const float* __restrict__ x_base, const uint16_t* s_slots, uint32_t s0, uint32_t cnt,
    uint32_t top_k, bool per_slot,
    float (&s_x)[8][16][36], const float (&s_e2m1)[16], const float (&s_ue4m3)[128])
{
    const uint32_t bpr  = (p.K + 1u) >> 1u;
    const uint32_t gpr  = (p.K + 15u) >> 4u;
    const uint32_t sr_r = (row < p.N) ? row : (p.N - 1u);
    const size_t   erow = static_cast<size_t>(local_e) * p.eff_stride_n() + p.row_offset + sr_r;
    const uint8_t* wr_b = reinterpret_cast<const uint8_t*>(p.d_w) + erow * bpr;
    const uint8_t* sr   = reinterpret_cast<const uint8_t*>(p.d_s) + erow * gpr;
    const float inv_gs  = p.d_b ? __ldg(&reinterpret_cast<const float*>(p.d_b)[local_e]) : 1.0f;
    const bool fast_ok  = ((p.K & 31u) == 0u) && ((bpr & 15u) == 0u) && ((gpr & 1u) == 0u)
                       && ((reinterpret_cast<uintptr_t>(p.d_w) & 15ULL) == 0ULL)
                       && ((reinterpret_cast<uintptr_t>(p.d_s) & 1ULL) == 0ULL);
    Moe3DAcc<C> acc{};

    if (fast_ok) {
        const uint4*    w4p  = reinterpret_cast<const uint4*>(wr_b);
        const uint16_t* sr16 = reinterpret_cast<const uint16_t*>(sr);
        const uint32_t  ng2  = p.K >> 5u;
        for (uint32_t k0 = 0u; k0 < p.K; k0 += 512u) {
            moe3d_coop_load_sx_f32<C, 16u, 32u, 36u>(s_x, x_base, s_slots, s0, cnt, top_k, p.K, k0, per_slot, tid);
            __syncthreads();
            const uint32_t g2 = (k0 >> 5u) + hw_lane;
            if (row < p.N && g2 < ng2) {
                moe3d_nvfp4_smem_step<C>(w4p, sr16, g2, hw_lane, s_x, s_e2m1, s_ue4m3, acc);
            }
            __syncthreads();
        }
    } else if (row < p.N) {
        const auto xo = moe3d_build_xoff<C>(s_slots, s0, cnt, top_k, p.K, per_slot);
        for (uint32_t c = hw_lane; c < p.K; c += 16u) {
            const uint8_t byte = __ldg(&wr_b[c >> 1u]);
            const uint32_t nib = (c & 1u) ? (byte >> 4u) : (byte & 0x0Fu);
            const float wv     = s_e2m1[nib] * s_ue4m3[__ldg(&sr[c >> 4u]) & 0x7Fu];
            #define NVF_GF(IDX, VFIELD, OFIELD) \
                acc.VFIELD = fmaf(wv, (x_base + xo.OFIELD)[c], acc.VFIELD);
            MOE3D_APPLY_C(C, NVF_GF);
            #undef NVF_GF
        }
    }

    Moe3DAcc<C> res{};
    if (row < p.N) {
        #define NVF_RR(IDX, VFIELD, OFIELD) \
            res.VFIELD = moe3d_hw16_reduce_sum(acc.VFIELD) * inv_gs;
        MOE3D_APPLY_C(C, NVF_RR);
        #undef NVF_RR
    }
    return res;
}

/* Fused Gate+Up NVFP4 sharing s_x[C][16][36] ONCE per k0 chunk (16 rows share SMEM x!) */
template <int C, class ActParams>
static __device__ __forceinline__ void moe3d_nvfp4_gu_smem_run(
    const Moe3DProj& gate, const Moe3DProj& up, uint32_t local_e, uint32_t row, uint32_t hw_lane, uint32_t tid,
    const float* __restrict__ x_base, const uint16_t* s_slots, uint32_t s0, uint32_t cnt,
    uint32_t top_k, float* __restrict__ act_out, uint32_t act_kind, ActParams act_params,
    float (&s_x)[8][16][36], const float (&s_e2m1)[16], const float (&s_ue4m3)[128])
{
    const uint32_t bpr  = (gate.K + 1u) >> 1u;
    const uint32_t gpr  = (gate.K + 15u) >> 4u;
    const uint32_t sr_r = (row < gate.N) ? row : (gate.N - 1u);
    const size_t erow_g = static_cast<size_t>(local_e) * gate.eff_stride_n() + gate.row_offset + sr_r;
    const size_t erow_u = static_cast<size_t>(local_e) * up.eff_stride_n()   + up.row_offset   + sr_r;
    const uint8_t* wgb  = reinterpret_cast<const uint8_t*>(gate.d_w) + erow_g * bpr;
    const uint8_t* sgb  = reinterpret_cast<const uint8_t*>(gate.d_s) + erow_g * gpr;
    const uint8_t* wub  = reinterpret_cast<const uint8_t*>(up.d_w)   + erow_u * bpr;
    const uint8_t* sub  = reinterpret_cast<const uint8_t*>(up.d_s)   + erow_u * gpr;
    const float ig_g    = gate.d_b ? __ldg(&reinterpret_cast<const float*>(gate.d_b)[local_e]) : 1.0f;
    const float ig_u    = up.d_b   ? __ldg(&reinterpret_cast<const float*>(up.d_b)[local_e])   : 1.0f;
    const bool fast_ok  = ((gate.K & 31u) == 0u) && ((bpr & 15u) == 0u) && ((gpr & 1u) == 0u)
                       && ((reinterpret_cast<uintptr_t>(gate.d_w) & 15ULL) == 0ULL)
                       && ((reinterpret_cast<uintptr_t>(up.d_w)   & 15ULL) == 0ULL)
                       && ((reinterpret_cast<uintptr_t>(gate.d_s) & 1ULL)  == 0ULL)
                       && ((reinterpret_cast<uintptr_t>(up.d_s)   & 1ULL)  == 0ULL);
    Moe3DAcc<C> ag{}, au{};

    if (fast_ok) {
        const uint4* w4g = reinterpret_cast<const uint4*>(wgb);
        const uint4* w4u = reinterpret_cast<const uint4*>(wub);
        const uint16_t* s16g = reinterpret_cast<const uint16_t*>(sgb);
        const uint16_t* s16u = reinterpret_cast<const uint16_t*>(sub);
        const uint32_t ng2 = gate.K >> 5u;
        for (uint32_t k0 = 0u; k0 < gate.K; k0 += 512u) {
            moe3d_coop_load_sx_f32<C, 16u, 32u, 36u>(s_x, x_base, s_slots, s0, cnt, top_k, gate.K, k0, false, tid);
            __syncthreads();
            const uint32_t g2 = (k0 >> 5u) + hw_lane;
            if (row < gate.N && g2 < ng2) {
                moe3d_nvfp4_smem_step<C>(w4g, s16g, g2, hw_lane, s_x, s_e2m1, s_ue4m3, ag);
                moe3d_nvfp4_smem_step<C>(w4u, s16u, g2, hw_lane, s_x, s_e2m1, s_ue4m3, au);
            }
            __syncthreads();
        }
    } else if (row < gate.N) {
        const auto xo = moe3d_build_xoff<C>(s_slots, s0, cnt, top_k, gate.K, false);
        for (uint32_t c = hw_lane; c < gate.K; c += 16u) {
            const uint8_t bg = __ldg(&wgb[c >> 1u]), bu = __ldg(&wub[c >> 1u]);
            const float wg = s_e2m1[(c & 1u) ? (bg >> 4u) : (bg & 0xFu)] * s_ue4m3[__ldg(&sgb[c >> 4u]) & 0x7Fu];
            const float wu = s_e2m1[(c & 1u) ? (bu >> 4u) : (bu & 0xFu)] * s_ue4m3[__ldg(&sub[c >> 4u]) & 0x7Fu];
            #define NVF_GG(IDX, VFIELD, OFIELD) \
                { const float xv = (x_base + xo.OFIELD)[c]; ag.VFIELD = fmaf(wg, xv, ag.VFIELD); au.VFIELD = fmaf(wu, xv, au.VFIELD); }
            MOE3D_APPLY_C(C, NVF_GG);
            #undef NVF_GG
        }
    }

    if (row < gate.N) {
        #define NVF_GUST(IDX, VFIELD, OFIELD) \
            { \
                const float gv = moe3d_hw16_reduce_sum(ag.VFIELD) * ig_g; \
                const float uv = moe3d_hw16_reduce_sum(au.VFIELD) * ig_u; \
                if (hw_lane == 0u && s0 + (IDX) < cnt) { \
                    const uint32_t ms = s_slots[s0 + (IDX)]; \
                    act_out[static_cast<size_t>(ms) * gate.N + row] = moe3d_apply_act(gv, uv, act_kind, act_params); \
                } \
            }
        MOE3D_APPLY_C(C, NVF_GUST);
        #undef NVF_GUST
    }
}

template <class ActParams>
static __global__ __launch_bounds__(256, 2) void k_moe3d_gu_coop_nvfp4(
    Moe3DProj gate, Moe3DProj up,
    const Moe3DUniqueExp* __restrict__ d_uniq, const uint32_t* __restrict__ d_n_uniq,
    const int32_t*        __restrict__ top_ids,
    const float*          __restrict__ x_orig,
    float*                __restrict__ act_out,
    uint32_t top_k, uint32_t act_kind, ActParams act_params, uint32_t ep_start, uint32_t ep_end)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) float s_x[8][16][36];
    __shared__ float    s_e2m1[16];
    __shared__ float    s_ue4m3[128];
    __shared__ uint16_t s_slots[16];

    const uint32_t tid     = threadIdx.x;
    const uint32_t hw      = tid >> 4u;
    const uint32_t hw_lane = tid & 15u;
    const uint32_t row     = blockIdx.x * 16u + hw;
    const uint32_t u       = blockIdx.y;

    uint32_t local_e = 0u, cnt = 0u;
    bool active = false;
    if (d_uniq) {
        if (u < *d_n_uniq) {
            const Moe3DUniqueExp& ue = d_uniq[u];
            local_e = ue.local_e;
            cnt     = ue.count;
            if (tid < 16u) s_slots[tid] = ue.slots[tid];
            active = true;
        }
    } else if (u < top_k) {
        const int32_t gid = top_ids[u];
        if (gid < static_cast<int32_t>(ep_start) || gid >= static_cast<int32_t>(ep_end)) {
            if (row < gate.N && hw_lane == 0u) act_out[static_cast<size_t>(u) * gate.N + row] = 0.0f;
        } else {
            local_e = static_cast<uint32_t>(gid) - ep_start;
            if (local_e >= gate.E || local_e >= up.E) {
                if (row < gate.N && hw_lane == 0u) act_out[static_cast<size_t>(u) * gate.N + row] = 0.0f;
            } else {
                cnt = 1u;
                if (tid == 0u) s_slots[0] = static_cast<uint16_t>(u);
                active = true;
            }
        }
    }
    if (active) {
        if (tid < 16u)  s_e2m1[tid]  = decode_e2m1_f32(tid);
        if (tid < 128u) s_ue4m3[tid] = moe3d_ue4m3_to_f32(static_cast<uint8_t>(tid));
        __syncthreads();

        for (uint32_t s0 = 0u; s0 < cnt; s0 += 8u) {
            const uint32_t rem = min(8u, cnt - s0);
            if (rem == 1u) {
                moe3d_nvfp4_gu_smem_run<1>(gate, up, local_e, row, hw_lane, tid, x_orig, s_slots, s0, cnt, top_k, act_out, act_kind, act_params, s_x, s_e2m1, s_ue4m3);
            } else if (rem == 2u) {
                moe3d_nvfp4_gu_smem_run<2>(gate, up, local_e, row, hw_lane, tid, x_orig, s_slots, s0, cnt, top_k, act_out, act_kind, act_params, s_x, s_e2m1, s_ue4m3);
            } else if (rem <= 4u) {
                moe3d_nvfp4_gu_smem_run<4>(gate, up, local_e, row, hw_lane, tid, x_orig, s_slots, s0, cnt, top_k, act_out, act_kind, act_params, s_x, s_e2m1, s_ue4m3);
            } else {
                moe3d_nvfp4_gu_smem_run<8>(gate, up, local_e, row, hw_lane, tid, x_orig, s_slots, s0, cnt, top_k, act_out, act_kind, act_params, s_x, s_e2m1, s_ue4m3);
            }
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 2) void k_moe3d_down_coop_nvfp4(
    Moe3DProj down,
    const Moe3DUniqueExp* __restrict__ d_uniq, const uint32_t* __restrict__ d_n_uniq,
    const int32_t*        __restrict__ top_ids, const float* __restrict__ top_w,
    const float*          __restrict__ act_orig,
    float*                __restrict__ dst_out,
    uint32_t top_k, uint32_t ep_start, uint32_t ep_end)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) float s_x[8][16][36];
    __shared__ float    s_e2m1[16];
    __shared__ float    s_ue4m3[128];
    __shared__ uint16_t s_slots[16];

    const uint32_t tid     = threadIdx.x;
    const uint32_t hw      = tid >> 4u;
    const uint32_t hw_lane = tid & 15u;
    const uint32_t row     = blockIdx.x * 16u + hw;

    if (tid < 16u)  s_e2m1[tid]  = decode_e2m1_f32(tid);
    if (tid < 128u) s_ue4m3[tid] = moe3d_ue4m3_to_f32(static_cast<uint8_t>(tid));

    if (!d_uniq) {
        __syncthreads();
        float tot = 0.0f;
        for (uint32_t slot = 0u; slot < top_k; ++slot) {
            const int32_t gid = top_ids[slot];
            if (gid < static_cast<int32_t>(ep_start) || gid >= static_cast<int32_t>(ep_end)) continue;
            const uint32_t le = static_cast<uint32_t>(gid) - ep_start;
            if (le >= down.E) continue;
            if (tid == 0u) s_slots[0] = static_cast<uint16_t>(slot);
            __syncthreads();
            const float dot = moe3d_nvfp4_smem_run<1>(down, le, row, hw_lane, tid, act_orig, s_slots, 0u, 1u, top_k, true, s_x, s_e2m1, s_ue4m3).v0;
            if (row < down.N && hw_lane == 0u) tot = fmaf(dot, top_w[slot], tot);
        }
        if (row < down.N && hw_lane == 0u) dst_out[row] = tot;
    } else {
        const uint32_t u = blockIdx.y;
        if (u < *d_n_uniq) {
            const Moe3DUniqueExp& ue = d_uniq[u];
            const uint32_t local_e = ue.local_e;
            const uint32_t cnt     = ue.count;
            if (tid < 16u) s_slots[tid] = ue.slots[tid];
            __syncthreads();

            for (uint32_t s0 = 0u; s0 < cnt; s0 += 8u) {
                const uint32_t rem = min(8u, cnt - s0);
                if (rem == 1u) {
                    const auto dv = moe3d_nvfp4_smem_run<1>(down, local_e, row, hw_lane, tid, act_orig, s_slots, s0, cnt, top_k, true, s_x, s_e2m1, s_ue4m3);
                    if (row < down.N && hw_lane == 0u) moe3d_store_slots_c<1>(dst_out, s_slots, s0, cnt, down.N, row, dv);
                } else if (rem == 2u) {
                    const auto dv = moe3d_nvfp4_smem_run<2>(down, local_e, row, hw_lane, tid, act_orig, s_slots, s0, cnt, top_k, true, s_x, s_e2m1, s_ue4m3);
                    if (row < down.N && hw_lane == 0u) moe3d_store_slots_c<2>(dst_out, s_slots, s0, cnt, down.N, row, dv);
                } else if (rem <= 4u) {
                    const auto dv = moe3d_nvfp4_smem_run<4>(down, local_e, row, hw_lane, tid, act_orig, s_slots, s0, cnt, top_k, true, s_x, s_e2m1, s_ue4m3);
                    if (row < down.N && hw_lane == 0u) moe3d_store_slots_c<4>(dst_out, s_slots, s0, cnt, down.N, row, dv);
                } else {
                    const auto dv = moe3d_nvfp4_smem_run<8>(down, local_e, row, hw_lane, tid, act_orig, s_slots, s0, cnt, top_k, true, s_x, s_e2m1, s_ue4m3);
                    if (row < down.N && hw_lane == 0u) moe3d_store_slots_c<8>(dst_out, s_slots, s0, cnt, down.N, row, dv);
                }
            }
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* --- 6a-2. Cooperative M=1..16 OCP MXFP8 (256 threads = 16 rows/CTA, SMEM s_x + C=1..8, 0-ULP Law-7!) --- */
template <int C>
static __device__ __forceinline__ Moe3DAcc<C> moe3d_mxfp8_smem_run(
    const Moe3DProj& p, uint32_t local_e, uint32_t row, uint32_t hw_lane, uint32_t tid,
    const float* __restrict__ x_base, const uint16_t* s_slots, uint32_t s0, uint32_t cnt,
    uint32_t top_k, bool per_slot, float (&s_x)[8][16][36])
{
    const uint32_t gpr     = (p.K + 31u) >> 5u;
    const uint32_t sr_r    = (row < p.N) ? row : (p.N - 1u);
    const size_t   erow    = static_cast<size_t>(local_e) * p.eff_stride_n() + p.row_offset + sr_r;
    const uint8_t* wr_b    = reinterpret_cast<const uint8_t*>(p.d_w) + erow * p.K;
    const bool use_compact = p.has_compact_ue8m0();
    const uint8_t* sr      = (!use_compact && p.d_s != nullptr)
        ? (reinterpret_cast<const uint8_t*>(p.d_s) + erow * gpr)
        : nullptr;
    uint8_t  c_mode = 0u, c_min_e = 0u;
    uint64_t c_off  = 0ULL;
    if (use_compact && row < p.N) {
        bloodengine::spark::w15b::be_compact_ue8m0_row_info(
            p.compact_s, static_cast<uint32_t>(erow), &c_mode, &c_min_e, &c_off);
    }
    const bool fast_ok  = ((p.K & 31u) == 0u) && ((reinterpret_cast<uintptr_t>(p.d_w) & 15ULL) == 0ULL);
    Moe3DAcc<C> acc{};

    if (fast_ok) {
        const uint4* w4p = reinterpret_cast<const uint4*>(wr_b);
        const uint32_t ng = p.K >> 5u;
        for (uint32_t k0 = 0u; k0 < p.K; k0 += 512u) {
            moe3d_coop_load_sx_f32<C, 16u, 32u, 36u>(s_x, x_base, s_slots, s0, cnt, top_k, p.K, k0, per_slot, tid);
            __syncthreads();
            const uint32_t g = (k0 >> 5u) + hw_lane;
            if (row < p.N && g < ng) {
                const uint8_t sb = use_compact
                    ? bloodengine::spark::w15b::be_compact_ue8m0_decode_from_row_u8(
                          p.compact_s.payload, c_off, c_mode, c_min_e, g)
                    : __ldg(&sr[g]);
                moe3d_mxfp8_smem_step<C>(w4p, sb, g, hw_lane, s_x, acc);
            }
            __syncthreads();
        }
    } else if (row < p.N) {
        const auto xo = moe3d_build_xoff<C>(s_slots, s0, cnt, top_k, p.K, per_slot);
        for (uint32_t c = hw_lane; c < p.K; c += 16u) {
            const uint32_t g = c >> 5u;
            const uint8_t sb = use_compact
                ? bloodengine::spark::w15b::be_compact_ue8m0_decode_from_row_u8(
                      p.compact_s.payload, c_off, c_mode, c_min_e, g)
                : __ldg(&sr[g]);
            const float wv = fp8_e4m3_to_f32(__ldg(&wr_b[c])) * decode_ue8m0_f32(sb);
            #define MX8_GF(IDX, VFIELD, OFIELD) \
                acc.VFIELD = fmaf(wv, (x_base + xo.OFIELD)[c], acc.VFIELD);
            MOE3D_APPLY_C(C, MX8_GF);
            #undef MX8_GF
        }
    }

    Moe3DAcc<C> res{};
    if (row < p.N) {
        #define MX8_RR(IDX, VFIELD, OFIELD) \
            res.VFIELD = moe3d_hw16_reduce_sum(acc.VFIELD);
        MOE3D_APPLY_C(C, MX8_RR);
        #undef MX8_RR
    }
    return res;
}

template <int C, class ActParams>
static __device__ __forceinline__ void moe3d_mxfp8_gu_smem_run(
    const Moe3DProj& gate, const Moe3DProj& up, uint32_t local_e, uint32_t row, uint32_t hw_lane, uint32_t tid,
    const float* __restrict__ x_base, const uint16_t* s_slots, uint32_t s0, uint32_t cnt,
    uint32_t top_k, float* __restrict__ act_out, uint32_t act_kind, ActParams act_params,
    float (&s_x)[8][16][36])
{
    const uint32_t gpr     = (gate.K + 31u) >> 5u;
    const uint32_t sr_r    = (row < gate.N) ? row : (gate.N - 1u);
    const size_t erow_g    = static_cast<size_t>(local_e) * gate.eff_stride_n() + gate.row_offset + sr_r;
    const size_t erow_u    = static_cast<size_t>(local_e) * up.eff_stride_n()   + up.row_offset   + sr_r;
    const uint8_t* wgb     = reinterpret_cast<const uint8_t*>(gate.d_w) + erow_g * gate.K;
    const uint8_t* wub     = reinterpret_cast<const uint8_t*>(up.d_w)   + erow_u * up.K;
    const bool g_compact   = gate.has_compact_ue8m0();
    const bool u_compact   = up.has_compact_ue8m0();
    const uint8_t* sgb     = (!g_compact && gate.d_s != nullptr)
        ? (reinterpret_cast<const uint8_t*>(gate.d_s) + erow_g * gpr)
        : nullptr;
    const uint8_t* sub     = (!u_compact && up.d_s != nullptr)
        ? (reinterpret_cast<const uint8_t*>(up.d_s) + erow_u * gpr)
        : nullptr;
    uint8_t  cg_mode = 0u, cg_min_e = 0u, cu_mode = 0u, cu_min_e = 0u;
    uint64_t cg_off  = 0ULL, cu_off = 0ULL;
    if (g_compact && row < gate.N) {
        bloodengine::spark::w15b::be_compact_ue8m0_row_info(
            gate.compact_s, static_cast<uint32_t>(erow_g), &cg_mode, &cg_min_e, &cg_off);
    }
    if (u_compact && row < gate.N) {
        bloodengine::spark::w15b::be_compact_ue8m0_row_info(
            up.compact_s, static_cast<uint32_t>(erow_u), &cu_mode, &cu_min_e, &cu_off);
    }
    const bool fast_ok  = ((gate.K & 31u) == 0u)
                       && ((reinterpret_cast<uintptr_t>(gate.d_w) & 15ULL) == 0ULL)
                       && ((reinterpret_cast<uintptr_t>(up.d_w)   & 15ULL) == 0ULL);
    Moe3DAcc<C> ag{}, au{};

    if (fast_ok) {
        const uint4* w4g = reinterpret_cast<const uint4*>(wgb);
        const uint4* w4u = reinterpret_cast<const uint4*>(wub);
        const uint32_t ng = gate.K >> 5u;
        for (uint32_t k0 = 0u; k0 < gate.K; k0 += 512u) {
            moe3d_coop_load_sx_f32<C, 16u, 32u, 36u>(s_x, x_base, s_slots, s0, cnt, top_k, gate.K, k0, false, tid);
            __syncthreads();
            const uint32_t g = (k0 >> 5u) + hw_lane;
            if (row < gate.N && g < ng) {
                const uint8_t sbg = g_compact
                    ? bloodengine::spark::w15b::be_compact_ue8m0_decode_from_row_u8(
                          gate.compact_s.payload, cg_off, cg_mode, cg_min_e, g)
                    : __ldg(&sgb[g]);
                const uint8_t sbu = u_compact
                    ? bloodengine::spark::w15b::be_compact_ue8m0_decode_from_row_u8(
                          up.compact_s.payload, cu_off, cu_mode, cu_min_e, g)
                    : __ldg(&sub[g]);
                moe3d_mxfp8_smem_step<C>(w4g, sbg, g, hw_lane, s_x, ag);
                moe3d_mxfp8_smem_step<C>(w4u, sbu, g, hw_lane, s_x, au);
            }
            __syncthreads();
        }
    } else if (row < gate.N) {
        const auto xo = moe3d_build_xoff<C>(s_slots, s0, cnt, top_k, gate.K, false);
        for (uint32_t c = hw_lane; c < gate.K; c += 16u) {
            const uint32_t g = c >> 5u;
            const uint8_t sbg = g_compact
                ? bloodengine::spark::w15b::be_compact_ue8m0_decode_from_row_u8(
                      gate.compact_s.payload, cg_off, cg_mode, cg_min_e, g)
                : __ldg(&sgb[g]);
            const uint8_t sbu = u_compact
                ? bloodengine::spark::w15b::be_compact_ue8m0_decode_from_row_u8(
                      up.compact_s.payload, cu_off, cu_mode, cu_min_e, g)
                : __ldg(&sub[g]);
            const float wg = fp8_e4m3_to_f32(__ldg(&wgb[c])) * decode_ue8m0_f32(sbg);
            const float wu = fp8_e4m3_to_f32(__ldg(&wub[c])) * decode_ue8m0_f32(sbu);
            #define MX8_GG(IDX, VFIELD, OFIELD) \
                { const float xv = (x_base + xo.OFIELD)[c]; ag.VFIELD = fmaf(wg, xv, ag.VFIELD); au.VFIELD = fmaf(wu, xv, au.VFIELD); }
            MOE3D_APPLY_C(C, MX8_GG);
            #undef MX8_GG
        }
    }

    if (row < gate.N) {
        #define MX8_GUST(IDX, VFIELD, OFIELD) \
            { \
                const float gv = moe3d_hw16_reduce_sum(ag.VFIELD); \
                const float uv = moe3d_hw16_reduce_sum(au.VFIELD); \
                if (hw_lane == 0u && s0 + (IDX) < cnt) { \
                    const uint32_t ms = s_slots[s0 + (IDX)]; \
                    act_out[static_cast<size_t>(ms) * gate.N + row] = moe3d_apply_act(gv, uv, act_kind, act_params); \
                } \
            }
        MOE3D_APPLY_C(C, MX8_GUST);
        #undef MX8_GUST
    }
}

template <class ActParams>
static __global__ __launch_bounds__(256, 2) void k_moe3d_gu_coop_mxfp8(
    Moe3DProj gate, Moe3DProj up,
    const Moe3DUniqueExp* __restrict__ d_uniq, const uint32_t* __restrict__ d_n_uniq,
    const int32_t*        __restrict__ top_ids,
    const float*          __restrict__ x_orig,
    float*                __restrict__ act_out,
    uint32_t top_k, uint32_t act_kind, ActParams act_params, uint32_t ep_start, uint32_t ep_end)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) float s_x[8][16][36];
    __shared__ uint16_t s_slots[16];

    const uint32_t tid     = threadIdx.x;
    const uint32_t hw      = tid >> 4u;
    const uint32_t hw_lane = tid & 15u;
    const uint32_t row     = blockIdx.x * 16u + hw;
    const uint32_t u       = blockIdx.y;

    uint32_t local_e = 0u, cnt = 0u;
    bool active = false;
    if (d_uniq) {
        if (u < *d_n_uniq) {
            const Moe3DUniqueExp& ue = d_uniq[u];
            local_e = ue.local_e;
            cnt     = ue.count;
            if (tid < 16u) s_slots[tid] = ue.slots[tid];
            active = true;
        }
    } else if (u < top_k) {
        const int32_t gid = top_ids[u];
        if (gid < static_cast<int32_t>(ep_start) || gid >= static_cast<int32_t>(ep_end)) {
            if (row < gate.N && hw_lane == 0u) act_out[static_cast<size_t>(u) * gate.N + row] = 0.0f;
        } else {
            local_e = static_cast<uint32_t>(gid) - ep_start;
            if (local_e >= gate.E || local_e >= up.E) {
                if (row < gate.N && hw_lane == 0u) act_out[static_cast<size_t>(u) * gate.N + row] = 0.0f;
            } else {
                cnt = 1u;
                if (tid == 0u) s_slots[0] = static_cast<uint16_t>(u);
                active = true;
            }
        }
    }
    if (active) {
        __syncthreads();
        for (uint32_t s0 = 0u; s0 < cnt; s0 += 8u) {
            const uint32_t rem = min(8u, cnt - s0);
            if (rem == 1u) {
                moe3d_mxfp8_gu_smem_run<1>(gate, up, local_e, row, hw_lane, tid, x_orig, s_slots, s0, cnt, top_k, act_out, act_kind, act_params, s_x);
            } else if (rem == 2u) {
                moe3d_mxfp8_gu_smem_run<2>(gate, up, local_e, row, hw_lane, tid, x_orig, s_slots, s0, cnt, top_k, act_out, act_kind, act_params, s_x);
            } else if (rem <= 4u) {
                moe3d_mxfp8_gu_smem_run<4>(gate, up, local_e, row, hw_lane, tid, x_orig, s_slots, s0, cnt, top_k, act_out, act_kind, act_params, s_x);
            } else {
                moe3d_mxfp8_gu_smem_run<8>(gate, up, local_e, row, hw_lane, tid, x_orig, s_slots, s0, cnt, top_k, act_out, act_kind, act_params, s_x);
            }
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 2) void k_moe3d_down_coop_mxfp8(
    Moe3DProj down,
    const Moe3DUniqueExp* __restrict__ d_uniq, const uint32_t* __restrict__ d_n_uniq,
    const int32_t*        __restrict__ top_ids, const float* __restrict__ top_w,
    const float*          __restrict__ act_orig,
    float*                __restrict__ dst_out,
    uint32_t top_k, uint32_t ep_start, uint32_t ep_end)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) float s_x[8][16][36];
    __shared__ uint16_t s_slots[16];

    const uint32_t tid     = threadIdx.x;
    const uint32_t hw      = tid >> 4u;
    const uint32_t hw_lane = tid & 15u;
    const uint32_t row     = blockIdx.x * 16u + hw;

    if (!d_uniq) {
        float tot = 0.0f;
        for (uint32_t slot = 0u; slot < top_k; ++slot) {
            const int32_t gid = top_ids[slot];
            if (gid < static_cast<int32_t>(ep_start) || gid >= static_cast<int32_t>(ep_end)) continue;
            const uint32_t le = static_cast<uint32_t>(gid) - ep_start;
            if (le >= down.E) continue;
            if (tid == 0u) s_slots[0] = static_cast<uint16_t>(slot);
            __syncthreads();
            const float dot = moe3d_mxfp8_smem_run<1>(down, le, row, hw_lane, tid, act_orig, s_slots, 0u, 1u, top_k, true, s_x).v0;
            if (row < down.N && hw_lane == 0u) tot = fmaf(dot, top_w[slot], tot);
        }
        if (row < down.N && hw_lane == 0u) dst_out[row] = tot;
    } else {
        const uint32_t u = blockIdx.y;
        if (u < *d_n_uniq) {
            const Moe3DUniqueExp& ue = d_uniq[u];
            const uint32_t local_e = ue.local_e;
            const uint32_t cnt     = ue.count;
            if (tid < 16u) s_slots[tid] = ue.slots[tid];
            __syncthreads();

            for (uint32_t s0 = 0u; s0 < cnt; s0 += 8u) {
                const uint32_t rem = min(8u, cnt - s0);
                if (rem == 1u) {
                    const auto dv = moe3d_mxfp8_smem_run<1>(down, local_e, row, hw_lane, tid, act_orig, s_slots, s0, cnt, top_k, true, s_x);
                    if (row < down.N && hw_lane == 0u) moe3d_store_slots_c<1>(dst_out, s_slots, s0, cnt, down.N, row, dv);
                } else if (rem == 2u) {
                    const auto dv = moe3d_mxfp8_smem_run<2>(down, local_e, row, hw_lane, tid, act_orig, s_slots, s0, cnt, top_k, true, s_x);
                    if (row < down.N && hw_lane == 0u) moe3d_store_slots_c<2>(dst_out, s_slots, s0, cnt, down.N, row, dv);
                } else if (rem <= 4u) {
                    const auto dv = moe3d_mxfp8_smem_run<4>(down, local_e, row, hw_lane, tid, act_orig, s_slots, s0, cnt, top_k, true, s_x);
                    if (row < down.N && hw_lane == 0u) moe3d_store_slots_c<4>(dst_out, s_slots, s0, cnt, down.N, row, dv);
                } else {
                    const auto dv = moe3d_mxfp8_smem_run<8>(down, local_e, row, hw_lane, tid, act_orig, s_slots, s0, cnt, top_k, true, s_x);
                    if (row < down.N && hw_lane == 0u) moe3d_store_slots_c<8>(dst_out, s_slots, s0, cnt, down.N, row, dv);
                }
            }
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* Wave 15B Persisting-L2 N-Slab Cooperative M=2..16 MXFP8 Down (strict 0-ULP vs k_moe3d_down_coop_mxfp8):
 * Processes output rows [n_start, n_start + cur_n) into compact L2-persisting `d_slab[n_mk, slab_stride_n]`. */
static __global__ __launch_bounds__(256, 2) void k_moe3d_down_coop_mxfp8_nslab(
    Moe3DProj down,
    const Moe3DUniqueExp* __restrict__ d_uniq, const uint32_t* __restrict__ d_n_uniq,
    const float*          __restrict__ act_orig,
    float*                __restrict__ d_slab,
    uint32_t top_k, uint32_t n_start, uint32_t cur_n, uint32_t slab_stride_n)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) float s_x[8][16][36];
    __shared__ uint16_t s_slots[16];

    const uint32_t tid       = threadIdx.x;
    const uint32_t hw        = tid >> 4u;
    const uint32_t hw_lane   = tid & 15u;
    const uint32_t local_row = blockIdx.x * 16u + hw;
    const uint32_t row       = n_start + local_row;
    const uint32_t u         = blockIdx.y;

    if (d_uniq != nullptr && u < *d_n_uniq && cur_n > 0u) {
        const Moe3DUniqueExp& ue = d_uniq[u];
        const uint32_t local_e = ue.local_e;
        const uint32_t cnt     = ue.count;
        if (tid < 16u) s_slots[tid] = ue.slots[tid];
        __syncthreads();

        const bool wr_ok = (local_row < cur_n) && (row < down.N) && (hw_lane == 0u);
        for (uint32_t s0 = 0u; s0 < cnt; s0 += 8u) {
            const uint32_t rem = min(8u, cnt - s0);
            if (rem == 1u) {
                const auto dv = moe3d_mxfp8_smem_run<1>(down, local_e, row, hw_lane, tid, act_orig, s_slots, s0, cnt, top_k, true, s_x);
                if (wr_ok) moe3d_store_slots_c<1>(d_slab, s_slots, s0, cnt, slab_stride_n, local_row, dv);
            } else if (rem == 2u) {
                const auto dv = moe3d_mxfp8_smem_run<2>(down, local_e, row, hw_lane, tid, act_orig, s_slots, s0, cnt, top_k, true, s_x);
                if (wr_ok) moe3d_store_slots_c<2>(d_slab, s_slots, s0, cnt, slab_stride_n, local_row, dv);
            } else if (rem <= 4u) {
                const auto dv = moe3d_mxfp8_smem_run<4>(down, local_e, row, hw_lane, tid, act_orig, s_slots, s0, cnt, top_k, true, s_x);
                if (wr_ok) moe3d_store_slots_c<4>(d_slab, s_slots, s0, cnt, slab_stride_n, local_row, dv);
            } else {
                const auto dv = moe3d_mxfp8_smem_run<8>(down, local_e, row, hw_lane, tid, act_orig, s_slots, s0, cnt, top_k, true, s_x);
                if (wr_ok) moe3d_store_slots_c<8>(d_slab, s_slots, s0, cnt, slab_stride_n, local_row, dv);
            }
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* Wave 15B Persisting-L2 N-Slab Deterministic Combine + Streaming `.cs` Flush (strict 0-ULP vs k_moe3d_combine_slots_m16). */
static __global__ __launch_bounds__(256, 4) void k_moe3d_combine_slots_m16_nslab(
    const float*   __restrict__ d_slab,   /* [M * top_k, slab_stride_n] (persisting L2) */
    const int32_t* __restrict__ top_ids,  /* [M, top_k] */
    const float*   __restrict__ top_w,    /* [M, top_k] */
    float*         __restrict__ y_out,    /* [M, H] (streaming .cs flush) */
    uint32_t M, uint32_t top_k, uint32_t H,
    uint32_t n_start, uint32_t cur_n, uint32_t slab_stride_n,
    uint32_t ep_start, uint32_t ep_end, uint32_t E_loc)
{
    BE_PDL_ENTRY();
    const uint32_t local_col = blockIdx.x * 256u + threadIdx.x;
    const uint32_t m         = blockIdx.y;
    const uint32_t gcol      = n_start + local_col;
    if (m < M && local_col < cur_n && gcol < H) {
        const size_t m_base = static_cast<size_t>(m) * top_k;
        float tot = 0.0f;
        for (uint32_t slot = 0u; slot < top_k; ++slot) {
            const size_t  ms  = m_base + slot;
            const int32_t gid = top_ids[ms];
            if (gid < static_cast<int32_t>(ep_start) || gid >= static_cast<int32_t>(ep_end)) continue;
            const uint32_t le = static_cast<uint32_t>(gid) - ep_start;
            if (le >= E_loc) continue;
            tot = fmaf(d_slab[ms * slab_stride_n + local_col], top_w[ms], tot);
        }
        bloodengine::spark::w15b::be_store_u32_cs(
            &y_out[static_cast<size_t>(m) * H + gcol], __float_as_uint(tot));
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* --- 6b. Cooperative M=1..16 AFFINE DP4A Q8-g64 (128 threads = 8 rows/CTA, 3-4 CTAs/SM, 0 spills, 0-ULP!) --- */
template <int BITS, class ActParams>
static __global__ __launch_bounds__(128, ((BITS == 4 || BITS == 6) ? 3 : 4)) void k_moe3d_gu_coop_affine_dp4a(
    Moe3DProj gate, Moe3DProj up,
    const Moe3DUniqueExp* __restrict__ d_uniq, const uint32_t* __restrict__ d_n_uniq,
    const int32_t*        __restrict__ top_ids,
    const int8_t*         __restrict__ x_q8,
    const float*          __restrict__ x_sc,
    const float*          __restrict__ x_sum32,
    float*                __restrict__ act_out,
    uint32_t top_k, uint32_t act_kind, ActParams act_params, uint32_t ep_start, uint32_t ep_end)
{
    BE_PDL_ENTRY();
    __shared__ uint16_t s_slots[16];
    __shared__ uint16_t s_rows[16];
    __shared__ float    s_gv[8][8];

    const uint32_t tid     = threadIdx.x;
    const uint32_t hw      = tid >> 4u;
    const uint32_t hw_lane = tid & 15u;
    const uint32_t row     = blockIdx.x * 8u + hw;
    const uint32_t u       = blockIdx.y;

    if (d_uniq) {
        if (u < *d_n_uniq) {
            const Moe3DUniqueExp& ue = d_uniq[u];
            const uint32_t local_e = ue.local_e;
            const uint32_t cnt     = ue.count;
            if (tid < 16u) {
                const uint16_t ms = ue.slots[tid];
                s_slots[tid] = ms;
                s_rows[tid]  = static_cast<uint16_t>(ms / top_k);
            }
            __syncthreads();
            if (row < gate.N) {
                const size_t erow_g = static_cast<size_t>(local_e) * gate.eff_stride_n() + gate.row_offset + row;
                const size_t erow_u = static_cast<size_t>(local_e) * up.eff_stride_n()   + up.row_offset   + row;

                constexpr uint32_t MAX_C = (BITS == 8) ? 4u : 8u;
                for (uint32_t s0 = 0u; s0 < cnt; s0 += MAX_C) {
                    const uint32_t rem = min(MAX_C, cnt - s0);
                    if (rem == 1u) {
                        const auto gv = moe3d_dot_aff_q8_direct_multi<1, BITS>(gate, erow_g, hw_lane, x_q8, x_sc, x_sum32, s_rows, s0, cnt);
                        if (hw_lane == 0u) moe3d_save_gv_c<1>(s_gv[hw], gv);
                        const auto uv = moe3d_dot_aff_q8_direct_multi<1, BITS>(up,   erow_u, hw_lane, x_q8, x_sc, x_sum32, s_rows, s0, cnt);
                        if (hw_lane == 0u) moe3d_store_gu_act_c<1>(act_out, s_slots, s0, cnt, gate.N, row, s_gv[hw], uv, act_kind, act_params);
                    } else if (rem == 2u) {
                        const auto gv = moe3d_dot_aff_q8_direct_multi<2, BITS>(gate, erow_g, hw_lane, x_q8, x_sc, x_sum32, s_rows, s0, cnt);
                        if (hw_lane == 0u) moe3d_save_gv_c<2>(s_gv[hw], gv);
                        const auto uv = moe3d_dot_aff_q8_direct_multi<2, BITS>(up,   erow_u, hw_lane, x_q8, x_sc, x_sum32, s_rows, s0, cnt);
                        if (hw_lane == 0u) moe3d_store_gu_act_c<2>(act_out, s_slots, s0, cnt, gate.N, row, s_gv[hw], uv, act_kind, act_params);
                    } else if (BITS == 8 || rem <= 4u) {
                        const auto gv = moe3d_dot_aff_q8_direct_multi<4, BITS>(gate, erow_g, hw_lane, x_q8, x_sc, x_sum32, s_rows, s0, cnt);
                        if (hw_lane == 0u) moe3d_save_gv_c<4>(s_gv[hw], gv);
                        const auto uv = moe3d_dot_aff_q8_direct_multi<4, BITS>(up,   erow_u, hw_lane, x_q8, x_sc, x_sum32, s_rows, s0, cnt);
                        if (hw_lane == 0u) moe3d_store_gu_act_c<4>(act_out, s_slots, s0, cnt, gate.N, row, s_gv[hw], uv, act_kind, act_params);
                    } else if constexpr (BITS != 8) {
                        const auto gv = moe3d_dot_aff_q8_direct_multi<8, BITS>(gate, erow_g, hw_lane, x_q8, x_sc, x_sum32, s_rows, s0, cnt);
                        if (hw_lane == 0u) moe3d_save_gv_c<8>(s_gv[hw], gv);
                        const auto uv = moe3d_dot_aff_q8_direct_multi<8, BITS>(up,   erow_u, hw_lane, x_q8, x_sc, x_sum32, s_rows, s0, cnt);
                        if (hw_lane == 0u) moe3d_store_gu_act_c<8>(act_out, s_slots, s0, cnt, gate.N, row, s_gv[hw], uv, act_kind, act_params);
                    }
                }
            }
        }
    } else if (u < top_k) {
        const int32_t gid = top_ids[u];
        if (gid < static_cast<int32_t>(ep_start) || gid >= static_cast<int32_t>(ep_end)) {
            if (row < gate.N && hw_lane == 0u) act_out[static_cast<size_t>(u) * gate.N + row] = 0.0f;
        } else {
            const uint32_t local_e = static_cast<uint32_t>(gid) - ep_start;
            if (local_e >= gate.E || local_e >= up.E) {
                if (row < gate.N && hw_lane == 0u) act_out[static_cast<size_t>(u) * gate.N + row] = 0.0f;
            } else {
                if (tid == 0u) s_rows[0] = 0u;
                __syncthreads();
                if (row < gate.N) {
                    const size_t erow_g = static_cast<size_t>(local_e) * gate.eff_stride_n() + gate.row_offset + row;
                    const size_t erow_u = static_cast<size_t>(local_e) * up.eff_stride_n()   + up.row_offset   + row;
                    const float gv = moe3d_dot_aff_q8_direct_multi<1, BITS>(gate, erow_g, hw_lane, x_q8, x_sc, x_sum32, s_rows, 0u, 1u).v0;
                    const float uv = moe3d_dot_aff_q8_direct_multi<1, BITS>(up,   erow_u, hw_lane, x_q8, x_sc, x_sum32, s_rows, 0u, 1u).v0;
                    if (hw_lane == 0u) act_out[static_cast<size_t>(u) * gate.N + row] = moe3d_apply_act(gv, uv, act_kind, act_params);
                }
            }
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

template <int BITS>
static __global__ __launch_bounds__(128, 4) void k_moe3d_down_coop_affine_dp4a(
    Moe3DProj down,
    const Moe3DUniqueExp* __restrict__ d_uniq, const uint32_t* __restrict__ d_n_uniq,
    const int32_t*        __restrict__ top_ids, const float* __restrict__ top_w,
    const int8_t*         __restrict__ act_q8,
    const float*          __restrict__ act_sc,
    const float*          __restrict__ act_sum32,
    float*                __restrict__ dst_out,
    uint32_t top_k, uint32_t ep_start, uint32_t ep_end)
{
    BE_PDL_ENTRY();
    __shared__ uint16_t s_slots[16];

    const uint32_t tid     = threadIdx.x;
    const uint32_t hw      = tid >> 4u;
    const uint32_t hw_lane = tid & 15u;
    const uint32_t row     = blockIdx.x * 8u + hw;

    if (!d_uniq) {
        if (tid < 16u) s_slots[tid] = static_cast<uint16_t>(tid);
        __syncthreads();
        if (row < down.N) {
            const uint32_t sn = down.eff_stride_n();
            float tot = 0.0f;
            for (uint32_t slot = 0u; slot < top_k; ++slot) {
                const int32_t gid = top_ids[slot];
                if (gid < static_cast<int32_t>(ep_start) || gid >= static_cast<int32_t>(ep_end)) continue;
                const uint32_t le = static_cast<uint32_t>(gid) - ep_start;
                if (le >= down.E) continue;
                const size_t erow = static_cast<size_t>(le) * sn + down.row_offset + row;
                const float dot = moe3d_dot_aff_q8_direct_multi<1, BITS>(down, erow, hw_lane, act_q8, act_sc, act_sum32, s_slots, slot, top_k).v0;
                if (hw_lane == 0u) tot = fmaf(dot, top_w[slot], tot);
            }
            if (hw_lane == 0u) dst_out[row] = tot;
        }
    } else {
        const uint32_t u = blockIdx.y;
        if (u < *d_n_uniq) {
            const Moe3DUniqueExp& ue = d_uniq[u];
            const uint32_t local_e = ue.local_e;
            const uint32_t cnt     = ue.count;
            if (tid < 16u) s_slots[tid] = ue.slots[tid];
            __syncthreads();
            if (row < down.N) {
                const size_t erow = static_cast<size_t>(local_e) * down.eff_stride_n() + down.row_offset + row;
                constexpr uint32_t MAX_C = (BITS == 8) ? 4u : 8u;
                for (uint32_t s0 = 0u; s0 < cnt; s0 += MAX_C) {
                    const uint32_t rem = min(MAX_C, cnt - s0);
                    if (rem == 1u) {
                        const auto dv = moe3d_dot_aff_q8_direct_multi<1, BITS>(down, erow, hw_lane, act_q8, act_sc, act_sum32, s_slots, s0, cnt);
                        if (hw_lane == 0u) moe3d_store_slots_c<1>(dst_out, s_slots, s0, cnt, down.N, row, dv);
                    } else if (rem == 2u) {
                        const auto dv = moe3d_dot_aff_q8_direct_multi<2, BITS>(down, erow, hw_lane, act_q8, act_sc, act_sum32, s_slots, s0, cnt);
                        if (hw_lane == 0u) moe3d_store_slots_c<2>(dst_out, s_slots, s0, cnt, down.N, row, dv);
                    } else if (BITS == 8 || rem <= 4u) {
                        const auto dv = moe3d_dot_aff_q8_direct_multi<4, BITS>(down, erow, hw_lane, act_q8, act_sc, act_sum32, s_slots, s0, cnt);
                        if (hw_lane == 0u) moe3d_store_slots_c<4>(dst_out, s_slots, s0, cnt, down.N, row, dv);
                    } else if constexpr (BITS != 8) {
                        const auto dv = moe3d_dot_aff_q8_direct_multi<8, BITS>(down, erow, hw_lane, act_q8, act_sc, act_sum32, s_slots, s0, cnt);
                        if (hw_lane == 0u) moe3d_store_slots_c<8>(dst_out, s_slots, s0, cnt, down.N, row, dv);
                    }
                }
            }
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* --- 6c. Cooperative M=1..16 JANGT (128 threads = 4 rows/CTA, 4 CTAs/SM, direct-L1 C=1..8, 0 spills, 0-ULP!) --- */
template <class ActParams>
static __global__ __launch_bounds__(128, 4) void k_moe3d_gu_coop_jangt(
    Moe3DProj gate, Moe3DProj up,
    const Moe3DUniqueExp* __restrict__ d_uniq, const uint32_t* __restrict__ d_n_uniq,
    const int32_t*        __restrict__ top_ids,
    const float*          __restrict__ x_orig,
    const float*          __restrict__ x_rot_g,
    const float*          __restrict__ x_rot_u,
    float*                __restrict__ act_out,
    uint32_t top_k, uint32_t act_kind, ActParams act_params, uint32_t ep_start, uint32_t ep_end)
{
    BE_PDL_ENTRY();
    __shared__ uint16_t s_slots[16];
    __shared__ uint16_t s_orig_rows[16];
    __shared__ float    s_gv[4][16];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    const uint32_t u    = blockIdx.y;
    const float*   xru  = x_rot_u ? x_rot_u : x_rot_g;
    const bool fast8    = ((gate.K & 7u) == 0u)
                       && ((reinterpret_cast<uintptr_t>(x_rot_g) & 15ULL) == 0ULL)
                       && ((reinterpret_cast<uintptr_t>(xru)     & 15ULL) == 0ULL);

    if (d_uniq) {
        if (u < *d_n_uniq) {
            const Moe3DUniqueExp& ue = d_uniq[u];
            const uint32_t local_e = ue.local_e;
            const uint32_t cnt     = ue.count;
            if (tid < 16u) {
                const uint16_t ms = ue.slots[tid];
                s_slots[tid]     = ms;
                s_orig_rows[tid] = static_cast<uint16_t>(ms / top_k);
            }
            __syncthreads();
            if (row < gate.N) {
                if (fast8) {
                    const size_t erow_g = static_cast<size_t>(local_e) * gate.eff_stride_n() + gate.row_offset + row;
                    for (uint32_t s0 = 0u; s0 < cnt; s0 += 8u) {
                        const uint32_t rem = min(8u, cnt - s0);
                        if (rem == 1u) {
                            const auto gv = moe3d_dot_jangt_direct_multi<1>(gate, local_e, erow_g, lane, x_orig, x_rot_g, s_orig_rows, s_slots, s0, cnt);
                            if (lane == 0u) moe3d_save_gv_c<1>(&s_gv[warp][s0], gv);
                        } else if (rem == 2u) {
                            const auto gv = moe3d_dot_jangt_direct_multi<2>(gate, local_e, erow_g, lane, x_orig, x_rot_g, s_orig_rows, s_slots, s0, cnt);
                            if (lane == 0u) moe3d_save_gv_c<2>(&s_gv[warp][s0], gv);
                        } else if (rem <= 4u) {
                            const auto gv = moe3d_dot_jangt_direct_multi<4>(gate, local_e, erow_g, lane, x_orig, x_rot_g, s_orig_rows, s_slots, s0, cnt);
                            if (lane == 0u) moe3d_save_gv_c<4>(&s_gv[warp][s0], gv);
                        } else {
                            const auto gv = moe3d_dot_jangt_direct_multi<8>(gate, local_e, erow_g, lane, x_orig, x_rot_g, s_orig_rows, s_slots, s0, cnt);
                            if (lane == 0u) moe3d_save_gv_c<8>(&s_gv[warp][s0], gv);
                        }
                    }
                    __syncwarp();
                    const size_t erow_u = static_cast<size_t>(local_e) * up.eff_stride_n() + up.row_offset + row;
                    const float* xru_f  = x_rot_u ? x_rot_u : x_rot_g;
                    for (uint32_t s0 = 0u; s0 < cnt; s0 += 8u) {
                        const uint32_t rem = min(8u, cnt - s0);
                        if (rem == 1u) {
                            const auto uv = moe3d_dot_jangt_direct_multi<1>(up, local_e, erow_u, lane, x_orig, xru_f, s_orig_rows, s_slots, s0, cnt);
                            if (lane == 0u) moe3d_store_gu_act_c<1>(act_out, s_slots, s0, cnt, gate.N, row, &s_gv[warp][s0], uv, act_kind, act_params);
                        } else if (rem == 2u) {
                            const auto uv = moe3d_dot_jangt_direct_multi<2>(up, local_e, erow_u, lane, x_orig, xru_f, s_orig_rows, s_slots, s0, cnt);
                            if (lane == 0u) moe3d_store_gu_act_c<2>(act_out, s_slots, s0, cnt, gate.N, row, &s_gv[warp][s0], uv, act_kind, act_params);
                        } else if (rem <= 4u) {
                            const auto uv = moe3d_dot_jangt_direct_multi<4>(up, local_e, erow_u, lane, x_orig, xru_f, s_orig_rows, s_slots, s0, cnt);
                            if (lane == 0u) moe3d_store_gu_act_c<4>(act_out, s_slots, s0, cnt, gate.N, row, &s_gv[warp][s0], uv, act_kind, act_params);
                        } else {
                            const auto uv = moe3d_dot_jangt_direct_multi<8>(up, local_e, erow_u, lane, x_orig, xru_f, s_orig_rows, s_slots, s0, cnt);
                            if (lane == 0u) moe3d_store_gu_act_c<8>(act_out, s_slots, s0, cnt, gate.N, row, &s_gv[warp][s0], uv, act_kind, act_params);
                        }
                    }
                } else {
                    const size_t erow_g = static_cast<size_t>(local_e) * gate.eff_stride_n() + gate.row_offset + row;
                    const size_t erow_u = static_cast<size_t>(local_e) * up.eff_stride_n()   + up.row_offset   + row;
                    for (uint32_t s0 = 0u; s0 < cnt; ++s0) {
                        const auto xo = moe3d_build_xoff<1>(s_slots, s0, cnt, top_k, gate.K, false);
                        const auto xr = moe3d_build_xoff<1>(s_slots, s0, cnt, top_k, gate.K, true);
                        const auto gv = moe3d_dot_jangt_generic_multi<1>(gate, local_e, erow_g, x_orig, xo, x_rot_g, xr, lane);
                        if (lane == 0u) moe3d_save_gv_c<1>(&s_gv[warp][0], gv);
                        const auto uv = moe3d_dot_jangt_generic_multi<1>(up,   local_e, erow_u, x_orig, xo, xru,     xr, lane);
                        if (lane == 0u) moe3d_store_gu_act_c<1>(act_out, s_slots, s0, cnt, gate.N, row, &s_gv[warp][0], uv, act_kind, act_params);
                    }
                }
            }
        }
    } else if (u < top_k) {
        const int32_t gid = top_ids[u];
        if (gid < static_cast<int32_t>(ep_start) || gid >= static_cast<int32_t>(ep_end)) {
            if (row < gate.N && lane == 0u) act_out[static_cast<size_t>(u) * gate.N + row] = 0.0f;
        } else {
            const uint32_t local_e = static_cast<uint32_t>(gid) - ep_start;
            if (local_e >= gate.E || local_e >= up.E) {
                if (row < gate.N && lane == 0u) act_out[static_cast<size_t>(u) * gate.N + row] = 0.0f;
            } else {
                if (tid == 0u) { s_slots[0] = static_cast<uint16_t>(u); s_orig_rows[0] = 0u; }
                __syncthreads();
                if (row < gate.N) {
                    const size_t erow_g = static_cast<size_t>(local_e) * gate.eff_stride_n() + gate.row_offset + row;
                    const size_t erow_u = static_cast<size_t>(local_e) * up.eff_stride_n()   + up.row_offset   + row;
                    float gv, uv;
                    if (fast8) {
                        gv = moe3d_dot_jangt_direct_multi<1>(gate, local_e, erow_g, lane, x_orig, x_rot_g, s_orig_rows, s_slots, 0u, 1u).v0;
                        uv = moe3d_dot_jangt_direct_multi<1>(up,   local_e, erow_u, lane, x_orig, xru,     s_orig_rows, s_slots, 0u, 1u).v0;
                    } else {
                        Moe3DXOff<1> xo{}, xr{}; xr.o0 = u * gate.K;
                        gv = moe3d_dot_jangt_generic_multi<1>(gate, local_e, erow_g, x_orig, xo, x_rot_g, xr, lane).v0;
                        uv = moe3d_dot_jangt_generic_multi<1>(up,   local_e, erow_u, x_orig, xo, xru,     xr, lane).v0;
                    }
                    if (lane == 0u) act_out[static_cast<size_t>(u) * gate.N + row] = moe3d_apply_act(gv, uv, act_kind, act_params);
                }
            }
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(128, 4) void k_moe3d_down_coop_jangt(
    Moe3DProj down,
    const Moe3DUniqueExp* __restrict__ d_uniq, const uint32_t* __restrict__ d_n_uniq,
    const int32_t*        __restrict__ top_ids, const float* __restrict__ top_w,
    const float*          __restrict__ act_orig,
    const float*          __restrict__ act_rot,
    float*                __restrict__ dst_out,
    uint32_t top_k, uint32_t ep_start, uint32_t ep_end)
{
    BE_PDL_ENTRY();
    __shared__ uint16_t s_slots[16];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    const float*   ar   = act_rot ? act_rot : act_orig;
    const bool fast8    = ((down.K & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(ar) & 15ULL) == 0ULL);

    if (!d_uniq) {
        if (tid < 16u) s_slots[tid] = static_cast<uint16_t>(tid);
        __syncthreads();
        if (row < down.N) {
            const uint32_t sn = down.eff_stride_n();
            float tot = 0.0f;
            for (uint32_t slot = 0u; slot < top_k; ++slot) {
                const int32_t gid = top_ids[slot];
                if (gid < static_cast<int32_t>(ep_start) || gid >= static_cast<int32_t>(ep_end)) continue;
                const uint32_t le = static_cast<uint32_t>(gid) - ep_start;
                if (le >= down.E) continue;
                const size_t erow = static_cast<size_t>(le) * sn + down.row_offset + row;
                float dot;
                if (fast8) {
                    dot = moe3d_dot_jangt_direct_multi<1>(down, le, erow, lane, act_orig, ar, s_slots, s_slots, slot, top_k).v0;
                } else {
                    Moe3DXOff<1> off{}; off.o0 = slot * down.K;
                    dot = moe3d_dot_jangt_generic_multi<1>(down, le, erow, act_orig, off, ar, off, lane).v0;
                }
                if (lane == 0u) tot = fmaf(dot, top_w[slot], tot);
            }
            if (lane == 0u) dst_out[row] = tot;
        }
    } else {
        const uint32_t u = blockIdx.y;
        if (u < *d_n_uniq) {
            const Moe3DUniqueExp& ue = d_uniq[u];
            const uint32_t local_e = ue.local_e;
            const uint32_t cnt     = ue.count;
            if (tid < 16u) s_slots[tid] = ue.slots[tid];
            __syncthreads();
            if (row < down.N) {
                const size_t erow = static_cast<size_t>(local_e) * down.eff_stride_n() + down.row_offset + row;
                if (fast8) {
                    for (uint32_t s0 = 0u; s0 < cnt; s0 += 8u) {
                        const uint32_t rem = min(8u, cnt - s0);
                        if (rem == 1u) {
                            const auto dv = moe3d_dot_jangt_direct_multi<1>(down, local_e, erow, lane, act_orig, ar, s_slots, s_slots, s0, cnt);
                            if (lane == 0u) moe3d_store_slots_c<1>(dst_out, s_slots, s0, cnt, down.N, row, dv);
                        } else if (rem == 2u) {
                            const auto dv = moe3d_dot_jangt_direct_multi<2>(down, local_e, erow, lane, act_orig, ar, s_slots, s_slots, s0, cnt);
                            if (lane == 0u) moe3d_store_slots_c<2>(dst_out, s_slots, s0, cnt, down.N, row, dv);
                        } else if (rem <= 4u) {
                            const auto dv = moe3d_dot_jangt_direct_multi<4>(down, local_e, erow, lane, act_orig, ar, s_slots, s_slots, s0, cnt);
                            if (lane == 0u) moe3d_store_slots_c<4>(dst_out, s_slots, s0, cnt, down.N, row, dv);
                        } else {
                            const auto dv = moe3d_dot_jangt_direct_multi<8>(down, local_e, erow, lane, act_orig, ar, s_slots, s_slots, s0, cnt);
                            if (lane == 0u) moe3d_store_slots_c<8>(dst_out, s_slots, s0, cnt, down.N, row, dv);
                        }
                    }
                } else {
                    for (uint32_t s0 = 0u; s0 < cnt; s0 += 4u) {
                        const auto off = moe3d_build_xoff<4>(s_slots, s0, cnt, top_k, down.K, true);
                        const auto dv  = moe3d_dot_jangt_generic_multi<4>(down, local_e, erow, act_orig, off, ar, off, lane);
                        if (lane == 0u) moe3d_store_slots_c<4>(dst_out, s_slots, s0, cnt, down.N, row, dv);
                    }
                }
            }
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* --- 6d. Cooperative M=1..16 JANGH2 (128 threads = 4 rows/CTA, 4 CTAs/SM, direct-L1 C=1..8, 0 spills, 0-ULP!) --- */
template <class ActParams>
static __global__ __launch_bounds__(128, 4) void k_moe3d_gu_coop_jangh2(
    Moe3DProj gate, Moe3DProj up,
    const Moe3DUniqueExp* __restrict__ d_uniq, const uint32_t* __restrict__ d_n_uniq,
    const int32_t*        __restrict__ top_ids,
    const float*          __restrict__ x_rot_g,
    const float*          __restrict__ x_rot_u,
    float*                __restrict__ act_out,
    uint32_t top_k, uint32_t act_kind, ActParams act_params, uint32_t ep_start, uint32_t ep_end)
{
    BE_PDL_ENTRY();
    __shared__ uint16_t s_slots[16];
    __shared__ uint16_t s_rows[16];
    __shared__ float    s_gv[4][8];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    const uint32_t u    = blockIdx.y;
    const float*   xru  = x_rot_u ? x_rot_u : x_rot_g;
    const bool fast2b   = (gate.bits == 2u) && (up.bits == 2u) && ((gate.K & 15u) == 0u)
                       && ((reinterpret_cast<uintptr_t>(x_rot_g) & 15ULL) == 0ULL)
                       && ((reinterpret_cast<uintptr_t>(xru)     & 15ULL) == 0ULL);

    if (d_uniq) {
        if (u < *d_n_uniq) {
            const Moe3DUniqueExp& ue = d_uniq[u];
            const uint32_t local_e = ue.local_e;
            const uint32_t cnt     = ue.count;
            if (tid < 16u) {
                const uint16_t ms = ue.slots[tid];
                s_slots[tid] = ms;
                s_rows[tid]  = static_cast<uint16_t>(ms / top_k);
            }
            __syncthreads();
            if (row < gate.N) {
                const size_t erow_g = static_cast<size_t>(local_e) * gate.eff_stride_n() + gate.row_offset + row;
                const size_t erow_u = static_cast<size_t>(local_e) * up.eff_stride_n()   + up.row_offset   + row;

                if (fast2b) {
                    for (uint32_t s0 = 0u; s0 < cnt; s0 += 8u) {
                        const uint32_t rem = min(8u, cnt - s0);
                        if (rem == 1u) {
                            const auto gv = moe3d_dot_jangh2_2b_direct_multi<1>(gate, erow_g, lane, x_rot_g, s_rows, s0, cnt);
                            if (lane == 0u) moe3d_save_gv_c<1>(s_gv[warp], gv);
                            const auto uv = moe3d_dot_jangh2_2b_direct_multi<1>(up,   erow_u, lane, xru,     s_rows, s0, cnt);
                            if (lane == 0u) moe3d_store_gu_act_c<1>(act_out, s_slots, s0, cnt, gate.N, row, s_gv[warp], uv, act_kind, act_params);
                        } else if (rem == 2u) {
                            const auto gv = moe3d_dot_jangh2_2b_direct_multi<2>(gate, erow_g, lane, x_rot_g, s_rows, s0, cnt);
                            if (lane == 0u) moe3d_save_gv_c<2>(s_gv[warp], gv);
                            const auto uv = moe3d_dot_jangh2_2b_direct_multi<2>(up,   erow_u, lane, xru,     s_rows, s0, cnt);
                            if (lane == 0u) moe3d_store_gu_act_c<2>(act_out, s_slots, s0, cnt, gate.N, row, s_gv[warp], uv, act_kind, act_params);
                        } else if (rem <= 4u) {
                            const auto gv = moe3d_dot_jangh2_2b_direct_multi<4>(gate, erow_g, lane, x_rot_g, s_rows, s0, cnt);
                            if (lane == 0u) moe3d_save_gv_c<4>(s_gv[warp], gv);
                            const auto uv = moe3d_dot_jangh2_2b_direct_multi<4>(up,   erow_u, lane, xru,     s_rows, s0, cnt);
                            if (lane == 0u) moe3d_store_gu_act_c<4>(act_out, s_slots, s0, cnt, gate.N, row, s_gv[warp], uv, act_kind, act_params);
                        } else {
                            const auto gv = moe3d_dot_jangh2_2b_direct_multi<8>(gate, erow_g, lane, x_rot_g, s_rows, s0, cnt);
                            if (lane == 0u) moe3d_save_gv_c<8>(s_gv[warp], gv);
                            const auto uv = moe3d_dot_jangh2_2b_direct_multi<8>(up,   erow_u, lane, xru,     s_rows, s0, cnt);
                            if (lane == 0u) moe3d_store_gu_act_c<8>(act_out, s_slots, s0, cnt, gate.N, row, s_gv[warp], uv, act_kind, act_params);
                        }
                    }
                } else {
                    for (uint32_t s0 = 0u; s0 < cnt; s0 += 4u) {
                        const auto xr = moe3d_build_xoff<4>(s_slots, s0, cnt, top_k, gate.K, false);
                        const auto gv = moe3d_dot_jangh2_generic_multi<4>(gate, erow_g, x_rot_g, xr, lane);
                        if (lane == 0u) moe3d_save_gv_c<4>(s_gv[warp], gv);
                        const auto uv = moe3d_dot_jangh2_generic_multi<4>(up,   erow_u, xru,     xr, lane);
                        if (lane == 0u) moe3d_store_gu_act_c<4>(act_out, s_slots, s0, cnt, gate.N, row, s_gv[warp], uv, act_kind, act_params);
                    }
                }
            }
        }
    } else if (u < top_k) {
        const int32_t gid = top_ids[u];
        if (gid < static_cast<int32_t>(ep_start) || gid >= static_cast<int32_t>(ep_end)) {
            if (row < gate.N && lane == 0u) act_out[static_cast<size_t>(u) * gate.N + row] = 0.0f;
        } else {
            const uint32_t local_e = static_cast<uint32_t>(gid) - ep_start;
            if (local_e >= gate.E || local_e >= up.E) {
                if (row < gate.N && lane == 0u) act_out[static_cast<size_t>(u) * gate.N + row] = 0.0f;
            } else {
                if (tid == 0u) s_rows[0] = 0u;
                __syncthreads();
                if (row < gate.N) {
                    const size_t erow_g = static_cast<size_t>(local_e) * gate.eff_stride_n() + gate.row_offset + row;
                    const size_t erow_u = static_cast<size_t>(local_e) * up.eff_stride_n()   + up.row_offset   + row;
                    float gv, uv;
                    if (fast2b) {
                        gv = moe3d_dot_jangh2_2b_direct_multi<1>(gate, erow_g, lane, x_rot_g, s_rows, 0u, 1u).v0;
                        uv = moe3d_dot_jangh2_2b_direct_multi<1>(up,   erow_u, lane, xru,     s_rows, 0u, 1u).v0;
                    } else {
                        Moe3DXOff<1> xr{};
                        gv = moe3d_dot_jangh2_generic_multi<1>(gate, erow_g, x_rot_g, xr, lane).v0;
                        uv = moe3d_dot_jangh2_generic_multi<1>(up,   erow_u, xru,     xr, lane).v0;
                    }
                    if (lane == 0u) act_out[static_cast<size_t>(u) * gate.N + row] = moe3d_apply_act(gv, uv, act_kind, act_params);
                }
            }
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(128, 4) void k_moe3d_down_coop_jangh2(
    Moe3DProj down,
    const Moe3DUniqueExp* __restrict__ d_uniq, const uint32_t* __restrict__ d_n_uniq,
    const int32_t*        __restrict__ top_ids, const float* __restrict__ top_w,
    const float*          __restrict__ act_rot,
    float*                __restrict__ dst_out,
    uint32_t top_k, uint32_t ep_start, uint32_t ep_end)
{
    BE_PDL_ENTRY();
    __shared__ uint16_t s_slots[16];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    const bool fast2b   = (down.bits == 2u) && ((down.K & 15u) == 0u)
                       && ((reinterpret_cast<uintptr_t>(act_rot) & 15ULL) == 0ULL);

    if (!d_uniq) {
        if (tid < 16u) s_slots[tid] = static_cast<uint16_t>(tid);
        __syncthreads();
        if (row < down.N) {
            const uint32_t sn = down.eff_stride_n();
            float tot = 0.0f;
            for (uint32_t slot = 0u; slot < top_k; ++slot) {
                const int32_t gid = top_ids[slot];
                if (gid < static_cast<int32_t>(ep_start) || gid >= static_cast<int32_t>(ep_end)) continue;
                const uint32_t le = static_cast<uint32_t>(gid) - ep_start;
                if (le >= down.E) continue;
                const size_t erow = static_cast<size_t>(le) * sn + down.row_offset + row;
                float dot;
                if (fast2b) {
                    dot = moe3d_dot_jangh2_2b_direct_multi<1>(down, erow, lane, act_rot, s_slots, slot, top_k).v0;
                } else {
                    Moe3DXOff<1> xr{}; xr.o0 = slot * down.K;
                    dot = moe3d_dot_jangh2_generic_multi<1>(down, erow, act_rot, xr, lane).v0;
                }
                if (lane == 0u) tot = fmaf(dot, top_w[slot], tot);
            }
            if (lane == 0u) dst_out[row] = tot;
        }
    } else {
        const uint32_t u = blockIdx.y;
        if (u < *d_n_uniq) {
            const Moe3DUniqueExp& ue = d_uniq[u];
            const uint32_t local_e = ue.local_e;
            const uint32_t cnt     = ue.count;
            if (tid < 16u) s_slots[tid] = ue.slots[tid];
            __syncthreads();
            if (row < down.N) {
                const size_t erow = static_cast<size_t>(local_e) * down.eff_stride_n() + down.row_offset + row;
                if (fast2b) {
                    for (uint32_t s0 = 0u; s0 < cnt; s0 += 8u) {
                        const uint32_t rem = min(8u, cnt - s0);
                        if (rem == 1u) {
                            const auto dv = moe3d_dot_jangh2_2b_direct_multi<1>(down, erow, lane, act_rot, s_slots, s0, cnt);
                            if (lane == 0u) moe3d_store_slots_c<1>(dst_out, s_slots, s0, cnt, down.N, row, dv);
                        } else if (rem == 2u) {
                            const auto dv = moe3d_dot_jangh2_2b_direct_multi<2>(down, erow, lane, act_rot, s_slots, s0, cnt);
                            if (lane == 0u) moe3d_store_slots_c<2>(dst_out, s_slots, s0, cnt, down.N, row, dv);
                        } else if (rem <= 4u) {
                            const auto dv = moe3d_dot_jangh2_2b_direct_multi<4>(down, erow, lane, act_rot, s_slots, s0, cnt);
                            if (lane == 0u) moe3d_store_slots_c<4>(dst_out, s_slots, s0, cnt, down.N, row, dv);
                        } else {
                            const auto dv = moe3d_dot_jangh2_2b_direct_multi<8>(down, erow, lane, act_rot, s_slots, s0, cnt);
                            if (lane == 0u) moe3d_store_slots_c<8>(dst_out, s_slots, s0, cnt, down.N, row, dv);
                        }
                    }
                } else {
                    for (uint32_t s0 = 0u; s0 < cnt; s0 += 4u) {
                        const auto xr = moe3d_build_xoff<4>(s_slots, s0, cnt, top_k, down.K, true);
                        const auto dv = moe3d_dot_jangh2_generic_multi<4>(down, erow, act_rot, xr, lane);
                        if (lane == 0u) moe3d_store_slots_c<4>(dst_out, s_slots, s0, cnt, down.N, row, dv);
                    }
                }
            }
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* --- 6e. Cooperative M=1..16 AFFINE FP32 fallback (2b/3b/exotic gs, C in {1,2,4}, 0 spills!) --- */
template <class ActParams>
static __global__ __launch_bounds__(128, 4) void k_moe3d_gu_coop_affine_f32(
    Moe3DProj gate, Moe3DProj up,
    const Moe3DUniqueExp* __restrict__ d_uniq, const uint32_t* __restrict__ d_n_uniq,
    const int32_t*        __restrict__ top_ids,
    const float*          __restrict__ x_orig,
    float*                __restrict__ act_out,
    uint32_t top_k, uint32_t act_kind, ActParams act_params, uint32_t ep_start, uint32_t ep_end)
{
    BE_PDL_ENTRY();
    __shared__ uint16_t s_slots[16];
    __shared__ float    s_gv[4][4];
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    const uint32_t u    = blockIdx.y;

    uint32_t local_e = 0u, cnt = 0u;
    bool active = false;
    if (d_uniq) {
        if (u < *d_n_uniq) {
            const Moe3DUniqueExp& ue = d_uniq[u];
            local_e = ue.local_e;
            cnt     = ue.count;
            if (tid < 16u) s_slots[tid] = ue.slots[tid];
            active = true;
        }
    } else if (u < top_k) {
        const int32_t gid = top_ids[u];
        if (gid < static_cast<int32_t>(ep_start) || gid >= static_cast<int32_t>(ep_end)) {
            if (row < gate.N && lane == 0u) act_out[static_cast<size_t>(u) * gate.N + row] = 0.0f;
        } else {
            local_e = static_cast<uint32_t>(gid) - ep_start;
            if (local_e >= gate.E || local_e >= up.E) {
                if (row < gate.N && lane == 0u) act_out[static_cast<size_t>(u) * gate.N + row] = 0.0f;
            } else {
                cnt = 1u;
                if (tid == 0u) s_slots[0] = static_cast<uint16_t>(u);
                active = true;
            }
        }
    }
    if (active) {
        __syncthreads();
        if (row < gate.N) {
            const size_t erow_g = static_cast<size_t>(local_e) * gate.eff_stride_n() + gate.row_offset + row;
            const size_t erow_u = static_cast<size_t>(local_e) * up.eff_stride_n()   + up.row_offset   + row;
            for (uint32_t s0 = 0u; s0 < cnt; s0 += 4u) {
                const uint32_t rem = min(4u, cnt - s0);
                if (rem == 1u) {
                    const auto xo = moe3d_build_xoff<1>(s_slots, s0, cnt, top_k, gate.K, false);
                    const auto gv = moe3d_dot_affine_f32_row_multi<1>(gate, erow_g, x_orig, xo, lane);
                    if (lane == 0u) moe3d_save_gv_c<1>(s_gv[warp], gv);
                    const auto uv = moe3d_dot_affine_f32_row_multi<1>(up,   erow_u, x_orig, xo, lane);
                    if (lane == 0u) moe3d_store_gu_act_c<1>(act_out, s_slots, s0, cnt, gate.N, row, s_gv[warp], uv, act_kind, act_params);
                } else if (rem == 2u) {
                    const auto xo = moe3d_build_xoff<2>(s_slots, s0, cnt, top_k, gate.K, false);
                    const auto gv = moe3d_dot_affine_f32_row_multi<2>(gate, erow_g, x_orig, xo, lane);
                    if (lane == 0u) moe3d_save_gv_c<2>(s_gv[warp], gv);
                    const auto uv = moe3d_dot_affine_f32_row_multi<2>(up,   erow_u, x_orig, xo, lane);
                    if (lane == 0u) moe3d_store_gu_act_c<2>(act_out, s_slots, s0, cnt, gate.N, row, s_gv[warp], uv, act_kind, act_params);
                } else {
                    const auto xo = moe3d_build_xoff<4>(s_slots, s0, cnt, top_k, gate.K, false);
                    const auto gv = moe3d_dot_affine_f32_row_multi<4>(gate, erow_g, x_orig, xo, lane);
                    if (lane == 0u) moe3d_save_gv_c<4>(s_gv[warp], gv);
                    const auto uv = moe3d_dot_affine_f32_row_multi<4>(up,   erow_u, x_orig, xo, lane);
                    if (lane == 0u) moe3d_store_gu_act_c<4>(act_out, s_slots, s0, cnt, gate.N, row, s_gv[warp], uv, act_kind, act_params);
                }
            }
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(128, 4) void k_moe3d_down_coop_affine_f32(
    Moe3DProj down,
    const Moe3DUniqueExp* __restrict__ d_uniq, const uint32_t* __restrict__ d_n_uniq,
    const int32_t*        __restrict__ top_ids, const float* __restrict__ top_w,
    const float*          __restrict__ act_orig,
    float*                __restrict__ dst_out,
    uint32_t top_k, uint32_t ep_start, uint32_t ep_end)
{
    BE_PDL_ENTRY();
    __shared__ uint16_t s_slots[16];
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;

    if (!d_uniq) {
        if (row < down.N) {
            const uint32_t sn = down.eff_stride_n();
            float tot = 0.0f;
            for (uint32_t slot = 0u; slot < top_k; ++slot) {
                const int32_t gid = top_ids[slot];
                if (gid < static_cast<int32_t>(ep_start) || gid >= static_cast<int32_t>(ep_end)) continue;
                const uint32_t le = static_cast<uint32_t>(gid) - ep_start;
                if (le >= down.E) continue;
                const size_t erow = static_cast<size_t>(le) * sn + down.row_offset + row;
                Moe3DXOff<1> off{}; off.o0 = slot * down.K;
                const float dot = moe3d_dot_affine_f32_row_multi<1>(down, erow, act_orig, off, lane).v0;
                if (lane == 0u) tot = fmaf(dot, top_w[slot], tot);
            }
            if (lane == 0u) dst_out[row] = tot;
        }
    } else {
        const uint32_t u = blockIdx.y;
        if (u < *d_n_uniq) {
            const Moe3DUniqueExp& ue = d_uniq[u];
            const uint32_t local_e = ue.local_e;
            const uint32_t cnt     = ue.count;
            if (tid < 16u) s_slots[tid] = ue.slots[tid];
            __syncthreads();
            if (row < down.N) {
                const size_t erow = static_cast<size_t>(local_e) * down.eff_stride_n() + down.row_offset + row;
                for (uint32_t s0 = 0u; s0 < cnt; s0 += 4u) {
                    const uint32_t rem = min(4u, cnt - s0);
                    if (rem == 1u) {
                        const auto off = moe3d_build_xoff<1>(s_slots, s0, cnt, top_k, down.K, true);
                        const auto dv  = moe3d_dot_affine_f32_row_multi<1>(down, erow, act_orig, off, lane);
                        if (lane == 0u) moe3d_store_slots_c<1>(dst_out, s_slots, s0, cnt, down.N, row, dv);
                    } else if (rem == 2u) {
                        const auto off = moe3d_build_xoff<2>(s_slots, s0, cnt, top_k, down.K, true);
                        const auto dv  = moe3d_dot_affine_f32_row_multi<2>(down, erow, act_orig, off, lane);
                        if (lane == 0u) moe3d_store_slots_c<2>(dst_out, s_slots, s0, cnt, down.N, row, dv);
                    } else {
                        const auto off = moe3d_build_xoff<4>(s_slots, s0, cnt, top_k, down.K, true);
                        const auto dv  = moe3d_dot_affine_f32_row_multi<4>(down, erow, act_orig, off, lane);
                        if (lane == 0u) moe3d_store_slots_c<4>(dst_out, s_slots, s0, cnt, down.N, row, dv);
                    }
                }
            }
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* --- 6g. Native Stacked 3D EXL3 MoE (M=1..16 Law-7 0-ULP, >= 230 GB/s, clamp_lim, ascending-k!) --- */

static __device__ __forceinline__ uint4 moe3d_exl3_ld_u4(const uint4* base, size_t idx) {
    return load_u4_l1_noalloc(base, idx);
}

static __device__ __forceinline__ uint4 moe3d_exl3_ld_u4_l256(const uint4* base, size_t idx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint4 out;
    const void* addr = static_cast<const void*>(base + idx);
    asm("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w) : "l"(addr));
    return out;
#else
    return __ldg(base + idx);
#endif
}

static __device__ __forceinline__ uint16_t moe3d_exl3_ld_u16(const uint16_t* base, size_t idx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint16_t out;
    asm("ld.global.nc.L1::no_allocate.u16 %0, [%1];"
        : "=h"(out) : "l"(base + idx));
    return out;
#else
    return __ldg(base + idx);
#endif
}

static __device__ __forceinline__ float moe3d_exl3_fp16_to_f32(uint16_t bits) {
    __half h;
    memcpy(&h, &bits, sizeof(uint16_t));
    return __half2float(h);
}

static __device__ __forceinline__ float moe3d_exl3_decode_codebook(uint16_t state, uint32_t variant) {
    const uint32_t x = static_cast<uint32_t>(state);
    if (variant == 2u) {
        const uint32_t p = x * 0x83dcd12du;
        const uint32_t biased_bits = __dp4a(p, 0x01010101u, 0x4B000000u);
        const float v = fmaf(__uint_as_float(biased_bits), 0.00676727294921875f, -56771.453125f);
        return __half2float(__float2half_rn(v));
    }
    const uint32_t p = (variant == 0u) ? (x * 89226354u + 64248484u) : (x * 0xcbac1fedu);
    const uint32_t h = (p & 0x8fff8fffu) ^ 0x3b603b60u;
    const float f0 = moe3d_exl3_fp16_to_f32(static_cast<uint16_t>(h & 0xFFFFu));
    const float f1 = moe3d_exl3_fp16_to_f32(static_cast<uint16_t>(h >> 16u));
    return __half2float(__float2half_rn(f0 + f1));
}

/* Zero-I2F pairwise cvt.rn.f16x2.f32 pure-register decode for EXL3 VARIANT == 2 (MUL1) */
static __device__ __forceinline__ void moe3d_exl3_decode_mul1_pair(
    uint16_t st0, uint16_t st1, float& w0, float& w1)
{
    const uint32_t b0 = __dp4a(static_cast<uint32_t>(st0) * 0x83dcd12du, 0x01010101u, 0x4B000000u);
    const uint32_t b1 = __dp4a(static_cast<uint32_t>(st1) * 0x83dcd12du, 0x01010101u, 0x4B000000u);
    const float v0 = fmaf(__uint_as_float(b0), 0.00676727294921875f, -56771.453125f);
    const float v1 = fmaf(__uint_as_float(b1), 0.00676727294921875f, -56771.453125f);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t pk;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(pk) : "f"(v0), "f"(v1));
    w0 = moe3d_exl3_fp16_to_f32(static_cast<uint16_t>(pk & 0xFFFFu));
    w1 = moe3d_exl3_fp16_to_f32(static_cast<uint16_t>(pk >> 16u));
#else
    w0 = __half2float(__float2half_rn(v0));
    w1 = __half2float(__float2half_rn(v1));
#endif
}

static __device__ __forceinline__ void moe3d_exl3_decode_lane8_bits8_word_mul1(
    uint32_t w_curr, uint32_t lane, float (&w)[8])
{
    const uint32_t w_prev = __shfl_sync(0xffffffffu, w_curr, static_cast<int>((lane - 1u) & 31u));
    moe3d_exl3_decode_mul1_pair(
        static_cast<uint16_t>(__funnelshift_l(w_curr, w_prev, 20u) >> 16u),
        static_cast<uint16_t>(__funnelshift_l(w_curr, w_prev, 24u) >> 16u), w[0], w[1]);
    moe3d_exl3_decode_mul1_pair(
        static_cast<uint16_t>(__funnelshift_l(w_curr, w_prev, 28u) >> 16u),
        static_cast<uint16_t>(w_curr >> 16u), w[2], w[3]);
    moe3d_exl3_decode_mul1_pair(
        static_cast<uint16_t>((w_curr >> 12u) & 0xFFFFu),
        static_cast<uint16_t>((w_curr >>  8u) & 0xFFFFu), w[4], w[5]);
    moe3d_exl3_decode_mul1_pair(
        static_cast<uint16_t>((w_curr >>  4u) & 0xFFFFu),
        static_cast<uint16_t>(w_curr & 0xFFFFu), w[6], w[7]);
}

static __device__ __forceinline__ void moe3d_exl3_decode_lane8_bits8_word(
    uint32_t w_curr, uint32_t lane, uint32_t variant, float (&w)[8])
{
    const uint32_t w_prev = __shfl_sync(0xffffffffu, w_curr, static_cast<int>((lane - 1u) & 31u));
    w[0] = moe3d_exl3_decode_codebook(static_cast<uint16_t>(__funnelshift_l(w_curr, w_prev, 20u) >> 16u), variant);
    w[1] = moe3d_exl3_decode_codebook(static_cast<uint16_t>(__funnelshift_l(w_curr, w_prev, 24u) >> 16u), variant);
    w[2] = moe3d_exl3_decode_codebook(static_cast<uint16_t>(__funnelshift_l(w_curr, w_prev, 28u) >> 16u), variant);
    w[3] = moe3d_exl3_decode_codebook(static_cast<uint16_t>(w_curr >> 16u), variant);
    w[4] = moe3d_exl3_decode_codebook(static_cast<uint16_t>((w_curr >> 12u) & 0xFFFFu), variant);
    w[5] = moe3d_exl3_decode_codebook(static_cast<uint16_t>((w_curr >>  8u) & 0xFFFFu), variant);
    w[6] = moe3d_exl3_decode_codebook(static_cast<uint16_t>((w_curr >>  4u) & 0xFFFFu), variant);
    w[7] = moe3d_exl3_decode_codebook(static_cast<uint16_t>(w_curr & 0xFFFFu), variant);
}

template <uint32_t BITS2_SPEC>
static __device__ __forceinline__ void moe3d_exl3_extract_states8_from_smem(
    const uint32_t* __restrict__ st_p,
    uint32_t wi0, uint32_t wi1, uint32_t wi2, uint32_t wi3,
    uint32_t bit0,
    uint16_t (&st)[8])
{
    const uint32_t w0   = st_p[wi0];
    const uint32_t w1   = st_p[wi1];
    const uint32_t win0 = __funnelshift_l(w1, w0, bit0);
    if constexpr (BITS2_SPEC <= 4u) {
        (void)wi2; (void)wi3;
        constexpr uint32_t d0 = ((1u * BITS2_SPEC) >> 1u) - (BITS2_SPEC >> 1u);
        constexpr uint32_t d1 = ((2u * BITS2_SPEC) >> 1u) - (BITS2_SPEC >> 1u);
        constexpr uint32_t d2 = ((3u * BITS2_SPEC) >> 1u) - (BITS2_SPEC >> 1u);
        constexpr uint32_t d3 = ((4u * BITS2_SPEC) >> 1u) - (BITS2_SPEC >> 1u);
        constexpr uint32_t d4 = ((5u * BITS2_SPEC) >> 1u) - (BITS2_SPEC >> 1u);
        constexpr uint32_t d5 = ((6u * BITS2_SPEC) >> 1u) - (BITS2_SPEC >> 1u);
        constexpr uint32_t d6 = ((7u * BITS2_SPEC) >> 1u) - (BITS2_SPEC >> 1u);
        constexpr uint32_t d7 = ((8u * BITS2_SPEC) >> 1u) - (BITS2_SPEC >> 1u);
        st[0] = static_cast<uint16_t>(win0 >> (16u - d0));
        st[1] = static_cast<uint16_t>(win0 >> (16u - d1));
        st[2] = static_cast<uint16_t>(win0 >> (16u - d2));
        st[3] = static_cast<uint16_t>(win0 >> (16u - d3));
        st[4] = static_cast<uint16_t>(win0 >> (16u - d4));
        st[5] = static_cast<uint16_t>(win0 >> (16u - d5));
        st[6] = static_cast<uint16_t>(win0 >> (16u - d6));
        st[7] = static_cast<uint16_t>(win0 >> (16u - d7));
    } else {
        const uint32_t w2   = st_p[wi2];
        const uint32_t win1 = __funnelshift_l(w2, w1, bit0);
        const uint32_t win2 = (BITS2_SPEC > 12u) ? __funnelshift_l(st_p[wi3], w2, bit0) : 0u;
        auto pick = [&](auto j_tag) -> uint16_t {
            constexpr uint32_t j = decltype(j_tag)::value;
            constexpr uint32_t d = (((j + 1u) * BITS2_SPEC) >> 1u) - (BITS2_SPEC >> 1u);
            if constexpr (d <= 16u)      return static_cast<uint16_t>(win0 >> (16u - d));
            else if constexpr (d < 32u)  return static_cast<uint16_t>(__funnelshift_l(win1, win0, d) >> 16u);
            else if constexpr (d <= 48u) return static_cast<uint16_t>(win1 >> (48u - d));
            else                         return static_cast<uint16_t>(__funnelshift_l(win2, win1, d - 32u) >> 16u);
        };
        st[0] = pick(std::integral_constant<uint32_t, 0u>{});
        st[1] = pick(std::integral_constant<uint32_t, 1u>{});
        st[2] = pick(std::integral_constant<uint32_t, 2u>{});
        st[3] = pick(std::integral_constant<uint32_t, 3u>{});
        st[4] = pick(std::integral_constant<uint32_t, 4u>{});
        st[5] = pick(std::integral_constant<uint32_t, 5u>{});
        st[6] = pick(std::integral_constant<uint32_t, 6u>{});
        st[7] = pick(std::integral_constant<uint32_t, 7u>{});
    }
}

static __device__ __forceinline__ void moe3d_exl3_decode_lane8_generic(
    const uint16_t* __restrict__ tile_u16,
    uint32_t*       __restrict__ s_ring,
    uint32_t lane, uint32_t bits2, uint32_t variant, float (&w)[8])
{
    const uint32_t n_u32     = bits2 << 2u;
    const uint32_t ring_bits = bits2 << 7u;
    if ((reinterpret_cast<uintptr_t>(tile_u16) & 15ULL) == 0ULL) {
        if (lane < bits2) {
            const uint4 v = moe3d_exl3_ld_u4(reinterpret_cast<const uint4*>(tile_u16), lane);
            const uint32_t o = lane << 2u;
            s_ring[o + 0u] = v.x; s_ring[o + 1u] = v.y; s_ring[o + 2u] = v.z; s_ring[o + 3u] = v.w;
        }
    } else if ((reinterpret_cast<uintptr_t>(tile_u16) & 3ULL) == 0ULL) {
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(tile_u16);
        for (uint32_t i = lane; i < n_u32; i += 32u) s_ring[i] = load_u32_l1_noalloc(p32, i);
    } else {
        for (uint32_t i = lane; i < n_u32; i += 32u) {
            const uint32_t lo = static_cast<uint32_t>(moe3d_exl3_ld_u16(tile_u16, (i << 1u) + 0u));
            const uint32_t hi = static_cast<uint32_t>(moe3d_exl3_ld_u16(tile_u16, (i << 1u) + 1u));
            s_ring[i] = lo | (hi << 16u);
        }
    }
    __syncwarp();
    if (lane == 0u) s_ring[n_u32] = s_ring[0];
    __syncwarp();

    const uint32_t i_base = lane << 3u;
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t end   = ((i_base + j + 1u) * bits2) >> 1u;
        const uint32_t start = (end >= 16u) ? (end - 16u) : (end + ring_bits - 16u);
        const uint32_t wi    = start >> 5u;
        const uint32_t bit   = start & 31u;
        const uint16_t st    = static_cast<uint16_t>(__funnelshift_l(s_ring[wi + 1u], s_ring[wi], bit) >> 16u);
        w[j] = moe3d_exl3_decode_codebook(st, variant);
    }
    __syncwarp();
}

static __device__ __forceinline__ float moe3d_exl3_fwht128_warp(float v, uint32_t lane) {
    #pragma unroll
    for (uint32_t st = 1u; st < 32u; st <<= 1u) {
        const float partner = __shfl_xor_sync(0xffffffffu, v, static_cast<int>(st));
        v = ((lane & st) == 0u) ? (v + partner) : (partner - v);
    }
    return v;
}

static __device__ __forceinline__ float moe3d_exl3_fwht128_cross(const float* s_buf128, uint32_t ltid) {
    const uint32_t lw   = ltid >> 5u;
    const uint32_t lane = ltid & 31u;
    const float x0 = s_buf128[lane];
    const float x1 = s_buf128[32u + lane];
    const float x2 = s_buf128[64u + lane];
    const float x3 = s_buf128[96u + lane];
    const float a  = ((lw & 1u) != 0u) ? (x0 - x1) : (x0 + x1);
    const float b  = ((lw & 1u) != 0u) ? (x2 - x3) : (x2 + x3);
    return ((lw & 2u) != 0u) ? (a - b) : (a + b);
}

/* Input 7-stage FWHT-128 + optional shared or per-expert su scale for MOE3D_EXL3 */
static __global__ __launch_bounds__(128, 8) void k_moe3d_exl3_fwht128_in(
    const float*   __restrict__ x_in,
    const float*   __restrict__ d_su,
    const int32_t* __restrict__ top_ids,
    float*         __restrict__ x_rot,
    uint32_t M, uint32_t top_k, uint32_t K_in, uint32_t K_pad,
    uint32_t E_loc, uint32_t ep_start, uint32_t ep_end,
    uint32_t per_slot_in, uint32_t su_per_expert)
{
    BE_PDL_ENTRY();
    __shared__ float s_buf[128];
    const uint32_t blk   = blockIdx.x;
    const uint32_t row_y = blockIdx.y;
    const uint32_t tid   = threadIdx.x;
    const uint32_t lane  = tid & 31u;
    const uint32_t d     = (blk << 7u) + tid;
    const uint32_t n_rows = (per_slot_in != 0u || su_per_expert != 0u) ? (M * top_k) : M;

    if (row_y < n_rows && (blk << 7u) < K_pad) {
        bool active = true;
        uint32_t le = 0u;
        if (su_per_expert != 0u) {
            const int32_t gid = top_ids[row_y];
            if (gid < static_cast<int32_t>(ep_start) || gid >= static_cast<int32_t>(ep_end)) {
                active = false;
            } else {
                le = static_cast<uint32_t>(gid) - ep_start;
                if (le >= E_loc) active = false;
            }
        }
        float v = 0.0f;
        if (active && d < K_in) {
            const uint32_t src_row = (per_slot_in != 0u)
                ? row_y
                : ((su_per_expert != 0u) ? (row_y / top_k) : row_y);
            v = __ldg(&x_in[static_cast<size_t>(src_row) * K_in + d]);
            if (d_su != nullptr) {
                const size_t su_idx = (su_per_expert != 0u)
                    ? (static_cast<size_t>(le) * K_in + d)
                    : static_cast<size_t>(d);
                v *= __ldg(&d_su[su_idx]);
            }
        }
        s_buf[tid] = moe3d_exl3_fwht128_warp(v, lane);
        __syncthreads();
        x_rot[static_cast<size_t>(row_y) * K_pad + d] = moe3d_exl3_fwht128_cross(s_buf, tid);
    }
    BE_PDL_TAIL();
}

/* M == 1 (Single-Slot per CTA) Fused Stacked 3D EXL3 Gate+Up+FWHT-128+SwiGLU(+optional fused Down su+FWHT-128!) */
template <uint32_t BITS2_SPEC, class ActParams>
static __global__ __launch_bounds__(256, (BITS2_SPEC == 0u || BITS2_SPEC >= 12u) ? 2 : 3)
void k_moe3d_gu_coop_exl3_m1(
    Moe3DProj gate, Moe3DProj up,
    const int32_t* __restrict__ top_ids,
    const float*   __restrict__ x_rot_g,
    const float*   __restrict__ x_rot_u,
    float*         __restrict__ act_out,
    const float*   __restrict__ down_su,
    uint32_t       down_su_per_expert,
    float*         __restrict__ act_rot_out,
    uint32_t top_k, uint32_t act_kind, ActParams act_params,
    uint32_t ep_start, uint32_t ep_end)
{
    BE_PDL_ENTRY();
    const uint32_t tn_base = blockIdx.x << 3u; /* 8 tn tiles = 128 cols = 1 FWHT-128 block */
    const uint32_t ms      = blockIdx.y;
    const uint32_t K_pad   = gate.eff_exl3_k_pad();
    const uint32_t N_pad   = gate.eff_exl3_n_pad();
    const uint32_t tk      = K_pad >> 4u;
    const uint32_t tn      = N_pad >> 4u;
    const uint32_t tid     = threadIdx.x;
    const uint32_t warp    = tid >> 5u;
    const uint32_t tg      = warp >> 2u;
    const uint32_t kw      = warp & 3u;
    const uint32_t lane    = tid & 31u;
    const uint32_t k_off   = (lane & 3u) << 1u;
    const uint32_t bits2   = gate.eff_exl3_bits2();
    const uint32_t variant = gate.exl3_variant;

    const bool valid_cta = (ms < top_k && tn_base < tn);
    uint32_t local_e = 0u;
    bool active_e = false;
    if (valid_cta) {
        const int32_t gid = top_ids[ms];
        if (gid >= static_cast<int32_t>(ep_start) && gid < static_cast<int32_t>(ep_end)) {
            local_e = static_cast<uint32_t>(gid) - ep_start;
            active_e = (local_e < gate.E && local_e < up.E);
        }
    }

    if constexpr (BITS2_SPEC == 0u) {
        __shared__ __align__(16) union {
            uint32_t ring[8][65];
            struct { float red_g[8][4][17]; float red_u[8][4][17]; } r;
            float fwht[2][128];
        } s_mem;

        if (valid_cta) {
            const uint32_t d = (tn_base << 4u) + (tid & 127u);
            if (!active_e) {
                if ((tid >> 7u) == 0u) {
                    if (d < gate.N && act_out != nullptr) act_out[static_cast<size_t>(ms) * gate.N + d] = 0.0f;
                    if (act_rot_out != nullptr) act_rot_out[static_cast<size_t>(ms) * N_pad + d] = 0.0f;
                }
            } else {
                const uint32_t words = bits2 << 3u;
                const size_t exp_stride_u16 = gate.eff_exl3_expert_u16_stride();
                const uint16_t* tg_base = reinterpret_cast<const uint16_t*>(gate.d_w) + static_cast<size_t>(local_e) * exp_stride_u16;
                const uint16_t* tu_base = reinterpret_cast<const uint16_t*>(up.d_w)   + static_cast<size_t>(local_e) * exp_stride_u16;
                const size_t tile_stride_u16 = static_cast<size_t>(tn) * words;
                const float* xmg = x_rot_g + static_cast<size_t>(gate.exl3_su_per_expert ? ms : 0u) * K_pad;
                const float* xmu = (x_rot_u ? x_rot_u : x_rot_g) + static_cast<size_t>(up.exl3_su_per_expert ? ms : 0u) * K_pad;

                float ag0[4], ag1[4], au0[4], au1[4];
                #pragma unroll
                for (uint32_t t = 0u; t < 4u; ++t) { ag0[t] = 0.0f; ag1[t] = 0.0f; au0[t] = 0.0f; au1[t] = 0.0f; }

                for (uint32_t tk_idx = kw; tk_idx < tk; tk_idx += 4u) {
                    const uint32_t kb = (tk_idx << 4u) + k_off;
                    const float2 xga = __ldg(reinterpret_cast<const float2*>(xmg + kb));
                    const float2 xgb = __ldg(reinterpret_cast<const float2*>(xmg + kb + 8u));
                    const float2 xua = (xmu == xmg) ? xga : __ldg(reinterpret_cast<const float2*>(xmu + kb));
                    const float2 xub = (xmu == xmg) ? xgb : __ldg(reinterpret_cast<const float2*>(xmu + kb + 8u));
                    const size_t row_off = static_cast<size_t>(tk_idx) * tile_stride_u16
                                         + static_cast<size_t>(tn_base + (tg << 2u)) * words;
                    #pragma unroll
                    for (uint32_t t = 0u; t < 4u; ++t) {
                        float wg[8], wu[8];
                        moe3d_exl3_decode_lane8_generic(tg_base + row_off + static_cast<size_t>(t) * words, s_mem.ring[warp], lane, bits2, variant, wg);
                        ag0[t] = fmaf(wg[0], xga.x, fmaf(wg[1], xga.y, fmaf(wg[2], xgb.x, fmaf(wg[3], xgb.y, ag0[t]))));
                        ag1[t] = fmaf(wg[4], xga.x, fmaf(wg[5], xga.y, fmaf(wg[6], xgb.x, fmaf(wg[7], xgb.y, ag1[t]))));
                        moe3d_exl3_decode_lane8_generic(tu_base + row_off + static_cast<size_t>(t) * words, s_mem.ring[warp], lane, bits2, variant, wu);
                        au0[t] = fmaf(wu[0], xua.x, fmaf(wu[1], xua.y, fmaf(wu[2], xub.x, fmaf(wu[3], xub.y, au0[t]))));
                        au1[t] = fmaf(wu[4], xua.x, fmaf(wu[5], xua.y, fmaf(wu[6], xub.x, fmaf(wu[7], xub.y, au1[t]))));
                    }
                }
                __syncthreads();
                const uint32_t tc0 = lane >> 2u;
                #pragma unroll
                for (uint32_t t = 0u; t < 4u; ++t) {
                    const uint32_t tl = (tg << 2u) + t;
                    ag0[t] += __shfl_xor_sync(0xffffffffu, ag0[t], 1); ag0[t] += __shfl_xor_sync(0xffffffffu, ag0[t], 2);
                    ag1[t] += __shfl_xor_sync(0xffffffffu, ag1[t], 1); ag1[t] += __shfl_xor_sync(0xffffffffu, ag1[t], 2);
                    au0[t] += __shfl_xor_sync(0xffffffffu, au0[t], 1); au0[t] += __shfl_xor_sync(0xffffffffu, au0[t], 2);
                    au1[t] += __shfl_xor_sync(0xffffffffu, au1[t], 1); au1[t] += __shfl_xor_sync(0xffffffffu, au1[t], 2);
                    if ((lane & 3u) == 0u) {
                        s_mem.r.red_g[tl][kw][tc0]      = ag0[t];
                        s_mem.r.red_g[tl][kw][tc0 + 8u] = ag1[t];
                        s_mem.r.red_u[tl][kw][tc0]      = au0[t];
                        s_mem.r.red_u[tl][kw][tc0 + 8u] = au1[t];
                    }
                }
                __syncthreads();

                const uint32_t grp  = tid >> 7u;
                const uint32_t ltid = tid & 127u;
                const uint32_t tl   = ltid >> 4u;
                const uint32_t tc   = ltid & 15u;
                float val = (grp == 0u)
                    ? (((s_mem.r.red_g[tl][0][tc] + s_mem.r.red_g[tl][1][tc]) + s_mem.r.red_g[tl][2][tc]) + s_mem.r.red_g[tl][3][tc])
                    : (((s_mem.r.red_u[tl][0][tc] + s_mem.r.red_u[tl][1][tc]) + s_mem.r.red_u[tl][2][tc]) + s_mem.r.red_u[tl][3][tc]);
                __syncthreads();

                s_mem.fwht[grp][ltid] = moe3d_exl3_fwht128_warp(val, lane);
                __syncthreads();
                val = moe3d_exl3_fwht128_cross(s_mem.fwht[grp], ltid);
                __syncthreads();
                if (grp == 1u) s_mem.fwht[1][ltid] = val;
                __syncthreads();

                float act = 0.0f;
                if (grp == 0u) {
                    const float* svg = reinterpret_cast<const float*>(gate.d_s);
                    const float* svu = reinterpret_cast<const float*>(up.d_s);
                    const float sc_g = (svg && d < gate.N) ? __ldg(&svg[static_cast<size_t>(local_e) * gate.eff_stride_n() + gate.row_offset + d]) : 1.0f;
                    const float sc_u = (svu && d < up.N)   ? __ldg(&svu[static_cast<size_t>(local_e) * up.eff_stride_n()   + up.row_offset   + d]) : 1.0f;
                    const float gv   = val * (sc_g * (1.0f / 128.0f));
                    const float uv   = s_mem.fwht[1][ltid] * (sc_u * (1.0f / 128.0f));
                    act = moe3d_apply_act(gv, uv, act_kind, act_params);
                    if (d < gate.N && act_out != nullptr) act_out[static_cast<size_t>(ms) * gate.N + d] = act;
                }
                if (act_rot_out != nullptr) {
                    float rv = 0.0f;
                    if (grp == 0u && d < gate.N) {
                        const float su_v = down_su
                            ? __ldg(&down_su[down_su_per_expert ? (static_cast<size_t>(local_e) * gate.N + d) : static_cast<size_t>(d)])
                            : 1.0f;
                        rv = act * su_v;
                    }
                    if (grp == 0u) s_mem.fwht[0][ltid] = moe3d_exl3_fwht128_warp(rv, lane);
                    __syncthreads();
                    if (grp == 0u) act_rot_out[static_cast<size_t>(ms) * N_pad + d] = moe3d_exl3_fwht128_cross(s_mem.fwht[0], ltid);
                }
            }
        }
    } else {
        constexpr uint32_t n_u32     = BITS2_SPEC << 2u;
        constexpr uint32_t ring_bits = BITS2_SPEC << 7u;
        constexpr uint32_t slab_u32  = 4u * n_u32;
        constexpr uint32_t max_u4    = 4u * BITS2_SPEC;
        constexpr bool     USE_L256  = (BITS2_SPEC == 3u || BITS2_SPEC == 5u || BITS2_SPEC == 8u);
        (void)bits2;

        __shared__ __align__(16) union {
            uint32_t tile[8][slab_u32];
            struct { float red_g[8][4][17]; float red_u[8][4][17]; } r;
            float fwht[2][128];
        } s_mem;

        if (valid_cta) {
            const uint32_t d = (tn_base << 4u) + (tid & 127u);
            if (!active_e) {
                if ((tid >> 7u) == 0u) {
                    if (d < gate.N && act_out != nullptr) act_out[static_cast<size_t>(ms) * gate.N + d] = 0.0f;
                    if (act_rot_out != nullptr) act_rot_out[static_cast<size_t>(ms) * N_pad + d] = 0.0f;
                }
            } else {
                const size_t exp_stride_u16 = gate.eff_exl3_expert_u16_stride();
                const uint4* base_g = reinterpret_cast<const uint4*>(
                    reinterpret_cast<const uint16_t*>(gate.d_w) + static_cast<size_t>(local_e) * exp_stride_u16
                    + static_cast<size_t>(tn_base + (tg << 2u)) * (BITS2_SPEC << 3u));
                const uint4* base_u = reinterpret_cast<const uint4*>(
                    reinterpret_cast<const uint16_t*>(up.d_w) + static_cast<size_t>(local_e) * exp_stride_u16
                    + static_cast<size_t>(tn_base + (tg << 2u)) * (BITS2_SPEC << 3u));
                const size_t stride_u4 = static_cast<size_t>(tn) * BITS2_SPEC;
                const float* xmg = x_rot_g + static_cast<size_t>(gate.exl3_su_per_expert ? ms : 0u) * K_pad;
                const float* xmu = (x_rot_u ? x_rot_u : x_rot_g) + static_cast<size_t>(up.exl3_su_per_expert ? ms : 0u) * K_pad;

                float ag0[4], ag1[4], au0[4], au1[4];
                #pragma unroll
                for (uint32_t t = 0u; t < 4u; ++t) { ag0[t] = 0.0f; ag1[t] = 0.0f; au0[t] = 0.0f; au1[t] = 0.0f; }

                const uint32_t i_base = lane << 3u;
                const uint32_t end0   = ((i_base + 1u) * BITS2_SPEC) >> 1u;
                const uint32_t start0 = (end0 >= 16u) ? (end0 - 16u) : (end0 + ring_bits - 16u);
                const uint32_t wi0    = start0 >> 5u;
                const uint32_t bit0   = start0 & 31u;
                const uint32_t wi1    = (wi0 + 1u < n_u32) ? (wi0 + 1u) : 0u;
                const uint32_t wi2    = (wi1 + 1u < n_u32) ? (wi1 + 1u) : 0u;
                const uint32_t wi3    = (wi2 + 1u < n_u32) ? (wi2 + 1u) : 0u;

                auto ld_u4_sel = [&](const uint4* p, size_t idx) -> uint4 {
                    if constexpr (USE_L256) return moe3d_exl3_ld_u4_l256(p, idx);
                    else                    return moe3d_exl3_ld_u4(p, idx);
                };
                auto ld_slab = [&](const uint4* base_ptr, uint32_t tki, uint4& va, uint4& vb) {
                    const uint4* p = base_ptr + static_cast<size_t>(tki) * stride_u4;
                    if constexpr (max_u4 == 32u) {
                        va = ld_u4_sel(p, lane);
                    } else {
                        va = (lane < max_u4) ? ld_u4_sel(p, lane) : make_uint4(0u, 0u, 0u, 0u);
                    }
                    if constexpr (max_u4 > 32u) {
                        vb = (lane + 32u < max_u4) ? ld_u4_sel(p, lane + 32u) : make_uint4(0u, 0u, 0u, 0u);
                    }
                };
                auto stage_and_dot = [&](uint4 va, uint4 vb, float2 xa, float2 xb, float (&a0)[4], float (&a1)[4]) {
                    if constexpr (max_u4 == 32u) {
                        *reinterpret_cast<uint4*>(&s_mem.tile[warp][lane << 2u]) = va;
                    } else {
                        if (lane < max_u4) *reinterpret_cast<uint4*>(&s_mem.tile[warp][lane << 2u]) = va;
                    }
                    if constexpr (max_u4 > 32u) {
                        if (lane + 32u < max_u4) *reinterpret_cast<uint4*>(&s_mem.tile[warp][(lane + 32u) << 2u]) = vb;
                    }
                    __syncwarp();
                    #pragma unroll
                    for (uint32_t t = 0u; t < 4u; ++t) {
                        float w[8];
                        if constexpr (BITS2_SPEC == 8u) {
                            if (variant == 2u) moe3d_exl3_decode_lane8_bits8_word_mul1(s_mem.tile[warp][(t << 5u) + lane], lane, w);
                            else               moe3d_exl3_decode_lane8_bits8_word(s_mem.tile[warp][(t << 5u) + lane], lane, variant, w);
                        } else {
                            uint16_t st[8];
                            moe3d_exl3_extract_states8_from_smem<BITS2_SPEC>(
                                &s_mem.tile[warp][t * n_u32], wi0, wi1, wi2, wi3, bit0, st);
                            if (variant == 2u) {
                                #pragma unroll
                                for (uint32_t j = 0u; j < 8u; j += 2u) {
                                    moe3d_exl3_decode_mul1_pair(st[j], st[j + 1u], w[j], w[j + 1u]);
                                }
                            } else {
                                #pragma unroll
                                for (uint32_t j = 0u; j < 8u; ++j) {
                                    w[j] = moe3d_exl3_decode_codebook(st[j], variant);
                                }
                            }
                        }
                        a0[t] = fmaf(w[0], xa.x, fmaf(w[1], xa.y, fmaf(w[2], xb.x, fmaf(w[3], xb.y, a0[t]))));
                        a1[t] = fmaf(w[4], xa.x, fmaf(w[5], xa.y, fmaf(w[6], xb.x, fmaf(w[7], xb.y, a1[t]))));
                    }
                    __syncwarp();
                };

                if (kw < tk) {
                    uint4 va_g{}, vb_g{};
                    ld_slab(base_g, kw, va_g, vb_g);
                    for (uint32_t tk_idx = kw; tk_idx < tk; tk_idx += 4u) {
                        uint4 va_u{}, vb_u{};
                        ld_slab(base_u, tk_idx, va_u, vb_u);
                        const uint32_t kb = (tk_idx << 4u) + k_off;
                        const float2 xga = __ldg(reinterpret_cast<const float2*>(xmg + kb));
                        const float2 xgb = __ldg(reinterpret_cast<const float2*>(xmg + kb + 8u));
                        const float2 xua = (xmu == xmg) ? xga : __ldg(reinterpret_cast<const float2*>(xmu + kb));
                        const float2 xub = (xmu == xmg) ? xgb : __ldg(reinterpret_cast<const float2*>(xmu + kb + 8u));
                        stage_and_dot(va_g, vb_g, xga, xgb, ag0, ag1);
                        uint4 va_gn{}, vb_gn{};
                        if (tk_idx + 4u < tk) ld_slab(base_g, tk_idx + 4u, va_gn, vb_gn);
                        stage_and_dot(va_u, vb_u, xua, xub, au0, au1);
                        va_g = va_gn; vb_g = vb_gn;
                    }
                }
                __syncthreads();

                const uint32_t tc0 = lane >> 2u;
                #pragma unroll
                for (uint32_t t = 0u; t < 4u; ++t) {
                    const uint32_t tl = (tg << 2u) + t;
                    ag0[t] += __shfl_xor_sync(0xffffffffu, ag0[t], 1); ag0[t] += __shfl_xor_sync(0xffffffffu, ag0[t], 2);
                    ag1[t] += __shfl_xor_sync(0xffffffffu, ag1[t], 1); ag1[t] += __shfl_xor_sync(0xffffffffu, ag1[t], 2);
                    au0[t] += __shfl_xor_sync(0xffffffffu, au0[t], 1); au0[t] += __shfl_xor_sync(0xffffffffu, au0[t], 2);
                    au1[t] += __shfl_xor_sync(0xffffffffu, au1[t], 1); au1[t] += __shfl_xor_sync(0xffffffffu, au1[t], 2);
                    if ((lane & 3u) == 0u) {
                        s_mem.r.red_g[tl][kw][tc0]      = ag0[t];
                        s_mem.r.red_g[tl][kw][tc0 + 8u] = ag1[t];
                        s_mem.r.red_u[tl][kw][tc0]      = au0[t];
                        s_mem.r.red_u[tl][kw][tc0 + 8u] = au1[t];
                    }
                }
                __syncthreads();

                const uint32_t grp  = tid >> 7u;
                const uint32_t ltid = tid & 127u;
                const uint32_t tl   = ltid >> 4u;
                const uint32_t tc   = ltid & 15u;
                float val = (grp == 0u)
                    ? (((s_mem.r.red_g[tl][0][tc] + s_mem.r.red_g[tl][1][tc]) + s_mem.r.red_g[tl][2][tc]) + s_mem.r.red_g[tl][3][tc])
                    : (((s_mem.r.red_u[tl][0][tc] + s_mem.r.red_u[tl][1][tc]) + s_mem.r.red_u[tl][2][tc]) + s_mem.r.red_u[tl][3][tc]);
                __syncthreads();

                s_mem.fwht[grp][ltid] = moe3d_exl3_fwht128_warp(val, lane);
                __syncthreads();
                val = moe3d_exl3_fwht128_cross(s_mem.fwht[grp], ltid);
                __syncthreads();
                if (grp == 1u) s_mem.fwht[1][ltid] = val;
                __syncthreads();

                float act = 0.0f;
                if (grp == 0u) {
                    const float* svg = reinterpret_cast<const float*>(gate.d_s);
                    const float* svu = reinterpret_cast<const float*>(up.d_s);
                    const float sc_g = (svg && d < gate.N) ? __ldg(&svg[static_cast<size_t>(local_e) * gate.eff_stride_n() + gate.row_offset + d]) : 1.0f;
                    const float sc_u = (svu && d < up.N)   ? __ldg(&svu[static_cast<size_t>(local_e) * up.eff_stride_n()   + up.row_offset   + d]) : 1.0f;
                    const float gv   = val * (sc_g * (1.0f / 128.0f));
                    const float uv   = s_mem.fwht[1][ltid] * (sc_u * (1.0f / 128.0f));
                    act = moe3d_apply_act(gv, uv, act_kind, act_params);
                    if (d < gate.N && act_out != nullptr) act_out[static_cast<size_t>(ms) * gate.N + d] = act;
                }
                if (act_rot_out != nullptr) {
                    float rv = 0.0f;
                    if (grp == 0u && d < gate.N) {
                        const float su_v = down_su
                            ? __ldg(&down_su[down_su_per_expert ? (static_cast<size_t>(local_e) * gate.N + d) : static_cast<size_t>(d)])
                            : 1.0f;
                        rv = act * su_v;
                    }
                    if (grp == 0u) s_mem.fwht[0][ltid] = moe3d_exl3_fwht128_warp(rv, lane);
                    __syncthreads();
                    if (grp == 0u) act_rot_out[static_cast<size_t>(ms) * N_pad + d] = moe3d_exl3_fwht128_cross(s_mem.fwht[0], ltid);
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* M = 2..16 Cooperative Weight-Sharing Stacked 3D EXL3 Gate+Up+SwiGLU (512t, chunk C=4, literal 0-ULP Law-7!) */
template <uint32_t BITS2_SPEC, class ActParams>
static __global__ __launch_bounds__(512, (BITS2_SPEC >= 4u && BITS2_SPEC <= 8u) ? 2 : 1)
void k_moe3d_gu_coop_exl3_mb(
    Moe3DProj gate, Moe3DProj up,
    const Moe3DUniqueExp* __restrict__ uniq,
    const uint32_t*       __restrict__ d_n_uniq,
    const float*          __restrict__ x_rot_g,
    const float*          __restrict__ x_rot_u,
    float*                __restrict__ act_out,
    const float*          __restrict__ down_su,
    uint32_t              down_su_per_expert,
    float*                __restrict__ act_rot_out,
    uint32_t top_k, uint32_t act_kind, ActParams act_params)
{
    BE_PDL_ENTRY();
    const uint32_t tn_base = blockIdx.x << 3u;
    const uint32_t uid     = blockIdx.y;
    const uint32_t K_pad   = gate.eff_exl3_k_pad();
    const uint32_t N_pad   = gate.eff_exl3_n_pad();
    const uint32_t tk      = K_pad >> 4u;
    const uint32_t tn      = N_pad >> 4u;
    const uint32_t bits2   = gate.eff_exl3_bits2();
    const uint32_t variant = gate.exl3_variant;

    __shared__ uint16_t s_slots[16];
    __shared__ uint32_t s_le;
    __shared__ uint32_t s_cnt;
    __shared__ __align__(16) float s_yh_g[4][128];
    __shared__ __align__(16) float s_yh_u[4][128];

    const uint32_t tid = threadIdx.x;
    if (tid == 0u) {
        const uint32_t nu = *d_n_uniq;
        if (uid < nu && tn_base < tn) {
            const Moe3DUniqueExp item = uniq[uid];
            s_le  = item.local_e;
            s_cnt = (item.local_e < gate.E && item.local_e < up.E) ? item.count : 0u;
            #pragma unroll
            for (uint32_t j = 0u; j < 16u; ++j) s_slots[j] = item.slots[j];
        } else {
            s_le  = 0u;
            s_cnt = 0u;
        }
    }
    __syncthreads();

    const uint32_t local_e = s_le;
    const uint32_t cnt     = s_cnt;
    const uint32_t warp    = tid >> 5u;
    const uint32_t tn_grp  = warp >> 2u;
    const uint32_t kw      = warp & 3u;
    const uint32_t lane    = tid & 31u;
    const uint32_t k_off   = (lane & 3u) << 1u;
    const uint32_t f4_idx  = tid & 63u;
    const uint32_t r_off   = tid >> 6u;
    const uint32_t s_tk    = f4_idx >> 2u;
    const uint32_t s_c4    = (f4_idx & 3u) << 2u;
    const bool same_xr     = (x_rot_u == nullptr || x_rot_u == x_rot_g) && (gate.exl3_su_per_expert == up.exl3_su_per_expert);
    const float* xru_base  = x_rot_u ? x_rot_u : x_rot_g;

    if constexpr (BITS2_SPEC == 0u) {
        __shared__ __align__(16) union {
            struct { float x[4][16][16]; uint32_t ring[16][65]; } stage;
            struct { float red_g[4][4][4][16]; float red_u[4][4][4][16]; } r;
            float fwht[4][128];
        } s_buf;

        if (cnt > 0u) {
            const uint32_t words = bits2 << 3u;
            const size_t exp_stride_u16 = gate.eff_exl3_expert_u16_stride();
            const uint16_t* tg_exp = reinterpret_cast<const uint16_t*>(gate.d_w) + static_cast<size_t>(local_e) * exp_stride_u16;
            const uint16_t* tu_exp = reinterpret_cast<const uint16_t*>(up.d_w)   + static_cast<size_t>(local_e) * exp_stride_u16;
            const size_t tile_stride_u16 = static_cast<size_t>(tn) * words;

            for (uint32_t s0 = 0u; s0 < cnt; s0 += 4u) {
                const uint32_t m_cnt = min(4u, cnt - s0);
                for (uint32_t half = 0u; half < 2u; ++half) {
                    const uint32_t tni = tn_base + (half << 2u) + tn_grp;
                    const uint16_t* bg = tg_exp + static_cast<size_t>(tni) * words;
                    const uint16_t* bu = tu_exp + static_cast<size_t>(tni) * words;
                    float ag0[4] = {0,0,0,0}, ag1[4] = {0,0,0,0}, au0[4] = {0,0,0,0}, au1[4] = {0,0,0,0};

                    for (uint32_t tk0 = 0u; tk0 < tk; tk0 += 16u) {
                        const uint32_t g_k = (tk0 << 4u) + (f4_idx << 2u);
                        const bool k_ok = (g_k < K_pad);
                        if (r_off < 4u) {
                            float4 v4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            if (r_off < m_cnt && k_ok) {
                                const uint32_t sl  = s_slots[s0 + r_off];
                                const uint32_t xrow = gate.exl3_su_per_expert ? sl : (sl / top_k);
                                v4 = __ldg(reinterpret_cast<const float4*>(x_rot_g + static_cast<size_t>(xrow) * K_pad + g_k));
                            }
                            *reinterpret_cast<float4*>(&s_buf.stage.x[r_off][s_tk][s_c4]) = v4;
                        }
                        __syncthreads();
                        #pragma unroll 1
                        for (uint32_t step = 0u; step < 4u; ++step) {
                            const uint32_t loc_tk = (step << 2u) + kw;
                            const uint32_t tk_idx = tk0 + loc_tk;
                            if (tk_idx < tk) {
                                float wg[8];
                                moe3d_exl3_decode_lane8_generic(bg + static_cast<size_t>(tk_idx) * tile_stride_u16, s_buf.stage.ring[warp], lane, bits2, variant, wg);
                                #pragma unroll
                                for (uint32_t u = 0u; u < 4u; ++u) {
                                    const float2 xa = *reinterpret_cast<const float2*>(&s_buf.stage.x[u][loc_tk][k_off]);
                                    const float2 xb = *reinterpret_cast<const float2*>(&s_buf.stage.x[u][loc_tk][k_off + 8u]);
                                    ag0[u] = fmaf(wg[0], xa.x, fmaf(wg[1], xa.y, fmaf(wg[2], xb.x, fmaf(wg[3], xb.y, ag0[u]))));
                                    ag1[u] = fmaf(wg[4], xa.x, fmaf(wg[5], xa.y, fmaf(wg[6], xb.x, fmaf(wg[7], xb.y, ag1[u]))));
                                }
                                if (same_xr) {
                                    float wu[8];
                                    moe3d_exl3_decode_lane8_generic(bu + static_cast<size_t>(tk_idx) * tile_stride_u16, s_buf.stage.ring[warp], lane, bits2, variant, wu);
                                    #pragma unroll
                                    for (uint32_t u = 0u; u < 4u; ++u) {
                                        const float2 xa = *reinterpret_cast<const float2*>(&s_buf.stage.x[u][loc_tk][k_off]);
                                        const float2 xb = *reinterpret_cast<const float2*>(&s_buf.stage.x[u][loc_tk][k_off + 8u]);
                                        au0[u] = fmaf(wu[0], xa.x, fmaf(wu[1], xa.y, fmaf(wu[2], xb.x, fmaf(wu[3], xb.y, au0[u]))));
                                        au1[u] = fmaf(wu[4], xa.x, fmaf(wu[5], xa.y, fmaf(wu[6], xb.x, fmaf(wu[7], xb.y, au1[u]))));
                                    }
                                }
                            }
                        }
                        __syncthreads();
                        if (!same_xr) {
                            if (r_off < 4u) {
                                float4 v4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                                if (r_off < m_cnt && k_ok) {
                                    const uint32_t sl   = s_slots[s0 + r_off];
                                    const uint32_t xrow = up.exl3_su_per_expert ? sl : (sl / top_k);
                                    v4 = __ldg(reinterpret_cast<const float4*>(xru_base + static_cast<size_t>(xrow) * K_pad + g_k));
                                }
                                *reinterpret_cast<float4*>(&s_buf.stage.x[r_off][s_tk][s_c4]) = v4;
                            }
                            __syncthreads();
                            #pragma unroll 1
                            for (uint32_t step = 0u; step < 4u; ++step) {
                                const uint32_t loc_tk = (step << 2u) + kw;
                                const uint32_t tk_idx = tk0 + loc_tk;
                                if (tk_idx < tk) {
                                    float wu[8];
                                    moe3d_exl3_decode_lane8_generic(bu + static_cast<size_t>(tk_idx) * tile_stride_u16, s_buf.stage.ring[warp], lane, bits2, variant, wu);
                                    #pragma unroll
                                    for (uint32_t u = 0u; u < 4u; ++u) {
                                        const float2 xa = *reinterpret_cast<const float2*>(&s_buf.stage.x[u][loc_tk][k_off]);
                                        const float2 xb = *reinterpret_cast<const float2*>(&s_buf.stage.x[u][loc_tk][k_off + 8u]);
                                        au0[u] = fmaf(wu[0], xa.x, fmaf(wu[1], xa.y, fmaf(wu[2], xb.x, fmaf(wu[3], xb.y, au0[u]))));
                                        au1[u] = fmaf(wu[4], xa.x, fmaf(wu[5], xa.y, fmaf(wu[6], xb.x, fmaf(wu[7], xb.y, au1[u]))));
                                    }
                                }
                            }
                            __syncthreads();
                        }
                    }

                    const uint32_t tc0 = lane >> 2u;
                    #pragma unroll
                    for (uint32_t u = 0u; u < 4u; ++u) {
                        ag0[u] += __shfl_xor_sync(0xffffffffu, ag0[u], 1); ag0[u] += __shfl_xor_sync(0xffffffffu, ag0[u], 2);
                        ag1[u] += __shfl_xor_sync(0xffffffffu, ag1[u], 1); ag1[u] += __shfl_xor_sync(0xffffffffu, ag1[u], 2);
                        au0[u] += __shfl_xor_sync(0xffffffffu, au0[u], 1); au0[u] += __shfl_xor_sync(0xffffffffu, au0[u], 2);
                        au1[u] += __shfl_xor_sync(0xffffffffu, au1[u], 1); au1[u] += __shfl_xor_sync(0xffffffffu, au1[u], 2);
                        if ((lane & 3u) == 0u) {
                            s_buf.r.red_g[tn_grp][kw][u][tc0]      = ag0[u];
                            s_buf.r.red_g[tn_grp][kw][u][tc0 + 8u] = ag1[u];
                            s_buf.r.red_u[tn_grp][kw][u][tc0]      = au0[u];
                            s_buf.r.red_u[tn_grp][kw][u][tc0 + 8u] = au1[u];
                        }
                    }
                    __syncthreads();
                    if (tid < 256u) {
                        const uint32_t tc  = tid & 15u;
                        const uint32_t tmp = tid >> 4u;
                        const uint32_t u   = tmp & 3u;
                        const uint32_t tl  = tmp >> 2u;
                        const uint32_t col = ((half << 2u) + tl) * 16u + tc;
                        s_yh_g[u][col] = ((s_buf.r.red_g[tl][0][u][tc] + s_buf.r.red_g[tl][1][u][tc])
                                        + s_buf.r.red_g[tl][2][u][tc]) + s_buf.r.red_g[tl][3][u][tc];
                        s_yh_u[u][col] = ((s_buf.r.red_u[tl][0][u][tc] + s_buf.r.red_u[tl][1][u][tc])
                                        + s_buf.r.red_u[tl][2][u][tc]) + s_buf.r.red_u[tl][3][u][tc];
                    }
                    __syncthreads();
                }

                const uint32_t grp  = tid >> 7u;
                const uint32_t ltid = tid & 127u;
                const uint32_t d    = (tn_base << 4u) + ltid;
                const float* svg    = reinterpret_cast<const float*>(gate.d_s);
                const float* svu    = reinterpret_cast<const float*>(up.d_s);
                const float sc_g    = (svg && d < gate.N) ? __ldg(&svg[static_cast<size_t>(local_e) * gate.eff_stride_n() + gate.row_offset + d]) : 1.0f;
                const float sc_u    = (svu && d < up.N)   ? __ldg(&svu[static_cast<size_t>(local_e) * up.eff_stride_n()   + up.row_offset   + d]) : 1.0f;
                const float su_v    = (act_rot_out != nullptr && down_su != nullptr && d < gate.N)
                    ? __ldg(&down_su[down_su_per_expert ? (static_cast<size_t>(local_e) * gate.N + d) : static_cast<size_t>(d)])
                    : 1.0f;

                for (uint32_t ub = 0u; ub < 4u; ub += 2u) {
                    const uint32_t u     = ub + (grp >> 1u);
                    const bool     is_up = ((grp & 1u) != 0u);
                    float val = is_up ? s_yh_u[u][ltid] : s_yh_g[u][ltid];
                    s_buf.fwht[grp][ltid] = moe3d_exl3_fwht128_warp(val, lane);
                    __syncthreads();
                    val = moe3d_exl3_fwht128_cross(s_buf.fwht[grp], ltid);
                    __syncthreads();
                    if (is_up) s_buf.fwht[grp][ltid] = val;
                    __syncthreads();

                    float act = 0.0f;
                    if (!is_up && u < m_cnt) {
                        const uint32_t sl = s_slots[s0 + u];
                        const float gv = val * (sc_g * (1.0f / 128.0f));
                        const float uv = s_buf.fwht[grp + 1u][ltid] * (sc_u * (1.0f / 128.0f));
                        act = moe3d_apply_act(gv, uv, act_kind, act_params);
                        if (d < gate.N && act_out != nullptr) act_out[static_cast<size_t>(sl) * gate.N + d] = act;
                    }
                    if (act_rot_out != nullptr) {
                        const float rv = (!is_up && u < m_cnt && d < gate.N) ? (act * su_v) : 0.0f;
                        if (!is_up) s_buf.fwht[grp][ltid] = moe3d_exl3_fwht128_warp(rv, lane);
                        __syncthreads();
                        if (!is_up && u < m_cnt) {
                            const uint32_t sl = s_slots[s0 + u];
                            act_rot_out[static_cast<size_t>(sl) * N_pad + d] = moe3d_exl3_fwht128_cross(s_buf.fwht[grp], ltid);
                        }
                        __syncthreads();
                    } else {
                        __syncthreads();
                    }
                }
            }
        }
    } else {
        constexpr uint32_t n_u32     = BITS2_SPEC << 2u;
        constexpr uint32_t ring_bits = BITS2_SPEC << 7u;
        constexpr uint32_t slab_u32  = 4u * n_u32;
        constexpr uint32_t max_u4    = 4u * BITS2_SPEC;
        constexpr bool     USE_L256  = (BITS2_SPEC == 3u || BITS2_SPEC == 5u || BITS2_SPEC == 8u);
        (void)bits2;

        __shared__ __align__(16) union {
            struct { float x[4][16][16]; uint32_t t[4][4][slab_u32]; } stage;
            struct { float red_g[4][4][4][16]; float red_u[4][4][4][16]; } r;
            float fwht[4][128];
        } s_buf;

        if (cnt > 0u) {
            const size_t exp_stride_u16 = gate.eff_exl3_expert_u16_stride();
            const uint16_t* tg_exp = reinterpret_cast<const uint16_t*>(gate.d_w) + static_cast<size_t>(local_e) * exp_stride_u16;
            const uint16_t* tu_exp = reinterpret_cast<const uint16_t*>(up.d_w)   + static_cast<size_t>(local_e) * exp_stride_u16;
            const size_t stride_u4 = static_cast<size_t>(tn) * BITS2_SPEC;

            const uint32_t i_base = lane << 3u;
            const uint32_t end0   = ((i_base + 1u) * BITS2_SPEC) >> 1u;
            const uint32_t start0 = (end0 >= 16u) ? (end0 - 16u) : (end0 + ring_bits - 16u);
            const uint32_t wi0    = start0 >> 5u;
            const uint32_t bit0   = start0 & 31u;
            const uint32_t wi1    = (wi0 + 1u < n_u32) ? (wi0 + 1u) : 0u;
            const uint32_t wi2    = (wi1 + 1u < n_u32) ? (wi1 + 1u) : 0u;
            const uint32_t wi3    = (wi2 + 1u < n_u32) ? (wi2 + 1u) : 0u;

            auto ld_u4_mb = [&](const uint4* p, size_t idx) -> uint4 {
                if constexpr (USE_L256) return moe3d_exl3_ld_u4_l256(p, idx);
                else                    return moe3d_exl3_ld_u4(p, idx);
            };
            auto stage_t16 = [&](const uint4* base_ptr, uint32_t tk0) {
                const uint32_t ld_tk = tk0 + (tn_grp << 2u) + kw;
                if (ld_tk < tk) {
                    const uint4* p = base_ptr + static_cast<size_t>(ld_tk) * stride_u4;
                    if constexpr (max_u4 == 32u) {
                        *reinterpret_cast<uint4*>(&s_buf.stage.t[tn_grp][kw][lane << 2u]) = ld_u4_mb(p, lane);
                    } else {
                        if (lane < max_u4) *reinterpret_cast<uint4*>(&s_buf.stage.t[tn_grp][kw][lane << 2u]) = ld_u4_mb(p, lane);
                    }
                    if constexpr (max_u4 > 32u) {
                        if (lane + 32u < max_u4) *reinterpret_cast<uint4*>(&s_buf.stage.t[tn_grp][kw][(lane + 32u) << 2u]) = ld_u4_mb(p, lane + 32u);
                    }
                }
            };
            auto accum_16 = [&](uint32_t tk0, float (&a0)[4], float (&a1)[4]) {
                #pragma unroll 1
                for (uint32_t step = 0u; step < 4u; ++step) {
                    const uint32_t loc_tk = (step << 2u) + kw;
                    if (tk0 + loc_tk < tk) {
                        float w[8];
                        if constexpr (BITS2_SPEC == 8u) {
                            if (variant == 2u) moe3d_exl3_decode_lane8_bits8_word_mul1(s_buf.stage.t[step][kw][(tn_grp << 5u) + lane], lane, w);
                            else               moe3d_exl3_decode_lane8_bits8_word(s_buf.stage.t[step][kw][(tn_grp << 5u) + lane], lane, variant, w);
                        } else {
                            uint16_t st[8];
                            moe3d_exl3_extract_states8_from_smem<BITS2_SPEC>(
                                &s_buf.stage.t[step][kw][tn_grp * n_u32], wi0, wi1, wi2, wi3, bit0, st);
                            if (variant == 2u) {
                                #pragma unroll
                                for (uint32_t j = 0u; j < 8u; j += 2u) {
                                    moe3d_exl3_decode_mul1_pair(st[j], st[j + 1u], w[j], w[j + 1u]);
                                }
                            } else {
                                #pragma unroll
                                for (uint32_t j = 0u; j < 8u; ++j) {
                                    w[j] = moe3d_exl3_decode_codebook(st[j], variant);
                                }
                            }
                        }
                        #pragma unroll
                        for (uint32_t u = 0u; u < 4u; ++u) {
                            const float2 xa = *reinterpret_cast<const float2*>(&s_buf.stage.x[u][loc_tk][k_off]);
                            const float2 xb = *reinterpret_cast<const float2*>(&s_buf.stage.x[u][loc_tk][k_off + 8u]);
                            a0[u] = fmaf(w[0], xa.x, fmaf(w[1], xa.y, fmaf(w[2], xb.x, fmaf(w[3], xb.y, a0[u]))));
                            a1[u] = fmaf(w[4], xa.x, fmaf(w[5], xa.y, fmaf(w[6], xb.x, fmaf(w[7], xb.y, a1[u]))));
                        }
                    }
                }
            };

            for (uint32_t s0 = 0u; s0 < cnt; s0 += 4u) {
                const uint32_t m_cnt = min(4u, cnt - s0);
                for (uint32_t half = 0u; half < 2u; ++half) {
                    const uint32_t h_tn = tn_base + (half << 2u);
                    const uint4* base_g = reinterpret_cast<const uint4*>(tg_exp + static_cast<size_t>(h_tn) * (BITS2_SPEC << 3u));
                    const uint4* base_u = reinterpret_cast<const uint4*>(tu_exp + static_cast<size_t>(h_tn) * (BITS2_SPEC << 3u));
                    float ag0[4] = {0,0,0,0}, ag1[4] = {0,0,0,0}, au0[4] = {0,0,0,0}, au1[4] = {0,0,0,0};

                    for (uint32_t tk0 = 0u; tk0 < tk; tk0 += 16u) {
                        const uint32_t g_k = (tk0 << 4u) + (f4_idx << 2u);
                        const bool k_ok = (g_k < K_pad);
                        if (r_off < 4u) {
                            float4 v4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            if (r_off < m_cnt && k_ok) {
                                const uint32_t sl   = s_slots[s0 + r_off];
                                const uint32_t xrow = gate.exl3_su_per_expert ? sl : (sl / top_k);
                                v4 = __ldg(reinterpret_cast<const float4*>(x_rot_g + static_cast<size_t>(xrow) * K_pad + g_k));
                            }
                            *reinterpret_cast<float4*>(&s_buf.stage.x[r_off][s_tk][s_c4]) = v4;
                        }
                        stage_t16(base_g, tk0);
                        __syncthreads();
                        accum_16(tk0, ag0, ag1);
                        __syncthreads();
                        if (!same_xr) {
                            if (r_off < 4u) {
                                float4 v4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                                if (r_off < m_cnt && k_ok) {
                                    const uint32_t sl   = s_slots[s0 + r_off];
                                    const uint32_t xrow = up.exl3_su_per_expert ? sl : (sl / top_k);
                                    v4 = __ldg(reinterpret_cast<const float4*>(xru_base + static_cast<size_t>(xrow) * K_pad + g_k));
                                }
                                *reinterpret_cast<float4*>(&s_buf.stage.x[r_off][s_tk][s_c4]) = v4;
                            }
                        }
                        stage_t16(base_u, tk0);
                        __syncthreads();
                        accum_16(tk0, au0, au1);
                        __syncthreads();
                    }

                    const uint32_t tc0 = lane >> 2u;
                    #pragma unroll
                    for (uint32_t u = 0u; u < 4u; ++u) {
                        ag0[u] += __shfl_xor_sync(0xffffffffu, ag0[u], 1); ag0[u] += __shfl_xor_sync(0xffffffffu, ag0[u], 2);
                        ag1[u] += __shfl_xor_sync(0xffffffffu, ag1[u], 1); ag1[u] += __shfl_xor_sync(0xffffffffu, ag1[u], 2);
                        au0[u] += __shfl_xor_sync(0xffffffffu, au0[u], 1); au0[u] += __shfl_xor_sync(0xffffffffu, au0[u], 2);
                        au1[u] += __shfl_xor_sync(0xffffffffu, au1[u], 1); au1[u] += __shfl_xor_sync(0xffffffffu, au1[u], 2);
                        if ((lane & 3u) == 0u) {
                            s_buf.r.red_g[tn_grp][kw][u][tc0]      = ag0[u];
                            s_buf.r.red_g[tn_grp][kw][u][tc0 + 8u] = ag1[u];
                            s_buf.r.red_u[tn_grp][kw][u][tc0]      = au0[u];
                            s_buf.r.red_u[tn_grp][kw][u][tc0 + 8u] = au1[u];
                        }
                    }
                    __syncthreads();
                    if (tid < 256u) {
                        const uint32_t tc  = tid & 15u;
                        const uint32_t tmp = tid >> 4u;
                        const uint32_t u   = tmp & 3u;
                        const uint32_t tl  = tmp >> 2u;
                        const uint32_t col = ((half << 2u) + tl) * 16u + tc;
                        s_yh_g[u][col] = ((s_buf.r.red_g[tl][0][u][tc] + s_buf.r.red_g[tl][1][u][tc])
                                        + s_buf.r.red_g[tl][2][u][tc]) + s_buf.r.red_g[tl][3][u][tc];
                        s_yh_u[u][col] = ((s_buf.r.red_u[tl][0][u][tc] + s_buf.r.red_u[tl][1][u][tc])
                                        + s_buf.r.red_u[tl][2][u][tc]) + s_buf.r.red_u[tl][3][u][tc];
                    }
                    __syncthreads();
                }

                const uint32_t grp  = tid >> 7u;
                const uint32_t ltid = tid & 127u;
                const uint32_t d    = (tn_base << 4u) + ltid;
                const float* svg    = reinterpret_cast<const float*>(gate.d_s);
                const float* svu    = reinterpret_cast<const float*>(up.d_s);
                const float sc_g    = (svg && d < gate.N) ? __ldg(&svg[static_cast<size_t>(local_e) * gate.eff_stride_n() + gate.row_offset + d]) : 1.0f;
                const float sc_u    = (svu && d < up.N)   ? __ldg(&svu[static_cast<size_t>(local_e) * up.eff_stride_n()   + up.row_offset   + d]) : 1.0f;
                const float su_v    = (act_rot_out != nullptr && down_su != nullptr && d < gate.N)
                    ? __ldg(&down_su[down_su_per_expert ? (static_cast<size_t>(local_e) * gate.N + d) : static_cast<size_t>(d)])
                    : 1.0f;

                for (uint32_t ub = 0u; ub < 4u; ub += 2u) {
                    const uint32_t u     = ub + (grp >> 1u);
                    const bool     is_up = ((grp & 1u) != 0u);
                    float val = is_up ? s_yh_u[u][ltid] : s_yh_g[u][ltid];
                    s_buf.fwht[grp][ltid] = moe3d_exl3_fwht128_warp(val, lane);
                    __syncthreads();
                    val = moe3d_exl3_fwht128_cross(s_buf.fwht[grp], ltid);
                    __syncthreads();
                    if (is_up) s_buf.fwht[grp][ltid] = val;
                    __syncthreads();

                    float act = 0.0f;
                    if (!is_up && u < m_cnt) {
                        const uint32_t sl = s_slots[s0 + u];
                        const float gv = val * (sc_g * (1.0f / 128.0f));
                        const float uv = s_buf.fwht[grp + 1u][ltid] * (sc_u * (1.0f / 128.0f));
                        act = moe3d_apply_act(gv, uv, act_kind, act_params);
                        if (d < gate.N && act_out != nullptr) act_out[static_cast<size_t>(sl) * gate.N + d] = act;
                    }
                    if (act_rot_out != nullptr) {
                        const float rv = (!is_up && u < m_cnt && d < gate.N) ? (act * su_v) : 0.0f;
                        if (!is_up) s_buf.fwht[grp][ltid] = moe3d_exl3_fwht128_warp(rv, lane);
                        __syncthreads();
                        if (!is_up && u < m_cnt) {
                            const uint32_t sl = s_slots[s0 + u];
                            act_rot_out[static_cast<size_t>(sl) * N_pad + d] = moe3d_exl3_fwht128_cross(s_buf.fwht[grp], ltid);
                        }
                        __syncthreads();
                    } else {
                        __syncthreads();
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* M == 1 Stacked 3D EXL3 Down (256t, parallel grid.y=top_k -> down_slots OR direct ascending-k combine -> y_out!) */
template <uint32_t BITS2_SPEC>
static __global__ __launch_bounds__(256, (BITS2_SPEC == 0u || BITS2_SPEC >= 12u) ? 2 : 4)
void k_moe3d_down_coop_exl3_m1(
    Moe3DProj down,
    const int32_t* __restrict__ top_ids,
    const float*   __restrict__ top_w,
    const float*   __restrict__ act_rot,
    float*         __restrict__ dst_out,
    uint32_t top_k, uint32_t ep_start, uint32_t ep_end,
    uint32_t direct_combine)
{
    BE_PDL_ENTRY();
    const uint32_t tn_base = blockIdx.x << 3u;
    const uint32_t K_pad   = down.eff_exl3_k_pad();
    const uint32_t N_pad   = down.eff_exl3_n_pad();
    const uint32_t tk      = K_pad >> 4u;
    const uint32_t tn      = N_pad >> 4u;
    const uint32_t tid     = threadIdx.x;
    const uint32_t warp    = tid >> 5u;
    const uint32_t tg      = warp >> 2u;
    const uint32_t kw      = warp & 3u;
    const uint32_t lane    = tid & 31u;
    const uint32_t k_off   = (lane & 3u) << 1u;
    const uint32_t bits2   = down.eff_exl3_bits2();
    const uint32_t variant = down.exl3_variant;
    const uint32_t sl_beg  = (direct_combine != 0u) ? 0u : blockIdx.y;
    const uint32_t sl_end  = (direct_combine != 0u) ? top_k : (blockIdx.y + 1u);

    if constexpr (BITS2_SPEC == 0u) {
        __shared__ __align__(16) union {
            uint32_t ring[8][65];
            float    red[8][4][17];
            float    fwht[128];
        } s_mem;

        if (tn_base < tn && sl_beg < top_k) {
            const uint32_t words = bits2 << 3u;
            const size_t exp_stride_u16  = down.eff_exl3_expert_u16_stride();
            const size_t tile_stride_u16 = static_cast<size_t>(tn) * words;
            const float* svd = reinterpret_cast<const float*>(down.d_s);
            const uint32_t d = (tn_base << 4u) + tid;
            float tot = 0.0f;

            for (uint32_t sl = sl_beg; sl < sl_end; ++sl) {
                const int32_t gid = top_ids[sl];
                bool active_e = false;
                uint32_t local_e = 0u;
                if (gid >= static_cast<int32_t>(ep_start) && gid < static_cast<int32_t>(ep_end)) {
                    local_e = static_cast<uint32_t>(gid) - ep_start;
                    active_e = (local_e < down.E);
                }
                if (!active_e) {
                    if (direct_combine == 0u && tid < 128u && d < down.N) {
                        dst_out[static_cast<size_t>(sl) * down.N + d] = 0.0f;
                    }
                    continue;
                }
                const uint16_t* td_base = reinterpret_cast<const uint16_t*>(down.d_w) + static_cast<size_t>(local_e) * exp_stride_u16;
                const float* xm = act_rot + static_cast<size_t>(sl) * K_pad;
                float a0[4] = {0,0,0,0}, a1[4] = {0,0,0,0};
                for (uint32_t tk_idx = kw; tk_idx < tk; tk_idx += 4u) {
                    const uint32_t kb = (tk_idx << 4u) + k_off;
                    const float2 xa = __ldg(reinterpret_cast<const float2*>(xm + kb));
                    const float2 xb = __ldg(reinterpret_cast<const float2*>(xm + kb + 8u));
                    const size_t row_off = static_cast<size_t>(tk_idx) * tile_stride_u16
                                         + static_cast<size_t>(tn_base + (tg << 2u)) * words;
                    #pragma unroll
                    for (uint32_t t = 0u; t < 4u; ++t) {
                        float w[8];
                        moe3d_exl3_decode_lane8_generic(td_base + row_off + static_cast<size_t>(t) * words, s_mem.ring[warp], lane, bits2, variant, w);
                        a0[t] = fmaf(w[0], xa.x, fmaf(w[1], xa.y, fmaf(w[2], xb.x, fmaf(w[3], xb.y, a0[t]))));
                        a1[t] = fmaf(w[4], xa.x, fmaf(w[5], xa.y, fmaf(w[6], xb.x, fmaf(w[7], xb.y, a1[t]))));
                    }
                }
                __syncthreads();
                const uint32_t tc0 = lane >> 2u;
                #pragma unroll
                for (uint32_t t = 0u; t < 4u; ++t) {
                    const uint32_t tl = (tg << 2u) + t;
                    a0[t] += __shfl_xor_sync(0xffffffffu, a0[t], 1); a0[t] += __shfl_xor_sync(0xffffffffu, a0[t], 2);
                    a1[t] += __shfl_xor_sync(0xffffffffu, a1[t], 1); a1[t] += __shfl_xor_sync(0xffffffffu, a1[t], 2);
                    if ((lane & 3u) == 0u) {
                        s_mem.red[tl][kw][tc0]      = a0[t];
                        s_mem.red[tl][kw][tc0 + 8u] = a1[t];
                    }
                }
                __syncthreads();
                float val = 0.0f;
                if (tid < 128u) {
                    const uint32_t tl = tid >> 4u;
                    const uint32_t tc = tid & 15u;
                    val = ((s_mem.red[tl][0][tc] + s_mem.red[tl][1][tc]) + s_mem.red[tl][2][tc]) + s_mem.red[tl][3][tc];
                }
                __syncthreads();
                if (tid < 128u) s_mem.fwht[tid] = moe3d_exl3_fwht128_warp(val, lane);
                __syncthreads();
                if (tid < 128u && d < down.N) {
                    const float sc = svd ? __ldg(&svd[static_cast<size_t>(local_e) * down.eff_stride_n() + down.row_offset + d]) : 1.0f;
                    const float yv = moe3d_exl3_fwht128_cross(s_mem.fwht, tid) * (sc * (1.0f / 128.0f));
                    if (direct_combine != 0u) tot = fmaf(yv, top_w[sl], tot);
                    else                      dst_out[static_cast<size_t>(sl) * down.N + d] = yv;
                }
                __syncthreads();
            }
            if (direct_combine != 0u && tid < 128u && d < down.N) dst_out[d] = tot;
        }
    } else {
        constexpr uint32_t n_u32     = BITS2_SPEC << 2u;
        constexpr uint32_t ring_bits = BITS2_SPEC << 7u;
        constexpr uint32_t slab_u32  = 4u * n_u32;
        constexpr uint32_t max_u4    = 4u * BITS2_SPEC;
        constexpr bool     USE_L256  = (BITS2_SPEC == 3u || BITS2_SPEC == 5u || BITS2_SPEC == 8u);
        (void)bits2;

        __shared__ __align__(16) union {
            uint32_t tile[8][slab_u32];
            float    red[8][4][17];
            float    fwht[128];
        } s_mem;

        if (tn_base < tn && sl_beg < top_k) {
            const size_t exp_stride_u16 = down.eff_exl3_expert_u16_stride();
            const size_t stride_u4      = static_cast<size_t>(tn) * BITS2_SPEC;
            const float* svd            = reinterpret_cast<const float*>(down.d_s);
            const uint32_t d            = (tn_base << 4u) + tid;
            float tot = 0.0f;

            const uint32_t i_base = lane << 3u;
            const uint32_t end0   = ((i_base + 1u) * BITS2_SPEC) >> 1u;
            const uint32_t start0 = (end0 >= 16u) ? (end0 - 16u) : (end0 + ring_bits - 16u);
            const uint32_t wi0    = start0 >> 5u;
            const uint32_t bit0   = start0 & 31u;
            const uint32_t wi1    = (wi0 + 1u < n_u32) ? (wi0 + 1u) : 0u;
            const uint32_t wi2    = (wi1 + 1u < n_u32) ? (wi1 + 1u) : 0u;
            const uint32_t wi3    = (wi2 + 1u < n_u32) ? (wi2 + 1u) : 0u;

            auto ld_u4_sel = [&](const uint4* p, size_t idx) -> uint4 {
                if constexpr (USE_L256) return moe3d_exl3_ld_u4_l256(p, idx);
                else                    return moe3d_exl3_ld_u4(p, idx);
            };
            auto ld_slab = [&](const uint4* base_ptr, uint32_t tki, uint4& va, uint4& vb) {
                const uint4* p = base_ptr + static_cast<size_t>(tki) * stride_u4;
                if constexpr (max_u4 == 32u) {
                    va = ld_u4_sel(p, lane);
                } else {
                    va = (lane < max_u4) ? ld_u4_sel(p, lane) : make_uint4(0u, 0u, 0u, 0u);
                }
                if constexpr (max_u4 > 32u) {
                    vb = (lane + 32u < max_u4) ? ld_u4_sel(p, lane + 32u) : make_uint4(0u, 0u, 0u, 0u);
                }
            };

            for (uint32_t sl = sl_beg; sl < sl_end; ++sl) {
                const int32_t gid = top_ids[sl];
                bool active_e = false;
                uint32_t local_e = 0u;
                if (gid >= static_cast<int32_t>(ep_start) && gid < static_cast<int32_t>(ep_end)) {
                    local_e = static_cast<uint32_t>(gid) - ep_start;
                    active_e = (local_e < down.E);
                }
                if (!active_e) {
                    if (direct_combine == 0u && tid < 128u && d < down.N) {
                        dst_out[static_cast<size_t>(sl) * down.N + d] = 0.0f;
                    }
                    continue;
                }
                const uint4* base_d = reinterpret_cast<const uint4*>(
                    reinterpret_cast<const uint16_t*>(down.d_w) + static_cast<size_t>(local_e) * exp_stride_u16
                    + static_cast<size_t>(tn_base + (tg << 2u)) * (BITS2_SPEC << 3u));
                const float* xm = act_rot + static_cast<size_t>(sl) * K_pad;
                float a0[4] = {0,0,0,0}, a1[4] = {0,0,0,0};

                if (kw < tk) {
                    uint4 va_c{}, vb_c{};
                    ld_slab(base_d, kw, va_c, vb_c);
                    for (uint32_t tk_idx = kw; tk_idx < tk; tk_idx += 4u) {
                        uint4 va_n{}, vb_n{};
                        if (tk_idx + 4u < tk) ld_slab(base_d, tk_idx + 4u, va_n, vb_n);
                        if constexpr (max_u4 == 32u) {
                            *reinterpret_cast<uint4*>(&s_mem.tile[warp][lane << 2u]) = va_c;
                        } else {
                            if (lane < max_u4) *reinterpret_cast<uint4*>(&s_mem.tile[warp][lane << 2u]) = va_c;
                        }
                        if constexpr (max_u4 > 32u) {
                            if (lane + 32u < max_u4) *reinterpret_cast<uint4*>(&s_mem.tile[warp][(lane + 32u) << 2u]) = vb_c;
                        }
                        const uint32_t kb = (tk_idx << 4u) + k_off;
                        const float2 xa = __ldg(reinterpret_cast<const float2*>(xm + kb));
                        const float2 xb = __ldg(reinterpret_cast<const float2*>(xm + kb + 8u));
                        __syncwarp();
                        #pragma unroll
                        for (uint32_t t = 0u; t < 4u; ++t) {
                            float w[8];
                            if constexpr (BITS2_SPEC == 8u) {
                                if (variant == 2u) moe3d_exl3_decode_lane8_bits8_word_mul1(s_mem.tile[warp][(t << 5u) + lane], lane, w);
                                else               moe3d_exl3_decode_lane8_bits8_word(s_mem.tile[warp][(t << 5u) + lane], lane, variant, w);
                            } else {
                                uint16_t st[8];
                                moe3d_exl3_extract_states8_from_smem<BITS2_SPEC>(
                                    &s_mem.tile[warp][t * n_u32], wi0, wi1, wi2, wi3, bit0, st);
                                if (variant == 2u) {
                                    #pragma unroll
                                    for (uint32_t j = 0u; j < 8u; j += 2u) {
                                        moe3d_exl3_decode_mul1_pair(st[j], st[j + 1u], w[j], w[j + 1u]);
                                    }
                                } else {
                                    #pragma unroll
                                    for (uint32_t j = 0u; j < 8u; ++j) {
                                        w[j] = moe3d_exl3_decode_codebook(st[j], variant);
                                    }
                                }
                            }
                            a0[t] = fmaf(w[0], xa.x, fmaf(w[1], xa.y, fmaf(w[2], xb.x, fmaf(w[3], xb.y, a0[t]))));
                            a1[t] = fmaf(w[4], xa.x, fmaf(w[5], xa.y, fmaf(w[6], xb.x, fmaf(w[7], xb.y, a1[t]))));
                        }
                        __syncwarp();
                        va_c = va_n; vb_c = vb_n;
                    }
                }
                __syncthreads();
                const uint32_t tc0 = lane >> 2u;
                #pragma unroll
                for (uint32_t t = 0u; t < 4u; ++t) {
                    const uint32_t tl = (tg << 2u) + t;
                    a0[t] += __shfl_xor_sync(0xffffffffu, a0[t], 1); a0[t] += __shfl_xor_sync(0xffffffffu, a0[t], 2);
                    a1[t] += __shfl_xor_sync(0xffffffffu, a1[t], 1); a1[t] += __shfl_xor_sync(0xffffffffu, a1[t], 2);
                    if ((lane & 3u) == 0u) {
                        s_mem.red[tl][kw][tc0]      = a0[t];
                        s_mem.red[tl][kw][tc0 + 8u] = a1[t];
                    }
                }
                __syncthreads();
                float val = 0.0f;
                if (tid < 128u) {
                    const uint32_t tl = tid >> 4u;
                    const uint32_t tc = tid & 15u;
                    val = ((s_mem.red[tl][0][tc] + s_mem.red[tl][1][tc]) + s_mem.red[tl][2][tc]) + s_mem.red[tl][3][tc];
                }
                __syncthreads();
                if (tid < 128u) s_mem.fwht[tid] = moe3d_exl3_fwht128_warp(val, lane);
                __syncthreads();
                if (tid < 128u && d < down.N) {
                    const float sc = svd ? __ldg(&svd[static_cast<size_t>(local_e) * down.eff_stride_n() + down.row_offset + d]) : 1.0f;
                    const float yv = moe3d_exl3_fwht128_cross(s_mem.fwht, tid) * (sc * (1.0f / 128.0f));
                    if (direct_combine != 0u) tot = fmaf(yv, top_w[sl], tot);
                    else                      dst_out[static_cast<size_t>(sl) * down.N + d] = yv;
                }
                __syncthreads();
            }
            if (direct_combine != 0u && tid < 128u && d < down.N) dst_out[d] = tot;
        }
    }
    BE_PDL_TAIL();
}

/* M = 2..16 Cooperative Weight-Sharing Stacked 3D EXL3 Down (512t, chunk C=4, literal 0-ULP Law-7!) */
template <uint32_t BITS2_SPEC>
static __global__ __launch_bounds__(512, (BITS2_SPEC > 0u && BITS2_SPEC <= 8u) ? 2 : 1)
void k_moe3d_down_coop_exl3_mb(
    Moe3DProj down,
    const Moe3DUniqueExp* __restrict__ uniq,
    const uint32_t*       __restrict__ d_n_uniq,
    const float*          __restrict__ act_rot,
    float*                __restrict__ down_slots)
{
    BE_PDL_ENTRY();
    const uint32_t tn_base = blockIdx.x << 3u;
    const uint32_t uid     = blockIdx.y;
    const uint32_t K_pad   = down.eff_exl3_k_pad();
    const uint32_t N_pad   = down.eff_exl3_n_pad();
    const uint32_t tk      = K_pad >> 4u;
    const uint32_t tn      = N_pad >> 4u;
    const uint32_t bits2   = down.eff_exl3_bits2();
    const uint32_t variant = down.exl3_variant;

    __shared__ uint16_t s_slots[16];
    __shared__ uint32_t s_le;
    __shared__ uint32_t s_cnt;
    __shared__ __align__(16) float s_yh[4][128];

    const uint32_t tid = threadIdx.x;
    if (tid == 0u) {
        const uint32_t nu = *d_n_uniq;
        if (uid < nu && tn_base < tn) {
            const Moe3DUniqueExp item = uniq[uid];
            s_le  = item.local_e;
            s_cnt = (item.local_e < down.E) ? item.count : 0u;
            #pragma unroll
            for (uint32_t j = 0u; j < 16u; ++j) s_slots[j] = item.slots[j];
        } else {
            s_le  = 0u;
            s_cnt = 0u;
        }
    }
    __syncthreads();

    const uint32_t local_e = s_le;
    const uint32_t cnt     = s_cnt;
    const uint32_t warp    = tid >> 5u;
    const uint32_t tn_grp  = warp >> 2u;
    const uint32_t kw      = warp & 3u;
    const uint32_t lane    = tid & 31u;
    const uint32_t k_off   = (lane & 3u) << 1u;
    const uint32_t f4_idx  = tid & 63u;
    const uint32_t r_off   = tid >> 6u;
    const uint32_t s_tk    = f4_idx >> 2u;
    const uint32_t s_c4    = (f4_idx & 3u) << 2u;

    if constexpr (BITS2_SPEC == 0u) {
        __shared__ __align__(16) union {
            struct { float x[4][16][16]; uint32_t ring[16][65]; } stage;
            float red[4][4][4][16];
            float fwht[4][128];
        } s_buf;

        if (cnt > 0u) {
            const uint32_t words = bits2 << 3u;
            const size_t exp_stride_u16  = down.eff_exl3_expert_u16_stride();
            const uint16_t* td_exp       = reinterpret_cast<const uint16_t*>(down.d_w) + static_cast<size_t>(local_e) * exp_stride_u16;
            const size_t tile_stride_u16 = static_cast<size_t>(tn) * words;
            const float* svd             = reinterpret_cast<const float*>(down.d_s);

            for (uint32_t s0 = 0u; s0 < cnt; s0 += 4u) {
                const uint32_t m_cnt = min(4u, cnt - s0);
                for (uint32_t half = 0u; half < 2u; ++half) {
                    const uint32_t tni = tn_base + (half << 2u) + tn_grp;
                    const uint16_t* bd = td_exp + static_cast<size_t>(tni) * words;
                    float a0[4] = {0,0,0,0}, a1[4] = {0,0,0,0};

                    for (uint32_t tk0 = 0u; tk0 < tk; tk0 += 16u) {
                        const uint32_t g_k = (tk0 << 4u) + (f4_idx << 2u);
                        const bool k_ok = (g_k < K_pad);
                        if (r_off < 4u) {
                            float4 v4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            if (r_off < m_cnt && k_ok) {
                                const uint32_t sl = s_slots[s0 + r_off];
                                v4 = __ldg(reinterpret_cast<const float4*>(act_rot + static_cast<size_t>(sl) * K_pad + g_k));
                            }
                            *reinterpret_cast<float4*>(&s_buf.stage.x[r_off][s_tk][s_c4]) = v4;
                        }
                        __syncthreads();
                        #pragma unroll 1
                        for (uint32_t step = 0u; step < 4u; ++step) {
                            const uint32_t loc_tk = (step << 2u) + kw;
                            const uint32_t tk_idx = tk0 + loc_tk;
                            if (tk_idx < tk) {
                                float w[8];
                                moe3d_exl3_decode_lane8_generic(bd + static_cast<size_t>(tk_idx) * tile_stride_u16, s_buf.stage.ring[warp], lane, bits2, variant, w);
                                #pragma unroll
                                for (uint32_t u = 0u; u < 4u; ++u) {
                                    const float2 xa = *reinterpret_cast<const float2*>(&s_buf.stage.x[u][loc_tk][k_off]);
                                    const float2 xb = *reinterpret_cast<const float2*>(&s_buf.stage.x[u][loc_tk][k_off + 8u]);
                                    a0[u] = fmaf(w[0], xa.x, fmaf(w[1], xa.y, fmaf(w[2], xb.x, fmaf(w[3], xb.y, a0[u]))));
                                    a1[u] = fmaf(w[4], xa.x, fmaf(w[5], xa.y, fmaf(w[6], xb.x, fmaf(w[7], xb.y, a1[u]))));
                                }
                            }
                        }
                        __syncthreads();
                    }

                    const uint32_t tc0 = lane >> 2u;
                    #pragma unroll
                    for (uint32_t u = 0u; u < 4u; ++u) {
                        a0[u] += __shfl_xor_sync(0xffffffffu, a0[u], 1); a0[u] += __shfl_xor_sync(0xffffffffu, a0[u], 2);
                        a1[u] += __shfl_xor_sync(0xffffffffu, a1[u], 1); a1[u] += __shfl_xor_sync(0xffffffffu, a1[u], 2);
                        if ((lane & 3u) == 0u) {
                            s_buf.red[tn_grp][kw][u][tc0]      = a0[u];
                            s_buf.red[tn_grp][kw][u][tc0 + 8u] = a1[u];
                        }
                    }
                    __syncthreads();
                    if (tid < 256u) {
                        const uint32_t tc  = tid & 15u;
                        const uint32_t tmp = tid >> 4u;
                        const uint32_t u   = tmp & 3u;
                        const uint32_t tl  = tmp >> 2u;
                        const uint32_t col = ((half << 2u) + tl) * 16u + tc;
                        s_yh[u][col] = ((s_buf.red[tl][0][u][tc] + s_buf.red[tl][1][u][tc])
                                      + s_buf.red[tl][2][u][tc]) + s_buf.red[tl][3][u][tc];
                    }
                    __syncthreads();
                }

                const uint32_t u    = tid >> 7u; /* 0..3: all 4 tokens in parallel! */
                const uint32_t ltid = tid & 127u;
                const uint32_t d    = (tn_base << 4u) + ltid;
                s_buf.fwht[u][ltid] = moe3d_exl3_fwht128_warp(s_yh[u][ltid], lane);
                __syncthreads();
                if (u < m_cnt && d < down.N) {
                    const uint32_t sl = s_slots[s0 + u];
                    const float sc    = svd ? __ldg(&svd[static_cast<size_t>(local_e) * down.eff_stride_n() + down.row_offset + d]) : 1.0f;
                    down_slots[static_cast<size_t>(sl) * down.N + d] =
                        moe3d_exl3_fwht128_cross(s_buf.fwht[u], ltid) * (sc * (1.0f / 128.0f));
                }
                __syncthreads();
            }
        }
    } else {
        constexpr uint32_t n_u32     = BITS2_SPEC << 2u;
        constexpr uint32_t ring_bits = BITS2_SPEC << 7u;
        constexpr uint32_t slab_u32  = 4u * n_u32;
        constexpr uint32_t max_u4    = 4u * BITS2_SPEC;
        constexpr bool     USE_L256  = (BITS2_SPEC == 3u || BITS2_SPEC == 5u || BITS2_SPEC == 8u);
        (void)bits2;

        __shared__ __align__(16) union {
            struct { float x[4][16][16]; uint32_t t[4][4][slab_u32]; } stage;
            float red[4][4][4][16];
            float fwht[4][128];
        } s_buf;

        if (cnt > 0u) {
            const size_t exp_stride_u16 = down.eff_exl3_expert_u16_stride();
            const uint16_t* td_exp      = reinterpret_cast<const uint16_t*>(down.d_w) + static_cast<size_t>(local_e) * exp_stride_u16;
            const size_t stride_u4      = static_cast<size_t>(tn) * BITS2_SPEC;
            const float* svd            = reinterpret_cast<const float*>(down.d_s);

            const uint32_t i_base = lane << 3u;
            const uint32_t end0   = ((i_base + 1u) * BITS2_SPEC) >> 1u;
            const uint32_t start0 = (end0 >= 16u) ? (end0 - 16u) : (end0 + ring_bits - 16u);
            const uint32_t wi0    = start0 >> 5u;
            const uint32_t bit0   = start0 & 31u;
            const uint32_t wi1    = (wi0 + 1u < n_u32) ? (wi0 + 1u) : 0u;
            const uint32_t wi2    = (wi1 + 1u < n_u32) ? (wi1 + 1u) : 0u;
            const uint32_t wi3    = (wi2 + 1u < n_u32) ? (wi2 + 1u) : 0u;

            auto ld_u4_mb = [&](const uint4* p, size_t idx) -> uint4 {
                if constexpr (USE_L256) return moe3d_exl3_ld_u4_l256(p, idx);
                else                    return moe3d_exl3_ld_u4(p, idx);
            };

            for (uint32_t s0 = 0u; s0 < cnt; s0 += 4u) {
                const uint32_t m_cnt = min(4u, cnt - s0);
                for (uint32_t half = 0u; half < 2u; ++half) {
                    const uint32_t h_tn = tn_base + (half << 2u);
                    const uint4* base_d = reinterpret_cast<const uint4*>(td_exp + static_cast<size_t>(h_tn) * (BITS2_SPEC << 3u));
                    float a0[4] = {0,0,0,0}, a1[4] = {0,0,0,0};

                    for (uint32_t tk0 = 0u; tk0 < tk; tk0 += 16u) {
                        const uint32_t g_k = (tk0 << 4u) + (f4_idx << 2u);
                        const bool k_ok = (g_k < K_pad);
                        if (r_off < 4u) {
                            float4 v4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            if (r_off < m_cnt && k_ok) {
                                const uint32_t sl = s_slots[s0 + r_off];
                                v4 = __ldg(reinterpret_cast<const float4*>(act_rot + static_cast<size_t>(sl) * K_pad + g_k));
                            }
                            *reinterpret_cast<float4*>(&s_buf.stage.x[r_off][s_tk][s_c4]) = v4;
                        }
                        const uint32_t ld_tk = tk0 + (tn_grp << 2u) + kw;
                        if (ld_tk < tk) {
                            const uint4* p = base_d + static_cast<size_t>(ld_tk) * stride_u4;
                            if constexpr (max_u4 == 32u) {
                                *reinterpret_cast<uint4*>(&s_buf.stage.t[tn_grp][kw][lane << 2u]) = ld_u4_mb(p, lane);
                            } else {
                                if (lane < max_u4) *reinterpret_cast<uint4*>(&s_buf.stage.t[tn_grp][kw][lane << 2u]) = ld_u4_mb(p, lane);
                            }
                            if constexpr (max_u4 > 32u) {
                                if (lane + 32u < max_u4) *reinterpret_cast<uint4*>(&s_buf.stage.t[tn_grp][kw][(lane + 32u) << 2u]) = ld_u4_mb(p, lane + 32u);
                            }
                        }
                        __syncthreads();
                        #pragma unroll 1
                        for (uint32_t step = 0u; step < 4u; ++step) {
                            const uint32_t loc_tk = (step << 2u) + kw;
                            if (tk0 + loc_tk < tk) {
                                float w[8];
                                if constexpr (BITS2_SPEC == 8u) {
                                    if (variant == 2u) moe3d_exl3_decode_lane8_bits8_word_mul1(s_buf.stage.t[step][kw][(tn_grp << 5u) + lane], lane, w);
                                    else               moe3d_exl3_decode_lane8_bits8_word(s_buf.stage.t[step][kw][(tn_grp << 5u) + lane], lane, variant, w);
                                } else {
                                    uint16_t st[8];
                                    moe3d_exl3_extract_states8_from_smem<BITS2_SPEC>(
                                        &s_buf.stage.t[step][kw][tn_grp * n_u32], wi0, wi1, wi2, wi3, bit0, st);
                                    if (variant == 2u) {
                                        #pragma unroll
                                        for (uint32_t j = 0u; j < 8u; j += 2u) {
                                            moe3d_exl3_decode_mul1_pair(st[j], st[j + 1u], w[j], w[j + 1u]);
                                        }
                                    } else {
                                        #pragma unroll
                                        for (uint32_t j = 0u; j < 8u; ++j) {
                                            w[j] = moe3d_exl3_decode_codebook(st[j], variant);
                                        }
                                    }
                                }
                                #pragma unroll
                                for (uint32_t u = 0u; u < 4u; ++u) {
                                    const float2 xa = *reinterpret_cast<const float2*>(&s_buf.stage.x[u][loc_tk][k_off]);
                                    const float2 xb = *reinterpret_cast<const float2*>(&s_buf.stage.x[u][loc_tk][k_off + 8u]);
                                    a0[u] = fmaf(w[0], xa.x, fmaf(w[1], xa.y, fmaf(w[2], xb.x, fmaf(w[3], xb.y, a0[u]))));
                                    a1[u] = fmaf(w[4], xa.x, fmaf(w[5], xa.y, fmaf(w[6], xb.x, fmaf(w[7], xb.y, a1[u]))));
                                }
                            }
                        }
                        __syncthreads();
                    }

                    const uint32_t tc0 = lane >> 2u;
                    #pragma unroll
                    for (uint32_t u = 0u; u < 4u; ++u) {
                        a0[u] += __shfl_xor_sync(0xffffffffu, a0[u], 1); a0[u] += __shfl_xor_sync(0xffffffffu, a0[u], 2);
                        a1[u] += __shfl_xor_sync(0xffffffffu, a1[u], 1); a1[u] += __shfl_xor_sync(0xffffffffu, a1[u], 2);
                        if ((lane & 3u) == 0u) {
                            s_buf.red[tn_grp][kw][u][tc0]      = a0[u];
                            s_buf.red[tn_grp][kw][u][tc0 + 8u] = a1[u];
                        }
                    }
                    __syncthreads();
                    if (tid < 256u) {
                        const uint32_t tc  = tid & 15u;
                        const uint32_t tmp = tid >> 4u;
                        const uint32_t u   = tmp & 3u;
                        const uint32_t tl  = tmp >> 2u;
                        const uint32_t col = ((half << 2u) + tl) * 16u + tc;
                        s_yh[u][col] = ((s_buf.red[tl][0][u][tc] + s_buf.red[tl][1][u][tc])
                                      + s_buf.red[tl][2][u][tc]) + s_buf.red[tl][3][u][tc];
                    }
                    __syncthreads();
                }

                const uint32_t u    = tid >> 7u;
                const uint32_t ltid = tid & 127u;
                const uint32_t d    = (tn_base << 4u) + ltid;
                s_buf.fwht[u][ltid] = moe3d_exl3_fwht128_warp(s_yh[u][ltid], lane);
                __syncthreads();
                if (u < m_cnt && d < down.N) {
                    const uint32_t sl = s_slots[s0 + u];
                    const float sc    = svd ? __ldg(&svd[static_cast<size_t>(local_e) * down.eff_stride_n() + down.row_offset + d]) : 1.0f;
                    down_slots[static_cast<size_t>(sl) * down.N + d] =
                        moe3d_exl3_fwht128_cross(s_buf.fwht[u], ltid) * (sc * (1.0f / 128.0f));
                }
                __syncthreads();
            }
        }
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4) void k_moe3d_combine_slots_m16(
    const float*   __restrict__ down_slots, /* [M, top_k, H] */
    const int32_t* __restrict__ top_ids,    /* [M, top_k] */
    const float*   __restrict__ top_w,      /* [M, top_k] */
    float*         __restrict__ y_out,      /* [M, H] */
    uint32_t M, uint32_t top_k, uint32_t H,
    uint32_t ep_start, uint32_t ep_end, uint32_t E_loc)
{
    const uint32_t col = blockIdx.x * 256u + threadIdx.x;
    const uint32_t m   = blockIdx.y;
    BE_PDL_ENTRY();
    if (m < M && col < H) {
        const size_t m_base = static_cast<size_t>(m) * top_k;
        float tot = 0.0f;
        for (uint32_t slot = 0u; slot < top_k; ++slot) {
            const size_t ms   = m_base + slot;
            const int32_t gid = top_ids[ms];
            if (gid < static_cast<int32_t>(ep_start) || gid >= static_cast<int32_t>(ep_end)) continue;
            const uint32_t le = static_cast<uint32_t>(gid) - ep_start;
            if (le >= E_loc) continue;
            tot = fmaf(down_slots[ms * H + col], top_w[ms], tot);
        }
        y_out[static_cast<size_t>(m) * H + col] = tot;
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * 7. Legacy Single-Projection & Combine Kernels (Preserved Public Symbols)
 * ============================================================================ */

static __global__ __launch_bounds__(128, 4) void k_moe3d_proj_batch(
    Moe3DProj proj,
    const int32_t* __restrict__ top_ids,
    const float*   __restrict__ x_orig,
    const float*   __restrict__ x_rot,
    float*         __restrict__ y_out,
    uint32_t M, uint32_t top_k,
    uint32_t ep_start, uint32_t ep_end)
{
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    const uint32_t ms   = blockIdx.y;
    BE_PDL_ENTRY();
    if (row < proj.N && ms < M * top_k) {
        const int32_t gid = top_ids[ms];
        float out_val = 0.0f;
        if (gid >= static_cast<int32_t>(ep_start) && gid < static_cast<int32_t>(ep_end)) {
            const uint32_t local_e = static_cast<uint32_t>(gid) - ep_start;
            if (local_e < proj.E) {
                const uint32_t m    = ms / top_k;
                const size_t   erow = static_cast<size_t>(local_e) * proj.eff_stride_n() + proj.row_offset + row;
                const float*   xo   = x_orig + static_cast<size_t>(m) * proj.K;
                const float*   xr   = (proj.kind == MOE3D_JANGT)
                    ? (x_rot + static_cast<size_t>(ms) * proj.K)
                    : ((proj.kind == MOE3D_JANGH2 && x_rot) ? (x_rot + static_cast<size_t>(m) * proj.K) : xo);
                out_val = moe3d_dot_row_dispatch(proj, local_e, erow, xo, xr, lane);
            }
        }
        if (lane == 0u) y_out[static_cast<size_t>(ms) * proj.N + row] = out_val;
    }
    BE_PDL_TAIL();
}

template <class ActParams>
static __global__ __launch_bounds__(128, 4) void k_moe3d_gu_act_batch(
    Moe3DProj gate, Moe3DProj up,
    const int32_t* __restrict__ top_ids,
    const float*   __restrict__ x_orig,
    const float*   __restrict__ x_rot_g,
    const float*   __restrict__ x_rot_u,
    float*         __restrict__ act_out,
    uint32_t M, uint32_t top_k,
    uint32_t act_kind, ActParams act_params,
    uint32_t ep_start, uint32_t ep_end)
{
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    const uint32_t ms   = blockIdx.y;
    BE_PDL_ENTRY();
    if (row < gate.N && ms < M * top_k) {
        const int32_t gid = top_ids[ms];
        float act_val = 0.0f;
        if (gid >= static_cast<int32_t>(ep_start) && gid < static_cast<int32_t>(ep_end)) {
            const uint32_t local_e = static_cast<uint32_t>(gid) - ep_start;
            if (local_e < gate.E && local_e < up.E) {
                const uint32_t m      = ms / top_k;
                const size_t   erow_g = static_cast<size_t>(local_e) * gate.eff_stride_n() + gate.row_offset + row;
                const size_t   erow_u = static_cast<size_t>(local_e) * up.eff_stride_n()   + up.row_offset   + row;
                const float*   xo     = x_orig + static_cast<size_t>(m) * gate.K;
                const float*   xru_src = x_rot_u ? x_rot_u : x_rot_g;
                const float* xrg = (gate.kind == MOE3D_JANGT)
                    ? (x_rot_g + static_cast<size_t>(ms) * gate.K)
                    : ((gate.kind == MOE3D_JANGH2 && x_rot_g) ? (x_rot_g + static_cast<size_t>(m) * gate.K) : xo);
                const float* xru = (up.kind == MOE3D_JANGT)
                    ? (xru_src + static_cast<size_t>(ms) * up.K)
                    : ((up.kind == MOE3D_JANGH2 && xru_src) ? (xru_src + static_cast<size_t>(m) * up.K) : xo);
                const float gv = moe3d_dot_row_dispatch(gate, local_e, erow_g, xo, xrg, lane);
                const float uv = moe3d_dot_row_dispatch(up,   local_e, erow_u, xo, xru, lane);
                if (lane == 0u) act_val = moe3d_apply_act(gv, uv, act_kind, act_params);
            }
        }
        if (lane == 0u) act_out[static_cast<size_t>(ms) * gate.N + row] = act_val;
    }
    BE_PDL_TAIL();
}

template <class ActParams>
static __global__ __launch_bounds__(256, 4) void k_moe3d_combine_act_batch(
    const float* __restrict__ gate_in,
    const float* __restrict__ up_in,
    float*       __restrict__ act_out,
    size_t total_elems,
    uint32_t act_kind,
    ActParams act_params)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    BE_PDL_ENTRY();
    if (idx < total_elems) act_out[idx] = moe3d_apply_act(gate_in[idx], up_in[idx], act_kind, act_params);
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(128, 4) void k_moe3d_down_combine_batch(
    Moe3DProj down,
    const int32_t* __restrict__ top_ids,
    const float*   __restrict__ top_w,
    const float*   __restrict__ act_orig,
    const float*   __restrict__ act_rot,
    float*         __restrict__ y_out,
    uint32_t M, uint32_t top_k,
    uint32_t ep_start, uint32_t ep_end)
{
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    const uint32_t m    = blockIdx.y;
    BE_PDL_ENTRY();
    if (row < down.N && m < M) {
        const size_t   m_base = static_cast<size_t>(m) * top_k;
        const uint32_t sn     = down.eff_stride_n();
        float tot = 0.0f;
        for (uint32_t slot = 0u; slot < top_k; ++slot) {
            const size_t  ms  = m_base + slot;
            const int32_t gid = top_ids[ms];
            if (gid < static_cast<int32_t>(ep_start) || gid >= static_cast<int32_t>(ep_end)) continue;
            const uint32_t local_e = static_cast<uint32_t>(gid) - ep_start;
            if (local_e >= down.E) continue;
            const size_t erow = static_cast<size_t>(local_e) * sn + down.row_offset + row;
            const float* ao   = act_orig + ms * down.K;
            const float* ar   = act_rot ? (act_rot + ms * down.K) : ao;
            const float  dot  = moe3d_dot_row_dispatch(down, local_e, erow, ao, ar, lane);
            if (lane == 0u) tot = fmaf(dot, top_w[ms], tot);
        }
        if (lane == 0u) y_out[static_cast<size_t>(m) * down.N + row] = tot;
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * 8. ZERO-SYNC GPU-NATIVE BF16 GROUPED 3D MoE TC PREFILL (M >= 17)
 *    BM=96, BN=64 (GU) / BN=128 (Down), BK=128, 256 threads (2 CTAs/SM, 44 KB SMEM):
 *    overlapped register-prefetched sA (va0..va5) + L1/L2::evict_first weight pipeline
 *    + BOS-spike overflow-free FP32 -> cvt.rn.bf16x2.f32 + ldmatrix.x4 + mma.m16n8k16.bf16
 *    + coalesced STG.128 cs GU epilogue + SMEM-staged 32-lane coalesced atomicAdd!
 * ============================================================================ */

/* A short piece can use only BM32 when even one tile per pair fits the
 * table. This bound also covers repeated expert IDs in pre-routed input. */
static __host__ __device__ inline bool moe3d_short_only(uint32_t M, uint32_t pairs, uint32_t experts) {
    return M <= 32u && pairs <= experts;
}

/* Launch 2: keep the slot prefix unchanged. In mixed mode compact the last
 * tile of each expert with 1..32 rows after the BM96 descriptors. */
template <bool MIXED = false>
static __global__ __launch_bounds__(256, 1) void k_moe3d_build_tiles_bm96(
    const int32_t* __restrict__ top_ids,       /* [M * top_k] */
    const float*   __restrict__ top_w,         /* [M * top_k] */
    int32_t*       __restrict__ out_slot_tok,  /* [total_loc] */
    float*         __restrict__ out_slot_wt,   /* [total_loc] */
    uint16_t*      __restrict__ out_slot_le,   /* [total_loc] */
    Moe3DTileDesc* __restrict__ out_tiles,     /* [max_tiles] */
    uint32_t*      __restrict__ out_counters,  /* [0]=BM96 tiles, [1]=total_loc, optional [2]=BM32 tiles */
    uint32_t M, uint32_t top_k, uint32_t E_loc, uint32_t ep_start, uint32_t ep_end,
    int32_t*       __restrict__ out_pair_to_slot = nullptr)
{
    BE_PDL_ENTRY();
    __shared__ uint32_t s_cnt[1024];
    __shared__ uint32_t s_off[1024];
    __shared__ uint32_t s_cur[1024];
    __shared__ uint32_t s_toff[1024];
    __shared__ uint32_t s_tail[MIXED ? 1024 : 1];

    const uint32_t tid   = threadIdx.x;
    const uint32_t total = M * top_k;
    const uint32_t e_lim = (E_loc <= 1024u) ? E_loc : 1024u;

    const bool short_only = MIXED && moe3d_short_only(M, total, E_loc);
    const uint32_t step = short_only ? 32u : 96u;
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
        uint32_t acc = 0u, tacc = 0u, tails = 0u;
        for (uint32_t e = 0u; e < e_lim; ++e) {
            const uint32_t c = s_cnt[e];
            s_off[e]  = acc;
            s_cur[e]  = acc;
            s_toff[e] = tacc;
            acc  += c;
            if constexpr (MIXED) {
                s_tail[e] = tails;
                // Full tiles plus any remainder larger than 32.
                const uint32_t large = short_only ? 0u : (c + 63u) / 96u;
                tacc += large;
                tails += short_only ? (c + 31u) / 32u : (c + 95u) / 96u - large;
            } else {
                tacc += (c + 95u) / 96u;
            }
        }
        out_counters[0] = tacc;
        out_counters[1] = acc;
        if constexpr (MIXED) out_counters[2] = tails;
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

    for (uint32_t e = tid; e < e_lim; e += 256u) {
        const uint32_t c  = s_cnt[e];
        const uint32_t nt = short_only ? (c + 31u) / 32u : (c + 95u) / 96u;
        const uint32_t p0 = s_off[e];
        const uint32_t t0 = s_toff[e];
        for (uint32_t t = 0u; t < nt; ++t) {
            Moe3DTileDesc d{};
            d.local_expert = e;
            d.slot_start   = p0 + t * step;
            d.m_len        = static_cast<uint16_t>(min(step, c - t * step));
            d.pad          = 0u;
            uint32_t dst = t0 + t;
            if constexpr (MIXED) {
                if (d.m_len <= 32u) dst = out_counters[0] + s_tail[e] + (short_only ? t : 0u);
            }
            out_tiles[dst] = d;
        }
    }
    BE_PDL_TAIL();
}

/* Launch 3: Fused Gather + Optional Hadamard (H128/H32) -> Overflow-Free BF16 (+-3.38e38!)
 * Grid: dim3((num_rows + 3) >> 2), Block: 128 (4 warps = 4 rows/CTA; 100% L1 hit on Pass 2!) */
static __global__ __launch_bounds__(128, 4) void k_moe3d_gather_all_bf16(
    const float*    __restrict__ d_x_in,      /* [M, K] */
    const int32_t*  __restrict__ d_slot_tok,  /* [total_loc] */
    const uint16_t* __restrict__ d_slot_le,   /* [total_loc] */
    const uint32_t* __restrict__ d_counters,  /* [2] */
    const float*    __restrict__ su,          /* JANGT [K] nullable */
    const float*    __restrict__ cs,          /* JANGT [E_loc, K] nullable */
    const int32_t*  __restrict__ ocol,        /* JANGT [E_loc, O] nullable */
    __nv_bfloat16*  __restrict__ d_out_bf16,  /* [num_rows, K] */
    float*          __restrict__ d_out_scale, /* [num_rows] */
    uint32_t M, uint32_t K, uint32_t O,
    uint32_t kind, uint32_t per_slot)
{
    BE_PDL_ENTRY();
    const uint32_t warp   = threadIdx.x >> 5u;
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t ridx   = blockIdx.x * 4u + warp;
    const uint32_t n_rows = per_slot ? d_counters[1] : M;
    if (ridx < n_rows) {

    const uint32_t tok = per_slot ? static_cast<uint32_t>(d_slot_tok[ridx]) : ridx;
    const float*   xm  = d_x_in + static_cast<size_t>(tok) * K;
    __nv_bfloat16* dst = d_out_bf16 + static_cast<size_t>(ridx) * K;
    const uint32_t le  = per_slot ? static_cast<uint32_t>(d_slot_le[ridx]) : 0u;
    const float*   e_cs = (kind == MOE3D_JANGT && cs && per_slot) ? (cs + static_cast<size_t>(le) * K) : nullptr;
    const int32_t* e_oc = (kind == MOE3D_JANGT && ocol && O > 0u && per_slot) ? (ocol + static_cast<size_t>(le) * O) : nullptr;

    /* Pass 1: exact row amax (row stays hot in L1 for Pass 2!).
     * BF16 spans +-3.38e38 natively (no 65,504 BOS overflow); only rescale extreme >1e15 or <1e-15 rows. */
    float amax = 0.0f;
    const bool alg4 = ((K & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(xm) & 15ULL) == 0ULL);
    if (kind == MOE3D_JANGT && (su || e_cs || e_oc)) {
        for (uint32_t k = lane; k < K; k += 32u) {
            bool is_out = false;
            if (e_oc) {
                for (uint32_t o = 0u; o < O; ++o) {
                    if (__ldg(&e_oc[o]) == static_cast<int32_t>(k)) { is_out = true; break; }
                }
            }
            if (!is_out) {
                float v = xm[k];
                if (su)   v *= __ldg(&su[k]);
                if (e_cs) v *= __ldg(&e_cs[k]);
                amax = fmaxf(amax, fabsf(v));
            }
        }
    } else if (alg4) {
        const float4* x4 = reinterpret_cast<const float4*>(xm);
        const uint32_t k4 = K >> 2u;
        for (uint32_t i = lane; i < k4; i += 32u) {
            const float4 a = x4[i];
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))));
        }
    } else {
        for (uint32_t k = lane; k < K; k += 32u) amax = fmaxf(amax, fabsf(xm[k]));
    }
    amax = warp_reduce_max(amax);
    const bool need_scale = (amax > 1e15f) || (amax > 0.0f && amax < 1e-15f);
    const float row_scale = need_scale ? (amax * (1.0f / 128.0f)) : 1.0f;
    const float inv_scale = need_scale ? (128.0f / amax) : ((amax > 0.0f) ? 1.0f : 0.0f);
    if (lane == 0u) d_out_scale[ridx] = row_scale;

    /* Pass 2: transform & store BF16 without any 65,504 clamp */
    if (kind == MOE3D_JANGT) {
        for (uint32_t c_blk = 0u; c_blk < K; c_blk += 128u) {
            const uint32_t base = c_blk + lane * 4u;
            uint32_t out_mask = 0u;
            if (e_oc) {
                for (uint32_t o = 0u; o < O; ++o) {
                    const int32_t c = __ldg(&e_oc[o]);
                    if (c >= static_cast<int32_t>(base) && c < static_cast<int32_t>(base + 4u)) {
                        out_mask |= (1u << (static_cast<uint32_t>(c) - base));
                    }
                }
            }
            auto ld = [&](uint32_t r) -> float {
                const uint32_t k = base + r;
                if (k >= K || ((out_mask >> r) & 1u) != 0u) return 0.0f;
                float v = xm[k] * inv_scale;
                if (su)   v *= __ldg(&su[k]);
                if (e_cs) v *= __ldg(&e_cs[k]);
                return v;
            };
            float v0 = ld(0u), v1 = ld(1u), v2 = ld(2u), v3 = ld(3u);
            warp_fwht128(v0, v1, v2, v3, lane);
            moe3d_store_bf16x4(dst, base, K, v0, v1, v2, v3);
        }
    } else if (kind == MOE3D_JANGH2) {
        for (uint32_t c0 = 0u; c0 < K; c0 += 32u) {
            const uint32_t c = c0 + lane;
            const float v    = (c < K) ? (xm[c] * inv_scale) : 0.0f;
            const float hv   = warp_fwht32(v, lane);
            if (c < K) dst[c] = __float2bfloat16_rn(hv);
        }
    } else {
        for (uint32_t c_blk = 0u; c_blk < K; c_blk += 128u) {
            const uint32_t base = c_blk + lane * 4u;
            if (base + 4u <= K && alg4) {
                const float4 a = *reinterpret_cast<const float4*>(xm + base);
                moe3d_store_bf16x4(dst, base, K, a.x * inv_scale, a.y * inv_scale, a.z * inv_scale, a.w * inv_scale);
            } else {
                const float v0 = (base + 0u < K) ? (xm[base + 0u] * inv_scale) : 0.0f;
                const float v1 = (base + 1u < K) ? (xm[base + 1u] * inv_scale) : 0.0f;
                const float v2 = (base + 2u < K) ? (xm[base + 2u] * inv_scale) : 0.0f;
                const float v3 = (base + 3u < K) ? (xm[base + 3u] * inv_scale) : 0.0f;
                moe3d_store_bf16x4(dst, base, K, v0, v1, v2, v3);
            }
        }
    }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* Optional Launch 4b (ONLY when down.kind == MOE3D_JANGT): BOS-safe H128 rotation on d_act_bf16 */
static __global__ __launch_bounds__(128, 4) void k_moe3d_rot128_bf16_slots(
    const __nv_bfloat16* __restrict__ d_in_bf16,
    const uint16_t*      __restrict__ d_slot_le,
    const uint32_t*      __restrict__ d_counters,
    const float*         __restrict__ su,
    const float*         __restrict__ cs,
    const int32_t*       __restrict__ ocol,
    __nv_bfloat16*       __restrict__ d_out_bf16,
    float*               __restrict__ d_out_scale,
    uint32_t K, uint32_t O)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t slot = blockIdx.x * 4u + warp;
    if (slot < d_counters[1]) {
        const uint32_t le    = static_cast<uint32_t>(d_slot_le[slot]);
        const __nv_bfloat16* xr  = d_in_bf16 + static_cast<size_t>(slot) * K;
        __nv_bfloat16*       dst = d_out_bf16 + static_cast<size_t>(slot) * K;
        const float*   e_cs = cs ? (cs + static_cast<size_t>(le) * K) : nullptr;
        const int32_t* e_oc = (ocol && O > 0u) ? (ocol + static_cast<size_t>(le) * O) : nullptr;

        float amax = 0.0f;
        for (uint32_t k = lane; k < K; k += 32u) {
            bool is_out = false;
            if (e_oc) {
                for (uint32_t o = 0u; o < O; ++o) {
                    if (__ldg(&e_oc[o]) == static_cast<int32_t>(k)) { is_out = true; break; }
                }
            }
            if (!is_out) {
                float v = __bfloat162float(xr[k]);
                if (su)   v *= __ldg(&su[k]);
                if (e_cs) v *= __ldg(&e_cs[k]);
                amax = fmaxf(amax, fabsf(v));
            }
        }
        amax = warp_reduce_max(amax);
        const bool need_scale = (amax > 1e15f) || (amax > 0.0f && amax < 1e-15f);
        const float row_scale = need_scale ? (amax * (1.0f / 128.0f)) : 1.0f;
        const float inv_scale = need_scale ? (128.0f / amax) : ((amax > 0.0f) ? 1.0f : 0.0f);
        if (lane == 0u) d_out_scale[slot] = row_scale;

        for (uint32_t c_blk = 0u; c_blk < K; c_blk += 128u) {
            const uint32_t base = c_blk + lane * 4u;
            uint32_t out_mask = 0u;
            if (e_oc) {
                for (uint32_t o = 0u; o < O; ++o) {
                    const int32_t c = __ldg(&e_oc[o]);
                    if (c >= static_cast<int32_t>(base) && c < static_cast<int32_t>(base + 4u)) {
                        out_mask |= (1u << (static_cast<uint32_t>(c) - base));
                    }
                }
            }
            auto ld = [&](uint32_t r) -> float {
                const uint32_t k = base + r;
                if (k >= K || ((out_mask >> r) & 1u) != 0u) return 0.0f;
                float v = __bfloat162float(xr[k]) * inv_scale;
                if (su)   v *= __ldg(&su[k]);
                if (e_cs) v *= __ldg(&e_cs[k]);
                return v;
            };
            float v0 = ld(0u), v1 = ld(1u), v2 = ld(2u), v3 = ld(3u);
            warp_fwht128(v0, v1, v2, v3, lane);
            moe3d_store_bf16x4(dst, base, K, v0, v1, v2, v3);
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* Fallback combine-act-to-BF16 ONLY when gate.kind != up.kind */
template <class ActParams>
static __global__ __launch_bounds__(128, 4) void k_moe3d_combine_act_to_bf16(
    const float*    __restrict__ gate_f32,
    const float*    __restrict__ up_f32,
    const uint32_t* __restrict__ d_counters,
    __nv_bfloat16*  __restrict__ act_bf16,
    uint32_t I_loc, uint32_t act_kind, ActParams act_params, uint32_t do_h32)
{
    BE_PDL_ENTRY();
    const uint32_t warp  = threadIdx.x >> 5u;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t slot  = blockIdx.x * 4u + warp;
    const uint32_t blk32 = blockIdx.y;
    const uint32_t c0    = blk32 * 32u;
    if (slot < d_counters[1] && c0 < I_loc) {
        const uint32_t c   = c0 + lane;
        const size_t   off = static_cast<size_t>(slot) * I_loc + c;
        float v = (c < I_loc) ? moe3d_apply_act(gate_f32[off], up_f32[off], act_kind, act_params) : 0.0f;
        if (do_h32) v = warp_fwht32(v, lane);
        if (c < I_loc) act_bf16[off] = __float2bfloat16_rn(v);
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* --- Common BM=96, BN=64/128, BK=128 BF16 TC Building Blocks (256 threads = 2 CTAs/SM, 44 KB SMEM) --- */

struct Moe3DTcAcc24 {
    float c00_0 = 0.0f, c00_1 = 0.0f, c00_2 = 0.0f, c00_3 = 0.0f; /* m0+0..15,  n_base+0..7  */
    float c01_0 = 0.0f, c01_1 = 0.0f, c01_2 = 0.0f, c01_3 = 0.0f; /* m0+0..15,  n_base+8..15 */
    float c10_0 = 0.0f, c10_1 = 0.0f, c10_2 = 0.0f, c10_3 = 0.0f; /* m0+16..31, n_base+0..7  */
    float c11_0 = 0.0f, c11_1 = 0.0f, c11_2 = 0.0f, c11_3 = 0.0f; /* m0+16..31, n_base+8..15 */
    float c20_0 = 0.0f, c20_1 = 0.0f, c20_2 = 0.0f, c20_3 = 0.0f; /* m2+0..15,  n_base+0..7  */
    float c21_0 = 0.0f, c21_1 = 0.0f, c21_2 = 0.0f, c21_3 = 0.0f; /* m2+0..15,  n_base+8..15 */
};

struct Moe3DRegA6 {
    uint4 v0, v1, v2, v3, v4, v5;
};

template <uint32_t BM>
static __device__ __forceinline__ void moe3d_tc96_zero_pad_sA(
    uint16_t (&sA)[BM][136], uint32_t m_len, uint32_t tid)
{
    if (m_len < BM) {
        const uint32_t total_u4 = (BM - m_len) * 16u;
        for (uint32_t i = tid; i < total_u4; i += 256u) {
            const uint32_t m = m_len + (i >> 4u);
            const uint32_t c = (i & 15u) << 3u;
            *reinterpret_cast<uint4*>(&sA[m][c]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

static __device__ __forceinline__ uint4 moe3d_tc96_load_a_vec(
    const __nv_bfloat16* __restrict__ x_bf16, int32_t row, uint32_t k0, uint32_t a_c, uint32_t K, bool aligned_k)
{
    const __nv_bfloat16* src = x_bf16 + static_cast<size_t>(row) * K + k0 + a_c;
    if (aligned_k) return *reinterpret_cast<const uint4*>(src);
    const uint32_t rem = (k0 + a_c < K) ? (K - (k0 + a_c)) : 0u;
    auto rd16 = [&](uint32_t j) -> uint32_t {
        if (j >= rem) return 0u;
        uint16_t bits = 0u;
        memcpy(&bits, src + j, 2);
        return static_cast<uint32_t>(bits);
    };
    uint4 out;
    out.x = rd16(0u) | (rd16(1u) << 16u);
    out.y = rd16(2u) | (rd16(3u) << 16u);
    out.z = rd16(4u) | (rd16(5u) << 16u);
    out.w = rd16(6u) | (rd16(7u) << 16u);
    return out;
}

template <uint32_t BM>
static __device__ __forceinline__ Moe3DRegA6 moe3d_tc96_prefetch_sA(
    const __nv_bfloat16* __restrict__ x_bf16, const int32_t (&s_row)[BM],
    uint32_t tid, uint32_t m_len, uint32_t k0, uint32_t K, bool aligned_k)
{
    const uint32_t a_m0 = tid >> 4u;
    const uint32_t a_c  = (tid & 15u) << 3u;
    Moe3DRegA6 reg{};
    if (a_m0 +  0u < m_len) reg.v0 = moe3d_tc96_load_a_vec(x_bf16, s_row[a_m0 +  0u], k0, a_c, K, aligned_k);
    if (a_m0 + 16u < m_len) reg.v1 = moe3d_tc96_load_a_vec(x_bf16, s_row[a_m0 + 16u], k0, a_c, K, aligned_k);
    if (BM > 32 && a_m0 + 32u < m_len) reg.v2 = moe3d_tc96_load_a_vec(x_bf16, s_row[a_m0 + 32u], k0, a_c, K, aligned_k);
    if (BM > 32 && a_m0 + 48u < m_len) reg.v3 = moe3d_tc96_load_a_vec(x_bf16, s_row[a_m0 + 48u], k0, a_c, K, aligned_k);
    if (BM > 32 && m_len > 64u) {
        if (a_m0 + 64u < m_len) reg.v4 = moe3d_tc96_load_a_vec(x_bf16, s_row[a_m0 + 64u], k0, a_c, K, aligned_k);
        if (a_m0 + 80u < m_len) reg.v5 = moe3d_tc96_load_a_vec(x_bf16, s_row[a_m0 + 80u], k0, a_c, K, aligned_k);
    }
    return reg;
}

template <uint32_t BM>
static __device__ __forceinline__ void moe3d_tc96_store_sA(
    uint16_t (&sA)[BM][136], const Moe3DRegA6& reg, uint32_t tid, uint32_t m_len)
{
    const uint32_t a_m0 = tid >> 4u;
    const uint32_t a_c  = (tid & 15u) << 3u;
    if (a_m0 +  0u < m_len) *reinterpret_cast<uint4*>(&sA[a_m0 +  0u][a_c]) = reg.v0;
    if (a_m0 + 16u < m_len) *reinterpret_cast<uint4*>(&sA[a_m0 + 16u][a_c]) = reg.v1;
    if (BM > 32 && a_m0 + 32u < m_len) *reinterpret_cast<uint4*>(&sA[a_m0 + 32u][a_c]) = reg.v2;
    if (BM > 32 && a_m0 + 48u < m_len) *reinterpret_cast<uint4*>(&sA[a_m0 + 48u][a_c]) = reg.v3;
    if (BM > 32 && m_len > 64u) {
        if (a_m0 + 64u < m_len) *reinterpret_cast<uint4*>(&sA[a_m0 + 64u][a_c]) = reg.v4;
        if (a_m0 + 80u < m_len) *reinterpret_cast<uint4*>(&sA[a_m0 + 80u][a_c]) = reg.v5;
    }
}

static __device__ __forceinline__ void moe3d_tc96_load_sA_direct(
    uint16_t (&sA)[96][136], const __nv_bfloat16* __restrict__ x_bf16, const int32_t (&s_row)[96],
    uint32_t tid, uint32_t m_len, uint32_t k0, uint32_t K, bool aligned_k)
{
    const uint32_t a_m0 = tid >> 4u;
    const uint32_t a_c  = (tid & 15u) << 3u;
    for (uint32_t m = a_m0; m < m_len; m += 16u) {
        *reinterpret_cast<uint4*>(&sA[m][a_c]) = moe3d_tc96_load_a_vec(x_bf16, s_row[m], k0, a_c, K, aligned_k);
    }
}

/* Each four-warp group owns one 16-row fragment for BM32, up to three
 * for BM96. Keep the same 16x8x16 operations and K order in both. */
template <uint32_t BM>
static __device__ __forceinline__ void moe3d_tc96_mma_128(
    const uint16_t (&sA)[BM][136],
    const uint16_t (&sB)[64][136],
    uint32_t m_len, Moe3DTcAcc24& acc)
{
    static_assert(BM == 32 || BM == 96);
    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5u;
    const uint32_t lane   = tid & 31u;
    const uint32_t m_warp = warp >> 2u;
    const uint32_t n_base = (warp & 3u) * 16u;
    const uint32_t m0     = m_warp * (BM == 32 ? 16u : 32u);
    const uint32_t m2     = 64u + m_warp * 16u;
    if (m0 >= m_len) return;
    const uint32_t ldm_r  = lane & 15u;
    const uint32_t ldm_c  = (lane >> 4u) * 8u;
    const uint32_t ldb_r  = ((lane >> 4u) * 8u) + (lane & 7u);
    const uint32_t ldb_c  = ((lane >> 3u) & 1u) * 8u;
    const bool has_m1 = (BM > 32 && m0 + 16u < m_len);
    const bool has_m2 = (BM > 32 && m2 < m_len);
    #pragma unroll
    for (uint32_t ks = 0u; ks < 8u; ++ks) {
        const uint32_t ko = ks * 16u;
        uint32_t b00, b01, b10, b11, a0, a1, a2, a3;
        moe3d_ldmatrix_x4(b00, b01, b10, b11, &sB[n_base + ldb_r][ko + ldb_c]);
        moe3d_ldmatrix_x4(a0, a1, a2, a3, &sA[m0 + ldm_r][ko + ldm_c]);
        moe3d_mma_m16n8k16_bf16(acc.c00_0, acc.c00_1, acc.c00_2, acc.c00_3, a0, a1, a2, a3, b00, b01);
        moe3d_mma_m16n8k16_bf16(acc.c01_0, acc.c01_1, acc.c01_2, acc.c01_3, a0, a1, a2, a3, b10, b11);
        if (has_m1) {
            moe3d_ldmatrix_x4(a0, a1, a2, a3, &sA[m0 + 16u + ldm_r][ko + ldm_c]);
            moe3d_mma_m16n8k16_bf16(acc.c10_0, acc.c10_1, acc.c10_2, acc.c10_3, a0, a1, a2, a3, b00, b01);
            moe3d_mma_m16n8k16_bf16(acc.c11_0, acc.c11_1, acc.c11_2, acc.c11_3, a0, a1, a2, a3, b10, b11);
        }
        if (has_m2) {
            moe3d_ldmatrix_x4(a0, a1, a2, a3, &sA[m2 + ldm_r][ko + ldm_c]);
            moe3d_mma_m16n8k16_bf16(acc.c20_0, acc.c20_1, acc.c20_2, acc.c20_3, a0, a1, a2, a3, b00, b01);
            moe3d_mma_m16n8k16_bf16(acc.c21_0, acc.c21_1, acc.c21_2, acc.c21_3, a0, a1, a2, a3, b10, b11);
        }
    }
}

template <uint32_t BM>
static __device__ __forceinline__ void moe3d_tc96_scale_acc(
    Moe3DTcAcc24& a,
    const float (&s_xsc)[BM], uint32_t m_warp, uint32_t m_len, uint32_t g,
    float sc00, float sc01, float sc10, float sc11)
{
    const uint32_t m0 = m_warp * (BM == 32 ? 16u : 32u);
    const uint32_t m2 = 64u + m_warp * 16u;
    if (m0 >= m_len) return;
    const float xm0 = (m0 + g      < m_len) ? s_xsc[m0 + g]      : 0.0f;
    const float xm1 = (m0 + g + 8u < m_len) ? s_xsc[m0 + g + 8u] : 0.0f;
    a.c00_0 *= xm0 * sc00; a.c00_1 *= xm0 * sc01; a.c00_2 *= xm1 * sc00; a.c00_3 *= xm1 * sc01;
    a.c01_0 *= xm0 * sc10; a.c01_1 *= xm0 * sc11; a.c01_2 *= xm1 * sc10; a.c01_3 *= xm1 * sc11;
    if (BM > 32 && m0 + 16u < m_len) {
        const float xm2 = (m0 + 16u + g      < m_len) ? s_xsc[m0 + 16u + g]      : 0.0f;
        const float xm3 = (m0 + 16u + g + 8u < m_len) ? s_xsc[m0 + 16u + g + 8u] : 0.0f;
        a.c10_0 *= xm2 * sc00; a.c10_1 *= xm2 * sc01; a.c10_2 *= xm3 * sc00; a.c10_3 *= xm3 * sc01;
        a.c11_0 *= xm2 * sc10; a.c11_1 *= xm2 * sc11; a.c11_2 *= xm3 * sc10; a.c11_3 *= xm3 * sc11;
    }
    if (BM > 32 && m2 < m_len) {
        const float xm4 = (m2 + g      < m_len) ? s_xsc[m2 + g]      : 0.0f;
        const float xm5 = (m2 + g + 8u < m_len) ? s_xsc[m2 + g + 8u] : 0.0f;
        a.c20_0 *= xm4 * sc00; a.c20_1 *= xm4 * sc01; a.c20_2 *= xm5 * sc00; a.c20_3 *= xm5 * sc01;
        a.c21_0 *= xm4 * sc10; a.c21_1 *= xm4 * sc11; a.c21_2 *= xm5 * sc10; a.c21_3 *= xm5 * sc11;
    }
}

/* GU Epilogue (BM=96, BN=64): coalesced 128-bit STG.128 cs BF16 via s_act[96][64] OR fused H32 via s_out[96][65]! */
template <uint32_t BM, class ActParams>
static __device__ __forceinline__ void moe3d_tc96_gu_epilogue(
    uint16_t (&s_act)[BM][64],
    float    (&s_out)[BM][65],
    __nv_bfloat16* __restrict__ d_act_bf16,
    uint32_t slot_start, uint32_t m_len, uint32_t bn, uint32_t N,
    uint32_t tid, uint32_t warp, uint32_t lane, uint32_t m_warp, uint32_t n_base, uint32_t g, uint32_t t,
    const Moe3DTcAcc24& ag, const Moe3DTcAcc24& au,
    uint32_t act_kind, ActParams act_params, uint32_t do_out_fwht32)
{
    const uint32_t m0 = m_warp * (BM == 32 ? 16u : 32u);
    const uint32_t m2 = 64u + m_warp * 16u;
    const uint32_t lc0 = n_base + t * 2u;
    const uint32_t lc1 = lc0 + 8u;
    const bool active_w = (m0 < m_len);
    const bool has_m1   = (BM > 32 && m0 + 16u < m_len);
    const bool has_m2   = (BM > 32 && m2 < m_len);

    __syncthreads(); /* ensure all warps finished reading sA/sB before aliasing smem! */
    if (!do_out_fwht32) {
        if (active_w) {
            auto st_p = [&](uint32_t mr, uint32_t lc, float gx0, float ux0, float gx1, float ux1) {
                if (mr < m_len) {
                    const float v0 = moe3d_apply_act(gx0, ux0, act_kind, act_params);
                    const float v1 = moe3d_apply_act(gx1, ux1, act_kind, act_params);
                    *reinterpret_cast<uint32_t*>(&s_act[mr][lc]) = pack_bf16x2_u32(v0, v1);
                }
            };
            st_p(m0 + g,      lc0, ag.c00_0, au.c00_0, ag.c00_1, au.c00_1);
            st_p(m0 + g + 8u, lc0, ag.c00_2, au.c00_2, ag.c00_3, au.c00_3);
            st_p(m0 + g,      lc1, ag.c01_0, au.c01_0, ag.c01_1, au.c01_1);
            st_p(m0 + g + 8u, lc1, ag.c01_2, au.c01_2, ag.c01_3, au.c01_3);
            if (has_m1) {
                st_p(m0 + 16u + g,      lc0, ag.c10_0, au.c10_0, ag.c10_1, au.c10_1);
                st_p(m0 + 24u + g,      lc0, ag.c10_2, au.c10_2, ag.c10_3, au.c10_3);
                st_p(m0 + 16u + g,      lc1, ag.c11_0, au.c11_0, ag.c11_1, au.c11_1);
                st_p(m0 + 24u + g,      lc1, ag.c11_2, au.c11_2, ag.c11_3, au.c11_3);
            }
            if (has_m2) {
                st_p(m2 + g,      lc0, ag.c20_0, au.c20_0, ag.c20_1, au.c20_1);
                st_p(m2 + g + 8u, lc0, ag.c20_2, au.c20_2, ag.c20_3, au.c20_3);
                st_p(m2 + g,      lc1, ag.c21_0, au.c21_0, ag.c21_1, au.c21_1);
                st_p(m2 + g + 8u, lc1, ag.c21_2, au.c21_2, ag.c21_3, au.c21_3);
            }
        }
        __syncthreads();
        const bool fast_stg = (bn + 64u <= N) && ((N & 7u) == 0u)
                           && ((reinterpret_cast<uintptr_t>(d_act_bf16) & 15ULL) == 0ULL);
        if (fast_stg) {
            for (uint32_t i = tid; i < m_len * 8u; i += 256u) {
                const uint32_t mr = i >> 3u;
                const uint32_t c  = (i & 7u) << 3u;
                const uint4 v = *reinterpret_cast<const uint4*>(&s_act[mr][c]);
                uint4* dst = reinterpret_cast<uint4*>(d_act_bf16 + static_cast<size_t>(slot_start + mr) * N + bn + c);
                moe3d_st_u4_cs(dst, v);
            }
        } else {
            for (uint32_t i = tid; i < m_len * 64u; i += 256u) {
                const uint32_t mr = i >> 6u;
                const uint32_t c  = i & 63u;
                if (bn + c < N) {
                    uint16_t bits = s_act[mr][c];
                    __nv_bfloat16 bf; memcpy(&bf, &bits, 2);
                    d_act_bf16[static_cast<size_t>(slot_start + mr) * N + bn + c] = bf;
                }
            }
        }
    } else {
        if (active_w) {
            auto st_sm = [&](uint32_t mr, uint32_t lc, float gx0, float ux0, float gx1, float ux1) {
                if (mr < m_len) {
                    s_out[mr][lc]      = moe3d_apply_act(gx0, ux0, act_kind, act_params);
                    s_out[mr][lc + 1u] = moe3d_apply_act(gx1, ux1, act_kind, act_params);
                }
            };
            st_sm(m0 + g,      lc0, ag.c00_0, au.c00_0, ag.c00_1, au.c00_1);
            st_sm(m0 + g + 8u, lc0, ag.c00_2, au.c00_2, ag.c00_3, au.c00_3);
            st_sm(m0 + g,      lc1, ag.c01_0, au.c01_0, ag.c01_1, au.c01_1);
            st_sm(m0 + g + 8u, lc1, ag.c01_2, au.c01_2, ag.c01_3, au.c01_3);
            if (has_m1) {
                st_sm(m0 + 16u + g,      lc0, ag.c10_0, au.c10_0, ag.c10_1, au.c10_1);
                st_sm(m0 + 24u + g,      lc0, ag.c10_2, au.c10_2, ag.c10_3, au.c10_3);
                st_sm(m0 + 16u + g,      lc1, ag.c11_0, au.c11_0, ag.c11_1, au.c11_1);
                st_sm(m0 + 24u + g,      lc1, ag.c11_2, au.c11_2, ag.c11_3, au.c11_3);
            }
            if (has_m2) {
                st_sm(m2 + g,      lc0, ag.c20_0, au.c20_0, ag.c20_1, au.c20_1);
                st_sm(m2 + g + 8u, lc0, ag.c20_2, au.c20_2, ag.c20_3, au.c20_3);
                st_sm(m2 + g,      lc1, ag.c21_0, au.c21_0, ag.c21_1, au.c21_1);
                st_sm(m2 + g + 8u, lc1, ag.c21_2, au.c21_2, ag.c21_3, au.c21_3);
            }
        }
        __syncthreads();
        for (uint32_t mr = warp; mr < m_len; mr += 8u) {
            __nv_bfloat16* dst = d_act_bf16 + static_cast<size_t>(slot_start + mr) * N;
            const float h0 = warp_fwht32(s_out[mr][lane], lane);
            if (bn + lane < N) dst[bn + lane] = __float2bfloat16_rn(h0);
            if (bn + 32u < N) {
                const float h1 = warp_fwht32(s_out[mr][32u + lane], lane);
                if (bn + 32u + lane < N) dst[bn + 32u + lane] = __float2bfloat16_rn(h1);
            }
        }
    }
}

/* Deterministic Atomic-Free Launch 6 Combine: sums weighted expert down slots in exact ascending k order! */
static __global__ __launch_bounds__(256, 4) void k_moe3d_pf_combine_det(
    const float*   __restrict__ d_down_slots,   /* [total_loc, H_out] already weighted by top_w */
    const int32_t* __restrict__ d_pair_to_slot, /* [M * top_k] */
    float*         __restrict__ d_y_out,        /* [M, H_out] */
    uint32_t M, uint32_t top_k, uint32_t H_out)
{
    BE_PDL_ENTRY();
    const uint32_t col = blockIdx.x * 256u + threadIdx.x;
    const uint32_t m   = blockIdx.y;
    if (m < M && col < H_out) {
        const size_t base = static_cast<size_t>(m) * top_k;
        float sum = 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            const int32_t sl = d_pair_to_slot[base + k];
            if (sl >= 0) {
                sum += d_down_slots[static_cast<size_t>(sl) * H_out + col];
            }
        }
        d_y_out[static_cast<size_t>(m) * H_out + col] = sum;
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* Wave 15B Persisting-L2 N-Slab Deterministic Prefill Combine + Streaming `.cs` Flush (strict 0-ULP vs k_moe3d_pf_combine_det). */
static __global__ __launch_bounds__(256, 4) void k_moe3d_pf_combine_det_nslab(
    const float*   __restrict__ d_slab,         /* [total_loc, slab_stride_n] weighted by top_w, pinned in L2 */
    const int32_t* __restrict__ d_pair_to_slot, /* [M * top_k] */
    float*         __restrict__ d_y_out,        /* [M, H_out] streaming .cs output */
    uint32_t M, uint32_t top_k, uint32_t H_out,
    uint32_t n_start, uint32_t cur_n, uint32_t slab_stride_n)
{
    BE_PDL_ENTRY();
    const uint32_t local_col = blockIdx.x * 256u + threadIdx.x;
    const uint32_t m         = blockIdx.y;
    const uint32_t gcol      = n_start + local_col;
    if (m < M && local_col < cur_n && gcol < H_out) {
        const size_t base = static_cast<size_t>(m) * top_k;
        float sum = 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            const int32_t sl = d_pair_to_slot[base + k];
            if (sl >= 0) {
                sum += d_slab[static_cast<size_t>(sl) * slab_stride_n + local_col];
            }
        }
        bloodengine::spark::w15b::be_store_u32_cs(
            &d_y_out[static_cast<size_t>(m) * H_out + gcol], __float_as_uint(sum));
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* Single / Down Epilogue (BM=96, 64 cols per call): SMEM-staged 32-lane coalesced store (det) or atomicAdd fallback! */
template <bool IS_DOWN_SCATTER, uint32_t BM>
static __device__ __forceinline__ void moe3d_tc96_single_epilogue(
    float (&s_out)[BM][65],
    float* __restrict__ d_out,
    const int32_t (&s_tok)[BM], const float (&s_wt)[BM],
    uint32_t slot_start, uint32_t m_len, uint32_t bn_sub, uint32_t N,
    uint32_t warp, uint32_t lane, uint32_t m_warp, uint32_t n_base, uint32_t g, uint32_t t,
    const Moe3DTcAcc24& a, bool det_slot_write = false,
    uint32_t n_start = 0u, uint32_t n_end_lim = 0u, uint32_t dst_stride = 0u)
{
    const uint32_t m0 = m_warp * (BM == 32 ? 16u : 32u);
    const uint32_t m2 = 64u + m_warp * 16u;
    const uint32_t lc0 = n_base + t * 2u;
    const uint32_t lc1 = lc0 + 8u;
    const bool active_w = (m0 < m_len);
    const bool has_m1   = (BM > 32 && m0 + 16u < m_len);
    const bool has_m2   = (BM > 32 && m2 < m_len);
    const uint32_t col_lim    = (n_end_lim != 0u) ? n_end_lim : N;
    const uint32_t out_stride = (dst_stride != 0u) ? dst_stride : N;

    if constexpr (IS_DOWN_SCATTER) {
        __syncthreads();
        if (active_w) {
            auto st_w = [&](uint32_t mr, uint32_t lc, float x0, float x1) {
                if (mr < m_len) {
                    const float w = s_wt[mr];
                    s_out[mr][lc]      = x0 * w;
                    s_out[mr][lc + 1u] = x1 * w;
                }
            };
            st_w(m0 + g,      lc0, a.c00_0, a.c00_1);
            st_w(m0 + g + 8u, lc0, a.c00_2, a.c00_3);
            st_w(m0 + g,      lc1, a.c01_0, a.c01_1);
            st_w(m0 + g + 8u, lc1, a.c01_2, a.c01_3);
            if (has_m1) {
                st_w(m0 + 16u + g,      lc0, a.c10_0, a.c10_1);
                st_w(m0 + 24u + g,      lc0, a.c10_2, a.c10_3);
                st_w(m0 + 16u + g,      lc1, a.c11_0, a.c11_1);
                st_w(m0 + 24u + g,      lc1, a.c11_2, a.c11_3);
            }
            if (has_m2) {
                st_w(m2 + g,      lc0, a.c20_0, a.c20_1);
                st_w(m2 + g + 8u, lc0, a.c20_2, a.c20_3);
                st_w(m2 + g,      lc1, a.c21_0, a.c21_1);
                st_w(m2 + g + 8u, lc1, a.c21_2, a.c21_3);
            }
        }
        __syncthreads();
        (void)s_tok;
        (void)det_slot_write;
        const uint32_t loc_bn = bn_sub - n_start;
        for (uint32_t mr = warp; mr < m_len; mr += 8u) {
            float* dst = d_out + static_cast<size_t>(slot_start + mr) * out_stride;
            if (bn_sub + lane < col_lim)       dst[loc_bn + lane]       = s_out[mr][lane];
            if (bn_sub + 32u + lane < col_lim) dst[loc_bn + 32u + lane] = s_out[mr][32u + lane];
        }
    } else {
        if (!active_w) return;
        auto wr_f = [&](uint32_t mr, uint32_t lc, float x0, float x1) {
            if (mr < m_len) {
                float* dst = d_out + static_cast<size_t>(slot_start + mr) * out_stride;
                const uint32_t col0 = bn_sub + lc, col1 = col0 + 1u;
                if (col0 < col_lim) dst[col0 - n_start] = x0;
                if (col1 < col_lim) dst[col1 - n_start] = x1;
            }
        };
        wr_f(m0 + g,      lc0, a.c00_0, a.c00_1);
        wr_f(m0 + g + 8u, lc0, a.c00_2, a.c00_3);
        wr_f(m0 + g,      lc1, a.c01_0, a.c01_1);
        wr_f(m0 + g + 8u, lc1, a.c01_2, a.c01_3);
        if (has_m1) {
            wr_f(m0 + 16u + g,      lc0, a.c10_0, a.c10_1);
            wr_f(m0 + 24u + g,      lc0, a.c10_2, a.c10_3);
            wr_f(m0 + 16u + g,      lc1, a.c11_0, a.c11_1);
            wr_f(m0 + 24u + g,      lc1, a.c11_2, a.c11_3);
        }
        if (has_m2) {
            wr_f(m2 + g,      lc0, a.c20_0, a.c20_1);
            wr_f(m2 + g + 8u, lc0, a.c20_2, a.c20_3);
            wr_f(m2 + g,      lc1, a.c21_0, a.c21_1);
            wr_f(m2 + g + 8u, lc1, a.c21_2, a.c21_3);
        }
    }
}

/* ---- 8a. Cooperative sB Decoder & Grouped TC Kernels: NVFP4 (BM=96, BN=64 GU / BN=128 Down, BOS-safe BF16!) ---- */

static __device__ __forceinline__ void moe3d_tc96_decode_nvfp4_fast(
    uint16_t (&sB)[64][136], uint32_t r, uint32_t q, uint4 w4, uint16_t s2)
{
    const float2 sc2 = moe3d_ue4m3x2_to_f32x2(s2);
    *reinterpret_cast<uint4*>(&sB[r][q * 32u +  0u]) = moe3d_e2m1x8_scaled_to_bf16x8(w4.x, sc2.x);
    *reinterpret_cast<uint4*>(&sB[r][q * 32u +  8u]) = moe3d_e2m1x8_scaled_to_bf16x8(w4.y, sc2.x);
    *reinterpret_cast<uint4*>(&sB[r][q * 32u + 16u]) = moe3d_e2m1x8_scaled_to_bf16x8(w4.z, sc2.y);
    *reinterpret_cast<uint4*>(&sB[r][q * 32u + 24u]) = moe3d_e2m1x8_scaled_to_bf16x8(w4.w, sc2.y);
}

static __device__ __forceinline__ void moe3d_tc96_load_sB_nvfp4_slow(
    uint16_t (&sB)[64][136],
    const Moe3DProj& proj, uint32_t local_e, uint32_t bn_sub, uint32_t k0, uint32_t r, uint32_t q)
{
    const uint32_t col_base = k0 + q * 32u;
    const uint32_t K = proj.K;
    if (bn_sub + r >= proj.N || col_base >= K) {
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) *reinterpret_cast<uint4*>(&sB[r][q * 32u + j * 8u]) = make_uint4(0u, 0u, 0u, 0u);
        return;
    }
    const uint32_t bpr  = (K + 1u) >> 1u;
    const uint32_t gpr  = (K + 15u) >> 4u;
    const size_t   erow = static_cast<size_t>(local_e) * proj.eff_stride_n() + proj.row_offset + (bn_sub + r);
    const uint8_t* wb   = reinterpret_cast<const uint8_t*>(proj.d_w) + erow * bpr;
    const uint8_t* sb   = reinterpret_cast<const uint8_t*>(proj.d_s) + erow * gpr;
    const uint32_t bo   = col_base >> 1u;
    auto rdu32 = [&](uint32_t off) -> uint32_t {
        uint32_t v = 0u;
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            if (off + j < bpr) v |= static_cast<uint32_t>(__ldg(&wb[off + j])) << (j * 8u);
        }
        return v;
    };
    const uint32_t go = col_base >> 4u;
    const float sc0 = (go + 0u < gpr) ? moe3d_ue4m3_to_f32(__ldg(&sb[go + 0u])) : 0.0f;
    const float sc1 = (go + 1u < gpr) ? moe3d_ue4m3_to_f32(__ldg(&sb[go + 1u])) : 0.0f;
    auto dec = [&](uint32_t word, float sc, uint32_t cs) -> uint4 {
        auto db = [&](uint32_t bv, uint32_t c0) -> uint32_t {
            const float v0 = (c0      < K) ? (decode_e2m1_f32(bv & 0xFu) * sc) : 0.0f;
            const float v1 = (c0 + 1u < K) ? (decode_e2m1_f32((bv >> 4u) & 0xFu) * sc) : 0.0f;
            return pack_bf16x2_u32(v0, v1);
        };
        return make_uint4(db(word & 0xFFu, cs + 0u), db((word >> 8u) & 0xFFu, cs + 2u),
                          db((word >> 16u) & 0xFFu, cs + 4u), db((word >> 24u) & 0xFFu, cs + 6u));
    };
    *reinterpret_cast<uint4*>(&sB[r][q * 32u +  0u]) = dec(rdu32(bo +  0u), sc0, col_base +  0u);
    *reinterpret_cast<uint4*>(&sB[r][q * 32u +  8u]) = dec(rdu32(bo +  4u), sc0, col_base +  8u);
    *reinterpret_cast<uint4*>(&sB[r][q * 32u + 16u]) = dec(rdu32(bo +  8u), sc1, col_base + 16u);
    *reinterpret_cast<uint4*>(&sB[r][q * 32u + 24u]) = dec(rdu32(bo + 12u), sc1, col_base + 24u);
}

template <class ActParams>
static __global__ __launch_bounds__(256, 2) void k_moe3d_grp_gu_nvfp4_tc(
    Moe3DProj gate, Moe3DProj up,
    const __nv_bfloat16* __restrict__ x_bf16,
    const float*         __restrict__ x_scale,
    const int32_t*       __restrict__ d_slot_tok,
    const Moe3DTileDesc* __restrict__ d_tiles,
    const uint32_t*      __restrict__ d_counters,
    __nv_bfloat16*       __restrict__ d_act_bf16,
    uint32_t act_kind, ActParams act_params, uint32_t do_out_fwht32)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) union {
        struct { uint16_t sA[96][136]; uint16_t sB[64][136]; } ab;
        uint16_t s_act[96][64];
        float    s_out[96][65];
    } smem;
    __shared__ int32_t s_tok[96];
    __shared__ float   s_xsc[96];

    const uint32_t tile_idx = blockIdx.y;
    const uint32_t bn       = blockIdx.x * 64u;
    if (tile_idx < d_counters[0] && bn < gate.N) {
        const Moe3DTileDesc tl = d_tiles[tile_idx];
        const uint32_t local_e    = tl.local_expert;
        const uint32_t slot_start = tl.slot_start;
        const uint32_t m_len      = tl.m_len;
        const uint32_t tid        = threadIdx.x;

        if (tid < 96u) {
            const int32_t tok = (tid < m_len) ? d_slot_tok[slot_start + tid] : 0;
            s_tok[tid] = tok;
            s_xsc[tid] = (tid < m_len && x_scale) ? x_scale[tok] : 1.0f;
        }
        moe3d_tc96_zero_pad_sA(smem.ab.sA, m_len, tid);
        __syncthreads();

        const uint32_t K   = gate.K;
        const uint32_t bpr = (K + 1u) >> 1u;
        const uint32_t gpr = (K + 15u) >> 4u;
        const bool fast_w  = ((K & 127u) == 0u) && ((bpr & 15u) == 0u) && ((gpr & 1u) == 0u)
                          && ((reinterpret_cast<uintptr_t>(gate.d_w) & 15ULL) == 0ULL)
                          && ((reinterpret_cast<uintptr_t>(up.d_w)   & 15ULL) == 0ULL)
                          && ((reinterpret_cast<uintptr_t>(gate.d_s) & 1ULL)  == 0ULL)
                          && ((reinterpret_cast<uintptr_t>(up.d_s)   & 1ULL)  == 0ULL)
                          && ((reinterpret_cast<uintptr_t>(x_bf16)   & 15ULL) == 0ULL);

        Moe3DTcAcc24 ag{}, au{};
        if (fast_w) {
            const uint32_t r   = tid >> 2u;
            const uint32_t q   = tid & 3u;
            const bool row_ok  = (bn + r < gate.N);
            const uint32_t sr  = row_ok ? (bn + r) : (gate.N - 1u);
            const size_t er_g  = static_cast<size_t>(local_e) * gate.eff_stride_n() + gate.row_offset + sr;
            const size_t er_u  = static_cast<size_t>(local_e) * up.eff_stride_n()   + up.row_offset   + sr;
            const uint4*    w4g_p = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(gate.d_w) + er_g * bpr);
            const uint4*    w4u_p = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(up.d_w)   + er_u * bpr);
            const uint16_t* s2g_p = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(gate.d_s) + er_g * gpr);
            const uint16_t* s2u_p = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(up.d_s)   + er_u * gpr);

            uint4 w4g = row_ok ? load_u4_l1_noalloc(w4g_p, q) : make_uint4(0u, 0u, 0u, 0u);
            uint16_t s2g = row_ok ? __ldg(&s2g_p[q]) : 0u;
            for (uint32_t k0 = 0u; k0 < K; k0 += 128u) {
                const Moe3DRegA6 regA = moe3d_tc96_prefetch_sA(x_bf16, s_tok, tid, m_len, k0, K, true);
                const size_t g_idx = static_cast<size_t>(k0 >> 5u) + q;
                const uint4    w4u = row_ok ? load_u4_l1_noalloc(w4u_p, g_idx) : make_uint4(0u, 0u, 0u, 0u);
                const uint16_t s2u = row_ok ? __ldg(&s2u_p[g_idx]) : 0u;
                if (row_ok) {
                    moe3d_tc96_decode_nvfp4_fast(smem.ab.sB, r, q, w4g, s2g);
                } else {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) *reinterpret_cast<uint4*>(&smem.ab.sB[r][q * 32u + j * 8u]) = make_uint4(0u, 0u, 0u, 0u);
                }
                moe3d_tc96_store_sA(smem.ab.sA, regA, tid, m_len);
                __syncthreads();
                moe3d_tc96_mma_128(smem.ab.sA, smem.ab.sB, m_len, ag);
                if (row_ok && k0 + 128u < K) {
                    w4g = load_u4_l1_noalloc(w4g_p, g_idx + 4u);
                    s2g = __ldg(&s2g_p[g_idx + 4u]);
                }
                __syncthreads();
                if (row_ok) moe3d_tc96_decode_nvfp4_fast(smem.ab.sB, r, q, w4u, s2u);
                __syncthreads();
                moe3d_tc96_mma_128(smem.ab.sA, smem.ab.sB, m_len, au);
                if (k0 + 128u < K) __syncthreads();
            }
        } else {
            const uint32_t r = tid >> 2u, q = tid & 3u;
            for (uint32_t k0 = 0u; k0 < K; k0 += 128u) {
                moe3d_tc96_load_sA_direct(smem.ab.sA, x_bf16, s_tok, tid, m_len, k0, K, false);
                moe3d_tc96_load_sB_nvfp4_slow(smem.ab.sB, gate, local_e, bn, k0, r, q);
                __syncthreads();
                moe3d_tc96_mma_128(smem.ab.sA, smem.ab.sB, m_len, ag);
                __syncthreads();
                moe3d_tc96_load_sB_nvfp4_slow(smem.ab.sB, up, local_e, bn, k0, r, q);
                __syncthreads();
                moe3d_tc96_mma_128(smem.ab.sA, smem.ab.sB, m_len, au);
                if (k0 + 128u < K) __syncthreads();
            }
        }

        const uint32_t warp   = tid >> 5u;
        const uint32_t lane   = tid & 31u;
        const uint32_t m_warp = warp >> 2u;
        const uint32_t n_base = (warp & 3u) * 16u;
        const uint32_t g      = lane >> 2u;
        const uint32_t t      = lane & 3u;
        const float ig_g = gate.d_b ? __ldg(&reinterpret_cast<const float*>(gate.d_b)[local_e]) : 1.0f;
        const float ig_u = up.d_b   ? __ldg(&reinterpret_cast<const float*>(up.d_b)[local_e])   : 1.0f;
        moe3d_tc96_scale_acc(ag, s_xsc, m_warp, m_len, g, ig_g, ig_g, ig_g, ig_g);
        moe3d_tc96_scale_acc(au, s_xsc, m_warp, m_len, g, ig_u, ig_u, ig_u, ig_u);
        moe3d_tc96_gu_epilogue(smem.s_act, smem.s_out, d_act_bf16, slot_start, m_len, bn, gate.N,
                               tid, warp, lane, m_warp, n_base, g, t, ag, au, act_kind, act_params, do_out_fwht32);
    }
    __syncthreads();
    BE_PDL_TAIL();
}

template <bool IS_DOWN_SCATTER>
static __global__ __launch_bounds__(256, 2) void k_moe3d_grp_single_nvfp4_tc(
    Moe3DProj proj,
    const __nv_bfloat16* __restrict__ x_bf16,
    const float*         __restrict__ x_scale,
    const int32_t*       __restrict__ d_slot_tok,
    const float*         __restrict__ d_slot_wt,
    const Moe3DTileDesc* __restrict__ d_tiles,
    const uint32_t*      __restrict__ d_counters,
    float*               __restrict__ d_out,
    uint32_t x_per_slot)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) union {
        struct { uint16_t sA[96][136]; uint16_t sB[64][136]; } ab;
        float s_out[96][65];
    } smem;
    __shared__ int32_t s_row[96];
    __shared__ int32_t s_tok[96];
    __shared__ float   s_wt[96];
    __shared__ float   s_xsc[96];

    const uint32_t tile_idx = blockIdx.y;
    const uint32_t bn       = IS_DOWN_SCATTER ? (blockIdx.x * 128u) : (blockIdx.x * 64u);
    if (tile_idx < d_counters[0] && bn < proj.N) {
        const Moe3DTileDesc tl = d_tiles[tile_idx];
        const uint32_t local_e    = tl.local_expert;
        const uint32_t slot_start = tl.slot_start;
        const uint32_t m_len      = tl.m_len;
        const uint32_t tid        = threadIdx.x;

        if (tid < 96u) {
            const int32_t tok = (tid < m_len) ? d_slot_tok[slot_start + tid] : 0;
            const int32_t rw  = x_per_slot ? static_cast<int32_t>(slot_start + tid) : tok;
            s_tok[tid] = tok;
            s_row[tid] = rw;
            s_wt[tid]  = (tid < m_len) ? d_slot_wt[slot_start + tid] : 0.0f;
            s_xsc[tid] = (tid < m_len && x_scale) ? x_scale[rw] : 1.0f;
        }
        moe3d_tc96_zero_pad_sA(smem.ab.sA, m_len, tid);
        __syncthreads();

        const uint32_t K   = proj.K;
        const uint32_t bpr = (K + 1u) >> 1u;
        const uint32_t gpr = (K + 15u) >> 4u;
        const bool fast_w  = ((K & 127u) == 0u) && ((bpr & 15u) == 0u) && ((gpr & 1u) == 0u)
                          && ((reinterpret_cast<uintptr_t>(proj.d_w) & 15ULL) == 0ULL)
                          && ((reinterpret_cast<uintptr_t>(proj.d_s) & 1ULL)  == 0ULL)
                          && ((reinterpret_cast<uintptr_t>(x_bf16)   & 15ULL) == 0ULL);
        const bool has_n1  = IS_DOWN_SCATTER && (bn + 64u < proj.N);

        Moe3DTcAcc24 a0{}, a1{};
        if (fast_w) {
            const uint32_t r   = tid >> 2u;
            const uint32_t q   = tid & 3u;
            const bool row0_ok = (bn + r < proj.N);
            const bool row1_ok = has_n1 && (bn + 64u + r < proj.N);
            const uint32_t sr0 = row0_ok ? (bn + r)       : (proj.N - 1u);
            const uint32_t sr1 = row1_ok ? (bn + 64u + r) : (proj.N - 1u);
            const size_t er0   = static_cast<size_t>(local_e) * proj.eff_stride_n() + proj.row_offset + sr0;
            const size_t er1   = static_cast<size_t>(local_e) * proj.eff_stride_n() + proj.row_offset + sr1;
            const uint4*    w4a_p = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(proj.d_w) + er0 * bpr);
            const uint4*    w4b_p = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(proj.d_w) + er1 * bpr);
            const uint16_t* s2a_p = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(proj.d_s) + er0 * gpr);
            const uint16_t* s2b_p = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(proj.d_s) + er1 * gpr);

            uint4 w4a = row0_ok ? load_u4_l1_noalloc(w4a_p, q) : make_uint4(0u, 0u, 0u, 0u);
            uint16_t s2a = row0_ok ? __ldg(&s2a_p[q]) : 0u;
            for (uint32_t k0 = 0u; k0 < K; k0 += 128u) {
                const Moe3DRegA6 regA = moe3d_tc96_prefetch_sA(x_bf16, s_row, tid, m_len, k0, K, true);
                const size_t g_idx = static_cast<size_t>(k0 >> 5u) + q;
                uint4 w4b = make_uint4(0u, 0u, 0u, 0u);
                uint16_t s2b = 0u;
                if constexpr (IS_DOWN_SCATTER) {
                    if (row1_ok) {
                        w4b = load_u4_l1_noalloc(w4b_p, g_idx);
                        s2b = __ldg(&s2b_p[g_idx]);
                    }
                }
                if (row0_ok) {
                    moe3d_tc96_decode_nvfp4_fast(smem.ab.sB, r, q, w4a, s2a);
                } else {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) *reinterpret_cast<uint4*>(&smem.ab.sB[r][q * 32u + j * 8u]) = make_uint4(0u, 0u, 0u, 0u);
                }
                moe3d_tc96_store_sA(smem.ab.sA, regA, tid, m_len);
                __syncthreads();
                moe3d_tc96_mma_128(smem.ab.sA, smem.ab.sB, m_len, a0);
                if (row0_ok && k0 + 128u < K) {
                    w4a = load_u4_l1_noalloc(w4a_p, g_idx + 4u);
                    s2a = __ldg(&s2a_p[g_idx + 4u]);
                }
                if constexpr (IS_DOWN_SCATTER) {
                    if (has_n1) {
                        __syncthreads();
                        if (row1_ok) {
                            moe3d_tc96_decode_nvfp4_fast(smem.ab.sB, r, q, w4b, s2b);
                        } else {
                            #pragma unroll
                            for (uint32_t j = 0u; j < 4u; ++j) *reinterpret_cast<uint4*>(&smem.ab.sB[r][q * 32u + j * 8u]) = make_uint4(0u, 0u, 0u, 0u);
                        }
                        __syncthreads();
                        moe3d_tc96_mma_128(smem.ab.sA, smem.ab.sB, m_len, a1);
                    }
                }
                if (k0 + 128u < K) __syncthreads();
            }
        } else {
            const uint32_t r = tid >> 2u, q = tid & 3u;
            for (uint32_t k0 = 0u; k0 < K; k0 += 128u) {
                moe3d_tc96_load_sA_direct(smem.ab.sA, x_bf16, s_row, tid, m_len, k0, K, false);
                moe3d_tc96_load_sB_nvfp4_slow(smem.ab.sB, proj, local_e, bn, k0, r, q);
                __syncthreads();
                moe3d_tc96_mma_128(smem.ab.sA, smem.ab.sB, m_len, a0);
                if constexpr (IS_DOWN_SCATTER) {
                    if (has_n1) {
                        __syncthreads();
                        moe3d_tc96_load_sB_nvfp4_slow(smem.ab.sB, proj, local_e, bn + 64u, k0, r, q);
                        __syncthreads();
                        moe3d_tc96_mma_128(smem.ab.sA, smem.ab.sB, m_len, a1);
                    }
                }
                if (k0 + 128u < K) __syncthreads();
            }
        }

        const uint32_t warp   = tid >> 5u;
        const uint32_t lane   = tid & 31u;
        const uint32_t m_warp = warp >> 2u;
        const uint32_t n_base = (warp & 3u) * 16u;
        const uint32_t g      = lane >> 2u;
        const uint32_t t      = lane & 3u;
        const float ig = proj.d_b ? __ldg(&reinterpret_cast<const float*>(proj.d_b)[local_e]) : 1.0f;
        const bool det_wr = (x_per_slot == 2u);
        moe3d_tc96_scale_acc(a0, s_xsc, m_warp, m_len, g, ig, ig, ig, ig);
        moe3d_tc96_single_epilogue<IS_DOWN_SCATTER>(
            smem.s_out, d_out, s_tok, s_wt, slot_start, m_len, bn, proj.N, warp, lane, m_warp, n_base, g, t, a0, det_wr);
        if constexpr (IS_DOWN_SCATTER) {
            if (has_n1) {
                moe3d_tc96_scale_acc(a1, s_xsc, m_warp, m_len, g, ig, ig, ig, ig);
                moe3d_tc96_single_epilogue<true>(
                    smem.s_out, d_out, s_tok, s_wt, slot_start, m_len, bn + 64u, proj.N, warp, lane, m_warp, n_base, g, t, a1, det_wr);
            }
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* ---- 8a-2. Cooperative sB Decoder & Grouped TC Kernels: OCP MXFP8 (BM=96, BN=64 GU / BN=128 Down, BOS-safe BF16!) ---- */

static __device__ __forceinline__ void moe3d_tc96_decode_mxfp8_fast(
    uint16_t (&sB)[64][136], uint32_t r, uint32_t q, uint4 w0, uint4 w1, uint8_t sb)
{
    const float sc = decode_ue8m0_f32(sb);
    auto dec8 = [&](uint32_t a, uint32_t b) -> uint4 {
        const float4 f0 = moe3d_e4m3x4_to_f4(a);
        const float4 f1 = moe3d_e4m3x4_to_f4(b);
        return make_uint4(
            pack_bf16x2_u32(f0.x * sc, f0.y * sc),
            pack_bf16x2_u32(f0.z * sc, f0.w * sc),
            pack_bf16x2_u32(f1.x * sc, f1.y * sc),
            pack_bf16x2_u32(f1.z * sc, f1.w * sc));
    };
    *reinterpret_cast<uint4*>(&sB[r][q * 32u +  0u]) = dec8(w0.x, w0.y);
    *reinterpret_cast<uint4*>(&sB[r][q * 32u +  8u]) = dec8(w0.z, w0.w);
    *reinterpret_cast<uint4*>(&sB[r][q * 32u + 16u]) = dec8(w1.x, w1.y);
    *reinterpret_cast<uint4*>(&sB[r][q * 32u + 24u]) = dec8(w1.z, w1.w);
}

static __device__ __forceinline__ void moe3d_tc96_load_sB_mxfp8_slow(
    uint16_t (&sB)[64][136],
    const Moe3DProj& proj, uint32_t local_e, uint32_t bn_sub, uint32_t k0, uint32_t r, uint32_t q)
{
    const uint32_t col_base = k0 + q * 32u;
    const uint32_t K = proj.K;
    if (bn_sub + r >= proj.N || col_base >= K) {
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) *reinterpret_cast<uint4*>(&sB[r][q * 32u + j * 8u]) = make_uint4(0u, 0u, 0u, 0u);
        return;
    }
    const uint32_t gpr  = (K + 31u) >> 5u;
    const size_t   erow = static_cast<size_t>(local_e) * proj.eff_stride_n() + proj.row_offset + (bn_sub + r);
    const uint8_t* wb   = reinterpret_cast<const uint8_t*>(proj.d_w) + erow * K;
    const uint32_t go   = col_base >> 5u;
    float sc = 0.0f;
    if (go < gpr) {
        const uint8_t s_u8 = proj.has_compact_ue8m0()
            ? bloodengine::spark::w15b::be_compact_ue8m0_decode_u8(proj.compact_s, static_cast<uint32_t>(erow), go)
            : __ldg(&reinterpret_cast<const uint8_t*>(proj.d_s)[erow * gpr + go]);
        sc = decode_ue8m0_f32(s_u8);
    }
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const uint32_t c0 = col_base + j * 8u;
        auto d2 = [&](uint32_t c) -> uint32_t {
            const float v0 = (c      < K) ? (fp8_e4m3_to_f32(__ldg(&wb[c]))      * sc) : 0.0f;
            const float v1 = (c + 1u < K) ? (fp8_e4m3_to_f32(__ldg(&wb[c + 1u])) * sc) : 0.0f;
            return pack_bf16x2_u32(v0, v1);
        };
        *reinterpret_cast<uint4*>(&sB[r][q * 32u + j * 8u]) =
            make_uint4(d2(c0 + 0u), d2(c0 + 2u), d2(c0 + 4u), d2(c0 + 6u));
    }
}

template <class ActParams>
static __global__ __launch_bounds__(256, 2) void k_moe3d_grp_gu_mxfp8_tc(
    Moe3DProj gate, Moe3DProj up,
    const __nv_bfloat16* __restrict__ x_bf16,
    const float*         __restrict__ x_scale,
    const int32_t*       __restrict__ d_slot_tok,
    const Moe3DTileDesc* __restrict__ d_tiles,
    const uint32_t*      __restrict__ d_counters,
    __nv_bfloat16*       __restrict__ d_act_bf16,
    uint32_t act_kind, ActParams act_params, uint32_t do_out_fwht32)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) union {
        struct { uint16_t sA[96][136]; uint16_t sB[64][136]; } ab;
        uint16_t s_act[96][64];
        float    s_out[96][65];
    } smem;
    __shared__ int32_t s_tok[96];
    __shared__ float   s_xsc[96];

    const uint32_t tile_idx = blockIdx.y;
    const uint32_t bn       = blockIdx.x * 64u;
    if (tile_idx < d_counters[0] && bn < gate.N) {
        const Moe3DTileDesc tl = d_tiles[tile_idx];
        const uint32_t local_e    = tl.local_expert;
        const uint32_t slot_start = tl.slot_start;
        const uint32_t m_len      = tl.m_len;
        const uint32_t tid        = threadIdx.x;

        if (tid < 96u) {
            const int32_t tok = (tid < m_len) ? d_slot_tok[slot_start + tid] : 0;
            s_tok[tid] = tok;
            s_xsc[tid] = (tid < m_len && x_scale) ? x_scale[tok] : 1.0f;
        }
        moe3d_tc96_zero_pad_sA(smem.ab.sA, m_len, tid);
        __syncthreads();

        const uint32_t K   = gate.K;
        const uint32_t gpr = (K + 31u) >> 5u;
        const bool fast_w  = ((K & 127u) == 0u)
                          && ((reinterpret_cast<uintptr_t>(gate.d_w) & 15ULL) == 0ULL)
                          && ((reinterpret_cast<uintptr_t>(up.d_w)   & 15ULL) == 0ULL)
                          && ((reinterpret_cast<uintptr_t>(x_bf16)   & 15ULL) == 0ULL);

        Moe3DTcAcc24 ag{}, au{};
        if (fast_w) {
            const uint32_t r   = tid >> 2u;
            const uint32_t q   = tid & 3u;
            const bool row_ok  = (bn + r < gate.N);
            const uint32_t sr  = row_ok ? (bn + r) : (gate.N - 1u);
            const size_t er_g  = static_cast<size_t>(local_e) * gate.eff_stride_n() + gate.row_offset + sr;
            const size_t er_u  = static_cast<size_t>(local_e) * up.eff_stride_n()   + up.row_offset   + sr;
            const uint4* w4g_p = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(gate.d_w) + er_g * K);
            const uint4* w4u_p = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(up.d_w)   + er_u * K);
            const bool use_cg  = gate.has_compact_ue8m0();
            const bool use_cu  = up.has_compact_ue8m0();
            const uint8_t* sg_p = (!use_cg && gate.d_s) ? (reinterpret_cast<const uint8_t*>(gate.d_s) + er_g * gpr) : nullptr;
            const uint8_t* su_p = (!use_cu && up.d_s)   ? (reinterpret_cast<const uint8_t*>(up.d_s)   + er_u * gpr) : nullptr;
            uint8_t  cg_mode = 0u, cu_mode = 0u, cg_min = 0u, cu_min = 0u;
            uint64_t cg_off  = 0ULL, cu_off = 0ULL;
            if (row_ok && use_cg) {
                bloodengine::spark::w15b::be_compact_ue8m0_row_info(
                    gate.compact_s, static_cast<uint32_t>(er_g), &cg_mode, &cg_min, &cg_off);
            }
            if (row_ok && use_cu) {
                bloodengine::spark::w15b::be_compact_ue8m0_row_info(
                    up.compact_s, static_cast<uint32_t>(er_u), &cu_mode, &cu_min, &cu_off);
            }

            for (uint32_t k0 = 0u; k0 < K; k0 += 128u) {
                const Moe3DRegA6 regA = moe3d_tc96_prefetch_sA(x_bf16, s_tok, tid, m_len, k0, K, true);
                const size_t g_idx = static_cast<size_t>(k0 >> 5u) + q;
                if (row_ok) {
                    const uint4 w0 = load_u4_l1_noalloc(w4g_p, g_idx * 2ULL + 0ULL);
                    const uint4 w1 = load_u4_l1_noalloc(w4g_p, g_idx * 2ULL + 1ULL);
                    const uint8_t sg_b = use_cg
                        ? bloodengine::spark::w15b::be_compact_ue8m0_decode_from_row_u8(
                              gate.compact_s.payload, cg_off, cg_mode, cg_min, static_cast<uint32_t>(g_idx))
                        : __ldg(&sg_p[g_idx]);
                    moe3d_tc96_decode_mxfp8_fast(smem.ab.sB, r, q, w0, w1, sg_b);
                } else {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) *reinterpret_cast<uint4*>(&smem.ab.sB[r][q * 32u + j * 8u]) = make_uint4(0u, 0u, 0u, 0u);
                }
                moe3d_tc96_store_sA(smem.ab.sA, regA, tid, m_len);
                __syncthreads();
                moe3d_tc96_mma_128(smem.ab.sA, smem.ab.sB, m_len, ag);
                __syncthreads();
                if (row_ok) {
                    const uint4 w0 = load_u4_l1_noalloc(w4u_p, g_idx * 2ULL + 0ULL);
                    const uint4 w1 = load_u4_l1_noalloc(w4u_p, g_idx * 2ULL + 1ULL);
                    const uint8_t su_b = use_cu
                        ? bloodengine::spark::w15b::be_compact_ue8m0_decode_from_row_u8(
                              up.compact_s.payload, cu_off, cu_mode, cu_min, static_cast<uint32_t>(g_idx))
                        : __ldg(&su_p[g_idx]);
                    moe3d_tc96_decode_mxfp8_fast(smem.ab.sB, r, q, w0, w1, su_b);
                }
                __syncthreads();
                moe3d_tc96_mma_128(smem.ab.sA, smem.ab.sB, m_len, au);
                if (k0 + 128u < K) __syncthreads();
            }
        } else {
            const uint32_t r = tid >> 2u, q = tid & 3u;
            for (uint32_t k0 = 0u; k0 < K; k0 += 128u) {
                moe3d_tc96_load_sA_direct(smem.ab.sA, x_bf16, s_tok, tid, m_len, k0, K, false);
                moe3d_tc96_load_sB_mxfp8_slow(smem.ab.sB, gate, local_e, bn, k0, r, q);
                __syncthreads();
                moe3d_tc96_mma_128(smem.ab.sA, smem.ab.sB, m_len, ag);
                __syncthreads();
                moe3d_tc96_load_sB_mxfp8_slow(smem.ab.sB, up, local_e, bn, k0, r, q);
                __syncthreads();
                moe3d_tc96_mma_128(smem.ab.sA, smem.ab.sB, m_len, au);
                if (k0 + 128u < K) __syncthreads();
            }
        }

        const uint32_t warp   = tid >> 5u;
        const uint32_t lane   = tid & 31u;
        const uint32_t m_warp = warp >> 2u;
        const uint32_t n_base = (warp & 3u) * 16u;
        const uint32_t g      = lane >> 2u;
        const uint32_t t      = lane & 3u;
        moe3d_tc96_scale_acc(ag, s_xsc, m_warp, m_len, g, 1.0f, 1.0f, 1.0f, 1.0f);
        moe3d_tc96_scale_acc(au, s_xsc, m_warp, m_len, g, 1.0f, 1.0f, 1.0f, 1.0f);
        moe3d_tc96_gu_epilogue(smem.s_act, smem.s_out, d_act_bf16, slot_start, m_len, bn, gate.N,
                               tid, warp, lane, m_warp, n_base, g, t, ag, au, act_kind, act_params, do_out_fwht32);
    }
    __syncthreads();
    BE_PDL_TAIL();
}

template <bool IS_DOWN_SCATTER>
static __global__ __launch_bounds__(256, 2) void k_moe3d_grp_single_mxfp8_tc(
    Moe3DProj proj,
    const __nv_bfloat16* __restrict__ x_bf16,
    const float*         __restrict__ x_scale,
    const int32_t*       __restrict__ d_slot_tok,
    const float*         __restrict__ d_slot_wt,
    const Moe3DTileDesc* __restrict__ d_tiles,
    const uint32_t*      __restrict__ d_counters,
    float*               __restrict__ d_out,
    uint32_t x_per_slot,
    uint32_t n_start,
    uint32_t n_len,
    uint32_t dst_stride)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) union {
        struct { uint16_t sA[96][136]; uint16_t sB[64][136]; } ab;
        float s_out[96][65];
    } smem;
    __shared__ int32_t s_row[96];
    __shared__ int32_t s_tok[96];
    __shared__ float   s_wt[96];
    __shared__ float   s_xsc[96];

    const uint32_t tile_idx = blockIdx.y;
    const uint32_t n_lim    = (n_len > 0u && (n_start + n_len) < proj.N) ? (n_start + n_len) : proj.N;
    const uint32_t bn       = n_start + (IS_DOWN_SCATTER ? (blockIdx.x * 128u) : (blockIdx.x * 64u));
    if (tile_idx < d_counters[0] && bn < n_lim) {
        const Moe3DTileDesc tl = d_tiles[tile_idx];
        const uint32_t local_e    = tl.local_expert;
        const uint32_t slot_start = tl.slot_start;
        const uint32_t m_len      = tl.m_len;
        const uint32_t tid        = threadIdx.x;

        if (tid < 96u) {
            const int32_t tok = (tid < m_len) ? d_slot_tok[slot_start + tid] : 0;
            const int32_t rw  = x_per_slot ? static_cast<int32_t>(slot_start + tid) : tok;
            s_tok[tid] = tok;
            s_row[tid] = rw;
            s_wt[tid]  = (tid < m_len) ? d_slot_wt[slot_start + tid] : 0.0f;
            s_xsc[tid] = (tid < m_len && x_scale) ? x_scale[rw] : 1.0f;
        }
        moe3d_tc96_zero_pad_sA(smem.ab.sA, m_len, tid);
        __syncthreads();

        const uint32_t K   = proj.K;
        const uint32_t gpr = (K + 31u) >> 5u;
        const bool fast_w  = ((K & 127u) == 0u)
                          && ((reinterpret_cast<uintptr_t>(proj.d_w) & 15ULL) == 0ULL)
                          && ((reinterpret_cast<uintptr_t>(x_bf16)   & 15ULL) == 0ULL);
        const bool has_n1  = IS_DOWN_SCATTER && (bn + 64u < n_lim);

        Moe3DTcAcc24 a0{}, a1{};
        if (fast_w) {
            const uint32_t r   = tid >> 2u;
            const uint32_t q   = tid & 3u;
            const bool row0_ok = (bn + r < n_lim);
            const bool row1_ok = has_n1 && (bn + 64u + r < n_lim);
            const uint32_t sr0 = row0_ok ? (bn + r)       : (proj.N - 1u);
            const uint32_t sr1 = row1_ok ? (bn + 64u + r) : (proj.N - 1u);
            const size_t er0   = static_cast<size_t>(local_e) * proj.eff_stride_n() + proj.row_offset + sr0;
            const size_t er1   = static_cast<size_t>(local_e) * proj.eff_stride_n() + proj.row_offset + sr1;
            const uint4* w4a_p = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(proj.d_w) + er0 * K);
            const uint4* w4b_p = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(proj.d_w) + er1 * K);
            const bool use_cp  = proj.has_compact_ue8m0();
            const uint8_t* sa_p = (!use_cp && proj.d_s) ? (reinterpret_cast<const uint8_t*>(proj.d_s) + er0 * gpr) : nullptr;
            const uint8_t* sb_p = (!use_cp && proj.d_s) ? (reinterpret_cast<const uint8_t*>(proj.d_s) + er1 * gpr) : nullptr;
            uint8_t  ca_mode = 0u, cb_mode = 0u, ca_min = 0u, cb_min = 0u;
            uint64_t ca_off  = 0ULL, cb_off = 0ULL;
            if (row0_ok && use_cp) {
                bloodengine::spark::w15b::be_compact_ue8m0_row_info(
                    proj.compact_s, static_cast<uint32_t>(er0), &ca_mode, &ca_min, &ca_off);
            }
            if (row1_ok && use_cp) {
                bloodengine::spark::w15b::be_compact_ue8m0_row_info(
                    proj.compact_s, static_cast<uint32_t>(er1), &cb_mode, &cb_min, &cb_off);
            }

            for (uint32_t k0 = 0u; k0 < K; k0 += 128u) {
                const Moe3DRegA6 regA = moe3d_tc96_prefetch_sA(x_bf16, s_row, tid, m_len, k0, K, true);
                const size_t g_idx = static_cast<size_t>(k0 >> 5u) + q;
                if (row0_ok) {
                    const uint4 w0 = load_u4_l1_noalloc(w4a_p, g_idx * 2ULL + 0ULL);
                    const uint4 w1 = load_u4_l1_noalloc(w4a_p, g_idx * 2ULL + 1ULL);
                    const uint8_t sa_b = use_cp
                        ? bloodengine::spark::w15b::be_compact_ue8m0_decode_from_row_u8(
                              proj.compact_s.payload, ca_off, ca_mode, ca_min, static_cast<uint32_t>(g_idx))
                        : __ldg(&sa_p[g_idx]);
                    moe3d_tc96_decode_mxfp8_fast(smem.ab.sB, r, q, w0, w1, sa_b);
                } else {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) *reinterpret_cast<uint4*>(&smem.ab.sB[r][q * 32u + j * 8u]) = make_uint4(0u, 0u, 0u, 0u);
                }
                moe3d_tc96_store_sA(smem.ab.sA, regA, tid, m_len);
                __syncthreads();
                moe3d_tc96_mma_128(smem.ab.sA, smem.ab.sB, m_len, a0);
                if constexpr (IS_DOWN_SCATTER) {
                    if (has_n1) {
                        __syncthreads();
                        if (row1_ok) {
                            const uint4 w0 = load_u4_l1_noalloc(w4b_p, g_idx * 2ULL + 0ULL);
                            const uint4 w1 = load_u4_l1_noalloc(w4b_p, g_idx * 2ULL + 1ULL);
                            const uint8_t sb_b = use_cp
                                ? bloodengine::spark::w15b::be_compact_ue8m0_decode_from_row_u8(
                                      proj.compact_s.payload, cb_off, cb_mode, cb_min, static_cast<uint32_t>(g_idx))
                                : __ldg(&sb_p[g_idx]);
                            moe3d_tc96_decode_mxfp8_fast(smem.ab.sB, r, q, w0, w1, sb_b);
                        } else {
                            #pragma unroll
                            for (uint32_t j = 0u; j < 4u; ++j) *reinterpret_cast<uint4*>(&smem.ab.sB[r][q * 32u + j * 8u]) = make_uint4(0u, 0u, 0u, 0u);
                        }
                        __syncthreads();
                        moe3d_tc96_mma_128(smem.ab.sA, smem.ab.sB, m_len, a1);
                    }
                }
                if (k0 + 128u < K) __syncthreads();
            }
        } else {
            const uint32_t r = tid >> 2u, q = tid & 3u;
            for (uint32_t k0 = 0u; k0 < K; k0 += 128u) {
                moe3d_tc96_load_sA_direct(smem.ab.sA, x_bf16, s_row, tid, m_len, k0, K, false);
                moe3d_tc96_load_sB_mxfp8_slow(smem.ab.sB, proj, local_e, bn, k0, r, q);
                __syncthreads();
                moe3d_tc96_mma_128(smem.ab.sA, smem.ab.sB, m_len, a0);
                if constexpr (IS_DOWN_SCATTER) {
                    if (has_n1) {
                        __syncthreads();
                        moe3d_tc96_load_sB_mxfp8_slow(smem.ab.sB, proj, local_e, bn + 64u, k0, r, q);
                        __syncthreads();
                        moe3d_tc96_mma_128(smem.ab.sA, smem.ab.sB, m_len, a1);
                    }
                }
                if (k0 + 128u < K) __syncthreads();
            }
        }

        const uint32_t warp   = tid >> 5u;
        const uint32_t lane   = tid & 31u;
        const uint32_t m_warp = warp >> 2u;
        const uint32_t n_base = (warp & 3u) * 16u;
        const uint32_t g      = lane >> 2u;
        const uint32_t t      = lane & 3u;
        const bool det_wr     = (x_per_slot == 2u);
        const uint32_t out_st = (dst_stride != 0u) ? dst_stride : proj.N;
        moe3d_tc96_scale_acc(a0, s_xsc, m_warp, m_len, g, 1.0f, 1.0f, 1.0f, 1.0f);
        moe3d_tc96_single_epilogue<IS_DOWN_SCATTER>(
            smem.s_out, d_out, s_tok, s_wt, slot_start, m_len, bn, proj.N, warp, lane, m_warp, n_base, g, t, a0, det_wr,
            n_start, n_lim, out_st);
        if constexpr (IS_DOWN_SCATTER) {
            if (has_n1) {
                moe3d_tc96_scale_acc(a1, s_xsc, m_warp, m_len, g, 1.0f, 1.0f, 1.0f, 1.0f);
                moe3d_tc96_single_epilogue<true>(
                    smem.s_out, d_out, s_tok, s_wt, slot_start, m_len, bn + 64u, proj.N, warp, lane, m_warp, n_base, g, t, a1, det_wr,
                    n_start, n_lim, out_st);
            }
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* ---- 8b. Cooperative sB Decoder & Grouped TC Kernels: JANGH2 (2b/3b/4b, BM=96, BN=64 GU / BN=128 Down) ---- */

static __device__ __forceinline__ void moe3d_tc96_load_sB_jangh2_2b(
    uint16_t (&sB)[64][136],
    const Moe3DProj& proj, uint32_t local_e, uint32_t bn_sub, uint32_t k0, uint32_t tid,
    const uint32_t (&s_jh2_nib)[16])
{
    const uint32_t r = tid >> 2u;
    const uint32_t q = tid & 3u;
    const uint32_t col_base = k0 + q * 32u;
    const uint32_t K = proj.K;

    if (bn_sub + r >= proj.N || col_base >= K) {
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) *reinterpret_cast<uint4*>(&sB[r][q * 32u + j * 8u]) = make_uint4(0u, 0u, 0u, 0u);
        return;
    }

    const uint32_t wpr = proj.eff_wpr();
    const size_t erow  = static_cast<size_t>(local_e) * proj.eff_stride_n() + proj.row_offset + (bn_sub + r);
    const uint32_t* wr = reinterpret_cast<const uint32_t*>(proj.d_w) + erow * wpr;
    const uint32_t wi  = col_base >> 4u;
    uint32_t w0, w1;
    if (k0 + 128u <= K && (wpr & 3u) == 0u && ((reinterpret_cast<uintptr_t>(wr) & 15ULL) == 0ULL)) {
        const uint32_t lane  = tid & 31u;
        const uint32_t amask = __activemask();
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if ((q & 1u) == 0u) {
            v = load_u4_l1_noalloc(reinterpret_cast<const uint4*>(wr), static_cast<size_t>(wi >> 2u));
        }
        const uint32_t hi0 = __shfl_sync(amask, v.z, static_cast<int>(lane & ~1u));
        const uint32_t hi1 = __shfl_sync(amask, v.w, static_cast<int>(lane & ~1u));
        w0 = ((q & 1u) == 0u) ? v.x : hi0;
        w1 = ((q & 1u) == 0u) ? v.y : hi1;
    } else if ((wpr & 1u) == 0u && ((reinterpret_cast<uintptr_t>(wr) & 7ULL) == 0ULL) && (wi + 1u < wpr)) {
        const uint64_t w64 = load_u64_l1_noalloc(reinterpret_cast<const uint64_t*>(wr), static_cast<size_t>(wi >> 1u));
        w0 = static_cast<uint32_t>(w64);
        w1 = static_cast<uint32_t>(w64 >> 32u);
    } else {
        w0 = (wi + 0u < wpr) ? load_u32_l1_noalloc(wr, wi + 0u) : 0u;
        w1 = (wi + 1u < wpr) ? load_u32_l1_noalloc(wr, wi + 1u) : 0u;
    }

    auto mask_pair = [&](uint32_t pk, uint32_t c0) -> uint32_t {
        if (c0 + 2u <= K) return pk;
        if (c0 >= K) return 0u;
        return pk & 0xFFFFu;
    };
    auto dec_word = [&](uint32_t w, uint32_t c0, uint32_t dst_c) {
        uint4 v0, v1;
        v0.x = mask_pair(s_jh2_nib[(w >>  0u) & 0xFu], c0 +  0u);
        v0.y = mask_pair(s_jh2_nib[(w >>  4u) & 0xFu], c0 +  2u);
        v0.z = mask_pair(s_jh2_nib[(w >>  8u) & 0xFu], c0 +  4u);
        v0.w = mask_pair(s_jh2_nib[(w >> 12u) & 0xFu], c0 +  6u);
        v1.x = mask_pair(s_jh2_nib[(w >> 16u) & 0xFu], c0 +  8u);
        v1.y = mask_pair(s_jh2_nib[(w >> 20u) & 0xFu], c0 + 10u);
        v1.z = mask_pair(s_jh2_nib[(w >> 24u) & 0xFu], c0 + 12u);
        v1.w = mask_pair(s_jh2_nib[(w >> 28u) & 0xFu], c0 + 14u);
        *reinterpret_cast<uint4*>(&sB[r][dst_c + 0u]) = v0;
        *reinterpret_cast<uint4*>(&sB[r][dst_c + 8u]) = v1;
    };
    dec_word(w0, col_base +  0u, q * 32u +  0u);
    dec_word(w1, col_base + 16u, q * 32u + 16u);
}

static __device__ __forceinline__ void moe3d_tc96_load_sB_jangh2_nb(
    uint16_t (&sB)[64][136],
    const Moe3DProj& proj, uint32_t local_e, uint32_t bn_sub, uint32_t k0, uint32_t tid,
    const uint16_t (&s_lut_bf16)[16])
{
    const uint32_t r = tid >> 2u;
    const uint32_t q = tid & 3u;
    const uint32_t col_base = k0 + q * 32u;
    const uint32_t K = proj.K;

    if (bn_sub + r >= proj.N || col_base >= K) {
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) *reinterpret_cast<uint4*>(&sB[r][q * 32u + j * 8u]) = make_uint4(0u, 0u, 0u, 0u);
        return;
    }

    const uint32_t W    = proj.eff_wpr();
    const uint32_t bits = proj.bits;
    const uint32_t mask = (1u << bits) - 1u;
    const size_t erow   = static_cast<size_t>(local_e) * proj.eff_stride_n() + proj.row_offset + (bn_sub + r);
    const uint32_t* wr  = reinterpret_cast<const uint32_t*>(proj.d_w) + erow * W;
    auto dec1 = [&](uint32_t c) -> uint32_t {
        if (c >= K) return 0u;
        const uint32_t bit = c * bits;
        const uint32_t wi  = bit >> 5u;
        const uint32_t sh  = bit & 31u;
        uint32_t qv = load_u32_l1_noalloc(wr, wi) >> sh;
        if (sh + bits > 32u && wi + 1u < W) qv |= load_u32_l1_noalloc(wr, wi + 1u) << (32u - sh);
        return static_cast<uint32_t>(s_lut_bf16[qv & mask]);
    };
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const uint32_t c0 = col_base + j * 8u;
        uint4 out;
        out.x = dec1(c0 + 0u) | (dec1(c0 + 1u) << 16u);
        out.y = dec1(c0 + 2u) | (dec1(c0 + 3u) << 16u);
        out.z = dec1(c0 + 4u) | (dec1(c0 + 5u) << 16u);
        out.w = dec1(c0 + 6u) | (dec1(c0 + 7u) << 16u);
        *reinterpret_cast<uint4*>(&sB[r][q * 32u + j * 8u]) = out;
    }
}

template <class ActParams>
static __global__ __launch_bounds__(256, 2) void k_moe3d_grp_gu_jangh2_tc(
    Moe3DProj gate, Moe3DProj up,
    const __nv_bfloat16* __restrict__ x_bf16,
    const float*         __restrict__ x_scale,
    const int32_t*       __restrict__ d_slot_tok,
    const Moe3DTileDesc* __restrict__ d_tiles,
    const uint32_t*      __restrict__ d_counters,
    __nv_bfloat16*       __restrict__ d_act_bf16,
    uint32_t act_kind, ActParams act_params, uint32_t do_out_fwht32)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) union {
        struct { uint16_t sA[96][136]; uint16_t sB[64][136]; } ab;
        uint16_t s_act[96][64];
        float    s_out[96][65];
    } smem;
    __shared__ int32_t  s_tok[96];
    __shared__ float    s_xsc[96];
    __shared__ uint32_t s_jh2_nib[16];
    __shared__ uint16_t s_lut_g[16];
    __shared__ uint16_t s_lut_u[16];

    const uint32_t tile_idx = blockIdx.y;
    const uint32_t bn       = blockIdx.x * 64u;
    if (tile_idx < d_counters[0] && bn < gate.N) {
        const Moe3DTileDesc tl = d_tiles[tile_idx];
        const uint32_t local_e    = tl.local_expert;
        const uint32_t slot_start = tl.slot_start;
        const uint32_t m_len      = tl.m_len;
        const uint32_t tid        = threadIdx.x;

        if (tid < 96u) {
            const int32_t tok = (tid < m_len) ? d_slot_tok[slot_start + tid] : 0;
            s_tok[tid] = tok;
            s_xsc[tid] = (tid < m_len && x_scale) ? x_scale[tok] : 1.0f;
        }
        if (tid < 16u) {
            s_jh2_nib[tid] = pack_bf16x2_u32(moe3d_jangh2_2b(tid & 3u), moe3d_jangh2_2b((tid >> 2u) & 3u));
            auto mk = [&](uint32_t bits) -> uint16_t {
                const uint32_t mask = (1u << bits) - 1u;
                float a = 0.0f, b = 0.0f;
                be_jangh_cubic_params(bits, &a, &b);
                const float u = static_cast<float>(tid & mask) - 0.5f * static_cast<float>(mask);
                return f32_to_bf16_bits_rn(u * fmaf(b, u * u, a));
            };
            s_lut_g[tid] = mk(gate.bits);
            s_lut_u[tid] = mk(up.bits);
        }
        moe3d_tc96_zero_pad_sA(smem.ab.sA, m_len, tid);
        __syncthreads();

        const uint32_t K = gate.K;
        const bool fast_a = ((K & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(x_bf16) & 15ULL) == 0ULL);

        Moe3DTcAcc24 ag{}, au{};
        if (gate.bits == 2u && up.bits == 2u) {
            for (uint32_t k0 = 0u; k0 < K; k0 += 128u) {
                const Moe3DRegA6 regA = moe3d_tc96_prefetch_sA(x_bf16, s_tok, tid, m_len, k0, K, fast_a && (k0 + 128u <= K));
                moe3d_tc96_load_sB_jangh2_2b(smem.ab.sB, gate, local_e, bn, k0, tid, s_jh2_nib);
                moe3d_tc96_store_sA(smem.ab.sA, regA, tid, m_len);
                __syncthreads();
                moe3d_tc96_mma_128(smem.ab.sA, smem.ab.sB, m_len, ag);
                __syncthreads();
                moe3d_tc96_load_sB_jangh2_2b(smem.ab.sB, up, local_e, bn, k0, tid, s_jh2_nib);
                __syncthreads();
                moe3d_tc96_mma_128(smem.ab.sA, smem.ab.sB, m_len, au);
                if (k0 + 128u < K) __syncthreads();
            }
        } else {
            for (uint32_t k0 = 0u; k0 < K; k0 += 128u) {
                moe3d_tc96_load_sA_direct(smem.ab.sA, x_bf16, s_tok, tid, m_len, k0, K, fast_a && (k0 + 128u <= K));
                if (gate.bits == 2u) moe3d_tc96_load_sB_jangh2_2b(smem.ab.sB, gate, local_e, bn, k0, tid, s_jh2_nib);
                else                 moe3d_tc96_load_sB_jangh2_nb(smem.ab.sB, gate, local_e, bn, k0, tid, s_lut_g);
                __syncthreads();
                moe3d_tc96_mma_128(smem.ab.sA, smem.ab.sB, m_len, ag);
                __syncthreads();
                if (up.bits == 2u) moe3d_tc96_load_sB_jangh2_2b(smem.ab.sB, up, local_e, bn, k0, tid, s_jh2_nib);
                else               moe3d_tc96_load_sB_jangh2_nb(smem.ab.sB, up, local_e, bn, k0, tid, s_lut_u);
                __syncthreads();
                moe3d_tc96_mma_128(smem.ab.sA, smem.ab.sB, m_len, au);
                if (k0 + 128u < K) __syncthreads();
            }
        }

        const uint32_t warp   = tid >> 5u;
        const uint32_t lane   = tid & 31u;
        const uint32_t m_warp = warp >> 2u;
        const uint32_t n_base = (warp & 3u) * 16u;
        const uint32_t g      = lane >> 2u;
        const uint32_t t      = lane & 3u;
        const uint32_t c0 = bn + n_base + t * 2u;
        const __half* sgp = reinterpret_cast<const __half*>(gate.d_s) + static_cast<size_t>(local_e) * gate.eff_stride_n() + gate.row_offset;
        const __half* sup = reinterpret_cast<const __half*>(up.d_s)   + static_cast<size_t>(local_e) * up.eff_stride_n()   + up.row_offset;
        auto rd_s = [&](const __half* p, uint32_t col, uint32_t Nlim) -> float {
            return (col < Nlim) ? __half2float(__ldg(&p[col])) : 0.0f;
        };
        moe3d_tc96_scale_acc(ag, s_xsc, m_warp, m_len, g, rd_s(sgp, c0, gate.N), rd_s(sgp, c0 + 1u, gate.N), rd_s(sgp, c0 + 8u, gate.N), rd_s(sgp, c0 + 9u, gate.N));
        moe3d_tc96_scale_acc(au, s_xsc, m_warp, m_len, g, rd_s(sup, c0, up.N),   rd_s(sup, c0 + 1u, up.N),   rd_s(sup, c0 + 8u, up.N),   rd_s(sup, c0 + 9u, up.N));
        moe3d_tc96_gu_epilogue(smem.s_act, smem.s_out, d_act_bf16, slot_start, m_len, bn, gate.N,
                               tid, warp, lane, m_warp, n_base, g, t, ag, au, act_kind, act_params, do_out_fwht32);
    }
    __syncthreads();
    BE_PDL_TAIL();
}

template <bool IS_DOWN_SCATTER>
static __global__ __launch_bounds__(256, 2) void k_moe3d_grp_single_jangh2_tc(
    Moe3DProj proj,
    const __nv_bfloat16* __restrict__ x_bf16,
    const float*         __restrict__ x_scale,
    const int32_t*       __restrict__ d_slot_tok,
    const float*         __restrict__ d_slot_wt,
    const Moe3DTileDesc* __restrict__ d_tiles,
    const uint32_t*      __restrict__ d_counters,
    float*               __restrict__ d_out,
    uint32_t x_per_slot)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) union {
        struct { uint16_t sA[96][136]; uint16_t sB[64][136]; } ab;
        float s_out[96][65];
    } smem;
    __shared__ int32_t  s_row[96];
    __shared__ int32_t  s_tok[96];
    __shared__ float    s_wt[96];
    __shared__ float    s_xsc[96];
    __shared__ uint32_t s_jh2_nib[16];
    __shared__ uint16_t s_lut_bf16[16];

    const uint32_t tile_idx = blockIdx.y;
    const uint32_t bn       = IS_DOWN_SCATTER ? (blockIdx.x * 128u) : (blockIdx.x * 64u);
    if (tile_idx < d_counters[0] && bn < proj.N) {
        const Moe3DTileDesc tl = d_tiles[tile_idx];
        const uint32_t local_e    = tl.local_expert;
        const uint32_t slot_start = tl.slot_start;
        const uint32_t m_len      = tl.m_len;
        const uint32_t tid        = threadIdx.x;

        if (tid < 96u) {
            const int32_t tok = (tid < m_len) ? d_slot_tok[slot_start + tid] : 0;
            const int32_t rw  = x_per_slot ? static_cast<int32_t>(slot_start + tid) : tok;
            s_tok[tid] = tok;
            s_row[tid] = rw;
            s_wt[tid]  = (tid < m_len) ? d_slot_wt[slot_start + tid] : 0.0f;
            s_xsc[tid] = (tid < m_len && x_scale) ? x_scale[rw] : 1.0f;
        }
        if (tid < 16u) {
            s_jh2_nib[tid] = pack_bf16x2_u32(moe3d_jangh2_2b(tid & 3u), moe3d_jangh2_2b((tid >> 2u) & 3u));
            const uint32_t mask = (1u << proj.bits) - 1u;
            float a = 0.0f, b = 0.0f;
            be_jangh_cubic_params(proj.bits, &a, &b);
            const float u = static_cast<float>(tid & mask) - 0.5f * static_cast<float>(mask);
            s_lut_bf16[tid] = f32_to_bf16_bits_rn(u * fmaf(b, u * u, a));
        }
        moe3d_tc96_zero_pad_sA(smem.ab.sA, m_len, tid);
        __syncthreads();

        const uint32_t K   = proj.K;
        const bool fast_a  = ((K & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(x_bf16) & 15ULL) == 0ULL);
        const bool has_n1  = IS_DOWN_SCATTER && (bn + 64u < proj.N);

        Moe3DTcAcc24 a0{}, a1{};
        if (proj.bits == 2u) {
            for (uint32_t k0 = 0u; k0 < K; k0 += 128u) {
                const Moe3DRegA6 regA = moe3d_tc96_prefetch_sA(x_bf16, s_row, tid, m_len, k0, K, fast_a && (k0 + 128u <= K));
                moe3d_tc96_load_sB_jangh2_2b(smem.ab.sB, proj, local_e, bn, k0, tid, s_jh2_nib);
                moe3d_tc96_store_sA(smem.ab.sA, regA, tid, m_len);
                __syncthreads();
                moe3d_tc96_mma_128(smem.ab.sA, smem.ab.sB, m_len, a0);
                if constexpr (IS_DOWN_SCATTER) {
                    if (has_n1) {
                        __syncthreads();
                        moe3d_tc96_load_sB_jangh2_2b(smem.ab.sB, proj, local_e, bn + 64u, k0, tid, s_jh2_nib);
                        __syncthreads();
                        moe3d_tc96_mma_128(smem.ab.sA, smem.ab.sB, m_len, a1);
                    }
                }
                if (k0 + 128u < K) __syncthreads();
            }
        } else {
            for (uint32_t k0 = 0u; k0 < K; k0 += 128u) {
                moe3d_tc96_load_sA_direct(smem.ab.sA, x_bf16, s_row, tid, m_len, k0, K, fast_a && (k0 + 128u <= K));
                moe3d_tc96_load_sB_jangh2_nb(smem.ab.sB, proj, local_e, bn, k0, tid, s_lut_bf16);
                __syncthreads();
                moe3d_tc96_mma_128(smem.ab.sA, smem.ab.sB, m_len, a0);
                if constexpr (IS_DOWN_SCATTER) {
                    if (has_n1) {
                        __syncthreads();
                        moe3d_tc96_load_sB_jangh2_nb(smem.ab.sB, proj, local_e, bn + 64u, k0, tid, s_lut_bf16);
                        __syncthreads();
                        moe3d_tc96_mma_128(smem.ab.sA, smem.ab.sB, m_len, a1);
                    }
                }
                if (k0 + 128u < K) __syncthreads();
            }
        }

        const uint32_t warp   = tid >> 5u;
        const uint32_t lane   = tid & 31u;
        const uint32_t m_warp = warp >> 2u;
        const uint32_t n_base = (warp & 3u) * 16u;
        const uint32_t g      = lane >> 2u;
        const uint32_t t      = lane & 3u;
        const __half* sp = reinterpret_cast<const __half*>(proj.d_s) + static_cast<size_t>(local_e) * proj.eff_stride_n() + proj.row_offset;
        auto rd_s = [&](uint32_t col) -> float { return (col < proj.N) ? __half2float(__ldg(&sp[col])) : 0.0f; };
        const uint32_t c0 = bn + n_base + t * 2u;
        const bool det_wr = (x_per_slot == 2u);
        moe3d_tc96_scale_acc(a0, s_xsc, m_warp, m_len, g, rd_s(c0), rd_s(c0 + 1u), rd_s(c0 + 8u), rd_s(c0 + 9u));
        moe3d_tc96_single_epilogue<IS_DOWN_SCATTER>(
            smem.s_out, d_out, s_tok, s_wt, slot_start, m_len, bn, proj.N, warp, lane, m_warp, n_base, g, t, a0, det_wr);
        if constexpr (IS_DOWN_SCATTER) {
            if (has_n1) {
                const uint32_t c1 = bn + 64u + n_base + t * 2u;
                moe3d_tc96_scale_acc(a1, s_xsc, m_warp, m_len, g, rd_s(c1), rd_s(c1 + 1u), rd_s(c1 + 8u), rd_s(c1 + 9u));
                moe3d_tc96_single_epilogue<true>(
                    smem.s_out, d_out, s_tok, s_wt, slot_start, m_len, bn + 64u, proj.N, warp, lane, m_warp, n_base, g, t, a1, det_wr);
            }
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* ---- 8c. Cooperative sB Decoder & Grouped TC Kernels: JANGT (Exact IEEE FP32 -> BF16, BM=96 or 32, BN=64 GU / BN=128 Down) ---- */

static __device__ __forceinline__ void moe3d_tc96_load_sB_jangt(
    uint16_t (&sB)[64][136],
    const Moe3DProj& proj, uint32_t local_e, uint32_t bn_sub, uint32_t k0, uint32_t tid)
{
    const uint32_t r = tid >> 2u;
    const uint32_t q = tid & 3u;
    const uint32_t col_base = k0 + q * 32u;
    const uint32_t K = proj.K;

    if (bn_sub + r >= proj.N || col_base >= K) {
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) *reinterpret_cast<uint4*>(&sB[r][q * 32u + j * 8u]) = make_uint4(0u, 0u, 0u, 0u);
        return;
    }

    const uint32_t W   = proj.eff_wpr();
    const uint32_t b2  = proj.jp.b2;
    const uint32_t mul = proj.jp.mul;

    const size_t erow  = static_cast<size_t>(local_e) * proj.eff_stride_n() + proj.row_offset + (bn_sub + r);
    const uint32_t* wr = reinterpret_cast<const uint32_t*>(proj.d_w) + erow * W;
    const uint32_t t0   = col_base >> 1u;
    const uint32_t bit0 = t0 * b2;
    const uint32_t ws   = bit0 >> 5u;
    const uint32_t rel0 = bit0 & 31u;

    uint32_t u0, u1, u2, u3;
    if ((ws & 3u) == 0u && (ws + 3u) < W && ((reinterpret_cast<uintptr_t>(wr) & 15ULL) == 0ULL)) {
        const uint4 v4 = load_u4_l1_noalloc(reinterpret_cast<const uint4*>(wr), static_cast<size_t>(ws >> 2u));
        u0 = v4.x; u1 = v4.y; u2 = v4.z; u3 = v4.w;
    } else {
        u0 = (ws + 0u < W) ? load_u32_l1_noalloc(wr, ws + 0u) : 0u;
        u1 = (ws + 1u < W) ? load_u32_l1_noalloc(wr, ws + 1u) : 0u;
        u2 = (ws + 2u < W) ? load_u32_l1_noalloc(wr, ws + 2u) : 0u;
        u3 = (ws + 3u < W) ? load_u32_l1_noalloc(wr, ws + 3u) : 0u;
    }
    const uint32_t u4 = (b2 >= 5u && ws + 4u < W) ? load_u32_l1_noalloc(wr, ws + 4u) : 0u;

    auto dec_pair = [&](uint32_t p) -> uint32_t {
        const uint32_t c = col_base + p * 2u;
        if (c >= K) return 0u;
        const uint32_t rel = rel0 + p * b2 - ((b2 & 1u) * (p & 1u));
        const uint32_t idx = rel >> 5u;
        const uint32_t sh  = rel & 31u;
        const uint32_t lo  = (idx == 0u) ? u0 : ((idx == 1u) ? u1 : ((idx == 2u) ? u2 : u3));
        const uint32_t hi  = (idx == 0u) ? u1 : ((idx == 1u) ? u2 : ((idx == 2u) ? u3 : u4));
        const uint32_t st  = __funnelshift_r(lo, hi, sh);
        const uint32_t pk  = (((st & 0xFFFu) * mul) & 0x8FFF8FFFu) | 0x30003000u;
        const uint16_t lo16 = static_cast<uint16_t>(pk & 0xFFFFu);
        const uint16_t hi16 = static_cast<uint16_t>(pk >> 16u);
        __half h0, h1;
        memcpy(&h0, &lo16, sizeof(uint16_t));
        memcpy(&h1, &hi16, sizeof(uint16_t));
        const float f0 = (__half2float(h0) - proj.jp.mu0) * proj.jp.inv_sd0;
        const float f1 = (__half2float(h1) - proj.jp.mu1) * proj.jp.inv_sd1;
        uint32_t rbits = pack_bf16x2_u32(f0, f1);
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
        *reinterpret_cast<uint4*>(&sB[r][q * 32u + j * 8u]) = out;
    }
}

template <bool X_IS_BF16, uint32_t BM>
static __device__ __forceinline__ void moe3d_tc96_jangt_add_outliers(
    const Moe3DProj& proj, uint32_t local_e,
    const void* __restrict__ x_orig,
    const int32_t (&s_orig_row)[BM],
    uint32_t m_warp, uint32_t m_len, uint32_t bn_sub, uint32_t n_base, uint32_t g, uint32_t t,
    Moe3DTcAcc24& a)
{
    const uint32_t m0 = m_warp * (BM == 32 ? 16u : 32u);
    const uint32_t m2 = 64u + m_warp * 16u;
    if (!proj.d_ocol || !proj.d_b || proj.O == 0u || m0 >= m_len) return;
    const uint32_t K = proj.K, N = proj.N, O = proj.O;
    const int32_t* e_oc = proj.d_ocol + static_cast<size_t>(local_e) * O;
    const size_t base_r = static_cast<size_t>(local_e) * proj.eff_stride_n() + proj.row_offset;
    const uint32_t c00 = bn_sub + n_base + t * 2u;
    const uint32_t c01 = c00 + 1u, c10 = c00 + 8u, c11 = c00 + 9u;
    const __half* wp00 = (c00 < N) ? (reinterpret_cast<const __half*>(proj.d_b) + (base_r + c00) * O) : nullptr;
    const __half* wp01 = (c01 < N) ? (reinterpret_cast<const __half*>(proj.d_b) + (base_r + c01) * O) : nullptr;
    const __half* wp10 = (c10 < N) ? (reinterpret_cast<const __half*>(proj.d_b) + (base_r + c10) * O) : nullptr;
    const __half* wp11 = (c11 < N) ? (reinterpret_cast<const __half*>(proj.d_b) + (base_r + c11) * O) : nullptr;
    const bool has_m1  = (BM > 32 && m0 + 16u < m_len);
    const bool has_m2  = (BM > 32 && m2 < m_len);

    auto ld_x = [&](uint32_t mr, uint32_t col) -> float {
        if (mr >= m_len) return 0.0f;
        const size_t off = static_cast<size_t>(s_orig_row[mr]) * K + col;
        if constexpr (X_IS_BF16) return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(x_orig)[off]);
        else                     return reinterpret_cast<const float*>(x_orig)[off];
    };

    for (uint32_t o = 0u; o < O; ++o) {
        const int32_t oc = __ldg(&e_oc[o]);
        if (oc < 0 || static_cast<uint32_t>(oc) >= K) continue;
        const uint32_t uoc = static_cast<uint32_t>(oc);
        const float w00 = wp00 ? __half2float(__ldg(&wp00[o])) : 0.0f;
        const float w01 = wp01 ? __half2float(__ldg(&wp01[o])) : 0.0f;
        const float w10 = wp10 ? __half2float(__ldg(&wp10[o])) : 0.0f;
        const float w11 = wp11 ? __half2float(__ldg(&wp11[o])) : 0.0f;
        const float x0  = ld_x(m0 + g,      uoc);
        const float x1  = ld_x(m0 + g + 8u, uoc);
        a.c00_0 = fmaf(w00, x0, a.c00_0); a.c00_1 = fmaf(w01, x0, a.c00_1);
        a.c00_2 = fmaf(w00, x1, a.c00_2); a.c00_3 = fmaf(w01, x1, a.c00_3);
        a.c01_0 = fmaf(w10, x0, a.c01_0); a.c01_1 = fmaf(w11, x0, a.c01_1);
        a.c01_2 = fmaf(w10, x1, a.c01_2); a.c01_3 = fmaf(w11, x1, a.c01_3);
        if (has_m1) {
            const float x2 = ld_x(m0 + 16u + g, uoc);
            const float x3 = ld_x(m0 + 24u + g, uoc);
            a.c10_0 = fmaf(w00, x2, a.c10_0); a.c10_1 = fmaf(w01, x2, a.c10_1);
            a.c10_2 = fmaf(w00, x3, a.c10_2); a.c10_3 = fmaf(w01, x3, a.c10_3);
            a.c11_0 = fmaf(w10, x2, a.c11_0); a.c11_1 = fmaf(w11, x2, a.c11_1);
            a.c11_2 = fmaf(w10, x3, a.c11_2); a.c11_3 = fmaf(w11, x3, a.c11_3);
        }
        if (has_m2) {
            const float x4 = ld_x(m2 + g,      uoc);
            const float x5 = ld_x(m2 + g + 8u, uoc);
            a.c20_0 = fmaf(w00, x4, a.c20_0); a.c20_1 = fmaf(w01, x4, a.c20_1);
            a.c20_2 = fmaf(w00, x5, a.c20_2); a.c20_3 = fmaf(w01, x5, a.c20_3);
            a.c21_0 = fmaf(w10, x4, a.c21_0); a.c21_1 = fmaf(w11, x4, a.c21_1);
            a.c21_2 = fmaf(w10, x5, a.c21_2); a.c21_3 = fmaf(w11, x5, a.c21_3);
        }
    }
}

template <bool SAME_ROT, class ActParams, uint32_t BM = 96>
static __global__ __launch_bounds__(256, (BM == 32 ? 3 : 2)) void k_moe3d_grp_gu_jangt_tc(
    Moe3DProj gate, Moe3DProj up,
    const __nv_bfloat16* __restrict__ x_bf16_g,
    const float*         __restrict__ x_scale_g,
    const __nv_bfloat16* __restrict__ x_bf16_u,
    const float*         __restrict__ x_scale_u,
    const float*         __restrict__ x_orig_f32,
    const int32_t*       __restrict__ d_slot_tok,
    const Moe3DTileDesc* __restrict__ d_tiles,
    const uint32_t*      __restrict__ d_counters,
    __nv_bfloat16*       __restrict__ d_act_bf16,
    uint32_t act_kind, ActParams act_params, uint32_t do_out_fwht32,
    uint32_t xg_per_slot, uint32_t xu_per_slot)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) union {
        struct { uint16_t sA[BM][136]; uint16_t sB[64][136]; } ab;
        uint16_t s_act[BM][64];
        float    s_out[BM][65];
    } smem;
    __shared__ int32_t s_tok[BM];
    __shared__ int32_t s_row_g[BM];
    __shared__ int32_t s_row_u[BM];
    __shared__ float   s_xsc_g[BM];
    __shared__ float   s_xsc_u[BM];

    const uint32_t tile_idx = blockIdx.y;
    const uint32_t bn       = blockIdx.x * 64u;
    if (tile_idx < d_counters[BM == 32 ? 2 : 0] && bn < gate.N) {
        const Moe3DTileDesc tl = d_tiles[tile_idx + (BM == 32 ? d_counters[0] : 0u)];
        const uint32_t local_e    = tl.local_expert;
        const uint32_t slot_start = tl.slot_start;
        const uint32_t m_len      = tl.m_len;
        const uint32_t tid        = threadIdx.x;

        if (tid < BM) {
            const int32_t tok = (tid < m_len) ? d_slot_tok[slot_start + tid] : 0;
            const int32_t rg  = xg_per_slot ? static_cast<int32_t>(slot_start + tid) : tok;
            const int32_t ru  = xu_per_slot ? static_cast<int32_t>(slot_start + tid) : tok;
            s_tok[tid]   = tok;
            s_row_g[tid] = rg;
            s_row_u[tid] = ru;
            s_xsc_g[tid] = (tid < m_len && x_scale_g) ? x_scale_g[rg] : 1.0f;
            s_xsc_u[tid] = (tid < m_len && x_scale_u) ? x_scale_u[ru] : 1.0f;
        }
        moe3d_tc96_zero_pad_sA(smem.ab.sA, m_len, tid);
        __syncthreads();

        const uint32_t K   = gate.K;
        const bool fast_ag = ((K & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(x_bf16_g) & 15ULL) == 0ULL);
        const bool fast_au = ((K & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(x_bf16_u) & 15ULL) == 0ULL);

        Moe3DTcAcc24 ag{}, au{};
        for (uint32_t k0 = 0u; k0 < K; k0 += 128u) {
            const Moe3DRegA6 regA = moe3d_tc96_prefetch_sA(x_bf16_g, s_row_g, tid, m_len, k0, K, fast_ag && (k0 + 128u <= K));
            moe3d_tc96_load_sB_jangt(smem.ab.sB, gate, local_e, bn, k0, tid);
            moe3d_tc96_store_sA(smem.ab.sA, regA, tid, m_len);
            __syncthreads();
            moe3d_tc96_mma_128(smem.ab.sA, smem.ab.sB, m_len, ag);
            __syncthreads();
            if constexpr (!SAME_ROT) {
                const Moe3DRegA6 regAu = moe3d_tc96_prefetch_sA(x_bf16_u, s_row_u, tid, m_len, k0, K, fast_au && (k0 + 128u <= K));
                moe3d_tc96_load_sB_jangt(smem.ab.sB, up, local_e, bn, k0, tid);
                moe3d_tc96_store_sA(smem.ab.sA, regAu, tid, m_len);
            } else {
                moe3d_tc96_load_sB_jangt(smem.ab.sB, up, local_e, bn, k0, tid);
            }
            __syncthreads();
            moe3d_tc96_mma_128(smem.ab.sA, smem.ab.sB, m_len, au);
            if (k0 + 128u < K) __syncthreads();
        }

        const uint32_t warp   = tid >> 5u;
        const uint32_t lane   = tid & 31u;
        const uint32_t m_warp = warp >> 2u;
        const uint32_t n_base = (warp & 3u) * 16u;
        const uint32_t g      = lane >> 2u;
        const uint32_t t      = lane & 3u;
        const uint32_t c0 = bn + n_base + t * 2u;
        const float* sgp = reinterpret_cast<const float*>(gate.d_s) + static_cast<size_t>(local_e) * gate.eff_stride_n() + gate.row_offset;
        const float* sup = reinterpret_cast<const float*>(up.d_s)   + static_cast<size_t>(local_e) * up.eff_stride_n()   + up.row_offset;
        auto rd_s = [&](const float* p, uint32_t col, uint32_t Nlim) -> float {
            return (col < Nlim) ? __ldg(&p[col]) : 0.0f;
        };
        moe3d_tc96_scale_acc(ag, s_xsc_g, m_warp, m_len, g, rd_s(sgp, c0, gate.N), rd_s(sgp, c0 + 1u, gate.N), rd_s(sgp, c0 + 8u, gate.N), rd_s(sgp, c0 + 9u, gate.N));
        moe3d_tc96_scale_acc(au, s_xsc_u, m_warp, m_len, g, rd_s(sup, c0, up.N),   rd_s(sup, c0 + 1u, up.N),   rd_s(sup, c0 + 8u, up.N),   rd_s(sup, c0 + 9u, up.N));
        moe3d_tc96_jangt_add_outliers<false>(gate, local_e, x_orig_f32, s_tok, m_warp, m_len, bn, n_base, g, t, ag);
        moe3d_tc96_jangt_add_outliers<false>(up,   local_e, x_orig_f32, s_tok, m_warp, m_len, bn, n_base, g, t, au);
        moe3d_tc96_gu_epilogue(smem.s_act, smem.s_out, d_act_bf16, slot_start, m_len, bn, gate.N,
                               tid, warp, lane, m_warp, n_base, g, t, ag, au, act_kind, act_params, do_out_fwht32);
    }
    __syncthreads();
    BE_PDL_TAIL();
}

template <bool IS_DOWN_SCATTER, uint32_t BM = 96>
static __global__ __launch_bounds__(256, (BM == 32 ? 3 : 2)) void k_moe3d_grp_single_jangt_tc(
    Moe3DProj proj,
    const __nv_bfloat16* __restrict__ x_rot_bf16,
    const float*         __restrict__ x_scale,
    const void*          __restrict__ x_orig,
    const int32_t*       __restrict__ d_slot_tok,
    const float*         __restrict__ d_slot_wt,
    const Moe3DTileDesc* __restrict__ d_tiles,
    const uint32_t*      __restrict__ d_counters,
    float*               __restrict__ d_out,
    uint32_t x_per_slot)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) union {
        struct { uint16_t sA[BM][136]; uint16_t sB[64][136]; } ab;
        float s_out[BM][65];
    } smem;
    __shared__ int32_t s_row[BM];
    __shared__ int32_t s_orig_row[BM];
    __shared__ int32_t s_tok[BM];
    __shared__ float   s_wt[BM];
    __shared__ float   s_xsc[BM];

    const uint32_t tile_idx = blockIdx.y;
    const uint32_t bn       = IS_DOWN_SCATTER ? (blockIdx.x * 128u) : (blockIdx.x * 64u);
    if (tile_idx < d_counters[BM == 32 ? 2 : 0] && bn < proj.N) {
        const Moe3DTileDesc tl = d_tiles[tile_idx + (BM == 32 ? d_counters[0] : 0u)];
        const uint32_t local_e    = tl.local_expert;
        const uint32_t slot_start = tl.slot_start;
        const uint32_t m_len      = tl.m_len;
        const uint32_t tid        = threadIdx.x;

        if (tid < BM) {
            const int32_t tok = (tid < m_len) ? d_slot_tok[slot_start + tid] : 0;
            const int32_t slt = static_cast<int32_t>(slot_start + tid);
            const int32_t rw  = x_per_slot ? slt : tok;
            s_tok[tid]      = tok;
            s_row[tid]      = rw;
            s_orig_row[tid] = IS_DOWN_SCATTER ? slt : tok;
            s_wt[tid]       = (tid < m_len) ? d_slot_wt[slot_start + tid] : 0.0f;
            s_xsc[tid]      = (tid < m_len && x_scale) ? x_scale[rw] : 1.0f;
        }
        moe3d_tc96_zero_pad_sA(smem.ab.sA, m_len, tid);
        __syncthreads();

        const uint32_t K   = proj.K;
        const bool fast_a  = ((K & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(x_rot_bf16) & 15ULL) == 0ULL);
        const bool has_n1  = IS_DOWN_SCATTER && (bn + 64u < proj.N);

        Moe3DTcAcc24 a0{}, a1{};
        for (uint32_t k0 = 0u; k0 < K; k0 += 128u) {
            const Moe3DRegA6 regA = moe3d_tc96_prefetch_sA(x_rot_bf16, s_row, tid, m_len, k0, K, fast_a && (k0 + 128u <= K));
            moe3d_tc96_load_sB_jangt(smem.ab.sB, proj, local_e, bn, k0, tid);
            moe3d_tc96_store_sA(smem.ab.sA, regA, tid, m_len);
            __syncthreads();
            moe3d_tc96_mma_128(smem.ab.sA, smem.ab.sB, m_len, a0);
            if constexpr (IS_DOWN_SCATTER) {
                if (has_n1) {
                    __syncthreads();
                    moe3d_tc96_load_sB_jangt(smem.ab.sB, proj, local_e, bn + 64u, k0, tid);
                    __syncthreads();
                    moe3d_tc96_mma_128(smem.ab.sA, smem.ab.sB, m_len, a1);
                }
            }
            if (k0 + 128u < K) __syncthreads();
        }

        const uint32_t warp   = tid >> 5u;
        const uint32_t lane   = tid & 31u;
        const uint32_t m_warp = warp >> 2u;
        const uint32_t n_base = (warp & 3u) * 16u;
        const uint32_t g      = lane >> 2u;
        const uint32_t t      = lane & 3u;
        const float* sp = reinterpret_cast<const float*>(proj.d_s) + static_cast<size_t>(local_e) * proj.eff_stride_n() + proj.row_offset;
        auto rd_s = [&](uint32_t col) -> float { return (col < proj.N) ? __ldg(&sp[col]) : 0.0f; };
        const uint32_t c0 = bn + n_base + t * 2u;
        const bool det_wr = (x_per_slot == 2u);
        moe3d_tc96_scale_acc(a0, s_xsc, m_warp, m_len, g, rd_s(c0), rd_s(c0 + 1u), rd_s(c0 + 8u), rd_s(c0 + 9u));
        moe3d_tc96_jangt_add_outliers<IS_DOWN_SCATTER>(proj, local_e, x_orig, s_orig_row, m_warp, m_len, bn, n_base, g, t, a0);
        moe3d_tc96_single_epilogue<IS_DOWN_SCATTER>(
            smem.s_out, d_out, s_tok, s_wt, slot_start, m_len, bn, proj.N, warp, lane, m_warp, n_base, g, t, a0, det_wr);
        if constexpr (IS_DOWN_SCATTER) {
            if (has_n1) {
                const uint32_t c1 = bn + 64u + n_base + t * 2u;
                moe3d_tc96_scale_acc(a1, s_xsc, m_warp, m_len, g, rd_s(c1), rd_s(c1 + 1u), rd_s(c1 + 8u), rd_s(c1 + 9u));
                moe3d_tc96_jangt_add_outliers<true>(proj, local_e, x_orig, s_orig_row, m_warp, m_len, bn + 64u, n_base, g, t, a1);
                moe3d_tc96_single_epilogue<true>(
                    smem.s_out, d_out, s_tok, s_wt, slot_start, m_len, bn + 64u, proj.N, warp, lane, m_warp, n_base, g, t, a1, det_wr);
            }
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* ---- 8d. Cooperative sB Decoder & Grouped TC Kernels: AFFINE (BITS_MODE=4 fast / BITS_MODE=0 generic 2b/3b/6b/8b) ---- */

static __device__ __forceinline__ void moe3d_tc96_load_sB_affine4_fast(
    uint16_t (&sB)[64][136],
    const Moe3DProj& proj, uint32_t local_e, uint32_t bn_sub, uint32_t k0, uint32_t tid,
    uint32_t gsh)
{
    const uint32_t r = tid >> 2u;
    const uint32_t q = tid & 3u;
    const uint32_t col_base = k0 + q * 32u;
    const uint32_t K = proj.K;

    if (bn_sub + r >= proj.N || col_base >= K) {
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) *reinterpret_cast<uint4*>(&sB[r][q * 32u + j * 8u]) = make_uint4(0u, 0u, 0u, 0u);
        return;
    }

    const uint32_t W   = proj.eff_wpr();
    const uint32_t gpr = K >> gsh;
    const size_t erow  = static_cast<size_t>(local_e) * proj.eff_stride_n() + proj.row_offset + (bn_sub + r);
    const uint32_t* wr = reinterpret_cast<const uint32_t*>(proj.d_w) + erow * W;
    const uint32_t grp = col_base >> gsh;
    const float sc = __bfloat162float(__ldg(&reinterpret_cast<const __nv_bfloat16*>(proj.d_s)[erow * gpr + grp]));
    const float bi = proj.d_b ? __bfloat162float(__ldg(&reinterpret_cast<const __nv_bfloat16*>(proj.d_b)[erow * gpr + grp])) : 0.0f;
    const uint32_t wi = col_base >> 3u;
    const uint4 w4 = load_u4_l1_noalloc(reinterpret_cast<const uint4*>(wr), static_cast<size_t>(wi >> 2u));

    auto pack2 = [&](uint32_t q0, uint32_t q1) -> uint32_t {
        return pack_bf16x2_u32(fmaf(static_cast<float>(q0), sc, bi), fmaf(static_cast<float>(q1), sc, bi));
    };
    auto dec_w4 = [&](uint32_t w) -> uint4 {
        uint4 o;
        o.x = pack2((w >>  0u) & 0xFu, (w >>  4u) & 0xFu);
        o.y = pack2((w >>  8u) & 0xFu, (w >> 12u) & 0xFu);
        o.z = pack2((w >> 16u) & 0xFu, (w >> 20u) & 0xFu);
        o.w = pack2((w >> 24u) & 0xFu, (w >> 28u) & 0xFu);
        return o;
    };
    *reinterpret_cast<uint4*>(&sB[r][q * 32u +  0u]) = dec_w4(w4.x);
    *reinterpret_cast<uint4*>(&sB[r][q * 32u +  8u]) = dec_w4(w4.y);
    *reinterpret_cast<uint4*>(&sB[r][q * 32u + 16u]) = dec_w4(w4.z);
    *reinterpret_cast<uint4*>(&sB[r][q * 32u + 24u]) = dec_w4(w4.w);
}

static __device__ __forceinline__ void moe3d_tc96_load_sB_affine_slow(
    uint16_t (&sB)[64][136],
    const Moe3DProj& proj, uint32_t local_e, uint32_t bn_sub, uint32_t k0, uint32_t tid)
{
    const uint32_t r = tid >> 2u;
    const uint32_t q = tid & 3u;
    const uint32_t col_base = k0 + q * 32u;
    const uint32_t K = proj.K;

    if (bn_sub + r >= proj.N || col_base >= K) {
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) *reinterpret_cast<uint4*>(&sB[r][q * 32u + j * 8u]) = make_uint4(0u, 0u, 0u, 0u);
        return;
    }

    const uint32_t W    = proj.eff_wpr();
    const uint32_t bits = proj.bits;
    const uint32_t gs   = (proj.gs > 0u) ? proj.gs : K;
    const uint32_t gpr  = (K + gs - 1u) / gs;
    const size_t erow   = static_cast<size_t>(local_e) * proj.eff_stride_n() + proj.row_offset + (bn_sub + r);
    const uint32_t* wr  = reinterpret_cast<const uint32_t*>(proj.d_w) + erow * W;
    const __nv_bfloat16* sr = reinterpret_cast<const __nv_bfloat16*>(proj.d_s) + erow * gpr;
    const __nv_bfloat16* br = proj.d_b ? (reinterpret_cast<const __nv_bfloat16*>(proj.d_b) + erow * gpr) : nullptr;
    const bool single_grp = (gs >= 32u) && ((gs & (gs - 1u)) == 0u);

    if (single_grp && col_base + 32u <= K && (bits == 8u || bits == 6u || bits == 2u)) {
        const uint32_t grp = col_base / gs;
        const float sc = __bfloat162float(__ldg(&sr[grp]));
        const float bi = br ? __bfloat162float(__ldg(&br[grp])) : 0.0f;
        auto pack2 = [&](uint32_t q0, uint32_t q1) -> uint32_t {
            return pack_bf16x2_u32(fmaf(static_cast<float>(q0), sc, bi), fmaf(static_cast<float>(q1), sc, bi));
        };
        if (bits == 8u) {
            const uint32_t wi = col_base >> 2u;
            if ((W & 3u) == 0u && ((reinterpret_cast<uintptr_t>(wr) & 15ULL) == 0ULL)) {
                const uint4* w4p = reinterpret_cast<const uint4*>(wr);
                #pragma unroll 1
                for (uint32_t h = 0u; h < 2u; ++h) {
                    const uint4 v = load_u4_l1_noalloc(w4p, static_cast<size_t>((wi >> 2u) + h));
                    uint4 o;
                    o.x = pack2((v.x >>  0u) & 0xFFu, (v.x >>  8u) & 0xFFu);
                    o.y = pack2((v.x >> 16u) & 0xFFu, (v.x >> 24u) & 0xFFu);
                    o.z = pack2((v.y >>  0u) & 0xFFu, (v.y >>  8u) & 0xFFu);
                    o.w = pack2((v.y >> 16u) & 0xFFu, (v.y >> 24u) & 0xFFu);
                    *reinterpret_cast<uint4*>(&sB[r][q * 32u + h * 16u + 0u]) = o;
                    o.x = pack2((v.z >>  0u) & 0xFFu, (v.z >>  8u) & 0xFFu);
                    o.y = pack2((v.z >> 16u) & 0xFFu, (v.z >> 24u) & 0xFFu);
                    o.z = pack2((v.w >>  0u) & 0xFFu, (v.w >>  8u) & 0xFFu);
                    o.w = pack2((v.w >> 16u) & 0xFFu, (v.w >> 24u) & 0xFFu);
                    *reinterpret_cast<uint4*>(&sB[r][q * 32u + h * 16u + 8u]) = o;
                }
            } else {
                #pragma unroll 1
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint32_t a = load_u32_l1_noalloc(wr, wi + j * 2u + 0u);
                    const uint32_t b = load_u32_l1_noalloc(wr, wi + j * 2u + 1u);
                    uint4 o;
                    o.x = pack2((a >>  0u) & 0xFFu, (a >>  8u) & 0xFFu);
                    o.y = pack2((a >> 16u) & 0xFFu, (a >> 24u) & 0xFFu);
                    o.z = pack2((b >>  0u) & 0xFFu, (b >>  8u) & 0xFFu);
                    o.w = pack2((b >> 16u) & 0xFFu, (b >> 24u) & 0xFFu);
                    *reinterpret_cast<uint4*>(&sB[r][q * 32u + j * 8u]) = o;
                }
            }
        } else if (bits == 6u) {
            const uint32_t wi = (col_base * 6u) >> 5u;
            #pragma unroll 1
            for (uint32_t h = 0u; h < 2u; ++h) {
                const uint32_t a = load_u32_l1_noalloc(wr, wi + h * 3u + 0u);
                const uint32_t b = load_u32_l1_noalloc(wr, wi + h * 3u + 1u);
                const uint32_t c = load_u32_l1_noalloc(wr, wi + h * 3u + 2u);
                const uint32_t v1 = (a >> 24u) | (b << 8u);
                uint4 o;
                o.x = pack2((a >>  0u) & 0x3Fu, (a >>  6u) & 0x3Fu);
                o.y = pack2((a >> 12u) & 0x3Fu, (a >> 18u) & 0x3Fu);
                o.z = pack2((v1 >>  0u) & 0x3Fu, (v1 >>  6u) & 0x3Fu);
                o.w = pack2((v1 >> 12u) & 0x3Fu, (v1 >> 18u) & 0x3Fu);
                *reinterpret_cast<uint4*>(&sB[r][q * 32u + h * 16u + 0u]) = o;
                const uint32_t v2 = (b >> 16u) | (c << 16u);
                const uint32_t v3 = c >> 8u;
                o.x = pack2((v2 >>  0u) & 0x3Fu, (v2 >>  6u) & 0x3Fu);
                o.y = pack2((v2 >> 12u) & 0x3Fu, (v2 >> 18u) & 0x3Fu);
                o.z = pack2((v3 >>  0u) & 0x3Fu, (v3 >>  6u) & 0x3Fu);
                o.w = pack2((v3 >> 12u) & 0x3Fu, (v3 >> 18u) & 0x3Fu);
                *reinterpret_cast<uint4*>(&sB[r][q * 32u + h * 16u + 8u]) = o;
            }
        } else {
            const uint32_t wi = col_base >> 4u;
            #pragma unroll 1
            for (uint32_t h = 0u; h < 2u; ++h) {
                const uint32_t w = load_u32_l1_noalloc(wr, wi + h);
                uint4 o;
                o.x = pack2((w >>  0u) & 3u, (w >>  2u) & 3u);
                o.y = pack2((w >>  4u) & 3u, (w >>  6u) & 3u);
                o.z = pack2((w >>  8u) & 3u, (w >> 10u) & 3u);
                o.w = pack2((w >> 12u) & 3u, (w >> 14u) & 3u);
                *reinterpret_cast<uint4*>(&sB[r][q * 32u + h * 16u + 0u]) = o;
                o.x = pack2((w >> 16u) & 3u, (w >> 18u) & 3u);
                o.y = pack2((w >> 20u) & 3u, (w >> 22u) & 3u);
                o.z = pack2((w >> 24u) & 3u, (w >> 26u) & 3u);
                o.w = pack2((w >> 28u) & 3u, (w >> 30u) & 3u);
                *reinterpret_cast<uint4*>(&sB[r][q * 32u + h * 16u + 8u]) = o;
            }
        }
        return;
    }

    const uint32_t mask = (1u << bits) - 1u;
    auto dec_one = [&](uint32_t c) -> float {
        if (c >= K) return 0.0f;
        const uint32_t bit = c * bits;
        const uint32_t wi  = bit >> 5u;
        const uint32_t sh  = bit & 31u;
        uint32_t qv = load_u32_l1_noalloc(wr, wi) >> sh;
        if (sh + bits > 32u && wi + 1u < W) qv |= load_u32_l1_noalloc(wr, wi + 1u) << (32u - sh);
        const uint32_t grp = c / gs;
        const float sc = __bfloat162float(__ldg(&sr[grp]));
        const float bi = br ? __bfloat162float(__ldg(&br[grp])) : 0.0f;
        return fmaf(static_cast<float>(qv & mask), sc, bi);
    };
    #pragma unroll 1
    for (uint32_t j = 0u; j < 4u; ++j) {
        const uint32_t c0 = col_base + j * 8u;
        uint4 out;
        out.x = pack_bf16x2_u32(dec_one(c0 + 0u), dec_one(c0 + 1u));
        out.y = pack_bf16x2_u32(dec_one(c0 + 2u), dec_one(c0 + 3u));
        out.z = pack_bf16x2_u32(dec_one(c0 + 4u), dec_one(c0 + 5u));
        out.w = pack_bf16x2_u32(dec_one(c0 + 6u), dec_one(c0 + 7u));
        *reinterpret_cast<uint4*>(&sB[r][q * 32u + j * 8u]) = out;
    }
}

template <int BITS_MODE, class ActParams>
static __global__ __launch_bounds__(256, 2) void k_moe3d_grp_gu_affine_tc(
    Moe3DProj gate, Moe3DProj up,
    const __nv_bfloat16* __restrict__ x_bf16,
    const float*         __restrict__ x_scale,
    const int32_t*       __restrict__ d_slot_tok,
    const Moe3DTileDesc* __restrict__ d_tiles,
    const uint32_t*      __restrict__ d_counters,
    __nv_bfloat16*       __restrict__ d_act_bf16,
    uint32_t act_kind, ActParams act_params, uint32_t do_out_fwht32)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) union {
        struct { uint16_t sA[96][136]; uint16_t sB[64][136]; } ab;
        uint16_t s_act[96][64];
        float    s_out[96][65];
    } smem;
    __shared__ int32_t s_tok[96];
    __shared__ float   s_xsc[96];

    const uint32_t tile_idx = blockIdx.y;
    const uint32_t bn       = blockIdx.x * 64u;
    if (tile_idx < d_counters[0] && bn < gate.N) {
        const Moe3DTileDesc tl = d_tiles[tile_idx];
        const uint32_t local_e    = tl.local_expert;
        const uint32_t slot_start = tl.slot_start;
        const uint32_t m_len      = tl.m_len;
        const uint32_t tid        = threadIdx.x;

        if (tid < 96u) {
            const int32_t tok = (tid < m_len) ? d_slot_tok[slot_start + tid] : 0;
            s_tok[tid] = tok;
            s_xsc[tid] = (tid < m_len && x_scale) ? x_scale[tok] : 1.0f;
        }
        moe3d_tc96_zero_pad_sA(smem.ab.sA, m_len, tid);
        __syncthreads();

        const uint32_t K   = gate.K;
        const bool fast_a  = ((K & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(x_bf16) & 15ULL) == 0ULL);

        Moe3DTcAcc24 ag{}, au{};
        bool used_fast4 = false;
        if constexpr (BITS_MODE == 4) {
            const uint32_t gs_g = (gate.gs > 0u) ? gate.gs : K;
            const uint32_t gs_u = (up.gs   > 0u) ? up.gs   : K;
            const bool fast_aff4 = ((K & 31u) == 0u)
                                && (gs_g >= 32u) && ((gs_g & (gs_g - 1u)) == 0u) && ((K & (gs_g - 1u)) == 0u)
                                && (gs_u >= 32u) && ((gs_u & (gs_u - 1u)) == 0u) && ((K & (gs_u - 1u)) == 0u)
                                && ((gate.eff_wpr() & 3u) == 0u) && ((up.eff_wpr() & 3u) == 0u)
                                && ((reinterpret_cast<uintptr_t>(gate.d_w) & 15ULL) == 0ULL)
                                && ((reinterpret_cast<uintptr_t>(up.d_w)   & 15ULL) == 0ULL);
            if (fast_aff4) {
                used_fast4 = true;
                const uint32_t gsh_g = static_cast<uint32_t>(__ffs(static_cast<int>(gs_g)) - 1);
                const uint32_t gsh_u = static_cast<uint32_t>(__ffs(static_cast<int>(gs_u)) - 1);
                for (uint32_t k0 = 0u; k0 < K; k0 += 128u) {
                    const Moe3DRegA6 regA = moe3d_tc96_prefetch_sA(x_bf16, s_tok, tid, m_len, k0, K, fast_a && (k0 + 128u <= K));
                    moe3d_tc96_load_sB_affine4_fast(smem.ab.sB, gate, local_e, bn, k0, tid, gsh_g);
                    moe3d_tc96_store_sA(smem.ab.sA, regA, tid, m_len);
                    __syncthreads();
                    moe3d_tc96_mma_128(smem.ab.sA, smem.ab.sB, m_len, ag);
                    __syncthreads();
                    moe3d_tc96_load_sB_affine4_fast(smem.ab.sB, up, local_e, bn, k0, tid, gsh_u);
                    __syncthreads();
                    moe3d_tc96_mma_128(smem.ab.sA, smem.ab.sB, m_len, au);
                    if (k0 + 128u < K) __syncthreads();
                }
            }
        }
        if (!used_fast4) {
            for (uint32_t k0 = 0u; k0 < K; k0 += 128u) {
                moe3d_tc96_load_sA_direct(smem.ab.sA, x_bf16, s_tok, tid, m_len, k0, K, fast_a && (k0 + 128u <= K));
                moe3d_tc96_load_sB_affine_slow(smem.ab.sB, gate, local_e, bn, k0, tid);
                __syncthreads();
                moe3d_tc96_mma_128(smem.ab.sA, smem.ab.sB, m_len, ag);
                __syncthreads();
                moe3d_tc96_load_sB_affine_slow(smem.ab.sB, up, local_e, bn, k0, tid);
                __syncthreads();
                moe3d_tc96_mma_128(smem.ab.sA, smem.ab.sB, m_len, au);
                if (k0 + 128u < K) __syncthreads();
            }
        }

        const uint32_t warp   = tid >> 5u;
        const uint32_t lane   = tid & 31u;
        const uint32_t m_warp = warp >> 2u;
        const uint32_t n_base = (warp & 3u) * 16u;
        const uint32_t g      = lane >> 2u;
        const uint32_t t      = lane & 3u;
        moe3d_tc96_scale_acc(ag, s_xsc, m_warp, m_len, g, 1.0f, 1.0f, 1.0f, 1.0f);
        moe3d_tc96_scale_acc(au, s_xsc, m_warp, m_len, g, 1.0f, 1.0f, 1.0f, 1.0f);
        moe3d_tc96_gu_epilogue(smem.s_act, smem.s_out, d_act_bf16, slot_start, m_len, bn, gate.N,
                               tid, warp, lane, m_warp, n_base, g, t, ag, au, act_kind, act_params, do_out_fwht32);
    }
    __syncthreads();
    BE_PDL_TAIL();
}

template <bool IS_DOWN_SCATTER, int BITS_MODE>
static __global__ __launch_bounds__(256, 2) void k_moe3d_grp_single_affine_tc(
    Moe3DProj proj,
    const __nv_bfloat16* __restrict__ x_bf16,
    const float*         __restrict__ x_scale,
    const int32_t*       __restrict__ d_slot_tok,
    const float*         __restrict__ d_slot_wt,
    const Moe3DTileDesc* __restrict__ d_tiles,
    const uint32_t*      __restrict__ d_counters,
    float*               __restrict__ d_out,
    uint32_t x_per_slot)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) union {
        struct { uint16_t sA[96][136]; uint16_t sB[64][136]; } ab;
        float s_out[96][65];
    } smem;
    __shared__ int32_t s_row[96];
    __shared__ int32_t s_tok[96];
    __shared__ float   s_wt[96];
    __shared__ float   s_xsc[96];

    constexpr bool USE_BN128 = IS_DOWN_SCATTER && (BITS_MODE == 4);
    const uint32_t tile_idx = blockIdx.y;
    const uint32_t bn       = USE_BN128 ? (blockIdx.x * 128u) : (blockIdx.x * 64u);
    if (tile_idx < d_counters[0] && bn < proj.N) {
        const Moe3DTileDesc tl = d_tiles[tile_idx];
        const uint32_t local_e    = tl.local_expert;
        const uint32_t slot_start = tl.slot_start;
        const uint32_t m_len      = tl.m_len;
        const uint32_t tid        = threadIdx.x;

        if (tid < 96u) {
            const int32_t tok = (tid < m_len) ? d_slot_tok[slot_start + tid] : 0;
            const int32_t rw  = x_per_slot ? static_cast<int32_t>(slot_start + tid) : tok;
            s_tok[tid] = tok;
            s_row[tid] = rw;
            s_wt[tid]  = (tid < m_len) ? d_slot_wt[slot_start + tid] : 0.0f;
            s_xsc[tid] = (tid < m_len && x_scale) ? x_scale[rw] : 1.0f;
        }
        moe3d_tc96_zero_pad_sA(smem.ab.sA, m_len, tid);
        __syncthreads();

        const uint32_t K   = proj.K;
        const bool fast_a  = ((K & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(x_bf16) & 15ULL) == 0ULL);
        const bool has_n1  = USE_BN128 && (bn + 64u < proj.N);

        Moe3DTcAcc24 a0{}, a1{};
        bool used_fast4 = false;
        if constexpr (BITS_MODE == 4) {
            const uint32_t gs = (proj.gs > 0u) ? proj.gs : K;
            const bool fast_aff4 = ((K & 31u) == 0u)
                                && (gs >= 32u) && ((gs & (gs - 1u)) == 0u) && ((K & (gs - 1u)) == 0u)
                                && ((proj.eff_wpr() & 3u) == 0u)
                                && ((reinterpret_cast<uintptr_t>(proj.d_w) & 15ULL) == 0ULL);
            if (fast_aff4) {
                used_fast4 = true;
                const uint32_t gsh = static_cast<uint32_t>(__ffs(static_cast<int>(gs)) - 1);
                for (uint32_t k0 = 0u; k0 < K; k0 += 128u) {
                    const Moe3DRegA6 regA = moe3d_tc96_prefetch_sA(x_bf16, s_row, tid, m_len, k0, K, fast_a && (k0 + 128u <= K));
                    moe3d_tc96_load_sB_affine4_fast(smem.ab.sB, proj, local_e, bn, k0, tid, gsh);
                    moe3d_tc96_store_sA(smem.ab.sA, regA, tid, m_len);
                    __syncthreads();
                    moe3d_tc96_mma_128(smem.ab.sA, smem.ab.sB, m_len, a0);
                    if constexpr (USE_BN128) {
                        if (has_n1) {
                            __syncthreads();
                            moe3d_tc96_load_sB_affine4_fast(smem.ab.sB, proj, local_e, bn + 64u, k0, tid, gsh);
                            __syncthreads();
                            moe3d_tc96_mma_128(smem.ab.sA, smem.ab.sB, m_len, a1);
                        }
                    }
                    if (k0 + 128u < K) __syncthreads();
                }
            }
        }
        if (!used_fast4) {
            for (uint32_t k0 = 0u; k0 < K; k0 += 128u) {
                moe3d_tc96_load_sA_direct(smem.ab.sA, x_bf16, s_row, tid, m_len, k0, K, fast_a && (k0 + 128u <= K));
                moe3d_tc96_load_sB_affine_slow(smem.ab.sB, proj, local_e, bn, k0, tid);
                __syncthreads();
                moe3d_tc96_mma_128(smem.ab.sA, smem.ab.sB, m_len, a0);
                if constexpr (USE_BN128) {
                    if (has_n1) {
                        __syncthreads();
                        moe3d_tc96_load_sB_affine_slow(smem.ab.sB, proj, local_e, bn + 64u, k0, tid);
                        __syncthreads();
                        moe3d_tc96_mma_128(smem.ab.sA, smem.ab.sB, m_len, a1);
                    }
                }
                if (k0 + 128u < K) __syncthreads();
            }
        }

        const uint32_t warp   = tid >> 5u;
        const uint32_t lane   = tid & 31u;
        const uint32_t m_warp = warp >> 2u;
        const uint32_t n_base = (warp & 3u) * 16u;
        const uint32_t g      = lane >> 2u;
        const uint32_t t      = lane & 3u;
        const bool det_wr     = (x_per_slot == 2u);
        moe3d_tc96_scale_acc(a0, s_xsc, m_warp, m_len, g, 1.0f, 1.0f, 1.0f, 1.0f);
        moe3d_tc96_single_epilogue<IS_DOWN_SCATTER>(
            smem.s_out, d_out, s_tok, s_wt, slot_start, m_len, bn, proj.N, warp, lane, m_warp, n_base, g, t, a0, det_wr);
        if constexpr (USE_BN128) {
            if (has_n1) {
                moe3d_tc96_scale_acc(a1, s_xsc, m_warp, m_len, g, 1.0f, 1.0f, 1.0f, 1.0f);
                moe3d_tc96_single_epilogue<true>(
                    smem.s_out, d_out, s_tok, s_wt, slot_start, m_len, bn + 64u, proj.N, warp, lane, m_warp, n_base, g, t, a1, det_wr);
            }
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* ============================================================================
 * 9. Legacy Prefill Expert Dequantizers (Preserved Public Symbols)
 * ============================================================================ */

static __device__ __forceinline__ void moe3d_dequant_blk128_4elems(
    const Moe3DProj& p,
    uint32_t local_e,
    size_t erow,
    uint32_t blk128,
    uint32_t lane,
    float& v0, float& v1, float& v2, float& v3)
{
    const uint32_t base = blk128 * 128u + lane * 4u;
    v0 = 0.0f; v1 = 0.0f; v2 = 0.0f; v3 = 0.0f;

    if (p.kind == MOE3D_JANGT) {
        const uint32_t W    = p.eff_wpr();
        const uint32_t* wr  = reinterpret_cast<const uint32_t*>(p.d_w) + erow * W;
        const float sc      = __ldg(&reinterpret_cast<const float*>(p.d_s)[erow]);
        const uint32_t t0   = blk128 * 64u + lane * 2u;
        const uint32_t half_k = p.K >> 1u;
        if (t0 < half_k)      moe3d_jangt_decode_pair(wr, W, t0, p.jp, v0, v1);
        if (t0 + 1u < half_k) moe3d_jangt_decode_pair(wr, W, t0 + 1u, p.jp, v2, v3);
        warp_fwht128(v0, v1, v2, v3, lane);

        const float* e_cs = p.d_cs ? (p.d_cs + static_cast<size_t>(local_e) * p.K) : nullptr;
        auto scale_col = [&](float val, uint32_t r) -> float {
            const uint32_t k = base + r;
            if (k >= p.K) return 0.0f;
            float s = sc;
            if (p.d_su) s *= __ldg(&p.d_su[k]);
            if (e_cs)   s *= __ldg(&e_cs[k]);
            return val * s;
        };
        v0 = scale_col(v0, 0u); v1 = scale_col(v1, 1u); v2 = scale_col(v2, 2u); v3 = scale_col(v3, 3u);

        if (p.d_ocol && p.O > 0u) {
            const int32_t* e_ocol = p.d_ocol + static_cast<size_t>(local_e) * p.O;
            const __half*  wout   = p.d_b ? (reinterpret_cast<const __half*>(p.d_b) + erow * p.O) : nullptr;
            uint32_t out_mask = 0u;
            float ov0 = 0.0f, ov1 = 0.0f, ov2 = 0.0f, ov3 = 0.0f;
            for (uint32_t o = 0u; o < p.O; ++o) {
                const int32_t col = __ldg(&e_ocol[o]);
                if (col >= static_cast<int32_t>(base) && col < static_cast<int32_t>(base + 4u)) {
                    const uint32_t r = static_cast<uint32_t>(col) - base;
                    out_mask |= (1u << r);
                    const float wv = wout ? __half2float(__ldg(&wout[o])) : 0.0f;
                    if (r == 0u) ov0 += wv;
                    else if (r == 1u) ov1 += wv;
                    else if (r == 2u) ov2 += wv;
                    else ov3 += wv;
                }
            }
            if (out_mask & 1u) v0 = ov0;
            if (out_mask & 2u) v1 = ov1;
            if (out_mask & 4u) v2 = ov2;
            if (out_mask & 8u) v3 = ov3;
        }
        return;
    }

    if (p.kind == MOE3D_AFFINE) {
        const uint32_t W   = p.eff_wpr();
        const uint32_t gs  = (p.gs > 0u) ? p.gs : p.K;
        const uint32_t gpr = (p.K + gs - 1u) / gs;
        const bool pow2_gs = (gs & (gs - 1u)) == 0u;
        const uint32_t gsh = pow2_gs ? static_cast<uint32_t>(__ffs(static_cast<int>(gs)) - 1) : 0u;
        const uint32_t* wr = reinterpret_cast<const uint32_t*>(p.d_w) + erow * W;
        const __nv_bfloat16* sr = reinterpret_cast<const __nv_bfloat16*>(p.d_s) + erow * gpr;
        const __nv_bfloat16* br = p.d_b ? (reinterpret_cast<const __nv_bfloat16*>(p.d_b) + erow * gpr) : nullptr;
        const uint32_t mask = (1u << p.bits) - 1u;

        auto dec_aff = [&](uint32_t r) -> float {
            const uint32_t c = base + r;
            if (c >= p.K) return 0.0f;
            const uint32_t bit = c * p.bits;
            const uint32_t wi  = bit >> 5u;
            const uint32_t sh  = bit & 31u;
            uint32_t q = load_u32_l1_noalloc(wr, wi) >> sh;
            if (sh + p.bits > 32u && (wi + 1u) < W) q |= load_u32_l1_noalloc(wr, wi + 1u) << (32u - sh);
            const uint32_t g = pow2_gs ? (c >> gsh) : (c / gs);
            const float sc = __bfloat162float(__ldg(&sr[g]));
            const float bi = br ? __bfloat162float(__ldg(&br[g])) : 0.0f;
            return fmaf(static_cast<float>(q & mask), sc, bi);
        };
        v0 = dec_aff(0u); v1 = dec_aff(1u); v2 = dec_aff(2u); v3 = dec_aff(3u);
        return;
    }

    if (p.kind == MOE3D_NVFP4) {
        const uint32_t bpr  = (p.K + 1u) >> 1u;
        const uint32_t gpr  = (p.K + 15u) >> 4u;
        const uint8_t* wr_b = reinterpret_cast<const uint8_t*>(p.d_w) + erow * bpr;
        const uint8_t* sr   = reinterpret_cast<const uint8_t*>(p.d_s) + erow * gpr;
        const float inv_gs  = p.d_b ? __ldg(&reinterpret_cast<const float*>(p.d_b)[local_e]) : 1.0f;
        if (base < p.K) {
            const float sc = moe3d_ue4m3_to_f32(__ldg(&sr[base >> 4u])) * inv_gs;
            const uint32_t b0_idx = base >> 1u;
            const uint8_t byte0 = __ldg(&wr_b[b0_idx]);
            v0 = decode_e2m1_f32(byte0 & 0x0Fu) * sc;
            if (base + 1u < p.K) v1 = decode_e2m1_f32(byte0 >> 4u) * sc;
            if (base + 2u < p.K) {
                const uint8_t byte1 = __ldg(&wr_b[b0_idx + 1u]);
                v2 = decode_e2m1_f32(byte1 & 0x0Fu) * sc;
                if (base + 3u < p.K) v3 = decode_e2m1_f32(byte1 >> 4u) * sc;
            }
        }
        return;
    }

    if (p.kind == MOE3D_MXFP8) {
        const uint32_t gpr  = (p.K + 31u) >> 5u;
        const uint8_t* wr_b = reinterpret_cast<const uint8_t*>(p.d_w) + erow * p.K;
        if (base < p.K) {
            const uint32_t g_idx = base >> 5u;
            const uint8_t s_u8 = p.has_compact_ue8m0()
                ? bloodengine::spark::w15b::be_compact_ue8m0_decode_u8(p.compact_s, static_cast<uint32_t>(erow), g_idx)
                : __ldg(&reinterpret_cast<const uint8_t*>(p.d_s)[erow * gpr + g_idx]);
            const float sc = decode_ue8m0_f32(s_u8);
            v0 = fp8_e4m3_to_f32(__ldg(&wr_b[base + 0u])) * sc;
            if (base + 1u < p.K) v1 = fp8_e4m3_to_f32(__ldg(&wr_b[base + 1u])) * sc;
            if (base + 2u < p.K) v2 = fp8_e4m3_to_f32(__ldg(&wr_b[base + 2u])) * sc;
            if (base + 3u < p.K) v3 = fp8_e4m3_to_f32(__ldg(&wr_b[base + 3u])) * sc;
        }
    }
}

static __device__ __forceinline__ float moe3d_dequant_jangh2_elem32(
    const Moe3DProj& p, size_t erow, uint32_t c0, uint32_t lane)
{
    const uint32_t W   = p.eff_wpr();
    const uint32_t* wr = reinterpret_cast<const uint32_t*>(p.d_w) + erow * W;
    const float sc     = __half2float(__ldg(&reinterpret_cast<const __half*>(p.d_s)[erow]));
    const uint32_t c   = c0 + lane;
    float cv = 0.0f;
    if (c < p.K) {
        if (p.bits == 2u) {
            const uint32_t q = (load_u32_l1_noalloc(wr, c >> 4u) >> ((c & 15u) << 1u)) & 3u;
            cv = moe3d_jangh2_2b(q);
        } else {
            const uint32_t mask = (1u << p.bits) - 1u;
            const float center  = 0.5f * static_cast<float>(mask);
            float alpha = 0.0f, beta = 0.0f;
            be_jangh_cubic_params(p.bits, &alpha, &beta);
            const uint32_t bit = c * p.bits;
            const uint32_t wi  = bit >> 5u;
            const uint32_t sh  = bit & 31u;
            uint32_t q = load_u32_l1_noalloc(wr, wi) >> sh;
            if (sh + p.bits > 32u && (wi + 1u) < W) q |= load_u32_l1_noalloc(wr, wi + 1u) << (32u - sh);
            const float u = static_cast<float>(q & mask) - center;
            cv = u * fmaf(beta, u * u, alpha);
        }
    }
    return warp_fwht32(cv, lane) * sc;
}

static __global__ __launch_bounds__(128, 4) void k_moe3d_dequant_expert_to_bf16(
    Moe3DProj proj, uint32_t local_e, __nv_bfloat16* __restrict__ out_bf16)
{
    const uint32_t warp     = threadIdx.x >> 5u;
    const uint32_t lane     = threadIdx.x & 31u;
    const uint32_t n_blk128 = (proj.K + 127u) >> 7u;
    const size_t   gwarp    = static_cast<size_t>(blockIdx.x) * 4u + warp;
    const size_t   tot_w    = static_cast<size_t>(proj.N) * n_blk128;
    BE_PDL_ENTRY();

    if (local_e < proj.E && gwarp < tot_w) {
        const uint32_t row    = static_cast<uint32_t>(gwarp / n_blk128);
        const uint32_t blk128 = static_cast<uint32_t>(gwarp - static_cast<size_t>(row) * n_blk128);
        const size_t   erow   = static_cast<size_t>(local_e) * proj.eff_stride_n() + proj.row_offset + row;
        __nv_bfloat16* dst    = out_bf16 + static_cast<size_t>(row) * proj.K;

        if (proj.kind == MOE3D_JANGH2) {
            #pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                const uint32_t c0 = blk128 * 128u + s * 32u;
                if (c0 < proj.K) {
                    const float hv = moe3d_dequant_jangh2_elem32(proj, erow, c0, lane);
                    const uint32_t c = c0 + lane;
                    if (c < proj.K) dst[c] = __float2bfloat16_rn(hv);
                }
            }
        } else {
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            moe3d_dequant_blk128_4elems(proj, local_e, erow, blk128, lane, v0, v1, v2, v3);
            moe3d_store_bf16x4(dst, blk128 * 128u + lane * 4u, proj.K, v0, v1, v2, v3);
        }
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(128, 4) void k_moe3d_dequant_expert_to_fp8_rowscale(
    Moe3DProj proj, uint32_t local_e,
    uint8_t* __restrict__ out_fp8, float* __restrict__ out_row_scale)
{
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    BE_PDL_ENTRY();

    if (local_e < proj.E && row < proj.N) {
        const size_t   erow     = static_cast<size_t>(local_e) * proj.eff_stride_n() + proj.row_offset + row;
        const uint32_t n_blk128 = (proj.K + 127u) >> 7u;
        uint8_t*       dst      = out_fp8 + static_cast<size_t>(row) * proj.K;

        float amax = 0.0f;
        if (proj.kind == MOE3D_JANGH2) {
            for (uint32_t c0 = 0u; c0 < proj.K; c0 += 32u) {
                const float hv = moe3d_dequant_jangh2_elem32(proj, erow, c0, lane);
                if (c0 + lane < proj.K) amax = fmaxf(amax, fabsf(hv));
            }
        } else {
            for (uint32_t blk128 = 0u; blk128 < n_blk128; ++blk128) {
                float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                moe3d_dequant_blk128_4elems(proj, local_e, erow, blk128, lane, v0, v1, v2, v3);
                const uint32_t base = blk128 * 128u + lane * 4u;
                if (base + 0u < proj.K) amax = fmaxf(amax, fabsf(v0));
                if (base + 1u < proj.K) amax = fmaxf(amax, fabsf(v1));
                if (base + 2u < proj.K) amax = fmaxf(amax, fabsf(v2));
                if (base + 3u < proj.K) amax = fmaxf(amax, fabsf(v3));
            }
        }
        const float row_amax  = warp_reduce_max(amax);
        const float row_scale = (row_amax > 0.0f) ? (row_amax * (1.0f / 448.0f)) : 1.0f;
        const float inv_scale = (row_amax > 0.0f) ? (448.0f / row_amax) : 0.0f;
        if (lane == 0u) out_row_scale[row] = row_scale;

        if (proj.kind == MOE3D_JANGH2) {
            for (uint32_t c0 = 0u; c0 < proj.K; c0 += 32u) {
                const float hv = moe3d_dequant_jangh2_elem32(proj, erow, c0, lane);
                const uint32_t c = c0 + lane;
                if (c < proj.K) dst[c] = f32_to_fp8_e4m3(hv * inv_scale);
            }
        } else {
            for (uint32_t blk128 = 0u; blk128 < n_blk128; ++blk128) {
                float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                moe3d_dequant_blk128_4elems(proj, local_e, erow, blk128, lane, v0, v1, v2, v3);
                const uint32_t base = blk128 * 128u + lane * 4u;
                if (base + 4u <= proj.K && ((reinterpret_cast<uintptr_t>(dst + base) & 3ULL) == 0ULL)) {
                    *reinterpret_cast<uint32_t*>(dst + base) =
                        pack4_fp8_e4m3(v0 * inv_scale, v1 * inv_scale, v2 * inv_scale, v3 * inv_scale);
                } else {
                    if (base + 0u < proj.K) dst[base + 0u] = f32_to_fp8_e4m3(v0 * inv_scale);
                    if (base + 1u < proj.K) dst[base + 1u] = f32_to_fp8_e4m3(v1 * inv_scale);
                    if (base + 2u < proj.K) dst[base + 2u] = f32_to_fp8_e4m3(v2 * inv_scale);
                    if (base + 3u < proj.K) dst[base + 3u] = f32_to_fp8_e4m3(v3 * inv_scale);
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * 10. Host Launchers:
 *     - launch_moe3d_forward_m1_16  (Cooperative Weight-Sharing 0-ULP Law-7)
 *     - launch_moe3d_prefill_tc     (Zero-Sync 5-Launch BF16 Grouped TC Prefill)
 *     - launch_moe3d_dequant_expert_{bf16,fp8} (Preserved)
 * ============================================================================ */

inline bool moe3d_can_affine_dp4a(const Moe3DProj& p) {
    return (p.kind == MOE3D_AFFINE)
        && (p.bits == 4u || p.bits == 6u || p.bits == 8u)
        && ((p.K & 63u) == 0u)
        && (p.gs == 32u || p.gs == 64u || p.gs == 128u)
        && ((p.eff_wpr() & 3u) == 0u)
        && ((reinterpret_cast<uintptr_t>(p.d_w) & 15ULL) == 0ULL);
}

inline bool moe3d_stream_is_capturing(cudaStream_t stream) {
    if (stream == nullptr) return false;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    return (cudaStreamIsCapturing(stream, &cap) == cudaSuccess) && (cap != cudaStreamCaptureStatusNone);
}

inline cudaError_t launch_moe3d_exl3_fwht128_in(
    const Moe3DProj& proj,
    const float*     d_x_in,
    const int32_t*   d_top_ids,
    float*           d_x_rot,
    uint32_t M, uint32_t top_k,
    uint32_t ep_start, uint32_t ep_end,
    bool per_slot_in,
    bool enable_pdl,
    cudaStream_t stream)
{
    if (M == 0u) return cudaSuccess;
    if (proj.kind != MOE3D_EXL3 || !d_x_in || !d_x_rot || proj.K == 0u) return cudaErrorInvalidValue;
    if (proj.exl3_su_per_expert != 0u && !d_top_ids) return cudaErrorInvalidValue;
    const uint32_t eff_ep_end = (ep_start == 0u && ep_end == 0u) ? proj.E : ep_end;
    const uint32_t E_loc      = (eff_ep_end > ep_start) ? (eff_ep_end - ep_start) : 0u;
    const uint32_t K_pad      = proj.eff_exl3_k_pad();
    const uint32_t n_rows     = (per_slot_in || proj.exl3_su_per_expert != 0u) ? (M * top_k) : M;
    return be_launch_pdl(
        stream, dim3(K_pad >> 7u, n_rows), dim3(128u), 0, enable_pdl,
        k_moe3d_exl3_fwht128_in,
        d_x_in, proj.d_su, d_top_ids, d_x_rot,
        M, top_k, proj.K, K_pad, E_loc, ep_start, eff_ep_end,
        per_slot_in ? 1u : 0u, proj.exl3_su_per_expert);
}

template <class ActParams>
inline cudaError_t launch_moe3d_exl3_gu_swiglu(
    const Moe3DProj&      gate,
    const Moe3DProj&      up,
    const int32_t*        d_top_ids,
    const Moe3DUniqueExp* d_uniq,
    const uint32_t*       d_n_uniq,
    const float*          d_x_rot_g,
    const float*          d_x_rot_u,
    float*                d_act_out,
    uint32_t M, uint32_t top_k,
    Moe3DActKind act_kind, ActParams act_params,
    uint32_t ep_start, uint32_t ep_end,
    bool enable_pdl,
    cudaStream_t stream,
    const float* d_down_su = nullptr,
    uint32_t down_su_per_expert = 0u,
    float* d_act_rot_out = nullptr)
{
    if (M == 0u) return cudaSuccess;
    if (gate.kind != MOE3D_EXL3 || up.kind != MOE3D_EXL3 || !d_x_rot_g || (!d_act_out && !d_act_rot_out)) {
        return cudaErrorInvalidValue;
    }
    const uint32_t bits2 = gate.eff_exl3_bits2();
    if (bits2 < 2u || bits2 > 16u || bits2 != up.eff_exl3_bits2() || gate.exl3_variant != up.exl3_variant) {
        return cudaErrorInvalidValue;
    }
    if (gate.N != up.N || gate.K != up.K || gate.eff_exl3_n_pad() != up.eff_exl3_n_pad() || gate.eff_exl3_k_pad() != up.eff_exl3_k_pad()) {
        return cudaErrorInvalidValue;
    }
    const uint32_t eff_ep_end = (ep_start == 0u && ep_end == 0u) ? gate.E : ep_end;
    const uint32_t N_pad      = gate.eff_exl3_n_pad();
    const uint32_t n_blk128   = N_pad >> 7u;
    const bool aligned16      = ((reinterpret_cast<uintptr_t>(gate.d_w) & 15ULL) == 0ULL)
                             && ((reinterpret_cast<uintptr_t>(up.d_w) & 15ULL) == 0ULL);

    if (M == 1u) {
        if (!d_top_ids) return cudaErrorInvalidValue;
        auto run_m1 = [&](auto b2_tag) -> cudaError_t {
            constexpr uint32_t B2 = decltype(b2_tag)::value;
            return be_launch_pdl(
                stream, dim3(n_blk128, top_k), dim3(256u), 0, enable_pdl,
                k_moe3d_gu_coop_exl3_m1<B2, ActParams>,
                gate, up, d_top_ids, d_x_rot_g, d_x_rot_u, d_act_out,
                d_down_su, down_su_per_expert, d_act_rot_out,
                top_k, static_cast<uint32_t>(act_kind), act_params, ep_start, eff_ep_end);
        };
        if (aligned16) {
            if (bits2 == 8u)  return run_m1(std::integral_constant<uint32_t, 8u>{});
            if (bits2 == 6u)  return run_m1(std::integral_constant<uint32_t, 6u>{});
            if (bits2 == 7u)  return run_m1(std::integral_constant<uint32_t, 7u>{});
            if (bits2 == 5u)  return run_m1(std::integral_constant<uint32_t, 5u>{});
            if (bits2 == 4u)  return run_m1(std::integral_constant<uint32_t, 4u>{});
            if (bits2 == 3u)  return run_m1(std::integral_constant<uint32_t, 3u>{});
            if (bits2 == 12u) return run_m1(std::integral_constant<uint32_t, 12u>{});
            if (bits2 == 16u) return run_m1(std::integral_constant<uint32_t, 16u>{});
        }
        return run_m1(std::integral_constant<uint32_t, 0u>{});
    }

    if (!d_uniq || !d_n_uniq) return cudaErrorInvalidValue;
    const uint32_t n_mk = M * top_k;
    auto run_mb = [&](auto b2_tag) -> cudaError_t {
        constexpr uint32_t B2 = decltype(b2_tag)::value;
        return be_launch_pdl(
            stream, dim3(n_blk128, n_mk), dim3(512u), 0, enable_pdl,
            k_moe3d_gu_coop_exl3_mb<B2, ActParams>,
            gate, up, d_uniq, d_n_uniq, d_x_rot_g, d_x_rot_u, d_act_out,
            d_down_su, down_su_per_expert, d_act_rot_out,
            top_k, static_cast<uint32_t>(act_kind), act_params);
    };
    if (aligned16) {
        if (bits2 == 8u)  return run_mb(std::integral_constant<uint32_t, 8u>{});
        if (bits2 == 6u)  return run_mb(std::integral_constant<uint32_t, 6u>{});
        if (bits2 == 7u)  return run_mb(std::integral_constant<uint32_t, 7u>{});
        if (bits2 == 5u)  return run_mb(std::integral_constant<uint32_t, 5u>{});
        if (bits2 == 4u)  return run_mb(std::integral_constant<uint32_t, 4u>{});
        if (bits2 == 3u)  return run_mb(std::integral_constant<uint32_t, 3u>{});
        if (bits2 == 12u) return run_mb(std::integral_constant<uint32_t, 12u>{});
        if (bits2 == 16u) return run_mb(std::integral_constant<uint32_t, 16u>{});
    }
    return run_mb(std::integral_constant<uint32_t, 0u>{});
}

inline cudaError_t launch_moe3d_exl3_down_combine(
    const Moe3DProj&      down,
    const int32_t*        d_top_ids,
    const float*          d_top_w,
    const Moe3DUniqueExp* d_uniq,
    const uint32_t*       d_n_uniq,
    const float*          d_act_rot,
    float*                d_down_slots,
    float*                d_y_out,
    uint32_t M, uint32_t top_k,
    uint32_t ep_start, uint32_t ep_end,
    bool enable_pdl,
    cudaStream_t stream)
{
    if (M == 0u) return cudaSuccess;
    if (down.kind != MOE3D_EXL3 || !d_top_ids || !d_top_w || !d_act_rot || !d_y_out) {
        return cudaErrorInvalidValue;
    }
    const uint32_t bits2 = down.eff_exl3_bits2();
    if (bits2 < 2u || bits2 > 16u) return cudaErrorInvalidValue;
    const uint32_t eff_ep_end = (ep_start == 0u && ep_end == 0u) ? down.E : ep_end;
    const uint32_t E_loc      = (eff_ep_end > ep_start) ? (eff_ep_end - ep_start) : 0u;
    const uint32_t N_pad      = down.eff_exl3_n_pad();
    const uint32_t n_blk128   = N_pad >> 7u;
    const bool aligned16      = ((reinterpret_cast<uintptr_t>(down.d_w) & 15ULL) == 0ULL);

    cudaError_t err = cudaSuccess;
    if (M == 1u) {
        const bool use_slots = (d_down_slots != nullptr);
        const dim3 grid(n_blk128, use_slots ? top_k : 1u);
        float* dst = use_slots ? d_down_slots : d_y_out;
        const uint32_t direct_flag = use_slots ? 0u : 1u;
        auto run_m1 = [&](auto b2_tag) -> cudaError_t {
            constexpr uint32_t B2 = decltype(b2_tag)::value;
            return be_launch_pdl(
                stream, grid, dim3(256u), 0, enable_pdl,
                k_moe3d_down_coop_exl3_m1<B2>,
                down, d_top_ids, d_top_w, d_act_rot, dst,
                top_k, ep_start, eff_ep_end, direct_flag);
        };
        if (aligned16) {
            if (bits2 == 8u)       err = run_m1(std::integral_constant<uint32_t, 8u>{});
            else if (bits2 == 6u)  err = run_m1(std::integral_constant<uint32_t, 6u>{});
            else if (bits2 == 7u)  err = run_m1(std::integral_constant<uint32_t, 7u>{});
            else if (bits2 == 5u)  err = run_m1(std::integral_constant<uint32_t, 5u>{});
            else if (bits2 == 4u)  err = run_m1(std::integral_constant<uint32_t, 4u>{});
            else if (bits2 == 3u)  err = run_m1(std::integral_constant<uint32_t, 3u>{});
            else if (bits2 == 12u) err = run_m1(std::integral_constant<uint32_t, 12u>{});
            else if (bits2 == 16u) err = run_m1(std::integral_constant<uint32_t, 16u>{});
            else                   err = run_m1(std::integral_constant<uint32_t, 0u>{});
        } else {
            err = run_m1(std::integral_constant<uint32_t, 0u>{});
        }
        if (err != cudaSuccess) return err;
        if (use_slots) {
            err = be_launch_pdl(
                stream, dim3((down.N + 255u) >> 8u, 1u), dim3(256u), 0, enable_pdl,
                k_moe3d_combine_slots_m16,
                d_down_slots, d_top_ids, d_top_w, d_y_out,
                1u, top_k, down.N, ep_start, eff_ep_end, E_loc);
        }
        return err;
    }

    if (!d_uniq || !d_n_uniq || !d_down_slots) return cudaErrorInvalidValue;
    const uint32_t n_mk = M * top_k;
    auto run_mb = [&](auto b2_tag) -> cudaError_t {
        constexpr uint32_t B2 = decltype(b2_tag)::value;
        return be_launch_pdl(
            stream, dim3(n_blk128, n_mk), dim3(512u), 0, enable_pdl,
            k_moe3d_down_coop_exl3_mb<B2>,
            down, d_uniq, d_n_uniq, d_act_rot, d_down_slots);
    };
    if (aligned16) {
        if (bits2 == 8u)       err = run_mb(std::integral_constant<uint32_t, 8u>{});
        else if (bits2 == 6u)  err = run_mb(std::integral_constant<uint32_t, 6u>{});
        else if (bits2 == 7u)  err = run_mb(std::integral_constant<uint32_t, 7u>{});
        else if (bits2 == 5u)  err = run_mb(std::integral_constant<uint32_t, 5u>{});
        else if (bits2 == 4u)  err = run_mb(std::integral_constant<uint32_t, 4u>{});
        else if (bits2 == 3u)  err = run_mb(std::integral_constant<uint32_t, 3u>{});
        else if (bits2 == 12u) err = run_mb(std::integral_constant<uint32_t, 12u>{});
        else if (bits2 == 16u) err = run_mb(std::integral_constant<uint32_t, 16u>{});
        else                   err = run_mb(std::integral_constant<uint32_t, 0u>{});
    } else {
        err = run_mb(std::integral_constant<uint32_t, 0u>{});
    }
    if (err != cudaSuccess) return err;
    return be_launch_pdl(
        stream, dim3((down.N + 255u) >> 8u, M), dim3(256u), 0, enable_pdl,
        k_moe3d_combine_slots_m16,
        d_down_slots, d_top_ids, d_top_w, d_y_out,
        M, top_k, down.N, ep_start, eff_ep_end, E_loc);
}

template <class ActParams>
inline cudaError_t launch_moe3d_forward_m1_16(
    const Moe3DProj& gate,
    const Moe3DProj& up,
    const Moe3DProj& down,
    const float* d_x,
    const float* d_router_logits,
    const float* d_router_bias,
    float*       d_y_out,
    Moe3DScratch& sc,
    uint32_t M,
    uint32_t E_global,
    uint32_t top_k,
    Moe3DRouteKind route_kind,
    uint32_t n_group,
    uint32_t topk_group,
    float route_scale,
    Moe3DActKind act_kind,
    ActParams act_params,
    uint32_t ep_start,
    uint32_t ep_end,
    bool pre_routed,
    bool enable_pdl,
    cudaStream_t stream)
{
    if (M == 0u) return cudaSuccess;
    if (top_k == 0u || gate.kind == MOE3D_NONE || up.kind == MOE3D_NONE || down.kind == MOE3D_NONE) {
        return cudaErrorInvalidValue;
    }
    if (gate.N != up.N || gate.K != up.K || down.K != gate.N) {
        return cudaErrorInvalidValue;
    }
    if (!d_x || !d_y_out || !sc.d_top_ids || !sc.d_top_w || !sc.d_act) {
        return cudaErrorInvalidValue;
    }

    const uint32_t eff_ep_end = (ep_start == 0u && ep_end == 0u) ? gate.E : ep_end;
    const uint32_t E_loc      = (eff_ep_end > ep_start) ? (eff_ep_end - ep_start) : 0u;
    const uint32_t n_mk       = M * top_k;
    cudaError_t err = cudaSuccess;

    /* Stage 1: Router */
    if (!pre_routed) {
        if (!d_router_logits || E_global == 0u || E_global > 512u) return cudaErrorInvalidValue;
        err = be_launch_pdl(
            stream, dim3(M), dim3(256u), 0, enable_pdl,
            k_moe3d_route_batch,
            d_router_logits, d_router_bias, sc.d_top_ids, sc.d_top_w,
            M, E_global, top_k, static_cast<uint32_t>(route_kind),
            n_group, topk_group, route_scale);
        if (err != cudaSuccess) return err;
    }

    /* Cooperative M=2..16 deduplication (Graph-safe, 0 host sync, skipped for M==1) */
    const bool can_coop = (M >= 2u) && (n_mk <= 512u)
                       && (sc.d_uniq != nullptr) && (sc.d_n_uniq != nullptr) && (sc.cap_uniq >= n_mk)
                       && (sc.d_down_slots != nullptr) && (sc.cap_down_slots >= static_cast<size_t>(n_mk) * down.N);
    if (can_coop) {
        err = be_launch_pdl(
            stream, dim3(1u), dim3(256u), 0, enable_pdl,
            k_moe3d_dedup_m16,
            sc.d_top_ids, sc.d_uniq, sc.d_n_uniq, n_mk, E_loc, ep_start, eff_ep_end);
        if (err != cudaSuccess) return err;
    }

    /* Stage 2: Input transforms for Gate & Up */
    const float* x_rot_g = nullptr;
    const float* x_rot_u = nullptr;

    if (gate.kind == MOE3D_JANGT) {
        if (!sc.d_x_rot_g) return cudaErrorInvalidValue;
        err = be_launch_pdl(
            stream, dim3((gate.K + 127u) >> 7u, n_mk), dim3(32u), 0, enable_pdl,
            k_moe3d_jangt_rot128_batch,
            d_x, gate.d_su, gate.d_cs, gate.d_ocol, sc.d_top_ids, sc.d_x_rot_g,
            M, top_k, gate.K, gate.O, ep_start, eff_ep_end, 0u);
        if (err != cudaSuccess) return err;
        x_rot_g = sc.d_x_rot_g;
    }

    if (up.kind == MOE3D_JANGT) {
        const bool same_rot = (gate.kind == MOE3D_JANGT) &&
                              (up.d_su   == gate.d_su) &&
                              (up.d_cs   == gate.d_cs) &&
                              (up.d_ocol == gate.d_ocol) &&
                              (up.O      == gate.O);
        if (same_rot) {
            x_rot_u = x_rot_g;
        } else {
            float* dst_u = sc.d_x_rot_u ? sc.d_x_rot_u : ((gate.kind != MOE3D_JANGT) ? sc.d_x_rot_g : nullptr);
            if (!dst_u) return cudaErrorInvalidValue;
            err = be_launch_pdl(
                stream, dim3((up.K + 127u) >> 7u, n_mk), dim3(32u), 0, enable_pdl,
                k_moe3d_jangt_rot128_batch,
                d_x, up.d_su, up.d_cs, up.d_ocol, sc.d_top_ids, dst_u,
                M, top_k, up.K, up.O, ep_start, eff_ep_end, 0u);
            if (err != cudaSuccess) return err;
            x_rot_u = dst_u;
        }
    }

    if (gate.kind == MOE3D_JANGH2 || up.kind == MOE3D_JANGH2) {
        float* h32_buf = (gate.kind == MOE3D_JANGH2) ? sc.d_x_rot_g
                       : (sc.d_x_rot_u ? sc.d_x_rot_u : ((gate.kind != MOE3D_JANGT) ? sc.d_x_rot_g : nullptr));
        if (!h32_buf) return cudaErrorInvalidValue;
        const uint32_t nb32 = (gate.K + 31u) >> 5u;
        err = be_launch_pdl(
            stream, dim3((nb32 + 3u) >> 2u, M), dim3(128u), 0, enable_pdl,
            k_moe3d_fwht32_batch, d_x, h32_buf, M, gate.K);
        if (err != cudaSuccess) return err;
        if (gate.kind == MOE3D_JANGH2) x_rot_g = h32_buf;
        if (up.kind   == MOE3D_JANGH2) x_rot_u = h32_buf;
    }

    if (gate.kind == MOE3D_EXL3) {
        if (!sc.d_x_rot_g) return cudaErrorInvalidValue;
        err = launch_moe3d_exl3_fwht128_in(
            gate, d_x, sc.d_top_ids, sc.d_x_rot_g, M, top_k, ep_start, eff_ep_end, false, enable_pdl, stream);
        if (err != cudaSuccess) return err;
        x_rot_g = sc.d_x_rot_g;
    }
    if (up.kind == MOE3D_EXL3) {
        const bool same_exl3_rot = (gate.kind == MOE3D_EXL3)
                                && (up.d_su == gate.d_su)
                                && (up.exl3_su_per_expert == gate.exl3_su_per_expert)
                                && (up.eff_exl3_k_pad() == gate.eff_exl3_k_pad());
        if (same_exl3_rot) {
            x_rot_u = x_rot_g;
        } else {
            float* dst_u = sc.d_x_rot_u ? sc.d_x_rot_u : ((gate.kind != MOE3D_EXL3) ? sc.d_x_rot_g : nullptr);
            if (!dst_u) return cudaErrorInvalidValue;
            err = launch_moe3d_exl3_fwht128_in(
                up, d_x, sc.d_top_ids, dst_u, M, top_k, ep_start, eff_ep_end, false, enable_pdl, stream);
            if (err != cudaSuccess) return err;
            x_rot_u = dst_u;
        }
    }

    const bool use_gu_dp4a = (gate.kind == MOE3D_AFFINE && up.kind == MOE3D_AFFINE)
                          && (gate.bits == up.bits)
                          && moe3d_can_affine_dp4a(gate) && moe3d_can_affine_dp4a(up)
                          && (sc.d_xq8 != nullptr) && (sc.d_xsc != nullptr) && (sc.d_xsum32 != nullptr)
                          && (sc.cap_xq8 >= static_cast<size_t>(M) * gate.K);
    if (use_gu_dp4a) {
        const uint32_t ng64 = gate.K >> 6u;
        err = be_launch_pdl(
            stream, dim3((ng64 + 7u) >> 3u, M), dim3(256u), 0, enable_pdl,
            k_moe3d_quant_q8_g64, d_x, sc.d_xq8, sc.d_xsc, sc.d_xsum32, M, gate.K);
        if (err != cudaSuccess) return err;
    }

    /* Stage 3: Gate + Up + Activation (Cooperative C=1..8 Kernels!) */
    const Moe3DUniqueExp* uniq_ptr = can_coop ? sc.d_uniq   : nullptr;
    const uint32_t*       n_u_ptr  = can_coop ? sc.d_n_uniq : nullptr;
    bool exl3_fused_down_rot = false;
    if (gate.kind == up.kind && (M == 1u || can_coop)) {
        const uint32_t y_grid = can_coop ? n_mk : top_k;
        if (gate.kind == MOE3D_EXL3) {
            const bool fuse_dn_rot = (down.kind == MOE3D_EXL3) && (sc.d_act_rot != nullptr)
                                  && (down.eff_exl3_k_pad() == gate.eff_exl3_n_pad());
            err = launch_moe3d_exl3_gu_swiglu(
                gate, up, sc.d_top_ids, uniq_ptr, n_u_ptr, x_rot_g, x_rot_u, sc.d_act,
                M, top_k, act_kind, act_params, ep_start, eff_ep_end, enable_pdl, stream,
                fuse_dn_rot ? down.d_su : nullptr,
                fuse_dn_rot ? down.exl3_su_per_expert : 0u,
                fuse_dn_rot ? sc.d_act_rot : nullptr);
            exl3_fused_down_rot = fuse_dn_rot;
        } else if (gate.kind == MOE3D_JANGT) {
            err = be_launch_pdl(
                stream, dim3((gate.N + 3u) >> 2u, y_grid), dim3(128u), 0, enable_pdl,
                k_moe3d_gu_coop_jangt<ActParams>,
                gate, up, uniq_ptr, n_u_ptr, sc.d_top_ids, d_x, x_rot_g, x_rot_u, sc.d_act,
                top_k, static_cast<uint32_t>(act_kind), act_params, ep_start, eff_ep_end);
        } else if (gate.kind == MOE3D_JANGH2) {
            err = be_launch_pdl(
                stream, dim3((gate.N + 3u) >> 2u, y_grid), dim3(128u), 0, enable_pdl,
                k_moe3d_gu_coop_jangh2<ActParams>,
                gate, up, uniq_ptr, n_u_ptr, sc.d_top_ids, x_rot_g, x_rot_u, sc.d_act,
                top_k, static_cast<uint32_t>(act_kind), act_params, ep_start, eff_ep_end);
        } else if (gate.kind == MOE3D_NVFP4) {
            err = be_launch_pdl(
                stream, dim3((gate.N + 15u) >> 4u, y_grid), dim3(256u), 0, enable_pdl,
                k_moe3d_gu_coop_nvfp4<ActParams>,
                gate, up, uniq_ptr, n_u_ptr, sc.d_top_ids, d_x, sc.d_act,
                top_k, static_cast<uint32_t>(act_kind), act_params, ep_start, eff_ep_end);
        } else if (gate.kind == MOE3D_MXFP8) {
            err = be_launch_pdl(
                stream, dim3((gate.N + 15u) >> 4u, y_grid), dim3(256u), 0, enable_pdl,
                k_moe3d_gu_coop_mxfp8<ActParams>,
                gate, up, uniq_ptr, n_u_ptr, sc.d_top_ids, d_x, sc.d_act,
                top_k, static_cast<uint32_t>(act_kind), act_params, ep_start, eff_ep_end);
        } else if (use_gu_dp4a) {
            if (gate.bits == 4u) {
                err = be_launch_pdl(
                    stream, dim3((gate.N + 7u) >> 3u, y_grid), dim3(128u), 0, enable_pdl,
                    k_moe3d_gu_coop_affine_dp4a<4, ActParams>,
                    gate, up, uniq_ptr, n_u_ptr, sc.d_top_ids, sc.d_xq8, sc.d_xsc, sc.d_xsum32, sc.d_act,
                    top_k, static_cast<uint32_t>(act_kind), act_params, ep_start, eff_ep_end);
            } else if (gate.bits == 6u) {
                err = be_launch_pdl(
                    stream, dim3((gate.N + 7u) >> 3u, y_grid), dim3(128u), 0, enable_pdl,
                    k_moe3d_gu_coop_affine_dp4a<6, ActParams>,
                    gate, up, uniq_ptr, n_u_ptr, sc.d_top_ids, sc.d_xq8, sc.d_xsc, sc.d_xsum32, sc.d_act,
                    top_k, static_cast<uint32_t>(act_kind), act_params, ep_start, eff_ep_end);
            } else {
                err = be_launch_pdl(
                    stream, dim3((gate.N + 7u) >> 3u, y_grid), dim3(128u), 0, enable_pdl,
                    k_moe3d_gu_coop_affine_dp4a<8, ActParams>,
                    gate, up, uniq_ptr, n_u_ptr, sc.d_top_ids, sc.d_xq8, sc.d_xsc, sc.d_xsum32, sc.d_act,
                    top_k, static_cast<uint32_t>(act_kind), act_params, ep_start, eff_ep_end);
            }
        } else {
            err = be_launch_pdl(
                stream, dim3((gate.N + 3u) >> 2u, y_grid), dim3(128u), 0, enable_pdl,
                k_moe3d_gu_coop_affine_f32<ActParams>,
                gate, up, uniq_ptr, n_u_ptr, sc.d_top_ids, d_x, sc.d_act,
                top_k, static_cast<uint32_t>(act_kind), act_params, ep_start, eff_ep_end);
        }
        if (err != cudaSuccess) return err;
    } else if (gate.kind == up.kind) {
        err = be_launch_pdl(
            stream, dim3((gate.N + 3u) >> 2u, n_mk), dim3(128u), 0, enable_pdl,
            k_moe3d_gu_act_batch<ActParams>,
            gate, up, sc.d_top_ids, d_x, x_rot_g, x_rot_u, sc.d_act,
            M, top_k, static_cast<uint32_t>(act_kind), act_params, ep_start, eff_ep_end);
        if (err != cudaSuccess) return err;
    } else {
        if (!sc.d_up_tmp) return cudaErrorInvalidValue;
        const dim3 gu_grid((gate.N + 3u) >> 2u, n_mk);
        err = be_launch_pdl(
            stream, gu_grid, dim3(128u), 0, enable_pdl,
            k_moe3d_proj_batch,
            gate, sc.d_top_ids, d_x, x_rot_g, sc.d_act, M, top_k, ep_start, eff_ep_end);
        if (err != cudaSuccess) return err;
        err = be_launch_pdl(
            stream, gu_grid, dim3(128u), 0, enable_pdl,
            k_moe3d_proj_batch,
            up, sc.d_top_ids, d_x, x_rot_u, sc.d_up_tmp, M, top_k, ep_start, eff_ep_end);
        if (err != cudaSuccess) return err;
        const size_t tot_act = static_cast<size_t>(n_mk) * gate.N;
        err = be_launch_pdl(
            stream, dim3(static_cast<uint32_t>((tot_act + 255ULL) >> 8u)), dim3(256u), 0, enable_pdl,
            k_moe3d_combine_act_batch<ActParams>,
            sc.d_act, sc.d_up_tmp, sc.d_act, tot_act, static_cast<uint32_t>(act_kind), act_params);
        if (err != cudaSuccess) return err;
    }

    /* Stage 4: Activation transform / quantization for Down */
    const float* act_rot = nullptr;
    if (down.kind == MOE3D_JANGT) {
        if (!sc.d_act_rot) return cudaErrorInvalidValue;
        err = be_launch_pdl(
            stream, dim3((down.K + 127u) >> 7u, n_mk), dim3(32u), 0, enable_pdl,
            k_moe3d_jangt_rot128_batch,
            sc.d_act, down.d_su, down.d_cs, down.d_ocol, sc.d_top_ids, sc.d_act_rot,
            M, top_k, down.K, down.O, ep_start, eff_ep_end, 1u);
        if (err != cudaSuccess) return err;
        act_rot = sc.d_act_rot;
    } else if (down.kind == MOE3D_JANGH2) {
        float* dst_h32 = sc.d_act_rot ? sc.d_act_rot : sc.d_act;
        const uint32_t nb32 = (down.K + 31u) >> 5u;
        err = be_launch_pdl(
            stream, dim3((nb32 + 3u) >> 2u, n_mk), dim3(128u), 0, enable_pdl,
            k_moe3d_fwht32_batch, sc.d_act, dst_h32, n_mk, down.K);
        if (err != cudaSuccess) return err;
        act_rot = dst_h32;
    } else if (down.kind == MOE3D_EXL3) {
        if (!sc.d_act_rot) return cudaErrorInvalidValue;
        if (!exl3_fused_down_rot) {
            err = launch_moe3d_exl3_fwht128_in(
                down, sc.d_act, sc.d_top_ids, sc.d_act_rot, M, top_k, ep_start, eff_ep_end, true, enable_pdl, stream);
            if (err != cudaSuccess) return err;
        }
        act_rot = sc.d_act_rot;
    }

    const bool use_dn_dp4a = moe3d_can_affine_dp4a(down)
                          && (sc.d_act_q8 != nullptr) && (sc.d_act_sc != nullptr) && (sc.d_act_sum32 != nullptr)
                          && (sc.cap_act_q8 >= static_cast<size_t>(n_mk) * down.K);
    if (use_dn_dp4a) {
        const uint32_t ng64 = down.K >> 6u;
        err = be_launch_pdl(
            stream, dim3((ng64 + 7u) >> 3u, n_mk), dim3(256u), 0, enable_pdl,
            k_moe3d_quant_q8_g64, sc.d_act, sc.d_act_q8, sc.d_act_sc, sc.d_act_sum32, n_mk, down.K);
        if (err != cudaSuccess) return err;
    }

    /* Stage 5: Down Projection + Deterministic 0-ULP Weighted Combine */
    if (M == 1u || can_coop) {
        if (down.kind == MOE3D_EXL3) {
            float* exl3_slots = (sc.d_down_slots != nullptr && sc.cap_down_slots >= static_cast<size_t>(n_mk) * down.N)
                ? sc.d_down_slots : nullptr;
            return launch_moe3d_exl3_down_combine(
                down, sc.d_top_ids, sc.d_top_w, uniq_ptr, n_u_ptr, act_rot, exl3_slots, d_y_out,
                M, top_k, ep_start, eff_ep_end, enable_pdl, stream);
        }
        float* dn_dst = can_coop ? sc.d_down_slots : d_y_out;
        const uint32_t dn_y = can_coop ? n_mk : 1u;
        if (down.kind == MOE3D_JANGT) {
            err = be_launch_pdl(
                stream, dim3((down.N + 3u) >> 2u, dn_y), dim3(128u), 0, enable_pdl,
                k_moe3d_down_coop_jangt,
                down, uniq_ptr, n_u_ptr, sc.d_top_ids, sc.d_top_w, sc.d_act, act_rot, dn_dst,
                top_k, ep_start, eff_ep_end);
        } else if (down.kind == MOE3D_JANGH2) {
            err = be_launch_pdl(
                stream, dim3((down.N + 3u) >> 2u, dn_y), dim3(128u), 0, enable_pdl,
                k_moe3d_down_coop_jangh2,
                down, uniq_ptr, n_u_ptr, sc.d_top_ids, sc.d_top_w, act_rot, dn_dst,
                top_k, ep_start, eff_ep_end);
        } else if (down.kind == MOE3D_NVFP4) {
            err = be_launch_pdl(
                stream, dim3((down.N + 15u) >> 4u, dn_y), dim3(256u), 0, enable_pdl,
                k_moe3d_down_coop_nvfp4,
                down, uniq_ptr, n_u_ptr, sc.d_top_ids, sc.d_top_w, sc.d_act, dn_dst,
                top_k, ep_start, eff_ep_end);
        } else if (down.kind == MOE3D_MXFP8) {
            if (can_coop && moe3d_l2_slab_enabled() && down.N > 0u) {
                const bool is_capturing = moe3d_stream_is_capturing(stream);
                const auto l2_cfg       = moe3d_l2_slab_config();
                const auto l2_plan      = bloodengine::spark::w15b::be_l2_slab_plan(n_mk, down.N, l2_cfg);
                const size_t need_f     = static_cast<size_t>(n_mk) * l2_plan.slab_stride_n;
                const bool have_slab    = (l2_plan.num_slabs > 0u && need_f > 0u)
                    && ((!is_capturing)
                            ? moe3d_ensure_l2_slab(sc, need_f)
                            : (sc.d_l2_slab != nullptr && sc.cap_l2_slab >= need_f));
                if (have_slab) {
                    if (!is_capturing) {
                        (void)bloodengine::spark::w15b::be_l2_slab_enable_persisting(
                            stream, sc.d_l2_slab, l2_plan.slab_bytes, l2_cfg);
                    }
                    for (uint32_t s = 0u; s < l2_plan.num_slabs; ++s) {
                        const auto sl = l2_plan.slice(s);
                        if (sl.n_len == 0u) continue;
                        err = be_launch_pdl(
                            stream, dim3((sl.n_len + 15u) >> 4u, dn_y), dim3(256u), 0, enable_pdl,
                            k_moe3d_down_coop_mxfp8_nslab,
                            down, uniq_ptr, n_u_ptr, sc.d_act, sc.d_l2_slab,
                            top_k, sl.n_start, sl.n_len, l2_plan.slab_stride_n);
                        if (err != cudaSuccess) break;
                        err = be_launch_pdl(
                            stream, dim3((sl.n_len + 255u) >> 8u, M), dim3(256u), 0, enable_pdl,
                            k_moe3d_combine_slots_m16_nslab,
                            sc.d_l2_slab, sc.d_top_ids, sc.d_top_w, d_y_out,
                            M, top_k, down.N, sl.n_start, sl.n_len, l2_plan.slab_stride_n,
                            ep_start, eff_ep_end, E_loc);
                        if (err != cudaSuccess) break;
                    }
                    if (!is_capturing && l2_cfg.demote_after_op) {
                        (void)bloodengine::spark::w15b::be_l2_slab_demote_streaming(stream);
                    }
                    return err;
                }
            }
            err = be_launch_pdl(
                stream, dim3((down.N + 15u) >> 4u, dn_y), dim3(256u), 0, enable_pdl,
                k_moe3d_down_coop_mxfp8,
                down, uniq_ptr, n_u_ptr, sc.d_top_ids, sc.d_top_w, sc.d_act, dn_dst,
                top_k, ep_start, eff_ep_end);
        } else if (use_dn_dp4a) {
            if (down.bits == 4u) {
                err = be_launch_pdl(
                    stream, dim3((down.N + 7u) >> 3u, dn_y), dim3(128u), 0, enable_pdl,
                    k_moe3d_down_coop_affine_dp4a<4>,
                    down, uniq_ptr, n_u_ptr, sc.d_top_ids, sc.d_top_w,
                    sc.d_act_q8, sc.d_act_sc, sc.d_act_sum32, dn_dst,
                    top_k, ep_start, eff_ep_end);
            } else if (down.bits == 6u) {
                err = be_launch_pdl(
                    stream, dim3((down.N + 7u) >> 3u, dn_y), dim3(128u), 0, enable_pdl,
                    k_moe3d_down_coop_affine_dp4a<6>,
                    down, uniq_ptr, n_u_ptr, sc.d_top_ids, sc.d_top_w,
                    sc.d_act_q8, sc.d_act_sc, sc.d_act_sum32, dn_dst,
                    top_k, ep_start, eff_ep_end);
            } else {
                err = be_launch_pdl(
                    stream, dim3((down.N + 7u) >> 3u, dn_y), dim3(128u), 0, enable_pdl,
                    k_moe3d_down_coop_affine_dp4a<8>,
                    down, uniq_ptr, n_u_ptr, sc.d_top_ids, sc.d_top_w,
                    sc.d_act_q8, sc.d_act_sc, sc.d_act_sum32, dn_dst,
                    top_k, ep_start, eff_ep_end);
            }
        } else {
            err = be_launch_pdl(
                stream, dim3((down.N + 3u) >> 2u, dn_y), dim3(128u), 0, enable_pdl,
                k_moe3d_down_coop_affine_f32,
                down, uniq_ptr, n_u_ptr, sc.d_top_ids, sc.d_top_w, sc.d_act, dn_dst,
                top_k, ep_start, eff_ep_end);
        }
        if (err != cudaSuccess) return err;
        if (can_coop) {
            err = be_launch_pdl(
                stream, dim3((down.N + 255u) >> 8u, M), dim3(256u), 0, enable_pdl,
                k_moe3d_combine_slots_m16,
                sc.d_down_slots, sc.d_top_ids, sc.d_top_w, d_y_out,
                M, top_k, down.N, ep_start, eff_ep_end, E_loc);
        }
        return err;
    }

    return be_launch_pdl(
        stream, dim3((down.N + 3u) >> 2u, M), dim3(128u), 0, enable_pdl,
        k_moe3d_down_combine_batch,
        down, sc.d_top_ids, sc.d_top_w, sc.d_act, act_rot, d_y_out,
        M, top_k, ep_start, eff_ep_end);
}

/* Zero-Sync 5-Launch GPU-Native Overflow-Free BF16 Grouped 3D MoE TC Prefill (M >= 17, BM=96, BN=64 GU / BN=128 Down, BK=128) */
template <class ActParams>
inline cudaError_t launch_moe3d_prefill_tc(
    const Moe3DProj& gate,
    const Moe3DProj& up,
    const Moe3DProj& down,
    const float* d_x,
    const float* d_router_logits,
    const float* d_router_bias,
    float*       d_y_out,
    Moe3DScratch& sc,
    uint32_t M,
    uint32_t E_global,
    uint32_t top_k,
    Moe3DRouteKind route_kind,
    uint32_t n_group,
    uint32_t topk_group,
    float route_scale,
    Moe3DActKind act_kind,
    ActParams act_params,
    uint32_t ep_start,
    uint32_t ep_end,
    bool pre_routed,
    bool enable_pdl,
    cudaStream_t stream,
    uint32_t* out_launches = nullptr)
{
    if (M == 0u) return cudaSuccess;
    if (top_k == 0u || gate.kind == MOE3D_NONE || up.kind == MOE3D_NONE || down.kind == MOE3D_NONE) {
        return cudaErrorInvalidValue;
    }
    if (gate.N != up.N || gate.K != up.K || down.K != gate.N) {
        return cudaErrorInvalidValue;
    }

    const uint32_t eff_ep_end = (ep_start == 0u && ep_end == 0u) ? gate.E : ep_end;
    const uint32_t E_loc      = (eff_ep_end > ep_start) ? (eff_ep_end - ep_start) : 0u;
    const uint32_t K_in       = gate.K;
    const uint32_t I_loc      = gate.N;
    const uint32_t H_out      = down.N;
    const uint32_t n_mk       = M * top_k;
    const uint32_t max_tiles  = (n_mk / 96u) + ((E_loc < n_mk) ? E_loc : n_mk) + 1u;
    uint32_t launches = 0u;
    cudaError_t err   = cudaSuccess;

    const bool xg_per_slot = (gate.kind == MOE3D_JANGT) && (gate.d_cs != nullptr || (gate.d_ocol != nullptr && gate.O > 0u));
    const bool xu_per_slot = (up.kind   == MOE3D_JANGT) && (up.d_cs   != nullptr || (up.d_ocol   != nullptr && up.O   > 0u));
    const bool same_rot    = (gate.kind == up.kind) && (
        (gate.kind != MOE3D_JANGT) ||
        (up.d_su == gate.d_su && up.d_cs == gate.d_cs && up.d_ocol == gate.d_ocol && up.O == gate.O));
    const bool need_act_rot = (down.kind == MOE3D_JANGT);
    const bool need_gu_f32  = (gate.kind != up.kind);

    moe3d_ensure_prefill_scratch(sc, M, E_loc, top_k, K_in, I_loc,
                                 xg_per_slot, !same_rot, xu_per_slot, need_act_rot, need_gu_f32, H_out);

    __nv_bfloat16* d_xg_bf16      = sc.d_pf_x_bf16_g;
    __nv_bfloat16* d_xu_bf16_buf  = sc.d_pf_x_bf16_u;
    __nv_bfloat16* d_act_bf16     = sc.d_pf_act_bf16;
    __nv_bfloat16* d_act_rot_bf16 = sc.d_pf_act_rot_bf16;

    const bool det_down = (sc.d_pf_down_f32 != nullptr) &&
                          (sc.cap_pf_down >= static_cast<size_t>(n_mk) * H_out) &&
                          (sc.d_pf_pair_to_slot != nullptr);
    if (!det_down) return cudaErrorMemoryAllocation;

    const bool is_capturing = moe3d_stream_is_capturing(stream);
    const auto l2_cfg       = moe3d_l2_slab_config();
    bloodengine::spark::w15b::BeL2SlabPlan l2_plan{};
    bool use_l2_slab_down = false;
    if (down.kind == MOE3D_MXFP8 && moe3d_l2_slab_enabled() && H_out > 0u) {
        const uint32_t slab_rows = det_down ? n_mk : M;
        l2_plan = bloodengine::spark::w15b::be_l2_slab_plan(slab_rows, H_out, l2_cfg);
        const size_t need_floats = static_cast<size_t>(slab_rows) * l2_plan.slab_stride_n;
        if (l2_plan.num_slabs > 0u && need_floats > 0u) {
            use_l2_slab_down = (!is_capturing)
                ? moe3d_ensure_l2_slab(sc, need_floats)
                : (sc.d_l2_slab != nullptr && sc.cap_l2_slab >= need_floats);
        }
    }

    if (!det_down && !use_l2_slab_down) {
        err = cudaMemsetAsync(d_y_out, 0, static_cast<size_t>(M) * H_out * sizeof(float), stream);
        if (err != cudaSuccess) return err;
    }

    /* Launch 1: Batched Exact FP32 Router */
    if (!pre_routed) {
        if (!d_router_logits || E_global == 0u || E_global > 512u || !sc.d_top_ids || !sc.d_top_w) {
            return cudaErrorInvalidValue;
        }
        err = be_launch_pdl(
            stream, dim3(M), dim3(256u), 0, enable_pdl,
            k_moe3d_route_batch,
            d_router_logits, d_router_bias, sc.d_top_ids, sc.d_top_w,
            M, E_global, top_k, static_cast<uint32_t>(route_kind),
            n_group, topk_group, route_scale);
        if (err != cudaSuccess) return err;
        launches++;
    }

    /* Launch 2: split descriptors on device only for all-JANGT Ling layers. */
    const bool mixed = sc.pf_mixed_jangt && E_loc != 0u && gate.kind == MOE3D_JANGT &&
                       up.kind == MOE3D_JANGT && down.kind == MOE3D_JANGT;
    err = be_launch_pdl(
        stream, dim3(1u), dim3(256u), 0, enable_pdl,
        mixed ? k_moe3d_build_tiles_bm96<true> : k_moe3d_build_tiles_bm96<false>,
        sc.d_top_ids, sc.d_top_w,
        sc.d_pf_slot_tok, sc.d_pf_slot_wt, sc.d_pf_slot_le,
        sc.d_pf_tiles, sc.d_pf_counters,
        M, top_k, E_loc, ep_start, eff_ep_end,
        det_down ? sc.d_pf_pair_to_slot : nullptr);
    if (err != cudaSuccess) return err;
    launches++;

    /* Launch 3: Fused Gather + Hadamard (H128/H32) -> Overflow-Free BF16 (+-3.38e38!) */
    {
        const uint32_t nr_g = xg_per_slot ? n_mk : M;
        err = be_launch_pdl(
            stream, dim3((nr_g + 3u) >> 2u), dim3(128u), 0, enable_pdl,
            k_moe3d_gather_all_bf16,
            d_x, sc.d_pf_slot_tok, sc.d_pf_slot_le, sc.d_pf_counters,
            gate.d_su, gate.d_cs, gate.d_ocol, d_xg_bf16, sc.d_pf_x_scale_g,
            M, K_in, gate.O, static_cast<uint32_t>(gate.kind), xg_per_slot ? 1u : 0u);
        if (err != cudaSuccess) return err;
        launches++;
    }
    const __nv_bfloat16* d_xu_bf16 = d_xg_bf16;
    const float*         d_xu_sc   = sc.d_pf_x_scale_g;
    if (!same_rot) {
        const uint32_t nr_u = xu_per_slot ? n_mk : M;
        err = be_launch_pdl(
            stream, dim3((nr_u + 3u) >> 2u), dim3(128u), 0, enable_pdl,
            k_moe3d_gather_all_bf16,
            d_x, sc.d_pf_slot_tok, sc.d_pf_slot_le, sc.d_pf_counters,
            up.d_su, up.d_cs, up.d_ocol, d_xu_bf16_buf, sc.d_pf_x_scale_u,
            M, K_in, up.O, static_cast<uint32_t>(up.kind), xu_per_slot ? 1u : 0u);
        if (err != cudaSuccess) return err;
        d_xu_bf16 = d_xu_bf16_buf;
        d_xu_sc   = sc.d_pf_x_scale_u;
        launches++;
    }

    const uint32_t do_out_h32 = (down.kind == MOE3D_JANGH2 && (I_loc & 31u) == 0u) ? 1u : 0u;
    const dim3 gu_grid((I_loc + 63u) >> 6u, max_tiles);

    // Bound each grid without reading back the device counts. Each large tile
    // needs at least 33 pairs. Each expert has at most one short tail unless
    // the whole piece uses BM32, in which case the pair count bounds the grid.
    auto launch_jangt = [&](dim3 grid, auto large, auto small, auto... args) -> cudaError_t {
        if (mixed) {
            const uint32_t tails = (E_loc < n_mk) ? E_loc : n_mk;
            const auto status = be_launch_pdl(stream, dim3(grid.x, tails), dim3(256u), 0,
                                              enable_pdl, small, args...);
            if (status != cudaSuccess || moe3d_short_only(M, n_mk, E_loc) || n_mk < 33u) return status;
            ++launches;
            if (grid.y > n_mk / 33u) grid.y = n_mk / 33u;
        }
        return be_launch_pdl(stream, grid, dim3(256u), 0, enable_pdl, large, args...);
    };

    /* Launch 4: Grouped Tensor-Core Fused Gate + Up + Act (+ coalesced STG.128 or fused H32 epilogue!) */
    if (gate.kind == up.kind) {
        if (gate.kind == MOE3D_NVFP4) {
            err = be_launch_pdl(
                stream, gu_grid, dim3(256u), 0, enable_pdl,
                k_moe3d_grp_gu_nvfp4_tc<ActParams>,
                gate, up, d_xg_bf16, sc.d_pf_x_scale_g, sc.d_pf_slot_tok, sc.d_pf_tiles, sc.d_pf_counters,
                d_act_bf16, static_cast<uint32_t>(act_kind), act_params, do_out_h32);
        } else if (gate.kind == MOE3D_MXFP8) {
            err = be_launch_pdl(
                stream, gu_grid, dim3(256u), 0, enable_pdl,
                k_moe3d_grp_gu_mxfp8_tc<ActParams>,
                gate, up, d_xg_bf16, sc.d_pf_x_scale_g, sc.d_pf_slot_tok, sc.d_pf_tiles, sc.d_pf_counters,
                d_act_bf16, static_cast<uint32_t>(act_kind), act_params, do_out_h32);
        } else if (gate.kind == MOE3D_JANGH2) {
            err = be_launch_pdl(
                stream, gu_grid, dim3(256u), 0, enable_pdl,
                k_moe3d_grp_gu_jangh2_tc<ActParams>,
                gate, up, d_xg_bf16, sc.d_pf_x_scale_g, sc.d_pf_slot_tok, sc.d_pf_tiles, sc.d_pf_counters,
                d_act_bf16, static_cast<uint32_t>(act_kind), act_params, do_out_h32);
        } else if (gate.kind == MOE3D_JANGT) {
            if (same_rot) {
                err = launch_jangt(gu_grid,
                    k_moe3d_grp_gu_jangt_tc<true, ActParams>, k_moe3d_grp_gu_jangt_tc<true, ActParams, 32>,
                    gate, up, d_xg_bf16, sc.d_pf_x_scale_g, d_xu_bf16, d_xu_sc, d_x,
                    sc.d_pf_slot_tok, sc.d_pf_tiles, sc.d_pf_counters,
                    d_act_bf16, static_cast<uint32_t>(act_kind), act_params, do_out_h32,
                    xg_per_slot ? 1u : 0u, xu_per_slot ? 1u : 0u);
            } else {
                err = launch_jangt(gu_grid,
                    k_moe3d_grp_gu_jangt_tc<false, ActParams>, k_moe3d_grp_gu_jangt_tc<false, ActParams, 32>,
                    gate, up, d_xg_bf16, sc.d_pf_x_scale_g, d_xu_bf16, d_xu_sc, d_x,
                    sc.d_pf_slot_tok, sc.d_pf_tiles, sc.d_pf_counters,
                    d_act_bf16, static_cast<uint32_t>(act_kind), act_params, do_out_h32,
                    xg_per_slot ? 1u : 0u, xu_per_slot ? 1u : 0u);
            }
        } else if (gate.bits == 4u && up.bits == 4u) {
            err = be_launch_pdl(
                stream, gu_grid, dim3(256u), 0, enable_pdl,
                k_moe3d_grp_gu_affine_tc<4, ActParams>,
                gate, up, d_xg_bf16, sc.d_pf_x_scale_g, sc.d_pf_slot_tok, sc.d_pf_tiles, sc.d_pf_counters,
                d_act_bf16, static_cast<uint32_t>(act_kind), act_params, do_out_h32);
        } else {
            err = be_launch_pdl(
                stream, gu_grid, dim3(256u), 0, enable_pdl,
                k_moe3d_grp_gu_affine_tc<0, ActParams>,
                gate, up, d_xg_bf16, sc.d_pf_x_scale_g, sc.d_pf_slot_tok, sc.d_pf_tiles, sc.d_pf_counters,
                d_act_bf16, static_cast<uint32_t>(act_kind), act_params, do_out_h32);
        }
        if (err != cudaSuccess) return err;
        launches++;
    } else {
        auto launch_single_f32 = [&](const Moe3DProj& pr, const __nv_bfloat16* x_b, const float* x_sc, uint32_t per_s, float* out_f) -> cudaError_t {
            if (pr.kind == MOE3D_NVFP4) {
                return be_launch_pdl(stream, gu_grid, dim3(256u), 0, enable_pdl,
                    k_moe3d_grp_single_nvfp4_tc<false>, pr, x_b, x_sc, sc.d_pf_slot_tok, sc.d_pf_slot_wt,
                    sc.d_pf_tiles, sc.d_pf_counters, out_f, per_s);
            } else if (pr.kind == MOE3D_MXFP8) {
                return be_launch_pdl(stream, gu_grid, dim3(256u), 0, enable_pdl,
                    k_moe3d_grp_single_mxfp8_tc<false>, pr, x_b, x_sc, sc.d_pf_slot_tok, sc.d_pf_slot_wt,
                    sc.d_pf_tiles, sc.d_pf_counters, out_f, per_s, 0u, pr.N, pr.N);
            } else if (pr.kind == MOE3D_JANGH2) {
                return be_launch_pdl(stream, gu_grid, dim3(256u), 0, enable_pdl,
                    k_moe3d_grp_single_jangh2_tc<false>, pr, x_b, x_sc, sc.d_pf_slot_tok, sc.d_pf_slot_wt,
                    sc.d_pf_tiles, sc.d_pf_counters, out_f, per_s);
            } else if (pr.kind == MOE3D_JANGT) {
                return be_launch_pdl(stream, gu_grid, dim3(256u), 0, enable_pdl,
                    k_moe3d_grp_single_jangt_tc<false>, pr, x_b, x_sc, d_x, sc.d_pf_slot_tok, sc.d_pf_slot_wt,
                    sc.d_pf_tiles, sc.d_pf_counters, out_f, per_s);
            } else if (pr.bits == 4u) {
                return be_launch_pdl(stream, gu_grid, dim3(256u), 0, enable_pdl,
                    k_moe3d_grp_single_affine_tc<false, 4>, pr, x_b, x_sc, sc.d_pf_slot_tok, sc.d_pf_slot_wt,
                    sc.d_pf_tiles, sc.d_pf_counters, out_f, per_s);
            }
            return be_launch_pdl(stream, gu_grid, dim3(256u), 0, enable_pdl,
                k_moe3d_grp_single_affine_tc<false, 0>, pr, x_b, x_sc, sc.d_pf_slot_tok, sc.d_pf_slot_wt,
                sc.d_pf_tiles, sc.d_pf_counters, out_f, per_s);
        };
        err = launch_single_f32(gate, d_xg_bf16, sc.d_pf_x_scale_g, xg_per_slot ? 1u : 0u, sc.d_pf_gate_f32);
        if (err != cudaSuccess) return err;
        err = launch_single_f32(up, d_xu_bf16, d_xu_sc, xu_per_slot ? 1u : 0u, sc.d_pf_up_f32);
        if (err != cudaSuccess) return err;
        err = be_launch_pdl(
            stream, dim3((n_mk + 3u) >> 2u, (I_loc + 31u) >> 5u), dim3(128u), 0, enable_pdl,
            k_moe3d_combine_act_to_bf16<ActParams>,
            sc.d_pf_gate_f32, sc.d_pf_up_f32, sc.d_pf_counters, d_act_bf16,
            I_loc, static_cast<uint32_t>(act_kind), act_params, do_out_h32);
        if (err != cudaSuccess) return err;
        launches += 3u;
    }

    /* Optional Launch 4b: Down BOS-safe H128 rotation ONLY when down.kind == MOE3D_JANGT */
    const __nv_bfloat16* d_down_in_bf16 = d_act_bf16;
    const float*         d_down_in_sc   = nullptr;
    if (down.kind == MOE3D_JANGT) {
        err = be_launch_pdl(
            stream, dim3((n_mk + 3u) >> 2u), dim3(128u), 0, enable_pdl,
            k_moe3d_rot128_bf16_slots,
            d_act_bf16, sc.d_pf_slot_le, sc.d_pf_counters,
            down.d_su, down.d_cs, down.d_ocol, d_act_rot_bf16, sc.d_pf_act_scale, I_loc, down.O);
        if (err != cudaSuccess) return err;
        d_down_in_bf16 = d_act_rot_bf16;
        d_down_in_sc   = sc.d_pf_act_scale;
        launches++;
    }

    /* Launch 5: Grouped Tensor-Core Down Projection (BN=128 fast / BN=64 generic affine)
     * When det_down=true (all M<=512 chunks), writes coalesced non-atomic weighted slots + Launch 6 exact combine -> 0-ULP deterministic! */
    const dim3 dn_grid128((H_out + 127u) >> 7u, max_tiles);
    const dim3 dn_grid64 ((H_out +  63u) >> 6u, max_tiles);
    float* const   down_dst  = det_down ? sc.d_pf_down_f32 : d_y_out;
    const uint32_t down_mode = det_down ? 2u : 1u;
    if (down.kind == MOE3D_NVFP4) {
        err = be_launch_pdl(
            stream, dn_grid128, dim3(256u), 0, enable_pdl,
            k_moe3d_grp_single_nvfp4_tc<true>,
            down, d_down_in_bf16, d_down_in_sc, sc.d_pf_slot_tok, sc.d_pf_slot_wt,
            sc.d_pf_tiles, sc.d_pf_counters, down_dst, down_mode);
    } else if (down.kind == MOE3D_MXFP8) {
        if (use_l2_slab_down) {
            if (!is_capturing) {
                (void)bloodengine::spark::w15b::be_l2_slab_enable_persisting(
                    stream, sc.d_l2_slab, l2_plan.slab_bytes, l2_cfg);
            }
            if (!det_down) {
                err = cudaMemsetAsync(sc.d_l2_slab, 0, l2_plan.slab_bytes, stream);
                if (err != cudaSuccess) {
                    if (!is_capturing && l2_cfg.demote_after_op) {
                        (void)bloodengine::spark::w15b::be_l2_slab_demote_streaming(stream);
                    }
                    return err;
                }
            }
            for (uint32_t s = 0u; s < l2_plan.num_slabs; ++s) {
                const auto sl = l2_plan.slice(s);
                if (sl.n_len == 0u) continue;
                const dim3 slab_grid((sl.n_len + 127u) >> 7u, max_tiles);
                err = be_launch_pdl(
                    stream, slab_grid, dim3(256u), 0, enable_pdl,
                    k_moe3d_grp_single_mxfp8_tc<true>,
                    down, d_down_in_bf16, d_down_in_sc, sc.d_pf_slot_tok, sc.d_pf_slot_wt,
                    sc.d_pf_tiles, sc.d_pf_counters, sc.d_l2_slab, down_mode,
                    sl.n_start, sl.n_len, l2_plan.slab_stride_n);
                if (err != cudaSuccess) break;
                launches++;
                if (det_down) {
                    err = be_launch_pdl(
                        stream, dim3((sl.n_len + 255u) >> 8u, M), dim3(256u), 0, enable_pdl,
                        k_moe3d_pf_combine_det_nslab,
                        sc.d_l2_slab, sc.d_pf_pair_to_slot, d_y_out, M, top_k, H_out,
                        sl.n_start, sl.n_len, l2_plan.slab_stride_n);
                    if (err != cudaSuccess) break;
                    launches++;
                } else {
                    if (s + 1u == l2_plan.num_slabs && !is_capturing) {
                        (void)bloodengine::spark::w15b::be_l2_slab_set_streaming_window(
                            stream, sc.d_l2_slab, l2_plan.slab_bytes);
                    }
                    err = bloodengine::spark::w15b::be_launch_l2_slab_down_accum_flush(
                        sc.d_l2_slab, d_y_out, M, H_out,
                        sl.n_start, sl.n_len, l2_plan.slab_stride_n,
                        /*zero_slab=*/(s + 1u < l2_plan.num_slabs),
                        stream, enable_pdl);
                    if (err != cudaSuccess) break;
                    launches++;
                }
            }
            if (!is_capturing && l2_cfg.demote_after_op) {
                (void)bloodengine::spark::w15b::be_l2_slab_demote_streaming(stream);
            }
            if (err != cudaSuccess) return err;
            if (out_launches) *out_launches = launches;
            return cudaSuccess;
        }
        err = be_launch_pdl(
            stream, dn_grid128, dim3(256u), 0, enable_pdl,
            k_moe3d_grp_single_mxfp8_tc<true>,
            down, d_down_in_bf16, d_down_in_sc, sc.d_pf_slot_tok, sc.d_pf_slot_wt,
            sc.d_pf_tiles, sc.d_pf_counters, down_dst, down_mode,
            0u, down.N, down.N);
    } else if (down.kind == MOE3D_JANGH2) {
        err = be_launch_pdl(
            stream, dn_grid128, dim3(256u), 0, enable_pdl,
            k_moe3d_grp_single_jangh2_tc<true>,
            down, d_down_in_bf16, d_down_in_sc, sc.d_pf_slot_tok, sc.d_pf_slot_wt,
            sc.d_pf_tiles, sc.d_pf_counters, down_dst, down_mode);
    } else if (down.kind == MOE3D_JANGT) {
        err = launch_jangt(dn_grid128,
            k_moe3d_grp_single_jangt_tc<true>, k_moe3d_grp_single_jangt_tc<true, 32>,
            down, d_down_in_bf16, d_down_in_sc, d_act_bf16, sc.d_pf_slot_tok, sc.d_pf_slot_wt,
            sc.d_pf_tiles, sc.d_pf_counters, down_dst, down_mode);
    } else if (down.bits == 4u) {
        err = be_launch_pdl(
            stream, dn_grid128, dim3(256u), 0, enable_pdl,
            k_moe3d_grp_single_affine_tc<true, 4>,
            down, d_down_in_bf16, d_down_in_sc, sc.d_pf_slot_tok, sc.d_pf_slot_wt,
            sc.d_pf_tiles, sc.d_pf_counters, down_dst, down_mode);
    } else {
        err = be_launch_pdl(
            stream, dn_grid64, dim3(256u), 0, enable_pdl,
            k_moe3d_grp_single_affine_tc<true, 0>,
            down, d_down_in_bf16, d_down_in_sc, sc.d_pf_slot_tok, sc.d_pf_slot_wt,
            sc.d_pf_tiles, sc.d_pf_counters, down_dst, down_mode);
    }
    if (err != cudaSuccess) return err;
    launches++;
    if (det_down) {
        err = be_launch_pdl(
            stream, dim3((H_out + 255u) >> 8u, M), dim3(256u), 0, enable_pdl,
            k_moe3d_pf_combine_det,
            sc.d_pf_down_f32, sc.d_pf_pair_to_slot, d_y_out, M, top_k, H_out);
        if (err != cudaSuccess) return err;
        launches++;
    }
    if (out_launches) *out_launches = launches;
    return cudaSuccess;
}

inline cudaError_t launch_moe3d_dequant_expert_bf16(
    const Moe3DProj& proj,
    uint32_t local_e,
    __nv_bfloat16* d_out_bf16,
    bool enable_pdl,
    cudaStream_t stream)
{
    if (proj.kind == MOE3D_NONE || proj.N == 0u || proj.K == 0u || local_e >= proj.E || !d_out_bf16) {
        return cudaErrorInvalidValue;
    }
    const uint32_t n_blk128 = (proj.K + 127u) >> 7u;
    const size_t   tot_w    = static_cast<size_t>(proj.N) * n_blk128;
    const uint32_t grid_x   = static_cast<uint32_t>((tot_w + 3ULL) >> 2u);
    return be_launch_pdl(
        stream, dim3(grid_x), dim3(128u), 0, enable_pdl,
        k_moe3d_dequant_expert_to_bf16, proj, local_e, d_out_bf16);
}

inline cudaError_t launch_moe3d_dequant_expert_fp8(
    const Moe3DProj& proj,
    uint32_t local_e,
    uint8_t* d_out_fp8,
    float*   d_out_row_scale,
    bool enable_pdl,
    cudaStream_t stream)
{
    if (proj.kind == MOE3D_NONE || proj.N == 0u || proj.K == 0u || local_e >= proj.E ||
        !d_out_fp8 || !d_out_row_scale)
    {
        return cudaErrorInvalidValue;
    }
    return be_launch_pdl(
        stream, dim3((proj.N + 3u) >> 2u), dim3(128u), 0, enable_pdl,
        k_moe3d_dequant_expert_to_fp8_rowscale, proj, local_e, d_out_fp8, d_out_row_scale);
}

} // namespace bloodengine::spark::moe3d

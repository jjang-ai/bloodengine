/*
 * spark_frontier_hy41.cuh — Complete Hy4.1-Flash (`hy_v4_flash`) Runtime for NVIDIA DGX Spark
 *                           (1x / 2x / 4x Switchless ConnectX-7 RoCEv2 Ring, sm_121a).
 *
 * Included directly inside `spark_engine.cu` after `spark_frontier_common.cuh`.
 *
 * Architecture & Format Coverage (L=42, D=3072, V=120832, eps=1e-5f):
 *   - All Quantized & Dense Checkpoint Formats:
 *       1. `JANGH2`  (fused 3D `experts.{gate_up_proj,down_proj}.{tq2_packed,tq2_scales}`,
 *                     Affine `routed_expert_{down,up}_proj` & MLA/DFly2.1 weights)
 *       2. `JANG_4M` (fused 3D `experts.{gate_up_proj,down_proj}.{weight,scales,biases}`)
 *       3. `NVFP4`   (per-expert `experts.{0..511}.{gate_proj,up_proj,down_proj}.
 *                     {weight_packed,weight_scale,weight_global_scale}` packed into `MOE3D_NVFP4`)
 *       4. Plus `JANGT` / per-expert Affine / `BF16` / `FP8` fallback codecs
 *   - 4-Stream Super-iHC (`k_hy41_ihc_super_fused` across consecutive sublayers, broken right
 *     before Engram layers `{1, 11, 21, 31}`, and `k_hy41_ihc_super_fused_head` at L41)
 *   - Absorbed Gated Sandwich MLA (`TP=1/2/4` head-sharded):
 *       * `12 DSA` layers `{0,1,5,9,13,17,21,25,29,33,37,41}` (`32H`, `theta=1e7`, Compressed
 *         4:1 Indexer + Top-2048 sparse selection for `pos >= 2048`)
 *       * `30 SWA-512` layers (`64H`, `theta=1e4`, compact ring latent cache `<= 12 MiB` FP8)
 *       * Load-time GPU dequant + split/transpose of `kv_b_proj` -> dense BF16 `W_UK [H_loc,512,192]`
 *         and `W_UV [H_loc,256,512]`
 *   - L0 Dense `13824` (`post_fc2_norm`) & L1..41 `512E Top-16 LatentMoE` (`routed_expert_down_proj`,
 *     TP-sharded `inter_loc = 1536/ws` 3D experts with clamped SwiGLU 10.0, `routed_expert_up_proj`,
 *     `shared_experts`, fused ONE single `frontier_allreduce_f32 [M, 3072]`, `combine_output_norm`)
 *   - Real `119 GiB` NVMe O_DIRECT / VRAM `Engram` (`L = 1, 11, 21, 31`: `engram_L*.bin` from
 *     `opts.engram_dir`, `<mpath>/../hy41_engram`, `<mpath>/engram`, or embedded safetensors)
 *   - Native Inline Zero-KV `DFly2.1` Drafter (`model.dfly_layers.*`, 5 MLA+MLP layers reusing
 *     target DSA KV/topk `{25,29,33,37,41}` + `mtp_fusion` `fuse012` + `logit_correction` +
 *     `confidence_head`, 0-ULP greedy parity)
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include "spark_hy41.cuh"
#include "spark_frontier_common.cuh"
#include "spark_strata_pager.cuh"
#include "spark_weight_pool.cuh"
#include <atomic>
#include <fcntl.h>
#include <thread>
#include <unistd.h>
#include <unordered_set>

namespace bloodengine::spark::hy41_rt {

struct Hy41PendingStrataLayer {
    uint32_t backbone_layer = 0u;
    uint32_t strata_layer   = 0u;
    bloodengine::spark::hy41::Hy41StrataSlotLayout layout{};
    std::vector<BeStrataExpertDesc> descs;
};

/* Probe a Hy4.1 NVFP4 per-expert LatentMoE layer's safetensors extents for direct O_DIRECT / io_uring
 * Strata NVMe offloading (0 B VRAM slab allocated during load; 0 overhead when VRAM-resident!). */
static inline bool hy41_strata_probe_nvfp4_layer_experts(
    const TensorStore& ts,
    const std::string& ep_base,
    uint32_t num_experts,
    uint32_t inter_loc,
    uint32_t strata_layer_idx,
    std::unordered_map<std::string, uint32_t>& shard_map,
    std::vector<std::string>& shard_paths,
    bloodengine::spark::hy41::Hy41StrataSlotLayout& out_layout,
    std::vector<BeStrataExpertDesc>& out_descs)
{
    using namespace bloodengine::spark::hy41;
    out_layout = Hy41StrataSlotLayout{};
    out_descs.clear();
    if (num_experts == 0u || (inter_loc != 384u && inter_loc != 768u && inter_loc != 1536u)) return false;

    auto get_file_idx = [&](const std::string& path) -> uint32_t {
        auto it = shard_map.find(path);
        if (it != shard_map.end()) return it->second;
        const uint32_t idx = static_cast<uint32_t>(shard_paths.size());
        shard_paths.push_back(path);
        shard_map.emplace(path, idx);
        return idx;
    };

    out_descs.resize(num_experts);
    for (uint32_t ei = 0u; ei < num_experts; ++ei) {
        const std::string ep = ep_base + "." + std::to_string(ei);
        const TensorEntry* gw  = ts.get(ep + ".gate_proj.weight_packed");
        const TensorEntry* gs  = ts.get(ep + ".gate_proj.weight_scale");
        const TensorEntry* gs2 = ts.get(ep + ".gate_proj.weight_global_scale");
        const TensorEntry* uw  = ts.get(ep + ".up_proj.weight_packed");
        const TensorEntry* us  = ts.get(ep + ".up_proj.weight_scale");
        const TensorEntry* us2 = ts.get(ep + ".up_proj.weight_global_scale");
        const TensorEntry* dw  = ts.get(ep + ".down_proj.weight_packed");
        const TensorEntry* ds  = ts.get(ep + ".down_proj.weight_scale");
        const TensorEntry* ds2 = ts.get(ep + ".down_proj.weight_global_scale");
        if (!gw || !gs || !uw || !us || !dw || !ds) return false;
        if ((gs2 && (gs2->dtype != "F32" || gs2->byte_len != 4ULL)) ||
            (us2 && (us2->dtype != "F32" || us2->byte_len != 4ULL)) ||
            (ds2 && (ds2->dtype != "F32" || ds2->byte_len != 4ULL))) {
            return false;
        }
        BeStrataExpertDesc& d = out_descs[ei];
        d.layer_idx  = strata_layer_idx;
        d.expert_idx = ei;
        d.codec      = BeStrataCodec::NVFP4;
        d.flags      = BE_STRATA_FLAG_MULTI_TENSOR;
        uint32_t ogw = 0u, ogs = 0u, ogs2 = kHy41StrataNoOffset;
        uint32_t ouw = 0u, ous = 0u, ous2 = kHy41StrataNoOffset;
        uint32_t odw = 0u, ods = 0u, ods2 = kHy41StrataNoOffset;
        auto push_te = [&](const TensorEntry* te, BeStrataTensorRole role, uint32_t& off_out) -> bool {
            const uint32_t off = be_strata_align_up_u32(d.total_bytes, 16u);
            if (!d.add_extent(get_file_idx(te->file), te->data_off, te->byte_len, role, BeStrataCodec::NVFP4, 4u, 16u)) {
                return false;
            }
            off_out = off;
            return true;
        };
        if (!push_te(gw, BeStrataTensorRole::GATE_WEIGHT, ogw) ||
            !push_te(gs, BeStrataTensorRole::GATE_SCALES, ogs) ||
            (gs2 && !push_te(gs2, BeStrataTensorRole::SCALE2, ogs2)) ||
            !push_te(uw, BeStrataTensorRole::UP_WEIGHT,   ouw) ||
            !push_te(us, BeStrataTensorRole::UP_SCALES,   ous) ||
            (us2 && !push_te(us2, BeStrataTensorRole::SCALE2, ous2)) ||
            !push_te(dw, BeStrataTensorRole::DOWN_WEIGHT, odw) ||
            !push_te(ds, BeStrataTensorRole::DOWN_SCALES, ods) ||
            (ds2 && !push_te(ds2, BeStrataTensorRole::SCALE2, ods2))) {
            return false;
        }
        if (ei == 0u) {
            out_layout.inter_loc = inter_loc;
            out_layout.off_gw  = ogw; out_layout.off_gs  = ogs; out_layout.off_gs2 = ogs2;
            out_layout.off_uw  = ouw; out_layout.off_us  = ous; out_layout.off_us2 = ous2;
            out_layout.off_dw  = odw; out_layout.off_ds  = ods; out_layout.off_ds2 = ods2;
            out_layout.inv_gs2 = true;
        }
    }
    return true;
}

/* Wave 23 switchless RoCE relay-free / 3x triangle ring toggle (default ON; BE_ROCE_RELAYFREE=0 disables) */
static inline bool hy41_roce_relayfree_enabled() {
    static const bool enabled = []() {
        const char* env = std::getenv("BE_ROCE_RELAYFREE");
        return !(env && env[0] == '0');
    }();
    return enabled;
}

/* Exact balanced block-aligned TP=1/2/3/4 partitioning:
 *   - DSA 32H (head_align=2 on TP>1): TP=3 -> {12, 10, 10} (q_b_proj N={2304,1920,1920} 100% 128-aligned!), TP=4 -> {8, 8, 8, 8}
 *   - SWA 64H (head_align=2 on TP>1): TP=3 -> {22, 22, 20}, TP=4 -> {16, 16, 16, 16}
 *   - DFly 32H (head_align=2 on TP>1): TP=3 -> {12, 10, 10}
 *   - inter 13824/1536/9216 (align=128): exact 128-aligned across TP=1/2/3/4! */
static inline uint32_t hy41_head_tp_align(uint32_t h_full, uint32_t tp_ws) noexcept {
    return ((h_full & 1u) == 0u && tp_ws > 1u && (h_full / 2u) >= tp_ws) ? 2u : 1u;
}

static inline bool hy41_tp_partition(
    uint32_t total, uint32_t align, uint32_t rank, uint32_t ws,
    uint32_t& out_start, uint32_t& out_count)
{
    if (align == 0u || ws == 0u || rank >= ws || (total % align) != 0u) return false;
    const uint32_t n_blks    = total / align;
    const uint32_t base      = n_blks / ws;
    const uint32_t rem       = n_blks % ws;
    const uint32_t my_blks   = base + ((rank < rem) ? 1u : 0u);
    const uint32_t blk_start = rank * base + ((rank < rem) ? rank : rem);
    out_start = blk_start * align;
    out_count = my_blks * align;
    return out_count > 0u;
}

/* Uneven-safe Block-16 cyclic local row count (e.g. V=120832 on TP=3 -> {40288, 40272, 40272}) */
static inline uint32_t hy41_b16_local_rows(uint32_t full_rows, uint32_t tp_rank, uint32_t tp_ws) {
    if (tp_ws <= 1u || (full_rows & 15u) != 0u) return full_rows;
    const uint32_t n_blks  = full_rows >> 4u;
    const uint32_t my_blks = (n_blks > tp_rank) ? (((n_blks - 1u - tp_rank) / tp_ws) + 1u) : 0u;
    return my_blks << 4u;
}

/* Zero-spill PDL row gather for GPU-native MOE3D_EXL3 grouped prefill */
__global__ __launch_bounds__(256, 4) void k_hy41_gather_rows_f32(
    const float*   __restrict__ src,
    const int32_t* __restrict__ tok_ids,
    float*         __restrict__ dst,
    uint32_t n_rows, uint32_t cols)
{
    BE_PDL_ENTRY();
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (r < n_rows && c < cols) {
        const uint32_t tok = static_cast<uint32_t>(__ldg(&tok_ids[r]));
        dst[static_cast<size_t>(r) * cols + c] = __ldg(&src[static_cast<size_t>(tok) * cols + c]);
    }
    BE_PDL_TAIL();
}

/* Zero-spill PDL deterministic weighted scatter-add for a single active expert (distinct tok_ids -> 0 atomics!) */
__global__ __launch_bounds__(256, 4) void k_hy41_scatter_add_weighted_f32(
    const float*   __restrict__ src,
    const int32_t* __restrict__ tok_ids,
    const float*   __restrict__ wts,
    float*         __restrict__ dst,
    uint32_t n_rows, uint32_t cols)
{
    BE_PDL_ENTRY();
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (r < n_rows && c < cols) {
        const uint32_t tok = static_cast<uint32_t>(__ldg(&tok_ids[r]));
        const float    w   = __ldg(&wts[r]);
        const float    v   = __ldg(&src[static_cast<size_t>(r) * cols + c]);
        const size_t   idx = static_cast<size_t>(tok) * cols + c;
        dst[idx] = fmaf(w, v, dst[idx]);
    }
    BE_PDL_TAIL();
}

/* Zero-spill F16 -> BF16 converter for load-time `kv_b_proj` / indexer materialization */
__global__ __launch_bounds__(256, 4) void k_hy41_f16_to_bf16(
    const __half* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    size_t n)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16_rn(__half2float(src[i]));
}

/* Split & transpose local rank's dense BF16 `kv_b_proj [H_loc * 448, 512]` into:
 *   - `w_uk [H_loc, 512, 192]`: `W_UK[h, r, d]  = kv_b[h * 448 + d, r]`
 *   - `w_uv [H_loc, 256, 512]`: `W_UV[h, dv, r] = kv_b[h * 448 + 192 + dv, r]` */
__global__ __launch_bounds__(256, 4) void k_hy41_split_kv_b_to_uk_uv(
    const __nv_bfloat16* __restrict__ kv_b, /* [H_loc * 448, 512] */
    __nv_bfloat16*       __restrict__ w_uk, /* [H_loc, 512, 192] */
    __nv_bfloat16*       __restrict__ w_uv, /* [H_loc, 256, 512] */
    uint32_t H_loc)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(H_loc) * 448ULL * 512ULL;
    if (idx >= tot) return;
    const uint32_t r   = static_cast<uint32_t>(idx & 511ULL);
    const size_t   hr  = idx >> 9u;
    const uint32_t h   = static_cast<uint32_t>(hr / 448ULL);
    const uint32_t row = static_cast<uint32_t>(hr - static_cast<size_t>(h) * 448ULL);
    const __nv_bfloat16 v = kv_b[idx];
    if (row < 192u) {
        w_uk[(static_cast<size_t>(h) * 512ULL + r) * 192ULL + row] = v;
    } else {
        w_uv[(static_cast<size_t>(h) * 256ULL + (row - 192u)) * 512ULL + r] = v;
    }
}

/* Extract untransposed K-nope `W_UK_T [H_loc * 192, 512]` from `kv_b [H_loc * 448, 512]` for SWA Unabsorbed TC Prefill */
__global__ __launch_bounds__(256, 4) void k_hy41_extract_kv_b_knope(
    const __nv_bfloat16* __restrict__ kv_b,
    __nv_bfloat16*       __restrict__ w_uk_t,
    uint32_t H_loc)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(H_loc) * 192ULL * 512ULL;
    if (idx >= tot) return;
    const uint32_t r   = static_cast<uint32_t>(idx & 511ULL);
    const size_t   hr  = idx >> 9u;
    const uint32_t h   = static_cast<uint32_t>(hr / 192ULL);
    const uint32_t row = static_cast<uint32_t>(hr - static_cast<size_t>(h) * 192ULL);
    w_uk_t[idx] = kv_b[(static_cast<size_t>(h) * 448ULL + row) * 512ULL + r];
}

/* Scatter `[M, D]` into stream `c` (`0..3`) of `[M, 4, D]` (used for multi-row Engram keys) */
__global__ __launch_bounds__(256, 4) void k_hy41_scatter_stream_c(
    const float* __restrict__ src,         /* [M, D] */
    float*       __restrict__ dst_4stream, /* [M, 4, D] */
    uint32_t M, uint32_t D, uint32_t c)
{
    const uint32_t m = blockIdx.y;
    if (m >= M) return;
    if ((D & 3u) == 0u) {
        const uint32_t d4   = blockIdx.x * blockDim.x + threadIdx.x;
        const uint32_t dim4 = D >> 2u;
        if (d4 < dim4) {
            const float4 v = reinterpret_cast<const float4*>(src)[static_cast<size_t>(m) * dim4 + d4];
            reinterpret_cast<float4*>(dst_4stream)[(static_cast<size_t>(m) * 4u + c) * dim4 + d4] = v;
        }
    } else {
        const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
        if (d < D) {
            dst_4stream[(static_cast<size_t>(m) * 4u + c) * D + d] = src[static_cast<size_t>(m) * D + d];
        }
    }
}

/* Numerically stable in-place SiLU for 2-layer DFly2.1 `logit_correction` MLP */
__global__ __launch_bounds__(256, 4) void k_hy41_silu_inplace(float* __restrict__ x, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = x[i];
        float sig;
        if (v >= 0.0f) {
            sig = 1.0f / (1.0f + expf(-v));
        } else {
            const float e = expf(v);
            sig = e / (1.0f + e);
        }
        x[i] = v * sig;
    }
}

static __device__ __forceinline__ float hy41rt_warp_sum(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
    return v;
}

static __device__ __forceinline__ float hy41rt_warp_max(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, m));
    return v;
}

static __device__ __forceinline__ float hy41rt_sigmoid(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + expf(-x));
    const float e = expf(x);
    return e / (1.0f + e);
}

static __device__ __forceinline__ void hy41rt_quant_blk32_store(
    float v, int8_t* dst_i8, float* dst_sc, int32_t* dst_sum,
    uint32_t k, uint32_t kb, uint32_t lane)
{
    const float am  = hy41rt_warp_max(fabsf(v));
    const float sc  = (am > 1e-8f) ? (am * (1.0f / 127.0f)) : 0.0f;
    const float isc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    const int   q   = (sc > 0.0f) ? max(-127, min(127, __float2int_rn(v * isc))) : 0;
    dst_i8[k] = static_cast<int8_t>(q);
    int s = q;
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, m);
    if (lane == 0u) {
        dst_sc[kb]  = sc;
        dst_sum[kb] = s;
    }
}

/* Strict Single-Exit PDL Fused RMSNorm + INT8-g32 Quantize+Sum (exact match to k_eng_rmsnorm_rows + k_hy41_quant_x_f32_to_i8_sum!). */
__global__ __launch_bounds__(256, 4) void k_hy41rt_rmsnorm_quant_i8_sum_pdl(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float*       __restrict__ y_out, /* nullable [M, K] */
    int8_t*      __restrict__ x_i8,  /* [M, K] */
    float*       __restrict__ x_sc,  /* [M, K/32] */
    int32_t*     __restrict__ x_sum, /* [M, K/32] */
    uint32_t M, uint32_t K, float eps)
{
    BE_PDL_ENTRY();
    __shared__ float sm[8];
    const uint32_t row = blockIdx.x;
    if (row < M && K > 0u) {
        const uint32_t tid  = threadIdx.x;
        const uint32_t warp = tid >> 5u;
        const uint32_t lane = tid & 31u;
        const float* xr = x + static_cast<size_t>(row) * K;
        float* yr = y_out ? (y_out + static_cast<size_t>(row) * K) : nullptr;
        float ss = 0.0f;
        for (uint32_t i = tid; i < K; i += 256u) {
            const float v = xr[i];
            ss = fmaf(v, v, ss);
        }
        ss = hy41rt_warp_sum(ss);
        if (lane == 0u) sm[warp] = ss;
        __syncthreads();
        if (warp == 0u) {
            const float t = hy41rt_warp_sum((lane < 8u) ? sm[lane] : 0.0f);
            if (lane == 0u) sm[0] = rsqrtf(t / static_cast<float>(K) + eps);
        }
        __syncthreads();
        const float inv = sm[0];
        const uint32_t k_blk = K >> 5u;
        int8_t*  dxi = x_i8  + static_cast<size_t>(row) * K;
        float*   dxs = x_sc  + static_cast<size_t>(row) * k_blk;
        int32_t* dxu = x_sum + static_cast<size_t>(row) * k_blk;
        for (uint32_t kb = warp; kb < k_blk; kb += 8u) {
            const uint32_t k = (kb << 5u) + lane;
            const float wi = w ? __ldg(&w[k]) : 1.0f;
            const float v  = xr[k] * inv * wi;
            if (yr != nullptr) yr[k] = v;
            hy41rt_quant_blk32_store(v, dxi, dxs, dxu, k, kb, lane);
        }
    }
    BE_PDL_TAIL();
}

/* Strict Single-Exit PDL 4-in-1 DFly2.1 Sublayer Transition:
 *   Optional post_norm(branch, post_w) + Residual Add (h += branch) + Next RMSNorm(h, next_w) ->
 *   Optional FP32 y_out + Optional INT8-g32 Quantize+Sum! Collapses 4 launches -> 1 launch! */
__global__ __launch_bounds__(256, 4) void k_hy41rt_res_rmsnorm_quant_i8_sum_pdl(
    float*       __restrict__ h_io,    /* [M, D] updated in-place */
    const float* __restrict__ branch,  /* [M, D] */
    const float* __restrict__ post_w,  /* nullable [D] post_proj_norm or post_mlp_norm */
    const float* __restrict__ next_w,  /* nullable [D] next sublayer RMSNorm weight */
    float*       __restrict__ y_out,   /* nullable [M, D] FP32 normalized output */
    int8_t*      __restrict__ x_i8,    /* nullable [M, D] INT8-g32 output */
    float*       __restrict__ x_sc,    /* nullable [M, D/32] */
    int32_t*     __restrict__ x_sum,   /* nullable [M, D/32] */
    uint32_t M, uint32_t D, float eps)
{
    BE_PDL_ENTRY();
    __shared__ float sm[8];
    const uint32_t row = blockIdx.x;
    if (row < M && D > 0u) {
        const uint32_t tid  = threadIdx.x;
        const uint32_t warp = tid >> 5u;
        const uint32_t lane = tid & 31u;
        float*       hr = h_io   + static_cast<size_t>(row) * D;
        const float* br = branch + static_cast<size_t>(row) * D;

        float inv_post = 1.0f;
        if (post_w != nullptr) {
            float ss_p = 0.0f;
            for (uint32_t i = tid; i < D; i += 256u) {
                const float b = br[i];
                ss_p = fmaf(b, b, ss_p);
            }
            ss_p = hy41rt_warp_sum(ss_p);
            if (lane == 0u) sm[warp] = ss_p;
            __syncthreads();
            if (warp == 0u) {
                const float t = hy41rt_warp_sum((lane < 8u) ? sm[lane] : 0.0f);
                if (lane == 0u) sm[0] = rsqrtf(t / static_cast<float>(D) + eps);
            }
            __syncthreads();
            inv_post = sm[0];
            __syncthreads();
        }

        float ss_h = 0.0f;
        if (post_w != nullptr) {
            for (uint32_t i = tid; i < D; i += 256u) {
                const float bn = br[i] * inv_post * __ldg(&post_w[i]);
                const float hv = hr[i] + bn;
                hr[i] = hv;
                if (next_w != nullptr) ss_h = fmaf(hv, hv, ss_h);
            }
        } else {
            for (uint32_t i = tid; i < D; i += 256u) {
                const float hv = hr[i] + br[i];
                hr[i] = hv;
                if (next_w != nullptr) ss_h = fmaf(hv, hv, ss_h);
            }
        }

        if (next_w != nullptr) {
            ss_h = hy41rt_warp_sum(ss_h);
            if (lane == 0u) sm[warp] = ss_h;
            __syncthreads();
            if (warp == 0u) {
                const float t = hy41rt_warp_sum((lane < 8u) ? sm[lane] : 0.0f);
                if (lane == 0u) sm[0] = rsqrtf(t / static_cast<float>(D) + eps);
            }
            __syncthreads();
            const float inv_n = sm[0];
            float* yr = y_out ? (y_out + static_cast<size_t>(row) * D) : nullptr;
            if (x_i8 != nullptr && x_sc != nullptr && x_sum != nullptr) {
                const uint32_t k_blk = D >> 5u;
                int8_t*  dxi = x_i8  + static_cast<size_t>(row) * D;
                float*   dxs = x_sc  + static_cast<size_t>(row) * k_blk;
                int32_t* dxu = x_sum + static_cast<size_t>(row) * k_blk;
                for (uint32_t kb = warp; kb < k_blk; kb += 8u) {
                    const uint32_t k = (kb << 5u) + lane;
                    const float v = hr[k] * inv_n * __ldg(&next_w[k]);
                    if (yr != nullptr) yr[k] = v;
                    hy41rt_quant_blk32_store(v, dxi, dxs, dxu, k, kb, lane);
                }
            } else if (yr != nullptr) {
                for (uint32_t i = tid; i < D; i += 256u) {
                    yr[i] = hr[i] * inv_n * __ldg(&next_w[i]);
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Strict Single-Exit PDL Fused Interleaved SwiGLU + INT8-g32 Quantize+Sum (eliminates 5 launches + DRAM roundtrip!) */
__global__ __launch_bounds__(256, 4) void k_hy41rt_swiglu_interleaved_quant_i8_sum_pdl(
    const float* __restrict__ gu,    /* [M, 2*inter] */
    int8_t*      __restrict__ x_i8,  /* [M, inter] */
    float*       __restrict__ x_sc,  /* [M, inter/32] */
    int32_t*     __restrict__ x_sum, /* [M, inter/32] */
    uint32_t M, uint32_t inter)
{
    BE_PDL_ENTRY();
    const uint32_t row = blockIdx.x;
    if (row < M && inter > 0u) {
        const uint32_t warp  = threadIdx.x >> 5u;
        const uint32_t lane  = threadIdx.x & 31u;
        const uint32_t k_blk = inter >> 5u;
        const float*   gr    = gu    + static_cast<size_t>(row) * (2ULL * inter);
        int8_t*        dxi   = x_i8  + static_cast<size_t>(row) * inter;
        float*         dxs   = x_sc  + static_cast<size_t>(row) * k_blk;
        int32_t*       dxu   = x_sum + static_cast<size_t>(row) * k_blk;
        for (uint32_t kb = warp; kb < k_blk; kb += 8u) {
            const uint32_t k = (kb << 5u) + lane;
            const float g = gr[k];
            const float u = gr[inter + k];
            const float v = (g * hy41rt_sigmoid(g)) * u;
            hy41rt_quant_blk32_store(v, dxi, dxs, dxu, k, kb, lane);
        }
    }
    BE_PDL_TAIL();
}

/* Strict Single-Exit PDL Fused 1D Add + SwiGLU + INT8-g32 Quantize+Sum (for DFly2.1 logit_correction down_i4!) */
__global__ __launch_bounds__(256, 4) void k_hy41rt_add_swiglu_quant_i8_sum_pdl(
    const float* __restrict__ e_gu,  /* [2*inter] */
    const float* __restrict__ h_gu,  /* [2*inter] */
    int8_t*      __restrict__ x_i8,  /* [inter] */
    float*       __restrict__ x_sc,  /* [inter/32] */
    int32_t*     __restrict__ x_sum, /* [inter/32] */
    uint32_t inter)
{
    BE_PDL_ENTRY();
    const uint32_t warp  = threadIdx.x >> 5u;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t k_blk = inter >> 5u;
    for (uint32_t kb = warp; kb < k_blk; kb += 8u) {
        const uint32_t k = (kb << 5u) + lane;
        const float g = e_gu[k]         + h_gu[k];
        const float u = e_gu[inter + k] + h_gu[inter + k];
        const float v = (g * hy41rt_sigmoid(g)) * u;
        hy41rt_quant_blk32_store(v, x_i8, x_sc, x_sum, k, kb, lane);
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * Decode Context Parallelism (`dcp_size` / `dcp_rank`) MLA Kernels for Hy4.1
 *   - Position-cyclic compressed MLA KV + DSA indexer key sharding:
 *     `owner(pos) = pos % dcp_size`, `local_idx(pos) = pos / dcp_size`
 *     (exact `dcp_size`x VRAM reduction across all 12 DSA full-context layers!).
 *   - Zero-spill, single-exit PDL online LSE merge `(m, l, o)` across ranks
 *     combined with exact learnable virtual zero-V attention sink `d_sinks[h]`,
 *     with 0-overhead bypass when `dcp_size <= 1`.
 * ============================================================================ */

template <typename T, typename = void>
struct Hy41HasOptsDcpSize : std::false_type {};
template <typename T>
struct Hy41HasOptsDcpSize<T, std::void_t<decltype(std::declval<const T&>().dcp_size)>> : std::true_type {};

template <typename OptsT>
static inline uint32_t hy41_resolve_dcp_size(const OptsT& opts, uint32_t tp_ws) noexcept {
    uint32_t req = 1u;
    if constexpr (Hy41HasOptsDcpSize<OptsT>::value) {
        if (opts.dcp_size > 1u) req = opts.dcp_size;
    }
    if (req <= 1u) {
        if (const char* env = std::getenv("BE_DCP_SIZE")) {
            const int v = std::atoi(env);
            if (v > 1) req = static_cast<uint32_t>(v);
        }
    }
    if (tp_ws <= 1u || req <= 1u) return 1u;
    return (req <= tp_ws && (tp_ws % req) == 0u) ? req : 1u;
}

static inline uint32_t hy41_dcp_local_cap(uint32_t full_cap, uint32_t dcp_size) noexcept {
    return (dcp_size > 1u) ? ((full_cap + dcp_size - 1u) / dcp_size) : full_cap;
}

static __global__ __launch_bounds__(256, 4) void k_hy41_dcp_split_qkvl_norm_rope_cache_bf16(
    const __nv_bfloat16* __restrict__ qkvl,
    const float*         __restrict__ q_a_norm,
    const float*         __restrict__ kv_a_norm,
    const float*         __restrict__ inv_freq,
    __nv_bfloat16*       __restrict__ q_c_out,
    void*                __restrict__ d_ckv_cache,
    float*               __restrict__ d_ckv_scale,
    void*                __restrict__ d_kpe_cache,
    float*               __restrict__ d_kpe_scale,
    uint32_t M, uint32_t qkvl_stride,
    uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    uint32_t local_cap, uint32_t kv_mode, float theta, float rms_eps,
    uint32_t dcp_rank, uint32_t dcp_size)
{
    using namespace bloodengine::spark::hy41;
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.x;
    if (m < M) {
        const uint32_t pos  = (d_start_pos ? static_cast<uint32_t>(__ldg(d_start_pos)) : start_pos) + m;
        const uint32_t tid  = threadIdx.x;
        const uint32_t lane = tid & 31u;
        const uint32_t warp = tid >> 5u;

        const __nv_bfloat16* row = qkvl + static_cast<size_t>(m) * qkvl_stride;
        __shared__ float s_qsq[8];
        __shared__ float s_ksq[8];
        __shared__ float s_kpe[64];

        const uint2 q2 = reinterpret_cast<const uint2*>(row)[tid];
        const float q0 = __uint_as_float((q2.x & 0xFFFFu) << 16);
        const float q1 = __uint_as_float(q2.x & 0xFFFF0000u);
        const float q2f = __uint_as_float((q2.y & 0xFFFFu) << 16);
        const float q3 = __uint_as_float(q2.y & 0xFFFF0000u);
        const float qsq = hy41_warp_sum(fmaf(q0, q0, fmaf(q1, q1, fmaf(q2f, q2f, q3 * q3))));
        if (lane == 0u) s_qsq[warp] = qsq;

        const uint32_t loc = pos / dcp_size;
        const bool own_kv  = ((pos % dcp_size) == dcp_rank) && (loc < local_cap) &&
                             (d_ckv_cache != nullptr) && (d_kpe_cache != nullptr);

        const __nv_bfloat16* kv_src = row + kQLoraRank;
        const uint32_t idx0 = warp * 32u + lane;
        const uint32_t idx1 = (warp + 8u) * 32u + lane;
        float kv0 = 0.0f, kv1 = 0.0f;
        if (own_kv) {
            kv0 = __bfloat162float(kv_src[idx0]);
            kv1 = __bfloat162float(kv_src[idx1]);
            const float ksq = hy41_warp_sum(fmaf(kv0, kv0, kv1 * kv1));
            if (lane == 0u) s_ksq[warp] = ksq;
            if (warp == 0u) {
                const __nv_bfloat16* kp_src = kv_src + kKvLoraRank;
                const double ang = static_cast<double>(pos) * hy41_rope_inv_freq(inv_freq, theta, lane);
                float s, c;
                hy41_sincos_zerostack(ang, s, c);
                const float xe = __bfloat162float(kp_src[lane * 2u]);
                const float xo = __bfloat162float(kp_src[lane * 2u + 1u]);
                s_kpe[lane * 2u]      = xe * c - xo * s;
                s_kpe[lane * 2u + 1u] = xo * c + xe * s;
            }
        }
        __syncthreads();

        const float q_inv = rsqrtf(
            (s_qsq[0] + s_qsq[1] + s_qsq[2] + s_qsq[3] + s_qsq[4] + s_qsq[5] + s_qsq[6] + s_qsq[7]) /
            static_cast<float>(kQLoraRank) + rms_eps);
        const float4 qw = __ldg(&reinterpret_cast<const float4*>(q_a_norm)[tid]);
        const __nv_bfloat162 qp0 = __floats2bfloat162_rn(hy41_round_bf16_f32(q0 * q_inv) * qw.x,
                                                         hy41_round_bf16_f32(q1 * q_inv) * qw.y);
        const __nv_bfloat162 qp1 = __floats2bfloat162_rn(hy41_round_bf16_f32(q2f * q_inv) * qw.z,
                                                         hy41_round_bf16_f32(q3 * q_inv) * qw.w);
        reinterpret_cast<uint2*>(q_c_out + static_cast<size_t>(m) * kQLoraRank)[tid] = make_uint2(
            *reinterpret_cast<const uint32_t*>(&qp0),
            *reinterpret_cast<const uint32_t*>(&qp1));

        if (own_kv) {
            const float k_inv = rsqrtf(
                (s_ksq[0] + s_ksq[1] + s_ksq[2] + s_ksq[3] + s_ksq[4] + s_ksq[5] + s_ksq[6] + s_ksq[7]) /
                static_cast<float>(kKvLoraRank) + rms_eps);
            const float n0 = hy41_round_bf16_f32(kv0 * k_inv) * __ldg(&kv_a_norm[idx0]);
            const float n1 = hy41_round_bf16_f32(kv1 * k_inv) * __ldg(&kv_a_norm[idx1]);
            const size_t cache_row = static_cast<size_t>(loc);
            if (kv_mode == kKvModeFp8G32) {
                uint8_t* dst_ckv = reinterpret_cast<uint8_t*>(d_ckv_cache) + cache_row * kKvLoraRank;
                float*   dst_csc = d_ckv_scale + cache_row * 16u;
                const float am0 = hy41_warp_max(fabsf(n0)), am1 = hy41_warp_max(fabsf(n1));
                dst_ckv[idx0] = hy41_f32_to_fp8_e4m3(n0 * ((am0 > 0.0f) ? (448.0f / am0) : 0.0f));
                dst_ckv[idx1] = hy41_f32_to_fp8_e4m3(n1 * ((am1 > 0.0f) ? (448.0f / am1) : 0.0f));
                if (lane == 0u) {
                    dst_csc[warp]      = (am0 > 0.0f) ? (am0 / 448.0f) : 1.0f;
                    dst_csc[warp + 8u] = (am1 > 0.0f) ? (am1 / 448.0f) : 1.0f;
                }
                if (warp < 2u) {
                    const uint32_t kidx = warp * 32u + lane;
                    const float kv = s_kpe[kidx];
                    const float kam = hy41_warp_max(fabsf(kv));
                    reinterpret_cast<uint8_t*>(d_kpe_cache)[cache_row * kQkRopeDim + kidx] =
                        hy41_f32_to_fp8_e4m3(kv * ((kam > 0.0f) ? (448.0f / kam) : 0.0f));
                    if (lane == 0u) d_kpe_scale[cache_row * 2u + warp] = (kam > 0.0f) ? (kam / 448.0f) : 1.0f;
                }
            } else {
                __nv_bfloat16* dst_ckv = reinterpret_cast<__nv_bfloat16*>(d_ckv_cache) + cache_row * kKvLoraRank;
                dst_ckv[idx0] = __float2bfloat16_rn(n0);
                dst_ckv[idx1] = __float2bfloat16_rn(n1);
                if (warp < 2u) {
                    const uint32_t kidx = warp * 32u + lane;
                    reinterpret_cast<__nv_bfloat16*>(d_kpe_cache)[cache_row * kQkRopeDim + kidx] = __float2bfloat16_rn(s_kpe[kidx]);
                }
            }
        }
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4) void k_hy41_dcp_split_qkvl_norm_rope_cache_f32(
    const float*   __restrict__ qkvl,
    const float*   __restrict__ q_a_norm,
    const float*   __restrict__ kv_a_norm,
    const float*   __restrict__ inv_freq,
    float*         __restrict__ q_c_out,
    void*          __restrict__ d_ckv_cache,
    float*         __restrict__ d_ckv_scale,
    void*          __restrict__ d_kpe_cache,
    float*         __restrict__ d_kpe_scale,
    uint32_t M, uint32_t qkvl_stride,
    uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    uint32_t local_cap, uint32_t kv_mode, float theta, float rms_eps,
    uint32_t dcp_rank, uint32_t dcp_size)
{
    using namespace bloodengine::spark::hy41;
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.x;
    if (m < M) {
        const uint32_t pos  = (d_start_pos ? static_cast<uint32_t>(__ldg(d_start_pos)) : start_pos) + m;
        const uint32_t tid  = threadIdx.x;
        const uint32_t lane = tid & 31u;
        const uint32_t warp = tid >> 5u;

        const float* row = qkvl + static_cast<size_t>(m) * qkvl_stride;
        __shared__ float s_qsq[8];
        __shared__ float s_ksq[8];
        __shared__ float s_kpe[64];

        const float4 qv = reinterpret_cast<const float4*>(row)[tid];
        const float qsq = hy41_warp_sum(fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, qv.w * qv.w))));
        if (lane == 0u) s_qsq[warp] = qsq;

        const uint32_t loc = pos / dcp_size;
        const bool own_kv  = ((pos % dcp_size) == dcp_rank) && (loc < local_cap) &&
                             (d_ckv_cache != nullptr) && (d_kpe_cache != nullptr);

        const float* kv_src = row + kQLoraRank;
        const uint32_t idx0 = warp * 32u + lane;
        const uint32_t idx1 = (warp + 8u) * 32u + lane;
        float kv0 = 0.0f, kv1 = 0.0f;
        if (own_kv) {
            kv0 = kv_src[idx0];
            kv1 = kv_src[idx1];
            const float ksq = hy41_warp_sum(fmaf(kv0, kv0, kv1 * kv1));
            if (lane == 0u) s_ksq[warp] = ksq;
            if (warp == 0u) {
                const float* kp_src = kv_src + kKvLoraRank;
                const double ang = static_cast<double>(pos) * hy41_rope_inv_freq(inv_freq, theta, lane);
                float s, c;
                hy41_sincos_zerostack(ang, s, c);
                const float xe = kp_src[lane * 2u], xo = kp_src[lane * 2u + 1u];
                s_kpe[lane * 2u]      = xe * c - xo * s;
                s_kpe[lane * 2u + 1u] = xo * c + xe * s;
            }
        }
        __syncthreads();

        const float q_inv = rsqrtf(
            (s_qsq[0] + s_qsq[1] + s_qsq[2] + s_qsq[3] + s_qsq[4] + s_qsq[5] + s_qsq[6] + s_qsq[7]) /
            static_cast<float>(kQLoraRank) + rms_eps);
        const float4 qw = __ldg(&reinterpret_cast<const float4*>(q_a_norm)[tid]);
        reinterpret_cast<float4*>(q_c_out + static_cast<size_t>(m) * kQLoraRank)[tid] =
            make_float4(qv.x * q_inv * qw.x, qv.y * q_inv * qw.y, qv.z * q_inv * qw.z, qv.w * q_inv * qw.w);

        if (own_kv) {
            const float k_inv = rsqrtf(
                (s_ksq[0] + s_ksq[1] + s_ksq[2] + s_ksq[3] + s_ksq[4] + s_ksq[5] + s_ksq[6] + s_ksq[7]) /
                static_cast<float>(kKvLoraRank) + rms_eps);
            const float n0 = kv0 * k_inv * __ldg(&kv_a_norm[idx0]);
            const float n1 = kv1 * k_inv * __ldg(&kv_a_norm[idx1]);
            const size_t cache_row = static_cast<size_t>(loc);
            if (kv_mode == kKvModeFp8G32) {
                uint8_t* dst_ckv = reinterpret_cast<uint8_t*>(d_ckv_cache) + cache_row * kKvLoraRank;
                float*   dst_csc = d_ckv_scale + cache_row * 16u;
                const float am0 = hy41_warp_max(fabsf(n0)), am1 = hy41_warp_max(fabsf(n1));
                dst_ckv[idx0] = hy41_f32_to_fp8_e4m3(n0 * ((am0 > 0.0f) ? (448.0f / am0) : 0.0f));
                dst_ckv[idx1] = hy41_f32_to_fp8_e4m3(n1 * ((am1 > 0.0f) ? (448.0f / am1) : 0.0f));
                if (lane == 0u) {
                    dst_csc[warp]      = (am0 > 0.0f) ? (am0 / 448.0f) : 1.0f;
                    dst_csc[warp + 8u] = (am1 > 0.0f) ? (am1 / 448.0f) : 1.0f;
                }
                if (warp < 2u) {
                    const uint32_t kidx = warp * 32u + lane;
                    const float kv = s_kpe[kidx];
                    const float kam = hy41_warp_max(fabsf(kv));
                    reinterpret_cast<uint8_t*>(d_kpe_cache)[cache_row * kQkRopeDim + kidx] =
                        hy41_f32_to_fp8_e4m3(kv * ((kam > 0.0f) ? (448.0f / kam) : 0.0f));
                    if (lane == 0u) d_kpe_scale[cache_row * 2u + warp] = (kam > 0.0f) ? (kam / 448.0f) : 1.0f;
                }
            } else {
                __nv_bfloat16* dst_ckv = reinterpret_cast<__nv_bfloat16*>(d_ckv_cache) + cache_row * kKvLoraRank;
                dst_ckv[idx0] = __float2bfloat16_rn(n0);
                dst_ckv[idx1] = __float2bfloat16_rn(n1);
                if (warp < 2u) {
                    const uint32_t kidx = warp * 32u + lane;
                    reinterpret_cast<__nv_bfloat16*>(d_kpe_cache)[cache_row * kQkRopeDim + kidx] = __float2bfloat16_rn(s_kpe[kidx]);
                }
            }
        }
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4) void k_hy41_dcp_kv_norm_rope_cache_f32(
    const float*   __restrict__ kv_a_out,
    const float*   __restrict__ kv_a_norm,
    const float*   __restrict__ inv_freq,
    void*          __restrict__ d_ckv_cache,
    float*         __restrict__ d_ckv_scale,
    void*          __restrict__ d_kpe_cache,
    float*         __restrict__ d_kpe_scale,
    uint32_t M, uint32_t kv_a_stride,
    uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    uint32_t local_cap, uint32_t kv_mode, float theta, float rms_eps,
    uint32_t dcp_rank, uint32_t dcp_size)
{
    using namespace bloodengine::spark::hy41;
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.x;
    if (m < M) {
        const uint32_t pos = (d_start_pos ? static_cast<uint32_t>(__ldg(d_start_pos)) : start_pos) + m;
        const uint32_t loc = pos / dcp_size;
        if ((pos % dcp_size) == dcp_rank && loc < local_cap && d_ckv_cache && d_kpe_cache) {
            const uint32_t tid    = threadIdx.x;
            const uint32_t lane   = tid & 31u;
            const uint32_t warp   = tid >> 5u;
            const uint32_t stride = (kv_a_stride >= kKvADim) ? kv_a_stride : kKvADim;
            const float* src      = kv_a_out + static_cast<size_t>(m) * stride;
            __shared__ float s_sq[8];
            __shared__ float s_kpe[64];

            const uint32_t idx0 = warp * 32u + lane;
            const uint32_t idx1 = (warp + 8u) * 32u + lane;
            const float v0 = src[idx0];
            const float v1 = src[idx1];
            const float wsq = hy41_warp_sum(fmaf(v0, v0, v1 * v1));
            if (lane == 0u) s_sq[warp] = wsq;

            if (warp == 0u) {
                const float* kp_src = src + kKvLoraRank;
                const double ang = static_cast<double>(pos) * hy41_rope_inv_freq(inv_freq, theta, lane);
                float s, c;
                hy41_sincos_zerostack(ang, s, c);
                const float xe = kp_src[lane * 2u], xo = kp_src[lane * 2u + 1u];
                s_kpe[lane * 2u]      = xe * c - xo * s;
                s_kpe[lane * 2u + 1u] = xo * c + xe * s;
            }
            __syncthreads();

            const float tot_sq = s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3] + s_sq[4] + s_sq[5] + s_sq[6] + s_sq[7];
            const float inv_rms = rsqrtf(tot_sq / static_cast<float>(kKvLoraRank) + rms_eps);
            const float n0 = v0 * inv_rms * __ldg(&kv_a_norm[idx0]);
            const float n1 = v1 * inv_rms * __ldg(&kv_a_norm[idx1]);
            const size_t cache_row = static_cast<size_t>(loc);
            if (kv_mode == kKvModeFp8G32) {
                uint8_t* dst_ckv = reinterpret_cast<uint8_t*>(d_ckv_cache) + cache_row * kKvLoraRank;
                float*   dst_csc = d_ckv_scale + cache_row * 16u;
                const float am0 = hy41_warp_max(fabsf(n0)), am1 = hy41_warp_max(fabsf(n1));
                dst_ckv[idx0] = hy41_f32_to_fp8_e4m3(n0 * ((am0 > 0.0f) ? (448.0f / am0) : 0.0f));
                dst_ckv[idx1] = hy41_f32_to_fp8_e4m3(n1 * ((am1 > 0.0f) ? (448.0f / am1) : 0.0f));
                if (lane == 0u) {
                    dst_csc[warp]      = (am0 > 0.0f) ? (am0 / 448.0f) : 1.0f;
                    dst_csc[warp + 8u] = (am1 > 0.0f) ? (am1 / 448.0f) : 1.0f;
                }
                if (warp < 2u) {
                    const uint32_t kidx = warp * 32u + lane;
                    const float kv = s_kpe[kidx];
                    const float kam = hy41_warp_max(fabsf(kv));
                    reinterpret_cast<uint8_t*>(d_kpe_cache)[cache_row * kQkRopeDim + kidx] =
                        hy41_f32_to_fp8_e4m3(kv * ((kam > 0.0f) ? (448.0f / kam) : 0.0f));
                    if (lane == 0u) d_kpe_scale[cache_row * 2u + warp] = (kam > 0.0f) ? (kam / 448.0f) : 1.0f;
                }
            } else {
                __nv_bfloat16* dst_ckv = reinterpret_cast<__nv_bfloat16*>(d_ckv_cache) + cache_row * kKvLoraRank;
                dst_ckv[idx0] = __float2bfloat16_rn(n0);
                dst_ckv[idx1] = __float2bfloat16_rn(n1);
                if (warp < 2u) {
                    const uint32_t kidx = warp * 32u + lane;
                    reinterpret_cast<__nv_bfloat16*>(d_kpe_cache)[cache_row * kQkRopeDim + kidx] = __float2bfloat16_rn(s_kpe[kidx]);
                }
            }
        }
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(128, 4) void k_hy41_dcp_write_ktok_f32(
    const float* __restrict__ ktok_src,      /* [M, 128] */
    float*       __restrict__ d_k_tok_cache, /* [k_tok_cap, 128] */
    uint32_t M, uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    uint32_t k_tok_cap, uint32_t dcp_rank, uint32_t dcp_size)
{
    using namespace bloodengine::spark::hy41;
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.x;
    const uint32_t d = threadIdx.x;
    if (m < M && d < kIdxHeadDim) {
        const uint32_t pos = (d_start_pos ? static_cast<uint32_t>(__ldg(d_start_pos)) : start_pos) + m;
        const uint32_t loc = pos / dcp_size;
        if ((pos % dcp_size) == dcp_rank && loc < k_tok_cap && d_k_tok_cache != nullptr) {
            d_k_tok_cache[static_cast<size_t>(loc) * kIdxHeadDim + d] =
                __ldg(&ktok_src[static_cast<size_t>(m) * kIdxHeadDim + d]);
        }
    }
    BE_PDL_TAIL();
}

template <typename QType>
static __global__ __launch_bounds__(256, 4) void k_hy41_dcp_pack_q_pad(
    const QType* __restrict__ q_abs, /* [M, H_loc, 512] */
    const QType* __restrict__ q_pe,  /* [M, H_loc, 64] */
    float*       __restrict__ q_pad, /* [M, H_max, 576] */
    uint32_t M, uint32_t H_loc, uint32_t H_max)
{
    using namespace bloodengine::spark::hy41;
    BE_PDL_ENTRY();
    const uint32_t h = blockIdx.x;
    const uint32_t m = blockIdx.y;
    if (h < H_max && m < M) {
        const uint32_t tid = threadIdx.x;
        float* dst = q_pad + (static_cast<size_t>(m) * H_max + h) * kKvADim;
        if (h < H_loc) {
            const size_t mh = static_cast<size_t>(m) * H_loc + h;
            const QType* qa = q_abs + mh * kKvLoraRank;
            if constexpr (std::is_same_v<QType, __nv_bfloat16>) {
                dst[tid]        = __bfloat162float(__ldg(&qa[tid]));
                dst[tid + 256u] = __bfloat162float(__ldg(&qa[tid + 256u]));
                if (tid < kQkRopeDim) dst[kKvLoraRank + tid] = __bfloat162float(__ldg(&q_pe[mh * kQkRopeDim + tid]));
            } else {
                dst[tid]        = __ldg(&qa[tid]);
                dst[tid + 256u] = __ldg(&qa[tid + 256u]);
                if (tid < kQkRopeDim) dst[kKvLoraRank + tid] = __ldg(&q_pe[mh * kQkRopeDim + tid]);
            }
        } else {
            dst[tid]        = 0.0f;
            dst[tid + 256u] = 0.0f;
            if (tid < kQkRopeDim) dst[kKvLoraRank + tid] = 0.0f;
        }
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4) void k_hy41_dcp_mla_sdpa_part(
    const float* __restrict__ q_owner,    /* [M, H_max, 576] */
    const void*  __restrict__ c_kv_cache, /* [local_cap, 512] FP8/BF16 */
    const float* __restrict__ c_kv_scale, /* [local_cap, 16]  nullable */
    const void*  __restrict__ k_pe_cache, /* [local_cap, 64]  FP8/BF16 */
    const float* __restrict__ k_pe_scale, /* [local_cap, 2]   nullable */
    float*       __restrict__ out_pkt,    /* [M, H_max, 514] */
    uint32_t M, uint32_t H_max, uint32_t local_cap,
    uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    uint32_t kv_mode, float scale, uint32_t dcp_rank, uint32_t dcp_size)
{
    using namespace bloodengine::spark::hy41;
    BE_PDL_ENTRY();
    const uint32_t h = blockIdx.x;
    const uint32_t m = blockIdx.y;
    if (h < H_max && m < M) {
        const uint32_t tid   = threadIdx.x;
        const uint32_t lane  = tid & 31u;
        const uint32_t warp  = tid >> 5u;
        const uint32_t d0    = warp * 32u + lane;
        const uint32_t d1    = (warp + 8u) * 32u + lane;
        const uint32_t q_pos = (d_start_pos ? static_cast<uint32_t>(__ldg(d_start_pos)) : start_pos) + m;

        const float* qrow = q_owner + (static_cast<size_t>(m) * H_max + h) * kKvADim;
        const float q0 = qrow[d0];
        const float q1 = qrow[d1];
        const float qp = (warp < 2u) ? qrow[kKvLoraRank + warp * 32u + lane] : 0.0f;

        __shared__ float sm_red[8];
        float m_max = -1e38f;
        float l_sum = 0.0f;
        float acc0  = 0.0f;
        float acc1  = 0.0f;

        const bool use_fp8 = (kv_mode == kKvModeFp8G32);
        const uint8_t*       ckv_u8 = reinterpret_cast<const uint8_t*>(c_kv_cache);
        const uint8_t*       kpe_u8 = reinterpret_cast<const uint8_t*>(k_pe_cache);
        const __nv_bfloat16* ckv_bf = reinterpret_cast<const __nv_bfloat16*>(c_kv_cache);
        const __nv_bfloat16* kpe_bf = reinterpret_cast<const __nv_bfloat16*>(k_pe_cache);

        for (uint32_t loc = 0u; loc < local_cap; ++loc) {
            const uint32_t global_pos = loc * dcp_size + dcp_rank;
            if (global_pos > q_pos) break;
            const size_t row = static_cast<size_t>(loc);
            float k0, k1, kp = 0.0f;
            if (use_fp8) {
                const float sc0 = __ldg(&c_kv_scale[row * 16u + warp]);
                const float sc1 = __ldg(&c_kv_scale[row * 16u + warp + 8u]);
                k0 = hy41_fp8_e4m3_to_f32(__ldg(&ckv_u8[row * kKvLoraRank + d0])) * sc0;
                k1 = hy41_fp8_e4m3_to_f32(__ldg(&ckv_u8[row * kKvLoraRank + d1])) * sc1;
                if (warp < 2u) {
                    const float ksc = __ldg(&k_pe_scale[row * 2u + warp]);
                    kp = hy41_fp8_e4m3_to_f32(__ldg(&kpe_u8[row * kQkRopeDim + warp * 32u + lane])) * ksc;
                }
            } else {
                k0 = __bfloat162float(__ldg(&ckv_bf[row * kKvLoraRank + d0]));
                k1 = __bfloat162float(__ldg(&ckv_bf[row * kKvLoraRank + d1]));
                if (warp < 2u) {
                    kp = __bfloat162float(__ldg(&kpe_bf[row * kQkRopeDim + warp * 32u + lane]));
                }
            }
            float dot = fmaf(q0, k0, q1 * k1);
            if (warp < 2u) dot = fmaf(qp, kp, dot);
            dot = hy41_warp_sum(dot);
            if (lane == 0u) sm_red[warp] = dot;
            __syncthreads();
            const float score = ((sm_red[0] + sm_red[1]) + (sm_red[2] + sm_red[3]) +
                                 (sm_red[4] + sm_red[5]) + (sm_red[6] + sm_red[7])) * scale;
            __syncthreads();

            const float m_new = fmaxf(m_max, score);
            const float alpha = (l_sum > 0.0f) ? expf(m_max - m_new) : 0.0f;
            const float p     = expf(score - m_new);
            acc0  = fmaf(acc0, alpha, p * k0);
            acc1  = fmaf(acc1, alpha, p * k1);
            l_sum = fmaf(l_sum, alpha, p);
            m_max = m_new;
        }

        float* dst = out_pkt + (static_cast<size_t>(m) * H_max + h) * 514ULL;
        dst[d0] = acc0;
        dst[d1] = acc1;
        if (tid == 0u) {
            dst[512] = m_max;
            dst[513] = l_sum;
        }
    }
    BE_PDL_TAIL();
}

template <typename OutType>
static __global__ __launch_bounds__(256, 4) void k_hy41_dcp_online_lse_merge_sink(
    const float* __restrict__ dcp_pkts_grp, /* [dcp_size, M, H_max, 514] */
    const float* __restrict__ sinks,        /* nullable [H_loc] */
    OutType*     __restrict__ out_lat,      /* [M, H_loc, 512] */
    uint32_t M, uint32_t H_loc, uint32_t H_max, uint32_t dcp_size)
{
    using namespace bloodengine::spark::hy41;
    BE_PDL_ENTRY();
    const uint32_t h = blockIdx.x;
    const uint32_t m = blockIdx.y;
    if (h < H_loc && m < M) {
        const uint32_t tid  = threadIdx.x;
        const uint32_t lane = tid & 31u;
        const uint32_t warp = tid >> 5u;
        const uint32_t d0   = warp * 32u + lane;
        const uint32_t d1   = (warp + 8u) * 32u + lane;

        __shared__ float s_sc[8];
        __shared__ float s_inv_sum;
        const size_t rank_stride = static_cast<size_t>(M) * H_max * 514ULL;
        const size_t mh_off      = (static_cast<size_t>(m) * H_max + h) * 514ULL;
        const uint32_t P         = (dcp_size < 8u) ? dcp_size : 8u;
        if (tid == 0u) {
            float gmax = sinks ? __ldg(&sinks[h]) : -1e38f;
            for (uint32_t r = 0u; r < P; ++r) {
                const float* pr = dcp_pkts_grp + static_cast<size_t>(r) * rank_stride + mh_off;
                if (pr[513] > 0.0f) gmax = fmaxf(gmax, pr[512]);
            }
            float gsum = sinks ? expf(__ldg(&sinks[h]) - gmax) : 0.0f;
            for (uint32_t r = 0u; r < P; ++r) {
                const float* pr = dcp_pkts_grp + static_cast<size_t>(r) * rank_stride + mh_off;
                const float lr  = pr[513];
                if (lr > 0.0f) {
                    const float sc = expf(pr[512] - gmax);
                    s_sc[r] = sc;
                    gsum    = fmaf(lr, sc, gsum);
                } else {
                    s_sc[r] = 0.0f;
                }
            }
            s_inv_sum = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
        }
        __syncthreads();

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (uint32_t r = 0u; r < P; ++r) {
            const float sc = s_sc[r];
            if (sc > 0.0f) {
                const float* pr = dcp_pkts_grp + static_cast<size_t>(r) * rank_stride + mh_off;
                acc0 = fmaf(sc, pr[d0], acc0);
                acc1 = fmaf(sc, pr[d1], acc1);
            }
        }
        const float inv_s = s_inv_sum;
        OutType* dst = out_lat + (static_cast<size_t>(m) * H_loc + h) * kKvLoraRank;
        if constexpr (std::is_same_v<OutType, __nv_bfloat16>) {
            dst[d0] = __float2bfloat16_rn(acc0 * inv_s);
            dst[d1] = __float2bfloat16_rn(acc1 * inv_s);
        } else {
            dst[d0] = acc0 * inv_s;
            dst[d1] = acc1 * inv_s;
        }
    }
    BE_PDL_TAIL();
}

} // namespace bloodengine::spark::hy41_rt

/* ============================================================================
 * Global-Scope `Hy41Runtime` (matches forward declaration in `spark_engine.cu`)
 * ============================================================================ */
struct Hy41Runtime {
    using Hy41EngramTail        = bloodengine::spark::hy41::Hy41EngramTail;
    using Hy41EngramShardReader = bloodengine::spark::hy41::Hy41EngramShardReader;
    using Moe3DProj             = bloodengine::spark::moe3d::Moe3DProj;
    using Moe3DScratch          = bloodengine::spark::moe3d::Moe3DScratch;

    /* Core geometry */
    uint32_t num_layers   = bloodengine::spark::hy41::kNumLayers;  /* 42 */
    uint32_t hidden_size  = bloodengine::spark::hy41::kHidden;     /* 3072 */
    uint32_t vocab_size   = bloodengine::spark::hy41::kVocab;      /* 120832 */
    uint32_t dense_inter  = bloodengine::spark::hy41::kDenseInter; /* 13824 */
    uint32_t num_experts  = bloodengine::spark::hy41::kNumExperts; /* 512 */
    uint32_t top_k        = bloodengine::spark::hy41::kTopK;       /* 16 */
    uint32_t latent_dim   = bloodengine::spark::hy41::kLatentDim;  /* 1536 */
    uint32_t moe_inter    = bloodengine::spark::hy41::kMoeInter;   /* 1536 */
    uint32_t shared_inter = bloodengine::spark::hy41::kSharedInter;/* 1536 */
    uint32_t max_seq      = 2048u;
    uint32_t kv_mode      = bloodengine::spark::hy41::kKvModeFp8G32;
    uint32_t swa_ring_cap = 0u; /* 0 = linear (when max_seq <= 4608); else 2560 (<= 49.8 MiB FP8 for 30 SWA layers!) */
    bool     use_fp8_ukuv = true; /* FP8-g32 W_UK/W_UV (1.88x less DRAM; BE_HY41_BF16_UKUV=1 forces BF16) */
    bloodengine::spark::hy41::Hy41DenseKind dense_kind = bloodengine::spark::hy41::HY41_DENSE_MXFP8;
    bool     use_dfly_i4     = true;  /* Wave 6B INT4-g32 DP4A DFly2.1 (BE_HY41_DFLY_I4=0 disables) */
    bool     use_hy41_graphs = true;  /* Wave 10A Target + DFly2.1 CUDA Graphs (BE_HY41_GRAPH=0 disables) */
    bool     graph_in_prof   = false; /* BE_HY41_GRAPH_IN_PROF=1 forces AR CUDA Graphs even under --profile-ms */
    bool     use_bf16_act    = false; /* Wave 10E End-to-End BF16 activation megakernel path (BE_HY41_F32_ACT=1 disables) */
    bool     loaded          = false;
    bool     cert_head_checked = false;
    std::vector<uint8_t> h_row_image_mask;

    /* One chat at a time. Reading a prompt and every single-chat step run on the one solo KV, whatever the
     * slot, and rows are only copied from there into a slot, never back. With two chats the second prompt
     * overwrites the first, which then goes on in the wrong chat. Once each slot keeps its own memory:
     * loaded && use_bf16_act && (tp_ws == 1u). */
    bool supports_multi_slot() const noexcept {
        return false;
    }

    static inline uint64_t hy41_host_avail_bytes() noexcept {
#if defined(__linux__)
        FILE* fp = std::fopen("/proc/meminfo", "r");
        if (!fp) return 0ULL;
        char line[256];
        uint64_t kb = 0ULL;
        while (std::fgets(line, sizeof(line), fp)) {
            if (std::strncmp(line, "MemAvailable:", 13) == 0) {
                unsigned long long v = 0ULL;
                if (std::sscanf(line + 13, "%llu", &v) == 1) kb = static_cast<uint64_t>(v);
                break;
            }
        }
        std::fclose(fp);
        return kb * 1024ULL;
#else
        return 0ULL;
#endif
    }

    /* Wire 0-ULP SparkCertifiedLmHead (BF16 / 6-bit & 8-bit Affine) on V >= 32K LM heads,
     * strictly respecting !e->need_all_logits and TargetGraphKey::cert_head! */
    void ensure_hy41_cert_head(be_engine* e) {
        if (cert_head_checked || !e || e->cert_head_ready || e->need_all_logits || e->output_mult <= 0.0f) return;
        cert_head_checked = true;
        const char* ch_env = std::getenv("BE_CERT_HEAD");
        if (ch_env && ch_env[0] == '0') return;
        const bool ch_force = (ch_env && ch_env[0] == '1');
        const BeMatrix& head = e->tie_embeddings ? e->embed_tokens : e->lm_head;
        if (head.d_w == nullptr || head.d_bias != nullptr || head.d_signs != nullptr ||
            head.N < 32768u || (head.K & 31u) != 0u) {
            return;
        }
        const uint64_t avail_b = hy41_host_avail_bytes();
        if (head.kind == MAT_BF16) {
            const uint64_t need_b = static_cast<uint64_t>(head.N) * (head.K >> 1u) +
                                    static_cast<uint64_t>(head.N) * (head.K >> 4u);
            if (ch_force || avail_b == 0ULL || avail_b >= need_b + (512ULL << 20)) {
                if (e->cert_head.build_bf16(
                        reinterpret_cast<const __nv_bfloat16*>(head.d_w), head.N, head.K, e->stream) == cudaSuccess) {
                    cudaStreamSynchronize(e->stream);
                    e->cert_head_ready = true;
                }
            }
        } else if (head.kind == MAT_JANG_AFFINE &&
                   (head.bits == 6u || head.bits == 8u || (ch_force && head.bits == 4u)) &&
                   head.d_s != nullptr && head.d_b != nullptr &&
                   head.gs >= 32u && (head.gs & (head.gs - 1u)) == 0u) {
            const bool auto_ok = (head.bits == 8u && (avail_b == 0ULL || avail_b >= (1536ULL << 20))) ||
                                 (head.bits == 6u && (avail_b == 0ULL || avail_b >= (2048ULL << 20)));
            if (ch_force || auto_ok) {
                if (e->cert_head.build_affine(
                        reinterpret_cast<const uint32_t*>(head.d_w),
                        reinterpret_cast<const __nv_bfloat16*>(head.d_s),
                        reinterpret_cast<const __nv_bfloat16*>(head.d_b),
                        head.N, head.K, head.bits, head.gs, head.wpr, e->stream) == cudaSuccess) {
                    cudaStreamSynchronize(e->stream);
                    e->cert_head_ready = true;
                }
            }
        }
    }

    const uint8_t* build_row_image_mask(const int32_t* ids, uint32_t M, const uint8_t* ext_mask = nullptr) {
        namespace hy = bloodengine::spark::hy41;
        if (M == 0u) return nullptr;
        if (ext_mask != nullptr) return ext_mask;
        if (ids == nullptr) return nullptr;
        bool any_img = false;
        if (h_row_image_mask.size() < M) h_row_image_mask.resize(M);
        for (uint32_t t = 0u; t < M; ++t) {
            const bool is_img = (ids[t] == hy::kImageTokId || ids[t] == hy::kVideoTokId);
            h_row_image_mask[t] = is_img ? 1u : 0u;
            if (is_img) any_img = true;
        }
        return any_img ? h_row_image_mask.data() : nullptr;
    }
    __nv_bfloat16* d_final_norm_bf16   = nullptr; /* [D] BF16 final norm */
    __nv_bfloat16* d_branch_local_bf16 = nullptr; /* [M_pad, D] non-aliasing local pre-AllReduce BF16 buffer */
    int      eng_owner[4]    = {-1, -1, -1, -1};  /* Partial-RAM Engram owner rank per slot (-1 = SSD/VRAM) */
    bool     eng_slot_ram[4] = {false, false, false, false};
    __nv_bfloat16* d_eng_slot_bf16[4]{};          /* Fixed [16, 1536] BF16 staging per RAM-pinned Engram slot */
    uint32_t tp_rank      = 0u;
    uint32_t tp_ws        = 1u;
    uint32_t dcp_size     = 1u; /* Decode Context Parallelism over DSA MLA KV + indexer keys (1 = 0-overhead bypass) */
    uint32_t dcp_rank     = 0u;
    uint32_t dcp_dsa_h_max = 0u;
    uint32_t max_h_loc    = 64u;
    float    rms_eps      = bloodengine::spark::hy41::kRmsEps;
    float    routed_scale = bloodengine::spark::hy41::kRoutedScale;
    float    clamp_limit  = bloodengine::spark::hy41::kSwigluLimit;

    /* Precomputed trailing-64 RoPE inv_freq tables [32] */
    float* d_inv_freq_dsa = nullptr; /* theta = 1e7 */
    float* d_inv_freq_swa = nullptr; /* theta = 1e4 */

    /* Final `hc_head` 4-gate collapse weights */
    float*         d_hc_head_fn      = nullptr; /* [4, 4*D] */
    __nv_bfloat16* d_hc_head_fn_bf16 = nullptr; /* [4, 4*D] BF16 for Multi-CTA Super-iHC */
    float*         d_hc_head_base    = nullptr; /* [4] */
    float*         d_hc_head_scale   = nullptr; /* [1] */

    /* Per-layer structure (L = 0..41) */
    struct Layer {
        bool     is_dsa           = false;
        bool     is_moe           = false;
        bool     moe_shared_gu    = false;
        bool     has_indexer      = false;
        int      engram_slot      = -1; /* 0..3 for L={1,11,21,31}, else -1 */
        int      dfly_target_slot = -1; /* 0..4 for L={25,29,33,37,41}, else -1 */
        uint32_t h_full           = 64u;
        uint32_t h_start          = 0u;
        uint32_t h_loc            = 64u;
        uint32_t dense_inter_start = 0u;
        uint32_t dense_inter_loc  = 0u;
        uint32_t sh_inter_start   = 0u;
        uint32_t sh_inter_loc     = 0u;
        bool     exl3_l0_same_su  = false;
        bool     exl3_sh_same_su  = false;
        uint32_t kv_row_cap       = 0u;
        uint32_t kv_ring_cap      = 0u;
        uint32_t k_tok_cap        = 0u;
        uint32_t max_groups       = 0u;
        float    rope_theta       = bloodengine::spark::hy41::kRopeThetaSwa;

        /* Super-iHC weights & pre-norms */
        float*         d_hc_attn_fn      = nullptr; /* [8, 4*D] */
        __nv_bfloat16* d_hc_attn_fn_bf16 = nullptr; /* [8, 4*D] BF16 */
        float*         d_hc_attn_base    = nullptr; /* [8] */
        float*         d_hc_attn_scale   = nullptr; /* [2] */
        float*         d_in_norm         = nullptr; /* [D] */
        __nv_bfloat16* d_in_norm_bf16    = nullptr; /* [D] BF16 */

        float*         d_hc_mlp_fn       = nullptr; /* [8, 4*D] */
        __nv_bfloat16* d_hc_mlp_fn_bf16  = nullptr; /* [8, 4*D] BF16 */
        float*         d_hc_mlp_base     = nullptr; /* [8] */
        float*         d_hc_mlp_scale    = nullptr; /* [2] */
        float*         d_post_attn_norm      = nullptr; /* [D] */
        __nv_bfloat16* d_post_attn_norm_bf16 = nullptr; /* [D] BF16 */

        /* Absorbed Gated Sandwich MLA weights */
        BeMatrix q_a_proj;
        float*   d_q_a_norm       = nullptr; /* [1024] */
        BeMatrix q_b_proj;
        BeMatrix kv_a_proj;
        float*   d_kv_a_norm      = nullptr; /* [512] */
        __nv_bfloat16* d_w_uk_bf16 = nullptr;/* [H_loc, 512, 192] */
        __nv_bfloat16* d_w_uv_bf16 = nullptr;/* [H_loc, 256, 512] */
        uint8_t*       d_w_uk_fp8  = nullptr;/* [H_loc, 512, 192] E4M3 */
        __nv_bfloat16* d_w_uk_sc   = nullptr;/* [H_loc, 512, 6] BF16 */
        uint8_t*       d_w_uv_fp8  = nullptr;/* [H_loc, 256, 512] E4M3 */
        __nv_bfloat16* d_w_uv_sc   = nullptr;/* [H_loc, 256, 16] BF16 */
        BeMatrix linear_gate;
        float*   d_sinks          = nullptr; /* [H_loc] */
        BeMatrix o_proj;
        float*         d_post_proj_norm      = nullptr; /* [D] */
        __nv_bfloat16* d_post_proj_norm_bf16 = nullptr; /* [D] BF16 */

        /* Wave 10A/10E Fused Dense Weights (MXFP8 / BF12 / Streaming BF16) + SWA Unabsorbed MXFP8 */
        bloodengine::spark::hy41::Hy41DenseWeight qkvl_dw;       /* [1024+576+H_loc*256, D] */
        bloodengine::spark::hy41::Hy41DenseWeight q_b_dw;        /* [H_loc*256, 1024] */
        bloodengine::spark::hy41::Hy41DenseWeight o_proj_dw;     /* [D, H_loc*256] */
        bloodengine::spark::hy41::Hy41DenseWeight ix_q_dw;       /* [2048, 1024] */
        bloodengine::spark::hy41::Hy41DenseWeight ix_tok_k_dw;   /* [128, D] */
        bloodengine::spark::hy41::Hy41DenseWeight l0_gu_dw;      /* [2*dense_inter_loc, D] */
        bloodengine::spark::hy41::Hy41DenseWeight l0_dn_dw;      /* [D, dense_inter_loc] */
        bloodengine::spark::hy41::Hy41DenseWeight router_dw;     /* [512, D] MXFP8 router for NVFP4 */
        bloodengine::spark::hy41::Hy41DenseWeight lat_sh_gu_dw;  /* [1536 + 2*sh_inter_loc, D] */
        bloodengine::spark::hy41::Hy41DenseWeight lat_dn_dw;     /* [1536, D] (when no shared_experts) */
        bloodengine::spark::hy41::Hy41DenseWeight lat_up_dw;     /* [D, 1536] */
        bloodengine::spark::hy41::Hy41DenseWeight sh_dn_dw;      /* [D, sh_inter_loc] */
        bloodengine::spark::hy41::Hy41DenseWeight w_uk_t_dw;     /* SWA only: [H_loc*192, 512] MXFP8 */
        bloodengine::spark::hy41::Hy41DenseWeight w_uv_unabs_dw; /* SWA only: [H_loc*256, 512] MXFP8 */

        /* Wave 10E-V2 Sequence-Parallel DP-Prefill Full-Head/Full-Inter Weights (TP >= 2 only!) */
        bloodengine::spark::hy41::Hy41DenseWeight dp_qkvl_dw;       /* [1600 + H_full*256, D] */
        bloodengine::spark::hy41::Hy41DenseWeight dp_q_b_dw;        /* [H_full*256, 1024] */
        bloodengine::spark::hy41::Hy41DenseWeight dp_o_proj_dw;     /* [D, H_full*256] */
        bloodengine::spark::hy41::Hy41DenseWeight dp_w_uk_t_dw;     /* SWA only: [H_full*192, 512] */
        bloodengine::spark::hy41::Hy41DenseWeight dp_w_uv_unabs_dw; /* SWA only: [H_full*256, 512] */
        bloodengine::spark::hy41::Hy41DenseWeight dp_l0_gu_dw;      /* L0 only: [2*dense_inter, D] */
        bloodengine::spark::hy41::Hy41DenseWeight dp_l0_dn_dw;      /* L0 only: [D, dense_inter] */
        bloodengine::spark::hy41::Hy41DenseWeight dp_lat_sh_gu_dw;  /* MoE only: [1536 + 2*sh_full, D] */
        bloodengine::spark::hy41::Hy41DenseWeight dp_sh_dn_dw;      /* MoE only: [D, sh_full] */
        uint8_t*       dp_w_uk_fp8 = nullptr; /* DSA only: [H_full, 512, 192] */
        __nv_bfloat16* dp_w_uk_sc  = nullptr; /* DSA only: [H_full, 512, 6] */
        uint8_t*       dp_w_uv_fp8 = nullptr; /* DSA only: [H_full, 256, 512] */
        __nv_bfloat16* dp_w_uv_sc  = nullptr; /* DSA only: [H_full, 256, 16] */
        float*         dp_sinks    = nullptr; /* [H_full] */

        /* Compact 512 + 64 Latent KV Cache */
        void*  d_ckv_cache = nullptr;
        float* d_ckv_scale = nullptr;
        void*  d_kpe_cache = nullptr;
        float* d_kpe_scale = nullptr;

        /* DSA Compressed Indexer (12 DSA layers only) */
        BeMatrix ix_q_proj;                  /* [2048, 1024] */
        BeMatrix ix_w_proj;                  /* [16, 3072] */
        BeMatrix ix_tok_k_proj;              /* [128, 3072] */
        float*   d_ix_tok_k_norm = nullptr;  /* [128] */
        float*   d_ix_w_kv       = nullptr;  /* [128, 128] F32 */
        float*   d_ix_w_kg       = nullptr;  /* [128, 128] F32 */
        float*   d_ix_key_norm   = nullptr;  /* [128] */
        float*   d_ix_intra_ape  = nullptr;  /* [4, 128] */
        float*   d_k_tok_cache   = nullptr;  /* [max_seq, 128] F32 */
        float*   d_k_grp_cache   = nullptr;  /* [max_groups, 128] F32 */

        /* L0 Dense MLP */
        BeMatrix gate_proj, up_proj, down_proj;

        /* L1..41 512E Top-16 LatentMoE + Shared Experts */
        BeMatrix moe_router;                 /* [512, 3072] */
        float*   d_router_bias   = nullptr;  /* [512] */
        BeMatrix lat_down_proj;              /* [1536, 3072] */
        BeMatrix lat_up_proj;                /* [3072, 1536] */
        Moe3DProj moe_gate, moe_up, moe_down;
        float*   d_moe_down_exp_max = nullptr; /* [E] cached per-expert max(|w|) for FP8 deterministic MoE prefill */
        float*   d_moe_gate_amax    = nullptr; /* [E, I] cached per-row max(|w|) (eliminates 75MB/L wsc scan!) */
        float*   d_moe_up_amax      = nullptr; /* [E, I] cached per-row max(|w|) */
        float*   d_moe_down_amax    = nullptr; /* [E, H] cached per-row max(|w|) */
        BeMatrix sh_gate, sh_up, sh_down;

        /* Optional Zero-Overhead Strata NVMe Expert Offload state (inactive when VRAM-resident!) */
        bool     strata_offloaded = false;
        uint32_t strata_layer_idx = 0u;
        bloodengine::spark::hy41::Hy41StrataSlotLayout strata_layout{};

        /* Post-MLP Sandwich Norm (`post_fc2_norm` on L0, `combine_output_norm` on L1..41) */
        float*         d_post_mlp_norm      = nullptr; /* [D] */
        __nv_bfloat16* d_post_mlp_norm_bf16 = nullptr; /* [D] BF16 */
    };
    std::vector<Layer> layers;

    /* Real 119 GiB NVMe / VRAM Engram (`L = 1, 11, 21, 31`) */
    struct EngramSlot {
        bool     active        = false;
        uint32_t layer_id      = 0u;
        int64_t  primes[16]{};
        Hy41EngramShardReader reader;
        float*   d_head_norms  = nullptr; /* [16, 96] */
        BeMatrix value_proj;              /* [3072, 1536] */
        BeMatrix key_projs[4];            /* 4 x [3072, 1536] */
        bloodengine::spark::hy41::Hy41DenseWeight vk_dw;       /* Fused [5*3072, 1536] */
        bloodengine::spark::hy41::Hy41DenseWeight vk_shard_dw; /* TP K-sharded [5*3072, 1536/tp_ws] for M<=16! */
        float*   d_val_b       = nullptr; /* optional bias preserved when vk_dw frees BeMatrix */
        float*   d_key_b[4]{};
        float*   d_norm_key    = nullptr; /* [4, 3072] */
        float*   d_norm_query  = nullptr; /* [4, 3072] */
        float*   d_pre_gamma   = nullptr; /* [3072] */
        float*   d_hc_scales   = nullptr; /* [4, 3072] */
    };
    EngramSlot           engram[4];
    bool                 any_engram_active = false;
    std::vector<int32_t> engram_lookup;     /* [120832] compressed token map */
    std::vector<int32_t> eng_tok_history;   /* exact rollback-safe token history */

    /* Native Inline Zero-KV DFly2.1 Drafter (`model.dfly_layers.*`) */
    struct DflyLayer {
        uint32_t inter_loc = 0u;
        float*   d_in_norm        = nullptr;
        float*   d_post_attn_norm = nullptr;
        BeMatrix q_a_proj;
        float*   d_q_a_norm       = nullptr;
        BeMatrix q_b_proj;
        BeMatrix kv_a_proj;
        float*   d_kv_a_norm      = nullptr;
        __nv_bfloat16* d_w_uk_bf16 = nullptr;
        __nv_bfloat16* d_w_uv_bf16 = nullptr;
        uint8_t*       d_w_uk_fp8  = nullptr;
        __nv_bfloat16* d_w_uk_sc   = nullptr;
        uint8_t*       d_w_uv_fp8  = nullptr;
        __nv_bfloat16* d_w_uv_sc   = nullptr;
        BeMatrix linear_gate;
        float*   d_sinks          = nullptr;
        BeMatrix o_proj;
        float*   d_post_proj_norm = nullptr;
        BeMatrix gate_proj, up_proj, down_proj;
        float*   d_post_mlp_norm  = nullptr;
        bool     has_linear_gate  = false;
        bool     exl3_gu_same_su  = false;
        /* Wave 6B INT4-g32 DP4A fused projections */
        bloodengine::spark::hy41::Hy41Int4G32Weight qkvl_i4;
        bloodengine::spark::hy41::Hy41Int4G32Weight q_b_i4;
        bloodengine::spark::hy41::Hy41Int4G32Weight o_proj_i4;
        bloodengine::spark::hy41::Hy41Int4G32Weight gu_i4;
        bloodengine::spark::hy41::Hy41Int4G32Weight dn_i4;
    };
    struct DflyState {
        bool     loaded        = false;
        bool     has_fusion    = false;
        bool     fuse012       = false;
        bool     has_lc        = false;
        bool     lc_is_swiglu  = false;
        bool     lc_has_vocab  = false;
        bool     has_conf      = false;
        uint32_t num_layers    = 0u;
        uint32_t h_start       = 0u;
        uint32_t h_loc         = 32u;
        uint32_t lc_rank       = bloodengine::spark::hy41::kDflyLcRank;
        uint32_t lc_inter      = bloodengine::spark::hy41::kDflyLcInter;
        uint32_t conf_lc_rank  = 0u;
        int32_t  mask_token_id = bloodengine::spark::hy41::kDflyMaskTokId;
        float    conf_thresh   = 0.50f; /* trained DFly2.1 confidence_head early exit (BE_DFLY_CONF_THRESH=0 disables) */
        float    cum_stop      = 0.30f; /* TP=1 adaptive cumulative survival stop (BE_DFLY_CUM_STOP=0 disables) */
        bool     enable_sam      = true;  /* zero-cost O(1) 4-gram hash SAM fast-path (BE_DFLY_SAM=0 disables) */
        bool     is_nvfp4_moe    = false; /* true when target routed MoE is NVFP4 (calibrates Rule-0 utility slope) */
        uint32_t sam_min_match   = 4u;
        uint32_t sam_burst_k     = 10u;
        float    ema_acc_rate    = 0.50f;
        uint32_t prev_prop_pos   = UINT32_MAX;
        bool     prev_prop_sam   = false;
        uint32_t cur_draft_k     = 4u;    /* Rule-0 adaptive draft depth ladder (base 4 <-> kDflyMaxDraft=7!) */
        uint32_t full_acc_streak = 0u;
        uint32_t prev_prop_k     = 0u;
        bloodengine::spark::hy41::Hy41FastSuffixDrafter sam;
        std::vector<int32_t> sam_clean_hist;
        int32_t  image_token_id  = -1;
        int32_t  video_token_id  = -1;
        uint32_t target_layers[5] = {25u, 29u, 33u, 37u, 41u};

        bool is_media_placeholder(int32_t t) const noexcept {
            return (image_token_id >= 0 && t == image_token_id) ||
                   (video_token_id >= 0 && t == video_token_id);
        }

        void clear_topk_state() noexcept {
            std::memset(last_topk_rows, 0, sizeof(last_topk_rows));
            std::memset(last_topk_start_pos, 0, sizeof(last_topk_start_pos));
        }

        /* `mtp_fusion` */
        float*   d_enorm  = nullptr;
        float*   d_hnorm  = nullptr;
        BeMatrix eh_proj;
        bloodengine::spark::hy41::Hy41Int4G32Weight eh_proj_i4;
        float*   d_gate0  = nullptr;
        float*   d_gate1  = nullptr;
        float*   d_gate2  = nullptr;

        /* 5 MLA+MLP layers & final norm */
        std::vector<DflyLayer> layers;
        float*   d_final_norm = nullptr;

        /* `logit_correction` */
        float*   d_lc_hnorm      = nullptr; /* [D] */
        float*   d_lc_enorm      = nullptr; /* [D] */
        BeMatrix lc_gate_proj;              /* SwiGLU: [lc_inter, 2*D] or 2-layer fc1 [lc_inter, 2*D] */
        BeMatrix lc_up_proj;                /* SwiGLU: [lc_inter, 2*D] */
        uint8_t*       d_lc_gate_fp8 = nullptr; /* FP8-g32 quantized lc_gate_proj (2x less DRAM!) */
        __nv_bfloat16* d_lc_gate_sc  = nullptr;
        uint8_t*       d_lc_up_fp8   = nullptr; /* FP8-g32 quantized lc_up_proj (2x less DRAM!) */
        __nv_bfloat16* d_lc_up_sc    = nullptr;
        uint8_t*       d_lm_fp8      = nullptr; /* FP8-g32 draft-only LM head copy */
        __nv_bfloat16* d_lm_sc       = nullptr;
        uint32_t       lm_fp8_n      = 0u;
        /* Wave 6B INT4-g32 DP4A LC + draft-only LM head */
        bloodengine::spark::hy41::Hy41Int4G32Weight lc_gu_h_i4; /* [2*lc_inter, D] */
        bloodengine::spark::hy41::Hy41Int4G32Weight lc_gu_e_i4; /* [2*lc_inter, D] */
        bloodengine::spark::hy41::Hy41Int4G32Weight lc_down_i4; /* [lc_rank, lc_inter] */
        bloodengine::spark::hy41::Hy41Int4G32Weight lm_head_i4; /* [v_loc, D] */
        bloodengine::spark::hy41::Hy41Int4ActScratch i4_sc;
        float*         d_qkvl        = nullptr; /* [8, 1600 + h_loc*256] */
        float*         d_mlp_gu      = nullptr; /* [8, 2*max_inter_loc] */
        float*         d_lc_h_gu     = nullptr; /* [8, 2*lc_inter] */
        float*         d_lc_e_gu     = nullptr; /* [2*lc_inter] */
        BeMatrix lc_down_proj;              /* [lc_rank, lc_inter] (or direct [lc_rank, 2*D]) */
        BeMatrix lc_out_proj;               /* either [V_loc, lc_rank] (lc_has_vocab) or [D, lc_rank] */
        float*   d_lc_slot_scale = nullptr; /* [>= 7] nullable */
        float*   d_lc_out_row_l2 = nullptr; /* [v_loc] F32 precomputed row L2 norms for Cauchy-Schwarz pruning */

        /* `confidence_head` */
        float*   d_conf_w = nullptr;        /* [D + conf_lc_rank] */
        float*   d_conf_b = nullptr;        /* [1] nullable */

        /* Saved target DSA sparse topk_tokens for `{25,29,33,37,41}` (up to 16 verify rows) */
        int32_t* d_last_topk[5]{};          /* each [16, 2048] */
        uint32_t last_topk_start_pos[5]{};
        uint32_t last_topk_rows[5]{};

        /* Fixed compact GPU scratch for W <= 8 draft block & shared KV (max 2056 rows) */
        int32_t*       d_ids             = nullptr; /* [8] */
        int32_t*       d_prev_id         = nullptr; /* [1] */
        float*         d_h               = nullptr; /* [8, D] */
        float*         d_h_norm          = nullptr; /* [8, D] */
        float*         d_xnorm           = nullptr; /* [8, D] */
        float*         d_branch          = nullptr; /* [8, D] */
        float*         d_cat             = nullptr; /* [8, 2*D] */
        float*         d_eh              = nullptr; /* [3, D] */
        float*         d_prev_emb        = nullptr; /* [D] */
        float*         d_q_a             = nullptr; /* [8, 1024] */
        float*         d_q_b             = nullptr; /* [8, h_loc*256] */
        float*         d_q_abs           = nullptr; /* [8, h_loc*512] */
        float*         d_q_pe            = nullptr; /* [8, h_loc*64] */
        float*         d_kv_a            = nullptr; /* [8, 576] */
        float*         d_blk_ckv_f32     = nullptr; /* [8, 512] */
        float*         d_blk_kpe_f32     = nullptr; /* [8, 64] */
        __nv_bfloat16* d_blk_ckv_scratch = nullptr; /* [8, 512] ring scratch */
        __nv_bfloat16* d_blk_kpe_scratch = nullptr; /* [8, 64]  ring scratch */
        void*          d_shared_ckv      = nullptr; /* [2056, 512] */
        float*         d_shared_ckv_sc   = nullptr; /* [2056, 16] */
        void*          d_shared_kpe      = nullptr; /* [2056, 64] */
        float*         d_shared_kpe_sc   = nullptr; /* [2056, 2] */
        int32_t*       d_attn_ids        = nullptr; /* [8, 2056] */
        float*         d_out_lat         = nullptr; /* [8, h_loc*512] */
        float*         d_attn_gate       = nullptr; /* [8, h_loc*256] */
        float*         d_attn_out        = nullptr; /* [8, h_loc*256] */
        float*         d_mlp_gate        = nullptr; /* [8, max_inter_loc] */
        float*         d_mlp_up          = nullptr; /* [8, max_inter_loc] */
        float*         d_mlp_act         = nullptr; /* [8, max_inter_loc] */
        float*         d_lc_mid          = nullptr; /* [lc_inter] */
        float*         d_lc_mid2         = nullptr; /* [lc_inter] */
        float*         d_lc_feat         = nullptr; /* [lc_rank] */
        float*         d_lc_delta_h      = nullptr; /* [D] */
        float*         d_lc_h_normed     = nullptr; /* [7, D] */
        float*         d_lc_h_gate       = nullptr; /* [7, lc_inter] */
        float*         d_lc_h_up         = nullptr; /* [7, lc_inter] */
        float*         d_prev_emb_n      = nullptr; /* [D] */
        float*         d_lc_bound        = nullptr; /* [4] */
        float*         d_lc_cta_val      = nullptr; /* [256] */
        int32_t*       d_lc_cta_idx      = nullptr; /* [256] */
        int32_t*       d_draft_out       = nullptr; /* [8] */
        int32_t*       h_draft_out_pin   = nullptr; /* pinned [8] */
        float*         h_conf_pin        = nullptr; /* pinned [8] */
        float*         d_conf_p          = nullptr; /* [7] */
        uint32_t       max_inter_loc     = 0u;
    };
    DflyState dfly;

    /* Target post-`model.norm.weight` hidden state cache for DFly2.1 `fuse012` (rollback-safe!) */
    float*   d_last_h_post_norm   = nullptr; /* [D] */
    float*   d_verify_h_post_norm = nullptr; /* [16, D] */
    uint32_t last_fwd_start_pos   = 0u;
    uint32_t last_fwd_M           = 0u;
    uint32_t last_h_pos           = UINT32_MAX;

    /* Dynamic M_pad-aligned runtime scratch buffers */
    uint32_t scratch_m_cap   = 0u;
    uint32_t work_a_stride   = 0u;
    uint32_t work_b_stride   = 0u;
    __nv_bfloat16* d_H       = nullptr; /* [M_pad, 4, D] BF16 (2x less residual DRAM bandwidth!) */
    float*   d_post_a        = nullptr; /* [M_pad, 4] */
    float*   d_post_b        = nullptr; /* [M_pad, 4] */
    float*   d_ihc_partial   = nullptr; /* [M_pad, 9, (D+127)/128] Multi-CTA Super-iHC scratch */
    int32_t* d_ihc_done      = nullptr; /* [1] zero-init auto-reset CTA barrier */
    float*   d_xnorm         = nullptr; /* [M_pad, D] */
    float*   d_branch        = nullptr; /* [M_pad, D] */
    float*   d_q_a           = nullptr; /* [M_pad, 1024] */
    float*   d_kv_a          = nullptr; /* [M_pad, 576] */
    float*   d_q_pe          = nullptr; /* [M_pad, max_h_loc*64] */
    float*   d_attn_buf0     = nullptr; /* [M_pad, max(max_h_loc*256, dense_inter_loc)] */
    float*   d_attn_buf1     = nullptr; /* [M_pad, 1600 + max_h_loc*256] (fused qkvl / attn_gate) */
    float*   d_work_a        = nullptr; /* [M_pad, work_a_stride] */
    float*   d_work_b        = nullptr; /* [M_pad, work_b_stride] */
    float*   d_ktok_tmp      = nullptr; /* [16, 128] CUDA-Graph DSA token_key staging */
    float*   d_mla_split     = nullptr; /* [16, max_h_loc, 16, 516] Multi-CTA Split-KV scratch */

    /* DCP (dcp_size > 1) lazy scratch: 0 bytes allocated when dcp_size <= 1! */
    static constexpr uint32_t kDcpChunkM = 32u;
    float*   d_dcp_q_pad     = nullptr; /* [dcp_m_cap, dcp_dsa_h_max, 576] */
    float*   d_dcp_q_all     = nullptr; /* [tp_ws, dcp_m_cap, dcp_dsa_h_max, 576] */
    float*   d_dcp_pkt_loc   = nullptr; /* [dcp_m_cap, dcp_dsa_h_max, 514] */
    float*   d_dcp_pkt_all   = nullptr; /* [tp_ws, dcp_m_cap, dcp_dsa_h_max, 514] */
    float*   d_dcp_ktok_tmp  = nullptr; /* [dcp_ktok_cap, 128] */
    uint32_t dcp_m_cap       = 0u;
    uint32_t dcp_ktok_cap    = 0u;

    bool ensure_dcp_scratch(uint32_t M) {
        namespace hy = bloodengine::spark::hy41;
        if (dcp_size <= 1u) return true;
        const uint32_t h_max  = (dcp_dsa_h_max > 0u) ? dcp_dsa_h_max : max_h_loc;
        const uint32_t m_need = std::min<uint32_t>(std::max<uint32_t>(M, 16u), kDcpChunkM);
        if (m_need <= dcp_m_cap && d_dcp_q_pad && d_dcp_q_all && d_dcp_pkt_loc && d_dcp_pkt_all) return true;
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_dcp_q_pad); cf(d_dcp_q_all); cf(d_dcp_pkt_loc); cf(d_dcp_pkt_all);
        dcp_m_cap = 0u;
        const size_t q_loc_el   = static_cast<size_t>(m_need) * h_max * hy::kKvADim;
        const size_t q_all_el   = static_cast<size_t>(tp_ws) * q_loc_el;
        const size_t pkt_loc_el = static_cast<size_t>(m_need) * h_max * 514ULL;
        const size_t pkt_all_el = static_cast<size_t>(tp_ws) * pkt_loc_el;
        if (cudaMalloc(&d_dcp_q_pad,   q_loc_el   * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_dcp_q_all,   q_all_el   * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_dcp_pkt_loc, pkt_loc_el * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_dcp_pkt_all, pkt_all_el * sizeof(float)) != cudaSuccess) {
            cf(d_dcp_q_pad); cf(d_dcp_q_all); cf(d_dcp_pkt_loc); cf(d_dcp_pkt_all);
            return false;
        }
        dcp_m_cap = m_need;
        return true;
    }

    bool ensure_dcp_ktok_scratch(uint32_t M) {
        namespace hy = bloodengine::spark::hy41;
        if (dcp_size <= 1u) return true;
        const uint32_t need = std::max<uint32_t>(M, 16u);
        if (need <= dcp_ktok_cap && d_dcp_ktok_tmp != nullptr) return true;
        if (d_dcp_ktok_tmp) { cudaFree(d_dcp_ktok_tmp); d_dcp_ktok_tmp = nullptr; }
        dcp_ktok_cap = 0u;
        if (cudaMalloc(&d_dcp_ktok_tmp, static_cast<size_t>(need) * hy::kIdxHeadDim * sizeof(float)) != cudaSuccess) {
            d_dcp_ktok_tmp = nullptr;
            return false;
        }
        dcp_ktok_cap = need;
        return true;
    }
    uint32_t mla_fp8_cap     = 0u;      /* lazy packed FP8 KV rows for m16n8k32 FlashMLA prefill */
    uint8_t* d_mla_fp8_kv    = nullptr; /* [mla_fp8_cap, 576] E4M3 */
    float2*  d_mla_fp8_sc    = nullptr; /* [mla_fp8_cap] (nope_sc, rope_sc) */

    /* Wave 10E-V3 DSA Prefill cuBLASLt Strided-Batched TC scratch (56 MiB reusable!) */
    __nv_bfloat16* d_dsa_w_bf16 = nullptr; /* [32, 256, 512] BF16 (8 MiB) */
    __nv_bfloat16* d_dsa_tc_tmp = nullptr; /* [32, 1024, 768] BF16 (48 MiB) */
    static constexpr uint32_t kDsaTcChunkM = 1024u;

    /* Wave 10A MXFP8 cuBLASLt workspace + Dedicated Blackwell NVFP4 / JANGH2 LatentMoE scratch */
    bloodengine::spark::hy41::Hy41MxFp8Workspace   mx_ws;
    bloodengine::spark::hy41::Hy41Nvfp4MoeScratch  nvfp4_sc;
    bloodengine::spark::hy41::Hy41Jangh2MoeScratch jangh2_sc;

    /* Optional Opt-In Strata 3-Tier NVMe Expert Pager (0 overhead when VRAM-resident!) */
    bool     strata_enabled       = false;
    uint32_t strata_lookahead     = 2u;
    uint32_t strata_num_layers    = 0u;
    bool     strata_prefill_dirty = false;
    bloodengine::spark::strata_gpu::SparkStrataGpuPool strata_pool;
    std::vector<uint32_t> strata_prefill_hist;
    int32_t* h_strata_route_ids   = nullptr;
    size_t   h_strata_route_cap   = 0u;
    std::vector<uint32_t> strata_eids_tmp;

    bool ensure_strata_host_route_ids(size_t need) {
        if (need <= h_strata_route_cap && h_strata_route_ids != nullptr) return true;
        if (h_strata_route_ids) { cudaFreeHost(h_strata_route_ids); h_strata_route_ids = nullptr; h_strata_route_cap = 0u; }
        const size_t cap = std::max<size_t>(need, 4096ULL);
        if (cudaHostAlloc(&h_strata_route_ids, cap * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
            h_strata_route_ids = nullptr;
            return false;
        }
        h_strata_route_cap = cap;
        return true;
    }

    bool fill_strata_telemetry(be_strata_telemetry_v2_t* out_tel) const {
        if (!strata_enabled || !out_tel) return false;
        const auto st = strata_pool.telemetry();
        std::memset(out_tel, 0, sizeof(*out_tel));
        out_tel->vram_pool_bytes      = st.vram_pool_bytes;
        out_tel->staging_ring_bytes   = st.staging_ring_bytes;
        out_tel->ram_tier_bytes       = st.ram_tier_bytes;
        out_tel->lookups              = st.lookups;
        out_tel->vram_hits            = st.vram_hits;
        out_tel->prefetch_hits        = st.prefetch_hits;
        out_tel->nvme_misses          = st.nvme_misses;
        out_tel->nvme_read_bytes      = st.nvme_read_bytes;
        out_tel->l1_prefetches_enq    = st.l1_prefetches_enq;
        out_tel->l2_prefetches_enq    = st.l2_prefetches_enq;
        out_tel->prefill_warmed_slots = st.prefill_warmed_slots;
        out_tel->num_vram_slots       = st.num_vram_slots;
        out_tel->offload_active       = 1u;
        out_tel->read_amp             = st.read_amp;
        return true;
    }

    bool run_nvfp4_strata_moe_bf16(
        be_engine* e,
        const Layer& L,
        const __nv_bfloat16* d_lat_in_b,
        const int32_t* d_route_ids,
        const float* d_route_w,
        __nv_bfloat16* d_lat_out_b,
        uint32_t M)
    {
        namespace hy = bloodengine::spark::hy41;
        using namespace bloodengine::spark::strata_gpu;
        if (!strata_enabled || !L.strata_offloaded || M == 0u) return false;
        const size_t total_mk = static_cast<size_t>(M) * top_k;
        if (!ensure_strata_host_route_ids(total_mk)) return false;
        cudaMemcpyAsync(h_strata_route_ids, d_route_ids, total_mk * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, e->stream);
        cudaStreamSynchronize(e->stream);

        if (M > 1u) {
            const size_t hbase = static_cast<size_t>(L.strata_layer_idx) * num_experts;
            for (size_t i = 0u; i < total_mk; ++i) {
                const int32_t eid = h_strata_route_ids[i];
                if (eid >= 0 && static_cast<uint32_t>(eid) < num_experts && (hbase + static_cast<uint32_t>(eid)) < strata_prefill_hist.size()) {
                    strata_prefill_hist[hbase + static_cast<uint32_t>(eid)]++;
                    strata_prefill_dirty = true;
                }
            }
        } else if (strata_prefill_dirty) {
            (void)strata_pool.warm_from_prefill(strata_prefill_hist, e->stream);
            std::fill(strata_prefill_hist.begin(), strata_prefill_hist.end(), 0u);
            strata_prefill_dirty = false;
        }

        uint32_t m0 = 0u;
        while (m0 < M) {
            uint32_t mc = std::min<uint32_t>(M - m0, 16u);
            while (mc >= 1u) {
                const size_t sub_mk = static_cast<size_t>(mc) * top_k;
                strata_eids_tmp.resize(sub_mk);
                for (size_t i = 0u; i < sub_mk; ++i) {
                    const int32_t eid = h_strata_route_ids[static_cast<size_t>(m0) * top_k + i];
                    strata_eids_tmp[i] = (eid >= 0 && static_cast<uint32_t>(eid) < num_experts) ? static_cast<uint32_t>(eid) : 0u;
                }
                const SparkStrataResolveResult rr = strata_pool.resolve_layer_batch(
                    L.strata_layer_idx, strata_eids_tmp.data(), mc, top_k, e->stream);
                if (rr.status == -10 && mc > 1u) {
                    mc = std::max<uint32_t>(1u, mc >> 1u);
                    continue;
                }
                if (rr.status != 0 || rr.d_active_ptrs == nullptr) return false;
                e->cur_launches += hy::launch_hy41_nvfp4_strata_moe_bf16(
                    d_lat_in_b + static_cast<size_t>(m0) * latent_dim,
                    rr.d_active_ptrs,
                    d_route_w + static_cast<size_t>(m0) * top_k,
                    L.strata_layout,
                    nvfp4_sc.d_mid,
                    d_lat_out_b + static_cast<size_t>(m0) * latent_dim,
                    mc, clamp_limit, e->stream);
                break;
            }
            m0 += mc;
        }
        return true;
    }

    /* Lazy Unabsorbed SWA BF16 TC Prefill scratch (allocated ONLY when M >= 64) */
    uint32_t       swa_unabs_m_cap  = 0u;
    uint32_t       swa_unabs_kv_cap = 0u;
    float*         d_swa_ckv_f32    = nullptr; /* [kv_cap, 512] */
    __nv_bfloat16* d_swa_ckv_bf16   = nullptr; /* [kv_cap, 512] BF16 */
    __nv_bfloat16* d_swa_kpe_bf16   = nullptr; /* [kv_cap, 64] */
    __nv_bfloat16* d_swa_q_bf16     = nullptr; /* [m_cap, max_h_loc*256] */
    __nv_bfloat16* d_swa_knope_bf16 = nullptr; /* [kv_cap, max_h_loc*192] */
    __nv_bfloat16* d_swa_v_bf16     = nullptr; /* [kv_cap, max_h_loc*256] */

    /* Wave 10E-V2 Sequence-Parallel DP-Prefill state & scratch (TP >= 2 only) */
    bool           dp_prefill_ready   = false;
    uint32_t       dp_m_loc_cap       = 0u;
    uint32_t       dp_m_pad_cap       = 0u;
    uint32_t       dp_swa_kv_cap      = 0u;
    uint32_t       dp_swa_q_cap       = 0u;
    int32_t*       d_dp_ids_loc       = nullptr;
    uint8_t*       d_dp_eng_mask      = nullptr;
    __nv_bfloat16* d_dp_qkvl          = nullptr;
    __nv_bfloat16* d_dp_attn_out      = nullptr;
    __nv_bfloat16* d_dp_work0         = nullptr;
    __nv_bfloat16* d_dp_work1         = nullptr;
    __nv_bfloat16* d_dp_q_pe          = nullptr;
    __nv_bfloat16* d_dp_ckv_loc       = nullptr;
    __nv_bfloat16* d_dp_kpe_loc       = nullptr;
    float*         d_dp_ix_ktok_loc   = nullptr;
    uint8_t*       d_dp_pack_loc      = nullptr;
    uint8_t*       d_dp_pack_all      = nullptr;
    __nv_bfloat16* d_dp_lat_loc       = nullptr;
    __nv_bfloat16* d_dp_lat_all       = nullptr;
    int32_t*       d_dp_route_ids_loc = nullptr;
    float*         d_dp_route_w_loc   = nullptr;
    __nv_bfloat16* d_dp_swa_ckv       = nullptr;
    __nv_bfloat16* d_dp_swa_kpe       = nullptr;
    __nv_bfloat16* d_dp_swa_q         = nullptr;
    __nv_bfloat16* d_dp_swa_knope     = nullptr;
    __nv_bfloat16* d_dp_swa_v         = nullptr;

    /* Wave 10A/10E Target & DFly2.1 CUDA Graphs + Device Metadata + Batched 12-CTA DSA Rollback */
    struct TargetGraphKey {
        uint32_t M;
        uint8_t  use_sparse;
        uint8_t  compute_logits;
        uint8_t  ssd_engram_mask;
        uint8_t  cert_head;
        bool operator==(const TargetGraphKey& o) const {
            return M == o.M && use_sparse == o.use_sparse &&
                   compute_logits == o.compute_logits && ssd_engram_mask == o.ssd_engram_mask &&
                   cert_head == o.cert_head;
        }
    };
    struct TargetGraphKeyHash {
        size_t operator()(const TargetGraphKey& k) const {
            return (static_cast<size_t>(k.M) << 7u) |
                   (static_cast<size_t>(k.cert_head) << 6u) |
                   (static_cast<size_t>(k.use_sparse) << 5u) |
                   (static_cast<size_t>(k.compute_logits) << 4u) |
                   static_cast<size_t>(k.ssd_engram_mask);
        }
    };
    uint32_t graph_scratch_rows = 16u;
    struct TargetGraphBundle {
        uint32_t num_segs = 0u; /* 1 (VRAM/Full-RAM/Off), 3 (TP=2 Partial-RAM [0,1,0,1]), or 5 (All-SSD) */
        int32_t  split_slots[4] = {-1, -1, -1, -1};
        cudaGraphExec_t execs[5]{};
    };
    struct DflyGraphKey {
        uint32_t W;
        uint8_t  run_conf;
        uint8_t  pad[3];
        bool operator==(const DflyGraphKey& o) const { return W == o.W && run_conf == o.run_conf; }
    };
    struct DflyGraphKeyHash {
        size_t operator()(const DflyGraphKey& k) const {
            return (static_cast<size_t>(k.W) << 1u) | static_cast<size_t>(k.run_conf);
        }
    };
    std::unordered_map<TargetGraphKey, TargetGraphBundle, TargetGraphKeyHash> target_graphs;
    std::unordered_map<DflyGraphKey, cudaGraphExec_t, DflyGraphKeyHash>       dfly_graphs;

    /* Wave 26B Pass 2C: Multi-Slot Ragged-KV Batched Decode State (B=1..16, CUDA-Graph Captured, 0-ULP Solo==Batch!) */
    struct BatchState {
        static constexpr uint32_t kMaxSlots = 16u;
        uint32_t slot_cap     = 0u;
        uint32_t slot_row_cap = 0u;
        std::vector<void*>  d_ckv;
        std::vector<float*> d_ckv_sc;
        std::vector<void*>  d_kpe;
        std::vector<float*> d_kpe_sc;
        int32_t* d_ids       = nullptr;
        int32_t* d_pos       = nullptr;
        int32_t* d_slots     = nullptr;
        int32_t* h_ids_pin   = nullptr;
        int32_t* h_pos_pin   = nullptr;
        int32_t* h_slots_pin = nullptr;
        int32_t* h_out_pin   = nullptr;
        std::vector<int32_t> slot_hist[kMaxSlots];
        uint32_t             slot_len[kMaxSlots]{};
        std::unordered_map<uint32_t, TargetGraphBundle> graphs;
    } batch;

    bloodengine::spark::hy41::Hy41GraphStepMeta*   h_meta_pin      = nullptr;
    bloodengine::spark::hy41::Hy41GraphStepMeta*   d_meta          = nullptr;
    bloodengine::spark::hy41::Hy41DflyGraphMeta*   h_dfly_meta_pin = nullptr;
    bloodengine::spark::hy41::Hy41DflyGraphMeta*   d_dfly_meta     = nullptr;
    int32_t*                                       h_graph_ids_pin = nullptr; /* pinned [16] */
    int32_t*                                       d_graph_ids     = nullptr; /* device [16] */
    int32_t*                                       h_dfly_ids_pin  = nullptr; /* pinned [8] */
    uint8_t*                                       h_eng_mask_pin  = nullptr; /* pinned [16] */
    uint32_t*                                      h_eng_rows_pin[4]{};       /* pinned [16*16] per slot */
    uint32_t*                                      d_eng_rows_slot[4]{};      /* device [16*16] per slot */
    bloodengine::spark::hy41::Hy41RollbackDsaDesc* h_rb_descs_pin  = nullptr; /* pinned [16] */
    bloodengine::spark::hy41::Hy41RollbackDsaDesc* d_rb_descs      = nullptr; /* device [16] */
    std::vector<uint32_t>                          dsa_layer_ids;
    uint32_t                                       last_seq_len    = 0u;
    uint32_t                                       solo_owner_slot = UINT32_MAX;
    uint32_t                                       solo_owner_len  = 0u;

    /* Lazily allocated DSA sparse scratch (only allocated when context >= 2048) */
    uint32_t dsa_m_cap        = 0u;
    uint32_t dsa_score_stride = 0u;
    float*   d_q_ix           = nullptr; /* [M_pad, 2048] */
    float*   d_w_ix           = nullptr; /* [M_pad, 16] */
    int32_t* d_topk_toks      = nullptr; /* [M_pad, 2048] */
    float*   d_dsa_scores     = nullptr; /* [M_pad, dsa_score_stride] when g_total > 511 */

    /* Engram dynamic staging buffers + 4-thread cross-layer async io_uring prefetch pool */
    bloodengine::spark::hy41::Hy41EngramAsyncPool engram_pool;
    uint32_t       eng_m_cap         = 0u;
    uint32_t*      d_eng_rows        = nullptr; /* [M, 16] */
    uint8_t*       d_eng_mask        = nullptr; /* [M] */
    __nv_bfloat16* d_eng_bf16        = nullptr; /* [M, 16*96] */
    std::vector<uint32_t> h_eng_rows[4];
    std::vector<uint8_t>  h_eng_mask;
    uint16_t*      h_eng_bf16_pin[4][2]{}; /* double-buffered pinned host staging [M, 1536] per Engram slot */
    uint8_t        eng_cur_buf[4]{};       /* active buffer index (0 or 1) per Engram slot */

    /* A long prompt is read in parts without a wait between them. The GPU copies pinned staging only when it gets
     * there, so the host must not write it again before that copy is done. */
    struct StagingUse {
        cudaEvent_t done    = nullptr;
        bool        pending = false;
        void copied(cudaStream_t stream) {
            if (!done && cudaEventCreateWithFlags(&done, cudaEventDisableTiming) != cudaSuccess) done = nullptr;
            pending = done && cudaEventRecord(done, stream) == cudaSuccess;
            if (!pending) cudaStreamSynchronize(stream);
        }
        void wait() {
            if (pending) cudaEventSynchronize(done);
            pending = false;
        }
        void free() {
            wait();
            if (done) cudaEventDestroy(done);
            done = nullptr;
        }
    };
    StagingUse eng_staging_use[4][2]; /* h_eng_bf16_pin[s][b] */
    struct EngPresub {
        bool     valid      = false;
        uint32_t pos        = 0u;
        uint32_t W          = 0u;
        int32_t  ids[16]{};
        uint8_t  ssd_mask   = 0u;
        int32_t  first_slot = -1;
        bool     inflight[4]{};
    } eng_presub;

    void drain_presub_engram() {
        if (!eng_presub.valid) return;
        for (uint32_t s = 0u; s < 4u; ++s) {
            if (eng_presub.inflight[s]) {
                engram_pool.wait(s);
                eng_presub.inflight[s] = false;
            }
        }
        eng_presub.valid      = false;
        eng_presub.first_slot = -1;
        eng_presub.ssd_mask   = 0u;
        eng_presub.W          = 0u;
    }

    void submit_next_ssd_engram(uint32_t after_slot, uint32_t M, bool* inflight_arr) {
        namespace hy = bloodengine::spark::hy41;
        if (!inflight_arr) return;
        for (uint32_t ns = after_slot + 1u; ns < hy::kNumEngramLayers; ++ns) {
            if (!engram[ns].active) continue;
            if (engram[ns].reader.d_vram != nullptr || eng_slot_ram[ns]) continue;
            if (eng_owner[ns] >= 0 && eng_owner[ns] != static_cast<int>(tp_rank)) continue;
            if (inflight_arr[ns]) return; /* already submitted */
            const uint32_t* rsrc = (M <= 16u && h_eng_rows_pin[ns]) ? h_eng_rows_pin[ns] : h_eng_rows[ns].data();
            const uint8_t nb = static_cast<uint8_t>(eng_cur_buf[ns] ^ 1u);
            eng_staging_use[ns][nb].wait();
            eng_cur_buf[ns] = nb;
            engram_pool.submit(ns, &engram[ns].reader, rsrc,
                               static_cast<size_t>(M) * hy::kEngramHeads, h_eng_bf16_pin[ns][nb]);
            inflight_arr[ns] = true;
            return; /* 1 SSD slot in flight at a time -> 0 NVMe queue contention! */
        }
    }

    void presubmit_engram_for_verify(uint32_t pos, int32_t anchor_tok, const std::vector<int32_t>& draft) {
        namespace hy = bloodengine::spark::hy41;
        drain_presub_engram();
        if (!any_engram_active) return;
        const uint32_t W = 1u + static_cast<uint32_t>(draft.size());
        if (W == 0u || W > 16u || eng_m_cap < W || !h_eng_mask_pin) return;

        int32_t ids[16];
        ids[0] = anchor_tok;
        for (uint32_t i = 0u; i + 1u < W; ++i) ids[i + 1u] = draft[i];

        const int32_t t_m2 = (pos >= 2u && (pos - 2u) < eng_tok_history.size()) ? eng_tok_history[pos - 2u] : hy::kEngramPadId;
        const int32_t t_m1 = (pos >= 1u && (pos - 1u) < eng_tok_history.size()) ? eng_tok_history[pos - 1u] : hy::kEngramPadId;
        auto compress_id = [&](int32_t tok) -> int64_t {
            if (!engram_lookup.empty() && tok >= 0 && static_cast<uint32_t>(tok) < engram_lookup.size()) {
                return static_cast<int64_t>(engram_lookup[static_cast<size_t>(tok)]);
            }
            if (!engram_lookup.empty() && static_cast<uint32_t>(hy::kEngramPadId) < engram_lookup.size()) {
                return static_cast<int64_t>(engram_lookup[static_cast<size_t>(hy::kEngramPadId)]);
            }
            return static_cast<int64_t>(tok);
        };
        const Hy41EngramTail eng_prev_tail{{compress_id(t_m2), compress_id(t_m1)}};

        const uint8_t* row_image_mask = build_row_image_mask(ids, W);
        uint8_t ssd_mask = 0u;
        int32_t first_ssd = -1;
        bool mask_written = false;
        for (uint32_t s = 0u; s < hy::kNumEngramLayers; ++s) {
            if (!engram[s].active) continue;
            if (!h_eng_rows_pin[s]) return;
            hy::hy41_engram_compute_rows(
                static_cast<int>(s), ids, W,
                engram_lookup.empty() ? nullptr : engram_lookup.data(),
                static_cast<uint32_t>(engram_lookup.size()),
                engram[s].primes, eng_prev_tail,
                h_eng_rows_pin[s], mask_written ? nullptr : h_eng_mask_pin,
                nullptr, nullptr, row_image_mask);
            std::memcpy(h_eng_rows[s].data(), h_eng_rows_pin[s], static_cast<size_t>(W) * hy::kEngramHeads * sizeof(uint32_t));
            mask_written = true;
            if (engram[s].reader.d_vram == nullptr && !eng_slot_ram[s]) {
                ssd_mask |= static_cast<uint8_t>(1u << s);
                if (first_ssd < 0 && (eng_owner[s] < 0 || eng_owner[s] == static_cast<int>(tp_rank))) {
                    first_ssd = static_cast<int32_t>(s);
                }
            }
        }
        if (first_ssd < 0) return;

        eng_presub.valid      = true;
        eng_presub.pos        = pos;
        eng_presub.W          = W;
        std::memcpy(eng_presub.ids, ids, static_cast<size_t>(W) * sizeof(int32_t));
        eng_presub.ssd_mask   = ssd_mask;
        eng_presub.first_slot = first_ssd;
        for (uint32_t s = 0u; s < 4u; ++s) eng_presub.inflight[s] = false;

        const uint32_t s0 = static_cast<uint32_t>(first_ssd);
        const uint8_t  b0 = static_cast<uint8_t>(eng_cur_buf[s0] ^ 1u);
        eng_staging_use[s0][b0].wait();
        eng_cur_buf[s0] = b0;
        engram_pool.submit(s0, &engram[s0].reader, h_eng_rows_pin[s0],
                           static_cast<size_t>(W) * hy::kEngramHeads, h_eng_bf16_pin[s0][b0]);
        eng_presub.inflight[s0] = true;
    }
    std::vector<int32_t>  h_ids_fallback;

    /* 3D MoE scratch (owned and freed via `frontier_free_moe3d_scratch`) */
    float*   d_moe3d_det_slots = nullptr; /* [<=2048 * 16, 1536] zero-atomic deterministic prefill down buffer */
    int32_t* d_moe3d_tok_slots = nullptr; /* [<=2048 * 16] per-token active slot list */
    int32_t* d_moe3d_tok_cnt   = nullptr; /* [<=2048] per-token active slot counter */
    size_t   cap_moe3d_det_slots = 0u;
    uint32_t cap_moe3d_det_m     = 0u;
    Moe3DScratch moe_sc{};
    bloodengine::spark::hy41::Hy41AffineFp8MoeScratch affine_fp8_sc{};
    size_t cap_rg = 0, cap_ru = 0, cap_act = 0, cap_ar = 0, cap_ut = 0, cap_ids = 0;

    /* Opt-in Wave 20C BePageKinds (BE_PAGE_KINDS=1) dual-rank fast-page arena */
    bloodengine::spark::BeWeightPool weight_pool;
    std::unordered_set<const void*>  pool_ptrs;

    /* Native EXL3 tiled prefill + fused Gate+Up+SwiGLU + grouped MoE prefill scratch */
    bloodengine::spark::exl3::Exl3TiledPrefillScratch exl3_pf_sc{};
    float*   d_exl3_xrot    = nullptr; size_t cap_exl3_xrot = 0u;
    float*   d_exl3_act     = nullptr; size_t cap_exl3_act  = 0u;
    float*   d_exl3_yh      = nullptr; size_t cap_exl3_yh   = 0u;
    float*   d_exl3_exp_x   = nullptr;
    float*   d_exl3_exp_g   = nullptr;
    float*   d_exl3_exp_u   = nullptr;
    float*   d_exl3_exp_y   = nullptr;
    int32_t* d_exl3_exp_tok = nullptr;
    float*   d_exl3_exp_wt  = nullptr;
    size_t   cap_exl3_exp_m = 0u;

    /* Wave 23 switchless 4x relay-free ReduceScatter+AllGather staging (lazy, <= 3 MiB, TP=4 only) */
    float*         d_roce_rs_tmp = nullptr;
    __nv_bfloat16* d_roce_ag_tmp = nullptr;
    size_t         cap_roce_tmp  = 0u;

    Hy41Runtime() = default;
    ~Hy41Runtime() { free_gpu(); }
    Hy41Runtime(const Hy41Runtime&) = delete;
    Hy41Runtime& operator=(const Hy41Runtime&) = delete;

    /* -------- Private Helpers -------- */

    static bool load_vec_f32_any(
        const TensorStore& ts,
        const std::vector<std::string>& names,
        float** out_d,
        uint32_t* out_len,
        uint64_t* tot_bytes,
        uint32_t start = 0u,
        uint32_t count = 0u)
    {
        for (const auto& n : names) {
            if (ts.has(n)) {
                return load_vec_f32(ts, n, out_d, out_len, tot_bytes, start, count);
            }
        }
        *out_d = nullptr;
        return false;
    }

    static bool load_vec_f32_broadcast(
        const TensorStore& ts,
        const std::vector<std::string>& names,
        uint32_t target_len,
        float** out_d,
        uint64_t& tot_bytes)
    {
        for (const auto& n : names) {
            const TensorEntry* te = ts.get(n);
            if (!te) continue;
            std::vector<uint8_t> raw;
            if (!ts.read_tensor_host(n, raw)) continue;
            uint64_t ne = 1ULL;
            for (auto d : te->shape) ne *= d;
            std::vector<float> f32(target_len, 1.0f);
            if (ne == 1ULL) {
                const float v = host_elem_to_f32(raw.data(), te->dtype, 0);
                std::fill(f32.begin(), f32.end(), v);
            } else if (ne >= target_len) {
                for (uint32_t i = 0u; i < target_len; ++i) {
                    f32[i] = host_elem_to_f32(raw.data(), te->dtype, i);
                }
            } else {
                continue;
            }
            cudaMalloc(out_d, static_cast<size_t>(target_len) * sizeof(float));
            cudaMemcpy(*out_d, f32.data(), static_cast<size_t>(target_len) * sizeof(float), cudaMemcpyHostToDevice);
            tot_bytes += static_cast<size_t>(target_len) * sizeof(float);
            return true;
        }
        *out_d = nullptr;
        return false;
    }

    /* Load `[gates, width]` hc_fn into F32 GPU buffer (auto-transposes if checkpoint stores `[width, gates]`). */
    static bool load_hc_fn_f32(
        const TensorStore& ts,
        const std::vector<std::string>& names,
        uint32_t gates,
        uint32_t width,
        float** out_d,
        uint64_t& tot_bytes)
    {
        for (const auto& n : names) {
            const TensorEntry* te = ts.get(n);
            if (!te) continue;
            if (te->shape.size() == 2 && te->shape[0] == width && te->shape[1] == gates) {
                std::vector<uint8_t> raw;
                if (!ts.read_tensor_host(n, raw)) return false;
                std::vector<float> dst(static_cast<size_t>(gates) * width);
                for (uint32_t k = 0u; k < width; ++k) {
                    for (uint32_t g = 0u; g < gates; ++g) {
                        dst[static_cast<size_t>(g) * width + k] =
                            host_elem_to_f32(raw.data(), te->dtype, static_cast<size_t>(k) * gates + g);
                    }
                }
                cudaMalloc(out_d, dst.size() * sizeof(float));
                cudaMemcpy(*out_d, dst.data(), dst.size() * sizeof(float), cudaMemcpyHostToDevice);
                tot_bytes += dst.size() * sizeof(float);
                return true;
            }
            return load_vec_f32(ts, n, out_d, nullptr, &tot_bytes);
        }
        *out_d = nullptr;
        return false;
    }

    /* Dequantize any loaded `BeMatrix [N, K]` into a dense GPU BF16 buffer `d_dst_bf16 [N, K]`. */
    static bool dequant_matrix_to_bf16_gpu(
        const BeMatrix& m,
        __nv_bfloat16* d_dst_bf16,
        cudaStream_t stream)
    {
        const size_t tot_elems = static_cast<size_t>(m.N) * m.K;
        if (tot_elems == 0ULL || !d_dst_bf16) return false;
        switch (m.kind) {
            case MAT_BF16:
                cudaMemcpyAsync(d_dst_bf16, m.d_w, tot_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream);
                return true;
            case MAT_F32:
                k_eng_f32_to_bf16<<<static_cast<unsigned>((tot_elems + 255ULL) / 256ULL), 256, 0, stream>>>(
                    reinterpret_cast<const float*>(m.d_w), d_dst_bf16, tot_elems);
                return true;
            case MAT_F16:
                bloodengine::spark::hy41_rt::k_hy41_f16_to_bf16<<<static_cast<unsigned>((tot_elems + 255ULL) / 256ULL), 256, 0, stream>>>(
                    reinterpret_cast<const __half*>(m.d_w), d_dst_bf16, tot_elems);
                return true;
            case MAT_BF12: {
                const size_t tot_g = static_cast<size_t>(m.N) * (m.K >> 3u);
                k_eng_dequant_bf12_to_bf16<<<static_cast<unsigned>((tot_g + 255ULL) / 256ULL), 256, 0, stream>>>(
                    reinterpret_cast<const uint32_t*>(m.d_w), d_dst_bf16, m.N, m.K);
                return true;
            }
            case MAT_JANG_AFFINE: {
                const bool vec8 = (m.bits == 4u || m.bits == 2u || m.bits == 8u) &&
                                  ((m.K & 7u) == 0u) && ((m.gs & 7u) == 0u);
                const size_t tot = vec8 ? (static_cast<size_t>(m.N) * (m.K >> 3u)) : tot_elems;
                k_eng_dequant_affine_to_bf16<<<static_cast<unsigned>((tot + 255ULL) / 256ULL), 256, 0, stream>>>(
                    reinterpret_cast<const uint32_t*>(m.d_w),
                    reinterpret_cast<const __nv_bfloat16*>(m.d_s),
                    reinterpret_cast<const __nv_bfloat16*>(m.d_b),
                    d_dst_bf16, m.N, m.K, m.bits, m.gs, m.wpr);
                return true;
            }
            case MAT_FP4_MICRO:
                k_eng_dequant_fp4_micro_to_bf16<<<static_cast<unsigned>((tot_elems + 255ULL) / 256ULL), 256, 0, stream>>>(
                    reinterpret_cast<const uint32_t*>(m.d_w),
                    reinterpret_cast<const uint8_t*>(m.d_s),
                    d_dst_bf16, m.N, m.K, m.bits, m.global_mult);
                return true;
            case MAT_JANGH2: {
                const size_t tot = (m.bits == 2u && (m.K & 7u) == 0u)
                    ? (static_cast<size_t>(m.N) * (m.K >> 3u)) : tot_elems;
                k_eng_dequant_jangh_to_bf16<<<static_cast<unsigned>((tot + 255ULL) / 256ULL), 256, 0, stream>>>(
                    reinterpret_cast<const uint32_t*>(m.d_w),
                    reinterpret_cast<const __half*>(m.d_s),
                    d_dst_bf16, m.N, m.K, m.bits, m.wpr);
                if (m.had_block == 32u && (m.K & 31u) == 0u) {
                    /* Un-rotate H32 right-basis: W_orig = W_had @ H32 (H32 is symmetric orthogonal) */
                    float *d_f0 = nullptr, *d_f1 = nullptr;
                    if (cudaMalloc(&d_f0, tot_elems * sizeof(float)) != cudaSuccess ||
                        cudaMalloc(&d_f1, tot_elems * sizeof(float)) != cudaSuccess) {
                        if (d_f0) cudaFree(d_f0);
                        if (d_f1) cudaFree(d_f1);
                        return false;
                    }
                    const unsigned blk = static_cast<unsigned>((tot_elems + 255ULL) / 256ULL);
                    k_eng_bf16_to_f32<<<blk, 256, 0, stream>>>(d_dst_bf16, d_f0, tot_elems);
                    k_eng_fwht32_rows<<<dim3(m.K >> 5u, m.N), 32, 0, stream>>>(d_f0, d_f1, m.N, m.K);
                    k_eng_f32_to_bf16<<<blk, 256, 0, stream>>>(d_f1, d_dst_bf16, tot_elems);
                    cudaStreamSynchronize(stream);
                    cudaFree(d_f0);
                    cudaFree(d_f1);
                }
                return true;
            }
            case MAT_MXFP8:
                k_eng_dequant_mxfp8_to_bf16<<<static_cast<unsigned>((tot_elems + 255ULL) / 256ULL), 256, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(m.d_w),
                    reinterpret_cast<const uint8_t*>(m.d_s),
                    d_dst_bf16, m.N, m.K);
                return true;
            case MAT_BLOCK_FP8:
                k_eng_dequant_block_fp8_to_bf16<<<static_cast<unsigned>((tot_elems + 255ULL) / 256ULL), 256, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(m.d_w),
                    reinterpret_cast<const float*>(m.d_s),
                    d_dst_bf16, m.N, m.K, m.bits, m.gs, 0u);
                return true;
            case MAT_NF4:
                k_eng_dequant_nf4_to_bf16<<<static_cast<unsigned>((tot_elems + 255ULL) / 256ULL), 256, 0, stream>>>(
                    reinterpret_cast<const uint32_t*>(m.d_w),
                    reinterpret_cast<const __nv_bfloat16*>(m.d_s),
                    reinterpret_cast<const float*>(m.d_b),
                    d_dst_bf16, m.N, m.K, m.gs);
                return true;
            case MAT_EXL3:
                return bloodengine::spark::exl3::launch_exl3_decode_tile_bf16(
                    reinterpret_cast<const uint16_t*>(m.d_w),
                    m.d_exl3_su, m.d_exl3_sv, d_dst_bf16,
                    m.exl3_n_pad, m.K, 0u, m.N, m.bits, m.exl3_variant,
                    stream, false) == cudaSuccess;
            default:
                return false;
        }
    }

    static inline bool hy41_load_mat_slice(
        const TensorStore& ts, const std::string& prefix,
        uint32_t r_start, uint32_t r_cnt,
        uint32_t full_K, uint32_t c_start, uint32_t c_cnt,
        uint32_t weight_mode, BeMatrix& out, uint64_t& tot_bytes,
        bool allow_bias, uint32_t tp_rank_in)
    {
        const bool bias_ok = allow_bias && ((c_cnt == full_K) || (tp_rank_in == 0u));
        return load_matrix(ts, prefix, r_cnt, full_K, 0u, 0u, 1u, weight_mode,
                           out, tot_bytes, bias_ok, r_start, {}, c_start, c_cnt);
    }

    /* Uneven-safe Block-16 cyclic vocab loader (supports TP=1/2/3/4, e.g. V=120832 on TP=3 -> {40288,40272,40272}) */
    static bool hy41_load_vocab_b16(
        const TensorStore& ts, const std::string& name,
        uint32_t full_V, uint32_t K,
        uint32_t tp_rank_in, uint32_t tp_ws_in,
        BeMatrix& out, bool& sharded_b16, uint64_t& tot_bytes)
    {
        sharded_b16 = false;
        const bool disallow_b16 = (tp_ws_in <= 1u) || ((full_V & 15u) != 0u) ||
                                  ts.has(name + ".trellis") || ts.has(name + ".jt_packed");
        if (disallow_b16) {
            return load_matrix(ts, name, full_V, K, 0u, 0u, 1u, 0u, out, tot_bytes, false);
        }
        if ((full_V % (16u * tp_ws_in)) == 0u) {
            sharded_b16 = true;
            return load_matrix(ts, name, full_V, K, 3u, tp_rank_in, tp_ws_in, 0u, out, tot_bytes, false);
        }
        const uint32_t n_loc = bloodengine::spark::hy41_rt::hy41_b16_local_rows(full_V, tp_rank_in, tp_ws_in);
        auto src_row_for = [&](uint32_t r) -> uint32_t {
            return ((((r >> 4u) * tp_ws_in + tp_rank_in) << 4u) + (r & 15u));
        };
        if (ts.has(name + ".weight") && ts.has(name + ".scales") && ts.has(name + ".biases")) {
            const TensorEntry* pw = ts.get(name + ".weight");
            const TensorEntry* ps = ts.get(name + ".scales");
            const TensorEntry* pb = ts.get(name + ".biases");
            if (pw && ps && pb && pw->dtype == "U32" && pw->shape.size() == 2 && pw->shape[0] == full_V) {
                const uint32_t wpr  = static_cast<uint32_t>(pw->shape[1]);
                const uint32_t gpr  = static_cast<uint32_t>(ps->shape[1]);
                const uint32_t bits = (wpr * 32u) / K;
                const uint32_t gs   = K / gpr;
                std::vector<uint8_t> rw, rs, rb;
                if (ts.read_tensor_host(name + ".weight", rw) &&
                    ts.read_tensor_host(name + ".scales", rs) &&
                    ts.read_tensor_host(name + ".biases", rb)) {
                    const uint32_t* sw = reinterpret_cast<const uint32_t*>(rw.data());
                    std::vector<uint32_t> hw(static_cast<size_t>(n_loc) * wpr);
                    std::vector<uint16_t> hs(static_cast<size_t>(n_loc) * gpr);
                    std::vector<uint16_t> hb(static_cast<size_t>(n_loc) * gpr);
                    for (uint32_t r = 0u; r < n_loc; ++r) {
                        const uint32_t sr = src_row_for(r);
                        memcpy(hw.data() + static_cast<size_t>(r) * wpr, sw + static_cast<size_t>(sr) * wpr, static_cast<size_t>(wpr) * 4ULL);
                        for (uint32_t g = 0u; g < gpr; ++g) {
                            const size_t si = static_cast<size_t>(sr) * gpr + g;
                            hs[static_cast<size_t>(r) * gpr + g] = (ps->dtype == "BF16")
                                ? reinterpret_cast<const uint16_t*>(rs.data())[si]
                                : host_f32_to_bf16(host_elem_to_f32(rs.data(), ps->dtype, si));
                            hb[static_cast<size_t>(r) * gpr + g] = (pb->dtype == "BF16")
                                ? reinterpret_cast<const uint16_t*>(rb.data())[si]
                                : host_f32_to_bf16(host_elem_to_f32(rb.data(), pb->dtype, si));
                        }
                    }
                    out = BeMatrix{};
                    out.kind = MAT_JANG_AFFINE; out.N = n_loc; out.K = K;
                    out.bits = bits; out.gs = gs; out.wpr = wpr;
                    if (cudaMalloc(&out.d_w, hw.size() * 4ULL) == cudaSuccess &&
                        cudaMalloc(&out.d_s, hs.size() * 2ULL) == cudaSuccess &&
                        cudaMalloc(&out.d_b, hb.size() * 2ULL) == cudaSuccess) {
                        cudaMemcpy(out.d_w, hw.data(), hw.size() * 4ULL, cudaMemcpyHostToDevice);
                        cudaMemcpy(out.d_s, hs.data(), hs.size() * 2ULL, cudaMemcpyHostToDevice);
                        cudaMemcpy(out.d_b, hb.data(), hb.size() * 2ULL, cudaMemcpyHostToDevice);
                        out.bytes = hw.size() * 4ULL + hs.size() * 2ULL + hb.size() * 2ULL;
                        tot_bytes += out.bytes;
                        sharded_b16 = true;
                        return true;
                    }
                    out.free_gpu();
                }
            }
        }
        if (const TensorEntry* tw = ts.get(name + ".weight");
            tw && tw->shape.size() == 2 && tw->shape[0] == full_V && tw->shape[1] == K &&
            (tw->dtype == "BF16" || tw->dtype == "F16" || tw->dtype == "F32")) {
            std::vector<uint8_t> raw;
            if (ts.read_tensor_host(name + ".weight", raw)) {
                const size_t esz = (tw->dtype == "F32") ? 4u : 2u;
                std::vector<uint16_t> hbf(static_cast<size_t>(n_loc) * K);
                for (uint32_t r = 0u; r < n_loc; ++r) {
                    const uint32_t sr = src_row_for(r);
                    uint16_t* dst = hbf.data() + static_cast<size_t>(r) * K;
                    if (tw->dtype == "BF16") {
                        memcpy(dst, raw.data() + static_cast<size_t>(sr) * K * 2ULL, static_cast<size_t>(K) * 2ULL);
                    } else {
                        const uint8_t* srow = raw.data() + static_cast<size_t>(sr) * K * esz;
                        for (uint32_t c = 0u; c < K; ++c) dst[c] = host_f32_to_bf16(host_elem_to_f32(srow, tw->dtype, c));
                    }
                }
                out = BeMatrix{};
                out.kind = MAT_BF16; out.N = n_loc; out.K = K;
                if (cudaMalloc(&out.d_w, hbf.size() * 2ULL) == cudaSuccess) {
                    cudaMemcpy(out.d_w, hbf.data(), hbf.size() * 2ULL, cudaMemcpyHostToDevice);
                    out.bytes = hbf.size() * 2ULL;
                    tot_bytes += out.bytes;
                    sharded_b16 = true;
                    return true;
                }
            }
        }
        return load_matrix(ts, name, full_V, K, 0u, 0u, 1u, 0u, out, tot_bytes, false);
    }

    static bool hy41_vec_f32_equal_gpu(const float* a, const float* b, uint32_t n, cudaStream_t stream) {
        if (a == b) return true;
        if (!a || !b || n == 0u) return false;
        std::vector<float> ha(n), hb(n);
        cudaMemcpyAsync(ha.data(), a, static_cast<size_t>(n) * sizeof(float), cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(hb.data(), b, static_cast<size_t>(n) * sizeof(float), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        return std::memcmp(ha.data(), hb.data(), static_cast<size_t>(n) * sizeof(float)) == 0;
    }

    /* Native GPU MOE3D_EXL3 Loader (stacked 3D OR per-expert .trellis, 1.5..8.0 bpw, 1x/2x/3x/4x, 0 CPU dequant!) */
    static bool load_hy41_moe3d_exl3_proj(
        const TensorStore& ts,
        const std::string& exp_base,
        const std::string& proj_name,
        uint32_t e_count,
        uint32_t n_full, uint32_t r_start, uint32_t r_count,
        uint32_t k_full, uint32_t c_start, uint32_t c_count,
        Moe3DProj& out,
        uint64_t& tot_bytes)
    {
        out = Moe3DProj{};
        if (e_count == 0u || r_count == 0u || c_count == 0u) return false;
        if ((r_start & 127u) != 0u || (c_start & 127u) != 0u) return false;

        auto decode_side = [&](const TensorEntry* pe, const uint8_t* raw, size_t n_elems, float* dst) {
            if (pe->dtype == "I16" || pe->dtype == "U16") {
                const uint16_t* pk = reinterpret_cast<const uint16_t*>(raw);
                for (size_t i = 0; i < n_elems; ++i) dst[i] = ((pk[i >> 4u] >> (i & 15u)) & 1u) ? -1.0f : 1.0f;
            } else {
                for (size_t i = 0; i < n_elems; ++i) dst[i] = host_elem_to_f32(raw, pe->dtype, i);
            }
        };

        const uint32_t n_pad_loc = (r_count + 127u) & ~127u;
        const uint32_t k_pad_loc = (c_count + 127u) & ~127u;
        const uint32_t tk_off    = c_start >> 4u;
        const uint32_t tk_loc    = k_pad_loc >> 4u;
        const uint32_t tn_off    = r_start >> 4u;
        const uint32_t tn_loc    = n_pad_loc >> 4u;

        /* Case A: Stacked 3D .trellis [E, tk_full, tn_full, 8*bits2] */
        const std::string spfx = exp_base + "." + proj_name;
        if (const TensorEntry* pt = ts.get(spfx + ".trellis"); pt && pt->shape.size() == 4 && pt->shape[0] == e_count) {
            const uint32_t tk_full = static_cast<uint32_t>(pt->shape[1]);
            const uint32_t tn_full = static_cast<uint32_t>(pt->shape[2]);
            const uint32_t words   = static_cast<uint32_t>(pt->shape[3]);
            const uint32_t bits2   = words >> 3u;
            if (bits2 < 2u || bits2 > 16u || (words & 7u) != 0u ||
                tk_off + tk_loc > tk_full || tn_off + tn_loc > tn_full) return false;
            const uint32_t variant = ts.has(spfx + ".mul1") ? 2u : (ts.has(spfx + ".mcg") ? 1u : 0u);

            const std::string su_name = ts.has(spfx + ".suh") ? (spfx + ".suh") : (spfx + ".su");
            const std::string sv_name = ts.has(spfx + ".svh") ? (spfx + ".svh") : (spfx + ".sv");
            const TensorEntry* psu = ts.get(su_name);
            const TensorEntry* psv = ts.get(sv_name);
            if (!psu || !psv) return false;

            std::vector<uint8_t> raw_su, raw_sv;
            if (!ts.read_tensor_host(su_name, raw_su) || !ts.read_tensor_host(sv_name, raw_sv)) return false;

            const bool su_per_e = (psu->shape.size() == 2 && psu->shape[0] == e_count);
            const uint32_t full_k_pad = tk_full << 4u;
            const uint32_t full_n_pad = tn_full << 4u;
            std::vector<float> h_su(static_cast<size_t>(su_per_e ? e_count : 1u) * k_pad_loc, 1.0f);
            if (su_per_e) {
                std::vector<float> all_su(static_cast<size_t>(e_count) * full_k_pad);
                decode_side(psu, raw_su.data(), all_su.size(), all_su.data());
                for (uint32_t ei = 0u; ei < e_count; ++ei) {
                    memcpy(h_su.data() + static_cast<size_t>(ei) * k_pad_loc,
                           all_su.data() + static_cast<size_t>(ei) * full_k_pad + c_start,
                           static_cast<size_t>(k_pad_loc) * sizeof(float));
                }
            } else {
                std::vector<float> full_su(full_k_pad);
                decode_side(psu, raw_su.data(), full_su.size(), full_su.data());
                memcpy(h_su.data(), full_su.data() + c_start, static_cast<size_t>(k_pad_loc) * sizeof(float));
            }
            std::vector<float> all_sv(static_cast<size_t>(e_count) * full_n_pad);
            decode_side(psv, raw_sv.data(), all_sv.size(), all_sv.data());
            std::vector<float> h_sv(static_cast<size_t>(e_count) * n_pad_loc, 1.0f);
            for (uint32_t ei = 0u; ei < e_count; ++ei) {
                memcpy(h_sv.data() + static_cast<size_t>(ei) * n_pad_loc,
                       all_sv.data() + static_cast<size_t>(ei) * full_n_pad + r_start,
                       static_cast<size_t>(n_pad_loc) * sizeof(float));
            }

            const size_t exp_u16 = static_cast<size_t>(tk_loc) * tn_loc * words;
            const size_t tot_u16 = static_cast<size_t>(e_count) * exp_u16;
            std::vector<uint16_t> htrel(tot_u16);
            const size_t full_exp_b = static_cast<size_t>(tk_full) * tn_full * words * sizeof(uint16_t);
            const size_t full_k_b   = static_cast<size_t>(tn_full) * words * sizeof(uint16_t);
            const size_t slice_k_b  = static_cast<size_t>(tn_loc)  * words * sizeof(uint16_t);
            if (tk_loc == tk_full && tn_loc == tn_full) {
                if (!ts.read_slice(pt->file, pt->data_off, htrel.data(), tot_u16 * sizeof(uint16_t))) return false;
            } else {
                for (uint32_t ei = 0u; ei < e_count; ++ei) {
                    const uint64_t e_off = pt->data_off + static_cast<uint64_t>(ei) * full_exp_b;
                    for (uint32_t ik = 0u; ik < tk_loc; ++ik) {
                        const uint64_t off = e_off + static_cast<uint64_t>(tk_off + ik) * full_k_b
                                           + static_cast<uint64_t>(tn_off) * words * sizeof(uint16_t);
                        if (!ts.read_slice(pt->file, off,
                                           reinterpret_cast<uint8_t*>(htrel.data() + static_cast<size_t>(ei) * exp_u16)
                                               + static_cast<size_t>(ik) * slice_k_b,
                                           slice_k_b)) return false;
                    }
                }
            }

            void* d_w = nullptr; float* d_sv = nullptr; float* d_su = nullptr;
            const size_t wb = tot_u16 * sizeof(uint16_t);
            const size_t sb = h_sv.size() * sizeof(float);
            const size_t ub = h_su.size() * sizeof(float);
            if (cudaMalloc(&d_w, wb) != cudaSuccess ||
                cudaMalloc(&d_sv, sb) != cudaSuccess ||
                cudaMalloc(&d_su, ub) != cudaSuccess) {
                if (d_w) cudaFree(d_w);
                if (d_sv) cudaFree(d_sv);
                if (d_su) cudaFree(d_su);
                return false;
            }
            cudaMemcpy(d_w, htrel.data(), wb, cudaMemcpyHostToDevice);
            cudaMemcpy(d_sv, h_sv.data(), sb, cudaMemcpyHostToDevice);
            cudaMemcpy(d_su, h_su.data(), ub, cudaMemcpyHostToDevice);
            tot_bytes += wb + sb + ub;

            out.kind               = bloodengine::spark::moe3d::MOE3D_EXL3;
            out.E                  = e_count;
            out.N                  = r_count;
            out.K                  = c_count;
            out.bits               = bits2 >> 1u;
            out.wpr                = words;
            out.d_w                = d_w;
            out.d_s                = d_sv;
            out.d_su               = d_su;
            out.row_offset         = 0u;
            out.stride_n           = n_pad_loc;
            out.exl3_bits2         = bits2;
            out.exl3_variant       = variant;
            out.exl3_n_pad         = n_pad_loc;
            out.exl3_k_pad         = k_pad_loc;
            out.exl3_su_per_expert = su_per_e ? 1u : 0u;
            return true;
        }

        /* Case B: Per-expert .trellis (experts.{0..E-1}.{proj_name}.trellis [tk_full, tn_full, 8*bits2]) */
        const std::string p0 = exp_base + ".0." + proj_name;
        const TensorEntry* pt0 = ts.get(p0 + ".trellis");
        if (!pt0 || pt0->shape.size() != 3) return false;
        const uint32_t tk_full = static_cast<uint32_t>(pt0->shape[0]);
        const uint32_t tn_full = static_cast<uint32_t>(pt0->shape[1]);
        const uint32_t words   = static_cast<uint32_t>(pt0->shape[2]);
        const uint32_t bits2   = words >> 3u;
        if (bits2 < 2u || bits2 > 16u || (words & 7u) != 0u ||
            tk_off + tk_loc > tk_full || tn_off + tn_loc > tn_full) return false;
        const uint32_t variant = ts.has(p0 + ".mul1") ? 2u : (ts.has(p0 + ".mcg") ? 1u : 0u);

        const size_t exp_u16   = static_cast<size_t>(tk_loc) * tn_loc * words;
        const size_t full_k_b  = static_cast<size_t>(tn_full) * words * sizeof(uint16_t);
        const size_t slice_k_b = static_cast<size_t>(tn_loc)  * words * sizeof(uint16_t);
        std::vector<uint16_t> htrel(static_cast<size_t>(e_count) * exp_u16);
        std::vector<float>    h_su(static_cast<size_t>(e_count) * k_pad_loc, 1.0f);
        std::vector<float>    h_sv(static_cast<size_t>(e_count) * n_pad_loc, 1.0f);
        const uint32_t full_k_pad = tk_full << 4u;
        const uint32_t full_n_pad = tn_full << 4u;
        (void)n_full; (void)k_full;

        const bool ok_par = frontier_parallel_experts(e_count, false, [&](uint32_t ei, DioSliceCache& dio, bool use_dio) -> bool {
            const std::string ep = exp_base + "." + std::to_string(ei) + "." + proj_name;
            const TensorEntry* pt = ts.get(ep + ".trellis");
            const std::string su_n = ts.has(ep + ".suh") ? (ep + ".suh") : (ep + ".su");
            const std::string sv_n = ts.has(ep + ".svh") ? (ep + ".svh") : (ep + ".sv");
            const TensorEntry* psu = ts.get(su_n);
            const TensorEntry* psv = ts.get(sv_n);
            if (!pt || !psu || !psv || pt->shape.size() != 3 ||
                pt->shape[0] != tk_full || pt->shape[1] != tn_full || pt->shape[2] != words) return false;

            std::vector<uint8_t> rsu(psu->byte_len), rsv(psv->byte_len);
            if (!frontier_dio_read_entry(dio, use_dio, psu, 0ULL, rsu.data(), rsu.size()) ||
                !frontier_dio_read_entry(dio, use_dio, psv, 0ULL, rsv.data(), rsv.size())) return false;
            std::vector<float> fsu(full_k_pad), fsv(full_n_pad);
            decode_side(psu, rsu.data(), full_k_pad, fsu.data());
            decode_side(psv, rsv.data(), full_n_pad, fsv.data());
            memcpy(h_su.data() + static_cast<size_t>(ei) * k_pad_loc, fsu.data() + c_start, static_cast<size_t>(k_pad_loc) * sizeof(float));
            memcpy(h_sv.data() + static_cast<size_t>(ei) * n_pad_loc, fsv.data() + r_start, static_cast<size_t>(n_pad_loc) * sizeof(float));

            uint8_t* dst_e = reinterpret_cast<uint8_t*>(htrel.data() + static_cast<size_t>(ei) * exp_u16);
            if (tn_loc == tn_full) {
                const uint64_t off = static_cast<uint64_t>(tk_off) * full_k_b;
                if (!frontier_dio_read_entry(dio, use_dio, pt, off, dst_e, static_cast<size_t>(tk_loc) * slice_k_b)) return false;
            } else {
                for (uint32_t ik = 0u; ik < tk_loc; ++ik) {
                    const uint64_t off = static_cast<uint64_t>(tk_off + ik) * full_k_b
                                       + static_cast<uint64_t>(tn_off) * words * sizeof(uint16_t);
                    if (!frontier_dio_read_entry(dio, use_dio, pt, off, dst_e + static_cast<size_t>(ik) * slice_k_b, slice_k_b)) return false;
                }
            }
            return true;
        });
        if (!ok_par) return false;

        /* Collapse shared su across experts if bit-identical (saves 512x su DRAM + 1x FWHT-128!) */
        bool all_su_eq = true;
        for (uint32_t ei = 1u; ei < e_count; ++ei) {
            if (std::memcmp(h_su.data(), h_su.data() + static_cast<size_t>(ei) * k_pad_loc,
                            static_cast<size_t>(k_pad_loc) * sizeof(float)) != 0) {
                all_su_eq = false;
                break;
            }
        }
        const size_t su_cnt = all_su_eq ? static_cast<size_t>(k_pad_loc) : h_su.size();

        void* d_w = nullptr; float* d_sv = nullptr; float* d_su = nullptr;
        const size_t wb = htrel.size() * sizeof(uint16_t);
        const size_t sb = h_sv.size() * sizeof(float);
        const size_t ub = su_cnt * sizeof(float);
        if (cudaMalloc(&d_w, wb) != cudaSuccess ||
            cudaMalloc(&d_sv, sb) != cudaSuccess ||
            cudaMalloc(&d_su, ub) != cudaSuccess) {
            if (d_w) cudaFree(d_w);
            if (d_sv) cudaFree(d_sv);
            if (d_su) cudaFree(d_su);
            return false;
        }
        cudaMemcpy(d_w, htrel.data(), wb, cudaMemcpyHostToDevice);
        cudaMemcpy(d_sv, h_sv.data(), sb, cudaMemcpyHostToDevice);
        cudaMemcpy(d_su, h_su.data(), ub, cudaMemcpyHostToDevice);
        tot_bytes += wb + sb + ub;

        out.kind               = bloodengine::spark::moe3d::MOE3D_EXL3;
        out.E                  = e_count;
        out.N                  = r_count;
        out.K                  = c_count;
        out.bits               = bits2 >> 1u;
        out.wpr                = words;
        out.d_w                = d_w;
        out.d_s                = d_sv;
        out.d_su               = d_su;
        out.row_offset         = 0u;
        out.stride_n           = n_pad_loc;
        out.exl3_bits2         = bits2;
        out.exl3_variant       = variant;
        out.exl3_n_pad         = n_pad_loc;
        out.exl3_k_pad         = k_pad_loc;
        out.exl3_su_per_expert = all_su_eq ? 0u : 1u;
        return true;
    }

    /* -------- Opt-In BePageKinds (BE_PAGE_KINDS=1) Safe Pool Relocation & Detach Helpers -------- */
    template <typename T>
    bool hy41_relocate_ptr(T*& ptr, size_t bytes, cudaStream_t stream) {
        if (!weight_pool.page_kinds_active() || ptr == nullptr || bytes == 0u) return false;
        if (pool_ptrs.find(static_cast<const void*>(ptr)) != pool_ptrs.end()) return true;
        if (bytes > weight_pool.arena().largest_contiguous_bytes()) return false;
        const auto tel = weight_pool.telemetry();
        if (tel.arena_used_bytes + bytes > tel.arena_capacity_bytes) return false;
        void* dst = weight_pool.alloc_aligned(bytes, 256u);
        if (!dst) return false;
        /* Coalesced 2 MiB slabs are contiguous in GPU VA; chunk cudaMemcpyAsync at 2 MiB boundaries
         * so the CUDA runtime allocation validator stays within one 2 MiB slab per copy. */
        constexpr size_t kSlab = bloodengine::spark::page_kinds::kSlabBytes;
        const uint8_t* s_bytes = reinterpret_cast<const uint8_t*>(ptr);
        uint8_t*       d_bytes = reinterpret_cast<uint8_t*>(dst);
        size_t copied = 0u;
        cudaError_t err = cudaSuccess;
        while (copied < bytes) {
            const uintptr_t cur_dst = reinterpret_cast<uintptr_t>(d_bytes + copied);
            const size_t to_slab_end = kSlab - static_cast<size_t>(cur_dst & (kSlab - 1ULL));
            const size_t chunk = std::min(bytes - copied, to_slab_end);
            err = cudaMemcpyAsync(d_bytes + copied, s_bytes + copied, chunk, cudaMemcpyDeviceToDevice, stream);
            if (err != cudaSuccess) break;
            copied += chunk;
        }
        if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        cudaFree(ptr);
        ptr = reinterpret_cast<T*>(dst);
        pool_ptrs.insert(dst);
        return true;
    }

    template <typename T>
    bool hy41_relocate_const_ptr(const T*& ptr, size_t bytes, cudaStream_t stream) {
        T* mut_p = const_cast<T*>(ptr);
        const bool ok = hy41_relocate_ptr(mut_p, bytes, stream);
        if (ok) ptr = mut_p;
        return ok;
    }

    void hy41_relocate_dw(bloodengine::spark::hy41::Hy41DenseWeight& dw, cudaStream_t stream) {
        namespace hy = bloodengine::spark::hy41;
        if (!weight_pool.page_kinds_active() || !dw.valid()) return;
        if (dw.kind == hy::HY41_DENSE_MXFP8) {
            if (dw.w_fp8)  (void)hy41_relocate_ptr(dw.w_fp8,  static_cast<size_t>(dw.N) * dw.K, stream);
            if (dw.sc_raw) (void)hy41_relocate_ptr(dw.sc_raw, static_cast<size_t>(dw.N) * dw.K_blk, stream);
            if (dw.sc_swz) (void)hy41_relocate_ptr(dw.sc_swz, static_cast<size_t>(dw.N_pad) * dw.K_blk_pad, stream);
        } else if (dw.kind == hy::HY41_DENSE_BF16) {
            if (dw.w_bf16) (void)hy41_relocate_ptr(dw.w_bf16, static_cast<size_t>(dw.N) * dw.K * sizeof(__nv_bfloat16), stream);
        } else if (dw.kind == hy::HY41_DENSE_BF12) {
            if (dw.w_bf12) (void)hy41_relocate_ptr(dw.w_bf12, static_cast<size_t>(dw.N) * (dw.K >> 3u) * 3ULL * sizeof(uint32_t), stream);
        }
    }

    void hy41_relocate_i4(bloodengine::spark::hy41::Hy41Int4G32Weight& w, cudaStream_t stream) {
        if (!weight_pool.page_kinds_active() || !w.valid()) return;
        if (w.w_i4) (void)hy41_relocate_ptr(w.w_i4, static_cast<size_t>(w.N) * (w.K >> 1u), stream);
        if (w.s_i4) (void)hy41_relocate_ptr(w.s_i4, static_cast<size_t>(w.N) * (w.K >> 5u) * sizeof(__half), stream);
    }

    void hy41_relocate_mat(BeMatrix& m, cudaStream_t stream) {
        if (!weight_pool.page_kinds_active() || m.kind == MAT_NONE || !m.d_w) return;
        if (m.kind == MAT_BF16 || m.kind == MAT_F16) {
            (void)hy41_relocate_ptr(m.d_w, static_cast<size_t>(m.N) * m.K * 2ULL, stream);
        } else if (m.kind == MAT_EXL3) {
            const size_t trel_b = static_cast<size_t>(m.K >> 4u) * (m.exl3_n_pad >> 4u) * m.wpr * sizeof(uint16_t);
            (void)hy41_relocate_ptr(m.d_w, trel_b, stream);
            if (m.d_exl3_su) (void)hy41_relocate_ptr(m.d_exl3_su, static_cast<size_t>(m.K) * sizeof(float), stream);
            if (m.d_exl3_sv) (void)hy41_relocate_ptr(m.d_exl3_sv, static_cast<size_t>(m.exl3_n_pad) * sizeof(float), stream);
        } else if (m.kind == MAT_JANG_AFFINE) {
            (void)hy41_relocate_ptr(m.d_w, static_cast<size_t>(m.N) * m.wpr * sizeof(uint32_t), stream);
            if (m.gs > 0u) {
                const size_t sb = static_cast<size_t>(m.N) * ((m.K + m.gs - 1u) / m.gs) * sizeof(__nv_bfloat16);
                if (m.d_s) (void)hy41_relocate_ptr(m.d_s, sb, stream);
                if (m.d_b) (void)hy41_relocate_ptr(m.d_b, sb, stream);
            }
        }
    }

    void hy41_relocate_moe3d(Moe3DProj& p, cudaStream_t stream) {
        namespace m3 = bloodengine::spark::moe3d;
        if (!weight_pool.page_kinds_active() || p.kind == m3::MOE3D_NONE || p.E == 0u) return;
        const size_t tot_rows = static_cast<size_t>(p.E) * p.eff_stride_n();
        if (p.kind == m3::MOE3D_NVFP4) {
            if (p.d_w) (void)hy41_relocate_const_ptr(p.d_w, tot_rows * ((p.K + 1u) >> 1u), stream);
            if (p.d_s) (void)hy41_relocate_const_ptr(p.d_s, tot_rows * ((p.K + 15u) >> 4u), stream);
            if (p.d_b) (void)hy41_relocate_const_ptr(p.d_b, static_cast<size_t>(p.E) * sizeof(float), stream);
        } else if (p.kind == m3::MOE3D_EXL3) {
            if (p.d_w)  (void)hy41_relocate_const_ptr(p.d_w, static_cast<size_t>(p.E) * p.eff_exl3_expert_u16_stride() * sizeof(uint16_t), stream);
            if (p.d_s)  (void)hy41_relocate_const_ptr(p.d_s, static_cast<size_t>(p.E) * p.eff_exl3_n_pad() * sizeof(float), stream);
            if (p.d_su) (void)hy41_relocate_const_ptr(p.d_su, static_cast<size_t>(p.exl3_su_per_expert ? p.E : 1u) * p.eff_exl3_k_pad() * sizeof(float), stream);
        }
    }

    template <typename T>
    void hy41_detach_pool_ptr(T*& p) {
        if (p && !pool_ptrs.empty() && pool_ptrs.find(static_cast<const void*>(p)) != pool_ptrs.end()) {
            p = nullptr;
        }
    }

    template <typename T>
    void hy41_detach_pool_const_ptr(const T*& p) {
        if (p && !pool_ptrs.empty() && pool_ptrs.find(static_cast<const void*>(p)) != pool_ptrs.end()) {
            p = nullptr;
        }
    }

    void hy41_detach_pool_dw(bloodengine::spark::hy41::Hy41DenseWeight& dw) {
        hy41_detach_pool_ptr(dw.w_fp8);
        hy41_detach_pool_ptr(dw.sc_raw);
        hy41_detach_pool_ptr(dw.sc_swz);
        hy41_detach_pool_ptr(dw.w_bf16);
        hy41_detach_pool_ptr(dw.w_bf12);
    }

    void hy41_detach_pool_i4(bloodengine::spark::hy41::Hy41Int4G32Weight& w) {
        hy41_detach_pool_ptr(w.w_i4);
        hy41_detach_pool_ptr(w.s_i4);
    }

    void hy41_detach_pool_mat(BeMatrix& m) {
        hy41_detach_pool_ptr(m.d_w);
        hy41_detach_pool_ptr(m.d_s);
        hy41_detach_pool_ptr(m.d_b);
        hy41_detach_pool_ptr(m.d_exl3_su);
        hy41_detach_pool_ptr(m.d_exl3_sv);
    }

    void hy41_detach_pool_moe3d(Moe3DProj& p) {
        hy41_detach_pool_const_ptr(p.d_w);
        hy41_detach_pool_const_ptr(p.d_s);
        hy41_detach_pool_const_ptr(p.d_b);
        hy41_detach_pool_const_ptr(p.d_su);
    }

    /* -------- Wave 23 Switchless RoCE Collective Wrappers (4x Relay-Free + 3x Triangle Ring!) -------- */
    bool ensure_roce_tmp(size_t shard_elems) {
        if (shard_elems <= cap_roce_tmp && d_roce_rs_tmp && d_roce_ag_tmp) return true;
        if (d_roce_rs_tmp) { cudaFree(d_roce_rs_tmp); d_roce_rs_tmp = nullptr; }
        if (d_roce_ag_tmp) { cudaFree(d_roce_ag_tmp); d_roce_ag_tmp = nullptr; }
        cap_roce_tmp = 0u;
        const size_t cap = std::max<size_t>(shard_elems, 65536ULL);
        if (cudaMalloc(&d_roce_rs_tmp, cap * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_roce_ag_tmp, cap * sizeof(__nv_bfloat16)) != cudaSuccess) {
            if (d_roce_rs_tmp) { cudaFree(d_roce_rs_tmp); d_roce_rs_tmp = nullptr; }
            if (d_roce_ag_tmp) { cudaFree(d_roce_ag_tmp); d_roce_ag_tmp = nullptr; }
            return false;
        }
        cap_roce_tmp = cap;
        return true;
    }

    bool hy41_allreduce_bf16(be_engine* e, __nv_bfloat16* d_buf, size_t elems, const char* tag) {
        if (!e || !e->roce || e->opts.tp_world_size <= 1u || elems == 0u) return true;
        if (e->opts.tp_world_size == 3u && bloodengine::spark::hy41_rt::hy41_roce_relayfree_enabled()) {
            return check_roce_rc(e, be_roce_allreduce_bf16_triangle_3(e->roce, d_buf, elems, e->stream), tag);
        }
        return check_roce_rc(e, be_roce_allreduce_bf16(e->roce, d_buf, elems, e->stream), tag);
    }

    bool hy41_allgather_bf16(
        be_engine* e, const void* d_in_local, void* d_out_full, size_t local_bytes, const char* tag)
    {
        if (!e || !e->roce || e->opts.tp_world_size <= 1u || local_bytes == 0u) return true;
        const uint32_t ws = e->opts.tp_world_size;
        if (bloodengine::spark::hy41_rt::hy41_roce_relayfree_enabled() &&
            (local_bytes & 1ULL) == 0ULL && local_bytes <= (16ULL << 20)) {
            if (ws == 4u) {
                return check_roce_rc(e, be_roce_allgather_bf16_relayfree_4(
                    e->roce, d_in_local, d_out_full, local_bytes >> 1u, e->stream), tag);
            }
            if (ws == 3u) {
                return check_roce_rc(e, be_roce_allgather_bf16_triangle_3(
                    e->roce, d_in_local, d_out_full, local_bytes >> 1u, e->stream), tag);
            }
        }
        return check_roce_rc(e, be_roce_allgather_fp8(e->roce, d_in_local, d_out_full, local_bytes, e->stream), tag);
    }

    bool hy41_allreduce_f32(be_engine* e, float* d_buf, size_t count, const char* tag) {
        if (!e || !e->roce || e->opts.tp_world_size <= 1u || count == 0u) return true;
        const uint32_t ws = e->opts.tp_world_size;
        const size_t h_thresh = static_cast<size_t>(std::max<uint32_t>(e->info.hidden_size, 1024u)) * 16ULL;
        if (count > h_thresh && bloodengine::spark::hy41_rt::hy41_roce_relayfree_enabled() &&
            e->d_bf16_x && count <= e->bf16_x_cap) {
            if (ws == 4u && (count & 3ULL) == 0ULL) {
                /* Wave 23 4x Switchless Relay-Free Paired FP32 ReduceScatter (((r0+r1)+(r2+r3)), 0-ULP)
                 * + 3S Relay-Free BF16 AllGather (-25% wire, zero CPU relay!) */
                constexpr size_t kChunkFloats = 2ULL * 1024ULL * 1024ULL; /* shard = 512K floats -> 4 MiB wire <= 16 MiB */
                const size_t max_sh = std::min(count, kChunkFloats) >> 2u;
                if (ensure_roce_tmp(max_sh)) {
                    for (size_t off = 0ULL; off < count; off += kChunkFloats) {
                        const size_t ck = std::min(kChunkFloats, count - off);
                        const size_t sh = ck >> 2u;
                        if (!check_roce_rc(e, be_roce_reducescatter_fp32_paired_4(
                                e->roce, d_buf + off, d_roce_rs_tmp, sh, e->stream), tag)) return false;
                        k_eng_f32_to_bf16<<<static_cast<unsigned>((sh + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                            d_roce_rs_tmp, d_roce_ag_tmp, sh);
                        if (!check_roce_rc(e, be_roce_allgather_bf16_relayfree_4(
                                e->roce, d_roce_ag_tmp, e->d_bf16_x, sh, e->stream), tag)) return false;
                        k_eng_bf16_to_f32<<<static_cast<unsigned>((ck + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                            e->d_bf16_x, d_buf + off, ck);
                        e->cur_launches += 4u;
                    }
                    return true;
                }
            } else if (ws == 3u) {
                /* Wave 23 3x Switchless Triangle Ring 1-hop 2S BF16 AllReduce ((r0+r1)+r2, 0-ULP!) */
                const unsigned blocks = static_cast<unsigned>((count + 255ULL) / 256ULL);
                k_eng_f32_to_bf16<<<blocks, 256, 0, e->stream>>>(d_buf, e->d_bf16_x, count);
                if (!check_roce_rc(e, be_roce_allreduce_bf16_triangle_3(e->roce, e->d_bf16_x, count, e->stream), tag)) {
                    return false;
                }
                k_eng_bf16_to_f32<<<blocks, 256, 0, e->stream>>>(e->d_bf16_x, d_buf, count);
                e->cur_launches += 3u;
                return true;
            }
        }
        return frontier_allreduce_f32(e, d_buf, count, tag);
    }

    /* -------- Native GPU EXL3 Linear & Fused Gate+Up+SwiGLU Dispatchers -------- */
    // Target and DFly captures share these addresses. Include both sets of
    // projections before the first capture, even if it starts with one row.
    bool reserve_exl3_graph_scratch() {
        size_t x = 0, act = 0, y = 0;
        auto include = [&](const BeMatrix& gate, const BeMatrix& down, bool same_su) {
            if (!same_su || gate.kind != MAT_EXL3) return;
            x = std::max<size_t>(x, gate.K);
            act = std::max<size_t>(act, gate.exl3_n_pad);
            if (down.kind == MAT_EXL3) y = std::max<size_t>(y, down.exl3_n_pad);
        };
        for (const auto& L : layers) {
            include(L.gate_proj, L.down_proj, L.exl3_l0_same_su);
            include(L.sh_gate, L.sh_down, L.exl3_sh_same_su);
        }
        for (const auto& L : dfly.layers) include(L.gate_proj, L.down_proj, L.exl3_gu_same_su);
        return ensure_exl3_small_scratch(16u * x, 16u * act, 16u * y);
    }

    bool ensure_exl3_small_scratch(size_t need_xrot, size_t need_act, size_t need_yh) {
        // A larger grouped prefill can still replace captured storage.
        if ((d_exl3_xrot && need_xrot > cap_exl3_xrot) ||
            (d_exl3_act && need_act > cap_exl3_act) ||
            (d_exl3_yh && need_yh > cap_exl3_yh)) invalidate_graphs();
        auto grow = [](float*& p, size_t& cap, size_t need) -> bool {
            if (need <= cap) return true;
            if (p) { cudaFree(p); p = nullptr; cap = 0u; }
            if (cudaMalloc(&p, need * sizeof(float)) != cudaSuccess) return false;
            cap = need;
            return true;
        };
        return grow(d_exl3_xrot, cap_exl3_xrot, need_xrot)
            && grow(d_exl3_act,  cap_exl3_act,  need_act)
            && grow(d_exl3_yh,   cap_exl3_yh,   need_yh);
    }

    /* Prefill keeps the FP8 copy of its last input by address. Call this whenever a buffer got new values. */
    static void invalidate_fp8_x(be_engine* e) {
#ifdef BE_HAS_CUBLASLT
        e->fp8_pf.invalidate_x_cache();
#else
        (void)e;
#endif
    }

    void hy41_run_linear(
        be_engine* e, const BeMatrix& w, const float* d_x, float* d_y, uint32_t M,
        bool add_bias = true, const BeMatrix* next_prefetch_w = nullptr)
    {
#ifdef BE_HAS_CUBLASLT
        if (w.kind == MAT_EXL3 && M >= 17u && !e->exact_prefill_parity &&
            e->lt_handle != nullptr && ((w.K & 127u) == 0u) && ((w.exl3_n_pad & 127u) == 0u)) {
            if (bloodengine::spark::exl3::launch_exl3_tiled_tc_prefill(
                    e->lt_handle, exl3_pf_sc,
                    reinterpret_cast<const uint16_t*>(w.d_w), w.d_exl3_su, w.d_exl3_sv,
                    d_x, d_y, M, w.exl3_n_pad, w.K, w.bits, w.exl3_variant,
                    bloodengine::spark::exl3::EXL3_PREFILL_AUTO, e->stream, true, w.N) == cudaSuccess) {
                e->cur_launches += 4u;
                if (add_bias && w.d_bias) {
                    const size_t tot = static_cast<size_t>(M) * w.N;
                    k_eng_add_bias_rows<<<static_cast<unsigned>((tot + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                        d_y, w.d_bias, M, w.N);
                    e->cur_launches++;
                }
                return;
            }
        }
#endif
        run_linear(e, w, d_x, d_y, M, add_bias, next_prefetch_w);
    }

    /* Native 0-ULP Law-7 Fused EXL3 Gate+Up+SwiGLU (+ fused Down FWHT-128) for M=1..16 */
    bool hy41_run_exl3_mlp_m16(
        be_engine* e,
        const BeMatrix& gate, const BeMatrix& up, const BeMatrix& down,
        bool same_su,
        const float* d_x, float* d_y, uint32_t M,
        uint32_t act_kind, float clamp_lim)
    {
        if (M == 0u || M > 16u || !same_su) return false;
        if (gate.kind != MAT_EXL3 || up.kind != MAT_EXL3 || gate.d_bias || up.d_bias) return false;
        if (gate.bits != up.bits || gate.exl3_variant != up.exl3_variant ||
            gate.K != up.K || gate.N != up.N || gate.exl3_n_pad != up.exl3_n_pad) return false;
        if ((gate.exl3_n_pad & 127u) != 0u || (gate.K & 15u) != 0u) return false;

        const bool fuse_dn = (down.kind == MAT_EXL3) && !down.d_bias && (down.K == gate.exl3_n_pad) && ((down.exl3_n_pad & 127u) == 0u);
        const size_t need_xr  = static_cast<size_t>(M) * gate.K;
        const size_t need_act = static_cast<size_t>(M) * gate.exl3_n_pad;
        const size_t need_yh  = fuse_dn ? (static_cast<size_t>(M) * down.exl3_n_pad) : 0u;
        if (!ensure_exl3_small_scratch(need_xr, need_act, need_yh)) return false;

        bloodengine::spark::exl3::launch_exl3_fwht128_scale(
            d_x, gate.d_exl3_su, d_exl3_xrot, M, gate.K, 1.0f, true, e->stream, true, gate.K, gate.K);
        if (bloodengine::spark::exl3::launch_exl3_fused_gu_swiglu(
                reinterpret_cast<const uint16_t*>(gate.d_w), gate.d_exl3_sv,
                reinterpret_cast<const uint16_t*>(up.d_w),   up.d_exl3_sv,
                d_exl3_xrot,
                fuse_dn ? nullptr : d_exl3_act,
                M, gate.exl3_n_pad, gate.K, gate.bits, gate.exl3_variant,
                act_kind, clamp_lim, e->stream, true, gate.N,
                fuse_dn ? down.d_exl3_su : nullptr,
                fuse_dn ? d_exl3_act : nullptr,
                true) != cudaSuccess) {
            return false;
        }
        e->cur_launches += 2u;
        if (fuse_dn) {
            bloodengine::spark::exl3::launch_exl3_trellis_gemv(
                reinterpret_cast<const uint16_t*>(down.d_w), d_exl3_act, d_exl3_yh,
                M, down.exl3_n_pad, down.K, down.bits, down.exl3_variant, e->stream, true, down.exl3_n_pad);
            bloodengine::spark::exl3::launch_exl3_fwht128_scale(
                d_exl3_yh, down.d_exl3_sv, d_y, M, down.exl3_n_pad, 1.0f / 128.0f, false, e->stream, true, down.N, down.exl3_n_pad);
            e->cur_launches += 2u;
        } else {
            hy41_run_linear(e, down, d_exl3_act, d_y, M, true);
        }
        return true;
    }

    bool ensure_exl3_exp_scratch(uint32_t max_me, uint32_t K_pad, uint32_t I_pad, uint32_t H_pad) {
        if (max_me <= cap_exl3_exp_m && d_exl3_exp_x && d_exl3_exp_g && d_exl3_exp_u &&
            d_exl3_exp_y && d_exl3_exp_tok && d_exl3_exp_wt) {
            return true;
        }
        auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        freep(d_exl3_exp_x); freep(d_exl3_exp_g); freep(d_exl3_exp_u); freep(d_exl3_exp_y);
        freep(d_exl3_exp_tok); freep(d_exl3_exp_wt);
        cap_exl3_exp_m = 0u;
        const size_t mm = std::max<size_t>(max_me, 64ULL);
        if (cudaMalloc(&d_exl3_exp_x,   mm * K_pad * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_exl3_exp_g,   mm * I_pad * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_exl3_exp_u,   mm * I_pad * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_exl3_exp_y,   mm * H_pad * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_exl3_exp_tok, mm * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&d_exl3_exp_wt,  mm * sizeof(float))   != cudaSuccess) {
            freep(d_exl3_exp_x); freep(d_exl3_exp_g); freep(d_exl3_exp_u); freep(d_exl3_exp_y);
            freep(d_exl3_exp_tok); freep(d_exl3_exp_wt);
            return false;
        }
        cap_exl3_exp_m = mm;
        return true;
    }

    bool ensure_hy41_det_scratch(uint32_t try_mc, uint32_t H_out) {
        const size_t t_mk = static_cast<size_t>(try_mc) * top_k;
        const size_t t_ds = t_mk * H_out;
        if (t_mk > cap_ids) {
            invalidate_graphs();
            if (!frontier_ensure_moe3d_top_ids(moe_sc, cap_ids, t_mk)) return false;
        }
        if (t_ds > cap_moe3d_det_slots || try_mc > cap_moe3d_det_m) {
            if (d_moe3d_det_slots) { cudaFree(d_moe3d_det_slots); d_moe3d_det_slots = nullptr; }
            if (d_moe3d_tok_slots) { cudaFree(d_moe3d_tok_slots); d_moe3d_tok_slots = nullptr; }
            if (d_moe3d_tok_cnt)   { cudaFree(d_moe3d_tok_cnt);   d_moe3d_tok_cnt   = nullptr; }
            cap_moe3d_det_slots = 0u;
            cap_moe3d_det_m     = 0u;
            if (cudaMalloc(&d_moe3d_det_slots, t_ds * sizeof(float)) == cudaSuccess &&
                cudaMalloc(&d_moe3d_tok_slots, t_mk * sizeof(int32_t)) == cudaSuccess &&
                cudaMalloc(&d_moe3d_tok_cnt,   static_cast<size_t>(try_mc) * sizeof(int32_t)) == cudaSuccess) {
                cap_moe3d_det_slots = t_ds;
                cap_moe3d_det_m     = try_mc;
            } else {
                if (d_moe3d_det_slots) { cudaFree(d_moe3d_det_slots); d_moe3d_det_slots = nullptr; }
                if (d_moe3d_tok_slots) { cudaFree(d_moe3d_tok_slots); d_moe3d_tok_slots = nullptr; }
                if (d_moe3d_tok_cnt)   { cudaFree(d_moe3d_tok_cnt);   d_moe3d_tok_cnt   = nullptr; }
                return false;
            }
        }
        return true;
    }

    bool ensure_hy41_exp_max_slot(
        be_engine* e, float** d_down_exp_max_slot,
        const bloodengine::spark::hy41::Hy41AffineProjDesc& dd)
    {
        if (!d_down_exp_max_slot || *d_down_exp_max_slot != nullptr) return true;
        if (cudaMalloc(d_down_exp_max_slot, static_cast<size_t>(num_experts) * sizeof(float)) != cudaSuccess) {
            return false;
        }
        (void)bloodengine::spark::hy41::hy41_launch_pdl(
            e->stream, dim3(num_experts), dim3(256u), 0u, true,
            bloodengine::spark::hy41::k_hy41_affine_compute_exp_max, dd, *d_down_exp_max_slot);
        e->cur_launches++;
        return true;
    }

    /* GPU-native deterministic grouped MOE3D_EXL3 prefill (M >= 17, 0 CPU dequant, 0 FP32 atomics!) */
    bool run_moe3d_exl3_prefill_gpu(
        be_engine* e,
        const Moe3DProj& gate, const Moe3DProj& up, const Moe3DProj& down,
        const float* d_x_in, const float* d_router_bias, float* d_y_out,
        uint32_t M)
    {
        namespace hy = bloodengine::spark::hy41;
        namespace m3 = bloodengine::spark::moe3d;
        namespace ex = bloodengine::spark::exl3;

        const uint32_t K_in  = gate.K;
        const uint32_t I_loc = gate.N;
        const uint32_t H_out = down.N;
        const uint32_t E_loc = gate.E;
        const size_t   n_mk  = static_cast<size_t>(M) * top_k;
        if (!frontier_ensure_moe3d_top_ids(moe_sc, cap_ids, n_mk)) return false;
        m3::k_moe3d_route_batch<<<M, 256, 0, e->stream>>>(
            e->d_moe_grp_logits, d_router_bias, moe_sc.d_top_ids, moe_sc.d_top_w,
            M, num_experts, top_k, static_cast<uint32_t>(m3::ROUTE_SIGMOID_BIAS_TOPK),
            0u, 0u, routed_scale);
        e->cur_launches++;

        std::vector<int32_t> h_ids(n_mk);
        std::vector<float>   h_w(n_mk);
        cudaMemcpyAsync(h_ids.data(), moe_sc.d_top_ids, n_mk * sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream);
        cudaMemcpyAsync(h_w.data(),   moe_sc.d_top_w,   n_mk * sizeof(float),   cudaMemcpyDeviceToHost, e->stream);
        cudaMemsetAsync(d_y_out, 0, static_cast<size_t>(M) * H_out * sizeof(float), e->stream);
        cudaStreamSynchronize(e->stream);

        std::vector<std::vector<int32_t>> exp_toks(E_loc);
        std::vector<std::vector<float>>   exp_wts(E_loc);
        uint32_t max_me = 0u;
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t k = 0u; k < top_k; ++k) {
                const int32_t eg = h_ids[static_cast<size_t>(m) * top_k + k];
                if (eg >= 0 && static_cast<uint32_t>(eg) < E_loc) {
                    exp_toks[eg].push_back(static_cast<int32_t>(m));
                    exp_wts[eg].push_back(h_w[static_cast<size_t>(m) * top_k + k]);
                    if (exp_toks[eg].size() > max_me) max_me = static_cast<uint32_t>(exp_toks[eg].size());
                }
            }
        }
        if (max_me == 0u) return true;

        const uint32_t K_pad = gate.eff_exl3_k_pad();
        const uint32_t I_pad = gate.eff_exl3_n_pad();
        const uint32_t H_pad = down.eff_exl3_n_pad();
        if (!ensure_exl3_exp_scratch(max_me, K_pad, I_pad, H_pad)) return false;
        const size_t max_pad = std::max<size_t>(K_pad, std::max<size_t>(I_pad, H_pad));
        if (!ensure_exl3_small_scratch(static_cast<size_t>(max_me) * max_pad,
                                       static_cast<size_t>(max_me) * I_pad,
                                       static_cast<size_t>(max_me) * max_pad)) {
            return false;
        }

        const size_t g_str = gate.eff_exl3_expert_u16_stride();
        const size_t u_str = up.eff_exl3_expert_u16_stride();
        const size_t d_str = down.eff_exl3_expert_u16_stride();
        const uint16_t* g_base = reinterpret_cast<const uint16_t*>(gate.d_w);
        const uint16_t* u_base = reinterpret_cast<const uint16_t*>(up.d_w);
        const uint16_t* d_base = reinterpret_cast<const uint16_t*>(down.d_w);
        const float* g_sv_b    = reinterpret_cast<const float*>(gate.d_s);
        const float* u_sv_b    = reinterpret_cast<const float*>(up.d_s);
        const float* d_sv_b    = reinterpret_cast<const float*>(down.d_s);

        auto run_exl3_exp_linear = [&](const uint16_t* trel, const float* su, const float* sv,
                                       const float* x, float* y, uint32_t me,
                                       uint32_t n_pad, uint32_t n_out, uint32_t k_pad,
                                       uint32_t bits2, uint32_t variant) -> bool {
#ifdef BE_HAS_CUBLASLT
            if (me >= 17u && !e->exact_prefill_parity && e->lt_handle && ((k_pad & 127u) == 0u) && ((n_pad & 127u) == 0u)) {
                if (ex::launch_exl3_tiled_tc_prefill(
                        e->lt_handle, exl3_pf_sc, trel, su, sv, x, y,
                        me, n_pad, k_pad, bits2, variant, ex::EXL3_PREFILL_AUTO, e->stream, true, n_out) == cudaSuccess) {
                    e->cur_launches += 4u;
                    return true;
                }
            }
#endif
            ex::launch_exl3_fwht128_scale(x, su, d_exl3_xrot, me, k_pad, 1.0f, true, e->stream, true, k_pad, k_pad);
            ex::launch_exl3_trellis_gemv(trel, d_exl3_xrot, d_exl3_yh, me, n_pad, k_pad, bits2, variant, e->stream, true, n_pad);
            ex::launch_exl3_fwht128_scale(d_exl3_yh, sv, y, me, n_pad, 1.0f / 128.0f, false, e->stream, true, n_out, n_pad);
            e->cur_launches += 3u;
            return true;
        };

        for (uint32_t le = 0u; le < E_loc; ++le) {
            const uint32_t me = static_cast<uint32_t>(exp_toks[le].size());
            if (me == 0u) continue;
            cudaMemcpyAsync(d_exl3_exp_tok, exp_toks[le].data(), me * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
            cudaMemcpyAsync(d_exl3_exp_wt,  exp_wts[le].data(),  me * sizeof(float),   cudaMemcpyHostToDevice, e->stream);
            if (K_pad > K_in) cudaMemsetAsync(d_exl3_exp_x, 0, static_cast<size_t>(me) * K_pad * sizeof(float), e->stream);
            bloodengine::spark::hy41_rt::k_hy41_gather_rows_f32<<<dim3((K_in + 255u) / 256u, me), 256, 0, e->stream>>>(
                d_x_in, d_exl3_exp_tok, d_exl3_exp_x, me, K_in);
            e->cur_launches++;

            const float* g_su = gate.d_su ? (gate.d_su + (gate.exl3_su_per_expert ? static_cast<size_t>(le) * K_pad : 0ULL)) : nullptr;
            const float* u_su = up.d_su   ? (up.d_su   + (up.exl3_su_per_expert   ? static_cast<size_t>(le) * K_pad : 0ULL)) : nullptr;
            const float* d_su = down.d_su ? (down.d_su + (down.exl3_su_per_expert ? static_cast<size_t>(le) * I_pad : 0ULL)) : nullptr;
            const float* g_sv = g_sv_b ? (g_sv_b + static_cast<size_t>(le) * I_pad) : nullptr;
            const float* u_sv = u_sv_b ? (u_sv_b + static_cast<size_t>(le) * I_pad) : nullptr;
            const float* d_sv = d_sv_b ? (d_sv_b + static_cast<size_t>(le) * H_pad) : nullptr;

            run_exl3_exp_linear(g_base + static_cast<size_t>(le) * g_str, g_su, g_sv,
                                d_exl3_exp_x, d_exl3_exp_g, me, I_pad, I_loc, K_pad,
                                gate.eff_exl3_bits2(), gate.exl3_variant);
            run_exl3_exp_linear(u_base + static_cast<size_t>(le) * u_str, u_su, u_sv,
                                d_exl3_exp_x, d_exl3_exp_u, me, I_pad, I_loc, K_pad,
                                up.eff_exl3_bits2(), up.exl3_variant);
            if (I_pad > I_loc) cudaMemsetAsync(d_exl3_act, 0, static_cast<size_t>(me) * I_pad * sizeof(float), e->stream);
            hy::k_hy41_clamped_swiglu<<<dim3((I_loc + 255u) / 256u, me), 256, 0, e->stream>>>(
                d_exl3_exp_g, d_exl3_exp_u, d_exl3_act, me, I_loc, clamp_limit);
            e->cur_launches++;
            run_exl3_exp_linear(d_base + static_cast<size_t>(le) * d_str, d_su, d_sv,
                                d_exl3_act, d_exl3_exp_y, me, H_pad, H_out, I_pad,
                                down.eff_exl3_bits2(), down.exl3_variant);
            bloodengine::spark::hy41_rt::k_hy41_scatter_add_weighted_f32<<<dim3((H_out + 255u) / 256u, me), 256, 0, e->stream>>>(
                d_exl3_exp_y, d_exl3_exp_tok, d_exl3_exp_wt, d_y_out, me, H_out);
            e->cur_launches++;
        }
        return true;
    }

    /* Load local `kv_b_proj [H_full * 448, 512]` (any codec!), dequantize to BF16, split & transpose
     * into `W_UK [H_loc, 512, 192]` and `W_UV [H_loc, 256, 512]` (FP8-g32 when `quant_fp8_g32`, else BF16).
     * Optionally builds untransposed MXFP8 `w_uk_t_dw` & `w_uv_unabs_dw` for SWA Unabsorbed BF16 TC Prefill! */
    static bool load_kv_b_to_uk_uv(
        const TensorStore& ts,
        const std::string& prefix,
        uint32_t h_full,
        uint32_t tp_rank_in,
        uint32_t tp_ws_in,
        bool quant_fp8_g32,
        __nv_bfloat16** out_w_uk,
        __nv_bfloat16** out_w_uv,
        uint8_t** out_uk_fp8,
        __nv_bfloat16** out_uk_sc,
        uint8_t** out_uv_fp8,
        __nv_bfloat16** out_uv_sc,
        uint64_t& tot_bytes,
        cudaStream_t stream,
        bloodengine::spark::hy41::Hy41DenseWeight* out_uk_t_dw = nullptr,
        bloodengine::spark::hy41::Hy41DenseWeight* out_uv_unabs_dw = nullptr)
    {
        namespace hy = bloodengine::spark::hy41;
        *out_w_uk = nullptr; *out_w_uv = nullptr;
        *out_uk_fp8 = nullptr; *out_uk_sc = nullptr;
        *out_uv_fp8 = nullptr; *out_uv_sc = nullptr;

        uint32_t h_start = 0u, h_loc = 0u;
        const uint32_t h_align = bloodengine::spark::hy41_rt::hy41_head_tp_align(h_full, tp_ws_in);
        if (!bloodengine::spark::hy41_rt::hy41_tp_partition(h_full, h_align, tp_rank_in, tp_ws_in, h_start, h_loc)) {
            return false;
        }
        const size_t kvb_elems = static_cast<size_t>(h_loc) * 448ULL * 512ULL;
        const size_t uk_elems  = static_cast<size_t>(h_loc) * 512ULL * 192ULL;
        const size_t uv_elems  = static_cast<size_t>(h_loc) * 256ULL * 512ULL;
        const size_t uk_bytes  = uk_elems * sizeof(__nv_bfloat16);
        const size_t uv_bytes  = uv_elems * sizeof(__nv_bfloat16);

        BeMatrix tmp{};
        uint64_t tmp_bytes = 0ULL;
        __nv_bfloat16* d_kvb_bf16 = nullptr;
        bool own_kvb = false;

        /* Zero-CPU-dequant GPU tile decode when EXL3 TP=3 row slice (e.g. 448*11=4928) is not 128-aligned */
        const uint32_t r0_kvb = h_start * 448u;
        const uint32_t rn_kvb = h_loc * 448u;
        if (ts.has(prefix + ".trellis") && (((r0_kvb & 127u) != 0u) || ((rn_kvb & 127u) != 0u))) {
            if (!load_matrix(ts, prefix, h_full * 448u, 512u, 0u, 0u, 1u, 0u, tmp, tmp_bytes, false)) {
                return false;
            }
            if (cudaMalloc(&d_kvb_bf16, kvb_elems * sizeof(__nv_bfloat16)) != cudaSuccess) {
                tmp.free_gpu();
                return false;
            }
            own_kvb = true;
            if (tmp.kind != MAT_EXL3 ||
                bloodengine::spark::exl3::launch_exl3_decode_tile_bf16(
                    reinterpret_cast<const uint16_t*>(tmp.d_w),
                    tmp.d_exl3_su, tmp.d_exl3_sv, d_kvb_bf16,
                    tmp.exl3_n_pad, tmp.K, r0_kvb, rn_kvb, tmp.bits, tmp.exl3_variant,
                    stream, false) != cudaSuccess) {
                cudaFree(d_kvb_bf16);
                tmp.free_gpu();
                return false;
            }
        } else {
            if (!hy41_load_mat_slice(ts, prefix, r0_kvb, rn_kvb, 512u, 0u, 512u, 0u, tmp, tmp_bytes, false, tp_rank_in)) {
                return false;
            }
            if (tmp.kind == MAT_BF16) {
                d_kvb_bf16 = reinterpret_cast<__nv_bfloat16*>(tmp.d_w);
            } else {
                if (cudaMalloc(&d_kvb_bf16, kvb_elems * sizeof(__nv_bfloat16)) != cudaSuccess) {
                    tmp.free_gpu();
                    return false;
                }
                own_kvb = true;
                if (!dequant_matrix_to_bf16_gpu(tmp, d_kvb_bf16, stream)) {
                    cudaFree(d_kvb_bf16);
                    tmp.free_gpu();
                    return false;
                }
            }
        }

        __nv_bfloat16* d_uk_bf16 = nullptr;
        __nv_bfloat16* d_uv_bf16 = nullptr;
        if (cudaMalloc(&d_uk_bf16, uk_bytes) != cudaSuccess ||
            cudaMalloc(&d_uv_bf16, uv_bytes) != cudaSuccess) {
            if (d_uk_bf16) cudaFree(d_uk_bf16);
            if (d_uv_bf16) cudaFree(d_uv_bf16);
            if (own_kvb) cudaFree(d_kvb_bf16);
            tmp.free_gpu();
            return false;
        }

        bloodengine::spark::hy41_rt::k_hy41_split_kv_b_to_uk_uv<<<
            static_cast<unsigned>((kvb_elems + 255ULL) / 256ULL), 256, 0, stream>>>(
            d_kvb_bf16, d_uk_bf16, d_uv_bf16, h_loc);

        if (out_uk_t_dw && out_uv_unabs_dw) {
            __nv_bfloat16* d_ukt_bf16 = nullptr;
            if (cudaMalloc(&d_ukt_bf16, uk_bytes) == cudaSuccess) {
                bloodengine::spark::hy41_rt::k_hy41_extract_kv_b_knope<<<
                    static_cast<unsigned>((uk_elems + 255ULL) / 256ULL), 256, 0, stream>>>(
                    d_kvb_bf16, d_ukt_bf16, h_loc);
                const __nv_bfloat16* p_uk[1] = {d_ukt_bf16};
                const uint32_t       n_uk[1] = {h_loc * 192u};
                if (hy::build_hy41_dense_concat_gpu(hy::HY41_DENSE_MXFP8, p_uk, n_uk, 1u, 512u, *out_uk_t_dw, stream)) {
                    tot_bytes += static_cast<size_t>(out_uk_t_dw->N) * 512ULL +
                                 static_cast<size_t>(out_uk_t_dw->N) * out_uk_t_dw->K_blk +
                                 static_cast<size_t>(out_uk_t_dw->N_pad) * out_uk_t_dw->K_blk_pad;
                }
                const __nv_bfloat16* p_uv[1] = {d_uv_bf16};
                const uint32_t       n_uv[1] = {h_loc * 256u};
                if (hy::build_hy41_dense_concat_gpu(hy::HY41_DENSE_MXFP8, p_uv, n_uv, 1u, 512u, *out_uv_unabs_dw, stream)) {
                    tot_bytes += static_cast<size_t>(out_uv_unabs_dw->N) * 512ULL +
                                 static_cast<size_t>(out_uv_unabs_dw->N) * out_uv_unabs_dw->K_blk +
                                 static_cast<size_t>(out_uv_unabs_dw->N_pad) * out_uv_unabs_dw->K_blk_pad;
                }
                cudaStreamSynchronize(stream);
                cudaFree(d_ukt_bf16);
            }
        }

        if (quant_fp8_g32) {
            const size_t uk_sc_b = (uk_elems >> 5u) * sizeof(__nv_bfloat16);
            const size_t uv_sc_b = (uv_elems >> 5u) * sizeof(__nv_bfloat16);
            if (cudaMalloc(out_uk_fp8, uk_elems) != cudaSuccess ||
                cudaMalloc(out_uk_sc,  uk_sc_b)  != cudaSuccess ||
                cudaMalloc(out_uv_fp8, uv_elems) != cudaSuccess ||
                cudaMalloc(out_uv_sc,  uv_sc_b)  != cudaSuccess) {
                if (*out_uk_fp8) { cudaFree(*out_uk_fp8); *out_uk_fp8 = nullptr; }
                if (*out_uk_sc)  { cudaFree(*out_uk_sc);  *out_uk_sc  = nullptr; }
                if (*out_uv_fp8) { cudaFree(*out_uv_fp8); *out_uv_fp8 = nullptr; }
                if (*out_uv_sc)  { cudaFree(*out_uv_sc);  *out_uv_sc  = nullptr; }
                cudaStreamSynchronize(stream);
                cudaFree(d_uk_bf16); cudaFree(d_uv_bf16);
                if (own_kvb) cudaFree(d_kvb_bf16);
                tmp.free_gpu();
                return false;
            }
            hy::launch_hy41_quant_bf16_to_fp8_g32(d_uk_bf16, *out_uk_fp8, *out_uk_sc, uk_elems, stream);
            hy::launch_hy41_quant_bf16_to_fp8_g32(d_uv_bf16, *out_uv_fp8, *out_uv_sc, uv_elems, stream);
            cudaStreamSynchronize(stream);
            cudaFree(d_uk_bf16);
            cudaFree(d_uv_bf16);
            tot_bytes += uk_elems + uk_sc_b + uv_elems + uv_sc_b;
        } else {
            cudaStreamSynchronize(stream);
            *out_w_uk = d_uk_bf16;
            *out_w_uv = d_uv_bf16;
            tot_bytes += uk_bytes + uv_bytes;
        }

        if (own_kvb) cudaFree(d_kvb_bf16);
        tmp.free_gpu();
        return true;
    }

    /* Load a small `[N, K]` matrix (e.g. DSA indexer `128x128`) as dense F32 on GPU (supports any codec). */
    static bool load_small_matrix_f32(
        const TensorStore& ts,
        const std::string& prefix,
        uint32_t N,
        uint32_t K,
        float** out_f32,
        uint64_t& tot_bytes,
        cudaStream_t stream)
    {
        BeMatrix tmp{};
        uint64_t tmp_bytes = 0ULL;
        if (!load_matrix(ts, prefix, N, K, 0u, 0u, 1u, 0u, tmp, tmp_bytes, false)) {
            return false;
        }
        const size_t elems = static_cast<size_t>(N) * K;
        if (cudaMalloc(out_f32, elems * sizeof(float)) != cudaSuccess) {
            tmp.free_gpu();
            return false;
        }
        if (tmp.kind == MAT_F32) {
            cudaMemcpyAsync(*out_f32, tmp.d_w, elems * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        } else {
            __nv_bfloat16* d_bf = nullptr;
            bool own_bf = false;
            if (tmp.kind == MAT_BF16) {
                d_bf = reinterpret_cast<__nv_bfloat16*>(tmp.d_w);
            } else {
                if (cudaMalloc(&d_bf, elems * sizeof(__nv_bfloat16)) != cudaSuccess) {
                    cudaFree(*out_f32); *out_f32 = nullptr; tmp.free_gpu();
                    return false;
                }
                own_bf = true;
                if (!dequant_matrix_to_bf16_gpu(tmp, d_bf, stream)) {
                    cudaFree(d_bf); cudaFree(*out_f32); *out_f32 = nullptr; tmp.free_gpu();
                    return false;
                }
            }
            k_eng_bf16_to_f32<<<static_cast<unsigned>((elems + 255ULL) / 256ULL), 256, 0, stream>>>(
                d_bf, *out_f32, elems);
            cudaStreamSynchronize(stream);
            if (own_bf) cudaFree(d_bf);
        }
        cudaStreamSynchronize(stream);
        tmp.free_gpu();
        tot_bytes += elems * sizeof(float);
        return true;
    }

    /* Optional fallback: pack per-expert Affine `experts.{0..E-1}.{proj}.{weight,scales,biases}` into `MOE3D_AFFINE`. */
    static bool load_moe3d_per_expert_affine(
        const TensorStore& ts,
        const std::string& experts_prefix,
        const std::string& proj_name,
        uint32_t e_count,
        uint32_t n_full, uint32_t r_start, uint32_t r_count,
        uint32_t k_full, uint32_t c_start, uint32_t c_count,
        Moe3DProj& out,
        uint64_t& tot_bytes)
    {
        out = Moe3DProj{};
        const std::string p0 = experts_prefix + ".0." + proj_name;
        const TensorEntry* pw0 = ts.get(p0 + ".weight");
        const TensorEntry* ps0 = ts.get(p0 + ".scales");
        const TensorEntry* pb0 = ts.get(p0 + ".biases");
        if (!pw0 || !ps0 || !pb0 || pw0->dtype != "U32" || pw0->shape.size() != 2) return false;
        const uint32_t full_w = static_cast<uint32_t>(pw0->shape[1]);
        const uint32_t full_g = static_cast<uint32_t>(ps0->shape[1]);
        const uint32_t bits   = (full_w * 32u) / k_full;
        const uint32_t gs     = k_full / full_g;
        if ((c_start % gs) != 0u || (c_count % gs) != 0u ||
            ((c_start * bits) % 32u) != 0u || ((c_count * bits) % 32u) != 0u) return false;
        const uint32_t w_loc = (c_count * bits) / 32u, w_off = (c_start * bits) / 32u;
        const uint32_t g_loc = c_count / gs, g_off = c_start / gs;

        std::vector<uint32_t> hw(static_cast<size_t>(e_count) * r_count * w_loc);
        std::vector<uint16_t> hs(static_cast<size_t>(e_count) * r_count * g_loc);
        std::vector<uint16_t> hb(static_cast<size_t>(e_count) * r_count * g_loc);
        std::vector<uint32_t> exp_w;
        if (w_off != 0u || w_loc != full_w) exp_w.resize(static_cast<size_t>(r_count) * full_w);
        std::vector<uint8_t> exp_s, exp_b;
        for (uint32_t ei = 0u; ei < e_count; ++ei) {
            const std::string ep = experts_prefix + "." + std::to_string(ei) + "." + proj_name;
            const TensorEntry* ps = ts.get(ep + ".scales");
            const TensorEntry* pb = ts.get(ep + ".biases");
            if (!ps || !pb) return false;
            const size_t se = (ps->dtype == "F32") ? 4u : 2u;
            const size_t be = (pb->dtype == "F32") ? 4u : 2u;
            if (w_off == 0u && w_loc == full_w) {
                ts.read_named(ep + ".weight", static_cast<uint64_t>(r_start) * full_w * 4ULL,
                              hw.data() + static_cast<size_t>(ei) * r_count * w_loc,
                              static_cast<size_t>(r_count) * w_loc * 4ULL);
            } else {
                ts.read_named(ep + ".weight", static_cast<uint64_t>(r_start) * full_w * 4ULL,
                              exp_w.data(), exp_w.size() * 4ULL);
                for (uint32_t r = 0u; r < r_count; ++r) {
                    memcpy(hw.data() + (static_cast<size_t>(ei) * r_count + r) * w_loc,
                           exp_w.data() + static_cast<size_t>(r) * full_w + w_off,
                           static_cast<size_t>(w_loc) * 4ULL);
                }
            }
            exp_s.resize(static_cast<size_t>(r_count) * full_g * se);
            exp_b.resize(static_cast<size_t>(r_count) * full_g * be);
            ts.read_named(ep + ".scales", static_cast<uint64_t>(r_start) * full_g * se, exp_s.data(), exp_s.size());
            ts.read_named(ep + ".biases", static_cast<uint64_t>(r_start) * full_g * be, exp_b.data(), exp_b.size());
            for (uint32_t r = 0u; r < r_count; ++r) {
                uint16_t* ds = hs.data() + (static_cast<size_t>(ei) * r_count + r) * g_loc;
                uint16_t* db = hb.data() + (static_cast<size_t>(ei) * r_count + r) * g_loc;
                const uint8_t* srow = exp_s.data() + (static_cast<size_t>(r) * full_g + g_off) * se;
                const uint8_t* brow = exp_b.data() + (static_cast<size_t>(r) * full_g + g_off) * be;
                if (ps->dtype == "BF16") memcpy(ds, srow, static_cast<size_t>(g_loc) * 2ULL);
                else for (uint32_t g = 0u; g < g_loc; ++g) ds[g] = host_f32_to_bf16(host_elem_to_f32(srow, ps->dtype, g));
                if (pb->dtype == "BF16") memcpy(db, brow, static_cast<size_t>(g_loc) * 2ULL);
                else for (uint32_t g = 0u; g < g_loc; ++g) db[g] = host_f32_to_bf16(host_elem_to_f32(brow, pb->dtype, g));
            }
        }
        void *d_w = nullptr, *d_s = nullptr, *d_b = nullptr;
        cudaMalloc(&d_w, hw.size() * 4ULL); cudaMemcpy(d_w, hw.data(), hw.size() * 4ULL, cudaMemcpyHostToDevice);
        cudaMalloc(&d_s, hs.size() * 2ULL); cudaMemcpy(d_s, hs.data(), hs.size() * 2ULL, cudaMemcpyHostToDevice);
        cudaMalloc(&d_b, hb.size() * 2ULL); cudaMemcpy(d_b, hb.data(), hb.size() * 2ULL, cudaMemcpyHostToDevice);
        tot_bytes += hw.size() * 4ULL + hs.size() * 2ULL + hb.size() * 2ULL;

        out.kind = bloodengine::spark::moe3d::MOE3D_AFFINE;
        out.E = e_count; out.N = r_count; out.K = c_count;
        out.bits = bits; out.gs = gs; out.wpr = w_loc;
        out.d_w = d_w; out.d_s = d_s; out.d_b = d_b;
        out.row_offset = 0u; out.stride_n = r_count;
        (void)n_full;
        return true;
    }

    static void embed_lookup(be_engine* e, const int32_t* d_ids, float* d_out, uint32_t M) {
        const uint32_t H = e->info.hidden_size;
        if (e->embed_tokens.kind == MAT_JANG_AFFINE) {
            k_eng_embed_affine<<<dim3((H + 255u) / 256u, M), 256, 0, e->stream>>>(
                reinterpret_cast<const uint32_t*>(e->embed_tokens.d_w),
                reinterpret_cast<const __nv_bfloat16*>(e->embed_tokens.d_s),
                reinterpret_cast<const __nv_bfloat16*>(e->embed_tokens.d_b),
                d_ids, d_out, M, H, e->embed_tokens.bits, e->embed_tokens.gs,
                e->embed_tokens.wpr, e->embed_scale);
        } else if (e->embed_tokens.kind == MAT_FP4_MICRO) {
            k_eng_embed_fp4_micro<<<dim3((H + 255u) / 256u, M), 256, 0, e->stream>>>(
                reinterpret_cast<const uint32_t*>(e->embed_tokens.d_w),
                reinterpret_cast<const uint8_t*>(e->embed_tokens.d_s),
                d_ids, d_out, M, H, e->embed_tokens.bits, e->embed_tokens.global_mult, e->embed_scale);
        } else if (e->embed_tokens.kind == MAT_GGUF_Q4_0 || e->embed_tokens.kind == MAT_GGUF_Q8_0) {
            k_eng_embed_dense<<<dim3((H + 255u) / 256u, M), 256, 0, e->stream>>>(
                e->embed_tokens.d_w, d_ids, d_out, M, H, 0u, e->embed_scale);
        } else {
            const uint32_t dt = (e->embed_tokens.kind == MAT_F32) ? 0u
                              : ((e->embed_tokens.kind == MAT_BF16) ? 1u : 2u);
            k_eng_embed_dense<<<dim3((H + 255u) / 256u, M), 256, 0, e->stream>>>(
                e->embed_tokens.d_w, d_ids, d_out, M, H, dt, e->embed_scale);
        }
        e->cur_launches++;
        if (e->embed_tokens.d_signs != nullptr && e->embed_tokens.had_block >= 64u &&
            (H % e->embed_tokens.had_block) == 0u) {
            k_eng_prism_fwht_rows<<<dim3(H / e->embed_tokens.had_block, M), 256, 0, e->stream>>>(
                d_out, e->embed_tokens.d_signs, d_out, M, H, e->embed_tokens.had_block, 1u);
            e->cur_launches++;
        }
    }

    static bool file_is_reg(const std::string& p) {
        struct stat st{};
        return (::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode));
    }

    void invalidate_graphs() {
        for (auto& kv : target_graphs) {
            for (uint32_t s = 0u; s < kv.second.num_segs && s < 5u; ++s) {
                if (kv.second.execs[s]) cudaGraphExecDestroy(kv.second.execs[s]);
            }
        }
        target_graphs.clear();
        for (auto& kv : batch.graphs) {
            for (uint32_t s = 0u; s < kv.second.num_segs && s < 5u; ++s) {
                if (kv.second.execs[s]) cudaGraphExecDestroy(kv.second.execs[s]);
            }
        }
        batch.graphs.clear();
        for (auto& kv : dfly_graphs) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        dfly_graphs.clear();
    }

    /* Convert F32 `hc_fn` [gates, 4*D] -> BF16 for Multi-CTA Super-iHC & free F32 source */
    static void conv_hc_fn_to_bf16(float*& d_f32, __nv_bfloat16*& d_bf16, size_t elems, cudaStream_t stream) {
        if (!d_f32 || elems == 0ULL) return;
        if (cudaMalloc(&d_bf16, elems * sizeof(__nv_bfloat16)) != cudaSuccess) {
            d_bf16 = nullptr;
            return;
        }
        bloodengine::spark::hy41::k_hy41_f32_to_bf16_vec<<<
            static_cast<unsigned>((elems + 255ULL) / 256ULL), 256, 0, stream>>>(d_f32, d_bf16, elems);
        cudaStreamSynchronize(stream);
        cudaFree(d_f32);
        d_f32 = nullptr;
    }

    /* Convert F32 norm vector -> BF16 GPU copy (retains F32 source for fallback path) */
    static void make_norm_bf16(const float* d_f32, __nv_bfloat16*& d_bf16, uint32_t len, cudaStream_t stream) {
        if (!d_f32 || len == 0u) return;
        if (d_bf16) { cudaFree(d_bf16); d_bf16 = nullptr; }
        if (cudaMalloc(&d_bf16, static_cast<size_t>(len) * sizeof(__nv_bfloat16)) != cudaSuccess) {
            d_bf16 = nullptr;
            return;
        }
        bloodengine::spark::hy41::k_hy41_f32_to_bf16_vec<<<(len + 255u) / 256u, 256, 0, stream>>>(d_f32, d_bf16, len);
    }

    static double parse_meminfo_avail_gib() {
        FILE* f = std::fopen("/proc/meminfo", "r");
        if (!f) return 0.0;
        char line[256];
        double gib = 0.0;
        while (std::fgets(line, sizeof(line), f)) {
            unsigned long long kb = 0ULL;
            if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
                gib = static_cast<double>(kb) / (1024.0 * 1024.0);
                break;
            }
        }
        std::fclose(f);
        return gib;
    }

    /* Reusable host scratch + 8-thread coalesced O_DIRECT NVFP4 per-layer expert loader
     * (reads all 512 x 3 experts sorted by file offset in <= 8 MiB coalesced chunks: 74s -> ~12s!) */
    struct Nvfp4LayerLoadBuf {
        std::vector<uint8_t> hw_g, hs_g, hw_u, hs_u, hw_d, hs_d;
        std::vector<float>   hinv_g, hinv_u, hinv_d;
        void ensure(uint32_t e_count, uint32_t inter_loc, uint32_t lat_dim) {
            const size_t gu_w = static_cast<size_t>(e_count) * inter_loc * (lat_dim / 2u);
            const size_t gu_s = static_cast<size_t>(e_count) * inter_loc * (lat_dim / 16u);
            const size_t dn_w = static_cast<size_t>(e_count) * lat_dim * (inter_loc / 2u);
            const size_t dn_s = static_cast<size_t>(e_count) * lat_dim * (inter_loc / 16u);
            if (hw_g.size() != gu_w) hw_g.resize(gu_w);
            if (hs_g.size() != gu_s) hs_g.resize(gu_s);
            if (hw_u.size() != gu_w) hw_u.resize(gu_w);
            if (hs_u.size() != gu_s) hs_u.resize(gu_s);
            if (hw_d.size() != dn_w) hw_d.resize(dn_w);
            if (hs_d.size() != dn_s) hs_d.resize(dn_s);
            hinv_g.assign(e_count, 1.0f);
            hinv_u.assign(e_count, 1.0f);
            hinv_d.assign(e_count, 1.0f);
        }
    };

    static bool load_hy41_nvfp4_layer_experts_parallel(
        const TensorStore& ts,
        const std::string& ep_base,
        uint32_t e_count,
        uint32_t moe_inter_full, uint32_t r_start, uint32_t inter_loc,
        uint32_t lat_dim,
        Moe3DProj& out_gate, Moe3DProj& out_up, Moe3DProj& out_down,
        Nvfp4LayerLoadBuf& buf,
        uint64_t& tot_bytes,
        cudaStream_t stream)
    {
        if ((r_start % 16u) != 0u || (inter_loc % 16u) != 0u || (lat_dim % 16u) != 0u) return false;
        buf.ensure(e_count, inter_loc, lat_dim);

        const uint32_t gu_kb   = lat_dim / 2u;
        const uint32_t gu_gb   = lat_dim / 16u;
        const uint32_t dn_kbf  = moe_inter_full / 2u;
        const uint32_t dn_kbl  = inter_loc / 2u;
        const uint32_t dn_coff = r_start / 2u;
        const uint32_t dn_gf   = moe_inter_full / 16u;
        const uint32_t dn_gl   = inter_loc / 16u;
        const uint32_t dn_goff = r_start / 16u;

        enum SpanKind : uint8_t { SPAN_DIRECT = 0, SPAN_COLSLICE = 1, SPAN_GSCALE = 2 };
        struct ReadSpan {
            const std::string* file;
            uint64_t file_off;
            size_t   file_len;
            uint8_t* dst;
            float*   dst_inv;
            uint32_t rows;
            uint32_t src_stride;
            uint32_t src_off;
            uint32_t dst_stride;
            SpanKind kind;
            uint8_t  gs_dtype; /* 0=F32, 1=BF16, 2=F16 */
        };

        std::vector<ReadSpan> spans;
        spans.reserve(static_cast<size_t>(e_count) * 9ULL);

        auto dtype_code = [](const std::string& dt) -> uint8_t {
            if (dt == "BF16") return 1u;
            if (dt == "F16")  return 2u;
            return 0u;
        };

        for (uint32_t ei = 0u; ei < e_count; ++ei) {
            const std::string e_str = ep_base + "." + std::to_string(ei) + ".";
            const char* pnames[3] = {"gate_proj", "up_proj", "down_proj"};
            uint8_t* hw_arr[3]    = {buf.hw_g.data(), buf.hw_u.data(), buf.hw_d.data()};
            uint8_t* hs_arr[3]    = {buf.hs_g.data(), buf.hs_u.data(), buf.hs_d.data()};
            float*   hi_arr[3]    = {buf.hinv_g.data(), buf.hinv_u.data(), buf.hinv_d.data()};

            for (int pi = 0; pi < 3; ++pi) {
                const std::string ep = e_str + pnames[pi];
                const TensorEntry* pw  = ts.get(ep + ".weight_packed");
                const TensorEntry* ps  = ts.get(ep + ".weight_scale");
                const TensorEntry* pgs = ts.get(ep + ".weight_global_scale");
                if (!pw || !ps) return false;

                if (pi < 2) {
                    const size_t w_len = static_cast<size_t>(inter_loc) * gu_kb;
                    const size_t s_len = static_cast<size_t>(inter_loc) * gu_gb;
                    spans.push_back(ReadSpan{
                        &pw->file, pw->data_off + static_cast<uint64_t>(r_start) * gu_kb, w_len,
                        hw_arr[pi] + static_cast<size_t>(ei) * w_len, nullptr,
                        0u, 0u, 0u, 0u, SPAN_DIRECT, 0u});
                    spans.push_back(ReadSpan{
                        &ps->file, ps->data_off + static_cast<uint64_t>(r_start) * gu_gb, s_len,
                        hs_arr[pi] + static_cast<size_t>(ei) * s_len, nullptr,
                        0u, 0u, 0u, 0u, SPAN_DIRECT, 0u});
                } else if (dn_coff == 0u && dn_kbl == dn_kbf) {
                    const size_t w_len = static_cast<size_t>(lat_dim) * dn_kbl;
                    const size_t s_len = static_cast<size_t>(lat_dim) * dn_gl;
                    spans.push_back(ReadSpan{
                        &pw->file, pw->data_off, w_len,
                        hw_arr[2] + static_cast<size_t>(ei) * w_len, nullptr,
                        0u, 0u, 0u, 0u, SPAN_DIRECT, 0u});
                    spans.push_back(ReadSpan{
                        &ps->file, ps->data_off, s_len,
                        hs_arr[2] + static_cast<size_t>(ei) * s_len, nullptr,
                        0u, 0u, 0u, 0u, SPAN_DIRECT, 0u});
                } else {
                    const size_t w_full = static_cast<size_t>(lat_dim) * dn_kbf;
                    const size_t s_full = static_cast<size_t>(lat_dim) * dn_gf;
                    spans.push_back(ReadSpan{
                        &pw->file, pw->data_off, w_full,
                        hw_arr[2] + static_cast<size_t>(ei) * lat_dim * dn_kbl, nullptr,
                        lat_dim, dn_kbf, dn_coff, dn_kbl, SPAN_COLSLICE, 0u});
                    spans.push_back(ReadSpan{
                        &ps->file, ps->data_off, s_full,
                        hs_arr[2] + static_cast<size_t>(ei) * lat_dim * dn_gl, nullptr,
                        lat_dim, dn_gf, dn_goff, dn_gl, SPAN_COLSLICE, 0u});
                }
                if (pgs && pgs->byte_len > 0ULL && pgs->byte_len <= 8ULL) {
                    spans.push_back(ReadSpan{
                        &pgs->file, pgs->data_off, static_cast<size_t>(pgs->byte_len),
                        nullptr, &hi_arr[pi][ei],
                        0u, 0u, 0u, 0u, SPAN_GSCALE, dtype_code(pgs->dtype)});
                }
            }
        }

        std::sort(spans.begin(), spans.end(), [](const ReadSpan& a, const ReadSpan& b) {
            if (*a.file != *b.file) return *a.file < *b.file;
            return a.file_off < b.file_off;
        });

        struct IoChunk {
            const std::string* file;
            uint64_t off;
            uint64_t end;
            size_t   span_beg;
            size_t   span_end;
        };
        std::vector<IoChunk> chunks;
        chunks.reserve(spans.size() / 8u + 16u);
        constexpr uint64_t kMaxGap   = 65536ULL;
        constexpr uint64_t kMaxChunk = 8ULL * 1024ULL * 1024ULL;
        for (size_t i = 0; i < spans.size();) {
            IoChunk ck{spans[i].file, spans[i].file_off, spans[i].file_off + spans[i].file_len, i, i + 1u};
            size_t j = i + 1u;
            while (j < spans.size() && *spans[j].file == *ck.file) {
                const uint64_t s_off = spans[j].file_off;
                const uint64_t s_end = s_off + spans[j].file_len;
                const uint64_t n_end = (s_end > ck.end) ? s_end : ck.end;
                if (s_off <= ck.end + kMaxGap && (n_end - ck.off) <= kMaxChunk) {
                    ck.end = n_end;
                    ck.span_end = ++j;
                } else {
                    break;
                }
            }
            chunks.push_back(ck);
            i = j;
        }

        std::atomic<size_t> next_ck{0};
        std::atomic<int>    failed{0};
        const unsigned n_threads = static_cast<unsigned>(std::min<size_t>(8u, std::max<size_t>(1u, chunks.size())));

        auto worker = [&]() {
            std::unordered_map<std::string, std::pair<int, bool>> fds; /* (fd, is_direct) */
            void*  io_buf     = nullptr;
            size_t io_buf_cap = 0u;

            auto ensure_buf = [&](size_t need) -> uint8_t* {
                if (need <= io_buf_cap && io_buf) return reinterpret_cast<uint8_t*>(io_buf);
                if (io_buf) std::free(io_buf);
                io_buf = nullptr; io_buf_cap = 0u;
                const size_t cap = (need + 4095ULL) & ~4095ULL;
                if (posix_memalign(&io_buf, 4096u, cap) != 0) return nullptr;
                io_buf_cap = cap;
                return reinterpret_cast<uint8_t*>(io_buf);
            };

            auto get_fd = [&](const std::string& path, bool& is_direct) -> int {
                auto it = fds.find(path);
                if (it != fds.end()) { is_direct = it->second.second; return it->second.first; }
                int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
                is_direct = (fd >= 0);
                if (fd < 0) fd = ::open(path.c_str(), O_RDONLY);
                if (fd >= 0) fds.emplace(path, std::make_pair(fd, is_direct));
                return fd;
            };

            while (failed.load(std::memory_order_relaxed) == 0) {
                const size_t ci = next_ck.fetch_add(1u, std::memory_order_relaxed);
                if (ci >= chunks.size()) break;
                const IoChunk& ck = chunks[ci];
                bool is_direct = false;
                const int fd = get_fd(*ck.file, is_direct);
                if (fd < 0) { failed.store(1, std::memory_order_relaxed); break; }

                const uint64_t read_off = is_direct ? (ck.off & ~4095ULL) : ck.off;
                const uint64_t raw_end  = ck.end;
                const size_t   read_len = is_direct
                    ? static_cast<size_t>(((raw_end - read_off) + 4095ULL) & ~4095ULL)
                    : static_cast<size_t>(raw_end - read_off);
                uint8_t* ptr = ensure_buf(read_len);
                if (!ptr) { failed.store(1, std::memory_order_relaxed); break; }

                size_t got = 0u;
                while (got < read_len) {
                    const ssize_t r = ::pread(fd, ptr + got, read_len - got, static_cast<off_t>(read_off + got));
                    if (r < 0) {
                        if (errno == EINTR) continue;
                        break;
                    }
                    if (r == 0) break; /* EOF near aligned tail is fine as long as raw_end was read */
                    got += static_cast<size_t>(r);
                }
                if (read_off + got < raw_end) {
                    failed.store(1, std::memory_order_relaxed);
                    break;
                }
#ifdef POSIX_FADV_DONTNEED
                if (!is_direct) {
                    (void)posix_fadvise(fd, static_cast<off_t>(read_off), static_cast<off_t>(raw_end - read_off), POSIX_FADV_DONTNEED);
                }
#endif
                for (size_t si = ck.span_beg; si < ck.span_end; ++si) {
                    const ReadSpan& sp = spans[si];
                    const uint8_t* src = ptr + static_cast<size_t>(sp.file_off - read_off);
                    if (sp.kind == SPAN_DIRECT) {
                        std::memcpy(sp.dst, src, sp.file_len);
                    } else if (sp.kind == SPAN_COLSLICE) {
                        for (uint32_t r = 0u; r < sp.rows; ++r) {
                            std::memcpy(sp.dst + static_cast<size_t>(r) * sp.dst_stride,
                                        src + static_cast<size_t>(r) * sp.src_stride + sp.src_off,
                                        sp.dst_stride);
                        }
                    } else {
                        float gs_val = 1.0f;
                        if (sp.gs_dtype == 1u)      gs_val = host_elem_to_f32(src, "BF16", 0);
                        else if (sp.gs_dtype == 2u) gs_val = host_elem_to_f32(src, "F16",  0);
                        else                        gs_val = host_elem_to_f32(src, "F32",  0);
                        *sp.dst_inv = (gs_val != 0.0f && std::isfinite(gs_val)) ? (1.0f / gs_val) : 1.0f;
                    }
                }
            }
            if (io_buf) std::free(io_buf);
            for (auto& kv : fds) ::close(kv.second.first);
        };

        std::vector<std::thread> ths;
        ths.reserve(n_threads);
        for (unsigned t = 0u; t < n_threads; ++t) ths.emplace_back(worker);
        for (auto& th : ths) th.join();
        if (failed.load() != 0) return false;

        auto upload_proj = [&](const std::vector<uint8_t>& hw, const std::vector<uint8_t>& hs,
                               const std::vector<float>& hinv, uint32_t r_cnt, uint32_t c_cnt,
                               Moe3DProj& out) -> bool {
            out = Moe3DProj{};
            void *d_w = nullptr, *d_s = nullptr, *d_inv = nullptr;
            if (cudaMalloc(&d_w, hw.size()) != cudaSuccess ||
                cudaMalloc(&d_s, hs.size()) != cudaSuccess ||
                cudaMalloc(&d_inv, hinv.size() * sizeof(float)) != cudaSuccess) {
                if (d_w) cudaFree(d_w);
                if (d_s) cudaFree(d_s);
                if (d_inv) cudaFree(d_inv);
                return false;
            }
            cudaMemcpyAsync(d_w, hw.data(), hw.size(), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_s, hs.data(), hs.size(), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_inv, hinv.data(), hinv.size() * sizeof(float), cudaMemcpyHostToDevice, stream);
            tot_bytes += hw.size() + hs.size() + hinv.size() * sizeof(float);
            out.kind = bloodengine::spark::moe3d::MOE3D_NVFP4;
            out.E = e_count; out.N = r_cnt; out.K = c_cnt;
            out.bits = 4u; out.gs = 16u; out.wpr = c_cnt / 2u;
            out.d_w = d_w; out.d_s = d_s; out.d_b = d_inv;
            out.row_offset = 0u; out.stride_n = r_cnt;
            return true;
        };

        const bool ok = upload_proj(buf.hw_g, buf.hs_g, buf.hinv_g, inter_loc, lat_dim, out_gate) &&
                        upload_proj(buf.hw_u, buf.hs_u, buf.hinv_u, inter_loc, lat_dim, out_up) &&
                        upload_proj(buf.hw_d, buf.hs_d, buf.hinv_d, lat_dim, inter_loc, out_down);
        cudaStreamSynchronize(stream);
        return ok;
    }

    /* Pack 1..5 BF16 or 8-bit Unsigned Affine `BeMatrix`es into a single fused `Hy41DenseWeight` & free originals immediately */
    static inline bool dense_part_eligible(const BeMatrix& m, bloodengine::spark::hy41::Hy41DenseKind dk, bool allow_bias) {
        if (!m.d_w || m.N == 0u || m.K == 0u) return false;
        if (!allow_bias && m.d_bias != nullptr) return false;
        if (m.kind == MAT_BF16) return true;
        if (dk == bloodengine::spark::hy41::HY41_DENSE_MXFP8 &&
            m.kind == MAT_JANG_AFFINE && m.bits == 8u &&
            m.d_s != nullptr && m.d_b != nullptr &&
            m.gs > 0u && (m.gs & 3u) == 0u && (m.K % m.gs) == 0u) {
            return true;
        }
        return false;
    }

    bool pack_dense_from_bf16(
        BeMatrix* const* mats, uint32_t num_parts,
        bloodengine::spark::hy41::Hy41DenseWeight& out,
        cudaStream_t stream,
        bool allow_bias = false,
        float** saved_biases = nullptr,
        bool keep_aff8 = false)
    {
        namespace hy = bloodengine::spark::hy41;
        if (dense_kind == hy::HY41_DENSE_NONE || num_parts == 0u || num_parts > 5u) return false;
        const uint32_t K = mats[0]->K;
        if (K == 0u || (K & 31u) != 0u) return false;
        bool any_aff8 = false, all_aff8 = true;
        for (uint32_t i = 0u; i < num_parts; ++i) {
            if (!mats[i] || mats[i]->K != K || !dense_part_eligible(*mats[i], dense_kind, allow_bias)) {
                return false;
            }
            if (mats[i]->kind == MAT_JANG_AFFINE) any_aff8 = true;
            else                                  all_aff8 = false;
        }
        bool ok = false;
        if (any_aff8) {
            hy::Hy41DensePartSpec specs[5]{};
            for (uint32_t i = 0u; i < num_parts; ++i) {
                specs[i].N = mats[i]->N;
                if (mats[i]->kind == MAT_JANG_AFFINE) {
                    specs[i].is_aff8 = true;
                    specs[i].aff_w   = reinterpret_cast<const uint32_t*>(mats[i]->d_w);
                    specs[i].aff_s   = reinterpret_cast<const __nv_bfloat16*>(mats[i]->d_s);
                    specs[i].aff_b   = reinterpret_cast<const __nv_bfloat16*>(mats[i]->d_b);
                    specs[i].gs      = mats[i]->gs;
                    specs[i].wpr     = mats[i]->wpr;
                } else {
                    specs[i].is_aff8 = false;
                    specs[i].bf16_w  = reinterpret_cast<const __nv_bfloat16*>(mats[i]->d_w);
                }
            }
            ok = hy::build_hy41_mxfp8_concat_mixed_gpu(specs, num_parts, K, out, stream);
        } else {
            const __nv_bfloat16* ptrs[5]{};
            uint32_t ns[5]{};
            for (uint32_t i = 0u; i < num_parts; ++i) {
                ptrs[i] = reinterpret_cast<const __nv_bfloat16*>(mats[i]->d_w);
                ns[i]   = mats[i]->N;
            }
            ok = hy::build_hy41_dense_concat_gpu(dense_kind, ptrs, ns, num_parts, K, out, stream);
        }
        if (!ok) return false;
        cudaStreamSynchronize(stream);
        if (keep_aff8 && all_aff8) return true; /* the 8-bit parts stay for short rows, see free_short_row_aff8 */
        for (uint32_t i = 0u; i < num_parts; ++i) {
            if (saved_biases && mats[i]->d_bias) {
                saved_biases[i] = mats[i]->d_bias;
                mats[i]->d_bias = nullptr; /* transfer ownership before free_gpu */
            }
            mats[i]->free_gpu();
        }
        return true;
    }

    /* Writing (up to 16 rows) is faster on the 8-bit qkvl and o_proj, reading on their MXFP8 form, so one Spark keeps
     * both where memory allows. Loading must not fail because of them: it checks the free memory as it
     * goes, and drops the 8-bit ones for good when it gets short. */
    static constexpr double kShortRowAff8MinFreeGib = 10.0;
    bool keep_short_row_aff8 = false;

    bool has_short_row_aff8() const {
        for (const auto& L : layers) {
            if ((L.qkvl_dw.valid() && L.q_a_proj.kind == MAT_JANG_AFFINE) ||
                (L.o_proj_dw.valid() && L.o_proj.kind == MAT_JANG_AFFINE)) return true;
        }
        return false;
    }
    void free_short_row_aff8() {
        keep_short_row_aff8 = false;
        auto drop = [&](BeMatrix& m) { hy41_detach_pool_mat(m); m.free_gpu(); };
        for (auto& L : layers) {
            if (L.qkvl_dw.valid()) { drop(L.q_a_proj); drop(L.kv_a_proj); drop(L.linear_gate); }
            if (L.o_proj_dw.valid()) drop(L.o_proj);
        }
    }
    void trim_short_row_aff8() {
        if (!keep_short_row_aff8) return;
        const double avail = parse_meminfo_avail_gib();
        if (avail >= kShortRowAff8MinFreeGib) return;
        fprintf(stderr, "[Hy41] %.1f GiB free: writing uses the MXFP8 qkvl and o_proj, their 8-bit copies are dropped.\n", avail);
        free_short_row_aff8();
    }

    bool run_dense_dw(
        be_engine* e,
        const bloodengine::spark::hy41::Hy41DenseWeight& dw,
        const float* d_x,
        float* d_y,
        uint32_t M,
        bool act_already_quantized = false)
    {
        namespace hy = bloodengine::spark::hy41;
        if (!dw.valid()) return false;
        if (M > 16u && dw.kind == hy::HY41_DENSE_BF16) {
            BeMatrix wrap{};
            wrap.kind = MAT_BF16;
            wrap.d_w  = dw.w_bf16;
            wrap.N    = dw.N;
            wrap.K    = dw.K;
            run_linear(e, wrap, d_x, d_y, M, false);
            return true;
        }
        const bool ok = hy::launch_hy41_dense_linear(d_x, dw, d_y, M, mx_ws, e->stream, act_already_quantized);
        if (ok) {
            e->cur_launches += (M > 16u && dw.kind == hy::HY41_DENSE_MXFP8 && !act_already_quantized) ? 2u : 1u;
        }
        return ok;
    }

    /* Zero-host-loop 12-CTA GPU-Side DSA Indexer Rollback + `d_last_h_post_norm` / `dfly.d_last_topk` restore */
    void rollback_if_needed(be_engine* e, uint32_t new_pos) {
        namespace hy = bloodengine::spark::hy41;
        if (new_pos >= last_seq_len) return;
        if (eng_tok_history.size() > new_pos) eng_tok_history.resize(new_pos);

        if (!dsa_layer_ids.empty() && h_rb_descs_pin && d_rb_descs) {
            const uint32_t n_dsa = static_cast<uint32_t>(dsa_layer_ids.size());
            const float* hidden_src = nullptr;
            if (new_pos > 0u && last_fwd_M > 0u && last_fwd_M <= 16u &&
                (new_pos - 1u) >= last_fwd_start_pos && (new_pos - 1u) < (last_fwd_start_pos + last_fwd_M)) {
                hidden_src = d_verify_h_post_norm + static_cast<size_t>((new_pos - 1u) - last_fwd_start_pos) * hidden_size;
            }
            const uint32_t g_keep = new_pos >> 2u;
            const uint32_t repool_start = (g_keep > 0u) ? (g_keep - 1u) : 0u;
            const uint32_t repool_cnt   = (g_keep > 0u) ? 1u : 0u;

            for (uint32_t di = 0u; di < n_dsa; ++di) {
                const Layer& L = layers[dsa_layer_ids[di]];
                hy::Hy41RollbackDsaDesc& dsc = h_rb_descs_pin[di];
                dsc = hy::Hy41RollbackDsaDesc{};
                dsc.k_tok_cache  = L.d_k_tok_cache;
                dsc.k_grp_cache  = L.d_k_grp_cache;
                dsc.W_kv         = L.d_ix_w_kv;
                dsc.W_kg         = L.d_ix_w_kg;
                dsc.intra_ape    = L.d_ix_intra_ape;
                dsc.key_norm     = L.d_ix_key_norm;
                dsc.repool_start = repool_start;
                dsc.repool_cnt   = (L.has_indexer && L.d_k_tok_cache && L.d_k_grp_cache) ? repool_cnt : 0u;
                if (dfly.loaded && L.dfly_target_slot >= 0 && new_pos > 0u) {
                    const int slot = L.dfly_target_slot;
                    if (dfly.last_topk_rows[slot] > 1u &&
                        (new_pos - 1u) >= dfly.last_topk_start_pos[slot] &&
                        (new_pos - 1u) < (dfly.last_topk_start_pos[slot] + dfly.last_topk_rows[slot])) {
                        const uint32_t r = (new_pos - 1u) - dfly.last_topk_start_pos[slot];
                        if (r > 0u) {
                            dsc.topk_src    = dfly.d_last_topk[slot] + static_cast<size_t>(r) * hy::kIdxTopK;
                            dsc.topk_dst    = dfly.d_last_topk[slot];
                            dsc.topk_copy_n = hy::kIdxTopK;
                        }
                        dfly.last_topk_start_pos[slot] = new_pos - 1u;
                        dfly.last_topk_rows[slot]      = 1u;
                    }
                }
            }
            cudaMemcpyAsync(d_rb_descs, h_rb_descs_pin, static_cast<size_t>(n_dsa) * sizeof(hy::Hy41RollbackDsaDesc),
                            cudaMemcpyHostToDevice, e->stream);
            hy::k_hy41_rollback_dsa_batched<<<n_dsa, 256, 0, e->stream>>>(
                d_rb_descs, d_inv_freq_dsa, hidden_src, d_last_h_post_norm,
                hidden_size, hy::kRopeThetaDsa, rms_eps);
            e->cur_launches++;
            if (hidden_src) {
                last_h_pos = new_pos - 1u;
                last_fwd_M = 0u;
            }
        }
        last_seq_len = new_pos;
    }

    bool ensure_swa_unabs_scratch(uint32_t mc, uint32_t kv_rows) {
        if (mc <= swa_unabs_m_cap && kv_rows <= swa_unabs_kv_cap && d_swa_q_bf16 != nullptr && d_swa_ckv_bf16 != nullptr) return true;
        if (d_swa_ckv_f32)    { cudaFree(d_swa_ckv_f32);    d_swa_ckv_f32    = nullptr; }
        if (d_swa_ckv_bf16)   { cudaFree(d_swa_ckv_bf16);   d_swa_ckv_bf16   = nullptr; }
        if (d_swa_kpe_bf16)   { cudaFree(d_swa_kpe_bf16);   d_swa_kpe_bf16   = nullptr; }
        if (d_swa_q_bf16)     { cudaFree(d_swa_q_bf16);     d_swa_q_bf16     = nullptr; }
        if (d_swa_knope_bf16) { cudaFree(d_swa_knope_bf16); d_swa_knope_bf16 = nullptr; }
        if (d_swa_v_bf16)     { cudaFree(d_swa_v_bf16);     d_swa_v_bf16     = nullptr; }
        const uint32_t m_cap  = (mc + 63u) & ~63u;
        const uint32_t kv_cap = (kv_rows + 63u) & ~63u;
        if (cudaMalloc(&d_swa_ckv_f32,    static_cast<size_t>(kv_cap) * 512ULL * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_swa_ckv_bf16,   static_cast<size_t>(kv_cap) * 512ULL * sizeof(__nv_bfloat16)) != cudaSuccess ||
            cudaMalloc(&d_swa_kpe_bf16,   static_cast<size_t>(kv_cap) * 64ULL  * sizeof(__nv_bfloat16)) != cudaSuccess ||
            cudaMalloc(&d_swa_q_bf16,     static_cast<size_t>(m_cap)  * max_h_loc * 256ULL * sizeof(__nv_bfloat16)) != cudaSuccess ||
            cudaMalloc(&d_swa_knope_bf16, static_cast<size_t>(kv_cap) * max_h_loc * 192ULL * sizeof(__nv_bfloat16)) != cudaSuccess ||
            cudaMalloc(&d_swa_v_bf16,     static_cast<size_t>(kv_cap) * max_h_loc * 256ULL * sizeof(__nv_bfloat16)) != cudaSuccess) {
            swa_unabs_m_cap = swa_unabs_kv_cap = 0u;
            return false;
        }
        swa_unabs_m_cap  = m_cap;
        swa_unabs_kv_cap = kv_cap;
        return true;
    }

    bool ensure_scratch(uint32_t M) {
        const uint32_t M_pad = (M + 15u) & ~15u;
        if (M_pad <= scratch_m_cap) return true;
        invalidate_graphs();
        if (d_H)                 cudaFree(d_H);
        if (d_post_a)            cudaFree(d_post_a);
        if (d_post_b)            cudaFree(d_post_b);
        if (d_ihc_partial)       cudaFree(d_ihc_partial);
        if (d_xnorm)             cudaFree(d_xnorm);
        if (d_branch)            cudaFree(d_branch);
        if (d_branch_local_bf16) cudaFree(d_branch_local_bf16);
        if (d_q_a)               cudaFree(d_q_a);
        if (d_kv_a)              cudaFree(d_kv_a);
        if (d_q_pe)              cudaFree(d_q_pe);
        if (d_attn_buf0)         cudaFree(d_attn_buf0);
        if (d_attn_buf1)         cudaFree(d_attn_buf1);
        if (d_work_a)            cudaFree(d_work_a);
        if (d_work_b)            cudaFree(d_work_b);

        const uint32_t D = hidden_size;
        const uint32_t dense_loc = (dense_inter + tp_ws - 1u) / tp_ws;
        const uint32_t pb = (D + 127u) / 128u;
        work_a_stride = std::max<uint32_t>(
            std::max<uint32_t>(max_h_loc * 512u, 2u * dense_loc),
            std::max<uint32_t>(2u * latent_dim, bloodengine::spark::hy41::kEngramDim + 5u * D));
        work_b_stride = std::max<uint32_t>(
            std::max<uint32_t>(max_h_loc * 512u, 5u * D),
            std::max<uint32_t>(latent_dim + 2u * shared_inter, 3u * shared_inter + D));
        const uint32_t attn_dim  = std::max<uint32_t>(max_h_loc * 256u, dense_loc);
        const uint32_t qkvl_dim  = 1600u + max_h_loc * bloodengine::spark::hy41::kVHeadDim;

        cudaMalloc(&d_H,                 static_cast<size_t>(M_pad) * 4ULL * D * sizeof(__nv_bfloat16));
        cudaMalloc(&d_post_a,            static_cast<size_t>(M_pad) * 4ULL * sizeof(float));
        cudaMalloc(&d_post_b,            static_cast<size_t>(M_pad) * 4ULL * sizeof(float));
        cudaMalloc(&d_ihc_partial,       static_cast<size_t>(M_pad) * 9ULL * pb * sizeof(float));
        cudaMalloc(&d_xnorm,             static_cast<size_t>(M_pad) * D * sizeof(float));
        cudaMalloc(&d_branch,            static_cast<size_t>(M_pad) * D * sizeof(float));
        cudaMalloc(&d_branch_local_bf16, static_cast<size_t>(M_pad) * D * sizeof(__nv_bfloat16));
        cudaMalloc(&d_q_a,               static_cast<size_t>(M_pad) * bloodengine::spark::hy41::kQLoraRank * sizeof(float));
        cudaMalloc(&d_kv_a,              static_cast<size_t>(M_pad) * bloodengine::spark::hy41::kKvADim * sizeof(float));
        cudaMalloc(&d_q_pe,              static_cast<size_t>(M_pad) * max_h_loc * bloodengine::spark::hy41::kQkRopeDim * sizeof(float));
        cudaMalloc(&d_attn_buf0,         static_cast<size_t>(M_pad) * attn_dim * sizeof(float));
        cudaMalloc(&d_attn_buf1,         static_cast<size_t>(M_pad) * qkvl_dim * sizeof(float));
        cudaMalloc(&d_work_a,            static_cast<size_t>(M_pad) * work_a_stride * sizeof(float));
        cudaMalloc(&d_work_b,            static_cast<size_t>(M_pad) * work_b_stride * sizeof(float));
        scratch_m_cap = M_pad;
        return (d_H && d_ihc_partial && d_branch_local_bf16 && d_work_a && d_work_b && d_attn_buf0 && d_attn_buf1);
    }

    void ensure_mla_fp8_scratch(uint32_t kv_rows) {
        if (kv_rows <= mla_fp8_cap) return;
        const uint32_t cap = (kv_rows + 255u) & ~255u;
        if (d_mla_fp8_kv) cudaFree(d_mla_fp8_kv);
        if (d_mla_fp8_sc) cudaFree(d_mla_fp8_sc);
        cudaMalloc(&d_mla_fp8_kv, static_cast<size_t>(cap) * 576ULL * sizeof(uint8_t));
        cudaMalloc(&d_mla_fp8_sc, static_cast<size_t>(cap) * sizeof(float2));
        mla_fp8_cap = (d_mla_fp8_kv && d_mla_fp8_sc) ? cap : 0u;
    }

    void ensure_dsa_tc_scratch() {
        if (d_dsa_w_bf16 && d_dsa_tc_tmp) return;
        if (!d_dsa_w_bf16) cudaMalloc(&d_dsa_w_bf16, 32ULL * 256ULL * 512ULL * sizeof(__nv_bfloat16));
        if (!d_dsa_tc_tmp) cudaMalloc(&d_dsa_tc_tmp, 32ULL * static_cast<size_t>(kDsaTcChunkM) * 768ULL * sizeof(__nv_bfloat16));
    }

    void ensure_dsa_scratch(uint32_t M, uint32_t g_total) {
        const uint32_t M_pad = (M + 15u) & ~15u;
        const bool m_grew = (M_pad > dsa_m_cap);
        if (m_grew) {
            invalidate_graphs();
            if (d_q_ix)      cudaFree(d_q_ix);
            if (d_w_ix)      cudaFree(d_w_ix);
            if (d_topk_toks) cudaFree(d_topk_toks);
            cudaMalloc(&d_q_ix,      static_cast<size_t>(M_pad) * 2048ULL * sizeof(float));
            cudaMalloc(&d_w_ix,      static_cast<size_t>(M_pad) * 16ULL   * sizeof(float));
            cudaMalloc(&d_topk_toks, static_cast<size_t>(M_pad) * bloodengine::spark::hy41::kIdxTopK * sizeof(int32_t));
            dsa_m_cap = M_pad;
        }
        /* Allocate d_dsa_scores whenever g_total > 511 so TC (`scores_tc`) & multi-CTA (`scores_vec`) fire! */
        if (g_total > bloodengine::spark::hy41::kIdxHistTopK &&
            (!d_dsa_scores || m_grew || g_total > dsa_score_stride)) {
            invalidate_graphs();
            if (d_dsa_scores) cudaFree(d_dsa_scores);
            dsa_score_stride = std::max<uint32_t>(g_total, dsa_score_stride);
            cudaMalloc(&d_dsa_scores, static_cast<size_t>(dsa_m_cap) * dsa_score_stride * sizeof(float));
        }
    }

    void ensure_engram_scratch(uint32_t M) {
        if (M <= eng_m_cap) return;
        drain_presub_engram();
        invalidate_graphs();
        if (d_eng_rows) cudaFree(d_eng_rows);
        if (d_eng_mask) cudaFree(d_eng_mask);
        if (d_eng_bf16) cudaFree(d_eng_bf16);
        for (uint32_t s = 0u; s < 4u; ++s) {
            for (uint32_t b = 0u; b < 2u; ++b) {
                eng_staging_use[s][b].wait();
                if (h_eng_bf16_pin[s][b]) { cudaFreeHost(h_eng_bf16_pin[s][b]); h_eng_bf16_pin[s][b] = nullptr; }
            }
            eng_cur_buf[s] = 0u;
        }
        cudaMalloc(&d_eng_rows, static_cast<size_t>(M) * bloodengine::spark::hy41::kEngramHeads * sizeof(uint32_t));
        cudaMalloc(&d_eng_mask, static_cast<size_t>(M) * sizeof(uint8_t));
        cudaMalloc(&d_eng_bf16, static_cast<size_t>(M) * bloodengine::spark::hy41::kEngramDim * sizeof(__nv_bfloat16));
        for (uint32_t s = 0u; s < 4u; ++s) {
            h_eng_rows[s].resize(static_cast<size_t>(M) * bloodengine::spark::hy41::kEngramHeads);
            for (uint32_t b = 0u; b < 2u; ++b) {
                cudaHostAlloc(&h_eng_bf16_pin[s][b],
                              static_cast<size_t>(M) * bloodengine::spark::hy41::kEngramDim * sizeof(uint16_t),
                              cudaHostAllocDefault);
            }
        }
        h_eng_mask.resize(M);
        eng_m_cap = M;
    }

    bool alloc_dfly_scratch() {
        const uint32_t D = hidden_size;
        const uint32_t W_max = bloodengine::spark::hy41::kDflyBlockSize; /* 8 */
        const uint32_t ctx_cap = bloodengine::spark::hy41::kIdxTopK + W_max; /* 2056 */
        const uint32_t hloc = dfly.h_loc;
        const uint32_t iloc = std::max<uint32_t>(dfly.max_inter_loc, 1u);
        const uint32_t lci  = std::max<uint32_t>(dfly.lc_inter, 1u);

        dfly.i4_sc.alloc(W_max, std::max<uint32_t>(16384u, std::max<uint32_t>(2u * D, iloc)));
        cudaMalloc(&dfly.d_qkvl,            static_cast<size_t>(W_max) * (1600ULL + static_cast<size_t>(hloc) * 256ULL) * sizeof(float));
        cudaMalloc(&dfly.d_mlp_gu,          static_cast<size_t>(W_max) * 2ULL * iloc * sizeof(float));
        cudaMalloc(&dfly.d_lc_h_gu,         static_cast<size_t>(W_max) * 2ULL * lci * sizeof(float));
        cudaMalloc(&dfly.d_lc_e_gu,         2ULL * lci * sizeof(float));
        cudaMalloc(&dfly.d_ids,             W_max * sizeof(int32_t));
        cudaMalloc(&dfly.d_prev_id,         sizeof(int32_t));
        cudaMalloc(&dfly.d_h,               static_cast<size_t>(W_max) * D * sizeof(float));
        cudaMalloc(&dfly.d_h_norm,          static_cast<size_t>(W_max) * D * sizeof(float));
        cudaMalloc(&dfly.d_xnorm,           static_cast<size_t>(W_max) * D * sizeof(float));
        cudaMalloc(&dfly.d_branch,          static_cast<size_t>(W_max) * D * sizeof(float));
        cudaMalloc(&dfly.d_cat,             static_cast<size_t>(W_max) * 2ULL * D * sizeof(float));
        cudaMalloc(&dfly.d_eh,              3ULL * D * sizeof(float));
        cudaMalloc(&dfly.d_prev_emb,        static_cast<size_t>(D) * sizeof(float));
        cudaMalloc(&dfly.d_q_a,             static_cast<size_t>(W_max) * 1024ULL * sizeof(float));
        cudaMalloc(&dfly.d_q_b,             static_cast<size_t>(W_max) * hloc * 256ULL * sizeof(float));
        cudaMalloc(&dfly.d_q_abs,           static_cast<size_t>(W_max) * hloc * 512ULL * sizeof(float));
        cudaMalloc(&dfly.d_q_pe,            static_cast<size_t>(W_max) * hloc * 64ULL * sizeof(float));
        cudaMalloc(&dfly.d_kv_a,            static_cast<size_t>(W_max) * 576ULL * sizeof(float));
        cudaMalloc(&dfly.d_blk_ckv_f32,     static_cast<size_t>(W_max) * 512ULL * sizeof(float));
        cudaMalloc(&dfly.d_blk_kpe_f32,     static_cast<size_t>(W_max) * 64ULL * sizeof(float));
        cudaMalloc(&dfly.d_blk_ckv_scratch, static_cast<size_t>(W_max) * 512ULL * sizeof(__nv_bfloat16));
        cudaMalloc(&dfly.d_blk_kpe_scratch, static_cast<size_t>(W_max) * 64ULL * sizeof(__nv_bfloat16));
        if (kv_mode == bloodengine::spark::hy41::kKvModeFp8G32) {
            cudaMalloc(&dfly.d_shared_ckv,    static_cast<size_t>(ctx_cap) * 512ULL);
            cudaMalloc(&dfly.d_shared_ckv_sc, static_cast<size_t>(ctx_cap) * 16ULL * sizeof(float));
            cudaMalloc(&dfly.d_shared_kpe,    static_cast<size_t>(ctx_cap) * 64ULL);
            cudaMalloc(&dfly.d_shared_kpe_sc, static_cast<size_t>(ctx_cap) * 2ULL * sizeof(float));
        } else {
            cudaMalloc(&dfly.d_shared_ckv, static_cast<size_t>(ctx_cap) * 512ULL * sizeof(__nv_bfloat16));
            cudaMalloc(&dfly.d_shared_kpe, static_cast<size_t>(ctx_cap) * 64ULL * sizeof(__nv_bfloat16));
        }
        cudaMalloc(&dfly.d_attn_ids,   static_cast<size_t>(W_max) * ctx_cap * sizeof(int32_t));
        cudaMalloc(&dfly.d_out_lat,    static_cast<size_t>(W_max) * hloc * 512ULL * sizeof(float));
        cudaMalloc(&dfly.d_attn_gate,  static_cast<size_t>(W_max) * hloc * 256ULL * sizeof(float));
        cudaMalloc(&dfly.d_attn_out,   static_cast<size_t>(W_max) * hloc * 256ULL * sizeof(float));
        cudaMalloc(&dfly.d_mlp_gate,   static_cast<size_t>(W_max) * iloc * sizeof(float));
        cudaMalloc(&dfly.d_mlp_up,     static_cast<size_t>(W_max) * iloc * sizeof(float));
        cudaMalloc(&dfly.d_mlp_act,    static_cast<size_t>(W_max) * iloc * sizeof(float));
        cudaMalloc(&dfly.d_lc_mid,     static_cast<size_t>(std::max<uint32_t>(dfly.lc_inter, 1u)) * sizeof(float));
        cudaMalloc(&dfly.d_lc_mid2,    static_cast<size_t>(std::max<uint32_t>(dfly.lc_inter, 1u)) * sizeof(float));
        cudaMalloc(&dfly.d_lc_feat,    static_cast<size_t>(std::max<uint32_t>(dfly.lc_rank, 1u)) * sizeof(float));
        cudaMalloc(&dfly.d_lc_delta_h, static_cast<size_t>(D) * sizeof(float));
        cudaMalloc(&dfly.d_lc_h_normed,static_cast<size_t>(bloodengine::spark::hy41::kDflyMaxDraft) * D * sizeof(float));
        cudaMalloc(&dfly.d_lc_h_gate,  static_cast<size_t>(bloodengine::spark::hy41::kDflyMaxDraft) * std::max<uint32_t>(dfly.lc_inter, 1u) * sizeof(float));
        cudaMalloc(&dfly.d_lc_h_up,    static_cast<size_t>(bloodengine::spark::hy41::kDflyMaxDraft) * std::max<uint32_t>(dfly.lc_inter, 1u) * sizeof(float));
        cudaMalloc(&dfly.d_prev_emb_n, static_cast<size_t>(D) * sizeof(float));
        cudaMalloc(&dfly.d_lc_bound,   4ULL * sizeof(float));
        cudaMalloc(&dfly.d_lc_cta_val, 512ULL * sizeof(float));
        cudaMalloc(&dfly.d_lc_cta_idx, 512ULL * sizeof(int32_t));
        /* Contiguous 64B packed [draft_ids[8] | conf_p[8]] for 1-DMA D2H readback in dfly_propose() */
        cudaMalloc(&dfly.d_draft_out,  16ULL * sizeof(int32_t));
        dfly.d_conf_p = dfly.d_draft_out ? reinterpret_cast<float*>(dfly.d_draft_out + 8u) : nullptr;
        cudaHostAlloc(&dfly.h_draft_out_pin, 16ULL * sizeof(int32_t), cudaHostAllocDefault);
        dfly.h_conf_pin = dfly.h_draft_out_pin ? reinterpret_cast<float*>(dfly.h_draft_out_pin + 8u) : nullptr;
        for (uint32_t s = 0u; s < 5u; ++s) {
            cudaMalloc(&dfly.d_last_topk[s], 16ULL * bloodengine::spark::hy41::kIdxTopK * sizeof(int32_t));
        }
        return (dfly.d_h != nullptr && dfly.d_shared_ckv != nullptr && dfly.d_attn_ids != nullptr);
    }

    /* ============================================================================
     * 1. Public `load(...)` — Full Multi-Format Hy4.1-Flash + Engram + DFly2.1 Loader
     * ============================================================================ */
    bool load(
        be_engine* e,
        const TensorStore& ts,
        const JVal* cfg,
        const JVal& root_cfg,
        const std::string& mpath,
        bool is_gguf,
        uint64_t& tot_bytes,
        uint64_t& kv_tot)
    {
        namespace hy = bloodengine::spark::hy41;
        if (!e) return false;
#ifdef BE_HAS_CUBLASLT
        /* The shared FP8 path times its routines too; the same switch fixes both. */
        e->fp8_pf.tune_plans = !hy::hy41_steady_fp8();
#endif
        const JVal* c = cfg ? cfg : &root_cfg;

        tp_rank = e->opts.tp_rank;
        tp_ws   = std::max<uint32_t>(1u, e->opts.tp_world_size);
        max_seq = e->opts.max_seq_len ? e->opts.max_seq_len : 2048u;
        kv_mode = (e->opts.kv_mode == BE_KV_BF16) ? hy::kKvModeBf16 : hy::kKvModeFp8G32;

        num_layers   = static_cast<uint32_t>(c->get_i64("num_hidden_layers", hy::kNumLayers));
        hidden_size  = static_cast<uint32_t>(c->get_i64("hidden_size", hy::kHidden));
        vocab_size   = static_cast<uint32_t>(c->get_i64("vocab_size", hy::kVocab));
        dense_inter  = static_cast<uint32_t>(c->get_i64("intermediate_size", hy::kDenseInter));
        num_experts  = static_cast<uint32_t>(c->get_i64("n_routed_experts",
                                             c->get_i64("num_experts",
                                             c->get_i64("num_local_experts", hy::kNumExperts))));
        top_k        = static_cast<uint32_t>(c->get_i64("num_experts_per_tok", hy::kTopK));
        latent_dim   = static_cast<uint32_t>(c->get_i64("moe_latent_size",
                                             c->get_i64("latent_dim", hy::kLatentDim)));
        moe_inter    = static_cast<uint32_t>(c->get_i64("moe_intermediate_size", hy::kMoeInter));
        shared_inter = static_cast<uint32_t>(c->get_i64("shared_expert_intermediate_size", hy::kSharedInter));
        rms_eps      = static_cast<float>(c->get_f64("rms_norm_eps", hy::kRmsEps));
        routed_scale = static_cast<float>(c->get_f64("routed_scaling_factor", hy::kRoutedScale));
        clamp_limit  = static_cast<float>(c->get_f64("swiglu_limit", hy::kSwigluLimit));
        dfly.image_token_id = static_cast<int32_t>(root_cfg.get_i64("image_token_id", c->get_i64("image_token_id", -1)));
        dfly.video_token_id = static_cast<int32_t>(root_cfg.get_i64("video_token_id", c->get_i64("video_token_id", -1)));

        /* Validate TP=1/2/3/4 balanced sharding (DSA=32H {11,11,10} on 3x, SWA=64H {22,22,20} on 3x,
         * dense_inter=13824, moe_inter=1536, shared_inter=1536 all 128-aligned across 1x/2x/3x/4x!) */
        uint32_t swa_h_start = 0u, swa_h_loc = 0u, dsa_h_start = 0u, dsa_h_loc = 0u;
        uint32_t di_start0 = 0u, di_loc0 = 0u, mi_start0 = 0u, mi_loc0 = 0u;
        const uint32_t di_align = ((dense_inter % 128u) == 0u) ? 128u : 1u;
        const uint32_t mi_align = ((moe_inter % 128u) == 0u) ? 128u : 1u;
        const uint32_t dsa_h_align = bloodengine::spark::hy41_rt::hy41_head_tp_align(hy::kDsaHeads, tp_ws);
        const uint32_t swa_h_align = bloodengine::spark::hy41_rt::hy41_head_tp_align(hy::kSwaHeads, tp_ws);
        if (tp_ws > 4u ||
            !bloodengine::spark::hy41_rt::hy41_tp_partition(hy::kDsaHeads, dsa_h_align, tp_rank, tp_ws, dsa_h_start, dsa_h_loc) ||
            !bloodengine::spark::hy41_rt::hy41_tp_partition(hy::kSwaHeads, swa_h_align, tp_rank, tp_ws, swa_h_start, swa_h_loc) ||
            !bloodengine::spark::hy41_rt::hy41_tp_partition(dense_inter, di_align, tp_rank, tp_ws, di_start0, di_loc0) ||
            !bloodengine::spark::hy41_rt::hy41_tp_partition(moe_inter, mi_align, tp_rank, tp_ws, mi_start0, mi_loc0)) {
            fprintf(stderr, "[Hy41] Invalid TP world size %u (DSA=32H, SWA=64H, inter=%u, moe=%u)\n",
                    tp_ws, dense_inter, moe_inter);
            return false;
        }
        (void)dsa_h_start; (void)swa_h_start; (void)di_start0; (void)mi_start0; (void)mi_loc0;

        dcp_size      = bloodengine::spark::hy41_rt::hy41_resolve_dcp_size(e->opts, tp_ws);
        dcp_rank      = (dcp_size > 1u) ? (tp_rank % dcp_size) : 0u;
        dcp_dsa_h_max = dsa_h_loc;
        if (dcp_size > 1u) {
            for (uint32_t r = 0u; r < tp_ws; ++r) {
                uint32_t rs = 0u, rc = 0u;
                if (bloodengine::spark::hy41_rt::hy41_tp_partition(hy::kDsaHeads, dsa_h_align, r, tp_ws, rs, rc) &&
                    rc > dcp_dsa_h_max) {
                    dcp_dsa_h_max = rc;
                }
            }
        }

        /* Populate engine metadata so scratch & LM-head allocation in spark_engine.cu match Hy4.1 */
        e->info.num_layers        = num_layers;
        e->info.hidden_size       = hidden_size;
        e->info.intermediate_size = dense_inter;
        e->info.num_q_heads       = hy::kSwaHeads;
        e->info.num_kv_heads      = hy::kSwaHeads;
        e->info.head_dim          = hy::kQkHeadDim;
        e->info.vocab_size        = vocab_size;
        e->info.num_experts       = num_experts;
        e->info.top_k             = top_k;
        e->q_heads_loc            = swa_h_loc;
        e->kv_heads_loc           = swa_h_loc;
        e->inter_loc              = di_loc0;
        e->rms_eps                = rms_eps;
        e->post_norm_eps          = rms_eps;
        e->tie_embeddings         = c->get_bool("tie_word_embeddings", false);
        e->can_graph_decode       = false;
        max_h_loc                 = swa_h_loc;

        if (e->eos_ids.empty()) {
            std::string gtxt;
            JVal gcfg;
            if (read_file_text(mpath + "/generation_config.json", gtxt) && parse_json(gtxt, gcfg)) {
                e->eos_ids = read_eos_ids(gcfg, vocab_size);
            }
            if (e->eos_ids.empty()) e->eos_ids = read_eos_ids(*c, vocab_size);
            if (e->eos_ids.empty() && c != &root_cfg) e->eos_ids = read_eos_ids(root_cfg, vocab_size);
            if (e->eos_ids.empty()) e->eos_ids.push_back(hy::kEosTokId);
        }

        /* Resolve weight name prefix (`model.` vs `language_model.model.` vs `model.language_model.`) */
        std::string mpref = "model.";
        std::string hpref = "";
        if (has_any_matrix(ts, "language_model.model.embed_tokens")) {
            mpref = "language_model.model.";
            hpref = has_any_matrix(ts, "language_model.lm_head") ? "language_model." : "";
        } else if (has_any_matrix(ts, "model.language_model.embed_tokens")) {
            mpref = "model.language_model.";
            hpref = has_any_matrix(ts, "lm_head") ? "" : "model.language_model.";
        }
        ts.find_left_out_files(mpref);

        const uint32_t wmode = is_gguf ? 0u : e->opts.weight_mode;

        /* Wave 10E-V5 GB10 UMA Fast-Page Placement: drain fragmented 4K pages into temporary 1 GiB
         * decoys before persistent weight allocations so weights & MXFP8 shadows land on contiguous 2M pages! */
        struct FastPageDecoyGuard {
            std::vector<void*> ptrs;
            void acquire(uint32_t ws, uint32_t rank) {
                int dev_id = 0, is_uma = 0;
                if (cudaGetDevice(&dev_id) != cudaSuccess) return;
                cudaDeviceGetAttribute(&is_uma, cudaDevAttrIntegrated, dev_id);
                const char* env_fp = std::getenv("BE_HY41_FAST_PAGES");
                const bool enable_fp = (is_uma != 0) && (env_fp == nullptr || std::atoi(env_fp) != 0);
                if (!enable_fp) return;
                size_t free_b = 0, total_b = 0;
                if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return;
                const size_t est_wt  = (ws == 1u) ? (94ULL << 30) : ((ws == 2u) ? (52ULL << 30) : (30ULL << 30));
                const size_t reserve = (ws == 1u) ? (12ULL << 30) : (18ULL << 30);
                constexpr size_t kStep = 1ULL << 30;
                constexpr size_t kMaxDrain = 14ULL << 30;
                if (free_b <= est_wt + reserve + kStep) return;
                const size_t target = std::min(kMaxDrain, ((free_b - est_wt - reserve) / kStep) * kStep);
                ptrs.reserve(target / kStep);
                size_t drained = 0ULL;
                while (drained < target) {
                    void* p = nullptr;
                    if (cudaMalloc(&p, kStep) != cudaSuccess) { (void)cudaGetLastError(); break; }
                    ptrs.push_back(p);
                    drained += kStep;
                }
                if (rank == 0u && drained > 0ULL) {
                    fprintf(stderr, "[Hy41] GB10 UMA fast-page placement: drained %.1f GiB fragmented pages before weight allocation.\n",
                            static_cast<double>(drained) / (1024.0 * 1024.0 * 1024.0));
                }
            }
            void release() {
                for (void* p : ptrs) cudaFree(p);
                ptrs.clear();
            }
            ~FastPageDecoyGuard() { release(); }
        };
        /* Opt-in Wave 20C BePageKinds (BE_PAGE_KINDS=1) dual-rank fast-page weight arena.
         * Strictly advisory: never refuses a load; skips legacy FastPageDecoyGuard when active. */
        const auto pk_cfg = bloodengine::spark::BeWeightPoolConfig::from_env_and_flag();
        if (pk_cfg.use_page_kinds) {
            size_t est_pk_bytes = (tp_ws == 1u) ? (6ULL << 30) : ((tp_ws == 2u) ? (4ULL << 30) : (3ULL << 30));
            if (const char* env_mb = std::getenv("BE_PAGE_KINDS_MB")) {
                const long long mb = std::atoll(env_mb);
                if (mb > 0LL) est_pk_bytes = static_cast<size_t>(mb) << 20u;
            } else {
                const double avail_pk = parse_meminfo_avail_gib();
                if (avail_pk > 0.0) {
                    const size_t safe_cap = (avail_pk > 24.0)
                        ? static_cast<size_t>(((avail_pk - 24.0) / 3.0) * (1024.0 * 1024.0 * 1024.0))
                        : (512ULL << 20u);
                    if (est_pk_bytes > safe_cap) est_pk_bytes = safe_cap;
                }
            }
            weight_pool.init(est_pk_bytes, pk_cfg, e->stream);
        }

        FastPageDecoyGuard fast_decoys;
        if (!pk_cfg.use_page_kinds) {
            fast_decoys.acquire(tp_ws, tp_rank);
        }

        /* Load global embed_tokens, final norm, lm_head if not already loaded by caller */
        if (e->embed_tokens.kind == MAT_NONE) {
            if (!load_matrix(ts, mpref + "embed_tokens", vocab_size, hidden_size, 0u, 0u, 1u, 0u,
                             e->embed_tokens, tot_bytes, false)) {
                fprintf(stderr, "[Hy41] Failed to load %sembed_tokens\n", mpref.c_str());
                return false;
            }
        }
        if (!e->d_final_norm) {
            if (!load_vec_f32_any(ts, {mpref + "norm.weight", mpref + "norm"}, &e->d_final_norm, nullptr, &tot_bytes)) {
                fprintf(stderr, "[Hy41] Failed to load %snorm.weight\n", mpref.c_str());
                return false;
            }
        }
        if (!e->tie_embeddings && e->lm_head.kind == MAT_NONE && has_any_matrix(ts, hpref + "lm_head")) {
            if (!hy41_load_vocab_b16(ts, hpref + "lm_head", vocab_size, hidden_size,
                                     tp_rank, tp_ws, e->lm_head, e->lm_head_sharded_b16, tot_bytes)) {
                fprintf(stderr, "[Hy41] Failed to load %slm_head\n", hpref.c_str());
                return false;
            }
        } else if (e->lm_head.kind == MAT_NONE) {
            e->tie_embeddings = true;
        }

        /* Load final `model.hc_head.{hc_head_fn, hc_head_base, hc_head_scale}` */
        if (!load_hc_fn_f32(ts, {mpref + "hc_head.hc_head_fn", mpref + "hc_head.hc_head_fn.weight",
                                 mpref + "hc_head.hc_fn"}, 4u, 4u * hidden_size, &d_hc_head_fn, tot_bytes) ||
            !load_vec_f32_any(ts, {mpref + "hc_head.hc_head_base", mpref + "hc_head.hc_base"},
                              &d_hc_head_base, nullptr, &tot_bytes) ||
            !load_vec_f32_any(ts, {mpref + "hc_head.hc_head_scale", mpref + "hc_head.hc_scale"},
                              &d_hc_head_scale, nullptr, &tot_bytes)) {
            fprintf(stderr, "[Hy41] Failed to load %shc_head.*\n", mpref.c_str());
            return false;
        }

        /* Upload exact FP64-derived trailing-64 RoPE inv_freq tables for DSA (1e7) and SWA (1e4) */
        {
            float h_inv_dsa[32], h_inv_swa[32];
            hy::hy41_build_inv_freq(hy::kRopeThetaDsa, h_inv_dsa);
            hy::hy41_build_inv_freq(hy::kRopeThetaSwa, h_inv_swa);
            cudaMalloc(&d_inv_freq_dsa, 32u * sizeof(float));
            cudaMalloc(&d_inv_freq_swa, 32u * sizeof(float));
            cudaMemcpy(d_inv_freq_dsa, h_inv_dsa, 32u * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_inv_freq_swa, h_inv_swa, 32u * sizeof(float), cudaMemcpyHostToDevice);
            tot_bytes += 64u * sizeof(float);
        }

        /* SWA ring capacity: linear when max_seq <= 4608 (single-shot PF4096 with direct_kv!), else 2560 ring */
        swa_ring_cap = (max_seq > 4608u) ? 2560u : 0u;
        const char* env_bf16_uk = std::getenv("BE_HY41_BF16_UKUV");
        use_fp8_ukuv = !(env_bf16_uk && env_bf16_uk[0] == '1');

        /* Wave 10A runtime knobs: Dense mode (MXFP8 default / BF12 / streaming BF16), DFly INT4-g32, CUDA Graphs */
        dense_kind = hy::HY41_DENSE_MXFP8;
        if (const char* dm = std::getenv("BE_HY41_DENSE_MODE")) {
            if (std::strcmp(dm, "bf16") == 0 || std::strcmp(dm, "BF16") == 0)      dense_kind = hy::HY41_DENSE_BF16;
            else if (std::strcmp(dm, "bf12") == 0 || std::strcmp(dm, "BF12") == 0) dense_kind = hy::HY41_DENSE_BF12;
            else if (std::strcmp(dm, "none") == 0 || std::strcmp(dm, "0") == 0)    dense_kind = hy::HY41_DENSE_NONE;
            else                                                                   dense_kind = hy::HY41_DENSE_MXFP8;
        }
        if (const char* bf16_env = std::getenv("BE_HY41_BF16"); bf16_env && bf16_env[0] == '1') {
            dense_kind = hy::HY41_DENSE_BF16;
        }
        if (const char* bf12_env = std::getenv("BE_HY41_BF12"); bf12_env && bf12_env[0] == '1') {
            dense_kind = hy::HY41_DENSE_BF12;
        } else if (const char* bf12_env2 = std::getenv("BE_WEIGHT_BF12"); bf12_env2 && bf12_env2[0] == '1') {
            dense_kind = hy::HY41_DENSE_BF12;
        }
        use_dfly_i4     = true;
        if (const char* di4 = std::getenv("BE_HY41_DFLY_I4"); di4 && di4[0] == '0') use_dfly_i4 = false;
        use_hy41_graphs = (e->opts.use_cuda_graph != 0);
        if (const char* gr = std::getenv("BE_HY41_GRAPH"); gr && gr[0] == '0') use_hy41_graphs = false;
        graph_in_prof   = false;
        if (const char* gp = std::getenv("BE_HY41_GRAPH_IN_PROF"); gp && gp[0] == '1') graph_in_prof = true;

        /* Convert hc_head_fn -> BF16 for Multi-CTA Super-iHC + BF16 final norm */
        conv_hc_fn_to_bf16(d_hc_head_fn, d_hc_head_fn_bf16, 4ULL * 4ULL * hidden_size, e->stream);
        make_norm_bf16(e->d_final_norm, d_final_norm_bf16, hidden_size, e->stream);
        cudaMalloc(&d_ihc_done, sizeof(int32_t));
        cudaMemset(d_ihc_done, 0, sizeof(int32_t));
        cudaMalloc(&d_ktok_tmp, 16ULL * hy::kIdxHeadDim * sizeof(float));
        cudaMalloc(&d_mla_split, 16ULL * static_cast<size_t>(max_h_loc) * 16ULL * hy::kHy41SplitKStride * sizeof(float));
        if (dense_kind == hy::HY41_DENSE_MXFP8) {
            mx_ws.ensure(16384ULL, 16384ULL);
        }

        /* Load all 42 layers */
        layers.clear();
        layers.resize(num_layers);
        const char* short_env = std::getenv("BE_HY41_SHORT_ROW_AFF8");
        keep_short_row_aff8 = tp_ws == 1u && !(short_env && short_env[0] == '0');
        dsa_layer_ids.clear();
        bloodengine::spark::moe3d::Moe3DKind detected_moe_kind = bloodengine::spark::moe3d::MOE3D_NONE;
        Nvfp4LayerLoadBuf nvfp4_load_buf;

        /* Opt-in Strata NVMe expert offload (strictly inactive & 0 overhead unless BE_STRATA_OFFLOAD=1 or BE_EXPERT_VRAM_MB set!) */
        const bool opt_in_strata = (tp_ws == 1u) && (
            (std::getenv("BE_STRATA_OFFLOAD") && std::getenv("BE_STRATA_OFFLOAD")[0] == '1') ||
            (std::getenv("BE_EXPERT_VRAM_MB") && std::atoll(std::getenv("BE_EXPERT_VRAM_MB")) > 0LL));
        std::vector<bloodengine::spark::hy41_rt::Hy41PendingStrataLayer> pending_strata;
        std::unordered_map<std::string, uint32_t> strata_shard_map;
        std::vector<std::string> strata_shard_paths;

        for (uint32_t li = 0u; li < num_layers; ++li) {
            Layer& L = layers[li];
            const std::string lp = mpref + "layers." + std::to_string(li);
            const std::string ap = lp + ".self_attn";
            const std::string mp = lp + ".mlp";

            const bool has_ix_q = has_any_matrix(ts, ap + ".compressed_indexer.query_projection");
            L.is_dsa           = hy::is_dsa_layer(li) || has_ix_q;
            L.h_full           = L.is_dsa ? hy::kDsaHeads : hy::kSwaHeads;
            if (const TensorEntry* sk = ts.get(ap + ".learnable_sink_param")) {
                if (!sk->shape.empty() && (sk->shape[0] == 32ULL || sk->shape[0] == 64ULL)) {
                    L.h_full = static_cast<uint32_t>(sk->shape[0]);
                }
            }
            const uint32_t l_h_align = bloodengine::spark::hy41_rt::hy41_head_tp_align(L.h_full, tp_ws);
            if (!bloodengine::spark::hy41_rt::hy41_tp_partition(L.h_full, l_h_align, tp_rank, tp_ws, L.h_start, L.h_loc)) {
                fprintf(stderr, "[Hy41] Failed head partition on L%u (h_full=%u tp=%u)\n", li, L.h_full, tp_ws);
                return false;
            }
            L.rope_theta       = L.is_dsa ? hy::kRopeThetaDsa : hy::kRopeThetaSwa;
            L.engram_slot      = hy::engram_slot_of_layer(li);
            L.dfly_target_slot = -1;
            for (uint32_t s = 0u; s < hy::kDflyNumLayers; ++s) {
                if (li == hy::kDflyTargetLayers[s]) { L.dfly_target_slot = static_cast<int>(s); break; }
            }

            /* Super-iHC weights & pre-layer RMSNorms */
            if (!load_hc_fn_f32(ts, {lp + ".hc_attn_layer.hc_pre.hc_fn", lp + ".hc_attn_layer.hc_pre.hc_fn.weight"},
                                8u, 4u * hidden_size, &L.d_hc_attn_fn, tot_bytes) ||
                !load_vec_f32_any(ts, {lp + ".hc_attn_layer.hc_pre.hc_base"}, &L.d_hc_attn_base, nullptr, &tot_bytes) ||
                !load_vec_f32_any(ts, {lp + ".hc_attn_layer.hc_pre.hc_scale"}, &L.d_hc_attn_scale, nullptr, &tot_bytes) ||
                !load_vec_f32_any(ts, {lp + ".input_layernorm.weight"}, &L.d_in_norm, nullptr, &tot_bytes) ||
                !load_hc_fn_f32(ts, {lp + ".hc_mlp_layer.hc_pre.hc_fn", lp + ".hc_mlp_layer.hc_pre.hc_fn.weight"},
                                8u, 4u * hidden_size, &L.d_hc_mlp_fn, tot_bytes) ||
                !load_vec_f32_any(ts, {lp + ".hc_mlp_layer.hc_pre.hc_base"}, &L.d_hc_mlp_base, nullptr, &tot_bytes) ||
                !load_vec_f32_any(ts, {lp + ".hc_mlp_layer.hc_pre.hc_scale"}, &L.d_hc_mlp_scale, nullptr, &tot_bytes) ||
                !load_vec_f32_any(ts, {lp + ".post_attention_layernorm.weight"}, &L.d_post_attn_norm, nullptr, &tot_bytes)) {
                fprintf(stderr, "[Hy41] Failed loading Super-iHC / norms on layer %u\n", li);
                return false;
            }
            conv_hc_fn_to_bf16(L.d_hc_attn_fn, L.d_hc_attn_fn_bf16, 8ULL * 4ULL * hidden_size, e->stream);
            conv_hc_fn_to_bf16(L.d_hc_mlp_fn,  L.d_hc_mlp_fn_bf16,  8ULL * 4ULL * hidden_size, e->stream);
            make_norm_bf16(L.d_in_norm,        L.d_in_norm_bf16,        hidden_size, e->stream);
            make_norm_bf16(L.d_post_attn_norm, L.d_post_attn_norm_bf16, hidden_size, e->stream);

            /* Absorbed Gated Sandwich MLA weights (+ SWA Unabsorbed MXFP8 W_UK_T/W_UV, TP=1/2/3/4 balanced!) */
            if (!load_matrix(ts, ap + ".q_a_proj", hy::kQLoraRank, hidden_size, 0u, 0u, 1u, wmode, L.q_a_proj, tot_bytes) ||
                !load_vec_f32_any(ts, {ap + ".q_a_layernorm.weight"}, &L.d_q_a_norm, nullptr, &tot_bytes) ||
                !hy41_load_mat_slice(ts, ap + ".q_b_proj", L.h_start * hy::kQkHeadDim, L.h_loc * hy::kQkHeadDim,
                                     hy::kQLoraRank, 0u, hy::kQLoraRank, wmode, L.q_b_proj, tot_bytes, true, tp_rank) ||
                !load_matrix(ts, ap + ".kv_a_proj_with_mqa", hy::kKvADim, hidden_size, 0u, 0u, 1u, wmode, L.kv_a_proj, tot_bytes) ||
                !load_vec_f32_any(ts, {ap + ".kv_a_layernorm.weight"}, &L.d_kv_a_norm, nullptr, &tot_bytes) ||
                !load_kv_b_to_uk_uv(ts, ap + ".kv_b_proj", L.h_full, tp_rank, tp_ws, use_fp8_ukuv,
                                    &L.d_w_uk_bf16, &L.d_w_uv_bf16, &L.d_w_uk_fp8, &L.d_w_uk_sc,
                                    &L.d_w_uv_fp8, &L.d_w_uv_sc, tot_bytes, e->stream,
                                    L.is_dsa ? nullptr : &L.w_uk_t_dw,
                                    L.is_dsa ? nullptr : &L.w_uv_unabs_dw) ||
                !hy41_load_mat_slice(ts, ap + ".linear_gate", L.h_start * hy::kVHeadDim, L.h_loc * hy::kVHeadDim,
                                     hidden_size, 0u, hidden_size, wmode, L.linear_gate, tot_bytes, true, tp_rank) ||
                !hy41_load_mat_slice(ts, ap + ".o_proj", 0u, hidden_size,
                                     L.h_full * hy::kVHeadDim, L.h_start * hy::kVHeadDim, L.h_loc * hy::kVHeadDim,
                                     wmode, L.o_proj, tot_bytes, true, tp_rank)) {
                fprintf(stderr, "[Hy41] Failed loading MLA projections on layer %u\n", li);
                return false;
            }
            /* Pack BF16 MLA projections into fused `Hy41DenseWeight` & free BF16 originals immediately! */
            {
                trim_short_row_aff8();
                BeMatrix* qkvl_parts[3] = {&L.q_a_proj, &L.kv_a_proj, &L.linear_gate};
                pack_dense_from_bf16(qkvl_parts, 3u, L.qkvl_dw, e->stream, false, nullptr, keep_short_row_aff8);
                BeMatrix* qb_p[1] = {&L.q_b_proj};
                pack_dense_from_bf16(qb_p, 1u, L.q_b_dw, e->stream);
                BeMatrix* op_p[1] = {&L.o_proj};
                pack_dense_from_bf16(op_p, 1u, L.o_proj_dw, e->stream, false, nullptr, keep_short_row_aff8);
            }
            (void)load_vec_f32(ts, ap + ".learnable_sink_param", &L.d_sinks, nullptr, &tot_bytes,
                               L.h_start, L.h_loc);
            (void)load_vec_f32_any(ts, {ap + ".post_proj_norm.weight", lp + ".post_proj_norm.weight"},
                                   &L.d_post_proj_norm, nullptr, &tot_bytes);
            make_norm_bf16(L.d_post_proj_norm, L.d_post_proj_norm_bf16, hidden_size, e->stream);

            /* Allocate compact 512 + 64 latent KV cache (DSA layers sharded by dcp_size when dcp_size > 1!) */
            L.kv_ring_cap = L.is_dsa ? 0u : swa_ring_cap;
            const uint32_t kv_full_cap = (L.kv_ring_cap > 0u) ? L.kv_ring_cap : max_seq;
            L.kv_row_cap  = (L.is_dsa && dcp_size > 1u)
                ? bloodengine::spark::hy41_rt::hy41_dcp_local_cap(kv_full_cap, dcp_size)
                : kv_full_cap;
            if (kv_mode == hy::kKvModeFp8G32) {
                const size_t ckv_b = static_cast<size_t>(L.kv_row_cap) * hy::kKvLoraRank;
                const size_t csc_b = static_cast<size_t>(L.kv_row_cap) * 16ULL * sizeof(float);
                const size_t kpe_b = static_cast<size_t>(L.kv_row_cap) * hy::kQkRopeDim;
                const size_t ksc_b = static_cast<size_t>(L.kv_row_cap) * 2ULL * sizeof(float);
                cudaMalloc(&L.d_ckv_cache, ckv_b); cudaMemset(L.d_ckv_cache, 0, ckv_b);
                cudaMalloc(&L.d_ckv_scale, csc_b); cudaMemset(L.d_ckv_scale, 0, csc_b);
                cudaMalloc(&L.d_kpe_cache, kpe_b); cudaMemset(L.d_kpe_cache, 0, kpe_b);
                cudaMalloc(&L.d_kpe_scale, ksc_b); cudaMemset(L.d_kpe_scale, 0, ksc_b);
                kv_tot += ckv_b + csc_b + kpe_b + ksc_b;
            } else {
                const size_t ckv_b = static_cast<size_t>(L.kv_row_cap) * hy::kKvLoraRank * sizeof(__nv_bfloat16);
                const size_t kpe_b = static_cast<size_t>(L.kv_row_cap) * hy::kQkRopeDim  * sizeof(__nv_bfloat16);
                cudaMalloc(&L.d_ckv_cache, ckv_b); cudaMemset(L.d_ckv_cache, 0, ckv_b);
                cudaMalloc(&L.d_kpe_cache, kpe_b); cudaMemset(L.d_kpe_cache, 0, kpe_b);
                kv_tot += ckv_b + kpe_b;
            }

            /* DSA Compressed Indexer (12 DSA layers) */
            if (L.is_dsa && has_ix_q) {
                const std::string ixp = ap + ".compressed_indexer";
                if (load_matrix(ts, ixp + ".query_projection", 2048u, hy::kQLoraRank, 0u, 0u, 1u, wmode, L.ix_q_proj, tot_bytes) &&
                    load_matrix(ts, ixp + ".head_weight_projection", hy::kIdxHeads, hidden_size, 0u, 0u, 1u, wmode, L.ix_w_proj, tot_bytes) &&
                    load_matrix(ts, ixp + ".token_key_projection", hy::kIdxHeadDim, hidden_size, 0u, 0u, 1u, wmode, L.ix_tok_k_proj, tot_bytes) &&
                    load_vec_f32_any(ts, {ixp + ".token_key_norm.weight", ixp + ".token_key_norm"}, &L.d_ix_tok_k_norm, nullptr, &tot_bytes) &&
                    load_small_matrix_f32(ts, ixp + ".key_value_projection", hy::kIdxHeadDim, hy::kIdxHeadDim, &L.d_ix_w_kv, tot_bytes, e->stream) &&
                    load_small_matrix_f32(ts, ixp + ".key_gate_projection", hy::kIdxHeadDim, hy::kIdxHeadDim, &L.d_ix_w_kg, tot_bytes, e->stream) &&
                    load_vec_f32_any(ts, {ixp + ".key_norm.weight", ixp + ".key_norm"}, &L.d_ix_key_norm, nullptr, &tot_bytes) &&
                    load_vec_f32_any(ts, {ixp + ".intra_group_ape", ixp + ".intra_group_ape.weight"}, &L.d_ix_intra_ape, nullptr, &tot_bytes)) {
                    L.has_indexer = true;
                    L.k_tok_cap   = bloodengine::spark::hy41_rt::hy41_dcp_local_cap(max_seq + 16u, dcp_size);
                    L.max_groups  = bloodengine::spark::hy41_rt::hy41_dcp_local_cap((max_seq + 3u) / 4u + 1u, dcp_size);
                    const size_t ktok_b = static_cast<size_t>(L.k_tok_cap) * hy::kIdxHeadDim * sizeof(float);
                    const size_t kgrp_b = static_cast<size_t>(L.max_groups) * hy::kIdxHeadDim * sizeof(float);
                    cudaMalloc(&L.d_k_tok_cache, ktok_b); cudaMemset(L.d_k_tok_cache, 0, ktok_b);
                    cudaMalloc(&L.d_k_grp_cache, kgrp_b); cudaMemset(L.d_k_grp_cache, 0, kgrp_b);
                    kv_tot += ktok_b + kgrp_b;
                    BeMatrix* iq_p[1] = {&L.ix_q_proj};
                    pack_dense_from_bf16(iq_p, 1u, L.ix_q_dw, e->stream);
                    BeMatrix* ik_p[1] = {&L.ix_tok_k_proj};
                    pack_dense_from_bf16(ik_p, 1u, L.ix_tok_k_dw, e->stream);
                } else {
                    fprintf(stderr, "[Hy41] Warning: incomplete DSA compressed_indexer on layer %u; falling back to dense DSA\n", li);
                }
            }
            if (L.is_dsa) dsa_layer_ids.push_back(li);

            /* MLP: Dense L0 (`13824`) vs L1..41 `512E Top-16 LatentMoE` */
            const bool is_moe_layer = (li > 0u) && (has_any_matrix(ts, mp + ".gate") ||
                                                    has_any_matrix(ts, mp + ".routed_expert_down_proj"));
            L.is_moe = is_moe_layer;
            if (!is_moe_layer) {
                (void)bloodengine::spark::hy41_rt::hy41_tp_partition(
                    dense_inter, di_align, tp_rank, tp_ws, L.dense_inter_start, L.dense_inter_loc);
                if (has_any_matrix(ts, mp + ".gate_up_proj")) {
                    if (!hy41_load_mat_slice(ts, mp + ".gate_up_proj", L.dense_inter_start, L.dense_inter_loc, hidden_size, 0u, hidden_size, wmode, L.gate_proj, tot_bytes, false, tp_rank) ||
                        !hy41_load_mat_slice(ts, mp + ".gate_up_proj", dense_inter + L.dense_inter_start, L.dense_inter_loc, hidden_size, 0u, hidden_size, wmode, L.up_proj,   tot_bytes, false, tp_rank)) {
                        fprintf(stderr, "[Hy41] Failed loading fused gate_up_proj on L%u\n", li);
                        return false;
                    }
                } else {
                    if (!hy41_load_mat_slice(ts, mp + ".gate_proj", L.dense_inter_start, L.dense_inter_loc, hidden_size, 0u, hidden_size, wmode, L.gate_proj, tot_bytes, false, tp_rank) ||
                        !hy41_load_mat_slice(ts, mp + ".up_proj",   L.dense_inter_start, L.dense_inter_loc, hidden_size, 0u, hidden_size, wmode, L.up_proj,   tot_bytes, false, tp_rank)) {
                        fprintf(stderr, "[Hy41] Failed loading gate/up_proj on L%u\n", li);
                        return false;
                    }
                }
                if (!hy41_load_mat_slice(ts, mp + ".down_proj", 0u, hidden_size, dense_inter, L.dense_inter_start, L.dense_inter_loc, wmode, L.down_proj, tot_bytes, false, tp_rank)) {
                    fprintf(stderr, "[Hy41] Failed loading down_proj on L%u\n", li);
                    return false;
                }
                if (L.gate_proj.kind == MAT_EXL3 && L.up_proj.kind == MAT_EXL3 && L.gate_proj.K == L.up_proj.K) {
                    L.exl3_l0_same_su = hy41_vec_f32_equal_gpu(L.gate_proj.d_exl3_su, L.up_proj.d_exl3_su, L.gate_proj.K, e->stream);
                }
                {
                    BeMatrix* l0_gu[2] = {&L.gate_proj, &L.up_proj};
                    pack_dense_from_bf16(l0_gu, 2u, L.l0_gu_dw, e->stream);
                    BeMatrix* l0_dn[1] = {&L.down_proj};
                    pack_dense_from_bf16(l0_dn, 1u, L.l0_dn_dw, e->stream);
                }
                (void)load_vec_f32_any(ts, {mp + ".post_fc2_norm.weight", lp + ".post_fc2_norm.weight"},
                                       &L.d_post_mlp_norm, nullptr, &tot_bytes);
                make_norm_bf16(L.d_post_mlp_norm, L.d_post_mlp_norm_bf16, hidden_size, e->stream);
            } else {
                uint32_t r_start = 0u, inter_loc = 0u;
                (void)bloodengine::spark::hy41_rt::hy41_tp_partition(
                    moe_inter, mi_align, tp_rank, tp_ws, r_start, inter_loc);

                if (!load_matrix(ts, mp + ".gate", num_experts, hidden_size, 0u, 0u, 1u, 0u, L.moe_router, tot_bytes, false) ||
                    !load_matrix(ts, mp + ".routed_expert_down_proj", latent_dim, hidden_size, 0u, 0u, 1u, wmode, L.lat_down_proj, tot_bytes, false) ||
                    !load_matrix(ts, mp + ".routed_expert_up_proj", hidden_size, latent_dim, 0u, 0u, 1u, wmode, L.lat_up_proj, tot_bytes, false)) {
                    fprintf(stderr, "[Hy41] Failed loading LatentMoE router/latent projections on L%u\n", li);
                    return false;
                }
                (void)load_vec_f32_any(ts, {mp + ".gate.e_score_correction_bias", mp + ".e_score_correction_bias"},
                                       &L.d_router_bias, nullptr, &tot_bytes);

                /* Load 512E routed experts across EXL3 / JANGH2 / JANG_4M / NVFP4 / separate-3D / MLX switch_mlp / per-expert-Affine */
                bool loaded_exps = false;
                const std::string ep_base =
                    (ts.has(mp + ".switch_mlp.gate_up_proj.trellis") ||
                     ts.has(mp + ".switch_mlp.gate_up_proj.tq2_packed") ||
                     ts.has(mp + ".switch_mlp.gate_up_proj.jt_packed") ||
                     ts.has(mp + ".switch_mlp.gate_up_proj.weight") ||
                     ts.has(mp + ".switch_mlp.gate_proj.trellis") ||
                     ts.has(mp + ".switch_mlp.gate_proj.tq2_packed") ||
                     ts.has(mp + ".switch_mlp.gate_proj.jt_packed") ||
                     ts.has(mp + ".switch_mlp.gate_proj.weight") ||
                     ts.has(mp + ".switch_mlp.0.gate_proj.weight") ||
                     ts.has(mp + ".switch_mlp.0.gate_proj.weight_packed"))
                    ? (mp + ".switch_mlp") : (mp + ".experts");
                if (ts.has(ep_base + ".gate_up_proj.trellis") && ts.has(ep_base + ".down_proj.trellis")) {
                    loaded_exps =
                        load_hy41_moe3d_exl3_proj(ts, ep_base, "gate_up_proj", num_experts,
                                                  2u * moe_inter, r_start, inter_loc, latent_dim, 0u, latent_dim,
                                                  L.moe_gate, tot_bytes) &&
                        load_hy41_moe3d_exl3_proj(ts, ep_base, "gate_up_proj", num_experts,
                                                  2u * moe_inter, moe_inter + r_start, inter_loc, latent_dim, 0u, latent_dim,
                                                  L.moe_up, tot_bytes) &&
                        load_hy41_moe3d_exl3_proj(ts, ep_base, "down_proj", num_experts,
                                                  latent_dim, 0u, latent_dim, moe_inter, r_start, inter_loc,
                                                  L.moe_down, tot_bytes);
                } else if (ts.has(ep_base + ".gate_proj.trellis") || ts.has(ep_base + ".0.gate_proj.trellis")) {
                    loaded_exps =
                        load_hy41_moe3d_exl3_proj(ts, ep_base, "gate_proj", num_experts,
                                                  moe_inter, r_start, inter_loc, latent_dim, 0u, latent_dim,
                                                  L.moe_gate, tot_bytes) &&
                        load_hy41_moe3d_exl3_proj(ts, ep_base, "up_proj", num_experts,
                                                  moe_inter, r_start, inter_loc, latent_dim, 0u, latent_dim,
                                                  L.moe_up, tot_bytes) &&
                        load_hy41_moe3d_exl3_proj(ts, ep_base, "down_proj", num_experts,
                                                  latent_dim, 0u, latent_dim, moe_inter, r_start, inter_loc,
                                                  L.moe_down, tot_bytes);
                } else if (ts.has(ep_base + ".gate_up_proj.tq2_packed") ||
                           ts.has(ep_base + ".gate_up_proj.weight") ||
                           ts.has(ep_base + ".gate_up_proj.jt_packed")) {
                    /* Format 1 (JANGH2) & Format 2 (JANG_4M): fused 3D gate_up_proj + 3D down_proj */
                    loaded_exps =
                        load_moe3d_fused_gu(ts, ep_base + ".gate_up_proj", 0u, num_experts,
                                            moe_inter, r_start, inter_loc, latent_dim,
                                            L.moe_gate, L.moe_up, L.moe_shared_gu, tot_bytes) &&
                        load_moe3d_stacked_proj(ts, ep_base + ".down_proj", 0u, num_experts,
                                                latent_dim, 0u, latent_dim, moe_inter, r_start, inter_loc,
                                                L.moe_down, tot_bytes);
                } else if (ts.has(ep_base + ".gate_proj.tq2_packed") ||
                           ts.has(ep_base + ".gate_proj.weight") ||
                           ts.has(ep_base + ".gate_proj.jt_packed")) {
                    /* Separate 3D gate_proj / up_proj / down_proj */
                    loaded_exps =
                        load_moe3d_stacked_proj(ts, ep_base + ".gate_proj", 0u, num_experts,
                                                moe_inter, r_start, inter_loc, latent_dim, 0u, latent_dim,
                                                L.moe_gate, tot_bytes) &&
                        load_moe3d_stacked_proj(ts, ep_base + ".up_proj", 0u, num_experts,
                                                moe_inter, r_start, inter_loc, latent_dim, 0u, latent_dim,
                                                L.moe_up, tot_bytes) &&
                        load_moe3d_stacked_proj(ts, ep_base + ".down_proj", 0u, num_experts,
                                                latent_dim, 0u, latent_dim, moe_inter, r_start, inter_loc,
                                                L.moe_down, tot_bytes);
                } else if (ts.has(ep_base + ".0.gate_proj.weight_packed")) {
                    /* Format 3 (NVFP4): opt-in Strata NVMe pager (0 B VRAM slab) OR 8-thread coalesced O_DIRECT VRAM load */
                    if (opt_in_strata) {
                        bloodengine::spark::hy41_rt::Hy41PendingStrataLayer pl{};
                        pl.backbone_layer = li;
                        pl.strata_layer   = static_cast<uint32_t>(pending_strata.size());
                        if (bloodengine::spark::hy41_rt::hy41_strata_probe_nvfp4_layer_experts(
                                ts, ep_base, num_experts, inter_loc, pl.strata_layer,
                                strata_shard_map, strata_shard_paths, pl.layout, pl.descs)) {
                            L.strata_offloaded = true;
                            L.strata_layer_idx = pl.strata_layer;
                            L.strata_layout    = pl.layout;
                            L.moe_gate.kind    = bloodengine::spark::moe3d::MOE3D_NVFP4;
                            L.moe_gate.E       = num_experts;
                            L.moe_gate.N       = inter_loc;
                            L.moe_gate.K       = latent_dim;
                            pending_strata.push_back(std::move(pl));
                            loaded_exps = true;
                        }
                    }
                    if (!loaded_exps) {
                        loaded_exps = load_hy41_nvfp4_layer_experts_parallel(
                            ts, ep_base, num_experts, moe_inter, r_start, inter_loc, latent_dim,
                            L.moe_gate, L.moe_up, L.moe_down, nvfp4_load_buf, tot_bytes, e->stream);
                    }
                    if (!loaded_exps) {
                        L.moe_gate.free_gpu(); L.moe_up.free_gpu(); L.moe_down.free_gpu();
                        loaded_exps =
                            load_moe3d_nvfp4_experts(ts, ep_base, "gate_proj", 0u, num_experts,
                                                     moe_inter, r_start, inter_loc, latent_dim, 0u, latent_dim,
                                                     L.moe_gate, tot_bytes) &&
                            load_moe3d_nvfp4_experts(ts, ep_base, "up_proj", 0u, num_experts,
                                                     moe_inter, r_start, inter_loc, latent_dim, 0u, latent_dim,
                                                     L.moe_up, tot_bytes) &&
                            load_moe3d_nvfp4_experts(ts, ep_base, "down_proj", 0u, num_experts,
                                                     latent_dim, 0u, latent_dim, moe_inter, r_start, inter_loc,
                                                     L.moe_down, tot_bytes);
                    }
                } else if (ts.has(ep_base + ".0.gate_proj.weight") && ts.has(ep_base + ".0.gate_proj.scales")) {
                    /* Fallback: per-expert Affine packed into contiguous 3D MOE3D_AFFINE */
                    loaded_exps =
                        load_moe3d_per_expert_affine(ts, ep_base, "gate_proj", num_experts,
                                                     moe_inter, r_start, inter_loc, latent_dim, 0u, latent_dim,
                                                     L.moe_gate, tot_bytes) &&
                        load_moe3d_per_expert_affine(ts, ep_base, "up_proj", num_experts,
                                                     moe_inter, r_start, inter_loc, latent_dim, 0u, latent_dim,
                                                     L.moe_up, tot_bytes) &&
                        load_moe3d_per_expert_affine(ts, ep_base, "down_proj", num_experts,
                                                     latent_dim, 0u, latent_dim, moe_inter, r_start, inter_loc,
                                                     L.moe_down, tot_bytes);
                }
                if (!loaded_exps) {
                    fprintf(stderr, "[Hy41] Failed loading 512E routed experts on L%u\n", li);
                    return false;
                }
                if (detected_moe_kind == bloodengine::spark::moe3d::MOE3D_NONE) {
                    detected_moe_kind = L.moe_gate.kind;
                }

                /* Shared Experts (128-aligned balanced TP=1/2/3/4 sharding!) */
                const std::string sep = (has_any_matrix(ts, mp + ".shared_experts.gate_proj") ||
                                         has_any_matrix(ts, mp + ".shared_experts.gate_up_proj"))
                                            ? (mp + ".shared_experts")
                                            : (mp + ".shared_expert");
                uint32_t sh_full = shared_inter;
                if (const TensorEntry* sg = ts.get(sep + ".gate_proj.weight")) {
                    if (sg->shape.size() == 2 && sg->shape[0] > 0) sh_full = static_cast<uint32_t>(sg->shape[0]);
                } else if (const TensorEntry* sg = ts.get(sep + ".gate_proj.weight_packed")) {
                    if (sg->shape.size() == 2 && sg->shape[0] > 0) sh_full = static_cast<uint32_t>(sg->shape[0]);
                } else if (const TensorEntry* sg = ts.get(sep + ".gate_proj.tq2_packed")) {
                    if (sg->shape.size() == 2 && sg->shape[0] > 0) sh_full = static_cast<uint32_t>(sg->shape[0]);
                } else if (const TensorEntry* sg = ts.get(sep + ".gate_proj.trellis")) {
                    if (sg->shape.size() == 3 && sg->shape[1] > 0) sh_full = static_cast<uint32_t>(sg->shape[1] * 16ULL);
                } else if (const TensorEntry* sg = ts.get(sep + ".gate_up_proj.weight")) {
                    if (sg->shape.size() == 2 && sg->shape[0] > 0) sh_full = static_cast<uint32_t>(sg->shape[0] / 2ULL);
                }
                if (sh_full > shared_inter) shared_inter = sh_full;
                const uint32_t sh_align = ((sh_full % 128u) == 0u) ? 128u : 1u;
                if (has_any_matrix(ts, sep + ".gate_up_proj")) {
                    (void)bloodengine::spark::hy41_rt::hy41_tp_partition(sh_full, sh_align, tp_rank, tp_ws, L.sh_inter_start, L.sh_inter_loc);
                    if (!hy41_load_mat_slice(ts, sep + ".gate_up_proj", L.sh_inter_start, L.sh_inter_loc, hidden_size, 0u, hidden_size, wmode, L.sh_gate, tot_bytes, false, tp_rank) ||
                        !hy41_load_mat_slice(ts, sep + ".gate_up_proj", sh_full + L.sh_inter_start, L.sh_inter_loc, hidden_size, 0u, hidden_size, wmode, L.sh_up,   tot_bytes, false, tp_rank) ||
                        !hy41_load_mat_slice(ts, sep + ".down_proj", 0u, hidden_size, sh_full, L.sh_inter_start, L.sh_inter_loc, wmode, L.sh_down, tot_bytes, false, tp_rank)) {
                        fprintf(stderr, "[Hy41] Failed loading fused shared_experts on L%u\n", li);
                        return false;
                    }
                } else if (has_any_matrix(ts, sep + ".gate_proj")) {
                    (void)bloodengine::spark::hy41_rt::hy41_tp_partition(sh_full, sh_align, tp_rank, tp_ws, L.sh_inter_start, L.sh_inter_loc);
                    if (!hy41_load_mat_slice(ts, sep + ".gate_proj", L.sh_inter_start, L.sh_inter_loc, hidden_size, 0u, hidden_size, wmode, L.sh_gate, tot_bytes, false, tp_rank) ||
                        !hy41_load_mat_slice(ts, sep + ".up_proj",   L.sh_inter_start, L.sh_inter_loc, hidden_size, 0u, hidden_size, wmode, L.sh_up,   tot_bytes, false, tp_rank) ||
                        !hy41_load_mat_slice(ts, sep + ".down_proj", 0u, hidden_size, sh_full, L.sh_inter_start, L.sh_inter_loc, wmode, L.sh_down, tot_bytes, false, tp_rank)) {
                        fprintf(stderr, "[Hy41] Failed loading shared_experts on L%u\n", li);
                        return false;
                    }
                }
                if (L.sh_gate.kind == MAT_EXL3 && L.sh_up.kind == MAT_EXL3 && L.sh_gate.K == L.sh_up.K) {
                    L.exl3_sh_same_su = hy41_vec_f32_equal_gpu(L.sh_gate.d_exl3_su, L.sh_up.d_exl3_su, L.sh_gate.K, e->stream);
                }
                (void)load_vec_f32_any(ts, {mp + ".combine_output_norm.weight", lp + ".combine_output_norm.weight"},
                                       &L.d_post_mlp_norm, nullptr, &tot_bytes);
                make_norm_bf16(L.d_post_mlp_norm, L.d_post_mlp_norm_bf16, hidden_size, e->stream);
                /* Pack BF16 LatentMoE dense projections (router for NVFP4; JANGH2 router packed after BF16Act gate!) */
                if (L.moe_gate.kind == bloodengine::spark::moe3d::MOE3D_NVFP4 &&
                    L.moe_router.kind == MAT_BF16 && !L.moe_router.d_bias) {
                    BeMatrix* rt_p[1] = {&L.moe_router};
                    pack_dense_from_bf16(rt_p, 1u, L.router_dw, e->stream);
                }
                if (L.sh_inter_loc > 0u &&
                    dense_part_eligible(L.sh_gate, dense_kind, false) &&
                    dense_part_eligible(L.sh_up, dense_kind, false) &&
                    dense_part_eligible(L.lat_down_proj, dense_kind, false)) {
                    BeMatrix* lsg[3] = {&L.lat_down_proj, &L.sh_gate, &L.sh_up};
                    pack_dense_from_bf16(lsg, 3u, L.lat_sh_gu_dw, e->stream);
                } else {
                    BeMatrix* ldn[1] = {&L.lat_down_proj};
                    pack_dense_from_bf16(ldn, 1u, L.lat_dn_dw, e->stream);
                }
                {
                    BeMatrix* lup[1] = {&L.lat_up_proj};
                    pack_dense_from_bf16(lup, 1u, L.lat_up_dw, e->stream);
                    BeMatrix* sdn[1] = {&L.sh_down};
                    pack_dense_from_bf16(sdn, 1u, L.sh_dn_dw, e->stream);
                }
            }

            /* Opt-in Wave 20C BePageKinds (BE_PAGE_KINDS=1): relocate hot decode weights into fast-page slabs */
            if (weight_pool.page_kinds_active()) {
                hy41_relocate_dw(L.qkvl_dw, e->stream);
                hy41_relocate_dw(L.q_b_dw, e->stream);
                hy41_relocate_dw(L.o_proj_dw, e->stream);
                hy41_relocate_dw(L.ix_q_dw, e->stream);
                hy41_relocate_dw(L.ix_tok_k_dw, e->stream);
                hy41_relocate_dw(L.l0_gu_dw, e->stream);
                hy41_relocate_dw(L.l0_dn_dw, e->stream);
                hy41_relocate_dw(L.router_dw, e->stream);
                hy41_relocate_dw(L.lat_sh_gu_dw, e->stream);
                hy41_relocate_dw(L.lat_dn_dw, e->stream);
                hy41_relocate_dw(L.lat_up_dw, e->stream);
                hy41_relocate_dw(L.sh_dn_dw, e->stream);
                if (L.d_w_uk_fp8) (void)hy41_relocate_ptr(L.d_w_uk_fp8, static_cast<size_t>(L.h_loc) * 512ULL * 192ULL, e->stream);
                if (L.d_w_uk_sc)  (void)hy41_relocate_ptr(L.d_w_uk_sc,  static_cast<size_t>(L.h_loc) * 512ULL * 6ULL * sizeof(__nv_bfloat16), e->stream);
                if (L.d_w_uv_fp8) (void)hy41_relocate_ptr(L.d_w_uv_fp8, static_cast<size_t>(L.h_loc) * 256ULL * 512ULL, e->stream);
                if (L.d_w_uv_sc)  (void)hy41_relocate_ptr(L.d_w_uv_sc,  static_cast<size_t>(L.h_loc) * 256ULL * 16ULL * sizeof(__nv_bfloat16), e->stream);
                if (L.d_w_uk_bf16) (void)hy41_relocate_ptr(L.d_w_uk_bf16, static_cast<size_t>(L.h_loc) * 512ULL * 192ULL * sizeof(__nv_bfloat16), e->stream);
                if (L.d_w_uv_bf16) (void)hy41_relocate_ptr(L.d_w_uv_bf16, static_cast<size_t>(L.h_loc) * 256ULL * 512ULL * sizeof(__nv_bfloat16), e->stream);
                hy41_relocate_mat(L.q_a_proj, e->stream);
                hy41_relocate_mat(L.q_b_proj, e->stream);
                hy41_relocate_mat(L.kv_a_proj, e->stream);
                hy41_relocate_mat(L.linear_gate, e->stream);
                hy41_relocate_mat(L.o_proj, e->stream);
                hy41_relocate_mat(L.gate_proj, e->stream);
                hy41_relocate_mat(L.up_proj, e->stream);
                hy41_relocate_mat(L.down_proj, e->stream);
                hy41_relocate_mat(L.moe_router, e->stream);
                hy41_relocate_mat(L.lat_down_proj, e->stream);
                hy41_relocate_mat(L.lat_up_proj, e->stream);
                hy41_relocate_mat(L.sh_gate, e->stream);
                hy41_relocate_mat(L.sh_up, e->stream);
                hy41_relocate_mat(L.sh_down, e->stream);
                if (L.is_moe && !L.strata_offloaded) {
                    hy41_relocate_moe3d(L.moe_gate, e->stream);
                    if (!L.moe_shared_gu) hy41_relocate_moe3d(L.moe_up, e->stream);
                    hy41_relocate_moe3d(L.moe_down, e->stream);
                }
            }
        }

        /* Initialize fixed-ceiling SparkStrataGpuPool if opt-in Strata NVMe offload was activated */
        if (!pending_strata.empty()) {
            using namespace bloodengine::spark::strata_gpu;
            uint32_t max_exp_b = BE_STRATA_PAGE_ALIGN;
            uint64_t tot_exp_b = 0ULL;
            for (const auto& pl : pending_strata) {
                for (const auto& d : pl.descs) {
                    if (d.total_bytes > max_exp_b) max_exp_b = d.total_bytes;
                    tot_exp_b += d.total_bytes;
                }
            }
            uint64_t vram_budget_b = 0ULL;
            if (const char* vm_env = std::getenv("BE_EXPERT_VRAM_MB")) {
                const long long mb = std::atoll(vm_env);
                if (mb > 0LL) vram_budget_b = static_cast<uint64_t>(mb) << 20u;
            } else {
                const double avail_g = parse_meminfo_avail_gib();
                vram_budget_b = (avail_g > 6.0)
                    ? static_cast<uint64_t>((avail_g - 4.0) * 0.5 * 1024.0 * 1024.0 * 1024.0)
                    : (512ULL << 20u);
            }
            SparkStrataGpuConfig scfg{};
            scfg.num_layers            = static_cast<uint32_t>(pending_strata.size());
            scfg.experts_per_layer     = num_experts;
            scfg.top_k                 = top_k;
            scfg.max_batch_tokens      = 16u;
            scfg.max_expert_bytes      = max_exp_b;
            scfg.total_expert_bytes    = tot_exp_b;
            scfg.vram_budget_bytes     = vram_budget_b;
            scfg.opt_in_ram_bytes      = 0ULL; /* Strict GB10 UMA discipline: 0 B UMA RAM tier! */
            scfg.is_uma                = true;
            scfg.allow_ram_on_uma      = false;
            scfg.global_shared_pool    = true;
            scfg.enable_async_prefetch = (strata_lookahead > 0u);
            scfg.enable_pdl            = true;
            if (strata_pool.init(scfg) != 0) {
                fprintf(stderr, "[Hy41] SparkStrataGpuPool init failed\n");
                free_gpu();
                return false;
            }
            for (const auto& spath : strata_shard_paths) {
                if (strata_pool.register_shard_file(spath.c_str()) < 0) {
                    fprintf(stderr, "[Hy41] Strata failed to open shard %s\n", spath.c_str());
                    free_gpu();
                    return false;
                }
            }
            for (const auto& pl : pending_strata) {
                for (const auto& d : pl.descs) {
                    if (!strata_pool.register_expert(d)) {
                        fprintf(stderr, "[Hy41] Strata failed to register (L=%u, E=%u)\n", d.layer_idx, d.expert_idx);
                        free_gpu();
                        return false;
                    }
                }
            }
            strata_enabled       = true;
            strata_num_layers    = static_cast<uint32_t>(pending_strata.size());
            strata_prefill_hist.assign(static_cast<size_t>(strata_num_layers) * num_experts, 0u);
            strata_prefill_dirty = false;
            const SparkStrataGpuTelemetry st = strata_pool.telemetry();
            tot_bytes += st.vram_pool_bytes;
            if (tp_rank == 0u) {
                fprintf(stderr,
                        "[Hy41] Strata SSD offload active: %u MoE layers x %u experts (%.2f GiB cold), "
                        "VRAM pool=%u slots (%.1f MiB), ram_tier=%llu B, io_uring=%u, O_DIRECT=%u, lookahead=L+%u\n",
                        strata_num_layers, num_experts,
                        static_cast<double>(tot_exp_b) / (1024.0 * 1024.0 * 1024.0),
                        st.num_vram_slots, static_cast<double>(st.vram_pool_bytes) / (1024.0 * 1024.0),
                        static_cast<unsigned long long>(st.ram_tier_bytes),
                        st.uring_enabled ? 1u : 0u, st.direct_io_enabled ? 1u : 0u, strata_lookahead);
            }
        }

        /* Summarize detected quant format */
        const char* dk_str = (dense_kind == hy::HY41_DENSE_MXFP8) ? "MXFP8"
                           : ((dense_kind == hy::HY41_DENSE_BF12) ? "BF12"
                           : ((dense_kind == hy::HY41_DENSE_BF16) ? "BF16-Stream" : "Native"));
        switch (detected_moe_kind) {
            case bloodengine::spark::moe3d::MOE3D_EXL3:
                snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "Hy4.1 EXL3 (%.1fbpw 3D MoE)",
                         (layers.size() > 1u) ? (0.5 * layers[1].moe_gate.eff_exl3_bits2()) : 0.0);
                break;
            case bloodengine::spark::moe3d::MOE3D_JANGH2:
                snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "Hy4.1 JANGH2 (H32 3D MoE)");
                break;
            case bloodengine::spark::moe3d::MOE3D_AFFINE:
                snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "Hy4.1 JANG_4M (Affine 3D MoE)");
                break;
            case bloodengine::spark::moe3d::MOE3D_NVFP4:
                snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "Hy4.1 NVFP4 + %s (Wave10A)", dk_str);
                break;
            case bloodengine::spark::moe3d::MOE3D_JANGT:
                snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "Hy4.1 JANGT (H128 3D MoE)");
                break;
            default:
                snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "Hy4.1-Flash");
                break;
        }

        /* Load Native Inline Zero-KV `DFly2.1` Drafter (`model.dfly_layers.*`) BEFORE Engram so /proc/meminfo is accurate! */
        trim_short_row_aff8();
        load_dfly(e, ts, c, root_cfg, mpref, wmode, tot_bytes);

        if (pk_cfg.use_page_kinds && tp_rank == 0u) {
            char pk_buf[512];
            weight_pool.telemetry().format_summary(pk_buf, sizeof(pk_buf));
            fprintf(stderr, "[Hy41] %s (largest_contig=%.2f MiB)\n",
                    pk_buf, static_cast<double>(weight_pool.arena().largest_contiguous_bytes()) / (1024.0 * 1024.0));
        }

        /* Allocate target post-norm hidden cache + Wave 10A/10E Graph metadata & rollback descriptors */
        cudaMalloc(&d_last_h_post_norm, static_cast<size_t>(hidden_size) * sizeof(float));
        cudaMalloc(&d_verify_h_post_norm, 16ULL * static_cast<size_t>(hidden_size) * sizeof(float));
        cudaMemset(d_last_h_post_norm, 0, static_cast<size_t>(hidden_size) * sizeof(float));
        cudaMemset(d_verify_h_post_norm, 0, 16ULL * static_cast<size_t>(hidden_size) * sizeof(float));

        cudaHostAlloc(&h_meta_pin,      sizeof(hy::Hy41GraphStepMeta), cudaHostAllocDefault);
        cudaMalloc(&d_meta,             sizeof(hy::Hy41GraphStepMeta));
        cudaHostAlloc(&h_dfly_meta_pin, sizeof(hy::Hy41DflyGraphMeta), cudaHostAllocDefault);
        cudaMalloc(&d_dfly_meta,        sizeof(hy::Hy41DflyGraphMeta));
        cudaHostAlloc(&h_graph_ids_pin, 16ULL * sizeof(int32_t), cudaHostAllocDefault);
        cudaMalloc(&d_graph_ids,        16ULL * sizeof(int32_t));
        cudaHostAlloc(&h_dfly_ids_pin,  8ULL * sizeof(int32_t), cudaHostAllocDefault);
        cudaHostAlloc(&h_eng_mask_pin,  16ULL * sizeof(uint8_t), cudaHostAllocDefault);
        for (uint32_t s = 0u; s < 4u; ++s) {
            cudaHostAlloc(&h_eng_rows_pin[s], 16ULL * hy::kEngramHeads * sizeof(uint32_t), cudaHostAllocDefault);
            cudaMalloc(&d_eng_rows_slot[s],   16ULL * hy::kEngramHeads * sizeof(uint32_t));
            cudaMalloc(&d_eng_slot_bf16[s],   16ULL * hy::kEngramDim   * sizeof(__nv_bfloat16));
        }
        cudaHostAlloc(&h_rb_descs_pin, 16ULL * sizeof(hy::Hy41RollbackDsaDesc), cudaHostAllocDefault);
        cudaMalloc(&d_rb_descs,        16ULL * sizeof(hy::Hy41RollbackDsaDesc));

        /* Release GB10 fast-page decoys before Engram RAM pinning & scratch pre-allocation */
        fast_decoys.release();

        /* Pre-allocate scratch up to min(max_seq, 2048/4096) when plenty of UMA is free (0ms lazy cudaMalloc on PF2048/4096!) */
        trim_short_row_aff8();
        const double avail_pre = parse_meminfo_avail_gib();
        if (!std::getenv("BE_PREFILL_CHUNK") && tp_ws == 1u &&
            (detected_moe_kind == bloodengine::spark::moe3d::MOE3D_NVFP4 ||
             detected_moe_kind == bloodengine::spark::moe3d::MOE3D_JANGH2) &&
            max_seq >= 4096u && avail_pre >= 10.0 && e->max_m < 4096u) {
            /* Single-shot PF4096 on 1x Spark: reads dense/MoE weights ONCE instead of 2x2048! */
            e->max_m = std::min<uint32_t>(4096u, max_seq);
        }
        const uint32_t pre_cap = ((tp_ws >= 2u && avail_pre >= 45.0) ||
                                  (tp_ws == 1u && e->max_m >= 4096u && avail_pre >= 10.0))
                                     ? 4096u : 2048u;
        const uint32_t pre_m = (avail_pre >= 10.0)
                                   ? std::min<uint32_t>(std::max<uint32_t>(max_seq, e->max_m ? e->max_m : 64u), pre_cap)
                                   : std::min<uint32_t>(e->max_m ? e->max_m : 64u, 256u);
        if (detected_moe_kind == bloodengine::spark::moe3d::MOE3D_NVFP4) {
            dfly.is_nvfp4_moe = true;
            nvfp4_sc.ensure(pre_m, moe_inter / tp_ws);
        } else if (detected_moe_kind == bloodengine::spark::moe3d::MOE3D_JANGH2) {
            nvfp4_sc.ensure(pre_m, moe_inter / tp_ws);
            jangh2_sc.ensure(std::min<uint32_t>(pre_m, 64u), moe_inter / tp_ws);
        }
        if (!ensure_scratch(pre_m)) return false;
        if (pre_m >= 64u && dense_kind == hy::HY41_DENSE_MXFP8) {
            const uint32_t swa_pre = std::min<uint32_t>(pre_m, (swa_ring_cap == 0u) ? 4096u : 2048u);
            ensure_swa_unabs_scratch(swa_pre, swa_pre + hy::kSlidingWindow);
            ensure_mla_fp8_scratch(pre_m);
        }

        /* Wave 20D: Precompute per-row max(|w|) [E, N] & per-expert max(|w|) [E] ONCE for Affine 3D MoE layers!
         * Saves ~9.2 GB of redundant scale/bias DRAM scans across 41 layers on every prefill (advisory: falls back to on-the-fly if OOM). */
        {
            namespace m3 = bloodengine::spark::moe3d;
            auto mk_af_desc = [](const Moe3DProj& p) -> hy::Hy41AffineProjDesc {
                hy::Hy41AffineProjDesc d{};
                d.d_w        = reinterpret_cast<const uint32_t*>(p.d_w);
                d.d_s        = reinterpret_cast<const __nv_bfloat16*>(p.d_s);
                d.d_b        = reinterpret_cast<const __nv_bfloat16*>(p.d_b);
                d.E          = p.E;
                d.N          = p.N;
                d.K          = p.K;
                d.bits       = p.bits;
                d.gs         = p.gs;
                d.wpr        = p.eff_wpr();
                d.row_offset = p.row_offset;
                d.stride_n   = p.eff_stride_n();
                return d;
            };
            bool any_precomp = false;
            for (auto& L : layers) {
                if (!L.is_moe) continue;
                if (L.moe_gate.kind != m3::MOE3D_AFFINE || L.moe_up.kind != m3::MOE3D_AFFINE || L.moe_down.kind != m3::MOE3D_AFFINE) continue;
                if (!L.moe_gate.d_w || !L.moe_gate.d_s || !L.moe_up.d_w || !L.moe_up.d_s || !L.moe_down.d_w || !L.moe_down.d_s) continue;
                if (L.moe_gate.E == 0u || L.moe_down.E == 0u) continue;
                const size_t gb = static_cast<size_t>(L.moe_gate.E) * L.moe_gate.N * sizeof(float);
                const size_t ub = static_cast<size_t>(L.moe_up.E)   * L.moe_up.N   * sizeof(float);
                const size_t db = static_cast<size_t>(L.moe_down.E) * L.moe_down.N * sizeof(float);
                const size_t eb = static_cast<size_t>(L.moe_down.E) * sizeof(float);
                if (cudaMalloc(&L.d_moe_down_exp_max, eb) == cudaSuccess) tot_bytes += eb;
                else L.d_moe_down_exp_max = nullptr;
                if (cudaMalloc(&L.d_moe_gate_amax, gb) == cudaSuccess) {
                    (void)hy::hy41_launch_pdl(e->stream, dim3(L.moe_gate.E), dim3(256u), 0u, true,
                                              hy::k_hy41_affine_precompute_row_amax, mk_af_desc(L.moe_gate), L.d_moe_gate_amax, static_cast<float*>(nullptr));
                    tot_bytes += gb;
                    any_precomp = true;
                } else {
                    L.d_moe_gate_amax = nullptr;
                }
                if (cudaMalloc(&L.d_moe_up_amax, ub) == cudaSuccess) {
                    (void)hy::hy41_launch_pdl(e->stream, dim3(L.moe_up.E), dim3(256u), 0u, true,
                                              hy::k_hy41_affine_precompute_row_amax, mk_af_desc(L.moe_up), L.d_moe_up_amax, static_cast<float*>(nullptr));
                    tot_bytes += ub;
                    any_precomp = true;
                } else {
                    L.d_moe_up_amax = nullptr;
                }
                if (cudaMalloc(&L.d_moe_down_amax, db) == cudaSuccess) {
                    (void)hy::hy41_launch_pdl(e->stream, dim3(L.moe_down.E), dim3(256u), 0u, true,
                                              hy::k_hy41_affine_precompute_row_amax, mk_af_desc(L.moe_down), L.d_moe_down_amax, L.d_moe_down_exp_max);
                    tot_bytes += db;
                    any_precomp = true;
                } else {
                    L.d_moe_down_amax = nullptr;
                    if (L.d_moe_down_exp_max != nullptr) {
                        (void)hy::hy41_launch_pdl(e->stream, dim3(L.moe_down.E), dim3(256u), 0u, true,
                                                  hy::k_hy41_affine_compute_exp_max, mk_af_desc(L.moe_down), L.d_moe_down_exp_max);
                        any_precomp = true;
                    }
                }
            }
            if (any_precomp) cudaStreamSynchronize(e->stream);
        }

        /* Load Real 119 GiB NVMe / Partial-RAM / VRAM Engram (`L = 1, 11, 21, 31`) */
        load_engram(e, ts, c, root_cfg, mpath, mpref, wmode, tot_bytes);
        if (any_engram_active) ensure_engram_scratch(16u);

        /* Enable Wave 10E End-to-End BF16 Activation Megakernel Suite when all weights are eligible */
        {
            const char* f32_env = std::getenv("BE_HY41_F32_ACT");
            const bool moe_bf16_ok =
                (detected_moe_kind == bloodengine::spark::moe3d::MOE3D_NVFP4) ||
                (detected_moe_kind == bloodengine::spark::moe3d::MOE3D_JANGH2);
            const bool emb_bf16_ok =
                ((e->embed_tokens.kind == MAT_BF16) && (!e->embed_tokens.d_signs) && (e->embed_scale == 1.0f)) ||
                (e->embed_tokens.kind == MAT_JANG_AFFINE);
            bool ok_bf16 = !(f32_env && f32_env[0] == '1') &&
                (dense_kind == hy::HY41_DENSE_MXFP8) &&
                moe_bf16_ok && emb_bf16_ok &&
                (d_final_norm_bf16 != nullptr) && (d_hc_head_fn_bf16 != nullptr) && ((hidden_size & 7u) == 0u);
            if (ok_bf16) {
                for (const auto& L : layers) {
                    if (!L.d_in_norm_bf16 || !L.d_post_attn_norm_bf16 ||
                        !L.d_post_proj_norm_bf16 || !L.d_post_mlp_norm_bf16 ||
                        !L.d_hc_attn_fn_bf16 || !L.d_hc_mlp_fn_bf16 ||
                        !L.qkvl_dw.valid() || !L.q_b_dw.valid() || !L.o_proj_dw.valid() ||
                        !L.d_w_uk_fp8 || !L.d_w_uv_fp8) {
                        ok_bf16 = false; break;
                    }
                    if (L.is_moe) {
                        const bool router_ok = L.router_dw.valid() ||
                            (L.moe_router.kind == MAT_BF16 && !L.moe_router.d_bias);
                        if (!router_ok || !L.lat_sh_gu_dw.valid() ||
                            !L.lat_up_dw.valid() || !L.sh_dn_dw.valid()) {
                            ok_bf16 = false; break;
                        }
                        if (detected_moe_kind == bloodengine::spark::moe3d::MOE3D_JANGH2) {
                            const uint32_t il = L.moe_gate.N;
                            if (L.moe_gate.kind != bloodengine::spark::moe3d::MOE3D_JANGH2 ||
                                L.moe_up.kind   != bloodengine::spark::moe3d::MOE3D_JANGH2 ||
                                L.moe_down.kind != bloodengine::spark::moe3d::MOE3D_JANGH2 ||
                                L.moe_gate.bits != 2u || L.moe_up.bits != 2u ||
                                (L.moe_down.bits != 2u && L.moe_down.bits != 3u) ||
                                (il != 384u && il != 768u && il != 1536u) ||
                                L.moe_down.row_offset != 0u ||
                                L.moe_down.eff_stride_n() != hy::kLatentDim) {
                                ok_bf16 = false; break;
                            }
                        }
                    } else {
                        if (!L.l0_gu_dw.valid() || !L.l0_dn_dw.valid()) {
                            ok_bf16 = false; break;
                        }
                    }
                    if (L.is_dsa && L.has_indexer) {
                        if (!L.ix_q_dw.valid() || !L.ix_tok_k_dw.valid() ||
                            L.ix_w_proj.kind != MAT_BF16 || L.ix_w_proj.d_bias != nullptr) {
                            ok_bf16 = false; break;
                        }
                    }
                }
            }
            if (ok_bf16) {
                for (uint32_t s = 0u; s < hy::kNumEngramLayers; ++s) {
                    if (engram[s].active && !engram[s].vk_dw.valid()) { ok_bf16 = false; break; }
                }
            }
            if (ok_bf16) {
                for (auto& L : layers) {
                    if (L.is_moe && !L.router_dw.valid()) {
                        BeMatrix* rt_p[1] = {&L.moe_router};
                        if (!pack_dense_from_bf16(rt_p, 1u, L.router_dw, e->stream)) {
                            ok_bf16 = false;
                            break;
                        }
                        if (weight_pool.page_kinds_active()) hy41_relocate_dw(L.router_dw, e->stream);
                    }
                }
            }
            use_bf16_act = ok_bf16;
            if (use_bf16_act) free_short_row_aff8();
            trim_short_row_aff8();
            if (use_bf16_act) {
                if (detected_moe_kind == bloodengine::spark::moe3d::MOE3D_JANGH2) {
                    snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "Hy4.1 JANGH2 + MXFP8-BF16Act (Wave29D)");
                    if (tp_rank == 0u) {
                        fprintf(stderr, "[Hy41] Wave 10E End-to-End BF16 Activation Megakernel Suite ENABLED for JANGH2 (Q8-g64 H32 MoE + 384t Super-iHC + MXFP8).\n");
                    }
                } else {
                    snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "Hy4.1 NVFP4 + MXFP8-BF16Act (Wave10E)");
                    if (tp_rank == 0u) {
                        fprintf(stderr, "[Hy41] Wave 10E End-to-End BF16 Activation Megakernel Suite ENABLED (fused RoCE AR+RMSNorm, 384t 1-CTA Super-iHC, BM=256 NVFP4).\n");
                    }
                }
            } else {
                fprintf(stderr, "[Hy41] rank=%u Wave 10E BF16Act disabled (dense_kind=%u moe_kind=%u emb_kind=%u).\n",
                        tp_rank, static_cast<unsigned>(dense_kind), static_cast<unsigned>(detected_moe_kind),
                        static_cast<unsigned>(e->embed_tokens.kind));
            }
        }

        /* Wave 10E-V2: Gather full-head/full-inter MXFP8 weights for Sequence-Parallel DP-Prefill on TP >= 2!
         * ALWAYS agree on DP eligibility across all TP ranks via 64B control sync so asymmetric load times
         * or any rank-local fallback NEVER desynchronizes BE_LOAD_READY_V1! */
        if (e->roce != nullptr && (tp_ws == 2u || tp_ws == 4u)) {
            const char* dp_env = std::getenv("BE_HY41_DP_PREFILL");
            const bool want_dp = (dp_env == nullptr || dp_env[0] != '0') && use_bf16_act &&
                                 (detected_moe_kind == bloodengine::spark::moe3d::MOE3D_NVFP4);
            uint8_t dp_sync[64]{};
            memcpy(dp_sync, want_dp ? "BE_HY41_DP_YES_" : "BE_HY41_DP_NO__", 15);
            int agree = 0;
            const int32_t rc = be_roce_agree_ctrl_64b(e->roce, dp_sync, &agree);
            if (rc == BE_OK && agree && want_dp) {
                build_dp_prefill_weights(e, tot_bytes);
            } else if (rc != BE_OK) {
                fprintf(stderr, "[Hy41] rank=%u BE_HY41_DP_SYNC failed rc=%d\n", tp_rank, rc);
            } else if (!agree && tp_rank == 0u) {
                fprintf(stderr, "[Hy41] DP-Prefill rank mismatch (want_dp=%d); skipping DP-Prefill cleanly.\n", want_dp ? 1 : 0);
            }
        }

#ifdef BE_HAS_CUBLASLT
        /* Precompute per-row FP8 E4M3 scales for all Affine matrices (zero Pass-1 scan in Cold Prefill!) */
        {
            using bloodengine::spark::prefill::SparkFp8PrefillEngine;
            auto pc = [&](BeMatrix& m) { SparkFp8PrefillEngine::precompute_affine_sw(m, e->stream); };
            for (auto& L : layers) {
                pc(L.q_a_proj); pc(L.q_b_proj); pc(L.kv_a_proj); pc(L.linear_gate); pc(L.o_proj);
                pc(L.ix_q_proj); pc(L.ix_w_proj); pc(L.ix_tok_k_proj);
                pc(L.gate_proj); pc(L.up_proj); pc(L.down_proj);
                pc(L.moe_router); pc(L.lat_down_proj); pc(L.lat_up_proj);
                pc(L.sh_gate); pc(L.sh_up); pc(L.sh_down);
            }
            for (uint32_t s = 0u; s < 4u; ++s) {
                if (!engram[s].active) continue;
                pc(engram[s].value_proj);
                for (uint32_t ci = 0u; ci < 4u; ++ci) pc(engram[s].key_projs[ci]);
            }
            if (dfly.loaded) {
                pc(dfly.eh_proj);
                for (auto& DL : dfly.layers) {
                    pc(DL.q_a_proj); pc(DL.q_b_proj); pc(DL.kv_a_proj); pc(DL.linear_gate); pc(DL.o_proj);
                    pc(DL.gate_proj); pc(DL.up_proj); pc(DL.down_proj);
                }
                pc(dfly.lc_gate_proj); pc(dfly.lc_up_proj); pc(dfly.lc_down_proj); pc(dfly.lc_out_proj);
            }
            cudaStreamSynchronize(e->stream);
        }

        /* Prewarm cuBLASLt MXFP8 autotuner once at load time (0.0 ms autotune in Cold Prefill TTFT!) */
        if (dense_kind == hy::HY41_DENSE_MXFP8 && !layers.empty()) {
            const uint32_t probe_ms[3] = {
                dp_prefill_ready ? (2048u / tp_ws) : 0u,
                2048u,
                (max_seq >= 4096u) ? 4096u : 0u
            };
            uint32_t max_n = 0u;
            auto consider_n = [&](const hy::Hy41DenseWeight& dw) { if (dw.valid() && dw.N > max_n) max_n = dw.N; };
            for (uint32_t li : {0u, 1u, 2u}) {
                if (li >= layers.size()) continue;
                const Layer& L = layers[li];
                consider_n(L.qkvl_dw); consider_n(L.q_b_dw); consider_n(L.o_proj_dw);
                consider_n(L.ix_q_dw); consider_n(L.ix_tok_k_dw);
                consider_n(L.l0_gu_dw); consider_n(L.l0_dn_dw); consider_n(L.router_dw);
                consider_n(L.lat_sh_gu_dw); consider_n(L.lat_dn_dw);
                consider_n(L.lat_up_dw); consider_n(L.sh_dn_dw);
                consider_n(L.w_uk_t_dw); consider_n(L.w_uv_unabs_dw);
                if (dp_prefill_ready) {
                    consider_n(L.dp_qkvl_dw); consider_n(L.dp_q_b_dw); consider_n(L.dp_o_proj_dw);
                    consider_n(L.dp_w_uk_t_dw); consider_n(L.dp_w_uv_unabs_dw);
                    consider_n(L.dp_l0_gu_dw); consider_n(L.dp_l0_dn_dw);
                    consider_n(L.dp_lat_sh_gu_dw); consider_n(L.dp_sh_dn_dw);
                }
            }
            for (uint32_t s = 0u; s < 4u; ++s) {
                if (engram[s].active) consider_n(engram[s].vk_dw);
            }
            const uint32_t max_pm = std::max(probe_ms[0], std::max(probe_ms[1], probe_ms[2]));
            if (max_n > 0u && max_pm > 0u) {
                const bool main_f32 = !use_bf16_act;
                const size_t tmp_bytes = static_cast<size_t>(max_pm) * max_n * (main_f32 ? sizeof(float) : sizeof(__nv_bfloat16));
                const size_t min_f32_b = static_cast<size_t>(max_pm) * 2048ULL * sizeof(float);
                const size_t alloc_b   = std::max(tmp_bytes, min_f32_b);
                void* d_tmp_out = nullptr;
                if (cudaMalloc(&d_tmp_out, alloc_b) == cudaSuccess && d_tmp_out != nullptr) {
                    for (uint32_t mp : probe_ms) {
                        if (mp == 0u) continue;
                        for (uint32_t li : {0u, 1u, 2u}) {
                            if (li >= layers.size()) continue;
                            const Layer& L = layers[li];
                            hy::hy41_prewarm_cublaslt_mxfp8_shape(mx_ws, L.qkvl_dw,       main_f32, mp, d_tmp_out, alloc_b, e->stream);
                            hy::hy41_prewarm_cublaslt_mxfp8_shape(mx_ws, L.q_b_dw,        false,    mp, d_tmp_out, alloc_b, e->stream);
                            if (main_f32) {
                                hy::hy41_prewarm_cublaslt_mxfp8_shape(mx_ws, L.q_b_dw,    true,     mp, d_tmp_out, alloc_b, e->stream);
                            }
                            hy::hy41_prewarm_cublaslt_mxfp8_shape(mx_ws, L.o_proj_dw,     main_f32, mp, d_tmp_out, alloc_b, e->stream);
                            hy::hy41_prewarm_cublaslt_mxfp8_shape(mx_ws, L.ix_q_dw,       true,     mp, d_tmp_out, alloc_b, e->stream);
                            hy::hy41_prewarm_cublaslt_mxfp8_shape(mx_ws, L.ix_tok_k_dw,   true,     mp, d_tmp_out, alloc_b, e->stream);
                            hy::hy41_prewarm_cublaslt_mxfp8_shape(mx_ws, L.router_dw,     true,     mp, d_tmp_out, alloc_b, e->stream);
                            hy::hy41_prewarm_cublaslt_mxfp8_shape(mx_ws, L.l0_gu_dw,      main_f32, mp, d_tmp_out, alloc_b, e->stream);
                            hy::hy41_prewarm_cublaslt_mxfp8_shape(mx_ws, L.l0_dn_dw,      main_f32, mp, d_tmp_out, alloc_b, e->stream);
                            hy::hy41_prewarm_cublaslt_mxfp8_shape(mx_ws, L.lat_sh_gu_dw,  main_f32, mp, d_tmp_out, alloc_b, e->stream);
                            hy::hy41_prewarm_cublaslt_mxfp8_shape(mx_ws, L.lat_dn_dw,     main_f32, mp, d_tmp_out, alloc_b, e->stream);
                            hy::hy41_prewarm_cublaslt_mxfp8_shape(mx_ws, L.lat_up_dw,     main_f32, mp, d_tmp_out, alloc_b, e->stream);
                            hy::hy41_prewarm_cublaslt_mxfp8_shape(mx_ws, L.sh_dn_dw,      main_f32, mp, d_tmp_out, alloc_b, e->stream);
                            hy::hy41_prewarm_cublaslt_mxfp8_shape(mx_ws, L.w_uk_t_dw,     false,    mp, d_tmp_out, alloc_b, e->stream);
                            hy::hy41_prewarm_cublaslt_mxfp8_shape(mx_ws, L.w_uv_unabs_dw, false,    mp, d_tmp_out, alloc_b, e->stream);
                            if (dp_prefill_ready && mp <= 2048u) {
                                hy::hy41_prewarm_cublaslt_mxfp8_shape(mx_ws, L.dp_qkvl_dw,       false, mp, d_tmp_out, alloc_b, e->stream);
                                hy::hy41_prewarm_cublaslt_mxfp8_shape(mx_ws, L.dp_q_b_dw,        false, mp, d_tmp_out, alloc_b, e->stream);
                                hy::hy41_prewarm_cublaslt_mxfp8_shape(mx_ws, L.dp_o_proj_dw,     false, mp, d_tmp_out, alloc_b, e->stream);
                                hy::hy41_prewarm_cublaslt_mxfp8_shape(mx_ws, L.dp_l0_gu_dw,      false, mp, d_tmp_out, alloc_b, e->stream);
                                hy::hy41_prewarm_cublaslt_mxfp8_shape(mx_ws, L.dp_l0_dn_dw,      false, mp, d_tmp_out, alloc_b, e->stream);
                                hy::hy41_prewarm_cublaslt_mxfp8_shape(mx_ws, L.dp_lat_sh_gu_dw,  false, mp, d_tmp_out, alloc_b, e->stream);
                                hy::hy41_prewarm_cublaslt_mxfp8_shape(mx_ws, L.dp_sh_dn_dw,      false, mp, d_tmp_out, alloc_b, e->stream);
                                hy::hy41_prewarm_cublaslt_mxfp8_shape(mx_ws, L.dp_w_uk_t_dw,     false, mp, d_tmp_out, alloc_b, e->stream);
                                hy::hy41_prewarm_cublaslt_mxfp8_shape(mx_ws, L.dp_w_uv_unabs_dw, false, mp, d_tmp_out, alloc_b, e->stream);
                            }
                        }
                        for (uint32_t s = 0u; s < 4u; ++s) {
                            if (engram[s].active) {
                                hy::hy41_prewarm_cublaslt_mxfp8_shape(mx_ws, engram[s].vk_dw, main_f32, mp, d_tmp_out, alloc_b, e->stream);
                            }
                        }
                    }
                    if (dp_prefill_ready && layers.size() > 2u) {
                        /* Prewarm SWA kv_n = 1536 (1024 + 512) & 2560 (2048 + 512) shapes too! */
                        for (uint32_t kvn : {1536u, 2560u}) {
                            if (static_cast<size_t>(kvn) * layers[2].dp_w_uv_unabs_dw.N * 2ULL <= alloc_b) {
                                hy::hy41_prewarm_cublaslt_mxfp8_shape(mx_ws, layers[2].dp_w_uk_t_dw,     false, kvn, d_tmp_out, alloc_b, e->stream);
                                hy::hy41_prewarm_cublaslt_mxfp8_shape(mx_ws, layers[2].dp_w_uv_unabs_dw, false, kvn, d_tmp_out, alloc_b, e->stream);
                            }
                        }
                    }
                    /* Wave 10E-V4: Prewarm DSA TC scratch + cublasLt BF16 strided-batched heuristics (0ms cold TTFT penalty!) */
                    if (use_bf16_act && !layers.empty()) {
                        ensure_dsa_tc_scratch();
                        if (d_dsa_w_bf16 && d_dsa_tc_tmp) {
                            const size_t tc_tmp_b = 32ULL * static_cast<size_t>(kDsaTcChunkM) * 768ULL * sizeof(__nv_bfloat16);
                            const Layer& dsaL = !dsa_layer_ids.empty() ? layers[dsa_layer_ids[0]] : layers[0];
                            uint32_t h_list[2] = {dsaL.h_loc, dp_prefill_ready ? dsaL.h_full : 0u};
                            for (uint32_t hi = 0u; hi < 2u; ++hi) {
                                const uint32_t hh = h_list[hi];
                                if (hh == 0u || hh > 32u || (hi == 1u && hh == h_list[0])) continue;
                                for (uint32_t mp : {256u, 512u, 1024u, 2048u}) {
                                    const size_t q_abs_b = static_cast<size_t>(hh) * mp * hy::kKvLoraRank * sizeof(__nv_bfloat16);
                                    const size_t v_out_b = static_cast<size_t>(hh) * mp * hy::kVHeadDim   * sizeof(__nv_bfloat16);
                                    if (q_abs_b <= alloc_b && v_out_b <= tc_tmp_b) {
                                        (void)hy::hy41_run_cublaslt_bf16_strided_batched(
                                            mx_ws,
                                            d_dsa_w_bf16, static_cast<int64_t>(hy::kKvLoraRank) * hy::kQkNopeDim,
                                            d_dsa_tc_tmp, static_cast<int64_t>(mp) * hy::kQkNopeDim,
                                            reinterpret_cast<__nv_bfloat16*>(d_tmp_out), static_cast<int64_t>(mp) * hy::kKvLoraRank,
                                            mp, hy::kKvLoraRank, hy::kQkNopeDim, hh, e->stream);
                                        (void)hy::hy41_run_cublaslt_bf16_strided_batched(
                                            mx_ws,
                                            d_dsa_w_bf16, static_cast<int64_t>(hy::kVHeadDim) * hy::kKvLoraRank,
                                            reinterpret_cast<const __nv_bfloat16*>(d_tmp_out), static_cast<int64_t>(mp) * hy::kKvLoraRank,
                                            d_dsa_tc_tmp, static_cast<int64_t>(mp) * hy::kVHeadDim,
                                            mp, hy::kVHeadDim, hy::kKvLoraRank, hh, e->stream);
                                    }
                                }
                            }
                        }
                    }
                    cudaStreamSynchronize(e->stream);
                    cudaFree(d_tmp_out);
                }
            }
        }
#endif
        if (use_hy41_graphs && !reserve_exl3_graph_scratch()) {
            (void)cudaGetLastError();
            use_hy41_graphs = false;
            fprintf(stderr, "[Hy41] EXL3 graph scratch unavailable, using eager steps\n");
        }
        ensure_hy41_cert_head(e);
        loaded = true;
        return true;
    }

    /* -------- Wave 10E-V2 Sequence-Parallel DP-Prefill Weight Gather & Scratch -------- */
    static bool roce_allgather_chunked(
        be_engine* e, const void* d_in_local, void* d_out_full,
        size_t local_bytes, uint32_t ws, uint8_t* d_chunk_tmp, size_t chunk_cap)
    {
        if (local_bytes == 0ULL) return true;
        auto dispatch_ag = [&](const void* src_p, void* dst_p, size_t nbytes, const char* tag) -> bool {
            if (bloodengine::spark::hy41_rt::hy41_roce_relayfree_enabled() &&
                (nbytes & 1ULL) == 0ULL && nbytes <= (16ULL << 20)) {
                if (ws == 4u) {
                    return check_roce_rc(e, be_roce_allgather_bf16_relayfree_4(e->roce, src_p, dst_p, nbytes >> 1u, e->stream), tag);
                }
                if (ws == 3u) {
                    return check_roce_rc(e, be_roce_allgather_bf16_triangle_3(e->roce, src_p, dst_p, nbytes >> 1u, e->stream), tag);
                }
            }
            return check_roce_rc(e, be_roce_allgather_fp8(e->roce, src_p, dst_p, nbytes, e->stream), tag);
        };
        if (local_bytes <= chunk_cap) {
            return dispatch_ag(d_in_local, d_out_full, local_bytes, "hy41_dp_ag");
        }
        const uint8_t* src = static_cast<const uint8_t*>(d_in_local);
        uint8_t*       dst = static_cast<uint8_t*>(d_out_full);
        for (size_t off = 0ULL; off < local_bytes; off += chunk_cap) {
            const size_t ck = std::min(chunk_cap, local_bytes - off);
            if (!dispatch_ag(src + off, d_chunk_tmp, ck, "hy41_dp_ag_ck")) {
                return false;
            }
            for (uint32_t r = 0u; r < ws; ++r) {
                cudaMemcpyAsync(dst + static_cast<size_t>(r) * local_bytes + off,
                                d_chunk_tmp + static_cast<size_t>(r) * ck,
                                ck, cudaMemcpyDeviceToDevice, e->stream);
            }
            cudaStreamSynchronize(e->stream);
        }
        return true;
    }

    void free_dp_prefill_weights() {
        auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        for (auto& L : layers) {
            L.dp_qkvl_dw.free_gpu();
            L.dp_q_b_dw.free_gpu();
            L.dp_o_proj_dw.free_gpu();
            L.dp_w_uk_t_dw.free_gpu();
            L.dp_w_uv_unabs_dw.free_gpu();
            L.dp_l0_gu_dw.free_gpu();
            L.dp_l0_dn_dw.free_gpu();
            L.dp_lat_sh_gu_dw.free_gpu();
            L.dp_sh_dn_dw.free_gpu();
            freep(L.dp_w_uk_fp8); freep(L.dp_w_uk_sc);
            freep(L.dp_w_uv_fp8); freep(L.dp_w_uv_sc);
            freep(L.dp_sinks);
        }
        dp_prefill_ready = false;
    }

    void free_dp_prefill_scratch() {
        auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        freep(d_dp_ids_loc); freep(d_dp_eng_mask);
        freep(d_dp_qkvl); freep(d_dp_attn_out);
        freep(d_dp_work0); freep(d_dp_work1); freep(d_dp_q_pe);
        freep(d_dp_ckv_loc); freep(d_dp_kpe_loc); freep(d_dp_ix_ktok_loc);
        freep(d_dp_pack_loc); freep(d_dp_pack_all);
        freep(d_dp_lat_loc); freep(d_dp_lat_all);
        freep(d_dp_route_ids_loc); freep(d_dp_route_w_loc);
        freep(d_dp_swa_ckv); freep(d_dp_swa_kpe); freep(d_dp_swa_q);
        freep(d_dp_swa_knope); freep(d_dp_swa_v);
        dp_m_loc_cap = dp_m_pad_cap = dp_swa_kv_cap = dp_swa_q_cap = 0u;
    }

    bool ensure_dp_prefill_scratch(uint32_t M_pad, uint32_t M_loc, uint32_t swa_q_rows, uint32_t swa_kv_rows) {
        namespace hy = bloodengine::spark::hy41;
        const uint32_t ml_need = (M_loc + 15u) & ~15u;
        const uint32_t mp_need = (M_pad + 15u) & ~15u;
        const uint32_t sq_need = (swa_q_rows + 31u) & ~31u;
        const uint32_t sk_need = (swa_kv_rows + 31u) & ~31u;
        if (ml_need <= dp_m_loc_cap && mp_need <= dp_m_pad_cap &&
            sq_need <= dp_swa_q_cap && sk_need <= dp_swa_kv_cap && d_dp_qkvl != nullptr) {
            return true;
        }
        free_dp_prefill_scratch();
        const uint32_t max_h_full = 64u;
        const uint32_t qkvl_full  = 1600u + max_h_full * hy::kVHeadDim;
        const uint32_t work0_w    = std::max<uint32_t>(std::max<uint32_t>(32u * 512u, 2u * dense_inter),
                                                       latent_dim + 2u * shared_inter);
        const uint32_t work1_w    = std::max<uint32_t>(std::max<uint32_t>(32u * 512u, dense_inter), hidden_size);
        const bool ok =
            cudaMalloc(&d_dp_ids_loc,       static_cast<size_t>(ml_need) * sizeof(int32_t)) == cudaSuccess &&
            cudaMalloc(&d_dp_eng_mask,      static_cast<size_t>(ml_need)) == cudaSuccess &&
            cudaMalloc(&d_dp_qkvl,          static_cast<size_t>(ml_need) * qkvl_full * sizeof(__nv_bfloat16)) == cudaSuccess &&
            cudaMalloc(&d_dp_attn_out,      static_cast<size_t>(ml_need) * max_h_full * hy::kVHeadDim * sizeof(__nv_bfloat16)) == cudaSuccess &&
            cudaMalloc(&d_dp_work0,         static_cast<size_t>(ml_need) * work0_w * sizeof(__nv_bfloat16)) == cudaSuccess &&
            cudaMalloc(&d_dp_work1,         static_cast<size_t>(ml_need) * work1_w * sizeof(__nv_bfloat16)) == cudaSuccess &&
            cudaMalloc(&d_dp_q_pe,          static_cast<size_t>(ml_need) * 32ULL * hy::kQkRopeDim * sizeof(__nv_bfloat16)) == cudaSuccess &&
            cudaMalloc(&d_dp_ckv_loc,       static_cast<size_t>(ml_need) * hy::kKvLoraRank * sizeof(__nv_bfloat16)) == cudaSuccess &&
            cudaMalloc(&d_dp_kpe_loc,       static_cast<size_t>(ml_need) * hy::kQkRopeDim * sizeof(__nv_bfloat16)) == cudaSuccess &&
            cudaMalloc(&d_dp_ix_ktok_loc,   static_cast<size_t>(ml_need) * hy::kIdxHeadDim * sizeof(float)) == cudaSuccess &&
            cudaMalloc(&d_dp_pack_loc,      static_cast<size_t>(ml_need) * hy::kHy41DpDsaPackBytes) == cudaSuccess &&
            cudaMalloc(&d_dp_pack_all,      static_cast<size_t>(mp_need) * hy::kHy41DpDsaPackBytes) == cudaSuccess &&
            cudaMalloc(&d_dp_lat_loc,       static_cast<size_t>(ml_need) * latent_dim * sizeof(__nv_bfloat16)) == cudaSuccess &&
            cudaMalloc(&d_dp_lat_all,       static_cast<size_t>(mp_need) * latent_dim * sizeof(__nv_bfloat16)) == cudaSuccess &&
            cudaMalloc(&d_dp_route_ids_loc, static_cast<size_t>(ml_need) * top_k * sizeof(int32_t)) == cudaSuccess &&
            cudaMalloc(&d_dp_route_w_loc,   static_cast<size_t>(ml_need) * top_k * sizeof(float)) == cudaSuccess &&
            cudaMalloc(&d_dp_swa_ckv,       static_cast<size_t>(sk_need) * hy::kKvLoraRank * sizeof(__nv_bfloat16)) == cudaSuccess &&
            cudaMalloc(&d_dp_swa_kpe,       static_cast<size_t>(sk_need) * hy::kQkRopeDim * sizeof(__nv_bfloat16)) == cudaSuccess &&
            cudaMalloc(&d_dp_swa_q,         static_cast<size_t>(sq_need) * max_h_full * hy::kQkHeadDim * sizeof(__nv_bfloat16)) == cudaSuccess &&
            cudaMalloc(&d_dp_swa_knope,     static_cast<size_t>(sk_need) * max_h_full * hy::kQkNopeDim * sizeof(__nv_bfloat16)) == cudaSuccess &&
            cudaMalloc(&d_dp_swa_v,         static_cast<size_t>(sk_need) * max_h_full * hy::kVHeadDim * sizeof(__nv_bfloat16)) == cudaSuccess;
        if (!ok) {
            free_dp_prefill_scratch();
            return false;
        }
        dp_m_loc_cap  = ml_need;
        dp_m_pad_cap  = mp_need;
        dp_swa_q_cap  = sq_need;
        dp_swa_kv_cap = sk_need;
        return true;
    }

    void build_dp_prefill_weights(be_engine* e, uint64_t& tot_bytes) {
        namespace hy = bloodengine::spark::hy41;
        dp_prefill_ready = false;
        if (!e || !e->roce || tp_ws < 2u || tp_ws > 4u || !use_bf16_act) return;

        /* Verify EVERY rank has >= 14 GiB free UMA before committing ~6.2 GiB of DP-Prefill weights */
        const uint32_t my_avail_mib = static_cast<uint32_t>(std::max(0.0, parse_meminfo_avail_gib() * 1024.0));
        uint32_t min_avail_mib = my_avail_mib;
        {
            uint64_t *d_l = nullptr, *d_a = nullptr;
            if (cudaMalloc(&d_l, sizeof(uint64_t)) == cudaSuccess &&
                cudaMalloc(&d_a, 4ULL * sizeof(uint64_t)) == cudaSuccess) {
                const uint64_t w = static_cast<uint64_t>(my_avail_mib);
                cudaMemcpyAsync(d_l, &w, sizeof(uint64_t), cudaMemcpyHostToDevice, e->stream);
                if (be_roce_allgather_u64_ring(e->roce, d_l, d_a, 1u, e->stream) == BE_OK) {
                    uint64_t h_a[4]{};
                    cudaMemcpyAsync(h_a, d_a, static_cast<size_t>(tp_ws) * sizeof(uint64_t), cudaMemcpyDeviceToHost, e->stream);
                    cudaStreamSynchronize(e->stream);
                    for (uint32_t r = 0u; r < tp_ws; ++r) min_avail_mib = std::min(min_avail_mib, static_cast<uint32_t>(h_a[r]));
                }
            }
            if (d_l) cudaFree(d_l);
            if (d_a) cudaFree(d_a);
        }
        if (static_cast<double>(min_avail_mib) / 1024.0 < 14.0) {
            if (tp_rank == 0u) {
                fprintf(stderr, "[Hy41] DP-Prefill skipped (min_avail=%.1f GiB < 14.0 GiB); using TP-Prefill.\n",
                        static_cast<double>(min_avail_mib) / 1024.0);
            }
            return;
        }

        const size_t chunk_cap = 8ULL * 1024ULL * 1024ULL;
        const size_t max_tmp_b = std::max<size_t>(
            std::max<size_t>(static_cast<size_t>(tp_ws) * chunk_cap,
                             static_cast<size_t>(hidden_size) * 64ULL * hy::kVHeadDim),
            static_cast<size_t>(2u * dense_inter) * hidden_size);
        uint8_t* d_ag_ck  = nullptr;
        uint8_t* d_tmp_w  = nullptr;
        uint8_t* d_tmp_sc = nullptr;
        if (cudaMalloc(&d_ag_ck, static_cast<size_t>(tp_ws) * chunk_cap) != cudaSuccess ||
            cudaMalloc(&d_tmp_w, max_tmp_b) != cudaSuccess ||
            cudaMalloc(&d_tmp_sc, max_tmp_b / 16ULL) != cudaSuccess) {
            if (d_ag_ck)  cudaFree(d_ag_ck);
            if (d_tmp_w)  cudaFree(d_tmp_w);
            if (d_tmp_sc) cudaFree(d_tmp_sc);
            return;
        }

        uint64_t dp_bytes = 0ULL;
        auto alloc_mx = [&](uint32_t N, uint32_t K, hy::Hy41DenseWeight& out) -> bool {
            out = hy::Hy41DenseWeight{};
            const uint32_t n_pad  = (N + 127u) & ~127u;
            const uint32_t k_blk  = K >> 5u;
            const uint32_t kb_pad = (k_blk + 3u) & ~3u;
            const size_t wb = static_cast<size_t>(N) * K;
            const size_t rb = static_cast<size_t>(N) * k_blk;
            const size_t sb = static_cast<size_t>(n_pad) * kb_pad;
            if (cudaMalloc(&out.w_fp8, wb) != cudaSuccess ||
                cudaMalloc(&out.sc_raw, rb) != cudaSuccess ||
                cudaMalloc(&out.sc_swz, sb) != cudaSuccess) {
                out.free_gpu();
                return false;
            }
            out.kind = hy::HY41_DENSE_MXFP8;
            out.N = N; out.K = K; out.N_pad = n_pad; out.K_blk = k_blk; out.K_blk_pad = kb_pad;
            dp_bytes += wb + rb + sb;
            return true;
        };
        auto swz_mx = [&](hy::Hy41DenseWeight& dw) {
            const size_t tot = static_cast<size_t>(dw.N_pad) * dw.K_blk_pad;
            hy::k_hy41_swz_sc_raw_to_128x4<<<static_cast<unsigned>((tot + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                dw.sc_raw, dw.sc_swz, dw.N, dw.N_pad, dw.K_blk, dw.K_blk_pad);
        };
        auto gather_row_mx = [&](const hy::Hy41DenseWeight& src, hy::Hy41DenseWeight& dst) -> bool {
            const uint32_t N_full = src.N * tp_ws;
            if (!alloc_mx(N_full, src.K, dst)) return false;
            if (!roce_allgather_chunked(e, src.w_fp8,  dst.w_fp8,  static_cast<size_t>(src.N) * src.K,     tp_ws, d_ag_ck, chunk_cap)) return false;
            if (!roce_allgather_chunked(e, src.sc_raw, dst.sc_raw, static_cast<size_t>(src.N) * src.K_blk, tp_ws, d_ag_ck, chunk_cap)) return false;
            swz_mx(dst);
            return true;
        };
        auto gather_col_mx = [&](const hy::Hy41DenseWeight& src, hy::Hy41DenseWeight& dst) -> bool {
            const uint32_t K_full = src.K * tp_ws;
            if (!alloc_mx(src.N, K_full, dst)) return false;
            const size_t loc_wb = static_cast<size_t>(src.N) * src.K;
            const size_t loc_sb = static_cast<size_t>(src.N) * src.K_blk;
            if (!roce_allgather_chunked(e, src.w_fp8,  d_tmp_w,  loc_wb, tp_ws, d_ag_ck, chunk_cap)) return false;
            if (!roce_allgather_chunked(e, src.sc_raw, d_tmp_sc, loc_sb, tp_ws, d_ag_ck, chunk_cap)) return false;
            const size_t tot_w = static_cast<size_t>(src.N) * K_full;
            const size_t tot_s = static_cast<size_t>(src.N) * dst.K_blk;
            hy::k_hy41_kconcat_u8<<<static_cast<unsigned>((tot_w + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                d_tmp_w, dst.w_fp8, tp_ws, src.N, src.K);
            hy::k_hy41_kconcat_u8<<<static_cast<unsigned>((tot_s + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                d_tmp_sc, dst.sc_raw, tp_ws, src.N, src.K_blk);
            swz_mx(dst);
            return true;
        };

        bool ok = true;
        for (uint32_t li = 0u; li < layers.size() && ok; ++li) {
            Layer& L = layers[li];
            const uint32_t D = hidden_size;
            const uint32_t D_blk = D >> 5u;

            /* 1. dp_qkvl_dw: [0..1599] replicated (q_a + kv_a), [1600..] row-sharded (linear_gate) */
            {
                const uint32_t gate_loc  = L.h_loc  * hy::kVHeadDim;
                const uint32_t gate_full = L.h_full * hy::kVHeadDim;
                if (!alloc_mx(1600u + gate_full, D, L.dp_qkvl_dw)) { ok = false; break; }
                cudaMemcpyAsync(L.dp_qkvl_dw.w_fp8,  L.qkvl_dw.w_fp8,  1600ULL * D,     cudaMemcpyDeviceToDevice, e->stream);
                cudaMemcpyAsync(L.dp_qkvl_dw.sc_raw, L.qkvl_dw.sc_raw, 1600ULL * D_blk, cudaMemcpyDeviceToDevice, e->stream);
                ok = roce_allgather_chunked(e, L.qkvl_dw.w_fp8 + 1600ULL * D, L.dp_qkvl_dw.w_fp8 + 1600ULL * D,
                                            static_cast<size_t>(gate_loc) * D, tp_ws, d_ag_ck, chunk_cap) &&
                     roce_allgather_chunked(e, L.qkvl_dw.sc_raw + 1600ULL * D_blk, L.dp_qkvl_dw.sc_raw + 1600ULL * D_blk,
                                            static_cast<size_t>(gate_loc) * D_blk, tp_ws, d_ag_ck, chunk_cap);
                if (ok) swz_mx(L.dp_qkvl_dw);
            }
            /* 2. dp_q_b_dw (row-sharded) & dp_o_proj_dw (col-sharded) */
            if (ok) ok = gather_row_mx(L.q_b_dw,    L.dp_q_b_dw);
            if (ok) ok = gather_col_mx(L.o_proj_dw, L.dp_o_proj_dw);

            /* 3. dp_sinks [H_full] */
            if (ok && L.d_sinks != nullptr) {
                if (cudaMalloc(&L.dp_sinks, static_cast<size_t>(L.h_full) * sizeof(float)) != cudaSuccess) {
                    ok = false;
                } else {
                    dp_bytes += static_cast<size_t>(L.h_full) * sizeof(float);
                    ok = roce_allgather_chunked(e, L.d_sinks, L.dp_sinks,
                                                static_cast<size_t>(L.h_loc) * sizeof(float), tp_ws, d_ag_ck, chunk_cap);
                }
            }

            /* 4. SWA unabsorbed MXFP8 (w_uk_t + w_uv_unabs) OR DSA absorbed FP8-g32 (w_uk + w_uv) */
            if (ok && !L.is_dsa) {
                ok = L.w_uk_t_dw.valid() && L.w_uv_unabs_dw.valid() &&
                     gather_row_mx(L.w_uk_t_dw,     L.dp_w_uk_t_dw) &&
                     gather_row_mx(L.w_uv_unabs_dw, L.dp_w_uv_unabs_dw);
            } else if (ok && L.is_dsa) {
                const size_t uk_wb = static_cast<size_t>(L.h_loc) * hy::kKvLoraRank * hy::kQkNopeDim;
                const size_t uk_sb = static_cast<size_t>(L.h_loc) * hy::kKvLoraRank * 6ULL * sizeof(__nv_bfloat16);
                const size_t uv_wb = static_cast<size_t>(L.h_loc) * hy::kVHeadDim * hy::kKvLoraRank;
                const size_t uv_sb = static_cast<size_t>(L.h_loc) * hy::kVHeadDim * 16ULL * sizeof(__nv_bfloat16);
                if (cudaMalloc(&L.dp_w_uk_fp8, uk_wb * tp_ws) != cudaSuccess ||
                    cudaMalloc(&L.dp_w_uk_sc,  uk_sb * tp_ws) != cudaSuccess ||
                    cudaMalloc(&L.dp_w_uv_fp8, uv_wb * tp_ws) != cudaSuccess ||
                    cudaMalloc(&L.dp_w_uv_sc,  uv_sb * tp_ws) != cudaSuccess) {
                    ok = false;
                } else {
                    dp_bytes += (uk_wb + uk_sb + uv_wb + uv_sb) * tp_ws;
                    ok = roce_allgather_chunked(e, L.d_w_uk_fp8, L.dp_w_uk_fp8, uk_wb, tp_ws, d_ag_ck, chunk_cap) &&
                         roce_allgather_chunked(e, L.d_w_uk_sc,  L.dp_w_uk_sc,  uk_sb, tp_ws, d_ag_ck, chunk_cap) &&
                         roce_allgather_chunked(e, L.d_w_uv_fp8, L.dp_w_uv_fp8, uv_wb, tp_ws, d_ag_ck, chunk_cap) &&
                         roce_allgather_chunked(e, L.d_w_uv_sc,  L.dp_w_uv_sc,  uv_sb, tp_ws, d_ag_ck, chunk_cap);
                }
            }

            /* 5. FFN: L0 Dense (deinterleave gate/up + col-concat down) OR L1..41 Shared Expert (lat_dn + deinterleave sh_gu + col-concat sh_dn) */
            if (ok && !L.is_moe) {
                const uint32_t iloc  = L.dense_inter_loc;
                const uint32_t ifull = iloc * tp_ws;
                if (!alloc_mx(2u * ifull, D, L.dp_l0_gu_dw)) {
                    ok = false;
                } else {
                    const size_t loc_wb = static_cast<size_t>(2u * iloc) * D;
                    const size_t loc_sb = static_cast<size_t>(2u * iloc) * D_blk;
                    ok = roce_allgather_chunked(e, L.l0_gu_dw.w_fp8,  d_tmp_w,  loc_wb, tp_ws, d_ag_ck, chunk_cap) &&
                         roce_allgather_chunked(e, L.l0_gu_dw.sc_raw, d_tmp_sc, loc_sb, tp_ws, d_ag_ck, chunk_cap);
                    if (ok) {
                        const size_t tot_w = static_cast<size_t>(2u * ifull) * D;
                        const size_t tot_s = static_cast<size_t>(2u * ifull) * D_blk;
                        hy::k_hy41_deinterleave_gu_u8<<<static_cast<unsigned>((tot_w + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                            d_tmp_w, L.dp_l0_gu_dw.w_fp8, tp_ws, iloc, D);
                        hy::k_hy41_deinterleave_gu_u8<<<static_cast<unsigned>((tot_s + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                            d_tmp_sc, L.dp_l0_gu_dw.sc_raw, tp_ws, iloc, D_blk);
                        swz_mx(L.dp_l0_gu_dw);
                        ok = gather_col_mx(L.l0_dn_dw, L.dp_l0_dn_dw);
                    }
                }
            } else if (ok && L.is_moe) {
                const uint32_t sloc  = L.sh_inter_loc;
                const uint32_t sfull = sloc * tp_ws;
                if (!alloc_mx(latent_dim + 2u * sfull, D, L.dp_lat_sh_gu_dw)) {
                    ok = false;
                } else {
                    const size_t lat_wb = static_cast<size_t>(latent_dim) * D;
                    const size_t lat_sb = static_cast<size_t>(latent_dim) * D_blk;
                    cudaMemcpyAsync(L.dp_lat_sh_gu_dw.w_fp8,  L.lat_sh_gu_dw.w_fp8,  lat_wb, cudaMemcpyDeviceToDevice, e->stream);
                    cudaMemcpyAsync(L.dp_lat_sh_gu_dw.sc_raw, L.lat_sh_gu_dw.sc_raw, lat_sb, cudaMemcpyDeviceToDevice, e->stream);
                    const size_t loc_wb = static_cast<size_t>(2u * sloc) * D;
                    const size_t loc_sb = static_cast<size_t>(2u * sloc) * D_blk;
                    ok = roce_allgather_chunked(e, L.lat_sh_gu_dw.w_fp8 + lat_wb,  d_tmp_w,  loc_wb, tp_ws, d_ag_ck, chunk_cap) &&
                         roce_allgather_chunked(e, L.lat_sh_gu_dw.sc_raw + lat_sb, d_tmp_sc, loc_sb, tp_ws, d_ag_ck, chunk_cap);
                    if (ok) {
                        const size_t tot_w = static_cast<size_t>(2u * sfull) * D;
                        const size_t tot_s = static_cast<size_t>(2u * sfull) * D_blk;
                        hy::k_hy41_deinterleave_gu_u8<<<static_cast<unsigned>((tot_w + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                            d_tmp_w, L.dp_lat_sh_gu_dw.w_fp8 + lat_wb, tp_ws, sloc, D);
                        hy::k_hy41_deinterleave_gu_u8<<<static_cast<unsigned>((tot_s + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                            d_tmp_sc, L.dp_lat_sh_gu_dw.sc_raw + lat_sb, tp_ws, sloc, D_blk);
                        swz_mx(L.dp_lat_sh_gu_dw);
                        ok = gather_col_mx(L.sh_dn_dw, L.dp_sh_dn_dw);
                    }
                }
            }
        }

        cudaStreamSynchronize(e->stream);
        cudaFree(d_ag_ck);
        cudaFree(d_tmp_w);
        cudaFree(d_tmp_sc);

        if (!ok) {
            free_dp_prefill_weights();
            if (tp_rank == 0u) fprintf(stderr, "[Hy41] Warning: DP-Prefill weight gather failed; falling back to TP-Prefill.\n");
            return;
        }
        tot_bytes += dp_bytes;
        dp_prefill_ready = true;
        /* Pre-allocate DP-Prefill scratch up to min(max_seq, 4096) so cold PF2048 & PF4096 have 0ms lazy allocation! */
        const uint32_t pre_dp_m = std::min<uint32_t>(std::max<uint32_t>(max_seq, 2048u), 4096u);
        const uint32_t pre_ml   = (pre_dp_m + tp_ws - 1u) / tp_ws;
        (void)ensure_dp_prefill_scratch(pre_ml * tp_ws, pre_ml, std::min<uint32_t>(pre_ml, 2048u),
                                        std::min<uint32_t>(pre_ml, 2048u) + hy::kSlidingWindow);
        if (pre_dp_m > hy::kIdxTopK) ensure_dsa_scratch(pre_ml, pre_dp_m >> 2u);
        if (tp_rank == 0u) {
            fprintf(stderr, "[Hy41] Wave 10E-V2 Sequence-Parallel DP-Prefill READY (TP=%u, +%.2f GiB full-dense MXFP8 gathered over RoCEv2).\n",
                    tp_ws, static_cast<double>(dp_bytes) / (1024.0 * 1024.0 * 1024.0));
        }
    }

    /* -------- Wave 10E-V2 Sequence-Parallel DP-Prefill Executor (M >= 256, TP >= 2!) -------- */
    bool execute_dp_prefill_bf16(
        be_engine* e,
        const int32_t* d_ids,
        uint32_t M,
        uint32_t eff_pos,
        bool compute_logits,
        bool* eng_async_inflight)
    {
        namespace hy = bloodengine::spark::hy41;
        const uint32_t D          = hidden_size;
        const uint32_t M_loc      = (M + tp_ws - 1u) / tp_ws;
        const uint32_t M_pad      = M_loc * tp_ws;
        const uint32_t m_beg      = tp_rank * M_loc;
        const uint32_t valid_loc  = (M > m_beg) ? std::min<uint32_t>(M_loc, M - m_beg) : 0u;
        const uint32_t last_rk    = (M - 1u) / M_loc;
        const uint32_t last_in_rk = (M - 1u) - last_rk * M_loc;
        const uint32_t swa_step   = std::min<uint32_t>(M_loc, 2048u);

        if (!ensure_dp_prefill_scratch(M_pad, M_loc, swa_step, swa_step + hy::kSlidingWindow)) return false;
        if (M_pad > scratch_m_cap && !ensure_scratch(M_pad)) return false;
        if (!nvfp4_sc.ensure(M_pad, moe_inter / tp_ws)) return false;

        auto mark = [&](be_engine::ProfBucket b) { e->prof_mark(b); };
        const bool use_qmma_sm = (M <= 16u) && hy::hy41_mxfp8_qmma_enabled() && mx_ws.d_sm_act_fp8 && mx_ws.d_sm_act_sc;
        auto run_mx_bf16 = [&](const hy::Hy41DenseWeight& dw, const __nv_bfloat16* x, __nv_bfloat16* y,
                               uint32_t rows, bool act_q = false) {
            const bool ok = hy::launch_hy41_mxfp8_linear_bf16_io<__nv_bfloat16>(x, dw, y, rows, mx_ws, e->stream, act_q);
            if (ok) e->cur_launches += (((rows > 16u) || use_qmma_sm) && !act_q) ? 2u : 1u;
            return ok;
        };
        auto run_mx_f32 = [&](const hy::Hy41DenseWeight& dw, const __nv_bfloat16* x, float* y,
                              uint32_t rows, bool act_q = false) {
            const bool ok = hy::launch_hy41_mxfp8_linear_bf16_io<float>(x, dw, y, rows, mx_ws, e->stream, act_q);
            if (ok) e->cur_launches += (((rows > 16u) || use_qmma_sm) && !act_q) ? 2u : 1u;
            return ok;
        };
        auto run_ix_w_bf16 = [&](const BeMatrix& mat, const __nv_bfloat16* x, float* y, uint32_t rows) {
            const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(mat.d_w);
            hy::k_hy41_bf16_gemm_small_m_bf16_to_f32<8><<<dim3((mat.N + 3u) / 4u, (rows + 7u) / 8u), 128, 0, e->stream>>>(
                x, wb, y, rows, mat.N, mat.K);
            e->cur_launches++;
        };

        /* 1. Slice rank's [M_loc] token IDs & embed directly into 4-stream BF16 d_H [M_loc, 4, D] */
        mark(be_engine::PB_EMBED);
        hy::k_hy41_dp_slice_ids<<<(M_loc + 255u) / 256u, 256, 0, e->stream>>>(d_ids, d_dp_ids_loc, M, m_beg, M_loc);
        hy::k_hy41_embed_init_4stream_bf16<<<dim3(((D >> 3u) + 255u) / 256u, M_loc), 256, 0, e->stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(e->embed_tokens.d_w), d_dp_ids_loc, d_H, M_loc, D, vocab_size);
        e->cur_launches += 2u;

        if (any_engram_active) {
            if (valid_loc > 0u) {
                cudaMemcpyAsync(d_dp_eng_mask, d_eng_mask + m_beg, valid_loc, cudaMemcpyDeviceToDevice, e->stream);
            }
            if (valid_loc < M_loc) {
                cudaMemsetAsync(d_dp_eng_mask + valid_loc, 0, M_loc - valid_loc, e->stream);
            }
        }

        __nv_bfloat16* const d_xnorm_b  = reinterpret_cast<__nv_bfloat16*>(d_xnorm);
        __nv_bfloat16* const d_branch_b = reinterpret_cast<__nv_bfloat16*>(d_branch);
        __nv_bfloat16* const d_q_a_b    = reinterpret_cast<__nv_bfloat16*>(d_q_a);
        const uint32_t ml_pad = (M_loc + 15u) & ~15u;
        __nv_bfloat16* const d_eng_norm_b = reinterpret_cast<__nv_bfloat16*>(d_work_a);
        __nv_bfloat16* const d_eng_val_b  = d_eng_norm_b + static_cast<size_t>(ml_pad) * hy::kEngramDim;
        __nv_bfloat16* const d_eng_keys_b = d_eng_val_b  + static_cast<size_t>(ml_pad) * D;
        __nv_bfloat16* const d_eng_vk_b   = reinterpret_cast<__nv_bfloat16*>(d_work_b);

        float* cur_post  = d_post_a;
        float* next_post = d_post_b;
        bool has_pending_post = false;

        auto run_ihc_dp = [&](bool do_post, const __nv_bfloat16* fn_bf16,
                              const float* base, const float* scale, const __nv_bfloat16* norm_w_b,
                              float* dst_post) {
            if (do_post) {
                e->cur_launches += hy::launch_hy41_ihc_fast_bf16<true, 8u, __nv_bfloat16>(
                    d_H, d_branch_b, cur_post, fn_bf16, base, scale, norm_w_b,
                    d_xnorm_b, dst_post, d_ihc_partial, d_ihc_done, M_loc, D, rms_eps, hy::kHcEps, e->stream);
            } else {
                e->cur_launches += hy::launch_hy41_ihc_fast_bf16<false, 8u, __nv_bfloat16>(
                    d_H, nullptr, nullptr, fn_bf16, base, scale, norm_w_b,
                    d_xnorm_b, dst_post, d_ihc_partial, d_ihc_done, M_loc, D, rms_eps, hy::kHcEps, e->stream);
            }
        };

        for (uint32_t li = 0u; li < num_layers; ++li) {
            const Layer& L = layers[li];

            /* ---- 2A. Optional Engram on M_loc ONLY (2x faster!) + Super-iHC Pre-Attn ---- */
            const bool run_eng = (L.engram_slot >= 0) && engram[L.engram_slot].active;
            if (run_eng) {
                mark(be_engine::PB_NORM_HC);
                if (has_pending_post) {
                    hy::k_hy41_ihc_post_expand_bf16<<<dim3(((D >> 3u) + 255u) / 256u, M_loc), 256, 0, e->stream>>>(
                        d_H, d_branch_b, cur_post, d_H, M_loc, D);
                    e->cur_launches++;
                    has_pending_post = false;
                }
                mark(be_engine::PB_ENGRAM_PLE);
                const uint32_t eslot = static_cast<uint32_t>(L.engram_slot);
                EngramSlot& ES = engram[eslot];
                if (ES.reader.d_vram != nullptr) {
                    if (valid_loc > 0u) {
                        cudaMemcpyAsync(d_eng_rows, h_eng_rows[eslot].data() + static_cast<size_t>(m_beg) * hy::kEngramHeads,
                                        static_cast<size_t>(valid_loc) * hy::kEngramHeads * sizeof(uint32_t),
                                        cudaMemcpyHostToDevice, e->stream);
                        hy::launch_hy41_engram_vram_gather_norm_bf16(
                            ES.reader.d_vram, d_eng_rows, ES.d_head_norms, d_eng_norm_b, valid_loc, ES.reader.total_rows, e->stream);
                        e->cur_launches++;
                    }
                } else if (eng_owner[eslot] >= 0) {
                    if (eng_owner[eslot] == static_cast<int>(tp_rank)) {
                        uint8_t eb = eng_cur_buf[eslot];
                        if (eng_slot_ram[eslot]) {
                            eb = static_cast<uint8_t>(eng_cur_buf[eslot] ^ 1u);
                            eng_staging_use[eslot][eb].wait();
                            eng_cur_buf[eslot] = eb;
                            ES.reader.read_rows_bf16(h_eng_rows[eslot].data(), static_cast<size_t>(M) * hy::kEngramHeads,
                                                     h_eng_bf16_pin[eslot][eb]);
                        } else if (eng_async_inflight && eng_async_inflight[eslot]) {
                            engram_pool.wait(eslot);
                            eng_async_inflight[eslot] = false;
                        }
                        cudaMemcpyAsync(d_eng_bf16, h_eng_bf16_pin[eslot][eb],
                                        static_cast<size_t>(M) * hy::kEngramDim * sizeof(__nv_bfloat16),
                                        cudaMemcpyHostToDevice, e->stream);
                        eng_staging_use[eslot][eb].copied(e->stream);
                    }
                    if (!check_roce_rc(e, be_roce_broadcast_bytes(
                            e->roce, d_eng_bf16, static_cast<size_t>(M) * hy::kEngramDim * sizeof(__nv_bfloat16),
                            static_cast<uint32_t>(eng_owner[eslot]), e->stream), "hy41_dp_eng_bcast")) {
                        return false;
                    }
                    if (valid_loc > 0u) {
                        hy::launch_hy41_engram_per_head_norm_bf16(
                            d_eng_bf16 + static_cast<size_t>(m_beg) * hy::kEngramDim, ES.d_head_norms, d_eng_norm_b, valid_loc, e->stream);
                        e->cur_launches += 2u;
                    }
                } else {
                    const uint8_t eb = eng_cur_buf[eslot];
                    if (eng_async_inflight && eng_async_inflight[eslot]) {
                        engram_pool.wait(eslot);
                        eng_async_inflight[eslot] = false;
                    }
                    if (valid_loc > 0u) {
                        cudaMemcpyAsync(d_eng_bf16,
                                        h_eng_bf16_pin[eslot][eb] + static_cast<size_t>(m_beg) * hy::kEngramDim,
                                        static_cast<size_t>(valid_loc) * hy::kEngramDim * sizeof(__nv_bfloat16),
                                        cudaMemcpyHostToDevice, e->stream);
                        eng_staging_use[eslot][eb].copied(e->stream);
                        hy::launch_hy41_engram_per_head_norm_bf16(
                            d_eng_bf16, ES.d_head_norms, d_eng_norm_b, valid_loc, e->stream);
                        e->cur_launches++;
                    }
                }
                if (valid_loc > 0u) {
                    run_mx_bf16(ES.vk_dw, d_eng_norm_b, d_eng_vk_b, valid_loc);
                    hy::launch_hy41_split_engram_vk_bf16(
                        d_eng_vk_b, ES.d_val_b, ES.d_key_b[0], ES.d_key_b[1], ES.d_key_b[2], ES.d_key_b[3],
                        d_eng_val_b, d_eng_keys_b, valid_loc, D, e->stream);
                    hy::launch_hy41_engram_gate_add_4stream_bf16(
                        d_eng_val_b, d_eng_keys_b, d_H,
                        ES.d_pre_gamma, ES.d_norm_key, ES.d_norm_query, ES.d_hc_scales,
                        d_dp_eng_mask, d_H, valid_loc, D, e->stream);
                    e->cur_launches += 2u;
                }
                mark(be_engine::PB_NORM_HC);
                run_ihc_dp(false, L.d_hc_attn_fn_bf16, L.d_hc_attn_base, L.d_hc_attn_scale, L.d_in_norm_bf16, cur_post);
            } else {
                mark(be_engine::PB_NORM_HC);
                if (has_pending_post) {
                    run_ihc_dp(true, L.d_hc_attn_fn_bf16, L.d_hc_attn_base, L.d_hc_attn_scale, L.d_in_norm_bf16, next_post);
                    std::swap(cur_post, next_post);
                    has_pending_post = false;
                } else {
                    run_ihc_dp(false, L.d_hc_attn_fn_bf16, L.d_hc_attn_base, L.d_hc_attn_scale, L.d_in_norm_bf16, cur_post);
                }
            }

            /* ---- 2B. Full-Head Sequence-Parallel Attention on M_loc (ZERO Attention AllReduce!) ---- */
            mark(be_engine::PB_QKV);
            const uint32_t H_full    = L.h_full;
            const uint32_t qkvl_full = L.dp_qkvl_dw.N;
            const __nv_bfloat16* gate_ptr_b = d_dp_qkvl + 1600u;
            const float* inv_freq = L.is_dsa ? d_inv_freq_dsa : d_inv_freq_swa;
            const bool do_ix_tok  = L.is_dsa && L.has_indexer && (eff_pos + M <= max_seq);

            if (do_ix_tok) {
                hy::launch_hy41_mxfp8_quantize_act_bf16(d_xnorm_b, mx_ws, M_loc, D, e->stream);
                e->cur_launches++;
                run_mx_bf16(L.dp_qkvl_dw, d_xnorm_b, d_dp_qkvl, M_loc, /*act_q=*/true);
                run_mx_f32(L.ix_tok_k_dw, d_xnorm_b, d_dp_ix_ktok_loc, M_loc, /*act_q=*/true);
            } else {
                run_mx_bf16(L.dp_qkvl_dw, d_xnorm_b, d_dp_qkvl, M_loc);
            }

            /* Split qkvl -> d_q_a_b [M_loc, 1024], d_dp_ckv_loc [M_loc, 512], d_dp_kpe_loc [M_loc, 64] (no cache write yet!) */
            hy::k_hy41_split_qkvl_norm_rope_cache_bf16<<<M_loc, 256, 0, e->stream>>>(
                d_dp_qkvl, L.d_q_a_norm, L.d_kv_a_norm, inv_freq, d_q_a_b,
                nullptr, nullptr, nullptr, nullptr,
                d_dp_ckv_loc, d_dp_kpe_loc,
                M_loc, qkvl_full, eff_pos + m_beg, nullptr,
                max_seq, 0u, kv_mode, L.rope_theta, rms_eps);
            e->cur_launches++;

            bool dsa_o_act_q = false;
            if (L.is_dsa) {
                if (do_ix_tok) {
                    k_eng_rmsnorm_rows<<<M_loc, 256, 0, e->stream>>>(
                        d_dp_ix_ktok_loc, L.d_ix_tok_k_norm, d_dp_ix_ktok_loc, M_loc, hy::kIdxHeadDim, rms_eps, 0u);
                    e->cur_launches++;
                }
                hy::k_hy41_dp_pack_dsa_kv_ktok<<<M_loc, 256, 0, e->stream>>>(
                    d_dp_ckv_loc, d_dp_kpe_loc, d_dp_ix_ktok_loc, d_dp_pack_loc, M_loc);
                e->cur_launches++;

                mark(be_engine::PB_ATTN_KV);
                if (!hy41_allgather_bf16(
                        e, d_dp_pack_loc, d_dp_pack_all,
                        static_cast<size_t>(M_loc) * hy::kHy41DpDsaPackBytes, "hy41_dp_dsa_ag")) {
                    return false;
                }
                hy::k_hy41_dp_unpack_dsa_kv_ktok<<<M, 256, 0, e->stream>>>(
                    d_dp_pack_all,
                    L.d_ckv_cache, L.d_ckv_scale, L.d_kpe_cache, L.d_kpe_scale,
                    do_ix_tok ? L.d_k_tok_cache : nullptr,
                    M, eff_pos, max_seq, kv_mode);
                e->cur_launches++;

                if (do_ix_tok) {
                    const uint32_t g_first = eff_pos >> 2u;
                    const uint32_t g_end   = (eff_pos + M) >> 2u;
                    if (g_end > g_first) {
                        hy::launch_hy41_dsa_pool_group4(
                            L.d_k_tok_cache + static_cast<size_t>(g_first) * 4ULL * hy::kIdxHeadDim,
                            L.d_ix_w_kv, L.d_ix_w_kg, L.d_ix_intra_ape, L.d_ix_key_norm, d_inv_freq_dsa,
                            L.d_k_grp_cache, g_end - g_first, g_first, g_first * 4u,
                            e->stream, hy::kRopeThetaDsa, rms_eps);
                        e->cur_launches++;
                    }
                }

                mark(be_engine::PB_QKV);
                ensure_dsa_tc_scratch();
                run_mx_bf16(L.dp_q_b_dw, d_q_a_b, d_dp_attn_out, M_loc);
                bool dsa_hm = false;
                e->cur_launches += hy::launch_hy41_mla_q_absorb_fp8_bf16_tc_hm(
                    d_dp_attn_out, L.dp_w_uk_fp8, L.dp_w_uk_sc, d_inv_freq_dsa,
                    d_dp_work0, d_dp_q_pe, M_loc, H_full, eff_pos + m_beg, hy::kRopeThetaDsa,
                    mx_ws, d_dsa_w_bf16, d_dsa_tc_tmp, kDsaTcChunkM, e->stream, &dsa_hm);

                mark(be_engine::PB_ATTN_KV);
                const uint32_t tot_kv = std::min<uint32_t>(eff_pos + M, max_seq);
                ensure_mla_fp8_scratch(tot_kv);
                hy::k_hy41_pack_kv_to_fp8_576<<<(tot_kv + 7u) / 8u, 256, 0, e->stream>>>(
                    L.d_ckv_cache, L.d_ckv_scale, L.d_kpe_cache, L.d_kpe_scale,
                    d_mla_fp8_kv, d_mla_fp8_sc, tot_kv, 0u, max_seq, 0u, 0u, kv_mode);
                e->cur_launches++;

                const uint32_t loc_pos0 = eff_pos + m_beg;
                const uint32_t m_dense  = (L.has_indexer && (loc_pos0 + M_loc > hy::kIdxTopK))
                    ? ((loc_pos0 < hy::kIdxTopK) ? (hy::kIdxTopK - loc_pos0) : 0u)
                    : M_loc;
                const uint32_t m_sparse = M_loc - m_dense;

                if (m_dense > 0u) {
                    if (dsa_hm) {
                        hy::k_hy41_mla_prefill_dense_fp8_tc_bf16<true><<<dim3(H_full, (m_dense + 31u) / 32u), 256, 0, e->stream>>>(
                            d_dp_work0, d_dp_q_pe, d_mla_fp8_kv, d_mla_fp8_sc, L.dp_sinks, d_dp_work1,
                            m_dense, H_full, loc_pos0, 0u, tot_kv, 0u, hy::kMlaScale, M_loc, 0u);
                    } else {
                        hy::k_hy41_mla_prefill_dense_fp8_tc_bf16<false><<<dim3(H_full, (m_dense + 31u) / 32u), 256, 0, e->stream>>>(
                            d_dp_work0, d_dp_q_pe, d_mla_fp8_kv, d_mla_fp8_sc, L.dp_sinks, d_dp_work1,
                            m_dense, H_full, loc_pos0, 0u, tot_kv, 0u, hy::kMlaScale);
                    }
                    e->cur_launches++;
                }
                if (m_sparse > 0u) {
                    const uint32_t s_pos   = loc_pos0 + m_dense;
                    const uint32_t g_total = (eff_pos + M) >> 2u;
                    ensure_dsa_scratch(m_sparse, g_total);
                    run_mx_f32(L.ix_q_dw, d_q_a_b + static_cast<size_t>(m_dense) * hy::kQLoraRank, d_q_ix, m_sparse);
                    hy::launch_hy41_rope_interleaved_tail64(
                        d_q_ix, d_inv_freq_dsa, m_sparse, hy::kIdxHeads, hy::kIdxHeadDim,
                        s_pos, nullptr, hy::kRopeThetaDsa, e->stream);
                    run_ix_w_bf16(L.ix_w_proj, d_xnorm_b + static_cast<size_t>(m_dense) * D, d_w_ix, m_sparse);
                    hy::launch_hy41_dsa_score_topk512(
                        d_q_ix, d_w_ix, L.d_k_grp_cache,
                        nullptr, d_topk_toks, (g_total > hy::kIdxHistTopK) ? d_dsa_scores : nullptr,
                        m_sparse, s_pos, nullptr, g_total, dsa_score_stride, e->stream);
                    if (dsa_hm) {
                        hy::k_hy41_mla_prefill_sparse_fp8_h32_tc_bf16<true><<<dim3(m_sparse, (H_full + 31u) / 32u), 256, 0, e->stream>>>(
                            d_dp_work0,
                            d_dp_q_pe  + static_cast<size_t>(m_dense) * H_full * hy::kQkRopeDim,
                            d_mla_fp8_kv, d_mla_fp8_sc, L.dp_sinks, d_topk_toks,
                            d_dp_work1,
                            m_sparse, H_full, tot_kv, hy::kIdxTopK, hy::kIdxTopK, hy::kMlaScale, M_loc, m_dense);
                    } else {
                        hy::k_hy41_mla_prefill_sparse_fp8_h32_tc_bf16<false><<<dim3(m_sparse, (H_full + 31u) / 32u), 256, 0, e->stream>>>(
                            d_dp_work0 + static_cast<size_t>(m_dense) * H_full * hy::kKvLoraRank,
                            d_dp_q_pe  + static_cast<size_t>(m_dense) * H_full * hy::kQkRopeDim,
                            d_mla_fp8_kv, d_mla_fp8_sc, L.dp_sinks, d_topk_toks,
                            d_dp_work1 + static_cast<size_t>(m_dense) * H_full * hy::kKvLoraRank,
                            m_sparse, H_full, tot_kv, hy::kIdxTopK, hy::kIdxTopK, hy::kMlaScale);
                    }
                    e->cur_launches += 3u;
                }
                if (dfly.loaded && L.dfly_target_slot >= 0 && L.has_indexer && ((eff_pos + M - 1u) >= hy::kIdxTopK)) {
                    const int slot = L.dfly_target_slot;
                    if (tp_rank == last_rk && last_in_rk >= m_dense) {
                        cudaMemcpyAsync(dfly.d_last_topk[slot],
                                        d_topk_toks + static_cast<size_t>(last_in_rk - m_dense) * hy::kIdxTopK,
                                        hy::kIdxTopK * sizeof(int32_t), cudaMemcpyDeviceToDevice, e->stream);
                    }
                    if (!check_roce_rc(e, be_roce_broadcast_bytes(
                            e->roce, dfly.d_last_topk[slot], hy::kIdxTopK * sizeof(int32_t), last_rk, e->stream), "hy41_dp_topk_bcast")) {
                        return false;
                    }
                    dfly.last_topk_start_pos[slot] = eff_pos + M - 1u;
                    dfly.last_topk_rows[slot]      = 1u;
                }

                const bool dsa_fuse_mx = (L.dp_o_proj_dw.kind == hy::HY41_DENSE_MXFP8) && (L.dp_o_proj_dw.sc_swz != nullptr);
                if (dsa_hm) {
                    e->cur_launches += hy::launch_hy41_mla_v_unembed_gate_fp8_bf16_tc_hm(
                        d_dp_work1, L.dp_w_uv_fp8, L.dp_w_uv_sc, gate_ptr_b, d_dp_attn_out,
                        M_loc, H_full, qkvl_full, mx_ws, d_dsa_w_bf16, d_dsa_tc_tmp, kDsaTcChunkM, e->stream,
                        dsa_fuse_mx, &dsa_o_act_q);
                } else {
                    e->cur_launches += hy::launch_hy41_mla_v_unembed_gate_fp8_bf16_tc(
                        d_dp_work1, L.dp_w_uv_fp8, L.dp_w_uv_sc, gate_ptr_b, d_dp_attn_out,
                        M_loc, H_full, qkvl_full, mx_ws, d_dsa_w_bf16, d_dsa_tc_tmp, kDsaTcChunkM, e->stream);
                }
            } else {
                /* SWA Unabsorbed Sequence-Parallel FlashAttention (Last-512-Row AG on TP=2 + Fused MXFP8 Epilogue!) */
                __nv_bfloat16* const d_swa_pk_loc = reinterpret_cast<__nv_bfloat16*>(d_dp_pack_loc);
                __nv_bfloat16* const d_swa_pk_all = reinterpret_cast<__nv_bfloat16*>(d_dp_pack_all);
                const bool use_swa_tail512 = (tp_ws == 2u && M_loc >= hy::kSlidingWindow && (M - M_loc) >= hy::kSlidingWindow);

                if (use_swa_tail512) {
                    const uint32_t tail_off = valid_loc - hy::kSlidingWindow;
                    hy::k_hy41_dp_pack_swa_kv<<<hy::kSlidingWindow, 256, 0, e->stream>>>(
                        d_dp_ckv_loc + static_cast<size_t>(tail_off) * hy::kKvLoraRank,
                        d_dp_kpe_loc + static_cast<size_t>(tail_off) * hy::kQkRopeDim,
                        d_swa_pk_loc, hy::kSlidingWindow);
                    e->cur_launches++;

                    mark(be_engine::PB_ATTN_KV);
                    if (!hy41_allgather_bf16(
                            e, d_swa_pk_loc, d_swa_pk_all,
                            static_cast<size_t>(hy::kSlidingWindow) * hy::kHy41DpSwaPackBytes, "hy41_dp_swa_ag512")) {
                        return false;
                    }
                    /* Populate both tail-512 boundary windows into SWA KV cache identically across both ranks */
                    hy::k_hy41_dp_unpack_swa_kv_cache<<<hy::kSlidingWindow, 256, 0, e->stream>>>(
                        d_swa_pk_all, L.d_ckv_cache, L.d_ckv_scale, L.d_kpe_cache, L.d_kpe_scale,
                        hy::kSlidingWindow, eff_pos + M_loc - hy::kSlidingWindow, max_seq, L.kv_ring_cap, kv_mode);
                    hy::k_hy41_dp_unpack_swa_kv_cache<<<hy::kSlidingWindow, 256, 0, e->stream>>>(
                        d_swa_pk_all + static_cast<size_t>(hy::kSlidingWindow) * 576ULL,
                        L.d_ckv_cache, L.d_ckv_scale, L.d_kpe_cache, L.d_kpe_scale,
                        hy::kSlidingWindow, eff_pos + M - hy::kSlidingWindow, max_seq, L.kv_ring_cap, kv_mode);
                    e->cur_launches += 2u;
                } else {
                    hy::k_hy41_dp_pack_swa_kv<<<M_loc, 256, 0, e->stream>>>(d_dp_ckv_loc, d_dp_kpe_loc, d_swa_pk_loc, M_loc);
                    e->cur_launches++;

                    mark(be_engine::PB_ATTN_KV);
                    if (!hy41_allgather_bf16(
                            e, d_swa_pk_loc, d_swa_pk_all,
                            static_cast<size_t>(M_loc) * hy::kHy41DpSwaPackBytes, "hy41_dp_swa_ag")) {
                        return false;
                    }
                    hy::k_hy41_dp_unpack_swa_kv_cache<<<M, 256, 0, e->stream>>>(
                        d_swa_pk_all, L.d_ckv_cache, L.d_ckv_scale, L.d_kpe_cache, L.d_kpe_scale,
                        M, eff_pos, max_seq, L.kv_ring_cap, kv_mode);
                    e->cur_launches++;
                }

                const bool swa_fused_mx = (M_loc <= swa_step) &&
                                          (L.dp_o_proj_dw.kind == hy::HY41_DENSE_MXFP8) &&
                                          (L.dp_o_proj_dw.sc_swz != nullptr);
                bool o_act_quantized = false;

                for (uint32_t m0 = 0u; m0 < M_loc; m0 += swa_step) {
                    const uint32_t mc    = std::min<uint32_t>(swa_step, M_loc - m0);
                    const uint32_t cur_p = eff_pos + m_beg + m0;
                    const uint32_t k_beg = (cur_p + 1u > hy::kSlidingWindow) ? (cur_p + 1u - hy::kSlidingWindow) : 0u;
                    const uint32_t k_end = std::min<uint32_t>(eff_pos + M, cur_p + mc);
                    const uint32_t kv_n  = (k_end > k_beg) ? (k_end - k_beg) : 1u;

                    mark(be_engine::PB_QKV);
                    run_mx_bf16(L.dp_q_b_dw, d_q_a_b + static_cast<size_t>(m0) * hy::kQLoraRank, d_dp_swa_q, mc);

                    mark(be_engine::PB_ATTN_KV);
                    hy::k_hy41_rope_qb_bf16_inplace<<<mc, 256, 0, e->stream>>>(
                        d_dp_swa_q, d_inv_freq_swa, mc, H_full, cur_p, hy::kRopeThetaSwa);
                    if (use_swa_tail512) {
                        hy::k_hy41_dp_gather_swa_kv_tail512_bf16<<<kv_n, 256, 0, e->stream>>>(
                            d_dp_ckv_loc, d_dp_kpe_loc, (tp_rank == 1u) ? d_swa_pk_all : nullptr,
                            L.d_ckv_cache, L.d_ckv_scale, L.d_kpe_cache, L.d_kpe_scale,
                            d_dp_swa_ckv, d_dp_swa_kpe, eff_pos, eff_pos + m_beg, k_beg, kv_n, L.kv_ring_cap, kv_mode);
                    } else {
                        hy::k_hy41_dp_gather_swa_kv_bf16<<<kv_n, 256, 0, e->stream>>>(
                            d_swa_pk_all, L.d_ckv_cache, L.d_ckv_scale, L.d_kpe_cache, L.d_kpe_scale,
                            d_dp_swa_ckv, d_dp_swa_kpe, eff_pos, k_beg, kv_n, L.kv_ring_cap, kv_mode);
                    }
                    hy::launch_hy41_mxfp8_quantize_act_bf16(d_dp_swa_ckv, mx_ws, kv_n, hy::kKvLoraRank, e->stream);
                    e->cur_launches += 3u;
                    run_mx_bf16(L.dp_w_uk_t_dw,     d_dp_swa_ckv, d_dp_swa_knope, kv_n, /*act_q=*/true);
                    run_mx_bf16(L.dp_w_uv_unabs_dw, d_dp_swa_ckv, d_dp_swa_v,     kv_n, /*act_q=*/true);
                    if (swa_fused_mx) {
                        const uint32_t K_o      = H_full * hy::kVHeadDim;
                        const uint32_t m_pad16  = (mc + 15u) & ~15u;
                        const uint32_t m_pad128 = (mc + 127u) & ~127u;
                        const uint32_t kb_o     = K_o >> 5u;
                        const uint32_t kb_o_pad = (kb_o + 3u) & ~3u;
                        mx_ws.ensure(static_cast<size_t>(m_pad16) * K_o, static_cast<size_t>(m_pad128) * kb_o_pad);
                        hy::k_hy41_swa_unabsorbed_fa_bf16_tc_bn32_bf16<true><<<dim3((mc + 31u) / 32u, H_full), 256, 0, e->stream>>>(
                            d_dp_swa_q, d_dp_swa_knope, d_dp_swa_kpe, d_dp_swa_v,
                            L.dp_sinks, gate_ptr_b + static_cast<size_t>(m0) * qkvl_full, nullptr,
                            mc, H_full, (cur_p >= k_beg) ? (cur_p - k_beg) : 0u, kv_n,
                            hy::kSlidingWindow, hy::kMlaScale, qkvl_full,
                            mx_ws.d_act_fp8, mx_ws.d_act_sc_swz, kb_o_pad);
                        e->cur_launches++;
                        if (m_pad128 > mc) {
                            const size_t pthr = static_cast<size_t>(m_pad128 - mc) * kb_o_pad * 4ULL;
                            hy::k_hy41_mxfp8_pad_tail_rows<<<static_cast<unsigned>((pthr + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                                mx_ws.d_act_fp8, mx_ws.d_act_sc_swz, mc, m_pad16, m_pad128, K_o, kb_o, kb_o_pad);
                            e->cur_launches++;
                        }
                        o_act_quantized = true;
                    } else {
                        hy::k_hy41_swa_unabsorbed_fa_bf16_tc_bn32_bf16<false><<<dim3((mc + 31u) / 32u, H_full), 256, 0, e->stream>>>(
                            d_dp_swa_q, d_dp_swa_knope, d_dp_swa_kpe, d_dp_swa_v,
                            L.dp_sinks,
                            gate_ptr_b + static_cast<size_t>(m0) * qkvl_full,
                            d_dp_attn_out + static_cast<size_t>(m0) * H_full * hy::kVHeadDim,
                            mc, H_full, (cur_p >= k_beg) ? (cur_p - k_beg) : 0u, kv_n,
                            hy::kSlidingWindow, hy::kMlaScale, qkvl_full);
                        e->cur_launches++;
                    }
                }
                /* Full-Head o_proj + LOCAL post_proj_norm (ZERO Attention AllReduce, fused MXFP8 act skip!) */
                run_mx_bf16(L.dp_o_proj_dw, d_dp_attn_out, d_branch_local_bf16, M_loc, o_act_quantized);
                hy::k_hy41_rmsnorm_rows_bf16<<<M_loc, 256, 0, e->stream>>>(
                    d_branch_local_bf16, L.d_post_proj_norm_bf16, d_branch_b, M_loc, D, rms_eps);
                e->cur_launches++;
                goto dp_after_o_proj;
            }

            /* Full-Head o_proj + LOCAL post_proj_norm (ZERO Attention AllReduce, fused MXFP8 act skip!) */
            run_mx_bf16(L.dp_o_proj_dw, d_dp_attn_out, d_branch_local_bf16, M_loc, dsa_o_act_q);
            hy::k_hy41_rmsnorm_rows_bf16<<<M_loc, 256, 0, e->stream>>>(
                d_branch_local_bf16, L.d_post_proj_norm_bf16, d_branch_b, M_loc, D, rms_eps);
            e->cur_launches++;
        dp_after_o_proj:

            /* ---- 2C. Super-iHC Transition on M_loc (2x faster!) ---- */
            mark(be_engine::PB_NORM_HC);
            run_ihc_dp(true, L.d_hc_mlp_fn_bf16, L.d_hc_mlp_base, L.d_hc_mlp_scale, L.d_post_attn_norm_bf16, next_post);
            std::swap(cur_post, next_post);

            /* ---- 2D. FFN: Full L0 Dense on M_loc (ZERO comm!) OR NVFP4 MoE AG + MXFP8 ReduceScatter! ---- */
            mark(be_engine::PB_MOE_MLP);
            if (!L.is_moe) {
                run_mx_bf16(L.dp_l0_gu_dw, d_xnorm_b, d_dp_work0, M_loc);
                hy::k_hy41_swiglu_interleaved_rows_bf16<<<dim3((dense_inter + 255u) / 256u, M_loc), 256, 0, e->stream>>>(
                    d_dp_work0, d_dp_work1, M_loc, dense_inter);
                e->cur_launches++;
                run_mx_bf16(L.dp_l0_dn_dw, d_dp_work1, d_branch_local_bf16, M_loc);
                hy::k_hy41_rmsnorm_rows_bf16<<<M_loc, 256, 0, e->stream>>>(
                    d_branch_local_bf16, L.d_post_mlp_norm_bf16, d_branch_b, M_loc, D, rms_eps);
                e->cur_launches++;
            } else {
                const uint32_t sh_full = L.sh_inter_loc * tp_ws;
                hy::launch_hy41_mxfp8_quantize_act_bf16(d_xnorm_b, mx_ws, M_loc, D, e->stream);
                e->cur_launches++;
                run_mx_f32(L.router_dw,        d_xnorm_b, nvfp4_sc.d_router_lg, M_loc, /*act_q=*/true);
                run_mx_bf16(L.dp_lat_sh_gu_dw, d_xnorm_b, d_dp_work0,           M_loc, /*act_q=*/true);

                hy::k_hy41_split_lat_sh_swiglu_bf16<<<dim3((std::max<uint32_t>(latent_dim, sh_full) + 255u) / 256u, M_loc), 256, 0, e->stream>>>(
                    d_dp_work0, d_dp_lat_loc, d_dp_attn_out, M_loc, latent_dim, sh_full);
                hy::k_hy41_moe_router_topk16<<<M_loc, 256, 0, e->stream>>>(
                    nvfp4_sc.d_router_lg, L.d_router_bias, d_dp_route_ids_loc, d_dp_route_w_loc, M_loc, routed_scale);
                hy::k_hy41_dp_pack_moe_nvfp4<<<(M_loc + 7u) / 8u, 256, 0, e->stream>>>(
                    d_dp_lat_loc, d_dp_route_ids_loc, d_dp_route_w_loc, d_dp_pack_loc, M_loc, valid_loc);
                e->cur_launches += 3u;

                if (!hy41_allgather_bf16(
                        e, d_dp_pack_loc, d_dp_pack_all,
                        static_cast<size_t>(M_loc) * hy::kHy41DpMoePackBytes, "hy41_dp_moe_ag")) {
                    return false;
                }
                hy::k_hy41_dp_unpack_moe_nvfp4<<<M_pad, 256, 0, e->stream>>>(
                    d_dp_pack_all, nvfp4_sc.d_act_fp4, nvfp4_sc.d_act_sf, nvfp4_sc.d_act_s2,
                    nvfp4_sc.d_route_ids, nvfp4_sc.d_route_w, M_pad);
                e->cur_launches++;

                e->cur_launches += hy::launch_hy41_nvfp4_latent_moe_prequant_bf16(
                    nvfp4_sc.d_route_ids, nvfp4_sc.d_route_w,
                    reinterpret_cast<const uint8_t*>(L.moe_gate.d_w), reinterpret_cast<const uint8_t*>(L.moe_gate.d_s), reinterpret_cast<const float*>(L.moe_gate.d_b),
                    reinterpret_cast<const uint8_t*>(L.moe_up.d_w),   reinterpret_cast<const uint8_t*>(L.moe_up.d_s),   reinterpret_cast<const float*>(L.moe_up.d_b),
                    reinterpret_cast<const uint8_t*>(L.moe_down.d_w), reinterpret_cast<const uint8_t*>(L.moe_down.d_s), reinterpret_cast<const float*>(L.moe_down.d_b),
                    d_dp_lat_all, nvfp4_sc, M_pad, L.moe_gate.N, clamp_limit, e->stream);

                /* MXFP8 ReduceScatter [M_pad, 1536] -> local [M_loc, 1536] (1.94x wire compression!) */
                if (!check_roce_rc(e, be_roce_reduce_scatter_mxfp8(
                        e->roce, d_dp_lat_all, d_dp_lat_loc,
                        static_cast<size_t>(M_pad) * latent_dim, e->stream), "hy41_dp_moe_rs")) {
                    return false;
                }

                run_mx_bf16(L.lat_up_dw,   d_dp_lat_loc,  d_branch_local_bf16, M_loc);
                run_mx_bf16(L.dp_sh_dn_dw, d_dp_attn_out, d_dp_work1,          M_loc);
                hy::k_hy41_add_rmsnorm_bf16<<<M_loc, 256, 0, e->stream>>>(
                    d_branch_local_bf16, d_dp_work1, L.d_post_mlp_norm_bf16, d_branch_b, M_loc, D, rms_eps);
                e->cur_launches++;
            }
            has_pending_post = true;
        }

        /* 3. Final hc_head + final_norm on M_loc -> broadcast last token hidden state -> optional LM head! */
        mark(be_engine::PB_NORM_HC);
        e->cur_launches += hy::launch_hy41_ihc_fast_bf16<true, 4u, float>(
            d_H, d_branch_b, cur_post,
            d_hc_head_fn_bf16, d_hc_head_base, d_hc_head_scale, d_final_norm_bf16,
            e->d_x, nullptr, d_ihc_partial, d_ihc_done, M_loc, D, rms_eps, hy::kHcEps, e->stream);

        if (tp_rank == last_rk) {
            cudaMemcpyAsync(d_last_h_post_norm, e->d_x + static_cast<size_t>(last_in_rk) * D,
                            static_cast<size_t>(D) * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
        }
        if (!check_roce_rc(e, be_roce_broadcast_bytes(
                e->roce, d_last_h_post_norm, static_cast<size_t>(D) * sizeof(float), last_rk, e->stream), "hy41_dp_tail_bcast")) {
            return false;
        }
        if (compute_logits) {
            mark(be_engine::PB_LM_HEAD);
            run_lm_head_argmax(e, d_last_h_post_norm, 1u);
        }
        mark(be_engine::PB_NONE);
        return true;
    }

    /* -------- Engram Loader (`L = 1, 11, 21, 31`) -------- */
    void load_engram(
        be_engine* e,
        const TensorStore& ts,
        const JVal* cfg,
        const JVal& root_cfg,
        const std::string& mpath,
        const std::string& mpref,
        uint32_t wmode,
        uint64_t& tot_bytes)
    {
        namespace hy = bloodengine::spark::hy41;
        any_engram_active = false;

        const char* env_mode    = std::getenv("BE_ENGRAM");
        if (!env_mode) env_mode = std::getenv("BE_ENGRAM_MODE");
        const char* env_vram    = std::getenv("BE_ENGRAM_VRAM");
        const char* env_in_ram  = std::getenv("BE_ENGRAM_IN_RAM");
        const char* env_ram_gb  = std::getenv("BE_ENGRAM_RAM_GB");
        const bool opt_off = (e->opts.engram_dir &&
                              (std::strcmp(e->opts.engram_dir, "off") == 0 ||
                               std::strcmp(e->opts.engram_dir, "none") == 0 ||
                               std::strcmp(e->opts.engram_dir, "0") == 0)) ||
                             (env_mode && (std::strcmp(env_mode, "off") == 0 || std::strcmp(env_mode, "0") == 0));
        if (opt_off) {
            if (tp_rank == 0u) fprintf(stderr, "[Hy41] Engram explicitly disabled (--engram off).\n");
            return;
        }
        const bool mode_is_vram = (env_vram && env_vram[0] == '1') ||
                                  (env_mode && (std::strcmp(env_mode, "vram") == 0 || std::strcmp(env_mode, "VRAM") == 0));
        const bool mode_is_ram  = (env_in_ram && env_in_ram[0] == '1') ||
                                  (env_mode && (std::strcmp(env_mode, "ram") == 0 || std::strcmp(env_mode, "RAM") == 0));
        const bool mode_is_ssd  = (env_mode && (std::strcmp(env_mode, "ssd") == 0 || std::strcmp(env_mode, "SSD") == 0));
        double req_ram_gb = -1.0;
        if (env_ram_gb && env_ram_gb[0]) {
            char* endp = nullptr;
            const double v = std::strtod(env_ram_gb, &endp);
            if (endp != env_ram_gb && std::isfinite(v) && v >= 0.0) req_ram_gb = v;
        }
        const bool mode_is_auto = !mode_is_vram && !mode_is_ram && !mode_is_ssd && (req_ram_gb < 0.0);
        const bool is_tp1 = (!e->roce || tp_ws <= 1u);
        bool want_vram = mode_is_vram || (is_tp1 && (mode_is_ram || req_ram_gb > 0.0));
        bool auto_pinned_vram = false;

        /* Parse `engram_layer_head_vocab_sizes` ("2","12","22","32") from cfg or root_cfg */
        const JVal* vh_map = cfg ? cfg->get("engram_layer_head_vocab_sizes") : nullptr;
        if (!vh_map || vh_map->kind != JVal::JObj) vh_map = root_cfg.get("engram_layer_head_vocab_sizes");

        auto parse_16_primes = [](const JVal* arr, int64_t out[16]) -> bool {
            if (!arr || arr->kind != JVal::JArr) return false;
            uint32_t idx = 0u;
            for (const auto& el : arr->arr) {
                if (el.kind == JVal::JNum && idx < 16u) {
                    out[idx++] = static_cast<int64_t>(llround(el.num));
                } else if (el.kind == JVal::JArr) {
                    for (const auto& sub : el.arr) {
                        if (sub.kind == JVal::JNum && idx < 16u) {
                            out[idx++] = static_cast<int64_t>(llround(sub.num));
                        }
                    }
                }
            }
            return idx == 16u;
        };

        /* Load `lookup_table [120832]` */
        std::string lt_name;
        const std::vector<std::string> lt_cands = {
            mpref + "layers.1.engram_layer.lookup_table",
            mpref + "layers.1.engram_layer.tokenizer.lookup_table",
            mpref + "engram_lookup_table",
            mpref + "engram.lookup_table",
        };
        for (const auto& cand : lt_cands) {
            if (ts.has(cand)) { lt_name = cand; break; }
        }
        if (lt_name.empty()) {
            for (const auto& kv : ts.map) {
                if (kv.first.size() >= 13u &&
                    kv.first.compare(kv.first.size() - 13u, 13u, ".lookup_table") == 0) {
                    lt_name = kv.first;
                    break;
                }
            }
        }
        if (!lt_name.empty()) {
            const TensorEntry* lte = ts.get(lt_name);
            std::vector<uint8_t> raw;
            if (lte && ts.read_tensor_host(lt_name, raw)) {
                uint64_t ne = 1ULL;
                for (auto d : lte->shape) ne *= d;
                engram_lookup.resize(static_cast<size_t>(ne));
                if (lte->dtype == "I64") {
                    const int64_t* p = reinterpret_cast<const int64_t*>(raw.data());
                    for (size_t i = 0; i < engram_lookup.size(); ++i) engram_lookup[i] = static_cast<int32_t>(p[i]);
                } else if (lte->dtype == "I32" || lte->dtype == "U32") {
                    std::memcpy(engram_lookup.data(), raw.data(), engram_lookup.size() * sizeof(int32_t));
                } else {
                    for (size_t i = 0; i < engram_lookup.size(); ++i) {
                        engram_lookup[i] = static_cast<int32_t>(llround(host_elem_to_f32(raw.data(), lte->dtype, i)));
                    }
                }
            }
        }

        /* Build candidate shard directories: opts.engram_dir, <mpath>/../hy41_engram, <mpath>/engram, <mpath>/hy41_engram */
        std::vector<std::string> cand_dirs;
        if (e->opts.engram_dir && e->opts.engram_dir[0] && std::strcmp(e->opts.engram_dir, "auto") != 0) {
            cand_dirs.push_back(e->opts.engram_dir);
        }
        {
            std::string trimmed = mpath;
            while (trimmed.size() > 1u && trimmed.back() == '/') trimmed.pop_back();
            const size_t slash = trimmed.rfind('/');
            if (slash != std::string::npos && slash > 0u) {
                cand_dirs.push_back(trimmed.substr(0, slash) + "/hy41_engram");
            }
            cand_dirs.push_back(trimmed + "/../hy41_engram");
            cand_dirs.push_back(trimmed + "/engram");
            cand_dirs.push_back(trimmed + "/hy41_engram");
        }

        /* Step 1: Probe local shard files for all 4 slots & coordinate cluster ownership across TP ranks */
        uint32_t local_disk_mask = 0u;
        bool     local_opened[4] = {false, false, false, false};
        for (uint32_t s = 0u; s < hy::kNumEngramLayers; ++s) {
            const uint32_t lid = hy::kEngramLayerIds[s];
            if (lid >= num_layers) continue;
            EngramSlot& ES = engram[s];
            ES.layer_id = lid;
            const std::string ep = mpref + "layers." + std::to_string(lid) + ".engram_layer";
            bool opened = false;
            for (const auto& dir : cand_dirs) {
                const std::string fp = dir + "/engram_L" + std::to_string(lid) + ".bin";
                if (file_is_reg(fp) && ES.reader.open(fp)) {
                    opened = true;
                    break;
                }
            }
            if (!opened) {
                const std::string emb_t = ep + ".multi_head_embedding.embedding.weight";
                if (const TensorEntry* ete = ts.get(emb_t)) {
                    if (ES.reader.open(ete->file, emb_t.c_str())) opened = true;
                }
            }
            local_opened[s] = opened;
            if (opened) local_disk_mask |= (1u << s);
        }

        for (uint32_t s = 0u; s < 4u; ++s) { eng_owner[s] = -1; eng_slot_ram[s] = false; }
        uint32_t all_disk_masks[4] = {local_disk_mask, 0u, 0u, 0u};
        uint32_t all_avail_mib[4]{};
        const double avail_gib_pre = parse_meminfo_avail_gib();
        all_avail_mib[tp_rank < 4u ? tp_rank : 0u] = static_cast<uint32_t>(std::max(0.0, avail_gib_pre * 1024.0));

        if (e->roce && tp_ws > 1u && tp_ws <= 4u) {
            /* Host barrier before GPU-native allgather_u64_ring so asymmetric NVMe vs ringfs load times
             * NEVER trip kRoceMaxSpinIters GPU spin timeout and poison h_ctx->fault! */
            uint8_t eng_sync[64]{};
            memcpy(eng_sync, "BE_HY41_ENG_SYNC", 16);
            int eng_agree = 0;
            const bool eng_synced = (be_roce_agree_ctrl_64b(e->roce, eng_sync, &eng_agree) == BE_OK && eng_agree);
            uint64_t* d_loc = nullptr;
            uint64_t* d_all = nullptr;
            if (eng_synced &&
                cudaMalloc(&d_loc, sizeof(uint64_t)) == cudaSuccess &&
                cudaMalloc(&d_all, 4ULL * sizeof(uint64_t)) == cudaSuccess) {
                const uint64_t my_word = static_cast<uint64_t>(local_disk_mask) |
                                         (static_cast<uint64_t>(all_avail_mib[tp_rank]) << 16u);
                cudaMemcpyAsync(d_loc, &my_word, sizeof(uint64_t), cudaMemcpyHostToDevice, e->stream);
                if (be_roce_allgather_u64_ring(e->roce, d_loc, d_all, 1u, e->stream) == BE_OK) {
                    uint64_t h_all[4]{};
                    cudaMemcpyAsync(h_all, d_all, static_cast<size_t>(tp_ws) * sizeof(uint64_t),
                                    cudaMemcpyDeviceToHost, e->stream);
                    cudaStreamSynchronize(e->stream);
                    for (uint32_t r = 0u; r < tp_ws; ++r) {
                        all_disk_masks[r] = static_cast<uint32_t>(h_all[r] & 0xFFFFULL);
                        all_avail_mib[r]  = static_cast<uint32_t>((h_all[r] >> 16u) & 0xFFFFFFFFULL);
                    }
                }
            }
            if (d_loc) cudaFree(d_loc);
            if (d_all) cudaFree(d_all);
        }

        uint64_t total_local_engram_bytes = 0ULL;
        for (uint32_t s = 0u; s < hy::kNumEngramLayers; ++s) {
            if (local_opened[s]) total_local_engram_bytes += engram[s].reader.data_bytes;
        }
        if (!want_vram && mode_is_auto && total_local_engram_bytes > 0ULL) {
            if (is_tp1) {
                const uint64_t avail_b = gpu_avail_bytes();
                if (be_engram_should_auto_pin_vram(total_local_engram_bytes, avail_b)) {
                    want_vram = true;
                    auto_pinned_vram = true;
                    if (tp_rank == 0u) {
                        fprintf(stderr,
                                "[Hy41] --engram auto: pinning %.2f GiB Engram tables to VRAM (%.2f GiB free, 8.0 GiB headroom)\n",
                                static_cast<double>(total_local_engram_bytes) / (1024.0 * 1024.0 * 1024.0),
                                static_cast<double>(avail_b) / (1024.0 * 1024.0 * 1024.0));
                    }
                }
            } else if (tp_ws <= 4u) {
                bool all_have_local = (local_disk_mask != 0u);
                uint32_t min_mib = all_avail_mib[0];
                for (uint32_t r = 0u; r < tp_ws; ++r) {
                    if (all_disk_masks[r] != local_disk_mask) all_have_local = false;
                    if (all_avail_mib[r] < min_mib) min_mib = all_avail_mib[r];
                }
                const uint64_t min_avail_b = static_cast<uint64_t>(min_mib) << 20u;
                if (all_have_local && be_engram_should_auto_pin_vram(total_local_engram_bytes, min_avail_b)) {
                    want_vram = true;
                    auto_pinned_vram = true;
                    if (tp_rank == 0u) {
                        fprintf(stderr,
                                "[Hy41] --engram auto: pinning %.2f GiB Engram tables to VRAM across TP=%u (min %.2f GiB MemAvailable, 8.0 GiB headroom)\n",
                                static_cast<double>(total_local_engram_bytes) / (1024.0 * 1024.0 * 1024.0),
                                tp_ws,
                                static_cast<double>(min_avail_b) / (1024.0 * 1024.0 * 1024.0));
                    }
                }
            }
        }

        if (e->roce && tp_ws > 1u && tp_ws <= 4u) {
            /* Assign deterministic cluster ownership [0, 1, 0, 1] on TP=2 and [0, 1, 2, 3] on TP=4! */
            for (uint32_t s = 0u; s < hy::kNumEngramLayers; ++s) {
                if (want_vram) {
                    /* VRAM mode requires every rank to load locally */
                    eng_owner[s] = -1;
                    continue;
                }
                const uint32_t pref = s % tp_ws;
                if ((all_disk_masks[pref] & (1u << s)) != 0u) {
                    eng_owner[s] = static_cast<int>(pref);
                } else {
                    for (uint32_t r = 0u; r < tp_ws; ++r) {
                        if ((all_disk_masks[r] & (1u << s)) != 0u) {
                            eng_owner[s] = static_cast<int>(r);
                            break;
                        }
                    }
                }
            }
        }

        uint32_t loaded_slots = 0u;
        uint32_t vram_slots   = 0u;
        uint64_t rem_vram_budget = 0ULL;
        const bool has_explicit_ram_gb = (req_ram_gb > 0.0);
        if (want_vram && !mode_is_ssd) {
            const double headroom_gib = auto_pinned_vram ? 8.0 : 6.0;
            const double safe_avail_gib = (avail_gib_pre > headroom_gib) ? (avail_gib_pre - headroom_gib) : 0.0;
            const uint64_t safe_cap_b = (avail_gib_pre > 0.0)
                ? static_cast<uint64_t>(safe_avail_gib * 1024.0 * 1024.0 * 1024.0)
                : UINT64_MAX;
            if (has_explicit_ram_gb) {
                const uint64_t req_b = static_cast<uint64_t>(req_ram_gb * 1024.0 * 1024.0 * 1024.0);
                rem_vram_budget = std::min<uint64_t>(req_b, safe_cap_b);
            } else {
                rem_vram_budget = safe_cap_b;
            }
        }
        for (uint32_t s = 0u; s < hy::kNumEngramLayers; ++s) {
            const uint32_t lid = hy::kEngramLayerIds[s];
            if (lid >= num_layers) continue;
            const std::string ep = mpref + "layers." + std::to_string(lid) + ".engram_layer";
            EngramSlot& ES = engram[s];

            auto cleanup_slot = [&]() {
                ES.reader.close();
                ES.value_proj.free_gpu();
                for (uint32_t ci = 0u; ci < 4u; ++ci) ES.key_projs[ci].free_gpu();
                ES.vk_dw.free_gpu();
                ES.vk_shard_dw.free_gpu();
                if (ES.d_val_b) { cudaFree(ES.d_val_b); ES.d_val_b = nullptr; }
                for (uint32_t ci = 0u; ci < 4u; ++ci) {
                    if (ES.d_key_b[ci]) { cudaFree(ES.d_key_b[ci]); ES.d_key_b[ci] = nullptr; }
                }
                if (ES.d_head_norms) { cudaFree(ES.d_head_norms); ES.d_head_norms = nullptr; }
                if (ES.d_norm_key)   { cudaFree(ES.d_norm_key);   ES.d_norm_key   = nullptr; }
                if (ES.d_norm_query) { cudaFree(ES.d_norm_query); ES.d_norm_query = nullptr; }
                if (ES.d_hc_scales)  { cudaFree(ES.d_hc_scales);  ES.d_hc_scales  = nullptr; }
                if (ES.d_pre_gamma)  { cudaFree(ES.d_pre_gamma);  ES.d_pre_gamma  = nullptr; }
            };

            const bool available = (eng_owner[s] >= 0) || local_opened[s];
            if (!available) continue;
            /* If another rank owns this shard, close any unused local fd so we don't waste LRU/fd resources */
            if (eng_owner[s] >= 0 && eng_owner[s] != static_cast<int>(tp_rank) && local_opened[s]) {
                ES.reader.close();
            }

            /* Resolve 16 head primes for this layer */
            bool have_primes = false;
            if (vh_map) {
                const JVal* arr = vh_map->get(std::to_string(lid + 1u));
                if (!arr) arr = vh_map->get(std::to_string(lid));
                have_primes = parse_16_primes(arr, ES.primes);
            }
            if (!have_primes) {
                const uint64_t per_h = std::max<uint64_t>(1ULL, ES.reader.total_rows / hy::kEngramHeads);
                for (uint32_t h = 0u; h < hy::kEngramHeads; ++h) ES.primes[h] = static_cast<int64_t>(per_h);
            }

            /* Load per-layer Engram projection & norm weights */
            if (!load_matrix(ts, ep + ".value_proj", hidden_size, hy::kEngramDim, 0u, 0u, 1u, wmode, ES.value_proj, tot_bytes, true)) {
                cleanup_slot();
                continue;
            }
            bool keys_ok = true;
            for (uint32_t ci = 0u; ci < 4u; ++ci) {
                if (!load_matrix(ts, ep + ".key_projs." + std::to_string(ci), hidden_size, hy::kEngramDim,
                                 0u, 0u, 1u, wmode, ES.key_projs[ci], tot_bytes, true)) {
                    keys_ok = false;
                    break;
                }
            }
            if (!keys_ok) { cleanup_slot(); continue; }
            /* Fuse BF16 Engram value_proj + 4x key_projs -> single [5*3072, 1536] dense weight (+ TP K-sharded [5*3072, 1536/tp_ws]!) */
            {
                BeMatrix* vk_mats[5] = {&ES.value_proj, &ES.key_projs[0], &ES.key_projs[1], &ES.key_projs[2], &ES.key_projs[3]};
                if (tp_ws > 1u && dense_kind == hy::HY41_DENSE_MXFP8 &&
                    (hy::kEngramDim % tp_ws) == 0u && ((hy::kEngramDim / tp_ws) & 31u) == 0u) {
                    const uint32_t ek_loc = hy::kEngramDim / tp_ws;
                    const __nv_bfloat16* ptrs[5]{};
                    uint32_t ns[5]{};
                    bool ok_sh = true;
                    for (uint32_t p = 0u; p < 5u; ++p) {
                        if (vk_mats[p]->kind != MAT_BF16 || !vk_mats[p]->d_w || vk_mats[p]->K != hy::kEngramDim) {
                            ok_sh = false; break;
                        }
                        ptrs[p] = reinterpret_cast<const __nv_bfloat16*>(vk_mats[p]->d_w);
                        ns[p]   = vk_mats[p]->N;
                    }
                    if (ok_sh && hy::build_hy41_mxfp8_concat_kslice_gpu(
                            ptrs, ns, 5u, hy::kEngramDim, tp_rank * ek_loc, ek_loc, ES.vk_shard_dw, e->stream)) {
                        cudaStreamSynchronize(e->stream);
                        tot_bytes += static_cast<size_t>(ES.vk_shard_dw.N) * ek_loc;
                    }
                }
                float* vk_b[5]{};
                if (pack_dense_from_bf16(vk_mats, 5u, ES.vk_dw, e->stream, /*allow_bias=*/true, vk_b)) {
                    ES.d_val_b = vk_b[0];
                    for (uint32_t ci = 0u; ci < 4u; ++ci) ES.d_key_b[ci] = vk_b[ci + 1u];
                }
            }

            /* Pack `lookup_per_head_norms.{0..15}` -> contiguous `[16, 96]` F32 */
            std::vector<float> h_hnorm(hy::kEngramDim, 1.0f);
            bool hn_ok = true;
            if (ts.has(ep + ".lookup_per_head_norms.weight")) {
                std::vector<uint8_t> raw;
                const TensorEntry* te = ts.get(ep + ".lookup_per_head_norms.weight");
                if (te && ts.read_tensor_host(ep + ".lookup_per_head_norms.weight", raw)) {
                    for (uint32_t i = 0u; i < hy::kEngramDim; ++i) h_hnorm[i] = host_elem_to_f32(raw.data(), te->dtype, i);
                } else hn_ok = false;
            } else {
                for (uint32_t h = 0u; h < hy::kEngramHeads; ++h) {
                    const std::string wn = ts.has(ep + ".lookup_per_head_norms." + std::to_string(h) + ".weight")
                        ? (ep + ".lookup_per_head_norms." + std::to_string(h) + ".weight")
                        : (ep + ".lookup_per_head_norms." + std::to_string(h));
                    const TensorEntry* te = ts.get(wn);
                    std::vector<uint8_t> raw;
                    if (!te || !ts.read_tensor_host(wn, raw)) { hn_ok = false; break; }
                    for (uint32_t d = 0u; d < hy::kEngramHeadDim; ++d) {
                        h_hnorm[h * hy::kEngramHeadDim + d] = host_elem_to_f32(raw.data(), te->dtype, d);
                    }
                }
            }
            if (!hn_ok) { cleanup_slot(); continue; }
            cudaMalloc(&ES.d_head_norms, hy::kEngramDim * sizeof(float));
            cudaMemcpy(ES.d_head_norms, h_hnorm.data(), hy::kEngramDim * sizeof(float), cudaMemcpyHostToDevice);
            tot_bytes += hy::kEngramDim * sizeof(float);

            /* Pack `norm_key.{0..3}`, `norm_query.{0..3}`, `unified_per_hc_scales.{0..3}`, `unified_pre_gamma` */
            auto load_4stream_vec = [&](const std::string& base, float** out_ptr) -> bool {
                std::vector<float> buf(4ULL * hidden_size, 0.0f);
                if (ts.has(base) || ts.has(base + ".weight")) {
                    const std::string tn = ts.has(base) ? base : (base + ".weight");
                    const TensorEntry* te = ts.get(tn);
                    std::vector<uint8_t> raw;
                    if (!te || !ts.read_tensor_host(tn, raw)) return false;
                    uint64_t ne = 1ULL; for (auto d : te->shape) ne *= d;
                    if (ne == 4ULL * hidden_size) {
                        for (size_t i = 0; i < buf.size(); ++i) buf[i] = host_elem_to_f32(raw.data(), te->dtype, i);
                    } else if (ne == 4ULL) {
                        for (uint32_t ci = 0u; ci < 4u; ++ci) {
                            const float v = host_elem_to_f32(raw.data(), te->dtype, ci);
                            std::fill(buf.begin() + static_cast<size_t>(ci) * hidden_size,
                                      buf.begin() + static_cast<size_t>(ci + 1u) * hidden_size, v);
                        }
                    } else return false;
                } else {
                    for (uint32_t ci = 0u; ci < 4u; ++ci) {
                        const std::string c0 = base + "." + std::to_string(ci) + ".weight";
                        const std::string c1 = base + "." + std::to_string(ci);
                        const std::string tn = ts.has(c0) ? c0 : c1;
                        const TensorEntry* te = ts.get(tn);
                        std::vector<uint8_t> raw;
                        if (!te || !ts.read_tensor_host(tn, raw)) return false;
                        uint64_t ne = 1ULL; for (auto d : te->shape) ne *= d;
                        if (ne == 1ULL) {
                            const float v = host_elem_to_f32(raw.data(), te->dtype, 0);
                            std::fill(buf.begin() + static_cast<size_t>(ci) * hidden_size,
                                      buf.begin() + static_cast<size_t>(ci + 1u) * hidden_size, v);
                        } else if (ne >= hidden_size) {
                            for (uint32_t d = 0u; d < hidden_size; ++d) {
                                buf[static_cast<size_t>(ci) * hidden_size + d] = host_elem_to_f32(raw.data(), te->dtype, d);
                            }
                        } else return false;
                    }
                }
                cudaMalloc(out_ptr, buf.size() * sizeof(float));
                cudaMemcpy(*out_ptr, buf.data(), buf.size() * sizeof(float), cudaMemcpyHostToDevice);
                tot_bytes += buf.size() * sizeof(float);
                return true;
            };

            if (!load_4stream_vec(ep + ".norm_key", &ES.d_norm_key) ||
                !load_4stream_vec(ep + ".norm_query", &ES.d_norm_query) ||
                !load_4stream_vec(ep + ".unified_per_hc_scales", &ES.d_hc_scales) ||
                !load_vec_f32_any(ts, {ep + ".unified_pre_gamma", ep + ".unified_pre_gamma.weight"},
                                  &ES.d_pre_gamma, nullptr, &tot_bytes)) {
                cleanup_slot();
                continue;
            }

            if (want_vram && !mode_is_ssd && ES.reader.data_bytes > 0ULL) {
                if (ES.reader.data_bytes <= rem_vram_budget) {
                    if (ES.reader.load_to_vram(e->stream)) {
                        ++vram_slots;
                        tot_bytes += ES.reader.data_bytes;
                        if (rem_vram_budget != UINT64_MAX) rem_vram_budget -= ES.reader.data_bytes;
                    } else if (tp_rank == 0u) {
                        fprintf(stderr, "[Hy41] Warning: VRAM preload failed for Engram L%u (%.2f GiB), streaming via O_DIRECT NVMe\n",
                                lid, static_cast<double>(ES.reader.data_bytes) / (1024.0 * 1024.0 * 1024.0));
                    }
                }
            }

            ES.active = true;
            any_engram_active = true;
            ++loaded_slots;
        }

        /* Wave 20D: Configure bounded zero-malloc BF16 RAM LRU + 7 ms rotating-LBA O_DIRECT APST keepalive
         * on all remaining SSD-backed Engram slots (TP=1 full/partial-RAM & SSD modes)! */
        const uint32_t keepalive_ms = hy::Hy41NvmeKeepalive::default_interval_ms_from_env();
        size_t total_lru_configured = 0u;
        if (is_tp1 && loaded_slots > 0u) {
            uint32_t ssd_slots = 0u;
            for (uint32_t s = 0u; s < hy::kNumEngramLayers; ++s) {
                if (engram[s].active && engram[s].reader.d_vram == nullptr && engram[s].reader.h_ram == nullptr) {
                    ++ssd_slots;
                }
            }
            if (ssd_slots > 0u) {
                /* Default 256 MB total via BE_HY41_ENGRAM_LRU_MB (or legacy BE_ENGRAM_LRU_MB),
                 * upgraded cleanly if --engram-ram-gb leaves extra RAM budget beyond whole-slot pins! */
                size_t lru_total_b = 256ULL << 20;
                const char* env_lru = std::getenv("BE_HY41_ENGRAM_LRU_MB");
                if (!env_lru || !env_lru[0]) env_lru = std::getenv("BE_ENGRAM_LRU_MB");
                if (env_lru && env_lru[0]) {
                    const long v = std::strtol(env_lru, nullptr, 10);
                    lru_total_b = (v > 0) ? (static_cast<size_t>(v) << 20) : 0ULL;
                } else if (has_explicit_ram_gb && rem_vram_budget > 0ULL && !mode_is_ssd) {
                    const double avail_now = parse_meminfo_avail_gib();
                    const uint64_t safe_now = (avail_now > 6.0)
                        ? static_cast<uint64_t>((avail_now - 6.0) * 1024.0 * 1024.0 * 1024.0)
                        : (256ULL << 20);
                    lru_total_b = static_cast<size_t>(std::min<uint64_t>(rem_vram_budget, safe_now));
                }
                const size_t per_slot_b = (lru_total_b > 0ULL) ? (lru_total_b / ssd_slots) : 0ULL;
                bool keepalive_started = false;
                for (uint32_t s = 0u; s < hy::kNumEngramLayers; ++s) {
                    if (engram[s].active && engram[s].reader.d_vram == nullptr && engram[s].reader.h_ram == nullptr) {
                        engram[s].reader.reconfigure_lru_bytes(per_slot_b);
                        total_lru_configured += engram[s].reader.lru.total_slab_bytes;
                        if (!keepalive_started && keepalive_ms > 0u) {
                            keepalive_started = engram[s].reader.start_keepalive(keepalive_ms);
                        }
                    }
                }
            }
        }

        /* Wave 10E Partial-RAM Distributed Engram (TP=2: [0,1,0,1] 3-Subgraph; TP=4: [0,1,2,3] 1-Graph!) */
        const char* env_ram   = std::getenv("BE_ENGRAM_RAM");
        const bool  force_ssd = mode_is_ssd || (env_ram && env_ram[0] == '0');
        const bool  force_ram = mode_is_ram || (env_ram && env_ram[0] == '1');
        uint32_t ram_slots = 0u;
        if (!want_vram && !force_ssd && loaded_slots == hy::kNumEngramLayers &&
            e->roce && (tp_ws == 2u || tp_ws == 4u)) {
            uint32_t min_avail_mib = all_avail_mib[0];
            for (uint32_t r = 1u; r < tp_ws; ++r) min_avail_mib = std::min(min_avail_mib, all_avail_mib[r]);
            const double min_avail_gib = static_cast<double>(min_avail_mib) / 1024.0;
            uint32_t my_pin_mask = 0u;
            if (force_ram || min_avail_gib >= 36.0) {
                /* Each rank pins its primary owned shard (TP=2: rank 0 -> L1, rank 1 -> L11; TP=4: rank r -> slot r) */
                const uint32_t pin_slot = tp_rank;
                if (pin_slot < hy::kNumEngramLayers &&
                    eng_owner[pin_slot] == static_cast<int>(tp_rank) &&
                    local_opened[pin_slot] && engram[pin_slot].reader.data_bytes > 0ULL) {
                    if (engram[pin_slot].reader.load_to_ram()) {
                        my_pin_mask |= (1u << pin_slot);
                        tot_bytes += engram[pin_slot].reader.data_bytes;
                    }
                }
            }
            uint32_t cluster_pin_mask = 0u;
            uint64_t* d_loc = nullptr;
            uint64_t* d_all = nullptr;
            if (cudaMalloc(&d_loc, sizeof(uint64_t)) == cudaSuccess &&
                cudaMalloc(&d_all, 4ULL * sizeof(uint64_t)) == cudaSuccess) {
                const uint64_t pw = static_cast<uint64_t>(my_pin_mask);
                cudaMemcpyAsync(d_loc, &pw, sizeof(uint64_t), cudaMemcpyHostToDevice, e->stream);
                if (be_roce_allgather_u64_ring(e->roce, d_loc, d_all, 1u, e->stream) == BE_OK) {
                    uint64_t h_all[4]{};
                    cudaMemcpyAsync(h_all, d_all, static_cast<size_t>(tp_ws) * sizeof(uint64_t),
                                    cudaMemcpyDeviceToHost, e->stream);
                    cudaStreamSynchronize(e->stream);
                    for (uint32_t r = 0u; r < tp_ws; ++r) cluster_pin_mask |= static_cast<uint32_t>(h_all[r] & 0xFULL);
                }
            }
            if (d_loc) cudaFree(d_loc);
            if (d_all) cudaFree(d_all);

            for (uint32_t s = 0u; s < hy::kNumEngramLayers; ++s) {
                eng_slot_ram[s] = ((cluster_pin_mask & (1u << s)) != 0u);
                if (eng_slot_ram[s]) ++ram_slots;
            }
            /* Grow LRU budget on this rank's remaining SSD-backed owned slot(s) using remaining free UMA! */
            const double avail_after = parse_meminfo_avail_gib();
            uint32_t my_ssd_cnt = 0u;
            for (uint32_t s = 0u; s < hy::kNumEngramLayers; ++s) {
                if (eng_owner[s] == static_cast<int>(tp_rank) && !eng_slot_ram[s]) ++my_ssd_cnt;
            }
            if (my_ssd_cnt > 0u) {
                const double lru_gib = std::max(1.0, std::min(6.0, (avail_after - 16.0) / static_cast<double>(my_ssd_cnt + 1u)));
                const size_t lru_b   = static_cast<size_t>(lru_gib * 1024.0 * 1024.0 * 1024.0);
                bool ka_started = false;
                for (uint32_t s = 0u; s < hy::kNumEngramLayers; ++s) {
                    if (eng_owner[s] == static_cast<int>(tp_rank) && !eng_slot_ram[s]) {
                        engram[s].reader.reconfigure_lru_bytes(lru_b);
                        total_lru_configured += engram[s].reader.lru.total_slab_bytes;
                        if (!ka_started && keepalive_ms > 0u) {
                            ka_started = engram[s].reader.start_keepalive(keepalive_ms);
                        }
                    }
                }
            }
        }

        if (tp_rank == 0u) {
            if (loaded_slots == 0u) {
                fprintf(stderr, "[Hy41] Warning: Engram shards (engram_L{1,11,21,31}.bin) not found; running without Engram.\n");
            } else if (ram_slots > 0u || eng_owner[0] >= 0) {
                fprintf(stderr, "[Hy41] Loaded %u/4 Engram shards (owners=[%d,%d,%d,%d] ram=[%u,%u,%u,%u] %u-Sub, lru=%.1fMB, keepalive=%ums, lookup_vocab=%zu)\n",
                        loaded_slots, eng_owner[0], eng_owner[1], eng_owner[2], eng_owner[3],
                        eng_slot_ram[0] ? 1u : 0u, eng_slot_ram[1] ? 1u : 0u, eng_slot_ram[2] ? 1u : 0u, eng_slot_ram[3] ? 1u : 0u,
                        (4u - ram_slots) + 1u, static_cast<double>(total_lru_configured) / (1024.0 * 1024.0),
                        keepalive_ms, engram_lookup.size());
            } else {
                uint32_t ssd_mask = 0u;
                for (uint32_t s = 0u; s < hy::kNumEngramLayers; ++s) {
                    if (engram[s].active && engram[s].reader.d_vram == nullptr) ssd_mask |= (1u << s);
                }
                const char* mode_lbl = (vram_slots == loaded_slots) ? "VRAM-resident"
                                     : (vram_slots > 0u)            ? "Partial-VRAM+NVMe"
                                                                    : "NVMe O_DIRECT";
                fprintf(stderr, "[Hy41] Loaded %u/4 Engram shards (%s, vram=%u/4, ssd_mask=0x%x, lru=%.1fMB, keepalive=%ums, lookup_vocab=%zu)\n",
                        loaded_slots, mode_lbl, vram_slots, ssd_mask,
                        static_cast<double>(total_lru_configured) / (1024.0 * 1024.0),
                        keepalive_ms, engram_lookup.size());
            }
        }
    }

    /* -------- Native Inline Zero-KV `DFly2.1` Drafter Loader -------- */
    void load_dfly(
        be_engine* e,
        const TensorStore& ts,
        const JVal* cfg,
        const JVal& root_cfg,
        const std::string& mpref,
        uint32_t wmode,
        uint64_t& tot_bytes)
    {
        namespace hy = bloodengine::spark::hy41;
        dfly.loaded = false;
        const char* env_off = std::getenv("BE_NO_DFLY");
        if (env_off && env_off[0] == '1') return;

        std::string dl_pfx;
        for (const std::string& cand : {mpref + "dfly_layers.", std::string("dfly_layers."), mpref + "dfly.layers."}) {
            if (ts.has(cand + "0.input_layernorm.weight")) { dl_pfx = cand; break; }
        }
        if (dl_pfx.empty()) return;

        uint32_t n_df = 0u;
        while (n_df < hy::kDflyNumLayers &&
               ts.has(dl_pfx + std::to_string(n_df) + ".input_layernorm.weight")) {
            ++n_df;
        }
        if (n_df == 0u) return;

        dfly.num_layers = n_df;
        const uint32_t df_h_align = bloodengine::spark::hy41_rt::hy41_head_tp_align(hy::kDflyHeads, tp_ws);
        if (!bloodengine::spark::hy41_rt::hy41_tp_partition(hy::kDflyHeads, df_h_align, tp_rank, tp_ws, dfly.h_start, dfly.h_loc)) {
            free_dfly();
            return;
        }
        if (cfg && cfg->has("dfly_mask_token_id")) {
            dfly.mask_token_id = static_cast<int32_t>(cfg->get_i64("dfly_mask_token_id", hy::kDflyMaskTokId));
        } else if (root_cfg.has("dfly_mask_token_id")) {
            dfly.mask_token_id = static_cast<int32_t>(root_cfg.get_i64("dfly_mask_token_id", hy::kDflyMaskTokId));
        }
        dfly.cum_stop   = (tp_ws == 1u) ? 0.30f : 0.25f;
        dfly.enable_sam = true;
        if (const char* ct = std::getenv("BE_DFLY_CONF_THRESH")) {
            const float v = std::strtof(ct, nullptr);
            if (std::isfinite(v) && v >= 0.0f && v <= 1.0f) dfly.conf_thresh = v;
        }
        if (const char* cs = std::getenv("BE_DFLY_CUM_STOP")) {
            const float v = std::strtof(cs, nullptr);
            if (std::isfinite(v) && v >= 0.0f && v <= 1.0f) dfly.cum_stop = v;
        }
        if (const char* sm = std::getenv("BE_DFLY_SAM")) {
            dfly.enable_sam = (std::atoi(sm) != 0);
        }

        /* Helper: dequant any supported BeMatrix codec (BF16, JANG Affine, MXFP8, Block-FP8, FP4_MICRO,
         * NF4, BF12) to temporary GPU BF16 -> pack into fast INT4-g32 DP4A & immediately free temp + originals! */
        auto materialize_bf16 = [&](const BeMatrix& m, __nv_bfloat16*& d_owned, const __nv_bfloat16*& out_p) -> bool {
            d_owned = nullptr;
            out_p   = nullptr;
            if (!m.d_w || m.d_bias != nullptr || m.d_signs != nullptr || m.N == 0u || (m.K & 31u) != 0u) return false;
            if (m.kind == MAT_BF16) {
                out_p = reinterpret_cast<const __nv_bfloat16*>(m.d_w);
                return true;
            }
            const bool can_deq =
                (m.kind == MAT_JANG_AFFINE && m.d_s != nullptr && m.d_b != nullptr && m.gs > 0u) ||
                (m.kind == MAT_MXFP8 && m.d_s != nullptr) ||
                (m.kind == MAT_BLOCK_FP8 && m.d_s != nullptr && m.bits > 0u && m.gs > 0u) ||
                (m.kind == MAT_FP4_MICRO && m.d_s != nullptr) ||
                (m.kind == MAT_NF4 && m.d_s != nullptr && m.d_b != nullptr && m.gs > 0u) ||
                (m.kind == MAT_BF12 && (m.K & 7u) == 0u) ||
                (m.kind == MAT_EXL3 && ((m.K & 127u) == 0u) && ((m.exl3_n_pad & 127u) == 0u));
            if (!can_deq) return false;
            const size_t elems = static_cast<size_t>(m.N) * m.K;
            if (cudaMalloc(&d_owned, elems * sizeof(__nv_bfloat16)) != cudaSuccess || !d_owned) {
                d_owned = nullptr;
                return false;
            }
            if (m.kind == MAT_EXL3) {
                if (bloodengine::spark::exl3::launch_exl3_decode_tile_bf16(
                        reinterpret_cast<const uint16_t*>(m.d_w),
                        m.d_exl3_su, m.d_exl3_sv, d_owned,
                        m.exl3_n_pad, m.K, 0u, m.N, m.bits, m.exl3_variant,
                        e->stream, false) != cudaSuccess) {
                    cudaFree(d_owned);
                    d_owned = nullptr;
                    return false;
                }
            } else if (m.kind == MAT_JANG_AFFINE) {
                const bool vec8 = (m.bits == 4u || m.bits == 2u || m.bits == 8u) && ((m.K & 7u) == 0u) && ((m.gs & 7u) == 0u);
                const size_t tot = vec8 ? (static_cast<size_t>(m.N) * (m.K >> 3u)) : elems;
                k_eng_dequant_affine_to_bf16<<<static_cast<unsigned>((tot + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                    reinterpret_cast<const uint32_t*>(m.d_w),
                    reinterpret_cast<const __nv_bfloat16*>(m.d_s),
                    reinterpret_cast<const __nv_bfloat16*>(m.d_b),
                    d_owned, m.N, m.K, m.bits, m.gs, m.wpr);
            } else if (m.kind == MAT_MXFP8) {
                k_eng_dequant_mxfp8_to_bf16<<<static_cast<unsigned>((elems + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                    reinterpret_cast<const uint8_t*>(m.d_w), reinterpret_cast<const uint8_t*>(m.d_s),
                    d_owned, m.N, m.K);
            } else if (m.kind == MAT_BLOCK_FP8) {
                k_eng_dequant_block_fp8_to_bf16<<<static_cast<unsigned>((elems + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                    reinterpret_cast<const uint8_t*>(m.d_w), reinterpret_cast<const float*>(m.d_s),
                    d_owned, m.N, m.K, m.bits, m.gs, 0u);
            } else if (m.kind == MAT_FP4_MICRO) {
                k_eng_dequant_fp4_micro_to_bf16<<<static_cast<unsigned>((elems + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                    reinterpret_cast<const uint32_t*>(m.d_w), reinterpret_cast<const uint8_t*>(m.d_s),
                    d_owned, m.N, m.K, m.bits, m.global_mult);
            } else if (m.kind == MAT_NF4) {
                k_eng_dequant_nf4_to_bf16<<<static_cast<unsigned>((elems + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                    reinterpret_cast<const uint32_t*>(m.d_w),
                    reinterpret_cast<const __nv_bfloat16*>(m.d_s),
                    reinterpret_cast<const float*>(m.d_b), d_owned, m.N, m.K, m.gs);
            } else if (m.kind == MAT_BF12) {
                const size_t tot_g = static_cast<size_t>(m.N) * (m.K >> 3u);
                k_eng_dequant_bf12_to_bf16<<<static_cast<unsigned>((tot_g + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                    reinterpret_cast<const uint32_t*>(m.d_w), d_owned, m.N, m.K);
            }
            out_p = d_owned;
            return true;
        };

        auto pack_dfly_i4 = [&](BeMatrix* const* mats, uint32_t np, uint32_t K_full, uint32_t k_off, uint32_t k_loc,
                                hy::Hy41Int4G32Weight& out, bool free_orig) -> bool {
            if (!use_dfly_i4 || np == 0u || np > 3u) return false;
            __nv_bfloat16* owned[3] = {nullptr, nullptr, nullptr};
            const __nv_bfloat16* sp[3] = {nullptr, nullptr, nullptr};
            uint32_t sn[3] = {0u, 0u, 0u};
            bool ok = true;
            for (uint32_t i = 0u; i < np; ++i) {
                if (!mats[i] || mats[i]->K != K_full || !materialize_bf16(*mats[i], owned[i], sp[i])) {
                    ok = false;
                    break;
                }
                sn[i] = mats[i]->N;
            }
            if (ok) {
                ok = hy::build_hy41_int4g32_concat_gpu(sp, sn, np, K_full, k_off, k_loc, out, e->stream);
                cudaStreamSynchronize(e->stream);
            }
            for (uint32_t i = 0u; i < np; ++i) {
                if (owned[i]) cudaFree(owned[i]);
            }
            if (!ok) {
                out.free_gpu();
                return false;
            }
            const uint64_t i4_b = static_cast<uint64_t>(out.N) * (out.K >> 1u) +
                                  static_cast<uint64_t>(out.N) * (out.K >> 5u) * sizeof(__half);
            tot_bytes += i4_b;
            if (free_orig) {
                for (uint32_t i = 0u; i < np; ++i) {
                    const uint64_t ob = mats[i]->bytes;
                    mats[i]->free_gpu();
                    tot_bytes = (tot_bytes >= ob) ? (tot_bytes - ob) : 0ULL;
                }
            }
            return true;
        };

        /* 1. `mtp_fusion` (`enorm`, `hnorm`, `eh_proj [D, 2*D]`, `gate0..2`) */
        std::string fp;
        for (const std::string& cand : {dl_pfx + "mtp_fusion", mpref + "mtp_fusion", mpref + "dfly_mtp_fusion",
                                        mpref + "dfly.mtp_fusion", mpref + "dfly_fusion",
                                        mpref + "dfly_layers.mtp_fusion"}) {
            if (has_any_matrix(ts, cand + ".eh_proj") || has_any_matrix(ts, cand + ".proj") ||
                has_any_matrix(ts, cand + ".fc")) {
                fp = cand;
                break;
            }
        }
        if (!fp.empty()) {
            const std::string epn = has_any_matrix(ts, fp + ".eh_proj") ? (fp + ".eh_proj")
                                  : (has_any_matrix(ts, fp + ".proj") ? (fp + ".proj") : (fp + ".fc"));
            if (load_vec_f32_any(ts, {fp + ".enorm.weight", fp + ".embed_norm.weight", fp + ".enorm"},
                                 &dfly.d_enorm, nullptr, &tot_bytes) &&
                load_vec_f32_any(ts, {fp + ".hnorm.weight", fp + ".hidden_norm.weight", fp + ".hnorm"},
                                 &dfly.d_hnorm, nullptr, &tot_bytes) &&
                load_matrix(ts, epn, hidden_size, 2u * hidden_size, 0u, 0u, 1u, wmode, dfly.eh_proj, tot_bytes, true)) {
                dfly.has_fusion = true;
                (void)load_vec_f32_broadcast(ts, {fp + ".gate0", fp + ".gate0.weight", fp + ".gates.0",
                                                  fp + ".alpha_0", fp + ".gate"}, hidden_size, &dfly.d_gate0, tot_bytes);
                if (!dfly.d_gate0) {
                    std::vector<float> ones(hidden_size, 1.0f);
                    cudaMalloc(&dfly.d_gate0, hidden_size * sizeof(float));
                    cudaMemcpy(dfly.d_gate0, ones.data(), hidden_size * sizeof(float), cudaMemcpyHostToDevice);
                    tot_bytes += hidden_size * sizeof(float);
                }
                const bool g1 = load_vec_f32_broadcast(ts, {fp + ".gate1", fp + ".gate1.weight", fp + ".gates.1",
                                                            fp + ".alpha_1"}, hidden_size, &dfly.d_gate1, tot_bytes);
                const bool g2 = load_vec_f32_broadcast(ts, {fp + ".gate2", fp + ".gate2.weight", fp + ".gates.2",
                                                            fp + ".alpha_2"}, hidden_size, &dfly.d_gate2, tot_bytes);
                dfly.fuse012 = (g1 && g2);
                if (use_dfly_i4) {
                    BeMatrix* mp[1] = {&dfly.eh_proj};
                    if (pack_dfly_i4(mp, 1u, dfly.eh_proj.K, 0u, dfly.eh_proj.K, dfly.eh_proj_i4, true)) {
                        hy41_relocate_i4(dfly.eh_proj_i4, e->stream);
                    }
                }
            }
        }

        /* 2. 5 DFly2.1 MLA + Dense MLP (`9216`) layers (TP=1/2/3/4 balanced heads & inter!) */
        dfly.layers.resize(n_df);
        dfly.max_inter_loc = 0u;
        for (uint32_t dl = 0u; dl < n_df; ++dl) {
            DflyLayer& DL = dfly.layers[dl];
            const std::string dlp = dl_pfx + std::to_string(dl);
            const std::string dap = dlp + ".self_attn";
            const std::string dmp = dlp + ".mlp";

            if (!load_vec_f32_any(ts, {dlp + ".input_layernorm.weight"}, &DL.d_in_norm, nullptr, &tot_bytes) ||
                !load_vec_f32_any(ts, {dlp + ".post_attention_layernorm.weight"}, &DL.d_post_attn_norm, nullptr, &tot_bytes) ||
                !load_matrix(ts, dap + ".q_a_proj", hy::kQLoraRank, hidden_size, 0u, 0u, 1u, wmode, DL.q_a_proj, tot_bytes) ||
                !load_vec_f32_any(ts, {dap + ".q_a_layernorm.weight"}, &DL.d_q_a_norm, nullptr, &tot_bytes) ||
                !hy41_load_mat_slice(ts, dap + ".q_b_proj", dfly.h_start * hy::kQkHeadDim, dfly.h_loc * hy::kQkHeadDim,
                                     hy::kQLoraRank, 0u, hy::kQLoraRank, wmode, DL.q_b_proj, tot_bytes, true, tp_rank) ||
                !load_matrix(ts, dap + ".kv_a_proj_with_mqa", hy::kKvADim, hidden_size, 0u, 0u, 1u, wmode, DL.kv_a_proj, tot_bytes) ||
                !load_vec_f32_any(ts, {dap + ".kv_a_layernorm.weight"}, &DL.d_kv_a_norm, nullptr, &tot_bytes) ||
                !load_kv_b_to_uk_uv(ts, dap + ".kv_b_proj", hy::kDflyHeads, tp_rank, tp_ws, use_fp8_ukuv,
                                    &DL.d_w_uk_bf16, &DL.d_w_uv_bf16, &DL.d_w_uk_fp8, &DL.d_w_uk_sc,
                                    &DL.d_w_uv_fp8, &DL.d_w_uv_sc, tot_bytes, e->stream) ||
                !hy41_load_mat_slice(ts, dap + ".o_proj", 0u, hidden_size,
                                     hy::kDflyHeads * hy::kVHeadDim, dfly.h_start * hy::kVHeadDim, dfly.h_loc * hy::kVHeadDim,
                                     wmode, DL.o_proj, tot_bytes, true, tp_rank)) {
                fprintf(stderr, "[Hy41] Warning: DFly2.1 layer %u MLA load failed; disabling native DFly2.1\n", dl);
                free_dfly();
                return;
            }
            if (has_any_matrix(ts, dap + ".linear_gate")) {
                if (hy41_load_mat_slice(ts, dap + ".linear_gate", dfly.h_start * hy::kVHeadDim, dfly.h_loc * hy::kVHeadDim,
                                        hidden_size, 0u, hidden_size, wmode, DL.linear_gate, tot_bytes, true, tp_rank)) {
                    DL.has_linear_gate = true;
                }
            }
            if (ts.has(dap + ".learnable_sink_param")) {
                (void)load_vec_f32(ts, dap + ".learnable_sink_param", &DL.d_sinks, nullptr, &tot_bytes,
                                   dfly.h_start, dfly.h_loc);
            }
            (void)load_vec_f32_any(ts, {dap + ".post_proj_norm.weight", dlp + ".post_proj_norm.weight"},
                                   &DL.d_post_proj_norm, nullptr, &tot_bytes);

            uint32_t d_inter = hy::kDflyInter;
            if (const TensorEntry* gt = ts.get(dmp + ".gate_proj.weight")) {
                if (gt->shape.size() == 2 && gt->shape[0] > 0) d_inter = static_cast<uint32_t>(gt->shape[0]);
            } else if (const TensorEntry* gt = ts.get(dmp + ".gate_proj.weight_packed")) {
                if (gt->shape.size() == 2 && gt->shape[0] > 0) d_inter = static_cast<uint32_t>(gt->shape[0]);
            } else if (const TensorEntry* gt = ts.get(dmp + ".gate_proj.tq2_packed")) {
                if (gt->shape.size() == 2 && gt->shape[0] > 0) d_inter = static_cast<uint32_t>(gt->shape[0]);
            } else if (const TensorEntry* gt = ts.get(dmp + ".gate_proj.trellis")) {
                if (gt->shape.size() == 3 && gt->shape[1] > 0) d_inter = static_cast<uint32_t>(gt->shape[1] * 16ULL);
            } else if (const TensorEntry* gt = ts.get(dmp + ".gate_up_proj.weight")) {
                if (gt->shape.size() == 2 && gt->shape[0] > 0) d_inter = static_cast<uint32_t>(gt->shape[0] / 2ULL);
            }
            uint32_t dl_i_start = 0u;
            const uint32_t dl_i_align = ((d_inter % 128u) == 0u) ? 128u : 1u;
            if (!bloodengine::spark::hy41_rt::hy41_tp_partition(d_inter, dl_i_align, tp_rank, tp_ws, dl_i_start, DL.inter_loc)) {
                free_dfly();
                return;
            }
            dfly.max_inter_loc = std::max(dfly.max_inter_loc, DL.inter_loc);

            bool mlp_ok = false;
            if (has_any_matrix(ts, dmp + ".gate_up_proj")) {
                mlp_ok = hy41_load_mat_slice(ts, dmp + ".gate_up_proj", dl_i_start, DL.inter_loc, hidden_size, 0u, hidden_size, wmode, DL.gate_proj, tot_bytes, false, tp_rank) &&
                         hy41_load_mat_slice(ts, dmp + ".gate_up_proj", d_inter + dl_i_start, DL.inter_loc, hidden_size, 0u, hidden_size, wmode, DL.up_proj,   tot_bytes, false, tp_rank) &&
                         hy41_load_mat_slice(ts, dmp + ".down_proj", 0u, hidden_size, d_inter, dl_i_start, DL.inter_loc, wmode, DL.down_proj, tot_bytes, false, tp_rank);
            } else {
                mlp_ok = hy41_load_mat_slice(ts, dmp + ".gate_proj", dl_i_start, DL.inter_loc, hidden_size, 0u, hidden_size, wmode, DL.gate_proj, tot_bytes, false, tp_rank) &&
                         hy41_load_mat_slice(ts, dmp + ".up_proj",   dl_i_start, DL.inter_loc, hidden_size, 0u, hidden_size, wmode, DL.up_proj,   tot_bytes, false, tp_rank) &&
                         hy41_load_mat_slice(ts, dmp + ".down_proj", 0u, hidden_size, d_inter, dl_i_start, DL.inter_loc, wmode, DL.down_proj, tot_bytes, false, tp_rank);
            }
            if (mlp_ok && DL.gate_proj.kind == MAT_EXL3 && DL.up_proj.kind == MAT_EXL3 && DL.gate_proj.K == DL.up_proj.K) {
                DL.exl3_gu_same_su = hy41_vec_f32_equal_gpu(DL.gate_proj.d_exl3_su, DL.up_proj.d_exl3_su, DL.gate_proj.K, e->stream);
            }
            if (!mlp_ok) {
                fprintf(stderr, "[Hy41] Warning: DFly2.1 layer %u MLP load failed; disabling native DFly2.1\n", dl);
                free_dfly();
                return;
            }
            (void)load_vec_f32_any(ts, {dmp + ".post_fc2_norm.weight", dlp + ".post_fc2_norm.weight"},
                                   &DL.d_post_mlp_norm, nullptr, &tot_bytes);

            /* Wave 6B / 18G: Quantize ANY-codec (BF16 / JANG Affine / MXFP8 / FP8 / NVFP4) DFly2.1 layer
             * projections to fast INT4-g32 DP4A & immediately free originals (2x less DRAM + fused qkvl/gu)! */
            if (use_dfly_i4) {
                {
                    BeMatrix* mp[3] = {&DL.q_a_proj, &DL.kv_a_proj, DL.has_linear_gate ? &DL.linear_gate : nullptr};
                    if (pack_dfly_i4(mp, DL.has_linear_gate ? 3u : 2u, hidden_size, 0u, hidden_size, DL.qkvl_i4, true)) {
                        hy41_relocate_i4(DL.qkvl_i4, e->stream);
                    }
                }
                {
                    BeMatrix* mp[1] = {&DL.q_b_proj};
                    if (pack_dfly_i4(mp, 1u, DL.q_b_proj.K, 0u, DL.q_b_proj.K, DL.q_b_i4, true)) {
                        hy41_relocate_i4(DL.q_b_i4, e->stream);
                    }
                }
                {
                    BeMatrix* mp[1] = {&DL.o_proj};
                    if (pack_dfly_i4(mp, 1u, DL.o_proj.K, 0u, DL.o_proj.K, DL.o_proj_i4, true)) {
                        hy41_relocate_i4(DL.o_proj_i4, e->stream);
                    }
                }
                {
                    BeMatrix* mp[2] = {&DL.gate_proj, &DL.up_proj};
                    if (pack_dfly_i4(mp, 2u, hidden_size, 0u, hidden_size, DL.gu_i4, true)) {
                        hy41_relocate_i4(DL.gu_i4, e->stream);
                    }
                }
                {
                    BeMatrix* mp[1] = {&DL.down_proj};
                    if (pack_dfly_i4(mp, 1u, DL.down_proj.K, 0u, DL.down_proj.K, DL.dn_i4, true)) {
                        hy41_relocate_i4(DL.dn_i4, e->stream);
                    }
                }
            }
        }

        /* 3. DFly2.1 `final_norm` (`model.dfly_layers.final_norm.weight` FIRST — never silently miss!) */
        (void)load_vec_f32_any(ts, {dl_pfx + "final_norm.weight", dl_pfx + "norm.weight",
                                    mpref + "dfly_final_norm.weight", mpref + "dfly_norm.weight",
                                    mpref + "dfly.final_norm.weight", mpref + "dfly.norm.weight",
                                    mpref + "final_norm.weight"},
                               &dfly.d_final_norm, nullptr, &tot_bytes);

        /* 4. Optional `logit_correction` (`hidden_norm`, `embed_norm`, MLP `6144 -> 3072 -> 128`, `vocab_proj`/`out_proj`, `slot_scale`) */
        std::string lcp;
        for (const std::string& cand : {dl_pfx + "logit_correction", mpref + "logit_correction",
                                        mpref + "dfly_logit_correction",
                                        mpref + "dfly.logit_correction", mpref + "dfly_layers.logit_correction"}) {
            if (ts.has(cand + ".hidden_norm.weight") || ts.has(cand + ".h_norm.weight")) {
                lcp = cand;
                break;
            }
        }
        if (!lcp.empty()) {
            const bool norms_ok =
                load_vec_f32_any(ts, {lcp + ".hidden_norm.weight", lcp + ".h_norm.weight"}, &dfly.d_lc_hnorm, nullptr, &tot_bytes) &&
                load_vec_f32_any(ts, {lcp + ".embed_norm.weight",  lcp + ".e_norm.weight"}, &dfly.d_lc_enorm, nullptr, &tot_bytes);
            if (norms_ok) {
                auto probe_rows = [&](const std::string& pfx, uint32_t def_n) -> uint32_t {
                    if (const TensorEntry* te = ts.get(pfx + ".trellis")) {
                        if (te->shape.size() == 3 && te->shape[1] > 0) return static_cast<uint32_t>(te->shape[1] * 16ULL);
                    }
                    for (const char* sfx : {".weight", ".weight_packed", ".tq2_packed", ".jt_packed"}) {
                        if (const TensorEntry* te = ts.get(pfx + sfx)) {
                            if (te->shape.size() >= 2 && te->shape[0] > 0) return static_cast<uint32_t>(te->shape[0]);
                        }
                    }
                    return def_n;
                };

                bool body_ok = false;
                if (has_any_matrix(ts, lcp + ".gate_proj") && has_any_matrix(ts, lcp + ".up_proj") &&
                    has_any_matrix(ts, lcp + ".down_proj")) {
                    dfly.lc_inter     = probe_rows(lcp + ".gate_proj", hy::kDflyLcInter);
                    dfly.lc_rank      = probe_rows(lcp + ".down_proj", hy::kDflyLcRank);
                    dfly.lc_is_swiglu = true;
                    body_ok = load_matrix(ts, lcp + ".gate_proj", dfly.lc_inter, 2u * hidden_size, 0u, 0u, 1u, wmode, dfly.lc_gate_proj, tot_bytes) &&
                              load_matrix(ts, lcp + ".up_proj",   dfly.lc_inter, 2u * hidden_size, 0u, 0u, 1u, wmode, dfly.lc_up_proj,   tot_bytes) &&
                              load_matrix(ts, lcp + ".down_proj", dfly.lc_rank,  dfly.lc_inter,    0u, 0u, 1u, wmode, dfly.lc_down_proj, tot_bytes);
                } else {
                    std::string p1, p2;
                    for (const char* c1 : {".fc1", ".in_proj", ".proj1", ".w1", ".mlp.0"}) {
                        if (has_any_matrix(ts, lcp + c1)) { p1 = lcp + c1; break; }
                    }
                    for (const char* c2 : {".fc2", ".feat_proj", ".bottleneck", ".proj2", ".w2", ".mlp.2", ".down_proj"}) {
                        if (has_any_matrix(ts, lcp + c2)) { p2 = lcp + c2; break; }
                    }
                    if (!p1.empty() && !p2.empty()) {
                        dfly.lc_inter     = probe_rows(p1, hy::kDflyLcInter);
                        dfly.lc_rank      = probe_rows(p2, hy::kDflyLcRank);
                        dfly.lc_is_swiglu = false;
                        body_ok = load_matrix(ts, p1, dfly.lc_inter, 2u * hidden_size, 0u, 0u, 1u, wmode, dfly.lc_gate_proj, tot_bytes) &&
                                  load_matrix(ts, p2, dfly.lc_rank,  dfly.lc_inter,    0u, 0u, 1u, wmode, dfly.lc_down_proj, tot_bytes);
                    }
                }

                if (body_ok) {
                    /* Output head: direct vocab projection `[V, lc_rank]` OR hidden delta `[D, lc_rank]` */
                    std::string pout;
                    for (const char* co : {".vocab_proj", ".lm_proj", ".out_proj", ".head", ".delta_lm_head", ".hidden_proj"}) {
                        if (has_any_matrix(ts, lcp + co)) {
                            pout = lcp + co;
                            break;
                        }
                    }
                    if (pout.empty() && !dfly.lc_is_swiglu && has_any_matrix(ts, lcp + ".up_proj")) {
                        pout = lcp + ".up_proj";
                    }
                    if (!pout.empty()) {
                        const uint32_t out_n = probe_rows(pout, vocab_size);
                        if (out_n == vocab_size) {
                            dfly.lc_has_vocab = true;
                            bool lc_sh = false;
                            if (e->lm_head_sharded_b16 && tp_ws > 1u) {
                                dfly.has_lc = hy41_load_vocab_b16(ts, pout, vocab_size, dfly.lc_rank,
                                                                  tp_rank, tp_ws, dfly.lc_out_proj, lc_sh, tot_bytes);
                            } else {
                                dfly.has_lc = load_matrix(ts, pout, vocab_size, dfly.lc_rank,
                                                          0u, 0u, 1u, 0u, dfly.lc_out_proj, tot_bytes, false);
                            }
                        } else if (out_n == hidden_size) {
                            dfly.lc_has_vocab = false;
                            dfly.has_lc = load_matrix(ts, pout, hidden_size, dfly.lc_rank,
                                                      0u, 0u, 1u, 0u, dfly.lc_out_proj, tot_bytes, false);
                        }
                    }
                }
                if (dfly.has_lc) {
                    (void)load_vec_f32_any(ts, {lcp + ".slot_scale", lcp + ".slot_scales",
                                                lcp + ".scale", lcp + ".alpha"},
                                           &dfly.d_lc_slot_scale, nullptr, &tot_bytes);
                    if (dfly.lc_has_vocab && dfly.lc_out_proj.kind == MAT_BF16 && dfly.lc_rank <= 512u) {
                        const uint32_t vn = dfly.lc_out_proj.N;
                        if (cudaMalloc(&dfly.d_lc_out_row_l2, static_cast<size_t>(vn) * sizeof(float)) == cudaSuccess) {
                            hy::launch_hy41_bf16_row_l2(
                                reinterpret_cast<const __nv_bfloat16*>(dfly.lc_out_proj.d_w),
                                dfly.d_lc_out_row_l2, vn, dfly.lc_rank, e->stream);
                            cudaStreamSynchronize(e->stream);
                            tot_bytes += static_cast<size_t>(vn) * sizeof(float);
                        }
                    }
                    /* Quantize ANY-codec lc_gate_proj, lc_up_proj & lc_down_proj -> INT4-g32 (default: fastest + highest acc_len!) or FP8-g32 (BE_DFLY_LC_FP8=1) */
                    if (dfly.lc_is_swiglu && dfly.lc_has_vocab &&
                        !dfly.lc_gate_proj.d_bias && !dfly.lc_up_proj.d_bias &&
                        ((hidden_size & 31u) == 0u) && dfly.d_lc_out_row_l2 != nullptr) {
                        const char* lc_fp8_env = std::getenv("BE_DFLY_LC_FP8");
                        const bool prefer_lc_fp8 = (lc_fp8_env && lc_fp8_env[0] != '0');
                        bool lc_i4_ok = false;
                        if (use_dfly_i4 && !prefer_lc_fp8 && !dfly.lc_down_proj.d_bias && ((dfly.lc_inter & 31u) == 0u)) {
                            BeMatrix* gu_m[2] = {&dfly.lc_gate_proj, &dfly.lc_up_proj};
                            BeMatrix* dn_m[1] = {&dfly.lc_down_proj};
                            if (pack_dfly_i4(gu_m, 2u, 2u * hidden_size, 0u, hidden_size, dfly.lc_gu_h_i4, false) &&
                                pack_dfly_i4(gu_m, 2u, 2u * hidden_size, hidden_size, hidden_size, dfly.lc_gu_e_i4, true) &&
                                pack_dfly_i4(dn_m, 1u, dfly.lc_inter, 0u, dfly.lc_inter, dfly.lc_down_i4, true)) {
                                lc_i4_ok = true;
                            } else {
                                dfly.lc_gu_h_i4.free_gpu(); dfly.lc_gu_e_i4.free_gpu(); dfly.lc_down_i4.free_gpu();
                            }
                        }
                        if (!lc_i4_ok && dfly.lc_gate_proj.kind == MAT_BF16 && dfly.lc_up_proj.kind == MAT_BF16) {
                            const size_t elems = static_cast<size_t>(dfly.lc_inter) * 2ULL * hidden_size;
                            const size_t sc_b  = (elems >> 5u) * sizeof(__nv_bfloat16);
                            if (cudaMalloc(&dfly.d_lc_gate_fp8, elems) == cudaSuccess &&
                                cudaMalloc(&dfly.d_lc_gate_sc,  sc_b)  == cudaSuccess &&
                                cudaMalloc(&dfly.d_lc_up_fp8,   elems) == cudaSuccess &&
                                cudaMalloc(&dfly.d_lc_up_sc,    sc_b)  == cudaSuccess) {
                                hy::launch_hy41_quant_bf16_to_fp8_g32(
                                    reinterpret_cast<const __nv_bfloat16*>(dfly.lc_gate_proj.d_w),
                                    dfly.d_lc_gate_fp8, dfly.d_lc_gate_sc, elems, e->stream);
                                hy::launch_hy41_quant_bf16_to_fp8_g32(
                                    reinterpret_cast<const __nv_bfloat16*>(dfly.lc_up_proj.d_w),
                                    dfly.d_lc_up_fp8, dfly.d_lc_up_sc, elems, e->stream);
                                cudaStreamSynchronize(e->stream);
                                dfly.lc_gate_proj.free_gpu();
                                dfly.lc_up_proj.free_gpu();
                            } else {
                                if (dfly.d_lc_gate_fp8) { cudaFree(dfly.d_lc_gate_fp8); dfly.d_lc_gate_fp8 = nullptr; }
                                if (dfly.d_lc_gate_sc)  { cudaFree(dfly.d_lc_gate_sc);  dfly.d_lc_gate_sc  = nullptr; }
                                if (dfly.d_lc_up_fp8)   { cudaFree(dfly.d_lc_up_fp8);   dfly.d_lc_up_fp8   = nullptr; }
                                if (dfly.d_lc_up_sc)    { cudaFree(dfly.d_lc_up_sc);    dfly.d_lc_up_sc    = nullptr; }
                            }
                        }
                    }
                }
            }
        }

            /* 4b. Draft-only INT4-g32 (default on TP=1: 0.90ms + exact BF16 top-K rescore in lc_final!) or FP8-g32 (BE_DFLY_LM_FP8=1) */
            {
                const char* bf_lm_env  = std::getenv("BE_DFLY_BF16_LM");
                const char* fp8_lm_env = std::getenv("BE_DFLY_LM_FP8");
                const bool want_q_lm   = !(bf_lm_env && bf_lm_env[0] == '1');
                BeMatrix& head = e->tie_embeddings ? e->embed_tokens : e->lm_head;
                const bool force_fp8 = (fp8_lm_env && fp8_lm_env[0] != '0');
                if (want_q_lm && !head.d_bias && head.d_w != nullptr &&
                    head.K == hidden_size && ((hidden_size & 31u) == 0u) && head.N > 0u) {
                    bool built_i4_lm = false;
                    if (use_dfly_i4 && !force_fp8) {
                        BeMatrix* hm[1] = {&head};
                        built_i4_lm = pack_dfly_i4(hm, 1u, head.K, 0u, head.K, dfly.lm_head_i4, false);
                    }
                    if (!built_i4_lm && head.kind == MAT_BF16 && ((hidden_size & 511u) == 0u)) {
                        const size_t elems = static_cast<size_t>(head.N) * head.K;
                        const size_t sc_b  = (elems >> 5u) * sizeof(__nv_bfloat16);
                        if (cudaMalloc(&dfly.d_lm_fp8, elems) == cudaSuccess &&
                            cudaMalloc(&dfly.d_lm_sc,  sc_b)  == cudaSuccess) {
                            hy::launch_hy41_quant_bf16_to_fp8_g32(
                                reinterpret_cast<const __nv_bfloat16*>(head.d_w),
                                dfly.d_lm_fp8, dfly.d_lm_sc, elems, e->stream);
                            cudaStreamSynchronize(e->stream);
                            dfly.lm_fp8_n = head.N;
                            tot_bytes += elems + sc_b;
                        } else {
                            if (dfly.d_lm_fp8) { cudaFree(dfly.d_lm_fp8); dfly.d_lm_fp8 = nullptr; }
                            if (dfly.d_lm_sc)  { cudaFree(dfly.d_lm_sc);  dfly.d_lm_sc  = nullptr; }
                        }
                    }
                }
            }

        /* 5. Optional `confidence_head` (`model.dfly_layers.confidence_head.*` FIRST!) */
        for (const std::string& cp : {dl_pfx + "confidence_head",
                                      mpref + "confidence_head", mpref + "dfly_confidence_head",
                                      mpref + "dfly.confidence_head", lcp.empty() ? std::string() : (lcp + ".confidence_head")}) {
            if (cp.empty()) continue;
            uint32_t cw_len = 0u;
            if (load_vec_f32_any(ts, {cp + ".proj.weight", cp + ".linear.weight", cp + ".weight"},
                                 &dfly.d_conf_w, &cw_len, &tot_bytes)) {
                if (cw_len == hidden_size + dfly.lc_rank && dfly.has_lc) {
                    dfly.conf_lc_rank = dfly.lc_rank;
                    dfly.has_conf = true;
                } else if (cw_len == hidden_size) {
                    dfly.conf_lc_rank = 0u;
                    dfly.has_conf = true;
                } else {
                    cudaFree(dfly.d_conf_w);
                    dfly.d_conf_w = nullptr;
                }
                if (dfly.has_conf) {
                    (void)load_vec_f32_any(ts, {cp + ".proj.bias", cp + ".linear.bias", cp + ".bias"},
                                           &dfly.d_conf_b, nullptr, &tot_bytes);
                    break;
                }
            }
        }

        if (!alloc_dfly_scratch()) {
            free_dfly();
            return;
        }
        dfly.loaded = true;
        if (tp_rank == 0u) {
            const bool any_i4 = !dfly.layers.empty() && dfly.layers[0].qkvl_i4.valid();
            fprintf(stderr, "[Hy41] Loaded Native DFly2.1 drafter (%u MLA+MLP layers, int4_g32=%u, lm_i4=%u, lc_i4=%u, fuse012=%u, final_norm=%u, logit_corr=%u, lc_prune=%u, conf_head=%u)\n",
                    dfly.num_layers, any_i4 ? 1u : 0u, dfly.lm_head_i4.valid() ? 1u : 0u,
                    dfly.lc_gu_h_i4.valid() ? 1u : 0u, dfly.fuse012 ? 1u : 0u, dfly.d_final_norm ? 1u : 0u,
                    dfly.has_lc ? 1u : 0u, dfly.d_lc_out_row_l2 ? 1u : 0u, dfly.has_conf ? 1u : 0u);
        }
    }

    /* 0-ULP Bit-Exact Deterministic 3D MoE Forward for EXL3 / JANGH2 / JANG_4M / JANGT (M=1..16 + M>=17 zero-atomic!) */
    void run_moe3d_forward_hy41_det(
        be_engine* e,
        const BeMatrix& router, const float* d_router_bias,
        const Moe3DProj& gate, const Moe3DProj& up, const Moe3DProj& down,
        const float* d_x_in, const float* d_router_in, float* d_y_out,
        uint32_t M,
        float** d_down_exp_max_slot = nullptr,
        const float* d_gate_amax = nullptr,
        const float* d_up_amax   = nullptr,
        const float* d_down_amax = nullptr)
    {
        namespace hy = bloodengine::spark::hy41;
        namespace m3 = bloodengine::spark::moe3d;

        /* Native GPU MOE3D_EXL3 dispatch (1.5/2.5/3.0/4.0+ bpw, 0 CPU dequant, 0-ULP Law-7 M=1..16!) */
        if (gate.kind == m3::MOE3D_EXL3 && up.kind == m3::MOE3D_EXL3 && down.kind == m3::MOE3D_EXL3) {
            const size_t need_lg = static_cast<size_t>(std::max<uint32_t>(M, e->alloc_m_rows)) * num_experts;
            if (need_lg > e->moe_grp_logits_cap) {
                invalidate_graphs();
                if (!spark_ensure_moe_grp_scratch(e, 0u, need_lg, 0u)) return;
            }
            hy41_run_linear(e, router, d_router_in, e->d_moe_grp_logits, M, /*add_bias=*/true);
            if (M <= 16u) {
                const uint32_t K_pad = gate.eff_exl3_k_pad();
                const uint32_t I_pad = gate.eff_exl3_n_pad();
                const bool same_rot  = (up.d_su == gate.d_su) &&
                                       (up.exl3_su_per_expert == gate.exl3_su_per_expert) &&
                                       (up.eff_exl3_k_pad() == K_pad);
                frontier_ensure_moe3d_scratch(
                    e, moe_sc, cap_rg, cap_ru, cap_act, cap_ar, cap_ut, cap_ids,
                    M, top_k, K_pad, I_pad, true, !same_rot, true, false);
                m3::moe3d_ensure_coop_scratch(moe_sc, M, top_k, K_pad, I_pad, down.N);
                m3::launch_moe3d_forward_m1_16(
                    gate, up, down, d_x_in, e->d_moe_grp_logits, d_router_bias, d_y_out, moe_sc,
                    M, num_experts, top_k,
                    m3::ROUTE_SIGMOID_BIAS_TOPK, 0u, 0u, routed_scale,
                    m3::ACT_PRESILU_CLAMP10, clamp_limit, 0u, num_experts,
                    /*pre_routed=*/false, /*enable_pdl=*/true, e->stream);
                e->cur_launches += (M >= 2u) ? 7u : 5u;
            } else {
                (void)run_moe3d_exl3_prefill_gpu(e, gate, up, down, d_x_in, d_router_bias, d_y_out, M);
            }
            return;
        }

        const bool det_supported =
            (gate.kind == m3::MOE3D_JANGH2 || gate.kind == m3::MOE3D_JANGT || gate.kind == m3::MOE3D_AFFINE) &&
            (up.kind   == m3::MOE3D_JANGH2 || up.kind   == m3::MOE3D_JANGT || up.kind   == m3::MOE3D_AFFINE) &&
            (down.kind == m3::MOE3D_JANGH2 || down.kind == m3::MOE3D_JANGT || down.kind == m3::MOE3D_AFFINE);
        if (M <= 16u || !det_supported || (down.N & 3u) != 0u || top_k > 16u || num_experts > 1024u) {
            run_moe3d_forward(
                e, router, d_router_bias, gate, up, down, d_x_in, d_router_in, d_y_out,
                moe_sc, cap_rg, cap_ru, cap_act, cap_ar, cap_ut, cap_ids,
                M, num_experts, top_k,
                m3::ROUTE_SIGMOID_BIAS_TOPK, 0u, 0u, routed_scale,
                m3::ACT_PRESILU_CLAMP10, clamp_limit, 0u, num_experts);
            return;
        }

        /* Ensure full router logits [M, num_experts] and run router once */
        const size_t need_lg = static_cast<size_t>(std::max<uint32_t>(M, e->alloc_m_rows)) * num_experts;
        if (need_lg > e->moe_grp_logits_cap) {
            invalidate_graphs();
            if (!spark_ensure_moe_grp_scratch(e, 0u, need_lg, 0u)) return;
        }
        hy41_run_linear(e, router, d_router_in, e->d_moe_grp_logits, M, /*add_bias=*/true);

        /* Wave 20D Fast Path: Zero-Chunk Single-Pass Blackwell FP8-E4M3 TC Affine 3D MoE Prefill (M >= 17)!
         * Eliminates 4x kDetChunk=512 weight reloads (~340 GB -> ~85 GB) + 2.5x FP8 TC throughput +
         * direct Clamped-SwiGLU->FP8 epilogue + bit-exact deterministic quantized reduction! */
        static const bool affine_fp8_enabled = []() {
            const char* env = std::getenv("BE_HY41_AFFINE_FP8_MOE");
            return !(env && env[0] == '0');
        }();
        const bool use_affine_fp8 =
            affine_fp8_enabled && !e->exact_prefill_parity && (M >= 17u) &&
            (gate.kind == m3::MOE3D_AFFINE) && (up.kind == m3::MOE3D_AFFINE) && (down.kind == m3::MOE3D_AFFINE) &&
            ((gate.K & 127u) == 0u) && ((down.K & 127u) == 0u) && (clamp_limit > 0.0f) &&
            (gate.d_w && gate.d_s && up.d_w && up.d_s && down.d_w && down.d_s) &&
            (gate.E == num_experts) && (up.E == num_experts) && (down.E == num_experts);

        if (use_affine_fp8) {
            const size_t need_mk_full = static_cast<size_t>(M) * top_k;
            (void)frontier_ensure_moe3d_top_ids(moe_sc, cap_ids, need_mk_full);
            if (cap_ids >= need_mk_full && affine_fp8_sc.ensure(M, num_experts, top_k, gate.K, gate.N, down.N)) {
                auto mk_desc = [](const Moe3DProj& p, const float* row_amax) -> hy::Hy41AffineProjDesc {
                    hy::Hy41AffineProjDesc d{};
                    d.d_w        = reinterpret_cast<const uint32_t*>(p.d_w);
                    d.d_s        = reinterpret_cast<const __nv_bfloat16*>(p.d_s);
                    d.d_b        = reinterpret_cast<const __nv_bfloat16*>(p.d_b);
                    d.d_row_amax = row_amax;
                    d.E          = p.E;
                    d.N          = p.N;
                    d.K          = p.K;
                    d.bits       = p.bits;
                    d.gs         = p.gs;
                    d.wpr        = p.eff_wpr();
                    d.row_offset = p.row_offset;
                    d.stride_n   = p.eff_stride_n();
                    return d;
                };
                const hy::Hy41AffineProjDesc dg = mk_desc(gate, d_gate_amax);
                const hy::Hy41AffineProjDesc du = mk_desc(up,   d_up_amax);
                const hy::Hy41AffineProjDesc dd = mk_desc(down, d_down_amax);

                const float* exp_max_ptr = nullptr;
                if (d_down_exp_max_slot != nullptr) {
                    (void)ensure_hy41_exp_max_slot(e, d_down_exp_max_slot, dd);
                    exp_max_ptr = *d_down_exp_max_slot;
                }

                /* Exact FP32 Router across all M tokens in 1 launch */
                m3::k_moe3d_route_batch<<<M, 256, 0, e->stream>>>(
                    e->d_moe_grp_logits, d_router_bias, moe_sc.d_top_ids, moe_sc.d_top_w,
                    M, num_experts, top_k, static_cast<uint32_t>(m3::ROUTE_SIGMOID_BIAS_TOPK),
                    0u, 0u, routed_scale);
                e->cur_launches++;

                e->cur_launches += hy::launch_hy41_affine_fp8_moe_prefill(
                    dg, du, dd, d_x_in, moe_sc.d_top_ids, moe_sc.d_top_w, d_y_out,
                    affine_fp8_sc, M, num_experts, top_k, clamp_limit, exp_max_ptr, e->stream, true);
                return;
            }
        }

        /* Exact-parity fallback chunk size (default 2048u; BE_HY41_DET_CHUNK overrides for A/B validation;
         * gracefully steps down to 512u if zero-atomic down buffer allocation fails on low-VRAM hosts). */
        uint32_t kDetChunk = 2048u;
        if (const char* env_dc = std::getenv("BE_HY41_DET_CHUNK")) {
            const long v = std::strtol(env_dc, nullptr, 10);
            if (v >= 64L && v <= 4096L) kDetChunk = static_cast<uint32_t>(v);
        }
        uint32_t max_mc = std::min<uint32_t>(M, kDetChunk);
        const uint32_t K_in     = gate.K;
        const uint32_t I_loc    = gate.N;
        const uint32_t H_out    = down.N;
        const uint32_t E_loc    = num_experts;

        if (!ensure_hy41_det_scratch(max_mc, H_out)) {
            if (kDetChunk > 512u) {
                kDetChunk = 512u;
                max_mc    = std::min<uint32_t>(M, kDetChunk);
            }
            if (!ensure_hy41_det_scratch(max_mc, H_out)) {
                run_moe3d_forward(
                    e, router, d_router_bias, gate, up, down, d_x_in, d_router_in, d_y_out,
                    moe_sc, cap_rg, cap_ru, cap_act, cap_ar, cap_ut, cap_ids,
                    M, num_experts, top_k,
                    m3::ROUTE_SIGMOID_BIAS_TOPK, 0u, 0u, routed_scale,
                    m3::ACT_PRESILU_CLAMP10, clamp_limit, 0u, num_experts);
                return;
            }
        }

        const bool xg_per_slot = (gate.kind == m3::MOE3D_JANGT) && (gate.d_cs != nullptr || (gate.d_ocol != nullptr && gate.O > 0u));
        const bool xu_per_slot = (up.kind   == m3::MOE3D_JANGT) && (up.d_cs   != nullptr || (up.d_ocol   != nullptr && up.O   > 0u));
        const bool same_rot    = (gate.kind == up.kind) && (
            (gate.kind != m3::MOE3D_JANGT) ||
            (up.d_su == gate.d_su && up.d_cs == gate.d_cs && up.d_ocol == gate.d_ocol && up.O == gate.O));
        const bool need_act_rot = (down.kind == m3::MOE3D_JANGT);
        const bool need_gu_f32  = (gate.kind != up.kind);

        for (uint32_t m0 = 0u; m0 < M; m0 += kDetChunk) {
            const uint32_t mc = std::min<uint32_t>(kDetChunk, M - m0);
            const float*   x_sub = d_x_in + static_cast<size_t>(m0) * K_in;
            const float*   lg_sub = e->d_moe_grp_logits + static_cast<size_t>(m0) * num_experts;
            float*         y_sub = d_y_out + static_cast<size_t>(m0) * H_out;

            if (mc <= 16u) {
                const bool need_rg = (gate.kind == m3::MOE3D_JANGT || gate.kind == m3::MOE3D_JANGH2);
                const bool need_ru = (up.kind   == m3::MOE3D_JANGT || up.kind   == m3::MOE3D_JANGH2);
                const bool need_ar = (down.kind == m3::MOE3D_JANGT || down.kind == m3::MOE3D_JANGH2);
                const bool need_ut = (gate.kind != up.kind);
                frontier_ensure_moe3d_scratch(e, moe_sc, cap_rg, cap_ru, cap_act, cap_ar, cap_ut, cap_ids,
                                              mc, top_k, K_in, I_loc, need_rg, need_ru, need_ar, need_ut);
                m3::moe3d_ensure_coop_scratch(moe_sc, mc, top_k, K_in, I_loc, H_out);
                m3::launch_moe3d_forward_m1_16(
                    gate, up, down, x_sub, lg_sub, d_router_bias, y_sub, moe_sc,
                    mc, num_experts, top_k,
                    m3::ROUTE_SIGMOID_BIAS_TOPK, 0u, 0u, routed_scale,
                    m3::ACT_PRESILU_CLAMP10, clamp_limit, 0u, num_experts,
                    /*pre_routed=*/false, /*enable_pdl=*/false, e->stream);
                e->cur_launches += (mc >= 2u) ? 7u : 5u;
                continue;
            }

            const uint32_t n_mk      = mc * top_k;
            const uint32_t max_tiles = (n_mk / 96u) + ((E_loc < n_mk) ? E_loc : n_mk) + 1u;
            m3::moe3d_ensure_prefill_scratch(moe_sc, mc, E_loc, top_k, K_in, I_loc,
                                             xg_per_slot, !same_rot, xu_per_slot, need_act_rot, need_gu_f32);
            __nv_bfloat16* d_xg_bf16      = moe_sc.d_pf_x_bf16_g;
            __nv_bfloat16* d_xu_bf16_buf  = moe_sc.d_pf_x_bf16_u;
            __nv_bfloat16* d_act_bf16     = moe_sc.d_pf_act_bf16;
            __nv_bfloat16* d_act_rot_bf16 = moe_sc.d_pf_act_rot_bf16;

            /* 1. Exact FP32 Router */
            m3::k_moe3d_route_batch<<<mc, 256, 0, e->stream>>>(
                lg_sub, d_router_bias, moe_sc.d_top_ids, moe_sc.d_top_w,
                mc, num_experts, top_k, static_cast<uint32_t>(m3::ROUTE_SIGMOID_BIAS_TOPK),
                0u, 0u, routed_scale);
            /* 2. Tile Table Builder (BM=96, ascending local_expert slot order!) */
            m3::k_moe3d_build_tiles_bm96<<<1, 256, 0, e->stream>>>(
                moe_sc.d_top_ids, moe_sc.d_top_w,
                moe_sc.d_pf_slot_tok, moe_sc.d_pf_slot_wt, moe_sc.d_pf_slot_le,
                moe_sc.d_pf_tiles, moe_sc.d_pf_counters,
                mc, top_k, E_loc, 0u, E_loc);
            /* 3. Fused Gather + H32/H128 -> Overflow-Free BF16 */
            {
                const uint32_t nr_g = xg_per_slot ? n_mk : mc;
                m3::k_moe3d_gather_all_bf16<<<(nr_g + 3u) >> 2u, 128, 0, e->stream>>>(
                    x_sub, moe_sc.d_pf_slot_tok, moe_sc.d_pf_slot_le, moe_sc.d_pf_counters,
                    gate.d_su, gate.d_cs, gate.d_ocol, d_xg_bf16, moe_sc.d_pf_x_scale_g,
                    mc, K_in, gate.O, static_cast<uint32_t>(gate.kind), xg_per_slot ? 1u : 0u);
            }
            const __nv_bfloat16* d_xu_bf16 = d_xg_bf16;
            const float*         d_xu_sc   = moe_sc.d_pf_x_scale_g;
            if (!same_rot) {
                const uint32_t nr_u = xu_per_slot ? n_mk : mc;
                m3::k_moe3d_gather_all_bf16<<<(nr_u + 3u) >> 2u, 128, 0, e->stream>>>(
                    x_sub, moe_sc.d_pf_slot_tok, moe_sc.d_pf_slot_le, moe_sc.d_pf_counters,
                    up.d_su, up.d_cs, up.d_ocol, d_xu_bf16_buf, moe_sc.d_pf_x_scale_u,
                    mc, K_in, up.O, static_cast<uint32_t>(up.kind), xu_per_slot ? 1u : 0u);
                d_xu_bf16 = d_xu_bf16_buf;
                d_xu_sc   = moe_sc.d_pf_x_scale_u;
                e->cur_launches++;
            }
            /* 4. Grouped Tensor-Core Fused Gate + Up + Clamped SwiGLU */
            const uint32_t do_out_h32 = (down.kind == m3::MOE3D_JANGH2 && (I_loc & 31u) == 0u) ? 1u : 0u;
            const dim3 gu_grid((I_loc + 63u) >> 6u, max_tiles);
            if (gate.kind == up.kind) {
                if (gate.kind == m3::MOE3D_JANGH2) {
                    m3::k_moe3d_grp_gu_jangh2_tc<<<gu_grid, 256, 0, e->stream>>>(
                        gate, up, d_xg_bf16, moe_sc.d_pf_x_scale_g, moe_sc.d_pf_slot_tok, moe_sc.d_pf_tiles, moe_sc.d_pf_counters,
                        d_act_bf16, static_cast<uint32_t>(m3::ACT_PRESILU_CLAMP10), clamp_limit, do_out_h32);
                } else if (gate.kind == m3::MOE3D_JANGT) {
                    if (same_rot) {
                        m3::k_moe3d_grp_gu_jangt_tc<true><<<gu_grid, 256, 0, e->stream>>>(
                            gate, up, d_xg_bf16, moe_sc.d_pf_x_scale_g, d_xu_bf16, d_xu_sc, x_sub,
                            moe_sc.d_pf_slot_tok, moe_sc.d_pf_tiles, moe_sc.d_pf_counters,
                            d_act_bf16, static_cast<uint32_t>(m3::ACT_PRESILU_CLAMP10), clamp_limit, do_out_h32,
                            xg_per_slot ? 1u : 0u, xu_per_slot ? 1u : 0u);
                    } else {
                        m3::k_moe3d_grp_gu_jangt_tc<false><<<gu_grid, 256, 0, e->stream>>>(
                            gate, up, d_xg_bf16, moe_sc.d_pf_x_scale_g, d_xu_bf16, d_xu_sc, x_sub,
                            moe_sc.d_pf_slot_tok, moe_sc.d_pf_tiles, moe_sc.d_pf_counters,
                            d_act_bf16, static_cast<uint32_t>(m3::ACT_PRESILU_CLAMP10), clamp_limit, do_out_h32,
                            xg_per_slot ? 1u : 0u, xu_per_slot ? 1u : 0u);
                    }
                } else if (gate.bits == 4u && up.bits == 4u) {
                    m3::k_moe3d_grp_gu_affine_tc<4><<<gu_grid, 256, 0, e->stream>>>(
                        gate, up, d_xg_bf16, moe_sc.d_pf_x_scale_g, moe_sc.d_pf_slot_tok, moe_sc.d_pf_tiles, moe_sc.d_pf_counters,
                        d_act_bf16, static_cast<uint32_t>(m3::ACT_PRESILU_CLAMP10), clamp_limit, do_out_h32);
                } else {
                    m3::k_moe3d_grp_gu_affine_tc<0><<<gu_grid, 256, 0, e->stream>>>(
                        gate, up, d_xg_bf16, moe_sc.d_pf_x_scale_g, moe_sc.d_pf_slot_tok, moe_sc.d_pf_tiles, moe_sc.d_pf_counters,
                        d_act_bf16, static_cast<uint32_t>(m3::ACT_PRESILU_CLAMP10), clamp_limit, do_out_h32);
                }
            } else {
                auto run_s = [&](const Moe3DProj& pr, const __nv_bfloat16* xh, const float* xsc, uint32_t ps, float* out_f) {
                    if (pr.kind == m3::MOE3D_JANGH2)      m3::k_moe3d_grp_single_jangh2_tc<false><<<gu_grid, 256, 0, e->stream>>>(pr, xh, xsc, moe_sc.d_pf_slot_tok, moe_sc.d_pf_slot_wt, moe_sc.d_pf_tiles, moe_sc.d_pf_counters, out_f, ps);
                    else if (pr.kind == m3::MOE3D_JANGT)  m3::k_moe3d_grp_single_jangt_tc<false><<<gu_grid, 256, 0, e->stream>>>(pr, xh, xsc, x_sub, moe_sc.d_pf_slot_tok, moe_sc.d_pf_slot_wt, moe_sc.d_pf_tiles, moe_sc.d_pf_counters, out_f, ps);
                    else if (pr.bits == 4u)               m3::k_moe3d_grp_single_affine_tc<false, 4><<<gu_grid, 256, 0, e->stream>>>(pr, xh, xsc, moe_sc.d_pf_slot_tok, moe_sc.d_pf_slot_wt, moe_sc.d_pf_tiles, moe_sc.d_pf_counters, out_f, ps);
                    else                                  m3::k_moe3d_grp_single_affine_tc<false, 0><<<gu_grid, 256, 0, e->stream>>>(pr, xh, xsc, moe_sc.d_pf_slot_tok, moe_sc.d_pf_slot_wt, moe_sc.d_pf_tiles, moe_sc.d_pf_counters, out_f, ps);
                };
                run_s(gate, d_xg_bf16, moe_sc.d_pf_x_scale_g, xg_per_slot ? 1u : 0u, moe_sc.d_pf_gate_f32);
                run_s(up,   d_xu_bf16, d_xu_sc,               xu_per_slot ? 1u : 0u, moe_sc.d_pf_up_f32);
                m3::k_moe3d_combine_act_to_bf16<<<dim3((n_mk + 3u) >> 2u, (I_loc + 31u) >> 5u), 128, 0, e->stream>>>(
                    moe_sc.d_pf_gate_f32, moe_sc.d_pf_up_f32, moe_sc.d_pf_counters, d_act_bf16,
                    I_loc, static_cast<uint32_t>(m3::ACT_PRESILU_CLAMP10), clamp_limit, do_out_h32);
                e->cur_launches += 2u;
            }
            const __nv_bfloat16* d_down_in_bf16 = d_act_bf16;
            const float*         d_down_in_sc   = nullptr;
            if (down.kind == m3::MOE3D_JANGT) {
                m3::k_moe3d_rot128_bf16_slots<<<(n_mk + 3u) >> 2u, 128, 0, e->stream>>>(
                    d_act_bf16, moe_sc.d_pf_slot_le, moe_sc.d_pf_counters,
                    down.d_su, down.d_cs, down.d_ocol, d_act_rot_bf16, moe_sc.d_pf_act_scale, I_loc, down.O);
                d_down_in_bf16 = d_act_rot_bf16;
                d_down_in_sc   = moe_sc.d_pf_act_scale;
                e->cur_launches++;
            }
            /* 5. Zero-Atomic Grouped TC Down (IS_DOWN_SCATTER=false uses BN=64!) -> d_moe3d_det_slots[slot, H_out] */
            const dim3 dn_grid64((H_out + 63u) >> 6u, max_tiles);
            if (down.kind == m3::MOE3D_JANGH2) {
                m3::k_moe3d_grp_single_jangh2_tc<false><<<dn_grid64, 256, 0, e->stream>>>(
                    down, d_down_in_bf16, d_down_in_sc, moe_sc.d_pf_slot_tok, moe_sc.d_pf_slot_wt,
                    moe_sc.d_pf_tiles, moe_sc.d_pf_counters, d_moe3d_det_slots, 1u);
            } else if (down.kind == m3::MOE3D_JANGT) {
                m3::k_moe3d_grp_single_jangt_tc<false><<<dn_grid64, 256, 0, e->stream>>>(
                    down, d_down_in_bf16, d_down_in_sc, d_act_bf16, moe_sc.d_pf_slot_tok, moe_sc.d_pf_slot_wt,
                    moe_sc.d_pf_tiles, moe_sc.d_pf_counters, d_moe3d_det_slots, 1u);
            } else if (down.bits == 4u) {
                m3::k_moe3d_grp_single_affine_tc<false, 4><<<dn_grid64, 256, 0, e->stream>>>(
                    down, d_down_in_bf16, d_down_in_sc, moe_sc.d_pf_slot_tok, moe_sc.d_pf_slot_wt,
                    moe_sc.d_pf_tiles, moe_sc.d_pf_counters, d_moe3d_det_slots, 1u);
            } else {
                m3::k_moe3d_grp_single_affine_tc<false, 0><<<dn_grid64, 256, 0, e->stream>>>(
                    down, d_down_in_bf16, d_down_in_sc, moe_sc.d_pf_slot_tok, moe_sc.d_pf_slot_wt,
                    moe_sc.d_pf_tiles, moe_sc.d_pf_counters, d_moe3d_det_slots, 1u);
            }
            /* 6. Canonical Ascending-Expert Deterministic Reduction (ZERO FP32 atomicAdd!) */
            cudaMemsetAsync(d_moe3d_tok_cnt, 0, static_cast<size_t>(mc) * sizeof(int32_t), e->stream);
            hy::k_hy41_moe3d_index_tok_slots<<<(n_mk + 255u) / 256u, 256, 0, e->stream>>>(
                moe_sc.d_pf_slot_tok, moe_sc.d_pf_counters, d_moe3d_tok_slots, d_moe3d_tok_cnt, top_k);
            hy::k_hy41_moe3d_det_reduce<<<dim3(((H_out >> 2u) + 63u) / 64u, mc), 64, 0, e->stream>>>(
                d_moe3d_det_slots, moe_sc.d_pf_slot_wt, d_moe3d_tok_slots, d_moe3d_tok_cnt,
                y_sub, mc, top_k, H_out);
            e->cur_launches += 7u;
        }
    }

    /* 0-ULP Law-7 exact BF16 streaming GEMV/GEMM for small-M router / indexer weights */
    static void run_bf16_exact_or_linear(
        be_engine* e, const BeMatrix& mat, const float* d_x, float* d_y, uint32_t M)
    {
        namespace hy = bloodengine::spark::hy41;
        if (mat.kind == MAT_BF16 && mat.d_w && !mat.d_bias && M <= 16u && ((mat.K & 7u) == 0u)) {
            const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(mat.d_w);
            if (M == 1u) {
                hy::k_hy41_bf16_stream_gemv_m1<<<(mat.N + 7u) / 8u, 128, 0, e->stream>>>(d_x, wb, d_y, mat.N, mat.K);
            } else if (M <= 4u) {
                hy::k_hy41_bf16_stream_gemm_small_m<4><<<dim3((mat.N + 3u) / 4u, 1u), 128, 0, e->stream>>>(d_x, wb, d_y, M, mat.N, mat.K);
            } else if (M <= 8u) {
                hy::k_hy41_bf16_stream_gemm_small_m<8><<<dim3((mat.N + 3u) / 4u, 1u), 128, 0, e->stream>>>(d_x, wb, d_y, M, mat.N, mat.K);
            } else {
                hy::k_hy41_bf16_stream_gemm_small_m<16><<<dim3((mat.N + 3u) / 4u, 1u), 128, 0, e->stream>>>(d_x, wb, d_y, M, mat.N, mat.K);
            }
            e->cur_launches++;
            return;
        }
        run_linear(e, mat, d_x, d_y, M, true);
    }

    /* ============================================================================
     * 2A-BF16. Wave 10E End-to-End BF16 Activation Megakernel Segment Emitter
     *          - Zero FP32 activation bounce across all 42 layers!
     *          - 1-launch fused `be_roce_allreduce_rmsnorm_bf16` (half wire + fused RMSNorm + fused lat_up+sh_dn!)
     *          - 384t 1-CTA BF16 Prefill Super-iHC + BM=256 NVFP4 MoE + Partial-RAM RoCE-bcast Engram
     *          - Strict 0-ULP M=1 == M=2..8 invariance!
     * ============================================================================ */
    bool emit_target_segment_bf16(
        be_engine* e,
        const int32_t* d_ids,
        uint32_t M,
        uint32_t l_beg,
        uint32_t l_end,
        uint32_t eff_pos,
        const bloodengine::spark::hy41::Hy41GraphStepMeta* d_meta_ptr,
        bool graph_use_sparse,
        bool do_embed,
        bool flush_post_at_end,
        bool do_tail,
        bool compute_logits,
        bool graph_capturing,
        bool* eng_async_inflight)
    {
        namespace hy = bloodengine::spark::hy41;
        const uint32_t D     = hidden_size;
        const uint32_t M_pad = (M + 15u) & ~15u;
        const int32_t* d_pos_ptr = d_meta_ptr ? &d_meta_ptr->prev_len : nullptr;

        auto mark = [&](be_engine::ProfBucket b) {
            if (!graph_capturing) e->prof_mark(b);
        };

        const bool use_qmma_sm = (M <= 16u) && hy::hy41_mxfp8_qmma_enabled() && mx_ws.d_sm_act_fp8 && mx_ws.d_sm_act_sc;
        auto run_mx_bf16 = [&](const hy::Hy41DenseWeight& dw, const __nv_bfloat16* x, __nv_bfloat16* y,
                               uint32_t rows, bool act_q = false) {
            const bool ok = hy::launch_hy41_mxfp8_linear_bf16_io<__nv_bfloat16>(x, dw, y, rows, mx_ws, e->stream, act_q);
            if (ok) e->cur_launches += (((rows > 16u) || use_qmma_sm) && !act_q) ? 2u : 1u;
            return ok;
        };
        auto run_mx_f32 = [&](const hy::Hy41DenseWeight& dw, const __nv_bfloat16* x, float* y,
                              uint32_t rows, bool act_q = false) {
            const bool ok = hy::launch_hy41_mxfp8_linear_bf16_io<float>(x, dw, y, rows, mx_ws, e->stream, act_q);
            if (ok) e->cur_launches += (((rows > 16u) || use_qmma_sm) && !act_q) ? 2u : 1u;
            return ok;
        };
        auto run_ix_w_bf16 = [&](const BeMatrix& mat, const __nv_bfloat16* x, float* y, uint32_t rows) {
            const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(mat.d_w);
            if (rows == 1u) {
                hy::k_hy41_bf16_gemv_m1_bf16_to_f32<<<(mat.N + 7u) / 8u, 128, 0, e->stream>>>(x, wb, y, mat.N, mat.K);
            } else if (rows <= 4u) {
                hy::k_hy41_bf16_gemm_small_m_bf16_to_f32<4><<<dim3((mat.N + 3u) / 4u, 1u), 128, 0, e->stream>>>(x, wb, y, rows, mat.N, mat.K);
            } else if (rows <= 8u) {
                hy::k_hy41_bf16_gemm_small_m_bf16_to_f32<8><<<dim3((mat.N + 3u) / 4u, 1u), 128, 0, e->stream>>>(x, wb, y, rows, mat.N, mat.K);
            } else {
                hy::k_hy41_bf16_gemm_small_m_bf16_to_f32<8><<<dim3((mat.N + 3u) / 4u, (rows + 7u) / 8u), 128, 0, e->stream>>>(x, wb, y, rows, mat.N, mat.K);
            }
            e->cur_launches++;
        };
        auto run_ar_norm_bf16 = [&](const __nv_bfloat16* local_b, const __nv_bfloat16* extra_b,
                                    const __nv_bfloat16* norm_w_b, __nv_bfloat16* out_b, const char* tag) -> bool {
            if (e->roce && tp_ws == 3u && bloodengine::spark::hy41_rt::hy41_roce_relayfree_enabled()) {
                if (out_b != local_b) {
                    cudaMemcpyAsync(out_b, local_b, static_cast<size_t>(M) * D * sizeof(__nv_bfloat16),
                                    cudaMemcpyDeviceToDevice, e->stream);
                }
                if (!check_roce_rc(e, be_roce_allreduce_bf16_triangle_3(
                        e->roce, out_b, static_cast<size_t>(M) * D, e->stream), tag)) {
                    return false;
                }
                if (extra_b != nullptr) {
                    hy::k_hy41_add_rmsnorm_bf16<<<M, 256, 0, e->stream>>>(out_b, extra_b, norm_w_b, out_b, M, D, rms_eps);
                } else {
                    hy::k_hy41_rmsnorm_rows_bf16<<<M, 256, 0, e->stream>>>(out_b, norm_w_b, out_b, M, D, rms_eps);
                }
                e->cur_launches += 2u;
            } else if (e->roce && tp_ws > 1u) {
                if (!check_roce_rc(e, be_roce_allreduce_rmsnorm_bf16(
                        e->roce, local_b, extra_b, nullptr, norm_w_b, out_b, M, D, rms_eps, e->stream), tag)) {
                    return false;
                }
                e->cur_launches++;
            } else if (extra_b != nullptr) {
                (void)hy::hy41_launch_pdl(e->stream, dim3(M), dim3(256u), 0u, true,
                    hy::k_hy41_add_rmsnorm_bf16, local_b, extra_b, norm_w_b, out_b, M, D, rms_eps);
                e->cur_launches++;
            } else {
                (void)hy::hy41_launch_pdl(e->stream, dim3(M), dim3(256u), 0u, true,
                    hy::k_hy41_rmsnorm_rows_bf16, local_b, norm_w_b, out_b, M, D, rms_eps);
                e->cur_launches++;
            }
            return true;
        };

        /* 1. Fused 1-Launch BF16 Embed (or Affine/Generic fallback) -> 4-Stream BF16 d_H [M, 4, D] */
        if (do_embed) {
            mark(be_engine::PB_EMBED);
            if (e->embed_tokens.kind == MAT_BF16 && !e->embed_tokens.d_signs && e->embed_scale == 1.0f) {
                (void)hy::hy41_launch_pdl(e->stream, dim3(((D >> 3u) + 255u) / 256u, M), dim3(256u), 0u, true,
                    hy::k_hy41_embed_init_4stream_bf16,
                    reinterpret_cast<const __nv_bfloat16*>(e->embed_tokens.d_w), d_ids, d_H, M, D, vocab_size);
                e->cur_launches++;
            } else {
                embed_lookup(e, d_ids, d_xnorm, M);
                hy::launch_hy41_init_4stream(d_xnorm, d_H, M, D, e->stream);
                e->cur_launches++;
            }
        }

        /* Non-overlapping BF16 scratch views carved from existing F32 scratch buffers */
        __nv_bfloat16* const d_xnorm_b     = reinterpret_cast<__nv_bfloat16*>(d_xnorm);
        __nv_bfloat16* const d_branch_b    = reinterpret_cast<__nv_bfloat16*>(d_branch);
        __nv_bfloat16* const d_q_a_b       = reinterpret_cast<__nv_bfloat16*>(d_q_a);
        __nv_bfloat16* const d_q_pe_b      = reinterpret_cast<__nv_bfloat16*>(d_q_pe);
        __nv_bfloat16* const d_q_b_b       = reinterpret_cast<__nv_bfloat16*>(d_attn_buf0);
        __nv_bfloat16* const d_attn_out_b  = reinterpret_cast<__nv_bfloat16*>(d_attn_buf0);
        __nv_bfloat16* const d_qkvl_b      = reinterpret_cast<__nv_bfloat16*>(d_attn_buf1);
        __nv_bfloat16* const d_q_abs_b     = reinterpret_cast<__nv_bfloat16*>(d_work_a);
        __nv_bfloat16* const d_out_lat_b   = reinterpret_cast<__nv_bfloat16*>(d_work_b);
        __nv_bfloat16* const d_l0_gu_b     = reinterpret_cast<__nv_bfloat16*>(d_work_a);
        __nv_bfloat16* const d_l0_act_b    = reinterpret_cast<__nv_bfloat16*>(d_attn_buf0);
        __nv_bfloat16* const d_lat_in_b    = reinterpret_cast<__nv_bfloat16*>(d_work_a);
        __nv_bfloat16* const d_lat_out_b   = d_lat_in_b + static_cast<size_t>(M_pad) * latent_dim;
        __nv_bfloat16* const d_lat_sh_gu_b = reinterpret_cast<__nv_bfloat16*>(d_work_b);
        __nv_bfloat16* const d_sh_act_b    = reinterpret_cast<__nv_bfloat16*>(d_attn_buf0);
        __nv_bfloat16* const d_sh_out_b    = reinterpret_cast<__nv_bfloat16*>(d_work_b);
        __nv_bfloat16* const d_eng_norm_b  = reinterpret_cast<__nv_bfloat16*>(d_work_a);
        __nv_bfloat16* const d_eng_val_b   = d_eng_norm_b + static_cast<size_t>(M_pad) * hy::kEngramDim;
        __nv_bfloat16* const d_eng_keys_b  = d_eng_val_b  + static_cast<size_t>(M_pad) * D;
        __nv_bfloat16* const d_eng_vk_b    = reinterpret_cast<__nv_bfloat16*>(d_work_b);

        float* cur_post  = d_post_a;
        float* next_post = d_post_b;
        bool has_pending_post = false;
        const __nv_bfloat16* pending_post_src    = d_branch_b;
        const __nv_bfloat16* pending_post_extra  = nullptr;
        const __nv_bfloat16* pending_post_norm_w = nullptr;
        const bool fuse_post_norm = (tp_ws == 1u) && (D == 3072u);
#ifdef BE_HAS_CUBLASLT
        const bool can_lt_mx = true;
#else
        const bool can_lt_mx = false;
#endif

        auto flush_pending_post_bf16 = [&]() {
            if (!has_pending_post) return;
            if (pending_post_norm_w != nullptr && D == 3072u) {
                if (pending_post_extra != nullptr) {
                    (void)hy::hy41_launch_pdl(e->stream, dim3(M), dim3(384u), 0u, true,
                        hy::k_hy41_ihc_post_expand_norm_bf16<true>,
                        d_H, pending_post_src, pending_post_extra, pending_post_norm_w, cur_post, M, rms_eps);
                } else {
                    (void)hy::hy41_launch_pdl(e->stream, dim3(M), dim3(384u), 0u, true,
                        hy::k_hy41_ihc_post_expand_norm_bf16<false>,
                        d_H, pending_post_src, static_cast<const __nv_bfloat16*>(nullptr), pending_post_norm_w, cur_post, M, rms_eps);
                }
            } else {
                (void)hy::hy41_launch_pdl(e->stream, dim3(((D >> 3u) + 255u) / 256u, M), dim3(256u), 0u, true,
                    hy::k_hy41_ihc_post_expand_bf16, d_H, pending_post_src, cur_post, d_H, M, D);
            }
            e->cur_launches++;
            has_pending_post    = false;
            pending_post_src    = d_branch_b;
            pending_post_extra  = nullptr;
            pending_post_norm_w = nullptr;
        };

        auto run_ihc_bf16 = [&](bool do_post, const __nv_bfloat16* fn_bf16,
                                const float* base, const float* scale, const __nv_bfloat16* norm_w_b,
                                float* dst_post, bool write_out = true, bool write_mxfp8 = false) {
            if (do_post) {
                e->cur_launches += hy::launch_hy41_ihc_super_bf16<true, 8u, __nv_bfloat16>(
                    d_H, pending_post_src, pending_post_extra, pending_post_norm_w, cur_post,
                    fn_bf16, base, scale, norm_w_b, d_xnorm_b, dst_post, d_ihc_partial, d_ihc_done,
                    write_mxfp8 ? &mx_ws : nullptr, write_out, write_mxfp8,
                    M, D, rms_eps, hy::kHcEps, e->stream);
                pending_post_src    = d_branch_b;
                pending_post_extra  = nullptr;
                pending_post_norm_w = nullptr;
            } else {
                e->cur_launches += hy::launch_hy41_ihc_super_bf16<false, 8u, __nv_bfloat16>(
                    d_H, nullptr, nullptr, nullptr, nullptr,
                    fn_bf16, base, scale, norm_w_b, d_xnorm_b, dst_post, d_ihc_partial, d_ihc_done,
                    write_mxfp8 ? &mx_ws : nullptr, write_out, write_mxfp8,
                    M, D, rms_eps, hy::kHcEps, e->stream);
            }
        };

        for (uint32_t li = l_beg; li < l_end; ++li) {
            const Layer& L = layers[li];

            /* ---- 2A. Optional Engram + Super-iHC Pre-Attention Norm ---- */
            const bool want_attn_mx = can_lt_mx && (M > 16u) && !graph_capturing && (D == 3072u) &&
                                      (L.qkvl_dw.kind == hy::HY41_DENSE_MXFP8) && (L.qkvl_dw.sc_swz != nullptr);
            const bool want_attn_bf16 = !want_attn_mx || L.is_dsa;
            const bool run_eng = (L.engram_slot >= 0) && engram[L.engram_slot].active;
            if (run_eng) {
                mark(be_engine::PB_NORM_HC);
                flush_pending_post_bf16();

                mark(be_engine::PB_ENGRAM_PLE);
                const uint32_t eslot = static_cast<uint32_t>(L.engram_slot);
                EngramSlot& ES = engram[eslot];

                if (ES.reader.d_vram != nullptr) {
                    uint32_t* rows_dev = graph_capturing ? d_eng_rows_slot[eslot] : d_eng_rows;
                    if (!graph_capturing) {
                        cudaMemcpyAsync(d_eng_rows, h_eng_rows[eslot].data(),
                                        static_cast<size_t>(M) * hy::kEngramHeads * sizeof(uint32_t),
                                        cudaMemcpyHostToDevice, e->stream);
                    }
                    hy::launch_hy41_engram_vram_gather_norm_bf16(
                        ES.reader.d_vram, rows_dev, ES.d_head_norms, d_eng_norm_b, M, ES.reader.total_rows, e->stream);
                    e->cur_launches++;
                } else if (eng_owner[eslot] >= 0) {
                    __nv_bfloat16* src_eng = (eng_slot_ram[eslot] && (graph_capturing || M <= 16u))
                                                 ? d_eng_slot_bf16[eslot] : d_eng_bf16;
                    if (!graph_capturing && eng_owner[eslot] == static_cast<int>(tp_rank)) {
                        if (eng_slot_ram[eslot]) {
                            if (M > 16u) {
                                const uint8_t eb = static_cast<uint8_t>(eng_cur_buf[eslot] ^ 1u);
                                eng_staging_use[eslot][eb].wait();
                                eng_cur_buf[eslot] = eb;
                                ES.reader.read_rows_bf16(h_eng_rows[eslot].data(), static_cast<size_t>(M) * hy::kEngramHeads,
                                                         h_eng_bf16_pin[eslot][eb]);
                                cudaMemcpyAsync(d_eng_bf16, h_eng_bf16_pin[eslot][eb],
                                                static_cast<size_t>(M) * hy::kEngramDim * sizeof(__nv_bfloat16),
                                                cudaMemcpyHostToDevice, e->stream);
                                eng_staging_use[eslot][eb].copied(e->stream);
                            }
                        } else {
                            const uint8_t eb = eng_cur_buf[eslot];
                            if (eng_async_inflight && eng_async_inflight[eslot]) {
                                engram_pool.wait(eslot);
                                eng_async_inflight[eslot] = false;
                            }
                            cudaMemcpyAsync(d_eng_bf16, h_eng_bf16_pin[eslot][eb],
                                            static_cast<size_t>(M) * hy::kEngramDim * sizeof(__nv_bfloat16),
                                            cudaMemcpyHostToDevice, e->stream);
                            eng_staging_use[eslot][eb].copied(e->stream);
                            if (M <= 16u) submit_next_ssd_engram(eslot, M, eng_async_inflight);
                        }
                    }
                    if (!check_roce_rc(e, be_roce_broadcast_bytes(
                            e->roce, src_eng, static_cast<size_t>(M) * hy::kEngramDim * sizeof(__nv_bfloat16),
                            static_cast<uint32_t>(eng_owner[eslot]), e->stream), "hy41_eng_bcast")) {
                        return false;
                    }
                    hy::launch_hy41_engram_per_head_norm_bf16(
                        src_eng, ES.d_head_norms, d_eng_norm_b, M, e->stream);
                    e->cur_launches += 2u;
                } else {
                    if (!graph_capturing) {
                        const uint8_t eb = eng_cur_buf[eslot];
                        if (eng_async_inflight && eng_async_inflight[eslot]) {
                            engram_pool.wait(eslot);
                            eng_async_inflight[eslot] = false;
                        }
                        cudaMemcpyAsync(d_eng_bf16, h_eng_bf16_pin[eslot][eb],
                                        static_cast<size_t>(M) * hy::kEngramDim * sizeof(__nv_bfloat16),
                                        cudaMemcpyHostToDevice, e->stream);
                        eng_staging_use[eslot][eb].copied(e->stream);
                        if (M <= 16u) submit_next_ssd_engram(eslot, M, eng_async_inflight);
                    }
                    hy::launch_hy41_engram_per_head_norm_bf16(
                        d_eng_bf16, ES.d_head_norms, d_eng_norm_b, M, e->stream);
                    e->cur_launches++;
                }

                if (M <= 16u && e->roce && tp_ws > 1u && ES.vk_shard_dw.valid()) {
                    const uint32_t ek_loc = ES.vk_shard_dw.K;
                    const __nv_bfloat16* d_eng_in_sh = d_eng_norm_b + tp_rank * ek_loc;
                    if (M > 1u) {
                        hy::k_hy41_slice_cols_bf16<<<M, 128, 0, e->stream>>>(
                            d_eng_norm_b, d_eng_val_b, M, hy::kEngramDim, tp_rank * ek_loc, ek_loc);
                        e->cur_launches++;
                        d_eng_in_sh = d_eng_val_b;
                    }
                    run_mx_bf16(ES.vk_shard_dw, d_eng_in_sh, d_eng_vk_b, M);
                    if (!hy41_allreduce_bf16(e, d_eng_vk_b, static_cast<size_t>(M) * 5ULL * D, "hy41_eng_vk_ar")) {
                        return false;
                    }
                    e->cur_launches++;
                } else {
                    run_mx_bf16(ES.vk_dw, d_eng_norm_b, d_eng_vk_b, M);
                }
                hy::launch_hy41_split_engram_vk_bf16(
                    d_eng_vk_b, ES.d_val_b, ES.d_key_b[0], ES.d_key_b[1], ES.d_key_b[2], ES.d_key_b[3],
                    d_eng_val_b, d_eng_keys_b, M, D, e->stream);
                hy::launch_hy41_engram_gate_add_4stream_bf16(
                    d_eng_val_b, d_eng_keys_b, d_H,
                    ES.d_pre_gamma, ES.d_norm_key, ES.d_norm_query, ES.d_hc_scales,
                    d_eng_mask, d_H, M, D, e->stream);
                e->cur_launches += 2u;

                mark(be_engine::PB_NORM_HC);
                run_ihc_bf16(false, L.d_hc_attn_fn_bf16, L.d_hc_attn_base, L.d_hc_attn_scale, L.d_in_norm_bf16, cur_post,
                             want_attn_bf16, want_attn_mx);
            } else {
                mark(be_engine::PB_NORM_HC);
                if (has_pending_post) {
                    run_ihc_bf16(true, L.d_hc_attn_fn_bf16, L.d_hc_attn_base, L.d_hc_attn_scale, L.d_in_norm_bf16, next_post,
                                 want_attn_bf16, want_attn_mx);
                    std::swap(cur_post, next_post);
                    has_pending_post = false;
                } else {
                    run_ihc_bf16(false, L.d_hc_attn_fn_bf16, L.d_hc_attn_base, L.d_hc_attn_scale, L.d_in_norm_bf16, cur_post,
                                 want_attn_bf16, want_attn_mx);
                }
            }

            /* ---- 2B. Absorbed / Unabsorbed Gated Sandwich MLA ---- */
            mark(be_engine::PB_QKV);
            const float* inv_freq = L.is_dsa ? d_inv_freq_dsa : d_inv_freq_swa;
            const bool need_sparse = graph_capturing
                ? (L.is_dsa && L.has_indexer && graph_use_sparse)
                : (L.is_dsa && L.has_indexer && ((eff_pos + M - 1u) >= hy::kIdxTopK));
            const bool do_ix_tok = L.is_dsa && L.has_indexer && (graph_capturing || (eff_pos + M <= max_seq));
            if (do_ix_tok && dcp_size > 1u && !ensure_dcp_ktok_scratch(M)) return false;
            float* const ktok_dst = do_ix_tok
                ? ((dcp_size > 1u) ? d_dcp_ktok_tmp
                                   : (graph_capturing ? d_ktok_tmp : (L.d_k_tok_cache + static_cast<size_t>(eff_pos) * hy::kIdxHeadDim)))
                : nullptr;
            bool ix_tok_done = false;

            const uint32_t qkvl_n = L.qkvl_dw.N;
            const __nv_bfloat16* gate_ptr_b = d_qkvl_b + 1600u;
            const bool want_swa_unabs = (!L.is_dsa) && (!graph_capturing) && (M >= 64u) &&
                                        L.w_uk_t_dw.valid() && L.w_uv_unabs_dw.valid();
            const bool swa_chunked = (!L.is_dsa) && (L.kv_ring_cap > hy::kSlidingWindow) &&
                                     (M > (L.kv_ring_cap - hy::kSlidingWindow));

            /* Wave 31A: 1-launch fused qkvl+ix_tok_k on M<=16, OR reuse Super-iHC fused MXFP8 act quant on M>16! */
            if (do_ix_tok && M <= 16u && !use_qmma_sm &&
                hy::launch_hy41_mxfp8_fused_qkvl_ixtok_bf16(d_xnorm_b, L.qkvl_dw, L.ix_tok_k_dw, d_qkvl_b, ktok_dst, M, e->stream)) {
                e->cur_launches++;
                ix_tok_done = true;
            } else if (do_ix_tok && (M > 16u || use_qmma_sm)) {
                if (!want_attn_mx) {
                    if (M > 16u) hy::launch_hy41_mxfp8_quantize_act_bf16(d_xnorm_b, mx_ws, M, D, e->stream);
                    else         hy::launch_hy41_mxfp8_quantize_act_sm_bf16(d_xnorm_b, mx_ws, M, D, e->stream);
                    e->cur_launches++;
                }
                run_mx_bf16(L.qkvl_dw,     d_xnorm_b, d_qkvl_b, M, /*act_q=*/true);
                run_mx_f32(L.ix_tok_k_dw,  d_xnorm_b, ktok_dst, M, /*act_q=*/true);
                ix_tok_done = true;
            } else {
                run_mx_bf16(L.qkvl_dw, d_xnorm_b, d_qkvl_b, M, want_attn_mx);
            }

            bool ran_swa_unabs = false;
            bool swa_o_act_q   = false;
            bool swa_o_done    = false;
            if (want_swa_unabs) {
                const uint32_t max_swa_step = (L.kv_ring_cap == 0u && max_seq <= 4608u) ? 4096u : 2048u;
                const uint32_t ring_step = (L.kv_ring_cap > hy::kSlidingWindow)
                                               ? (L.kv_ring_cap - hy::kSlidingWindow)
                                               : max_swa_step;
                const uint32_t step = std::min<uint32_t>(max_swa_step, ring_step);
                const uint32_t max_mc = std::min<uint32_t>(step, M);
                const uint32_t max_kv = max_mc + hy::kSlidingWindow;
                const bool swa_fused_mx = (L.o_proj_dw.kind == hy::HY41_DENSE_MXFP8) &&
                                          (L.o_proj_dw.sc_swz != nullptr);
                if (ensure_swa_unabs_scratch(max_mc, max_kv)) {
                    for (uint32_t m0 = 0u; m0 < M; m0 += step) {
                        const uint32_t mc    = std::min<uint32_t>(step, M - m0);
                        const uint32_t cur_p = eff_pos + m0;
                        const uint32_t k_beg = (cur_p + 1u > hy::kSlidingWindow) ? (cur_p + 1u - hy::kSlidingWindow) : 0u;
                        const uint32_t kv_n  = (cur_p + mc) - k_beg;
                        const bool direct_kv = (k_beg == cur_p);

                        mark(be_engine::PB_QKV);
                        hy::k_hy41_split_qkvl_norm_rope_cache_bf16<<<mc, 256, 0, e->stream>>>(
                            d_qkvl_b + static_cast<size_t>(m0) * qkvl_n,
                            L.d_q_a_norm, L.d_kv_a_norm, d_inv_freq_swa,
                            d_q_a_b + static_cast<size_t>(m0) * hy::kQLoraRank,
                            L.d_ckv_cache, L.d_ckv_scale, L.d_kpe_cache, L.d_kpe_scale,
                            direct_kv ? d_swa_ckv_bf16 : nullptr,
                            direct_kv ? d_swa_kpe_bf16 : nullptr,
                            mc, qkvl_n, cur_p, nullptr,
                            max_seq, L.kv_ring_cap, kv_mode, hy::kRopeThetaSwa, rms_eps);
                        e->cur_launches++;

                        run_mx_bf16(L.q_b_dw, d_q_a_b + static_cast<size_t>(m0) * hy::kQLoraRank, d_swa_q_bf16, mc);

                        mark(be_engine::PB_ATTN_KV);
                        hy::k_hy41_rope_qb_bf16_inplace<<<mc, 256, 0, e->stream>>>(
                            d_swa_q_bf16, d_inv_freq_swa, mc, L.h_loc, cur_p, hy::kRopeThetaSwa);
                        e->cur_launches++;

                        if (!direct_kv) {
                            hy::k_hy41_gather_swa_kv_unabs_bf16<<<kv_n, 256, 0, e->stream>>>(
                                L.d_ckv_cache, L.d_ckv_scale, L.d_kpe_cache, L.d_kpe_scale,
                                d_swa_ckv_bf16, d_swa_kpe_bf16, k_beg, kv_n, L.kv_ring_cap, kv_mode);
                            e->cur_launches++;
                        }

                        hy::launch_hy41_mxfp8_quantize_act_bf16(d_swa_ckv_bf16, mx_ws, kv_n, hy::kKvLoraRank, e->stream);
                        e->cur_launches++;
                        const bool ok_k = run_mx_bf16(L.w_uk_t_dw,     d_swa_ckv_bf16, d_swa_knope_bf16, kv_n, /*act_q=*/true);
                        const bool ok_v = run_mx_bf16(L.w_uv_unabs_dw, d_swa_ckv_bf16, d_swa_v_bf16,     kv_n, /*act_q=*/true);
                        if (!ok_k || !ok_v) { ran_swa_unabs = false; swa_o_act_q = false; swa_o_done = false; break; }

                        /* o_proj reads 1 to 16 rows as BF16, not as the FP8 copy, so a short last piece needs them written. */
                        if (swa_fused_mx && mc > 16u) {
                            const uint32_t K_o      = L.h_loc * hy::kVHeadDim;
                            const uint32_t m_pad16  = (mc + 15u) & ~15u;
                            const uint32_t m_pad128 = (mc + 127u) & ~127u;
                            const uint32_t kb_o     = K_o >> 5u;
                            const uint32_t kb_o_pad = (kb_o + 3u) & ~3u;
                            mx_ws.ensure(static_cast<size_t>(m_pad16) * K_o, static_cast<size_t>(m_pad128) * kb_o_pad);
                            hy::hy41_set_max_smem_carveout(hy::k_hy41_swa_unabsorbed_fa_bf16_tc_bn32_bf16<true>);
                            hy::k_hy41_swa_unabsorbed_fa_bf16_tc_bn32_bf16<true><<<dim3((mc + 31u) / 32u, L.h_loc), 256, 0, e->stream>>>(
                                d_swa_q_bf16, d_swa_knope_bf16, d_swa_kpe_bf16, d_swa_v_bf16,
                                L.d_sinks, gate_ptr_b + static_cast<size_t>(m0) * qkvl_n, nullptr,
                                mc, L.h_loc, cur_p - k_beg, kv_n, hy::kSlidingWindow, hy::kMlaScale, qkvl_n,
                                mx_ws.d_act_fp8, mx_ws.d_act_sc_swz, kb_o_pad);
                            e->cur_launches++;
                            if (m_pad128 > mc) {
                                const size_t pthr = static_cast<size_t>(m_pad128 - mc) * kb_o_pad * 4ULL;
                                hy::k_hy41_mxfp8_pad_tail_rows<<<static_cast<unsigned>((pthr + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                                    mx_ws.d_act_fp8, mx_ws.d_act_sc_swz, mc, m_pad16, m_pad128, K_o, kb_o, kb_o_pad);
                                e->cur_launches++;
                            }
                            if (M <= step) {
                                swa_o_act_q = true;
                            } else {
                                run_mx_bf16(L.o_proj_dw, nullptr, d_branch_local_bf16 + static_cast<size_t>(m0) * D, mc, /*act_q=*/true);
                                swa_o_done = true;
                            }
                        } else {
                            hy::hy41_set_max_smem_carveout(hy::k_hy41_swa_unabsorbed_fa_bf16_tc_bn32_bf16<false>);
                            hy::k_hy41_swa_unabsorbed_fa_bf16_tc_bn32_bf16<false><<<dim3((mc + 31u) / 32u, L.h_loc), 256, 0, e->stream>>>(
                                d_swa_q_bf16, d_swa_knope_bf16, d_swa_kpe_bf16, d_swa_v_bf16,
                                L.d_sinks,
                                gate_ptr_b + static_cast<size_t>(m0) * qkvl_n,
                                d_attn_out_b + static_cast<size_t>(m0) * L.h_loc * hy::kVHeadDim,
                                mc, L.h_loc, cur_p - k_beg, kv_n, hy::kSlidingWindow, hy::kMlaScale, qkvl_n);
                            e->cur_launches++;
                            if (swa_o_done) {
                                run_mx_bf16(L.o_proj_dw, d_attn_out_b + static_cast<size_t>(m0) * L.h_loc * hy::kVHeadDim,
                                            d_branch_local_bf16 + static_cast<size_t>(m0) * D, mc);
                            }
                        }
                        ran_swa_unabs = true;
                    }
                }
            }

            if (!ran_swa_unabs) {
                bool dsa_hm = false;
                if (!swa_chunked) {
                    if (L.is_dsa && dcp_size > 1u) {
                        (void)hy::hy41_launch_pdl(e->stream, dim3(M), dim3(256u), 0u, true,
                            bloodengine::spark::hy41_rt::k_hy41_dcp_split_qkvl_norm_rope_cache_bf16,
                            d_qkvl_b, L.d_q_a_norm, L.d_kv_a_norm, inv_freq, d_q_a_b,
                            L.d_ckv_cache, L.d_ckv_scale, L.d_kpe_cache, L.d_kpe_scale,
                            M, qkvl_n, eff_pos, d_pos_ptr,
                            L.kv_row_cap, kv_mode, L.rope_theta, rms_eps, dcp_rank, dcp_size);
                        e->cur_launches++;
                    } else {
                        (void)hy::hy41_launch_pdl(e->stream, dim3(M), dim3(256u), 0u, true,
                            hy::k_hy41_split_qkvl_norm_rope_cache_bf16,
                            d_qkvl_b, L.d_q_a_norm, L.d_kv_a_norm, inv_freq, d_q_a_b,
                            L.d_ckv_cache, L.d_ckv_scale, L.d_kpe_cache, L.d_kpe_scale,
                            static_cast<__nv_bfloat16*>(nullptr), static_cast<__nv_bfloat16*>(nullptr),
                            M, qkvl_n, eff_pos, d_pos_ptr,
                            max_seq, L.kv_ring_cap, kv_mode, L.rope_theta, rms_eps);
                        e->cur_launches++;
                    }

                    run_mx_bf16(L.q_b_dw, d_q_a_b, d_q_b_b, M);
                    if (!graph_capturing && M > 16u && L.h_loc <= 32u && d_pos_ptr == nullptr && !(L.is_dsa && dcp_size > 1u)) {
                        ensure_dsa_tc_scratch();
                        e->cur_launches += hy::launch_hy41_mla_q_absorb_fp8_bf16_tc_hm(
                            d_q_b_b, L.d_w_uk_fp8, L.d_w_uk_sc, inv_freq, d_q_abs_b, d_q_pe_b,
                            M, L.h_loc, eff_pos, L.rope_theta, mx_ws, d_dsa_w_bf16, d_dsa_tc_tmp, kDsaTcChunkM, e->stream, &dsa_hm);
                    } else {
                        hy::launch_hy41_mla_q_absorb_fp8_bf16(
                            d_q_b_b, L.d_w_uk_fp8, L.d_w_uk_sc, inv_freq, d_q_abs_b, d_q_pe_b,
                            M, L.h_loc, eff_pos, d_pos_ptr, L.rope_theta, e->stream);
                        e->cur_launches++;
                    }
                }

                mark(be_engine::PB_ATTN_KV);
                if (!L.is_dsa) {
                    if (!swa_chunked) {
                        const uint32_t kb   = (eff_pos + 1u > hy::kSlidingWindow) ? (eff_pos + 1u - hy::kSlidingWindow) : 0u;
                        const uint32_t kv_n = (!graph_capturing && M > 16u && eff_pos + M > kb) ? (eff_pos + M - kb) : 0u;
                        if (kv_n > 0u) ensure_mla_fp8_scratch(kv_n);
                        e->cur_launches += hy::launch_hy41_mla_sdpa_sink_bf16(
                            d_q_abs_b, d_q_pe_b,
                            L.d_ckv_cache, L.d_ckv_scale, L.d_kpe_cache, L.d_kpe_scale,
                            L.d_sinks, nullptr, d_out_lat_b, M, L.h_loc, eff_pos, d_pos_ptr,
                            max_seq, L.kv_ring_cap, hy::kSlidingWindow, 0u, 0u,
                            kv_mode, e->stream, hy::kMlaScale, d_mla_split, (L.h_loc >= 64u) ? 8u : 16u,
                            (kv_n > 0u) ? d_mla_fp8_kv : nullptr, (kv_n > 0u) ? d_mla_fp8_sc : nullptr,
                            dsa_hm, M, 0u);
                    } else {
                        const uint32_t step = L.kv_ring_cap - hy::kSlidingWindow;
                        for (uint32_t m0 = 0u; m0 < M; m0 += step) {
                            const uint32_t mc    = std::min<uint32_t>(step, M - m0);
                            const uint32_t cur_p = eff_pos + m0;
                            hy::k_hy41_split_qkvl_norm_rope_cache_bf16<<<mc, 256, 0, e->stream>>>(
                                d_qkvl_b + static_cast<size_t>(m0) * qkvl_n,
                                L.d_q_a_norm, L.d_kv_a_norm, d_inv_freq_swa,
                                d_q_a_b + static_cast<size_t>(m0) * hy::kQLoraRank,
                                L.d_ckv_cache, L.d_ckv_scale, L.d_kpe_cache, L.d_kpe_scale,
                                nullptr, nullptr, mc, qkvl_n, cur_p, nullptr,
                                max_seq, L.kv_ring_cap, kv_mode, hy::kRopeThetaSwa, rms_eps);
                            run_mx_bf16(L.q_b_dw, d_q_a_b + static_cast<size_t>(m0) * hy::kQLoraRank, d_q_b_b, mc);
                            hy::launch_hy41_mla_q_absorb_fp8_bf16(
                                d_q_b_b, L.d_w_uk_fp8, L.d_w_uk_sc, d_inv_freq_swa, d_q_abs_b, d_q_pe_b,
                                mc, L.h_loc, cur_p, nullptr, hy::kRopeThetaSwa, e->stream);
                            const uint32_t kb = (cur_p + 1u > hy::kSlidingWindow) ? (cur_p + 1u - hy::kSlidingWindow) : 0u;
                            const uint32_t kv_n = (mc > 16u && cur_p + mc > kb) ? (cur_p + mc - kb) : 0u;
                            if (kv_n > 0u) ensure_mla_fp8_scratch(kv_n);
                            e->cur_launches += 2u + hy::launch_hy41_mla_sdpa_sink_bf16(
                                d_q_abs_b, d_q_pe_b,
                                L.d_ckv_cache, L.d_ckv_scale, L.d_kpe_cache, L.d_kpe_scale,
                                L.d_sinks, nullptr,
                                d_out_lat_b + static_cast<size_t>(m0) * L.h_loc * hy::kKvLoraRank,
                                mc, L.h_loc, cur_p, nullptr,
                                max_seq, L.kv_ring_cap, hy::kSlidingWindow, 0u, 0u,
                                kv_mode, e->stream, hy::kMlaScale, d_mla_split, 16u,
                                (kv_n > 0u) ? d_mla_fp8_kv : nullptr, (kv_n > 0u) ? d_mla_fp8_sc : nullptr);
                        }
                    }
                } else {
                    /* DSA Layer (Indexer keeps F32 k_tok/k_grp/q_ix/w_ix; MLA runs end-to-end BF16!) */
                    if (do_ix_tok) {
                        if (!ix_tok_done) run_mx_f32(L.ix_tok_k_dw, d_xnorm_b, ktok_dst, M);
                        k_eng_rmsnorm_rows<<<M, 256, 0, e->stream>>>(
                            ktok_dst, L.d_ix_tok_k_norm, ktok_dst, M, hy::kIdxHeadDim, rms_eps, 0u);
                        e->cur_launches++;
                        if (dcp_size > 1u) {
                            (void)hy::hy41_launch_pdl(e->stream, dim3(M), dim3(128u), 0u, true,
                                bloodengine::spark::hy41_rt::k_hy41_dcp_write_ktok_f32,
                                ktok_dst, L.d_k_tok_cache, M, eff_pos, d_pos_ptr,
                                L.k_tok_cap, dcp_rank, dcp_size);
                            e->cur_launches++;
                        } else if (d_meta_ptr != nullptr) {
                            hy::k_hy41_copy_ktok_meta<<<M, 256, 0, e->stream>>>(
                                ktok_dst, L.d_k_tok_cache, d_meta_ptr, M, max_seq);
                            hy::k_hy41_dsa_pool_group4_meta<<<1, 256, 0, e->stream>>>(
                                L.d_k_tok_cache, L.d_ix_w_kv, L.d_ix_w_kg, L.d_ix_intra_ape,
                                L.d_ix_key_norm, d_inv_freq_dsa, L.d_k_grp_cache,
                                d_meta_ptr, hy::kRopeThetaDsa, rms_eps);
                            e->cur_launches += 2u;
                        } else {
                            const uint32_t g_first = eff_pos >> 2u;
                            const uint32_t g_end   = (eff_pos + M) >> 2u;
                            if (g_end > g_first) {
                                hy::launch_hy41_dsa_pool_group4(
                                    L.d_k_tok_cache + static_cast<size_t>(g_first) * 4ULL * hy::kIdxHeadDim,
                                    L.d_ix_w_kv, L.d_ix_w_kg, L.d_ix_intra_ape, L.d_ix_key_norm, d_inv_freq_dsa,
                                    L.d_k_grp_cache, g_end - g_first, g_first, g_first * 4u,
                                    e->stream, hy::kRopeThetaDsa, rms_eps);
                                e->cur_launches++;
                            }
                        }
                    }

                    if (dcp_size > 1u && e->roce != nullptr) {
                        if (!ensure_dcp_scratch(M)) return false;
                        const uint32_t h_max    = (dcp_dsa_h_max > 0u) ? dcp_dsa_h_max : L.h_loc;
                        const uint32_t grp_base = (tp_rank / dcp_size) * dcp_size;
                        for (uint32_t m0 = 0u; m0 < M; m0 += kDcpChunkM) {
                            const uint32_t mc     = std::min<uint32_t>(kDcpChunkM, M - m0);
                            const int32_t* sp_dev = (m0 == 0u) ? d_pos_ptr : nullptr;
                            const size_t q_loc_b  = static_cast<size_t>(mc) * h_max * hy::kKvADim * sizeof(float);
                            const size_t pkt_b    = static_cast<size_t>(mc) * h_max * 514ULL * sizeof(float);
                            const __nv_bfloat16* qa_c  = d_q_abs_b + static_cast<size_t>(m0) * L.h_loc * hy::kKvLoraRank;
                            const __nv_bfloat16* qp_c  = d_q_pe_b  + static_cast<size_t>(m0) * L.h_loc * hy::kQkRopeDim;
                            __nv_bfloat16*       out_c = d_out_lat_b + static_cast<size_t>(m0) * L.h_loc * hy::kKvLoraRank;

                            (void)hy::hy41_launch_pdl(e->stream, dim3(h_max, mc), dim3(256u), 0u, true,
                                bloodengine::spark::hy41_rt::k_hy41_dcp_pack_q_pad<__nv_bfloat16>,
                                qa_c, qp_c, d_dcp_q_pad, mc, L.h_loc, h_max);
                            e->cur_launches++;
                            if (!check_roce_rc(e, be_roce_allgather_fp8(e->roce, d_dcp_q_pad, d_dcp_q_all, q_loc_b, e->stream),
                                               "hy41_dcp_q_ag")) {
                                return false;
                            }
                            e->cur_launches++;
                            for (uint32_t p = 0u; p < dcp_size; ++p) {
                                const uint32_t owner_r = grp_base + p;
                                const float* q_owner = d_dcp_q_all + static_cast<size_t>(owner_r) * mc * h_max * hy::kKvADim;
                                (void)hy::hy41_launch_pdl(e->stream, dim3(h_max, mc), dim3(256u), 0u, true,
                                    bloodengine::spark::hy41_rt::k_hy41_dcp_mla_sdpa_part,
                                    q_owner, L.d_ckv_cache, L.d_ckv_scale, L.d_kpe_cache, L.d_kpe_scale,
                                    d_dcp_pkt_loc, mc, h_max, L.kv_row_cap,
                                    eff_pos + m0, sp_dev, kv_mode, hy::kMlaScale, dcp_rank, dcp_size);
                                e->cur_launches++;
                                if (!check_roce_rc(e, be_roce_allgather_fp8(e->roce, d_dcp_pkt_loc, d_dcp_pkt_all, pkt_b, e->stream),
                                                   "hy41_dcp_lse_ag")) {
                                    return false;
                                }
                                e->cur_launches++;
                                if (p == dcp_rank) {
                                    const float* pkt_grp = d_dcp_pkt_all + static_cast<size_t>(grp_base) * mc * h_max * 514ULL;
                                    (void)hy::hy41_launch_pdl(e->stream, dim3(L.h_loc, mc), dim3(256u), 0u, true,
                                        bloodengine::spark::hy41_rt::k_hy41_dcp_online_lse_merge_sink<__nv_bfloat16>,
                                        pkt_grp, L.d_sinks, out_c, mc, L.h_loc, h_max, dcp_size);
                                    e->cur_launches++;
                                }
                            }
                        }
                    } else if (!need_sparse) {
                        if (!graph_capturing && M > 16u) ensure_mla_fp8_scratch(eff_pos + M);
                        e->cur_launches += hy::launch_hy41_mla_sdpa_sink_bf16(
                            d_q_abs_b, d_q_pe_b,
                            L.d_ckv_cache, L.d_ckv_scale, L.d_kpe_cache, L.d_kpe_scale,
                            L.d_sinks, nullptr, d_out_lat_b, M, L.h_loc, eff_pos, d_pos_ptr,
                            max_seq, 0u, 0u, 0u, 0u, kv_mode, e->stream, hy::kMlaScale,
                            d_mla_split, 16u,
                            (!graph_capturing && M > 16u) ? d_mla_fp8_kv : nullptr,
                            (!graph_capturing && M > 16u) ? d_mla_fp8_sc : nullptr,
                            dsa_hm, M, 0u);
                    } else if (d_meta_ptr != nullptr) {
                        run_mx_f32(L.ix_q_dw, d_q_a_b, d_q_ix, M);
                        hy::launch_hy41_rope_interleaved_tail64(
                            d_q_ix, d_inv_freq_dsa, M, hy::kIdxHeads, hy::kIdxHeadDim,
                            0u, d_pos_ptr, hy::kRopeThetaDsa, e->stream);
                        run_ix_w_bf16(L.ix_w_proj, d_xnorm_b, d_w_ix, M);
                        hy::k_hy41_dsa_scores_vec_meta<<<dim3(64u, M), 256, 0, e->stream>>>(
                            d_q_ix, d_w_ix, L.d_k_grp_cache, d_dsa_scores, d_meta_ptr, M, dsa_score_stride);
                        hy::k_hy41_dsa_topk512_from_scores_meta<<<M, 256, 0, e->stream>>>(
                            d_dsa_scores, d_topk_toks, d_meta_ptr, M, dsa_score_stride);
                        e->cur_launches += 3u + hy::launch_hy41_mla_sdpa_sink_bf16(
                            d_q_abs_b, d_q_pe_b,
                            L.d_ckv_cache, L.d_ckv_scale, L.d_kpe_cache, L.d_kpe_scale,
                            L.d_sinks, d_topk_toks, d_out_lat_b, M, L.h_loc, 0u, d_pos_ptr,
                            max_seq, 0u, 0u, hy::kIdxTopK, hy::kIdxTopK, kv_mode, e->stream, hy::kMlaScale,
                            d_mla_split, 16u, nullptr, nullptr);
                        if (dfly.loaded && L.dfly_target_slot >= 0) {
                            cudaMemcpyAsync(dfly.d_last_topk[L.dfly_target_slot], d_topk_toks,
                                            static_cast<size_t>(M) * hy::kIdxTopK * sizeof(int32_t),
                                            cudaMemcpyDeviceToDevice, e->stream);
                        }
                    } else {
                        const uint32_t m_dense  = (eff_pos < hy::kIdxTopK) ? (hy::kIdxTopK - eff_pos) : 0u;
                        const uint32_t m_sparse = M - m_dense;
                        const uint32_t s_pos    = eff_pos + m_dense;
                        if (m_dense > 0u) {
                            if (dsa_hm || m_dense > 16u) ensure_mla_fp8_scratch(eff_pos + m_dense);
                            e->cur_launches += hy::launch_hy41_mla_sdpa_sink_bf16(
                                d_q_abs_b, d_q_pe_b,
                                L.d_ckv_cache, L.d_ckv_scale, L.d_kpe_cache, L.d_kpe_scale,
                                L.d_sinks, nullptr, d_out_lat_b, m_dense, L.h_loc, eff_pos, nullptr,
                                max_seq, 0u, 0u, 0u, 0u, kv_mode, e->stream, hy::kMlaScale,
                                d_mla_split, 16u,
                                (dsa_hm || m_dense > 16u) ? d_mla_fp8_kv : nullptr,
                                (dsa_hm || m_dense > 16u) ? d_mla_fp8_sc : nullptr,
                                dsa_hm, M, 0u);
                        }
                        const uint32_t g_total = (eff_pos + M) >> 2u;
                        ensure_dsa_scratch(m_sparse, g_total);
                        if (dsa_hm || m_sparse > 16u) ensure_mla_fp8_scratch(std::min<uint32_t>(eff_pos + M, max_seq));
                        run_mx_f32(L.ix_q_dw, d_q_a_b + static_cast<size_t>(m_dense) * hy::kQLoraRank, d_q_ix, m_sparse);
                        hy::launch_hy41_rope_interleaved_tail64(
                            d_q_ix, d_inv_freq_dsa, m_sparse, hy::kIdxHeads, hy::kIdxHeadDim,
                            s_pos, nullptr, hy::kRopeThetaDsa, e->stream);
                        run_ix_w_bf16(L.ix_w_proj, d_xnorm_b + static_cast<size_t>(m_dense) * D, d_w_ix, m_sparse);
                        hy::launch_hy41_dsa_score_topk512(
                            d_q_ix, d_w_ix, L.d_k_grp_cache,
                            nullptr, d_topk_toks, (g_total > hy::kIdxHistTopK) ? d_dsa_scores : nullptr,
                            m_sparse, s_pos, nullptr, g_total, dsa_score_stride, e->stream);
                        e->cur_launches += 3u + hy::launch_hy41_mla_sdpa_sink_bf16(
                            dsa_hm ? d_q_abs_b : (d_q_abs_b + static_cast<size_t>(m_dense) * L.h_loc * hy::kKvLoraRank),
                            d_q_pe_b  + static_cast<size_t>(m_dense) * L.h_loc * hy::kQkRopeDim,
                            L.d_ckv_cache, L.d_ckv_scale, L.d_kpe_cache, L.d_kpe_scale,
                            L.d_sinks, d_topk_toks,
                            dsa_hm ? d_out_lat_b : (d_out_lat_b + static_cast<size_t>(m_dense) * L.h_loc * hy::kKvLoraRank),
                            m_sparse, L.h_loc, s_pos, nullptr,
                            max_seq, 0u, 0u, hy::kIdxTopK, hy::kIdxTopK, kv_mode, e->stream, hy::kMlaScale,
                            d_mla_split, 16u,
                            (dsa_hm || m_sparse > 16u) ? d_mla_fp8_kv : nullptr,
                            (dsa_hm || m_sparse > 16u) ? d_mla_fp8_sc : nullptr,
                            dsa_hm, M, m_dense);

                        if (dfly.loaded && L.dfly_target_slot >= 0) {
                            const int slot = L.dfly_target_slot;
                            if (m_sparse <= 16u) {
                                cudaMemcpyAsync(dfly.d_last_topk[slot], d_topk_toks,
                                                static_cast<size_t>(m_sparse) * hy::kIdxTopK * sizeof(int32_t),
                                                cudaMemcpyDeviceToDevice, e->stream);
                                dfly.last_topk_start_pos[slot] = s_pos;
                                dfly.last_topk_rows[slot]      = m_sparse;
                            } else {
                                cudaMemcpyAsync(dfly.d_last_topk[slot],
                                                d_topk_toks + static_cast<size_t>(m_sparse - 1u) * hy::kIdxTopK,
                                                hy::kIdxTopK * sizeof(int32_t),
                                                cudaMemcpyDeviceToDevice, e->stream);
                                dfly.last_topk_start_pos[slot] = s_pos + m_sparse - 1u;
                                dfly.last_topk_rows[slot]      = 1u;
                            }
                        }
                    }
                }

                if (!graph_capturing && M > 16u && L.h_loc <= 32u) {
                    ensure_dsa_tc_scratch();
                    if (dsa_hm) {
                        const bool dsa_fuse_mx = (L.o_proj_dw.kind == hy::HY41_DENSE_MXFP8) && (L.o_proj_dw.sc_swz != nullptr);
                        e->cur_launches += hy::launch_hy41_mla_v_unembed_gate_fp8_bf16_tc_hm(
                            d_out_lat_b, L.d_w_uv_fp8, L.d_w_uv_sc, gate_ptr_b, d_attn_out_b,
                            M, L.h_loc, qkvl_n, mx_ws, d_dsa_w_bf16, d_dsa_tc_tmp, kDsaTcChunkM, e->stream,
                            dsa_fuse_mx, &swa_o_act_q);
                    } else {
                        e->cur_launches += hy::launch_hy41_mla_v_unembed_gate_fp8_bf16_tc(
                            d_out_lat_b, L.d_w_uv_fp8, L.d_w_uv_sc, gate_ptr_b, d_attn_out_b,
                            M, L.h_loc, qkvl_n, mx_ws, d_dsa_w_bf16, d_dsa_tc_tmp, kDsaTcChunkM, e->stream);
                    }
                } else {
                    hy::launch_hy41_mla_v_unembed_gate_fp8_bf16(
                        d_out_lat_b, L.d_w_uv_fp8, L.d_w_uv_sc, gate_ptr_b, d_attn_out_b,
                        M, L.h_loc, qkvl_n, e->stream);
                    e->cur_launches++;
                }
            }

            /* `o_proj` -> Fused Super-iHC `post_proj_norm` (TP=1) OR 1-Launch RoCE AR + `post_proj_norm` (TP>1)! */
            if (!swa_o_done) run_mx_bf16(L.o_proj_dw, d_attn_out_b, d_branch_local_bf16, M, swa_o_act_q);
            if (fuse_post_norm && L.d_post_proj_norm_bf16 != nullptr) {
                pending_post_src    = d_branch_local_bf16;
                pending_post_extra  = nullptr;
                pending_post_norm_w = L.d_post_proj_norm_bf16;
            } else {
                if (!run_ar_norm_bf16(d_branch_local_bf16, nullptr, L.d_post_proj_norm_bf16, d_branch_b, "hy41_o_arnorm")) {
                    return false;
                }
                pending_post_src    = d_branch_b;
                pending_post_extra  = nullptr;
                pending_post_norm_w = nullptr;
            }

            /* ---- 2C. Super-iHC Fused Transition (Post-Proj-Norm + Attn Post-Expand + MLP Pre-Norm + MXFP8 Quant!) ---- */
            mark(be_engine::PB_NORM_HC);
            const bool want_mlp_mx = can_lt_mx && (M > 16u) && !graph_capturing && (D == 3072u) &&
                (L.is_moe
                    ? (L.router_dw.kind == hy::HY41_DENSE_MXFP8 && L.router_dw.sc_swz != nullptr &&
                       L.lat_sh_gu_dw.kind == hy::HY41_DENSE_MXFP8 && L.lat_sh_gu_dw.sc_swz != nullptr)
                    : (L.l0_gu_dw.kind == hy::HY41_DENSE_MXFP8 && L.l0_gu_dw.sc_swz != nullptr));
            run_ihc_bf16(true, L.d_hc_mlp_fn_bf16, L.d_hc_mlp_base, L.d_hc_mlp_scale, L.d_post_attn_norm_bf16, next_post,
                         /*write_out=*/!want_mlp_mx, /*write_mxfp8=*/want_mlp_mx);
            std::swap(cur_post, next_post);

            /* ---- 2D. MLP (L0 Dense 13824 or L1..41 512E Top-16 NVFP4 LatentMoE) ---- */
            mark(be_engine::PB_MOE_MLP);
            if (!L.is_moe) {
                run_mx_bf16(L.l0_gu_dw, d_xnorm_b, d_l0_gu_b, M, want_mlp_mx);
                (void)hy::hy41_launch_pdl(e->stream, dim3((L.dense_inter_loc + 255u) / 256u, M), dim3(256u), 0u, true,
                    hy::k_hy41_swiglu_interleaved_rows_bf16, d_l0_gu_b, d_l0_act_b, M, L.dense_inter_loc);
                e->cur_launches++;
                run_mx_bf16(L.l0_dn_dw, d_l0_act_b, d_branch_local_bf16, M);
                if (fuse_post_norm && L.d_post_mlp_norm_bf16 != nullptr) {
                    pending_post_src    = d_branch_local_bf16;
                    pending_post_extra  = nullptr;
                    pending_post_norm_w = L.d_post_mlp_norm_bf16;
                } else {
                    if (!run_ar_norm_bf16(d_branch_local_bf16, nullptr, L.d_post_mlp_norm_bf16, d_branch_b, "hy41_l0_arnorm")) {
                        return false;
                    }
                    pending_post_src    = d_branch_b;
                    pending_post_extra  = nullptr;
                    pending_post_norm_w = nullptr;
                }
            } else {
                if (!graph_capturing) {
                    nvfp4_sc.ensure(M, L.moe_gate.N);
                    if (L.moe_gate.kind == bloodengine::spark::moe3d::MOE3D_JANGH2) {
                        jangh2_sc.ensure(std::min<uint32_t>(M, 64u), L.moe_gate.N);
                    }
                }
                bool act_preq_nvfp4 = false;
                const bool fused_rt_lsg = (M <= 16u) && !use_qmma_sm &&
                    hy::launch_hy41_mxfp8_fused_router_lat_sh_swiglu_bf16(
                        d_xnorm_b, L.router_dw, L.lat_sh_gu_dw, latent_dim, L.sh_inter_loc, M,
                        nvfp4_sc.d_router_lg, d_lat_in_b, d_sh_act_b, e->stream);
                if (fused_rt_lsg) {
                    e->cur_launches += 1u;
                    (void)hy::hy41_launch_pdl(e->stream, dim3(M), dim3(256u), 0u, true,
                        hy::k_hy41_moe_router_topk16, nvfp4_sc.d_router_lg, L.d_router_bias, nvfp4_sc.d_route_ids, nvfp4_sc.d_route_w, M, routed_scale);
                    e->cur_launches += 1u;
                } else {
                    if (M > 16u || use_qmma_sm) {
                        if (!want_mlp_mx) {
                            if (M > 16u) hy::launch_hy41_mxfp8_quantize_act_bf16(d_xnorm_b, mx_ws, M, D, e->stream);
                            else         hy::launch_hy41_mxfp8_quantize_act_sm_bf16(d_xnorm_b, mx_ws, M, D, e->stream);
                            e->cur_launches++;
                        }
                        run_mx_f32(L.router_dw,     d_xnorm_b, nvfp4_sc.d_router_lg, M, /*act_q=*/true);
                        run_mx_bf16(L.lat_sh_gu_dw, d_xnorm_b, d_lat_sh_gu_b,        M, /*act_q=*/true);
                    } else {
                        run_mx_f32(L.router_dw,     d_xnorm_b, nvfp4_sc.d_router_lg, M);
                        run_mx_bf16(L.lat_sh_gu_dw, d_xnorm_b, d_lat_sh_gu_b,        M);
                    }
                    if (M > 64u && !graph_capturing && !L.strata_offloaded &&
                        L.moe_gate.kind == bloodengine::spark::moe3d::MOE3D_NVFP4 &&
                        ((latent_dim | L.sh_inter_loc) & 15u) == 0u) {
                        hy::k_hy41_split_lat_sh_swiglu_nvfp4_bf16<<<(M + 7u) / 8u, 256, 0, e->stream>>>(
                            d_lat_sh_gu_b, nvfp4_sc.d_act_fp4, nvfp4_sc.d_act_sf, nvfp4_sc.d_act_s2,
                            d_sh_act_b, M, latent_dim, L.sh_inter_loc);
                        act_preq_nvfp4 = true;
                    } else {
                        const uint32_t split_w = (((latent_dim | L.sh_inter_loc) & 7u) == 0u)
                            ? (std::max<uint32_t>(latent_dim, L.sh_inter_loc) >> 3u)
                            : std::max<uint32_t>(latent_dim, L.sh_inter_loc);
                        (void)hy::hy41_launch_pdl(e->stream, dim3((split_w + 255u) / 256u, M), dim3(256u), 0u, true,
                            hy::k_hy41_split_lat_sh_swiglu_bf16, d_lat_sh_gu_b, d_lat_in_b, d_sh_act_b, M, latent_dim, L.sh_inter_loc);
                    }
                    (void)hy::hy41_launch_pdl(e->stream, dim3(M), dim3(256u), 0u, true,
                        hy::k_hy41_moe_router_topk16, nvfp4_sc.d_router_lg, L.d_router_bias, nvfp4_sc.d_route_ids, nvfp4_sc.d_route_w, M, routed_scale);
                    e->cur_launches += 2u;
                }

                bool lat_up_act_q = false;
                if (L.strata_offloaded) {
                    if (!run_nvfp4_strata_moe_bf16(e, L, d_lat_in_b, nvfp4_sc.d_route_ids, nvfp4_sc.d_route_w, d_lat_out_b, M)) {
                        return false;
                    }
                } else if (L.moe_gate.kind == bloodengine::spark::moe3d::MOE3D_NVFP4) {
                    const bool want_lat_up_mx = can_lt_mx && (M > 64u) && !graph_capturing &&
                                                (M > hy::Hy41Nvfp4MoeScratch::kPairOutMaxM) &&
                                                (L.lat_up_dw.kind == hy::HY41_DENSE_MXFP8) && (L.lat_up_dw.sc_swz != nullptr);
                    e->cur_launches += hy::launch_hy41_nvfp4_latent_moe_bf16(
                        d_lat_in_b, nvfp4_sc.d_route_ids, nvfp4_sc.d_route_w,
                        reinterpret_cast<const uint8_t*>(L.moe_gate.d_w), reinterpret_cast<const uint8_t*>(L.moe_gate.d_s), reinterpret_cast<const float*>(L.moe_gate.d_b),
                        reinterpret_cast<const uint8_t*>(L.moe_up.d_w),   reinterpret_cast<const uint8_t*>(L.moe_up.d_s),   reinterpret_cast<const float*>(L.moe_up.d_b),
                        reinterpret_cast<const uint8_t*>(L.moe_down.d_w), reinterpret_cast<const uint8_t*>(L.moe_down.d_s), reinterpret_cast<const float*>(L.moe_down.d_b),
                        d_lat_out_b, nvfp4_sc, M, L.moe_gate.N, clamp_limit, e->stream,
                        act_preq_nvfp4, want_lat_up_mx ? &mx_ws : nullptr, want_lat_up_mx ? &lat_up_act_q : nullptr);
                } else if (L.moe_gate.kind == bloodengine::spark::moe3d::MOE3D_JANGH2) {
                    if (M <= 64u) {
                        e->cur_launches += hy::launch_hy41_jangh2_latent_moe_bf16(
                            d_lat_in_b, nvfp4_sc.d_route_ids, nvfp4_sc.d_route_w,
                            reinterpret_cast<const uint32_t*>(L.moe_gate.d_w), reinterpret_cast<const __half*>(L.moe_gate.d_s),
                            L.moe_gate.row_offset, L.moe_gate.eff_stride_n(),
                            reinterpret_cast<const uint32_t*>(L.moe_up.d_w),   reinterpret_cast<const __half*>(L.moe_up.d_s),
                            L.moe_up.row_offset, L.moe_up.eff_stride_n(),
                            reinterpret_cast<const uint32_t*>(L.moe_down.d_w), reinterpret_cast<const __half*>(L.moe_down.d_s),
                            L.moe_down.bits,
                            d_lat_out_b, nvfp4_sc, jangh2_sc, M, L.moe_gate.N, clamp_limit, e->stream);
                    } else {
                        namespace m3 = bloodengine::spark::moe3d;
                        uint32_t kDetChunk = 2048u;
                        if (const char* env_dc = std::getenv("BE_HY41_DET_CHUNK")) {
                            const long v = std::strtol(env_dc, nullptr, 10);
                            if (v >= 64L && v <= 4096L) kDetChunk = static_cast<uint32_t>(v);
                        }
                        uint32_t max_mc = std::min<uint32_t>(M, kDetChunk);
                        const uint32_t K_in  = L.moe_gate.K;
                        const uint32_t I_loc = L.moe_gate.N;
                        const uint32_t H_out = L.moe_down.N;
                        const uint32_t E_loc = num_experts;
                        if (!ensure_hy41_det_scratch(max_mc, H_out) && kDetChunk > 512u) {
                            kDetChunk = 512u;
                            max_mc    = std::min<uint32_t>(M, kDetChunk);
                            (void)ensure_hy41_det_scratch(max_mc, H_out);
                        }
                        for (uint32_t m0 = 0u; m0 < M; m0 += kDetChunk) {
                            const uint32_t mc = std::min<uint32_t>(kDetChunk, M - m0);
                            if (mc <= 64u) {
                                e->cur_launches += hy::launch_hy41_jangh2_latent_moe_bf16(
                                    d_lat_in_b + static_cast<size_t>(m0) * K_in,
                                    nvfp4_sc.d_route_ids + static_cast<size_t>(m0) * top_k,
                                    nvfp4_sc.d_route_w   + static_cast<size_t>(m0) * top_k,
                                    reinterpret_cast<const uint32_t*>(L.moe_gate.d_w), reinterpret_cast<const __half*>(L.moe_gate.d_s),
                                    L.moe_gate.row_offset, L.moe_gate.eff_stride_n(),
                                    reinterpret_cast<const uint32_t*>(L.moe_up.d_w),   reinterpret_cast<const __half*>(L.moe_up.d_s),
                                    L.moe_up.row_offset, L.moe_up.eff_stride_n(),
                                    reinterpret_cast<const uint32_t*>(L.moe_down.d_w), reinterpret_cast<const __half*>(L.moe_down.d_s),
                                    L.moe_down.bits,
                                    d_lat_out_b + static_cast<size_t>(m0) * H_out,
                                    nvfp4_sc, jangh2_sc, mc, I_loc, clamp_limit, e->stream);
                                continue;
                            }
                            const uint32_t n_mk      = mc * top_k;
                            const uint32_t max_tiles = (n_mk / 96u) + ((E_loc < n_mk) ? E_loc : n_mk) + 1u;
                            m3::moe3d_ensure_prefill_scratch(moe_sc, mc, E_loc, top_k, K_in, I_loc,
                                                             false, false, false, false, false);
                            m3::k_moe3d_build_tiles_bm96<<<1, 256, 0, e->stream>>>(
                                nvfp4_sc.d_route_ids + static_cast<size_t>(m0) * top_k,
                                nvfp4_sc.d_route_w   + static_cast<size_t>(m0) * top_k,
                                moe_sc.d_pf_slot_tok, moe_sc.d_pf_slot_wt, moe_sc.d_pf_slot_le,
                                moe_sc.d_pf_tiles, moe_sc.d_pf_counters,
                                mc, top_k, E_loc, 0u, E_loc);
                            (void)hy::hy41_launch_pdl(e->stream, dim3((mc + 3u) >> 2u), dim3(128u), 0u, true,
                                hy::k_hy41_jh2_bf16_to_rot32_bf16,
                                d_lat_in_b + static_cast<size_t>(m0) * K_in,
                                moe_sc.d_pf_x_bf16_g, moe_sc.d_pf_x_scale_g, mc, K_in);
                            const dim3 gu_grid((I_loc + 63u) >> 6u, max_tiles);
                            m3::k_moe3d_grp_gu_jangh2_tc<<<gu_grid, 256, 0, e->stream>>>(
                                L.moe_gate, L.moe_up, moe_sc.d_pf_x_bf16_g, moe_sc.d_pf_x_scale_g,
                                moe_sc.d_pf_slot_tok, moe_sc.d_pf_tiles, moe_sc.d_pf_counters,
                                moe_sc.d_pf_act_bf16, static_cast<uint32_t>(m3::ACT_PRESILU_CLAMP10), clamp_limit, 1u);
                            const dim3 dn_grid64((H_out + 63u) >> 6u, max_tiles);
                            m3::k_moe3d_grp_single_jangh2_tc<false><<<dn_grid64, 256, 0, e->stream>>>(
                                L.moe_down, moe_sc.d_pf_act_bf16, nullptr,
                                moe_sc.d_pf_slot_tok, moe_sc.d_pf_slot_wt,
                                moe_sc.d_pf_tiles, moe_sc.d_pf_counters, d_moe3d_det_slots, 1u);
                            cudaMemsetAsync(d_moe3d_tok_cnt, 0, static_cast<size_t>(mc) * sizeof(int32_t), e->stream);
                            hy::k_hy41_moe3d_index_tok_slots<<<(n_mk + 255u) / 256u, 256, 0, e->stream>>>(
                                moe_sc.d_pf_slot_tok, moe_sc.d_pf_counters, d_moe3d_tok_slots, d_moe3d_tok_cnt, top_k);
                            (void)hy::hy41_launch_pdl(e->stream, dim3(((H_out >> 2u) + 63u) / 64u, mc), dim3(64u), 0u, true,
                                hy::k_hy41_moe3d_det_reduce_bf16,
                                d_moe3d_det_slots, moe_sc.d_pf_slot_wt, d_moe3d_tok_slots, d_moe3d_tok_cnt,
                                d_lat_out_b + static_cast<size_t>(m0) * H_out, mc, top_k, H_out);
                            e->cur_launches += 6u;
                        }
                    }
                }

                if (M <= 16u) {
                    hy::launch_hy41_mxfp8_dual_add_bf16(
                        d_lat_out_b, L.lat_up_dw, d_sh_act_b, L.sh_dn_dw, d_branch_local_bf16, M, mx_ws, e->stream);
                    e->cur_launches += use_qmma_sm ? 2u : 1u;
                    if (fuse_post_norm && L.d_post_mlp_norm_bf16 != nullptr) {
                        pending_post_src    = d_branch_local_bf16;
                        pending_post_extra  = nullptr;
                        pending_post_norm_w = L.d_post_mlp_norm_bf16;
                    } else {
                        if (!run_ar_norm_bf16(d_branch_local_bf16, nullptr, L.d_post_mlp_norm_bf16, d_branch_b, "hy41_moe_arnorm")) {
                            return false;
                        }
                        pending_post_src    = d_branch_b;
                        pending_post_extra  = nullptr;
                        pending_post_norm_w = nullptr;
                    }
                } else {
                    run_mx_bf16(L.lat_up_dw, d_lat_out_b, d_branch_local_bf16, M, lat_up_act_q);
                    run_mx_bf16(L.sh_dn_dw,  d_sh_act_b,  d_sh_out_b,          M);
                    if (fuse_post_norm && L.d_post_mlp_norm_bf16 != nullptr) {
                        pending_post_src    = d_branch_local_bf16;
                        pending_post_extra  = d_sh_out_b;
                        pending_post_norm_w = L.d_post_mlp_norm_bf16;
                    } else {
                        /* 1-Launch Fused `lat_up + sh_down` + BF16 AllReduce + `combine_output_norm`! */
                        if (!run_ar_norm_bf16(d_branch_local_bf16, d_sh_out_b, L.d_post_mlp_norm_bf16, d_branch_b, "hy41_moe_arnorm")) {
                            return false;
                        }
                        pending_post_src    = d_branch_b;
                        pending_post_extra  = nullptr;
                        pending_post_norm_w = nullptr;
                    }
                }
            }
            has_pending_post = true;
        }

        if (flush_post_at_end && has_pending_post) {
            mark(be_engine::PB_NORM_HC);
            flush_pending_post_bf16();
        }

        if (do_tail) {
            mark(be_engine::PB_NORM_HC);
            e->cur_launches += hy::launch_hy41_ihc_super_bf16<true, 4u, float>(
                d_H, pending_post_src, pending_post_extra, pending_post_norm_w, cur_post,
                d_hc_head_fn_bf16, d_hc_head_base, d_hc_head_scale, d_final_norm_bf16,
                e->d_x, nullptr, d_ihc_partial, d_ihc_done, nullptr, true, false,
                M, D, rms_eps, hy::kHcEps, e->stream);

            if (M <= 16u) {
                cudaMemcpyAsync(d_verify_h_post_norm, e->d_x,
                                static_cast<size_t>(M) * D * sizeof(float),
                                cudaMemcpyDeviceToDevice, e->stream);
            }
            cudaMemcpyAsync(d_last_h_post_norm, e->d_x + static_cast<size_t>(M - 1u) * D,
                            static_cast<size_t>(D) * sizeof(float),
                            cudaMemcpyDeviceToDevice, e->stream);

            if (compute_logits) {
                mark(be_engine::PB_LM_HEAD);
                run_lm_head_argmax(e, e->d_x + static_cast<size_t>(M - 1u) * D, 1u);
            }
            mark(be_engine::PB_NONE);
        }
        return true;
    }

    /* ============================================================================
     * 2A. Shared Segment Emitter (100% Graph-Capture Safe AND Eager Prefill Fast!)
     * ============================================================================ */
    bool emit_target_segment(
        be_engine* e,
        const int32_t* d_ids,
        uint32_t M,
        uint32_t l_beg,
        uint32_t l_end,
        uint32_t eff_pos,
        const bloodengine::spark::hy41::Hy41GraphStepMeta* d_meta_ptr,
        bool graph_use_sparse,
        bool do_embed,
        bool flush_post_at_end,
        bool do_tail,
        bool compute_logits,
        bool graph_capturing,
        bool* eng_async_inflight)
    {
        if (use_bf16_act) {
            return emit_target_segment_bf16(
                e, d_ids, M, l_beg, l_end, eff_pos, d_meta_ptr, graph_use_sparse,
                do_embed, flush_post_at_end, do_tail, compute_logits, graph_capturing, eng_async_inflight);
        }
        namespace hy = bloodengine::spark::hy41;
        const uint32_t D     = hidden_size;
        const uint32_t M_pad = (M + 15u) & ~15u;
        const int32_t* d_pos_ptr = d_meta_ptr ? &d_meta_ptr->prev_len : nullptr;

        auto mark = [&](be_engine::ProfBucket b) {
            if (!graph_capturing) e->prof_mark(b);
        };

        /* 1. Optional Embedding lookup -> broadcast to 4-stream `d_H [M, 4, D]` */
        if (do_embed) {
            mark(be_engine::PB_EMBED);
            embed_lookup(e, d_ids, d_xnorm, M);
            hy::launch_hy41_init_4stream(d_xnorm, d_H, M, D, e->stream);
            e->cur_launches++;
        }

        /* Sublayer aliases carved safely out of `d_work_a`, `d_work_b`, `d_attn_buf0`, `d_attn_buf1` */
        float* const d_q_abs       = d_work_a;
        float* const d_out_lat     = d_work_b;
        float* const d_q_b         = d_attn_buf0;
        float* const d_attn_out    = d_attn_buf0;
        float* const d_attn_gate   = d_attn_buf1;
        float* const d_l0_gate     = d_work_a;
        float* const d_l0_up       = d_work_b;
        float* const d_l0_act      = d_attn_buf0;
        float* const d_lat_in      = d_work_a;
        float* const d_lat_out     = d_work_a + static_cast<size_t>(M_pad) * latent_dim;
        float* const d_sh_gate     = d_work_b;
        float* const d_sh_up       = d_work_b + static_cast<size_t>(M_pad) * shared_inter;
        float* const d_sh_act      = d_work_b + static_cast<size_t>(M_pad) * 2ULL * shared_inter;
        float* const d_sh_out      = d_work_b + static_cast<size_t>(M_pad) * 3ULL * shared_inter;
        float* const d_eng_norm    = d_work_a;
        float* const d_eng_val     = d_work_a + static_cast<size_t>(M_pad) * hy::kEngramDim;
        float* const d_eng_key_tmp = d_work_a + static_cast<size_t>(M_pad) * (hy::kEngramDim + D);
        float* const d_eng_keys_a  = d_work_a + static_cast<size_t>(M_pad) * (hy::kEngramDim + D);
        float* const d_eng_keys_b  = d_work_b;

        float* cur_post  = d_post_a;
        float* next_post = d_post_b;
        bool has_pending_post = false;

        auto aff_ok_468 = [](const BeMatrix& m) {
            return dp4a_affine_ok(m) && (m.gs == 64u || m.gs == 128u) &&
                   (m.bits == 4u || m.bits == 6u || m.bits == 8u) && !m.d_bias;
        };
        auto gu_dp4a_ok = [](const BeMatrix& g, const BeMatrix& u) {
            if (!dp4a_affine_ok(g) || !dp4a_affine_ok(u) || g.d_bias || u.d_bias) return false;
            if (g.gs != u.gs || (g.gs != 64u && g.gs != 128u)) return false;
            return (g.bits == u.bits && (g.bits == 2u || g.bits == 4u || g.bits == 6u || g.bits == 8u)) ||
                   (g.bits == 3u && u.bits == 2u);
        };

        auto run_ihc_step = [&](bool do_post, const __nv_bfloat16* fn_bf16, const float* fn_f32,
                                const float* base, const float* scale, const float* norm_w,
                                float* dst_post) {
            if (fn_bf16 != nullptr && d_ihc_partial != nullptr && d_ihc_done != nullptr) {
                if (do_post) {
                    e->cur_launches += hy::launch_hy41_ihc_fast<true, 8u>(
                        d_H, d_branch, cur_post, fn_bf16, base, scale, norm_w,
                        d_xnorm, dst_post, d_ihc_partial, d_ihc_done, M, D, rms_eps, hy::kHcEps, e->stream);
                } else {
                    e->cur_launches += hy::launch_hy41_ihc_fast<false, 8u>(
                        d_H, nullptr, nullptr, fn_bf16, base, scale, norm_w,
                        d_xnorm, dst_post, d_ihc_partial, d_ihc_done, M, D, rms_eps, hy::kHcEps, e->stream);
                }
            } else if (do_post) {
                hy::launch_hy41_ihc_super_fused(
                    d_H, d_branch, cur_post, fn_f32, base, scale, norm_w,
                    d_H, d_xnorm, dst_post, M, D, e->stream, rms_eps, hy::kHcEps);
                e->cur_launches++;
            } else {
                hy::launch_hy41_ihc_pre_norm(
                    d_H, fn_f32, base, scale, norm_w,
                    d_xnorm, dst_post, M, D, e->stream, rms_eps, hy::kHcEps);
                e->cur_launches++;
            }
        };

        /* 2. Execute layer range [l_beg, l_end) */
        for (uint32_t li = l_beg; li < l_end; ++li) {
            const Layer& L = layers[li];

            /* ---- 2A. Optional Engram (`L = 1, 11, 21, 31`) + Super-iHC Pre-Attention Norm ---- */
            const bool run_eng = (L.engram_slot >= 0) && engram[L.engram_slot].active;
            if (run_eng) {
                mark(be_engine::PB_NORM_HC);
                if (has_pending_post) {
                    hy::launch_hy41_ihc_post_expand(d_H, d_branch, cur_post, d_H, M, D, e->stream);
                    e->cur_launches++;
                    has_pending_post = false;
                }

                mark(be_engine::PB_ENGRAM_PLE);
                const uint32_t eslot = static_cast<uint32_t>(L.engram_slot);
                EngramSlot& ES = engram[eslot];

                if (ES.reader.d_vram != nullptr) {
                    uint32_t* rows_dev = graph_capturing ? d_eng_rows_slot[eslot] : d_eng_rows;
                    if (!graph_capturing) {
                        cudaMemcpyAsync(d_eng_rows, h_eng_rows[eslot].data(),
                                        static_cast<size_t>(M) * hy::kEngramHeads * sizeof(uint32_t),
                                        cudaMemcpyHostToDevice, e->stream);
                    }
                    hy::launch_hy41_engram_vram_gather_norm(
                        ES.reader.d_vram, rows_dev, ES.d_head_norms, d_eng_norm,
                        M, ES.reader.total_rows, e->stream);
                    e->cur_launches++;
                } else if (eng_owner[eslot] >= 0) {
                    __nv_bfloat16* src_eng = (eng_slot_ram[eslot] && (graph_capturing || M <= 16u))
                                                 ? d_eng_slot_bf16[eslot] : d_eng_bf16;
                    if (!graph_capturing && eng_owner[eslot] == static_cast<int>(tp_rank)) {
                        if (eng_slot_ram[eslot]) {
                            if (M > 16u) {
                                const uint8_t eb = static_cast<uint8_t>(eng_cur_buf[eslot] ^ 1u);
                                eng_staging_use[eslot][eb].wait();
                                eng_cur_buf[eslot] = eb;
                                ES.reader.read_rows_bf16(h_eng_rows[eslot].data(), static_cast<size_t>(M) * hy::kEngramHeads,
                                                         h_eng_bf16_pin[eslot][eb]);
                                cudaMemcpyAsync(d_eng_bf16, h_eng_bf16_pin[eslot][eb],
                                                static_cast<size_t>(M) * hy::kEngramDim * sizeof(__nv_bfloat16),
                                                cudaMemcpyHostToDevice, e->stream);
                                eng_staging_use[eslot][eb].copied(e->stream);
                            }
                        } else {
                            const uint8_t eb = eng_cur_buf[eslot];
                            if (eng_async_inflight && eng_async_inflight[eslot]) {
                                engram_pool.wait(eslot);
                                eng_async_inflight[eslot] = false;
                            }
                            cudaMemcpyAsync(d_eng_bf16, h_eng_bf16_pin[eslot][eb],
                                            static_cast<size_t>(M) * hy::kEngramDim * sizeof(__nv_bfloat16),
                                            cudaMemcpyHostToDevice, e->stream);
                            eng_staging_use[eslot][eb].copied(e->stream);
                            if (M <= 16u) submit_next_ssd_engram(eslot, M, eng_async_inflight);
                        }
                    }
                    if (!check_roce_rc(e, be_roce_broadcast_bytes(
                            e->roce, src_eng, static_cast<size_t>(M) * hy::kEngramDim * sizeof(__nv_bfloat16),
                            static_cast<uint32_t>(eng_owner[eslot]), e->stream), "hy41_eng_bcast_f32")) {
                        return false;
                    }
                    hy::launch_hy41_engram_per_head_norm(src_eng, ES.d_head_norms, d_eng_norm, M, e->stream);
                    e->cur_launches += 2u;
                } else {
                    if (!graph_capturing) {
                        const uint8_t eb = eng_cur_buf[eslot];
                        if (eng_async_inflight && eng_async_inflight[eslot]) {
                            engram_pool.wait(eslot);
                            eng_async_inflight[eslot] = false;
                        }
                        cudaMemcpyAsync(d_eng_bf16, h_eng_bf16_pin[eslot][eb],
                                        static_cast<size_t>(M) * hy::kEngramDim * sizeof(__nv_bfloat16),
                                        cudaMemcpyHostToDevice, e->stream);
                        eng_staging_use[eslot][eb].copied(e->stream);
                        if (M <= 16u) submit_next_ssd_engram(eslot, M, eng_async_inflight);
                    }
                    hy::launch_hy41_engram_per_head_norm(d_eng_bf16, ES.d_head_norms, d_eng_norm, M, e->stream);
                    e->cur_launches++;
                }

                const float* eng_keys_ptr = d_eng_keys_b;
                if (ES.vk_dw.valid()) {
                    /* Wave 10A Fused Engram VK [5*D, 1536] in 1 launch + split+bias! */
                    run_dense_dw(e, ES.vk_dw, d_eng_norm, d_work_b, M);
                    hy::launch_hy41_split_engram_vk(
                        d_work_b, ES.d_val_b, ES.d_key_b[0], ES.d_key_b[1], ES.d_key_b[2], ES.d_key_b[3],
                        d_eng_val, d_eng_keys_a, M, D, e->stream);
                    e->cur_launches++;
                    eng_keys_ptr = d_eng_keys_a;
                } else {
                    const bool eng_shared_dp4a = (M <= 16u) && e->d_xq8 && (hy::kEngramDim <= e->xq8_max_k) &&
                        aff_ok_468(ES.value_proj) &&
                        aff_ok_468(ES.key_projs[0]) && aff_ok_468(ES.key_projs[1]) &&
                        aff_ok_468(ES.key_projs[2]) && aff_ok_468(ES.key_projs[3]) &&
                        ES.key_projs[0].gs == ES.value_proj.gs && ES.key_projs[1].gs == ES.value_proj.gs &&
                        ES.key_projs[2].gs == ES.value_proj.gs && ES.key_projs[3].gs == ES.value_proj.gs;
                    if (eng_shared_dp4a) {
                        bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                            d_eng_norm, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, M, hy::kEngramDim,
                            1e-6f, 0u, 0u, 0u, e->stream, true);
                        bloodengine::spark::dp4a::launch_dp4a_affine_linear_g64(
                            reinterpret_cast<const uint32_t*>(ES.value_proj.d_w),
                            reinterpret_cast<const __nv_bfloat16*>(ES.value_proj.d_s),
                            reinterpret_cast<const __nv_bfloat16*>(ES.value_proj.d_b),
                            e->d_xq8, e->d_xsc, e->d_xsum, d_eng_val,
                            M, ES.value_proj.N, ES.value_proj.K, ES.value_proj.bits, ES.value_proj.gs, ES.value_proj.wpr,
                            e->stream, true);
                        e->cur_launches += 2u;
                        if (M == 1u) {
                            bloodengine::spark::dp4a::launch_dp4a_affine_qkva_fused_g64(
                                reinterpret_cast<const uint32_t*>(ES.key_projs[0].d_w), reinterpret_cast<const __nv_bfloat16*>(ES.key_projs[0].d_s), reinterpret_cast<const __nv_bfloat16*>(ES.key_projs[0].d_b), d_eng_keys_b + 0ULL * D, D, ES.key_projs[0].bits, ES.key_projs[0].wpr,
                                reinterpret_cast<const uint32_t*>(ES.key_projs[1].d_w), reinterpret_cast<const __nv_bfloat16*>(ES.key_projs[1].d_s), reinterpret_cast<const __nv_bfloat16*>(ES.key_projs[1].d_b), d_eng_keys_b + 1ULL * D, D, ES.key_projs[1].bits, ES.key_projs[1].wpr,
                                reinterpret_cast<const uint32_t*>(ES.key_projs[2].d_w), reinterpret_cast<const __nv_bfloat16*>(ES.key_projs[2].d_s), reinterpret_cast<const __nv_bfloat16*>(ES.key_projs[2].d_b), d_eng_keys_b + 2ULL * D, D, ES.key_projs[2].bits, ES.key_projs[2].wpr,
                                reinterpret_cast<const uint32_t*>(ES.key_projs[3].d_w), reinterpret_cast<const __nv_bfloat16*>(ES.key_projs[3].d_s), reinterpret_cast<const __nv_bfloat16*>(ES.key_projs[3].d_b), d_eng_keys_b + 3ULL * D, D, ES.key_projs[3].bits, ES.key_projs[3].wpr,
                                e->d_xq8, e->d_xsc, e->d_xsum, 1u, hy::kEngramDim, ES.value_proj.gs, e->stream, true);
                            e->cur_launches++;
                        } else {
                            for (uint32_t ci = 0u; ci < 4u; ++ci) {
                                const BeMatrix& kp = ES.key_projs[ci];
                                bloodengine::spark::dp4a::launch_dp4a_affine_linear_g64(
                                    reinterpret_cast<const uint32_t*>(kp.d_w),
                                    reinterpret_cast<const __nv_bfloat16*>(kp.d_s),
                                    reinterpret_cast<const __nv_bfloat16*>(kp.d_b),
                                    e->d_xq8, e->d_xsc, e->d_xsum, d_eng_key_tmp,
                                    M, kp.N, kp.K, kp.bits, kp.gs, kp.wpr, e->stream, true);
                                const uint32_t n_sc = ((D & 3u) == 0u) ? (D >> 2u) : D;
                                bloodengine::spark::hy41_rt::k_hy41_scatter_stream_c<<<
                                    dim3((n_sc + 255u) / 256u, M), 256, 0, e->stream>>>(
                                    d_eng_key_tmp, d_eng_keys_b, M, D, ci);
                                e->cur_launches += 2u;
                            }
                        }
                    } else {
                        run_linear(e, ES.value_proj, d_eng_norm, d_eng_val, M, true);
                        for (uint32_t ci = 0u; ci < 4u; ++ci) {
                            if (M == 1u) {
                                run_linear(e, ES.key_projs[ci], d_eng_norm, d_eng_keys_b + static_cast<size_t>(ci) * D, 1u, true);
                            } else {
                                run_linear(e, ES.key_projs[ci], d_eng_norm, d_eng_key_tmp, M, true);
                                const uint32_t n_sc = ((D & 3u) == 0u) ? (D >> 2u) : D;
                                bloodengine::spark::hy41_rt::k_hy41_scatter_stream_c<<<
                                    dim3((n_sc + 255u) / 256u, M), 256, 0, e->stream>>>(
                                    d_eng_key_tmp, d_eng_keys_b, M, D, ci);
                                e->cur_launches++;
                            }
                        }
                    }
                }
                hy::launch_hy41_engram_gate_add_4stream(
                    d_eng_val, eng_keys_ptr, d_H,
                    ES.d_pre_gamma, ES.d_norm_key, ES.d_norm_query, ES.d_hc_scales,
                    d_eng_mask, d_H, M, D, e->stream);
                e->cur_launches++;

                mark(be_engine::PB_NORM_HC);
                run_ihc_step(false, L.d_hc_attn_fn_bf16, L.d_hc_attn_fn, L.d_hc_attn_base, L.d_hc_attn_scale, L.d_in_norm, cur_post);
            } else {
                mark(be_engine::PB_NORM_HC);
                if (has_pending_post) {
                    run_ihc_step(true, L.d_hc_attn_fn_bf16, L.d_hc_attn_fn, L.d_hc_attn_base, L.d_hc_attn_scale, L.d_in_norm, next_post);
                    std::swap(cur_post, next_post);
                    has_pending_post = false;
                } else {
                    run_ihc_step(false, L.d_hc_attn_fn_bf16, L.d_hc_attn_fn, L.d_hc_attn_base, L.d_hc_attn_scale, L.d_in_norm, cur_post);
                }
            }

            /* ---- 2B. Absorbed Gated Sandwich MLA (SWA-512 or DSA) ---- */
            mark(be_engine::PB_QKV);
            invalidate_fp8_x(e); /* d_xnorm is new */
            const float* inv_freq = L.is_dsa ? d_inv_freq_dsa : d_inv_freq_swa;
            const bool need_sparse = graph_capturing
                ? (L.is_dsa && L.has_indexer && graph_use_sparse)
                : (L.is_dsa && L.has_indexer && ((eff_pos + M - 1u) >= hy::kIdxTopK));
            const bool do_ix_tok = L.is_dsa && L.has_indexer && (graph_capturing || (eff_pos + M <= max_seq));
            if (do_ix_tok && dcp_size > 1u && !ensure_dcp_ktok_scratch(M)) return false;
            float* const ktok_dst = do_ix_tok
                ? ((dcp_size > 1u) ? d_dcp_ktok_tmp
                                   : (graph_capturing ? d_ktok_tmp : (L.d_k_tok_cache + static_cast<size_t>(eff_pos) * hy::kIdxHeadDim)))
                : nullptr;
            bool ix_tok_fused = false;

            const bool qkva_fused = (M <= 16u) && e->d_xq8 && (D <= e->xq8_max_k) &&
                aff_ok_468(L.q_a_proj) && aff_ok_468(L.kv_a_proj) && aff_ok_468(L.linear_gate) &&
                L.kv_a_proj.gs == L.q_a_proj.gs && L.linear_gate.gs == L.q_a_proj.gs;
            const bool use_fused_qkvl = L.qkvl_dw.valid() && !qkva_fused;
            const uint32_t qkvl_n     = use_fused_qkvl ? L.qkvl_dw.N : (L.h_loc * hy::kVHeadDim);
            const float*   gate_ptr   = use_fused_qkvl ? (d_attn_buf1 + 1600u) : d_attn_gate;
            const uint32_t gate_str   = use_fused_qkvl ? qkvl_n : (L.h_loc * hy::kVHeadDim);
            bool kv_already_cached    = false;

            const bool want_swa_unabs = (!L.is_dsa) && (!graph_capturing) && (M >= 64u) &&
                                        L.w_uk_t_dw.valid() && L.w_uv_unabs_dw.valid();
            const bool swa_chunked = (!L.is_dsa) && (L.kv_ring_cap > hy::kSlidingWindow) &&
                                     (M > (L.kv_ring_cap - hy::kSlidingWindow));

            if (use_fused_qkvl) {
                run_dense_dw(e, L.qkvl_dw, d_xnorm, d_attn_buf1, M);
                if (!swa_chunked && !want_swa_unabs) {
                    /* Single fused split + q_a RMSNorm + kv_a RMSNorm + k_pe RoPE + KV cache write (DCP-sharded on DSA)! */
                    if (L.is_dsa && dcp_size > 1u) {
                        (void)hy::hy41_launch_pdl(e->stream, dim3(M), dim3(256u), 0u, true,
                            bloodengine::spark::hy41_rt::k_hy41_dcp_split_qkvl_norm_rope_cache_f32,
                            d_attn_buf1, L.d_q_a_norm, L.d_kv_a_norm, inv_freq, d_q_a,
                            L.d_ckv_cache, L.d_ckv_scale, L.d_kpe_cache, L.d_kpe_scale,
                            M, qkvl_n, eff_pos, d_pos_ptr,
                            L.kv_row_cap, kv_mode, L.rope_theta, rms_eps, dcp_rank, dcp_size);
                    } else {
                        hy::k_hy41_split_qkvl_norm_rope_cache<<<M, 256, 0, e->stream>>>(
                            d_attn_buf1, L.d_q_a_norm, L.d_kv_a_norm, inv_freq, d_q_a,
                            L.d_ckv_cache, L.d_ckv_scale, L.d_kpe_cache, L.d_kpe_scale,
                            nullptr, nullptr, M, qkvl_n, eff_pos, d_pos_ptr,
                            max_seq, L.kv_ring_cap, kv_mode, L.rope_theta, rms_eps);
                    }
                    e->cur_launches++;
                    kv_already_cached = true;
                }
            } else {
                if (qkva_fused) {
                    ix_tok_fused = do_ix_tok && aff_ok_468(L.ix_tok_k_proj) && (L.ix_tok_k_proj.gs == L.q_a_proj.gs);
                    bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                        d_xnorm, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, M, D,
                        1e-6f, 0u, 0u, 0u, e->stream, true);
                    bloodengine::spark::dp4a::launch_dp4a_affine_qkva_fused_g64(
                        reinterpret_cast<const uint32_t*>(L.q_a_proj.d_w),    reinterpret_cast<const __nv_bfloat16*>(L.q_a_proj.d_s),    reinterpret_cast<const __nv_bfloat16*>(L.q_a_proj.d_b),    d_q_a,       L.q_a_proj.N,    L.q_a_proj.bits,    L.q_a_proj.wpr,
                        reinterpret_cast<const uint32_t*>(L.kv_a_proj.d_w),   reinterpret_cast<const __nv_bfloat16*>(L.kv_a_proj.d_s),   reinterpret_cast<const __nv_bfloat16*>(L.kv_a_proj.d_b),   d_kv_a,      L.kv_a_proj.N,   L.kv_a_proj.bits,   L.kv_a_proj.wpr,
                        reinterpret_cast<const uint32_t*>(L.linear_gate.d_w), reinterpret_cast<const __nv_bfloat16*>(L.linear_gate.d_s), reinterpret_cast<const __nv_bfloat16*>(L.linear_gate.d_b), d_attn_gate, L.linear_gate.N, L.linear_gate.bits, L.linear_gate.wpr,
                        ix_tok_fused ? reinterpret_cast<const uint32_t*>(L.ix_tok_k_proj.d_w) : nullptr,
                        ix_tok_fused ? reinterpret_cast<const __nv_bfloat16*>(L.ix_tok_k_proj.d_s) : nullptr,
                        ix_tok_fused ? reinterpret_cast<const __nv_bfloat16*>(L.ix_tok_k_proj.d_b) : nullptr,
                        ix_tok_fused ? ktok_dst : nullptr,
                        ix_tok_fused ? L.ix_tok_k_proj.N : 0u,
                        ix_tok_fused ? L.ix_tok_k_proj.bits : 8u,
                        ix_tok_fused ? L.ix_tok_k_proj.wpr : 0u,
                        e->d_xq8, e->d_xsc, e->d_xsum, M, D, L.q_a_proj.gs, e->stream, true);
                    e->cur_launches += 2u;
                } else {
                    hy41_run_linear(e, L.q_a_proj, d_xnorm, d_q_a, M, true, (M >= 17u) ? &L.kv_a_proj : nullptr);
                    hy41_run_linear(e, L.kv_a_proj, d_xnorm, d_kv_a, M, true, (M >= 17u) ? &L.linear_gate : nullptr);
                    hy41_run_linear(e, L.linear_gate, d_xnorm, d_attn_gate, M, true);
                }
            }

            /* Fast Unabsorbed SWA BF16 Tensor Core Prefill (M >= 64, skips q_absorb + absorbed FA + v_unembed!) */
            bool ran_swa_unabs = false;
            if (want_swa_unabs) {
                const uint32_t max_swa_step = (L.kv_ring_cap == 0u && max_seq <= 4608u) ? 4096u : 2048u;
                const uint32_t ring_step = (L.kv_ring_cap > hy::kSlidingWindow)
                                               ? (L.kv_ring_cap - hy::kSlidingWindow)
                                               : max_swa_step;
                const uint32_t step = std::min<uint32_t>(max_swa_step, ring_step);
                const uint32_t max_mc = std::min<uint32_t>(step, M);
                const uint32_t max_kv = max_mc + hy::kSlidingWindow;
                if (ensure_swa_unabs_scratch(max_mc, max_kv)) {
                    for (uint32_t m0 = 0u; m0 < M; m0 += step) {
                        const uint32_t mc    = std::min<uint32_t>(step, M - m0);
                        const uint32_t cur_p = eff_pos + m0;
                        const uint32_t k_beg = (cur_p + 1u > hy::kSlidingWindow) ? (cur_p + 1u - hy::kSlidingWindow) : 0u;
                        const uint32_t kv_n  = (cur_p + mc) - k_beg;
                        const bool direct_kv = (k_beg == cur_p); /* exact when cur_p == 0! */

                        mark(be_engine::PB_QKV);
                        if (use_fused_qkvl) {
                            hy::k_hy41_split_qkvl_norm_rope_cache<<<mc, 256, 0, e->stream>>>(
                                d_attn_buf1 + static_cast<size_t>(m0) * qkvl_n,
                                L.d_q_a_norm, L.d_kv_a_norm, d_inv_freq_swa,
                                d_q_a + static_cast<size_t>(m0) * hy::kQLoraRank,
                                L.d_ckv_cache, L.d_ckv_scale, L.d_kpe_cache, L.d_kpe_scale,
                                direct_kv ? d_swa_ckv_f32  : nullptr,
                                direct_kv ? d_swa_kpe_bf16 : nullptr,
                                mc, qkvl_n, cur_p, nullptr,
                                max_seq, L.kv_ring_cap, kv_mode, hy::kRopeThetaSwa, rms_eps);
                            e->cur_launches++;
                        } else {
                            k_eng_rmsnorm_rows<<<mc, 256, 0, e->stream>>>(
                                d_q_a + static_cast<size_t>(m0) * hy::kQLoraRank, L.d_q_a_norm,
                                d_q_a + static_cast<size_t>(m0) * hy::kQLoraRank, mc, hy::kQLoraRank, rms_eps, 0u);
                            hy::launch_hy41_kv_norm_rope_cache(
                                d_kv_a + static_cast<size_t>(m0) * hy::kKvADim,
                                L.d_kv_a_norm, d_inv_freq_swa,
                                L.d_ckv_cache, L.d_ckv_scale, L.d_kpe_cache, L.d_kpe_scale,
                                direct_kv ? d_swa_ckv_f32 : nullptr, nullptr,
                                mc, hy::kKvADim, cur_p, nullptr,
                                max_seq, L.kv_ring_cap, 0u, kv_mode, hy::kRopeThetaSwa, e->stream, rms_eps);
                            e->cur_launches += 2u;
                        }

                        /* Direct BF16-epilogue q_b -> d_swa_q_bf16 + In-Place Trailing-64 BF16 RoPE (eliminates 8+ GB FP32 round-trip!) */
                        bool q_bf16_direct = false;
                        if (L.q_b_dw.kind == hy::HY41_DENSE_MXFP8 && L.q_b_dw.sc_swz != nullptr) {
                            q_bf16_direct = hy::launch_hy41_mxfp8_linear_bf16_out(
                                d_q_a + static_cast<size_t>(m0) * hy::kQLoraRank,
                                L.q_b_dw, d_swa_q_bf16, mc, mx_ws, e->stream);
                            if (q_bf16_direct) e->cur_launches += 2u;
                        }
                        if (q_bf16_direct) {
                            mark(be_engine::PB_ATTN_KV);
                            hy::k_hy41_rope_qb_bf16_inplace<<<mc, 256, 0, e->stream>>>(
                                d_swa_q_bf16, d_inv_freq_swa, mc, L.h_loc, cur_p, hy::kRopeThetaSwa);
                            e->cur_launches++;
                        } else {
                            float* qb_dst = d_q_b + static_cast<size_t>(m0) * L.h_loc * hy::kQkHeadDim;
                            if (L.q_b_dw.valid()) {
                                run_dense_dw(e, L.q_b_dw, d_q_a + static_cast<size_t>(m0) * hy::kQLoraRank, qb_dst, mc);
                            } else {
                                run_linear(e, L.q_b_proj, d_q_a + static_cast<size_t>(m0) * hy::kQLoraRank, qb_dst, mc, true);
                            }
                            mark(be_engine::PB_ATTN_KV);
                            hy::k_hy41_rope_qb_f32_to_bf16<<<mc * L.h_loc, 128, 0, e->stream>>>(
                                qb_dst, d_inv_freq_swa, d_swa_q_bf16, mc, L.h_loc, cur_p, hy::kRopeThetaSwa);
                            e->cur_launches++;
                        }

                        if (!direct_kv || !use_fused_qkvl) {
                            hy::k_hy41_gather_swa_kv_unabs<<<kv_n, 256, 0, e->stream>>>(
                                L.d_ckv_cache, L.d_ckv_scale, L.d_kpe_cache, L.d_kpe_scale,
                                d_swa_ckv_f32, d_swa_kpe_bf16, k_beg, kv_n, L.kv_ring_cap, kv_mode);
                            e->cur_launches++;
                        }

                        hy::launch_hy41_mxfp8_quantize_act_f32(d_swa_ckv_f32, mx_ws, kv_n, hy::kKvLoraRank, e->stream);
                        const bool ok_k = hy::launch_hy41_mxfp8_linear_bf16_out(
                            d_swa_ckv_f32, L.w_uk_t_dw, d_swa_knope_bf16, kv_n, mx_ws, e->stream, /*act_already_quantized=*/true);
                        const bool ok_v = hy::launch_hy41_mxfp8_linear_bf16_out(
                            d_swa_ckv_f32, L.w_uv_unabs_dw, d_swa_v_bf16, kv_n, mx_ws, e->stream, /*act_already_quantized=*/true);
                        e->cur_launches += 3u;
                        if (!ok_k || !ok_v) {
                            /* Should not happen on sm_121a cuBLASLt; abort unabs cleanly if unavailable */
                            ran_swa_unabs = false;
                            break;
                        }
                        hy::hy41_set_max_smem_carveout(hy::k_hy41_swa_unabsorbed_fa_bf16_tc_bn32);
                        hy::k_hy41_swa_unabsorbed_fa_bf16_tc_bn32<<<dim3((mc + 31u) / 32u, L.h_loc), 256, 0, e->stream>>>(
                            d_swa_q_bf16, d_swa_knope_bf16, d_swa_kpe_bf16, d_swa_v_bf16,
                            L.d_sinks,
                            gate_ptr + static_cast<size_t>(m0) * gate_str,
                            d_attn_out + static_cast<size_t>(m0) * L.h_loc * hy::kVHeadDim,
                            mc, L.h_loc, cur_p - k_beg, kv_n, hy::kSlidingWindow, hy::kMlaScale, gate_str);
                        e->cur_launches++;
                        ran_swa_unabs = true;
                    }
                }
            }

            if (!ran_swa_unabs) {
                if (use_fused_qkvl && !kv_already_cached) {
                    /* SWA chunked fallback: norm q_a rows first via standard rmsnorm on d_attn_buf1 slice */
                    for (uint32_t m0 = 0u; m0 < M; ++m0) {
                        cudaMemcpyAsync(d_q_a + static_cast<size_t>(m0) * hy::kQLoraRank,
                                        d_attn_buf1 + static_cast<size_t>(m0) * qkvl_n,
                                        hy::kQLoraRank * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
                        cudaMemcpyAsync(d_kv_a + static_cast<size_t>(m0) * hy::kKvADim,
                                        d_attn_buf1 + static_cast<size_t>(m0) * qkvl_n + hy::kQLoraRank,
                                        hy::kKvADim * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
                    }
                    k_eng_rmsnorm_rows<<<M, 256, 0, e->stream>>>(d_q_a, L.d_q_a_norm, d_q_a, M, hy::kQLoraRank, rms_eps, 0u);
                    e->cur_launches++;
                }

                if (L.q_b_dw.valid()) {
                    if (!use_fused_qkvl) {
                        k_eng_rmsnorm_rows<<<M, 256, 0, e->stream>>>(d_q_a, L.d_q_a_norm, d_q_a, M, hy::kQLoraRank, rms_eps, 0u);
                        e->cur_launches++;
                    }
                    run_dense_dw(e, L.q_b_dw, d_q_a, d_q_b, M);
                } else if (!need_sparse && M <= 16u && e->d_xq8 && (hy::kQLoraRank <= e->xq8_max_k) &&
                           dp4a_affine_ok(L.q_b_proj) && !L.q_b_proj.d_bias && !use_fused_qkvl) {
                    bloodengine::spark::dp4a::launch_dp4a_rmsnorm_q8_g64(
                        d_q_a, L.d_q_a_norm, e->d_xq8, e->d_xsc, e->d_xsum,
                        M, hy::kQLoraRank, rms_eps, 0u, 0u, e->stream, true);
                    bloodengine::spark::dp4a::launch_dp4a_affine_linear_g64(
                        reinterpret_cast<const uint32_t*>(L.q_b_proj.d_w),
                        reinterpret_cast<const __nv_bfloat16*>(L.q_b_proj.d_s),
                        reinterpret_cast<const __nv_bfloat16*>(L.q_b_proj.d_b),
                        e->d_xq8, e->d_xsc, e->d_xsum, d_q_b,
                        M, L.q_b_proj.N, L.q_b_proj.K, L.q_b_proj.bits, L.q_b_proj.gs, L.q_b_proj.wpr,
                        e->stream, true);
                    e->cur_launches += 2u;
                } else {
                    if (!use_fused_qkvl) {
                        k_eng_rmsnorm_rows<<<M, 256, 0, e->stream>>>(d_q_a, L.d_q_a_norm, d_q_a, M, hy::kQLoraRank, rms_eps, 0u);
                        e->cur_launches++;
                    }
                    hy41_run_linear(e, L.q_b_proj, d_q_a, d_q_b, M, true);
                }

                if (L.d_w_uk_fp8 != nullptr) {
                    hy::launch_hy41_mla_q_absorb_fp8(
                        d_q_b, L.d_w_uk_fp8, L.d_w_uk_sc, inv_freq, d_q_abs, d_q_pe,
                        M, L.h_loc, hy::kQkHeadDim, eff_pos, d_pos_ptr, L.rope_theta, 1u, e->stream);
                } else {
                    hy::launch_hy41_mla_q_absorb(
                        d_q_b, L.d_w_uk_bf16, inv_freq, d_q_abs, d_q_pe,
                        M, L.h_loc, hy::kQkHeadDim, eff_pos, d_pos_ptr, L.rope_theta, 1u, e->stream);
                }
                e->cur_launches++;

                mark(be_engine::PB_ATTN_KV);
                if (!L.is_dsa) {
                    if (kv_already_cached) {
                        const uint32_t kb   = (eff_pos + 1u > hy::kSlidingWindow) ? (eff_pos + 1u - hy::kSlidingWindow) : 0u;
                        const uint32_t kv_n = (!graph_capturing && M > 16u && eff_pos + M > kb) ? (eff_pos + M - kb) : 0u;
                        if (kv_n > 0u) ensure_mla_fp8_scratch(kv_n);
                        hy::launch_hy41_mla_sdpa_sink(
                            d_q_abs, d_q_pe,
                            L.d_ckv_cache, L.d_ckv_scale, L.d_kpe_cache, L.d_kpe_scale,
                            L.d_sinks, nullptr, d_out_lat, M, L.h_loc, eff_pos, d_pos_ptr,
                            max_seq, L.kv_ring_cap, 0u, hy::kSlidingWindow, 0u, 0u,
                            kv_mode, e->stream, hy::kMlaScale, d_mla_split, (L.h_loc <= 32u) ? 16u : 8u,
                            (kv_n > 0u) ? d_mla_fp8_kv : nullptr, (kv_n > 0u) ? d_mla_fp8_sc : nullptr);
                        e->cur_launches += (M <= 16u && d_mla_split) ? 2u : ((kv_n > 0u && d_mla_fp8_kv) ? 2u : 1u);
                    } else {
                        const uint32_t step = (L.kv_ring_cap > hy::kSlidingWindow)
                                                  ? (L.kv_ring_cap - hy::kSlidingWindow)
                                                  : M;
                        for (uint32_t m0 = 0u; m0 < M; m0 += step) {
                            const uint32_t mc = std::min<uint32_t>(step, M - m0);
                            const uint32_t cur_p = eff_pos + m0;
                            const uint32_t kb = (cur_p + 1u > hy::kSlidingWindow) ? (cur_p + 1u - hy::kSlidingWindow) : 0u;
                            const uint32_t kv_n = (!graph_capturing && mc > 16u && cur_p + mc > kb) ? (cur_p + mc - kb) : 0u;
                            if (kv_n > 0u) ensure_mla_fp8_scratch(kv_n);
                            hy::launch_hy41_kv_norm_rope_cache(
                                d_kv_a + static_cast<size_t>(m0) * hy::kKvADim,
                                L.d_kv_a_norm, d_inv_freq_swa,
                                L.d_ckv_cache, L.d_ckv_scale, L.d_kpe_cache, L.d_kpe_scale,
                                nullptr, nullptr, mc, hy::kKvADim, cur_p, d_pos_ptr,
                                max_seq, L.kv_ring_cap, 0u, kv_mode, hy::kRopeThetaSwa, e->stream, rms_eps);
                            hy::launch_hy41_mla_sdpa_sink(
                                d_q_abs + static_cast<size_t>(m0) * L.h_loc * hy::kKvLoraRank,
                                d_q_pe  + static_cast<size_t>(m0) * L.h_loc * hy::kQkRopeDim,
                                L.d_ckv_cache, L.d_ckv_scale, L.d_kpe_cache, L.d_kpe_scale,
                                L.d_sinks, nullptr,
                                d_out_lat + static_cast<size_t>(m0) * L.h_loc * hy::kKvLoraRank,
                                mc, L.h_loc, cur_p, d_pos_ptr,
                                max_seq, L.kv_ring_cap, 0u, hy::kSlidingWindow, 0u, 0u,
                                kv_mode, e->stream, hy::kMlaScale, d_mla_split, (L.h_loc <= 32u) ? 16u : 8u,
                                (kv_n > 0u) ? d_mla_fp8_kv : nullptr, (kv_n > 0u) ? d_mla_fp8_sc : nullptr);
                            e->cur_launches += (mc <= 16u && d_mla_split) ? 3u : ((kv_n > 0u && d_mla_fp8_kv) ? 3u : 2u);
                        }
                    }
                } else {
                    /* DSA Layer */
                    if (!kv_already_cached) {
                        if (dcp_size > 1u) {
                            (void)hy::hy41_launch_pdl(e->stream, dim3(M), dim3(256u), 0u, true,
                                bloodengine::spark::hy41_rt::k_hy41_dcp_kv_norm_rope_cache_f32,
                                d_kv_a, L.d_kv_a_norm, d_inv_freq_dsa,
                                L.d_ckv_cache, L.d_ckv_scale, L.d_kpe_cache, L.d_kpe_scale,
                                M, hy::kKvADim, eff_pos, d_pos_ptr,
                                L.kv_row_cap, kv_mode, hy::kRopeThetaDsa, rms_eps, dcp_rank, dcp_size);
                        } else {
                            hy::launch_hy41_kv_norm_rope_cache(
                                d_kv_a, L.d_kv_a_norm, d_inv_freq_dsa,
                                L.d_ckv_cache, L.d_ckv_scale, L.d_kpe_cache, L.d_kpe_scale,
                                nullptr, nullptr, M, hy::kKvADim, eff_pos, d_pos_ptr,
                                max_seq, 0u, 0u, kv_mode, hy::kRopeThetaDsa, e->stream, rms_eps);
                        }
                        e->cur_launches++;
                    }

                    if (do_ix_tok) {
                        if (!ix_tok_fused) {
                            if (L.ix_tok_k_dw.valid()) run_dense_dw(e, L.ix_tok_k_dw, d_xnorm, ktok_dst, M);
                            else                       run_linear(e, L.ix_tok_k_proj, d_xnorm, ktok_dst, M, true);
                        }
                        k_eng_rmsnorm_rows<<<M, 256, 0, e->stream>>>(
                            ktok_dst, L.d_ix_tok_k_norm, ktok_dst, M, hy::kIdxHeadDim, rms_eps, 0u);
                        e->cur_launches++;

                        if (dcp_size > 1u) {
                            (void)hy::hy41_launch_pdl(e->stream, dim3(M), dim3(128u), 0u, true,
                                bloodengine::spark::hy41_rt::k_hy41_dcp_write_ktok_f32,
                                ktok_dst, L.d_k_tok_cache, M, eff_pos, d_pos_ptr,
                                L.k_tok_cap, dcp_rank, dcp_size);
                            e->cur_launches++;
                        } else if (d_meta_ptr != nullptr) {
                            hy::k_hy41_copy_ktok_meta<<<M, 256, 0, e->stream>>>(
                                ktok_dst, L.d_k_tok_cache, d_meta_ptr, M, max_seq);
                            hy::k_hy41_dsa_pool_group4_meta<<<1, 256, 0, e->stream>>>(
                                L.d_k_tok_cache, L.d_ix_w_kv, L.d_ix_w_kg, L.d_ix_intra_ape,
                                L.d_ix_key_norm, d_inv_freq_dsa, L.d_k_grp_cache,
                                d_meta_ptr, hy::kRopeThetaDsa, rms_eps);
                            e->cur_launches += 2u;
                        } else {
                            const uint32_t g_first = eff_pos >> 2u;
                            const uint32_t g_end   = (eff_pos + M) >> 2u;
                            if (g_end > g_first) {
                                hy::launch_hy41_dsa_pool_group4(
                                    L.d_k_tok_cache + static_cast<size_t>(g_first) * 4ULL * hy::kIdxHeadDim,
                                    L.d_ix_w_kv, L.d_ix_w_kg, L.d_ix_intra_ape, L.d_ix_key_norm, d_inv_freq_dsa,
                                    L.d_k_grp_cache, g_end - g_first, g_first, g_first * 4u,
                                    e->stream, hy::kRopeThetaDsa, rms_eps);
                                e->cur_launches++;
                            }
                        }
                    }

                    if (dcp_size > 1u && e->roce != nullptr) {
                        if (!ensure_dcp_scratch(M)) return false;
                        const uint32_t h_max    = (dcp_dsa_h_max > 0u) ? dcp_dsa_h_max : L.h_loc;
                        const uint32_t grp_base = (tp_rank / dcp_size) * dcp_size;
                        for (uint32_t m0 = 0u; m0 < M; m0 += kDcpChunkM) {
                            const uint32_t mc     = std::min<uint32_t>(kDcpChunkM, M - m0);
                            const int32_t* sp_dev = (m0 == 0u) ? d_pos_ptr : nullptr;
                            const size_t q_loc_b  = static_cast<size_t>(mc) * h_max * hy::kKvADim * sizeof(float);
                            const size_t pkt_b    = static_cast<size_t>(mc) * h_max * 514ULL * sizeof(float);
                            const float* qa_c  = d_q_abs   + static_cast<size_t>(m0) * L.h_loc * hy::kKvLoraRank;
                            const float* qp_c  = d_q_pe    + static_cast<size_t>(m0) * L.h_loc * hy::kQkRopeDim;
                            float*       out_c = d_out_lat + static_cast<size_t>(m0) * L.h_loc * hy::kKvLoraRank;

                            (void)hy::hy41_launch_pdl(e->stream, dim3(h_max, mc), dim3(256u), 0u, true,
                                bloodengine::spark::hy41_rt::k_hy41_dcp_pack_q_pad<float>,
                                qa_c, qp_c, d_dcp_q_pad, mc, L.h_loc, h_max);
                            e->cur_launches++;
                            if (!check_roce_rc(e, be_roce_allgather_fp8(e->roce, d_dcp_q_pad, d_dcp_q_all, q_loc_b, e->stream),
                                               "hy41_dcp_q_ag")) {
                                return false;
                            }
                            e->cur_launches++;
                            for (uint32_t p = 0u; p < dcp_size; ++p) {
                                const uint32_t owner_r = grp_base + p;
                                const float* q_owner = d_dcp_q_all + static_cast<size_t>(owner_r) * mc * h_max * hy::kKvADim;
                                (void)hy::hy41_launch_pdl(e->stream, dim3(h_max, mc), dim3(256u), 0u, true,
                                    bloodengine::spark::hy41_rt::k_hy41_dcp_mla_sdpa_part,
                                    q_owner, L.d_ckv_cache, L.d_ckv_scale, L.d_kpe_cache, L.d_kpe_scale,
                                    d_dcp_pkt_loc, mc, h_max, L.kv_row_cap,
                                    eff_pos + m0, sp_dev, kv_mode, hy::kMlaScale, dcp_rank, dcp_size);
                                e->cur_launches++;
                                if (!check_roce_rc(e, be_roce_allgather_fp8(e->roce, d_dcp_pkt_loc, d_dcp_pkt_all, pkt_b, e->stream),
                                                   "hy41_dcp_lse_ag")) {
                                    return false;
                                }
                                e->cur_launches++;
                                if (p == dcp_rank) {
                                    const float* pkt_grp = d_dcp_pkt_all + static_cast<size_t>(grp_base) * mc * h_max * 514ULL;
                                    (void)hy::hy41_launch_pdl(e->stream, dim3(L.h_loc, mc), dim3(256u), 0u, true,
                                        bloodengine::spark::hy41_rt::k_hy41_dcp_online_lse_merge_sink<float>,
                                        pkt_grp, L.d_sinks, out_c, mc, L.h_loc, h_max, dcp_size);
                                    e->cur_launches++;
                                }
                            }
                        }
                    } else if (!need_sparse) {
                        if (!graph_capturing && M > 16u) ensure_mla_fp8_scratch(eff_pos + M);
                        hy::launch_hy41_mla_sdpa_sink(
                            d_q_abs, d_q_pe,
                            L.d_ckv_cache, L.d_ckv_scale, L.d_kpe_cache, L.d_kpe_scale,
                            L.d_sinks, nullptr, d_out_lat, M, L.h_loc, eff_pos, d_pos_ptr,
                            max_seq, 0u, 0u, 0u, 0u, 0u, kv_mode, e->stream, hy::kMlaScale,
                            d_mla_split, (L.h_loc <= 32u) ? 16u : 8u,
                            (!graph_capturing && M > 16u) ? d_mla_fp8_kv : nullptr,
                            (!graph_capturing && M > 16u) ? d_mla_fp8_sc : nullptr);
                        e->cur_launches += (M <= 16u && d_mla_split) ? 2u : ((!graph_capturing && M > 16u && d_mla_fp8_kv) ? 2u : 1u);
                    } else if (d_meta_ptr != nullptr) {
                        /* CUDA-Graph-safe Meta Sparse DSA (M <= 8, eff_pos >= 2048!) */
                        if (L.ix_q_dw.valid()) run_dense_dw(e, L.ix_q_dw, d_q_a, d_q_ix, M);
                        else                   run_linear(e, L.ix_q_proj, d_q_a, d_q_ix, M, true);
                        hy::launch_hy41_rope_interleaved_tail64(
                            d_q_ix, d_inv_freq_dsa, M, hy::kIdxHeads, hy::kIdxHeadDim,
                            0u, d_pos_ptr, hy::kRopeThetaDsa, e->stream);
                        run_bf16_exact_or_linear(e, L.ix_w_proj, d_xnorm, d_w_ix, M);
                        hy::k_hy41_dsa_scores_vec_meta<<<dim3(64u, M), 256, 0, e->stream>>>(
                            d_q_ix, d_w_ix, L.d_k_grp_cache, d_dsa_scores, d_meta_ptr, M, dsa_score_stride);
                        hy::k_hy41_dsa_topk512_from_scores_meta<<<M, 256, 0, e->stream>>>(
                            d_dsa_scores, d_topk_toks, d_meta_ptr, M, dsa_score_stride);
                        hy::launch_hy41_mla_sdpa_sink(
                            d_q_abs, d_q_pe,
                            L.d_ckv_cache, L.d_ckv_scale, L.d_kpe_cache, L.d_kpe_scale,
                            L.d_sinks, d_topk_toks, d_out_lat, M, L.h_loc, 0u, d_pos_ptr,
                            max_seq, 0u, 0u, 0u, hy::kIdxTopK, hy::kIdxTopK, kv_mode, e->stream, hy::kMlaScale,
                            d_mla_split, (L.h_loc <= 32u) ? 16u : 8u);
                        e->cur_launches += d_mla_split ? 5u : 4u;
                        if (dfly.loaded && L.dfly_target_slot >= 0) {
                            cudaMemcpyAsync(dfly.d_last_topk[L.dfly_target_slot], d_topk_toks,
                                            static_cast<size_t>(M) * hy::kIdxTopK * sizeof(int32_t),
                                            cudaMemcpyDeviceToDevice, e->stream);
                        }
                    } else {
                        const uint32_t m_dense  = (eff_pos < hy::kIdxTopK) ? (hy::kIdxTopK - eff_pos) : 0u;
                        const uint32_t m_sparse = M - m_dense;
                        const uint32_t s_pos    = eff_pos + m_dense;
                        if (m_dense > 0u) {
                            if (m_dense > 16u) ensure_mla_fp8_scratch(eff_pos + m_dense);
                            hy::launch_hy41_mla_sdpa_sink(
                                d_q_abs, d_q_pe,
                                L.d_ckv_cache, L.d_ckv_scale, L.d_kpe_cache, L.d_kpe_scale,
                                L.d_sinks, nullptr, d_out_lat, m_dense, L.h_loc, eff_pos, nullptr,
                                max_seq, 0u, 0u, 0u, 0u, 0u, kv_mode, e->stream, hy::kMlaScale,
                                d_mla_split, (L.h_loc <= 32u) ? 16u : 8u,
                                (m_dense > 16u) ? d_mla_fp8_kv : nullptr, (m_dense > 16u) ? d_mla_fp8_sc : nullptr);
                            e->cur_launches += (m_dense <= 16u && d_mla_split) ? 2u : ((m_dense > 16u && d_mla_fp8_kv) ? 2u : 1u);
                        }
                        const uint32_t g_total = (eff_pos + M) >> 2u;
                        ensure_dsa_scratch(m_sparse, g_total);
                        if (m_sparse > 16u) ensure_mla_fp8_scratch(std::min<uint32_t>(eff_pos + M, max_seq));
                        if (L.ix_q_dw.valid()) run_dense_dw(e, L.ix_q_dw, d_q_a + static_cast<size_t>(m_dense) * hy::kQLoraRank, d_q_ix, m_sparse);
                        else                   run_linear(e, L.ix_q_proj, d_q_a + static_cast<size_t>(m_dense) * hy::kQLoraRank, d_q_ix, m_sparse, true);
                        hy::launch_hy41_rope_interleaved_tail64(
                            d_q_ix, d_inv_freq_dsa, m_sparse, hy::kIdxHeads, hy::kIdxHeadDim,
                            s_pos, nullptr, hy::kRopeThetaDsa, e->stream);
                        run_bf16_exact_or_linear(e, L.ix_w_proj, d_xnorm + static_cast<size_t>(m_dense) * D, d_w_ix, m_sparse);
                        hy::launch_hy41_dsa_score_topk512(
                            d_q_ix, d_w_ix, L.d_k_grp_cache,
                            nullptr, d_topk_toks, (g_total > hy::kIdxHistTopK) ? d_dsa_scores : nullptr,
                            m_sparse, s_pos, nullptr, g_total, dsa_score_stride, e->stream);
                        hy::launch_hy41_mla_sdpa_sink(
                            d_q_abs + static_cast<size_t>(m_dense) * L.h_loc * hy::kKvLoraRank,
                            d_q_pe  + static_cast<size_t>(m_dense) * L.h_loc * hy::kQkRopeDim,
                            L.d_ckv_cache, L.d_ckv_scale, L.d_kpe_cache, L.d_kpe_scale,
                            L.d_sinks, d_topk_toks,
                            d_out_lat + static_cast<size_t>(m_dense) * L.h_loc * hy::kKvLoraRank,
                            m_sparse, L.h_loc, s_pos, nullptr,
                            max_seq, 0u, 0u, 0u, hy::kIdxTopK, hy::kIdxTopK, kv_mode, e->stream, hy::kMlaScale,
                            d_mla_split, (L.h_loc <= 32u) ? 16u : 8u,
                            (m_sparse > 16u) ? d_mla_fp8_kv : nullptr, (m_sparse > 16u) ? d_mla_fp8_sc : nullptr);
                        e->cur_launches += (m_sparse <= 16u && d_mla_split) ? 5u : ((m_sparse > 16u && d_mla_fp8_kv) ? 5u : 4u);

                        if (dfly.loaded && L.dfly_target_slot >= 0) {
                            const int slot = L.dfly_target_slot;
                            if (m_sparse <= 16u) {
                                cudaMemcpyAsync(dfly.d_last_topk[slot], d_topk_toks,
                                                static_cast<size_t>(m_sparse) * hy::kIdxTopK * sizeof(int32_t),
                                                cudaMemcpyDeviceToDevice, e->stream);
                                dfly.last_topk_start_pos[slot] = s_pos;
                                dfly.last_topk_rows[slot]      = m_sparse;
                            } else {
                                cudaMemcpyAsync(dfly.d_last_topk[slot],
                                                d_topk_toks + static_cast<size_t>(m_sparse - 1u) * hy::kIdxTopK,
                                                hy::kIdxTopK * sizeof(int32_t),
                                                cudaMemcpyDeviceToDevice, e->stream);
                                dfly.last_topk_start_pos[slot] = s_pos + m_sparse - 1u;
                                dfly.last_topk_rows[slot]      = 1u;
                            }
                        }
                    }
                }

                /* V-Unembed + Sigmoid Gate (zero-copy gate from qkvl when fused!) */
                if (L.d_w_uv_fp8 != nullptr) {
                    hy::launch_hy41_mla_v_unembed_gate_fp8(
                        d_out_lat, L.d_w_uv_fp8, L.d_w_uv_sc, gate_ptr, d_attn_out,
                        M, L.h_loc, gate_str, e->stream);
                } else {
                    hy::launch_hy41_mla_v_unembed_gate(
                        d_out_lat, L.d_w_uv_bf16, gate_ptr, d_attn_out,
                        M, L.h_loc, gate_str, e->stream);
                }
                e->cur_launches++;
            }

            /* `o_proj` -> TP AllReduce -> `post_proj_norm` */
            if (L.o_proj_dw.valid() && (M > 16u || !aff_ok_468(L.o_proj))) run_dense_dw(e, L.o_proj_dw, d_attn_out, d_branch, M);
            else                     hy41_run_linear(e, L.o_proj, d_attn_out, d_branch, M, true);
            if (!hy41_allreduce_f32(e, d_branch, static_cast<size_t>(M) * D, "hy41_o_ar")) return false;
            if (L.d_post_proj_norm) {
                k_eng_rmsnorm_rows<<<M, 256, 0, e->stream>>>(d_branch, L.d_post_proj_norm, d_branch, M, D, rms_eps, 0u);
                e->cur_launches++;
            }

            /* ---- 2C. Super-iHC Fused Transition (Attn Post-Expand + MLP Pre-Norm) ---- */
            mark(be_engine::PB_NORM_HC);
            run_ihc_step(true, L.d_hc_mlp_fn_bf16, L.d_hc_mlp_fn, L.d_hc_mlp_base, L.d_hc_mlp_scale, L.d_post_attn_norm, next_post);
            std::swap(cur_post, next_post);

            /* ---- 2D. MLP (L0 Dense 13824 or L1..41 512E Top-16 LatentMoE) ---- */
            mark(be_engine::PB_MOE_MLP);
            invalidate_fp8_x(e); /* d_xnorm is new */
            if (!L.is_moe) {
                if (L.l0_gu_dw.valid() && L.l0_dn_dw.valid()) {
                    run_dense_dw(e, L.l0_gu_dw, d_xnorm, d_work_a, M);
                    hy::k_hy41_swiglu_interleaved_rows<<<dim3((L.dense_inter_loc + 255u) / 256u, M), 256, 0, e->stream>>>(
                        d_work_a, d_l0_act, M, L.dense_inter_loc);
                    e->cur_launches++;
                    run_dense_dw(e, L.l0_dn_dw, d_l0_act, d_branch, M);
                } else if (M <= 16u && e->d_xq8 && e->d_act_q8 && (D <= e->xq8_max_k) &&
                           (L.dense_inter_loc <= e->act_q8_max_k) && gu_dp4a_ok(L.gate_proj, L.up_proj)) {
                    const bool dn_dp4a = dp4a_affine_ok(L.down_proj) && !L.down_proj.d_bias;
                    bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                        d_xnorm, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, M, D,
                        1e-6f, 0u, 0u, 0u, e->stream, true);
                    bloodengine::spark::dp4a::launch_dp4a_affine_fused_gu_swiglu_g64(
                        reinterpret_cast<const uint32_t*>(L.gate_proj.d_w), reinterpret_cast<const __nv_bfloat16*>(L.gate_proj.d_s), reinterpret_cast<const __nv_bfloat16*>(L.gate_proj.d_b),
                        reinterpret_cast<const uint32_t*>(L.up_proj.d_w),   reinterpret_cast<const __nv_bfloat16*>(L.up_proj.d_s),   reinterpret_cast<const __nv_bfloat16*>(L.up_proj.d_b),
                        e->d_xq8, e->d_xsc, e->d_xsum,
                        dn_dp4a ? nullptr : d_l0_act,
                        dn_dp4a ? e->d_act_q8 : nullptr, e->d_act_sc, e->d_act_sum,
                        M, L.dense_inter_loc, D, L.gate_proj.bits, L.up_proj.bits, L.gate_proj.gs,
                        L.gate_proj.wpr, L.up_proj.wpr, 0u, 0.0f, e->stream, true);
                    e->cur_launches += 2u;
                    if (dn_dp4a) {
                        bloodengine::spark::dp4a::launch_dp4a_affine_linear_g64(
                            reinterpret_cast<const uint32_t*>(L.down_proj.d_w),
                            reinterpret_cast<const __nv_bfloat16*>(L.down_proj.d_s),
                            reinterpret_cast<const __nv_bfloat16*>(L.down_proj.d_b),
                            e->d_act_q8, e->d_act_sc, e->d_act_sum, d_branch,
                            M, L.down_proj.N, L.down_proj.K, L.down_proj.bits, L.down_proj.gs, L.down_proj.wpr,
                            e->stream, true);
                        e->cur_launches++;
                    } else {
                        run_linear(e, L.down_proj, d_l0_act, d_branch, M, true);
                    }
                } else if (hy41_run_exl3_mlp_m16(e, L.gate_proj, L.up_proj, L.down_proj, L.exl3_l0_same_su,
                                                 d_xnorm, d_branch, M, 0u, 0.0f)) {
                    /* Native 0-ULP Law-7 Fused EXL3 Gate+Up+SwiGLU + Down completed */
                } else {
                    hy41_run_linear(e, L.gate_proj, d_xnorm, d_l0_gate, M, true, (M >= 17u) ? &L.up_proj : nullptr);
                    hy41_run_linear(e, L.up_proj,   d_xnorm, d_l0_up,   M, true, (M >= 17u) ? &L.down_proj : nullptr);
                    hy::k_hy41_clamped_swiglu<<<dim3((L.dense_inter_loc + 255u) / 256u, M), 256, 0, e->stream>>>(
                        d_l0_gate, d_l0_up, d_l0_act, M, L.dense_inter_loc, 0.0f);
                    e->cur_launches++;
                    hy41_run_linear(e, L.down_proj, d_l0_act, d_branch, M, true);
                }
                if (!hy41_allreduce_f32(e, d_branch, static_cast<size_t>(M) * D, "hy41_l0_down_ar")) return false;
            } else {
                const bool has_sh = (L.sh_inter_loc > 0u) && (L.lat_sh_gu_dw.valid() || L.sh_gate.kind != MAT_NONE);
                bool sh_act_ready = false;
                bool sh_out_ready = false;
                float* sh_act_ptr = d_sh_act;

                if (L.lat_sh_gu_dw.valid()) {
                    /* Wave 10A Fused lat_down + sh_gate + sh_up (1 launch!) + split+SwiGLU! */
                    run_dense_dw(e, L.lat_sh_gu_dw, d_xnorm, d_work_b, M);
                    hy::k_hy41_split_lat_sh_swiglu<<<dim3((std::max<uint32_t>(latent_dim, L.sh_inter_loc) + 255u) / 256u, M), 256, 0, e->stream>>>(
                        d_work_b, d_lat_in, d_attn_buf0, M, latent_dim, L.sh_inter_loc);
                    e->cur_launches++;
                    sh_act_ptr   = d_attn_buf0;
                    sh_act_ready = true;
                } else if (L.lat_dn_dw.valid()) {
                    run_dense_dw(e, L.lat_dn_dw, d_xnorm, d_lat_in, M);
                } else if (M <= 16u && e->d_xq8 && (D <= e->xq8_max_k) &&
                           dp4a_affine_ok(L.lat_down_proj) && !L.lat_down_proj.d_bias) {
                    bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                        d_xnorm, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, M, D,
                        1e-6f, 0u, 0u, 0u, e->stream, true);
                    bloodengine::spark::dp4a::launch_dp4a_affine_linear_g64(
                        reinterpret_cast<const uint32_t*>(L.lat_down_proj.d_w),
                        reinterpret_cast<const __nv_bfloat16*>(L.lat_down_proj.d_s),
                        reinterpret_cast<const __nv_bfloat16*>(L.lat_down_proj.d_b),
                        e->d_xq8, e->d_xsc, e->d_xsum, d_lat_in,
                        M, L.lat_down_proj.N, L.lat_down_proj.K, L.lat_down_proj.bits, L.lat_down_proj.gs, L.lat_down_proj.wpr,
                        e->stream, true);
                    e->cur_launches += 2u;

                    if (has_sh && e->d_act_q8 && (L.sh_inter_loc <= e->act_q8_max_k) && gu_dp4a_ok(L.sh_gate, L.sh_up)) {
                        const bool sh_dn_dp4a = dp4a_affine_ok(L.sh_down) && !L.sh_down.d_bias;
                        bloodengine::spark::dp4a::launch_dp4a_affine_fused_gu_swiglu_g64(
                            reinterpret_cast<const uint32_t*>(L.sh_gate.d_w), reinterpret_cast<const __nv_bfloat16*>(L.sh_gate.d_s), reinterpret_cast<const __nv_bfloat16*>(L.sh_gate.d_b),
                            reinterpret_cast<const uint32_t*>(L.sh_up.d_w),   reinterpret_cast<const __nv_bfloat16*>(L.sh_up.d_s),   reinterpret_cast<const __nv_bfloat16*>(L.sh_up.d_b),
                            e->d_xq8, e->d_xsc, e->d_xsum,
                            sh_dn_dp4a ? nullptr : d_sh_act,
                            sh_dn_dp4a ? e->d_act_q8 : nullptr, e->d_act_sc, e->d_act_sum,
                            M, L.sh_inter_loc, D, L.sh_gate.bits, L.sh_up.bits, L.sh_gate.gs,
                            L.sh_gate.wpr, L.sh_up.wpr, 0u, 0.0f, e->stream, true);
                        e->cur_launches++;
                        if (sh_dn_dp4a) {
                            bloodengine::spark::dp4a::launch_dp4a_affine_linear_g64(
                                reinterpret_cast<const uint32_t*>(L.sh_down.d_w),
                                reinterpret_cast<const __nv_bfloat16*>(L.sh_down.d_s),
                                reinterpret_cast<const __nv_bfloat16*>(L.sh_down.d_b),
                                e->d_act_q8, e->d_act_sc, e->d_act_sum, d_sh_out,
                                M, L.sh_down.N, L.sh_down.K, L.sh_down.bits, L.sh_down.gs, L.sh_down.wpr,
                                e->stream, true);
                            e->cur_launches++;
                        } else {
                            run_linear(e, L.sh_down, d_sh_act, d_sh_out, M, true);
                        }
                        sh_out_ready = true;
                    }
                } else {
                    if (M >= 17u && has_sh && !L.sh_dn_dw.valid()) {
                        /* Prefill d_xnorm locality + double-buffered FP8 / L2-tiled EXL3 across sh_gate, sh_up, lat_down, router! */
                        hy41_run_linear(e, L.sh_gate, d_xnorm, d_sh_gate, M, true, &L.sh_up);
                        hy41_run_linear(e, L.sh_up,   d_xnorm, d_sh_up,   M, true, &L.lat_down_proj);
                        hy::k_hy41_clamped_swiglu<<<dim3((L.sh_inter_loc + 255u) / 256u, M), 256, 0, e->stream>>>(
                            d_sh_gate, d_sh_up, d_sh_act, M, L.sh_inter_loc, 0.0f);
                        e->cur_launches++;
                        sh_act_ptr   = d_sh_act;
                        sh_act_ready = true;
                        hy41_run_linear(e, L.lat_down_proj, d_xnorm, d_lat_in, M, true, &L.moe_router);
                    } else {
                        hy41_run_linear(e, L.lat_down_proj, d_xnorm, d_lat_in, M, true, &L.moe_router);
                    }
                }

                /* Routed 512E Top-16 LatentMoE: Dedicated Wave 10A Blackwell NVFP4 Engine vs generic 3D MoE */
                if (L.moe_gate.kind == bloodengine::spark::moe3d::MOE3D_NVFP4 &&
                    (graph_capturing ? (nvfp4_sc.d_mid != nullptr && M <= nvfp4_sc.m_cap) : nvfp4_sc.ensure(M, L.moe_gate.N))) {
                    if (L.router_dw.valid()) run_dense_dw(e, L.router_dw, d_xnorm, nvfp4_sc.d_router_lg, M);
                    else                     run_bf16_exact_or_linear(e, L.moe_router, d_xnorm, nvfp4_sc.d_router_lg, M);
                    hy::k_hy41_moe_router_topk16<<<M, 256, 0, e->stream>>>(
                        nvfp4_sc.d_router_lg, L.d_router_bias, nvfp4_sc.d_route_ids, nvfp4_sc.d_route_w, M, routed_scale);
                    e->cur_launches++;
                    e->cur_launches += hy::launch_hy41_nvfp4_latent_moe(
                        d_lat_in, nvfp4_sc.d_route_ids, nvfp4_sc.d_route_w,
                        reinterpret_cast<const uint8_t*>(L.moe_gate.d_w), reinterpret_cast<const uint8_t*>(L.moe_gate.d_s), reinterpret_cast<const float*>(L.moe_gate.d_b),
                        reinterpret_cast<const uint8_t*>(L.moe_up.d_w),   reinterpret_cast<const uint8_t*>(L.moe_up.d_s),   reinterpret_cast<const float*>(L.moe_up.d_b),
                        reinterpret_cast<const uint8_t*>(L.moe_down.d_w), reinterpret_cast<const uint8_t*>(L.moe_down.d_s), reinterpret_cast<const float*>(L.moe_down.d_b),
                        d_lat_out, nvfp4_sc, M, L.moe_gate.N, clamp_limit, e->stream);
                } else {
                    run_moe3d_forward_hy41_det(
                        e, L.moe_router, L.d_router_bias,
                        L.moe_gate, L.moe_up, L.moe_down,
                        d_lat_in, d_xnorm, d_lat_out, M,
                        &layers[li].d_moe_down_exp_max,
                        layers[li].d_moe_gate_amax,
                        layers[li].d_moe_up_amax,
                        layers[li].d_moe_down_amax);
                }

                /* Linearity fusion: `lat_up + sh_down` -> ONE SINGLE AllReduce of `[M, 3072]`! */
                if (has_sh && sh_act_ready && M <= 16u &&
                    L.lat_up_dw.kind == hy::HY41_DENSE_MXFP8 && L.sh_dn_dw.kind == hy::HY41_DENSE_MXFP8 &&
                    hy::launch_hy41_mxfp8_dual_add(d_lat_out, L.lat_up_dw, sh_act_ptr, L.sh_dn_dw, d_branch, M, e->stream)) {
                    e->cur_launches++;
                } else {
                    if (L.lat_up_dw.valid()) run_dense_dw(e, L.lat_up_dw, d_lat_out, d_branch, M);
                    else                     hy41_run_linear(e, L.lat_up_proj, d_lat_out, d_branch, M, /*add_bias=*/(tp_rank == 0u),
                                                             (M >= 17u && has_sh && !sh_out_ready && sh_act_ready && !L.sh_dn_dw.valid()) ? &L.sh_down : nullptr);

                    if (has_sh) {
                        if (!sh_out_ready) {
                            if (!sh_act_ready &&
                                hy41_run_exl3_mlp_m16(e, L.sh_gate, L.sh_up, L.sh_down, L.exl3_sh_same_su,
                                                      d_xnorm, d_sh_out, M, 0u, 0.0f)) {
                                sh_out_ready = true;
                            }
                            if (!sh_out_ready) {
                                if (!sh_act_ready) {
                                    hy41_run_linear(e, L.sh_gate, d_xnorm, d_sh_gate, M, true);
                                    hy41_run_linear(e, L.sh_up,   d_xnorm, d_sh_up,   M, true);
                                    hy::k_hy41_clamped_swiglu<<<dim3((L.sh_inter_loc + 255u) / 256u, M), 256, 0, e->stream>>>(
                                        d_sh_gate, d_sh_up, d_sh_act, M, L.sh_inter_loc, 0.0f);
                                    e->cur_launches++;
                                    sh_act_ptr = d_sh_act;
                                }
                                if (L.sh_dn_dw.valid()) run_dense_dw(e, L.sh_dn_dw, sh_act_ptr, d_sh_out, M);
                                else                    hy41_run_linear(e, L.sh_down, sh_act_ptr, d_sh_out, M, true);
                            }
                        }
                        const size_t tot_md = static_cast<size_t>(M) * D;
                        k_eng_add_f32<<<static_cast<unsigned>((tot_md + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                            d_branch, d_sh_out, tot_md);
                        e->cur_launches++;
                    }
                }

                if (!hy41_allreduce_f32(e, d_branch, static_cast<size_t>(M) * D, "hy41_moe_ar")) return false;
            }
            if (L.d_post_mlp_norm) {
                k_eng_rmsnorm_rows<<<M, 256, 0, e->stream>>>(d_branch, L.d_post_mlp_norm, d_branch, M, D, rms_eps, 0u);
                e->cur_launches++;
            }
            has_pending_post = true;
        }

        if (flush_post_at_end && has_pending_post) {
            mark(be_engine::PB_NORM_HC);
            hy::launch_hy41_ihc_post_expand(d_H, d_branch, cur_post, d_H, M, D, e->stream);
            e->cur_launches++;
            has_pending_post = false;
        }

        if (do_tail) {
            /* 3. Fused final post_expand + `hc_head` 4-gate collapse + `model.norm.weight` -> `e->d_x [M, D]` */
            mark(be_engine::PB_NORM_HC);
            if (d_hc_head_fn_bf16 != nullptr && d_ihc_partial != nullptr && d_ihc_done != nullptr) {
                e->cur_launches += hy::launch_hy41_ihc_fast<true, 4u>(
                    d_H, d_branch, cur_post,
                    d_hc_head_fn_bf16, d_hc_head_base, d_hc_head_scale, e->d_final_norm,
                    e->d_x, nullptr, d_ihc_partial, d_ihc_done, M, D, rms_eps, hy::kHcEps, e->stream);
            } else {
                hy::k_hy41_ihc_super_fused_head<<<M, 256, 0, e->stream>>>(
                    d_H, d_branch, cur_post,
                    d_hc_head_fn, d_hc_head_base, d_hc_head_scale, e->d_final_norm,
                    d_H, e->d_x, M, D, rms_eps, hy::kHcEps);
                e->cur_launches++;
            }

            /* Save post-`model.norm.weight` hidden state(s) for DFly2.1 `fuse012` (rollback-safe for M <= 16!) */
            if (M <= 16u) {
                cudaMemcpyAsync(d_verify_h_post_norm, e->d_x,
                                static_cast<size_t>(M) * D * sizeof(float),
                                cudaMemcpyDeviceToDevice, e->stream);
            }
            cudaMemcpyAsync(d_last_h_post_norm, e->d_x + static_cast<size_t>(M - 1u) * D,
                            static_cast<size_t>(D) * sizeof(float),
                            cudaMemcpyDeviceToDevice, e->stream);

            /* 4. Optional LM Head + Argmax on last token */
            if (compute_logits) {
                mark(be_engine::PB_LM_HEAD);
                run_lm_head_argmax(e, e->d_x + static_cast<size_t>(M - 1u) * D, 1u);
            }
            mark(be_engine::PB_NONE);
        }
        return true;
    }

    /* ============================================================================
     * 2B. Public `forward_rows(...)` — 1-Graph / 5-Subgraph CUDA Graph + Fast Prefill
     * ============================================================================ */
    bool forward_rows(
        be_engine* e,
        const int32_t* d_ids,
        const int32_t* h_ids,
        uint32_t M,
        uint32_t start_pos,
        const int32_t* d_start_pos,
        bool compute_logits)
    {
        namespace hy = bloodengine::spark::hy41;
        if (!e || M == 0u || layers.empty()) return false;
        if (M > graph_scratch_rows) {
            invalidate_graphs();
            if (e->graph_ready) {
                cudaGraphExecDestroy(e->decode_exec);
                cudaGraphDestroy(e->decode_graph);
                e->graph_ready = false;
            }
            graph_scratch_rows = M;
        }
        if (!ensure_scratch(M)) return false;

        /* Resolve concrete host position */
        uint32_t eff_pos = start_pos;
        if (d_start_pos != nullptr) {
            int32_t tmp_pos = 0;
            cudaMemcpyAsync(&tmp_pos, d_start_pos, sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream);
            cudaStreamSynchronize(e->stream);
            eff_pos = static_cast<uint32_t>(tmp_pos);
        }

        /* 12-CTA GPU-Side DSA Indexer Rollback if verify rejected prior tokens */
        if (eff_pos < last_seq_len) {
            rollback_if_needed(e, eff_pos);
        }

        /* Always keep `eng_tok_history` synchronized (enables SAM even when --engram off!) */
        const int32_t* ids_host = h_ids;
        const bool need_host_ids = any_engram_active || (dfly.loaded && dfly.enable_sam);
        if (need_host_ids && !ids_host) {
            h_ids_fallback.resize(M);
            cudaMemcpyAsync(h_ids_fallback.data(), d_ids, static_cast<size_t>(M) * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, e->stream);
            cudaStreamSynchronize(e->stream);
            ids_host = h_ids_fallback.data();
        }
        Hy41EngramTail eng_prev_tail{};
        if (ids_host) {
            if (eng_tok_history.size() > eff_pos) {
                eng_tok_history.resize(eff_pos);
            } else if (eng_tok_history.size() < eff_pos) {
                eng_tok_history.resize(eff_pos, hy::kEngramPadId);
            }
            if (any_engram_active) {
                const int32_t t_m2 = (eff_pos >= 2u) ? eng_tok_history[eff_pos - 2u] : hy::kEngramPadId;
                const int32_t t_m1 = (eff_pos >= 1u) ? eng_tok_history[eff_pos - 1u] : hy::kEngramPadId;
                auto compress_id = [&](int32_t tok) -> int64_t {
                    if (!engram_lookup.empty() && tok >= 0 && static_cast<uint32_t>(tok) < engram_lookup.size()) {
                        return static_cast<int64_t>(engram_lookup[static_cast<size_t>(tok)]);
                    }
                    if (!engram_lookup.empty() && static_cast<uint32_t>(hy::kEngramPadId) < engram_lookup.size()) {
                        return static_cast<int64_t>(engram_lookup[static_cast<size_t>(hy::kEngramPadId)]);
                    }
                    return static_cast<int64_t>(tok);
                };
                eng_prev_tail = Hy41EngramTail{{compress_id(t_m2), compress_id(t_m1)}};
            }
            eng_tok_history.insert(eng_tok_history.end(), ids_host, ids_host + M);
        }

        /* Prepare pipelined async io_uring SSD Engram prefetch BEFORE Layer 0! */
        bool eng_async_inflight[4] = {false, false, false, false};
        struct EngPoolGuard {
            bloodengine::spark::hy41::Hy41EngramAsyncPool* pool;
            bool* inflight;
            ~EngPoolGuard() {
                for (uint32_t s = 0u; s < 4u; ++s) {
                    if (inflight[s]) { pool->wait(s); inflight[s] = false; }
                }
            }
        } eng_guard{&engram_pool, eng_async_inflight};

        uint8_t ssd_engram_mask = 0u;
        if (any_engram_active) {
            bool presub_hit = false;
            if (eng_presub.valid && eng_presub.pos == eff_pos && eng_presub.W == M && ids_host != nullptr && M <= 16u) {
                presub_hit = (std::memcmp(eng_presub.ids, ids_host, static_cast<size_t>(M) * sizeof(int32_t)) == 0);
            }
            if (presub_hit) {
                ssd_engram_mask = eng_presub.ssd_mask;
                for (uint32_t s = 0u; s < hy::kNumEngramLayers; ++s) {
                    eng_async_inflight[s]  = eng_presub.inflight[s];
                    eng_presub.inflight[s] = false;
                }
                eng_presub.valid = false;
                for (uint32_t s = 0u; s < hy::kNumEngramLayers; ++s) {
                    if (!engram[s].active) continue;
                    if (engram[s].reader.d_vram == nullptr && eng_slot_ram[s] &&
                        eng_owner[s] == static_cast<int>(tp_rank)) {
                        const uint8_t eb = static_cast<uint8_t>(eng_cur_buf[s] ^ 1u);
                        eng_staging_use[s][eb].wait();
                        eng_cur_buf[s] = eb;
                        engram[s].reader.read_rows_bf16(h_eng_rows_pin[s], static_cast<size_t>(M) * hy::kEngramHeads,
                                                        h_eng_bf16_pin[s][eb]);
                        cudaMemcpyAsync(d_eng_slot_bf16[s], h_eng_bf16_pin[s][eb],
                                        static_cast<size_t>(M) * hy::kEngramDim * sizeof(__nv_bfloat16),
                                        cudaMemcpyHostToDevice, e->stream);
                        eng_staging_use[s][eb].copied(e->stream);
                    }
                }
                cudaMemcpyAsync(d_eng_mask, h_eng_mask_pin, static_cast<size_t>(M), cudaMemcpyHostToDevice, e->stream);
            } else {
                drain_presub_engram();
                ensure_engram_scratch(M);
                const uint8_t* row_image_mask = build_row_image_mask(ids_host, M);
                bool mask_written = false;
                bool submitted_first_ssd = false;
                for (uint32_t s = 0u; s < hy::kNumEngramLayers; ++s) {
                    if (!engram[s].active) continue;
                    uint32_t* rows_dst = (M <= 16u && h_eng_rows_pin[s]) ? h_eng_rows_pin[s] : h_eng_rows[s].data();
                    uint8_t*  mask_dst = (M <= 16u && h_eng_mask_pin)    ? h_eng_mask_pin    : h_eng_mask.data();
                    hy::hy41_engram_compute_rows(
                        static_cast<int>(s), ids_host, M,
                        engram_lookup.empty() ? nullptr : engram_lookup.data(),
                        static_cast<uint32_t>(engram_lookup.size()),
                        engram[s].primes, eng_prev_tail,
                        rows_dst, mask_written ? nullptr : mask_dst, nullptr, nullptr, row_image_mask);
                    if (rows_dst == h_eng_rows_pin[s]) {
                        std::memcpy(h_eng_rows[s].data(), rows_dst, static_cast<size_t>(M) * hy::kEngramHeads * sizeof(uint32_t));
                    }
                    mask_written = true;
                    if (engram[s].reader.d_vram != nullptr) {
                        /* VRAM-resident: zero host IO, zero graph split */
                    } else if (eng_slot_ram[s]) {
                        /* Partial-RAM pinned on eng_owner[s]: pre-gather into d_eng_slot_bf16[s] on owner rank -> zero graph split! */
                        if (M <= 16u && eng_owner[s] == static_cast<int>(tp_rank)) {
                            const uint8_t eb = static_cast<uint8_t>(eng_cur_buf[s] ^ 1u);
                            eng_staging_use[s][eb].wait();
                            eng_cur_buf[s] = eb;
                            engram[s].reader.read_rows_bf16(rows_dst, static_cast<size_t>(M) * hy::kEngramHeads, h_eng_bf16_pin[s][eb]);
                            cudaMemcpyAsync(d_eng_slot_bf16[s], h_eng_bf16_pin[s][eb],
                                            static_cast<size_t>(M) * hy::kEngramDim * sizeof(__nv_bfloat16),
                                            cudaMemcpyHostToDevice, e->stream);
                            eng_staging_use[s][eb].copied(e->stream);
                        }
                    } else {
                        ssd_engram_mask |= static_cast<uint8_t>(1u << s);
                        if (eng_owner[s] < 0 || eng_owner[s] == static_cast<int>(tp_rank)) {
                            /* For M <= 16, cascade 1 SSD slot at a time (0 NVMe queue contention); for M > 16 prefill, pipeline all */
                            if (M > 16u || !submitted_first_ssd) {
                                const uint8_t eb = static_cast<uint8_t>(eng_cur_buf[s] ^ 1u);
                                eng_staging_use[s][eb].wait();
                                eng_cur_buf[s] = eb;
                                engram_pool.submit(s, &engram[s].reader, rows_dst,
                                                   static_cast<size_t>(M) * hy::kEngramHeads, h_eng_bf16_pin[s][eb]);
                                eng_async_inflight[s] = true;
                                submitted_first_ssd   = true;
                            }
                        }
                    }
                }
                if (mask_written) {
                    const uint8_t* mask_src = (M <= 16u && h_eng_mask_pin) ? h_eng_mask_pin : h_eng_mask.data();
                    cudaMemcpyAsync(d_eng_mask, mask_src, static_cast<size_t>(M), cudaMemcpyHostToDevice, e->stream);
                }
            }
        }

        /* Decide Target CUDA Graph eligibility:
         *  - M in 1..16 (full Rule-0 SpecDec & SAM burst width!), graphs enabled, not straddling 2048 boundary
         *  - Under --profile-ms: ALWAYS graph SpecDec verify (!compute_logits) for PB_VERIFY timing;
         *    for AR (compute_logits), run eager unless BE_HY41_GRAPH_IN_PROF=1 so per-stage buckets work! */
        const bool straddles_2048 = (eff_pos < hy::kIdxTopK) && ((eff_pos + M - 1u) >= hy::kIdxTopK);
        const bool want_graph_now = use_hy41_graphs && (e->opts.use_cuda_graph != 0) &&
                                    !strata_enabled && (dcp_size <= 1u) &&
                                    (M >= 1u && M <= 16u) && !straddles_2048 &&
                                    (d_meta != nullptr && h_meta_pin != nullptr && d_graph_ids != nullptr) &&
                                    (num_layers == hy::kNumLayers || ssd_engram_mask == 0u) &&
                                    (!e->prof_enabled || !compute_logits || graph_in_prof);

        if (want_graph_now) {
            const bool g_sparse = (eff_pos >= hy::kIdxTopK);

            /* Pre-allocate ALL scratch before entering capture so zero cudaMalloc occurs inside capture! */
            if (g_sparse) {
                ensure_dsa_scratch(16u, (max_seq + 3u) / 4u + 1u);
            }
            for (const auto& L : layers) {
                if (!L.is_moe) continue;
                if (L.moe_gate.kind == bloodengine::spark::moe3d::MOE3D_NVFP4) {
                    nvfp4_sc.ensure(16u, L.moe_gate.N);
                } else if (L.moe_gate.kind == bloodengine::spark::moe3d::MOE3D_JANGH2 && use_bf16_act) {
                    nvfp4_sc.ensure(16u, L.moe_gate.N);
                    jangh2_sc.ensure(16u, L.moe_gate.N);
                } else {
                    const size_t need_lg = static_cast<size_t>(std::max<uint32_t>(16u, e->alloc_m_rows)) * num_experts;
                    (void)spark_ensure_moe_grp_scratch(e, 0u, need_lg, 0u);
                    const bool is_exl3_g = (L.moe_gate.kind == bloodengine::spark::moe3d::MOE3D_EXL3);
                    const bool is_exl3_u = (L.moe_up.kind   == bloodengine::spark::moe3d::MOE3D_EXL3);
                    const bool is_exl3_d = (L.moe_down.kind == bloodengine::spark::moe3d::MOE3D_EXL3);
                    const bool need_rg = is_exl3_g || (L.moe_gate.kind == bloodengine::spark::moe3d::MOE3D_JANGT || L.moe_gate.kind == bloodengine::spark::moe3d::MOE3D_JANGH2);
                    const bool need_ru = is_exl3_u || (L.moe_up.kind   == bloodengine::spark::moe3d::MOE3D_JANGT || L.moe_up.kind   == bloodengine::spark::moe3d::MOE3D_JANGH2);
                    const bool need_ar = is_exl3_d || (L.moe_down.kind == bloodengine::spark::moe3d::MOE3D_JANGT || L.moe_down.kind == bloodengine::spark::moe3d::MOE3D_JANGH2);
                    const bool need_ut = (L.moe_gate.kind != L.moe_up.kind);
                    const uint32_t k_sc = is_exl3_g ? L.moe_gate.eff_exl3_k_pad() : L.moe_gate.K;
                    const uint32_t i_sc = is_exl3_g ? L.moe_gate.eff_exl3_n_pad() : L.moe_gate.N;
                    frontier_ensure_moe3d_scratch(e, moe_sc, cap_rg, cap_ru, cap_act, cap_ar, cap_ut, cap_ids,
                                                  16u, top_k, k_sc, i_sc, need_rg, need_ru, need_ar, need_ut);
                    bloodengine::spark::moe3d::moe3d_ensure_coop_scratch(moe_sc, 16u, top_k, k_sc, i_sc, L.moe_down.N);
                }
                break;
            }

            /* Upload Graph Step Metadata + fixed d_graph_ids (pinned async H2D, 0 syncs!) */
            h_meta_pin->prev_len   = static_cast<int32_t>(eff_pos);
            h_meta_pin->dsa_gc     = static_cast<int32_t>(eff_pos >> 2u);
            h_meta_pin->dsa_tl     = static_cast<int32_t>(eff_pos & 3u);
            h_meta_pin->dsa_tbase  = static_cast<int32_t>(eff_pos & ~3u);
            h_meta_pin->g_total    = static_cast<int32_t>((eff_pos + M) >> 2u);
            h_meta_pin->use_sparse = g_sparse ? 1 : 0;
            h_meta_pin->pad0 = h_meta_pin->pad1 = 0;
            cudaMemcpyAsync(d_meta, h_meta_pin, sizeof(hy::Hy41GraphStepMeta), cudaMemcpyHostToDevice, e->stream);

            if (ids_host && h_graph_ids_pin) {
                std::memcpy(h_graph_ids_pin, ids_host, static_cast<size_t>(M) * sizeof(int32_t));
                cudaMemcpyAsync(d_graph_ids, h_graph_ids_pin, static_cast<size_t>(M) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, e->stream);
            } else {
                cudaMemcpyAsync(d_graph_ids, d_ids, static_cast<size_t>(M) * sizeof(int32_t),
                                cudaMemcpyDeviceToDevice, e->stream);
            }

            /* Upload VRAM Engram row indices for all VRAM-resident slots before graph replay */
            if (any_engram_active) {
                for (uint32_t s = 0u; s < hy::kNumEngramLayers; ++s) {
                    if (engram[s].active && engram[s].reader.d_vram != nullptr) {
                        cudaMemcpyAsync(d_eng_rows_slot[s], h_eng_rows_pin[s],
                                        static_cast<size_t>(M) * hy::kEngramHeads * sizeof(uint32_t),
                                        cudaMemcpyHostToDevice, e->stream);
                    }
                }
            }

            const TargetGraphKey gkey{
                M,
                g_sparse ? uint8_t(1) : uint8_t(0),
                compute_logits ? (e->need_all_logits ? uint8_t(2) : uint8_t(1)) : uint8_t(0),
                ssd_engram_mask,
                (compute_logits && !e->need_all_logits && e->cert_head_ready) ? uint8_t(1) : uint8_t(0)
            };
            auto it = target_graphs.find(gkey);
            bool capture_ok = (it != target_graphs.end());

            if (!capture_ok) {
                TargetGraphBundle bundle{};
                uint32_t seg_bounds[6]{};
                uint32_t nsegs = 0u;
                seg_bounds[0] = 0u;
                for (uint32_t s = 0u; s < hy::kNumEngramLayers; ++s) {
                    if ((ssd_engram_mask & (1u << s)) != 0u) {
                        bundle.split_slots[nsegs] = static_cast<int32_t>(s);
                        seg_bounds[++nsegs] = hy::kEngramLayerIds[s];
                    }
                }
                seg_bounds[++nsegs] = num_layers;

                const uint64_t saved_launches = e->cur_launches;
                bool ok_all = true;

                for (uint32_t seg = 0u; seg < nsegs; ++seg) {
                    const uint32_t lb = seg_bounds[seg];
                    const uint32_t le = seg_bounds[seg + 1u];
                    const bool is_first = (seg == 0u);
                    const bool is_last  = (seg + 1u == nsegs);

                    cudaGraph_t gr = nullptr;
                    if (cudaStreamBeginCapture(e->stream, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
                        ok_all = false;
                        break;
                    }
                    const bool em_ok = emit_target_segment(
                        e, d_graph_ids, M, lb, le, eff_pos, d_meta, g_sparse,
                        is_first, !is_last, is_last, compute_logits, /*graph_capturing=*/true, nullptr);
                    cudaError_t end_st = cudaStreamEndCapture(e->stream, &gr);
                    if (!em_ok || end_st != cudaSuccess || !gr) {
                        if (gr) cudaGraphDestroy(gr);
                        ok_all = false;
                        break;
                    }
                    cudaError_t inst_st = cudaGraphInstantiate(&bundle.execs[seg], gr, nullptr, nullptr, 0);
                    cudaGraphDestroy(gr);
                    if (inst_st != cudaSuccess || !bundle.execs[seg]) {
                        ok_all = false;
                        break;
                    }
                    bundle.num_segs = seg + 1u;
                }
                e->cur_launches = saved_launches;

                if (ok_all) {
                    it = target_graphs.emplace(gkey, bundle).first;
                    capture_ok = true;
                } else {
                    for (uint32_t s = 0u; s < bundle.num_segs; ++s) {
                        if (bundle.execs[s]) cudaGraphExecDestroy(bundle.execs[s]);
                    }
                    if (tp_rank == 0u) {
                        fprintf(stderr, "[Hy41] Warning: Target CUDA Graph capture failed (M=%u, sparse=%u); falling back to eager\n",
                                M, g_sparse ? 1u : 0u);
                    }
                    use_hy41_graphs = false;
                }
            }

            if (capture_ok) {
                const TargetGraphBundle& B = it->second;
                if (e->prof_enabled && !compute_logits) e->prof_mark(be_engine::PB_VERIFY);
                cudaGraphLaunch(B.execs[0], e->stream);
                e->cur_launches += 1u;
                for (uint32_t seg = 1u; seg < B.num_segs; ++seg) {
                    const int32_t s = B.split_slots[seg - 1u];
                    const bool local_ssd = (s >= 0 && s < 4 && (eng_owner[s] < 0 || eng_owner[s] == static_cast<int>(tp_rank)));
                    if (local_ssd) {
                        const uint32_t us = static_cast<uint32_t>(s);
                        const uint8_t  eb = eng_cur_buf[us];
                        if (eng_async_inflight[us]) {
                            engram_pool.wait(us);
                            eng_async_inflight[us] = false;
                        }
                        cudaMemcpyAsync(d_eng_bf16, h_eng_bf16_pin[us][eb],
                                        static_cast<size_t>(M) * hy::kEngramDim * sizeof(__nv_bfloat16),
                                        cudaMemcpyHostToDevice, e->stream);
                        eng_staging_use[us][eb].copied(e->stream);
                    }
                    cudaGraphLaunch(B.execs[seg], e->stream);
                    e->cur_launches += 1u;
                    if (local_ssd) {
                        submit_next_ssd_engram(static_cast<uint32_t>(s), M, eng_async_inflight);
                    }
                }
                if (e->prof_enabled && !compute_logits) e->prof_mark(be_engine::PB_NONE);

                /* Update host bookkeeping matching what the graph wrote on GPU */
                last_fwd_start_pos = eff_pos;
                last_fwd_M         = M;
                last_h_pos         = eff_pos + M - 1u;
                last_seq_len       = eff_pos + M;
                if (g_sparse && dfly.loaded) {
                    for (uint32_t s = 0u; s < hy::kDflyNumLayers; ++s) {
                        dfly.last_topk_start_pos[s] = eff_pos;
                        dfly.last_topk_rows[s]      = M;
                    }
                }
                return true;
            }
        }

        /* Wave 10E-V2 Sequence-Parallel DP-Prefill fast path (M >= 256 on TP=2/4; bypassed when DCP active!) */
        if (dp_prefill_ready && use_bf16_act && (dcp_size <= 1u) && M >= 256u && e->roce != nullptr && tp_ws >= 2u &&
            (eff_pos + M <= max_seq)) {
            const bool dp_ok = execute_dp_prefill_bf16(e, d_ids, M, eff_pos, compute_logits, eng_async_inflight);
            if (!dp_ok) return false;
            last_fwd_M   = 0u;
            last_h_pos   = eff_pos + M - 1u;
            last_seq_len = eff_pos + M;
            return true;
        }

        /* Eager path (Cold Prefill M > 8, boundary straddle at 2048, or --profile-ms AR breakdown) */
        const bool ok = emit_target_segment(
            e, d_ids, M, 0u, num_layers, eff_pos, nullptr, false,
            /*do_embed=*/true, /*flush_post_at_end=*/false, /*do_tail=*/true,
            compute_logits, /*graph_capturing=*/false, eng_async_inflight);
        if (!ok) return false;

        if (M <= 16u) {
            last_fwd_start_pos = eff_pos;
            last_fwd_M         = M;
        } else {
            last_fwd_M = 0u;
        }
        last_h_pos   = eff_pos + M - 1u;
        last_seq_len = eff_pos + M;
        return true;
    }

    /* ============================================================================
     * 3. Public `reset_state`, `free_gpu`, `has_native_spec`, & `dfly_propose`
     * ============================================================================ */
    void reset_state(be_engine* e) {
        namespace hy = bloodengine::spark::hy41;
        drain_presub_engram();
        eng_tok_history.clear();
        dfly.sam.reset();
        last_fwd_start_pos = 0u;
        last_fwd_M         = 0u;
        last_h_pos         = UINT32_MAX;
        last_seq_len       = 0u;
        solo_owner_slot    = UINT32_MAX;
        solo_owner_len     = 0u;
        dfly.sam_min_match   = 4u;
        dfly.sam_burst_k     = 10u;
        dfly.ema_acc_rate    = 0.50f;
        dfly.prev_prop_pos   = UINT32_MAX;
        dfly.prev_prop_sam   = false;
        dfly.cur_draft_k     = (tp_ws >= 2u) ? 6u : 4u;
        dfly.full_acc_streak = 0u;
        dfly.prev_prop_k     = 0u;
        for (uint32_t s = 0u; s < 5u; ++s) {
            dfly.last_topk_start_pos[s] = 0u;
            dfly.last_topk_rows[s]      = 0u;
        }
        if (!e) return;
        for (auto& L : layers) {
            if (L.d_ckv_cache) {
                const size_t elem_b = (kv_mode == hy::kKvModeFp8G32) ? 1ULL : sizeof(__nv_bfloat16);
                cudaMemsetAsync(L.d_ckv_cache, 0, static_cast<size_t>(L.kv_row_cap) * hy::kKvLoraRank * elem_b, e->stream);
            }
            if (L.d_kpe_cache) {
                const size_t elem_b = (kv_mode == hy::kKvModeFp8G32) ? 1ULL : sizeof(__nv_bfloat16);
                cudaMemsetAsync(L.d_kpe_cache, 0, static_cast<size_t>(L.kv_row_cap) * hy::kQkRopeDim * elem_b, e->stream);
            }
            if (L.d_ckv_scale) cudaMemsetAsync(L.d_ckv_scale, 0, static_cast<size_t>(L.kv_row_cap) * 16ULL * sizeof(float), e->stream);
            if (L.d_kpe_scale) cudaMemsetAsync(L.d_kpe_scale, 0, static_cast<size_t>(L.kv_row_cap) * 2ULL * sizeof(float), e->stream);
            if (L.d_k_tok_cache) {
                const uint32_t ktok_rows = (L.k_tok_cap > 0u) ? L.k_tok_cap : max_seq;
                cudaMemsetAsync(L.d_k_tok_cache, 0, static_cast<size_t>(ktok_rows) * hy::kIdxHeadDim * sizeof(float), e->stream);
            }
            if (L.d_k_grp_cache) cudaMemsetAsync(L.d_k_grp_cache, 0, static_cast<size_t>(L.max_groups) * hy::kIdxHeadDim * sizeof(float), e->stream);
        }
        cudaStreamSynchronize(e->stream);
    }

    bool has_native_spec() const { return dfly.loaded; }

    /* Monolithic 1-Shot Graph-Capture-Safe DFly2.1 Body (Wave 6B INT4-g32 DP4A + DP4A Affine + Split H/E LC!) */
    bool emit_dfly_graph_body(
        be_engine* e,
        uint32_t W,
        bool run_conf,
        const bloodengine::spark::hy41::Hy41DflyGraphMeta* d_dmeta)
    {
        namespace hy = bloodengine::spark::hy41;
        const uint32_t D = hidden_size;
        const int32_t* d_pos_ptr = &d_dmeta->pos;

        /* 1. Embed [anchor_tok, MASK, ..., MASK] (W tokens) */
        embed_lookup(e, dfly.d_ids, dfly.d_h, W);

        /* 2. `mtp_fusion` (`fuse012` or `fuse0`) using device-side `d_dmeta->h_target_row` */
        if (dfly.has_fusion) {
            const uint32_t fuse_rows = dfly.fuse012 ? std::min<uint32_t>(3u, W) : 1u;
            hy::k_hy41_dfly_fuse_eh_meta<<<dim3(fuse_rows, 2u), 256, 0, e->stream>>>(
                dfly.d_h, dfly.d_enorm, d_last_h_post_norm, d_verify_h_post_norm,
                dfly.d_hnorm, dfly.d_cat, d_dmeta, fuse_rows, D, rms_eps);
            e->cur_launches++;
            if (dfly.eh_proj_i4.valid()) {
                e->cur_launches += hy::launch_hy41_int4g32_linear(
                    dfly.d_cat, dfly.eh_proj_i4, dfly.d_eh, dfly.i4_sc, fuse_rows, e->stream);
            } else {
                run_linear(e, dfly.eh_proj, dfly.d_cat, dfly.d_eh, fuse_rows, true);
            }
            hy::launch_hy41_dfly_add_gates(
                dfly.d_h, dfly.d_eh, dfly.d_gate0, dfly.d_gate1, dfly.d_gate2,
                W, D, dfly.fuse012, e->stream);
            e->cur_launches++;
        }

        auto aff_ok_468 = [](const BeMatrix& m) {
            return dp4a_affine_ok(m) && (m.gs == 64u || m.gs == 128u) &&
                   (m.bits == 4u || m.bits == 6u || m.bits == 8u) && !m.d_bias;
        };
        auto gu_dp4a_ok = [](const BeMatrix& g, const BeMatrix& u) {
            if (!dp4a_affine_ok(g) || !dp4a_affine_ok(u) || g.d_bias || u.d_bias) return false;
            if (g.gs != u.gs || (g.gs != 64u && g.gs != 128u)) return false;
            return (g.bits == u.bits && (g.bits == 2u || g.bits == 4u || g.bits == 6u || g.bits == 8u)) ||
                   (g.bits == 3u && u.bits == 2u);
        };

        /* 3. 5 Inline Zero-KV MLA + Dense MLP Layers sharing target DSA KV/topk `{25,29,33,37,41}` */
        const uint32_t kv_stride = hy::kIdxTopK + W;
        const float* const dfly_fn_w = dfly.d_final_norm ? dfly.d_final_norm : e->d_final_norm;
        bool dfly_in_norm_ready    = false;
        bool dfly_in_i8_ready      = false;
        bool dfly_final_norm_ready = false;
        bool dfly_final_i8_ready   = false;
        for (uint32_t dl = 0u; dl < dfly.num_layers; ++dl) {
            const DflyLayer& DL = dfly.layers[dl];
            const uint32_t   tl = dfly.target_layers[dl];
            if (tl >= num_layers) return false;
            const Layer& TL = layers[tl];

            const bool has_lg    = DL.has_linear_gate || (DL.linear_gate.kind != MAT_NONE);
            const float* gate_ptr = nullptr;
            uint32_t gate_str     = dfly.h_loc * hy::kVHeadDim;
            bool blk_kv_done      = false;

            if (DL.qkvl_i4.valid()) {
                bool qkvl_i8_done = dfly_in_i8_ready;
                if (!dfly_in_norm_ready && !qkvl_i8_done) {
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3(W), dim3(256u), 0, true,
                        bloodengine::spark::hy41_rt::k_hy41rt_rmsnorm_quant_i8_sum_pdl,
                        dfly.d_h, DL.d_in_norm, static_cast<float*>(nullptr),
                        dfly.i4_sc.d_x_i8, dfly.i4_sc.d_x_sc, dfly.i4_sc.d_x_sum, W, D, rms_eps);
                    e->cur_launches++;
                    qkvl_i8_done = true;
                }
                dfly_in_norm_ready = false;
                dfly_in_i8_ready   = false;
                e->cur_launches += hy::launch_hy41_int4g32_linear(
                    dfly.d_xnorm, DL.qkvl_i4, dfly.d_qkvl, dfly.i4_sc, W, e->stream, qkvl_i8_done);
                hy::k_hy41_split_qkvl_norm_rope_cache<<<W, 256, 0, e->stream>>>(
                    dfly.d_qkvl, DL.d_q_a_norm, DL.d_kv_a_norm, d_inv_freq_dsa, dfly.d_q_a,
                    dfly.d_blk_ckv_scratch, nullptr, dfly.d_blk_kpe_scratch, nullptr,
                    dfly.d_blk_ckv_f32, nullptr, W, DL.qkvl_i4.N, 0u, d_pos_ptr,
                    8u, 8u, hy::kKvModeBf16, hy::kRopeThetaDsa, rms_eps, dfly.d_blk_kpe_f32);
                e->cur_launches++;
                if (has_lg) {
                    gate_ptr = dfly.d_qkvl + 1600u;
                    gate_str = DL.qkvl_i4.N;
                }
                blk_kv_done = true;
            } else {
                const bool dfly_qkva_fused = e->d_xq8 && (D <= e->xq8_max_k) &&
                    aff_ok_468(DL.q_a_proj) && aff_ok_468(DL.kv_a_proj) &&
                    (DL.kv_a_proj.gs == DL.q_a_proj.gs) &&
                    (!has_lg || (aff_ok_468(DL.linear_gate) && DL.linear_gate.gs == DL.q_a_proj.gs));
                gate_ptr = has_lg ? dfly.d_attn_gate : nullptr;
                if (dfly_qkva_fused) {
                    bloodengine::spark::dp4a::launch_dp4a_rmsnorm_q8_g64(
                        dfly.d_h, DL.d_in_norm, e->d_xq8, e->d_xsc, e->d_xsum,
                        W, D, rms_eps, 0u, 0u, e->stream, true);
                    bloodengine::spark::dp4a::launch_dp4a_affine_qkva_fused_g64(
                        reinterpret_cast<const uint32_t*>(DL.q_a_proj.d_w),  reinterpret_cast<const __nv_bfloat16*>(DL.q_a_proj.d_s),  reinterpret_cast<const __nv_bfloat16*>(DL.q_a_proj.d_b),  dfly.d_q_a,  DL.q_a_proj.N,  DL.q_a_proj.bits,  DL.q_a_proj.wpr,
                        reinterpret_cast<const uint32_t*>(DL.kv_a_proj.d_w), reinterpret_cast<const __nv_bfloat16*>(DL.kv_a_proj.d_s), reinterpret_cast<const __nv_bfloat16*>(DL.kv_a_proj.d_b), dfly.d_kv_a, DL.kv_a_proj.N, DL.kv_a_proj.bits, DL.kv_a_proj.wpr,
                        has_lg ? reinterpret_cast<const uint32_t*>(DL.linear_gate.d_w) : nullptr,
                        has_lg ? reinterpret_cast<const __nv_bfloat16*>(DL.linear_gate.d_s) : nullptr,
                        has_lg ? reinterpret_cast<const __nv_bfloat16*>(DL.linear_gate.d_b) : nullptr,
                        has_lg ? dfly.d_attn_gate : nullptr,
                        has_lg ? DL.linear_gate.N : 0u,
                        has_lg ? DL.linear_gate.bits : 8u,
                        has_lg ? DL.linear_gate.wpr : 0u,
                        nullptr, nullptr, nullptr, nullptr, 0u, 8u, 0u,
                        e->d_xq8, e->d_xsc, e->d_xsum, W, D, DL.q_a_proj.gs, e->stream, true);
                    e->cur_launches += 2u;
                } else {
                    if (!dfly_in_norm_ready) {
                        k_eng_rmsnorm_rows<<<W, 256, 0, e->stream>>>(dfly.d_h, DL.d_in_norm, dfly.d_xnorm, W, D, rms_eps, 0u);
                        e->cur_launches++;
                    }
                    run_linear(e, DL.q_a_proj, dfly.d_xnorm, dfly.d_q_a, W, true);
                    run_linear(e, DL.kv_a_proj, dfly.d_xnorm, dfly.d_kv_a, W, true);
                    if (has_lg) run_linear(e, DL.linear_gate, dfly.d_xnorm, dfly.d_attn_gate, W, true);
                }
                dfly_in_norm_ready = false;
            }

            if (DL.q_b_i4.valid()) {
                if (!blk_kv_done) {
                    k_eng_rmsnorm_rows<<<W, 256, 0, e->stream>>>(dfly.d_q_a, DL.d_q_a_norm, dfly.d_q_a, W, hy::kQLoraRank, rms_eps, 0u);
                    e->cur_launches++;
                }
                e->cur_launches += hy::launch_hy41_int4g32_linear(
                    dfly.d_q_a, DL.q_b_i4, dfly.d_q_b, dfly.i4_sc, W, e->stream);
            } else if (!blk_kv_done && e->d_xq8 && (hy::kQLoraRank <= e->xq8_max_k) &&
                       dp4a_affine_ok(DL.q_b_proj) && !DL.q_b_proj.d_bias) {
                bloodengine::spark::dp4a::launch_dp4a_rmsnorm_q8_g64(
                    dfly.d_q_a, DL.d_q_a_norm, e->d_xq8, e->d_xsc, e->d_xsum,
                    W, hy::kQLoraRank, rms_eps, 0u, 0u, e->stream, true);
                bloodengine::spark::dp4a::launch_dp4a_affine_linear_g64(
                    reinterpret_cast<const uint32_t*>(DL.q_b_proj.d_w),
                    reinterpret_cast<const __nv_bfloat16*>(DL.q_b_proj.d_s),
                    reinterpret_cast<const __nv_bfloat16*>(DL.q_b_proj.d_b),
                    e->d_xq8, e->d_xsc, e->d_xsum, dfly.d_q_b,
                    W, DL.q_b_proj.N, DL.q_b_proj.K, DL.q_b_proj.bits, DL.q_b_proj.gs, DL.q_b_proj.wpr,
                    e->stream, true);
                e->cur_launches += 2u;
            } else {
                if (!blk_kv_done) {
                    k_eng_rmsnorm_rows<<<W, 256, 0, e->stream>>>(dfly.d_q_a, DL.d_q_a_norm, dfly.d_q_a, W, hy::kQLoraRank, rms_eps, 0u);
                    e->cur_launches++;
                }
                run_linear(e, DL.q_b_proj, dfly.d_q_a, dfly.d_q_b, W, true);
            }

            if (DL.d_w_uk_fp8 != nullptr) {
                hy::launch_hy41_mla_q_absorb_fp8(
                    dfly.d_q_b, DL.d_w_uk_fp8, DL.d_w_uk_sc, d_inv_freq_dsa, dfly.d_q_abs, dfly.d_q_pe,
                    W, dfly.h_loc, hy::kQkHeadDim, 0u, d_pos_ptr, hy::kRopeThetaDsa, 1u, e->stream);
            } else {
                hy::launch_hy41_mla_q_absorb(
                    dfly.d_q_b, DL.d_w_uk_bf16, d_inv_freq_dsa, dfly.d_q_abs, dfly.d_q_pe,
                    W, dfly.h_loc, hy::kQkHeadDim, 0u, d_pos_ptr, hy::kRopeThetaDsa, 1u, e->stream);
            }
            e->cur_launches++;

            if (!blk_kv_done) {
                hy::launch_hy41_kv_norm_rope_cache(
                    dfly.d_kv_a, DL.d_kv_a_norm, d_inv_freq_dsa,
                    dfly.d_blk_ckv_scratch, nullptr, dfly.d_blk_kpe_scratch, nullptr,
                    dfly.d_blk_ckv_f32, dfly.d_blk_kpe_f32,
                    W, hy::kKvADim, 0u, d_pos_ptr, 8u, 8u, 0u, hy::kKvModeBf16, hy::kRopeThetaDsa, e->stream, rms_eps);
                e->cur_launches++;
            }

            hy::k_hy41_dfly_gather_kv_and_ids_meta<<<kv_stride, 256, 0, e->stream>>>(
                TL.d_ckv_cache, TL.d_ckv_scale, TL.d_kpe_cache, TL.d_kpe_scale,
                dfly.d_last_topk[dl], dfly.d_blk_ckv_f32, dfly.d_blk_kpe_f32,
                dfly.d_shared_ckv, dfly.d_shared_ckv_sc, dfly.d_shared_kpe, dfly.d_shared_kpe_sc,
                dfly.d_attn_ids, d_dmeta, dl, W, kv_mode);
            hy::launch_hy41_mla_sdpa_sink(
                dfly.d_q_abs, dfly.d_q_pe,
                dfly.d_shared_ckv, dfly.d_shared_ckv_sc, dfly.d_shared_kpe, dfly.d_shared_kpe_sc,
                DL.d_sinks, dfly.d_attn_ids, dfly.d_out_lat,
                W, dfly.h_loc, 0u, nullptr, kv_stride, 0u, 0u, 0u, 0u, kv_stride,
                kv_mode, e->stream, hy::kMlaScale, d_mla_split, 16u, nullptr, nullptr, &d_dmeta->tot_kv);
            e->cur_launches += d_mla_split ? 3u : 2u;

            if (DL.d_w_uv_fp8 != nullptr) {
                hy::launch_hy41_mla_v_unembed_gate_fp8(
                    dfly.d_out_lat, DL.d_w_uv_fp8, DL.d_w_uv_sc, gate_ptr, dfly.d_attn_out,
                    W, dfly.h_loc, gate_str, e->stream);
            } else {
                hy::launch_hy41_mla_v_unembed_gate(
                    dfly.d_out_lat, DL.d_w_uv_bf16, gate_ptr, dfly.d_attn_out,
                    W, dfly.h_loc, gate_str, e->stream);
            }
            e->cur_launches++;

            if (DL.o_proj_i4.valid()) {
                e->cur_launches += hy::launch_hy41_int4g32_linear(
                    dfly.d_attn_out, DL.o_proj_i4, dfly.d_branch, dfly.i4_sc, W, e->stream);
            } else {
                run_linear(e, DL.o_proj, dfly.d_attn_out, dfly.d_branch, W, true);
            }

            /* Wave 10E / 18G: 1-Launch Fused post_proj_norm + ResidualAdd + post_attn_norm (+ INT8-g32 Quant!) */
            const bool fuse_o_next = (DL.gu_i4.valid() && DL.dn_i4.valid());
            bool mlp_norm_ready = false;
            bool mlp_i8_ready   = false;
            if (e->roce && tp_ws > 1u) {
                if (!check_roce_rc(e, be_roce_allreduce_f32_bf16wire_resnorm(
                        e->roce, dfly.d_branch, dfly.d_h, DL.d_post_proj_norm,
                        fuse_o_next ? DL.d_post_attn_norm : nullptr,
                        fuse_o_next ? dfly.d_xnorm        : nullptr,
                        nullptr, nullptr, W, W, D, 1.0f, rms_eps, rms_eps, 0u, 0u, e->stream), "hy41_dfly_o_resnorm")) {
                    return false;
                }
                e->cur_launches++;
                mlp_norm_ready = fuse_o_next;
            } else {
                if (!hy41_allreduce_f32(e, dfly.d_branch, static_cast<size_t>(W) * D, "hy41_dfly_o_ar")) return false;
                if (fuse_o_next) {
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3(W), dim3(256u), 0, true,
                        bloodengine::spark::hy41_rt::k_hy41rt_res_rmsnorm_quant_i8_sum_pdl,
                        dfly.d_h, dfly.d_branch, DL.d_post_proj_norm, DL.d_post_attn_norm,
                        static_cast<float*>(nullptr),
                        dfly.i4_sc.d_x_i8, dfly.i4_sc.d_x_sc, dfly.i4_sc.d_x_sum, W, D, rms_eps);
                    e->cur_launches++;
                    mlp_norm_ready = true;
                    mlp_i8_ready   = true;
                } else {
                    if (DL.d_post_proj_norm) {
                        k_eng_rmsnorm_rows<<<W, 256, 0, e->stream>>>(dfly.d_branch, DL.d_post_proj_norm, dfly.d_branch, W, D, rms_eps, 0u);
                        e->cur_launches++;
                    }
                    k_eng_add_f32<<<static_cast<unsigned>((static_cast<size_t>(W) * D + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                        dfly.d_h, dfly.d_branch, static_cast<size_t>(W) * D);
                    e->cur_launches++;
                }
            }

            /* Dense MLP (Wave 6B / 18G Fused INT4-g32 DP4A vs DP4A Affine vs generic) */
            if (DL.gu_i4.valid() && DL.dn_i4.valid()) {
                if (!mlp_norm_ready && !mlp_i8_ready) {
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3(W), dim3(256u), 0, true,
                        bloodengine::spark::hy41_rt::k_hy41rt_rmsnorm_quant_i8_sum_pdl,
                        dfly.d_h, DL.d_post_attn_norm, static_cast<float*>(nullptr),
                        dfly.i4_sc.d_x_i8, dfly.i4_sc.d_x_sc, dfly.i4_sc.d_x_sum, W, D, rms_eps);
                    e->cur_launches++;
                    mlp_i8_ready = true;
                }
                e->cur_launches += hy::launch_hy41_int4g32_linear(
                    dfly.d_xnorm, DL.gu_i4, dfly.d_mlp_gu, dfly.i4_sc, W, e->stream, mlp_i8_ready);
                if ((DL.inter_loc & 31u) == 0u) {
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3(W), dim3(256u), 0, true,
                        bloodengine::spark::hy41_rt::k_hy41rt_swiglu_interleaved_quant_i8_sum_pdl,
                        dfly.d_mlp_gu, dfly.i4_sc.d_x_i8, dfly.i4_sc.d_x_sc, dfly.i4_sc.d_x_sum, W, DL.inter_loc);
                    e->cur_launches++;
                    e->cur_launches += hy::launch_hy41_int4g32_linear(
                        dfly.d_mlp_act, DL.dn_i4, dfly.d_branch, dfly.i4_sc, W, e->stream, true);
                } else {
                    hy::k_hy41_swiglu_interleaved_rows<<<dim3((DL.inter_loc + 255u) / 256u, W), 256, 0, e->stream>>>(
                        dfly.d_mlp_gu, dfly.d_mlp_act, W, DL.inter_loc);
                    e->cur_launches++;
                    e->cur_launches += hy::launch_hy41_int4g32_linear(
                        dfly.d_mlp_act, DL.dn_i4, dfly.d_branch, dfly.i4_sc, W, e->stream);
                }
            } else if (e->d_xq8 && e->d_act_q8 && (D <= e->xq8_max_k) &&
                       (DL.inter_loc <= e->act_q8_max_k) && gu_dp4a_ok(DL.gate_proj, DL.up_proj)) {
                const bool dn_dp4a = dp4a_affine_ok(DL.down_proj) && !DL.down_proj.d_bias;
                bloodengine::spark::dp4a::launch_dp4a_rmsnorm_q8_g64(
                    dfly.d_h, DL.d_post_attn_norm, e->d_xq8, e->d_xsc, e->d_xsum,
                    W, D, rms_eps, 0u, 0u, e->stream, true);
                bloodengine::spark::dp4a::launch_dp4a_affine_fused_gu_swiglu_g64(
                    reinterpret_cast<const uint32_t*>(DL.gate_proj.d_w), reinterpret_cast<const __nv_bfloat16*>(DL.gate_proj.d_s), reinterpret_cast<const __nv_bfloat16*>(DL.gate_proj.d_b),
                    reinterpret_cast<const uint32_t*>(DL.up_proj.d_w),   reinterpret_cast<const __nv_bfloat16*>(DL.up_proj.d_s),   reinterpret_cast<const __nv_bfloat16*>(DL.up_proj.d_b),
                    e->d_xq8, e->d_xsc, e->d_xsum,
                    dn_dp4a ? nullptr : dfly.d_mlp_act,
                    dn_dp4a ? e->d_act_q8 : nullptr, e->d_act_sc, e->d_act_sum,
                    W, DL.inter_loc, D, DL.gate_proj.bits, DL.up_proj.bits, DL.gate_proj.gs,
                    DL.gate_proj.wpr, DL.up_proj.wpr, 0u, 0.0f, e->stream, true);
                e->cur_launches += 2u;
                if (dn_dp4a) {
                    bloodengine::spark::dp4a::launch_dp4a_affine_linear_g64(
                        reinterpret_cast<const uint32_t*>(DL.down_proj.d_w),
                        reinterpret_cast<const __nv_bfloat16*>(DL.down_proj.d_s),
                        reinterpret_cast<const __nv_bfloat16*>(DL.down_proj.d_b),
                        e->d_act_q8, e->d_act_sc, e->d_act_sum, dfly.d_branch,
                        W, DL.down_proj.N, DL.down_proj.K, DL.down_proj.bits, DL.down_proj.gs, DL.down_proj.wpr,
                        e->stream, true);
                    e->cur_launches++;
                } else {
                    run_linear(e, DL.down_proj, dfly.d_mlp_act, dfly.d_branch, W, true);
                }
            } else {
                k_eng_rmsnorm_rows<<<W, 256, 0, e->stream>>>(dfly.d_h, DL.d_post_attn_norm, dfly.d_xnorm, W, D, rms_eps, 0u);
                e->cur_launches++;
                if (!hy41_run_exl3_mlp_m16(e, DL.gate_proj, DL.up_proj, DL.down_proj, DL.exl3_gu_same_su,
                                           dfly.d_xnorm, dfly.d_branch, W, 0u, 0.0f)) {
                    run_linear(e, DL.gate_proj, dfly.d_xnorm, dfly.d_mlp_gate, W, true);
                    run_linear(e, DL.up_proj,   dfly.d_xnorm, dfly.d_mlp_up,   W, true);
                    hy::k_hy41_clamped_swiglu<<<dim3((DL.inter_loc + 255u) / 256u, W), 256, 0, e->stream>>>(
                        dfly.d_mlp_gate, dfly.d_mlp_up, dfly.d_mlp_act, W, DL.inter_loc, 0.0f);
                    e->cur_launches++;
                    run_linear(e, DL.down_proj, dfly.d_mlp_act, dfly.d_branch, W, true);
                }
            }

            if (e->roce && tp_ws > 1u) {
                const bool last_dl = (dl + 1u == dfly.num_layers);
                const float* next_nw = last_dl ? dfly_fn_w
                    : (dfly.layers[dl + 1u].qkvl_i4.valid() ? dfly.layers[dl + 1u].d_in_norm : nullptr);
                float* next_out = last_dl ? dfly.d_h_norm
                    : (dfly.layers[dl + 1u].qkvl_i4.valid() ? dfly.d_xnorm : nullptr);
                if (!check_roce_rc(e, be_roce_allreduce_f32_bf16wire_resnorm(
                        e->roce, dfly.d_branch, dfly.d_h, DL.d_post_mlp_norm,
                        next_nw, next_out, nullptr, nullptr, W, W, D, 1.0f, rms_eps, rms_eps, 0u, 0u, e->stream), "hy41_dfly_dn_resnorm")) {
                    return false;
                }
                e->cur_launches++;
                if (last_dl) dfly_final_norm_ready = true;
                else         dfly_in_norm_ready = (next_nw != nullptr);
            } else {
                if (!hy41_allreduce_f32(e, dfly.d_branch, static_cast<size_t>(W) * D, "hy41_dfly_down_ar")) return false;
                const bool last_dl = (dl + 1u == dfly.num_layers);
                if (!last_dl && dfly.layers[dl + 1u].qkvl_i4.valid()) {
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3(W), dim3(256u), 0, true,
                        bloodengine::spark::hy41_rt::k_hy41rt_res_rmsnorm_quant_i8_sum_pdl,
                        dfly.d_h, dfly.d_branch, DL.d_post_mlp_norm, dfly.layers[dl + 1u].d_in_norm,
                        static_cast<float*>(nullptr),
                        dfly.i4_sc.d_x_i8, dfly.i4_sc.d_x_sc, dfly.i4_sc.d_x_sum, W, D, rms_eps);
                    e->cur_launches++;
                    dfly_in_norm_ready = true;
                    dfly_in_i8_ready   = true;
                } else if (last_dl) {
                    const BeMatrix& head_chk = e->tie_embeddings ? e->embed_tokens : e->lm_head;
                    const bool want_lm_i8 = dfly.has_lc && dfly.lm_head_i4.valid() && dfly.lm_head_i4.N == head_chk.N;
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3(W), dim3(256u), 0, true,
                        bloodengine::spark::hy41_rt::k_hy41rt_res_rmsnorm_quant_i8_sum_pdl,
                        dfly.d_h, dfly.d_branch, DL.d_post_mlp_norm, dfly_fn_w,
                        dfly.d_h_norm,
                        want_lm_i8 ? dfly.i4_sc.d_x_i8 : static_cast<int8_t*>(nullptr),
                        dfly.i4_sc.d_x_sc, dfly.i4_sc.d_x_sum, W, D, rms_eps);
                    e->cur_launches++;
                    dfly_final_norm_ready = true;
                    dfly_final_i8_ready   = want_lm_i8;
                } else {
                    if (DL.d_post_mlp_norm) {
                        k_eng_rmsnorm_rows<<<W, 256, 0, e->stream>>>(dfly.d_branch, DL.d_post_mlp_norm, dfly.d_branch, W, D, rms_eps, 0u);
                        e->cur_launches++;
                    }
                    k_eng_add_f32<<<static_cast<unsigned>((static_cast<size_t>(W) * D + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                        dfly.d_h, dfly.d_branch, static_cast<size_t>(W) * D);
                    e->cur_launches++;
                }
            }
        }

        /* 4. Final Norm on ALL `W` draft slots `0 .. W-1` -> `dfly.d_h_norm [W, D]` */
        if (!dfly_final_norm_ready) {
            k_eng_rmsnorm_rows<<<W, 256, 0, e->stream>>>(dfly.d_h, dfly_fn_w, dfly.d_h_norm, W, D, rms_eps, 0u);
            e->cur_launches++;
        }

        /* 5. No-LC fast path */
        if (!dfly.has_lc) {
            run_lm_head_argmax(e, dfly.d_h_norm, W);
            cudaMemcpyAsync(dfly.d_draft_out, e->d_argmax, static_cast<size_t>(W) * sizeof(int32_t),
                            cudaMemcpyDeviceToDevice, e->stream);
            if (run_conf) {
                hy::launch_hy41_dfly_confidence_head(
                    dfly.d_h_norm, nullptr, dfly.d_conf_w, dfly.d_conf_b,
                    dfly.d_conf_p, W, D, 0u, e->stream);
                e->cur_launches++;
            }
            return true;
        }

        /* 6. Batched Draft-Only LM Head (Wave 6B INT4-g32 -> FP8-g32 -> native fallback) */
        const BeMatrix& head = e->tie_embeddings ? e->embed_tokens : e->lm_head;
        const uint32_t v_loc = head.N;
        if (dfly.lm_head_i4.valid() && dfly.lm_head_i4.N == v_loc) {
            e->cur_launches += hy::launch_hy41_int4g32_linear(
                dfly.d_h_norm, dfly.lm_head_i4, e->d_logits, dfly.i4_sc, W, e->stream, dfly_final_i8_ready);
        } else if (dfly.d_lm_fp8 != nullptr && dfly.lm_fp8_n == v_loc && W <= 8u) {
            hy::launch_hy41_gemv_fp8_g32_m8(
                dfly.d_h_norm, dfly.d_lm_fp8, dfly.d_lm_sc, e->d_logits, W, v_loc, D, e->stream);
            e->cur_launches++;
        } else {
            run_linear(e, head, dfly.d_h_norm, e->d_logits, W, false);
        }

        /* 7. Split H/E + Exact Cauchy-Schwarz Row-L2 Pruned Logit Correction (100% GPU-resident, Graph-safe!) */
        const bool use_i4_lc  = dfly.lc_gu_h_i4.valid() && dfly.lc_gu_e_i4.valid() && dfly.lc_down_i4.valid();
        const bool use_fp8_lc = (dfly.d_lc_gate_fp8 != nullptr && dfly.d_lc_up_fp8 != nullptr);
        const bool sharded_lm = (e->lm_head_sharded_b16 && e->roce && tp_ws > 1u);

        if (use_i4_lc) {
            bloodengine::cuda_math::be_launch_pdl(
                e->stream, dim3(W), dim3(256u), 0, true,
                bloodengine::spark::hy41_rt::k_hy41rt_rmsnorm_quant_i8_sum_pdl,
                dfly.d_h_norm, dfly.d_lc_hnorm, static_cast<float*>(nullptr),
                dfly.i4_sc.d_x_i8, dfly.i4_sc.d_x_sc, dfly.i4_sc.d_x_sum, W, D, rms_eps);
            e->cur_launches++;
            e->cur_launches += hy::launch_hy41_int4g32_linear(
                dfly.d_lc_h_normed, dfly.lc_gu_h_i4, dfly.d_lc_h_gu, dfly.i4_sc, W, e->stream, true);
        } else {
            k_eng_rmsnorm_rows<<<W, 256, 0, e->stream>>>(dfly.d_h_norm, dfly.d_lc_hnorm, dfly.d_lc_h_normed, W, D, rms_eps, 0u);
            e->cur_launches++;
            if (use_fp8_lc) {
                hy::launch_hy41_dfly_lc_h_proj_fp8(
                    dfly.d_lc_h_normed, dfly.d_lc_gate_fp8, dfly.d_lc_gate_sc,
                    dfly.d_lc_up_fp8, dfly.d_lc_up_sc,
                    dfly.d_lc_h_gate, dfly.d_lc_h_up, W, dfly.lc_inter, D, e->stream);
                e->cur_launches++;
            } else {
                hy::launch_hy41_dfly_lc_h_proj_bf16(
                    dfly.d_lc_h_normed,
                    reinterpret_cast<const __nv_bfloat16*>(dfly.lc_gate_proj.d_w),
                    reinterpret_cast<const __nv_bfloat16*>(dfly.lc_up_proj.d_w),
                    dfly.d_lc_h_gate, dfly.d_lc_h_up, W, dfly.lc_inter, D, e->stream);
                e->cur_launches++;
            }
        }

        cudaMemcpyAsync(dfly.d_prev_id, dfly.d_ids, sizeof(int32_t), cudaMemcpyDeviceToDevice, e->stream);

        for (uint32_t s = 0u; s < W; ++s) {
            const float* h_slot = dfly.d_h_norm + static_cast<size_t>(s) * D;
            embed_lookup(e, dfly.d_prev_id, dfly.d_prev_emb, 1u);

            if (use_i4_lc) {
                bloodengine::cuda_math::be_launch_pdl(
                    e->stream, dim3(1u), dim3(256u), 0, true,
                    bloodengine::spark::hy41_rt::k_hy41rt_rmsnorm_quant_i8_sum_pdl,
                    dfly.d_prev_emb, dfly.d_lc_enorm, static_cast<float*>(nullptr),
                    dfly.i4_sc.d_x_i8, dfly.i4_sc.d_x_sc, dfly.i4_sc.d_x_sum, 1u, D, rms_eps);
                e->cur_launches++;
                e->cur_launches += hy::launch_hy41_int4g32_linear(
                    dfly.d_prev_emb_n, dfly.lc_gu_e_i4, dfly.d_lc_e_gu, dfly.i4_sc, 1u, e->stream, true);
                if ((dfly.lc_inter & 31u) == 0u) {
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3(1u), dim3(256u), 0, true,
                        bloodengine::spark::hy41_rt::k_hy41rt_add_swiglu_quant_i8_sum_pdl,
                        dfly.d_lc_e_gu, dfly.d_lc_h_gu + static_cast<size_t>(s) * 2ULL * dfly.lc_inter,
                        dfly.i4_sc.d_x_i8, dfly.i4_sc.d_x_sc, dfly.i4_sc.d_x_sum, dfly.lc_inter);
                    e->cur_launches++;
                    e->cur_launches += hy::launch_hy41_int4g32_linear(
                        dfly.d_lc_mid, dfly.lc_down_i4, dfly.d_lc_feat, dfly.i4_sc, 1u, e->stream, true);
                } else {
                    hy::k_hy41_add_swiglu_1d_f32<<<(dfly.lc_inter + 255u) / 256u, 256, 0, e->stream>>>(
                        dfly.d_lc_e_gu, dfly.d_lc_h_gu + static_cast<size_t>(s) * 2ULL * dfly.lc_inter,
                        dfly.d_lc_mid, dfly.lc_inter);
                    e->cur_launches++;
                    e->cur_launches += hy::launch_hy41_int4g32_linear(
                        dfly.d_lc_mid, dfly.lc_down_i4, dfly.d_lc_feat, dfly.i4_sc, 1u, e->stream);
                }
            } else {
                k_eng_rmsnorm_rows<<<1, 256, 0, e->stream>>>(dfly.d_prev_emb, dfly.d_lc_enorm, dfly.d_prev_emb_n, 1u, D, rms_eps, 0u);
                e->cur_launches++;
                if (use_fp8_lc) {
                    hy::launch_hy41_dfly_lc_e_add_swiglu_fp8(
                        dfly.d_prev_emb_n, dfly.d_lc_gate_fp8, dfly.d_lc_gate_sc,
                        dfly.d_lc_up_fp8, dfly.d_lc_up_sc,
                        dfly.d_lc_h_gate + static_cast<size_t>(s) * dfly.lc_inter,
                        dfly.d_lc_h_up   + static_cast<size_t>(s) * dfly.lc_inter,
                        dfly.d_lc_mid, dfly.lc_inter, D, e->stream);
                } else {
                    hy::launch_hy41_dfly_lc_e_add_swiglu_bf16(
                        dfly.d_prev_emb_n,
                        reinterpret_cast<const __nv_bfloat16*>(dfly.lc_gate_proj.d_w),
                        reinterpret_cast<const __nv_bfloat16*>(dfly.lc_up_proj.d_w),
                        dfly.d_lc_h_gate + static_cast<size_t>(s) * dfly.lc_inter,
                        dfly.d_lc_h_up   + static_cast<size_t>(s) * dfly.lc_inter,
                        dfly.d_lc_mid, dfly.lc_inter, D, e->stream);
                }
                e->cur_launches++;
                run_linear(e, dfly.lc_down_proj, dfly.d_lc_mid, dfly.d_lc_feat, 1u, true);
            }

            float* slot_logits = e->d_logits + static_cast<size_t>(s) * v_loc;
            static const bool enable_bf16_rescore = []() {
                const char* rs = std::getenv("BE_DFLY_LM_RESCORE");
                return !(rs && rs[0] == '0');
            }();
            const bool do_bf16_rescore = enable_bf16_rescore && !sharded_lm && (tp_ws == 1u) &&
                                         dfly.lm_head_i4.valid() && (head.kind == MAT_BF16) && (head.d_w != nullptr);
            hy::launch_hy41_dfly_lc_pruned_argmax_bf16(
                dfly.d_lc_feat,
                reinterpret_cast<const __nv_bfloat16*>(dfly.lc_out_proj.d_w),
                dfly.d_lc_out_row_l2,
                slot_logits, dfly.d_lc_slot_scale,
                dfly.d_lc_bound, dfly.d_lc_cta_val, dfly.d_lc_cta_idx,
                sharded_lm ? e->d_argmax_pairs : nullptr,
                sharded_lm ? nullptr : dfly.d_prev_id,
                sharded_lm ? nullptr : (dfly.d_draft_out + s),
                v_loc, dfly.lc_rank, s, 1.0f,
                sharded_lm ? tp_rank : 0u, sharded_lm ? tp_ws : 1u, e->stream,
                do_bf16_rescore ? h_slot : nullptr,
                do_bf16_rescore ? reinterpret_cast<const __nv_bfloat16*>(head.d_w) : nullptr,
                do_bf16_rescore ? D : 0u);
            e->cur_launches += 3u;

            if (sharded_lm) {
                if (!check_roce_rc(e, be_roce_argmax_allgather_u64(e->roce, e->d_argmax_pairs, e->d_argmax, 1u, e->stream),
                                   "hy41_dfly_lc_argmax")) return false;
                hy::k_hy41_dfly_store_pick<<<1, 32, 0, e->stream>>>(e->d_argmax, dfly.d_prev_id, dfly.d_draft_out + s);
                e->cur_launches += 2u;
            }

            if (run_conf) {
                hy::launch_hy41_dfly_confidence_head(
                    h_slot, dfly.d_lc_feat, dfly.d_conf_w, dfly.d_conf_b,
                    dfly.d_conf_p + s, 1u, D, dfly.conf_lc_rank, e->stream);
                e->cur_launches++;
            }
        }
        return true;
    }

    bool dfly_propose(
        be_engine* e,
        int32_t anchor_tok,
        uint32_t pos,
        uint32_t K,
        std::vector<int32_t>& out_draft)
    {
        namespace hy = bloodengine::spark::hy41;
        out_draft.clear();
        if (!e || !dfly.loaded || K == 0u || pos == 0u || last_h_pos == UINT32_MAX) return false;
        if (pos + 1u >= max_seq) return false;

        /* Flush completed prior verify step's CUDA events (stream was just synced by spark_engine.cu!) */
        if (e->prof_enabled && e->prof_num_marks >= 2u) {
            e->prof_flush_synced();
        }

        /* 12-CTA GPU-side DSA rollback if prior verify rejected draft tokens */
        if (pos < last_seq_len) {
            rollback_if_needed(e, pos);
        }

        /* Rule-0 Adaptive Speculation: honor explicit opts.draft_k > 0 or near-tail K < 5 strictly;
         * when opts.draft_k == 0 && K == 5 (default auto), Rule-0 owns draft depth up to kDflyMaxDraft (7)
         * and SAM burst width up to 15 (matching spark_engine.cu preds[17], max_seq - pos - 1 guarded!). */
        const uint32_t ctx_cap   = max_seq - pos - 1u;
        const bool     auto_rule0 = (e->opts.draft_k == 0u) && (K == 5u);
        const uint32_t eff_K     = std::min<uint32_t>(auto_rule0 ? hy::kDflyMaxDraft : std::min<uint32_t>(K, hy::kDflyMaxDraft), ctx_cap);
        const uint32_t sam_cap_k = std::min<uint32_t>(auto_rule0 ? 15u : std::min<uint32_t>(K, 15u), ctx_cap);
        if (eff_K == 0u) return false;

        /* 0. Closed-loop Rule-0 Adaptive Draft Depth + O(1) 4-Gram Hash SAM (0 GPU kernels!) */
        const uint32_t base_k = std::min<uint32_t>(eff_K, (tp_ws >= 2u) ? 6u : ((dfly.ema_acc_rate < 0.55f) ? 3u : 4u));
        if (dfly.cur_draft_k < base_k || dfly.cur_draft_k > eff_K) dfly.cur_draft_k = base_k;
        if (dfly.prev_prop_pos != UINT32_MAX && pos > dfly.prev_prop_pos) {
            const uint32_t last_acc = (pos - dfly.prev_prop_pos) - 1u;
            if (dfly.prev_prop_k > 0u) {
                const float r = std::min<float>(1.0f, static_cast<float>(last_acc) / static_cast<float>(dfly.prev_prop_k));
                dfly.ema_acc_rate = 0.65f * dfly.ema_acc_rate + 0.35f * r;
            }
            if (dfly.prev_prop_sam) {
                if (last_acc < 2u) {
                    dfly.sam_min_match = std::min<uint32_t>(12u, dfly.sam_min_match + 1u);
                    dfly.sam_burst_k   = std::max<uint32_t>(6u, dfly.sam_burst_k - 2u);
                } else if (last_acc >= dfly.prev_prop_k && dfly.prev_prop_k >= 4u) {
                    dfly.sam_min_match = 4u;
                    dfly.sam_burst_k   = std::min<uint32_t>(15u, dfly.sam_burst_k + 3u);
                } else if (last_acc >= 3u) {
                    dfly.sam_min_match = std::max<uint32_t>(4u, dfly.sam_min_match - 1u);
                    dfly.sam_burst_k   = std::min<uint32_t>(15u, dfly.sam_burst_k + 1u);
                }
            } else if (dfly.prev_prop_k > 0u) {
                if (last_acc >= dfly.prev_prop_k) {
                    dfly.full_acc_streak++;
                    dfly.cur_draft_k = std::min<uint32_t>(eff_K, dfly.cur_draft_k + ((dfly.full_acc_streak >= 2u) ? 2u : 1u));
                } else if (last_acc + 1u >= dfly.prev_prop_k && dfly.ema_acc_rate >= 0.65f) {
                    dfly.cur_draft_k = std::min<uint32_t>(eff_K, dfly.cur_draft_k + 1u);
                } else {
                    dfly.full_acc_streak = 0u;
                    if (last_acc <= 1u) dfly.cur_draft_k = base_k;
                    else if (last_acc <= 2u && dfly.cur_draft_k > base_k) dfly.cur_draft_k--;
                }
            }
        }
        if (dfly.enable_sam && eng_tok_history.size() >= pos && !dfly.is_media_placeholder(anchor_tok)) {
            if (dfly.sam_clean_hist.size() > pos) {
                dfly.sam_clean_hist.clear();
                dfly.sam.reset();
            }
            const size_t prev_n = dfly.sam_clean_hist.size();
            if (prev_n < pos) {
                dfly.sam_clean_hist.resize(pos);
                for (size_t i = prev_n; i < pos; ++i) {
                    const int32_t t = eng_tok_history[i];
                    dfly.sam_clean_hist[i] = dfly.is_media_placeholder(t) ? -static_cast<int32_t>(i + 1u) : t;
                }
            }
            dfly.sam.sync(dfly.sam_clean_hist, pos);
            if (pos >= dfly.sam_min_match + 4u) {
                std::vector<int32_t> sam_cand;
                uint32_t mlen = 0u;
                const uint32_t want_sam = std::min<uint32_t>(sam_cap_k, dfly.sam_burst_k);
                const uint32_t take = dfly.sam.propose(dfly.sam_clean_hist, pos, anchor_tok, dfly.sam_min_match, want_sam, sam_cand, &mlen);
                uint32_t clean_take = take;
                for (uint32_t j = 0u; j < take; ++j) {
                    if (sam_cand[j] < 0 || dfly.is_media_placeholder(sam_cand[j])) {
                        clean_take = j;
                        break;
                    }
                }
                if (clean_take < take) sam_cand.resize(clean_take);
                if (clean_take >= 3u && (mlen >= dfly.sam_min_match)) {
                    out_draft = std::move(sam_cand);
                    dfly.prev_prop_pos = pos;
                    dfly.prev_prop_sam = true;
                    dfly.prev_prop_k   = static_cast<uint32_t>(out_draft.size());
                    presubmit_engram_for_verify(pos, anchor_tok, out_draft);
                    return true;
                }
            }
        }

        const uint32_t W = std::min<uint32_t>(eff_K, dfly.cur_draft_k);
        dfly.prev_prop_pos = pos;
        dfly.prev_prop_sam = false;
        dfly.prev_prop_k   = W;
        const uint32_t D = hidden_size;

        const bool use_i4_lc  = dfly.lc_gu_h_i4.valid() && dfly.lc_gu_e_i4.valid() && dfly.lc_down_i4.valid();
        const bool use_fp8_lc = (dfly.d_lc_gate_fp8 != nullptr && dfly.d_lc_up_fp8 != nullptr);
        const bool use_fast_lc = dfly.has_lc && dfly.lc_is_swiglu && dfly.lc_has_vocab &&
            (use_i4_lc || use_fp8_lc ||
             (dfly.lc_gate_proj.kind == MAT_BF16 && dfly.lc_up_proj.kind == MAT_BF16 &&
              !dfly.lc_gate_proj.d_bias && !dfly.lc_up_proj.d_bias)) &&
            dfly.lc_out_proj.kind == MAT_BF16 && dfly.d_lc_out_row_l2 != nullptr &&
            dfly.lc_rank <= 512u && ((D & 7u) == 0u);
        const bool run_conf = dfly.has_conf && (dfly.conf_thresh > 0.0f) &&
                              (dfly.has_lc || dfly.conf_lc_rank == 0u);
        const bool can_monolithic = (!dfly.has_lc || use_fast_lc) &&
                                    (d_dfly_meta != nullptr && h_dfly_meta_pin != nullptr && h_dfly_ids_pin != nullptr);

        if (can_monolithic) {
            /* Populate pinned draft IDs & device-side Hy41DflyGraphMeta */
            h_dfly_ids_pin[0] = anchor_tok;
            for (uint32_t i = 1u; i < W; ++i) h_dfly_ids_pin[i] = dfly.mask_token_id;
            cudaMemcpyAsync(dfly.d_ids, h_dfly_ids_pin, static_cast<size_t>(W) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, e->stream);

            const uint32_t ctx_len = std::min<uint32_t>(pos, max_seq);
            int32_t h_row = -1;
            if (last_fwd_M > 0u && last_fwd_M <= 16u &&
                (pos - 1u) >= last_fwd_start_pos && (pos - 1u) < (last_fwd_start_pos + last_fwd_M)) {
                h_row = static_cast<int32_t>((pos - 1u) - last_fwd_start_pos);
            }
            bool any_topk = false;
            for (uint32_t dl = 0u; dl < 5u; ++dl) {
                if (dl < dfly.num_layers && ctx_len > hy::kIdxTopK && dfly.last_topk_rows[dl] > 0u) {
                    if ((pos - 1u) >= dfly.last_topk_start_pos[dl] &&
                        (pos - 1u) < (dfly.last_topk_start_pos[dl] + dfly.last_topk_rows[dl])) {
                        h_dfly_meta_pin->topk_row[dl] = static_cast<int32_t>((pos - 1u) - dfly.last_topk_start_pos[dl]);
                    } else {
                        h_dfly_meta_pin->topk_row[dl] = 0;
                    }
                    any_topk = true;
                } else {
                    h_dfly_meta_pin->topk_row[dl] = -1;
                }
            }
            const uint32_t ctx_k = (ctx_len > hy::kIdxTopK && any_topk)
                                       ? hy::kIdxTopK
                                       : std::min<uint32_t>(ctx_len, hy::kIdxTopK);
            h_dfly_meta_pin->pos          = static_cast<int32_t>(pos);
            h_dfly_meta_pin->ctx_len      = static_cast<int32_t>(ctx_len);
            h_dfly_meta_pin->ctx_k        = static_cast<int32_t>(ctx_k);
            h_dfly_meta_pin->h_target_row = h_row;
            h_dfly_meta_pin->tot_kv       = static_cast<int32_t>(ctx_k + W);
            h_dfly_meta_pin->pad[0] = h_dfly_meta_pin->pad[1] = 0;
            cudaMemcpyAsync(d_dfly_meta, h_dfly_meta_pin, sizeof(hy::Hy41DflyGraphMeta),
                            cudaMemcpyHostToDevice, e->stream);

            const bool try_graph = use_hy41_graphs && (e->opts.use_cuda_graph != 0);
            bool ran_graph = false;

            e->prof_mark(be_engine::PB_DRAFT);
            if (try_graph) {
                const DflyGraphKey dk{W, run_conf ? uint8_t(1) : uint8_t(0), {0u, 0u, 0u}};
                auto it = dfly_graphs.find(dk);
                if (it == dfly_graphs.end()) {
                    const uint64_t saved_l = e->cur_launches;
                    cudaGraph_t gr = nullptr;
                    cudaGraphExec_t exec = nullptr;
                    if (cudaStreamBeginCapture(e->stream, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
                        const bool em_ok = emit_dfly_graph_body(e, W, run_conf, d_dfly_meta);
                        const cudaError_t end_st = cudaStreamEndCapture(e->stream, &gr);
                        if (em_ok && end_st == cudaSuccess && gr != nullptr) {
                            if (cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0) == cudaSuccess && exec != nullptr) {
                                it = dfly_graphs.emplace(dk, exec).first;
                            }
                        }
                        if (gr) cudaGraphDestroy(gr);
                    }
                    e->cur_launches = saved_l;
                }
                if (it != dfly_graphs.end() && it->second != nullptr) {
                    cudaGraphLaunch(it->second, e->stream);
                    e->cur_launches += 1u;
                    ran_graph = true;
                }
            }
            if (!ran_graph) {
                if (!emit_dfly_graph_body(e, W, run_conf, d_dfly_meta)) return false;
            }
            e->prof_mark(be_engine::PB_NONE);

            /* Single coalesced 64B D2H DMA returning both draft_ids[0..W-1] and conf_p[0..W-1]! */
            const size_t d2h_bytes = run_conf
                ? ((8ULL + static_cast<size_t>(W)) * sizeof(int32_t))
                : (static_cast<size_t>(W) * sizeof(int32_t));
            cudaMemcpyAsync(dfly.h_draft_out_pin, dfly.d_draft_out, d2h_bytes,
                            cudaMemcpyDeviceToHost, e->stream);
            cudaStreamSynchronize(e->stream);
            e->prof_flush_synced();
            if (!check_roce_synced(e, "hy41_dfly_propose_sync")) return false;

            uint32_t take_k = W;
            if (run_conf) {
                /* Wave 26B Rule-0 Concave MoE-Collision Optimal Stopping:
                 *   k* = argmax_{k in 1..W} (1 + sum_{j=0}^{k-1} prod_{i=0}^{j} p_i) / T_norm(k)
                 * where T_norm(k) models the exact concave 512E top-16 unique-expert collision curve
                 * U(k+1) = 512*(1 - (496/512)^(k+1))! Trims low-conf Prose drafts while preserving full Code/Struct bursts! */
                static const float env_slope = []() -> float {
                    if (const char* s = std::getenv("BE_DFLY_SLOPE_RATIO")) {
                        const float v = std::strtof(s, nullptr);
                        if (v >= 0.0f && v <= 2.0f) return v;
                    }
                    return -1.0f;
                }();
                const bool hi_acc = (dfly.ema_acc_rate >= 0.65f);
                const float eff_slope = (env_slope >= 0.0f) ? env_slope
                    : ((tp_ws >= 2u) ? 0.08f
                       : (dfly.is_nvfp4_moe ? (hi_acc ? 0.21f : 0.33f)
                          : (use_bf16_act ? (hi_acc ? 0.16f : 0.20f) : (hi_acc ? 0.24f : 0.34f))));
                if (eff_slope > 0.0f) {
                    float best_util = -1.0f;
                    uint32_t best_k = 1u;
                    float cum_p = 1.0f;
                    float exp_tok = 1.0f;
                    const float keep_p = 496.0f / 512.0f;
                    float pow_keep = keep_p; /* (496/512)^1 */
                    const float u1 = 16.0f;  /* 512 * (1 - 496/512) */
                    for (uint32_t s = 0u; s < W; ++s) {
                        const float ps = fminf(1.0f, fmaxf(0.0f, dfly.h_conf_pin[s]));
                        cum_p *= ps;
                        exp_tok += cum_p;
                        pow_keep *= keep_p; /* (496/512)^(s+2) */
                        const float extra_u = (512.0f * (1.0f - pow_keep) - u1) / u1; /* concave in k = s+1 */
                        const float util = exp_tok / (1.0f + extra_u * eff_slope);
                        if (util > best_util) {
                            best_util = util;
                            best_k = s + 1u;
                        }
                    }
                    take_k = best_k;
                } else {
                    const float eff_cum = (dfly.cum_stop > 0.0f)
                        ? ((dfly.ema_acc_rate >= 0.72f) ? (dfly.cum_stop * 0.50f) : dfly.cum_stop)
                        : 0.0f;
                    const float eff_thr = (dfly.ema_acc_rate >= 0.72f) ? (dfly.conf_thresh * 0.85f) : dfly.conf_thresh;
                    float cum_prob = 1.0f;
                    for (uint32_t s = 0u; s < W; ++s) {
                        const float p_step = dfly.h_conf_pin[s];
                        cum_prob *= p_step;
                        if (s > 0u && (p_step < eff_thr || (eff_cum > 0.0f && cum_prob < eff_cum))) {
                            take_k = s;
                            break;
                        }
                    }
                }
                if (e->roce && tp_ws > 1u) {
                    uint32_t msg[16]{};
                    msg[0] = take_k;
                    if (!check_roce_rc(e, be_roce_bcast_ctrl_64b(e->roce, msg), "hy41_dfly_conf_sync")) return false;
                    take_k = std::min<uint32_t>(msg[0], W);
                }
            }
            out_draft.assign(dfly.h_draft_out_pin, dfly.h_draft_out_pin + take_k);
            dfly.prev_prop_k = static_cast<uint32_t>(out_draft.size());
            if (!out_draft.empty()) presubmit_engram_for_verify(pos, anchor_tok, out_draft);
            return !out_draft.empty();
        }

        /* Generic fallback LC path (non-BF16 or hidden-delta LC) */
        int32_t h_blk[hy::kDflyBlockSize];
        h_blk[0] = anchor_tok;
        for (uint32_t i = 1u; i < W; ++i) h_blk[i] = dfly.mask_token_id;
        cudaMemcpyAsync(dfly.d_ids, h_blk, static_cast<size_t>(W) * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);

        const uint32_t ctx_len = std::min<uint32_t>(pos, max_seq);
        h_dfly_meta_pin->pos          = static_cast<int32_t>(pos);
        h_dfly_meta_pin->ctx_len      = static_cast<int32_t>(ctx_len);
        h_dfly_meta_pin->h_target_row = -1;
        if (last_fwd_M > 0u && last_fwd_M <= 16u &&
            (pos - 1u) >= last_fwd_start_pos && (pos - 1u) < (last_fwd_start_pos + last_fwd_M)) {
            h_dfly_meta_pin->h_target_row = static_cast<int32_t>((pos - 1u) - last_fwd_start_pos);
        }
        for (uint32_t dl = 0u; dl < 5u; ++dl) h_dfly_meta_pin->topk_row[dl] = -1;
        h_dfly_meta_pin->ctx_k  = static_cast<int32_t>(std::min<uint32_t>(ctx_len, hy::kIdxTopK));
        h_dfly_meta_pin->tot_kv = h_dfly_meta_pin->ctx_k + static_cast<int32_t>(W);
        cudaMemcpyAsync(d_dfly_meta, h_dfly_meta_pin, sizeof(hy::Hy41DflyGraphMeta), cudaMemcpyHostToDevice, e->stream);

        e->prof_mark(be_engine::PB_DRAFT);
        embed_lookup(e, dfly.d_ids, dfly.d_h, W);
        if (dfly.has_fusion) {
            const uint32_t fuse_rows = dfly.fuse012 ? std::min<uint32_t>(3u, W) : 1u;
            hy::k_hy41_dfly_fuse_eh_meta<<<dim3(fuse_rows, 2u), 256, 0, e->stream>>>(
                dfly.d_h, dfly.d_enorm, d_last_h_post_norm, d_verify_h_post_norm,
                dfly.d_hnorm, dfly.d_cat, d_dfly_meta, fuse_rows, D, rms_eps);
            run_linear(e, dfly.eh_proj, dfly.d_cat, dfly.d_eh, fuse_rows, true);
            hy::launch_hy41_dfly_add_gates(
                dfly.d_h, dfly.d_eh, dfly.d_gate0, dfly.d_gate1, dfly.d_gate2, W, D, dfly.fuse012, e->stream);
            e->cur_launches += 2u;
        }
        const uint32_t kv_stride = hy::kIdxTopK + W;
        for (uint32_t dl = 0u; dl < dfly.num_layers; ++dl) {
            const DflyLayer& DL = dfly.layers[dl];
            const Layer& TL     = layers[dfly.target_layers[dl]];
            const bool has_lg   = (DL.linear_gate.kind != MAT_NONE);
            k_eng_rmsnorm_rows<<<W, 256, 0, e->stream>>>(dfly.d_h, DL.d_in_norm, dfly.d_xnorm, W, D, rms_eps, 0u);
            run_linear(e, DL.q_a_proj, dfly.d_xnorm, dfly.d_q_a, W, true);
            run_linear(e, DL.kv_a_proj, dfly.d_xnorm, dfly.d_kv_a, W, true);
            if (has_lg) run_linear(e, DL.linear_gate, dfly.d_xnorm, dfly.d_attn_gate, W, true);
            k_eng_rmsnorm_rows<<<W, 256, 0, e->stream>>>(dfly.d_q_a, DL.d_q_a_norm, dfly.d_q_a, W, hy::kQLoraRank, rms_eps, 0u);
            run_linear(e, DL.q_b_proj, dfly.d_q_a, dfly.d_q_b, W, true);
            if (DL.d_w_uk_fp8) hy::launch_hy41_mla_q_absorb_fp8(dfly.d_q_b, DL.d_w_uk_fp8, DL.d_w_uk_sc, d_inv_freq_dsa, dfly.d_q_abs, dfly.d_q_pe, W, dfly.h_loc, hy::kQkHeadDim, pos, nullptr, hy::kRopeThetaDsa, 1u, e->stream);
            else               hy::launch_hy41_mla_q_absorb(dfly.d_q_b, DL.d_w_uk_bf16, d_inv_freq_dsa, dfly.d_q_abs, dfly.d_q_pe, W, dfly.h_loc, hy::kQkHeadDim, pos, nullptr, hy::kRopeThetaDsa, 1u, e->stream);
            hy::launch_hy41_kv_norm_rope_cache(dfly.d_kv_a, DL.d_kv_a_norm, d_inv_freq_dsa, dfly.d_blk_ckv_scratch, nullptr, dfly.d_blk_kpe_scratch, nullptr, dfly.d_blk_ckv_f32, dfly.d_blk_kpe_f32, W, hy::kKvADim, pos, nullptr, 8u, 8u, 0u, hy::kKvModeBf16, hy::kRopeThetaDsa, e->stream, rms_eps);
            hy::k_hy41_dfly_gather_kv_and_ids_meta<<<kv_stride, 256, 0, e->stream>>>(TL.d_ckv_cache, TL.d_ckv_scale, TL.d_kpe_cache, TL.d_kpe_scale, dfly.d_last_topk[dl], dfly.d_blk_ckv_f32, dfly.d_blk_kpe_f32, dfly.d_shared_ckv, dfly.d_shared_ckv_sc, dfly.d_shared_kpe, dfly.d_shared_kpe_sc, dfly.d_attn_ids, d_dfly_meta, dl, W, kv_mode);
            hy::launch_hy41_mla_sdpa_sink(dfly.d_q_abs, dfly.d_q_pe, dfly.d_shared_ckv, dfly.d_shared_ckv_sc, dfly.d_shared_kpe, dfly.d_shared_kpe_sc, DL.d_sinks, dfly.d_attn_ids, dfly.d_out_lat, W, dfly.h_loc, 0u, nullptr, kv_stride, 0u, 0u, 0u, 0u, kv_stride, kv_mode, e->stream, hy::kMlaScale, d_mla_split, 16u, nullptr, nullptr, &d_dfly_meta->tot_kv);
            if (DL.d_w_uv_fp8) hy::launch_hy41_mla_v_unembed_gate_fp8(dfly.d_out_lat, DL.d_w_uv_fp8, DL.d_w_uv_sc, has_lg ? dfly.d_attn_gate : nullptr, dfly.d_attn_out, W, dfly.h_loc, dfly.h_loc * hy::kVHeadDim, e->stream);
            else               hy::launch_hy41_mla_v_unembed_gate(dfly.d_out_lat, DL.d_w_uv_bf16, has_lg ? dfly.d_attn_gate : nullptr, dfly.d_attn_out, W, dfly.h_loc, dfly.h_loc * hy::kVHeadDim, e->stream);
            run_linear(e, DL.o_proj, dfly.d_attn_out, dfly.d_branch, W, true);
            if (!hy41_allreduce_f32(e, dfly.d_branch, static_cast<size_t>(W) * D, "hy41_dfly_o_ar")) return false;
            if (DL.d_post_proj_norm) k_eng_rmsnorm_rows<<<W, 256, 0, e->stream>>>(dfly.d_branch, DL.d_post_proj_norm, dfly.d_branch, W, D, rms_eps, 0u);
            k_eng_add_f32<<<static_cast<unsigned>((static_cast<size_t>(W) * D + 255ULL) / 256ULL), 256, 0, e->stream>>>(dfly.d_h, dfly.d_branch, static_cast<size_t>(W) * D);
            k_eng_rmsnorm_rows<<<W, 256, 0, e->stream>>>(dfly.d_h, DL.d_post_attn_norm, dfly.d_xnorm, W, D, rms_eps, 0u);
            if (!hy41_run_exl3_mlp_m16(e, DL.gate_proj, DL.up_proj, DL.down_proj, DL.exl3_gu_same_su,
                                       dfly.d_xnorm, dfly.d_branch, W, 0u, 0.0f)) {
                run_linear(e, DL.gate_proj, dfly.d_xnorm, dfly.d_mlp_gate, W, true);
                run_linear(e, DL.up_proj,   dfly.d_xnorm, dfly.d_mlp_up,   W, true);
                hy::k_hy41_clamped_swiglu<<<dim3((DL.inter_loc + 255u) / 256u, W), 256, 0, e->stream>>>(dfly.d_mlp_gate, dfly.d_mlp_up, dfly.d_mlp_act, W, DL.inter_loc, 0.0f);
                run_linear(e, DL.down_proj, dfly.d_mlp_act, dfly.d_branch, W, true);
            }
            if (!hy41_allreduce_f32(e, dfly.d_branch, static_cast<size_t>(W) * D, "hy41_dfly_down_ar")) return false;
            if (DL.d_post_mlp_norm) k_eng_rmsnorm_rows<<<W, 256, 0, e->stream>>>(dfly.d_branch, DL.d_post_mlp_norm, dfly.d_branch, W, D, rms_eps, 0u);
            k_eng_add_f32<<<static_cast<unsigned>((static_cast<size_t>(W) * D + 255ULL) / 256ULL), 256, 0, e->stream>>>(dfly.d_h, dfly.d_branch, static_cast<size_t>(W) * D);
        }
        const float* fn_w = dfly.d_final_norm ? dfly.d_final_norm : e->d_final_norm;
        k_eng_rmsnorm_rows<<<W, 256, 0, e->stream>>>(dfly.d_h, fn_w, dfly.d_h_norm, W, D, rms_eps, 0u);
        const BeMatrix& head = e->tie_embeddings ? e->embed_tokens : e->lm_head;
        const uint32_t v_loc = head.N;
        run_linear(e, head, dfly.d_h_norm, e->d_logits, W, false);
        float* const d_delta_logits = e->d_logits + static_cast<size_t>(W) * v_loc;
        out_draft.reserve(W);
        int32_t prev_tok = anchor_tok;
        for (uint32_t s = 0u; s < W; ++s) {
            const float* h_slot = dfly.d_h_norm + static_cast<size_t>(s) * D;
            cudaMemcpyAsync(dfly.d_prev_id, &prev_tok, sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
            embed_lookup(e, dfly.d_prev_id, dfly.d_prev_emb, 1u);
            hy::launch_hy41_dfly_lc_concat_norm(h_slot, dfly.d_lc_hnorm, dfly.d_prev_emb, dfly.d_lc_enorm, dfly.d_cat, 1u, D, e->stream, rms_eps);
            if (dfly.lc_is_swiglu) {
                run_linear(e, dfly.lc_gate_proj, dfly.d_cat, dfly.d_lc_mid, 1u, true);
                run_linear(e, dfly.lc_up_proj,   dfly.d_cat, dfly.d_lc_mid2, 1u, true);
                hy::k_hy41_clamped_swiglu<<<dim3((dfly.lc_inter + 255u) / 256u, 1u), 256, 0, e->stream>>>(dfly.d_lc_mid, dfly.d_lc_mid2, dfly.d_lc_mid, 1u, dfly.lc_inter, 0.0f);
            } else {
                run_linear(e, dfly.lc_gate_proj, dfly.d_cat, dfly.d_lc_mid, 1u, true);
                bloodengine::spark::hy41_rt::k_hy41_silu_inplace<<<(dfly.lc_inter + 255u) / 256u, 256, 0, e->stream>>>(dfly.d_lc_mid, dfly.lc_inter);
            }
            run_linear(e, dfly.lc_down_proj, dfly.d_lc_mid, dfly.d_lc_feat, 1u, true);
            if (dfly.lc_has_vocab) {
                run_linear(e, dfly.lc_out_proj, dfly.d_lc_feat, d_delta_logits, 1u, false);
            } else {
                run_linear(e, dfly.lc_out_proj, dfly.d_lc_feat, dfly.d_lc_delta_h, 1u, false);
                run_linear(e, head, dfly.d_lc_delta_h, d_delta_logits, 1u, false);
            }
            float* slot_logits = e->d_logits + static_cast<size_t>(s) * v_loc;
            hy::launch_hy41_dfly_lc_add_scaled_logits(slot_logits, d_delta_logits, dfly.d_lc_slot_scale, slot_logits, v_loc, s, 1.0f, e->stream);
            if (e->lm_head_sharded_b16 && e->roce && tp_ws > 1u) {
                k_eng_argmax_sharded_b16_u64<<<1, 256, 0, e->stream>>>(slot_logits, 1u, v_loc, tp_rank, tp_ws, e->d_argmax_pairs);
                if (!check_roce_rc(e, be_roce_argmax_allgather_u64(e->roce, e->d_argmax_pairs, e->d_argmax, 1u, e->stream), "hy41_dfly_lc_argmax")) return false;
            } else {
                k_eng_argmax_f32<<<1, 256, 0, e->stream>>>(slot_logits, v_loc, e->d_argmax);
            }
            if (dfly.has_conf) hy::launch_hy41_dfly_confidence_head(h_slot, dfly.d_lc_feat, dfly.d_conf_w, dfly.d_conf_b, dfly.d_conf_p, 1u, D, dfly.conf_lc_rank, e->stream);
            int32_t picked = 0;
            float   conf_p = 1.0f;
            cudaMemcpyAsync(&picked, e->d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream);
            if (dfly.has_conf) cudaMemcpyAsync(&conf_p, dfly.d_conf_p, sizeof(float), cudaMemcpyDeviceToHost, e->stream);
            cudaStreamSynchronize(e->stream);
            if (!check_roce_synced(e, "hy41_dfly_lc_sync")) return false;
            out_draft.push_back(picked);
            prev_tok = picked;
            if (dfly.has_conf && dfly.conf_thresh > 0.0f && conf_p < dfly.conf_thresh) break;
        }
        e->prof_mark(be_engine::PB_NONE);
        e->prof_flush_synced();
        if (!out_draft.empty()) presubmit_engram_for_verify(pos, anchor_tok, out_draft);
        return !out_draft.empty();
    }

    void free_dfly() {
        for (auto& kv : dfly_graphs) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        dfly_graphs.clear();
        dfly.sam.reset();
        auto freep = [&](auto*& p) {
            hy41_detach_pool_ptr(p);
            if (p) { cudaFree(p); p = nullptr; }
        };
        freep(dfly.d_enorm); freep(dfly.d_hnorm);
        hy41_detach_pool_mat(dfly.eh_proj);   dfly.eh_proj.free_gpu();
        hy41_detach_pool_i4(dfly.eh_proj_i4); dfly.eh_proj_i4.free_gpu();
        freep(dfly.d_gate0); freep(dfly.d_gate1); freep(dfly.d_gate2);
        for (auto& DL : dfly.layers) {
            freep(DL.d_in_norm); freep(DL.d_post_attn_norm);
            hy41_detach_pool_mat(DL.q_a_proj); DL.q_a_proj.free_gpu(); freep(DL.d_q_a_norm);
            hy41_detach_pool_mat(DL.q_b_proj); DL.q_b_proj.free_gpu();
            hy41_detach_pool_mat(DL.kv_a_proj); DL.kv_a_proj.free_gpu(); freep(DL.d_kv_a_norm);
            freep(DL.d_w_uk_bf16); freep(DL.d_w_uv_bf16);
            freep(DL.d_w_uk_fp8);  freep(DL.d_w_uk_sc);
            freep(DL.d_w_uv_fp8);  freep(DL.d_w_uv_sc);
            hy41_detach_pool_mat(DL.linear_gate); DL.linear_gate.free_gpu(); freep(DL.d_sinks);
            hy41_detach_pool_mat(DL.o_proj); DL.o_proj.free_gpu(); freep(DL.d_post_proj_norm);
            hy41_detach_pool_mat(DL.gate_proj); DL.gate_proj.free_gpu();
            hy41_detach_pool_mat(DL.up_proj);   DL.up_proj.free_gpu();
            hy41_detach_pool_mat(DL.down_proj); DL.down_proj.free_gpu();
            freep(DL.d_post_mlp_norm);
            hy41_detach_pool_i4(DL.qkvl_i4);   DL.qkvl_i4.free_gpu();
            hy41_detach_pool_i4(DL.q_b_i4);    DL.q_b_i4.free_gpu();
            hy41_detach_pool_i4(DL.o_proj_i4); DL.o_proj_i4.free_gpu();
            hy41_detach_pool_i4(DL.gu_i4);     DL.gu_i4.free_gpu();
            hy41_detach_pool_i4(DL.dn_i4);     DL.dn_i4.free_gpu();
        }
        dfly.layers.clear();
        freep(dfly.d_final_norm);
        freep(dfly.d_lc_hnorm); freep(dfly.d_lc_enorm);
        dfly.lc_gate_proj.free_gpu(); dfly.lc_up_proj.free_gpu();
        freep(dfly.d_lc_gate_fp8); freep(dfly.d_lc_gate_sc);
        freep(dfly.d_lc_up_fp8);   freep(dfly.d_lc_up_sc);
        freep(dfly.d_lm_fp8);      freep(dfly.d_lm_sc);
        dfly.lm_fp8_n = 0u;
        dfly.lc_gu_h_i4.free_gpu(); dfly.lc_gu_e_i4.free_gpu();
        dfly.lc_down_i4.free_gpu(); dfly.lm_head_i4.free_gpu();
        dfly.i4_sc.free_gpu();
        freep(dfly.d_qkvl); freep(dfly.d_mlp_gu);
        freep(dfly.d_lc_h_gu); freep(dfly.d_lc_e_gu);
        dfly.lc_down_proj.free_gpu(); dfly.lc_out_proj.free_gpu();
        freep(dfly.d_lc_slot_scale);
        freep(dfly.d_lc_out_row_l2);
        freep(dfly.d_conf_w); freep(dfly.d_conf_b);
        for (uint32_t s = 0u; s < 5u; ++s) {
            freep(dfly.d_last_topk[s]);
            dfly.last_topk_start_pos[s] = 0u;
            dfly.last_topk_rows[s]      = 0u;
        }
        freep(dfly.d_ids); freep(dfly.d_prev_id);
        freep(dfly.d_h); freep(dfly.d_h_norm); freep(dfly.d_xnorm); freep(dfly.d_branch);
        freep(dfly.d_cat); freep(dfly.d_eh); freep(dfly.d_prev_emb);
        freep(dfly.d_q_a); freep(dfly.d_q_b); freep(dfly.d_q_abs); freep(dfly.d_q_pe);
        freep(dfly.d_kv_a); freep(dfly.d_blk_ckv_f32); freep(dfly.d_blk_kpe_f32);
        freep(dfly.d_blk_ckv_scratch); freep(dfly.d_blk_kpe_scratch);
        freep(dfly.d_shared_ckv); freep(dfly.d_shared_ckv_sc);
        freep(dfly.d_shared_kpe); freep(dfly.d_shared_kpe_sc);
        freep(dfly.d_attn_ids); freep(dfly.d_out_lat);
        freep(dfly.d_attn_gate); freep(dfly.d_attn_out);
        freep(dfly.d_mlp_gate); freep(dfly.d_mlp_up); freep(dfly.d_mlp_act);
        freep(dfly.d_lc_mid); freep(dfly.d_lc_mid2); freep(dfly.d_lc_feat);
        freep(dfly.d_lc_delta_h); freep(dfly.d_lc_h_normed);
        freep(dfly.d_lc_h_gate); freep(dfly.d_lc_h_up); freep(dfly.d_prev_emb_n);
        freep(dfly.d_lc_bound); freep(dfly.d_lc_cta_val); freep(dfly.d_lc_cta_idx);
        freep(dfly.d_draft_out);
        dfly.d_conf_p = nullptr;
        if (dfly.h_draft_out_pin) { cudaFreeHost(dfly.h_draft_out_pin); dfly.h_draft_out_pin = nullptr; }
        dfly.h_conf_pin = nullptr;
        dfly.loaded = false; dfly.has_fusion = false; dfly.fuse012 = false;
        dfly.has_lc = false; dfly.has_conf = false; dfly.num_layers = 0u;
    }

    /* ============================================================================
     * 4. Wave 26B Pass 2C: Multi-Slot Ragged-KV Batched Decode (B=1..16, 0-ULP!)
     * ============================================================================ */
    void free_batch_slots() {
        for (auto& kv : batch.graphs) {
            for (uint32_t s = 0u; s < kv.second.num_segs && s < 5u; ++s) {
                if (kv.second.execs[s]) cudaGraphExecDestroy(kv.second.execs[s]);
            }
        }
        batch.graphs.clear();
        for (void*& p : batch.d_ckv)      if (p) { cudaFree(p); p = nullptr; }
        for (float*& p : batch.d_ckv_sc)  if (p) { cudaFree(p); p = nullptr; }
        for (void*& p : batch.d_kpe)      if (p) { cudaFree(p); p = nullptr; }
        for (float*& p : batch.d_kpe_sc)  if (p) { cudaFree(p); p = nullptr; }
        batch.d_ckv.clear(); batch.d_ckv_sc.clear(); batch.d_kpe.clear(); batch.d_kpe_sc.clear();
        if (batch.d_ids)       { cudaFree(batch.d_ids);       batch.d_ids       = nullptr; }
        if (batch.d_pos)       { cudaFree(batch.d_pos);       batch.d_pos       = nullptr; }
        if (batch.d_slots)     { cudaFree(batch.d_slots);     batch.d_slots     = nullptr; }
        if (batch.h_ids_pin)   { cudaFreeHost(batch.h_ids_pin);   batch.h_ids_pin   = nullptr; }
        if (batch.h_pos_pin)   { cudaFreeHost(batch.h_pos_pin);   batch.h_pos_pin   = nullptr; }
        if (batch.h_slots_pin) { cudaFreeHost(batch.h_slots_pin); batch.h_slots_pin = nullptr; }
        if (batch.h_out_pin)   { cudaFreeHost(batch.h_out_pin);   batch.h_out_pin   = nullptr; }
        for (uint32_t i = 0u; i < BatchState::kMaxSlots; ++i) {
            batch.slot_hist[i].clear();
            batch.slot_len[i] = 0u;
        }
        batch.slot_cap = 0u;
        batch.slot_row_cap = 0u;
    }

    bool ensure_batch_slots(uint32_t num_slots, uint32_t req_slot_seq) {
        namespace hy = bloodengine::spark::hy41;
        if (num_slots == 0u || num_slots > BatchState::kMaxSlots || layers.empty()) return false;
        const uint32_t cap_seq = std::min<uint32_t>(std::max<uint32_t>(req_slot_seq, 256u), std::min<uint32_t>(max_seq, hy::kIdxTopK));
        if (batch.slot_cap >= num_slots && batch.slot_row_cap >= cap_seq && batch.d_ckv.size() == num_layers && batch.d_ids != nullptr) {
            return true;
        }
        free_batch_slots();
        batch.d_ckv.assign(num_layers, nullptr);
        batch.d_ckv_sc.assign(num_layers, nullptr);
        batch.d_kpe.assign(num_layers, nullptr);
        batch.d_kpe_sc.assign(num_layers, nullptr);
        const size_t tot_rows = static_cast<size_t>(num_slots) * cap_seq;
        for (uint32_t li = 0u; li < num_layers; ++li) {
            if (kv_mode == hy::kKvModeFp8G32) {
                if (cudaMalloc(&batch.d_ckv[li],    tot_rows * hy::kKvLoraRank) != cudaSuccess ||
                    cudaMalloc(&batch.d_ckv_sc[li], tot_rows * 16ULL * sizeof(float)) != cudaSuccess ||
                    cudaMalloc(&batch.d_kpe[li],    tot_rows * hy::kQkRopeDim) != cudaSuccess ||
                    cudaMalloc(&batch.d_kpe_sc[li], tot_rows * 2ULL * sizeof(float)) != cudaSuccess) {
                    free_batch_slots();
                    return false;
                }
            } else {
                if (cudaMalloc(&batch.d_ckv[li], tot_rows * hy::kKvLoraRank * sizeof(__nv_bfloat16)) != cudaSuccess ||
                    cudaMalloc(&batch.d_kpe[li], tot_rows * hy::kQkRopeDim  * sizeof(__nv_bfloat16)) != cudaSuccess) {
                    free_batch_slots();
                    return false;
                }
            }
        }
        if (cudaMalloc(&batch.d_ids,   BatchState::kMaxSlots * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&batch.d_pos,   BatchState::kMaxSlots * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&batch.d_slots, BatchState::kMaxSlots * sizeof(int32_t)) != cudaSuccess ||
            cudaMallocHost(&batch.h_ids_pin,   BatchState::kMaxSlots * sizeof(int32_t)) != cudaSuccess ||
            cudaMallocHost(&batch.h_pos_pin,   BatchState::kMaxSlots * sizeof(int32_t)) != cudaSuccess ||
            cudaMallocHost(&batch.h_slots_pin, BatchState::kMaxSlots * sizeof(int32_t)) != cudaSuccess ||
            cudaMallocHost(&batch.h_out_pin,   BatchState::kMaxSlots * sizeof(int32_t)) != cudaSuccess) {
            free_batch_slots();
            return false;
        }
        batch.slot_cap = num_slots;
        batch.slot_row_cap = cap_seq;
        return true;
    }

    bool batch_prefill_slot(
        be_engine* e,
        uint32_t slot,
        const int32_t* h_tokens,
        uint32_t n_toks,
        int32_t* out_first_tok)
    {
        namespace hy = bloodengine::spark::hy41;
        if (!e || slot >= batch.slot_cap || !h_tokens || n_toks == 0u || n_toks > batch.slot_row_cap) return false;
        reset_state(e);
        uint32_t pos = 0u;
        const uint32_t chunk_cap = std::max<uint32_t>(1u, e->max_m ? e->max_m : 2048u);
        while (pos < n_toks) {
            const uint32_t mc = std::min<uint32_t>(chunk_cap, n_toks - pos);
            const bool is_last = (pos + mc == n_toks);
            cudaMemcpyAsync(e->d_tok_in, h_tokens + pos, static_cast<size_t>(mc) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, e->stream);
            if (!forward_rows(e, e->d_tok_in, h_tokens + pos, mc, pos, nullptr, is_last)) return false;
            pos += mc;
        }
        int32_t first_tok = 0;
        cudaMemcpyAsync(&first_tok, e->d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream);

        /* Copy slot KV rows [0..n_toks-1] from L.d_ckv_cache -> batch.d_ckv[li] + slot * slot_row_cap */
        const size_t dst_row = static_cast<size_t>(slot) * batch.slot_row_cap;
        for (uint32_t li = 0u; li < num_layers; ++li) {
            const Layer& L = layers[li];
            if (kv_mode == hy::kKvModeFp8G32) {
                cudaMemcpyAsync(reinterpret_cast<uint8_t*>(batch.d_ckv[li]) + dst_row * hy::kKvLoraRank,
                                L.d_ckv_cache, static_cast<size_t>(n_toks) * hy::kKvLoraRank,
                                cudaMemcpyDeviceToDevice, e->stream);
                cudaMemcpyAsync(batch.d_ckv_sc[li] + dst_row * 16ULL,
                                L.d_ckv_scale, static_cast<size_t>(n_toks) * 16ULL * sizeof(float),
                                cudaMemcpyDeviceToDevice, e->stream);
                cudaMemcpyAsync(reinterpret_cast<uint8_t*>(batch.d_kpe[li]) + dst_row * hy::kQkRopeDim,
                                L.d_kpe_cache, static_cast<size_t>(n_toks) * hy::kQkRopeDim,
                                cudaMemcpyDeviceToDevice, e->stream);
                cudaMemcpyAsync(batch.d_kpe_sc[li] + dst_row * 2ULL,
                                L.d_kpe_scale, static_cast<size_t>(n_toks) * 2ULL * sizeof(float),
                                cudaMemcpyDeviceToDevice, e->stream);
            } else {
                cudaMemcpyAsync(reinterpret_cast<__nv_bfloat16*>(batch.d_ckv[li]) + dst_row * hy::kKvLoraRank,
                                L.d_ckv_cache, static_cast<size_t>(n_toks) * hy::kKvLoraRank * sizeof(__nv_bfloat16),
                                cudaMemcpyDeviceToDevice, e->stream);
                cudaMemcpyAsync(reinterpret_cast<__nv_bfloat16*>(batch.d_kpe[li]) + dst_row * hy::kQkRopeDim,
                                L.d_kpe_cache, static_cast<size_t>(n_toks) * hy::kQkRopeDim * sizeof(__nv_bfloat16),
                                cudaMemcpyDeviceToDevice, e->stream);
            }
        }
        cudaStreamSynchronize(e->stream);
        batch.slot_hist[slot].assign(h_tokens, h_tokens + n_toks);
        batch.slot_len[slot] = n_toks;
        solo_owner_slot = slot;
        solo_owner_len  = n_toks;
        if (out_first_tok) *out_first_tok = first_tok;
        return true;
    }

    void reset_slot_state(uint32_t slot) {
        if (slot < BatchState::kMaxSlots) {
            batch.slot_hist[slot].clear();
            batch.slot_len[slot] = 0u;
            if (solo_owner_slot == slot) {
                solo_owner_slot = UINT32_MAX;
                solo_owner_len  = 0u;
            }
        }
    }

    /* PR #267 Multi-Slot Concurrency Fix: ensure solo KV + Engram history mirror `slot`'s [0..seq_len-1]
     * before any solo prefill continuation, solo decode step, DFly2.1 step, or SSD prefix save.
     * Zero-cost no-op when `max_batch_size == 1`, `seq_len == 0`, or solo already owns `slot` at `seq_len`! */
    bool bind_slot_kv_to_solo(
        be_engine* e,
        uint32_t slot,
        uint32_t seq_len)
    {
        namespace hy = bloodengine::spark::hy41;
        if (!e || !supports_multi_slot() || e->opts.max_batch_size <= 1u) return true;
        if (slot >= BatchState::kMaxSlots) return false;
        if (seq_len == 0u) {
            eng_tok_history.clear();
            dfly.sam.reset();
            last_fwd_start_pos = 0u;
            last_fwd_M         = 0u;
            last_h_pos         = UINT32_MAX;
            last_seq_len       = 0u;
            solo_owner_slot    = slot;
            solo_owner_len     = 0u;
            return true;
        }
        if (solo_owner_slot == slot && solo_owner_len == seq_len && last_seq_len == seq_len) {
            return true;
        }
        if (slot >= batch.slot_cap || seq_len > batch.slot_row_cap || seq_len > batch.slot_len[slot]) {
            return false;
        }
        const size_t src_row = static_cast<size_t>(slot) * batch.slot_row_cap;
        for (uint32_t li = 0u; li < num_layers; ++li) {
            const Layer& L = layers[li];
            if (kv_mode == hy::kKvModeFp8G32) {
                cudaMemcpyAsync(L.d_ckv_cache,
                                reinterpret_cast<const uint8_t*>(batch.d_ckv[li]) + src_row * hy::kKvLoraRank,
                                static_cast<size_t>(seq_len) * hy::kKvLoraRank,
                                cudaMemcpyDeviceToDevice, e->stream);
                cudaMemcpyAsync(L.d_ckv_scale,
                                batch.d_ckv_sc[li] + src_row * 16ULL,
                                static_cast<size_t>(seq_len) * 16ULL * sizeof(float),
                                cudaMemcpyDeviceToDevice, e->stream);
                cudaMemcpyAsync(L.d_kpe_cache,
                                reinterpret_cast<const uint8_t*>(batch.d_kpe[li]) + src_row * hy::kQkRopeDim,
                                static_cast<size_t>(seq_len) * hy::kQkRopeDim,
                                cudaMemcpyDeviceToDevice, e->stream);
                cudaMemcpyAsync(L.d_kpe_scale,
                                batch.d_kpe_sc[li] + src_row * 2ULL,
                                static_cast<size_t>(seq_len) * 2ULL * sizeof(float),
                                cudaMemcpyDeviceToDevice, e->stream);
            } else {
                cudaMemcpyAsync(L.d_ckv_cache,
                                reinterpret_cast<const __nv_bfloat16*>(batch.d_ckv[li]) + src_row * hy::kKvLoraRank,
                                static_cast<size_t>(seq_len) * hy::kKvLoraRank * sizeof(__nv_bfloat16),
                                cudaMemcpyDeviceToDevice, e->stream);
                cudaMemcpyAsync(L.d_kpe_cache,
                                reinterpret_cast<const __nv_bfloat16*>(batch.d_kpe[li]) + src_row * hy::kQkRopeDim,
                                static_cast<size_t>(seq_len) * hy::kQkRopeDim * sizeof(__nv_bfloat16),
                                cudaMemcpyDeviceToDevice, e->stream);
            }
        }
        eng_tok_history.assign(batch.slot_hist[slot].begin(),
                               batch.slot_hist[slot].begin() + std::min<size_t>(seq_len, batch.slot_hist[slot].size()));
        if (eng_tok_history.size() < seq_len) eng_tok_history.resize(seq_len, hy::kEngramPadId);
        dfly.sam.reset();
        dfly.sam.sync(eng_tok_history, eng_tok_history.size());
        last_fwd_start_pos = 0u;
        last_fwd_M         = 0u;
        last_h_pos         = UINT32_MAX;
        last_seq_len       = seq_len;
        solo_owner_slot    = slot;
        solo_owner_len     = seq_len;
        return true;
    }

    bool forward_rows_slot(
        be_engine* e,
        uint32_t slot,
        const int32_t* d_ids,
        const int32_t* h_ids,
        uint32_t M,
        uint32_t start_pos,
        const int32_t* d_start_pos,
        bool compute_logits)
    {
        const bool multi = (!d_start_pos && supports_multi_slot() && e && e->opts.max_batch_size > 1u);
        if (multi) {
            if (!bind_slot_kv_to_solo(e, slot, start_pos)) return false;
        }
        const bool ok = forward_rows(e, d_ids, h_ids, M, start_pos, d_start_pos, compute_logits);
        if (ok && multi) {
            if (!sync_slot_kv_from_solo(e, slot, start_pos, M, h_ids)) {
                solo_owner_slot = slot;
                solo_owner_len  = start_pos + M;
            }
        }
        return ok;
    }

    bool sync_slot_kv_from_solo(
        be_engine* e,
        uint32_t slot,
        uint32_t start_pos,
        uint32_t n_toks,
        const int32_t* h_tokens)
    {
        namespace hy = bloodengine::spark::hy41;
        if (!e || !supports_multi_slot() || slot >= BatchState::kMaxSlots || n_toks == 0u) return false;
        const uint32_t req_slots = std::min<uint32_t>(
            std::max<uint32_t>(e->opts.max_batch_size, slot + 1u), BatchState::kMaxSlots);
        const uint32_t req_seq = std::min<uint32_t>(
            std::max<uint32_t>(max_seq, start_pos + n_toks + 16u), hy::kIdxTopK);
        if (start_pos + n_toks > req_seq) {
            solo_owner_slot = slot;
            solo_owner_len  = start_pos + n_toks;
            return false;
        }
        if (!ensure_batch_slots(req_slots, req_seq)) return false;
        const size_t dst_row = static_cast<size_t>(slot) * batch.slot_row_cap + start_pos;
        const size_t src_row = static_cast<size_t>(start_pos);
        for (uint32_t li = 0u; li < num_layers; ++li) {
            const Layer& L = layers[li];
            if (kv_mode == hy::kKvModeFp8G32) {
                cudaMemcpyAsync(reinterpret_cast<uint8_t*>(batch.d_ckv[li]) + dst_row * hy::kKvLoraRank,
                                reinterpret_cast<const uint8_t*>(L.d_ckv_cache) + src_row * hy::kKvLoraRank,
                                static_cast<size_t>(n_toks) * hy::kKvLoraRank,
                                cudaMemcpyDeviceToDevice, e->stream);
                cudaMemcpyAsync(batch.d_ckv_sc[li] + dst_row * 16ULL,
                                L.d_ckv_scale + src_row * 16ULL,
                                static_cast<size_t>(n_toks) * 16ULL * sizeof(float),
                                cudaMemcpyDeviceToDevice, e->stream);
                cudaMemcpyAsync(reinterpret_cast<uint8_t*>(batch.d_kpe[li]) + dst_row * hy::kQkRopeDim,
                                reinterpret_cast<const uint8_t*>(L.d_kpe_cache) + src_row * hy::kQkRopeDim,
                                static_cast<size_t>(n_toks) * hy::kQkRopeDim,
                                cudaMemcpyDeviceToDevice, e->stream);
                cudaMemcpyAsync(batch.d_kpe_sc[li] + dst_row * 2ULL,
                                L.d_kpe_scale + src_row * 2ULL,
                                static_cast<size_t>(n_toks) * 2ULL * sizeof(float),
                                cudaMemcpyDeviceToDevice, e->stream);
            } else {
                cudaMemcpyAsync(reinterpret_cast<__nv_bfloat16*>(batch.d_ckv[li]) + dst_row * hy::kKvLoraRank,
                                reinterpret_cast<const __nv_bfloat16*>(L.d_ckv_cache) + src_row * hy::kKvLoraRank,
                                static_cast<size_t>(n_toks) * hy::kKvLoraRank * sizeof(__nv_bfloat16),
                                cudaMemcpyDeviceToDevice, e->stream);
                cudaMemcpyAsync(reinterpret_cast<__nv_bfloat16*>(batch.d_kpe[li]) + dst_row * hy::kQkRopeDim,
                                reinterpret_cast<const __nv_bfloat16*>(L.d_kpe_cache) + src_row * hy::kQkRopeDim,
                                static_cast<size_t>(n_toks) * hy::kQkRopeDim * sizeof(__nv_bfloat16),
                                cudaMemcpyDeviceToDevice, e->stream);
            }
        }
        if (h_tokens != nullptr) {
            if (batch.slot_hist[slot].size() > start_pos) {
                batch.slot_hist[slot].resize(start_pos);
            } else if (batch.slot_hist[slot].size() < start_pos) {
                batch.slot_hist[slot].resize(start_pos, hy::kEngramPadId);
            }
            batch.slot_hist[slot].insert(batch.slot_hist[slot].end(), h_tokens, h_tokens + n_toks);
        }
        batch.slot_len[slot] = start_pos + n_toks;
        solo_owner_slot = slot;
        solo_owner_len  = start_pos + n_toks;
        return true;
    }

    bool emit_batch_decode_segment_bf16(
        be_engine* e,
        uint32_t B,
        uint32_t l_beg,
        uint32_t l_end,
        bool do_embed,
        bool flush_post_at_end,
        bool do_tail,
        bool graph_capturing,
        bool* eng_async_inflight,
        bool run_argmax = true)
    {
        namespace hy = bloodengine::spark::hy41;
        const uint32_t D     = hidden_size;
        const uint32_t M_pad = (B + 15u) & ~15u;

        auto run_mx_bf16 = [&](const hy::Hy41DenseWeight& dw, const __nv_bfloat16* x, __nv_bfloat16* y) {
            return hy::launch_hy41_mxfp8_linear_bf16_io<__nv_bfloat16>(x, dw, y, B, mx_ws, e->stream, false);
        };
        auto run_mx_f32 = [&](const hy::Hy41DenseWeight& dw, const __nv_bfloat16* x, float* y) {
            return hy::launch_hy41_mxfp8_linear_bf16_io<float>(x, dw, y, B, mx_ws, e->stream, false);
        };

        if (do_embed) {
            if (e->embed_tokens.kind == MAT_BF16 && !e->embed_tokens.d_signs && e->embed_scale == 1.0f) {
                (void)hy::hy41_launch_pdl(e->stream, dim3(((D >> 3u) + 255u) / 256u, B), dim3(256u), 0u, true,
                    hy::k_hy41_embed_init_4stream_bf16,
                    reinterpret_cast<const __nv_bfloat16*>(e->embed_tokens.d_w), batch.d_ids, d_H, B, D, vocab_size);
            } else {
                embed_lookup(e, batch.d_ids, d_xnorm, B);
                hy::launch_hy41_init_4stream(d_xnorm, d_H, B, D, e->stream);
            }
        }

        __nv_bfloat16* const d_xnorm_b     = reinterpret_cast<__nv_bfloat16*>(d_xnorm);
        __nv_bfloat16* const d_branch_b    = reinterpret_cast<__nv_bfloat16*>(d_branch);
        __nv_bfloat16* const d_q_a_b       = reinterpret_cast<__nv_bfloat16*>(d_q_a);
        __nv_bfloat16* const d_q_pe_b      = reinterpret_cast<__nv_bfloat16*>(d_q_pe);
        __nv_bfloat16* const d_q_b_b       = reinterpret_cast<__nv_bfloat16*>(d_attn_buf0);
        __nv_bfloat16* const d_attn_out_b  = reinterpret_cast<__nv_bfloat16*>(d_attn_buf0);
        __nv_bfloat16* const d_qkvl_b      = reinterpret_cast<__nv_bfloat16*>(d_attn_buf1);
        __nv_bfloat16* const d_q_abs_b     = reinterpret_cast<__nv_bfloat16*>(d_work_a);
        __nv_bfloat16* const d_out_lat_b   = reinterpret_cast<__nv_bfloat16*>(d_work_b);
        __nv_bfloat16* const d_l0_gu_b     = reinterpret_cast<__nv_bfloat16*>(d_work_a);
        __nv_bfloat16* const d_l0_act_b    = reinterpret_cast<__nv_bfloat16*>(d_attn_buf0);
        __nv_bfloat16* const d_lat_in_b    = reinterpret_cast<__nv_bfloat16*>(d_work_a);
        __nv_bfloat16* const d_lat_out_b   = d_lat_in_b + static_cast<size_t>(M_pad) * latent_dim;
        __nv_bfloat16* const d_lat_sh_gu_b = reinterpret_cast<__nv_bfloat16*>(d_work_b);
        __nv_bfloat16* const d_sh_act_b    = reinterpret_cast<__nv_bfloat16*>(d_attn_buf0);
        __nv_bfloat16* const d_eng_norm_b  = reinterpret_cast<__nv_bfloat16*>(d_work_a);
        __nv_bfloat16* const d_eng_val_b   = d_eng_norm_b + static_cast<size_t>(M_pad) * hy::kEngramDim;
        __nv_bfloat16* const d_eng_keys_b  = d_eng_val_b  + static_cast<size_t>(M_pad) * D;
        __nv_bfloat16* const d_eng_vk_b    = reinterpret_cast<__nv_bfloat16*>(d_work_b);

        float* cur_post  = d_post_a;
        float* next_post = d_post_b;
        bool has_pending_post = false;
        const __nv_bfloat16* pending_post_src    = d_branch_b;
        const __nv_bfloat16* pending_post_norm_w = nullptr;
        const bool fuse_post_norm = (tp_ws == 1u) && (D == 3072u);

        auto flush_pending_post_b = [&]() {
            if (!has_pending_post) return;
            if (pending_post_norm_w != nullptr && D == 3072u) {
                (void)hy::hy41_launch_pdl(e->stream, dim3(B), dim3(384u), 0u, true,
                    hy::k_hy41_ihc_post_expand_norm_bf16<false>,
                    d_H, pending_post_src, static_cast<const __nv_bfloat16*>(nullptr), pending_post_norm_w, cur_post, B, rms_eps);
            } else {
                (void)hy::hy41_launch_pdl(e->stream, dim3(((D >> 3u) + 255u) / 256u, B), dim3(256u), 0u, true,
                    hy::k_hy41_ihc_post_expand_bf16, d_H, pending_post_src, cur_post, d_H, B, D);
            }
            has_pending_post    = false;
            pending_post_src    = d_branch_b;
            pending_post_norm_w = nullptr;
        };

        auto run_ihc = [&](bool do_post, const __nv_bfloat16* fn_b, const float* base, const float* scale,
                           const __nv_bfloat16* norm_w_b, float* dst_post) {
            if (do_post) {
                (void)hy::launch_hy41_ihc_super_bf16<true, 8u, __nv_bfloat16>(
                    d_H, pending_post_src, nullptr, pending_post_norm_w, cur_post,
                    fn_b, base, scale, norm_w_b, d_xnorm_b, dst_post, d_ihc_partial, d_ihc_done,
                    nullptr, true, false, B, D, rms_eps, hy::kHcEps, e->stream);
                pending_post_src    = d_branch_b;
                pending_post_norm_w = nullptr;
            } else {
                (void)hy::launch_hy41_ihc_super_bf16<false, 8u, __nv_bfloat16>(
                    d_H, nullptr, nullptr, nullptr, nullptr,
                    fn_b, base, scale, norm_w_b, d_xnorm_b, dst_post, d_ihc_partial, d_ihc_done,
                    nullptr, true, false, B, D, rms_eps, hy::kHcEps, e->stream);
            }
        };

        for (uint32_t li = l_beg; li < l_end; ++li) {
            const Layer& L = layers[li];
            const bool run_eng = (L.engram_slot >= 0) && engram[L.engram_slot].active;
            if (run_eng) {
                flush_pending_post_b();
                const uint32_t eslot = static_cast<uint32_t>(L.engram_slot);
                EngramSlot& ES = engram[eslot];
                if (ES.reader.d_vram != nullptr) {
                    uint32_t* rows_dev = graph_capturing ? d_eng_rows_slot[eslot] : d_eng_rows;
                    if (!graph_capturing) {
                        cudaMemcpyAsync(d_eng_rows, h_eng_rows[eslot].data(),
                                        static_cast<size_t>(B) * hy::kEngramHeads * sizeof(uint32_t),
                                        cudaMemcpyHostToDevice, e->stream);
                    }
                    hy::launch_hy41_engram_vram_gather_norm_bf16(
                        ES.reader.d_vram, rows_dev, ES.d_head_norms, d_eng_norm_b, B, ES.reader.total_rows, e->stream);
                } else {
                    if (!graph_capturing) {
                        const uint8_t eb = eng_cur_buf[eslot];
                        if (eng_async_inflight && eng_async_inflight[eslot]) {
                            engram_pool.wait(eslot);
                            eng_async_inflight[eslot] = false;
                        }
                        cudaMemcpyAsync(d_eng_bf16, h_eng_bf16_pin[eslot][eb],
                                        static_cast<size_t>(B) * hy::kEngramDim * sizeof(__nv_bfloat16),
                                        cudaMemcpyHostToDevice, e->stream);
                        eng_staging_use[eslot][eb].copied(e->stream);
                    }
                    hy::launch_hy41_engram_per_head_norm_bf16(d_eng_bf16, ES.d_head_norms, d_eng_norm_b, B, e->stream);
                }
                run_mx_bf16(ES.vk_dw, d_eng_norm_b, d_eng_vk_b);
                hy::launch_hy41_split_engram_vk_bf16(
                    d_eng_vk_b, ES.d_val_b, ES.d_key_b[0], ES.d_key_b[1], ES.d_key_b[2], ES.d_key_b[3],
                    d_eng_val_b, d_eng_keys_b, B, D, e->stream);
                hy::launch_hy41_engram_gate_add_4stream_bf16(
                    d_eng_val_b, d_eng_keys_b, d_H,
                    ES.d_pre_gamma, ES.d_norm_key, ES.d_norm_query, ES.d_hc_scales,
                    d_eng_mask, d_H, B, D, e->stream);
                run_ihc(false, L.d_hc_attn_fn_bf16, L.d_hc_attn_base, L.d_hc_attn_scale, L.d_in_norm_bf16, cur_post);
            } else {
                if (has_pending_post) {
                    run_ihc(true, L.d_hc_attn_fn_bf16, L.d_hc_attn_base, L.d_hc_attn_scale, L.d_in_norm_bf16, next_post);
                    std::swap(cur_post, next_post);
                    has_pending_post = false;
                } else {
                    run_ihc(false, L.d_hc_attn_fn_bf16, L.d_hc_attn_base, L.d_hc_attn_scale, L.d_in_norm_bf16, cur_post);
                }
            }

            const float* inv_freq = L.is_dsa ? d_inv_freq_dsa : d_inv_freq_swa;
            const uint32_t qkvl_n = L.qkvl_dw.N;
            const __nv_bfloat16* gate_ptr_b = d_qkvl_b + 1600u;

            run_mx_bf16(L.qkvl_dw, d_xnorm_b, d_qkvl_b);
            (void)hy::hy41_launch_pdl(e->stream, dim3(B), dim3(256u), 0u, true,
                hy::k_hy41_split_qkvl_norm_rope_cache_ragged_bf16,
                d_qkvl_b, L.d_q_a_norm, L.d_kv_a_norm, inv_freq, d_q_a_b,
                batch.d_ckv[li], batch.d_ckv_sc[li], batch.d_kpe[li], batch.d_kpe_sc[li],
                batch.d_pos, batch.d_slots, B, qkvl_n, batch.slot_row_cap, batch.slot_row_cap,
                0u, kv_mode, L.rope_theta, rms_eps);
            run_mx_bf16(L.q_b_dw, d_q_a_b, d_q_b_b);
            hy::launch_hy41_mla_q_absorb_fp8_bf16_ragged(
                d_q_b_b, L.d_w_uk_fp8, L.d_w_uk_sc, inv_freq, d_q_abs_b, d_q_pe_b,
                B, L.h_loc, batch.d_pos, L.rope_theta, e->stream);
            (void)hy::launch_hy41_mla_sdpa_sink_ragged_bf16(
                d_q_abs_b, d_q_pe_b,
                batch.d_ckv[li], batch.d_ckv_sc[li], batch.d_kpe[li], batch.d_kpe_sc[li],
                L.d_sinks, batch.d_pos, batch.d_slots, d_out_lat_b,
                B, L.h_loc, batch.slot_row_cap, 0u,
                L.is_dsa ? 0u : hy::kSlidingWindow, kv_mode, e->stream, hy::kMlaScale,
                d_mla_split, (L.h_loc >= 64u) ? 8u : 16u);
            hy::launch_hy41_mla_v_unembed_gate_fp8_bf16(
                d_out_lat_b, L.d_w_uv_fp8, L.d_w_uv_sc, gate_ptr_b, d_attn_out_b,
                B, L.h_loc, qkvl_n, e->stream);
            run_mx_bf16(L.o_proj_dw, d_attn_out_b, d_branch_local_bf16);
            if (fuse_post_norm && L.d_post_proj_norm_bf16 != nullptr) {
                pending_post_src    = d_branch_local_bf16;
                pending_post_norm_w = L.d_post_proj_norm_bf16;
            } else {
                (void)hy::hy41_launch_pdl(e->stream, dim3(B), dim3(256u), 0u, true,
                    hy::k_hy41_rmsnorm_rows_bf16, d_branch_local_bf16, L.d_post_proj_norm_bf16, d_branch_b, B, D, rms_eps);
                pending_post_src    = d_branch_b;
                pending_post_norm_w = nullptr;
            }

            run_ihc(true, L.d_hc_mlp_fn_bf16, L.d_hc_mlp_base, L.d_hc_mlp_scale, L.d_post_attn_norm_bf16, next_post);
            std::swap(cur_post, next_post);

            if (!L.is_moe) {
                run_mx_bf16(L.l0_gu_dw, d_xnorm_b, d_l0_gu_b);
                (void)hy::hy41_launch_pdl(e->stream, dim3((L.dense_inter_loc + 255u) / 256u, B), dim3(256u), 0u, true,
                    hy::k_hy41_swiglu_interleaved_rows_bf16, d_l0_gu_b, d_l0_act_b, B, L.dense_inter_loc);
                run_mx_bf16(L.l0_dn_dw, d_l0_act_b, d_branch_local_bf16);
                if (fuse_post_norm && L.d_post_mlp_norm_bf16 != nullptr) {
                    pending_post_src    = d_branch_local_bf16;
                    pending_post_norm_w = L.d_post_mlp_norm_bf16;
                } else {
                    (void)hy::hy41_launch_pdl(e->stream, dim3(B), dim3(256u), 0u, true,
                        hy::k_hy41_rmsnorm_rows_bf16, d_branch_local_bf16, L.d_post_mlp_norm_bf16, d_branch_b, B, D, rms_eps);
                    pending_post_src    = d_branch_b;
                    pending_post_norm_w = nullptr;
                }
            } else {
                if (!hy::launch_hy41_mxfp8_fused_router_lat_sh_swiglu_bf16(
                        d_xnorm_b, L.router_dw, L.lat_sh_gu_dw, latent_dim, L.sh_inter_loc, B,
                        nvfp4_sc.d_router_lg, d_lat_in_b, d_sh_act_b, e->stream)) {
                    run_mx_f32(L.router_dw,     d_xnorm_b, nvfp4_sc.d_router_lg);
                    run_mx_bf16(L.lat_sh_gu_dw, d_xnorm_b, d_lat_sh_gu_b);
                    (void)hy::hy41_launch_pdl(e->stream, dim3((std::max<uint32_t>(latent_dim, L.sh_inter_loc) + 255u) / 256u, B), dim3(256u), 0u, true,
                        hy::k_hy41_split_lat_sh_swiglu_bf16, d_lat_sh_gu_b, d_lat_in_b, d_sh_act_b, B, latent_dim, L.sh_inter_loc);
                }
                (void)hy::hy41_launch_pdl(e->stream, dim3(B), dim3(256u), 0u, true,
                    hy::k_hy41_moe_router_topk16, nvfp4_sc.d_router_lg, L.d_router_bias, nvfp4_sc.d_route_ids, nvfp4_sc.d_route_w, B, routed_scale);
                if (L.strata_offloaded) {
                    if (!run_nvfp4_strata_moe_bf16(e, L, d_lat_in_b, nvfp4_sc.d_route_ids, nvfp4_sc.d_route_w, d_lat_out_b, B)) {
                        return false;
                    }
                } else if (L.moe_gate.kind == bloodengine::spark::moe3d::MOE3D_NVFP4) {
                    (void)hy::launch_hy41_nvfp4_latent_moe_bf16(
                        d_lat_in_b, nvfp4_sc.d_route_ids, nvfp4_sc.d_route_w,
                        reinterpret_cast<const uint8_t*>(L.moe_gate.d_w), reinterpret_cast<const uint8_t*>(L.moe_gate.d_s), reinterpret_cast<const float*>(L.moe_gate.d_b),
                        reinterpret_cast<const uint8_t*>(L.moe_up.d_w),   reinterpret_cast<const uint8_t*>(L.moe_up.d_s),   reinterpret_cast<const float*>(L.moe_up.d_b),
                        reinterpret_cast<const uint8_t*>(L.moe_down.d_w), reinterpret_cast<const uint8_t*>(L.moe_down.d_s), reinterpret_cast<const float*>(L.moe_down.d_b),
                        d_lat_out_b, nvfp4_sc, B, L.moe_gate.N, clamp_limit, e->stream);
                } else if (L.moe_gate.kind == bloodengine::spark::moe3d::MOE3D_JANGH2) {
                    (void)hy::launch_hy41_jangh2_latent_moe_bf16(
                        d_lat_in_b, nvfp4_sc.d_route_ids, nvfp4_sc.d_route_w,
                        reinterpret_cast<const uint32_t*>(L.moe_gate.d_w), reinterpret_cast<const __half*>(L.moe_gate.d_s),
                        L.moe_gate.row_offset, L.moe_gate.eff_stride_n(),
                        reinterpret_cast<const uint32_t*>(L.moe_up.d_w),   reinterpret_cast<const __half*>(L.moe_up.d_s),
                        L.moe_up.row_offset, L.moe_up.eff_stride_n(),
                        reinterpret_cast<const uint32_t*>(L.moe_down.d_w), reinterpret_cast<const __half*>(L.moe_down.d_s),
                        L.moe_down.bits,
                        d_lat_out_b, nvfp4_sc, jangh2_sc, B, L.moe_gate.N, clamp_limit, e->stream);
                }
                hy::launch_hy41_mxfp8_dual_add_bf16(
                    d_lat_out_b, L.lat_up_dw, d_sh_act_b, L.sh_dn_dw, d_branch_local_bf16, B, mx_ws, e->stream);
                if (fuse_post_norm && L.d_post_mlp_norm_bf16 != nullptr) {
                    pending_post_src    = d_branch_local_bf16;
                    pending_post_norm_w = L.d_post_mlp_norm_bf16;
                } else {
                    (void)hy::hy41_launch_pdl(e->stream, dim3(B), dim3(256u), 0u, true,
                        hy::k_hy41_rmsnorm_rows_bf16, d_branch_local_bf16, L.d_post_mlp_norm_bf16, d_branch_b, B, D, rms_eps);
                    pending_post_src    = d_branch_b;
                    pending_post_norm_w = nullptr;
                }
            }
            has_pending_post = true;
        }

        if (flush_post_at_end && has_pending_post) {
            flush_pending_post_b();
        }
        if (do_tail) {
            float* const tail_dst = run_argmax ? e->d_x : e->d_norm;
            (void)hy::launch_hy41_ihc_super_bf16<true, 4u, float>(
                d_H, pending_post_src, nullptr, pending_post_norm_w, cur_post,
                d_hc_head_fn_bf16, d_hc_head_base, d_hc_head_scale, d_final_norm_bf16,
                tail_dst, nullptr, d_ihc_partial, d_ihc_done, nullptr, true, false,
                B, D, rms_eps, hy::kHcEps, e->stream);
            if (run_argmax) run_lm_head_argmax(e, e->d_x, B);
        }
        return true;
    }

    /* Engine-integrated Multi-Slot Ragged-KV Batched Decode (`B = 1..16`, writes post-final-norm
     * hidden states into `e->d_norm [B, D]` so callers can run batched argmax OR GPU sampling!). */
    bool forward_batched_decode_slots(
        be_engine* e,
        const uint32_t* slot_ids,
        const uint32_t* seq_lens,
        const int32_t* d_toks,
        const int32_t* h_toks,
        uint32_t B,
        bool compute_final_norm)
    {
        namespace hy = bloodengine::spark::hy41;
        if (!e || !supports_multi_slot() || !seq_lens || B == 0u || B > BatchState::kMaxSlots) return false;
        uint32_t max_slot = 0u;
        uint32_t max_pos  = 0u;
        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t sid = slot_ids ? slot_ids[b] : b;
            if (sid >= BatchState::kMaxSlots) return false;
            if (sid > max_slot) max_slot = sid;
            if (seq_lens[b] > max_pos) max_pos = seq_lens[b];
        }
        const uint32_t need_slots = std::min<uint32_t>(
            std::max<uint32_t>(e->opts.max_batch_size, max_slot + 1u), BatchState::kMaxSlots);
        const uint32_t need_seq = std::min<uint32_t>(
            std::max<uint32_t>(max_seq, max_pos + 16u), hy::kIdxTopK);
        if (max_pos >= need_seq) return false;
        if (!ensure_batch_slots(need_slots, need_seq)) return false;
        if (!ensure_scratch(B)) return false;

        if (h_toks == nullptr) return false;
        const int32_t* toks_host = h_toks;
        (void)d_toks;
        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t sid = slot_ids ? slot_ids[b] : b;
            if (sid >= batch.slot_cap || seq_lens[b] >= batch.slot_row_cap) return false;
            batch.h_ids_pin[b]   = toks_host[b];
            batch.h_pos_pin[b]   = static_cast<int32_t>(seq_lens[b]);
            batch.h_slots_pin[b] = static_cast<int32_t>(sid);
        }

        bool eng_async_inflight[4] = {false, false, false, false};
        struct EngGuardF {
            hy::Hy41EngramAsyncPool* pool;
            bool* inflight;
            ~EngGuardF() { for (uint32_t s = 0u; s < 4u; ++s) if (inflight[s]) { pool->wait(s); inflight[s] = false; } }
        } eng_guard{&engram_pool, eng_async_inflight};

        uint8_t ssd_engram_mask = 0u;
        if (any_engram_active) {
            drain_presub_engram();
            ensure_engram_scratch(B);
            const uint8_t* row_image_mask = build_row_image_mask(toks_host, B);
            auto compress_id = [&](int32_t tok) -> int64_t {
                if (!engram_lookup.empty() && tok >= 0 && static_cast<uint32_t>(tok) < engram_lookup.size()) {
                    return static_cast<int64_t>(engram_lookup[static_cast<size_t>(tok)]);
                }
                if (!engram_lookup.empty() && static_cast<uint32_t>(hy::kEngramPadId) < engram_lookup.size()) {
                    return static_cast<int64_t>(engram_lookup[static_cast<size_t>(hy::kEngramPadId)]);
                }
                return static_cast<int64_t>(tok);
            };
            bool mask_written = false;
            for (uint32_t s = 0u; s < hy::kNumEngramLayers; ++s) {
                if (!engram[s].active) continue;
                uint32_t* rows_dst = h_eng_rows_pin[s] ? h_eng_rows_pin[s] : h_eng_rows[s].data();
                uint8_t*  mask_dst = h_eng_mask_pin    ? h_eng_mask_pin    : h_eng_mask.data();
                for (uint32_t b = 0u; b < B; ++b) {
                    const uint32_t sid = static_cast<uint32_t>(batch.h_slots_pin[b]);
                    const uint32_t cur_len = seq_lens[b];
                    if (batch.slot_hist[sid].size() > cur_len) batch.slot_hist[sid].resize(cur_len);
                    else if (batch.slot_hist[sid].size() < cur_len) batch.slot_hist[sid].resize(cur_len, hy::kEngramPadId);
                    const int32_t t_m2 = (cur_len >= 2u) ? batch.slot_hist[sid][cur_len - 2u] : hy::kEngramPadId;
                    const int32_t t_m1 = (cur_len >= 1u) ? batch.slot_hist[sid][cur_len - 1u] : hy::kEngramPadId;
                    const Hy41EngramTail tail_b{{compress_id(t_m2), compress_id(t_m1)}};
                    const uint8_t img_b = (row_image_mask != nullptr) ? row_image_mask[b] : 0u;
                    hy::hy41_engram_compute_rows(
                        static_cast<int>(s), &toks_host[b], 1u,
                        engram_lookup.empty() ? nullptr : engram_lookup.data(),
                        static_cast<uint32_t>(engram_lookup.size()),
                        engram[s].primes, tail_b,
                        rows_dst + static_cast<size_t>(b) * hy::kEngramHeads,
                        mask_written ? nullptr : (mask_dst + b), nullptr, nullptr,
                        (row_image_mask != nullptr) ? &img_b : nullptr);
                }
                if (rows_dst == h_eng_rows_pin[s]) {
                    std::memcpy(h_eng_rows[s].data(), rows_dst, static_cast<size_t>(B) * hy::kEngramHeads * sizeof(uint32_t));
                }
                mask_written = true;
                if (engram[s].reader.d_vram != nullptr) {
                    cudaMemcpyAsync(d_eng_rows_slot[s], rows_dst,
                                    static_cast<size_t>(B) * hy::kEngramHeads * sizeof(uint32_t),
                                    cudaMemcpyHostToDevice, e->stream);
                } else {
                    ssd_engram_mask |= static_cast<uint8_t>(1u << s);
                    const uint8_t eb = static_cast<uint8_t>(eng_cur_buf[s] ^ 1u);
                    eng_staging_use[s][eb].wait();
                    eng_cur_buf[s] = eb;
                    engram_pool.submit(s, &engram[s].reader, rows_dst,
                                       static_cast<size_t>(B) * hy::kEngramHeads, h_eng_bf16_pin[s][eb]);
                    eng_async_inflight[s] = true;
                }
            }
            if (mask_written) {
                const uint8_t* mask_src = h_eng_mask_pin ? h_eng_mask_pin : h_eng_mask.data();
                cudaMemcpyAsync(d_eng_mask, mask_src, static_cast<size_t>(B), cudaMemcpyHostToDevice, e->stream);
            }
        }

        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t sid = static_cast<uint32_t>(batch.h_slots_pin[b]);
            const uint32_t cur_len = seq_lens[b];
            if (batch.slot_hist[sid].size() > cur_len) batch.slot_hist[sid].resize(cur_len);
            else if (batch.slot_hist[sid].size() < cur_len) batch.slot_hist[sid].resize(cur_len, hy::kEngramPadId);
            batch.slot_hist[sid].push_back(toks_host[b]);
            batch.slot_len[sid] = cur_len + 1u;
        }

        cudaMemcpyAsync(batch.d_ids,   batch.h_ids_pin,   static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
        cudaMemcpyAsync(batch.d_pos,   batch.h_pos_pin,   static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
        cudaMemcpyAsync(batch.d_slots, batch.h_slots_pin, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);

        for (const auto& L : layers) {
            if (L.is_moe && (L.moe_gate.kind == bloodengine::spark::moe3d::MOE3D_NVFP4 ||
                             L.moe_gate.kind == bloodengine::spark::moe3d::MOE3D_JANGH2)) {
                nvfp4_sc.ensure(16u, L.moe_gate.N);
                if (L.moe_gate.kind == bloodengine::spark::moe3d::MOE3D_JANGH2) jangh2_sc.ensure(16u, L.moe_gate.N);
                break;
            }
        }

        const bool want_graph = use_hy41_graphs && !strata_enabled && (e->opts.use_cuda_graph != 0) &&
                                compute_final_norm &&
                                (num_layers == hy::kNumLayers || ssd_engram_mask == 0u);
        bool ran_graph = false;
        if (want_graph) {
            const uint32_t gkey = (B << 9u) | (static_cast<uint32_t>(ssd_engram_mask) << 2u) | 0u; /* run_argmax = false */
            auto it = batch.graphs.find(gkey);
            if (it == batch.graphs.end()) {
                TargetGraphBundle bundle{};
                uint32_t seg_bounds[6]{};
                uint32_t nsegs = 0u;
                seg_bounds[0] = 0u;
                for (uint32_t s = 0u; s < hy::kNumEngramLayers; ++s) {
                    if ((ssd_engram_mask & (1u << s)) != 0u) {
                        bundle.split_slots[nsegs] = static_cast<int32_t>(s);
                        seg_bounds[++nsegs] = hy::kEngramLayerIds[s];
                    }
                }
                seg_bounds[++nsegs] = num_layers;
                bool ok_all = true;
                for (uint32_t seg = 0u; seg < nsegs; ++seg) {
                    const uint32_t lb = seg_bounds[seg];
                    const uint32_t le = seg_bounds[seg + 1u];
                    const bool is_first = (seg == 0u);
                    const bool is_last  = (seg + 1u == nsegs);
                    cudaGraph_t gr = nullptr;
                    if (cudaStreamBeginCapture(e->stream, cudaStreamCaptureModeRelaxed) != cudaSuccess) { ok_all = false; break; }
                    const bool em_ok = emit_batch_decode_segment_bf16(
                        e, B, lb, le, is_first, !is_last, is_last, true, nullptr, /*run_argmax=*/false);
                    cudaError_t end_st = cudaStreamEndCapture(e->stream, &gr);
                    if (!em_ok || end_st != cudaSuccess || !gr) { if (gr) cudaGraphDestroy(gr); ok_all = false; break; }
                    cudaError_t inst_st = cudaGraphInstantiate(&bundle.execs[seg], gr, nullptr, nullptr, 0);
                    cudaGraphDestroy(gr);
                    if (inst_st != cudaSuccess || !bundle.execs[seg]) { ok_all = false; break; }
                    bundle.num_segs = seg + 1u;
                }
                if (ok_all) {
                    it = batch.graphs.emplace(gkey, bundle).first;
                } else {
                    for (uint32_t s = 0u; s < bundle.num_segs; ++s) if (bundle.execs[s]) cudaGraphExecDestroy(bundle.execs[s]);
                }
            }
            if (it != batch.graphs.end()) {
                const TargetGraphBundle& BG = it->second;
                cudaGraphLaunch(BG.execs[0], e->stream);
                for (uint32_t seg = 1u; seg < BG.num_segs; ++seg) {
                    const int32_t s = BG.split_slots[seg - 1u];
                    if (s >= 0 && s < 4) {
                        const uint32_t us = static_cast<uint32_t>(s);
                        const uint8_t  eb = eng_cur_buf[us];
                        if (eng_async_inflight[us]) { engram_pool.wait(us); eng_async_inflight[us] = false; }
                        cudaMemcpyAsync(d_eng_bf16, h_eng_bf16_pin[us][eb],
                                        static_cast<size_t>(B) * hy::kEngramDim * sizeof(__nv_bfloat16),
                                        cudaMemcpyHostToDevice, e->stream);
                        eng_staging_use[us][eb].copied(e->stream);
                    }
                    cudaGraphLaunch(BG.execs[seg], e->stream);
                }
                ran_graph = true;
            }
        }
        if (!ran_graph) {
            if (!emit_batch_decode_segment_bf16(
                    e, B, 0u, num_layers, true, !compute_final_norm, compute_final_norm,
                    false, eng_async_inflight, /*run_argmax=*/false)) {
                return false;
            }
        }
        /* Batched decode wrote directly into per-slot batch.d_ckv — mark solo stale so any later solo op rebinds! */
        solo_owner_slot = UINT32_MAX;
        solo_owner_len  = 0u;
        return true;
    }

    bool batch_decode_step(
        be_engine* e,
        uint32_t B,
        const int32_t* h_slots,
        const int32_t* h_toks,
        int32_t* h_out_toks)
    {
        namespace hy = bloodengine::spark::hy41;
        if (!e || !use_bf16_act || tp_ws != 1u || B == 0u || B > BatchState::kMaxSlots || B > batch.slot_cap) return false;
        if (!ensure_scratch(B)) return false;

        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t sid = h_slots ? static_cast<uint32_t>(h_slots[b]) : b;
            if (sid >= batch.slot_cap || batch.slot_len[sid] >= batch.slot_row_cap) return false;
            batch.h_ids_pin[b]   = h_toks[b];
            batch.h_pos_pin[b]   = static_cast<int32_t>(batch.slot_len[sid]);
            batch.h_slots_pin[b] = static_cast<int32_t>(sid);
        }

        /* Prepare exact per-slot Engram rows (0-ULP bit-identical to solo M=1!) */
        bool eng_async_inflight[4] = {false, false, false, false};
        struct EngGuardB {
            hy::Hy41EngramAsyncPool* pool;
            bool* inflight;
            ~EngGuardB() { for (uint32_t s = 0u; s < 4u; ++s) if (inflight[s]) { pool->wait(s); inflight[s] = false; } }
        } eng_guard{&engram_pool, eng_async_inflight};

        uint8_t ssd_engram_mask = 0u;
        if (any_engram_active) {
            drain_presub_engram();
            ensure_engram_scratch(B);
            const uint8_t* row_image_mask = build_row_image_mask(h_toks, B);
            auto compress_id = [&](int32_t tok) -> int64_t {
                if (!engram_lookup.empty() && tok >= 0 && static_cast<uint32_t>(tok) < engram_lookup.size()) {
                    return static_cast<int64_t>(engram_lookup[static_cast<size_t>(tok)]);
                }
                if (!engram_lookup.empty() && static_cast<uint32_t>(hy::kEngramPadId) < engram_lookup.size()) {
                    return static_cast<int64_t>(engram_lookup[static_cast<size_t>(hy::kEngramPadId)]);
                }
                return static_cast<int64_t>(tok);
            };
            bool mask_written = false;
            for (uint32_t s = 0u; s < hy::kNumEngramLayers; ++s) {
                if (!engram[s].active) continue;
                uint32_t* rows_dst = h_eng_rows_pin[s] ? h_eng_rows_pin[s] : h_eng_rows[s].data();
                uint8_t*  mask_dst = h_eng_mask_pin    ? h_eng_mask_pin    : h_eng_mask.data();
                for (uint32_t b = 0u; b < B; ++b) {
                    const uint32_t sid = static_cast<uint32_t>(batch.h_slots_pin[b]);
                    const uint32_t cur_len = batch.slot_len[sid];
                    const int32_t t_m2 = (cur_len >= 2u) ? batch.slot_hist[sid][cur_len - 2u] : hy::kEngramPadId;
                    const int32_t t_m1 = (cur_len >= 1u) ? batch.slot_hist[sid][cur_len - 1u] : hy::kEngramPadId;
                    const Hy41EngramTail tail_b{{compress_id(t_m2), compress_id(t_m1)}};
                    const uint8_t img_b = (row_image_mask != nullptr) ? row_image_mask[b] : 0u;
                    hy::hy41_engram_compute_rows(
                        static_cast<int>(s), &h_toks[b], 1u,
                        engram_lookup.empty() ? nullptr : engram_lookup.data(),
                        static_cast<uint32_t>(engram_lookup.size()),
                        engram[s].primes, tail_b,
                        rows_dst + static_cast<size_t>(b) * hy::kEngramHeads,
                        mask_written ? nullptr : (mask_dst + b), nullptr, nullptr,
                        (row_image_mask != nullptr) ? &img_b : nullptr);
                }
                if (rows_dst == h_eng_rows_pin[s]) {
                    std::memcpy(h_eng_rows[s].data(), rows_dst, static_cast<size_t>(B) * hy::kEngramHeads * sizeof(uint32_t));
                }
                mask_written = true;
                if (engram[s].reader.d_vram != nullptr) {
                    cudaMemcpyAsync(d_eng_rows_slot[s], rows_dst,
                                    static_cast<size_t>(B) * hy::kEngramHeads * sizeof(uint32_t),
                                    cudaMemcpyHostToDevice, e->stream);
                } else {
                    ssd_engram_mask |= static_cast<uint8_t>(1u << s);
                    const uint8_t eb = static_cast<uint8_t>(eng_cur_buf[s] ^ 1u);
                    eng_staging_use[s][eb].wait();
                    eng_cur_buf[s] = eb;
                    engram_pool.submit(s, &engram[s].reader, rows_dst,
                                       static_cast<size_t>(B) * hy::kEngramHeads, h_eng_bf16_pin[s][eb]);
                    eng_async_inflight[s] = true;
                }
            }
            if (mask_written) {
                const uint8_t* mask_src = h_eng_mask_pin ? h_eng_mask_pin : h_eng_mask.data();
                cudaMemcpyAsync(d_eng_mask, mask_src, static_cast<size_t>(B), cudaMemcpyHostToDevice, e->stream);
            }
        }

        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t sid = static_cast<uint32_t>(batch.h_slots_pin[b]);
            batch.slot_hist[sid].push_back(h_toks[b]);
            batch.slot_len[sid]++;
        }

        cudaMemcpyAsync(batch.d_ids,   batch.h_ids_pin,   static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
        cudaMemcpyAsync(batch.d_pos,   batch.h_pos_pin,   static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
        cudaMemcpyAsync(batch.d_slots, batch.h_slots_pin, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);

        for (const auto& L : layers) {
            if (L.is_moe && (L.moe_gate.kind == bloodengine::spark::moe3d::MOE3D_NVFP4 ||
                             L.moe_gate.kind == bloodengine::spark::moe3d::MOE3D_JANGH2)) {
                nvfp4_sc.ensure(16u, L.moe_gate.N);
                if (L.moe_gate.kind == bloodengine::spark::moe3d::MOE3D_JANGH2) jangh2_sc.ensure(16u, L.moe_gate.N);
                break;
            }
        }

        const bool want_graph = use_hy41_graphs && (e->opts.use_cuda_graph != 0) &&
                                (num_layers == hy::kNumLayers || ssd_engram_mask == 0u);
        bool ran_graph = false;
        if (want_graph) {
            const uint32_t gkey = (B << 9u) | (static_cast<uint32_t>(ssd_engram_mask) << 2u) | 2u |
                                  ((e->cert_head_ready && !e->need_all_logits) ? 1u : 0u);
            auto it = batch.graphs.find(gkey);
            if (it == batch.graphs.end()) {
                TargetGraphBundle bundle{};
                uint32_t seg_bounds[6]{};
                uint32_t nsegs = 0u;
                seg_bounds[0] = 0u;
                for (uint32_t s = 0u; s < hy::kNumEngramLayers; ++s) {
                    if ((ssd_engram_mask & (1u << s)) != 0u) {
                        bundle.split_slots[nsegs] = static_cast<int32_t>(s);
                        seg_bounds[++nsegs] = hy::kEngramLayerIds[s];
                    }
                }
                seg_bounds[++nsegs] = num_layers;
                bool ok_all = true;
                for (uint32_t seg = 0u; seg < nsegs; ++seg) {
                    const uint32_t lb = seg_bounds[seg];
                    const uint32_t le = seg_bounds[seg + 1u];
                    const bool is_first = (seg == 0u);
                    const bool is_last  = (seg + 1u == nsegs);
                    cudaGraph_t gr = nullptr;
                    if (cudaStreamBeginCapture(e->stream, cudaStreamCaptureModeRelaxed) != cudaSuccess) { ok_all = false; break; }
                    const bool em_ok = emit_batch_decode_segment_bf16(e, B, lb, le, is_first, !is_last, is_last, true, nullptr);
                    cudaError_t end_st = cudaStreamEndCapture(e->stream, &gr);
                    if (!em_ok || end_st != cudaSuccess || !gr) { if (gr) cudaGraphDestroy(gr); ok_all = false; break; }
                    cudaError_t inst_st = cudaGraphInstantiate(&bundle.execs[seg], gr, nullptr, nullptr, 0);
                    cudaGraphDestroy(gr);
                    if (inst_st != cudaSuccess || !bundle.execs[seg]) { ok_all = false; break; }
                    bundle.num_segs = seg + 1u;
                }
                if (ok_all) {
                    it = batch.graphs.emplace(gkey, bundle).first;
                } else {
                    for (uint32_t s = 0u; s < bundle.num_segs; ++s) if (bundle.execs[s]) cudaGraphExecDestroy(bundle.execs[s]);
                }
            }
            if (it != batch.graphs.end()) {
                const TargetGraphBundle& BG = it->second;
                cudaGraphLaunch(BG.execs[0], e->stream);
                for (uint32_t seg = 1u; seg < BG.num_segs; ++seg) {
                    const int32_t s = BG.split_slots[seg - 1u];
                    if (s >= 0 && s < 4) {
                        const uint32_t us = static_cast<uint32_t>(s);
                        const uint8_t  eb = eng_cur_buf[us];
                        if (eng_async_inflight[us]) { engram_pool.wait(us); eng_async_inflight[us] = false; }
                        cudaMemcpyAsync(d_eng_bf16, h_eng_bf16_pin[us][eb],
                                        static_cast<size_t>(B) * hy::kEngramDim * sizeof(__nv_bfloat16),
                                        cudaMemcpyHostToDevice, e->stream);
                        eng_staging_use[us][eb].copied(e->stream);
                    }
                    cudaGraphLaunch(BG.execs[seg], e->stream);
                }
                ran_graph = true;
            }
        }
        if (!ran_graph) {
            if (!emit_batch_decode_segment_bf16(e, B, 0u, num_layers, true, false, true, false, eng_async_inflight)) return false;
        }
        cudaMemcpyAsync(batch.h_out_pin, e->d_argmax, static_cast<size_t>(B) * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, e->stream);
        cudaStreamSynchronize(e->stream);
        for (uint32_t b = 0u; b < B; ++b) h_out_toks[b] = batch.h_out_pin[b];
        return true;
    }

    void free_gpu() {
        drain_presub_engram();
        free_batch_slots();
        invalidate_graphs();
        engram_pool.shutdown();
        auto freep  = [&](auto*& p) {
            hy41_detach_pool_ptr(p);
            if (p) { cudaFree(p); p = nullptr; }
        };
        auto freehp = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
        free_dp_prefill_weights();
        free_dp_prefill_scratch();
        freep(d_inv_freq_dsa); freep(d_inv_freq_swa);
        freep(d_hc_head_fn); freep(d_hc_head_fn_bf16); freep(d_hc_head_base); freep(d_hc_head_scale);
        freep(d_final_norm_bf16);

        for (auto& L : layers) {
            freep(L.d_hc_attn_fn); freep(L.d_hc_attn_fn_bf16); freep(L.d_hc_attn_base); freep(L.d_hc_attn_scale); freep(L.d_in_norm); freep(L.d_in_norm_bf16);
            freep(L.d_hc_mlp_fn);  freep(L.d_hc_mlp_fn_bf16);  freep(L.d_hc_mlp_base);  freep(L.d_hc_mlp_scale);  freep(L.d_post_attn_norm); freep(L.d_post_attn_norm_bf16);
            hy41_detach_pool_mat(L.q_a_proj); L.q_a_proj.free_gpu(); freep(L.d_q_a_norm);
            hy41_detach_pool_mat(L.q_b_proj); L.q_b_proj.free_gpu();
            hy41_detach_pool_mat(L.kv_a_proj); L.kv_a_proj.free_gpu(); freep(L.d_kv_a_norm);
            freep(L.d_w_uk_bf16); freep(L.d_w_uv_bf16);
            freep(L.d_w_uk_fp8);  freep(L.d_w_uk_sc);
            freep(L.d_w_uv_fp8);  freep(L.d_w_uv_sc);
            hy41_detach_pool_mat(L.linear_gate); L.linear_gate.free_gpu(); freep(L.d_sinks);
            hy41_detach_pool_mat(L.o_proj); L.o_proj.free_gpu(); freep(L.d_post_proj_norm); freep(L.d_post_proj_norm_bf16);
            hy41_detach_pool_dw(L.qkvl_dw); L.qkvl_dw.free_gpu();
            hy41_detach_pool_dw(L.q_b_dw); L.q_b_dw.free_gpu();
            hy41_detach_pool_dw(L.o_proj_dw); L.o_proj_dw.free_gpu();
            hy41_detach_pool_dw(L.ix_q_dw); L.ix_q_dw.free_gpu();
            hy41_detach_pool_dw(L.ix_tok_k_dw); L.ix_tok_k_dw.free_gpu();
            hy41_detach_pool_dw(L.l0_gu_dw); L.l0_gu_dw.free_gpu();
            hy41_detach_pool_dw(L.l0_dn_dw); L.l0_dn_dw.free_gpu();
            hy41_detach_pool_dw(L.router_dw); L.router_dw.free_gpu();
            hy41_detach_pool_dw(L.lat_sh_gu_dw); L.lat_sh_gu_dw.free_gpu();
            hy41_detach_pool_dw(L.lat_dn_dw); L.lat_dn_dw.free_gpu();
            hy41_detach_pool_dw(L.lat_up_dw); L.lat_up_dw.free_gpu();
            hy41_detach_pool_dw(L.sh_dn_dw); L.sh_dn_dw.free_gpu();
            hy41_detach_pool_dw(L.w_uk_t_dw); L.w_uk_t_dw.free_gpu();
            hy41_detach_pool_dw(L.w_uv_unabs_dw); L.w_uv_unabs_dw.free_gpu();
            freep(L.d_ckv_cache); freep(L.d_ckv_scale); freep(L.d_kpe_cache); freep(L.d_kpe_scale);
            hy41_detach_pool_mat(L.ix_q_proj); L.ix_q_proj.free_gpu();
            hy41_detach_pool_mat(L.ix_w_proj); L.ix_w_proj.free_gpu();
            hy41_detach_pool_mat(L.ix_tok_k_proj); L.ix_tok_k_proj.free_gpu();
            freep(L.d_ix_tok_k_norm); freep(L.d_ix_w_kv); freep(L.d_ix_w_kg);
            freep(L.d_ix_key_norm); freep(L.d_ix_intra_ape);
            freep(L.d_k_tok_cache); freep(L.d_k_grp_cache);
            hy41_detach_pool_mat(L.gate_proj); L.gate_proj.free_gpu();
            hy41_detach_pool_mat(L.up_proj);   L.up_proj.free_gpu();
            hy41_detach_pool_mat(L.down_proj); L.down_proj.free_gpu();
            hy41_detach_pool_mat(L.moe_router); L.moe_router.free_gpu(); freep(L.d_router_bias);
            hy41_detach_pool_mat(L.lat_down_proj); L.lat_down_proj.free_gpu();
            hy41_detach_pool_mat(L.lat_up_proj);   L.lat_up_proj.free_gpu();
            hy41_detach_pool_moe3d(L.moe_gate); L.moe_gate.free_gpu();
            if (L.moe_shared_gu) {
                L.moe_up = Moe3DProj{};
            } else {
                hy41_detach_pool_moe3d(L.moe_up); L.moe_up.free_gpu();
            }
            hy41_detach_pool_moe3d(L.moe_down); L.moe_down.free_gpu();
            freep(L.d_moe_down_exp_max);
            freep(L.d_moe_gate_amax);
            freep(L.d_moe_up_amax);
            freep(L.d_moe_down_amax);
            hy41_detach_pool_mat(L.sh_gate); L.sh_gate.free_gpu();
            hy41_detach_pool_mat(L.sh_up);   L.sh_up.free_gpu();
            hy41_detach_pool_mat(L.sh_down); L.sh_down.free_gpu();
            freep(L.d_post_mlp_norm); freep(L.d_post_mlp_norm_bf16);
        }
        layers.clear();
        dsa_layer_ids.clear();

        for (uint32_t s = 0u; s < 4u; ++s) {
            EngramSlot& ES = engram[s];
            ES.reader.close();
            freep(ES.d_head_norms);
            ES.value_proj.free_gpu();
            for (uint32_t ci = 0u; ci < 4u; ++ci) ES.key_projs[ci].free_gpu();
            ES.vk_dw.free_gpu();
            ES.vk_shard_dw.free_gpu();
            freep(ES.d_val_b);
            for (uint32_t ci = 0u; ci < 4u; ++ci) freep(ES.d_key_b[ci]);
            freep(ES.d_norm_key); freep(ES.d_norm_query);
            freep(ES.d_pre_gamma); freep(ES.d_hc_scales);
            ES.active = false;
        }
        any_engram_active = false;
        engram_lookup.clear();
        eng_tok_history.clear();

        free_dfly();

        freep(d_last_h_post_norm); freep(d_verify_h_post_norm);
        freep(d_H); freep(d_post_a); freep(d_post_b); freep(d_ihc_partial); freep(d_ihc_done);
        freep(d_xnorm); freep(d_branch); freep(d_branch_local_bf16);
        freep(d_q_a); freep(d_kv_a); freep(d_q_pe);
        freep(d_attn_buf0); freep(d_attn_buf1); freep(d_work_a); freep(d_work_b);
        freep(d_ktok_tmp); freep(d_mla_split);
        freep(d_dcp_q_pad); freep(d_dcp_q_all); freep(d_dcp_pkt_loc); freep(d_dcp_pkt_all); freep(d_dcp_ktok_tmp);
        dcp_m_cap = 0u; dcp_ktok_cap = 0u; dcp_size = 1u; dcp_rank = 0u; dcp_dsa_h_max = 0u;
        freep(d_mla_fp8_kv); freep(d_mla_fp8_sc);
        freep(d_dsa_w_bf16); freep(d_dsa_tc_tmp);
        mla_fp8_cap = 0u;
        scratch_m_cap = 0u;

        mx_ws.free_gpu();
        nvfp4_sc.free_gpu();
        jangh2_sc.free_gpu();
        if (strata_enabled) {
            strata_pool.close();
            strata_enabled = false;
            strata_num_layers = 0u;
            strata_prefill_hist.clear();
            strata_prefill_dirty = false;
        }
        freehp(h_strata_route_ids);
        h_strata_route_cap = 0u;
        strata_eids_tmp.clear();
        freep(d_swa_ckv_f32); freep(d_swa_ckv_bf16); freep(d_swa_kpe_bf16); freep(d_swa_q_bf16);
        freep(d_swa_knope_bf16); freep(d_swa_v_bf16);
        swa_unabs_m_cap = swa_unabs_kv_cap = 0u;

        freehp(h_meta_pin);      freep(d_meta);
        freehp(h_dfly_meta_pin); freep(d_dfly_meta);
        freehp(h_graph_ids_pin); freep(d_graph_ids);
        freehp(h_dfly_ids_pin);
        freehp(h_eng_mask_pin);
        for (uint32_t s = 0u; s < 4u; ++s) {
            freehp(h_eng_rows_pin[s]);
            freep(d_eng_rows_slot[s]);
            freep(d_eng_slot_bf16[s]);
            eng_owner[s] = -1;
            eng_slot_ram[s] = false;
        }
        use_bf16_act = false;
        loaded = false;
        cert_head_checked = false;
        h_row_image_mask.clear();
        freehp(h_rb_descs_pin); freep(d_rb_descs);

        freep(d_q_ix); freep(d_w_ix); freep(d_topk_toks); freep(d_dsa_scores);
        dsa_m_cap = 0u; dsa_score_stride = 0u;

        freep(d_eng_rows); freep(d_eng_mask); freep(d_eng_bf16);
        eng_m_cap = 0u;
        for (uint32_t s = 0u; s < 4u; ++s) {
            h_eng_rows[s].clear();
            for (uint32_t b = 0u; b < 2u; ++b) {
                eng_staging_use[s][b].free();
                if (h_eng_bf16_pin[s][b]) { cudaFreeHost(h_eng_bf16_pin[s][b]); h_eng_bf16_pin[s][b] = nullptr; }
            }
            eng_cur_buf[s] = 0u;
        }
        h_eng_mask.clear(); h_ids_fallback.clear();

        frontier_free_moe3d_scratch(moe_sc);
        affine_fp8_sc.free_gpu();
        exl3_pf_sc.free_gpu();
        freep(d_exl3_xrot); freep(d_exl3_act); freep(d_exl3_yh);
        freep(d_exl3_exp_x); freep(d_exl3_exp_g); freep(d_exl3_exp_u); freep(d_exl3_exp_y);
        freep(d_exl3_exp_tok); freep(d_exl3_exp_wt);
        cap_exl3_xrot = cap_exl3_act = cap_exl3_yh = cap_exl3_exp_m = 0u;
        freep(d_roce_rs_tmp); freep(d_roce_ag_tmp); cap_roce_tmp = 0u;
        freep(d_moe3d_det_slots); freep(d_moe3d_tok_slots); freep(d_moe3d_tok_cnt);
        cap_moe3d_det_slots = 0u; cap_moe3d_det_m = 0u;
        cap_rg = cap_ru = cap_act = cap_ar = cap_ut = cap_ids = 0u;
        last_fwd_start_pos = 0u; last_fwd_M = 0u; last_h_pos = UINT32_MAX; last_seq_len = 0u;
        weight_pool.free_all();
        pool_ptrs.clear();
    }
};

/* Wave 26B Pass 2C C-ABI Live Batched Decode Benchmark & 0-ULP Parity Entry Point (`B = 1..16`, ragged KV!) */
extern "C" __attribute__((visibility("default"))) int32_t be_hy41_bench_batch_slots(
    be_engine*     e,
    uint32_t       B,
    const int32_t* flat_prompts,
    const int32_t* prompt_lens,
    uint32_t       warmup_steps,
    uint32_t       timed_steps,
    uint32_t       max_slot_seq,
    int32_t*       out_tokens,
    double*        out_elapsed_ms)
{
    if (!e || e->frontier_kind != 2u || !e->hy41_rt || B == 0u || B > 16u || !flat_prompts || !prompt_lens) {
        return -1;
    }
    Hy41Runtime* rt = e->hy41_rt;
    const uint32_t tot_steps = warmup_steps + timed_steps;
    uint32_t max_p = 0u;
    for (uint32_t b = 0u; b < B; ++b) max_p = std::max<uint32_t>(max_p, static_cast<uint32_t>(prompt_lens[b]));
    const uint32_t need_seq = std::max<uint32_t>(max_slot_seq, max_p + tot_steps + 4u);
    if (!rt->ensure_batch_slots(B, need_seq)) return -2;

    int32_t cur_toks[16]{};
    int32_t next_toks[16]{};
    int32_t slots[16]{};
    size_t off = 0ULL;
    for (uint32_t b = 0u; b < B; ++b) {
        slots[b] = static_cast<int32_t>(b);
        const uint32_t plen = static_cast<uint32_t>(prompt_lens[b]);
        if (plen == 0u) return -3;
        if (!rt->batch_prefill_slot(e, b, flat_prompts + off, plen, &cur_toks[b])) return -4;
        off += plen;
        if (out_tokens && tot_steps > 0u) out_tokens[static_cast<size_t>(b) * (tot_steps + 1u) + 0u] = cur_toks[b];
    }

    for (uint32_t st = 0u; st < warmup_steps; ++st) {
        if (!rt->batch_decode_step(e, B, slots, cur_toks, next_toks)) return -5;
        for (uint32_t b = 0u; b < B; ++b) {
            cur_toks[b] = next_toks[b];
            if (out_tokens) out_tokens[static_cast<size_t>(b) * (tot_steps + 1u) + (st + 1u)] = cur_toks[b];
        }
    }

    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t st = 0u; st < timed_steps; ++st) {
        if (!rt->batch_decode_step(e, B, slots, cur_toks, next_toks)) return -6;
        for (uint32_t b = 0u; b < B; ++b) {
            cur_toks[b] = next_toks[b];
            if (out_tokens) out_tokens[static_cast<size_t>(b) * (tot_steps + 1u) + (warmup_steps + st + 1u)] = cur_toks[b];
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    if (out_elapsed_ms) {
        *out_elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    return 0;
}

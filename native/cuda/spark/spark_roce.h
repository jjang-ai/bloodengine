/*
 * spark_roce.h — ConnectX-7 RoCEv2 (200GbE/400GbE/800GbE, 1x/2x/3x/4x ring) collective ABI.
 *
 * Lock-free 2-WR RDMA_WRITE + inline monotonic trailer-poll over NIC-coherent GB10 UMA
 * (`st.global.wt` / `ld.global.cv`) with 1-launch PDL mega-fused AllReduce + ResidualAdd +
 * RMSNorm (+ MXFP8 quantize) and 0-ULP deterministic rank-ordered FP32 reduction.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#ifndef BLOODENGINE_SPARK_ROCE_H
#define BLOODENGINE_SPARK_ROCE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct be_roce_comm be_roce_comm_t;

typedef struct be_roce_config_t {
    uint32_t    rank;
    uint32_t    world_size;          /* 1, 2, 3, or 4 */
    uint32_t    mtu_bytes;           /* 4096 active_mtu / 9000 L2 MTU */
    uint32_t    enable_inline_rdma;  /* 1 = inline <= 512B/256B mailbox/trailer */
    uint32_t    bootstrap_port;      /* TCP rendezvous port (default 29500) */
    const char *peer_host;           /* rank-0 IP/hostname for TCP rendezvous (rank 0 listens, ranks 1..W-1 connect) */
    const char *verbs_hca_csv;       /* optional explicit HCA CSV (NULL = auto-pair by /24 subnet or L3 route) */
    size_t      max_msg_bytes;       /* staging buffer bytes per slot (default 16 MiB) */
} be_roce_config_t;

typedef struct be_roce_stats_t {
    uint32_t active_rails;
    uint32_t negotiated_mtu;
    uint32_t max_inline_bytes;
    double   small_ar_us;            /* 16 KiB BF16 AllReduce median latency (us) */
    double   large_ar_gbps;          /* 8 MiB BF16 AllReduce effective bus bandwidth (GB/s) */
    double   mxfp8_rs_gbps;          /* 8 MiB MXFP8 Reduce-Scatter effective bandwidth (GB/s) */
    double   max_ulp_err;            /* 0.0 for bit-exact rank0 == rank1 == ... */
} be_roce_stats_t;

typedef struct be_roce_nic_info_t {
    char     hca_name[32];
    char     netdev_name[32];
    uint32_t ipv4_addr;              /* host byte order */
    uint32_t ipv4_net24;             /* host byte order (ipv4_addr & 0xFFFFFF00u) */
    uint32_t gid_index;              /* active RoCEv2 IPv4-mapped GID index */
    uint32_t active_mtu;             /* bytes (e.g. 4096) */
    uint32_t link_speed_gbps;        /* per-port active speed (e.g. 200) */
} be_roce_nic_info_t;

typedef struct be_roce_bench_point_t {
    size_t   payload_bytes;
    double   ar_lat_us;              /* 1-launch zero-sync BF16 AllReduce median latency (us) */
    double   ar_alg_gbps;            /* payload_bytes / ar_lat (GB/s) */
    double   ar_bus_gbps;            /* 2 * ((W-1)/W) * payload_bytes / ar_lat (GB/s, full-duplex wire for W=2: 2*N/t) */
    double   ar_ring_wire_gbps;      /* total bidirectional wire bytes per node / ar_lat (GB/s) */
    double   fused_rmsnorm_us;       /* 1-launch PDL AllReduce + ResidualAdd + RMSNorm latency (us) */
    double   fused_fp8_us;           /* 1-launch PDL AllReduce + ResidualAdd + RMSNorm + MXFP8 quant latency (us) */
    double   max_ulp_err;            /* 0.0 for bit-exact rank-ordered FP32 reduction */
} be_roce_bench_point_t;

int32_t be_roce_autodiscover(be_roce_nic_info_t *out_nics, uint32_t max_nics, uint32_t *out_count);

int32_t be_roce_init(const be_roce_config_t *cfg, be_roce_comm_t **out_comm);
void    be_roce_close(be_roce_comm_t *comm);
int32_t be_roce_check_fault(const be_roce_comm_t *comm);
int32_t be_roce_allreduce_bf16(be_roce_comm_t *comm, void *d_buf, size_t elems, void *cuda_stream);
int32_t be_roce_allreduce_f32(be_roce_comm_t *comm, float *d_buf, size_t elems, void *cuda_stream);

/* 1-launch zero-CPU-sync PDL mega-fused AllReduce + [optional extra] + in-place ResidualAdd + RMSNorm */
int32_t be_roce_allreduce_rmsnorm_bf16(
    be_roce_comm_t *comm,
    const void     *d_local_bf16,
    const void     *d_extra_bf16,     /* optional (may be NULL) */
    void           *d_residual_bf16,  /* in/out residual updated in-place (may be NULL -> pure post-AR RMSNorm) */
    const void     *d_norm_w_bf16,
    void           *d_out_bf16,
    uint32_t        rows,
    uint32_t        cols,
    float           eps,
    void           *cuda_stream);

/* 1-launch zero-CPU-sync PDL mega-fused AllReduce + [optional extra] + ResidualAdd + RMSNorm + OCP MXFP8 Quantize */
int32_t be_roce_allreduce_rmsnorm_fp8(
    be_roce_comm_t *comm,
    const void     *d_local_bf16,
    const void     *d_extra_bf16,
    void           *d_residual_bf16,
    const void     *d_norm_w_bf16,
    void           *d_out_fp8_e4m3,
    void           *d_out_ue8m0_scales,
    uint32_t        rows,
    uint32_t        cols,
    float           eps,
    void           *cuda_stream);

/* 1-launch zero-CPU-sync PDL mega-fused F32 -> BF16-wire RoCE AllReduce (+ optional sandwich post-norm)
 * + ResidualAdd + optional next-layer RMSNorm -> optional F32 + optional direct Row-Scaled FP8 (+ H32)!
 * Automatically chunks if rows*cols*2 > comm->buf_bytes; 100% Distributed CUDA Graph safe! */
int32_t be_roce_allreduce_f32_bf16wire_resnorm(
    be_roce_comm_t *comm,
    const float    *d_local_f32,
    float          *d_x_res_f32,
    const float    *d_post_norm_w,
    const float    *d_next_norm_w,
    float          *d_out_norm_f32,
    void           *d_out_fp8_e4m3,
    float          *d_out_sx_f32,
    uint32_t        rows,
    uint32_t        rows_pad,
    uint32_t        cols,
    float           residual_mult,
    float           post_eps,
    float           next_eps,
    uint32_t        unit_offset,
    uint32_t        next_h32,
    void           *cuda_stream);

/* 1-launch zero-CPU-sync PDL mega-fused Decode/Verify Collective:
 *   F32 -> BF16-wire RoCE AllReduce (+ optional sandwich post-norm) + in-place ResidualAdd
 *   + next-layer RMSNorm (+ optional FWHT-32) -> direct Q8-g64 (`d_out_q8`, `d_out_qsc`, `d_out_qsum`)
 *   + optional F32 `d_out_norm_f32`! Kills 104-208 quant/FWHT launches per decode/verify step! */
int32_t be_roce_allreduce_f32_bf16wire_resnorm_q8(
    be_roce_comm_t *comm,
    const float    *d_local_f32,
    float          *d_x_res_f32,
    const float    *d_post_norm_w,
    const float    *d_next_norm_w,
    float          *d_out_norm_f32,
    int8_t         *d_out_q8,
    float          *d_out_qsc,
    float          *d_out_qsum,
    uint32_t        rows,
    uint32_t        cols,
    float           residual_mult,
    float           post_eps,
    float           next_eps,
    uint32_t        unit_offset,
    uint32_t        next_h32,
    void           *cuda_stream);

/* 1-launch zero-CPU-sync PDL mega-fused Decode/Verify/Prefill Collective:
 *   F32 -> BF16-wire RoCE AllReduce (+ optional sandwich post-norm) + in-place ResidualAdd
 *   + next-layer RMSNorm (+ optional FWHT-32) -> direct Block-128 FP8 E4M3 (`d_out_fp8_e4m3`)
 *   + per-128-element F32 scale (`d_out_fp8_g128_sc`, shape [rows, (cols+127)/128])
 *   + optional F32 `d_out_norm_f32` across TP=2/3/4! */
int32_t be_roce_allreduce_f32_bf16wire_resnorm_fp8_g128(
    be_roce_comm_t *comm,
    const float    *d_local_f32,
    float          *d_x_res_f32,
    const float    *d_post_norm_w,
    const float    *d_next_norm_w,
    float          *d_out_norm_f32,
    void           *d_out_fp8_e4m3,
    float          *d_out_fp8_g128_sc,
    uint32_t        rows,
    uint32_t        cols,
    float           residual_mult,
    float           post_eps,
    float           next_eps,
    uint32_t        unit_offset,
    uint32_t        next_h32,
    void           *cuda_stream);

/* Query active cluster topology:
 *   *out_mode: 0 = TP=1/TP=2 direct, 1 = TP=3 closed ring, 2 = TP=3 switchless open-chain, 3 = TP=4 switchless 2-hop ring
 *   *out_relay_rank: hub relay rank in TP=3 open-chain mode (0..2), or 0xFFFFFFFFu otherwise */
int32_t be_roce_get_topology(
    const be_roce_comm_t *comm,
    uint32_t             *out_mode,
    uint32_t             *out_relay_rank);

/* 1-launch zero-CPU-sync PDL mega-fused Prefill Collective:
 *   Reads cuBLASLt BF16 d_c0 + d_sx + d_sw (+ optional bias on rank 0) directly,
 *   packs Block-32 UE8M0 MXFP8 wire (1.94x less wire than BF16, zero F32 d_o/d_down bounce!),
 *   runs 0-ULP rank-ordered RoCE AllReduce + optional sandwich post-norm + in-place F32 ResidualAdd
 *   + optional next RMSNorm -> direct Row-Scaled FP8 (+ H32, zero d_norm DRAM bounce)! */
int32_t be_roce_allreduce_c0_mxfp8wire_resnorm(
    be_roce_comm_t *comm,
    const void     *d_c0_bf16,
    const float    *d_sx_in,
    const float    *d_sw_in,
    const float    *d_bias,
    float          *d_x_res_f32,
    const float    *d_post_norm_w,
    const float    *d_next_norm_w,
    float          *d_out_norm_f32,
    void           *d_out_fp8_e4m3,
    float          *d_out_sx_f32,
    uint32_t        rows,
    uint32_t        rows_pad,
    uint32_t        cols,
    float           residual_mult,
    float           post_eps,
    float           next_eps,
    uint32_t        unit_offset,
    uint32_t        next_h32,
    void           *cuda_stream);

/* Same as above but reads/updates a BF16 prefill residual stream `d_x_res_bf16` (2x less residual DRAM BW!) */
int32_t be_roce_allreduce_c0_mxfp8wire_resnorm_bf16x(
    be_roce_comm_t *comm,
    const void     *d_c0_bf16,
    const float    *d_sx_in,
    const float    *d_sw_in,
    const float    *d_bias,
    void           *d_x_res_bf16,
    const float    *d_post_norm_w,
    const float    *d_next_norm_w,
    float          *d_out_norm_f32,
    void           *d_out_fp8_e4m3,
    float          *d_out_sx_f32,
    uint32_t        rows,
    uint32_t        rows_pad,
    uint32_t        cols,
    float           residual_mult,
    float           post_eps,
    float           next_eps,
    uint32_t        unit_offset,
    uint32_t        next_h32,
    void           *cuda_stream);

/* 1-launch zero-CPU-sync GPU-direct inline RDMA Argmax AllGather over M <= 16 packed (val_f32, global_id_i32) pairs */
int32_t be_roce_argmax_allgather_u64(
    be_roce_comm_t *comm,
    const uint64_t *d_local_pairs,
    int32_t        *d_out_argmax,
    uint32_t        rows,
    void           *cuda_stream);

/* 1-launch zero-CPU-sync GPU-direct RDMA u64 AllGather into rank-ordered [W, count_u64] (count_u64 <= 256, e.g. DFlash2 top-16) */
int32_t be_roce_allgather_u64_ring(
    be_roce_comm_t *comm,
    const uint64_t *d_local_u64,
    uint64_t       *d_out_all_u64,
    uint32_t        count_u64,
    void           *cuda_stream);

int32_t be_roce_reduce_scatter_mxfp8(
    be_roce_comm_t *comm, const void *d_in_bf16, void *d_out_bf16, size_t total_elems, void *cuda_stream);
int32_t be_roce_allgather_fp8(
    be_roce_comm_t *comm, const void *d_in_local, void *d_out_full, size_t local_bytes, void *cuda_stream);
/* Switchless 4-node ring relay-free BF16 AllGather (3S wire vs 4S = -25% wire, 0 CPU relay, 0-ULP) */
int32_t be_roce_allgather_bf16_relayfree_4(
    be_roce_comm_t *comm,
    const void     *d_in_local_bf16,
    void           *d_out_full_bf16,
    size_t          shard_elems,
    void           *cuda_stream);
/* Switchless 4-node ring order-invariant Paired FP32 ReduceScatter (((r0+r1)+(r2+r3)), 0 CPU relay, 0-ULP) */
int32_t be_roce_reducescatter_fp32_paired_4(
    be_roce_comm_t *comm,
    const float    *d_in_full_f32,
    float          *d_out_shard_f32,
    size_t          shard_elems,
    void           *cuda_stream);
/* 1-launch zero-sync 800Gbps 4-rail MXFP8-wire RS4 + Relay-Free 3S AG4 BF16 AllReduce (1.94x less wire, 0-ULP rank parity) */
int32_t be_roce_allreduce_bf16_mxfp8_4(
    be_roce_comm_t *comm,
    void           *d_buf_bf16,
    size_t          elems,
    void           *cuda_stream);
/* Zero-sync 800Gbps 4-rail MXFP8-wire ReduceScatter (4*shard_elems BF16 -> shard_elems BF16, 0 host sync) */
int32_t be_roce_reducescatter_bf16_mxfp8_4(
    be_roce_comm_t *comm,
    const void     *d_in_full_bf16,
    void           *d_out_shard_bf16,
    size_t          shard_elems,
    void           *cuda_stream);
/* Same as above with optional fused residual add `d_out_shard = bf16(reduce_scatter) + d_add_opt` (0-ULP identical) */
int32_t be_roce_reducescatter_bf16_mxfp8_4_add(
    be_roce_comm_t *comm,
    const void     *d_in_full_bf16,
    void           *d_out_shard_bf16,
    const void     *d_add_opt_bf16,
    size_t          shard_elems,
    void           *cuda_stream);
/* Direct-to-NIC fused MoE MXFP8-slot combine + 4-rank MXFP8 RS4 prepack (zero intermediate BF16 round-trip).
 * Returns 1 if shard fits in a single RS4 slot and launched cleanly, 0 if caller should fall back. */
int32_t be_roce_rs4_mxfp8_try_combine_pack_half(
    be_roce_comm_t *comm,
    const uint8_t  *down_fp8,
    const uint8_t  *down_sc,
    const int32_t  *inv_sorted,
    const int32_t  *top_ids,
    const float    *top_w,
    void           *d_own_shard_bf16,
    int32_t         M_loc,
    int32_t         M_h_loc,
    int32_t         half_idx,
    int32_t         D,
    int32_t         topk,
    int32_t         ep_start,
    int32_t         ep_end,
    void           *cuda_stream);
/* Finish prepacked RS4: 1-warp RDMA xchg -> optional cudaEventRecord(ev_after_xchg) -> unpack + optional add */
int32_t be_roce_rs4_mxfp8_finish_prepacked_add(
    be_roce_comm_t *comm,
    const void     *d_own_shard_bf16,
    void           *d_out_shard_bf16,
    const void     *d_add_opt_bf16,
    size_t          shard_elems,
    void           *ev_after_xchg,
    void           *cuda_stream);
/* Zero-sync 4-rail Relay-Free 3S byte AllGather for arbitrary 32B-aligned sizes (0 CPU relay) */
int32_t be_roce_allgather_bytes_relayfree_4(
    be_roce_comm_t *comm,
    const void     *d_in_local,
    void           *d_out_full,
    size_t          local_bytes,
    void           *cuda_stream);
/* Switchless 3-node triangle ring 1-hop full-duplex BF16 AllReduce ((r0+r1)+r2, 2S wire, 0-ULP) */
int32_t be_roce_allreduce_bf16_triangle_3(
    be_roce_comm_t *comm,
    void           *d_buf_bf16,
    size_t          elems,
    void           *cuda_stream);
/* Switchless 3-node triangle ring 1-hop full-duplex BF16 AllGather (2S wire, 0 relay, 0-ULP) */
int32_t be_roce_allgather_bf16_triangle_3(
    be_roce_comm_t *comm,
    const void     *d_in_local_bf16,
    void           *d_out_full_bf16,
    size_t          shard_elems,
    void           *cuda_stream);
/* Uneven-count byte AllGatherv across WS=1..4 (padded single-collective exchange + exact contiguous unpack) */
int32_t be_roce_allgatherv_bytes(
    be_roce_comm_t *comm,
    const void     *d_in_local,
    void           *d_out_full,
    const size_t   *rank_bytes,
    void           *cuda_stream);
/* 1-launch zero-CPU-sync GPU-direct switchless 1-hop/2-hop ring broadcast (WS=1..4, CUDA-Graph safe, auto-chunked) */
int32_t be_roce_broadcast_bytes(
    be_roce_comm_t *comm, void *d_buf, size_t nbytes, uint32_t root_rank, void *cuda_stream);
/* All ranks receive the same equality result for their 64-byte messages. */
int32_t be_roce_agree_ctrl_64b(be_roce_comm_t *comm, const void *msg_64b, int *agree);
int32_t be_roce_bcast_ctrl_64b(be_roce_comm_t *comm, void *msg_64b);
int32_t be_roce_selftest_tp2(const be_roce_config_t *cfg, be_roce_stats_t *out_stats);
int32_t be_roce_selftest_cluster(
    const be_roce_config_t *cfg,
    be_roce_stats_t        *out_stats,
    be_roce_bench_point_t  *out_points,
    uint32_t                max_points,
    uint32_t               *out_num_points);

#ifdef __cplusplus
}
#endif

#endif /* BLOODENGINE_SPARK_ROCE_H */

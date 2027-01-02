/*
 * spark_frontier_ds41.cuh — Complete Ds41Runtime (`load`, `forward_rows`, `reset_state`, `free_gpu`)
 *                           for DeepSeek-V4.1-1214 (`deepseek_v41`: JANGHT3.0, JANGHT1.4,
 *                           CyberSeek-1214) on 1x/2x/4x DGX Spark (including 4x Switchless
 *                           2-Hop ConnectX-7 RoCEv2 Ring).
 *
 * Included directly inside spark_engine.cu after spark_frontier_common.cuh (after run_linear() /
 * run_lm_head_argmax()). Defines `struct Ds41Runtime` at global scope to match forward-declaration
 * `struct Ds41Runtime;` in spark_engine.cu.
 *
 * Architecture Implemented:
 *   - 40 Layers (L0..19 encoder + L20..39 decoder), D=5120, V=129280, rms_eps=1e-20
 *   - 4-Stream 20-Iter Sinkhorn-Knopp mHC with Delayed-`pre_mix` Recurrence & Transpose Combine
 *     (Split-K decode path for M<=4 + single-launch path for M>4)
 *   - Single-Latent K=V MLA (64H, head_dim=512, q_lora=1280, o_lora=1024, o_groups=8)
 *   - Trailing-64 Interleaved RoPE (L0..1 std theta=10000; L2..39 YaRN theta=160000, f=16)
 *     with Fused Inverse Trailing-64 RoPE (-sin) inside joint SDPA
 *   - SWA-128 Ring Buffer (128 KiB/layer, race-free prefill via kv_swa_cur)
 *   - 4 Shared KV Compressor Pools ({L2,L8,L14} ratio=2 with odd-token carry; {L20} ratio=1)
 *     supporting compact FP4-288B KV + FP4-68B IK (default) and lossless BF16 KV (`--kv bf16`)
 *   - 8 CSA2/DSA Sparse Indexer Sources ({2,8,14,20,24,28,32,36}, Top-512) with L20 8-entry
 *     block candidate pre-filter when c_len > 16384
 *   - Grouped wo_a (native BF16/MXFP8 zero-spill kernel at M<=16, Tensor Core prefill at M>=17,
 *     and generic BeMatrix fallback) + column-sharded wo_b + deterministic FP32 RoCE AllReduce
 *   - 384E Top-6 MoE (I=2304, sqrt(max(softplus(z),0))+bias, scale=1.5, Pre-SiLU clamp 10.0)
 *     + Shared Experts with Asymmetric H128 TP=4 Sharding ({640,640,512,512} at {0,640,1280,1792})
 *     and fused single AllReduce on (routed_local + shared_local)
 *   - Engram Conditional Memory (L1, L14): 3 orders x 8 heads = 24x256=6144, wkv [25600,6144],
 *     O_DIRECT 4K-page-deduplicated SSD gather + optional VRAM preload, graceful skip if absent/off
 *   - Block-16 Cyclic Vocab-Sharded LM Head on TP=2/4 (129280 / (16 * 4) = 2020 exact!)
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include "spark_ds41.cuh"
#include "spark_ds41_pack.cuh"
#include "spark_frontier_common.cuh"
#include "spark_engram_fp8_fused.cuh"
#include "spark_strata_pager.cuh"
#include "spark_int4_mla_kv.cuh"
#include "spark_weight_pool.cuh"
#include "spark_edit_copy.cuh"
#include "spark_copy_draft.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <dirent.h>
#include <errno.h>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#if defined(__linux__)
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#endif

namespace bloodengine::spark::ds41_rt {

using namespace bloodengine::spark::ds41;

/* Live PDL launcher for DS4.1 hot kernels (zero-overhead cudaLaunchKernelEx with
 * cudaLaunchAttributeProgrammaticStreamSerialization, gated by ds41_pdl_enabled()). */
template <typename... ExpTypes, typename... ActTypes>
static inline cudaError_t ds41_rt_pdl(
    cudaStream_t stream,
    dim3 grid,
    dim3 block,
    size_t shared_mem_bytes,
    void (*kernel)(ExpTypes...),
    ActTypes&&... args)
{
    return bloodengine::cuda_math::be_launch_pdl(
        stream, grid, block, shared_mem_bytes,
        bloodengine::spark::ds41::ds41_pdl_enabled(),
        kernel, static_cast<ExpTypes>(args)...);
}

/* Advisory host MemAvailable query (returns 0 on non-Linux; NEVER refuses a load!). */
static inline uint64_t ds41_host_avail_bytes() noexcept {
#if defined(__linux__)
    FILE* f = fopen("/proc/meminfo", "r");
    if (!f) return 0ULL;
    char line[256];
    uint64_t kb = 0ULL;
    while (fgets(line, sizeof(line), f)) {
        unsigned long long v = 0ULL;
        if (sscanf(line, "MemAvailable: %llu kB", &v) == 1) {
            kb = static_cast<uint64_t>(v);
            break;
        }
    }
    fclose(f);
    return kb * 1024ULL;
#else
    return 0ULL;
#endif
}

/* ============================================================================
 * 0. Host FP8 E4M3 / UE8M0 LUTs & Zero-Dependency Raw Linux io_uring Gatherer
 * ============================================================================ */

struct Ds41Fp8HostTables {
    float e4m3[256]{};
    float ue8m0[256]{};
    Ds41Fp8HostTables() {
        for (int i = 0; i < 256; ++i) {
            const uint8_t  b    = static_cast<uint8_t>(i);
            const uint32_t sign = (b >> 7) & 1u;
            const uint32_t exp  = (b >> 3) & 0xFu;
            const uint32_t mant = b & 0x7u;
            float val = 0.0f;
            if (exp == 0xFu && mant == 0x7u) {
                val = 0.0f;
            } else if (exp == 0u) {
                val = std::ldexp(static_cast<float>(mant) / 8.0f, -6);
            } else {
                val = std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, static_cast<int>(exp) - 7);
            }
            e4m3[i] = sign ? -val : val;
            if (i == 255) {
                ue8m0[i] = 0.0f;
            } else if (i == 0) {
                const uint32_t bits = 0x00400000u;
                memcpy(&ue8m0[i], &bits, sizeof(float));
            } else {
                const uint32_t bits = static_cast<uint32_t>(i) << 23u;
                memcpy(&ue8m0[i], &bits, sizeof(float));
            }
        }
    }
};

static inline const Ds41Fp8HostTables& ds41_fp8_host_tables() {
    static const Ds41Fp8HostTables tbl;
    return tbl;
}

static inline uint16_t ds41_f32_to_bf16_rn_host(float f) noexcept {
    uint32_t u = 0u;
    memcpy(&u, &f, sizeof(uint32_t));
    u += 0x7fffu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>(u >> 16u);
}

static inline void ds41_decode_fp8_ue8m0_row256_to_bf16(
    const uint8_t* w256, const uint8_t* s8, uint16_t* dst256) noexcept
{
    const Ds41Fp8HostTables& tbl = ds41_fp8_host_tables();
    for (int g = 0; g < 8; ++g) {
        const float sc = tbl.ue8m0[s8[g]];
        const uint8_t* wg = w256 + g * 32;
        uint16_t* dg = dst256 + g * 32;
        for (int j = 0; j < 32; ++j) {
            dg[j] = ds41_f32_to_bf16_rn_host(tbl.e4m3[wg[j]] * sc);
        }
    }
}

/* Raw Linux io_uring O_DIRECT Batched Gatherer (QD=256, IORING_OP_READ_FIXED, zero liburing dep!) */
struct SparkUringReadReq {
    int      fd          = -1;
    uint64_t aligned_off = 0;
    uint32_t read_len    = 4096u;
    uint32_t dst_off     = 0u;
};

struct SparkUringCtx {
    bool     ready                = false;
    bool     fixed_buf_registered = false;
    uint32_t qd                   = 0u;
#if defined(__linux__)
    int      ring_fd              = -1;
    void*    sq_ring_ptr          = nullptr;
    size_t   sq_ring_sz           = 0;
    void*    cq_ring_ptr          = nullptr;
    size_t   cq_ring_sz           = 0;
    bool     single_mmap          = false;
    struct io_uring_sqe* sqes     = nullptr;
    size_t   sqes_sz              = 0;
    uint32_t* sq_head             = nullptr;
    uint32_t* sq_tail             = nullptr;
    uint32_t* sq_mask             = nullptr;
    uint32_t* sq_array            = nullptr;
    uint32_t* cq_head             = nullptr;
    uint32_t* cq_tail             = nullptr;
    uint32_t* cq_mask             = nullptr;
    struct io_uring_cqe* cqes     = nullptr;
#endif

    void close() {
#if defined(__linux__)
        if (ring_fd >= 0 && fixed_buf_registered) {
            (void)::syscall(__NR_io_uring_register, ring_fd, IORING_UNREGISTER_BUFFERS, nullptr, 0u);
        }
        if (sqes && sqes != MAP_FAILED) ::munmap(sqes, sqes_sz);
        if (!single_mmap && cq_ring_ptr && cq_ring_ptr != MAP_FAILED) ::munmap(cq_ring_ptr, cq_ring_sz);
        if (sq_ring_ptr && sq_ring_ptr != MAP_FAILED) ::munmap(sq_ring_ptr, sq_ring_sz);
        if (ring_fd >= 0) ::close(ring_fd);
        ring_fd = -1;
        sq_ring_ptr = cq_ring_ptr = nullptr;
        sq_ring_sz = cq_ring_sz = sqes_sz = 0;
        single_mmap = false;
        sqes = nullptr;
        sq_head = sq_tail = sq_mask = sq_array = nullptr;
        cq_head = cq_tail = cq_mask = nullptr;
        cqes = nullptr;
#endif
        ready = false;
        fixed_buf_registered = false;
        qd = 0u;
    }

    bool init(uint32_t entries, void* fixed_slab, size_t fixed_slab_bytes) {
        close();
#if defined(__linux__)
        struct io_uring_params p{};
        p.flags = IORING_SETUP_COOP_TASKRUN;
        int fd = static_cast<int>(::syscall(__NR_io_uring_setup, entries, &p));
        if (fd < 0) {
            memset(&p, 0, sizeof(p));
            fd = static_cast<int>(::syscall(__NR_io_uring_setup, entries, &p));
        }
        if (fd < 0) return false;
        ring_fd = fd;

        sq_ring_sz = static_cast<size_t>(p.sq_off.array) + static_cast<size_t>(p.sq_entries) * sizeof(uint32_t);
        cq_ring_sz = static_cast<size_t>(p.cq_off.cqes)  + static_cast<size_t>(p.cq_entries) * sizeof(struct io_uring_cqe);
        single_mmap = ((p.features & IORING_FEAT_SINGLE_MMAP) != 0u);
        if (single_mmap) {
            if (cq_ring_sz > sq_ring_sz) sq_ring_sz = cq_ring_sz;
            cq_ring_sz = sq_ring_sz;
        }
        sq_ring_ptr = ::mmap(nullptr, sq_ring_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                             ring_fd, static_cast<off_t>(IORING_OFF_SQ_RING));
        if (sq_ring_ptr == MAP_FAILED) { sq_ring_ptr = nullptr; close(); return false; }

        if (single_mmap) {
            cq_ring_ptr = sq_ring_ptr;
        } else {
            cq_ring_ptr = ::mmap(nullptr, cq_ring_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                                 ring_fd, static_cast<off_t>(IORING_OFF_CQ_RING));
            if (cq_ring_ptr == MAP_FAILED) { cq_ring_ptr = nullptr; close(); return false; }
        }

        sqes_sz = static_cast<size_t>(p.sq_entries) * sizeof(struct io_uring_sqe);
        sqes = static_cast<struct io_uring_sqe*>(
            ::mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                   ring_fd, static_cast<off_t>(IORING_OFF_SQES)));
        if (sqes == MAP_FAILED) { sqes = nullptr; close(); return false; }

        auto* sqb = static_cast<uint8_t*>(sq_ring_ptr);
        auto* cqb = static_cast<uint8_t*>(cq_ring_ptr);
        sq_head  = reinterpret_cast<uint32_t*>(sqb + p.sq_off.head);
        sq_tail  = reinterpret_cast<uint32_t*>(sqb + p.sq_off.tail);
        sq_mask  = reinterpret_cast<uint32_t*>(sqb + p.sq_off.ring_mask);
        sq_array = reinterpret_cast<uint32_t*>(sqb + p.sq_off.array);
        cq_head  = reinterpret_cast<uint32_t*>(cqb + p.cq_off.head);
        cq_tail  = reinterpret_cast<uint32_t*>(cqb + p.cq_off.tail);
        cq_mask  = reinterpret_cast<uint32_t*>(cqb + p.cq_off.ring_mask);
        cqes     = reinterpret_cast<struct io_uring_cqe*>(cqb + p.cq_off.cqes);
        qd       = p.sq_entries;

        if (fixed_slab != nullptr && fixed_slab_bytes > 0u) {
            struct iovec iov{};
            iov.iov_base = fixed_slab;
            iov.iov_len  = fixed_slab_bytes;
            if (::syscall(__NR_io_uring_register, ring_fd, IORING_REGISTER_BUFFERS, &iov, 1u) == 0) {
                fixed_buf_registered = true;
            }
        }
        ready = true;
        return true;
#else
        (void)entries; (void)fixed_slab; (void)fixed_slab_bytes;
        return false;
#endif
    }
};

/* Submit a batch of aligned O_DIRECT reads via io_uring (with transparent ::pread fallback).
 * Writes per-request byte counts into out_res[0..n_reqs-1] (negative on error). */
static inline bool be_spark_uring_submit_gather(
    SparkUringCtx& ctx,
    const SparkUringReadReq* reqs,
    size_t n_reqs,
    uint8_t* slab_base,
    size_t slab_bytes,
    int32_t* out_res)
{
    if (n_reqs == 0u) return true;
    if (!reqs || !slab_base || !out_res) return false;
#if defined(__linux__)
    if (ctx.ready && ctx.ring_fd >= 0 && ctx.qd > 0u) {
        const uint32_t smask = *ctx.sq_mask;
        const uint32_t cmask = *ctx.cq_mask;
        size_t pos = 0u;
        while (pos < n_reqs) {
            const uint32_t batch = static_cast<uint32_t>(std::min<size_t>(n_reqs - pos, ctx.qd));
            uint32_t tail = *ctx.sq_tail;
            for (uint32_t i = 0u; i < batch; ++i) {
                const SparkUringReadReq& r = reqs[pos + i];
                if (static_cast<size_t>(r.dst_off) + r.read_len > slab_bytes) return false;
                const uint32_t idx = tail & smask;
                struct io_uring_sqe& sqe = ctx.sqes[idx];
                memset(&sqe, 0, sizeof(sqe));
                sqe.opcode    = ctx.fixed_buf_registered ? IORING_OP_READ_FIXED : IORING_OP_READ;
                sqe.fd        = r.fd;
                sqe.off       = r.aligned_off;
                sqe.addr      = reinterpret_cast<uint64_t>(slab_base + r.dst_off);
                sqe.len       = r.read_len;
                sqe.user_data = static_cast<uint64_t>(pos + i);
                sqe.buf_index = 0u;
                ctx.sq_array[idx] = idx;
                ++tail;
            }
            __atomic_store_n(ctx.sq_tail, tail, __ATOMIC_RELEASE);

            uint32_t reaped = 0u;
            uint32_t to_submit = batch;
            while (reaped < batch) {
                const uint32_t need = batch - reaped;
                long rc = ::syscall(__NR_io_uring_enter, ctx.ring_fd, to_submit, need,
                                    IORING_ENTER_GETEVENTS, nullptr, static_cast<size_t>(0));
                if (rc < 0) {
                    if (errno == EINTR) { to_submit = 0u; continue; }
                    return false;
                }
                to_submit = 0u;
                uint32_t chead = *ctx.cq_head;
                const uint32_t ctail = __atomic_load_n(ctx.cq_tail, __ATOMIC_ACQUIRE);
                while (chead != ctail) {
                    const struct io_uring_cqe& cqe = ctx.cqes[chead & cmask];
                    const size_t uid = static_cast<size_t>(cqe.user_data);
                    if (uid < n_reqs) out_res[uid] = cqe.res;
                    ++chead;
                    ++reaped;
                }
                __atomic_store_n(ctx.cq_head, chead, __ATOMIC_RELEASE);
            }
            pos += batch;
        }
        return true;
    }
#else
    (void)ctx;
#endif
    /* Fallback: synchronous ::pread() when io_uring is unavailable */
    for (size_t i = 0u; i < n_reqs; ++i) {
        const SparkUringReadReq& r = reqs[i];
        if (static_cast<size_t>(r.dst_off) + r.read_len > slab_bytes) return false;
        const ssize_t got = ::pread(r.fd, slab_base + r.dst_off, r.read_len, static_cast<off_t>(r.aligned_off));
        out_res[i] = (got < 0) ? -errno : static_cast<int32_t>(got);
    }
    return true;
}

static inline bool ds41_is_fast_mxfp8(const BeMatrix& w) {
    return (w.kind == MAT_MXFP8 && w.d_w != nullptr && w.d_s != nullptr && (w.K & 31u) == 0u);
}

/* A 4-bit copy of a dense matrix (BE_DS41_DENSE_W4=1), or nothing. */
struct Ds41DenseW4 { uint8_t* w = nullptr; uint8_t* s = nullptr; };

/* A Blackwell NVFP4 (E2M1 + 128x4 swizzled VEC16_UE4M3) shadow of a dense MXFP8 matrix for prefill. */
struct Ds41Nvfp4Mat { uint8_t* w = nullptr; uint8_t* sc = nullptr; float gscale = 0.0f; };

static inline const uint8_t* ds41_dense_w(const BeMatrix& m, const Ds41DenseW4& c) { return c.w ? c.w : reinterpret_cast<const uint8_t*>(m.d_w); }
static inline const uint8_t* ds41_dense_s(const BeMatrix& m, const Ds41DenseW4& c) { return c.w ? c.s : reinterpret_cast<const uint8_t*>(m.d_s); }

/* One dense matrix for M = 1 to 16 rows, N outputs (chunked in <=8 passes for strict M=1==M=2..16 Law-7!). */
template <bool ROPE, bool GROUPED>
static void ds41_launch_dense(cudaStream_t st, const BeMatrix& m, const Ds41DenseW4& c, const __nv_bfloat16* x, __nv_bfloat16* y,
                              const float* inv_freq, const Ds41GraphStepMeta* meta, uint32_t pos, int rope_dim,
                              uint32_t M, int N, int K, int G) {
    const unsigned grid = static_cast<unsigned>((N + 3) / 4);
    const size_t x_stride = static_cast<size_t>(GROUPED ? (G * K) : K);
    auto go = [&](auto kernel, uint32_t m0, uint32_t mc) {
        const int sp_arg = (meta != nullptr) ? static_cast<int>(m0) : static_cast<int>(pos + m0);
        ds41_rt_pdl(st, dim3(grid), dim3(128), 0, kernel,
                    x + static_cast<size_t>(m0) * x_stride,
                    ds41_dense_w(m, c), ds41_dense_s(m, c), m.d_bias,
                    y + static_cast<size_t>(m0) * static_cast<size_t>(N),
                    inv_freq, meta, sp_arg, rope_dim,
                    static_cast<int>(mc), N, K, G);
    };
    if (M == 1u) {
        if (c.w) go(k_ds41_mxfp8_stream_gemv_bf16<1, ROPE, GROUPED, true>,  0u, 1u);
        else     go(k_ds41_mxfp8_stream_gemv_bf16<1, ROPE, GROUPED, false>, 0u, 1u);
    } else {
        for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
            const uint32_t mc = std::min<uint32_t>(8u, M - m0);
            if (c.w) go(k_ds41_mxfp8_stream_gemv_bf16<8, ROPE, GROUPED, true>,  m0, mc);
            else     go(k_ds41_mxfp8_stream_gemv_bf16<8, ROPE, GROUPED, false>, m0, mc);
        }
    }
}

/* Load-time active-outlier check for JANGT d_ocol arrays (detects all-(-1) outlier-free layers!). */
static inline bool ds41_ocol_has_active(const int32_t* d_ocol, size_t n_elems, cudaStream_t st) {
    if (!d_ocol || n_elems == 0u) return false;
    std::vector<int32_t> h(n_elems);
    if (cudaMemcpyAsync(h.data(), d_ocol, n_elems * sizeof(int32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
        return true;
    }
    for (int32_t c : h) {
        if (c >= 0) return true;
    }
    return false;
}

static inline void ds41_add_mxfp8_proj(Ds41Mxfp8MultiParams& mp, const BeMatrix& w, float* y) {
    const int p = mp.n_proj++;
    mp.w[p]    = reinterpret_cast<const uint8_t*>(w.d_w);
    mp.sc[p]   = reinterpret_cast<const uint8_t*>(w.d_s);
    mp.bias[p] = w.d_bias;
    mp.y[p]    = y;
    mp.N[p]    = static_cast<int>(w.N);
    mp.row_off[p + 1] = mp.row_off[p] + static_cast<int>(w.N);
}

static inline uint32_t ds41_probe_dio_align(int fd) {
#if defined(__linux__) && defined(STATX_DIOALIGN) && defined(__NR_statx) && defined(AT_EMPTY_PATH)
    struct statx stx{};
    if (fd >= 0 && ::syscall(__NR_statx, fd, "", AT_EMPTY_PATH, STATX_DIOALIGN, &stx) == 0) {
        if ((stx.stx_mask & STATX_DIOALIGN) != 0u) {
            uint32_t a = std::max<uint32_t>(stx.stx_dio_offset_align, stx.stx_dio_mem_align);
            if (a >= 512u && a <= 4096u && (a & (a - 1u)) == 0u) return a;
        }
    }
#else
    (void)fd;
#endif
    return 4096u;
}

/* Wave 23 Switchless 4x Relay-Free RoCEv2 gate (default ON for world_size == 4; disable via BE_ROCE_RELAYFREE=0). */
static inline bool ds41_roce_relayfree_enabled() noexcept {
    static const bool enabled = []() {
        const char* env = std::getenv("BE_ROCE_RELAYFREE");
        return !(env && env[0] != '\0' && env[0] == '0');
    }();
    return enabled;
}

static inline bool ds41_allgather_bf16(
    be_engine* e, const __nv_bfloat16* d_local, __nv_bfloat16* d_full, size_t shard_elems, const char* tag)
{
    if (!e || !e->roce || e->opts.tp_world_size <= 1u || shard_elems == 0u) return true;
    if (e->opts.tp_world_size == 4u && ds41_roce_relayfree_enabled()) {
        return check_roce_rc(e, be_roce_allgather_bf16_relayfree_4(e->roce, d_local, d_full, shard_elems, e->stream), tag);
    }
    if (e->opts.tp_world_size == 3u) {
        return check_roce_rc(e, be_roce_allgather_bf16_triangle_3(e->roce, d_local, d_full, shard_elems, e->stream), tag);
    }
    return false;
}

static inline bool ds41_reducescatter_fp32(
    be_engine* e, const float* d_full_f32, float* d_shard_f32, size_t shard_elems, const char* tag)
{
    if (!e || !e->roce || e->opts.tp_world_size <= 1u || shard_elems == 0u) return true;
    if (e->opts.tp_world_size == 4u && ds41_roce_relayfree_enabled()) {
        return check_roce_rc(e, be_roce_reducescatter_fp32_paired_4(e->roce, d_full_f32, d_shard_f32, shard_elems, e->stream), tag);
    }
    return false;
}

/* Cached compute capability major version (used to gate sm_12x-only QMMA.SF / OMMA.SF kernels across 4 archs). */
static inline int ds41_sm_major() noexcept {
    static const int maj = []() {
        int dev = 0, v = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&v, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) {
            return v;
        }
        return 0;
    }();
    return maj;
}

/* Unified 1x/2x/3x/4x BF16 AllReduce dispatcher:
 *   - 3x: Switchless 1-hop triangle ring (`be_roce_allreduce_bf16_triangle_3`, 2S wire, 0-ULP `(r0+r1)+r2`)
 *   - 4x decode/verify (`count <= 16*6144`): 1-CTA zero-sync `be_roce_allreduce_bf16` (~14 us, Graph-safe!)
 *   - 4x prefill (`count > 16*6144`): 800 Gbps 4-rail MXFP8-wire RS4 + Relay-Free 3S AG4 (`be_roce_allreduce_bf16_mxfp8_4`,
 *     1.94x less wire, 0-ULP rank parity) unless `exact_prefill_parity` or `BE_DS41_ROCE_BF16=1`, in which case
 *     use zero-sync full-BF16 `be_roce_allreduce_bf16` (32 MiB chunks, 100% 0-ULP).
 *   - 2x or fallback: `be_roce_allreduce_bf16` */
static inline bool ds41_allreduce_bf16(
    be_engine* e, __nv_bfloat16* d_buf, size_t count, const char* tag,
    float* d_rf_f32 = nullptr, size_t rf_f32_cap = 0u,
    __nv_bfloat16* d_rf_bf16 = nullptr, size_t rf_bf16_cap = 0u)
{
    (void)d_rf_f32; (void)rf_f32_cap; (void)d_rf_bf16; (void)rf_bf16_cap;
    if (!e || !e->roce || e->opts.tp_world_size <= 1u || count == 0u) return true;
    if (e->opts.tp_world_size == 3u) {
        return check_roce_rc(e, be_roce_allreduce_bf16_triangle_3(e->roce, d_buf, count, e->stream), tag);
    }
    if (e->opts.tp_world_size == 4u && ds41_roce_relayfree_enabled()) {
        if (count <= 16ULL * 6144ULL) {
            return check_roce_rc(e, be_roce_allreduce_bf16(e->roce, d_buf, count, e->stream), tag);
        }
        static const bool force_bf16_pf = []() {
            const char* env = std::getenv("BE_DS41_ROCE_BF16");
            return (env != nullptr && env[0] != '\0' && env[0] != '0');
        }();
        if (!e->exact_prefill_parity && !force_bf16_pf) {
            return check_roce_rc(e, be_roce_allreduce_bf16_mxfp8_4(e->roce, d_buf, count, e->stream), tag);
        }
        return check_roce_rc(e, be_roce_allreduce_bf16(e->roce, d_buf, count, e->stream), tag);
    }
    return check_roce_rc(e, be_roce_allreduce_bf16(e->roce, d_buf, count, e->stream), tag);
}

static inline bool ds41_swizzle_mxfp8_scales(
    const BeMatrix& w, uint8_t** out_swz, uint64_t& tot_bytes, cudaStream_t stream)
{
    *out_swz = nullptr;
    if (!ds41_is_fast_mxfp8(w)) return true;
    const uint32_t n_pad  = (w.N + 127u) & ~127u;
    const uint32_t kb     = w.K >> 5u;
    const uint32_t kb_pad = (kb + 3u) & ~3u;
    const size_t   nbytes = static_cast<size_t>(n_pad) * kb_pad;
    uint8_t* d_swz = nullptr;
    if (cudaMalloc(&d_swz, nbytes) != cudaSuccess || !d_swz) return false;
    const unsigned grid = static_cast<unsigned>((nbytes + 255ULL) / 256ULL);
    bloodengine::spark::ds41_rt::ds41_rt_pdl(stream, dim3(grid), dim3(256), 0, k_ds41_swizzle_ue8m0_128x4, 
        reinterpret_cast<const uint8_t*>(w.d_s), d_swz,
        static_cast<int>(w.N), static_cast<int>(kb),
        static_cast<int>(n_pad), static_cast<int>(kb_pad));
    *out_swz = d_swz;
    tot_bytes += nbytes;
    return true;
}

/* ============================================================================
 * 0b. Wave 10D 4-Worker Parallel 512B STATX_DIOALIGN Async io_uring Engram Pool
 *     Overlaps L1 NVMe reads behind Embed+L0 and L14 reads behind L1..L13!
 * ============================================================================ */

struct Ds41EngramPageCopy {
    int      fd;
    uint64_t page_off;
    uint16_t src_off;
    uint16_t copy_len;
    uint32_t dst_off;
};

struct Ds41EngramShardDesc {
    int      fd         = -1;
    uint64_t start_row  = 0;
    uint64_t end_row    = 0;
    uint32_t dio_align  = 4096u;
};

static inline bool ds41_parse_bool_env(const char* name, bool default_val) noexcept {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return default_val;
    if (strcmp(v, "0") == 0 || strcmp(v, "off") == 0 || strcmp(v, "OFF") == 0 ||
        strcmp(v, "false") == 0 || strcmp(v, "FALSE") == 0 || strcmp(v, "no") == 0) {
        return false;
    }
    return true;
}

struct Ds41EngramJobSpec {
    int            fmt           = 0; /* 1=packed4k, 2=safetensors_fp8, 3=raw_bf16 */
    uint32_t       layer_shard_id = 0u; /* 0=L1, 1=L14 */
    uint64_t       total_rows    = 0;
    uint32_t       page_bytes    = 4096u;
    uint32_t       row_bytes     = 264u;
    uint32_t       rows_per_page = 15u;
    int            w_fd          = -1;
    int            s_fd          = -1;
    uint64_t       w_data_off    = 0;
    uint64_t       s_data_off    = 0;
    uint32_t       w_dio_align   = 4096u;
    uint32_t       s_dio_align   = 4096u;
    int            raw_fd        = -1;
    uint32_t       raw_dio_align = 4096u;
    const Ds41EngramShardDesc* packed_shards = nullptr;
    size_t         num_packed_shards         = 0;
    const int64_t* rows          = nullptr; /* [M * 24] */
    uint32_t       M             = 0;
    uint32_t       tp_rank       = 0;
    uint32_t       tp_ws         = 1;
    uint8_t*       dst_buf       = nullptr; /* [M * 6336] packed OR [M * 12288] raw_bf16 */
    uint8_t*       dst_fp8_raw   = nullptr; /* [M * 6144] packed FP8-E4M3 when raw_fp8_mode */
    float*         dst_scales_raw = nullptr;/* [M * 24]   FP32 row scales when raw_fp8_mode */
    bool           packed_layout = true;    /* true: [M, 6336] FP8+UE8M0; false: raw_bf16 */
    bool           raw_fp8_mode  = false;   /* true: fmt==3 stages packed FP8+F32 scales */
    bloodengine::spark::engram_fp8::BeEngramFp8LruCache* fp8_cache = nullptr;
    bloodengine::spark::engram_fp8::BeNvmeKeepalive*     keepalive = nullptr;
};

struct Ds41EngramAsyncPool {
    static constexpr int    kNumWorkers    = 4;
    static constexpr size_t kWorkerSlabSz  = 2ULL * 1024ULL * 1024ULL; /* 2 MiB per worker = 8 MiB total */

    struct MissRec {
        size_t   slot;
        uint64_t row_idx;
    };

    struct Worker {
        std::thread   thr;
        uint8_t*      slab = nullptr;
        SparkUringCtx uring{};
        std::vector<Ds41EngramPageCopy> copies;
        std::vector<SparkUringReadReq>  reqs;
        std::vector<int32_t>            res;
        std::vector<uint32_t>           copy_pidx;
        std::vector<MissRec>            misses;
    };

    Worker                  workers[kNumWorkers]{};
    bool                    started   = false;
    bool                    stop_flag = false;
    std::mutex              mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    uint64_t                job_gen         = 0;
    int                     workers_pending = 0;
    bool                    job_inflight    = false;
    bool                    job_ok          = true;
    Ds41EngramJobSpec       cur_job{};

    Ds41EngramAsyncPool() = default;
    ~Ds41EngramAsyncPool() { destroy(); }

    static inline void push_aligned(
        std::vector<Ds41EngramPageCopy>& out, int fd, uint32_t align,
        uint64_t boff, uint32_t len, uint32_t dst_off)
    {
        const uint64_t mask = static_cast<uint64_t>(align) - 1ULL;
        uint64_t cur = boff;
        uint32_t rem = len;
        uint32_t dst = dst_off;
        while (rem > 0u) {
            const uint64_t poff = cur & ~mask;
            const uint16_t in_p = static_cast<uint16_t>(cur - poff);
            const uint16_t take = static_cast<uint16_t>(std::min<uint32_t>(rem, align - in_p));
            out.push_back(Ds41EngramPageCopy{fd, poff, in_p, take, dst});
            cur += take;
            dst += take;
            rem -= take;
        }
    }

    static bool run_worker_slice(Worker& wk, const Ds41EngramJobSpec& job, size_t s_lo, size_t s_hi) {
        if (s_lo >= s_hi) return true;
        using bloodengine::spark::engram_fp8::BeEngramFp8LruCache;
        using bloodengine::spark::engram_fp8::BeEngramScaleKind;
        constexpr size_t kPackedTokStride = static_cast<size_t>(kEngramInDim) + static_cast<size_t>(kEngramInDim >> 5); /* 6336 */
        constexpr size_t kRawRowBytes     = static_cast<size_t>(kEngramHeadDim) * sizeof(uint16_t);                    /* 512 */
        constexpr uint32_t kPackedRow264  = static_cast<uint32_t>(kEngramHeadDim) + 8u;                                /* 264 */

        const bool use_cache = (job.fp8_cache != nullptr && !job.fp8_cache->is_bypass_mode());
        const bool raw_fp8   = (!job.packed_layout && job.raw_fp8_mode &&
                                job.dst_fp8_raw != nullptr && job.dst_scales_raw != nullptr);

        /* Zero worker's disjoint output bytes so invalid/other-rank slots decode as exact 0.0f */
        for (size_t s = s_lo; s < s_hi; ++s) {
            const size_t m = s / kEngramRowsPerTok;
            const size_t h = s - m * kEngramRowsPerTok;
            if (job.packed_layout) {
                memset(job.dst_buf + m * kPackedTokStride + h * kEngramHeadDim, 0, kEngramHeadDim);
                memset(job.dst_buf + m * kPackedTokStride + kEngramInDim + h * 8u, 0, 8u);
            } else if (raw_fp8) {
                memset(job.dst_fp8_raw + s * kEngramHeadDim, 0, kEngramHeadDim);
                job.dst_scales_raw[s] = 0.0f;
            } else {
                memset(job.dst_buf + s * kRawRowBytes, 0, kRawRowBytes);
            }
        }

        wk.copies.clear();
        wk.misses.clear();
        wk.copies.reserve((s_hi - s_lo) * 3u);
        wk.misses.reserve(s_hi - s_lo);
        uint32_t block_align = 4096u;

        if (job.fmt == 1) {
            /* PACKED4K_SHARD (264B rows inside 4096B pages) */
            block_align = (job.num_packed_shards > 0u) ? job.packed_shards[0].dio_align : 4096u;
            const bool cache_p264 = use_cache && (job.fp8_cache->row_dim() == kPackedRow264);
            for (size_t s = s_lo; s < s_hi; ++s) {
                const int64_t r = job.rows[s];
                if (r < 0 || static_cast<uint64_t>(r) >= job.total_rows) continue;
                const uint64_t ur = static_cast<uint64_t>(r);
                const size_t m = s / kEngramRowsPerTok;
                const size_t h = s - m * kEngramRowsPerTok;
                for (size_t pi = 0u; pi < job.num_packed_shards; ++pi) {
                    const auto& ps = job.packed_shards[pi];
                    if (ur >= ps.start_row && ur < ps.end_row) {
                        const uint32_t dst_w = static_cast<uint32_t>(m * kPackedTokStride + h * kEngramHeadDim);
                        const uint32_t dst_s = static_cast<uint32_t>(m * kPackedTokStride + kEngramInDim + h * 8u);
                        if (cache_p264) {
                            uint8_t row264[kPackedRow264];
                            const uint64_t key = BeEngramFp8LruCache::make_row_key(job.layer_shard_id, ur);
                            if (job.fp8_cache->lookup(key, row264, nullptr)) {
                                memcpy(job.dst_buf + dst_w, row264,                   kEngramHeadDim);
                                memcpy(job.dst_buf + dst_s, row264 + kEngramHeadDim, 8u);
                                break;
                            }
                            wk.misses.push_back(MissRec{s, ur});
                        }
                        const uint64_t lrow = ur - ps.start_row;
                        const uint64_t pidx = lrow / job.rows_per_page;
                        const uint64_t in_r = lrow % job.rows_per_page;
                        const uint64_t boff = pidx * job.page_bytes + in_r * job.row_bytes;
                        push_aligned(wk.copies, ps.fd, ps.dio_align, boff,        256u, dst_w);
                        push_aligned(wk.copies, ps.fd, ps.dio_align, boff + 256u, 8u,   dst_s);
                        break;
                    }
                }
            }
        } else if (job.fmt == 2) {
            /* SAFETENSORS_FP8 (256B weight + 8B UE8M0 scale -> 512B STATX_DIOALIGN!) */
            const bool shard_tp   = (job.tp_ws > 1u);
            const int  s_fd_eff   = (job.s_fd >= 0) ? job.s_fd : job.w_fd;
            const bool cache_p264 = use_cache && (job.fp8_cache->row_dim() == kPackedRow264);
            block_align = std::max<uint32_t>(job.w_dio_align, job.s_dio_align);
            for (size_t s = s_lo; s < s_hi; ++s) {
                if (shard_tp && (static_cast<uint32_t>(s % job.tp_ws) != job.tp_rank)) continue;
                const int64_t r = job.rows[s];
                if (r < 0 || static_cast<uint64_t>(r) >= job.total_rows) continue;
                const uint64_t ur = static_cast<uint64_t>(r);
                const size_t m = s / kEngramRowsPerTok;
                const size_t h = s - m * kEngramRowsPerTok;
                const uint32_t dst_w = static_cast<uint32_t>(m * kPackedTokStride + h * kEngramHeadDim);
                const uint32_t dst_s = static_cast<uint32_t>(m * kPackedTokStride + kEngramInDim + h * 8u);
                if (cache_p264) {
                    uint8_t row264[kPackedRow264];
                    const uint64_t key = BeEngramFp8LruCache::make_row_key(job.layer_shard_id, ur);
                    if (job.fp8_cache->lookup(key, row264, nullptr)) {
                        memcpy(job.dst_buf + dst_w, row264,                   kEngramHeadDim);
                        memcpy(job.dst_buf + dst_s, row264 + kEngramHeadDim, 8u);
                        continue;
                    }
                    wk.misses.push_back(MissRec{s, ur});
                }
                push_aligned(wk.copies, job.w_fd,   block_align, job.w_data_off + ur * 256ULL, 256u, dst_w);
                push_aligned(wk.copies, s_fd_eff,   block_align, job.s_data_off + ur * 8ULL,   8u,   dst_s);
            }
        } else if (job.fmt == 3) {
            /* RAW_BF16 (512B rows; optional Wave 15C packed FP8 LRU cache + FP8 H2D staging) */
            block_align = job.raw_dio_align;
            const bool cache_r256 = raw_fp8 && use_cache &&
                                    (job.fp8_cache->row_dim() == static_cast<uint32_t>(kEngramHeadDim));
            for (size_t s = s_lo; s < s_hi; ++s) {
                const int64_t r = job.rows[s];
                if (r < 0 || static_cast<uint64_t>(r) >= job.total_rows) continue;
                const uint64_t ur = static_cast<uint64_t>(r);
                if (cache_r256) {
                    const uint64_t key = BeEngramFp8LruCache::make_row_key(job.layer_shard_id, ur);
                    float sc = 0.0f;
                    if (job.fp8_cache->lookup(key, job.dst_fp8_raw + s * kEngramHeadDim, &sc)) {
                        job.dst_scales_raw[s] = sc;
                        continue;
                    }
                }
                if (raw_fp8) {
                    wk.misses.push_back(MissRec{s, ur});
                }
                push_aligned(wk.copies, job.raw_fd, block_align,
                             ur * kRawRowBytes,
                             static_cast<uint32_t>(kRawRowBytes),
                             static_cast<uint32_t>(s * kRawRowBytes));
            }
        }

        if (wk.copies.empty()) return true;
        std::sort(wk.copies.begin(), wk.copies.end(), [](const Ds41EngramPageCopy& a, const Ds41EngramPageCopy& b) {
            if (a.fd != b.fd) return a.fd < b.fd;
            if (a.page_off != b.page_off) return a.page_off < b.page_off;
            return a.src_off < b.src_off;
        });

        const size_t max_blk_slab = std::max<size_t>(1u, std::min<size_t>(256u, kWorkerSlabSz / block_align));
        wk.reqs.reserve(max_blk_slab);
        wk.res.resize(max_blk_slab);

        size_t ci = 0u;
        const size_t nc = wk.copies.size();
        while (ci < nc) {
            wk.reqs.clear();
            wk.copy_pidx.clear();
            const size_t ci_start = ci;
            int      prev_fd   = -1;
            uint64_t prev_poff = ~0ULL;

            while (ci < nc) {
                const Ds41EngramPageCopy& cp = wk.copies[ci];
                const bool is_new = (wk.reqs.empty() || cp.fd != prev_fd || cp.page_off != prev_poff);
                if (is_new) {
                    if (wk.reqs.size() >= max_blk_slab) break;
                    const uint32_t pslot = static_cast<uint32_t>(wk.reqs.size());
                    wk.reqs.push_back(SparkUringReadReq{cp.fd, cp.page_off, block_align, pslot * block_align});
                    prev_fd   = cp.fd;
                    prev_poff = cp.page_off;
                }
                wk.copy_pidx.push_back(static_cast<uint32_t>(wk.reqs.size() - 1u));
                ++ci;
            }

            if (!be_spark_uring_submit_gather(
                    wk.uring, wk.reqs.data(), wk.reqs.size(),
                    wk.slab, kWorkerSlabSz, wk.res.data())) {
                return false;
            }

            const size_t n_sub = ci - ci_start;
            for (size_t k = 0u; k < n_sub; ++k) {
                const Ds41EngramPageCopy& cp = wk.copies[ci_start + k];
                const uint32_t pslot = wk.copy_pidx[k];
                const int32_t  got   = wk.res[pslot];
                if (got < static_cast<int32_t>(cp.src_off + cp.copy_len)) return false;
                memcpy(job.dst_buf + cp.dst_off,
                       wk.slab + static_cast<size_t>(pslot) * block_align + cp.src_off,
                       cp.copy_len);
            }
        }

        if (job.keepalive != nullptr) {
            job.keepalive->notify_activity();
        }

        /* Populate Wave 15C packed FP8 LRU cache on misses (0-ULP verbatim 264B for fmt 1/2;
         * BF16->FP8+F32 quantize+insert for fmt 3 raw_fp8_mode). */
        if (job.packed_layout && use_cache && job.fp8_cache->row_dim() == kPackedRow264) {
            for (const MissRec& mr : wk.misses) {
                const size_t m = mr.slot / kEngramRowsPerTok;
                const size_t h = mr.slot - m * kEngramRowsPerTok;
                const uint32_t dst_w = static_cast<uint32_t>(m * kPackedTokStride + h * kEngramHeadDim);
                const uint32_t dst_s = static_cast<uint32_t>(m * kPackedTokStride + kEngramInDim + h * 8u);
                uint8_t row264[kPackedRow264];
                memcpy(row264,                   job.dst_buf + dst_w, kEngramHeadDim);
                memcpy(row264 + kEngramHeadDim, job.dst_buf + dst_s, 8u);
                const uint64_t key = BeEngramFp8LruCache::make_row_key(job.layer_shard_id, mr.row_idx);
                job.fp8_cache->insert_packed(key, row264, 1.0f);
            }
        } else if (raw_fp8) {
            const bool cache_r256 = use_cache &&
                                    (job.fp8_cache->row_dim() == static_cast<uint32_t>(kEngramHeadDim));
            for (const MissRec& mr : wk.misses) {
                const uint16_t* bf16_row = reinterpret_cast<const uint16_t*>(job.dst_buf + mr.slot * kRawRowBytes);
                uint8_t* dst_fp8 = job.dst_fp8_raw + mr.slot * kEngramHeadDim;
                if (cache_r256) {
                    const uint64_t key = BeEngramFp8LruCache::make_row_key(job.layer_shard_id, mr.row_idx);
                    job.dst_scales_raw[mr.slot] = job.fp8_cache->insert_from_bf16(key, bf16_row, dst_fp8);
                } else {
                    job.dst_scales_raw[mr.slot] = bloodengine::spark::engram_fp8::be_engram_quantize_row_bf16(
                        bf16_row, static_cast<uint32_t>(kEngramHeadDim), BeEngramScaleKind::FP32, dst_fp8);
                }
            }
        }
        return true;
    }

    void worker_loop(int wid) {
        uint64_t my_gen = 0;
        for (;;) {
            Ds41EngramJobSpec job{};
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_work.wait(lk, [&]() { return stop_flag || job_gen != my_gen; });
                if (stop_flag) return;
                my_gen = job_gen;
                job    = cur_job;
            }
            const size_t n_slots = static_cast<size_t>(job.M) * kEngramRowsPerTok;
            const size_t s_lo    = (n_slots * static_cast<size_t>(wid)) / kNumWorkers;
            const size_t s_hi    = (n_slots * static_cast<size_t>(wid + 1)) / kNumWorkers;
            const bool ok = run_worker_slice(workers[wid], job, s_lo, s_hi);
            {
                std::lock_guard<std::mutex> lk(mu);
                if (!ok) job_ok = false;
                if (--workers_pending == 0) {
                    cv_done.notify_one();
                }
            }
        }
    }

    bool init() {
        destroy();
        for (int w = 0; w < kNumWorkers; ++w) {
            void* raw = nullptr;
            if (posix_memalign(&raw, 4096u, kWorkerSlabSz) != 0 || !raw) {
                destroy();
                return false;
            }
            workers[w].slab = static_cast<uint8_t*>(raw);
            (void)workers[w].uring.init(256u, workers[w].slab, kWorkerSlabSz);
        }
        stop_flag = false;
        job_gen   = 0;
        workers_pending = 0;
        job_inflight = false;
        for (int w = 0; w < kNumWorkers; ++w) {
            workers[w].thr = std::thread([this, w]() { worker_loop(w); });
        }
        started = true;
        return true;
    }

    void submit_prefetch(const Ds41EngramJobSpec& job) {
        if (!started) return;
        wait_prefetch();
        {
            std::lock_guard<std::mutex> lk(mu);
            cur_job         = job;
            job_ok          = true;
            workers_pending = kNumWorkers;
            job_inflight    = true;
            ++job_gen;
        }
        cv_work.notify_all();
    }

    bool wait_prefetch() {
        if (!started) return true;
        std::unique_lock<std::mutex> lk(mu);
        if (!job_inflight) return true;
        cv_done.wait(lk, [&]() { return workers_pending == 0; });
        job_inflight = false;
        return job_ok;
    }

    void destroy() {
        if (started) {
            wait_prefetch();
            {
                std::lock_guard<std::mutex> lk(mu);
                stop_flag = true;
            }
            cv_work.notify_all();
            for (int w = 0; w < kNumWorkers; ++w) {
                if (workers[w].thr.joinable()) workers[w].thr.join();
            }
            started = false;
        }
        for (int w = 0; w < kNumWorkers; ++w) {
            workers[w].uring.close();
            if (workers[w].slab) { free(workers[w].slab); workers[w].slab = nullptr; }
            workers[w].copies.clear();
            workers[w].reqs.clear();
            workers[w].res.clear();
            workers[w].copy_pidx.clear();
            workers[w].misses.clear();
        }
    }
};

static inline int ds41_device_sm_count() {
    static int sm_cnt = -1;
    if (sm_cnt < 0) {
        int dev = 0, val = 64;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            (void)cudaDeviceGetAttribute(&val, cudaDevAttrMultiProcessorCount, dev);
        }
        sm_cnt = val;
    }
    return sm_cnt;
}

/* ============================================================================
 * 0c. Wave 10D Cached Blackwell cuBLASLt VEC32_UE8M0 MXFP8 & BF16 GEMM Helpers
 *     Canonical M-independent REDUCTION_SCHEME_NONE algos (+ GB10 autotune).
 * ============================================================================ */
#ifdef BE_HAS_CUBLASLT
struct Ds41LtMxKey {
    int dev, N, K, lda, ldc;
    bool operator==(const Ds41LtMxKey& o) const noexcept {
        return dev == o.dev && N == o.N && K == o.K && lda == o.lda && ldc == o.ldc;
    }
};
struct Ds41LtMxKeyHash {
    size_t operator()(const Ds41LtMxKey& k) const noexcept {
        size_t h = static_cast<size_t>(k.dev) * 2654435761ULL;
        h ^= static_cast<size_t>(k.N)   * 3266489917ULL;
        h ^= static_cast<size_t>(k.K)   * 668265263ULL;
        h ^= static_cast<size_t>(k.lda) * 374761393ULL;
        h ^= static_cast<size_t>(k.ldc) * 1274126177ULL;
        return h;
    }
};
struct Ds41LtBfKey {
    int dev, N, K, out_f32;
    bool operator==(const Ds41LtBfKey& o) const noexcept {
        return dev == o.dev && N == o.N && K == o.K && out_f32 == o.out_f32;
    }
};
struct Ds41LtBfKeyHash {
    size_t operator()(const Ds41LtBfKey& k) const noexcept {
        size_t h = static_cast<size_t>(k.dev)     * 2654435761ULL;
        h ^= static_cast<size_t>(k.N)             * 3266489917ULL;
        h ^= static_cast<size_t>(k.K)             * 668265263ULL;
        h ^= static_cast<size_t>(k.out_f32)       * 374761393ULL;
        return h;
    }
};
struct Ds41LtAlgoEntry {
    bool                 valid = false;
    cublasLtMatmulAlgo_t algo{};
};

static inline std::mutex& ds41_lt_cache_mu() {
    static std::mutex m;
    return m;
}
static inline std::unordered_map<Ds41LtMxKey, Ds41LtAlgoEntry, Ds41LtMxKeyHash>& ds41_lt_mx_cache() {
    static std::unordered_map<Ds41LtMxKey, Ds41LtAlgoEntry, Ds41LtMxKeyHash> c;
    return c;
}
static inline std::unordered_map<Ds41LtBfKey, Ds41LtAlgoEntry, Ds41LtBfKeyHash>& ds41_lt_bf_cache() {
    static std::unordered_map<Ds41LtBfKey, Ds41LtAlgoEntry, Ds41LtBfKeyHash> c;
    return c;
}
static inline std::unordered_map<Ds41LtMxKey, Ds41LtAlgoEntry, Ds41LtMxKeyHash>& ds41_lt_nv4_cache() {
    static std::unordered_map<Ds41LtMxKey, Ds41LtAlgoEntry, Ds41LtMxKeyHash> c;
    return c;
}

static inline bool ds41_cublaslt_bf16(
    cublasLtHandle_t lt, void* ws, size_t ws_bytes,
    const __nv_bfloat16* x, const __nv_bfloat16* w, void* y, bool out_f32,
    int M, int N, int K, cudaStream_t s)
{
    if (!lt || !x || !w || !y || M <= 0 || N <= 0 || K <= 0) return false;
    cublasLtMatmulDesc_t opDesc = nullptr;
    cublasLtMatrixLayout_t aDesc = nullptr, bDesc = nullptr, cDesc = nullptr;
    if (cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_16BF, K, N, K);
    cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_16BF, K, M, K);
    cublasLtMatrixLayoutCreate(&cDesc, out_f32 ? CUDA_R_32F : CUDA_R_16BF, N, M, N);

    int dev = 0;
    (void)cudaGetDevice(&dev);
    const Ds41LtBfKey key{dev, N, K, out_f32 ? 1 : 0};
    Ds41LtAlgoEntry entry{};
    bool found = false;
    {
        std::lock_guard<std::mutex> lk(ds41_lt_cache_mu());
        auto it = ds41_lt_bf_cache().find(key);
        if (it != ds41_lt_bf_cache().end()) { entry = it->second; found = true; }
    }
    if (!found) {
        constexpr int kCanonM = 2048;
        cublasLtMatrixLayout_t bCanon = nullptr, cCanon = nullptr;
        cublasLtMatrixLayoutCreate(&bCanon, CUDA_R_16BF, K, kCanonM, K);
        cublasLtMatrixLayoutCreate(&cCanon, out_f32 ? CUDA_R_32F : CUDA_R_16BF, N, kCanonM, N);
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
        cublasLtMatmulHeuristicResult_t heur{};
        int returned = 0;
        const cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(
            lt, opDesc, aDesc, bCanon, cCanon, cCanon, pref, 1, &heur, &returned);
        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(cCanon);
        cublasLtMatrixLayoutDestroy(bCanon);
        entry.valid = (hst == CUBLAS_STATUS_SUCCESS && returned > 0);
        if (entry.valid) entry.algo = heur.algo;
        std::lock_guard<std::mutex> lk(ds41_lt_cache_mu());
        if (ds41_lt_bf_cache().size() < 4096u) ds41_lt_bf_cache()[key] = entry;
    }

    const float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasLtMatmul(
        lt, opDesc, &alpha, w, aDesc, x, bDesc, &beta, y, cDesc, y, cDesc,
        entry.valid ? &entry.algo : nullptr, ws, ws_bytes, s);
    if (st != CUBLAS_STATUS_SUCCESS) {
        st = cublasLtMatmul(lt, opDesc, &alpha, w, aDesc, x, bDesc, &beta, y, cDesc, y, cDesc,
                            nullptr, ws, ws_bytes, s);
    }
    cublasLtMatrixLayoutDestroy(cDesc);
    cublasLtMatrixLayoutDestroy(bDesc);
    cublasLtMatrixLayoutDestroy(aDesc);
    cublasLtMatmulDescDestroy(opDesc);
    return (st == CUBLAS_STATUS_SUCCESS);
}

static inline bool ds41_cublaslt_mxfp8(
    cublasLtHandle_t lt, void* ws, size_t ws_bytes,
    const uint8_t* x_fp8, const uint8_t* x_sc_swz,
    const uint8_t* w_fp8, const uint8_t* w_sc_swz,
    __nv_bfloat16* y_bf16,
    int M, int N, int K, int lda_stride, int ldc_stride, cudaStream_t s)
{
    if (!lt || !x_fp8 || !x_sc_swz || !w_fp8 || !w_sc_swz || !y_bf16 || M <= 0 || N <= 0 || K <= 0) return false;
    cublasLtMatmulDesc_t opDesc = nullptr;
    cublasLtMatrixLayout_t aDesc = nullptr, bDesc = nullptr, cDesc = nullptr;
    if (cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));

    cublasLtMatmulMatrixScale_t scaleMode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scaleMode, sizeof(scaleMode));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scaleMode, sizeof(scaleMode));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_sc_swz, sizeof(w_sc_swz));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &x_sc_swz, sizeof(x_sc_swz));

    cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_8F_E4M3, K, N, K);
    cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_8F_E4M3, K, M, lda_stride);
    cublasLtMatrixLayoutCreate(&cDesc, CUDA_R_16BF,    N, M, ldc_stride);

    int dev = 0;
    (void)cudaGetDevice(&dev);
    const Ds41LtMxKey key{dev, N, K, lda_stride, ldc_stride};
    Ds41LtAlgoEntry entry{};
    bool found = false;
    {
        std::lock_guard<std::mutex> lk(ds41_lt_cache_mu());
        auto it = ds41_lt_mx_cache().find(key);
        if (it != ds41_lt_mx_cache().end()) { entry = it->second; found = true; }
    }
    if (!found) {
        constexpr int kCanonM = 2048;
        cublasLtMatrixLayout_t bCanon = nullptr, cCanon = nullptr;
        cublasLtMatrixLayoutCreate(&bCanon, CUDA_R_8F_E4M3, K, kCanonM, lda_stride);
        cublasLtMatrixLayoutCreate(&cCanon, CUDA_R_16BF,    N, kCanonM, ldc_stride);
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
        cublasLtMatmulHeuristicResult_t heur{};
        int returned = 0;
        const cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(
            lt, opDesc, aDesc, bCanon, cCanon, cCanon, pref, 1, &heur, &returned);
        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(cCanon);
        cublasLtMatrixLayoutDestroy(bCanon);
        entry.valid = (hst == CUBLAS_STATUS_SUCCESS && returned > 0);
        if (entry.valid) entry.algo = heur.algo;
        std::lock_guard<std::mutex> lk(ds41_lt_cache_mu());
        if (ds41_lt_mx_cache().size() < 4096u) ds41_lt_mx_cache()[key] = entry;
    }

    bool ok = false;
    if (entry.valid) {
        const float alpha = 1.0f, beta = 0.0f;
        ok = (cublasLtMatmul(lt, opDesc, &alpha, w_fp8, aDesc, x_fp8, bDesc, &beta,
                             y_bf16, cDesc, y_bf16, cDesc, &entry.algo, ws, ws_bytes, s) == CUBLAS_STATUS_SUCCESS);
    }
    if (!ok) {
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
        cublasLtMatmulHeuristicResult_t heur{};
        int returned = 0;
        if (cublasLtMatmulAlgoGetHeuristic(lt, opDesc, aDesc, bDesc, cDesc, cDesc, pref, 1, &heur, &returned) == CUBLAS_STATUS_SUCCESS && returned > 0) {
            const float alpha = 1.0f, beta = 0.0f;
            ok = (cublasLtMatmul(lt, opDesc, &alpha, w_fp8, aDesc, x_fp8, bDesc, &beta,
                                 y_bf16, cDesc, y_bf16, cDesc, &heur.algo, ws, ws_bytes, s) == CUBLAS_STATUS_SUCCESS);
        }
        cublasLtMatmulPreferenceDestroy(pref);
    }
    cublasLtMatrixLayoutDestroy(cDesc);
    cublasLtMatrixLayoutDestroy(bDesc);
    cublasLtMatrixLayoutDestroy(aDesc);
    cublasLtMatmulDescDestroy(opDesc);
    return ok;
}

static inline bool ds41_autotune_cublaslt_bf16(
    cublasLtHandle_t lt, void* ws, size_t ws_bytes,
    const __nv_bfloat16* x, const __nv_bfloat16* w, void* y, bool out_f32,
    int tune_m, int N, int K, cudaStream_t s)
{
    if (!lt || !x || !w || !y || tune_m <= 0 || N <= 0 || K <= 0) return false;
    int dev = 0;
    (void)cudaGetDevice(&dev);
    const Ds41LtBfKey key{dev, N, K, out_f32 ? 1 : 0};
    {
        std::lock_guard<std::mutex> lk(ds41_lt_cache_mu());
        if (ds41_lt_bf_cache().find(key) != ds41_lt_bf_cache().end()) return true;
    }
    cublasLtMatmulDesc_t opDesc = nullptr;
    cublasLtMatrixLayout_t aDesc = nullptr, bDesc = nullptr, cDesc = nullptr;
    if (cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_16BF, K, N, K);
    cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_16BF, K, tune_m, K);
    cublasLtMatrixLayoutCreate(&cDesc, out_f32 ? CUDA_R_32F : CUDA_R_16BF, N, tune_m, N);

    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
    cublasLtMatmulHeuristicResult_t heurs[16]{};
    int returned = 0;
    const cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(
        lt, opDesc, aDesc, bDesc, cDesc, cDesc, pref, 16, heurs, &returned);
    cublasLtMatmulPreferenceDestroy(pref);

    Ds41LtAlgoEntry entry{};
    if (hst == CUBLAS_STATUS_SUCCESS && returned > 0) {
        int best_idx = 0;
        const float alpha = 1.0f, beta = 0.0f;
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        if (returned > 1 && cudaEventCreate(&ev0) == cudaSuccess && cudaEventCreate(&ev1) == cudaSuccess) {
            float best_ms = 1e30f;
            for (int ai = 0; ai < returned; ++ai) {
                if (cublasLtMatmul(lt, opDesc, &alpha, w, aDesc, x, bDesc, &beta,
                                   y, cDesc, y, cDesc, &heurs[ai].algo, ws, ws_bytes, s) != CUBLAS_STATUS_SUCCESS) continue;
                if (cudaStreamSynchronize(s) != cudaSuccess) continue;
                float samples[5]{};
                int n_ok = 0;
                for (int r = 0; r < 5; ++r) {
                    cudaEventRecord(ev0, s);
                    const cublasStatus_t s1 = cublasLtMatmul(lt, opDesc, &alpha, w, aDesc, x, bDesc, &beta,
                                                             y, cDesc, y, cDesc, &heurs[ai].algo, ws, ws_bytes, s);
                    const cublasStatus_t s2 = cublasLtMatmul(lt, opDesc, &alpha, w, aDesc, x, bDesc, &beta,
                                                             y, cDesc, y, cDesc, &heurs[ai].algo, ws, ws_bytes, s);
                    cudaEventRecord(ev1, s);
                    if (s1 != CUBLAS_STATUS_SUCCESS || s2 != CUBLAS_STATUS_SUCCESS) break;
                    if (cudaEventSynchronize(ev1) != cudaSuccess) break;
                    float ms = 0.0f;
                    if (cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess && ms > 0.0f) samples[n_ok++] = ms;
                }
                if (n_ok < 5) continue;
                std::sort(samples, samples + 5);
                const float med_ms = samples[2];
                /* Deterministic cross-process tie-break: require >= 5% speedup to displace earlier heuristic! */
                if (best_ms >= 1e29f || med_ms < best_ms * 0.95f) {
                    best_ms  = med_ms;
                    best_idx = ai;
                }
            }
        }
        if (ev0) cudaEventDestroy(ev0);
        if (ev1) cudaEventDestroy(ev1);
        entry.valid = true;
        entry.algo  = heurs[best_idx].algo;
    }
    cublasLtMatrixLayoutDestroy(cDesc);
    cublasLtMatrixLayoutDestroy(bDesc);
    cublasLtMatrixLayoutDestroy(aDesc);
    cublasLtMatmulDescDestroy(opDesc);
    if (entry.valid) {
        std::lock_guard<std::mutex> lk(ds41_lt_cache_mu());
        if (ds41_lt_bf_cache().size() < 4096u) ds41_lt_bf_cache()[key] = entry;
    }
    return entry.valid;
}

static inline bool ds41_autotune_cublaslt_mxfp8(
    cublasLtHandle_t lt, void* ws, size_t ws_bytes,
    const uint8_t* x_fp8, const uint8_t* x_sc_swz,
    const uint8_t* w_fp8, const uint8_t* w_sc_swz,
    __nv_bfloat16* y_bf16,
    int tune_m, int N, int K, int lda_stride, int ldc_stride, cudaStream_t s)
{
    if (!lt || !x_fp8 || !x_sc_swz || !w_fp8 || !w_sc_swz || !y_bf16 || tune_m <= 0 || N <= 0 || K <= 0) return false;
    int dev = 0;
    (void)cudaGetDevice(&dev);
    const Ds41LtMxKey key{dev, N, K, lda_stride, ldc_stride};
    {
        std::lock_guard<std::mutex> lk(ds41_lt_cache_mu());
        if (ds41_lt_mx_cache().find(key) != ds41_lt_mx_cache().end()) return true;
    }
    cublasLtMatmulDesc_t opDesc = nullptr;
    cublasLtMatrixLayout_t aDesc = nullptr, bDesc = nullptr, cDesc = nullptr;
    if (cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    cublasLtMatmulMatrixScale_t scaleMode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scaleMode, sizeof(scaleMode));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scaleMode, sizeof(scaleMode));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_sc_swz, sizeof(w_sc_swz));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &x_sc_swz, sizeof(x_sc_swz));

    cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_8F_E4M3, K, N, K);
    cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_8F_E4M3, K, tune_m, lda_stride);
    cublasLtMatrixLayoutCreate(&cDesc, CUDA_R_16BF,    N, tune_m, ldc_stride);

    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
    cublasLtMatmulHeuristicResult_t heurs[16]{};
    int returned = 0;
    const cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(
        lt, opDesc, aDesc, bDesc, cDesc, cDesc, pref, 16, heurs, &returned);
    cublasLtMatmulPreferenceDestroy(pref);

    Ds41LtAlgoEntry entry{};
    if (hst == CUBLAS_STATUS_SUCCESS && returned > 0) {
        int best_idx = 0;
        const float alpha = 1.0f, beta = 0.0f;
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        if (returned > 1 && cudaEventCreate(&ev0) == cudaSuccess && cudaEventCreate(&ev1) == cudaSuccess) {
            float best_ms = 1e30f;
            for (int ai = 0; ai < returned; ++ai) {
                if (cublasLtMatmul(lt, opDesc, &alpha, w_fp8, aDesc, x_fp8, bDesc, &beta,
                                   y_bf16, cDesc, y_bf16, cDesc, &heurs[ai].algo, ws, ws_bytes, s) != CUBLAS_STATUS_SUCCESS) continue;
                if (cudaStreamSynchronize(s) != cudaSuccess) continue;
                float samples[5]{};
                int n_ok = 0;
                for (int r = 0; r < 5; ++r) {
                    cudaEventRecord(ev0, s);
                    const cublasStatus_t s1 = cublasLtMatmul(lt, opDesc, &alpha, w_fp8, aDesc, x_fp8, bDesc, &beta,
                                                             y_bf16, cDesc, y_bf16, cDesc, &heurs[ai].algo, ws, ws_bytes, s);
                    const cublasStatus_t s2 = cublasLtMatmul(lt, opDesc, &alpha, w_fp8, aDesc, x_fp8, bDesc, &beta,
                                                             y_bf16, cDesc, y_bf16, cDesc, &heurs[ai].algo, ws, ws_bytes, s);
                    cudaEventRecord(ev1, s);
                    if (s1 != CUBLAS_STATUS_SUCCESS || s2 != CUBLAS_STATUS_SUCCESS) break;
                    if (cudaEventSynchronize(ev1) != cudaSuccess) break;
                    float ms = 0.0f;
                    if (cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess && ms > 0.0f) samples[n_ok++] = ms;
                }
                if (n_ok < 5) continue;
                std::sort(samples, samples + 5);
                const float med_ms = samples[2];
                /* Deterministic cross-process tie-break: require >= 5% speedup to displace earlier heuristic! */
                if (best_ms >= 1e29f || med_ms < best_ms * 0.95f) {
                    best_ms  = med_ms;
                    best_idx = ai;
                }
            }
        }
        if (ev0) cudaEventDestroy(ev0);
        if (ev1) cudaEventDestroy(ev1);
        entry.valid = true;
        entry.algo  = heurs[best_idx].algo;
    }
    cublasLtMatrixLayoutDestroy(cDesc);
    cublasLtMatrixLayoutDestroy(bDesc);
    cublasLtMatrixLayoutDestroy(aDesc);
    cublasLtMatmulDescDestroy(opDesc);
    if (entry.valid) {
        std::lock_guard<std::mutex> lk(ds41_lt_cache_mu());
        if (ds41_lt_mx_cache().size() < 4096u) ds41_lt_mx_cache()[key] = entry;
    }
    return entry.valid;
}

/* Blackwell sm_121a 345-TFLOPS NVFP4 (CUDA_R_4F_E2M1 + VEC16_UE4M3) cuBLASLt GEMM + Autotuner. */
static inline bool ds41_cublaslt_nvfp4(
    cublasLtHandle_t lt, void* ws, size_t ws_bytes,
    const uint8_t* x_fp4, const uint8_t* x_sc_swz,
    const uint8_t* w_fp4, const uint8_t* w_sc_swz,
    __nv_bfloat16* y_bf16, float alpha,
    int M, int N, int K, int lda_stride, int ldc_stride, cudaStream_t s)
{
    if (!lt || !x_fp4 || !x_sc_swz || !w_fp4 || !w_sc_swz || !y_bf16 || M <= 0 || N <= 0 || K <= 0) return false;
    cublasLtMatmulDesc_t opDesc = nullptr;
    cublasLtMatrixLayout_t aDesc = nullptr, bDesc = nullptr, cDesc = nullptr;
    if (cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));

    cublasLtMatmulMatrixScale_t scaleMode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scaleMode, sizeof(scaleMode));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scaleMode, sizeof(scaleMode));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_sc_swz, sizeof(w_sc_swz));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &x_sc_swz, sizeof(x_sc_swz));

    cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_4F_E2M1, K, N, K);
    cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_4F_E2M1, K, M, lda_stride);
    cublasLtMatrixLayoutCreate(&cDesc, CUDA_R_16BF,    N, M, ldc_stride);

    int dev = 0;
    (void)cudaGetDevice(&dev);
    const Ds41LtMxKey key{dev, N, K, lda_stride, ldc_stride};
    Ds41LtAlgoEntry entry{};
    bool found = false;
    {
        std::lock_guard<std::mutex> lk(ds41_lt_cache_mu());
        auto it = ds41_lt_nv4_cache().find(key);
        if (it != ds41_lt_nv4_cache().end()) { entry = it->second; found = true; }
    }
    if (!found) {
        constexpr int kCanonM = 4096;
        cublasLtMatrixLayout_t bCanon = nullptr, cCanon = nullptr;
        cublasLtMatrixLayoutCreate(&bCanon, CUDA_R_4F_E2M1, K, kCanonM, lda_stride);
        cublasLtMatrixLayoutCreate(&cCanon, CUDA_R_16BF,    N, kCanonM, ldc_stride);
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
        const uint32_t red_mask = CUBLASLT_REDUCTION_SCHEME_NONE;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &red_mask, sizeof(red_mask));
        cublasLtMatmulHeuristicResult_t heur{};
        int returned = 0;
        const cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(
            lt, opDesc, aDesc, bCanon, cCanon, cCanon, pref, 1, &heur, &returned);
        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(cCanon);
        cublasLtMatrixLayoutDestroy(bCanon);
        entry.valid = (hst == CUBLAS_STATUS_SUCCESS && returned > 0);
        if (entry.valid) entry.algo = heur.algo;
        std::lock_guard<std::mutex> lk(ds41_lt_cache_mu());
        if (ds41_lt_nv4_cache().size() < 4096u) ds41_lt_nv4_cache()[key] = entry;
    }

    const float beta = 0.0f;
    bool ok = false;
    if (entry.valid) {
        ok = (cublasLtMatmul(lt, opDesc, &alpha, w_fp4, aDesc, x_fp4, bDesc, &beta,
                             y_bf16, cDesc, y_bf16, cDesc, &entry.algo, ws, ws_bytes, s) == CUBLAS_STATUS_SUCCESS);
    }
    if (!ok) {
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
        const uint32_t red_mask = CUBLASLT_REDUCTION_SCHEME_NONE;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &red_mask, sizeof(red_mask));
        cublasLtMatmulHeuristicResult_t heur{};
        int returned = 0;
        if (cublasLtMatmulAlgoGetHeuristic(lt, opDesc, aDesc, bDesc, cDesc, cDesc, pref, 1, &heur, &returned) == CUBLAS_STATUS_SUCCESS && returned > 0) {
            ok = (cublasLtMatmul(lt, opDesc, &alpha, w_fp4, aDesc, x_fp4, bDesc, &beta,
                                 y_bf16, cDesc, y_bf16, cDesc, &heur.algo, ws, ws_bytes, s) == CUBLAS_STATUS_SUCCESS);
        }
        cublasLtMatmulPreferenceDestroy(pref);
    }
    cublasLtMatrixLayoutDestroy(cDesc);
    cublasLtMatrixLayoutDestroy(bDesc);
    cublasLtMatrixLayoutDestroy(aDesc);
    cublasLtMatmulDescDestroy(opDesc);
    return ok;
}

static inline bool ds41_autotune_cublaslt_nvfp4(
    cublasLtHandle_t lt, void* ws, size_t ws_bytes,
    const uint8_t* x_fp4, const uint8_t* x_sc_swz,
    const uint8_t* w_fp4, const uint8_t* w_sc_swz,
    __nv_bfloat16* y_bf16,
    int tune_m, int N, int K, int lda_stride, int ldc_stride, cudaStream_t s)
{
    if (!lt || !x_fp4 || !x_sc_swz || !w_fp4 || !w_sc_swz || !y_bf16 || tune_m <= 0 || N <= 0 || K <= 0) return false;
    int dev = 0;
    (void)cudaGetDevice(&dev);
    const Ds41LtMxKey key{dev, N, K, lda_stride, ldc_stride};
    {
        std::lock_guard<std::mutex> lk(ds41_lt_cache_mu());
        if (ds41_lt_nv4_cache().find(key) != ds41_lt_nv4_cache().end()) return true;
    }
    cublasLtMatmulDesc_t opDesc = nullptr;
    cublasLtMatrixLayout_t aDesc = nullptr, bDesc = nullptr, cDesc = nullptr;
    if (cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    cublasLtMatmulMatrixScale_t scaleMode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scaleMode, sizeof(scaleMode));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scaleMode, sizeof(scaleMode));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_sc_swz, sizeof(w_sc_swz));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &x_sc_swz, sizeof(x_sc_swz));

    cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_4F_E2M1, K, N, K);
    cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_4F_E2M1, K, tune_m, lda_stride);
    cublasLtMatrixLayoutCreate(&cDesc, CUDA_R_16BF,    N, tune_m, ldc_stride);

    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
    const uint32_t red_mask = CUBLASLT_REDUCTION_SCHEME_NONE;
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &red_mask, sizeof(red_mask));
    cublasLtMatmulHeuristicResult_t heurs[16]{};
    int returned = 0;
    const cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(
        lt, opDesc, aDesc, bDesc, cDesc, cDesc, pref, 16, heurs, &returned);
    cublasLtMatmulPreferenceDestroy(pref);

    Ds41LtAlgoEntry entry{};
    if (hst == CUBLAS_STATUS_SUCCESS && returned > 0) {
        int best_idx = 0;
        const float alpha = 1.0f, beta = 0.0f;
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        if (returned > 1 && cudaEventCreate(&ev0) == cudaSuccess && cudaEventCreate(&ev1) == cudaSuccess) {
            float best_ms = 1e30f;
            for (int ai = 0; ai < returned; ++ai) {
                if (cublasLtMatmul(lt, opDesc, &alpha, w_fp4, aDesc, x_fp4, bDesc, &beta,
                                   y_bf16, cDesc, y_bf16, cDesc, &heurs[ai].algo, ws, ws_bytes, s) != CUBLAS_STATUS_SUCCESS) continue;
                if (cudaStreamSynchronize(s) != cudaSuccess) continue;
                float samples[5]{};
                int n_ok = 0;
                for (int r = 0; r < 5; ++r) {
                    cudaEventRecord(ev0, s);
                    const cublasStatus_t s1 = cublasLtMatmul(lt, opDesc, &alpha, w_fp4, aDesc, x_fp4, bDesc, &beta,
                                                             y_bf16, cDesc, y_bf16, cDesc, &heurs[ai].algo, ws, ws_bytes, s);
                    const cublasStatus_t s2 = cublasLtMatmul(lt, opDesc, &alpha, w_fp4, aDesc, x_fp4, bDesc, &beta,
                                                             y_bf16, cDesc, y_bf16, cDesc, &heurs[ai].algo, ws, ws_bytes, s);
                    cudaEventRecord(ev1, s);
                    if (s1 != CUBLAS_STATUS_SUCCESS || s2 != CUBLAS_STATUS_SUCCESS) break;
                    if (cudaEventSynchronize(ev1) != cudaSuccess) break;
                    float ms = 0.0f;
                    if (cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess && ms > 0.0f) samples[n_ok++] = ms;
                }
                if (n_ok < 5) continue;
                std::sort(samples, samples + 5);
                const float med_ms = samples[2];
                if (best_ms >= 1e29f || med_ms < best_ms * 0.95f) {
                    best_ms  = med_ms;
                    best_idx = ai;
                }
            }
        }
        if (ev0) cudaEventDestroy(ev0);
        if (ev1) cudaEventDestroy(ev1);
        entry.valid = true;
        entry.algo  = heurs[best_idx].algo;
    }
    cublasLtMatrixLayoutDestroy(cDesc);
    cublasLtMatrixLayoutDestroy(bDesc);
    cublasLtMatrixLayoutDestroy(aDesc);
    cublasLtMatmulDescDestroy(opDesc);
    if (entry.valid) {
        std::lock_guard<std::mutex> lk(ds41_lt_cache_mu());
        if (ds41_lt_nv4_cache().size() < 4096u) ds41_lt_nv4_cache()[key] = entry;
    }
    return entry.valid;
}
#endif

static inline bool ds41_build_nvfp4_from_mxfp8_gpu(
    const uint8_t* w_fp8, const uint8_t* sc_raw,
    uint8_t* out_w, uint8_t* out_sc_swz,
    int N, int K, unsigned int* d_amax_u32, float& out_gscale, cudaStream_t s)
{
    using namespace bloodengine::spark::ds41;
    if (!w_fp8 || !sc_raw || !out_w || !out_sc_swz || !d_amax_u32 || N <= 0 || K <= 0 || (K & 31) != 0) return false;
    cudaMemsetAsync(d_amax_u32, 0, sizeof(unsigned int), s);
    const size_t tot_blks32 = static_cast<size_t>(N) * static_cast<size_t>(K >> 5);
    const unsigned g_am = static_cast<unsigned>(std::min<size_t>(1024ULL, (tot_blks32 + 255ULL) / 256ULL));
    ds41_rt_pdl(s, dim3(std::max(1u, g_am)), dim3(256u), 0u, k_ds41_mxfp8_weight_amax,
                w_fp8, sc_raw, N, K, d_amax_u32);
    unsigned int h_amax_u32 = 0u;
    if (cudaMemcpyAsync(&h_amax_u32, d_amax_u32, sizeof(unsigned int), cudaMemcpyDeviceToHost, s) != cudaSuccess ||
        cudaStreamSynchronize(s) != cudaSuccess) {
        return false;
    }
    float amax = 0.0f;
    memcpy(&amax, &h_amax_u32, sizeof(float));
    const float gscale = std::max(amax / (6.0f * 448.0f), 1.0f / 65536.0f);
    out_gscale = gscale;
    const int n_pad   = (N + 127) & ~127;
    const int kb16    = K >> 4;
    const int kb16_p  = (kb16 + 3) & ~3;
    const size_t thrs = static_cast<size_t>(n_pad) * static_cast<size_t>(kb16_p) * 2ULL;
    const unsigned g_b = static_cast<unsigned>((thrs + 255ULL) / 256ULL);
    ds41_rt_pdl(s, dim3(g_b), dim3(256u), 0u, k_ds41_build_nvfp4_from_mxfp8,
                w_fp8, sc_raw, out_w, out_sc_swz, N, K, n_pad, kb16, kb16_p, gscale);
    return true;
}

/* ============================================================================
 * 1. Lightweight Zero-Spill Runtime Helper Kernels
 * ============================================================================ */

static __global__ __launch_bounds__(256, 4) void k_ds41_rt_gather_grp_bf16_to_f32(
    const __nv_bfloat16* __restrict__ src, /* [M, G, K] */
    float*               __restrict__ dst, /* [M, K] */
    uint32_t M, uint32_t G, uint32_t g, uint32_t K)
{
    DS41_PDL_ENTRY();
    const uint32_t m = blockIdx.y;
    const uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
    if (m < M && k < K) {
        const __nv_bfloat16* sr = src + (static_cast<size_t>(m) * G + g) * K;
        dst[static_cast<size_t>(m) * K + k] = __bfloat162float(__ldg(sr + k));
    }
    DS41_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4) void k_ds41_rt_scatter_grp_f32(
    const float* __restrict__ src, /* [M, R] */
    float*       __restrict__ dst, /* [M, G, R] */
    uint32_t M, uint32_t G, uint32_t g, uint32_t R)
{
    DS41_PDL_ENTRY();
    const uint32_t m = blockIdx.y;
    const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (m < M && r < R) {
        float* dr = dst + (static_cast<size_t>(m) * G + g) * R;
        dr[r] = src[static_cast<size_t>(m) * R + r];
    }
    DS41_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4) void k_ds41_rt_f16_to_bf16(
    const __half*  __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    size_t n)
{
    DS41_PDL_ENTRY();
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __float2bfloat16_rn(__half2float(src[i]));
    }
    DS41_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4) void k_ds41_rt_embed_mxfp8(
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ scales,
    const int32_t* __restrict__ ids,
    float*         __restrict__ out,
    uint32_t M, uint32_t H, float emb_scale)
{
    DS41_PDL_ENTRY();
    const uint32_t m = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (m < M && c < H) {
        const size_t tok = static_cast<size_t>(ids[m]);
        const uint32_t gpr = H >> 5u;
        const float sc = ds41_ue8m0_to_f32(__ldg(&scales[tok * gpr + (c >> 5u)]));
        const float v  = ds41_fp8_e4m3_to_f32(__ldg(&w[tok * H + c]));
        out[static_cast<size_t>(m) * H + c] = v * sc * emb_scale;
    }
    DS41_PDL_TAIL();
}

/* Resident VRAM Engram gather: [M * 24] rows of 256 BF16 each -> [M, 6144] BF16.
 * Grid: dim3(M * 24), Block: 256 (1 CTA per head slot, 1 thread per BF16 dim). */
static __global__ __launch_bounds__(256, 4) void k_ds41_rt_engram_vram_gather(
    const __nv_bfloat16* __restrict__ table, /* [total_rows, 256] */
    const int64_t*       __restrict__ rows,  /* [n_slots] */
    __nv_bfloat16*       __restrict__ out,   /* [n_slots, 256] */
    uint32_t n_slots, uint64_t total_rows)
{
    DS41_PDL_ENTRY();
    const uint32_t slot = blockIdx.x;
    const uint32_t d    = threadIdx.x;
    if (slot < n_slots && d < static_cast<uint32_t>(kEngramHeadDim)) {
        const int64_t r = rows[slot];
        __nv_bfloat16 v = __float2bfloat16_rn(0.0f);
        if (r >= 0 && static_cast<uint64_t>(r) < total_rows) {
            v = __ldg(table + static_cast<size_t>(r) * kEngramHeadDim + d);
        }
        out[static_cast<size_t>(slot) * kEngramHeadDim + d] = v;
    }
    DS41_PDL_TAIL();
}

/* Wave 15C: Unpack [n_slots, 256] FP8-E4M3 + [n_slots] FP32 row scales -> [n_slots, 256] BF16.
 * Grid: dim3(n_slots), Block: 64 (4 coalesced bytes/thread, zero SMEM, zero __half2, strict PDL). */
static __global__ __launch_bounds__(64, 8) void k_ds41_rt_engram_fp8_rowscale_to_bf16(
    const uint8_t* __restrict__ fp8_rows,   /* [n_slots, 256] */
    const float*   __restrict__ row_scales, /* [n_slots] */
    __nv_bfloat16* __restrict__ out_bf16,   /* [n_slots, 256] */
    uint32_t n_slots)
{
    BE_PDL_ENTRY();
    const uint32_t slot = blockIdx.x;
    const uint32_t t    = threadIdx.x;
    if (slot < n_slots && t < 64u) {
        const float sc = __ldg(row_scales + slot);
        const uint32_t pack4 = __ldg(
            reinterpret_cast<const uint32_t*>(fp8_rows + static_cast<size_t>(slot) * kEngramHeadDim) + t);
        const float2 p01 = bloodengine::spark::engram_fp8::dev_fp8_e4m3x2_to_f32x2(
            static_cast<uint16_t>(pack4 & 0xFFFFu));
        const float2 p23 = bloodengine::spark::engram_fp8::dev_fp8_e4m3x2_to_f32x2(
            static_cast<uint16_t>(pack4 >> 16u));
        uint2 out2;
        out2.x = ds41_pack_bf16x2(__float2bfloat16(p01.x * sc), __float2bfloat16(p01.y * sc));
        out2.y = ds41_pack_bf16x2(__float2bfloat16(p23.x * sc), __float2bfloat16(p23.y * sc));
        reinterpret_cast<uint2*>(out_bf16 + static_cast<size_t>(slot) * kEngramHeadDim)[t] = out2;
    }
    __syncthreads();
    BE_PDL_TAIL();
}

static __device__ __forceinline__ void ds41_rt_engram_accum_u32(
    uint32_t hu, uint32_t ku, uint32_t qu, uint32_t wu,
    float& h_sq, float& k_sq, float& dot)
{
    const float h0 = __uint_as_float(hu << 16);
    const float h1 = __uint_as_float(hu & 0xffff0000u);
    const float k0 = __uint_as_float(ku << 16);
    const float k1 = __uint_as_float(ku & 0xffff0000u);
    const float w0 = __uint_as_float(qu << 16)         * __uint_as_float(wu << 16);
    const float w1 = __uint_as_float(qu & 0xffff0000u) * __uint_as_float(wu & 0xffff0000u);
    h_sq = fmaf(h0, h0, fmaf(h1, h1, h_sq));
    k_sq = fmaf(k0, k0, fmaf(k1, k1, k_sq));
    dot  = fmaf(h0 * w0, k0, fmaf(h1 * w1, k1, dot));
}

static __device__ __forceinline__ void ds41_rt_engram_upd4(
    uint4* dst4, int i, float gate,
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7)
{
    const uint4 hv = dst4[i];
    uint4 ov;
    ov.x = ds41_pack_bf16x2(
        __float2bfloat16(fmaf(gate, v0, __uint_as_float(hv.x << 16))),
        __float2bfloat16(fmaf(gate, v1, __uint_as_float(hv.x & 0xffff0000u))));
    ov.y = ds41_pack_bf16x2(
        __float2bfloat16(fmaf(gate, v2, __uint_as_float(hv.y << 16))),
        __float2bfloat16(fmaf(gate, v3, __uint_as_float(hv.y & 0xffff0000u))));
    ov.z = ds41_pack_bf16x2(
        __float2bfloat16(fmaf(gate, v4, __uint_as_float(hv.z << 16))),
        __float2bfloat16(fmaf(gate, v5, __uint_as_float(hv.z & 0xffff0000u))));
    ov.w = ds41_pack_bf16x2(
        __float2bfloat16(fmaf(gate, v6, __uint_as_float(hv.w << 16))),
        __float2bfloat16(fmaf(gate, v7, __uint_as_float(hv.w & 0xffff0000u))));
    dst4[i] = ov;
}

/* Wave 15C: Merged 384-Thread (4 streams x 3 warps) Single-CTA-Per-Token PDL DS4.1 Engram Gate
 * + Residual Add. Exact DS4.1 FP64-RMS signed-sqrt-sigmoid math via `be_apply_gate_act`, 4x fewer
 * CTAs, and 1x single-read of `val[m, 0..D-1]` shared across all 4 mHC streams (0 spills, 0 stack).
 * Grid: dim3(M), Block: 384. */
static __global__ __launch_bounds__(384, 2) void k_ds41_rt_engram_merged_4stream_gate_pdl(
    const __nv_bfloat16* __restrict__ kv_proj, /* [M, 5, D] (k0..k3, val) */
    __nv_bfloat16*       __restrict__ h4,      /* [M, 4, D] updated in-place */
    const __nv_bfloat16* __restrict__ q_w,     /* [4, D] */
    const __nv_bfloat16* __restrict__ k_w,     /* [4, D] */
    const uint8_t*       __restrict__ is_img,  /* nullable [M]: nonzero => skip token */
    int M, int D,
    const Ds41GraphStepMeta* __restrict__ d_meta)
{
    BE_PDL_ENTRY();
    __shared__ float s_red[4][3][3]; /* 144 B: 4 streams x 3 warps x {h_sq, k_sq, dot} */
    __shared__ float s_gate[4];      /*  16 B: 4 stream gates */

    const int m = static_cast<int>(blockIdx.x);
    const bool skip_img = (m < M) && (is_img != nullptr) &&
                          (d_meta == nullptr || d_meta->any_img != 0) && (is_img[m] != 0u);
    if (m < M && D > 0 && !skip_img) {
        const uint32_t tid   = threadIdx.x;        /* 0..383 */
        const uint32_t s     = tid / 96u;          /* 0..3 */
        const uint32_t ltid  = tid - s * 96u;      /* 0..95 */
        const uint32_t lwarp = ltid >> 5u;         /* 0..2 */
        const uint32_t lane  = ltid & 31u;         /* 0..31 */

        __nv_bfloat16*       hm = h4      + static_cast<size_t>(m) * (static_cast<size_t>(kHcMult) * D);
        const __nv_bfloat16* hs = hm      + static_cast<size_t>(s) * D;
        const __nv_bfloat16* ks = kv_proj + (static_cast<size_t>(m) * 5u + s) * D;
        const __nv_bfloat16* qw = q_w     + static_cast<size_t>(s) * D;
        const __nv_bfloat16* kw = k_w     + static_cast<size_t>(s) * D;

        float h_sq = 0.0f, k_sq = 0.0f, dot = 0.0f;
        if ((D & 7) == 0) {
            const int D8 = D >> 3;
            const uint4* hs4 = reinterpret_cast<const uint4*>(hs);
            const uint4* ks4 = reinterpret_cast<const uint4*>(ks);
            const uint4* qw4 = reinterpret_cast<const uint4*>(qw);
            const uint4* kw4 = reinterpret_cast<const uint4*>(kw);
            for (int i = static_cast<int>(ltid); i < D8; i += 96) {
                const uint4 hv = __ldg(hs4 + i);
                const uint4 kv = __ldg(ks4 + i);
                const uint4 qv = __ldg(qw4 + i);
                const uint4 wv = __ldg(kw4 + i);
                ds41_rt_engram_accum_u32(hv.x, kv.x, qv.x, wv.x, h_sq, k_sq, dot);
                ds41_rt_engram_accum_u32(hv.y, kv.y, qv.y, wv.y, h_sq, k_sq, dot);
                ds41_rt_engram_accum_u32(hv.z, kv.z, qv.z, wv.z, h_sq, k_sq, dot);
                ds41_rt_engram_accum_u32(hv.w, kv.w, qv.w, wv.w, h_sq, k_sq, dot);
            }
        } else {
            for (int d = static_cast<int>(ltid); d < D; d += 96) {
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
        if (lane == 0u) {
            s_red[s][lwarp][0] = h_sq;
            s_red[s][lwarp][1] = k_sq;
            s_red[s][lwarp][2] = dot;
        }
        __syncthreads();

        if (tid < 4u) {
            const float th = (s_red[tid][0][0] + s_red[tid][1][0]) + s_red[tid][2][0];
            const float tk = (s_red[tid][0][1] + s_red[tid][1][1]) + s_red[tid][2][1];
            const float td = (s_red[tid][0][2] + s_red[tid][1][2]) + s_red[tid][2][2];
            const double inv_rms_h = 1.0 / sqrt(static_cast<double>(th) / static_cast<double>(D) + static_cast<double>(kRmsEps));
            const double inv_rms_k = 1.0 / sqrt(static_cast<double>(tk) / static_cast<double>(D) + static_cast<double>(kRmsEps));
            const double d_sc_d    = static_cast<double>(td) * (inv_rms_h * inv_rms_k) / sqrt(static_cast<double>(D));
            s_gate[tid] = bloodengine::spark::engram_fp8::be_apply_gate_act(
                static_cast<float>(d_sc_d),
                bloodengine::spark::engram_fp8::BeEngramGateAct::SIGNED_SQRT_SIGMOID);
        }
        __syncthreads();

        const float g0 = s_gate[0];
        const float g1 = s_gate[1];
        const float g2 = s_gate[2];
        const float g3 = s_gate[3];
        const __nv_bfloat16* val = kv_proj + (static_cast<size_t>(m) * 5u + 4u) * D;

        if ((D & 7) == 0) {
            const int D8 = D >> 3;
            const uint4* val4 = reinterpret_cast<const uint4*>(val);
            uint4* h0_4 = reinterpret_cast<uint4*>(hm + static_cast<size_t>(0) * D);
            uint4* h1_4 = reinterpret_cast<uint4*>(hm + static_cast<size_t>(1) * D);
            uint4* h2_4 = reinterpret_cast<uint4*>(hm + static_cast<size_t>(2) * D);
            uint4* h3_4 = reinterpret_cast<uint4*>(hm + static_cast<size_t>(3) * D);
            for (int i = static_cast<int>(tid); i < D8; i += 384) {
                const uint4 vv = __ldg(val4 + i);
                const float v0 = __uint_as_float(vv.x << 16);
                const float v1 = __uint_as_float(vv.x & 0xffff0000u);
                const float v2 = __uint_as_float(vv.y << 16);
                const float v3 = __uint_as_float(vv.y & 0xffff0000u);
                const float v4 = __uint_as_float(vv.z << 16);
                const float v5 = __uint_as_float(vv.z & 0xffff0000u);
                const float v6 = __uint_as_float(vv.w << 16);
                const float v7 = __uint_as_float(vv.w & 0xffff0000u);
                ds41_rt_engram_upd4(h0_4, i, g0, v0, v1, v2, v3, v4, v5, v6, v7);
                ds41_rt_engram_upd4(h1_4, i, g1, v0, v1, v2, v3, v4, v5, v6, v7);
                ds41_rt_engram_upd4(h2_4, i, g2, v0, v1, v2, v3, v4, v5, v6, v7);
                ds41_rt_engram_upd4(h3_4, i, g3, v0, v1, v2, v3, v4, v5, v6, v7);
            }
        } else {
            for (int d = static_cast<int>(tid); d < D; d += 384) {
                const float vv = __bfloat162float(__ldg(val + d));
                hm[static_cast<size_t>(0) * D + d] = __float2bfloat16(fmaf(g0, vv, __bfloat162float(hm[static_cast<size_t>(0) * D + d])));
                hm[static_cast<size_t>(1) * D + d] = __float2bfloat16(fmaf(g1, vv, __bfloat162float(hm[static_cast<size_t>(1) * D + d])));
                hm[static_cast<size_t>(2) * D + d] = __float2bfloat16(fmaf(g2, vv, __bfloat162float(hm[static_cast<size_t>(2) * D + d])));
                hm[static_cast<size_t>(3) * D + d] = __float2bfloat16(fmaf(g3, vv, __bfloat162float(hm[static_cast<size_t>(3) * D + d])));
            }
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* Wave 15A: DS4.1 Ratio=2 / Ratio=1 KV Compressor -> FP32 Stage + Slot IDs + 68B FP4 Indexer Keys.
 * Feeds directly into `bloodengine::spark::int4_mla_kv::launch_mla_wht_mse_int4_kv_write` (WHT-H128).
 * Strict single-exit PDL, 0 spills, 0 stack, CUDA-Graph safe via `d_meta`. Grid: dim3(max_nout), Block: 256. */
template <int RATIO>
static __global__ __launch_bounds__(256, 4) void k_ds41_rt_kv_compress_stage_int4_f32(
    const __nv_bfloat16* __restrict__ ckv_in,            /* [M, 512] */
    const __nv_bfloat16* __restrict__ cgate_in,          /* [M, 512] (RATIO==2 only) */
    const float*         __restrict__ carry_ckv,         /* nullable [512] */
    const float*         __restrict__ carry_cgate,       /* nullable [512] */
    const __nv_bfloat16* __restrict__ comp_norm,         /* [512] */
    const __nv_bfloat16* __restrict__ idx_wk,            /* nullable [128, 512] */
    const __nv_bfloat16* __restrict__ idx_k_norm,        /* nullable [128] */
    const float*         __restrict__ yarn_inv_freq,     /* [32] */
    float*               __restrict__ out_ckv_stage_f32, /* [max_nout, 512] */
    int32_t*             __restrict__ out_slot_ids,      /* [max_nout] */
    uint8_t*             __restrict__ out_ik_fp4,        /* nullable [cap, 68] pool base */
    int comp_start, int has_carry, int n_out, int max_nout,
    const Ds41GraphStepMeta* __restrict__ d_meta,
    int kv_src_idx)
{
    BE_PDL_ENTRY();
    __shared__ float s_kv[kHeadDim];
    __shared__ float s_ik[kIndexHeadDim];
    __shared__ float s_w[8];

    const bool use_meta = (d_meta != nullptr && kv_src_idx >= 0);
    const int eff_cs    = use_meta ? d_meta->kv_comp_start[kv_src_idx] : comp_start;
    const int eff_hc    = use_meta ? d_meta->kv_in_carry[kv_src_idx]   : has_carry;
    const int eff_nout  = use_meta ? d_meta->kv_n_out[kv_src_idx]      : n_out;
    const int o         = static_cast<int>(blockIdx.x);
    const int tid       = static_cast<int>(threadIdx.x);

    if (o < max_nout && tid == 0) {
        out_slot_ids[o] = (o < eff_nout) ? (eff_cs + o) : -1;
    }

    if (o < eff_nout) {
        const int warp = tid >> 5;
        const int lane = tid & 31;

        float sq_kv = 0.0f;
        if constexpr (RATIO == 2) {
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
                sq_kv = fmaf(pooled, pooled, sq_kv);
            }
        } else {
            (void)cgate_in;
            (void)carry_ckv;
            (void)carry_cgate;
            (void)eff_hc;
            const __nv_bfloat16* src = ckv_in + static_cast<size_t>(o) * kHeadDim;
            for (int d = tid; d < kHeadDim; d += 256) {
                const float v = __bfloat162float(src[d]);
                s_kv[d] = v;
                sq_kv = fmaf(v, v, sq_kv);
            }
        }

        /* 1. RMSNorm(comp_norm, 1e-20f) */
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
            s_kv[d] = __bfloat162float(__float2bfloat16(
                s_kv[d] * rsq_kv * __bfloat162float(__ldg(comp_norm + d))));
        }
        __syncthreads();

        /* 2. Indexer Key projection from PRE-RoPE comp_latent */
        const bool do_ik = (idx_wk != nullptr) && (out_ik_fp4 != nullptr);
        if (do_ik) {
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

        /* 3. Trailing-64 YaRN RoPE at rope_pos = (eff_cs + o) * RATIO */
        const int dst_slot = eff_cs + o;
        const int rope_pos = dst_slot * RATIO;
        if (tid < kRopeHalfDim) {
            const double ang = static_cast<double>(rope_pos) * static_cast<double>(yarn_inv_freq[tid]);
            double sd = 0.0, cd = 0.0;
            ds41_sincos_exact_nostack(ang, &sd, &cd);
            const float cos_v = static_cast<float>(cd);
            const float sin_v = static_cast<float>(sd);
            {
                const int j = (kHeadDim - kQkRopeHeadDim) + tid * 2;
                const float a = s_kv[j], b = s_kv[j + 1];
                s_kv[j]     = a * cos_v - b * sin_v;
                s_kv[j + 1] = a * sin_v + b * cos_v;
            }
            if (do_ik) {
                const int j = (kIndexHeadDim - kQkRopeHeadDim) + tid * 2;
                const float a = s_ik[j], b = s_ik[j + 1];
                s_ik[j]     = a * cos_v - b * sin_v;
                s_ik[j + 1] = a * sin_v + b * cos_v;
            }
        }
        __syncthreads();

        /* 4. Emit staged FP32 compressed latent for `launch_mla_wht_mse_int4_kv_write` */
        float* dst_f32 = out_ckv_stage_f32 + static_cast<size_t>(o) * kHeadDim;
        dst_f32[tid]       = s_kv[tid];
        dst_f32[tid + 256] = s_kv[tid + 256];

        /* 5. Emit 68B FP4 E2M1 + UE8M0 indexer key at pool slot `dst_slot` */
        if (do_ik && tid >= 32 && tid < 36) {
            uint8_t* ik_dst = out_ik_fp4 + static_cast<size_t>(dst_slot) * kIndexKeyBytes;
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
    __syncthreads();
    BE_PDL_TAIL();
}

/* Wave 15A: Exact Joint SWA-128 + Virtual `attn_sink` + Compressed INT4 MLA Log-Sum-Exp Merge
 * + Fused Inverse Trailing-64 RoPE (-sin). Combines `launch_mla_int4_splitkv`'s normalized
 * output `comp_o_f32` and per-split `(split_m, split_l)` with lossless BF16 SWA-128 and virtual
 * zero-V sink in a single exact unified softmax!
 * Grid: dim3(H_loc, chunk_M), Block: 256. Strict single-exit PDL, 0 spills, 0 stack, Law-7 0-ULP! */
static __global__ __launch_bounds__(256, 4) void k_ds41_rt_int4_joint_swa_merge_invrope(
    const __nv_bfloat16* __restrict__ q_bf16,      /* [batch_M, H_loc, 512] */
    const __nv_bfloat16* __restrict__ kv_swa,      /* [128, 512] ring */
    const __nv_bfloat16* __restrict__ kv_swa_cur,  /* [batch_M, 512] current batch K=V */
    const float*         __restrict__ attn_sink,   /* [H_loc] */
    const float*         __restrict__ inv_freq,    /* nullable [32] */
    const float*         __restrict__ comp_o_f32,  /* [chunk_M, H_loc, 512] */
    const float*         __restrict__ split_m,     /* [chunk_M, H_loc, n_splits] */
    const float*         __restrict__ split_l,     /* [chunk_M, H_loc, n_splits] */
    __nv_bfloat16*       __restrict__ out_bf16,    /* [batch_M, H_loc, 512] */
    int batch_start_pos, int batch_M, int m_offset, int chunk_M, int H_loc, int n_splits,
    const Ds41GraphStepMeta* __restrict__ d_meta)
{
    BE_PDL_ENTRY();
    constexpr int BK = 16;
    union alignas(16) SwaBuf {
        __nv_bfloat16 k[BK][kHeadDim]; /* 16,384 B */
        float         out[kHeadDim];   /*  2,048 B (reused in epilogue) */
    };
    __shared__ SwaBuf  s_buf;
    __shared__ float   s_wsum[BK][8];  /*    512 B */
    __shared__ float   s_w[BK];        /*     64 B */
    __shared__ uint8_t s_valid[BK];    /*     16 B */
    __shared__ float   s_alpha;
    __shared__ float   s_mmax;
    __shared__ float   s_lsum;
    __shared__ float   s_swa_scale;
    __shared__ float   s_comp_scale;

    const int h     = static_cast<int>(blockIdx.x);
    const int m_loc = static_cast<int>(blockIdx.y);
    if (h < H_loc && m_loc < chunk_M) {
        const int tid      = static_cast<int>(threadIdx.x);
        const int warp     = tid >> 5;
        const int lane     = tid & 31;
        const int eff_sp   = (d_meta != nullptr) ? d_meta->start_pos : batch_start_pos;
        const int m_global = m_offset + m_loc;
        const int q_pos    = eff_sp + m_global;

        const __nv_bfloat16* q_mh = q_bf16 + (static_cast<size_t>(m_global) * H_loc + h) * kHeadDim;
        const float q0 = __bfloat162float(__ldg(q_mh + tid));
        const float q1 = __bfloat162float(__ldg(q_mh + tid + 256));

        float o0 = 0.0f;
        float o1 = 0.0f;
        if (tid == 0) {
            s_mmax = attn_sink[h];
            s_lsum = 1.0f;
        }
        __syncthreads();

        /* 1. SWA-128 window [max(0, q_pos - 127) .. q_pos] + virtual zero-V sink */
        if (kv_swa != nullptr && q_pos >= 0) {
            const int win_lo  = (q_pos >= kSwaWindow) ? (q_pos - kSwaWindow + 1) : 0;
            const int win_cnt = q_pos - win_lo + 1;
            for (int wb = 0; wb < win_cnt; wb += BK) {
                if (tid < BK) s_valid[tid] = (wb + tid < win_cnt) ? 1u : 0u;
                #pragma unroll
                for (int k = 0; k < BK; ++k) {
                    if (wb + k < win_cnt) {
                        const int kp = win_lo + wb + k;
                        const __nv_bfloat16* src =
                            (kv_swa_cur != nullptr && kp >= eff_sp && kp < eff_sp + batch_M)
                                ? (kv_swa_cur + static_cast<size_t>(kp - eff_sp) * kHeadDim)
                                : (kv_swa + static_cast<size_t>(kp & (kSwaWindow - 1)) * kHeadDim);
                        s_buf.k[k][tid]       = __ldg(src + tid);
                        s_buf.k[k][tid + 256] = __ldg(src + tid + 256);
                    }
                }
                __syncthreads();

                #pragma unroll
                for (int k = 0; k < BK; ++k) {
                    if (s_valid[k] != 0u) {
                        const float k0 = __bfloat162float(s_buf.k[k][tid]);
                        const float k1 = __bfloat162float(s_buf.k[k][tid + 256]);
                        const float p  = ds41_warp_sum_f32(fmaf(q0, k0, q1 * k1));
                        if (lane == 0) s_wsum[k][warp] = p;
                    }
                }
                __syncthreads();

                if (warp == 0) {
                    float sc = -3.4e38f;
                    const bool vld = (lane < BK) && (s_valid[lane] != 0u);
                    if (vld) {
                        const float dot =
                            ((s_wsum[lane][0] + s_wsum[lane][1]) + (s_wsum[lane][2] + s_wsum[lane][3])) +
                            ((s_wsum[lane][4] + s_wsum[lane][5]) + (s_wsum[lane][6] + s_wsum[lane][7]));
                        sc = dot * kSmScale;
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
                        o0 = fmaf(wk, __bfloat162float(s_buf.k[k][tid]),       o0);
                        o1 = fmaf(wk, __bfloat162float(s_buf.k[k][tid + 256]), o1);
                    }
                }
                __syncthreads();
            }
        }

        /* 2. Exact Log-Sum-Exp merge with Wave 15A INT4 compressed Top-512 split-KV stats */
        const size_t mh_chunk = static_cast<size_t>(m_loc) * H_loc + h;
        const size_t sp_base  = mh_chunk * n_splits;
        if (tid == 0) {
            float m_comp   = -3.402823466e+38f;
            bool  has_comp = false;
            for (int sp = 0; sp < n_splits; ++sp) {
                if (split_l[sp_base + sp] > 0.0f) {
                    const float ms = split_m[sp_base + sp];
                    m_comp   = has_comp ? fmaxf(m_comp, ms) : ms;
                    has_comp = true;
                }
            }
            float l_comp = 0.0f;
            if (has_comp) {
                for (int sp = 0; sp < n_splits; ++sp) {
                    const float ls = split_l[sp_base + sp];
                    if (ls > 0.0f) {
                        l_comp = fmaf(ls, expf(split_m[sp_base + sp] - m_comp), l_comp);
                    }
                }
            }
            if (has_comp && l_comp > 0.0f) {
                const float m_all  = fmaxf(s_mmax, m_comp);
                const float a_swa  = expf(s_mmax - m_all);
                const float a_comp = expf(m_comp - m_all);
                const float w_comp = l_comp * a_comp;
                const float l_all  = fmaf(s_lsum, a_swa, w_comp);
                const float inv_l  = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
                s_swa_scale  = a_swa * inv_l;
                s_comp_scale = w_comp * inv_l;
            } else {
                const float inv_l = (s_lsum > 0.0f) ? (1.0f / s_lsum) : 0.0f;
                s_swa_scale  = inv_l;
                s_comp_scale = 0.0f;
            }
        }
        __syncthreads();

        const float* comp_o = comp_o_f32 + mh_chunk * kHeadDim;
        float r0 = o0 * s_swa_scale;
        float r1 = o1 * s_swa_scale;
        if (s_comp_scale > 0.0f) {
            r0 = fmaf(s_comp_scale, __ldg(comp_o + tid),       r0);
            r1 = fmaf(s_comp_scale, __ldg(comp_o + tid + 256), r1);
        }

        /* 3. Fused exact inverse trailing-64 RoPE (-sin) on dims [448..511] */
        s_buf.out[tid]       = r0;
        s_buf.out[tid + 256] = r1;
        __syncthreads();

        if (inv_freq != nullptr && tid < kRopeHalfDim) {
            const double ang = static_cast<double>(q_pos) * static_cast<double>(inv_freq[tid]);
            double sd = 0.0, cd = 0.0;
            ds41_sincos_exact_nostack(ang, &sd, &cd);
            const float cos_v = static_cast<float>(cd);
            const float sin_v = -static_cast<float>(sd); /* inverse RoPE (-sin) */
            const int   j     = (kHeadDim - kQkRopeHeadDim) + tid * 2;
            const float a     = s_buf.out[j];
            const float b     = s_buf.out[j + 1];
            s_buf.out[j]     = a * cos_v - b * sin_v;
            s_buf.out[j + 1] = a * sin_v + b * cos_v;
        }
        __syncthreads();

        __nv_bfloat16* omh = out_bf16 + (static_cast<size_t>(m_global) * H_loc + h) * kHeadDim;
        omh[tid]       = __float2bfloat16(s_buf.out[tid]);
        omh[tid + 256] = __float2bfloat16(s_buf.out[tid + 256]);
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* ============================================================================
 * 2. Host Utility Helpers (Naming, Loading, Engram Metadata & O_DIRECT Shards)
 * ============================================================================ */

static inline void invalidate_fp8_x_cache(be_engine* e) {
#ifdef BE_HAS_CUBLASLT
    if (e) e->fp8_pf.invalidate_x_cache();
#else
    (void)e;
#endif
}

static inline void precompute_affine_sw(be_engine* e, BeMatrix& m) {
#ifdef BE_HAS_CUBLASLT
    if (e && m.kind == MAT_JANG_AFFINE) {
        bloodengine::spark::prefill::SparkFp8PrefillEngine::precompute_affine_sw(m, e->stream);
    }
#else
    (void)e; (void)m;
#endif
}

static inline bool is_regular_file(const std::string& p, uint64_t* out_size = nullptr) {
    struct stat st{};
    if (::stat(p.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return false;
    if (out_size) *out_size = static_cast<uint64_t>(st.st_size);
    return true;
}

static inline bool is_directory(const std::string& p) {
    struct stat st{};
    return ::stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

static inline std::string trim_trailing_slash(std::string p) {
    while (p.size() > 1u && p.back() == '/') p.pop_back();
    return p;
}

static inline std::string parent_dir(const std::string& path) {
    std::string p = trim_trailing_slash(path);
    const size_t pos = p.rfind('/');
    if (pos == std::string::npos) return ".";
    if (pos == 0u) return "/";
    return p.substr(0u, pos);
}

static inline bool load_vec_f32_any(
    const TensorStore& ts,
    const std::vector<std::string>& names,
    float** out_d, uint32_t* out_len, uint64_t* tot_bytes,
    uint32_t start = 0u, uint32_t count = 0u)
{
    for (const auto& n : names) {
        if (ts.has(n) && load_vec_f32(ts, n, out_d, out_len, tot_bytes, start, count)) {
            return true;
        }
    }
    *out_d = nullptr;
    return false;
}

static inline bool load_vec_bf16_any(
    const TensorStore& ts,
    const std::vector<std::string>& names,
    __nv_bfloat16** out_d, uint64_t* tot_bytes)
{
    for (const auto& n : names) {
        if (ts.has(n) && load_vec_bf16(ts, n, out_d, tot_bytes)) {
            return true;
        }
    }
    *out_d = nullptr;
    return false;
}

static inline std::string find_matrix_name(
    const TensorStore& ts, const std::vector<std::string>& names)
{
    for (const auto& n : names) {
        if (has_any_matrix(ts, n)) return n;
    }
    return {};
}

static inline bool load_matrix_any(
    const TensorStore& ts,
    const std::vector<std::string>& names,
    uint32_t full_N, uint32_t full_K,
    uint32_t shard_mode, uint32_t tp_rank, uint32_t tp_ws,
    uint32_t weight_mode, BeMatrix& out, uint64_t& tot_bytes,
    bool allow_bias = true, uint32_t sub_r0 = 0u,
    uint32_t sub_c0 = 0u, uint32_t sub_k_loc = 0u)
{
    for (const auto& n : names) {
        if (has_any_matrix(ts, n)) {
            if (load_matrix(ts, n, full_N, full_K, shard_mode, tp_rank, tp_ws,
                            weight_mode, out, tot_bytes, allow_bias, sub_r0, {}, sub_c0, sub_k_loc)) {
                return true;
            }
        }
    }
    return false;
}

/* Load a small 2D control weight [N, K] (e.g. indexer.wk [128, 512]) into contiguous BF16 VRAM. */
static inline bool load_matrix_as_bf16(
    const TensorStore& ts,
    const std::vector<std::string>& names,
    uint32_t N, uint32_t K,
    __nv_bfloat16** out_d, uint64_t& tot_bytes, cudaStream_t stream)
{
    *out_d = nullptr;
    BeMatrix tmp{};
    uint64_t tmp_bytes = 0;
    if (!load_matrix_any(ts, names, N, K, 0u, 0u, 1u, BE_WEIGHT_NATIVE, tmp, tmp_bytes, false)) {
        return false;
    }
    const size_t elems = static_cast<size_t>(N) * K;
    const size_t nbytes = elems * sizeof(__nv_bfloat16);
    if (tmp.kind == MAT_BF16 && tmp.d_w != nullptr) {
        *out_d = reinterpret_cast<__nv_bfloat16*>(tmp.d_w);
        tmp.d_w = nullptr; /* transfer ownership */
        tmp.free_gpu();
        tot_bytes += nbytes;
        return true;
    }

    __nv_bfloat16* d_bf = nullptr;
    if (cudaMalloc(&d_bf, nbytes) != cudaSuccess || !d_bf) {
        tmp.free_gpu();
        return false;
    }
    const unsigned grid = static_cast<unsigned>((elems + 255ULL) / 256ULL);
    bool ok = true;
    if (tmp.kind == MAT_F32) {
        k_eng_f32_to_bf16<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const float*>(tmp.d_w), d_bf, elems);
    } else if (tmp.kind == MAT_F16) {
        bloodengine::spark::ds41_rt::ds41_rt_pdl(stream, dim3(grid), dim3(256), 0, k_ds41_rt_f16_to_bf16, 
            reinterpret_cast<const __half*>(tmp.d_w), d_bf, elems);
    } else if (tmp.kind == MAT_MXFP8) {
        k_eng_dequant_mxfp8_to_bf16<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(tmp.d_w),
            reinterpret_cast<const uint8_t*>(tmp.d_s),
            d_bf, N, K);
    } else if (tmp.kind == MAT_JANG_AFFINE) {
        k_eng_dequant_affine_to_bf16<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint32_t*>(tmp.d_w),
            reinterpret_cast<const __nv_bfloat16*>(tmp.d_s),
            reinterpret_cast<const __nv_bfloat16*>(tmp.d_b),
            d_bf, N, K, tmp.bits, tmp.gs, tmp.wpr);
    } else if (tmp.kind == MAT_FP4_MICRO) {
        k_eng_dequant_fp4_micro_to_bf16<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint32_t*>(tmp.d_w),
            reinterpret_cast<const uint8_t*>(tmp.d_s),
            d_bf, N, K, tmp.bits, tmp.global_mult);
    } else if (tmp.kind == MAT_BLOCK_FP8) {
        k_eng_dequant_block_fp8_to_bf16<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(tmp.d_w),
            reinterpret_cast<const float*>(tmp.d_s),
            d_bf, N, K, tmp.bits, tmp.gs, 0u);
    } else {
        ok = false;
    }
    if (ok) cudaStreamSynchronize(stream);
    tmp.free_gpu();
    if (!ok) {
        cudaFree(d_bf);
        return false;
    }
    *out_d = d_bf;
    tot_bytes += nbytes;
    return true;
}

static inline uint32_t probe_mat_rows(
    const TensorStore& ts, const std::string& prefix, uint32_t fallback)
{
    for (const char* sfx : {".jt_packed", ".tq2_packed", ".weight", ".weight_packed", ".qweight"}) {
        if (const TensorEntry* te = ts.get(prefix + sfx)) {
            if (!te->shape.empty() && te->shape[0] > 0) {
                return static_cast<uint32_t>(te->shape[0]);
            }
        }
    }
    for (const char* sfx : {".svh", ".sv"}) {
        if (const TensorEntry* te = ts.get(prefix + sfx)) {
            if (!te->shape.empty() && te->shape[0] > 0) {
                return static_cast<uint32_t>(te->shape[0]);
            }
        }
    }
    if (const TensorEntry* te = ts.get(prefix + ".trellis")) {
        if (te->shape.size() >= 2u && te->shape[1] > 0) {
            return static_cast<uint32_t>(te->shape[1] * 16ULL);
        }
    }
    return fallback;
}

/* Compute (start, width) intermediate slice for TP=1/2/4.
 * For canonical I=2304, uses exact ds41_moe_inter_slice ({640,640,512,512} at {0,640,1280,1792}). */
static inline bool compute_inter_slice(
    uint32_t full_I, uint32_t rank, uint32_t ws, uint32_t& out_start, uint32_t& out_len)
{
    if (full_I == static_cast<uint32_t>(kMoeInterSize)) {
        int s = 0, w = 0;
        ds41_moe_inter_slice(static_cast<int>(rank), static_cast<int>(ws), s, w);
        if (w <= 0) return false;
        out_start = static_cast<uint32_t>(s);
        out_len   = static_cast<uint32_t>(w);
        return true;
    }
    if (ws == 1u) {
        out_start = 0u;
        out_len   = full_I;
        return true;
    }
    if ((full_I % (128u * ws)) == 0u) {
        out_len   = full_I / ws;
        out_start = rank * out_len;
        return true;
    }
    if ((full_I % 128u) == 0u) {
        const uint32_t nb  = full_I / 128u;
        const uint32_t rem = nb % ws;
        const uint32_t base_b = nb / ws;
        uint32_t b0 = 0u;
        for (uint32_t r = 0u; r < rank; ++r) b0 += base_b + ((r < rem) ? 1u : 0u);
        const uint32_t bl = base_b + ((rank < rem) ? 1u : 0u);
        out_start = b0 * 128u;
        out_len   = bl * 128u;
        return out_len > 0u;
    }
    if ((full_I % ws) == 0u) {
        out_len   = full_I / ws;
        out_start = rank * out_len;
        return true;
    }
    return false;
}

static inline bool read_int_tensor_i64(
    const TensorStore& ts, const std::string& name, std::vector<int64_t>& out)
{
    const TensorEntry* te = ts.get(name);
    if (!te) return false;
    std::vector<uint8_t> raw;
    if (!ts.read_tensor_host(name, raw)) return false;
    size_t n = 1;
    for (auto d : te->shape) n *= static_cast<size_t>(d);
    out.resize(n);
    if (te->dtype == "I64") {
        if (raw.size() < n * 8u) return false;
        memcpy(out.data(), raw.data(), n * 8u);
        return true;
    }
    if (te->dtype == "U64") {
        if (raw.size() < n * 8u) return false;
        const uint64_t* p = reinterpret_cast<const uint64_t*>(raw.data());
        for (size_t i = 0; i < n; ++i) out[i] = static_cast<int64_t>(p[i]);
        return true;
    }
    if (te->dtype == "I32") {
        if (raw.size() < n * 4u) return false;
        const int32_t* p = reinterpret_cast<const int32_t*>(raw.data());
        for (size_t i = 0; i < n; ++i) out[i] = static_cast<int64_t>(p[i]);
        return true;
    }
    if (te->dtype == "U32") {
        if (raw.size() < n * 4u) return false;
        const uint32_t* p = reinterpret_cast<const uint32_t*>(raw.data());
        for (size_t i = 0; i < n; ++i) out[i] = static_cast<int64_t>(p[i]);
        return true;
    }
    return false;
}

static inline bool validate_engram_hash_params(
    const int64_t mults[2][4],
    const int64_t primes[2][kEngramRowsPerTok],
    const int64_t offsets[2][kEngramRowsPerTok],
    const uint64_t total_rows[2])
{
    for (int l = 0; l < 2; ++l) {
        if (total_rows[l] == 0ULL) return false;
        bool any_m = false;
        for (int j = 0; j < 4; ++j) {
            if (mults[l][j] != 0) any_m = true;
        }
        if (!any_m) return false;
        for (int s = 0; s < kEngramRowsPerTok; ++s) {
            const int64_t p = primes[l][s];
            const int64_t o = offsets[l][s];
            if (p <= 1 || p > (1LL << 32) || o < 0) return false;
            if (static_cast<uint64_t>(o) + static_cast<uint64_t>(p) > total_rows[l]) return false;
        }
    }
    return true;
}

static inline bool parse_engram_meta_from_safetensors(
    const TensorStore& aux_ts,
    uint32_t vocab_size,
    const uint64_t total_rows[2],
    std::vector<int32_t>& out_token_map,
    int64_t& out_pad_id,
    int64_t out_mults[2][4],
    int64_t out_primes[2][kEngramRowsPerTok],
    int64_t out_offsets[2][kEngramRowsPerTok])
{
    out_token_map.clear();
    out_pad_id = kEngramPadTokenId;
    memset(out_mults, 0, sizeof(int64_t) * 8u);
    memset(out_primes, 0, sizeof(int64_t) * 2u * kEngramRowsPerTok);
    memset(out_offsets, 0, sizeof(int64_t) * 2u * kEngramRowsPerTok);

    /* Optional token compression LUT */
    for (const char* k : {"token_map", "compressed_vocab", "vocab_map", "engram_token_map", "engram.token_map", "id_map"}) {
        std::vector<int64_t> tmp;
        if (read_int_tensor_i64(aux_ts, k, tmp) && tmp.size() == static_cast<size_t>(vocab_size)) {
            out_token_map.resize(vocab_size);
            for (uint32_t i = 0; i < vocab_size; ++i) out_token_map[i] = static_cast<int32_t>(tmp[i]);
            break;
        }
    }
    {
        std::vector<int64_t> pv;
        if (read_int_tensor_i64(aux_ts, "pad_id", pv) && !pv.empty()) out_pad_id = pv[0];
    }

    /* Multipliers: [2, 4], [4], or per-layer */
    bool got_m = false;
    for (const char* k : {"multipliers", "engram.multipliers", "hash_multipliers"}) {
        std::vector<int64_t> mv;
        if (read_int_tensor_i64(aux_ts, k, mv)) {
            if (mv.size() == 8u) {
                memcpy(out_mults[0], mv.data(), 4 * sizeof(int64_t));
                memcpy(out_mults[1], mv.data() + 4, 4 * sizeof(int64_t));
                got_m = true;
                break;
            } else if (mv.size() == 4u) {
                memcpy(out_mults[0], mv.data(), 4 * sizeof(int64_t));
                memcpy(out_mults[1], mv.data(), 4 * sizeof(int64_t));
                got_m = true;
                break;
            }
        }
    }
    if (!got_m) {
        int found = 0;
        for (int l = 0; l < 2; ++l) {
            const std::string lid = std::to_string(kEngramLayers[l]);
            for (const std::string& k : {
                    "layers." + lid + ".engram.multipliers",
                    "engram.L" + lid + ".multipliers",
                    "l" + lid + "_multipliers",
                    "multipliers_" + lid}) {
                std::vector<int64_t> mv;
                if (read_int_tensor_i64(aux_ts, k, mv) && mv.size() == 4u) {
                    memcpy(out_mults[l], mv.data(), 4 * sizeof(int64_t));
                    ++found;
                    break;
                }
            }
        }
        got_m = (found == 2);
    }

    /* Primes: [2, 24] / [2, 3, 8] or per-layer [24] */
    bool got_p = false;
    for (const char* k : {"primes", "engram.primes", "hash_primes"}) {
        std::vector<int64_t> pv;
        if (read_int_tensor_i64(aux_ts, k, pv) && pv.size() == static_cast<size_t>(2 * kEngramRowsPerTok)) {
            memcpy(out_primes[0], pv.data(), kEngramRowsPerTok * sizeof(int64_t));
            memcpy(out_primes[1], pv.data() + kEngramRowsPerTok, kEngramRowsPerTok * sizeof(int64_t));
            got_p = true;
            break;
        }
    }
    if (!got_p) {
        int found = 0;
        for (int l = 0; l < 2; ++l) {
            const std::string lid = std::to_string(kEngramLayers[l]);
            for (const std::string& k : {
                    "layers." + lid + ".engram.primes",
                    "engram.L" + lid + ".primes",
                    "l" + lid + "_primes",
                    "primes_" + lid}) {
                std::vector<int64_t> pv;
                if (read_int_tensor_i64(aux_ts, k, pv) && pv.size() == static_cast<size_t>(kEngramRowsPerTok)) {
                    memcpy(out_primes[l], pv.data(), kEngramRowsPerTok * sizeof(int64_t));
                    ++found;
                    break;
                }
            }
        }
        got_p = (found == 2);
    }
    if (!got_m || !got_p) return false;

    /* Offsets: optional explicit tensor, otherwise exact prefix sum of primes */
    bool got_o = false;
    for (const char* k : {"offsets", "engram.offsets", "hash_offsets"}) {
        std::vector<int64_t> ov;
        if (read_int_tensor_i64(aux_ts, k, ov) && ov.size() == static_cast<size_t>(2 * kEngramRowsPerTok)) {
            memcpy(out_offsets[0], ov.data(), kEngramRowsPerTok * sizeof(int64_t));
            memcpy(out_offsets[1], ov.data() + kEngramRowsPerTok, kEngramRowsPerTok * sizeof(int64_t));
            got_o = true;
            break;
        }
    }
    if (!got_o) {
        int found = 0;
        for (int l = 0; l < 2; ++l) {
            const std::string lid = std::to_string(kEngramLayers[l]);
            for (const std::string& k : {
                    "layers." + lid + ".engram.offsets",
                    "engram.L" + lid + ".offsets",
                    "l" + lid + "_offsets",
                    "offsets_" + lid}) {
                std::vector<int64_t> ov;
                if (read_int_tensor_i64(aux_ts, k, ov) && ov.size() == static_cast<size_t>(kEngramRowsPerTok)) {
                    memcpy(out_offsets[l], ov.data(), kEngramRowsPerTok * sizeof(int64_t));
                    ++found;
                    break;
                }
            }
        }
        got_o = (found == 2);
    }
    if (!got_o) {
        for (int l = 0; l < 2; ++l) {
            int64_t acc = 0;
            for (int s = 0; s < kEngramRowsPerTok; ++s) {
                out_offsets[l][s] = acc;
                acc += out_primes[l][s];
            }
        }
    }

    return validate_engram_hash_params(out_mults, out_primes, out_offsets, total_rows);
}

static inline bool parse_engram_hash_meta_bin(
    const std::string& path,
    uint32_t vocab_size,
    const uint64_t total_rows[2],
    std::vector<int32_t>& out_token_map,
    int64_t& out_pad_id,
    int64_t out_mults[2][4],
    int64_t out_primes[2][kEngramRowsPerTok],
    int64_t out_offsets[2][kEngramRowsPerTok])
{
    uint64_t fsz = 0;
    if (!is_regular_file(path, &fsz) || fsz < 64ULL || fsz > (64ULL << 20)) return false;
    std::vector<uint8_t> buf(static_cast<size_t>(fsz));
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    const size_t rd = fread(buf.data(), 1, buf.size(), f);
    fclose(f);
    if (rd != buf.size()) return false;

    /* Exact DS41EGH1 binary format (517,632 B on DS4.1-1214):
     *   [0..8):      magic "DS41EGH1"
     *   [8..32):     u32[6] {ver, vocab, comp_vocab, pad_id, layer0, layer1}
     *   [32..96):    i64[2][4] multipliers
     *   [96..288):   u32[2][24] primes
     *   [288..480):  u32[2][24] offsets
     *   [480..480+vocab*4): i32[vocab] token_map (+ optional trailing 32B SHA-256) */
    if (buf.size() >= 480u + static_cast<size_t>(vocab_size) * sizeof(int32_t) &&
        memcmp(buf.data(), "DS41EGH1", 8u) == 0)
    {
        uint32_t hdr[6]{};
        memcpy(hdr, buf.data() + 8u, sizeof(hdr));
        const uint32_t file_vocab = hdr[1];
        const int64_t  pad_val    = static_cast<int64_t>(hdr[3]);
        if (file_vocab == vocab_size) {
            int64_t  m[2][4]{};
            uint32_t p32[2][kEngramRowsPerTok]{};
            uint32_t o32[2][kEngramRowsPerTok]{};
            int64_t  p[2][kEngramRowsPerTok]{};
            int64_t  o[2][kEngramRowsPerTok]{};
            memcpy(m,   buf.data() + 32u,  sizeof(m));
            memcpy(p32, buf.data() + 96u,  sizeof(p32));
            memcpy(o32, buf.data() + 288u, sizeof(o32));
            for (int l = 0; l < 2; ++l) {
                for (int s = 0; s < kEngramRowsPerTok; ++s) {
                    p[l][s] = static_cast<int64_t>(p32[l][s]);
                    o[l][s] = static_cast<int64_t>(o32[l][s]);
                }
            }
            if (validate_engram_hash_params(m, p, o, total_rows)) {
                std::vector<int32_t> tmap(vocab_size);
                memcpy(tmap.data(), buf.data() + 480u, static_cast<size_t>(vocab_size) * sizeof(int32_t));
                out_token_map = std::move(tmap);
                out_pad_id    = pad_val;
                memcpy(out_mults,   m, sizeof(m));
                memcpy(out_primes,  p, sizeof(p));
                memcpy(out_offsets, o, sizeof(o));
                return true;
            }
        }
    }

    auto try_extract = [&](size_t off, bool has_offsets, bool map_first,
                           bool has_layer_ids, int64_t pad_val) -> bool {
        const size_t map_bytes   = static_cast<size_t>(vocab_size) * sizeof(int32_t);
        const size_t per_l_bytes = (has_layer_ids ? 8u : 0u) +
                                   (4u + kEngramRowsPerTok + (has_offsets ? kEngramRowsPerTok : 0u)) * sizeof(int64_t);
        const size_t need = off + map_bytes + 2u * per_l_bytes;
        if (need != buf.size()) return false;

        std::vector<int32_t> tmap(vocab_size);
        int64_t m[2][4]{};
        int64_t p[2][kEngramRowsPerTok]{};
        int64_t o[2][kEngramRowsPerTok]{};

        size_t cur = off;
        if (map_first) {
            memcpy(tmap.data(), buf.data() + cur, map_bytes);
            cur += map_bytes;
        }
        for (int l = 0; l < 2; ++l) {
            if (has_layer_ids) cur += 8u;
            memcpy(m[l], buf.data() + cur, 4u * sizeof(int64_t));
            cur += 4u * sizeof(int64_t);
            memcpy(p[l], buf.data() + cur, kEngramRowsPerTok * sizeof(int64_t));
            cur += kEngramRowsPerTok * sizeof(int64_t);
            if (has_offsets) {
                memcpy(o[l], buf.data() + cur, kEngramRowsPerTok * sizeof(int64_t));
                cur += kEngramRowsPerTok * sizeof(int64_t);
            } else {
                int64_t acc = 0;
                for (int s = 0; s < kEngramRowsPerTok; ++s) { o[l][s] = acc; acc += p[l][s]; }
            }
        }
        if (!map_first) {
            memcpy(tmap.data(), buf.data() + cur, map_bytes);
            cur += map_bytes;
        }
        /* Sanity-check token map range */
        for (uint32_t i = 0; i < vocab_size; ++i) {
            if (tmap[i] < -1 || static_cast<uint32_t>(tmap[i]) >= vocab_size * 2u) return false;
        }
        if (!validate_engram_hash_params(m, p, o, total_rows)) return false;

        out_token_map = std::move(tmap);
        out_pad_id    = pad_val;
        memcpy(out_mults,   m, sizeof(m));
        memcpy(out_primes,  p, sizeof(p));
        memcpy(out_offsets, o, sizeof(o));
        return true;
    };

    /* Probe standard header sizes (0, 8, 16, 24, 32, 40, 48, 64 bytes) with exact total size + strict validation */
    static constexpr size_t kHdrCandidates[] = {0u, 8u, 16u, 20u, 24u, 28u, 32u, 40u, 48u, 64u};
    for (size_t hdr : kHdrCandidates) {
        if (hdr > buf.size()) continue;
        int64_t pad_val = kEngramPadTokenId;
        if (hdr >= 16u) {
            uint32_t h32[4]{};
            memcpy(h32, buf.data(), 16u);
            /* Detect (magic/ver, vocab_size, pad_id) or (vocab_size, pad_id, ...) */
            if (h32[0] == vocab_size && h32[1] < vocab_size) pad_val = static_cast<int64_t>(h32[1]);
            else if (h32[1] == vocab_size && h32[2] < vocab_size) pad_val = static_cast<int64_t>(h32[2]);
            else if (h32[2] == vocab_size && h32[3] < vocab_size) pad_val = static_cast<int64_t>(h32[3]);
        }
        for (int ho = 1; ho >= 0; --ho) {
            for (int mf = 1; mf >= 0; --mf) {
                for (int hl = 0; hl <= 1; ++hl) {
                    if (try_extract(hdr, ho != 0, mf != 0, hl != 0, pad_val)) return true;
                }
            }
        }
    }
    return false;
}

static inline int open_engram_shard_fd(const std::string& path, bool use_dio, bool& out_dio) {
    out_dio = false;
    int fd = -1;
#if defined(__linux__) && defined(O_DIRECT)
    if (use_dio) {
        fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
        if (fd >= 0) { out_dio = true; return fd; }
    }
    fd = ::open(path.c_str(), O_RDONLY);
    return fd;
#else
    (void)use_dio;
    fd = ::open(path.c_str(), O_RDONLY);
#ifdef F_NOCACHE
    if (fd >= 0) (void)::fcntl(fd, F_NOCACHE, 1);
#endif
#ifdef F_RDAHEAD
    if (fd >= 0) (void)::fcntl(fd, F_RDAHEAD, 0);
#endif
    return fd;
#endif
}

static inline uint32_t ds41_b16_local_rows(uint32_t V, uint32_t tp_rank, uint32_t tp_ws) {
    if (tp_ws <= 1u || (V & 15u) != 0u) return V;
    const uint32_t n_blks = V >> 4u;
    const uint32_t base   = n_blks / tp_ws;
    const uint32_t rem    = n_blks % tp_ws;
    return (base + ((tp_rank < rem) ? 1u : 0u)) << 4u;
}

static inline bool ds41_load_mat_bf16_b16(
    const TensorStore& ts,
    const std::string& name,
    uint32_t full_rows, uint32_t cols,
    bool b16_cyclic, uint32_t tp_rank, uint32_t tp_ws,
    __nv_bfloat16** out_d, uint32_t& out_rows, uint64_t& tot_bytes)
{
    *out_d   = nullptr;
    out_rows = 0u;
    const TensorEntry* te = ts.get(name);
    if (!te || te->shape.size() != 2 || te->shape[0] != full_rows || te->shape[1] != cols) return false;
    if (te->dtype != "BF16" && te->dtype != "F16" && te->dtype != "F32") return false;
    if (b16_cyclic && (tp_ws <= 1u || (full_rows & 15u) != 0u)) b16_cyclic = false;

    const uint32_t n_loc = b16_cyclic ? ds41_b16_local_rows(full_rows, tp_rank, tp_ws) : full_rows;
    const size_t   esz   = (te->dtype == "F32") ? 4u : 2u;
    const size_t   tot   = static_cast<size_t>(n_loc) * cols;
    std::vector<uint16_t> hbf(tot);

    if (!b16_cyclic && te->dtype == "BF16") {
        ts.read_named(name, 0ULL, hbf.data(), tot * 2ULL);
    } else if (b16_cyclic && te->dtype == "BF16") {
        const uint32_t my_blks  = n_loc >> 4u;
        const size_t   blk_b    = 16ULL * cols * 2ULL;
        for (uint32_t lb = 0u; lb < my_blks; ++lb) {
            const uint32_t gb = lb * tp_ws + tp_rank;
            ts.read_named(name, static_cast<uint64_t>(gb) * blk_b,
                          reinterpret_cast<uint8_t*>(hbf.data()) + static_cast<size_t>(lb) * blk_b, blk_b);
        }
    } else {
        std::vector<uint8_t> raw;
        if (!ts.read_tensor_host(name, raw)) return false;
        for (uint32_t r = 0u; r < n_loc; ++r) {
            const uint32_t sr = b16_cyclic
                ? ((((r >> 4u) * tp_ws + tp_rank) << 4u) + (r & 15u))
                : r;
            uint16_t* dst = hbf.data() + static_cast<size_t>(r) * cols;
            const uint8_t* src_row = raw.data() + static_cast<size_t>(sr) * cols * esz;
            for (uint32_t c = 0u; c < cols; ++c) {
                dst[c] = host_f32_to_bf16(host_elem_to_f32(src_row, te->dtype, c));
            }
        }
    }

    if (cudaMalloc(out_d, tot * sizeof(__nv_bfloat16)) != cudaSuccess || *out_d == nullptr) {
        *out_d = nullptr;
        return false;
    }
    cudaMemcpy(*out_d, hbf.data(), tot * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
    tot_bytes += tot * sizeof(__nv_bfloat16);
    out_rows = n_loc;
    return true;
}

/* Integrity guard against physically zero-holed DSpark safetensors (unless BE_DSPARK_ALLOW_CORRUPT=1). */
static inline bool ds41_check_dspark_clean(
    const TensorStore& dts, const std::string& pfx, uint32_t n_layers, const std::string& label)
{
    const char* allow_env = std::getenv("BE_DSPARK_ALLOW_CORRUPT");
    if (allow_env && std::atoi(allow_env) != 0) return true;

    std::vector<std::string> norms;
    norms.push_back(pfx + "mtp.0.main_norm.weight");
    norms.push_back(pfx + "mtp." + std::to_string(n_layers - 1u) + ".norm.weight");
    for (uint32_t m = 0u; m < n_layers; ++m) {
        const std::string mp = pfx + "mtp." + std::to_string(m);
        norms.push_back(mp + ".attn_norm.weight");
        norms.push_back(mp + ".ffn_norm.weight");
        norms.push_back(mp + ".attn.q_norm.weight");
        norms.push_back(mp + ".attn.kv_norm.weight");
    }
    for (const auto& nm : norms) {
        const TensorEntry* te = dts.get(nm);
        if (!te) continue;
        std::vector<uint8_t> raw;
        if (!dts.read_tensor_host(nm, raw)) continue;
        size_t n = 1u;
        for (auto d : te->shape) n *= static_cast<size_t>(d);
        if (n < 64u) continue;
        size_t zeros = 0u;
        for (size_t i = 0u; i < n; ++i) {
            const float v = host_elem_to_f32(raw.data(), te->dtype, i);
            if (v == 0.0f || !std::isfinite(v)) ++zeros;
        }
        if (zeros * 10u > n) {
            fprintf(stderr, "[ds41] WARNING: skipping corrupted DSpark %s (%s has %zu/%zu zero/non-finite elems)\n",
                    label.c_str(), nm.c_str(), zeros, n);
            return false;
        }
    }
    /* Sample 5 evenly-spaced 4KB blocks on main_proj and mtp.0.attn.wq_b for zero-hole corruption */
    for (const std::string& wn : {pfx + "mtp.0.main_proj.weight", pfx + "mtp.0.attn.wq_b.weight"}) {
        const TensorEntry* te = dts.get(wn);
        if (!te || te->byte_len < 4096ULL) continue;
        uint8_t blk[4096]{};
        for (int p = 0; p < 5; ++p) {
            const uint64_t off = ((te->byte_len - 4096ULL) * static_cast<uint64_t>(p)) / 4ULL;
            if (!dts.read_slice(te->file, te->data_off + off, blk, sizeof(blk))) continue;
            bool any_nz = false;
            for (size_t i = 0u; i < sizeof(blk); ++i) {
                if (blk[i] != 0u) { any_nz = true; break; }
            }
            if (!any_nz) {
                fprintf(stderr, "[ds41] WARNING: skipping corrupted DSpark %s (%s has 4KB all-zero hole at off=%llu)\n",
                        label.c_str(), wn.c_str(), static_cast<unsigned long long>(off));
                return false;
            }
        }
    }
    return true;
}

static inline void ds41_compute_group_slice(
    uint32_t total_g, uint32_t rank, uint32_t ws, uint32_t& out_start, uint32_t& out_len)
{
    const uint32_t base = total_g / ws;
    const uint32_t rem  = total_g % ws;
    uint32_t s = 0u;
    for (uint32_t r = 0u; r < rank; ++r) s += base + ((r < rem) ? 1u : 0u);
    out_start = s;
    out_len   = base + ((rank < rem) ? 1u : 0u);
}

/* ============================================================================
 * 2b. Native OCP MXFP4 & NVIDIA NVFP4 Contiguous 3D Expert Projection Loader
 *     - MXFP4: E2M1x2 [E_loc, N, (K+1)/2] U8 + UE8M0 [E_loc, N, (K+31)/32] U8
 *     - NVFP4: E2M1x2 [E_loc, N, (K+1)/2] U8 + UE4M3 [E_loc, N, (K+15)/16] U8 + gmult[E_loc]
 * ============================================================================ */

/* Rows per piece of the key search and attention inside a longer reading pass; BE_DS41_ATTN_ROWS changes it. */
static inline uint32_t ds41_attn_piece_rows() {
    static const uint32_t rows = []() {
        const char* v = std::getenv("BE_DS41_ATTN_ROWS");
        const long  n = (v && v[0]) ? std::strtol(v, nullptr, 10) : 0;
        return (n >= 256 && n <= 16384) ? static_cast<uint32_t>((n + 127) & ~127L) : 2048u;
    }();
    return rows;
}

/* Advisory BePageKinds dual-rank fast-page allocator helper (falls back transparently to cudaMalloc). */
static inline void* ds41_alloc_weight_slab(
    bloodengine::spark::BeWeightPool* pool, size_t nbytes, bool& out_pool_owned)
{
    out_pool_owned = false;
    if (nbytes == 0u) return nullptr;
    if (pool && pool->page_kinds_active()) {
        if (void* p = pool->alloc_aligned(nbytes, 256u)) {
            out_pool_owned = true;
            return p;
        }
    }
    void* raw = nullptr;
    if (cudaMalloc(&raw, nbytes) != cudaSuccess) return nullptr;
    return raw;
}

/* Slab-boundary-safe H2D copy for coalesced 2 MiB BePageKindArena extents:
 * CUDA driver requires each cudaMemcpy call to stay within one cudaMalloc allocation,
 * while GPU kernels stream seamlessly across the contiguous coalesced VA range! */
static inline cudaError_t ds41_memcpy_h2d_weight_slab(
    void* dst, const void* src, size_t nbytes, bool pool_owned)
{
    if (!dst || !src || nbytes == 0u) return cudaSuccess;
    if (!pool_owned) return cudaMemcpy(dst, src, nbytes, cudaMemcpyHostToDevice);
    constexpr size_t kSlab = bloodengine::spark::page_kinds::kSlabBytes;
    const uint8_t* s = static_cast<const uint8_t*>(src);
    uint8_t*       d = static_cast<uint8_t*>(dst);
    size_t rem = nbytes;
    while (rem > 0u) {
        const size_t off_in_slab = reinterpret_cast<uintptr_t>(d) & (kSlab - 1u);
        const size_t chunk = std::min<size_t>(rem, kSlab - off_in_slab);
        const cudaError_t err = cudaMemcpy(d, s, chunk, cudaMemcpyHostToDevice);
        if (err != cudaSuccess) return err;
        d += chunk;
        s += chunk;
        rem -= chunk;
    }
    return cudaSuccess;
}

struct Ds41Fp4MoeProj {
    uint8_t* d_w       = nullptr; /* [E, N, (K+1)/2] E2M1x2 */
    uint8_t* d_s       = nullptr; /* [E, N, (K+31)/32] UE8M0 or [E, N, (K+15)/16] UE4M3 */
    float*   d_gmult   = nullptr; /* nullable [E] per-expert global scale (NVFP4 only) */
    uint32_t E         = 0u;
    uint32_t N         = 0u;
    uint32_t K         = 0u;
    bool     is_nvfp4  = false;
    bool     w_pooled  = false;
    bool     s_pooled  = false;

    void free_gpu() {
        if (d_w && !w_pooled) cudaFree(d_w);
        if (d_s && !s_pooled) cudaFree(d_s);
        if (d_gmult) cudaFree(d_gmult);
        d_w = nullptr; d_s = nullptr; d_gmult = nullptr;
        E = N = K = 0u;
        is_nvfp4 = false;
        w_pooled = s_pooled = false;
    }
};

/* Load stacked-3D OR per-expert OCP MXFP4 (`U8` E2M1x2 + `U8`/`F8_E8M0` g32 scales) into Ds41Fp4MoeProj. */
static inline bool ds41_load_mxfp4_experts(
    const TensorStore& ts,
    const std::string& mp,
    const std::string& proj_name,
    uint32_t e_start, uint32_t e_count,
    uint32_t n_full, uint32_t r_start, uint32_t r_count,
    uint32_t k_full, uint32_t c_start, uint32_t c_count,
    Ds41Fp4MoeProj& out,
    uint64_t& tot_bytes,
    bloodengine::spark::BeWeightPool* pool = nullptr)
{
    out.free_gpu();
    if (e_count == 0u || r_count == 0u || c_count == 0u || (c_start & 31u) != 0u) return false;
    const uint32_t full_wb = (k_full + 1u) >> 1u;
    const uint32_t full_sb = (k_full + 31u) >> 5u;
    const uint32_t loc_wb  = (c_count + 1u) >> 1u;
    const uint32_t loc_sb  = (c_count + 31u) >> 5u;
    const uint32_t c_wb0   = c_start >> 1u;
    const uint32_t c_sb0   = c_start >> 5u;

    auto is_ue8m0_dt = [](const std::string& dt) -> bool {
        return dt == "U8" || dt == "F8_E8M0";
    };

    /* 1. Try stacked-3D MXFP4: `<mp>.experts.<proj_name>.{weight,weight_packed}` + `.{weight_scale,weight_scale_inv,scales}` */
    const std::string s_base = mp + ".experts." + proj_name;
    const TensorEntry* sw = ts.get(s_base + ".weight");
    if (!sw) sw = ts.get(s_base + ".weight_packed");
    const TensorEntry* ss = ts.get(s_base + ".weight_scale");
    if (!ss) ss = ts.get(s_base + ".weight_scale_inv");
    if (!ss) ss = ts.get(s_base + ".scales");
    if (sw && ss && sw->dtype == "U8" && is_ue8m0_dt(ss->dtype) &&
        sw->shape.size() == 3u && ss->shape.size() == 3u &&
        sw->shape[0] >= e_start + e_count && sw->shape[1] == n_full && sw->shape[2] == full_wb &&
        ss->shape[0] >= e_start + e_count && ss->shape[1] == n_full && ss->shape[2] == full_sb)
    {
        std::vector<uint8_t> hw(static_cast<size_t>(e_count) * r_count * loc_wb);
        std::vector<uint8_t> hs(static_cast<size_t>(e_count) * r_count * loc_sb);
        const bool full_slice = (r_start == 0u && r_count == n_full && c_start == 0u && c_count == k_full);
        if (full_slice) {
            ts.read_slice(sw->file, sw->data_off + static_cast<uint64_t>(e_start) * n_full * full_wb, hw.data(), hw.size());
            ts.read_slice(ss->file, ss->data_off + static_cast<uint64_t>(e_start) * n_full * full_sb, hs.data(), hs.size());
        } else {
            std::vector<uint8_t> rw(static_cast<size_t>(r_count) * full_wb);
            std::vector<uint8_t> rs(static_cast<size_t>(r_count) * full_sb);
            for (uint32_t ei = 0u; ei < e_count; ++ei) {
                const uint64_t eg = static_cast<uint64_t>(e_start + ei);
                ts.read_slice(sw->file, sw->data_off + (eg * n_full + r_start) * full_wb, rw.data(), rw.size());
                ts.read_slice(ss->file, ss->data_off + (eg * n_full + r_start) * full_sb, rs.data(), rs.size());
                for (uint32_t r = 0u; r < r_count; ++r) {
                    memcpy(hw.data() + (static_cast<size_t>(ei) * r_count + r) * loc_wb,
                           rw.data() + static_cast<size_t>(r) * full_wb + c_wb0, loc_wb);
                    memcpy(hs.data() + (static_cast<size_t>(ei) * r_count + r) * loc_sb,
                           rs.data() + static_cast<size_t>(r) * full_sb + c_sb0, loc_sb);
                }
            }
        }
        out.d_w = static_cast<uint8_t*>(ds41_alloc_weight_slab(pool, hw.size(), out.w_pooled));
        out.d_s = static_cast<uint8_t*>(ds41_alloc_weight_slab(pool, hs.size(), out.s_pooled));
        if (!out.d_w || !out.d_s) {
            out.free_gpu();
            return false;
        }
        if (ds41_memcpy_h2d_weight_slab(out.d_w, hw.data(), hw.size(), out.w_pooled) != cudaSuccess ||
            ds41_memcpy_h2d_weight_slab(out.d_s, hs.data(), hs.size(), out.s_pooled) != cudaSuccess) {
            out.free_gpu();
            return false;
        }
        out.E = e_count; out.N = r_count; out.K = c_count; out.is_nvfp4 = false;
        tot_bytes += hw.size() + hs.size();
        return true;
    }

    /* 2. Try per-expert MXFP4: `<mp>.experts.{e}.{proj_name}.{weight,weight_packed}` + `.{weight_scale,weight_scale_inv,scales}` */
    const std::string ep0 = mp + ".experts." + std::to_string(e_start) + "." + proj_name;
    const std::string w_sfx = ts.has(ep0 + ".weight") ? ".weight"
                            : (ts.has(ep0 + ".weight_packed") ? ".weight_packed" : "");
    const std::string s_sfx = ts.has(ep0 + ".weight_scale") ? ".weight_scale"
                            : (ts.has(ep0 + ".weight_scale_inv") ? ".weight_scale_inv"
                            : (ts.has(ep0 + ".scales") ? ".scales" : ""));
    if (w_sfx.empty() || s_sfx.empty()) return false;
    const TensorEntry* w0 = ts.get(ep0 + w_sfx);
    const TensorEntry* s0 = ts.get(ep0 + s_sfx);
    if (!w0 || !s0 || w0->dtype != "U8" || !is_ue8m0_dt(s0->dtype) ||
        w0->shape.size() != 2u || s0->shape.size() != 2u ||
        w0->shape[0] != n_full || w0->shape[1] != full_wb ||
        s0->shape[0] != n_full || s0->shape[1] != full_sb) {
        return false;
    }

    std::vector<uint8_t> hw(static_cast<size_t>(e_count) * r_count * loc_wb);
    std::vector<uint8_t> hs(static_cast<size_t>(e_count) * r_count * loc_sb);
    const bool full_slice = (r_start == 0u && r_count == n_full && c_start == 0u && c_count == k_full);
    std::vector<uint8_t> rw, rs;
    if (!full_slice) {
        rw.resize(static_cast<size_t>(r_count) * full_wb);
        rs.resize(static_cast<size_t>(r_count) * full_sb);
    }
    for (uint32_t ei = 0u; ei < e_count; ++ei) {
        const std::string ep = mp + ".experts." + std::to_string(e_start + ei) + "." + proj_name;
        const TensorEntry* we = ts.get(ep + w_sfx);
        const TensorEntry* se = ts.get(ep + s_sfx);
        if (!we || !se || we->dtype != "U8" || !is_ue8m0_dt(se->dtype)) return false;
        if (full_slice) {
            ts.read_slice(we->file, we->data_off, hw.data() + static_cast<size_t>(ei) * r_count * loc_wb, static_cast<size_t>(r_count) * loc_wb);
            ts.read_slice(se->file, se->data_off, hs.data() + static_cast<size_t>(ei) * r_count * loc_sb, static_cast<size_t>(r_count) * loc_sb);
        } else {
            ts.read_slice(we->file, we->data_off + static_cast<uint64_t>(r_start) * full_wb, rw.data(), rw.size());
            ts.read_slice(se->file, se->data_off + static_cast<uint64_t>(r_start) * full_sb, rs.data(), rs.size());
            for (uint32_t r = 0u; r < r_count; ++r) {
                memcpy(hw.data() + (static_cast<size_t>(ei) * r_count + r) * loc_wb,
                       rw.data() + static_cast<size_t>(r) * full_wb + c_wb0, loc_wb);
                memcpy(hs.data() + (static_cast<size_t>(ei) * r_count + r) * loc_sb,
                       rs.data() + static_cast<size_t>(r) * full_sb + c_sb0, loc_sb);
            }
        }
    }
    out.d_w = static_cast<uint8_t*>(ds41_alloc_weight_slab(pool, hw.size(), out.w_pooled));
    out.d_s = static_cast<uint8_t*>(ds41_alloc_weight_slab(pool, hs.size(), out.s_pooled));
    if (!out.d_w || !out.d_s) {
        out.free_gpu();
        return false;
    }
    if (ds41_memcpy_h2d_weight_slab(out.d_w, hw.data(), hw.size(), out.w_pooled) != cudaSuccess ||
        ds41_memcpy_h2d_weight_slab(out.d_s, hs.data(), hs.size(), out.s_pooled) != cudaSuccess) {
        out.free_gpu();
        return false;
    }
    out.E = e_count; out.N = r_count; out.K = c_count; out.is_nvfp4 = false;
    tot_bytes += hw.size() + hs.size();
    return true;
}

/* Load per-expert ModelOpt NVFP4 (`.weight` U8 + `.weight_scale` F8_E4M3/U8 g16 + optional `.weight_scale_2` F32). */
static inline bool ds41_load_modelopt_nvfp4_experts(
    const TensorStore& ts,
    const std::string& mp,
    const std::string& proj_name,
    uint32_t e_start, uint32_t e_count,
    uint32_t n_full, uint32_t r_start, uint32_t r_count,
    uint32_t k_full, uint32_t c_start, uint32_t c_count,
    Ds41Fp4MoeProj& out,
    uint64_t& tot_bytes,
    bloodengine::spark::BeWeightPool* pool = nullptr)
{
    out.free_gpu();
    if (e_count == 0u || r_count == 0u || c_count == 0u || (c_start & 15u) != 0u) return false;
    const uint32_t full_wb = (k_full + 1u) >> 1u;
    const uint32_t full_sb = (k_full + 15u) >> 4u;
    const uint32_t loc_wb  = (c_count + 1u) >> 1u;
    const uint32_t loc_sb  = (c_count + 15u) >> 4u;
    const uint32_t c_wb0   = c_start >> 1u;
    const uint32_t c_sb0   = c_start >> 4u;

    const std::string ep0 = mp + ".experts." + std::to_string(e_start) + "." + proj_name;
    const TensorEntry* w0 = ts.get(ep0 + ".weight");
    const TensorEntry* s0 = ts.get(ep0 + ".weight_scale");
    if (!w0 || !s0 || w0->dtype != "U8" || (s0->dtype != "F8_E4M3" && s0->dtype != "U8") ||
        w0->shape.size() != 2u || s0->shape.size() != 2u ||
        w0->shape[0] != n_full || w0->shape[1] != full_wb ||
        s0->shape[0] != n_full || s0->shape[1] != full_sb) {
        return false;
    }

    std::vector<uint8_t> hw(static_cast<size_t>(e_count) * r_count * loc_wb);
    std::vector<uint8_t> hs(static_cast<size_t>(e_count) * r_count * loc_sb);
    std::vector<float>   hg(e_count, 1.0f);
    const bool full_slice = (r_start == 0u && r_count == n_full && c_start == 0u && c_count == k_full);
    std::vector<uint8_t> rw, rs;
    if (!full_slice) {
        rw.resize(static_cast<size_t>(r_count) * full_wb);
        rs.resize(static_cast<size_t>(r_count) * full_sb);
    }
    for (uint32_t ei = 0u; ei < e_count; ++ei) {
        const std::string ep = mp + ".experts." + std::to_string(e_start + ei) + "." + proj_name;
        const TensorEntry* we  = ts.get(ep + ".weight");
        const TensorEntry* se  = ts.get(ep + ".weight_scale");
        const TensorEntry* s2e = ts.get(ep + ".weight_scale_2");
        if (!we || !se || we->dtype != "U8") return false;
        if (full_slice) {
            ts.read_slice(we->file, we->data_off, hw.data() + static_cast<size_t>(ei) * r_count * loc_wb, static_cast<size_t>(r_count) * loc_wb);
            ts.read_slice(se->file, se->data_off, hs.data() + static_cast<size_t>(ei) * r_count * loc_sb, static_cast<size_t>(r_count) * loc_sb);
        } else {
            ts.read_slice(we->file, we->data_off + static_cast<uint64_t>(r_start) * full_wb, rw.data(), rw.size());
            ts.read_slice(se->file, se->data_off + static_cast<uint64_t>(r_start) * full_sb, rs.data(), rs.size());
            for (uint32_t r = 0u; r < r_count; ++r) {
                memcpy(hw.data() + (static_cast<size_t>(ei) * r_count + r) * loc_wb,
                       rw.data() + static_cast<size_t>(r) * full_wb + c_wb0, loc_wb);
                memcpy(hs.data() + (static_cast<size_t>(ei) * r_count + r) * loc_sb,
                       rs.data() + static_cast<size_t>(r) * full_sb + c_sb0, loc_sb);
            }
        }
        if (s2e) {
            std::vector<uint8_t> raw_s2;
            if (ts.read_tensor_host(ep + ".weight_scale_2", raw_s2) && !raw_s2.empty()) {
                const float v = host_elem_to_f32(raw_s2.data(), s2e->dtype, 0u);
                hg[ei] = std::isfinite(v) ? v : 1.0f;
            }
        }
    }
    out.d_w = static_cast<uint8_t*>(ds41_alloc_weight_slab(pool, hw.size(), out.w_pooled));
    out.d_s = static_cast<uint8_t*>(ds41_alloc_weight_slab(pool, hs.size(), out.s_pooled));
    if (!out.d_w || !out.d_s ||
        cudaMalloc(&out.d_gmult, hg.size() * sizeof(float)) != cudaSuccess) {
        out.free_gpu();
        return false;
    }
    if (ds41_memcpy_h2d_weight_slab(out.d_w, hw.data(), hw.size(), out.w_pooled) != cudaSuccess ||
        ds41_memcpy_h2d_weight_slab(out.d_s, hs.data(), hs.size(), out.s_pooled) != cudaSuccess ||
        cudaMemcpy(out.d_gmult, hg.data(), hg.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        out.free_gpu();
        return false;
    }
    out.E = e_count; out.N = r_count; out.K = c_count; out.is_nvfp4 = true;
    tot_bytes += hw.size() + hs.size() + hg.size() * sizeof(float);
    return true;
}

/* Load stacked-3D OR per-expert Native GPU EXL3 (1.5/2.0/2.5/3.0/3.5/4.0/6.0/8.0 bpw) MoE experts
 * directly into `Moe3DProj` (`MOE3D_EXL3`) with ZERO CPU dequantization and full 1x/2x/3x/4x EP/TP! */
static inline bool ds41_load_exl3_experts(
    const TensorStore& ts,
    const std::string& mp,
    const std::string& proj_name,
    uint32_t e_start, uint32_t e_count,
    uint32_t n_full, uint32_t r_start, uint32_t r_count,
    uint32_t k_full, uint32_t c_start, uint32_t c_count,
    Moe3DProj& out,
    bool& out_w_pooled,
    uint64_t& tot_bytes,
    bloodengine::spark::BeWeightPool* pool = nullptr)
{
    out = Moe3DProj{};
    out_w_pooled = false;
    if (e_count == 0u || r_count == 0u || c_count == 0u) return false;
    if ((c_start & 127u) != 0u || (r_start & 127u) != 0u) return false;
    const bool full_row_slice = (r_start == 0u && r_count == n_full);
    const bool full_col_slice = (c_start == 0u && c_count == k_full);
    if (!full_row_slice && (r_count & 127u) != 0u) return false;
    if (!full_col_slice && (c_count & 127u) != 0u) return false;

    auto read_f32_vec = [&](const std::string& tname, uint64_t elem_off, size_t count, float* dst) -> bool {
        const TensorEntry* te = ts.get(tname);
        if (!te || count == 0u) return false;
        const size_t esz = (te->dtype == "F32") ? 4u : 2u;
        if ((elem_off + count) * esz > te->byte_len) return false;
        if (te->dtype == "F32") {
            return ts.read_slice(te->file, te->data_off + elem_off * 4ULL, dst, count * 4ULL);
        }
        std::vector<uint8_t> raw(count * esz);
        if (!ts.read_slice(te->file, te->data_off + elem_off * esz, raw.data(), raw.size())) return false;
        for (size_t i = 0u; i < count; ++i) dst[i] = host_elem_to_f32(raw.data(), te->dtype, i);
        return true;
    };

    auto detect_variant = [&](const std::string& pfx) -> uint32_t {
        if (ts.has(pfx + ".mul1")) return 2u;
        if (ts.has(pfx + ".mcg"))  return 1u;
        return 2u; /* Default EXL3 MUL1 codebook */
    };

    /* 1. Try stacked-3D EXL3: `<mp>.experts.<proj_name>.trellis` [E, K_pad/16, N_pad/16, 8*bits2] */
    const std::string s_base = mp + ".experts." + proj_name;
    const TensorEntry* st = ts.get(s_base + ".trellis");
    const std::string s_su_name = ts.has(s_base + ".suh") ? (s_base + ".suh") : (s_base + ".su");
    const std::string s_sv_name = ts.has(s_base + ".svh") ? (s_base + ".svh") : (s_base + ".sv");
    const TensorEntry* s_su = ts.get(s_su_name);
    const TensorEntry* s_sv = ts.get(s_sv_name);
    if (st && s_su && s_sv && st->shape.size() == 4u && st->shape[0] >= e_start + e_count) {
        const uint32_t tk_full = static_cast<uint32_t>(st->shape[1]);
        const uint32_t tn_full = static_cast<uint32_t>(st->shape[2]);
        const uint32_t words   = static_cast<uint32_t>(st->shape[3]);
        const uint32_t bits2   = words >> 3u;
        const uint32_t k_pad_f = tk_full << 4u;
        const uint32_t n_pad_f = tn_full << 4u;
        if (bits2 >= 2u && bits2 <= 16u && (words & 7u) == 0u &&
            (tk_full & 7u) == 0u && (tn_full & 7u) == 0u &&
            k_pad_f >= k_full && n_pad_f >= n_full)
        {
            const uint32_t k_pad_loc = full_col_slice ? k_pad_f : c_count;
            const uint32_t n_pad_loc = full_row_slice ? n_pad_f : r_count;
            const uint32_t tk_off = c_start >> 4u, tk_loc = k_pad_loc >> 4u;
            const uint32_t tn_off = r_start >> 4u, tn_loc = n_pad_loc >> 4u;
            const size_t exp_u16_full = static_cast<size_t>(tk_full) * tn_full * words;
            const size_t exp_u16_loc  = static_cast<size_t>(tk_loc)  * tn_loc  * words;
            std::vector<uint16_t> htrel(static_cast<size_t>(e_count) * exp_u16_loc);
            if (tk_off == 0u && tk_loc == tk_full && tn_off == 0u && tn_loc == tn_full) {
                if (!ts.read_slice(st->file, st->data_off + static_cast<uint64_t>(e_start) * exp_u16_full * 2ULL,
                                   htrel.data(), htrel.size() * 2ULL)) return false;
            } else {
                const size_t slice_bytes = static_cast<size_t>(tn_loc) * words * 2ULL;
                const size_t full_k_b    = static_cast<size_t>(tn_full) * words * 2ULL;
                const uint64_t col_b_off = static_cast<uint64_t>(tn_off) * words * 2ULL;
                for (uint32_t ei = 0u; ei < e_count; ++ei) {
                    const uint64_t e_off = st->data_off + static_cast<uint64_t>(e_start + ei) * exp_u16_full * 2ULL;
                    for (uint32_t ik = 0u; ik < tk_loc; ++ik) {
                        const uint64_t off = e_off + static_cast<uint64_t>(tk_off + ik) * full_k_b + col_b_off;
                        if (!ts.read_slice(st->file, off,
                                           reinterpret_cast<uint8_t*>(htrel.data()) +
                                               (static_cast<size_t>(ei) * tk_loc + ik) * slice_bytes,
                                           slice_bytes)) return false;
                    }
                }
            }

            const bool su_per_e = (s_su->shape.size() == 2u && s_su->shape[0] >= e_start + e_count);
            const size_t su_loc_stride = su_per_e ? static_cast<size_t>(c_count) : static_cast<size_t>(k_pad_loc);
            std::vector<float> hsu(static_cast<size_t>(su_per_e ? e_count : 1u) * su_loc_stride, 1.0f);
            if (su_per_e) {
                const uint64_t su_stride = s_su->shape[1];
                for (uint32_t ei = 0u; ei < e_count; ++ei) {
                    if (!read_f32_vec(s_su_name, static_cast<uint64_t>(e_start + ei) * su_stride + c_start,
                                      std::min<size_t>(c_count, static_cast<size_t>(su_stride - c_start)),
                                      hsu.data() + static_cast<size_t>(ei) * c_count)) return false;
                }
            } else {
                const uint64_t su_len = s_su->shape.empty() ? 0ULL : s_su->shape[0];
                if (c_start >= su_len || !read_f32_vec(s_su_name, c_start,
                        std::min<size_t>(c_count, static_cast<size_t>(su_len - c_start)), hsu.data())) return false;
            }

            std::vector<float> hsv(static_cast<size_t>(e_count) * r_count, 1.0f);
            if (s_sv->shape.size() == 2u && s_sv->shape[0] >= e_start + e_count) {
                const uint64_t sv_stride = s_sv->shape[1];
                for (uint32_t ei = 0u; ei < e_count; ++ei) {
                    if (!read_f32_vec(s_sv_name, static_cast<uint64_t>(e_start + ei) * sv_stride + r_start,
                                      std::min<size_t>(r_count, static_cast<size_t>(sv_stride - r_start)),
                                      hsv.data() + static_cast<size_t>(ei) * r_count)) return false;
                }
            } else {
                return false;
            }

            void*  d_w  = ds41_alloc_weight_slab(pool, htrel.size() * 2ULL, out_w_pooled);
            float* d_sv = nullptr;
            float* d_su = nullptr;
            if (!d_w ||
                cudaMalloc(&d_sv, hsv.size() * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_su, hsu.size() * sizeof(float)) != cudaSuccess) {
                if (d_w && !out_w_pooled) cudaFree(d_w);
                if (d_sv) cudaFree(d_sv);
                if (d_su) cudaFree(d_su);
                out_w_pooled = false;
                return false;
            }
            if (ds41_memcpy_h2d_weight_slab(d_w, htrel.data(), htrel.size() * 2ULL, out_w_pooled) != cudaSuccess ||
                cudaMemcpy(d_sv, hsv.data(), hsv.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(d_su, hsu.data(), hsu.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
                if (d_w && !out_w_pooled) cudaFree(d_w);
                if (d_sv) cudaFree(d_sv);
                if (d_su) cudaFree(d_su);
                out_w_pooled = false;
                return false;
            }
            tot_bytes += htrel.size() * 2ULL + (hsv.size() + hsu.size()) * sizeof(float);

            out.kind               = bloodengine::spark::moe3d::MOE3D_EXL3;
            out.E                  = e_count;
            out.N                  = r_count;
            out.K                  = c_count;
            out.bits               = bits2;
            out.wpr                = words;
            out.exl3_bits2         = bits2;
            out.exl3_variant       = detect_variant(s_base);
            out.exl3_n_pad         = n_pad_loc;
            out.exl3_k_pad         = k_pad_loc;
            out.exl3_su_per_expert = su_per_e ? 1u : 0u;
            out.d_w                = d_w;
            out.d_s                = d_sv;
            out.d_su               = d_su;
            out.row_offset         = 0u;
            out.stride_n           = r_count;
            return true;
        }
    }

    /* 2. Try per-expert EXL3: `<mp>.experts.{e}.{proj_name}.trellis` [K_pad/16, N_pad/16, 8*bits2] */
    const std::string ep0 = mp + ".experts." + std::to_string(e_start) + "." + proj_name;
    const TensorEntry* t0 = ts.get(ep0 + ".trellis");
    if (!t0 || t0->shape.size() != 3u) return false;
    const uint32_t tk_full = static_cast<uint32_t>(t0->shape[0]);
    const uint32_t tn_full = static_cast<uint32_t>(t0->shape[1]);
    const uint32_t words   = static_cast<uint32_t>(t0->shape[2]);
    const uint32_t bits2   = words >> 3u;
    const uint32_t k_pad_f = tk_full << 4u;
    const uint32_t n_pad_f = tn_full << 4u;
    if (bits2 < 2u || bits2 > 16u || (words & 7u) != 0u || (tk_full & 7u) != 0u || (tn_full & 7u) != 0u ||
        k_pad_f < k_full || n_pad_f < n_full) {
        return false;
    }

    const uint32_t k_pad_loc = full_col_slice ? k_pad_f : c_count;
    const uint32_t n_pad_loc = full_row_slice ? n_pad_f : r_count;
    const uint32_t tk_off = c_start >> 4u, tk_loc = k_pad_loc >> 4u;
    const uint32_t tn_off = r_start >> 4u, tn_loc = n_pad_loc >> 4u;
    const size_t exp_u16_loc = static_cast<size_t>(tk_loc) * tn_loc * words;
    std::vector<uint16_t> htrel(static_cast<size_t>(e_count) * exp_u16_loc);
    std::vector<float>    hsu(static_cast<size_t>(e_count) * c_count, 1.0f);
    std::vector<float>    hsv(static_cast<size_t>(e_count) * r_count, 1.0f);

    const uint32_t variant = detect_variant(ep0);
    const size_t slice_bytes = static_cast<size_t>(tn_loc) * words * 2ULL;
    const size_t full_k_b    = static_cast<size_t>(tn_full) * words * 2ULL;
    const uint64_t col_b_off = static_cast<uint64_t>(tn_off) * words * 2ULL;
    for (uint32_t ei = 0u; ei < e_count; ++ei) {
        const std::string ep = mp + ".experts." + std::to_string(e_start + ei) + "." + proj_name;
        const TensorEntry* te = ts.get(ep + ".trellis");
        if (!te || te->shape != t0->shape) return false;
        if (tn_off == 0u && tn_loc == tn_full) {
            const uint64_t off = te->data_off + static_cast<uint64_t>(tk_off) * full_k_b;
            if (!ts.read_slice(te->file, off,
                               htrel.data() + static_cast<size_t>(ei) * exp_u16_loc,
                               exp_u16_loc * 2ULL)) return false;
        } else {
            for (uint32_t ik = 0u; ik < tk_loc; ++ik) {
                const uint64_t off = te->data_off + static_cast<uint64_t>(tk_off + ik) * full_k_b + col_b_off;
                if (!ts.read_slice(te->file, off,
                                   reinterpret_cast<uint8_t*>(htrel.data()) +
                                       (static_cast<size_t>(ei) * tk_loc + ik) * slice_bytes,
                                   slice_bytes)) return false;
            }
        }
        const std::string su_n = ts.has(ep + ".suh") ? (ep + ".suh") : (ep + ".su");
        const std::string sv_n = ts.has(ep + ".svh") ? (ep + ".svh") : (ep + ".sv");
        const TensorEntry* psu = ts.get(su_n);
        const TensorEntry* psv = ts.get(sv_n);
        if (!psu || !psv || psu->shape.empty() || psv->shape.empty()) return false;
        if (!read_f32_vec(su_n, c_start, std::min<size_t>(c_count, static_cast<size_t>(psu->shape[0] - c_start)),
                          hsu.data() + static_cast<size_t>(ei) * c_count) ||
            !read_f32_vec(sv_n, r_start, std::min<size_t>(r_count, static_cast<size_t>(psv->shape[0] - r_start)),
                          hsv.data() + static_cast<size_t>(ei) * r_count)) return false;
    }

    void*  d_w  = ds41_alloc_weight_slab(pool, htrel.size() * 2ULL, out_w_pooled);
    float* d_sv = nullptr;
    float* d_su = nullptr;
    if (!d_w ||
        cudaMalloc(&d_sv, hsv.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_su, hsu.size() * sizeof(float)) != cudaSuccess) {
        if (d_w && !out_w_pooled) cudaFree(d_w);
        if (d_sv) cudaFree(d_sv);
        if (d_su) cudaFree(d_su);
        out_w_pooled = false;
        return false;
    }
    if (ds41_memcpy_h2d_weight_slab(d_w, htrel.data(), htrel.size() * 2ULL, out_w_pooled) != cudaSuccess ||
        cudaMemcpy(d_sv, hsv.data(), hsv.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_su, hsu.data(), hsu.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        if (d_w && !out_w_pooled) cudaFree(d_w);
        if (d_sv) cudaFree(d_sv);
        if (d_su) cudaFree(d_su);
        out_w_pooled = false;
        return false;
    }
    tot_bytes += htrel.size() * 2ULL + (hsv.size() + hsu.size()) * sizeof(float);

    out.kind               = bloodengine::spark::moe3d::MOE3D_EXL3;
    out.E                  = e_count;
    out.N                  = r_count;
    out.K                  = c_count;
    out.bits               = bits2;
    out.wpr                = words;
    out.exl3_bits2         = bits2;
    out.exl3_variant       = variant;
    out.exl3_n_pad         = n_pad_loc;
    out.exl3_k_pad         = k_pad_loc;
    out.exl3_su_per_expert = 1u;
    out.d_w                = d_w;
    out.d_s                = d_sv;
    out.d_su               = d_su;
    out.row_offset         = 0u;
    out.stride_n           = r_count;
    return true;
}

/* ============================================================================
 * 2c. Strata NVMe Offload Probe for DeepSeek-V4.1-Flash-1214
 *     Supports MXFP4 (stacked & per-expert), NVFP4 (ModelOpt & CT), JANGHT
 *     (JANGT+JANGT / JANGT+JANGH2), MXFP8, Affine, and BF16 with 0 B RAM tier!
 * ============================================================================ */

struct Ds41PendingStrataLayer {
    uint32_t backbone_layer = 0u;
    uint32_t strata_layer   = 0u;
    Ds41StrataSlotLayout layout{};
    std::vector<BeStrataExpertDesc> descs;
};

static inline uint32_t ds41_scale_dtype_code(const std::string& dt) noexcept {
    if (dt == "F16")  return 1u;
    if (dt == "BF16") return 2u;
    return 0u; /* F32 */
}

static inline bool ds41_strata_probe_layer_experts(
    const TensorStore& ts,
    const std::string& mp,
    uint32_t e_start, uint32_t e_count,
    uint32_t moe_inter, uint32_t H,
    uint32_t strata_layer_idx,
    std::unordered_map<std::string, uint32_t>& shard_map,
    std::vector<std::string>& shard_paths,
    Ds41StrataSlotLayout& out_layout,
    std::vector<BeStrataExpertDesc>& out_descs,
    BeJangtParams& out_jp_gu,
    BeJangtParams& out_jp_dn,
    std::string& out_jang_g_pfx,
    std::string& out_jang_u_pfx,
    std::string& out_jang_d_pfx)
{
    out_layout = Ds41StrataSlotLayout{};
    out_descs.clear();
    out_jp_gu = BeJangtParams{};
    out_jp_dn = BeJangtParams{};
    out_jang_g_pfx.clear();
    out_jang_u_pfx.clear();
    out_jang_d_pfx.clear();
    if (ts.is_gguf || e_count == 0u || moe_inter == 0u || H == 0u) return false;

    auto get_file_idx = [&](const std::string& path) -> uint32_t {
        auto it = shard_map.find(path);
        if (it != shard_map.end()) return it->second;
        const uint32_t idx = static_cast<uint32_t>(shard_paths.size());
        shard_map.emplace(path, idx);
        shard_paths.push_back(path);
        return idx;
    };

    const uint32_t gu_wb   = (H + 1u) >> 1u;
    const uint32_t dn_wb   = (moe_inter + 1u) >> 1u;
    const uint32_t gu_sb32 = (H + 31u) >> 5u;
    const uint32_t dn_sb32 = (moe_inter + 31u) >> 5u;
    const uint32_t gu_sb16 = (H + 15u) >> 4u;

    /* Case 1: Stacked-3D MXFP4 (native DS4.1-1214!) */
    for (const auto& names : std::vector<std::array<std::string, 3>>{
            {"gate_proj", "up_proj", "down_proj"}, {"w1", "w3", "w2"}}) {
        const std::string gb = mp + ".experts." + names[0];
        const std::string ub = mp + ".experts." + names[1];
        const std::string db = mp + ".experts." + names[2];
        const TensorEntry* gw = ts.get(gb + ".weight"); if (!gw) gw = ts.get(gb + ".weight_packed");
        const TensorEntry* gs = ts.get(gb + ".weight_scale"); if (!gs) gs = ts.get(gb + ".weight_scale_inv"); if (!gs) gs = ts.get(gb + ".scales");
        const TensorEntry* uw = ts.get(ub + ".weight"); if (!uw) uw = ts.get(ub + ".weight_packed");
        const TensorEntry* us = ts.get(ub + ".weight_scale"); if (!us) us = ts.get(ub + ".weight_scale_inv"); if (!us) us = ts.get(ub + ".scales");
        const TensorEntry* dw = ts.get(db + ".weight"); if (!dw) dw = ts.get(db + ".weight_packed");
        const TensorEntry* ds = ts.get(db + ".weight_scale"); if (!ds) ds = ts.get(db + ".weight_scale_inv"); if (!ds) ds = ts.get(db + ".scales");
        if (gw && gs && uw && us && dw && ds &&
            gw->dtype == "U8" && (gs->dtype == "U8" || gs->dtype == "F8_E8M0") &&
            gw->shape.size() == 3u && gs->shape.size() == 3u &&
            dw->shape.size() == 3u && ds->shape.size() == 3u &&
            gw->shape[0] >= e_start + e_count && gw->shape[1] == moe_inter && gw->shape[2] == gu_wb &&
            gs->shape[1] == moe_inter && gs->shape[2] == gu_sb32 &&
            dw->shape[1] == H && dw->shape[2] == dn_wb && ds->shape[1] == H && ds->shape[2] == dn_sb32) {
            const uint64_t g_wb_b = static_cast<uint64_t>(moe_inter) * gu_wb;
            const uint64_t g_sb_b = static_cast<uint64_t>(moe_inter) * gu_sb32;
            const uint64_t d_wb_b = static_cast<uint64_t>(H) * dn_wb;
            const uint64_t d_sb_b = static_cast<uint64_t>(H) * dn_sb32;
            const uint32_t fgw = get_file_idx(gw->file), fgs = get_file_idx(gs->file);
            const uint32_t fuw = get_file_idx(uw->file), fus = get_file_idx(us->file);
            const uint32_t fdw = get_file_idx(dw->file), fds = get_file_idx(ds->file);
            out_descs.resize(e_count);
            for (uint32_t ei = 0u; ei < e_count; ++ei) {
                const uint64_t eg = static_cast<uint64_t>(e_start + ei);
                BeStrataExpertDesc& d = out_descs[ei];
                d.layer_idx  = strata_layer_idx;
                d.expert_idx = ei;
                d.codec      = BeStrataCodec::NVFP4;
                d.flags      = BE_STRATA_FLAG_MULTI_TENSOR;
                uint32_t ogw = 0u, ogs = 0u, ouw = 0u, ous = 0u, odw = 0u, ods = 0u;
                auto push_sl = [&](uint32_t fidx, uint64_t base_off, uint64_t bytes, BeStrataTensorRole role, uint32_t& off_out) -> bool {
                    const uint32_t off = be_strata_align_up_u32(d.total_bytes, 16u);
                    if (!d.add_extent(fidx, base_off + eg * bytes, bytes, role, BeStrataCodec::NVFP4, 4u, 16u)) return false;
                    off_out = off;
                    return true;
                };
                if (!push_sl(fgw, gw->data_off, g_wb_b, BeStrataTensorRole::GATE_WEIGHT, ogw) ||
                    !push_sl(fgs, gs->data_off, g_sb_b, BeStrataTensorRole::GATE_SCALES, ogs) ||
                    !push_sl(fuw, uw->data_off, g_wb_b, BeStrataTensorRole::UP_WEIGHT,   ouw) ||
                    !push_sl(fus, us->data_off, g_sb_b, BeStrataTensorRole::UP_SCALES,   ous) ||
                    !push_sl(fdw, dw->data_off, d_wb_b, BeStrataTensorRole::DOWN_WEIGHT, odw) ||
                    !push_sl(fds, ds->data_off, d_sb_b, BeStrataTensorRole::DOWN_SCALES, ods)) {
                    return false;
                }
                if (ei == 0u) {
                    out_layout.codec      = kDs41StrataCodecMxfp4;
                    out_layout.down_codec = kDs41StrataCodecMxfp4;
                    out_layout.I_loc = moe_inter; out_layout.H = H; out_layout.bits = 4u; out_layout.gs = 32u;
                    out_layout.off_gw = ogw; out_layout.off_gs = ogs; out_layout.off_gb = kDs41StrataNoOffset;
                    out_layout.off_uw = ouw; out_layout.off_us = ous; out_layout.off_ub = kDs41StrataNoOffset;
                    out_layout.off_dw = odw; out_layout.off_ds = ods; out_layout.off_db = kDs41StrataNoOffset;
                }
            }
            return true;
        }
    }

    /* Case 2: Per-expert MXFP4 */
    for (const auto& names : std::vector<std::array<std::string, 3>>{
            {"gate_proj", "up_proj", "down_proj"}, {"w1", "w3", "w2"}}) {
        const std::string ep0 = mp + ".experts." + std::to_string(e_start) + "." + names[0];
        const std::string ws = ts.has(ep0 + ".weight") ? ".weight" : (ts.has(ep0 + ".weight_packed") ? ".weight_packed" : "");
        const std::string ss = ts.has(ep0 + ".weight_scale") ? ".weight_scale"
                             : (ts.has(ep0 + ".weight_scale_inv") ? ".weight_scale_inv"
                             : (ts.has(ep0 + ".scales") ? ".scales" : ""));
        if (ws.empty() || ss.empty()) continue;
        const TensorEntry* gw0 = ts.get(ep0 + ws);
        const TensorEntry* gs0 = ts.get(ep0 + ss);
        if (!gw0 || !gs0 || gw0->dtype != "U8" || (gs0->dtype != "U8" && gs0->dtype != "F8_E8M0") ||
            gw0->shape.size() != 2u || gs0->shape.size() != 2u ||
            gw0->shape[0] != moe_inter || gw0->shape[1] != gu_wb ||
            gs0->shape[0] != moe_inter || gs0->shape[1] != gu_sb32) {
            continue;
        }
        out_descs.resize(e_count);
        bool ok_all = true;
        for (uint32_t ei = 0u; ei < e_count; ++ei) {
            const std::string ep = mp + ".experts." + std::to_string(e_start + ei);
            const TensorEntry* gw = ts.get(ep + "." + names[0] + ws);
            const TensorEntry* gs = ts.get(ep + "." + names[0] + ss);
            const TensorEntry* uw = ts.get(ep + "." + names[1] + ws);
            const TensorEntry* us = ts.get(ep + "." + names[1] + ss);
            const TensorEntry* dw = ts.get(ep + "." + names[2] + ws);
            const TensorEntry* ds = ts.get(ep + "." + names[2] + ss);
            if (!gw || !gs || !uw || !us || !dw || !ds) { ok_all = false; break; }
            BeStrataExpertDesc& d = out_descs[ei];
            d.layer_idx = strata_layer_idx; d.expert_idx = ei;
            d.codec = BeStrataCodec::NVFP4; d.flags = BE_STRATA_FLAG_MULTI_TENSOR;
            uint32_t ogw = 0u, ogs = 0u, ouw = 0u, ous = 0u, odw = 0u, ods = 0u;
            auto push_te = [&](const TensorEntry* te, BeStrataTensorRole role, uint32_t& off_out) -> bool {
                const uint32_t off = be_strata_align_up_u32(d.total_bytes, 16u);
                if (!d.add_extent(get_file_idx(te->file), te->data_off, te->byte_len, role, BeStrataCodec::NVFP4, 4u, 16u)) return false;
                off_out = off;
                return true;
            };
            if (!push_te(gw, BeStrataTensorRole::GATE_WEIGHT, ogw) ||
                !push_te(gs, BeStrataTensorRole::GATE_SCALES, ogs) ||
                !push_te(uw, BeStrataTensorRole::UP_WEIGHT,   ouw) ||
                !push_te(us, BeStrataTensorRole::UP_SCALES,   ous) ||
                !push_te(dw, BeStrataTensorRole::DOWN_WEIGHT, odw) ||
                !push_te(ds, BeStrataTensorRole::DOWN_SCALES, ods)) {
                ok_all = false;
                break;
            }
            if (ei == 0u) {
                out_layout.codec      = kDs41StrataCodecMxfp4;
                out_layout.down_codec = kDs41StrataCodecMxfp4;
                out_layout.I_loc = moe_inter; out_layout.H = H; out_layout.bits = 4u; out_layout.gs = 32u;
                out_layout.off_gw = ogw; out_layout.off_gs = ogs; out_layout.off_gb = kDs41StrataNoOffset;
                out_layout.off_uw = ouw; out_layout.off_us = ous; out_layout.off_ub = kDs41StrataNoOffset;
                out_layout.off_dw = odw; out_layout.off_ds = ods; out_layout.off_db = kDs41StrataNoOffset;
            } else if (ogw != out_layout.off_gw || ogs != out_layout.off_gs ||
                       ouw != out_layout.off_uw || ous != out_layout.off_us ||
                       odw != out_layout.off_dw || ods != out_layout.off_ds) {
                ok_all = false;
                break;
            }
        }
        if (ok_all) return true;
        out_descs.clear();
    }

    /* Case 3: Per-expert NVFP4 (ModelOpt & Compressed-Tensors) */
    for (const auto& names : std::vector<std::array<std::string, 3>>{
            {"gate_proj", "up_proj", "down_proj"}, {"w1", "w3", "w2"}}) {
        const std::string ep0 = mp + ".experts." + std::to_string(e_start) + "." + names[0];
        const bool is_ct = ts.has(ep0 + ".weight_packed");
        const std::string ws  = is_ct ? ".weight_packed" : ".weight";
        const std::string ss  = ".weight_scale";
        const std::string gs2 = is_ct ? ".weight_global_scale" : ".weight_scale_2";
        const TensorEntry* gw0 = ts.get(ep0 + ws);
        const TensorEntry* gs0 = ts.get(ep0 + ss);
        if (!gw0 || !gs0 || gw0->dtype != "U8" || (gs0->dtype != "F8_E4M3" && gs0->dtype != "U8") ||
            gw0->shape.size() != 2u || gs0->shape.size() != 2u ||
            gw0->shape[0] != moe_inter || gw0->shape[1] != gu_wb ||
            gs0->shape[0] != moe_inter || gs0->shape[1] != gu_sb16) {
            continue;
        }
        out_descs.resize(e_count);
        bool ok_all = true;
        for (uint32_t ei = 0u; ei < e_count; ++ei) {
            const std::string ep = mp + ".experts." + std::to_string(e_start + ei);
            const TensorEntry* gw  = ts.get(ep + "." + names[0] + ws);
            const TensorEntry* gs  = ts.get(ep + "." + names[0] + ss);
            const TensorEntry* gb  = ts.get(ep + "." + names[0] + gs2);
            const TensorEntry* uw  = ts.get(ep + "." + names[1] + ws);
            const TensorEntry* us  = ts.get(ep + "." + names[1] + ss);
            const TensorEntry* ub  = ts.get(ep + "." + names[1] + gs2);
            const TensorEntry* dw  = ts.get(ep + "." + names[2] + ws);
            const TensorEntry* ds  = ts.get(ep + "." + names[2] + ss);
            const TensorEntry* db  = ts.get(ep + "." + names[2] + gs2);
            if (!gw || !gs || !uw || !us || !dw || !ds) { ok_all = false; break; }
            if ((gb && (gb->dtype != "F32" || gb->byte_len != 4ULL)) ||
                (ub && (ub->dtype != "F32" || ub->byte_len != 4ULL)) ||
                (db && (db->dtype != "F32" || db->byte_len != 4ULL))) {
                ok_all = false;
                break;
            }
            BeStrataExpertDesc& d = out_descs[ei];
            d.layer_idx = strata_layer_idx; d.expert_idx = ei;
            d.codec = BeStrataCodec::NVFP4; d.flags = BE_STRATA_FLAG_MULTI_TENSOR;
            uint32_t ogw = 0u, ogs = 0u, ogb = kDs41StrataNoOffset;
            uint32_t ouw = 0u, ous = 0u, oub = kDs41StrataNoOffset;
            uint32_t odw = 0u, ods = 0u, odb = kDs41StrataNoOffset;
            auto push_te = [&](const TensorEntry* te, BeStrataTensorRole role, uint32_t& off_out) -> bool {
                const uint32_t off = be_strata_align_up_u32(d.total_bytes, 16u);
                if (!d.add_extent(get_file_idx(te->file), te->data_off, te->byte_len, role, BeStrataCodec::NVFP4, 4u, 16u)) return false;
                off_out = off;
                return true;
            };
            if (!push_te(gw, BeStrataTensorRole::GATE_WEIGHT, ogw) ||
                !push_te(gs, BeStrataTensorRole::GATE_SCALES, ogs) ||
                (gb && !push_te(gb, BeStrataTensorRole::SCALE2, ogb)) ||
                !push_te(uw, BeStrataTensorRole::UP_WEIGHT,   ouw) ||
                !push_te(us, BeStrataTensorRole::UP_SCALES,   ous) ||
                (ub && !push_te(ub, BeStrataTensorRole::SCALE2, oub)) ||
                !push_te(dw, BeStrataTensorRole::DOWN_WEIGHT, odw) ||
                !push_te(ds, BeStrataTensorRole::DOWN_SCALES, ods) ||
                (db && !push_te(db, BeStrataTensorRole::SCALE2, odb))) {
                ok_all = false;
                break;
            }
            if (ei == 0u) {
                out_layout.codec      = kDs41StrataCodecNvfp4;
                out_layout.down_codec = kDs41StrataCodecNvfp4;
                out_layout.I_loc = moe_inter; out_layout.H = H; out_layout.bits = 4u; out_layout.gs = 16u;
                out_layout.invert_global_scale = is_ct ? 1u : 0u;
                out_layout.off_gw = ogw; out_layout.off_gs = ogs; out_layout.off_gb = ogb;
                out_layout.off_uw = ouw; out_layout.off_us = ous; out_layout.off_ub = oub;
                out_layout.off_dw = odw; out_layout.off_ds = ods; out_layout.off_db = odb;
            } else if (ogw != out_layout.off_gw || ogs != out_layout.off_gs || ogb != out_layout.off_gb ||
                       ouw != out_layout.off_uw || ous != out_layout.off_us || oub != out_layout.off_ub ||
                       odw != out_layout.off_dw || ods != out_layout.off_ds || odb != out_layout.off_db) {
                ok_all = false;
                break;
            }
        }
        if (ok_all) return true;
        out_descs.clear();
    }

    /* Case 4: Stacked-3D JANGT / JANGHT (JANGT gate/up + JANGT or JANGH2 down) */
    for (const auto& names : std::vector<std::array<std::string, 3>>{
            {"gate_proj", "up_proj", "down_proj"}, {"w1", "w3", "w2"}}) {
        const std::string gp = mp + ".experts." + names[0];
        const std::string up = mp + ".experts." + names[1];
        const std::string dp = mp + ".experts." + names[2];
        const TensorEntry* gw = ts.get(gp + ".jt_packed");
        const TensorEntry* gs = ts.get(gp + ".jt_scale");
        const TensorEntry* uw = ts.get(up + ".jt_packed");
        const TensorEntry* us = ts.get(up + ".jt_scale");
        if (!gw || !gs || !uw || !us || !ts.has(gp + ".jt_su") || !ts.has(up + ".jt_su")) continue;
        if (gw->shape.size() != 3u || uw->shape.size() != 3u ||
            gw->shape[0] < e_start + e_count || gw->shape[1] != moe_inter ||
            uw->shape[1] != moe_inter || gw->shape[2] != uw->shape[2] ||
            (H & 127u) != 0u || (moe_inter & 127u) != 0u) continue;
        const uint32_t gu_w = static_cast<uint32_t>(gw->shape[2]);
        BeJangtParams jp_gu{};
        if (!be_jangt_resolve_rate(H, gu_w, &jp_gu) || jp_gu.b2 < 2u || jp_gu.b2 > 6u) continue;
        if (gs->dtype != us->dtype) continue;

        const bool dn_is_jangt  = ts.has(dp + ".jt_packed") && ts.has(dp + ".jt_scale") && ts.has(dp + ".jt_su");
        const bool dn_is_jangh2 = !dn_is_jangt && ts.has(dp + ".tq2_packed") && ts.has(dp + ".tq2_scales");
        if (!dn_is_jangt && !dn_is_jangh2) continue;

        const TensorEntry* dw = ts.get(dp + (dn_is_jangt ? ".jt_packed" : ".tq2_packed"));
        const TensorEntry* ds = ts.get(dp + (dn_is_jangt ? ".jt_scale"  : ".tq2_scales"));
        if (!dw || !ds || dw->shape.size() != 3u || dw->shape[0] < e_start + e_count || dw->shape[1] != H) continue;
        const uint32_t dn_w = static_cast<uint32_t>(dw->shape[2]);
        BeJangtParams jp_dn{};
        uint32_t dn_bits = 0u;
        if (dn_is_jangt) {
            if (!be_jangt_resolve_rate(moe_inter, dn_w, &jp_dn) || jp_dn.b2 < 2u || jp_dn.b2 > 6u) continue;
            dn_bits = jp_dn.b2;
        } else {
            dn_bits = (dn_w * 32u) / moe_inter;
            if (dn_bits < 2u || dn_bits > 4u || (moe_inter * dn_bits) != dn_w * 32u) continue;
        }

        const TensorEntry* gwo = ts.get(gp + ".jt_wout");
        const TensorEntry* uwo = ts.get(up + ".jt_wout");
        const TensorEntry* dwo = dn_is_jangt ? ts.get(dp + ".jt_wout") : nullptr;
        uint32_t n_out_gu = 0u, n_out_dn = 0u;
        if (gwo && uwo && gwo->dtype == "F16" && uwo->dtype == "F16" &&
            gwo->shape.size() == 3u && uwo->shape.size() == 3u && gwo->shape[2] == uwo->shape[2] &&
            ts.has(gp + ".jt_ocol") && ts.has(up + ".jt_ocol")) {
            n_out_gu = static_cast<uint32_t>(gwo->shape[2]);
        } else {
            gwo = uwo = nullptr;
        }
        if (dwo && dwo->dtype == "F16" && dwo->shape.size() == 3u && ts.has(dp + ".jt_ocol")) {
            n_out_dn = static_cast<uint32_t>(dwo->shape[2]);
        } else {
            dwo = nullptr;
        }

        const size_t gu_se = (gs->dtype == "F32") ? 4u : 2u;
        const size_t dn_se = (ds->dtype == "F32") ? 4u : 2u;
        const uint64_t g_wb_b  = static_cast<uint64_t>(moe_inter) * gu_w * 4ULL;
        const uint64_t g_sb_b  = static_cast<uint64_t>(moe_inter) * gu_se;
        const uint64_t g_wo_b  = static_cast<uint64_t>(moe_inter) * n_out_gu * 2ULL;
        const uint64_t d_wb_b  = static_cast<uint64_t>(H) * dn_w * 4ULL;
        const uint64_t d_sb_b  = static_cast<uint64_t>(H) * dn_se;
        const uint64_t d_wo_b  = static_cast<uint64_t>(H) * n_out_dn * 2ULL;
        const uint32_t fgw = get_file_idx(gw->file), fgs = get_file_idx(gs->file);
        const uint32_t fuw = get_file_idx(uw->file), fus = get_file_idx(us->file);
        const uint32_t fdw = get_file_idx(dw->file), fds = get_file_idx(ds->file);
        const uint32_t fgwo = gwo ? get_file_idx(gwo->file) : 0u;
        const uint32_t fuwo = uwo ? get_file_idx(uwo->file) : 0u;
        const uint32_t fdwo = dwo ? get_file_idx(dwo->file) : 0u;

        out_descs.resize(e_count);
        bool ok_all = true;
        for (uint32_t ei = 0u; ei < e_count; ++ei) {
            const uint64_t eg = static_cast<uint64_t>(e_start + ei);
            BeStrataExpertDesc& d = out_descs[ei];
            d.layer_idx  = strata_layer_idx;
            d.expert_idx = ei;
            d.codec      = BeStrataCodec::JANGT;
            d.flags      = BE_STRATA_FLAG_MULTI_TENSOR;
            uint32_t ogw = 0u, ogs = 0u, ogb = kDs41StrataNoOffset;
            uint32_t ouw = 0u, ous = 0u, oub = kDs41StrataNoOffset;
            uint32_t odw = 0u, ods = 0u, odb = kDs41StrataNoOffset;
            auto push_sl = [&](uint32_t fidx, uint64_t base_off, uint64_t bytes, BeStrataTensorRole role, BeStrataCodec c, uint16_t b, uint32_t& off_out) -> bool {
                const uint32_t off = be_strata_align_up_u32(d.total_bytes, 16u);
                if (!d.add_extent(fidx, base_off + eg * bytes, bytes, role, c, b, 16u)) return false;
                off_out = off;
                return true;
            };
            const BeStrataCodec dc = dn_is_jangt ? BeStrataCodec::JANGT : BeStrataCodec::JANGH2;
            if (!push_sl(fgw, gw->data_off, g_wb_b, BeStrataTensorRole::GATE_WEIGHT, BeStrataCodec::JANGT, static_cast<uint16_t>(jp_gu.b2), ogw) ||
                !push_sl(fgs, gs->data_off, g_sb_b, BeStrataTensorRole::GATE_SCALES, BeStrataCodec::JANGT, static_cast<uint16_t>(jp_gu.b2), ogs) ||
                (gwo && !push_sl(fgwo, gwo->data_off, g_wo_b, BeStrataTensorRole::GATE_BIASES, BeStrataCodec::JANGT, 16u, ogb)) ||
                !push_sl(fuw, uw->data_off, g_wb_b, BeStrataTensorRole::UP_WEIGHT,   BeStrataCodec::JANGT, static_cast<uint16_t>(jp_gu.b2), ouw) ||
                !push_sl(fus, us->data_off, g_sb_b, BeStrataTensorRole::UP_SCALES,   BeStrataCodec::JANGT, static_cast<uint16_t>(jp_gu.b2), ous) ||
                (uwo && !push_sl(fuwo, uwo->data_off, g_wo_b, BeStrataTensorRole::UP_BIASES,   BeStrataCodec::JANGT, 16u, oub)) ||
                !push_sl(fdw, dw->data_off, d_wb_b, BeStrataTensorRole::DOWN_WEIGHT, dc, static_cast<uint16_t>(dn_bits), odw) ||
                !push_sl(fds, ds->data_off, d_sb_b, BeStrataTensorRole::DOWN_SCALES, dc, static_cast<uint16_t>(dn_bits), ods) ||
                (dwo && !push_sl(fdwo, dwo->data_off, d_wo_b, BeStrataTensorRole::DOWN_BIASES, dc, 16u, odb))) {
                ok_all = false;
                break;
            }
            if (ei == 0u) {
                out_layout.codec          = kDs41StrataCodecJangt;
                out_layout.down_codec     = dn_is_jangt ? kDs41StrataCodecJangt : kDs41StrataCodecJangh2;
                out_layout.I_loc          = moe_inter;
                out_layout.H              = H;
                out_layout.bits           = jp_gu.b2;
                out_layout.down_bits      = dn_bits;
                out_layout.wpr_gu         = gu_w;
                out_layout.wpr_dn         = dn_w;
                out_layout.scale_dtype_gu = ds41_scale_dtype_code(gs->dtype);
                out_layout.scale_dtype_dn = ds41_scale_dtype_code(ds->dtype);
                out_layout.n_out_gu       = n_out_gu;
                out_layout.n_out_dn       = n_out_dn;
                out_layout.off_gw = ogw; out_layout.off_gs = ogs; out_layout.off_gb = ogb;
                out_layout.off_uw = ouw; out_layout.off_us = ous; out_layout.off_ub = oub;
                out_layout.off_dw = odw; out_layout.off_ds = ods; out_layout.off_db = odb;
            }
        }
        if (ok_all) {
            out_jp_gu = jp_gu;
            out_jp_dn = jp_dn;
            out_jang_g_pfx = gp;
            out_jang_u_pfx = up;
            out_jang_d_pfx = dp;
            return true;
        }
        out_descs.clear();
    }

    /* Case 5: Stacked-3D Affine (.weight U32 + .scales BF16 + .biases BF16) */
    for (const auto& names : std::vector<std::array<std::string, 3>>{
            {"gate_proj", "up_proj", "down_proj"}, {"w1", "w3", "w2"}}) {
        const std::string gb = mp + ".experts." + names[0];
        const std::string ub = mp + ".experts." + names[1];
        const std::string db = mp + ".experts." + names[2];
        const TensorEntry* gw = ts.get(gb + ".weight");
        const TensorEntry* gs = ts.get(gb + ".scales");
        const TensorEntry* gb_t = ts.get(gb + ".biases");
        const TensorEntry* uw = ts.get(ub + ".weight");
        const TensorEntry* us = ts.get(ub + ".scales");
        const TensorEntry* ub_t = ts.get(ub + ".biases");
        const TensorEntry* dw = ts.get(db + ".weight");
        const TensorEntry* ds = ts.get(db + ".scales");
        const TensorEntry* db_t = ts.get(db + ".biases");
        if (!gw || !gs || !gb_t || !uw || !us || !ub_t || !dw || !ds || !db_t) continue;
        if (gw->dtype != "U32" || gs->dtype != "BF16" || gb_t->dtype != "BF16" ||
            gw->shape.size() != 3u || gs->shape.size() != 3u || dw->shape.size() != 3u ||
            gw->shape[1] != moe_inter || dw->shape[1] != H) continue;
        const uint32_t wpr_gu = static_cast<uint32_t>(gw->shape[2]);
        const uint32_t gpr_gu = static_cast<uint32_t>(gs->shape[2]);
        const uint32_t wpr_dn = static_cast<uint32_t>(dw->shape[2]);
        const uint32_t gpr_dn = static_cast<uint32_t>(ds->shape[2]);
        const uint32_t bits   = (wpr_gu * 32u) / H;
        const uint32_t gsz    = (gpr_gu > 0u) ? (H / gpr_gu) : 0u;
        if ((bits != 2u && bits != 4u && bits != 6u && bits != 8u) ||
            gsz < 32u || (H % gsz) != 0u || (moe_inter % gsz) != 0u ||
            (wpr_dn * 32u != moe_inter * bits) || (gpr_dn != moe_inter / gsz)) continue;
        const uint64_t gu_wb_b = static_cast<uint64_t>(moe_inter) * wpr_gu * 4ULL;
        const uint64_t gu_sb_b = static_cast<uint64_t>(moe_inter) * gpr_gu * 2ULL;
        const uint64_t dn_wb_b = static_cast<uint64_t>(H) * wpr_dn * 4ULL;
        const uint64_t dn_sb_b = static_cast<uint64_t>(H) * gpr_dn * 2ULL;
        const uint32_t fgw = get_file_idx(gw->file), fgs = get_file_idx(gs->file), fgb = get_file_idx(gb_t->file);
        const uint32_t fuw = get_file_idx(uw->file), fus = get_file_idx(us->file), fub = get_file_idx(ub_t->file);
        const uint32_t fdw = get_file_idx(dw->file), fds = get_file_idx(ds->file), fdb = get_file_idx(db_t->file);
        out_descs.resize(e_count);
        for (uint32_t ei = 0u; ei < e_count; ++ei) {
            const uint64_t eg = static_cast<uint64_t>(e_start + ei);
            BeStrataExpertDesc& d = out_descs[ei];
            d.layer_idx = strata_layer_idx; d.expert_idx = ei;
            d.codec = BeStrataCodec::AFFINE; d.flags = BE_STRATA_FLAG_MULTI_TENSOR;
            uint32_t ogw = 0u, ogs = 0u, ogb = 0u, ouw = 0u, ous = 0u, oub = 0u, odw = 0u, ods = 0u, odb = 0u;
            auto push_sl = [&](uint32_t fidx, uint64_t base_off, uint64_t bytes, BeStrataTensorRole role, uint32_t& off_out) -> bool {
                const uint32_t off = be_strata_align_up_u32(d.total_bytes, 16u);
                if (!d.add_extent(fidx, base_off + eg * bytes, bytes, role, BeStrataCodec::AFFINE, static_cast<uint16_t>(bits), 16u)) return false;
                off_out = off;
                return true;
            };
            if (!push_sl(fgw, gw->data_off,   gu_wb_b, BeStrataTensorRole::GATE_WEIGHT, ogw) ||
                !push_sl(fgs, gs->data_off,   gu_sb_b, BeStrataTensorRole::GATE_SCALES, ogs) ||
                !push_sl(fgb, gb_t->data_off, gu_sb_b, BeStrataTensorRole::GATE_BIASES, ogb) ||
                !push_sl(fuw, uw->data_off,   gu_wb_b, BeStrataTensorRole::UP_WEIGHT,   ouw) ||
                !push_sl(fus, us->data_off,   gu_sb_b, BeStrataTensorRole::UP_SCALES,   ous) ||
                !push_sl(fub, ub_t->data_off, gu_sb_b, BeStrataTensorRole::UP_BIASES,   oub) ||
                !push_sl(fdw, dw->data_off,   dn_wb_b, BeStrataTensorRole::DOWN_WEIGHT, odw) ||
                !push_sl(fds, ds->data_off,   dn_sb_b, BeStrataTensorRole::DOWN_SCALES, ods) ||
                !push_sl(fdb, db_t->data_off, dn_sb_b, BeStrataTensorRole::DOWN_BIASES, odb)) {
                return false;
            }
            if (ei == 0u) {
                out_layout.codec = kDs41StrataCodecAffine; out_layout.down_codec = kDs41StrataCodecAffine;
                out_layout.I_loc = moe_inter; out_layout.H = H;
                out_layout.bits = bits; out_layout.gs = gsz;
                out_layout.wpr_gu = wpr_gu; out_layout.wpr_dn = wpr_dn;
                out_layout.off_gw = ogw; out_layout.off_gs = ogs; out_layout.off_gb = ogb;
                out_layout.off_uw = ouw; out_layout.off_us = ous; out_layout.off_ub = oub;
                out_layout.off_dw = odw; out_layout.off_ds = ods; out_layout.off_db = odb;
            }
        }
        return true;
    }

    /* Case 6: Per-expert BF16 */
    for (const auto& names : std::vector<std::array<std::string, 3>>{
            {"gate_proj", "up_proj", "down_proj"}, {"w1", "w3", "w2"}}) {
        const std::string ep0 = mp + ".experts." + std::to_string(e_start) + "." + names[0];
        const TensorEntry* gw0 = ts.get(ep0 + ".weight");
        if (!gw0 || gw0->dtype != "BF16" || gw0->shape.size() != 2u ||
            gw0->shape[0] != moe_inter || gw0->shape[1] != H || ts.has(ep0 + ".scales")) continue;
        out_descs.resize(e_count);
        bool ok_all = true;
        for (uint32_t ei = 0u; ei < e_count; ++ei) {
            const std::string ep = mp + ".experts." + std::to_string(e_start + ei);
            const TensorEntry* gw = ts.get(ep + "." + names[0] + ".weight");
            const TensorEntry* uw = ts.get(ep + "." + names[1] + ".weight");
            const TensorEntry* dw = ts.get(ep + "." + names[2] + ".weight");
            if (!gw || !uw || !dw || gw->dtype != "BF16" || uw->dtype != "BF16" || dw->dtype != "BF16") { ok_all = false; break; }
            BeStrataExpertDesc& d = out_descs[ei];
            d.layer_idx = strata_layer_idx; d.expert_idx = ei;
            d.codec = BeStrataCodec::BF16; d.flags = BE_STRATA_FLAG_MULTI_TENSOR;
            uint32_t ogw = 0u, ouw = 0u, odw = 0u;
            auto push_te = [&](const TensorEntry* te, BeStrataTensorRole role, uint32_t& off_out) -> bool {
                const uint32_t off = be_strata_align_up_u32(d.total_bytes, 16u);
                if (!d.add_extent(get_file_idx(te->file), te->data_off, te->byte_len, role, BeStrataCodec::BF16, 16u, 16u)) return false;
                off_out = off;
                return true;
            };
            if (!push_te(gw, BeStrataTensorRole::GATE_WEIGHT, ogw) ||
                !push_te(uw, BeStrataTensorRole::UP_WEIGHT,   ouw) ||
                !push_te(dw, BeStrataTensorRole::DOWN_WEIGHT, odw)) {
                ok_all = false;
                break;
            }
            if (ei == 0u) {
                out_layout.codec = kDs41StrataCodecBf16; out_layout.down_codec = kDs41StrataCodecBf16;
                out_layout.I_loc = moe_inter; out_layout.H = H;
                out_layout.off_gw = ogw; out_layout.off_gs = kDs41StrataNoOffset; out_layout.off_gb = kDs41StrataNoOffset;
                out_layout.off_uw = ouw; out_layout.off_us = kDs41StrataNoOffset; out_layout.off_ub = kDs41StrataNoOffset;
                out_layout.off_dw = odw; out_layout.off_ds = kDs41StrataNoOffset; out_layout.off_db = kDs41StrataNoOffset;
            }
        }
        if (ok_all) return true;
        out_descs.clear();
    }

    return false;
}

} // namespace bloodengine::spark::ds41_rt

/* ============================================================================
 * 3. Ds41Runtime (Global Scope — matches forward-declaration in spark_engine.cu)
 * ============================================================================ */

struct Ds41Runtime {
    struct KvPool {
        int      source_layer = 0;
        int      ratio        = 0;
        uint32_t cap          = 0;
        uint32_t comp_len     = 0;
        uint32_t has_carry    = 0;

        /* Compressor & Indexer Key weights (replicated) */
        __nv_bfloat16* d_comp_norm_bf16  = nullptr; /* [512] */
        BeMatrix       comp_wkv{};                  /* [512, D] */
        BeMatrix       comp_wgate{};                /* [512, D] (ratio==2 only) */
        uint8_t*       d_comp_wkv_sc_swz   = nullptr;
        uint8_t*       d_comp_wgate_sc_swz = nullptr;
        __nv_bfloat16* d_idx_wk_bf16     = nullptr; /* [128, 512] */
        __nv_bfloat16* d_idx_k_norm_bf16 = nullptr; /* [128] */

        /* Compressed KV & Indexer Key pools (BF16, compact FP4, or Wave 15A WHT+MSE INT4) */
        __nv_bfloat16*                                  d_kv_bf16 = nullptr; /* [cap, 512] = 1024 B/row */
        uint8_t*                                        d_kv_fp4  = nullptr; /* [cap, 288] =  288 B/row */
        bloodengine::spark::int4_mla_kv::MlaInt4CkvRow* d_kv_int4 = nullptr; /* [cap]      =  288 B/row */
        __nv_bfloat16*                                  d_ik_bf16 = nullptr; /* [cap, 128] =  256 B/row */
        uint8_t*                                        d_ik_fp4  = nullptr; /* [cap, 68]  =   68 B/row */

        /* Ratio=2 odd-token carry buffer */
        float*   d_carry_ckv   = nullptr; /* [512] */
        float*   d_carry_cgate = nullptr; /* [512] */
        int32_t* d_carry_pos   = nullptr; /* [1] */
    };

    struct Layer {
        int  kv_src     = -1;
        int  ratio      = 0;
        bool is_kv_src  = false;
        bool is_idx_src = false;
        bool uses_yarn  = false;

        /* 4-Stream mHC Hyper-Connections & Norms (BF16 hc_fn saves 39.3 MB UMA & unlocks TC GEMM!) */
        __nv_bfloat16* d_attn_norm_bf16 = nullptr; /* [D] */
        __nv_bfloat16* d_ffn_norm_bf16  = nullptr; /* [D] */
        __nv_bfloat16* d_hc_attn_fn_bf16 = nullptr; /* [24, 4*D] BF16 */
        int8_t*        d_hc_attn_fn_i8   = nullptr; /* [24, 4*D] INT8 decode shadow (inside d_ctrl_i8_slab) */
        float*         d_hc_attn_fn_sc   = nullptr; /* [24] */
        float*         d_hc_attn_scale   = nullptr; /* [3] */
        float*         d_hc_attn_base    = nullptr; /* [24] */
        __nv_bfloat16* d_hc_ffn_fn_bf16  = nullptr; /* [24, 4*D] BF16 */
        int8_t*        d_hc_ffn_fn_i8    = nullptr; /* [24, 4*D] INT8 decode shadow (inside d_ctrl_i8_slab) */
        float*         d_hc_ffn_fn_sc    = nullptr; /* [24] */
        float*         d_hc_ffn_scale    = nullptr; /* [3] */
        float*         d_hc_ffn_base     = nullptr; /* [24] */

        /* Single-Latent K=V MLA + SWA-128 + Grouped wo_a/wo_b */
        BeMatrix              wq_a{};                  /* [q_lora, D] replicated */
        BeMatrix              wq_b{};                  /* [H_loc * 512, q_lora] row-sharded */
        BeMatrix              wkv{};                   /* [512, D] replicated */
        BeMatrix              wo_a{};                  /* [G_loc * o_lora, 4096] row-sharded (BF16/MXFP8) */
        std::vector<BeMatrix> wo_a_grp{};              /* fallback per-group if wo_a is non-BF16/MXFP8 */
        BeMatrix              wo_b{};                  /* [D, G_loc * o_lora] col-sharded */
        uint8_t*              d_wq_a_sc_swz = nullptr;
        uint8_t*              d_wq_b_sc_swz = nullptr;
        uint8_t*              d_wkv_sc_swz  = nullptr;
        uint8_t*              d_wo_a_sc_swz = nullptr;
        uint8_t*              d_wo_b_sc_swz = nullptr;
        float*                d_q_norm    = nullptr;   /* [q_lora] */
        float*                d_kv_norm   = nullptr;   /* [512] */
        float*                d_attn_sink = nullptr;   /* [H_loc] */
        __nv_bfloat16*        d_swa_ring  = nullptr;   /* [128, 512] BF16 */

        /* CSA2 / DSA Sparse Indexer (L in {2,8,14,20,24,28,32,36}) */
        BeMatrix idx_wq_b{};         /* [32 * 128, q_lora] replicated */
        BeMatrix idx_weights_proj{}; /* [32, D] replicated */
        uint8_t* d_idx_wq_b_sc_swz = nullptr;
        bloodengine::spark::ds41_rt::Ds41DenseW4 w4_q_a, w4_q_b, w4_kv, w4_o_a, w4_o_b, w4_idx, w4_sh_g, w4_sh_u, w4_sh_d; /* inside d_dense_w4 */
        bloodengine::spark::ds41_rt::Ds41Nvfp4Mat nv4_wq_a, nv4_wkv, nv4_wq_b, nv4_idx_wq_b, nv4_wo_a, nv4_wo_b, nv4_sh_g, nv4_sh_u, nv4_sh_d; /* inside d_pf_nvfp4_slab */
        uint8_t* d_idx_wp_sc_swz   = nullptr;

        /* 384E Top-6 MoE + Shared Experts (Asymmetric H128 TP=4 Sharding) */
        BeMatrix  moe_router{};                /* [E, D] replicated, allow_bias=false */
        int8_t*   d_router_i8      = nullptr;  /* [E, D] INT8 decode shadow (inside d_ctrl_i8_slab) */
        float*    d_router_i8_sc   = nullptr;  /* [E] */
        uint8_t*  d_router_sc_swz  = nullptr;
        float*    d_router_bias    = nullptr;  /* [E] F32 text selection bias */
        float*    d_router_bias_vl = nullptr;  /* [E] F32 optional VL bias */
        Moe3DProj exp_gate{};
        Moe3DProj exp_up{};
        Moe3DProj exp_down{};
        bloodengine::spark::ds41_rt::Ds41Fp4MoeProj fp4_gate{};
        bloodengine::spark::ds41_rt::Ds41Fp4MoeProj fp4_up{};
        bloodengine::spark::ds41_rt::Ds41Fp4MoeProj fp4_down{};
        bool      fast_janght_moe        = false;
        bool      gu_has_active_outliers = false;
        bool      dn_has_active_outliers = false;
        bool      fast_mxfp4_moe         = false;
        bool      fast_nvfp4_moe    = false;
        bool      fast_exl3_moe     = false;
        bool      exp_gate_w_pooled = false;
        bool      exp_up_w_pooled   = false;
        bool      exp_down_w_pooled = false;
        bool      shared_gu_alloc   = false;
        bool      has_shared_expert = false;
        bool      strata_offloaded  = false;
        uint32_t  strata_layer_idx  = 0u;
        bloodengine::spark::ds41::Ds41StrataSlotLayout strata_layout{};
        BeJangtParams strata_jp_gu{};
        BeJangtParams strata_jp_dn{};
        float*    d_strata_su_gu    = nullptr;
        float*    d_strata_su_dn    = nullptr;
        float*    d_strata_cs_gu    = nullptr;
        float*    d_strata_cs_dn    = nullptr;
        int32_t*  d_strata_ocol_g   = nullptr;
        int32_t*  d_strata_ocol_u   = nullptr;
        int32_t*  d_strata_ocol_d   = nullptr;
        uint32_t  sh_i_len          = 0;
        BeMatrix  shared_gate{};               /* [sh_i_len, D] */
        BeMatrix  shared_up{};                 /* [sh_i_len, D] */
        BeMatrix  shared_down{};               /* [D, sh_i_len] */
        uint8_t*  d_sh_g_sc_swz = nullptr;
        uint8_t*  d_sh_u_sc_swz = nullptr;
        uint8_t*  d_sh_d_sc_swz = nullptr;
    };

    enum EngramFormat : int {
        ENGRAM_FMT_NONE            = 0,
        ENGRAM_FMT_PACKED4K_SHARD  = 1, /* cyberseek-1214-pack-tp4: engram_L{1,14}_rank{r}.bin (264B rows, 15/4K page) */
        ENGRAM_FMT_SAFETENSORS_FP8 = 2, /* JANGHT1.4/3.0 engram/: model-0004{7,8}-of-00048.safetensors (FP8+UE8M0) */
        ENGRAM_FMT_RAW_BF16        = 3  /* legacy raw 512B BF16 engram_L{1,14}.bin */
    };

    struct EngramPackedShard {
        int      fd         = -1;
        bool     direct_io  = false;
        uint32_t dio_align  = 4096u;
        uint64_t start_row  = 0;
        uint64_t end_row    = 0;
        uint64_t file_bytes = 0;
    };

    struct EngramLayer {
        EngramLayer() = default;
        EngramLayer(const EngramLayer&) = delete;
        EngramLayer& operator=(const EngramLayer&) = delete;

        int            layer_id   = 0;
        EngramFormat   fmt        = ENGRAM_FMT_NONE;
        int64_t        mults[4]{};
        int64_t        primes[bloodengine::spark::ds41::kEngramRowsPerTok]{};
        int64_t        offsets[bloodengine::spark::ds41::kEngramRowsPerTok]{};
        __nv_bfloat16* d_k_w_bf16    = nullptr; /* [4, D] */
        __nv_bfloat16* d_q_w_bf16    = nullptr; /* [4, D] */
        BeMatrix       wkv{};                   /* [25600, 6144] */
        uint8_t*       d_wkv_sc_swz  = nullptr;
        bloodengine::spark::ds41_rt::Ds41DenseW4  w4_wkv{};
        bloodengine::spark::ds41_rt::Ds41Nvfp4Mat nv4_wkv{};
        /* Format 1 (PACKED4K_SHARD): */
        std::vector<EngramPackedShard> packed_shards{};
        std::vector<bloodengine::spark::ds41_rt::Ds41EngramShardDesc> packed_descs{};
        uint32_t       page_bytes     = 4096u;
        uint32_t       row_bytes      = 264u;
        uint32_t       rows_per_page  = 15u;
        bool           need_allreduce = false;
        /* Format 2 (SAFETENSORS_FP8): */
        int            w_fd        = -1;
        int            s_fd        = -1;
        bool           w_dio       = false;
        bool           s_dio       = false;
        uint32_t       w_dio_align = 4096u;
        uint32_t       s_dio_align = 4096u;
        uint64_t       w_data_off  = 0;
        uint64_t       s_data_off  = 0;
        /* Format 3 (RAW_BF16) & common metadata: */
        int            fd          = -1;
        bool           direct_io   = false;
        uint32_t       dio_align   = 4096u;
        uint64_t       file_bytes  = 0;
        uint64_t       total_rows  = 0;
        __nv_bfloat16* d_table_vram = nullptr; /* optional resident VRAM table (raw BF16) */
        /* Wave 15C bounded packed FP8 LRU cache (SSD mode only; bypass when ceiling == 0) */
        bloodengine::spark::engram_fp8::BeEngramFp8LruCache fp8_cache{};
    };

    /* CUDA Graph Keys & Bundles (3-Subgraph for SSD Engram; 1-Graph for VRAM/No-Engram) */
    struct Ds41GraphKey {
        uint32_t M;
        uint32_t compute_logits;
        uint32_t num_segs;
        uint32_t index_split;   /* blocks per row in the key search, see index_graph_key */
        bool operator<(const Ds41GraphKey& o) const noexcept {
            if (index_split != o.index_split) return index_split < o.index_split;
            if (M != o.M) return M < o.M;
            if (compute_logits != o.compute_logits) return compute_logits < o.compute_logits;
            return num_segs < o.num_segs;
        }
    };
    struct Ds41GraphBundle {
        cudaGraphExec_t execs[3]{nullptr, nullptr, nullptr};
        uint32_t        num_segs = 0;
    };
    uint32_t graph_scratch_rows = 16u;

    /* Native 3-Layer DSpark Speculative Drafter Layer & Graph Key */
    struct DsparkLayer {
        __nv_bfloat16* d_attn_norm_bf16  = nullptr; /* [D] */
        __nv_bfloat16* d_ffn_norm_bf16   = nullptr; /* [D] */
        __nv_bfloat16* d_hc_attn_fn_bf16 = nullptr; /* [24, 4*D] */
        float*         d_hc_attn_scale   = nullptr; /* [3] */
        float*         d_hc_attn_base    = nullptr; /* [24] */
        __nv_bfloat16* d_hc_ffn_fn_bf16  = nullptr; /* [24, 4*D] */
        float*         d_hc_ffn_scale    = nullptr; /* [3] */
        float*         d_hc_ffn_base     = nullptr; /* [24] */

        BeMatrix              wq_a{};               /* [q_lora, D] replicated */
        BeMatrix              wq_b{};               /* [dsp_h_loc * 512, q_lora] row-sliced */
        BeMatrix              wkv{};                /* [512, D] replicated */
        BeMatrix              wo_a{};               /* [dsp_g_loc * o_lora, 4096] row-sliced */
        std::vector<BeMatrix> wo_a_grp{};           /* non-BF16/MXFP8 fallback */
        BeMatrix              wo_b{};               /* [D, dsp_g_loc * o_lora] col-sliced */
        float*                d_q_norm       = nullptr; /* [q_lora] */
        float*                d_kv_norm      = nullptr; /* [512] */
        __nv_bfloat16*        d_kv_norm_bf16 = nullptr; /* [512] */
        float*                d_attn_sink    = nullptr; /* [dsp_h_loc] */

        BeMatrix  moe_router{};                     /* [dsp_num_experts, D], allow_bias=false */
        float*    d_router_bias    = nullptr;       /* [dsp_num_experts] */
        float*    d_router_bias_vl = nullptr;       /* [dsp_num_experts] */
        Moe3DProj exp_gate{};
        Moe3DProj exp_up{};
        Moe3DProj exp_down{};
        bloodengine::spark::ds41_rt::Ds41Fp4MoeProj fp4_gate{};
        bloodengine::spark::ds41_rt::Ds41Fp4MoeProj fp4_up{};
        bloodengine::spark::ds41_rt::Ds41Fp4MoeProj fp4_down{};
        bool      fast_mxfp4_moe         = false;
        bool      fast_janght_moe        = false;
        bool      gu_has_active_outliers = false;
        bool      dn_has_active_outliers = false;
        bool      shared_gu_alloc        = false;
        bool      has_shared_expert = false;
        uint32_t  sh_i_len          = 0u;
        BeMatrix  shared_gate{};                    /* [sh_i_len, D] */
        BeMatrix  shared_up{};                      /* [sh_i_len, D] */
        BeMatrix  shared_down{};                    /* [D, sh_i_len] */
        bloodengine::spark::ds41_rt::Ds41DenseW4 w4_q_a, w4_q_b, w4_kv, w4_o_a, w4_o_b, w4_sh_g, w4_sh_u, w4_sh_d;
    };

    struct DsparkGraphKey {
        uint32_t blk;
        uint32_t n_slots;
        uint32_t head_off = 0u;
        bool operator<(const DsparkGraphKey& o) const noexcept {
            if (head_off != o.head_off) return head_off < o.head_off;
            if (blk != o.blk) return blk < o.blk;
            return n_slots < o.n_slots;
        }
    };

    /* Optional O_DIRECT Pre-Packed DS41JHT1 Weight Slab + Vision Pointers (non-owning views in Layers) */
    bloodengine::spark::ds41_pack::BeDs41PackSlab      pack_slab{};
    bloodengine::spark::ds41_pack::BeDs41VisionWeights vision{};

    inline bool in_pack_slab(const void* p) const noexcept {
        return pack_slab.contains_ptr(p);
    }

    /* Geometry & Runtime Flags */
    uint32_t num_layers   = bloodengine::spark::ds41::kNumLayers;
    uint32_t hidden_size  = bloodengine::spark::ds41::kHiddenSize;
    uint32_t vocab_size   = bloodengine::spark::ds41::kVocabSize;
    uint32_t num_heads    = bloodengine::spark::ds41::kNumHeads;
    uint32_t head_dim     = bloodengine::spark::ds41::kHeadDim;
    uint32_t q_lora       = bloodengine::spark::ds41::kQLoraRank;
    uint32_t o_lora       = bloodengine::spark::ds41::kOLoraRank;
    uint32_t o_groups     = bloodengine::spark::ds41::kOGroups;
    uint32_t o_group_in   = bloodengine::spark::ds41::kOGroupInDim;
    uint32_t num_experts  = bloodengine::spark::ds41::kNumRoutedExperts;
    uint32_t top_k        = bloodengine::spark::ds41::kMoeTopK;
    uint32_t moe_inter    = bloodengine::spark::ds41::kMoeInterSize;
    uint32_t tp_rank      = 0;
    uint32_t tp_ws        = 1;
    uint32_t h_start      = 0;
    uint32_t h_loc        = bloodengine::spark::ds41::kNumHeads;
    uint32_t g_start      = 0;
    uint32_t g_loc        = bloodengine::spark::ds41::kOGroups;
    uint32_t moe_i_start  = 0;
    uint32_t moe_i_len    = bloodengine::spark::ds41::kMoeInterSize;
    bool     ep_mode      = false; /* optional BE_DS41_EP=1 (96E/rank on TP=4) */
    uint32_t ep_start     = 0;
    uint32_t ep_end       = bloodengine::spark::ds41::kNumRoutedExperts;
    uint32_t max_sh_i_len = 0;
    uint32_t max_seq_len  = 2048;
    float    rms_eps      = bloodengine::spark::ds41::kRmsEps;
    float    routed_scale = bloodengine::spark::ds41::kRoutedScale;
    bool     use_bf16_kv     = false;
    uint8_t* d_dense_w4 = nullptr; /* 4-bit copies of the dense weights, used for 1 to 8 rows (BE_DS41_DENSE_W4=1) */
    bool     use_int4_mla_kv = false; /* Wave 15A WHT-H128 + MSE INT4 MLA KV (BE_MLA_KV_INT4=1 / --kv tq4) */
    bool     loaded          = false;
    bool     use_ds41_graphs    = true;
    bool     graph_in_prof      = false;
    bool     mq64_smem_set      = false;
    bool     mq64_bm64_smem_set = false;
    bool     mq64_nvf4_smem_set = false;
    uint8_t* d_ctrl_i8_slab     = nullptr; /* Per-row INT8 shadows for mHC hc_fn + MoE router (~118 MB) */

    /* Global Model Tables (note: e->embed_tokens, e->lm_head, e->d_final_norm are owned by be_engine) */
    __nv_bfloat16* d_final_norm_bf16 = nullptr;
    float*         d_std_inv_freq    = nullptr; /* [32] */
    float*         d_yarn_inv_freq   = nullptr; /* [32] */
    void*          d_lt_mxfp8_ws     = nullptr; /* 28 MiB cuBLASLt VEC32_UE8M0 workspace */
    size_t         lt_mxfp8_ws_bytes = 0;

    /* 4 Shared KV Compressor Pools & 40 Layers */
    KvPool             kv_pools[bloodengine::spark::ds41::kNumKvSources]{};
    std::vector<Layer> layers{};

    /* Engram Conditional Memory (L=1, 14) with 4-worker 512B Async io_uring Pool + Wave 15C FP8 Cache & Keepalive */
    bool                 engram_active    = false;
    bool                 engram_vram_mode = false;
    bool                 engram_fused_fp8 = false;
    std::vector<int32_t> engram_token_map{};
    int64_t              engram_pad_id    = bloodengine::spark::ds41::kEngramPadTokenId;
    int32_t              engram_hist_prev3[3]{
        bloodengine::spark::ds41::kEngramPadTokenId,
        bloodengine::spark::ds41::kEngramPadTokenId,
        bloodengine::spark::ds41::kEngramPadTokenId
    };
    bloodengine::spark::ds41_rt::Ds41EngramAsyncPool engram_pool{};
    bloodengine::spark::engram_fp8::BeNvmeKeepalive  engram_keepalive{};
    EngramLayer engram_layers[bloodengine::spark::ds41::kNumEngramLayers];

    /* Pinned Host Staging & Sync Events for Zero-Stall Async Engram + CUDA Graph Launch */
    uint32_t       eng_pin_m_cap       = 0;
    uint8_t*       h_eng_packed_pin[2]{nullptr, nullptr}; /* [M, 6336] */
    uint16_t*      h_eng_bf16_pin[2]{nullptr, nullptr};   /* [M, 6144] */
    uint8_t*       h_eng_fp8_pin[2]{nullptr, nullptr};    /* [M * 24, 256] Wave 15C raw_bf16 FP8 staging */
    float*         h_eng_scales_pin[2]{nullptr, nullptr}; /* [M * 24]      Wave 15C raw_bf16 FP32 scales */
    int64_t*       h_eng_rows_pin[2]{nullptr, nullptr};   /* [M, 24] */
    cudaEvent_t    ev_eng_h2d_done[2]{nullptr, nullptr};
    bool           eng_h2d_pending[2]{false, false};

    /* CUDA Graph Device Metadata, Fixed IDs Staging & Graph Exec Cache */
    bloodengine::spark::ds41::Ds41GraphStepMeta* h_meta_pin      = nullptr;
    bloodengine::spark::ds41::Ds41GraphStepMeta* d_meta          = nullptr;
    int32_t*                                     h_graph_ids_pin = nullptr; /* [16] */
    int32_t*                                     d_graph_ids     = nullptr; /* [16] */
    uint8_t*                                     h_is_img_pin    = nullptr; /* [16] */
    std::map<Ds41GraphKey, Ds41GraphBundle>      graphs{};
    std::map<Ds41GraphKey, uint32_t>             graph_seen_cnt{};

    /* Persistent 3D MoE Scratch */
    Moe3DScratch moe_sc{};
    size_t moe_cap_rg = 0, moe_cap_ru = 0, moe_cap_act = 0;
    size_t moe_cap_ar = 0, moe_cap_ut = 0, moe_cap_ids = 0;

    /* Lazily Grown Activation Scratch (allocated for M_pad = (M+15)&~15 rows) */
    uint32_t       scratch_m_cap   = 0;
    __nv_bfloat16* d_h4            = nullptr; /* [M_cap, 4, D] */
    float*         d_pre_a         = nullptr; /* [M_cap, 4] */
    float*         d_pre_b         = nullptr; /* [M_cap, 4] */
    float*         d_post          = nullptr; /* [M_cap, 4] */
    float*         d_comb          = nullptr; /* [M_cap, 16] */
    float*         d_mhc_part_dot  = nullptr; /* [16, 24, 4] fixed for M<=16 Split-K */
    float*         d_mhc_part_sq   = nullptr; /* [16, 4]     fixed for M<=16 Split-K */
    uint32_t*      d_mhc_done_cnt  = nullptr; /* [4]         self-resetting CTA counters for 1-launch INT8 mHC */
    float*         d_rh_h4         = nullptr; /* [M_cap]     prefill Sinkhorn rh */
    float*         d_mhc_dots_f32  = nullptr; /* [M_cap, 24] prefill Sinkhorn cuBLASLt dots */
    __nv_bfloat16* d_x_norm_bf16   = nullptr; /* [M_cap, D] */
    float*         d_x_norm_f32    = nullptr; /* [M_cap, D] */
    uint8_t*       d_x_fp8         = nullptr; /* [M_cap, max(5120, 6144, g_loc*4096)] */
    uint8_t*       d_x_sc_lin      = nullptr; /* [M_cap, max(160, 192, g_loc*128)] */
    uint8_t*       d_x_sc_swz      = nullptr; /* [g_loc * M_pad128 * 128] / [M_pad128 * max_kb_pad4] */
    uint8_t*       d_qlora_fp8     = nullptr; /* [M_cap, q_lora] */
    uint8_t*       d_qlora_sc      = nullptr; /* [M_pad128, (q_lora/32+3)&~3] */
    __nv_bfloat16* d_q_lora_bf16   = nullptr; /* [M_cap, q_lora] */
    float*         d_sk_a          = nullptr; /* [4, 16, max(q_lora, max_sh_i_len)] */
    float*         d_sk_b          = nullptr; /* [4, 16, max(head_dim, max_sh_i_len)] */
    float*         d_sk_woa        = nullptr; /* [2, 16, g_loc * o_lora] */
    float*         d_branch_f32    = nullptr; /* [M_cap, D] */
    __nv_bfloat16* d_branch_bf16   = nullptr; /* [M_cap, D] */
    float*         d_tmp_d_f32     = nullptr; /* [M_cap, D] */
    float*         d_q_lora_f32    = nullptr; /* [M_cap, q_lora] */
    float*         d_q_f32         = nullptr; /* [M_cap, H_loc * 512] */
    __nv_bfloat16* d_q_bf16        = nullptr; /* [M_cap, H_loc * 512] */
    float*         d_kv_f32        = nullptr; /* [M_cap, 512] */
    __nv_bfloat16* d_kv_bf16       = nullptr; /* [M_cap, 512] */
    __nv_bfloat16* d_ckv_bf16      = nullptr; /* [M_cap, 512] */
    __nv_bfloat16* d_cgate_bf16    = nullptr; /* [M_cap, 512] */
    __nv_bfloat16* d_iq_bf16       = nullptr; /* [M_cap, 32 * 128] */
    float*         d_iw_f32        = nullptr; /* [M_cap, 32] */
    __nv_bfloat16* d_iw_bf16       = nullptr; /* [M_cap, 32] */
    int32_t*       d_topk_idx      = nullptr; /* [M_cap, 512] */
    __nv_bfloat16* d_attn_out_bf16 = nullptr; /* [M_cap, H_loc * 512] */
    __nv_bfloat16* d_o_mid_bf16    = nullptr; /* [M_cap, G_loc * o_lora] */
    float*         d_o_mid_f32     = nullptr; /* [M_cap, G_loc * o_lora] */
    __nv_bfloat16* d_sh_gate_bf16  = nullptr; /* [M_cap, max_sh_i_len] */
    __nv_bfloat16* d_sh_up_bf16    = nullptr; /* [M_cap, max_sh_i_len] */
    float*         d_sh_gate_f32   = nullptr; /* [M_cap, max_sh_i_len] */
    float*         d_sh_up_f32     = nullptr; /* [M_cap, max_sh_i_len] */
    float*         d_sh_act_f32    = nullptr; /* [M_cap, max_sh_i_len] */

    /* Lazy-only scratch (allocated only if triggered at runtime) */
    uint32_t l20_cand_m_cap    = 0;
    int32_t* d_l20_cand_blocks = nullptr; /* [M_cap, 2048] */
    int32_t* d_l20_cand_counts = nullptr; /* [M_cap] */

    uint32_t wo_a_grp_m_cap   = 0;
    float*   d_wo_a_grp_x_f32 = nullptr; /* [M_cap, o_group_in] */
    float*   d_wo_a_grp_y_f32 = nullptr; /* [M_cap, o_lora] */

    uint32_t       eng_m_cap        = 0;
    int64_t*       d_eng_rows[2]{nullptr, nullptr}; /* [M_cap, 24] per Engram layer (VRAM 1-Graph safe!) */
    uint8_t*       d_eng_packed     = nullptr;      /* [M_cap, 6336] direct packed FP8+UE8M0 */
    uint8_t*       d_eng_fp8_raw    = nullptr;      /* [M_cap * 24, 256] Wave 15C raw_bf16 FP8 staging */
    float*         d_eng_scales_raw = nullptr;      /* [M_cap * 24]      Wave 15C raw_bf16 FP32 scales */
    __nv_bfloat16* d_eng_in_bf16    = nullptr;      /* [M_cap, 6144] */
    float*         d_eng_in_f32     = nullptr;      /* [M_cap, 6144] */
    float*         d_eng_kv_f32     = nullptr;      /* [M_cap, 25600] */
    __nv_bfloat16* d_eng_kv_bf16    = nullptr;      /* [M_cap, 25600] */

    /* Wave 15A WHT-H128 + MSE INT4 MLA KV Scratch (allocated only when use_int4_mla_kv) */
    static constexpr uint32_t kInt4MlaChunkM = 16u;
    static constexpr uint32_t kInt4MlaSplits = 8u;
    uint32_t int4_mla_m_cap       = 0;
    bool     int4_mla_sdpa_alloc  = false;
    float*   d_int4_ckv_stage_f32 = nullptr; /* [int4_mla_m_cap, 512] */
    int32_t* d_int4_slot_ids      = nullptr; /* [int4_mla_m_cap] */
    float*   d_int4_q_f32         = nullptr; /* [kInt4MlaChunkM, H_loc, 512] */
    float*   d_int4_o_f32         = nullptr; /* [kInt4MlaChunkM, H_loc, 512] */
    float*   d_int4_split_o       = nullptr; /* [kInt4MlaChunkM, H_loc, kInt4MlaSplits, 512] */
    float*   d_int4_split_m       = nullptr; /* [kInt4MlaChunkM, H_loc, kInt4MlaSplits] */
    float*   d_int4_split_l       = nullptr; /* [kInt4MlaChunkM, H_loc, kInt4MlaSplits] */

    uint32_t is_img_m_cap = 0;
    uint8_t* d_is_img     = nullptr; /* [M_cap] */

    uint32_t splitk_m_cap = 0;
    size_t   split_o_floats = 0;      /* room in d_split_o */
    float*   d_split_o    = nullptr; /* [M_cap, H_loc, n_splits, 512] */
    float*   d_split_m    = nullptr; /* [M_cap, H_loc, n_splits] */
    float*   d_split_l    = nullptr; /* [M_cap, H_loc, n_splits] */

    /* Phase 2 Dedicated JANGT / JANGH2 MoE Scratch (Decode M<=16 + Prefill M>=17) */
    uint32_t       jmoe_m_cap            = 0;
    uint32_t       jmoe_pf_m_cap         = 0;
    int32_t*       d_jmoe_grp_exp        = nullptr; /* [16 * top_k] */
    int32_t*       d_jmoe_grp_cnt        = nullptr; /* [16 * top_k] */
    int32_t*       d_jmoe_grp_slots      = nullptr; /* [16 * top_k * 16] */
    int32_t*       d_jmoe_num_grps       = nullptr; /* [1] */
    int32_t*       d_jmoe_tile_ctr       = nullptr; /* [4] */
    __nv_bfloat162* d_jmoe_x_h2           = nullptr; /* [16 * top_k, D/2] (packed BF16x2, zero FP16) */
    float*         d_jmoe_x_sc           = nullptr; /* [16 * top_k] */
    float*         d_jmoe_x_bias         = nullptr; /* [16 * top_k] */
    float*         d_jmoe_xout_g         = nullptr; /* [16 * top_k * 4] */
    float*         d_jmoe_xout_u         = nullptr; /* [16 * top_k * 4] */
    float*         d_jmoe_xout_dn        = nullptr; /* [16 * top_k * 4] */
    __nv_bfloat162* d_jmoe_mid_h2         = nullptr; /* [16 * top_k, moe_i_len/2] (packed BF16x2, zero FP16) */
    float*         d_jmoe_mid_sc         = nullptr; /* [16 * top_k] */
    float*         d_jmoe_mid_bias       = nullptr; /* [16 * top_k] */
    uint8_t*       d_jmoe_m16_x_fp8      = nullptr; /* [16, D] E4M3 for QMMA.SF MXFP4 decode */
    uint8_t*       d_jmoe_m16_x_sc       = nullptr; /* [16, D/32] UE8M0 */
    uint8_t*       d_jmoe_m16_mid_fp8    = nullptr; /* [16 * top_k, moe_i_len] E4M3 */
    uint8_t*       d_jmoe_m16_mid_sc     = nullptr; /* [16 * top_k, moe_i_len/32] UE8M0 */
    __nv_bfloat16* d_jmoe_mid_bf16       = nullptr; /* [M_cap * top_k, moe_i_len] */
    __nv_bfloat16* d_jmoe_down_slot_bf16 = nullptr; /* [M_cap * top_k, D] */
    int32_t*       d_jmoe_exp_offs       = nullptr; /* [E + 1] */
    int32_t*       d_jmoe_sorted_slots   = nullptr; /* [pf_M * top_k] */
    int32_t*       d_jmoe_inv_sorted_pos = nullptr; /* [pf_M * top_k] */
    int32_t*       d_jmoe_tile_meta      = nullptr; /* [max_tiles * 4] */
    int32_t*       d_jmoe_num_tiles      = nullptr; /* [8] */
    uint8_t*       d_jmoe_pf_x_fp8       = nullptr; /* [pf_M * top_k, align128(D)] */
    float*         d_jmoe_pf_x_sc        = nullptr; /* [pf_M * top_k] (FP8 fallback) */
    uint8_t*       d_jmoe_pf_x_sc_u8     = nullptr; /* [pf_M * top_k, align128(D)/16] (MXFP4/NVFP4 scales) */
    float*         d_jmoe_pf_x_gsc       = nullptr; /* [pf_M * top_k] (NVFP4 per-row global scale) */
    uint8_t*       d_jmoe_pf_mid_fp8     = nullptr; /* [pf_M * top_k, align128(moe_i_len)] */
    float*         d_jmoe_pf_mid_sc      = nullptr; /* [pf_M * top_k] (FP8 fallback) */
    uint8_t*       d_jmoe_pf_mid_sc_u8   = nullptr; /* [pf_M * top_k, align128(moe_i_len)/16] (MXFP4/NVFP4 scales) */
    float*         d_jmoe_pf_mid_gsc     = nullptr; /* [pf_M * top_k] (NVFP4 per-row global scale) */
    bool           use_pf_fp4            = true;    /* Phase 3 492.7-TFLOPS MXFP4 MoE Prefill (BE_DS41_PF_FP8=1 disables) */

    /* Advisory 0-ULP SparkCertifiedLmHead / Ds41Proxy2LmHead & Opt-In Strata NVMe Expert Offloading */
    bool                                               cert_head_checked    = false;
    bloodengine::spark::ds41::Ds41Proxy2LmHead         proxy2_head{};
    float*                                             d_aff6_blk_v         = nullptr;
    int32_t*                                           d_aff6_blk_id        = nullptr;
    size_t                                             aff6_blk_cap         = 0u;
    bool                                               strata_enabled       = false;
    bool                                               strata_doorbell_enabled       = false;
    bool                                               strata_nonuniform_enabled     = false;
    bool                                               strata_workspace_loan_enabled = false;
    bool                                               strata_has_jangt_layers       = false;
    bool                                               strata_loan_active            = false;
    void*                                              d_strata_loan_slab            = nullptr;
    size_t                                             strata_loan_slab_bytes        = 0u;
    uint32_t                                           strata_lookahead     = 2u;
    uint32_t                                           strata_num_layers    = 0u;
    uint32_t                                           strata_e_loc         = 0u;
    bloodengine::spark::strata_gpu::SparkStrataGpuPool strata_pool{};
    std::vector<uint32_t>                              strata_prefill_hist{};
    bool                                               strata_prefill_dirty = false;
    int32_t*                                           h_strata_top_ids     = nullptr;
    size_t                                             h_strata_top_cap     = 0u;
    const uint8_t**                                    h_strata_ptrs_ep     = nullptr;
    const uint8_t**                                    d_strata_ptrs_ep     = nullptr;
    size_t                                             strata_ep_ptrs_cap   = 0u;
    std::vector<uint32_t>                              strata_eids_tmp{};

    /* Wave 24B: BePageKinds Fast-Page Weight Pool, Native GPU EXL3 Prefill/Shared Scratch,
     * Wave 23 Relay-Free RoCE Scratch, and Opt-In EditCopy / Staged SWA-128 / WIDE_CSR */
    bloodengine::spark::BeWeightPool                   weight_pool{};
    bloodengine::spark::exl3::Exl3TiledPrefillScratch  exl3_pf_sc{};
    float*                                             d_exl3_rot_x         = nullptr;
    size_t                                             exl3_rot_x_cap       = 0u;
    float*                                             d_exl3_rot_y         = nullptr;
    size_t                                             exl3_rot_y_cap       = 0u;
    float*                                             d_exl3_grp_x         = nullptr;
    float*                                             d_exl3_grp_g         = nullptr;
    float*                                             d_exl3_grp_u         = nullptr;
    float*                                             d_exl3_grp_act       = nullptr;
    float*                                             d_exl3_grp_dn        = nullptr;
    size_t                                             exl3_grp_m_cap       = 0u;
    float*                                             d_roce_rf_f32        = nullptr;
    size_t                                             roce_rf_f32_cap      = 0u;
    __nv_bfloat16*                                     d_roce_rf_bf16       = nullptr;
    size_t                                             roce_rf_bf16_cap     = 0u;
    bool                                               edit_copy_enabled    = false;
    std::unique_ptr<bloodengine::spark::edit_copy::BeEditCopyDrafter> edit_copy_drafter{};
    std::vector<bloodengine::spark::edit_copy::BeStagedSwa128>        staged_swa128{};
    bloodengine::spark::edit_copy::BeWideCsr1024Workspace             wide_csr_ws{};
    uint32_t*                                          d_wide_csr_offsets   = nullptr;
    int32_t*                                           d_wide_csr_rows      = nullptr;
    int32_t*                                           d_wide_csr_slots     = nullptr;
    float*                                             d_wide_csr_weights   = nullptr;
    uint32_t                                           wide_csr_e_cap       = 0u;
    uint32_t                                           wide_csr_mk_cap      = 0u;
    std::vector<uint32_t>                              h_wide_csr_offsets{};

    /* Reusable host staging vectors (zero hot-path realloc) */
    std::vector<int32_t>  h_tok_stage{};
    std::vector<uint8_t>  h_is_img_stage{};

    /* Native 3-Layer DSpark SpecDec Drafter & <0.1ms Zero-Replay Target Rollback State */
    static constexpr uint32_t kDsparkCommitCap = 8u;
    static constexpr uint32_t kDsparkMaxBlk    = 16u;
    static constexpr uint32_t kVerifyMaxRows   = 16u; /* widest check: up to 15 drafted/copied + newest token */
    bool     dspark_loaded     = false;
    bool     dsp_use_graphs    = true;
    bool     dsp_has_markov    = false;
    bool     dsp_has_conf      = false;
    uint32_t dsp_num_layers    = bloodengine::spark::ds41::kDsparkLayers;
    uint32_t dsp_block_size    = bloodengine::spark::ds41::kDsparkBlockSize;
    int32_t  dsp_noise_tok     = bloodengine::spark::ds41::kDsparkNoiseTokenId;
    uint32_t dsp_num_experts   = bloodengine::spark::ds41::kDsparkExperts;
    uint32_t dsp_top_k         = bloodengine::spark::ds41::kDsparkTopK;
    uint32_t dsp_markov_rank   = bloodengine::spark::ds41::kDsparkMarkovRank;
    uint32_t dsp_tap_layers[3] = { 37u, 38u, 39u };
    uint32_t dsp_h_start       = 0u;
    uint32_t dsp_h_loc         = bloodengine::spark::ds41::kNumHeads;
    uint32_t dsp_g_start       = 0u;
    uint32_t dsp_g_loc         = bloodengine::spark::ds41::kOGroups;
    uint32_t dsp_ep_start      = 0u;
    uint32_t dsp_ep_end        = bloodengine::spark::ds41::kDsparkExperts;
    uint32_t dsp_moe_i_start   = 0u;
    uint32_t dsp_moe_i_len     = bloodengine::spark::ds41::kMoeInterSize;
    uint32_t dsp_vocab_loc     = bloodengine::spark::ds41::kVocabSize;
    float    dsp_conf_thresh     = 0.30f;
    bool     dsp_conf_explicit   = false;
    bool     dsp_last_cap_draft  = false;
    bool     dsp_last_cap_verify = false;
    bool     graph_replayed      = false; /* the last forward_rows ran a graph recorded earlier */

    BeMatrix       dsp_main_proj{};
    bloodengine::spark::ds41_rt::Ds41DenseW4 dsp_w4_main_proj{};
    __nv_bfloat16* d_dsp_main_norm_bf16  = nullptr;
    __nv_bfloat16* d_dsp_final_norm_bf16 = nullptr;
    __nv_bfloat16* d_dsp_mh_embed        = nullptr; /* [V, 256] replicated */
    __nv_bfloat16* d_dsp_mh_head         = nullptr; /* [dsp_vocab_loc, 256] */
    float*         d_dsp_mh_l2           = nullptr; /* [dsp_vocab_loc] */
    __nv_bfloat16* d_dsp_conf_proj       = nullptr; /* [D + 256] */
    std::vector<DsparkLayer> dsp_layers{};

    __nv_bfloat16* d_dsp_taps         = nullptr; /* [128, 3, D] circular target tap ring */
    __nv_bfloat16* d_dsp_taps_lin     = nullptr; /* [8, 3*D] contiguous commit staging */
    __nv_bfloat16* d_dsp_main_x       = nullptr; /* [8, D] */
    __nv_bfloat16* d_dsp_kv_seed      = nullptr; /* [3, 8, 512] */
    __nv_bfloat16* d_dsp_win          = nullptr; /* [3, 128, 512] circular DSpark target SWA ring */
    __nv_bfloat16* d_dsp_l0_h4        = nullptr; /* [2, 4, D] Layer-0 dedup */
    __nv_bfloat16* d_dsp_l0_q         = nullptr; /* [2, dsp_h_loc * 512] */
    __nv_bfloat16* d_dsp_l0_kv        = nullptr; /* [2, 512] */
    int32_t*       d_dsp_ids          = nullptr; /* [8] */
    int32_t*       d_dsp_prev_tok     = nullptr; /* [1] */
    int32_t*       d_dsp_out_ids      = nullptr; /* [8] */
    float*         d_dsp_out_confs    = nullptr; /* [8] */
    float*         d_dsp_mk_part_val  = nullptr; /* [194] */
    int32_t*       d_dsp_mk_part_id   = nullptr; /* [192] */
    bloodengine::spark::ds41::Ds41DsparkMeta*    h_dsp_meta_pin      = nullptr;
    bloodengine::spark::ds41::Ds41DsparkMeta*    d_dsp_meta          = nullptr;
    bloodengine::spark::ds41::Ds41GraphStepMeta* h_dsp_step_meta_pin = nullptr;
    bloodengine::spark::ds41::Ds41GraphStepMeta* d_dsp_step_meta     = nullptr;
    int32_t*       h_dsp_ids_pin       = nullptr; /* [8] */
    int32_t*       h_dsp_out_ids_pin   = nullptr; /* [8] */
    float*         h_dsp_out_confs_pin = nullptr; /* [8] */
    int32_t        dsp_win_last_pos    = -1;
    int32_t        dsp_win_valid       = 0;
    std::map<DsparkGraphKey, cudaGraphExec_t> dsp_graphs{};

    /* Zero-Replay Target Rollback Buffers (< 0.1 ms restore across 40 SWA rings + 3 ratio=2 carries!) */
    __nv_bfloat16* d_swa_snap         = nullptr; /* [40, 16, 512] BF16 (640 KiB) */
    __nv_bfloat16* d_verify_ckv_save[3]{nullptr, nullptr, nullptr};   /* [16, 512] BF16 each */
    __nv_bfloat16* d_verify_cgate_save[3]{nullptr, nullptr, nullptr}; /* [16, 512] BF16 each */
    int32_t        verify_saved_prev3[3]{0, 0, 0};

    /* Copy drafts from the chat itself (BE_DS41_COPY_ROWS=8..16 rows a check, default 16 on ds41j, 0 = off) */
    uint32_t  copy_rows = 0u;
    CopyDraft copy_draft;

    /* Wave 27A-B: Data-Parallel Full-Head + Full-Shared Encoder (L0..L19, M_loc = M / tp_ws) */
    static constexpr uint32_t kNumEncoderLayers = 20u;
    struct DpEncLayer {
        uint8_t* wq_b_w   = nullptr; uint8_t* wq_b_sc   = nullptr; float wq_b_gs = 0.0f;
        uint8_t* wo_a_w   = nullptr; uint8_t* wo_a_sc   = nullptr; float wo_a_gs = 0.0f;
        uint8_t* wo_b_w   = nullptr; uint8_t* wo_b_sc   = nullptr; float wo_b_gs = 0.0f;
        float*   attn_sink = nullptr;
        uint8_t* sh_g_w   = nullptr; uint8_t* sh_g_sc   = nullptr; float sh_g_gs = 0.0f;
        uint8_t* sh_u_w   = nullptr; uint8_t* sh_u_sc   = nullptr; float sh_u_gs = 0.0f;
        uint8_t* sh_d_w   = nullptr; uint8_t* sh_d_sc   = nullptr; float sh_d_gs = 0.0f;
        bool     has_shared = false;
        bool     is_nvfp4   = false;
    };
    bool                    dp_enc_ready       = false;
    uint8_t*                d_dp_enc_slab      = nullptr;
    size_t                  dp_enc_slab_bytes  = 0u;
    std::vector<DpEncLayer> dp_enc_layers{};
    bool                    pf_nvfp4_ready     = false;
    uint8_t*                d_pf_nvfp4_slab    = nullptr;
    size_t                  pf_nvfp4_slab_bytes = 0u;
    uint32_t                dp_enc_m_cap       = 0u;
    __nv_bfloat16*          d_dp_sh_out        = nullptr; /* [M_loc, D] BF16 */
    uint8_t*                d_dp_ffn_pkt_loc   = nullptr; /* [M_loc, pkt_bytes] */
    uint8_t*                d_dp_ffn_pkt_all   = nullptr; /* [M, pkt_bytes] */
    __nv_bfloat16*          d_dp_kv_loc        = nullptr; /* [M_loc, 512] BF16 */
    __nv_bfloat16*          d_dp_kv_tail       = nullptr; /* [tp_ws, 128, 512] BF16 boundary SWA tail */
    __nv_bfloat16*          d_dp_ckv_loc       = nullptr; /* [M_loc, 512] BF16 */
    __nv_bfloat16*          d_dp_cgate_loc     = nullptr; /* [M_loc, 512] BF16 */
    __nv_bfloat16*          d_eng_kv_ag_tmp    = nullptr; /* [16, 5*D] BF16 for TP-sharded M<=16 Engram wkv */
    cudaStream_t            stream_comm        = nullptr; /* high-priority async RoCE overlap stream */
    cudaEvent_t             ev_kv_ready        = nullptr;
    cudaEvent_t             ev_kv_ag_done      = nullptr;
    cudaEvent_t             ev_ffn_prep_done   = nullptr;
    cudaEvent_t             ev_ffn_ag_done     = nullptr;
    cudaEvent_t             ev_moe_comb_h0     = nullptr;
    cudaEvent_t             ev_moe_comb_h1     = nullptr;
    cudaEvent_t             ev_xchg_h0_done    = nullptr;
    cudaEvent_t             ev_rs_h0_done      = nullptr;
    cudaEvent_t             ev_rs_h1_done      = nullptr;
    bool                    dp_comm_ready      = false;

    /* Rule-0 Adaptive SpecDec State (owns draft depth when opts.draft_k == 0; NEVER hard-capped!) */
    float    dsp_q_ema[16]{
        1.0f, 0.80f, 0.72f, 0.65f, 0.58f, 0.50f, 0.44f, 0.38f,
        0.34f, 0.30f, 0.27f, 0.24f, 0.21f, 0.19f, 0.17f, 0.15f
    };
    float    dsp_conf_bias     = 0.0f;
    float    dsp_last_confs[16]{};
    uint32_t dsp_last_k        = 0u;
    float    dsp_draft_ms_ema  = 2.6f;
    float    dsp_ver_base_ms   = 15.5f;
    float    dsp_ver_slope_ms  = 2.2f;
    uint32_t dsp_cur_k         = 5u;
    uint32_t dsp_zero_steps    = 0u;

    Ds41Runtime() = default;
    ~Ds41Runtime() { free_gpu(); }
    Ds41Runtime(const Ds41Runtime&) = delete;
    Ds41Runtime& operator=(const Ds41Runtime&) = delete;

    bool has_native_spec() const { return dspark_loaded; }

    inline bool engram_is_vram_resident() const noexcept {
        return engram_active &&
               engram_layers[0].d_table_vram != nullptr &&
               engram_layers[1].d_table_vram != nullptr;
    }
    inline bool engram_is_ssd() const noexcept {
        return engram_active && !engram_is_vram_resident();
    }

    void destroy_graphs() {
        for (auto& kv : graphs) {
            for (int s = 0; s < 3; ++s) {
                if (kv.second.execs[s] != nullptr) {
                    cudaGraphExecDestroy(kv.second.execs[s]);
                    kv.second.execs[s] = nullptr;
                }
            }
        }
        graphs.clear();
        graph_seen_cnt.clear();
        for (auto& kv : dsp_graphs) {
            if (kv.second != nullptr) {
                cudaGraphExecDestroy(kv.second);
                kv.second = nullptr;
            }
        }
        dsp_graphs.clear();
    }

    /* ========================================================================
     * Scratch Management
     * ======================================================================== */
    bool ensure_scratch(uint32_t M) {
        const uint32_t m_pad = (std::max<uint32_t>(M, 1u) + 15u) & ~15u;
        if (m_pad <= scratch_m_cap && d_h4 != nullptr) return true;

        /* Reallocating scratch invalidates captured graph pointers! */
        destroy_graphs();
        free_runtime_scratch();
        const size_t D        = hidden_size;
        const size_t m_pad128 = (static_cast<size_t>(m_pad) + 127ULL) & ~127ULL;
        const size_t max_k_x  = std::max<size_t>(
            std::max<size_t>(D, static_cast<size_t>(bloodengine::spark::ds41::kEngramInDim)),
            std::max<size_t>(static_cast<size_t>(g_loc) * o_group_in, static_cast<size_t>(max_sh_i_len)));
        const size_t max_kb_x   = (max_k_x + 31ULL) >> 5u;
        const size_t max_kb16_x = (max_k_x + 15ULL) >> 4u;
        const size_t max_kb_swz = std::max<size_t>((max_kb16_x + 3ULL) & ~3ULL, static_cast<size_t>(g_loc) * 256ULL);
        const size_t dp_m_pad128 = std::max<size_t>(
            m_pad128,
            ((static_cast<size_t>(m_pad) / std::max<size_t>(1ULL, tp_ws) + 127ULL) & ~127ULL) * std::max<size_t>(1ULL, tp_ws));
        const size_t x_sc_swz_b = std::max<size_t>(
            dp_m_pad128 * max_kb_swz,
            static_cast<size_t>(o_groups) * (((static_cast<size_t>(m_pad) / std::max<size_t>(1ULL, tp_ws)) + 127ULL) & ~127ULL) * 256ULL);
        const size_t ql_kb_pad  = ((static_cast<size_t>(q_lora) >> 4u) + 3ULL) & ~3ULL;
        const size_t sk_n0      = std::max<size_t>(D, std::max<size_t>(q_lora, max_sh_i_len));
        const size_t sk_n1      = std::max<size_t>(head_dim, max_sh_i_len);
        auto alloc = [](auto** p, size_t nbytes) -> bool {
            if (nbytes == 0u) { *p = nullptr; return true; }
            return cudaMalloc(p, nbytes) == cudaSuccess && (*p != nullptr);
        };
        bool ok =
            alloc(&d_h4,            static_cast<size_t>(m_pad) * bloodengine::spark::ds41::kHcMult * D * sizeof(__nv_bfloat16)) &&
            alloc(&d_pre_a,         static_cast<size_t>(m_pad) * 4u * sizeof(float)) &&
            alloc(&d_pre_b,         static_cast<size_t>(m_pad) * 4u * sizeof(float)) &&
            alloc(&d_post,          static_cast<size_t>(m_pad) * 4u * sizeof(float)) &&
            alloc(&d_comb,          static_cast<size_t>(m_pad) * 16u * sizeof(float)) &&
            alloc(&d_mhc_part_dot,  16ULL * 24ULL * 4ULL * sizeof(float)) &&
            alloc(&d_mhc_part_sq,   16ULL * 4ULL * sizeof(float)) &&
            alloc(&d_mhc_done_cnt,  4ULL * sizeof(uint32_t)) &&
            alloc(&d_rh_h4,         static_cast<size_t>(m_pad) * sizeof(float)) &&
            alloc(&d_mhc_dots_f32,  static_cast<size_t>(m_pad) * 24u * sizeof(float)) &&
            alloc(&d_x_norm_bf16,   static_cast<size_t>(m_pad) * D * sizeof(__nv_bfloat16)) &&
            alloc(&d_x_norm_f32,    static_cast<size_t>(m_pad) * D * sizeof(float)) &&
            alloc(&d_x_fp8,         static_cast<size_t>(m_pad) * max_k_x) &&
            alloc(&d_x_sc_lin,      static_cast<size_t>(m_pad) * max_kb_x) &&
            alloc(&d_x_sc_swz,      x_sc_swz_b) &&
            alloc(&d_qlora_fp8,     static_cast<size_t>(m_pad) * q_lora) &&
            alloc(&d_qlora_sc,      m_pad128 * ql_kb_pad) &&
            alloc(&d_q_lora_bf16,   static_cast<size_t>(m_pad) * q_lora * sizeof(__nv_bfloat16)) &&
            alloc(&d_sk_a,          4ULL * 16ULL * sk_n0 * sizeof(float)) &&
            alloc(&d_sk_b,          4ULL * 16ULL * sk_n1 * sizeof(float)) &&
            alloc(&d_sk_woa,        2ULL * 16ULL * static_cast<size_t>(g_loc) * o_lora * sizeof(float)) &&
            alloc(&d_branch_f32,    static_cast<size_t>(m_pad) * D * sizeof(float)) &&
            alloc(&d_branch_bf16,   static_cast<size_t>(m_pad) * D * sizeof(__nv_bfloat16)) &&
            alloc(&d_tmp_d_f32,     static_cast<size_t>(m_pad) * D * sizeof(float)) &&
            alloc(&d_q_lora_f32,    static_cast<size_t>(m_pad) * q_lora * sizeof(float)) &&
            alloc(&d_q_f32,         static_cast<size_t>(m_pad) * std::max<size_t>(static_cast<size_t>(h_loc) * head_dim, static_cast<size_t>(bloodengine::spark::ds41::kIndexHeads) * bloodengine::spark::ds41::kIndexHeadDim) * sizeof(float)) &&
            alloc(&d_q_bf16,        static_cast<size_t>(m_pad) * h_loc * head_dim * sizeof(__nv_bfloat16)) &&
            alloc(&d_kv_f32,        static_cast<size_t>(m_pad) * head_dim * sizeof(float)) &&
            alloc(&d_kv_bf16,       static_cast<size_t>(m_pad) * head_dim * sizeof(__nv_bfloat16)) &&
            alloc(&d_ckv_bf16,      static_cast<size_t>(m_pad) * head_dim * sizeof(__nv_bfloat16)) &&
            alloc(&d_cgate_bf16,    static_cast<size_t>(m_pad) * head_dim * sizeof(__nv_bfloat16)) &&
            alloc(&d_iq_bf16,       static_cast<size_t>(m_pad) * bloodengine::spark::ds41::kIndexHeads * bloodengine::spark::ds41::kIndexHeadDim * sizeof(__nv_bfloat16)) &&
            alloc(&d_iw_f32,        static_cast<size_t>(m_pad) * bloodengine::spark::ds41::kIndexHeads * sizeof(float)) &&
            alloc(&d_iw_bf16,       static_cast<size_t>(m_pad) * bloodengine::spark::ds41::kIndexHeads * sizeof(__nv_bfloat16)) &&
            alloc(&d_topk_idx,      static_cast<size_t>(m_pad) * bloodengine::spark::ds41::kIndexTopK * sizeof(int32_t)) &&
            alloc(&d_attn_out_bf16, static_cast<size_t>(m_pad) * h_loc * head_dim * sizeof(__nv_bfloat16)) &&
            alloc(&d_o_mid_bf16,    static_cast<size_t>(m_pad) * g_loc * o_lora * sizeof(__nv_bfloat16)) &&
            alloc(&d_o_mid_f32,     static_cast<size_t>(m_pad) * g_loc * o_lora * sizeof(float));

        if (ok && max_sh_i_len > 0u) {
            const size_t sh_f32_b  = static_cast<size_t>(m_pad) * max_sh_i_len * sizeof(float);
            const size_t sh_bf16_b = static_cast<size_t>(m_pad) * max_sh_i_len * sizeof(__nv_bfloat16);
            ok = alloc(&d_sh_gate_bf16, sh_bf16_b) &&
                 alloc(&d_sh_up_bf16,   sh_bf16_b) &&
                 alloc(&d_sh_gate_f32,  sh_f32_b) &&
                 alloc(&d_sh_up_f32,    sh_f32_b) &&
                 alloc(&d_sh_act_f32,   sh_f32_b);
        }
        if (!ok) {
            free_runtime_scratch();
            return false;
        }
        cudaMemset(d_mhc_done_cnt, 0, 4ULL * sizeof(uint32_t));
        scratch_m_cap = m_pad;
        return true;
    }

    bool ensure_l20_cand_scratch(uint32_t M) {
        const uint32_t m_pad = (std::max<uint32_t>(M, 1u) + 15u) & ~15u;
        if (m_pad <= l20_cand_m_cap && d_l20_cand_blocks != nullptr) return true;
        destroy_graphs();
        if (d_l20_cand_blocks) { cudaFree(d_l20_cand_blocks); d_l20_cand_blocks = nullptr; }
        if (d_l20_cand_counts) { cudaFree(d_l20_cand_counts); d_l20_cand_counts = nullptr; }
        l20_cand_m_cap = 0;
        if (cudaMalloc(&d_l20_cand_blocks, static_cast<size_t>(m_pad) * bloodengine::spark::ds41::kCandidateTopKBlocks * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&d_l20_cand_counts, static_cast<size_t>(m_pad) * sizeof(int32_t)) != cudaSuccess) {
            if (d_l20_cand_blocks) { cudaFree(d_l20_cand_blocks); d_l20_cand_blocks = nullptr; }
            if (d_l20_cand_counts) { cudaFree(d_l20_cand_counts); d_l20_cand_counts = nullptr; }
            return false;
        }
        l20_cand_m_cap = m_pad;
        return true;
    }

    bool ensure_wo_a_grp_scratch(uint32_t M) {
        const uint32_t m_pad = (std::max<uint32_t>(M, 1u) + 15u) & ~15u;
        if (m_pad <= wo_a_grp_m_cap && d_wo_a_grp_x_f32 != nullptr) return true;
        destroy_graphs();
        if (d_wo_a_grp_x_f32) { cudaFree(d_wo_a_grp_x_f32); d_wo_a_grp_x_f32 = nullptr; }
        if (d_wo_a_grp_y_f32) { cudaFree(d_wo_a_grp_y_f32); d_wo_a_grp_y_f32 = nullptr; }
        wo_a_grp_m_cap = 0;
        if (cudaMalloc(&d_wo_a_grp_x_f32, static_cast<size_t>(m_pad) * o_group_in * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_wo_a_grp_y_f32, static_cast<size_t>(m_pad) * o_lora * sizeof(float)) != cudaSuccess) {
            if (d_wo_a_grp_x_f32) { cudaFree(d_wo_a_grp_x_f32); d_wo_a_grp_x_f32 = nullptr; }
            if (d_wo_a_grp_y_f32) { cudaFree(d_wo_a_grp_y_f32); d_wo_a_grp_y_f32 = nullptr; }
            return false;
        }
        wo_a_grp_m_cap = m_pad;
        return true;
    }

    bool ensure_engram_scratch(uint32_t M) {
        const uint32_t m_pad = (std::max<uint32_t>(M, 1u) + 15u) & ~15u;
        constexpr size_t kPackedTokStride = static_cast<size_t>(bloodengine::spark::ds41::kEngramInDim) +
                                            static_cast<size_t>(bloodengine::spark::ds41::kEngramInDim >> 5);
        if (m_pad > eng_m_cap || d_eng_packed == nullptr) {
            destroy_graphs();
            for (int i = 0; i < 2; ++i) {
                if (d_eng_rows[i]) { cudaFree(d_eng_rows[i]); d_eng_rows[i] = nullptr; }
            }
            if (d_eng_packed)     { cudaFree(d_eng_packed);     d_eng_packed     = nullptr; }
            if (d_eng_fp8_raw)    { cudaFree(d_eng_fp8_raw);    d_eng_fp8_raw    = nullptr; }
            if (d_eng_scales_raw) { cudaFree(d_eng_scales_raw); d_eng_scales_raw = nullptr; }
            if (d_eng_in_bf16)    { cudaFree(d_eng_in_bf16);    d_eng_in_bf16    = nullptr; }
            if (d_eng_in_f32)     { cudaFree(d_eng_in_f32);     d_eng_in_f32     = nullptr; }
            if (d_eng_kv_f32)     { cudaFree(d_eng_kv_f32);     d_eng_kv_f32     = nullptr; }
            if (d_eng_kv_bf16)    { cudaFree(d_eng_kv_bf16);    d_eng_kv_bf16    = nullptr; }
            eng_m_cap = 0;
            const size_t kv_out = static_cast<size_t>(5u) * hidden_size;
            const bool need_eng_f32 = !(bloodengine::spark::ds41_rt::ds41_is_fast_mxfp8(engram_layers[0].wkv) &&
                                        bloodengine::spark::ds41_rt::ds41_is_fast_mxfp8(engram_layers[1].wkv));
            if (cudaMalloc(&d_eng_rows[0],    static_cast<size_t>(m_pad) * bloodengine::spark::ds41::kEngramRowsPerTok * sizeof(int64_t)) != cudaSuccess ||
                cudaMalloc(&d_eng_rows[1],    static_cast<size_t>(m_pad) * bloodengine::spark::ds41::kEngramRowsPerTok * sizeof(int64_t)) != cudaSuccess ||
                cudaMalloc(&d_eng_packed,     static_cast<size_t>(m_pad) * kPackedTokStride) != cudaSuccess ||
                cudaMalloc(&d_eng_fp8_raw,    static_cast<size_t>(m_pad) * bloodengine::spark::ds41::kEngramInDim) != cudaSuccess ||
                cudaMalloc(&d_eng_scales_raw, static_cast<size_t>(m_pad) * bloodengine::spark::ds41::kEngramRowsPerTok * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_eng_in_bf16,    static_cast<size_t>(m_pad) * bloodengine::spark::ds41::kEngramInDim * sizeof(__nv_bfloat16)) != cudaSuccess ||
                (need_eng_f32 && cudaMalloc(&d_eng_in_f32, static_cast<size_t>(m_pad) * bloodengine::spark::ds41::kEngramInDim * sizeof(float)) != cudaSuccess) ||
                (need_eng_f32 && cudaMalloc(&d_eng_kv_f32, static_cast<size_t>(m_pad) * kv_out * sizeof(float)) != cudaSuccess) ||
                cudaMalloc(&d_eng_kv_bf16,    static_cast<size_t>(m_pad) * kv_out * sizeof(__nv_bfloat16)) != cudaSuccess) {
                for (int i = 0; i < 2; ++i) {
                    if (d_eng_rows[i]) { cudaFree(d_eng_rows[i]); d_eng_rows[i] = nullptr; }
                }
                if (d_eng_packed)     { cudaFree(d_eng_packed);     d_eng_packed     = nullptr; }
                if (d_eng_fp8_raw)    { cudaFree(d_eng_fp8_raw);    d_eng_fp8_raw    = nullptr; }
                if (d_eng_scales_raw) { cudaFree(d_eng_scales_raw); d_eng_scales_raw = nullptr; }
                if (d_eng_in_bf16)    { cudaFree(d_eng_in_bf16);    d_eng_in_bf16    = nullptr; }
                if (d_eng_in_f32)     { cudaFree(d_eng_in_f32);     d_eng_in_f32     = nullptr; }
                if (d_eng_kv_f32)     { cudaFree(d_eng_kv_f32);     d_eng_kv_f32     = nullptr; }
                if (d_eng_kv_bf16)    { cudaFree(d_eng_kv_bf16);    d_eng_kv_bf16    = nullptr; }
                return false;
            }
            eng_m_cap = m_pad;
        }
        if (m_pad > eng_pin_m_cap || h_eng_packed_pin[0] == nullptr) {
            engram_pool.wait_prefetch();
            for (int i = 0; i < 2; ++i) {
                if (eng_h2d_pending[i] && ev_eng_h2d_done[i]) {
                    cudaEventSynchronize(ev_eng_h2d_done[i]);
                    eng_h2d_pending[i] = false;
                }
                if (h_eng_packed_pin[i]) { cudaFreeHost(h_eng_packed_pin[i]); h_eng_packed_pin[i] = nullptr; }
                if (h_eng_bf16_pin[i])   { cudaFreeHost(h_eng_bf16_pin[i]);   h_eng_bf16_pin[i]   = nullptr; }
                if (h_eng_fp8_pin[i])    { cudaFreeHost(h_eng_fp8_pin[i]);    h_eng_fp8_pin[i]    = nullptr; }
                if (h_eng_scales_pin[i]) { cudaFreeHost(h_eng_scales_pin[i]); h_eng_scales_pin[i] = nullptr; }
                if (h_eng_rows_pin[i])   { cudaFreeHost(h_eng_rows_pin[i]);   h_eng_rows_pin[i]   = nullptr; }
            }
            eng_pin_m_cap = 0;
            for (int i = 0; i < 2; ++i) {
                if (cudaHostAlloc(&h_eng_packed_pin[i], static_cast<size_t>(m_pad) * kPackedTokStride, cudaHostAllocDefault) != cudaSuccess ||
                    cudaHostAlloc(&h_eng_bf16_pin[i],   static_cast<size_t>(m_pad) * bloodengine::spark::ds41::kEngramInDim * sizeof(uint16_t), cudaHostAllocDefault) != cudaSuccess ||
                    cudaHostAlloc(&h_eng_fp8_pin[i],    static_cast<size_t>(m_pad) * bloodengine::spark::ds41::kEngramInDim, cudaHostAllocDefault) != cudaSuccess ||
                    cudaHostAlloc(&h_eng_scales_pin[i], static_cast<size_t>(m_pad) * bloodengine::spark::ds41::kEngramRowsPerTok * sizeof(float), cudaHostAllocDefault) != cudaSuccess ||
                    cudaHostAlloc(&h_eng_rows_pin[i],   static_cast<size_t>(m_pad) * bloodengine::spark::ds41::kEngramRowsPerTok * sizeof(int64_t), cudaHostAllocDefault) != cudaSuccess) {
                    for (int j = 0; j < 2; ++j) {
                        if (h_eng_packed_pin[j]) { cudaFreeHost(h_eng_packed_pin[j]); h_eng_packed_pin[j] = nullptr; }
                        if (h_eng_bf16_pin[j])   { cudaFreeHost(h_eng_bf16_pin[j]);   h_eng_bf16_pin[j]   = nullptr; }
                        if (h_eng_fp8_pin[j])    { cudaFreeHost(h_eng_fp8_pin[j]);    h_eng_fp8_pin[j]    = nullptr; }
                        if (h_eng_scales_pin[j]) { cudaFreeHost(h_eng_scales_pin[j]); h_eng_scales_pin[j] = nullptr; }
                        if (h_eng_rows_pin[j])   { cudaFreeHost(h_eng_rows_pin[j]);   h_eng_rows_pin[j]   = nullptr; }
                    }
                    return false;
                }
                if (!ev_eng_h2d_done[i]) {
                    (void)cudaEventCreateWithFlags(&ev_eng_h2d_done[i], cudaEventDisableTiming);
                }
            }
            eng_pin_m_cap = m_pad;
        }
        return true;
    }

    bool ensure_int4_mla_scratch(uint32_t M) {
        using namespace bloodengine::spark::ds41;
        using namespace bloodengine::spark::int4_mla_kv;
        const uint32_t m_stage = (std::max<uint32_t>(M, kInt4MlaChunkM) + 15u) & ~15u;
        if (!int4_mla_sdpa_alloc || d_int4_q_f32 == nullptr) {
            destroy_graphs();
            auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
            cf(d_int4_q_f32); cf(d_int4_o_f32);
            cf(d_int4_split_o); cf(d_int4_split_m); cf(d_int4_split_l);
            int4_mla_sdpa_alloc = false;
            const MlaSplitKvScratchLayout lay = mla_int4_splitkv_scratch_layout(kInt4MlaChunkM, h_loc, kInt4MlaSplits);
            const size_t qo_elems = static_cast<size_t>(kInt4MlaChunkM) * h_loc * kHeadDim;
            if (cudaMalloc(&d_int4_q_f32,   qo_elems * sizeof(float))           != cudaSuccess ||
                cudaMalloc(&d_int4_o_f32,   qo_elems * sizeof(float))           != cudaSuccess ||
                cudaMalloc(&d_int4_split_o, lay.split_o_floats * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_int4_split_m, lay.split_m_floats * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_int4_split_l, lay.split_l_floats * sizeof(float)) != cudaSuccess) {
                cf(d_int4_q_f32); cf(d_int4_o_f32);
                cf(d_int4_split_o); cf(d_int4_split_m); cf(d_int4_split_l);
                return false;
            }
            int4_mla_sdpa_alloc = true;
        }
        if (m_stage > int4_mla_m_cap || d_int4_ckv_stage_f32 == nullptr) {
            destroy_graphs();
            if (d_int4_ckv_stage_f32) { cudaFree(d_int4_ckv_stage_f32); d_int4_ckv_stage_f32 = nullptr; }
            if (d_int4_slot_ids)      { cudaFree(d_int4_slot_ids);      d_int4_slot_ids      = nullptr; }
            int4_mla_m_cap = 0;
            if (cudaMalloc(&d_int4_ckv_stage_f32, static_cast<size_t>(m_stage) * kHeadDim * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_int4_slot_ids,      static_cast<size_t>(m_stage) * sizeof(int32_t)) != cudaSuccess) {
                if (d_int4_ckv_stage_f32) { cudaFree(d_int4_ckv_stage_f32); d_int4_ckv_stage_f32 = nullptr; }
                if (d_int4_slot_ids)      { cudaFree(d_int4_slot_ids);      d_int4_slot_ids      = nullptr; }
                return false;
            }
            int4_mla_m_cap = m_stage;
        }
        return true;
    }

    bool ensure_is_img_scratch(uint32_t M) {
        const uint32_t m_pad = (std::max<uint32_t>(M, 1u) + 15u) & ~15u;
        if (m_pad <= is_img_m_cap && d_is_img != nullptr) return true;
        destroy_graphs();
        if (d_is_img) { cudaFree(d_is_img); d_is_img = nullptr; }
        is_img_m_cap = 0;
        if (cudaMalloc(&d_is_img, m_pad * sizeof(uint8_t)) != cudaSuccess) return false;
        cudaMemset(d_is_img, 0, m_pad * sizeof(uint8_t));
        is_img_m_cap = m_pad;
        return true;
    }

    /* Share the key search of 1 to 8 rows between several blocks. BE_DS41_SPLIT_INDEX=0 turns it off. */
    static bool split_index_on() {
        static const bool on = [] {
            const char* v = std::getenv("BE_DS41_SPLIT_INDEX");
            return v == nullptr || std::atoi(v) != 0;
        }();
        return on;
    }
    int index_splits(uint32_t M, int keys) const {
        if (!split_index_on() || M > 16u || d_split_o == nullptr || splitk_m_cap < M) return 1;
        return bloodengine::spark::ds41::ds41_index_splits(keys);
    }
    /* Recorded graphs keep their number of blocks, so a graph is recorded again when the chat outgrows it */
    uint32_t index_graph_key(uint32_t M, const bloodengine::spark::ds41::Ds41GraphStepMeta& meta) const {
        const int full = std::min(meta.kv_c_len[3], bloodengine::spark::ds41::kCandidateThreshold);
        /* BF16 keys are searched by one block per row, whatever the length */
        const bool fp4 = kv_pools[0].d_ik_bf16 == nullptr;
        return static_cast<uint32_t>(fp4 ? index_splits(M, meta.kv_c_len[0]) : 1) |
               (static_cast<uint32_t>(fp4 ? index_splits(M, full) : 1) << 8) |
               ((split_index_on() && meta.l20_use_cands != 0) ? 1u << 16 : 0u);
    }

    bool ensure_splitk_scratch(uint32_t M) {
        using namespace bloodengine::spark::ds41;
        const uint32_t m_pad = std::max<uint32_t>(M, 8u);
        if (m_pad <= splitk_m_cap && d_split_o != nullptr) return true;
        destroy_graphs();
        if (d_split_o) { cudaFree(d_split_o); d_split_o = nullptr; }
        if (d_split_m) { cudaFree(d_split_m); d_split_m = nullptr; }
        if (d_split_l) { cudaFree(d_split_l); d_split_l = nullptr; }
        splitk_m_cap = 0;
        int swa_sp = 4, comp_sp = 16;
        ds41_splitk_counts(static_cast<int>(h_loc), swa_sp, comp_sp);
        const size_t n_sp = static_cast<size_t>(swa_sp + comp_sp);
        const size_t mh_sp = static_cast<size_t>(m_pad) * h_loc * n_sp;
        if (cudaMalloc(&d_split_o, mh_sp * kHeadDim * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_split_m, mh_sp * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_split_l, mh_sp * sizeof(float)) != cudaSuccess) {
            if (d_split_o) { cudaFree(d_split_o); d_split_o = nullptr; }
            if (d_split_m) { cudaFree(d_split_m); d_split_m = nullptr; }
            if (d_split_l) { cudaFree(d_split_l); d_split_l = nullptr; }
            return false;
        }
        splitk_m_cap   = m_pad;
        split_o_floats = mh_sp * kHeadDim;
        return true;
    }

    bool ensure_jmoe_scratch(uint32_t M) {
        const uint32_t m_need = std::max<uint32_t>(M, 16u);
        auto alloc = [](auto** p, size_t nbytes) -> bool {
            if (nbytes == 0u) { *p = nullptr; return true; }
            return cudaMalloc(p, nbytes) == cudaSuccess && (*p != nullptr);
        };
        bool slim_mxfp4_only = !layers.empty() &&
                               bloodengine::spark::ds41_rt::ds41_sm_major() >= 12 &&
                               bloodengine::spark::ds41_rt::ds41_parse_bool_env("BE_DS41_PF_MXFP4_V2", true);
        if (slim_mxfp4_only) {
            for (const auto& L : layers) {
                if (!L.fast_mxfp4_moe || L.fast_nvfp4_moe || L.fast_janght_moe) {
                    slim_mxfp4_only = false;
                    break;
                }
            }
        }
        if (d_jmoe_grp_exp == nullptr) {
            const size_t r16 = 16ULL * static_cast<size_t>(top_k);
            const bool ok16 =
                alloc(&d_jmoe_grp_exp,    r16 * sizeof(int32_t)) &&
                alloc(&d_jmoe_grp_cnt,    r16 * sizeof(int32_t)) &&
                alloc(&d_jmoe_grp_slots,  r16 * 16ULL * sizeof(int32_t)) &&
                alloc(&d_jmoe_num_grps,   sizeof(int32_t)) &&
                alloc(&d_jmoe_tile_ctr,   4ULL * sizeof(int32_t)) &&
                alloc(&d_jmoe_x_h2,       r16 * static_cast<size_t>(hidden_size >> 1u) * sizeof(__nv_bfloat162)) &&
                alloc(&d_jmoe_x_sc,       r16 * sizeof(float)) &&
                alloc(&d_jmoe_x_bias,     r16 * sizeof(float)) &&
                alloc(&d_jmoe_xout_g,     r16 * 4ULL * sizeof(float)) &&
                alloc(&d_jmoe_xout_u,     r16 * 4ULL * sizeof(float)) &&
                alloc(&d_jmoe_xout_dn,    r16 * 4ULL * sizeof(float)) &&
                alloc(&d_jmoe_mid_h2,     r16 * static_cast<size_t>(moe_i_len >> 1u) * sizeof(__nv_bfloat162)) &&
                alloc(&d_jmoe_mid_sc,     r16 * sizeof(float)) &&
                alloc(&d_jmoe_mid_bias,   r16 * sizeof(float)) &&
                alloc(&d_jmoe_m16_x_fp8,  16ULL * static_cast<size_t>(hidden_size)) &&
                alloc(&d_jmoe_m16_x_sc,   16ULL * static_cast<size_t>(hidden_size >> 5u)) &&
                alloc(&d_jmoe_m16_mid_fp8, r16 * static_cast<size_t>(moe_i_len)) &&
                alloc(&d_jmoe_m16_mid_sc,  r16 * static_cast<size_t>(moe_i_len >> 5u));
            if (!ok16) return false;
        }
        if (m_need > jmoe_m_cap || d_jmoe_mid_bf16 == nullptr) {
            destroy_graphs();
            if (d_jmoe_mid_bf16)       { cudaFree(d_jmoe_mid_bf16);       d_jmoe_mid_bf16       = nullptr; }
            if (d_jmoe_down_slot_bf16) { cudaFree(d_jmoe_down_slot_bf16); d_jmoe_down_slot_bf16 = nullptr; }
            jmoe_m_cap = 0;
            const size_t routes     = static_cast<size_t>(m_need) * top_k;
            const size_t mid_routes = slim_mxfp4_only ? (16ULL * static_cast<size_t>(top_k)) : routes;
            if (!alloc(&d_jmoe_mid_bf16,       mid_routes * moe_i_len * sizeof(__nv_bfloat16)) ||
                !alloc(&d_jmoe_down_slot_bf16, routes * hidden_size   * sizeof(__nv_bfloat16))) {
                return false;
            }
            jmoe_m_cap = m_need;
        }
        if (M >= 17u && (M > jmoe_pf_m_cap || d_jmoe_pf_x_fp8 == nullptr)) {
            if (d_jmoe_exp_offs)       { cudaFree(d_jmoe_exp_offs);       d_jmoe_exp_offs       = nullptr; }
            if (d_jmoe_sorted_slots)   { cudaFree(d_jmoe_sorted_slots);   d_jmoe_sorted_slots   = nullptr; }
            if (d_jmoe_inv_sorted_pos) { cudaFree(d_jmoe_inv_sorted_pos); d_jmoe_inv_sorted_pos = nullptr; }
            if (d_jmoe_tile_meta)      { cudaFree(d_jmoe_tile_meta);      d_jmoe_tile_meta      = nullptr; }
            if (d_jmoe_num_tiles)      { cudaFree(d_jmoe_num_tiles);      d_jmoe_num_tiles      = nullptr; }
            if (d_jmoe_pf_x_fp8)       { cudaFree(d_jmoe_pf_x_fp8);       d_jmoe_pf_x_fp8       = nullptr; }
            if (d_jmoe_pf_x_sc)        { cudaFree(d_jmoe_pf_x_sc);        d_jmoe_pf_x_sc        = nullptr; }
            if (d_jmoe_pf_x_sc_u8)     { cudaFree(d_jmoe_pf_x_sc_u8);     d_jmoe_pf_x_sc_u8     = nullptr; }
            if (d_jmoe_pf_x_gsc)       { cudaFree(d_jmoe_pf_x_gsc);       d_jmoe_pf_x_gsc       = nullptr; }
            if (d_jmoe_pf_mid_fp8)     { cudaFree(d_jmoe_pf_mid_fp8);     d_jmoe_pf_mid_fp8     = nullptr; }
            if (d_jmoe_pf_mid_sc)      { cudaFree(d_jmoe_pf_mid_sc);      d_jmoe_pf_mid_sc      = nullptr; }
            if (d_jmoe_pf_mid_sc_u8)   { cudaFree(d_jmoe_pf_mid_sc_u8);   d_jmoe_pf_mid_sc_u8   = nullptr; }
            if (d_jmoe_pf_mid_gsc)     { cudaFree(d_jmoe_pf_mid_gsc);     d_jmoe_pf_mid_gsc     = nullptr; }
            jmoe_pf_m_cap = 0;
            const size_t routes    = static_cast<size_t>(M) * top_k;
            const size_t e_loc     = static_cast<size_t>(ep_end - ep_start);
            const size_t d_pad128  = (static_cast<size_t>(hidden_size) + 127ULL) & ~127ULL;
            const size_t i_pad128  = (static_cast<size_t>(moe_i_len)   + 127ULL) & ~127ULL;
            const size_t max_nb    = (std::max<size_t>(hidden_size, moe_i_len) + 63ULL) / 64ULL;
            const size_t max_tiles = (e_loc + (routes + 31ULL) / 32ULL + 2ULL) * max_nb;
            const size_t pf_x_b    = slim_mxfp4_only ? (static_cast<size_t>(M) * (d_pad128 >> 1u)) : (routes * d_pad128);
            const size_t pf_xsc_b  = slim_mxfp4_only ? (static_cast<size_t>(M) * (d_pad128 >> 5u)) : (routes * (d_pad128 >> 4u));
            const size_t pf_m_b    = slim_mxfp4_only ? (routes * (i_pad128 >> 1u)) : (routes * i_pad128);
            const size_t pf_msc_b  = slim_mxfp4_only ? (routes * (i_pad128 >> 5u)) : (routes * (i_pad128 >> 4u));
            if (!alloc(&d_jmoe_exp_offs,       (e_loc + 1ULL) * sizeof(int32_t)) ||
                !alloc(&d_jmoe_sorted_slots,   routes * sizeof(int32_t)) ||
                !alloc(&d_jmoe_inv_sorted_pos, routes * sizeof(int32_t)) ||
                !alloc(&d_jmoe_tile_meta,      max_tiles * 4ULL * sizeof(int32_t)) ||
                !alloc(&d_jmoe_num_tiles,      12ULL * sizeof(int32_t)) ||
                !alloc(&d_jmoe_pf_x_fp8,       pf_x_b) ||
                !alloc(&d_jmoe_pf_x_sc,        slim_mxfp4_only ? 0u : (routes * sizeof(float))) ||
                !alloc(&d_jmoe_pf_x_sc_u8,     pf_xsc_b) ||
                !alloc(&d_jmoe_pf_x_gsc,       slim_mxfp4_only ? 0u : (routes * sizeof(float))) ||
                !alloc(&d_jmoe_pf_mid_fp8,     pf_m_b) ||
                !alloc(&d_jmoe_pf_mid_sc,      slim_mxfp4_only ? 0u : (routes * sizeof(float))) ||
                !alloc(&d_jmoe_pf_mid_sc_u8,   pf_msc_b) ||
                !alloc(&d_jmoe_pf_mid_gsc,     slim_mxfp4_only ? 0u : (routes * sizeof(float)))) {
                return false;
            }
            jmoe_pf_m_cap = M;
        }
        return true;
    }

    void free_pf_nvfp4() {
        if (d_pf_nvfp4_slab) { cudaFree(d_pf_nvfp4_slab); d_pf_nvfp4_slab = nullptr; }
        pf_nvfp4_slab_bytes = 0u;
        pf_nvfp4_ready = false;
        for (auto& L : layers) {
            L.nv4_wq_a = L.nv4_wkv = L.nv4_wq_b = L.nv4_idx_wq_b = {};
            L.nv4_wo_a = L.nv4_wo_b = L.nv4_sh_g = L.nv4_sh_u = L.nv4_sh_d = {};
        }
        for (auto& el : engram_layers) el.nv4_wkv = {};
    }

    void free_dp_enc() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        auto ce = [](cudaEvent_t& ev) { if (ev) { cudaEventDestroy(ev); ev = nullptr; } };
        if (stream_comm) { cudaStreamSynchronize(stream_comm); cudaStreamDestroy(stream_comm); stream_comm = nullptr; }
        ce(ev_kv_ready); ce(ev_kv_ag_done); ce(ev_ffn_prep_done); ce(ev_ffn_ag_done);
        ce(ev_moe_comb_h0); ce(ev_moe_comb_h1); ce(ev_xchg_h0_done); ce(ev_rs_h0_done); ce(ev_rs_h1_done);
        dp_comm_ready = false;
        cf(d_dp_sh_out); cf(d_dp_ffn_pkt_loc); cf(d_dp_ffn_pkt_all);
        cf(d_dp_kv_loc); cf(d_dp_kv_tail); cf(d_dp_ckv_loc); cf(d_dp_cgate_loc);
        dp_enc_m_cap = 0u;
        cf(d_dp_enc_slab);
        dp_enc_slab_bytes = 0u;
        dp_enc_layers.clear();
        dp_enc_ready = false;
    }

    bool ensure_dp_enc_scratch(uint32_t M) {
        if (!dp_enc_ready || tp_ws <= 1u || (M % tp_ws) != 0u) return false;
        const uint32_t M_loc = M / tp_ws;
        if (!dp_comm_ready && stream_comm == nullptr) {
            int p_lo = 0, p_hi = 0;
            (void)cudaDeviceGetStreamPriorityRange(&p_lo, &p_hi);
            const bool ok_sc =
                (cudaStreamCreateWithPriority(&stream_comm, cudaStreamNonBlocking, p_hi) == cudaSuccess) &&
                (cudaEventCreateWithFlags(&ev_kv_ready,      cudaEventDisableTiming) == cudaSuccess) &&
                (cudaEventCreateWithFlags(&ev_kv_ag_done,    cudaEventDisableTiming) == cudaSuccess) &&
                (cudaEventCreateWithFlags(&ev_ffn_prep_done, cudaEventDisableTiming) == cudaSuccess) &&
                (cudaEventCreateWithFlags(&ev_ffn_ag_done,   cudaEventDisableTiming) == cudaSuccess) &&
                (cudaEventCreateWithFlags(&ev_moe_comb_h0,   cudaEventDisableTiming) == cudaSuccess) &&
                (cudaEventCreateWithFlags(&ev_moe_comb_h1,   cudaEventDisableTiming) == cudaSuccess) &&
                (cudaEventCreateWithFlags(&ev_xchg_h0_done,  cudaEventDisableTiming) == cudaSuccess) &&
                (cudaEventCreateWithFlags(&ev_rs_h0_done,    cudaEventDisableTiming) == cudaSuccess) &&
                (cudaEventCreateWithFlags(&ev_rs_h1_done,    cudaEventDisableTiming) == cudaSuccess);
            dp_comm_ready = ok_sc;
        }
        if (M <= dp_enc_m_cap && d_dp_sh_out != nullptr && d_dp_ffn_pkt_all != nullptr && d_dp_kv_tail != nullptr) return true;
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_dp_sh_out); cf(d_dp_ffn_pkt_loc); cf(d_dp_ffn_pkt_all);
        cf(d_dp_kv_loc); cf(d_dp_kv_tail); cf(d_dp_ckv_loc); cf(d_dp_cgate_loc);
        dp_enc_m_cap = 0u;
        const size_t D        = hidden_size;
        const size_t d_pad128 = (D + 127ULL) & ~127ULL;
        const size_t x_half   = d_pad128 >> 1u;
        const size_t x_blk    = d_pad128 >> 5u;
        const size_t ids_off  = (x_half + x_blk + 15ULL) & ~15ULL;
        const size_t wts_off  = (ids_off + static_cast<size_t>(top_k) * 4ULL + 15ULL) & ~15ULL;
        const size_t pkt_b    = (wts_off + static_cast<size_t>(top_k) * 4ULL + 31ULL) & ~31ULL;
        auto alloc = [](auto** p, size_t nbytes) -> bool {
            return cudaMalloc(p, nbytes) == cudaSuccess && (*p != nullptr);
        };
        const size_t tail_b = static_cast<size_t>(tp_ws) * static_cast<size_t>(bloodengine::spark::ds41::kSwaWindow) * head_dim * sizeof(__nv_bfloat16);
        if (!alloc(&d_dp_sh_out,      static_cast<size_t>(M_loc) * D * sizeof(__nv_bfloat16)) ||
            !alloc(&d_dp_ffn_pkt_loc, static_cast<size_t>(M_loc) * pkt_b) ||
            !alloc(&d_dp_ffn_pkt_all, static_cast<size_t>(M) * pkt_b) ||
            !alloc(&d_dp_kv_loc,      static_cast<size_t>(M_loc) * head_dim * sizeof(__nv_bfloat16)) ||
            !alloc(&d_dp_kv_tail,     tail_b) ||
            !alloc(&d_dp_ckv_loc,     static_cast<size_t>(M_loc) * head_dim * sizeof(__nv_bfloat16)) ||
            !alloc(&d_dp_cgate_loc,   static_cast<size_t>(M_loc) * head_dim * sizeof(__nv_bfloat16))) {
            cf(d_dp_sh_out); cf(d_dp_ffn_pkt_loc); cf(d_dp_ffn_pkt_all);
            cf(d_dp_kv_loc); cf(d_dp_kv_tail); cf(d_dp_ckv_loc); cf(d_dp_cgate_loc);
            return false;
        }
        dp_enc_m_cap = M;
        return true;
    }

    /* Gather full 64H wq_b/wo_a/wo_b/attn_sink + full shared_w1/w3/w2 for L0..L19.
     * On sm_12x with BE_DS41_PF_NVFP4=1 (default), converts directly to NVFP4 (~1.72 GiB vs 3.59 GiB MXFP8 -> +1.87 GiB FREE & 345 TFLOPS)! */
    void build_dp_encoder(be_engine* e, uint64_t& tot_bytes) {
        using namespace bloodengine::spark::ds41;
        using namespace bloodengine::spark::ds41_rt;
        dp_enc_ready = false;
        if (!e || !e->roce || tp_ws < 2u || num_layers < kNumEncoderLayers || !mq64_bm64_smem_set) return;
        if (!ds41_parse_bool_env("BE_DS41_DP_ENCODER", true)) return;
        if (num_heads != static_cast<uint32_t>(kNumHeads) || o_groups != static_cast<uint32_t>(kOGroups) ||
            o_group_in != static_cast<uint32_t>(kOGroupInDim) || o_lora != static_cast<uint32_t>(kOLoraRank)) {
            return;
        }
        const bool use_nvfp4 = (ds41_sm_major() >= 12) && !e->exact_prefill_parity &&
                               ds41_parse_bool_env("BE_DS41_PF_NVFP4", true);
        auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
        auto mat_bytes = [&](size_t N, size_t K) -> size_t {
            if (use_nvfp4) {
                return align256(ds41_nvfp4_w_bytes(static_cast<int>(N), static_cast<int>(K))) +
                       align256(ds41_nvfp4_s_bytes(static_cast<int>(N), static_cast<int>(K)));
            }
            const size_t n_pad = (N + 127ULL) & ~127ULL;
            const size_t kb_p  = ((K >> 5u) + 3ULL) & ~3ULL;
            return align256(N * K) + align256(n_pad * kb_p);
        };
        const size_t W = static_cast<size_t>(tp_ws);
        size_t tot = 0u;
        size_t max_part_b = 0u;
        size_t max_raw_b  = 0u;
        bool want_shared  = true;
        for (uint32_t l = 0u; l < kNumEncoderLayers; ++l) {
            const Layer& L = layers[l];
            if (!ds41_is_fast_mxfp8(L.wq_b) || !ds41_is_fast_mxfp8(L.wo_a) || !ds41_is_fast_mxfp8(L.wo_b) ||
                !L.d_attn_sink || L.wq_b.d_bias || L.wo_a.d_bias || L.wo_b.d_bias ||
                L.wq_b.N * tp_ws != num_heads * head_dim ||
                L.wo_a.N * tp_ws != o_groups * o_lora ||
                L.wo_b.K * tp_ws != o_groups * o_lora) {
                return;
            }
            const size_t qb_w = static_cast<size_t>(num_heads * head_dim) * q_lora;
            const size_t oa_w = static_cast<size_t>(o_groups * o_lora) * o_group_in;
            const size_t ob_w = static_cast<size_t>(hidden_size) * (o_groups * o_lora);
            tot += mat_bytes(num_heads * head_dim, q_lora) +
                   mat_bytes(o_groups * o_lora, o_group_in) +
                   mat_bytes(hidden_size, o_groups * o_lora) +
                   align256(static_cast<size_t>(num_heads) * sizeof(float));
            max_part_b = std::max(max_part_b, std::max(qb_w, std::max(oa_w, ob_w)));
            max_raw_b  = std::max(max_raw_b,  std::max(qb_w, std::max(oa_w, ob_w)) >> 5u);
            if (!L.has_shared_expert || !ds41_is_fast_mxfp8(L.shared_gate) ||
                !ds41_is_fast_mxfp8(L.shared_up) || !ds41_is_fast_mxfp8(L.shared_down) ||
                L.shared_gate.d_bias || L.shared_up.d_bias || L.shared_down.d_bias ||
                L.sh_i_len * tp_ws != static_cast<uint32_t>(kMoeInterSize)) {
                want_shared = false;
            }
        }
        if (want_shared) {
            const size_t sh_w = static_cast<size_t>(kMoeInterSize) * hidden_size;
            tot += static_cast<size_t>(kNumEncoderLayers) * (
                2ULL * mat_bytes(kMoeInterSize, hidden_size) +
                mat_bytes(hidden_size, kMoeInterSize));
            max_part_b = std::max(max_part_b, sh_w);
            max_raw_b  = std::max(max_raw_b,  sh_w >> 5u);
        }
        const uint64_t avail = ds41_host_avail_bytes();
        const uint64_t need_spare = tot + (use_nvfp4 ? 2ULL : 1ULL) * max_part_b + max_raw_b + (5ULL << 30);
        int32_t ok_flag = (avail == 0ULL || avail >= need_spare) ? 1 : 0;
        if (ok_flag) {
            if (cudaMalloc(&d_dp_enc_slab, tot) != cudaSuccess) {
                d_dp_enc_slab = nullptr;
                ok_flag = 0;
            }
        }
        int agree = 1;
        uint64_t msg[8]{ static_cast<uint64_t>(ok_flag), static_cast<uint64_t>(want_shared ? 1 : 0),
                         static_cast<uint64_t>(use_nvfp4 ? 1 : 0), 0, 0, 0, 0, 0 };
        (void)be_roce_agree_ctrl_64b(e->roce, msg, &agree);
        if (!ok_flag || !agree) {
            if (d_dp_enc_slab) { cudaFree(d_dp_enc_slab); d_dp_enc_slab = nullptr; }
            return;
        }
        uint8_t* d_parts = nullptr;
        uint8_t* d_fullw = nullptr;
        uint8_t* d_raw   = nullptr;
        unsigned int* d_amax = nullptr;
        if (cudaMalloc(&d_parts, align256(max_part_b)) != cudaSuccess ||
            (use_nvfp4 && cudaMalloc(&d_fullw, align256(max_part_b)) != cudaSuccess) ||
            cudaMalloc(&d_raw,   align256(max_raw_b))  != cudaSuccess ||
            (use_nvfp4 && cudaMalloc(&d_amax, sizeof(unsigned int)) != cudaSuccess)) {
            if (d_parts) cudaFree(d_parts);
            if (d_fullw) cudaFree(d_fullw);
            if (d_raw)   cudaFree(d_raw);
            if (d_amax)  cudaFree(d_amax);
            cudaFree(d_dp_enc_slab);
            d_dp_enc_slab = nullptr;
            return;
        }

        auto ag_bytes = [&](const void* src, void* dst, size_t loc_b) -> bool {
            const int32_t rc = (tp_ws == 4u && (loc_b & 31ULL) == 0ULL &&
                                (reinterpret_cast<uintptr_t>(src) & 15ULL) == 0ULL &&
                                (reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL)
                ? be_roce_allgather_bytes_relayfree_4(e->roce, src, dst, loc_b, e->stream)
                : be_roce_allgather_fp8(e->roce, src, dst, loc_b, e->stream);
            return check_roce_rc(e, rc, "ds41_dp_enc_ag");
        };
        auto gather_cols = [&](const uint8_t* src, uint8_t* dst, size_t rows, size_t cols) -> bool {
            if (!ag_bytes(src, d_parts, rows * cols)) return false;
            for (size_t p = 0u; p < W; ++p) {
                if (cudaMemcpy2DAsync(dst + p * cols, W * cols, d_parts + p * rows * cols,
                                      cols, cols, rows, cudaMemcpyDeviceToDevice, e->stream) != cudaSuccess) {
                    return false;
                }
            }
            return true;
        };
        uint8_t* at = d_dp_enc_slab;
        auto take = [&](size_t n) -> uint8_t* { uint8_t* p = at; at += align256(n); return p; };
        auto gather_mat = [&](const BeMatrix& m, bool by_col, uint8_t*& out_w, uint8_t*& out_sc, float& out_gs) -> bool {
            const size_t full_N = by_col ? static_cast<size_t>(m.N) : (static_cast<size_t>(m.N) * W);
            const size_t full_K = by_col ? (static_cast<size_t>(m.K) * W) : static_cast<size_t>(m.K);
            if (use_nvfp4) {
                out_w  = take(ds41_nvfp4_w_bytes(static_cast<int>(full_N), static_cast<int>(full_K)));
                out_sc = take(ds41_nvfp4_s_bytes(static_cast<int>(full_N), static_cast<int>(full_K)));
                if (by_col) {
                    if (!gather_cols(reinterpret_cast<const uint8_t*>(m.d_w), d_fullw, m.N, m.K) ||
                        !gather_cols(reinterpret_cast<const uint8_t*>(m.d_s), d_raw,   m.N, m.K >> 5u)) return false;
                } else {
                    const size_t loc_w = static_cast<size_t>(m.N) * m.K;
                    if (!ag_bytes(m.d_w, d_fullw, loc_w) ||
                        !ag_bytes(m.d_s, d_raw,   loc_w >> 5u)) return false;
                }
                return ds41_build_nvfp4_from_mxfp8_gpu(
                    d_fullw, d_raw, out_w, out_sc, static_cast<int>(full_N), static_cast<int>(full_K),
                    d_amax, out_gs, e->stream);
            }
            const size_t w_b    = full_N * full_K;
            const size_t n_pad  = (full_N + 127ULL) & ~127ULL;
            const size_t kb     = full_K >> 5u;
            const size_t kb_pad = (kb + 3ULL) & ~3ULL;
            out_w  = take(w_b);
            out_sc = take(n_pad * kb_pad);
            out_gs = 1.0f;
            if (by_col) {
                if (!gather_cols(reinterpret_cast<const uint8_t*>(m.d_w), out_w, m.N, m.K) ||
                    !gather_cols(reinterpret_cast<const uint8_t*>(m.d_s), d_raw, m.N, m.K >> 5u)) return false;
            } else {
                const size_t loc_w = static_cast<size_t>(m.N) * m.K;
                if (!ag_bytes(m.d_w, out_w, loc_w) ||
                    !ag_bytes(m.d_s, d_raw, loc_w >> 5u)) return false;
            }
            const unsigned g = static_cast<unsigned>((n_pad * kb_pad + 255ULL) / 256ULL);
            ds41_rt_pdl(e->stream, dim3(g), dim3(256u), 0u, k_ds41_swizzle_ue8m0_128x4,
                        d_raw, out_sc, static_cast<int>(full_N), static_cast<int>(kb),
                        static_cast<int>(n_pad), static_cast<int>(kb_pad));
            return true;
        };

        dp_enc_layers.assign(kNumEncoderLayers, DpEncLayer{});
        bool all_ok = true;
        for (uint32_t l = 0u; l < kNumEncoderLayers && all_ok; ++l) {
            const Layer& L = layers[l];
            DpEncLayer& dp = dp_enc_layers[l];
            dp.is_nvfp4 = use_nvfp4;
            all_ok = gather_mat(L.wq_b, false, dp.wq_b_w, dp.wq_b_sc, dp.wq_b_gs) &&
                     gather_mat(L.wo_a, false, dp.wo_a_w, dp.wo_a_sc, dp.wo_a_gs) &&
                     gather_mat(L.wo_b, true,  dp.wo_b_w, dp.wo_b_sc, dp.wo_b_gs);
            dp.attn_sink = reinterpret_cast<float*>(take(static_cast<size_t>(num_heads) * sizeof(float)));
            if (all_ok) {
                all_ok = ag_bytes(L.d_attn_sink, dp.attn_sink, static_cast<size_t>(h_loc) * sizeof(float));
            }
            if (all_ok && want_shared) {
                all_ok = gather_mat(L.shared_gate, false, dp.sh_g_w, dp.sh_g_sc, dp.sh_g_gs) &&
                         gather_mat(L.shared_up,   false, dp.sh_u_w, dp.sh_u_sc, dp.sh_u_gs) &&
                         gather_mat(L.shared_down, true,  dp.sh_d_w, dp.sh_d_sc, dp.sh_d_gs);
                dp.has_shared = all_ok;
            }
        }
        cudaStreamSynchronize(e->stream);
        cudaFree(d_parts);
        if (d_fullw) cudaFree(d_fullw);
        cudaFree(d_raw);
        if (d_amax)  cudaFree(d_amax);
        if (!all_ok) {
            free_dp_enc();
            return;
        }
        dp_enc_slab_bytes = tot;
        dp_enc_ready      = true;
        tot_bytes        += tot;
        if (tp_rank == 0u) {
            fprintf(stderr, "[ds41_pack] DP-Encoder L0..19 READY (%s 64H+BM64%s, %.2f GiB/rank)\n",
                    use_nvfp4 ? "NVFP4" : "MXFP8", want_shared ? "+DPShared" : "",
                    static_cast<double>(tot) / (1024.0 * 1024.0 * 1024.0));
        }
    }

    /* Build Blackwell NVFP4 shadows for replicated/local prefill dense GEMMs:
     *   - L0..19: wq_a, wkv, idx_wq_b (~0.11 GiB -> completes 100% NVFP4 DP-Encoder!)
     *   - L20..39: wq_a, wkv, wq_b, idx_wq_b, wo_a, wo_b, shared_gate/up/down (~0.55 GiB on TP4!)
     *   - Engram L1/L14: wkv (~0.18 GiB -> 2.5x faster DP Engram!) */
    void build_pf_nvfp4_shadows(be_engine* e, uint64_t& tot_bytes) {
        using namespace bloodengine::spark::ds41;
        using namespace bloodengine::spark::ds41_rt;
        free_pf_nvfp4();
        if (!e || ds41_sm_major() < 12 || e->exact_prefill_parity || !ds41_parse_bool_env("BE_DS41_PF_NVFP4", true)) return;
        struct Item { const BeMatrix* m; Ds41Nvfp4Mat* dst; };
        std::vector<Item> items;
        auto add = [&](const BeMatrix& m, Ds41Nvfp4Mat& dst, bool ok) {
            if (ok && ds41_is_fast_mxfp8(m) && (m.K & 31u) == 0u) items.push_back({&m, &dst});
        };
        for (uint32_t li = 0u; li < num_layers; ++li) {
            Layer& L = layers[li];
            add(L.wq_a, L.nv4_wq_a, true);
            add(L.wkv,  L.nv4_wkv,  true);
            add(L.idx_wq_b, L.nv4_idx_wq_b, L.is_idx_src);
            if (!dp_enc_ready || li >= kNumEncoderLayers) {
                add(L.wq_b, L.nv4_wq_b, true);
                add(L.wo_a, L.nv4_wo_a, true);
                add(L.wo_b, L.nv4_wo_b, true);
                add(L.shared_gate, L.nv4_sh_g, L.has_shared_expert);
                add(L.shared_up,   L.nv4_sh_u, L.has_shared_expert);
                add(L.shared_down, L.nv4_sh_d, L.has_shared_expert);
            }
        }
        if (engram_active) {
            for (int i = 0; i < kNumEngramLayers; ++i) {
                add(engram_layers[i].wkv, engram_layers[i].nv4_wkv, true);
            }
        }
        if (items.empty()) return;
        auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
        size_t tot = 0u;
        for (const Item& it : items) {
            tot += align256(ds41_nvfp4_w_bytes(static_cast<int>(it.m->N), static_cast<int>(it.m->K))) +
                   align256(ds41_nvfp4_s_bytes(static_cast<int>(it.m->N), static_cast<int>(it.m->K)));
        }
        const uint64_t avail = ds41_host_avail_bytes();
        int32_t ok_flag = (avail == 0ULL || avail >= tot + (4ULL << 30)) ? 1 : 0;
        if (ok_flag && cudaMalloc(&d_pf_nvfp4_slab, tot) != cudaSuccess) {
            d_pf_nvfp4_slab = nullptr;
            ok_flag = 0;
        }
        if (tp_ws > 1u && e->roce != nullptr) {
            int agree = 1;
            uint64_t msg[8]{ static_cast<uint64_t>(ok_flag), 0, 0, 0, 0, 0, 0, 0 };
            (void)be_roce_agree_ctrl_64b(e->roce, msg, &agree);
            if (!ok_flag || !agree) {
                if (d_pf_nvfp4_slab) { cudaFree(d_pf_nvfp4_slab); d_pf_nvfp4_slab = nullptr; }
                return;
            }
        } else if (!ok_flag) {
            return;
        }
        unsigned int* d_amax = nullptr;
        if (cudaMalloc(&d_amax, sizeof(unsigned int)) != cudaSuccess) {
            free_pf_nvfp4();
            return;
        }
        uint8_t* at = d_pf_nvfp4_slab;
        bool all_ok = true;
        for (const Item& it : items) {
            const size_t wb = align256(ds41_nvfp4_w_bytes(static_cast<int>(it.m->N), static_cast<int>(it.m->K)));
            const size_t sb = align256(ds41_nvfp4_s_bytes(static_cast<int>(it.m->N), static_cast<int>(it.m->K)));
            uint8_t* pw = at; at += wb;
            uint8_t* ps = at; at += sb;
            float gs = 0.0f;
            if (!ds41_build_nvfp4_from_mxfp8_gpu(
                    reinterpret_cast<const uint8_t*>(it.m->d_w),
                    reinterpret_cast<const uint8_t*>(it.m->d_s),
                    pw, ps, static_cast<int>(it.m->N), static_cast<int>(it.m->K),
                    d_amax, gs, e->stream)) {
                all_ok = false;
                break;
            }
            *it.dst = {pw, ps, gs};
        }
        cudaStreamSynchronize(e->stream);
        cudaFree(d_amax);
        if (!all_ok) {
            free_pf_nvfp4();
            return;
        }
        pf_nvfp4_slab_bytes = tot;
        pf_nvfp4_ready      = true;
        tot_bytes          += tot;
        if (tp_rank == 0u) {
            fprintf(stderr, "[ds41_pack] Prefill NVFP4 dense shadows READY (%zu mats, %.2f GiB/rank)\n",
                    items.size(), static_cast<double>(tot) / (1024.0 * 1024.0 * 1024.0));
        }
    }

    /* Advisory LM Head Accelerator Builder for DS4.1:
     *   - MAT_JANG_AFFINE (4/6/8-bit) & MAT_MXFP8: 2-bit L2-optimal Lloyd-Max proxy shadow
     *     (`Ds41Proxy2LmHead`, ~186 MB -> ~0.83 ms M=1 / ~1.35 ms M=6) + parallel Top-256 exact rescore!
     *   - MAT_BF16: mathematical 0-ULP `e->cert_head` (INT4-g32).
     *   - Pre-allocates `d_aff6_blk_v/id` (~4 MB) for zero-spill LDG.128 exact Affine-6 fallback
     *     when `BE_CERT_HEAD=0` or `exact_prefill_parity`! */
    void ensure_ds41_cert_head(be_engine* e) {
        using namespace bloodengine::spark::ds41;
        using namespace bloodengine::spark::ds41_rt;
        if (cert_head_checked || !e || e->output_mult <= 0.0f) return;
        cert_head_checked = true;
        const BeMatrix& head = e->tie_embeddings ? e->embed_tokens : e->lm_head;
        if (head.d_w == nullptr || head.d_bias != nullptr || head.d_signs != nullptr ||
            head.N == 0u || (head.K & 31u) != 0u) {
            return;
        }
        /* Pre-allocate exact LDG.128 Affine-6 g64 reduction buffers BEFORE any CUDA Graph capture! */
        if (head.kind == MAT_JANG_AFFINE && head.bits == 6u && head.gs == 64u &&
            (head.K & 1023u) == 0u && ((head.wpr & 3u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(head.d_w) & 15u) == 0u)) {
            const size_t n_blks = static_cast<size_t>((head.N + 3u) / 4u);
            const size_t need   = 16ULL * n_blks;
            if (need > aff6_blk_cap || d_aff6_blk_v == nullptr || d_aff6_blk_id == nullptr) {
                if (d_aff6_blk_v)  { cudaFree(d_aff6_blk_v);  d_aff6_blk_v  = nullptr; }
                if (d_aff6_blk_id) { cudaFree(d_aff6_blk_id); d_aff6_blk_id = nullptr; }
                aff6_blk_cap = 0u;
                if (cudaMalloc(&d_aff6_blk_v, need * sizeof(float)) == cudaSuccess &&
                    cudaMalloc(&d_aff6_blk_id, need * sizeof(int32_t)) == cudaSuccess) {
                    aff6_blk_cap = need;
                } else {
                    if (d_aff6_blk_v)  { cudaFree(d_aff6_blk_v);  d_aff6_blk_v  = nullptr; }
                    if (d_aff6_blk_id) { cudaFree(d_aff6_blk_id); d_aff6_blk_id = nullptr; }
                }
            }
        }
        if (e->cert_head_ready || proxy2_head.ready()) return;
        const char* ch_env = std::getenv("BE_CERT_HEAD");
        if (ch_env && ch_env[0] == '0') return;
        const bool ch_force = (ch_env && ch_env[0] == '1');
        if (head.kind == MAT_BF16 && head.N >= 4096u) {
            /* Build fast 2-bit Lloyd-Max exact-rescore Proxy2 shadow (~49.6 MB on TP4 -> ~0.25 ms M=1 / ~0.40 ms M=6..16!) */
            const bool want_proxy2 = ds41_parse_bool_env("BE_DS41_BF16_PROXY2", true);
            const uint64_t avail_b = ds41_host_avail_bytes();
            if (want_proxy2 && head.N >= 8192u && (head.K & 63u) == 0u &&
                (ch_force || avail_b == 0ULL || avail_b >= (512ULL << 20))) {
                if (proxy2_head.build(
                        DS41_PROXY2_BF16, head.d_w, nullptr, nullptr,
                        head.N, head.K, 16u, 32u, head.K >> 1u, e->stream) == cudaSuccess) {
                    cudaStreamSynchronize(e->stream);
                }
            }
            /* Also build INT4-g32 cert_head (~99 MB on TP4): fallback for exact_prefill_parity AND 4.5x faster DSpark slot_logits! */
            if (e->cert_head.build_bf16(
                    reinterpret_cast<const __nv_bfloat16*>(head.d_w), head.N, head.K, e->stream) == cudaSuccess) {
                cudaStreamSynchronize(e->stream);
                e->cert_head_ready = true;
            }
        } else if (head.kind == MAT_JANG_AFFINE &&
                   (head.bits == 4u || head.bits == 6u || head.bits == 8u) &&
                   head.N >= 16384u && (head.K & 63u) == 0u &&
                   head.d_s != nullptr && head.d_b != nullptr &&
                   head.gs >= 32u && (head.gs & (head.gs - 1u)) == 0u) {
            const uint64_t avail_b = ds41_host_avail_bytes();
            const bool auto_ok = (avail_b == 0ULL || avail_b >= (768ULL << 20));
            if (ch_force || auto_ok) {
                if (proxy2_head.build(
                        DS41_PROXY2_AFFINE, head.d_w, head.d_s,
                        reinterpret_cast<const __nv_bfloat16*>(head.d_b),
                        head.N, head.K, head.bits, head.gs, head.wpr, e->stream) == cudaSuccess) {
                    cudaStreamSynchronize(e->stream);
                }
            }
        } else if (head.kind == MAT_MXFP8 && head.N >= 16384u && (head.K & 63u) == 0u && head.d_s != nullptr) {
            const uint64_t avail_b = ds41_host_avail_bytes();
            const bool auto_ok = (avail_b == 0ULL || avail_b >= (768ULL << 20));
            if (ch_force || auto_ok) {
                if (proxy2_head.build(
                        DS41_PROXY2_MXFP8, head.d_w, head.d_s, nullptr,
                        head.N, head.K, 8u, 32u, head.K >> 2u, e->stream) == cudaSuccess) {
                    cudaStreamSynchronize(e->stream);
                }
            }
        }
    }

    /* Unified DS4.1 LM Head Argmax Dispatcher (strict Law-7 0-ULP M=1 == M=2..8 == M=9..16!):
     *   1. Ds41Proxy2LmHead (~0.83 ms M=1, ~1.35 ms M=6, parallel 32-SM Top-256 exact rescore)
     *   2. Zero-spill LDG.128.NA exact Affine-6 g64 argmax (~2.33 ms M=1 when BE_CERT_HEAD=0)
     *   3. General `run_lm_head_argmax` fallback. */
    void run_lm_head_argmax(be_engine* e, const float* head_in, uint32_t W) {
        using namespace bloodengine::spark::ds41;
        using namespace bloodengine::spark::ds41_rt;
        const BeMatrix& head = e->tie_embeddings ? e->embed_tokens : e->lm_head;
        const bool sharded_b16 = e->lm_head_sharded_b16 && (e->roce != nullptr) && (tp_ws > 1u);

        /* Heads 1 and 2 only find the best token. A caller that reads the logits needs head 3. */
        if (proxy2_head.ready() && !e->need_all_logits && !e->exact_prefill_parity && W >= 1u && W <= 16u &&
            e->output_mult > 0.0f && head.d_bias == nullptr && head.d_signs == nullptr) {
            const uint32_t scan_n = (W == 1u) ? 1u : ((W + 7u) >> 3u);
            if (sharded_b16) {
                (void)proxy2_head.run_argmax(head_in, W, nullptr, e->d_argmax_pairs, tp_rank, tp_ws, e->stream, ds41_pdl_enabled());
                (void)check_roce_rc(e, be_roce_argmax_allgather_u64(e->roce, e->d_argmax_pairs, e->d_argmax, W, e->stream), "ds41_proxy2_argmax");
                e->cur_launches += 5u + scan_n;
            } else {
                (void)proxy2_head.run_argmax(head_in, W, e->d_argmax, nullptr, 0u, 1u, e->stream, ds41_pdl_enabled());
                e->cur_launches += 4u + scan_n;
            }
            return;
        }

        if (!e->cert_head_ready && !e->need_all_logits && W >= 1u && W <= 16u && e->output_mult > 0.0f &&
            head.kind == MAT_JANG_AFFINE && head.bits == 6u && head.gs == 64u &&
            head.d_bias == nullptr && head.d_signs == nullptr &&
            (head.K & 1023u) == 0u && ((head.wpr & 3u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(head.d_w) & 15u) == 0u) &&
            d_aff6_blk_v != nullptr && d_aff6_blk_id != nullptr) {
            const uint32_t n_blks = (head.N + 3u) / 4u;
            if (static_cast<size_t>(W) * n_blks <= aff6_blk_cap) {
                const auto* w_u32 = reinterpret_cast<const uint32_t*>(head.d_w);
                const auto* sc_bf = reinterpret_cast<const __nv_bfloat16*>(head.d_s);
                const auto* bi_bf = reinterpret_cast<const __nv_bfloat16*>(head.d_b);
                if (W == 1u) {
                    ds41_rt_pdl(e->stream, dim3(n_blks), dim3(128), 0, k_ds41_affine6_g64_lmhead_argmax_p1<1>,
                        w_u32, sc_bf, bi_bf, head_in, d_aff6_blk_v, d_aff6_blk_id,
                        1, static_cast<int>(head.N), static_cast<int>(head.K), static_cast<int>(head.wpr));
                    e->cur_launches++;
                } else {
                    for (uint32_t m0 = 0u; m0 < W; m0 += 8u) {
                        const uint32_t mc = std::min<uint32_t>(8u, W - m0);
                        ds41_rt_pdl(e->stream, dim3(n_blks), dim3(128), 0, k_ds41_affine6_g64_lmhead_argmax_p1<8>,
                            w_u32, sc_bf, bi_bf,
                            head_in + static_cast<size_t>(m0) * head.K,
                            d_aff6_blk_v + static_cast<size_t>(m0) * n_blks,
                            d_aff6_blk_id + static_cast<size_t>(m0) * n_blks,
                            static_cast<int>(mc), static_cast<int>(head.N), static_cast<int>(head.K), static_cast<int>(head.wpr));
                        e->cur_launches++;
                    }
                }
                if (sharded_b16) {
                    ds41_rt_pdl(e->stream, dim3(W), dim3(256), 0, k_ds41_lmhead_blk_reduce,
                        d_aff6_blk_v, d_aff6_blk_id, static_cast<int32_t*>(nullptr), e->d_argmax_pairs,
                        tp_rank, tp_ws, W, n_blks);
                    (void)check_roce_rc(e, be_roce_argmax_allgather_u64(e->roce, e->d_argmax_pairs, e->d_argmax, W, e->stream), "ds41_aff6_argmax");
                    e->cur_launches += 2u;
                } else {
                    ds41_rt_pdl(e->stream, dim3(W), dim3(256), 0, k_ds41_lmhead_blk_reduce,
                        d_aff6_blk_v, d_aff6_blk_id, e->d_argmax, static_cast<uint64_t*>(nullptr),
                        0u, 1u, W, n_blks);
                    e->cur_launches++;
                }
                return;
            }
        }
        ::run_lm_head_argmax(e, head_in, W);
    }

    bool ensure_strata_host_top_ids(size_t n_mk) {
        if (n_mk <= h_strata_top_cap && h_strata_top_ids != nullptr) return true;
        if (h_strata_top_ids) { cudaFreeHost(h_strata_top_ids); h_strata_top_ids = nullptr; h_strata_top_cap = 0u; }
        const size_t cap = std::max<size_t>(n_mk, 256ULL);
        if (cudaHostAlloc(&h_strata_top_ids, cap * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) return false;
        h_strata_top_cap = cap;
        return true;
    }

    bool ensure_strata_ep_ptrs(size_t n_mk) {
        if (n_mk <= strata_ep_ptrs_cap && h_strata_ptrs_ep && d_strata_ptrs_ep) return true;
        if (h_strata_ptrs_ep) { cudaFreeHost(h_strata_ptrs_ep); h_strata_ptrs_ep = nullptr; }
        if (d_strata_ptrs_ep) { cudaFree(d_strata_ptrs_ep);     d_strata_ptrs_ep = nullptr; }
        strata_ep_ptrs_cap = 0u;
        const size_t cap = std::max<size_t>(n_mk, 256ULL);
        if (cudaHostAlloc(&h_strata_ptrs_ep, cap * sizeof(const uint8_t*), cudaHostAllocDefault) != cudaSuccess ||
            cudaMalloc(&d_strata_ptrs_ep, cap * sizeof(const uint8_t*)) != cudaSuccess) {
            if (h_strata_ptrs_ep) { cudaFreeHost(h_strata_ptrs_ep); h_strata_ptrs_ep = nullptr; }
            if (d_strata_ptrs_ep) { cudaFree(d_strata_ptrs_ep);     d_strata_ptrs_ep = nullptr; }
            return false;
        }
        strata_ep_ptrs_cap = cap;
        return true;
    }

    /* Unified 1x/2x/3x/4x Switchless RoCEv2 BF16 AllReduce (3x Triangle Ring & 4x Relay-Free Paired RS+AG). */
    bool run_allreduce_bf16(be_engine* e, __nv_bfloat16* d_buf, size_t count, const char* tag) {
        return bloodengine::spark::ds41_rt::ds41_allreduce_bf16(
            e, d_buf, count, tag,
            d_roce_rf_f32, roce_rf_f32_cap,
            d_roce_rf_bf16, roce_rf_bf16_cap);
    }

    // One capture can go from a narrow Q/KV projection to a wider Q or
    // Engram projection. Reserve the actual padded widths on this rank.
    bool reserve_exl3_graph_scratch() {
        size_t x = 0, y = 0;
        auto include = [&](const BeMatrix& w) {
            if (w.kind != MAT_EXL3) return;
            x = std::max<size_t>(x, (w.K + 127u) & ~127u);
            y = std::max<size_t>(y, w.exl3_n_pad ? w.exl3_n_pad : ((w.N + 127u) & ~127u));
        };
        for (const auto& L : layers) {
            include(L.wq_a); include(L.wkv); include(L.wq_b);
            include(L.idx_wq_b); include(L.idx_weights_proj); include(L.moe_router);
            for (const auto& w : L.wo_a_grp) include(w);
            include(L.wo_b);
            include(L.shared_gate); include(L.shared_up); include(L.shared_down);
            // The fused shared expert also uses x for the padded gate output.
            if (L.shared_gate.kind == MAT_EXL3) x = std::max<size_t>(x, L.shared_gate.exl3_n_pad);
        }
        for (const auto& pool : kv_pools) { include(pool.comp_wkv); include(pool.comp_wgate); }
        for (const auto& el : engram_layers) include(el.wkv);
        for (const auto& dl : dsp_layers) include(dl.moe_router);
        return ensure_exl3_rot_scratch(kVerifyMaxRows * x, kVerifyMaxRows * y);
    }

    bool ensure_exl3_rot_scratch(size_t need_x_floats, size_t need_y_floats) {
        if ((d_exl3_rot_x && need_x_floats > exl3_rot_x_cap) ||
            (d_exl3_rot_y && need_y_floats > exl3_rot_y_cap)) destroy_graphs();
        if (need_x_floats > exl3_rot_x_cap) {
            if (d_exl3_rot_x) { cudaFree(d_exl3_rot_x); d_exl3_rot_x = nullptr; exl3_rot_x_cap = 0u; }
            if (cudaMalloc(&d_exl3_rot_x, need_x_floats * sizeof(float)) != cudaSuccess) return false;
            exl3_rot_x_cap = need_x_floats;
        }
        if (need_y_floats > exl3_rot_y_cap) {
            if (d_exl3_rot_y) { cudaFree(d_exl3_rot_y); d_exl3_rot_y = nullptr; exl3_rot_y_cap = 0u; }
            if (cudaMalloc(&d_exl3_rot_y, need_y_floats * sizeof(float)) != cudaSuccess) return false;
            exl3_rot_y_cap = need_y_floats;
        }
        return true;
    }

    bool ensure_wide_csr_scratch(uint32_t M_chunk, uint32_t E_loc, uint32_t k) {
        if (wide_csr_ws.d_tile_masks == nullptr) {
            if (wide_csr_ws.init() != cudaSuccess) return false;
        }
        const uint32_t need_e  = std::max<uint32_t>(E_loc, 1u);
        const uint32_t need_mk = std::max<uint32_t>(M_chunk * k, 64u);
        if (need_e > wide_csr_e_cap) {
            if (d_wide_csr_offsets) { cudaFree(d_wide_csr_offsets); d_wide_csr_offsets = nullptr; wide_csr_e_cap = 0u; }
            if (cudaMalloc(&d_wide_csr_offsets, static_cast<size_t>(need_e + 1u) * sizeof(uint32_t)) != cudaSuccess) return false;
            wide_csr_e_cap = need_e;
            h_wide_csr_offsets.resize(need_e + 1u);
        }
        if (need_mk > wide_csr_mk_cap) {
            if (d_wide_csr_rows)    { cudaFree(d_wide_csr_rows);    d_wide_csr_rows    = nullptr; }
            if (d_wide_csr_slots)   { cudaFree(d_wide_csr_slots);   d_wide_csr_slots   = nullptr; }
            if (d_wide_csr_weights) { cudaFree(d_wide_csr_weights); d_wide_csr_weights = nullptr; }
            wide_csr_mk_cap = 0u;
            if (cudaMalloc(&d_wide_csr_rows,    static_cast<size_t>(need_mk) * sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(&d_wide_csr_slots,   static_cast<size_t>(need_mk) * sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(&d_wide_csr_weights, static_cast<size_t>(need_mk) * sizeof(float))   != cudaSuccess) {
                return false;
            }
            wide_csr_mk_cap = need_mk;
        }
        return true;
    }

    bool ensure_exl3_grp_scratch(size_t max_rows, uint32_t k_pad, uint32_t i_pad, uint32_t d_pad) {
        const size_t cap_m = std::max<size_t>(max_rows, 32u);
        if (cap_m <= exl3_grp_m_cap && d_exl3_grp_x != nullptr) return true;
        auto cf = [](float*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_exl3_grp_x); cf(d_exl3_grp_g); cf(d_exl3_grp_u); cf(d_exl3_grp_act); cf(d_exl3_grp_dn);
        exl3_grp_m_cap = 0u;
        const size_t kd = std::max<size_t>(k_pad, d_pad);
        if (cudaMalloc(&d_exl3_grp_x,   cap_m * kd    * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_exl3_grp_g,   cap_m * i_pad * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_exl3_grp_u,   cap_m * i_pad * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_exl3_grp_act, cap_m * i_pad * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_exl3_grp_dn,  cap_m * kd    * sizeof(float)) != cudaSuccess) {
            cf(d_exl3_grp_x); cf(d_exl3_grp_g); cf(d_exl3_grp_u); cf(d_exl3_grp_act); cf(d_exl3_grp_dn);
            return false;
        }
        exl3_grp_m_cap = cap_m;
        return true;
    }

    /* Native GPU EXL3 Dense Projection:
     *   - M >= 17: L2-Tiled TC Prefill (`launch_exl3_tiled_tc_prefill`, hard <= 16 MiB scratch, 62.5 TF/s!)
     *   - M = 1..16: High-BW Trellis GEMV (`launch_exl3_trellis_gemv`, strict Law-7 0-ULP!)
     *   Falls back cleanly to `run_linear` for non-EXL3 matrices. */
    bool emit_exl3_dense_linear(
        be_engine* e, const BeMatrix& w, const float* x_f32, float* y_f32, uint32_t M, bool add_bias)
    {
        using namespace bloodengine::spark::exl3;
        if (w.kind != MAT_EXL3 || !w.d_w || !w.d_exl3_su || !w.d_exl3_sv) {
            run_linear(e, w, x_f32, y_f32, M, add_bias);
            return true;
        }
        const uint32_t n_pad = (w.exl3_n_pad != 0u) ? w.exl3_n_pad : ((w.N + 127u) & ~127u);
        const uint32_t k_pad = (w.K + 127u) & ~127u;
        const bool pdl = bloodengine::spark::ds41::ds41_pdl_enabled();

#if defined(BE_HAS_CUBLASLT) && BE_EXL3_HAS_CUBLASLT
        if (M >= 17u && e->lt_handle != nullptr && (w.K & 127u) == 0u && (n_pad & 127u) == 0u) {
            if (launch_exl3_tiled_tc_prefill(
                    e->lt_handle, exl3_pf_sc,
                    reinterpret_cast<const uint16_t*>(w.d_w),
                    w.d_exl3_su, w.d_exl3_sv,
                    x_f32, y_f32, M, n_pad, w.K, w.bits, w.exl3_variant,
                    EXL3_PREFILL_AUTO, e->stream, pdl, w.N) == cudaSuccess)
            {
                e->cur_launches += 3u;
                if (add_bias && w.d_bias != nullptr) {
                    const size_t tot = static_cast<size_t>(M) * w.N;
                    k_eng_add_bias_rows<<<static_cast<unsigned>((tot + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                        y_f32, w.d_bias, M, w.N);
                    e->cur_launches++;
                }
                return true;
            }
        }
#endif
        if (!ensure_exl3_rot_scratch(static_cast<size_t>(M) * k_pad, static_cast<size_t>(M) * n_pad)) {
            run_linear(e, w, x_f32, y_f32, M, add_bias);
            return true;
        }
        if (launch_exl3_fwht128_scale(x_f32, w.d_exl3_su, d_exl3_rot_x, M, k_pad, 1.0f, true,
                                      e->stream, pdl, k_pad, w.K) != cudaSuccess ||
            launch_exl3_trellis_gemv(reinterpret_cast<const uint16_t*>(w.d_w),
                                     d_exl3_rot_x, d_exl3_rot_y, M, n_pad, k_pad,
                                     w.bits, w.exl3_variant, e->stream, pdl, n_pad) != cudaSuccess ||
            launch_exl3_fwht128_scale(d_exl3_rot_y, w.d_exl3_sv, y_f32, M, n_pad, 1.0f / 128.0f, false,
                                      e->stream, pdl, w.N, n_pad) != cudaSuccess) {
            run_linear(e, w, x_f32, y_f32, M, add_bias);
            return true;
        }
        e->cur_launches += 3u;
        if (add_bias && w.d_bias != nullptr) {
            const size_t tot = static_cast<size_t>(M) * w.N;
            k_eng_add_bias_rows<<<static_cast<unsigned>((tot + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                y_f32, w.d_bias, M, w.N);
            e->cur_launches++;
        }
        return true;
    }

    /* Native GPU EXL3 Shared Expert (`launch_exl3_fused_gu_swiglu` at M<=16, tiled TC prefill at M>=17). */
    bool emit_exl3_shared_expert(be_engine* e, const Layer& L, uint32_t M) {
        using namespace bloodengine::spark::exl3;
        using namespace bloodengine::spark::ds41;
        if (L.shared_gate.kind != MAT_EXL3 || L.shared_up.kind != MAT_EXL3 || L.shared_down.kind != MAT_EXL3) {
            return false;
        }
        const uint32_t D = hidden_size;
        const size_t   MD = static_cast<size_t>(M) * D;
        const unsigned grid_md = static_cast<unsigned>((MD + 255ULL) / 256ULL);
        const bool pdl = ds41_pdl_enabled();

        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(grid_md), dim3(256u), 0u,
            k_ds41_bf16_to_f32_pdl, d_x_norm_bf16, d_x_norm_f32, MD);
        e->cur_launches++;

        const uint32_t g_npad = (L.shared_gate.exl3_n_pad != 0u) ? L.shared_gate.exl3_n_pad : ((L.sh_i_len + 127u) & ~127u);
        const uint32_t d_npad = (L.shared_down.exl3_n_pad != 0u) ? L.shared_down.exl3_n_pad : ((D + 127u) & ~127u);
        const uint32_t k_pad  = (D + 127u) & ~127u;
        const bool can_fuse_gu = (M <= 16u) &&
                                 (L.shared_gate.bits == L.shared_up.bits) &&
                                 (L.shared_gate.exl3_variant == L.shared_up.exl3_variant) &&
                                 (g_npad == ((L.shared_up.exl3_n_pad != 0u) ? L.shared_up.exl3_n_pad : g_npad)) &&
                                 (L.shared_gate.d_bias == nullptr && L.shared_up.d_bias == nullptr) &&
                                 ((g_npad & 127u) == 0u) && ((k_pad & 127u) == 0u) &&
                                 (L.shared_gate.d_exl3_su != nullptr && L.shared_down.d_exl3_su != nullptr);

        if (can_fuse_gu &&
            ensure_exl3_rot_scratch(static_cast<size_t>(M) * std::max<uint32_t>(k_pad, g_npad),
                                    static_cast<size_t>(M) * std::max<uint32_t>(g_npad, d_npad)))
        {
            /* 1. Single FWHT-128 on input -> 2. Fused Gate+Up+SwiGLU(clamp=10)+su_down+FWHT-128
             * -> 3. Trellis Down GEMV -> 4. Output FWHT-128 + sv_down -> BF16! */
            if (launch_exl3_fwht128_scale(d_x_norm_f32, L.shared_gate.d_exl3_su, d_exl3_rot_x,
                                          M, k_pad, 1.0f, true, e->stream, pdl, k_pad, D) == cudaSuccess &&
                launch_exl3_fused_gu_swiglu(
                    reinterpret_cast<const uint16_t*>(L.shared_gate.d_w), L.shared_gate.d_exl3_sv,
                    reinterpret_cast<const uint16_t*>(L.shared_up.d_w),   L.shared_up.d_exl3_sv,
                    d_exl3_rot_x, d_sh_act_f32,
                    M, g_npad, k_pad, L.shared_gate.bits, L.shared_gate.exl3_variant,
                    /*act_kind=*/2u, kSwiGluClamp, e->stream, pdl, L.sh_i_len,
                    L.shared_down.d_exl3_su, d_exl3_rot_y, /*apply_out_fwht=*/true) == cudaSuccess &&
                launch_exl3_trellis_gemv(
                    reinterpret_cast<const uint16_t*>(L.shared_down.d_w),
                    d_exl3_rot_y, d_exl3_rot_x, M, d_npad, g_npad,
                    L.shared_down.bits, L.shared_down.exl3_variant, e->stream, pdl, d_npad) == cudaSuccess &&
                launch_exl3_fwht128_scale(
                    d_exl3_rot_x, L.shared_down.d_exl3_sv, d_tmp_d_f32,
                    M, d_npad, 1.0f / 128.0f, false, e->stream, pdl, D, d_npad) == cudaSuccess)
            {
                e->cur_launches += 4u;
                if (L.shared_down.d_bias != nullptr) {
                    k_eng_add_bias_rows<<<grid_md, 256, 0, e->stream>>>(d_tmp_d_f32, L.shared_down.d_bias, M, D);
                    e->cur_launches++;
                }
                bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(grid_md), dim3(256u), 0u,
                    k_ds41_f32_to_bf16_pdl, d_tmp_d_f32, d_branch_bf16, MD);
                e->cur_launches++;
                return true;
            }
        }

        /* M >= 17 (L2-Tiled TC Prefill <= 16 MiB) or mismatched bits2 fallback */
        emit_exl3_dense_linear(e, L.shared_gate, d_x_norm_f32, d_sh_gate_f32, M, true);
        emit_exl3_dense_linear(e, L.shared_up,   d_x_norm_f32, d_sh_up_f32,   M, true);
        const size_t n_sh = static_cast<size_t>(M) * L.sh_i_len;
        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream,
            dim3(static_cast<unsigned>((n_sh + 255ULL) / 256ULL)), dim3(256u), 0u,
            k_ds41_swiglu_clamp10_f32_pdl, d_sh_gate_f32, d_sh_up_f32, d_sh_act_f32, n_sh, kSwiGluClamp);
        e->cur_launches++;
        emit_exl3_dense_linear(e, L.shared_down, d_sh_act_f32, d_tmp_d_f32, M, true);
        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(grid_md), dim3(256u), 0u,
            k_ds41_f32_to_bf16_pdl, d_tmp_d_f32, d_branch_bf16, MD);
        e->cur_launches++;
        return true;
    }

    /* 100% GPU-Native EXL3 MoE Prefill (M >= 17, ZERO CPU dequantization!):
     *   Uses Wave 23 atomic-free deterministic WIDE_CSR (`BeWideCsr1024Workspace`) +
     *   Wave 20C `launch_exl3_tiled_tc_prefill` (hard <= 16 MiB scratch cap for me>=17) +
     *   `launch_exl3_fused_gu_swiglu` / `launch_exl3_trellis_gemv` (for sparse me<=16 buckets)! */
    bool run_exl3_moe_prefill_gpu(
        be_engine* e, const Layer& L, uint32_t M, bool use_vl_router, const uint8_t* d_is_img_eff)
    {
        using namespace bloodengine::spark::ds41;
        using namespace bloodengine::spark::ds41_rt;
        using namespace bloodengine::spark::exl3;
        using namespace bloodengine::spark::edit_copy;

        const auto& gp = L.exp_gate;
        const auto& up = L.exp_up;
        const auto& dp = L.exp_down;
        if (gp.kind != bloodengine::spark::moe3d::MOE3D_EXL3 ||
            up.kind != bloodengine::spark::moe3d::MOE3D_EXL3 ||
            dp.kind != bloodengine::spark::moe3d::MOE3D_EXL3) {
            return false;
        }
        const uint32_t D      = hidden_size;
        const uint32_t I_loc  = gp.N;
        const uint32_t k_pad  = gp.eff_exl3_k_pad();
        const uint32_t i_pad  = gp.eff_exl3_n_pad();
        const uint32_t d_pad  = dp.eff_exl3_n_pad();
        const uint32_t e_loc  = ep_end - ep_start;
        const bool     pdl    = ds41_pdl_enabled();

        launch_ds41_moe_router_topk(
            e->d_moe_grp_logits, L.d_router_bias,
            use_vl_router ? L.d_router_bias_vl : nullptr,
            use_vl_router ? d_is_img_eff : nullptr,
            moe_sc.d_top_ids, moe_sc.d_top_w,
            static_cast<int>(M), static_cast<int>(num_experts), static_cast<int>(top_k),
            routed_scale, e->stream);
        e->cur_launches++;

        const size_t MD = static_cast<size_t>(M) * D;
        const unsigned grid_md = static_cast<unsigned>((MD + 255ULL) / 256ULL);
        ds41_rt_pdl(e->stream, dim3(grid_md), dim3(256u), 0u, k_ds41_bf16_to_f32_pdl,
                    d_x_norm_bf16, d_x_norm_f32, MD);
        cudaMemsetAsync(d_branch_f32, 0, MD * sizeof(float), e->stream);
        e->cur_launches++;

        const size_t g_exp_stride  = gp.eff_exl3_expert_u16_stride();
        const size_t u_exp_stride  = up.eff_exl3_expert_u16_stride();
        const size_t d_exp_stride  = dp.eff_exl3_expert_u16_stride();
        const auto*  g_trel_base   = reinterpret_cast<const uint16_t*>(gp.d_w);
        const auto*  u_trel_base   = reinterpret_cast<const uint16_t*>(up.d_w);
        const auto*  d_trel_base   = reinterpret_cast<const uint16_t*>(dp.d_w);
        const auto*  g_sv_base     = reinterpret_cast<const float*>(gp.d_s);
        const auto*  u_sv_base     = reinterpret_cast<const float*>(up.d_s);
        const auto*  d_sv_base     = reinterpret_cast<const float*>(dp.d_s);
        const uint32_t g_b2 = gp.eff_exl3_bits2(), u_b2 = up.eff_exl3_bits2(), d_b2 = dp.eff_exl3_bits2();

        const uint32_t chunk_max = std::min<uint32_t>(M, kWideCsr1024MaxM);
        if (!ensure_wide_csr_scratch(chunk_max, num_experts, top_k)) return false;

        for (uint32_t m0 = 0u; m0 < M; m0 += chunk_max) {
            const uint32_t mc = std::min<uint32_t>(chunk_max, M - m0);
            if (wide_csr_ws.launch(
                    moe_sc.d_top_ids + static_cast<size_t>(m0) * top_k,
                    moe_sc.d_top_w   + static_cast<size_t>(m0) * top_k,
                    d_wide_csr_offsets, d_wide_csr_rows, d_wide_csr_slots, d_wide_csr_weights,
                    mc, num_experts, top_k, e->stream, pdl) != cudaSuccess) {
                return false;
            }
            e->cur_launches += 2u;

            cudaMemcpyAsync(h_wide_csr_offsets.data(), d_wide_csr_offsets,
                            static_cast<size_t>(num_experts + 1u) * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, e->stream);
            cudaStreamSynchronize(e->stream);

            uint32_t max_me = 0u;
            for (uint32_t le = 0u; le < e_loc; ++le) {
                const uint32_t ge = ep_start + le;
                const uint32_t me = h_wide_csr_offsets[ge + 1u] - h_wide_csr_offsets[ge];
                if (me > max_me) max_me = me;
            }
            if (max_me == 0u) continue;
            if (!ensure_exl3_grp_scratch(max_me, k_pad, i_pad, d_pad)) return false;
            if (!ensure_exl3_rot_scratch(static_cast<size_t>(max_me) * std::max<uint32_t>(k_pad, i_pad),
                                         static_cast<size_t>(max_me) * std::max<uint32_t>(i_pad, d_pad))) {
                return false;
            }

            const float* x_chunk = d_x_norm_f32 + static_cast<size_t>(m0) * D;
            float*       y_chunk = d_branch_f32 + static_cast<size_t>(m0) * D;

            for (uint32_t le = 0u; le < e_loc; ++le) {
                const uint32_t ge  = ep_start + le;
                const uint32_t off = h_wide_csr_offsets[ge];
                const uint32_t me  = h_wide_csr_offsets[ge + 1u] - off;
                if (me == 0u) continue;

                const int32_t* rows_e = d_wide_csr_rows    + off;
                const float*   wts_e  = d_wide_csr_weights + off;
                ds41_rt_pdl(e->stream, dim3((D + 255u) / 256u, me), dim3(256u), 0u,
                            k_ds41_gather_rows_f32_pdl, x_chunk, rows_e, d_exl3_grp_x, me, D);
                e->cur_launches++;

                const uint16_t* g_tr = g_trel_base + static_cast<size_t>(le) * g_exp_stride;
                const uint16_t* u_tr = u_trel_base + static_cast<size_t>(le) * u_exp_stride;
                const uint16_t* d_tr = d_trel_base + static_cast<size_t>(le) * d_exp_stride;
                const float* g_sv = g_sv_base + static_cast<size_t>(le) * gp.eff_stride_n();
                const float* u_sv = u_sv_base + static_cast<size_t>(le) * up.eff_stride_n();
                const float* d_sv = d_sv_base + static_cast<size_t>(le) * dp.eff_stride_n();
                const float* g_su = gp.d_su + (gp.exl3_su_per_expert ? (static_cast<size_t>(le) * gp.K) : 0u);
                const float* u_su = up.d_su + (up.exl3_su_per_expert ? (static_cast<size_t>(le) * up.K) : 0u);
                const float* d_su = dp.d_su + (dp.exl3_su_per_expert ? (static_cast<size_t>(le) * dp.K) : 0u);

                bool done_e = false;
#if defined(BE_HAS_CUBLASLT) && BE_EXL3_HAS_CUBLASLT
                if (me >= 17u && e->lt_handle != nullptr && D == k_pad && I_loc == i_pad) {
                    if (launch_exl3_tiled_tc_prefill(e->lt_handle, exl3_pf_sc, g_tr, g_su, g_sv,
                            d_exl3_grp_x, d_exl3_grp_g, me, i_pad, k_pad, g_b2, gp.exl3_variant,
                            EXL3_PREFILL_AUTO, e->stream, pdl, I_loc) == cudaSuccess &&
                        launch_exl3_tiled_tc_prefill(e->lt_handle, exl3_pf_sc, u_tr, u_su, u_sv,
                            d_exl3_grp_x, d_exl3_grp_u, me, i_pad, k_pad, u_b2, up.exl3_variant,
                            EXL3_PREFILL_AUTO, e->stream, pdl, I_loc) == cudaSuccess)
                    {
                        const size_t n_act = static_cast<size_t>(me) * I_loc;
                        ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>((n_act + 255ULL) / 256ULL)), dim3(256u), 0u,
                                    k_ds41_swiglu_clamp10_f32_pdl, d_exl3_grp_g, d_exl3_grp_u, d_exl3_grp_act,
                                    n_act, kSwiGluClamp);
                        if (launch_exl3_tiled_tc_prefill(e->lt_handle, exl3_pf_sc, d_tr, d_su, d_sv,
                                d_exl3_grp_act, d_exl3_grp_dn, me, d_pad, i_pad, d_b2, dp.exl3_variant,
                                EXL3_PREFILL_AUTO, e->stream, pdl, D) == cudaSuccess) {
                            e->cur_launches += 7u;
                            done_e = true;
                        }
                    }
                }
#endif
                if (!done_e) {
                    const bool same_gu = (g_b2 == u_b2) && (gp.exl3_variant == up.exl3_variant) &&
                                         (g_su == u_su || (!gp.exl3_su_per_expert && !up.exl3_su_per_expert));
                    if (same_gu) {
                        if (launch_exl3_fwht128_scale(d_exl3_grp_x, g_su, d_exl3_rot_x,
                                me, k_pad, 1.0f, true, e->stream, pdl, k_pad, D) != cudaSuccess ||
                            launch_exl3_fused_gu_swiglu(g_tr, g_sv, u_tr, u_sv, d_exl3_rot_x, d_exl3_grp_act,
                                me, i_pad, k_pad, g_b2, gp.exl3_variant, /*act_kind=*/2u, kSwiGluClamp,
                                e->stream, pdl, I_loc, d_su, d_exl3_rot_y, /*apply_out_fwht=*/true) != cudaSuccess ||
                            launch_exl3_trellis_gemv(d_tr, d_exl3_rot_y, d_exl3_rot_x,
                                me, d_pad, i_pad, d_b2, dp.exl3_variant, e->stream, pdl, d_pad) != cudaSuccess ||
                            launch_exl3_fwht128_scale(d_exl3_rot_x, d_sv, d_exl3_grp_dn,
                                me, d_pad, 1.0f / 128.0f, false, e->stream, pdl, D, d_pad) != cudaSuccess) {
                            return false;
                        }
                        e->cur_launches += 4u;
                    } else {
                        if (launch_exl3_fwht128_scale(d_exl3_grp_x, g_su, d_exl3_rot_x, me, k_pad, 1.0f, true, e->stream, pdl, k_pad, D) != cudaSuccess ||
                            launch_exl3_trellis_gemv(g_tr, d_exl3_rot_x, d_exl3_rot_y, me, i_pad, k_pad, g_b2, gp.exl3_variant, e->stream, pdl, i_pad) != cudaSuccess ||
                            launch_exl3_fwht128_scale(d_exl3_rot_y, g_sv, d_exl3_grp_g, me, i_pad, 1.0f / 128.0f, false, e->stream, pdl, I_loc, i_pad) != cudaSuccess ||
                            launch_exl3_fwht128_scale(d_exl3_grp_x, u_su, d_exl3_rot_x, me, k_pad, 1.0f, true, e->stream, pdl, k_pad, D) != cudaSuccess ||
                            launch_exl3_trellis_gemv(u_tr, d_exl3_rot_x, d_exl3_rot_y, me, i_pad, k_pad, u_b2, up.exl3_variant, e->stream, pdl, i_pad) != cudaSuccess ||
                            launch_exl3_fwht128_scale(d_exl3_rot_y, u_sv, d_exl3_grp_u, me, i_pad, 1.0f / 128.0f, false, e->stream, pdl, I_loc, i_pad) != cudaSuccess) {
                            return false;
                        }
                        const size_t n_act = static_cast<size_t>(me) * I_loc;
                        ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>((n_act + 255ULL) / 256ULL)), dim3(256u), 0u,
                                    k_ds41_swiglu_clamp10_f32_pdl, d_exl3_grp_g, d_exl3_grp_u, d_exl3_grp_act, n_act, kSwiGluClamp);
                        if (launch_exl3_fwht128_scale(d_exl3_grp_act, d_su, d_exl3_rot_x, me, i_pad, 1.0f, true, e->stream, pdl, i_pad, I_loc) != cudaSuccess ||
                            launch_exl3_trellis_gemv(d_tr, d_exl3_rot_x, d_exl3_rot_y, me, d_pad, i_pad, d_b2, dp.exl3_variant, e->stream, pdl, d_pad) != cudaSuccess ||
                            launch_exl3_fwht128_scale(d_exl3_rot_y, d_sv, d_exl3_grp_dn, me, d_pad, 1.0f / 128.0f, false, e->stream, pdl, D, d_pad) != cudaSuccess) {
                            return false;
                        }
                        e->cur_launches += 10u;
                    }
                }

                ds41_rt_pdl(e->stream, dim3((D + 255u) / 256u, me), dim3(256u), 0u,
                            k_ds41_scatter_add_weighted_f32_pdl, d_exl3_grp_dn, rows_e, wts_e, y_chunk, me, D);
                e->cur_launches++;
            }
        }
        if (L.has_shared_expert) {
            ds41_rt_pdl(e->stream, dim3(grid_md), dim3(256u), 0u, k_ds41_f32_to_bf16_add_inplace,
                        d_branch_f32, d_branch_bf16, MD);
        } else {
            ds41_rt_pdl(e->stream, dim3(grid_md), dim3(256u), 0u, k_ds41_f32_to_bf16_pdl,
                        d_branch_f32, d_branch_bf16, MD);
        }
        e->cur_launches++;
        return true;
    }

    /* Opt-in EditCopy (`K <= 191`) + Lazy Per-Layer Staged SWA-128 Helpers (`BE_EDIT_COPY=1`) */
    bool edit_copy_ready() const noexcept {
        return edit_copy_enabled && (edit_copy_drafter != nullptr);
    }

    void edit_copy_ingest_prompt(const int32_t* tokens, uint32_t count) {
        if (!edit_copy_ready() || !tokens || count == 0u) return;
        edit_copy_drafter->ingest_prompt(tokens, count);
    }

    uint32_t edit_copy_propose(uint32_t max_k, std::vector<int32_t>& out_draft) {
        out_draft.clear();
        if (!edit_copy_ready() || max_k == 0u) return 0u;
        const uint32_t cap = std::min<uint32_t>(max_k, bloodengine::spark::edit_copy::kEditCopyMaxK);
        out_draft.resize(cap);
        uint32_t got = 0u;
        if (!edit_copy_drafter->propose(out_draft.data(), cap, &got, nullptr)) got = 0u;
        out_draft.resize(got);
        return got;
    }

    void edit_copy_observe_commit(const int32_t* emitted, uint32_t n_emit, uint32_t n_acc) {
        if (!edit_copy_ready()) return;
        if (edit_copy_drafter->last_proposed_k > 0u) {
            const bool has_bonus = (emitted != nullptr && n_emit > n_acc);
            const int32_t bonus_tok = has_bonus ? emitted[n_acc] : 0;
            edit_copy_drafter->commit_feedback(n_acc, bonus_tok, has_bonus);
        } else if (emitted != nullptr && n_emit > 0u) {
            edit_copy_drafter->ingest_generated(emitted, n_emit);
        }
    }

    bool ensure_staged_swa128_layers() {
        if (!edit_copy_enabled) return false;
        if (staged_swa128.size() == num_layers) return true;
        for (auto& s : staged_swa128) s.destroy();
        staged_swa128.resize(num_layers);
        for (uint32_t li = 0u; li < num_layers; ++li) {
            if (staged_swa128[li].init(1u, head_dim, bloodengine::spark::edit_copy::kSwa128MaxStageM) != cudaSuccess) {
                for (auto& s : staged_swa128) s.destroy();
                staged_swa128.clear();
                return false;
            }
        }
        return true;
    }

    cudaError_t stage_swa128_kv(uint32_t li, const __nv_bfloat16* d_kv_in, uint32_t M, cudaStream_t stream) {
        if (li >= staged_swa128.size()) return cudaErrorInvalidValue;
        /* DS4.1 uses single-latent K=V, so d_kv_in serves both K and V in the staged transaction buffer! */
        return staged_swa128[li].stage_kv(d_kv_in, d_kv_in, M, stream, bloodengine::spark::ds41::ds41_pdl_enabled());
    }

    cudaError_t commit_staged_swa128(uint32_t li, uint32_t n_acc, uint32_t M, cudaStream_t stream) {
        if (li >= staged_swa128.size()) return cudaErrorInvalidValue;
        return staged_swa128[li].commit(n_acc, M, nullptr, stream, bloodengine::spark::ds41::ds41_pdl_enabled());
    }

    /* Live SparkStrataGpuPool MoE Layer Execution for DS4.1 (0 B RAM tier, Prefill Histogram Warmup,
     * L+1/L+2 Lookahead, Tiny-Budget Microbatching, 0-ULP Slot-Indirect MXFP4/NVFP4/JANGHT/MXFP8/Affine/BF16!). */
    bool run_strata_moe_layer(
        be_engine* e, Layer& L, uint32_t M, bool use_vl_router, const uint8_t* d_is_img_eff)
    {
        using namespace bloodengine::spark::ds41;
        using namespace bloodengine::spark::ds41_rt;
        using namespace bloodengine::spark::strata_gpu;

        launch_ds41_moe_router_topk(
            e->d_moe_grp_logits, L.d_router_bias,
            use_vl_router ? L.d_router_bias_vl : nullptr,
            use_vl_router ? d_is_img_eff : nullptr,
            moe_sc.d_top_ids, moe_sc.d_top_w,
            static_cast<int>(M), static_cast<int>(num_experts), static_cast<int>(top_k),
            routed_scale, e->stream);
        e->cur_launches++;

        const size_t total_mk = static_cast<size_t>(M) * top_k;
        if (!ensure_strata_host_top_ids(total_mk)) return false;
        cudaMemcpyAsync(h_strata_top_ids, moe_sc.d_top_ids, total_mk * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, e->stream);
        cudaStreamSynchronize(e->stream);

        /* Record prefill routing histograms -> warm_from_prefill before decode token 0! */
        if (M > 1u) {
            const size_t hist_base = static_cast<size_t>(L.strata_layer_idx) * strata_e_loc;
            for (size_t i = 0u; i < total_mk; ++i) {
                const int32_t gid = h_strata_top_ids[i];
                if (gid >= static_cast<int32_t>(ep_start) && gid < static_cast<int32_t>(ep_end)) {
                    const uint32_t le = static_cast<uint32_t>(gid) - ep_start;
                    if (hist_base + le < strata_prefill_hist.size()) {
                        strata_prefill_hist[hist_base + le]++;
                        strata_prefill_dirty = true;
                    }
                }
            }
        } else if (strata_prefill_dirty) {
            (void)strata_pool.warm_from_prefill(strata_prefill_hist, e->stream);
            std::fill(strata_prefill_hist.begin(), strata_prefill_hist.end(), 0u);
            strata_prefill_dirty = false;
        }

        const bool full_local = (ep_start == 0u && ep_end == num_experts);
        const uint32_t D      = hidden_size;
        uint32_t m0 = 0u;
        while (m0 < M) {
            uint32_t mc = std::min<uint32_t>(M - m0, 16u); /* bounded microbatch for JANGT prep scratch & tiny VRAM */
            while (mc >= 1u) {
                const size_t sub_mk = static_cast<size_t>(mc) * top_k;
                strata_eids_tmp.clear();
                strata_eids_tmp.reserve(sub_mk);
                bool any_remote = false;
                for (size_t i = 0u; i < sub_mk; ++i) {
                    const int32_t gid = h_strata_top_ids[static_cast<size_t>(m0) * top_k + i];
                    if (gid >= static_cast<int32_t>(ep_start) && gid < static_cast<int32_t>(ep_end)) {
                        strata_eids_tmp.push_back(static_cast<uint32_t>(gid) - ep_start);
                    } else {
                        any_remote = true;
                    }
                }
                if (strata_eids_tmp.empty()) {
                    if (!L.has_shared_expert) {
                        cudaMemsetAsync(d_branch_bf16 + static_cast<size_t>(m0) * D, 0,
                                        static_cast<size_t>(mc) * D * sizeof(__nv_bfloat16), e->stream);
                    }
                    break;
                }
                const SparkStrataResolveResult rr = strata_pool.resolve_layer_batch(
                    L.strata_layer_idx,
                    strata_eids_tmp.data(),
                    full_local ? mc : 1u,
                    full_local ? top_k : static_cast<uint32_t>(strata_eids_tmp.size()),
                    e->stream);
                if (rr.status == -10 && mc > 1u) {
                    mc = std::max<uint32_t>(1u, mc >> 1u);
                    continue;
                }
                if (rr.status != 0 || rr.d_active_ptrs == nullptr) return false;

                const uint8_t* const* d_ptrs = rr.d_active_ptrs;
                if (any_remote) {
                    if (!ensure_strata_ep_ptrs(sub_mk)) return false;
                    const int32_t* h_st = strata_pool.host_slot_table();
                    const size_t lbase = static_cast<size_t>(L.strata_layer_idx) * strata_e_loc;
                    for (size_t i = 0u; i < sub_mk; ++i) {
                        const int32_t gid = h_strata_top_ids[static_cast<size_t>(m0) * top_k + i];
                        if (gid >= static_cast<int32_t>(ep_start) && gid < static_cast<int32_t>(ep_end)) {
                            const int32_t slot = h_st[lbase + (static_cast<uint32_t>(gid) - ep_start)];
                            h_strata_ptrs_ep[i] = strata_pool.slot_device_ptr(slot);
                        } else {
                            h_strata_ptrs_ep[i] = nullptr;
                        }
                    }
                    cudaMemcpyAsync(d_strata_ptrs_ep, h_strata_ptrs_ep, sub_mk * sizeof(const uint8_t*),
                                    cudaMemcpyHostToDevice, e->stream);
                    d_ptrs = d_strata_ptrs_ep;
                }

                const __nv_bfloat16* x_sub    = d_x_norm_bf16 + static_cast<size_t>(m0) * D;
                __nv_bfloat16*       y_sub    = d_branch_bf16 + static_cast<size_t>(m0) * D;
                const int32_t*       ids_sub  = moe_sc.d_top_ids + static_cast<size_t>(m0) * top_k;
                const float*         wts_sub  = moe_sc.d_top_w   + static_cast<size_t>(m0) * top_k;
                const dim3 gu_grid((L.strata_layout.I_loc + 3u) / 4u, mc, top_k);
                const dim3 dn_grid((D + 3u) / 4u, mc);

                if (L.strata_layout.codec == kDs41StrataCodecJangt) {
                    const int sub_routes = static_cast<int>(mc * top_k);
                    const bool gu_has_o  = (L.strata_layout.n_out_gu > 0u && L.d_strata_ocol_g != nullptr && L.strata_layout.off_gb != kDs41StrataNoOffset);
                    const bool gu_per_rt = (L.d_strata_cs_gu != nullptr) || gu_has_o;
                    const int  x_rot_r   = gu_per_rt ? sub_routes : static_cast<int>(mc);
                    const float g_b0     = -L.strata_jp_gu.mu0 * L.strata_jp_gu.inv_sd0;
                    const float g_b1     = -L.strata_jp_gu.mu1 * L.strata_jp_gu.inv_sd1;
                    if (D <= 1152u) {
                        ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(x_rot_r)), dim3(288u), 0u,
                            k_ds41_jangt_prep_x_h2<9, 1>,
                            x_sub, L.d_strata_su_gu, L.d_strata_cs_gu, L.d_strata_ocol_g, L.d_strata_ocol_u,
                            ids_sub, d_jmoe_x_h2, d_jmoe_x_sc, d_jmoe_x_bias,
                            static_cast<float*>(nullptr), static_cast<float*>(nullptr),
                            L.strata_jp_gu.inv_sd0, L.strata_jp_gu.inv_sd1, g_b0, g_b1,
                            static_cast<int>(D), x_rot_r, static_cast<int>(top_k), static_cast<int>(L.strata_layout.n_out_gu),
                            static_cast<int>(ep_start), static_cast<int>(ep_end), gu_per_rt, false);
                    } else if (D <= 2304u) {
                        ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(x_rot_r)), dim3(288u), 0u,
                            k_ds41_jangt_prep_x_h2<9, 2>,
                            x_sub, L.d_strata_su_gu, L.d_strata_cs_gu, L.d_strata_ocol_g, L.d_strata_ocol_u,
                            ids_sub, d_jmoe_x_h2, d_jmoe_x_sc, d_jmoe_x_bias,
                            static_cast<float*>(nullptr), static_cast<float*>(nullptr),
                            L.strata_jp_gu.inv_sd0, L.strata_jp_gu.inv_sd1, g_b0, g_b1,
                            static_cast<int>(D), x_rot_r, static_cast<int>(top_k), static_cast<int>(L.strata_layout.n_out_gu),
                            static_cast<int>(ep_start), static_cast<int>(ep_end), gu_per_rt, false);
                    } else {
                        ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(x_rot_r)), dim3(256u), 0u,
                            k_ds41_jangt_prep_x_h2<8, 5>,
                            x_sub, L.d_strata_su_gu, L.d_strata_cs_gu, L.d_strata_ocol_g, L.d_strata_ocol_u,
                            ids_sub, d_jmoe_x_h2, d_jmoe_x_sc, d_jmoe_x_bias,
                            static_cast<float*>(nullptr), static_cast<float*>(nullptr),
                            L.strata_jp_gu.inv_sd0, L.strata_jp_gu.inv_sd1, g_b0, g_b1,
                            static_cast<int>(D), x_rot_r, static_cast<int>(top_k), static_cast<int>(L.strata_layout.n_out_gu),
                            static_cast<int>(ep_start), static_cast<int>(ep_end), gu_per_rt, false);
                    }
                    auto launch_st_gu = [&](auto ho_tag) {
                        constexpr bool HO = decltype(ho_tag)::value;
                        switch (L.strata_layout.bits) {
                            case 2u: ds41_rt_pdl(e->stream, gu_grid, dim3(128u), 0u, k_ds41_strata_jangt_gu_swiglu< 8, 2,  4,  6,  590428815u, HO>,
                                L.strata_layout, d_ptrs, d_jmoe_x_h2, d_jmoe_x_sc, d_jmoe_x_bias, x_sub, ids_sub, L.d_strata_ocol_g, L.d_strata_ocol_u, d_jmoe_mid_bf16, mc, top_k, ep_start, kSwiGluClamp, gu_per_rt); break;
                            case 3u: ds41_rt_pdl(e->stream, gu_grid, dim3(128u), 0u, k_ds41_strata_jangt_gu_swiglu<12, 2,  6,  8, 2124823417u, HO>,
                                L.strata_layout, d_ptrs, d_jmoe_x_h2, d_jmoe_x_sc, d_jmoe_x_bias, x_sub, ids_sub, L.d_strata_ocol_g, L.d_strata_ocol_u, d_jmoe_mid_bf16, mc, top_k, ep_start, kSwiGluClamp, gu_per_rt); break;
                            case 4u: ds41_rt_pdl(e->stream, gu_grid, dim3(128u), 0u, k_ds41_strata_jangt_gu_swiglu<16, 4,  8, 12,  636231159u, HO>,
                                L.strata_layout, d_ptrs, d_jmoe_x_h2, d_jmoe_x_sc, d_jmoe_x_bias, x_sub, ids_sub, L.d_strata_ocol_g, L.d_strata_ocol_u, d_jmoe_mid_bf16, mc, top_k, ep_start, kSwiGluClamp, gu_per_rt); break;
                            case 5u: ds41_rt_pdl(e->stream, gu_grid, dim3(128u), 0u, k_ds41_strata_jangt_gu_swiglu<20, 4, 10, 14,  636231159u, HO>,
                                L.strata_layout, d_ptrs, d_jmoe_x_h2, d_jmoe_x_sc, d_jmoe_x_bias, x_sub, ids_sub, L.d_strata_ocol_g, L.d_strata_ocol_u, d_jmoe_mid_bf16, mc, top_k, ep_start, kSwiGluClamp, gu_per_rt); break;
                            default: ds41_rt_pdl(e->stream, gu_grid, dim3(128u), 0u, k_ds41_strata_jangt_gu_swiglu<24, 6, 12, 18,  668265263u, HO>,
                                L.strata_layout, d_ptrs, d_jmoe_x_h2, d_jmoe_x_sc, d_jmoe_x_bias, x_sub, ids_sub, L.d_strata_ocol_g, L.d_strata_ocol_u, d_jmoe_mid_bf16, mc, top_k, ep_start, kSwiGluClamp, gu_per_rt); break;
                        }
                    };
                    if (gu_has_o) launch_st_gu(std::true_type{});
                    else          launch_st_gu(std::false_type{});

                    if (L.strata_layout.down_codec == kDs41StrataCodecJangt) {
                        const bool dn_has_o = (L.strata_layout.n_out_dn > 0u && L.d_strata_ocol_d != nullptr && L.strata_layout.off_db != kDs41StrataNoOffset);
                        const float d_b0 = -L.strata_jp_dn.mu0 * L.strata_jp_dn.inv_sd0;
                        const float d_b1 = -L.strata_jp_dn.mu1 * L.strata_jp_dn.inv_sd1;
                        if (L.strata_layout.I_loc <= 1152u) {
                            ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(sub_routes)), dim3(288u), 0u,
                                k_ds41_jangt_prep_x_h2<9, 1>,
                                d_jmoe_mid_bf16, L.d_strata_su_dn, L.d_strata_cs_dn, L.d_strata_ocol_d, static_cast<const int32_t*>(nullptr),
                                ids_sub, d_jmoe_mid_h2, d_jmoe_mid_sc, d_jmoe_mid_bias,
                                static_cast<float*>(nullptr), static_cast<float*>(nullptr),
                                L.strata_jp_dn.inv_sd0, L.strata_jp_dn.inv_sd1, d_b0, d_b1,
                                static_cast<int>(L.strata_layout.I_loc), sub_routes, static_cast<int>(top_k), static_cast<int>(L.strata_layout.n_out_dn),
                                static_cast<int>(ep_start), static_cast<int>(ep_end), true, true);
                        } else {
                            ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(sub_routes)), dim3(288u), 0u,
                                k_ds41_jangt_prep_x_h2<9, 2>,
                                d_jmoe_mid_bf16, L.d_strata_su_dn, L.d_strata_cs_dn, L.d_strata_ocol_d, static_cast<const int32_t*>(nullptr),
                                ids_sub, d_jmoe_mid_h2, d_jmoe_mid_sc, d_jmoe_mid_bias,
                                static_cast<float*>(nullptr), static_cast<float*>(nullptr),
                                L.strata_jp_dn.inv_sd0, L.strata_jp_dn.inv_sd1, d_b0, d_b1,
                                static_cast<int>(L.strata_layout.I_loc), sub_routes, static_cast<int>(top_k), static_cast<int>(L.strata_layout.n_out_dn),
                                static_cast<int>(ep_start), static_cast<int>(ep_end), true, true);
                        }
                        auto launch_st_dn = [&](auto ho_tag) {
                            constexpr bool HO = decltype(ho_tag)::value;
                            switch (L.strata_layout.down_bits) {
                                case 2u: ds41_rt_pdl(e->stream, dn_grid, dim3(128u), 0u, k_ds41_strata_jangt_down_combine< 8, 2,  4,  6,  590428815u, HO>,
                                    L.strata_layout, d_ptrs, wts_sub, ids_sub, d_jmoe_mid_h2, d_jmoe_mid_sc, d_jmoe_mid_bias, d_jmoe_mid_bf16, L.d_strata_ocol_d, y_sub, mc, top_k, ep_start, L.has_shared_expert); break;
                                case 3u: ds41_rt_pdl(e->stream, dn_grid, dim3(128u), 0u, k_ds41_strata_jangt_down_combine<12, 2,  6,  8, 2124823417u, HO>,
                                    L.strata_layout, d_ptrs, wts_sub, ids_sub, d_jmoe_mid_h2, d_jmoe_mid_sc, d_jmoe_mid_bias, d_jmoe_mid_bf16, L.d_strata_ocol_d, y_sub, mc, top_k, ep_start, L.has_shared_expert); break;
                                case 4u: ds41_rt_pdl(e->stream, dn_grid, dim3(128u), 0u, k_ds41_strata_jangt_down_combine<16, 4,  8, 12,  636231159u, HO>,
                                    L.strata_layout, d_ptrs, wts_sub, ids_sub, d_jmoe_mid_h2, d_jmoe_mid_sc, d_jmoe_mid_bias, d_jmoe_mid_bf16, L.d_strata_ocol_d, y_sub, mc, top_k, ep_start, L.has_shared_expert); break;
                                case 5u: ds41_rt_pdl(e->stream, dn_grid, dim3(128u), 0u, k_ds41_strata_jangt_down_combine<20, 4, 10, 14,  636231159u, HO>,
                                    L.strata_layout, d_ptrs, wts_sub, ids_sub, d_jmoe_mid_h2, d_jmoe_mid_sc, d_jmoe_mid_bias, d_jmoe_mid_bf16, L.d_strata_ocol_d, y_sub, mc, top_k, ep_start, L.has_shared_expert); break;
                                default: ds41_rt_pdl(e->stream, dn_grid, dim3(128u), 0u, k_ds41_strata_jangt_down_combine<24, 6, 12, 18,  668265263u, HO>,
                                    L.strata_layout, d_ptrs, wts_sub, ids_sub, d_jmoe_mid_h2, d_jmoe_mid_sc, d_jmoe_mid_bias, d_jmoe_mid_bf16, L.d_strata_ocol_d, y_sub, mc, top_k, ep_start, L.has_shared_expert); break;
                            }
                        };
                        if (dn_has_o) launch_st_dn(std::true_type{});
                        else          launch_st_dn(std::false_type{});
                    } else {
                        if (L.strata_layout.I_loc <= 1152u) {
                            ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(sub_routes)), dim3(288u), 0u,
                                k_ds41_jangh_prep_x_h2<4>,
                                d_jmoe_mid_bf16, ids_sub, d_jmoe_mid_h2, d_jmoe_mid_sc,
                                static_cast<int>(L.strata_layout.I_loc), sub_routes, static_cast<int>(ep_start), static_cast<int>(ep_end));
                        } else {
                            ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(sub_routes)), dim3(288u), 0u,
                                k_ds41_jangh_prep_x_h2<8>,
                                d_jmoe_mid_bf16, ids_sub, d_jmoe_mid_h2, d_jmoe_mid_sc,
                                static_cast<int>(L.strata_layout.I_loc), sub_routes, static_cast<int>(ep_start), static_cast<int>(ep_end));
                        }
                        if (L.strata_layout.down_bits == 2u) {
                            ds41_rt_pdl(e->stream, dn_grid, dim3(128u), 0u, k_ds41_strata_jangh_down_combine<2>,
                                L.strata_layout, d_ptrs, wts_sub, d_jmoe_mid_h2, d_jmoe_mid_sc, y_sub, mc, top_k, L.has_shared_expert);
                        } else if (L.strata_layout.down_bits == 3u) {
                            ds41_rt_pdl(e->stream, dn_grid, dim3(128u), 0u, k_ds41_strata_jangh_down_combine<3>,
                                L.strata_layout, d_ptrs, wts_sub, d_jmoe_mid_h2, d_jmoe_mid_sc, y_sub, mc, top_k, L.has_shared_expert);
                        } else {
                            ds41_rt_pdl(e->stream, dn_grid, dim3(128u), 0u, k_ds41_strata_jangh_down_combine<4>,
                                L.strata_layout, d_ptrs, wts_sub, d_jmoe_mid_h2, d_jmoe_mid_sc, y_sub, mc, top_k, L.has_shared_expert);
                        }
                    }
                    e->cur_launches += 4u;
                } else {
                    ds41_rt_pdl(e->stream, gu_grid, dim3(128u), 0u, k_ds41_strata_moe_gu_swiglu,
                        L.strata_layout, d_ptrs, x_sub, d_jmoe_mid_bf16, mc, top_k, kSwiGluClamp);
                    ds41_rt_pdl(e->stream, dn_grid, dim3(128u), 0u, k_ds41_strata_moe_down_combine,
                        L.strata_layout, d_ptrs, wts_sub, d_jmoe_mid_bf16, y_sub, mc, top_k, L.has_shared_expert);
                    e->cur_launches += 2u;
                }
                break;
            }
            m0 += mc;
        }
        return true;
    }

    void free_runtime_scratch() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_h4); cf(d_pre_a); cf(d_pre_b); cf(d_post); cf(d_comb);
        cf(d_mhc_part_dot); cf(d_mhc_part_sq); cf(d_mhc_done_cnt); cf(d_rh_h4); cf(d_mhc_dots_f32);
        cf(d_x_norm_bf16); cf(d_x_norm_f32);
        cf(d_x_fp8); cf(d_x_sc_lin); cf(d_x_sc_swz);
        cf(d_qlora_fp8); cf(d_qlora_sc); cf(d_q_lora_bf16);
        cf(d_sk_a); cf(d_sk_b); cf(d_sk_woa);
        cf(d_branch_f32); cf(d_branch_bf16); cf(d_tmp_d_f32);
        cf(d_q_lora_f32); cf(d_q_f32); cf(d_q_bf16);
        cf(d_kv_f32); cf(d_kv_bf16); cf(d_ckv_bf16); cf(d_cgate_bf16);
        cf(d_iq_bf16); cf(d_iw_f32); cf(d_iw_bf16); cf(d_topk_idx);
        cf(d_attn_out_bf16); cf(d_o_mid_bf16); cf(d_o_mid_f32);
        cf(d_sh_gate_bf16); cf(d_sh_up_bf16);
        cf(d_sh_gate_f32); cf(d_sh_up_f32); cf(d_sh_act_f32);
        cf(d_l20_cand_blocks); cf(d_l20_cand_counts);
        cf(d_wo_a_grp_x_f32); cf(d_wo_a_grp_y_f32);
        cf(d_eng_rows[0]); cf(d_eng_rows[1]); cf(d_eng_packed);
        cf(d_eng_fp8_raw); cf(d_eng_scales_raw);
        cf(d_eng_in_bf16); cf(d_eng_in_f32); cf(d_eng_kv_f32); cf(d_eng_kv_bf16);
        cf(d_int4_ckv_stage_f32); cf(d_int4_slot_ids);
        cf(d_int4_q_f32); cf(d_int4_o_f32);
        cf(d_int4_split_o); cf(d_int4_split_m); cf(d_int4_split_l);
        cf(d_is_img);
        cf(d_split_o); cf(d_split_m); cf(d_split_l);
        cf(d_jmoe_grp_exp); cf(d_jmoe_grp_cnt); cf(d_jmoe_grp_slots);
        cf(d_jmoe_num_grps); cf(d_jmoe_tile_ctr);
        cf(d_jmoe_x_h2); cf(d_jmoe_x_sc); cf(d_jmoe_x_bias);
        cf(d_jmoe_xout_g); cf(d_jmoe_xout_u); cf(d_jmoe_xout_dn);
        cf(d_jmoe_mid_h2); cf(d_jmoe_mid_sc); cf(d_jmoe_mid_bias);
        cf(d_jmoe_m16_x_fp8); cf(d_jmoe_m16_x_sc); cf(d_jmoe_m16_mid_fp8); cf(d_jmoe_m16_mid_sc);
        cf(d_jmoe_mid_bf16); cf(d_jmoe_down_slot_bf16);
        cf(d_jmoe_exp_offs); cf(d_jmoe_sorted_slots); cf(d_jmoe_inv_sorted_pos);
        cf(d_jmoe_tile_meta); cf(d_jmoe_num_tiles);
        cf(d_jmoe_pf_x_fp8); cf(d_jmoe_pf_x_sc); cf(d_jmoe_pf_x_sc_u8); cf(d_jmoe_pf_x_gsc);
        cf(d_jmoe_pf_mid_fp8); cf(d_jmoe_pf_mid_sc); cf(d_jmoe_pf_mid_sc_u8); cf(d_jmoe_pf_mid_gsc);
        if (h_strata_top_ids) { cudaFreeHost(h_strata_top_ids); h_strata_top_ids = nullptr; h_strata_top_cap = 0u; }
        if (h_strata_ptrs_ep) { cudaFreeHost(h_strata_ptrs_ep); h_strata_ptrs_ep = nullptr; }
        if (d_strata_ptrs_ep) { cudaFree(d_strata_ptrs_ep);     d_strata_ptrs_ep = nullptr; }
        strata_ep_ptrs_cap = 0u;
        exl3_pf_sc.free_gpu();
        /* NOTE: `d_exl3_rot_x`/`d_exl3_rot_y` are preserved across `ensure_scratch()` so
         * load-time `reserve_exl3_graph_scratch()` stays valid for first-step CUDA graph capture;
         * they are freed in `free_gpu()` (and grow safely via `ensure_exl3_rot_scratch()`). */
        cf(d_exl3_grp_x); cf(d_exl3_grp_g); cf(d_exl3_grp_u); cf(d_exl3_grp_act); cf(d_exl3_grp_dn);
        exl3_grp_m_cap = 0u;
        cf(d_wide_csr_offsets); cf(d_wide_csr_rows); cf(d_wide_csr_slots); cf(d_wide_csr_weights);
        wide_csr_e_cap = wide_csr_mk_cap = 0u;
        wide_csr_ws.destroy();
        h_wide_csr_offsets.clear();
        scratch_m_cap = l20_cand_m_cap = wo_a_grp_m_cap = eng_m_cap = is_img_m_cap = splitk_m_cap = 0;
        int4_mla_m_cap = 0;
        int4_mla_sdpa_alloc = false;
        jmoe_m_cap = jmoe_pf_m_cap = 0;
    }

    /* ========================================================================
     * Engram Loader & 4-Worker 512B STATX_DIOALIGN Async io_uring Pool (L=1, 14)
     * Supports:
     *   1. cyberseek-1214-pack-tp4 (`engram_manifest.json` + `engram_L{1,14}_rank{r}.bin` + `DS41EGH1`)
     *   2. JANGHT1.4 / JANGHT3.0 `engram/` (`engram_aux.safetensors` + `model-0004{7,8}-of-00048.safetensors`)
     *   3. Legacy raw 512B BF16 `engram_L{1,14}.bin`
     * ======================================================================== */
    void close_engram() {
        /* Strictly ordered teardown: stop workers first, then NVMe keepalive, then destroy caches & close FDs! */
        engram_pool.destroy();
        engram_keepalive.stop();
        for (int i = 0; i < 2; ++i) {
            if (ev_eng_h2d_done[i])  { cudaEventDestroy(ev_eng_h2d_done[i]); ev_eng_h2d_done[i]  = nullptr; }
            if (h_eng_packed_pin[i]) { cudaFreeHost(h_eng_packed_pin[i]);    h_eng_packed_pin[i] = nullptr; }
            if (h_eng_bf16_pin[i])   { cudaFreeHost(h_eng_bf16_pin[i]);      h_eng_bf16_pin[i]   = nullptr; }
            if (h_eng_fp8_pin[i])    { cudaFreeHost(h_eng_fp8_pin[i]);       h_eng_fp8_pin[i]    = nullptr; }
            if (h_eng_scales_pin[i]) { cudaFreeHost(h_eng_scales_pin[i]);    h_eng_scales_pin[i] = nullptr; }
            if (h_eng_rows_pin[i])   { cudaFreeHost(h_eng_rows_pin[i]);      h_eng_rows_pin[i]   = nullptr; }
            eng_h2d_pending[i] = false;
        }
        eng_pin_m_cap = 0;
        for (int i = 0; i < bloodengine::spark::ds41::kNumEngramLayers; ++i) {
            auto& el = engram_layers[i];
            el.fp8_cache.destroy();
            if (el.d_k_w_bf16)   { if (!in_pack_slab(el.d_k_w_bf16))   cudaFree(el.d_k_w_bf16);   el.d_k_w_bf16   = nullptr; }
            if (el.d_q_w_bf16)   { if (!in_pack_slab(el.d_q_w_bf16))   cudaFree(el.d_q_w_bf16);   el.d_q_w_bf16   = nullptr; }
            if (el.d_wkv_sc_swz) { if (!in_pack_slab(el.d_wkv_sc_swz)) cudaFree(el.d_wkv_sc_swz); el.d_wkv_sc_swz = nullptr; }
            el.w4_wkv = {};
            if (el.d_table_vram) { if (!in_pack_slab(el.d_table_vram)) cudaFree(el.d_table_vram); el.d_table_vram = nullptr; }
            if (in_pack_slab(el.wkv.d_w)) el.wkv.d_w = nullptr;
            if (in_pack_slab(el.wkv.d_s)) el.wkv.d_s = nullptr;
            if (in_pack_slab(el.wkv.d_b)) el.wkv.d_b = nullptr;
            el.wkv.free_gpu();
            for (auto& ps : el.packed_shards) {
                if (ps.fd >= 0) { ::close(ps.fd); ps.fd = -1; }
            }
            el.packed_shards.clear();
            el.packed_descs.clear();
            if (el.w_fd >= 0) { ::close(el.w_fd); el.w_fd = -1; }
            if (el.s_fd >= 0) { ::close(el.s_fd); el.s_fd = -1; }
            if (el.fd   >= 0) { ::close(el.fd);   el.fd   = -1; }
            el.fmt            = ENGRAM_FMT_NONE;
            el.need_allreduce = false;
            el.w_dio = el.s_dio = el.direct_io = false;
            el.w_dio_align = el.s_dio_align = el.dio_align = 4096u;
            el.w_data_off = el.s_data_off = el.file_bytes = el.total_rows = 0;
        }
        engram_token_map.clear();
        engram_active    = false;
        engram_vram_mode = false;
        engram_fused_fp8 = false;
    }

    void try_load_engram(
        be_engine* e, const TensorStore& ts, const std::string& pfx,
        const std::string& mpath, uint64_t& tot_bytes)
    {
        using namespace bloodengine::spark::ds41;
        using namespace bloodengine::spark::ds41_rt;

        close_engram();
        const char* env_mode = std::getenv("BE_ENGRAM_MODE");
        if (env_mode && (strcmp(env_mode, "off") == 0 || strcmp(env_mode, "0") == 0 ||
                         strcmp(env_mode, "false") == 0 || strcmp(env_mode, "none") == 0)) {
            if (tp_rank == 0u) {
                fprintf(stderr, "[ds41] Engram disabled via --engram off; continuing without Engram.\n");
            }
            return;
        }
        engram_vram_mode = (env_mode && strcmp(env_mode, "vram") == 0);

        /* Candidate directories: opts.engram_dir, <mpath>/engram, <mpath>, <mpath>/../engram, <mpath>/../cyberseek-1214-pack-tp4 */
        std::vector<std::string> dirs;
        auto push_dir = [&](const std::string& d) {
            if (d.empty()) return;
            std::string clean = trim_trailing_slash(d);
            if (!is_directory(clean)) return;
            for (const auto& prev : dirs) if (prev == clean) return;
            dirs.push_back(clean);
        };
        if (e->opts.engram_dir && e->opts.engram_dir[0]) push_dir(e->opts.engram_dir);
        const std::string m_clean = trim_trailing_slash(mpath);
        const std::string m_par   = parent_dir(m_clean);
        push_dir(m_clean + "/engram");
        push_dir(m_clean);
        push_dir(m_par + "/engram");
        push_dir(m_par + "/cyberseek-1214-pack-tp4");

        struct CandidatePlan {
            EngramFormat fmt = ENGRAM_FMT_NONE;
            std::string  dir;
            bool         has_aux_st   = false;
            bool         has_meta_bin = false;
            std::string  meta_bin_path;
            uint64_t     total_rows[2]{0, 0};
            /* Format 1 (packed4k): */
            uint32_t page_bytes    = 4096u;
            uint32_t row_bytes     = 264u;
            uint32_t rows_per_page = 15u;
            bool     need_ar       = false;
            struct ShardSpec { std::string path; uint64_t srow, erow, fbytes; };
            std::vector<ShardSpec> packed_specs[2];
            /* Format 2 (safetensors FP8): */
            std::string st_w_file[2], st_s_file[2];
            uint64_t    st_w_off[2]{0, 0}, st_s_off[2]{0, 0};
            /* Format 3 (raw BF16): */
            std::string raw_paths[2];
            uint64_t    raw_bytes[2]{0, 0};
        };

        CandidatePlan plan{};
        TensorStore aux_ts;
        aux_ts.use_dio = false;
        constexpr uint64_t kRawRowBytes = static_cast<uint64_t>(kEngramHeadDim) * sizeof(__nv_bfloat16);

        for (const auto& d : dirs) {
            const std::string aux_fp  = d + "/engram_aux.safetensors";
            const std::string meta_fp = d + "/engram_hash_meta_1214.bin";
            const bool aux_ok  = is_regular_file(aux_fp);
            const bool meta_ok = is_regular_file(meta_fp);
            if (!aux_ok && !meta_ok) continue;

            /* 1. Try Format 1: cyberseek-1214-pack-tp4 (`engram_manifest.json` + `engram_L{1,14}_rank{r}.bin`) */
            {
                std::string mtxt;
                JVal mj;
                if (read_file_text(d + "/engram_manifest.json", mtxt) && parse_json(mtxt, mj) &&
                    mj.get_str("format") == "ds41-engram-packed4k-v1")
                {
                    const uint32_t m_ws   = static_cast<uint32_t>(mj.get_i64("world_size", 0));
                    const uint32_t pbytes = static_cast<uint32_t>(mj.get_i64("page_bytes", 4096));
                    const uint32_t rbytes = static_cast<uint32_t>(mj.get_i64("row_bytes", 264));
                    const uint32_t rpp    = static_cast<uint32_t>(mj.get_i64("rows_per_page", 15));
                    const JVal* layers_j  = mj.get("layers");
                    if (m_ws >= 1u && (m_ws % tp_ws) == 0u && pbytes == 4096u && rbytes == 264u && rpp > 0u &&
                        layers_j && layers_j->kind == JVal::JObj)
                    {
                        const uint32_t per_rank = m_ws / tp_ws;
                        const uint32_t r_begin  = tp_rank * per_rank;
                        const uint32_t r_end    = r_begin + per_rank;
                        CandidatePlan cand{};
                        cand.fmt           = ENGRAM_FMT_PACKED4K_SHARD;
                        cand.dir           = d;
                        cand.has_aux_st    = aux_ok;
                        cand.has_meta_bin  = meta_ok;
                        cand.meta_bin_path = meta_fp;
                        cand.page_bytes    = pbytes;
                        cand.row_bytes     = rbytes;
                        cand.rows_per_page = rpp;
                        cand.need_ar       = (tp_ws > 1u);
                        bool ok_all = true;
                        for (int i = 0; i < 2; ++i) {
                            const std::string lid = std::to_string(kEngramLayers[i]);
                            const JVal* lj = layers_j->get(lid);
                            const JVal* rj = lj ? lj->get("ranks") : nullptr;
                            if (!lj || !rj || rj->kind != JVal::JArr) { ok_all = false; break; }
                            cand.total_rows[i] = static_cast<uint64_t>(lj->get_i64("total_rows", 0));
                            if (cand.total_rows[i] == 0ULL) { ok_all = false; break; }
                            for (uint32_t rr = r_begin; rr < r_end; ++rr) {
                                bool found_r = false;
                                for (const auto& entry : rj->arr) {
                                    if (static_cast<uint32_t>(entry.get_i64("rank", -1)) == rr) {
                                        const std::string fn = entry.get_str("filename");
                                        const std::string full = d + "/" + fn;
                                        uint64_t fsz = 0;
                                        if (!fn.empty() && is_regular_file(full, &fsz) && fsz >= 4096ULL) {
                                            cand.packed_specs[i].push_back({
                                                full,
                                                static_cast<uint64_t>(entry.get_i64("start_row", 0)),
                                                static_cast<uint64_t>(entry.get_i64("end_row", 0)),
                                                fsz
                                            });
                                            found_r = true;
                                        }
                                        break;
                                    }
                                }
                                if (!found_r) { ok_all = false; break; }
                            }
                            if (!ok_all) break;
                        }
                        if (ok_all) { plan = std::move(cand); break; }
                    }
                }
            }

            /* 2. Try Format 2: Safetensors FP8+UE8M0 (`model-0004{7,8}-of-00048.safetensors` or any *.safetensors in d) */
            {
                std::set<std::string> st_files;
                if (DIR* dp = ::opendir(d.c_str())) {
                    while (struct dirent* de = ::readdir(dp)) {
                        const std::string fn(de->d_name);
                        if (fn.size() > 12u && fn.compare(fn.size() - 12u, 12u, ".safetensors") == 0 &&
                            fn != "engram_aux.safetensors") {
                            st_files.insert(fn);
                        }
                    }
                    ::closedir(dp);
                }
                if (!st_files.empty()) {
                    TensorStore eng_ts;
                    eng_ts.use_dio = false;
                    if (eng_ts.index_safetensors_files(d, st_files, nullptr)) {
                        CandidatePlan cand{};
                        cand.fmt           = ENGRAM_FMT_SAFETENSORS_FP8;
                        cand.dir           = d;
                        cand.has_aux_st    = aux_ok;
                        cand.has_meta_bin  = meta_ok;
                        cand.meta_bin_path = meta_fp;
                        cand.need_ar       = false;
                        bool ok_st = true;
                        for (int i = 0; i < 2; ++i) {
                            const std::string lid = std::to_string(kEngramLayers[i]);
                            const TensorEntry* tw = eng_ts.get("layers." + lid + ".engram.embed.weight");
                            const TensorEntry* ts_sc = eng_ts.get("layers." + lid + ".engram.embed.scale");
                            if (!tw)    tw    = eng_ts.get(pfx + "layers." + lid + ".engram.embed.weight");
                            if (!ts_sc) ts_sc = eng_ts.get(pfx + "layers." + lid + ".engram.embed.scale");
                            if (!tw || !ts_sc || tw->shape.size() != 2u || ts_sc->shape.size() != 2u ||
                                tw->shape[1] != kEngramHeadDim || ts_sc->shape[1] != 8u ||
                                tw->shape[0] != ts_sc->shape[0] || tw->shape[0] == 0ULL) {
                                ok_st = false;
                                break;
                            }
                            cand.total_rows[i] = tw->shape[0];
                            cand.st_w_file[i]  = tw->file;
                            cand.st_w_off[i]   = tw->data_off;
                            cand.st_s_file[i]  = ts_sc->file;
                            cand.st_s_off[i]   = ts_sc->data_off;
                        }
                        if (ok_st) { plan = std::move(cand); break; }
                    }
                }
            }

            /* 3. Try Format 3: Legacy raw 512B BF16 `engram_L{1,14}.bin` */
            {
                CandidatePlan cand{};
                cand.fmt           = ENGRAM_FMT_RAW_BF16;
                cand.dir           = d;
                cand.has_aux_st    = aux_ok;
                cand.has_meta_bin  = meta_ok;
                cand.meta_bin_path = meta_fp;
                bool ok_raw = true;
                for (int i = 0; i < 2; ++i) {
                    const std::string lid = std::to_string(kEngramLayers[i]);
                    bool found = false;
                    for (const std::string& fn : {
                            "engram_L" + lid + ".bin", "engram_l" + lid + ".bin",
                            "engram_layer" + lid + ".bin", "engram_layer_" + lid + ".bin",
                            "engram_" + lid + ".bin", "engram_table_L" + lid + ".bin",
                            "engram_table_" + lid + ".bin"}) {
                        uint64_t sz = 0;
                        const std::string full = d + "/" + fn;
                        if (is_regular_file(full, &sz) && sz >= kRawRowBytes) {
                            cand.raw_paths[i]  = full;
                            cand.raw_bytes[i]  = sz;
                            cand.total_rows[i] = sz / kRawRowBytes;
                            found = true;
                            break;
                        }
                    }
                    if (!found) { ok_raw = false; break; }
                }
                if (ok_raw) { plan = std::move(cand); break; }
            }
        }

        if (plan.fmt == ENGRAM_FMT_NONE) {
            if (tp_rank == 0u) {
                fprintf(stderr, "[ds41] Engram tables/metadata not found (checked packed4k, safetensors FP8, and raw BF16 in opts.engram_dir, <mpath>/engram, <mpath>/../engram, <mpath>/../cyberseek-1214-pack-tp4); skipping Engram.\n");
            }
            return;
        }

        bool parsed_meta = false;
        int64_t mults[2][4]{};
        int64_t primes[2][kEngramRowsPerTok]{};
        int64_t offsets[2][kEngramRowsPerTok]{};

        if (plan.has_aux_st && aux_ts.index_safetensors_files(plan.dir, {"engram_aux.safetensors"}, nullptr)) {
            parsed_meta = parse_engram_meta_from_safetensors(
                aux_ts, vocab_size, plan.total_rows, engram_token_map, engram_pad_id, mults, primes, offsets);
        }
        if (!parsed_meta && plan.has_meta_bin) {
            parsed_meta = parse_engram_hash_meta_bin(
                plan.meta_bin_path, vocab_size, plan.total_rows, engram_token_map, engram_pad_id, mults, primes, offsets);
        }
        if (!parsed_meta) {
            if (tp_rank == 0u) {
                fprintf(stderr, "[ds41] Engram metadata in %s could not be validated against rows (%llu, %llu); skipping Engram.\n",
                        plan.dir.c_str(),
                        static_cast<unsigned long long>(plan.total_rows[0]),
                        static_cast<unsigned long long>(plan.total_rows[1]));
            }
            close_engram();
            return;
        }

        /* Initialize 4-worker parallel 512B STATX_DIOALIGN async io_uring pool */
        if (!engram_pool.init()) {
            close_engram();
            return;
        }

        /* Load per-layer Engram projection weights (k_weight [4,D], q_weight [4,D], wkv [5*D, 6144]) & open shards */
        const uint32_t kv_out_dim = 5u * hidden_size;
        const bool want_dio = (e->opts.use_direct_io != 0u);
        for (int i = 0; i < 2; ++i) {
            auto& el = engram_layers[i];
            el.layer_id       = kEngramLayers[i];
            el.fmt            = plan.fmt;
            el.total_rows     = plan.total_rows[i];
            el.page_bytes     = plan.page_bytes;
            el.row_bytes      = plan.row_bytes;
            el.rows_per_page  = plan.rows_per_page;
            el.need_allreduce = plan.need_ar;
            memcpy(el.mults,   mults[i],   sizeof(el.mults));
            memcpy(el.primes,  primes[i],  sizeof(el.primes));
            memcpy(el.offsets, offsets[i], sizeof(el.offsets));

            const std::string lid = std::to_string(el.layer_id);
            const std::string ep  = pfx + "layers." + lid + ".engram";
            const std::vector<std::string> k_names = {
                ep + ".k_weight", ep + ".k_weight.weight", "layers." + lid + ".engram.k_weight"
            };
            const std::vector<std::string> q_names = {
                ep + ".q_weight", ep + ".q_weight.weight", "layers." + lid + ".engram.q_weight"
            };
            const std::vector<std::string> wkv_names = {
                ep + ".wkv", "layers." + lid + ".engram.wkv"
            };

            const bool ok_k = load_vec_bf16_any(ts, k_names, &el.d_k_w_bf16, &tot_bytes) ||
                              (plan.has_aux_st && load_vec_bf16_any(aux_ts, k_names, &el.d_k_w_bf16, &tot_bytes));
            const bool ok_q = load_vec_bf16_any(ts, q_names, &el.d_q_w_bf16, &tot_bytes) ||
                              (plan.has_aux_st && load_vec_bf16_any(aux_ts, q_names, &el.d_q_w_bf16, &tot_bytes));
            const bool ok_w = load_matrix_any(ts, wkv_names, kv_out_dim, kEngramInDim, 0u, 0u, 1u,
                                              e->opts.weight_mode, el.wkv, tot_bytes, true) ||
                              (plan.has_aux_st && load_matrix_any(aux_ts, wkv_names, kv_out_dim, kEngramInDim, 0u, 0u, 1u,
                                                                  e->opts.weight_mode, el.wkv, tot_bytes, true));
            if (!ok_k || !ok_q || !ok_w) {
                if (tp_rank == 0u) {
                    fprintf(stderr, "[ds41] Missing Engram projection weights for L%d; skipping Engram.\n", el.layer_id);
                }
                close_engram();
                return;
            }
            precompute_affine_sw(e, el.wkv);
            (void)ds41_swizzle_mxfp8_scales(el.wkv, &el.d_wkv_sc_swz, tot_bytes, e->stream);

            if (el.fmt == ENGRAM_FMT_PACKED4K_SHARD) {
                el.packed_descs.clear();
                for (const auto& sp : plan.packed_specs[i]) {
                    EngramPackedShard ps{};
                    ps.fd         = open_engram_shard_fd(sp.path, want_dio, ps.direct_io);
                    ps.dio_align  = ps.direct_io ? ds41_probe_dio_align(ps.fd) : 4096u;
                    ps.start_row  = sp.srow;
                    ps.end_row    = sp.erow;
                    ps.file_bytes = sp.fbytes;
                    if (ps.fd < 0) {
                        if (tp_rank == 0u) fprintf(stderr, "[ds41] Cannot open Engram shard %s\n", sp.path.c_str());
                        close_engram();
                        return;
                    }
                    el.packed_shards.push_back(ps);
                    el.packed_descs.push_back(Ds41EngramShardDesc{ps.fd, ps.start_row, ps.end_row, ps.dio_align});
                }
            } else if (el.fmt == ENGRAM_FMT_SAFETENSORS_FP8) {
                el.w_data_off = plan.st_w_off[i];
                el.s_data_off = plan.st_s_off[i];
                el.w_fd = open_engram_shard_fd(plan.st_w_file[i], want_dio, el.w_dio);
                el.w_dio_align = el.w_dio ? ds41_probe_dio_align(el.w_fd) : 4096u;
                if (plan.st_s_file[i] == plan.st_w_file[i]) {
                    el.s_fd        = -1; /* shares el.w_fd */
                    el.s_dio       = el.w_dio;
                    el.s_dio_align = el.w_dio_align;
                } else {
                    el.s_fd        = open_engram_shard_fd(plan.st_s_file[i], want_dio, el.s_dio);
                    el.s_dio_align = el.s_dio ? ds41_probe_dio_align(el.s_fd) : 4096u;
                }
                if (el.w_fd < 0 || (plan.st_s_file[i] != plan.st_w_file[i] && el.s_fd < 0)) {
                    if (tp_rank == 0u) fprintf(stderr, "[ds41] Cannot open Engram safetensors shard %s\n", plan.st_w_file[i].c_str());
                    close_engram();
                    return;
                }
            } else {
                el.file_bytes = plan.raw_bytes[i];
                el.fd = open_engram_shard_fd(plan.raw_paths[i], want_dio, el.direct_io);
                el.dio_align = el.direct_io ? ds41_probe_dio_align(el.fd) : 4096u;
                if (el.fd < 0) {
                    if (tp_rank == 0u) fprintf(stderr, "[ds41] Cannot open Engram shard %s\n", plan.raw_paths[i].c_str());
                    close_engram();
                    return;
                }
                if (engram_vram_mode) {
                    __nv_bfloat16* d_tab = nullptr;
                    if (cudaMalloc(&d_tab, el.file_bytes) == cudaSuccess && d_tab != nullptr) {
                        const size_t chunk = 16ULL * 1024ULL * 1024ULL;
                        void* stg = nullptr;
                        bool ok_rd = (posix_memalign(&stg, 4096u, chunk) == 0 && stg != nullptr);
                        uint64_t off = 0;
                        while (ok_rd && off < el.file_bytes) {
                            const uint64_t rem = el.file_bytes - off;
                            const size_t want_io = static_cast<size_t>(rem < chunk ? ((rem + 4095ULL) & ~4095ULL) : chunk);
                            const size_t copy_b  = static_cast<size_t>(rem < chunk ? rem : chunk);
                            const ssize_t got = ::pread(el.fd, stg, want_io, static_cast<off_t>(off));
                            if (got < static_cast<ssize_t>(copy_b)) { ok_rd = false; break; }
                            cudaMemcpy(reinterpret_cast<uint8_t*>(d_tab) + off, stg, copy_b, cudaMemcpyHostToDevice);
                            off += copy_b;
                        }
                        if (stg) free(stg);
                        if (ok_rd) { el.d_table_vram = d_tab; tot_bytes += el.file_bytes; }
                        else cudaFree(d_tab);
                    }
                }
            }
        }

        engram_active = true;

        /* Wave 15C: Bounded packed FP8 LRU cache per SSD Engram layer (default 2048 MiB/layer = 4096 MiB total;
         * BE_ENGRAM_FP8_CACHE_MB=0 disables for A/B comparison) + NVMe ASPM/L1.2 keepalive worker. */
        const bool is_vram_res = engram_is_vram_resident();
        size_t cache_mb_per_layer = 2048u;
        if (const char* mb_s = std::getenv("BE_ENGRAM_FP8_CACHE_MB")) {
            char* endp = nullptr;
            const long long parsed = std::strtoll(mb_s, &endp, 10);
            if (endp != mb_s && parsed >= 0) {
                cache_mb_per_layer = static_cast<size_t>(parsed);
            }
        }
        const bool prefault_cache = ds41_parse_bool_env("BE_ENGRAM_FP8_CACHE_PREFAULT", false);
        const bool want_keepalive = ds41_parse_bool_env("BE_ENGRAM_NVME_KEEPALIVE", true);

        const bool any_dio = (plan.fmt == ENGRAM_FMT_PACKED4K_SHARD)
            ? (!engram_layers[0].packed_shards.empty() && engram_layers[0].packed_shards[0].direct_io)
            : ((plan.fmt == ENGRAM_FMT_SAFETENSORS_FP8) ? engram_layers[0].w_dio : engram_layers[0].direct_io);
        const uint32_t eff_align = (plan.fmt == ENGRAM_FMT_PACKED4K_SHARD)
            ? (!engram_layers[0].packed_shards.empty() ? engram_layers[0].packed_shards[0].dio_align : 4096u)
            : ((plan.fmt == ENGRAM_FMT_SAFETENSORS_FP8) ? engram_layers[0].w_dio_align : engram_layers[0].dio_align);

        if (!is_vram_res) {
            if (cache_mb_per_layer > 0u) {
                using bloodengine::spark::engram_fp8::BeEngramFp8CacheConfig;
                using bloodengine::spark::engram_fp8::BeEngramScaleKind;
                for (int i = 0; i < kNumEngramLayers; ++i) {
                    auto& el = engram_layers[i];
                    BeEngramFp8CacheConfig ccfg{};
                    ccfg.max_bytes     = cache_mb_per_layer << 20u;
                    ccfg.dio_align     = eff_align;
                    ccfg.prefault_slab = prefault_cache;
                    if (el.fmt == ENGRAM_FMT_RAW_BF16) {
                        ccfg.row_dim    = static_cast<uint32_t>(kEngramHeadDim);      /* 256B FP8 + 4B FP32 scale */
                        ccfg.scale_kind = BeEngramScaleKind::FP32;
                    } else {
                        ccfg.row_dim    = static_cast<uint32_t>(kEngramHeadDim) + 8u; /* exact 256B FP8 + 8B UE8M0 */
                        ccfg.scale_kind = BeEngramScaleKind::BF16;
                    }
                    (void)el.fp8_cache.init(ccfg); /* advisory: never refuses load */
                }
            }
            if (want_keepalive) {
                int ka_fd = (plan.fmt == ENGRAM_FMT_PACKED4K_SHARD)
                    ? (!engram_layers[0].packed_shards.empty() ? engram_layers[0].packed_shards[0].fd : -1)
                    : ((plan.fmt == ENGRAM_FMT_SAFETENSORS_FP8) ? engram_layers[0].w_fd : engram_layers[0].fd);
                if (ka_fd < 0 && kNumEngramLayers > 1) {
                    ka_fd = (plan.fmt == ENGRAM_FMT_PACKED4K_SHARD)
                        ? (!engram_layers[1].packed_shards.empty() ? engram_layers[1].packed_shards[0].fd : -1)
                        : ((plan.fmt == ENGRAM_FMT_SAFETENSORS_FP8) ? engram_layers[1].w_fd : engram_layers[1].fd);
                }
                if (ka_fd >= 0) {
                    (void)engram_keepalive.start_fd(
                        ka_fd, any_dio,
                        0u, /* BE_NVME_KEEPALIVE_MS else 7 ms APST-safe default */
                        std::max<uint32_t>(eff_align, bloodengine::spark::engram_fp8::kDefaultKeepaliveReadBytes));
                }
            }
        }
        const bool fp8_cache_active = (!is_vram_res) &&
            (engram_layers[0].fp8_cache.capacity() > 0u || engram_layers[1].fp8_cache.capacity() > 0u);
        engram_fused_fp8 = ds41_parse_bool_env("BE_ENGRAM_FUSED_FP8", fp8_cache_active);

        if (tp_rank == 0u) {
            const char* fmt_s = (plan.fmt == ENGRAM_FMT_PACKED4K_SHARD) ? "packed4k_tp"
                              : (plan.fmt == ENGRAM_FMT_SAFETENSORS_FP8) ? "safetensors_fp8"
                              : (is_vram_res ? "raw_bf16_vram" : "raw_bf16_ssd");
            const double cache_mb_tot = static_cast<double>(
                engram_layers[0].fp8_cache.total_slab_bytes() + engram_layers[1].fp8_cache.total_slab_bytes()) /
                (1024.0 * 1024.0);
            fprintf(stderr,
                    "[ds41] Engram ACTIVE (L1/L14) fmt=%s dir=%s rows=(%llu,%llu) dio=%u(align=%uB) "
                    "async_uring=%u(workers=%d,qd=%u,fixed=%u) fp8_cache=%.1fMB(slots=%u+%u) keepalive=%u fused_fp8=%u\n",
                    fmt_s, plan.dir.c_str(),
                    static_cast<unsigned long long>(engram_layers[0].total_rows),
                    static_cast<unsigned long long>(engram_layers[1].total_rows),
                    any_dio ? 1u : 0u, eff_align,
                    engram_pool.workers[0].uring.ready ? 1u : 0u,
                    Ds41EngramAsyncPool::kNumWorkers,
                    engram_pool.workers[0].uring.qd,
                    engram_pool.workers[0].uring.fixed_buf_registered ? 1u : 0u,
                    cache_mb_tot,
                    engram_layers[0].fp8_cache.capacity(),
                    engram_layers[1].fp8_cache.capacity(),
                    engram_keepalive.is_running() ? 1u : 0u,
                    engram_fused_fp8 ? 1u : 0u);
        }
    }

    /* ========================================================================
     * Wave 10D/15C Async 4-Worker 512B Engram Prefetch + Packed FP8 LRU Cache
     * ======================================================================== */
    void submit_engram_prefetch_host(int eidx, const int32_t* tok_host, uint32_t M) {
        using namespace bloodengine::spark::ds41;
        using namespace bloodengine::spark::ds41_rt;
        if (!engram_active || eidx < 0 || eidx >= kNumEngramLayers || !tok_host || M == 0u) return;
        EngramLayer& el = engram_layers[eidx];
        if (eng_h2d_pending[eidx] && ev_eng_h2d_done[eidx]) {
            cudaEventSynchronize(ev_eng_h2d_done[eidx]);
            eng_h2d_pending[eidx] = false;
        }
        ds41_engram_compute_rows(
            engram_token_map.empty() ? nullptr : engram_token_map.data(),
            static_cast<int>(vocab_size),
            engram_pad_id,
            el.mults, el.primes, el.offsets,
            engram_hist_prev3,
            tok_host, static_cast<int>(M),
            h_eng_rows_pin[eidx],
            kEngramImgTokenId, -1);

        if (engram_is_vram_resident()) return;

        Ds41EngramJobSpec job{};
        job.fmt            = static_cast<int>(el.fmt);
        job.layer_shard_id = static_cast<uint32_t>(eidx);
        job.total_rows     = el.total_rows;
        job.page_bytes     = el.page_bytes;
        job.row_bytes      = el.row_bytes;
        job.rows_per_page  = el.rows_per_page;
        job.w_fd           = el.w_fd;
        job.s_fd           = el.s_fd;
        job.w_data_off     = el.w_data_off;
        job.s_data_off     = el.s_data_off;
        job.w_dio_align    = el.w_dio_align;
        job.s_dio_align    = el.s_dio_align;
        job.raw_fd         = el.fd;
        job.raw_dio_align  = el.dio_align;
        job.packed_shards  = el.packed_descs.empty() ? nullptr : el.packed_descs.data();
        job.num_packed_shards = el.packed_descs.size();
        job.rows           = h_eng_rows_pin[eidx];
        job.M              = M;
        job.tp_rank        = tp_rank;
        job.tp_ws          = tp_ws;
        job.packed_layout  = (el.fmt != ENGRAM_FMT_RAW_BF16);
        job.raw_fp8_mode   = (!job.packed_layout) && engram_fused_fp8;
        job.dst_buf        = job.packed_layout
                           ? h_eng_packed_pin[eidx]
                           : reinterpret_cast<uint8_t*>(h_eng_bf16_pin[eidx]);
        job.dst_fp8_raw    = job.raw_fp8_mode ? h_eng_fp8_pin[eidx]    : nullptr;
        job.dst_scales_raw = job.raw_fp8_mode ? h_eng_scales_pin[eidx] : nullptr;
        job.fp8_cache      = el.fp8_cache.is_bypass_mode() ? nullptr : &el.fp8_cache;
        job.keepalive      = engram_keepalive.is_running() ? &engram_keepalive : nullptr;
        engram_pool.submit_prefetch(job);
    }

    bool finish_engram_prefetch_h2d(be_engine* e, int eidx, uint32_t M) {
        using namespace bloodengine::spark::ds41;
        if (!engram_active || eidx < 0 || eidx >= kNumEngramLayers || M == 0u) return true;
        if (engram_is_vram_resident()) return true;

        e->prof_mark(be_engine::PB_ENGRAM_PLE);
        if (!engram_pool.wait_prefetch()) return false;
        const EngramLayer& el = engram_layers[eidx];
        if (el.fmt != ENGRAM_FMT_RAW_BF16) {
            constexpr size_t kPackedTokStride = static_cast<size_t>(kEngramInDim) + static_cast<size_t>(kEngramInDim >> 5);
            cudaMemcpyAsync(d_eng_packed, h_eng_packed_pin[eidx],
                            static_cast<size_t>(M) * kPackedTokStride,
                            cudaMemcpyHostToDevice, e->stream);
        } else if (engram_fused_fp8) {
            /* Wave 15C: 1.97x smaller H2D transfer (6,240 B/tok FP8+scale vs 12,288 B/tok BF16!) */
            cudaMemcpyAsync(d_eng_fp8_raw, h_eng_fp8_pin[eidx],
                            static_cast<size_t>(M) * kEngramInDim,
                            cudaMemcpyHostToDevice, e->stream);
            cudaMemcpyAsync(d_eng_scales_raw, h_eng_scales_pin[eidx],
                            static_cast<size_t>(M) * kEngramRowsPerTok * sizeof(float),
                            cudaMemcpyHostToDevice, e->stream);
        } else {
            cudaMemcpyAsync(d_eng_in_bf16, h_eng_bf16_pin[eidx],
                            static_cast<size_t>(M) * kEngramInDim * sizeof(uint16_t),
                            cudaMemcpyHostToDevice, e->stream);
        }
        if (ev_eng_h2d_done[eidx]) {
            cudaEventRecord(ev_eng_h2d_done[eidx], e->stream);
            eng_h2d_pending[eidx] = true;
        }
        return true;
    }

    bool emit_engram_gpu(
        be_engine* e, int eidx, uint32_t M,
        const uint8_t* d_is_img_eff,
        const bloodengine::spark::ds41::Ds41GraphStepMeta* d_meta_eff)
    {
        using namespace bloodengine::spark::ds41;
        using namespace bloodengine::spark::ds41_rt;
        if (!engram_active || eidx < 0 || eidx >= kNumEngramLayers || M == 0u) return true;

        e->prof_mark(be_engine::PB_ENGRAM_PLE);
        EngramLayer& el = engram_layers[eidx];
        const size_t n_slots   = static_cast<size_t>(M) * kEngramRowsPerTok;
        const size_t in_elems  = static_cast<size_t>(M) * kEngramInDim;
#ifdef BE_HAS_CUBLASLT
        const uint32_t m_pad128 = (M + 127u) & ~127u;
#endif
        const bool is_packed_fmt = (el.fmt == ENGRAM_FMT_SAFETENSORS_FP8 || el.fmt == ENGRAM_FMT_PACKED4K_SHARD);
        const bool do_engram_ar  = (el.fmt == ENGRAM_FMT_PACKED4K_SHARD) ? el.need_allreduce
                                 : ((el.fmt == ENGRAM_FMT_SAFETENSORS_FP8) && (tp_ws > 1u));
        const bool fast_wkv_mx   = ds41_is_fast_mxfp8(el.wkv);

        bool wkv_done = false;
        if (is_packed_fmt && !do_engram_ar && fast_wkv_mx) {
            /* Zero-CPU-decode, zero-F32-bounce direct GPU unpack -> Streaming uint4 GEMV (M<=16, strict Law-7!) / cuBLASLt! */
            if (M <= 16u) {
                bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>((in_elems + 255ULL) / 256ULL)), dim3(256), 0, k_ds41_engram_packed_to_bf16, 
                    d_eng_packed, d_eng_in_bf16, static_cast<int>(M));
                ds41_launch_dense<false, false>(e->stream, el.wkv, el.w4_wkv, d_eng_in_bf16, d_eng_kv_bf16,
                                                nullptr, nullptr, 0u, 0, M, static_cast<int>(el.wkv.N), static_cast<int>(el.wkv.K), 1);
                e->cur_launches += 1u + ((M + 7u) >> 3u);
                wkv_done = true;
            } else {
#ifdef BE_HAS_CUBLASLT
                if (el.d_wkv_sc_swz != nullptr && e->lt_handle) {
                    const unsigned g_pk = static_cast<unsigned>(m_pad128 * 24u);
                    bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(g_pk), dim3(256), 0, k_ds41_engram_packed_to_mxfp8<true>, 
                        d_eng_packed, d_x_fp8, d_x_sc_swz, static_cast<int>(M), static_cast<int>(m_pad128));
                    e->cur_launches++;
                    if (ds41_cublaslt_mxfp8(
                            e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                            d_x_fp8, d_x_sc_swz,
                            reinterpret_cast<const uint8_t*>(el.wkv.d_w), el.d_wkv_sc_swz,
                            d_eng_kv_bf16,
                            static_cast<int>(M), static_cast<int>(el.wkv.N), static_cast<int>(el.wkv.K),
                            static_cast<int>(el.wkv.K), static_cast<int>(el.wkv.N), e->stream)) {
                        e->cur_launches++;
                        if (el.wkv.d_bias != nullptr) {
                            const size_t tot = static_cast<size_t>(M) * el.wkv.N;
                            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>((tot + 255ULL) / 256ULL)), dim3(256), 0, k_ds41_add_bias_bf16, 
                                d_eng_kv_bf16, el.wkv.d_bias, static_cast<int>(M), static_cast<int>(el.wkv.N));
                            e->cur_launches++;
                        }
                        wkv_done = true;
                    }
                }
#endif
            }
        }

        if (!wkv_done) {
            /* General path: VRAM table gather / TP>1 sharded AllReduce / RAW_BF16 / non-MXFP8 wkv */
            if (el.fmt == ENGRAM_FMT_RAW_BF16 && el.d_table_vram != nullptr) {
                bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(n_slots)), dim3(256), 0, k_ds41_rt_engram_vram_gather, 
                    el.d_table_vram, d_eng_rows[eidx], d_eng_in_bf16,
                    static_cast<uint32_t>(n_slots), el.total_rows);
                e->cur_launches++;
            } else if (el.fmt == ENGRAM_FMT_RAW_BF16 && engram_fused_fp8) {
                if (bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3(static_cast<unsigned>(n_slots)), dim3(64u), 0u, /*enable_pdl=*/true,
                        k_ds41_rt_engram_fp8_rowscale_to_bf16,
                        d_eng_fp8_raw, d_eng_scales_raw, d_eng_in_bf16, static_cast<uint32_t>(n_slots)) != cudaSuccess) {
                    return false;
                }
                e->cur_launches++;
            } else if (is_packed_fmt) {
                bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>((in_elems + 255ULL) / 256ULL)), dim3(256), 0, k_ds41_engram_packed_to_bf16, 
                    d_eng_packed, d_eng_in_bf16, static_cast<int>(M));
                e->cur_launches++;
            }
            if (do_engram_ar) {
                if (!run_allreduce_bf16(e, d_eng_in_bf16, in_elems, "ds41_engram_ar")) return false;
            }
            bool post_ar_done = false;
            if (fast_wkv_mx && M <= 16u) {
                const uint32_t n_loc = (tp_ws > 1u && e->roce != nullptr && (el.wkv.N % tp_ws) == 0u)
                                     ? (el.wkv.N / tp_ws) : 0u;
                const bool can_tp_wkv = (n_loc > 0u) && ((n_loc & 31u) == 0u) &&
                                        (n_loc <= h_loc * head_dim) &&
                                        (d_attn_out_bf16 != nullptr) &&
                                        (M == 1u || d_eng_kv_ag_tmp != nullptr) &&
                                        !e->exact_prefill_parity;
                if (can_tp_wkv) {
                    BeMatrix wkv_s = el.wkv;
                    wkv_s.N   = n_loc;
                    wkv_s.d_w = static_cast<uint8_t*>(el.wkv.d_w) + static_cast<size_t>(tp_rank) * n_loc * el.wkv.K;
                    wkv_s.d_s = static_cast<uint8_t*>(el.wkv.d_s) + static_cast<size_t>(tp_rank) * n_loc * (el.wkv.K >> 5u);
                    if (el.wkv.d_bias != nullptr) wkv_s.d_bias = el.wkv.d_bias + static_cast<size_t>(tp_rank) * n_loc;
                    Ds41DenseW4 w4_s{};
                    if (el.w4_wkv.w != nullptr && el.w4_wkv.s != nullptr) {
                        w4_s.w = el.w4_wkv.w + static_cast<size_t>(tp_rank) * n_loc * (el.wkv.K >> 1u);
                        w4_s.s = el.w4_wkv.s + static_cast<size_t>(tp_rank) * n_loc * (el.wkv.K >> 5u);
                    }
                    ds41_launch_dense<false, false>(e->stream, wkv_s, w4_s, d_eng_in_bf16, d_attn_out_bf16,
                                                    nullptr, nullptr, 0u, 0, M, static_cast<int>(n_loc), static_cast<int>(el.wkv.K), 1);
                    e->cur_launches += ((M + 7u) >> 3u);
                    const size_t ag_bytes = static_cast<size_t>(M) * n_loc * sizeof(__nv_bfloat16);
                    __nv_bfloat16* ag_dst = (M == 1u) ? d_eng_kv_bf16 : d_eng_kv_ag_tmp;
                    const int32_t ag_rc = (tp_ws == 4u && (ag_bytes & 31ULL) == 0ULL)
                        ? be_roce_allgather_bytes_relayfree_4(e->roce, d_attn_out_bf16, ag_dst, ag_bytes, e->stream)
                        : be_roce_allgather_fp8(e->roce, d_attn_out_bf16, ag_dst, ag_bytes, e->stream);
                    if (!check_roce_rc(e, ag_rc, "ds41_engram_wkv_ag")) return false;
                    e->cur_launches++;
                    if (M > 1u) {
                        const uint32_t tot8 = tp_ws * M * (n_loc >> 3u);
                        ds41_rt_pdl(e->stream, dim3((tot8 + 255u) / 256u), dim3(256u), 0u,
                            k_ds41_transpose_ws_m_n_bf16,
                            d_eng_kv_ag_tmp, d_eng_kv_bf16,
                            static_cast<int>(tp_ws), static_cast<int>(M), static_cast<int>(n_loc));
                        e->cur_launches++;
                    }
                    post_ar_done = true;
                } else {
                    ds41_launch_dense<false, false>(e->stream, el.wkv, el.w4_wkv, d_eng_in_bf16, d_eng_kv_bf16,
                                                    nullptr, nullptr, 0u, 0, M, static_cast<int>(el.wkv.N), static_cast<int>(el.wkv.K), 1);
                    e->cur_launches += ((M + 7u) >> 3u);
                    post_ar_done = true;
                }
            }
#ifdef BE_HAS_CUBLASLT
            if (!post_ar_done && fast_wkv_mx && M >= 17u && el.d_wkv_sc_swz != nullptr && e->lt_handle) {
                const int ek     = static_cast<int>(el.wkv.K);
                const int ek_blk = ek >> 5;
                const int ek_pad = (ek_blk + 3) & ~3;
                const unsigned gq = static_cast<unsigned>((static_cast<size_t>(m_pad128) * ek_pad * 4ULL + 255ULL) / 256ULL);
                bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(gq), dim3(256), 0, k_ds41_quant_bf16_to_mxfp8<true>,
                    d_eng_in_bf16, d_x_fp8, d_x_sc_swz,
                    static_cast<int>(M), ek, static_cast<int>(m_pad128), ek_blk, ek_pad);
                e->cur_launches++;
                if (ds41_cublaslt_mxfp8(
                        e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                        d_x_fp8, d_x_sc_swz,
                        reinterpret_cast<const uint8_t*>(el.wkv.d_w), el.d_wkv_sc_swz,
                        d_eng_kv_bf16,
                        static_cast<int>(M), static_cast<int>(el.wkv.N), ek,
                        ek, static_cast<int>(el.wkv.N), e->stream)) {
                    e->cur_launches++;
                    if (el.wkv.d_bias != nullptr) {
                        const size_t tot = static_cast<size_t>(M) * el.wkv.N;
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>((tot + 255ULL) / 256ULL)), dim3(256), 0, k_ds41_add_bias_bf16,
                            d_eng_kv_bf16, el.wkv.d_bias, static_cast<int>(M), static_cast<int>(el.wkv.N));
                        e->cur_launches++;
                    }
                    post_ar_done = true;
                }
            }
#endif
            if (!post_ar_done) {
                if (d_eng_in_f32 == nullptr || d_eng_kv_f32 == nullptr) {
                    const size_t kv_out = static_cast<size_t>(5u) * hidden_size;
                    if (!d_eng_in_f32 && cudaMalloc(&d_eng_in_f32, static_cast<size_t>(eng_m_cap) * kEngramInDim * sizeof(float)) != cudaSuccess) return false;
                    if (!d_eng_kv_f32 && cudaMalloc(&d_eng_kv_f32, static_cast<size_t>(eng_m_cap) * kv_out * sizeof(float)) != cudaSuccess) return false;
                }
                k_eng_bf16_to_f32<<<static_cast<unsigned>((in_elems + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                    d_eng_in_bf16, d_eng_in_f32, in_elems);
                e->cur_launches++;
                invalidate_fp8_x_cache(e);
                emit_exl3_dense_linear(e, el.wkv, d_eng_in_f32, d_eng_kv_f32, M, true);
                const size_t kv_elems = static_cast<size_t>(M) * 5u * hidden_size;
                k_eng_f32_to_bf16<<<static_cast<unsigned>((kv_elems + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                    d_eng_kv_f32, d_eng_kv_bf16, kv_elems);
                e->cur_launches++;
            }
        }

        if (engram_fused_fp8) {
            if (bloodengine::cuda_math::be_launch_pdl(
                    e->stream, dim3(M), dim3(bloodengine::spark::engram_fp8::kMergedBlockThreads),
                    0u, /*enable_pdl=*/true,
                    k_ds41_rt_engram_merged_4stream_gate_pdl,
                    d_eng_kv_bf16, d_h4, el.d_q_w_bf16, el.d_k_w_bf16,
                    d_is_img_eff, static_cast<int>(M), static_cast<int>(hidden_size), d_meta_eff) != cudaSuccess) {
                return false;
            }
        } else {
            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(kHcMult), M), dim3(256), 0, k_ds41_engram_gate_add_4stream, 
                d_eng_kv_bf16, d_h4, el.d_q_w_bf16, el.d_k_w_bf16,
                d_is_img_eff, static_cast<int>(M), static_cast<int>(hidden_size), d_meta_eff);
        }
        e->cur_launches++;
        return true;
    }

    /* ========================================================================
     * Wave 10D 4-Stream mHC Sinkhorn-20 Dispatcher:
     *   - M <= 16: BF16 Split-K (2x less DRAM, 0-ULP M=1..16!)
     *   - M >= 17: cuBLASLt BF16->F32 GEMM + Sinkhorn20 (eliminates 580ms stall!)
     * ======================================================================== */
    void emit_mhc_sinkhorn20_fast(
        be_engine* e,
        const __nv_bfloat16* h4,
        const __nv_bfloat16* hc_fn_bf16, const float* hc_scale, const float* hc_base,
        float* out_next_pre, float* out_post, float* out_comb,
        uint32_t M, bool have_rh_h4,
        const int8_t* hc_fn_i8 = nullptr, const float* hc_fn_sc = nullptr)
    {
        using namespace bloodengine::spark::ds41;
        using namespace bloodengine::spark::ds41_rt;
        const int d_flat = static_cast<int>(kHcMult * hidden_size);
        if (M <= 16u) {
            constexpr int kSplitK = 4;
            if (hc_fn_i8 != nullptr && hc_fn_sc != nullptr && d_mhc_done_cnt != nullptr &&
                d_flat == kHcFlatDim && !e->exact_prefill_parity) {
                if (M == 1u) {
                    ds41_rt_pdl(e->stream, dim3(24u, 4u), dim3(160u), 0u, k_ds41_mhc_fn_i8_splitk_sinkhorn<1>,
                        h4, hc_fn_i8, hc_fn_sc, d_mhc_part_dot, d_mhc_part_sq, d_mhc_done_cnt,
                        hc_scale, hc_base, out_next_pre, out_post, out_comb, 1);
                    e->cur_launches++;
                } else {
                    for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
                        const uint32_t mc = std::min<uint32_t>(8u, M - m0);
                        ds41_rt_pdl(e->stream, dim3(24u, 4u), dim3(160u), 0u, k_ds41_mhc_fn_i8_splitk_sinkhorn<8>,
                            h4 + static_cast<size_t>(m0) * d_flat, hc_fn_i8, hc_fn_sc,
                            d_mhc_part_dot + static_cast<size_t>(m0) * 24u * kSplitK,
                            d_mhc_part_sq  + static_cast<size_t>(m0) * kSplitK,
                            d_mhc_done_cnt + (m0 >> 3u),
                            hc_scale, hc_base,
                            out_next_pre + static_cast<size_t>(m0) * 4u,
                            out_post     + static_cast<size_t>(m0) * 4u,
                            out_comb     + static_cast<size_t>(m0) * 16u,
                            static_cast<int>(mc));
                        e->cur_launches++;
                    }
                }
                return;
            }
            if (M == 1u) {
                bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(24u, static_cast<unsigned>(kSplitK)), dim3(256), 0, k_ds41_mhc_fn_bf16_splitk_batched<1>,
                    h4, hc_fn_bf16, d_mhc_part_dot, d_mhc_part_sq, 1, d_flat, kSplitK);
                e->cur_launches++;
            } else {
                for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
                    const uint32_t mc = std::min<uint32_t>(8u, M - m0);
                    bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(24u, static_cast<unsigned>(kSplitK)), dim3(256), 0, k_ds41_mhc_fn_bf16_splitk_batched<8>,
                        h4 + static_cast<size_t>(m0) * d_flat, hc_fn_bf16,
                        d_mhc_part_dot + static_cast<size_t>(m0) * 24u * kSplitK,
                        d_mhc_part_sq + static_cast<size_t>(m0) * kSplitK,
                        static_cast<int>(mc), d_flat, kSplitK);
                    e->cur_launches++;
                }
            }
            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>((M + 7u) / 8u)), dim3(256), 0, k_ds41_mhc_sinkhorn20_from_dots, 
                d_mhc_part_dot, d_mhc_part_sq, hc_scale, hc_base,
                out_next_pre, out_post, out_comb, static_cast<int>(M), d_flat, kSplitK);
            e->cur_launches++;
            return;
        }
#ifdef BE_HAS_CUBLASLT
        if (have_rh_h4 && e->lt_handle &&
            ds41_cublaslt_bf16(
                e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                h4, hc_fn_bf16, d_mhc_dots_f32, /*out_f32=*/true,
                static_cast<int>(M), kHcFnRows, d_flat, e->stream))
        {
            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>((M + 7u) / 8u)), dim3(256), 0, k_ds41_mhc_sinkhorn20_from_gemm, 
                d_mhc_dots_f32, d_rh_h4, hc_scale, hc_base,
                out_next_pre, out_post, out_comb, static_cast<int>(M));
            e->cur_launches += 2u;
            return;
        }
#else
        (void)have_rh_h4;
#endif
        /* Chunked BF16 Split-K fallback (0 extra weight storage!) */
        for (uint32_t m0 = 0u; m0 < M; m0 += 16u) {
            const uint32_t mc = std::min<uint32_t>(16u, M - m0);
            constexpr int kSplitK = 4;
            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(24u, static_cast<unsigned>(kSplitK), mc), dim3(256), 0, k_ds41_mhc_fn_bf16_splitk, 
                h4 + static_cast<size_t>(m0) * d_flat, hc_fn_bf16,
                d_mhc_part_dot, d_mhc_part_sq, static_cast<int>(mc), d_flat, kSplitK);
            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>((mc + 7u) / 8u)), dim3(256), 0, k_ds41_mhc_sinkhorn20_from_dots, 
                d_mhc_part_dot, d_mhc_part_sq, hc_scale, hc_base,
                out_next_pre + static_cast<size_t>(m0) * 4u,
                out_post     + static_cast<size_t>(m0) * 4u,
                out_comb     + static_cast<size_t>(m0) * 16u,
                static_cast<int>(mc), d_flat, kSplitK);
            e->cur_launches += 2u;
        }
    }

    /* Fast control projection helper (comp_wkv, comp_wgate, idx_weights_proj, moe_router):
     * Uses Cooperative BF16 GEMV / QMMA.SF for M<=16, cuBLASLt BF16 / MXFP8 for M>=17,
     * and clean F32 run_linear fallback for any other codec! */
    void emit_ctrl_proj(
        be_engine* e,
        const BeMatrix& w, const uint8_t* w_sc_swz,
        const __nv_bfloat16* x_bf16, const uint8_t* x_fp8, const uint8_t* x_sc,
        __nv_bfloat16* out_bf16, float* out_f32, bool out_is_f32,
        uint32_t M, bool add_bias)
    {
        using namespace bloodengine::spark::ds41;
        using namespace bloodengine::spark::ds41_rt;
        const float* bias_eff = add_bias ? w.d_bias : nullptr;

        if (M <= 16u) {
            if (w.kind == MAT_BF16 && w.d_w != nullptr && (w.K & 7u) == 0u) {
                const auto* w_bf = reinterpret_cast<const __nv_bfloat16*>(w.d_w);
                if (out_is_f32) {
                    if (M == 1u) {
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(w.N), dim3(256), 0, k_ds41_bf16_coop_gemv<true, 1>, 
                            x_bf16, w_bf, bias_eff, nullptr, out_f32,
                            1, static_cast<int>(w.N), static_cast<int>(w.K));
                    } else if (M <= 8u) {
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(w.N), dim3(256), 0, k_ds41_bf16_coop_gemv<true, 8>, 
                            x_bf16, w_bf, bias_eff, nullptr, out_f32,
                            static_cast<int>(M), static_cast<int>(w.N), static_cast<int>(w.K));
                    } else {
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(w.N), dim3(256), 0, k_ds41_bf16_coop_gemv<true, 16>, 
                            x_bf16, w_bf, bias_eff, nullptr, out_f32,
                            static_cast<int>(M), static_cast<int>(w.N), static_cast<int>(w.K));
                    }
                } else {
                    if (M == 1u) {
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(w.N), dim3(256), 0, k_ds41_bf16_coop_gemv<false, 1>, 
                            x_bf16, w_bf, bias_eff, out_bf16, nullptr,
                            1, static_cast<int>(w.N), static_cast<int>(w.K));
                    } else if (M <= 8u) {
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(w.N), dim3(256), 0, k_ds41_bf16_coop_gemv<false, 8>, 
                            x_bf16, w_bf, bias_eff, out_bf16, nullptr,
                            static_cast<int>(M), static_cast<int>(w.N), static_cast<int>(w.K));
                    } else {
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(w.N), dim3(256), 0, k_ds41_bf16_coop_gemv<false, 16>, 
                            x_bf16, w_bf, bias_eff, out_bf16, nullptr,
                            static_cast<int>(M), static_cast<int>(w.N), static_cast<int>(w.K));
                    }
                }
                e->cur_launches++;
                return;
            }
            if (!out_is_f32 && ds41_is_fast_mxfp8(w)) {
                if (M == 1u) {
                    bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3((w.N + 3u) / 4u), dim3(128), 0, k_ds41_mxfp8_stream_gemv_bf16<1, false, false>, 
                        x_bf16,
                        reinterpret_cast<const uint8_t*>(w.d_w),
                        reinterpret_cast<const uint8_t*>(w.d_s),
                        bias_eff, out_bf16,
                        nullptr, nullptr, 0, 0,
                        1, static_cast<int>(w.N), static_cast<int>(w.K), 1);
                    e->cur_launches++;
                } else {
                    for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
                        const uint32_t mc = std::min<uint32_t>(8u, M - m0);
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3((w.N + 3u) / 4u), dim3(128), 0, k_ds41_mxfp8_stream_gemv_bf16<8, false, false>, 
                            x_bf16 + static_cast<size_t>(m0) * w.K,
                            reinterpret_cast<const uint8_t*>(w.d_w),
                            reinterpret_cast<const uint8_t*>(w.d_s),
                            bias_eff, out_bf16 + static_cast<size_t>(m0) * w.N,
                            nullptr, nullptr, 0, 0,
                            static_cast<int>(mc), static_cast<int>(w.N), static_cast<int>(w.K), 1);
                        e->cur_launches++;
                    }
                }
                return;
            }
        } else {
#ifdef BE_HAS_CUBLASLT
            if (w.kind == MAT_BF16 && w.d_w != nullptr && e->lt_handle) {
                void* y_ptr = out_is_f32 ? static_cast<void*>(out_f32) : static_cast<void*>(out_bf16);
                if (ds41_cublaslt_bf16(
                        e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                        x_bf16, reinterpret_cast<const __nv_bfloat16*>(w.d_w),
                        y_ptr, out_is_f32,
                        static_cast<int>(M), static_cast<int>(w.N), static_cast<int>(w.K), e->stream)) {
                    e->cur_launches++;
                    if (bias_eff != nullptr && !out_is_f32) {
                        const size_t tot = static_cast<size_t>(M) * w.N;
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>((tot + 255ULL) / 256ULL)), dim3(256), 0, k_ds41_add_bias_bf16, 
                            out_bf16, bias_eff, static_cast<int>(M), static_cast<int>(w.N));
                        e->cur_launches++;
                    }
                    return;
                }
            }
            if (!out_is_f32 && ds41_is_fast_mxfp8(w) && w_sc_swz != nullptr &&
                x_fp8 != nullptr && x_sc != nullptr && e->lt_handle) {
                if (ds41_cublaslt_mxfp8(
                        e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                        x_fp8, x_sc,
                        reinterpret_cast<const uint8_t*>(w.d_w), w_sc_swz,
                        out_bf16,
                        static_cast<int>(M), static_cast<int>(w.N), static_cast<int>(w.K),
                        static_cast<int>(w.K), static_cast<int>(w.N), e->stream)) {
                    e->cur_launches++;
                    if (bias_eff != nullptr) {
                        const size_t tot = static_cast<size_t>(M) * w.N;
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>((tot + 255ULL) / 256ULL)), dim3(256), 0, k_ds41_add_bias_bf16, 
                            out_bf16, bias_eff, static_cast<int>(M), static_cast<int>(w.N));
                        e->cur_launches++;
                    }
                    return;
                }
            }
#else
            (void)w_sc_swz;
#endif
        }

        /* Universal fallback (any codec: EXL3 L2-Tiled TC/GEMV, F32, F16, Affine, JANGT, etc.) */
        const size_t mk = static_cast<size_t>(M) * w.K;
        k_eng_bf16_to_f32<<<static_cast<unsigned>((mk + 255ULL) / 256ULL), 256, 0, e->stream>>>(
            x_bf16, d_x_norm_f32, mk);
        e->cur_launches++;
        invalidate_fp8_x_cache(e);
        float* y_f32 = out_is_f32 ? out_f32 : d_tmp_d_f32;
        emit_exl3_dense_linear(e, w, d_x_norm_f32, y_f32, M, add_bias);
        if (!out_is_f32) {
            const size_t mn = static_cast<size_t>(M) * w.N;
            k_eng_f32_to_bf16<<<static_cast<unsigned>((mn + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                y_f32, out_bf16, mn);
            e->cur_launches++;
        }
    }

    /* Emit standalone mHC Collapse + RMSNorm (+ optional rh_h4 & MXFP8 quant) for L0, post-Engram L1/L14 */
    void emit_mhc_collapse_only(
        be_engine* e, const float* cur_pre, const __nv_bfloat16* norm_w, uint32_t M, bool use_swz)
    {
        using namespace bloodengine::spark::ds41;
        const uint32_t D        = hidden_size;
        const uint32_t m_pad128 = (M + 127u) & ~127u;
        const bool can_ext      = (D <= static_cast<uint32_t>(kHiddenSize) && (D & 31u) == 0u);
        if (can_ext) {
            if (use_swz) {
                bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(m_pad128), dim3(256), 0, k_ds41_mhc_collapse_norm_ext<true>, 
                    d_h4, cur_pre, norm_w, d_x_norm_bf16, d_rh_h4, d_x_fp8, d_x_sc_swz,
                    static_cast<int>(M), static_cast<int>(D), rms_eps);
            } else {
                bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(M), dim3(256), 0, k_ds41_mhc_collapse_norm_ext<false>, 
                    d_h4, cur_pre, norm_w, d_x_norm_bf16, nullptr,
                    nullptr, nullptr,
                    static_cast<int>(M), static_cast<int>(D), rms_eps);
            }
            e->cur_launches++;
        } else {
            launch_ds41_mhc_collapse_norm(
                d_h4, cur_pre, norm_w, d_x_norm_bf16, nullptr,
                static_cast<int>(M), static_cast<int>(D), rms_eps, e->stream);
            e->cur_launches++;
        }
    }

    /* Emit SUPER-FUSED mHC Post-Combine + Next Collapse + RMSNorm (+ optional rh_h4 & MXFP8 quant) */
    void emit_mhc_post_combine_and_next_collapse(
        be_engine* e,
        const __nv_bfloat16* branch_bf16,
        const float* next_pre, const __nv_bfloat16* next_norm_w,
        uint32_t M, bool use_swz)
    {
        using namespace bloodengine::spark::ds41;
        const uint32_t D        = hidden_size;
        const uint32_t m_pad128 = (M + 127u) & ~127u;
        const bool can_ext      = (D <= static_cast<uint32_t>(kHiddenSize) && (D & 31u) == 0u);
        if (can_ext) {
            if (use_swz) {
                bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(m_pad128), dim3(256), 0, k_ds41_mhc_post_combine_collapse_norm<true>, 
                    d_h4, branch_bf16, d_post, d_comb, d_h4,
                    next_pre, next_norm_w, d_x_norm_bf16, d_rh_h4, d_x_fp8, d_x_sc_swz,
                    static_cast<int>(M), static_cast<int>(D), rms_eps, nullptr);
            } else {
                bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(M), dim3(256), 0, k_ds41_mhc_post_combine_collapse_norm<false>, 
                    d_h4, branch_bf16, d_post, d_comb, d_h4,
                    next_pre, next_norm_w, d_x_norm_bf16, nullptr,
                    nullptr, nullptr,
                    static_cast<int>(M), static_cast<int>(D), rms_eps, nullptr);
            }
            e->cur_launches++;
        } else {
            launch_ds41_mhc_post_combine(
                d_h4, branch_bf16, d_post, d_comb, d_h4,
                static_cast<int>(M), static_cast<int>(D), nullptr, e->stream);
            launch_ds41_mhc_collapse_norm(
                d_h4, next_pre, next_norm_w, d_x_norm_bf16, nullptr,
                static_cast<int>(M), static_cast<int>(D), rms_eps, e->stream);
            e->cur_launches += 2u;
        }
    }

    /* Emit ONE full DS4.1 transformer layer (Attention + FFN/MoE).
     * Assumes `d_x_norm_bf16` (+ `d_x_fp8`, `d_x_sc`, `d_rh_h4` if M>=17) is ALREADY prepared
     * for `L.attn` on entry, and prepares `layers[li+1].attn` on exit UNLESS `next_has_engram` or `li == num_layers-1`. */
    bool emit_layer(
        be_engine* e, uint32_t li, uint32_t M,
        uint32_t eff_start_pos,
        const bloodengine::spark::ds41::Ds41GraphStepMeta* d_meta_eff,
        const bloodengine::spark::ds41::Ds41GraphStepMeta& meta_host,
        const uint8_t* d_is_img_eff,
        bool any_img_tok,
        float*& cur_pre, float*& next_pre,
        bool& mhc_precomputed,
        bool skip_kv_compress = false,
        bool next_will_shrink = false)
    {
        using namespace bloodengine::spark::ds41;
        using namespace bloodengine::spark::ds41_rt;

        Layer& L = layers[li];
        const uint32_t D         = hidden_size;
        const size_t   MD        = static_cast<size_t>(M) * D;
        const unsigned grid_md   = static_cast<unsigned>((MD + 255ULL) / 256ULL);
        const uint32_t m_pad128  = (M + 127u) & ~127u;
        const bool     use_swz   = (M >= 17u);
        const bool     can_ext   = (D <= static_cast<uint32_t>(kHiddenSize) && (D & 31u) == 0u);
#ifdef BE_HAS_CUBLASLT
        const bool     was_mhc_precomputed = mhc_precomputed;
#endif
        const bool     use_nv4_l = (M >= 64u) && can_ext && pf_nvfp4_ready && !e->exact_prefill_parity &&
                                   (L.nv4_wq_a.w != nullptr && L.nv4_wkv.w != nullptr && L.nv4_wq_b.w != nullptr &&
                                    (!L.is_idx_src || L.nv4_idx_wq_b.w != nullptr));
        uint8_t* const d_x_sc_eff = use_swz ? d_x_sc_swz : d_x_sc_lin;

        /* Capture DSpark target hidden mean taps right BEFORE target layers {37, 38, 39} (Graph-safe!) */
        if (dspark_loaded && d_dsp_taps != nullptr &&
            (li == dsp_tap_layers[0] || li == dsp_tap_layers[1] || li == dsp_tap_layers[2])) {
            const int tap_idx     = (li == dsp_tap_layers[0]) ? 0 : ((li == dsp_tap_layers[1]) ? 1 : 2);
            const int cap_rows    = static_cast<int>(std::min<uint32_t>(M, static_cast<uint32_t>(kSwaWindow)));
            const int src_row_off = static_cast<int>(M) - cap_rows;
            const dim3 tg(((D >> 3u) + 255u) / 256u, static_cast<unsigned>(cap_rows));
            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(tg), dim3(256), 0, k_ds41_capture_mhc_mean_tap_ring, 
                d_h4, d_dsp_taps, src_row_off, cap_rows,
                static_cast<int>(eff_start_pos), d_meta_eff, tap_idx, static_cast<int>(D));
            e->cur_launches++;
        }

        /* --------------------------------------------------------------------
         * A. ATTENTION SUBLAYER
         * -------------------------------------------------------------------- */
        e->prof_mark(be_engine::PB_NORM_HC);
        if (!mhc_precomputed) {
            emit_mhc_sinkhorn20_fast(
                e, d_h4, L.d_hc_attn_fn_bf16, L.d_hc_attn_scale, L.d_hc_attn_base,
                next_pre, d_post, d_comb, M, use_swz && can_ext,
                L.d_hc_attn_fn_i8, L.d_hc_attn_fn_sc);
        } else {
            mhc_precomputed = false;
        }

        e->prof_mark(be_engine::PB_QKV);
        const float* layer_inv_freq = L.uses_yarn ? d_yarn_inv_freq : d_std_inv_freq;

        /* A1. Small control projections sharing d_x_norm_bf16 / d_x_fp8 (BEFORE any buffer reuse!) */
        if (L.is_kv_src && !skip_kv_compress && L.kv_src >= 0 && L.kv_src < kNumKvSources) {
            KvPool& kp = kv_pools[L.kv_src];
            emit_ctrl_proj(e, kp.comp_wkv, kp.d_comp_wkv_sc_swz,
                           d_x_norm_bf16, d_x_fp8, d_x_sc_eff,
                           d_ckv_bf16, nullptr, false, M, true);
            if (kp.ratio == 2) {
                emit_ctrl_proj(e, kp.comp_wgate, kp.d_comp_wgate_sc_swz,
                               d_x_norm_bf16, d_x_fp8, d_x_sc_eff,
                               d_cgate_bf16, nullptr, false, M, true);
                if (dspark_loaded && M <= ((copy_rows > 0u) ? kVerifyMaxRows : kDsparkMaxBlk) && L.kv_src < 3 &&
                    d_verify_ckv_save[L.kv_src] != nullptr && d_verify_cgate_save[L.kv_src] != nullptr) {
                    bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(M), dim3(64), 0, k_ds41_save_verify_ckv_cgate, 
                        d_ckv_bf16, d_cgate_bf16,
                        d_verify_ckv_save[L.kv_src], d_verify_cgate_save[L.kv_src], static_cast<int>(M));
                    e->cur_launches++;
                }
            }
        }
        if (L.is_idx_src) {
            emit_ctrl_proj(e, L.idx_weights_proj, L.d_idx_wp_sc_swz,
                           d_x_norm_bf16, d_x_fp8, d_x_sc_eff,
                           d_iw_bf16, nullptr, false, M, true);
        }

        /* A2. wq_a [1280, D] + wkv [512, D] + q_norm + kv_norm + wq_b + idx_wq_b + Forward RoPE */
        const bool fast_qkv_m16 = (M <= 16u && can_ext &&
                                   ds41_is_fast_mxfp8(L.wq_a) && ds41_is_fast_mxfp8(L.wkv) &&
                                   ds41_is_fast_mxfp8(L.wq_b) &&
                                   (!L.is_idx_src || ds41_is_fast_mxfp8(L.idx_wq_b)));
        bool qkv_done = false;
        if (fast_qkv_m16) {
            /* Phase 3 Pure-Register Streaming uint4 MXFP8/W4 GEMV (ZERO quant, ZERO Split-K, strict 0-ULP M=1==M=2..16!) */
            const int ctas0 = static_cast<int>((q_lora + 3u) / 4u);
            const int ctas1 = static_cast<int>((head_dim + 3u) / 4u);
            auto qa_kv = [&](auto kernel, uint32_t m0, uint32_t mc) {
                bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(ctas0 + ctas1)), dim3(128), 0, kernel,
                    d_x_norm_bf16 + static_cast<size_t>(m0) * D,
                    ds41_dense_w(L.wq_a, L.w4_q_a), ds41_dense_s(L.wq_a, L.w4_q_a),
                    L.wq_a.d_bias, d_q_lora_bf16 + static_cast<size_t>(m0) * q_lora, static_cast<int>(q_lora), ctas0,
                    ds41_dense_w(L.wkv, L.w4_kv), ds41_dense_s(L.wkv, L.w4_kv),
                    L.wkv.d_bias, d_kv_bf16 + static_cast<size_t>(m0) * head_dim, static_cast<int>(head_dim), static_cast<int>(mc), static_cast<int>(D));
            };
            if (M == 1u) {
                if (L.w4_q_a.w) qa_kv(k_ds41_mxfp8_dual_gemv_bf16<1, true>,  0u, 1u);
                else            qa_kv(k_ds41_mxfp8_dual_gemv_bf16<1, false>, 0u, 1u);
            } else {
                for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
                    const uint32_t mc = std::min<uint32_t>(8u, M - m0);
                    if (L.w4_q_a.w) qa_kv(k_ds41_mxfp8_dual_gemv_bf16<8, true>,  m0, mc);
                    else            qa_kv(k_ds41_mxfp8_dual_gemv_bf16<8, false>, m0, mc);
                }
            }
            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(M, 2u), dim3(256), 0, k_ds41_qkv_post_norm_rope_bf16,
                d_q_lora_bf16, L.d_q_norm, d_kv_bf16, L.d_kv_norm,
                layer_inv_freq, d_meta_eff, static_cast<int>(eff_start_pos), static_cast<int>(M), rms_eps);
            ds41_launch_dense<true, false>(e->stream, L.wq_b, L.w4_q_b, d_q_lora_bf16, d_q_bf16,
                                           layer_inv_freq, d_meta_eff, eff_start_pos, static_cast<int>(head_dim),
                                           M, static_cast<int>(L.wq_b.N), static_cast<int>(q_lora), 1);
            e->cur_launches += 1u + 2u * ((M + 7u) >> 3u);
            if (L.is_idx_src) {
                ds41_launch_dense<true, false>(e->stream, L.idx_wq_b, L.w4_idx, d_q_lora_bf16, d_iq_bf16,
                                               d_yarn_inv_freq, d_meta_eff, eff_start_pos, kIndexHeadDim,
                                               M, static_cast<int>(L.idx_wq_b.N), static_cast<int>(q_lora), 1);
                e->cur_launches += ((M + 7u) >> 3u);
            }
            qkv_done = true;
        }
#ifdef BE_HAS_CUBLASLT
        if (!qkv_done && use_nv4_l && e->lt_handle) {
            if (!was_mhc_precomputed) {
                const int d_kb16   = static_cast<int>(D >> 4u);
                const int d_kb16_p = (d_kb16 + 3) & ~3;
                const unsigned gq  = static_cast<unsigned>((static_cast<size_t>(m_pad128) * d_kb16_p * 2ULL + 255ULL) / 256ULL);
                ds41_rt_pdl(e->stream, dim3(gq), dim3(256u), 0u, k_ds41_quant_bf16_to_nvfp4_128x4,
                    d_x_norm_bf16, d_x_fp8, d_x_sc_swz,
                    static_cast<int>(M), static_cast<int>(D), static_cast<int>(m_pad128), d_kb16, d_kb16_p);
                e->cur_launches++;
            }
            const bool ok_qa = ds41_cublaslt_nvfp4(
                e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                d_x_fp8, d_x_sc_swz, L.nv4_wq_a.w, L.nv4_wq_a.sc, d_q_lora_bf16,
                kDs41Nvfp4ActGScale * L.nv4_wq_a.gscale,
                static_cast<int>(M), static_cast<int>(q_lora), static_cast<int>(D),
                static_cast<int>(D), static_cast<int>(q_lora), e->stream);
            const bool ok_kv = ok_qa && ds41_cublaslt_nvfp4(
                e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                d_x_fp8, d_x_sc_swz, L.nv4_wkv.w, L.nv4_wkv.sc, d_kv_bf16,
                kDs41Nvfp4ActGScale * L.nv4_wkv.gscale,
                static_cast<int>(M), static_cast<int>(head_dim), static_cast<int>(D),
                static_cast<int>(D), static_cast<int>(head_dim), e->stream);
            if (ok_kv) {
                e->cur_launches += 2u;
                ds41_rt_pdl(e->stream, dim3(m_pad128, 2u), dim3(256u), 0u, k_ds41_qkv_norm_quant_prefill,
                    d_q_lora_bf16, L.wq_a.d_bias, L.d_q_norm, d_qlora_fp8, d_qlora_sc,
                    d_kv_bf16,     L.wkv.d_bias,  L.d_kv_norm, layer_inv_freq,
                    static_cast<int>(eff_start_pos), static_cast<int>(M), rms_eps, true);
                e->cur_launches++;
                const bool ok_qb = ds41_cublaslt_nvfp4(
                    e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                    d_qlora_fp8, d_qlora_sc, L.nv4_wq_b.w, L.nv4_wq_b.sc, d_q_bf16,
                    kDs41Nvfp4ActGScale * L.nv4_wq_b.gscale,
                    static_cast<int>(M), static_cast<int>(L.wq_b.N), static_cast<int>(q_lora),
                    static_cast<int>(q_lora), static_cast<int>(L.wq_b.N), e->stream);
                if (ok_qb) {
                    e->cur_launches++;
                    if (L.wq_b.d_bias != nullptr) {
                        const size_t n = static_cast<size_t>(M) * L.wq_b.N;
                        ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>((n + 255ULL) / 256ULL)), dim3(256u), 0u, k_ds41_add_bias_bf16,
                            d_q_bf16, L.wq_b.d_bias, static_cast<int>(M), static_cast<int>(L.wq_b.N));
                        e->cur_launches++;
                    }
                    bool ok_iq = true;
                    if (L.is_idx_src) {
                        ok_iq = ds41_cublaslt_nvfp4(
                            e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                            d_qlora_fp8, d_qlora_sc, L.nv4_idx_wq_b.w, L.nv4_idx_wq_b.sc, d_iq_bf16,
                            kDs41Nvfp4ActGScale * L.nv4_idx_wq_b.gscale,
                            static_cast<int>(M), static_cast<int>(L.idx_wq_b.N), static_cast<int>(q_lora),
                            static_cast<int>(q_lora), static_cast<int>(L.idx_wq_b.N), e->stream);
                        if (ok_iq) {
                            e->cur_launches++;
                            if (L.idx_wq_b.d_bias != nullptr) {
                                const size_t n = static_cast<size_t>(M) * L.idx_wq_b.N;
                                ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>((n + 255ULL) / 256ULL)), dim3(256u), 0u, k_ds41_add_bias_bf16,
                                    d_iq_bf16, L.idx_wq_b.d_bias, static_cast<int>(M), static_cast<int>(L.idx_wq_b.N));
                                e->cur_launches++;
                            }
                            ds41_rt_pdl(e->stream, dim3(M, (kIndexHeads + 7u) / 8u), dim3(256u), 0u, k_ds41_rope_tail64,
                                d_iq_bf16, d_yarn_inv_freq, nullptr,
                                static_cast<int>(eff_start_pos), static_cast<int>(M),
                                kIndexHeads, kIndexHeadDim, 0, d_meta_eff);
                            e->cur_launches++;
                        }
                    }
                    if (ok_iq) {
                        ds41_rt_pdl(e->stream, dim3(M, (h_loc + 7u) / 8u), dim3(256u), 0u, k_ds41_rope_tail64,
                            d_q_bf16, layer_inv_freq, nullptr,
                            static_cast<int>(eff_start_pos), static_cast<int>(M),
                            static_cast<int>(h_loc), static_cast<int>(head_dim), 0, d_meta_eff);
                        e->cur_launches++;
                        qkv_done = true;
                    }
                }
            }
        }
        if (!qkv_done && M >= 17u && can_ext && e->lt_handle &&
            L.d_wq_a_sc_swz != nullptr && L.d_wkv_sc_swz != nullptr && L.d_wq_b_sc_swz != nullptr &&
            (!L.is_idx_src || L.d_idx_wq_b_sc_swz != nullptr))
        {
            const bool ok_qa = ds41_cublaslt_mxfp8(
                e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                d_x_fp8, d_x_sc_swz,
                reinterpret_cast<const uint8_t*>(L.wq_a.d_w), L.d_wq_a_sc_swz,
                d_q_lora_bf16,
                static_cast<int>(M), static_cast<int>(q_lora), static_cast<int>(D),
                static_cast<int>(D), static_cast<int>(q_lora), e->stream);
            const bool ok_kv = ok_qa && ds41_cublaslt_mxfp8(
                e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                d_x_fp8, d_x_sc_swz,
                reinterpret_cast<const uint8_t*>(L.wkv.d_w), L.d_wkv_sc_swz,
                d_kv_bf16,
                static_cast<int>(M), static_cast<int>(head_dim), static_cast<int>(D),
                static_cast<int>(D), static_cast<int>(head_dim), e->stream);
            if (ok_kv) {
                e->cur_launches += 2u;
                /* 1-launch fused bias + q_norm + 128x4 MXFP8 quant + kv_norm + trailing-64 Forward RoPE! */
                bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(m_pad128, 2u), dim3(256), 0, k_ds41_qkv_norm_quant_prefill, 
                    d_q_lora_bf16, L.wq_a.d_bias, L.d_q_norm, d_qlora_fp8, d_qlora_sc,
                    d_kv_bf16,     L.wkv.d_bias,  L.d_kv_norm, layer_inv_freq,
                    static_cast<int>(eff_start_pos), static_cast<int>(M), rms_eps, false);
                e->cur_launches++;

                const bool ok_qb = ds41_cublaslt_mxfp8(
                    e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                    d_qlora_fp8, d_qlora_sc,
                    reinterpret_cast<const uint8_t*>(L.wq_b.d_w), L.d_wq_b_sc_swz,
                    d_q_bf16,
                    static_cast<int>(M), static_cast<int>(L.wq_b.N), static_cast<int>(q_lora),
                    static_cast<int>(q_lora), static_cast<int>(L.wq_b.N), e->stream);
                if (ok_qb) {
                    e->cur_launches++;
                    if (L.wq_b.d_bias != nullptr) {
                        const size_t n = static_cast<size_t>(M) * L.wq_b.N;
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>((n + 255ULL) / 256ULL)), dim3(256), 0, k_ds41_add_bias_bf16, 
                            d_q_bf16, L.wq_b.d_bias, static_cast<int>(M), static_cast<int>(L.wq_b.N));
                        e->cur_launches++;
                    }
                    bool ok_iq = true;
                    if (L.is_idx_src) {
                        ok_iq = ds41_cublaslt_mxfp8(
                            e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                            d_qlora_fp8, d_qlora_sc,
                            reinterpret_cast<const uint8_t*>(L.idx_wq_b.d_w), L.d_idx_wq_b_sc_swz,
                            d_iq_bf16,
                            static_cast<int>(M), static_cast<int>(L.idx_wq_b.N), static_cast<int>(q_lora),
                            static_cast<int>(q_lora), static_cast<int>(L.idx_wq_b.N), e->stream);
                        if (ok_iq) {
                            e->cur_launches++;
                            if (L.idx_wq_b.d_bias != nullptr) {
                                const size_t n = static_cast<size_t>(M) * L.idx_wq_b.N;
                                bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>((n + 255ULL) / 256ULL)), dim3(256), 0, k_ds41_add_bias_bf16, 
                                    d_iq_bf16, L.idx_wq_b.d_bias, static_cast<int>(M), static_cast<int>(L.idx_wq_b.N));
                                e->cur_launches++;
                            }
                            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(M, (kIndexHeads + 7u) / 8u), dim3(256), 0, k_ds41_rope_tail64, 
                                d_iq_bf16, d_yarn_inv_freq, nullptr,
                                static_cast<int>(eff_start_pos), static_cast<int>(M),
                                kIndexHeads, kIndexHeadDim, 0, d_meta_eff);
                            e->cur_launches++;
                        }
                    }
                    if (ok_iq) {
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(M, (h_loc + 7u) / 8u), dim3(256), 0, k_ds41_rope_tail64, 
                            d_q_bf16, layer_inv_freq, nullptr,
                            static_cast<int>(eff_start_pos), static_cast<int>(M),
                            static_cast<int>(h_loc), static_cast<int>(head_dim), 0, d_meta_eff);
                        e->cur_launches++;
                        qkv_done = true;
                    }
                }
            }
        }
#endif
        if (!qkv_done) {
            /* Universal non-MXFP8 QKV fallback (uses native EXL3 tiled TC / trellis GEMV when MAT_EXL3!) */
            k_eng_bf16_to_f32<<<grid_md, 256, 0, e->stream>>>(d_x_norm_bf16, d_x_norm_f32, MD);
            e->cur_launches++;
            invalidate_fp8_x_cache(e);
            emit_exl3_dense_linear(e, L.wq_a, d_x_norm_f32, d_q_lora_f32, M, true);
            emit_exl3_dense_linear(e, L.wkv,  d_x_norm_f32, d_kv_f32,     M, true);
            k_eng_rmsnorm_rows<<<M, 256, 0, e->stream>>>(d_q_lora_f32, L.d_q_norm, d_q_lora_f32, M, q_lora, rms_eps, 0u);
            k_eng_rmsnorm_rows<<<M, 256, 0, e->stream>>>(d_kv_f32, L.d_kv_norm, d_kv_f32, M, head_dim, rms_eps, 0u);
            const size_t mkv = static_cast<size_t>(M) * head_dim;
            k_eng_f32_to_bf16<<<static_cast<unsigned>((mkv + 255ULL) / 256ULL), 256, 0, e->stream>>>(d_kv_f32, d_kv_bf16, mkv);
            e->cur_launches += 3u;
            invalidate_fp8_x_cache(e);
            emit_exl3_dense_linear(e, L.wq_b, d_q_lora_f32, d_q_f32, M, true);
            const size_t mq = static_cast<size_t>(M) * h_loc * head_dim;
            k_eng_f32_to_bf16<<<static_cast<unsigned>((mq + 255ULL) / 256ULL), 256, 0, e->stream>>>(d_q_f32, d_q_bf16, mq);
            e->cur_launches++;
            if (L.is_idx_src) {
                emit_exl3_dense_linear(e, L.idx_wq_b, d_q_lora_f32, d_q_f32, M, true);
                const size_t miq = static_cast<size_t>(M) * kIndexHeads * kIndexHeadDim;
                k_eng_f32_to_bf16<<<static_cast<unsigned>((miq + 255ULL) / 256ULL), 256, 0, e->stream>>>(d_q_f32, d_iq_bf16, miq);
                bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(M, (kIndexHeads + 7u) / 8u), dim3(256), 0, k_ds41_rope_tail64, 
                    d_iq_bf16, d_yarn_inv_freq, nullptr,
                    static_cast<int>(eff_start_pos), static_cast<int>(M),
                    kIndexHeads, kIndexHeadDim, 0, d_meta_eff);
                e->cur_launches += 2u;
            }
            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(M, (h_loc + 7u) / 8u), dim3(256), 0, k_ds41_rope_tail64, 
                d_q_bf16, layer_inv_freq, nullptr,
                static_cast<int>(eff_start_pos), static_cast<int>(M),
                static_cast<int>(h_loc), static_cast<int>(head_dim), 0, d_meta_eff);
            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(M, 1u), dim3(256), 0, k_ds41_rope_tail64, 
                d_kv_bf16, layer_inv_freq, nullptr,
                static_cast<int>(eff_start_pos), static_cast<int>(M),
                1, static_cast<int>(head_dim), 0, d_meta_eff);
            e->cur_launches += 2u;
        }

        /* A3. KV Compression (Graph-safe via d_meta_eff when non-null!) */
        e->prof_mark(be_engine::PB_ATTN_KV);
        if (L.is_kv_src && !skip_kv_compress && L.kv_src >= 0 && L.kv_src < kNumKvSources) {
            KvPool& kp = kv_pools[L.kv_src];
            const int s = L.kv_src;
            if (use_int4_mla_kv && kp.d_kv_int4 != nullptr) {
                using namespace bloodengine::spark::int4_mla_kv;
                if (kp.ratio == 2) {
                    if (d_meta_eff != nullptr) {
                        const uint32_t max_nout = (M + 1u) / 2u;
                        if (bloodengine::cuda_math::be_launch_pdl(
                                e->stream, dim3(max_nout), dim3(256u), 0u, /*enable_pdl=*/true,
                                k_ds41_rt_kv_compress_stage_int4_f32<2>,
                                d_ckv_bf16, d_cgate_bf16,
                                kp.d_carry_ckv, kp.d_carry_cgate,
                                kp.d_comp_norm_bf16, kp.d_idx_wk_bf16, kp.d_idx_k_norm_bf16,
                                d_yarn_inv_freq,
                                d_int4_ckv_stage_f32, d_int4_slot_ids, kp.d_ik_fp4,
                                0, 0, static_cast<int>(max_nout), static_cast<int>(max_nout),
                                d_meta_eff, s) != cudaSuccess) {
                            return false;
                        }
                        if (launch_mla_wht_mse_int4_kv_write(
                                d_int4_ckv_stage_f32, nullptr, kp.d_kv_int4, nullptr, nullptr,
                                d_int4_slot_ids, nullptr, max_nout, 0u, nullptr, 0u,
                                MlaWhtBlockSize::H128, MlaKpeFormat::BF16,
                                static_cast<uint32_t>(kHeadDim), kMlaQkRopeDim,
                                e->stream, /*enable_pdl=*/true) != cudaSuccess) {
                            return false;
                        }
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(1), dim3(256), 0, k_ds41_kv_save_ratio2_carry, 
                            d_ckv_bf16, d_cgate_bf16,
                            kp.d_carry_ckv, kp.d_carry_cgate, kp.d_carry_pos,
                            static_cast<int>(eff_start_pos), static_cast<int>(M), d_meta_eff, s);
                        e->cur_launches += 3u;
                    } else {
                        const int comp_start   = meta_host.kv_comp_start[s];
                        const int in_has_carry = meta_host.kv_in_carry[s];
                        const int n_out        = meta_host.kv_n_out[s];
                        if (n_out > 0) {
                            if (bloodengine::cuda_math::be_launch_pdl(
                                    e->stream, dim3(static_cast<unsigned>(n_out)), dim3(256u), 0u, /*enable_pdl=*/true,
                                    k_ds41_rt_kv_compress_stage_int4_f32<2>,
                                    d_ckv_bf16, d_cgate_bf16,
                                    kp.d_carry_ckv, kp.d_carry_cgate,
                                    kp.d_comp_norm_bf16, kp.d_idx_wk_bf16, kp.d_idx_k_norm_bf16,
                                    d_yarn_inv_freq,
                                    d_int4_ckv_stage_f32, d_int4_slot_ids, kp.d_ik_fp4,
                                    comp_start, in_has_carry, n_out, n_out,
                                    static_cast<const Ds41GraphStepMeta*>(nullptr), -1) != cudaSuccess) {
                                return false;
                            }
                            if (launch_mla_wht_mse_int4_kv_write(
                                    d_int4_ckv_stage_f32, nullptr, kp.d_kv_int4, nullptr, nullptr,
                                    d_int4_slot_ids, nullptr, static_cast<uint32_t>(n_out), 0u, nullptr, 0u,
                                    MlaWhtBlockSize::H128, MlaKpeFormat::BF16,
                                    static_cast<uint32_t>(kHeadDim), kMlaQkRopeDim,
                                    e->stream, /*enable_pdl=*/true) != cudaSuccess) {
                                return false;
                            }
                            e->cur_launches += 2u;
                        }
                        if (meta_host.kv_out_carry[s] != 0) {
                            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(1), dim3(256), 0, k_ds41_kv_save_ratio2_carry, 
                                d_ckv_bf16, d_cgate_bf16,
                                kp.d_carry_ckv, kp.d_carry_cgate, kp.d_carry_pos,
                                static_cast<int>(eff_start_pos), static_cast<int>(M), nullptr, -1);
                            e->cur_launches++;
                        }
                    }
                } else {
                    if (d_meta_eff != nullptr) {
                        if (bloodengine::cuda_math::be_launch_pdl(
                                e->stream, dim3(M), dim3(256u), 0u, /*enable_pdl=*/true,
                                k_ds41_rt_kv_compress_stage_int4_f32<1>,
                                d_ckv_bf16, static_cast<const __nv_bfloat16*>(nullptr),
                                static_cast<const float*>(nullptr), static_cast<const float*>(nullptr),
                                kp.d_comp_norm_bf16, kp.d_idx_wk_bf16, kp.d_idx_k_norm_bf16,
                                d_yarn_inv_freq,
                                d_int4_ckv_stage_f32, d_int4_slot_ids, kp.d_ik_fp4,
                                0, 0, static_cast<int>(M), static_cast<int>(M),
                                d_meta_eff, s) != cudaSuccess) {
                            return false;
                        }
                        if (launch_mla_wht_mse_int4_kv_write(
                                d_int4_ckv_stage_f32, nullptr, kp.d_kv_int4, nullptr, nullptr,
                                d_int4_slot_ids, nullptr, M, 0u, nullptr, 0u,
                                MlaWhtBlockSize::H128, MlaKpeFormat::BF16,
                                static_cast<uint32_t>(kHeadDim), kMlaQkRopeDim,
                                e->stream, /*enable_pdl=*/true) != cudaSuccess) {
                            return false;
                        }
                        e->cur_launches += 2u;
                    } else {
                        const int comp_start = meta_host.kv_comp_start[s];
                        const int n_out      = meta_host.kv_n_out[s];
                        if (n_out > 0) {
                            if (bloodengine::cuda_math::be_launch_pdl(
                                    e->stream, dim3(static_cast<unsigned>(n_out)), dim3(256u), 0u, /*enable_pdl=*/true,
                                    k_ds41_rt_kv_compress_stage_int4_f32<1>,
                                    d_ckv_bf16, static_cast<const __nv_bfloat16*>(nullptr),
                                    static_cast<const float*>(nullptr), static_cast<const float*>(nullptr),
                                    kp.d_comp_norm_bf16, kp.d_idx_wk_bf16, kp.d_idx_k_norm_bf16,
                                    d_yarn_inv_freq,
                                    d_int4_ckv_stage_f32, d_int4_slot_ids, kp.d_ik_fp4,
                                    comp_start, 0, n_out, n_out,
                                    static_cast<const Ds41GraphStepMeta*>(nullptr), -1) != cudaSuccess) {
                                return false;
                            }
                            if (launch_mla_wht_mse_int4_kv_write(
                                    d_int4_ckv_stage_f32, nullptr, kp.d_kv_int4, nullptr, nullptr,
                                    d_int4_slot_ids, nullptr, static_cast<uint32_t>(n_out), 0u, nullptr, 0u,
                                    MlaWhtBlockSize::H128, MlaKpeFormat::BF16,
                                    static_cast<uint32_t>(kHeadDim), kMlaQkRopeDim,
                                    e->stream, /*enable_pdl=*/true) != cudaSuccess) {
                                return false;
                            }
                            e->cur_launches += 2u;
                        }
                    }
                }
            } else if (kp.ratio == 2) {
                if (d_meta_eff != nullptr) {
                    const uint32_t max_nout = (M + 1u) / 2u;
                    bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(max_nout), dim3(256), 0, k_ds41_kv_compress_ratio2, 
                        d_ckv_bf16, d_cgate_bf16,
                        kp.d_carry_ckv, kp.d_carry_cgate,
                        kp.d_comp_norm_bf16, kp.d_idx_wk_bf16, kp.d_idx_k_norm_bf16,
                        d_yarn_inv_freq,
                        kp.d_kv_bf16, kp.d_kv_fp4, kp.d_ik_bf16, kp.d_ik_fp4,
                        0, 0, static_cast<int>(max_nout), d_meta_eff, s);
                    bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(1), dim3(256), 0, k_ds41_kv_save_ratio2_carry, 
                        d_ckv_bf16, d_cgate_bf16,
                        kp.d_carry_ckv, kp.d_carry_cgate, kp.d_carry_pos,
                        static_cast<int>(eff_start_pos), static_cast<int>(M), d_meta_eff, s);
                    e->cur_launches += 2u;
                } else {
                    const int comp_start   = meta_host.kv_comp_start[s];
                    const int in_has_carry = meta_host.kv_in_carry[s];
                    const int n_out        = meta_host.kv_n_out[s];
                    if (n_out > 0) {
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(n_out)), dim3(256), 0, k_ds41_kv_compress_ratio2, 
                            d_ckv_bf16, d_cgate_bf16,
                            kp.d_carry_ckv, kp.d_carry_cgate,
                            kp.d_comp_norm_bf16, kp.d_idx_wk_bf16, kp.d_idx_k_norm_bf16,
                            d_yarn_inv_freq,
                            kp.d_kv_bf16 ? (kp.d_kv_bf16 + static_cast<size_t>(comp_start) * kHeadDim) : nullptr,
                            kp.d_kv_fp4  ? (kp.d_kv_fp4  + static_cast<size_t>(comp_start) * kKvEntryBytes) : nullptr,
                            kp.d_ik_bf16 ? (kp.d_ik_bf16 + static_cast<size_t>(comp_start) * kIndexHeadDim) : nullptr,
                            kp.d_ik_fp4  ? (kp.d_ik_fp4  + static_cast<size_t>(comp_start) * kIndexKeyBytes) : nullptr,
                            comp_start, in_has_carry, n_out, nullptr, -1);
                        e->cur_launches++;
                    }
                    if (meta_host.kv_out_carry[s] != 0) {
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(1), dim3(256), 0, k_ds41_kv_save_ratio2_carry, 
                            d_ckv_bf16, d_cgate_bf16,
                            kp.d_carry_ckv, kp.d_carry_cgate, kp.d_carry_pos,
                            static_cast<int>(eff_start_pos), static_cast<int>(M), nullptr, -1);
                        e->cur_launches++;
                    }
                }
            } else {
                if (d_meta_eff != nullptr) {
                    bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(M), dim3(256), 0, k_ds41_kv_compress_ratio1, 
                        d_ckv_bf16, kp.d_comp_norm_bf16,
                        kp.d_idx_wk_bf16, kp.d_idx_k_norm_bf16,
                        d_yarn_inv_freq,
                        kp.d_kv_bf16, kp.d_kv_fp4, kp.d_ik_bf16, kp.d_ik_fp4,
                        0, static_cast<int>(M), d_meta_eff, s);
                    e->cur_launches++;
                } else {
                    const int comp_start = meta_host.kv_comp_start[s];
                    const int n_out      = meta_host.kv_n_out[s];
                    if (n_out > 0) {
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(n_out)), dim3(256), 0, k_ds41_kv_compress_ratio1, 
                            d_ckv_bf16, kp.d_comp_norm_bf16,
                            kp.d_idx_wk_bf16, kp.d_idx_k_norm_bf16,
                            d_yarn_inv_freq,
                            kp.d_kv_bf16 ? (kp.d_kv_bf16 + static_cast<size_t>(comp_start) * kHeadDim) : nullptr,
                            kp.d_kv_fp4  ? (kp.d_kv_fp4  + static_cast<size_t>(comp_start) * kKvEntryBytes) : nullptr,
                            kp.d_ik_bf16 ? (kp.d_ik_bf16 + static_cast<size_t>(comp_start) * kIndexHeadDim) : nullptr,
                            kp.d_ik_fp4  ? (kp.d_ik_fp4  + static_cast<size_t>(comp_start) * kIndexKeyBytes) : nullptr,
                            comp_start, n_out, nullptr, -1);
                        e->cur_launches++;
                    }
                }
            }
        }

        /* A long reading pass helps the experts, but the key search and the attention slow down once a pass has
         * 4,096 rows. So they go through it in pieces of 2,048 rows. Every row sees the same keys: the piece
         * before has already put its last 128 into the ring. */
        const bool fast_wo_ab_mx = (ds41_is_fast_mxfp8(L.wo_a) && ds41_is_fast_mxfp8(L.wo_b));
        const uint32_t attn_rows = (M > ds41_attn_piece_rows() && d_meta_eff == nullptr && !use_int4_mla_kv &&
                                    tp_ws == 1u && h_loc == 64u && mq64_bm64_smem_set && fast_wo_ab_mx)
            ? ds41_attn_piece_rows() : M;
        for (uint32_t r0 = 0u, pass_rows = M, pass_pos = eff_start_pos; r0 < pass_rows;) {
        /* A rest of 16 rows or fewer stays with the piece before it: such short passes use the writing kernels. */
        const uint32_t M             = (pass_rows - r0 <= attn_rows + 16u) ? (pass_rows - r0) : attn_rows;
        const uint32_t eff_start_pos = pass_pos + r0;
        const uint32_t m_pad128      = (M + 127u) & ~127u;
        const size_t   MD            = static_cast<size_t>(M) * D;
        const unsigned grid_md       = static_cast<unsigned>((MD + 255ULL) / 256ULL);
        const size_t   r             = r0;
        __nv_bfloat16* const d_iq_bf16       = this->d_iq_bf16 + r * kIndexHeads * kIndexHeadDim;
        __nv_bfloat16* const d_iw_bf16       = this->d_iw_bf16 + r * kIndexHeads;
        __nv_bfloat16* const d_q_bf16        = this->d_q_bf16 + r * h_loc * kHeadDim;
        __nv_bfloat16* const d_kv_bf16       = this->d_kv_bf16 + r * kHeadDim;
        __nv_bfloat16* const d_branch_bf16   = this->d_branch_bf16 + r * D;
        int32_t* const       d_topk_idx      = this->d_topk_idx + r * kIndexTopK;
        int32_t* const d_l20_cand_blocks = this->d_l20_cand_blocks ? this->d_l20_cand_blocks + r * kCandidateTopKBlocks : nullptr;
        int32_t* const d_l20_cand_counts = this->d_l20_cand_counts ? this->d_l20_cand_counts + r : nullptr;

        /* A4. CSA2 / DSA Top-512 Indexer (Blackwell 426-TFLOPS Hardware MXFP4 TC when FP4 KV!) */
        const KvPool* active_kp = (L.kv_src >= 0 && L.kv_src < kNumKvSources) ? &kv_pools[L.kv_src] : nullptr;
        const int active_c_len  = (L.kv_src >= 0 && L.kv_src < kNumKvSources) ? meta_host.kv_c_len[L.kv_src] : 0;

        if (L.is_idx_src && active_kp != nullptr) {
            const bool cand_possible = (max_seq_len > static_cast<uint32_t>(kCandidateThreshold));
            if (li == static_cast<uint32_t>(kCandidateSourceLayer)) {
                const bool launch_l20_cand = (d_meta_eff != nullptr) ? cand_possible : (meta_host.l20_use_cands != 0);
                if (launch_l20_cand && d_l20_cand_blocks != nullptr && d_l20_cand_counts != nullptr) {
                    const int score_stride = static_cast<int>((active_kp->cap + 7u) / 8u);
                    const int n_blks_cur   = (active_c_len + kCandidateBlockSize - 1) / kCandidateBlockSize;
                    const bool use_l20_mxfp4_tc =
                        (d_meta_eff == nullptr) && (M >= 17u) && (n_blks_cur > kCandidateTopKBlocks) &&
                        (active_kp->d_ik_fp4 != nullptr) && (active_kp->d_ik_bf16 == nullptr) &&
                        (ds41_sm_major() >= 12) && (d_branch_f32 != nullptr) && (d_q_f32 != nullptr);
                    if (use_l20_mxfp4_tc) {
                        const size_t iq_fp4_b  = static_cast<size_t>(M) * (kIndexHeads * 64ULL);
                        const size_t iq_sc_b   = static_cast<size_t>(M) * (kIndexHeads * 4ULL);
                        const size_t br_cap_b  = static_cast<size_t>(scratch_m_cap) * D * sizeof(float);
                        const size_t qf_cap_el = static_cast<size_t>(scratch_m_cap) *
                            std::max<size_t>(static_cast<size_t>(h_loc) * head_dim,
                                             static_cast<size_t>(kIndexHeads) * kIndexHeadDim);
                        const size_t iq_fp4_al = (iq_fp4_b + 255ULL) & ~255ULL;
                        if (iq_fp4_al + iq_sc_b <= br_cap_b && qf_cap_el >= static_cast<size_t>(n_blks_cur)) {
                            uint8_t* d_iq_fp4 = reinterpret_cast<uint8_t*>(d_branch_f32);
                            uint8_t* d_iq_sc  = d_iq_fp4 + iq_fp4_al;
                            ds41_rt_pdl(e->stream, dim3(M), dim3(128u), 0u, k_ds41_csa2_quant_iq_mxfp4,
                                d_iq_bf16, d_iq_fp4, d_iq_sc, static_cast<int>(M),
                                static_cast<const Ds41GraphStepMeta*>(nullptr));
                            e->cur_launches++;
                            const uint32_t max_b_rows = static_cast<uint32_t>(
                                std::min<size_t>(M, qf_cap_el / static_cast<size_t>(n_blks_cur)));
                            const uint32_t b_step = std::max<uint32_t>(1u, std::min<uint32_t>(max_b_rows, 256u));
                            const unsigned n_pages = static_cast<unsigned>((active_c_len + 63) / 64);
                            for (uint32_t q0 = 0u; q0 < M; q0 += b_step) {
                                const uint32_t qb = std::min<uint32_t>(b_step, M - q0);
                                ds41_rt_pdl(e->stream, dim3(n_pages), dim3(128u), 0u, k_ds41_csa2_l20_score_blocks_mxfp4,
                                    d_iq_fp4 + static_cast<size_t>(q0) * (kIndexHeads * 64ULL),
                                    d_iq_sc  + static_cast<size_t>(q0) * (kIndexHeads * 4ULL),
                                    d_iw_bf16 + static_cast<size_t>(q0) * kIndexHeads,
                                    active_kp->d_ik_fp4, d_q_f32,
                                    static_cast<int>(qb), static_cast<int>(eff_start_pos + q0),
                                    active_c_len, n_blks_cur,
                                    static_cast<const Ds41GraphStepMeta*>(nullptr));
                                ds41_rt_pdl(e->stream, dim3(qb), dim3(256u), 0u, k_ds41_csa2_l20_cand_blocks,
                                    d_iq_bf16 + static_cast<size_t>(q0) * (kIndexHeads * kIndexHeadDim),
                                    d_iw_bf16 + static_cast<size_t>(q0) * kIndexHeads,
                                    active_kp->d_ik_bf16, active_kp->d_ik_fp4,
                                    static_cast<const int32_t*>(nullptr),
                                    d_l20_cand_blocks + static_cast<size_t>(q0) * kCandidateTopKBlocks,
                                    d_l20_cand_counts + q0,
                                    static_cast<int>(eff_start_pos + q0), static_cast<int>(qb), active_c_len,
                                    static_cast<const Ds41GraphStepMeta*>(nullptr),
                                    d_q_f32, n_blks_cur);
                                e->cur_launches += 2u;
                            }
                        } else {
                            ds41_rt_pdl(e->stream, dim3(M), dim3(256), 0, k_ds41_csa2_l20_cand_blocks,
                                d_iq_bf16, d_iw_bf16, active_kp->d_ik_bf16, active_kp->d_ik_fp4,
                                nullptr, d_l20_cand_blocks, d_l20_cand_counts,
                                static_cast<int>(eff_start_pos), static_cast<int>(M), active_c_len, d_meta_eff,
                                nullptr, 0);
                            e->cur_launches++;
                        }
                    } else {
                        /* Score the blocks on the whole chip first; the scores sit in d_split_o like the lists below */
                        const bool split_scores = split_index_on() && M <= 16u && meta_host.l20_use_cands != 0 &&
                                                  splitk_m_cap >= M && static_cast<size_t>(M) * score_stride <= split_o_floats;
                        if (split_scores) {
                            const size_t iq_fp4_b  = static_cast<size_t>(M) * (kIndexHeads * 64ULL);
                            const size_t iq_sc_b   = static_cast<size_t>(M) * (kIndexHeads * 4ULL);
                            const size_t iq_fp4_al = (iq_fp4_b + 255ULL) & ~255ULL;
                            const size_t br_cap_b  = static_cast<size_t>(scratch_m_cap) * D * sizeof(float);
                            const bool use_m16_fp4_tc =
                                (active_kp->d_ik_fp4 != nullptr) && (active_kp->d_ik_bf16 == nullptr) &&
                                (ds41_sm_major() >= 12) && (d_branch_f32 != nullptr) &&
                                (iq_fp4_al + iq_sc_b <= br_cap_b);
                            if (use_m16_fp4_tc) {
                                uint8_t* d_iq_fp4 = reinterpret_cast<uint8_t*>(d_branch_f32);
                                uint8_t* d_iq_sc  = d_iq_fp4 + iq_fp4_al;
                                const unsigned n_pages_tc = static_cast<unsigned>(
                                    ((d_meta_eff != nullptr ? active_kp->cap : static_cast<uint32_t>(active_c_len)) + 63u) / 64u);
                                bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(M), dim3(128u), 0u, k_ds41_csa2_quant_iq_mxfp4,
                                    d_iq_bf16, d_iq_fp4, d_iq_sc, static_cast<int>(M), d_meta_eff);
                                bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(n_pages_tc), dim3(128u), 0u, k_ds41_csa2_l20_score_blocks_mxfp4,
                                    d_iq_fp4, d_iq_sc, d_iw_bf16, active_kp->d_ik_fp4,
                                    d_split_o, static_cast<int>(M), static_cast<int>(eff_start_pos),
                                    active_c_len, score_stride, d_meta_eff);
                                e->cur_launches += 2u;
                            } else {
                                bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(std::max(8u, 96u / M), M), dim3(256), 0, k_ds41_csa2_l20_score_blocks,
                                    d_iq_bf16, d_iw_bf16, active_kp->d_ik_bf16, active_kp->d_ik_fp4,
                                    d_split_o, score_stride,
                                    static_cast<int>(eff_start_pos), static_cast<int>(M), active_c_len, d_meta_eff);
                                e->cur_launches++;
                            }
                        }
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(M), dim3(256), 0, k_ds41_csa2_l20_cand_blocks,
                            d_iq_bf16, d_iw_bf16,
                            active_kp->d_ik_bf16, active_kp->d_ik_fp4,
                            nullptr, d_l20_cand_blocks, d_l20_cand_counts,
                            static_cast<int>(eff_start_pos), static_cast<int>(M), active_c_len, d_meta_eff,
                            split_scores ? d_split_o : nullptr, score_stride);
                        e->cur_launches++;
                    }
                }
            }
            const bool pass_cands = (L.kv_src == 3) && (d_l20_cand_blocks != nullptr) &&
                                    ((d_meta_eff != nullptr) ? cand_possible : (meta_host.l20_use_cands != 0));
            if (active_kp->d_ik_fp4 != nullptr && active_kp->d_ik_bf16 == nullptr) {
                /* One row's keys shared by several blocks, as many as its number of keys needs. The lists sit
                 * in d_split_o, which the split attention below overwrites afterwards. */
                const int  nsp = index_splits(M, pass_cands ? std::min(active_c_len, kCandidateThreshold) : active_c_len);
                float*   part_sc = (nsp > 1) ? d_split_o : nullptr;
                int32_t* part_id = (nsp > 1) ? reinterpret_cast<int32_t*>(d_split_o + static_cast<size_t>(M) * nsp * kIndexTopK) : nullptr;
                bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(M, static_cast<unsigned>(nsp)), dim3(128), 0, k_ds41_csa2_score_topk512_mxfp4,
                    d_iq_bf16, d_iw_bf16, active_kp->d_ik_fp4,
                    pass_cands ? d_l20_cand_blocks : nullptr,
                    pass_cands ? d_l20_cand_counts : nullptr,
                    d_topk_idx,
                    static_cast<int>(eff_start_pos), static_cast<int>(M),
                    L.ratio, active_c_len, kCandidateTopKBlocks, d_meta_eff, L.kv_src,
                    nsp, part_sc, part_id);
                e->cur_launches++;
                if (nsp > 1) {
                    bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(M), dim3(128), 0, k_ds41_csa2_merge_split_topk512,
                        part_sc, part_id, d_topk_idx,
                        static_cast<int>(eff_start_pos), static_cast<int>(M),
                        L.ratio, active_c_len, nsp, d_meta_eff, L.kv_src);
                    e->cur_launches++;
                }
            } else {
                bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(M), dim3(256), 0, k_ds41_csa2_score_topk512, 
                    d_iq_bf16, d_iw_bf16,
                    active_kp->d_ik_bf16, active_kp->d_ik_fp4,
                    nullptr,
                    pass_cands ? d_l20_cand_blocks : nullptr,
                    pass_cands ? d_l20_cand_counts : nullptr,
                    d_topk_idx,
                    static_cast<int>(eff_start_pos), static_cast<int>(M),
                    L.ratio, active_c_len, kCandidateTopKBlocks, d_meta_eff, L.kv_src);
                e->cur_launches++;
            }
        }

        /* A5. Joint SWA-128 + Top-512 SDPA + Virtual Sink + Fused InvRoPE (+ direct MXFP8 out on M<=8!) */
#ifdef BE_HAS_CUBLASLT
        bool sdpa_wrote_mxfp8 = false;
#endif
        if (use_int4_mla_kv && active_kp != nullptr && active_kp->d_kv_int4 != nullptr) {
            /* Wave 15A: Pipelined prmt.b32 + fmaf WHT-H128 INT4 Split-KV + Joint SWA-128/Sink + InvRoPE.
             * Chunked at <= kInt4MlaChunkM (16) with fixed kInt4MlaSplits (8) for bounded ~20 MiB
             * scratch and strict Law-7 0-ULP M=1 == M=2..16 == prefill parity! */
            using namespace bloodengine::spark::int4_mla_kv;
            for (uint32_t m0 = 0u; m0 < M; m0 += kInt4MlaChunkM) {
                const uint32_t mc      = std::min<uint32_t>(kInt4MlaChunkM, M - m0);
                const size_t   q_elems = static_cast<size_t>(mc) * h_loc * kHeadDim;
                const __nv_bfloat16* q_chunk = d_q_bf16 + static_cast<size_t>(m0) * h_loc * kHeadDim;
                k_eng_bf16_to_f32<<<static_cast<unsigned>((q_elems + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                    q_chunk, d_int4_q_f32, q_elems);
                e->cur_launches++;

                const int32_t* d_sp_chunk = (d_meta_eff != nullptr && m0 == 0u)
                    ? &d_meta_eff->start_pos
                    : nullptr;
                if (launch_mla_int4_splitkv(
                        d_int4_q_f32,
                        nullptr,
                        active_kp->d_kv_int4,
                        nullptr,
                        nullptr,
                        nullptr,
                        d_topk_idx + static_cast<size_t>(m0) * kIndexTopK,
                        d_int4_split_o,
                        d_int4_split_m,
                        d_int4_split_l,
                        d_int4_o_f32,
                        mc,
                        h_loc,
                        kInt4MlaSplits,
                        eff_start_pos + m0,
                        d_sp_chunk,
                        0u,
                        static_cast<uint32_t>(kIndexTopK),
                        0u,
                        1u,
                        false,
                        kSmScale,
                        MlaWhtBlockSize::H128,
                        MlaKpeFormat::BF16,
                        kMlaQkRopeDim,
                        e->stream,
                        /*enable_pdl=*/true) != cudaSuccess) {
                    return false;
                }
                e->cur_launches += 2u;

                if (bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3(h_loc, mc), dim3(256u), 0u, /*enable_pdl=*/true,
                        k_ds41_rt_int4_joint_swa_merge_invrope,
                        d_q_bf16, L.d_swa_ring, d_kv_bf16, L.d_attn_sink, layer_inv_freq,
                        d_int4_o_f32, d_int4_split_m, d_int4_split_l, d_attn_out_bf16,
                        static_cast<int>(eff_start_pos), static_cast<int>(M),
                        static_cast<int>(m0), static_cast<int>(mc),
                        static_cast<int>(h_loc), static_cast<int>(kInt4MlaSplits),
                        d_meta_eff) != cudaSuccess) {
                    return false;
                }
                e->cur_launches++;
            }
        } else if (M <= 16u && (h_loc & 15u) == 0u && d_split_o != nullptr) {
            int swa_sp = 4, comp_sp = 16;
            ds41_splitk_counts(static_cast<int>(h_loc), swa_sp, comp_sp);
            const int n_splits = swa_sp + comp_sp;
            const dim3 g1(static_cast<unsigned>(h_loc >> 4), static_cast<unsigned>(n_splits), M);
            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(g1), dim3(256), 0, k_ds41_kv_joint_swa_comp_sdpa_splitk_part, 
                d_q_bf16, L.d_swa_ring,
                active_kp ? active_kp->d_kv_bf16 : nullptr,
                active_kp ? active_kp->d_kv_fp4  : nullptr,
                (active_kp != nullptr) ? d_topk_idx : nullptr,
                L.d_attn_sink, nullptr,
                d_split_o, d_split_m, d_split_l,
                static_cast<int>(eff_start_pos), static_cast<int>(M),
                static_cast<int>(h_loc), L.ratio, active_c_len,
                swa_sp, comp_sp, /*swa_is_ring=*/1, d_kv_bf16, d_meta_eff, L.kv_src);
            const dim3 g2(h_loc, M);
            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(g2), dim3(256), 0, k_ds41_kv_joint_swa_comp_sdpa_splitk_merge, 
                d_split_o, d_split_m, d_split_l, layer_inv_freq, nullptr,
                d_attn_out_bf16,
                static_cast<int>(eff_start_pos), static_cast<int>(M),
                static_cast<int>(h_loc), n_splits, d_meta_eff,
                nullptr, nullptr);
            e->cur_launches += 2u;
        } else if (M >= 17u && h_loc == 64u && mq64_bm64_smem_set) {
            /* Phase 3B True BM=64 (ALL 64 heads/CTA!) + Hardware e2m1x2 + Direct Fused wo_a 128x4 MXFP8! */
#ifdef BE_HAS_CUBLASLT
            const bool fuse_woa_fp8 = (fast_wo_ab_mx && e->lt_handle &&
                                       L.d_wo_a_sc_swz != nullptr && L.d_wo_b_sc_swz != nullptr &&
                                       o_group_in == static_cast<uint32_t>(kOGroupInDim) &&
                                       o_lora == static_cast<uint32_t>(kOLoraRank));
#else
            const bool fuse_woa_fp8 = false;
#endif
            const unsigned g_bm64 = fuse_woa_fp8 ? m_pad128 : M;
            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(g_bm64), dim3(512), kDs41Mq64Bm64SmemBytes, k_ds41_kv_joint_swa_comp_sdpa_mq64_bm64<false>, 
                d_q_bf16, L.d_swa_ring,
                active_kp ? active_kp->d_kv_bf16 : nullptr,
                active_kp ? active_kp->d_kv_fp4  : nullptr,
                (active_kp != nullptr) ? d_topk_idx : nullptr,
                L.d_attn_sink, layer_inv_freq,
                fuse_woa_fp8 ? nullptr : d_attn_out_bf16,
                fuse_woa_fp8 ? d_x_fp8 : nullptr,
                fuse_woa_fp8 ? d_x_sc_swz : nullptr,
                static_cast<int>(eff_start_pos), static_cast<int>(M),
                L.ratio, active_c_len, /*swa_is_ring=*/1, d_kv_bf16);
#ifdef BE_HAS_CUBLASLT
            if (fuse_woa_fp8) sdpa_wrote_mxfp8 = true;
#endif
            e->cur_launches++;
        } else if (M >= 17u && (h_loc & 31u) == 0u && mq64_smem_set) {
            /* Wave 10D BM=32, BN=32 High-Occupancy 16-Warp FlashMLA Prefill (TP=1 & TP=2, 0 spills!) */
            const dim3 g_mq(M, h_loc >> 5);
            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(g_mq), dim3(512), kDs41Mq64SmemBytes, k_ds41_kv_joint_swa_comp_sdpa_mq64, 
                d_q_bf16, L.d_swa_ring,
                active_kp ? active_kp->d_kv_bf16 : nullptr,
                active_kp ? active_kp->d_kv_fp4  : nullptr,
                (active_kp != nullptr) ? d_topk_idx : nullptr,
                L.d_attn_sink, layer_inv_freq, d_attn_out_bf16,
                static_cast<int>(eff_start_pos), static_cast<int>(M),
                static_cast<int>(h_loc), L.ratio, active_c_len, /*swa_is_ring=*/1, d_kv_bf16);
            e->cur_launches++;
        } else if ((h_loc & 15u) == 0u) {
            launch_ds41_kv_joint_swa_comp_sdpa_tc(
                d_q_bf16, L.d_swa_ring,
                active_kp ? active_kp->d_kv_bf16 : nullptr,
                active_kp ? active_kp->d_kv_fp4  : nullptr,
                (active_kp != nullptr) ? d_topk_idx : nullptr,
                L.d_attn_sink, layer_inv_freq, nullptr,
                d_attn_out_bf16,
                static_cast<int>(eff_start_pos), static_cast<int>(M),
                static_cast<int>(h_loc), L.ratio, active_c_len,
                /*swa_is_ring=*/1, d_kv_bf16, e->stream);
            e->cur_launches++;
        } else {
            launch_ds41_kv_joint_swa_comp_sdpa(
                d_q_bf16, L.d_swa_ring,
                active_kp ? active_kp->d_kv_bf16 : nullptr,
                active_kp ? active_kp->d_kv_fp4  : nullptr,
                (active_kp != nullptr) ? d_topk_idx : nullptr,
                L.d_attn_sink, layer_inv_freq, nullptr,
                d_attn_out_bf16,
                static_cast<int>(eff_start_pos), static_cast<int>(M),
                static_cast<int>(h_loc), L.ratio, active_c_len,
                /*swa_is_ring=*/1, d_kv_bf16, e->stream);
            e->cur_launches++;
        }
        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(M), dim3(256), 0, k_ds41_kv_commit_swa_ring, 
            d_kv_bf16, L.d_swa_ring, nullptr, static_cast<int>(eff_start_pos), static_cast<int>(M), d_meta_eff);
        e->cur_launches++;

        /* A6. Grouped wo_a + Column-sharded wo_b -> d_branch_bf16 -> Zero-Sync RoCE BF16 AllReduce! */
        bool wo_done = false;
        if (M <= 16u && fast_wo_ab_mx && o_group_in == static_cast<uint32_t>(kOGroupInDim) &&
            o_lora == static_cast<uint32_t>(kOLoraRank))
        {
            /* Phase 3 Pure-Register Streaming uint4 MXFP8/W4 GEMV (strict 0-ULP M=1==M=2..16!) */
            const int n_mid = static_cast<int>(g_loc * o_lora);
            ds41_launch_dense<false, true>(e->stream, L.wo_a, L.w4_o_a, d_attn_out_bf16, d_o_mid_bf16,
                                           nullptr, nullptr, 0u, 0, M, n_mid, kOGroupInDim, static_cast<int>(g_loc));
            ds41_launch_dense<false, false>(e->stream, L.wo_b, L.w4_o_b, d_o_mid_bf16, d_branch_bf16,
                                            nullptr, nullptr, 0u, 0, M, static_cast<int>(D), n_mid, 1);
            e->cur_launches += 2u * ((M + 7u) >> 3u);
            wo_done = true;
        }
#ifdef BE_HAS_CUBLASLT
        if (!wo_done && M >= 17u && fast_wo_ab_mx && e->lt_handle &&
            L.d_wo_a_sc_swz != nullptr && L.d_wo_b_sc_swz != nullptr &&
            o_group_in == static_cast<uint32_t>(kOGroupInDim) && o_lora == static_cast<uint32_t>(kOLoraRank))
        {
            if (!sdpa_wrote_mxfp8) {
                const unsigned g_qw = static_cast<unsigned>((static_cast<size_t>(m_pad128) * 128ULL * 4ULL + 255ULL) / 256ULL);
                bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(g_qw, g_loc), dim3(256), 0, k_ds41_quant_woa_bf16_to_mxfp8_128x4, 
                    d_attn_out_bf16, d_x_fp8, d_x_sc_swz, static_cast<int>(M), static_cast<int>(g_loc), static_cast<int>(m_pad128));
                e->cur_launches++;
            }
            const int n_mid = static_cast<int>(g_loc * o_lora);
            bool ok_wa = true;
            for (uint32_t g = 0u; g < g_loc; ++g) {
                const uint8_t* x_g  = d_x_fp8    + static_cast<size_t>(g) * M * kOGroupInDim;
                const uint8_t* xs_g = d_x_sc_swz + static_cast<size_t>(g) * m_pad128 * 128u;
                const uint8_t* w_g  = reinterpret_cast<const uint8_t*>(L.wo_a.d_w) + static_cast<size_t>(g) * o_lora * kOGroupInDim;
                const uint8_t* ws_g = L.d_wo_a_sc_swz + static_cast<size_t>(g) * o_lora * 128u;
                __nv_bfloat16* y_g  = d_o_mid_bf16 + static_cast<size_t>(g) * o_lora;
                if (!ds41_cublaslt_mxfp8(
                        e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                        x_g, xs_g, w_g, ws_g, y_g,
                        static_cast<int>(M), static_cast<int>(o_lora), kOGroupInDim,
                        kOGroupInDim, n_mid, e->stream)) {
                    ok_wa = false;
                    break;
                }
                e->cur_launches++;
            }
            if (ok_wa) {
                if (L.wo_a.d_bias != nullptr) {
                    const size_t n = static_cast<size_t>(M) * n_mid;
                    bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>((n + 255ULL) / 256ULL)), dim3(256), 0, k_ds41_add_bias_bf16, 
                        d_o_mid_bf16, L.wo_a.d_bias, static_cast<int>(M), n_mid);
                    e->cur_launches++;
                }
                if (use_nv4_l && L.nv4_wo_b.w != nullptr) {
                    const int mid_kb16   = n_mid >> 4;
                    const int mid_kb16_p = (mid_kb16 + 3) & ~3;
                    const unsigned gq    = static_cast<unsigned>((static_cast<size_t>(m_pad128) * mid_kb16_p * 2ULL + 255ULL) / 256ULL);
                    ds41_rt_pdl(e->stream, dim3(gq), dim3(256u), 0u, k_ds41_quant_bf16_to_nvfp4_128x4,
                        d_o_mid_bf16, d_x_fp8, d_x_sc_swz,
                        static_cast<int>(M), n_mid, static_cast<int>(m_pad128), mid_kb16, mid_kb16_p);
                    e->cur_launches++;
                    if (ds41_cublaslt_nvfp4(
                            e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                            d_x_fp8, d_x_sc_swz, L.nv4_wo_b.w, L.nv4_wo_b.sc, d_branch_bf16,
                            kDs41Nvfp4ActGScale * L.nv4_wo_b.gscale,
                            static_cast<int>(M), static_cast<int>(D), n_mid,
                            n_mid, static_cast<int>(D), e->stream)) {
                        e->cur_launches++;
                        if (L.wo_b.d_bias != nullptr) {
                            ds41_rt_pdl(e->stream, dim3(grid_md), dim3(256u), 0u, k_ds41_add_bias_bf16,
                                d_branch_bf16, L.wo_b.d_bias, static_cast<int>(M), static_cast<int>(D));
                            e->cur_launches++;
                        }
                        wo_done = true;
                    }
                }
                if (!wo_done) {
                const int mid_kb     = n_mid >> 5;
                const int mid_kb_pad = (mid_kb + 3) & ~3;
                const unsigned gq    = static_cast<unsigned>((static_cast<size_t>(m_pad128) * mid_kb_pad * 4ULL + 255ULL) / 256ULL);
                bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(gq), dim3(256), 0, k_ds41_quant_bf16_to_mxfp8<true>, 
                    d_o_mid_bf16, d_x_fp8, d_x_sc_swz,
                    static_cast<int>(M), n_mid, static_cast<int>(m_pad128), mid_kb, mid_kb_pad);
                e->cur_launches++;
                if (ds41_cublaslt_mxfp8(
                        e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                        d_x_fp8, d_x_sc_swz,
                        reinterpret_cast<const uint8_t*>(L.wo_b.d_w), L.d_wo_b_sc_swz,
                        d_branch_bf16,
                        static_cast<int>(M), static_cast<int>(D), n_mid,
                        n_mid, static_cast<int>(D), e->stream)) {
                    e->cur_launches++;
                    if (L.wo_b.d_bias != nullptr) {
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(grid_md), dim3(256), 0, k_ds41_add_bias_bf16, 
                            d_branch_bf16, L.wo_b.d_bias, static_cast<int>(M), static_cast<int>(D));
                        e->cur_launches++;
                    }
                    wo_done = true;
                }
                }
            }
        }
#endif
        if (!wo_done) {
            const bool native_wo_a = (L.wo_a.kind == MAT_BF16 || L.wo_a.kind == MAT_MXFP8);
            if (native_wo_a && M <= 16u) {
                launch_ds41_grouped_wo_a(
                    d_attn_out_bf16,
                    (L.wo_a.kind == MAT_BF16)  ? reinterpret_cast<const __nv_bfloat16*>(L.wo_a.d_w) : nullptr,
                    (L.wo_a.kind == MAT_MXFP8) ? reinterpret_cast<const uint8_t*>(L.wo_a.d_w)       : nullptr,
                    (L.wo_a.kind == MAT_MXFP8) ? reinterpret_cast<const uint8_t*>(L.wo_a.d_s)       : nullptr,
                    nullptr,
                    static_cast<int>(M), static_cast<int>(g_loc),
                    static_cast<int>(o_lora), static_cast<int>(o_group_in), e->stream,
                    d_o_mid_f32, L.wo_a.d_bias);
                e->cur_launches++;
            } else {
                if (!ensure_wo_a_grp_scratch(M)) return false;
                const dim3 g_gath((o_group_in + 255u) / 256u, M);
                const dim3 g_scat((o_lora + 255u) / 256u, M);
                for (uint32_t g = 0u; g < g_loc; ++g) {
                    bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(g_gath), dim3(256), 0, k_ds41_rt_gather_grp_bf16_to_f32, 
                        d_attn_out_bf16, d_wo_a_grp_x_f32, M, g_loc, g, o_group_in);
                    e->cur_launches++;
                    invalidate_fp8_x_cache(e);
                    if (native_wo_a) {
                        BeMatrix wg = L.wo_a;
                        wg.N = o_lora;
                        if (L.wo_a.kind == MAT_BF16) {
                            wg.d_w = static_cast<uint8_t*>(L.wo_a.d_w) + static_cast<size_t>(g) * o_lora * o_group_in * sizeof(__nv_bfloat16);
                        } else {
                            wg.d_w = static_cast<uint8_t*>(L.wo_a.d_w) + static_cast<size_t>(g) * o_lora * o_group_in;
                            wg.d_s = static_cast<uint8_t*>(L.wo_a.d_s) + static_cast<size_t>(g) * o_lora * (o_group_in / 32u);
                        }
                        if (L.wo_a.d_bias != nullptr) wg.d_bias = L.wo_a.d_bias + static_cast<size_t>(g) * o_lora;
                        run_linear(e, wg, d_wo_a_grp_x_f32, d_wo_a_grp_y_f32, M, true);
                    } else {
                        emit_exl3_dense_linear(e, L.wo_a_grp[g], d_wo_a_grp_x_f32, d_wo_a_grp_y_f32, M, true);
                    }
                    bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(g_scat), dim3(256), 0, k_ds41_rt_scatter_grp_f32, 
                        d_wo_a_grp_y_f32, d_o_mid_f32, M, g_loc, g, o_lora);
                    e->cur_launches++;
                }
            }
            invalidate_fp8_x_cache(e);
            emit_exl3_dense_linear(e, L.wo_b, d_o_mid_f32, d_branch_f32, M, true);
            k_eng_f32_to_bf16<<<grid_md, 256, 0, e->stream>>>(d_branch_f32, d_branch_bf16, MD);
            e->cur_launches++;
        }
        r0 += M;
        } /* pieces of the pass */

        if (!run_allreduce_bf16(e, d_branch_bf16, MD, "ds41_attn_wo_b")) return false;

        /* --------------------------------------------------------------------
         * B. SUPER-FUSED Boundary: Attn Post-Combine + FFN Collapse + Norm + MXFP8 (+ Prefill TC Sinkhorn!)
         * -------------------------------------------------------------------- */
        e->prof_mark(be_engine::PB_NORM_HC);
        static const bool fused_mhc_pf_on = ds41_parse_bool_env("BE_DS41_FUSED_MHC_PF", true);
        const bool use_nv4_sh = use_nv4_l && L.has_shared_expert &&
                                (L.nv4_sh_g.w != nullptr && L.nv4_sh_u.w != nullptr && L.nv4_sh_d.w != nullptr);
        if (use_swz && can_ext && D == static_cast<uint32_t>(kHiddenSize) && fused_mhc_pf_on) {
            const unsigned g_mhc = (m_pad128 + 15u) >> 4u;
            ds41_rt_pdl(e->stream, dim3(g_mhc), dim3(256u), 0u,
                k_ds41_mhc_post_combine_fn_sinkhorn_pf_tc,
                d_h4, d_branch_bf16, d_post, d_comb, d_h4,
                next_pre, L.d_hc_ffn_fn_bf16, L.d_hc_ffn_scale, L.d_hc_ffn_base, L.d_ffn_norm_bf16,
                cur_pre, d_post, d_comb, d_x_norm_bf16, d_x_fp8, d_x_sc_swz,
                static_cast<int>(M), rms_eps, use_nv4_sh);
            e->cur_launches++;
            std::swap(cur_pre, next_pre);
        } else {
            emit_mhc_post_combine_and_next_collapse(e, d_branch_bf16, next_pre, L.d_ffn_norm_bf16, M, use_swz);
            std::swap(cur_pre, next_pre);
            emit_mhc_sinkhorn20_fast(
                e, d_h4, L.d_hc_ffn_fn_bf16, L.d_hc_ffn_scale, L.d_hc_ffn_base,
                next_pre, d_post, d_comb, M, use_swz && can_ext,
                L.d_hc_ffn_fn_i8, L.d_hc_ffn_fn_sc);
        }

        /* --------------------------------------------------------------------
         * C. FFN / SHARED EXPERT + 384E TOP-6 MoE SUBLAYER
         *    Doorbell-First Mode: when Strata In-Graph HOST_NUMA Doorbell is active
         *    (`M <= 8`, non-JANGT), launch Router + Doorbell Signal BEFORE Shared
         *    Expert so NVMe `io_uring READ_FIXED` cold misses overlap 100% with
         *    Shared Expert compute inside captured CUDA Graphs (0 host syncs!).
         * -------------------------------------------------------------------- */
        e->prof_mark(be_engine::PB_MOE_MLP);
        const bool use_vl_router = (L.d_router_bias_vl != nullptr) &&
                                   ((d_meta_eff != nullptr) ? (d_is_img_eff != nullptr) : any_img_tok);
        const bool use_strata_doorbell_first =
            L.strata_offloaded && strata_enabled && strata_doorbell_enabled &&
            strata_pool.doorbell_enabled() && (M <= 8u) &&
            ((M * top_k) <= bloodengine::spark::strata_gpu::kStrataDoorbellMaxReqs) &&
            (L.strata_layout.codec != kDs41StrataCodecJangt) && !strata_prefill_dirty;

        if (use_strata_doorbell_first) {
            if (M <= 16u && L.d_router_i8 != nullptr && L.d_router_i8_sc != nullptr &&
                D == static_cast<uint32_t>(kHiddenSize) && !e->exact_prefill_parity) {
                const unsigned rg = (num_experts + 3u) >> 2u;
                if (M == 1u) {
                    ds41_rt_pdl(e->stream, dim3(rg), dim3(128u), 0u, k_ds41_moe_router_i8_fused_mr<1>,
                        d_x_norm_bf16, L.d_router_i8, L.d_router_i8_sc, e->d_moe_grp_logits, 1, static_cast<int>(num_experts));
                    e->cur_launches++;
                } else {
                    for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
                        const uint32_t mc = std::min<uint32_t>(8u, M - m0);
                        ds41_rt_pdl(e->stream, dim3(rg), dim3(128u), 0u, k_ds41_moe_router_i8_fused_mr<8>,
                            d_x_norm_bf16 + static_cast<size_t>(m0) * D, L.d_router_i8, L.d_router_i8_sc,
                            e->d_moe_grp_logits + static_cast<size_t>(m0) * num_experts,
                            static_cast<int>(mc), static_cast<int>(num_experts));
                        e->cur_launches++;
                    }
                }
            } else {
                emit_ctrl_proj(e, L.moe_router, L.d_router_sc_swz,
                               d_x_norm_bf16, nullptr, nullptr,
                               nullptr, e->d_moe_grp_logits, /*out_is_f32=*/true, M, /*add_bias=*/false);
            }
            launch_ds41_moe_router_topk(
                e->d_moe_grp_logits, L.d_router_bias,
                use_vl_router ? L.d_router_bias_vl : nullptr,
                use_vl_router ? d_is_img_eff : nullptr,
                moe_sc.d_top_ids, moe_sc.d_top_w,
                static_cast<int>(M), static_cast<int>(num_experts), static_cast<int>(top_k),
                routed_scale, e->stream);
            if (strata_pool.launch_doorbell_signal(
                    L.strata_layer_idx, moe_sc.d_top_ids, M, top_k, e->stream,
                    ep_start, ep_end, bloodengine::spark::strata_gpu::BeStrataNvmePriority::P0_DEMAND_W13) != cudaSuccess) {
                return false;
            }
            e->cur_launches += 2u;
        }

        /* C1. Shared Expert (overlaps NVMe cold fetches in Doorbell-First mode, or keeps d_x_fp8 hot in L2!) */
        if (L.has_shared_expert) {
            bool sh_done = false;
            if (L.shared_gate.kind == MAT_EXL3 && L.shared_up.kind == MAT_EXL3 && L.shared_down.kind == MAT_EXL3) {
                sh_done = emit_exl3_shared_expert(e, L, M);
            }
            const bool fast_sh_mx = (!sh_done && can_ext && ds41_is_fast_mxfp8(L.shared_gate) &&
                                     ds41_is_fast_mxfp8(L.shared_up) && ds41_is_fast_mxfp8(L.shared_down) &&
                                     (L.sh_i_len & 31u) == 0u);
            if (M <= 16u && fast_sh_mx) {
                /* Phase 3 Fused shared_gate+up+SwiGLU(10.0) -> shared_down (strict 0-ULP M=1==M=2..16!) */
                auto gate_up = [&](auto kernel, uint32_t m0, uint32_t mc) {
                    bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3((L.sh_i_len + 3u) / 4u), dim3(128), 0, kernel,
                        d_x_norm_bf16 + static_cast<size_t>(m0) * D,
                        ds41_dense_w(L.shared_gate, L.w4_sh_g), ds41_dense_s(L.shared_gate, L.w4_sh_g), L.shared_gate.d_bias,
                        ds41_dense_w(L.shared_up, L.w4_sh_u), ds41_dense_s(L.shared_up, L.w4_sh_u), L.shared_up.d_bias,
                        d_sh_gate_bf16 + static_cast<size_t>(m0) * L.sh_i_len, static_cast<int>(mc), static_cast<int>(L.sh_i_len), static_cast<int>(D), kSwiGluClamp);
                };
                if (M == 1u) {
                    if (L.w4_sh_g.w) gate_up(k_ds41_mxfp8_dual_swiglu_gemv_bf16<1, true>,  0u, 1u);
                    else             gate_up(k_ds41_mxfp8_dual_swiglu_gemv_bf16<1, false>, 0u, 1u);
                } else {
                    for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
                        const uint32_t mc = std::min<uint32_t>(8u, M - m0);
                        if (L.w4_sh_g.w) gate_up(k_ds41_mxfp8_dual_swiglu_gemv_bf16<8, true>,  m0, mc);
                        else             gate_up(k_ds41_mxfp8_dual_swiglu_gemv_bf16<8, false>, m0, mc);
                    }
                }
                ds41_launch_dense<false, false>(e->stream, L.shared_down, L.w4_sh_d, d_sh_gate_bf16, d_branch_bf16,
                                                nullptr, nullptr, 0u, 0, M, static_cast<int>(D), static_cast<int>(L.sh_i_len), 1);
                e->cur_launches += 2u * ((M + 7u) >> 3u);
                sh_done = true;
            }
#ifdef BE_HAS_CUBLASLT
            if (!sh_done && use_nv4_sh && fast_sh_mx && e->lt_handle) {
                const bool ok_g = ds41_cublaslt_nvfp4(
                    e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                    d_x_fp8, d_x_sc_swz, L.nv4_sh_g.w, L.nv4_sh_g.sc, d_sh_gate_bf16,
                    kDs41Nvfp4ActGScale * L.nv4_sh_g.gscale,
                    static_cast<int>(M), static_cast<int>(L.sh_i_len), static_cast<int>(D),
                    static_cast<int>(D), static_cast<int>(L.sh_i_len), e->stream);
                const bool ok_u = ok_g && ds41_cublaslt_nvfp4(
                    e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                    d_x_fp8, d_x_sc_swz, L.nv4_sh_u.w, L.nv4_sh_u.sc, d_sh_up_bf16,
                    kDs41Nvfp4ActGScale * L.nv4_sh_u.gscale,
                    static_cast<int>(M), static_cast<int>(L.sh_i_len), static_cast<int>(D),
                    static_cast<int>(D), static_cast<int>(L.sh_i_len), e->stream);
                if (ok_u) {
                    e->cur_launches += 2u;
                    if (L.shared_gate.d_bias != nullptr) {
                        const size_t n = static_cast<size_t>(M) * L.sh_i_len;
                        ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>((n + 255ULL) / 256ULL)), dim3(256u), 0u, k_ds41_add_bias_bf16,
                            d_sh_gate_bf16, L.shared_gate.d_bias, static_cast<int>(M), static_cast<int>(L.sh_i_len));
                        e->cur_launches++;
                    }
                    if (L.shared_up.d_bias != nullptr) {
                        const size_t n = static_cast<size_t>(M) * L.sh_i_len;
                        ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>((n + 255ULL) / 256ULL)), dim3(256u), 0u, k_ds41_add_bias_bf16,
                            d_sh_up_bf16, L.shared_up.d_bias, static_cast<int>(M), static_cast<int>(L.sh_i_len));
                        e->cur_launches++;
                    }
                    const int sh_kb16   = static_cast<int>(L.sh_i_len >> 4u);
                    const int sh_kb16_p = (sh_kb16 + 3) & ~3;
                    const unsigned gq   = static_cast<unsigned>((static_cast<size_t>(m_pad128) * sh_kb16_p * 2ULL + 255ULL) / 256ULL);
                    ds41_rt_pdl(e->stream, dim3(gq), dim3(256u), 0u, k_ds41_swiglu_clamp10_quant_nvfp4_128x4,
                        d_sh_gate_bf16, d_sh_up_bf16, d_x_fp8, d_x_sc_swz,
                        static_cast<int>(M), static_cast<int>(L.sh_i_len), static_cast<int>(m_pad128),
                        sh_kb16, sh_kb16_p, kSwiGluClamp);
                    e->cur_launches++;
                    if (ds41_cublaslt_nvfp4(
                            e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                            d_x_fp8, d_x_sc_swz, L.nv4_sh_d.w, L.nv4_sh_d.sc, d_branch_bf16,
                            kDs41Nvfp4ActGScale * L.nv4_sh_d.gscale,
                            static_cast<int>(M), static_cast<int>(D), static_cast<int>(L.sh_i_len),
                            static_cast<int>(L.sh_i_len), static_cast<int>(D), e->stream)) {
                        e->cur_launches++;
                        if (L.shared_down.d_bias != nullptr) {
                            ds41_rt_pdl(e->stream, dim3(grid_md), dim3(256u), 0u, k_ds41_add_bias_bf16,
                                d_branch_bf16, L.shared_down.d_bias, static_cast<int>(M), static_cast<int>(D));
                            e->cur_launches++;
                        }
                        sh_done = true;
                    }
                }
            }
            if (!sh_done && M >= 17u && fast_sh_mx && e->lt_handle &&
                L.d_sh_g_sc_swz != nullptr && L.d_sh_u_sc_swz != nullptr && L.d_sh_d_sc_swz != nullptr)
            {
                const bool ok_g = ds41_cublaslt_mxfp8(
                    e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                    d_x_fp8, d_x_sc_swz,
                    reinterpret_cast<const uint8_t*>(L.shared_gate.d_w), L.d_sh_g_sc_swz,
                    d_sh_gate_bf16,
                    static_cast<int>(M), static_cast<int>(L.sh_i_len), static_cast<int>(D),
                    static_cast<int>(D), static_cast<int>(L.sh_i_len), e->stream);
                const bool ok_u = ok_g && ds41_cublaslt_mxfp8(
                    e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                    d_x_fp8, d_x_sc_swz,
                    reinterpret_cast<const uint8_t*>(L.shared_up.d_w), L.d_sh_u_sc_swz,
                    d_sh_up_bf16,
                    static_cast<int>(M), static_cast<int>(L.sh_i_len), static_cast<int>(D),
                    static_cast<int>(D), static_cast<int>(L.sh_i_len), e->stream);
                if (ok_u) {
                    e->cur_launches += 2u;
                    if (L.shared_gate.d_bias != nullptr) {
                        const size_t n = static_cast<size_t>(M) * L.sh_i_len;
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>((n + 255ULL) / 256ULL)), dim3(256), 0, k_ds41_add_bias_bf16, 
                            d_sh_gate_bf16, L.shared_gate.d_bias, static_cast<int>(M), static_cast<int>(L.sh_i_len));
                        e->cur_launches++;
                    }
                    if (L.shared_up.d_bias != nullptr) {
                        const size_t n = static_cast<size_t>(M) * L.sh_i_len;
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>((n + 255ULL) / 256ULL)), dim3(256), 0, k_ds41_add_bias_bf16, 
                            d_sh_up_bf16, L.shared_up.d_bias, static_cast<int>(M), static_cast<int>(L.sh_i_len));
                        e->cur_launches++;
                    }
                    const int sh_kb     = static_cast<int>(L.sh_i_len >> 5u);
                    const int sh_kb_pad = (sh_kb + 3) & ~3;
                    const unsigned gq   = static_cast<unsigned>((static_cast<size_t>(m_pad128) * sh_kb_pad * 4ULL + 255ULL) / 256ULL);
                    bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(gq), dim3(256), 0, k_ds41_swiglu_clamp10_quant_128x4, 
                        d_sh_gate_bf16, d_sh_up_bf16, d_x_fp8, d_x_sc_swz,
                        static_cast<int>(M), static_cast<int>(L.sh_i_len), static_cast<int>(m_pad128),
                        sh_kb, sh_kb_pad, kSwiGluClamp);
                    e->cur_launches++;
                    if (ds41_cublaslt_mxfp8(
                            e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                            d_x_fp8, d_x_sc_swz,
                            reinterpret_cast<const uint8_t*>(L.shared_down.d_w), L.d_sh_d_sc_swz,
                            d_branch_bf16,
                            static_cast<int>(M), static_cast<int>(D), static_cast<int>(L.sh_i_len),
                            static_cast<int>(L.sh_i_len), static_cast<int>(D), e->stream)) {
                        e->cur_launches++;
                        if (L.shared_down.d_bias != nullptr) {
                            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(grid_md), dim3(256), 0, k_ds41_add_bias_bf16, 
                                d_branch_bf16, L.shared_down.d_bias, static_cast<int>(M), static_cast<int>(D));
                            e->cur_launches++;
                        }
                        sh_done = true;
                    }
                }
            }
#endif
            if (!sh_done) {
                k_eng_bf16_to_f32<<<grid_md, 256, 0, e->stream>>>(d_x_norm_bf16, d_x_norm_f32, MD);
                e->cur_launches++;
                invalidate_fp8_x_cache(e);
                emit_exl3_dense_linear(e, L.shared_gate, d_x_norm_f32, d_sh_gate_f32, M, true);
                emit_exl3_dense_linear(e, L.shared_up,   d_x_norm_f32, d_sh_up_f32,   M, true);
                const size_t n_sh = static_cast<size_t>(M) * L.sh_i_len;
                k_eng_mlp_act_f32<<<static_cast<unsigned>((n_sh + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                    d_sh_gate_f32, d_sh_up_f32, d_sh_act_f32, n_sh, /*act_kind=*/2u, kSwiGluClamp);
                e->cur_launches++;
                invalidate_fp8_x_cache(e);
                emit_exl3_dense_linear(e, L.shared_down, d_sh_act_f32, d_tmp_d_f32, M, true);
                k_eng_f32_to_bf16<<<grid_md, 256, 0, e->stream>>>(d_tmp_d_f32, d_branch_bf16, MD);
                e->cur_launches++;
            }
        }

        /* C2. Router [M, E] + Routed MoE (Doorbell-First wait path, Strata sync, MXFP4/NVFP4, JANGHT, or EXL3!) */
        if (!use_strata_doorbell_first) {
            if (M <= 16u && L.d_router_i8 != nullptr && L.d_router_i8_sc != nullptr &&
                D == static_cast<uint32_t>(kHiddenSize) && !e->exact_prefill_parity) {
                const unsigned rg = (num_experts + 3u) >> 2u;
                if (M == 1u) {
                    ds41_rt_pdl(e->stream, dim3(rg), dim3(128u), 0u, k_ds41_moe_router_i8_fused_mr<1>,
                        d_x_norm_bf16, L.d_router_i8, L.d_router_i8_sc, e->d_moe_grp_logits, 1, static_cast<int>(num_experts));
                    e->cur_launches++;
                } else {
                    for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
                        const uint32_t mc = std::min<uint32_t>(8u, M - m0);
                        ds41_rt_pdl(e->stream, dim3(rg), dim3(128u), 0u, k_ds41_moe_router_i8_fused_mr<8>,
                            d_x_norm_bf16 + static_cast<size_t>(m0) * D, L.d_router_i8, L.d_router_i8_sc,
                            e->d_moe_grp_logits + static_cast<size_t>(m0) * num_experts,
                            static_cast<int>(mc), static_cast<int>(num_experts));
                        e->cur_launches++;
                    }
                }
            } else {
                emit_ctrl_proj(e, L.moe_router, L.d_router_sc_swz,
                               d_x_norm_bf16, nullptr, nullptr,
                               nullptr, e->d_moe_grp_logits, /*out_is_f32=*/true, M, /*add_bias=*/false);
            }
        }

        const bool run_fast_fp4  = (L.fast_mxfp4_moe || L.fast_nvfp4_moe) && (d_jmoe_mid_bf16 != nullptr) &&
                                   ((M <= 16u) ? (d_jmoe_grp_exp != nullptr) : (d_jmoe_pf_x_fp8 != nullptr && d_jmoe_pf_x_sc_u8 != nullptr));
        const bool run_fast_jmoe = L.fast_janght_moe && (d_jmoe_mid_bf16 != nullptr) &&
                                   ((M <= 16u) ? (d_jmoe_grp_exp != nullptr) : (d_jmoe_pf_x_fp8 != nullptr));

        if (use_strata_doorbell_first) {
            /* Wait on HOST_NUMA doorbell (ZERO cudaStreamSynchronize, fail-closed watchdog!) & run MoE! */
            if (strata_pool.launch_doorbell_wait(M, top_k, e->stream) != cudaSuccess) return false;
            const dim3 gu_grid((L.strata_layout.I_loc + 3u) / 4u, M, top_k);
            const dim3 dn_grid((D + 3u) / 4u, M);
            ds41_rt_pdl(e->stream, gu_grid, dim3(128u), 0u, k_ds41_strata_moe_gu_swiglu,
                L.strata_layout, strata_pool.device_active_ptrs(), d_x_norm_bf16, d_jmoe_mid_bf16,
                M, top_k, kSwiGluClamp);
            ds41_rt_pdl(e->stream, dn_grid, dim3(128u), 0u, k_ds41_strata_moe_down_combine,
                L.strata_layout, strata_pool.device_active_ptrs(), moe_sc.d_top_w, d_jmoe_mid_bf16,
                d_branch_bf16, M, top_k, L.has_shared_expert);
            e->cur_launches += 3u;
        } else if (L.strata_offloaded && strata_enabled) {
            if (!run_strata_moe_layer(e, L, M, use_vl_router, d_is_img_eff)) return false;
        } else if (L.fast_exl3_moe && M >= 17u) {
            if (!run_exl3_moe_prefill_gpu(e, L, M, use_vl_router, d_is_img_eff)) return false;
        } else if (run_fast_fp4) {
            /* Wave 20A Native OCP MXFP4 (E2M1+UE8M0 g32) & NVIDIA NVFP4 (E2M1+UE4M3 g16) Fast MoE:
             *   - M == 1:  BN=8 Zero-Tail-Wave QMMA.SF Pair+SwiGLU + DownCombine (432 CTAs = 9.0/SM!)
             *   - M=2..16: Fused Router+TopK+Group + QMMA.SF Pair+SwiGLU + L1-Direct K=576 Down (~245 GB/s!)
             *   - M >= 17: 4-Bucket Blackwell OMMA.SF (`m16n8k64`) Grouped TC Prefill! */
            const int sms    = ds41_device_sm_count();
            const int routes = static_cast<int>(M * top_k);
            const bool is_nv = L.fast_nvfp4_moe;
            const bool use_fp4_struct = (L.fp4_gate.d_w != nullptr);
            const uint8_t* g_pk = use_fp4_struct ? L.fp4_gate.d_w : reinterpret_cast<const uint8_t*>(L.exp_gate.d_w);
            const uint8_t* g_sc = use_fp4_struct ? L.fp4_gate.d_s : reinterpret_cast<const uint8_t*>(L.exp_gate.d_s);
            const float*   g_gm = use_fp4_struct ? L.fp4_gate.d_gmult : reinterpret_cast<const float*>(L.exp_gate.d_b);
            const uint8_t* u_pk = use_fp4_struct ? L.fp4_up.d_w   : reinterpret_cast<const uint8_t*>(L.exp_up.d_w);
            const uint8_t* u_sc = use_fp4_struct ? L.fp4_up.d_s   : reinterpret_cast<const uint8_t*>(L.exp_up.d_s);
            const float*   u_gm = use_fp4_struct ? L.fp4_up.d_gmult   : reinterpret_cast<const float*>(L.exp_up.d_b);
            const uint8_t* d_pk = use_fp4_struct ? L.fp4_down.d_w : reinterpret_cast<const uint8_t*>(L.exp_down.d_w);
            const uint8_t* d_sc = use_fp4_struct ? L.fp4_down.d_s : reinterpret_cast<const uint8_t*>(L.exp_down.d_s);
            const float*   d_gm = use_fp4_struct ? L.fp4_down.d_gmult : reinterpret_cast<const float*>(L.exp_down.d_b);
            const int gu_N = static_cast<int>(use_fp4_struct ? L.fp4_gate.N : L.exp_gate.N);
            const int gu_K = static_cast<int>(use_fp4_struct ? L.fp4_gate.K : L.exp_gate.K);
            const int dn_N = static_cast<int>(use_fp4_struct ? L.fp4_down.N : L.exp_down.N);
            const int dn_K = static_cast<int>(use_fp4_struct ? L.fp4_down.K : L.exp_down.K);

            const bool fuse_rt_grp = (M >= 2u && M <= 16u &&
                                      (ep_end - ep_start) <= static_cast<uint32_t>(kNumRoutedExperts) &&
                                      routes <= 16 * kMoeTopK);
            if (fuse_rt_grp) {
                ds41_rt_pdl(e->stream, dim3(1u), dim3(256u), 0u, k_ds41_moe_router_topk_group_m16,
                    e->d_moe_grp_logits, L.d_router_bias,
                    use_vl_router ? L.d_router_bias_vl : nullptr,
                    use_vl_router ? d_is_img_eff : nullptr,
                    moe_sc.d_top_ids, moe_sc.d_top_w,
                    d_jmoe_grp_exp, d_jmoe_grp_cnt, d_jmoe_grp_slots,
                    d_jmoe_num_grps, d_jmoe_tile_ctr,
                    static_cast<int>(M), static_cast<int>(num_experts), static_cast<int>(top_k),
                    routed_scale, static_cast<int>(ep_start), static_cast<int>(ep_end));
                e->cur_launches++;
            } else {
                launch_ds41_moe_router_topk(
                    e->d_moe_grp_logits, L.d_router_bias,
                    use_vl_router ? L.d_router_bias_vl : nullptr,
                    use_vl_router ? d_is_img_eff : nullptr,
                    moe_sc.d_top_ids, moe_sc.d_top_w,
                    static_cast<int>(M), static_cast<int>(num_experts), static_cast<int>(top_k),
                    routed_scale, e->stream);
                e->cur_launches++;
            }

            if (M <= 16u) {
                static const bool qmma_mxfp4_on = ds41_parse_bool_env("BE_DS41_QMMA_MXFP4", true);
                static const bool m1_bn8_on     = ds41_parse_bool_env("BE_DS41_M1_BN8", false);
                static const bool down_l1_on    = ds41_parse_bool_env("BE_DS41_DOWN_L1", false);
                const bool use_qmma_m1 = (!is_nv && qmma_mxfp4_on && ds41_sm_major() >= 12 &&
                                          (gu_N & 31) == 0 && (gu_K & 31) == 0 &&
                                          (dn_N & 15) == 0 && (dn_K & 31) == 0 &&
                                          d_jmoe_m16_x_fp8 != nullptr && d_jmoe_m16_mid_fp8 != nullptr);
                const bool use_qmma_grp = use_qmma_m1 && ((dn_N & 63) == 0);
                if (M == 1u && use_qmma_m1) {
                    const unsigned g_q = static_cast<unsigned>((((gu_K >> 5) * 4) + 255) / 256);
                    ds41_rt_pdl(e->stream, dim3(g_q), dim3(256u), 0u,
                        k_ds41_mxfp4_quant_bf16_to_e4m3_ue8m0,
                        d_x_norm_bf16, d_jmoe_m16_x_fp8, d_jmoe_m16_x_sc, 1, gu_K);
                    if (m1_bn8_on && d_jmoe_mid_bf16 != nullptr) {
                        ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(gu_N / 8), top_k), dim3(64u), 0u,
                            k_ds41_mxfp4_pair_swiglu_m1_bn8,
                            d_jmoe_m16_x_fp8, d_jmoe_m16_x_sc, moe_sc.d_top_ids,
                            g_pk, g_sc, u_pk, u_sc, d_jmoe_mid_bf16,
                            gu_N, gu_K, routes, static_cast<int>(ep_start), static_cast<int>(ep_end), kSwiGluClamp);
                        const unsigned g_qm = static_cast<unsigned>(((static_cast<size_t>(routes) * static_cast<size_t>(gu_N >> 5) * 4ULL) + 255ULL) / 256ULL);
                        ds41_rt_pdl(e->stream, dim3(g_qm), dim3(256u), 0u,
                            k_ds41_mxfp4_quant_bf16_to_e4m3_ue8m0,
                            d_jmoe_mid_bf16, d_jmoe_m16_mid_fp8, d_jmoe_m16_mid_sc, routes, gu_N);
                        e->cur_launches += 2u;
                    } else {
                        ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(gu_N / 32), top_k), dim3(256u), 0u,
                            k_ds41_mxfp4_pair_swiglu_qfp8_m1,
                            d_jmoe_m16_x_fp8, d_jmoe_m16_x_sc, moe_sc.d_top_ids,
                            g_pk, g_sc, u_pk, u_sc, d_jmoe_m16_mid_fp8, d_jmoe_m16_mid_sc,
                            gu_N, gu_K, routes, static_cast<int>(ep_start), static_cast<int>(ep_end), kSwiGluClamp);
                        e->cur_launches++;
                    }
                    ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(dn_N / 16)), dim3(64u), 0u,
                        k_ds41_mxfp4_down_combine_m1,
                        d_jmoe_m16_mid_fp8, d_jmoe_m16_mid_sc, moe_sc.d_top_ids, moe_sc.d_top_w,
                        d_pk, d_sc, d_branch_bf16,
                        dn_N, dn_K, static_cast<int>(top_k),
                        static_cast<int>(ep_start), static_cast<int>(ep_end), L.has_shared_expert);
                    e->cur_launches += 2u;
                } else if (M >= 2u && use_qmma_grp) {
                    if (!fuse_rt_grp) {
                        ds41_rt_pdl(e->stream, dim3(1u), dim3(256u), 0u, k_ds41_moe_group_m16,
                            moe_sc.d_top_ids, d_jmoe_grp_exp, d_jmoe_grp_cnt, d_jmoe_grp_slots,
                            d_jmoe_num_grps, d_jmoe_tile_ctr, routes,
                            static_cast<int>(ep_start), static_cast<int>(ep_end));
                        e->cur_launches++;
                    }
                    const unsigned g_q = static_cast<unsigned>(((static_cast<size_t>(M) * static_cast<size_t>(gu_K >> 5) * 4ULL) + 255ULL) / 256ULL);
                    ds41_rt_pdl(e->stream, dim3(g_q), dim3(256u), 0u,
                        k_ds41_mxfp4_quant_bf16_to_e4m3_ue8m0,
                        d_x_norm_bf16, d_jmoe_m16_x_fp8, d_jmoe_m16_x_sc, static_cast<int>(M), gu_K);
                    ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(gu_N / 32), static_cast<unsigned>(routes)), dim3(256u), 0u,
                        k_ds41_mxfp4_pair_swiglu_qfp8_grp,
                        d_jmoe_m16_x_fp8, d_jmoe_m16_x_sc,
                        d_jmoe_grp_exp, d_jmoe_grp_cnt, d_jmoe_grp_slots, d_jmoe_num_grps,
                        g_pk, g_sc, u_pk, u_sc, d_jmoe_m16_mid_fp8, d_jmoe_m16_mid_sc,
                        gu_N, gu_K, static_cast<int>(top_k), kSwiGluClamp);
                    if (down_l1_on && dn_K == 576) {
                        ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(dn_N / 64), static_cast<unsigned>(routes)), dim3(256u), 0u,
                            k_ds41_mxfp4_down_k576_l1,
                            d_jmoe_m16_mid_fp8, d_jmoe_m16_mid_sc,
                            d_jmoe_grp_exp, d_jmoe_grp_cnt, d_jmoe_grp_slots, d_jmoe_num_grps,
                            d_pk, d_sc, d_jmoe_down_slot_bf16, dn_N);
                    } else {
                        ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(dn_N / 64), static_cast<unsigned>(routes)), dim3(256u), 0u,
                            k_ds41_mxfp4_down_qfp8_grp,
                            d_jmoe_m16_mid_fp8, d_jmoe_m16_mid_sc,
                            d_jmoe_grp_exp, d_jmoe_grp_cnt, d_jmoe_grp_slots, d_jmoe_num_grps,
                            d_pk, d_sc, d_jmoe_down_slot_bf16, dn_N, dn_K);
                    }
                    const dim3 cgrid(((D >> 3u) + 255u) / 256u, M);
                    ds41_rt_pdl(e->stream, cgrid, dim3(256u), 0u, k_ds41_moe_combine_bf16,
                        d_jmoe_down_slot_bf16, static_cast<const int32_t*>(nullptr),
                        moe_sc.d_top_ids, moe_sc.d_top_w, d_branch_bf16,
                        static_cast<int>(M), static_cast<int>(D), static_cast<int>(top_k),
                        static_cast<int>(ep_start), static_cast<int>(ep_end), L.has_shared_expert);
                    e->cur_launches += 4u;
                } else {
                    if (!fuse_rt_grp) {
                        ds41_rt_pdl(e->stream, dim3(1u), dim3(256u), 0u, k_ds41_moe_group_m16,
                            moe_sc.d_top_ids, d_jmoe_grp_exp, d_jmoe_grp_cnt, d_jmoe_grp_slots,
                            d_jmoe_num_grps, d_jmoe_tile_ctr, routes,
                            static_cast<int>(ep_start), static_cast<int>(ep_end));
                        e->cur_launches++;
                    }
                    const int fp4_grid = sms * 8;
                    int32_t* ctr_gu = (M == 1u) ? static_cast<int32_t*>(nullptr) : (d_jmoe_tile_ctr + 0);
                    int32_t* ctr_dn = (M == 1u) ? static_cast<int32_t*>(nullptr) : (d_jmoe_tile_ctr + 1);
                    if (!is_nv) {
                        ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(fp4_grid)), dim3(128u), 0u,
                            k_ds41_mxfp4_pair_swiglu_grouped,
                            d_x_norm_bf16, d_jmoe_grp_exp, d_jmoe_grp_cnt, d_jmoe_grp_slots,
                            d_jmoe_num_grps, ctr_gu,
                            g_pk, g_sc, u_pk, u_sc, d_jmoe_mid_bf16,
                            gu_N, gu_K, static_cast<int>(top_k), kSwiGluClamp);
                        ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(fp4_grid)), dim3(128u), 0u,
                            k_ds41_mxfp4_down_grouped,
                            d_jmoe_mid_bf16, d_jmoe_grp_exp, d_jmoe_grp_cnt, d_jmoe_grp_slots,
                            d_jmoe_num_grps, ctr_dn,
                            d_pk, d_sc, d_jmoe_down_slot_bf16, dn_N, dn_K);
                    } else {
                        ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(fp4_grid)), dim3(128u), 0u,
                            k_ds41_nvfp4_pair_swiglu_grouped,
                            d_x_norm_bf16, d_jmoe_grp_exp, d_jmoe_grp_cnt, d_jmoe_grp_slots,
                            d_jmoe_num_grps, ctr_gu,
                            g_pk, g_sc, g_gm, u_pk, u_sc, u_gm, d_jmoe_mid_bf16,
                            gu_N, gu_K, static_cast<int>(top_k), kSwiGluClamp);
                        ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(fp4_grid)), dim3(128u), 0u,
                            k_ds41_nvfp4_down_grouped,
                            d_jmoe_mid_bf16, d_jmoe_grp_exp, d_jmoe_grp_cnt, d_jmoe_grp_slots,
                            d_jmoe_num_grps, ctr_dn,
                            d_pk, d_sc, d_gm, d_jmoe_down_slot_bf16, dn_N, dn_K);
                    }
                    const dim3 cgrid(((D >> 3u) + 255u) / 256u, M);
                    ds41_rt_pdl(e->stream, cgrid, dim3(256u), 0u, k_ds41_moe_combine_bf16,
                        d_jmoe_down_slot_bf16, static_cast<const int32_t*>(nullptr),
                        moe_sc.d_top_ids, moe_sc.d_top_w, d_branch_bf16,
                        static_cast<int>(M), static_cast<int>(D), static_cast<int>(top_k),
                        static_cast<int>(ep_start), static_cast<int>(ep_end), L.has_shared_expert);
                    e->cur_launches += 4u;
                }
            } else {
                const int e_loc   = static_cast<int>(ep_end - ep_start);
                const int gu_Kpad = (gu_K + 127) & ~127;
                const int dn_Kpad = (dn_K + 127) & ~127;
                static const bool pf_mxfp4_v2_on = ds41_parse_bool_env("BE_DS41_PF_MXFP4_V2", true);
                const bool use_pf_v2 = (!is_nv && pf_mxfp4_v2_on && ds41_sm_major() >= 12 &&
                                        (gu_N & 63) == 0 && (gu_K & 31) == 0 &&
                                        (dn_N & 63) == 0 && (dn_K & 31) == 0);
                if (use_pf_v2) {
                    const int gu_nb = (gu_N + 63) / 64;
                    const int dn_nb = (dn_N + 127) / 128;
                    const int pf_b0 = sms * 4;
                    const int pf_b1 = sms * 3;
                    const int pf_b2 = sms * 2;
                    const int pf_b3 = sms;
                    ds41_rt_pdl(e->stream, dim3(1u), dim3(256u), 0u, k_ds41_pf_sort_and_tile_b4,
                        moe_sc.d_top_ids, d_jmoe_exp_offs, d_jmoe_sorted_slots, d_jmoe_inv_sorted_pos,
                        d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                        routes, static_cast<int>(ep_start), static_cast<int>(ep_end), gu_nb, gu_nb, gu_nb, gu_nb);
                    const size_t x_blks = static_cast<size_t>(M) * static_cast<size_t>(gu_Kpad >> 5);
                    ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>((x_blks + 7ULL) / 8ULL)), dim3(256u), 0u,
                        k_ds41_pf_prep_bf16_to_mxfp4,
                        d_x_norm_bf16, d_jmoe_pf_x_fp8, d_jmoe_pf_x_sc_u8, static_cast<int>(M), gu_K, gu_Kpad);
                    ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(pf_b0)), dim3(256u), 0u,
                        k_ds41_mxfp4_pf_k64_v2<32, true>,
                        d_jmoe_pf_x_fp8, d_jmoe_pf_x_sc_u8, d_jmoe_sorted_slots, d_jmoe_tile_meta,
                        d_jmoe_num_tiles, d_jmoe_tile_ctr, g_pk, g_sc, u_pk, u_sc,
                        static_cast<__nv_bfloat16*>(nullptr), d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8,
                        gu_N, dn_Kpad, gu_K, gu_Kpad, static_cast<int>(top_k), kSwiGluClamp, 0);
                    ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(pf_b1)), dim3(256u), 0u,
                        k_ds41_mxfp4_pf_k64_v2<64, true>,
                        d_jmoe_pf_x_fp8, d_jmoe_pf_x_sc_u8, d_jmoe_sorted_slots, d_jmoe_tile_meta,
                        d_jmoe_num_tiles, d_jmoe_tile_ctr, g_pk, g_sc, u_pk, u_sc,
                        static_cast<__nv_bfloat16*>(nullptr), d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8,
                        gu_N, dn_Kpad, gu_K, gu_Kpad, static_cast<int>(top_k), kSwiGluClamp, 1);
                    ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(pf_b2)), dim3(256u), 0u,
                        k_ds41_mxfp4_pf_k64_v2<128, true>,
                        d_jmoe_pf_x_fp8, d_jmoe_pf_x_sc_u8, d_jmoe_sorted_slots, d_jmoe_tile_meta,
                        d_jmoe_num_tiles, d_jmoe_tile_ctr, g_pk, g_sc, u_pk, u_sc,
                        static_cast<__nv_bfloat16*>(nullptr), d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8,
                        gu_N, dn_Kpad, gu_K, gu_Kpad, static_cast<int>(top_k), kSwiGluClamp, 2);
                    ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(pf_b3)), dim3(512u), 0u,
                        k_ds41_mxfp4_pf_k64_bm256_v2<true>,
                        d_jmoe_pf_x_fp8, d_jmoe_pf_x_sc_u8, d_jmoe_sorted_slots, d_jmoe_tile_meta,
                        d_jmoe_num_tiles, d_jmoe_tile_ctr, g_pk, g_sc, u_pk, u_sc,
                        static_cast<__nv_bfloat16*>(nullptr), d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8,
                        gu_N, dn_Kpad, gu_K, gu_Kpad, static_cast<int>(top_k), kSwiGluClamp, 3);

                    ds41_rt_pdl(e->stream, dim3(1u), dim3(256u), 0u, k_ds41_pf_build_tiles_b4,
                        d_jmoe_exp_offs, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                        e_loc, dn_nb, dn_nb, dn_nb, dn_nb);
                    /* Store Down outputs as MXFP8 (1.03125 B/elem vs 2 B/elem BF16 -> 2x less DRAM traffic!) */
                    uint8_t* dn_fp8_out = reinterpret_cast<uint8_t*>(d_jmoe_down_slot_bf16);
                    uint8_t* dn_sc_out  = dn_fp8_out + static_cast<size_t>(routes) * static_cast<size_t>(dn_N);
                    ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(pf_b0)), dim3(256u), 0u,
                        k_ds41_mxfp4_pf_k64_v2<32, false>,
                        d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8, d_jmoe_sorted_slots, d_jmoe_tile_meta,
                        d_jmoe_num_tiles, d_jmoe_tile_ctr, d_pk, d_sc,
                        static_cast<const uint8_t*>(nullptr), static_cast<const uint8_t*>(nullptr),
                        static_cast<__nv_bfloat16*>(nullptr), dn_fp8_out, dn_sc_out,
                        dn_N, dn_N, dn_K, dn_Kpad, static_cast<int>(top_k), 0.0f, 0);
                    ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(pf_b1)), dim3(256u), 0u,
                        k_ds41_mxfp4_pf_k64_v2<64, false>,
                        d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8, d_jmoe_sorted_slots, d_jmoe_tile_meta,
                        d_jmoe_num_tiles, d_jmoe_tile_ctr, d_pk, d_sc,
                        static_cast<const uint8_t*>(nullptr), static_cast<const uint8_t*>(nullptr),
                        static_cast<__nv_bfloat16*>(nullptr), dn_fp8_out, dn_sc_out,
                        dn_N, dn_N, dn_K, dn_Kpad, static_cast<int>(top_k), 0.0f, 1);
                    ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(pf_b2)), dim3(256u), 0u,
                        k_ds41_mxfp4_pf_k64_v2<128, false>,
                        d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8, d_jmoe_sorted_slots, d_jmoe_tile_meta,
                        d_jmoe_num_tiles, d_jmoe_tile_ctr, d_pk, d_sc,
                        static_cast<const uint8_t*>(nullptr), static_cast<const uint8_t*>(nullptr),
                        static_cast<__nv_bfloat16*>(nullptr), dn_fp8_out, dn_sc_out,
                        dn_N, dn_N, dn_K, dn_Kpad, static_cast<int>(top_k), 0.0f, 2);
                    ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(pf_b3)), dim3(512u), 0u,
                        k_ds41_mxfp4_pf_k64_bm256_v2<false>,
                        d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8, d_jmoe_sorted_slots, d_jmoe_tile_meta,
                        d_jmoe_num_tiles, d_jmoe_tile_ctr, d_pk, d_sc,
                        static_cast<const uint8_t*>(nullptr), static_cast<const uint8_t*>(nullptr),
                        static_cast<__nv_bfloat16*>(nullptr), dn_fp8_out, dn_sc_out,
                        dn_N, dn_N, dn_K, dn_Kpad, static_cast<int>(top_k), 0.0f, 3);
                    const dim3 cgrid(((D >> 3u) + 255u) / 256u, M);
                    ds41_rt_pdl(e->stream, cgrid, dim3(256u), 0u, k_ds41_moe_combine_mxfp8,
                        dn_fp8_out, dn_sc_out, d_jmoe_inv_sorted_pos,
                        moe_sc.d_top_ids, moe_sc.d_top_w, d_branch_bf16,
                        static_cast<int>(M), static_cast<int>(D), static_cast<int>(top_k),
                        static_cast<int>(ep_start), static_cast<int>(ep_end), L.has_shared_expert);
                    e->cur_launches += 12u;
                } else {
                const int gu_nb0  = (gu_N + 63) / 64;
                const int gu_nb1  = gu_nb0;
                const int gu_nb2  = gu_nb0;
                const int dn_nb0  = (dn_N + 63) / 64;
                const int dn_nb1  = is_nv ? dn_nb0 : ((dn_N + 127) / 128);
                const int dn_nb2  = dn_nb0;
                const int pf_b0   = sms * 3;
                const int pf_b1   = sms * 2;
                const int pf_b2   = sms * 2;

                ds41_rt_pdl(e->stream, dim3(1u), dim3(256u), 0u, k_ds41_pf_sort_and_tile_b3,
                    moe_sc.d_top_ids, d_jmoe_exp_offs, d_jmoe_sorted_slots, d_jmoe_inv_sorted_pos,
                    d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                    routes, static_cast<int>(ep_start), static_cast<int>(ep_end), gu_nb0, gu_nb1, gu_nb2);

                if (!is_nv) {
                    const size_t x_blks = static_cast<size_t>(M) * static_cast<size_t>(gu_Kpad >> 5);
                    ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>((x_blks + 7ULL) / 8ULL)), dim3(256u), 0u,
                        k_ds41_pf_prep_bf16_to_mxfp4,
                        d_x_norm_bf16, d_jmoe_pf_x_fp8, d_jmoe_pf_x_sc_u8, static_cast<int>(M), gu_K, gu_Kpad);
                    ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(pf_b0)), dim3(256u), 0u,
                        k_ds41_mxfp4_pf_tc<true, 32, 64>,
                        d_jmoe_pf_x_fp8, d_jmoe_pf_x_sc_u8, d_jmoe_sorted_slots, d_jmoe_tile_meta,
                        d_jmoe_num_tiles, d_jmoe_tile_ctr, g_pk, g_sc, u_pk, u_sc, d_jmoe_mid_bf16,
                        gu_N, gu_K, gu_Kpad, static_cast<int>(top_k), kSwiGluClamp, false, 0);
                    ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(pf_b1)), dim3(256u), 0u,
                        k_ds41_mxfp4_pf_tc<true, 64, 64>,
                        d_jmoe_pf_x_fp8, d_jmoe_pf_x_sc_u8, d_jmoe_sorted_slots, d_jmoe_tile_meta,
                        d_jmoe_num_tiles, d_jmoe_tile_ctr, g_pk, g_sc, u_pk, u_sc, d_jmoe_mid_bf16,
                        gu_N, gu_K, gu_Kpad, static_cast<int>(top_k), kSwiGluClamp, false, 1);
                    ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(pf_b2)), dim3(256u), 0u,
                        k_ds41_mxfp4_pf_tc<true, 128, 64>,
                        d_jmoe_pf_x_fp8, d_jmoe_pf_x_sc_u8, d_jmoe_sorted_slots, d_jmoe_tile_meta,
                        d_jmoe_num_tiles, d_jmoe_tile_ctr, g_pk, g_sc, u_pk, u_sc, d_jmoe_mid_bf16,
                        gu_N, gu_K, gu_Kpad, static_cast<int>(top_k), kSwiGluClamp, false, 2);

                    ds41_rt_pdl(e->stream, dim3(1u), dim3(256u), 0u, k_ds41_pf_build_tiles_b3,
                        d_jmoe_exp_offs, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                        e_loc, dn_nb0, dn_nb1, dn_nb2);

                    const size_t m_blks = static_cast<size_t>(routes) * static_cast<size_t>(dn_Kpad >> 5);
                    ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>((m_blks + 7ULL) / 8ULL)), dim3(256u), 0u,
                        k_ds41_pf_prep_bf16_to_mxfp4,
                        d_jmoe_mid_bf16, d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8, routes, dn_K, dn_Kpad);
                    ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(pf_b0)), dim3(256u), 0u,
                        k_ds41_mxfp4_pf_tc<false, 32, 64>,
                        d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8, d_jmoe_sorted_slots, d_jmoe_tile_meta,
                        d_jmoe_num_tiles, d_jmoe_tile_ctr, d_pk, d_sc,
                        static_cast<const uint8_t*>(nullptr), static_cast<const uint8_t*>(nullptr),
                        d_jmoe_down_slot_bf16, dn_N, dn_K, dn_Kpad, static_cast<int>(top_k), 0.0f, true, 0);
                    ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(pf_b1)), dim3(256u), 0u,
                        k_ds41_mxfp4_pf_tc<false, 64, 128>,
                        d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8, d_jmoe_sorted_slots, d_jmoe_tile_meta,
                        d_jmoe_num_tiles, d_jmoe_tile_ctr, d_pk, d_sc,
                        static_cast<const uint8_t*>(nullptr), static_cast<const uint8_t*>(nullptr),
                        d_jmoe_down_slot_bf16, dn_N, dn_K, dn_Kpad, static_cast<int>(top_k), 0.0f, true, 1);
                    ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(pf_b2)), dim3(256u), 0u,
                        k_ds41_mxfp4_pf_tc<false, 128, 64>,
                        d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8, d_jmoe_sorted_slots, d_jmoe_tile_meta,
                        d_jmoe_num_tiles, d_jmoe_tile_ctr, d_pk, d_sc,
                        static_cast<const uint8_t*>(nullptr), static_cast<const uint8_t*>(nullptr),
                        d_jmoe_down_slot_bf16, dn_N, dn_K, dn_Kpad, static_cast<int>(top_k), 0.0f, true, 2);
                } else {
                    ds41_rt_pdl(e->stream, dim3(M), dim3(256u), 0u, k_ds41_pf_prep_bf16_to_nvfp4,
                        d_x_norm_bf16, d_jmoe_pf_x_fp8, d_jmoe_pf_x_sc_u8, d_jmoe_pf_x_gsc,
                        static_cast<int>(M), gu_K, gu_Kpad);
                    ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(pf_b0)), dim3(256u), 0u,
                        k_ds41_nvfp4_pf_tc<true, 32, 64>,
                        d_jmoe_pf_x_fp8, d_jmoe_pf_x_sc_u8, d_jmoe_pf_x_gsc, d_jmoe_sorted_slots, d_jmoe_tile_meta,
                        d_jmoe_num_tiles, d_jmoe_tile_ctr, g_pk, g_sc, g_gm, u_pk, u_sc, u_gm, d_jmoe_mid_bf16,
                        gu_N, gu_K, gu_Kpad, static_cast<int>(top_k), kSwiGluClamp, false, 0);
                    ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(pf_b1)), dim3(256u), 0u,
                        k_ds41_nvfp4_pf_tc<true, 64, 64>,
                        d_jmoe_pf_x_fp8, d_jmoe_pf_x_sc_u8, d_jmoe_pf_x_gsc, d_jmoe_sorted_slots, d_jmoe_tile_meta,
                        d_jmoe_num_tiles, d_jmoe_tile_ctr, g_pk, g_sc, g_gm, u_pk, u_sc, u_gm, d_jmoe_mid_bf16,
                        gu_N, gu_K, gu_Kpad, static_cast<int>(top_k), kSwiGluClamp, false, 1);
                    ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(pf_b2)), dim3(256u), 0u,
                        k_ds41_nvfp4_pf_tc<true, 128, 64>,
                        d_jmoe_pf_x_fp8, d_jmoe_pf_x_sc_u8, d_jmoe_pf_x_gsc, d_jmoe_sorted_slots, d_jmoe_tile_meta,
                        d_jmoe_num_tiles, d_jmoe_tile_ctr, g_pk, g_sc, g_gm, u_pk, u_sc, u_gm, d_jmoe_mid_bf16,
                        gu_N, gu_K, gu_Kpad, static_cast<int>(top_k), kSwiGluClamp, false, 2);

                    ds41_rt_pdl(e->stream, dim3(1u), dim3(256u), 0u, k_ds41_pf_build_tiles_b3,
                        d_jmoe_exp_offs, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                        e_loc, dn_nb0, dn_nb1, dn_nb2);

                    ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(routes)), dim3(256u), 0u,
                        k_ds41_pf_prep_bf16_to_nvfp4,
                        d_jmoe_mid_bf16, d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8, d_jmoe_pf_mid_gsc,
                        routes, dn_K, dn_Kpad);
                    ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(pf_b0)), dim3(256u), 0u,
                        k_ds41_nvfp4_pf_tc<false, 32, 64>,
                        d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8, d_jmoe_pf_mid_gsc, d_jmoe_sorted_slots, d_jmoe_tile_meta,
                        d_jmoe_num_tiles, d_jmoe_tile_ctr, d_pk, d_sc, d_gm,
                        static_cast<const uint8_t*>(nullptr), static_cast<const uint8_t*>(nullptr), static_cast<const float*>(nullptr),
                        d_jmoe_down_slot_bf16, dn_N, dn_K, dn_Kpad, static_cast<int>(top_k), 0.0f, true, 0);
                    ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(pf_b1)), dim3(256u), 0u,
                        k_ds41_nvfp4_pf_tc<false, 64, 64>,
                        d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8, d_jmoe_pf_mid_gsc, d_jmoe_sorted_slots, d_jmoe_tile_meta,
                        d_jmoe_num_tiles, d_jmoe_tile_ctr, d_pk, d_sc, d_gm,
                        static_cast<const uint8_t*>(nullptr), static_cast<const uint8_t*>(nullptr), static_cast<const float*>(nullptr),
                        d_jmoe_down_slot_bf16, dn_N, dn_K, dn_Kpad, static_cast<int>(top_k), 0.0f, true, 1);
                    ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(pf_b2)), dim3(256u), 0u,
                        k_ds41_nvfp4_pf_tc<false, 128, 64>,
                        d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8, d_jmoe_pf_mid_gsc, d_jmoe_sorted_slots, d_jmoe_tile_meta,
                        d_jmoe_num_tiles, d_jmoe_tile_ctr, d_pk, d_sc, d_gm,
                        static_cast<const uint8_t*>(nullptr), static_cast<const uint8_t*>(nullptr), static_cast<const float*>(nullptr),
                        d_jmoe_down_slot_bf16, dn_N, dn_K, dn_Kpad, static_cast<int>(top_k), 0.0f, true, 2);
                }
                const dim3 cgrid(((D >> 3u) + 255u) / 256u, M);
                ds41_rt_pdl(e->stream, cgrid, dim3(256u), 0u, k_ds41_moe_combine_bf16,
                    d_jmoe_down_slot_bf16, d_jmoe_inv_sorted_pos,
                    moe_sc.d_top_ids, moe_sc.d_top_w, d_branch_bf16,
                    static_cast<int>(M), static_cast<int>(D), static_cast<int>(top_k),
                    static_cast<int>(ep_start), static_cast<int>(ep_end), L.has_shared_expert);
                e->cur_launches += 11u;
                }
            }
        } else if (run_fast_jmoe) {
            /* Wave 26A Roofline-Saturated Direct-Grid JANGT/JANGH2 MoE (ZERO F32 roundtrips, 0-ULP M=1..16!) */
            const int sms    = ds41_device_sm_count();
            const int routes = static_cast<int>(M * top_k);
            const auto& gp   = L.exp_gate;
            const auto& up   = L.exp_up;
            const auto& dp   = L.exp_down;
            const bool gu_has_out = L.gu_has_active_outliers && (gp.O > 0u && gp.d_ocol != nullptr && gp.d_b != nullptr);
            const bool dn_has_out = L.dn_has_active_outliers && (dp.O > 0u && dp.d_ocol != nullptr && dp.d_b != nullptr);
            const bool gu_per_rt  = (gp.d_cs != nullptr) || gu_has_out;
            const int  gu_O_eff   = gu_has_out ? static_cast<int>(gp.O) : 0;
            const int  dn_O_eff   = dn_has_out ? static_cast<int>(dp.O) : 0;

            if (M <= 16u) {
                if ((ep_end - ep_start) <= static_cast<uint32_t>(kNumRoutedExperts) && routes <= 16 * kMoeTopK) {
                    bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(1), dim3(256), 0, k_ds41_moe_router_topk_group_m16,
                        e->d_moe_grp_logits, L.d_router_bias,
                        use_vl_router ? L.d_router_bias_vl : nullptr,
                        use_vl_router ? d_is_img_eff : nullptr,
                        moe_sc.d_top_ids, moe_sc.d_top_w,
                        d_jmoe_grp_exp, d_jmoe_grp_cnt, d_jmoe_grp_slots,
                        d_jmoe_num_grps, d_jmoe_tile_ctr,
                        static_cast<int>(M), static_cast<int>(num_experts), static_cast<int>(top_k),
                        routed_scale, static_cast<int>(ep_start), static_cast<int>(ep_end));
                    e->cur_launches++;
                } else {
                    launch_ds41_moe_router_topk(
                        e->d_moe_grp_logits, L.d_router_bias,
                        use_vl_router ? L.d_router_bias_vl : nullptr,
                        use_vl_router ? d_is_img_eff : nullptr,
                        moe_sc.d_top_ids, moe_sc.d_top_w,
                        static_cast<int>(M), static_cast<int>(num_experts), static_cast<int>(top_k),
                        routed_scale, e->stream);
                    bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(1), dim3(256), 0, k_ds41_moe_group_m16,
                        moe_sc.d_top_ids, d_jmoe_grp_exp, d_jmoe_grp_cnt, d_jmoe_grp_slots,
                        d_jmoe_num_grps, d_jmoe_tile_ctr, routes,
                        static_cast<int>(ep_start), static_cast<int>(ep_end));
                    e->cur_launches += 2u;
                }

                __half2* const d_x_fp16_h2   = reinterpret_cast<__half2*>(d_jmoe_x_h2);
                __half2* const d_mid_fp16_h2 = reinterpret_cast<__half2*>(d_jmoe_mid_h2);

                const int x_rot_rows = gu_per_rt ? routes : static_cast<int>(M);
                const bool pre_gu_o  = gu_has_out && gu_per_rt && (gp.O >= 1u && gp.O <= 4u);
                const float g_b0     = -gp.jp.mu0 * gp.jp.inv_sd0;
                const float g_b1     = -gp.jp.mu1 * gp.jp.inv_sd1;
                if (gp.K <= 1152u) {
                    bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(x_rot_rows), dim3(288), 0, k_ds41_jangt_prep_x_fp16<9, 1>, 
                        d_x_norm_bf16, gp.d_su, gp.d_cs, gu_has_out ? gp.d_ocol : nullptr, pre_gu_o ? up.d_ocol : nullptr,
                        moe_sc.d_top_ids, d_x_fp16_h2, d_jmoe_x_sc, d_jmoe_x_bias,
                        pre_gu_o ? d_jmoe_xout_g : nullptr, pre_gu_o ? d_jmoe_xout_u : nullptr,
                        gp.jp.inv_sd0, gp.jp.inv_sd1, g_b0, g_b1,
                        static_cast<int>(gp.K), x_rot_rows, static_cast<int>(top_k), gu_O_eff,
                        static_cast<int>(ep_start), static_cast<int>(ep_end), gu_per_rt, false);
                } else if (gp.K <= 2304u) {
                    bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(x_rot_rows), dim3(288), 0, k_ds41_jangt_prep_x_fp16<9, 2>, 
                        d_x_norm_bf16, gp.d_su, gp.d_cs, gu_has_out ? gp.d_ocol : nullptr, pre_gu_o ? up.d_ocol : nullptr,
                        moe_sc.d_top_ids, d_x_fp16_h2, d_jmoe_x_sc, d_jmoe_x_bias,
                        pre_gu_o ? d_jmoe_xout_g : nullptr, pre_gu_o ? d_jmoe_xout_u : nullptr,
                        gp.jp.inv_sd0, gp.jp.inv_sd1, g_b0, g_b1,
                        static_cast<int>(gp.K), x_rot_rows, static_cast<int>(top_k), gu_O_eff,
                        static_cast<int>(ep_start), static_cast<int>(ep_end), gu_per_rt, false);
                } else {
                    bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(x_rot_rows), dim3(256), 0, k_ds41_jangt_prep_x_fp16<8, 5>, 
                        d_x_norm_bf16, gp.d_su, gp.d_cs, gu_has_out ? gp.d_ocol : nullptr, pre_gu_o ? up.d_ocol : nullptr,
                        moe_sc.d_top_ids, d_x_fp16_h2, d_jmoe_x_sc, d_jmoe_x_bias,
                        pre_gu_o ? d_jmoe_xout_g : nullptr, pre_gu_o ? d_jmoe_xout_u : nullptr,
                        gp.jp.inv_sd0, gp.jp.inv_sd1, g_b0, g_b1,
                        static_cast<int>(gp.K), x_rot_rows, static_cast<int>(top_k), gu_O_eff,
                        static_cast<int>(ep_start), static_cast<int>(ep_end), gu_per_rt, false);
                }
                e->cur_launches++;

                const dim3 gu_grid((gp.N + 3u) / 4u, static_cast<unsigned>(routes));
                const auto* g_pk  = reinterpret_cast<const uint32_t*>(gp.d_w);
                const auto* g_sc  = reinterpret_cast<const float*>(gp.d_s);
                const auto* g_wo  = reinterpret_cast<const __half*>(gp.d_b);
                const auto* u_pk  = reinterpret_cast<const uint32_t*>(up.d_w);
                const auto* u_sc  = reinterpret_cast<const float*>(up.d_s);
                const auto* u_wo  = reinterpret_cast<const __half*>(up.d_b);
                const int gu_w    = static_cast<int>(gp.eff_wpr());
                auto launch_pair = [&](auto has_out_tag, auto m1_tag) {
                    constexpr bool HO = decltype(has_out_tag)::value;
                    constexpr bool M1 = decltype(m1_tag)::value;
                    switch (gp.jp.b2) {
                        case 2u: bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, gu_grid, dim3(64), 0, k_ds41_jangt_pair_swiglu_grouped_v2< 8, 2,  4,  6,  590428815u, HO, M1>, 
                            d_x_fp16_h2, d_jmoe_x_sc, d_jmoe_x_bias, d_x_norm_bf16, pre_gu_o ? d_jmoe_xout_g : nullptr, pre_gu_o ? d_jmoe_xout_u : nullptr,
                            d_jmoe_grp_exp, d_jmoe_grp_cnt, d_jmoe_grp_slots, d_jmoe_num_grps,
                            g_pk, g_sc, gu_has_out ? gp.d_ocol : nullptr, g_wo, u_pk, u_sc, gu_has_out ? up.d_ocol : nullptr, u_wo,
                            d_jmoe_mid_bf16, static_cast<int>(gp.N), static_cast<int>(gp.K), gu_w, static_cast<int>(top_k), gu_O_eff, kSwiGluClamp, gu_per_rt); break;
                        case 3u: bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, gu_grid, dim3(64), 0, k_ds41_jangt_pair_swiglu_grouped_v2<12, 2,  6,  8, 2124823417u, HO, M1>, 
                            d_x_fp16_h2, d_jmoe_x_sc, d_jmoe_x_bias, d_x_norm_bf16, pre_gu_o ? d_jmoe_xout_g : nullptr, pre_gu_o ? d_jmoe_xout_u : nullptr,
                            d_jmoe_grp_exp, d_jmoe_grp_cnt, d_jmoe_grp_slots, d_jmoe_num_grps,
                            g_pk, g_sc, gu_has_out ? gp.d_ocol : nullptr, g_wo, u_pk, u_sc, gu_has_out ? up.d_ocol : nullptr, u_wo,
                            d_jmoe_mid_bf16, static_cast<int>(gp.N), static_cast<int>(gp.K), gu_w, static_cast<int>(top_k), gu_O_eff, kSwiGluClamp, gu_per_rt); break;
                        case 4u: bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, gu_grid, dim3(64), 0, k_ds41_jangt_pair_swiglu_grouped_v2<16, 4,  8, 12,  636231159u, HO, M1>, 
                            d_x_fp16_h2, d_jmoe_x_sc, d_jmoe_x_bias, d_x_norm_bf16, pre_gu_o ? d_jmoe_xout_g : nullptr, pre_gu_o ? d_jmoe_xout_u : nullptr,
                            d_jmoe_grp_exp, d_jmoe_grp_cnt, d_jmoe_grp_slots, d_jmoe_num_grps,
                            g_pk, g_sc, gu_has_out ? gp.d_ocol : nullptr, g_wo, u_pk, u_sc, gu_has_out ? up.d_ocol : nullptr, u_wo,
                            d_jmoe_mid_bf16, static_cast<int>(gp.N), static_cast<int>(gp.K), gu_w, static_cast<int>(top_k), gu_O_eff, kSwiGluClamp, gu_per_rt); break;
                        case 5u: bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, gu_grid, dim3(64), 0, k_ds41_jangt_pair_swiglu_grouped_v2<20, 4, 10, 14,  636231159u, HO, M1>, 
                            d_x_fp16_h2, d_jmoe_x_sc, d_jmoe_x_bias, d_x_norm_bf16, pre_gu_o ? d_jmoe_xout_g : nullptr, pre_gu_o ? d_jmoe_xout_u : nullptr,
                            d_jmoe_grp_exp, d_jmoe_grp_cnt, d_jmoe_grp_slots, d_jmoe_num_grps,
                            g_pk, g_sc, gu_has_out ? gp.d_ocol : nullptr, g_wo, u_pk, u_sc, gu_has_out ? up.d_ocol : nullptr, u_wo,
                            d_jmoe_mid_bf16, static_cast<int>(gp.N), static_cast<int>(gp.K), gu_w, static_cast<int>(top_k), gu_O_eff, kSwiGluClamp, gu_per_rt); break;
                        default: bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, gu_grid, dim3(64), 0, k_ds41_jangt_pair_swiglu_grouped_v2<24, 6, 12, 18,  668265263u, HO, M1>, 
                            d_x_fp16_h2, d_jmoe_x_sc, d_jmoe_x_bias, d_x_norm_bf16, pre_gu_o ? d_jmoe_xout_g : nullptr, pre_gu_o ? d_jmoe_xout_u : nullptr,
                            d_jmoe_grp_exp, d_jmoe_grp_cnt, d_jmoe_grp_slots, d_jmoe_num_grps,
                            g_pk, g_sc, gu_has_out ? gp.d_ocol : nullptr, g_wo, u_pk, u_sc, gu_has_out ? up.d_ocol : nullptr, u_wo,
                            d_jmoe_mid_bf16, static_cast<int>(gp.N), static_cast<int>(gp.K), gu_w, static_cast<int>(top_k), gu_O_eff, kSwiGluClamp, gu_per_rt); break;
                    }
                };
                if (M == 1u) {
                    if (gu_has_out) launch_pair(std::true_type{}, std::true_type{});
                    else            launch_pair(std::false_type{}, std::true_type{});
                } else {
                    if (gu_has_out) launch_pair(std::true_type{}, std::false_type{});
                    else            launch_pair(std::false_type{}, std::false_type{});
                }
                e->cur_launches++;

                if (dp.kind == bloodengine::spark::moe3d::MOE3D_JANGT) {
                    const bool pre_dn_o   = dn_has_out && (dp.O >= 1u && dp.O <= 4u);
                    const float d_b0      = -dp.jp.mu0 * dp.jp.inv_sd0;
                    const float d_b1      = -dp.jp.mu1 * dp.jp.inv_sd1;
                    if (dp.K <= 1152u) {
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(routes), dim3(288), 0, k_ds41_jangt_prep_x_fp16<9, 1>, 
                            d_jmoe_mid_bf16, dp.d_su, dp.d_cs, dn_has_out ? dp.d_ocol : nullptr, nullptr, moe_sc.d_top_ids,
                            d_mid_fp16_h2, d_jmoe_mid_sc, d_jmoe_mid_bias, pre_dn_o ? d_jmoe_xout_dn : nullptr, nullptr,
                            dp.jp.inv_sd0, dp.jp.inv_sd1, d_b0, d_b1,
                            static_cast<int>(dp.K), routes, static_cast<int>(top_k), dn_O_eff,
                            static_cast<int>(ep_start), static_cast<int>(ep_end), true, true);
                    } else {
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(routes), dim3(288), 0, k_ds41_jangt_prep_x_fp16<9, 2>, 
                            d_jmoe_mid_bf16, dp.d_su, dp.d_cs, dn_has_out ? dp.d_ocol : nullptr, nullptr, moe_sc.d_top_ids,
                            d_mid_fp16_h2, d_jmoe_mid_sc, d_jmoe_mid_bias, pre_dn_o ? d_jmoe_xout_dn : nullptr, nullptr,
                            dp.jp.inv_sd0, dp.jp.inv_sd1, d_b0, d_b1,
                            static_cast<int>(dp.K), routes, static_cast<int>(top_k), dn_O_eff,
                            static_cast<int>(ep_start), static_cast<int>(ep_end), true, true);
                    }
                    const dim3 dn_grid((dp.N + 15u) / 16u, static_cast<unsigned>(routes));
                    const auto* d_pk      = reinterpret_cast<const uint32_t*>(dp.d_w);
                    const auto* d_sc      = reinterpret_cast<const float*>(dp.d_s);
                    const auto* d_wo      = reinterpret_cast<const __half*>(dp.d_b);
                    const int dn_w        = static_cast<int>(dp.eff_wpr());
                    auto launch_dn = [&](auto has_out_tag, auto m1_tag) {
                        constexpr bool HO = decltype(has_out_tag)::value;
                        constexpr bool M1 = decltype(m1_tag)::value;
                        switch (dp.jp.b2) {
                            case 2u: bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dn_grid, dim3(64), 0, k_ds41_jangt_down_grouped_v2< 8, 2,  4,  6,  590428815u, HO, M1>, 
                                d_mid_fp16_h2, d_jmoe_mid_sc, d_jmoe_mid_bias, d_jmoe_mid_bf16, pre_dn_o ? d_jmoe_xout_dn : nullptr,
                                d_jmoe_grp_exp, d_jmoe_grp_cnt, d_jmoe_grp_slots, d_jmoe_num_grps,
                                d_pk, d_sc, dn_has_out ? dp.d_ocol : nullptr, d_wo, d_jmoe_down_slot_bf16,
                                static_cast<int>(dp.N), static_cast<int>(dp.K), dn_w, dn_O_eff); break;
                            case 3u: bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dn_grid, dim3(64), 0, k_ds41_jangt_down_grouped_v2<12, 2,  6,  8, 2124823417u, HO, M1>, 
                                d_mid_fp16_h2, d_jmoe_mid_sc, d_jmoe_mid_bias, d_jmoe_mid_bf16, pre_dn_o ? d_jmoe_xout_dn : nullptr,
                                d_jmoe_grp_exp, d_jmoe_grp_cnt, d_jmoe_grp_slots, d_jmoe_num_grps,
                                d_pk, d_sc, dn_has_out ? dp.d_ocol : nullptr, d_wo, d_jmoe_down_slot_bf16,
                                static_cast<int>(dp.N), static_cast<int>(dp.K), dn_w, dn_O_eff); break;
                            case 4u: bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dn_grid, dim3(64), 0, k_ds41_jangt_down_grouped_v2<16, 4,  8, 12,  636231159u, HO, M1>, 
                                d_mid_fp16_h2, d_jmoe_mid_sc, d_jmoe_mid_bias, d_jmoe_mid_bf16, pre_dn_o ? d_jmoe_xout_dn : nullptr,
                                d_jmoe_grp_exp, d_jmoe_grp_cnt, d_jmoe_grp_slots, d_jmoe_num_grps,
                                d_pk, d_sc, dn_has_out ? dp.d_ocol : nullptr, d_wo, d_jmoe_down_slot_bf16,
                                static_cast<int>(dp.N), static_cast<int>(dp.K), dn_w, dn_O_eff); break;
                            case 5u: bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dn_grid, dim3(64), 0, k_ds41_jangt_down_grouped_v2<20, 4, 10, 14,  636231159u, HO, M1>, 
                                d_mid_fp16_h2, d_jmoe_mid_sc, d_jmoe_mid_bias, d_jmoe_mid_bf16, pre_dn_o ? d_jmoe_xout_dn : nullptr,
                                d_jmoe_grp_exp, d_jmoe_grp_cnt, d_jmoe_grp_slots, d_jmoe_num_grps,
                                d_pk, d_sc, dn_has_out ? dp.d_ocol : nullptr, d_wo, d_jmoe_down_slot_bf16,
                                static_cast<int>(dp.N), static_cast<int>(dp.K), dn_w, dn_O_eff); break;
                            default: bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dn_grid, dim3(64), 0, k_ds41_jangt_down_grouped_v2<24, 6, 12, 18,  668265263u, HO, M1>, 
                                d_mid_fp16_h2, d_jmoe_mid_sc, d_jmoe_mid_bias, d_jmoe_mid_bf16, pre_dn_o ? d_jmoe_xout_dn : nullptr,
                                d_jmoe_grp_exp, d_jmoe_grp_cnt, d_jmoe_grp_slots, d_jmoe_num_grps,
                                d_pk, d_sc, dn_has_out ? dp.d_ocol : nullptr, d_wo, d_jmoe_down_slot_bf16,
                                static_cast<int>(dp.N), static_cast<int>(dp.K), dn_w, dn_O_eff); break;
                        }
                    };
                    if (M == 1u) {
                        if (dn_has_out) launch_dn(std::true_type{}, std::true_type{});
                        else            launch_dn(std::false_type{}, std::true_type{});
                    } else {
                        if (dn_has_out) launch_dn(std::true_type{}, std::false_type{});
                        else            launch_dn(std::false_type{}, std::false_type{});
                    }
                    e->cur_launches += 2u;
                } else {
                    if (dp.K <= 1152u) {
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(routes), dim3(288), 0, k_ds41_jangh_prep_x_fp16<4>, 
                            d_jmoe_mid_bf16, moe_sc.d_top_ids, d_mid_fp16_h2, d_jmoe_mid_sc,
                            static_cast<int>(dp.K), routes, static_cast<int>(ep_start), static_cast<int>(ep_end));
                    } else {
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(routes), dim3(288), 0, k_ds41_jangh_prep_x_fp16<8>, 
                            d_jmoe_mid_bf16, moe_sc.d_top_ids, d_mid_fp16_h2, d_jmoe_mid_sc,
                            static_cast<int>(dp.K), routes, static_cast<int>(ep_start), static_cast<int>(ep_end));
                    }
                    const dim3 jh_grid((dp.N + 15u) / 16u, static_cast<unsigned>(routes));
                    const auto* jh_pk = reinterpret_cast<const uint32_t*>(dp.d_w);
                    const auto* jh_sc = reinterpret_cast<const __half*>(dp.d_s);
                    auto launch_jh = [&](auto m1_tag) {
                        constexpr bool M1 = decltype(m1_tag)::value;
                        if (dp.bits == 2u) {
                            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, jh_grid, dim3(64), 0, k_ds41_jangh_down_grouped_v2<2, M1>, 
                                d_mid_fp16_h2, d_jmoe_mid_sc, d_jmoe_grp_exp, d_jmoe_grp_cnt, d_jmoe_grp_slots,
                                d_jmoe_num_grps, jh_pk, jh_sc, d_jmoe_down_slot_bf16,
                                static_cast<int>(dp.N), static_cast<int>(dp.K));
                        } else if (dp.bits == 3u) {
                            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, jh_grid, dim3(64), 0, k_ds41_jangh_down_grouped_v2<3, M1>, 
                                d_mid_fp16_h2, d_jmoe_mid_sc, d_jmoe_grp_exp, d_jmoe_grp_cnt, d_jmoe_grp_slots,
                                d_jmoe_num_grps, jh_pk, jh_sc, d_jmoe_down_slot_bf16,
                                static_cast<int>(dp.N), static_cast<int>(dp.K));
                        } else {
                            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, jh_grid, dim3(64), 0, k_ds41_jangh_down_grouped_v2<4, M1>, 
                                d_mid_fp16_h2, d_jmoe_mid_sc, d_jmoe_grp_exp, d_jmoe_grp_cnt, d_jmoe_grp_slots,
                                d_jmoe_num_grps, jh_pk, jh_sc, d_jmoe_down_slot_bf16,
                                static_cast<int>(dp.N), static_cast<int>(dp.K));
                        }
                    };
                    if (M == 1u) launch_jh(std::true_type{});
                    else         launch_jh(std::false_type{});
                    e->cur_launches += 2u;
                }

                const dim3 cgrid(((D >> 3u) + 255u) / 256u, M);
                bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(cgrid), dim3(256), 0, k_ds41_moe_combine_bf16, 
                    d_jmoe_down_slot_bf16, nullptr, moe_sc.d_top_ids, moe_sc.d_top_w, d_branch_bf16,
                    static_cast<int>(M), static_cast<int>(D), static_cast<int>(top_k),
                    static_cast<int>(ep_start), static_cast<int>(ep_end), L.has_shared_expert);
                e->cur_launches++;
            } else if (use_pf_fp4 && d_jmoe_pf_x_sc_u8 != nullptr && d_jmoe_pf_mid_sc_u8 != nullptr) {
                /* Phase 3 Blackwell 492.7-TFLOPS MXFP4 (`mma.m16n8k64.mxf4`) 3-Bucket Adaptive JANGT/JANGH2 MoE Prefill! */
                launch_ds41_moe_router_topk(
                    e->d_moe_grp_logits, L.d_router_bias,
                    use_vl_router ? L.d_router_bias_vl : nullptr,
                    use_vl_router ? d_is_img_eff : nullptr,
                    moe_sc.d_top_ids, moe_sc.d_top_w,
                    static_cast<int>(M), static_cast<int>(num_experts), static_cast<int>(top_k),
                    routed_scale, e->stream);
                e->cur_launches++;
                const int e_loc  = static_cast<int>(ep_end - ep_start);
                const int gu_nb0 = static_cast<int>((gp.N + 63u) / 64u);
                const int gu_nb1 = (gp.jp.b2 >= 5u) ? gu_nb0 : static_cast<int>((gp.N + 127u) / 128u);
                const int gu_nb2 = gu_nb0; /* BM=128, BN=64 -> <= 64 acc regs, 0 spills! */
                bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(1), dim3(256), 0, k_ds41_pf_sort_and_tile_b3, 
                    moe_sc.d_top_ids, d_jmoe_exp_offs, d_jmoe_sorted_slots, d_jmoe_inv_sorted_pos,
                    d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                    routes, static_cast<int>(ep_start), static_cast<int>(ep_end), gu_nb0, gu_nb1, gu_nb2);

                const int prep_rows   = gu_per_rt ? routes : static_cast<int>(M);
                const size_t n_blk128 = static_cast<size_t>(prep_rows) * static_cast<size_t>(gp.K >> 7u);
                bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>((n_blk128 + 7ULL) / 8ULL)), dim3(256), 0, k_ds41_pf_prep_jangt_fp4, 
                    d_x_norm_bf16, gp.d_su, gu_per_rt ? gp.d_cs : nullptr, gu_has_out ? gp.d_ocol : nullptr,
                    gu_per_rt ? moe_sc.d_top_ids : nullptr, gu_per_rt ? d_jmoe_sorted_slots : nullptr,
                    gu_per_rt ? d_jmoe_num_tiles : nullptr, d_jmoe_pf_x_fp8, d_jmoe_pf_x_sc_u8,
                    static_cast<int>(gp.K), prep_rows, gu_O_eff,
                    static_cast<int>(top_k), static_cast<int>(ep_start), gu_per_rt, false);
                e->cur_launches += 2u;

                const int pf_grid_b0 = sms * 4;
                const int pf_grid_b1 = sms * 3;
                const int pf_grid_b2 = sms * 2;
                const auto* g_pk = reinterpret_cast<const uint32_t*>(gp.d_w);
                const auto* g_sc = reinterpret_cast<const float*>(gp.d_s);
                const auto* g_wo = reinterpret_cast<const __half*>(gp.d_b);
                const auto* u_pk = reinterpret_cast<const uint32_t*>(up.d_w);
                const auto* u_sc = reinterpret_cast<const float*>(up.d_s);
                const auto* u_wo = reinterpret_cast<const __half*>(up.d_b);
                const int gu_w   = static_cast<int>(gp.eff_wpr());
                const float g_b0 = -gp.jp.mu0 * gp.jp.inv_sd0;
                const float g_b1 = -gp.jp.mu1 * gp.jp.inv_sd1;
                const int32_t* gu_goc = gu_has_out ? gp.d_ocol : nullptr;
                const int32_t* gu_uoc = gu_has_out ? up.d_ocol : nullptr;
                switch (gp.jp.b2) {
                    case 2u:
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b0), dim3(256), 0, k_ds41_jangt_pf_fp4_tc< 8, 2,  4,  6,  590428815u, true,  32,  64>, 
                            d_jmoe_pf_x_fp8, d_jmoe_pf_x_sc_u8, d_x_norm_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                            g_pk, g_sc, gu_goc, g_wo, u_pk, u_sc, gu_uoc, u_wo, d_jmoe_mid_bf16,
                            gp.jp.inv_sd0, gp.jp.inv_sd1, g_b0, g_b1, static_cast<int>(gp.N), static_cast<int>(gp.K), gu_w, static_cast<int>(top_k), gu_O_eff, kSwiGluClamp, gu_per_rt, 0);
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b1), dim3(256), 0, k_ds41_jangt_pf_fp4_tc< 8, 2,  4,  6,  590428815u, true,  64, 128>, 
                            d_jmoe_pf_x_fp8, d_jmoe_pf_x_sc_u8, d_x_norm_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                            g_pk, g_sc, gu_goc, g_wo, u_pk, u_sc, gu_uoc, u_wo, d_jmoe_mid_bf16,
                            gp.jp.inv_sd0, gp.jp.inv_sd1, g_b0, g_b1, static_cast<int>(gp.N), static_cast<int>(gp.K), gu_w, static_cast<int>(top_k), gu_O_eff, kSwiGluClamp, gu_per_rt, 1);
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b2), dim3(256), 0, k_ds41_jangt_pf_fp4_tc< 8, 2,  4,  6,  590428815u, true, 128,  64>, 
                            d_jmoe_pf_x_fp8, d_jmoe_pf_x_sc_u8, d_x_norm_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                            g_pk, g_sc, gu_goc, g_wo, u_pk, u_sc, gu_uoc, u_wo, d_jmoe_mid_bf16,
                            gp.jp.inv_sd0, gp.jp.inv_sd1, g_b0, g_b1, static_cast<int>(gp.N), static_cast<int>(gp.K), gu_w, static_cast<int>(top_k), gu_O_eff, kSwiGluClamp, gu_per_rt, 2);
                        break;
                    case 3u:
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b0), dim3(256), 0, k_ds41_jangt_pf_fp4_tc<12, 2,  6,  8, 2124823417u, true,  32,  64>, 
                            d_jmoe_pf_x_fp8, d_jmoe_pf_x_sc_u8, d_x_norm_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                            g_pk, g_sc, gu_goc, g_wo, u_pk, u_sc, gu_uoc, u_wo, d_jmoe_mid_bf16,
                            gp.jp.inv_sd0, gp.jp.inv_sd1, g_b0, g_b1, static_cast<int>(gp.N), static_cast<int>(gp.K), gu_w, static_cast<int>(top_k), gu_O_eff, kSwiGluClamp, gu_per_rt, 0);
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b1), dim3(256), 0, k_ds41_jangt_pf_fp4_tc<12, 2,  6,  8, 2124823417u, true,  64, 128>, 
                            d_jmoe_pf_x_fp8, d_jmoe_pf_x_sc_u8, d_x_norm_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                            g_pk, g_sc, gu_goc, g_wo, u_pk, u_sc, gu_uoc, u_wo, d_jmoe_mid_bf16,
                            gp.jp.inv_sd0, gp.jp.inv_sd1, g_b0, g_b1, static_cast<int>(gp.N), static_cast<int>(gp.K), gu_w, static_cast<int>(top_k), gu_O_eff, kSwiGluClamp, gu_per_rt, 1);
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b2), dim3(256), 0, k_ds41_jangt_pf_fp4_tc<12, 2,  6,  8, 2124823417u, true, 128,  64>, 
                            d_jmoe_pf_x_fp8, d_jmoe_pf_x_sc_u8, d_x_norm_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                            g_pk, g_sc, gu_goc, g_wo, u_pk, u_sc, gu_uoc, u_wo, d_jmoe_mid_bf16,
                            gp.jp.inv_sd0, gp.jp.inv_sd1, g_b0, g_b1, static_cast<int>(gp.N), static_cast<int>(gp.K), gu_w, static_cast<int>(top_k), gu_O_eff, kSwiGluClamp, gu_per_rt, 2);
                        break;
                    case 4u:
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b0), dim3(256), 0, k_ds41_jangt_pf_fp4_tc<16, 4,  8, 12,  636231159u, true,  32,  64>, 
                            d_jmoe_pf_x_fp8, d_jmoe_pf_x_sc_u8, d_x_norm_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                            g_pk, g_sc, gu_goc, g_wo, u_pk, u_sc, gu_uoc, u_wo, d_jmoe_mid_bf16,
                            gp.jp.inv_sd0, gp.jp.inv_sd1, g_b0, g_b1, static_cast<int>(gp.N), static_cast<int>(gp.K), gu_w, static_cast<int>(top_k), gu_O_eff, kSwiGluClamp, gu_per_rt, 0);
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b1), dim3(256), 0, k_ds41_jangt_pf_fp4_tc<16, 4,  8, 12,  636231159u, true,  64, 128>, 
                            d_jmoe_pf_x_fp8, d_jmoe_pf_x_sc_u8, d_x_norm_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                            g_pk, g_sc, gu_goc, g_wo, u_pk, u_sc, gu_uoc, u_wo, d_jmoe_mid_bf16,
                            gp.jp.inv_sd0, gp.jp.inv_sd1, g_b0, g_b1, static_cast<int>(gp.N), static_cast<int>(gp.K), gu_w, static_cast<int>(top_k), gu_O_eff, kSwiGluClamp, gu_per_rt, 1);
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b2), dim3(256), 0, k_ds41_jangt_pf_fp4_tc<16, 4,  8, 12,  636231159u, true, 128,  64>, 
                            d_jmoe_pf_x_fp8, d_jmoe_pf_x_sc_u8, d_x_norm_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                            g_pk, g_sc, gu_goc, g_wo, u_pk, u_sc, gu_uoc, u_wo, d_jmoe_mid_bf16,
                            gp.jp.inv_sd0, gp.jp.inv_sd1, g_b0, g_b1, static_cast<int>(gp.N), static_cast<int>(gp.K), gu_w, static_cast<int>(top_k), gu_O_eff, kSwiGluClamp, gu_per_rt, 2);
                        break;
                    case 5u:
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b0), dim3(256), 0, k_ds41_jangt_pf_fp4_tc<20, 4, 10, 14,  636231159u, true,  32,  64>, 
                            d_jmoe_pf_x_fp8, d_jmoe_pf_x_sc_u8, d_x_norm_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                            g_pk, g_sc, gu_goc, g_wo, u_pk, u_sc, gu_uoc, u_wo, d_jmoe_mid_bf16,
                            gp.jp.inv_sd0, gp.jp.inv_sd1, g_b0, g_b1, static_cast<int>(gp.N), static_cast<int>(gp.K), gu_w, static_cast<int>(top_k), gu_O_eff, kSwiGluClamp, gu_per_rt, 0);
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b1), dim3(256), 0, k_ds41_jangt_pf_fp4_tc<20, 4, 10, 14,  636231159u, true,  64,  64>, 
                            d_jmoe_pf_x_fp8, d_jmoe_pf_x_sc_u8, d_x_norm_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                            g_pk, g_sc, gu_goc, g_wo, u_pk, u_sc, gu_uoc, u_wo, d_jmoe_mid_bf16,
                            gp.jp.inv_sd0, gp.jp.inv_sd1, g_b0, g_b1, static_cast<int>(gp.N), static_cast<int>(gp.K), gu_w, static_cast<int>(top_k), gu_O_eff, kSwiGluClamp, gu_per_rt, 1);
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b2), dim3(256), 0, k_ds41_jangt_pf_fp4_tc<20, 4, 10, 14,  636231159u, true, 128,  64>, 
                            d_jmoe_pf_x_fp8, d_jmoe_pf_x_sc_u8, d_x_norm_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                            g_pk, g_sc, gu_goc, g_wo, u_pk, u_sc, gu_uoc, u_wo, d_jmoe_mid_bf16,
                            gp.jp.inv_sd0, gp.jp.inv_sd1, g_b0, g_b1, static_cast<int>(gp.N), static_cast<int>(gp.K), gu_w, static_cast<int>(top_k), gu_O_eff, kSwiGluClamp, gu_per_rt, 2);
                        break;
                    default:
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b0), dim3(256), 0, k_ds41_jangt_pf_fp4_tc<24, 6, 12, 18,  668265263u, true,  32,  64>, 
                            d_jmoe_pf_x_fp8, d_jmoe_pf_x_sc_u8, d_x_norm_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                            g_pk, g_sc, gu_goc, g_wo, u_pk, u_sc, gu_uoc, u_wo, d_jmoe_mid_bf16,
                            gp.jp.inv_sd0, gp.jp.inv_sd1, g_b0, g_b1, static_cast<int>(gp.N), static_cast<int>(gp.K), gu_w, static_cast<int>(top_k), gu_O_eff, kSwiGluClamp, gu_per_rt, 0);
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b1), dim3(256), 0, k_ds41_jangt_pf_fp4_tc<24, 6, 12, 18,  668265263u, true,  64,  64>, 
                            d_jmoe_pf_x_fp8, d_jmoe_pf_x_sc_u8, d_x_norm_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                            g_pk, g_sc, gu_goc, g_wo, u_pk, u_sc, gu_uoc, u_wo, d_jmoe_mid_bf16,
                            gp.jp.inv_sd0, gp.jp.inv_sd1, g_b0, g_b1, static_cast<int>(gp.N), static_cast<int>(gp.K), gu_w, static_cast<int>(top_k), gu_O_eff, kSwiGluClamp, gu_per_rt, 1);
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b2), dim3(256), 0, k_ds41_jangt_pf_fp4_tc<24, 6, 12, 18,  668265263u, true, 128,  64>, 
                            d_jmoe_pf_x_fp8, d_jmoe_pf_x_sc_u8, d_x_norm_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                            g_pk, g_sc, gu_goc, g_wo, u_pk, u_sc, gu_uoc, u_wo, d_jmoe_mid_bf16,
                            gp.jp.inv_sd0, gp.jp.inv_sd1, g_b0, g_b1, static_cast<int>(gp.N), static_cast<int>(gp.K), gu_w, static_cast<int>(top_k), gu_O_eff, kSwiGluClamp, gu_per_rt, 2);
                        break;
                }
                e->cur_launches += 3u;

                const int dn_nb128 = static_cast<int>((dp.N + 127u) / 128u);
                const int dn_nb0   = (dp.kind == bloodengine::spark::moe3d::MOE3D_JANGT)
                    ? static_cast<int>((dp.N + 63u) / 64u) : dn_nb128;
                bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(1), dim3(256), 0, k_ds41_pf_build_tiles_b3, 
                    d_jmoe_exp_offs, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                    e_loc, dn_nb0, dn_nb128, dn_nb128);
                e->cur_launches++;

                if (dp.kind == bloodengine::spark::moe3d::MOE3D_JANGT) {
                    const size_t dn_blks = static_cast<size_t>(routes) * static_cast<size_t>(dp.K >> 7u);
                    const int32_t* dn_oc = dn_has_out ? dp.d_ocol : nullptr;
                    bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>((dn_blks + 7ULL) / 8ULL)), dim3(256), 0, k_ds41_pf_prep_jangt_fp4, 
                        d_jmoe_mid_bf16, dp.d_su, dp.d_cs, dn_oc, moe_sc.d_top_ids, d_jmoe_sorted_slots,
                        d_jmoe_num_tiles, d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8,
                        static_cast<int>(dp.K), routes, dn_O_eff, 1, static_cast<int>(ep_start), true, true);
                    const auto* d_pk = reinterpret_cast<const uint32_t*>(dp.d_w);
                    const auto* d_sc = reinterpret_cast<const float*>(dp.d_s);
                    const auto* d_wo = reinterpret_cast<const __half*>(dp.d_b);
                    const int dn_w   = static_cast<int>(dp.eff_wpr());
                    const float d_b0 = -dp.jp.mu0 * dp.jp.inv_sd0;
                    const float d_b1 = -dp.jp.mu1 * dp.jp.inv_sd1;
                    switch (dp.jp.b2) {
                        case 2u:
                            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b0), dim3(256), 0, k_ds41_jangt_pf_fp4_tc< 8, 2,  4,  6,  590428815u, false,  32,  64>, 
                                d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8, d_jmoe_mid_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                                d_pk, d_sc, dn_oc, d_wo, nullptr, nullptr, nullptr, nullptr, d_jmoe_down_slot_bf16,
                                dp.jp.inv_sd0, dp.jp.inv_sd1, d_b0, d_b1, static_cast<int>(dp.N), static_cast<int>(dp.K), dn_w, static_cast<int>(top_k), dn_O_eff, 0.0f, true, 0);
                            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b1), dim3(256), 0, k_ds41_jangt_pf_fp4_tc< 8, 2,  4,  6,  590428815u, false,  64, 128>, 
                                d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8, d_jmoe_mid_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                                d_pk, d_sc, dn_oc, d_wo, nullptr, nullptr, nullptr, nullptr, d_jmoe_down_slot_bf16,
                                dp.jp.inv_sd0, dp.jp.inv_sd1, d_b0, d_b1, static_cast<int>(dp.N), static_cast<int>(dp.K), dn_w, static_cast<int>(top_k), dn_O_eff, 0.0f, true, 1);
                            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b2), dim3(256), 0, k_ds41_jangt_pf_fp4_tc< 8, 2,  4,  6,  590428815u, false, 128, 128>, 
                                d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8, d_jmoe_mid_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                                d_pk, d_sc, dn_oc, d_wo, nullptr, nullptr, nullptr, nullptr, d_jmoe_down_slot_bf16,
                                dp.jp.inv_sd0, dp.jp.inv_sd1, d_b0, d_b1, static_cast<int>(dp.N), static_cast<int>(dp.K), dn_w, static_cast<int>(top_k), dn_O_eff, 0.0f, true, 2);
                            break;
                        case 3u:
                            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b0), dim3(256), 0, k_ds41_jangt_pf_fp4_tc<12, 2,  6,  8, 2124823417u, false,  32,  64>, 
                                d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8, d_jmoe_mid_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                                d_pk, d_sc, dn_oc, d_wo, nullptr, nullptr, nullptr, nullptr, d_jmoe_down_slot_bf16,
                                dp.jp.inv_sd0, dp.jp.inv_sd1, d_b0, d_b1, static_cast<int>(dp.N), static_cast<int>(dp.K), dn_w, static_cast<int>(top_k), dn_O_eff, 0.0f, true, 0);
                            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b1), dim3(256), 0, k_ds41_jangt_pf_fp4_tc<12, 2,  6,  8, 2124823417u, false,  64, 128>, 
                                d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8, d_jmoe_mid_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                                d_pk, d_sc, dn_oc, d_wo, nullptr, nullptr, nullptr, nullptr, d_jmoe_down_slot_bf16,
                                dp.jp.inv_sd0, dp.jp.inv_sd1, d_b0, d_b1, static_cast<int>(dp.N), static_cast<int>(dp.K), dn_w, static_cast<int>(top_k), dn_O_eff, 0.0f, true, 1);
                            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b2), dim3(256), 0, k_ds41_jangt_pf_fp4_tc<12, 2,  6,  8, 2124823417u, false, 128, 128>, 
                                d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8, d_jmoe_mid_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                                d_pk, d_sc, dn_oc, d_wo, nullptr, nullptr, nullptr, nullptr, d_jmoe_down_slot_bf16,
                                dp.jp.inv_sd0, dp.jp.inv_sd1, d_b0, d_b1, static_cast<int>(dp.N), static_cast<int>(dp.K), dn_w, static_cast<int>(top_k), dn_O_eff, 0.0f, true, 2);
                            break;
                        case 4u:
                            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b0), dim3(256), 0, k_ds41_jangt_pf_fp4_tc<16, 4,  8, 12,  636231159u, false,  32,  64>, 
                                d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8, d_jmoe_mid_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                                d_pk, d_sc, dn_oc, d_wo, nullptr, nullptr, nullptr, nullptr, d_jmoe_down_slot_bf16,
                                dp.jp.inv_sd0, dp.jp.inv_sd1, d_b0, d_b1, static_cast<int>(dp.N), static_cast<int>(dp.K), dn_w, static_cast<int>(top_k), dn_O_eff, 0.0f, true, 0);
                            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b1), dim3(256), 0, k_ds41_jangt_pf_fp4_tc<16, 4,  8, 12,  636231159u, false,  64, 128>, 
                                d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8, d_jmoe_mid_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                                d_pk, d_sc, dn_oc, d_wo, nullptr, nullptr, nullptr, nullptr, d_jmoe_down_slot_bf16,
                                dp.jp.inv_sd0, dp.jp.inv_sd1, d_b0, d_b1, static_cast<int>(dp.N), static_cast<int>(dp.K), dn_w, static_cast<int>(top_k), dn_O_eff, 0.0f, true, 1);
                            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b2), dim3(256), 0, k_ds41_jangt_pf_fp4_tc<16, 4,  8, 12,  636231159u, false, 128, 128>, 
                                d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8, d_jmoe_mid_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                                d_pk, d_sc, dn_oc, d_wo, nullptr, nullptr, nullptr, nullptr, d_jmoe_down_slot_bf16,
                                dp.jp.inv_sd0, dp.jp.inv_sd1, d_b0, d_b1, static_cast<int>(dp.N), static_cast<int>(dp.K), dn_w, static_cast<int>(top_k), dn_O_eff, 0.0f, true, 2);
                            break;
                        case 5u:
                            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b0), dim3(256), 0, k_ds41_jangt_pf_fp4_tc<20, 4, 10, 14,  636231159u, false,  32,  64>, 
                                d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8, d_jmoe_mid_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                                d_pk, d_sc, dn_oc, d_wo, nullptr, nullptr, nullptr, nullptr, d_jmoe_down_slot_bf16,
                                dp.jp.inv_sd0, dp.jp.inv_sd1, d_b0, d_b1, static_cast<int>(dp.N), static_cast<int>(dp.K), dn_w, static_cast<int>(top_k), dn_O_eff, 0.0f, true, 0);
                            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b1), dim3(256), 0, k_ds41_jangt_pf_fp4_tc<20, 4, 10, 14,  636231159u, false,  64, 128>, 
                                d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8, d_jmoe_mid_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                                d_pk, d_sc, dn_oc, d_wo, nullptr, nullptr, nullptr, nullptr, d_jmoe_down_slot_bf16,
                                dp.jp.inv_sd0, dp.jp.inv_sd1, d_b0, d_b1, static_cast<int>(dp.N), static_cast<int>(dp.K), dn_w, static_cast<int>(top_k), dn_O_eff, 0.0f, true, 1);
                            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b2), dim3(256), 0, k_ds41_jangt_pf_fp4_tc<20, 4, 10, 14,  636231159u, false, 128, 128>, 
                                d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8, d_jmoe_mid_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                                d_pk, d_sc, dn_oc, d_wo, nullptr, nullptr, nullptr, nullptr, d_jmoe_down_slot_bf16,
                                dp.jp.inv_sd0, dp.jp.inv_sd1, d_b0, d_b1, static_cast<int>(dp.N), static_cast<int>(dp.K), dn_w, static_cast<int>(top_k), dn_O_eff, 0.0f, true, 2);
                            break;
                        default:
                            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b0), dim3(256), 0, k_ds41_jangt_pf_fp4_tc<24, 6, 12, 18,  668265263u, false,  32,  64>, 
                                d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8, d_jmoe_mid_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                                d_pk, d_sc, dn_oc, d_wo, nullptr, nullptr, nullptr, nullptr, d_jmoe_down_slot_bf16,
                                dp.jp.inv_sd0, dp.jp.inv_sd1, d_b0, d_b1, static_cast<int>(dp.N), static_cast<int>(dp.K), dn_w, static_cast<int>(top_k), dn_O_eff, 0.0f, true, 0);
                            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b1), dim3(256), 0, k_ds41_jangt_pf_fp4_tc<24, 6, 12, 18,  668265263u, false,  64, 128>, 
                                d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8, d_jmoe_mid_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                                d_pk, d_sc, dn_oc, d_wo, nullptr, nullptr, nullptr, nullptr, d_jmoe_down_slot_bf16,
                                dp.jp.inv_sd0, dp.jp.inv_sd1, d_b0, d_b1, static_cast<int>(dp.N), static_cast<int>(dp.K), dn_w, static_cast<int>(top_k), dn_O_eff, 0.0f, true, 1);
                            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b2), dim3(256), 0, k_ds41_jangt_pf_fp4_tc<24, 6, 12, 18,  668265263u, false, 128, 128>, 
                                d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8, d_jmoe_mid_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                                d_pk, d_sc, dn_oc, d_wo, nullptr, nullptr, nullptr, nullptr, d_jmoe_down_slot_bf16,
                                dp.jp.inv_sd0, dp.jp.inv_sd1, d_b0, d_b1, static_cast<int>(dp.N), static_cast<int>(dp.K), dn_w, static_cast<int>(top_k), dn_O_eff, 0.0f, true, 2);
                            break;
                    }
                    e->cur_launches += 4u;
                } else {
                    const size_t jh_blks = static_cast<size_t>(routes) * static_cast<size_t>(dp.K >> 5u);
                    bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>((jh_blks + 7ULL) / 8ULL)), dim3(256), 0, k_ds41_pf_prep_jangh_fp4, 
                        d_jmoe_mid_bf16, d_jmoe_num_tiles, d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8, static_cast<int>(dp.K));
                    const auto* jh_pk = reinterpret_cast<const uint32_t*>(dp.d_w);
                    const auto* jh_sc = reinterpret_cast<const __half*>(dp.d_s);
                    if (dp.bits == 2u) {
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b0), dim3(256), 0, k_ds41_jangh_pf_fp4_tc<2,  32>, 
                            d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                            jh_pk, jh_sc, d_jmoe_down_slot_bf16, static_cast<int>(dp.N), static_cast<int>(dp.K), 0);
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b1), dim3(256), 0, k_ds41_jangh_pf_fp4_tc<2,  64>, 
                            d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                            jh_pk, jh_sc, d_jmoe_down_slot_bf16, static_cast<int>(dp.N), static_cast<int>(dp.K), 1);
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b2), dim3(256), 0, k_ds41_jangh_pf_fp4_tc<2, 128>, 
                            d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                            jh_pk, jh_sc, d_jmoe_down_slot_bf16, static_cast<int>(dp.N), static_cast<int>(dp.K), 2);
                    } else if (dp.bits == 3u) {
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b0), dim3(256), 0, k_ds41_jangh_pf_fp4_tc<3,  32>, 
                            d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                            jh_pk, jh_sc, d_jmoe_down_slot_bf16, static_cast<int>(dp.N), static_cast<int>(dp.K), 0);
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b1), dim3(256), 0, k_ds41_jangh_pf_fp4_tc<3,  64>, 
                            d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                            jh_pk, jh_sc, d_jmoe_down_slot_bf16, static_cast<int>(dp.N), static_cast<int>(dp.K), 1);
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b2), dim3(256), 0, k_ds41_jangh_pf_fp4_tc<3, 128>, 
                            d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                            jh_pk, jh_sc, d_jmoe_down_slot_bf16, static_cast<int>(dp.N), static_cast<int>(dp.K), 2);
                    } else {
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b0), dim3(256), 0, k_ds41_jangh_pf_fp4_tc<4,  32>, 
                            d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                            jh_pk, jh_sc, d_jmoe_down_slot_bf16, static_cast<int>(dp.N), static_cast<int>(dp.K), 0);
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b1), dim3(256), 0, k_ds41_jangh_pf_fp4_tc<4,  64>, 
                            d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                            jh_pk, jh_sc, d_jmoe_down_slot_bf16, static_cast<int>(dp.N), static_cast<int>(dp.K), 1);
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b2), dim3(256), 0, k_ds41_jangh_pf_fp4_tc<4, 128>, 
                            d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                            jh_pk, jh_sc, d_jmoe_down_slot_bf16, static_cast<int>(dp.N), static_cast<int>(dp.K), 2);
                    }
                    e->cur_launches += 4u;
                }

                const dim3 cgrid(((D >> 3u) + 255u) / 256u, M);
                bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(cgrid), dim3(256), 0, k_ds41_moe_combine_bf16, 
                    d_jmoe_down_slot_bf16, d_jmoe_inv_sorted_pos, moe_sc.d_top_ids, moe_sc.d_top_w, d_branch_bf16,
                    static_cast<int>(M), static_cast<int>(D), static_cast<int>(top_k),
                    static_cast<int>(ep_start), static_cast<int>(ep_end), L.has_shared_expert);
                e->cur_launches++;
            } else {
                launch_ds41_moe_router_topk(
                    e->d_moe_grp_logits, L.d_router_bias,
                    use_vl_router ? L.d_router_bias_vl : nullptr,
                    use_vl_router ? d_is_img_eff : nullptr,
                    moe_sc.d_top_ids, moe_sc.d_top_w,
                    static_cast<int>(M), static_cast<int>(num_experts), static_cast<int>(top_k),
                    routed_scale, e->stream);
                e->cur_launches++;
                const int e_loc  = static_cast<int>(ep_end - ep_start);
                const int gu_nb0 = static_cast<int>((gp.N + 63u) / 64u);
                const int gu_nb1 = (gp.jp.b2 >= 5u) ? gu_nb0 : static_cast<int>((gp.N + 127u) / 128u);
                bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(1), dim3(256), 0, k_ds41_pf_sort_and_tile_b2, 
                    moe_sc.d_top_ids, d_jmoe_exp_offs, d_jmoe_sorted_slots, d_jmoe_inv_sorted_pos,
                    d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                    routes, static_cast<int>(ep_start), static_cast<int>(ep_end), gu_nb0, gu_nb1);

                const int prep_rows = gu_per_rt ? routes : static_cast<int>(M);
                bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(prep_rows), dim3(256), 0, k_ds41_pf_prep_jangt_fp8, 
                    d_x_norm_bf16, gp.d_su, gu_per_rt ? gp.d_cs : nullptr, gu_has_out ? gp.d_ocol : nullptr,
                    gu_per_rt ? moe_sc.d_top_ids : nullptr, gu_per_rt ? d_jmoe_sorted_slots : nullptr,
                    gu_per_rt ? d_jmoe_num_tiles : nullptr, d_jmoe_pf_x_fp8, d_jmoe_pf_x_sc,
                    static_cast<int>(gp.K), prep_rows, gu_O_eff,
                    static_cast<int>(top_k), static_cast<int>(ep_start), gu_per_rt, false);
                e->cur_launches += 2u;

                const int pf_grid_b0 = sms * 4;
                const int pf_grid_b1 = sms * 3;
                const auto* g_pk = reinterpret_cast<const uint32_t*>(gp.d_w);
                const auto* g_sc = reinterpret_cast<const float*>(gp.d_s);
                const auto* g_wo = reinterpret_cast<const __half*>(gp.d_b);
                const auto* u_pk = reinterpret_cast<const uint32_t*>(up.d_w);
                const auto* u_sc = reinterpret_cast<const float*>(up.d_s);
                const auto* u_wo = reinterpret_cast<const __half*>(up.d_b);
                const int gu_w   = static_cast<int>(gp.eff_wpr());
                const float g_b0 = -gp.jp.mu0 * gp.jp.inv_sd0;
                const float g_b1 = -gp.jp.mu1 * gp.jp.inv_sd1;
                switch (gp.jp.b2) {
                    case 2u:
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b0), dim3(256), 0, k_ds41_jangt_pf_e4m3_tc< 8, 2,  4,  6,  590428815u, true, 32,  64>, 
                            d_jmoe_pf_x_fp8, d_jmoe_pf_x_sc, d_x_norm_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                            g_pk, g_sc, gp.d_ocol, g_wo, u_pk, u_sc, up.d_ocol, u_wo, d_jmoe_mid_bf16,
                            gp.jp.inv_sd0, gp.jp.inv_sd1, g_b0, g_b1, static_cast<int>(gp.N), static_cast<int>(gp.K), gu_w, static_cast<int>(top_k), static_cast<int>(gp.O), kSwiGluClamp, gu_per_rt, 0);
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b1), dim3(256), 0, k_ds41_jangt_pf_e4m3_tc< 8, 2,  4,  6,  590428815u, true, 64, 128>, 
                            d_jmoe_pf_x_fp8, d_jmoe_pf_x_sc, d_x_norm_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                            g_pk, g_sc, gp.d_ocol, g_wo, u_pk, u_sc, up.d_ocol, u_wo, d_jmoe_mid_bf16,
                            gp.jp.inv_sd0, gp.jp.inv_sd1, g_b0, g_b1, static_cast<int>(gp.N), static_cast<int>(gp.K), gu_w, static_cast<int>(top_k), static_cast<int>(gp.O), kSwiGluClamp, gu_per_rt, 1);
                        break;
                    case 3u:
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b0), dim3(256), 0, k_ds41_jangt_pf_e4m3_tc<12, 2,  6,  8, 2124823417u, true, 32,  64>, 
                            d_jmoe_pf_x_fp8, d_jmoe_pf_x_sc, d_x_norm_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                            g_pk, g_sc, gp.d_ocol, g_wo, u_pk, u_sc, up.d_ocol, u_wo, d_jmoe_mid_bf16,
                            gp.jp.inv_sd0, gp.jp.inv_sd1, g_b0, g_b1, static_cast<int>(gp.N), static_cast<int>(gp.K), gu_w, static_cast<int>(top_k), static_cast<int>(gp.O), kSwiGluClamp, gu_per_rt, 0);
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b1), dim3(256), 0, k_ds41_jangt_pf_e4m3_tc<12, 2,  6,  8, 2124823417u, true, 64, 128>, 
                            d_jmoe_pf_x_fp8, d_jmoe_pf_x_sc, d_x_norm_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                            g_pk, g_sc, gp.d_ocol, g_wo, u_pk, u_sc, up.d_ocol, u_wo, d_jmoe_mid_bf16,
                            gp.jp.inv_sd0, gp.jp.inv_sd1, g_b0, g_b1, static_cast<int>(gp.N), static_cast<int>(gp.K), gu_w, static_cast<int>(top_k), static_cast<int>(gp.O), kSwiGluClamp, gu_per_rt, 1);
                        break;
                    case 4u:
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b0), dim3(256), 0, k_ds41_jangt_pf_e4m3_tc<16, 4,  8, 12,  636231159u, true, 32,  64>, 
                            d_jmoe_pf_x_fp8, d_jmoe_pf_x_sc, d_x_norm_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                            g_pk, g_sc, gp.d_ocol, g_wo, u_pk, u_sc, up.d_ocol, u_wo, d_jmoe_mid_bf16,
                            gp.jp.inv_sd0, gp.jp.inv_sd1, g_b0, g_b1, static_cast<int>(gp.N), static_cast<int>(gp.K), gu_w, static_cast<int>(top_k), static_cast<int>(gp.O), kSwiGluClamp, gu_per_rt, 0);
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b1), dim3(256), 0, k_ds41_jangt_pf_e4m3_tc<16, 4,  8, 12,  636231159u, true, 64, 128>, 
                            d_jmoe_pf_x_fp8, d_jmoe_pf_x_sc, d_x_norm_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                            g_pk, g_sc, gp.d_ocol, g_wo, u_pk, u_sc, up.d_ocol, u_wo, d_jmoe_mid_bf16,
                            gp.jp.inv_sd0, gp.jp.inv_sd1, g_b0, g_b1, static_cast<int>(gp.N), static_cast<int>(gp.K), gu_w, static_cast<int>(top_k), static_cast<int>(gp.O), kSwiGluClamp, gu_per_rt, 1);
                        break;
                    case 5u:
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b0), dim3(256), 0, k_ds41_jangt_pf_e4m3_tc<20, 4, 10, 14,  636231159u, true, 32,  64>, 
                            d_jmoe_pf_x_fp8, d_jmoe_pf_x_sc, d_x_norm_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                            g_pk, g_sc, gp.d_ocol, g_wo, u_pk, u_sc, up.d_ocol, u_wo, d_jmoe_mid_bf16,
                            gp.jp.inv_sd0, gp.jp.inv_sd1, g_b0, g_b1, static_cast<int>(gp.N), static_cast<int>(gp.K), gu_w, static_cast<int>(top_k), static_cast<int>(gp.O), kSwiGluClamp, gu_per_rt, 0);
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b1), dim3(256), 0, k_ds41_jangt_pf_e4m3_tc<20, 4, 10, 14,  636231159u, true, 64,  64>, 
                            d_jmoe_pf_x_fp8, d_jmoe_pf_x_sc, d_x_norm_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                            g_pk, g_sc, gp.d_ocol, g_wo, u_pk, u_sc, up.d_ocol, u_wo, d_jmoe_mid_bf16,
                            gp.jp.inv_sd0, gp.jp.inv_sd1, g_b0, g_b1, static_cast<int>(gp.N), static_cast<int>(gp.K), gu_w, static_cast<int>(top_k), static_cast<int>(gp.O), kSwiGluClamp, gu_per_rt, 1);
                        break;
                    default:
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b0), dim3(256), 0, k_ds41_jangt_pf_e4m3_tc<24, 6, 12, 18,  668265263u, true, 32,  64>, 
                            d_jmoe_pf_x_fp8, d_jmoe_pf_x_sc, d_x_norm_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                            g_pk, g_sc, gp.d_ocol, g_wo, u_pk, u_sc, up.d_ocol, u_wo, d_jmoe_mid_bf16,
                            gp.jp.inv_sd0, gp.jp.inv_sd1, g_b0, g_b1, static_cast<int>(gp.N), static_cast<int>(gp.K), gu_w, static_cast<int>(top_k), static_cast<int>(gp.O), kSwiGluClamp, gu_per_rt, 0);
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b1), dim3(256), 0, k_ds41_jangt_pf_e4m3_tc<24, 6, 12, 18,  668265263u, true, 64,  64>, 
                            d_jmoe_pf_x_fp8, d_jmoe_pf_x_sc, d_x_norm_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                            g_pk, g_sc, gp.d_ocol, g_wo, u_pk, u_sc, up.d_ocol, u_wo, d_jmoe_mid_bf16,
                            gp.jp.inv_sd0, gp.jp.inv_sd1, g_b0, g_b1, static_cast<int>(gp.N), static_cast<int>(gp.K), gu_w, static_cast<int>(top_k), static_cast<int>(gp.O), kSwiGluClamp, gu_per_rt, 1);
                        break;
                }
                e->cur_launches += 2u;

                const int dn_nb128 = static_cast<int>((dp.N + 127u) / 128u);
                const int dn_nb0   = (dp.kind == bloodengine::spark::moe3d::MOE3D_JANGT)
                    ? static_cast<int>((dp.N + 63u) / 64u) : dn_nb128;
                bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(1), dim3(256), 0, k_ds41_pf_build_tiles_b2, 
                    d_jmoe_exp_offs, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                    e_loc, dn_nb0, dn_nb128);
                e->cur_launches++;

                if (dp.kind == bloodengine::spark::moe3d::MOE3D_JANGT) {
                    if (dp.O <= 8u) {
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3((routes + 3) / 4), dim3(256), 0, k_ds41_pf_prep_jangt_fp8_2w, 
                            d_jmoe_mid_bf16, dp.d_su, dp.d_cs, dp.d_ocol, moe_sc.d_top_ids, d_jmoe_sorted_slots,
                            d_jmoe_num_tiles, d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc,
                            static_cast<int>(dp.K), static_cast<int>(dp.O), static_cast<int>(ep_start));
                    } else {
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(routes), dim3(256), 0, k_ds41_pf_prep_jangt_fp8, 
                            d_jmoe_mid_bf16, dp.d_su, dp.d_cs, dp.d_ocol, moe_sc.d_top_ids, d_jmoe_sorted_slots,
                            d_jmoe_num_tiles, d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc,
                            static_cast<int>(dp.K), routes, static_cast<int>(dp.O), 1, static_cast<int>(ep_start), true, true);
                    }
                    const auto* d_pk = reinterpret_cast<const uint32_t*>(dp.d_w);
                    const auto* d_sc = reinterpret_cast<const float*>(dp.d_s);
                    const auto* d_wo = reinterpret_cast<const __half*>(dp.d_b);
                    const int dn_w   = static_cast<int>(dp.eff_wpr());
                    const float d_b0 = -dp.jp.mu0 * dp.jp.inv_sd0;
                    const float d_b1 = -dp.jp.mu1 * dp.jp.inv_sd1;
                    switch (dp.jp.b2) {
                        case 2u:
                            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b0), dim3(256), 0, k_ds41_jangt_pf_e4m3_tc< 8, 2,  4,  6,  590428815u, false, 32,  64>, 
                                d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc, d_jmoe_mid_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                                d_pk, d_sc, dp.d_ocol, d_wo, nullptr, nullptr, nullptr, nullptr, d_jmoe_down_slot_bf16,
                                dp.jp.inv_sd0, dp.jp.inv_sd1, d_b0, d_b1, static_cast<int>(dp.N), static_cast<int>(dp.K), dn_w, static_cast<int>(top_k), static_cast<int>(dp.O), 0.0f, true, 0);
                            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b1), dim3(256), 0, k_ds41_jangt_pf_e4m3_tc< 8, 2,  4,  6,  590428815u, false, 64, 128>, 
                                d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc, d_jmoe_mid_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                                d_pk, d_sc, dp.d_ocol, d_wo, nullptr, nullptr, nullptr, nullptr, d_jmoe_down_slot_bf16,
                                dp.jp.inv_sd0, dp.jp.inv_sd1, d_b0, d_b1, static_cast<int>(dp.N), static_cast<int>(dp.K), dn_w, static_cast<int>(top_k), static_cast<int>(dp.O), 0.0f, true, 1);
                            break;
                        case 3u:
                            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b0), dim3(256), 0, k_ds41_jangt_pf_e4m3_tc<12, 2,  6,  8, 2124823417u, false, 32,  64>, 
                                d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc, d_jmoe_mid_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                                d_pk, d_sc, dp.d_ocol, d_wo, nullptr, nullptr, nullptr, nullptr, d_jmoe_down_slot_bf16,
                                dp.jp.inv_sd0, dp.jp.inv_sd1, d_b0, d_b1, static_cast<int>(dp.N), static_cast<int>(dp.K), dn_w, static_cast<int>(top_k), static_cast<int>(dp.O), 0.0f, true, 0);
                            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b1), dim3(256), 0, k_ds41_jangt_pf_e4m3_tc<12, 2,  6,  8, 2124823417u, false, 64, 128>, 
                                d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc, d_jmoe_mid_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                                d_pk, d_sc, dp.d_ocol, d_wo, nullptr, nullptr, nullptr, nullptr, d_jmoe_down_slot_bf16,
                                dp.jp.inv_sd0, dp.jp.inv_sd1, d_b0, d_b1, static_cast<int>(dp.N), static_cast<int>(dp.K), dn_w, static_cast<int>(top_k), static_cast<int>(dp.O), 0.0f, true, 1);
                            break;
                        case 4u:
                            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b0), dim3(256), 0, k_ds41_jangt_pf_e4m3_tc<16, 4,  8, 12,  636231159u, false, 32,  64>, 
                                d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc, d_jmoe_mid_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                                d_pk, d_sc, dp.d_ocol, d_wo, nullptr, nullptr, nullptr, nullptr, d_jmoe_down_slot_bf16,
                                dp.jp.inv_sd0, dp.jp.inv_sd1, d_b0, d_b1, static_cast<int>(dp.N), static_cast<int>(dp.K), dn_w, static_cast<int>(top_k), static_cast<int>(dp.O), 0.0f, true, 0);
                            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b1), dim3(256), 0, k_ds41_jangt_pf_e4m3_tc<16, 4,  8, 12,  636231159u, false, 64, 128>, 
                                d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc, d_jmoe_mid_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                                d_pk, d_sc, dp.d_ocol, d_wo, nullptr, nullptr, nullptr, nullptr, d_jmoe_down_slot_bf16,
                                dp.jp.inv_sd0, dp.jp.inv_sd1, d_b0, d_b1, static_cast<int>(dp.N), static_cast<int>(dp.K), dn_w, static_cast<int>(top_k), static_cast<int>(dp.O), 0.0f, true, 1);
                            break;
                        case 5u:
                            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b0), dim3(256), 0, k_ds41_jangt_pf_e4m3_tc<20, 4, 10, 14,  636231159u, false, 32,  64>, 
                                d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc, d_jmoe_mid_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                                d_pk, d_sc, dp.d_ocol, d_wo, nullptr, nullptr, nullptr, nullptr, d_jmoe_down_slot_bf16,
                                dp.jp.inv_sd0, dp.jp.inv_sd1, d_b0, d_b1, static_cast<int>(dp.N), static_cast<int>(dp.K), dn_w, static_cast<int>(top_k), static_cast<int>(dp.O), 0.0f, true, 0);
                            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b1), dim3(256), 0, k_ds41_jangt_pf_e4m3_tc<20, 4, 10, 14,  636231159u, false, 64, 128>, 
                                d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc, d_jmoe_mid_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                                d_pk, d_sc, dp.d_ocol, d_wo, nullptr, nullptr, nullptr, nullptr, d_jmoe_down_slot_bf16,
                                dp.jp.inv_sd0, dp.jp.inv_sd1, d_b0, d_b1, static_cast<int>(dp.N), static_cast<int>(dp.K), dn_w, static_cast<int>(top_k), static_cast<int>(dp.O), 0.0f, true, 1);
                            break;
                        default:
                            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b0), dim3(256), 0, k_ds41_jangt_pf_e4m3_tc<24, 6, 12, 18,  668265263u, false, 32,  64>, 
                                d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc, d_jmoe_mid_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                                d_pk, d_sc, dp.d_ocol, d_wo, nullptr, nullptr, nullptr, nullptr, d_jmoe_down_slot_bf16,
                                dp.jp.inv_sd0, dp.jp.inv_sd1, d_b0, d_b1, static_cast<int>(dp.N), static_cast<int>(dp.K), dn_w, static_cast<int>(top_k), static_cast<int>(dp.O), 0.0f, true, 0);
                            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b1), dim3(256), 0, k_ds41_jangt_pf_e4m3_tc<24, 6, 12, 18,  668265263u, false, 64, 128>, 
                                d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc, d_jmoe_mid_bf16, d_jmoe_sorted_slots, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                                d_pk, d_sc, dp.d_ocol, d_wo, nullptr, nullptr, nullptr, nullptr, d_jmoe_down_slot_bf16,
                                dp.jp.inv_sd0, dp.jp.inv_sd1, d_b0, d_b1, static_cast<int>(dp.N), static_cast<int>(dp.K), dn_w, static_cast<int>(top_k), static_cast<int>(dp.O), 0.0f, true, 1);
                            break;
                    }
                    e->cur_launches += 3u;
                } else {
                    bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3((routes + 1) / 2), dim3(256), 0, k_ds41_pf_prep_jangh_fp8_4w, 
                        d_jmoe_mid_bf16, d_jmoe_num_tiles, d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc, static_cast<int>(dp.K));
                    const auto* jh_pk = reinterpret_cast<const uint32_t*>(dp.d_w);
                    const auto* jh_sc = reinterpret_cast<const __half*>(dp.d_s);
                    if (dp.bits == 2u) {
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b0), dim3(256), 0, k_ds41_jangh_pf_e4m3_tc<2, 32>, 
                            d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                            jh_pk, jh_sc, d_jmoe_down_slot_bf16, static_cast<int>(dp.N), static_cast<int>(dp.K), 0);
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b1), dim3(256), 0, k_ds41_jangh_pf_e4m3_tc<2, 64>, 
                            d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                            jh_pk, jh_sc, d_jmoe_down_slot_bf16, static_cast<int>(dp.N), static_cast<int>(dp.K), 1);
                    } else if (dp.bits == 3u) {
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b0), dim3(256), 0, k_ds41_jangh_pf_e4m3_tc<3, 32>, 
                            d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                            jh_pk, jh_sc, d_jmoe_down_slot_bf16, static_cast<int>(dp.N), static_cast<int>(dp.K), 0);
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b1), dim3(256), 0, k_ds41_jangh_pf_e4m3_tc<3, 64>, 
                            d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                            jh_pk, jh_sc, d_jmoe_down_slot_bf16, static_cast<int>(dp.N), static_cast<int>(dp.K), 1);
                    } else {
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b0), dim3(256), 0, k_ds41_jangh_pf_e4m3_tc<4, 32>, 
                            d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                            jh_pk, jh_sc, d_jmoe_down_slot_bf16, static_cast<int>(dp.N), static_cast<int>(dp.K), 0);
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(pf_grid_b1), dim3(256), 0, k_ds41_jangh_pf_e4m3_tc<4, 64>, 
                            d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
                            jh_pk, jh_sc, d_jmoe_down_slot_bf16, static_cast<int>(dp.N), static_cast<int>(dp.K), 1);
                    }
                    e->cur_launches += 3u;
                }

                const dim3 cgrid(((D >> 3u) + 255u) / 256u, M);
                bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(cgrid), dim3(256), 0, k_ds41_moe_combine_bf16, 
                    d_jmoe_down_slot_bf16, d_jmoe_inv_sorted_pos, moe_sc.d_top_ids, moe_sc.d_top_w, d_branch_bf16,
                    static_cast<int>(M), static_cast<int>(D), static_cast<int>(top_k),
                    static_cast<int>(ep_start), static_cast<int>(ep_end), L.has_shared_expert);
                e->cur_launches++;
            }
        } else {
            k_eng_bf16_to_f32<<<grid_md, 256, 0, e->stream>>>(d_x_norm_bf16, d_x_norm_f32, MD);
            e->cur_launches++;

            if (M <= 16u) {
                if (use_vl_router) {
                    launch_ds41_moe_router_topk(
                        e->d_moe_grp_logits, L.d_router_bias, L.d_router_bias_vl, d_is_img_eff,
                        moe_sc.d_top_ids, moe_sc.d_top_w,
                        static_cast<int>(M), static_cast<int>(num_experts), static_cast<int>(top_k),
                        routed_scale, e->stream);
                    bloodengine::spark::moe3d::launch_moe3d_forward_m1_16(
                        L.exp_gate, L.exp_up, L.exp_down,
                        d_x_norm_f32, nullptr, nullptr, d_branch_f32, moe_sc,
                        M, num_experts, top_k,
                        bloodengine::spark::moe3d::ROUTE_SQRTSOFTPLUS_BIAS_TOPK,
                        1u, 1u, routed_scale,
                        bloodengine::spark::moe3d::ACT_PRESILU_CLAMP10, kSwiGluClamp,
                        ep_start, ep_end, /*pre_routed=*/true, /*enable_pdl=*/ds41_pdl_enabled(), e->stream);
                    e->cur_launches += (M >= 2u) ? 7u : 6u;
                } else {
                    bloodengine::spark::moe3d::launch_moe3d_forward_m1_16(
                        L.exp_gate, L.exp_up, L.exp_down,
                        d_x_norm_f32, e->d_moe_grp_logits, L.d_router_bias, d_branch_f32, moe_sc,
                        M, num_experts, top_k,
                        bloodengine::spark::moe3d::ROUTE_SQRTSOFTPLUS_BIAS_TOPK,
                        1u, 1u, routed_scale,
                        bloodengine::spark::moe3d::ACT_PRESILU_CLAMP10, kSwiGluClamp,
                        ep_start, ep_end, /*pre_routed=*/false, /*enable_pdl=*/ds41_pdl_enabled(), e->stream);
                    e->cur_launches += (M >= 2u) ? 7u : 5u;
                }
            } else {
                if (use_vl_router) {
                    launch_ds41_moe_router_topk(
                        e->d_moe_grp_logits, L.d_router_bias, L.d_router_bias_vl, d_is_img_eff,
                        moe_sc.d_top_ids, moe_sc.d_top_w,
                        static_cast<int>(M), static_cast<int>(num_experts), static_cast<int>(top_k),
                        routed_scale, e->stream);
                    e->cur_launches++;
                }
                uint32_t pf_launches = 0u;
                if (bloodengine::spark::moe3d::launch_moe3d_prefill_tc(
                        L.exp_gate, L.exp_up, L.exp_down,
                        d_x_norm_f32,
                        use_vl_router ? nullptr : e->d_moe_grp_logits,
                        use_vl_router ? nullptr : L.d_router_bias,
                        d_branch_f32, moe_sc,
                        M, num_experts, top_k,
                        bloodengine::spark::moe3d::ROUTE_SQRTSOFTPLUS_BIAS_TOPK,
                        1u, 1u, routed_scale,
                        bloodengine::spark::moe3d::ACT_PRESILU_CLAMP10, kSwiGluClamp,
                        ep_start, ep_end, /*pre_routed=*/use_vl_router, /*enable_pdl=*/ds41_pdl_enabled(),
                        e->stream, &pf_launches) == cudaSuccess) {
                    e->cur_launches += pf_launches;
                } else {
                    invalidate_fp8_x_cache(e);
                    run_moe3d_forward(
                        e, L.moe_router, L.d_router_bias,
                        L.exp_gate, L.exp_up, L.exp_down,
                        d_x_norm_f32, d_x_norm_f32, d_branch_f32,
                        moe_sc, moe_cap_rg, moe_cap_ru, moe_cap_act, moe_cap_ar, moe_cap_ut, moe_cap_ids,
                        M, num_experts, top_k,
                        bloodengine::spark::moe3d::ROUTE_SQRTSOFTPLUS_BIAS_TOPK,
                        1u, 1u, routed_scale,
                        bloodengine::spark::moe3d::ACT_PRESILU_CLAMP10, kSwiGluClamp,
                        ep_start, ep_end);
                }
            }

            /* Fuse F32->BF16 + Routed+Shared sum into d_branch_bf16 -> ONE zero-sync RoCE BF16 AllReduce! */
            if (L.has_shared_expert) {
                bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(grid_md), dim3(256), 0, k_ds41_f32_to_bf16_add_inplace, d_branch_f32, d_branch_bf16, MD);
            } else {
                k_eng_f32_to_bf16<<<grid_md, 256, 0, e->stream>>>(d_branch_f32, d_branch_bf16, MD);
            }
            e->cur_launches++;
        }
        if (!run_allreduce_bf16(e, d_branch_bf16, MD, "ds41_moe_down")) return false;

        /* --------------------------------------------------------------------
         * D. End-of-Layer mHC Post-Combine (+ Super-Fused next-layer Collapse / Prefill TC Sinkhorn!)
         * -------------------------------------------------------------------- */
        e->prof_mark(be_engine::PB_NORM_HC);
        const bool next_is_eng = engram_active &&
                                 ((li + 1u == static_cast<uint32_t>(kEngramLayers[0])) ||
                                  (li + 1u == static_cast<uint32_t>(kEngramLayers[1])));
        if (li + 1u < num_layers && !next_is_eng && !next_will_shrink) {
            if (use_swz && can_ext && D == static_cast<uint32_t>(kHiddenSize) && fused_mhc_pf_on) {
                const Layer& Lnext = layers[li + 1u];
                const bool next_nv4 = (M >= 64u) && pf_nvfp4_ready && !e->exact_prefill_parity &&
                                      (Lnext.nv4_wq_a.w != nullptr && Lnext.nv4_wkv.w != nullptr && Lnext.nv4_wq_b.w != nullptr &&
                                       (!Lnext.is_idx_src || Lnext.nv4_idx_wq_b.w != nullptr));
                const unsigned g_mhc = (m_pad128 + 15u) >> 4u;
                ds41_rt_pdl(e->stream, dim3(g_mhc), dim3(256u), 0u,
                    k_ds41_mhc_post_combine_fn_sinkhorn_pf_tc,
                    d_h4, d_branch_bf16, d_post, d_comb, d_h4,
                    next_pre, Lnext.d_hc_attn_fn_bf16, Lnext.d_hc_attn_scale, Lnext.d_hc_attn_base, Lnext.d_attn_norm_bf16,
                    cur_pre, d_post, d_comb, d_x_norm_bf16, d_x_fp8, d_x_sc_swz,
                    static_cast<int>(M), rms_eps, next_nv4);
                e->cur_launches++;
                mhc_precomputed = true;
            } else {
                emit_mhc_post_combine_and_next_collapse(
                    e, d_branch_bf16, next_pre, layers[li + 1u].d_attn_norm_bf16, M, use_swz);
            }
        } else if (li + 1u < num_layers && !next_is_eng && next_will_shrink && li + 1u == 20u) {
            /* L19 -> L20 under Causal Decoder Pyramid: need full-M x_norm/x_fp8 for L20 KV compressor! */
            emit_mhc_post_combine_and_next_collapse(
                e, d_branch_bf16, next_pre, layers[li + 1u].d_attn_norm_bf16, M, use_swz);
        } else {
            launch_ds41_mhc_post_combine(
                d_h4, d_branch_bf16, d_post, d_comb, d_h4,
                static_cast<int>(M), static_cast<int>(D), nullptr, e->stream);
            e->cur_launches++;
        }
        std::swap(cur_pre, next_pre);
        return true;
    }

    /* Data-Parallel Encoder Engram (M -> ReduceScatter -> M_loc rows -> 4x faster wkv & gate!) */
    bool emit_dp_engram_gpu(be_engine* e, int eidx, uint32_t M, uint32_t M_loc, const uint8_t* d_is_img_loc) {
        using namespace bloodengine::spark::ds41;
        using namespace bloodengine::spark::ds41_rt;
        if (!engram_active || eidx < 0 || eidx >= kNumEngramLayers || M_loc == 0u) return true;
        e->prof_mark(be_engine::PB_ENGRAM_PLE);
        EngramLayer& el = engram_layers[eidx];
        const size_t in_elems     = static_cast<size_t>(M) * kEngramInDim;
        const size_t in_loc_elems = static_cast<size_t>(M_loc) * kEngramInDim;
        const bool is_packed_fmt  = (el.fmt == ENGRAM_FMT_SAFETENSORS_FP8 || el.fmt == ENGRAM_FMT_PACKED4K_SHARD);
        const bool do_engram_rs   = (el.fmt == ENGRAM_FMT_PACKED4K_SHARD) ? el.need_allreduce
                                  : ((el.fmt == ENGRAM_FMT_SAFETENSORS_FP8) && (tp_ws > 1u));
        if (is_packed_fmt && do_engram_rs) {
            ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>((in_elems + 255ULL) / 256ULL)), dim3(256u), 0u,
                k_ds41_engram_packed_to_bf16, d_eng_packed, d_eng_in_bf16, static_cast<int>(M));
            e->cur_launches++;
            const int32_t rc = (tp_ws == 4u)
                ? be_roce_reducescatter_bf16_mxfp8_4(e->roce, d_eng_in_bf16, d_branch_bf16, in_loc_elems, e->stream)
                : be_roce_reduce_scatter_mxfp8(e->roce, d_eng_in_bf16, d_branch_bf16, in_elems, e->stream);
            if (!check_roce_rc(e, rc, "ds41_dp_engram_rs")) return false;
            e->cur_launches++;
        } else if (is_packed_fmt) {
            const size_t row_off_loc = static_cast<size_t>(tp_rank) * M_loc;
            constexpr size_t kPackedTokStride = static_cast<size_t>(kEngramInDim) + static_cast<size_t>(kEngramInDim >> 5);
            ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>((in_loc_elems + 255ULL) / 256ULL)), dim3(256u), 0u,
                k_ds41_engram_packed_to_bf16,
                d_eng_packed + row_off_loc * kPackedTokStride, d_branch_bf16, static_cast<int>(M_loc));
            e->cur_launches++;
        } else {
            return false;
        }
#ifdef BE_HAS_CUBLASLT
        const uint32_t m_loc_p128 = (M_loc + 127u) & ~127u;
        if (pf_nvfp4_ready && !e->exact_prefill_parity && el.nv4_wkv.w != nullptr && e->lt_handle) {
            const int ek      = static_cast<int>(el.wkv.K);
            const int ek_blk  = ek >> 4;
            const int ek_pad  = (ek_blk + 3) & ~3;
            const unsigned gq = static_cast<unsigned>((static_cast<size_t>(m_loc_p128) * ek_pad * 2ULL + 255ULL) / 256ULL);
            ds41_rt_pdl(e->stream, dim3(gq), dim3(256u), 0u, k_ds41_quant_bf16_to_nvfp4_128x4,
                d_branch_bf16, d_x_fp8, d_x_sc_swz, static_cast<int>(M_loc), ek, static_cast<int>(m_loc_p128), ek_blk, ek_pad);
            e->cur_launches++;
            if (!ds41_cublaslt_nvfp4(
                    e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                    d_x_fp8, d_x_sc_swz, el.nv4_wkv.w, el.nv4_wkv.sc, d_eng_kv_bf16,
                    kDs41Nvfp4ActGScale * el.nv4_wkv.gscale,
                    static_cast<int>(M_loc), static_cast<int>(el.wkv.N), ek,
                    ek, static_cast<int>(el.wkv.N), e->stream)) {
                return false;
            }
            e->cur_launches++;
            if (el.wkv.d_bias != nullptr) {
                const size_t tot = static_cast<size_t>(M_loc) * el.wkv.N;
                ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>((tot + 255ULL) / 256ULL)), dim3(256u), 0u,
                    k_ds41_add_bias_bf16, d_eng_kv_bf16, el.wkv.d_bias, static_cast<int>(M_loc), static_cast<int>(el.wkv.N));
                e->cur_launches++;
            }
        } else if (ds41_is_fast_mxfp8(el.wkv) && el.d_wkv_sc_swz != nullptr && e->lt_handle) {
            const int ek     = static_cast<int>(el.wkv.K);
            const int ek_blk = ek >> 5;
            const int ek_pad = (ek_blk + 3) & ~3;
            const unsigned gq = static_cast<unsigned>((static_cast<size_t>(m_loc_p128) * ek_pad * 4ULL + 255ULL) / 256ULL);
            ds41_rt_pdl(e->stream, dim3(gq), dim3(256u), 0u, k_ds41_quant_bf16_to_mxfp8<true>,
                d_branch_bf16, d_x_fp8, d_x_sc_swz, static_cast<int>(M_loc), ek, static_cast<int>(m_loc_p128), ek_blk, ek_pad);
            e->cur_launches++;
            if (!ds41_cublaslt_mxfp8(
                    e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                    d_x_fp8, d_x_sc_swz,
                    reinterpret_cast<const uint8_t*>(el.wkv.d_w), el.d_wkv_sc_swz,
                    d_eng_kv_bf16,
                    static_cast<int>(M_loc), static_cast<int>(el.wkv.N), ek,
                    ek, static_cast<int>(el.wkv.N), e->stream)) {
                return false;
            }
            e->cur_launches++;
            if (el.wkv.d_bias != nullptr) {
                const size_t tot = static_cast<size_t>(M_loc) * el.wkv.N;
                ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>((tot + 255ULL) / 256ULL)), dim3(256u), 0u,
                    k_ds41_add_bias_bf16, d_eng_kv_bf16, el.wkv.d_bias, static_cast<int>(M_loc), static_cast<int>(el.wkv.N));
                e->cur_launches++;
            }
        } else
#endif
        {
            return false;
        }
        if (bloodengine::cuda_math::be_launch_pdl(
                e->stream, dim3(M_loc), dim3(bloodengine::spark::engram_fp8::kMergedBlockThreads),
                0u, /*enable_pdl=*/true,
                k_ds41_rt_engram_merged_4stream_gate_pdl,
                d_eng_kv_bf16, d_h4, el.d_q_w_bf16, el.d_k_w_bf16,
                d_is_img_loc, static_cast<int>(M_loc), static_cast<int>(hidden_size),
                static_cast<const Ds41GraphStepMeta*>(nullptr)) != cudaSuccess) {
            return false;
        }
        e->cur_launches++;
        return true;
    }

    /* Data-Parallel Full-Head + Full-Shared Encoder Layer (li in 0..19):
     *   - Attention, mHC, QKV, 64H BM=64 FlashMLA (fused wo_a!), wo_a/wo_b, Router, Shared ALL run on M_loc = M/tp_ws!
     *   - Blackwell 345-TFLOPS NVFP4 dense GEMMs + Boundary-128 SWA KV Tail AG (128 KiB vs 4 MiB!) +
     *     Async 2-Half RoCE Overlap on high-priority stream_comm (KV AG behind wq_b; FFN AG behind Shared H0;
     *     RS4 H0 behind Combine H1 + Shared H1; RS4 H1 behind mHC H0)! */
    bool emit_dp_encoder_layer(
        be_engine* e, uint32_t li, uint32_t M, uint32_t M_loc, uint32_t row0, uint32_t eff_start_pos,
        const bloodengine::spark::ds41::Ds41GraphStepMeta& meta_host,
        const uint8_t* d_is_img_loc, bool any_img_tok,
        float*& cur_pre, float*& next_pre, bool& mhc_precomputed)
    {
        using namespace bloodengine::spark::ds41;
        using namespace bloodengine::spark::ds41_rt;
#ifdef BE_HAS_CUBLASLT
        const Layer& L       = layers[li];
        const DpEncLayer& dp = dp_enc_layers[li];
        const uint32_t D          = hidden_size;
        const uint32_t m_loc_p128 = (M_loc + 127u) & ~127u;
        const uint32_t pos_loc    = eff_start_pos + row0;
        const float* layer_inv_f  = L.uses_yarn ? d_yarn_inv_freq : d_std_inv_freq;
        const bool was_mhc_pre    = mhc_precomputed;
        const bool use_nv4        = dp.is_nvfp4 && pf_nvfp4_ready &&
                                    (L.nv4_wq_a.w != nullptr && L.nv4_wkv.w != nullptr &&
                                     (!L.is_idx_src || L.nv4_idx_wq_b.w != nullptr));
        static const bool dp_ov_env = ds41_parse_bool_env("BE_DS41_DP_OVERLAP", true);
        const bool use_overlap    = dp_ov_env && dp_comm_ready && (stream_comm != nullptr) && (tp_ws == 4u);
        const bool use_tail_ag    = (M_loc >= static_cast<uint32_t>(kSwaWindow)) && (d_dp_kv_tail != nullptr);

        auto ag_rf_st = [&](const void* src, void* dst, size_t loc_b, cudaStream_t st, const char* tag) -> bool {
            const int32_t rc = (tp_ws == 4u && (loc_b & 31ULL) == 0ULL &&
                                (reinterpret_cast<uintptr_t>(src) & 15ULL) == 0ULL &&
                                (reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL)
                ? be_roce_allgather_bytes_relayfree_4(e->roce, src, dst, loc_b, st)
                : be_roce_allgather_fp8(e->roce, src, dst, loc_b, st);
            e->cur_launches++;
            return check_roce_rc(e, rc, tag);
        };

        /* A. Attention Pre-mHC + QKV (M_loc rows!) */
        e->prof_mark(be_engine::PB_NORM_HC);
        if (!mhc_precomputed) {
            emit_mhc_sinkhorn20_fast(
                e, d_h4, L.d_hc_attn_fn_bf16, L.d_hc_attn_scale, L.d_hc_attn_base,
                next_pre, d_post, d_comb, M_loc, true);
        } else {
            mhc_precomputed = false;
        }

        e->prof_mark(be_engine::PB_QKV);
        if (use_nv4 && !was_mhc_pre) {
            const int d_kb16   = static_cast<int>(D >> 4u);
            const int d_kb16_p = (d_kb16 + 3) & ~3;
            const unsigned gq  = static_cast<unsigned>((static_cast<size_t>(m_loc_p128) * d_kb16_p * 2ULL + 255ULL) / 256ULL);
            ds41_rt_pdl(e->stream, dim3(gq), dim3(256u), 0u, k_ds41_quant_bf16_to_nvfp4_128x4,
                d_x_norm_bf16, d_x_fp8, d_x_sc_swz,
                static_cast<int>(M_loc), static_cast<int>(D), static_cast<int>(m_loc_p128), d_kb16, d_kb16_p);
            e->cur_launches++;
        }
        if (L.is_kv_src && L.kv_src >= 0 && L.kv_src < kNumKvSources) {
            KvPool& kp = kv_pools[L.kv_src];
            emit_ctrl_proj(e, kp.comp_wkv, kp.d_comp_wkv_sc_swz,
                           d_x_norm_bf16, use_nv4 ? nullptr : d_x_fp8, use_nv4 ? nullptr : d_x_sc_swz,
                           d_dp_ckv_loc, nullptr, false, M_loc, true);
            if (kp.ratio == 2) {
                emit_ctrl_proj(e, kp.comp_wgate, kp.d_comp_wgate_sc_swz,
                               d_x_norm_bf16, use_nv4 ? nullptr : d_x_fp8, use_nv4 ? nullptr : d_x_sc_swz,
                               d_dp_cgate_loc, nullptr, false, M_loc, true);
            }
        }
        if (L.is_idx_src) {
            emit_ctrl_proj(e, L.idx_weights_proj, L.d_idx_wp_sc_swz,
                           d_x_norm_bf16, use_nv4 ? nullptr : d_x_fp8, use_nv4 ? nullptr : d_x_sc_swz,
                           d_iw_bf16, nullptr, false, M_loc, true);
        }

        if (use_nv4) {
            if (!ds41_cublaslt_nvfp4(
                    e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                    d_x_fp8, d_x_sc_swz, L.nv4_wq_a.w, L.nv4_wq_a.sc, d_q_lora_bf16,
                    kDs41Nvfp4ActGScale * L.nv4_wq_a.gscale,
                    static_cast<int>(M_loc), static_cast<int>(q_lora), static_cast<int>(D),
                    static_cast<int>(D), static_cast<int>(q_lora), e->stream)) return false;
            if (!ds41_cublaslt_nvfp4(
                    e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                    d_x_fp8, d_x_sc_swz, L.nv4_wkv.w, L.nv4_wkv.sc, d_dp_kv_loc,
                    kDs41Nvfp4ActGScale * L.nv4_wkv.gscale,
                    static_cast<int>(M_loc), static_cast<int>(head_dim), static_cast<int>(D),
                    static_cast<int>(D), static_cast<int>(head_dim), e->stream)) return false;
        } else {
            if (!ds41_cublaslt_mxfp8(
                    e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                    d_x_fp8, d_x_sc_swz,
                    reinterpret_cast<const uint8_t*>(L.wq_a.d_w), L.d_wq_a_sc_swz,
                    d_q_lora_bf16,
                    static_cast<int>(M_loc), static_cast<int>(q_lora), static_cast<int>(D),
                    static_cast<int>(D), static_cast<int>(q_lora), e->stream)) return false;
            if (!ds41_cublaslt_mxfp8(
                    e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                    d_x_fp8, d_x_sc_swz,
                    reinterpret_cast<const uint8_t*>(L.wkv.d_w), L.d_wkv_sc_swz,
                    d_dp_kv_loc,
                    static_cast<int>(M_loc), static_cast<int>(head_dim), static_cast<int>(D),
                    static_cast<int>(D), static_cast<int>(head_dim), e->stream)) return false;
        }
        e->cur_launches += 2u;

        ds41_rt_pdl(e->stream, dim3(m_loc_p128, 2u), dim3(256u), 0u, k_ds41_qkv_norm_quant_prefill,
            d_q_lora_bf16, L.wq_a.d_bias, L.d_q_norm, d_qlora_fp8, d_qlora_sc,
            d_dp_kv_loc,   L.wkv.d_bias,  L.d_kv_norm, layer_inv_f,
            static_cast<int>(pos_loc), static_cast<int>(M_loc), rms_eps, use_nv4);
        e->cur_launches++;

        /* Kick Boundary-128 SWA KV Tail AG (128 KiB vs 4 MiB!) + L2/8/14 ckv/cgate AG on stream_comm
         * right NOW so RoCE runs 100% concurrently behind 64H wq_b + idx_wq_b + RoPE! */
        const size_t kv_loc_b  = static_cast<size_t>(M_loc) * head_dim * sizeof(__nv_bfloat16);
        const size_t kv_tail_b = static_cast<size_t>(kSwaWindow) * head_dim * sizeof(__nv_bfloat16);
        if (use_overlap) {
            cudaEventRecord(ev_kv_ready, e->stream);
            cudaStreamWaitEvent(stream_comm, ev_kv_ready, 0);
            if (use_tail_ag) {
                if (!ag_rf_st(d_dp_kv_loc + static_cast<size_t>(M_loc - kSwaWindow) * head_dim,
                              d_dp_kv_tail, kv_tail_b, stream_comm, "ds41_dp_kv_tail_ag")) return false;
            } else {
                if (!ag_rf_st(d_dp_kv_loc, d_kv_bf16, kv_loc_b, stream_comm, "ds41_dp_kv_ag")) return false;
            }
            if (L.is_kv_src && L.kv_src >= 0 && L.kv_src < kNumKvSources) {
                if (!ag_rf_st(d_dp_ckv_loc, d_ckv_bf16, kv_loc_b, stream_comm, "ds41_dp_ckv_ag")) return false;
                if (kv_pools[L.kv_src].ratio == 2) {
                    if (!ag_rf_st(d_dp_cgate_loc, d_cgate_bf16, kv_loc_b, stream_comm, "ds41_dp_cgate_ag")) return false;
                }
            }
            cudaEventRecord(ev_kv_ag_done, stream_comm);
        }

        /* Full 64-Head wq_b on M_loc rows! */
        const int full_q_dim = static_cast<int>(num_heads * head_dim);
        if (use_nv4) {
            if (!ds41_cublaslt_nvfp4(
                    e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                    d_qlora_fp8, d_qlora_sc, dp.wq_b_w, dp.wq_b_sc, d_q_bf16,
                    kDs41Nvfp4ActGScale * dp.wq_b_gs,
                    static_cast<int>(M_loc), full_q_dim, static_cast<int>(q_lora),
                    static_cast<int>(q_lora), full_q_dim, e->stream)) return false;
        } else {
            if (!ds41_cublaslt_mxfp8(
                    e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                    d_qlora_fp8, d_qlora_sc, dp.wq_b_w, dp.wq_b_sc, d_q_bf16,
                    static_cast<int>(M_loc), full_q_dim, static_cast<int>(q_lora),
                    static_cast<int>(q_lora), full_q_dim, e->stream)) return false;
        }
        e->cur_launches++;
        if (L.is_idx_src) {
            if (use_nv4) {
                if (!ds41_cublaslt_nvfp4(
                        e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                        d_qlora_fp8, d_qlora_sc, L.nv4_idx_wq_b.w, L.nv4_idx_wq_b.sc, d_iq_bf16,
                        kDs41Nvfp4ActGScale * L.nv4_idx_wq_b.gscale,
                        static_cast<int>(M_loc), static_cast<int>(L.idx_wq_b.N), static_cast<int>(q_lora),
                        static_cast<int>(q_lora), static_cast<int>(L.idx_wq_b.N), e->stream)) return false;
            } else {
                if (!ds41_cublaslt_mxfp8(
                        e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                        d_qlora_fp8, d_qlora_sc,
                        reinterpret_cast<const uint8_t*>(L.idx_wq_b.d_w), L.d_idx_wq_b_sc_swz, d_iq_bf16,
                        static_cast<int>(M_loc), static_cast<int>(L.idx_wq_b.N), static_cast<int>(q_lora),
                        static_cast<int>(q_lora), static_cast<int>(L.idx_wq_b.N), e->stream)) return false;
            }
            e->cur_launches++;
            if (L.idx_wq_b.d_bias != nullptr) {
                const size_t n = static_cast<size_t>(M_loc) * L.idx_wq_b.N;
                ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>((n + 255ULL) / 256ULL)), dim3(256u), 0u,
                    k_ds41_add_bias_bf16, d_iq_bf16, L.idx_wq_b.d_bias, static_cast<int>(M_loc), static_cast<int>(L.idx_wq_b.N));
                e->cur_launches++;
            }
            ds41_rt_pdl(e->stream, dim3(M_loc, (kIndexHeads + 7u) / 8u), dim3(256u), 0u, k_ds41_rope_tail64,
                d_iq_bf16, d_yarn_inv_freq, nullptr, static_cast<int>(pos_loc), static_cast<int>(M_loc),
                kIndexHeads, kIndexHeadDim, 0, static_cast<const Ds41GraphStepMeta*>(nullptr));
            e->cur_launches++;
        }
        ds41_rt_pdl(e->stream, dim3(M_loc, (num_heads + 7u) / 8u), dim3(256u), 0u, k_ds41_rope_tail64,
            d_q_bf16, layer_inv_f, nullptr, static_cast<int>(pos_loc), static_cast<int>(M_loc),
            static_cast<int>(num_heads), static_cast<int>(head_dim), 0, static_cast<const Ds41GraphStepMeta*>(nullptr));
        e->cur_launches++;

        /* Synchronize KV Tail / ckv / cgate AG (or run inline when overlap disabled) */
        e->prof_mark(be_engine::PB_ATTN_KV);
        if (use_overlap) {
            cudaStreamWaitEvent(e->stream, ev_kv_ag_done, 0);
        } else {
            if (use_tail_ag) {
                if (!ag_rf_st(d_dp_kv_loc + static_cast<size_t>(M_loc - kSwaWindow) * head_dim,
                              d_dp_kv_tail, kv_tail_b, e->stream, "ds41_dp_kv_tail_ag")) return false;
            } else {
                if (!ag_rf_st(d_dp_kv_loc, d_kv_bf16, kv_loc_b, e->stream, "ds41_dp_kv_ag")) return false;
            }
            if (L.is_kv_src && L.kv_src >= 0 && L.kv_src < kNumKvSources) {
                if (!ag_rf_st(d_dp_ckv_loc, d_ckv_bf16, kv_loc_b, e->stream, "ds41_dp_ckv_ag")) return false;
                if (kv_pools[L.kv_src].ratio == 2) {
                    if (!ag_rf_st(d_dp_cgate_loc, d_cgate_bf16, kv_loc_b, e->stream, "ds41_dp_cgate_ag")) return false;
                }
            }
        }

        if (L.is_kv_src && L.kv_src >= 0 && L.kv_src < kNumKvSources) {
            const int s = L.kv_src;
            KvPool& kp = kv_pools[s];
            const int comp_start   = meta_host.kv_comp_start[s];
            const int in_has_carry = meta_host.kv_in_carry[s];
            const int n_out        = meta_host.kv_n_out[s];
            if (kp.ratio == 2) {
                if (n_out > 0) {
                    ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(n_out)), dim3(256u), 0u, k_ds41_kv_compress_ratio2,
                        d_ckv_bf16, d_cgate_bf16, kp.d_carry_ckv, kp.d_carry_cgate,
                        kp.d_comp_norm_bf16, kp.d_idx_wk_bf16, kp.d_idx_k_norm_bf16, d_yarn_inv_freq,
                        kp.d_kv_bf16 ? (kp.d_kv_bf16 + static_cast<size_t>(comp_start) * kHeadDim) : nullptr,
                        kp.d_kv_fp4  ? (kp.d_kv_fp4  + static_cast<size_t>(comp_start) * kKvEntryBytes) : nullptr,
                        kp.d_ik_bf16 ? (kp.d_ik_bf16 + static_cast<size_t>(comp_start) * kIndexHeadDim) : nullptr,
                        kp.d_ik_fp4  ? (kp.d_ik_fp4  + static_cast<size_t>(comp_start) * kIndexKeyBytes) : nullptr,
                        comp_start, in_has_carry, n_out, static_cast<const Ds41GraphStepMeta*>(nullptr), -1);
                    e->cur_launches++;
                }
                if (meta_host.kv_out_carry[s] != 0) {
                    ds41_rt_pdl(e->stream, dim3(1u), dim3(256u), 0u, k_ds41_kv_save_ratio2_carry,
                        d_ckv_bf16, d_cgate_bf16, kp.d_carry_ckv, kp.d_carry_cgate, kp.d_carry_pos,
                        static_cast<int>(eff_start_pos), static_cast<int>(M),
                        static_cast<const Ds41GraphStepMeta*>(nullptr), -1);
                    e->cur_launches++;
                }
            } else if (n_out > 0) {
                ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(n_out)), dim3(256u), 0u, k_ds41_kv_compress_ratio1,
                    d_ckv_bf16, kp.d_comp_norm_bf16, kp.d_idx_wk_bf16, kp.d_idx_k_norm_bf16, d_yarn_inv_freq,
                    kp.d_kv_bf16 ? (kp.d_kv_bf16 + static_cast<size_t>(comp_start) * kHeadDim) : nullptr,
                    kp.d_kv_fp4  ? (kp.d_kv_fp4  + static_cast<size_t>(comp_start) * kKvEntryBytes) : nullptr,
                    kp.d_ik_bf16 ? (kp.d_ik_bf16 + static_cast<size_t>(comp_start) * kIndexHeadDim) : nullptr,
                    kp.d_ik_fp4  ? (kp.d_ik_fp4  + static_cast<size_t>(comp_start) * kIndexKeyBytes) : nullptr,
                    comp_start, n_out, static_cast<const Ds41GraphStepMeta*>(nullptr), -1);
                e->cur_launches++;
            }
        }

        const KvPool* active_kp = (L.kv_src >= 0 && L.kv_src < kNumKvSources) ? &kv_pools[L.kv_src] : nullptr;
        const int active_c_len  = (L.kv_src >= 0 && L.kv_src < kNumKvSources) ? meta_host.kv_c_len[L.kv_src] : 0;
        if (L.is_idx_src && active_kp != nullptr) {
            if (active_kp->d_ik_fp4 != nullptr && active_kp->d_ik_bf16 == nullptr) {
                ds41_rt_pdl(e->stream, dim3(M_loc, 1u), dim3(128u), 0u, k_ds41_csa2_score_topk512_mxfp4,
                    d_iq_bf16, d_iw_bf16, active_kp->d_ik_fp4,
                    static_cast<const int32_t*>(nullptr), static_cast<const int32_t*>(nullptr),
                    d_topk_idx, static_cast<int>(pos_loc), static_cast<int>(M_loc),
                    L.ratio, active_c_len, kCandidateTopKBlocks,
                    static_cast<const Ds41GraphStepMeta*>(nullptr), L.kv_src,
                    1, static_cast<float*>(nullptr), static_cast<int32_t*>(nullptr));
            } else {
                ds41_rt_pdl(e->stream, dim3(M_loc), dim3(256u), 0u, k_ds41_csa2_score_topk512,
                    d_iq_bf16, d_iw_bf16, active_kp->d_ik_bf16, active_kp->d_ik_fp4,
                    static_cast<const int32_t*>(nullptr),
                    static_cast<const int32_t*>(nullptr), static_cast<const int32_t*>(nullptr),
                    d_topk_idx, static_cast<int>(pos_loc), static_cast<int>(M_loc),
                    L.ratio, active_c_len, kCandidateTopKBlocks,
                    static_cast<const Ds41GraphStepMeta*>(nullptr), L.kv_src);
            }
            e->cur_launches++;
        }

        /* 64-Head BM=64 FlashMLA (490-TFLOPS NVFP4 QK + FP8 PV when FP4 KV, else BF16 BM=64) with Fused wo_a Quant! */
        static const bool attn_nvf4_env = ds41_parse_bool_env("BE_DS41_ATTN_NVF4", true);
        const int swa_pos0 = (pos_loc > static_cast<uint32_t>(kSwaWindow - 1))
            ? static_cast<int>(pos_loc - static_cast<uint32_t>(kSwaWindow - 1)) : 0;
        const int n_swa = static_cast<int>(pos_loc + M_loc) - swa_pos0;
        const size_t attn_out_cap_b = static_cast<size_t>(scratch_m_cap) * h_loc * head_dim * sizeof(__nv_bfloat16);
        const bool use_attn_nvf4 = use_nv4 && mq64_nvf4_smem_set && attn_nvf4_env && !e->exact_prefill_parity &&
            (d_attn_out_bf16 != nullptr) && (n_swa > 0) &&
            (static_cast<size_t>(n_swa) * kDs41SwaNvf4Stride <= attn_out_cap_b) &&
            (active_kp == nullptr || (active_kp->d_kv_fp4 != nullptr && active_kp->d_kv_bf16 == nullptr));
        if (use_tail_ag) {
            if (tp_rank > 0u) {
                ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(kSwaWindow)), dim3(256u), 0u, k_ds41_kv_commit_swa_ring,
                    d_dp_kv_tail + static_cast<size_t>(tp_rank - 1u) * kSwaWindow * head_dim, L.d_swa_ring,
                    static_cast<const int32_t*>(nullptr),
                    static_cast<int>(pos_loc - kSwaWindow), kSwaWindow,
                    static_cast<const Ds41GraphStepMeta*>(nullptr));
                e->cur_launches++;
            }
            if (use_attn_nvf4) {
                uint8_t* d_swa_nvf4 = reinterpret_cast<uint8_t*>(d_attn_out_bf16);
                ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>((n_swa + 7) / 8)), dim3(256u), 0u,
                    k_ds41_prequant_swa_nvfp4,
                    L.d_swa_ring, d_dp_kv_loc, d_swa_nvf4,
                    static_cast<int>(pos_loc), static_cast<int>(M_loc), swa_pos0, n_swa);
                ds41_rt_pdl(e->stream, dim3(m_loc_p128), dim3(512u), kDs41Mq64Nvf4SmemBytes,
                    k_ds41_kv_joint_swa_comp_sdpa_mq64_nvf4,
                    d_q_bf16, d_swa_nvf4,
                    active_kp ? active_kp->d_kv_fp4 : nullptr,
                    (active_kp != nullptr) ? d_topk_idx : nullptr,
                    dp.attn_sink, layer_inv_f,
                    d_x_fp8, d_x_sc_swz,
                    static_cast<int>(pos_loc), static_cast<int>(M_loc),
                    L.ratio, active_c_len, swa_pos0);
                e->cur_launches += 2u;
            } else {
                auto launch_bm64_tail = [&](auto kernel) {
                    ds41_rt_pdl(e->stream, dim3(m_loc_p128), dim3(512u), kDs41Mq64Bm64SmemBytes, kernel,
                        d_q_bf16, L.d_swa_ring,
                        active_kp ? active_kp->d_kv_bf16 : nullptr,
                        active_kp ? active_kp->d_kv_fp4  : nullptr,
                        (active_kp != nullptr) ? d_topk_idx : nullptr,
                        dp.attn_sink, layer_inv_f,
                        static_cast<__nv_bfloat16*>(nullptr), d_x_fp8, d_x_sc_swz,
                        static_cast<int>(pos_loc), static_cast<int>(M_loc),
                        L.ratio, active_c_len, /*swa_is_ring=*/1, d_dp_kv_loc);
                };
                if (use_nv4) launch_bm64_tail(k_ds41_kv_joint_swa_comp_sdpa_mq64_bm64<true>);
                else         launch_bm64_tail(k_ds41_kv_joint_swa_comp_sdpa_mq64_bm64<false>);
                e->cur_launches++;
            }
            ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(kSwaWindow)), dim3(256u), 0u, k_ds41_kv_commit_swa_ring,
                d_dp_kv_tail + static_cast<size_t>(tp_ws - 1u) * kSwaWindow * head_dim, L.d_swa_ring,
                static_cast<const int32_t*>(nullptr),
                static_cast<int>(eff_start_pos + M - kSwaWindow), kSwaWindow,
                static_cast<const Ds41GraphStepMeta*>(nullptr));
            e->cur_launches++;
        } else {
            const uint32_t back = std::min<uint32_t>(row0, static_cast<uint32_t>(kSwaWindow));
            if (back > 0u) {
                ds41_rt_pdl(e->stream, dim3(back), dim3(256u), 0u, k_ds41_kv_commit_swa_ring,
                    d_kv_bf16 + static_cast<size_t>(row0 - back) * head_dim, L.d_swa_ring,
                    static_cast<const int32_t*>(nullptr),
                    static_cast<int>(pos_loc - back), static_cast<int>(back),
                    static_cast<const Ds41GraphStepMeta*>(nullptr));
                e->cur_launches++;
            }
            if (use_attn_nvf4) {
                uint8_t* d_swa_nvf4 = reinterpret_cast<uint8_t*>(d_attn_out_bf16);
                ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>((n_swa + 7) / 8)), dim3(256u), 0u,
                    k_ds41_prequant_swa_nvfp4,
                    L.d_swa_ring, d_kv_bf16 + static_cast<size_t>(row0) * head_dim, d_swa_nvf4,
                    static_cast<int>(pos_loc), static_cast<int>(M_loc), swa_pos0, n_swa);
                ds41_rt_pdl(e->stream, dim3(m_loc_p128), dim3(512u), kDs41Mq64Nvf4SmemBytes,
                    k_ds41_kv_joint_swa_comp_sdpa_mq64_nvf4,
                    d_q_bf16, d_swa_nvf4,
                    active_kp ? active_kp->d_kv_fp4 : nullptr,
                    (active_kp != nullptr) ? d_topk_idx : nullptr,
                    dp.attn_sink, layer_inv_f,
                    d_x_fp8, d_x_sc_swz,
                    static_cast<int>(pos_loc), static_cast<int>(M_loc),
                    L.ratio, active_c_len, swa_pos0);
                e->cur_launches += 2u;
            } else {
                auto launch_bm64_full = [&](auto kernel) {
                    ds41_rt_pdl(e->stream, dim3(m_loc_p128), dim3(512u), kDs41Mq64Bm64SmemBytes, kernel,
                        d_q_bf16, L.d_swa_ring,
                        active_kp ? active_kp->d_kv_bf16 : nullptr,
                        active_kp ? active_kp->d_kv_fp4  : nullptr,
                        (active_kp != nullptr) ? d_topk_idx : nullptr,
                        dp.attn_sink, layer_inv_f,
                        static_cast<__nv_bfloat16*>(nullptr), d_x_fp8, d_x_sc_swz,
                        static_cast<int>(pos_loc), static_cast<int>(M_loc),
                        L.ratio, active_c_len, /*swa_is_ring=*/1,
                        d_kv_bf16 + static_cast<size_t>(row0) * head_dim);
                };
                if (use_nv4) launch_bm64_full(k_ds41_kv_joint_swa_comp_sdpa_mq64_bm64<true>);
                else         launch_bm64_full(k_ds41_kv_joint_swa_comp_sdpa_mq64_bm64<false>);
                e->cur_launches++;
            }
            const uint32_t tail_c = std::min<uint32_t>(M, static_cast<uint32_t>(kSwaWindow));
            ds41_rt_pdl(e->stream, dim3(tail_c), dim3(256u), 0u, k_ds41_kv_commit_swa_ring,
                d_kv_bf16 + static_cast<size_t>(M - tail_c) * head_dim, L.d_swa_ring,
                static_cast<const int32_t*>(nullptr),
                static_cast<int>(eff_start_pos + M - tail_c), static_cast<int>(tail_c),
                static_cast<const Ds41GraphStepMeta*>(nullptr));
            e->cur_launches++;
        }

        /* Full 8-Group wo_a + Full wo_b on M_loc rows -> ZERO Attention AllReduce! */
        const int full_o_mid = static_cast<int>(o_groups * o_lora);
        if (use_nv4) {
            for (uint32_t g = 0u; g < o_groups; ++g) {
                const uint8_t* x_g  = d_x_fp8    + static_cast<size_t>(g) * M_loc * (kOGroupInDim >> 1);
                const uint8_t* xs_g = d_x_sc_swz + static_cast<size_t>(g) * m_loc_p128 * 256u;
                const uint8_t* w_g  = dp.wo_a_w  + static_cast<size_t>(g) * o_lora * (kOGroupInDim >> 1);
                const uint8_t* ws_g = dp.wo_a_sc + static_cast<size_t>(g) * o_lora * 256u;
                __nv_bfloat16* y_g  = d_o_mid_bf16 + static_cast<size_t>(g) * o_lora;
                if (!ds41_cublaslt_nvfp4(
                        e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                        x_g, xs_g, w_g, ws_g, y_g, kDs41Nvfp4ActGScale * dp.wo_a_gs,
                        static_cast<int>(M_loc), static_cast<int>(o_lora), kOGroupInDim,
                        kOGroupInDim, full_o_mid, e->stream)) return false;
                e->cur_launches++;
            }
            const int mid_kb16   = full_o_mid >> 4;
            const int mid_kb16_p = (mid_kb16 + 3) & ~3;
            const unsigned gq    = static_cast<unsigned>((static_cast<size_t>(m_loc_p128) * mid_kb16_p * 2ULL + 255ULL) / 256ULL);
            ds41_rt_pdl(e->stream, dim3(gq), dim3(256u), 0u, k_ds41_quant_bf16_to_nvfp4_128x4,
                d_o_mid_bf16, d_x_fp8, d_x_sc_swz,
                static_cast<int>(M_loc), full_o_mid, static_cast<int>(m_loc_p128), mid_kb16, mid_kb16_p);
            e->cur_launches++;
            if (!ds41_cublaslt_nvfp4(
                    e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                    d_x_fp8, d_x_sc_swz, dp.wo_b_w, dp.wo_b_sc, d_branch_bf16,
                    kDs41Nvfp4ActGScale * dp.wo_b_gs,
                    static_cast<int>(M_loc), static_cast<int>(D), full_o_mid,
                    full_o_mid, static_cast<int>(D), e->stream)) return false;
            e->cur_launches++;
        } else {
            for (uint32_t g = 0u; g < o_groups; ++g) {
                const uint8_t* x_g  = d_x_fp8    + static_cast<size_t>(g) * M_loc * kOGroupInDim;
                const uint8_t* xs_g = d_x_sc_swz + static_cast<size_t>(g) * m_loc_p128 * 128u;
                const uint8_t* w_g  = dp.wo_a_w  + static_cast<size_t>(g) * o_lora * kOGroupInDim;
                const uint8_t* ws_g = dp.wo_a_sc + static_cast<size_t>(g) * o_lora * 128u;
                __nv_bfloat16* y_g  = d_o_mid_bf16 + static_cast<size_t>(g) * o_lora;
                if (!ds41_cublaslt_mxfp8(
                        e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                        x_g, xs_g, w_g, ws_g, y_g,
                        static_cast<int>(M_loc), static_cast<int>(o_lora), kOGroupInDim,
                        kOGroupInDim, full_o_mid, e->stream)) return false;
                e->cur_launches++;
            }
            const int mid_kb     = full_o_mid >> 5;
            const int mid_kb_pad = (mid_kb + 3) & ~3;
            const unsigned gq    = static_cast<unsigned>((static_cast<size_t>(m_loc_p128) * mid_kb_pad * 4ULL + 255ULL) / 256ULL);
            ds41_rt_pdl(e->stream, dim3(gq), dim3(256u), 0u, k_ds41_quant_bf16_to_mxfp8<true>,
                d_o_mid_bf16, d_x_fp8, d_x_sc_swz,
                static_cast<int>(M_loc), full_o_mid, static_cast<int>(m_loc_p128), mid_kb, mid_kb_pad);
            e->cur_launches++;
            if (!ds41_cublaslt_mxfp8(
                    e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                    d_x_fp8, d_x_sc_swz, dp.wo_b_w, dp.wo_b_sc, d_branch_bf16,
                    static_cast<int>(M_loc), static_cast<int>(D), full_o_mid,
                    full_o_mid, static_cast<int>(D), e->stream)) return false;
            e->cur_launches++;
        }

        /* B. Single-Pass Fused Post-Attn mHC + FFN Sinkhorn + Collapse + Norm + NVFP4/MXFP8 on M_loc rows! */
        e->prof_mark(be_engine::PB_NORM_HC);
        if (D == static_cast<uint32_t>(kHiddenSize)) {
            const unsigned g_mhc = (m_loc_p128 + 15u) >> 4u;
            ds41_rt_pdl(e->stream, dim3(g_mhc), dim3(256u), 0u,
                k_ds41_mhc_post_combine_fn_sinkhorn_pf_tc,
                d_h4, d_branch_bf16, d_post, d_comb, d_h4,
                next_pre, L.d_hc_ffn_fn_bf16, L.d_hc_ffn_scale, L.d_hc_ffn_base, L.d_ffn_norm_bf16,
                cur_pre, d_post, d_comb, d_x_norm_bf16, d_x_fp8, d_x_sc_swz,
                static_cast<int>(M_loc), rms_eps, use_nv4);
            e->cur_launches++;
            std::swap(cur_pre, next_pre);
        } else {
            emit_mhc_post_combine_and_next_collapse(e, d_branch_bf16, next_pre, L.d_ffn_norm_bf16, M_loc, true);
            std::swap(cur_pre, next_pre);
            emit_mhc_sinkhorn20_fast(
                e, d_h4, L.d_hc_ffn_fn_bf16, L.d_hc_ffn_scale, L.d_hc_ffn_base,
                next_pre, d_post, d_comb, M_loc, true);
        }

        /* C. DP Router + Packed FFN AG + DP Shared + Full-M MXFP4 MoE + 2-Half Async RS4! */
        e->prof_mark(be_engine::PB_MOE_MLP);
        const bool use_vl_router = (L.d_router_bias_vl != nullptr) && any_img_tok && (d_is_img_loc != nullptr);
        emit_ctrl_proj(e, L.moe_router, L.d_router_sc_swz,
                       d_x_norm_bf16, nullptr, nullptr, nullptr, e->d_moe_grp_logits, true, M_loc, false);
        launch_ds41_moe_router_topk(
            e->d_moe_grp_logits, L.d_router_bias,
            use_vl_router ? L.d_router_bias_vl : nullptr,
            use_vl_router ? d_is_img_loc : nullptr,
            moe_sc.d_top_ids, moe_sc.d_top_w,
            static_cast<int>(M_loc), static_cast<int>(num_experts), static_cast<int>(top_k),
            routed_scale, e->stream);
        e->cur_launches++;

        /* Helper: Run DP Full Shared Expert on contiguous slice [r_off .. r_off + r_cnt), where r_off & 127 == 0!
         * Uses idle d_x_norm_f32 for SwiGLU quantized activation so d_x_fp8/d_x_sc_swz stays intact for Half 1! */
        auto run_dp_shared_slice = [&](uint32_t r_off, uint32_t r_cnt) -> bool {
            const int full_sh_i = static_cast<int>(kMoeInterSize);
            const uint32_t rc_p128 = (r_cnt + 127u) & ~127u;
            uint8_t* act_q  = reinterpret_cast<uint8_t*>(d_x_norm_f32);
            uint8_t* act_sc = act_q + ((static_cast<size_t>(r_cnt) * full_sh_i + 255ULL) & ~255ULL);
            __nv_bfloat16* sh_out = d_dp_sh_out + static_cast<size_t>(r_off) * D;
            if (use_nv4) {
                const uint8_t* x_q  = d_x_fp8    + static_cast<size_t>(r_off) * (D >> 1u);
                const uint8_t* x_sc = d_x_sc_swz + static_cast<size_t>(r_off) * (D >> 4u);
                if (!ds41_cublaslt_nvfp4(
                        e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                        x_q, x_sc, dp.sh_g_w, dp.sh_g_sc, d_sh_gate_bf16,
                        kDs41Nvfp4ActGScale * dp.sh_g_gs,
                        static_cast<int>(r_cnt), full_sh_i, static_cast<int>(D),
                        static_cast<int>(D), full_sh_i, e->stream)) return false;
                if (!ds41_cublaslt_nvfp4(
                        e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                        x_q, x_sc, dp.sh_u_w, dp.sh_u_sc, d_sh_up_bf16,
                        kDs41Nvfp4ActGScale * dp.sh_u_gs,
                        static_cast<int>(r_cnt), full_sh_i, static_cast<int>(D),
                        static_cast<int>(D), full_sh_i, e->stream)) return false;
                const int sh_kb16   = full_sh_i >> 4;
                const int sh_kb16_p = (sh_kb16 + 3) & ~3;
                const unsigned gq   = static_cast<unsigned>((static_cast<size_t>(rc_p128) * sh_kb16_p * 2ULL + 255ULL) / 256ULL);
                ds41_rt_pdl(e->stream, dim3(gq), dim3(256u), 0u, k_ds41_swiglu_clamp10_quant_nvfp4_128x4,
                    d_sh_gate_bf16, d_sh_up_bf16, act_q, act_sc,
                    static_cast<int>(r_cnt), full_sh_i, static_cast<int>(rc_p128), sh_kb16, sh_kb16_p, kSwiGluClamp);
                if (!ds41_cublaslt_nvfp4(
                        e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                        act_q, act_sc, dp.sh_d_w, dp.sh_d_sc, sh_out,
                        kDs41Nvfp4ActGScale * dp.sh_d_gs,
                        static_cast<int>(r_cnt), static_cast<int>(D), full_sh_i,
                        full_sh_i, static_cast<int>(D), e->stream)) return false;
            } else {
                const uint8_t* x_q  = d_x_fp8    + static_cast<size_t>(r_off) * D;
                const uint8_t* x_sc = d_x_sc_swz + static_cast<size_t>(r_off) * (D >> 5u);
                if (!ds41_cublaslt_mxfp8(
                        e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                        x_q, x_sc, dp.sh_g_w, dp.sh_g_sc, d_sh_gate_bf16,
                        static_cast<int>(r_cnt), full_sh_i, static_cast<int>(D),
                        static_cast<int>(D), full_sh_i, e->stream)) return false;
                if (!ds41_cublaslt_mxfp8(
                        e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                        x_q, x_sc, dp.sh_u_w, dp.sh_u_sc, d_sh_up_bf16,
                        static_cast<int>(r_cnt), full_sh_i, static_cast<int>(D),
                        static_cast<int>(D), full_sh_i, e->stream)) return false;
                const int sh_kb     = full_sh_i >> 5;
                const int sh_kb_pad = (sh_kb + 3) & ~3;
                const unsigned gq   = static_cast<unsigned>((static_cast<size_t>(rc_p128) * sh_kb_pad * 4ULL + 255ULL) / 256ULL);
                ds41_rt_pdl(e->stream, dim3(gq), dim3(256u), 0u, k_ds41_swiglu_clamp10_quant_128x4,
                    d_sh_gate_bf16, d_sh_up_bf16, act_q, act_sc,
                    static_cast<int>(r_cnt), full_sh_i, static_cast<int>(rc_p128), sh_kb, sh_kb_pad, kSwiGluClamp);
                if (!ds41_cublaslt_mxfp8(
                        e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                        act_q, act_sc, dp.sh_d_w, dp.sh_d_sc, sh_out,
                        static_cast<int>(r_cnt), static_cast<int>(D), full_sh_i,
                        full_sh_i, static_cast<int>(D), e->stream)) return false;
            }
            e->cur_launches += 4u;
            return true;
        };

        const int gu_N    = static_cast<int>(L.fp4_gate.N);
        const int gu_K    = static_cast<int>(L.fp4_gate.K);
        const int dn_N    = static_cast<int>(L.fp4_down.N);
        const int dn_K    = static_cast<int>(L.fp4_down.K);
        const int gu_Kpad = (gu_K + 127) & ~127;
        const int dn_Kpad = (dn_K + 127) & ~127;
        const int x_half  = gu_Kpad >> 1;
        const int x_blk   = gu_Kpad >> 5;
        const int ids_off = (x_half + x_blk + 15) & ~15;
        const int wts_off = (ids_off + static_cast<int>(top_k) * 4 + 15) & ~15;
        const int pkt_b   = (wts_off + static_cast<int>(top_k) * 4 + 31) & ~31;

        const bool use_2half = use_overlap && dp.has_shared && (D == static_cast<uint32_t>(kHiddenSize)) &&
                               (M_loc >= 256u) && ((M_loc & 255u) == 0u);

        /* Quantize M_loc rows to MXFP4 -> Pack [x_fp4 | x_sc | top_ids | top_w] -> Async FFN AG! */
        const size_t x_blks_loc = static_cast<size_t>(M_loc) * static_cast<size_t>(x_blk);
        ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>((x_blks_loc + 7ULL) / 8ULL)), dim3(256u), 0u,
            k_ds41_pf_prep_bf16_to_mxfp4,
            d_x_norm_bf16, d_jmoe_pf_x_fp8, d_jmoe_pf_x_sc_u8, static_cast<int>(M_loc), gu_K, gu_Kpad);
        ds41_rt_pdl(e->stream, dim3(M_loc), dim3(256u), 0u, k_ds41_pack_ffn_ag_mxfp4,
            d_jmoe_pf_x_fp8, d_jmoe_pf_x_sc_u8, moe_sc.d_top_ids, moe_sc.d_top_w,
            d_dp_ffn_pkt_loc, static_cast<int>(M_loc), x_half, x_blk, static_cast<int>(top_k), pkt_b);
        e->cur_launches += 2u;

        if (use_2half) {
            const uint32_t M_h_loc = M_loc >> 1u;
            cudaEventRecord(ev_ffn_prep_done, e->stream);
            cudaStreamWaitEvent(stream_comm, ev_ffn_prep_done, 0);
            if (!ag_rf_st(d_dp_ffn_pkt_loc, d_dp_ffn_pkt_all, static_cast<size_t>(M_loc) * pkt_b,
                          stream_comm, "ds41_dp_ffn_ag")) return false;
            cudaEventRecord(ev_ffn_ag_done, stream_comm);
            /* Hide Packed FFN AG behind DP Shared Half 0! */
            if (!run_dp_shared_slice(0u, M_h_loc)) return false;
            cudaStreamWaitEvent(e->stream, ev_ffn_ag_done, 0);
        } else {
            if (dp.has_shared && !run_dp_shared_slice(0u, M_loc)) return false;
            if (!ag_rf_st(d_dp_ffn_pkt_loc, d_dp_ffn_pkt_all, static_cast<size_t>(M_loc) * pkt_b,
                          e->stream, "ds41_dp_ffn_ag")) return false;
        }
        ds41_rt_pdl(e->stream, dim3(M), dim3(256u), 0u, k_ds41_unpack_ffn_ag_mxfp4,
            d_dp_ffn_pkt_all, d_jmoe_pf_x_fp8, d_jmoe_pf_x_sc_u8, moe_sc.d_top_ids, moe_sc.d_top_w,
            static_cast<int>(M), x_half, x_blk, static_cast<int>(top_k), pkt_b);
        e->cur_launches++;

        /* Full-M 384E Routed MXFP4 MoE (BM=32/64/128/256 register-prefetched OMMA.SF + FP8 Down!) */
        const int sms    = ds41_device_sm_count();
        const int routes = static_cast<int>(M * top_k);
        const int e_loc  = static_cast<int>(ep_end - ep_start);
        const int gu_nb  = (gu_N + 63) / 64;
        const int dn_nb  = (dn_N + 127) / 128;
        const int pf_b0  = sms * 4, pf_b1 = sms * 3, pf_b2 = sms * 2, pf_b3 = sms;
        const uint8_t* g_pk = L.fp4_gate.d_w, *g_sc = L.fp4_gate.d_s;
        const uint8_t* u_pk = L.fp4_up.d_w,   *u_sc = L.fp4_up.d_s;
        const uint8_t* d_pk = L.fp4_down.d_w, *d_sc = L.fp4_down.d_s;
        ds41_rt_pdl(e->stream, dim3(1u), dim3(256u), 0u, k_ds41_pf_sort_and_tile_b4,
            moe_sc.d_top_ids, d_jmoe_exp_offs, d_jmoe_sorted_slots, d_jmoe_inv_sorted_pos,
            d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
            routes, static_cast<int>(ep_start), static_cast<int>(ep_end), gu_nb, gu_nb, gu_nb, gu_nb);
        ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(pf_b0)), dim3(256u), 0u, k_ds41_mxfp4_pf_k64_v2<32, true>,
            d_jmoe_pf_x_fp8, d_jmoe_pf_x_sc_u8, d_jmoe_sorted_slots, d_jmoe_tile_meta,
            d_jmoe_num_tiles, d_jmoe_tile_ctr, g_pk, g_sc, u_pk, u_sc,
            static_cast<__nv_bfloat16*>(nullptr), d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8,
            gu_N, dn_Kpad, gu_K, gu_Kpad, static_cast<int>(top_k), kSwiGluClamp, 0);
        ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(pf_b1)), dim3(256u), 0u, k_ds41_mxfp4_pf_k64_v2<64, true>,
            d_jmoe_pf_x_fp8, d_jmoe_pf_x_sc_u8, d_jmoe_sorted_slots, d_jmoe_tile_meta,
            d_jmoe_num_tiles, d_jmoe_tile_ctr, g_pk, g_sc, u_pk, u_sc,
            static_cast<__nv_bfloat16*>(nullptr), d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8,
            gu_N, dn_Kpad, gu_K, gu_Kpad, static_cast<int>(top_k), kSwiGluClamp, 1);
        ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(pf_b2)), dim3(256u), 0u, k_ds41_mxfp4_pf_k64_v2<128, true>,
            d_jmoe_pf_x_fp8, d_jmoe_pf_x_sc_u8, d_jmoe_sorted_slots, d_jmoe_tile_meta,
            d_jmoe_num_tiles, d_jmoe_tile_ctr, g_pk, g_sc, u_pk, u_sc,
            static_cast<__nv_bfloat16*>(nullptr), d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8,
            gu_N, dn_Kpad, gu_K, gu_Kpad, static_cast<int>(top_k), kSwiGluClamp, 2);
        ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(pf_b3)), dim3(512u), 0u, k_ds41_mxfp4_pf_k64_bm256_v2<true>,
            d_jmoe_pf_x_fp8, d_jmoe_pf_x_sc_u8, d_jmoe_sorted_slots, d_jmoe_tile_meta,
            d_jmoe_num_tiles, d_jmoe_tile_ctr, g_pk, g_sc, u_pk, u_sc,
            static_cast<__nv_bfloat16*>(nullptr), d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8,
            gu_N, dn_Kpad, gu_K, gu_Kpad, static_cast<int>(top_k), kSwiGluClamp, 3);
        ds41_rt_pdl(e->stream, dim3(1u), dim3(256u), 0u, k_ds41_pf_build_tiles_b4,
            d_jmoe_exp_offs, d_jmoe_tile_meta, d_jmoe_num_tiles, d_jmoe_tile_ctr,
            e_loc, dn_nb, dn_nb, dn_nb, dn_nb);
        uint8_t* dn_fp8_out = reinterpret_cast<uint8_t*>(d_jmoe_down_slot_bf16);
        uint8_t* dn_sc_out  = dn_fp8_out + static_cast<size_t>(routes) * static_cast<size_t>(dn_N);
        ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(pf_b0)), dim3(256u), 0u, k_ds41_mxfp4_pf_k64_v2<32, false>,
            d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8, d_jmoe_sorted_slots, d_jmoe_tile_meta,
            d_jmoe_num_tiles, d_jmoe_tile_ctr, d_pk, d_sc,
            static_cast<const uint8_t*>(nullptr), static_cast<const uint8_t*>(nullptr),
            static_cast<__nv_bfloat16*>(nullptr), dn_fp8_out, dn_sc_out,
            dn_N, dn_N, dn_K, dn_Kpad, static_cast<int>(top_k), 0.0f, 0);
        ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(pf_b1)), dim3(256u), 0u, k_ds41_mxfp4_pf_k64_v2<64, false>,
            d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8, d_jmoe_sorted_slots, d_jmoe_tile_meta,
            d_jmoe_num_tiles, d_jmoe_tile_ctr, d_pk, d_sc,
            static_cast<const uint8_t*>(nullptr), static_cast<const uint8_t*>(nullptr),
            static_cast<__nv_bfloat16*>(nullptr), dn_fp8_out, dn_sc_out,
            dn_N, dn_N, dn_K, dn_Kpad, static_cast<int>(top_k), 0.0f, 1);
        ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(pf_b2)), dim3(256u), 0u, k_ds41_mxfp4_pf_k64_v2<128, false>,
            d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8, d_jmoe_sorted_slots, d_jmoe_tile_meta,
            d_jmoe_num_tiles, d_jmoe_tile_ctr, d_pk, d_sc,
            static_cast<const uint8_t*>(nullptr), static_cast<const uint8_t*>(nullptr),
            static_cast<__nv_bfloat16*>(nullptr), dn_fp8_out, dn_sc_out,
            dn_N, dn_N, dn_K, dn_Kpad, static_cast<int>(top_k), 0.0f, 2);
        ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(pf_b3)), dim3(512u), 0u, k_ds41_mxfp4_pf_k64_bm256_v2<false>,
            d_jmoe_pf_mid_fp8, d_jmoe_pf_mid_sc_u8, d_jmoe_sorted_slots, d_jmoe_tile_meta,
            d_jmoe_num_tiles, d_jmoe_tile_ctr, d_pk, d_sc,
            static_cast<const uint8_t*>(nullptr), static_cast<const uint8_t*>(nullptr),
            static_cast<__nv_bfloat16*>(nullptr), dn_fp8_out, dn_sc_out,
            dn_N, dn_N, dn_K, dn_Kpad, static_cast<int>(top_k), 0.0f, 3);
        e->cur_launches += 10u;

        const bool next_is_eng = engram_active &&
                                 ((li + 1u == static_cast<uint32_t>(kEngramLayers[0])) ||
                                  (li + 1u == static_cast<uint32_t>(kEngramLayers[1])));
        const bool next_fused  = (li + 1u < kNumEncoderLayers && !next_is_eng && D == static_cast<uint32_t>(kHiddenSize));
        const bool next_nv4    = next_fused && dp_enc_layers[li + 1u].is_nvfp4 && pf_nvfp4_ready &&
                                 (layers[li + 1u].nv4_wq_a.w != nullptr && layers[li + 1u].nv4_wkv.w != nullptr &&
                                  (!layers[li + 1u].is_idx_src || layers[li + 1u].nv4_idx_wq_b.w != nullptr));

        if (use_2half) {
            /* 2-Half Pipelined Direct-to-NIC Combine+RS4 + DP Shared Half 1 + End-of-Layer mHC! */
            static const bool direct_rs4_env = ds41_parse_bool_env("BE_DS41_DIRECT_RS4", true);
            const uint32_t M_h_loc   = M_loc >> 1u;
            const uint32_t M_h       = M >> 1u;
            const size_t   h_elems   = static_cast<size_t>(M_h_loc) * D;
            const dim3     cgrid_h(((D >> 4u) + 159u) / 160u, M_h);

            if (direct_rs4_env && tp_ws == 4u && ev_xchg_h0_done != nullptr &&
                be_roce_rs4_mxfp8_try_combine_pack_half(
                    e->roce, dn_fp8_out, dn_sc_out, d_jmoe_inv_sorted_pos,
                    moe_sc.d_top_ids, moe_sc.d_top_w, d_branch_bf16,
                    static_cast<int>(M_loc), static_cast<int>(M_h_loc), 0,
                    static_cast<int>(D), static_cast<int>(top_k),
                    static_cast<int>(ep_start), static_cast<int>(ep_end), e->stream)) {
                e->cur_launches++;
                cudaEventRecord(ev_moe_comb_h0, e->stream);
                cudaStreamWaitEvent(stream_comm, ev_moe_comb_h0, 0);
                if (!check_roce_rc(e, be_roce_rs4_mxfp8_finish_prepacked_add(
                        e->roce, d_branch_bf16, d_x_norm_bf16, d_dp_sh_out, h_elems,
                        ev_xchg_h0_done, stream_comm), "ds41_dp_moe_rs_h0")) return false;
                cudaEventRecord(ev_rs_h0_done, stream_comm);
                e->cur_launches++;

                /* Overlap DP Shared(Half 1) behind xchg(Half 0); wait for xchg(Half 0) slot advance before direct-packing Half 1! */
                if (!run_dp_shared_slice(M_h_loc, M_h_loc)) return false;
                cudaStreamWaitEvent(e->stream, ev_xchg_h0_done, 0);
                if (!be_roce_rs4_mxfp8_try_combine_pack_half(
                        e->roce, dn_fp8_out, dn_sc_out, d_jmoe_inv_sorted_pos,
                        moe_sc.d_top_ids, moe_sc.d_top_w, d_branch_bf16 + h_elems,
                        static_cast<int>(M_loc), static_cast<int>(M_h_loc), 1,
                        static_cast<int>(D), static_cast<int>(top_k),
                        static_cast<int>(ep_start), static_cast<int>(ep_end), e->stream)) return false;
                e->cur_launches++;
                cudaEventRecord(ev_moe_comb_h1, e->stream);
                cudaStreamWaitEvent(stream_comm, ev_moe_comb_h1, 0);
                if (!check_roce_rc(e, be_roce_rs4_mxfp8_finish_prepacked_add(
                        e->roce, d_branch_bf16 + h_elems, d_x_norm_bf16 + h_elems, d_dp_sh_out + h_elems, h_elems,
                        nullptr, stream_comm), "ds41_dp_moe_rs_h1")) return false;
                cudaEventRecord(ev_rs_h1_done, stream_comm);
                e->cur_launches++;
            } else {
                /* Combine Half 0 -> kick RS4(Half 0) + Fused Shared Add on stream_comm! */
                ds41_rt_pdl(e->stream, cgrid_h, dim3(160u), 0u, k_ds41_moe_combine_mxfp8_half,
                    dn_fp8_out, dn_sc_out, d_jmoe_inv_sorted_pos,
                    moe_sc.d_top_ids, moe_sc.d_top_w, d_branch_bf16,
                    static_cast<int>(M_loc), static_cast<int>(M_h_loc), static_cast<int>(tp_ws), 0,
                    static_cast<int>(D), static_cast<int>(top_k),
                    static_cast<int>(ep_start), static_cast<int>(ep_end));
                e->cur_launches++;
                cudaEventRecord(ev_moe_comb_h0, e->stream);
                cudaStreamWaitEvent(stream_comm, ev_moe_comb_h0, 0);
                if (!check_roce_rc(e, be_roce_reducescatter_bf16_mxfp8_4_add(
                        e->roce, d_branch_bf16, d_x_norm_bf16, d_dp_sh_out, h_elems, stream_comm), "ds41_dp_moe_rs_h0")) return false;
                cudaEventRecord(ev_rs_h0_done, stream_comm);
                e->cur_launches++;

                /* Hide RS4(Half 0) behind Combine(Half 1) + DP Shared(Half 1)! */
                ds41_rt_pdl(e->stream, cgrid_h, dim3(160u), 0u, k_ds41_moe_combine_mxfp8_half,
                    dn_fp8_out, dn_sc_out, d_jmoe_inv_sorted_pos,
                    moe_sc.d_top_ids, moe_sc.d_top_w, d_branch_bf16 + static_cast<size_t>(M_h) * D,
                    static_cast<int>(M_loc), static_cast<int>(M_h_loc), static_cast<int>(tp_ws), 1,
                    static_cast<int>(D), static_cast<int>(top_k),
                    static_cast<int>(ep_start), static_cast<int>(ep_end));
                e->cur_launches++;
                if (!run_dp_shared_slice(M_h_loc, M_h_loc)) return false;
                cudaEventRecord(ev_moe_comb_h1, e->stream);
                cudaStreamWaitEvent(stream_comm, ev_moe_comb_h1, 0);
                if (!check_roce_rc(e, be_roce_reducescatter_bf16_mxfp8_4_add(
                        e->roce, d_branch_bf16 + static_cast<size_t>(M_h) * D,
                        d_x_norm_bf16 + h_elems, d_dp_sh_out + h_elems, h_elems, stream_comm), "ds41_dp_moe_rs_h1")) return false;
                cudaEventRecord(ev_rs_h1_done, stream_comm);
                e->cur_launches++;
            }

            /* Hide RS4(Half 1) behind End-of-Layer mHC(Half 0)! */
            e->prof_mark(be_engine::PB_NORM_HC);
            const unsigned g_mhc_h = (M_h_loc + 15u) >> 4u;
            cudaStreamWaitEvent(e->stream, ev_rs_h0_done, 0);
            if (next_fused) {
                const Layer& Lnext = layers[li + 1u];
                ds41_rt_pdl(e->stream, dim3(g_mhc_h), dim3(256u), 0u,
                    k_ds41_mhc_post_combine_fn_sinkhorn_pf_tc,
                    d_h4, d_x_norm_bf16, d_post, d_comb, d_h4,
                    next_pre, Lnext.d_hc_attn_fn_bf16, Lnext.d_hc_attn_scale, Lnext.d_hc_attn_base, Lnext.d_attn_norm_bf16,
                    cur_pre, d_post, d_comb, d_x_norm_bf16, d_x_fp8, d_x_sc_swz,
                    static_cast<int>(M_h_loc), rms_eps, next_nv4);
            } else {
                launch_ds41_mhc_post_combine(
                    d_h4, d_x_norm_bf16, d_post, d_comb, d_h4,
                    static_cast<int>(M_h_loc), static_cast<int>(D), nullptr, e->stream);
            }
            e->cur_launches++;

            /* Finish End-of-Layer mHC(Half 1)! */
            cudaStreamWaitEvent(e->stream, ev_rs_h1_done, 0);
            if (next_fused) {
                const Layer& Lnext = layers[li + 1u];
                const size_t xq_h_off = next_nv4 ? (static_cast<size_t>(M_h_loc) * (D >> 1u)) : (static_cast<size_t>(M_h_loc) * D);
                const size_t xs_h_off = next_nv4 ? (static_cast<size_t>(M_h_loc) * (D >> 4u)) : (static_cast<size_t>(M_h_loc) * (D >> 5u));
                ds41_rt_pdl(e->stream, dim3(g_mhc_h), dim3(256u), 0u,
                    k_ds41_mhc_post_combine_fn_sinkhorn_pf_tc,
                    d_h4 + static_cast<size_t>(M_h_loc) * kHcMult * D,
                    d_x_norm_bf16 + h_elems,
                    d_post + static_cast<size_t>(M_h_loc) * 4u,
                    d_comb + static_cast<size_t>(M_h_loc) * 16u,
                    d_h4 + static_cast<size_t>(M_h_loc) * kHcMult * D,
                    next_pre + static_cast<size_t>(M_h_loc) * 4u,
                    Lnext.d_hc_attn_fn_bf16, Lnext.d_hc_attn_scale, Lnext.d_hc_attn_base, Lnext.d_attn_norm_bf16,
                    cur_pre + static_cast<size_t>(M_h_loc) * 4u,
                    d_post + static_cast<size_t>(M_h_loc) * 4u,
                    d_comb + static_cast<size_t>(M_h_loc) * 16u,
                    d_x_norm_bf16 + h_elems,
                    d_x_fp8 + xq_h_off,
                    d_x_sc_swz + xs_h_off,
                    static_cast<int>(M_h_loc), rms_eps, next_nv4);
                mhc_precomputed = true;
            } else {
                launch_ds41_mhc_post_combine(
                    d_h4 + static_cast<size_t>(M_h_loc) * kHcMult * D,
                    d_x_norm_bf16 + h_elems,
                    d_post + static_cast<size_t>(M_h_loc) * 4u,
                    d_comb + static_cast<size_t>(M_h_loc) * 16u,
                    d_h4 + static_cast<size_t>(M_h_loc) * kHcMult * D,
                    static_cast<int>(M_h_loc), static_cast<int>(D), nullptr, e->stream);
            }
            e->cur_launches++;
        } else {
            const dim3 cgrid(((D >> 3u) + 255u) / 256u, M);
            ds41_rt_pdl(e->stream, cgrid, dim3(256u), 0u, k_ds41_moe_combine_mxfp8,
                dn_fp8_out, dn_sc_out, d_jmoe_inv_sorted_pos,
                moe_sc.d_top_ids, moe_sc.d_top_w, d_branch_bf16,
                static_cast<int>(M), static_cast<int>(D), static_cast<int>(top_k),
                static_cast<int>(ep_start), static_cast<int>(ep_end), /*add_to_y=*/false);
            e->cur_launches++;

            const size_t loc_elems = static_cast<size_t>(M_loc) * D;
            const int32_t rs_rc = (tp_ws == 4u)
                ? be_roce_reducescatter_bf16_mxfp8_4_add(e->roce, d_branch_bf16, d_x_norm_bf16,
                    dp.has_shared ? d_dp_sh_out : nullptr, loc_elems, e->stream)
                : be_roce_reduce_scatter_mxfp8(e->roce, d_branch_bf16, d_x_norm_bf16, static_cast<size_t>(M) * D, e->stream);
            if (!check_roce_rc(e, rs_rc, "ds41_dp_moe_rs")) return false;
            e->cur_launches++;
            if (dp.has_shared && tp_ws != 4u) {
                const size_t n8 = loc_elems >> 3u;
                ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>((n8 + 255ULL) / 256ULL)), dim3(256u), 0u,
                    k_ds41_bf16_add_inplace, d_x_norm_bf16, d_dp_sh_out, loc_elems);
                e->cur_launches++;
            }

            e->prof_mark(be_engine::PB_NORM_HC);
            if (next_fused) {
                const Layer& Lnext = layers[li + 1u];
                const unsigned g_mhc = (m_loc_p128 + 15u) >> 4u;
                ds41_rt_pdl(e->stream, dim3(g_mhc), dim3(256u), 0u,
                    k_ds41_mhc_post_combine_fn_sinkhorn_pf_tc,
                    d_h4, d_x_norm_bf16, d_post, d_comb, d_h4,
                    next_pre, Lnext.d_hc_attn_fn_bf16, Lnext.d_hc_attn_scale, Lnext.d_hc_attn_base, Lnext.d_attn_norm_bf16,
                    cur_pre, d_post, d_comb, d_x_norm_bf16, d_x_fp8, d_x_sc_swz,
                    static_cast<int>(M_loc), rms_eps, next_nv4);
                e->cur_launches++;
                mhc_precomputed = true;
            } else if (li + 1u < kNumEncoderLayers && !next_is_eng) {
                emit_mhc_post_combine_and_next_collapse(e, d_x_norm_bf16, next_pre, layers[li + 1u].d_attn_norm_bf16, M_loc, true);
            } else {
                launch_ds41_mhc_post_combine(
                    d_h4, d_x_norm_bf16, d_post, d_comb, d_h4,
                    static_cast<int>(M_loc), static_cast<int>(D), nullptr, e->stream);
                e->cur_launches++;
            }
        }
        std::swap(cur_pre, next_pre);
        return true;
#else
        (void)e; (void)li; (void)M; (void)M_loc; (void)row0; (void)eff_start_pos;
        (void)meta_host; (void)d_is_img_loc; (void)any_img_tok; (void)cur_pre; (void)next_pre; (void)mhc_precomputed;
        return false;
#endif
    }

    /* Emit Segment `seg_idx` of `num_segs` (num_segs==3: L0 | L1..L13 | L14..L39+Head; num_segs==1: ALL).
     * Shared verbatim by BOTH CUDA Graph Capture AND Eager Execution -> 100% 0-ULP parity! */
    bool emit_segment(
        be_engine* e, uint32_t seg_idx, uint32_t num_segs,
        const int32_t* d_ids_eff, uint32_t M, uint32_t eff_start_pos,
        const bloodengine::spark::ds41::Ds41GraphStepMeta* d_meta_eff,
        const bloodengine::spark::ds41::Ds41GraphStepMeta& meta_host,
        const uint8_t* d_is_img_eff, bool any_img_tok, bool compute_logits)
    {
        using namespace bloodengine::spark::ds41;
        using namespace bloodengine::spark::ds41_rt;
        const uint32_t D       = hidden_size;
        const bool     use_swz = (M >= 17u);

        /* Because every layer swaps (cur_pre, next_pre) twice, every segment starts with (d_pre_a, d_pre_b)! */
        float* cur_pre  = d_pre_a;
        float* next_pre = d_pre_b;

        /* RAII guard so zero-memcpy Causal Decoder Pyramid pointer shifts ALWAYS restore cleanly! */
        struct PyramidPtrGuard {
            Ds41Runtime* rt;
            __nv_bfloat16* orig_h4;
            int32_t* orig_topk;
            int32_t* orig_l20_blk;
            int32_t* orig_l20_cnt;
            ~PyramidPtrGuard() {
                rt->d_h4              = orig_h4;
                rt->d_topk_idx        = orig_topk;
                rt->d_l20_cand_blocks = orig_l20_blk;
                rt->d_l20_cand_counts = orig_l20_cnt;
            }
        } ptr_guard{this, d_h4, d_topk_idx, d_l20_cand_blocks, d_l20_cand_counts};

        uint32_t l_begin = 0u, l_end = num_layers;
        if (num_segs == 3u) {
            if (seg_idx == 0u)      { l_begin = 0u;  l_end = std::min<uint32_t>(1u, num_layers); }
            else if (seg_idx == 1u) { l_begin = 1u;  l_end = std::min<uint32_t>(14u, num_layers); }
            else                    { l_begin = 14u; l_end = num_layers; }
        }

        /* Wave 27A-B Data-Parallel Full-Head + Full-Shared Encoder (L0..L19, M_loc = M / tp_ws):
         *   Active cleanly across ALL 1-seg and 3-seg SSD Engram runs when M >= 64 & M % tp_ws == 0! */
        const bool use_dp_enc =
            dp_enc_ready && (d_meta_eff == nullptr) && (M >= 64u) && ((M % tp_ws) == 0u) &&
            !e->need_all_logits && !e->exact_prefill_parity && !use_int4_mla_kv &&
            (num_layers == static_cast<uint32_t>(kNumLayers)) && (e->roce != nullptr) &&
            (!engram_active || engram_layers[0].fmt != ENGRAM_FMT_RAW_BF16) &&
            ensure_dp_enc_scratch(M);
        const uint32_t M_loc = use_dp_enc ? (M / tp_ws) : M;
        const uint32_t row0  = use_dp_enc ? (tp_rank * M_loc) : 0u;

        /* Segment 0: Embed -> Fused init_4stream_from_f32 -> L0 Collapse+Norm */
        if (seg_idx == 0u) {
            e->prof_mark(be_engine::PB_EMBED);
            const uint32_t emb_m       = use_dp_enc ? M_loc : M;
            const int32_t* emb_ids_ptr = use_dp_enc ? (d_ids_eff + row0) : d_ids_eff;
            const dim3 emb_grid((D + 255u) / 256u, emb_m);
            if (e->embed_tokens.kind == MAT_JANG_AFFINE) {
                k_eng_embed_affine<<<emb_grid, 256, 0, e->stream>>>(
                    reinterpret_cast<const uint32_t*>(e->embed_tokens.d_w),
                    reinterpret_cast<const __nv_bfloat16*>(e->embed_tokens.d_s),
                    reinterpret_cast<const __nv_bfloat16*>(e->embed_tokens.d_b),
                    emb_ids_ptr, d_x_norm_f32, emb_m, D,
                    e->embed_tokens.bits, e->embed_tokens.gs, e->embed_tokens.wpr, 1.0f);
            } else if (e->embed_tokens.kind == MAT_FP4_MICRO) {
                k_eng_embed_fp4_micro<<<emb_grid, 256, 0, e->stream>>>(
                    reinterpret_cast<const uint32_t*>(e->embed_tokens.d_w),
                    reinterpret_cast<const uint8_t*>(e->embed_tokens.d_s),
                    emb_ids_ptr, d_x_norm_f32, emb_m, D,
                    e->embed_tokens.bits, e->embed_tokens.global_mult, 1.0f);
            } else if (e->embed_tokens.kind == MAT_MXFP8) {
                bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(emb_grid), dim3(256), 0, k_ds41_rt_embed_mxfp8, 
                    reinterpret_cast<const uint8_t*>(e->embed_tokens.d_w),
                    reinterpret_cast<const uint8_t*>(e->embed_tokens.d_s),
                    emb_ids_ptr, d_x_norm_f32, emb_m, D, 1.0f);
            } else {
                const uint32_t dt = (e->embed_tokens.kind == MAT_F32) ? 0u
                                  : ((e->embed_tokens.kind == MAT_BF16) ? 1u : 2u);
                k_eng_embed_dense<<<emb_grid, 256, 0, e->stream>>>(
                    e->embed_tokens.d_w, emb_ids_ptr, d_x_norm_f32, emb_m, D, dt, 1.0f);
            }
            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(emb_grid), dim3(256), 0, k_ds41_init_4stream_from_f32, 
                d_x_norm_f32, d_h4, cur_pre, static_cast<int>(emb_m), static_cast<int>(D));
            e->cur_launches += 2u;

            if (num_layers > 0u) {
                e->prof_mark(be_engine::PB_NORM_HC);
                emit_mhc_collapse_only(e, cur_pre, layers[0].d_attn_norm_bf16, emb_m, use_swz);
            }
        }

        /* 0-ULP Exact Causal Decoder Pyramid (L20..L39):
         * After L20 populates kv_pools[3] for all M tokens, layer l in 20..39 only affects final
         * logits, 40 SWA-128 rings, and 128 DSpark taps through positions >= P - 129 - (39-l)*127! */
        static const bool dec_pyramid_env = ds41_parse_bool_env("BE_DS41_DEC_PYRAMID", true);
        const bool use_dec_pyramid =
            dec_pyramid_env && (d_meta_eff == nullptr) && (M >= 32u) &&
            (e->prefill_total_len > 0u) && !e->need_all_logits && !e->exact_prefill_parity &&
            (num_layers == static_cast<uint32_t>(kNumLayers));

        auto pyramid_row_off = [&](uint32_t layer_i) -> int32_t {
            const int s_pos = std::max<int>(0, static_cast<int>(e->prefill_total_len) - 129 -
                                               static_cast<int>(num_layers - 1u - layer_i) * 127);
            if (s_pos >= static_cast<int>(eff_start_pos + M)) return -1;
            uint32_t noff = (s_pos > static_cast<int>(eff_start_pos))
                          ? static_cast<uint32_t>(s_pos - static_cast<int>(eff_start_pos)) : 0u;
            const uint32_t max_off = (M > 32u) ? (M - 32u) : 0u;
            if (noff > max_off) noff = max_off;
            return static_cast<int32_t>(noff);
        };

        uint32_t row_off            = 0u;
        uint32_t M_cur              = M;
        uint32_t pos_cur            = eff_start_pos;
        const uint8_t* d_is_img_cur = d_is_img_eff;
        bool mhc_precomputed        = false;
        bool l20_kv_precompressed   = false;
        bool dec_skipped            = false;

        for (uint32_t li = l_begin; li < l_end; ++li) {
            if (use_dp_enc && li < kNumEncoderLayers) {
                const uint8_t* d_img_loc = (d_is_img_eff != nullptr) ? (d_is_img_eff + row0) : nullptr;
                if (engram_active) {
                    if (li == static_cast<uint32_t>(kEngramLayers[0])) {
                        if (!emit_dp_engram_gpu(e, 0, M, M_loc, d_img_loc)) return false;
                        e->prof_mark(be_engine::PB_NORM_HC);
                        emit_mhc_collapse_only(e, cur_pre, layers[li].d_attn_norm_bf16, M_loc, true);
                        mhc_precomputed = false;
                    } else if (li == static_cast<uint32_t>(kEngramLayers[1])) {
                        if (!emit_dp_engram_gpu(e, 1, M, M_loc, d_img_loc)) return false;
                        e->prof_mark(be_engine::PB_NORM_HC);
                        emit_mhc_collapse_only(e, cur_pre, layers[li].d_attn_norm_bf16, M_loc, true);
                        mhc_precomputed = false;
                    }
                }
                if (!emit_dp_encoder_layer(e, li, M, M_loc, row0, eff_start_pos, meta_host,
                                           d_img_loc, any_img_tok, cur_pre, next_pre, mhc_precomputed)) {
                    return false;
                }
                continue;
            }

            /* Transition from DP-Encoder (L0..L19) -> TP4 Causal Decoder Pyramid (L20..L39)! */
            if (use_dp_enc && li == kNumEncoderLayers) {
                const size_t h4_row_b  = static_cast<size_t>(kHcMult) * D * sizeof(__nv_bfloat16);
                const size_t pre_row_b = static_cast<size_t>(kHcMult) * sizeof(float);
                if (use_dec_pyramid && layers[20].is_kv_src && layers[20].kv_src == 3) {
                    /* 1. Collapse M_loc -> comp_wkv (M_loc) -> 4MB AG -> compress ALL M tokens into kv_pools[3]! */
                    KvPool& kp = kv_pools[3];
                    e->prof_mark(be_engine::PB_NORM_HC);
                    emit_mhc_collapse_only(e, cur_pre, layers[20].d_attn_norm_bf16, M_loc, true);
                    e->prof_mark(be_engine::PB_QKV);
                    emit_ctrl_proj(e, kp.comp_wkv, kp.d_comp_wkv_sc_swz,
                                   d_x_norm_bf16, d_x_fp8, d_x_sc_swz,
                                   d_dp_ckv_loc, nullptr, false, M_loc, true);
                    e->prof_mark(be_engine::PB_ATTN_KV);
                    const size_t kv_loc_b = static_cast<size_t>(M_loc) * head_dim * sizeof(__nv_bfloat16);
                    const int32_t rc = (tp_ws == 4u && (kv_loc_b & 31ULL) == 0ULL)
                        ? be_roce_allgather_bytes_relayfree_4(e->roce, d_dp_ckv_loc, d_ckv_bf16, kv_loc_b, e->stream)
                        : be_roce_allgather_fp8(e->roce, d_dp_ckv_loc, d_ckv_bf16, kv_loc_b, e->stream);
                    if (!check_roce_rc(e, rc, "ds41_dp_l20_ckv_ag")) return false;
                    e->cur_launches++;
                    const int comp_start = meta_host.kv_comp_start[3];
                    const int n_out      = meta_host.kv_n_out[3];
                    if (n_out > 0) {
                        ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(n_out)), dim3(256u), 0u,
                            k_ds41_kv_compress_ratio1,
                            d_ckv_bf16, kp.d_comp_norm_bf16, kp.d_idx_wk_bf16, kp.d_idx_k_norm_bf16, d_yarn_inv_freq,
                            kp.d_kv_bf16 ? (kp.d_kv_bf16 + static_cast<size_t>(comp_start) * kHeadDim) : nullptr,
                            kp.d_kv_fp4  ? (kp.d_kv_fp4  + static_cast<size_t>(comp_start) * kKvEntryBytes) : nullptr,
                            kp.d_ik_bf16 ? (kp.d_ik_bf16 + static_cast<size_t>(comp_start) * kIndexHeadDim) : nullptr,
                            kp.d_ik_fp4  ? (kp.d_ik_fp4  + static_cast<size_t>(comp_start) * kIndexKeyBytes) : nullptr,
                            comp_start, n_out, static_cast<const Ds41GraphStepMeta*>(nullptr), -1);
                        e->cur_launches++;
                    }
                    l20_kv_precompressed = true;

                    /* 2. Check Causal Pyramid L20 cutoff: skip ALL of L20..L39 (and d_h4 gather!) on non-tail chunks! */
                    const int32_t target_off = pyramid_row_off(20u);
                    if (target_off < 0) {
                        dec_skipped = true;
                        break;
                    }
                    const uint32_t t_off = static_cast<uint32_t>(target_off);
                    if (t_off >= (tp_ws - 1u) * M_loc) {
                        /* Fast path (e.g. 16K/32K tail chunk!): ALL M_need rows live on rank (tp_ws-1)! 1 Bcast! */
                        const uint32_t m_need = M - t_off;
                        if (tp_rank == tp_ws - 1u) {
                            const uint32_t loc_s = t_off - (tp_ws - 1u) * M_loc;
                            cudaMemcpyAsync(d_h4 + static_cast<size_t>(t_off) * kHcMult * D,
                                            d_h4 + static_cast<size_t>(loc_s) * kHcMult * D,
                                            static_cast<size_t>(m_need) * h4_row_b,
                                            cudaMemcpyDeviceToDevice, e->stream);
                            cudaMemcpyAsync(cur_pre + static_cast<size_t>(t_off) * kHcMult,
                                            cur_pre + static_cast<size_t>(loc_s) * kHcMult,
                                            static_cast<size_t>(m_need) * pre_row_b,
                                            cudaMemcpyDeviceToDevice, e->stream);
                        }
                        if (!check_roce_rc(e, be_roce_broadcast_bytes(
                                e->roce, d_h4 + static_cast<size_t>(t_off) * kHcMult * D,
                                static_cast<size_t>(m_need) * h4_row_b, tp_ws - 1u, e->stream), "ds41_dp_l20_h4_bcast") ||
                            !check_roce_rc(e, be_roce_broadcast_bytes(
                                e->roce, cur_pre + static_cast<size_t>(t_off) * kHcMult,
                                static_cast<size_t>(m_need) * pre_row_b, tp_ws - 1u, e->stream), "ds41_dp_l20_pre_bcast")) {
                            return false;
                        }
                        e->cur_launches += 2u;
                    } else {
                        /* General path: zero-alias in-place AllGather of d_h4 & cur_pre across all ranks */
                        if (tp_rank > 0u) {
                            cudaMemcpyAsync(d_h4 + static_cast<size_t>(row0) * kHcMult * D, d_h4,
                                            static_cast<size_t>(M_loc) * h4_row_b, cudaMemcpyDeviceToDevice, e->stream);
                            cudaMemcpyAsync(cur_pre + static_cast<size_t>(row0) * kHcMult, cur_pre,
                                            static_cast<size_t>(M_loc) * pre_row_b, cudaMemcpyDeviceToDevice, e->stream);
                        }
                        const size_t h4_loc_b  = static_cast<size_t>(M_loc) * h4_row_b;
                        const size_t pre_loc_b = static_cast<size_t>(M_loc) * pre_row_b;
                        const int32_t rc1 = (tp_ws == 4u && (h4_loc_b & 31ULL) == 0ULL)
                            ? be_roce_allgather_bytes_relayfree_4(e->roce, d_h4 + static_cast<size_t>(row0) * kHcMult * D, d_h4, h4_loc_b, e->stream)
                            : be_roce_allgather_fp8(e->roce, d_h4 + static_cast<size_t>(row0) * kHcMult * D, d_h4, h4_loc_b, e->stream);
                        const int32_t rc2 = (tp_ws == 4u && (pre_loc_b & 31ULL) == 0ULL)
                            ? be_roce_allgather_bytes_relayfree_4(e->roce, cur_pre + static_cast<size_t>(row0) * kHcMult, cur_pre, pre_loc_b, e->stream)
                            : be_roce_allgather_fp8(e->roce, cur_pre + static_cast<size_t>(row0) * kHcMult, cur_pre, pre_loc_b, e->stream);
                        if (!check_roce_rc(e, rc1, "ds41_dp_l20_h4_ag") || !check_roce_rc(e, rc2, "ds41_dp_l20_pre_ag")) return false;
                        e->cur_launches += 2u;
                    }
                    if (t_off == 0u) {
                        e->prof_mark(be_engine::PB_NORM_HC);
                        emit_mhc_collapse_only(e, cur_pre, layers[20].d_attn_norm_bf16, M, true);
                        mhc_precomputed = false;
                    }
                } else {
                    /* No pyramid: gather full d_h4 & cur_pre and collapse for L20 */
                    if (tp_rank > 0u) {
                        cudaMemcpyAsync(d_h4 + static_cast<size_t>(row0) * kHcMult * D, d_h4,
                                        static_cast<size_t>(M_loc) * h4_row_b, cudaMemcpyDeviceToDevice, e->stream);
                        cudaMemcpyAsync(cur_pre + static_cast<size_t>(row0) * kHcMult, cur_pre,
                                        static_cast<size_t>(M_loc) * pre_row_b, cudaMemcpyDeviceToDevice, e->stream);
                    }
                    const size_t h4_loc_b  = static_cast<size_t>(M_loc) * h4_row_b;
                    const size_t pre_loc_b = static_cast<size_t>(M_loc) * pre_row_b;
                    const int32_t rc1 = (tp_ws == 4u && (h4_loc_b & 31ULL) == 0ULL)
                        ? be_roce_allgather_bytes_relayfree_4(e->roce, d_h4 + static_cast<size_t>(row0) * kHcMult * D, d_h4, h4_loc_b, e->stream)
                        : be_roce_allgather_fp8(e->roce, d_h4 + static_cast<size_t>(row0) * kHcMult * D, d_h4, h4_loc_b, e->stream);
                    const int32_t rc2 = (tp_ws == 4u && (pre_loc_b & 31ULL) == 0ULL)
                        ? be_roce_allgather_bytes_relayfree_4(e->roce, cur_pre + static_cast<size_t>(row0) * kHcMult, cur_pre, pre_loc_b, e->stream)
                        : be_roce_allgather_fp8(e->roce, cur_pre + static_cast<size_t>(row0) * kHcMult, cur_pre, pre_loc_b, e->stream);
                    if (!check_roce_rc(e, rc1, "ds41_dp_l20_h4_ag") || !check_roce_rc(e, rc2, "ds41_dp_l20_pre_ag")) return false;
                    e->cur_launches += 2u;
                    e->prof_mark(be_engine::PB_NORM_HC);
                    emit_mhc_collapse_only(e, cur_pre, layers[20].d_attn_norm_bf16, M, true);
                    mhc_precomputed = false;
                }
            }

            if (engram_active) {
                if (li == static_cast<uint32_t>(kEngramLayers[0])) {
                    if (!emit_engram_gpu(e, 0, M_cur, d_is_img_cur, d_meta_eff)) return false;
                    e->prof_mark(be_engine::PB_NORM_HC);
                    emit_mhc_collapse_only(e, cur_pre, layers[li].d_attn_norm_bf16, M_cur, M_cur >= 17u);
                    mhc_precomputed = false;
                } else if (li == static_cast<uint32_t>(kEngramLayers[1])) {
                    if (!emit_engram_gpu(e, 1, M_cur, d_is_img_cur, d_meta_eff)) return false;
                    e->prof_mark(be_engine::PB_NORM_HC);
                    emit_mhc_collapse_only(e, cur_pre, layers[li].d_attn_norm_bf16, M_cur, M_cur >= 17u);
                    mhc_precomputed = false;
                }
            }

            if (use_dec_pyramid && !l20_kv_precompressed && li == 20u && layers[20].is_kv_src && layers[20].kv_src == 3) {
                /* Pre-compress kv_pools[3] for ALL M tokens BEFORE shrinking decoder rows! */
                KvPool& kp = kv_pools[3];
                e->prof_mark(be_engine::PB_QKV);
                emit_ctrl_proj(e, kp.comp_wkv, kp.d_comp_wkv_sc_swz,
                               d_x_norm_bf16, d_x_fp8, d_x_sc_swz,
                               d_ckv_bf16, nullptr, false, M, true);
                e->prof_mark(be_engine::PB_ATTN_KV);
                const int comp_start = meta_host.kv_comp_start[3];
                const int n_out      = meta_host.kv_n_out[3];
                if (n_out > 0) {
                    if (use_int4_mla_kv && kp.d_kv_int4 != nullptr) {
                        using namespace bloodengine::spark::int4_mla_kv;
                        if (bloodengine::cuda_math::be_launch_pdl(
                                e->stream, dim3(static_cast<unsigned>(n_out)), dim3(256u), 0u, /*enable_pdl=*/true,
                                k_ds41_rt_kv_compress_stage_int4_f32<1>,
                                d_ckv_bf16, static_cast<const __nv_bfloat16*>(nullptr),
                                static_cast<const float*>(nullptr), static_cast<const float*>(nullptr),
                                kp.d_comp_norm_bf16, kp.d_idx_wk_bf16, kp.d_idx_k_norm_bf16,
                                d_yarn_inv_freq,
                                d_int4_ckv_stage_f32, d_int4_slot_ids, kp.d_ik_fp4,
                                comp_start, 0, n_out, n_out,
                                static_cast<const Ds41GraphStepMeta*>(nullptr), -1) != cudaSuccess ||
                            launch_mla_wht_mse_int4_kv_write(
                                d_int4_ckv_stage_f32, nullptr, kp.d_kv_int4, nullptr, nullptr,
                                d_int4_slot_ids, nullptr, static_cast<uint32_t>(n_out), 0u, nullptr, 0u,
                                MlaWhtBlockSize::H128, MlaKpeFormat::BF16,
                                static_cast<uint32_t>(kHeadDim), kMlaQkRopeDim,
                                e->stream, /*enable_pdl=*/true) != cudaSuccess) {
                            return false;
                        }
                        e->cur_launches += 2u;
                    } else {
                        ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(n_out)), dim3(256u), 0u,
                            k_ds41_kv_compress_ratio1,
                            d_ckv_bf16, kp.d_comp_norm_bf16,
                            kp.d_idx_wk_bf16, kp.d_idx_k_norm_bf16,
                            d_yarn_inv_freq,
                            kp.d_kv_bf16 ? (kp.d_kv_bf16 + static_cast<size_t>(comp_start) * kHeadDim) : nullptr,
                            kp.d_kv_fp4  ? (kp.d_kv_fp4  + static_cast<size_t>(comp_start) * kKvEntryBytes) : nullptr,
                            kp.d_ik_bf16 ? (kp.d_ik_bf16 + static_cast<size_t>(comp_start) * kIndexHeadDim) : nullptr,
                            kp.d_ik_fp4  ? (kp.d_ik_fp4  + static_cast<size_t>(comp_start) * kIndexKeyBytes) : nullptr,
                            comp_start, n_out, static_cast<const Ds41GraphStepMeta*>(nullptr), -1);
                        e->cur_launches++;
                    }
                }
                l20_kv_precompressed = true;
            }

            if (use_dec_pyramid && li >= 20u) {
                const int32_t target_off = pyramid_row_off(li);
                if (target_off < 0) {
                    dec_skipped = true;
                    break;
                }
                if (static_cast<uint32_t>(target_off) > row_off) {
                    const uint32_t delta = static_cast<uint32_t>(target_off) - row_off;
                    d_h4     += static_cast<size_t>(delta) * kHcMult * D;
                    cur_pre  += static_cast<size_t>(delta) * kHcMult;
                    next_pre += static_cast<size_t>(delta) * kHcMult;
                    if (!layers[li].is_idx_src && d_topk_idx != nullptr) {
                        d_topk_idx += static_cast<size_t>(delta) * kIndexTopK;
                    }
                    if (meta_host.l20_use_cands != 0 && d_l20_cand_blocks != nullptr && d_l20_cand_counts != nullptr) {
                        d_l20_cand_blocks += static_cast<size_t>(delta) * kCandidateTopKBlocks;
                        d_l20_cand_counts += delta;
                    }
                    if (d_is_img_cur != nullptr) d_is_img_cur += delta;
                    row_off = static_cast<uint32_t>(target_off);
                    M_cur   = M - row_off;
                    pos_cur = eff_start_pos + row_off;
                    e->prof_mark(be_engine::PB_NORM_HC);
                    emit_mhc_collapse_only(e, cur_pre, layers[li].d_attn_norm_bf16, M_cur, M_cur >= 17u);
                    mhc_precomputed = false;
                }
            }

            bool next_will_shrink = false;
            if (use_dec_pyramid && li + 1u < l_end && li + 1u >= 20u) {
                const int32_t nxt_off = pyramid_row_off(li + 1u);
                next_will_shrink = (nxt_off < 0) || (static_cast<uint32_t>(nxt_off) > row_off);
            }

            if (!emit_layer(e, li, M_cur, pos_cur, d_meta_eff, meta_host,
                            d_is_img_cur, any_img_tok, cur_pre, next_pre,
                            mhc_precomputed, (li == 20u && l20_kv_precompressed), next_will_shrink)) {
                return false;
            }
        }

        /* Final Segment: Final Collapse + norm.weight + optional LM Head Argmax */
        if (seg_idx + 1u == num_segs && !dec_skipped) {
            const size_t MD_cur = static_cast<size_t>(M_cur) * D;
            const unsigned grid_md_cur = static_cast<unsigned>((MD_cur + 255ULL) / 256ULL);
            e->prof_mark(be_engine::PB_NORM_HC);
            launch_ds41_mhc_collapse_norm(
                d_h4, cur_pre, d_final_norm_bf16, d_x_norm_bf16, d_branch_bf16,
                static_cast<int>(M_cur), static_cast<int>(D), rms_eps, e->stream);
            e->cur_launches++;
            if (e->d_x != nullptr) {
                k_eng_bf16_to_f32<<<grid_md_cur, 256, 0, e->stream>>>(
                    d_branch_bf16, e->d_x + static_cast<size_t>(row_off) * D, MD_cur);
                e->cur_launches++;
            }
            if (compute_logits) {
                const __nv_bfloat16* last_norm_bf16 = d_x_norm_bf16 + static_cast<size_t>(M_cur - 1u) * D;
                float* head_in = (e->d_norm != nullptr) ? e->d_norm : d_branch_f32;
                k_eng_bf16_to_f32<<<static_cast<unsigned>((D + 255u) / 256u), 256, 0, e->stream>>>(
                    last_norm_bf16, head_in, D);
                e->cur_launches++;
                invalidate_fp8_x_cache(e);
                ensure_ds41_cert_head(e);
                e->prof_mark(be_engine::PB_LM_HEAD);
                run_lm_head_argmax(e, head_in, 1u);
            }
        }
        return true;
    }

    /* ========================================================================
     * Public API: load()
     * ======================================================================== */
    bool load(be_engine* e, const TensorStore& ts, const JVal* cfg, const JVal& root_cfg,
              const std::string& mpath, bool is_gguf, uint64_t& tot_bytes, uint64_t& kv_tot)
    {
        using namespace bloodengine::spark::ds41;
        using namespace bloodengine::spark::ds41_rt;

        free_gpu();
        if (!e || !cfg) return false;
        if (!is_gguf) {
            std::string ds41_pack_path;
            if (bloodengine::spark::ds41_pack::be_ds41_pack_detect(
                    mpath, e->opts.tp_rank, e->opts.tp_world_size, ds41_pack_path)) {
                if (!load_ds41j(e, ds41_pack_path, cfg, root_cfg, mpath, tot_bytes, kv_tot)) return false;
                /* Register packed rank file in ts.dio.fds so SSD prefix cache hashes file_version & enables! */
                struct stat pst{};
                const int pfd = ::open(ds41_pack_path.c_str(), O_RDONLY);
                if (pfd >= 0) {
                    if (::fstat(pfd, &pst) == 0) {
                        ts.dio.fds[ds41_pack_path] = DioSliceCache::FdEnt{
                            pfd, false, static_cast<size_t>(pst.st_size), DioSliceCache::file_version(pst), 4096u};
                    } else {
                        ::close(pfd);
                    }
                }
                return true;
            }
        }
        if (is_gguf) {
            fprintf(stderr, "[ds41] GGUF input is not supported for DeepSeek-V4.1-1214 (use safetensors).\n");
            return false;
        }

        tp_ws   = e->opts.tp_world_size;
        tp_rank = e->opts.tp_rank;
        if ((tp_ws < 1u || tp_ws > 4u) || tp_rank >= tp_ws) {
            fprintf(stderr, "[ds41] Unsupported TP config rank=%u world_size=%u (expected TP=1, 2, 3, or 4).\n",
                    tp_rank, tp_ws);
            return false;
        }

        /* 1. Geometry from config.json with exact DS4.1-1214 defaults */
        num_layers   = static_cast<uint32_t>(cfg->get_i64("num_hidden_layers", kNumLayers));
        hidden_size  = static_cast<uint32_t>(cfg->get_i64("hidden_size", kHiddenSize));
        vocab_size   = static_cast<uint32_t>(cfg->get_i64("vocab_size", kVocabSize));
        num_heads    = static_cast<uint32_t>(cfg->get_i64("num_attention_heads", kNumHeads));
        head_dim     = static_cast<uint32_t>(cfg->get_i64("head_dim", kHeadDim));
        q_lora       = static_cast<uint32_t>(cfg->get_i64("q_lora_rank", kQLoraRank));
        o_lora       = static_cast<uint32_t>(cfg->get_i64("o_lora_rank", kOLoraRank));
        o_groups     = static_cast<uint32_t>(cfg->get_i64("o_groups", kOGroups));
        num_experts  = static_cast<uint32_t>(cfg->get_i64("n_routed_experts",
                                             cfg->get_i64("num_experts", kNumRoutedExperts)));
        top_k        = static_cast<uint32_t>(cfg->get_i64("num_experts_per_tok", kMoeTopK));
        moe_inter    = static_cast<uint32_t>(cfg->get_i64("moe_intermediate_size",
                                             cfg->get_i64("intermediate_size", kMoeInterSize)));
        rms_eps      = static_cast<float>(cfg->get_f64("rms_norm_eps", cfg->get_f64("norm_eps", kRmsEps)));
        routed_scale = static_cast<float>(cfg->get_f64("routed_scaling_factor", kRoutedScale));
        max_seq_len     = std::max<uint32_t>(e->opts.max_seq_len, 256u);
        {
            const char* int4_kv_env = std::getenv("BE_MLA_KV_INT4");
            if (int4_kv_env && int4_kv_env[0]) {
                use_int4_mla_kv = ds41_parse_bool_env("BE_MLA_KV_INT4", false);
            } else {
                use_int4_mla_kv = (e->opts.kv_mode == BE_KV_TQ4);
            }
        }
        use_bf16_kv     = (!use_int4_mla_kv) && (e->opts.kv_mode == BE_KV_BF16);

        int g0_i = 0, g_loc_i = 0, h0_i = 0, h_loc_i = 0;
        if (num_layers == 0u || head_dim != static_cast<uint32_t>(kHeadDim) ||
            !ds41_head_group_slice(static_cast<int>(num_heads), static_cast<int>(o_groups),
                                   static_cast<int>(tp_rank), static_cast<int>(tp_ws),
                                   g0_i, g_loc_i, h0_i, h_loc_i)) {
            fprintf(stderr, "[ds41] Invalid DS4.1 geometry: L=%u H=%u HD=%u G=%u tp=%u\n",
                    num_layers, num_heads, head_dim, o_groups, tp_ws);
            return false;
        }
        g_start    = static_cast<uint32_t>(g0_i);
        g_loc      = static_cast<uint32_t>(g_loc_i);
        h_start    = static_cast<uint32_t>(h0_i);
        h_loc      = static_cast<uint32_t>(h_loc_i);
        o_group_in = (num_heads / o_groups) * head_dim;

        const char* ep_env = std::getenv("BE_DS41_EP");
        ep_mode = (ep_env && std::atoi(ep_env) != 0 && tp_ws > 1u && num_experts >= tp_ws);
        if (ep_mode) {
            int e0_i = 0, e_loc_i = 0;
            if (!ds41_expert_ep_slice(static_cast<int>(num_experts), static_cast<int>(tp_rank),
                                      static_cast<int>(tp_ws), e0_i, e_loc_i)) {
                return false;
            }
            ep_start    = static_cast<uint32_t>(e0_i);
            ep_end      = ep_start + static_cast<uint32_t>(e_loc_i);
            moe_i_start = 0u;
            moe_i_len   = moe_inter;
        } else {
            ep_start = 0u;
            ep_end   = num_experts;
            if (!compute_inter_slice(moe_inter, tp_rank, tp_ws, moe_i_start, moe_i_len)) {
                fprintf(stderr, "[ds41] Failed to compute H128 MoE inter slice for I=%u rank=%u/%u\n",
                        moe_inter, tp_rank, tp_ws);
                return false;
            }
        }

        /* 2. Detect top-level prefix (DS4.1 native "" vs optional "model.") */
        if (!has_any_matrix(ts, "embed") && !has_any_matrix(ts, "model.embed") &&
            !has_any_matrix(ts, "model.embed_tokens") && !has_any_matrix(ts, "embed_tokens")) {
            ts.find_left_out_files("");
        }
        std::string pfx = "";
        if (!has_any_matrix(ts, "embed") && !ts.has("layers.0.attn_norm.weight") &&
            (has_any_matrix(ts, "model.embed") || has_any_matrix(ts, "model.embed_tokens") ||
             ts.has("model.layers.0.attn_norm.weight"))) {
            pfx = "model.";
        }
        ts.find_left_out_files(pfx);

        /* Probe actual vocab_size from embed tensor if present */
        const std::string emb_name = find_matrix_name(ts, {
            pfx + "embed", pfx + "embed_tokens", "embed", "model.embed", "model.embed_tokens"
        });
        if (emb_name.empty()) {
            fprintf(stderr, "[ds41] Missing embedding tensor (expected embed or model.embed).\n");
            return false;
        }
        vocab_size = probe_mat_rows(ts, emb_name, vocab_size);

        /* Populate be_engine info & flags */
        snprintf(e->info.arch_name, sizeof(e->info.arch_name), "%s", "deepseek_v41");
        e->info.num_layers        = num_layers;
        e->info.hidden_size       = hidden_size;
        e->info.intermediate_size = moe_inter;
        e->info.num_q_heads       = num_heads;
        e->info.num_kv_heads      = 1u;
        e->info.head_dim          = head_dim;
        e->info.vocab_size        = vocab_size;
        e->info.num_experts       = num_experts;
        e->info.top_k             = top_k;
        e->q_heads_loc            = h_loc;
        e->kv_heads_loc           = 1u;
        e->inter_loc              = moe_i_len;
        e->rms_eps                = rms_eps;
        e->post_norm_eps          = rms_eps;
        e->routed_scaling_factor  = routed_scale;
        e->can_graph_decode       = false;
        e->tie_embeddings         = false;
        e->embed_scale            = 1.0f;
        e->output_mult            = 1.0f;
        e->final_softcap          = 0.0f;

        if (e->eos_ids.empty()) {
            std::string gen_txt;
            JVal gen_cfg;
            if (read_file_text(mpath + "/generation_config.json", gen_txt) && parse_json(gen_txt, gen_cfg)) {
                e->eos_ids = read_eos_ids(gen_cfg, vocab_size);
            }
            if (e->eos_ids.empty()) e->eos_ids = read_eos_ids(*cfg, vocab_size);
            if (e->eos_ids.empty() && cfg != &root_cfg) e->eos_ids = read_eos_ids(root_cfg, vocab_size);
        }

        /* 3. Top-level weights: embed, norm.weight, head (Block-16 vocab-sharded when ws > 1) */
        if (!load_matrix(ts, emb_name, vocab_size, hidden_size, 0u, 0u, 1u,
                         BE_WEIGHT_NATIVE, e->embed_tokens, tot_bytes, false)) {
            fprintf(stderr, "[ds41] Failed to load embedding matrix %s\n", emb_name.c_str());
            free_gpu();
            return false;
        }

        const std::vector<std::string> norm_names = {
            pfx + "norm.weight", "norm.weight", "model.norm.weight"
        };
        if (!load_vec_f32_any(ts, norm_names, &e->d_final_norm, nullptr, &tot_bytes) ||
            !load_vec_bf16_any(ts, norm_names, &d_final_norm_bf16, &tot_bytes)) {
            fprintf(stderr, "[ds41] Missing final norm.weight\n");
            free_gpu();
            return false;
        }

        const std::string head_name = find_matrix_name(ts, {
            pfx + "head", "head", pfx + "lm_head", "lm_head", "model.lm_head"
        });
        if (!head_name.empty()) {
            const bool shard_lm = (tp_ws > 1u) && ((vocab_size % (16u * tp_ws)) == 0u) &&
                                  !ts.has(head_name + ".trellis");
            e->lm_head_sharded_b16 = shard_lm;
            if (!load_matrix(ts, head_name, vocab_size, hidden_size,
                             shard_lm ? 3u : 0u, shard_lm ? tp_rank : 0u, shard_lm ? tp_ws : 1u,
                             BE_WEIGHT_NATIVE, e->lm_head, tot_bytes, false)) {
                fprintf(stderr, "[ds41] Failed to load LM head %s\n", head_name.c_str());
                free_gpu();
                return false;
            }
        } else {
            e->tie_embeddings = true;
        }

        /* 4. RoPE inverse frequencies (L0..1 std theta=10000; L2..39 YaRN theta=160000 f=16) */
        {
            float h_std[kRopeHalfDim]{};
            float h_yarn[kRopeHalfDim]{};
            ds41_build_std_inv_freq(h_std);
            ds41_build_yarn_inv_freq(h_yarn);
            const size_t rb = sizeof(float) * kRopeHalfDim;
            if (cudaMalloc(&d_std_inv_freq, rb) != cudaSuccess ||
                cudaMalloc(&d_yarn_inv_freq, rb) != cudaSuccess) {
                free_gpu();
                return false;
            }
            cudaMemcpy(d_std_inv_freq,  h_std,  rb, cudaMemcpyHostToDevice);
            cudaMemcpy(d_yarn_inv_freq, h_yarn, rb, cudaMemcpyHostToDevice);
            tot_bytes += 2ULL * rb;
        }

        /* 5. Allocate 4 Shared KV Compressor Pools ({L2,L8,L14} ratio=2; {L20} ratio=1) */
        for (int s = 0; s < kNumKvSources; ++s) {
            KvPool& kp = kv_pools[s];
            kp.source_layer = kKvSourceLayers[s];
            kp.ratio        = kKvCompressRatios[s];
            kp.cap          = (kp.ratio == 2) ? ((max_seq_len + 1u) / 2u + 1u) : max_seq_len;
            kp.comp_len     = 0u;
            kp.has_carry    = 0u;
            if (kp.source_layer >= static_cast<int>(num_layers)) continue;

            if (use_int4_mla_kv) {
                const size_t kv_b = static_cast<size_t>(kp.cap) * sizeof(bloodengine::spark::int4_mla_kv::MlaInt4CkvRow);
                const size_t ik_b = static_cast<size_t>(kp.cap) * kIndexKeyBytes;
                if (cudaMalloc(&kp.d_kv_int4, kv_b) != cudaSuccess ||
                    cudaMalloc(&kp.d_ik_fp4,  ik_b) != cudaSuccess) {
                    free_gpu();
                    return false;
                }
                cudaMemset(kp.d_kv_int4, 0, kv_b);
                cudaMemset(kp.d_ik_fp4,  0, ik_b);
                kv_tot += kv_b + ik_b;
            } else if (use_bf16_kv) {
                const size_t kv_b = static_cast<size_t>(kp.cap) * kHeadDim * sizeof(__nv_bfloat16);
                const size_t ik_b = static_cast<size_t>(kp.cap) * kIndexHeadDim * sizeof(__nv_bfloat16);
                if (cudaMalloc(&kp.d_kv_bf16, kv_b) != cudaSuccess ||
                    cudaMalloc(&kp.d_ik_bf16, ik_b) != cudaSuccess) {
                    free_gpu();
                    return false;
                }
                cudaMemset(kp.d_kv_bf16, 0, kv_b);
                cudaMemset(kp.d_ik_bf16, 0, ik_b);
                kv_tot += kv_b + ik_b;
            } else {
                const size_t kv_b = static_cast<size_t>(kp.cap) * kKvEntryBytes;
                const size_t ik_b = static_cast<size_t>(kp.cap) * kIndexKeyBytes;
                if (cudaMalloc(&kp.d_kv_fp4, kv_b) != cudaSuccess ||
                    cudaMalloc(&kp.d_ik_fp4, ik_b) != cudaSuccess) {
                    free_gpu();
                    return false;
                }
                cudaMemset(kp.d_kv_fp4, 0, kv_b);
                cudaMemset(kp.d_ik_fp4, 0, ik_b);
                kv_tot += kv_b + ik_b;
            }
            if (kp.ratio == 2) {
                const size_t cb = static_cast<size_t>(kHeadDim) * sizeof(float);
                if (cudaMalloc(&kp.d_carry_ckv,   cb) != cudaSuccess ||
                    cudaMalloc(&kp.d_carry_cgate, cb) != cudaSuccess ||
                    cudaMalloc(&kp.d_carry_pos,   sizeof(int32_t)) != cudaSuccess) {
                    free_gpu();
                    return false;
                }
                cudaMemset(kp.d_carry_ckv,   0, cb);
                cudaMemset(kp.d_carry_cgate, 0, cb);
                cudaMemset(kp.d_carry_pos,   0, sizeof(int32_t));
                kv_tot += 2ULL * cb + sizeof(int32_t);
            }
        }

        /* 6. Load All 40 Layers (mHC + MLA + SWA-128 + Compressor/Indexer + 384E MoE + Shared Experts) */
        layers.resize(num_layers);
        max_sh_i_len = 0u;
        const uint32_t wmode = e->opts.weight_mode;

        /* Opt-in BePageKinds (`BE_PAGE_KINDS=1`) Dual-Rank Fast-Page Allocation (advisory only!) */
        {
            const auto wp_cfg = bloodengine::spark::BeWeightPoolConfig::from_env_and_flag();
            if (wp_cfg.use_page_kinds) {
                const size_t est_exp_bytes =
                    static_cast<size_t>(num_layers) * (ep_end - ep_start) * 3ULL *
                    static_cast<size_t>(moe_i_len) * (static_cast<size_t>(hidden_size) / 2ULL);
                weight_pool.init(est_exp_bytes, wp_cfg, e->stream);
                if (tp_rank == 0u) {
                    char pk_buf[256];
                    weight_pool.telemetry().format_summary(pk_buf, sizeof(pk_buf));
                    fprintf(stderr, "[ds41] %s\n", pk_buf);
                }
            }
        }

        /* Opt-in EditCopy (`BE_EDIT_COPY=1`) long-span verbatim drafter (`K <= 191`) + Staged SWA-128 */
        edit_copy_enabled = ds41_parse_bool_env("BE_EDIT_COPY", false);
        if (edit_copy_enabled) {
            edit_copy_drafter = std::make_unique<bloodengine::spark::edit_copy::BeEditCopyDrafter>();
            edit_copy_drafter->reset();
        }

        /* Wave 23 Switchless 4x Relay-Free RoCE scratch (4 MiB F32 + 512 KiB BF16) */
        if (tp_ws == 4u && ds41_roce_relayfree_enabled()) {
            const size_t f32_cap  = 1024ULL * 1024ULL;
            const size_t bf16_cap = 256ULL * 1024ULL;
            if (cudaMalloc(&d_roce_rf_f32, f32_cap * sizeof(float)) == cudaSuccess &&
                cudaMalloc(&d_roce_rf_bf16, bf16_cap * sizeof(__nv_bfloat16)) == cudaSuccess) {
                roce_rf_f32_cap  = f32_cap;
                roce_rf_bf16_cap = bf16_cap;
            } else {
                if (d_roce_rf_f32)  { cudaFree(d_roce_rf_f32);  d_roce_rf_f32  = nullptr; }
                if (d_roce_rf_bf16) { cudaFree(d_roce_rf_bf16); d_roce_rf_bf16 = nullptr; }
            }
        }

        /* Opt-in Strata NVMe Expert Offloading (BE_EXPERT_OFFLOAD=ssd, BE_EXPERT_VRAM_MB, BE_EXPERT_LOOKAHEAD=2) */
        const char* offload_env = std::getenv("BE_EXPERT_OFFLOAD");
        const bool want_strata_offload = (offload_env != nullptr && strcmp(offload_env, "ssd") == 0);
        strata_doorbell_enabled       = want_strata_offload && ds41_parse_bool_env("BE_STRATA_DOORBELL", true);
        strata_nonuniform_enabled     = want_strata_offload && ds41_parse_bool_env("BE_STRATA_NONUNIFORM", false);
        strata_workspace_loan_enabled = want_strata_offload && ds41_parse_bool_env("BE_STRATA_LOAN_WORKSPACE", true);
        strata_has_jangt_layers       = false;
        strata_lookahead = 2u;
        if (const char* la_env = std::getenv("BE_EXPERT_LOOKAHEAD")) {
            const int v = std::atoi(la_env);
            if (v >= 0 && v <= 2) strata_lookahead = static_cast<uint32_t>(v);
        }
        std::unordered_map<std::string, uint32_t> strata_shard_map;
        std::vector<std::string>                  strata_shard_paths;
        std::vector<Ds41PendingStrataLayer>       pending_strata;

        for (uint32_t li = 0; li < num_layers; ++li) {
            Layer& L = layers[li];
            const int ili = static_cast<int>(li);
            L.kv_src     = ds41_kv_source_idx(ili);
            L.ratio      = (ili < kNumLayers) ? kLayerCompressRatio[ili] : ((ili >= 20) ? 1 : 0);
            L.is_kv_src  = ds41_is_kv_source(ili);
            L.is_idx_src = ds41_is_index_source(ili);
            L.uses_yarn  = ds41_layer_uses_yarn(ili);

            const std::string lp = pfx + "layers." + std::to_string(li);

            /* 6a. Norms & 4-stream mHC Hyper-Connections (load hc_fn directly into BF16 -> saves 39.3 MB UMA!) */
            float* d_hc_attn_tmp = nullptr;
            float* d_hc_ffn_tmp  = nullptr;
            uint64_t hc_tmp_b    = 0;
            if (!load_vec_bf16_any(ts, {lp + ".attn_norm.weight", lp + ".input_layernorm.weight"}, &L.d_attn_norm_bf16, &tot_bytes) ||
                !load_vec_bf16_any(ts, {lp + ".ffn_norm.weight", lp + ".post_attention_layernorm.weight"}, &L.d_ffn_norm_bf16, &tot_bytes) ||
                !load_vec_f32_any(ts, {lp + ".hc_attn_fn", lp + ".hc_attn_fn.weight", lp + ".hc_attn.fn"}, &d_hc_attn_tmp, nullptr, &hc_tmp_b) ||
                !load_vec_f32_any(ts, {lp + ".hc_attn_scale", lp + ".hc_attn_scale.weight", lp + ".hc_attn.scale"}, &L.d_hc_attn_scale, nullptr, &tot_bytes) ||
                !load_vec_f32_any(ts, {lp + ".hc_attn_base", lp + ".hc_attn_base.weight", lp + ".hc_attn.base"}, &L.d_hc_attn_base, nullptr, &tot_bytes) ||
                !load_vec_f32_any(ts, {lp + ".hc_ffn_fn", lp + ".hc_ffn_fn.weight", lp + ".hc_ffn.fn"}, &d_hc_ffn_tmp, nullptr, &hc_tmp_b) ||
                !load_vec_f32_any(ts, {lp + ".hc_ffn_scale", lp + ".hc_ffn_scale.weight", lp + ".hc_ffn.scale"}, &L.d_hc_ffn_scale, nullptr, &tot_bytes) ||
                !load_vec_f32_any(ts, {lp + ".hc_ffn_base", lp + ".hc_ffn_base.weight", lp + ".hc_ffn.base"}, &L.d_hc_ffn_base, nullptr, &tot_bytes)) {
                if (d_hc_attn_tmp) cudaFree(d_hc_attn_tmp);
                if (d_hc_ffn_tmp)  cudaFree(d_hc_ffn_tmp);
                fprintf(stderr, "[ds41] Missing mHC/norm tensors on %s\n", lp.c_str());
                free_gpu();
                return false;
            }
            {
                const size_t hc_elems = static_cast<size_t>(kHcFnRows) * kHcMult * hidden_size;
                const size_t hc_bf_b  = hc_elems * sizeof(__nv_bfloat16);
                if (cudaMalloc(&L.d_hc_attn_fn_bf16, hc_bf_b) != cudaSuccess ||
                    cudaMalloc(&L.d_hc_ffn_fn_bf16,  hc_bf_b) != cudaSuccess) {
                    cudaFree(d_hc_attn_tmp);
                    cudaFree(d_hc_ffn_tmp);
                    free_gpu();
                    return false;
                }
                const unsigned g_hc = static_cast<unsigned>((hc_elems + 255ULL) / 256ULL);
                k_eng_f32_to_bf16<<<g_hc, 256, 0, e->stream>>>(d_hc_attn_tmp, L.d_hc_attn_fn_bf16, hc_elems);
                k_eng_f32_to_bf16<<<g_hc, 256, 0, e->stream>>>(d_hc_ffn_tmp,  L.d_hc_ffn_fn_bf16,  hc_elems);
                cudaStreamSynchronize(e->stream);
                cudaFree(d_hc_attn_tmp);
                cudaFree(d_hc_ffn_tmp);
                tot_bytes += 2ULL * hc_bf_b;
            }

            /* 6b. Single-Latent K=V MLA Attention */
            const std::string ap = has_any_matrix(ts, lp + ".attn.wq_a") ? (lp + ".attn")
                                 : (has_any_matrix(ts, lp + ".self_attn.wq_a") ? (lp + ".self_attn") : (lp + ".attn"));

            const bool ok_wqb = (tp_ws == 3u)
                ? load_matrix_any(ts, {ap + ".wq_b", ap + ".q_b_proj"}, h_loc * head_dim, q_lora,
                                  0u, 0u, 1u, wmode, L.wq_b, tot_bytes, true, h_start * head_dim)
                : load_matrix_any(ts, {ap + ".wq_b", ap + ".q_b_proj"}, num_heads * head_dim, q_lora,
                                  1u, tp_rank, tp_ws, wmode, L.wq_b, tot_bytes);
            if (!load_matrix_any(ts, {ap + ".wq_a", ap + ".q_a_proj"}, q_lora, hidden_size, 0u, 0u, 1u, wmode, L.wq_a, tot_bytes) ||
                !load_vec_f32_any(ts, {ap + ".q_norm.weight", ap + ".q_a_layernorm.weight"}, &L.d_q_norm, nullptr, &tot_bytes) ||
                !ok_wqb ||
                !load_matrix_any(ts, {ap + ".wkv", ap + ".kv_proj"}, head_dim, hidden_size, 0u, 0u, 1u, wmode, L.wkv, tot_bytes) ||
                !load_vec_f32_any(ts, {ap + ".kv_norm.weight", ap + ".kv_a_layernorm.weight"}, &L.d_kv_norm, nullptr, &tot_bytes)) {
                fprintf(stderr, "[ds41] Missing MLA Q/KV weights on %s\n", ap.c_str());
                free_gpu();
                return false;
            }
            precompute_affine_sw(e, L.wq_a);
            precompute_affine_sw(e, L.wq_b);
            precompute_affine_sw(e, L.wkv);
            (void)ds41_swizzle_mxfp8_scales(L.wq_a, &L.d_wq_a_sc_swz, tot_bytes, e->stream);
            (void)ds41_swizzle_mxfp8_scales(L.wq_b, &L.d_wq_b_sc_swz, tot_bytes, e->stream);
            (void)ds41_swizzle_mxfp8_scales(L.wkv,  &L.d_wkv_sc_swz,  tot_bytes, e->stream);

            if (!load_vec_f32_any(ts, {ap + ".attn_sink", ap + ".attn_sink.weight", ap + ".sinks"},
                                  &L.d_attn_sink, nullptr, &tot_bytes, h_start, h_loc)) {
                /* Safe fallback if a synthetic checkpoint omits attn_sink: -1e20f disables virtual sink */
                std::vector<float> no_sink(h_loc, -1.0e20f);
                if (cudaMalloc(&L.d_attn_sink, static_cast<size_t>(h_loc) * sizeof(float)) != cudaSuccess) {
                    free_gpu();
                    return false;
                }
                cudaMemcpy(L.d_attn_sink, no_sink.data(), static_cast<size_t>(h_loc) * sizeof(float), cudaMemcpyHostToDevice);
                tot_bytes += static_cast<size_t>(h_loc) * sizeof(float);
            }

            /* Grouped wo_a [o_groups * o_lora, o_group_in] row-sharded -> G_loc * o_lora rows */
            const std::string wo_a_name = find_matrix_name(ts, {ap + ".wo_a", lp + ".wo_a"});
            if (wo_a_name.empty()) {
                fprintf(stderr, "[ds41] Missing wo_a on %s\n", ap.c_str());
                free_gpu();
                return false;
            }
            uint64_t wo_a_bytes = 0;
            const bool ok_woa = (tp_ws == 3u)
                ? load_matrix(ts, wo_a_name, g_loc * o_lora, o_group_in, 0u, 0u, 1u,
                              wmode, L.wo_a, wo_a_bytes, true, g_start * o_lora)
                : load_matrix(ts, wo_a_name, o_groups * o_lora, o_group_in, 1u, tp_rank, tp_ws,
                              wmode, L.wo_a, wo_a_bytes, true);
            if (!ok_woa) {
                fprintf(stderr, "[ds41] Failed to load wo_a %s\n", wo_a_name.c_str());
                free_gpu();
                return false;
            }
            if (L.wo_a.kind == MAT_BF16 || L.wo_a.kind == MAT_MXFP8) {
                tot_bytes += wo_a_bytes;
                (void)ds41_swizzle_mxfp8_scales(L.wo_a, &L.d_wo_a_sc_swz, tot_bytes, e->stream);
            } else {
                /* Non-BF16/MXFP8 codec: reload per-group BeMatrix slices for universal run_linear dispatch */
                L.wo_a.free_gpu();
                L.wo_a_grp.resize(g_loc);
                for (uint32_t g = 0u; g < g_loc; ++g) {
                    const uint32_t r0 = (g_start + g) * o_lora;
                    if (!load_matrix(ts, wo_a_name, o_lora, o_group_in, 0u, 0u, 1u,
                                     wmode, L.wo_a_grp[g], tot_bytes, true, r0)) {
                        fprintf(stderr, "[ds41] Failed to load wo_a group %u of %s\n", g, wo_a_name.c_str());
                        free_gpu();
                        return false;
                    }
                    precompute_affine_sw(e, L.wo_a_grp[g]);
                }
            }

            /* Column-sharded wo_b [D, o_groups * o_lora] -> G_loc * o_lora cols */
            const bool ok_wob = (tp_ws == 3u)
                ? load_matrix_any(ts, {ap + ".wo_b", lp + ".wo_b"}, hidden_size, o_groups * o_lora,
                                  0u, 0u, 1u, wmode, L.wo_b, tot_bytes, /*allow_bias=*/(tp_rank == 0u),
                                  0u, g_start * o_lora, g_loc * o_lora)
                : load_matrix_any(ts, {ap + ".wo_b", lp + ".wo_b"}, hidden_size, o_groups * o_lora,
                                  2u, tp_rank, tp_ws, wmode, L.wo_b, tot_bytes, true);
            if (!ok_wob) {
                fprintf(stderr, "[ds41] Missing wo_b on %s\n", ap.c_str());
                free_gpu();
                return false;
            }
            precompute_affine_sw(e, L.wo_b);
            (void)ds41_swizzle_mxfp8_scales(L.wo_b, &L.d_wo_b_sc_swz, tot_bytes, e->stream);

            /* Per-layer SWA-128 Ring Buffer [128, 512] BF16 (128 KiB/layer = 5 MiB total) */
            const size_t swa_bytes = static_cast<size_t>(kSwaWindow) * head_dim * sizeof(__nv_bfloat16);
            if (cudaMalloc(&L.d_swa_ring, swa_bytes) != cudaSuccess) {
                free_gpu();
                return false;
            }
            cudaMemset(L.d_swa_ring, 0, swa_bytes);
            kv_tot += swa_bytes;

            /* 6c. KV Compressor source weights (L in {2, 8, 14, 20}) */
            if (L.is_kv_src && L.kv_src >= 0 && L.kv_src < kNumKvSources) {
                KvPool& kp = kv_pools[L.kv_src];
                const std::string cp = (ts.has(ap + ".compressor.norm.weight") || has_any_matrix(ts, ap + ".compressor.wkv"))
                                       ? (ap + ".compressor") : (lp + ".compressor");
                const std::string ip = (has_any_matrix(ts, ap + ".indexer.wk") || has_any_matrix(ts, ap + ".indexer.wq_b"))
                                       ? (ap + ".indexer") : (lp + ".indexer");

                if (!load_vec_bf16_any(ts, {cp + ".norm.weight", cp + ".norm"}, &kp.d_comp_norm_bf16, &tot_bytes) ||
                    !load_matrix_any(ts, {cp + ".wkv"}, head_dim, hidden_size, 0u, 0u, 1u, wmode, kp.comp_wkv, tot_bytes)) {
                    fprintf(stderr, "[ds41] Missing KV compressor weights on %s\n", cp.c_str());
                    free_gpu();
                    return false;
                }
                precompute_affine_sw(e, kp.comp_wkv);
                (void)ds41_swizzle_mxfp8_scales(kp.comp_wkv, &kp.d_comp_wkv_sc_swz, tot_bytes, e->stream);

                if (kp.ratio == 2) {
                    if (!load_matrix_any(ts, {cp + ".wgate"}, head_dim, hidden_size, 0u, 0u, 1u, wmode, kp.comp_wgate, tot_bytes)) {
                        fprintf(stderr, "[ds41] Missing ratio=2 compressor.wgate on %s\n", cp.c_str());
                        free_gpu();
                        return false;
                    }
                    precompute_affine_sw(e, kp.comp_wgate);
                    (void)ds41_swizzle_mxfp8_scales(kp.comp_wgate, &kp.d_comp_wgate_sc_swz, tot_bytes, e->stream);
                }

                if (!load_matrix_as_bf16(ts, {ip + ".wk"}, kIndexHeadDim, head_dim, &kp.d_idx_wk_bf16, tot_bytes, e->stream) ||
                    !load_vec_bf16_any(ts, {ip + ".k_norm.weight", ip + ".k_norm"}, &kp.d_idx_k_norm_bf16, &tot_bytes)) {
                    fprintf(stderr, "[ds41] Missing indexer.wk / k_norm on %s\n", ip.c_str());
                    free_gpu();
                    return false;
                }
            }

            /* 6d. CSA2/DSA Indexer Query source weights (L in {2,8,14,20,24,28,32,36}) */
            if (L.is_idx_src) {
                const std::string ip = (has_any_matrix(ts, ap + ".indexer.wq_b") || has_any_matrix(ts, ap + ".indexer.weights_proj"))
                                       ? (ap + ".indexer") : (lp + ".indexer");
                if (!load_matrix_any(ts, {ip + ".wq_b"}, kIndexHeads * kIndexHeadDim, q_lora,
                                     0u, 0u, 1u, wmode, L.idx_wq_b, tot_bytes) ||
                    !load_matrix_any(ts, {ip + ".weights_proj"}, kIndexHeads, hidden_size,
                                     0u, 0u, 1u, wmode, L.idx_weights_proj, tot_bytes)) {
                    fprintf(stderr, "[ds41] Missing indexer.wq_b / weights_proj on %s\n", ip.c_str());
                    free_gpu();
                    return false;
                }
                precompute_affine_sw(e, L.idx_wq_b);
                precompute_affine_sw(e, L.idx_weights_proj);
                (void)ds41_swizzle_mxfp8_scales(L.idx_wq_b,         &L.d_idx_wq_b_sc_swz, tot_bytes, e->stream);
                (void)ds41_swizzle_mxfp8_scales(L.idx_weights_proj, &L.d_idx_wp_sc_swz,   tot_bytes, e->stream);
            }

            /* 6e. 384E Top-6 MoE + Shared Experts (Asymmetric H128 TP=4 Sharding) */
            const std::string mp = (has_any_matrix(ts, lp + ".ffn.gate") || has_any_matrix(ts, lp + ".ffn.router") ||
                                    has_any_matrix(ts, lp + ".ffn.shared_experts.w1"))
                                   ? (lp + ".ffn")
                                   : (has_any_matrix(ts, lp + ".mlp.gate") || has_any_matrix(ts, lp + ".mlp.router")
                                      ? (lp + ".mlp") : (lp + ".feed_forward"));

            /* Router: allow_bias=false! Bias is applied POST sqrt(softplus(z)) inside ROUTE_SQRTSOFTPLUS_BIAS_TOPK! */
            if (!load_matrix_any(ts, {mp + ".gate", mp + ".router"}, num_experts, hidden_size,
                                 0u, 0u, 1u, BE_WEIGHT_NATIVE, L.moe_router, tot_bytes, /*allow_bias=*/false)) {
                fprintf(stderr, "[ds41] Missing MoE router on %s\n", mp.c_str());
                free_gpu();
                return false;
            }
            (void)ds41_swizzle_mxfp8_scales(L.moe_router, &L.d_router_sc_swz, tot_bytes, e->stream);
            load_vec_f32_any(ts, {
                mp + ".gate.bias",
                mp + ".gate.e_score_correction_bias",
                mp + ".gate.expert_bias",
                mp + ".expert_bias",
                mp + ".router.bias",
                mp + ".router_bias"
            }, &L.d_router_bias, nullptr, &tot_bytes);
            load_vec_f32_any(ts, {
                mp + ".gate.bias_vl",
                mp + ".gate.vl_bias",
                mp + ".gate.e_score_correction_bias_vl",
                mp + ".expert_bias_vl"
            }, &L.d_router_bias_vl, nullptr, &tot_bytes);

            /* 3D Stacked / Native MXFP4 / NVFP4 / Opt-In Strata SSD Experts
             * Supports BOTH default asymmetric H128 TP=4 ({640,640,512,512}) AND optional EP=4 (96E/rank)! */
            const uint32_t e_load_start = ep_start;
            const uint32_t e_load_cnt   = ep_end - ep_start;
            bool ok_moe = false;

            if (want_strata_offload && moe_i_start == 0u && moe_i_len == moe_inter) {
                Ds41PendingStrataLayer pl{};
                pl.backbone_layer = li;
                pl.strata_layer   = static_cast<uint32_t>(pending_strata.size());
                BeJangtParams jp_gu{}, jp_dn{};
                std::string jg_p, ju_p, jd_p;
                if (ds41_strata_probe_layer_experts(
                        ts, mp, e_load_start, e_load_cnt, moe_inter, hidden_size, pl.strata_layer,
                        strata_shard_map, strata_shard_paths, pl.layout, pl.descs,
                        jp_gu, jp_dn, jg_p, ju_p, jd_p)) {
                    bool jang_meta_ok = true;
                    if (pl.layout.codec == kDs41StrataCodecJangt) {
                        L.strata_jp_gu = jp_gu;
                        L.strata_jp_dn = jp_dn;
                        if (!load_vec_f32(ts, jg_p + ".jt_su", &L.d_strata_su_gu, nullptr, &tot_bytes, 0u, hidden_size)) {
                            jang_meta_ok = false;
                        }
                        if (jang_meta_ok && pl.layout.down_codec == kDs41StrataCodecJangt &&
                            !load_vec_f32(ts, jd_p + ".jt_su", &L.d_strata_su_dn, nullptr, &tot_bytes, 0u, moe_inter)) {
                            jang_meta_ok = false;
                        }
                        auto load_cs_opt = [&](const std::string& p, uint32_t K_cs, float** out_cs) {
                            const TensorEntry* pcs = ts.get(p + ".jt_cs");
                            if (!pcs || pcs->shape.size() != 2u) return;
                            const size_t cse = (pcs->dtype == "F32") ? 4u : 2u;
                            std::vector<float> hcs(static_cast<size_t>(e_load_cnt) * K_cs);
                            std::vector<uint8_t> rcs(static_cast<size_t>(K_cs) * cse);
                            for (uint32_t ei = 0u; ei < e_load_cnt; ++ei) {
                                ts.read_named(p + ".jt_cs", static_cast<uint64_t>(e_load_start + ei) * K_cs * cse, rcs.data(), rcs.size());
                                for (uint32_t c = 0u; c < K_cs; ++c) hcs[static_cast<size_t>(ei) * K_cs + c] = host_elem_to_f32(rcs.data(), pcs->dtype, c);
                            }
                            if (cudaMalloc(out_cs, hcs.size() * sizeof(float)) == cudaSuccess) {
                                cudaMemcpy(*out_cs, hcs.data(), hcs.size() * sizeof(float), cudaMemcpyHostToDevice);
                                tot_bytes += hcs.size() * sizeof(float);
                            }
                        };
                        auto load_ocol_opt = [&](const std::string& p, uint32_t O_n, int32_t** out_oc) {
                            if (O_n == 0u || !ts.has(p + ".jt_ocol")) return;
                            std::vector<int32_t> hoc(static_cast<size_t>(e_load_cnt) * O_n, -1);
                            ts.read_named(p + ".jt_ocol", static_cast<uint64_t>(e_load_start) * O_n * 4ULL, hoc.data(), hoc.size() * 4ULL);
                            if (cudaMalloc(out_oc, hoc.size() * sizeof(int32_t)) == cudaSuccess) {
                                cudaMemcpy(*out_oc, hoc.data(), hoc.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
                                tot_bytes += hoc.size() * sizeof(int32_t);
                            }
                        };
                        if (jang_meta_ok) {
                            load_cs_opt(jg_p, hidden_size, &L.d_strata_cs_gu);
                            if (pl.layout.down_codec == kDs41StrataCodecJangt) load_cs_opt(jd_p, moe_inter, &L.d_strata_cs_dn);
                            load_ocol_opt(jg_p, pl.layout.n_out_gu, &L.d_strata_ocol_g);
                            load_ocol_opt(ju_p, pl.layout.n_out_gu, &L.d_strata_ocol_u);
                            if (pl.layout.down_codec == kDs41StrataCodecJangt) load_ocol_opt(jd_p, pl.layout.n_out_dn, &L.d_strata_ocol_d);
                        }
                    }
                    if (jang_meta_ok) {
                        if (pl.layout.codec == kDs41StrataCodecJangt) strata_has_jangt_layers = true;
                        L.strata_offloaded = true;
                        L.strata_layer_idx = pl.strata_layer;
                        L.strata_layout    = pl.layout;
                        pending_strata.push_back(std::move(pl));
                        ok_moe = true;
                    }
                }
            }

            auto try_stacked_triple = [&](const std::string& g_pfx, const std::string& u_pfx, const std::string& d_pfx) -> bool {
                if (!load_moe3d_stacked_proj(ts, g_pfx, e_load_start, e_load_cnt, moe_inter, moe_i_start, moe_i_len,
                                             hidden_size, 0u, hidden_size, L.exp_gate, tot_bytes)) return false;
                if (!load_moe3d_stacked_proj(ts, u_pfx, e_load_start, e_load_cnt, moe_inter, moe_i_start, moe_i_len,
                                             hidden_size, 0u, hidden_size, L.exp_up, tot_bytes)) {
                    L.exp_gate.free_gpu();
                    return false;
                }
                if (!load_moe3d_stacked_proj(ts, d_pfx, e_load_start, e_load_cnt, hidden_size, 0u, hidden_size,
                                             moe_inter, moe_i_start, moe_i_len, L.exp_down, tot_bytes)) {
                    L.exp_gate.free_gpu(); L.exp_up.free_gpu();
                    return false;
                }
                return true;
            };

            if (!ok_moe) {
                ok_moe = try_stacked_triple(mp + ".experts.gate_proj", mp + ".experts.up_proj", mp + ".experts.down_proj");
            }
            if (!ok_moe) {
                ok_moe = try_stacked_triple(mp + ".experts.w1", mp + ".experts.w3", mp + ".experts.w2");
            }
            if (!ok_moe) {
                ok_moe = try_stacked_triple(mp + ".switch_mlp.gate_proj", mp + ".switch_mlp.up_proj", mp + ".switch_mlp.down_proj");
            }
            if (!ok_moe) {
                /* Native GPU EXL3 (1.5 / 2.5 / 3.0 / 4.0 bpw) 3D Stacked or Per-Expert MoE! */
                for (const auto& names : std::vector<std::array<std::string, 3>>{
                        {"gate_proj", "up_proj", "down_proj"}, {"w1", "w3", "w2"}}) {
                    if (ds41_load_exl3_experts(ts, mp, names[0], e_load_start, e_load_cnt, moe_inter, moe_i_start, moe_i_len,
                                               hidden_size, 0u, hidden_size, L.exp_gate, L.exp_gate_w_pooled, tot_bytes, &weight_pool) &&
                        ds41_load_exl3_experts(ts, mp, names[1], e_load_start, e_load_cnt, moe_inter, moe_i_start, moe_i_len,
                                               hidden_size, 0u, hidden_size, L.exp_up, L.exp_up_w_pooled, tot_bytes, &weight_pool) &&
                        ds41_load_exl3_experts(ts, mp, names[2], e_load_start, e_load_cnt, hidden_size, 0u, hidden_size,
                                               moe_inter, moe_i_start, moe_i_len, L.exp_down, L.exp_down_w_pooled, tot_bytes, &weight_pool)) {
                        L.fast_exl3_moe = true;
                        ok_moe = true;
                        break;
                    }
                    if (L.exp_gate_w_pooled) L.exp_gate.d_w = nullptr;
                    if (L.exp_up_w_pooled)   L.exp_up.d_w   = nullptr;
                    if (L.exp_down_w_pooled) L.exp_down.d_w = nullptr;
                    L.exp_gate.free_gpu(); L.exp_up.free_gpu(); L.exp_down.free_gpu();
                    L.exp_gate_w_pooled = L.exp_up_w_pooled = L.exp_down_w_pooled = false;
                }
            }
            if (!ok_moe) {
                /* Native OCP MXFP4 (stacked-3D or per-expert E2M1 + UE8M0 g32 -> DS4.1-1214!) */
                for (const auto& names : std::vector<std::array<std::string, 3>>{
                        {"gate_proj", "up_proj", "down_proj"}, {"w1", "w3", "w2"}}) {
                    if (ds41_load_mxfp4_experts(ts, mp, names[0], e_load_start, e_load_cnt, moe_inter, moe_i_start, moe_i_len,
                                                hidden_size, 0u, hidden_size, L.fp4_gate, tot_bytes, &weight_pool) &&
                        ds41_load_mxfp4_experts(ts, mp, names[1], e_load_start, e_load_cnt, moe_inter, moe_i_start, moe_i_len,
                                                hidden_size, 0u, hidden_size, L.fp4_up, tot_bytes, &weight_pool) &&
                        ds41_load_mxfp4_experts(ts, mp, names[2], e_load_start, e_load_cnt, hidden_size, 0u, hidden_size,
                                                moe_inter, moe_i_start, moe_i_len, L.fp4_down, tot_bytes, &weight_pool)) {
                        L.fast_mxfp4_moe = true;
                        ok_moe = true;
                        break;
                    }
                    L.fp4_gate.free_gpu(); L.fp4_up.free_gpu(); L.fp4_down.free_gpu();
                }
            }
            if (!ok_moe) {
                /* Per-expert ModelOpt NVFP4 (.weight U8 + .weight_scale F8_E4M3 + .weight_scale_2 F32) */
                for (const auto& names : std::vector<std::array<std::string, 3>>{
                        {"gate_proj", "up_proj", "down_proj"}, {"w1", "w3", "w2"}}) {
                    if (ds41_load_modelopt_nvfp4_experts(ts, mp, names[0], e_load_start, e_load_cnt, moe_inter, moe_i_start, moe_i_len,
                                                         hidden_size, 0u, hidden_size, L.fp4_gate, tot_bytes, &weight_pool) &&
                        ds41_load_modelopt_nvfp4_experts(ts, mp, names[1], e_load_start, e_load_cnt, moe_inter, moe_i_start, moe_i_len,
                                                         hidden_size, 0u, hidden_size, L.fp4_up, tot_bytes, &weight_pool) &&
                        ds41_load_modelopt_nvfp4_experts(ts, mp, names[2], e_load_start, e_load_cnt, hidden_size, 0u, hidden_size,
                                                         moe_inter, moe_i_start, moe_i_len, L.fp4_down, tot_bytes, &weight_pool)) {
                        L.fast_nvfp4_moe = true;
                        ok_moe = true;
                        break;
                    }
                    L.fp4_gate.free_gpu(); L.fp4_up.free_gpu(); L.fp4_down.free_gpu();
                }
            }
            if (!ok_moe) {
                const std::string fgu = mp + ".experts.gate_up_proj";
                if (load_moe3d_fused_gu(ts, fgu, e_load_start, e_load_cnt, moe_inter, moe_i_start, moe_i_len,
                                        hidden_size, L.exp_gate, L.exp_up, L.shared_gu_alloc, tot_bytes)) {
                    if (load_moe3d_stacked_proj(ts, mp + ".experts.down_proj", e_load_start, e_load_cnt, hidden_size, 0u, hidden_size,
                                                moe_inter, moe_i_start, moe_i_len, L.exp_down, tot_bytes)) {
                        ok_moe = true;
                    } else {
                        L.exp_gate.free_gpu();
                        if (!L.shared_gu_alloc) L.exp_up.free_gpu();
                        L.exp_up = Moe3DProj{};
                        L.shared_gu_alloc = false;
                    }
                }
            }
            if (!ok_moe) {
                /* Per-expert Compressed-Tensors NVFP4 safetensors (accelerated via native k_ds41_nvfp4_*!) */
                const std::string epfx = mp + ".experts";
                const bool use_w123 = ts.has(epfx + ".0.w1.weight_packed");
                const std::string gn = use_w123 ? "w1" : "gate_proj";
                const std::string un = use_w123 ? "w3" : "up_proj";
                const std::string dn = use_w123 ? "w2" : "down_proj";
                if (load_moe3d_nvfp4_experts(ts, epfx, gn, e_load_start, e_load_cnt, moe_inter, moe_i_start, moe_i_len,
                                             hidden_size, 0u, hidden_size, L.exp_gate, tot_bytes) &&
                    load_moe3d_nvfp4_experts(ts, epfx, un, e_load_start, e_load_cnt, moe_inter, moe_i_start, moe_i_len,
                                             hidden_size, 0u, hidden_size, L.exp_up, tot_bytes) &&
                    load_moe3d_nvfp4_experts(ts, epfx, dn, e_load_start, e_load_cnt, hidden_size, 0u, hidden_size,
                                             moe_inter, moe_i_start, moe_i_len, L.exp_down, tot_bytes)) {
                    L.fast_nvfp4_moe = true;
                    ok_moe = true;
                }
            }
            if (!ok_moe) {
                fprintf(stderr, "[ds41] Failed to load 384E MoE experts on %s (i_start=%u i_len=%u)\n",
                        mp.c_str(), moe_i_start, moe_i_len);
                free_gpu();
                return false;
            }

            /* Verify eligibility for Phase 2 Dedicated BF16-Native JANGT/JANGH2 MoE Megakernels */
            {
                auto gpu_bytes_equal = [](const void* a, const void* b, size_t nbytes) -> bool {
                    if (a == b) return true;
                    if (!a || !b || nbytes == 0u) return false;
                    std::vector<uint8_t> ha(nbytes), hb(nbytes);
                    if (cudaMemcpy(ha.data(), a, nbytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
                        cudaMemcpy(hb.data(), b, nbytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
                        return false;
                    }
                    return memcmp(ha.data(), hb.data(), nbytes) == 0;
                };
                const auto& gp = L.exp_gate;
                const auto& up = L.exp_up;
                const auto& dp = L.exp_down;
                const bool shape_ok =
                    (gp.kind == bloodengine::spark::moe3d::MOE3D_JANGT) &&
                    (up.kind == bloodengine::spark::moe3d::MOE3D_JANGT) &&
                    (gp.jp.b2 == up.jp.b2) && (gp.jp.b2 >= 2u && gp.jp.b2 <= 6u) &&
                    (gp.N == up.N && gp.K == up.K && gp.E == up.E && gp.O == up.O) &&
                    (gp.row_offset == 0u && up.row_offset == 0u && dp.row_offset == 0u) &&
                    (gp.eff_stride_n() == gp.N && up.eff_stride_n() == up.N && dp.eff_stride_n() == dp.N) &&
                    ((gp.K & 127u) == 0u && gp.K <= static_cast<uint32_t>(kHiddenSize)) &&
                    ((dp.K & 127u) == 0u && dp.K <= static_cast<uint32_t>(kMoeInterSize)) &&
                    ((dp.N & 7u) == 0u) && (gp.O <= 16u && dp.O <= 16u) &&
                    ((dp.kind == bloodengine::spark::moe3d::MOE3D_JANGT && dp.jp.b2 >= 2u && dp.jp.b2 <= 6u) ||
                     (dp.kind == bloodengine::spark::moe3d::MOE3D_JANGH2 && dp.bits >= 2u && dp.bits <= 4u));
                if (shape_ok &&
                    gpu_bytes_equal(gp.d_su, up.d_su, static_cast<size_t>(gp.K) * sizeof(float)) &&
                    gpu_bytes_equal(gp.d_cs, up.d_cs, static_cast<size_t>(gp.E) * gp.K * sizeof(float)) &&
                    gpu_bytes_equal(gp.d_ocol, up.d_ocol, static_cast<size_t>(gp.E) * gp.O * sizeof(int32_t)))
                {
                    L.fast_janght_moe = true;
                    const size_t gu_oc_n = static_cast<size_t>(gp.E) * gp.O;
                    const size_t dn_oc_n = static_cast<size_t>(dp.E) * dp.O;
                    L.gu_has_active_outliers = (gp.O > 0u && gp.d_ocol != nullptr && gp.d_b != nullptr) &&
                        (ds41_ocol_has_active(gp.d_ocol, gu_oc_n, e->stream) ||
                         ds41_ocol_has_active(up.d_ocol, gu_oc_n, e->stream));
                    L.dn_has_active_outliers = (dp.kind == bloodengine::spark::moe3d::MOE3D_JANGT) &&
                        (dp.O > 0u && dp.d_ocol != nullptr && dp.d_b != nullptr) &&
                        ds41_ocol_has_active(dp.d_ocol, dn_oc_n, e->stream);
                }
            }

            /* Shared Experts: shared_experts.{w1,w3,w2} or {gate_proj,up_proj,down_proj} with exact H128 slice */
            const std::string sh_g = find_matrix_name(ts, {
                mp + ".shared_experts.w1", mp + ".shared_experts.gate_proj",
                mp + ".shared_expert.w1",  mp + ".shared_expert.gate_proj"
            });
            const std::string sh_u = find_matrix_name(ts, {
                mp + ".shared_experts.w3", mp + ".shared_experts.up_proj",
                mp + ".shared_expert.w3",  mp + ".shared_expert.up_proj"
            });
            const std::string sh_d = find_matrix_name(ts, {
                mp + ".shared_experts.w2", mp + ".shared_experts.down_proj",
                mp + ".shared_expert.w2",  mp + ".shared_expert.down_proj"
            });
            if (!sh_g.empty() && !sh_u.empty() && !sh_d.empty()) {
                const uint32_t sh_full_i = probe_mat_rows(ts, sh_g, moe_inter);
                uint32_t sh_start = 0u, sh_len = 0u;
                if (!compute_inter_slice(sh_full_i, tp_rank, tp_ws, sh_start, sh_len)) {
                    fprintf(stderr, "[ds41] Failed to compute shared_experts slice for I=%u rank=%u/%u\n",
                            sh_full_i, tp_rank, tp_ws);
                    free_gpu();
                    return false;
                }
                if (!load_matrix(ts, sh_g, sh_len, hidden_size, 0u, 0u, 1u, wmode, L.shared_gate, tot_bytes, true, sh_start) ||
                    !load_matrix(ts, sh_u, sh_len, hidden_size, 0u, 0u, 1u, wmode, L.shared_up,   tot_bytes, true, sh_start) ||
                    !load_matrix(ts, sh_d, hidden_size, sh_full_i, 0u, 0u, 1u, wmode, L.shared_down, tot_bytes,
                                 /*allow_bias=*/(tp_rank == 0u), 0u, {}, sh_start, sh_len)) {
                    fprintf(stderr, "[ds41] Failed to load shared_experts on %s (start=%u len=%u)\n",
                            mp.c_str(), sh_start, sh_len);
                    free_gpu();
                    return false;
                }
                precompute_affine_sw(e, L.shared_gate);
                precompute_affine_sw(e, L.shared_up);
                precompute_affine_sw(e, L.shared_down);
                (void)ds41_swizzle_mxfp8_scales(L.shared_gate, &L.d_sh_g_sc_swz, tot_bytes, e->stream);
                (void)ds41_swizzle_mxfp8_scales(L.shared_up,   &L.d_sh_u_sc_swz, tot_bytes, e->stream);
                (void)ds41_swizzle_mxfp8_scales(L.shared_down, &L.d_sh_d_sc_swz, tot_bytes, e->stream);
                L.has_shared_expert = true;
                L.sh_i_len          = sh_len;
                if (sh_len > max_sh_i_len) max_sh_i_len = sh_len;
            }
        }

        /* 6f. Initialize Fixed-Ceiling SparkStrataGpuPool if any MoE layers were registered for NVMe offload */
        if (!pending_strata.empty()) {
            using namespace bloodengine::spark::strata_gpu;
            uint32_t max_exp_b = BE_STRATA_PAGE_ALIGN;
            uint64_t tot_exp_b = 0ULL;
            const uint32_t e_loc_s = static_cast<uint32_t>(pending_strata[0].descs.size());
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
                const uint64_t avail_b = ds41_host_avail_bytes();
                vram_budget_b = (avail_b > (4ULL << 30)) ? ((avail_b - (4ULL << 30)) / 2ULL) : (512ULL << 20u);
            }
            SparkStrataGpuConfig scfg{};
            scfg.num_layers            = static_cast<uint32_t>(pending_strata.size());
            scfg.experts_per_layer     = e_loc_s;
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
            scfg.enable_pdl            = ds41_pdl_enabled();
            scfg.enable_mdts_stripe    = true;
            scfg.enable_mod8_pad       = true;
            scfg.enable_nvme_keepalive = true;
            scfg.enable_doorbell           = strata_doorbell_enabled;
            scfg.enable_corouted_next      = true;
            scfg.enable_nonuniform_budgets = strata_nonuniform_enabled;

            if (strata_pool.init(scfg) != 0) {
                fprintf(stderr, "[ds41] SparkStrataGpuPool init failed\n");
                free_gpu();
                return false;
            }
            for (const auto& spath : strata_shard_paths) {
                if (strata_pool.register_shard_file(spath.c_str()) < 0) {
                    fprintf(stderr, "[ds41] Strata failed to open shard %s\n", spath.c_str());
                    free_gpu();
                    return false;
                }
            }
            for (const auto& pl : pending_strata) {
                for (const auto& d : pl.descs) {
                    if (!strata_pool.register_expert(d)) {
                        fprintf(stderr, "[ds41] Strata failed to register (L=%u, E=%u)\n", d.layer_idx, d.expert_idx);
                        free_gpu();
                        return false;
                    }
                }
            }
            strata_enabled       = true;
            strata_num_layers    = static_cast<uint32_t>(pending_strata.size());
            strata_e_loc         = e_loc_s;
            strata_prefill_hist.assign(static_cast<size_t>(strata_num_layers) * strata_e_loc, 0u);
            strata_prefill_dirty = false;
            const SparkStrataGpuTelemetry st = strata_pool.telemetry();
            tot_bytes += st.vram_pool_bytes;
            if (tp_rank == 0u) {
                fprintf(stderr,
                        "[ds41] Strata NVMe offload active: %u MoE layers x %u experts (%.2f GiB cold), "
                        "VRAM pool=%u slots (%.1f MiB), ram_tier=%llu B, io_uring=%u(iovecs=%u), "
                        "O_DIRECT=%u, keepalive=%u(%ums), lookahead=L+%u\n",
                        strata_num_layers, strata_e_loc,
                        static_cast<double>(tot_exp_b) / (1024.0 * 1024.0 * 1024.0),
                        st.num_vram_slots, static_cast<double>(st.vram_pool_bytes) / (1024.0 * 1024.0),
                        static_cast<unsigned long long>(st.ram_tier_bytes),
                        st.uring_enabled ? 1u : 0u, st.uring_iovec_count,
                        st.direct_io_enabled ? 1u : 0u,
                        st.keepalive_running ? 1u : 0u, st.keepalive_interval_ms,
                        strata_lookahead);
            }
        }

        /* 7. Optional Engram Conditional Memory (L=1, 14) & Native 3-Layer DSpark SpecDec Drafter */
        try_load_engram(e, ts, pfx, mpath, tot_bytes);
        try_load_dspark(e, ts, cfg, root_cfg, mpath, tot_bytes, kv_tot);

        /* 7b. Wave 10D cuBLASLt MXFP8 workspace, BM=64 FlashMLA SMEM opt-in, & Graph pinned staging */
        lt_mxfp8_ws_bytes = 28ULL * 1024ULL * 1024ULL;
        if (cudaMalloc(&d_lt_mxfp8_ws, lt_mxfp8_ws_bytes) != cudaSuccess) {
            d_lt_mxfp8_ws = nullptr;
            lt_mxfp8_ws_bytes = 0;
        }
        mq64_smem_set = (cudaFuncSetAttribute(
            k_ds41_kv_joint_swa_comp_sdpa_mq64,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(kDs41Mq64SmemBytes)) == cudaSuccess);
        mq64_bm64_smem_set = (cudaFuncSetAttribute(
            k_ds41_kv_joint_swa_comp_sdpa_mq64_bm64<false>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(kDs41Mq64Bm64SmemBytes)) == cudaSuccess) &&
            (cudaFuncSetAttribute(
            k_ds41_kv_joint_swa_comp_sdpa_mq64_bm64<true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(kDs41Mq64Bm64SmemBytes)) == cudaSuccess);
        mq64_nvf4_smem_set = (cudaFuncSetAttribute(
            k_ds41_kv_joint_swa_comp_sdpa_mq64_nvf4,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(kDs41Mq64Nvf4SmemBytes)) == cudaSuccess);

        if (cudaHostAlloc(&h_meta_pin,      sizeof(Ds41GraphStepMeta), cudaHostAllocDefault) != cudaSuccess ||
            cudaMalloc(&d_meta,             sizeof(Ds41GraphStepMeta)) != cudaSuccess ||
            cudaHostAlloc(&h_graph_ids_pin, 16u * sizeof(int32_t),     cudaHostAllocDefault) != cudaSuccess ||
            cudaMalloc(&d_graph_ids,        16u * sizeof(int32_t))     != cudaSuccess ||
            cudaHostAlloc(&h_is_img_pin,    16u * sizeof(uint8_t),     cudaHostAllocDefault) != cudaSuccess) {
            free_gpu();
            return false;
        }
        memset(h_meta_pin,      0, sizeof(Ds41GraphStepMeta));
        memset(h_graph_ids_pin, 0, 16u * sizeof(int32_t));
        memset(h_is_img_pin,    0, 16u * sizeof(uint8_t));
        cudaMemset(d_meta,      0, sizeof(Ds41GraphStepMeta));
        cudaMemset(d_graph_ids, 0, 16u * sizeof(int32_t));

        const char* g_env = std::getenv("BE_DS41_GRAPH");
        use_ds41_graphs = (!g_env || std::atoi(g_env) != 0);
        const char* gp_env = std::getenv("BE_DS41_GRAPH_IN_PROF");
        graph_in_prof = (gp_env && std::atoi(gp_env) != 0);
        const char* pf8_env = std::getenv("BE_DS41_PF_FP8");
        use_pf_fp4 = !(pf8_env && std::atoi(pf8_env) != 0);

        if (ds41_parse_bool_env("BE_DS41_DENSE_W4", false)) {
            /* If only one of two Sparks had room for its copy, their shared parts would round differently. */
            if (tp_ws == 1u) build_dense_w4(e);
            else fprintf(stderr, "[ds41] BE_DS41_DENSE_W4 works on one Spark only, writing from the weights as stored\n");
        }

        /* 7c. Load-time GB10 cuBLASLt Autotune (heurs[0..15] at M=2048 -> 0.00 ms Cold Prefill overhead!) */
#ifdef BE_HAS_CUBLASLT
        {
            const char* at_env = std::getenv("BE_DS41_AUTOTUNE");
            const bool do_at   = (!at_env || std::atoi(at_env) != 0);
            if (do_at && e->lt_handle && d_lt_mxfp8_ws && !layers.empty()) {
                constexpr int kTuneM = 2048;
                const size_t max_k   = std::max<size_t>(
                    std::max<size_t>(static_cast<size_t>(kHcMult) * hidden_size, static_cast<size_t>(kEngramInDim)),
                    static_cast<size_t>(g_loc) * o_lora);
                const size_t max_n   = std::max<size_t>(
                    std::max<size_t>(static_cast<size_t>(h_loc) * head_dim, static_cast<size_t>(kEngramKvOutDim)),
                    static_cast<size_t>(hidden_size));
                const size_t x_bytes  = static_cast<size_t>(kTuneM) * max_k * sizeof(__nv_bfloat16);
                const size_t xs_bytes = static_cast<size_t>(kTuneM) * (((max_k >> 5u) + 3ULL) & ~3ULL);
                const size_t y_bytes  = static_cast<size_t>(kTuneM) * max_n * sizeof(float);
                void* d_tx = nullptr;
                uint8_t* d_txs = nullptr;
                void* d_ty = nullptr;
                if (cudaMalloc(&d_tx, x_bytes) == cudaSuccess &&
                    cudaMalloc(&d_txs, xs_bytes) == cudaSuccess &&
                    cudaMalloc(&d_ty, y_bytes) == cudaSuccess) {
                    cudaMemsetAsync(d_tx, 0, x_bytes, e->stream);
                    cudaMemsetAsync(d_txs, 127, xs_bytes, e->stream);
                    cudaEvent_t t0 = nullptr, t1 = nullptr;
                    (void)cudaEventCreate(&t0);
                    (void)cudaEventCreate(&t1);
                    if (t0) cudaEventRecord(t0, e->stream);
                    int n_bf = 0, n_mx = 0;
                    const Layer& L0 = layers[0];
                    if (L0.d_hc_attn_fn_bf16 && ds41_autotune_cublaslt_bf16(
                            e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                            reinterpret_cast<const __nv_bfloat16*>(d_tx), L0.d_hc_attn_fn_bf16,
                            d_ty, true, kTuneM, kHcFnRows, static_cast<int>(kHcMult * hidden_size), e->stream)) ++n_bf;
                    if (L0.moe_router.kind == MAT_BF16 && L0.moe_router.d_w && ds41_autotune_cublaslt_bf16(
                            e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                            reinterpret_cast<const __nv_bfloat16*>(d_tx),
                            reinterpret_cast<const __nv_bfloat16*>(L0.moe_router.d_w),
                            d_ty, true, kTuneM, static_cast<int>(L0.moe_router.N), static_cast<int>(L0.moe_router.K), e->stream)) ++n_bf;
                    if (kv_pools[0].comp_wkv.kind == MAT_BF16 && kv_pools[0].comp_wkv.d_w && ds41_autotune_cublaslt_bf16(
                            e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                            reinterpret_cast<const __nv_bfloat16*>(d_tx),
                            reinterpret_cast<const __nv_bfloat16*>(kv_pools[0].comp_wkv.d_w),
                            d_ty, false, kTuneM, static_cast<int>(kv_pools[0].comp_wkv.N), static_cast<int>(kv_pools[0].comp_wkv.K), e->stream)) ++n_bf;
                    if (layers.size() > 2u && layers[2].idx_weights_proj.kind == MAT_BF16 && layers[2].idx_weights_proj.d_w &&
                        ds41_autotune_cublaslt_bf16(
                            e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                            reinterpret_cast<const __nv_bfloat16*>(d_tx),
                            reinterpret_cast<const __nv_bfloat16*>(layers[2].idx_weights_proj.d_w),
                            d_ty, false, kTuneM, static_cast<int>(layers[2].idx_weights_proj.N), static_cast<int>(layers[2].idx_weights_proj.K), e->stream)) ++n_bf;

                    auto tune_mx = [&](const BeMatrix& m, const uint8_t* swz, int N_eff, int K_eff, int lda_s, int ldc_s) {
                        if (ds41_is_fast_mxfp8(m) && swz != nullptr &&
                            ds41_autotune_cublaslt_mxfp8(
                                e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                                reinterpret_cast<const uint8_t*>(d_tx), d_txs,
                                reinterpret_cast<const uint8_t*>(m.d_w), swz,
                                reinterpret_cast<__nv_bfloat16*>(d_ty),
                                kTuneM, N_eff, K_eff, lda_s, ldc_s, e->stream)) {
                            ++n_mx;
                        }
                    };
                    tune_mx(L0.wq_a, L0.d_wq_a_sc_swz, static_cast<int>(q_lora), static_cast<int>(hidden_size), static_cast<int>(hidden_size), static_cast<int>(q_lora));
                    tune_mx(L0.wkv,  L0.d_wkv_sc_swz,  static_cast<int>(head_dim), static_cast<int>(hidden_size), static_cast<int>(hidden_size), static_cast<int>(head_dim));
                    tune_mx(L0.wq_b, L0.d_wq_b_sc_swz, static_cast<int>(L0.wq_b.N), static_cast<int>(q_lora), static_cast<int>(q_lora), static_cast<int>(L0.wq_b.N));
                    if (layers.size() > 2u) {
                        tune_mx(layers[2].idx_wq_b, layers[2].d_idx_wq_b_sc_swz,
                                static_cast<int>(layers[2].idx_wq_b.N), static_cast<int>(q_lora),
                                static_cast<int>(q_lora), static_cast<int>(layers[2].idx_wq_b.N));
                    }
                    if (o_group_in == static_cast<uint32_t>(kOGroupInDim) && o_lora == static_cast<uint32_t>(kOLoraRank)) {
                        tune_mx(L0.wo_a, L0.d_wo_a_sc_swz, static_cast<int>(o_lora), kOGroupInDim, kOGroupInDim, static_cast<int>(g_loc * o_lora));
                    }
                    tune_mx(L0.wo_b, L0.d_wo_b_sc_swz, static_cast<int>(hidden_size), static_cast<int>(g_loc * o_lora), static_cast<int>(g_loc * o_lora), static_cast<int>(hidden_size));
                    if (L0.has_shared_expert) {
                        tune_mx(L0.shared_gate, L0.d_sh_g_sc_swz, static_cast<int>(L0.sh_i_len), static_cast<int>(hidden_size), static_cast<int>(hidden_size), static_cast<int>(L0.sh_i_len));
                        tune_mx(L0.shared_down, L0.d_sh_d_sc_swz, static_cast<int>(hidden_size), static_cast<int>(L0.sh_i_len), static_cast<int>(L0.sh_i_len), static_cast<int>(hidden_size));
                    }
                    if (engram_active) {
                        tune_mx(engram_layers[0].wkv, engram_layers[0].d_wkv_sc_swz,
                                static_cast<int>(engram_layers[0].wkv.N), static_cast<int>(engram_layers[0].wkv.K),
                                static_cast<int>(engram_layers[0].wkv.K), static_cast<int>(engram_layers[0].wkv.N));
                    }
                    float tune_ms = 0.0f;
                    if (t1) {
                        cudaEventRecord(t1, e->stream);
                        cudaEventSynchronize(t1);
                        if (t0) cudaEventElapsedTime(&tune_ms, t0, t1);
                    }
                    if (t0) cudaEventDestroy(t0);
                    if (t1) cudaEventDestroy(t1);
                    if (tp_rank == 0u) {
                        fprintf(stderr, "[ds41] cuBLASLt GB10 autotune (M=%d): bf16=%d mx=%d in %.1f ms\n",
                                kTuneM, n_bf, n_mx, tune_ms);
                    }
                }
                if (d_tx)  cudaFree(d_tx);
                if (d_txs) cudaFree(d_txs);
                if (d_ty)  cudaFree(d_ty);
            }
        }
#endif

        /* 7d. Advisory 0-ULP SparkCertifiedLmHead (cuts DS4.1 V=129280 lm_head_ms by ~1.7-2.5x!) */
        ensure_ds41_cert_head(e);

        /* 8. Summarize Quantization for e->info.quant_summary */
        if (!layers.empty()) {
            const auto& L0 = layers[0];
            const char* attn_q = (L0.wo_a.kind == MAT_MXFP8) ? "MXFP8"
                               : (L0.wo_a.kind == MAT_BF16)  ? "BF16"
                               : (L0.wq_b.kind == MAT_EXL3)  ? "EXL3"
                               : (L0.wq_b.kind == MAT_JANGT) ? "JANGT"
                               : (L0.wq_b.kind == MAT_JANGH2)? "JANGH2"
                               : (L0.wq_b.kind == MAT_JANG_AFFINE) ? "Affine" : "Mixed";
            const char* dsp_sfx = dspark_loaded ? "+DSpark" : "";
            const char* kv_sfx  = use_int4_mla_kv ? "+INT4_WHT" : "";
            const char* st_sfx  = strata_enabled ? (strata_doorbell_enabled ? "+StrataDB" : "+Strata") : "";
            if (L0.fast_exl3_moe || L0.exp_gate.kind == bloodengine::spark::moe3d::MOE3D_EXL3) {
                snprintf(e->info.quant_summary, sizeof(e->info.quant_summary),
                         "DS4.1-EXL3(%.1fb)+%s%s%s%s%s", 0.5 * static_cast<double>(L0.exp_gate.eff_exl3_bits2()),
                         attn_q, engram_active ? "+Engram" : "", dsp_sfx, kv_sfx, st_sfx);
            } else if (L0.fast_mxfp4_moe || (L0.strata_offloaded && L0.strata_layout.codec == kDs41StrataCodecMxfp4)) {
                snprintf(e->info.quant_summary, sizeof(e->info.quant_summary),
                         "DS4.1-MXFP4+%s%s%s%s%s", attn_q,
                         engram_active ? "+Engram" : "", dsp_sfx, kv_sfx, st_sfx);
            } else if (L0.fast_nvfp4_moe || L0.exp_gate.kind == bloodengine::spark::moe3d::MOE3D_NVFP4 ||
                       (L0.strata_offloaded && L0.strata_layout.codec == kDs41StrataCodecNvfp4)) {
                snprintf(e->info.quant_summary, sizeof(e->info.quant_summary),
                         "DS4.1-NVFP4+%s%s%s%s%s", attn_q,
                         engram_active ? "+Engram" : "", dsp_sfx, kv_sfx, st_sfx);
            } else if (L0.exp_gate.kind == bloodengine::spark::moe3d::MOE3D_JANGT ||
                       (L0.strata_offloaded && L0.strata_layout.codec == kDs41StrataCodecJangt)) {
                const uint32_t b2 = L0.strata_offloaded ? L0.strata_layout.bits : L0.exp_gate.bits;
                snprintf(e->info.quant_summary, sizeof(e->info.quant_summary),
                         "DS4.1-JANGT(%.1fb)+%s%s%s%s%s", 0.5 * static_cast<double>(b2),
                         attn_q, engram_active ? "+Engram" : "", dsp_sfx, kv_sfx, st_sfx);
            } else if (L0.exp_gate.kind == bloodengine::spark::moe3d::MOE3D_JANGH2) {
                snprintf(e->info.quant_summary, sizeof(e->info.quant_summary),
                         "DS4.1-JANGH2(%ub)+%s%s%s%s%s", L0.exp_gate.bits,
                         attn_q, engram_active ? "+Engram" : "", dsp_sfx, kv_sfx, st_sfx);
            } else if (L0.exp_gate.kind == bloodengine::spark::moe3d::MOE3D_AFFINE) {
                snprintf(e->info.quant_summary, sizeof(e->info.quant_summary),
                         "DS4.1-Affine(%ub)+%s%s%s%s%s", L0.exp_gate.bits,
                         attn_q, engram_active ? "+Engram" : "", dsp_sfx, kv_sfx, st_sfx);
            } else {
                snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "DS4.1-%s%s%s%s", attn_q, dsp_sfx, kv_sfx, st_sfx);
            }
        }
        if (tp_rank == 0u) {
            const char* kv_tag = use_int4_mla_kv ? "INT4_WHT" : (use_bf16_kv ? "BF16" : "FP4");
            fprintf(stderr, "[ds41] LOADED L=%u H=%u/%u kv=%s kv_mb=%.1f max_seq=%u engram=%u dspark=%u strata=%u cert_head=%u pdl=%u\n",
                    num_layers, h_loc, num_heads, kv_tag,
                    static_cast<double>(kv_tot) / (1024.0 * 1024.0),
                    max_seq_len, engram_active ? 1u : 0u, dspark_loaded ? 1u : 0u,
                    strata_enabled ? 1u : 0u, (proxy2_head.ready() || e->cert_head_ready) ? 1u : 0u,
                    ds41_pdl_enabled() ? 1u : 0u);
        }

        cudaStreamSynchronize(e->stream);
        if (e->opts.use_cuda_graph && (use_ds41_graphs || dsp_use_graphs) && !reserve_exl3_graph_scratch()) {
            (void)cudaGetLastError();
            use_ds41_graphs = dsp_use_graphs = false;
            fprintf(stderr, "[DS41] EXL3 graph scratch unavailable, using eager steps\n");
        }
        loaded = true;
        return true;
    }

    /* ========================================================================
     * Public API: load_ds41j() — Clean-Room O_DIRECT Pre-Packed DS41JHT1 Rank
     * Loader (TP1/TP2/TP4, Balanced I_rank=576 MXFP4 + MXFP8 + DSpark + ViT +
     * Auto-Attached Engram).
     * ======================================================================== */
    void try_load_engram_from_pack(be_engine* e, const std::string& mpath, uint64_t& tot_bytes) {
        using namespace bloodengine::spark::ds41;
        using namespace bloodengine::spark::ds41_rt;
        using namespace bloodengine::spark::ds41_pack;

        close_engram();
        if (!e) return;
        const char* env_mode = std::getenv("BE_ENGRAM_MODE");
        if (env_mode && (strcmp(env_mode, "off") == 0 || strcmp(env_mode, "0") == 0 ||
                         strcmp(env_mode, "false") == 0 || strcmp(env_mode, "none") == 0)) {
            if (tp_rank == 0u) {
                fprintf(stderr, "[ds41_pack] Engram disabled via --engram off; continuing without Engram.\n");
            }
            return;
        }
        engram_vram_mode = (env_mode && strcmp(env_mode, "vram") == 0);

        std::vector<std::string> dirs;
        auto push_dir = [&](const std::string& d) {
            if (d.empty()) return;
            std::string clean = trim_trailing_slash(d);
            if (!is_directory(clean)) return;
            for (const auto& prev : dirs) if (prev == clean) return;
            dirs.push_back(clean);
        };
        if (e->opts.engram_dir && e->opts.engram_dir[0]) push_dir(e->opts.engram_dir);
        const std::string m_clean = trim_trailing_slash(mpath);
        const std::string m_par   = parent_dir(m_clean);
        push_dir(m_clean + "/engram");
        push_dir(m_clean);
        push_dir(m_par + "/engram");
        push_dir(m_par + "/cyberseek-1214-pack-tp4");

        struct PackedSpec { std::string path; uint64_t srow, erow, fbytes; };
        bool found_packed = false;
        std::string found_dir;
        uint64_t total_rows[2]{0, 0};
        uint32_t page_bytes = 4096u, row_bytes = 264u, rows_per_page = 15u;
        std::vector<PackedSpec> packed_specs[2];

        for (const auto& d : dirs) {
            std::string mtxt;
            JVal mj;
            if (!read_file_text(d + "/engram_manifest.json", mtxt) || !parse_json(mtxt, mj) ||
                mj.get_str("format") != "ds41-engram-packed4k-v1") {
                continue;
            }
            const uint32_t m_ws   = static_cast<uint32_t>(mj.get_i64("world_size", 0));
            const uint32_t pbytes = static_cast<uint32_t>(mj.get_i64("page_bytes", 4096));
            const uint32_t rbytes = static_cast<uint32_t>(mj.get_i64("row_bytes", 264));
            const uint32_t rpp    = static_cast<uint32_t>(mj.get_i64("rows_per_page", 15));
            const JVal* layers_j  = mj.get("layers");
            if (m_ws < 1u || (m_ws % tp_ws) != 0u || pbytes != 4096u || rbytes != 264u || rpp == 0u ||
                !layers_j || layers_j->kind != JVal::JObj) {
                continue;
            }
            const uint32_t per_rank = m_ws / tp_ws;
            const uint32_t r_begin  = tp_rank * per_rank;
            const uint32_t r_end    = r_begin + per_rank;
            std::vector<PackedSpec> cand_specs[2];
            uint64_t cand_rows[2]{0, 0};
            bool ok_all = true;
            for (int i = 0; i < 2; ++i) {
                const JVal* lj = layers_j->get(std::to_string(kEngramLayers[i]));
                const JVal* rj = lj ? lj->get("ranks") : nullptr;
                if (!lj || !rj || rj->kind != JVal::JArr) { ok_all = false; break; }
                cand_rows[i] = static_cast<uint64_t>(lj->get_i64("total_rows", 0));
                if (cand_rows[i] == 0ULL) { ok_all = false; break; }
                for (uint32_t rr = r_begin; rr < r_end; ++rr) {
                    bool found_r = false;
                    for (const auto& entry : rj->arr) {
                        if (static_cast<uint32_t>(entry.get_i64("rank", -1)) == rr) {
                            const std::string fn = entry.get_str("filename");
                            const std::string full = d + "/" + fn;
                            uint64_t fsz = 0;
                            if (!fn.empty() && is_regular_file(full, &fsz) && fsz >= 4096ULL) {
                                cand_specs[i].push_back({
                                    full,
                                    static_cast<uint64_t>(entry.get_i64("start_row", 0)),
                                    static_cast<uint64_t>(entry.get_i64("end_row", 0)),
                                    fsz
                                });
                                found_r = true;
                            }
                            break;
                        }
                    }
                    if (!found_r) { ok_all = false; break; }
                }
                if (!ok_all) break;
            }
            if (ok_all) {
                found_packed  = true;
                found_dir     = d;
                page_bytes    = pbytes;
                row_bytes     = rbytes;
                rows_per_page = rpp;
                total_rows[0] = cand_rows[0];
                total_rows[1] = cand_rows[1];
                packed_specs[0] = std::move(cand_specs[0]);
                packed_specs[1] = std::move(cand_specs[1]);
                break;
            }
        }

        if (!found_packed) {
            if (tp_rank == 0u) {
                fprintf(stderr, "[ds41_pack] Engram packed4k shards not found; skipping Engram.\n");
            }
            return;
        }

        int64_t mults[2][4]{};
        int64_t primes[2][kEngramRowsPerTok]{};
        int64_t offsets[2][kEngramRowsPerTok]{};
        bool parsed_meta = false;
        if (pack_slab.engram_meta.valid && pack_slab.engram_meta.token_map.size() == vocab_size) {
            engram_token_map = pack_slab.engram_meta.token_map;
            engram_pad_id    = pack_slab.engram_meta.pad_id;
            memcpy(mults,   pack_slab.engram_meta.multipliers, sizeof(mults));
            memcpy(primes,  pack_slab.engram_meta.primes,      sizeof(primes));
            memcpy(offsets, pack_slab.engram_meta.offsets,     sizeof(offsets));
            parsed_meta = true;
        } else {
            const std::string meta_fp = found_dir + "/engram_hash_meta_1214.bin";
            if (is_regular_file(meta_fp)) {
                parsed_meta = parse_engram_hash_meta_bin(
                    meta_fp, vocab_size, total_rows, engram_token_map, engram_pad_id, mults, primes, offsets);
            }
        }
        if (!parsed_meta || !engram_pool.init()) {
            close_engram();
            return;
        }

        const bool want_dio = (e->opts.use_direct_io != 0u);
        for (int i = 0; i < 2; ++i) {
            auto& el = engram_layers[i];
            el.layer_id       = kEngramLayers[i];
            el.fmt            = ENGRAM_FMT_PACKED4K_SHARD;
            el.total_rows     = total_rows[i];
            el.page_bytes     = page_bytes;
            el.row_bytes      = row_bytes;
            el.rows_per_page  = rows_per_page;
            el.need_allreduce = (tp_ws > 1u);
            memcpy(el.mults,   mults[i],   sizeof(el.mults));
            memcpy(el.primes,  primes[i],  sizeof(el.primes));
            memcpy(el.offsets, offsets[i], sizeof(el.offsets));

            const std::string ep = "layers." + std::to_string(el.layer_id) + ".engram";
            const BeDs41PackEntry* ek = nullptr;
            const BeDs41PackEntry* eq = nullptr;
            const BeDs41PackEntry* ew = nullptr;
            const BeDs41PackEntry* es = nullptr;
            el.d_k_w_bf16 = reinterpret_cast<__nv_bfloat16*>(pack_slab.ptr_of(ep + ".k_weight", &ek));
            el.d_q_w_bf16 = reinterpret_cast<__nv_bfloat16*>(pack_slab.ptr_of(ep + ".q_weight", &eq));
            uint8_t* pw   = pack_slab.ptr_of(ep + ".wkv.weight", &ew);
            uint8_t* ps   = pack_slab.ptr_of(ep + ".wkv.scales", &es);
            if (!el.d_k_w_bf16 || !el.d_q_w_bf16 || !pw || !ew) {
                if (tp_rank == 0u) fprintf(stderr, "[ds41_pack] Missing Engram proj weights for L%d\n", el.layer_id);
                close_engram();
                return;
            }
            el.wkv = BeMatrix{};
            if (ew->dtype == static_cast<uint32_t>(BeDs41PackDType::U8) && ps && es) {
                el.wkv.kind  = MAT_MXFP8;
                el.wkv.N     = static_cast<uint32_t>(ew->shape[0]);
                el.wkv.K     = static_cast<uint32_t>(ew->shape[1]);
                el.wkv.gs    = 32u;
                el.wkv.d_w   = pw;
                el.wkv.d_s   = ps;
                el.wkv.bytes = ew->nbytes + es->nbytes;
            } else if (ew->dtype == static_cast<uint32_t>(BeDs41PackDType::BF16)) {
                el.wkv.kind  = MAT_BF16;
                el.wkv.N     = static_cast<uint32_t>(ew->shape[0]);
                el.wkv.K     = static_cast<uint32_t>(ew->shape[1]);
                el.wkv.d_w   = pw;
                el.wkv.bytes = ew->nbytes;
            } else {
                close_engram();
                return;
            }
            (void)ds41_swizzle_mxfp8_scales(el.wkv, &el.d_wkv_sc_swz, tot_bytes, e->stream);

            el.packed_descs.clear();
            for (const auto& sp : packed_specs[i]) {
                EngramPackedShard psh{};
                psh.fd         = open_engram_shard_fd(sp.path, want_dio, psh.direct_io);
                psh.dio_align  = psh.direct_io ? ds41_probe_dio_align(psh.fd) : 4096u;
                psh.start_row  = sp.srow;
                psh.end_row    = sp.erow;
                psh.file_bytes = sp.fbytes;
                if (psh.fd < 0) {
                    if (tp_rank == 0u) fprintf(stderr, "[ds41_pack] Cannot open Engram shard %s\n", sp.path.c_str());
                    close_engram();
                    return;
                }
                el.packed_shards.push_back(psh);
                el.packed_descs.push_back(Ds41EngramShardDesc{psh.fd, psh.start_row, psh.end_row, psh.dio_align});
            }
        }

        engram_active = true;
        size_t cache_mb_per_layer = 1024u;
        if (const char* mb_s = std::getenv("BE_ENGRAM_FP8_CACHE_MB")) {
            char* endp = nullptr;
            const long long parsed = std::strtoll(mb_s, &endp, 10);
            if (endp != mb_s && parsed >= 0) cache_mb_per_layer = static_cast<size_t>(parsed);
        }
        const bool prefault_cache = ds41_parse_bool_env("BE_ENGRAM_FP8_CACHE_PREFAULT", false);
        const bool want_keepalive = ds41_parse_bool_env("BE_ENGRAM_NVME_KEEPALIVE", true);
        const bool any_dio = !engram_layers[0].packed_shards.empty() && engram_layers[0].packed_shards[0].direct_io;
        const uint32_t eff_align = !engram_layers[0].packed_shards.empty() ? engram_layers[0].packed_shards[0].dio_align : 4096u;

        if (cache_mb_per_layer > 0u) {
            using bloodengine::spark::engram_fp8::BeEngramFp8CacheConfig;
            using bloodengine::spark::engram_fp8::BeEngramScaleKind;
            for (int i = 0; i < kNumEngramLayers; ++i) {
                BeEngramFp8CacheConfig ccfg{};
                ccfg.max_bytes     = cache_mb_per_layer << 20u;
                ccfg.dio_align     = eff_align;
                ccfg.prefault_slab = prefault_cache;
                ccfg.row_dim       = static_cast<uint32_t>(kEngramHeadDim) + 8u;
                ccfg.scale_kind    = BeEngramScaleKind::BF16;
                (void)engram_layers[i].fp8_cache.init(ccfg);
            }
        }
        if (want_keepalive && !engram_layers[0].packed_shards.empty() && engram_layers[0].packed_shards[0].fd >= 0) {
            (void)engram_keepalive.start_fd(
                engram_layers[0].packed_shards[0].fd, any_dio, 0u,
                std::max<uint32_t>(eff_align, bloodengine::spark::engram_fp8::kDefaultKeepaliveReadBytes));
        }
        const bool fp8_cache_active =
            (engram_layers[0].fp8_cache.capacity() > 0u || engram_layers[1].fp8_cache.capacity() > 0u);
        engram_fused_fp8 = ds41_parse_bool_env("BE_ENGRAM_FUSED_FP8", fp8_cache_active);

        if (tp_rank == 0u) {
            const double cache_mb_tot = static_cast<double>(
                engram_layers[0].fp8_cache.total_slab_bytes() + engram_layers[1].fp8_cache.total_slab_bytes()) /
                (1024.0 * 1024.0);
            fprintf(stderr,
                    "[ds41_pack] Engram ACTIVE (L1/L14) fmt=packed4k_tp dir=%s rows=(%llu,%llu) dio=%u(align=%uB) "
                    "fp8_cache=%.1fMB keepalive=%u fused_fp8=%u\n",
                    found_dir.c_str(),
                    static_cast<unsigned long long>(engram_layers[0].total_rows),
                    static_cast<unsigned long long>(engram_layers[1].total_rows),
                    any_dio ? 1u : 0u, eff_align, cache_mb_tot,
                    engram_keepalive.is_running() ? 1u : 0u, engram_fused_fp8 ? 1u : 0u);
        }
    }

    void try_load_dspark_from_pack(
        be_engine* e, const JVal* cfg, const JVal& root_cfg, uint64_t& tot_bytes, uint64_t& kv_tot)
    {
        using namespace bloodengine::spark::ds41;
        using namespace bloodengine::spark::ds41_rt;
        using namespace bloodengine::spark::ds41_pack;

        free_dspark_gpu();
        if (!e || !cfg || pack_slab.hdr.has_dspark == 0u) return;
        const char* no_dsp = std::getenv("BE_NO_DSPARK");
        if (no_dsp && std::atoi(no_dsp) != 0) return;

        auto bind_mat = [&](const std::string& pfx, BeMatrix& out, bool allow_bias) -> bool {
            out = BeMatrix{};
            const BeDs41PackEntry* ew = nullptr;
            uint8_t* pw = pack_slab.ptr_of(pfx + ".weight", &ew);
            if (!pw || !ew || ew->ndim != 2u) return false;
            if (ew->dtype == static_cast<uint32_t>(BeDs41PackDType::BF16)) {
                out.kind  = MAT_BF16;
                out.N     = static_cast<uint32_t>(ew->shape[0]);
                out.K     = static_cast<uint32_t>(ew->shape[1]);
                out.d_w   = pw;
                out.bytes = ew->nbytes;
            } else if (ew->dtype == static_cast<uint32_t>(BeDs41PackDType::U8)) {
                const BeDs41PackEntry* es = nullptr;
                uint8_t* ps = pack_slab.ptr_of(pfx + ".scales", &es);
                if (!ps || !es) return false;
                out.kind  = MAT_MXFP8;
                out.N     = static_cast<uint32_t>(ew->shape[0]);
                out.K     = static_cast<uint32_t>(ew->shape[1]);
                out.gs    = 32u;
                out.d_w   = pw;
                out.d_s   = ps;
                out.bytes = ew->nbytes + es->nbytes;
            } else {
                return false;
            }
            if (allow_bias) {
                const BeDs41PackEntry* eb = nullptr;
                uint8_t* pb = pack_slab.ptr_of(pfx + ".bias", &eb);
                if (pb && eb && eb->dtype == static_cast<uint32_t>(BeDs41PackDType::F32)) {
                    out.d_bias = reinterpret_cast<float*>(pb);
                }
            }
            return true;
        };

        auto cfg_i64 = [&](const char* k, int64_t def) -> int64_t {
            if (cfg->get(k)) return cfg->get_i64(k, def);
            if (root_cfg.get(k)) return root_cfg.get_i64(k, def);
            return def;
        };
        dsp_num_layers  = static_cast<uint32_t>(cfg_i64("num_nextn_predict_layers", kDsparkLayers));
        if (dsp_num_layers == 0u || dsp_num_layers > static_cast<uint32_t>(kDsparkLayers)) dsp_num_layers = kDsparkLayers;
        dsp_block_size  = static_cast<uint32_t>(cfg_i64("dspark_block_size", kDsparkBlockSize));
        if (dsp_block_size < 2u || dsp_block_size > kDsparkMaxBlk) dsp_block_size = kDsparkBlockSize;
        dsp_noise_tok   = (pack_slab.hdr.dspark_noise_id != 0u)
                        ? static_cast<int32_t>(pack_slab.hdr.dspark_noise_id)
                        : static_cast<int32_t>(cfg_i64("dspark_noise_token_id", kDsparkNoiseTokenId));
        dsp_markov_rank = static_cast<uint32_t>(cfg_i64("dspark_markov_rank", kDsparkMarkovRank));
        dsp_num_experts = static_cast<uint32_t>(cfg_i64("dspark_n_routed_experts", kDsparkExperts));
        dsp_top_k       = static_cast<uint32_t>(cfg_i64("dspark_num_experts_per_tok", kDsparkTopK));

        dsp_tap_layers[0] = (num_layers >= 3u) ? (num_layers - 3u) : 0u;
        dsp_tap_layers[1] = (num_layers >= 2u) ? (num_layers - 2u) : 0u;
        dsp_tap_layers[2] = (num_layers >= 1u) ? (num_layers - 1u) : 0u;
        const JVal* tids = cfg->get("dspark_target_layer_ids");
        if (!tids) tids = root_cfg.get("dspark_target_layer_ids");
        if (tids && tids->kind == JVal::JArr && tids->arr.size() == 3u) {
            for (int i = 0; i < 3; ++i) {
                const int64_t lid = static_cast<int64_t>(tids->arr[i].num);
                if (lid >= 0 && lid < static_cast<int64_t>(num_layers)) {
                    dsp_tap_layers[i] = static_cast<uint32_t>(lid);
                }
            }
        }

        ds41_compute_group_slice(o_groups, tp_rank, tp_ws, dsp_g_start, dsp_g_loc);
        const uint32_t heads_per_g = num_heads / o_groups;
        dsp_h_start     = dsp_g_start * heads_per_g;
        dsp_h_loc       = dsp_g_loc   * heads_per_g;
        dsp_ep_start    = 0u;
        dsp_ep_end      = dsp_num_experts;
        dsp_moe_i_start = moe_i_start;
        dsp_moe_i_len   = moe_i_len;
        const BeMatrix& head_ref = e->tie_embeddings ? e->embed_tokens : e->lm_head;
        dsp_vocab_loc   = head_ref.N;

        uint64_t dsp_bytes = 0ULL;
        uint64_t dsp_kv_b  = 0ULL;

        d_dsp_main_norm_bf16 = reinterpret_cast<__nv_bfloat16*>(pack_slab.ptr_of("mtp.0.main_norm.weight"));
        if (!bind_mat("mtp.0.main_proj", dsp_main_proj, true) || !d_dsp_main_norm_bf16) {
            free_dspark_gpu();
            return;
        }

        auto bf16_vec_to_f32_gpu = [&](const std::string& key, uint32_t len, float** out_f32) -> bool {
            const BeDs41PackEntry* ent = nullptr;
            uint8_t* p = pack_slab.ptr_of(key, &ent);
            if (!p || !ent) return false;
            if (ent->dtype == static_cast<uint32_t>(BeDs41PackDType::F32)) {
                *out_f32 = reinterpret_cast<float*>(p);
                return true;
            }
            if (ent->dtype != static_cast<uint32_t>(BeDs41PackDType::BF16)) return false;
            if (cudaMalloc(out_f32, static_cast<size_t>(len) * sizeof(float)) != cudaSuccess) return false;
            k_eng_bf16_to_f32<<<(len + 255u) / 256u, 256, 0, e->stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(p), *out_f32, len);
            dsp_bytes += static_cast<size_t>(len) * sizeof(float);
            return true;
        };

        dsp_layers.resize(dsp_num_layers);
        for (uint32_t m = 0u; m < dsp_num_layers; ++m) {
            DsparkLayer& dl = dsp_layers[m];
            const std::string lp = "mtp." + std::to_string(m);
            const std::string ap = lp + ".attn";
            const std::string mp = lp + ".ffn";

            dl.d_attn_norm_bf16 = reinterpret_cast<__nv_bfloat16*>(pack_slab.ptr_of(lp + ".attn_norm.weight"));
            dl.d_ffn_norm_bf16  = reinterpret_cast<__nv_bfloat16*>(pack_slab.ptr_of(lp + ".ffn_norm.weight"));
            dl.d_hc_attn_scale  = reinterpret_cast<float*>(pack_slab.ptr_of(lp + ".hc_attn_scale"));
            dl.d_hc_attn_base   = reinterpret_cast<float*>(pack_slab.ptr_of(lp + ".hc_attn_base"));
            dl.d_hc_ffn_scale   = reinterpret_cast<float*>(pack_slab.ptr_of(lp + ".hc_ffn_scale"));
            dl.d_hc_ffn_base    = reinterpret_cast<float*>(pack_slab.ptr_of(lp + ".hc_ffn_base"));
            const float* hc_a_f32 = reinterpret_cast<const float*>(pack_slab.ptr_of(lp + ".hc_attn_fn"));
            const float* hc_f_f32 = reinterpret_cast<const float*>(pack_slab.ptr_of(lp + ".hc_ffn_fn"));
            if (!dl.d_attn_norm_bf16 || !dl.d_ffn_norm_bf16 || !dl.d_hc_attn_scale || !dl.d_hc_attn_base ||
                !dl.d_hc_ffn_scale || !dl.d_hc_ffn_base || !hc_a_f32 || !hc_f_f32) {
                free_dspark_gpu();
                return;
            }
            const size_t hc_elems = static_cast<size_t>(kHcFnRows) * kHcMult * hidden_size;
            const size_t hc_bf_b  = hc_elems * sizeof(__nv_bfloat16);
            if (cudaMalloc(&dl.d_hc_attn_fn_bf16, hc_bf_b) != cudaSuccess ||
                cudaMalloc(&dl.d_hc_ffn_fn_bf16,  hc_bf_b) != cudaSuccess) {
                free_dspark_gpu();
                return;
            }
            const unsigned g_hc = static_cast<unsigned>((hc_elems + 255ULL) / 256ULL);
            k_eng_f32_to_bf16<<<g_hc, 256, 0, e->stream>>>(hc_a_f32, dl.d_hc_attn_fn_bf16, hc_elems);
            k_eng_f32_to_bf16<<<g_hc, 256, 0, e->stream>>>(hc_f_f32, dl.d_hc_ffn_fn_bf16,  hc_elems);
            dsp_bytes += 2ULL * hc_bf_b;

            dl.d_kv_norm_bf16 = reinterpret_cast<__nv_bfloat16*>(pack_slab.ptr_of(ap + ".kv_norm.weight"));
            dl.d_attn_sink    = reinterpret_cast<float*>(pack_slab.ptr_of(ap + ".attn_sink"));
            if (!bind_mat(ap + ".wq_a", dl.wq_a, true) ||
                !bind_mat(ap + ".wq_b", dl.wq_b, true) ||
                !bind_mat(ap + ".wkv",  dl.wkv,  true) ||
                !bind_mat(ap + ".wo_a", dl.wo_a, true) ||
                !bind_mat(ap + ".wo_b", dl.wo_b, tp_rank == 0u) ||
                !bf16_vec_to_f32_gpu(ap + ".q_norm.weight", q_lora, &dl.d_q_norm) ||
                !bf16_vec_to_f32_gpu(ap + ".kv_norm.weight", head_dim, &dl.d_kv_norm) ||
                !dl.d_kv_norm_bf16 || !dl.d_attn_sink) {
                free_dspark_gpu();
                return;
            }

            if (!bind_mat(mp + ".gate", dl.moe_router, false)) {
                free_dspark_gpu();
                return;
            }
            dl.d_router_bias    = reinterpret_cast<float*>(pack_slab.ptr_of(mp + ".gate.bias"));
            dl.d_router_bias_vl = reinterpret_cast<float*>(pack_slab.ptr_of(mp + ".gate.bias_vl"));

            auto bind_fp4_exp = [&](const std::string& proj, Ds41Fp4MoeProj& dst, uint32_t exp_n, uint32_t exp_k) -> bool {
                const BeDs41PackEntry* ew = nullptr;
                const BeDs41PackEntry* es = nullptr;
                uint8_t* pw = pack_slab.ptr_of(mp + ".experts." + proj + ".mxfp4_weight", &ew);
                uint8_t* ps = pack_slab.ptr_of(mp + ".experts." + proj + ".mxfp4_scales", &es);
                if (!pw || !ps || !ew || !es || ew->ndim != 3u) return false;
                dst.d_w      = pw;
                dst.d_s      = ps;
                dst.d_gmult  = nullptr;
                dst.E        = static_cast<uint32_t>(ew->shape[0]);
                dst.N        = exp_n;
                dst.K        = exp_k;
                dst.is_nvfp4 = false;
                dst.w_pooled = true;
                dst.s_pooled = true;
                return (dst.E == dsp_num_experts && ew->shape[1] == exp_n && ew->shape[2] == (exp_k >> 1u));
            };
            if (!bind_fp4_exp("gate_proj", dl.fp4_gate, dsp_moe_i_len, hidden_size) ||
                !bind_fp4_exp("up_proj",   dl.fp4_up,   dsp_moe_i_len, hidden_size) ||
                !bind_fp4_exp("down_proj", dl.fp4_down, hidden_size,   dsp_moe_i_len)) {
                free_dspark_gpu();
                return;
            }
            dl.fast_mxfp4_moe = true;

            if (bind_mat(mp + ".shared_experts.w1", dl.shared_gate, true) &&
                bind_mat(mp + ".shared_experts.w3", dl.shared_up,   true) &&
                bind_mat(mp + ".shared_experts.w2", dl.shared_down, tp_rank == 0u)) {
                dl.has_shared_expert = true;
                dl.sh_i_len          = dl.shared_gate.N;
                if (dl.sh_i_len > max_sh_i_len) max_sh_i_len = dl.sh_i_len;
            }
        }

        const std::string last_lp = "mtp." + std::to_string(dsp_num_layers - 1u);
        d_dsp_final_norm_bf16 = reinterpret_cast<__nv_bfloat16*>(pack_slab.ptr_of(last_lp + ".norm.weight"));
        if (!d_dsp_final_norm_bf16) {
            free_dspark_gpu();
            return;
        }
        d_dsp_conf_proj = reinterpret_cast<__nv_bfloat16*>(pack_slab.ptr_of(last_lp + ".confidence_head.proj.weight"));
        dsp_has_conf    = (d_dsp_conf_proj != nullptr);

        /* Replicate Markov-256 embed & repack Block-16 cyclic Markov-256 head across TP ranks */
        const BeDs41PackEntry* eme = nullptr;
        const BeDs41PackEntry* emh = nullptr;
        uint8_t* pme = pack_slab.ptr_of(last_lp + ".markov_head.embed.weight", &eme);
        uint8_t* pmh = pack_slab.ptr_of(last_lp + ".markov_head.head.weight",  &emh);
        if (pme && pmh && eme && emh && dsp_markov_rank == static_cast<uint32_t>(kDsparkMarkovRank)) {
            const size_t full_me_bytes = static_cast<size_t>(vocab_size) * dsp_markov_rank * sizeof(__nv_bfloat16);
            const size_t loc_mh_bytes  = static_cast<size_t>(dsp_vocab_loc) * dsp_markov_rank * sizeof(__nv_bfloat16);
            const size_t l2_b          = static_cast<size_t>(dsp_vocab_loc) * sizeof(float);
            bool ok_mk = (cudaMalloc(&d_dsp_mh_embed, full_me_bytes) == cudaSuccess &&
                          cudaMalloc(&d_dsp_mh_head,  loc_mh_bytes)  == cudaSuccess &&
                          cudaMalloc(&d_dsp_mh_l2,    l2_b)          == cudaSuccess);
            if (ok_mk) {
                if (tp_ws > 1u && e->roce != nullptr && eme->shape[0] == dsp_vocab_loc) {
                    __nv_bfloat16* d_tmp_mh = nullptr;
                    ok_mk = (be_roce_allgather_fp8(e->roce, pme, d_dsp_mh_embed, eme->nbytes, e->stream) == BE_OK) &&
                            (cudaMalloc(&d_tmp_mh, full_me_bytes) == cudaSuccess) &&
                            (be_roce_allgather_fp8(e->roce, pmh, d_tmp_mh, emh->nbytes, e->stream) == BE_OK);
                    if (ok_mk) {
                        const dim3 rg(((dsp_markov_rank >> 3u) + 255u) / 256u, dsp_vocab_loc);
                        ds41_rt_pdl(e->stream, rg, dim3(256u), 0u, k_ds41_repack_contig_to_b16_bf16,
                                    d_tmp_mh, d_dsp_mh_head, dsp_vocab_loc, dsp_markov_rank, tp_rank, tp_ws);
                        cudaStreamSynchronize(e->stream);
                    }
                    if (d_tmp_mh) cudaFree(d_tmp_mh);
                } else {
                    cudaMemcpyAsync(d_dsp_mh_embed, pme, full_me_bytes, cudaMemcpyDeviceToDevice, e->stream);
                    cudaMemcpyAsync(d_dsp_mh_head,  pmh, loc_mh_bytes,  cudaMemcpyDeviceToDevice, e->stream);
                }
                if (ok_mk) {
                    const unsigned g_l2 = (dsp_vocab_loc + 7u) / 8u;
                    ds41_rt_pdl(e->stream, dim3(g_l2), dim3(256), 0, k_ds41_dspark_mh_l2_norms,
                                d_dsp_mh_head, d_dsp_mh_l2, static_cast<int>(dsp_vocab_loc));
                    dsp_bytes += full_me_bytes + loc_mh_bytes + l2_b;
                    dsp_has_markov = true;
                }
            }
        }

        auto alloc_d = [&](auto** p, size_t nbytes, bool is_kv) -> bool {
            if (cudaMalloc(p, nbytes) != cudaSuccess || *p == nullptr) return false;
            cudaMemset(*p, 0, nbytes);
            if (is_kv) dsp_kv_b += nbytes;
            else       dsp_bytes += nbytes;
            return true;
        };
        auto alloc_h = [&](auto** p, size_t nbytes) -> bool {
            if (cudaHostAlloc(p, nbytes, cudaHostAllocDefault) != cudaSuccess || *p == nullptr) return false;
            memset(*p, 0, nbytes);
            return true;
        };
        const size_t D = hidden_size;
        bool ok_buf =
            alloc_d(&d_dsp_taps,        static_cast<size_t>(kSwaWindow) * 3ULL * D * sizeof(__nv_bfloat16), true) &&
            alloc_d(&d_dsp_taps_lin,    static_cast<size_t>(kDsparkCommitCap) * 3ULL * D * sizeof(__nv_bfloat16), false) &&
            alloc_d(&d_dsp_main_x,      static_cast<size_t>(kDsparkCommitCap) * D * sizeof(__nv_bfloat16), false) &&
            alloc_d(&d_dsp_kv_seed,     static_cast<size_t>(dsp_num_layers) * kDsparkCommitCap * head_dim * sizeof(__nv_bfloat16), false) &&
            alloc_d(&d_dsp_win,         static_cast<size_t>(dsp_num_layers) * kSwaWindow * head_dim * sizeof(__nv_bfloat16), true) &&
            alloc_d(&d_dsp_l0_h4,       2ULL * kHcMult * D * sizeof(__nv_bfloat16), false) &&
            alloc_d(&d_dsp_l0_q,        2ULL * dsp_h_loc * head_dim * sizeof(__nv_bfloat16), false) &&
            alloc_d(&d_dsp_l0_kv,       2ULL * head_dim * sizeof(__nv_bfloat16), false) &&
            alloc_d(&d_dsp_ids,         static_cast<size_t>(kDsparkMaxBlk) * sizeof(int32_t), false) &&
            alloc_d(&d_dsp_prev_tok,    sizeof(int32_t), false) &&
            alloc_d(&d_dsp_out_ids,     static_cast<size_t>(kDsparkMaxBlk) * sizeof(int32_t), false) &&
            alloc_d(&d_dsp_out_confs,   static_cast<size_t>(kDsparkMaxBlk) * sizeof(float), false) &&
            alloc_d(&d_dsp_mk_part_val, static_cast<size_t>(kDsparkMkParts + 2) * sizeof(float), false) &&
            alloc_d(&d_dsp_mk_part_id,  static_cast<size_t>(kDsparkMkParts) * sizeof(int32_t), false) &&
            alloc_d(&d_dsp_meta,        sizeof(Ds41DsparkMeta), false) &&
            alloc_d(&d_dsp_step_meta,   sizeof(Ds41GraphStepMeta), false) &&
            alloc_d(&d_swa_snap,        static_cast<size_t>(num_layers) * kVerifyMaxRows * head_dim * sizeof(__nv_bfloat16), true) &&
            alloc_h(&h_dsp_meta_pin,      sizeof(Ds41DsparkMeta)) &&
            alloc_h(&h_dsp_step_meta_pin, sizeof(Ds41GraphStepMeta)) &&
            alloc_h(&h_dsp_ids_pin,       static_cast<size_t>(kDsparkMaxBlk) * sizeof(int32_t)) &&
            alloc_h(&h_dsp_out_ids_pin,   static_cast<size_t>(kDsparkMaxBlk) * sizeof(int32_t)) &&
            alloc_h(&h_dsp_out_confs_pin, static_cast<size_t>(kDsparkMaxBlk) * sizeof(float));
        for (int s = 0; ok_buf && s < 3; ++s) {
            const size_t sb = static_cast<size_t>(kVerifyMaxRows) * head_dim * sizeof(__nv_bfloat16);
            ok_buf = alloc_d(&d_verify_ckv_save[s], sb, true) && alloc_d(&d_verify_cgate_save[s], sb, true);
        }
        if (!ok_buf) {
            free_dspark_gpu();
            return;
        }

        const char* dg_env = std::getenv("BE_DS41_DSPARK_GRAPH");
        dsp_use_graphs = (!dg_env || std::atoi(dg_env) != 0);
        const char* cf_env = std::getenv("BE_DS41_DSPARK_CONF");
        dsp_conf_explicit  = (cf_env != nullptr);
        const char* cp_env = std::getenv("BE_DS41_COPY_ROWS");
        const int   cp     = cp_env ? std::atoi(cp_env) : 16;
        copy_rows = (cp <= 0) ? 0u : std::min<uint32_t>(std::max<uint32_t>(static_cast<uint32_t>(cp), 8u), kVerifyMaxRows);
        copy_draft.reset();
        dsp_conf_thresh    = cf_env ? static_cast<float>(std::atof(cf_env)) : 0.25f;

        tot_bytes += dsp_bytes;
        kv_tot    += dsp_kv_b;
        dsp_win_last_pos = -1;
        dsp_win_valid    = 0;
        dsp_reset_adaptive();
        dspark_loaded    = true;

        if (tp_rank == 0u) {
            fprintf(stderr,
                    "[ds41_pack] Native MXFP4 DSpark ACTIVE (%uL %uE top-%u B=%u noise=%d taps={%u,%u,%u} "
                    "Markov=%u Conf=%u)\n",
                    dsp_num_layers, dsp_num_experts, dsp_top_k, dsp_block_size, dsp_noise_tok,
                    dsp_tap_layers[0], dsp_tap_layers[1], dsp_tap_layers[2],
                    dsp_has_markov ? dsp_markov_rank : 0u, dsp_has_conf ? 1u : 0u);
        }
    }

    bool load_ds41j(be_engine* e, const std::string& pack_path, const JVal* cfg, const JVal& root_cfg,
                    const std::string& mpath, uint64_t& tot_bytes, uint64_t& kv_tot)
    {
        using namespace bloodengine::spark::ds41;
        using namespace bloodengine::spark::ds41_rt;
        using namespace bloodengine::spark::ds41_pack;

        free_gpu();
        if (!e || !cfg) return false;

        tp_ws   = e->opts.tp_world_size;
        tp_rank = e->opts.tp_rank;
        if ((tp_ws < 1u || tp_ws > 4u) || tp_rank >= tp_ws) return false;

        /* 1. Geometry from config.json */
        num_layers   = static_cast<uint32_t>(cfg->get_i64("num_hidden_layers", kNumLayers));
        hidden_size  = static_cast<uint32_t>(cfg->get_i64("hidden_size", kHiddenSize));
        vocab_size   = static_cast<uint32_t>(cfg->get_i64("vocab_size", kVocabSize));
        num_heads    = static_cast<uint32_t>(cfg->get_i64("num_attention_heads", kNumHeads));
        head_dim     = static_cast<uint32_t>(cfg->get_i64("head_dim", kHeadDim));
        q_lora       = static_cast<uint32_t>(cfg->get_i64("q_lora_rank", kQLoraRank));
        o_lora       = static_cast<uint32_t>(cfg->get_i64("o_lora_rank", kOLoraRank));
        o_groups     = static_cast<uint32_t>(cfg->get_i64("o_groups", kOGroups));
        num_experts  = static_cast<uint32_t>(cfg->get_i64("n_routed_experts",
                                             cfg->get_i64("num_experts", kNumRoutedExperts)));
        top_k        = static_cast<uint32_t>(cfg->get_i64("num_experts_per_tok", kMoeTopK));
        moe_inter    = static_cast<uint32_t>(cfg->get_i64("moe_intermediate_size",
                                             cfg->get_i64("intermediate_size", kMoeInterSize)));
        rms_eps      = static_cast<float>(cfg->get_f64("rms_norm_eps", cfg->get_f64("norm_eps", kRmsEps)));
        routed_scale = static_cast<float>(cfg->get_f64("routed_scaling_factor", kRoutedScale));
        max_seq_len  = std::max<uint32_t>(e->opts.max_seq_len, 256u);
        {
            const char* int4_kv_env = std::getenv("BE_MLA_KV_INT4");
            use_int4_mla_kv = (int4_kv_env && int4_kv_env[0])
                ? ds41_parse_bool_env("BE_MLA_KV_INT4", false)
                : (e->opts.kv_mode == BE_KV_TQ4);
        }
        use_bf16_kv = (!use_int4_mla_kv) && (e->opts.kv_mode == BE_KV_BF16);

        int g0_i = 0, g_loc_i = 0, h0_i = 0, h_loc_i = 0;
        if (num_layers == 0u || head_dim != static_cast<uint32_t>(kHeadDim) ||
            !ds41_head_group_slice(static_cast<int>(num_heads), static_cast<int>(o_groups),
                                   static_cast<int>(tp_rank), static_cast<int>(tp_ws),
                                   g0_i, g_loc_i, h0_i, h_loc_i)) {
            return false;
        }
        g_start    = static_cast<uint32_t>(g0_i);
        g_loc      = static_cast<uint32_t>(g_loc_i);
        h_start    = static_cast<uint32_t>(h0_i);
        h_loc      = static_cast<uint32_t>(h_loc_i);
        o_group_in = (num_heads / o_groups) * head_dim;

        /* 2. Stream rank{r}.ds41j via 8-thread O_DIRECT into single 256B-aligned GPU slab */
        std::string pack_err;
        if (!pack_slab.load(pack_path, moe_inter, e->opts.use_direct_io != 0u, &pack_err)) {
            fprintf(stderr, "[ds41_pack] Failed to load %s: %s\n", pack_path.c_str(), pack_err.c_str());
            free_gpu();
            return false;
        }
        tot_bytes += pack_slab.d_slab_bytes;

        ep_mode     = false;
        ep_start    = 0u;
        ep_end      = num_experts;
        moe_i_start = pack_slab.i_start;
        moe_i_len   = pack_slab.i_rank;

        /* Prefill chunk size: default 16384 on 4x DS41JHT1 so all 384 MXFP4 experts saturate OMMA.SF */
        {
            uint32_t pf_chunk = e->max_m;
            if (const char* env_pf = std::getenv("BE_DS41_PF_CHUNK")) {
                const long v = std::strtol(env_pf, nullptr, 10);
                if (v >= 256 && v <= 32768) pf_chunk = static_cast<uint32_t>((v + 15) & ~15);
            } else if (!std::getenv("BE_PREFILL_CHUNK") && tp_ws >= 4u) {
                pf_chunk = 16384u;
            }
            e->max_m = std::min<uint32_t>(pf_chunk, std::max<uint32_t>(e->opts.max_seq_len, 256u));
        }

        pack_slab.bind_vision(vision);

        /* 3. Populate be_engine metadata */
        snprintf(e->info.arch_name, sizeof(e->info.arch_name), "%s", "deepseek_v41");
        e->info.num_layers        = num_layers;
        e->info.hidden_size       = hidden_size;
        e->info.intermediate_size = moe_inter;
        e->info.num_q_heads       = num_heads;
        e->info.num_kv_heads      = 1u;
        e->info.head_dim          = head_dim;
        e->info.vocab_size        = vocab_size;
        e->info.num_experts       = num_experts;
        e->info.top_k             = top_k;
        e->q_heads_loc            = h_loc;
        e->kv_heads_loc           = 1u;
        e->inter_loc              = moe_i_len;
        e->rms_eps                = rms_eps;
        e->post_norm_eps          = rms_eps;
        e->routed_scaling_factor  = routed_scale;
        e->can_graph_decode       = false;
        e->tie_embeddings         = false;
        e->embed_scale            = 1.0f;
        e->output_mult            = 1.0f;
        e->final_softcap          = 0.0f;

        if (e->eos_ids.empty()) {
            std::string gen_txt;
            JVal gen_cfg;
            if (read_file_text(mpath + "/generation_config.json", gen_txt) && parse_json(gen_txt, gen_cfg)) {
                e->eos_ids = read_eos_ids(gen_cfg, vocab_size);
            }
            if (e->eos_ids.empty()) e->eos_ids = read_eos_ids(*cfg, vocab_size);
            if (e->eos_ids.empty() && cfg != &root_cfg) e->eos_ids = read_eos_ids(root_cfg, vocab_size);
        }

        /* 4. Top-level Embed (replicated BF16 [V, D]), Norm (slab BF16 + owned F32), Head (Block-16 BF16 [V/W, D]) */
        {
            const BeDs41PackEntry* emb_ent = nullptr;
            uint8_t* emb_src = pack_slab.ptr_of("embed.weight", &emb_ent);
            if (!emb_src || !emb_ent || emb_ent->dtype != static_cast<uint32_t>(BeDs41PackDType::BF16)) {
                fprintf(stderr, "[ds41_pack] Missing BF16 embed.weight in rank pack\n");
                free_gpu();
                return false;
            }
            const size_t full_emb_b = static_cast<size_t>(vocab_size) * hidden_size * sizeof(__nv_bfloat16);
            if (cudaMalloc(&e->embed_tokens.d_w, full_emb_b) != cudaSuccess) {
                free_gpu();
                return false;
            }
            e->embed_tokens.kind  = MAT_BF16;
            e->embed_tokens.N     = vocab_size;
            e->embed_tokens.K     = hidden_size;
            e->embed_tokens.bytes = full_emb_b;
            if (tp_ws > 1u && emb_ent->shape[0] * tp_ws == vocab_size) {
                if (!e->roce || be_roce_allgather_fp8(e->roce, emb_src, e->embed_tokens.d_w, emb_ent->nbytes, e->stream) != BE_OK) {
                    fprintf(stderr, "[ds41_pack] RoCE AllGather failed for embed.weight\n");
                    free_gpu();
                    return false;
                }
            } else {
                cudaMemcpyAsync(e->embed_tokens.d_w, emb_src, full_emb_b, cudaMemcpyDeviceToDevice, e->stream);
            }
            tot_bytes += full_emb_b;

            const BeDs41PackEntry* norm_ent = nullptr;
            d_final_norm_bf16 = reinterpret_cast<__nv_bfloat16*>(pack_slab.ptr_of("norm.weight", &norm_ent));
            if (!d_final_norm_bf16 || !norm_ent || norm_ent->dtype != static_cast<uint32_t>(BeDs41PackDType::BF16)) {
                fprintf(stderr, "[ds41_pack] Missing BF16 norm.weight in rank pack\n");
                free_gpu();
                return false;
            }
            const size_t norm_f32_b = static_cast<size_t>(hidden_size) * sizeof(float);
            if (cudaMalloc(&e->d_final_norm, norm_f32_b) != cudaSuccess) {
                free_gpu();
                return false;
            }
            k_eng_bf16_to_f32<<<(hidden_size + 255u) / 256u, 256, 0, e->stream>>>(
                d_final_norm_bf16, e->d_final_norm, hidden_size);
            tot_bytes += norm_f32_b;

            const BeDs41PackEntry* head_ent = nullptr;
            uint8_t* head_src = pack_slab.ptr_of("head.weight", &head_ent);
            if (!head_src || !head_ent || head_ent->dtype != static_cast<uint32_t>(BeDs41PackDType::BF16)) {
                fprintf(stderr, "[ds41_pack] Missing BF16 head.weight in rank pack\n");
                free_gpu();
                return false;
            }
            const bool shard_lm = (tp_ws > 1u) && ((vocab_size % (16u * tp_ws)) == 0u) &&
                                  (head_ent->shape[0] * tp_ws == vocab_size);
            const uint32_t head_n = shard_lm ? static_cast<uint32_t>(head_ent->shape[0]) : vocab_size;
            const size_t head_b   = static_cast<size_t>(head_n) * hidden_size * sizeof(__nv_bfloat16);
            if (cudaMalloc(&e->lm_head.d_w, head_b) != cudaSuccess) {
                free_gpu();
                return false;
            }
            e->lm_head.kind       = MAT_BF16;
            e->lm_head.N          = head_n;
            e->lm_head.K          = hidden_size;
            e->lm_head.bytes      = head_b;
            e->lm_head_sharded_b16 = shard_lm;
            if (shard_lm) {
                __nv_bfloat16* d_head_full = nullptr;
                if (cudaMalloc(&d_head_full, full_emb_b) != cudaSuccess ||
                    !e->roce ||
                    be_roce_allgather_fp8(e->roce, head_src, d_head_full, head_ent->nbytes, e->stream) != BE_OK) {
                    if (d_head_full) cudaFree(d_head_full);
                    fprintf(stderr, "[ds41_pack] RoCE AllGather failed for head.weight\n");
                    free_gpu();
                    return false;
                }
                const dim3 rg(((hidden_size >> 3u) + 255u) / 256u, head_n);
                ds41_rt_pdl(e->stream, rg, dim3(256u), 0u, k_ds41_repack_contig_to_b16_bf16,
                            d_head_full, reinterpret_cast<__nv_bfloat16*>(e->lm_head.d_w),
                            head_n, hidden_size, tp_rank, tp_ws);
                cudaStreamSynchronize(e->stream);
                cudaFree(d_head_full);
            } else {
                cudaMemcpyAsync(e->lm_head.d_w, head_src, head_b, cudaMemcpyDeviceToDevice, e->stream);
            }
            tot_bytes += head_b;
        }

        /* 5. RoPE inv freqs & 4 Shared KV Pools */
        {
            float h_std[kRopeHalfDim]{};
            float h_yarn[kRopeHalfDim]{};
            ds41_build_std_inv_freq(h_std);
            ds41_build_yarn_inv_freq(h_yarn);
            const size_t rb = sizeof(float) * kRopeHalfDim;
            if (cudaMalloc(&d_std_inv_freq, rb) != cudaSuccess ||
                cudaMalloc(&d_yarn_inv_freq, rb) != cudaSuccess) {
                free_gpu();
                return false;
            }
            cudaMemcpy(d_std_inv_freq,  h_std,  rb, cudaMemcpyHostToDevice);
            cudaMemcpy(d_yarn_inv_freq, h_yarn, rb, cudaMemcpyHostToDevice);
            tot_bytes += 2ULL * rb;
        }
        for (int s = 0; s < kNumKvSources; ++s) {
            KvPool& kp = kv_pools[s];
            kp.source_layer = kKvSourceLayers[s];
            kp.ratio        = kKvCompressRatios[s];
            kp.cap          = (kp.ratio == 2) ? ((max_seq_len + 1u) / 2u + 1u) : max_seq_len;
            kp.comp_len     = 0u;
            kp.has_carry    = 0u;
            if (kp.source_layer >= static_cast<int>(num_layers)) continue;
            if (use_int4_mla_kv) {
                const size_t kv_b = static_cast<size_t>(kp.cap) * sizeof(bloodengine::spark::int4_mla_kv::MlaInt4CkvRow);
                const size_t ik_b = static_cast<size_t>(kp.cap) * kIndexKeyBytes;
                if (cudaMalloc(&kp.d_kv_int4, kv_b) != cudaSuccess || cudaMalloc(&kp.d_ik_fp4, ik_b) != cudaSuccess) {
                    free_gpu(); return false;
                }
                cudaMemset(kp.d_kv_int4, 0, kv_b);
                cudaMemset(kp.d_ik_fp4,  0, ik_b);
                kv_tot += kv_b + ik_b;
            } else if (use_bf16_kv) {
                const size_t kv_b = static_cast<size_t>(kp.cap) * kHeadDim * sizeof(__nv_bfloat16);
                const size_t ik_b = static_cast<size_t>(kp.cap) * kIndexHeadDim * sizeof(__nv_bfloat16);
                if (cudaMalloc(&kp.d_kv_bf16, kv_b) != cudaSuccess || cudaMalloc(&kp.d_ik_bf16, ik_b) != cudaSuccess) {
                    free_gpu(); return false;
                }
                cudaMemset(kp.d_kv_bf16, 0, kv_b);
                cudaMemset(kp.d_ik_bf16, 0, ik_b);
                kv_tot += kv_b + ik_b;
            } else {
                const size_t kv_b = static_cast<size_t>(kp.cap) * kKvEntryBytes;
                const size_t ik_b = static_cast<size_t>(kp.cap) * kIndexKeyBytes;
                if (cudaMalloc(&kp.d_kv_fp4, kv_b) != cudaSuccess || cudaMalloc(&kp.d_ik_fp4, ik_b) != cudaSuccess) {
                    free_gpu(); return false;
                }
                cudaMemset(kp.d_kv_fp4, 0, kv_b);
                cudaMemset(kp.d_ik_fp4, 0, ik_b);
                kv_tot += kv_b + ik_b;
            }
            if (kp.ratio == 2) {
                const size_t cb = static_cast<size_t>(kHeadDim) * sizeof(float);
                if (cudaMalloc(&kp.d_carry_ckv, cb) != cudaSuccess ||
                    cudaMalloc(&kp.d_carry_cgate, cb) != cudaSuccess ||
                    cudaMalloc(&kp.d_carry_pos, sizeof(int32_t)) != cudaSuccess) {
                    free_gpu(); return false;
                }
                cudaMemset(kp.d_carry_ckv,   0, cb);
                cudaMemset(kp.d_carry_cgate, 0, cb);
                cudaMemset(kp.d_carry_pos,   0, sizeof(int32_t));
                kv_tot += 2ULL * cb + sizeof(int32_t);
            }
        }

        /* 6. Relay-Free RoCE scratch & EditCopy */
        edit_copy_enabled = ds41_parse_bool_env("BE_EDIT_COPY", false);
        if (edit_copy_enabled) {
            edit_copy_drafter = std::make_unique<bloodengine::spark::edit_copy::BeEditCopyDrafter>();
            edit_copy_drafter->reset();
        }
        if (tp_ws == 4u && ds41_roce_relayfree_enabled()) {
            const size_t f32_cap  = 1024ULL * 1024ULL;
            const size_t bf16_cap = 256ULL * 1024ULL;
            if (cudaMalloc(&d_roce_rf_f32, f32_cap * sizeof(float)) == cudaSuccess &&
                cudaMalloc(&d_roce_rf_bf16, bf16_cap * sizeof(__nv_bfloat16)) == cudaSuccess) {
                roce_rf_f32_cap  = f32_cap;
                roce_rf_bf16_cap = bf16_cap;
            } else {
                if (d_roce_rf_f32)  { cudaFree(d_roce_rf_f32);  d_roce_rf_f32  = nullptr; }
                if (d_roce_rf_bf16) { cudaFree(d_roce_rf_bf16); d_roce_rf_bf16 = nullptr; }
            }
        }

        /* 7. Bind all 40 Layers directly from pack_slab (zero copy for MXFP4/MXFP8/BF16!) */
        auto bind_mat = [&](const std::string& pfx, BeMatrix& out, bool allow_bias) -> bool {
            out = BeMatrix{};
            const BeDs41PackEntry* ew = nullptr;
            uint8_t* pw = pack_slab.ptr_of(pfx + ".weight", &ew);
            if (!pw || !ew || ew->ndim != 2u) return false;
            if (ew->dtype == static_cast<uint32_t>(BeDs41PackDType::BF16)) {
                out.kind  = MAT_BF16;
                out.N     = static_cast<uint32_t>(ew->shape[0]);
                out.K     = static_cast<uint32_t>(ew->shape[1]);
                out.d_w   = pw;
                out.bytes = ew->nbytes;
            } else if (ew->dtype == static_cast<uint32_t>(BeDs41PackDType::U8)) {
                const BeDs41PackEntry* es = nullptr;
                uint8_t* ps = pack_slab.ptr_of(pfx + ".scales", &es);
                if (!ps || !es) return false;
                out.kind  = MAT_MXFP8;
                out.N     = static_cast<uint32_t>(ew->shape[0]);
                out.K     = static_cast<uint32_t>(ew->shape[1]);
                out.gs    = 32u;
                out.d_w   = pw;
                out.d_s   = ps;
                out.bytes = ew->nbytes + es->nbytes;
            } else {
                return false;
            }
            if (allow_bias) {
                const BeDs41PackEntry* eb = nullptr;
                uint8_t* pb = pack_slab.ptr_of(pfx + ".bias", &eb);
                if (pb && eb && eb->dtype == static_cast<uint32_t>(BeDs41PackDType::F32)) {
                    out.d_bias = reinterpret_cast<float*>(pb);
                }
            }
            return true;
        };
        auto bf16_vec_to_f32_gpu = [&](const std::string& key, uint32_t len, float** out_f32) -> bool {
            const BeDs41PackEntry* ent = nullptr;
            uint8_t* p = pack_slab.ptr_of(key, &ent);
            if (!p || !ent) return false;
            if (ent->dtype == static_cast<uint32_t>(BeDs41PackDType::F32)) {
                *out_f32 = reinterpret_cast<float*>(p);
                return true;
            }
            if (ent->dtype != static_cast<uint32_t>(BeDs41PackDType::BF16)) return false;
            if (cudaMalloc(out_f32, static_cast<size_t>(len) * sizeof(float)) != cudaSuccess) return false;
            k_eng_bf16_to_f32<<<(len + 255u) / 256u, 256, 0, e->stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(p), *out_f32, len);
            tot_bytes += static_cast<size_t>(len) * sizeof(float);
            return true;
        };

        layers.resize(num_layers);
        max_sh_i_len = 0u;
        for (uint32_t li = 0u; li < num_layers; ++li) {
            Layer& L = layers[li];
            const int ili = static_cast<int>(li);
            L.kv_src     = ds41_kv_source_idx(ili);
            L.ratio      = (ili < kNumLayers) ? kLayerCompressRatio[ili] : ((ili >= 20) ? 1 : 0);
            L.is_kv_src  = ds41_is_kv_source(ili);
            L.is_idx_src = ds41_is_index_source(ili);
            L.uses_yarn  = ds41_layer_uses_yarn(ili);

            const std::string lp = "layers." + std::to_string(li);
            const std::string ap = lp + ".attn";
            const std::string mp = lp + ".ffn";

            L.d_attn_norm_bf16 = reinterpret_cast<__nv_bfloat16*>(pack_slab.ptr_of(lp + ".attn_norm.weight"));
            L.d_ffn_norm_bf16  = reinterpret_cast<__nv_bfloat16*>(pack_slab.ptr_of(lp + ".ffn_norm.weight"));
            L.d_hc_attn_scale  = reinterpret_cast<float*>(pack_slab.ptr_of(lp + ".hc_attn_scale"));
            L.d_hc_attn_base   = reinterpret_cast<float*>(pack_slab.ptr_of(lp + ".hc_attn_base"));
            L.d_hc_ffn_scale   = reinterpret_cast<float*>(pack_slab.ptr_of(lp + ".hc_ffn_scale"));
            L.d_hc_ffn_base    = reinterpret_cast<float*>(pack_slab.ptr_of(lp + ".hc_ffn_base"));
            const float* hc_a_f32 = reinterpret_cast<const float*>(pack_slab.ptr_of(lp + ".hc_attn_fn"));
            const float* hc_f_f32 = reinterpret_cast<const float*>(pack_slab.ptr_of(lp + ".hc_ffn_fn"));
            if (!L.d_attn_norm_bf16 || !L.d_ffn_norm_bf16 || !L.d_hc_attn_scale || !L.d_hc_attn_base ||
                !L.d_hc_ffn_scale || !L.d_hc_ffn_base || !hc_a_f32 || !hc_f_f32) {
                fprintf(stderr, "[ds41_pack] Missing norms/mHC on %s\n", lp.c_str());
                free_gpu();
                return false;
            }
            const size_t hc_elems = static_cast<size_t>(kHcFnRows) * kHcMult * hidden_size;
            const size_t hc_bf_b  = hc_elems * sizeof(__nv_bfloat16);
            if (cudaMalloc(&L.d_hc_attn_fn_bf16, hc_bf_b) != cudaSuccess ||
                cudaMalloc(&L.d_hc_ffn_fn_bf16,  hc_bf_b) != cudaSuccess) {
                free_gpu();
                return false;
            }
            const unsigned g_hc = static_cast<unsigned>((hc_elems + 255ULL) / 256ULL);
            k_eng_f32_to_bf16<<<g_hc, 256, 0, e->stream>>>(hc_a_f32, L.d_hc_attn_fn_bf16, hc_elems);
            k_eng_f32_to_bf16<<<g_hc, 256, 0, e->stream>>>(hc_f_f32, L.d_hc_ffn_fn_bf16,  hc_elems);
            tot_bytes += 2ULL * hc_bf_b;

            L.d_attn_sink = reinterpret_cast<float*>(pack_slab.ptr_of(ap + ".attn_sink"));
            if (!bind_mat(ap + ".wq_a", L.wq_a, true) ||
                !bind_mat(ap + ".wq_b", L.wq_b, true) ||
                !bind_mat(ap + ".wkv",  L.wkv,  true) ||
                !bind_mat(ap + ".wo_a", L.wo_a, true) ||
                !bind_mat(ap + ".wo_b", L.wo_b, tp_rank == 0u) ||
                !bf16_vec_to_f32_gpu(ap + ".q_norm.weight", q_lora, &L.d_q_norm) ||
                !bf16_vec_to_f32_gpu(ap + ".kv_norm.weight", head_dim, &L.d_kv_norm) ||
                !L.d_attn_sink) {
                fprintf(stderr, "[ds41_pack] Missing MLA weights on %s\n", ap.c_str());
                free_gpu();
                return false;
            }
            (void)ds41_swizzle_mxfp8_scales(L.wq_a, &L.d_wq_a_sc_swz, tot_bytes, e->stream);
            (void)ds41_swizzle_mxfp8_scales(L.wq_b, &L.d_wq_b_sc_swz, tot_bytes, e->stream);
            (void)ds41_swizzle_mxfp8_scales(L.wkv,  &L.d_wkv_sc_swz,  tot_bytes, e->stream);
            (void)ds41_swizzle_mxfp8_scales(L.wo_a, &L.d_wo_a_sc_swz, tot_bytes, e->stream);
            (void)ds41_swizzle_mxfp8_scales(L.wo_b, &L.d_wo_b_sc_swz, tot_bytes, e->stream);

            const size_t swa_bytes = static_cast<size_t>(kSwaWindow) * head_dim * sizeof(__nv_bfloat16);
            if (cudaMalloc(&L.d_swa_ring, swa_bytes) != cudaSuccess) { free_gpu(); return false; }
            cudaMemset(L.d_swa_ring, 0, swa_bytes);
            kv_tot += swa_bytes;

            if (L.is_kv_src && L.kv_src >= 0 && L.kv_src < kNumKvSources) {
                KvPool& kp = kv_pools[L.kv_src];
                const std::string cp = ap + ".compressor";
                const std::string ip = ap + ".indexer";
                kp.d_comp_norm_bf16  = reinterpret_cast<__nv_bfloat16*>(pack_slab.ptr_of(cp + ".norm.weight"));
                kp.d_idx_wk_bf16     = reinterpret_cast<__nv_bfloat16*>(pack_slab.ptr_of(ip + ".wk.weight"));
                kp.d_idx_k_norm_bf16 = reinterpret_cast<__nv_bfloat16*>(pack_slab.ptr_of(ip + ".k_norm.weight"));
                if (!kp.d_comp_norm_bf16 || !bind_mat(cp + ".wkv", kp.comp_wkv, true) ||
                    (kp.ratio == 2 && !bind_mat(cp + ".wgate", kp.comp_wgate, true)) ||
                    !kp.d_idx_wk_bf16 || !kp.d_idx_k_norm_bf16) {
                    fprintf(stderr, "[ds41_pack] Missing KV compressor/indexer key weights on %s\n", lp.c_str());
                    free_gpu();
                    return false;
                }
                (void)ds41_swizzle_mxfp8_scales(kp.comp_wkv,   &kp.d_comp_wkv_sc_swz,   tot_bytes, e->stream);
                if (kp.ratio == 2) {
                    (void)ds41_swizzle_mxfp8_scales(kp.comp_wgate, &kp.d_comp_wgate_sc_swz, tot_bytes, e->stream);
                }
            }

            if (L.is_idx_src) {
                const std::string ip = ap + ".indexer";
                if (!bind_mat(ip + ".wq_b", L.idx_wq_b, true) ||
                    !bind_mat(ip + ".weights_proj", L.idx_weights_proj, true)) {
                    fprintf(stderr, "[ds41_pack] Missing indexer query weights on %s\n", ip.c_str());
                    free_gpu();
                    return false;
                }
                (void)ds41_swizzle_mxfp8_scales(L.idx_wq_b,         &L.d_idx_wq_b_sc_swz, tot_bytes, e->stream);
                (void)ds41_swizzle_mxfp8_scales(L.idx_weights_proj, &L.d_idx_wp_sc_swz,   tot_bytes, e->stream);
            }

            if (!bind_mat(mp + ".gate", L.moe_router, false)) {
                fprintf(stderr, "[ds41_pack] Missing MoE router on %s\n", mp.c_str());
                free_gpu();
                return false;
            }
            (void)ds41_swizzle_mxfp8_scales(L.moe_router, &L.d_router_sc_swz, tot_bytes, e->stream);
            L.d_router_bias    = reinterpret_cast<float*>(pack_slab.ptr_of(mp + ".gate.bias"));
            L.d_router_bias_vl = reinterpret_cast<float*>(pack_slab.ptr_of(mp + ".gate.bias_vl"));

            auto bind_fp4_exp = [&](const std::string& proj, Ds41Fp4MoeProj& dst, uint32_t exp_n, uint32_t exp_k) -> bool {
                const BeDs41PackEntry* ew = nullptr;
                const BeDs41PackEntry* es = nullptr;
                uint8_t* pw = pack_slab.ptr_of(mp + ".experts." + proj + ".mxfp4_weight", &ew);
                uint8_t* ps = pack_slab.ptr_of(mp + ".experts." + proj + ".mxfp4_scales", &es);
                if (!pw || !ps || !ew || !es || ew->ndim != 3u) return false;
                dst.d_w      = pw;
                dst.d_s      = ps;
                dst.d_gmult  = nullptr;
                dst.E        = static_cast<uint32_t>(ew->shape[0]);
                dst.N        = exp_n;
                dst.K        = exp_k;
                dst.is_nvfp4 = false;
                dst.w_pooled = true;
                dst.s_pooled = true;
                return (dst.E == num_experts && ew->shape[1] == exp_n && ew->shape[2] == (exp_k >> 1u));
            };
            if (!bind_fp4_exp("gate_proj", L.fp4_gate, moe_i_len,   hidden_size) ||
                !bind_fp4_exp("up_proj",   L.fp4_up,   moe_i_len,   hidden_size) ||
                !bind_fp4_exp("down_proj", L.fp4_down, hidden_size, moe_i_len)) {
                fprintf(stderr, "[ds41_pack] Missing 384E MXFP4 experts on %s (I_rank=%u)\n", mp.c_str(), moe_i_len);
                free_gpu();
                return false;
            }
            L.fast_mxfp4_moe = true;

            if (bind_mat(mp + ".shared_experts.w1", L.shared_gate, true) &&
                bind_mat(mp + ".shared_experts.w3", L.shared_up,   true) &&
                bind_mat(mp + ".shared_experts.w2", L.shared_down, tp_rank == 0u)) {
                (void)ds41_swizzle_mxfp8_scales(L.shared_gate, &L.d_sh_g_sc_swz, tot_bytes, e->stream);
                (void)ds41_swizzle_mxfp8_scales(L.shared_up,   &L.d_sh_u_sc_swz, tot_bytes, e->stream);
                (void)ds41_swizzle_mxfp8_scales(L.shared_down, &L.d_sh_d_sc_swz, tot_bytes, e->stream);
                L.has_shared_expert = true;
                L.sh_i_len          = L.shared_gate.N;
                if (L.sh_i_len > max_sh_i_len) max_sh_i_len = L.sh_i_len;
            }
        }
        cudaStreamSynchronize(e->stream);

        /* 8. Engram (auto-attached packed4k) & Native 3L MXFP4 DSpark */
        try_load_engram_from_pack(e, mpath, tot_bytes);
        try_load_dspark_from_pack(e, cfg, root_cfg, tot_bytes, kv_tot);

        /* 9. cuBLASLt workspace, SMEM opt-in, Graph staging, autotune & Certified LM Head */
        lt_mxfp8_ws_bytes = 28ULL * 1024ULL * 1024ULL;
        if (cudaMalloc(&d_lt_mxfp8_ws, lt_mxfp8_ws_bytes) != cudaSuccess) {
            d_lt_mxfp8_ws = nullptr;
            lt_mxfp8_ws_bytes = 0;
        }
        mq64_smem_set = (cudaFuncSetAttribute(
            k_ds41_kv_joint_swa_comp_sdpa_mq64,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(kDs41Mq64SmemBytes)) == cudaSuccess);
        mq64_bm64_smem_set = (cudaFuncSetAttribute(
            k_ds41_kv_joint_swa_comp_sdpa_mq64_bm64<false>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(kDs41Mq64Bm64SmemBytes)) == cudaSuccess) &&
            (cudaFuncSetAttribute(
            k_ds41_kv_joint_swa_comp_sdpa_mq64_bm64<true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(kDs41Mq64Bm64SmemBytes)) == cudaSuccess);
        mq64_nvf4_smem_set = (cudaFuncSetAttribute(
            k_ds41_kv_joint_swa_comp_sdpa_mq64_nvf4,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(kDs41Mq64Nvf4SmemBytes)) == cudaSuccess);

        if (cudaHostAlloc(&h_meta_pin,      sizeof(Ds41GraphStepMeta), cudaHostAllocDefault) != cudaSuccess ||
            cudaMalloc(&d_meta,             sizeof(Ds41GraphStepMeta)) != cudaSuccess ||
            cudaHostAlloc(&h_graph_ids_pin, 16u * sizeof(int32_t),     cudaHostAllocDefault) != cudaSuccess ||
            cudaMalloc(&d_graph_ids,        16u * sizeof(int32_t))     != cudaSuccess ||
            cudaHostAlloc(&h_is_img_pin,    16u * sizeof(uint8_t),     cudaHostAllocDefault) != cudaSuccess) {
            free_gpu();
            return false;
        }
        memset(h_meta_pin,      0, sizeof(Ds41GraphStepMeta));
        memset(h_graph_ids_pin, 0, 16u * sizeof(int32_t));
        memset(h_is_img_pin,    0, 16u * sizeof(uint8_t));
        cudaMemset(d_meta,      0, sizeof(Ds41GraphStepMeta));
        cudaMemset(d_graph_ids, 0, 16u * sizeof(int32_t));

        const char* g_env = std::getenv("BE_DS41_GRAPH");
        use_ds41_graphs = (!g_env || std::atoi(g_env) != 0);
        const char* gp_env = std::getenv("BE_DS41_GRAPH_IN_PROF");
        graph_in_prof = (gp_env && std::atoi(gp_env) != 0);
        const char* pf8_env = std::getenv("BE_DS41_PF_FP8");
        use_pf_fp4 = !(pf8_env && std::atoi(pf8_env) != 0);

        if (engram_active && tp_ws > 1u && d_eng_kv_ag_tmp == nullptr) {
            const size_t ag_tmp_b = 16ULL * static_cast<size_t>(5u * hidden_size) * sizeof(__nv_bfloat16);
            if (cudaMalloc(&d_eng_kv_ag_tmp, ag_tmp_b) == cudaSuccess) {
                tot_bytes += ag_tmp_b;
            } else {
                d_eng_kv_ag_tmp = nullptr;
            }
        }
        build_dp_encoder(e, tot_bytes);
        build_pf_nvfp4_shadows(e, tot_bytes);
        if (ds41_parse_bool_env("BE_DS41_DENSE_W4", true)) {
            build_dense_w4(e);
        }
        build_ctrl_i8_shadows(e, tot_bytes);
        ensure_ds41_cert_head(e);

#ifdef BE_HAS_CUBLASLT
        {
            const char* at_env = std::getenv("BE_DS41_AUTOTUNE");
            const bool do_at   = (!at_env || std::atoi(at_env) != 0);
            if (do_at && e->lt_handle && d_lt_mxfp8_ws && !layers.empty()) {
                constexpr int kTuneM = 4096;
                const size_t max_k   = std::max<size_t>(
                    std::max<size_t>(static_cast<size_t>(kHcMult) * hidden_size, static_cast<size_t>(kEngramInDim)),
                    static_cast<size_t>(std::max<uint32_t>(g_loc, o_groups)) * o_lora);
                const size_t max_n   = std::max<size_t>(
                    std::max<size_t>(static_cast<size_t>(std::max<uint32_t>(h_loc, num_heads)) * head_dim, static_cast<size_t>(kEngramKvOutDim)),
                    static_cast<size_t>(hidden_size));
                const size_t x_bytes  = static_cast<size_t>(kTuneM) * max_k * sizeof(__nv_bfloat16);
                const size_t xs_bytes = static_cast<size_t>(kTuneM) * (((max_k >> 4u) + 3ULL) & ~3ULL);
                const size_t y_bytes  = static_cast<size_t>(kTuneM) * max_n * sizeof(float);
                void* d_tx = nullptr;
                uint8_t* d_txs = nullptr;
                void* d_ty = nullptr;
                if (cudaMalloc(&d_tx, x_bytes) == cudaSuccess &&
                    cudaMalloc(&d_txs, xs_bytes) == cudaSuccess &&
                    cudaMalloc(&d_ty, y_bytes) == cudaSuccess) {
                    cudaMemsetAsync(d_tx, 0, x_bytes, e->stream);
                    cudaMemsetAsync(d_txs, 0x38, xs_bytes, e->stream); /* 1.0 in FP8 E4M3 */
                    int n_bf = 0, n_mx = 0, n_nv4 = 0;
                    const Layer& L0 = layers[0];
                    if (L0.d_hc_attn_fn_bf16 && ds41_autotune_cublaslt_bf16(
                            e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                            reinterpret_cast<const __nv_bfloat16*>(d_tx), L0.d_hc_attn_fn_bf16,
                            d_ty, true, kTuneM, kHcFnRows, static_cast<int>(kHcMult * hidden_size), e->stream)) ++n_bf;
                    if (L0.moe_router.kind == MAT_BF16 && L0.moe_router.d_w && ds41_autotune_cublaslt_bf16(
                            e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                            reinterpret_cast<const __nv_bfloat16*>(d_tx),
                            reinterpret_cast<const __nv_bfloat16*>(L0.moe_router.d_w),
                            d_ty, true, kTuneM, static_cast<int>(L0.moe_router.N), static_cast<int>(L0.moe_router.K), e->stream)) ++n_bf;
                    if (kv_pools[0].comp_wkv.kind == MAT_BF16 && kv_pools[0].comp_wkv.d_w && ds41_autotune_cublaslt_bf16(
                            e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                            reinterpret_cast<const __nv_bfloat16*>(d_tx),
                            reinterpret_cast<const __nv_bfloat16*>(kv_pools[0].comp_wkv.d_w),
                            d_ty, false, kTuneM, static_cast<int>(kv_pools[0].comp_wkv.N), static_cast<int>(kv_pools[0].comp_wkv.K), e->stream)) ++n_bf;
                    if (layers.size() > 2u && layers[2].idx_weights_proj.kind == MAT_BF16 && layers[2].idx_weights_proj.d_w &&
                        ds41_autotune_cublaslt_bf16(
                            e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                            reinterpret_cast<const __nv_bfloat16*>(d_tx),
                            reinterpret_cast<const __nv_bfloat16*>(layers[2].idx_weights_proj.d_w),
                            d_ty, false, kTuneM, static_cast<int>(layers[2].idx_weights_proj.N), static_cast<int>(layers[2].idx_weights_proj.K), e->stream)) ++n_bf;

                    auto tune_nv4 = [&](const uint8_t* w, const uint8_t* sc, int N_eff, int K_eff, int lda_s, int ldc_s) {
                        if (w != nullptr && sc != nullptr &&
                            ds41_autotune_cublaslt_nvfp4(
                                e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                                reinterpret_cast<const uint8_t*>(d_tx), d_txs, w, sc,
                                reinterpret_cast<__nv_bfloat16*>(d_ty),
                                kTuneM, N_eff, K_eff, lda_s, ldc_s, e->stream)) {
                            ++n_nv4;
                        }
                    };
                    if (pf_nvfp4_ready) {
                        tune_nv4(L0.nv4_wq_a.w, L0.nv4_wq_a.sc, static_cast<int>(q_lora), static_cast<int>(hidden_size), static_cast<int>(hidden_size), static_cast<int>(q_lora));
                        tune_nv4(L0.nv4_wkv.w,  L0.nv4_wkv.sc,  static_cast<int>(head_dim), static_cast<int>(hidden_size), static_cast<int>(hidden_size), static_cast<int>(head_dim));
                        if (layers.size() > 2u) {
                            tune_nv4(layers[2].nv4_idx_wq_b.w, layers[2].nv4_idx_wq_b.sc,
                                     static_cast<int>(layers[2].idx_wq_b.N), static_cast<int>(q_lora),
                                     static_cast<int>(q_lora), static_cast<int>(layers[2].idx_wq_b.N));
                        }
                        if (dp_enc_ready && !dp_enc_layers.empty() && dp_enc_layers[0].is_nvfp4) {
                            const DpEncLayer& dp0 = dp_enc_layers[0];
                            const int full_q  = static_cast<int>(num_heads * head_dim);
                            const int full_om = static_cast<int>(o_groups * o_lora);
                            tune_nv4(dp0.wq_b_w, dp0.wq_b_sc, full_q, static_cast<int>(q_lora), static_cast<int>(q_lora), full_q);
                            tune_nv4(dp0.wo_a_w, dp0.wo_a_sc, static_cast<int>(o_lora), kOGroupInDim, kOGroupInDim, full_om);
                            tune_nv4(dp0.wo_b_w, dp0.wo_b_sc, static_cast<int>(hidden_size), full_om, full_om, static_cast<int>(hidden_size));
                            if (dp0.has_shared) {
                                tune_nv4(dp0.sh_g_w, dp0.sh_g_sc, kMoeInterSize, static_cast<int>(hidden_size), static_cast<int>(hidden_size), kMoeInterSize);
                                tune_nv4(dp0.sh_d_w, dp0.sh_d_sc, static_cast<int>(hidden_size), kMoeInterSize, kMoeInterSize, static_cast<int>(hidden_size));
                            }
                        }
                        const Layer& Ld = (layers.size() > 20u) ? layers[20] : L0;
                        tune_nv4(Ld.nv4_wq_b.w, Ld.nv4_wq_b.sc, static_cast<int>(Ld.wq_b.N), static_cast<int>(q_lora), static_cast<int>(q_lora), static_cast<int>(Ld.wq_b.N));
                        tune_nv4(Ld.nv4_wo_a.w, Ld.nv4_wo_a.sc, static_cast<int>(o_lora), kOGroupInDim, kOGroupInDim, static_cast<int>(g_loc * o_lora));
                        tune_nv4(Ld.nv4_wo_b.w, Ld.nv4_wo_b.sc, static_cast<int>(hidden_size), static_cast<int>(g_loc * o_lora), static_cast<int>(g_loc * o_lora), static_cast<int>(hidden_size));
                        if (Ld.has_shared_expert) {
                            tune_nv4(Ld.nv4_sh_g.w, Ld.nv4_sh_g.sc, static_cast<int>(Ld.sh_i_len), static_cast<int>(hidden_size), static_cast<int>(hidden_size), static_cast<int>(Ld.sh_i_len));
                            tune_nv4(Ld.nv4_sh_d.w, Ld.nv4_sh_d.sc, static_cast<int>(hidden_size), static_cast<int>(Ld.sh_i_len), static_cast<int>(Ld.sh_i_len), static_cast<int>(hidden_size));
                        }
                        if (engram_active && engram_layers[0].nv4_wkv.w != nullptr) {
                            tune_nv4(engram_layers[0].nv4_wkv.w, engram_layers[0].nv4_wkv.sc,
                                     static_cast<int>(engram_layers[0].wkv.N), static_cast<int>(engram_layers[0].wkv.K),
                                     static_cast<int>(engram_layers[0].wkv.K), static_cast<int>(engram_layers[0].wkv.N));
                        }
                    }

                    cudaMemsetAsync(d_txs, 127, xs_bytes, e->stream); /* 1.0 in UE8M0 */
                    auto tune_mx = [&](const BeMatrix& m, const uint8_t* swz, int N_eff, int K_eff, int lda_s, int ldc_s) {
                        if (ds41_is_fast_mxfp8(m) && swz != nullptr &&
                            ds41_autotune_cublaslt_mxfp8(
                                e->lt_handle, d_lt_mxfp8_ws, lt_mxfp8_ws_bytes,
                                reinterpret_cast<const uint8_t*>(d_tx), d_txs,
                                reinterpret_cast<const uint8_t*>(m.d_w), swz,
                                reinterpret_cast<__nv_bfloat16*>(d_ty),
                                kTuneM, N_eff, K_eff, lda_s, ldc_s, e->stream)) {
                            ++n_mx;
                        }
                    };
                    if (!pf_nvfp4_ready) {
                        tune_mx(L0.wq_a, L0.d_wq_a_sc_swz, static_cast<int>(q_lora), static_cast<int>(hidden_size), static_cast<int>(hidden_size), static_cast<int>(q_lora));
                        tune_mx(L0.wkv,  L0.d_wkv_sc_swz,  static_cast<int>(head_dim), static_cast<int>(hidden_size), static_cast<int>(hidden_size), static_cast<int>(head_dim));
                        tune_mx(L0.wq_b, L0.d_wq_b_sc_swz, static_cast<int>(L0.wq_b.N), static_cast<int>(q_lora), static_cast<int>(q_lora), static_cast<int>(L0.wq_b.N));
                        if (layers.size() > 2u) {
                            tune_mx(layers[2].idx_wq_b, layers[2].d_idx_wq_b_sc_swz,
                                    static_cast<int>(layers[2].idx_wq_b.N), static_cast<int>(q_lora),
                                    static_cast<int>(q_lora), static_cast<int>(layers[2].idx_wq_b.N));
                        }
                        if (o_group_in == static_cast<uint32_t>(kOGroupInDim) && o_lora == static_cast<uint32_t>(kOLoraRank)) {
                            tune_mx(L0.wo_a, L0.d_wo_a_sc_swz, static_cast<int>(o_lora), kOGroupInDim, kOGroupInDim, static_cast<int>(g_loc * o_lora));
                        }
                        tune_mx(L0.wo_b, L0.d_wo_b_sc_swz, static_cast<int>(hidden_size), static_cast<int>(g_loc * o_lora), static_cast<int>(g_loc * o_lora), static_cast<int>(hidden_size));
                        if (L0.has_shared_expert) {
                            tune_mx(L0.shared_gate, L0.d_sh_g_sc_swz, static_cast<int>(L0.sh_i_len), static_cast<int>(hidden_size), static_cast<int>(hidden_size), static_cast<int>(L0.sh_i_len));
                            tune_mx(L0.shared_down, L0.d_sh_d_sc_swz, static_cast<int>(hidden_size), static_cast<int>(L0.sh_i_len), static_cast<int>(L0.sh_i_len), static_cast<int>(hidden_size));
                        }
                        if (engram_active) {
                            tune_mx(engram_layers[0].wkv, engram_layers[0].d_wkv_sc_swz,
                                    static_cast<int>(engram_layers[0].wkv.N), static_cast<int>(engram_layers[0].wkv.K),
                                    static_cast<int>(engram_layers[0].wkv.K), static_cast<int>(engram_layers[0].wkv.N));
                        }
                    }
                    cudaStreamSynchronize(e->stream);
                    if (tp_rank == 0u) {
                        fprintf(stderr, "[ds41_pack] cuBLASLt GB10 autotune (M=%d): bf16=%d nvfp4=%d mx=%d\n",
                                kTuneM, n_bf, n_nv4, n_mx);
                    }
                }
                if (d_tx)  cudaFree(d_tx);
                if (d_txs) cudaFree(d_txs);
                if (d_ty)  cudaFree(d_ty);
            }
        }
#endif

        /* Pre-allocate ALL prefill + decode scratch during load so cold TTFT has ZERO cudaMalloc latency! */
        {
            const uint64_t avail_sc = ds41_host_avail_bytes();
            if (avail_sc == 0ULL || avail_sc >= (5ULL << 30)) {
                const uint32_t pre_m = std::max<uint32_t>(e->max_m, 16u);
                (void)ensure_scratch(pre_m);
                (void)ensure_jmoe_scratch(pre_m);
                (void)ensure_l20_cand_scratch(pre_m);
                if ((h_loc & 15u) == 0u) (void)ensure_splitk_scratch(16u);
                if (dp_enc_ready && tp_ws > 1u && (pre_m % tp_ws) == 0u) (void)ensure_dp_enc_scratch(pre_m);
                if (engram_active) (void)ensure_engram_scratch(pre_m);
                if (engram_active) (void)ensure_is_img_scratch(pre_m);
                /* Pre-touch large UMA prefill slabs during load to eliminate Chunk-1 demand-zero page faults! */
                if (d_h4)          cudaMemsetAsync(d_h4,          0, static_cast<size_t>(scratch_m_cap) * kHcMult * hidden_size * sizeof(__nv_bfloat16), e->stream);
                if (d_branch_bf16) cudaMemsetAsync(d_branch_bf16, 0, static_cast<size_t>(scratch_m_cap) * hidden_size * sizeof(__nv_bfloat16), e->stream);
                if (d_q_bf16)      cudaMemsetAsync(d_q_bf16,      0, static_cast<size_t>(scratch_m_cap) * h_loc * head_dim * sizeof(__nv_bfloat16), e->stream);
                if (d_x_norm_bf16) cudaMemsetAsync(d_x_norm_bf16, 0, static_cast<size_t>(scratch_m_cap) * hidden_size * sizeof(__nv_bfloat16), e->stream);
                if (d_jmoe_down_slot_bf16) cudaMemsetAsync(d_jmoe_down_slot_bf16, 0, static_cast<size_t>(pre_m) * top_k * hidden_size * sizeof(__nv_bfloat16), e->stream);
                const size_t need_lg = static_cast<size_t>(std::max<uint32_t>(pre_m, e->alloc_m_rows)) * num_experts;
                if (need_lg > e->moe_grp_logits_cap) {
                    if (e->d_moe_grp_logits) cudaFree(e->d_moe_grp_logits);
                    if (cudaMalloc(&e->d_moe_grp_logits, need_lg * sizeof(float)) == cudaSuccess) {
                        e->moe_grp_logits_cap = need_lg;
                    } else {
                        e->d_moe_grp_logits = nullptr;
                        e->moe_grp_logits_cap = 0u;
                    }
                }
                const size_t need_mk = static_cast<size_t>(pre_m) * top_k;
                if (need_mk > moe_cap_ids) {
                    if (moe_sc.d_top_ids) cudaFree(moe_sc.d_top_ids);
                    if (moe_sc.d_top_w)   cudaFree(moe_sc.d_top_w);
                    if (cudaMalloc(&moe_sc.d_top_ids, need_mk * sizeof(int32_t)) == cudaSuccess &&
                        cudaMalloc(&moe_sc.d_top_w,   need_mk * sizeof(float))   == cudaSuccess) {
                        moe_cap_ids = need_mk;
                    } else {
                        if (moe_sc.d_top_ids) { cudaFree(moe_sc.d_top_ids); moe_sc.d_top_ids = nullptr; }
                        if (moe_sc.d_top_w)   { cudaFree(moe_sc.d_top_w);   moe_sc.d_top_w   = nullptr; }
                        moe_cap_ids = 0u;
                    }
                }
                if (pre_m > graph_scratch_rows) graph_scratch_rows = pre_m;
            }
        }
        snprintf(e->info.quant_summary, sizeof(e->info.quant_summary),
                 "DS4.1-MXFP4+MXFP8%s%s%s",
                 engram_active ? "+Engram" : "",
                 dspark_loaded ? "+DSpark" : "",
                 use_int4_mla_kv ? "+INT4_WHT" : "");
        if (tp_rank == 0u) {
            const char* kv_tag = use_int4_mla_kv ? "INT4_WHT" : (use_bf16_kv ? "BF16" : "FP4");
            fprintf(stderr,
                    "[ds41_pack] LOADED L=%u H=%u/%u I_rank=%u pf_chunk=%u kv=%s kv_mb=%.1f max_seq=%u "
                    "engram=%u dspark=%u vision=%u cert_head=%u pdl=%u\n",
                    num_layers, h_loc, num_heads, moe_i_len, e->max_m, kv_tag,
                    static_cast<double>(kv_tot) / (1024.0 * 1024.0), max_seq_len,
                    engram_active ? 1u : 0u, dspark_loaded ? 1u : 0u,
                    vision.valid ? 1u : 0u, (proxy2_head.ready() || e->cert_head_ready) ? 1u : 0u,
                    ds41_pdl_enabled() ? 1u : 0u);
        }

        cudaStreamSynchronize(e->stream);
        loaded = true;
        return true;
    }

    /* ========================================================================
     * Public API: reset_state()
     * ======================================================================== */
    void reset_state(be_engine* e) {
        using namespace bloodengine::spark::ds41;
        if (!loaded) return;
        cudaStream_t st = e ? e->stream : nullptr;

        for (int s = 0; s < kNumKvSources; ++s) {
            KvPool& kp = kv_pools[s];
            kp.comp_len  = 0u;
            kp.has_carry = 0u;
            if (kp.d_carry_ckv)   cudaMemsetAsync(kp.d_carry_ckv,   0, static_cast<size_t>(kHeadDim) * sizeof(float), st);
            if (kp.d_carry_cgate) cudaMemsetAsync(kp.d_carry_cgate, 0, static_cast<size_t>(kHeadDim) * sizeof(float), st);
            if (kp.d_carry_pos)   cudaMemsetAsync(kp.d_carry_pos,   0, sizeof(int32_t), st);
        }
        const size_t swa_bytes = static_cast<size_t>(kSwaWindow) * head_dim * sizeof(__nv_bfloat16);
        for (auto& L : layers) {
            if (L.d_swa_ring) cudaMemsetAsync(L.d_swa_ring, 0, swa_bytes, st);
        }
        engram_hist_prev3[0] = static_cast<int32_t>(engram_pad_id);
        engram_hist_prev3[1] = static_cast<int32_t>(engram_pad_id);
        engram_hist_prev3[2] = static_cast<int32_t>(engram_pad_id);

        if (dspark_loaded) {
            dsp_win_last_pos = -1;
            dsp_win_valid    = 0;
            if (d_dsp_win)  cudaMemsetAsync(d_dsp_win,  0, static_cast<size_t>(dsp_num_layers) * kSwaWindow * head_dim * sizeof(__nv_bfloat16), st);
            if (d_dsp_taps) cudaMemsetAsync(d_dsp_taps, 0, static_cast<size_t>(kSwaWindow) * 3ULL * hidden_size * sizeof(__nv_bfloat16), st);
            dsp_reset_adaptive();
        }
        if (strata_enabled) {
            strata_pool.reset_sequence();
            std::fill(strata_prefill_hist.begin(), strata_prefill_hist.end(), 0u);
            strata_prefill_dirty = false;
        }
        if (edit_copy_drafter) {
            edit_copy_drafter->reset();
        }
        for (auto& swa : staged_swa128) {
            swa.committed_pos = 0u;
        }
        if (st) cudaStreamSynchronize(st);
    }

    /* ========================================================================
     * Public API: free_gpu()
     * ======================================================================== */
    /* Copies the attention, shared-expert, and Engram dense weights to 4 bits (decode M<=16 only). */
    void build_dense_w4(be_engine* e) {
        using namespace bloodengine::spark::ds41;
        using namespace bloodengine::spark::ds41_rt;
        struct Item { const BeMatrix* m; Ds41DenseW4* c; };
        std::vector<Item> items;
        for (auto& L : layers) {
            const bool qkv = ds41_is_fast_mxfp8(L.wq_a) && ds41_is_fast_mxfp8(L.wkv);
            const bool sh  = L.has_shared_expert && ds41_is_fast_mxfp8(L.shared_gate) && ds41_is_fast_mxfp8(L.shared_up);
            auto add = [&](const BeMatrix& m, Ds41DenseW4& c, bool ok) { if (ok && ds41_is_fast_mxfp8(m)) items.push_back({&m, &c}); };
            add(L.wq_a, L.w4_q_a, qkv);           add(L.wkv, L.w4_kv, qkv);          add(L.wq_b, L.w4_q_b, true);
            add(L.idx_wq_b, L.w4_idx, L.is_idx_src); add(L.wo_a, L.w4_o_a, true);    add(L.wo_b, L.w4_o_b, true);
            add(L.shared_gate, L.w4_sh_g, sh);    add(L.shared_up, L.w4_sh_u, sh);   add(L.shared_down, L.w4_sh_d, L.has_shared_expert);
        }
        if (engram_active) {
            for (int i = 0; i < kNumEngramLayers; ++i) {
                if (ds41_is_fast_mxfp8(engram_layers[i].wkv)) {
                    items.push_back({&engram_layers[i].wkv, &engram_layers[i].w4_wkv});
                }
            }
        }
        if (dspark_loaded && ds41_parse_bool_env("BE_DS41_DSPARK_W4", true)) {
            if (ds41_is_fast_mxfp8(dsp_main_proj)) {
                items.push_back({&dsp_main_proj, &dsp_w4_main_proj});
            }
            for (auto& dl : dsp_layers) {
                const bool qkv = ds41_is_fast_mxfp8(dl.wq_a) && ds41_is_fast_mxfp8(dl.wkv);
                const bool sh  = dl.has_shared_expert && ds41_is_fast_mxfp8(dl.shared_gate) && ds41_is_fast_mxfp8(dl.shared_up);
                auto add_d = [&](const BeMatrix& m, Ds41DenseW4& c, bool ok) { if (ok && ds41_is_fast_mxfp8(m)) items.push_back({&m, &c}); };
                add_d(dl.wq_a, dl.w4_q_a, qkv);         add_d(dl.wkv, dl.w4_kv, qkv);        add_d(dl.wq_b, dl.w4_q_b, true);
                add_d(dl.wo_a, dl.w4_o_a, true);        add_d(dl.wo_b, dl.w4_o_b, true);
                add_d(dl.shared_gate, dl.w4_sh_g, sh);  add_d(dl.shared_up, dl.w4_sh_u, sh); add_d(dl.shared_down, dl.w4_sh_d, dl.has_shared_expert);
            }
        }
        auto pad = [](size_t v) { return (v + 255u) & ~static_cast<size_t>(255u); };
        size_t total = 0, free_b = 0, all_b = 0;
        for (const Item& it : items) {
            const size_t nk = static_cast<size_t>(it.m->N) * it.m->K;
            total += pad(nk / 2u) + pad(nk / 32u);
        }
        constexpr size_t kLeaveFree = 4ull << 30;
        bool local_ok = (total > 0u) && (cudaMemGetInfo(&free_b, &all_b) == cudaSuccess) && (free_b >= total + kLeaveFree);
        if (tp_ws > 1u && e->roce != nullptr) {
            uint8_t msg[64]{};
            msg[0] = local_ok ? 1u : 0u;
            int agree = 0;
            if (be_roce_agree_ctrl_64b(e->roce, msg, &agree) != BE_OK || !agree || !local_ok) {
                if (tp_rank == 0u) {
                    fprintf(stderr, "[ds41] skipping 4-bit dense shadow (rank consensus: local_ok=%d agree=%d, %.2f GB needed, %.2f GB free)\n",
                            local_ok ? 1 : 0, agree, total / 1e9, free_b / 1e9);
                }
                return;
            }
        } else if (!local_ok) {
            fprintf(stderr, "[ds41] no 4-bit copy of the dense weights: %.2f GB needed, %.2f GB free\n", total / 1e9, free_b / 1e9);
            return;
        }
        if (cudaMalloc(&d_dense_w4, total) != cudaSuccess) {
            d_dense_w4 = nullptr;
            fprintf(stderr, "[ds41] cudaMalloc failed for 4-bit dense copy (%.2f GB)\n", total / 1e9);
            return;
        }
        uint8_t* p = d_dense_w4;
        for (const Item& it : items) {
            const size_t nk = static_cast<size_t>(it.m->N) * it.m->K;
            uint8_t* w = p;
            uint8_t* s = w + pad(nk / 2u);
            p = s + pad(nk / 32u);
            k_ds41_dense_w4_build<<<it.m->N, 256, 0, e->stream>>>(
                reinterpret_cast<const uint8_t*>(it.m->d_w), reinterpret_cast<const uint8_t*>(it.m->d_s),
                reinterpret_cast<uint32_t*>(w), s, static_cast<int>(it.m->N), static_cast<int>(it.m->K));
            *it.c = {w, s};
        }
        if (cudaStreamSynchronize(e->stream) != cudaSuccess) {
            for (const Item& it : items) *it.c = {};
            cudaFree(d_dense_w4);
            d_dense_w4 = nullptr;
            return;
        }
        if (tp_rank == 0u) {
            fprintf(stderr, "[ds41] 4-bit copy of %zu dense matrices for decode: %.2f GB\n", items.size(), total / 1e9);
        }
    }

    void build_ctrl_i8_shadows(be_engine* e, size_t& tot_bytes) {
        using namespace bloodengine::spark::ds41;
        using namespace bloodengine::spark::ds41_rt;
        if (d_ctrl_i8_slab != nullptr || hidden_size != static_cast<uint32_t>(kHiddenSize)) return;
        if (!ds41_parse_bool_env("BE_DS41_CTRL_I8", true) || e->exact_prefill_parity) return;
        const auto align256 = [](size_t x) -> size_t { return (x + 255ULL) & ~255ULL; };
        size_t total = 0ULL;
        const size_t hc_i8_b = align256(static_cast<size_t>(kHcFnRows) * kHcFlatDim);
        const size_t hc_sc_b = align256(static_cast<size_t>(kHcFnRows) * sizeof(float));
        const size_t rt_i8_b = align256(static_cast<size_t>(num_experts) * kHiddenSize);
        const size_t rt_sc_b = align256(static_cast<size_t>(num_experts) * sizeof(float));
        for (const auto& L : layers) {
            if (L.d_hc_attn_fn_bf16 != nullptr) total += hc_i8_b + hc_sc_b;
            if (L.d_hc_ffn_fn_bf16  != nullptr) total += hc_i8_b + hc_sc_b;
            if (L.moe_router.kind == MAT_BF16 && L.moe_router.d_w != nullptr &&
                L.moe_router.N == num_experts && L.moe_router.K == kHiddenSize) {
                total += rt_i8_b + rt_sc_b;
            }
        }
        if (total == 0ULL) return;
        if (cudaMalloc(&d_ctrl_i8_slab, total) != cudaSuccess || d_ctrl_i8_slab == nullptr) {
            d_ctrl_i8_slab = nullptr;
            return;
        }
        uint8_t* p = d_ctrl_i8_slab;
        size_t n_mats = 0ULL;
        for (auto& L : layers) {
            if (L.d_hc_attn_fn_bf16 != nullptr) {
                L.d_hc_attn_fn_i8 = reinterpret_cast<int8_t*>(p); p += hc_i8_b;
                L.d_hc_attn_fn_sc = reinterpret_cast<float*>(p);  p += hc_sc_b;
                ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(kHcFnRows)), dim3(256u), 0u,
                    k_ds41_build_i8_row_shadow, L.d_hc_attn_fn_bf16, L.d_hc_attn_fn_i8, L.d_hc_attn_fn_sc,
                    kHcFnRows, kHcFlatDim);
                ++n_mats;
            }
            if (L.d_hc_ffn_fn_bf16 != nullptr) {
                L.d_hc_ffn_fn_i8 = reinterpret_cast<int8_t*>(p); p += hc_i8_b;
                L.d_hc_ffn_fn_sc = reinterpret_cast<float*>(p);  p += hc_sc_b;
                ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(kHcFnRows)), dim3(256u), 0u,
                    k_ds41_build_i8_row_shadow, L.d_hc_ffn_fn_bf16, L.d_hc_ffn_fn_i8, L.d_hc_ffn_fn_sc,
                    kHcFnRows, kHcFlatDim);
                ++n_mats;
            }
            if (L.moe_router.kind == MAT_BF16 && L.moe_router.d_w != nullptr &&
                L.moe_router.N == num_experts && L.moe_router.K == kHiddenSize) {
                L.d_router_i8    = reinterpret_cast<int8_t*>(p); p += rt_i8_b;
                L.d_router_i8_sc = reinterpret_cast<float*>(p);  p += rt_sc_b;
                ds41_rt_pdl(e->stream, dim3(num_experts), dim3(256u), 0u,
                    k_ds41_build_i8_row_shadow,
                    reinterpret_cast<const __nv_bfloat16*>(L.moe_router.d_w),
                    L.d_router_i8, L.d_router_i8_sc, static_cast<int>(num_experts), kHiddenSize);
                ++n_mats;
            }
        }
        if (cudaStreamSynchronize(e->stream) != cudaSuccess) {
            cudaFree(d_ctrl_i8_slab);
            d_ctrl_i8_slab = nullptr;
            for (auto& L : layers) {
                L.d_hc_attn_fn_i8 = nullptr; L.d_hc_attn_fn_sc = nullptr;
                L.d_hc_ffn_fn_i8  = nullptr; L.d_hc_ffn_fn_sc  = nullptr;
                L.d_router_i8     = nullptr; L.d_router_i8_sc  = nullptr;
            }
            return;
        }
        tot_bytes += total;
        if (tp_rank == 0u) {
            fprintf(stderr, "[ds41] INT8 decode shadows (mHC+router, %zu mats): %.1f MB\n",
                    n_mats, static_cast<double>(total) / (1024.0 * 1024.0));
        }
    }

    void free_gpu() {
        if (d_ctrl_i8_slab) {
            cudaFree(d_ctrl_i8_slab);
            d_ctrl_i8_slab = nullptr;
            for (auto& L : layers) {
                L.d_hc_attn_fn_i8 = nullptr; L.d_hc_attn_fn_sc = nullptr;
                L.d_hc_ffn_fn_i8  = nullptr; L.d_hc_ffn_fn_sc  = nullptr;
                L.d_router_i8     = nullptr; L.d_router_i8_sc  = nullptr;
            }
        }
        if (d_dense_w4) {
            cudaFree(d_dense_w4);
            d_dense_w4 = nullptr;
            for (auto& L : layers) L.w4_q_a = L.w4_q_b = L.w4_kv = L.w4_o_a = L.w4_o_b = L.w4_idx = L.w4_sh_g = L.w4_sh_u = L.w4_sh_d = {};
            for (auto& el : engram_layers) el.w4_wkv = {};
            dsp_w4_main_proj = {};
            for (auto& dl : dsp_layers) dl.w4_q_a = dl.w4_q_b = dl.w4_kv = dl.w4_o_a = dl.w4_o_b = dl.w4_sh_g = dl.w4_sh_u = dl.w4_sh_d = {};
        }
        using namespace bloodengine::spark::ds41;

        destroy_graphs();
        free_dspark_gpu();
        free_dp_enc();
        free_pf_nvfp4();
        if (d_eng_kv_ag_tmp) { cudaFree(d_eng_kv_ag_tmp); d_eng_kv_ag_tmp = nullptr; }
        strata_pool.reclaim_loaned_workspace(nullptr);
        strata_pool.close();
        strata_enabled       = false;
        strata_doorbell_enabled       = false;
        strata_nonuniform_enabled     = false;
        strata_workspace_loan_enabled = false;
        strata_has_jangt_layers       = false;
        strata_loan_active            = false;
        if (d_strata_loan_slab) { cudaFree(d_strata_loan_slab); d_strata_loan_slab = nullptr; strata_loan_slab_bytes = 0u; }
        strata_num_layers    = 0u;
        strata_e_loc         = 0u;
        strata_prefill_hist.clear();
        strata_prefill_dirty = false;
        cert_head_checked    = false;
        proxy2_head.destroy();
        if (d_aff6_blk_v)  { cudaFree(d_aff6_blk_v);  d_aff6_blk_v  = nullptr; }
        if (d_aff6_blk_id) { cudaFree(d_aff6_blk_id); d_aff6_blk_id = nullptr; }
        aff6_blk_cap = 0u;
        for (auto& swa : staged_swa128) swa.destroy();
        staged_swa128.clear();
        edit_copy_drafter.reset();
        edit_copy_enabled = false;
        if (d_roce_rf_f32)  { cudaFree(d_roce_rf_f32);  d_roce_rf_f32  = nullptr; roce_rf_f32_cap  = 0u; }
        if (d_roce_rf_bf16) { cudaFree(d_roce_rf_bf16); d_roce_rf_bf16 = nullptr; roce_rf_bf16_cap = 0u; }
        if (d_exl3_rot_x)   { cudaFree(d_exl3_rot_x);   d_exl3_rot_x   = nullptr; exl3_rot_x_cap   = 0u; }
        if (d_exl3_rot_y)   { cudaFree(d_exl3_rot_y);   d_exl3_rot_y   = nullptr; exl3_rot_y_cap   = 0u; }
        free_runtime_scratch();
        frontier_free_moe3d_scratch(moe_sc);
        moe_cap_rg = moe_cap_ru = moe_cap_act = moe_cap_ar = moe_cap_ut = moe_cap_ids = 0;
        close_engram();

        if (d_lt_mxfp8_ws)     { cudaFree(d_lt_mxfp8_ws);     d_lt_mxfp8_ws     = nullptr; lt_mxfp8_ws_bytes = 0; }
        if (h_meta_pin)        { cudaFreeHost(h_meta_pin);    h_meta_pin        = nullptr; }
        if (d_meta)            { cudaFree(d_meta);            d_meta            = nullptr; }
        if (h_graph_ids_pin)   { cudaFreeHost(h_graph_ids_pin); h_graph_ids_pin = nullptr; }
        if (d_graph_ids)       { cudaFree(d_graph_ids);       d_graph_ids       = nullptr; }
        if (h_is_img_pin)      { cudaFreeHost(h_is_img_pin);  h_is_img_pin      = nullptr; }

        if (d_final_norm_bf16) { if (!in_pack_slab(d_final_norm_bf16)) cudaFree(d_final_norm_bf16); d_final_norm_bf16 = nullptr; }
        if (d_std_inv_freq)    { cudaFree(d_std_inv_freq);    d_std_inv_freq    = nullptr; }
        if (d_yarn_inv_freq)   { cudaFree(d_yarn_inv_freq);   d_yarn_inv_freq   = nullptr; }

        auto free_mat_safe = [&](BeMatrix& m) {
            if (in_pack_slab(m.d_w)) m.d_w = nullptr;
            if (in_pack_slab(m.d_s)) m.d_s = nullptr;
            if (in_pack_slab(m.d_b)) m.d_b = nullptr;
            m.free_gpu();
        };
        auto cf_safe = [&](auto*& p) {
            if (p) { if (!in_pack_slab(p)) cudaFree(p); p = nullptr; }
        };

        for (int s = 0; s < kNumKvSources; ++s) {
            KvPool& kp = kv_pools[s];
            cf_safe(kp.d_comp_norm_bf16);
            cf_safe(kp.d_comp_wkv_sc_swz);
            cf_safe(kp.d_comp_wgate_sc_swz);
            cf_safe(kp.d_idx_wk_bf16);
            cf_safe(kp.d_idx_k_norm_bf16);
            free_mat_safe(kp.comp_wkv);
            free_mat_safe(kp.comp_wgate);
            if (kp.d_kv_bf16)     { cudaFree(kp.d_kv_bf16);     kp.d_kv_bf16     = nullptr; }
            if (kp.d_kv_fp4)      { cudaFree(kp.d_kv_fp4);      kp.d_kv_fp4      = nullptr; }
            if (kp.d_kv_int4)     { cudaFree(kp.d_kv_int4);     kp.d_kv_int4     = nullptr; }
            if (kp.d_ik_bf16)     { cudaFree(kp.d_ik_bf16);     kp.d_ik_bf16     = nullptr; }
            if (kp.d_ik_fp4)      { cudaFree(kp.d_ik_fp4);      kp.d_ik_fp4      = nullptr; }
            if (kp.d_carry_ckv)   { cudaFree(kp.d_carry_ckv);   kp.d_carry_ckv   = nullptr; }
            if (kp.d_carry_cgate) { cudaFree(kp.d_carry_cgate); kp.d_carry_cgate = nullptr; }
            if (kp.d_carry_pos)   { cudaFree(kp.d_carry_pos);   kp.d_carry_pos   = nullptr; }
            kp.cap = kp.comp_len = kp.has_carry = 0u;
        }

        for (auto& L : layers) {
            cf_safe(L.d_attn_norm_bf16);
            cf_safe(L.d_ffn_norm_bf16);
            cf_safe(L.d_hc_attn_fn_bf16);
            cf_safe(L.d_hc_attn_scale);
            cf_safe(L.d_hc_attn_base);
            cf_safe(L.d_hc_ffn_fn_bf16);
            cf_safe(L.d_hc_ffn_scale);
            cf_safe(L.d_hc_ffn_base);
            cf_safe(L.d_wq_a_sc_swz);
            cf_safe(L.d_wq_b_sc_swz);
            cf_safe(L.d_wkv_sc_swz);
            cf_safe(L.d_wo_a_sc_swz);
            cf_safe(L.d_wo_b_sc_swz);
            cf_safe(L.d_idx_wq_b_sc_swz);
            cf_safe(L.d_idx_wp_sc_swz);
            cf_safe(L.d_router_sc_swz);
            cf_safe(L.d_sh_g_sc_swz);
            cf_safe(L.d_sh_u_sc_swz);
            cf_safe(L.d_sh_d_sc_swz);
            free_mat_safe(L.wq_a); free_mat_safe(L.wq_b); free_mat_safe(L.wkv); free_mat_safe(L.wo_a); free_mat_safe(L.wo_b);
            for (auto& wg : L.wo_a_grp) free_mat_safe(wg);
            L.wo_a_grp.clear();
            cf_safe(L.d_q_norm);
            cf_safe(L.d_kv_norm);
            cf_safe(L.d_attn_sink);
            cf_safe(L.d_swa_ring);
            free_mat_safe(L.idx_wq_b);
            free_mat_safe(L.idx_weights_proj);
            free_mat_safe(L.moe_router);
            cf_safe(L.d_router_bias);
            cf_safe(L.d_router_bias_vl);
            if (L.exp_gate_w_pooled) L.exp_gate.d_w = nullptr;
            if (L.exp_up_w_pooled)   L.exp_up.d_w   = nullptr;
            if (L.exp_down_w_pooled) L.exp_down.d_w = nullptr;
            L.exp_gate.free_gpu();
            if (!L.shared_gu_alloc) L.exp_up.free_gpu();
            L.exp_up = Moe3DProj{};
            L.exp_down.free_gpu();
            L.exp_gate_w_pooled = L.exp_up_w_pooled = L.exp_down_w_pooled = false;
            L.fp4_gate.free_gpu();
            L.fp4_up.free_gpu();
            L.fp4_down.free_gpu();
            cf_safe(L.d_strata_su_gu);
            cf_safe(L.d_strata_su_dn);
            cf_safe(L.d_strata_cs_gu);
            cf_safe(L.d_strata_cs_dn);
            cf_safe(L.d_strata_ocol_g);
            cf_safe(L.d_strata_ocol_u);
            cf_safe(L.d_strata_ocol_d);
            free_mat_safe(L.shared_gate);
            free_mat_safe(L.shared_up);
            free_mat_safe(L.shared_down);
        }
        layers.clear();
        weight_pool.free_all();
        vision = bloodengine::spark::ds41_pack::BeDs41VisionWeights{};
        pack_slab.destroy();
        loaded = false;
    }

    /* ========================================================================
     * Public API: forward_rows()
     *   - M=1..8: Unified 3-Subgraph (SSD Engram: split ONLY at L1 & L14) OR
     *             Monolithic 1-Graph (VRAM Engram / No-Engram) CUDA Graphs!
     *             Graph ON and Graph OFF execute the EXACT SAME `emit_segment`
     *             via `d_meta` -> strict 0-ULP bit-identical parity!
     *   - M>=9:   Overlapped 4-worker 512B async io_uring Engram + cuBLASLt
     *             VEC32_UE8M0/BF16 + BM=64 FlashMLA + MXFP4 TC Indexer!
     * ======================================================================== */
    bool forward_rows(be_engine* e, const int32_t* d_ids, const int32_t* h_ids, uint32_t M,
                      uint32_t start_pos, const int32_t* d_start_pos, bool compute_logits)
    {
        using namespace bloodengine::spark::ds41;
        using namespace bloodengine::spark::ds41_rt;

        if (!loaded || !e || !d_ids || M == 0u) return false;
        if (M > graph_scratch_rows) {
            destroy_graphs();
            if (e->graph_ready) {
                cudaGraphExecDestroy(e->decode_exec);
                cudaGraphDestroy(e->decode_graph);
                e->graph_ready = false;
            }
            graph_scratch_rows = M;
        }
        if (!ensure_scratch(M)) return false;

        uint32_t eff_start_pos = start_pos;
        if (d_start_pos != nullptr) {
            int32_t sp = 0;
            cudaStreamSynchronize(e->stream);
            cudaMemcpy(&sp, d_start_pos, sizeof(int32_t), cudaMemcpyDeviceToHost);
            eff_start_pos = (sp >= 0) ? static_cast<uint32_t>(sp) : 0u;
        }
        if (eff_start_pos == 0u) {
            for (int s = 0; s < kNumKvSources; ++s) {
                kv_pools[s].comp_len  = 0u;
                kv_pools[s].has_carry = 0u;
            }
            engram_hist_prev3[0] = static_cast<int32_t>(engram_pad_id);
            engram_hist_prev3[1] = static_cast<int32_t>(engram_pad_id);
            engram_hist_prev3[2] = static_cast<int32_t>(engram_pad_id);
            if (dspark_loaded) {
                dsp_win_last_pos = -1;
                dsp_win_valid    = 0;
            }
        }

        const uint32_t D = hidden_size;

        /* 1. Prepare host tokens & optional image-token mask */
        const int32_t* tok_host = h_ids;
        bool any_vl_bias = false;
        for (const auto& L : layers) {
            if (L.d_router_bias_vl != nullptr) { any_vl_bias = true; break; }
        }
        if ((engram_active || any_vl_bias) && tok_host == nullptr) {
            h_tok_stage.resize(M);
            cudaStreamSynchronize(e->stream);
            cudaMemcpy(h_tok_stage.data(), d_ids, static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyDeviceToHost);
            tok_host = h_tok_stage.data();
        }
        bool any_img_tok = false;
        if (tok_host != nullptr && (engram_active || any_vl_bias)) {
            for (uint32_t m = 0u; m < M; ++m) {
                if (tok_host[m] == kEngramImgTokenId) { any_img_tok = true; break; }
            }
        }

        /* 2. Build exact step metadata (shared by BOTH Graph ON and Graph OFF for 0-ULP parity!) */
        Ds41GraphStepMeta meta{};
        meta.start_pos = static_cast<int32_t>(eff_start_pos);
        meta.m_rows    = static_cast<int32_t>(M);
        meta.any_img   = any_img_tok ? 1 : 0;
        for (int s = 0; s < kNumKvSources; ++s) {
            const KvPool& kp = kv_pools[s];
            if (kp.ratio == 2) {
                const uint32_t cs = eff_start_pos / 2u;
                const uint32_t ic = (eff_start_pos & 1u);
                uint32_t no = (ic + M) / 2u;
                if (cs >= kp.cap) no = 0u;
                else if (cs + no > kp.cap) no = kp.cap - cs;
                const uint32_t oc = ((eff_start_pos + M) & 1u);
                meta.kv_comp_start[s] = static_cast<int32_t>(cs);
                meta.kv_in_carry[s]   = static_cast<int32_t>(ic);
                meta.kv_n_out[s]      = static_cast<int32_t>(no);
                meta.kv_out_carry[s]  = static_cast<int32_t>(oc);
                meta.kv_c_len[s]      = static_cast<int32_t>(std::min<uint32_t>(kp.cap, cs + no));
            } else {
                const uint32_t cs = eff_start_pos;
                uint32_t no = M;
                if (cs >= kp.cap) no = 0u;
                else if (cs + no > kp.cap) no = kp.cap - cs;
                meta.kv_comp_start[s] = static_cast<int32_t>(cs);
                meta.kv_in_carry[s]   = 0;
                meta.kv_n_out[s]      = static_cast<int32_t>(no);
                meta.kv_out_carry[s]  = 0;
                meta.kv_c_len[s]      = static_cast<int32_t>(std::min<uint32_t>(kp.cap, cs + no));
            }
        }
        meta.l20_use_cands = (meta.kv_c_len[3] > kCandidateThreshold) ? 1 : 0;

        /* 3. Pre-allocate ALL dynamic scratch BEFORE any CUDA Graph capture! */
        const uint32_t alloc_m = (M <= 16u) ? std::max<uint32_t>(M, 16u) : M;
        if (!ensure_scratch(alloc_m)) return false;
        if (M <= 16u && (h_loc & 15u) == 0u) {
            if (!ensure_splitk_scratch(alloc_m)) return false;
        }
        if (use_int4_mla_kv) {
            if (!ensure_int4_mla_scratch(alloc_m)) return false;
        }
        if (engram_active) {
            if (!ensure_engram_scratch(alloc_m)) return false;
        }
        if (engram_active || any_vl_bias || any_img_tok) {
            if (!ensure_is_img_scratch(alloc_m)) return false;
        }
        if ((M <= 16u && max_seq_len > static_cast<uint32_t>(kCandidateThreshold)) || meta.l20_use_cands != 0) {
            if (!ensure_l20_cand_scratch(alloc_m)) return false;
        }
        /* Pre-allocate router logits + 3D MoE scratch so ZERO cudaMalloc happens during graph capture! */
        {
            const size_t need_lg = static_cast<size_t>(std::max<uint32_t>(alloc_m, e->alloc_m_rows)) * num_experts;
            if (need_lg > e->moe_grp_logits_cap) {
                destroy_graphs();
                if (e->d_moe_grp_logits) cudaFree(e->d_moe_grp_logits);
                if (cudaMalloc(&e->d_moe_grp_logits, need_lg * sizeof(float)) != cudaSuccess) return false;
                e->moe_grp_logits_cap = need_lg;
            }
            if (M <= 16u) {
                const uint32_t moe_m = std::max<uint32_t>(M, 16u);
                if (!ensure_jmoe_scratch(moe_m)) return false;
                const bool need_rg = (!layers.empty()) &&
                    (layers[0].exp_gate.kind == bloodengine::spark::moe3d::MOE3D_JANGT ||
                     layers[0].exp_gate.kind == bloodengine::spark::moe3d::MOE3D_JANGH2 ||
                     layers[0].exp_gate.kind == bloodengine::spark::moe3d::MOE3D_EXL3);
                const bool need_ru = (!layers.empty()) &&
                    (layers[0].exp_up.kind == bloodengine::spark::moe3d::MOE3D_JANGT ||
                     layers[0].exp_up.kind == bloodengine::spark::moe3d::MOE3D_JANGH2 ||
                     layers[0].exp_up.kind == bloodengine::spark::moe3d::MOE3D_EXL3);
                const bool need_ar = (!layers.empty()) &&
                    (layers[0].exp_down.kind == bloodengine::spark::moe3d::MOE3D_JANGT ||
                     layers[0].exp_down.kind == bloodengine::spark::moe3d::MOE3D_JANGH2 ||
                     layers[0].exp_down.kind == bloodengine::spark::moe3d::MOE3D_EXL3);
                const bool need_ut = (!layers.empty()) && (layers[0].exp_gate.kind != layers[0].exp_up.kind);
                const uint32_t eff_k = (!layers.empty() && layers[0].exp_gate.kind == bloodengine::spark::moe3d::MOE3D_EXL3)
                    ? layers[0].exp_gate.eff_exl3_k_pad() : D;
                const uint32_t eff_i = (!layers.empty() && layers[0].exp_gate.kind == bloodengine::spark::moe3d::MOE3D_EXL3)
                    ? layers[0].exp_gate.eff_exl3_n_pad() : moe_i_len;
                frontier_ensure_moe3d_scratch(e, moe_sc, moe_cap_rg, moe_cap_ru, moe_cap_act,
                                              moe_cap_ar, moe_cap_ut, moe_cap_ids,
                                              moe_m, top_k, eff_k, eff_i, need_rg, need_ru, need_ar, need_ut);
                bloodengine::spark::moe3d::moe3d_ensure_coop_scratch(moe_sc, moe_m, top_k, eff_k, eff_i, D);
                /* Idle prefill workspace loaning: during decode, loan idle prefill scratch to extra
                 * hot Strata expert slots; cleanly reclaimed on next prefill (M >= 17)! */
                if (strata_enabled && strata_workspace_loan_enabled && !strata_loan_active &&
                    d_jmoe_pf_x_fp8 != nullptr && jmoe_pf_m_cap >= 17u) {
                    const size_t pf_d_pad = (static_cast<size_t>(D) + 127ULL) & ~127ULL;
                    const size_t loan_b   = static_cast<size_t>(jmoe_pf_m_cap) * top_k * pf_d_pad;
                    if (strata_pool.loan_workspace_slab(d_jmoe_pf_x_fp8, loan_b, e->stream) > 0u) {
                        strata_loan_active = true;
                    }
                }
            } else {
                if (strata_enabled && strata_loan_active) {
                    strata_pool.reclaim_loaned_workspace(e->stream);
                    strata_loan_active = false;
                }
                if (!ensure_jmoe_scratch(M)) return false;
                const size_t need_mk = static_cast<size_t>(M) * top_k;
                if (need_mk > moe_cap_ids) {
                    destroy_graphs();
                    if (moe_sc.d_top_ids) cudaFree(moe_sc.d_top_ids);
                    if (moe_sc.d_top_w)   cudaFree(moe_sc.d_top_w);
                    cudaMalloc(&moe_sc.d_top_ids, need_mk * sizeof(int32_t));
                    cudaMalloc(&moe_sc.d_top_w,   need_mk * sizeof(float));
                    moe_cap_ids = need_mk;
                }
            }
        }

        /* 4. Kick Async 4-Worker 512B Engram L1 Prefetch IMMEDIATELY (overlaps behind Embed + L0!) */
        const bool ssd_engram = engram_is_ssd();
        if (engram_active && tok_host != nullptr) {
            submit_engram_prefetch_host(0, tok_host, M);
            if (engram_is_vram_resident()) {
                submit_engram_prefetch_host(1, tok_host, M);
                const size_t n_slots = static_cast<size_t>(M) * kEngramRowsPerTok;
                cudaMemcpyAsync(d_eng_rows[0], h_eng_rows_pin[0], n_slots * sizeof(int64_t), cudaMemcpyHostToDevice, e->stream);
                cudaMemcpyAsync(d_eng_rows[1], h_eng_rows_pin[1], n_slots * sizeof(int64_t), cudaMemcpyHostToDevice, e->stream);
            }
        }

        /* 5. Stage per-step dynamic metadata & IDs to fixed device addresses (for M<=8 Graph & Eager!) */
        if (strata_enabled && M == 1u && strata_prefill_dirty) {
            (void)strata_pool.warm_from_prefill(strata_prefill_hist, e->stream);
            std::fill(strata_prefill_hist.begin(), strata_prefill_hist.end(), 0u);
            strata_prefill_dirty = false;
        }
        const bool     strata_graph_ok = (!strata_enabled) ||
                                         (strata_doorbell_enabled && strata_pool.doorbell_enabled() &&
                                          !strata_prefill_dirty && !strata_has_jangt_layers &&
                                          (M * top_k) <= bloodengine::spark::strata_gpu::kStrataDoorbellMaxReqs);
        const bool     use_meta_path = (M <= 16u);
        const bool     want_graph    = use_meta_path && use_ds41_graphs && strata_graph_ok &&
                                       (e->opts.use_cuda_graph != 0) &&
                                       (!e->prof_enabled || graph_in_prof);
        const uint32_t num_segs      = ssd_engram ? 3u : 1u;

        const Ds41GraphStepMeta* d_meta_eff   = nullptr;
        const int32_t*           d_ids_eff    = d_ids;
        const uint8_t*           d_is_img_eff = nullptr;

        if (use_meta_path) {
            *h_meta_pin = meta;
            cudaMemcpyAsync(d_meta, h_meta_pin, sizeof(Ds41GraphStepMeta), cudaMemcpyHostToDevice, e->stream);
            d_meta_eff = d_meta;
            if (tok_host != nullptr) {
                memcpy(h_graph_ids_pin, tok_host, static_cast<size_t>(M) * sizeof(int32_t));
                cudaMemcpyAsync(d_graph_ids, h_graph_ids_pin, static_cast<size_t>(M) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, e->stream);
            } else {
                cudaMemcpyAsync(d_graph_ids, d_ids, static_cast<size_t>(M) * sizeof(int32_t),
                                cudaMemcpyDeviceToDevice, e->stream);
            }
            d_ids_eff = d_graph_ids;
            if (d_is_img != nullptr) {
                if (any_img_tok && tok_host != nullptr) {
                    for (uint32_t m = 0u; m < M; ++m) h_is_img_pin[m] = (tok_host[m] == kEngramImgTokenId) ? 1u : 0u;
                    cudaMemcpyAsync(d_is_img, h_is_img_pin, M * sizeof(uint8_t), cudaMemcpyHostToDevice, e->stream);
                } else if (any_vl_bias) {
                    memset(h_is_img_pin, 0, M * sizeof(uint8_t));
                    cudaMemcpyAsync(d_is_img, h_is_img_pin, M * sizeof(uint8_t), cudaMemcpyHostToDevice, e->stream);
                }
                d_is_img_eff = d_is_img;
            }
        } else if (any_img_tok && tok_host != nullptr) {
            h_is_img_stage.resize(M);
            for (uint32_t m = 0u; m < M; ++m) h_is_img_stage[m] = (tok_host[m] == kEngramImgTokenId) ? 1u : 0u;
            cudaMemcpyAsync(d_is_img, h_is_img_stage.data(), M * sizeof(uint8_t), cudaMemcpyHostToDevice, e->stream);
            d_is_img_eff = d_is_img;
        }

        /* 6. Execute 3-Subgraph (SSD Engram) OR Monolithic 1-Graph (VRAM/No-Engram) — Graph ON or Eager! */
        auto run_host_gap = [&](uint32_t after_seg) -> bool {
            if (!ssd_engram) return true;
            if (after_seg == 0u) {
                if (!finish_engram_prefetch_h2d(e, 0, M)) return false;
                /* Kick L14 async NVMe prefetch immediately — hidden behind ALL 13 layers L1..L13 (~0 ms wait)! */
                submit_engram_prefetch_host(1, tok_host, M);
            } else if (after_seg == 1u) {
                if (!finish_engram_prefetch_h2d(e, 1, M)) return false;
            }
            return true;
        };

        bool ran_graph = false;
        graph_replayed = false;
        if (want_graph) {
            const uint32_t lg_key = !compute_logits ? 0u
                : (e->need_all_logits ? 3u : ((proxy2_head.ready() || e->cert_head_ready) ? 2u : 1u));
            const Ds41GraphKey gkey{M, lg_key, num_segs, index_graph_key(M, meta)};
            auto it = graphs.find(gkey);
            if (it != graphs.end() && it->second.num_segs == num_segs) {
                /* Fast Replay Path! */
                Ds41GraphBundle& gb = it->second;
                for (uint32_t si = 0u; si < num_segs; ++si) {
                    if (cudaGraphLaunch(gb.execs[si], e->stream) != cudaSuccess) return false;
                    e->cur_launches++;
                    if (si + 1u < num_segs) {
                        if (!run_host_gap(si)) return false;
                    }
                }
                graph_replayed = true;
                ran_graph = true;
            } else if (M != 1u && M != 6u && (++graph_seen_cnt[gkey] < 2u)) {
                /* 1st hit of a rare verify width: run eagerly so 1-shot widths never waste ~45ms capturing! */
                ran_graph = false;
            } else {
                /* Capture + Immediate Single Replay per Segment (zero duplicate KV writes!) */
                Ds41GraphBundle gb{};
                gb.num_segs = num_segs;
                bool cap_ok = true;
                for (uint32_t si = 0u; si < num_segs; ++si) {
                    if (cudaStreamBeginCapture(e->stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
                        cap_ok = false;
                        break;
                    }
                    const bool emit_ok = emit_segment(
                        e, si, num_segs, d_ids_eff, M, eff_start_pos,
                        d_meta_eff, meta, d_is_img_eff, any_img_tok, compute_logits);
                    cudaGraph_t g = nullptr;
                    const cudaError_t end_st = cudaStreamEndCapture(e->stream, &g);
                    if (!emit_ok || end_st != cudaSuccess || g == nullptr) {
                        if (g) cudaGraphDestroy(g);
                        cap_ok = false;
                        break;
                    }
                    const cudaError_t inst_st = cudaGraphInstantiate(&gb.execs[si], g, nullptr, nullptr, 0);
                    cudaGraphDestroy(g);
                    if (inst_st != cudaSuccess || gb.execs[si] == nullptr) {
                        cap_ok = false;
                        break;
                    }
                    if (cudaGraphLaunch(gb.execs[si], e->stream) != cudaSuccess) {
                        cap_ok = false;
                        break;
                    }
                    if (si + 1u < num_segs) {
                        if (!run_host_gap(si)) { cap_ok = false; break; }
                    }
                }
                if (cap_ok) {
                    graphs[gkey] = gb;
                    ran_graph = true;
                } else {
                    for (uint32_t s = 0u; s < 3u; ++s) {
                        if (gb.execs[s]) { cudaGraphExecDestroy(gb.execs[s]); gb.execs[s] = nullptr; }
                    }
                    /* If capture failed partway after executing earlier segments, abort cleanly */
                    return false;
                }
            }
        }

        if (!ran_graph) {
            for (uint32_t si = 0u; si < num_segs; ++si) {
                if (!emit_segment(e, si, num_segs, d_ids_eff, M, eff_start_pos,
                                  d_meta_eff, meta, d_is_img_eff, any_img_tok, compute_logits)) {
                    return false;
                }
                if (si + 1u < num_segs) {
                    if (!run_host_gap(si)) return false;
                }
            }
        }

        /* 7. Commit host KV pool lengths/carry & 3-token Engram rolling history */
        for (int s = 0; s < kNumKvSources; ++s) {
            kv_pools[s].comp_len  = static_cast<uint32_t>(meta.kv_c_len[s]);
            kv_pools[s].has_carry = static_cast<uint32_t>(meta.kv_out_carry[s]);
        }
        if (engram_active && tok_host != nullptr) {
            if (M >= 3u) {
                engram_hist_prev3[0] = tok_host[M - 3u];
                engram_hist_prev3[1] = tok_host[M - 2u];
                engram_hist_prev3[2] = tok_host[M - 1u];
            } else if (M == 2u) {
                engram_hist_prev3[0] = engram_hist_prev3[2];
                engram_hist_prev3[1] = tok_host[0];
                engram_hist_prev3[2] = tok_host[1];
            } else {
                engram_hist_prev3[0] = engram_hist_prev3[1];
                engram_hist_prev3[1] = engram_hist_prev3[2];
                engram_hist_prev3[2] = tok_host[0];
            }
        }

        e->prof_mark(be_engine::PB_NONE);
        return true;
    }

    /* ========================================================================
     * Native 3-Layer DSpark SpecDec Loader, Tap Commit, CUDA-Graphed Propose,
     * <0.1 ms Zero-Replay Target Rollback & 0-ULP Greedy Verify
     * ======================================================================== */

    void dsp_reset_adaptive() noexcept {
        static constexpr float kSeedQ[16] = {
            1.0f, 0.82f, 0.74f, 0.67f, 0.60f, 0.52f, 0.45f, 0.39f,
            0.34f, 0.30f, 0.26f, 0.23f, 0.20f, 0.18f, 0.16f, 0.14f
        };
        for (int i = 0; i < 16; ++i) dsp_q_ema[i] = kSeedQ[i];
        dsp_conf_bias = 0.0f;
        dsp_last_k    = 0u;
        for (int i = 0; i < 16; ++i) dsp_last_confs[i] = 0.5f;
        /* Rank-deterministic per-tp_ws hardware timing constants (prevents wall-clock divergence on TP>1!). */
        if (tp_ws >= 4u) {
            dsp_draft_ms_ema = 2.6f;
            dsp_ver_base_ms  = 15.5f;
            dsp_ver_slope_ms = 2.2f;
        } else if (tp_ws == 2u) {
            dsp_draft_ms_ema = 3.5f;
            dsp_ver_base_ms  = 26.0f;
            dsp_ver_slope_ms = 4.5f;
        } else {
            dsp_draft_ms_ema = 4.5f;
            dsp_ver_base_ms  = 46.5f;
            dsp_ver_slope_ms = 9.0f;
        }
        dsp_cur_k        = dsp_block_size;
        dsp_zero_steps   = 0u;
    }

    void free_dspark_gpu() {
        for (auto& kv : dsp_graphs) {
            if (kv.second != nullptr) {
                cudaGraphExecDestroy(kv.second);
                kv.second = nullptr;
            }
        }
        dsp_graphs.clear();

        auto cf = [&](auto*& p) { if (p) { if (!in_pack_slab(p)) cudaFree(p); p = nullptr; } };
        auto ch = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
        auto fm = [&](BeMatrix& m) {
            if (in_pack_slab(m.d_w)) m.d_w = nullptr;
            if (in_pack_slab(m.d_s)) m.d_s = nullptr;
            if (in_pack_slab(m.d_b)) m.d_b = nullptr;
            m.free_gpu();
        };

        fm(dsp_main_proj);
        dsp_w4_main_proj = {};
        cf(d_dsp_main_norm_bf16);
        cf(d_dsp_final_norm_bf16);
        cf(d_dsp_mh_embed);
        cf(d_dsp_mh_head);
        cf(d_dsp_mh_l2);
        cf(d_dsp_conf_proj);

        for (auto& dl : dsp_layers) {
            cf(dl.d_attn_norm_bf16);
            cf(dl.d_ffn_norm_bf16);
            cf(dl.d_hc_attn_fn_bf16);
            cf(dl.d_hc_attn_scale);
            cf(dl.d_hc_attn_base);
            cf(dl.d_hc_ffn_fn_bf16);
            cf(dl.d_hc_ffn_scale);
            cf(dl.d_hc_ffn_base);
            fm(dl.wq_a);
            fm(dl.wq_b);
            fm(dl.wkv);
            fm(dl.wo_a);
            fm(dl.wo_b);
            for (auto& wg : dl.wo_a_grp) fm(wg);
            dl.wo_a_grp.clear();
            cf(dl.d_q_norm);
            cf(dl.d_kv_norm);
            cf(dl.d_kv_norm_bf16);
            cf(dl.d_attn_sink);
            fm(dl.moe_router);
            cf(dl.d_router_bias);
            cf(dl.d_router_bias_vl);
            dl.exp_gate.free_gpu();
            if (!dl.shared_gu_alloc) dl.exp_up.free_gpu();
            dl.exp_up = Moe3DProj{};
            dl.exp_down.free_gpu();
            dl.fp4_gate.free_gpu();
            dl.fp4_up.free_gpu();
            dl.fp4_down.free_gpu();
            fm(dl.shared_gate);
            fm(dl.shared_up);
            fm(dl.shared_down);
        }
        dsp_layers.clear();

        cf(d_dsp_taps);
        cf(d_dsp_taps_lin);
        cf(d_dsp_main_x);
        cf(d_dsp_kv_seed);
        cf(d_dsp_win);
        cf(d_dsp_l0_h4);
        cf(d_dsp_l0_q);
        cf(d_dsp_l0_kv);
        cf(d_dsp_ids);
        cf(d_dsp_prev_tok);
        cf(d_dsp_out_ids);
        cf(d_dsp_out_confs);
        cf(d_dsp_mk_part_val);
        cf(d_dsp_mk_part_id);
        cf(d_dsp_meta);
        cf(d_dsp_step_meta);
        ch(h_dsp_meta_pin);
        ch(h_dsp_step_meta_pin);
        ch(h_dsp_ids_pin);
        ch(h_dsp_out_ids_pin);
        ch(h_dsp_out_confs_pin);

        cf(d_swa_snap);
        for (int s = 0; s < 3; ++s) {
            cf(d_verify_ckv_save[s]);
            cf(d_verify_cgate_save[s]);
        }

        dspark_loaded    = false;
        dsp_has_markov   = false;
        dsp_has_conf     = false;
        dsp_win_last_pos = -1;
        dsp_win_valid    = 0;
    }

    void try_load_dspark(
        be_engine* e, const TensorStore& ts, const JVal* cfg, const JVal& root_cfg,
        const std::string& mpath, uint64_t& tot_bytes, uint64_t& kv_tot)
    {
        using namespace bloodengine::spark::ds41;
        using namespace bloodengine::spark::ds41_rt;

        free_dspark_gpu();
        if (!e || !cfg) return;
        const char* no_dsp = std::getenv("BE_NO_DSPARK");
        if (no_dsp && std::atoi(no_dsp) != 0) return;

        /* 1. Auto-discover external dspark.safetensors / --draft-dir OR inline mtp.* in main TensorStore */
        TensorStore ext_ts;
        ext_ts.use_dio = (e->opts.use_direct_io != 0u);
        const TensorStore* dts_ptr = nullptr;
        std::string src_label;

        auto try_open_path = [&](const std::string& p) -> bool {
            if (p.empty()) return false;
            const std::string clean = trim_trailing_slash(p);
            if (is_regular_file(clean)) {
                const size_t sl = clean.rfind('/');
                const std::string dir = (sl == std::string::npos) ? "." : clean.substr(0u, sl == 0u ? 1u : sl);
                const std::string fn  = (sl == std::string::npos) ? clean : clean.substr(sl + 1u);
                if (ext_ts.index_safetensors_files(dir, {fn}, nullptr)) {
                    dts_ptr   = &ext_ts;
                    src_label = clean;
                    return true;
                }
                return false;
            }
            if (is_directory(clean)) {
                const std::string f1 = clean + "/dspark.safetensors";
                if (is_regular_file(f1) && ext_ts.index_safetensors_files(clean, {"dspark.safetensors"}, nullptr)) {
                    dts_ptr   = &ext_ts;
                    src_label = f1;
                    return true;
                }
                if (ext_ts.index_safetensors_dir(clean)) {
                    dts_ptr   = &ext_ts;
                    src_label = clean;
                    return true;
                }
            }
            return false;
        };

        const std::string m_clean = trim_trailing_slash(mpath);
        bool found = false;
        if (e->opts.draft_path && e->opts.draft_path[0]) found = try_open_path(e->opts.draft_path);
        if (!found) found = try_open_path(m_clean + "/dspark/dspark.safetensors");
        if (!found) found = try_open_path(m_clean + "/dspark");
        if (!found) found = try_open_path(m_clean + "/dspark.safetensors");
        if (!found && (has_any_matrix(ts, "mtp.0.main_proj") || has_any_matrix(ts, "dspark.mtp.0.main_proj"))) {
            dts_ptr   = &ts;
            src_label = m_clean + " (inline)";
            found     = true;
        }
        if (!found || dts_ptr == nullptr) return;
        const TensorStore& dts = *dts_ptr;

        /* 2. Detect prefix ("", "dspark.", "model.") */
        std::string dpfx = "";
        if (has_any_matrix(dts, "mtp.0.main_proj"))             dpfx = "";
        else if (has_any_matrix(dts, "dspark.mtp.0.main_proj")) dpfx = "dspark.";
        else if (has_any_matrix(dts, "model.mtp.0.main_proj"))  dpfx = "model.";
        else return;

        /* 3. Read DSpark geometry from config (exact DS4.1-1214 defaults) */
        auto cfg_i64 = [&](const char* k, int64_t def) -> int64_t {
            if (cfg->get(k)) return cfg->get_i64(k, def);
            if (root_cfg.get(k)) return root_cfg.get_i64(k, def);
            return def;
        };
        dsp_num_layers  = static_cast<uint32_t>(cfg_i64("num_nextn_predict_layers", kDsparkLayers));
        if (dsp_num_layers == 0u || dsp_num_layers > static_cast<uint32_t>(kDsparkLayers)) dsp_num_layers = kDsparkLayers;
        dsp_block_size  = static_cast<uint32_t>(cfg_i64("dspark_block_size", kDsparkBlockSize));
        if (dsp_block_size < 2u || dsp_block_size > kDsparkMaxBlk) dsp_block_size = kDsparkBlockSize;
        dsp_noise_tok   = static_cast<int32_t>(cfg_i64("dspark_noise_token_id", kDsparkNoiseTokenId));
        dsp_markov_rank = static_cast<uint32_t>(cfg_i64("dspark_markov_rank", kDsparkMarkovRank));
        dsp_num_experts = static_cast<uint32_t>(cfg_i64("dspark_n_routed_experts", kDsparkExperts));
        dsp_top_k       = static_cast<uint32_t>(cfg_i64("dspark_num_experts_per_tok", kDsparkTopK));

        dsp_tap_layers[0] = (num_layers >= 3u) ? (num_layers - 3u) : 0u;
        dsp_tap_layers[1] = (num_layers >= 2u) ? (num_layers - 2u) : 0u;
        dsp_tap_layers[2] = (num_layers >= 1u) ? (num_layers - 1u) : 0u;
        const JVal* tids = cfg->get("dspark_target_layer_ids");
        if (!tids) tids = root_cfg.get("dspark_target_layer_ids");
        if (tids && tids->kind == JVal::JArr && tids->arr.size() == 3u) {
            for (int i = 0; i < 3; ++i) {
                const int64_t lid = static_cast<int64_t>(tids->arr[i].num);
                if (lid >= 0 && lid < static_cast<int64_t>(num_layers)) {
                    dsp_tap_layers[i] = static_cast<uint32_t>(lid);
                }
            }
        }

        /* 4. Integrity check (reject zero-holed DSpark checkpoints cleanly) */
        if (!ds41_check_dspark_clean(dts, dpfx, dsp_num_layers, src_label)) return;

        /* 5. Compute TP=1/2/3/4 safe head/group/MoE/vocab slices */
        ds41_compute_group_slice(o_groups, tp_rank, tp_ws, dsp_g_start, dsp_g_loc);
        const uint32_t heads_per_g = num_heads / o_groups;
        dsp_h_start = dsp_g_start * heads_per_g;
        dsp_h_loc   = dsp_g_loc   * heads_per_g;
        if (dsp_g_loc == 0u || dsp_h_loc == 0u) return;

        if (ep_mode && tp_ws > 1u) {
            uint32_t e_cnt = 0u;
            ds41_compute_group_slice(dsp_num_experts, tp_rank, tp_ws, dsp_ep_start, e_cnt);
            dsp_ep_end      = dsp_ep_start + e_cnt;
            dsp_moe_i_start = 0u;
            dsp_moe_i_len   = moe_inter;
        } else {
            dsp_ep_start = 0u;
            dsp_ep_end   = dsp_num_experts;
            if (!compute_inter_slice(moe_inter, tp_rank, tp_ws, dsp_moe_i_start, dsp_moe_i_len)) {
                return;
            }
        }
        const BeMatrix& head_ref = e->tie_embeddings ? e->embed_tokens : e->lm_head;
        dsp_vocab_loc = head_ref.N;

        /* 6. Load DSpark weights */
        uint64_t dsp_bytes = 0ULL;
        uint64_t dsp_kv_b  = 0ULL;
        const uint32_t wmode = e->opts.weight_mode;

        if (!load_matrix_any(dts, {dpfx + "mtp.0.main_proj"}, hidden_size, 3u * hidden_size,
                             0u, 0u, 1u, wmode, dsp_main_proj, dsp_bytes, true) ||
            !load_vec_bf16_any(dts, {dpfx + "mtp.0.main_norm.weight"}, &d_dsp_main_norm_bf16, &dsp_bytes)) {
            if (tp_rank == 0u) fprintf(stderr, "[ds41] DSpark missing mtp.0.main_proj/main_norm in %s\n", src_label.c_str());
            free_dspark_gpu();
            return;
        }
        precompute_affine_sw(e, dsp_main_proj);

        dsp_layers.resize(dsp_num_layers);
        int n_fast_jmoe = 0;

        auto gpu_bytes_equal = [](const void* a, const void* b, size_t nbytes) -> bool {
            if (a == b) return true;
            if (!a || !b || nbytes == 0u) return false;
            std::vector<uint8_t> ha(nbytes), hb(nbytes);
            if (cudaMemcpy(ha.data(), a, nbytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(hb.data(), b, nbytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
                return false;
            }
            return memcmp(ha.data(), hb.data(), nbytes) == 0;
        };

        for (uint32_t m = 0u; m < dsp_num_layers; ++m) {
            DsparkLayer& dl = dsp_layers[m];
            const std::string lp = dpfx + "mtp." + std::to_string(m);
            const std::string ap = lp + ".attn";
            const std::string mp = lp + ".ffn";

            /* 6a. Norms & mHC (convert hc_*_fn to BF16 matching target layers) */
            float* d_hc_a_tmp = nullptr;
            float* d_hc_f_tmp = nullptr;
            uint64_t hc_tmp_b = 0ULL;
            if (!load_vec_bf16_any(dts, {lp + ".attn_norm.weight"}, &dl.d_attn_norm_bf16, &dsp_bytes) ||
                !load_vec_bf16_any(dts, {lp + ".ffn_norm.weight"},  &dl.d_ffn_norm_bf16,  &dsp_bytes) ||
                !load_vec_f32_any(dts, {lp + ".hc_attn_fn", lp + ".hc_attn_fn.weight"}, &d_hc_a_tmp, nullptr, &hc_tmp_b) ||
                !load_vec_f32_any(dts, {lp + ".hc_attn_scale", lp + ".hc_attn_scale.weight"}, &dl.d_hc_attn_scale, nullptr, &dsp_bytes) ||
                !load_vec_f32_any(dts, {lp + ".hc_attn_base",  lp + ".hc_attn_base.weight"},  &dl.d_hc_attn_base,  nullptr, &dsp_bytes) ||
                !load_vec_f32_any(dts, {lp + ".hc_ffn_fn",  lp + ".hc_ffn_fn.weight"},  &d_hc_f_tmp, nullptr, &hc_tmp_b) ||
                !load_vec_f32_any(dts, {lp + ".hc_ffn_scale",  lp + ".hc_ffn_scale.weight"},  &dl.d_hc_ffn_scale,  nullptr, &dsp_bytes) ||
                !load_vec_f32_any(dts, {lp + ".hc_ffn_base",   lp + ".hc_ffn_base.weight"},   &dl.d_hc_ffn_base,   nullptr, &dsp_bytes)) {
                if (d_hc_a_tmp) cudaFree(d_hc_a_tmp);
                if (d_hc_f_tmp) cudaFree(d_hc_f_tmp);
                if (tp_rank == 0u) fprintf(stderr, "[ds41] DSpark missing norms/mHC on %s\n", lp.c_str());
                free_dspark_gpu();
                return;
            }
            {
                const size_t hc_elems = static_cast<size_t>(kHcFnRows) * kHcMult * hidden_size;
                const size_t hc_bf_b  = hc_elems * sizeof(__nv_bfloat16);
                if (cudaMalloc(&dl.d_hc_attn_fn_bf16, hc_bf_b) != cudaSuccess ||
                    cudaMalloc(&dl.d_hc_ffn_fn_bf16,  hc_bf_b) != cudaSuccess) {
                    cudaFree(d_hc_a_tmp);
                    cudaFree(d_hc_f_tmp);
                    free_dspark_gpu();
                    return;
                }
                const unsigned g_hc = static_cast<unsigned>((hc_elems + 255ULL) / 256ULL);
                k_eng_f32_to_bf16<<<g_hc, 256, 0, e->stream>>>(d_hc_a_tmp, dl.d_hc_attn_fn_bf16, hc_elems);
                k_eng_f32_to_bf16<<<g_hc, 256, 0, e->stream>>>(d_hc_f_tmp, dl.d_hc_ffn_fn_bf16,  hc_elems);
                cudaStreamSynchronize(e->stream);
                cudaFree(d_hc_a_tmp);
                cudaFree(d_hc_f_tmp);
                dsp_bytes += 2ULL * hc_bf_b;
            }

            /* 6b. Single-Latent MLA Attention (TP=1/2/3/4 safe explicit row/col slices!) */
            if (!load_matrix_any(dts, {ap + ".wq_a"}, q_lora, hidden_size, 0u, 0u, 1u, wmode, dl.wq_a, dsp_bytes) ||
                !load_vec_f32_any(dts, {ap + ".q_norm.weight"}, &dl.d_q_norm, nullptr, &dsp_bytes) ||
                !load_matrix_any(dts, {ap + ".wq_b"}, dsp_h_loc * head_dim, q_lora, 0u, 0u, 1u, wmode,
                                 dl.wq_b, dsp_bytes, true, dsp_h_start * head_dim) ||
                !load_matrix_any(dts, {ap + ".wkv"}, head_dim, hidden_size, 0u, 0u, 1u, wmode, dl.wkv, dsp_bytes) ||
                !load_vec_f32_any(dts, {ap + ".kv_norm.weight"}, &dl.d_kv_norm, nullptr, &dsp_bytes) ||
                !load_vec_bf16_any(dts, {ap + ".kv_norm.weight"}, &dl.d_kv_norm_bf16, &dsp_bytes)) {
                if (tp_rank == 0u) fprintf(stderr, "[ds41] DSpark missing MLA Q/KV weights on %s\n", ap.c_str());
                free_dspark_gpu();
                return;
            }
            precompute_affine_sw(e, dl.wq_a);
            precompute_affine_sw(e, dl.wq_b);
            precompute_affine_sw(e, dl.wkv);

            if (!load_vec_f32_any(dts, {ap + ".attn_sink", ap + ".attn_sink.weight"},
                                  &dl.d_attn_sink, nullptr, &dsp_bytes, dsp_h_start, dsp_h_loc)) {
                std::vector<float> no_sink(dsp_h_loc, -1.0e20f);
                if (cudaMalloc(&dl.d_attn_sink, static_cast<size_t>(dsp_h_loc) * sizeof(float)) != cudaSuccess) {
                    free_dspark_gpu();
                    return;
                }
                cudaMemcpy(dl.d_attn_sink, no_sink.data(), static_cast<size_t>(dsp_h_loc) * sizeof(float), cudaMemcpyHostToDevice);
                dsp_bytes += static_cast<size_t>(dsp_h_loc) * sizeof(float);
            }

            const std::string wo_a_name = find_matrix_name(dts, {ap + ".wo_a"});
            if (wo_a_name.empty()) { free_dspark_gpu(); return; }
            uint64_t wo_a_b = 0ULL;
            if (!load_matrix(dts, wo_a_name, dsp_g_loc * o_lora, o_group_in, 0u, 0u, 1u, wmode,
                             dl.wo_a, wo_a_b, true, dsp_g_start * o_lora)) {
                free_dspark_gpu();
                return;
            }
            if (dl.wo_a.kind == MAT_BF16 || dl.wo_a.kind == MAT_MXFP8) {
                dsp_bytes += wo_a_b;
            } else {
                dl.wo_a.free_gpu();
                dl.wo_a_grp.resize(dsp_g_loc);
                for (uint32_t g = 0u; g < dsp_g_loc; ++g) {
                    const uint32_t r0 = (dsp_g_start + g) * o_lora;
                    if (!load_matrix(dts, wo_a_name, o_lora, o_group_in, 0u, 0u, 1u, wmode,
                                     dl.wo_a_grp[g], dsp_bytes, true, r0)) {
                        free_dspark_gpu();
                        return;
                    }
                    precompute_affine_sw(e, dl.wo_a_grp[g]);
                }
            }
            if (!load_matrix_any(dts, {ap + ".wo_b"}, hidden_size, o_groups * o_lora, 0u, 0u, 1u, wmode,
                                 dl.wo_b, dsp_bytes, /*allow_bias=*/(tp_rank == 0u), 0u,
                                 dsp_g_start * o_lora, dsp_g_loc * o_lora)) {
                free_dspark_gpu();
                return;
            }
            precompute_affine_sw(e, dl.wo_b);

            /* 6c. 128E Top-3 MoE + Shared Experts */
            if (!load_matrix_any(dts, {mp + ".gate", mp + ".router"}, dsp_num_experts, hidden_size,
                                 0u, 0u, 1u, BE_WEIGHT_NATIVE, dl.moe_router, dsp_bytes, /*allow_bias=*/false)) {
                if (tp_rank == 0u) fprintf(stderr, "[ds41] DSpark missing MoE router on %s\n", mp.c_str());
                free_dspark_gpu();
                return;
            }
            load_vec_f32_any(dts, {mp + ".gate.bias", mp + ".gate.e_score_correction_bias"}, &dl.d_router_bias, nullptr, &dsp_bytes);
            load_vec_f32_any(dts, {mp + ".gate.bias_vl", mp + ".gate.vl_bias"}, &dl.d_router_bias_vl, nullptr, &dsp_bytes);

            const uint32_t e_cnt = dsp_ep_end - dsp_ep_start;
            bool ok_moe = false;
            auto try_dsp_triple = [&](const std::string& gp, const std::string& up, const std::string& dp) -> bool {
                if (!load_moe3d_stacked_proj(dts, gp, dsp_ep_start, e_cnt, moe_inter, dsp_moe_i_start, dsp_moe_i_len,
                                             hidden_size, 0u, hidden_size, dl.exp_gate, dsp_bytes)) return false;
                if (!load_moe3d_stacked_proj(dts, up, dsp_ep_start, e_cnt, moe_inter, dsp_moe_i_start, dsp_moe_i_len,
                                             hidden_size, 0u, hidden_size, dl.exp_up, dsp_bytes)) {
                    dl.exp_gate.free_gpu();
                    return false;
                }
                if (!load_moe3d_stacked_proj(dts, dp, dsp_ep_start, e_cnt, hidden_size, 0u, hidden_size,
                                             moe_inter, dsp_moe_i_start, dsp_moe_i_len, dl.exp_down, dsp_bytes)) {
                    dl.exp_gate.free_gpu(); dl.exp_up.free_gpu();
                    return false;
                }
                return true;
            };
            ok_moe = try_dsp_triple(mp + ".experts.gate_proj", mp + ".experts.up_proj", mp + ".experts.down_proj");
            if (!ok_moe) ok_moe = try_dsp_triple(mp + ".experts.w1", mp + ".experts.w3", mp + ".experts.w2");
            if (!ok_moe) {
                if (tp_rank == 0u) fprintf(stderr, "[ds41] DSpark failed to load 128E experts on %s\n", mp.c_str());
                free_dspark_gpu();
                return;
            }

            /* Check eligibility for Phase 2 BF16-native JANGT/JANGH2 megakernels */
            {
                const auto& gp = dl.exp_gate;
                const auto& up = dl.exp_up;
                const auto& dp = dl.exp_down;
                const bool shape_ok =
                    (gp.kind == bloodengine::spark::moe3d::MOE3D_JANGT) &&
                    (up.kind == bloodengine::spark::moe3d::MOE3D_JANGT) &&
                    (gp.jp.b2 == up.jp.b2) && (gp.jp.b2 >= 2u && gp.jp.b2 <= 6u) &&
                    (gp.N == up.N && gp.K == up.K && gp.E == up.E && gp.O == up.O) &&
                    (gp.row_offset == 0u && up.row_offset == 0u && dp.row_offset == 0u) &&
                    (gp.eff_stride_n() == gp.N && up.eff_stride_n() == up.N && dp.eff_stride_n() == dp.N) &&
                    ((gp.K & 127u) == 0u && gp.K <= static_cast<uint32_t>(kHiddenSize)) &&
                    ((dp.K & 127u) == 0u && dp.K <= static_cast<uint32_t>(kMoeInterSize)) &&
                    ((dp.N & 7u) == 0u) && (gp.O <= 16u && dp.O <= 16u) &&
                    ((dp.kind == bloodengine::spark::moe3d::MOE3D_JANGT && dp.jp.b2 >= 2u && dp.jp.b2 <= 6u) ||
                     (dp.kind == bloodengine::spark::moe3d::MOE3D_JANGH2 && dp.bits >= 2u && dp.bits <= 4u));
                if (shape_ok &&
                    gpu_bytes_equal(gp.d_su, up.d_su, static_cast<size_t>(gp.K) * sizeof(float)) &&
                    gpu_bytes_equal(gp.d_cs, up.d_cs, static_cast<size_t>(gp.E) * gp.K * sizeof(float)) &&
                    gpu_bytes_equal(gp.d_ocol, up.d_ocol, static_cast<size_t>(gp.E) * gp.O * sizeof(int32_t))) {
                    dl.fast_janght_moe = true;
                    const size_t gu_oc_n = static_cast<size_t>(gp.E) * gp.O;
                    const size_t dn_oc_n = static_cast<size_t>(dp.E) * dp.O;
                    dl.gu_has_active_outliers = (gp.O > 0u && gp.d_ocol != nullptr && gp.d_b != nullptr) &&
                        (ds41_ocol_has_active(gp.d_ocol, gu_oc_n, e->stream) ||
                         ds41_ocol_has_active(up.d_ocol, gu_oc_n, e->stream));
                    dl.dn_has_active_outliers = (dp.kind == bloodengine::spark::moe3d::MOE3D_JANGT) &&
                        (dp.O > 0u && dp.d_ocol != nullptr && dp.d_b != nullptr) &&
                        ds41_ocol_has_active(dp.d_ocol, dn_oc_n, e->stream);
                    ++n_fast_jmoe;
                }
            }

            /* Shared Experts */
            const std::string sh_g = find_matrix_name(dts, {mp + ".shared_experts.w1", mp + ".shared_experts.gate_proj"});
            const std::string sh_u = find_matrix_name(dts, {mp + ".shared_experts.w3", mp + ".shared_experts.up_proj"});
            const std::string sh_d = find_matrix_name(dts, {mp + ".shared_experts.w2", mp + ".shared_experts.down_proj"});
            if (!sh_g.empty() && !sh_u.empty() && !sh_d.empty()) {
                const uint32_t sh_full_i = probe_mat_rows(dts, sh_g, moe_inter);
                uint32_t sh_s = 0u, sh_l = 0u;
                if (!compute_inter_slice(sh_full_i, tp_rank, tp_ws, sh_s, sh_l) ||
                    !load_matrix(dts, sh_g, sh_l, hidden_size, 0u, 0u, 1u, wmode, dl.shared_gate, dsp_bytes, true, sh_s) ||
                    !load_matrix(dts, sh_u, sh_l, hidden_size, 0u, 0u, 1u, wmode, dl.shared_up,   dsp_bytes, true, sh_s) ||
                    !load_matrix(dts, sh_d, hidden_size, sh_full_i, 0u, 0u, 1u, wmode, dl.shared_down, dsp_bytes,
                                 /*allow_bias=*/(tp_rank == 0u), 0u, {}, sh_s, sh_l)) {
                    free_dspark_gpu();
                    return;
                }
                precompute_affine_sw(e, dl.shared_gate);
                precompute_affine_sw(e, dl.shared_up);
                precompute_affine_sw(e, dl.shared_down);
                dl.has_shared_expert = true;
                dl.sh_i_len          = sh_l;
                if (sh_l > max_sh_i_len) max_sh_i_len = sh_l;
            }
        }

        /* 6d. Final Norm, Markov-256 Head, & ConfidenceHead on last MTP stage */
        const std::string last_lp = dpfx + "mtp." + std::to_string(dsp_num_layers - 1u);
        if (!load_vec_bf16_any(dts, {last_lp + ".norm.weight", dpfx + "norm.weight"}, &d_dsp_final_norm_bf16, &dsp_bytes)) {
            if (tp_rank == 0u) fprintf(stderr, "[ds41] DSpark missing %s.norm.weight\n", last_lp.c_str());
            free_dspark_gpu();
            return;
        }

        const std::string me_name = dts.has(last_lp + ".markov_head.embed.weight") ? (last_lp + ".markov_head.embed.weight")
                                  : (dts.has(dpfx + "markov_head.embed.weight") ? (dpfx + "markov_head.embed.weight") : "");
        const std::string mh_name = dts.has(last_lp + ".markov_head.head.weight") ? (last_lp + ".markov_head.head.weight")
                                  : (dts.has(dpfx + "markov_head.head.weight") ? (dpfx + "markov_head.head.weight") : "");
        if (!me_name.empty() && !mh_name.empty() && dsp_markov_rank == static_cast<uint32_t>(kDsparkMarkovRank)) {
            uint32_t me_rows = 0u, mh_rows = 0u;
            const bool sh_b16 = e->lm_head_sharded_b16 && (tp_ws > 1u);
            if (ds41_load_mat_bf16_b16(dts, me_name, vocab_size, dsp_markov_rank, false, 0u, 1u,
                                       &d_dsp_mh_embed, me_rows, dsp_bytes) &&
                ds41_load_mat_bf16_b16(dts, mh_name, vocab_size, dsp_markov_rank, sh_b16, tp_rank, tp_ws,
                                       &d_dsp_mh_head, mh_rows, dsp_bytes) &&
                mh_rows == dsp_vocab_loc) {
                const size_t l2_b = static_cast<size_t>(dsp_vocab_loc) * sizeof(float);
                if (cudaMalloc(&d_dsp_mh_l2, l2_b) == cudaSuccess && d_dsp_mh_l2 != nullptr) {
                    const unsigned g_l2 = (dsp_vocab_loc + 7u) / 8u;
                    bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(g_l2), dim3(256), 0, k_ds41_dspark_mh_l2_norms, 
                        d_dsp_mh_head, d_dsp_mh_l2, static_cast<int>(dsp_vocab_loc));
                    dsp_bytes += l2_b;
                    dsp_has_markov = true;
                }
            }
        }

        if (load_vec_bf16_any(dts, {last_lp + ".confidence_head.proj.weight", dpfx + "confidence_head.proj.weight"},
                              &d_dsp_conf_proj, &dsp_bytes)) {
            dsp_has_conf = true;
        }

        /* 7. Allocate Tap Ring, SWA-128 Window, Propose Scratch & Zero-Replay Target Rollback Buffers */
        auto alloc_d = [&](auto** p, size_t nbytes, bool is_kv) -> bool {
            if (cudaMalloc(p, nbytes) != cudaSuccess || *p == nullptr) return false;
            cudaMemset(*p, 0, nbytes);
            if (is_kv) dsp_kv_b += nbytes;
            else       dsp_bytes += nbytes;
            return true;
        };
        auto alloc_h = [&](auto** p, size_t nbytes) -> bool {
            if (cudaHostAlloc(p, nbytes, cudaHostAllocDefault) != cudaSuccess || *p == nullptr) return false;
            memset(*p, 0, nbytes);
            return true;
        };

        const size_t D = hidden_size;
        bool ok_buf =
            alloc_d(&d_dsp_taps,        static_cast<size_t>(kSwaWindow) * 3ULL * D * sizeof(__nv_bfloat16), true) &&
            alloc_d(&d_dsp_taps_lin,    static_cast<size_t>(kDsparkCommitCap) * 3ULL * D * sizeof(__nv_bfloat16), false) &&
            alloc_d(&d_dsp_main_x,      static_cast<size_t>(kDsparkCommitCap) * D * sizeof(__nv_bfloat16), false) &&
            alloc_d(&d_dsp_kv_seed,     static_cast<size_t>(dsp_num_layers) * kDsparkCommitCap * head_dim * sizeof(__nv_bfloat16), false) &&
            alloc_d(&d_dsp_win,         static_cast<size_t>(dsp_num_layers) * kSwaWindow * head_dim * sizeof(__nv_bfloat16), true) &&
            alloc_d(&d_dsp_l0_h4,       2ULL * kHcMult * D * sizeof(__nv_bfloat16), false) &&
            alloc_d(&d_dsp_l0_q,        2ULL * dsp_h_loc * head_dim * sizeof(__nv_bfloat16), false) &&
            alloc_d(&d_dsp_l0_kv,       2ULL * head_dim * sizeof(__nv_bfloat16), false) &&
            alloc_d(&d_dsp_ids,         static_cast<size_t>(kDsparkMaxBlk) * sizeof(int32_t), false) &&
            alloc_d(&d_dsp_prev_tok,    sizeof(int32_t), false) &&
            alloc_d(&d_dsp_out_ids,     static_cast<size_t>(kDsparkMaxBlk) * sizeof(int32_t), false) &&
            alloc_d(&d_dsp_out_confs,   static_cast<size_t>(kDsparkMaxBlk) * sizeof(float), false) &&
            alloc_d(&d_dsp_mk_part_val, static_cast<size_t>(kDsparkMkParts + 2) * sizeof(float), false) &&
            alloc_d(&d_dsp_mk_part_id,  static_cast<size_t>(kDsparkMkParts) * sizeof(int32_t), false) &&
            alloc_d(&d_dsp_meta,        sizeof(Ds41DsparkMeta), false) &&
            alloc_d(&d_dsp_step_meta,   sizeof(Ds41GraphStepMeta), false) &&
            alloc_d(&d_swa_snap,        static_cast<size_t>(num_layers) * kVerifyMaxRows * head_dim * sizeof(__nv_bfloat16), true) &&
            alloc_h(&h_dsp_meta_pin,      sizeof(Ds41DsparkMeta)) &&
            alloc_h(&h_dsp_step_meta_pin, sizeof(Ds41GraphStepMeta)) &&
            alloc_h(&h_dsp_ids_pin,       static_cast<size_t>(kDsparkMaxBlk) * sizeof(int32_t)) &&
            alloc_h(&h_dsp_out_ids_pin,   static_cast<size_t>(kDsparkMaxBlk) * sizeof(int32_t)) &&
            alloc_h(&h_dsp_out_confs_pin, static_cast<size_t>(kDsparkMaxBlk) * sizeof(float));

        for (int s = 0; ok_buf && s < 3; ++s) {
            const size_t sb = static_cast<size_t>(kVerifyMaxRows) * head_dim * sizeof(__nv_bfloat16);
            ok_buf = alloc_d(&d_verify_ckv_save[s], sb, true) && alloc_d(&d_verify_cgate_save[s], sb, true);
        }
        if (!ok_buf) {
            free_dspark_gpu();
            return;
        }

        const char* dg_env = std::getenv("BE_DS41_DSPARK_GRAPH");
        dsp_use_graphs = (!dg_env || std::atoi(dg_env) != 0);
        const char* cf_env = std::getenv("BE_DS41_DSPARK_CONF");
        dsp_conf_explicit  = (cf_env != nullptr);
        const char* cp_env = std::getenv("BE_DS41_COPY_ROWS");
        const int   cp     = cp_env ? std::atoi(cp_env) : 16;
        copy_rows = (cp <= 0) ? 0u : std::min<uint32_t>(std::max<uint32_t>(static_cast<uint32_t>(cp), 8u), kVerifyMaxRows);
        copy_draft.reset();
        dsp_conf_thresh    = cf_env ? static_cast<float>(std::atof(cf_env)) : 0.25f;

        tot_bytes += dsp_bytes;
        kv_tot    += dsp_kv_b;
        dsp_win_last_pos = -1;
        dsp_win_valid    = 0;
        dsp_reset_adaptive();
        dspark_loaded    = true;

        if (tp_rank == 0u) {
            fprintf(stderr,
                    "[ds41] Native DSpark ACTIVE (%uL %uE top-%u B=%u noise=%d taps={%u,%u,%u} "
                    "Markov=%u Conf=%u fast_jmoe=%d/%u %.2f GiB) from %s\n",
                    dsp_num_layers, dsp_num_experts, dsp_top_k, dsp_block_size, dsp_noise_tok,
                    dsp_tap_layers[0], dsp_tap_layers[1], dsp_tap_layers[2],
                    dsp_has_markov ? dsp_markov_rank : 0u, dsp_has_conf ? 1u : 0u,
                    n_fast_jmoe, dsp_num_layers,
                    static_cast<double>(dsp_bytes + dsp_kv_b) / (1024.0 * 1024.0 * 1024.0),
                    src_label.c_str());
        }
    }

    /* Commit `count` target taps starting at `start_pos` from circular `d_dsp_taps` -> `d_dsp_win`. */
    void dspark_commit_taps(be_engine* e, uint32_t start_pos, uint32_t count) {
        using namespace bloodengine::spark::ds41;
        using namespace bloodengine::spark::ds41_rt;
        if (!e || !dspark_loaded || count == 0u || !d_dsp_taps || !d_dsp_win) return;

        const uint32_t use_c = std::min<uint32_t>(count, static_cast<uint32_t>(kSwaWindow));
        const uint32_t sp0   = start_pos + (count - use_c);
        const uint32_t D     = hidden_size;
        const uint32_t D3    = 3u * D;
        const bool fast_mp   = ds41_is_fast_mxfp8(dsp_main_proj);

        for (uint32_t off = 0u; off < use_c; off += kDsparkCommitCap) {
            const uint32_t c  = std::min<uint32_t>(kDsparkCommitCap, use_c - off);
            const uint32_t sp = sp0 + off;

            const dim3 g_gath(((D3 >> 3u) + 255u) / 256u, c);
            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(g_gath), dim3(256), 0, k_ds41_gather_taps_ring_linear, 
                d_dsp_taps, d_dsp_taps_lin, static_cast<int>(sp), static_cast<int>(c), static_cast<int>(D3));
            e->cur_launches++;

            if (fast_mp) {
                ds41_launch_dense<false, false>(e->stream, dsp_main_proj, dsp_w4_main_proj, d_dsp_taps_lin, d_dsp_main_x,
                                                nullptr, nullptr, 0u, 0, c, static_cast<int>(D), static_cast<int>(D3), 1);
                e->cur_launches++;
            } else {
                /* Non-MXFP8 fallback using d_q_f32 [>= 8 * 15360] as F32 input staging */
                const size_t n_in = static_cast<size_t>(c) * D3;
                k_eng_bf16_to_f32<<<static_cast<unsigned>((n_in + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                    d_dsp_taps_lin, d_q_f32, n_in);
                invalidate_fp8_x_cache(e);
                run_linear(e, dsp_main_proj, d_q_f32, d_branch_f32, c, true);
                const size_t n_out = static_cast<size_t>(c) * D;
                k_eng_f32_to_bf16<<<static_cast<unsigned>((n_out + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                    d_branch_f32, d_dsp_main_x, n_out);
                e->cur_launches += 2u;
            }

            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(c), dim3(256), 0, k_ds41_dspark_rms_norm_bf16, 
                d_dsp_main_x, d_dsp_main_norm_bf16, static_cast<int>(c), static_cast<int>(D), rms_eps);
            e->cur_launches++;

            for (uint32_t m = 0u; m < dsp_num_layers; ++m) {
                const DsparkLayer& dl = dsp_layers[m];
                __nv_bfloat16* kv_dst = d_dsp_kv_seed + static_cast<size_t>(m) * kDsparkCommitCap * head_dim;
                if (ds41_is_fast_mxfp8(dl.wkv)) {
                    ds41_launch_dense<false, false>(e->stream, dl.wkv, dl.w4_kv, d_dsp_main_x, kv_dst,
                                                    nullptr, nullptr, 0u, 0, c, static_cast<int>(head_dim), static_cast<int>(D), 1);
                    e->cur_launches++;
                } else {
                    const size_t cd = static_cast<size_t>(c) * D;
                    k_eng_bf16_to_f32<<<static_cast<unsigned>((cd + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                        d_dsp_main_x, d_x_norm_f32, cd);
                    invalidate_fp8_x_cache(e);
                    run_linear(e, dl.wkv, d_x_norm_f32, d_kv_f32, c, true);
                    const size_t ch = static_cast<size_t>(c) * head_dim;
                    k_eng_f32_to_bf16<<<static_cast<unsigned>((ch + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                        d_kv_f32, kv_dst, ch);
                    e->cur_launches += 2u;
                }
            }

            const __nv_bfloat16* n0 = dsp_layers[0].d_kv_norm_bf16;
            const __nv_bfloat16* n1 = (dsp_num_layers > 1u) ? dsp_layers[1].d_kv_norm_bf16 : n0;
            const __nv_bfloat16* n2 = (dsp_num_layers > 2u) ? dsp_layers[2].d_kv_norm_bf16 : n1;
            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(c, dsp_num_layers), dim3(256), 0, k_ds41_dspark_kv_norm_rope_commit_3layer, 
                d_dsp_kv_seed, n0, n1, n2, d_std_inv_freq, d_dsp_win,
                static_cast<int>(sp), static_cast<int>(c), static_cast<int>(kDsparkCommitCap), rms_eps);
            e->cur_launches++;
        }

        const int32_t end_pos = static_cast<int32_t>(sp0 + use_c) - 1;
        if (dsp_win_last_pos < 0 || static_cast<int32_t>(sp0) > dsp_win_last_pos + 1) {
            dsp_win_valid = static_cast<int32_t>(use_c);
        } else {
            const int32_t added = std::max<int32_t>(0, end_pos - dsp_win_last_pos);
            dsp_win_valid = std::min<int32_t>(kSwaWindow, dsp_win_valid + added);
        }
        dsp_win_last_pos = end_pos;
    }

    /* Lazily sync any uncommitted target taps [max(0, pos-128, last+1) .. pos-1] (eliminates prefill hook!). */
    void dspark_sync_win_from_taps(be_engine* e, uint32_t pos) {
        using namespace bloodengine::spark::ds41;
        if (!e || !dspark_loaded || pos == 0u) return;
        const int32_t want_last = static_cast<int32_t>(pos) - 1;
        if (dsp_win_last_pos >= want_last) return;
        const int32_t min_p = std::max<int32_t>(0, static_cast<int32_t>(pos) - kSwaWindow);
        const int32_t from  = std::max<int32_t>(min_p, dsp_win_last_pos + 1);
        if (from <= want_last) {
            dspark_commit_taps(e, static_cast<uint32_t>(from), static_cast<uint32_t>(want_last - from + 1));
        }
    }

    /* Emit 100% Graph-safe 3-layer DSpark propose body (Layer-0 noise dedup + TC bidir SWA + 128E MXFP4/JANGT + Pruned Markov).
     * Supports head_off = 0, 5, 10 (blk up to 16) for Iterative Multi-Block DSpark (zero noise bleed!). */
    bool dspark_propose_body(be_engine* e, uint32_t blk, uint32_t n_slots, uint32_t head_off = 0u) {
        using namespace bloodengine::spark::ds41;
        using namespace bloodengine::spark::ds41_rt;

        const uint32_t D = hidden_size;
        const DsparkLayer& dl0 = dsp_layers[0];
        const bool do_l0_dedup = (head_off == 0u) && (blk >= 3u) &&
                                 ds41_is_fast_mxfp8(dl0.wq_a) &&
                                 ds41_is_fast_mxfp8(dl0.wkv) &&
                                 ds41_is_fast_mxfp8(dl0.wq_b);
        const uint32_t emb_m = do_l0_dedup ? 2u : blk;

        /* 1. Token Embedding -> 4-Stream mHC Init */
        {
            const dim3 emb_grid((D + 255u) / 256u, emb_m);
            if (e->embed_tokens.kind == MAT_JANG_AFFINE) {
                k_eng_embed_affine<<<emb_grid, 256, 0, e->stream>>>(
                    reinterpret_cast<const uint32_t*>(e->embed_tokens.d_w),
                    reinterpret_cast<const __nv_bfloat16*>(e->embed_tokens.d_s),
                    reinterpret_cast<const __nv_bfloat16*>(e->embed_tokens.d_b),
                    d_dsp_ids, d_x_norm_f32, emb_m, D,
                    e->embed_tokens.bits, e->embed_tokens.gs, e->embed_tokens.wpr, 1.0f);
            } else if (e->embed_tokens.kind == MAT_FP4_MICRO) {
                k_eng_embed_fp4_micro<<<emb_grid, 256, 0, e->stream>>>(
                    reinterpret_cast<const uint32_t*>(e->embed_tokens.d_w),
                    reinterpret_cast<const uint8_t*>(e->embed_tokens.d_s),
                    d_dsp_ids, d_x_norm_f32, emb_m, D,
                    e->embed_tokens.bits, e->embed_tokens.global_mult, 1.0f);
            } else if (e->embed_tokens.kind == MAT_MXFP8) {
                bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(emb_grid), dim3(256), 0, k_ds41_rt_embed_mxfp8, 
                    reinterpret_cast<const uint8_t*>(e->embed_tokens.d_w),
                    reinterpret_cast<const uint8_t*>(e->embed_tokens.d_s),
                    d_dsp_ids, d_x_norm_f32, emb_m, D, 1.0f);
            } else {
                const uint32_t dt = (e->embed_tokens.kind == MAT_F32) ? 0u
                                  : ((e->embed_tokens.kind == MAT_BF16) ? 1u : 2u);
                k_eng_embed_dense<<<emb_grid, 256, 0, e->stream>>>(
                    e->embed_tokens.d_w, d_dsp_ids, d_x_norm_f32, emb_m, D, dt, 1.0f);
            }
            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(emb_grid), dim3(256), 0, k_ds41_init_4stream_from_f32, 
                d_x_norm_f32, do_l0_dedup ? d_dsp_l0_h4 : d_h4, d_pre_a,
                static_cast<int>(emb_m), static_cast<int>(D));
            e->cur_launches += 2u;
        }

        float* cur_pre  = d_pre_a;
        float* next_pre = d_pre_b;

        /* 2. 3 DSpark Transformer Layers (mtp.0 / mtp.1 / mtp.2) */
        for (uint32_t m = 0u; m < dsp_num_layers; ++m) {
            const DsparkLayer& dl = dsp_layers[m];
            const bool is_last = (m + 1u == dsp_num_layers);
            const bool l0_d    = (m == 0u) && do_l0_dedup;
            const uint32_t mq  = is_last ? std::min<uint32_t>(blk, head_off + n_slots) : blk;
            const size_t mqD   = static_cast<size_t>(mq) * D;
            const unsigned grid_mqd = static_cast<unsigned>((mqD + 255ULL) / 256ULL);

            /* 2a. Attention Pre-mHC + QKV + Ordinary Trailing-64 RoPE */
            if (l0_d) {
                /* Exact 0-ULP Layer-0 noise dedup: compute [anchor, noise] (M=2) pre-RoPE -> scatter -> RoPE! */
                bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(2u), dim3(256), 0, k_ds41_mhc_collapse_norm_ext<false>, 
                    d_dsp_l0_h4, cur_pre, dl.d_attn_norm_bf16, d_x_norm_bf16,
                    nullptr, nullptr, nullptr, 2, static_cast<int>(D), rms_eps);
                e->cur_launches++;
                emit_mhc_sinkhorn20_fast(
                    e, d_dsp_l0_h4, dl.d_hc_attn_fn_bf16, dl.d_hc_attn_scale, dl.d_hc_attn_base,
                    next_pre, d_post, d_comb, 2u, false);

                const int ctas0 = static_cast<int>((q_lora + 3u) / 4u);
                const int ctas1 = static_cast<int>((head_dim + 3u) / 4u);
                auto qa_kv_l0 = [&](auto kernel) {
                    ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(ctas0 + ctas1)), dim3(128u), 0u, kernel,
                        d_x_norm_bf16,
                        ds41_dense_w(dl.wq_a, dl.w4_q_a), ds41_dense_s(dl.wq_a, dl.w4_q_a),
                        dl.wq_a.d_bias, d_q_lora_bf16, static_cast<int>(q_lora), ctas0,
                        ds41_dense_w(dl.wkv, dl.w4_kv), ds41_dense_s(dl.wkv, dl.w4_kv),
                        dl.wkv.d_bias, d_dsp_l0_kv, static_cast<int>(head_dim), 2, static_cast<int>(D));
                };
                if (dl.w4_q_a.w) qa_kv_l0(k_ds41_mxfp8_dual_gemv_bf16<8, true>);
                else             qa_kv_l0(k_ds41_mxfp8_dual_gemv_bf16<8, false>);
                bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(2u, 2u), dim3(256), 0, k_ds41_dspark_qkv_norm_only_bf16, 
                    d_q_lora_bf16, dl.d_q_norm, d_dsp_l0_kv, dl.d_kv_norm, 2, rms_eps);
                ds41_launch_dense<false, false>(e->stream, dl.wq_b, dl.w4_q_b, d_q_lora_bf16, d_dsp_l0_q,
                                                nullptr, nullptr, 0u, 0, 2u, static_cast<int>(dl.wq_b.N), static_cast<int>(q_lora), 1);

                const int q_dim  = static_cast<int>(dsp_h_loc * head_dim);
                const int tot_u4 = (static_cast<int>(kHcMult * D) + q_dim + static_cast<int>(head_dim)) >> 3;
                bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>((tot_u4 + 255) / 256), blk), dim3(256), 0, k_ds41_dspark_l0_scatter_dedup, 
                    d_dsp_l0_h4, d_h4, d_dsp_l0_q, d_q_bf16, d_dsp_l0_kv, d_kv_bf16,
                    static_cast<int>(blk), q_dim, static_cast<int>(D));
                bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(1), dim3(32), 0, k_ds41_dspark_l0_scatter_mhc_meta, next_pre, d_post, d_comb, static_cast<int>(blk));
                bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(blk, (dsp_h_loc + 7u) / 8u), dim3(256), 0, k_ds41_rope_tail64, 
                    d_q_bf16, d_std_inv_freq, nullptr, 0, static_cast<int>(blk),
                    static_cast<int>(dsp_h_loc), static_cast<int>(head_dim), 0, d_dsp_step_meta);
                bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(blk, 1u), dim3(256), 0, k_ds41_rope_tail64, 
                    d_kv_bf16, d_std_inv_freq, nullptr, 0, static_cast<int>(blk),
                    1, static_cast<int>(head_dim), 0, d_dsp_step_meta);
                e->cur_launches += 7u;
            } else {
                if (m == 0u) {
                    emit_mhc_collapse_only(e, cur_pre, dl.d_attn_norm_bf16, blk, false);
                }
                emit_mhc_sinkhorn20_fast(
                    e, d_h4, dl.d_hc_attn_fn_bf16, dl.d_hc_attn_scale, dl.d_hc_attn_base,
                    next_pre, d_post, d_comb, blk, false);

                if (ds41_is_fast_mxfp8(dl.wq_a) && ds41_is_fast_mxfp8(dl.wkv) && ds41_is_fast_mxfp8(dl.wq_b)) {
                    const int ctas0 = static_cast<int>((q_lora + 3u) / 4u);
                    const int ctas1 = static_cast<int>((head_dim + 3u) / 4u);
                    auto qa_kv_d = [&](auto kernel, uint32_t m0, uint32_t mc) {
                        ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(ctas0 + ctas1)), dim3(128u), 0u, kernel,
                            d_x_norm_bf16 + static_cast<size_t>(m0) * D,
                            ds41_dense_w(dl.wq_a, dl.w4_q_a), ds41_dense_s(dl.wq_a, dl.w4_q_a),
                            dl.wq_a.d_bias, d_q_lora_bf16 + static_cast<size_t>(m0) * q_lora, static_cast<int>(q_lora), ctas0,
                            ds41_dense_w(dl.wkv, dl.w4_kv), ds41_dense_s(dl.wkv, dl.w4_kv),
                            dl.wkv.d_bias, d_kv_bf16 + static_cast<size_t>(m0) * head_dim, static_cast<int>(head_dim), static_cast<int>(mc), static_cast<int>(D));
                    };
                    for (uint32_t m0 = 0u; m0 < blk; m0 += 8u) {
                        const uint32_t mc = std::min<uint32_t>(8u, blk - m0);
                        if (dl.w4_q_a.w) qa_kv_d(k_ds41_mxfp8_dual_gemv_bf16<8, true>,  m0, mc);
                        else             qa_kv_d(k_ds41_mxfp8_dual_gemv_bf16<8, false>, m0, mc);
                    }
                    bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(blk, 2u), dim3(256), 0, k_ds41_qkv_post_norm_rope_bf16, 
                        d_q_lora_bf16, dl.d_q_norm, d_kv_bf16, dl.d_kv_norm,
                        d_std_inv_freq, d_dsp_step_meta, 0, static_cast<int>(blk), rms_eps);
                    ds41_launch_dense<true, false>(e->stream, dl.wq_b, dl.w4_q_b, d_q_lora_bf16, d_q_bf16,
                                                   d_std_inv_freq, d_dsp_step_meta, 0u, static_cast<int>(head_dim),
                                                   mq, static_cast<int>(dl.wq_b.N), static_cast<int>(q_lora), 1);
                    e->cur_launches += 1u + ((blk + 7u) >> 3u) + ((mq + 7u) >> 3u);
                } else {
                    const size_t blkD = static_cast<size_t>(blk) * D;
                    k_eng_bf16_to_f32<<<static_cast<unsigned>((blkD + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                        d_x_norm_bf16, d_x_norm_f32, blkD);
                    invalidate_fp8_x_cache(e);
                    run_linear(e, dl.wq_a, d_x_norm_f32, d_q_lora_f32, blk, true);
                    run_linear(e, dl.wkv,  d_x_norm_f32, d_kv_f32,     blk, true);
                    k_eng_rmsnorm_rows<<<blk, 256, 0, e->stream>>>(d_q_lora_f32, dl.d_q_norm, d_q_lora_f32, blk, q_lora, rms_eps, 0u);
                    k_eng_rmsnorm_rows<<<blk, 256, 0, e->stream>>>(d_kv_f32, dl.d_kv_norm, d_kv_f32, blk, head_dim, rms_eps, 0u);
                    const size_t bkv = static_cast<size_t>(blk) * head_dim;
                    k_eng_f32_to_bf16<<<static_cast<unsigned>((bkv + 255ULL) / 256ULL), 256, 0, e->stream>>>(d_kv_f32, d_kv_bf16, bkv);
                    invalidate_fp8_x_cache(e);
                    run_linear(e, dl.wq_b, d_q_lora_f32, d_q_f32, mq, true);
                    const size_t bq = static_cast<size_t>(mq) * dsp_h_loc * head_dim;
                    k_eng_f32_to_bf16<<<static_cast<unsigned>((bq + 255ULL) / 256ULL), 256, 0, e->stream>>>(d_q_f32, d_q_bf16, bq);
                    bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(mq, (dsp_h_loc + 7u) / 8u), dim3(256), 0, k_ds41_rope_tail64, 
                        d_q_bf16, d_std_inv_freq, nullptr, 0, static_cast<int>(mq),
                        static_cast<int>(dsp_h_loc), static_cast<int>(head_dim), 0, d_dsp_step_meta);
                    bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(blk, 1u), dim3(256), 0, k_ds41_rope_tail64, 
                        d_kv_bf16, d_std_inv_freq, nullptr, 0, static_cast<int>(blk),
                        1, static_cast<int>(head_dim), 0, d_dsp_step_meta);
                    e->cur_launches += 7u;
                }
            }

            /* 2b. Blackwell BF16 TC Bidirectional SWA-128 + Own-Block SDPA + Virtual Sink + Fused InvRoPE */
            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(mq, (dsp_h_loc + 15u) / 16u), dim3(256), 0, k_ds41_dspark_bidir_swa_sdpa_tc, 
                d_q_bf16, d_dsp_win, d_kv_bf16, dl.d_attn_sink, d_std_inv_freq, d_attn_out_bf16,
                d_dsp_meta, static_cast<int>(m), static_cast<int>(dsp_h_loc));
            e->cur_launches++;

            /* 2c. Grouped wo_a + Col-sliced wo_b -> optional RoCE BF16 AllReduce */
            const int n_mid = static_cast<int>(dsp_g_loc * o_lora);
            if (ds41_is_fast_mxfp8(dl.wo_a) && ds41_is_fast_mxfp8(dl.wo_b) &&
                o_group_in == static_cast<uint32_t>(kOGroupInDim) && o_lora == static_cast<uint32_t>(kOLoraRank)) {
                ds41_launch_dense<false, true>(e->stream, dl.wo_a, dl.w4_o_a, d_attn_out_bf16, d_o_mid_bf16,
                                               nullptr, nullptr, 0u, 0, mq, n_mid, kOGroupInDim, static_cast<int>(dsp_g_loc));
                ds41_launch_dense<false, false>(e->stream, dl.wo_b, dl.w4_o_b, d_o_mid_bf16, d_branch_bf16,
                                                nullptr, nullptr, 0u, 0, mq, static_cast<int>(D), n_mid, 1);
                e->cur_launches += 2u * ((mq + 7u) >> 3u);
            } else {
                const bool native_woa = (dl.wo_a.kind == MAT_BF16 || dl.wo_a.kind == MAT_MXFP8);
                if (native_woa) {
                    launch_ds41_grouped_wo_a(
                        d_attn_out_bf16,
                        (dl.wo_a.kind == MAT_BF16)  ? reinterpret_cast<const __nv_bfloat16*>(dl.wo_a.d_w) : nullptr,
                        (dl.wo_a.kind == MAT_MXFP8) ? reinterpret_cast<const uint8_t*>(dl.wo_a.d_w)       : nullptr,
                        (dl.wo_a.kind == MAT_MXFP8) ? reinterpret_cast<const uint8_t*>(dl.wo_a.d_s)       : nullptr,
                        nullptr, static_cast<int>(mq), static_cast<int>(dsp_g_loc),
                        static_cast<int>(o_lora), static_cast<int>(o_group_in), e->stream,
                        d_o_mid_f32, dl.wo_a.d_bias);
                    e->cur_launches++;
                } else {
                    if (!ensure_wo_a_grp_scratch(mq)) return false;
                    const dim3 g_ga((o_group_in + 255u) / 256u, mq);
                    const dim3 g_sc((o_lora + 255u) / 256u, mq);
                    for (uint32_t g = 0u; g < dsp_g_loc; ++g) {
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(g_ga), dim3(256), 0, k_ds41_rt_gather_grp_bf16_to_f32, 
                            d_attn_out_bf16, d_wo_a_grp_x_f32, mq, dsp_g_loc, g, o_group_in);
                        invalidate_fp8_x_cache(e);
                        run_linear(e, dl.wo_a_grp[g], d_wo_a_grp_x_f32, d_wo_a_grp_y_f32, mq, true);
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(g_sc), dim3(256), 0, k_ds41_rt_scatter_grp_f32, 
                            d_wo_a_grp_y_f32, d_o_mid_f32, mq, dsp_g_loc, g, o_lora);
                        e->cur_launches += 2u;
                    }
                }
                invalidate_fp8_x_cache(e);
                run_linear(e, dl.wo_b, d_o_mid_f32, d_branch_f32, mq, true);
                k_eng_f32_to_bf16<<<grid_mqd, 256, 0, e->stream>>>(d_branch_f32, d_branch_bf16, mqD);
                e->cur_launches++;
            }
            if (!run_allreduce_bf16(e, d_branch_bf16, mqD, "ds41_dsp_wo")) return false;

            /* 2d. Fused Post-Attn mHC Combine + FFN Collapse & Norm + FFN Sinkhorn */
            emit_mhc_post_combine_and_next_collapse(e, d_branch_bf16, next_pre, dl.d_ffn_norm_bf16, mq, false);
            std::swap(cur_pre, next_pre);
            emit_mhc_sinkhorn20_fast(
                e, d_h4, dl.d_hc_ffn_fn_bf16, dl.d_hc_ffn_scale, dl.d_hc_ffn_base,
                next_pre, d_post, d_comb, mq, false);

            /* 2e. Shared Expert -> d_branch_bf16 */
            if (dl.has_shared_expert) {
                if (ds41_is_fast_mxfp8(dl.shared_gate) && ds41_is_fast_mxfp8(dl.shared_up) &&
                    ds41_is_fast_mxfp8(dl.shared_down) && (dl.sh_i_len & 31u) == 0u) {
                    auto sh_gu_d = [&](auto kernel, uint32_t m0, uint32_t mc) {
                        ds41_rt_pdl(e->stream, dim3((dl.sh_i_len + 3u) / 4u), dim3(128u), 0u, kernel,
                            d_x_norm_bf16 + static_cast<size_t>(m0) * D,
                            ds41_dense_w(dl.shared_gate, dl.w4_sh_g), ds41_dense_s(dl.shared_gate, dl.w4_sh_g), dl.shared_gate.d_bias,
                            ds41_dense_w(dl.shared_up, dl.w4_sh_u), ds41_dense_s(dl.shared_up, dl.w4_sh_u), dl.shared_up.d_bias,
                            d_sh_gate_bf16 + static_cast<size_t>(m0) * dl.sh_i_len,
                            static_cast<int>(mc), static_cast<int>(dl.sh_i_len), static_cast<int>(D), kSwiGluClamp);
                    };
                    for (uint32_t m0 = 0u; m0 < mq; m0 += 8u) {
                        const uint32_t mc = std::min<uint32_t>(8u, mq - m0);
                        if (dl.w4_sh_g.w) sh_gu_d(k_ds41_mxfp8_dual_swiglu_gemv_bf16<8, true>,  m0, mc);
                        else              sh_gu_d(k_ds41_mxfp8_dual_swiglu_gemv_bf16<8, false>, m0, mc);
                    }
                    ds41_launch_dense<false, false>(e->stream, dl.shared_down, dl.w4_sh_d, d_sh_gate_bf16, d_branch_bf16,
                                                    nullptr, nullptr, 0u, 0, mq, static_cast<int>(D), static_cast<int>(dl.sh_i_len), 1);
                    e->cur_launches += 2u * ((mq + 7u) >> 3u);
                } else {
                    k_eng_bf16_to_f32<<<grid_mqd, 256, 0, e->stream>>>(d_x_norm_bf16, d_x_norm_f32, mqD);
                    invalidate_fp8_x_cache(e);
                    run_linear(e, dl.shared_gate, d_x_norm_f32, d_sh_gate_f32, mq, true);
                    run_linear(e, dl.shared_up,   d_x_norm_f32, d_sh_up_f32,   mq, true);
                    const size_t n_sh = static_cast<size_t>(mq) * dl.sh_i_len;
                    k_eng_mlp_act_f32<<<static_cast<unsigned>((n_sh + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                        d_sh_gate_f32, d_sh_up_f32, d_sh_act_f32, n_sh, 2u, kSwiGluClamp);
                    invalidate_fp8_x_cache(e);
                    run_linear(e, dl.shared_down, d_sh_act_f32, d_tmp_d_f32, mq, true);
                    k_eng_f32_to_bf16<<<grid_mqd, 256, 0, e->stream>>>(d_tmp_d_f32, d_branch_bf16, mqD);
                    e->cur_launches += 3u;
                }
            }

            /* 2f. 128E Top-3 Routed MoE (Phase 2 BF16-Native JANGT Megakernels!) */
            emit_ctrl_proj(e, dl.moe_router, nullptr,
                           d_x_norm_bf16, nullptr, nullptr,
                           nullptr, e->d_moe_grp_logits, /*out_is_f32=*/true, mq, /*add_bias=*/false);

            const bool use_fast_fp4  = dl.fast_mxfp4_moe && (dl.fp4_gate.d_w != nullptr) &&
                                       (dsp_moe_i_len <= moe_i_len) && (dsp_top_k <= top_k) &&
                                       (d_jmoe_grp_exp != nullptr) && (d_jmoe_mid_bf16 != nullptr);
            const bool use_fast_jmoe = dl.fast_janght_moe && (dsp_moe_i_len <= moe_i_len) &&
                                       (dsp_top_k <= top_k) && (d_jmoe_grp_exp != nullptr) &&
                                       (d_jmoe_mid_bf16 != nullptr);
            if (use_fast_fp4) {
                const int sms    = ds41_device_sm_count();
                const int routes = static_cast<int>(mq * dsp_top_k);
                if ((dsp_ep_end - dsp_ep_start) <= static_cast<uint32_t>(kNumRoutedExperts) && routes <= 16 * kMoeTopK) {
                    bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(1), dim3(256), 0, k_ds41_moe_router_topk_group_m16,
                        e->d_moe_grp_logits, dl.d_router_bias, nullptr, nullptr,
                        moe_sc.d_top_ids, moe_sc.d_top_w,
                        d_jmoe_grp_exp, d_jmoe_grp_cnt, d_jmoe_grp_slots,
                        d_jmoe_num_grps, d_jmoe_tile_ctr,
                        static_cast<int>(mq), static_cast<int>(dsp_num_experts), static_cast<int>(dsp_top_k),
                        routed_scale, static_cast<int>(dsp_ep_start), static_cast<int>(dsp_ep_end));
                    e->cur_launches++;
                } else {
                    launch_ds41_moe_router_topk(
                        e->d_moe_grp_logits, dl.d_router_bias, nullptr, nullptr,
                        moe_sc.d_top_ids, moe_sc.d_top_w,
                        static_cast<int>(mq), static_cast<int>(dsp_num_experts), static_cast<int>(dsp_top_k),
                        routed_scale, e->stream);
                    bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(1), dim3(256), 0, k_ds41_moe_group_m16,
                        moe_sc.d_top_ids, d_jmoe_grp_exp, d_jmoe_grp_cnt, d_jmoe_grp_slots,
                        d_jmoe_num_grps, d_jmoe_tile_ctr, routes,
                        static_cast<int>(dsp_ep_start), static_cast<int>(dsp_ep_end));
                    e->cur_launches += 2u;
                }
                static const bool dsp_qmma_on = ds41_parse_bool_env("BE_DS41_QMMA_MXFP4", true);
                const bool use_dsp_qmma = dsp_qmma_on && ds41_sm_major() >= 12 &&
                                          (dl.fp4_gate.N & 31u) == 0u && (dl.fp4_gate.K & 31u) == 0u &&
                                          (dl.fp4_down.N & 63u) == 0u && (dl.fp4_down.K & 31u) == 0u &&
                                          d_jmoe_m16_x_fp8 != nullptr && d_jmoe_m16_mid_fp8 != nullptr;
                if (use_dsp_qmma) {
                    const int gu_N = static_cast<int>(dl.fp4_gate.N);
                    const int gu_K = static_cast<int>(dl.fp4_gate.K);
                    const int dn_N = static_cast<int>(dl.fp4_down.N);
                    const int dn_K = static_cast<int>(dl.fp4_down.K);
                    const unsigned g_q = static_cast<unsigned>(((static_cast<size_t>(mq) * static_cast<size_t>(gu_K >> 5) * 4ULL) + 255ULL) / 256ULL);
                    ds41_rt_pdl(e->stream, dim3(g_q), dim3(256u), 0u,
                        k_ds41_mxfp4_quant_bf16_to_e4m3_ue8m0,
                        d_x_norm_bf16, d_jmoe_m16_x_fp8, d_jmoe_m16_x_sc, static_cast<int>(mq), gu_K);
                    ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(gu_N / 32), static_cast<unsigned>(routes)), dim3(256u), 0u,
                        k_ds41_mxfp4_pair_swiglu_qfp8_grp,
                        d_jmoe_m16_x_fp8, d_jmoe_m16_x_sc,
                        d_jmoe_grp_exp, d_jmoe_grp_cnt, d_jmoe_grp_slots, d_jmoe_num_grps,
                        dl.fp4_gate.d_w, dl.fp4_gate.d_s, dl.fp4_up.d_w, dl.fp4_up.d_s,
                        d_jmoe_m16_mid_fp8, d_jmoe_m16_mid_sc,
                        gu_N, gu_K, static_cast<int>(dsp_top_k), kSwiGluClamp);
                    static const bool dsp_down_l1_on = ds41_parse_bool_env("BE_DS41_DOWN_L1", false);
                    if (dsp_down_l1_on && dn_K == 576) {
                        ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(dn_N / 64), static_cast<unsigned>(routes)), dim3(256u), 0u,
                            k_ds41_mxfp4_down_k576_l1,
                            d_jmoe_m16_mid_fp8, d_jmoe_m16_mid_sc,
                            d_jmoe_grp_exp, d_jmoe_grp_cnt, d_jmoe_grp_slots, d_jmoe_num_grps,
                            dl.fp4_down.d_w, dl.fp4_down.d_s, d_jmoe_down_slot_bf16, dn_N);
                    } else {
                        ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(dn_N / 64), static_cast<unsigned>(routes)), dim3(256u), 0u,
                            k_ds41_mxfp4_down_qfp8_grp,
                            d_jmoe_m16_mid_fp8, d_jmoe_m16_mid_sc,
                            d_jmoe_grp_exp, d_jmoe_grp_cnt, d_jmoe_grp_slots, d_jmoe_num_grps,
                            dl.fp4_down.d_w, dl.fp4_down.d_s, d_jmoe_down_slot_bf16, dn_N, dn_K);
                    }
                    const dim3 cgrid(((D >> 3u) + 255u) / 256u, mq);
                    ds41_rt_pdl(e->stream, cgrid, dim3(256u), 0u, k_ds41_moe_combine_bf16,
                        d_jmoe_down_slot_bf16, static_cast<const int32_t*>(nullptr),
                        moe_sc.d_top_ids, moe_sc.d_top_w, d_branch_bf16,
                        static_cast<int>(mq), static_cast<int>(D), static_cast<int>(dsp_top_k),
                        static_cast<int>(dsp_ep_start), static_cast<int>(dsp_ep_end), dl.has_shared_expert);
                    e->cur_launches += 4u;
                } else {
                    const int fp4_grid = sms * 8;
                    ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(fp4_grid)), dim3(128u), 0u,
                        k_ds41_mxfp4_pair_swiglu_grouped,
                        d_x_norm_bf16, d_jmoe_grp_exp, d_jmoe_grp_cnt, d_jmoe_grp_slots,
                        d_jmoe_num_grps, d_jmoe_tile_ctr + 0,
                        dl.fp4_gate.d_w, dl.fp4_gate.d_s, dl.fp4_up.d_w, dl.fp4_up.d_s, d_jmoe_mid_bf16,
                        static_cast<int>(dl.fp4_gate.N), static_cast<int>(dl.fp4_gate.K),
                        static_cast<int>(dsp_top_k), kSwiGluClamp);
                    ds41_rt_pdl(e->stream, dim3(static_cast<unsigned>(fp4_grid)), dim3(128u), 0u,
                        k_ds41_mxfp4_down_grouped,
                        d_jmoe_mid_bf16, d_jmoe_grp_exp, d_jmoe_grp_cnt, d_jmoe_grp_slots,
                        d_jmoe_num_grps, d_jmoe_tile_ctr + 1,
                        dl.fp4_down.d_w, dl.fp4_down.d_s, d_jmoe_down_slot_bf16,
                        static_cast<int>(dl.fp4_down.N), static_cast<int>(dl.fp4_down.K));
                    const dim3 cgrid(((D >> 3u) + 255u) / 256u, mq);
                    ds41_rt_pdl(e->stream, cgrid, dim3(256u), 0u, k_ds41_moe_combine_bf16,
                        d_jmoe_down_slot_bf16, static_cast<const int32_t*>(nullptr),
                        moe_sc.d_top_ids, moe_sc.d_top_w, d_branch_bf16,
                        static_cast<int>(mq), static_cast<int>(D), static_cast<int>(dsp_top_k),
                        static_cast<int>(dsp_ep_start), static_cast<int>(dsp_ep_end), dl.has_shared_expert);
                    e->cur_launches += 3u;
                }
            } else if (use_fast_jmoe) {
                const int routes = static_cast<int>(mq * dsp_top_k);
                const auto& gp   = dl.exp_gate;
                const auto& up   = dl.exp_up;
                const auto& dp   = dl.exp_down;
                const bool gu_has_out = dl.gu_has_active_outliers && (gp.O > 0u && gp.d_ocol != nullptr && gp.d_b != nullptr);
                const bool dn_has_out = dl.dn_has_active_outliers && (dp.O > 0u && dp.d_ocol != nullptr && dp.d_b != nullptr);
                const bool gu_per_rt  = (gp.d_cs != nullptr) || gu_has_out;
                const int  gu_O_eff   = gu_has_out ? static_cast<int>(gp.O) : 0;
                const int  dn_O_eff   = dn_has_out ? static_cast<int>(dp.O) : 0;

                if ((dsp_ep_end - dsp_ep_start) <= static_cast<uint32_t>(kNumRoutedExperts) && routes <= 16 * kMoeTopK) {
                    bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(1), dim3(256), 0, k_ds41_moe_router_topk_group_m16,
                        e->d_moe_grp_logits, dl.d_router_bias, nullptr, nullptr,
                        moe_sc.d_top_ids, moe_sc.d_top_w,
                        d_jmoe_grp_exp, d_jmoe_grp_cnt, d_jmoe_grp_slots,
                        d_jmoe_num_grps, d_jmoe_tile_ctr,
                        static_cast<int>(mq), static_cast<int>(dsp_num_experts), static_cast<int>(dsp_top_k),
                        routed_scale, static_cast<int>(dsp_ep_start), static_cast<int>(dsp_ep_end));
                    e->cur_launches++;
                } else {
                    launch_ds41_moe_router_topk(
                        e->d_moe_grp_logits, dl.d_router_bias, nullptr, nullptr,
                        moe_sc.d_top_ids, moe_sc.d_top_w,
                        static_cast<int>(mq), static_cast<int>(dsp_num_experts), static_cast<int>(dsp_top_k),
                        routed_scale, e->stream);
                    bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(1), dim3(256), 0, k_ds41_moe_group_m16,
                        moe_sc.d_top_ids, d_jmoe_grp_exp, d_jmoe_grp_cnt, d_jmoe_grp_slots,
                        d_jmoe_num_grps, d_jmoe_tile_ctr, routes,
                        static_cast<int>(dsp_ep_start), static_cast<int>(dsp_ep_end));
                    e->cur_launches += 2u;
                }

                __half2* const d_x_fp16_h2   = reinterpret_cast<__half2*>(d_jmoe_x_h2);
                __half2* const d_mid_fp16_h2 = reinterpret_cast<__half2*>(d_jmoe_mid_h2);

                const int x_rot_rows = gu_per_rt ? routes : static_cast<int>(mq);
                const bool pre_gu_o  = gu_has_out && gu_per_rt && (gp.O >= 1u && gp.O <= 4u);
                const float g_b0     = -gp.jp.mu0 * gp.jp.inv_sd0;
                const float g_b1     = -gp.jp.mu1 * gp.jp.inv_sd1;
                if (gp.K <= 1152u) {
                    bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(x_rot_rows), dim3(288), 0, k_ds41_jangt_prep_x_fp16<9, 1>, 
                        d_x_norm_bf16, gp.d_su, gp.d_cs, gu_has_out ? gp.d_ocol : nullptr, pre_gu_o ? up.d_ocol : nullptr,
                        moe_sc.d_top_ids, d_x_fp16_h2, d_jmoe_x_sc, d_jmoe_x_bias,
                        pre_gu_o ? d_jmoe_xout_g : nullptr, pre_gu_o ? d_jmoe_xout_u : nullptr,
                        gp.jp.inv_sd0, gp.jp.inv_sd1, g_b0, g_b1,
                        static_cast<int>(gp.K), x_rot_rows, static_cast<int>(dsp_top_k), gu_O_eff,
                        static_cast<int>(dsp_ep_start), static_cast<int>(dsp_ep_end), gu_per_rt, false);
                } else if (gp.K <= 2304u) {
                    bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(x_rot_rows), dim3(288), 0, k_ds41_jangt_prep_x_fp16<9, 2>, 
                        d_x_norm_bf16, gp.d_su, gp.d_cs, gu_has_out ? gp.d_ocol : nullptr, pre_gu_o ? up.d_ocol : nullptr,
                        moe_sc.d_top_ids, d_x_fp16_h2, d_jmoe_x_sc, d_jmoe_x_bias,
                        pre_gu_o ? d_jmoe_xout_g : nullptr, pre_gu_o ? d_jmoe_xout_u : nullptr,
                        gp.jp.inv_sd0, gp.jp.inv_sd1, g_b0, g_b1,
                        static_cast<int>(gp.K), x_rot_rows, static_cast<int>(dsp_top_k), gu_O_eff,
                        static_cast<int>(dsp_ep_start), static_cast<int>(dsp_ep_end), gu_per_rt, false);
                } else {
                    bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(x_rot_rows), dim3(256), 0, k_ds41_jangt_prep_x_fp16<8, 5>, 
                        d_x_norm_bf16, gp.d_su, gp.d_cs, gu_has_out ? gp.d_ocol : nullptr, pre_gu_o ? up.d_ocol : nullptr,
                        moe_sc.d_top_ids, d_x_fp16_h2, d_jmoe_x_sc, d_jmoe_x_bias,
                        pre_gu_o ? d_jmoe_xout_g : nullptr, pre_gu_o ? d_jmoe_xout_u : nullptr,
                        gp.jp.inv_sd0, gp.jp.inv_sd1, g_b0, g_b1,
                        static_cast<int>(gp.K), x_rot_rows, static_cast<int>(dsp_top_k), gu_O_eff,
                        static_cast<int>(dsp_ep_start), static_cast<int>(dsp_ep_end), gu_per_rt, false);
                }
                e->cur_launches++;

                const dim3 gu_grid((gp.N + 3u) / 4u, static_cast<unsigned>(routes));
                const auto* g_pk  = reinterpret_cast<const uint32_t*>(gp.d_w);
                const auto* g_sc  = reinterpret_cast<const float*>(gp.d_s);
                const auto* g_wo  = reinterpret_cast<const __half*>(gp.d_b);
                const auto* u_pk  = reinterpret_cast<const uint32_t*>(up.d_w);
                const auto* u_sc  = reinterpret_cast<const float*>(up.d_s);
                const auto* u_wo  = reinterpret_cast<const __half*>(up.d_b);
                const int gu_w    = static_cast<int>(gp.eff_wpr());
                auto launch_pair = [&](auto has_out_tag) {
                    constexpr bool HO = decltype(has_out_tag)::value;
                    switch (gp.jp.b2) {
                        case 2u: bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, gu_grid, dim3(64), 0, k_ds41_jangt_pair_swiglu_grouped_v2< 8, 2,  4,  6,  590428815u, HO>, 
                            d_x_fp16_h2, d_jmoe_x_sc, d_jmoe_x_bias, d_x_norm_bf16, pre_gu_o ? d_jmoe_xout_g : nullptr, pre_gu_o ? d_jmoe_xout_u : nullptr,
                            d_jmoe_grp_exp, d_jmoe_grp_cnt, d_jmoe_grp_slots, d_jmoe_num_grps,
                            g_pk, g_sc, gu_has_out ? gp.d_ocol : nullptr, g_wo, u_pk, u_sc, gu_has_out ? up.d_ocol : nullptr, u_wo,
                            d_jmoe_mid_bf16, static_cast<int>(gp.N), static_cast<int>(gp.K), gu_w, static_cast<int>(dsp_top_k), gu_O_eff, kSwiGluClamp, gu_per_rt); break;
                        case 3u: bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, gu_grid, dim3(64), 0, k_ds41_jangt_pair_swiglu_grouped_v2<12, 2,  6,  8, 2124823417u, HO>, 
                            d_x_fp16_h2, d_jmoe_x_sc, d_jmoe_x_bias, d_x_norm_bf16, pre_gu_o ? d_jmoe_xout_g : nullptr, pre_gu_o ? d_jmoe_xout_u : nullptr,
                            d_jmoe_grp_exp, d_jmoe_grp_cnt, d_jmoe_grp_slots, d_jmoe_num_grps,
                            g_pk, g_sc, gu_has_out ? gp.d_ocol : nullptr, g_wo, u_pk, u_sc, gu_has_out ? up.d_ocol : nullptr, u_wo,
                            d_jmoe_mid_bf16, static_cast<int>(gp.N), static_cast<int>(gp.K), gu_w, static_cast<int>(dsp_top_k), gu_O_eff, kSwiGluClamp, gu_per_rt); break;
                        case 4u: bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, gu_grid, dim3(64), 0, k_ds41_jangt_pair_swiglu_grouped_v2<16, 4,  8, 12,  636231159u, HO>, 
                            d_x_fp16_h2, d_jmoe_x_sc, d_jmoe_x_bias, d_x_norm_bf16, pre_gu_o ? d_jmoe_xout_g : nullptr, pre_gu_o ? d_jmoe_xout_u : nullptr,
                            d_jmoe_grp_exp, d_jmoe_grp_cnt, d_jmoe_grp_slots, d_jmoe_num_grps,
                            g_pk, g_sc, gu_has_out ? gp.d_ocol : nullptr, g_wo, u_pk, u_sc, gu_has_out ? up.d_ocol : nullptr, u_wo,
                            d_jmoe_mid_bf16, static_cast<int>(gp.N), static_cast<int>(gp.K), gu_w, static_cast<int>(dsp_top_k), gu_O_eff, kSwiGluClamp, gu_per_rt); break;
                        case 5u: bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, gu_grid, dim3(64), 0, k_ds41_jangt_pair_swiglu_grouped_v2<20, 4, 10, 14,  636231159u, HO>, 
                            d_x_fp16_h2, d_jmoe_x_sc, d_jmoe_x_bias, d_x_norm_bf16, pre_gu_o ? d_jmoe_xout_g : nullptr, pre_gu_o ? d_jmoe_xout_u : nullptr,
                            d_jmoe_grp_exp, d_jmoe_grp_cnt, d_jmoe_grp_slots, d_jmoe_num_grps,
                            g_pk, g_sc, gu_has_out ? gp.d_ocol : nullptr, g_wo, u_pk, u_sc, gu_has_out ? up.d_ocol : nullptr, u_wo,
                            d_jmoe_mid_bf16, static_cast<int>(gp.N), static_cast<int>(gp.K), gu_w, static_cast<int>(dsp_top_k), gu_O_eff, kSwiGluClamp, gu_per_rt); break;
                        default: bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, gu_grid, dim3(64), 0, k_ds41_jangt_pair_swiglu_grouped_v2<24, 6, 12, 18,  668265263u, HO>, 
                            d_x_fp16_h2, d_jmoe_x_sc, d_jmoe_x_bias, d_x_norm_bf16, pre_gu_o ? d_jmoe_xout_g : nullptr, pre_gu_o ? d_jmoe_xout_u : nullptr,
                            d_jmoe_grp_exp, d_jmoe_grp_cnt, d_jmoe_grp_slots, d_jmoe_num_grps,
                            g_pk, g_sc, gu_has_out ? gp.d_ocol : nullptr, g_wo, u_pk, u_sc, gu_has_out ? up.d_ocol : nullptr, u_wo,
                            d_jmoe_mid_bf16, static_cast<int>(gp.N), static_cast<int>(gp.K), gu_w, static_cast<int>(dsp_top_k), gu_O_eff, kSwiGluClamp, gu_per_rt); break;
                    }
                };
                if (gu_has_out) launch_pair(std::true_type{});
                else            launch_pair(std::false_type{});
                e->cur_launches++;

                if (dp.kind == bloodengine::spark::moe3d::MOE3D_JANGT) {
                    const bool pre_dn_o   = dn_has_out && (dp.O >= 1u && dp.O <= 4u);
                    const float d_b0      = -dp.jp.mu0 * dp.jp.inv_sd0;
                    const float d_b1      = -dp.jp.mu1 * dp.jp.inv_sd1;
                    if (dp.K <= 1152u) {
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(routes), dim3(288), 0, k_ds41_jangt_prep_x_fp16<9, 1>, 
                            d_jmoe_mid_bf16, dp.d_su, dp.d_cs, dn_has_out ? dp.d_ocol : nullptr, nullptr, moe_sc.d_top_ids,
                            d_mid_fp16_h2, d_jmoe_mid_sc, d_jmoe_mid_bias, pre_dn_o ? d_jmoe_xout_dn : nullptr, nullptr,
                            dp.jp.inv_sd0, dp.jp.inv_sd1, d_b0, d_b1,
                            static_cast<int>(dp.K), routes, static_cast<int>(dsp_top_k), dn_O_eff,
                            static_cast<int>(dsp_ep_start), static_cast<int>(dsp_ep_end), true, true);
                    } else {
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(routes), dim3(288), 0, k_ds41_jangt_prep_x_fp16<9, 2>, 
                            d_jmoe_mid_bf16, dp.d_su, dp.d_cs, dn_has_out ? dp.d_ocol : nullptr, nullptr, moe_sc.d_top_ids,
                            d_mid_fp16_h2, d_jmoe_mid_sc, d_jmoe_mid_bias, pre_dn_o ? d_jmoe_xout_dn : nullptr, nullptr,
                            dp.jp.inv_sd0, dp.jp.inv_sd1, d_b0, d_b1,
                            static_cast<int>(dp.K), routes, static_cast<int>(dsp_top_k), dn_O_eff,
                            static_cast<int>(dsp_ep_start), static_cast<int>(dsp_ep_end), true, true);
                    }
                    const dim3 dn_grid((dp.N + 15u) / 16u, static_cast<unsigned>(routes));
                    const auto* d_pk      = reinterpret_cast<const uint32_t*>(dp.d_w);
                    const auto* d_sc      = reinterpret_cast<const float*>(dp.d_s);
                    const auto* d_wo      = reinterpret_cast<const __half*>(dp.d_b);
                    const int dn_w        = static_cast<int>(dp.eff_wpr());
                    auto launch_dn = [&](auto has_out_tag) {
                        constexpr bool HO = decltype(has_out_tag)::value;
                        switch (dp.jp.b2) {
                            case 2u: bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dn_grid, dim3(64), 0, k_ds41_jangt_down_grouped_v2< 8, 2,  4,  6,  590428815u, HO>, 
                                d_mid_fp16_h2, d_jmoe_mid_sc, d_jmoe_mid_bias, d_jmoe_mid_bf16, pre_dn_o ? d_jmoe_xout_dn : nullptr,
                                d_jmoe_grp_exp, d_jmoe_grp_cnt, d_jmoe_grp_slots, d_jmoe_num_grps,
                                d_pk, d_sc, dn_has_out ? dp.d_ocol : nullptr, d_wo, d_jmoe_down_slot_bf16,
                                static_cast<int>(dp.N), static_cast<int>(dp.K), dn_w, dn_O_eff); break;
                            case 3u: bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dn_grid, dim3(64), 0, k_ds41_jangt_down_grouped_v2<12, 2,  6,  8, 2124823417u, HO>, 
                                d_mid_fp16_h2, d_jmoe_mid_sc, d_jmoe_mid_bias, d_jmoe_mid_bf16, pre_dn_o ? d_jmoe_xout_dn : nullptr,
                                d_jmoe_grp_exp, d_jmoe_grp_cnt, d_jmoe_grp_slots, d_jmoe_num_grps,
                                d_pk, d_sc, dn_has_out ? dp.d_ocol : nullptr, d_wo, d_jmoe_down_slot_bf16,
                                static_cast<int>(dp.N), static_cast<int>(dp.K), dn_w, dn_O_eff); break;
                            case 4u: bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dn_grid, dim3(64), 0, k_ds41_jangt_down_grouped_v2<16, 4,  8, 12,  636231159u, HO>, 
                                d_mid_fp16_h2, d_jmoe_mid_sc, d_jmoe_mid_bias, d_jmoe_mid_bf16, pre_dn_o ? d_jmoe_xout_dn : nullptr,
                                d_jmoe_grp_exp, d_jmoe_grp_cnt, d_jmoe_grp_slots, d_jmoe_num_grps,
                                d_pk, d_sc, dn_has_out ? dp.d_ocol : nullptr, d_wo, d_jmoe_down_slot_bf16,
                                static_cast<int>(dp.N), static_cast<int>(dp.K), dn_w, dn_O_eff); break;
                            case 5u: bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dn_grid, dim3(64), 0, k_ds41_jangt_down_grouped_v2<20, 4, 10, 14,  636231159u, HO>, 
                                d_mid_fp16_h2, d_jmoe_mid_sc, d_jmoe_mid_bias, d_jmoe_mid_bf16, pre_dn_o ? d_jmoe_xout_dn : nullptr,
                                d_jmoe_grp_exp, d_jmoe_grp_cnt, d_jmoe_grp_slots, d_jmoe_num_grps,
                                d_pk, d_sc, dn_has_out ? dp.d_ocol : nullptr, d_wo, d_jmoe_down_slot_bf16,
                                static_cast<int>(dp.N), static_cast<int>(dp.K), dn_w, dn_O_eff); break;
                            default: bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dn_grid, dim3(64), 0, k_ds41_jangt_down_grouped_v2<24, 6, 12, 18,  668265263u, HO>, 
                                d_mid_fp16_h2, d_jmoe_mid_sc, d_jmoe_mid_bias, d_jmoe_mid_bf16, pre_dn_o ? d_jmoe_xout_dn : nullptr,
                                d_jmoe_grp_exp, d_jmoe_grp_cnt, d_jmoe_grp_slots, d_jmoe_num_grps,
                                d_pk, d_sc, dn_has_out ? dp.d_ocol : nullptr, d_wo, d_jmoe_down_slot_bf16,
                                static_cast<int>(dp.N), static_cast<int>(dp.K), dn_w, dn_O_eff); break;
                        }
                    };
                    if (dn_has_out) launch_dn(std::true_type{});
                    else            launch_dn(std::false_type{});
                    e->cur_launches += 2u;
                } else {
                    if (dp.K <= 1152u) {
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(routes), dim3(288), 0, k_ds41_jangh_prep_x_fp16<4>, 
                            d_jmoe_mid_bf16, moe_sc.d_top_ids, d_mid_fp16_h2, d_jmoe_mid_sc,
                            static_cast<int>(dp.K), routes, static_cast<int>(dsp_ep_start), static_cast<int>(dsp_ep_end));
                    } else {
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(routes), dim3(288), 0, k_ds41_jangh_prep_x_fp16<8>, 
                            d_jmoe_mid_bf16, moe_sc.d_top_ids, d_mid_fp16_h2, d_jmoe_mid_sc,
                            static_cast<int>(dp.K), routes, static_cast<int>(dsp_ep_start), static_cast<int>(dsp_ep_end));
                    }
                    const dim3 jh_grid((dp.N + 15u) / 16u, static_cast<unsigned>(routes));
                    const auto* jh_pk = reinterpret_cast<const uint32_t*>(dp.d_w);
                    const auto* jh_sc = reinterpret_cast<const __half*>(dp.d_s);
                    if (dp.bits == 2u) {
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, jh_grid, dim3(64), 0, k_ds41_jangh_down_grouped_v2<2>, 
                            d_mid_fp16_h2, d_jmoe_mid_sc, d_jmoe_grp_exp, d_jmoe_grp_cnt, d_jmoe_grp_slots,
                            d_jmoe_num_grps, jh_pk, jh_sc, d_jmoe_down_slot_bf16,
                            static_cast<int>(dp.N), static_cast<int>(dp.K));
                    } else if (dp.bits == 3u) {
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, jh_grid, dim3(64), 0, k_ds41_jangh_down_grouped_v2<3>, 
                            d_mid_fp16_h2, d_jmoe_mid_sc, d_jmoe_grp_exp, d_jmoe_grp_cnt, d_jmoe_grp_slots,
                            d_jmoe_num_grps, jh_pk, jh_sc, d_jmoe_down_slot_bf16,
                            static_cast<int>(dp.N), static_cast<int>(dp.K));
                    } else {
                        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, jh_grid, dim3(64), 0, k_ds41_jangh_down_grouped_v2<4>, 
                            d_mid_fp16_h2, d_jmoe_mid_sc, d_jmoe_grp_exp, d_jmoe_grp_cnt, d_jmoe_grp_slots,
                            d_jmoe_num_grps, jh_pk, jh_sc, d_jmoe_down_slot_bf16,
                            static_cast<int>(dp.N), static_cast<int>(dp.K));
                    }
                    e->cur_launches += 2u;
                }

                const dim3 cgrid(((D >> 3u) + 255u) / 256u, mq);
                bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(cgrid), dim3(256), 0, k_ds41_moe_combine_bf16, 
                    d_jmoe_down_slot_bf16, nullptr, moe_sc.d_top_ids, moe_sc.d_top_w, d_branch_bf16,
                    static_cast<int>(mq), static_cast<int>(D), static_cast<int>(dsp_top_k),
                    static_cast<int>(dsp_ep_start), static_cast<int>(dsp_ep_end), dl.has_shared_expert);
                e->cur_launches++;
            } else {
                k_eng_bf16_to_f32<<<grid_mqd, 256, 0, e->stream>>>(d_x_norm_bf16, d_x_norm_f32, mqD);
                bloodengine::spark::moe3d::launch_moe3d_forward_m1_16(
                    dl.exp_gate, dl.exp_up, dl.exp_down,
                    d_x_norm_f32, e->d_moe_grp_logits, dl.d_router_bias, d_branch_f32, moe_sc,
                    mq, dsp_num_experts, dsp_top_k,
                    bloodengine::spark::moe3d::ROUTE_SQRTSOFTPLUS_BIAS_TOPK,
                    1u, 1u, routed_scale,
                    bloodengine::spark::moe3d::ACT_PRESILU_CLAMP10, kSwiGluClamp,
                    dsp_ep_start, dsp_ep_end, /*pre_routed=*/false, /*enable_pdl=*/ds41_pdl_enabled(), e->stream);
                if (dl.has_shared_expert) {
                    bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(grid_mqd), dim3(256), 0, k_ds41_f32_to_bf16_add_inplace, d_branch_f32, d_branch_bf16, mqD);
                } else {
                    k_eng_f32_to_bf16<<<grid_mqd, 256, 0, e->stream>>>(d_branch_f32, d_branch_bf16, mqD);
                }
                e->cur_launches += 7u;
            }
            if (!run_allreduce_bf16(e, d_branch_bf16, mqD, "ds41_dsp_moe")) return false;

            /* 2g. End-of-Layer mHC Post-Combine (+ Next Layer Collapse unless last layer) */
            if (!is_last) {
                emit_mhc_post_combine_and_next_collapse(
                    e, d_branch_bf16, next_pre, dsp_layers[m + 1u].d_attn_norm_bf16, mq, false);
            } else {
                launch_ds41_mhc_post_combine(
                    d_h4, d_branch_bf16, d_post, d_comb, d_h4,
                    static_cast<int>(mq), static_cast<int>(D), nullptr, e->stream);
                e->cur_launches++;
            }
            std::swap(cur_pre, next_pre);
        }

        /* 3. Final Collapse + mtp.2.norm -> Shared Target LM Head (e->d_logits [n_slots, dsp_vocab_loc])
         *    d_x_norm_bf16 = POST-norm (feeds LM head), d_branch_bf16 = PRE-norm (feeds confidence_head)! */
        launch_ds41_mhc_collapse_norm(
            d_h4    + static_cast<size_t>(head_off) * kHcMult * D,
            cur_pre + static_cast<size_t>(head_off) * kHcMult,
            d_dsp_final_norm_bf16, d_x_norm_bf16, d_branch_bf16,
            static_cast<int>(n_slots), static_cast<int>(D), rms_eps, e->stream);
        const size_t nD = static_cast<size_t>(n_slots) * D;
        k_eng_bf16_to_f32<<<static_cast<unsigned>((nD + 255ULL) / 256ULL), 256, 0, e->stream>>>(
            d_x_norm_bf16, d_x_norm_f32, nD);
        e->cur_launches += 2u;

        invalidate_fp8_x_cache(e);
        const BeMatrix& head = e->tie_embeddings ? e->embed_tokens : e->lm_head;
        if (e->cert_head_ready && e->cert_head.d_w_q4 != nullptr && head.kind == MAT_BF16 &&
            n_slots <= 16u && e->cert_head.V == dsp_vocab_loc && e->cert_head.K == D) {
            /* 4.5x faster INT4-g32 DP4A proposal logits (~0.40 ms vs ~1.85 ms BF16!) — 100% Graph-safe! */
            using namespace bloodengine::cuda_math;
            using namespace bloodengine::spark::fast;
            const auto& ch = e->cert_head;
            const bool pdl = ds41_pdl_enabled();
            be_launch_pdl(e->stream, dim3(n_slots), dim3(256u), 0u, pdl,
                k_cert_quant_x, d_x_norm_f32, ch.d_x_q8, ch.d_x_sc, ch.d_x_sum, ch.d_x_l2, ch.d_dx_l2, n_slots, D);
            if (n_slots <= 8u) {
                be_launch_pdl(e->stream, dim3(ch.scan_blks), dim3(256u), 0u, pdl,
                    k_cert_dp4a_scan<8>, ch.d_w_q4, ch.d_w_sc, ch.d_x_q8, ch.d_x_sc, ch.d_x_sum,
                    e->d_logits, ch.d_blk_val, ch.d_blk_id, n_slots, ch.V, D);
            } else {
                be_launch_pdl(e->stream, dim3(ch.scan_blks), dim3(256u), 0u, pdl,
                    k_cert_dp4a_scan<16>, ch.d_w_q4, ch.d_w_sc, ch.d_x_q8, ch.d_x_sc, ch.d_x_sum,
                    e->d_logits, ch.d_blk_val, ch.d_blk_id, n_slots, ch.V, D);
            }
            e->cur_launches += 2u;
        } else {
            run_linear(e, head, d_x_norm_f32, e->d_logits, n_slots, false);
        }

        /* 4. Sequential Exact Cauchy-Schwarz Pruned Markov-256 + ConfidenceHead Walk (0 host syncs!) */
        const bool sharded_b16 = e->lm_head_sharded_b16 && (e->roce != nullptr) && (tp_ws > 1u);
        for (uint32_t s = 0u; s < n_slots; ++s) {
            const float* slot_logits = e->d_logits + static_cast<size_t>(s) * dsp_vocab_loc;
            const __nv_bfloat16* x_pre_s = d_branch_bf16 + static_cast<size_t>(s) * D;
            if (dsp_has_markov) {
                bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(1), dim3(256), 0, k_ds41_dspark_markov_seed_conf, 
                    slot_logits, d_dsp_prev_tok, d_dsp_mh_embed, d_dsp_mh_head,
                    dsp_has_conf ? x_pre_s : nullptr,
                    dsp_has_conf ? d_dsp_conf_proj : nullptr,
                    d_dsp_mk_part_val,
                    dsp_has_conf ? (d_dsp_out_confs + s) : nullptr,
                    static_cast<int>(dsp_vocab_loc), static_cast<int>(vocab_size), static_cast<int>(D));
                bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(kDsparkMkParts), dim3(256), 0, k_ds41_dspark_markov_pruned, 
                    slot_logits, d_dsp_prev_tok, d_dsp_mh_embed, d_dsp_mh_head, d_dsp_mh_l2,
                    d_dsp_mk_part_val, d_dsp_mk_part_id,
                    static_cast<int>(dsp_vocab_loc), static_cast<int>(vocab_size));
                if (sharded_b16) {
                    bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(1), dim3(256), 0, k_ds41_dspark_markov_reduce_rec, 
                        d_dsp_mk_part_val, d_dsp_mk_part_id, nullptr, nullptr, e->d_argmax_pairs,
                        static_cast<int>(s), kDsparkMkParts, tp_rank, tp_ws);
                    if (!check_roce_rc(e, be_roce_argmax_allgather_u64(
                            e->roce, e->d_argmax_pairs, d_dsp_prev_tok, 1u, e->stream), "ds41_dsp_argmax")) {
                        return false;
                    }
                    bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(1), dim3(32), 0, k_ds41_dspark_record_tok, 
                        d_dsp_prev_tok, d_dsp_out_ids, static_cast<int>(s));
                    e->cur_launches += 5u;
                } else {
                    bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(1), dim3(256), 0, k_ds41_dspark_markov_reduce_rec, 
                        d_dsp_mk_part_val, d_dsp_mk_part_id, d_dsp_prev_tok, d_dsp_out_ids, nullptr,
                        static_cast<int>(s), kDsparkMkParts, 0u, 1u);
                    e->cur_launches += 3u;
                }
            } else {
                if (sharded_b16) {
                    k_eng_argmax_sharded_b16_u64<<<1, 256, 0, e->stream>>>(
                        slot_logits, 1u, dsp_vocab_loc, tp_rank, tp_ws, e->d_argmax_pairs);
                    if (!check_roce_rc(e, be_roce_argmax_allgather_u64(
                            e->roce, e->d_argmax_pairs, d_dsp_prev_tok, 1u, e->stream), "ds41_dsp_argmax")) {
                        return false;
                    }
                    bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(1), dim3(32), 0, k_ds41_dspark_record_tok, 
                        d_dsp_prev_tok, d_dsp_out_ids, static_cast<int>(s));
                    e->cur_launches += 3u;
                } else {
                    k_eng_argmax_f32<<<1, 256, 0, e->stream>>>(slot_logits, dsp_vocab_loc, d_dsp_prev_tok);
                    bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(1), dim3(32), 0, k_ds41_dspark_record_tok, 
                        d_dsp_prev_tok, d_dsp_out_ids, static_cast<int>(s));
                    e->cur_launches += 2u;
                }
            }
        }
        return true;
    }

    /* Helper: single-round window proposal at `head_off` (captured CUDA Graph per (blk, n_slots, head_off)!).
     * `prefix[0..head_off-1]` are already-drafted tokens placed at slots [1..head_off]; slot `head_off` anchors
     * the new bidirectional draft block `[ids[head_off], noise, ..., noise]`, emitting `n_slots` tokens + confs! */
    bool dspark_propose_window(
        be_engine* e, int32_t anchor_tok, const int32_t* prefix, uint32_t head_off,
        uint32_t pos, uint32_t n_slots, std::vector<int32_t>& out_toks, std::vector<float>& out_confs)
    {
        using namespace bloodengine::spark::ds41;
        using namespace bloodengine::spark::ds41_rt;
        out_toks.clear();
        out_confs.clear();
        if (!e || !dspark_loaded || n_slots == 0u || head_off + n_slots > kDsparkMaxBlk) return false;

        const uint32_t sub_blk = std::min<uint32_t>(kDsparkMaxBlk - head_off, std::max<uint32_t>(n_slots, dsp_block_size));
        const uint32_t blk     = head_off + sub_blk;

        if (!ensure_scratch(16u) || !ensure_jmoe_scratch(16u)) return false;
        {
            const size_t need_lg = static_cast<size_t>(std::max<uint32_t>(16u, e->alloc_m_rows)) * num_experts;
            if (need_lg > e->moe_grp_logits_cap) {
                destroy_graphs();
                if (e->d_moe_grp_logits) cudaFree(e->d_moe_grp_logits);
                if (cudaMalloc(&e->d_moe_grp_logits, need_lg * sizeof(float)) != cudaSuccess) return false;
                e->moe_grp_logits_cap = need_lg;
            }
            frontier_ensure_moe3d_scratch(
                e, moe_sc, moe_cap_rg, moe_cap_ru, moe_cap_act, moe_cap_ar, moe_cap_ut, moe_cap_ids,
                16u, top_k, hidden_size, moe_i_len, true, true, true, false);
            bloodengine::spark::moe3d::moe3d_ensure_coop_scratch(moe_sc, 16u, top_k, hidden_size, moe_i_len, hidden_size);
        }

        h_dsp_ids_pin[0] = anchor_tok;
        for (uint32_t r = 0u; r < head_off; ++r) h_dsp_ids_pin[1u + r] = prefix[r];
        for (uint32_t r = head_off + 1u; r < blk; ++r) h_dsp_ids_pin[r] = dsp_noise_tok;
        h_dsp_meta_pin->start_pos = static_cast<int32_t>(pos);
        h_dsp_meta_pin->win_valid = std::min<int32_t>(dsp_win_valid, static_cast<int32_t>(pos));
        h_dsp_meta_pin->blk_len   = static_cast<int32_t>(blk);
        h_dsp_meta_pin->n_slots   = static_cast<int32_t>(n_slots);
        h_dsp_meta_pin->head_off  = static_cast<int32_t>(head_off);
        h_dsp_step_meta_pin->start_pos = static_cast<int32_t>(pos);
        h_dsp_step_meta_pin->m_rows    = static_cast<int32_t>(blk);

        cudaMemcpyAsync(d_dsp_ids,       h_dsp_ids_pin,            static_cast<size_t>(blk) * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
        cudaMemcpyAsync(d_dsp_prev_tok,  h_dsp_ids_pin + head_off, sizeof(int32_t),                            cudaMemcpyHostToDevice, e->stream);
        cudaMemcpyAsync(d_dsp_meta,      h_dsp_meta_pin,           sizeof(Ds41DsparkMeta),                     cudaMemcpyHostToDevice, e->stream);
        cudaMemcpyAsync(d_dsp_step_meta, h_dsp_step_meta_pin,      sizeof(Ds41GraphStepMeta),                  cudaMemcpyHostToDevice, e->stream);

        const bool want_graph = dsp_use_graphs && (e->opts.use_cuda_graph != 0) && (!e->prof_enabled || graph_in_prof);
        bool ran_graph = false;
        if (want_graph) {
            const DsparkGraphKey gkey{blk, n_slots, head_off};
            auto it = dsp_graphs.find(gkey);
            if (it != dsp_graphs.end() && it->second != nullptr) {
                if (cudaGraphLaunch(it->second, e->stream) != cudaSuccess) return false;
                e->cur_launches++;
                ran_graph = true;
            } else {
                dsp_last_cap_draft = true;
                cudaStreamSynchronize(e->stream);
                if (cudaStreamBeginCapture(e->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                    const bool body_ok = dspark_propose_body(e, blk, n_slots, head_off);
                    cudaGraph_t g = nullptr;
                    const cudaError_t end_st = cudaStreamEndCapture(e->stream, &g);
                    cudaGraphExec_t exec = nullptr;
                    if (body_ok && end_st == cudaSuccess && g != nullptr &&
                        cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0) == cudaSuccess && exec != nullptr) {
                        cudaGraphDestroy(g);
                        dsp_graphs[gkey] = exec;
                        if (cudaGraphLaunch(exec, e->stream) != cudaSuccess) return false;
                        e->cur_launches++;
                        ran_graph = true;
                    } else {
                        if (g) cudaGraphDestroy(g);
                        if (exec) cudaGraphExecDestroy(exec);
                    }
                }
            }
        }
        if (!ran_graph) {
            if (!dspark_propose_body(e, blk, n_slots, head_off)) return false;
        }

        cudaMemcpyAsync(h_dsp_out_ids_pin, d_dsp_out_ids, static_cast<size_t>(n_slots) * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, e->stream);
        if (dsp_has_conf) {
            cudaMemcpyAsync(h_dsp_out_confs_pin, d_dsp_out_confs, static_cast<size_t>(n_slots) * sizeof(float),
                            cudaMemcpyDeviceToHost, e->stream);
        }
        cudaStreamSynchronize(e->stream);
        if (!check_roce_synced(e, "ds41_dspark_propose_sync")) return false;

        out_toks.assign(h_dsp_out_ids_pin, h_dsp_out_ids_pin + n_slots);
        out_confs.resize(n_slots);
        for (uint32_t s = 0u; s < n_slots; ++s) {
            out_confs[s] = dsp_has_conf ? std::max(0.001f, std::min(0.999f, h_dsp_out_confs_pin[s])) : 0.65f;
        }
        return true;
    }

    /* Single-block readback helper (kept intact for lost-link host verification). */
    bool dspark_propose_single_readback(be_engine* e, uint32_t n_slots, std::vector<int32_t>& out_draft) {
        using namespace bloodengine::spark::ds41_rt;
        /* 5. Single D2H readback of draft tokens (+ calibrated ConfidenceHead tail trim on Rule-0 adaptive) */
        const float eff_conf_thresh = (dsp_conf_explicit || e->opts.draft_k == 0u) ? dsp_conf_thresh : 0.0f;
        cudaMemcpyAsync(h_dsp_out_ids_pin, d_dsp_out_ids, static_cast<size_t>(n_slots) * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, e->stream);
        if (dsp_has_conf && eff_conf_thresh > 0.0f) {
            cudaMemcpyAsync(h_dsp_out_confs_pin, d_dsp_out_confs, static_cast<size_t>(n_slots) * sizeof(float),
                            cudaMemcpyDeviceToHost, e->stream);
        }
        cudaStreamSynchronize(e->stream);
        if (!check_roce_synced(e, "ds41_dspark_propose_sync")) return false;

        out_draft.reserve(n_slots);
        for (uint32_t s = 0u; s < n_slots; ++s) {
            if (s > 0u && dsp_has_conf && eff_conf_thresh > 0.0f && h_dsp_out_confs_pin[s] < eff_conf_thresh) break;
            out_draft.push_back(h_dsp_out_ids_pin[s]);
        }
        invalidate_fp8_x_cache(e);
        return !out_draft.empty();
    }

    /* Propose up to `K` speculative draft tokens via Iterative Multi-Block DSpark (1..3 Rounds, K <= 15
     * inside W=16 Verify CUDA Graph) + Online Logistic-Calibrated Dinkelbach Optimal Prefix Trimming! */
    bool dspark_propose(be_engine* e, int32_t anchor_tok, uint32_t pos, uint32_t K, std::vector<int32_t>& out_draft) {
        using namespace bloodengine::spark::ds41;
        using namespace bloodengine::spark::ds41_rt;
        out_draft.clear();
        dsp_last_k = 0u;
        if (!e || !dspark_loaded || K == 0u) return false;

        /* 1. Ensure all prior target taps [max(0, pos-128) .. pos-1] are committed into d_dsp_win */
        dspark_sync_win_from_taps(e, pos);

        const uint32_t max_k  = std::min<uint32_t>(K, kVerifyMaxRows - 1u); /* up to 15 in W=16 Verify Graph! */
        const uint32_t sub_sz = std::max<uint32_t>(1u, std::min<uint32_t>(dsp_block_size, 5u));
        const bool fixed_k    = (e->opts.draft_k > 0u);
        static const bool iter_rounds_on = ds41_parse_bool_env("BE_DS41_DSPARK_ITER", true);

        auto cal_prob = [&](float raw_c) noexcept -> float {
            const float c = std::max(0.002f, std::min(0.998f, raw_c));
            const float z = logf(c / (1.0f - c)) + dsp_conf_bias;
            return 1.0f / (1.0f + expf(-z));
        };
        auto eff_u = [](uint32_t rows) noexcept -> float {
            if (rows <= 1u) return 0.0f;
            return (64.0f * (1.0f - powf(378.0f / 384.0f, static_cast<float>(rows))) - 1.0f) * 0.78f;
        };

        dsp_last_cap_draft = false;
        std::vector<int32_t> toks_r;
        std::vector<float>   confs_r;
        std::vector<int32_t> all_toks;
        std::vector<float>   all_confs;
        all_toks.reserve(max_k);
        all_confs.reserve(max_k);

        /* Round 1 (head_off = 0) */
        const uint32_t n1 = std::min<uint32_t>(max_k, sub_sz);
        if (!dspark_propose_window(e, anchor_tok, nullptr, 0u, pos, n1, toks_r, confs_r)) return false;
        all_toks.insert(all_toks.end(), toks_r.begin(), toks_r.end());
        all_confs.insert(all_confs.end(), confs_r.begin(), confs_r.end());
        uint32_t n_rounds = 1u;

        /* Optional Round 2 (head_off = 5) & Round 3 (head_off = 10) when cumulative survival is high!
         * Strictly rank-deterministic (uses only tokens + dsp_conf_bias + fixed per-tp_ws hardware constants). */
        if (iter_rounds_on && max_k > sub_sz && all_toks.size() == sub_sz) {
            for (uint32_t rd = 2u; rd <= 3u && all_toks.size() < max_k; ++rd) {
                const uint32_t hoff = static_cast<uint32_t>(all_toks.size());
                if (hoff + 1u > kDsparkMaxBlk) break;
                bool want_next = fixed_k;
                if (!fixed_k && dsp_has_conf) {
                    float surv = 1.0f;
                    for (float rc : all_confs) surv *= cal_prob(rc);
                    const float min_surv = (rd == 2u) ? 0.35f : 0.28f;
                    const float last_p   = cal_prob(all_confs.back());
                    want_next = (surv >= min_surv && last_p >= 0.65f);
                }
                if (!want_next) break;
                const uint32_t nr = std::min<uint32_t>(max_k - hoff, sub_sz);
                if (!dspark_propose_window(e, anchor_tok, all_toks.data(), hoff, pos, nr, toks_r, confs_r)) return false;
                all_toks.insert(all_toks.end(), toks_r.begin(), toks_r.end());
                all_confs.insert(all_confs.end(), confs_r.begin(), confs_r.end());
                ++n_rounds;
            }
        }

        const uint32_t n_tot = static_cast<uint32_t>(all_toks.size());
        uint32_t keep_k = n_tot;
        if (dsp_conf_explicit && dsp_has_conf && dsp_conf_thresh > 0.0f) {
            keep_k = 1u;
            for (uint32_t s = 1u; s < n_tot; ++s) {
                if (all_confs[s] < dsp_conf_thresh) break;
                keep_k = s + 1u;
            }
        } else if (!fixed_k && dsp_has_conf) {
            /* Exact Calibrated Dinkelbach Optimal Prefix Trimming over m = 1..n_tot! */
            const float t_draft_paid = static_cast<float>(n_rounds) * dsp_draft_ms_ema;
            float best_rate = -1.0f;
            uint32_t best_m = 1u;
            float surv = 1.0f;
            float exp_emit = 1.0f;
            for (uint32_t m = 1u; m <= n_tot; ++m) {
                surv *= cal_prob(all_confs[m - 1u]);
                exp_emit += surv;
                const float t_tot = t_draft_paid + dsp_ver_base_ms + dsp_ver_slope_ms * eff_u(1u + m);
                const float rate  = exp_emit / std::max(0.1f, t_tot);
                if (rate > best_rate) {
                    best_rate = rate;
                    best_m = m;
                }
            }
            keep_k = best_m;
        }

        out_draft.assign(all_toks.begin(), all_toks.begin() + static_cast<std::ptrdiff_t>(keep_k));
        dsp_last_k = std::min<uint32_t>(keep_k, 16u);
        for (uint32_t i = 0u; i < dsp_last_k; ++i) dsp_last_confs[i] = all_confs[i];
        invalidate_fp8_x_cache(e);
        return !out_draft.empty();
    }

    bool propose_spec(be_engine* e, int32_t anchor_tok, uint32_t pos, uint32_t K, std::vector<int32_t>& out_draft) {
        return dspark_propose(e, anchor_tok, pos, K, out_draft);
    }

    /* Save 40-layer SWA-128 slots [pos .. pos+W-1] & Engram 3-token history before verify (< 2 us!). */
    void save_verify_snapshot(be_engine* e, uint32_t pos, uint32_t W) {
        using namespace bloodengine::spark::ds41;
        if (!e || !d_swa_snap || W == 0u || W > kVerifyMaxRows) return;
        Ds41SwaRingPtrs ptrs{};
        const uint32_t nl = std::min<uint32_t>(num_layers, static_cast<uint32_t>(kNumLayers));
        for (uint32_t li = 0u; li < nl; ++li) ptrs.ring[li] = layers[li].d_swa_ring;
        bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(nl, W), dim3(64), 0, k_ds41_swa_ring_snapshot_batch, 
            ptrs, d_swa_snap, static_cast<int>(nl), static_cast<int>(pos), 0, static_cast<int>(W),
            static_cast<int>(kVerifyMaxRows), /*restore=*/0);
        e->cur_launches++;
        verify_saved_prev3[0] = engram_hist_prev3[0];
        verify_saved_prev3[1] = engram_hist_prev3[1];
        verify_saved_prev3[2] = engram_hist_prev3[2];
    }

    /* < 0.01 ms Zero-Replay Target Rollback on Draft Rejection (ZERO forward replay, 0-ULP exact!).
     * Restores: (1) 40-layer SWA-128 rejected slots, (2) KV pools [0..3] comp_len/has_carry + exact F32
     * ratio=2 carry from row `acc` when new_pos is odd, (3) 3-token Engram rolling history. */
    void rollback_state(be_engine* e, uint32_t pos, uint32_t W, uint32_t acc, const int32_t* verify_in) {
        using namespace bloodengine::spark::ds41;
        if (!e || W == 0u || acc + 1u >= W) return;

        const uint32_t n_acc   = acc + 1u;
        const uint32_t n_rej   = W - n_acc;
        const uint32_t new_pos = pos + n_acc;

        /* 1. Restore rejected SWA-128 slots [pos + n_acc .. pos + W - 1] across all 40 layers (1 launch!) */
        if (d_swa_snap != nullptr && n_rej > 0u) {
            Ds41SwaRingPtrs ptrs{};
            const uint32_t nl = std::min<uint32_t>(num_layers, static_cast<uint32_t>(kNumLayers));
            for (uint32_t li = 0u; li < nl; ++li) ptrs.ring[li] = layers[li].d_swa_ring;
            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(nl, n_rej), dim3(64), 0, k_ds41_swa_ring_snapshot_batch, 
                ptrs, d_swa_snap, static_cast<int>(nl), static_cast<int>(pos),
                static_cast<int>(n_acc), static_cast<int>(n_rej),
                static_cast<int>(kVerifyMaxRows), /*restore=*/1);
            e->cur_launches++;
        }

        /* 2. Roll back KV compressor pools & restore exact ratio=2 odd carry from row `acc` (1 launch!) */
        for (int s = 0; s < kNumKvSources; ++s) {
            KvPool& kp = kv_pools[s];
            if (kp.ratio == 2) {
                kp.comp_len  = std::min<uint32_t>(kp.cap, new_pos / 2u);
                kp.has_carry = (new_pos & 1u);
            } else {
                kp.comp_len  = std::min<uint32_t>(kp.cap, new_pos);
                kp.has_carry = 0u;
            }
        }
        if ((new_pos & 1u) != 0u) {
            Ds41Ratio2CarryPtrs r2{};
            for (int s = 0; s < 3; ++s) {
                r2.carry_ckv[s]   = kv_pools[s].d_carry_ckv;
                r2.carry_cgate[s] = kv_pools[s].d_carry_cgate;
                r2.carry_pos[s]   = kv_pools[s].d_carry_pos;
                r2.saved_ckv[s]   = d_verify_ckv_save[s];
                r2.saved_cgate[s] = d_verify_cgate_save[s];
            }
            bloodengine::spark::ds41_rt::ds41_rt_pdl(e->stream, dim3(3), dim3(256), 0, k_ds41_restore_ratio2_carry, 
                r2, static_cast<int>(acc), static_cast<int>(new_pos - 1u));
            e->cur_launches++;
        }

        /* 3. Reconstruct exact 3-token Engram rolling history from saved_prev3 + verify_in[0..acc] */
        if (engram_active && verify_in != nullptr) {
            if (n_acc >= 3u) {
                engram_hist_prev3[0] = verify_in[n_acc - 3u];
                engram_hist_prev3[1] = verify_in[n_acc - 2u];
                engram_hist_prev3[2] = verify_in[n_acc - 1u];
            } else if (n_acc == 2u) {
                engram_hist_prev3[0] = verify_saved_prev3[2];
                engram_hist_prev3[1] = verify_in[0];
                engram_hist_prev3[2] = verify_in[1];
            } else {
                engram_hist_prev3[0] = verify_saved_prev3[1];
                engram_hist_prev3[1] = verify_saved_prev3[2];
                engram_hist_prev3[2] = verify_in[0];
            }
        }
    }

    /* 0-ULP Greedy Verify + <0.1ms Zero-Replay Rollback + Target Tap Commit! */
    bool dspark_verify_and_commit(
        be_engine* e, int32_t anchor_tok, uint32_t pos,
        const std::vector<int32_t>& draft, int32_t eos_token_id,
        int32_t* out_emitted, uint32_t max_emit,
        uint32_t& out_n_emit, uint32_t& out_acc, int32_t& out_bonus)
    {
        using namespace bloodengine::spark::ds41_rt;
        out_n_emit = 0u;
        out_acc    = 0u;
        out_bonus  = anchor_tok;
        if (!e || !dspark_loaded || draft.empty()) return false;

        const uint32_t kd = static_cast<uint32_t>(draft.size());
        const uint32_t W  = kd + 1u;
        if (W > kVerifyMaxRows) return false;

        int32_t verify_in[kVerifyMaxRows]{};
        verify_in[0] = anchor_tok;
        for (uint32_t j = 0u; j < kd; ++j) verify_in[j + 1u] = draft[j];

        /* 1. Save SWA-128 slots & Engram history (< 2 us) */
        save_verify_snapshot(e, pos, W);

        /* 2. Run Wave 10D M=2..8 verify CUDA Graph (compute_logits=false -> exact d_x_norm_bf16[0..W-1]) */
        cudaMemcpyAsync(e->d_tok_in, verify_in, static_cast<size_t>(W) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, e->stream);
        if (!forward_rows(e, e->d_tok_in, verify_in, W, pos, nullptr, /*compute_logits=*/false)) {
            return false;
        }
        dsp_last_cap_verify = !graph_replayed;

        /* 3. Exact 0-ULP BF16->F32 + shared run_lm_head_argmax(W) (matches AR M=1 bit-for-bit!) */
        const size_t WD = static_cast<size_t>(W) * hidden_size;
        float* head_in  = (e->d_norm != nullptr) ? e->d_norm : d_branch_f32;
        k_eng_bf16_to_f32<<<static_cast<unsigned>((WD + 255ULL) / 256ULL), 256, 0, e->stream>>>(
            d_x_norm_bf16, head_in, WD);
        e->cur_launches++;
        invalidate_fp8_x_cache(e);
        ensure_ds41_cert_head(e);
        e->prof_mark(be_engine::PB_LM_HEAD);
        run_lm_head_argmax(e, head_in, W);

        int32_t preds[kVerifyMaxRows]{};
        cudaMemcpyAsync(preds, e->d_argmax, static_cast<size_t>(W) * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, e->stream);
        cudaStreamSynchronize(e->stream);
        if (!check_roce_synced(e, "ds41_dspark_verify_sync")) return false;

        /* 4. Exact greedy acceptance check */
        uint32_t acc = 0u;
        bool hit_eos_acc = false;
        int32_t bonus = preds[0];
        for (uint32_t j = 0u; j <= kd; ++j) {
            const int32_t p = preds[j];
            if (j < kd && p == draft[j]) {
                ++acc;
                if (out_n_emit < max_emit) out_emitted[out_n_emit++] = p;
                if (e->is_eos(p, eos_token_id)) {
                    bonus = p;
                    hit_eos_acc = true;
                    break;
                }
            } else {
                bonus = p;
                if (out_n_emit < max_emit) out_emitted[out_n_emit++] = p;
                break;
            }
        }
        out_acc   = acc;
        out_bonus = bonus;

        /* 5. < 0.01 ms Zero-Replay Rollback on rejection + Commit accepted target taps to d_dsp_win */
        const uint32_t commit_n = hit_eos_acc ? acc : (acc + 1u);
        if (commit_n < W && commit_n > 0u) {
            rollback_state(e, pos, W, commit_n - 1u, verify_in);
        }
        if (commit_n > 0u) {
            dspark_commit_taps(e, pos, commit_n);
        }
        return true;
    }

    bool verify_and_commit(
        be_engine* e, int32_t anchor_tok, uint32_t pos,
        const std::vector<int32_t>& draft, int32_t eos_token_id,
        int32_t* out_emitted, uint32_t max_emit,
        uint32_t& out_n_emit, uint32_t& out_acc, int32_t& out_bonus)
    {
        return dspark_verify_and_commit(
            e, anchor_tok, pos, draft, eos_token_id,
            out_emitted, max_emit, out_n_emit, out_acc, out_bonus);
    }

    /* Rule-0 Adaptive Depth Controller (Dinkelbach fractional programming, NEVER hard-capped on adaptive!).
     * Strictly rank-deterministic across all TP ranks (no wall-clock drift on TP > 1!). */
    uint32_t dspark_choose_k(be_engine* e, uint32_t max_k) noexcept {
        if (max_k == 0u) return 0u;
        const uint32_t k_lim = std::min<uint32_t>(max_k, kVerifyMaxRows - 1u); /* up to 15 in W=16 Verify Graph! */
        if (e && e->opts.draft_k > 0u) {
            return std::min<uint32_t>(e->opts.draft_k, k_lim);
        }
        if (dsp_cur_k == 0u && dsp_zero_steps >= 6u) {
            dsp_zero_steps = 0u;
            dsp_cur_k = std::min<uint32_t>(k_lim, 5u);
            return dsp_cur_k;
        }
        auto eff_u = [](uint32_t rows) noexcept -> float {
            if (rows <= 1u) return 0.0f;
            return (64.0f * (1.0f - powf(378.0f / 384.0f, static_cast<float>(rows))) - 1.0f) * 0.78f;
        };
        float best_rate = 1.0f / std::max(0.1f, dsp_ver_base_ms);
        uint32_t best_k = 0u;
        float surv = 1.0f;
        float exp_emit = 1.0f;
        for (uint32_t k = 1u; k <= k_lim; ++k) {
            surv *= dsp_q_ema[k];
            exp_emit += surv;
            const uint32_t n_rds = (k + 4u) / 5u;
            const float t_tot = static_cast<float>(n_rds) * dsp_draft_ms_ema +
                                dsp_ver_base_ms + dsp_ver_slope_ms * eff_u(1u + k);
            const float rate  = exp_emit / std::max(0.1f, t_tot);
            if (rate > best_rate) {
                best_rate = rate;
                best_k = k;
            }
        }
        /* Always allow Round 2/3 iterative expansion when Round-1 confidence is strong (dspark_propose trims via Dinkelbach!) */
        if (best_k > 0u && dsp_has_conf) {
            best_k = std::max<uint32_t>(best_k, std::min<uint32_t>(k_lim, 15u));
        } else if (best_k == 0u && dsp_q_ema[1] >= 0.25f && k_lim >= 3u) {
            best_k = std::min<uint32_t>(k_lim, dsp_block_size);
        }
        dsp_cur_k = best_k;
        if (best_k == 0u) ++dsp_zero_steps;
        else dsp_zero_steps = 0u;
        return best_k;
    }

    void dsp_observe_step(uint32_t k_sent, uint32_t n_acc, float draft_ms, float ver_ms,
                          bool skip_draft_tm = false, bool skip_ver_tm = false) noexcept {
        /* Only update wall-clock latency EMAs on TP=1; TP>1 keeps exact rank-deterministic hardware timings! */
        if (tp_ws <= 1u) {
            if (!skip_ver_tm && ver_ms > 0.05f && ver_ms < 500.0f) {
                const uint32_t rows = 1u + k_sent;
                if (rows <= 1u) {
                    dsp_ver_base_ms = 0.85f * dsp_ver_base_ms + 0.15f * ver_ms;
                } else {
                    const float u = std::max(0.5f, (64.0f * (1.0f - powf(378.0f / 384.0f, static_cast<float>(rows))) - 1.0f) * 0.78f);
                    const float sl = std::max(0.05f, std::min(dsp_ver_base_ms * 0.35f, (ver_ms - dsp_ver_base_ms) / u));
                    dsp_ver_slope_ms = 0.85f * dsp_ver_slope_ms + 0.15f * sl;
                }
            }
            if (!skip_draft_tm && k_sent > 0u && draft_ms > 0.05f && draft_ms < 200.0f) {
                dsp_draft_ms_ema = 0.85f * dsp_draft_ms_ema + 0.15f * draft_ms;
            }
        }
        if (k_sent == 0u) return;
        constexpr float kAlpha = 0.25f;
        const uint32_t k_obs = std::min<uint32_t>(k_sent, 15u);
        for (uint32_t j = 1u; j <= std::min<uint32_t>(n_acc, k_obs); ++j) {
            dsp_q_ema[j] = (1.0f - kAlpha) * dsp_q_ema[j] + kAlpha * 1.0f;
        }
        if (n_acc < k_obs) {
            dsp_q_ema[n_acc + 1u] = (1.0f - kAlpha) * dsp_q_ema[n_acc + 1u] + kAlpha * 0.0f;
        } else if (n_acc == k_obs && k_obs < 15u) {
            dsp_q_ema[k_obs + 1u] = std::min(0.95f, dsp_q_ema[k_obs + 1u] + 0.10f);
        }
        /* Online logistic confidence calibration (100% token-driven, rank-deterministic!):
         * updates `dsp_conf_bias` on every observed accepted/first-rejected token via SGD on BCE loss! */
        if (dsp_has_conf && dsp_last_k > 0u) {
            const uint32_t n_cal = std::min<uint32_t>(dsp_last_k, std::min<uint32_t>(k_obs, n_acc + 1u));
            float grad = 0.0f;
            for (uint32_t i = 0u; i < n_cal; ++i) {
                const float c = std::max(0.002f, std::min(0.998f, dsp_last_confs[i]));
                const float z = logf(c / (1.0f - c)) + dsp_conf_bias;
                const float p = 1.0f / (1.0f + expf(-z));
                const float y = (i < n_acc) ? 1.0f : 0.0f;
                grad += (y - p);
            }
            dsp_conf_bias = std::max(-2.5f, std::min(2.5f, dsp_conf_bias + 0.08f * grad));
        }
    }

    /* Complete single-call SpecDec step for spark_engine.cu (15-line hook, 0-ULP greedy AR parity!). */
    bool dspark_step(
        be_engine* e, int32_t anchor_tok, uint32_t pos, uint32_t max_emit, int32_t eos_token_id,
        int32_t* out_emitted, uint32_t& out_n_emit, uint32_t& out_drafted, uint32_t& out_accepted, int32_t& out_bonus,
        const std::vector<int32_t>* history = nullptr)
    {
        out_n_emit   = 0u;
        out_drafted  = 0u;
        out_accepted = 0u;
        out_bonus    = anchor_tok;
        if (!e || !dspark_loaded || max_emit == 0u) return false;

        const uint32_t k_avail = (max_emit > 1u) ? (max_emit - 1u) : 0u;

        /* Self-contained rank-deterministic SkeletonSam (4-gram/3-gram + Multi-Occurrence Diff-Stopping +
         * Gap-Skeleton Diff-Stopping for Code/JSON/Multi-Turn, < 5 us host scan, 0 GPU cost, 0-ULP exact!) */
        auto sam_probe = [](const std::vector<int32_t>& hist, const int32_t* extra, size_t extra_len,
                            size_t max_k, std::vector<int32_t>& out, bool standalone) -> bool {
            out.clear();
            const size_t n = hist.size();
            const size_t vlen = n + extra_len;
            if (vlen < 8u || max_k == 0u) return false;
            auto at_v = [&](size_t idx) noexcept -> int32_t {
                return (idx < n) ? hist[idx] : extra[idx - n];
            };
            const size_t vtail    = vlen - 1u;
            const size_t hist_end = (extra_len == 0u) ? (n - 1u) : n;
            const size_t stop_p   = (extra_len == 0u) ? (n - 2u) : (n - 1u);
            const size_t scan_lo  = (stop_p > 8192u) ? (stop_p - 8192u) : 3u;
            const int32_t t0 = at_v(vtail), t1 = at_v(vtail - 1u), t2 = at_v(vtail - 2u), t3 = at_v(vtail - 3u);

            /* 1. Exact 4-gram backwards scan with multi-occurrence diff-stopping */
            size_t best_p = 0u, prev_p = 0u, best_len = 0u;
            size_t cand_p[4]{}, cand_l[4]{};
            int nc = 0;
            for (size_t p = stop_p; p-- > scan_lo && nc < 4; ) {
                if (hist[p] == t0 && hist[p - 1u] == t1 && hist[p - 2u] == t2 && hist[p - 3u] == t3) {
                    size_t ml = 4u;
                    while (ml < 64u && p >= ml && vtail >= ml && hist[p - ml] == at_v(vtail - ml)) ++ml;
                    cand_p[nc] = p;
                    cand_l[nc] = ml;
                    ++nc;
                }
            }
            if (nc > 0) {
                for (int c = 0; c < nc; ++c) {
                    if (cand_l[c] > best_len || (cand_l[c] == best_len && cand_p[c] > best_p)) {
                        best_len = cand_l[c];
                        best_p   = cand_p[c];
                    }
                }
                if (nc >= 2) {
                    size_t second_l = 0u;
                    for (int c = 0; c < nc; ++c) {
                        if (cand_p[c] == best_p) continue;
                        if (cand_l[c] > second_l) second_l = cand_l[c];
                        if (cand_p[c] > prev_p)   prev_p   = cand_p[c];
                    }
                    if (prev_p > 0u && !(best_len >= 16u && second_l * 2u < best_len)) {
                        const size_t lim = std::min(max_k, hist_end - 1u - best_p);
                        size_t dl = 0u;
                        while (dl < lim && (prev_p + 1u + dl) < hist_end &&
                               hist[best_p + 1u + dl] == hist[prev_p + 1u + dl]) ++dl;
                        if (dl >= (standalone ? 3u : 1u)) {
                            out.assign(hist.begin() + static_cast<std::ptrdiff_t>(best_p + 1u),
                                       hist.begin() + static_cast<std::ptrdiff_t>(best_p + 1u + dl));
                            return true;
                        }
                    }
                }
                const size_t min_req = 4u;
                if (best_len >= min_req) {
                    size_t cap = max_k;
                    if (best_len <= 4u)      cap = std::min<size_t>(max_k, 2u);
                    else if (best_len == 5u) cap = std::min<size_t>(max_k, 4u);
                    else if (best_len <= 9u) cap = std::min<size_t>(max_k, best_len + 2u);
                    const size_t avail = std::min(cap, hist_end - 1u - best_p);
                    if (avail >= (standalone ? 3u : 1u)) {
                        out.assign(hist.begin() + static_cast<std::ptrdiff_t>(best_p + 1u),
                                   hist.begin() + static_cast<std::ptrdiff_t>(best_p + 1u + avail));
                        return true;
                    }
                }
            }

            /* 2. Gap-Skeleton Diff-Stopping (2-token prefix + variable gap 1..16 + anchor: JSON keys & code!) */
            if (vtail >= 20u) {
                const size_t g_lo = (stop_p > 2048u) ? (stop_p - 2048u) : 20u;
                size_t best_gp = 0u, best_gl = 0u;
                for (size_t g = 1u; g <= 16u; ++g) {
                    const int32_t p1 = at_v(vtail - g - 1u);
                    const int32_t p2 = at_v(vtail - g - 2u);
                    size_t r1 = 0u, r2 = 0u;
                    for (size_t p = stop_p; p-- > g_lo; ) {
                        if (hist[p] == t0 && p >= g + 2u && hist[p - g - 1u] == p1 && hist[p - g - 2u] == p2) {
                            if (r1 == 0u) r1 = p;
                            else { r2 = p; break; }
                        }
                    }
                    if (r1 > 0u && r2 > 0u) {
                        const size_t lim = std::min(max_k, hist_end - 1u - r1);
                        size_t dl = 0u;
                        while (dl < lim && (r2 + 1u + dl) < hist_end &&
                               hist[r1 + 1u + dl] == hist[r2 + 1u + dl]) ++dl;
                        if (dl > best_gl) { best_gl = dl; best_gp = r1; }
                    }
                }
                if (best_gp > 0u && best_gl >= (standalone ? 3u : 1u)) {
                    out.assign(hist.begin() + static_cast<std::ptrdiff_t>(best_gp + 1u),
                               hist.begin() + static_cast<std::ptrdiff_t>(best_gp + 1u + best_gl));
                    return true;
                }
            }

            /* 3. Baker Parameterized Renaming (bijective alpha-renaming over last 8 tokens -> catches
             *    repeated code/JSON blocks where variable/field identifiers change consistently!) */
            if (vtail >= 16u) {
                constexpr size_t kWin = 8u;
                const size_t b_lo = (stop_p > 2048u) ? (stop_p - 2048u) : kWin;
                for (size_t p = stop_p; p-- > b_lo; ) {
                    if (hist[p] != t0) continue;
                    int32_t m_src[kWin]{}, m_dst[kWin]{};
                    size_t n_map = 0u;
                    size_t n_exact = 0u;
                    bool ok_p = true;
                    for (size_t k = 0u; k < kWin; ++k) {
                        const int32_t a = hist[p - k];
                        const int32_t b = at_v(vtail - k);
                        if (a == b) ++n_exact;
                        bool found_a = false;
                        for (size_t j = 0u; j < n_map; ++j) {
                            if (m_src[j] == a) {
                                if (m_dst[j] != b) ok_p = false;
                                found_a = true;
                                break;
                            }
                            if (m_dst[j] == b) { ok_p = false; break; }
                        }
                        if (!ok_p) break;
                        if (!found_a) { m_src[n_map] = a; m_dst[n_map] = b; ++n_map; }
                    }
                    if (ok_p && n_exact >= 5u && n_exact < kWin) {
                        const size_t lim = std::min<size_t>(max_k, std::min<size_t>(6u, hist_end - 1u - p));
                        if (lim >= (standalone ? 3u : 1u)) {
                            out.reserve(lim);
                            for (size_t d = 0u; d < lim; ++d) {
                                const int32_t src_t = hist[p + 1u + d];
                                int32_t dst_t = src_t;
                                for (size_t j = 0u; j < n_map; ++j) {
                                    if (m_src[j] == src_t) { dst_t = m_dst[j]; break; }
                                }
                                out.push_back(dst_t);
                            }
                            return true;
                        }
                    }
                }
            }
            return false;
        };

        /* Text the chat already holds is checked as it stands, without running the drafter. The choice
         * depends on tokens alone, so all ranks agree. `history` must end with the anchor token. */
        const bool has_valid_hist = (copy_rows > 0u && history != nullptr &&
                                     history->size() == static_cast<size_t>(pos) + 1u &&
                                     history->back() == anchor_tok);
        if (has_valid_hist) {
            std::vector<int32_t> copied;
            const bool from_copy = copy_draft.propose(*history, copy_rows, k_avail, copied);
            const size_t sam_lim = std::min<size_t>(k_avail, static_cast<size_t>(copy_rows) - 1u);
            const bool from_sam  = !from_copy && sam_probe(*history, nullptr, 0u, sam_lim, copied, true);
            if (from_copy || from_sam) {
                /* The drafter reads its window of the last rows here; without it that window starts empty. */
                dspark_sync_win_from_taps(e, pos);
                e->prof_mark(be_engine::PB_VERIFY);
                const bool ok = dspark_verify_and_commit(
                    e, anchor_tok, pos, copied, eos_token_id,
                    out_emitted, max_emit, out_n_emit, out_accepted, out_bonus);
                e->prof_mark(be_engine::PB_NONE);
                if (!ok) return false;
                out_drafted = static_cast<uint32_t>(copied.size());
                if (from_copy) copy_draft.observe(out_accepted);
                return true;
            }
        }

        const uint32_t K       = dspark_choose_k(e, k_avail);

        std::vector<int32_t> draft;
        const bool had_synced_win = (pos == 0u || dsp_win_last_pos >= static_cast<int32_t>(pos) - 1);
        e->prof_mark(be_engine::PB_DRAFT);
        auto t0 = std::chrono::steady_clock::now();
        if (K > 0u && dspark_propose(e, anchor_tok, pos, K, draft) && !draft.empty()) {
            const uint32_t dsp_k = static_cast<uint32_t>(draft.size());
            /* Chain SkeletonSam suffix onto DSpark's draft up to W=16 in the SAME verify CUDA Graph (0 GPU cost!) */
            if (has_valid_hist && draft.size() < std::min<size_t>(k_avail, static_cast<size_t>(copy_rows) - 1u)) {
                std::vector<int32_t> tail;
                const size_t room = std::min<size_t>(k_avail, static_cast<size_t>(copy_rows) - 1u) - draft.size();
                if (sam_probe(*history, draft.data(), draft.size(), room, tail, false) && !tail.empty()) {
                    draft.insert(draft.end(), tail.begin(), tail.end());
                }
            }
            const float draft_ms = static_cast<float>(
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            e->prof_mark(be_engine::PB_VERIFY);
            auto t1 = std::chrono::steady_clock::now();
            if (!dspark_verify_and_commit(
                    e, anchor_tok, pos, draft, eos_token_id,
                    out_emitted, max_emit, out_n_emit, out_accepted, out_bonus)) {
                e->prof_mark(be_engine::PB_NONE);
                return false;
            }
            const float ver_ms = static_cast<float>(
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count());
            e->prof_mark(be_engine::PB_NONE);
            out_drafted = static_cast<uint32_t>(draft.size());
            dsp_observe_step(dsp_k, std::min(out_accepted, dsp_k), draft_ms, ver_ms,
                             dsp_last_cap_draft || !had_synced_win, dsp_last_cap_verify);
            return true;
        }
        e->prof_mark(be_engine::PB_NONE);
        if (!check_roce_synced(e, "ds41_dspark_propose_check")) return false;

        /* Clean 1-token AR fallback when K == 0 or near context/max_tokens boundary */
        auto t1 = std::chrono::steady_clock::now();
        cudaMemcpyAsync(e->d_tok_in, &anchor_tok, sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
        if (!forward_rows(e, e->d_tok_in, &anchor_tok, 1u, pos, nullptr, /*compute_logits=*/true)) {
            return false;
        }
        int32_t nxt = 0;
        cudaMemcpyAsync(&nxt, e->d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream);
        cudaStreamSynchronize(e->stream);
        if (!check_roce_synced(e, "ds41_dspark_ar_sync")) return false;
        const float ar_ms = static_cast<float>(
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count());
        dspark_commit_taps(e, pos, 1u);
        dsp_observe_step(0u, 0u, 0.0f, ar_ms);
        out_emitted[0] = nxt;
        out_n_emit     = 1u;
        out_bonus      = nxt;
        return true;
    }
};

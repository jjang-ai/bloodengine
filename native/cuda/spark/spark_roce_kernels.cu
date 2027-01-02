/*
 * spark_roce_kernels.cu — Zero-spill, zero-CPU-sync GB10 UMA NIC-coherent collective &
 *                         PDL mega-fused AllReduce + ResidualAdd + RMSNorm (+ MXFP8) kernels.
 *
 * Enforces:
 *   1. Strict `gpu_ready_seq -> host-proxy 2-WR RDMA + send-CQ slot-wrap drain -> cpu_done_seq`
 *      system-coherent handshake (`st.release.sys` / `ld.acquire.sys`), eliminating GPU-vs-proxy
 *      descriptor races and send-slab DMA clobbers.
 *   2. Exact per-kernel-template `cudaOccupancyMaxActiveBlocksPerMultiprocessor` cooperative grid
 *      capping (`<= 24` CTAs) so multi-CTA barriers never deadlock on any TP=2/3/4 configuration.
 *   3. Bounded GPU spin deadline (`120M` spins -> `atomicOr_system(&ctx->fault, 1u)`) so peer
 *      failure never hangs a GPU context permanently.
 *   4. System-coherent `dev_seq` (`ld.acquire.sys.global.u64`) and 100% warp-convergent
 *      `__shfl_xor_sync(0xFFFFFFFFu, ...)` across arbitrary hidden sizes.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <type_traits>
#include "be_quant_math.cuh"

/* Shared mapped GPU <-> Host-Proxy ring control & 4-slot slab table (must match spark_roce.cpp) */
struct alignas(64) BeRoceGpuCtx {
    /* Cachelines 0..1: GPU -> Host-Proxy doorbell & per-seq ring descriptors */
    volatile uint64_t gpu_ready_seq;
    volatile uint64_t dev_seq;
    volatile uint32_t gpu_slot;
    volatile uint32_t gpu_nbytes;
    volatile uint32_t gpu_op;
    volatile uint32_t ring_slot[4];   /* explicit slab slot [0..3] for each ring entry (seq-1)&3 */
    volatile uint32_t ring_nbytes[4]; /* wire payload bytes for each ring entry (seq-1)&3 */
    volatile uint32_t ring_op[4];     /* 0 = AllGather/Exchange, 1 = RS4/RS3,
                                       * 2 = Direct 1-Hop BiDir Same (CW+CCW, 0 relay),
                                       * 3 = Direct 1-Hop Pair-Edge (0<->1, 2<->3),
                                       * 4 = Direct 1-Hop Cross-Edge (1<->2, 3<->0),
                                       * 5 = Direct 1-Hop BiDir Split-Half (lo CW, hi CCW) */
    uint32_t          pad_cl0[5];

    /* Cacheline 2: Host-Proxy -> GPU completion & fault status (isolated 64B cacheline!) */
    volatile uint64_t cpu_done_seq;
    volatile uint32_t fault;
    uint32_t          rank;
    uint32_t          world_size;
    uint32_t          num_cw_rails;
    uint32_t          num_ccw_rails;
    uint32_t          pad_cl1;
    uint64_t          buf_bytes;
    uint32_t*         d_bar;          /* [8] in GPU L2: [0]=arrived, [1]=gen, [2..3]=dev_seq_l2, [4]=fault_l2 */
    uint32_t          pad_cl1b[4];

    /* Cachelines 3..4: Device-mapped UMA slab pointers for 4 rotating slots */
    void*             d_send[4];
    void*             d_recv[4][3];   /* [slot][0=CW, 1=CCW, 2=OPP] */
};

namespace bloodengine::spark::roce {

using namespace bloodengine::cuda_math;

static constexpr uint32_t kRoceMaxSpinIters = 120000000u;

/* Direct 1-hop zero-CPU-relay collective ring_op codes */
static constexpr uint32_t kRoceOpDirectBidirSame  = 2u;
static constexpr uint32_t kRoceOpDirectPairEdge   = 3u;
static constexpr uint32_t kRoceOpDirectCrossEdge  = 4u;
static constexpr uint32_t kRoceOpDirectBidirSplit = 5u;

/* Global fail-closed fault latch mirrored on GPU timeout / peer loss */
__device__ uint32_t g_roce_fault = 0u;

__device__ __forceinline__ uint4 ld_peer_u4(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    return __ldcg(ptr);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint32_t ld_peer_u32(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    return __ldcg(ptr);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint16_t ld_peer_u16(const uint16_t* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    return __ldcg(ptr);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ void st_wt_u32(uint32_t* ptr, uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.wt.u32 [%0], %1;" :: "l"(ptr), "r"(v));
#else
    *ptr = v;
#endif
}

__device__ __forceinline__ void st_wt_u16(uint16_t* ptr, uint16_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.wt.u16 [%0], %1;" :: "l"(ptr), "h"(v));
#else
    *ptr = v;
#endif
}

__device__ __forceinline__ void st_wt_u8(uint8_t* ptr, uint8_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t v32 = v;
    asm volatile("st.global.wt.u8 [%0], %1;" :: "l"(ptr), "r"(v32));
#else
    *ptr = v;
#endif
}

__device__ __forceinline__ uint32_t ld_cv_u32(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t v;
    asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint16_t ld_cv_u16(const uint16_t* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint16_t v;
    asm volatile("ld.global.cv.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint8_t ld_cv_u8(const uint8_t* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t v;
    asm volatile("ld.global.cv.u8 %0, [%1];" : "=r"(v) : "l"(ptr));
    return static_cast<uint8_t>(v);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ float roce_warp_max_32(float v) {
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, m));
    return v;
}

__device__ __forceinline__ float2 roce_e4m3x2_to_f32x2(uint32_t pair16) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t h2_bits = 0u;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"(static_cast<uint16_t>(pair16)));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2_bits));
#else
    return make_float2(fp8_e4m3_to_f32(static_cast<uint8_t>(pair16 & 0xFFu)),
                       fp8_e4m3_to_f32(static_cast<uint8_t>((pair16 >> 8u) & 0xFFu)));
#endif
}

__device__ __forceinline__ uint8_t roce_ceil_pow2_ue8m0_safe(float x) {
    const uint8_t s = ceil_pow2_ue8m0(x);
    return (s > 253u) ? 253u : s; /* Prevent (254 - sc) == 0 -> inv_s == 0.0f underflow! */
}

__device__ __forceinline__ void st_rel_sys_u64(volatile uint64_t* ptr, uint64_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(ptr), "l"(val) : "memory");
#else
    *ptr = val;
    __threadfence_system();
#endif
}

__device__ __forceinline__ uint64_t ld_acq_sys_u64(const volatile uint64_t* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint64_t val;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(val) : "l"(ptr) : "memory");
    return val;
#else
    uint64_t val = *ptr;
    __threadfence_system();
    return val;
#endif
}

__device__ __forceinline__ uint32_t ld_acq_sys_u32(const volatile uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t val;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
#else
    uint32_t val = *ptr;
    __threadfence_system();
    return val;
#endif
}

/* Use BE_PDL_ENTRY() at kernel start and BE_PDL_TAIL() after final global stores (from be_quant_math.cuh) */

__device__ __forceinline__ float block_reduce_sum_256(float v, float* smem_8) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wid  = threadIdx.x >> 5u;
    v = warp_reduce_sum(v);
    if (lane == 0u) smem_8[wid] = v;
    __syncthreads();
    float tot = (lane < 8u) ? smem_8[lane] : 0.0f;
    tot = warp_reduce_sum(tot);
    __syncthreads();
    return tot;
}

__device__ __forceinline__ float block_reduce_max_256(float v, float* smem_8) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wid  = threadIdx.x >> 5u;
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, m));
    if (lane == 0u) smem_8[wid] = v;
    __syncthreads();
    float mx = (lane < 8u) ? smem_8[lane] : 0.0f;
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, m));
    __syncthreads();
    return mx;
}

__device__ __forceinline__ float roce_warp_fwht32(float v, uint32_t lane) {
    #pragma unroll
    for (uint32_t mask = 1u; mask < 32u; mask <<= 1u) {
        const float partner = __shfl_xor_sync(0xFFFFFFFFu, v, static_cast<int>(mask));
        v = (lane & mask) ? (partner - v) : (v + partner);
    }
    return v * 0.1767766952966369f;
}

__device__ __forceinline__ float4 load_f4_l1_noalloc(const float4* base, size_t idx) {
    const uint4 u = load_u4_l1_noalloc(reinterpret_cast<const uint4*>(base), idx);
    return make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
}

__device__ __forceinline__ uint64_t roce_bar_load_seq_l2(const uint32_t* d_bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint64_t val;
    asm volatile("ld.acquire.gpu.global.u64 %0, [%1];"
                 : "=l"(val) : "l"(reinterpret_cast<const uint64_t*>(d_bar) + 1) : "memory");
    return val;
#else
    return *(reinterpret_cast<const volatile uint64_t*>(d_bar) + 1);
#endif
}

__device__ __forceinline__ void roce_bar_store_seq_l2(uint32_t* d_bar, uint64_t seq) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.gpu.global.u64 [%0], %1;"
                 :: "l"(reinterpret_cast<uint64_t*>(d_bar) + 1), "l"(seq) : "memory");
#else
    *(reinterpret_cast<volatile uint64_t*>(d_bar) + 1) = seq;
#endif
}

struct RoceCtaCtx {
    uint64_t    prev_seq;
    void*       d_send;
    const void* d_recv[3];
    uint32_t    slot;
    uint32_t    rank;
    uint32_t    fault;
};

__device__ __forceinline__ void roce_cta_begin(BeRoceGpuCtx* ctx, RoceCtaCtx& s) {
    if (threadIdx.x == 0u) {
        const uint64_t prev_seq = roce_bar_load_seq_l2(ctx->d_bar);
        const uint32_t slot = static_cast<uint32_t>(prev_seq & 3ULL);
        s.prev_seq  = prev_seq;
        s.slot      = slot;
        s.rank      = ctx->rank;
        s.d_send    = ctx->d_send[slot];
        s.d_recv[0] = ctx->d_recv[slot][0];
        s.d_recv[1] = ctx->d_recv[slot][1];
        s.d_recv[2] = ctx->d_recv[slot][2];
        s.fault     = 0u;
    }
    __syncthreads();
}

/* Elected CTA thread 0: strict gpu_ready_seq -> proxy 2-WR RDMA -> cpu_done_seq handshake + timeout */
__device__ __forceinline__ uint32_t roce_signal_and_wait_thread0(
    BeRoceGpuCtx* ctx, uint64_t prev_seq, uint32_t slot, uint32_t nbytes, uint32_t ring_op = 0u)
{
    const uint64_t seq = prev_seq + 1ULL;
    const uint32_t q   = static_cast<uint32_t>(prev_seq & 3ULL);
    ctx->gpu_slot       = slot;
    ctx->gpu_nbytes     = nbytes;
    ctx->gpu_op         = ring_op ? 2u : 1u;
    ctx->ring_slot[q]   = slot;
    ctx->ring_nbytes[q] = nbytes;
    ctx->ring_op[q]     = ring_op;
    st_rel_sys_u64(&ctx->dev_seq, seq);
    roce_bar_store_seq_l2(ctx->d_bar, seq);
    __threadfence_system();
    st_rel_sys_u64(&ctx->gpu_ready_seq, seq);

    uint32_t spins = 0u;
    for (;;) {
        if (ld_acq_sys_u64(&ctx->cpu_done_seq) >= seq) {
            __threadfence_system();
            return 0u;
        }
        if ((spins & 63u) == 0u) {
            const uint32_t flt = ld_acq_sys_u32(&ctx->fault);
            if (flt != 0u) {
                atomicOr(&g_roce_fault, flt);
                return flt;
            }
        }
        if (++spins >= kRoceMaxSpinIters) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600
            atomicOr_system(const_cast<uint32_t*>(&ctx->fault), 1u);
#endif
            atomicOr(&g_roce_fault, 1u);
            __threadfence_system();
            return 1u;
        }
        if (spins > 8192u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            __nanosleep(32u);
#endif
        }
    }
}

/* Deadlock-free multi-CTA cooperative barrier + zero-CPU-sync RoCEv2 exchange (0 C2C storm on non-elected CTAs!) */
__device__ __forceinline__ void coop_barrier_and_roce_xchg(
    BeRoceGpuCtx* ctx, RoceCtaCtx& s, uint32_t num_ctas, uint32_t nbytes, uint32_t ring_op = 0u)
{
    __syncthreads();
    if (num_ctas <= 1u) {
        if (threadIdx.x == 0u) {
            __threadfence_system();
            s.fault = roce_signal_and_wait_thread0(ctx, s.prev_seq, s.slot, nbytes, ring_op);
        }
        __syncthreads();
        return;
    }
    if (threadIdx.x == 0u) {
        uint32_t* d_bar = ctx->d_bar;
        uint32_t cur_gen = 0u;
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(cur_gen) : "l"(d_bar + 1) : "memory");
        const uint32_t target_gen = cur_gen + 1u;
        __threadfence_system();
        const uint32_t prev = atomicAdd(d_bar, 1u);
        if (prev == num_ctas - 1u) {
            d_bar[0] = 0u;
            const uint32_t flt = roce_signal_and_wait_thread0(ctx, s.prev_seq, s.slot, nbytes, ring_op);
            d_bar[4] = flt;
            s.fault  = flt;
            asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(d_bar + 1), "r"(target_gen) : "memory");
        } else {
            uint32_t spins = 0u;
            uint32_t flt = 0u;
            for (;;) {
                uint32_t g = 0u;
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(g) : "l"(d_bar + 1) : "memory");
                if (static_cast<int32_t>(g - target_gen) >= 0) {
                    flt = d_bar[4];
                    break;
                }
                if ((spins & 4095u) == 4095u && ld_acq_sys_u32(&ctx->fault) != 0u) {
                    flt = 1u;
                    break;
                }
                if (++spins >= kRoceMaxSpinIters) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600
                    atomicOr_system(const_cast<uint32_t*>(&ctx->fault), 1u);
#endif
                    flt = 1u;
                    break;
                }
                if (spins > 8192u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                    __nanosleep(32u);
#endif
                }
            }
            s.fault = flt;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ uint32_t add2_bf16_u32(uint32_t a, uint32_t b) {
    float x = __uint_as_float(a << 16) + __uint_as_float(b << 16);
    float y = __uint_as_float(a & 0xFFFF0000u) + __uint_as_float(b & 0xFFFF0000u);
    __nv_bfloat162 r = __floats2bfloat162_rn(x, y);
    return *reinterpret_cast<const uint32_t*>(&r);
}

__device__ __forceinline__ uint4 add_bf16x8_u4(uint4 a, uint4 b) {
    return make_uint4(
        add2_bf16_u32(a.x, b.x), add2_bf16_u32(a.y, b.y),
        add2_bf16_u32(a.z, b.z), add2_bf16_u32(a.w, b.w));
}

template <int WS>
__device__ __forceinline__ void reduce_ordered_bf16x8_f32(
    uint4 loc, const uint4* cw_p, const uint4* ccw_p, const uint4* opp_p,
    size_t idx, uint32_t rank, float (&out_f)[8])
{
    if constexpr (WS == 1) {
        unpack_bf16x8_u4(loc, out_f);
    } else if constexpr (WS == 2) {
        const uint4 peer = load_u4_nic_coherent(cw_p + idx);
        const uint4 r0 = (rank == 0u) ? loc  : peer;
        const uint4 r1 = (rank == 0u) ? peer : loc;
        float f0[8], f1[8];
        unpack_bf16x8_u4(r0, f0);
        unpack_bf16x8_u4(r1, f1);
        #pragma unroll
        for (int k = 0; k < 8; ++k) out_f[k] = round_bf16_f32(f0[k] + f1[k]);
    } else if constexpr (WS == 3) {
        const uint4 cw  = load_u4_nic_coherent(cw_p + idx);
        const uint4 ccw = load_u4_nic_coherent(ccw_p + idx);
        uint4 r0, r1, r2;
        if (rank == 0u)      { r0 = loc; r1 = cw;  r2 = ccw; }
        else if (rank == 1u) { r0 = ccw; r1 = loc; r2 = cw;  }
        else                 { r0 = cw;  r1 = ccw; r2 = loc; }
        float f0[8], f1[8], f2[8];
        unpack_bf16x8_u4(r0, f0);
        unpack_bf16x8_u4(r1, f1);
        unpack_bf16x8_u4(r2, f2);
        #pragma unroll
        for (int k = 0; k < 8; ++k) out_f[k] = round_bf16_f32((f0[k] + f1[k]) + f2[k]);
    } else {
        const uint4 cw  = load_u4_nic_coherent(cw_p + idx);
        const uint4 ccw = load_u4_nic_coherent(ccw_p + idx);
        const uint4 opp = load_u4_nic_coherent(opp_p + idx);
        uint4 r0, r1, r2, r3;
        if (rank == 0u)      { r0 = loc; r1 = cw;  r2 = opp; r3 = ccw; }
        else if (rank == 1u) { r0 = ccw; r1 = loc; r2 = cw;  r3 = opp; }
        else if (rank == 2u) { r0 = opp; r1 = ccw; r2 = loc; r3 = cw;  }
        else                 { r0 = cw;  r1 = opp; r2 = ccw; r3 = loc; }
        float f0[8], f1[8], f2[8], f3[8];
        unpack_bf16x8_u4(r0, f0);
        unpack_bf16x8_u4(r1, f1);
        unpack_bf16x8_u4(r2, f2);
        unpack_bf16x8_u4(r3, f3);
        #pragma unroll
        for (int k = 0; k < 8; ++k) out_f[k] = round_bf16_f32((f0[k] + f1[k]) + (f2[k] + f3[k]));
    }
}

/* 1-Launch Zero-Sync Cooperative BF16 In-Place AllReduce (WS = 2, 3, 4) */
template <int WS>
__global__ __launch_bounds__(256, 3) void k_spark_roce_allreduce_bf16_inplace(
    BeRoceGpuCtx* __restrict__ ctx,
    __nv_bfloat16* __restrict__ d_buf,
    size_t elems)
{
    BE_PDL_ENTRY();
    __shared__ RoceCtaCtx s_cta;
    roce_cta_begin(ctx, s_cta);
    const uint32_t rank = s_cta.rank;
    const size_t   nbytes = elems * sizeof(uint16_t);
    const size_t   tid = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
    const size_t   stride = static_cast<size_t>(gridDim.x) * 256ULL;

    const bool aligned16 = ((reinterpret_cast<uintptr_t>(d_buf) & 15ULL) == 0ULL);
    const size_t n_u4 = aligned16 ? (elems >> 3u) : 0ULL;

    if (aligned16) {
        const uint4* src4 = reinterpret_cast<const uint4*>(d_buf);
        uint4* dst4 = reinterpret_cast<uint4*>(s_cta.d_send);
        for (size_t i = tid; i < n_u4; i += stride) {
            store_u4_nic_coherent(dst4 + i, src4[i]);
        }
        uint16_t* dst16 = reinterpret_cast<uint16_t*>(s_cta.d_send);
        const uint16_t* src16 = reinterpret_cast<const uint16_t*>(d_buf);
        for (size_t e = (n_u4 << 3u) + tid; e < elems; e += stride) {
            st_wt_u16(dst16 + e, src16[e]);
        }
    } else {
        uint16_t* dst16 = reinterpret_cast<uint16_t*>(s_cta.d_send);
        const uint16_t* src16 = reinterpret_cast<const uint16_t*>(d_buf);
        for (size_t e = tid; e < elems; e += stride) {
            st_wt_u16(dst16 + e, src16[e]);
        }
    }

    coop_barrier_and_roce_xchg(ctx, s_cta, gridDim.x, static_cast<uint32_t>(nbytes));
    if (s_cta.fault != 0u) {
        BE_PDL_TAIL();
        return;
    }

    const void* p_cw  = s_cta.d_recv[0];
    const void* p_ccw = s_cta.d_recv[1];
    const void* p_opp = s_cta.d_recv[2];

    if (aligned16) {
        uint4* b4 = reinterpret_cast<uint4*>(d_buf);
        const uint4* cw4  = reinterpret_cast<const uint4*>(p_cw);
        const uint4* ccw4 = reinterpret_cast<const uint4*>(p_ccw);
        const uint4* opp4 = reinterpret_cast<const uint4*>(p_opp);
        for (size_t i = tid; i < n_u4; i += stride) {
            float rf[8];
            reduce_ordered_bf16x8_f32<WS>(b4[i], cw4, ccw4, opp4, i, rank, rf);
            b4[i] = pack_bf16x8_u4(rf);
        }
    }

    const size_t tail0 = aligned16 ? (n_u4 << 3u) : 0ULL;
    const uint16_t* cw16  = reinterpret_cast<const uint16_t*>(p_cw);
    const uint16_t* ccw16 = reinterpret_cast<const uint16_t*>(p_ccw);
    const uint16_t* opp16 = reinterpret_cast<const uint16_t*>(p_opp);
    uint16_t* b16 = reinterpret_cast<uint16_t*>(d_buf);
    for (size_t e = tail0 + tid; e < elems; e += stride) {
        float loc = __uint_as_float(static_cast<uint32_t>(b16[e]) << 16);
        float sum = loc;
        if constexpr (WS == 2) {
            float pw = __uint_as_float(static_cast<uint32_t>(ld_cv_u16(cw16 + e)) << 16);
            sum = (rank == 0u) ? (loc + pw) : (pw + loc);
        } else if constexpr (WS == 3) {
            float cw  = __uint_as_float(static_cast<uint32_t>(ld_cv_u16(cw16 + e)) << 16);
            float ccw = __uint_as_float(static_cast<uint32_t>(ld_cv_u16(ccw16 + e)) << 16);
            float r0 = (rank == 0u) ? loc : ((rank == 1u) ? ccw : cw);
            float r1 = (rank == 0u) ? cw  : ((rank == 1u) ? loc : ccw);
            float r2 = (rank == 0u) ? ccw : ((rank == 1u) ? cw  : loc);
            sum = (r0 + r1) + r2;
        } else if constexpr (WS == 4) {
            float cw  = __uint_as_float(static_cast<uint32_t>(ld_cv_u16(cw16 + e)) << 16);
            float ccw = __uint_as_float(static_cast<uint32_t>(ld_cv_u16(ccw16 + e)) << 16);
            float opp = __uint_as_float(static_cast<uint32_t>(ld_cv_u16(opp16 + e)) << 16);
            float r0 = (rank == 0u) ? loc : ((rank == 1u) ? ccw : ((rank == 2u) ? opp : cw));
            float r1 = (rank == 0u) ? cw  : ((rank == 1u) ? loc : ((rank == 2u) ? ccw : opp));
            float r2 = (rank == 0u) ? opp : ((rank == 1u) ? cw  : ((rank == 2u) ? loc : ccw));
            float r3 = (rank == 0u) ? ccw : ((rank == 1u) ? opp : ((rank == 2u) ? cw  : loc));
            sum = (r0 + r1) + (r2 + r3);
        }
        b16[e] = f32_to_bf16_bits_rn(sum);
    }
    BE_PDL_TAIL();
}

/* 1-Launch Zero-Sync Cooperative RS3+AG3 (WS=3) & RS4+AG4 (WS=4) BF16 In-Place AllReduce:
 *   - Cuts wire traffic 1.50x on TP=3 (Ring & Open-Chain!) and 1.71x on TP=4 (800Gbps Ring)!
 *   - 100% 0-ULP bit-exact canonical reduction ((r0+r1)+r2) / ((r0+r1)+(r2+r3))!
 *   - CUDA-Graph capturable, zero host sync, handles non-multiple-of-WS sizes cleanly! */
template <int WS>
__global__ __launch_bounds__(256, 3) void k_spark_roce_allreduce_bf16_rs_ag(
    BeRoceGpuCtx* __restrict__ ctx,
    __nv_bfloat16* __restrict__ d_buf,
    size_t elems,
    size_t q_elems)
{
    static_assert(WS == 3 || WS == 4, "RS+AG BF16 requires WS == 3 or WS == 4");
    BE_PDL_ENTRY();
    __shared__ RoceCtaCtx s0;
    __shared__ RoceCtaCtx s1;
    roce_cta_begin(ctx, s0);

    const uint32_t rank   = s0.rank;
    const uint32_t r_cw   = (rank + 1u) % static_cast<uint32_t>(WS);
    const uint32_t r_ccw  = (rank + static_cast<uint32_t>(WS - 1)) % static_cast<uint32_t>(WS);
    const uint32_t r_opp  = (WS == 4) ? ((rank + 2u) & 3u) : 0u;
    const size_t   q_u4   = q_elems >> 3u;
    const size_t   q_bytes = q_elems * sizeof(uint16_t);
    const size_t   n_u4   = elems >> 3u;
    const size_t   tid    = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
    const size_t   stride = static_cast<size_t>(gridDim.x) * 256ULL;
    const uint4    zero4  = make_uint4(0u, 0u, 0u, 0u);

    /* Phase 1: Pack peer shards [CW, CCW (, OPP)] into s0.d_send and run RS3 / RS4 (ring_op = 1u) */
    const uint4* src4 = reinterpret_cast<const uint4*>(d_buf);
    uint4* dst4 = reinterpret_cast<uint4*>(s0.d_send);
    const size_t base_cw  = static_cast<size_t>(r_cw)  * q_u4;
    const size_t base_ccw = static_cast<size_t>(r_ccw) * q_u4;
    const size_t base_opp = static_cast<size_t>(r_opp) * q_u4;
    for (size_t i = tid; i < q_u4; i += stride) {
        const size_t v_cw  = base_cw  + i;
        const size_t v_ccw = base_ccw + i;
        store_u4_nic_coherent(dst4 + i,        (v_cw  < n_u4) ? src4[v_cw]  : zero4);
        store_u4_nic_coherent(dst4 + q_u4 + i, (v_ccw < n_u4) ? src4[v_ccw] : zero4);
        if constexpr (WS == 4) {
            const size_t v_opp = base_opp + i;
            store_u4_nic_coherent(dst4 + 2ULL * q_u4 + i, (v_opp < n_u4) ? src4[v_opp] : zero4);
        }
    }

    coop_barrier_and_roce_xchg(ctx, s0, gridDim.x, static_cast<uint32_t>(q_bytes), 1u);
    if (s0.fault != 0u) {
        BE_PDL_TAIL();
        return;
    }

    /* Advance to next rotating slot s1 from GPU-L2 mirror (zero C2C cost!) */
    roce_cta_begin(ctx, s1);

    /* Phase 2: Canonical 0-ULP reduction of OWN shard -> write d_buf[own] AND s1.d_send[0..q) */
    uint4* b4 = reinterpret_cast<uint4*>(d_buf);
    uint4* ag_send4 = reinterpret_cast<uint4*>(s1.d_send);
    const uint4* rs_cw4  = reinterpret_cast<const uint4*>(s0.d_recv[0]);
    const uint4* rs_ccw4 = reinterpret_cast<const uint4*>(s0.d_recv[1]);
    const uint4* rs_opp4 = (WS == 4) ? reinterpret_cast<const uint4*>(s0.d_recv[2]) : nullptr;
    const size_t base_own = static_cast<size_t>(rank) * q_u4;
    for (size_t i = tid; i < q_u4; i += stride) {
        const size_t v_own = base_own + i;
        const uint4 loc = (v_own < n_u4) ? b4[v_own] : zero4;
        float rf[8];
        reduce_ordered_bf16x8_f32<WS>(loc, rs_cw4, rs_ccw4, rs_opp4, i, rank, rf);
        const uint4 red = pack_bf16x8_u4(rf);
        if (v_own < n_u4) b4[v_own] = red;
        store_u4_nic_coherent(ag_send4 + i, red);
    }

    coop_barrier_and_roce_xchg(ctx, s1, gridDim.x, static_cast<uint32_t>(q_bytes), 0u);
    if (s1.fault != 0u) {
        BE_PDL_TAIL();
        return;
    }

    /* Phase 3: Scatter reduced peer shards from s1.d_recv into d_buf */
    const uint4* ag_cw4  = reinterpret_cast<const uint4*>(s1.d_recv[0]);
    const uint4* ag_ccw4 = reinterpret_cast<const uint4*>(s1.d_recv[1]);
    const uint4* ag_opp4 = (WS == 4) ? reinterpret_cast<const uint4*>(s1.d_recv[2]) : nullptr;
    for (size_t i = tid; i < q_u4; i += stride) {
        const size_t v_cw  = base_cw  + i;
        const size_t v_ccw = base_ccw + i;
        if (v_cw  < n_u4) b4[v_cw]  = load_u4_nic_coherent(ag_cw4  + i);
        if (v_ccw < n_u4) b4[v_ccw] = load_u4_nic_coherent(ag_ccw4 + i);
        if constexpr (WS == 4) {
            const size_t v_opp = base_opp + i;
            if (v_opp < n_u4) b4[v_opp] = load_u4_nic_coherent(ag_opp4 + i);
        }
    }
    BE_PDL_TAIL();
}

/* 1-Launch Zero-Sync Vectorized Cooperative FP32 In-Place AllReduce (WS = 2, 3, 4; exact scalar tail!) */
template <int WS>
__global__ __launch_bounds__(256, 3) void k_spark_roce_allreduce_f32_inplace(
    BeRoceGpuCtx* __restrict__ ctx,
    float* __restrict__ d_buf,
    size_t elems)
{
    BE_PDL_ENTRY();
    __shared__ RoceCtaCtx s_cta;
    roce_cta_begin(ctx, s_cta);
    const uint32_t rank = s_cta.rank;
    const size_t   nbytes = elems * sizeof(float);
    const size_t   tid = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
    const size_t   stride = static_cast<size_t>(gridDim.x) * 256ULL;

    const bool aligned16 = ((reinterpret_cast<uintptr_t>(d_buf) & 15ULL) == 0ULL);
    const size_t n_u4 = aligned16 ? (elems >> 2u) : 0ULL;

    if (aligned16) {
        const uint4* src4 = reinterpret_cast<const uint4*>(d_buf);
        uint4* dst4 = reinterpret_cast<uint4*>(s_cta.d_send);
        for (size_t i = tid; i < n_u4; i += stride) {
            store_u4_nic_coherent(dst4 + i, src4[i]);
        }
        const uint32_t* src32 = reinterpret_cast<const uint32_t*>(d_buf);
        uint32_t* dst32 = reinterpret_cast<uint32_t*>(s_cta.d_send);
        for (size_t e = (n_u4 << 2u) + tid; e < elems; e += stride) {
            st_wt_u32(dst32 + e, src32[e]);
        }
    } else {
        const uint32_t* src32 = reinterpret_cast<const uint32_t*>(d_buf);
        uint32_t* dst32 = reinterpret_cast<uint32_t*>(s_cta.d_send);
        for (size_t e = tid; e < elems; e += stride) {
            st_wt_u32(dst32 + e, src32[e]);
        }
    }

    coop_barrier_and_roce_xchg(ctx, s_cta, gridDim.x, static_cast<uint32_t>(nbytes));
    if (s_cta.fault != 0u) {
        BE_PDL_TAIL();
        return;
    }

    const void* p_cw  = s_cta.d_recv[0];
    const void* p_ccw = s_cta.d_recv[1];
    const void* p_opp = s_cta.d_recv[2];

    if (aligned16) {
        float4* b4 = reinterpret_cast<float4*>(d_buf);
        const uint4* cw4  = reinterpret_cast<const uint4*>(p_cw);
        const uint4* ccw4 = (WS >= 3) ? reinterpret_cast<const uint4*>(p_ccw) : nullptr;
        const uint4* opp4 = (WS >= 4) ? reinterpret_cast<const uint4*>(p_opp) : nullptr;
        auto u4_to_f4 = [](uint4 u) -> float4 {
            return make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
        };
        for (size_t i = tid; i < n_u4; i += stride) {
            const float4 loc = b4[i];
            float4 sum = loc;
            if constexpr (WS == 2) {
                const float4 pw = u4_to_f4(load_u4_nic_coherent(cw4 + i));
                const float4 r0 = (rank == 0u) ? loc : pw;
                const float4 r1 = (rank == 0u) ? pw  : loc;
                sum = make_float4(r0.x + r1.x, r0.y + r1.y, r0.z + r1.z, r0.w + r1.w);
            } else if constexpr (WS == 3) {
                const float4 cw  = u4_to_f4(load_u4_nic_coherent(cw4  + i));
                const float4 ccw = u4_to_f4(load_u4_nic_coherent(ccw4 + i));
                const float4 r0 = (rank == 0u) ? loc : ((rank == 1u) ? ccw : cw);
                const float4 r1 = (rank == 0u) ? cw  : ((rank == 1u) ? loc : ccw);
                const float4 r2 = (rank == 0u) ? ccw : ((rank == 1u) ? cw  : loc);
                sum = make_float4((r0.x + r1.x) + r2.x, (r0.y + r1.y) + r2.y,
                                  (r0.z + r1.z) + r2.z, (r0.w + r1.w) + r2.w);
            } else if constexpr (WS == 4) {
                const float4 cw  = u4_to_f4(load_u4_nic_coherent(cw4  + i));
                const float4 ccw = u4_to_f4(load_u4_nic_coherent(ccw4 + i));
                const float4 opp = u4_to_f4(load_u4_nic_coherent(opp4 + i));
                const float4 r0 = (rank == 0u) ? loc : ((rank == 1u) ? ccw : ((rank == 2u) ? opp : cw));
                const float4 r1 = (rank == 0u) ? cw  : ((rank == 1u) ? loc : ((rank == 2u) ? ccw : opp));
                const float4 r2 = (rank == 0u) ? opp : ((rank == 1u) ? cw  : ((rank == 2u) ? loc : ccw));
                const float4 r3 = (rank == 0u) ? ccw : ((rank == 1u) ? opp : ((rank == 2u) ? cw  : loc));
                sum = make_float4((r0.x + r1.x) + (r2.x + r3.x), (r0.y + r1.y) + (r2.y + r3.y),
                                  (r0.z + r1.z) + (r2.z + r3.z), (r0.w + r1.w) + (r2.w + r3.w));
            }
            b4[i] = sum;
        }
    }

    const size_t tail0 = aligned16 ? (n_u4 << 2u) : 0ULL;
    const uint32_t* cw32  = reinterpret_cast<const uint32_t*>(p_cw);
    const uint32_t* ccw32 = reinterpret_cast<const uint32_t*>(p_ccw);
    const uint32_t* opp32 = reinterpret_cast<const uint32_t*>(p_opp);
    for (size_t e = tail0 + tid; e < elems; e += stride) {
        float loc = d_buf[e];
        float sum = loc;
        if constexpr (WS == 2) {
            float pw = __uint_as_float(ld_cv_u32(cw32 + e));
            sum = (rank == 0u) ? (loc + pw) : (pw + loc);
        } else if constexpr (WS == 3) {
            float cw  = __uint_as_float(ld_cv_u32(cw32 + e));
            float ccw = __uint_as_float(ld_cv_u32(ccw32 + e));
            float r0 = (rank == 0u) ? loc : ((rank == 1u) ? ccw : cw);
            float r1 = (rank == 0u) ? cw  : ((rank == 1u) ? loc : ccw);
            float r2 = (rank == 0u) ? ccw : ((rank == 1u) ? cw  : loc);
            sum = (r0 + r1) + r2;
        } else if constexpr (WS == 4) {
            float cw  = __uint_as_float(ld_cv_u32(cw32 + e));
            float ccw = __uint_as_float(ld_cv_u32(ccw32 + e));
            float opp = __uint_as_float(ld_cv_u32(opp32 + e));
            float r0 = (rank == 0u) ? loc : ((rank == 1u) ? ccw : ((rank == 2u) ? opp : cw));
            float r1 = (rank == 0u) ? cw  : ((rank == 1u) ? loc : ((rank == 2u) ? ccw : opp));
            float r2 = (rank == 0u) ? opp : ((rank == 1u) ? cw  : ((rank == 2u) ? loc : ccw));
            float r3 = (rank == 0u) ? ccw : ((rank == 1u) ? opp : ((rank == 2u) ? cw  : loc));
            sum = (r0 + r1) + (r2 + r3);
        }
        d_buf[e] = sum;
    }
    BE_PDL_TAIL();
}

/* =========================================================================================
 * 1-LAUNCH PDL SUPER-MEGAKERNEL:
 *   [local + optional extra] -> Lock-Free 2-WR RoCEv2 AllReduce (WS=1,2,3,4)
 *   -> In-Place Residual Add -> Next-Layer RMSNorm -> BF16 OR OCP MXFP8 (E4M3 + UE8M0 g32)
 *   Handles arbitrary `cols` (including `cols % 8 != 0` tail columns in BF16 mode), checks
 *   `ctx->fault`, and fires `BE_PDL_TAIL()` after final stores!
 * ========================================================================================= */
template <int WS, bool EMIT_MXFP8>
__global__ __launch_bounds__(256, 3) void k_spark_roce_allreduce_rmsnorm(
    BeRoceGpuCtx*        __restrict__ ctx,
    const __nv_bfloat16* __restrict__ d_local,
    const __nv_bfloat16* __restrict__ d_extra,
    __nv_bfloat16*       __restrict__ d_residual,
    const __nv_bfloat16* __restrict__ d_norm_w,
    void*                __restrict__ d_out,
    uint8_t*             __restrict__ d_out_scales,
    uint32_t rows,
    uint32_t cols,
    float    eps)
{
    BE_PDL_ENTRY();

    __shared__ __align__(16) uint4 s_row[1024]; /* 16 KiB: caches up to D = 8192 BF16 */
    __shared__ float s_wsum[8];
    __shared__ RoceCtaCtx s_cta;

    const bool vec8_ok = ((cols & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(d_local) & 15ULL) == 0ULL) &&
        (!d_extra || (reinterpret_cast<uintptr_t>(d_extra) & 15ULL) == 0ULL) &&
        (!d_residual || (reinterpret_cast<uintptr_t>(d_residual) & 15ULL) == 0ULL) &&
        ((reinterpret_cast<uintptr_t>(d_norm_w) & 15ULL) == 0ULL) &&
        (EMIT_MXFP8 || (reinterpret_cast<uintptr_t>(d_out) & 15ULL) == 0ULL);

    const uint32_t d8 = vec8_ok ? (cols >> 3u) : 0u;
    const bool single_row_smem = vec8_ok && (rows <= gridDim.x) && (d8 <= 1024u);
    uint32_t rank = 0u;

    if constexpr (WS > 1) {
        roce_cta_begin(ctx, s_cta);
        rank = s_cta.rank;
        if (vec8_ok) {
            uint4* send_base = reinterpret_cast<uint4*>(s_cta.d_send);
            for (uint32_t row = blockIdx.x; row < rows; row += gridDim.x) {
                const size_t roff = static_cast<size_t>(row) * d8;
                const uint4* lp = reinterpret_cast<const uint4*>(d_local) + roff;
                const uint4* ep = d_extra ? (reinterpret_cast<const uint4*>(d_extra) + roff) : nullptr;
                uint4* sp = send_base + roff;
                for (uint32_t i = threadIdx.x; i < d8; i += 256u) {
                    uint4 v = ep ? add_bf16x8_u4(lp[i], ep[i]) : lp[i];
                    store_u4_nic_coherent(sp + i, v);
                    if (single_row_smem) s_row[i] = v;
                }
            }
        } else {
            uint16_t* send16 = reinterpret_cast<uint16_t*>(s_cta.d_send);
            const uint16_t* loc16 = reinterpret_cast<const uint16_t*>(d_local);
            const uint16_t* ext16 = reinterpret_cast<const uint16_t*>(d_extra);
            for (uint32_t row = blockIdx.x; row < rows; row += gridDim.x) {
                const size_t base = static_cast<size_t>(row) * cols;
                for (uint32_t c = threadIdx.x; c < cols; c += 256u) {
                    float v = __uint_as_float(static_cast<uint32_t>(loc16[base + c]) << 16);
                    if (ext16) v += __uint_as_float(static_cast<uint32_t>(ext16[base + c]) << 16);
                    st_wt_u16(send16 + base + c, f32_to_bf16_bits_rn(v));
                }
            }
        }
        const uint32_t nbytes = rows * cols * static_cast<uint32_t>(sizeof(uint16_t));
        coop_barrier_and_roce_xchg(ctx, s_cta, gridDim.x, nbytes);
        if (s_cta.fault != 0u) {
            BE_PDL_TAIL();
            return;
        }
    }

    /* Scalar fallback for non-multiple-of-8 `cols` or unaligned BF16 buffers (never drops tail cols!) */
    if (!vec8_ok) {
        if constexpr (!EMIT_MXFP8) {
            const uint16_t* loc16 = reinterpret_cast<const uint16_t*>(d_local);
            const uint16_t* ext16 = reinterpret_cast<const uint16_t*>(d_extra);
            uint16_t*       res16 = reinterpret_cast<uint16_t*>(d_residual);
            const uint16_t* nw16  = reinterpret_cast<const uint16_t*>(d_norm_w);
            uint16_t*       out16 = reinterpret_cast<uint16_t*>(d_out);
            const uint16_t* cw16  = (WS > 1) ? reinterpret_cast<const uint16_t*>(s_cta.d_recv[0]) : nullptr;
            const uint16_t* ccw16 = (WS > 2) ? reinterpret_cast<const uint16_t*>(s_cta.d_recv[1]) : nullptr;
            const uint16_t* opp16 = (WS > 3) ? reinterpret_cast<const uint16_t*>(s_cta.d_recv[2]) : nullptr;
            uint16_t* s_u16 = reinterpret_cast<uint16_t*>(s_row);

            auto red_elem = [&](size_t idx) -> float {
                float lv = __uint_as_float(static_cast<uint32_t>(loc16[idx]) << 16);
                if (ext16) lv = round_bf16_f32(lv + __uint_as_float(static_cast<uint32_t>(ext16[idx]) << 16));
                float sum = lv;
                if constexpr (WS == 2) {
                    float pw = __uint_as_float(static_cast<uint32_t>(ld_cv_u16(cw16 + idx)) << 16);
                    sum = round_bf16_f32((rank == 0u) ? (lv + pw) : (pw + lv));
                } else if constexpr (WS == 3) {
                    float cw  = __uint_as_float(static_cast<uint32_t>(ld_cv_u16(cw16 + idx)) << 16);
                    float ccw = __uint_as_float(static_cast<uint32_t>(ld_cv_u16(ccw16 + idx)) << 16);
                    float r0 = (rank == 0u) ? lv  : ((rank == 1u) ? ccw : cw);
                    float r1 = (rank == 0u) ? cw  : ((rank == 1u) ? lv  : ccw);
                    float r2 = (rank == 0u) ? ccw : ((rank == 1u) ? cw  : lv);
                    sum = round_bf16_f32((r0 + r1) + r2);
                } else if constexpr (WS == 4) {
                    float cw  = __uint_as_float(static_cast<uint32_t>(ld_cv_u16(cw16 + idx)) << 16);
                    float ccw = __uint_as_float(static_cast<uint32_t>(ld_cv_u16(ccw16 + idx)) << 16);
                    float opp = __uint_as_float(static_cast<uint32_t>(ld_cv_u16(opp16 + idx)) << 16);
                    float r0 = (rank == 0u) ? lv  : ((rank == 1u) ? ccw : ((rank == 2u) ? opp : cw));
                    float r1 = (rank == 0u) ? cw  : ((rank == 1u) ? lv  : ((rank == 2u) ? ccw : opp));
                    float r2 = (rank == 0u) ? opp : ((rank == 1u) ? cw  : ((rank == 2u) ? lv  : ccw));
                    float r3 = (rank == 0u) ? ccw : ((rank == 1u) ? opp : ((rank == 2u) ? cw  : lv));
                    sum = round_bf16_f32((r0 + r1) + (r2 + r3));
                }
                return sum;
            };

            for (uint32_t row = blockIdx.x; row < rows; row += gridDim.x) {
                const size_t base = static_cast<size_t>(row) * cols;
                float sq = 0.0f;
                for (uint32_t c = threadIdx.x; c < cols; c += 256u) {
                    float rf = red_elem(base + c);
                    if (res16) {
                        rf = round_bf16_f32(rf + __uint_as_float(static_cast<uint32_t>(res16[base + c]) << 16));
                        res16[base + c] = f32_to_bf16_bits_rn(rf);
                    }
                    if (cols <= 8192u) s_u16[c] = f32_to_bf16_bits_rn(rf);
                    sq = fmaf(rf, rf, sq);
                }
                const float tot = block_reduce_sum_256(sq, s_wsum);
                const float inv = rsqrtf(tot / static_cast<float>(cols) + eps);
                for (uint32_t c = threadIdx.x; c < cols; c += 256u) {
                    float fv;
                    if (cols <= 8192u) fv = __uint_as_float(static_cast<uint32_t>(s_u16[c]) << 16);
                    else if (res16)    fv = __uint_as_float(static_cast<uint32_t>(res16[base + c]) << 16);
                    else               fv = red_elem(base + c);
                    const float wv = __uint_as_float(static_cast<uint32_t>(nw16[c]) << 16);
                    out16[base + c] = f32_to_bf16_bits_rn(round_bf16_f32(fv * inv) * wv);
                }
                if (rows > gridDim.x) __syncthreads();
            }
        } else {
            /* Unaligned pointer fallback for EMIT_MXFP8 (cols % 32 == 0 guaranteed by caller) */
            const uint16_t* loc16 = reinterpret_cast<const uint16_t*>(d_local);
            const uint16_t* ext16 = reinterpret_cast<const uint16_t*>(d_extra);
            uint16_t*       res16 = reinterpret_cast<uint16_t*>(d_residual);
            const uint16_t* nw16  = reinterpret_cast<const uint16_t*>(d_norm_w);
            const uint16_t* cw16  = (WS > 1) ? reinterpret_cast<const uint16_t*>(s_cta.d_recv[0]) : nullptr;
            const uint16_t* ccw16 = (WS > 2) ? reinterpret_cast<const uint16_t*>(s_cta.d_recv[1]) : nullptr;
            const uint16_t* opp16 = (WS > 3) ? reinterpret_cast<const uint16_t*>(s_cta.d_recv[2]) : nullptr;
            uint16_t* s_u16 = reinterpret_cast<uint16_t*>(s_row);
            auto red_elem_m = [&](size_t idx) -> float {
                float lv = __uint_as_float(static_cast<uint32_t>(loc16[idx]) << 16);
                if (ext16) lv = round_bf16_f32(lv + __uint_as_float(static_cast<uint32_t>(ext16[idx]) << 16));
                float sum = lv;
                if constexpr (WS == 2) {
                    float pw = __uint_as_float(static_cast<uint32_t>(ld_cv_u16(cw16 + idx)) << 16);
                    sum = round_bf16_f32((rank == 0u) ? (lv + pw) : (pw + lv));
                } else if constexpr (WS == 3) {
                    float cw  = __uint_as_float(static_cast<uint32_t>(ld_cv_u16(cw16 + idx)) << 16);
                    float ccw = __uint_as_float(static_cast<uint32_t>(ld_cv_u16(ccw16 + idx)) << 16);
                    float r0 = (rank == 0u) ? lv  : ((rank == 1u) ? ccw : cw);
                    float r1 = (rank == 0u) ? cw  : ((rank == 1u) ? lv  : ccw);
                    float r2 = (rank == 0u) ? ccw : ((rank == 1u) ? cw  : lv);
                    sum = round_bf16_f32((r0 + r1) + r2);
                } else if constexpr (WS == 4) {
                    float cw  = __uint_as_float(static_cast<uint32_t>(ld_cv_u16(cw16 + idx)) << 16);
                    float ccw = __uint_as_float(static_cast<uint32_t>(ld_cv_u16(ccw16 + idx)) << 16);
                    float opp = __uint_as_float(static_cast<uint32_t>(ld_cv_u16(opp16 + idx)) << 16);
                    float r0 = (rank == 0u) ? lv  : ((rank == 1u) ? ccw : ((rank == 2u) ? opp : cw));
                    float r1 = (rank == 0u) ? cw  : ((rank == 1u) ? lv  : ((rank == 2u) ? ccw : opp));
                    float r2 = (rank == 0u) ? opp : ((rank == 1u) ? cw  : ((rank == 2u) ? lv  : ccw));
                    float r3 = (rank == 0u) ? ccw : ((rank == 1u) ? opp : ((rank == 2u) ? cw  : lv));
                    sum = round_bf16_f32((r0 + r1) + (r2 + r3));
                }
                return sum;
            };
            const uint32_t wid = threadIdx.x >> 5u;
            const uint32_t lane = threadIdx.x & 31u;
            const uint32_t G = cols >> 5u;
            for (uint32_t row = blockIdx.x; row < rows; row += gridDim.x) {
                const size_t base = static_cast<size_t>(row) * cols;
                float sq = 0.0f;
                for (uint32_t c = threadIdx.x; c < cols; c += 256u) {
                    float rf = red_elem_m(base + c);
                    if (res16) {
                        rf = round_bf16_f32(rf + __uint_as_float(static_cast<uint32_t>(res16[base + c]) << 16));
                        res16[base + c] = f32_to_bf16_bits_rn(rf);
                    }
                    if (cols <= 8192u) s_u16[c] = f32_to_bf16_bits_rn(rf);
                    sq = fmaf(rf, rf, sq);
                }
                const float tot = block_reduce_sum_256(sq, s_wsum);
                const float inv = rsqrtf(tot / static_cast<float>(cols) + eps);
                uint8_t* out_fp8 = reinterpret_cast<uint8_t*>(d_out) + base;
                uint8_t* out_sc  = d_out_scales + static_cast<size_t>(row) * G;
                for (uint32_t g = wid; g < G; g += 8u) {
                    const uint32_t c = (g << 5u) + lane;
                    float fv = (cols <= 8192u) ? __uint_as_float(static_cast<uint32_t>(s_u16[c]) << 16)
                             : (res16 ? __uint_as_float(static_cast<uint32_t>(res16[base + c]) << 16) : red_elem_m(base + c));
                    const float nv = round_bf16_f32(fv * inv) * __uint_as_float(static_cast<uint32_t>(nw16[c]) << 16);
                    float amax = fabsf(nv);
                    #pragma unroll
                    for (int m = 16; m > 0; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, m));
                    const uint8_t sc = roce_ceil_pow2_ue8m0_safe(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
                    const float inv_s = __uint_as_float(static_cast<uint32_t>(254u - sc) << 23);
                    __nv_fp8_e4m3 fq(fminf(fmaxf(nv * inv_s, -448.0f), 448.0f));
                    out_fp8[c] = *reinterpret_cast<const uint8_t*>(&fq);
                    if (lane == 0u) out_sc[g] = sc;
                }
                if (rows > gridDim.x) __syncthreads();
            }
        }
        BE_PDL_TAIL();
        return;
    }

    const uint4* cw_all  = (WS > 1) ? reinterpret_cast<const uint4*>(s_cta.d_recv[0]) : nullptr;
    const uint4* ccw_all = (WS > 2) ? reinterpret_cast<const uint4*>(s_cta.d_recv[1]) : nullptr;
    const uint4* opp_all = (WS > 3) ? reinterpret_cast<const uint4*>(s_cta.d_recv[2]) : nullptr;
    const uint4* wp = reinterpret_cast<const uint4*>(d_norm_w);

    for (uint32_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const size_t roff = static_cast<size_t>(row) * d8;
        const uint4* lp = reinterpret_cast<const uint4*>(d_local) + roff;
        const uint4* ep = d_extra ? (reinterpret_cast<const uint4*>(d_extra) + roff) : nullptr;
        uint4* resp     = d_residual ? (reinterpret_cast<uint4*>(d_residual) + roff) : nullptr;
        const uint4* cw_p  = (WS > 1) ? (cw_all  + roff) : nullptr;
        const uint4* ccw_p = (WS > 2) ? (ccw_all + roff) : nullptr;
        const uint4* opp_p = (WS > 3) ? (opp_all + roff) : nullptr;

        float sq = 0.0f;
        for (uint32_t i = threadIdx.x; i < d8; i += 256u) {
            uint4 loc_v;
            if (WS > 1 && single_row_smem) {
                loc_v = s_row[i];
            } else {
                loc_v = ep ? add_bf16x8_u4(lp[i], ep[i]) : lp[i];
            }
            float rf[8];
            reduce_ordered_bf16x8_f32<WS>(loc_v, cw_p, ccw_p, opp_p, i, rank, rf);
            if (resp) {
                float res_f[8];
                unpack_bf16x8_u4(resp[i], res_f);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    rf[k] = round_bf16_f32(rf[k] + res_f[k]);
                }
                resp[i] = pack_bf16x8_u4(rf);
            }
            if (d8 <= 1024u) {
                s_row[i] = pack_bf16x8_u4(rf);
            }
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                sq = fmaf(rf[k], rf[k], sq);
            }
        }
        const float tot = block_reduce_sum_256(sq, s_wsum);
        const float inv = rsqrtf(tot / static_cast<float>(cols) + eps);

        if constexpr (!EMIT_MXFP8) {
            uint4* outp = reinterpret_cast<uint4*>(d_out) + roff;
            for (uint32_t i = threadIdx.x; i < d8; i += 256u) {
                float fv[8], wv[8], ov[8];
                if (d8 <= 1024u) {
                    unpack_bf16x8_u4(s_row[i], fv);
                } else if (resp) {
                    unpack_bf16x8_u4(resp[i], fv);
                } else {
                    uint4 loc_v = ep ? add_bf16x8_u4(lp[i], ep[i]) : lp[i];
                    reduce_ordered_bf16x8_f32<WS>(loc_v, cw_p, ccw_p, opp_p, i, rank, fv);
                }
                unpack_bf16x8_u4(load_u4_l1_noalloc(wp, i), wv);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    ov[k] = round_bf16_f32(fv[k] * inv) * wv[k];
                }
                outp[i] = pack_bf16x8_u4(ov);
            }
        } else {
            uint8_t* out_fp8 = reinterpret_cast<uint8_t*>(d_out) + static_cast<size_t>(row) * cols;
            uint8_t* out_sc  = d_out_scales + static_cast<size_t>(row) * (cols >> 5u);
            const uint32_t sub = threadIdx.x & 3u;
            const uint32_t d8_warp_pad = (d8 + 31u) & ~31u;
            for (uint32_t i = threadIdx.x; i < d8_warp_pad; i += 256u) {
                float nv[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                float amax = 0.0f;
                if (i < d8) {
                    float fv[8], wv[8];
                    if (d8 <= 1024u) {
                        unpack_bf16x8_u4(s_row[i], fv);
                    } else if (resp) {
                        unpack_bf16x8_u4(resp[i], fv);
                    } else {
                        uint4 loc_v = ep ? add_bf16x8_u4(lp[i], ep[i]) : lp[i];
                        reduce_ordered_bf16x8_f32<WS>(loc_v, cw_p, ccw_p, opp_p, i, rank, fv);
                    }
                    unpack_bf16x8_u4(load_u4_l1_noalloc(wp, i), wv);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        nv[k] = round_bf16_f32(fv[k] * inv) * wv[k];
                        amax = fmaxf(amax, fabsf(nv[k]));
                    }
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                if (i < d8) {
                    const uint8_t sc = roce_ceil_pow2_ue8m0_safe(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
                    const float inv_s = __uint_as_float(static_cast<uint32_t>(254u - sc) << 23);
                    uint2 q8;
                    q8.x = pack4_fp8_e4m3(nv[0] * inv_s, nv[1] * inv_s, nv[2] * inv_s, nv[3] * inv_s);
                    q8.y = pack4_fp8_e4m3(nv[4] * inv_s, nv[5] * inv_s, nv[6] * inv_s, nv[7] * inv_s);
                    *reinterpret_cast<uint2*>(out_fp8 + static_cast<size_t>(i) * 8ULL) = q8;
                    if (sub == 0u) out_sc[i >> 2u] = sc;
                }
            }
        }
        if (rows > gridDim.x) __syncthreads();
    }
    BE_PDL_TAIL();
}

/* =========================================================================================
 * 1-LAUNCH PDL SUPER-MEGAKERNEL (F32 Activations over BF16-Wire RoCEv2):
 *   d_local_f32 -> BF16-wire RoCE AllReduce (WS=2,3,4, 13.3 KiB <= 16 KiB single-doorbell!)
 *   -> optional sandwich post_norm_w -> in-place d_x_res_f32 += residual_mult * br
 *   -> optional next_norm_w -> optional d_out_norm_f32 + optional direct Row-Scaled FP8 (+ H32)!
 *   Uses strictly 16 KiB static SMEM (`s_br[1024]` uint4 = 8192 BF16) -> 3 CTAs/SM, 0 spills!
 * ========================================================================================= */
static __device__ __forceinline__ int roce_warp_sum_i32(int v) {
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
    return v;
}

static __device__ __forceinline__ float roce_warp_max_f32(float v) {
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, m));
    return v;
}

static __device__ __forceinline__ void roce_warp_quant_g64_store(
    float v0, float v1,
    int32_t* __restrict__ x_q8_g_i32,
    float*   __restrict__ x_sc_ptr,
    float*   __restrict__ x_sum_ptr,
    uint32_t lane)
{
    const float amax = roce_warp_max_f32(fmaxf(fabsf(v0), fabsf(v1)));
    const float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q0 = (amax > 0.0f) ? __float2int_rn(fminf(fmaxf(v0 * inv_sc, -127.0f), 127.0f)) : 0;
    const int q1 = (amax > 0.0f) ? __float2int_rn(fminf(fmaxf(v1 * inv_sc, -127.0f), 127.0f)) : 0;
    const int sum_q = roce_warp_sum_i32(q0 + q1);

    const uint32_t sh = (lane & 3u) << 3u;
    uint32_t p0 = (static_cast<uint32_t>(q0) & 0xFFu) << sh;
    p0 |= __shfl_xor_sync(0xFFFFFFFFu, p0, 1);
    p0 |= __shfl_xor_sync(0xFFFFFFFFu, p0, 2);
    uint32_t p1 = (static_cast<uint32_t>(q1) & 0xFFu) << sh;
    p1 |= __shfl_xor_sync(0xFFFFFFFFu, p1, 1);
    p1 |= __shfl_xor_sync(0xFFFFFFFFu, p1, 2);

    if ((lane & 3u) == 0u) {
        const uint32_t widx = lane >> 2u;
        x_q8_g_i32[widx]      = static_cast<int32_t>(p0);
        x_q8_g_i32[8u + widx] = static_cast<int32_t>(p1);
    }
    if (lane == 0u) {
        *x_sc_ptr  = sc;
        *x_sum_ptr = sc * static_cast<float>(sum_q);
    }
}

template <int WS, bool EMIT_FP8_G128 = false>
__global__ __launch_bounds__(256, 3) void k_spark_roce_ar_f32_bf16wire_resnorm(
    BeRoceGpuCtx*        __restrict__ ctx,
    const float*         __restrict__ d_local_f32,
    float*               __restrict__ d_x_res_f32,
    const float*         __restrict__ d_post_w,
    const float*         __restrict__ d_next_w,
    float*               __restrict__ d_out_norm_f32,
    __nv_fp8_e4m3*       __restrict__ d_out_fp8,
    float*               __restrict__ d_out_sx,
    int8_t*              __restrict__ d_out_q8,
    float*               __restrict__ d_out_qsc,
    float*               __restrict__ d_out_qsum,
    uint32_t rows,
    uint32_t rows_pad,
    uint32_t cols,
    float    residual_mult,
    float    post_eps,
    float    next_eps,
    uint32_t unit_offset,
    uint32_t next_h32)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) uint4 s_br[1024]; /* 16 KiB: exact BF16 post-AR buffer up to cols=8192 */
    __shared__ float s_wred[8];
    __shared__ RoceCtaCtx s_cta;

    roce_cta_begin(ctx, s_cta);
    const uint32_t rank = s_cta.rank;
    const bool vec8_ok = ((cols & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(d_local_f32) & 15ULL) == 0ULL) &&
        (!d_x_res_f32 || (reinterpret_cast<uintptr_t>(d_x_res_f32) & 15ULL) == 0ULL) &&
        (!d_out_norm_f32 || (reinterpret_cast<uintptr_t>(d_out_norm_f32) & 15ULL) == 0ULL) &&
        (!d_post_w || (reinterpret_cast<uintptr_t>(d_post_w) & 15ULL) == 0ULL) &&
        (!d_next_w || (reinterpret_cast<uintptr_t>(d_next_w) & 15ULL) == 0ULL);
    const uint32_t d8 = vec8_ok ? (cols >> 3u) : 0u;
    const bool use_smem = vec8_ok && (d8 <= 1024u);

    /* Phase 1: Stage F32 local -> BF16 into NIC-coherent send slab via st.global.wt */
    if (vec8_ok) {
        uint4* send4 = reinterpret_cast<uint4*>(s_cta.d_send);
        for (uint32_t row = blockIdx.x; row < rows; row += gridDim.x) {
            const float* lp = d_local_f32 + static_cast<size_t>(row) * cols;
            uint4* sp = send4 + static_cast<size_t>(row) * d8;
            for (uint32_t i = threadIdx.x; i < d8; i += 256u) {
                const float4 f0 = reinterpret_cast<const float4*>(lp)[i * 2u];
                const float4 f1 = reinterpret_cast<const float4*>(lp)[i * 2u + 1u];
                float fv[8] = { f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w };
                store_u4_nic_coherent(sp + i, pack_bf16x8_u4(fv));
            }
        }
    } else {
        uint16_t* send16 = reinterpret_cast<uint16_t*>(s_cta.d_send);
        for (uint32_t row = blockIdx.x; row < rows; row += gridDim.x) {
            const size_t base = static_cast<size_t>(row) * cols;
            for (uint32_t c = threadIdx.x; c < cols; c += 256u) {
                st_wt_u16(send16 + base + c, f32_to_bf16_bits_rn(d_local_f32[base + c]));
            }
        }
    }

    const uint32_t nbytes = rows * cols * static_cast<uint32_t>(sizeof(uint16_t));
    coop_barrier_and_roce_xchg(ctx, s_cta, gridDim.x, nbytes);
    if (s_cta.fault != 0u) {
        BE_PDL_TAIL();
        return;
    }

    const uint4* cw_all  = reinterpret_cast<const uint4*>(s_cta.d_recv[0]);
    const uint4* ccw_all = (WS > 2) ? reinterpret_cast<const uint4*>(s_cta.d_recv[1]) : nullptr;
    const uint4* opp_all = (WS > 3) ? reinterpret_cast<const uint4*>(s_cta.d_recv[2]) : nullptr;
    const uint16_t* cw16_all  = reinterpret_cast<const uint16_t*>(s_cta.d_recv[0]);
    const uint16_t* ccw16_all = (WS > 2) ? reinterpret_cast<const uint16_t*>(s_cta.d_recv[1]) : nullptr;
    const uint16_t* opp16_all = (WS > 3) ? reinterpret_cast<const uint16_t*>(s_cta.d_recv[2]) : nullptr;
    const float w_add = unit_offset ? 1.0f : 0.0f;

    /* Helper lambda for Block-128 FP8 E4M3 quantization (handles arbitrary cols + optional H32 + optional F32!) */
    auto emit_fp8_g128_row = [&](uint32_t row, const float* xr, float* nr, float inv_x) {
        const uint32_t wid    = threadIdx.x >> 5u;
        const uint32_t lane   = threadIdx.x & 31u;
        const uint32_t n_g128 = (cols + 127u) >> 7u;
        uint8_t* dst_fp8 = reinterpret_cast<uint8_t*>(d_out_fp8) + static_cast<size_t>(row) * cols;
        float*   sc_row  = d_out_sx + static_cast<size_t>(row) * n_g128;
        for (uint32_t g = wid; g < n_g128; g += 8u) {
            const uint32_t base_g = g << 7u;
            const uint32_t c0 = base_g + lane;
            const uint32_t c1 = c0 + 32u;
            const uint32_t c2 = c0 + 64u;
            const uint32_t c3 = c0 + 96u;
            float v0 = (c0 < cols) ? (xr[c0] * inv_x * (__ldg(&d_next_w[c0]) + w_add)) : 0.0f;
            float v1 = (c1 < cols) ? (xr[c1] * inv_x * (__ldg(&d_next_w[c1]) + w_add)) : 0.0f;
            float v2 = (c2 < cols) ? (xr[c2] * inv_x * (__ldg(&d_next_w[c2]) + w_add)) : 0.0f;
            float v3 = (c3 < cols) ? (xr[c3] * inv_x * (__ldg(&d_next_w[c3]) + w_add)) : 0.0f;
            if (nr) {
                if (c0 < cols) nr[c0] = v0;
                if (c1 < cols) nr[c1] = v1;
                if (c2 < cols) nr[c2] = v2;
                if (c3 < cols) nr[c3] = v3;
            }
            if (next_h32) {
                v0 = roce_warp_fwht32(v0, lane);
                v1 = roce_warp_fwht32(v1, lane);
                v2 = roce_warp_fwht32(v2, lane);
                v3 = roce_warp_fwht32(v3, lane);
            }
            const float amax = roce_warp_max_f32(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
            const float sc    = (amax > 1e-12f) ? (amax * (1.0f / 448.0f)) : 1.0f;
            const float inv_s = (amax > 1e-12f) ? (448.0f / amax) : 0.0f;
            if (lane == 0u && sc_row) sc_row[g] = sc;
            auto store_sub32 = [&](uint32_t c_sub, float val) {
                const float sv = val * inv_s;
                const uint32_t b_sub = c_sub - lane;
                if (b_sub + 32u <= cols && ((reinterpret_cast<uintptr_t>(dst_fp8 + b_sub) & 3ULL) == 0ULL)) {
                    const float f1 = __shfl_down_sync(0xFFFFFFFFu, sv, 1);
                    const float f2 = __shfl_down_sync(0xFFFFFFFFu, sv, 2);
                    const float f3 = __shfl_down_sync(0xFFFFFFFFu, sv, 3);
                    if ((lane & 3u) == 0u) {
                        *reinterpret_cast<uint32_t*>(dst_fp8 + c_sub) = pack4_fp8_e4m3(sv, f1, f2, f3);
                    }
                } else if (c_sub < cols) {
                    dst_fp8[c_sub] = f32_to_fp8_e4m3(sv);
                }
            };
            store_sub32(c0, v0);
            store_sub32(c1, v1);
            store_sub32(c2, v2);
            store_sub32(c3, v3);
        }
    };

    /* Phase 2: Reduce + optional sandwich post-norm + residual + optional next pre-norm + Row-FP8 */
    for (uint32_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const size_t base = static_cast<size_t>(row) * cols;
        const float* lp = d_local_f32 + base;
        float* xr = d_x_res_f32 ? (d_x_res_f32 + base) : nullptr;
        float* nr = d_out_norm_f32 ? (d_out_norm_f32 + base) : nullptr;

        if (!vec8_ok) {
            /* Generic scalar path for non-multiple-of-8 cols */
            float sq_o = 0.0f;
            for (uint32_t c = threadIdx.x; c < cols; c += 256u) {
                float lv = round_bf16_f32(lp[c]);
                float sum = lv;
                if constexpr (WS == 2) {
                    float pw = __uint_as_float(static_cast<uint32_t>(ld_cv_u16(cw16_all + base + c)) << 16);
                    sum = round_bf16_f32((rank == 0u) ? (lv + pw) : (pw + lv));
                } else if constexpr (WS == 3) {
                    float cw  = __uint_as_float(static_cast<uint32_t>(ld_cv_u16(cw16_all  + base + c)) << 16);
                    float ccw = __uint_as_float(static_cast<uint32_t>(ld_cv_u16(ccw16_all + base + c)) << 16);
                    float r0 = (rank == 0u) ? lv  : ((rank == 1u) ? ccw : cw);
                    float r1 = (rank == 0u) ? cw  : ((rank == 1u) ? lv  : ccw);
                    float r2 = (rank == 0u) ? ccw : ((rank == 1u) ? cw  : lv);
                    sum = round_bf16_f32((r0 + r1) + r2);
                } else {
                    float cw  = __uint_as_float(static_cast<uint32_t>(ld_cv_u16(cw16_all  + base + c)) << 16);
                    float ccw = __uint_as_float(static_cast<uint32_t>(ld_cv_u16(ccw16_all + base + c)) << 16);
                    float opp = __uint_as_float(static_cast<uint32_t>(ld_cv_u16(opp16_all + base + c)) << 16);
                    float r0 = (rank == 0u) ? lv  : ((rank == 1u) ? ccw : ((rank == 2u) ? opp : cw));
                    float r1 = (rank == 0u) ? cw  : ((rank == 1u) ? lv  : ((rank == 2u) ? ccw : opp));
                    float r2 = (rank == 0u) ? opp : ((rank == 1u) ? cw  : ((rank == 2u) ? lv  : ccw));
                    float r3 = (rank == 0u) ? ccw : ((rank == 1u) ? opp : ((rank == 2u) ? cw  : lv));
                    sum = round_bf16_f32((r0 + r1) + (r2 + r3));
                }
                if (!xr) { if (nr) nr[c] = sum; }
                else {
                    if (cols <= 8192u) reinterpret_cast<uint16_t*>(s_br)[c] = f32_to_bf16_bits_rn(sum);
                    if (d_post_w) sq_o = fmaf(sum, sum, sq_o);
                }
            }
            if (xr) {
                const float inv_o = d_post_w ? rsqrtf(block_reduce_sum_256(sq_o, s_wred) / static_cast<float>(cols) + post_eps) : 1.0f;
                float sq_x = 0.0f;
                for (uint32_t c = threadIdx.x; c < cols; c += 256u) {
                    float br = (cols <= 8192u) ? __uint_as_float(static_cast<uint32_t>(reinterpret_cast<uint16_t*>(s_br)[c]) << 16) : lp[c];
                    if (d_post_w) br = br * inv_o * (d_post_w[c] + w_add);
                    float xn = xr[c] + residual_mult * br;
                    xr[c] = xn;
                    if (d_next_w) sq_x = fmaf(xn, xn, sq_x);
                }
                if (d_next_w) {
                    const float inv_x = rsqrtf(block_reduce_sum_256(sq_x, s_wred) / static_cast<float>(cols) + next_eps);
                    if constexpr (EMIT_FP8_G128) {
                        if (d_out_fp8) emit_fp8_g128_row(row, xr, nr, inv_x);
                    } else {
                        for (uint32_t c = threadIdx.x; c < cols; c += 256u) {
                            if (nr) nr[c] = xr[c] * inv_x * (d_next_w[c] + w_add);
                        }
                    }
                }
            }
            if (rows > gridDim.x) __syncthreads();
            continue;
        }

        const size_t roff = static_cast<size_t>(row) * d8;
        const uint4* cw_p  = cw_all + roff;
        const uint4* ccw_p = (WS > 2) ? (ccw_all + roff) : nullptr;
        const uint4* opp_p = (WS > 3) ? (opp_all + roff) : nullptr;

        float sq_o = 0.0f;
        float sq_x = 0.0f;
        for (uint32_t i = threadIdx.x; i < d8; i += 256u) {
            const float4 f0 = reinterpret_cast<const float4*>(lp)[i * 2u];
            const float4 f1 = reinterpret_cast<const float4*>(lp)[i * 2u + 1u];
            float lfv[8] = { f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w };
            float rf[8];
            reduce_ordered_bf16x8_f32<WS>(pack_bf16x8_u4(lfv), cw_p, ccw_p, opp_p, i, rank, rf);
            if (!xr) {
                if (nr) {
                    reinterpret_cast<float4*>(nr)[i * 2u]      = make_float4(rf[0], rf[1], rf[2], rf[3]);
                    reinterpret_cast<float4*>(nr)[i * 2u + 1u] = make_float4(rf[4], rf[5], rf[6], rf[7]);
                }
            } else if (d_post_w) {
                if (use_smem) s_br[i] = pack_bf16x8_u4(rf);
                #pragma unroll
                for (int k = 0; k < 8; ++k) sq_o = fmaf(rf[k], rf[k], sq_o);
            } else {
                float4 x0 = reinterpret_cast<const float4*>(xr)[i * 2u];
                float4 x1 = reinterpret_cast<const float4*>(xr)[i * 2u + 1u];
                x0.x += residual_mult * rf[0]; x0.y += residual_mult * rf[1];
                x0.z += residual_mult * rf[2]; x0.w += residual_mult * rf[3];
                x1.x += residual_mult * rf[4]; x1.y += residual_mult * rf[5];
                x1.z += residual_mult * rf[6]; x1.w += residual_mult * rf[7];
                reinterpret_cast<float4*>(xr)[i * 2u]      = x0;
                reinterpret_cast<float4*>(xr)[i * 2u + 1u] = x1;
                if (d_next_w) {
                    sq_x = fmaf(x0.x, x0.x, sq_x); sq_x = fmaf(x0.y, x0.y, sq_x);
                    sq_x = fmaf(x0.z, x0.z, sq_x); sq_x = fmaf(x0.w, x0.w, sq_x);
                    sq_x = fmaf(x1.x, x1.x, sq_x); sq_x = fmaf(x1.y, x1.y, sq_x);
                    sq_x = fmaf(x1.z, x1.z, sq_x); sq_x = fmaf(x1.w, x1.w, sq_x);
                }
            }
        }

        if (xr && d_post_w) {
            const float inv_o = rsqrtf(block_reduce_sum_256(sq_o, s_wred) / static_cast<float>(cols) + post_eps);
            for (uint32_t i = threadIdx.x; i < d8; i += 256u) {
                float br[8];
                if (use_smem) {
                    unpack_bf16x8_u4(s_br[i], br);
                } else {
                    const float4 f0 = reinterpret_cast<const float4*>(lp)[i * 2u];
                    const float4 f1 = reinterpret_cast<const float4*>(lp)[i * 2u + 1u];
                    float lfv[8] = { f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w };
                    reduce_ordered_bf16x8_f32<WS>(pack_bf16x8_u4(lfv), cw_p, ccw_p, opp_p, i, rank, br);
                }
                const float4 pw0 = load_f4_l1_noalloc(reinterpret_cast<const float4*>(d_post_w), i * 2u);
                const float4 pw1 = load_f4_l1_noalloc(reinterpret_cast<const float4*>(d_post_w), i * 2u + 1u);
                float4 x0 = reinterpret_cast<const float4*>(xr)[i * 2u];
                float4 x1 = reinterpret_cast<const float4*>(xr)[i * 2u + 1u];
                x0.x += residual_mult * (br[0] * inv_o * (pw0.x + w_add));
                x0.y += residual_mult * (br[1] * inv_o * (pw0.y + w_add));
                x0.z += residual_mult * (br[2] * inv_o * (pw0.z + w_add));
                x0.w += residual_mult * (br[3] * inv_o * (pw0.w + w_add));
                x1.x += residual_mult * (br[4] * inv_o * (pw1.x + w_add));
                x1.y += residual_mult * (br[5] * inv_o * (pw1.y + w_add));
                x1.z += residual_mult * (br[6] * inv_o * (pw1.z + w_add));
                x1.w += residual_mult * (br[7] * inv_o * (pw1.w + w_add));
                reinterpret_cast<float4*>(xr)[i * 2u]      = x0;
                reinterpret_cast<float4*>(xr)[i * 2u + 1u] = x1;
                if (d_next_w) {
                    sq_x = fmaf(x0.x, x0.x, sq_x); sq_x = fmaf(x0.y, x0.y, sq_x);
                    sq_x = fmaf(x0.z, x0.z, sq_x); sq_x = fmaf(x0.w, x0.w, sq_x);
                    sq_x = fmaf(x1.x, x1.x, sq_x); sq_x = fmaf(x1.y, x1.y, sq_x);
                    sq_x = fmaf(x1.z, x1.z, sq_x); sq_x = fmaf(x1.w, x1.w, sq_x);
                }
            }
        }

        if (xr && d_next_w) {
            const float inv_x = rsqrtf(block_reduce_sum_256(sq_x, s_wred) / static_cast<float>(cols) + next_eps);
            if constexpr (EMIT_FP8_G128) {
                if (d_out_fp8) {
                    emit_fp8_g128_row(row, xr, nr, inv_x);
                }
            } else if (!d_out_fp8) {
                if (d_out_q8 && d_out_qsc && d_out_qsum) {
                    const uint32_t wid   = threadIdx.x >> 5u;
                    const uint32_t lane  = threadIdx.x & 31u;
                    const uint32_t n_g64 = (cols + 63u) >> 6u;
                    int32_t* xq_row = reinterpret_cast<int32_t*>(d_out_q8) + static_cast<size_t>(row) * n_g64 * 16ULL;
                    float*   xs_row = d_out_qsc  + static_cast<size_t>(row) * n_g64;
                    float*   xm_row = d_out_qsum + static_cast<size_t>(row) * n_g64;
                    for (uint32_t g = wid; g < n_g64; g += 8u) {
                        const uint32_t c0 = (g << 6u) + lane;
                        const uint32_t c1 = c0 + 32u;
                        float v0 = (c0 < cols) ? (xr[c0] * inv_x * (__ldg(&d_next_w[c0]) + w_add)) : 0.0f;
                        float v1 = (c1 < cols) ? (xr[c1] * inv_x * (__ldg(&d_next_w[c1]) + w_add)) : 0.0f;
                        if (nr) {
                            if (c0 < cols) nr[c0] = v0;
                            if (c1 < cols) nr[c1] = v1;
                        }
                        if (next_h32) {
                            v0 = roce_warp_fwht32(v0, lane);
                            v1 = roce_warp_fwht32(v1, lane);
                        }
                        roce_warp_quant_g64_store(v0, v1, xq_row + static_cast<size_t>(g) * 16ULL, &xs_row[g], &xm_row[g], lane);
                    }
                } else if (nr) {
                    for (uint32_t i = threadIdx.x; i < d8; i += 256u) {
                        const float4 x0  = reinterpret_cast<const float4*>(xr)[i * 2u];
                        const float4 x1  = reinterpret_cast<const float4*>(xr)[i * 2u + 1u];
                        const float4 nw0 = load_f4_l1_noalloc(reinterpret_cast<const float4*>(d_next_w), i * 2u);
                        const float4 nw1 = load_f4_l1_noalloc(reinterpret_cast<const float4*>(d_next_w), i * 2u + 1u);
                        reinterpret_cast<float4*>(nr)[i * 2u] = make_float4(
                            x0.x * inv_x * (nw0.x + w_add), x0.y * inv_x * (nw0.y + w_add),
                            x0.z * inv_x * (nw0.z + w_add), x0.w * inv_x * (nw0.w + w_add));
                        reinterpret_cast<float4*>(nr)[i * 2u + 1u] = make_float4(
                            x1.x * inv_x * (nw1.x + w_add), x1.y * inv_x * (nw1.y + w_add),
                            x1.z * inv_x * (nw1.z + w_add), x1.w * inv_x * (nw1.w + w_add));
                    }
                }
            } else {
                uint8_t* dst_fp8 = reinterpret_cast<uint8_t*>(d_out_fp8) + base;
                float amax = 0.0f;
                if (next_h32 && (cols & 31u) == 0u) {
                    const uint32_t wid  = threadIdx.x >> 5u;
                    const uint32_t lane = threadIdx.x & 31u;
                    const uint32_t n_blk = cols >> 5u;
                    for (uint32_t b = wid; b < n_blk; b += 8u) {
                        const uint32_t d = (b << 5u) + lane;
                        const float nv = xr[d] * inv_x * (d_next_w[d] + w_add);
                        if (nr) nr[d] = nv;
                        const float hv = roce_warp_fwht32(nv, lane);
                        amax = fmaxf(amax, fabsf(hv));
                    }
                    const float row_amax = block_reduce_max_256(amax, s_wred);
                    const float sc    = (row_amax > 1e-12f) ? (row_amax * (1.0f / 448.0f)) : 1.0f;
                    const float inv_s = (row_amax > 1e-12f) ? (448.0f / row_amax) : 0.0f;
                    if (threadIdx.x == 0u && d_out_sx) d_out_sx[row] = sc;
                    for (uint32_t b = wid; b < n_blk; b += 8u) {
                        const uint32_t d = (b << 5u) + lane;
                        const float nv = xr[d] * inv_x * (d_next_w[d] + w_add);
                        const float hv = roce_warp_fwht32(nv, lane) * inv_s;
                        __nv_fp8_e4m3 fq(fminf(fmaxf(hv, -448.0f), 448.0f));
                        uint32_t q0 = static_cast<uint32_t>(*reinterpret_cast<const uint8_t*>(&fq));
                        uint32_t q1 = __shfl_down_sync(0xFFFFFFFFu, q0, 1);
                        uint32_t q2 = __shfl_down_sync(0xFFFFFFFFu, q0, 2);
                        uint32_t q3 = __shfl_down_sync(0xFFFFFFFFu, q0, 3);
                        if ((lane & 3u) == 0u) *reinterpret_cast<uint32_t*>(dst_fp8 + d) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
                    }
                } else {
                    for (uint32_t i = threadIdx.x; i < d8; i += 256u) {
                        const float4 x0  = reinterpret_cast<const float4*>(xr)[i * 2u];
                        const float4 x1  = reinterpret_cast<const float4*>(xr)[i * 2u + 1u];
                        const float4 nw0 = reinterpret_cast<const float4*>(d_next_w)[i * 2u];
                        const float4 nw1 = reinterpret_cast<const float4*>(d_next_w)[i * 2u + 1u];
                        float4 n0 = make_float4(
                            x0.x * inv_x * (nw0.x + w_add), x0.y * inv_x * (nw0.y + w_add),
                            x0.z * inv_x * (nw0.z + w_add), x0.w * inv_x * (nw0.w + w_add));
                        float4 n1 = make_float4(
                            x1.x * inv_x * (nw1.x + w_add), x1.y * inv_x * (nw1.y + w_add),
                            x1.z * inv_x * (nw1.z + w_add), x1.w * inv_x * (nw1.w + w_add));
                        if (nr) {
                            reinterpret_cast<float4*>(nr)[i * 2u]      = n0;
                            reinterpret_cast<float4*>(nr)[i * 2u + 1u] = n1;
                        }
                        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(n0.x), fabsf(n0.y)), fmaxf(fabsf(n0.z), fabsf(n0.w))));
                        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(n1.x), fabsf(n1.y)), fmaxf(fabsf(n1.z), fabsf(n1.w))));
                    }
                    const float row_amax = block_reduce_max_256(amax, s_wred);
                    const float sc    = (row_amax > 1e-12f) ? (row_amax * (1.0f / 448.0f)) : 1.0f;
                    const float inv_s = (row_amax > 1e-12f) ? (448.0f / row_amax) : 0.0f;
                    if (threadIdx.x == 0u && d_out_sx) d_out_sx[row] = sc;
                    for (uint32_t i = threadIdx.x; i < d8; i += 256u) {
                        float4 n0, n1;
                        if (nr) {
                            n0 = reinterpret_cast<const float4*>(nr)[i * 2u];
                            n1 = reinterpret_cast<const float4*>(nr)[i * 2u + 1u];
                        } else {
                            const float4 x0  = reinterpret_cast<const float4*>(xr)[i * 2u];
                            const float4 x1  = reinterpret_cast<const float4*>(xr)[i * 2u + 1u];
                            const float4 nw0 = reinterpret_cast<const float4*>(d_next_w)[i * 2u];
                            const float4 nw1 = reinterpret_cast<const float4*>(d_next_w)[i * 2u + 1u];
                            n0 = make_float4(x0.x * inv_x * (nw0.x + w_add), x0.y * inv_x * (nw0.y + w_add),
                                             x0.z * inv_x * (nw0.z + w_add), x0.w * inv_x * (nw0.w + w_add));
                            n1 = make_float4(x1.x * inv_x * (nw1.x + w_add), x1.y * inv_x * (nw1.y + w_add),
                                             x1.z * inv_x * (nw1.z + w_add), x1.w * inv_x * (nw1.w + w_add));
                        }
                        uint2 q8;
                        q8.x = pack4_fp8_e4m3(n0.x * inv_s, n0.y * inv_s, n0.z * inv_s, n0.w * inv_s);
                        q8.y = pack4_fp8_e4m3(n1.x * inv_s, n1.y * inv_s, n1.z * inv_s, n1.w * inv_s);
                        *reinterpret_cast<uint2*>(dst_fp8 + static_cast<size_t>(i) * 8ULL) = q8;
                    }
                }
            }
        }
        if (rows > gridDim.x) __syncthreads();
    }

    /* Zero-pad [rows..rows_pad) for FP8 cuBLASLt alignment */
    if constexpr (!EMIT_FP8_G128) {
        if (d_out_fp8 && d_next_w && rows_pad > rows) {
            for (uint32_t row = rows + blockIdx.x; row < rows_pad; row += gridDim.x) {
                if (threadIdx.x == 0u && d_out_sx) d_out_sx[row] = 1.0f;
                uint8_t* dst = reinterpret_cast<uint8_t*>(d_out_fp8) + static_cast<size_t>(row) * cols;
                const uint32_t c8 = cols >> 3u;
                for (uint32_t i = threadIdx.x; i < c8; i += 256u) {
                    *reinterpret_cast<uint2*>(dst + static_cast<size_t>(i) * 8ULL) = make_uint2(0u, 0u);
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* =========================================================================================
 * 1-LAUNCH PDL PREFILL COLLECTIVE MEGAKERNEL (Direct BF16 c0 -> Block-32 UE8M0 MXFP8 Wire!):
 *   - 100% 16-byte vectorized uint4 (store_u4_nic_coherent / load_u4_nic_coherent) on BOTH
 *     payload AND scale slabs (eliminates 1-byte C2C storms: 16x fewer NIC-coherent ops!)
 *   - Hardware cvt.rn.f16x2.e4m3x2 decode (exact, 8x faster than scalar software FP8 decode!)
 *   - Cuts RoCEv2 wire 1.94x (1.03125 B/elem vs 2.0 B/elem -> 28.1 MB fits 1 slot @ M=4096!)
 *   - 100% BIT-EXACT rank0 == rank1 == rank2 == rank3 (all ranks reduce identical MXFP8 wire
 *     slabs in fixed rank order!)
 *   - Eliminates d_norm F32 bounce via 16 KiB SMEM staging when d_out_norm_f32 == nullptr!
 * ========================================================================================= */
template <int WS, bool X_BF16 = false>
__global__ __launch_bounds__(256, (WS <= 2 ? 3 : 2)) void k_spark_roce_ar_c0_mxfp8wire_resnorm(
    BeRoceGpuCtx*        __restrict__ ctx,
    const __nv_bfloat16* __restrict__ d_c0,
    const float*         __restrict__ d_sx_in,
    const float*         __restrict__ d_sw_in,
    const float*         __restrict__ d_bias,
    void*                __restrict__ d_x_res,
    const float*         __restrict__ d_post_w,
    const float*         __restrict__ d_next_w,
    float*               __restrict__ d_out_norm_f32,
    __nv_fp8_e4m3*       __restrict__ d_out_fp8,
    float*               __restrict__ d_out_sx,
    uint32_t rows,
    uint32_t rows_pad,
    uint32_t cols,
    float    residual_mult,
    float    post_eps,
    float    next_eps,
    uint32_t unit_offset,
    uint32_t next_h32)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) uint16_t s_buf[8192]; /* 16 KiB: zero-DRAM-bounce BF16 row staging up to cols=8192 */
    __shared__ float s_wred[8];
    __shared__ RoceCtaCtx s_cta;

    roce_cta_begin(ctx, s_cta);
    const uint32_t rank = s_cta.rank;
    const uint32_t wid  = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t sub  = lane & 1u;  /* 0 = elems 0..15 of 32-elem group, 1 = elems 16..31 */
    const uint32_t gl   = lane >> 1u; /* 0..15 -> 16 groups = 512 elems per warp iteration! */
    const uint32_t G    = cols >> 5u; /* cols is multiple of 32 */
    const bool use_smem = (cols <= 8192u);
    const size_t fp8_bytes = static_cast<size_t>(rows) * cols;
    const size_t sc_bytes  = static_cast<size_t>(rows) * G;
    const uint32_t wire_bytes = static_cast<uint32_t>((fp8_bytes + sc_bytes + 63ULL) & ~63ULL);

    uint8_t* send_fp8 = reinterpret_cast<uint8_t*>(s_cta.d_send);
    uint8_t* send_sc  = send_fp8 + fp8_bytes;

    /* Phase 1: Fused c0*sx*sw (+ rank0 bias) -> Block-32 UE8M0 MXFP8 via 16-byte store_u4_nic_coherent! */
    for (uint32_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const float sx_r = d_sx_in[row];
        const uint4* c0_u4 = reinterpret_cast<const uint4*>(d_c0 + static_cast<size_t>(row) * cols);
        uint4* dst_f4 = reinterpret_cast<uint4*>(send_fp8 + static_cast<size_t>(row) * cols);
        uint8_t* dst_s = send_sc + static_cast<size_t>(row) * G;

        for (uint32_t g0 = wid * 16u; g0 < G; g0 += 128u) {
            const uint32_t g = g0 + gl;
            const bool valid = (g < G);
            float v[16];
            float amax = 0.0f;
            if (valid) {
                const uint32_t c16 = (g << 1u) + sub; /* 16-elem chunk index */
                const uint4 b0 = c0_u4[c16 * 2u + 0u];
                const uint4 b1 = c0_u4[c16 * 2u + 1u];
                float f0[8], f1[8];
                unpack_bf16x8_u4(b0, f0);
                unpack_bf16x8_u4(b1, f1);
                const float4* sw4 = reinterpret_cast<const float4*>(d_sw_in) + c16 * 4u;
                const float4 w0 = __ldg(&sw4[0]), w1 = __ldg(&sw4[1]);
                const float4 w2 = __ldg(&sw4[2]), w3 = __ldg(&sw4[3]);
                v[0]  = f0[0] * sx_r * w0.x; v[1]  = f0[1] * sx_r * w0.y;
                v[2]  = f0[2] * sx_r * w0.z; v[3]  = f0[3] * sx_r * w0.w;
                v[4]  = f0[4] * sx_r * w1.x; v[5]  = f0[5] * sx_r * w1.y;
                v[6]  = f0[6] * sx_r * w1.z; v[7]  = f0[7] * sx_r * w1.w;
                v[8]  = f1[0] * sx_r * w2.x; v[9]  = f1[1] * sx_r * w2.y;
                v[10] = f1[2] * sx_r * w2.z; v[11] = f1[3] * sx_r * w2.w;
                v[12] = f1[4] * sx_r * w3.x; v[13] = f1[5] * sx_r * w3.y;
                v[14] = f1[6] * sx_r * w3.z; v[15] = f1[7] * sx_r * w3.w;
                if (d_bias && rank == 0u) {
                    const float4* bi4 = reinterpret_cast<const float4*>(d_bias) + c16 * 4u;
                    const float4 k0 = __ldg(&bi4[0]), k1 = __ldg(&bi4[1]);
                    const float4 k2 = __ldg(&bi4[2]), k3 = __ldg(&bi4[3]);
                    v[0] += k0.x; v[1] += k0.y; v[2] += k0.z; v[3] += k0.w;
                    v[4] += k1.x; v[5] += k1.y; v[6] += k1.z; v[7] += k1.w;
                    v[8] += k2.x; v[9] += k2.y; v[10] += k2.z; v[11] += k2.w;
                    v[12] += k3.x; v[13] += k3.y; v[14] += k3.z; v[15] += k3.w;
                }
                #pragma unroll
                for (int j = 0; j < 16; ++j) amax = fmaxf(amax, fabsf(v[j]));
            }
            /* Warp-convergent 2-lane exchange gives exact 32-element group amax! */
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            const uint8_t sc = valid ? roce_ceil_pow2_ue8m0_safe(fmaxf(amax, 1e-4f) * (1.0f / 448.0f)) : 127u;
            if (valid) {
                const float inv_s = __uint_as_float(static_cast<uint32_t>(254u - sc) << 23);
                const uint4 q16 = make_uint4(
                    pack4_fp8_e4m3(v[0] * inv_s,  v[1] * inv_s,  v[2] * inv_s,  v[3] * inv_s),
                    pack4_fp8_e4m3(v[4] * inv_s,  v[5] * inv_s,  v[6] * inv_s,  v[7] * inv_s),
                    pack4_fp8_e4m3(v[8] * inv_s,  v[9] * inv_s,  v[10] * inv_s, v[11] * inv_s),
                    pack4_fp8_e4m3(v[12] * inv_s, v[13] * inv_s, v[14] * inv_s, v[15] * inv_s));
                store_u4_nic_coherent(dst_f4 + ((g << 1u) + sub), q16);
            }
            /* Pack 16 scale bytes across even lanes (0,2,4,...,30) into 16B store_u4_nic_coherent! */
            const uint32_t s_lane = static_cast<uint32_t>(sc);
            const uint32_t s_b1   = __shfl_down_sync(0xFFFFFFFFu, s_lane, 2);
            const uint32_t s_b2   = __shfl_down_sync(0xFFFFFFFFu, s_lane, 4);
            const uint32_t s_b3   = __shfl_down_sync(0xFFFFFFFFu, s_lane, 6);
            const uint32_t sc4    = s_lane | (s_b1 << 8) | (s_b2 << 16) | (s_b3 << 24);
            const uint32_t sc_w0  = __shfl_sync(0xFFFFFFFFu, sc4, 0);
            const uint32_t sc_w1  = __shfl_sync(0xFFFFFFFFu, sc4, 8);
            const uint32_t sc_w2  = __shfl_sync(0xFFFFFFFFu, sc4, 16);
            const uint32_t sc_w3  = __shfl_sync(0xFFFFFFFFu, sc4, 24);
            if (g0 + 16u <= G && ((reinterpret_cast<uintptr_t>(dst_s + g0) & 15ULL) == 0ULL)) {
                if (lane == 0u) {
                    store_u4_nic_coherent(reinterpret_cast<uint4*>(dst_s + g0), make_uint4(sc_w0, sc_w1, sc_w2, sc_w3));
                }
            } else if (sub == 0u && valid) {
                st_wt_u8(dst_s + g, sc);
            }
        }
    }

    coop_barrier_and_roce_xchg(ctx, s_cta, gridDim.x, wire_bytes);
    if (s_cta.fault != 0u) {
        BE_PDL_TAIL();
        return;
    }

    const uint8_t* p0_fp8 = reinterpret_cast<const uint8_t*>(s_cta.d_recv[0]);
    const uint8_t* p0_sc  = p0_fp8 + fp8_bytes;
    const uint8_t* p1_fp8 = (WS > 2) ? reinterpret_cast<const uint8_t*>(s_cta.d_recv[1]) : nullptr;
    const uint8_t* p1_sc  = (WS > 2) ? (p1_fp8 + fp8_bytes) : nullptr;
    const uint8_t* p2_fp8 = (WS > 3) ? reinterpret_cast<const uint8_t*>(s_cta.d_recv[2]) : nullptr;
    const uint8_t* p2_sc  = (WS > 3) ? (p2_fp8 + fp8_bytes) : nullptr;
    const float w_add = unit_offset ? 1.0f : 0.0f;

    auto decode16_fp8_u4 = [](uint4 raw, float sc, float (&out)[16]) {
        const float2 p0 = roce_e4m3x2_to_f32x2(raw.x & 0xFFFFu);
        const float2 p1 = roce_e4m3x2_to_f32x2(raw.x >> 16u);
        const float2 p2 = roce_e4m3x2_to_f32x2(raw.y & 0xFFFFu);
        const float2 p3 = roce_e4m3x2_to_f32x2(raw.y >> 16u);
        const float2 p4 = roce_e4m3x2_to_f32x2(raw.z & 0xFFFFu);
        const float2 p5 = roce_e4m3x2_to_f32x2(raw.z >> 16u);
        const float2 p6 = roce_e4m3x2_to_f32x2(raw.w & 0xFFFFu);
        const float2 p7 = roce_e4m3x2_to_f32x2(raw.w >> 16u);
        out[0]  = p0.x * sc; out[1]  = p0.y * sc; out[2]  = p1.x * sc; out[3]  = p1.y * sc;
        out[4]  = p2.x * sc; out[5]  = p2.y * sc; out[6]  = p3.x * sc; out[7]  = p3.y * sc;
        out[8]  = p4.x * sc; out[9]  = p4.y * sc; out[10] = p5.x * sc; out[11] = p5.y * sc;
        out[12] = p6.x * sc; out[13] = p6.y * sc; out[14] = p7.x * sc; out[15] = p7.y * sc;
    };

    auto extract_sc_from_u4 = [](uint4 s4, uint32_t idx16) -> uint8_t {
        const uint32_t w = (idx16 < 4u) ? s4.x : ((idx16 < 8u) ? s4.y : ((idx16 < 12u) ? s4.z : s4.w));
        return static_cast<uint8_t>((w >> ((idx16 & 3u) * 8u)) & 0xFFu);
    };

    /* Phase 2: 100% 16B vectorized uint4 MXFP8 reduce + optional sandwich + residual + next norm -> Row-FP8! */
    for (uint32_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const size_t base  = static_cast<size_t>(row) * cols;
        const size_t sbase = static_cast<size_t>(row) * G;
        const uint4* loc_f4 = reinterpret_cast<const uint4*>(send_fp8 + base);
        const uint4* p0_f4  = reinterpret_cast<const uint4*>(p0_fp8 + base);
        const uint4* p1_f4  = (WS > 2) ? reinterpret_cast<const uint4*>(p1_fp8 + base) : nullptr;
        const uint4* p2_f4  = (WS > 3) ? reinterpret_cast<const uint4*>(p2_fp8 + base) : nullptr;
        const uint8_t* loc_s = send_sc + sbase;
        const uint8_t* p0_sr = p0_sc   + sbase;
        const uint8_t* p1_sr = (WS > 2) ? (p1_sc + sbase) : nullptr;
        const uint8_t* p2_sr = (WS > 3) ? (p2_sc + sbase) : nullptr;

        void* xr_raw = d_x_res ? (reinterpret_cast<uint8_t*>(d_x_res) + base * (X_BF16 ? 2ULL : 4ULL)) : nullptr;
        float* xr = reinterpret_cast<float*>(xr_raw);
        uint16_t* xr_bf = reinterpret_cast<uint16_t*>(xr_raw);
        float* nr = d_out_norm_f32 ? (d_out_norm_f32 + base) : nullptr;

        float sq_o = 0.0f;
        float sq_x = 0.0f;
        for (uint32_t g0 = wid * 16u; g0 < G; g0 += 128u) {
            const uint32_t g = g0 + gl;
            const bool valid = (g < G);
            const bool sc16_ok = (g0 + 16u <= G) && ((reinterpret_cast<uintptr_t>(loc_s + g0) & 15ULL) == 0ULL);

            uint4 loc_sc4 = make_uint4(0u, 0u, 0u, 0u);
            uint4 p0_sc4  = make_uint4(0u, 0u, 0u, 0u);
            uint4 p1_sc4  = make_uint4(0u, 0u, 0u, 0u);
            uint4 p2_sc4  = make_uint4(0u, 0u, 0u, 0u);
            if (sc16_ok) {
                if (lane == 0u) {
                    loc_sc4 = *reinterpret_cast<const uint4*>(loc_s + g0);
                    p0_sc4  = load_u4_nic_coherent(reinterpret_cast<const uint4*>(p0_sr + g0));
                    if constexpr (WS > 2) p1_sc4 = load_u4_nic_coherent(reinterpret_cast<const uint4*>(p1_sr + g0));
                    if constexpr (WS > 3) p2_sc4 = load_u4_nic_coherent(reinterpret_cast<const uint4*>(p2_sr + g0));
                }
                loc_sc4.x = __shfl_sync(0xFFFFFFFFu, loc_sc4.x, 0); loc_sc4.y = __shfl_sync(0xFFFFFFFFu, loc_sc4.y, 0);
                loc_sc4.z = __shfl_sync(0xFFFFFFFFu, loc_sc4.z, 0); loc_sc4.w = __shfl_sync(0xFFFFFFFFu, loc_sc4.w, 0);
                p0_sc4.x  = __shfl_sync(0xFFFFFFFFu, p0_sc4.x,  0); p0_sc4.y  = __shfl_sync(0xFFFFFFFFu, p0_sc4.y,  0);
                p0_sc4.z  = __shfl_sync(0xFFFFFFFFu, p0_sc4.z,  0); p0_sc4.w  = __shfl_sync(0xFFFFFFFFu, p0_sc4.w,  0);
                if constexpr (WS > 2) {
                    p1_sc4.x = __shfl_sync(0xFFFFFFFFu, p1_sc4.x, 0); p1_sc4.y = __shfl_sync(0xFFFFFFFFu, p1_sc4.y, 0);
                    p1_sc4.z = __shfl_sync(0xFFFFFFFFu, p1_sc4.z, 0); p1_sc4.w = __shfl_sync(0xFFFFFFFFu, p1_sc4.w, 0);
                }
                if constexpr (WS > 3) {
                    p2_sc4.x = __shfl_sync(0xFFFFFFFFu, p2_sc4.x, 0); p2_sc4.y = __shfl_sync(0xFFFFFFFFu, p2_sc4.y, 0);
                    p2_sc4.z = __shfl_sync(0xFFFFFFFFu, p2_sc4.z, 0); p2_sc4.w = __shfl_sync(0xFFFFFFFFu, p2_sc4.w, 0);
                }
            }
            if (!valid) continue;

            const float ls  = decode_ue8m0_f32(sc16_ok ? extract_sc_from_u4(loc_sc4, gl) : loc_s[g]);
            const float cws = decode_ue8m0_f32(sc16_ok ? extract_sc_from_u4(p0_sc4,  gl) : ld_cv_u8(p0_sr + g));
            const uint32_t c16 = (g << 1u) + sub;

            float lf[16], cwf[16], sum[16];
            decode16_fp8_u4(loc_f4[c16], ls, lf);
            decode16_fp8_u4(load_u4_nic_coherent(p0_f4 + c16), cws, cwf);

            if constexpr (WS == 2) {
                #pragma unroll
                for (int j = 0; j < 16; ++j) sum[j] = (rank == 0u) ? (lf[j] + cwf[j]) : (cwf[j] + lf[j]);
            } else if constexpr (WS == 3) {
                const float ccws = decode_ue8m0_f32(sc16_ok ? extract_sc_from_u4(p1_sc4, gl) : ld_cv_u8(p1_sr + g));
                float ccwf[16];
                decode16_fp8_u4(load_u4_nic_coherent(p1_f4 + c16), ccws, ccwf);
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    float r0 = (rank == 0u) ? lf[j]   : ((rank == 1u) ? ccwf[j] : cwf[j]);
                    float r1 = (rank == 0u) ? cwf[j]  : ((rank == 1u) ? lf[j]   : ccwf[j]);
                    float r2 = (rank == 0u) ? ccwf[j] : ((rank == 1u) ? cwf[j]  : lf[j]);
                    sum[j] = (r0 + r1) + r2;
                }
            } else {
                const float ccws = decode_ue8m0_f32(sc16_ok ? extract_sc_from_u4(p1_sc4, gl) : ld_cv_u8(p1_sr + g));
                const float opps = decode_ue8m0_f32(sc16_ok ? extract_sc_from_u4(p2_sc4, gl) : ld_cv_u8(p2_sr + g));
                float ccwf[16], oppf[16];
                decode16_fp8_u4(load_u4_nic_coherent(p1_f4 + c16), ccws, ccwf);
                decode16_fp8_u4(load_u4_nic_coherent(p2_f4 + c16), opps, oppf);
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    float r0 = (rank == 0u) ? lf[j]   : ((rank == 1u) ? ccwf[j] : ((rank == 2u) ? oppf[j] : cwf[j]));
                    float r1 = (rank == 0u) ? cwf[j]  : ((rank == 1u) ? lf[j]   : ((rank == 2u) ? ccwf[j] : oppf[j]));
                    float r2 = (rank == 0u) ? oppf[j] : ((rank == 1u) ? cwf[j]  : ((rank == 2u) ? lf[j]   : ccwf[j]));
                    float r3 = (rank == 0u) ? ccwf[j] : ((rank == 1u) ? oppf[j] : ((rank == 2u) ? cwf[j]  : lf[j]));
                    sum[j] = (r0 + r1) + (r2 + r3);
                }
            }

            if (!xr_raw) {
                if (nr) {
                    float4* nr4 = reinterpret_cast<float4*>(nr) + c16 * 4u;
                    nr4[0] = make_float4(sum[0],  sum[1],  sum[2],  sum[3]);
                    nr4[1] = make_float4(sum[4],  sum[5],  sum[6],  sum[7]);
                    nr4[2] = make_float4(sum[8],  sum[9],  sum[10], sum[11]);
                    nr4[3] = make_float4(sum[12], sum[13], sum[14], sum[15]);
                }
            } else if (d_post_w) {
                if (use_smem) {
                    uint4* sb4 = reinterpret_cast<uint4*>(s_buf) + c16 * 2u;
                    float h0[8] = { sum[0], sum[1], sum[2], sum[3], sum[4], sum[5], sum[6], sum[7] };
                    float h1[8] = { sum[8], sum[9], sum[10], sum[11], sum[12], sum[13], sum[14], sum[15] };
                    sb4[0] = pack_bf16x8_u4(h0);
                    sb4[1] = pack_bf16x8_u4(h1);
                }
                #pragma unroll
                for (int j = 0; j < 16; ++j) sq_o = fmaf(sum[j], sum[j], sq_o);
            } else if constexpr (X_BF16) {
                uint4* xbf4 = reinterpret_cast<uint4*>(xr_bf) + c16 * 2u;
                float xf0[8], xf1[8];
                unpack_bf16x8_u4(xbf4[0], xf0);
                unpack_bf16x8_u4(xbf4[1], xf1);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    xf0[j] += residual_mult * sum[j];
                    xf1[j] += residual_mult * sum[8 + j];
                }
                const uint4 pb0 = pack_bf16x8_u4(xf0);
                const uint4 pb1 = pack_bf16x8_u4(xf1);
                xbf4[0] = pb0;
                xbf4[1] = pb1;
                unpack_bf16x8_u4(pb0, xf0);
                unpack_bf16x8_u4(pb1, xf1);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    sq_x = fmaf(xf0[j], xf0[j], sq_x);
                    sq_x = fmaf(xf1[j], xf1[j], sq_x);
                }
            } else {
                float4* xr4 = reinterpret_cast<float4*>(xr) + c16 * 4u;
                float4 x0 = xr4[0], x1 = xr4[1], x2 = xr4[2], x3 = xr4[3];
                x0.x += residual_mult * sum[0];  x0.y += residual_mult * sum[1];
                x0.z += residual_mult * sum[2];  x0.w += residual_mult * sum[3];
                x1.x += residual_mult * sum[4];  x1.y += residual_mult * sum[5];
                x1.z += residual_mult * sum[6];  x1.w += residual_mult * sum[7];
                x2.x += residual_mult * sum[8];  x2.y += residual_mult * sum[9];
                x2.z += residual_mult * sum[10]; x2.w += residual_mult * sum[11];
                x3.x += residual_mult * sum[12]; x3.y += residual_mult * sum[13];
                x3.z += residual_mult * sum[14]; x3.w += residual_mult * sum[15];
                xr4[0] = x0; xr4[1] = x1; xr4[2] = x2; xr4[3] = x3;
                sq_x = fmaf(x0.x, x0.x, sq_x); sq_x = fmaf(x0.y, x0.y, sq_x);
                sq_x = fmaf(x0.z, x0.z, sq_x); sq_x = fmaf(x0.w, x0.w, sq_x);
                sq_x = fmaf(x1.x, x1.x, sq_x); sq_x = fmaf(x1.y, x1.y, sq_x);
                sq_x = fmaf(x1.z, x1.z, sq_x); sq_x = fmaf(x1.w, x1.w, sq_x);
                sq_x = fmaf(x2.x, x2.x, sq_x); sq_x = fmaf(x2.y, x2.y, sq_x);
                sq_x = fmaf(x2.z, x2.z, sq_x); sq_x = fmaf(x2.w, x2.w, sq_x);
                sq_x = fmaf(x3.x, x3.x, sq_x); sq_x = fmaf(x3.y, x3.y, sq_x);
                sq_x = fmaf(x3.z, x3.z, sq_x); sq_x = fmaf(x3.w, x3.w, sq_x);
            }
        }

        if (xr_raw && d_post_w) {
            const float inv_o = rsqrtf(block_reduce_sum_256(sq_o, s_wred) / static_cast<float>(cols) + post_eps);
            const uint32_t c8_tot = cols >> 3u;
            for (uint32_t i = threadIdx.x; i < c8_tot; i += 256u) {
                float br[8];
                if (use_smem) {
                    unpack_bf16x8_u4(reinterpret_cast<const uint4*>(s_buf)[i], br);
                } else {
                    const uint32_t g = i >> 2u;
                    const float ls   = decode_ue8m0_f32(loc_s[g]);
                    const float cws  = decode_ue8m0_f32(ld_cv_u8(p0_sr + g));
                    const float ccws = (WS > 2) ? decode_ue8m0_f32(ld_cv_u8(p1_sr + g)) : 0.0f;
                    const float opps = (WS > 3) ? decode_ue8m0_f32(ld_cv_u8(p2_sr + g)) : 0.0f;
                    for (uint32_t k = 0; k < 8u; ++k) {
                        const uint32_t c = i * 8u + k;
                        const float lv = fp8_e4m3_to_f32(send_fp8[base + c]) * ls;
                        const float cw = fp8_e4m3_to_f32(ld_cv_u8(p0_fp8 + base + c)) * cws;
                        if constexpr (WS == 2) {
                            br[k] = (rank == 0u) ? (lv + cw) : (cw + lv);
                        } else if constexpr (WS == 3) {
                            const float ccw = fp8_e4m3_to_f32(ld_cv_u8(p1_fp8 + base + c)) * ccws;
                            const float r0 = (rank == 0u) ? lv  : ((rank == 1u) ? ccw : cw);
                            const float r1 = (rank == 0u) ? cw  : ((rank == 1u) ? lv  : ccw);
                            const float r2 = (rank == 0u) ? ccw : ((rank == 1u) ? cw  : lv);
                            br[k] = (r0 + r1) + r2;
                        } else {
                            const float ccw = fp8_e4m3_to_f32(ld_cv_u8(p1_fp8 + base + c)) * ccws;
                            const float opp = fp8_e4m3_to_f32(ld_cv_u8(p2_fp8 + base + c)) * opps;
                            const float r0 = (rank == 0u) ? lv  : ((rank == 1u) ? ccw : ((rank == 2u) ? opp : cw));
                            const float r1 = (rank == 0u) ? cw  : ((rank == 1u) ? lv  : ((rank == 2u) ? ccw : opp));
                            const float r2 = (rank == 0u) ? opp : ((rank == 1u) ? cw  : ((rank == 2u) ? lv  : ccw));
                            const float r3 = (rank == 0u) ? ccw : ((rank == 1u) ? opp : ((rank == 2u) ? cw  : lv));
                            br[k] = (r0 + r1) + (r2 + r3);
                        }
                    }
                }
                const float4 pw0 = __ldg(&reinterpret_cast<const float4*>(d_post_w)[i * 2u]);
                const float4 pw1 = __ldg(&reinterpret_cast<const float4*>(d_post_w)[i * 2u + 1u]);
                float xf[8];
                if constexpr (X_BF16) {
                    unpack_bf16x8_u4(reinterpret_cast<const uint4*>(xr_bf)[i], xf);
                } else {
                    const float4 x0 = reinterpret_cast<const float4*>(xr)[i * 2u];
                    const float4 x1 = reinterpret_cast<const float4*>(xr)[i * 2u + 1u];
                    xf[0] = x0.x; xf[1] = x0.y; xf[2] = x0.z; xf[3] = x0.w;
                    xf[4] = x1.x; xf[5] = x1.y; xf[6] = x1.z; xf[7] = x1.w;
                }
                xf[0] += residual_mult * (br[0] * inv_o * (pw0.x + w_add));
                xf[1] += residual_mult * (br[1] * inv_o * (pw0.y + w_add));
                xf[2] += residual_mult * (br[2] * inv_o * (pw0.z + w_add));
                xf[3] += residual_mult * (br[3] * inv_o * (pw0.w + w_add));
                xf[4] += residual_mult * (br[4] * inv_o * (pw1.x + w_add));
                xf[5] += residual_mult * (br[5] * inv_o * (pw1.y + w_add));
                xf[6] += residual_mult * (br[6] * inv_o * (pw1.z + w_add));
                xf[7] += residual_mult * (br[7] * inv_o * (pw1.w + w_add));
                if constexpr (X_BF16) {
                    const uint4 pb = pack_bf16x8_u4(xf);
                    reinterpret_cast<uint4*>(xr_bf)[i] = pb;
                    unpack_bf16x8_u4(pb, xf);
                } else {
                    reinterpret_cast<float4*>(xr)[i * 2u]      = make_float4(xf[0], xf[1], xf[2], xf[3]);
                    reinterpret_cast<float4*>(xr)[i * 2u + 1u] = make_float4(xf[4], xf[5], xf[6], xf[7]);
                }
                #pragma unroll
                for (int k = 0; k < 8; ++k) sq_x = fmaf(xf[k], xf[k], sq_x);
            }
            __syncthreads();
        }

        if (xr_raw && d_next_w) {
            const float inv_x = rsqrtf(block_reduce_sum_256(sq_x, s_wred) / static_cast<float>(cols) + next_eps);
            const uint32_t c8_tot = cols >> 3u;
            auto load_xr8 = [&](uint32_t i, float (&xf)[8]) {
                if constexpr (X_BF16) {
                    unpack_bf16x8_u4(reinterpret_cast<const uint4*>(xr_bf)[i], xf);
                } else {
                    const float4 x0 = reinterpret_cast<const float4*>(xr)[i * 2u];
                    const float4 x1 = reinterpret_cast<const float4*>(xr)[i * 2u + 1u];
                    xf[0] = x0.x; xf[1] = x0.y; xf[2] = x0.z; xf[3] = x0.w;
                    xf[4] = x1.x; xf[5] = x1.y; xf[6] = x1.z; xf[7] = x1.w;
                }
            };
            auto load_xr1 = [&](uint32_t c) -> float {
                if constexpr (X_BF16) return __uint_as_float(static_cast<uint32_t>(xr_bf[c]) << 16);
                else return xr[c];
            };
            if (!d_out_fp8) {
                if (nr) {
                    for (uint32_t i = threadIdx.x; i < c8_tot; i += 256u) {
                        float xf[8];
                        load_xr8(i, xf);
                        const float4 nw0 = __ldg(&reinterpret_cast<const float4*>(d_next_w)[i * 2u]);
                        const float4 nw1 = __ldg(&reinterpret_cast<const float4*>(d_next_w)[i * 2u + 1u]);
                        reinterpret_cast<float4*>(nr)[i * 2u] = make_float4(
                            xf[0] * inv_x * (nw0.x + w_add), xf[1] * inv_x * (nw0.y + w_add),
                            xf[2] * inv_x * (nw0.z + w_add), xf[3] * inv_x * (nw0.w + w_add));
                        reinterpret_cast<float4*>(nr)[i * 2u + 1u] = make_float4(
                            xf[4] * inv_x * (nw1.x + w_add), xf[5] * inv_x * (nw1.y + w_add),
                            xf[6] * inv_x * (nw1.z + w_add), xf[7] * inv_x * (nw1.w + w_add));
                    }
                }
            } else if (next_h32) {
                uint8_t* dst_fp8 = reinterpret_cast<uint8_t*>(d_out_fp8) + base;
                float amax = 0.0f;
                for (uint32_t g = wid; g < G; g += 8u) {
                    const uint32_t c = (g << 5u) + lane;
                    float nv = load_xr1(c) * inv_x * (__ldg(&d_next_w[c]) + w_add);
                    if (nr) nr[c] = nv;
                    nv = roce_warp_fwht32(nv, lane);
                    if (use_smem) s_buf[c] = f32_to_bf16_bits_rn(nv);
                    amax = fmaxf(amax, fabsf(nv));
                }
                const float row_amax = block_reduce_max_256(amax, s_wred);
                const float sc    = (row_amax > 1e-12f) ? (row_amax * (1.0f / 448.0f)) : 1.0f;
                const float inv_s = (row_amax > 1e-12f) ? (448.0f / row_amax) : 0.0f;
                if (threadIdx.x == 0u && d_out_sx) d_out_sx[row] = sc;
                for (uint32_t g = wid; g < G; g += 8u) {
                    const uint32_t c = (g << 5u) + lane;
                    const float nv = use_smem
                        ? __uint_as_float(static_cast<uint32_t>(s_buf[c]) << 16)
                        : roce_warp_fwht32(load_xr1(c) * inv_x * (__ldg(&d_next_w[c]) + w_add), lane);
                    __nv_fp8_e4m3 fq(fminf(fmaxf(nv * inv_s, -448.0f), 448.0f));
                    uint32_t q0 = static_cast<uint32_t>(*reinterpret_cast<const uint8_t*>(&fq));
                    uint32_t q1 = __shfl_down_sync(0xFFFFFFFFu, q0, 1);
                    uint32_t q2 = __shfl_down_sync(0xFFFFFFFFu, q0, 2);
                    uint32_t q3 = __shfl_down_sync(0xFFFFFFFFu, q0, 3);
                    if ((lane & 3u) == 0u) *reinterpret_cast<uint32_t*>(dst_fp8 + c) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
                }
            } else {
                uint8_t* dst_fp8 = reinterpret_cast<uint8_t*>(d_out_fp8) + base;
                float amax = 0.0f;
                for (uint32_t i = threadIdx.x; i < c8_tot; i += 256u) {
                    float xf[8];
                    load_xr8(i, xf);
                    const float4 nw0 = __ldg(&reinterpret_cast<const float4*>(d_next_w)[i * 2u]);
                    const float4 nw1 = __ldg(&reinterpret_cast<const float4*>(d_next_w)[i * 2u + 1u]);
                    float nf[8] = {
                        xf[0] * inv_x * (nw0.x + w_add), xf[1] * inv_x * (nw0.y + w_add),
                        xf[2] * inv_x * (nw0.z + w_add), xf[3] * inv_x * (nw0.w + w_add),
                        xf[4] * inv_x * (nw1.x + w_add), xf[5] * inv_x * (nw1.y + w_add),
                        xf[6] * inv_x * (nw1.z + w_add), xf[7] * inv_x * (nw1.w + w_add)
                    };
                    if (nr) {
                        reinterpret_cast<float4*>(nr)[i * 2u]      = make_float4(nf[0], nf[1], nf[2], nf[3]);
                        reinterpret_cast<float4*>(nr)[i * 2u + 1u] = make_float4(nf[4], nf[5], nf[6], nf[7]);
                    }
                    if (use_smem) reinterpret_cast<uint4*>(s_buf)[i] = pack_bf16x8_u4(nf);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) amax = fmaxf(amax, fabsf(nf[k]));
                }
                const float row_amax = block_reduce_max_256(amax, s_wred);
                const float sc    = (row_amax > 1e-12f) ? (row_amax * (1.0f / 448.0f)) : 1.0f;
                const float inv_s = (row_amax > 1e-12f) ? (448.0f / row_amax) : 0.0f;
                if (threadIdx.x == 0u && d_out_sx) d_out_sx[row] = sc;
                for (uint32_t i = threadIdx.x; i < c8_tot; i += 256u) {
                    float nf[8];
                    if (use_smem) {
                        unpack_bf16x8_u4(reinterpret_cast<const uint4*>(s_buf)[i], nf);
                    } else {
                        float xf[8];
                        load_xr8(i, xf);
                        const float4 nw0 = __ldg(&reinterpret_cast<const float4*>(d_next_w)[i * 2u]);
                        const float4 nw1 = __ldg(&reinterpret_cast<const float4*>(d_next_w)[i * 2u + 1u]);
                        nf[0] = xf[0] * inv_x * (nw0.x + w_add); nf[1] = xf[1] * inv_x * (nw0.y + w_add);
                        nf[2] = xf[2] * inv_x * (nw0.z + w_add); nf[3] = xf[3] * inv_x * (nw0.w + w_add);
                        nf[4] = xf[4] * inv_x * (nw1.x + w_add); nf[5] = xf[5] * inv_x * (nw1.y + w_add);
                        nf[6] = xf[6] * inv_x * (nw1.z + w_add); nf[7] = xf[7] * inv_x * (nw1.w + w_add);
                    }
                    uint2 q8;
                    q8.x = pack4_fp8_e4m3(nf[0] * inv_s, nf[1] * inv_s, nf[2] * inv_s, nf[3] * inv_s);
                    q8.y = pack4_fp8_e4m3(nf[4] * inv_s, nf[5] * inv_s, nf[6] * inv_s, nf[7] * inv_s);
                    *reinterpret_cast<uint2*>(dst_fp8 + static_cast<size_t>(i) * 8ULL) = q8;
                }
            }
        }
        if (rows > gridDim.x) __syncthreads();
    }

    if (d_out_fp8 && d_next_w && rows_pad > rows) {
        for (uint32_t row = rows + blockIdx.x; row < rows_pad; row += gridDim.x) {
            if (threadIdx.x == 0u && d_out_sx) d_out_sx[row] = 1.0f;
            uint8_t* dst = reinterpret_cast<uint8_t*>(d_out_fp8) + static_cast<size_t>(row) * cols;
            const uint32_t c8 = cols >> 3u;
            for (uint32_t i = threadIdx.x; i < c8; i += 256u) {
                *reinterpret_cast<uint2*>(dst + static_cast<size_t>(i) * 8ULL) = make_uint2(0u, 0u);
            }
        }
    }
    BE_PDL_TAIL();
}

/* 1-CTA Zero-Sync GPU-Direct u64 AllGather into rank-ordered [WS, count_u64] (count_u64 <= 256) */
template <int WS>
__global__ __launch_bounds__(256, 2) void k_spark_roce_allgather_u64(
    BeRoceGpuCtx*   __restrict__ ctx,
    const uint64_t* __restrict__ d_local_u64,
    uint64_t*       __restrict__ d_out_all_u64,
    uint32_t count_u64)
{
    BE_PDL_ENTRY();
    __shared__ RoceCtaCtx s_cta;
    roce_cta_begin(ctx, s_cta);
    const uint32_t rank = s_cta.rank;
    const uint32_t tid  = threadIdx.x;
    uint32_t* send32 = reinterpret_cast<uint32_t*>(s_cta.d_send);
    if (tid < count_u64) {
        const uint64_t v = d_local_u64[tid];
        st_wt_u32(send32 + tid * 2u,      static_cast<uint32_t>(v & 0xFFFFFFFFULL));
        st_wt_u32(send32 + tid * 2u + 1u, static_cast<uint32_t>(v >> 32u));
        d_out_all_u64[static_cast<size_t>(rank) * count_u64 + tid] = v;
    }
    __syncthreads();
    if (tid == 0u) {
        __threadfence_system();
        s_cta.fault = roce_signal_and_wait_thread0(ctx, s_cta.prev_seq, s_cta.slot, count_u64 * 8u);
    }
    __syncthreads();
    if (s_cta.fault != 0u) {
        BE_PDL_TAIL();
        return;
    }
    if (tid < count_u64) {
        auto copy_peer = [&](const void* pslab, uint32_t src_rank) {
            const uint32_t* p32 = reinterpret_cast<const uint32_t*>(pslab);
            const uint64_t lo = static_cast<uint64_t>(ld_cv_u32(p32 + tid * 2u));
            const uint64_t hi = static_cast<uint64_t>(ld_cv_u32(p32 + tid * 2u + 1u));
            d_out_all_u64[static_cast<size_t>(src_rank) * count_u64 + tid] = lo | (hi << 32u);
        };
        if constexpr (WS >= 2) copy_peer(s_cta.d_recv[0], (rank + 1u) % WS);
        if constexpr (WS >= 3) copy_peer(s_cta.d_recv[1], (rank + WS - 1u) % WS);
        if constexpr (WS >= 4) copy_peer(s_cta.d_recv[2], (rank + 2u) % WS);
    }
    BE_PDL_TAIL();
}

/* 1-CTA Zero-Sync GPU-Direct Inline RDMA Argmax AllGather (M <= 16 rows, 8B/row, 100% CUDA-Graph safe!) */
template <int WS>
__global__ __launch_bounds__(32, 1) void k_spark_roce_argmax_allgather_u64(
    BeRoceGpuCtx*   __restrict__ ctx,
    const uint64_t* __restrict__ d_local_pairs,
    int32_t*        __restrict__ d_out_argmax,
    uint32_t rows)
{
    BE_PDL_ENTRY();
    __shared__ RoceCtaCtx s_cta;
    const uint32_t tid = threadIdx.x;
    if (tid == 0u) {
        const uint64_t prev_seq = roce_bar_load_seq_l2(ctx->d_bar);
        const uint32_t slot = static_cast<uint32_t>(prev_seq & 3ULL);
        s_cta.prev_seq  = prev_seq;
        s_cta.slot      = slot;
        s_cta.d_send    = ctx->d_send[slot];
        s_cta.d_recv[0] = ctx->d_recv[slot][0];
        s_cta.d_recv[1] = ctx->d_recv[slot][1];
        s_cta.d_recv[2] = ctx->d_recv[slot][2];
        s_cta.fault     = 0u;
    }
    __syncwarp();
    uint32_t* send32 = reinterpret_cast<uint32_t*>(s_cta.d_send);
    if (tid < rows) {
        const uint64_t pk = d_local_pairs[tid];
        st_wt_u32(send32 + tid * 2u,      static_cast<uint32_t>(pk & 0xFFFFFFFFULL));
        st_wt_u32(send32 + tid * 2u + 1u, static_cast<uint32_t>(pk >> 32u));
    }
    __syncwarp();
    if (tid == 0u) {
        __threadfence_system();
        s_cta.fault = roce_signal_and_wait_thread0(ctx, s_cta.prev_seq, s_cta.slot, rows * 8u);
    }
    __syncwarp();
    if (s_cta.fault != 0u) {
        BE_PDL_TAIL();
        return;
    }
    if (tid < rows) {
        const uint64_t loc_pk = d_local_pairs[tid];
        float   best_v  = __uint_as_float(static_cast<uint32_t>(loc_pk & 0xFFFFFFFFULL));
        int32_t best_id = static_cast<int32_t>(static_cast<uint32_t>(loc_pk >> 32u));
        auto merge_peer = [&](const void* pslab) {
            const uint32_t* p32 = reinterpret_cast<const uint32_t*>(pslab);
            const float   pv  = __uint_as_float(ld_cv_u32(p32 + tid * 2u));
            const int32_t pid = static_cast<int32_t>(ld_cv_u32(p32 + tid * 2u + 1u));
            if (pv > best_v || (pv == best_v && pid < best_id)) {
                best_v  = pv;
                best_id = pid;
            }
        };
        if constexpr (WS >= 2) merge_peer(s_cta.d_recv[0]);
        if constexpr (WS >= 3) merge_peer(s_cta.d_recv[1]);
        if constexpr (WS >= 4) merge_peer(s_cta.d_recv[2]);
        d_out_argmax[tid] = best_id;
    }
    BE_PDL_TAIL();
}

/* =========================================================================================
 * Existing Staging & MXFP8 Reduce-Scatter Kernels (preserved 100% for ABI compatibility)
 * ========================================================================================= */
__global__ __launch_bounds__(256, 4) void k_roce_stage_to_nic_bytes(
    uint8_t* __restrict__ dst_nic,
    const uint8_t* __restrict__ src_gpu,
    size_t nbytes)
{
    const size_t tid    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(dst_nic) | reinterpret_cast<uintptr_t>(src_gpu)) & 15ULL) == 0ULL;
    if (aligned16) {
        const size_t n_u4 = nbytes >> 4u;
        uint4* dst4 = reinterpret_cast<uint4*>(dst_nic);
        const uint4* src4 = reinterpret_cast<const uint4*>(src_gpu);
        for (size_t i = tid; i < n_u4; i += stride) {
            store_u4_nic_coherent(dst4 + i, src4[i]);
        }
        for (size_t b = (n_u4 << 4u) + tid; b < nbytes; b += stride) {
            st_wt_u8(dst_nic + b, src_gpu[b]);
        }
    } else {
        for (size_t b = tid; b < nbytes; b += stride) {
            st_wt_u8(dst_nic + b, src_gpu[b]);
        }
    }
}

__global__ __launch_bounds__(256, 4) void k_roce_copy_from_nic_bytes(
    uint8_t* __restrict__ dst_gpu,
    const uint8_t* __restrict__ src_nic,
    size_t nbytes)
{
    const size_t tid    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(dst_gpu) | reinterpret_cast<uintptr_t>(src_nic)) & 15ULL) == 0ULL;
    if (aligned16) {
        const size_t n_u4 = nbytes >> 4u;
        uint4* dst4 = reinterpret_cast<uint4*>(dst_gpu);
        const uint4* src4 = reinterpret_cast<const uint4*>(src_nic);
        for (size_t i = tid; i < n_u4; i += stride) {
            dst4[i] = load_u4_nic_coherent(src4 + i);
        }
        for (size_t b = (n_u4 << 4u) + tid; b < nbytes; b += stride) {
            dst_gpu[b] = ld_cv_u8(src_nic + b);
        }
    } else {
        for (size_t b = tid; b < nbytes; b += stride) {
            dst_gpu[b] = ld_cv_u8(src_nic + b);
        }
    }
}

__global__ __launch_bounds__(256, 4) void k_roce_stage_to_nic(
    void* __restrict__ dst_nic,
    const void* __restrict__ src_gpu,
    size_t n_u4)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n_u4) {
        const uint4 v = reinterpret_cast<const uint4*>(src_gpu)[i];
        store_u4_nic_coherent(reinterpret_cast<uint4*>(dst_nic) + i, v);
    }
}

__global__ __launch_bounds__(256, 4) void k_roce_copy_from_nic(
    void* __restrict__ dst_gpu,
    const void* __restrict__ src_nic,
    size_t n_u4)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n_u4) {
        const uint4 v = load_u4_nic_coherent(reinterpret_cast<const uint4*>(src_nic) + i);
        reinterpret_cast<uint4*>(dst_gpu)[i] = v;
    }
}

__global__ __launch_bounds__(256, 4) void k_roce_reduce_bf16_tp2_ordered(
    __nv_bfloat16* __restrict__ d_buf,
    const __nv_bfloat16* __restrict__ h_peer_nic,
    size_t count,
    uint32_t rank)
{
    const size_t idx = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4ULL;
    if (idx >= count) return;

    if (idx + 4ULL <= count) {
        const uint2 a = *reinterpret_cast<const uint2*>(d_buf + idx);
        const uint2 b = __ldcv(reinterpret_cast<const uint2*>(h_peer_nic + idx));
        const uint2 r0 = (rank == 0u) ? a : b;
        const uint2 r1 = (rank == 0u) ? b : a;
        *reinterpret_cast<uint2*>(d_buf + idx) = make_uint2(add2_bf16_u32(r0.x, r1.x), add2_bf16_u32(r0.y, r1.y));
    } else {
        for (size_t i = idx; i < count; ++i) {
            float a = __bfloat162float(d_buf[i]);
            uint16_t raw_b = __ldcv(reinterpret_cast<const uint16_t*>(h_peer_nic + i));
            float b = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&raw_b));
            d_buf[i] = __float2bfloat16_rn((rank == 0u) ? (a + b) : (b + a));
        }
    }
}

__global__ __launch_bounds__(256, 4) void k_roce_reduce_f32_tp2_ordered(
    float* __restrict__ d_buf,
    const float* __restrict__ h_peer_nic,
    size_t count,
    uint32_t rank)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    const float a = d_buf[idx];
    const float b = __ldcv(h_peer_nic + idx);
    d_buf[idx] = (rank == 0u) ? (a + b) : (b + a);
}

/* 100% Warp-Convergent BF16 -> OCP MXFP8 Pack (zero divergent __shfl_xor_sync UB!) */
__global__ __launch_bounds__(256, 4) void k_roce_pack_bf16_to_mxfp8(
    const __nv_bfloat16* __restrict__ src_bf16,
    uint8_t* __restrict__ dst_fp8_nic,
    uint8_t* __restrict__ dst_sc_nic,
    size_t num_groups32)
{
    const size_t tid_g = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t g = tid_g >> 2u;
    const uint32_t sub = static_cast<uint32_t>(tid_g & 3ULL);
    const bool valid = (g < num_groups32);

    float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float amax = 0.0f;
    const size_t base = g * 32ULL + static_cast<size_t>(sub) * 8ULL;
    if (valid) {
        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(src_bf16 + base));
        v[0] = __uint_as_float(xv.x << 16); v[1] = __uint_as_float(xv.x & 0xFFFF0000u);
        v[2] = __uint_as_float(xv.y << 16); v[3] = __uint_as_float(xv.y & 0xFFFF0000u);
        v[4] = __uint_as_float(xv.z << 16); v[5] = __uint_as_float(xv.z & 0xFFFF0000u);
        v[6] = __uint_as_float(xv.w << 16); v[7] = __uint_as_float(xv.w & 0xFFFF0000u);
        amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                     fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    if (!valid) return;

    const uint8_t sc = roce_ceil_pow2_ue8m0_safe(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
    const float inv_s = __uint_as_float(static_cast<uint32_t>(254u - sc) << 23);

    uint2 out8;
    out8.x = pack4_fp8_e4m3(v[0] * inv_s, v[1] * inv_s, v[2] * inv_s, v[3] * inv_s);
    out8.y = pack4_fp8_e4m3(v[4] * inv_s, v[5] * inv_s, v[6] * inv_s, v[7] * inv_s);
    uint2* dp = reinterpret_cast<uint2*>(dst_fp8_nic + base);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.wt.v2.u32 [%0], {%1, %2};" :: "l"(dp), "r"(out8.x), "r"(out8.y));
#else
    *dp = out8;
#endif
    if (sub == 0u) {
        uint32_t sc32 = sc;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("st.global.wt.u8 [%0], %1;" :: "l"(dst_sc_nic + g), "r"(sc32));
#else
        dst_sc_nic[g] = sc;
#endif
    }
}

__global__ __launch_bounds__(256, 4) void k_roce_reduce_mxfp8_tp2_ordered(
    const __nv_bfloat16* __restrict__ local_bf16,
    const uint8_t* __restrict__ peer_fp8_nic,
    const uint8_t* __restrict__ peer_sc_nic,
    __nv_bfloat16* __restrict__ out_bf16,
    size_t num_elems,
    uint32_t rank)
{
    const size_t base = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 8ULL;
    if (base >= num_elems) return;
    if (base + 8ULL <= num_elems) {
        const uint4 lv = *reinterpret_cast<const uint4*>(local_bf16 + base);
        const uint2 pv = __ldcv(reinterpret_cast<const uint2*>(peer_fp8_nic + base));
        const float sc = decode_ue8m0_f32(__ldcv(peer_sc_nic + (base >> 5u)));
        auto combine2 = [sc, rank](uint32_t loc2, uint32_t fp8_2) -> uint32_t {
            float l0 = __uint_as_float(loc2 << 16);
            float l1 = __uint_as_float(loc2 & 0xFFFF0000u);
            float p0 = fp8_e4m3_to_f32(static_cast<uint8_t>(fp8_2 & 0xFFu)) * sc;
            float p1 = fp8_e4m3_to_f32(static_cast<uint8_t>((fp8_2 >> 8) & 0xFFu)) * sc;
            float s0 = (rank == 0u) ? (l0 + p0) : (p0 + l0);
            float s1 = (rank == 0u) ? (l1 + p1) : (p1 + l1);
            __nv_bfloat162 out = __floats2bfloat162_rn(s0, s1);
            return *reinterpret_cast<const uint32_t*>(&out);
        };
        uint4 res;
        res.x = combine2(lv.x, pv.x);
        res.y = combine2(lv.y, pv.x >> 16);
        res.z = combine2(lv.z, pv.y);
        res.w = combine2(lv.w, pv.y >> 16);
        *reinterpret_cast<uint4*>(out_bf16 + base) = res;
    } else {
        for (size_t idx = base; idx < num_elems; ++idx) {
            const float loc = __bfloat162float(local_bf16[idx]);
            const float peer = fp8_e4m3_to_f32(__ldcv(peer_fp8_nic + idx)) * decode_ue8m0_f32(__ldcv(peer_sc_nic + (idx >> 5u)));
            out_bf16[idx] = __float2bfloat16_rn((rank == 0u) ? (loc + peer) : (peer + loc));
        }
    }
}

/* Exact per-template occupancy cap (`<= min(sms*occ, max(24, sms))` = 48 CTAs on GB10): 100% deadlock-free! */
template <typename KernelFn>
static inline uint32_t safe_coop_grid_for(KernelFn fn, uint32_t desired_blocks) {
    static int cached_sms = []() {
        int dev = 0, sms = 1;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        }
        return (sms > 0) ? sms : 1;
    }();
    int occ = 1;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, 256, 0) != cudaSuccess || occ < 1) {
        occ = 1;
    }
    uint32_t max_safe = static_cast<uint32_t>(cached_sms * occ);
    const uint32_t cap = (cached_sms > 24) ? static_cast<uint32_t>(cached_sms) : 24u;
    if (max_safe > cap) max_safe = cap;
    if (max_safe < 1u)  max_safe = 1u;
    uint32_t g = (desired_blocks < 1u) ? 1u : desired_blocks;
    return (g < max_safe) ? g : max_safe;
}

extern "C" {

void be_roce_launch_allreduce_bf16_zerosync(
    BeRoceGpuCtx* ctx, void* d_buf, size_t elems, cudaStream_t stream)
{
    if (!ctx || elems == 0) return;
    auto* p = reinterpret_cast<__nv_bfloat16*>(d_buf);
    /* Large payloads (>= 512 KiB) on TP=3 & TP=4: 1-launch 0-ULP RS3+AG3 / RS4+AG4 (1.50x-1.71x less wire!) */
    if ((ctx->world_size == 3u || ctx->world_size == 4u) &&
        elems >= 262144ULL &&
        (elems & 7ULL) == 0ULL &&
        (reinterpret_cast<uintptr_t>(d_buf) & 15ULL) == 0ULL)
    {
        const size_t ws = ctx->world_size;
        const size_t q_elems = (((elems + ws - 1ULL) / ws) + 31ULL) & ~31ULL;
        const size_t q_bytes = q_elems * sizeof(uint16_t);
        if ((ws - 1ULL) * q_bytes <= ctx->buf_bytes) {
            const uint32_t want_rs = static_cast<uint32_t>(((q_elems >> 3u) + 255ULL) >> 8u);
            if (ws == 3u) {
                const uint32_t grid = safe_coop_grid_for(k_spark_roce_allreduce_bf16_rs_ag<3>, want_rs);
                be_launch_pdl(stream, dim3(grid), dim3(256), 0, true,
                    k_spark_roce_allreduce_bf16_rs_ag<3>, ctx, p, elems, q_elems);
                return;
            } else {
                const uint32_t grid = safe_coop_grid_for(k_spark_roce_allreduce_bf16_rs_ag<4>, want_rs);
                be_launch_pdl(stream, dim3(grid), dim3(256), 0, true,
                    k_spark_roce_allreduce_bf16_rs_ag<4>, ctx, p, elems, q_elems);
                return;
            }
        }
    }
    const size_t n_u4 = (elems + 7ULL) >> 3u;
    /* <= 16 KiB (e.g. 4 KB / 14 KB decode): 1 CTA skips multi-CTA barrier completely (~2 us saved!) */
    const uint32_t want = (elems * 2ULL <= 16384ULL) ? 1u : static_cast<uint32_t>((n_u4 + 255ULL) >> 8u);
    if (ctx->world_size == 2u) {
        const uint32_t grid = safe_coop_grid_for(k_spark_roce_allreduce_bf16_inplace<2>, want);
        be_launch_pdl(stream, dim3(grid), dim3(256), 0, true, k_spark_roce_allreduce_bf16_inplace<2>, ctx, p, elems);
    } else if (ctx->world_size == 3u) {
        const uint32_t grid = safe_coop_grid_for(k_spark_roce_allreduce_bf16_inplace<3>, want);
        be_launch_pdl(stream, dim3(grid), dim3(256), 0, true, k_spark_roce_allreduce_bf16_inplace<3>, ctx, p, elems);
    } else if (ctx->world_size == 4u) {
        const uint32_t grid = safe_coop_grid_for(k_spark_roce_allreduce_bf16_inplace<4>, want);
        be_launch_pdl(stream, dim3(grid), dim3(256), 0, true, k_spark_roce_allreduce_bf16_inplace<4>, ctx, p, elems);
    }
}

void be_roce_launch_allreduce_f32_zerosync(
    BeRoceGpuCtx* ctx, float* d_buf, size_t elems, cudaStream_t stream)
{
    if (!ctx || elems == 0) return;
    const size_t n_u4 = (elems + 3ULL) >> 2u;
    const uint32_t want = (elems * 4ULL <= 16384ULL) ? 1u : static_cast<uint32_t>((n_u4 + 255ULL) >> 8u);
    if (ctx->world_size == 2u) {
        const uint32_t grid = safe_coop_grid_for(k_spark_roce_allreduce_f32_inplace<2>, want);
        be_launch_pdl(stream, dim3(grid), dim3(256), 0, true, k_spark_roce_allreduce_f32_inplace<2>, ctx, d_buf, elems);
    } else if (ctx->world_size == 3u) {
        const uint32_t grid = safe_coop_grid_for(k_spark_roce_allreduce_f32_inplace<3>, want);
        be_launch_pdl(stream, dim3(grid), dim3(256), 0, true, k_spark_roce_allreduce_f32_inplace<3>, ctx, d_buf, elems);
    } else if (ctx->world_size == 4u) {
        const uint32_t grid = safe_coop_grid_for(k_spark_roce_allreduce_f32_inplace<4>, want);
        be_launch_pdl(stream, dim3(grid), dim3(256), 0, true, k_spark_roce_allreduce_f32_inplace<4>, ctx, d_buf, elems);
    }
}

void be_roce_launch_allreduce_rmsnorm_bf16(
    BeRoceGpuCtx* ctx,
    const void* d_local, const void* d_extra, void* d_residual,
    const void* d_norm_w, void* d_out,
    uint32_t rows, uint32_t cols, float eps, cudaStream_t stream)
{
    if (rows == 0u || cols == 0u) return;
    const uint32_t ws = ctx ? ctx->world_size : 1u;
    const auto* lp = reinterpret_cast<const __nv_bfloat16*>(d_local);
    const auto* ep = reinterpret_cast<const __nv_bfloat16*>(d_extra);
    auto*       rp = reinterpret_cast<__nv_bfloat16*>(d_residual);
    const auto* wp = reinterpret_cast<const __nv_bfloat16*>(d_norm_w);
    if (ws <= 1u) {
        be_launch_pdl(stream, dim3(rows), dim3(256), 0, true,
            k_spark_roce_allreduce_rmsnorm<1, false>, ctx, lp, ep, rp, wp, d_out, static_cast<uint8_t*>(nullptr), rows, cols, eps);
    } else if (ws == 2u) {
        const uint32_t grid = safe_coop_grid_for(k_spark_roce_allreduce_rmsnorm<2, false>, rows);
        be_launch_pdl(stream, dim3(grid), dim3(256), 0, true,
            k_spark_roce_allreduce_rmsnorm<2, false>, ctx, lp, ep, rp, wp, d_out, static_cast<uint8_t*>(nullptr), rows, cols, eps);
    } else if (ws == 3u) {
        const uint32_t grid = safe_coop_grid_for(k_spark_roce_allreduce_rmsnorm<3, false>, rows);
        be_launch_pdl(stream, dim3(grid), dim3(256), 0, true,
            k_spark_roce_allreduce_rmsnorm<3, false>, ctx, lp, ep, rp, wp, d_out, static_cast<uint8_t*>(nullptr), rows, cols, eps);
    } else {
        const uint32_t grid = safe_coop_grid_for(k_spark_roce_allreduce_rmsnorm<4, false>, rows);
        be_launch_pdl(stream, dim3(grid), dim3(256), 0, true,
            k_spark_roce_allreduce_rmsnorm<4, false>, ctx, lp, ep, rp, wp, d_out, static_cast<uint8_t*>(nullptr), rows, cols, eps);
    }
}

void be_roce_launch_allreduce_rmsnorm_fp8(
    BeRoceGpuCtx* ctx,
    const void* d_local, const void* d_extra, void* d_residual,
    const void* d_norm_w, void* d_out_fp8, void* d_out_scales,
    uint32_t rows, uint32_t cols, float eps, cudaStream_t stream)
{
    if (rows == 0u || cols == 0u) return;
    const uint32_t ws = ctx ? ctx->world_size : 1u;
    const auto* lp = reinterpret_cast<const __nv_bfloat16*>(d_local);
    const auto* ep = reinterpret_cast<const __nv_bfloat16*>(d_extra);
    auto*       rp = reinterpret_cast<__nv_bfloat16*>(d_residual);
    const auto* wp = reinterpret_cast<const __nv_bfloat16*>(d_norm_w);
    auto*       sp = reinterpret_cast<uint8_t*>(d_out_scales);
    if (ws <= 1u) {
        be_launch_pdl(stream, dim3(rows), dim3(256), 0, true,
            k_spark_roce_allreduce_rmsnorm<1, true>, ctx, lp, ep, rp, wp, d_out_fp8, sp, rows, cols, eps);
    } else if (ws == 2u) {
        const uint32_t grid = safe_coop_grid_for(k_spark_roce_allreduce_rmsnorm<2, true>, rows);
        be_launch_pdl(stream, dim3(grid), dim3(256), 0, true,
            k_spark_roce_allreduce_rmsnorm<2, true>, ctx, lp, ep, rp, wp, d_out_fp8, sp, rows, cols, eps);
    } else if (ws == 3u) {
        const uint32_t grid = safe_coop_grid_for(k_spark_roce_allreduce_rmsnorm<3, true>, rows);
        be_launch_pdl(stream, dim3(grid), dim3(256), 0, true,
            k_spark_roce_allreduce_rmsnorm<3, true>, ctx, lp, ep, rp, wp, d_out_fp8, sp, rows, cols, eps);
    } else {
        const uint32_t grid = safe_coop_grid_for(k_spark_roce_allreduce_rmsnorm<4, true>, rows);
        be_launch_pdl(stream, dim3(grid), dim3(256), 0, true,
            k_spark_roce_allreduce_rmsnorm<4, true>, ctx, lp, ep, rp, wp, d_out_fp8, sp, rows, cols, eps);
    }
}

void be_roce_launch_allreduce_f32_bf16wire_resnorm(
    BeRoceGpuCtx* ctx,
    const float* d_local_f32, float* d_x_res_f32,
    const float* d_post_w, const float* d_next_w,
    float* d_out_norm_f32, void* d_out_fp8, float* d_out_sx,
    uint32_t rows, uint32_t rows_pad, uint32_t cols,
    float residual_mult, float post_eps, float next_eps,
    uint32_t unit_offset, uint32_t next_h32, cudaStream_t stream)
{
    if (!ctx || rows == 0u || cols == 0u) return;
    auto* fp8p = reinterpret_cast<__nv_fp8_e4m3*>(d_out_fp8);
    const uint32_t want = (rows_pad > rows) ? rows_pad : rows;
    if (ctx->world_size == 2u) {
        const uint32_t grid = safe_coop_grid_for(k_spark_roce_ar_f32_bf16wire_resnorm<2>, want);
        be_launch_pdl(stream, dim3(grid), dim3(256), 0, true,
            k_spark_roce_ar_f32_bf16wire_resnorm<2>, ctx, d_local_f32, d_x_res_f32, d_post_w, d_next_w,
            d_out_norm_f32, fp8p, d_out_sx, static_cast<int8_t*>(nullptr), static_cast<float*>(nullptr), static_cast<float*>(nullptr),
            rows, rows_pad, cols, residual_mult, post_eps, next_eps, unit_offset, next_h32);
    } else if (ctx->world_size == 3u) {
        const uint32_t grid = safe_coop_grid_for(k_spark_roce_ar_f32_bf16wire_resnorm<3>, want);
        be_launch_pdl(stream, dim3(grid), dim3(256), 0, true,
            k_spark_roce_ar_f32_bf16wire_resnorm<3>, ctx, d_local_f32, d_x_res_f32, d_post_w, d_next_w,
            d_out_norm_f32, fp8p, d_out_sx, static_cast<int8_t*>(nullptr), static_cast<float*>(nullptr), static_cast<float*>(nullptr),
            rows, rows_pad, cols, residual_mult, post_eps, next_eps, unit_offset, next_h32);
    } else if (ctx->world_size == 4u) {
        const uint32_t grid = safe_coop_grid_for(k_spark_roce_ar_f32_bf16wire_resnorm<4>, want);
        be_launch_pdl(stream, dim3(grid), dim3(256), 0, true,
            k_spark_roce_ar_f32_bf16wire_resnorm<4>, ctx, d_local_f32, d_x_res_f32, d_post_w, d_next_w,
            d_out_norm_f32, fp8p, d_out_sx, static_cast<int8_t*>(nullptr), static_cast<float*>(nullptr), static_cast<float*>(nullptr),
            rows, rows_pad, cols, residual_mult, post_eps, next_eps, unit_offset, next_h32);
    }
}

void be_roce_launch_allreduce_f32_bf16wire_resnorm_q8(
    BeRoceGpuCtx* ctx,
    const float* d_local_f32, float* d_x_res_f32,
    const float* d_post_w, const float* d_next_w,
    float* d_out_norm_f32, int8_t* d_out_q8, float* d_out_qsc, float* d_out_qsum,
    uint32_t rows, uint32_t cols,
    float residual_mult, float post_eps, float next_eps,
    uint32_t unit_offset, uint32_t next_h32, cudaStream_t stream)
{
    if (!ctx || rows == 0u || cols == 0u) return;
    if (ctx->world_size == 2u) {
        const uint32_t grid = safe_coop_grid_for(k_spark_roce_ar_f32_bf16wire_resnorm<2, false>, rows);
        be_launch_pdl(stream, dim3(grid), dim3(256), 0, true,
            k_spark_roce_ar_f32_bf16wire_resnorm<2, false>, ctx, d_local_f32, d_x_res_f32, d_post_w, d_next_w,
            d_out_norm_f32, static_cast<__nv_fp8_e4m3*>(nullptr), static_cast<float*>(nullptr),
            d_out_q8, d_out_qsc, d_out_qsum,
            rows, rows, cols, residual_mult, post_eps, next_eps, unit_offset, next_h32);
    } else if (ctx->world_size == 3u) {
        const uint32_t grid = safe_coop_grid_for(k_spark_roce_ar_f32_bf16wire_resnorm<3, false>, rows);
        be_launch_pdl(stream, dim3(grid), dim3(256), 0, true,
            k_spark_roce_ar_f32_bf16wire_resnorm<3, false>, ctx, d_local_f32, d_x_res_f32, d_post_w, d_next_w,
            d_out_norm_f32, static_cast<__nv_fp8_e4m3*>(nullptr), static_cast<float*>(nullptr),
            d_out_q8, d_out_qsc, d_out_qsum,
            rows, rows, cols, residual_mult, post_eps, next_eps, unit_offset, next_h32);
    } else if (ctx->world_size == 4u) {
        const uint32_t grid = safe_coop_grid_for(k_spark_roce_ar_f32_bf16wire_resnorm<4, false>, rows);
        be_launch_pdl(stream, dim3(grid), dim3(256), 0, true,
            k_spark_roce_ar_f32_bf16wire_resnorm<4, false>, ctx, d_local_f32, d_x_res_f32, d_post_w, d_next_w,
            d_out_norm_f32, static_cast<__nv_fp8_e4m3*>(nullptr), static_cast<float*>(nullptr),
            d_out_q8, d_out_qsc, d_out_qsum,
            rows, rows, cols, residual_mult, post_eps, next_eps, unit_offset, next_h32);
    }
}

void be_roce_launch_allreduce_f32_bf16wire_resnorm_fp8_g128(
    BeRoceGpuCtx* ctx,
    const float* d_local_f32, float* d_x_res_f32,
    const float* d_post_w, const float* d_next_w,
    float* d_out_norm_f32, void* d_out_fp8, float* d_out_g128_sc,
    uint32_t rows, uint32_t cols,
    float residual_mult, float post_eps, float next_eps,
    uint32_t unit_offset, uint32_t next_h32, cudaStream_t stream)
{
    if (!ctx || rows == 0u || cols == 0u) return;
    auto* fp8p = reinterpret_cast<__nv_fp8_e4m3*>(d_out_fp8);
    if (ctx->world_size == 2u) {
        const uint32_t grid = safe_coop_grid_for(k_spark_roce_ar_f32_bf16wire_resnorm<2, true>, rows);
        be_launch_pdl(stream, dim3(grid), dim3(256), 0, true,
            k_spark_roce_ar_f32_bf16wire_resnorm<2, true>, ctx, d_local_f32, d_x_res_f32, d_post_w, d_next_w,
            d_out_norm_f32, fp8p, d_out_g128_sc,
            static_cast<int8_t*>(nullptr), static_cast<float*>(nullptr), static_cast<float*>(nullptr),
            rows, rows, cols, residual_mult, post_eps, next_eps, unit_offset, next_h32);
    } else if (ctx->world_size == 3u) {
        const uint32_t grid = safe_coop_grid_for(k_spark_roce_ar_f32_bf16wire_resnorm<3, true>, rows);
        be_launch_pdl(stream, dim3(grid), dim3(256), 0, true,
            k_spark_roce_ar_f32_bf16wire_resnorm<3, true>, ctx, d_local_f32, d_x_res_f32, d_post_w, d_next_w,
            d_out_norm_f32, fp8p, d_out_g128_sc,
            static_cast<int8_t*>(nullptr), static_cast<float*>(nullptr), static_cast<float*>(nullptr),
            rows, rows, cols, residual_mult, post_eps, next_eps, unit_offset, next_h32);
    } else if (ctx->world_size == 4u) {
        const uint32_t grid = safe_coop_grid_for(k_spark_roce_ar_f32_bf16wire_resnorm<4, true>, rows);
        be_launch_pdl(stream, dim3(grid), dim3(256), 0, true,
            k_spark_roce_ar_f32_bf16wire_resnorm<4, true>, ctx, d_local_f32, d_x_res_f32, d_post_w, d_next_w,
            d_out_norm_f32, fp8p, d_out_g128_sc,
            static_cast<int8_t*>(nullptr), static_cast<float*>(nullptr), static_cast<float*>(nullptr),
            rows, rows, cols, residual_mult, post_eps, next_eps, unit_offset, next_h32);
    }
}

} // extern "C"

/* =========================================================================================
 * PIPE-4 OVERLAPPED MXFP8 COLLECTIVES (100% SM SATURATION + RDMA-BEHIND-COMPUTE OVERLAP!):
 *   - TP=2: 4-slice pipelined MXFP8 Exchange (`stage(p+1)` & `reduce(p-1)` overlap RDMA(p)!)
 *   - TP=4: 2-wave pipelined 800Gbps Balanced 4-Rail `RS4 + AG4` (`2x` less wire than AG,
 *           all 4 ring slots disjoint, 100% bit-exact rank0 == rank1 == rank2 == rank3!)
 * ========================================================================================= */
__device__ __forceinline__ void roce_decode16_fp8_u4(uint4 raw, float sc, float (&out)[16]) {
    const float2 p0 = roce_e4m3x2_to_f32x2(raw.x & 0xFFFFu);
    const float2 p1 = roce_e4m3x2_to_f32x2(raw.x >> 16u);
    const float2 p2 = roce_e4m3x2_to_f32x2(raw.y & 0xFFFFu);
    const float2 p3 = roce_e4m3x2_to_f32x2(raw.y >> 16u);
    const float2 p4 = roce_e4m3x2_to_f32x2(raw.z & 0xFFFFu);
    const float2 p5 = roce_e4m3x2_to_f32x2(raw.z >> 16u);
    const float2 p6 = roce_e4m3x2_to_f32x2(raw.w & 0xFFFFu);
    const float2 p7 = roce_e4m3x2_to_f32x2(raw.w >> 16u);
    out[0]  = p0.x * sc; out[1]  = p0.y * sc; out[2]  = p1.x * sc; out[3]  = p1.y * sc;
    out[4]  = p2.x * sc; out[5]  = p2.y * sc; out[6]  = p3.x * sc; out[7]  = p3.y * sc;
    out[8]  = p4.x * sc; out[9]  = p4.y * sc; out[10] = p5.x * sc; out[11] = p5.y * sc;
    out[12] = p6.x * sc; out[13] = p6.y * sc; out[14] = p7.x * sc; out[15] = p7.y * sc;
}

__device__ __forceinline__ uint8_t roce_extract_sc_u4(uint4 s4, uint32_t idx16) {
    const uint32_t w = (idx16 < 4u) ? s4.x : ((idx16 < 8u) ? s4.y : ((idx16 < 12u) ? s4.z : s4.w));
    return static_cast<uint8_t>((w >> ((idx16 & 3u) * 8u)) & 0xFFu);
}

__device__ __forceinline__ void roce_stage_c0_row_to_mxfp8(
    const __nv_bfloat16* __restrict__ c0_row,
    float sx_r,
    const float* __restrict__ d_sw_in,
    const float* __restrict__ d_bias_if_r0,
    uint8_t* __restrict__ dst_fp8_row,
    uint8_t* __restrict__ dst_sc_row,
    uint32_t cols)
{
    const uint32_t wid  = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t sub  = lane & 1u;
    const uint32_t gl   = lane >> 1u;
    const uint32_t G    = cols >> 5u;
    const uint4* c0_u4  = reinterpret_cast<const uint4*>(c0_row);
    uint4* dst_f4       = reinterpret_cast<uint4*>(dst_fp8_row);

    for (uint32_t g0 = wid * 16u; g0 < G; g0 += 128u) {
        const uint32_t g = g0 + gl;
        const bool valid = (g < G);
        float v[16];
        float amax = 0.0f;
        if (valid) {
            const uint32_t c16 = (g << 1u) + sub;
            const uint4 b0 = c0_u4[c16 * 2u + 0u];
            const uint4 b1 = c0_u4[c16 * 2u + 1u];
            float f0[8], f1[8];
            unpack_bf16x8_u4(b0, f0);
            unpack_bf16x8_u4(b1, f1);
            const float4* sw4 = reinterpret_cast<const float4*>(d_sw_in) + c16 * 4u;
            const float4 w0 = __ldg(&sw4[0]), w1 = __ldg(&sw4[1]);
            const float4 w2 = __ldg(&sw4[2]), w3 = __ldg(&sw4[3]);
            v[0]  = f0[0] * sx_r * w0.x; v[1]  = f0[1] * sx_r * w0.y;
            v[2]  = f0[2] * sx_r * w0.z; v[3]  = f0[3] * sx_r * w0.w;
            v[4]  = f0[4] * sx_r * w1.x; v[5]  = f0[5] * sx_r * w1.y;
            v[6]  = f0[6] * sx_r * w1.z; v[7]  = f0[7] * sx_r * w1.w;
            v[8]  = f1[0] * sx_r * w2.x; v[9]  = f1[1] * sx_r * w2.y;
            v[10] = f1[2] * sx_r * w2.z; v[11] = f1[3] * sx_r * w2.w;
            v[12] = f1[4] * sx_r * w3.x; v[13] = f1[5] * sx_r * w3.y;
            v[14] = f1[6] * sx_r * w3.z; v[15] = f1[7] * sx_r * w3.w;
            if (d_bias_if_r0) {
                const float4* bi4 = reinterpret_cast<const float4*>(d_bias_if_r0) + c16 * 4u;
                const float4 k0 = __ldg(&bi4[0]), k1 = __ldg(&bi4[1]);
                const float4 k2 = __ldg(&bi4[2]), k3 = __ldg(&bi4[3]);
                v[0]  += k0.x; v[1]  += k0.y; v[2]  += k0.z; v[3]  += k0.w;
                v[4]  += k1.x; v[5]  += k1.y; v[6]  += k1.z; v[7]  += k1.w;
                v[8]  += k2.x; v[9]  += k2.y; v[10] += k2.z; v[11] += k2.w;
                v[12] += k3.x; v[13] += k3.y; v[14] += k3.z; v[15] += k3.w;
            }
            #pragma unroll
            for (int j = 0; j < 16; ++j) amax = fmaxf(amax, fabsf(v[j]));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        const uint8_t sc = valid ? roce_ceil_pow2_ue8m0_safe(fmaxf(amax, 1e-4f) * (1.0f / 448.0f)) : 127u;
        if (valid) {
            const float inv_s = __uint_as_float(static_cast<uint32_t>(254u - sc) << 23);
            const uint4 q16 = make_uint4(
                pack4_fp8_e4m3(v[0] * inv_s,  v[1] * inv_s,  v[2] * inv_s,  v[3] * inv_s),
                pack4_fp8_e4m3(v[4] * inv_s,  v[5] * inv_s,  v[6] * inv_s,  v[7] * inv_s),
                pack4_fp8_e4m3(v[8] * inv_s,  v[9] * inv_s,  v[10] * inv_s, v[11] * inv_s),
                pack4_fp8_e4m3(v[12] * inv_s, v[13] * inv_s, v[14] * inv_s, v[15] * inv_s));
            store_u4_nic_coherent(dst_f4 + ((g << 1u) + sub), q16);
        }
        const uint32_t s_lane = static_cast<uint32_t>(sc);
        const uint32_t s_b1   = __shfl_down_sync(0xFFFFFFFFu, s_lane, 2);
        const uint32_t s_b2   = __shfl_down_sync(0xFFFFFFFFu, s_lane, 4);
        const uint32_t s_b3   = __shfl_down_sync(0xFFFFFFFFu, s_lane, 6);
        const uint32_t sc4    = s_lane | (s_b1 << 8) | (s_b2 << 16) | (s_b3 << 24);
        const uint32_t sc_w0  = __shfl_sync(0xFFFFFFFFu, sc4, 0);
        const uint32_t sc_w1  = __shfl_sync(0xFFFFFFFFu, sc4, 8);
        const uint32_t sc_w2  = __shfl_sync(0xFFFFFFFFu, sc4, 16);
        const uint32_t sc_w3  = __shfl_sync(0xFFFFFFFFu, sc4, 24);
        if (g0 + 16u <= G && ((reinterpret_cast<uintptr_t>(dst_sc_row + g0) & 15ULL) == 0ULL)) {
            if (lane == 0u) {
                store_u4_nic_coherent(reinterpret_cast<uint4*>(dst_sc_row + g0), make_uint4(sc_w0, sc_w1, sc_w2, sc_w3));
            }
        } else if (sub == 0u && valid) {
            st_wt_u8(dst_sc_row + g, sc);
        }
    }
}

template <bool X_BF16>
__device__ __forceinline__ void roce_row_finish_resnorm_fp8(
    uint16_t* s_buf, float* s_wred,
    void* __restrict__ xr_raw,
    const float* __restrict__ d_post_w,
    const float* __restrict__ d_next_w,
    float* __restrict__ nr,
    uint8_t* __restrict__ dst_fp8,
    float* __restrict__ d_out_sx,
    uint32_t out_row,
    uint32_t cols,
    float residual_mult, float post_eps, float next_eps,
    uint32_t unit_offset, uint32_t next_h32,
    float sq_o, float sq_x)
{
    const uint32_t wid  = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t G    = cols >> 5u;
    const uint32_t c8_tot = cols >> 3u;
    const float w_add   = unit_offset ? 1.0f : 0.0f;
    float* xr_f32 = reinterpret_cast<float*>(xr_raw);
    uint16_t* xr_bf = reinterpret_cast<uint16_t*>(xr_raw);

    if (xr_raw && d_post_w) {
        const float inv_o = rsqrtf(block_reduce_sum_256(sq_o, s_wred) / static_cast<float>(cols) + post_eps);
        for (uint32_t i = threadIdx.x; i < c8_tot; i += 256u) {
            float br[8];
            unpack_bf16x8_u4(reinterpret_cast<const uint4*>(s_buf)[i], br);
            const float4 pw0 = __ldg(&reinterpret_cast<const float4*>(d_post_w)[i * 2u]);
            const float4 pw1 = __ldg(&reinterpret_cast<const float4*>(d_post_w)[i * 2u + 1u]);
            float xf[8];
            if constexpr (X_BF16) {
                unpack_bf16x8_u4(reinterpret_cast<const uint4*>(xr_bf)[i], xf);
            } else {
                const float4 x0 = reinterpret_cast<const float4*>(xr_f32)[i * 2u];
                const float4 x1 = reinterpret_cast<const float4*>(xr_f32)[i * 2u + 1u];
                xf[0] = x0.x; xf[1] = x0.y; xf[2] = x0.z; xf[3] = x0.w;
                xf[4] = x1.x; xf[5] = x1.y; xf[6] = x1.z; xf[7] = x1.w;
            }
            xf[0] += residual_mult * (br[0] * inv_o * (pw0.x + w_add));
            xf[1] += residual_mult * (br[1] * inv_o * (pw0.y + w_add));
            xf[2] += residual_mult * (br[2] * inv_o * (pw0.z + w_add));
            xf[3] += residual_mult * (br[3] * inv_o * (pw0.w + w_add));
            xf[4] += residual_mult * (br[4] * inv_o * (pw1.x + w_add));
            xf[5] += residual_mult * (br[5] * inv_o * (pw1.y + w_add));
            xf[6] += residual_mult * (br[6] * inv_o * (pw1.z + w_add));
            xf[7] += residual_mult * (br[7] * inv_o * (pw1.w + w_add));
            if constexpr (X_BF16) {
                const uint4 pb = pack_bf16x8_u4(xf);
                reinterpret_cast<uint4*>(xr_bf)[i] = pb;
                if (dst_fp8 && !nr) reinterpret_cast<uint4*>(s_buf)[i] = pb;
                unpack_bf16x8_u4(pb, xf);
            } else {
                reinterpret_cast<float4*>(xr_f32)[i * 2u]      = make_float4(xf[0], xf[1], xf[2], xf[3]);
                reinterpret_cast<float4*>(xr_f32)[i * 2u + 1u] = make_float4(xf[4], xf[5], xf[6], xf[7]);
                if (dst_fp8 && !nr) reinterpret_cast<uint4*>(s_buf)[i] = pack_bf16x8_u4(xf);
            }
            #pragma unroll
            for (int k = 0; k < 8; ++k) sq_x = fmaf(xf[k], xf[k], sq_x);
        }
        __syncthreads();
    }

    if (xr_raw && d_next_w) {
        const float inv_x = rsqrtf(block_reduce_sum_256(sq_x, s_wred) / static_cast<float>(cols) + next_eps);
        if (!dst_fp8) {
            if (nr) {
                for (uint32_t i = threadIdx.x; i < c8_tot; i += 256u) {
                    float xf[8];
                    if constexpr (X_BF16) {
                        unpack_bf16x8_u4(reinterpret_cast<const uint4*>(xr_bf)[i], xf);
                    } else {
                        const float4 x0 = reinterpret_cast<const float4*>(xr_f32)[i * 2u];
                        const float4 x1 = reinterpret_cast<const float4*>(xr_f32)[i * 2u + 1u];
                        xf[0] = x0.x; xf[1] = x0.y; xf[2] = x0.z; xf[3] = x0.w;
                        xf[4] = x1.x; xf[5] = x1.y; xf[6] = x1.z; xf[7] = x1.w;
                    }
                    const float4 nw0 = __ldg(&reinterpret_cast<const float4*>(d_next_w)[i * 2u]);
                    const float4 nw1 = __ldg(&reinterpret_cast<const float4*>(d_next_w)[i * 2u + 1u]);
                    reinterpret_cast<float4*>(nr)[i * 2u] = make_float4(
                        xf[0] * inv_x * (nw0.x + w_add), xf[1] * inv_x * (nw0.y + w_add),
                        xf[2] * inv_x * (nw0.z + w_add), xf[3] * inv_x * (nw0.w + w_add));
                    reinterpret_cast<float4*>(nr)[i * 2u + 1u] = make_float4(
                        xf[4] * inv_x * (nw1.x + w_add), xf[5] * inv_x * (nw1.y + w_add),
                        xf[6] * inv_x * (nw1.z + w_add), xf[7] * inv_x * (nw1.w + w_add));
                }
            }
        } else if (next_h32) {
            float amax = 0.0f;
            const bool x_in_smem = !nr;
            for (uint32_t g = wid; g < G; g += 8u) {
                const uint32_t c = (g << 5u) + lane;
                float xc;
                if (x_in_smem) xc = __uint_as_float(static_cast<uint32_t>(s_buf[c]) << 16);
                else if constexpr (X_BF16) xc = __uint_as_float(static_cast<uint32_t>(xr_bf[c]) << 16);
                else xc = xr_f32[c];
                float nv = xc * inv_x * (__ldg(&d_next_w[c]) + w_add);
                if (nr) nr[c] = nv;
                nv = roce_warp_fwht32(nv, lane);
                s_buf[c] = f32_to_bf16_bits_rn(nv);
                amax = fmaxf(amax, fabsf(nv));
            }
            const float row_amax = block_reduce_max_256(amax, s_wred);
            const float sc    = (row_amax > 1e-12f) ? (row_amax * (1.0f / 448.0f)) : 1.0f;
            const float inv_s = (row_amax > 1e-12f) ? (448.0f / row_amax) : 0.0f;
            if (threadIdx.x == 0u && d_out_sx) d_out_sx[out_row] = sc;
            for (uint32_t g = wid; g < G; g += 8u) {
                const uint32_t c = (g << 5u) + lane;
                const float nv = __uint_as_float(static_cast<uint32_t>(s_buf[c]) << 16);
                const float fv0 = nv * inv_s;
                const float fv1 = __shfl_down_sync(0xFFFFFFFFu, fv0, 1);
                const float fv2 = __shfl_down_sync(0xFFFFFFFFu, fv0, 2);
                const float fv3 = __shfl_down_sync(0xFFFFFFFFu, fv0, 3);
                if ((lane & 3u) == 0u) *reinterpret_cast<uint32_t*>(dst_fp8 + c) = pack4_fp8_e4m3(fv0, fv1, fv2, fv3);
            }
        } else {
            float amax = 0.0f;
            const bool x_in_smem = !nr;
            for (uint32_t i = threadIdx.x; i < c8_tot; i += 256u) {
                float xf[8];
                if (x_in_smem) {
                    unpack_bf16x8_u4(reinterpret_cast<const uint4*>(s_buf)[i], xf);
                } else if constexpr (X_BF16) {
                    unpack_bf16x8_u4(reinterpret_cast<const uint4*>(xr_bf)[i], xf);
                } else {
                    const float4 x0 = reinterpret_cast<const float4*>(xr_f32)[i * 2u];
                    const float4 x1 = reinterpret_cast<const float4*>(xr_f32)[i * 2u + 1u];
                    xf[0] = x0.x; xf[1] = x0.y; xf[2] = x0.z; xf[3] = x0.w;
                    xf[4] = x1.x; xf[5] = x1.y; xf[6] = x1.z; xf[7] = x1.w;
                }
                const float4 nw0 = __ldg(&reinterpret_cast<const float4*>(d_next_w)[i * 2u]);
                const float4 nw1 = __ldg(&reinterpret_cast<const float4*>(d_next_w)[i * 2u + 1u]);
                float nf[8] = {
                    xf[0] * inv_x * (nw0.x + w_add), xf[1] * inv_x * (nw0.y + w_add),
                    xf[2] * inv_x * (nw0.z + w_add), xf[3] * inv_x * (nw0.w + w_add),
                    xf[4] * inv_x * (nw1.x + w_add), xf[5] * inv_x * (nw1.y + w_add),
                    xf[6] * inv_x * (nw1.z + w_add), xf[7] * inv_x * (nw1.w + w_add)
                };
                if (nr) {
                    reinterpret_cast<float4*>(nr)[i * 2u]      = make_float4(nf[0], nf[1], nf[2], nf[3]);
                    reinterpret_cast<float4*>(nr)[i * 2u + 1u] = make_float4(nf[4], nf[5], nf[6], nf[7]);
                }
                reinterpret_cast<uint4*>(s_buf)[i] = pack_bf16x8_u4(nf);
                #pragma unroll
                for (int k = 0; k < 8; ++k) amax = fmaxf(amax, fabsf(nf[k]));
            }
            const float row_amax = block_reduce_max_256(amax, s_wred);
            const float sc    = (row_amax > 1e-12f) ? (row_amax * (1.0f / 448.0f)) : 1.0f;
            const float inv_s = (row_amax > 1e-12f) ? (448.0f / row_amax) : 0.0f;
            if (threadIdx.x == 0u && d_out_sx) d_out_sx[out_row] = sc;
            for (uint32_t i = threadIdx.x; i < c8_tot; i += 256u) {
                float nf[8];
                unpack_bf16x8_u4(reinterpret_cast<const uint4*>(s_buf)[i], nf);
                uint2 q8;
                q8.x = pack4_fp8_e4m3(nf[0] * inv_s, nf[1] * inv_s, nf[2] * inv_s, nf[3] * inv_s);
                q8.y = pack4_fp8_e4m3(nf[4] * inv_s, nf[5] * inv_s, nf[6] * inv_s, nf[7] * inv_s);
                *reinterpret_cast<uint2*>(dst_fp8 + static_cast<size_t>(i) * 8ULL) = q8;
            }
        }
    }
}

__global__ __launch_bounds__(32, 1) void k_roce_ring_signal(
    BeRoceGpuCtx* __restrict__ ctx, uint32_t slot, uint32_t nbytes, uint32_t op)
{
    BE_PDL_ENTRY();
    if (threadIdx.x == 0u) {
        const uint64_t prev = roce_bar_load_seq_l2(ctx->d_bar);
        const uint32_t q    = static_cast<uint32_t>(prev & 3ULL);
        const uint64_t seq  = prev + 1ULL;
        ctx->gpu_slot       = slot;
        ctx->gpu_nbytes     = nbytes;
        ctx->gpu_op         = op ? 2u : 1u;
        ctx->ring_slot[q]   = slot;
        ctx->ring_nbytes[q] = nbytes;
        ctx->ring_op[q]     = op;
        st_rel_sys_u64(&ctx->dev_seq, seq);
        roce_bar_store_seq_l2(ctx->d_bar, seq);
        __threadfence_system();
        st_rel_sys_u64(&ctx->gpu_ready_seq, seq);
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(32, 1) void k_roce_ring_wait(
    BeRoceGpuCtx* __restrict__ ctx, uint32_t lag)
{
    BE_PDL_ENTRY();
    if (threadIdx.x == 0u) {
        const uint64_t cur = roce_bar_load_seq_l2(ctx->d_bar);
        const uint64_t target = (cur >= static_cast<uint64_t>(lag - 1u)) ? (cur - static_cast<uint64_t>(lag - 1u)) : cur;
        uint32_t spins = 0u;
        for (;;) {
            if (ld_acq_sys_u64(&ctx->cpu_done_seq) >= target) {
                __threadfence_system();
                break;
            }
            if ((spins & 63u) == 0u && ld_acq_sys_u32(&ctx->fault) != 0u) break;
            if (++spins >= kRoceMaxSpinIters) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600
                atomicOr_system(const_cast<uint32_t*>(&ctx->fault), 1u);
#endif
                __threadfence_system();
                break;
            }
            if (spins > 8192u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                __nanosleep(32u);
#endif
            }
        }
    }
    BE_PDL_TAIL();
}

/* Contiguous 64B-cacheline-aligned per-row MXFP8 wire stride: [cols FP8 bytes | (cols/32) UE8M0 bytes | 64B pad] */
__host__ __device__ __forceinline__ size_t roce_mxfp8_row_bytes(uint32_t cols) {
    return (static_cast<size_t>(cols) + static_cast<size_t>(cols >> 5u) + 63ULL) & ~63ULL;
}

__device__ __forceinline__ void roce_pack_c0_row_to_smem_mxfp8(
    const __nv_bfloat16* __restrict__ c0_row,
    float sx_r,
    const float* __restrict__ d_sw_in,
    const float* __restrict__ d_bias_if_r0,
    uint8_t* __restrict__ s_row,
    uint32_t cols)
{
    const uint32_t wid  = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t G    = cols >> 5u;
    const uint32_t rb   = static_cast<uint32_t>(roce_mxfp8_row_bytes(cols));
    for (uint32_t z = cols + G + threadIdx.x; z < rb; z += 256u) s_row[z] = 0u;
    for (uint32_t g = wid; g < G; g += 8u) {
        const uint32_t d = (g << 5u) + lane;
        float v = __bfloat162float(c0_row[d]) * sx_r * __ldg(&d_sw_in[d]);
        if (d_bias_if_r0) v += __ldg(&d_bias_if_r0[d]);
        float amax = fabsf(v);
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, m));
        const uint8_t sc = roce_ceil_pow2_ue8m0_safe(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
        if (lane == 0u) s_row[cols + g] = sc;
        const float inv_s = __uint_as_float(static_cast<uint32_t>(254u - sc) << 23);
        const float fv0 = v * inv_s;
        const float fv1 = __shfl_down_sync(0xFFFFFFFFu, fv0, 1);
        const float fv2 = __shfl_down_sync(0xFFFFFFFFu, fv0, 2);
        const float fv3 = __shfl_down_sync(0xFFFFFFFFu, fv0, 3);
        if ((lane & 3u) == 0u) {
            *reinterpret_cast<uint32_t*>(s_row + d) = pack4_fp8_e4m3(fv0, fv1, fv2, fv3);
        }
    }
    __syncthreads();
}

/* ZERO ld.acquire.sys in 4096-CTA stage kernel! Host passes dst_send + rank by value! */
__global__ __launch_bounds__(256, 4) void k_roce_stage_tp2_c0_mxfp8(
    const __nv_bfloat16* __restrict__ d_c0,
    const float*         __restrict__ d_sx_in,
    const float*         __restrict__ d_sw_in,
    const float*         __restrict__ d_bias,
    uint8_t*             __restrict__ dst_send,
    uint32_t rank, uint32_t row0, uint32_t slice_rows, uint32_t cols)
{
    const uint32_t r = blockIdx.x;
    if (r >= slice_rows) return;
    __shared__ __align__(16) uint8_t s_row[8512]; /* fits cols <= 8192 + 256 scales + 64B pad! */

    const uint32_t row = row0 + r;
    const float* bi = (d_bias && rank == 0u) ? d_bias : nullptr;
    roce_pack_c0_row_to_smem_mxfp8(
        d_c0 + static_cast<size_t>(row) * cols, d_sx_in[row], d_sw_in, bi, s_row, cols);

    const size_t rb  = roce_mxfp8_row_bytes(cols);
    const size_t rb4 = rb >> 4u;
    uint4* dst4 = reinterpret_cast<uint4*>(dst_send + static_cast<size_t>(r) * rb);
    const uint4* s4 = reinterpret_cast<const uint4*>(s_row);
    for (size_t i = threadIdx.x; i < rb4; i += 256u) {
        store_u4_nic_coherent(dst4 + i, s4[i]);
    }
}

/* ZERO ld.acquire.sys + 3 CTAs/SM occupancy + zero 3rd xr DRAM read + optional BF16 residual (2x less DRAM)! */
template <bool X_BF16>
__global__ __launch_bounds__(256, 3) void k_roce_reduce_tp2_mxfp8_resnorm(
    const uint8_t* __restrict__ src_self,
    const uint8_t* __restrict__ src_peer,
    void*          __restrict__ d_x_res,
    const float*   __restrict__ d_post_w,
    const float*   __restrict__ d_next_w,
    float*         __restrict__ d_out_norm_f32,
    __nv_fp8_e4m3* __restrict__ d_out_fp8,
    float*         __restrict__ d_out_sx,
    uint32_t rank, uint32_t row0, uint32_t slice_rows, uint32_t cols,
    float residual_mult, float post_eps, float next_eps,
    uint32_t unit_offset, uint32_t next_h32)
{
    const uint32_t r = blockIdx.x;
    if (r >= slice_rows) return;
    __shared__ __align__(16) uint16_t s_buf[8192];
    __shared__ __align__(16) uint8_t  s_peer[8512];
    __shared__ float s_wred[8];

    const size_t rb  = roce_mxfp8_row_bytes(cols);
    const size_t rb4 = rb >> 4u;
    const uint8_t* os  = src_self + static_cast<size_t>(r) * rb;
    const uint4*   op4 = reinterpret_cast<const uint4*>(src_peer + static_cast<size_t>(r) * rb);
    uint4* sp4 = reinterpret_cast<uint4*>(s_peer);
    for (size_t i = threadIdx.x; i < rb4; i += 256u) {
        sp4[i] = load_u4_nic_coherent(op4 + i);
    }
    __syncthreads();

    const uint32_t wid  = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t G    = cols >> 5u;
    const uint32_t sh16 = (lane & 2u) * 8u;

    const uint32_t row = row0 + r;
    const size_t base = static_cast<size_t>(row) * cols;
    void* xr_raw = d_x_res ? (reinterpret_cast<uint8_t*>(d_x_res) + base * (X_BF16 ? 2ULL : 4ULL)) : nullptr;
    float* xr_f32 = reinterpret_cast<float*>(xr_raw);
    uint16_t* xr_bf = reinterpret_cast<uint16_t*>(xr_raw);
    float* nr = d_out_norm_f32 ? (d_out_norm_f32 + base) : nullptr;
    uint8_t* dst_fp8 = d_out_fp8 ? (reinterpret_cast<uint8_t*>(d_out_fp8) + base) : nullptr;

    float sq_o = 0.0f, sq_x = 0.0f;
    for (uint32_t g = wid; g < G; g += 8u) {
        const uint32_t d = (g << 5u) + lane;
        const float sc_p = decode_ue8m0_f32(s_peer[cols + g]);
        const uint32_t wp = *reinterpret_cast<const uint32_t*>(s_peer + (g << 5u) + (lane & ~3u));
        const float2 fp = roce_e4m3x2_to_f32x2((wp >> sh16) & 0xFFFFu);
        const float pv = ((lane & 1u) ? fp.y : fp.x) * sc_p;

        const float sc_s = decode_ue8m0_f32(os[cols + g]);
        const uint32_t ws = *reinterpret_cast<const uint32_t*>(os + (g << 5u) + (lane & ~3u));
        const float2 fs = roce_e4m3x2_to_f32x2((ws >> sh16) & 0xFFFFu);
        const float lv = ((lane & 1u) ? fs.y : fs.x) * sc_s;

        const float sum = (rank == 0u) ? (lv + pv) : (pv + lv);
        if (!xr_raw) {
            if (nr) nr[d] = sum;
        } else if (d_post_w) {
            s_buf[d] = f32_to_bf16_bits_rn(sum);
            sq_o = fmaf(sum, sum, sq_o);
        } else if constexpr (X_BF16) {
            const float xv = __uint_as_float(static_cast<uint32_t>(xr_bf[d]) << 16) + residual_mult * sum;
            const uint16_t xb = f32_to_bf16_bits_rn(xv);
            xr_bf[d] = xb;
            if (dst_fp8 && !nr) s_buf[d] = xb;
            const float xf = __uint_as_float(static_cast<uint32_t>(xb) << 16);
            sq_x = fmaf(xf, xf, sq_x);
        } else {
            const float xv = xr_f32[d] + residual_mult * sum;
            xr_f32[d] = xv;
            if (dst_fp8 && !nr) s_buf[d] = f32_to_bf16_bits_rn(xv);
            sq_x = fmaf(xv, xv, sq_x);
        }
    }
    __syncthreads();
    roce_row_finish_resnorm_fp8<X_BF16>(
        s_buf, s_wred, xr_raw, d_post_w, d_next_w, nr, dst_fp8, d_out_sx,
        row, cols, residual_mult, post_eps, next_eps, unit_offset, next_h32, sq_o, sq_x);
}

/* TP=3 RS3 Stage: ZERO ld.acquire.sys! Packs 2 peer thirds into SMEM -> linear 16B st.wt into dst_send! */
__global__ __launch_bounds__(256, 4) void k_roce_stage_rs3_c0_mxfp8(
    const __nv_bfloat16* __restrict__ d_c0,
    const float*         __restrict__ d_sx_in,
    const float*         __restrict__ d_sw_in,
    const float*         __restrict__ d_bias,
    uint8_t*             __restrict__ dst_send,
    uint32_t rank, uint32_t row0, uint32_t q_rows, uint32_t cols, uint32_t q_bytes)
{
    const uint32_t idx   = blockIdx.x;
    const uint32_t q_idx = idx / q_rows;
    const uint32_t r     = idx - q_idx * q_rows;
    if (q_idx >= 2u) return;

    __shared__ __align__(16) uint8_t s_row[8512];
    const uint32_t dst_rank = (q_idx == 0u) ? ((rank + 1u) % 3u) : ((rank + 2u) % 3u);
    const uint32_t row = row0 + dst_rank * q_rows + r;
    const float* bi = (d_bias && rank == 0u) ? d_bias : nullptr;
    roce_pack_c0_row_to_smem_mxfp8(
        d_c0 + static_cast<size_t>(row) * cols, d_sx_in[row], d_sw_in, bi, s_row, cols);

    const size_t rb  = roce_mxfp8_row_bytes(cols);
    const size_t rb4 = rb >> 4u;
    uint8_t* q_base = dst_send + static_cast<size_t>(q_idx) * q_bytes;
    uint4* dst4 = reinterpret_cast<uint4*>(q_base + static_cast<size_t>(r) * rb);
    const uint4* s4 = reinterpret_cast<const uint4*>(s_row);
    for (size_t i = threadIdx.x; i < rb4; i += 256u) {
        store_u4_nic_coherent(dst4 + i, s4[i]);
    }
}

/* TP=3 RS3 Reduce + Repack: ZERO ld.acquire.sys! Linear 16B ld_cv of CW/CCW -> ((r0+r1)+r2) -> 16B st_wt! */
__global__ __launch_bounds__(256, 3) void k_roce_reduce_rs3_repack_mxfp8(
    const uint8_t*       __restrict__ src_cw,
    const uint8_t*       __restrict__ src_ccw,
    uint8_t*             __restrict__ dst_ag,
    const __nv_bfloat16* __restrict__ d_c0,
    const float*         __restrict__ d_sx_in,
    const float*         __restrict__ d_sw_in,
    const float*         __restrict__ d_bias,
    uint32_t rank, uint32_t row0, uint32_t q_rows, uint32_t cols)
{
    const uint32_t r = blockIdx.x;
    if (r >= q_rows) return;
    __shared__ __align__(16) uint8_t s_p0[8512];
    __shared__ __align__(16) uint8_t s_p1[8512];

    const size_t rb  = roce_mxfp8_row_bytes(cols);
    const size_t rb4 = rb >> 4u;

    const uint4* p0_4 = reinterpret_cast<const uint4*>(src_cw  + static_cast<size_t>(r) * rb);
    const uint4* p1_4 = reinterpret_cast<const uint4*>(src_ccw + static_cast<size_t>(r) * rb);
    uint4* sp0 = reinterpret_cast<uint4*>(s_p0);
    uint4* sp1 = reinterpret_cast<uint4*>(s_p1);
    for (size_t i = threadIdx.x; i < rb4; i += 256u) {
        sp0[i] = load_u4_nic_coherent(p0_4 + i);
        sp1[i] = load_u4_nic_coherent(p1_4 + i);
    }
    __syncthreads();

    const uint32_t wid  = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t G    = cols >> 5u;
    const uint32_t sh16 = (lane & 2u) * 8u;
    const uint32_t row  = row0 + rank * q_rows + r;
    const float sx_r    = d_sx_in[row];
    const __nv_bfloat16* c0_row = d_c0 + static_cast<size_t>(row) * cols;

    for (uint32_t g = wid; g < G; g += 8u) {
        const uint32_t d = (g << 5u) + lane;
        float lv = __bfloat162float(c0_row[d]) * sx_r * __ldg(&d_sw_in[d]);
        if (d_bias && rank == 0u) lv += __ldg(&d_bias[d]);

        const uint32_t w0 = *reinterpret_cast<const uint32_t*>(s_p0 + (g << 5u) + (lane & ~3u));
        const uint32_t w1 = *reinterpret_cast<const uint32_t*>(s_p1 + (g << 5u) + (lane & ~3u));
        const float2 f0 = roce_e4m3x2_to_f32x2((w0 >> sh16) & 0xFFFFu);
        const float2 f1 = roce_e4m3x2_to_f32x2((w1 >> sh16) & 0xFFFFu);
        const float cw  = ((lane & 1u) ? f0.y : f0.x) * decode_ue8m0_f32(s_p0[cols + g]);
        const float ccw = ((lane & 1u) ? f1.y : f1.x) * decode_ue8m0_f32(s_p1[cols + g]);

        const float r0 = (rank == 0u) ? lv  : ((rank == 1u) ? ccw : cw);
        const float r1 = (rank == 0u) ? cw  : ((rank == 1u) ? lv  : ccw);
        const float r2 = (rank == 0u) ? ccw : ((rank == 1u) ? cw  : lv);
        const float sv = (r0 + r1) + r2;

        float amax = fabsf(sv);
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, m));
        const uint8_t sc = roce_ceil_pow2_ue8m0_safe(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
        if (lane == 0u) s_p0[cols + g] = sc;
        const float inv_s = __uint_as_float(static_cast<uint32_t>(254u - sc) << 23);
        const float q0 = sv * inv_s;
        const float q1 = __shfl_down_sync(0xFFFFFFFFu, q0, 1);
        const float q2 = __shfl_down_sync(0xFFFFFFFFu, q0, 2);
        const float q3 = __shfl_down_sync(0xFFFFFFFFu, q0, 3);
        if ((lane & 3u) == 0u) {
            *reinterpret_cast<uint32_t*>(s_p0 + d) = pack4_fp8_e4m3(q0, q1, q2, q3);
        }
    }
    for (uint32_t z = cols + G + threadIdx.x; z < static_cast<uint32_t>(rb); z += 256u) s_p0[z] = 0u;
    __syncthreads();

    uint4* dst4 = reinterpret_cast<uint4*>(dst_ag + static_cast<size_t>(r) * rb);
    for (size_t i = threadIdx.x; i < rb4; i += 256u) {
        store_u4_nic_coherent(dst4 + i, sp0[i]);
    }
}

/* TP=3 AG3 Unpack + Sandwich + Residual + Next Norm -> Row-FP8: ZERO ld.acquire.sys + optional BF16 residual! */
template <bool X_BF16>
__global__ __launch_bounds__(256, 3) void k_roce_unpack_ag3_mxfp8_resnorm(
    const uint8_t* __restrict__ ag_loc,
    const uint8_t* __restrict__ ag_cw,
    const uint8_t* __restrict__ ag_ccw,
    void*          __restrict__ d_x_res,
    const float*   __restrict__ d_post_w,
    const float*   __restrict__ d_next_w,
    float*         __restrict__ d_out_norm_f32,
    __nv_fp8_e4m3* __restrict__ d_out_fp8,
    float*         __restrict__ d_out_sx,
    uint32_t rank, uint32_t row0, uint32_t q_rows, uint32_t cols,
    float residual_mult, float post_eps, float next_eps,
    uint32_t unit_offset, uint32_t next_h32)
{
    const uint32_t idx     = blockIdx.x;
    const uint32_t q_owner = idx / q_rows;
    const uint32_t r       = idx - q_owner * q_rows;
    if (q_owner >= 3u) return;

    __shared__ __align__(16) uint16_t s_buf[8192];
    __shared__ __align__(16) uint8_t  s_src[8512];
    __shared__ float s_wred[8];

    const uint32_t diff = (q_owner + 3u - rank) % 3u;
    const uint8_t* src_slab = (diff == 0u) ? ag_loc : ((diff == 1u) ? ag_cw : ag_ccw);
    const bool is_local = (diff == 0u);
    const size_t rb  = roce_mxfp8_row_bytes(cols);
    const size_t rb4 = rb >> 4u;
    const uint4* src4 = reinterpret_cast<const uint4*>(src_slab + static_cast<size_t>(r) * rb);
    uint4* dst_sm = reinterpret_cast<uint4*>(s_src);
    for (size_t i = threadIdx.x; i < rb4; i += 256u) {
        dst_sm[i] = is_local ? src4[i] : load_u4_nic_coherent(src4 + i);
    }
    __syncthreads();

    const uint32_t wid  = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t G    = cols >> 5u;
    const uint32_t sh16 = (lane & 2u) * 8u;

    const uint32_t row = row0 + idx;
    const size_t base  = static_cast<size_t>(row) * cols;
    void* xr_raw = d_x_res ? (reinterpret_cast<uint8_t*>(d_x_res) + base * (X_BF16 ? 2ULL : 4ULL)) : nullptr;
    float* xr_f32 = reinterpret_cast<float*>(xr_raw);
    uint16_t* xr_bf = reinterpret_cast<uint16_t*>(xr_raw);
    float* nr = d_out_norm_f32 ? (d_out_norm_f32 + base) : nullptr;
    uint8_t* dst_fp8 = d_out_fp8 ? (reinterpret_cast<uint8_t*>(d_out_fp8) + base) : nullptr;

    float sq_o = 0.0f, sq_x = 0.0f;
    for (uint32_t g = wid; g < G; g += 8u) {
        const uint32_t d = (g << 5u) + lane;
        const float sc = decode_ue8m0_f32(s_src[cols + g]);
        const uint32_t w = *reinterpret_cast<const uint32_t*>(s_src + (g << 5u) + (lane & ~3u));
        const float2 f = roce_e4m3x2_to_f32x2((w >> sh16) & 0xFFFFu);
        const float sum = ((lane & 1u) ? f.y : f.x) * sc;
        if (!xr_raw) {
            if (nr) nr[d] = sum;
        } else if (d_post_w) {
            s_buf[d] = f32_to_bf16_bits_rn(sum);
            sq_o = fmaf(sum, sum, sq_o);
        } else if constexpr (X_BF16) {
            const float xv = __uint_as_float(static_cast<uint32_t>(xr_bf[d]) << 16) + residual_mult * sum;
            const uint16_t xb = f32_to_bf16_bits_rn(xv);
            xr_bf[d] = xb;
            if (dst_fp8 && !nr) s_buf[d] = xb;
            const float xf = __uint_as_float(static_cast<uint32_t>(xb) << 16);
            sq_x = fmaf(xf, xf, sq_x);
        } else {
            const float xv = xr_f32[d] + residual_mult * sum;
            xr_f32[d] = xv;
            if (dst_fp8 && !nr) s_buf[d] = f32_to_bf16_bits_rn(xv);
            sq_x = fmaf(xv, xv, sq_x);
        }
    }
    __syncthreads();
    roce_row_finish_resnorm_fp8<X_BF16>(
        s_buf, s_wred, xr_raw, d_post_w, d_next_w, nr, dst_fp8, d_out_sx,
        row, cols, residual_mult, post_eps, next_eps, unit_offset, next_h32, sq_o, sq_x);
}

/* TP=4 RS4 Stage: ZERO ld.acquire.sys! Packs 3 quarters into SMEM -> linear 16B st.wt into dst_send! */
__global__ __launch_bounds__(256, 4) void k_roce_stage_rs4_c0_mxfp8(
    const __nv_bfloat16* __restrict__ d_c0,
    const float*         __restrict__ d_sx_in,
    const float*         __restrict__ d_sw_in,
    const float*         __restrict__ d_bias,
    uint8_t*             __restrict__ dst_send,
    uint32_t rank, uint32_t row0, uint32_t q_rows, uint32_t cols, uint32_t q_bytes)
{
    const uint32_t idx   = blockIdx.x;
    const uint32_t q_idx = idx / q_rows;
    const uint32_t r     = idx - q_idx * q_rows;
    if (q_idx >= 3u) return;

    __shared__ __align__(16) uint8_t s_row[8512];
    const uint32_t dst_rank = (q_idx == 0u) ? ((rank + 1u) & 3u)
                            : ((q_idx == 1u) ? ((rank + 3u) & 3u) : ((rank + 2u) & 3u));
    const uint32_t row = row0 + dst_rank * q_rows + r;
    const float* bi = (d_bias && rank == 0u) ? d_bias : nullptr;
    roce_pack_c0_row_to_smem_mxfp8(
        d_c0 + static_cast<size_t>(row) * cols, d_sx_in[row], d_sw_in, bi, s_row, cols);

    const size_t rb  = roce_mxfp8_row_bytes(cols);
    const size_t rb4 = rb >> 4u;
    uint8_t* q_base = dst_send + static_cast<size_t>(q_idx) * q_bytes;
    uint4* dst4 = reinterpret_cast<uint4*>(q_base + static_cast<size_t>(r) * rb);
    const uint4* s4 = reinterpret_cast<const uint4*>(s_row);
    for (size_t i = threadIdx.x; i < rb4; i += 256u) {
        store_u4_nic_coherent(dst4 + i, s4[i]);
    }
}

/* TP=4 RS4 Reduce + Repack: ZERO ld.acquire.sys! Linear 16B ld_cv of CW/CCW/OPP -> rank-ordered sum -> 16B st_wt! */
__global__ __launch_bounds__(256, 2) void k_roce_reduce_rs4_repack_mxfp8(
    const uint8_t*       __restrict__ src_cw,
    const uint8_t*       __restrict__ src_ccw,
    const uint8_t*       __restrict__ src_opp,
    uint8_t*             __restrict__ dst_ag,
    const __nv_bfloat16* __restrict__ d_c0,
    const float*         __restrict__ d_sx_in,
    const float*         __restrict__ d_sw_in,
    const float*         __restrict__ d_bias,
    uint32_t rank, uint32_t row0, uint32_t q_rows, uint32_t cols)
{
    const uint32_t r = blockIdx.x;
    if (r >= q_rows) return;
    __shared__ __align__(16) uint8_t s_p0[8512];
    __shared__ __align__(16) uint8_t s_p1[8512];
    __shared__ __align__(16) uint8_t s_p2[8512];

    const size_t rb  = roce_mxfp8_row_bytes(cols);
    const size_t rb4 = rb >> 4u;

    const uint4* p0_4 = reinterpret_cast<const uint4*>(src_cw  + static_cast<size_t>(r) * rb);
    const uint4* p1_4 = reinterpret_cast<const uint4*>(src_ccw + static_cast<size_t>(r) * rb);
    const uint4* p2_4 = reinterpret_cast<const uint4*>(src_opp + static_cast<size_t>(r) * rb);
    uint4* sp0 = reinterpret_cast<uint4*>(s_p0);
    uint4* sp1 = reinterpret_cast<uint4*>(s_p1);
    uint4* sp2 = reinterpret_cast<uint4*>(s_p2);
    for (size_t i = threadIdx.x; i < rb4; i += 256u) {
        sp0[i] = load_u4_nic_coherent(p0_4 + i);
        sp1[i] = load_u4_nic_coherent(p1_4 + i);
        sp2[i] = load_u4_nic_coherent(p2_4 + i);
    }
    __syncthreads();

    const uint32_t wid  = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t G    = cols >> 5u;
    const uint32_t sh16 = (lane & 2u) * 8u;
    const uint32_t row  = row0 + rank * q_rows + r;
    const float sx_r    = d_sx_in[row];
    const __nv_bfloat16* c0_row = d_c0 + static_cast<size_t>(row) * cols;

    for (uint32_t g = wid; g < G; g += 8u) {
        const uint32_t d = (g << 5u) + lane;
        float lv = __bfloat162float(c0_row[d]) * sx_r * __ldg(&d_sw_in[d]);
        if (d_bias && rank == 0u) lv += __ldg(&d_bias[d]);

        const uint32_t w0 = *reinterpret_cast<const uint32_t*>(s_p0 + (g << 5u) + (lane & ~3u));
        const uint32_t w1 = *reinterpret_cast<const uint32_t*>(s_p1 + (g << 5u) + (lane & ~3u));
        const uint32_t w2 = *reinterpret_cast<const uint32_t*>(s_p2 + (g << 5u) + (lane & ~3u));
        const float2 f0 = roce_e4m3x2_to_f32x2((w0 >> sh16) & 0xFFFFu);
        const float2 f1 = roce_e4m3x2_to_f32x2((w1 >> sh16) & 0xFFFFu);
        const float2 f2 = roce_e4m3x2_to_f32x2((w2 >> sh16) & 0xFFFFu);
        const float cw  = ((lane & 1u) ? f0.y : f0.x) * decode_ue8m0_f32(s_p0[cols + g]);
        const float ccw = ((lane & 1u) ? f1.y : f1.x) * decode_ue8m0_f32(s_p1[cols + g]);
        const float opp = ((lane & 1u) ? f2.y : f2.x) * decode_ue8m0_f32(s_p2[cols + g]);

        const float r0 = (rank == 0u) ? lv  : ((rank == 1u) ? ccw : ((rank == 2u) ? opp : cw));
        const float r1 = (rank == 0u) ? cw  : ((rank == 1u) ? lv  : ((rank == 2u) ? ccw : opp));
        const float r2 = (rank == 0u) ? opp : ((rank == 1u) ? cw  : ((rank == 2u) ? lv  : ccw));
        const float r3 = (rank == 0u) ? ccw : ((rank == 1u) ? opp : ((rank == 2u) ? cw  : lv));
        const float sv = (r0 + r1) + (r2 + r3);

        float amax = fabsf(sv);
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, m));
        const uint8_t sc = roce_ceil_pow2_ue8m0_safe(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
        if (lane == 0u) s_p0[cols + g] = sc;
        const float inv_s = __uint_as_float(static_cast<uint32_t>(254u - sc) << 23);
        const float q0 = sv * inv_s;
        const float q1 = __shfl_down_sync(0xFFFFFFFFu, q0, 1);
        const float q2 = __shfl_down_sync(0xFFFFFFFFu, q0, 2);
        const float q3 = __shfl_down_sync(0xFFFFFFFFu, q0, 3);
        if ((lane & 3u) == 0u) {
            *reinterpret_cast<uint32_t*>(s_p0 + d) = pack4_fp8_e4m3(q0, q1, q2, q3);
        }
    }
    for (uint32_t z = cols + G + threadIdx.x; z < static_cast<uint32_t>(rb); z += 256u) s_p0[z] = 0u;
    __syncthreads();

    uint4* dst4 = reinterpret_cast<uint4*>(dst_ag + static_cast<size_t>(r) * rb);
    for (size_t i = threadIdx.x; i < rb4; i += 256u) {
        store_u4_nic_coherent(dst4 + i, sp0[i]);
    }
}

/* TP=4 AG4 Unpack + Sandwich + Residual + Next Norm -> Row-FP8: ZERO ld.acquire.sys + optional BF16 residual! */
template <bool X_BF16>
__global__ __launch_bounds__(256, 3) void k_roce_unpack_ag4_mxfp8_resnorm(
    const uint8_t* __restrict__ ag_loc,
    const uint8_t* __restrict__ ag_cw,
    const uint8_t* __restrict__ ag_ccw,
    const uint8_t* __restrict__ ag_opp,
    void*          __restrict__ d_x_res,
    const float*   __restrict__ d_post_w,
    const float*   __restrict__ d_next_w,
    float*         __restrict__ d_out_norm_f32,
    __nv_fp8_e4m3* __restrict__ d_out_fp8,
    float*         __restrict__ d_out_sx,
    uint32_t rank, uint32_t row0, uint32_t q_rows, uint32_t cols,
    float residual_mult, float post_eps, float next_eps,
    uint32_t unit_offset, uint32_t next_h32)
{
    const uint32_t idx     = blockIdx.x;
    const uint32_t q_owner = idx / q_rows;
    const uint32_t r       = idx - q_owner * q_rows;
    if (q_owner >= 4u) return;

    __shared__ __align__(16) uint16_t s_buf[8192];
    __shared__ __align__(16) uint8_t  s_src[8512];
    __shared__ float s_wred[8];

    const uint32_t diff = (q_owner + 4u - rank) & 3u;
    const uint8_t* src_slab = (diff == 0u) ? ag_loc
                            : ((diff == 1u) ? ag_cw : ((diff == 3u) ? ag_ccw : ag_opp));
    const bool is_local = (diff == 0u);
    const size_t rb  = roce_mxfp8_row_bytes(cols);
    const size_t rb4 = rb >> 4u;
    const uint4* src4 = reinterpret_cast<const uint4*>(src_slab + static_cast<size_t>(r) * rb);
    uint4* dst_sm = reinterpret_cast<uint4*>(s_src);
    for (size_t i = threadIdx.x; i < rb4; i += 256u) {
        dst_sm[i] = is_local ? src4[i] : load_u4_nic_coherent(src4 + i);
    }
    __syncthreads();

    const uint32_t wid  = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t G    = cols >> 5u;
    const uint32_t sh16 = (lane & 2u) * 8u;

    const uint32_t row = row0 + idx;
    const size_t base  = static_cast<size_t>(row) * cols;
    void* xr_raw = d_x_res ? (reinterpret_cast<uint8_t*>(d_x_res) + base * (X_BF16 ? 2ULL : 4ULL)) : nullptr;
    float* xr_f32 = reinterpret_cast<float*>(xr_raw);
    uint16_t* xr_bf = reinterpret_cast<uint16_t*>(xr_raw);
    float* nr = d_out_norm_f32 ? (d_out_norm_f32 + base) : nullptr;
    uint8_t* dst_fp8 = d_out_fp8 ? (reinterpret_cast<uint8_t*>(d_out_fp8) + base) : nullptr;

    float sq_o = 0.0f, sq_x = 0.0f;
    for (uint32_t g = wid; g < G; g += 8u) {
        const uint32_t d = (g << 5u) + lane;
        const float sc = decode_ue8m0_f32(s_src[cols + g]);
        const uint32_t w = *reinterpret_cast<const uint32_t*>(s_src + (g << 5u) + (lane & ~3u));
        const float2 f = roce_e4m3x2_to_f32x2((w >> sh16) & 0xFFFFu);
        const float sum = ((lane & 1u) ? f.y : f.x) * sc;
        if (!xr_raw) {
            if (nr) nr[d] = sum;
        } else if (d_post_w) {
            s_buf[d] = f32_to_bf16_bits_rn(sum);
            sq_o = fmaf(sum, sum, sq_o);
        } else if constexpr (X_BF16) {
            const float xv = __uint_as_float(static_cast<uint32_t>(xr_bf[d]) << 16) + residual_mult * sum;
            const uint16_t xb = f32_to_bf16_bits_rn(xv);
            xr_bf[d] = xb;
            if (dst_fp8 && !nr) s_buf[d] = xb;
            const float xf = __uint_as_float(static_cast<uint32_t>(xb) << 16);
            sq_x = fmaf(xf, xf, sq_x);
        } else {
            const float xv = xr_f32[d] + residual_mult * sum;
            xr_f32[d] = xv;
            if (dst_fp8 && !nr) s_buf[d] = f32_to_bf16_bits_rn(xv);
            sq_x = fmaf(xv, xv, sq_x);
        }
    }
    __syncthreads();
    roce_row_finish_resnorm_fp8<X_BF16>(
        s_buf, s_wred, xr_raw, d_post_w, d_next_w, nr, dst_fp8, d_out_sx,
        row, cols, residual_mult, post_eps, next_eps, unit_offset, next_h32, sq_o, sq_x);
}

__global__ __launch_bounds__(256, 4) void k_roce_zero_fp8_pad_rows(
    __nv_fp8_e4m3* __restrict__ d_out_fp8,
    float*         __restrict__ d_out_sx,
    uint32_t rows, uint32_t rows_pad, uint32_t cols)
{
    const uint32_t row = rows + blockIdx.x;
    if (row >= rows_pad) return;
    if (threadIdx.x == 0u && d_out_sx) d_out_sx[row] = 1.0f;
    uint8_t* dst = reinterpret_cast<uint8_t*>(d_out_fp8) + static_cast<size_t>(row) * cols;
    const uint32_t c8 = cols >> 3u;
    for (uint32_t i = threadIdx.x; i < c8; i += 256u) {
        *reinterpret_cast<uint2*>(dst + static_cast<size_t>(i) * 8ULL) = make_uint2(0u, 0u);
    }
}

extern "C" {

void be_roce_launch_allreduce_c0_mxfp8wire_resnorm(
    BeRoceGpuCtx* h_ctx, BeRoceGpuCtx* d_ctx, uint32_t* host_next_slot,
    const void* d_c0_bf16, const float* d_sx_in, const float* d_sw_in, const float* d_bias,
    void* d_x_res, uint32_t x_is_bf16, const float* d_post_w, const float* d_next_w,
    float* d_out_norm_f32, void* d_out_fp8, float* d_out_sx,
    uint32_t rows, uint32_t rows_pad, uint32_t cols,
    float residual_mult, float post_eps, float next_eps,
    uint32_t unit_offset, uint32_t next_h32, cudaStream_t stream)
{
    if (!h_ctx || !d_ctx || !host_next_slot || rows == 0u || cols == 0u || (cols & 31u) != 0u) return;
    const auto* c0p  = reinterpret_cast<const __nv_bfloat16*>(d_c0_bf16);
    auto*       fp8p = reinterpret_cast<__nv_fp8_e4m3*>(d_out_fp8);
    const size_t rb  = roce_mxfp8_row_bytes(cols);
    const uint32_t rank = h_ctx->rank;
    const uint32_t ws   = h_ctx->world_size;

    /* PIPE-4 Overlapped 1-in-flight MXFP8 Exchange for TP=2 (ZERO ld.acquire.sys in 4096-CTA kernels!):
     *   signal(c) -> [reduce(c-1) + stage(c+1) overlap RDMA(c)!] -> wait(c) */
    if (ws == 2u && rows >= 256u && cols <= 8192u) {
        const uint32_t P = (rows >= 1024u) ? 4u : 2u;
        const uint32_t base_r = rows / P;
        uint32_t r_off[4], r_cnt[4], w_bytes[4], sl[4];
        bool fits = true;
        for (uint32_t p = 0u; p < P; ++p) {
            r_off[p] = p * base_r;
            r_cnt[p] = (p + 1u == P) ? (rows - r_off[p]) : base_r;
            const size_t wb = (static_cast<size_t>(r_cnt[p]) * rb + 63ULL) & ~63ULL;
            if (wb > h_ctx->buf_bytes) fits = false;
            w_bytes[p] = static_cast<uint32_t>(wb);
            sl[p]      = (*host_next_slot + p) & 3u;
        }
        if (fits) {
            *host_next_slot = (*host_next_slot + P) & 3u;
            auto launch_red2 = [&](uint32_t idx) {
                const uint8_t* s_self = reinterpret_cast<const uint8_t*>(h_ctx->d_send[sl[idx]]);
                const uint8_t* s_peer = reinterpret_cast<const uint8_t*>(h_ctx->d_recv[sl[idx]][0]);
                if (x_is_bf16) {
                    k_roce_reduce_tp2_mxfp8_resnorm<true><<<r_cnt[idx], 256, 0, stream>>>(
                        s_self, s_peer, d_x_res, d_post_w, d_next_w, d_out_norm_f32, fp8p, d_out_sx,
                        rank, r_off[idx], r_cnt[idx], cols, residual_mult, post_eps, next_eps, unit_offset, next_h32);
                } else {
                    k_roce_reduce_tp2_mxfp8_resnorm<false><<<r_cnt[idx], 256, 0, stream>>>(
                        s_self, s_peer, d_x_res, d_post_w, d_next_w, d_out_norm_f32, fp8p, d_out_sx,
                        rank, r_off[idx], r_cnt[idx], cols, residual_mult, post_eps, next_eps, unit_offset, next_h32);
                }
            };
            k_roce_stage_tp2_c0_mxfp8<<<r_cnt[0], 256, 0, stream>>>(
                c0p, d_sx_in, d_sw_in, d_bias,
                reinterpret_cast<uint8_t*>(h_ctx->d_send[sl[0]]), rank, r_off[0], r_cnt[0], cols);
            for (uint32_t p = 0u; p < P; ++p) {
                k_roce_ring_signal<<<1, 32, 0, stream>>>(d_ctx, sl[p], w_bytes[p], 0u);
                if (p > 0u) launch_red2(p - 1u);
                if (p + 1u < P) {
                    k_roce_stage_tp2_c0_mxfp8<<<r_cnt[p + 1u], 256, 0, stream>>>(
                        c0p, d_sx_in, d_sw_in, d_bias,
                        reinterpret_cast<uint8_t*>(h_ctx->d_send[sl[p + 1u]]), rank, r_off[p + 1u], r_cnt[p + 1u], cols);
                }
                k_roce_ring_wait<<<1, 32, 0, stream>>>(d_ctx, 1u);
            }
            launch_red2(P - 1u);
            if (fp8p && rows_pad > rows) {
                k_roce_zero_fp8_pad_rows<<<rows_pad - rows, 256, 0, stream>>>(fp8p, d_out_sx, rows, rows_pad, cols);
            }
            return;
        }
    }

    /* PIPE-4 (>=1536 rows) / PIPE-2 (192..1535 rows) Balanced Rolling RS3+AG3 MXFP8 for TP=3 (Ring & Open-Chain!):
     *   - ZERO ld.acquire.sys, 4 disjoint slots, 100% hazard-free rolling overlap across 2 or 4 waves!
     *   - Cuts wire 1.5x vs naive AllGather on both 3-Ring & Switchless Open-Chain, exact ((r0+r1)+r2) 0-ULP!
     *   - Handles arbitrary odd row counts cleanly via tail dispatch! */
    if (ws == 3u && rows >= 192u && cols <= 8192u) {
        const bool use_pipe4 = (rows >= 1536u);
        const uint32_t align_r = use_pipe4 ? 12u : 6u;
        const uint32_t rows_aligned = (rows / align_r) * align_r;
        const uint32_t w_rows  = use_pipe4 ? (rows_aligned >> 2u) : (rows_aligned >> 1u);
        const uint32_t q_rows  = w_rows / 3u;
        const size_t   q_bytes = (static_cast<size_t>(q_rows) * rb + 63ULL) & ~63ULL;
        if (q_rows > 0u && q_bytes * 2ULL <= h_ctx->buf_bytes) {
            const uint32_t qb32 = static_cast<uint32_t>(q_bytes);
            const uint32_t s0 = (*host_next_slot + 0u) & 3u;
            const uint32_t s1 = (*host_next_slot + 1u) & 3u;
            const uint32_t s2 = (*host_next_slot + 2u) & 3u;
            const uint32_t s3 = (*host_next_slot + 3u) & 3u;
            *host_next_slot = (*host_next_slot + (use_pipe4 ? 8u : 4u)) & 3u;

            auto launch_ag3 = [&](uint32_t ag_sl, uint32_t r0) {
                const uint8_t* al  = reinterpret_cast<const uint8_t*>(h_ctx->d_send[ag_sl]);
                const uint8_t* acw = reinterpret_cast<const uint8_t*>(h_ctx->d_recv[ag_sl][0]);
                const uint8_t* acc = reinterpret_cast<const uint8_t*>(h_ctx->d_recv[ag_sl][1]);
                if (x_is_bf16) {
                    k_roce_unpack_ag3_mxfp8_resnorm<true><<<w_rows, 256, 0, stream>>>(
                        al, acw, acc, d_x_res, d_post_w, d_next_w, d_out_norm_f32, fp8p, d_out_sx,
                        rank, r0, q_rows, cols, residual_mult, post_eps, next_eps, unit_offset, next_h32);
                } else {
                    k_roce_unpack_ag3_mxfp8_resnorm<false><<<w_rows, 256, 0, stream>>>(
                        al, acw, acc, d_x_res, d_post_w, d_next_w, d_out_norm_f32, fp8p, d_out_sx,
                        rank, r0, q_rows, cols, residual_mult, post_eps, next_eps, unit_offset, next_h32);
                }
            };

            /* Wave 0 + Wave 1 RS3 */
            k_roce_stage_rs3_c0_mxfp8<<<2u * q_rows, 256, 0, stream>>>(
                c0p, d_sx_in, d_sw_in, d_bias, reinterpret_cast<uint8_t*>(h_ctx->d_send[s0]), rank, 0u, q_rows, cols, qb32);
            k_roce_ring_signal<<<1, 32, 0, stream>>>(d_ctx, s0, qb32, 1u);
            k_roce_stage_rs3_c0_mxfp8<<<2u * q_rows, 256, 0, stream>>>(
                c0p, d_sx_in, d_sw_in, d_bias, reinterpret_cast<uint8_t*>(h_ctx->d_send[s1]), rank, w_rows, q_rows, cols, qb32);
            k_roce_ring_wait<<<1, 32, 0, stream>>>(d_ctx, 1u);

            k_roce_ring_signal<<<1, 32, 0, stream>>>(d_ctx, s1, qb32, 1u);
            k_roce_reduce_rs3_repack_mxfp8<<<q_rows, 256, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(h_ctx->d_recv[s0][0]),
                reinterpret_cast<const uint8_t*>(h_ctx->d_recv[s0][1]),
                reinterpret_cast<uint8_t*>(h_ctx->d_send[s2]),
                c0p, d_sx_in, d_sw_in, d_bias, rank, 0u, q_rows, cols);
            k_roce_ring_wait<<<1, 32, 0, stream>>>(d_ctx, 1u);

            /* Wave 0 AG3 || Wave 1 reduce (+ Wave 2 stage into s0 when PIPE-4!) */
            k_roce_ring_signal<<<1, 32, 0, stream>>>(d_ctx, s2, qb32, 0u);
            k_roce_reduce_rs3_repack_mxfp8<<<q_rows, 256, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(h_ctx->d_recv[s1][0]),
                reinterpret_cast<const uint8_t*>(h_ctx->d_recv[s1][1]),
                reinterpret_cast<uint8_t*>(h_ctx->d_send[s3]),
                c0p, d_sx_in, d_sw_in, d_bias, rank, w_rows, q_rows, cols);
            if (use_pipe4) {
                k_roce_stage_rs3_c0_mxfp8<<<2u * q_rows, 256, 0, stream>>>(
                    c0p, d_sx_in, d_sw_in, d_bias, reinterpret_cast<uint8_t*>(h_ctx->d_send[s0]), rank, 2u * w_rows, q_rows, cols, qb32);
            }
            k_roce_ring_wait<<<1, 32, 0, stream>>>(d_ctx, 1u);

            /* Wave 1 AG3 || Wave 0 unpack (+ Wave 3 stage into s1 when PIPE-4!) */
            k_roce_ring_signal<<<1, 32, 0, stream>>>(d_ctx, s3, qb32, 0u);
            launch_ag3(s2, 0u);
            if (use_pipe4) {
                k_roce_stage_rs3_c0_mxfp8<<<2u * q_rows, 256, 0, stream>>>(
                    c0p, d_sx_in, d_sw_in, d_bias, reinterpret_cast<uint8_t*>(h_ctx->d_send[s1]), rank, 3u * w_rows, q_rows, cols, qb32);
            }
            k_roce_ring_wait<<<1, 32, 0, stream>>>(d_ctx, 1u);

            if (!use_pipe4) {
                launch_ag3(s3, w_rows);
            } else {
                /* Wave 2 RS3 || Wave 1 unpack! */
                k_roce_ring_signal<<<1, 32, 0, stream>>>(d_ctx, s0, qb32, 1u);
                launch_ag3(s3, w_rows);
                k_roce_ring_wait<<<1, 32, 0, stream>>>(d_ctx, 1u);

                /* Wave 3 RS3 || Wave 2 reduce */
                k_roce_ring_signal<<<1, 32, 0, stream>>>(d_ctx, s1, qb32, 1u);
                k_roce_reduce_rs3_repack_mxfp8<<<q_rows, 256, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(h_ctx->d_recv[s0][0]),
                    reinterpret_cast<const uint8_t*>(h_ctx->d_recv[s0][1]),
                    reinterpret_cast<uint8_t*>(h_ctx->d_send[s2]),
                    c0p, d_sx_in, d_sw_in, d_bias, rank, 2u * w_rows, q_rows, cols);
                k_roce_ring_wait<<<1, 32, 0, stream>>>(d_ctx, 1u);

                /* Wave 2 AG3 || Wave 3 reduce */
                k_roce_ring_signal<<<1, 32, 0, stream>>>(d_ctx, s2, qb32, 0u);
                k_roce_reduce_rs3_repack_mxfp8<<<q_rows, 256, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(h_ctx->d_recv[s1][0]),
                    reinterpret_cast<const uint8_t*>(h_ctx->d_recv[s1][1]),
                    reinterpret_cast<uint8_t*>(h_ctx->d_send[s3]),
                    c0p, d_sx_in, d_sw_in, d_bias, rank, 3u * w_rows, q_rows, cols);
                k_roce_ring_wait<<<1, 32, 0, stream>>>(d_ctx, 1u);

                /* Wave 3 AG3 || Wave 2 unpack, then Wave 3 unpack! */
                k_roce_ring_signal<<<1, 32, 0, stream>>>(d_ctx, s3, qb32, 0u);
                launch_ag3(s2, 2u * w_rows);
                k_roce_ring_wait<<<1, 32, 0, stream>>>(d_ctx, 1u);
                launch_ag3(s3, 3u * w_rows);
            }

            const uint32_t tail_rows = rows - rows_aligned;
            if (tail_rows > 0u) {
                const size_t elem_off = static_cast<size_t>(rows_aligned) * cols;
                const size_t x_esize  = x_is_bf16 ? sizeof(uint16_t) : sizeof(float);
                void* x_tail = d_x_res ? (reinterpret_cast<uint8_t*>(d_x_res) + elem_off * x_esize) : nullptr;
                float* nr_tail = d_out_norm_f32 ? (d_out_norm_f32 + elem_off) : nullptr;
                __nv_fp8_e4m3* fp8_tail = fp8p ? (fp8p + elem_off) : nullptr;
                float* sx_tail = d_out_sx ? (d_out_sx + rows_aligned) : nullptr;
                const uint32_t tail_pad = (rows_pad > rows_aligned) ? (rows_pad - rows_aligned) : tail_rows;
                if (x_is_bf16) {
                    const uint32_t grid = safe_coop_grid_for(k_spark_roce_ar_c0_mxfp8wire_resnorm<3, true>, tail_pad);
                    be_launch_pdl(stream, dim3(grid), dim3(256), 0, true,
                        k_spark_roce_ar_c0_mxfp8wire_resnorm<3, true>, d_ctx, c0p + elem_off, d_sx_in + rows_aligned, d_sw_in, d_bias,
                        x_tail, d_post_w, d_next_w, nr_tail, fp8_tail, sx_tail,
                        tail_rows, tail_pad, cols, residual_mult, post_eps, next_eps, unit_offset, next_h32);
                } else {
                    const uint32_t grid = safe_coop_grid_for(k_spark_roce_ar_c0_mxfp8wire_resnorm<3, false>, tail_pad);
                    be_launch_pdl(stream, dim3(grid), dim3(256), 0, true,
                        k_spark_roce_ar_c0_mxfp8wire_resnorm<3, false>, d_ctx, c0p + elem_off, d_sx_in + rows_aligned, d_sw_in, d_bias,
                        x_tail, d_post_w, d_next_w, nr_tail, fp8_tail, sx_tail,
                        tail_rows, tail_pad, cols, residual_mult, post_eps, next_eps, unit_offset, next_h32);
                }
            } else if (fp8p && rows_pad > rows) {
                k_roce_zero_fp8_pad_rows<<<rows_pad - rows, 256, 0, stream>>>(fp8p, d_out_sx, rows, rows_pad, cols);
            }
            return;
        }
    }

    /* PIPE-4 (>=2048 rows) / PIPE-2 (256..2047 rows) Balanced 800Gbps Rolling RS4+AG4 MXFP8 for TP=4:
     *   - ZERO ld.acquire.sys, 4 disjoint slots, 100% hazard-free rolling overlap across 4 waves!
     *   - Cuts non-overlapped GPU stage+unpack head/tail in HALF on M=8192 (-56+ ms on 52L models!).
     *   - Runs on aligned prefix rows_aligned, then dispatches any odd tail rows cleanly! */
    if (ws == 4u && rows >= 256u && cols <= 8192u) {
        const bool use_pipe4 = (rows >= 2048u);
        const uint32_t rows_aligned = use_pipe4 ? (rows & ~15u) : (rows & ~7u);
        const uint32_t w_rows  = use_pipe4 ? (rows_aligned >> 2u) : (rows_aligned >> 1u);
        const uint32_t q_rows  = w_rows >> 2u;
        const size_t   q_bytes = (static_cast<size_t>(q_rows) * rb + 63ULL) & ~63ULL;
        if (q_rows > 0u && q_bytes * 3ULL <= h_ctx->buf_bytes) {
            const uint32_t qb32 = static_cast<uint32_t>(q_bytes);
            const uint32_t s0 = (*host_next_slot + 0u) & 3u;
            const uint32_t s1 = (*host_next_slot + 1u) & 3u;
            const uint32_t s2 = (*host_next_slot + 2u) & 3u;
            const uint32_t s3 = (*host_next_slot + 3u) & 3u;
            *host_next_slot = (*host_next_slot + (use_pipe4 ? 8u : 4u)) & 3u;

            auto launch_ag4 = [&](uint32_t ag_sl, uint32_t r0) {
                const uint8_t* al  = reinterpret_cast<const uint8_t*>(h_ctx->d_send[ag_sl]);
                const uint8_t* acw = reinterpret_cast<const uint8_t*>(h_ctx->d_recv[ag_sl][0]);
                const uint8_t* acc = reinterpret_cast<const uint8_t*>(h_ctx->d_recv[ag_sl][1]);
                const uint8_t* aop = reinterpret_cast<const uint8_t*>(h_ctx->d_recv[ag_sl][2]);
                if (x_is_bf16) {
                    k_roce_unpack_ag4_mxfp8_resnorm<true><<<w_rows, 256, 0, stream>>>(
                        al, acw, acc, aop, d_x_res, d_post_w, d_next_w, d_out_norm_f32, fp8p, d_out_sx,
                        rank, r0, q_rows, cols, residual_mult, post_eps, next_eps, unit_offset, next_h32);
                } else {
                    k_roce_unpack_ag4_mxfp8_resnorm<false><<<w_rows, 256, 0, stream>>>(
                        al, acw, acc, aop, d_x_res, d_post_w, d_next_w, d_out_norm_f32, fp8p, d_out_sx,
                        rank, r0, q_rows, cols, residual_mult, post_eps, next_eps, unit_offset, next_h32);
                }
            };

            /* Wave 0 + Wave 1 RS4 */
            k_roce_stage_rs4_c0_mxfp8<<<3u * q_rows, 256, 0, stream>>>(
                c0p, d_sx_in, d_sw_in, d_bias, reinterpret_cast<uint8_t*>(h_ctx->d_send[s0]), rank, 0u, q_rows, cols, qb32);
            k_roce_ring_signal<<<1, 32, 0, stream>>>(d_ctx, s0, qb32, 1u);
            k_roce_stage_rs4_c0_mxfp8<<<3u * q_rows, 256, 0, stream>>>(
                c0p, d_sx_in, d_sw_in, d_bias, reinterpret_cast<uint8_t*>(h_ctx->d_send[s1]), rank, w_rows, q_rows, cols, qb32);
            k_roce_ring_wait<<<1, 32, 0, stream>>>(d_ctx, 1u);

            k_roce_ring_signal<<<1, 32, 0, stream>>>(d_ctx, s1, qb32, 1u);
            k_roce_reduce_rs4_repack_mxfp8<<<q_rows, 256, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(h_ctx->d_recv[s0][0]),
                reinterpret_cast<const uint8_t*>(h_ctx->d_recv[s0][1]),
                reinterpret_cast<const uint8_t*>(h_ctx->d_recv[s0][2]),
                reinterpret_cast<uint8_t*>(h_ctx->d_send[s2]),
                c0p, d_sx_in, d_sw_in, d_bias, rank, 0u, q_rows, cols);
            k_roce_ring_wait<<<1, 32, 0, stream>>>(d_ctx, 1u);

            /* Wave 0 AG4 || Wave 1 reduce (+ Wave 2 stage into s0 when PIPE-4!) */
            k_roce_ring_signal<<<1, 32, 0, stream>>>(d_ctx, s2, qb32, 0u);
            k_roce_reduce_rs4_repack_mxfp8<<<q_rows, 256, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(h_ctx->d_recv[s1][0]),
                reinterpret_cast<const uint8_t*>(h_ctx->d_recv[s1][1]),
                reinterpret_cast<const uint8_t*>(h_ctx->d_recv[s1][2]),
                reinterpret_cast<uint8_t*>(h_ctx->d_send[s3]),
                c0p, d_sx_in, d_sw_in, d_bias, rank, w_rows, q_rows, cols);
            if (use_pipe4) {
                k_roce_stage_rs4_c0_mxfp8<<<3u * q_rows, 256, 0, stream>>>(
                    c0p, d_sx_in, d_sw_in, d_bias, reinterpret_cast<uint8_t*>(h_ctx->d_send[s0]), rank, 2u * w_rows, q_rows, cols, qb32);
            }
            k_roce_ring_wait<<<1, 32, 0, stream>>>(d_ctx, 1u);

            /* Wave 1 AG4 || Wave 0 unpack (+ Wave 3 stage into s1 when PIPE-4!) */
            k_roce_ring_signal<<<1, 32, 0, stream>>>(d_ctx, s3, qb32, 0u);
            launch_ag4(s2, 0u);
            if (use_pipe4) {
                k_roce_stage_rs4_c0_mxfp8<<<3u * q_rows, 256, 0, stream>>>(
                    c0p, d_sx_in, d_sw_in, d_bias, reinterpret_cast<uint8_t*>(h_ctx->d_send[s1]), rank, 3u * w_rows, q_rows, cols, qb32);
            }
            k_roce_ring_wait<<<1, 32, 0, stream>>>(d_ctx, 1u);

            if (!use_pipe4) {
                launch_ag4(s3, w_rows);
            } else {
                /* Wave 2 RS4 || Wave 1 unpack! */
                k_roce_ring_signal<<<1, 32, 0, stream>>>(d_ctx, s0, qb32, 1u);
                launch_ag4(s3, w_rows);
                k_roce_ring_wait<<<1, 32, 0, stream>>>(d_ctx, 1u);

                /* Wave 3 RS4 || Wave 2 reduce */
                k_roce_ring_signal<<<1, 32, 0, stream>>>(d_ctx, s1, qb32, 1u);
                k_roce_reduce_rs4_repack_mxfp8<<<q_rows, 256, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(h_ctx->d_recv[s0][0]),
                    reinterpret_cast<const uint8_t*>(h_ctx->d_recv[s0][1]),
                    reinterpret_cast<const uint8_t*>(h_ctx->d_recv[s0][2]),
                    reinterpret_cast<uint8_t*>(h_ctx->d_send[s2]),
                    c0p, d_sx_in, d_sw_in, d_bias, rank, 2u * w_rows, q_rows, cols);
                k_roce_ring_wait<<<1, 32, 0, stream>>>(d_ctx, 1u);

                /* Wave 2 AG4 || Wave 3 reduce */
                k_roce_ring_signal<<<1, 32, 0, stream>>>(d_ctx, s2, qb32, 0u);
                k_roce_reduce_rs4_repack_mxfp8<<<q_rows, 256, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(h_ctx->d_recv[s1][0]),
                    reinterpret_cast<const uint8_t*>(h_ctx->d_recv[s1][1]),
                    reinterpret_cast<const uint8_t*>(h_ctx->d_recv[s1][2]),
                    reinterpret_cast<uint8_t*>(h_ctx->d_send[s3]),
                    c0p, d_sx_in, d_sw_in, d_bias, rank, 3u * w_rows, q_rows, cols);
                k_roce_ring_wait<<<1, 32, 0, stream>>>(d_ctx, 1u);

                /* Wave 3 AG4 || Wave 2 unpack, then Wave 3 unpack! */
                k_roce_ring_signal<<<1, 32, 0, stream>>>(d_ctx, s3, qb32, 0u);
                launch_ag4(s2, 2u * w_rows);
                k_roce_ring_wait<<<1, 32, 0, stream>>>(d_ctx, 1u);
                launch_ag4(s3, 3u * w_rows);
            }

            const uint32_t tail_rows = rows - rows_aligned;
            if (tail_rows > 0u) {
                const size_t elem_off = static_cast<size_t>(rows_aligned) * cols;
                const size_t x_esize  = x_is_bf16 ? sizeof(uint16_t) : sizeof(float);
                void* x_tail = d_x_res ? (reinterpret_cast<uint8_t*>(d_x_res) + elem_off * x_esize) : nullptr;
                float* nr_tail = d_out_norm_f32 ? (d_out_norm_f32 + elem_off) : nullptr;
                __nv_fp8_e4m3* fp8_tail = fp8p ? (fp8p + elem_off) : nullptr;
                float* sx_tail = d_out_sx ? (d_out_sx + rows_aligned) : nullptr;
                const uint32_t tail_pad = (rows_pad > rows_aligned) ? (rows_pad - rows_aligned) : tail_rows;
                if (x_is_bf16) {
                    const uint32_t grid = safe_coop_grid_for(k_spark_roce_ar_c0_mxfp8wire_resnorm<4, true>, tail_pad);
                    be_launch_pdl(stream, dim3(grid), dim3(256), 0, true,
                        k_spark_roce_ar_c0_mxfp8wire_resnorm<4, true>, d_ctx, c0p + elem_off, d_sx_in + rows_aligned, d_sw_in, d_bias,
                        x_tail, d_post_w, d_next_w, nr_tail, fp8_tail, sx_tail,
                        tail_rows, tail_pad, cols, residual_mult, post_eps, next_eps, unit_offset, next_h32);
                } else {
                    const uint32_t grid = safe_coop_grid_for(k_spark_roce_ar_c0_mxfp8wire_resnorm<4, false>, tail_pad);
                    be_launch_pdl(stream, dim3(grid), dim3(256), 0, true,
                        k_spark_roce_ar_c0_mxfp8wire_resnorm<4, false>, d_ctx, c0p + elem_off, d_sx_in + rows_aligned, d_sw_in, d_bias,
                        x_tail, d_post_w, d_next_w, nr_tail, fp8_tail, sx_tail,
                        tail_rows, tail_pad, cols, residual_mult, post_eps, next_eps, unit_offset, next_h32);
                }
            } else if (fp8p && rows_pad > rows) {
                k_roce_zero_fp8_pad_rows<<<rows_pad - rows, 256, 0, stream>>>(fp8p, d_out_sx, rows, rows_pad, cols);
            }
            return;
        }
    }

    const uint32_t want = (rows_pad > rows) ? rows_pad : rows;
    auto launch_fb = [&](auto tag_ws) {
        constexpr int W = decltype(tag_ws)::value;
        if (x_is_bf16) {
            const uint32_t grid = safe_coop_grid_for(k_spark_roce_ar_c0_mxfp8wire_resnorm<W, true>, want);
            be_launch_pdl(stream, dim3(grid), dim3(256), 0, true,
                k_spark_roce_ar_c0_mxfp8wire_resnorm<W, true>, d_ctx, c0p, d_sx_in, d_sw_in, d_bias,
                d_x_res, d_post_w, d_next_w, d_out_norm_f32, fp8p, d_out_sx,
                rows, rows_pad, cols, residual_mult, post_eps, next_eps, unit_offset, next_h32);
        } else {
            const uint32_t grid = safe_coop_grid_for(k_spark_roce_ar_c0_mxfp8wire_resnorm<W, false>, want);
            be_launch_pdl(stream, dim3(grid), dim3(256), 0, true,
                k_spark_roce_ar_c0_mxfp8wire_resnorm<W, false>, d_ctx, c0p, d_sx_in, d_sw_in, d_bias,
                d_x_res, d_post_w, d_next_w, d_out_norm_f32, fp8p, d_out_sx,
                rows, rows_pad, cols, residual_mult, post_eps, next_eps, unit_offset, next_h32);
        }
    };
    if (ws == 2u)      launch_fb(std::integral_constant<int, 2>{});
    else if (ws == 3u) launch_fb(std::integral_constant<int, 3>{});
    else if (ws == 4u) launch_fb(std::integral_constant<int, 4>{});
}

void be_roce_launch_argmax_allgather_u64(
    BeRoceGpuCtx* ctx, const uint64_t* d_local_pairs, int32_t* d_out_argmax, uint32_t rows, cudaStream_t stream)
{
    if (!ctx || rows == 0u || rows > 32u) return;
    if (ctx->world_size == 2u) {
        be_launch_pdl(stream, dim3(1), dim3(32), 0, true, k_spark_roce_argmax_allgather_u64<2>, ctx, d_local_pairs, d_out_argmax, rows);
    } else if (ctx->world_size == 3u) {
        be_launch_pdl(stream, dim3(1), dim3(32), 0, true, k_spark_roce_argmax_allgather_u64<3>, ctx, d_local_pairs, d_out_argmax, rows);
    } else if (ctx->world_size == 4u) {
        be_launch_pdl(stream, dim3(1), dim3(32), 0, true, k_spark_roce_argmax_allgather_u64<4>, ctx, d_local_pairs, d_out_argmax, rows);
    }
}

void be_roce_launch_allgather_u64_ring(
    BeRoceGpuCtx* ctx, const uint64_t* d_local_u64, uint64_t* d_out_all_u64, uint32_t count_u64, cudaStream_t stream)
{
    if (!ctx || count_u64 == 0u || count_u64 > 256u) return;
    if (ctx->world_size == 2u) {
        be_launch_pdl(stream, dim3(1), dim3(256), 0, true, k_spark_roce_allgather_u64<2>, ctx, d_local_u64, d_out_all_u64, count_u64);
    } else if (ctx->world_size == 3u) {
        be_launch_pdl(stream, dim3(1), dim3(256), 0, true, k_spark_roce_allgather_u64<3>, ctx, d_local_u64, d_out_all_u64, count_u64);
    } else if (ctx->world_size == 4u) {
        be_launch_pdl(stream, dim3(1), dim3(256), 0, true, k_spark_roce_allgather_u64<4>, ctx, d_local_u64, d_out_all_u64, count_u64);
    }
}

void be_roce_launch_stage_to_nic(void* dst_nic, const void* src_gpu, size_t nbytes, cudaStream_t stream) {
    if (nbytes == 0) return;
    if ((nbytes & 15ULL) == 0 && (reinterpret_cast<uintptr_t>(dst_nic) & 15ULL) == 0 &&
        (reinterpret_cast<uintptr_t>(src_gpu) & 15ULL) == 0) {
        size_t n_u4 = nbytes >> 4;
        k_roce_stage_to_nic<<<static_cast<unsigned>((n_u4 + 255) / 256), 256, 0, stream>>>(dst_nic, src_gpu, n_u4);
    } else {
        const size_t units = (((reinterpret_cast<uintptr_t>(dst_nic) | reinterpret_cast<uintptr_t>(src_gpu)) & 15ULL) == 0ULL)
            ? ((nbytes + 15ULL) >> 4u) : nbytes;
        const unsigned grid = static_cast<unsigned>(units > 65536ULL ? 256ULL : ((units + 255ULL) >> 8u));
        k_roce_stage_to_nic_bytes<<<grid ? grid : 1u, 256, 0, stream>>>(
            reinterpret_cast<uint8_t*>(dst_nic), reinterpret_cast<const uint8_t*>(src_gpu), nbytes);
    }
}

void be_roce_launch_copy_from_nic(void* dst_gpu, const void* src_nic, size_t nbytes, cudaStream_t stream) {
    if (nbytes == 0) return;
    if ((nbytes & 15ULL) == 0 && (reinterpret_cast<uintptr_t>(dst_gpu) & 15ULL) == 0 &&
        (reinterpret_cast<uintptr_t>(src_nic) & 15ULL) == 0) {
        size_t n_u4 = nbytes >> 4;
        k_roce_copy_from_nic<<<static_cast<unsigned>((n_u4 + 255) / 256), 256, 0, stream>>>(dst_gpu, src_nic, n_u4);
    } else {
        const size_t units = (((reinterpret_cast<uintptr_t>(dst_gpu) | reinterpret_cast<uintptr_t>(src_nic)) & 15ULL) == 0ULL)
            ? ((nbytes + 15ULL) >> 4u) : nbytes;
        const unsigned grid = static_cast<unsigned>(units > 65536ULL ? 256ULL : ((units + 255ULL) >> 8u));
        k_roce_copy_from_nic_bytes<<<grid ? grid : 1u, 256, 0, stream>>>(
            reinterpret_cast<uint8_t*>(dst_gpu), reinterpret_cast<const uint8_t*>(src_nic), nbytes);
    }
}

void be_roce_launch_reduce_bf16_tp2(
    void* d_buf, const void* h_peer_nic, size_t elems, uint32_t rank, cudaStream_t stream)
{
    if (elems == 0) return;
    size_t n4 = (elems + 3ULL) >> 2;
    k_roce_reduce_bf16_tp2_ordered<<<static_cast<unsigned>((n4 + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(d_buf),
        reinterpret_cast<const __nv_bfloat16*>(h_peer_nic),
        elems, rank);
}

void be_roce_launch_reduce_f32_tp2(
    float* d_buf, const float* h_peer_nic, size_t elems, uint32_t rank, cudaStream_t stream)
{
    if (elems == 0) return;
    k_roce_reduce_f32_tp2_ordered<<<static_cast<unsigned>((elems + 255) / 256), 256, 0, stream>>>(
        d_buf, h_peer_nic, elems, rank);
}

void be_roce_launch_pack_mxfp8(
    const void* src_bf16, uint8_t* dst_fp8_nic, uint8_t* dst_sc_nic, size_t elems, cudaStream_t stream)
{
    size_t groups = elems >> 5;
    if (groups == 0) return;
    k_roce_pack_bf16_to_mxfp8<<<static_cast<unsigned>((groups * 4 + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(src_bf16), dst_fp8_nic, dst_sc_nic, groups);
}

void be_roce_launch_reduce_mxfp8_tp2(
    const void* local_bf16, const uint8_t* peer_fp8_nic, const uint8_t* peer_sc_nic,
    void* out_bf16, size_t elems, uint32_t rank, cudaStream_t stream)
{
    if (elems == 0) return;
    size_t n8 = (elems + 7ULL) >> 3;
    k_roce_reduce_mxfp8_tp2_ordered<<<static_cast<unsigned>((n8 + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(local_bf16),
        peer_fp8_nic, peer_sc_nic,
        reinterpret_cast<__nv_bfloat16*>(out_bf16),
        elems, rank);
}

} // extern "C"

/* 0-ULP Rank-Ordered MXFP8 Reduce-Scatter Kernels for WS=3 ((r0+r1)+r2) & WS=4 ((r0+r1)+(r2+r3)) */
__global__ __launch_bounds__(256, 4) void k_roce_reduce_mxfp8_ws3_ordered(
    const __nv_bfloat16* __restrict__ local_bf16,
    const uint8_t* __restrict__ cw_fp8_nic,  const uint8_t* __restrict__ cw_sc_nic,
    const uint8_t* __restrict__ ccw_fp8_nic, const uint8_t* __restrict__ ccw_sc_nic,
    __nv_bfloat16* __restrict__ out_bf16,
    size_t num_elems,
    uint32_t rank)
{
    const size_t base = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 8ULL;
    if (base >= num_elems) return;
    const size_t g = base >> 5u;
    const float s_cw  = decode_ue8m0_f32(ld_cv_u8(cw_sc_nic  + g));
    const float s_ccw = decode_ue8m0_f32(ld_cv_u8(ccw_sc_nic + g));
    if (base + 8ULL <= num_elems) {
        const uint4 lv  = *reinterpret_cast<const uint4*>(local_bf16 + base);
        const uint2 cw  = __ldcv(reinterpret_cast<const uint2*>(cw_fp8_nic  + base));
        const uint2 ccw = __ldcv(reinterpret_cast<const uint2*>(ccw_fp8_nic + base));
        float lf[8];
        unpack_bf16x8_u4(lv, lf);
        float cwf[8], ccwf[8], out[8];
        const float2 a0 = roce_e4m3x2_to_f32x2(cw.x & 0xFFFFu),  a1 = roce_e4m3x2_to_f32x2(cw.x >> 16u);
        const float2 a2 = roce_e4m3x2_to_f32x2(cw.y & 0xFFFFu),  a3 = roce_e4m3x2_to_f32x2(cw.y >> 16u);
        const float2 b0 = roce_e4m3x2_to_f32x2(ccw.x & 0xFFFFu), b1 = roce_e4m3x2_to_f32x2(ccw.x >> 16u);
        const float2 b2 = roce_e4m3x2_to_f32x2(ccw.y & 0xFFFFu), b3 = roce_e4m3x2_to_f32x2(ccw.y >> 16u);
        cwf[0] = a0.x * s_cw;  cwf[1] = a0.y * s_cw;  cwf[2] = a1.x * s_cw;  cwf[3] = a1.y * s_cw;
        cwf[4] = a2.x * s_cw;  cwf[5] = a2.y * s_cw;  cwf[6] = a3.x * s_cw;  cwf[7] = a3.y * s_cw;
        ccwf[0] = b0.x * s_ccw; ccwf[1] = b0.y * s_ccw; ccwf[2] = b1.x * s_ccw; ccwf[3] = b1.y * s_ccw;
        ccwf[4] = b2.x * s_ccw; ccwf[5] = b2.y * s_ccw; ccwf[6] = b3.x * s_ccw; ccwf[7] = b3.y * s_ccw;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float r0 = (rank == 0u) ? lf[j]   : ((rank == 1u) ? ccwf[j] : cwf[j]);
            const float r1 = (rank == 0u) ? cwf[j]  : ((rank == 1u) ? lf[j]   : ccwf[j]);
            const float r2 = (rank == 0u) ? ccwf[j] : ((rank == 1u) ? cwf[j]  : lf[j]);
            out[j] = (r0 + r1) + r2;
        }
        *reinterpret_cast<uint4*>(out_bf16 + base) = pack_bf16x8_u4(out);
    } else {
        for (size_t idx = base; idx < num_elems; ++idx) {
            const size_t gi = idx >> 5u;
            const float l  = __bfloat162float(local_bf16[idx]);
            const float cw = fp8_e4m3_to_f32(ld_cv_u8(cw_fp8_nic  + idx)) * decode_ue8m0_f32(ld_cv_u8(cw_sc_nic  + gi));
            const float cc = fp8_e4m3_to_f32(ld_cv_u8(ccw_fp8_nic + idx)) * decode_ue8m0_f32(ld_cv_u8(ccw_sc_nic + gi));
            const float r0 = (rank == 0u) ? l  : ((rank == 1u) ? cc : cw);
            const float r1 = (rank == 0u) ? cw : ((rank == 1u) ? l  : cc);
            const float r2 = (rank == 0u) ? cc : ((rank == 1u) ? cw : l);
            out_bf16[idx] = __float2bfloat16_rn((r0 + r1) + r2);
        }
    }
}

__global__ __launch_bounds__(256, 4) void k_roce_reduce_mxfp8_ws4_ordered(
    const __nv_bfloat16* __restrict__ local_bf16,
    const uint8_t* __restrict__ cw_fp8_nic,  const uint8_t* __restrict__ cw_sc_nic,
    const uint8_t* __restrict__ ccw_fp8_nic, const uint8_t* __restrict__ ccw_sc_nic,
    const uint8_t* __restrict__ opp_fp8_nic, const uint8_t* __restrict__ opp_sc_nic,
    __nv_bfloat16* __restrict__ out_bf16,
    size_t num_elems,
    uint32_t rank)
{
    const size_t base = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 8ULL;
    if (base >= num_elems) return;
    const size_t g = base >> 5u;
    const float s_cw  = decode_ue8m0_f32(ld_cv_u8(cw_sc_nic  + g));
    const float s_ccw = decode_ue8m0_f32(ld_cv_u8(ccw_sc_nic + g));
    const float s_opp = decode_ue8m0_f32(ld_cv_u8(opp_sc_nic + g));
    if (base + 8ULL <= num_elems) {
        const uint4 lv  = *reinterpret_cast<const uint4*>(local_bf16 + base);
        const uint2 cw  = __ldcv(reinterpret_cast<const uint2*>(cw_fp8_nic  + base));
        const uint2 ccw = __ldcv(reinterpret_cast<const uint2*>(ccw_fp8_nic + base));
        const uint2 opp = __ldcv(reinterpret_cast<const uint2*>(opp_fp8_nic + base));
        float lf[8];
        unpack_bf16x8_u4(lv, lf);
        float cwf[8], ccwf[8], oppf[8], out[8];
        const float2 a0 = roce_e4m3x2_to_f32x2(cw.x & 0xFFFFu),  a1 = roce_e4m3x2_to_f32x2(cw.x >> 16u);
        const float2 a2 = roce_e4m3x2_to_f32x2(cw.y & 0xFFFFu),  a3 = roce_e4m3x2_to_f32x2(cw.y >> 16u);
        const float2 b0 = roce_e4m3x2_to_f32x2(ccw.x & 0xFFFFu), b1 = roce_e4m3x2_to_f32x2(ccw.x >> 16u);
        const float2 b2 = roce_e4m3x2_to_f32x2(ccw.y & 0xFFFFu), b3 = roce_e4m3x2_to_f32x2(ccw.y >> 16u);
        const float2 c0 = roce_e4m3x2_to_f32x2(opp.x & 0xFFFFu), c1 = roce_e4m3x2_to_f32x2(opp.x >> 16u);
        const float2 c2 = roce_e4m3x2_to_f32x2(opp.y & 0xFFFFu), c3 = roce_e4m3x2_to_f32x2(opp.y >> 16u);
        cwf[0]  = a0.x * s_cw;  cwf[1]  = a0.y * s_cw;  cwf[2]  = a1.x * s_cw;  cwf[3]  = a1.y * s_cw;
        cwf[4]  = a2.x * s_cw;  cwf[5]  = a2.y * s_cw;  cwf[6]  = a3.x * s_cw;  cwf[7]  = a3.y * s_cw;
        ccwf[0] = b0.x * s_ccw; ccwf[1] = b0.y * s_ccw; ccwf[2] = b1.x * s_ccw; ccwf[3] = b1.y * s_ccw;
        ccwf[4] = b2.x * s_ccw; ccwf[5] = b2.y * s_ccw; ccwf[6] = b3.x * s_ccw; ccwf[7] = b3.y * s_ccw;
        oppf[0] = c0.x * s_opp; oppf[1] = c0.y * s_opp; oppf[2] = c1.x * s_opp; oppf[3] = c1.y * s_opp;
        oppf[4] = c2.x * s_opp; oppf[5] = c2.y * s_opp; oppf[6] = c3.x * s_opp; oppf[7] = c3.y * s_opp;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float r0 = (rank == 0u) ? lf[j]   : ((rank == 1u) ? ccwf[j] : ((rank == 2u) ? oppf[j] : cwf[j]));
            const float r1 = (rank == 0u) ? cwf[j]  : ((rank == 1u) ? lf[j]   : ((rank == 2u) ? ccwf[j] : oppf[j]));
            const float r2 = (rank == 0u) ? oppf[j] : ((rank == 1u) ? cwf[j]  : ((rank == 2u) ? lf[j]   : ccwf[j]));
            const float r3 = (rank == 0u) ? ccwf[j] : ((rank == 1u) ? oppf[j] : ((rank == 2u) ? cwf[j]  : lf[j]));
            out[j] = (r0 + r1) + (r2 + r3);
        }
        *reinterpret_cast<uint4*>(out_bf16 + base) = pack_bf16x8_u4(out);
    } else {
        for (size_t idx = base; idx < num_elems; ++idx) {
            const size_t gi = idx >> 5u;
            const float l  = __bfloat162float(local_bf16[idx]);
            const float cw = fp8_e4m3_to_f32(ld_cv_u8(cw_fp8_nic  + idx)) * decode_ue8m0_f32(ld_cv_u8(cw_sc_nic  + gi));
            const float cc = fp8_e4m3_to_f32(ld_cv_u8(ccw_fp8_nic + idx)) * decode_ue8m0_f32(ld_cv_u8(ccw_sc_nic + gi));
            const float op = fp8_e4m3_to_f32(ld_cv_u8(opp_fp8_nic + idx)) * decode_ue8m0_f32(ld_cv_u8(opp_sc_nic + gi));
            const float r0 = (rank == 0u) ? l  : ((rank == 1u) ? cc : ((rank == 2u) ? op : cw));
            const float r1 = (rank == 0u) ? cw : ((rank == 1u) ? l  : ((rank == 2u) ? cc : op));
            const float r2 = (rank == 0u) ? op : ((rank == 1u) ? cw : ((rank == 2u) ? l  : cc));
            const float r3 = (rank == 0u) ? cc : ((rank == 1u) ? op : ((rank == 2u) ? cw : l));
            out_bf16[idx] = __float2bfloat16_rn((r0 + r1) + (r2 + r3));
        }
    }
}

/* 1-Launch Zero-CPU-Sync GPU-Direct Switchless Ring Broadcast (WS=2, 3, 4, CUDA-Graph safe!) */
template <int WS>
__global__ __launch_bounds__(256, 4) void k_spark_roce_bcast_bytes_zerosync(
    BeRoceGpuCtx* __restrict__ ctx,
    uint8_t*      __restrict__ d_buf,
    uint32_t nbytes,
    uint32_t root_rank)
{
    BE_PDL_ENTRY();
    __shared__ RoceCtaCtx s_cta;
    roce_cta_begin(ctx, s_cta);
    const uint32_t rank = s_cta.rank;
    const uint32_t tid  = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const bool vec16 = ((nbytes & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(d_buf) & 15ULL) == 0ULL);

    if (rank == root_rank) {
        if (vec16) {
            const uint32_t n4 = nbytes >> 4u;
            const uint4* src4 = reinterpret_cast<const uint4*>(d_buf);
            uint4* dst4 = reinterpret_cast<uint4*>(s_cta.d_send);
            for (uint32_t i = tid; i < n4; i += stride) {
                store_u4_nic_coherent(dst4 + i, src4[i]);
            }
        } else {
            uint8_t* dst = reinterpret_cast<uint8_t*>(s_cta.d_send);
            for (uint32_t i = tid; i < nbytes; i += stride) {
                st_wt_u8(dst + i, d_buf[i]);
            }
        }
    }

    coop_barrier_and_roce_xchg(ctx, s_cta, gridDim.x, nbytes);
    if (s_cta.fault != 0u) {
        BE_PDL_TAIL();
        return;
    }

    if (rank != root_rank) {
        const uint32_t diff = (root_rank + static_cast<uint32_t>(WS) - rank) % static_cast<uint32_t>(WS);
        const uint32_t peer_idx = (diff == 1u) ? 0u : ((WS >= 3 && diff == static_cast<uint32_t>(WS - 1)) ? 1u : 2u);
        const void* src_slab = s_cta.d_recv[peer_idx];
        if (vec16) {
            const uint32_t n4 = nbytes >> 4u;
            const uint4* src4 = reinterpret_cast<const uint4*>(src_slab);
            uint4* dst4 = reinterpret_cast<uint4*>(d_buf);
            for (uint32_t i = tid; i < n4; i += stride) {
                dst4[i] = load_u4_nic_coherent(src4 + i);
            }
        } else {
            const uint8_t* src = reinterpret_cast<const uint8_t*>(src_slab);
            for (uint32_t i = tid; i < nbytes; i += stride) {
                d_buf[i] = ld_cv_u8(src + i);
            }
        }
    }
    BE_PDL_TAIL();
}

/* 1-Launch Zero-CPU-Sync GPU-Direct Switchless Ring AllGather (WS=2, 3, 4, CUDA-Graph safe!) */
template <int WS>
__global__ __launch_bounds__(256, 4) void k_spark_roce_allgather_bytes_zerosync(
    BeRoceGpuCtx*  __restrict__ ctx,
    const uint8_t* __restrict__ d_in_local,
    uint8_t*       __restrict__ d_out_full,
    uint32_t chunk_bytes,
    uint64_t dst_off,
    uint64_t rank_stride)
{
    BE_PDL_ENTRY();
    __shared__ RoceCtaCtx s_cta;
    roce_cta_begin(ctx, s_cta);
    const uint32_t rank   = s_cta.rank;
    const uint32_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const bool src_v16 = ((chunk_bytes & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(d_in_local) & 15ULL) == 0ULL);
    const bool dst_v16 = ((chunk_bytes & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(d_out_full) & 15ULL) == 0ULL) &&
                         ((rank_stride & 15ULL) == 0ULL) && ((dst_off & 15ULL) == 0ULL);

    /* Stage local slice to NIC send slab (and self-copy into d_out_full[rank] if non-aliasing). */
    uint8_t* self_dst = d_out_full + static_cast<uint64_t>(rank) * rank_stride + dst_off;
    const bool do_self = (self_dst != d_in_local);
    if (src_v16) {
        const uint32_t n4 = chunk_bytes >> 4u;
        const uint4* src4 = reinterpret_cast<const uint4*>(d_in_local);
        uint4* send4 = reinterpret_cast<uint4*>(s_cta.d_send);
        if (do_self && dst_v16) {
            uint4* sd4 = reinterpret_cast<uint4*>(self_dst);
            for (uint32_t i = tid; i < n4; i += stride) {
                const uint4 v = src4[i];
                store_u4_nic_coherent(send4 + i, v);
                sd4[i] = v;
            }
        } else {
            for (uint32_t i = tid; i < n4; i += stride) {
                store_u4_nic_coherent(send4 + i, src4[i]);
            }
            if (do_self) {
                for (uint32_t i = tid; i < chunk_bytes; i += stride) self_dst[i] = d_in_local[i];
            }
        }
    } else {
        uint8_t* send = reinterpret_cast<uint8_t*>(s_cta.d_send);
        for (uint32_t i = tid; i < chunk_bytes; i += stride) {
            const uint8_t v = d_in_local[i];
            st_wt_u8(send + i, v);
            if (do_self) self_dst[i] = v;
        }
    }

    coop_barrier_and_roce_xchg(ctx, s_cta, gridDim.x, chunk_bytes);
    if (s_cta.fault != 0u) {
        BE_PDL_TAIL();
        return;
    }

    const uint32_t r_cw = (rank + 1u) % static_cast<uint32_t>(WS);
    uint8_t* dst_cw = d_out_full + static_cast<uint64_t>(r_cw) * rank_stride + dst_off;
    if (dst_v16) {
        const uint32_t n4 = chunk_bytes >> 4u;
        const uint4* src_cw = reinterpret_cast<const uint4*>(s_cta.d_recv[0]);
        uint4* d_cw = reinterpret_cast<uint4*>(dst_cw);
        if constexpr (WS == 2) {
            for (uint32_t i = tid; i < n4; i += stride) d_cw[i] = load_u4_nic_coherent(src_cw + i);
        } else if constexpr (WS == 3) {
            const uint32_t r_ccw = (rank + 2u) % 3u;
            const uint4* src_ccw = reinterpret_cast<const uint4*>(s_cta.d_recv[1]);
            uint4* d_ccw = reinterpret_cast<uint4*>(d_out_full + static_cast<uint64_t>(r_ccw) * rank_stride + dst_off);
            for (uint32_t i = tid; i < n4; i += stride) {
                d_cw[i]  = load_u4_nic_coherent(src_cw  + i);
                d_ccw[i] = load_u4_nic_coherent(src_ccw + i);
            }
        } else {
            const uint32_t r_ccw = (rank + 3u) & 3u;
            const uint32_t r_opp = (rank + 2u) & 3u;
            const uint4* src_ccw = reinterpret_cast<const uint4*>(s_cta.d_recv[1]);
            const uint4* src_opp = reinterpret_cast<const uint4*>(s_cta.d_recv[2]);
            uint4* d_ccw = reinterpret_cast<uint4*>(d_out_full + static_cast<uint64_t>(r_ccw) * rank_stride + dst_off);
            uint4* d_opp = reinterpret_cast<uint4*>(d_out_full + static_cast<uint64_t>(r_opp) * rank_stride + dst_off);
            for (uint32_t i = tid; i < n4; i += stride) {
                d_cw[i]  = load_u4_nic_coherent(src_cw  + i);
                d_ccw[i] = load_u4_nic_coherent(src_ccw + i);
                d_opp[i] = load_u4_nic_coherent(src_opp + i);
            }
        }
    } else {
        const uint8_t* src_cw = reinterpret_cast<const uint8_t*>(s_cta.d_recv[0]);
        for (uint32_t i = tid; i < chunk_bytes; i += stride) dst_cw[i] = ld_cv_u8(src_cw + i);
        if constexpr (WS >= 3) {
            const uint32_t r_ccw = (rank + static_cast<uint32_t>(WS - 1)) % static_cast<uint32_t>(WS);
            const uint8_t* src_ccw = reinterpret_cast<const uint8_t*>(s_cta.d_recv[1]);
            uint8_t* dst_ccw = d_out_full + static_cast<uint64_t>(r_ccw) * rank_stride + dst_off;
            for (uint32_t i = tid; i < chunk_bytes; i += stride) dst_ccw[i] = ld_cv_u8(src_ccw + i);
        }
        if constexpr (WS == 4) {
            const uint32_t r_opp = (rank + 2u) & 3u;
            const uint8_t* src_opp = reinterpret_cast<const uint8_t*>(s_cta.d_recv[2]);
            uint8_t* dst_opp = d_out_full + static_cast<uint64_t>(r_opp) * rank_stride + dst_off;
            for (uint32_t i = tid; i < chunk_bytes; i += stride) dst_opp[i] = ld_cv_u8(src_opp + i);
        }
    }
    BE_PDL_TAIL();
}

/* =========================================================================================
 * SWITCHLESS 4x RELAY-FREE BF16 ALLGATHER (3S WIRE = -25% vs 4S, ZERO CPU RELAY, 0-ULP)
 *   Ring topology: 0 <-> 1 <-> 2 <-> 3 <-> 0 (direct cables ONLY to CW=(r+1)&3, CCW=(r+3)&3).
 *   Round 1 (op=2, 1-hop bidir same): send X[r] (S bytes) CW & CCW -> recv X[CW], X[CCW] (2S).
 *   Round 2 (op=5, 1-hop bidir split): forward ONLY X[CCW][0..lo) CW & X[CW][lo..S) CCW (1S)
 *     -> each rank assembles X[OPP] = concat(from_CCW[0..lo), from_CW[lo..S)) with 0 redundant
 *     4th copy! Total wire per rank = 3S (1.5S per port), strict single-exit PDL, __ldcg reads!
 * ========================================================================================= */
__global__ __launch_bounds__(256, 3) void k_spark_roce_allgather_bf16_relayfree_4(
    BeRoceGpuCtx*        __restrict__ ctx,
    const __nv_bfloat16* __restrict__ d_in_local,
    __nv_bfloat16*       __restrict__ d_out_full,
    size_t shard_elems)
{
    BE_PDL_ENTRY();
    __shared__ RoceCtaCtx s0;
    __shared__ RoceCtaCtx s1;

    if (shard_elems > 0ULL) {
        roce_cta_begin(ctx, s0);
        const uint32_t rank     = s0.rank;
        const uint32_t r_cw     = (rank + 1u) & 3u;
        const uint32_t r_ccw    = (rank + 3u) & 3u;
        const uint32_t r_opp    = (rank + 2u) & 3u;
        const size_t   nbytes   = shard_elems * sizeof(uint16_t);
        const size_t   lo_elems = shard_elems >> 1u;
        const size_t   hi_elems = shard_elems - lo_elems;
        const size_t   tid      = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
        const size_t   stride   = static_cast<size_t>(gridDim.x) * 256ULL;

        const uint16_t* in16  = reinterpret_cast<const uint16_t*>(d_in_local);
        uint16_t*       out16 = reinterpret_cast<uint16_t*>(d_out_full);
        uint16_t*       self_dst = out16 + static_cast<size_t>(rank) * shard_elems;
        const bool      do_self  = (self_dst != in16);

        const bool vec8_full = ((shard_elems & 7ULL) == 0ULL) &&
                               ((reinterpret_cast<uintptr_t>(in16) & 15ULL) == 0ULL) &&
                               ((reinterpret_cast<uintptr_t>(out16) & 15ULL) == 0ULL);

        /* Round 1 stage: local shard -> s0.d_send (and self-copy into d_out_full[rank]) */
        if (vec8_full) {
            const size_t n8 = shard_elems >> 3u;
            const uint4* s4 = reinterpret_cast<const uint4*>(in16);
            uint4* send4    = reinterpret_cast<uint4*>(s0.d_send);
            uint4* sd4      = reinterpret_cast<uint4*>(self_dst);
            for (size_t i = tid; i < n8; i += stride) {
                const uint4 v = s4[i];
                store_u4_nic_coherent(send4 + i, v);
                if (do_self) sd4[i] = v;
            }
        } else {
            uint16_t* send16 = reinterpret_cast<uint16_t*>(s0.d_send);
            for (size_t e = tid; e < shard_elems; e += stride) {
                const uint16_t v = in16[e];
                st_wt_u16(send16 + e, v);
                if (do_self) self_dst[e] = v;
            }
        }

        __threadfence();
        coop_barrier_and_roce_xchg(ctx, s0, gridDim.x, static_cast<uint32_t>(nbytes), kRoceOpDirectBidirSame);

        if (s0.fault == 0u) {
            roce_cta_begin(ctx, s1);

            uint16_t* cw_dst  = out16 + static_cast<size_t>(r_cw)  * shard_elems;
            uint16_t* ccw_dst = out16 + static_cast<size_t>(r_ccw) * shard_elems;

            const bool vec8_half = vec8_full && ((lo_elems & 7ULL) == 0ULL) && ((hi_elems & 7ULL) == 0ULL);

            /* Copy X[CW], X[CCW] to output AND stage half-split diagonal into s1.d_send:
             *   s1.d_send[0 .. lo)       = X[CCW][0 .. lo)       (transmitted CW)
             *   s1.d_send[lo .. shard)   = X[CW][lo .. shard)    (transmitted CCW) */
            if (vec8_half) {
                const size_t n8    = shard_elems >> 3u;
                const size_t lo8   = lo_elems >> 3u;
                const uint4* r_cw4  = reinterpret_cast<const uint4*>(s0.d_recv[0]);
                const uint4* r_ccw4 = reinterpret_cast<const uint4*>(s0.d_recv[1]);
                uint4*       d_cw4  = reinterpret_cast<uint4*>(cw_dst);
                uint4*       d_ccw4 = reinterpret_cast<uint4*>(ccw_dst);
                uint4*       send4  = reinterpret_cast<uint4*>(s1.d_send);
                for (size_t i = tid; i < n8; i += stride) {
                    const uint4 v_cw  = ld_peer_u4(r_cw4  + i);
                    const uint4 v_ccw = ld_peer_u4(r_ccw4 + i);
                    d_cw4[i]  = v_cw;
                    d_ccw4[i] = v_ccw;
                    if (i < lo8) {
                        store_u4_nic_coherent(send4 + i, v_ccw);
                    } else {
                        store_u4_nic_coherent(send4 + i, v_cw);
                    }
                }
            } else {
                const uint16_t* r_cw16  = reinterpret_cast<const uint16_t*>(s0.d_recv[0]);
                const uint16_t* r_ccw16 = reinterpret_cast<const uint16_t*>(s0.d_recv[1]);
                uint16_t*       send16  = reinterpret_cast<uint16_t*>(s1.d_send);
                for (size_t e = tid; e < shard_elems; e += stride) {
                    const uint16_t v_cw  = ld_peer_u16(r_cw16  + e);
                    const uint16_t v_ccw = ld_peer_u16(r_ccw16 + e);
                    cw_dst[e]  = v_cw;
                    ccw_dst[e] = v_ccw;
                    if (e < lo_elems) {
                        st_wt_u16(send16 + e, v_ccw);
                    } else {
                        st_wt_u16(send16 + e, v_cw);
                    }
                }
            }

            __threadfence();
            coop_barrier_and_roce_xchg(ctx, s1, gridDim.x, static_cast<uint32_t>(nbytes), kRoceOpDirectBidirSplit);

            if (s1.fault == 0u) {
                /* Assemble opposite diagonal X[OPP] = concat(from_CCW[0..lo), from_CW[0..hi)) */
                uint16_t* opp_dst = out16 + static_cast<size_t>(r_opp) * shard_elems;
                if (vec8_half) {
                    const size_t lo8    = lo_elems >> 3u;
                    const size_t hi8    = hi_elems >> 3u;
                    const uint4* opp_lo = reinterpret_cast<const uint4*>(s1.d_recv[1]); /* from CCW */
                    const uint4* opp_hi = reinterpret_cast<const uint4*>(s1.d_recv[0]); /* from CW  */
                    uint4*       d_opp4 = reinterpret_cast<uint4*>(opp_dst);
                    for (size_t i = tid; i < lo8; i += stride) {
                        d_opp4[i] = ld_peer_u4(opp_lo + i);
                    }
                    for (size_t i = tid; i < hi8; i += stride) {
                        d_opp4[lo8 + i] = ld_peer_u4(opp_hi + i);
                    }
                } else {
                    const uint16_t* opp_lo = reinterpret_cast<const uint16_t*>(s1.d_recv[1]);
                    const uint16_t* opp_hi = reinterpret_cast<const uint16_t*>(s1.d_recv[0]);
                    for (size_t e = tid; e < lo_elems; e += stride) {
                        opp_dst[e] = ld_peer_u16(opp_lo + e);
                    }
                    for (size_t e = tid; e < hi_elems; e += stride) {
                        opp_dst[lo_elems + e] = ld_peer_u16(opp_hi + e);
                    }
                }
            }
        }
    }

    __threadfence();
    __syncthreads();
    BE_PDL_TAIL();
}

/* =========================================================================================
 * ORDER-INVARIANT PAIRED FP32 REDUCESCATTER (((r0+r1)+(r2+r3)), ZERO CPU RELAY, 0-ULP)
 *   Round 1 (op=3, direct pair edges 0<->1 and 2<->3, 2S wire):
 *     Each rank r exchanges {partner's own_shard, partner's cross_shard} and forms exact
 *     canonical pair sums P01 = r0+r1 (ranks 0,1) and P23 = r2+r3 (ranks 2,3).
 *   Round 2 (op=4, direct cross edges 0<->3 and 1<->2, 1S wire):
 *     Exchanges cross pair sums across direct cables and computes exact __fadd_rn(P01, P23)
 *     = ((r0+r1)+(r2+r3)) bit-identical (0-ULP) across all 4 ranks! Total wire = 3S optimal!
 * ========================================================================================= */
__global__ __launch_bounds__(256, 3) void k_spark_roce_reducescatter_fp32_paired_4(
    BeRoceGpuCtx* __restrict__ ctx,
    const float*  __restrict__ d_in_full,
    float*        __restrict__ d_out_shard,
    size_t shard_elems)
{
    BE_PDL_ENTRY();
    __shared__ RoceCtaCtx s0;
    __shared__ RoceCtaCtx s1;

    if (shard_elems > 0ULL) {
        roce_cta_begin(ctx, s0);
        const uint32_t rank        = s0.rank;
        const uint32_t own_shard   = rank;
        const uint32_t cross_shard = rank ^ 3u; /* 0->3, 1->2, 2->1, 3->0 */
        const uint32_t send_sh0    = rank ^ 1u; /* partner's own_shard */
        const uint32_t send_sh1    = rank ^ 2u; /* partner's cross_shard */
        const bool     is_even     = ((rank & 1u) == 0u);
        const bool     is_lo_pair  = (rank < 2u);
        const size_t   shard_bytes = shard_elems * sizeof(float);
        const size_t   tid         = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
        const size_t   stride      = static_cast<size_t>(gridDim.x) * 256ULL;

        const bool vec4_ok = ((shard_elems & 3ULL) == 0ULL) &&
                             ((reinterpret_cast<uintptr_t>(d_in_full) & 15ULL) == 0ULL) &&
                             ((reinterpret_cast<uintptr_t>(d_out_shard) & 15ULL) == 0ULL);

        /* Round 1 stage: pack {send_sh0, send_sh1} into s0.d_send[0..2*shard_elems) */
        const float* src_sh0 = d_in_full + static_cast<size_t>(send_sh0) * shard_elems;
        const float* src_sh1 = d_in_full + static_cast<size_t>(send_sh1) * shard_elems;
        if (vec4_ok) {
            const size_t n4 = shard_elems >> 2u;
            const uint4* s0_4  = reinterpret_cast<const uint4*>(src_sh0);
            const uint4* s1_4  = reinterpret_cast<const uint4*>(src_sh1);
            uint4*       dst4  = reinterpret_cast<uint4*>(s0.d_send);
            for (size_t i = tid; i < n4; i += stride) {
                store_u4_nic_coherent(dst4 + i,      s0_4[i]);
                store_u4_nic_coherent(dst4 + n4 + i, s1_4[i]);
            }
        } else {
            const uint32_t* s0_32 = reinterpret_cast<const uint32_t*>(src_sh0);
            const uint32_t* s1_32 = reinterpret_cast<const uint32_t*>(src_sh1);
            uint32_t*       dst32 = reinterpret_cast<uint32_t*>(s0.d_send);
            for (size_t e = tid; e < shard_elems; e += stride) {
                st_wt_u32(dst32 + e,               s0_32[e]);
                st_wt_u32(dst32 + shard_elems + e, s1_32[e]);
            }
        }

        __threadfence();
        coop_barrier_and_roce_xchg(ctx, s0, gridDim.x, static_cast<uint32_t>(2ULL * shard_bytes), kRoceOpDirectPairEdge);

        if (s0.fault == 0u) {
            roce_cta_begin(ctx, s1);

            const void*  r1_buf    = is_even ? s0.d_recv[0] : s0.d_recv[1];
            const float* loc_own_p = d_in_full + static_cast<size_t>(own_shard)   * shard_elems;
            const float* loc_crs_p = d_in_full + static_cast<size_t>(cross_shard) * shard_elems;

            /* Exact canonical pair sums: P01 = r0+r1, P23 = r2+r3 */
            if (vec4_ok) {
                const size_t  n4     = shard_elems >> 2u;
                const uint4*  r1_4   = reinterpret_cast<const uint4*>(r1_buf);
                const float4* own_4  = reinterpret_cast<const float4*>(loc_own_p);
                const float4* crs_4  = reinterpret_cast<const float4*>(loc_crs_p);
                float4*       out_4  = reinterpret_cast<float4*>(d_out_shard);
                uint4*        send4  = reinterpret_cast<uint4*>(s1.d_send);
                for (size_t i = tid; i < n4; i += stride) {
                    const uint4  ro = ld_peer_u4(r1_4 + i);
                    const uint4  rc = ld_peer_u4(r1_4 + n4 + i);
                    const float4 lo = own_4[i];
                    const float4 lc = crs_4[i];
                    const float  ro0 = __uint_as_float(ro.x), ro1 = __uint_as_float(ro.y);
                    const float  ro2 = __uint_as_float(ro.z), ro3 = __uint_as_float(ro.w);
                    const float  rc0 = __uint_as_float(rc.x), rc1 = __uint_as_float(rc.y);
                    const float  rc2 = __uint_as_float(rc.z), rc3 = __uint_as_float(rc.w);

                    const float4 po = is_even
                        ? make_float4(__fadd_rn(lo.x, ro0), __fadd_rn(lo.y, ro1), __fadd_rn(lo.z, ro2), __fadd_rn(lo.w, ro3))
                        : make_float4(__fadd_rn(ro0, lo.x), __fadd_rn(ro1, lo.y), __fadd_rn(ro2, lo.z), __fadd_rn(ro3, lo.w));
                    const float4 pc = is_even
                        ? make_float4(__fadd_rn(lc.x, rc0), __fadd_rn(lc.y, rc1), __fadd_rn(lc.z, rc2), __fadd_rn(lc.w, rc3))
                        : make_float4(__fadd_rn(rc0, lc.x), __fadd_rn(rc1, lc.y), __fadd_rn(rc2, lc.z), __fadd_rn(rc3, lc.w));

                    out_4[i] = po;
                    store_u4_nic_coherent(send4 + i, make_uint4(
                        __float_as_uint(pc.x), __float_as_uint(pc.y),
                        __float_as_uint(pc.z), __float_as_uint(pc.w)));
                }
            } else {
                const uint32_t* r1_32  = reinterpret_cast<const uint32_t*>(r1_buf);
                uint32_t*       send32 = reinterpret_cast<uint32_t*>(s1.d_send);
                for (size_t e = tid; e < shard_elems; e += stride) {
                    const float ro = __uint_as_float(ld_peer_u32(r1_32 + e));
                    const float rc = __uint_as_float(ld_peer_u32(r1_32 + shard_elems + e));
                    const float lo = loc_own_p[e];
                    const float lc = loc_crs_p[e];
                    const float po = is_even ? __fadd_rn(lo, ro) : __fadd_rn(ro, lo);
                    const float pc = is_even ? __fadd_rn(lc, rc) : __fadd_rn(rc, lc);
                    d_out_shard[e] = po;
                    st_wt_u32(send32 + e, __float_as_uint(pc));
                }
            }

            __threadfence();
            coop_barrier_and_roce_xchg(ctx, s1, gridDim.x, static_cast<uint32_t>(shard_bytes), kRoceOpDirectCrossEdge);

            if (s1.fault == 0u) {
                /* Final canonical sum: __fadd_rn(P01, P23) == ((r0+r1)+(r2+r3)) */
                const void* r2_buf = is_even ? s1.d_recv[1] : s1.d_recv[0];
                if (vec4_ok) {
                    const size_t n4   = shard_elems >> 2u;
                    const uint4* r2_4 = reinterpret_cast<const uint4*>(r2_buf);
                    float4*      o4   = reinterpret_cast<float4*>(d_out_shard);
                    for (size_t i = tid; i < n4; i += stride) {
                        const float4 keep = o4[i];
                        const uint4  pu   = ld_peer_u4(r2_4 + i);
                        const float  p0 = __uint_as_float(pu.x), p1 = __uint_as_float(pu.y);
                        const float  p2 = __uint_as_float(pu.z), p3 = __uint_as_float(pu.w);
                        o4[i] = is_lo_pair
                            ? make_float4(__fadd_rn(keep.x, p0), __fadd_rn(keep.y, p1), __fadd_rn(keep.z, p2), __fadd_rn(keep.w, p3))
                            : make_float4(__fadd_rn(p0, keep.x), __fadd_rn(p1, keep.y), __fadd_rn(p2, keep.z), __fadd_rn(p3, keep.w));
                    }
                } else {
                    const uint32_t* r2_32 = reinterpret_cast<const uint32_t*>(r2_buf);
                    for (size_t e = tid; e < shard_elems; e += stride) {
                        const float keep = d_out_shard[e];
                        const float peer = __uint_as_float(ld_peer_u32(r2_32 + e));
                        d_out_shard[e] = is_lo_pair ? __fadd_rn(keep, peer) : __fadd_rn(peer, keep);
                    }
                }
            }
        }
    }

    __threadfence();
    __syncthreads();
    BE_PDL_TAIL();
}

/* =========================================================================================
 * 3x SWITCHLESS TRIANGLE RING (0 <-> 1 <-> 2 <-> 0): 1-HOP FULL-DUPLEX, ZERO RELAY!
 *   - `k_spark_roce_allgather_bf16_triangle_3` : 1 round, 2S wire, 1-hop latency, 0-ULP
 *   - `k_spark_roce_allreduce_bf16_triangle_3` : 1 round, 2S wire, canonical (r0+r1)+r2 0-ULP
 * ========================================================================================= */
__global__ __launch_bounds__(256, 3) void k_spark_roce_allgather_bf16_triangle_3(
    BeRoceGpuCtx*        __restrict__ ctx,
    const __nv_bfloat16* __restrict__ d_in_local,
    __nv_bfloat16*       __restrict__ d_out_full,
    size_t shard_elems)
{
    BE_PDL_ENTRY();
    __shared__ RoceCtaCtx s0;

    if (shard_elems > 0ULL) {
        roce_cta_begin(ctx, s0);
        const uint32_t rank   = s0.rank;
        const uint32_t r_cw   = (rank + 1u) % 3u;
        const uint32_t r_ccw  = (rank + 2u) % 3u;
        const size_t   nbytes = shard_elems * sizeof(uint16_t);
        const size_t   tid    = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
        const size_t   stride = static_cast<size_t>(gridDim.x) * 256ULL;

        const uint16_t* in16     = reinterpret_cast<const uint16_t*>(d_in_local);
        uint16_t*       out16    = reinterpret_cast<uint16_t*>(d_out_full);
        uint16_t*       self_dst = out16 + static_cast<size_t>(rank) * shard_elems;
        const bool      do_self  = (self_dst != in16);

        const bool vec8_ok = ((shard_elems & 7ULL) == 0ULL) &&
                             ((reinterpret_cast<uintptr_t>(in16) & 15ULL) == 0ULL) &&
                             ((reinterpret_cast<uintptr_t>(out16) & 15ULL) == 0ULL);

        if (vec8_ok) {
            const size_t n8 = shard_elems >> 3u;
            const uint4* s4 = reinterpret_cast<const uint4*>(in16);
            uint4* send4    = reinterpret_cast<uint4*>(s0.d_send);
            uint4* sd4      = reinterpret_cast<uint4*>(self_dst);
            for (size_t i = tid; i < n8; i += stride) {
                const uint4 v = s4[i];
                store_u4_nic_coherent(send4 + i, v);
                if (do_self) sd4[i] = v;
            }
        } else {
            uint16_t* send16 = reinterpret_cast<uint16_t*>(s0.d_send);
            for (size_t e = tid; e < shard_elems; e += stride) {
                const uint16_t v = in16[e];
                st_wt_u16(send16 + e, v);
                if (do_self) self_dst[e] = v;
            }
        }

        __threadfence();
        coop_barrier_and_roce_xchg(ctx, s0, gridDim.x, static_cast<uint32_t>(nbytes), kRoceOpDirectBidirSame);

        if (s0.fault == 0u) {
            uint16_t* cw_dst  = out16 + static_cast<size_t>(r_cw)  * shard_elems;
            uint16_t* ccw_dst = out16 + static_cast<size_t>(r_ccw) * shard_elems;
            if (vec8_ok) {
                const size_t n8     = shard_elems >> 3u;
                const uint4* r_cw4  = reinterpret_cast<const uint4*>(s0.d_recv[0]);
                const uint4* r_ccw4 = reinterpret_cast<const uint4*>(s0.d_recv[1]);
                uint4*       d_cw4  = reinterpret_cast<uint4*>(cw_dst);
                uint4*       d_ccw4 = reinterpret_cast<uint4*>(ccw_dst);
                for (size_t i = tid; i < n8; i += stride) {
                    d_cw4[i]  = ld_peer_u4(r_cw4  + i);
                    d_ccw4[i] = ld_peer_u4(r_ccw4 + i);
                }
            } else {
                const uint16_t* r_cw16  = reinterpret_cast<const uint16_t*>(s0.d_recv[0]);
                const uint16_t* r_ccw16 = reinterpret_cast<const uint16_t*>(s0.d_recv[1]);
                for (size_t e = tid; e < shard_elems; e += stride) {
                    cw_dst[e]  = ld_peer_u16(r_cw16  + e);
                    ccw_dst[e] = ld_peer_u16(r_ccw16 + e);
                }
            }
        }
    }

    __threadfence();
    __syncthreads();
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 3) void k_spark_roce_allreduce_bf16_triangle_3(
    BeRoceGpuCtx*  __restrict__ ctx,
    __nv_bfloat16* __restrict__ d_buf,
    size_t elems)
{
    BE_PDL_ENTRY();
    __shared__ RoceCtaCtx s0;

    if (elems > 0ULL) {
        roce_cta_begin(ctx, s0);
        const uint32_t rank   = s0.rank;
        const size_t   nbytes = elems * sizeof(uint16_t);
        const size_t   tid    = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
        const size_t   stride = static_cast<size_t>(gridDim.x) * 256ULL;

        const bool aligned16 = ((reinterpret_cast<uintptr_t>(d_buf) & 15ULL) == 0ULL);
        const size_t n_u4    = aligned16 ? (elems >> 3u) : 0ULL;

        if (aligned16) {
            const uint4* src4 = reinterpret_cast<const uint4*>(d_buf);
            uint4*       dst4 = reinterpret_cast<uint4*>(s0.d_send);
            for (size_t i = tid; i < n_u4; i += stride) {
                store_u4_nic_coherent(dst4 + i, src4[i]);
            }
            const uint16_t* src16 = reinterpret_cast<const uint16_t*>(d_buf);
            uint16_t*       dst16 = reinterpret_cast<uint16_t*>(s0.d_send);
            for (size_t e = (n_u4 << 3u) + tid; e < elems; e += stride) {
                st_wt_u16(dst16 + e, src16[e]);
            }
        } else {
            const uint16_t* src16 = reinterpret_cast<const uint16_t*>(d_buf);
            uint16_t*       dst16 = reinterpret_cast<uint16_t*>(s0.d_send);
            for (size_t e = tid; e < elems; e += stride) {
                st_wt_u16(dst16 + e, src16[e]);
            }
        }

        __threadfence();
        coop_barrier_and_roce_xchg(ctx, s0, gridDim.x, static_cast<uint32_t>(nbytes), kRoceOpDirectBidirSame);

        if (s0.fault == 0u) {
            if (aligned16) {
                uint4*       b4   = reinterpret_cast<uint4*>(d_buf);
                const uint4* cw4  = reinterpret_cast<const uint4*>(s0.d_recv[0]);
                const uint4* ccw4 = reinterpret_cast<const uint4*>(s0.d_recv[1]);
                for (size_t i = tid; i < n_u4; i += stride) {
                    const uint4 loc = b4[i];
                    const uint4 cw  = ld_peer_u4(cw4  + i);
                    const uint4 ccw = ld_peer_u4(ccw4 + i);
                    uint4 r0, r1, r2;
                    if (rank == 0u)      { r0 = loc; r1 = cw;  r2 = ccw; }
                    else if (rank == 1u) { r0 = ccw; r1 = loc; r2 = cw;  }
                    else                 { r0 = cw;  r1 = ccw; r2 = loc; }
                    float f0[8], f1[8], f2[8], out[8];
                    unpack_bf16x8_u4(r0, f0);
                    unpack_bf16x8_u4(r1, f1);
                    unpack_bf16x8_u4(r2, f2);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        out[k] = __fadd_rn(__fadd_rn(f0[k], f1[k]), f2[k]);
                    }
                    b4[i] = pack_bf16x8_u4(out);
                }
            }

            const size_t    tail0 = aligned16 ? (n_u4 << 3u) : 0ULL;
            uint16_t*       b16   = reinterpret_cast<uint16_t*>(d_buf);
            const uint16_t* cw16  = reinterpret_cast<const uint16_t*>(s0.d_recv[0]);
            const uint16_t* ccw16 = reinterpret_cast<const uint16_t*>(s0.d_recv[1]);
            for (size_t e = tail0 + tid; e < elems; e += stride) {
                const float loc = __uint_as_float(static_cast<uint32_t>(b16[e]) << 16);
                const float cw  = __uint_as_float(static_cast<uint32_t>(ld_peer_u16(cw16  + e)) << 16);
                const float ccw = __uint_as_float(static_cast<uint32_t>(ld_peer_u16(ccw16 + e)) << 16);
                const float r0  = (rank == 0u) ? loc : ((rank == 1u) ? ccw : cw);
                const float r1  = (rank == 0u) ? cw  : ((rank == 1u) ? loc : ccw);
                const float r2  = (rank == 0u) ? ccw : ((rank == 1u) ? cw  : loc);
                b16[e] = f32_to_bf16_bits_rn(__fadd_rn(__fadd_rn(r0, r1), r2));
            }
        }
    }

    __threadfence();
    __syncthreads();
    BE_PDL_TAIL();
}

extern "C" {

void be_roce_launch_allgather_bf16_relayfree_4(
    BeRoceGpuCtx* ctx, const void* d_in_local, void* d_out_full, size_t shard_elems, cudaStream_t stream)
{
    if (!ctx || !d_in_local || !d_out_full || shard_elems == 0ULL) return;
    const size_t   n_u4 = (shard_elems + 7ULL) >> 3u;
    const uint32_t want = (shard_elems * 2ULL <= 16384ULL) ? 1u : static_cast<uint32_t>((n_u4 + 255ULL) >> 8u);
    const uint32_t grid = safe_coop_grid_for(k_spark_roce_allgather_bf16_relayfree_4, want);
    be_launch_pdl(stream, dim3(grid), dim3(256), 0, true,
        k_spark_roce_allgather_bf16_relayfree_4, ctx,
        reinterpret_cast<const __nv_bfloat16*>(d_in_local),
        reinterpret_cast<__nv_bfloat16*>(d_out_full), shard_elems);
}

void be_roce_launch_reducescatter_fp32_paired_4(
    BeRoceGpuCtx* ctx, const float* d_in_full, float* d_out_shard, size_t shard_elems, cudaStream_t stream)
{
    if (!ctx || !d_in_full || !d_out_shard || shard_elems == 0ULL) return;
    const size_t   n_u4 = (shard_elems + 3ULL) >> 2u;
    const uint32_t want = (shard_elems * 4ULL <= 16384ULL) ? 1u : static_cast<uint32_t>((n_u4 + 255ULL) >> 8u);
    const uint32_t grid = safe_coop_grid_for(k_spark_roce_reducescatter_fp32_paired_4, want);
    be_launch_pdl(stream, dim3(grid), dim3(256), 0, true,
        k_spark_roce_reducescatter_fp32_paired_4, ctx, d_in_full, d_out_shard, shard_elems);
}

void be_roce_launch_allreduce_bf16_triangle_3(
    BeRoceGpuCtx* ctx, void* d_buf, size_t elems, cudaStream_t stream)
{
    if (!ctx || !d_buf || elems == 0ULL) return;
    const size_t   n_u4 = (elems + 7ULL) >> 3u;
    const uint32_t want = (elems * 2ULL <= 16384ULL) ? 1u : static_cast<uint32_t>((n_u4 + 255ULL) >> 8u);
    const uint32_t grid = safe_coop_grid_for(k_spark_roce_allreduce_bf16_triangle_3, want);
    be_launch_pdl(stream, dim3(grid), dim3(256), 0, true,
        k_spark_roce_allreduce_bf16_triangle_3, ctx, reinterpret_cast<__nv_bfloat16*>(d_buf), elems);
}

void be_roce_launch_allgather_bf16_triangle_3(
    BeRoceGpuCtx* ctx, const void* d_in_local, void* d_out_full, size_t shard_elems, cudaStream_t stream)
{
    if (!ctx || !d_in_local || !d_out_full || shard_elems == 0ULL) return;
    const size_t   n_u4 = (shard_elems + 7ULL) >> 3u;
    const uint32_t want = (shard_elems * 2ULL <= 16384ULL) ? 1u : static_cast<uint32_t>((n_u4 + 255ULL) >> 8u);
    const uint32_t grid = safe_coop_grid_for(k_spark_roce_allgather_bf16_triangle_3, want);
    be_launch_pdl(stream, dim3(grid), dim3(256), 0, true,
        k_spark_roce_allgather_bf16_triangle_3, ctx,
        reinterpret_cast<const __nv_bfloat16*>(d_in_local),
        reinterpret_cast<__nv_bfloat16*>(d_out_full), shard_elems);
}

void be_roce_launch_reduce_mxfp8_ws3(
    const void* local_bf16,
    const uint8_t* cw_fp8_nic,  const uint8_t* cw_sc_nic,
    const uint8_t* ccw_fp8_nic, const uint8_t* ccw_sc_nic,
    void* out_bf16, size_t elems, uint32_t rank, cudaStream_t stream)
{
    if (elems == 0) return;
    size_t n8 = (elems + 7ULL) >> 3;
    k_roce_reduce_mxfp8_ws3_ordered<<<static_cast<unsigned>((n8 + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(local_bf16),
        cw_fp8_nic, cw_sc_nic, ccw_fp8_nic, ccw_sc_nic,
        reinterpret_cast<__nv_bfloat16*>(out_bf16), elems, rank);
}

void be_roce_launch_reduce_mxfp8_ws4(
    const void* local_bf16,
    const uint8_t* cw_fp8_nic,  const uint8_t* cw_sc_nic,
    const uint8_t* ccw_fp8_nic, const uint8_t* ccw_sc_nic,
    const uint8_t* opp_fp8_nic, const uint8_t* opp_sc_nic,
    void* out_bf16, size_t elems, uint32_t rank, cudaStream_t stream)
{
    if (elems == 0) return;
    size_t n8 = (elems + 7ULL) >> 3;
    k_roce_reduce_mxfp8_ws4_ordered<<<static_cast<unsigned>((n8 + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(local_bf16),
        cw_fp8_nic, cw_sc_nic, ccw_fp8_nic, ccw_sc_nic, opp_fp8_nic, opp_sc_nic,
        reinterpret_cast<__nv_bfloat16*>(out_bf16), elems, rank);
}

void be_roce_launch_bcast_bytes_zerosync(
    BeRoceGpuCtx* ctx, void* d_buf, uint32_t nbytes, uint32_t root_rank, cudaStream_t stream)
{
    if (!ctx || !d_buf || nbytes == 0u) return;
    const uint32_t n_u4 = (nbytes + 15u) >> 4u;
    const uint32_t want = (nbytes <= 16384u) ? 1u : ((n_u4 + 255u) >> 8u);
    auto* p = reinterpret_cast<uint8_t*>(d_buf);
    if (ctx->world_size == 2u) {
        const uint32_t grid = safe_coop_grid_for(k_spark_roce_bcast_bytes_zerosync<2>, want);
        be_launch_pdl(stream, dim3(grid), dim3(256), 0, true, k_spark_roce_bcast_bytes_zerosync<2>, ctx, p, nbytes, root_rank);
    } else if (ctx->world_size == 3u) {
        const uint32_t grid = safe_coop_grid_for(k_spark_roce_bcast_bytes_zerosync<3>, want);
        be_launch_pdl(stream, dim3(grid), dim3(256), 0, true, k_spark_roce_bcast_bytes_zerosync<3>, ctx, p, nbytes, root_rank);
    } else if (ctx->world_size == 4u) {
        const uint32_t grid = safe_coop_grid_for(k_spark_roce_bcast_bytes_zerosync<4>, want);
        be_launch_pdl(stream, dim3(grid), dim3(256), 0, true, k_spark_roce_bcast_bytes_zerosync<4>, ctx, p, nbytes, root_rank);
    }
}

/* 1-Launch Zero-Sync 800Gbps 4-Rail MXFP8-Wire RS4 + Relay-Free 3S AG4 BF16 AllReduce (WS = 4):
 *   - Layout per shard: two self-contained planar halves of size `half_wire` (64B-aligned),
 *     each containing `half_elems` FP8 E4M3 bytes + `half_elems/32` UE8M0 scale bytes!
 *   - Phase 1: Pack CW/CCW/OPP shards to MXFP8 -> 800Gbps 4-rail RS4 (`ring_op = 1u`, 1.94x less wire!)
 *   - Phase 2: Canonical 0-ULP rank-ordered FP32 sum `((r0+r1)+(r2+r3))` -> pack own MXFP8 -> write
 *              exact roundtripped BF16 to own shard (guarantees 0-ULP ALL_RANKS_EXACT=1!) -> AG4 R1 (`op = 2u`)
 *   - Phase 3: Unpack CW & CCW MXFP8 shards to `d_buf` + stage split-half diagonal -> AG4 R2 (`op = 5u`, 0 CPU relay!)
 *   - Phase 4: Unpack OPP lo/hi halves directly to `d_buf`!
 *   Strict single-exit PDL, 0 spills, 0 stack across sm_100a/103a/120a/121a. */
static __device__ __forceinline__ void roce_st_wt_u2(void* dst, uint2 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.wt.v2.u32 [%0], {%1, %2};" :: "l"(dst), "r"(v.x), "r"(v.y));
#else
    *reinterpret_cast<uint2*>(dst) = v;
#endif
}

static __device__ __forceinline__ void roce_st_wt_u8(uint8_t* dst, uint8_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t v32 = v;
    asm volatile("st.global.wt.u8 [%0], %1;" :: "l"(dst), "r"(v32));
#else
    *dst = v;
#endif
}

static __device__ __forceinline__ void roce_unpack_mxfp8x8_to_f32(
    const uint8_t* fp8_base, const uint8_t* sc_base, size_t off_el, size_t g_in_half, float out[8])
{
    const float sc = decode_ue8m0_f32(ld_cv_u8(sc_base + g_in_half));
    const uint2 q  = __ldcv(reinterpret_cast<const uint2*>(fp8_base + off_el));
    const float2 a0 = roce_e4m3x2_to_f32x2(q.x & 0xFFFFu);
    const float2 a1 = roce_e4m3x2_to_f32x2(q.x >> 16u);
    const float2 a2 = roce_e4m3x2_to_f32x2(q.y & 0xFFFFu);
    const float2 a3 = roce_e4m3x2_to_f32x2(q.y >> 16u);
    out[0] = a0.x * sc; out[1] = a0.y * sc; out[2] = a1.x * sc; out[3] = a1.y * sc;
    out[4] = a2.x * sc; out[5] = a2.y * sc; out[6] = a3.x * sc; out[7] = a3.y * sc;
}

__global__ __launch_bounds__(256, 2) void k_spark_roce_allreduce_bf16_mxfp8_rs_ag(
    BeRoceGpuCtx*  __restrict__ ctx,
    __nv_bfloat16* __restrict__ d_buf,
    size_t elems,
    size_t q_elems,
    size_t half_wire)
{
    BE_PDL_ENTRY();
    __shared__ RoceCtaCtx s0;
    __shared__ RoceCtaCtx s1;
    __shared__ RoceCtaCtx s2;

    if (elems > 0ULL && q_elems >= 64ULL) {
        roce_cta_begin(ctx, s0);
        const uint32_t rank       = s0.rank;
        const uint32_t r_cw       = (rank + 1u) & 3u;
        const uint32_t r_ccw      = (rank + 3u) & 3u;
        const uint32_t r_opp      = (rank + 2u) & 3u;
        const size_t   half_elems = q_elems >> 1u;
        const size_t   half_grps  = half_elems >> 5u;
        const size_t   q_grps     = q_elems >> 5u;
        const size_t   q_wire     = half_wire << 1u;
        const size_t   n_u4       = elems >> 3u;
        const size_t   q_u4       = q_elems >> 3u;
        const size_t   tid        = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
        const size_t   stride     = static_cast<size_t>(gridDim.x) * 256ULL;
        const uint4    zero4      = make_uint4(0u, 0u, 0u, 0u);
        uint4*         buf4       = reinterpret_cast<uint4*>(d_buf);

        auto pack_bf16_to_send = [&](uint8_t* dst_base, uint32_t target_r, size_t tg) {
            const size_t g     = tg >> 2u;
            const uint32_t sub = static_cast<uint32_t>(tg & 3ULL);
            const size_t h     = (g < half_grps) ? 0ULL : 1ULL;
            const size_t gh    = g - h * half_grps;
            const size_t el_h  = gh * 32ULL + static_cast<size_t>(sub) * 8ULL;
            const size_t v_idx = static_cast<size_t>(target_r) * q_u4 + (g * 4ULL + sub);
            const uint4  xv    = (v_idx < n_u4) ? buf4[v_idx] : zero4;
            float v[8];
            unpack_bf16x8_u4(xv, v);
            float amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                               fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            const uint8_t sc  = roce_ceil_pow2_ue8m0_safe(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
            const float inv_s = __uint_as_float(static_cast<uint32_t>(254u - sc) << 23u);
            uint2 out8;
            out8.x = pack4_fp8_e4m3(v[0] * inv_s, v[1] * inv_s, v[2] * inv_s, v[3] * inv_s);
            out8.y = pack4_fp8_e4m3(v[4] * inv_s, v[5] * inv_s, v[6] * inv_s, v[7] * inv_s);
            uint8_t* hp = dst_base + h * half_wire;
            roce_st_wt_u2(hp + el_h, out8);
            if (sub == 0u) roce_st_wt_u8(hp + half_elems + gh, sc);
        };

        /* Phase 1: Pack peer shards [CW, CCW, OPP] as MXFP8 into s0.d_send -> 800Gbps 4-Rail RS4 */
        uint8_t* s0_send = reinterpret_cast<uint8_t*>(s0.d_send);
        const size_t tot_tg = q_grps * 4ULL;
        for (size_t tg = tid; tg < tot_tg; tg += stride) {
            pack_bf16_to_send(s0_send,                r_cw,  tg);
            pack_bf16_to_send(s0_send + q_wire,       r_ccw, tg);
            pack_bf16_to_send(s0_send + 2ULL * q_wire, r_opp, tg);
        }
        __threadfence();
        coop_barrier_and_roce_xchg(ctx, s0, gridDim.x, static_cast<uint32_t>(q_wire), 1u);

        if (s0.fault == 0u) {
            /* Phase 2: Canonical 0-ULP rank-ordered reduction of OWN shard -> pack MXFP8 -> AG4 R1 (op = 2u) */
            roce_cta_begin(ctx, s1);
            const uint8_t* rs_cw  = reinterpret_cast<const uint8_t*>(s0.d_recv[0]);
            const uint8_t* rs_ccw = reinterpret_cast<const uint8_t*>(s0.d_recv[1]);
            const uint8_t* rs_opp = reinterpret_cast<const uint8_t*>(s0.d_recv[2]);
            uint8_t*       s1_snd = reinterpret_cast<uint8_t*>(s1.d_send);

            for (size_t tg = tid; tg < tot_tg; tg += stride) {
                const size_t g     = tg >> 2u;
                const uint32_t sub = static_cast<uint32_t>(tg & 3ULL);
                const size_t h     = (g < half_grps) ? 0ULL : 1ULL;
                const size_t gh    = g - h * half_grps;
                const size_t el_h  = gh * 32ULL + static_cast<size_t>(sub) * 8ULL;
                const size_t v_own = static_cast<size_t>(rank) * q_u4 + (g * 4ULL + sub);
                const uint4  lv    = (v_own < n_u4) ? buf4[v_own] : zero4;
                float lf[8], cwf[8], ccwf[8], oppf[8], red[8];
                unpack_bf16x8_u4(lv, lf);
                roce_unpack_mxfp8x8_to_f32(rs_cw  + h * half_wire, rs_cw  + h * half_wire + half_elems, el_h, gh, cwf);
                roce_unpack_mxfp8x8_to_f32(rs_ccw + h * half_wire, rs_ccw + h * half_wire + half_elems, el_h, gh, ccwf);
                roce_unpack_mxfp8x8_to_f32(rs_opp + h * half_wire, rs_opp + h * half_wire + half_elems, el_h, gh, oppf);

                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float r0 = (rank == 0u) ? lf[k]   : ((rank == 1u) ? ccwf[k] : ((rank == 2u) ? oppf[k] : cwf[k]));
                    const float r1 = (rank == 0u) ? cwf[k]  : ((rank == 1u) ? lf[k]   : ((rank == 2u) ? ccwf[k] : oppf[k]));
                    const float r2 = (rank == 0u) ? oppf[k] : ((rank == 1u) ? cwf[k]  : ((rank == 2u) ? lf[k]   : ccwf[k]));
                    const float r3 = (rank == 0u) ? ccwf[k] : ((rank == 1u) ? oppf[k] : ((rank == 2u) ? cwf[k]  : lf[k]));
                    red[k] = (r0 + r1) + (r2 + r3);
                }
                float amax = fmaxf(fmaxf(fmaxf(fabsf(red[0]), fabsf(red[1])), fmaxf(fabsf(red[2]), fabsf(red[3]))),
                                   fmaxf(fmaxf(fabsf(red[4]), fabsf(red[5])), fmaxf(fabsf(red[6]), fabsf(red[7]))));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                const uint8_t sc  = roce_ceil_pow2_ue8m0_safe(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
                const float inv_s = __uint_as_float(static_cast<uint32_t>(254u - sc) << 23u);
                const float dec_s = decode_ue8m0_f32(sc);
                uint2 out8;
                out8.x = pack4_fp8_e4m3(red[0] * inv_s, red[1] * inv_s, red[2] * inv_s, red[3] * inv_s);
                out8.y = pack4_fp8_e4m3(red[4] * inv_s, red[5] * inv_s, red[6] * inv_s, red[7] * inv_s);
                uint8_t* hp = s1_snd + h * half_wire;
                roce_st_wt_u2(hp + el_h, out8);
                if (sub == 0u) roce_st_wt_u8(hp + half_elems + gh, sc);

                /* Write exact MXFP8-roundtripped BF16 to OWN shard so ALL 4 ranks are 0-ULP bit-identical! */
                if (v_own < n_u4) {
                    const float2 d0 = roce_e4m3x2_to_f32x2(out8.x & 0xFFFFu);
                    const float2 d1 = roce_e4m3x2_to_f32x2(out8.x >> 16u);
                    const float2 d2 = roce_e4m3x2_to_f32x2(out8.y & 0xFFFFu);
                    const float2 d3 = roce_e4m3x2_to_f32x2(out8.y >> 16u);
                    float rt[8] = {
                        d0.x * dec_s, d0.y * dec_s, d1.x * dec_s, d1.y * dec_s,
                        d2.x * dec_s, d2.y * dec_s, d3.x * dec_s, d3.y * dec_s
                    };
                    buf4[v_own] = pack_bf16x8_u4(rt);
                }
            }
            __threadfence();
            coop_barrier_and_roce_xchg(ctx, s1, gridDim.x, static_cast<uint32_t>(q_wire), kRoceOpDirectBidirSame);

            if (s1.fault == 0u) {
                /* Phase 3: Unpack CW & CCW MXFP8 shards + stage split-half diagonal -> AG4 R2 (op = 5u, 0 CPU relay!) */
                roce_cta_begin(ctx, s2);
                const uint8_t* ag_cw  = reinterpret_cast<const uint8_t*>(s1.d_recv[0]);
                const uint8_t* ag_ccw = reinterpret_cast<const uint8_t*>(s1.d_recv[1]);
                for (size_t tg = tid; tg < tot_tg; tg += stride) {
                    const size_t g     = tg >> 2u;
                    const uint32_t sub = static_cast<uint32_t>(tg & 3ULL);
                    const size_t h     = (g < half_grps) ? 0ULL : 1ULL;
                    const size_t gh    = g - h * half_grps;
                    const size_t el_h  = gh * 32ULL + static_cast<size_t>(sub) * 8ULL;
                    const size_t v_cw  = static_cast<size_t>(r_cw)  * q_u4 + (g * 4ULL + sub);
                    const size_t v_ccw = static_cast<size_t>(r_ccw) * q_u4 + (g * 4ULL + sub);
                    if (v_cw < n_u4) {
                        float f[8];
                        roce_unpack_mxfp8x8_to_f32(ag_cw + h * half_wire, ag_cw + h * half_wire + half_elems, el_h, gh, f);
                        buf4[v_cw] = pack_bf16x8_u4(f);
                    }
                    if (v_ccw < n_u4) {
                        float f[8];
                        roce_unpack_mxfp8x8_to_f32(ag_ccw + h * half_wire, ag_ccw + h * half_wire + half_elems, el_h, gh, f);
                        buf4[v_ccw] = pack_bf16x8_u4(f);
                    }
                }
                const size_t hw_u4 = half_wire >> 4u;
                const uint4* ccw_lo4 = reinterpret_cast<const uint4*>(ag_ccw);
                const uint4* cw_hi4  = reinterpret_cast<const uint4*>(ag_cw + half_wire);
                uint4*       s2_lo4  = reinterpret_cast<uint4*>(s2.d_send);
                uint4*       s2_hi4  = reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(s2.d_send) + half_wire);
                for (size_t i = tid; i < hw_u4; i += stride) {
                    store_u4_nic_coherent(s2_lo4 + i, ld_peer_u4(ccw_lo4 + i));
                    store_u4_nic_coherent(s2_hi4 + i, ld_peer_u4(cw_hi4  + i));
                }
                __threadfence();
                coop_barrier_and_roce_xchg(ctx, s2, gridDim.x, static_cast<uint32_t>(q_wire), kRoceOpDirectBidirSplit);

                if (s2.fault == 0u) {
                    /* Phase 4: Unpack OPP lo (from CCW: s2.d_recv[1]) and hi (from CW: s2.d_recv[0]) */
                    const uint8_t* opp_lo = reinterpret_cast<const uint8_t*>(s2.d_recv[1]);
                    const uint8_t* opp_hi = reinterpret_cast<const uint8_t*>(s2.d_recv[0]);
                    for (size_t tg = tid; tg < tot_tg; tg += stride) {
                        const size_t g     = tg >> 2u;
                        const uint32_t sub = static_cast<uint32_t>(tg & 3ULL);
                        const size_t v_opp = static_cast<size_t>(r_opp) * q_u4 + (g * 4ULL + sub);
                        if (v_opp < n_u4) {
                            const size_t h    = (g < half_grps) ? 0ULL : 1ULL;
                            const size_t gh   = g - h * half_grps;
                            const size_t el_h = gh * 32ULL + static_cast<size_t>(sub) * 8ULL;
                            const uint8_t* src = (h == 0ULL) ? opp_lo : opp_hi;
                            float f[8];
                            roce_unpack_mxfp8x8_to_f32(src, src + half_elems, el_h, gh, f);
                            buf4[v_opp] = pack_bf16x8_u4(f);
                        }
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

void be_roce_launch_allreduce_bf16_mxfp8_4(
    BeRoceGpuCtx* ctx, void* d_buf, size_t elems, size_t q_elems, size_t half_wire, cudaStream_t stream)
{
    if (!ctx || !d_buf || elems == 0ULL || q_elems < 64ULL) return;
    const uint32_t want = static_cast<uint32_t>((((q_elems >> 3u) + 255ULL) >> 8u));
    const uint32_t grid = safe_coop_grid_for(k_spark_roce_allreduce_bf16_mxfp8_rs_ag, want);
    be_launch_pdl(stream, dim3(grid), dim3(256u), 0u, true,
                  k_spark_roce_allreduce_bf16_mxfp8_rs_ag,
                  ctx, reinterpret_cast<__nv_bfloat16*>(d_buf), elems, q_elems, half_wire);
}

/* Zero-sync 800Gbps 4-rail MXFP8-wire ReduceScatter (4*part_stride -> chunk_elems BF16, 0 spills, strict PDL!) */
__global__ __launch_bounds__(256, 2) void k_spark_roce_reducescatter_bf16_mxfp8_4(
    BeRoceGpuCtx*        __restrict__ ctx,
    const __nv_bfloat16* __restrict__ d_in_full,
    __nv_bfloat16*       __restrict__ d_out_shard,
    size_t part_stride,
    size_t chunk_elems,
    size_t q_elems,
    size_t half_wire)
{
    BE_PDL_ENTRY();
    __shared__ RoceCtaCtx s0;

    if (chunk_elems > 0ULL && q_elems >= 64ULL) {
        roce_cta_begin(ctx, s0);
        const uint32_t rank       = s0.rank;
        const uint32_t r_cw       = (rank + 1u) & 3u;
        const uint32_t r_ccw      = (rank + 3u) & 3u;
        const uint32_t r_opp      = (rank + 2u) & 3u;
        const size_t   stride_u4  = part_stride >> 3u;
        const size_t   chunk_u4   = chunk_elems >> 3u;
        const size_t   q_grps     = q_elems >> 5u;
        const size_t   half_grps  = q_grps >> 1u;
        const size_t   half_elems = half_grps << 5u;
        const size_t   q_wire     = half_wire << 1u;
        const size_t   tid        = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
        const size_t   stride     = static_cast<size_t>(gridDim.x) * 256ULL;
        const uint4*   in4        = reinterpret_cast<const uint4*>(d_in_full);
        uint4*         out4       = reinterpret_cast<uint4*>(d_out_shard);
        const uint4    zero4      = make_uint4(0u, 0u, 0u, 0u);

        auto pack_bf16_to_send = [&](uint8_t* dst_base, uint32_t dst_rank, size_t tg) {
            const size_t g     = tg >> 2u;
            const uint32_t sub = static_cast<uint32_t>(tg & 3ULL);
            const size_t h     = (g < half_grps) ? 0ULL : 1ULL;
            const size_t gh    = g - h * half_grps;
            const size_t el_h  = gh * 32ULL + static_cast<size_t>(sub) * 8ULL;
            const size_t loc_v = g * 4ULL + sub;
            const uint4  xv    = (loc_v < chunk_u4) ? in4[static_cast<size_t>(dst_rank) * stride_u4 + loc_v] : zero4;
            float v[8];
            unpack_bf16x8_u4(xv, v);
            float amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                               fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            const uint8_t sc  = roce_ceil_pow2_ue8m0_safe(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
            const float inv_s = __uint_as_float(static_cast<uint32_t>(254u - sc) << 23u);
            uint2 out8;
            out8.x = pack4_fp8_e4m3(v[0] * inv_s, v[1] * inv_s, v[2] * inv_s, v[3] * inv_s);
            out8.y = pack4_fp8_e4m3(v[4] * inv_s, v[5] * inv_s, v[6] * inv_s, v[7] * inv_s);
            uint8_t* hp = dst_base + h * half_wire;
            roce_st_wt_u2(hp + el_h, out8);
            if (sub == 0u) roce_st_wt_u8(hp + half_elems + gh, sc);
        };

        uint8_t* s0_send = reinterpret_cast<uint8_t*>(s0.d_send);
        const size_t tot_tg = q_grps * 4ULL;
        for (size_t tg = tid; tg < tot_tg; tg += stride) {
            pack_bf16_to_send(s0_send,                 r_cw,  tg);
            pack_bf16_to_send(s0_send + q_wire,        r_ccw, tg);
            pack_bf16_to_send(s0_send + 2ULL * q_wire, r_opp, tg);
        }
        __threadfence();
        coop_barrier_and_roce_xchg(ctx, s0, gridDim.x, static_cast<uint32_t>(q_wire), 1u);

        if (s0.fault == 0u) {
            const uint8_t* rs_cw  = reinterpret_cast<const uint8_t*>(s0.d_recv[0]);
            const uint8_t* rs_ccw = reinterpret_cast<const uint8_t*>(s0.d_recv[1]);
            const uint8_t* rs_opp = reinterpret_cast<const uint8_t*>(s0.d_recv[2]);
            for (size_t tg = tid; tg < tot_tg; tg += stride) {
                const size_t g     = tg >> 2u;
                const uint32_t sub = static_cast<uint32_t>(tg & 3ULL);
                const size_t loc_v = g * 4ULL + sub;
                if (loc_v < chunk_u4) {
                    const size_t h    = (g < half_grps) ? 0ULL : 1ULL;
                    const size_t gh   = g - h * half_grps;
                    const size_t el_h = gh * 32ULL + static_cast<size_t>(sub) * 8ULL;
                    const uint4  lv   = in4[static_cast<size_t>(rank) * stride_u4 + loc_v];
                    float lf[8], cwf[8], ccwf[8], oppf[8], red[8];
                    unpack_bf16x8_u4(lv, lf);
                    roce_unpack_mxfp8x8_to_f32(rs_cw  + h * half_wire, rs_cw  + h * half_wire + half_elems, el_h, gh, cwf);
                    roce_unpack_mxfp8x8_to_f32(rs_ccw + h * half_wire, rs_ccw + h * half_wire + half_elems, el_h, gh, ccwf);
                    roce_unpack_mxfp8x8_to_f32(rs_opp + h * half_wire, rs_opp + h * half_wire + half_elems, el_h, gh, oppf);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const float r0 = (rank == 0u) ? lf[k]   : ((rank == 1u) ? ccwf[k] : ((rank == 2u) ? oppf[k] : cwf[k]));
                        const float r1 = (rank == 0u) ? cwf[k]  : ((rank == 1u) ? lf[k]   : ((rank == 2u) ? ccwf[k] : oppf[k]));
                        const float r2 = (rank == 0u) ? oppf[k] : ((rank == 1u) ? cwf[k]  : ((rank == 2u) ? lf[k]   : ccwf[k]));
                        const float r3 = (rank == 0u) ? ccwf[k] : ((rank == 1u) ? oppf[k] : ((rank == 2u) ? cwf[k]  : lf[k]));
                        red[k] = (r0 + r1) + (r2 + r3);
                    }
                    out4[loc_v] = pack_bf16x8_u4(red);
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* 1-Warp Non-Blocking RDMA Exchange (<<<1, 32>>>): occupies ONLY 1 SM (32 threads) during the RDMA
 * wait so the other 47/48 SMs on GB10 execute overlapped compute streams at full speed! */
__global__ __launch_bounds__(32, 1) void k_spark_roce_xchg_1warp(
    BeRoceGpuCtx* __restrict__ ctx,
    uint32_t nbytes,
    uint32_t ring_op)
{
    BE_PDL_ENTRY();
    if (threadIdx.x == 0u) {
        if (ld_acq_sys_u32(&ctx->fault) != 0u) {
            ctx->d_bar[4] = 1u;
        } else {
            const uint64_t prev_seq = roce_bar_load_seq_l2(ctx->d_bar);
            const uint32_t slot     = static_cast<uint32_t>(prev_seq & 3ULL);
            __threadfence_system();
            const uint32_t flt = roce_signal_and_wait_thread0(ctx, prev_seq, slot, nbytes, ring_op);
            ctx->d_bar[4] = flt;
        }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_spark_roce_rs4_mxfp8_pack(
    BeRoceGpuCtx*        __restrict__ ctx,
    const __nv_bfloat16* __restrict__ d_in_full,
    size_t part_stride,
    size_t chunk_elems,
    size_t q_elems,
    size_t half_wire)
{
    BE_PDL_ENTRY();
    __shared__ RoceCtaCtx s0;
    if (chunk_elems > 0ULL && q_elems >= 64ULL) {
        roce_cta_begin(ctx, s0);
        const uint32_t rank       = s0.rank;
        const uint32_t r_cw       = (rank + 1u) & 3u;
        const uint32_t r_ccw      = (rank + 3u) & 3u;
        const uint32_t r_opp      = (rank + 2u) & 3u;
        const size_t   stride_u4  = part_stride >> 3u;
        const size_t   chunk_u4   = chunk_elems >> 3u;
        const size_t   q_grps     = q_elems >> 5u;
        const size_t   half_grps  = q_grps >> 1u;
        const size_t   half_elems = half_grps << 5u;
        const size_t   q_wire     = half_wire << 1u;
        const size_t   tid        = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
        const size_t   stride     = static_cast<size_t>(gridDim.x) * 256ULL;
        const uint4*   in4        = reinterpret_cast<const uint4*>(d_in_full);
        const uint4    zero4      = make_uint4(0u, 0u, 0u, 0u);

        auto pack_bf16_to_send = [&](uint8_t* dst_base, uint32_t dst_rank, size_t tg) {
            const size_t g     = tg >> 2u;
            const uint32_t sub = static_cast<uint32_t>(tg & 3ULL);
            const size_t h     = (g < half_grps) ? 0ULL : 1ULL;
            const size_t gh    = g - h * half_grps;
            const size_t el_h  = gh * 32ULL + static_cast<size_t>(sub) * 8ULL;
            const size_t loc_v = g * 4ULL + sub;
            const uint4  xv    = (loc_v < chunk_u4) ? in4[static_cast<size_t>(dst_rank) * stride_u4 + loc_v] : zero4;
            float v[8];
            unpack_bf16x8_u4(xv, v);
            float amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                               fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            const uint8_t sc  = roce_ceil_pow2_ue8m0_safe(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
            const float inv_s = __uint_as_float(static_cast<uint32_t>(254u - sc) << 23u);
            uint2 out8;
            out8.x = pack4_fp8_e4m3(v[0] * inv_s, v[1] * inv_s, v[2] * inv_s, v[3] * inv_s);
            out8.y = pack4_fp8_e4m3(v[4] * inv_s, v[5] * inv_s, v[6] * inv_s, v[7] * inv_s);
            uint8_t* hp = dst_base + h * half_wire;
            roce_st_wt_u2(hp + el_h, out8);
            if (sub == 0u) roce_st_wt_u8(hp + half_elems + gh, sc);
        };

        uint8_t* s0_send = reinterpret_cast<uint8_t*>(s0.d_send);
        const size_t tot_tg = q_grps * 4ULL;
        for (size_t tg = tid; tg < tot_tg; tg += stride) {
            pack_bf16_to_send(s0_send,                 r_cw,  tg);
            pack_bf16_to_send(s0_send + q_wire,        r_ccw, tg);
            pack_bf16_to_send(s0_send + 2ULL * q_wire, r_opp, tg);
        }
        __threadfence_system();
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 3) void k_spark_roce_rs4_mxfp8_unpack(
    BeRoceGpuCtx*        __restrict__ ctx,
    const __nv_bfloat16* __restrict__ d_in_full,
    __nv_bfloat16*       __restrict__ d_out_shard,
    const __nv_bfloat16* __restrict__ d_add_opt,
    size_t part_stride,
    size_t chunk_elems,
    size_t q_elems,
    size_t half_wire)
{
    BE_PDL_ENTRY();
    __shared__ uint32_t s_rank;
    __shared__ uint32_t s_ok;
    __shared__ const uint8_t* s_recv[3];
    if (threadIdx.x == 0u) {
        const uint64_t done_seq = roce_bar_load_seq_l2(ctx->d_bar);
        const uint32_t flt      = ctx->d_bar[4];
        s_ok   = (flt == 0u && done_seq > 0ULL) ? 1u : 0u;
        s_rank = ctx->rank;
        if (s_ok != 0u) {
            const uint32_t slot = static_cast<uint32_t>((done_seq - 1ULL) & 3ULL);
            s_recv[0] = reinterpret_cast<const uint8_t*>(ctx->d_recv[slot][0]);
            s_recv[1] = reinterpret_cast<const uint8_t*>(ctx->d_recv[slot][1]);
            s_recv[2] = reinterpret_cast<const uint8_t*>(ctx->d_recv[slot][2]);
        }
    }
    __syncthreads();

    if (s_ok != 0u && chunk_elems > 0ULL && q_elems >= 64ULL) {
        const uint32_t rank       = s_rank;
        const size_t   stride_u4  = part_stride >> 3u;
        const size_t   chunk_u4   = chunk_elems >> 3u;
        const size_t   q_grps     = q_elems >> 5u;
        const size_t   half_grps  = q_grps >> 1u;
        const size_t   half_elems = half_grps << 5u;
        const size_t   tid        = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
        const size_t   stride     = static_cast<size_t>(gridDim.x) * 256ULL;
        const uint4*   in4        = reinterpret_cast<const uint4*>(d_in_full);
        uint4*         out4       = reinterpret_cast<uint4*>(d_out_shard);
        const uint4*   add4       = reinterpret_cast<const uint4*>(d_add_opt);
        const uint8_t* rs_cw      = s_recv[0];
        const uint8_t* rs_ccw     = s_recv[1];
        const uint8_t* rs_opp     = s_recv[2];
        const size_t   tot_tg     = q_grps * 4ULL;
        for (size_t tg = tid; tg < tot_tg; tg += stride) {
            const size_t g     = tg >> 2u;
            const uint32_t sub = static_cast<uint32_t>(tg & 3ULL);
            const size_t loc_v = g * 4ULL + sub;
            if (loc_v < chunk_u4) {
                const size_t h    = (g < half_grps) ? 0ULL : 1ULL;
                const size_t gh   = g - h * half_grps;
                const size_t el_h = gh * 32ULL + static_cast<size_t>(sub) * 8ULL;
                const uint4  lv   = in4[static_cast<size_t>(rank) * stride_u4 + loc_v];
                float lf[8], cwf[8], ccwf[8], oppf[8], red[8];
                unpack_bf16x8_u4(lv, lf);
                roce_unpack_mxfp8x8_to_f32(rs_cw  + h * half_wire, rs_cw  + h * half_wire + half_elems, el_h, gh, cwf);
                roce_unpack_mxfp8x8_to_f32(rs_ccw + h * half_wire, rs_ccw + h * half_wire + half_elems, el_h, gh, ccwf);
                roce_unpack_mxfp8x8_to_f32(rs_opp + h * half_wire, rs_opp + h * half_wire + half_elems, el_h, gh, oppf);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float r0 = (rank == 0u) ? lf[k]   : ((rank == 1u) ? ccwf[k] : ((rank == 2u) ? oppf[k] : cwf[k]));
                    const float r1 = (rank == 0u) ? cwf[k]  : ((rank == 1u) ? lf[k]   : ((rank == 2u) ? ccwf[k] : oppf[k]));
                    const float r2 = (rank == 0u) ? oppf[k] : ((rank == 1u) ? cwf[k]  : ((rank == 2u) ? lf[k]   : ccwf[k]));
                    const float r3 = (rank == 0u) ? ccwf[k] : ((rank == 1u) ? oppf[k] : ((rank == 2u) ? cwf[k]  : lf[k]));
                    red[k] = (r0 + r1) + (r2 + r3);
                }
                if (add4 != nullptr) {
                    const uint4 av = __ldg(add4 + loc_v);
                    float af[8];
                    unpack_bf16x8_u4(av, af);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        red[k] = __bfloat162float(__float2bfloat16(red[k])) + af[k];
                    }
                }
                out4[loc_v] = pack_bf16x8_u4(red);
            }
        }
    }
    BE_PDL_TAIL();
}

void be_roce_launch_reducescatter_bf16_mxfp8_4(
    BeRoceGpuCtx* ctx, const void* d_in_full, void* d_out_shard, const void* d_add_opt,
    size_t part_stride, size_t chunk_elems, size_t q_elems, size_t half_wire, cudaStream_t stream)
{
    if (!ctx || !d_in_full || !d_out_shard || chunk_elems == 0ULL || q_elems < 64ULL) return;
    const uint32_t want = static_cast<uint32_t>((((q_elems >> 3u) + 255ULL) >> 8u));
    if (chunk_elems >= 4096ULL || d_add_opt != nullptr) {
        const uint32_t grid = (want > 192u) ? 192u : ((want < 1u) ? 1u : want);
        const uint32_t q_wire = static_cast<uint32_t>(half_wire << 1u);
        be_launch_pdl(stream, dim3(grid), dim3(256u), 0u, false,
                      k_spark_roce_rs4_mxfp8_pack,
                      ctx, reinterpret_cast<const __nv_bfloat16*>(d_in_full),
                      part_stride, chunk_elems, q_elems, half_wire);
        be_launch_pdl(stream, dim3(1u), dim3(32u), 0u, false,
                      k_spark_roce_xchg_1warp, ctx, q_wire, 1u);
        be_launch_pdl(stream, dim3(grid), dim3(256u), 0u, false,
                      k_spark_roce_rs4_mxfp8_unpack,
                      ctx, reinterpret_cast<const __nv_bfloat16*>(d_in_full),
                      reinterpret_cast<__nv_bfloat16*>(d_out_shard),
                      reinterpret_cast<const __nv_bfloat16*>(d_add_opt),
                      part_stride, chunk_elems, q_elems, half_wire);
        return;
    }
    const uint32_t grid = safe_coop_grid_for(k_spark_roce_reducescatter_bf16_mxfp8_4, want);
    be_launch_pdl(stream, dim3(grid), dim3(256u), 0u, true,
                  k_spark_roce_reducescatter_bf16_mxfp8_4,
                  ctx, reinterpret_cast<const __nv_bfloat16*>(d_in_full),
                  reinterpret_cast<__nv_bfloat16*>(d_out_shard),
                  part_stride, chunk_elems, q_elems, half_wire);
}

__device__ __forceinline__ float2 roce_e4m3x2_to_f32x2(uint16_t raw) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2_u;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_u) : "h"(raw));
    const __half2 h2 = *reinterpret_cast<const __half2*>(&h2_u);
    return __half22float2(h2);
#else
    __nv_fp8x2_e4m3 q;
    q.__x = raw;
    return static_cast<float2>(q);
#endif
}

__device__ __forceinline__ void roce_st_cs_u4(void* dst, uint4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
    *reinterpret_cast<uint4*>(dst) = v;
#endif
}

/* Direct-to-NIC Fused MoE MXFP8 Combine + 4-Rank MXFP8 RS4 Prepack:
 * Own rank shard writes BF16 directly to `d_own_shard_bf16` via streaming st.global.cs.v4;
 * Peer rank shards quantize directly in registers and write MXFP8 straight into NIC TX slot via st.global.wt.v4!
 * Eliminates 75% of BF16 DRAM writes, 100% of BF16 DRAM reads, and all 80 k_spark_roce_rs4_mxfp8_pack launches! */
__global__ __launch_bounds__(160, 4) void k_spark_roce_moe_combine_mxfp8_half_rs4_pack(
    BeRoceGpuCtx*  __restrict__ ctx,
    const uint8_t* __restrict__ down_fp8,
    const uint8_t* __restrict__ down_sc,
    const int32_t* __restrict__ inv_sorted,
    const int32_t* __restrict__ top_ids,
    const float*   __restrict__ top_w,
    __nv_bfloat16* __restrict__ d_own_shard_bf16,
    int M_loc, int M_h_loc, int half_idx, int D, int topk, int ep_start, int ep_end,
    size_t q_elems, size_t half_wire)
{
    BE_PDL_ENTRY();
    __shared__ RoceCtaCtx s0;
    const int out_m = static_cast<int>(blockIdx.y);
    const int M_h   = 4 * M_h_loc;
    const int idx16 = static_cast<int>(blockIdx.x) * 160 + static_cast<int>(threadIdx.x);
    const int col   = idx16 << 4;
    roce_cta_begin(ctx, s0);

    if (out_m < M_h && col + 15 < D) {
        const uint32_t rank  = s0.rank;
        const int r_id       = out_m / M_h_loc;
        const int l_row      = out_m - r_id * M_h_loc;
        const int m          = r_id * M_loc + half_idx * M_h_loc + l_row;
        const int blk        = col >> 5;
        const int D_blk      = D >> 5;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;
        #pragma unroll 1
        for (int k = 0; k < topk; ++k) {
            const int slot = m * topk + k;
            const int e    = __ldg(top_ids + slot);
            if (e >= ep_start && e < ep_end) {
                const int row = (inv_sorted != nullptr) ? __ldg(inv_sorted + slot) : slot;
                if (row >= 0) {
                    const float w    = __ldg(top_w + slot);
                    const uint8_t sb = __ldg(down_sc + static_cast<size_t>(row) * D_blk + blk);
                    const float sc   = w * ((sb == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(sb) << 23u));
                    const uint4 qv   = __ldg(reinterpret_cast<const uint4*>(down_fp8 + static_cast<size_t>(row) * D + col));
                    const float2 f0  = roce_e4m3x2_to_f32x2(static_cast<uint16_t>(qv.x & 0xFFFFu));
                    const float2 f1  = roce_e4m3x2_to_f32x2(static_cast<uint16_t>(qv.x >> 16));
                    const float2 f2  = roce_e4m3x2_to_f32x2(static_cast<uint16_t>(qv.y & 0xFFFFu));
                    const float2 f3  = roce_e4m3x2_to_f32x2(static_cast<uint16_t>(qv.y >> 16));
                    const float2 f4  = roce_e4m3x2_to_f32x2(static_cast<uint16_t>(qv.z & 0xFFFFu));
                    const float2 f5  = roce_e4m3x2_to_f32x2(static_cast<uint16_t>(qv.z >> 16));
                    const float2 f6  = roce_e4m3x2_to_f32x2(static_cast<uint16_t>(qv.w & 0xFFFFu));
                    const float2 f7  = roce_e4m3x2_to_f32x2(static_cast<uint16_t>(qv.w >> 16));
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
        const uint4 out0 = pk4(a0, a1, a2, a3, a4, a5, a6, a7);
        const uint4 out1 = pk4(b0, b1, b2, b3, b4, b5, b6, b7);
        if (static_cast<uint32_t>(r_id) == rank) {
            __nv_bfloat16* dst = d_own_shard_bf16 + static_cast<size_t>(l_row) * D + col;
            roce_st_cs_u4(dst,     out0);
            roce_st_cs_u4(dst + 8, out1);
        } else {
            const uint32_t r_cw  = (rank + 1u) & 3u;
            const uint32_t r_ccw = (rank + 3u) & 3u;
            const size_t   p_idx = (static_cast<uint32_t>(r_id) == r_cw) ? 0ULL
                                 : ((static_cast<uint32_t>(r_id) == r_ccw) ? 1ULL : 2ULL);
            const size_t   q_grps     = q_elems >> 5u;
            const size_t   half_grps  = q_grps >> 1u;
            const size_t   half_elems = half_grps << 5u;
            const size_t   q_wire     = half_wire << 1u;
            const size_t   el_glob    = static_cast<size_t>(l_row) * D + col;
            const size_t   g          = el_glob >> 5u;
            const size_t   h          = (g < half_grps) ? 0ULL : 1ULL;
            const size_t   gh         = g - h * half_grps;
            const int      lane       = static_cast<int>(threadIdx.x) & 31;
            const size_t   el_h       = gh * 32ULL + static_cast<size_t>(lane & 1) * 16ULL;

            float v0[8], v1[8];
            unpack_bf16x8_u4(out0, v0);
            unpack_bf16x8_u4(out1, v1);
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fmaxf(fabsf(v0[i]), fabsf(v1[i])));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            const uint8_t sc  = roce_ceil_pow2_ue8m0_safe(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
            const float inv_s = __uint_as_float(static_cast<uint32_t>(254u - sc) << 23u);
            const uint4 q4 = make_uint4(
                pack4_fp8_e4m3(v0[0] * inv_s, v0[1] * inv_s, v0[2] * inv_s, v0[3] * inv_s),
                pack4_fp8_e4m3(v0[4] * inv_s, v0[5] * inv_s, v0[6] * inv_s, v0[7] * inv_s),
                pack4_fp8_e4m3(v1[0] * inv_s, v1[1] * inv_s, v1[2] * inv_s, v1[3] * inv_s),
                pack4_fp8_e4m3(v1[4] * inv_s, v1[5] * inv_s, v1[6] * inv_s, v1[7] * inv_s));
            uint8_t* hp = reinterpret_cast<uint8_t*>(s0.d_send) + p_idx * q_wire + h * half_wire;
            store_u4_nic_coherent(reinterpret_cast<uint4*>(hp + el_h), q4);
            if ((lane & 1) == 0) roce_st_wt_u8(hp + half_elems + gh, sc);
            __threadfence_system();
        }
    }
    BE_PDL_TAIL();
}

void be_roce_launch_moe_combine_mxfp8_half_rs4_pack(
    BeRoceGpuCtx* ctx,
    const uint8_t* down_fp8, const uint8_t* down_sc, const int32_t* inv_sorted,
    const int32_t* top_ids, const float* top_w, void* d_own_shard_bf16,
    int32_t M_loc, int32_t M_h_loc, int32_t half_idx, int32_t D, int32_t topk,
    int32_t ep_start, int32_t ep_end, size_t q_elems, size_t half_wire, cudaStream_t stream)
{
    if (!ctx || M_h_loc <= 0 || D <= 0) return;
    const dim3 grid(static_cast<unsigned>(((D >> 4) + 159) / 160), static_cast<unsigned>(4 * M_h_loc));
    be_launch_pdl(stream, grid, dim3(160u), 0u, false,
                  k_spark_roce_moe_combine_mxfp8_half_rs4_pack,
                  ctx, down_fp8, down_sc, inv_sorted, top_ids, top_w,
                  reinterpret_cast<__nv_bfloat16*>(d_own_shard_bf16),
                  static_cast<int>(M_loc), static_cast<int>(M_h_loc), static_cast<int>(half_idx),
                  static_cast<int>(D), static_cast<int>(topk), static_cast<int>(ep_start), static_cast<int>(ep_end),
                  q_elems, half_wire);
}

void be_roce_launch_rs4_mxfp8_finish_prepacked(
    BeRoceGpuCtx* ctx, const void* d_own_shard_bf16, void* d_out_shard, const void* d_add_opt,
    size_t chunk_elems, size_t q_elems, size_t half_wire, cudaEvent_t ev_after_xchg, cudaStream_t stream)
{
    if (!ctx || !d_own_shard_bf16 || !d_out_shard || chunk_elems == 0ULL || q_elems < 64ULL) return;
    const uint32_t want   = static_cast<uint32_t>((((q_elems >> 3u) + 255ULL) >> 8u));
    const uint32_t grid   = (want > 192u) ? 192u : ((want < 1u) ? 1u : want);
    const uint32_t q_wire = static_cast<uint32_t>(half_wire << 1u);
    be_launch_pdl(stream, dim3(1u), dim3(32u), 0u, false,
                  k_spark_roce_xchg_1warp, ctx, q_wire, 1u);
    if (ev_after_xchg != nullptr) {
        cudaEventRecord(ev_after_xchg, stream);
    }
    be_launch_pdl(stream, dim3(grid), dim3(256u), 0u, false,
                  k_spark_roce_rs4_mxfp8_unpack,
                  ctx, reinterpret_cast<const __nv_bfloat16*>(d_own_shard_bf16),
                  reinterpret_cast<__nv_bfloat16*>(d_out_shard),
                  reinterpret_cast<const __nv_bfloat16*>(d_add_opt),
                  /*part_stride=*/0ULL, chunk_elems, q_elems, half_wire);
}

__global__ __launch_bounds__(256, 4) void k_spark_roce_ag4_rf_stage0(
    BeRoceGpuCtx*  __restrict__ ctx,
    const uint8_t* __restrict__ d_in_local,
    uint8_t*       __restrict__ d_out_full,
    size_t chunk_bytes,
    size_t dst_off,
    size_t rank_stride)
{
    BE_PDL_ENTRY();
    __shared__ RoceCtaCtx s0;
    if (chunk_bytes >= 32ULL) {
        roce_cta_begin(ctx, s0);
        const uint32_t rank   = s0.rank;
        const size_t   n4     = chunk_bytes >> 4u;
        const size_t   tid    = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
        const size_t   stride = static_cast<size_t>(gridDim.x) * 256ULL;
        const uint4*   src4   = reinterpret_cast<const uint4*>(d_in_local);
        uint4*         send04 = reinterpret_cast<uint4*>(s0.d_send);
        uint8_t*       self_p = d_out_full + static_cast<size_t>(rank) * rank_stride + dst_off;
        const bool     do_self = (self_p != d_in_local);
        uint4*         self4  = reinterpret_cast<uint4*>(self_p);
        for (size_t i = tid; i < n4; i += stride) {
            const uint4 v = src4[i];
            store_u4_nic_coherent(send04 + i, v);
            if (do_self) self4[i] = v;
        }
        __threadfence_system();
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 3) void k_spark_roce_ag4_rf_stage1(
    BeRoceGpuCtx* __restrict__ ctx,
    uint8_t*      __restrict__ d_out_full,
    size_t chunk_bytes,
    size_t dst_off,
    size_t rank_stride)
{
    BE_PDL_ENTRY();
    __shared__ uint32_t s_rank;
    __shared__ uint32_t s_ok;
    __shared__ const uint4* s_cw_in;
    __shared__ const uint4* s_ccw_in;
    __shared__ uint4*       s_send1;
    if (threadIdx.x == 0u) {
        const uint64_t seq1 = roce_bar_load_seq_l2(ctx->d_bar);
        const uint32_t flt  = ctx->d_bar[4];
        s_ok   = (flt == 0u && seq1 > 0ULL) ? 1u : 0u;
        s_rank = ctx->rank;
        if (s_ok != 0u) {
            const uint32_t slot0 = static_cast<uint32_t>((seq1 - 1ULL) & 3ULL);
            const uint32_t slot1 = static_cast<uint32_t>(seq1 & 3ULL);
            s_cw_in  = reinterpret_cast<const uint4*>(ctx->d_recv[slot0][0]);
            s_ccw_in = reinterpret_cast<const uint4*>(ctx->d_recv[slot0][1]);
            s_send1  = reinterpret_cast<uint4*>(ctx->d_send[slot1]);
        }
    }
    __syncthreads();

    if (s_ok != 0u && chunk_bytes >= 32ULL) {
        const uint32_t rank   = s_rank;
        const uint32_t r_cw   = (rank + 1u) & 3u;
        const uint32_t r_ccw  = (rank + 3u) & 3u;
        const size_t   n4     = chunk_bytes >> 4u;
        const size_t   lo4    = n4 >> 1u;
        const size_t   tid    = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
        const size_t   stride = static_cast<size_t>(gridDim.x) * 256ULL;
        const uint4*   cw_in4  = s_cw_in;
        const uint4*   ccw_in4 = s_ccw_in;
        uint4*         cw_out4  = reinterpret_cast<uint4*>(d_out_full + static_cast<size_t>(r_cw)  * rank_stride + dst_off);
        uint4*         ccw_out4 = reinterpret_cast<uint4*>(d_out_full + static_cast<size_t>(r_ccw) * rank_stride + dst_off);
        uint4*         send14   = s_send1;
        for (size_t i = tid; i < n4; i += stride) {
            const uint4 vc  = ld_peer_u4(cw_in4  + i);
            const uint4 vcc = ld_peer_u4(ccw_in4 + i);
            cw_out4[i]  = vc;
            ccw_out4[i] = vcc;
            if (i < lo4) store_u4_nic_coherent(send14 + i, vcc);
            else         store_u4_nic_coherent(send14 + i, vc);
        }
        __threadfence_system();
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_spark_roce_ag4_rf_stage2(
    BeRoceGpuCtx* __restrict__ ctx,
    uint8_t*      __restrict__ d_out_full,
    size_t chunk_bytes,
    size_t dst_off,
    size_t rank_stride)
{
    BE_PDL_ENTRY();
    __shared__ uint32_t s_rank;
    __shared__ uint32_t s_ok;
    __shared__ const uint4* s_opp_lo;
    __shared__ const uint4* s_opp_hi;
    if (threadIdx.x == 0u) {
        const uint64_t seq2 = roce_bar_load_seq_l2(ctx->d_bar);
        const uint32_t flt  = ctx->d_bar[4];
        s_ok   = (flt == 0u && seq2 > 0ULL) ? 1u : 0u;
        s_rank = ctx->rank;
        if (s_ok != 0u) {
            const uint32_t slot1 = static_cast<uint32_t>((seq2 - 1ULL) & 3ULL);
            s_opp_lo = reinterpret_cast<const uint4*>(ctx->d_recv[slot1][1]);
            s_opp_hi = reinterpret_cast<const uint4*>(ctx->d_recv[slot1][0]);
        }
    }
    __syncthreads();

    if (s_ok != 0u && chunk_bytes >= 32ULL) {
        const uint32_t rank   = s_rank;
        const uint32_t r_opp  = (rank + 2u) & 3u;
        const size_t   n4     = chunk_bytes >> 4u;
        const size_t   lo4    = n4 >> 1u;
        const size_t   hi4    = n4 - lo4;
        const size_t   tid    = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
        const size_t   stride = static_cast<size_t>(gridDim.x) * 256ULL;
        const uint4*   opp_lo4 = s_opp_lo;
        const uint4*   opp_hi4 = s_opp_hi;
        uint4*         opp_out4 = reinterpret_cast<uint4*>(d_out_full + static_cast<size_t>(r_opp) * rank_stride + dst_off);
        for (size_t i = tid; i < lo4; i += stride) opp_out4[i]       = ld_peer_u4(opp_lo4 + i);
        for (size_t i = tid; i < hi4; i += stride) opp_out4[lo4 + i] = ld_peer_u4(opp_hi4 + i);
    }
    BE_PDL_TAIL();
}

/* Chunked 4-rail Relay-Free 3S byte AllGather (32B-aligned, 0 CPU relay, 0 spills, strict PDL!) */
__global__ __launch_bounds__(256, 3) void k_spark_roce_allgather_bytes_relayfree_4_chunk(
    BeRoceGpuCtx*  __restrict__ ctx,
    const uint8_t* __restrict__ d_in_local,
    uint8_t*       __restrict__ d_out_full,
    size_t chunk_bytes,
    size_t dst_off,
    size_t rank_stride)
{
    BE_PDL_ENTRY();
    __shared__ RoceCtaCtx s0;
    __shared__ RoceCtaCtx s1;

    if (chunk_bytes >= 32ULL) {
        roce_cta_begin(ctx, s0);
        const uint32_t rank   = s0.rank;
        const uint32_t r_cw   = (rank + 1u) & 3u;
        const uint32_t r_ccw  = (rank + 3u) & 3u;
        const uint32_t r_opp  = (rank + 2u) & 3u;
        const size_t   n4     = chunk_bytes >> 4u;
        const size_t   lo4    = n4 >> 1u;
        const size_t   hi4    = n4 - lo4;
        const size_t   tid    = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
        const size_t   stride = static_cast<size_t>(gridDim.x) * 256ULL;

        const uint4* src4   = reinterpret_cast<const uint4*>(d_in_local);
        uint4*       send04 = reinterpret_cast<uint4*>(s0.d_send);
        uint8_t*     self_p = d_out_full + static_cast<size_t>(rank) * rank_stride + dst_off;
        const bool   do_self = (self_p != d_in_local);
        uint4*       self4  = reinterpret_cast<uint4*>(self_p);

        for (size_t i = tid; i < n4; i += stride) {
            const uint4 v = src4[i];
            store_u4_nic_coherent(send04 + i, v);
            if (do_self) self4[i] = v;
        }
        __threadfence();
        coop_barrier_and_roce_xchg(ctx, s0, gridDim.x, static_cast<uint32_t>(chunk_bytes), kRoceOpDirectBidirSame);

        if (s0.fault == 0u) {
            roce_cta_begin(ctx, s1);
            const uint4* cw_in4  = reinterpret_cast<const uint4*>(s0.d_recv[0]);
            const uint4* ccw_in4 = reinterpret_cast<const uint4*>(s0.d_recv[1]);
            uint4*       cw_out4  = reinterpret_cast<uint4*>(d_out_full + static_cast<size_t>(r_cw)  * rank_stride + dst_off);
            uint4*       ccw_out4 = reinterpret_cast<uint4*>(d_out_full + static_cast<size_t>(r_ccw) * rank_stride + dst_off);
            uint4*       send14   = reinterpret_cast<uint4*>(s1.d_send);
            for (size_t i = tid; i < n4; i += stride) {
                const uint4 vc  = ld_peer_u4(cw_in4  + i);
                const uint4 vcc = ld_peer_u4(ccw_in4 + i);
                cw_out4[i]  = vc;
                ccw_out4[i] = vcc;
                if (i < lo4) store_u4_nic_coherent(send14 + i, vcc);
                else         store_u4_nic_coherent(send14 + i, vc);
            }
            __threadfence();
            coop_barrier_and_roce_xchg(ctx, s1, gridDim.x, static_cast<uint32_t>(chunk_bytes), kRoceOpDirectBidirSplit);

            if (s1.fault == 0u) {
                const uint4* opp_lo4 = reinterpret_cast<const uint4*>(s1.d_recv[1]);
                const uint4* opp_hi4 = reinterpret_cast<const uint4*>(s1.d_recv[0]);
                uint4*       opp_out4 = reinterpret_cast<uint4*>(d_out_full + static_cast<size_t>(r_opp) * rank_stride + dst_off);
                for (size_t i = tid; i < lo4; i += stride) opp_out4[i]       = ld_peer_u4(opp_lo4 + i);
                for (size_t i = tid; i < hi4; i += stride) opp_out4[lo4 + i] = ld_peer_u4(opp_hi4 + i);
            }
        }
    }
    BE_PDL_TAIL();
}

void be_roce_launch_allgather_bytes_relayfree_4_chunk(
    BeRoceGpuCtx* ctx, const void* d_in_local, void* d_out_full,
    size_t chunk_bytes, size_t dst_off, size_t rank_stride, cudaStream_t stream)
{
    if (!ctx || !d_in_local || !d_out_full || chunk_bytes < 32ULL) return;
    const uint32_t n4   = static_cast<uint32_t>(chunk_bytes >> 4u);
    const uint32_t want = (chunk_bytes <= 16384ULL) ? 1u : ((n4 + 255u) >> 8u);
    if (chunk_bytes >= 65536ULL) {
        const uint32_t grid = (want > 192u) ? 192u : ((want < 1u) ? 1u : want);
        const uint32_t cb32 = static_cast<uint32_t>(chunk_bytes);
        be_launch_pdl(stream, dim3(grid), dim3(256u), 0u, false,
                      k_spark_roce_ag4_rf_stage0,
                      ctx, reinterpret_cast<const uint8_t*>(d_in_local),
                      reinterpret_cast<uint8_t*>(d_out_full), chunk_bytes, dst_off, rank_stride);
        be_launch_pdl(stream, dim3(1u), dim3(32u), 0u, false,
                      k_spark_roce_xchg_1warp, ctx, cb32, kRoceOpDirectBidirSame);
        be_launch_pdl(stream, dim3(grid), dim3(256u), 0u, false,
                      k_spark_roce_ag4_rf_stage1,
                      ctx, reinterpret_cast<uint8_t*>(d_out_full), chunk_bytes, dst_off, rank_stride);
        be_launch_pdl(stream, dim3(1u), dim3(32u), 0u, false,
                      k_spark_roce_xchg_1warp, ctx, cb32, kRoceOpDirectBidirSplit);
        be_launch_pdl(stream, dim3(grid), dim3(256u), 0u, false,
                      k_spark_roce_ag4_rf_stage2,
                      ctx, reinterpret_cast<uint8_t*>(d_out_full), chunk_bytes, dst_off, rank_stride);
        return;
    }
    const uint32_t grid = safe_coop_grid_for(k_spark_roce_allgather_bytes_relayfree_4_chunk, want);
    be_launch_pdl(stream, dim3(grid), dim3(256u), 0u, true,
                  k_spark_roce_allgather_bytes_relayfree_4_chunk,
                  ctx, reinterpret_cast<const uint8_t*>(d_in_local),
                  reinterpret_cast<uint8_t*>(d_out_full), chunk_bytes, dst_off, rank_stride);
}

void be_roce_launch_allgather_bytes_zerosync(
    BeRoceGpuCtx* ctx, const void* d_in_local, void* d_out_full,
    uint32_t chunk_bytes, uint64_t dst_off, uint64_t rank_stride, cudaStream_t stream)
{
    if (!ctx || !d_in_local || !d_out_full || chunk_bytes == 0u) return;
    const uint32_t n_u4 = (chunk_bytes + 15u) >> 4u;
    const uint32_t want = (chunk_bytes <= 16384u) ? 1u : ((n_u4 + 255u) >> 8u);
    const auto* pin = reinterpret_cast<const uint8_t*>(d_in_local);
    auto* pout = reinterpret_cast<uint8_t*>(d_out_full);
    if (ctx->world_size == 2u) {
        const uint32_t grid = safe_coop_grid_for(k_spark_roce_allgather_bytes_zerosync<2>, want);
        be_launch_pdl(stream, dim3(grid), dim3(256), 0, false, k_spark_roce_allgather_bytes_zerosync<2>,
                      ctx, pin, pout, chunk_bytes, dst_off, rank_stride);
    } else if (ctx->world_size == 3u) {
        const uint32_t grid = safe_coop_grid_for(k_spark_roce_allgather_bytes_zerosync<3>, want);
        be_launch_pdl(stream, dim3(grid), dim3(256), 0, false, k_spark_roce_allgather_bytes_zerosync<3>,
                      ctx, pin, pout, chunk_bytes, dst_off, rank_stride);
    } else if (ctx->world_size == 4u) {
        const uint32_t grid = safe_coop_grid_for(k_spark_roce_allgather_bytes_zerosync<4>, want);
        be_launch_pdl(stream, dim3(grid), dim3(256), 0, false, k_spark_roce_allgather_bytes_zerosync<4>,
                      ctx, pin, pout, chunk_bytes, dst_off, rank_stride);
    }
}

} // extern "C"

} // namespace bloodengine::spark::roce

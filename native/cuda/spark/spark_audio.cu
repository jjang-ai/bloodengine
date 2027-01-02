/*
 * spark_audio.cu — Native CUDA Audio Engine: Parakeet-TDT 0.6B v3 FastConformer-TDT ASR
 *                  + Kokoro-82M ISTFTNet TTS Vocoder (CUDA Graph + B=1..16 Batching).
 *
 * Implements:
 *   - 16 kHz Slaney 128-bin pre-emphasized log-mel frontend (be_parakeet_common.h)
 *   - Zero-spill CUDA 8x Depthwise-Separable Conv2D Subsampling (OHWI k=3 s=2 + Pointwise 1x1)
 *   - Zero-spill CUDA 24-Layer FastConformer Encoder (Macaron 0.5x FFN, Transformer-XL RelPosMHA
 *     with zero-copy idx_rel = (T-1) - t_q + t_k, GLU + 9-tap Depthwise Conv1D + BatchNorm1d + SiLU)
 *   - Zero-spill CUDA Kokoro-82M TTS Vocoder kernels (Dilated Snake1D ResBlock Conv1D,
 *     1D Upsample Filter, & Deterministic Zero-Atomic ISTFT Overlap-Add Synthesis)
 *   - Persistent Frame-Bucketed CUDA Graph Capture (`BeAudioGraphCache`) for Conformer & Vocoder
 *   - Batched `B=1..16` Concurrent Utterance Execution (`BeAudioBatchPlan`, `0-ULP` parity vs `B=1`)
 *   - Non-volatile `ld.global.nc.L1::no_allocate.v4.u32` streaming loads & strict single-exit PDL
 *   - GPU joint.enc projection + 2-Layer 640-dim LSTM + TDT Duration-Skip Greedy Transducer Decoder
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#include "../common/be_parakeet_common.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <dlfcn.h>
#include "be_quant_math.cuh"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace bloodengine::spark::audio {

using bloodengine::cuda_math::be_launch_pdl;
using bloodengine::cuda_math::load_u4_l1_noalloc;

static inline bool audio_pdl_enabled(const cudaDeviceProp& prop) {
    if (const char* no_pdl = std::getenv("BE_NO_PDL"); no_pdl != nullptr && no_pdl[0] != '\0' && no_pdl[0] != '0') {
        return false;
    }
    if (const char* env = std::getenv("BE_AUDIO_PDL"); env != nullptr && env[0] != '\0') {
        return (env[0] != '0') && (prop.major >= 9);
    }
    return prop.major >= 12;
}

/* Explicit non-volatile 128-bit streaming load helper (Blackwell sm_100+ L1::no_allocate) */
static __device__ __forceinline__ uint4 audio_ld_u4_na(const uint4* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint4 out;
    asm("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
        : "l"(p));
    return out;
#else
    return __ldg(p);
#endif
}

__device__ __forceinline__ float4 audio_ld_f4_stream(const float* base, size_t idx4) {
    const uint4 u = audio_ld_u4_na(reinterpret_cast<const uint4*>(base) + idx4);
    return make_float4(__uint_as_float(u.x), __uint_as_float(u.y),
                       __uint_as_float(u.z), __uint_as_float(u.w));
}

/* Batched B=1..16 concurrent utterance execution descriptor */
struct BeAudioBatchPlan {
    static constexpr uint32_t kMaxSlots = 16u;
    uint32_t batch_size    = 1u;
    uint32_t padded_mel    = 0u;
    uint32_t padded_sub    = 0u;
    uint32_t padded_voc    = 0u;
    uint32_t frame_bucket  = 0u;
    uint32_t T_mel[kMaxSlots]{};
    uint32_t T_valid[kMaxSlots]{};
    uint32_t valid_sub[kMaxSlots]{};
    uint32_t voc_frames[kMaxSlots]{};

    static inline uint32_t bucket_frames(uint32_t f) noexcept {
        if (f <= 32u)   return 32u;
        if (f <= 64u)   return 64u;
        if (f <= 128u)  return 128u;
        if (f <= 256u)  return 256u;
        if (f <= 512u)  return 512u;
        if (f <= 1024u) return 1024u;
        return (f + 255u) & ~255u;
    }

    void configure_conformer(uint32_t B, uint32_t t_mel, uint32_t t_valid, uint32_t v_sub) noexcept {
        batch_size   = (B < 1u) ? 1u : ((B > kMaxSlots) ? kMaxSlots : B);
        padded_mel   = t_mel;
        padded_sub   = v_sub;
        frame_bucket = bucket_frames(v_sub);
        for (uint32_t b = 0u; b < batch_size; ++b) {
            T_mel[b]     = t_mel;
            T_valid[b]   = t_valid;
            valid_sub[b] = v_sub;
        }
    }

    void configure_vocoder(uint32_t B, uint32_t frames) noexcept {
        batch_size   = (B < 1u) ? 1u : ((B > kMaxSlots) ? kMaxSlots : B);
        padded_voc   = frames;
        frame_bucket = bucket_frames(frames);
        for (uint32_t b = 0u; b < batch_size; ++b) {
            voc_frames[b] = frames;
        }
    }
};

/* Frame-bucketed CUDA Graph Cache for Parakeet Conformer Encoder & Kokoro TTS Vocoder steps */
struct BeAudioGraphKey {
    uint32_t kind;         /* 0=conformer_enc, 1=tts_vocoder */
    uint32_t batch_size;   /* 1..16 */
    uint32_t frame_bucket; /* bucketed frame length */
    uint64_t shape_sig;    /* exact tensor/length signature */
    bool operator==(const BeAudioGraphKey& o) const noexcept {
        return kind == o.kind && batch_size == o.batch_size &&
               frame_bucket == o.frame_bucket && shape_sig == o.shape_sig;
    }
};

struct BeAudioGraphKeyHash {
    size_t operator()(const BeAudioGraphKey& k) const noexcept {
        uint64_t h = (static_cast<uint64_t>(k.kind) << 48u) ^
                     (static_cast<uint64_t>(k.batch_size) << 32u) ^
                     static_cast<uint64_t>(k.frame_bucket);
        h ^= k.shape_sig * 0x9E3779B97F4A7C15ULL;
        return static_cast<size_t>(h ^ (h >> 31u));
    }
};

struct BeAudioGraphEntry {
    cudaGraph_t     graph = nullptr;
    cudaGraphExec_t exec  = nullptr;
};

struct BeAudioGraphCache {
    cudaStream_t stream = nullptr;
    std::unordered_map<BeAudioGraphKey, BeAudioGraphEntry, BeAudioGraphKeyHash> entries;
    uint64_t captures = 0ULL;
    uint64_t launches = 0ULL;
    uint64_t hits     = 0ULL;

    void init() {
        if (!stream) {
            (void)cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
        }
    }

    void clear() {
        for (auto& kv : entries) {
            if (kv.second.exec)  cudaGraphExecDestroy(kv.second.exec);
            if (kv.second.graph) cudaGraphDestroy(kv.second.graph);
        }
        entries.clear();
    }

    ~BeAudioGraphCache() {
        clear();
        if (stream) {
            cudaStreamDestroy(stream);
            stream = nullptr;
        }
    }

    template <typename BodyFn>
    bool run_or_capture(const BeAudioGraphKey& key, bool allow_graph, BodyFn&& body) {
        init();
        cudaStream_t st = stream;
        const char* ng = std::getenv("BE_AUDIO_NO_GRAPH");
        if (!allow_graph || !st || (ng != nullptr && ng[0] == '1')) {
            body(st);
            return true;
        }
        auto it = entries.find(key);
        if (it != entries.end() && it->second.exec != nullptr) {
            ++hits;
            ++launches;
            return cudaGraphLaunch(it->second.exec, st) == cudaSuccess;
        }
        if (entries.size() >= 32u) clear();

        /* Warmup once outside capture so cuBLASLt heuristic/layout caches are populated cleanly */
        body(st);
        if (cudaStreamSynchronize(st) != cudaSuccess) return false;

        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        if (cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
            body(st);
            if (cudaStreamEndCapture(st, &g) == cudaSuccess && g != nullptr) {
                if (cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0) == cudaSuccess && ge != nullptr) {
                    entries.emplace(key, BeAudioGraphEntry{g, ge});
                    ++captures;
                    ++launches;
                    return cudaGraphLaunch(ge, st) == cudaSuccess;
                }
                cudaGraphDestroy(g);
            }
        }
        (void)cudaGetLastError();
        return true;
    }
};

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}
__device__ __forceinline__ float silu_d(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float sig_d(float x)  { return 1.0f / (1.0f + expf(-x)); }

static __global__ __launch_bounds__(128, 4) void k_a_conv2d_k3s2(
    const float* __restrict__ inp, const float* __restrict__ w, const float* __restrict__ b,
    float* __restrict__ out,
    uint32_t T_in, uint32_t W_in, uint32_t C_in,
    uint32_t T_out, uint32_t W_out, uint32_t C_out,
    uint32_t dw, uint32_t do_relu, uint32_t B = 1u)
{
    BE_PDL_ENTRY();
    const uint32_t co = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t wo = blockIdx.y * blockDim.y + threadIdx.y;
    const uint32_t bz = blockIdx.z;
    const uint32_t bi = (T_out > 0u) ? (bz / T_out) : 0u;
    const uint32_t to = (T_out > 0u) ? (bz - bi * T_out) : 0u;
    if (co < C_out && wo < W_out && bi < B && to < T_out) {
        const float* inp_b = inp + static_cast<size_t>(bi) * T_in  * W_in  * C_in;
        float*       out_b = out + static_cast<size_t>(bi) * T_out * W_out * C_out;
        const int ti0 = static_cast<int>(to * 2u) - 1;
        const int wi0 = static_cast<int>(wo * 2u) - 1;
        float acc = b[co];
        if (dw != 0u) {
            const float* wc = w + static_cast<size_t>(co) * 9u;
            for (int kt = 0; kt < 3; ++kt) {
                int ti = ti0 + kt;
                if (ti < 0 || static_cast<uint32_t>(ti) >= T_in) continue;
                for (int kw = 0; kw < 3; ++kw) {
                    int wi = wi0 + kw;
                    if (wi < 0 || static_cast<uint32_t>(wi) >= W_in) continue;
                    acc = fmaf(inp_b[(static_cast<size_t>(ti) * W_in + static_cast<uint32_t>(wi)) * C_in + co], wc[kt * 3 + kw], acc);
                }
            }
        } else {
            const float* wc = w + static_cast<size_t>(co) * 9u * C_in;
            for (int kt = 0; kt < 3; ++kt) {
                int ti = ti0 + kt;
                if (ti < 0 || static_cast<uint32_t>(ti) >= T_in) continue;
                for (int kw = 0; kw < 3; ++kw) {
                    int wi = wi0 + kw;
                    if (wi < 0 || static_cast<uint32_t>(wi) >= W_in) continue;
                    const float* in_px = inp_b + (static_cast<size_t>(ti) * W_in + static_cast<uint32_t>(wi)) * C_in;
                    const float* w_px  = wc + static_cast<size_t>(kt * 3 + kw) * C_in;
                    for (uint32_t ci = 0; ci < C_in; ++ci) acc = fmaf(in_px[ci], w_px[ci], acc);
                }
            }
        }
        if (do_relu != 0u && acc < 0.0f) acc = 0.0f;
        out_b[(static_cast<size_t>(to) * W_out + wo) * C_out + co] = acc;
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(128, 4) void k_a_pw2d_relu(
    const float* __restrict__ inp, const float* __restrict__ w, const float* __restrict__ b,
    float* __restrict__ out,
    uint32_t T, uint32_t W, uint32_t C, uint32_t transpose_cm, uint32_t B = 1u)
{
    BE_PDL_ENTRY();
    const uint32_t co = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t wi = blockIdx.y * blockDim.y + threadIdx.y;
    const uint32_t bz = blockIdx.z;
    const uint32_t bi = (T > 0u) ? (bz / T) : 0u;
    const uint32_t ti = (T > 0u) ? (bz - bi * T) : 0u;
    if (co < C && wi < W && bi < B && ti < T) {
        const float* inp_b = inp + static_cast<size_t>(bi) * T * W * C;
        float*       out_b = out + static_cast<size_t>(bi) * T * W * C;
        const float* in_px = inp_b + (static_cast<size_t>(ti) * W + wi) * C;
        const float* wr = w + static_cast<size_t>(co) * C;
        float acc = b[co];
        const bool vec4 = ((C & 3u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(in_px) & 15ULL) == 0ULL) &&
                          ((reinterpret_cast<uintptr_t>(wr) & 15ULL) == 0ULL);
        if (vec4) {
            const uint32_t c4_end = C >> 2u;
            for (uint32_t c4 = 0u; c4 < c4_end; ++c4) {
                const float4 iv = audio_ld_f4_stream(in_px, c4);
                const float4 wv = audio_ld_f4_stream(wr, c4);
                acc = fmaf(iv.x, wv.x, fmaf(iv.y, wv.y, fmaf(iv.z, wv.z, fmaf(iv.w, wv.w, acc))));
            }
        } else {
            for (uint32_t ci = 0; ci < C; ++ci) acc = fmaf(in_px[ci], wr[ci], acc);
        }
        if (acc < 0.0f) acc = 0.0f;
        if (transpose_cm != 0u) out_b[static_cast<size_t>(ti) * (C * W) + static_cast<size_t>(co) * W + wi] = acc;
        else out_b[(static_cast<size_t>(ti) * W + wi) * C + co] = acc;
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(128, 4) void k_a_linear_f32(
    const float* __restrict__ w, const float* __restrict__ b,
    const float* __restrict__ x, float* __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K, uint32_t act, float res_scale)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp, m0 = blockIdx.y * 8u;
    if (row < N && m0 < M) {
        const uint32_t m_max = M - 1u, K4 = K >> 2u;
        const float* __restrict__ w_row = w + static_cast<size_t>(row) * K;
        const float* __restrict__ x0 = x + static_cast<size_t>(m0 + 0u < m_max ? m0 + 0u : m_max) * K;
        const float* __restrict__ x1 = x + static_cast<size_t>(m0 + 1u < m_max ? m0 + 1u : m_max) * K;
        const float* __restrict__ x2 = x + static_cast<size_t>(m0 + 2u < m_max ? m0 + 2u : m_max) * K;
        const float* __restrict__ x3 = x + static_cast<size_t>(m0 + 3u < m_max ? m0 + 3u : m_max) * K;
        const float* __restrict__ x4 = x + static_cast<size_t>(m0 + 4u < m_max ? m0 + 4u : m_max) * K;
        const float* __restrict__ x5 = x + static_cast<size_t>(m0 + 5u < m_max ? m0 + 5u : m_max) * K;
        const float* __restrict__ x6 = x + static_cast<size_t>(m0 + 6u < m_max ? m0 + 6u : m_max) * K;
        const float* __restrict__ x7 = x + static_cast<size_t>(m0 + 7u < m_max ? m0 + 7u : m_max) * K;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        for (uint32_t c4 = lane; c4 < K4; c4 += 32u) {
            const float4 wv = audio_ld_f4_stream(w_row, c4);
            const float4 v0 = audio_ld_f4_stream(x0, c4); a0 = fmaf(wv.x, v0.x, fmaf(wv.y, v0.y, fmaf(wv.z, v0.z, fmaf(wv.w, v0.w, a0))));
            const float4 v1 = audio_ld_f4_stream(x1, c4); a1 = fmaf(wv.x, v1.x, fmaf(wv.y, v1.y, fmaf(wv.z, v1.z, fmaf(wv.w, v1.w, a1))));
            const float4 v2 = audio_ld_f4_stream(x2, c4); a2 = fmaf(wv.x, v2.x, fmaf(wv.y, v2.y, fmaf(wv.z, v2.z, fmaf(wv.w, v2.w, a2))));
            const float4 v3 = audio_ld_f4_stream(x3, c4); a3 = fmaf(wv.x, v3.x, fmaf(wv.y, v3.y, fmaf(wv.z, v3.z, fmaf(wv.w, v3.w, a3))));
            const float4 v4 = audio_ld_f4_stream(x4, c4); a4 = fmaf(wv.x, v4.x, fmaf(wv.y, v4.y, fmaf(wv.z, v4.z, fmaf(wv.w, v4.w, a4))));
            const float4 v5 = audio_ld_f4_stream(x5, c4); a5 = fmaf(wv.x, v5.x, fmaf(wv.y, v5.y, fmaf(wv.z, v5.z, fmaf(wv.w, v5.w, a5))));
            const float4 v6 = audio_ld_f4_stream(x6, c4); a6 = fmaf(wv.x, v6.x, fmaf(wv.y, v6.y, fmaf(wv.z, v6.z, fmaf(wv.w, v6.w, a6))));
            const float4 v7 = audio_ld_f4_stream(x7, c4); a7 = fmaf(wv.x, v7.x, fmaf(wv.y, v7.y, fmaf(wv.z, v7.z, fmaf(wv.w, v7.w, a7))));
        }
        a0 = warp_sum(a0); a1 = warp_sum(a1); a2 = warp_sum(a2); a3 = warp_sum(a3);
        a4 = warp_sum(a4); a5 = warp_sum(a5); a6 = warp_sum(a6); a7 = warp_sum(a7);
        if (lane == 0u) {
            const float bias = b ? b[row] : 0.0f;
            auto emit = [&](uint32_t u, float s_in) {
                if (m0 + u < M) {
                    float s = s_in + bias;
                    if (act == 1u) s = silu_d(s);
                    if (res_scale > 0.0f) y[static_cast<size_t>(m0 + u) * N + row] += res_scale * s;
                    else y[static_cast<size_t>(m0 + u) * N + row] = s;
                }
            };
            emit(0u, a0); emit(1u, a1); emit(2u, a2); emit(3u, a3);
            emit(4u, a4); emit(5u, a5); emit(6u, a6); emit(7u, a7);
        }
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4) void k_a_layernorm(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
    float* __restrict__ y, uint32_t M, uint32_t D, float eps)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.x, tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5u;
    __shared__ float sm0[8], sm1[8];
    if (m < M) {
        const float* xm = x + static_cast<size_t>(m) * D;
        float* ym = y + static_cast<size_t>(m) * D;
        const bool vec4 = (x != y) && ((D & 3u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(xm) & 15ULL) == 0ULL) &&
                          ((reinterpret_cast<uintptr_t>(w) & 15ULL) == 0ULL) &&
                          ((reinterpret_cast<uintptr_t>(b) & 15ULL) == 0ULL) &&
                          ((reinterpret_cast<uintptr_t>(ym) & 15ULL) == 0ULL);
        const uint32_t d4 = D >> 2u;
        float s1 = 0.0f;
        if (vec4) {
            for (uint32_t i = tid; i < d4; i += 256u) {
                const float4 v = audio_ld_f4_stream(xm, i);
                s1 += (v.x + v.y) + (v.z + v.w);
            }
        } else {
            for (uint32_t i = tid; i < D; i += 256u) s1 += xm[i];
        }
        s1 = warp_sum(s1);
        if (lane == 0u) sm0[warp] = s1;
        __syncthreads();
        if (warp == 0u) {
            float t = warp_sum((lane < 8u) ? sm0[lane] : 0.0f);
            if (lane == 0u) sm0[0] = t / static_cast<float>(D);
        }
        __syncthreads();
        const float mean = sm0[0];
        float s2 = 0.0f;
        if (vec4) {
            for (uint32_t i = tid; i < d4; i += 256u) {
                const float4 v = audio_ld_f4_stream(xm, i);
                const float r0 = v.x - mean, r1 = v.y - mean, r2 = v.z - mean, r3 = v.w - mean;
                s2 = fmaf(r0, r0, fmaf(r1, r1, fmaf(r2, r2, fmaf(r3, r3, s2))));
            }
        } else {
            for (uint32_t i = tid; i < D; i += 256u) { float d = xm[i] - mean; s2 = fmaf(d, d, s2); }
        }
        s2 = warp_sum(s2);
        if (lane == 0u) sm1[warp] = s2;
        __syncthreads();
        if (warp == 0u) {
            float t = warp_sum((lane < 8u) ? sm1[lane] : 0.0f);
            if (lane == 0u) sm1[0] = rsqrtf(t / static_cast<float>(D) + eps);
        }
        __syncthreads();
        const float inv = sm1[0];
        if (vec4) {
            float4* ym4 = reinterpret_cast<float4*>(ym);
            for (uint32_t i = tid; i < d4; i += 256u) {
                const float4 xv = audio_ld_f4_stream(xm, i);
                const float4 wv = audio_ld_f4_stream(w, i);
                const float4 bv = audio_ld_f4_stream(b, i);
                ym4[i] = make_float4(
                    fmaf((xv.x - mean) * inv, wv.x, bv.x),
                    fmaf((xv.y - mean) * inv, wv.y, bv.y),
                    fmaf((xv.z - mean) * inv, wv.z, bv.z),
                    fmaf((xv.w - mean) * inv, wv.w, bv.w));
            }
        } else {
            for (uint32_t i = tid; i < D; i += 256u) ym[i] = fmaf((xm[i] - mean) * inv, w[i], b[i]);
        }
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(32, 8) void k_a_relpos_sdpa(
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const float* __restrict__ r,
    const float* __restrict__ bu, const float* __restrict__ bv,
    float* __restrict__ out,
    uint32_t T, uint32_t H, uint32_t Hd, float scale, uint32_t B = 1u)
{
    BE_PDL_ENTRY();
    const uint32_t h  = blockIdx.x;
    const uint32_t tq = blockIdx.y;
    const uint32_t bi = blockIdx.z;
    const uint32_t lane = threadIdx.x & 31u;
    if (h < H && tq < T && bi < B) {
        const uint32_t D = H * Hd;
        const size_t b_off = static_cast<size_t>(bi) * T * D;
        const float* qb = q + b_off;
        const float* kb = k + b_off;
        const float* vb = v + b_off;
        float*       ob = out + b_off;
        const float* qh = qb + static_cast<size_t>(tq) * D + h * Hd;
        const float* buh = bu + h * Hd, *bvh = bv + h * Hd;
        const float qu0 = qh[lane] + buh[lane],             qu1 = qh[32u + lane] + buh[32u + lane];
        const float qu2 = qh[64u + lane] + buh[64u + lane], qu3 = qh[96u + lane] + buh[96u + lane];
        const float qv0 = qh[lane] + bvh[lane],             qv1 = qh[32u + lane] + bvh[32u + lane];
        const float qv2 = qh[64u + lane] + bvh[64u + lane], qv3 = qh[96u + lane] + bvh[96u + lane];

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float m_max = -1e30f, l_sum = 0.0f;
        for (uint32_t tk = 0; tk < T; ++tk) {
            const uint32_t irel = (T - 1u) - tq + tk;
            const float* kh = kb + static_cast<size_t>(tk) * D + h * Hd;
            const float* rh = r + static_cast<size_t>(irel) * D + h * Hd;
            float dot = qu0 * kh[lane] + qu1 * kh[32u + lane] + qu2 * kh[64u + lane] + qu3 * kh[96u + lane]
                      + qv0 * rh[lane] + qv1 * rh[32u + lane] + qv2 * rh[64u + lane] + qv3 * rh[96u + lane];
            float sc = warp_sum(dot) * scale;
            float m_new = fmaxf(m_max, sc);
            float alpha = (tk == 0u) ? 0.0f : expf(m_max - m_new);
            float beta  = expf(sc - m_new);
            l_sum = fmaf(l_sum, alpha, beta);
            const float* vh = vb + static_cast<size_t>(tk) * D + h * Hd;
            a0 = fmaf(a0, alpha, beta * vh[lane]);
            a1 = fmaf(a1, alpha, beta * vh[32u + lane]);
            a2 = fmaf(a2, alpha, beta * vh[64u + lane]);
            a3 = fmaf(a3, alpha, beta * vh[96u + lane]);
            m_max = m_new;
        }
        const float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        float* oh = ob + static_cast<size_t>(tq) * D + h * Hd;
        oh[lane] = a0 * inv;        oh[32u + lane] = a1 * inv;
        oh[64u + lane] = a2 * inv;  oh[96u + lane] = a3 * inv;
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4) void k_a_glu(
    const float* __restrict__ pw1, float* __restrict__ out, uint32_t T, uint32_t D)
{
    BE_PDL_ENTRY();
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(T) * D;
    if (idx < tot) {
        const uint32_t t = static_cast<uint32_t>(idx / D);
        const uint32_t d = static_cast<uint32_t>(idx - static_cast<size_t>(t) * D);
        const size_t base = static_cast<size_t>(t) * (2u * D);
        out[idx] = pw1[base + d] * sig_d(pw1[base + D + d]);
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4) void k_a_dwconv_bn_silu(
    const float* __restrict__ inp, const float* __restrict__ dw_w,
    const float* __restrict__ bn_sc, const float* __restrict__ bn_sh,
    float* __restrict__ out, uint32_t T, uint32_t D, uint32_t K, uint32_t B = 1u)
{
    BE_PDL_ENTRY();
    const uint32_t d  = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t  = blockIdx.y;
    const uint32_t bi = blockIdx.z;
    if (d < D && t < T && bi < B) {
        const size_t b_off = static_cast<size_t>(bi) * T * D;
        const float* inp_b = inp + b_off;
        float*       out_b = out + b_off;
        const int pad = static_cast<int>(K >> 1u);
        const float* wd = dw_w + static_cast<size_t>(d) * K;
        float acc = 0.0f;
        for (uint32_t k = 0; k < K; ++k) {
            int ti = static_cast<int>(t) + static_cast<int>(k) - pad;
            if (ti >= 0 && static_cast<uint32_t>(ti) < T) acc = fmaf(inp_b[static_cast<size_t>(ti) * D + d], wd[k], acc);
        }
        out_b[static_cast<size_t>(t) * D + d] = silu_d(fmaf(acc, bn_sc[d], bn_sh[d]));
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * Kokoro-82M ISTFTNet TTS Vocoder Batched Zero-Spill CUDA Kernels (B=1..16)
 *   - Snake1D / AdaIN-modulated Dilated Depthwise-Separable ResBlock Conv1D
 *   - 1D Upsample + Low-Pass Synthesis Conv1D
 *   - Deterministic Zero-Atomic Batched ISTFT Overlap-Add Waveform Synthesis
 * ============================================================================ */

static __device__ __forceinline__ float snake1d_d(float x, float alpha) {
    const float s = sinf(alpha * x);
    return x + (s * s) / fmaxf(alpha, 1e-4f);
}

/* Batched Kokoro TTS Vocoder Dilated Depthwise Conv1D + Snake1D + Residual (0-ULP B=1 == B=2..16!) */
static __global__ __launch_bounds__(256, 4) void k_a_vocoder_snake_conv1d_batched(
    const float* __restrict__ inp,       /* [B, T, C] */
    const float* __restrict__ dw_w,      /* [C, K] */
    const float* __restrict__ dw_b,      /* [C] */
    const float* __restrict__ snake_a,   /* [C] */
    const float* __restrict__ residual,  /* [B, T, C] nullable */
    float*       __restrict__ out,       /* [B, T, C] */
    uint32_t B, uint32_t T, uint32_t C, uint32_t K, uint32_t dilation)
{
    BE_PDL_ENTRY();
    const uint32_t c  = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t  = blockIdx.y;
    const uint32_t bi = blockIdx.z;
    if (c < C && t < T && bi < B) {
        const size_t b_off = static_cast<size_t>(bi) * T * C;
        const float* in_b  = inp + b_off;
        float*       out_b = out + b_off;
        const float  alpha = __ldg(&snake_a[c]);
        const float* wc    = dw_w + static_cast<size_t>(c) * K;
        const int    half  = static_cast<int>((K >> 1u) * dilation);
        float acc = dw_b ? __ldg(&dw_b[c]) : 0.0f;
        for (uint32_t k = 0u; k < K; ++k) {
            const int ti = static_cast<int>(t) + static_cast<int>(k * dilation) - half;
            if (ti >= 0 && static_cast<uint32_t>(ti) < T) {
                const float xv = snake1d_d(__ldg(&in_b[static_cast<size_t>(ti) * C + c]), alpha);
                acc = fmaf(xv, __ldg(&wc[k]), acc);
            }
        }
        if (residual != nullptr) {
            acc += __ldg(&residual[b_off + static_cast<size_t>(t) * C + c]);
        }
        out_b[static_cast<size_t>(t) * C + c] = acc;
    }
    BE_PDL_TAIL();
}

/* Batched Kokoro TTS Vocoder 1D ConvTranspose / Upsample Block with LDG.128.NA streaming weights */
static __global__ __launch_bounds__(128, 4) void k_a_vocoder_upsample_proj_batched(
    const float* __restrict__ inp,   /* [B, T_in, C_in] */
    const float* __restrict__ w,     /* [C_out, C_in] */
    const float* __restrict__ bias,  /* [C_out] */
    float*       __restrict__ out,   /* [B, T_in * scale, C_out] */
    uint32_t B, uint32_t T_in, uint32_t C_in, uint32_t C_out, uint32_t scale)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t co   = blockIdx.x * 4u + warp;
    const uint32_t t_out = blockIdx.y;
    const uint32_t bi   = blockIdx.z;
    const uint32_t T_out = T_in * scale;
    if (co < C_out && t_out < T_out && bi < B) {
        const uint32_t ti = t_out / scale;
        const uint32_t ph = t_out - ti * scale;
        const float* in_row = inp + (static_cast<size_t>(bi) * T_in + ti) * C_in;
        const float* in_nxt = (ti + 1u < T_in) ? (in_row + C_in) : in_row;
        const float  frac   = static_cast<float>(ph) / static_cast<float>(scale);
        const float  w0_mix = 1.0f - frac;
        const float* wr     = w + static_cast<size_t>(co) * C_in;
        float acc = 0.0f;
        const bool vec4 = ((C_in & 3u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(in_row) & 15ULL) == 0ULL) &&
                          ((reinterpret_cast<uintptr_t>(wr) & 15ULL) == 0ULL);
        if (vec4) {
            const uint32_t c4_end = C_in >> 2u;
            for (uint32_t c4 = lane; c4 < c4_end; c4 += 32u) {
                const float4 wv = audio_ld_f4_stream(wr, c4);
                const float4 x0 = audio_ld_f4_stream(in_row, c4);
                const float4 x1 = audio_ld_f4_stream(in_nxt, c4);
                acc = fmaf(wv.x, fmaf(frac, x1.x, w0_mix * x0.x), acc);
                acc = fmaf(wv.y, fmaf(frac, x1.y, w0_mix * x0.y), acc);
                acc = fmaf(wv.z, fmaf(frac, x1.z, w0_mix * x0.z), acc);
                acc = fmaf(wv.w, fmaf(frac, x1.w, w0_mix * x0.w), acc);
            }
        } else {
            for (uint32_t c = lane; c < C_in; c += 32u) {
                const float xv = fmaf(frac, __ldg(&in_nxt[c]), w0_mix * __ldg(&in_row[c]));
                acc = fmaf(__ldg(&wr[c]), xv, acc);
            }
        }
        acc = warp_sum(acc);
        if (lane == 0u) {
            const float bv = bias ? __ldg(&bias[co]) : 0.0f;
            out[(static_cast<size_t>(bi) * T_out + t_out) * C_out + co] = acc + bv;
        }
    }
    BE_PDL_TAIL();
}

/* Deterministic Zero-Atomic Batched ISTFT Synthesis (Kokoro-82M N_fft=20, hop=5 or general N_fft/hop).
 * Each thread computes ONE output sample [bi, s] by gathering all overlapping frames -> 0-ULP B=1 == B=16! */
static __global__ __launch_bounds__(256, 4) void k_a_vocoder_istft_synth_batched(
    const float* __restrict__ spec_mp,  /* [B, T_frames, 2 * n_bins]: [0..n_bins-1]=log_mag, [n_bins..]=phase */
    float*       __restrict__ pcm_out,  /* [B, T_samples] */
    uint32_t B, uint32_t T_frames, uint32_t n_fft, uint32_t hop, uint32_t T_samples)
{
    BE_PDL_ENTRY();
    const uint32_t s  = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t bi = blockIdx.y;
    if (s < T_samples && bi < B) {
        const uint32_t n_bins = (n_fft >> 1u) + 1u;
        const float* sp_b = spec_mp + static_cast<size_t>(bi) * T_frames * (2u * n_bins);
        const uint32_t f_min = (s + 1u > n_fft) ? ((s - n_fft) / hop + 1u) : 0u;
        const uint32_t f_max = (s / hop < T_frames) ? (s / hop + 1u) : T_frames;
        const float inv_nfft = 1.0f / static_cast<float>(n_fft);
        constexpr float kTwoPi = 6.28318530717958647692f;
        float num = 0.0f;
        float den = 1e-8f;
        for (uint32_t f = f_min; f < f_max; ++f) {
            const int n = static_cast<int>(s) - static_cast<int>(f * hop);
            if (n < 0 || static_cast<uint32_t>(n) >= n_fft) continue;
            const float win = 0.5f - 0.5f * __cosf(kTwoPi * static_cast<float>(n) * inv_nfft);
            const float* row = sp_b + static_cast<size_t>(f) * (2u * n_bins);
            float frame_val = 0.0f;
            for (uint32_t k = 0u; k < n_bins; ++k) {
                const float mag = expf(fminf(fmaxf(__ldg(&row[k]), -10.0f), 4.0f));
                const float ph  = __ldg(&row[n_bins + k]);
                const float ang = ph + kTwoPi * static_cast<float>(k * static_cast<uint32_t>(n)) * inv_nfft;
                const float mult = (k == 0u || (k + 1u == n_bins && (n_fft & 1u) == 0u)) ? 1.0f : 2.0f;
                frame_val = fmaf(mult * mag, __cosf(ang), frame_val);
            }
            num = fmaf(frame_val * inv_nfft, win, num);
            den = fmaf(win, win, den);
        }
        pcm_out[static_cast<size_t>(bi) * T_samples + s] = fminf(fmaxf(num / den, -1.0f), 1.0f);
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4) void k_a_f32_to_bf16(
    const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n)
{
    BE_PDL_ENTRY();
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const bool vec4 = ((n & 3u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(src) & 15ULL) == 0ULL) &&
                      ((reinterpret_cast<uintptr_t>(dst) & 7ULL) == 0ULL);
    if (vec4) {
        const size_t n4 = n >> 2u;
        uint2* dst2 = reinterpret_cast<uint2*>(dst);
        for (size_t i = tid; i < n4; i += stride) {
            const float4 v = audio_ld_f4_stream(src, i);
            uint2 out2;
            out2.x = bloodengine::cuda_math::pack_bf16x2_u32(v.x, v.y);
            out2.y = bloodengine::cuda_math::pack_bf16x2_u32(v.z, v.w);
            dst2[i] = out2;
        }
    } else {
        for (size_t i = tid; i < n; i += stride) {
            dst[i] = bloodengine::cuda_math::f32_to_bf16_rn_exact(src[i]);
        }
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4) void k_a_bf16_to_f32(
    const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, size_t n)
{
    BE_PDL_ENTRY();
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < n; i += stride) {
        dst[i] = bloodengine::cuda_math::bf16_to_f32_exact(src[i]);
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4) void k_a_bias_silu_f32(
    float* __restrict__ y, const float* __restrict__ b, uint32_t M, uint32_t N, uint32_t act)
{
    BE_PDL_ENTRY();
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const size_t tot = static_cast<size_t>(M) * N;
    const bool vec4 = ((N & 3u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(y) & 15ULL) == 0ULL) &&
                      (!b || ((reinterpret_cast<uintptr_t>(b) & 15ULL) == 0ULL));
    if (vec4) {
        const uint32_t n4 = N >> 2u;
        const size_t tot4 = static_cast<size_t>(M) * n4;
        float4* y4 = reinterpret_cast<float4*>(y);
        for (size_t i = tid; i < tot4; i += stride) {
            float4 v = y4[i];
            if (b) {
                const uint32_t c4 = static_cast<uint32_t>(i % n4);
                const float4 bv = audio_ld_f4_stream(b, c4);
                v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w;
            }
            if (act == 1u) {
                v.x = silu_d(v.x); v.y = silu_d(v.y); v.z = silu_d(v.z); v.w = silu_d(v.w);
            }
            y4[i] = v;
        }
    } else {
        for (size_t i = tid; i < tot; i += stride) {
            float v = y[i] + (b ? __ldg(&b[i % N]) : 0.0f);
            if (act == 1u) v = silu_d(v);
            y[i] = v;
        }
    }
    BE_PDL_TAIL();
}

/* Dynamic cuBLASLt loader so be_audio_cli runs Blackwell BF16 Tensor-Core GEMMs without extra CMake link flags. */
struct AudioCublasLt {
    using fn_create_t    = cublasStatus_t (*)(cublasLtHandle_t*);
    using fn_destroy_t   = cublasStatus_t (*)(cublasLtHandle_t);
    using fn_md_create_t = cublasStatus_t (*)(cublasLtMatmulDesc_t*, cublasComputeType_t, cudaDataType_t);
    using fn_md_dest_t   = cublasStatus_t (*)(cublasLtMatmulDesc_t);
    using fn_md_set_t    = cublasStatus_t (*)(cublasLtMatmulDesc_t, cublasLtMatmulDescAttributes_t, const void*, size_t);
    using fn_ml_create_t = cublasStatus_t (*)(cublasLtMatrixLayout_t*, cudaDataType_t, uint64_t, uint64_t, int64_t);
    using fn_ml_dest_t   = cublasStatus_t (*)(cublasLtMatrixLayout_t);
    using fn_ml_set_t    = cublasStatus_t (*)(cublasLtMatrixLayout_t, cublasLtMatrixLayoutAttribute_t, const void*, size_t);
    using fn_pr_create_t = cublasStatus_t (*)(cublasLtMatmulPreference_t*);
    using fn_pr_dest_t   = cublasStatus_t (*)(cublasLtMatmulPreference_t);
    using fn_pr_set_t    = cublasStatus_t (*)(cublasLtMatmulPreference_t, cublasLtMatmulPreferenceAttributes_t, const void*, size_t);
    using fn_heur_t      = cublasStatus_t (*)(cublasLtHandle_t, cublasLtMatmulDesc_t, cublasLtMatrixLayout_t,
                                              cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t,
                                              cublasLtMatmulPreference_t, int, cublasLtMatmulHeuristicResult_t*, int*);
    using fn_matmul_t    = cublasStatus_t (*)(cublasLtHandle_t, cublasLtMatmulDesc_t, const void*,
                                              const void*, cublasLtMatrixLayout_t, const void*, cublasLtMatrixLayout_t,
                                              const void*, const void*, cublasLtMatrixLayout_t, void*, cublasLtMatrixLayout_t,
                                              const cublasLtMatmulAlgo_t*, void*, size_t, cudaStream_t);

    struct AudioLtAlgoKey {
        uint32_t m_bucket;
        uint32_t n;
        uint32_t k;
        uint32_t dtype_tag; /* encodes (A,B,C dtype) + M alignment class */
        bool operator==(const AudioLtAlgoKey& o) const noexcept {
            return m_bucket == o.m_bucket && n == o.n && k == o.k && dtype_tag == o.dtype_tag;
        }
    };
    struct AudioLtAlgoKeyHash {
        size_t operator()(const AudioLtAlgoKey& x) const noexcept {
            uint64_t h = static_cast<uint64_t>(x.m_bucket) * 0x9E3779B97F4A7C15ULL;
            h ^= static_cast<uint64_t>(x.n) * 0xBF58476D1CE4E5B9ULL;
            h ^= static_cast<uint64_t>(x.k) * 0x94D049BB133111EBULL;
            h ^= static_cast<uint64_t>(x.dtype_tag) * 0xD6E8FEB86659FD93ULL;
            return static_cast<size_t>(h ^ (h >> 30u));
        }
    };
    struct AudioLtLayoutKey {
        uint32_t dtype;
        uint32_t rows;
        uint32_t cols;
        uint32_t ld;
        uint32_t batch_count;
        int64_t  stride;
        bool operator==(const AudioLtLayoutKey& o) const noexcept {
            return dtype == o.dtype && rows == o.rows && cols == o.cols &&
                   ld == o.ld && batch_count == o.batch_count && stride == o.stride;
        }
    };
    struct AudioLtLayoutKeyHash {
        size_t operator()(const AudioLtLayoutKey& x) const noexcept {
            uint64_t h = static_cast<uint64_t>(x.dtype) * 0x9E3779B97F4A7C15ULL;
            h ^= (static_cast<uint64_t>(x.rows) << 32u) | static_cast<uint64_t>(x.cols);
            h ^= static_cast<uint64_t>(x.ld) * 0x94D049BB133111EBULL;
            h ^= (static_cast<uint64_t>(x.batch_count) << 17u) ^ static_cast<uint64_t>(x.stride);
            return static_cast<size_t>(h ^ (h >> 29u));
        }
    };
    struct AudioLtAlgoEntry {
        cublasLtMatmulAlgo_t algo{};
        bool valid = false;
    };

    static inline uint32_t lt_m_bucket(uint32_t M) noexcept {
        if (M <= 16u)   return 16u;
        if (M <= 32u)   return 32u;
        if (M <= 64u)   return 64u;
        if (M <= 128u)  return 128u;
        if (M <= 256u)  return 256u;
        if (M <= 512u)  return 512u;
        if (M <= 1024u) return 1024u;
        if (M <= 2048u) return 2048u;
        if (M <= 4096u) return 4096u;
        return (M + 4095u) & ~4095u;
    }

    static inline uint32_t lt_m_align_class(uint32_t M) noexcept {
        if ((M & 7u) == 0u) return 8u;
        if ((M & 3u) == 0u) return 4u;
        if ((M & 1u) == 0u) return 2u;
        return 1u;
    }

    void* dl = nullptr;
    cublasLtHandle_t handle = nullptr;
    void* ws = nullptr;
    size_t ws_bytes = 32ULL << 20;
    bool ok = false;
    cublasLtMatmulDesc_t       cached_op   = nullptr;
    cublasLtMatmulPreference_t cached_pref = nullptr;
    mutable std::unordered_map<AudioLtAlgoKey, AudioLtAlgoEntry, AudioLtAlgoKeyHash>        algo_cache;
    mutable std::unordered_map<AudioLtLayoutKey, cublasLtMatrixLayout_t, AudioLtLayoutKeyHash> layout_cache;
    mutable uint64_t cache_hits   = 0ULL;
    mutable uint64_t cache_misses = 0ULL;

    fn_create_t    p_create    = nullptr;
    fn_destroy_t   p_destroy   = nullptr;
    fn_md_create_t p_md_create = nullptr;
    fn_md_dest_t   p_md_dest   = nullptr;
    fn_md_set_t    p_md_set    = nullptr;
    fn_ml_create_t p_ml_create = nullptr;
    fn_ml_dest_t   p_ml_dest   = nullptr;
    fn_ml_set_t    p_ml_set    = nullptr;
    fn_pr_create_t p_pr_create = nullptr;
    fn_pr_dest_t   p_pr_dest   = nullptr;
    fn_pr_set_t    p_pr_set    = nullptr;
    fn_heur_t      p_heur      = nullptr;
    fn_matmul_t    p_matmul    = nullptr;

    cublasLtMatrixLayout_t get_or_create_layout(
        cudaDataType_t dtype, uint32_t rows, uint32_t cols, uint32_t ld,
        uint32_t batch_count = 1u, int64_t stride = 0) const
    {
        const AudioLtLayoutKey lk{static_cast<uint32_t>(dtype), rows, cols, ld, batch_count, stride};
        auto it = layout_cache.find(lk);
        if (it != layout_cache.end()) return it->second;
        if (layout_cache.size() >= 256u) {
            for (auto& kv : layout_cache) {
                if (kv.second && p_ml_dest) p_ml_dest(kv.second);
            }
            layout_cache.clear();
        }
        cublasLtMatrixLayout_t desc = nullptr;
        if (p_ml_create(&desc, dtype, rows, cols, ld) != CUBLAS_STATUS_SUCCESS || !desc) return nullptr;
        if (batch_count > 1u) {
            if (!p_ml_set) { p_ml_dest(desc); return nullptr; }
            const int32_t bc = static_cast<int32_t>(batch_count);
            if (p_ml_set(desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)) != CUBLAS_STATUS_SUCCESS ||
                p_ml_set(desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)) != CUBLAS_STATUS_SUCCESS) {
                p_ml_dest(desc);
                return nullptr;
            }
        }
        layout_cache.emplace(lk, desc);
        return desc;
    }

    void init() {
        if (const char* dis = std::getenv("BE_AUDIO_NO_CUBLASLT"); dis != nullptr && dis[0] != '\0' && dis[0] != '0') {
            return;
        }
        static const char* kCandidates[] = {
            "libcublasLt.so",
            "libcublasLt.so.13",
            "libcublasLt.so.12",
            "/usr/local/cuda/lib64/libcublasLt.so",
            "/usr/local/cuda/targets/sbsa-linux/lib/libcublasLt.so",
        };
        for (const char* name : kCandidates) {
            dl = dlopen(name, RTLD_LAZY);
            if (dl) break;
        }
        if (!dl) return;
        p_create    = reinterpret_cast<fn_create_t>(dlsym(dl, "cublasLtCreate"));
        p_destroy   = reinterpret_cast<fn_destroy_t>(dlsym(dl, "cublasLtDestroy"));
        p_md_create = reinterpret_cast<fn_md_create_t>(dlsym(dl, "cublasLtMatmulDescCreate"));
        p_md_dest   = reinterpret_cast<fn_md_dest_t>(dlsym(dl, "cublasLtMatmulDescDestroy"));
        p_md_set    = reinterpret_cast<fn_md_set_t>(dlsym(dl, "cublasLtMatmulDescSetAttribute"));
        p_ml_create = reinterpret_cast<fn_ml_create_t>(dlsym(dl, "cublasLtMatrixLayoutCreate"));
        p_ml_dest   = reinterpret_cast<fn_ml_dest_t>(dlsym(dl, "cublasLtMatrixLayoutDestroy"));
        p_ml_set    = reinterpret_cast<fn_ml_set_t>(dlsym(dl, "cublasLtMatrixLayoutSetAttribute"));
        p_pr_create = reinterpret_cast<fn_pr_create_t>(dlsym(dl, "cublasLtMatmulPreferenceCreate"));
        p_pr_dest   = reinterpret_cast<fn_pr_dest_t>(dlsym(dl, "cublasLtMatmulPreferenceDestroy"));
        p_pr_set    = reinterpret_cast<fn_pr_set_t>(dlsym(dl, "cublasLtMatmulPreferenceSetAttribute"));
        p_heur      = reinterpret_cast<fn_heur_t>(dlsym(dl, "cublasLtMatmulAlgoGetHeuristic"));
        p_matmul    = reinterpret_cast<fn_matmul_t>(dlsym(dl, "cublasLtMatmul"));
        if (!p_create || !p_destroy || !p_md_create || !p_md_dest || !p_md_set ||
            !p_ml_create || !p_ml_dest || !p_pr_create || !p_pr_dest || !p_pr_set ||
            !p_heur || !p_matmul) {
            return;
        }
        if (p_create(&handle) != CUBLAS_STATUS_SUCCESS) return;
        if (cudaMalloc(&ws, ws_bytes) != cudaSuccess) {
            ws = nullptr;
            ws_bytes = 0;
        }
        cublasOperation_t trans_a = CUBLAS_OP_T, trans_b = CUBLAS_OP_N;
        if (p_md_create(&cached_op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS || !cached_op) return;
        p_md_set(cached_op, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a));
        p_md_set(cached_op, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b));
        if (p_pr_create(&cached_pref) != CUBLAS_STATUS_SUCCESS || !cached_pref) return;
        p_pr_set(cached_pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
        ok = true;
    }

    ~AudioCublasLt() {
        for (auto& kv : layout_cache) {
            if (kv.second && p_ml_dest) p_ml_dest(kv.second);
        }
        layout_cache.clear();
        algo_cache.clear();
        if (cached_pref && p_pr_dest) p_pr_dest(cached_pref);
        if (cached_op && p_md_dest)   p_md_dest(cached_op);
        if (ws) cudaFree(ws);
        if (handle && p_destroy) p_destroy(handle);
        if (dl) dlclose(dl);
    }

    bool matmul_bf16_f32_batched(
        const __nv_bfloat16* w_nk, const __nv_bfloat16* x_bmk, float* y_bmn,
        uint32_t B, uint32_t M_slot, uint32_t N, uint32_t K,
        float alpha, float beta, cudaStream_t stream) const
    {
        if (!ok || !cached_op || !cached_pref || B == 0u || M_slot == 0u || N == 0u || K == 0u) return false;
        const int64_t stride_a = 0;
        const int64_t stride_b = static_cast<int64_t>(M_slot) * static_cast<int64_t>(K);
        const int64_t stride_c = static_cast<int64_t>(M_slot) * static_cast<int64_t>(N);
        cublasLtMatrixLayout_t a_desc = get_or_create_layout(CUDA_R_16BF, K, N, K, B, stride_a);
        cublasLtMatrixLayout_t b_desc = get_or_create_layout(CUDA_R_16BF, K, M_slot, K, B, stride_b);
        cublasLtMatrixLayout_t c_desc = get_or_create_layout(CUDA_R_32F,  N, M_slot, N, B, stride_c);
        if (!a_desc || !b_desc || !c_desc) return false;

        /* Keyed by M_slot so B=1 and B=4..16 execute the exact same tile algo per utterance -> 0-ULP! */
        constexpr uint32_t kDtypeBf16F32 = 1u;
        const AudioLtAlgoKey akey{
            lt_m_bucket(M_slot), N, K, (kDtypeBf16F32 << 4u) | lt_m_align_class(M_slot)
        };
        auto it = algo_cache.find(akey);
        bool found = (it != algo_cache.end() && it->second.valid);
        cublasLtMatmulAlgo_t algo{};
        if (found) {
            algo = it->second.algo;
            ++cache_hits;
        } else {
            ++cache_misses;
            cublasLtMatmulHeuristicResult_t heur{};
            int ret_cnt = 0;
            /* Query heuristic on B=1 layout first so B>1 inherits the exact B=1 algo! */
            cublasLtMatrixLayout_t a1 = (B > 1u) ? get_or_create_layout(CUDA_R_16BF, K, N, K) : a_desc;
            cublasLtMatrixLayout_t b1 = (B > 1u) ? get_or_create_layout(CUDA_R_16BF, K, M_slot, K) : b_desc;
            cublasLtMatrixLayout_t c1 = (B > 1u) ? get_or_create_layout(CUDA_R_32F,  N, M_slot, N) : c_desc;
            const cublasStatus_t hst = p_heur(handle, cached_op, a1 ? a1 : a_desc, b1 ? b1 : b_desc,
                                              c1 ? c1 : c_desc, c1 ? c1 : c_desc,
                                              cached_pref, 1, &heur, &ret_cnt);
            if (hst != CUBLAS_STATUS_SUCCESS || ret_cnt <= 0) return false;
            algo = heur.algo;
            if (algo_cache.size() >= 256u) algo_cache.clear();
            algo_cache[akey] = AudioLtAlgoEntry{algo, true};
        }

        cublasStatus_t st = p_matmul(handle, cached_op, &alpha, w_nk, a_desc, x_bmk, b_desc, &beta,
                                     y_bmn, c_desc, y_bmn, c_desc, &algo, ws, ws_bytes, stream);
        if (st != CUBLAS_STATUS_SUCCESS) {
            cublasLtMatmulHeuristicResult_t heur{};
            int ret_cnt = 0;
            if (p_heur(handle, cached_op, a_desc, b_desc, c_desc, c_desc,
                       cached_pref, 1, &heur, &ret_cnt) == CUBLAS_STATUS_SUCCESS && ret_cnt > 0) {
                st = p_matmul(handle, cached_op, &alpha, w_nk, a_desc, x_bmk, b_desc, &beta,
                              y_bmn, c_desc, y_bmn, c_desc, &heur.algo, ws, ws_bytes, stream);
            }
        }
        return (st == CUBLAS_STATUS_SUCCESS);
    }

    bool matmul_bf16_f32(
        const __nv_bfloat16* w_nk, const __nv_bfloat16* x_mk, float* y_mn,
        uint32_t M, uint32_t N, uint32_t K, float alpha, float beta, cudaStream_t stream) const
    {
        return matmul_bf16_f32_batched(w_nk, x_mk, y_mn, 1u, M, N, K, alpha, beta, stream);
    }
};

struct AudioLinWeight {
    const __nv_bfloat16* d_bf16 = nullptr;
    const float*         d_f32  = nullptr;
};

} // namespace bloodengine::spark::audio

struct CudaConfLayer {
    float *nff1_w, *nff1_b;
    bloodengine::spark::audio::AudioLinWeight ff1_w1, ff1_w2;
    float *natt_w, *natt_b;
    bloodengine::spark::audio::AudioLinWeight q_w, k_w, v_w, pos_w, o_w;
    float *bu, *bv;
    float *nconv_w, *nconv_b;
    bloodengine::spark::audio::AudioLinWeight pw1_w, pw2_w;
    float *dw_w, *bn_sc, *bn_sh;
    float *nff2_w, *nff2_b;
    bloodengine::spark::audio::AudioLinWeight ff2_w1, ff2_w2;
    float *nout_w, *nout_b;
};

#ifndef BE_AUDIO_NO_MAIN
namespace {

static uint32_t audio_ulp_diff_f32(float a, float b) noexcept {
    if (a == b) return 0u;
    uint32_t ua = 0u, ub = 0u;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    auto ordered = [](uint32_t u) noexcept -> uint32_t {
        return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
    };
    const uint32_t oa = ordered(ua), ob = ordered(ub);
    return (oa > ob) ? (oa - ob) : (ob - oa);
}

static void audio_fill_det(std::vector<float>& v, uint64_t seed, float scale) {
    uint64_t s = seed ? seed : 0x51A7F00DULL;
    for (float& x : v) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        const int32_t iv = static_cast<int32_t>((s >> 33u) & 0xFFFFu) - 32768;
        x = static_cast<float>(iv) * (scale / 32768.0f);
    }
}

static double audio_median3(double a, double b, double c) noexcept {
    if (a > b) std::swap(a, b);
    if (b > c) std::swap(b, c);
    if (a > b) std::swap(a, b);
    return b;
}

static int run_audio_self_test(const cudaDeviceProp& prop, bool audio_pdl_on, bool allow_graph) {
    using namespace bloodengine::spark::audio;
    AudioCublasLt lt;
    lt.init();
    BeAudioGraphCache graph_cache;
    graph_cache.init();

    std::vector<void*> allocs;
    auto d_alloc_bytes = [&](size_t bytes) -> void* {
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess || !p) {
            fprintf(stderr, "AUDIO_SELF_TEST cudaMalloc failed (%zu bytes)\n", bytes);
            exit(1);
        }
        allocs.push_back(p);
        return p;
    };
    auto up_f32_vec = [&](const std::vector<float>& h) -> float* {
        float* d = reinterpret_cast<float*>(d_alloc_bytes(h.size() * sizeof(float)));
        cudaMemcpy(d, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice);
        return d;
    };
    auto up_lin_vec = [&](const std::vector<float>& h) -> AudioLinWeight {
        AudioLinWeight w{};
        if (lt.ok) {
            std::vector<__nv_bfloat16> bf(h.size());
            for (size_t i = 0; i < h.size(); ++i) bf[i] = bloodengine::cuda_math::f32_to_bf16_rn_exact(h[i]);
            __nv_bfloat16* d = reinterpret_cast<__nv_bfloat16*>(d_alloc_bytes(bf.size() * sizeof(__nv_bfloat16)));
            cudaMemcpy(d, bf.data(), bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
            w.d_bf16 = d;
        } else {
            w.d_f32 = up_f32_vec(h);
        }
        return w;
    };

    bool all_ok = true;

    /* ---- Part A: Odd-shape (T=137) CPU FP64 Exact Reference Verification ---- */
    {
        const uint32_t T_odd = 137u, D_odd = 256u, K_odd = 9u;
        std::vector<float> h_in(T_odd * D_odd), h_dw(D_odd * K_odd), h_sc(D_odd), h_sh(D_odd);
        audio_fill_det(h_in, 101ULL, 1.0f);
        audio_fill_det(h_dw, 102ULL, 0.25f);
        audio_fill_det(h_sc, 103ULL, 0.5f);
        audio_fill_det(h_sh, 104ULL, 0.1f);
        float* d_in  = up_f32_vec(h_in);
        float* d_dw  = up_f32_vec(h_dw);
        float* d_sc  = up_f32_vec(h_sc);
        float* d_sh  = up_f32_vec(h_sh);
        float* d_out = reinterpret_cast<float*>(d_alloc_bytes(T_odd * D_odd * sizeof(float)));
        be_launch_pdl(graph_cache.stream, dim3((D_odd + 255u) / 256u, T_odd, 1u), dim3(256u), 0,
                      audio_pdl_on, k_a_dwconv_bn_silu,
                      static_cast<const float*>(d_in), static_cast<const float*>(d_dw),
                      static_cast<const float*>(d_sc), static_cast<const float*>(d_sh),
                      d_out, T_odd, D_odd, K_odd, 1u);
        cudaStreamSynchronize(graph_cache.stream);
        std::vector<float> h_got(T_odd * D_odd);
        cudaMemcpy(h_got.data(), d_out, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost);

        double max_abs_dw = 0.0;
        const int pad = static_cast<int>(K_odd >> 1u);
        for (uint32_t t = 0u; t < T_odd; ++t) {
            for (uint32_t d = 0u; d < D_odd; ++d) {
                double acc = 0.0;
                for (uint32_t k = 0u; k < K_odd; ++k) {
                    const int ti = static_cast<int>(t) + static_cast<int>(k) - pad;
                    if (ti >= 0 && static_cast<uint32_t>(ti) < T_odd) {
                        acc += static_cast<double>(h_in[static_cast<size_t>(ti) * D_odd + d]) *
                               static_cast<double>(h_dw[static_cast<size_t>(d) * K_odd + k]);
                    }
                }
                const double y = acc * static_cast<double>(h_sc[d]) + static_cast<double>(h_sh[d]);
                const double ref = y / (1.0 + std::exp(-y));
                max_abs_dw = std::max(max_abs_dw, std::fabs(static_cast<double>(h_got[static_cast<size_t>(t) * D_odd + d]) - ref));
            }
        }
        const bool fp64_dw_ok = (max_abs_dw < 1e-5);
        all_ok &= fp64_dw_ok;

        /* Odd-shape T=137 Vocoder ISTFT CPU FP64 Exact Reference */
        const uint32_t n_fft = 20u, hop = 5u, n_bins = (n_fft >> 1u) + 1u;
        const uint32_t T_s = T_odd * hop;
        std::vector<float> h_sp(T_odd * 2u * n_bins);
        audio_fill_det(h_sp, 105ULL, 1.5f);
        float* d_sp  = up_f32_vec(h_sp);
        float* d_pcm = reinterpret_cast<float*>(d_alloc_bytes(T_s * sizeof(float)));
        be_launch_pdl(graph_cache.stream, dim3((T_s + 255u) / 256u, 1u, 1u), dim3(256u), 0,
                      audio_pdl_on, k_a_vocoder_istft_synth_batched,
                      static_cast<const float*>(d_sp), d_pcm, 1u, T_odd, n_fft, hop, T_s);
        cudaStreamSynchronize(graph_cache.stream);
        std::vector<float> h_pcm(T_s);
        cudaMemcpy(h_pcm.data(), d_pcm, T_s * sizeof(float), cudaMemcpyDeviceToHost);

        double max_abs_istft = 0.0;
        constexpr double kTwoPi = 6.28318530717958647692;
        for (uint32_t s = 0u; s < T_s; ++s) {
            const uint32_t f_min = (s + 1u > n_fft) ? ((s - n_fft) / hop + 1u) : 0u;
            const uint32_t f_max = std::min(T_odd, s / hop + 1u);
            double num = 0.0, den = 1e-8;
            for (uint32_t f = f_min; f < f_max; ++f) {
                const int n = static_cast<int>(s) - static_cast<int>(f * hop);
                if (n < 0 || static_cast<uint32_t>(n) >= n_fft) continue;
                const double win = 0.5 - 0.5 * std::cos(kTwoPi * static_cast<double>(n) / static_cast<double>(n_fft));
                const float* row = &h_sp[static_cast<size_t>(f) * 2u * n_bins];
                double fv = 0.0;
                for (uint32_t k = 0u; k < n_bins; ++k) {
                    const double mag = std::exp(std::min(std::max(static_cast<double>(row[k]), -10.0), 4.0));
                    const double ph  = static_cast<double>(row[n_bins + k]);
                    const double ang = ph + kTwoPi * static_cast<double>(k * static_cast<uint32_t>(n)) / static_cast<double>(n_fft);
                    const double mult = (k == 0u || (k + 1u == n_bins && (n_fft & 1u) == 0u)) ? 1.0 : 2.0;
                    fv += mult * mag * std::cos(ang);
                }
                num += (fv / static_cast<double>(n_fft)) * win;
                den += win * win;
            }
            const double ref = std::min(std::max(num / den, -1.0), 1.0);
            max_abs_istft = std::max(max_abs_istft, std::fabs(static_cast<double>(h_pcm[s]) - ref));
        }
        const bool fp64_istft_ok = (max_abs_istft < 5e-4);
        all_ok &= fp64_istft_ok;
        printf("AUDIO_FP64_ODD137 dwconv_max_err=%.2e (%s) istft_max_err=%.2e (%s)\n",
               max_abs_dw, fp64_dw_ok ? "PASS" : "FAIL",
               max_abs_istft, fp64_istft_ok ? "PASS" : "FAIL");
    }

    /* ---- Part B: Parakeet-TDT 24L FastConformer (10.0s audio, T_sub=126) Graph + B=1 vs B=8 0-ULP ---- */
    {
        const uint32_t L = 24u, D = 1024u, FF = 4096u, H = 8u, Hd = 128u, K_conv = 9u, JD = 640u;
        const uint32_t T_mel = 1001u, T1 = 501u, T2 = 251u, T3 = 126u, T_sub = 126u;
        const uint32_t T_rel = 2u * T_sub - 1u;
        const uint32_t B_max = 8u;
        const double audio_sec = 10.0;

        /* Share deterministic layer weights across 24 layers to fit comfortably and exercise full 24L graph */
        std::vector<float> h_c0w(256u * 9u), h_c0b(256u), h_c2w(256u * 9u), h_c2b(256u);
        std::vector<float> h_c3w(256u * 256u), h_c3b(256u), h_subw(D * 4096u), h_subb(D);
        std::vector<float> h_lnw(D, 1.0f), h_lnb(D, 0.0f);
        std::vector<float> h_ff1(FF * D), h_ff2(D * FF), h_dd(D * D), h_pw1(2u * D * D);
        std::vector<float> h_dw(D * K_conv), h_bnsc(D, 0.5f), h_bnsh(D, 0.0f);
        std::vector<float> h_bu(D), h_bv(D), h_jencw(JD * D), h_jencb(JD);
        audio_fill_det(h_c0w, 201ULL, 0.05f); audio_fill_det(h_c0b, 202ULL, 0.01f);
        audio_fill_det(h_c2w, 203ULL, 0.05f); audio_fill_det(h_c2b, 204ULL, 0.01f);
        audio_fill_det(h_c3w, 205ULL, 0.03f); audio_fill_det(h_c3b, 206ULL, 0.01f);
        audio_fill_det(h_subw, 207ULL, 0.02f); audio_fill_det(h_subb, 208ULL, 0.01f);
        audio_fill_det(h_ff1, 209ULL, 0.02f); audio_fill_det(h_ff2, 210ULL, 0.02f);
        audio_fill_det(h_dd, 211ULL, 0.02f);  audio_fill_det(h_pw1, 212ULL, 0.02f);
        audio_fill_det(h_dw, 213ULL, 0.05f);  audio_fill_det(h_bu, 214ULL, 0.05f);
        audio_fill_det(h_bv, 215ULL, 0.05f);  audio_fill_det(h_jencw, 216ULL, 0.02f);
        audio_fill_det(h_jencb, 217ULL, 0.01f);

        float *c0_w = up_f32_vec(h_c0w), *c0_b = up_f32_vec(h_c0b);
        float *c2_w = up_f32_vec(h_c2w), *c2_b = up_f32_vec(h_c2b);
        float *c3_w = up_f32_vec(h_c3w), *c3_b = up_f32_vec(h_c3b);
        AudioLinWeight sub_w  = up_lin_vec(h_subw); float* sub_b  = up_f32_vec(h_subb);
        AudioLinWeight jenc_w = up_lin_vec(h_jencw); float* jenc_b = up_f32_vec(h_jencb);
        float *ln_w = up_f32_vec(h_lnw), *ln_b = up_f32_vec(h_lnb);
        AudioLinWeight ff1_w = up_lin_vec(h_ff1), ff2_w = up_lin_vec(h_ff2);
        AudioLinWeight dd_w  = up_lin_vec(h_dd),  pw1_w = up_lin_vec(h_pw1);
        float *dw_w = up_f32_vec(h_dw), *bn_sc = up_f32_vec(h_bnsc), *bn_sh = up_f32_vec(h_bnsh);
        float *bu = up_f32_vec(h_bu), *bv = up_f32_vec(h_bv);

        std::vector<float> h_mel_slot(static_cast<size_t>(T_mel) * 128u);
        audio_fill_det(h_mel_slot, 301ULL, 0.5f);
        std::vector<float> h_mel_batch(static_cast<size_t>(B_max) * T_mel * 128u);
        for (uint32_t b = 0u; b < B_max; ++b) {
            if (b == 0u || b == B_max - 1u) {
                std::memcpy(&h_mel_batch[static_cast<size_t>(b) * T_mel * 128u],
                            h_mel_slot.data(), h_mel_slot.size() * sizeof(float));
            } else {
                std::vector<float> alt(h_mel_slot.size());
                audio_fill_det(alt, 400ULL + b, 0.5f);
                std::memcpy(&h_mel_batch[static_cast<size_t>(b) * T_mel * 128u],
                            alt.data(), alt.size() * sizeof(float));
            }
        }
        std::vector<float> h_pos(static_cast<size_t>(T_rel) * D);
        audio_fill_det(h_pos, 302ULL, 0.5f);

        float* d_mel  = up_f32_vec(h_mel_batch);
        float* d_pos  = up_f32_vec(h_pos);
        float* d_s1   = reinterpret_cast<float*>(d_alloc_bytes(static_cast<size_t>(B_max) * T1 * 64u * 256u * sizeof(float)));
        float* d_s2   = reinterpret_cast<float*>(d_alloc_bytes(static_cast<size_t>(B_max) * T1 * 64u * 256u * sizeof(float)));
        float* d_x    = reinterpret_cast<float*>(d_alloc_bytes(static_cast<size_t>(B_max) * T3 * D * sizeof(float)));
        float* d_norm = reinterpret_cast<float*>(d_alloc_bytes(static_cast<size_t>(B_max) * T3 * D * sizeof(float)));
        float* d_ff   = reinterpret_cast<float*>(d_alloc_bytes(static_cast<size_t>(B_max) * T3 * FF * sizeof(float)));
        float* d_q    = reinterpret_cast<float*>(d_alloc_bytes(static_cast<size_t>(B_max) * T3 * D * sizeof(float)));
        float* d_k    = reinterpret_cast<float*>(d_alloc_bytes(static_cast<size_t>(B_max) * T3 * D * sizeof(float)));
        float* d_v    = reinterpret_cast<float*>(d_alloc_bytes(static_cast<size_t>(B_max) * T3 * D * sizeof(float)));
        float* d_r    = reinterpret_cast<float*>(d_alloc_bytes(static_cast<size_t>(T_rel) * D * sizeof(float)));
        float* d_att  = reinterpret_cast<float*>(d_alloc_bytes(static_cast<size_t>(B_max) * T3 * D * sizeof(float)));
        float* d_jenc = reinterpret_cast<float*>(d_alloc_bytes(static_cast<size_t>(B_max) * T_sub * JD * sizeof(float)));
        __nv_bfloat16* d_x_bf16 = nullptr;
        __nv_bfloat16* d_pos_bf16 = nullptr;
        if (lt.ok) {
            const size_t xbf = std::max(static_cast<size_t>(B_max) * T3 * FF, static_cast<size_t>(T_rel) * D);
            d_x_bf16   = reinterpret_cast<__nv_bfloat16*>(d_alloc_bytes(xbf * sizeof(__nv_bfloat16)));
            d_pos_bf16 = reinterpret_cast<__nv_bfloat16*>(d_alloc_bytes(static_cast<size_t>(T_rel) * D * sizeof(__nv_bfloat16)));
            const size_t pn = static_cast<size_t>(T_rel) * D;
            be_launch_pdl(graph_cache.stream, dim3(static_cast<uint32_t>(((pn >> 2u) + 255ULL) / 256ULL)), dim3(256u), 0,
                          audio_pdl_on, k_a_f32_to_bf16, static_cast<const float*>(d_pos), d_pos_bf16, pn);
            cudaStreamSynchronize(graph_cache.stream);
        }

        auto run_conformer = [&](const BeAudioBatchPlan& plan, cudaStream_t st) {
            const uint32_t B = plan.batch_size;
            const uint32_t BT = B * T_sub;
            auto to_bf = [&](const float* src, __nv_bfloat16* dst, size_t n) {
                const size_t work = ((n & 3u) == 0u) ? (n >> 2u) : n;
                be_launch_pdl(st, dim3(static_cast<uint32_t>((work + 255ULL) / 256ULL)), dim3(256u), 0,
                              audio_pdl_on, k_a_f32_to_bf16, src, dst, n);
            };
            auto lin_b = [&](const AudioLinWeight& w, const float* bb, const float* xb, const __nv_bfloat16* xbf,
                             float* yb, uint32_t B_eff, uint32_t M_slot, uint32_t N, uint32_t K, uint32_t act, float rsc) {
                const uint32_t M_tot = B_eff * M_slot;
                const bool can_lt = lt.ok && w.d_bf16 != nullptr && M_slot >= 4u && ((K & 7u) == 0u) && ((N & 3u) == 0u) &&
                                    !(rsc > 0.0f && (bb != nullptr || act != 0u));
                if (can_lt) {
                    const __nv_bfloat16* xin = xbf;
                    if (!xin) { to_bf(xb, d_x_bf16, static_cast<size_t>(M_tot) * K); xin = d_x_bf16; }
                    const float alpha = (rsc > 0.0f) ? rsc : 1.0f;
                    const float beta  = (rsc > 0.0f) ? 1.0f : 0.0f;
                    if (lt.matmul_bf16_f32_batched(w.d_bf16, xin, yb, B_eff, M_slot, N, K, alpha, beta, st)) {
                        if (bb != nullptr || act != 0u) {
                            const size_t tot = static_cast<size_t>(M_tot) * N;
                            const size_t work = ((N & 3u) == 0u) ? (tot >> 2u) : tot;
                            be_launch_pdl(st, dim3(static_cast<uint32_t>((work + 255ULL) / 256ULL)), dim3(256u), 0,
                                          audio_pdl_on, k_a_bias_silu_f32, yb, bb, M_tot, N, act);
                        }
                        return;
                    }
                }
                be_launch_pdl(st, dim3((N + 3u) / 4u, (M_tot + 7u) / 8u, 1u), dim3(128u), 0, audio_pdl_on,
                              k_a_linear_f32, w.d_f32, bb, xb, yb, M_tot, N, K, act, rsc);
            };

            be_launch_pdl(st, dim3(256u / 32u, 64u / 4u, B * T1), dim3(32u, 4u, 1u), 0, audio_pdl_on,
                          k_a_conv2d_k3s2, static_cast<const float*>(d_mel), static_cast<const float*>(c0_w),
                          static_cast<const float*>(c0_b), d_s1, T_mel, 128u, 1u, T1, 64u, 256u, 0u, 1u, B);
            be_launch_pdl(st, dim3(256u / 32u, 32u / 4u, B * T2), dim3(32u, 4u, 1u), 0, audio_pdl_on,
                          k_a_conv2d_k3s2, static_cast<const float*>(d_s1), static_cast<const float*>(c2_w),
                          static_cast<const float*>(c2_b), d_s2, T1, 64u, 256u, T2, 32u, 256u, 1u, 0u, B);
            be_launch_pdl(st, dim3(256u / 32u, 32u / 4u, B * T2), dim3(32u, 4u, 1u), 0, audio_pdl_on,
                          k_a_pw2d_relu, static_cast<const float*>(d_s2), static_cast<const float*>(c3_w),
                          static_cast<const float*>(c3_b), d_s1, T2, 32u, 256u, 0u, B);
            be_launch_pdl(st, dim3(256u / 32u, 16u / 4u, B * T3), dim3(32u, 4u, 1u), 0, audio_pdl_on,
                          k_a_conv2d_k3s2, static_cast<const float*>(d_s1), static_cast<const float*>(c2_w),
                          static_cast<const float*>(c2_b), d_s2, T2, 32u, 256u, T3, 16u, 256u, 1u, 0u, B);
            be_launch_pdl(st, dim3(256u / 32u, 16u / 4u, B * T3), dim3(32u, 4u, 1u), 0, audio_pdl_on,
                          k_a_pw2d_relu, static_cast<const float*>(d_s2), static_cast<const float*>(c3_w),
                          static_cast<const float*>(c3_b), d_s1, T3, 16u, 256u, 1u, B);
            lin_b(sub_w, sub_b, d_s1, nullptr, d_x, B, T_sub, D, 4096u, 0u, 0.0f);

            float *cur_x = d_x, *cur_n = d_norm;
            for (uint32_t li = 0u; li < L; ++li) {
                be_launch_pdl(st, dim3(BT), dim3(256u), 0, audio_pdl_on, k_a_layernorm,
                              static_cast<const float*>(cur_x), static_cast<const float*>(ln_w),
                              static_cast<const float*>(ln_b), cur_n, BT, D, 1e-5f);
                lin_b(ff1_w, nullptr, cur_n, nullptr, d_ff,  B, T_sub, FF, D, 1u, 0.0f);
                lin_b(ff2_w, nullptr, d_ff,  nullptr, cur_x, B, T_sub, D, FF, 0u, 0.5f);

                be_launch_pdl(st, dim3(BT), dim3(256u), 0, audio_pdl_on, k_a_layernorm,
                              static_cast<const float*>(cur_x), static_cast<const float*>(ln_w),
                              static_cast<const float*>(ln_b), cur_n, BT, D, 1e-5f);
                const __nv_bfloat16* n_bf = nullptr;
                if (lt.ok) { to_bf(cur_n, d_x_bf16, static_cast<size_t>(BT) * D); n_bf = d_x_bf16; }
                lin_b(dd_w, nullptr, cur_n, n_bf,       d_q, B,  T_sub, D, D, 0u, 0.0f);
                lin_b(dd_w, nullptr, cur_n, n_bf,       d_k, B,  T_sub, D, D, 0u, 0.0f);
                lin_b(dd_w, nullptr, cur_n, n_bf,       d_v, B,  T_sub, D, D, 0u, 0.0f);
                lin_b(dd_w, nullptr, d_pos, d_pos_bf16, d_r, 1u, T_rel, D, D, 0u, 0.0f);
                be_launch_pdl(st, dim3(H, T_sub, B), dim3(32u), 0, audio_pdl_on, k_a_relpos_sdpa,
                              static_cast<const float*>(d_q), static_cast<const float*>(d_k),
                              static_cast<const float*>(d_v), static_cast<const float*>(d_r),
                              static_cast<const float*>(bu), static_cast<const float*>(bv),
                              d_att, T_sub, H, Hd, 1.0f / sqrtf(static_cast<float>(Hd)), B);
                lin_b(dd_w, nullptr, d_att, nullptr, cur_x, B, T_sub, D, D, 0u, 1.0f);

                be_launch_pdl(st, dim3(BT), dim3(256u), 0, audio_pdl_on, k_a_layernorm,
                              static_cast<const float*>(cur_x), static_cast<const float*>(ln_w),
                              static_cast<const float*>(ln_b), cur_n, BT, D, 1e-5f);
                lin_b(pw1_w, nullptr, cur_n, nullptr, d_ff, B, T_sub, 2u * D, D, 0u, 0.0f);
                be_launch_pdl(st, dim3(static_cast<uint32_t>((static_cast<size_t>(BT) * D + 255ULL) / 256ULL)),
                              dim3(256u), 0, audio_pdl_on, k_a_glu, static_cast<const float*>(d_ff), d_q, BT, D);
                be_launch_pdl(st, dim3((D + 255u) / 256u, T_sub, B), dim3(256u), 0, audio_pdl_on,
                              k_a_dwconv_bn_silu, static_cast<const float*>(d_q),
                              static_cast<const float*>(dw_w), static_cast<const float*>(bn_sc),
                              static_cast<const float*>(bn_sh), d_att, T_sub, D, K_conv, B);
                lin_b(dd_w, nullptr, d_att, nullptr, cur_x, B, T_sub, D, D, 0u, 1.0f);

                be_launch_pdl(st, dim3(BT), dim3(256u), 0, audio_pdl_on, k_a_layernorm,
                              static_cast<const float*>(cur_x), static_cast<const float*>(ln_w),
                              static_cast<const float*>(ln_b), cur_n, BT, D, 1e-5f);
                lin_b(ff1_w, nullptr, cur_n, nullptr, d_ff,  B, T_sub, FF, D, 1u, 0.0f);
                lin_b(ff2_w, nullptr, d_ff,  nullptr, cur_x, B, T_sub, D, FF, 0u, 0.5f);
                be_launch_pdl(st, dim3(BT), dim3(256u), 0, audio_pdl_on, k_a_layernorm,
                              static_cast<const float*>(cur_x), static_cast<const float*>(ln_w),
                              static_cast<const float*>(ln_b), cur_n, BT, D, 1e-5f);
                std::swap(cur_x, cur_n);
            }
            lin_b(jenc_w, jenc_b, cur_x, nullptr, d_jenc, B, T_sub, JD, D, 0u, 0.0f);
        };

        BeAudioBatchPlan plan1{}, plan8{};
        plan1.configure_conformer(1u, T_mel, T_mel, T_sub);
        plan8.configure_conformer(B_max, T_mel, T_mel, T_sub);
        const BeAudioGraphKey key1{0u, 1u, plan1.frame_bucket, (static_cast<uint64_t>(T_mel) << 32u) | T_sub};
        const BeAudioGraphKey key8{0u, B_max, plan8.frame_bucket, (static_cast<uint64_t>(T_mel) << 32u) | T_sub};

        /* 1. B=1 Eager (warmup + 3 probes) */
        run_conformer(plan1, graph_cache.stream);
        cudaStreamSynchronize(graph_cache.stream);
        double t_e1[3]{};
        for (int p = 0; p < 3; ++p) {
            auto t0 = std::chrono::steady_clock::now();
            run_conformer(plan1, graph_cache.stream);
            cudaStreamSynchronize(graph_cache.stream);
            t_e1[p] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        std::vector<float> h_ref1(static_cast<size_t>(T_sub) * JD);
        cudaMemcpy(h_ref1.data(), d_jenc, h_ref1.size() * sizeof(float), cudaMemcpyDeviceToHost);

        /* 2. B=1 CUDA Graph (capture/warmup + 3 probes) */
        bool g1_ok = graph_cache.run_or_capture(key1, allow_graph, [&](cudaStream_t st) { run_conformer(plan1, st); });
        cudaStreamSynchronize(graph_cache.stream);
        double t_g1[3]{};
        for (int p = 0; p < 3; ++p) {
            auto t0 = std::chrono::steady_clock::now();
            g1_ok &= graph_cache.run_or_capture(key1, allow_graph, [&](cudaStream_t st) { run_conformer(plan1, st); });
            cudaStreamSynchronize(graph_cache.stream);
            t_g1[p] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        std::vector<float> h_g1(static_cast<size_t>(T_sub) * JD);
        cudaMemcpy(h_g1.data(), d_jenc, h_g1.size() * sizeof(float), cudaMemcpyDeviceToHost);

        /* 3. B=8 Batched CUDA Graph (capture/warmup + 3 probes) */
        bool g8_ok = graph_cache.run_or_capture(key8, allow_graph, [&](cudaStream_t st) { run_conformer(plan8, st); });
        cudaStreamSynchronize(graph_cache.stream);
        double t_g8[3]{};
        for (int p = 0; p < 3; ++p) {
            auto t0 = std::chrono::steady_clock::now();
            g8_ok &= graph_cache.run_or_capture(key8, allow_graph, [&](cudaStream_t st) { run_conformer(plan8, st); });
            cudaStreamSynchronize(graph_cache.stream);
            t_g8[p] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        std::vector<float> h_g8(static_cast<size_t>(B_max) * T_sub * JD);
        cudaMemcpy(h_g8.data(), d_jenc, h_g8.size() * sizeof(float), cudaMemcpyDeviceToHost);

        uint32_t ulp_g1 = 0u, ulp_b8_s0 = 0u, ulp_b8_s7 = 0u;
        bool finite_ok = true;
        const size_t slot_n = static_cast<size_t>(T_sub) * JD;
        for (size_t i = 0; i < slot_n; ++i) {
            finite_ok &= std::isfinite(h_ref1[i]) && std::isfinite(h_g1[i]) && std::isfinite(h_g8[i]);
            ulp_g1    = std::max(ulp_g1,    audio_ulp_diff_f32(h_ref1[i], h_g1[i]));
            ulp_b8_s0 = std::max(ulp_b8_s0, audio_ulp_diff_f32(h_ref1[i], h_g8[i]));
            ulp_b8_s7 = std::max(ulp_b8_s7, audio_ulp_diff_f32(h_ref1[i], h_g8[(B_max - 1u) * slot_n + i]));
        }
        const double med_e1 = audio_median3(t_e1[0], t_e1[1], t_e1[2]);
        const double med_g1 = audio_median3(t_g1[0], t_g1[1], t_g1[2]);
        const double med_g8 = audio_median3(t_g8[0], t_g8[1], t_g8[2]);
        const bool conf_ok = g1_ok && g8_ok && finite_ok && (ulp_g1 == 0u) && (ulp_b8_s0 == 0u) && (ulp_b8_s7 == 0u);
        all_ok &= conf_ok;
        printf("AUDIO_CONFORMER_TEST status=%s device=%s L=%u audio=%.1fs B1_eager=%.2fms(%.1fx) B1_graph=%.2fms(%.1fx) B8_graph=%.2fms(agg=%.1fx) ulp_g1=%u ulp_b8_s0=%u ulp_b8_s7=%u lt_hits=%llu\n",
               conf_ok ? "PASS" : "FAIL", prop.name, L, audio_sec,
               med_e1, audio_sec * 1000.0 / med_e1,
               med_g1, audio_sec * 1000.0 / med_g1,
               med_g8, B_max * audio_sec * 1000.0 / med_g8,
               ulp_g1, ulp_b8_s0, ulp_b8_s7,
               static_cast<unsigned long long>(lt.cache_hits));
    }

    /* ---- Part C: Kokoro-82M ISTFTNet TTS Vocoder (10.0s @ 24kHz) Graph + B=1 vs B=8 0-ULP ---- */
    {
        /* Realistic Kokoro-82M vocoder dimensions: 400 acoustic frames -> 10x -> 6x -> 24000 frames -> hop=5 -> 120,000 samples (5.0s @ 24kHz) */
        const uint32_t T0 = 400u, S1 = 10u, S2 = 6u;
        const uint32_t T1 = T0 * S1;        /* 4000 */
        const uint32_t T2 = T1 * S2;        /* 24000 */
        const uint32_t C0 = 512u, C1 = 256u, C2 = 128u;
        const uint32_t n_fft = 20u, hop = 5u, n_bins = (n_fft >> 1u) + 1u; /* 11 bins -> 22 spec channels */
        const uint32_t T_samples = T2 * hop; /* 120,000 samples = 5.0s @ 24 kHz */
        const double voc_audio_sec = static_cast<double>(T_samples) / 24000.0;
        const uint32_t B_max = 8u;

        std::vector<float> h_u1w(C1 * C0), h_u1b(C1), h_u2w(C2 * C1), h_u2b(C2);
        std::vector<float> h_dw1(C1 * 7u), h_db1(C1), h_sa1(C1, 1.0f);
        std::vector<float> h_dw2(C2 * 7u), h_db2(C2), h_sa2(C2, 1.0f);
        std::vector<float> h_spw(2u * n_bins * C2), h_spb(2u * n_bins);
        audio_fill_det(h_u1w, 501ULL, 0.04f); audio_fill_det(h_u1b, 502ULL, 0.01f);
        audio_fill_det(h_u2w, 503ULL, 0.04f); audio_fill_det(h_u2b, 504ULL, 0.01f);
        audio_fill_det(h_dw1, 505ULL, 0.06f); audio_fill_det(h_db1, 506ULL, 0.01f);
        audio_fill_det(h_dw2, 507ULL, 0.06f); audio_fill_det(h_db2, 508ULL, 0.01f);
        audio_fill_det(h_spw, 509ULL, 0.04f); audio_fill_det(h_spb, 510ULL, 0.01f);

        float *u1_w = up_f32_vec(h_u1w), *u1_b = up_f32_vec(h_u1b);
        float *u2_w = up_f32_vec(h_u2w), *u2_b = up_f32_vec(h_u2b);
        float *dw1  = up_f32_vec(h_dw1), *db1  = up_f32_vec(h_db1), *sa1 = up_f32_vec(h_sa1);
        float *dw2  = up_f32_vec(h_dw2), *db2  = up_f32_vec(h_db2), *sa2 = up_f32_vec(h_sa2);
        float *sp_w = up_f32_vec(h_spw), *sp_b = up_f32_vec(h_spb);

        std::vector<float> h_in0(static_cast<size_t>(T0) * C0);
        audio_fill_det(h_in0, 601ULL, 0.5f);
        std::vector<float> h_in_batch(static_cast<size_t>(B_max) * T0 * C0);
        for (uint32_t b = 0u; b < B_max; ++b) {
            if (b == 0u || b == B_max - 1u) {
                std::memcpy(&h_in_batch[static_cast<size_t>(b) * T0 * C0], h_in0.data(), h_in0.size() * sizeof(float));
            } else {
                std::vector<float> alt(h_in0.size());
                audio_fill_det(alt, 700ULL + b, 0.5f);
                std::memcpy(&h_in_batch[static_cast<size_t>(b) * T0 * C0], alt.data(), alt.size() * sizeof(float));
            }
        }
        float* d_in   = up_f32_vec(h_in_batch);
        float* d_h1   = reinterpret_cast<float*>(d_alloc_bytes(static_cast<size_t>(B_max) * T1 * C1 * sizeof(float)));
        float* d_h1r  = reinterpret_cast<float*>(d_alloc_bytes(static_cast<size_t>(B_max) * T1 * C1 * sizeof(float)));
        float* d_h2   = reinterpret_cast<float*>(d_alloc_bytes(static_cast<size_t>(B_max) * T2 * C2 * sizeof(float)));
        float* d_h2r  = reinterpret_cast<float*>(d_alloc_bytes(static_cast<size_t>(B_max) * T2 * C2 * sizeof(float)));
        float* d_spec = reinterpret_cast<float*>(d_alloc_bytes(static_cast<size_t>(B_max) * T2 * (2u * n_bins) * sizeof(float)));
        float* d_pcm  = reinterpret_cast<float*>(d_alloc_bytes(static_cast<size_t>(B_max) * T_samples * sizeof(float)));

        auto run_vocoder = [&](const BeAudioBatchPlan& plan, cudaStream_t st) {
            const uint32_t B = plan.batch_size;
            /* Stage 1: 10x upsample + 3 dilated Snake1D ResBlocks (d=1,3,5) */
            be_launch_pdl(st, dim3((C1 + 3u) / 4u, T1, B), dim3(128u), 0, audio_pdl_on,
                          k_a_vocoder_upsample_proj_batched,
                          static_cast<const float*>(d_in), static_cast<const float*>(u1_w),
                          static_cast<const float*>(u1_b), d_h1, B, T0, C0, C1, S1);
            for (uint32_t dil : {1u, 3u, 5u}) {
                be_launch_pdl(st, dim3((C1 + 255u) / 256u, T1, B), dim3(256u), 0, audio_pdl_on,
                              k_a_vocoder_snake_conv1d_batched,
                              static_cast<const float*>(d_h1), static_cast<const float*>(dw1),
                              static_cast<const float*>(db1), static_cast<const float*>(sa1),
                              static_cast<const float*>(d_h1), d_h1r, B, T1, C1, 7u, dil);
                std::swap(d_h1, d_h1r);
            }
            /* Stage 2: 6x upsample + 3 dilated Snake1D ResBlocks (d=1,3,5) */
            be_launch_pdl(st, dim3((C2 + 3u) / 4u, T2, B), dim3(128u), 0, audio_pdl_on,
                          k_a_vocoder_upsample_proj_batched,
                          static_cast<const float*>(d_h1), static_cast<const float*>(u2_w),
                          static_cast<const float*>(u2_b), d_h2, B, T1, C1, C2, S2);
            for (uint32_t dil : {1u, 3u, 5u}) {
                be_launch_pdl(st, dim3((C2 + 255u) / 256u, T2, B), dim3(256u), 0, audio_pdl_on,
                              k_a_vocoder_snake_conv1d_batched,
                              static_cast<const float*>(d_h2), static_cast<const float*>(dw2),
                              static_cast<const float*>(db2), static_cast<const float*>(sa2),
                              static_cast<const float*>(d_h2), d_h2r, B, T2, C2, 7u, dil);
                std::swap(d_h2, d_h2r);
            }
            /* Stage 3: Mag/Phase projection + Deterministic Zero-Atomic ISTFT Overlap-Add */
            be_launch_pdl(st, dim3(((2u * n_bins) + 3u) / 4u, (B * T2 + 7u) / 8u, 1u), dim3(128u), 0, audio_pdl_on,
                          k_a_linear_f32, static_cast<const float*>(sp_w), static_cast<const float*>(sp_b),
                          static_cast<const float*>(d_h2), d_spec, B * T2, 2u * n_bins, C2, 0u, 0.0f);
            be_launch_pdl(st, dim3((T_samples + 255u) / 256u, B, 1u), dim3(256u), 0, audio_pdl_on,
                          k_a_vocoder_istft_synth_batched,
                          static_cast<const float*>(d_spec), d_pcm, B, T2, n_fft, hop, T_samples);
        };

        BeAudioBatchPlan vp1{}, vp8{};
        vp1.configure_vocoder(1u, T0);
        vp8.configure_vocoder(B_max, T0);
        const BeAudioGraphKey vk1{1u, 1u, vp1.frame_bucket, (static_cast<uint64_t>(T0) << 32u) | T_samples};
        const BeAudioGraphKey vk8{1u, B_max, vp8.frame_bucket, (static_cast<uint64_t>(T0) << 32u) | T_samples};

        run_vocoder(vp1, graph_cache.stream);
        cudaStreamSynchronize(graph_cache.stream);
        double vt_e1[3]{};
        for (int p = 0; p < 3; ++p) {
            auto t0 = std::chrono::steady_clock::now();
            run_vocoder(vp1, graph_cache.stream);
            cudaStreamSynchronize(graph_cache.stream);
            vt_e1[p] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        std::vector<float> h_vref1(T_samples);
        cudaMemcpy(h_vref1.data(), d_pcm, T_samples * sizeof(float), cudaMemcpyDeviceToHost);

        bool vg1_ok = graph_cache.run_or_capture(vk1, allow_graph, [&](cudaStream_t st) { run_vocoder(vp1, st); });
        cudaStreamSynchronize(graph_cache.stream);
        double vt_g1[3]{};
        for (int p = 0; p < 3; ++p) {
            auto t0 = std::chrono::steady_clock::now();
            vg1_ok &= graph_cache.run_or_capture(vk1, allow_graph, [&](cudaStream_t st) { run_vocoder(vp1, st); });
            cudaStreamSynchronize(graph_cache.stream);
            vt_g1[p] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        std::vector<float> h_vg1(T_samples);
        cudaMemcpy(h_vg1.data(), d_pcm, T_samples * sizeof(float), cudaMemcpyDeviceToHost);

        bool vg8_ok = graph_cache.run_or_capture(vk8, allow_graph, [&](cudaStream_t st) { run_vocoder(vp8, st); });
        cudaStreamSynchronize(graph_cache.stream);
        double vt_g8[3]{};
        for (int p = 0; p < 3; ++p) {
            auto t0 = std::chrono::steady_clock::now();
            vg8_ok &= graph_cache.run_or_capture(vk8, allow_graph, [&](cudaStream_t st) { run_vocoder(vp8, st); });
            cudaStreamSynchronize(graph_cache.stream);
            vt_g8[p] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        std::vector<float> h_vg8(static_cast<size_t>(B_max) * T_samples);
        cudaMemcpy(h_vg8.data(), d_pcm, h_vg8.size() * sizeof(float), cudaMemcpyDeviceToHost);

        uint32_t vulp_g1 = 0u, vulp_b8_s0 = 0u, vulp_b8_s7 = 0u;
        bool vfin = true;
        for (size_t i = 0; i < T_samples; ++i) {
            vfin &= std::isfinite(h_vref1[i]) && std::isfinite(h_vg1[i]) && std::isfinite(h_vg8[i]);
            vulp_g1    = std::max(vulp_g1,    audio_ulp_diff_f32(h_vref1[i], h_vg1[i]));
            vulp_b8_s0 = std::max(vulp_b8_s0, audio_ulp_diff_f32(h_vref1[i], h_vg8[i]));
            vulp_b8_s7 = std::max(vulp_b8_s7, audio_ulp_diff_f32(h_vref1[i], h_vg8[(B_max - 1u) * T_samples + i]));
        }
        const double vmed_e1 = audio_median3(vt_e1[0], vt_e1[1], vt_e1[2]);
        const double vmed_g1 = audio_median3(vt_g1[0], vt_g1[1], vt_g1[2]);
        const double vmed_g8 = audio_median3(vt_g8[0], vt_g8[1], vt_g8[2]);
        const bool voc_ok = vg1_ok && vg8_ok && vfin && (vulp_g1 == 0u) && (vulp_b8_s0 == 0u) && (vulp_b8_s7 == 0u);
        all_ok &= voc_ok;
        printf("AUDIO_KOKORO_VOCODER_TEST status=%s device=%s audio=%.1fs@24kHz B1_eager=%.2fms(%.1fx) B1_graph=%.2fms(%.1fx) B8_graph=%.2fms(agg=%.1fx) ulp_g1=%u ulp_b8_s0=%u ulp_b8_s7=%u graphs_cap=%llu graphs_hits=%llu\n",
               voc_ok ? "PASS" : "FAIL", prop.name, voc_audio_sec,
               vmed_e1, voc_audio_sec * 1000.0 / vmed_e1,
               vmed_g1, voc_audio_sec * 1000.0 / vmed_g1,
               vmed_g8, B_max * voc_audio_sec * 1000.0 / vmed_g8,
               vulp_g1, vulp_b8_s0, vulp_b8_s7,
               static_cast<unsigned long long>(graph_cache.captures),
               static_cast<unsigned long long>(graph_cache.hits));
    }

    for (void* p : allocs) cudaFree(p);
    printf("AUDIO_SELF_TEST status=%s\n", all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 1;
}

} // anonymous namespace

int main(int argc, char** argv) {
    using namespace bloodengine::spark::audio;
    std::string model_dir, wav_path;
    bool self_test = false;
    bool allow_graph = true;
    uint32_t batch_size = 1u;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--wav" && i + 1 < argc) wav_path = argv[++i];
        else if (a == "--batch" && i + 1 < argc) batch_size = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (a == "--no-graph") allow_graph = false;
        else if (a == "--self-test") self_test = true;
    }

    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    const bool audio_pdl_on = audio_pdl_enabled(prop);

    if (self_test) {
        return run_audio_self_test(prop, audio_pdl_on, allow_graph);
    }

    if (model_dir.empty() || wav_path.empty()) {
        fprintf(stderr, "Usage: %s --model <parakeet-dir> --wav <16khz.wav> [--batch 1..16] [--no-graph] | --self-test\n", argv[0]);
        return 2;
    }
    if (batch_size < 1u) batch_size = 1u;
    if (batch_size > BeAudioBatchPlan::kMaxSlots) batch_size = BeAudioBatchPlan::kMaxSlots;

    BeAudioGraphCache graph_cache;
    graph_cache.init();
    AudioCublasLt lt;
    lt.init();

    auto t_ld0 = std::chrono::steady_clock::now();
    BeAudioSafetensors st;
    if (!st.open(model_dir + "/model.safetensors")) { fprintf(stderr, "Cannot open model.safetensors\n"); return 1; }
    uint64_t wt_bytes = 0;
    std::vector<void*> allocs;
    auto up_f32 = [&](const std::string& name) -> float* {
        std::vector<float> v;
        if (!st.read_f32(name, v)) { fprintf(stderr, "Missing tensor: %s\n", name.c_str()); exit(1); }
        float* d = nullptr;
        cudaMalloc(&d, v.size() * 4);
        cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice);
        allocs.push_back(d);
        wt_bytes += v.size() * 4;
        return d;
    };
    auto up_lin = [&](const std::string& name) -> AudioLinWeight {
        std::vector<float> v;
        if (!st.read_f32(name, v)) { fprintf(stderr, "Missing tensor: %s\n", name.c_str()); exit(1); }
        AudioLinWeight w{};
        if (lt.ok) {
            std::vector<__nv_bfloat16> bf(v.size());
            for (size_t i = 0; i < v.size(); ++i) {
                bf[i] = bloodengine::cuda_math::f32_to_bf16_rn_exact(v[i]);
            }
            __nv_bfloat16* d = nullptr;
            cudaMalloc(&d, bf.size() * sizeof(__nv_bfloat16));
            cudaMemcpy(d, bf.data(), bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
            allocs.push_back(d);
            wt_bytes += bf.size() * sizeof(__nv_bfloat16);
            w.d_bf16 = d;
        } else {
            float* d = nullptr;
            cudaMalloc(&d, v.size() * 4);
            cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice);
            allocs.push_back(d);
            wt_bytes += v.size() * 4;
            w.d_f32 = d;
        }
        return w;
    };

    float *c0_w = up_f32("encoder.pre_encode.conv.0.weight"), *c0_b = up_f32("encoder.pre_encode.conv.0.bias");
    float *c2_w = up_f32("encoder.pre_encode.conv.2.weight"), *c2_b = up_f32("encoder.pre_encode.conv.2.bias");
    float *c3_w = up_f32("encoder.pre_encode.conv.3.weight"), *c3_b = up_f32("encoder.pre_encode.conv.3.bias");
    float *c5_w = up_f32("encoder.pre_encode.conv.5.weight"), *c5_b = up_f32("encoder.pre_encode.conv.5.bias");
    float *c6_w = up_f32("encoder.pre_encode.conv.6.weight"), *c6_b = up_f32("encoder.pre_encode.conv.6.bias");
    AudioLinWeight sub_w = up_lin("encoder.pre_encode.out.weight");
    float *sub_b = up_f32("encoder.pre_encode.out.bias");
    AudioLinWeight jenc_w = up_lin("joint.enc.weight");
    float *jenc_b = up_f32("joint.enc.bias");

    const uint32_t L = 24, D = 1024, FF = 4096, H = 8, Hd = 128, K_conv = 9, JD = 640;
    std::vector<CudaConfLayer> layers(L);
    for (uint32_t i = 0; i < L; ++i) {
        std::string lp = "encoder.layers." + std::to_string(i);
        auto& ly = layers[i];
        ly.nff1_w = up_f32(lp + ".norm_feed_forward1.weight"); ly.nff1_b = up_f32(lp + ".norm_feed_forward1.bias");
        ly.ff1_w1 = up_lin(lp + ".feed_forward1.linear1.weight"); ly.ff1_w2 = up_lin(lp + ".feed_forward1.linear2.weight");
        ly.natt_w = up_f32(lp + ".norm_self_att.weight"); ly.natt_b = up_f32(lp + ".norm_self_att.bias");
        ly.q_w = up_lin(lp + ".self_attn.linear_q.weight"); ly.k_w = up_lin(lp + ".self_attn.linear_k.weight");
        ly.v_w = up_lin(lp + ".self_attn.linear_v.weight"); ly.pos_w = up_lin(lp + ".self_attn.linear_pos.weight");
        ly.o_w = up_lin(lp + ".self_attn.linear_out.weight");
        ly.bu = up_f32(lp + ".self_attn.pos_bias_u"); ly.bv = up_f32(lp + ".self_attn.pos_bias_v");
        ly.nconv_w = up_f32(lp + ".norm_conv.weight"); ly.nconv_b = up_f32(lp + ".norm_conv.bias");
        ly.pw1_w = up_lin(lp + ".conv.pointwise_conv1.weight"); ly.dw_w = up_f32(lp + ".conv.depthwise_conv.weight");
        ly.pw2_w = up_lin(lp + ".conv.pointwise_conv2.weight");

        std::vector<float> bnw, bnb, bnm, bnv, sc(D), sh(D);
        st.read_f32(lp + ".conv.batch_norm.weight", bnw); st.read_f32(lp + ".conv.batch_norm.bias", bnb);
        st.read_f32(lp + ".conv.batch_norm.running_mean", bnm); st.read_f32(lp + ".conv.batch_norm.running_var", bnv);
        for (uint32_t d = 0; d < D; ++d) {
            float inv = 1.0f / sqrtf(bnv[d] + 1e-5f);
            sc[d] = bnw[d] * inv;
            sh[d] = bnb[d] - bnm[d] * sc[d];
        }
        cudaMalloc(&ly.bn_sc, D * 4); cudaMemcpy(ly.bn_sc, sc.data(), D * 4, cudaMemcpyHostToDevice); allocs.push_back(ly.bn_sc);
        cudaMalloc(&ly.bn_sh, D * 4); cudaMemcpy(ly.bn_sh, sh.data(), D * 4, cudaMemcpyHostToDevice); allocs.push_back(ly.bn_sh);

        ly.nff2_w = up_f32(lp + ".norm_feed_forward2.weight"); ly.nff2_b = up_f32(lp + ".norm_feed_forward2.bias");
        ly.ff2_w1 = up_lin(lp + ".feed_forward2.linear1.weight"); ly.ff2_w2 = up_lin(lp + ".feed_forward2.linear2.weight");
        ly.nout_w = up_f32(lp + ".norm_out.weight"); ly.nout_b = up_f32(lp + ".norm_out.bias");
    }
    BeParakeetTdtDecoder tdt;
    if (!tdt.load(st)) { fprintf(stderr, "Failed loading TDT decoder\n"); return 1; }
    auto vocab = be_parakeet_load_vocab(model_dir);
    double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ld0).count();

    BeWavAudio wav;
    if (!be_load_wav_16k(wav_path, wav)) { fprintf(stderr, "Failed loading WAV %s\n", wav_path.c_str()); return 1; }
    double audio_sec = static_cast<double>(wav.pcm.size()) / 16000.0;

    auto t_run0 = std::chrono::steady_clock::now();
    uint32_t T_mel = 0, T_valid = 0;
    std::vector<float> mel;
    be_parakeet_slaney_mel128(wav.pcm, T_mel, T_valid, mel);

    uint32_t T1 = (T_mel + 1u) / 2u, T2 = (T1 + 1u) / 2u, T3 = (T2 + 1u) / 2u;
    uint32_t valid_sub = (T_valid > 0u) ? ((T_valid - 1u) / 8u + 1u) : T3;
    if (valid_sub > T3) valid_sub = T3;
    uint32_t T_rel = 2u * valid_sub - 1u;

    std::vector<float> pos_emb(static_cast<size_t>(T_rel) * D);
    for (uint32_t r = 0; r < T_rel; ++r) {
        float pos = static_cast<float>(static_cast<int>(valid_sub) - 1 - static_cast<int>(r));
        for (uint32_t p = 0; p < (D >> 1u); ++p) {
            float inv_f = powf(10000.0f, -static_cast<float>(2u * p) / static_cast<float>(D));
            pos_emb[static_cast<size_t>(r) * D + 2u * p]      = sinf(pos * inv_f);
            pos_emb[static_cast<size_t>(r) * D + 2u * p + 1u] = cosf(pos * inv_f);
        }
    }

    BeAudioBatchPlan batch_plan{};
    batch_plan.configure_conformer(batch_size, T_mel, T_valid, valid_sub);
    const uint32_t B = batch_plan.batch_size;
    const uint32_t BT_sub = B * valid_sub;

    auto d_alloc = [&](size_t bytes) -> float* {
        float* p = nullptr; cudaMalloc(&p, bytes); allocs.push_back(p); return p;
    };
    float *d_mel = d_alloc(static_cast<size_t>(B) * mel.size() * 4), *d_pos = d_alloc(pos_emb.size() * 4);
    for (uint32_t bi = 0u; bi < B; ++bi) {
        cudaMemcpy(d_mel + static_cast<size_t>(bi) * mel.size(), mel.data(), mel.size() * 4, cudaMemcpyHostToDevice);
    }
    cudaMemcpy(d_pos, pos_emb.data(), pos_emb.size() * 4, cudaMemcpyHostToDevice);
    float *d_s1 = d_alloc(static_cast<size_t>(B) * T1 * 64u * 256u * 4);
    float *d_s2 = d_alloc(static_cast<size_t>(B) * T1 * 64u * 256u * 4);
    float *d_x = d_alloc(static_cast<size_t>(B) * T3 * D * 4), *d_norm = d_alloc(static_cast<size_t>(B) * T3 * D * 4);
    float *d_ff = d_alloc(static_cast<size_t>(B) * T3 * FF * 4);
    float *d_q = d_alloc(static_cast<size_t>(B) * T3 * D * 4), *d_k = d_alloc(static_cast<size_t>(B) * T3 * D * 4);
    float *d_v = d_alloc(static_cast<size_t>(B) * T3 * D * 4), *d_r = d_alloc(static_cast<size_t>(T_rel) * D * 4);
    float *d_att = d_alloc(static_cast<size_t>(B) * T3 * D * 4);
    float *d_jenc = d_alloc(static_cast<size_t>(B) * valid_sub * JD * 4);

    const size_t x_bf16_elems = std::max(static_cast<size_t>(B) * T3 * FF, static_cast<size_t>(T_rel) * D);
    __nv_bfloat16* d_x_bf16 = nullptr;
    __nv_bfloat16* d_pos_bf16 = nullptr;
    float* d_w_fallback = nullptr;
    if (lt.ok) {
        cudaMalloc(&d_x_bf16, x_bf16_elems * sizeof(__nv_bfloat16));
        allocs.push_back(d_x_bf16);
        cudaMalloc(&d_pos_bf16, static_cast<size_t>(T_rel) * D * sizeof(__nv_bfloat16));
        allocs.push_back(d_pos_bf16);
    }

    auto run_encoder_body = [&](cudaStream_t stream) {
        auto to_bf16 = [&](const float* src, __nv_bfloat16* dst, size_t n) {
            const size_t work = ((n & 3u) == 0u) ? (n >> 2u) : n;
            be_launch_pdl(stream, dim3(static_cast<uint32_t>((work + 255ULL) / 256ULL)), dim3(256u), 0,
                          audio_pdl_on, k_a_f32_to_bf16, src, dst, n);
        };
        if (lt.ok) {
            to_bf16(d_pos, d_pos_bf16, static_cast<size_t>(T_rel) * D);
        }

        auto run_c2d = [&](const float* inb, const float* wb, const float* bb, float* outb,
                           uint32_t ti, uint32_t wi, uint32_t ci, uint32_t to, uint32_t wo, uint32_t co, uint32_t dw, uint32_t rl) {
            dim3 blk(32u, 4u, 1u);
            dim3 grd((co + 31u) / 32u, (wo + 3u) / 4u, B * to);
            be_launch_pdl(stream, grd, blk, 0, audio_pdl_on, k_a_conv2d_k3s2,
                          inb, wb, bb, outb, ti, wi, ci, to, wo, co, dw, rl, B);
        };
        auto run_pw2 = [&](const float* inb, const float* wb, const float* bb, float* outb, uint32_t T, uint32_t W, uint32_t tr) {
            dim3 blk(32u, 4u, 1u);
            dim3 grd(256u / 32u, (W + 3u) / 4u, B * T);
            be_launch_pdl(stream, grd, blk, 0, audio_pdl_on, k_a_pw2d_relu,
                          inb, wb, bb, outb, T, W, 256u, tr, B);
        };
        auto run_lin_bf16_in = [&](const AudioLinWeight& w, const float* bb, const float* xb_f32,
                                   const __nv_bfloat16* xb_bf16, float* yb,
                                   uint32_t B_eff, uint32_t M_slot, uint32_t N, uint32_t K, uint32_t act, float rsc) {
            const uint32_t M = B_eff * M_slot;
            const bool can_lt = lt.ok && w.d_bf16 != nullptr && M_slot >= 4u && ((K & 7u) == 0u) && ((N & 3u) == 0u) &&
                                !(rsc > 0.0f && (bb != nullptr || act != 0u));
            if (can_lt) {
                const __nv_bfloat16* x_in = xb_bf16;
                if (!x_in) {
                    to_bf16(xb_f32, d_x_bf16, static_cast<size_t>(M) * K);
                    x_in = d_x_bf16;
                }
                const float alpha = (rsc > 0.0f) ? rsc : 1.0f;
                const float beta  = (rsc > 0.0f) ? 1.0f : 0.0f;
                if (lt.matmul_bf16_f32_batched(w.d_bf16, x_in, yb, B_eff, M_slot, N, K, alpha, beta, stream)) {
                    if (bb != nullptr || act != 0u) {
                        const size_t tot = static_cast<size_t>(M) * N;
                        const size_t work = ((N & 3u) == 0u) ? (tot >> 2u) : tot;
                        be_launch_pdl(stream, dim3(static_cast<uint32_t>((work + 255ULL) / 256ULL)), dim3(256u), 0,
                                      audio_pdl_on, k_a_bias_silu_f32, yb, bb, M, N, act);
                    }
                    return;
                }
            }
            const float* wf = w.d_f32;
            if (!wf && w.d_bf16 != nullptr) {
                if (!d_w_fallback) {
                    cudaMalloc(&d_w_fallback, static_cast<size_t>(FF) * D * sizeof(float));
                    allocs.push_back(d_w_fallback);
                }
                const size_t wn = static_cast<size_t>(N) * K;
                be_launch_pdl(stream, dim3(static_cast<uint32_t>((wn + 255ULL) / 256ULL)), dim3(256u), 0,
                              audio_pdl_on, k_a_bf16_to_f32, w.d_bf16, d_w_fallback, wn);
                wf = d_w_fallback;
            }
            be_launch_pdl(stream, dim3((N + 3u) / 4u, (M + 7u) / 8u, 1u), dim3(128u), 0, audio_pdl_on,
                          k_a_linear_f32, wf, bb, xb_f32, yb, M, N, K, act, rsc);
        };
        auto run_lin = [&](const AudioLinWeight& w, const float* bb, const float* xb, float* yb,
                           uint32_t M_slot, uint32_t N, uint32_t K, uint32_t act, float rsc) {
            run_lin_bf16_in(w, bb, xb, nullptr, yb, B, M_slot, N, K, act, rsc);
        };
        auto run_ln = [&](const float* xb, const float* wb, const float* bb, float* yb, uint32_t M) {
            be_launch_pdl(stream, dim3(M), dim3(256u), 0, audio_pdl_on,
                          k_a_layernorm, xb, wb, bb, yb, M, D, 1e-5f);
        };

        run_c2d(d_mel, c0_w, c0_b, d_s1, T_mel, 128u, 1u, T1, 64u, 256u, 0u, 1u);
        run_c2d(d_s1,  c2_w, c2_b, d_s2, T1, 64u, 256u, T2, 32u, 256u, 1u, 0u);
        run_pw2(d_s2,  c3_w, c3_b, d_s1, T2, 32u, 0u);
        run_c2d(d_s1,  c5_w, c5_b, d_s2, T2, 32u, 256u, T3, 16u, 256u, 1u, 0u);
        run_pw2(d_s2,  c6_w, c6_b, d_s1, T3, 16u, 1u);
        run_lin(sub_w, sub_b, d_s1, d_x, valid_sub, D, 4096u, 0u, 0.0f);

        float *cur_x = d_x, *cur_norm = d_norm;
        for (uint32_t li = 0; li < L; ++li) {
            const auto& ly = layers[li];
            run_ln(cur_x, ly.nff1_w, ly.nff1_b, cur_norm, BT_sub);
            run_lin(ly.ff1_w1, nullptr, cur_norm, d_ff,  valid_sub, FF, D, 1u, 0.0f);
            run_lin(ly.ff1_w2, nullptr, d_ff,     cur_x, valid_sub, D, FF, 0u, 0.5f);

            run_ln(cur_x, ly.natt_w, ly.natt_b, cur_norm, BT_sub);
            const __nv_bfloat16* norm_bf16 = nullptr;
            if (lt.ok && valid_sub >= 4u) {
                to_bf16(cur_norm, d_x_bf16, static_cast<size_t>(BT_sub) * D);
                norm_bf16 = d_x_bf16;
            }
            run_lin_bf16_in(ly.q_w,   nullptr, cur_norm, norm_bf16,  d_q, B,  valid_sub, D, D, 0u, 0.0f);
            run_lin_bf16_in(ly.k_w,   nullptr, cur_norm, norm_bf16,  d_k, B,  valid_sub, D, D, 0u, 0.0f);
            run_lin_bf16_in(ly.v_w,   nullptr, cur_norm, norm_bf16,  d_v, B,  valid_sub, D, D, 0u, 0.0f);
            run_lin_bf16_in(ly.pos_w, nullptr, d_pos,    d_pos_bf16, d_r, 1u, T_rel,     D, D, 0u, 0.0f);
            be_launch_pdl(stream, dim3(H, valid_sub, B), dim3(32u), 0, audio_pdl_on, k_a_relpos_sdpa,
                          static_cast<const float*>(d_q), static_cast<const float*>(d_k),
                          static_cast<const float*>(d_v), static_cast<const float*>(d_r),
                          static_cast<const float*>(ly.bu), static_cast<const float*>(ly.bv),
                          d_att, valid_sub, H, Hd, 1.0f / sqrtf(static_cast<float>(Hd)), B);
            run_lin(ly.o_w, nullptr, d_att, cur_x, valid_sub, D, D, 0u, 1.0f);

            run_ln(cur_x, ly.nconv_w, ly.nconv_b, cur_norm, BT_sub);
            run_lin(ly.pw1_w, nullptr, cur_norm, d_ff, valid_sub, 2u * D, D, 0u, 0.0f);
            be_launch_pdl(stream, dim3(static_cast<uint32_t>((static_cast<size_t>(BT_sub) * D + 255ULL) / 256ULL)),
                          dim3(256u), 0, audio_pdl_on, k_a_glu,
                          static_cast<const float*>(d_ff), d_q, BT_sub, D);
            be_launch_pdl(stream, dim3((D + 255u) / 256u, valid_sub, B), dim3(256u), 0, audio_pdl_on,
                          k_a_dwconv_bn_silu, static_cast<const float*>(d_q),
                          static_cast<const float*>(ly.dw_w), static_cast<const float*>(ly.bn_sc),
                          static_cast<const float*>(ly.bn_sh), d_att, valid_sub, D, K_conv, B);
            run_lin(ly.pw2_w, nullptr, d_att, cur_x, valid_sub, D, D, 0u, 1.0f);

            run_ln(cur_x, ly.nff2_w, ly.nff2_b, cur_norm, BT_sub);
            run_lin(ly.ff2_w1, nullptr, cur_norm, d_ff,  valid_sub, FF, D, 1u, 0.0f);
            run_lin(ly.ff2_w2, nullptr, d_ff,     cur_x, valid_sub, D, FF, 0u, 0.5f);
            run_ln(cur_x, ly.nout_w, ly.nout_b, cur_norm, BT_sub);
            std::swap(cur_x, cur_norm);
        }

        run_lin(jenc_w, jenc_b, cur_x, d_jenc, valid_sub, JD, D, 0u, 0.0f);
    };

    const BeAudioGraphKey gkey{0u, B, batch_plan.frame_bucket, (static_cast<uint64_t>(T_mel) << 32u) | valid_sub};
    graph_cache.run_or_capture(gkey, allow_graph, run_encoder_body);
    cudaStreamSynchronize(graph_cache.stream);
    double enc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_run0).count();

    auto t_dec0 = std::chrono::steady_clock::now();
    std::vector<float> h_jenc(static_cast<size_t>(valid_sub) * JD);
    cudaMemcpy(h_jenc.data(), d_jenc, h_jenc.size() * 4, cudaMemcpyDeviceToHost);
    auto tok_ids = tdt.decode(h_jenc.data(), valid_sub);
    double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count();
    double tot_ms = enc_ms + dec_ms;
    std::string text = be_parakeet_detokenize(vocab, tok_ids);

    printf("CUDA_PARAKEET_TDT device=%s wt=%.2fGB load=%.1fms audio=%.2fs mel=%u sub=%u enc=%.2fms tdt=%.2fms total=%.2fms rtfx=%.1fx toks=%zu\n",
           prop.name, static_cast<double>(wt_bytes) / (1024.0 * 1024.0 * 1024.0), load_ms,
           audio_sec, T_valid, valid_sub, enc_ms, dec_ms, tot_ms,
           (tot_ms > 0.0 ? (audio_sec * 1000.0 / tot_ms) : 0.0), tok_ids.size());
    printf("AUDIO_TOKENS=");
    for (size_t i = 0; i < tok_ids.size(); ++i) printf("%s%u", i ? "," : "", tok_ids[i]);
    printf("\nTRANSCRIPT=%s\n", text.c_str());

    for (void* p : allocs) cudaFree(p);
    return 0;
}
#endif /* BE_AUDIO_NO_MAIN */

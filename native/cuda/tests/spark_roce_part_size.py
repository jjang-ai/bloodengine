#!/usr/bin/env python3
"""CPU check that a Spark's part of a shared sum fits its buffer with 2, 3 and 4 Sparks (Mistral 5, Kimi K3.1,
GLM-5.4).

The engine's own functions run with stand-ins for CUDA and the link. The stand-ins refuse a write past a buffer and add
up what the other Sparks hold, so the sums are compared with FP64. Odd sizes have to take the plain way.
"""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

SPARK = Path(__file__).resolve().parents[1] / "spark"


def cut(name: str, start: str, end: str) -> str:
    text = (SPARK / name).read_text()
    i = text.index(start)
    return text[i:text.index(end, i)]


m5 = cut("spark_frontier_mistral5.cuh", "    bool ensure_roce_staging(", "    /* Fused 1-launch PDL")
m5 += cut("spark_frontier_mistral5.cuh", "    bool m5_combine_rs4_mxfp8(", "    bool m5_allreduce_f32(")
k31 = cut("spark_frontier_kimi31.cuh", "    bool k31_combine_rs4_mxfp8(", "    inline void k31_rt_linear(")
k31_alloc = cut("spark_frontier_kimi31.cuh", "        if (tp_ws >= 3u) {\n            const size_t shard_cap", "        {\n            const auto wp_cfg")
k31_chunk = cut("spark_frontier_kimi31.cuh", "static constexpr size_t kRoceRelayFreeChunk", "\n")
glm = cut("spark_frontier_glm54.cuh", "    bool glm54_reduce_scatter_bf16_fp8_ag(", "    /* Fused 1-launch PDL")
glm += cut("spark_frontier_glm54.cuh", "    bool glm54_combine_rs4_mxfp8(", "    /* Wave 23/28 Switchless")
glm_alloc = cut("spark_frontier_glm54.cuh", "        if (tp_ws >= 3u) {\n            const size_t shard_cap", "        {\n            const auto wp_cfg")
glm_chunk = cut("spark_frontier_glm54.cuh", "static constexpr size_t kRoceRelayFreeChunk", "\n")

CPP = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <vector>
using __nv_bfloat16 = uint16_t;
struct be_engine { void* roce; void* stream; uint32_t cur_launches = 0; };
struct dim3 { dim3(unsigned) {} };
enum { cudaSuccess = 0 };
static std::map<const char*, size_t> sizes;
static uint32_t g_ws;
static size_t g_parts;
template <class T> static int cudaMalloc(T** p, size_t n) { *p = static_cast<T*>(std::malloc(n)); sizes[reinterpret_cast<const char*>(*p)] = n; return 0; }
static void cudaFree(void* p) { sizes.erase(static_cast<const char*>(p)); std::free(p); }
static void fits(const void* p, size_t bytes, const char* what) {
    auto it = sizes.find(static_cast<const char*>(p));
    if (it != sizes.end() && it->second < bytes) {
        std::printf("FAIL %u Sparks: %s needs %zu bytes, the buffer has %zu\n", g_ws, what, bytes, it->second);
        std::exit(1);
    }
}
static __nv_bfloat16 to_bf16(double v) { /* nearest, ties to even */
    const float f = static_cast<float>(v);
    uint32_t u; std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u);
}
static float from_bf16(__nv_bfloat16 b) { const uint32_t u = static_cast<uint32_t>(b) << 16u; float f; std::memcpy(&f, &u, 4); return f; }
/* What Spark r holds at place i. */
static float held(uint32_t r, size_t i) { return static_cast<float>((i * 2654435761u + r * 40503u) % 20011u) / 977.0f - 10.0f; }
static uint32_t g_rank;
static size_t g_off; /* the piece of the sum the link is at */
static double others(size_t i) {
    double t = 0.0;
    for (uint32_t r = 0u; r < g_ws; ++r) if (r != g_rank) t += from_bf16(to_bf16(held(r, i)));
    return t;
}
static int be_roce_reduce_scatter_mxfp8(void*, const void* in, void* out, size_t n, void*) {
    const size_t part = n / g_ws;
    fits(in, n * 2u, "the whole"); fits(out, part * 2u, "a part"); g_parts++;
    for (size_t i = 0u, at = g_rank * part; i < part; ++i, ++at) {
        static_cast<__nv_bfloat16*>(out)[i] = to_bf16(from_bf16(static_cast<const __nv_bfloat16*>(in)[at]) + others(g_off + at));
    }
    return 0;
}
static int gather(const void* in, void* out, size_t n) {
    fits(in, n * 2u, "a part"); fits(out, n * g_ws * 2u, "the whole");
    for (size_t i = 0u; i < n * g_ws; ++i) {
        static_cast<__nv_bfloat16*>(out)[i] = i / n == g_rank ? static_cast<const __nv_bfloat16*>(in)[i % n]
            : to_bf16(from_bf16(to_bf16(held(g_rank, g_off + i))) + others(g_off + i));
    }
    g_off += n * g_ws;
    return 0;
}
static int be_roce_allgather_bf16_relayfree_4(void*, const void* in, void* out, size_t n, void*) { return gather(in, out, n); }
static int be_roce_allgather_bf16_triangle_3(void*, const void* in, void* out, size_t n, void*) { return gather(in, out, n); }
static int be_roce_allgather_fp8(void*, const void* in, void* out, size_t bytes, void*) { return gather(in, out, bytes / 2u); }
static bool check_roce_rc(be_engine*, int rc, const char*) { return rc == 0; }
static uint32_t frontier_pdl_enabled() { return 0u; }
static void k_eng_f32_to_bf16(const float* in, __nv_bfloat16* out, size_t n) {
    fits(out, n * 2u, "the whole");
    for (size_t i = 0u; i < n; ++i) out[i] = to_bf16(in[i]);
}
static void k_eng_bf16_to_f32(const __nv_bfloat16* in, float* out, size_t n) { for (size_t i = 0u; i < n; ++i) out[i] = from_bf16(in[i]); }
static size_t g_plain;
static bool plain_sum(float* d, size_t n) {
    g_plain++;
    for (size_t i = 0u; i < n; ++i) d[i] = static_cast<float>(d[i] + others(i));
    return true;
}
namespace bloodengine { namespace cuda_math { 
template <class F, class... A> void be_launch_pdl(void*, dim3, dim3, unsigned, uint32_t, F f, A... a) { f(a...); }
 }
namespace spark { namespace moe3d { static bool moe3d_stream_is_capturing(void*) { return false; } } } }

struct Mistral {
    uint32_t tp_ws = 1u;
    size_t roce_buf_cap = 0u;
    float* d_roce_shard_f32 = nullptr;
    __nv_bfloat16 *d_roce_shard_bf16 = nullptr, *d_roce_full_bf16 = nullptr;
    bool m5_allreduce_f32(be_engine*, float* d, size_t n, const char*) { return plain_sum(d, n); }
@M5@};
@CHUNK@
struct Kimi {
    uint32_t tp_ws = 1u;
    float* d_roce_rs_f32 = nullptr;
    __nv_bfloat16 *d_roce_ag_loc_bf16 = nullptr, *d_roce_ag_full_bf16 = nullptr;
    void free_gpu() {}
    bool k31_allreduce_f32(be_engine*, float* d, size_t n, const char*) { return plain_sum(d, n); }
    bool load() {
@ALLOC@        return true;
    }
@K31@};
namespace bloodengine { namespace spark { namespace glm54_rt { using cuda_math::be_launch_pdl; } } }
template <class T> static bool glm54_cuda_malloc(T*& p, size_t n) { return cudaMalloc(&p, n * sizeof(T)) == cudaSuccess; }
static uint32_t glm54_pdl_enabled() { return 0u; }
struct Glm {
    @GLMCHUNK@
    uint32_t tp_ws = 1u;
    bool force_fp32_ar = false;
    float* d_roce_rs_f32 = nullptr;
    __nv_bfloat16 *d_roce_ag_loc_bf16 = nullptr, *d_roce_ag_full_bf16 = nullptr;
    void free_gpu() {}
    bool glm54_allreduce_f32(be_engine*, float* d, size_t n, const char*) { return plain_sum(d, n); }
    bool load() {
@GLMALLOC@        return true;
    }
@GLM@};

template <class Run> static void check(const char* who, size_t count, bool has_buffers, Run run) {
    std::vector<float> d(count);
    for (size_t i = 0u; i < count; ++i) d[i] = held(g_rank, i);
    g_off = g_parts = g_plain = 0u;
    const bool even = has_buffers && count % (32u * g_ws) == 0u;
    bool ok = run(d.data()) && (even ? g_parts > 0u && g_plain == 0u : g_parts == 0u && g_plain == 1u);
    for (size_t i = 0u; ok && i < count; ++i) {
        double sum = 0.0, size = 0.0;
        for (uint32_t r = 0u; r < g_ws; ++r) { sum += held(r, i); size += std::fabs(held(r, i)); }
        ok = std::fabs(d[i] - sum) <= size / 128.0 + 1e-6; /* BF16 on the way in and out */
    }
    if (!ok) { std::printf("FAIL %s, %u Sparks, Spark %u, %zu numbers\n", who, g_ws, g_rank, count); std::exit(1); }
}

int main() {
    int link = 0;
    be_engine e{&link, nullptr};
    for (g_ws = 2u; g_ws <= 4u; ++g_ws) {
        for (g_rank = 0u; g_rank < g_ws; ++g_rank) {
            Mistral m; m.tp_ws = g_ws;
            Kimi k; k.tp_ws = g_ws;
            Glm g; g.tp_ws = g_ws;
            if (!k.load() || !g.load()) return 1;
            for (size_t width : {317u, 1025u, 4096u, 6144u}) for (uint32_t rows : {64u, 96u, 137u, 317u, 1025u}) {
                const size_t n = width * rows;
                check("Mistral 5", n, true, [&](float* d) { return m.m5_combine_rs4_mxfp8(&e, d, n, rows, "test"); });
                check("Kimi K3.1", n, g_ws > 2u, [&](float* d) { return k.k31_combine_rs4_mxfp8(&e, d, n, rows, "test"); });
                check("GLM-5.4", n, g_ws > 2u, [&](float* d) { return g.glm54_combine_rs4_mxfp8(&e, d, n, rows, "test"); });
            }
        }
        std::printf("ok %u Sparks\n", g_ws);
    }
}
"""
CPP = CPP.replace("@M5@", m5).replace("@K31@", k31).replace("@ALLOC@", k31_alloc).replace("@CHUNK@", k31_chunk)
CPP = CPP.replace("@GLM@", glm).replace("@GLMALLOC@", glm_alloc).replace("@GLMCHUNK@", glm_chunk)
with TemporaryDirectory() as tmp:
    src, exe = Path(tmp) / "part.cpp", Path(tmp) / "part"
    src.write_text(CPP)
    subprocess.run(["c++", "-std=c++17", "-O2", "-Wall", "-Werror", str(src), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)

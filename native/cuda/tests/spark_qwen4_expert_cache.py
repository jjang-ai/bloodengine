"""Run the real Qwen4 expert cache on the CPU with a mock stream that does its work late, as a GPU does.

Every expert's bytes are unique. After thousands of random passes the address a layer computes from must still
lead to the right expert, wherever the cache has moved it in the meantime. Needs only a C++17 compiler."""
from pathlib import Path
import subprocess
import tempfile

spark = Path(__file__).resolve().parents[1] / "spark"
mock = r"""
#pragma once
#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>
#define __global__
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __grid_constant__
#define __shared__ static
#define BE_PDL_ENTRY()
#define BE_PDL_TAIL()
struct dim3 { uint32_t x, y, z; dim3(uint32_t a = 1, uint32_t b = 1, uint32_t c = 1) : x(a), y(b), z(c) {} };
struct uint3 { uint32_t x, y, z; };
struct uint4 { uint32_t x, y, z, w; };
inline uint3 make_uint3(uint32_t a, uint32_t b, uint32_t c) { return {a, b, c}; }
using std::min;
inline thread_local dim3 threadIdx, blockIdx, gridDim;
inline void atomicAdd(uint32_t* p, uint32_t v) { __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }
struct Barrier { std::mutex m; std::condition_variable c; int in = 0, round = 0;
    void wait() { std::unique_lock<std::mutex> l(m); int r = round; if (++in == 256) { in = 0; ++round; c.notify_all(); } else c.wait(l, [&] { return r != round; }); } };
inline Barrier barrier;
inline void __syncthreads() { barrier.wait(); }

enum cudaError_t { cudaSuccess = 0, cudaErrorNotReady = 1, cudaErrorMemoryAllocation = 2 };
enum { cudaHostAllocDefault, cudaHostAllocMapped, cudaEventDisableTiming, cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost };
/* Work waits here until somebody asks for it. */
struct Stream { std::deque<std::function<void()>> q; uint64_t given = 0, done = 0;
    void add(std::function<void()> f) { q.push_back(std::move(f)); ++given; }
    void run_to(uint64_t n) { while (done < n) { auto f = std::move(q.front()); q.pop_front(); f(); ++done; } } };
using cudaStream_t = Stream*;
struct Event { Stream* s = nullptr; uint64_t at = 0; };
using cudaEvent_t = Event*;
inline size_t g_free = 0, g_ram = SIZE_MAX; /* what the card and the computer have left */
template <class T> cudaError_t cudaMalloc(T** p, size_t n) { *p = static_cast<T*>(std::malloc(n)); return cudaSuccess; }
template <class T> cudaError_t cudaHostAlloc(T** p, size_t n, int) { if (n > g_ram) return cudaErrorMemoryAllocation; g_ram -= n; *p = static_cast<T*>(std::malloc(n)); return cudaSuccess; }
inline cudaError_t cudaFree(const void* p) { std::free(const_cast<void*>(p)); return cudaSuccess; }
inline cudaError_t cudaFreeHost(const void* p) { return cudaFree(p); }
inline cudaError_t cudaHostGetDevicePointer(void** d, void* h, unsigned) { *d = h; return cudaSuccess; }
inline cudaError_t cudaMemGetInfo(size_t* f, size_t* t) { *f = *t = g_free; return cudaSuccess; }
inline cudaError_t cudaMemset(void* p, int v, size_t n) { std::memset(p, v, n); return cudaSuccess; }
inline cudaError_t cudaMemcpyAsync(void* d, const void* s, size_t n, int, cudaStream_t st) { st->add([=] { std::memcpy(d, s, n); }); return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t s) { s->run_to(s->given); return cudaSuccess; }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, int) { *e = new Event; return cudaSuccess; }
inline cudaError_t cudaEventDestroy(cudaEvent_t e) { delete e; return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t s) { e->s = s; e->at = s->given; return cudaSuccess; }
inline cudaError_t cudaEventSynchronize(cudaEvent_t e) { if (e->s) e->s->run_to(e->at); return cudaSuccess; }
inline cudaError_t cudaEventQuery(cudaEvent_t e) { return !e->s || e->s->done >= e->at ? cudaSuccess : cudaErrorNotReady; }

namespace bloodengine::spark::qwen4 {
template <class K, class... A> void q4_launch_pdl(cudaStream_t s, dim3 grid, dim3 block, unsigned, bool, K kernel, A... a) {
    s->add([=] {
        gridDim = grid;
        for (uint32_t y = 0; y < grid.y; ++y) for (uint32_t x = 0; x < grid.x; ++x) {
            auto one = [=](uint32_t t) { gridDim = grid; blockIdx = dim3(x, y, 0); threadIdx = dim3(t, 0, 0); kernel(a...); };
            if (grid.x * grid.y == 1 && sizeof...(A) > 4) { /* the plan: its threads wait for each other */
                std::vector<std::thread> th; for (uint32_t t = 0; t < block.x; ++t) th.emplace_back(one, t);
                for (auto& t : th) t.join();
            } else for (uint32_t t = 0; t < block.x; ++t) one(t);
        }
    });
}
}
"""
test = r"""
#include "cuda_runtime.h"
#include "spark_q4_expert_cache.cuh"
#include <cstdio>
#include <random>
using namespace bloodengine::spark::qwen4;
constexpr uint32_t E = 64, LAYERS = 5, TOP = 8;
static size_t size_of(uint32_t li, uint32_t p) { return 16u * (3u + p * 2u + li); }
static uint8_t byte_of(uint32_t li, uint32_t p, uint32_t e, size_t i) { return static_cast<uint8_t>((li * 7919u + p * 104729u + e * 1299709u + i * 31u) >> (i % 3u)) ^ static_cast<uint8_t>(e); }
static bool right(const uint8_t* a, uint32_t li, uint32_t p, uint32_t e) {
    for (size_t i = 0; i < size_of(li, p); ++i) if (a[i] != byte_of(li, p, e, i)) return false;
    return true;
}
/* The computer runs out of memory at the third layer. */
static bool stops_cleanly() {
    Stream st; Q4ExpertCache c;
    if (!c.init(LAYERS, E)) return false;
    size_t b[3] = {64, 64, 128}; uint8_t* h[3]; const size_t layer = E * 256u;
    g_ram = 2u * layer + 1u;
    const bool ok = c.alloc_layer(0u, b, h) && c.alloc_layer(1u, b, h) && !c.alloc_layer(2u, b, h) && c.host_bytes() == 2u * layer;
    c.close(); g_ram = SIZE_MAX;
    return ok && !c.active() && c.init(LAYERS, E);
}
static bool looks_at_free_ram() {
    const uint64_t gb = 1ull << 30;
    return experts_fit_in_ram(17u * gb, 19u * gb) && !experts_fit_in_ram(17u * gb, 19u * gb - 1u) && !experts_fit_in_ram(17u * gb, 11u * gb) &&
           experts_fit_in_ram(17u * gb, 0u); /* 0: this system doesn't say */
}
int main(int argc, char** argv) {
    if (!looks_at_free_ram()) { std::printf("wrong answer about free memory\n"); return 1; }
    if (!stops_cleanly()) { std::printf("running out of memory isn't handled\n"); return 1; }
    const uint32_t slots = static_cast<uint32_t>(atoi(argv[1])), passes = static_cast<uint32_t>(atoi(argv[2]));
    Stream st; Q4ExpertCache c; std::mt19937 rng(slots + 1u);
    if (!c.init(LAYERS + 1u, E)) return 2; /* one layer is never filled, like a draft layer that isn't there */
    size_t slot = 0;
    for (uint32_t li = 0; li < LAYERS; ++li) {
        size_t b[3], n = 0; uint8_t* h[3];
        for (uint32_t p = 0; p < 3; ++p) { b[p] = size_of(li, p); n = (n + b[p] + 255u) & ~size_t(255u); }
        slot = std::max(slot, n);
        if (!c.alloc_layer(li, b, h)) return 2;
        for (uint32_t p = 0; p < 3; ++p) for (uint32_t e = 0; e < E; ++e) for (size_t i = 0; i < b[p]; ++i) h[p][e * b[p] + i] = byte_of(li, p, e, i);
    }
    uint64_t wrong = 0, looked = 0, counted = 0;
    if (!c.start_in_ram(&st)) return 2;
    g_free = 1000u + slots * slot;
    if (!c.build_pool(1000u, 0u, &st)) return 2;
    if (c.slots() != slots || c.resident() != slots) { std::printf("slots %u resident %u want %u\n", c.slots(), c.resident(), slots); return 1; }
    std::vector<std::vector<int32_t>*> keep;
    for (uint32_t step = 0; step < passes; ++step) {
        const uint32_t M = step % 97u == 0u ? 40u : 1u + rng() % 16u, hot = (step / 120u) * 11u;
        if (!c.tick(M, &st)) return 2;
        for (uint32_t li = 0; li < LAYERS; ++li) {
            auto* ids = new std::vector<int32_t>(M * TOP); keep.push_back(ids);
            /* mostly a few favourites, which change now and then */
            for (auto& id : *ids) id = static_cast<int32_t>((rng() % 8u ? hot + rng() % 12u : rng()) % E);
            counted += ids->size();
            const uint8_t* const* t = M > 16u ? nullptr : c.fetch(li, ids->data(), M * TOP, true, &st);
            if (!t) {
                q4_launch_pdl(&st, dim3((M * TOP + 255u) / 256u), dim3(256u), 0u, true, k_q4_expert_count, static_cast<const int32_t*>(ids->data()), M * TOP, E, c.hist(li));
                t = c.table(li, 0u);
            }
            st.add([=, &wrong, &looked] { for (int32_t id : *ids) for (uint32_t p = 0; p < 3; ++p) { ++looked; wrong += !right(t[p * E + id], li, p, id); } });
        }
        if (rng() % 3u == 0u) st.run_to(st.done + rng() % (st.given - st.done + 1u)); /* the GPU gets somewhere */
    }
    cudaStreamSynchronize(&st);
    uint64_t sum = 0; for (uint32_t li = 0; li < LAYERS; ++li) for (uint32_t e = 0; e < E; ++e) sum += c.hist(li)[e];
    std::printf("slots=%u addresses checked=%llu wrong=%llu, picks counted %llu of %llu, in card memory %.0f%%, moved %llu\n", slots, (unsigned long long)looked,
                (unsigned long long)wrong, (unsigned long long)sum, (unsigned long long)counted, 100.0 * c.hit_rate(), (unsigned long long)c.swaps());
    const bool moves = slots == 0u || slots == LAYERS * E || (c.swaps() > 20u && c.hit_rate() > 1.3 * slots / (LAYERS * E));
    if (!moves) std::printf("the cache doesn't follow the favourites\n");
    c.close(); for (auto* k : keep) delete k;
    return wrong != 0 || sum != counted || !moves;
}
"""
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    (tmp / "cuda_runtime.h").write_text(mock)
    (tmp / "t.cpp").write_text(test)
    subprocess.run(["c++", "-std=c++17", "-O1", "-Wall", "-Wno-unknown-pragmas", "-pthread", "-I", tmp, "-I", spark, tmp / "t.cpp", "-o", tmp / "t"], check=True)
    for slots, passes in ((0, 60), (7, 360), (60, 360), (320, 60)):
        subprocess.run([tmp / "t", str(slots), str(passes)], check=True)
print("PASS")

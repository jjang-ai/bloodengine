/*
 * spark_q4_expert_cache.cuh - Qwen4 GGUF experts in pinned RAM, the busiest ones in card memory.
 *
 * For cards the model doesn't fit on. Every expert keeps a copy in pinned, GPU-mapped RAM. A pool of
 * equal slots in card memory holds the experts that are used most. The kernels find an expert through
 * a table of addresses on the card, so an expert outside the pool is read straight over PCIe: no layer
 * waits for the CPU, and recorded CUDA graphs stay valid while experts move in and out.
 *
 * All copies and table updates go through the engine's stream, so a kernel never sees a slot change.
 *
 * Licensed under the MIT License.
 */
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

namespace bloodengine::spark::qwen4 {

/* Pinned memory can't be swapped out. Without this much left over, Linux may freeze or stop programs. */
inline constexpr uint64_t kExpertRamSpare = 2ull << 30;
inline bool experts_fit_in_ram(uint64_t experts, uint64_t avail) { return avail == 0u || experts + kExpertRamSpare <= avail; }

/* Counts how often each expert of a layer was picked. */
__global__ __launch_bounds__(256, 4) void k_q4_expert_count(
    const int32_t* __restrict__ ids, uint32_t n, uint32_t E, uint32_t* __restrict__ hist)
{
    BE_PDL_ENTRY();
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i < n) {
        const int32_t id = ids[i];
        if (id >= 0 && id < static_cast<int32_t>(E)) atomicAdd(&hist[id], 1u);
    }
    BE_PDL_TAIL();
}

/* Picks out the experts of one layer that are only in RAM and gives each a place in the landing area.
 * `work` gets the address to compute from for every picked expert; `src`, `dst` and `count` tell
 * k_q4_expert_fetch what to copy. More than `cap` missing experts: the rest is read from RAM directly. */
__global__ __launch_bounds__(256) void k_q4_expert_plan(
    const int32_t* __restrict__ ids, uint32_t n, uint32_t E, const uint8_t* const* __restrict__ tab,
    const uint8_t* ram, size_t ram_bytes, uint8_t* land, size_t slot_bytes, uint3 slot_off, uint32_t cap,
    const uint8_t** __restrict__ work, const uint8_t** __restrict__ src, uint8_t** __restrict__ dst,
    uint32_t* __restrict__ count, uint32_t* __restrict__ hist)
{
    __shared__ int32_t s_id[256];
    __shared__ uint32_t s_need[256];
    BE_PDL_ENTRY();
    const uint32_t i = threadIdx.x;
    const int32_t id = i < n ? ids[i] : -1;
    const bool ok = id >= 0 && id < static_cast<int32_t>(E);
    s_id[i] = ok ? id : -1;
    if (ok) atomicAdd(&hist[id], 1u);
    __syncthreads();
    bool first = ok;
    for (uint32_t j = 0u; j < i && first; ++j) first = s_id[j] != id;
    const uint8_t* a = first ? tab[id] : nullptr;
    const bool need = first && a >= ram && a < ram + ram_bytes;
    s_need[i] = need ? 1u : 0u;
    __syncthreads();
    uint32_t rank = 0u;
    for (uint32_t j = 0u; j < i; ++j) rank += s_need[j];
    if (first) {
        const bool copy = need && rank < cap;
        #pragma unroll
        for (uint32_t p = 0u; p < 3u; ++p) {
            const uint8_t* from = tab[p * E + static_cast<uint32_t>(id)];
            uint8_t* to = land + static_cast<size_t>(rank) * slot_bytes + (p == 0u ? slot_off.x : p == 1u ? slot_off.y : slot_off.z);
            if (copy) { src[rank * 3u + p] = from; dst[rank * 3u + p] = to; }
            work[p * E + static_cast<uint32_t>(id)] = copy ? to : from;
        }
    }
    if (i == 255u) *count = min(rank + s_need[255], cap);
    BE_PDL_TAIL();
}

/* One block column per projection of a missing expert. Single 16-byte reads spread over many threads
 * keep the PCIe link full; the compute kernels reach less than half of it. */
__global__ __launch_bounds__(256) void k_q4_expert_fetch(
    const uint8_t* const* __restrict__ src, uint8_t* const* __restrict__ dst,
    const uint32_t* __restrict__ count, uint3 vecs)
{
    BE_PDL_ENTRY();
    const uint32_t p = blockIdx.y % 3u;
    if (blockIdx.y < *count * 3u) {
        const uint4* s = reinterpret_cast<const uint4*>(src[blockIdx.y]);
        uint4* d = reinterpret_cast<uint4*>(dst[blockIdx.y]);
        const uint32_t n = p == 0u ? vecs.x : p == 1u ? vecs.y : vecs.z;
        for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < n; i += gridDim.x * 256u) d[i] = s[i];
    }
    BE_PDL_TAIL();
}

class Q4ExpertCache {
public:
    static constexpr uint32_t kProj = 3u; /* gate, up, down */
    static constexpr uint32_t kLand = 32u; /* missing experts a layer can copy to the card in one pass */

    bool active() const { return !layers_.empty(); }
    uint32_t slots() const { return static_cast<uint32_t>(slot_owner_.size()); }
    uint32_t resident() const { return resident_; }
    uint64_t host_bytes() const { return host_bytes_; }

    /* n_layers counts the draft layers too. */
    bool init(uint32_t n_layers, uint32_t E) {
        close();
        const size_t n = static_cast<size_t>(n_layers) * E;
        if (n == 0u) return false;
        E_ = E;
        layers_.assign(n_layers, Layer{});
        slot_of_.assign(n, -1);
        score_.assign(n, 0.0f);
        seen_.assign(n, 0u);
        tab_bytes_ = n * kProj * sizeof(uint8_t*);
        bool ok = cudaMalloc(&d_tab_, tab_bytes_) == cudaSuccess &&
                  cudaMalloc(&d_hist_, n * sizeof(uint32_t)) == cudaSuccess &&
                  cudaHostAlloc(&h_hist_, n * sizeof(uint32_t), cudaHostAllocDefault) == cudaSuccess &&
                  cudaEventCreateWithFlags(&hist_ev_, cudaEventDisableTiming) == cudaSuccess;
        for (auto& t : tabs_) {
            ok = ok && cudaHostAlloc(&t.h, tab_bytes_, cudaHostAllocDefault) == cudaSuccess &&
                 cudaEventCreateWithFlags(&t.ev, cudaEventDisableTiming) == cudaSuccess;
        }
        if (!ok) { close(); return false; }
        memset(tabs_[0].h, 0, tab_bytes_);
        cudaMemset(d_hist_, 0, n * sizeof(uint32_t));
        return true;
    }

    /* Pinned room for one layer's experts. bytes[p] is the size of ONE expert's projection p. */
    bool alloc_layer(uint32_t li, const size_t bytes[kProj], uint8_t* out_host[kProj]) {
        if (li >= layers_.size()) return false;
        Layer& L = layers_[li];
        size_t total = 0u, slot = 0u;
        for (uint32_t p = 0u; p < kProj; ++p) {
            L.bytes[p] = bytes[p];
            L.host_off[p] = total;
            L.slot_off[p] = slot;
            total = align256(total + bytes[p] * E_);
            slot  = align256(slot + bytes[p]);
        }
        if (cudaHostAlloc(&L.host, total, cudaHostAllocMapped) != cudaSuccess) { L = Layer{}; return false; }
        void* dev = nullptr;
        if (cudaHostGetDevicePointer(&dev, L.host, 0u) != cudaSuccess) {
            cudaFreeHost(L.host);
            L = Layer{};
            return false;
        }
        L.dev = static_cast<uint8_t*>(dev);
        L.total = total;
        host_bytes_ += total;
        slot_bytes_ = std::max(slot_bytes_, slot);
        for (uint32_t p = 0u; p < kProj; ++p) out_host[p] = L.host + L.host_off[p];
        for (uint32_t e = 0u; e < E_; ++e) point(li, e, -1);
        return true;
    }

    const uint8_t* const* table(uint32_t li, uint32_t p) const { return d_tab_ + tab_index(li, p, 0u); }
    uint32_t* hist(uint32_t li) const { return d_hist_ + static_cast<size_t>(li) * E_; }

    /* Lets every expert be read from RAM until the pool is there. */
    bool start_in_ram(cudaStream_t stream) {
        const char* f = std::getenv("BE_Q4_FETCH");
        if (!(f && f[0] == '0') && (cudaMalloc(&d_land_, kLand * slot_bytes_) != cudaSuccess ||
                                    cudaMalloc(&d_work_, kProj * E_ * sizeof(uint8_t*)) != cudaSuccess ||
                                    cudaMalloc(&d_src_, kLand * kProj * sizeof(uint8_t*)) != cudaSuccess ||
                                    cudaMalloc(&d_dst_, kLand * kProj * sizeof(uint8_t*)) != cudaSuccess ||
                                    cudaMalloc(&d_count_, sizeof(uint32_t)) != cudaSuccess)) free_land();
        return upload_table(stream) && cudaStreamSynchronize(stream) == cudaSuccess;
    }

    /* Copies the experts in `ids` that the card doesn't have and returns the table to compute from.
     * Also counts the picks. Null: use table() and count them yourself. All layers share the result. */
    const uint8_t* const* fetch(uint32_t li, const int32_t* d_ids, uint32_t n, bool pdl, cudaStream_t stream) {
        if (!d_count_ || n == 0u || n > 255u || li >= layers_.size() || !layers_[li].host) return nullptr;
        const Layer& L = layers_[li];
        for (size_t b : L.bytes) if (b % 16u) return nullptr;
        auto v3 = [](const size_t x[kProj], size_t d) {
            return make_uint3(static_cast<uint32_t>(x[0] / d), static_cast<uint32_t>(x[1] / d), static_cast<uint32_t>(x[2] / d)); };
        q4_launch_pdl(stream, dim3(1u), dim3(256u), 0u, pdl, k_q4_expert_plan,
                      d_ids, n, E_, table(li, 0u), static_cast<const uint8_t*>(L.dev), L.total, d_land_, slot_bytes_,
                      v3(L.slot_off, 1u), kLand, d_work_, d_src_, d_dst_, d_count_, hist(li));
        q4_launch_pdl(stream, dim3(16u, std::min(n, kLand) * kProj), dim3(256u), 0u, pdl, k_q4_expert_fetch,
                      static_cast<const uint8_t* const*>(d_src_), static_cast<uint8_t* const*>(d_dst_),
                      static_cast<const uint32_t*>(d_count_), v3(L.bytes, 16u));
        return d_work_;
    }

    /* Fills the card's free memory except `reserve` bytes. No pool is fine: everything then comes from RAM. */
    bool build_pool(size_t reserve, size_t max_bytes, cudaStream_t stream) {
        size_t free_b = 0u, total_b = 0u;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return false;
        cudaMemset(d_hist_, 0, seen_.size() * sizeof(uint32_t)); /* trial passes don't count */
        size_t budget = free_b > reserve ? free_b - reserve : 0u;
        if (max_bytes != 0u) budget = std::min(budget, max_bytes);
        size_t used_layers = 0u;
        for (const auto& L : layers_) used_layers += L.host ? 1u : 0u;
        size_t n = slot_bytes_ ? std::min(budget / slot_bytes_, used_layers * E_) : 0u;
        while (n > 0u && cudaMalloc(&d_pool_, n * slot_bytes_) != cudaSuccess) n -= std::max<size_t>(n / 16u, 1u);
        slot_owner_.assign(n, -1);
        /* Nothing is known about the prompt yet: the same number of experts from every layer. */
        for (uint32_t e = 0u, s = 0u; e < E_ && s < n; ++e)
            for (uint32_t li = 0u; li < layers_.size() && s < n; ++li)
                if (layers_[li].host) place(li, e, s++, stream);
        return upload_table(stream) && cudaStreamSynchronize(stream) == cudaSuccess;
    }

    /* Once before each forward pass of M rows. */
    bool tick(uint32_t M, cudaStream_t stream) {
        if (!active() || slot_owner_.empty()) return true;
        const bool after_prompt = prompt_rows_ && M <= 16u;
        if (M > 16u) { prompt_rows_ = true; return true; }
        if (after_prompt) {
            prompt_rows_ = false;
            /* An older copy may still be on its way. Take one that includes the whole prompt. */
            if (hist_pending_ && cudaEventSynchronize(hist_ev_) != cudaSuccess) return false;
            if (!snapshot(stream) || cudaEventSynchronize(hist_ev_) != cudaSuccess) return false;
            hist_pending_ = false;
            return absorb_and_swap(static_cast<uint32_t>(slot_owner_.size()), stream);
        }
        if (++steps_ < every_) return true;
        if (hist_pending_) {
            const cudaError_t q = cudaEventQuery(hist_ev_);
            if (q == cudaErrorNotReady) return true;
            if (q != cudaSuccess) return false;
            hist_pending_ = false;
            if (!absorb_and_swap(max_swaps_, stream)) return false;
        }
        steps_ = 0u;
        return snapshot(stream);
    }

    uint64_t swaps() const { return swaps_; }
    uint64_t hits() const { return hits_; }
    uint64_t picks() const { return picks_; }
    double hit_rate() const { return picks_ ? static_cast<double>(hits_) / static_cast<double>(picks_) : 0.0; }

    void tune(uint32_t every, uint32_t max_swaps, float decay) {
        every_ = std::max(every, 1u); max_swaps_ = max_swaps; decay_ = decay;
    }

    void close() {
        for (auto& L : layers_) if (L.host) cudaFreeHost(L.host);
        layers_.clear();
        free_land();
        if (d_pool_) cudaFree(d_pool_);
        if (d_tab_) cudaFree(d_tab_);
        if (d_hist_) cudaFree(d_hist_);
        if (h_hist_) cudaFreeHost(h_hist_);
        if (hist_ev_) cudaEventDestroy(hist_ev_);
        for (auto& t : tabs_) {
            if (t.h) cudaFreeHost(t.h);
            if (t.ev) cudaEventDestroy(t.ev);
            t = Tab{};
        }
        d_pool_ = nullptr; d_tab_ = nullptr; d_hist_ = nullptr; h_hist_ = nullptr; hist_ev_ = nullptr;
        slot_of_.clear(); slot_owner_.clear(); score_.clear(); seen_.clear();
        slot_bytes_ = 0u; host_bytes_ = 0u; tab_bytes_ = 0u; resident_ = 0u; cur_tab_ = 0u; steps_ = 0u;
        swaps_ = hits_ = picks_ = 0u;
        hist_pending_ = false; prompt_rows_ = false; E_ = 0u;
    }

private:
    struct Layer {
        uint8_t* host = nullptr;
        uint8_t* dev  = nullptr;
        size_t total  = 0u;
        size_t bytes[kProj] = {}, host_off[kProj] = {}, slot_off[kProj] = {};
    };
    struct Tab { const uint8_t** h = nullptr; cudaEvent_t ev = nullptr; };

    void free_land() {
        if (d_land_) cudaFree(d_land_);
        if (d_work_) cudaFree(d_work_);
        if (d_src_) cudaFree(d_src_);
        if (d_dst_) cudaFree(d_dst_);
        if (d_count_) cudaFree(d_count_);
        d_land_ = nullptr; d_work_ = nullptr; d_src_ = nullptr; d_dst_ = nullptr; d_count_ = nullptr;
    }

    static size_t align256(size_t n) { return (n + 255u) & ~static_cast<size_t>(255u); }
    size_t tab_index(uint32_t li, uint32_t p, uint32_t e) const {
        return (static_cast<size_t>(li) * kProj + p) * E_ + e;
    }

    /* slot < 0: read from RAM. Only changes the host copy of the table. */
    void point(uint32_t li, uint32_t e, int32_t slot) {
        const Layer& L = layers_[li];
        for (uint32_t p = 0u; p < kProj; ++p) {
            tabs_[cur_tab_].h[tab_index(li, p, e)] = slot < 0
                ? L.dev + L.host_off[p] + L.bytes[p] * e
                : d_pool_ + static_cast<size_t>(slot) * slot_bytes_ + L.slot_off[p];
        }
    }

    void place(uint32_t li, uint32_t e, uint32_t slot, cudaStream_t stream) {
        const Layer& L = layers_[li];
        uint8_t* dst = d_pool_ + static_cast<size_t>(slot) * slot_bytes_;
        for (uint32_t p = 0u; p < kProj; ++p) {
            cudaMemcpyAsync(dst + L.slot_off[p], L.host + L.host_off[p] + L.bytes[p] * e, L.bytes[p],
                            cudaMemcpyHostToDevice, stream);
        }
        const size_t id = static_cast<size_t>(li) * E_ + e;
        slot_owner_[slot] = static_cast<int32_t>(id);
        slot_of_[id] = static_cast<int32_t>(slot);
        ++resident_;
        point(li, e, static_cast<int32_t>(slot));
    }

    /* The copy reads the host table later, so the next change needs another buffer. */
    bool upload_table(cudaStream_t stream) {
        Tab& t = tabs_[cur_tab_];
        if (cudaMemcpyAsync(d_tab_, t.h, tab_bytes_, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaEventRecord(t.ev, stream) != cudaSuccess) return false;
        const uint32_t next = (cur_tab_ + 1u) % kTabs;
        if (cudaEventSynchronize(tabs_[next].ev) != cudaSuccess) return false;
        memcpy(tabs_[next].h, t.h, tab_bytes_);
        cur_tab_ = next;
        return true;
    }

    bool snapshot(cudaStream_t stream) {
        if (cudaMemcpyAsync(h_hist_, d_hist_, seen_.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaEventRecord(hist_ev_, stream) != cudaSuccess) return false;
        hist_pending_ = true;
        return true;
    }

    bool absorb_and_swap(uint32_t max_swaps, cudaStream_t stream) {
        wanted_.clear();
        for (size_t i = 0u; i < seen_.size(); ++i) {
            const uint32_t now = h_hist_[i], d = now - seen_[i]; /* wraps correctly */
            seen_[i] = now;
            score_[i] = score_[i] * decay_ + static_cast<float>(d);
            picks_ += d;
            if (slot_of_[i] >= 0) hits_ += d;
            else if (score_[i] > 1.0f && layers_[i / E_].host) wanted_.push_back(static_cast<uint32_t>(i));
        }
        if (wanted_.empty() || max_swaps == 0u) return true;
        const size_t n = std::min<size_t>({wanted_.size(), max_swaps, slot_owner_.size()});
        auto hotter = [&](uint32_t a, uint32_t b) { return score_[a] > score_[b]; };
        std::partial_sort(wanted_.begin(), wanted_.begin() + static_cast<std::ptrdiff_t>(n), wanted_.end(), hotter);
        order_.resize(slot_owner_.size());
        for (uint32_t s = 0u; s < order_.size(); ++s) order_[s] = s;
        auto slot_score = [&](uint32_t s) { return slot_owner_[s] < 0 ? -1.0f : score_[static_cast<size_t>(slot_owner_[s])]; };
        std::partial_sort(order_.begin(), order_.begin() + static_cast<std::ptrdiff_t>(n), order_.end(),
                          [&](uint32_t a, uint32_t b) { return slot_score(a) < slot_score(b); });
        uint32_t done = 0u;
        for (; done < n; ++done) {
            const uint32_t id = wanted_[done], s = order_[done];
            if (score_[id] <= slot_score(s) + 1.0f) break;
            if (slot_owner_[s] >= 0) {
                const uint32_t old = static_cast<uint32_t>(slot_owner_[s]);
                slot_of_[old] = -1;
                --resident_;
                point(old / E_, old % E_, -1);
            }
            place(id / E_, id % E_, s, stream);
        }
        swaps_ += done;
        return done == 0u || upload_table(stream);
    }

    static constexpr uint32_t kTabs = 4u;
    std::vector<Layer>    layers_;
    std::vector<int32_t>  slot_of_, slot_owner_;
    std::vector<float>    score_;
    std::vector<uint32_t> seen_, wanted_, order_;
    Tab             tabs_[kTabs]{};
    uint8_t*        d_pool_  = nullptr;
    uint8_t*        d_land_  = nullptr; /* landing area: kLand experts, used by one layer at a time */
    const uint8_t** d_work_  = nullptr;
    const uint8_t** d_src_   = nullptr;
    uint8_t**       d_dst_   = nullptr;
    uint32_t*       d_count_ = nullptr;
    const uint8_t** d_tab_   = nullptr;
    uint32_t*       d_hist_  = nullptr;
    uint32_t*       h_hist_  = nullptr;
    cudaEvent_t     hist_ev_ = nullptr;
    size_t   slot_bytes_ = 0u, host_bytes_ = 0u, tab_bytes_ = 0u;
    uint32_t E_ = 0u, resident_ = 0u, cur_tab_ = 0u, steps_ = 0u;
    uint32_t every_ = 4u, max_swaps_ = 32u;
    float    decay_ = 0.95f;
    uint64_t swaps_ = 0u, hits_ = 0u, picks_ = 0u;
    bool     hist_pending_ = false, prompt_rows_ = false;
};

} // namespace bloodengine::spark::qwen4

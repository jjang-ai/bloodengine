#ifndef BLOODENGINE_EXPERT_PAGER_H
#define BLOODENGINE_EXPERT_PAGER_H

#include "be_metal_ctx.h"
#include "be_safetensors.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace be {

// Policies for Extreme SSD Expert Lookahead (matching be_lyber_api.h / CLI switches)
enum ExpertPrefetchMode : uint32_t {
    EXP_PREFETCH_DEMAND      = 0, // Demand-only sync reads (no hot retention beyond active slot)
    EXP_PREFETCH_HOT_LRU     = 1, // Hot-set LRU cache in bounded budget
    EXP_PREFETCH_L1          = 2, // L+1 predicted async prefetch + hot LRU
    EXP_PREFETCH_ADAPTIVE    = 3, // Adaptive horizon + contiguous coalescing + sweep crossover
    EXP_PREFETCH_SPEC_BRANCH = 4, // Speculative-branch-aware lookahead + adaptive
};

enum ExpertIoBackend : uint32_t {
    EXP_IO_PREAD_NOCACHE = 0, // Aligned pread with F_NOCACHE (no page-cache pollution!)
    EXP_IO_PREAD_CACHED  = 1, // Standard pread (OS page cache)
    EXP_IO_MMAP          = 2, // mmap slice memcpy
};

struct ExpertTensorRef {
    std::string tensor_name;
    int         fd = -1;
    uint64_t    base_file_offset = 0; // Byte offset of expert 0 inside safetensors file
    uint64_t    expert_stride = 0;    // Bytes per single expert slice
    uint64_t    num_experts = 0;
    const uint8_t* mmap_base = nullptr;
};

struct ExpertLayerSpec {
    uint32_t layer_idx = 0;
    std::vector<ExpertTensorRef> projs; // e.g. [gate_up, down] for HY4.1; [gate, up, down] for Ling-3.3
    uint64_t bytes_per_expert = 0;
};

struct ExpertPagerStats {
    uint64_t demand_hits = 0;
    uint64_t demand_misses = 0;
    uint64_t prefetch_submitted = 0;
    uint64_t prefetch_completed = 0;
    uint64_t prefetch_hits = 0;       // Prefetched slot actually consumed (TP)
    uint64_t prefetch_wasted = 0;     // Prefetched slot evicted without consumption (FP)
    uint64_t prefetch_cancelled = 0;  // Stale prediction cancelled before read
    uint64_t late_reads = 0;          // Demand arrived while async prefetch was still in flight
    uint64_t sweep_triggers = 0;      // Full-layer sequential sweep triggered (>=75% cold)
    uint64_t ssd_bytes_read = 0;
    uint64_t useful_bytes_read = 0;
    double   stall_ms_total = 0.0;
    std::vector<double> per_token_stall_ms;

    double precision() const {
        uint64_t denom = prefetch_hits + prefetch_wasted;
        return denom ? (double)prefetch_hits / (double)denom : 0.0;
    }
    double recall() const {
        uint64_t total_cold = prefetch_hits + demand_misses;
        return total_cold ? (double)prefetch_hits / (double)total_cold : 1.0;
    }
    double read_amplification() const {
        return useful_bytes_read ? (double)ssd_bytes_read / (double)useful_bytes_read : 1.0;
    }
};

// Bounded-budget SSD Expert Pager & Async Lookahead Engine.
// When budget_bytes == 0, pager is disabled (all experts fully resident).
// When budget_bytes > 0, each routed layer materializes active experts into compact
// contiguous staging buffers `[top_k, ...]` right before MoE dispatch, backed by an
// O(1) LRU expert cache pool + background async I/O worker pool with cancellation & coalescing.
class ExpertPager {
public:
    ExpertPager() = default;
    ~ExpertPager();

    bool init(MetalContext& ctx,
              uint64_t budget_bytes,
              ExpertPrefetchMode mode,
              ExpertIoBackend io_backend,
              uint32_t max_outstanding_mb,
              std::string& err);

    void shutdown();

    bool enabled() const { return enabled_; }
    uint64_t budget_bytes() const { return budget_bytes_; }
    uint64_t pool_bytes() const { return pool_mem_.size(); }
    uint32_t num_slots() const { return num_slots_; }
    ExpertPrefetchMode mode() const { return mode_; }
    ExpertIoBackend io_backend() const { return io_backend_; }

    // Register one MoE layer's packed weight tensors (read-only fds opened with F_NOCACHE or mmap when requested)
    bool register_layer(const SafetensorsRepo& repo,
                        uint32_t layer_idx,
                        const std::vector<std::string>& weight_keys,
                        std::string& err);

    // Demand-fetch a set of unique expert IDs for `layer_idx` into staging buffers (one per proj),
    // returning remapped local expert IDs `[0..unique_count-1]` so the exact same GPU MoE kernel
    // runs unchanged on the gathered staging buffers!
    // NEVER alters router selection — always returns the exact routed experts!
    bool gather_layer_experts(uint32_t layer_idx,
                              const uint32_t* expert_ids,
                              uint32_t count,
                              std::vector<id<MTLBuffer>>& out_proj_bufs,
                              std::vector<uint32_t>& out_remapped_ids,
                              std::string& err);

    // Submit non-blocking predicted prefetch for future layer `target_layer` (cancelled automatically if stale!)
    void hint_prefetch(uint32_t target_layer, const uint32_t* predicted_ids, uint32_t count, uint64_t token_gen);

    // Strictly causal online predictor: updates per-layer EWMA hotness from observed active experts
    // and submits top-K predicted experts for future layers (next_layer..next_layer+horizon-1).
    void observe_and_predict_next(uint32_t cur_layer,
                                  const uint32_t* active_ids,
                                  uint32_t count,
                                  uint32_t max_layer_exclusive,
                                  uint64_t token_gen,
                                  uint32_t top_k_pred = 16);

    // Cancel any queued prefetch whose generation < min_gen (prevents speculative reads starving decode!)
    void cancel_stale(uint64_t min_gen);
    // Drain any in-flight background prefetch reads before per-run telemetry deltas
    void drain_prefetch();

    // Record per-token stall summary
    void end_token_accounting(double token_stall_ms);

    ExpertPagerStats snapshot_stats() const;
    void reset_stats();

private:
    struct CacheKey {
        uint32_t layer;
        uint32_t expert;
        bool operator==(const CacheKey& o) const { return layer == o.layer && expert == o.expert; }
    };
    struct CacheKeyHash {
        size_t operator()(const CacheKey& k) const {
            return (size_t)k.layer * 1315423911ULL ^ (size_t)k.expert;
        }
    };

    struct CacheSlot {
        CacheKey key{0xFFFFFFFFu, 0xFFFFFFFFu};
        uint8_t* data = nullptr;
        uint64_t size = 0;
        bool     valid = false;
        bool     in_flight = false;
        bool     from_prefetch = false;
        bool     consumed = false;
        uint32_t pin_count = 0;
        uint64_t lru_tick = 0;
    };

    struct PrefetchReq {
        uint32_t layer;
        uint32_t expert;
        uint64_t gen;
    };

    struct MappedFile {
        const uint8_t* base = nullptr;
        size_t size = 0;
    };

    bool read_range(const ExpertTensorRef& ref, uint64_t foff, uint64_t nbytes, uint8_t* dst, uint64_t& bytes_read);
    bool read_expert_into(const ExpertLayerSpec& spec, uint32_t expert_id, uint8_t* dst, uint64_t& bytes_read);
    int  allocate_slot_locked(uint64_t need_size);
    void worker_loop();

    MetalContext* ctx_ = nullptr;
    bool enabled_ = false;
    uint64_t budget_bytes_ = 0;
    ExpertPrefetchMode mode_ = EXP_PREFETCH_HOT_LRU;
    ExpertIoBackend io_backend_ = EXP_IO_PREAD_NOCACHE;
    uint64_t max_outstanding_bytes_ = 64ULL * 1024 * 1024;
    float sweep_cold_threshold_ = 0.75f;

    std::unordered_map<uint32_t, ExpertLayerSpec> layers_;
    std::vector<int> owned_fds_;
    std::unordered_map<std::string, int> fd_by_path_;
    std::unordered_map<std::string, MappedFile> mmap_by_path_;
    // Reusable scratch buffer for coalesced/sweep reads (avoids per-call heap churn)
    std::vector<uint8_t> sweep_scratch_;
    // Causal per-layer EWMA hotness scores for next-layer prediction
    std::unordered_map<uint32_t, std::vector<float>> layer_hotness_;

    // Fixed slab pool inside budget_bytes_ (zero heap churn!)
    std::vector<uint8_t> pool_mem_;
    uint64_t slot_stride_ = 0;
    uint32_t num_slots_ = 0;
    std::vector<CacheSlot> slots_;
    std::unordered_map<CacheKey, int, CacheKeyHash> key_to_slot_;
    uint64_t lru_clock_ = 1;

    // Reusable Metal staging buffers for active experts in current layer
    std::vector<id<MTLBuffer>> stage_bufs_;

    // Background async prefetch workers (2 threads for NVMe queue depth without starving foreground)
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable inflight_cv_;
    std::deque<PrefetchReq> pref_q_;
    std::atomic<uint64_t> active_gen_{0};
    std::atomic<uint64_t> inflight_bytes_{0};
    bool stop_ = false;
    std::vector<std::thread> workers_;

    mutable std::mutex stats_mu_;
    ExpertPagerStats stats_;
};

} // namespace be

#endif // BLOODENGINE_EXPERT_PAGER_H

#ifndef BLOODENGINE_ENGRAM_H
#define BLOODENGINE_ENGRAM_H

#include "be_metal_ctx.h"
#include "be_ops.h"
#include "be_safetensors.h"

#include <atomic>
#include <cstdint>
#include <deque>
#include <future>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace be {

// Bit-exact NumPy SeedSequence + PCG64 (XSL-RR) + Lemire bounded uint64 generator
// reproducing `np.random.default_rng(seed).integers(0, half_bound, size=(3,), dtype=np.int64) * 2 + 1`.
struct NumpyPCG64 {
    __uint128_t state = 0;
    __uint128_t inc   = 0;

    explicit NumpyPCG64(uint64_t seed);
    uint64_t next_u64();
    uint64_t bounded_u64(uint64_t bound);
};

// Direct-SSD Engram table backed by `pread(..., F_NOCACHE)` across the full 29.5 GiB BF16 table
// per Engram layer (118.02 GiB total across layers 1, 11, 21, 31), completely independent of
// MoE expert offload! Includes a bounded direct-mapped host RAM cache (0 syscalls on repeated N-grams).
class EngramTable {
public:
    EngramTable() = default;
    ~EngramTable();

    bool init(const SafetensorsRepo& repo,
              const std::string& tensor_name,
              uint32_t cache_slots,
              bool use_nocache,
              std::string& err);

    void close_fd();

    // Gather `rows` [L * 16] uint64 row indices into `out_f32` [L * 16 * 96] float32.
    // Returns bytes actually read from SSD on cold misses.
    bool gather(const std::vector<int64_t>& row_ids,
                std::vector<float>& out_f32,
                uint64_t& out_ssd_bytes,
                uint64_t& out_hits,
                uint64_t& out_misses,
                std::string& err);

    uint64_t num_rows() const { return num_rows_; }
    uint32_t head_dim() const { return head_dim_; }
    uint64_t table_bytes() const { return table_bytes_; }

private:
    int fd_ = -1;
    uint64_t base_offset_ = 0;
    uint64_t num_rows_ = 0;
    uint32_t head_dim_ = 96;
    uint32_t row_bytes_ = 192;
    uint64_t table_bytes_ = 0;

    uint32_t cache_slots_ = 0;
    uint32_t cache_mask_ = 0;
    std::vector<int64_t> cache_keys_;
    std::vector<uint16_t> cache_vals_; // BF16 [cache_slots * 96]
    std::mutex cache_mu_;
};

// Per-layer Engram weights (layers 1, 11, 21, 31)
struct EngramLayerWeights {
    uint32_t layer_idx = 0;   // 0-indexed (1, 11, 21, 31)
    uint32_t layer_id_1 = 0;  // 1-indexed (2, 12, 22, 32)
    uint32_t n_heads = 16;
    uint32_t head_dim = 96;
    uint32_t engram_dim = 1536;
    uint32_t hidden_size = 3072;

    EngramTable table;

    id<MTLBuffer> head_norm_stack = nil; // [16, 96] bf16
    QuantMatrix   vk_proj;               // Fused [5*3072, 1536] bf16 + bias [5*3072] bf16!
    id<MTLBuffer> pre_gamma = nil;       // [3072] bf16
    id<MTLBuffer> norm_key_stack = nil;  // [4, 3072] bf16
    id<MTLBuffer> norm_query_stack = nil;// [4, 3072] bf16
    id<MTLBuffer> hc_scales_stack = nil; // [4, 3072] bf16
};

struct EngramPrefetchResult {
    std::vector<float> raw_embeds; // [L * 16 * 96] f32
    uint64_t ssd_bytes = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    bool ok = false;
    std::string err;
};

// Full HY4.1 Engram Hasher + Async Prefetch Manager for all 4 SSD Engram layers.
class EngramManager {
public:
    EngramManager() = default;

    bool init(MetalContext& ctx,
              const SafetensorsRepo& repo,
              const JsonVal& text_cfg,
              uint32_t pad_token_id,
              uint32_t image_token_id,
              uint32_t video_token_id,
              bool use_nocache,
              std::string& err);

    bool has_layer(uint32_t layer_idx) const {
        return layer_map_.find(layer_idx) != layer_map_.end();
    }
    const EngramLayerWeights* layer(uint32_t layer_idx) const {
        auto it = layer_map_.find(layer_idx);
        return it == layer_map_.end() ? nullptr : &layers_[it->second];
    }

    // Hash tokens [L] given previous 2 compressed token IDs `tail_in` (length 0..2).
    // Writes updated tail [2] into `tail_out` and valid mask [L] into `valid_mask`.
    // Launches chained async SSD gathers for layers [1, 11, 21, 31] in background!
    struct PrefetchBatch {
        std::vector<uint8_t> valid_mask;
        std::vector<int64_t> new_tail;
        std::unordered_map<uint32_t, std::future<EngramPrefetchResult>> futures;
    };

    PrefetchBatch start_prefetch(const uint32_t* token_ids, uint32_t L,
                                 const std::vector<int64_t>& prev_tail);

    // Expose multipliers for regression verification against NumPy!
    const std::vector<int64_t>& multipliers_for(uint32_t layer_idx) const {
        return mults_.at(layer_idx);
    }
    uint64_t total_table_bytes() const { return total_table_bytes_; }
    uint32_t compressed_vocab_size() const { return compressed_vocab_size_; }

    std::atomic<uint64_t> total_ssd_bytes{0};
    std::atomic<uint64_t> total_hits{0};
    std::atomic<uint64_t> total_misses{0};

private:
    uint32_t vocab_size_ = 120832;
    uint32_t pad_id_ = 120002;
    uint32_t image_id_ = 120120;
    uint32_t video_id_ = 120124;
    uint32_t max_ngram_ = 3;
    uint32_t n_heads_per_ngram_ = 8;
    int64_t  compressed_pad_id_ = 0;
    uint32_t compressed_vocab_size_ = 0;
    uint64_t total_table_bytes_ = 0;

    std::vector<int64_t> lookup_table_;
    std::vector<uint32_t> layer_order_; // [1, 11, 21, 31]
    std::deque<EngramLayerWeights> layers_;
    std::unordered_map<uint32_t, size_t> layer_map_;
    std::unordered_map<uint32_t, std::vector<int64_t>> mults_;
    std::unordered_map<uint32_t, std::vector<int64_t>> primes_;  // [16]
    std::unordered_map<uint32_t, std::vector<int64_t>> offsets_; // [16]
};

} // namespace be

#endif // BLOODENGINE_ENGRAM_H

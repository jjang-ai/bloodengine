// BloodEngine Lyber Native Metal — Per-Tool-Call Async SSD Prefix Cache
// Modes: OFF | RAM_ONLY | SSD_FULL | SSD_MFLASHKV (4 KiB aligned page deltas!)
// Bounded O(1) Oldest-Cache Eviction: FIFO & LRU, 85% LWM, parent-prefix protection,
// in-flight refcounts, slot generations, aligned slab reuse, atomic crash-safe publish,
// SHA-256 verification + corrupt quarantine, non-blocking async writes overlapping tool waits!

#ifndef BLOODENGINE_PREFIX_CACHE_H
#define BLOODENGINE_PREFIX_CACHE_H

#include <dispatch/dispatch.h>
#include <atomic>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace be {

enum PrefixCacheMode : uint32_t {
    PREFIX_CACHE_OFF = 0,
    PREFIX_CACHE_RAM_ONLY = 1,
    PREFIX_CACHE_SSD_FULL = 2,
    PREFIX_CACHE_SSD_MFLASHKV = 3, // 4 KiB aligned page-delta SSD store!
};

enum EvictionPolicy : uint32_t {
    EVICT_FIFO = 0, // Oldest-created
    EVICT_LRU  = 1, // Oldest-unused
};

struct PrefixCacheKeyParts {
    std::string package_id;
    std::string revision;
    std::string runtime_fmt_ver;
    std::string kv_precision;
    std::string session_ns;
    std::vector<uint32_t> tokens;
    std::vector<std::string> media_hashes;
    uint32_t position_offset = 0;

    std::string compute_hash() const;
    std::string scope_prefix() const; // Everything except tokens (for strict session isolation!)
};

struct PrefixCacheConfig {
    PrefixCacheMode mode = PREFIX_CACHE_SSD_MFLASHKV;
    EvictionPolicy  evict_policy = EVICT_LRU;
    std::string     cache_dir;              // Must be private scratch dir (never model dir!)
    uint64_t        ram_budget_bytes = 2ULL * 1024 * 1024 * 1024;
    uint64_t        ssd_quota_bytes  = 16ULL * 1024 * 1024 * 1024;
    double          low_water_ratio  = 0.85;
    bool            use_nocache_io   = true;
};

struct PrefixCacheHandle {
    std::string key;
    uint64_t    slot_generation = 0;
    uint32_t    matched_tokens = 0;
    bool        exact_hit = false;
    bool        from_ram = false;
    bool        from_inflight = false;
    bool        valid() const { return !key.empty() && slot_generation != 0; }
};

struct PrefixCacheStats {
    uint64_t exact_hits = 0;
    uint64_t partial_hits = 0;
    uint64_t misses = 0;
    uint64_t inflight_hits = 0;
    uint64_t ram_hits = 0;
    uint64_t ssd_hits = 0;
    uint64_t async_saves_started = 0;
    uint64_t async_saves_completed = 0;
    uint64_t bypass_writes_all_pinned = 0;
    uint64_t evictions = 0;
    uint64_t evicted_bytes = 0;
    uint64_t slab_reuses = 0;
    uint64_t corrupt_quarantined = 0;
    uint64_t stale_handle_rejects = 0;
    uint64_t ssd_bytes_written = 0;
    uint64_t ssd_bytes_read = 0;
    uint64_t ssd_logical_bytes_saved = 0;
    uint64_t ssd_resident_bytes = 0;
    uint64_t ram_resident_bytes = 0;
    double   last_blocking_save_ms = 0.0;
    double   last_async_io_ms = 0.0;
    double   last_restore_ms = 0.0;
    std::vector<double> eviction_times_us;
};

class PrefixCache {
public:
    PrefixCache();
    ~PrefixCache();

    bool init(const PrefixCacheConfig& cfg, std::string& err);
    void flush_async();   // Wait for all pending async SSD writes to finish
    void clear_ram_only();// Simulate process restart with cold RAM + warm SSD index!
    bool reload_from_disk(std::string& err); // Cold restart recovery from disk manifest

    // Look up exact or longest matching prefix (within SAME session_ns + package + precision!).
    // Returns valid handle (pinned — caller MUST call release_pin(handle) when done!) and fills
    // `out_state` + `out_replay_tip` on hit.
    bool lookup(const PrefixCacheKeyParts& key,
                std::vector<uint8_t>& out_state,
                std::vector<uint32_t>& out_replay_tip,
                PrefixCacheHandle& out_handle,
                std::string& err,
                bool allow_truncate_kv = false);

    // Pin/unpin explicit entry (e.g., active session) + stale generation verification
    bool pin(const std::string& key, uint64_t expected_gen);
    void unpin(const std::string& key, uint64_t expected_gen);
    bool verify_generation(const PrefixCacheHandle& h) const;

    // Non-blocking async save at tool-call boundary:
    // Captures `state_bytes` + optional `replay_tip` immediately into inflight RAM,
    // returns in <0.1 ms, and overlaps SSD persistence (FULL or MFlashKV 4 KiB delta)
    // with tool execution!
    bool save_async(const PrefixCacheKeyParts& key,
                    const std::string& parent_key,
                    std::vector<uint8_t>&& state_bytes,
                    const std::vector<uint32_t>& replay_tip,
                    PrefixCacheHandle* out_handle,
                    std::string& err);

    // Force-corrupt an entry's payload on disk (for deterministic regression testing!)
    bool debug_corrupt_ssd_entry(const std::string& key, bool truncate_half);

    PrefixCacheStats stats() const;
    const PrefixCacheConfig& config() const { return cfg_; }

private:
    static constexpr uint32_t PAGE_SIZE = 4096;
    static constexpr uint32_t MAGIC_FULL  = 0x4245464Bu; // "BEFK"
    static constexpr uint32_t MAGIC_DELTA = 0x4245444Bu; // "BEDK"

    struct Entry {
        std::string key;
        std::string scope_prefix;
        std::string parent_key;
        std::vector<uint32_t> tokens;
        std::vector<uint32_t> replay_tip;
        uint64_t generation = 0;
        uint32_t pin_count = 0;
        uint32_t child_count = 0;
        bool     inflight = false;
        bool     on_ssd = false;
        bool     is_delta = false;
        uint64_t logical_bytes = 0;
        uint64_t ssd_bytes = 0;
        uint64_t ram_bytes = 0;
        uint32_t slab_id = 0;
        std::string ssd_path;
        std::shared_ptr<std::vector<uint8_t>> ram_blob;
        // Cached SHA-256 of full logical state (for verification on restore)
        uint8_t  payload_sha256[32] = {0};
        // LRU / FIFO list iterator stored externally
    };

    bool write_ssd_entry(const std::string& key,
                         const std::string& parent_key,
                         const std::vector<uint8_t>& blob,
                         const std::vector<uint32_t>& tokens,
                         const std::vector<uint32_t>& replay_tip,
                         const std::string& scope_prefix,
                         uint64_t gen,
                         std::string& err);

    bool reconstruct_ssd_locked(const std::string& key,
                                std::vector<uint8_t>& out_blob,
                                std::string& err);

    void quarantine_locked(const std::string& key, const std::string& reason);
    bool evict_ssd_if_needed_locked(uint64_t incoming_bytes);
    void evict_ram_if_needed_locked(uint64_t incoming_bytes);
    uint32_t alloc_slab_locked();
    void touch_order_locked(const std::string& key);

    PrefixCacheConfig cfg_;
    mutable std::mutex mu_;
    std::atomic<uint64_t> next_gen_{1};
    std::atomic<uint32_t> next_slab_id_{1};
    std::atomic<uint32_t> inflight_jobs_{0};

    std::unordered_map<std::string, Entry> entries_;
    std::list<std::string> evict_order_; // front = newest, back = oldest victim!
    std::unordered_map<std::string, std::list<std::string>::iterator> order_pos_;
    std::vector<uint32_t> free_slabs_;

    PrefixCacheStats stats_;
    dispatch_queue_t io_queue_ = nil;
};

} // namespace be

#endif // BLOODENGINE_PREFIX_CACHE_H

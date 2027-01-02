// BloodEngine Lyber Native Metal — Per-Tool-Call Async SSD Prefix Cache + MFlashKV 4 KiB Deltas

#include "be_prefix_cache.h"

#include <CommonCrypto/CommonDigest.h>
#include <dispatch/dispatch.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>

namespace be {

static void sha256_bytes(const void* data, size_t len, uint8_t out[32]) {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    if (data && len > 0) CC_SHA256_Update(&ctx, data, (CC_LONG)len);
    CC_SHA256_Final(out, &ctx);
}

static std::string bytes_to_hex(const uint8_t b[32]) {
    char h[65];
    for (int i = 0; i < 32; ++i) std::snprintf(h + i * 2, 3, "%02x", b[i]);
    return std::string(h, 64);
}

static bool mkdir_p(const std::string& p) {
    if (p.empty()) return false;
    struct stat st;
    if (stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) return true;
    size_t pos = p.find_last_of('/');
    if (pos != std::string::npos && pos > 0) mkdir_p(p.substr(0, pos));
    return mkdir(p.c_str(), 0700) == 0 || errno == EEXIST;
}

static bool write_all_fd(int fd, const void* buf, size_t len) {
    const uint8_t* p = (const uint8_t*)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t w = ::write(fd, p + done, len - done);
        if (w < 0) { if (errno == EINTR) continue; return false; }
        done += (size_t)w;
    }
    return true;
}

static bool read_all_fd(int fd, void* buf, size_t len) {
    uint8_t* p = (uint8_t*)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t r = ::read(fd, p + done, len - done);
        if (r <= 0) { if (r < 0 && errno == EINTR) continue; return false; }
        done += (size_t)r;
    }
    return true;
}

// ============================================================================
// PrefixCacheKeyParts
// ============================================================================

std::string PrefixCacheKeyParts::scope_prefix() const {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    auto feed = [&](const std::string& s) {
        uint32_t l = (uint32_t)s.size();
        CC_SHA256_Update(&ctx, &l, 4);
        if (l) CC_SHA256_Update(&ctx, s.data(), l);
    };
    feed(package_id);
    feed(revision);
    feed(runtime_fmt_ver);
    feed(kv_precision);
    feed(session_ns);
    uint32_t nm = (uint32_t)media_hashes.size();
    CC_SHA256_Update(&ctx, &nm, 4);
    for (const auto& m : media_hashes) feed(m);
    CC_SHA256_Update(&ctx, &position_offset, 4);
    uint8_t d[32];
    CC_SHA256_Final(d, &ctx);
    return bytes_to_hex(d);
}

std::string PrefixCacheKeyParts::compute_hash() const {
    std::string sp = scope_prefix();
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    CC_SHA256_Update(&ctx, sp.data(), (CC_LONG)sp.size());
    uint32_t nt = (uint32_t)tokens.size();
    CC_SHA256_Update(&ctx, &nt, 4);
    if (nt) CC_SHA256_Update(&ctx, tokens.data(), (CC_LONG)(nt * sizeof(uint32_t)));
    uint8_t d[32];
    CC_SHA256_Final(d, &ctx);
    return bytes_to_hex(d);
}

// ============================================================================
// On-disk binary format (4 KiB aligned pages for MFlashKV!)
// Header:
//   uint32_t magic (MAGIC_FULL or MAGIC_DELTA)
//   uint32_t version = 1
//   uint64_t generation
//   uint64_t logical_bytes
//   uint32_t num_tokens
//   uint32_t num_replay_tip
//   uint32_t num_delta_pages   (for DELTA: count of changed 4 KiB pages; for FULL: 0)
//   uint32_t slab_id
//   char     key[64]
//   char     scope_prefix[64]
//   char     parent_key[64]    (all NUL if none)
//   uint8_t  payload_sha256[32]
//   [tokens: num_tokens * 4]
//   [replay_tip: num_replay_tip * 4]
//   [padding to 4096-byte alignment]
//   if FULL:  [raw logical_bytes]
//   if DELTA: [delta_page_indices: num_delta_pages * 4] [pad to 4096] [num_delta_pages * 4096]
// ============================================================================
#pragma pack(push, 1)
struct DiskSlabHeader {
    uint32_t magic;
    uint32_t version;
    uint64_t generation;
    uint64_t logical_bytes;
    uint32_t num_tokens;
    uint32_t num_replay_tip;
    uint32_t num_delta_pages;
    uint32_t slab_id;
    char     key[64];
    char     scope_prefix[64];
    char     parent_key[64];
    uint8_t  payload_sha256[32];
};
#pragma pack(pop)

// ============================================================================
// PrefixCache Implementation
// ============================================================================

PrefixCache::PrefixCache() {
    io_queue_ = dispatch_queue_create("ai.bloodengine.prefix_cache.io", DISPATCH_QUEUE_SERIAL);
}

PrefixCache::~PrefixCache() {
    flush_async();
    io_queue_ = nil;
}

bool PrefixCache::init(const PrefixCacheConfig& cfg, std::string& err) {
    cfg_ = cfg;
    if (cfg_.mode == PREFIX_CACHE_SSD_FULL || cfg_.mode == PREFIX_CACHE_SSD_MFLASHKV) {
        if (cfg_.cache_dir.empty()) {
            err = "PrefixCache SSD mode requires non-empty cache_dir";
            return false;
        }
        if (!mkdir_p(cfg_.cache_dir) || !mkdir_p(cfg_.cache_dir + "/slabs") ||
            !mkdir_p(cfg_.cache_dir + "/quarantine")) {
            err = "PrefixCache failed to create cache directories under " + cfg_.cache_dir;
            return false;
        }
        return reload_from_disk(err);
    }
    return true;
}

void PrefixCache::flush_async() {
    if (io_queue_) {
        dispatch_sync(io_queue_, ^{});
    }
}

void PrefixCache::clear_ram_only() {
    flush_async();
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& kv : entries_) {
        kv.second.ram_blob.reset();
        kv.second.ram_bytes = 0;
    }
    stats_.ram_resident_bytes = 0;
}

bool PrefixCache::reload_from_disk(std::string& err) {
    flush_async();
    std::lock_guard<std::mutex> lk(mu_);
    entries_.clear();
    evict_order_.clear();
    order_pos_.clear();
    free_slabs_.clear();
    stats_.ssd_resident_bytes = 0;
    stats_.ram_resident_bytes = 0;

    std::string slab_dir = cfg_.cache_dir + "/slabs";
    DIR* d = opendir(slab_dir.c_str());
    if (!d) return true;

    struct LoadedRec { Entry e; uint64_t mtime; };
    std::vector<LoadedRec> recs;

    while (struct dirent* de = readdir(d)) {
        std::string name(de->d_name);
        if (name.size() < 6 || name.substr(name.size() - 5) != ".slab") continue;
        std::string full = slab_dir + "/" + name;
        struct stat st;
        if (stat(full.c_str(), &st) != 0) continue;
        int fd = ::open(full.c_str(), O_RDONLY);
        if (fd < 0) continue;
        DiskSlabHeader hdr;
        bool ok = read_all_fd(fd, &hdr, sizeof(hdr)) &&
                  (hdr.magic == MAGIC_FULL || hdr.magic == MAGIC_DELTA) &&
                  hdr.version == 1;
        if (!ok) {
            ::close(fd);
            std::string qpath = cfg_.cache_dir + "/quarantine/" + name + ".corrupt";
            ::rename(full.c_str(), qpath.c_str());
            stats_.corrupt_quarantined++;
            continue;
        }
        Entry e;
        e.key = std::string(hdr.key, strnlen(hdr.key, 64));
        e.scope_prefix = std::string(hdr.scope_prefix, strnlen(hdr.scope_prefix, 64));
        e.parent_key = std::string(hdr.parent_key, strnlen(hdr.parent_key, 64));
        e.generation = hdr.generation;
        e.logical_bytes = hdr.logical_bytes;
        e.ssd_bytes = (uint64_t)st.st_size;
        e.slab_id = hdr.slab_id;
        e.on_ssd = true;
        e.is_delta = (hdr.magic == MAGIC_DELTA);
        e.ssd_path = full;
        std::memcpy(e.payload_sha256, hdr.payload_sha256, 32);

        e.tokens.resize(hdr.num_tokens);
        e.replay_tip.resize(hdr.num_replay_tip);
        bool tok_ok = (hdr.num_tokens == 0 || read_all_fd(fd, e.tokens.data(), hdr.num_tokens * 4)) &&
                      (hdr.num_replay_tip == 0 || read_all_fd(fd, e.replay_tip.data(), hdr.num_replay_tip * 4));
        ::close(fd);
        if (!tok_ok) {
            std::string qpath = cfg_.cache_dir + "/quarantine/" + name + ".corrupt";
            ::rename(full.c_str(), qpath.c_str());
            stats_.corrupt_quarantined++;
            continue;
        }
        if (e.generation >= next_gen_.load()) next_gen_.store(e.generation + 1);
        if (e.slab_id >= next_slab_id_.load()) next_slab_id_.store(e.slab_id + 1);
        recs.push_back({std::move(e), (uint64_t)st.st_mtime});
    }
    closedir(d);

    // Sort oldest -> newest so push_front leaves newest at front, oldest at back!
    std::sort(recs.begin(), recs.end(), [](const LoadedRec& a, const LoadedRec& b) {
        return a.e.generation < b.e.generation;
    });
    for (auto& r : recs) {
        std::string k = r.e.key;
        stats_.ssd_resident_bytes += r.e.ssd_bytes;
        entries_[k] = std::move(r.e);
        evict_order_.push_front(k);
        order_pos_[k] = evict_order_.begin();
    }
    // Restore parent child_counts
    for (const auto& kv : entries_) {
        if (!kv.second.parent_key.empty()) {
            auto pit = entries_.find(kv.second.parent_key);
            if (pit != entries_.end()) pit->second.child_count++;
        }
    }
    return true;
}

uint32_t PrefixCache::alloc_slab_locked() {
    if (!free_slabs_.empty()) {
        uint32_t id = free_slabs_.back();
        free_slabs_.pop_back();
        stats_.slab_reuses++;
        return id;
    }
    return next_slab_id_.fetch_add(1);
}

void PrefixCache::touch_order_locked(const std::string& key) {
    if (cfg_.evict_policy != EVICT_LRU) return;
    auto oit = order_pos_.find(key);
    if (oit != order_pos_.end()) {
        evict_order_.splice(evict_order_.begin(), evict_order_, oit->second);
    }
}

void PrefixCache::quarantine_locked(const std::string& key, const std::string& /*reason*/) {
    auto it = entries_.find(key);
    if (it == entries_.end()) return;
    if (it->second.on_ssd && !it->second.ssd_path.empty()) {
        std::string qpath = cfg_.cache_dir + "/quarantine/" + key + ".corrupt";
        ::rename(it->second.ssd_path.c_str(), qpath.c_str());
        if (stats_.ssd_resident_bytes >= it->second.ssd_bytes)
            stats_.ssd_resident_bytes -= it->second.ssd_bytes;
    }
    if (stats_.ram_resident_bytes >= it->second.ram_bytes)
        stats_.ram_resident_bytes -= it->second.ram_bytes;
    if (!it->second.parent_key.empty()) {
        auto pit = entries_.find(it->second.parent_key);
        if (pit != entries_.end() && pit->second.child_count > 0) pit->second.child_count--;
    }
    auto oit = order_pos_.find(key);
    if (oit != order_pos_.end()) {
        evict_order_.erase(oit->second);
        order_pos_.erase(oit);
    }
    entries_.erase(it);
    stats_.corrupt_quarantined++;
}

bool PrefixCache::evict_ssd_if_needed_locked(uint64_t incoming_bytes) {
    if (cfg_.ssd_quota_bytes == 0) return true;
    if (stats_.ssd_resident_bytes + incoming_bytes <= cfg_.ssd_quota_bytes) return true;

    auto t0 = std::chrono::steady_clock::now();
    uint64_t target = (uint64_t)((double)cfg_.ssd_quota_bytes * cfg_.low_water_ratio);
    if (incoming_bytes <= cfg_.ssd_quota_bytes && target + incoming_bytes > cfg_.ssd_quota_bytes) {
        target = cfg_.ssd_quota_bytes - incoming_bytes;
    }

    // O(1) tail selection (FIFO = oldest-created, LRU = oldest-unused),
    // skipping pinned (pin_count > 0), inflight, or parent-protected (child_count > 0) entries!
    auto rit = evict_order_.rbegin();
    while (stats_.ssd_resident_bytes + incoming_bytes > cfg_.ssd_quota_bytes ||
           (stats_.ssd_resident_bytes > target && stats_.evictions > 0)) {
        if (rit == evict_order_.rend()) break;
        std::string cand_key = *rit;
        auto eit = entries_.find(cand_key);
        if (eit == entries_.end() || !eit->second.on_ssd ||
            eit->second.pin_count > 0 || eit->second.inflight || eit->second.child_count > 0) {
            ++rit;
            continue;
        }
        // Evict this tail victim in O(1)!
        Entry& victim = eit->second;
        uint64_t reclaimed = victim.ssd_bytes;
        uint32_t slab_id = victim.slab_id;
        if (!victim.ssd_path.empty()) ::unlink(victim.ssd_path.c_str());
        free_slabs_.push_back(slab_id);
        if (stats_.ssd_resident_bytes >= reclaimed) stats_.ssd_resident_bytes -= reclaimed;
        if (stats_.ram_resident_bytes >= victim.ram_bytes) stats_.ram_resident_bytes -= victim.ram_bytes;
        if (!victim.parent_key.empty()) {
            auto pit = entries_.find(victim.parent_key);
            if (pit != entries_.end() && pit->second.child_count > 0) pit->second.child_count--;
        }
        auto fwd = std::next(rit).base();
        evict_order_.erase(fwd);
        order_pos_.erase(cand_key);
        entries_.erase(eit);
        stats_.evictions++;
        stats_.evicted_bytes += reclaimed;
        // Re-check from tail in case parent just became evictable!
        rit = evict_order_.rbegin();
        if (stats_.ssd_resident_bytes <= target &&
            stats_.ssd_resident_bytes + incoming_bytes <= cfg_.ssd_quota_bytes) break;
    }

    double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    stats_.eviction_times_us.push_back(us);
    return (stats_.ssd_resident_bytes + incoming_bytes <= cfg_.ssd_quota_bytes);
}

void PrefixCache::evict_ram_if_needed_locked(uint64_t incoming_bytes) {
    if (cfg_.ram_budget_bytes == 0) return;
    auto rit = evict_order_.rbegin();
    while (stats_.ram_resident_bytes + incoming_bytes > cfg_.ram_budget_bytes && rit != evict_order_.rend()) {
        auto eit = entries_.find(*rit);
        if (eit != entries_.end() && eit->second.ram_blob &&
            eit->second.pin_count == 0 && !eit->second.inflight) {
            stats_.ram_resident_bytes -= eit->second.ram_bytes;
            eit->second.ram_blob.reset();
            eit->second.ram_bytes = 0;
            // In RAM-only mode, also drop entry metadata
            if (cfg_.mode == PREFIX_CACHE_RAM_ONLY) {
                std::string k = *rit;
                auto fwd = std::next(rit).base();
                evict_order_.erase(fwd);
                order_pos_.erase(k);
                entries_.erase(eit);
                stats_.evictions++;
                rit = evict_order_.rbegin();
                continue;
            }
        }
        ++rit;
    }
}

bool PrefixCache::reconstruct_ssd_locked(const std::string& key,
                                         std::vector<uint8_t>& out_blob,
                                         std::string& err) {
    auto it = entries_.find(key);
    if (it == entries_.end() || !it->second.on_ssd) {
        err = "SSD entry missing";
        return false;
    }
    const Entry& e = it->second;

    // If delta, reconstruct parent first (from RAM if present, else recursively from SSD)
    std::vector<uint8_t> base;
    if (e.is_delta) {
        if (e.parent_key.empty() || e.parent_key == key) {
            quarantine_locked(key, "self_parent_cycle");
            err = "Delta self-parent cycle (quarantined)";
            return false;
        }
        auto pit = entries_.find(e.parent_key);
        if (pit == entries_.end()) {
            quarantine_locked(key, "missing_parent");
            err = "Delta parent missing (quarantined)";
            return false;
        }
        if (pit->second.ram_blob) {
            base = *pit->second.ram_blob;
        } else if (!reconstruct_ssd_locked(e.parent_key, base, err)) {
            quarantine_locked(key, "corrupt_parent");
            return false;
        }
    }

    int fd = ::open(e.ssd_path.c_str(), O_RDONLY);
    if (fd < 0) {
        quarantine_locked(key, "open_failed");
        err = "Failed to open slab file";
        return false;
    }
    if (cfg_.use_nocache_io) ::fcntl(fd, F_NOCACHE, 1);

    DiskSlabHeader hdr;
    if (!read_all_fd(fd, &hdr, sizeof(hdr)) ||
        (hdr.magic != MAGIC_FULL && hdr.magic != MAGIC_DELTA) ||
        hdr.logical_bytes != e.logical_bytes) {
        ::close(fd);
        quarantine_locked(key, "bad_header");
        err = "Corrupt slab header (quarantined)";
        return false;
    }

    size_t meta_bytes = sizeof(DiskSlabHeader) + (size_t)(hdr.num_tokens + hdr.num_replay_tip) * 4;
    size_t payload_off = ((meta_bytes + PAGE_SIZE - 1) / PAGE_SIZE) * PAGE_SIZE;
    if (::lseek(fd, (off_t)payload_off, SEEK_SET) < 0) {
        ::close(fd);
        quarantine_locked(key, "seek_failed");
        err = "Truncated slab (quarantined)";
        return false;
    }

    if (hdr.magic == MAGIC_FULL) {
        out_blob.resize(hdr.logical_bytes);
        if (hdr.logical_bytes > 0 && !read_all_fd(fd, out_blob.data(), hdr.logical_bytes)) {
            ::close(fd);
            quarantine_locked(key, "truncated_full");
            err = "Truncated FULL slab (quarantined)";
            return false;
        }
        stats_.ssd_bytes_read += hdr.logical_bytes;
    } else {
        // MFlashKV 4 KiB page delta reconstruction!
        uint32_t nd = hdr.num_delta_pages;
        std::vector<uint32_t> page_ids(nd);
        if (nd > 0 && !read_all_fd(fd, page_ids.data(), (size_t)nd * 4)) {
            ::close(fd);
            quarantine_locked(key, "truncated_delta_idx");
            err = "Truncated DELTA index (quarantined)";
            return false;
        }
        size_t idx_end = payload_off + (size_t)nd * 4;
        size_t pages_off = ((idx_end + PAGE_SIZE - 1) / PAGE_SIZE) * PAGE_SIZE;
        ::lseek(fd, (off_t)pages_off, SEEK_SET);

        out_blob = std::move(base);
        out_blob.resize(hdr.logical_bytes, 0);
        std::vector<uint8_t> page_buf(PAGE_SIZE);
        for (uint32_t i = 0; i < nd; ++i) {
            if (!read_all_fd(fd, page_buf.data(), PAGE_SIZE)) {
                ::close(fd);
                quarantine_locked(key, "truncated_delta_page");
                err = "Truncated DELTA page (quarantined)";
                return false;
            }
            size_t dst_off = (size_t)page_ids[i] * PAGE_SIZE;
            if (dst_off < out_blob.size()) {
                size_t copy_n = std::min<size_t>(PAGE_SIZE, out_blob.size() - dst_off);
                std::memcpy(out_blob.data() + dst_off, page_buf.data(), copy_n);
            }
        }
        stats_.ssd_bytes_read += (uint64_t)nd * PAGE_SIZE;
    }
    ::close(fd);

    // Verify SHA-256 integrity of reconstructed state!
    uint8_t actual[32];
    sha256_bytes(out_blob.data(), out_blob.size(), actual);
    if (std::memcmp(actual, hdr.payload_sha256, 32) != 0) {
        quarantine_locked(key, "sha256_mismatch");
        err = "SHA-256 integrity failure on restore (quarantined)";
        return false;
    }
    return true;
}

bool PrefixCache::lookup(const PrefixCacheKeyParts& key,
                         std::vector<uint8_t>& out_state,
                         std::vector<uint32_t>& out_replay_tip,
                         PrefixCacheHandle& out_handle,
                         std::string& err,
                         bool allow_truncate_kv) {
    out_handle = {};
    if (cfg_.mode == PREFIX_CACHE_OFF) {
        std::lock_guard<std::mutex> lk(mu_);
        stats_.misses++;
        return false;
    }

    auto t0 = std::chrono::steady_clock::now();
    std::string exact_key = key.compute_hash();
    std::string scope = key.scope_prefix();

    std::lock_guard<std::mutex> lk(mu_);

    // 1. Check exact match first
    std::string best_key;
    uint32_t best_match = 0;
    bool is_exact = false;

    auto eit = entries_.find(exact_key);
    if (eit != entries_.end() && eit->second.scope_prefix == scope) {
        best_key = exact_key;
        best_match = (uint32_t)key.tokens.size();
        is_exact = true;
    } else {
        // 2. Scan SAME scope_prefix ONLY for longest matching prefix (strict session isolation!)
        for (const auto& kv : entries_) {
            const Entry& e = kv.second;
            if (e.scope_prefix != scope) continue;
            if (e.tokens.empty()) continue;
            if (!allow_truncate_kv) {
                // Recurrent KDA (Ling-3.3): can only reuse an entry whose ENTIRE token list is a prefix of query
                if (e.tokens.size() > key.tokens.size()) continue;
                if (e.tokens.size() <= best_match) continue;
                if (std::memcmp(e.tokens.data(), key.tokens.data(), e.tokens.size() * sizeof(uint32_t)) == 0) {
                    best_key = kv.first;
                    best_match = (uint32_t)e.tokens.size();
                }
            } else {
                // Pure causal MLA KV (HY4.1): any shared prefix LCP >= 16 is reusable via causal trim!
                size_t lim = std::min(e.tokens.size(), key.tokens.size());
                if (lim <= best_match) continue;
                uint32_t lcp = 0;
                while (lcp < lim && e.tokens[lcp] == key.tokens[lcp]) lcp++;
                if (lcp >= 16u && lcp > best_match) {
                    best_key = kv.first;
                    best_match = lcp;
                }
            }
        }
    }

    if (best_key.empty()) {
        stats_.misses++;
        return false;
    }

    Entry& e = entries_[best_key];
    // Serve from RAM / inflight immediately (even if async SSD write hasn't finished yet!)
    if (e.ram_blob) {
        out_state = *e.ram_blob;
        out_replay_tip = e.replay_tip;
        e.pin_count++;
        touch_order_locked(best_key);
        out_handle = {best_key, e.generation, best_match, is_exact, true, e.inflight};
        if (is_exact) stats_.exact_hits++; else stats_.partial_hits++;
        if (e.inflight) stats_.inflight_hits++; else stats_.ram_hits++;
        stats_.last_restore_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        return true;
    }

    // Serve from SSD (FULL or MFlashKV 4 KiB delta)
    if (e.on_ssd) {
        std::vector<uint8_t> restored;
        uint64_t gen = e.generation;
        auto tip = e.replay_tip;
        if (!reconstruct_ssd_locked(best_key, restored, err)) {
            stats_.misses++;
            return false;
        }
        // Re-fetch iterator (not quarantined)
        auto it2 = entries_.find(best_key);
        if (it2 == entries_.end()) { stats_.misses++; return false; }
        it2->second.pin_count++;
        touch_order_locked(best_key);
        // Optionally warm RAM cache
        if (restored.size() <= cfg_.ram_budget_bytes / 2) {
            evict_ram_if_needed_locked(restored.size());
            it2->second.ram_blob = std::make_shared<std::vector<uint8_t>>(restored);
            it2->second.ram_bytes = restored.size();
            stats_.ram_resident_bytes += restored.size();
        }
        out_state = std::move(restored);
        out_replay_tip = std::move(tip);
        out_handle = {best_key, gen, best_match, is_exact, false, false};
        if (is_exact) stats_.exact_hits++; else stats_.partial_hits++;
        stats_.ssd_hits++;
        stats_.last_restore_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        return true;
    }

    stats_.misses++;
    return false;
}

bool PrefixCache::pin(const std::string& key, uint64_t expected_gen) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = entries_.find(key);
    if (it == entries_.end() || it->second.generation != expected_gen) {
        stats_.stale_handle_rejects++;
        return false;
    }
    it->second.pin_count++;
    return true;
}

void PrefixCache::unpin(const std::string& key, uint64_t expected_gen) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = entries_.find(key);
    if (it == entries_.end() || it->second.generation != expected_gen) {
        stats_.stale_handle_rejects++;
        return;
    }
    if (it->second.pin_count > 0) it->second.pin_count--;
}

bool PrefixCache::verify_generation(const PrefixCacheHandle& h) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = entries_.find(h.key);
    return it != entries_.end() && it->second.generation == h.slot_generation;
}

bool PrefixCache::save_async(const PrefixCacheKeyParts& key,
                             const std::string& parent_key,
                             std::vector<uint8_t>&& state_bytes,
                             const std::vector<uint32_t>& replay_tip,
                             PrefixCacheHandle* out_handle,
                             std::string& err) {
    if (cfg_.mode == PREFIX_CACHE_OFF) return true;
    auto t0 = std::chrono::steady_clock::now();

    std::string k = key.compute_hash();
    std::string sp = key.scope_prefix();
    uint64_t gen = next_gen_.fetch_add(1);
    auto shared_blob = std::make_shared<std::vector<uint8_t>>(std::move(state_bytes));

    uint8_t digest[32];
    sha256_bytes(shared_blob->data(), shared_blob->size(), digest);

    {
        std::lock_guard<std::mutex> lk(mu_);
        // If replacing an existing key, clean up old accounting
        auto old_it = entries_.find(k);
        if (old_it != entries_.end()) {
            if (old_it->second.ram_blob) stats_.ram_resident_bytes -= old_it->second.ram_bytes;
            auto oit = order_pos_.find(k);
            if (oit != order_pos_.end()) { evict_order_.erase(oit->second); order_pos_.erase(oit); }
        }

        evict_ram_if_needed_locked(shared_blob->size());

        Entry e;
        e.key = k;
        e.scope_prefix = sp;
        e.parent_key = parent_key;
        e.tokens = key.tokens;
        e.replay_tip = replay_tip;
        e.generation = gen;
        e.logical_bytes = shared_blob->size();
        e.ram_blob = shared_blob;
        e.ram_bytes = shared_blob->size();
        e.inflight = (cfg_.mode == PREFIX_CACHE_SSD_FULL || cfg_.mode == PREFIX_CACHE_SSD_MFLASHKV);
        std::memcpy(e.payload_sha256, digest, 32);

        if (!parent_key.empty()) {
            auto pit = entries_.find(parent_key);
            if (pit != entries_.end()) pit->second.child_count++;
        }

        entries_[k] = std::move(e);
        evict_order_.push_front(k);
        order_pos_[k] = evict_order_.begin();
        stats_.ram_resident_bytes += shared_blob->size();
        stats_.async_saves_started++;

        if (out_handle) {
            *out_handle = {k, gen, (uint32_t)key.tokens.size(), true, true,
                           (cfg_.mode >= PREFIX_CACHE_SSD_FULL)};
        }
    }

    stats_.last_blocking_save_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();

    if (cfg_.mode == PREFIX_CACHE_RAM_ONLY) return true;

    // Schedule non-blocking background SSD persistence overlapping tool execution!
    // Copy by value so ObjC block NEVER captures a C++ reference!
    std::string parent_copy = parent_key;
    auto tokens_copy = key.tokens;
    auto tip_copy = replay_tip;
    inflight_jobs_.fetch_add(1);
    dispatch_async(io_queue_, ^{
        std::string werr;
        this->write_ssd_entry(k, parent_copy, *shared_blob, tokens_copy, tip_copy, sp, gen, werr);
        this->inflight_jobs_.fetch_sub(1);
    });
    return true;
}

bool PrefixCache::write_ssd_entry(const std::string& key,
                                  const std::string& parent_key,
                                  const std::vector<uint8_t>& blob,
                                  const std::vector<uint32_t>& tokens,
                                  const std::vector<uint32_t>& replay_tip,
                                  const std::string& scope_prefix,
                                  uint64_t gen,
                                  std::string& err) {
    auto t0 = std::chrono::steady_clock::now();

    // Determine if we can write an MFlashKV 4 KiB page delta against parent!
    bool use_delta = false;
    std::vector<uint32_t> changed_pages;
    std::vector<uint8_t> parent_blob;

    if (cfg_.mode == PREFIX_CACHE_SSD_MFLASHKV && !parent_key.empty()) {
        std::lock_guard<std::mutex> lk(mu_);
        auto pit = entries_.find(parent_key);
        if (pit != entries_.end() && (pit->second.on_ssd || pit->second.ram_blob)) {
            if (pit->second.ram_blob) {
                parent_blob = *pit->second.ram_blob;
                use_delta = true;
            } else {
                std::string rerr;
                if (reconstruct_ssd_locked(parent_key, parent_blob, rerr)) use_delta = true;
            }
        }
    }

    uint32_t num_pages = (uint32_t)((blob.size() + PAGE_SIZE - 1) / PAGE_SIZE);
    if (use_delta) {
        for (uint32_t p = 0; p < num_pages; ++p) {
            size_t off = (size_t)p * PAGE_SIZE;
            size_t len = std::min<size_t>(PAGE_SIZE, blob.size() - off);
            bool same = (off + len <= parent_blob.size()) &&
                        (std::memcmp(blob.data() + off, parent_blob.data() + off, len) == 0);
            if (!same) changed_pages.push_back(p);
        }
        // Only store as delta if it actually saves space (< 80% of full)
        if ((uint64_t)changed_pages.size() * PAGE_SIZE >= (blob.size() * 4) / 5) {
            use_delta = false;
        }
    }

    size_t meta_bytes = sizeof(DiskSlabHeader) + (tokens.size() + replay_tip.size()) * 4;
    size_t payload_off = ((meta_bytes + PAGE_SIZE - 1) / PAGE_SIZE) * PAGE_SIZE;
    uint64_t est_ssd_bytes = payload_off;
    if (use_delta) {
        size_t idx_end = payload_off + changed_pages.size() * 4;
        size_t pages_off = ((idx_end + PAGE_SIZE - 1) / PAGE_SIZE) * PAGE_SIZE;
        est_ssd_bytes = pages_off + (uint64_t)changed_pages.size() * PAGE_SIZE;
    } else {
        est_ssd_bytes = payload_off + blob.size();
    }

    uint32_t slab_id = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!evict_ssd_if_needed_locked(est_ssd_bytes)) {
            // All entries pinned -> backpressure/bypass write safely!
            auto it = entries_.find(key);
            if (it != entries_.end()) it->second.inflight = false;
            stats_.bypass_writes_all_pinned++;
            return false;
        }
        slab_id = alloc_slab_locked();
    }

    std::string final_path = cfg_.cache_dir + "/slabs/slab_" + std::to_string(slab_id) + ".slab";
    std::string tmp_path = final_path + ".tmp." + std::to_string(gen);

    int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) { err = "Failed to open tmp slab"; return false; }
    if (cfg_.use_nocache_io) ::fcntl(fd, F_NOCACHE, 1);

    DiskSlabHeader hdr{};
    hdr.magic = use_delta ? MAGIC_DELTA : MAGIC_FULL;
    hdr.version = 1;
    hdr.generation = gen;
    hdr.logical_bytes = blob.size();
    hdr.num_tokens = (uint32_t)tokens.size();
    hdr.num_replay_tip = (uint32_t)replay_tip.size();
    hdr.num_delta_pages = use_delta ? (uint32_t)changed_pages.size() : 0;
    hdr.slab_id = slab_id;
    std::memcpy(hdr.key, key.data(), std::min<size_t>(key.size(), 64));
    std::memcpy(hdr.scope_prefix, scope_prefix.data(), std::min<size_t>(scope_prefix.size(), 64));
    if (use_delta && !parent_key.empty()) {
        std::memcpy(hdr.parent_key, parent_key.data(), std::min<size_t>(parent_key.size(), 64));
    }
    sha256_bytes(blob.data(), blob.size(), hdr.payload_sha256);

    bool ok = write_all_fd(fd, &hdr, sizeof(hdr));
    if (ok && !tokens.empty()) ok = write_all_fd(fd, tokens.data(), tokens.size() * 4);
    if (ok && !replay_tip.empty()) ok = write_all_fd(fd, replay_tip.data(), replay_tip.size() * 4);
    if (ok && payload_off > meta_bytes) {
        std::vector<uint8_t> zpad(payload_off - meta_bytes, 0);
        ok = write_all_fd(fd, zpad.data(), zpad.size());
    }
    if (ok) {
        if (!use_delta) {
            if (!blob.empty()) ok = write_all_fd(fd, blob.data(), blob.size());
        } else {
            if (!changed_pages.empty()) ok = write_all_fd(fd, changed_pages.data(), changed_pages.size() * 4);
            size_t idx_end = payload_off + changed_pages.size() * 4;
            size_t pages_off = ((idx_end + PAGE_SIZE - 1) / PAGE_SIZE) * PAGE_SIZE;
            if (ok && pages_off > idx_end) {
                std::vector<uint8_t> zpad(pages_off - idx_end, 0);
                ok = write_all_fd(fd, zpad.data(), zpad.size());
            }
            std::vector<uint8_t> pbuf(PAGE_SIZE, 0);
            for (uint32_t p : changed_pages) {
                if (!ok) break;
                size_t off = (size_t)p * PAGE_SIZE;
                size_t len = std::min<size_t>(PAGE_SIZE, blob.size() - off);
                std::memset(pbuf.data(), 0, PAGE_SIZE);
                std::memcpy(pbuf.data(), blob.data() + off, len);
                ok = write_all_fd(fd, pbuf.data(), PAGE_SIZE);
            }
        }
    }
    if (ok) ::fsync(fd);
    ::close(fd);

    // Atomic crash-safe publication via POSIX rename!
    if (!ok || ::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
        ::unlink(tmp_path.c_str());
        std::lock_guard<std::mutex> lk(mu_);
        auto it = entries_.find(key);
        if (it != entries_.end()) it->second.inflight = false;
        free_slabs_.push_back(slab_id);
        err = "Atomic slab publish failed";
        return false;
    }

    double io_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = entries_.find(key);
        if (it != entries_.end() && it->second.generation == gen) {
            it->second.inflight = false;
            it->second.on_ssd = true;
            it->second.is_delta = use_delta;
            it->second.slab_id = slab_id;
            it->second.ssd_bytes = est_ssd_bytes;
            it->second.ssd_path = final_path;
            if (!use_delta && !it->second.parent_key.empty()) {
                // Full write does not depend on parent -> release parent child_count!
                auto pit = entries_.find(it->second.parent_key);
                if (pit != entries_.end() && pit->second.child_count > 0) pit->second.child_count--;
                it->second.parent_key.clear();
            }
            stats_.ssd_resident_bytes += est_ssd_bytes;
        }
        stats_.ssd_bytes_written += est_ssd_bytes;
        stats_.ssd_logical_bytes_saved += blob.size();
        stats_.async_saves_completed++;
        stats_.last_async_io_ms = io_ms;
    }
    return true;
}

bool PrefixCache::debug_corrupt_ssd_entry(const std::string& key, bool truncate_half) {
    flush_async();
    std::lock_guard<std::mutex> lk(mu_);
    auto it = entries_.find(key);
    if (it == entries_.end() || !it->second.on_ssd) return false;
    // Drop RAM copy so lookup MUST hit SSD and catch corruption!
    if (it->second.ram_blob) {
        stats_.ram_resident_bytes -= it->second.ram_bytes;
        it->second.ram_blob.reset();
        it->second.ram_bytes = 0;
    }
    if (truncate_half) {
        return ::truncate(it->second.ssd_path.c_str(), (off_t)(it->second.ssd_bytes / 2)) == 0;
    }
    int fd = ::open(it->second.ssd_path.c_str(), O_RDWR);
    if (fd < 0) return false;
    uint8_t byte = 0;
    // Flip a byte inside actual payload (first 16 bytes of the final 4 KiB page, never tail padding!)
    off_t pos = (it->second.ssd_bytes > 4096)
        ? (off_t)(it->second.ssd_bytes - 4090)
        : (off_t)(it->second.ssd_bytes / 2);
    ::pread(fd, &byte, 1, pos);
    byte ^= 0xAAu;
    ::pwrite(fd, &byte, 1, pos);
    ::close(fd);
    return true;
}

PrefixCacheStats PrefixCache::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    return stats_;
}

} // namespace be

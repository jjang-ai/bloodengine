#import "be_expert_pager.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>

namespace be {

ExpertPager::~ExpertPager() {
    shutdown();
}

void ExpertPager::shutdown() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
        pref_q_.clear();
    }
    cv_.notify_all();
    inflight_cv_.notify_all();
    for (auto& t : workers_) {
        if (t.joinable()) t.join();
    }
    workers_.clear();
    for (auto& kv : mmap_by_path_) {
        if (kv.second.base && kv.second.size > 0) {
            munmap(const_cast<uint8_t*>(kv.second.base), kv.second.size);
        }
    }
    mmap_by_path_.clear();
    for (int fd : owned_fds_) {
        if (fd >= 0) close(fd);
    }
    owned_fds_.clear();
    fd_by_path_.clear();
    slots_.clear();
    key_to_slot_.clear();
    pool_mem_.clear();
    sweep_scratch_.clear();
    layer_hotness_.clear();
    layers_.clear();
    stage_bufs_.clear();
    num_slots_ = 0;
    slot_stride_ = 0;
    active_gen_.store(0, std::memory_order_release);
    enabled_ = false;
}

bool ExpertPager::init(MetalContext& ctx,
                       uint64_t budget_bytes,
                       ExpertPrefetchMode mode,
                       ExpertIoBackend io_backend,
                       uint32_t max_outstanding_mb,
                       std::string& err) {
    shutdown();
    ctx_ = &ctx;
    budget_bytes_ = budget_bytes;
    mode_ = mode;
    io_backend_ = io_backend;
    max_outstanding_bytes_ = (uint64_t)std::max(4u, max_outstanding_mb) * 1024ULL * 1024ULL;
    enabled_ = (budget_bytes > 0);
    stop_ = false;
    reset_stats();
    (void)err;

    if (enabled_ && (mode_ == EXP_PREFETCH_L1 || mode_ == EXP_PREFETCH_ADAPTIVE || mode_ == EXP_PREFETCH_SPEC_BRANCH)) {
        for (int i = 0; i < 2; ++i) {
            workers_.emplace_back(&ExpertPager::worker_loop, this);
        }
    }
    return true;
}

bool ExpertPager::register_layer(const SafetensorsRepo& repo,
                                 uint32_t layer_idx,
                                 const std::vector<std::string>& weight_keys,
                                 std::string& err) {
    if (!enabled_) return true;
    ExpertLayerSpec spec;
    spec.layer_idx = layer_idx;
    spec.bytes_per_expert = 0;

    if (weight_keys.empty()) { err = "ExpertPager: empty projection list"; return false; }
    for (const auto& k : weight_keys) {
        const TensorInfo* ti = repo.find(k);
        if (!ti || ti->shape.size() < 2) {
            err = "ExpertPager: missing or <2D expert tensor " + k;
            return false;
        }
        uint64_t E = (uint64_t)ti->shape[0];
        if (ti->shape[0] <= 0 || !ti->nbytes || ti->nbytes % E ||
            (!spec.projs.empty() && spec.projs.front().num_experts != E)) {
            err = "ExpertPager: invalid expert shape for " + k;
            return false;
        }
        uint64_t per_exp = ti->nbytes / E;
        std::string path = repo.shard_path(ti->shard_idx);

        int fd = -1;
        const uint8_t* mmap_ptr = nullptr;
        auto it = fd_by_path_.find(path);
        if (it != fd_by_path_.end()) {
            fd = it->second;
            auto mit = mmap_by_path_.find(path);
            if (mit != mmap_by_path_.end()) mmap_ptr = mit->second.base;
        } else {
            fd = open(path.c_str(), O_RDONLY);
            if (fd < 0) {
                err = "ExpertPager: open failed for " + path;
                return false;
            }
            if (io_backend_ == EXP_IO_PREAD_NOCACHE) {
                fcntl(fd, F_NOCACHE, 1);
            } else if (io_backend_ == EXP_IO_MMAP) {
                struct stat st{};
                if (fstat(fd, &st) == 0 && st.st_size > 0) {
                    void* addr = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
                    if (addr != MAP_FAILED) {
                        madvise(addr, (size_t)st.st_size, MADV_RANDOM);
                        mmap_ptr = static_cast<const uint8_t*>(addr);
                        mmap_by_path_[path] = {mmap_ptr, (size_t)st.st_size};
                    }
                }
            }
            fd_by_path_[path] = fd;
            owned_fds_.push_back(fd);
        }

        ExpertTensorRef ref;
        ref.tensor_name = k;
        ref.fd = fd;
        ref.base_file_offset = ti->file_offset;
        ref.expert_stride = per_exp;
        ref.num_experts = E;
        ref.mmap_base = mmap_ptr;
        spec.projs.push_back(ref);
        spec.bytes_per_expert += per_exp;
    }

    // Align slot stride to 4 KiB
    uint64_t aligned = (spec.bytes_per_expert + 4095ULL) & ~4095ULL;
    if (aligned > slot_stride_) {
        slot_stride_ = aligned;
    }
    layers_[layer_idx] = std::move(spec);

    // Lazily allocate/resize fixed cache pool once slot_stride_ is known
    uint32_t target_slots = (slot_stride_ > 0) ? (uint32_t)(budget_bytes_ / slot_stride_) : 0;
    // The direct path needs no retained slots, even for wide prefill.
    if (mode_ == EXP_PREFETCH_DEMAND) target_slots = 0;

    if (target_slots != num_slots_ || pool_mem_.size() < (size_t)target_slots * slot_stride_) {
        num_slots_ = target_slots;
        pool_mem_.assign((size_t)num_slots_ * slot_stride_, 0);
        slots_.assign(num_slots_, CacheSlot{});
        for (uint32_t i = 0; i < num_slots_; ++i) {
            slots_[i].data = pool_mem_.data() + (size_t)i * slot_stride_;
            slots_[i].size = slot_stride_;
        }
        key_to_slot_.clear();
    }
    return true;
}

bool ExpertPager::read_range(const ExpertTensorRef& ref, uint64_t foff, uint64_t nbytes, uint8_t* dst, uint64_t& bytes_read) {
    if (io_backend_ == EXP_IO_MMAP && ref.mmap_base != nullptr) {
        memcpy(dst, ref.mmap_base + foff, (size_t)nbytes);
        bytes_read += nbytes;
        return true;
    }
    uint64_t rem = nbytes;
    uint8_t* p = dst;
    while (rem > 0) {
        ssize_t n = pread(ref.fd, p, (size_t)rem, (off_t)foff);
        if (n <= 0) return false;
        p += n;
        foff += (uint64_t)n;
        rem -= (uint64_t)n;
        bytes_read += (uint64_t)n;
    }
    return true;
}

bool ExpertPager::read_expert_into(const ExpertLayerSpec& spec, uint32_t expert_id, uint8_t* dst, uint64_t& bytes_read) {
    uint64_t off_in_slot = 0;
    for (const auto& ref : spec.projs) {
        uint64_t foff = ref.base_file_offset + (uint64_t)expert_id * ref.expert_stride;
        if (!read_range(ref, foff, ref.expert_stride, dst + off_in_slot, bytes_read)) return false;
        off_in_slot += ref.expert_stride;
    }
    return true;
}

int ExpertPager::allocate_slot_locked(uint64_t /*need_size*/) {
    // 1. Free unused slot first
    for (uint32_t i = 0; i < num_slots_; ++i) {
        if (!slots_[i].valid && !slots_[i].in_flight && slots_[i].pin_count == 0) {
            return (int)i;
        }
    }
    // 2. Evict oldest unpinned LRU slot
    int best = -1;
    uint64_t oldest = UINT64_MAX;
    for (uint32_t i = 0; i < num_slots_; ++i) {
        if (slots_[i].pin_count == 0 && !slots_[i].in_flight) {
            if (slots_[i].lru_tick < oldest) {
                oldest = slots_[i].lru_tick;
                best = (int)i;
            }
        }
    }
    if (best >= 0) {
        auto& s = slots_[best];
        if (s.valid) {
            if (s.from_prefetch && !s.consumed) {
                std::lock_guard<std::mutex> slk(stats_mu_);
                stats_.prefetch_wasted++;
            }
            key_to_slot_.erase(s.key);
            s.valid = false;
            s.from_prefetch = false;
            s.consumed = false;
        }
    }
    return best;
}

bool ExpertPager::gather_layer_experts(uint32_t layer_idx,
                                       const uint32_t* expert_ids,
                                       uint32_t count,
                                       std::vector<id<MTLBuffer>>& out_proj_bufs,
                                       std::vector<uint32_t>& out_remapped_ids,
                                       std::string& err) {
    double t0 = now_ms();
    auto lit = layers_.find(layer_idx);
    if (lit == layers_.end()) {
        err = "ExpertPager: layer not registered: " + std::to_string(layer_idx);
        return false;
    }
    const ExpertLayerSpec& spec = lit->second;

    // Deduplicate in routing order. The local indices are compact and deterministic.
    std::vector<uint32_t> uniq;
    uniq.reserve(count);
    std::unordered_map<uint32_t, uint32_t> id_to_local;
    out_remapped_ids.resize(count);
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t e = expert_ids[i];
        if (spec.projs.empty() || e >= spec.projs.front().num_experts) {
            err = "ExpertPager: invalid expert id for layer " + std::to_string(layer_idx);
            return false;
        }
        auto it = id_to_local.find(e);
        if (it == id_to_local.end()) {
            uint32_t loc = (uint32_t)uniq.size();
            id_to_local[e] = loc;
            uniq.push_back(e);
            out_remapped_ids[i] = loc;
        } else {
            out_remapped_ids[i] = it->second;
        }
    }

    uint32_t U = (uint32_t)uniq.size();
    // Ensure staging MTLBuffers have enough space for U experts per projection
    if (stage_bufs_.size() < spec.projs.size()) stage_bufs_.resize(spec.projs.size(), nil);
    out_proj_bufs.resize(spec.projs.size());
    for (size_t pi = 0; pi < spec.projs.size(); ++pi) {
        size_t need = (size_t)U * spec.projs[pi].expert_stride;
        if (!stage_bufs_[pi] || [stage_bufs_[pi] length] < need) {
            stage_bufs_[pi] = ctx_->alloc_shared(std::max<size_t>(need, 16ULL * 1024 * 1024));
        }
        if (!stage_bufs_[pi]) {
            err = "ExpertPager: could not allocate Metal staging buffer";
            return false;
        }
        out_proj_bufs[pi] = stage_bufs_[pi];
    }

    // Direct / overflow path when in DEMAND mode or when U exceeds available cache capacity.
    // Preserves warm cache hits in non-DEMAND modes instead of discarding the hot set!
    if (mode_ == EXP_PREFETCH_DEMAND || num_slots_ == 0 || U + workers_.size() > num_slots_) {
        std::sort(uniq.begin(), uniq.end());
        for (uint32_t i = 0; i < U; ++i) id_to_local[uniq[i]] = i;
        for (uint32_t i = 0; i < count; ++i) out_remapped_ids[i] = id_to_local[expert_ids[i]];

        std::vector<uint8_t> served_from_cache(U, 0);
        uint64_t hits_local = 0, pref_hits_local = 0, late_local = 0;
        if (mode_ != EXP_PREFETCH_DEMAND && num_slots_ > 0) {
            std::unique_lock<std::mutex> lk(mu_);
            for (uint32_t i = 0; i < U; ++i) {
                CacheKey ck{layer_idx, uniq[i]};
                auto it = key_to_slot_.find(ck);
                if (it == key_to_slot_.end()) continue;
                int si = it->second;
                if (slots_[si].in_flight) {
                    late_local++;
                    inflight_cv_.wait(lk, [&]() { return stop_ || !slots_[si].in_flight; });
                }
                if (slots_[si].valid && slots_[si].key == ck) {
                    slots_[si].lru_tick = ++lru_clock_;
                    if (slots_[si].from_prefetch && !slots_[si].consumed) {
                        slots_[si].consumed = true;
                        pref_hits_local++;
                    } else {
                        hits_local++;
                    }
                    const uint8_t* src = slots_[si].data;
                    uint64_t off_in_slot = 0;
                    for (size_t pi = 0; pi < spec.projs.size(); ++pi) {
                        uint8_t* dst = static_cast<uint8_t*>(out_proj_bufs[pi].contents) + (size_t)i * spec.projs[pi].expert_stride;
                        memcpy(dst, src + off_in_slot, spec.projs[pi].expert_stride);
                        off_in_slot += spec.projs[pi].expert_stride;
                    }
                    served_from_cache[i] = 1;
                }
            }
        }

        // Collect remaining cold misses (already sorted by expert_id!)
        std::vector<uint32_t> cold_indices;
        cold_indices.reserve(U);
        for (uint32_t i = 0; i < U; ++i) {
            if (!served_from_cache[i]) cold_indices.push_back(i);
        }

        uint64_t read_bytes = 0;
        uint64_t useful_bytes = (uint64_t)cold_indices.size() * spec.bytes_per_expert;
        bool sweep_used = false;
        uint64_t total_experts = spec.projs.front().num_experts;
        if (mode_ >= EXP_PREFETCH_ADAPTIVE && U >= 384 && total_experts > 0 &&
            (float)cold_indices.size() / (float)total_experts >= sweep_cold_threshold_) {
            sweep_used = true;
            // Real sequential full-layer sweep: one contiguous read per projection
            for (size_t pi = 0; pi < spec.projs.size(); ++pi) {
                const auto& ref = spec.projs[pi];
                uint64_t full_bytes = total_experts * ref.expert_stride;
                if (io_backend_ == EXP_IO_MMAP && ref.mmap_base != nullptr) {
                    madvise(const_cast<uint8_t*>(ref.mmap_base + ref.base_file_offset),
                            (size_t)full_bytes, MADV_SEQUENTIAL);
                    for (uint32_t loc : cold_indices) {
                        uint8_t* dst = static_cast<uint8_t*>(out_proj_bufs[pi].contents) + (size_t)loc * ref.expert_stride;
                        uint64_t foff = ref.base_file_offset + (uint64_t)uniq[loc] * ref.expert_stride;
                        memcpy(dst, ref.mmap_base + foff, ref.expert_stride);
                        read_bytes += ref.expert_stride;
                    }
                    madvise(const_cast<uint8_t*>(ref.mmap_base + ref.base_file_offset),
                            (size_t)full_bytes, MADV_RANDOM);
                } else {
                    if (sweep_scratch_.size() < full_bytes) sweep_scratch_.resize(full_bytes);
                    if (!read_range(ref, ref.base_file_offset, full_bytes, sweep_scratch_.data(), read_bytes)) {
                        err = "ExpertPager: sequential sweep read failed";
                        return false;
                    }
                    for (uint32_t loc : cold_indices) {
                        uint8_t* dst = static_cast<uint8_t*>(out_proj_bufs[pi].contents) + (size_t)loc * ref.expert_stride;
                        memcpy(dst, sweep_scratch_.data() + (size_t)uniq[loc] * ref.expert_stride, ref.expert_stride);
                    }
                }
            }
        } else {
            for (size_t pi = 0; pi < spec.projs.size(); ++pi) {
                const auto& ref = spec.projs[pi];
                uint8_t* base_dst = static_cast<uint8_t*>(out_proj_bufs[pi].contents);
                for (size_t ci = 0; ci < cold_indices.size(); ) {
                    size_t cj = ci + 1;
                    while (cj < cold_indices.size() &&
                           cold_indices[cj] == cold_indices[cj - 1] + 1 &&
                           uniq[cold_indices[cj]] == uniq[cold_indices[cj - 1]] + 1 &&
                           (cj - ci) < 16) {
                        ++cj;
                    }
                    uint32_t loc0 = cold_indices[ci];
                    uint64_t offset = ref.base_file_offset + (uint64_t)uniq[loc0] * ref.expert_stride;
                    uint64_t nbytes = (uint64_t)(cj - ci) * ref.expert_stride;
                    if (!read_range(ref, offset, nbytes, base_dst + (size_t)loc0 * ref.expert_stride, read_bytes)) {
                        err = "ExpertPager: direct expert read failed";
                        return false;
                    }
                    ci = cj;
                }
            }
        }
        const double elapsed = now_ms() - t0;
        std::lock_guard<std::mutex> lock(stats_mu_);
        stats_.demand_hits += hits_local;
        stats_.prefetch_hits += pref_hits_local;
        stats_.demand_misses += cold_indices.size();
        stats_.late_reads += late_local;
        if (sweep_used) stats_.sweep_triggers++;
        stats_.ssd_bytes_read += read_bytes;
        stats_.useful_bytes_read += useful_bytes;
        stats_.stall_ms_total += elapsed;
        return true;
    }

    // Check which experts are cached vs in-flight vs cold misses
    struct PendingMiss {
        uint32_t local_idx;
        uint32_t expert_id;
        int      slot_idx;
    };
    std::vector<PendingMiss> misses;
    std::vector<int> pinned_slots(U, -1);
    uint64_t hits_local = 0, pref_hits_local = 0, late_local = 0;

    auto rollback_pinned_and_misses = [&](bool already_locked) {
        auto do_cleanup = [&]() {
            for (const auto& m : misses) {
                auto& s = slots_[m.slot_idx];
                if (s.in_flight) {
                    key_to_slot_.erase(s.key);
                    s.valid = false;
                    s.in_flight = false;
                    s.from_prefetch = false;
                    s.consumed = false;
                }
            }
            for (uint32_t ui = 0; ui < U; ++ui) {
                int si = pinned_slots[ui];
                if (si >= 0 && slots_[si].pin_count > 0) slots_[si].pin_count--;
            }
        };
        if (already_locked) {
            do_cleanup();
        } else {
            std::lock_guard<std::mutex> lk(mu_);
            do_cleanup();
        }
        inflight_cv_.notify_all();
    };

    {
        std::unique_lock<std::mutex> lk(mu_);
        for (uint32_t ui = 0; ui < U; ++ui) {
            CacheKey ck{layer_idx, uniq[ui]};
            auto it = key_to_slot_.find(ck);
            if (it != key_to_slot_.end()) {
                int si = it->second;
                // Wait if background prefetch is currently reading this slot
                if (slots_[si].in_flight) {
                    late_local++;
                    inflight_cv_.wait(lk, [&]() { return stop_ || !slots_[si].in_flight; });
                }
                if (slots_[si].valid && slots_[si].key == ck) {
                    slots_[si].pin_count++;
                    slots_[si].lru_tick = ++lru_clock_;
                    if (slots_[si].from_prefetch && !slots_[si].consumed) {
                        slots_[si].consumed = true;
                        pref_hits_local++;
                    } else {
                        hits_local++;
                    }
                    pinned_slots[ui] = si;
                    continue;
                }
            }
            // Cache miss -> reserve a slot now
            int si = allocate_slot_locked(spec.bytes_per_expert);
            if (si < 0) {
                rollback_pinned_and_misses(true);
                err = "ExpertPager: all cache slots pinned";
                return false;
            }
            slots_[si].key = ck;
            slots_[si].valid = false;
            slots_[si].in_flight = true;
            slots_[si].from_prefetch = false;
            slots_[si].consumed = true;
            slots_[si].pin_count = 1;
            slots_[si].lru_tick = ++lru_clock_;
            key_to_slot_[ck] = si;
            pinned_slots[ui] = si;
            misses.push_back({ui, uniq[ui], si});
        }
    }

    // Sort misses by expert_id for contiguous coalesced NVMe reads!
    std::sort(misses.begin(), misses.end(), [](const PendingMiss& a, const PendingMiss& b) {
        return a.expert_id < b.expert_id;
    });

    uint64_t bytes_read = 0;
    uint64_t useful_bytes = (uint64_t)misses.size() * spec.bytes_per_expert;

    // Contiguous coalesced read: merge adjacent expert_ids into single reads per projection!
    bool sweep_used = false;
    uint64_t total_experts = spec.projs.front().num_experts;
    if (mode_ >= EXP_PREFETCH_ADAPTIVE && U >= 384 && total_experts > 0 &&
        (float)misses.size() / (float)total_experts >= sweep_cold_threshold_) {
        sweep_used = true;
        uint64_t off_in_slot = 0;
        for (const auto& ref : spec.projs) {
            uint64_t full_bytes = total_experts * ref.expert_stride;
            if (io_backend_ == EXP_IO_MMAP && ref.mmap_base != nullptr) {
                for (const auto& m : misses) {
                    uint64_t foff = ref.base_file_offset + (uint64_t)m.expert_id * ref.expert_stride;
                    memcpy(slots_[m.slot_idx].data + off_in_slot, ref.mmap_base + foff, ref.expert_stride);
                    bytes_read += ref.expert_stride;
                }
            } else {
                if (sweep_scratch_.size() < full_bytes) sweep_scratch_.resize(full_bytes);
                if (!read_range(ref, ref.base_file_offset, full_bytes, sweep_scratch_.data(), bytes_read)) {
                    rollback_pinned_and_misses(false);
                    err = "ExpertPager: sweep read failed for layer " + std::to_string(layer_idx);
                    return false;
                }
                for (const auto& m : misses) {
                    memcpy(slots_[m.slot_idx].data + off_in_slot,
                           sweep_scratch_.data() + (size_t)m.expert_id * ref.expert_stride,
                           ref.expert_stride);
                }
            }
            off_in_slot += ref.expert_stride;
        }
    } else {
        size_t mi = 0;
        while (mi < misses.size()) {
            size_t mj = mi + 1;
            while (mj < misses.size() && misses[mj].expert_id == misses[mj - 1].expert_id + 1 && (mj - mi) < 16) {
                mj++;
            }
            if (mj - mi == 1) {
                if (!read_expert_into(spec, misses[mi].expert_id, slots_[misses[mi].slot_idx].data, bytes_read)) {
                    rollback_pinned_and_misses(false);
                    err = "ExpertPager: read failed for layer " + std::to_string(layer_idx);
                    return false;
                }
            } else {
                uint32_t run_len = (uint32_t)(mj - mi);
                uint32_t e0 = misses[mi].expert_id;
                uint64_t off_in_slot = 0;
                for (const auto& ref : spec.projs) {
                    size_t run_bytes = (size_t)ref.expert_stride * run_len;
                    if (sweep_scratch_.size() < run_bytes) sweep_scratch_.resize(run_bytes);
                    uint64_t foff = ref.base_file_offset + (uint64_t)e0 * ref.expert_stride;
                    if (!read_range(ref, foff, run_bytes, sweep_scratch_.data(), bytes_read)) {
                        rollback_pinned_and_misses(false);
                        err = "ExpertPager: coalesced read failed";
                        return false;
                    }
                    for (uint32_t r = 0; r < run_len; ++r) {
                        memcpy(slots_[misses[mi + r].slot_idx].data + off_in_slot,
                               sweep_scratch_.data() + (size_t)r * ref.expert_stride,
                               ref.expert_stride);
                    }
                    off_in_slot += ref.expert_stride;
                }
            }
            mi = mj;
        }
    }

    // Mark misses valid & copy all U active experts into contiguous Metal staging buffers
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& m : misses) {
            slots_[m.slot_idx].valid = true;
            slots_[m.slot_idx].in_flight = false;
        }
    }
    inflight_cv_.notify_all();

    for (uint32_t ui = 0; ui < U; ++ui) {
        const uint8_t* src = slots_[pinned_slots[ui]].data;
        uint64_t off_in_slot = 0;
        for (size_t pi = 0; pi < spec.projs.size(); ++pi) {
            uint8_t* dst = (uint8_t*)[out_proj_bufs[pi] contents] + (size_t)ui * spec.projs[pi].expert_stride;
            memcpy(dst, src + off_in_slot, spec.projs[pi].expert_stride);
            off_in_slot += spec.projs[pi].expert_stride;
        }
    }

    // Unpin slots
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (uint32_t ui = 0; ui < U; ++ui) {
            int si = pinned_slots[ui];
            if (si >= 0 && slots_[si].pin_count > 0) slots_[si].pin_count--;
        }
    }

    double elapsed_ms = now_ms() - t0;
    {
        std::lock_guard<std::mutex> slk(stats_mu_);
        stats_.demand_hits += hits_local;
        stats_.prefetch_hits += pref_hits_local;
        stats_.demand_misses += misses.size();
        stats_.late_reads += late_local;
        if (sweep_used) stats_.sweep_triggers++;
        stats_.ssd_bytes_read += bytes_read;
        stats_.useful_bytes_read += useful_bytes;
        stats_.stall_ms_total += elapsed_ms;
    }
    return true;
}

void ExpertPager::hint_prefetch(uint32_t target_layer, const uint32_t* predicted_ids, uint32_t count, uint64_t token_gen) {
    if (!enabled_ || workers_.empty()) return;
    if (layers_.find(target_layer) == layers_.end()) return;
    active_gen_.store(token_gen, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (uint32_t i = 0; i < count; ++i) {
            CacheKey ck{target_layer, predicted_ids[i]};
            if (key_to_slot_.find(ck) != key_to_slot_.end()) continue; // Already cached or in flight
            if (pref_q_.size() >= 128) break;
            pref_q_.push_back({target_layer, predicted_ids[i], token_gen});
            std::lock_guard<std::mutex> slk(stats_mu_);
            stats_.prefetch_submitted++;
        }
    }
    cv_.notify_all();
}

void ExpertPager::observe_and_predict_next(uint32_t cur_layer,
                                           const uint32_t* active_ids,
                                           uint32_t count,
                                           uint32_t max_layer_exclusive,
                                           uint64_t token_gen,
                                           uint32_t top_k_pred) {
    if (!enabled_ || workers_.empty()) return;
    // Update strictly causal EWMA hotness for cur_layer from observed active experts
    auto lit = layers_.find(cur_layer);
    if (lit != layers_.end() && !lit->second.projs.empty()) {
        uint32_t E = (uint32_t)lit->second.projs.front().num_experts;
        auto& scores = layer_hotness_[cur_layer];
        if (scores.size() != E) scores.assign(E, 0.0f);
        for (float& s : scores) s *= 0.92f;
        for (uint32_t i = 0; i < count; ++i) {
            if (active_ids[i] < E) scores[active_ids[i]] += 1.0f;
        }
    }
    uint32_t horizon = (mode_ == EXP_PREFETCH_L1) ? 1u :
                       (mode_ == EXP_PREFETCH_SPEC_BRANCH ? 3u : 2u);
    std::vector<uint32_t> preds;
    preds.reserve(top_k_pred);
    for (uint32_t d = 1; d <= horizon; ++d) {
        uint32_t tgt = cur_layer + d;
        if (tgt >= max_layer_exclusive) break;
        auto tlit = layers_.find(tgt);
        if (tlit == layers_.end() || tlit->second.projs.empty()) continue;
        auto hit = layer_hotness_.find(tgt);
        if (hit == layer_hotness_.end() || hit->second.empty()) continue;
        const auto& sc = hit->second;
        uint32_t E = (uint32_t)sc.size();
        uint32_t k = std::min(top_k_pred, E);
        preds.clear();
        std::vector<std::pair<float, uint32_t>> cand;
        cand.reserve(64);
        for (uint32_t e = 0; e < E; ++e) {
            if (sc[e] > 0.15f) cand.push_back({sc[e], e});
        }
        if (cand.empty()) continue;
        if (cand.size() > k) {
            std::partial_sort(cand.begin(), cand.begin() + k, cand.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
            cand.resize(k);
        } else {
            std::sort(cand.begin(), cand.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
        }
        for (const auto& p : cand) preds.push_back(p.second);
        hint_prefetch(tgt, preds.data(), (uint32_t)preds.size(), token_gen);
    }
}

void ExpertPager::cancel_stale(uint64_t min_gen) {
    if (!enabled_ || workers_.empty()) return;
    active_gen_.store(min_gen, std::memory_order_release);
    std::lock_guard<std::mutex> lk(mu_);
    size_t before = pref_q_.size();
    pref_q_.erase(
        std::remove_if(pref_q_.begin(), pref_q_.end(),
                       [min_gen](const PrefetchReq& r) { return r.gen < min_gen; }),
        pref_q_.end());
    size_t dropped = before - pref_q_.size();
    if (dropped) {
        std::lock_guard<std::mutex> slk(stats_mu_);
        stats_.prefetch_cancelled += dropped;
    }
}

void ExpertPager::drain_prefetch() {
    if (!enabled_ || workers_.empty()) return;
    std::unique_lock<std::mutex> lk(mu_);
    inflight_cv_.wait(lk, [&]() {
        if (stop_) return true;
        for (const auto& s : slots_) {
            if (s.in_flight) return false;
        }
        return inflight_bytes_.load(std::memory_order_acquire) == 0;
    });
}

void ExpertPager::worker_loop() {
    while (true) {
        PrefetchReq req{};
        int slot_idx = -1;
        const ExpertLayerSpec* spec_ptr = nullptr;

        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&]() { return stop_ || !pref_q_.empty(); });
            if (stop_) break;
            req = pref_q_.front();
            pref_q_.pop_front();

            if (req.gen < active_gen_.load(std::memory_order_acquire)) {
                std::lock_guard<std::mutex> slk(stats_mu_);
                stats_.prefetch_cancelled++;
                continue;
            }
            auto lit = layers_.find(req.layer);
            if (lit == layers_.end()) continue;
            spec_ptr = &lit->second;
            if (inflight_bytes_.load(std::memory_order_relaxed) + spec_ptr->bytes_per_expert > max_outstanding_bytes_) {
                std::lock_guard<std::mutex> slk(stats_mu_);
                stats_.prefetch_cancelled++;
                continue;
            }
            CacheKey ck{req.layer, req.expert};
            if (key_to_slot_.find(ck) != key_to_slot_.end()) continue;
            slot_idx = allocate_slot_locked(spec_ptr->bytes_per_expert);
            if (slot_idx < 0) continue;
            slots_[slot_idx].key = ck;
            slots_[slot_idx].valid = false;
            slots_[slot_idx].in_flight = true;
            slots_[slot_idx].from_prefetch = true;
            slots_[slot_idx].consumed = false;
            slots_[slot_idx].lru_tick = ++lru_clock_;
            key_to_slot_[ck] = slot_idx;
            inflight_bytes_.fetch_add(spec_ptr->bytes_per_expert, std::memory_order_relaxed);
        }

        uint64_t bytes_read = 0;
        bool ok = read_expert_into(*spec_ptr, req.expert, slots_[slot_idx].data, bytes_read);

        // Update stats BEFORE clearing in_flight/inflight_bytes_ and notifying drain_prefetch()!
        if (ok) {
            std::lock_guard<std::mutex> slk(stats_mu_);
            stats_.prefetch_completed++;
            stats_.ssd_bytes_read += bytes_read;
        }

        {
            std::lock_guard<std::mutex> lk(mu_);
            slots_[slot_idx].in_flight = false;
            if (ok) {
                slots_[slot_idx].valid = true;
            } else {
                key_to_slot_.erase(slots_[slot_idx].key);
                slots_[slot_idx].valid = false;
            }
            inflight_bytes_.fetch_sub(spec_ptr->bytes_per_expert, std::memory_order_release);
        }
        inflight_cv_.notify_all();
    }
}

void ExpertPager::end_token_accounting(double token_stall_ms) {
    std::lock_guard<std::mutex> slk(stats_mu_);
    stats_.per_token_stall_ms.push_back(token_stall_ms);
}

ExpertPagerStats ExpertPager::snapshot_stats() const {
    std::lock_guard<std::mutex> slk(stats_mu_);
    return stats_;
}

void ExpertPager::reset_stats() {
    std::lock_guard<std::mutex> slk(stats_mu_);
    stats_ = ExpertPagerStats{};
}

} // namespace be

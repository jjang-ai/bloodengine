#import "be_engram.h"
#import <dispatch/dispatch.h>

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>

namespace be {

// ============================================================================
// Exact NumPy SeedSequence + PCG64 (XSL-RR) + Lemire bounded_u64
// Matches `np.random.default_rng(seed).integers(0, bound, dtype=np.int64)` bit-for-bit!
// ============================================================================
static inline uint32_t hashmix(uint32_t value, uint32_t& hash_const) {
    value ^= hash_const;
    hash_const *= 0x931e8875u;
    value *= hash_const;
    value ^= value >> 16;
    return value;
}

static inline uint32_t mix_u32(uint32_t x, uint32_t y) {
    uint32_t res = 0xca01f9ddu * x - 0x4973f715u * y;
    res ^= res >> 16;
    return res;
}

NumpyPCG64::NumpyPCG64(uint64_t seed) {
    // NumPy SeedSequence(seed, pool_size=4)
    std::vector<uint32_t> entropy;
    uint64_t s = seed;
    if (s == 0) {
        entropy.push_back(0u);
    } else {
        while (s > 0) {
            entropy.push_back((uint32_t)(s & 0xFFFFFFFFULL));
            s >>= 32;
        }
    }
    uint32_t pool[4] = {0, 0, 0, 0};
    uint32_t hash_const = 0x43b0d7e5u;
    for (int i = 0; i < 4; ++i) {
        uint32_t v = (i < (int)entropy.size()) ? entropy[i] : 0u;
        pool[i] = hashmix(v, hash_const);
    }
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            if (i != j) pool[j] = mix_u32(pool[j], hashmix(pool[i], hash_const));
        }
    }
    for (size_t i = 4; i < entropy.size(); ++i) {
        for (int j = 0; j < 4; ++j) {
            pool[j] = mix_u32(pool[j], hashmix(entropy[i], hash_const));
        }
    }

    // generate_state(4, dtype=uint64) -> 8 uint32 words (NumPy INIT_B / MULT_B)
    uint32_t hc2 = 0x8b51f9ddu;
    uint32_t out32[8];
    for (int i = 0; i < 8; ++i) {
        uint32_t dv = pool[i % 4];
        dv ^= hc2;
        hc2 *= 0x58f38dedu;
        dv *= hc2;
        dv ^= dv >> 16;
        out32[i] = dv;
    }
    uint64_t st[4];
    for (int i = 0; i < 4; ++i) {
        st[i] = (uint64_t)out32[2 * i] | ((uint64_t)out32[2 * i + 1] << 32);
    }
    // NumPy PCG64.__init__: initstate = (st[0] << 64) | st[1], initseq = (st[2] << 64) | st[3]
    __uint128_t initstate = ((__uint128_t)st[0] << 64) | (__uint128_t)st[1];
    __uint128_t initseq   = ((__uint128_t)st[2] << 64) | (__uint128_t)st[3];

    const __uint128_t MULT = ((__uint128_t)2549297995355413924ULL << 64) | (__uint128_t)4865540595714422341ULL;
    state = 0;
    inc = (initseq << 1) | 1u;
    state = state * MULT + inc;
    state += initstate;
    state = state * MULT + inc;
}

uint64_t NumpyPCG64::next_u64() {
    const __uint128_t MULT = ((__uint128_t)2549297995355413924ULL << 64) | (__uint128_t)4865540595714422341ULL;
    state = state * MULT + inc;
    uint64_t x = (uint64_t)(state >> 64) ^ (uint64_t)state;
    uint32_t rot = (uint32_t)(state >> 122);
    return (x >> rot) | (x << ((-rot) & 63u));
}

uint64_t NumpyPCG64::bounded_u64(uint64_t bound) {
    // NumPy random_bounded_uint64_lemire with rng = bound - 1!
    uint64_t rng = bound - 1ULL;
    if (rng == 0ULL) return 0ULL;
    if (rng == UINT64_MAX) return next_u64();
    uint64_t range = rng + 1ULL;
    __uint128_t m = (__uint128_t)next_u64() * (__uint128_t)range;
    uint64_t l = (uint64_t)m;
    if (l < range) {
        uint64_t t = (uint64_t)(0ULL - range) % range;
        while (l < t) {
            m = (__uint128_t)next_u64() * (__uint128_t)range;
            l = (uint64_t)m;
        }
    }
    return (uint64_t)(m >> 64);
}

// ============================================================================
// EngramTable (Direct SSD F_NOCACHE Coalesced Pread + Host Cache)
// ============================================================================
EngramTable::~EngramTable() {
    close_fd();
}

void EngramTable::close_fd() {
    if (fd_ >= 0) {
        close(fd_);
        fd_ = -1;
    }
}

bool EngramTable::init(const SafetensorsRepo& repo,
                       const std::string& tensor_name,
                       uint32_t cache_slots,
                       bool use_nocache,
                       std::string& err) {
    close_fd();
    const TensorInfo* ti = repo.find(tensor_name);
    if (!ti || ti->shape.size() != 2) {
        err = "EngramTable: missing or non-2D tensor " + tensor_name;
        return false;
    }
    num_rows_ = (uint64_t)ti->shape[0];
    head_dim_ = (uint32_t)ti->shape[1];
    row_bytes_ = head_dim_ * 2u; // BF16
    base_offset_ = ti->file_offset;
    table_bytes_ = ti->nbytes;

    std::string path = repo.shard_path(ti->shard_idx);
    fd_ = open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        err = "EngramTable: open failed for " + path;
        return false;
    }
    if (use_nocache) {
        fcntl(fd_, F_NOCACHE, 1);
    }

    // Power-of-two direct-mapped host cache (default 131072 slots = 24 MiB/table, 96 MiB total)
    cache_slots_ = 0;
    if (cache_slots > 0) {
        uint32_t p2 = 1;
        while (p2 < cache_slots) p2 <<= 1;
        cache_slots_ = p2;
        cache_mask_ = p2 - 1u;
        cache_keys_.assign(cache_slots_, -1LL);
        cache_vals_.assign((size_t)cache_slots_ * head_dim_, 0u);
    }
    return true;
}

static inline float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

bool EngramTable::gather(const std::vector<int64_t>& row_ids,
                         std::vector<float>& out_f32,
                         uint64_t& out_ssd_bytes,
                         uint64_t& out_hits,
                         uint64_t& out_misses,
                         std::string& err) {
    size_t N = row_ids.size();
    out_f32.resize(N * head_dim_);
    out_ssd_bytes = 0;
    out_hits = 0;
    out_misses = 0;
    if (N == 0) return true;

    // Deduplicate requested row IDs
    struct ReqItem { int64_t row; size_t orig_idx; };
    std::vector<ReqItem> items(N);
    for (size_t i = 0; i < N; ++i) items[i] = {row_ids[i], i};
    std::sort(items.begin(), items.end(), [](const ReqItem& a, const ReqItem& b) {
        return a.row < b.row;
    });

    std::vector<int64_t> uniq_rows;
    uniq_rows.reserve(N);
    std::vector<size_t> orig_to_uniq(N);
    for (size_t i = 0; i < N; ++i) {
        if (i == 0 || items[i].row != items[i - 1].row) {
            uniq_rows.push_back(items[i].row);
        }
        orig_to_uniq[items[i].orig_idx] = uniq_rows.size() - 1;
    }

    size_t U = uniq_rows.size();
    std::vector<uint16_t> uniq_bf16(U * head_dim_);
    std::vector<size_t> miss_u_idx;
    miss_u_idx.reserve(U);

    if (cache_slots_ > 0) {
        std::lock_guard<std::mutex> lk(cache_mu_);
        for (size_t u = 0; u < U; ++u) {
            int64_t r = uniq_rows[u];
            uint32_t slot = (uint32_t)(((uint64_t)r * 2654435761ULL) >> 8) & cache_mask_;
            if (cache_keys_[slot] == r) {
                memcpy(uniq_bf16.data() + u * head_dim_, cache_vals_.data() + (size_t)slot * head_dim_, row_bytes_);
                out_hits++;
            } else {
                miss_u_idx.push_back(u);
            }
        }
    } else {
        for (size_t u = 0; u < U; ++u) miss_u_idx.push_back(u);
    }

    out_misses = miss_u_idx.size();
    // Build coalesced F_NOCACHE pread spans (gap <= 16 KiB, span <= 64 KiB), then issue ALL spans
    // in parallel via GCD dispatch_apply (QD=N NVMe burst instead of serial QD=1 latency!).
    constexpr uint64_t kGapMax  = 16384ULL;
    constexpr uint64_t kSpanMax = 65536ULL;
    struct ReadSpan { size_t mi, mj; int64_t r0; uint64_t span_bytes; };
    std::vector<ReadSpan> spans;
    spans.reserve(miss_u_idx.size());

    size_t mi = 0;
    while (mi < miss_u_idx.size()) {
        int64_t r0 = uniq_rows[miss_u_idx[mi]];
        size_t mj = mi + 1;
        while (mj < miss_u_idx.size()) {
            int64_t rprev = uniq_rows[miss_u_idx[mj - 1]];
            int64_t rcur  = uniq_rows[miss_u_idx[mj]];
            uint64_t gap  = (uint64_t)(rcur - rprev - 1) * row_bytes_;
            uint64_t span = (uint64_t)(rcur - r0 + 1) * row_bytes_;
            if (gap <= kGapMax && span <= kSpanMax) mj++;
            else break;
        }
        int64_t r1 = uniq_rows[miss_u_idx[mj - 1]];
        spans.push_back({mi, mj, r0, (uint64_t)(r1 - r0 + 1) * row_bytes_});
        mi = mj;
    }

    std::atomic<uint64_t> ssd_acc{0};
    std::atomic<int> io_failed{0};
    std::atomic<uint64_t>* ssd_acc_p = &ssd_acc;
    std::atomic<int>* io_failed_p = &io_failed;
    uint16_t* uniq_dst = uniq_bf16.data();
    const ReadSpan* spans_p = spans.data();
    const size_t* miss_p = miss_u_idx.data();
    const int64_t* urows_p = uniq_rows.data();
    int fd_local = fd_;
    uint64_t base_off_local = base_offset_;
    uint64_t row_bytes_local = row_bytes_;
    uint32_t head_dim_local = head_dim_;
    if (!spans.empty()) {
        dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        dispatch_apply(spans.size(), q, ^(size_t si) {
            const ReadSpan& sp = spans_p[si];
            std::vector<uint8_t> sbuf((size_t)sp.span_bytes);
            uint64_t rem = sp.span_bytes;
            uint8_t* p = sbuf.data();
            uint64_t cur_off = base_off_local + (uint64_t)sp.r0 * row_bytes_local;
            while (rem > 0) {
                ssize_t n = pread(fd_local, p, (size_t)rem, (off_t)cur_off);
                if (n <= 0) { io_failed_p->store(1, std::memory_order_relaxed); return; }
                p += n; cur_off += (uint64_t)n; rem -= (uint64_t)n;
                ssd_acc_p->fetch_add((uint64_t)n, std::memory_order_relaxed);
            }
            for (size_t k = sp.mi; k < sp.mj; ++k) {
                size_t u = miss_p[k];
                int64_t rk = urows_p[u];
                uint64_t rel = (uint64_t)(rk - sp.r0) * row_bytes_local;
                memcpy(uniq_dst + u * head_dim_local, sbuf.data() + rel, row_bytes_local);
            }
        });
    }
    if (io_failed.load()) {
        err = "EngramTable: parallel pread failed";
        return false;
    }
    out_ssd_bytes += ssd_acc.load();

    // Insert misses into host cache
    if (cache_slots_ > 0 && !miss_u_idx.empty()) {
        std::lock_guard<std::mutex> lk(cache_mu_);
        for (size_t u : miss_u_idx) {
            int64_t r = uniq_rows[u];
            uint32_t slot = (uint32_t)(((uint64_t)r * 2654435761ULL) >> 8) & cache_mask_;
            cache_keys_[slot] = r;
            memcpy(cache_vals_.data() + (size_t)slot * head_dim_, uniq_bf16.data() + u * head_dim_, row_bytes_);
        }
    }

    // Scatter & convert BF16 -> FP32
    for (size_t i = 0; i < N; ++i) {
        const uint16_t* src = uniq_bf16.data() + orig_to_uniq[i] * head_dim_;
        float* dst = out_f32.data() + i * head_dim_;
        for (uint32_t d = 0; d < head_dim_; ++d) dst[d] = bf16_bits_to_f32(src[d]);
    }
    return true;
}

// ============================================================================
// EngramManager (Hasher + 4 SSD Tables + Fused GPU Weights + Async Prefetch)
// ============================================================================
static bool read_full_tensor(const SafetensorsRepo& repo, const std::string& name,
                             std::vector<uint8_t>& out, std::string& err) {
    const TensorInfo* ti = repo.find(name);
    if (!ti) { err = "Missing tensor: " + name; return false; }
    out.resize((size_t)ti->nbytes);
    return repo.read_tensor_bytes(*ti, out.data(), 0, ti->nbytes, false, err);
}

bool EngramManager::init(MetalContext& ctx,
                         const SafetensorsRepo& repo,
                         const JsonVal& text_cfg,
                         uint32_t pad_token_id,
                         uint32_t image_token_id,
                         uint32_t video_token_id,
                         bool use_nocache,
                         std::string& err) {
    vocab_size_ = (uint32_t)text_cfg.get("vocab_size").as_i64(120832);
    pad_id_ = pad_token_id;
    image_id_ = image_token_id;
    video_id_ = video_token_id;
    max_ngram_ = (uint32_t)text_cfg.get("engram_max_ngram_size").as_i64(3);
    n_heads_per_ngram_ = (uint32_t)text_cfg.get("engram_n_head_per_ngram").as_i64(8);
    int64_t seed_base = text_cfg.get("engram_seed").as_i64(0);

    const JsonVal& lids_j = text_cfg.get("engram_layer_ids");
    if (lids_j.type != JsonVal::J_ARR || lids_j.arr.empty()) {
        err = "EngramManager: missing engram_layer_ids";
        return false;
    }

    // Load lookup_table from first engram layer
    uint32_t first_zidx = (uint32_t)(lids_j.arr[0].as_i64() - 1);
    std::string lt_key = "model.layers." + std::to_string(first_zidx) + ".engram_layer.lookup_table";
    std::vector<uint8_t> lt_raw;
    if (!read_full_tensor(repo, lt_key, lt_raw, err)) return false;
    size_t raw_len = lt_raw.size() / sizeof(int32_t);
    const int32_t* lt_i32 = (const int32_t*)lt_raw.data();
    int32_t max_c = 0;
    for (size_t i = 0; i < raw_len; ++i) if (lt_i32[i] > max_c) max_c = lt_i32[i];
    compressed_vocab_size_ = (uint32_t)max_c + 1u;
    compressed_pad_id_ = (pad_id_ < raw_len) ? (int64_t)lt_i32[pad_id_] : 0LL;

    size_t full_len = std::max<size_t>(vocab_size_, raw_len);
    lookup_table_.assign(full_len, compressed_pad_id_);
    for (size_t i = 0; i < raw_len; ++i) lookup_table_[i] = (int64_t)lt_i32[i];

    uint64_t half_bound = std::max<uint64_t>(1ULL, ((uint64_t)INT64_MAX / (uint64_t)compressed_vocab_size_) / 2ULL);

    const JsonVal& primes_map = text_cfg.get("engram_layer_head_vocab_sizes");
    uint32_t D = (uint32_t)text_cfg.get("hidden_size").as_i64(3072);
    uint32_t n_heads = (max_ngram_ - 1u) * n_heads_per_ngram_;
    uint32_t hdim = (uint32_t)text_cfg.get("engram_n_embed_per_ngram").as_i64(768) / n_heads_per_ngram_;

    layers_.clear();
    layer_order_.clear();
    total_table_bytes_ = 0;

    for (const auto& lid_v : lids_j.arr) {
        int64_t lid = lid_v.as_i64();
        uint32_t zidx = (uint32_t)(lid - 1);
        layer_order_.push_back(zidx);

        // Compute exact bit-identical multipliers via NumpyPCG64
        NumpyPCG64 rng((uint64_t)(seed_base + 10007LL * lid));
        std::vector<int64_t> ms(max_ngram_);
        for (uint32_t k = 0; k < max_ngram_; ++k) {
            ms[k] = (int64_t)(rng.bounded_u64(half_bound) * 2ULL + 1ULL);
        }
        mults_[zidx] = std::move(ms);

        // Parse primes & cumulative offsets for this layer
        const JsonVal& pm = primes_map.get(std::to_string(lid));
        if (pm.type != JsonVal::J_ARR) { err = "Missing engram primes for layer " + std::to_string(lid); return false; }
        std::vector<int64_t> flat_p;
        for (const auto& row : pm.arr) {
            for (const auto& pv : row.arr) flat_p.push_back(pv.as_i64());
        }
        std::vector<int64_t> offs(flat_p.size(), 0);
        for (size_t i = 1; i < flat_p.size(); ++i) offs[i] = offs[i - 1] + flat_p[i - 1];
        primes_[zidx] = std::move(flat_p);
        offsets_[zidx] = std::move(offs);

        // Initialize EngramLayerWeights + direct SSD table
        layers_.emplace_back();
        EngramLayerWeights& lw = layers_.back();
        lw.layer_idx = zidx;
        lw.layer_id_1 = (uint32_t)lid;
        lw.n_heads = n_heads;
        lw.head_dim = hdim;
        lw.engram_dim = n_heads * hdim;
        lw.hidden_size = D;

        std::string pfx = "model.layers." + std::to_string(zidx) + ".engram_layer.";
        if (!lw.table.init(repo, pfx + "multi_head_embedding.embedding.weight", 131072, use_nocache, err)) {
            return false;
        }
        total_table_bytes_ += lw.table.table_bytes();

        // Stack lookup_per_head_norms [16, 96] bf16
        lw.head_norm_stack = ctx.alloc_shared((size_t)n_heads * hdim * 2ULL);
        for (uint32_t h = 0; h < n_heads; ++h) {
            std::vector<uint8_t> buf;
            if (!read_full_tensor(repo, pfx + "lookup_per_head_norms." + std::to_string(h) + ".weight", buf, err)) return false;
            memcpy((uint8_t*)[lw.head_norm_stack contents] + (size_t)h * hdim * 2ULL, buf.data(), (size_t)hdim * 2ULL);
        }

        // Fuse [value_proj; key_projs.0..3] into ONE [5*D, engram_dim] BF16 linear + bias!
        lw.vk_proj.kind = QuantMatrix::BF16;
        lw.vk_proj.E = 1;
        lw.vk_proj.N = 5u * D;
        lw.vk_proj.K = lw.engram_dim;
        lw.vk_proj.weight = ctx.alloc_shared((size_t)5u * D * lw.engram_dim * 2ULL);
        lw.vk_proj.bias   = ctx.alloc_shared((size_t)5u * D * 2ULL);
        {
            std::vector<std::string> names = {
                pfx + "value_proj", pfx + "key_projs.0", pfx + "key_projs.1", pfx + "key_projs.2", pfx + "key_projs.3"
            };
            size_t w_stride = (size_t)D * lw.engram_dim * 2ULL;
            size_t b_stride = (size_t)D * 2ULL;
            for (size_t s = 0; s < 5; ++s) {
                std::vector<uint8_t> wb, bb;
                if (!read_full_tensor(repo, names[s] + ".weight", wb, err)) return false;
                if (!read_full_tensor(repo, names[s] + ".bias",   bb, err)) return false;
                memcpy((uint8_t*)[lw.vk_proj.weight contents] + s * w_stride, wb.data(), w_stride);
                memcpy((uint8_t*)[lw.vk_proj.bias contents]   + s * b_stride, bb.data(), b_stride);
            }
        }

        lw.pre_gamma = ctx.load_tensor_buf(repo, pfx + "unified_pre_gamma", nullptr, false, err);
        if (!lw.pre_gamma) return false;

        lw.norm_key_stack   = ctx.alloc_shared((size_t)4u * D * 2ULL);
        lw.norm_query_stack = ctx.alloc_shared((size_t)4u * D * 2ULL);
        lw.hc_scales_stack  = ctx.alloc_shared((size_t)4u * D * 2ULL);
        for (uint32_t c = 0; c < 4; ++c) {
            std::vector<uint8_t> b1, b2, b3;
            if (!read_full_tensor(repo, pfx + "norm_key." + std::to_string(c) + ".weight", b1, err)) return false;
            if (!read_full_tensor(repo, pfx + "norm_query." + std::to_string(c) + ".weight", b2, err)) return false;
            if (!read_full_tensor(repo, pfx + "unified_per_hc_scales." + std::to_string(c), b3, err)) return false;
            size_t off = (size_t)c * D * 2ULL;
            memcpy((uint8_t*)[lw.norm_key_stack contents] + off, b1.data(), (size_t)D * 2ULL);
            memcpy((uint8_t*)[lw.norm_query_stack contents] + off, b2.data(), (size_t)D * 2ULL);
            memcpy((uint8_t*)[lw.hc_scales_stack contents] + off, b3.data(), (size_t)D * 2ULL);
        }

        layer_map_[zidx] = layers_.size() - 1;
    }

    return true;
}

EngramManager::PrefetchBatch EngramManager::start_prefetch(const uint32_t* token_ids, uint32_t L,
                                                           const std::vector<int64_t>& prev_tail) {
    PrefetchBatch batch;
    batch.valid_mask.resize(L);

    uint32_t n = max_ngram_;
    std::vector<int64_t> buf((size_t)(n - 1u) + L, compressed_pad_id_);
    if (!prev_tail.empty() && n > 1) {
        size_t take = std::min<size_t>(n - 1u, prev_tail.size());
        for (size_t i = 0; i < take; ++i) {
            buf[(n - 1u) - take + i] = prev_tail[prev_tail.size() - take + i];
        }
    }
    for (uint32_t t = 0; t < L; ++t) {
        uint32_t id = token_ids[t];
        buf[(n - 1u) + t] = (id < lookup_table_.size()) ? lookup_table_[id] : compressed_pad_id_;
        batch.valid_mask[t] = (id != pad_id_ && id != image_id_ && id != video_id_) ? 1u : 0u;
    }
    batch.new_tail.resize(n - 1u);
    for (uint32_t i = 0; i < n - 1u; ++i) {
        batch.new_tail[i] = buf[buf.size() - (n - 1u) + i];
    }

    // Compute exact hash row indices for each Engram layer & launch async SSD gather!
    for (uint32_t zidx : layer_order_) {
        const auto& mult = mults_[zidx];
        const auto& prm  = primes_[zidx];
        const auto& off  = offsets_[zidx];
        uint32_t Htot = (uint32_t)prm.size(); // 16
        std::vector<int64_t> rows((size_t)L * Htot);

        for (uint32_t t = 0; t < L; ++t) {
            int64_t t0 = buf[(n - 1u) + t];
            int64_t rolling = (int64_t)((uint64_t)t0 * (uint64_t)mult[0]);
            uint32_t col = 0;
            for (uint32_t k = 1; k < n; ++k) {
                int64_t tk = buf[(n - 1u - k) + t];
                int64_t pk = (int64_t)((uint64_t)tk * (uint64_t)mult[k]);
                rolling ^= pk;
                for (uint32_t h = 0; h < n_heads_per_ngram_; ++h) {
                    int64_t p = prm[col];
                    // Exact Python/NumPy Euclidean non-negative modulo for signed int64!
                    int64_t r = rolling % p;
                    if (r < 0) r += p;
                    rows[(size_t)t * Htot + col] = r + off[col];
                    col++;
                }
            }
        }

        EngramLayerWeights* lwp = &layers_[layer_map_[zidx]];
        batch.futures[zidx] = std::async(std::launch::async, [this, lwp, rows = std::move(rows)]() mutable {
            EngramPrefetchResult res;
            res.ok = lwp->table.gather(rows, res.raw_embeds, res.ssd_bytes, res.hits, res.misses, res.err);
            total_ssd_bytes.fetch_add(res.ssd_bytes, std::memory_order_relaxed);
            total_hits.fetch_add(res.hits, std::memory_order_relaxed);
            total_misses.fetch_add(res.misses, std::memory_order_relaxed);
            return res;
        });
    }
    return batch;
}

} // namespace be

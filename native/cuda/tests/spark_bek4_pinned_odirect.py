"""CPU tests for bounded pinned O_DIRECT BEK3/BEK4 prefix loading."""
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from host_loader import build_loader, dense, forward_source, shard


def enable_qwen4_and_hooks(source):
    # Keep the production Qwen4 state tail size/copy paths alongside mockable
    # cudaHostAlloc / open / pread / fstat hooks so every fallback branch is exercised.
    start = source.index("template <class... A> bool load", source.index("struct Qwen4Runtime {"))
    runtime = r"""
    bool loaded = true;
    unsigned idx_block_size = 4, idx_hd = 1, Hkv_loc = 1, Hd = 32, hc_flat = 1;
    unsigned gdn_conv_dim = 1, gdn_conv_k = 2, gdn_hv = 3, gdn_dk = 256, gdn_dv = 512;
    unsigned last_h4_pos = 0;
    bool has_prev_h4 = false;
    std::vector<float> gdn_state;
    float last = 0, *d_last_h4 = &last;
    struct { unsigned kv_len; bool engaged; } mtp{};
    struct {
        bool active = false;
        unsigned hist, conv_k, ngram_size;
        float* d_conv_st = nullptr;
        void sync_hist_from_gpu(...) {}
        void sync_hist_to_gpu(...) {}
    } ple{};
    struct Layer {
        bool is_qsa = false;
        bool has_indexer = false;
        unsigned idx_pooled_done = 0;
        unsigned idx_raw_valid_from = 0;
        float *d_gdn_ssm_st = nullptr, *d_gdn_conv_st = nullptr;
        float *d_idx_k_cache_f32 = nullptr, *d_idx_k_pool = nullptr;
        void *d_k_cache = nullptr, *d_v_cache = nullptr, *d_k_scale = nullptr, *d_v_scale = nullptr;
    } layers[2];
    std::vector<float> keys, pool;

    template<class E, class T, class C, class... A>
    bool load(E* e, T& store, C, A&&...) {
        std::vector<uint8_t> weight;
        if (!store.read_tensor_host("model.norm.weight", weight)) return false;
        e->info.hidden_size = e->info.head_dim = e->inter_loc = 32;
        e->info.num_kv_heads = e->info.num_q_heads = e->kv_heads_loc = e->q_heads_loc = 1;
        e->info.vocab_size = 137;
        keys.resize(e->opts.max_seq_len);
        pool.resize(keys.size() / idx_block_size);
        gdn_state.assign(size_t(gdn_hv) * gdn_dk * gdn_dv, 0.0f);
        layers[0].d_gdn_ssm_st = gdn_state.data();
        layers[1].is_qsa = true;
        layers[1].has_indexer = true;
        layers[1].d_idx_k_cache_f32 = keys.data();
        layers[1].d_idx_k_pool = pool.data();
        return true;
    }
    template<class... A> void reset_state(A&&...) {
        layers[1].idx_pooled_done = 0;
        layers[1].idx_raw_valid_from = 0;
        last = 0;
        std::fill(gdn_state.begin(), gdn_state.end(), 0.0f);
        std::fill(keys.begin(), keys.end(), 0);
        std::fill(pool.begin(), pool.end(), 0);
    }
    template<class E> bool forward_rows(E* e, const int32_t* ids, const int32_t*, unsigned n,
                                       unsigned pos, const int32_t*, bool logits) {
        auto& done = layers[1].idx_pooled_done;
        done = std::min(done, pos / idx_block_size);
        for (unsigned i = 0; i < n; ++i) {
            const unsigned p = pos + i;
            keys[p] = ids[i] + 1;
            if ((p + 1) % idx_block_size == 0) {
                float sum = 0;
                for (unsigned j = 0; j < idx_block_size; ++j) sum += keys[p - j];
                pool.at(done++) = sum;
            }
            gdn_state[0] = float((3 * int(gdn_state[0]) + ids[i] + int(last)) % 137);
            last = float((int(gdn_state[0]) + (done ? int(pool[done - 1]) : 0)) % 137);
        }
        if (logits) e->d_argmax[0] = int(last);
        return true;
    }
"""
    source = source[:start] + runtime + source[source.index("    void free_gpu()", start):]
    source = source.replace("#if defined(__CUDACC__)\n    bool cacheable", "#if 1\n    bool cacheable")
    for func in ("static size_t spark_state_tail_bytes(", "static bool spark_copy_state_tail("):
        guard = source.index("#if defined(__CUDACC__)", source.index(func))
        other = source.index("} else if (e->frontier_kind == 2u", guard)
        end = source.rindex("}", other, source.index("#else", other))
        source = source[:guard] + "#if 1" + source[source.index("\n", guard):other] + source[end:]

    hooks = r"""
#include <unordered_map>
static bool     g_fail_pin_alloc = false;
static bool     g_unalign_pin = false;
static bool     g_fail_open_dio = false;
static int      g_fail_pread_dio_errno = 0;
static bool     g_mutate_post_fstat = false;
static uint64_t g_pin_alloc_calls = 0u;
static uint64_t g_pin_free_calls = 0u;
static size_t   g_pin_live_bytes = 0u;
static size_t   g_pin_peak_bytes = 0u;
static uint64_t g_open_dio_calls = 0u;
static uint64_t g_open_buf_calls = 0u;
static uint64_t g_pread_calls = 0u;
static uint64_t g_fstat_calls = 0u;
static std::unordered_map<void*, std::pair<void*, size_t>> g_pin_map;
static std::unordered_map<int, bool> g_fd_is_dio;

template<class T>
static cudaError_t test_host_alloc(T** ptr, size_t bytes, unsigned) {
    ++g_pin_alloc_calls;
    if (g_fail_pin_alloc) {
        *ptr = nullptr;
        return cudaErrorMemoryAllocation;
    }
    void* raw = nullptr;
    const size_t alloc_b = g_unalign_pin ? (bytes + 64u) : bytes;
    if (posix_memalign(&raw, 4096u, alloc_b) != 0 || !raw) {
        *ptr = nullptr;
        return cudaErrorMemoryAllocation;
    }
    memset(raw, 0, alloc_b);
    void* ret = g_unalign_pin ? static_cast<uint8_t*>(raw) + 16u : raw;
    g_pin_map[ret] = { raw, bytes };
    g_pin_live_bytes += bytes;
    if (g_pin_live_bytes > g_pin_peak_bytes) g_pin_peak_bytes = g_pin_live_bytes;
    *ptr = static_cast<T*>(ret);
    return cudaSuccess;
}

static cudaError_t test_host_free(void* p) {
    if (!p) return cudaSuccess;
    ++g_pin_free_calls;
    auto it = g_pin_map.find(p);
    if (it != g_pin_map.end()) {
        g_pin_live_bytes -= it->second.second;
        void* raw = it->second.first;
        g_pin_map.erase(it);
        free(raw);
        return cudaSuccess;
    }
    free(p);
    return cudaSuccess;
}

static int test_prefix_open(const char* path, int flags) {
#if defined(__linux__) && defined(O_DIRECT)
    const bool is_dio = (flags & O_DIRECT) != 0;
#else
    const bool is_dio = false;
#endif
    if (is_dio) {
        ++g_open_dio_calls;
        if (g_fail_open_dio) {
            errno = EINVAL;
            return -1;
        }
    } else {
        ++g_open_buf_calls;
    }
    int fd = ::open(path, flags);
    if (fd >= 0) g_fd_is_dio[fd] = is_dio;
    return fd;
}

static ssize_t test_prefix_pread(int fd, void* buf, size_t count, off_t offset) {
    ++g_pread_calls;
    auto it = g_fd_is_dio.find(fd);
    if (it != g_fd_is_dio.end() && it->second && g_fail_pread_dio_errno != 0) {
        errno = g_fail_pread_dio_errno;
        return -1;
    }
    return ::pread(fd, buf, count, offset);
}

static int test_prefix_fstat(int fd, struct stat* st) {
    ++g_fstat_calls;
    int rc = ::fstat(fd, st);
    if (rc == 0 && g_mutate_post_fstat && g_fstat_calls >= 2u) {
        st->st_mtim.tv_sec += 1;
    }
    return rc;
}

static int test_prefix_close(int fd) {
    g_fd_is_dio.erase(fd);
    return ::close(fd);
}
"""
    source = source.replace("#define cudaFreeHost free\n#define cudaHostAlloc(p,n,f) allocate(p,n)",
                            hooks + "\n#define cudaFreeHost test_host_free\n#define cudaHostAlloc(p,n,f) test_host_alloc(p,n,f)")
    fn_start = source.index("static bool spark_read_prefix_file_into(")
    fn_end = source.index("static int32_t load_prefix(", fn_start)
    fn_body = source[fn_start:fn_end]
    fn_body = fn_body.replace("::open(", "test_prefix_open(")
    fn_body = fn_body.replace("::pread(", "test_prefix_pread(")
    fn_body = fn_body.replace("::fstat(", "test_prefix_fstat(")
    fn_body = fn_body.replace("::close(", "test_prefix_close(")
    return source[:fn_start] + fn_body + source[fn_end:]


CHECK = r"""
    const std::string dir = argv[2];
    const std::string f_a = dir + "/a.bek4";
    const std::string f_b = dir + "/b.bek4";
    const std::string f_big = dir + "/big.bek4";
    const std::string f_bad = dir + "/bad.bek4";
    const std::string f_cut = dir + "/cut.bek4";
    const std::string f_leg = dir + "/legacy.bek4";
    const std::string f_fifo = dir + "/pipe.bek4";

    std::vector<int32_t> ids_a(129), ids_b(129), ids_big(4201);
    for (unsigned i = 0; i < ids_a.size(); ++i) ids_a[i] = (i * 7 + 5) % 137;
    for (unsigned i = 0; i < ids_b.size(); ++i) ids_b[i] = (i * 11 + 3) % 137;
    for (unsigned i = 0; i < ids_big.size(); ++i) ids_big[i] = (i * 13 + 9) % 137;

    int32_t out_ref_a[8], out_ref_b[8], out_ref_big[8], out[8];
    unsigned n = 0;
    be_gen_stats_t stats{};

    auto reset_counters = [&]() {
        g_open_dio_calls = 0;
        g_open_buf_calls = 0;
        g_pread_calls = 0;
        g_fstat_calls = 0;
    };

    // Save baseline files via production be_engine_generate (produces tagged BEK4 files).
    assert(be_engine_generate(e, ids_a.data(), ids_a.size(), 8, -1, 0, f_a.c_str(), out_ref_a, &n, &stats) == BE_OK);
    assert(stats.prefix_hit_tokens == 0u && n == 8u);
    assert(be_engine_generate(e, ids_b.data(), ids_b.size(), 8, -1, 0, f_b.c_str(), out_ref_b, &n, &stats) == BE_OK);
    assert(stats.prefix_hit_tokens == 0u && n == 8u);
    assert(be_engine_generate(e, ids_big.data(), ids_big.size(), 8, -1, 0, f_big.c_str(), out_ref_big, &n, &stats) == BE_OK);
    assert(stats.prefix_hit_tokens == 0u && n == 8u);

    // 1. Cold pinned O_DIRECT load of f_a (~1.5 MiB aligned pinned buffer reused on second load).
    reset_counters();
    const uint64_t allocs_before = g_pin_alloc_calls;
    assert(be_engine_generate(e, ids_a.data(), ids_a.size(), 8, -1, 0, f_a.c_str(), out, &n, &stats) == BE_OK);
    assert(stats.prefix_hit_tokens == 128u && memcmp(out, out_ref_a, sizeof(out)) == 0);
    assert(g_pin_alloc_calls == allocs_before + 1u);
    const size_t cap_a = e->prefix_read_stage.cap;
    assert(e->prefix_read_stage.ptr != nullptr && cap_a > (1u << 20));
#if defined(__linux__) && defined(O_DIRECT)
    assert(g_open_dio_calls >= 1u);
#endif
    assert(g_pread_calls >= 1u && g_fstat_calls >= 2u);

    // Second cold load of same-size f_b must reuse the pinned staging buffer (0 new cudaHostAlloc).
    const uint64_t allocs_after_a = g_pin_alloc_calls;
    assert(be_engine_generate(e, ids_b.data(), ids_b.size(), 8, -1, 0, f_b.c_str(), out, &n, &stats) == BE_OK);
    assert(stats.prefix_hit_tokens == 128u && memcmp(out, out_ref_b, sizeof(out)) == 0);
    assert(g_pin_alloc_calls == allocs_after_a);

    // 2. Growing to larger f_big releases old pinned buffer BEFORE allocating new one.
    g_pin_peak_bytes = g_pin_live_bytes;
    assert(be_engine_generate(e, ids_big.data(), ids_big.size(), 8, -1, 0, f_big.c_str(), out, &n, &stats) == BE_OK);
    assert(stats.prefix_hit_tokens == 4200u && memcmp(out, out_ref_big, sizeof(out)) == 0);
    assert(e->prefix_read_stage.cap > cap_a);
    assert(g_pin_peak_bytes == g_pin_live_bytes);

    // 3. Cap env parsing (invalid/negative -> default 512 MiB; huge -> clamped 16 GiB; 1 MiB < 1.5 MiB -> pageable; 0 -> disabled).
    setenv("BE_PREFIX_PINNED_CAP_MB", "-5", 1);
    assert(spark_prefix_pinned_cap_bytes() == (512ULL << 20));
    setenv("BE_PREFIX_PINNED_CAP_MB", "abc", 1);
    assert(spark_prefix_pinned_cap_bytes() == (512ULL << 20));
    setenv("BE_PREFIX_PINNED_CAP_MB", "99999999999999999999999", 1);
    assert(spark_prefix_pinned_cap_bytes() == (16384ULL << 20));

    setenv("BE_PREFIX_PINNED_CAP_MB", "1", 1);
    const uint64_t allocs_cap1 = g_pin_alloc_calls;
    assert(be_engine_generate(e, ids_a.data(), ids_a.size(), 8, -1, 0, f_a.c_str(), out, &n, &stats) == BE_OK);
    assert(stats.prefix_hit_tokens == 128u && memcmp(out, out_ref_a, sizeof(out)) == 0);
    assert(g_pin_alloc_calls == allocs_cap1);
    assert(e->prefix_read_stage.ptr == nullptr && e->prefix_read_stage.cap == 0u);

    setenv("BE_PREFIX_PINNED_CAP_MB", "2", 1);
    assert(be_engine_generate(e, ids_a.data(), ids_a.size(), 8, -1, 0, f_a.c_str(), out, &n, &stats) == BE_OK);
    assert(stats.prefix_hit_tokens == 128u && memcmp(out, out_ref_a, sizeof(out)) == 0);
    assert(e->prefix_read_stage.ptr != nullptr && e->prefix_read_stage.cap == cap_a);

    setenv("BE_PREFIX_PINNED_CAP_MB", "0", 1);
    const uint64_t allocs_cap0 = g_pin_alloc_calls;
    assert(be_engine_generate(e, ids_a.data(), ids_a.size(), 8, -1, 0, f_a.c_str(), out, &n, &stats) == BE_OK);
    assert(stats.prefix_hit_tokens == 128u && memcmp(out, out_ref_a, sizeof(out)) == 0);
    assert(g_pin_alloc_calls == allocs_cap0);
    assert(e->prefix_read_stage.ptr == nullptr && e->prefix_read_stage.cap == 0u);
    unsetenv("BE_PREFIX_PINNED_CAP_MB");

    // 4. cudaHostAlloc failure falls back cleanly to pageable read.
    g_fail_pin_alloc = true;
    assert(be_engine_generate(e, ids_a.data(), ids_a.size(), 8, -1, 0, f_a.c_str(), out, &n, &stats) == BE_OK);
    assert(stats.prefix_hit_tokens == 128u && memcmp(out, out_ref_a, sizeof(out)) == 0);
    assert(e->prefix_read_stage.ptr == nullptr);
    g_fail_pin_alloc = false;

    // 5. Filesystem without O_DIRECT (open EINVAL) falls back cleanly to buffered pread.
    reset_counters();
    g_fail_open_dio = true;
    assert(be_engine_generate(e, ids_a.data(), ids_a.size(), 8, -1, 0, f_a.c_str(), out, &n, &stats) == BE_OK);
    assert(stats.prefix_hit_tokens == 128u && memcmp(out, out_ref_a, sizeof(out)) == 0);
    assert(g_open_buf_calls >= 1u);
    g_fail_open_dio = false;

    // 6. O_DIRECT open succeeds, pread fails with EINVAL OR EFAULT -> falls back cleanly to buffered pread.
    for (int err_code : { EINVAL, EFAULT }) {
        e->prefix_read_stage.invalidate_warm();
        reset_counters();
        g_fail_pread_dio_errno = err_code;
        assert(be_engine_generate(e, ids_b.data(), ids_b.size(), 8, -1, 0, f_b.c_str(), out, &n, &stats) == BE_OK);
        assert(stats.prefix_hit_tokens == 128u && memcmp(out, out_ref_b, sizeof(out)) == 0);
        assert(g_open_buf_calls >= 1u);
        g_fail_pread_dio_errno = 0;
    }

    // 7. Non-4K-aligned pointer from cudaHostAlloc skips O_DIRECT and falls back cleanly.
    e->prefix_read_stage.release();
    reset_counters();
    g_unalign_pin = true;
    assert(be_engine_generate(e, ids_a.data(), ids_a.size(), 8, -1, 0, f_a.c_str(), out, &n, &stats) == BE_OK);
    assert(stats.prefix_hit_tokens == 128u && memcmp(out, out_ref_a, sizeof(out)) == 0);
    assert(g_open_dio_calls == 0u && g_open_buf_calls >= 1u);
    g_unalign_pin = false;
    e->prefix_read_stage.release();

    // 8. Concurrent file modification during pread (post-read fstat mismatch) MUST fail closed.
    {
        reset_counters();
        g_mutate_post_fstat = true;
        unsigned got = 999u;
        assert(be_engine_load_kv_ssd(e, f_a.c_str(), &got, nullptr) == BE_ERR_IO_FAILED && got == 0u);
        g_mutate_post_fstat = false;
    }

    // 9. FIFO / non-regular path MUST be rejected immediately without hanging (even via direct spark_read_prefix_file_into).
    {
        assert(::mkfifo(f_fifo.c_str(), 0644) == 0);
        unsigned got = 999u;
        assert(be_engine_load_kv_ssd(e, f_fifo.c_str(), &got, nullptr) == BE_ERR_IO_FAILED && got == 0u);
        std::vector<uint8_t> scratch(4096u, 0u);
        assert(!spark_read_prefix_file_into(f_fifo.c_str(), scratch.data(), scratch.size(), nullptr));
        ::unlink(f_fifo.c_str());
    }

    // 10. Damaged payload (1-bit flip) and cut-off (truncated) file MUST be refused; legacy checksum stays valid.
    auto read_all = [](const std::string& p) {
        FILE* fp = fopen(p.c_str(), "rb");
        assert(fp != nullptr);
        fseek(fp, 0, SEEK_END);
        long sz = ftell(fp);
        fseek(fp, 0, SEEK_SET);
        std::vector<uint8_t> v(static_cast<size_t>(sz));
        assert(fread(v.data(), 1, v.size(), fp) == v.size());
        fclose(fp);
        return v;
    };
    auto write_all = [](const std::string& p, const std::vector<uint8_t>& v) {
        FILE* fp = fopen(p.c_str(), "wb");
        assert(fp != nullptr);
        assert(fwrite(v.data(), 1, v.size(), fp) == v.size());
        fclose(fp);
    };
    auto raw_a = read_all(f_a);
    {
        auto bad = raw_a;
        bad[4096] ^= 0x01u;
        write_all(f_bad, bad);
        unsigned got = 999u;
        assert(be_engine_load_kv_ssd(e, f_bad.c_str(), &got, nullptr) == BE_ERR_IO_FAILED && got == 0u);
    }
    {
        auto cut = raw_a;
        cut.pop_back();
        write_all(f_cut, cut);
        unsigned got = 999u;
        assert(be_engine_load_kv_ssd(e, f_cut.c_str(), &got, nullptr) == BE_ERR_IO_FAILED && got == 0u);
    }
    {
        auto leg = raw_a;
        auto* hdr = reinterpret_cast<SsdKvHeader*>(leg.data());
        hdr->flags &= ~kSsdKvFlagSum128;
        hdr->checksum  = be_ssd_fnv1a_64(leg.data() + sizeof(*hdr), hdr->payload_bytes);
        hdr->checksum2 = be_ssd_mix_64(leg.data() + sizeof(*hdr), hdr->payload_bytes);
        write_all(f_leg, leg);
        unsigned got = 0u;
        assert(be_engine_load_kv_ssd(e, f_leg.c_str(), &got, nullptr) == BE_OK && got == 128u);
    }

    // 11. Warm reuse hit on unchanged file (0 disk open/pread calls, exact parity, checksum still enforced).
    reset_counters();
    assert(be_engine_generate(e, ids_a.data(), ids_a.size(), 8, -1, 0, f_a.c_str(), out, &n, &stats) == BE_OK);
    assert(stats.prefix_hit_tokens == 128u && memcmp(out, out_ref_a, sizeof(out)) == 0);
    assert(g_pread_calls >= 1u && e->prefix_read_stage.warm_valid);

    reset_counters();
    assert(be_engine_generate(e, ids_a.data(), ids_a.size(), 8, -1, 0, f_a.c_str(), out, &n, &stats) == BE_OK);
    assert(stats.prefix_hit_tokens == 128u && memcmp(out, out_ref_a, sizeof(out)) == 0);
    assert(g_open_dio_calls == 0u && g_open_buf_calls == 0u && g_pread_calls == 0u);

    // 12. Warm-path checksum enforcement: tampering with the staged pinned buffer while warm_valid == true
    // MUST still be caught by be_ssd_sum_128, invalidate warm state, and recover cleanly on next cold load.
    {
        assert(e->prefix_read_stage.warm_valid && e->prefix_read_stage.ptr != nullptr);
        e->prefix_read_stage.ptr[4096] ^= 0x01u;
        unsigned got = 999u;
        reset_counters();
        assert(load_prefix(e, f_a.c_str(), &got, nullptr, ids_a.data(), static_cast<uint32_t>(ids_a.size())) == BE_ERR_IO_FAILED);
        assert(got == 0u && g_pread_calls == 0u && !e->prefix_read_stage.warm_valid);
        // Next load re-reads intact file from disk and succeeds.
        assert(load_prefix(e, f_a.c_str(), &got, nullptr, ids_a.data(), static_cast<uint32_t>(ids_a.size())) == BE_OK);
        assert(got == 128u && g_pread_calls >= 1u && e->prefix_read_stage.warm_valid);
    }

    // 13. Warm reuse MUST still check the saved-prompt tag (wrong prompt on same warm file -> ABI mismatch,
    // without touching disk or invalidating the valid cached file for the original prompt).
    reset_counters();
    {
        unsigned got = 999u;
        assert(load_prefix(e, f_a.c_str(), &got, nullptr, ids_b.data(), static_cast<uint32_t>(ids_b.size())) == BE_ERR_ABI_MISMATCH);
        assert(got == 0u && g_pread_calls == 0u && e->prefix_read_stage.warm_valid);
        assert(load_prefix(e, f_a.c_str(), &got, nullptr, ids_a.data(), static_cast<uint32_t>(ids_a.size())) == BE_OK);
        assert(got == 128u && g_pread_calls == 0u);
    }

    // 14. Replace-in-between test (atomic rename with different valid content, same size):
    // warm f_live with A, then replace f_live with B -> must detect change and restore B!
    const std::string f_live = dir + "/live.bek4";
    const std::string f_live_tmp = dir + "/live.bek4.new";
    write_all(f_live, raw_a);
    assert(be_engine_generate(e, ids_a.data(), ids_a.size(), 8, -1, 0, f_live.c_str(), out, &n, &stats) == BE_OK);
    assert(stats.prefix_hit_tokens == 128u && memcmp(out, out_ref_a, sizeof(out)) == 0);
    assert(e->prefix_read_stage.warm_valid);

    reset_counters();
    assert(be_engine_generate(e, ids_a.data(), ids_a.size(), 8, -1, 0, f_live.c_str(), out, &n, &stats) == BE_OK);
    assert(stats.prefix_hit_tokens == 128u && memcmp(out, out_ref_a, sizeof(out)) == 0);
    assert(g_pread_calls == 0u);

    auto raw_b = read_all(f_b);
    assert(raw_a.size() == raw_b.size());
    write_all(f_live_tmp, raw_b);
    assert(::rename(f_live_tmp.c_str(), f_live.c_str()) == 0);

    reset_counters();
    {
        unsigned got = 0u;
        assert(load_prefix(e, f_live.c_str(), &got, nullptr, ids_a.data(), static_cast<uint32_t>(ids_a.size())) == BE_ERR_ABI_MISMATCH);
        assert(g_pread_calls >= 1u);
    }
    reset_counters();
    assert(be_engine_generate(e, ids_b.data(), ids_b.size(), 8, -1, 0, f_live.c_str(), out, &n, &stats) == BE_OK);
    assert(stats.prefix_hit_tokens == 128u && memcmp(out, out_ref_b, sizeof(out)) == 0);
    assert(g_pread_calls >= 1u && e->prefix_read_stage.warm_valid);

    // 15. Same-inode in-place overwrite (same dev, same ino, same size, bumped mtime) MUST invalidate warm cache!
    {
        struct stat st_before{};
        assert(::stat(f_live.c_str(), &st_before) == 0);
        FILE* fp = fopen(f_live.c_str(), "r+b");
        assert(fp != nullptr);
        assert(fwrite(raw_a.data(), 1, raw_a.size(), fp) == raw_a.size());
        fclose(fp);
        struct timespec ts[2] = {
            { st_before.st_mtim.tv_sec + 2, st_before.st_mtim.tv_nsec },
            { st_before.st_mtim.tv_sec + 2, st_before.st_mtim.tv_nsec }
        };
        assert(::utimensat(AT_FDCWD, f_live.c_str(), ts, 0) == 0);
        struct stat st_after{};
        assert(::stat(f_live.c_str(), &st_after) == 0);
        assert(st_after.st_ino == st_before.st_ino && st_after.st_size == st_before.st_size);

        reset_counters();
        assert(be_engine_generate(e, ids_a.data(), ids_a.size(), 8, -1, 0, f_live.c_str(), out, &n, &stats) == BE_OK);
        assert(stats.prefix_hit_tokens == 128u && memcmp(out, out_ref_a, sizeof(out)) == 0);
        assert(g_pread_calls >= 1u && e->prefix_read_stage.warm_valid);
    }

    // 16. Damaged (1-bit flip) and cut-off (truncated) file AFTER warming MUST be refused!
    {
        struct stat st_w{};
        assert(::stat(f_live.c_str(), &st_w) == 0);
        FILE* fp = fopen(f_live.c_str(), "r+b");
        assert(fp != nullptr);
        assert(fseek(fp, 4096, SEEK_SET) == 0);
        uint8_t byte0 = 0u;
        assert(fread(&byte0, 1, 1, fp) == 1u);
        byte0 ^= 0x80u;
        assert(fseek(fp, 4096, SEEK_SET) == 0);
        assert(fwrite(&byte0, 1, 1, fp) == 1u);
        fclose(fp);
        struct timespec ts[2] = {
            { st_w.st_mtim.tv_sec + 2, st_w.st_mtim.tv_nsec },
            { st_w.st_mtim.tv_sec + 2, st_w.st_mtim.tv_nsec }
        };
        assert(::utimensat(AT_FDCWD, f_live.c_str(), ts, 0) == 0);

        unsigned got = 999u;
        reset_counters();
        assert(be_engine_load_kv_ssd(e, f_live.c_str(), &got, nullptr) == BE_ERR_IO_FAILED && got == 0u);
        assert(g_pread_calls >= 1u && !e->prefix_read_stage.warm_valid);
        assert(be_engine_load_kv_ssd(e, f_live.c_str(), &got, nullptr) == BE_ERR_IO_FAILED && got == 0u);
    }
    {
        write_all(f_live_tmp, raw_a);
        assert(::rename(f_live_tmp.c_str(), f_live.c_str()) == 0);
        unsigned got = 0u;
        assert(be_engine_load_kv_ssd(e, f_live.c_str(), &got, nullptr) == BE_OK && got == 128u);
        assert(e->prefix_read_stage.warm_valid);
        assert(::truncate(f_live.c_str(), static_cast<off_t>(raw_a.size() - 1u)) == 0);
        got = 999u;
        assert(be_engine_load_kv_ssd(e, f_live.c_str(), &got, nullptr) == BE_ERR_IO_FAILED && got == 0u);
        assert(!e->prefix_read_stage.warm_valid);
    }

    // 17. save_prefix invalidates warm cache immediately.
    {
        write_all(f_live_tmp, raw_a);
        assert(::rename(f_live_tmp.c_str(), f_live.c_str()) == 0);
        unsigned got = 0u;
        assert(be_engine_load_kv_ssd(e, f_live.c_str(), &got, nullptr) == BE_OK && got == 128u);
        assert(e->prefix_read_stage.warm_valid);
        assert(be_engine_save_kv_ssd(e, f_live.c_str(), 128u, nullptr) == BE_OK);
        assert(!e->prefix_read_stage.warm_valid);
    }

    // 18. Clean teardown releases all pinned memory (0 live bytes after be_engine_free).
    be_engine_free(e);
    assert(g_pin_live_bytes == 0u);
    puts("COMMIT1_AND_COMMIT2_PASS");
    return 0;
"""


with TemporaryDirectory() as directory:
    tmp = Path(directory)
    build_loader(tmp, CHECK, extra=forward_source(), instrument=enable_qwen4_and_hooks, setup="""
    opts.max_seq_len = 8192;
    opts.use_cuda_graph = 0;
    """)
    cfg, weights = dense(2)
    cfg["model_type"] = "qwen4_moe"
    (tmp / "config.json").write_text(json.dumps(dict(cfg, indexer_block_size=4)))
    shard(tmp / "model.safetensors", weights)
    p = subprocess.run([tmp / "loader", tmp, tmp], text=True, capture_output=True)
    assert p.returncode == 0, (p.returncode, p.stdout, p.stderr)
    assert "COMMIT1_AND_COMMIT2_PASS" in p.stdout, (p.stdout, p.stderr)
    print(p.stdout.strip())

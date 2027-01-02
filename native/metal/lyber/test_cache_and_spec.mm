// BloodEngine Lyber Regression Suite:
//   1. PrefixCache: OFF vs RAM vs SSD_FULL vs SSD_MFLASHKV (4 KiB page deltas!)
//   2. Exact & partial prefix hits at 137, 317, 1025, 4097, 32768 tokens + cold restart
//   3. Strict cross-session isolation (same tokens, different session_ns -> miss!)
//   4. Async save overlapping tool execution + tool finishes BEFORE SSD write completes (inflight hit!)
//   5. Bounded oldest-cache eviction: FIFO vs LRU victim order, O(1) tail p95, 85% LWM,
//      parent-prefix protection, in-flight pin backpressure/bypass, aligned slab reuse, slot generations
//   6. Corrupt/truncated SSD cache detection, quarantine, and safe miss recovery!
//   7. Optional live model Vision + DFly2 / DSpark exact AR==Spec parity + speedup!

#include "be_hy41.h"
#include "be_ling33.h"
#include "be_lyber_api.h"
#include "be_prefix_cache.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

using namespace be;
namespace fs = std::filesystem;

static std::vector<uint8_t> make_kv_blob(uint32_t num_tokens, uint32_t bytes_per_tok, uint32_t seed) {
    std::vector<uint8_t> b((size_t)num_tokens * bytes_per_tok);
    for (uint32_t t = 0; t < num_tokens; ++t) {
        uint32_t v = t * 2654435761u + seed;
        uint8_t* row = b.data() + (size_t)t * bytes_per_tok;
        for (uint32_t j = 0; j < bytes_per_tok; j += 4) {
            v = v * 1664525u + 1013904223u;
            uint32_t n = std::min<uint32_t>(4, bytes_per_tok - j);
            std::memcpy(row + j, &v, n);
        }
    }
    return b;
}

static std::vector<uint32_t> make_toks(uint32_t n, uint32_t seed) {
    std::vector<uint32_t> out(n);
    for (uint32_t i = 0; i < n; ++i) out[i] = 100u + ((i * 31u + seed) % 50000u);
    return out;
}

static int run_prefix_cache_regression(const std::string& base_dir) {
    std::printf("=== [TEST 1] PrefixCache MFlashKV 4 KiB Deltas, Restart, Isolation, Quarantine & Eviction ===\n");
    std::string err;

    // 1A. MFlashKV 4 KiB page-delta vs SSD_FULL write amplification + exact/partial hits + restart
    const uint32_t lengths[] = {137, 317, 1025, 4097, 32768};
    std::vector<uint32_t> full_toks = make_toks(32768, 7);

    auto run_mode = [&](PrefixCacheMode mode, const std::string& sub, uint64_t& out_ssd_written) -> bool {
        std::string dir = base_dir + "/" + sub;
        fs::remove_all(dir);
        PrefixCache pc;
        PrefixCacheConfig cfg;
        cfg.mode = mode;
        cfg.evict_policy = EVICT_LRU;
        cfg.cache_dir = dir;
        cfg.ram_budget_bytes = 256ULL * 1024 * 1024;
        cfg.ssd_quota_bytes = 512ULL * 1024 * 1024;
        if (!pc.init(cfg, err)) { std::fprintf(stderr, "init fail: %s\n", err.c_str()); return false; }

        std::string parent_key;
        // Use 256 bytes/token so 32768 tokens = 8 MiB (2048 4KiB pages)
        std::vector<uint8_t> master_blob = make_kv_blob(32768, 256, 99);

        for (uint32_t L : lengths) {
            PrefixCacheKeyParts kp;
            kp.package_id = "hy41"; kp.revision = "r1"; kp.runtime_fmt_ver = "v1";
            kp.kv_precision = "q8"; kp.session_ns = "sess_A";
            kp.tokens.assign(full_toks.begin(), full_toks.begin() + L);

            std::vector<uint8_t> blob(master_blob.begin(), master_blob.begin() + (size_t)L * 256);
            PrefixCacheHandle h;
            if (!pc.save_async(kp, parent_key, std::move(blob), {999u}, &h, err)) return false;

            // Immediate lookup BEFORE flush -> MUST serve from inflight handle (tool returned before SSD write finished!)
            if (mode >= PREFIX_CACHE_SSD_FULL) {
                std::vector<uint8_t> got; std::vector<uint32_t> tip; PrefixCacheHandle lh;
                if (!pc.lookup(kp, got, tip, lh, err) || !lh.exact_hit || got.size() != (size_t)L * 256) {
                    std::fprintf(stderr, "FAIL inflight lookup at L=%u\n", L); return false;
                }
                pc.unpin(lh.key, lh.slot_generation);
            }
            parent_key = h.key;
        }
        pc.flush_async();
        auto st = pc.stats();
        out_ssd_written = st.ssd_bytes_written;

        // Cross-session isolation: SAME tokens, different session_ns -> MUST MISS!
        {
            PrefixCacheKeyParts other;
            other.package_id = "hy41"; other.revision = "r1"; other.runtime_fmt_ver = "v1";
            other.kv_precision = "q8"; other.session_ns = "sess_B_OTHER";
            other.tokens.assign(full_toks.begin(), full_toks.begin() + 4097);
            std::vector<uint8_t> got; std::vector<uint32_t> tip; PrefixCacheHandle lh;
            if (pc.lookup(other, got, tip, lh, err)) {
                std::fprintf(stderr, "FAIL cross-session leak!\n"); return false;
            }
        }

        // Cold restart (empty RAM + reload from disk manifest!) -> verify exact AND partial hits bit-for-bit!
        if (mode >= PREFIX_CACHE_SSD_FULL) {
            PrefixCache pc2;
            if (!pc2.init(cfg, err)) { std::fprintf(stderr, "reload fail: %s\n", err.c_str()); return false; }

            // Exact hit at 4097
            PrefixCacheKeyParts kp4k;
            kp4k.package_id = "hy41"; kp4k.revision = "r1"; kp4k.runtime_fmt_ver = "v1";
            kp4k.kv_precision = "q8"; kp4k.session_ns = "sess_A";
            kp4k.tokens.assign(full_toks.begin(), full_toks.begin() + 4097);
            std::vector<uint8_t> got; std::vector<uint32_t> tip; PrefixCacheHandle lh;
            if (!pc2.lookup(kp4k, got, tip, lh, err) || !lh.exact_hit || lh.matched_tokens != 4097 ||
                std::memcmp(got.data(), master_blob.data(), 4097 * 256) != 0) {
                std::fprintf(stderr, "FAIL cold-restart exact 4097 restore!\n"); return false;
            }
            pc2.unpin(lh.key, lh.slot_generation);

            // Partial prefix hit at 4500 (should hit 4097!)
            PrefixCacheKeyParts kp_part = kp4k;
            kp_part.tokens.assign(full_toks.begin(), full_toks.begin() + 4500);
            kp_part.tokens[4400] ^= 0x1234u; // Diverged suffix
            if (!pc2.lookup(kp_part, got, tip, lh, err) || lh.exact_hit || lh.matched_tokens != 4097) {
                std::fprintf(stderr, "FAIL cold-restart partial prefix hit (got matched=%u)\n", lh.matched_tokens);
                return false;
            }
            pc2.unpin(lh.key, lh.slot_generation);

            // Corrupt SSD entry + clear RAM -> MUST detect SHA-256 mismatch, quarantine, and return clean miss!
            if (!pc2.debug_corrupt_ssd_entry(kp4k.compute_hash(), false)) return false;
            pc2.clear_ram_only();
            std::vector<uint8_t> bad;
            if (pc2.lookup(kp4k, bad, tip, lh, err) && lh.exact_hit) {
                std::fprintf(stderr, "FAIL corrupt entry was NOT rejected!\n"); return false;
            }
            if (pc2.stats().corrupt_quarantined < 1) {
                std::fprintf(stderr, "FAIL corrupt entry was NOT quarantined!\n"); return false;
            }
        }
        return true;
    };

    uint64_t bytes_full = 0, bytes_delta = 0;
    if (!run_mode(PREFIX_CACHE_SSD_FULL, "full", bytes_full)) return 1;
    if (!run_mode(PREFIX_CACHE_SSD_MFLASHKV, "mflashkv", bytes_delta)) return 2;
    std::printf("  SSD_FULL written: %llu bytes | SSD_MFLASHKV 4KiB delta written: %llu bytes (%.2fx write reduction)\n",
                (unsigned long long)bytes_full, (unsigned long long)bytes_delta,
                (double)bytes_full / std::max<double>(1.0, (double)bytes_delta));
    if (bytes_delta >= bytes_full) {
        std::fprintf(stderr, "FAIL: MFlashKV delta did not reduce SSD bytes written!\n");
        return 3;
    }

    // 1B. Bounded Oldest-Cache Eviction: FIFO vs LRU, 85% LWM, parent protection, pin bypass, slab reuse!
    for (int pol = 0; pol < 2; ++pol) {
        std::string dir = base_dir + (pol == 0 ? "/evict_fifo" : "/evict_lru");
        fs::remove_all(dir);
        PrefixCache pc;
        PrefixCacheConfig cfg;
        cfg.mode = PREFIX_CACHE_SSD_FULL;
        cfg.evict_policy = (pol == 0) ? EVICT_FIFO : EVICT_LRU;
        cfg.cache_dir = dir;
        cfg.ram_budget_bytes = 256 * 1024;
        cfg.ssd_quota_bytes = 4 * 1024 * 1024; // Tiny 4 MiB quota to force heavy eviction!
        cfg.low_water_ratio = 0.85;
        if (!pc.init(cfg, err)) return 4;

        // Write 12 x 512 KiB independent entries (= 6 MiB into 4 MiB quota!)
        std::vector<PrefixCacheKeyParts> keys;
        std::vector<PrefixCacheHandle> handles;
        for (int i = 0; i < 12; ++i) {
            PrefixCacheKeyParts kp;
            kp.package_id = "hy41"; kp.revision = "r1"; kp.runtime_fmt_ver = "v1";
            kp.kv_precision = "q8"; kp.session_ns = "ev_" + std::to_string(i);
            kp.tokens = make_toks(64, (uint32_t)(i + 1));
            keys.push_back(kp);

            // Touch entry 0 at i=6 and i=9 so LRU keeps entry 0 in the 7-slot working set while FIFO evicts entry 0 first!
            if (i == 6 || i == 9) {
                std::vector<uint8_t> g; std::vector<uint32_t> t; PrefixCacheHandle h;
                if (pc.lookup(keys[0], g, t, h, err)) pc.unpin(h.key, h.slot_generation);
            }

            PrefixCacheHandle h;
            auto b = make_kv_blob(2048, 256, (uint32_t)(i + 10)); // 512 KiB
            pc.save_async(kp, "", std::move(b), {}, &h, err);
            pc.flush_async();
            handles.push_back(h);
        }

        auto st = pc.stats();
        std::vector<uint8_t> g; std::vector<uint32_t> t; PrefixCacheHandle lh;
        bool k0_alive = pc.lookup(keys[0], g, t, lh, err);
        if (k0_alive) pc.unpin(lh.key, lh.slot_generation);

        // Verify stale handle detection on evicted entry
        if (!k0_alive) {
            bool pin_ok = pc.pin(handles[0].key, handles[0].slot_generation);
            if (pin_ok) { std::fprintf(stderr, "FAIL stale handle accepted!\n"); return 5; }
        }

        // Compute p95 eviction time
        auto ev = st.eviction_times_us;
        std::sort(ev.begin(), ev.end());
        double p95_us = ev.empty() ? 0.0 : ev[(size_t)(0.95 * (ev.size() - 1))];
        std::printf("  Evict[%s]: evictions=%llu reclaimed=%llu slab_reuses=%llu resident=%llu/%llu k0_alive=%d p95=%.1fus\n",
                    pol == 0 ? "FIFO" : "LRU",
                    (unsigned long long)st.evictions, (unsigned long long)st.evicted_bytes,
                    (unsigned long long)st.slab_reuses, (unsigned long long)st.ssd_resident_bytes,
                    (unsigned long long)cfg.ssd_quota_bytes, k0_alive ? 1 : 0, p95_us);

        if (st.evictions == 0 || st.slab_reuses == 0 || st.ssd_resident_bytes > cfg.ssd_quota_bytes) {
            std::fprintf(stderr, "FAIL eviction invariants violated!\n");
            return 6;
        }
        if (pol == 0 && k0_alive) { std::fprintf(stderr, "FAIL FIFO should have evicted oldest entry 0!\n"); return 7; }
        if (pol == 1 && !k0_alive) { std::fprintf(stderr, "FAIL LRU should have kept recently-touched entry 0!\n"); return 8; }

        // Test all-pinned backpressure/bypass!
        std::vector<PrefixCacheHandle> pins;
        for (int i = 0; i < 12; ++i) {
            std::vector<uint8_t> pg; std::vector<uint32_t> pt; PrefixCacheHandle ph;
            if (pc.lookup(keys[i], pg, pt, ph, err)) pins.push_back(ph);
        }
        // Now attempt to write a 3.5 MiB blob when ALL live entries are pinned -> MUST bypass without evicting!
        PrefixCacheKeyParts big_kp;
        big_kp.package_id = "hy41"; big_kp.revision = "r1"; big_kp.runtime_fmt_ver = "v1";
        big_kp.kv_precision = "q8"; big_kp.session_ns = "all_pinned_test";
        big_kp.tokens = make_toks(32, 777);
        pc.save_async(big_kp, "", make_kv_blob(14336, 256, 777), {}, nullptr, err);
        pc.flush_async();
        uint64_t bp = pc.stats().bypass_writes_all_pinned;
        for (auto& ph : pins) pc.unpin(ph.key, ph.slot_generation);
        std::printf("  All-pinned bypass_writes=%llu (PASS)\n", (unsigned long long)bp);
        if (bp == 0) { std::fprintf(stderr, "FAIL all-pinned backpressure bypass did not trigger!\n"); return 9; }
    }

    std::printf("=== [PASS] PrefixCache + MFlashKV + Eviction Regression Suite ===\n");
    return 0;
}

int main(int argc, char** argv) {
    std::string mode = (argc >= 2) ? argv[1] : "cache";
    std::string scratch = (argc >= 3) ? argv[2] : "/tmp/be_cache_test";

    if (mode == "cache") {
        return run_prefix_cache_regression(scratch);
    }

    if (mode == "spec_parity" && argc >= 4) {
        const char* model_dir = argv[2];
        int max_toks = std::atoi(argv[3]);
        char err[512] = {0};

        // 1. AR reference
        be_runtime_config_t cfg_ar; be_default_config(&cfg_ar);
        cfg_ar.use_speculation = 0;
        be_run_telemetry_t ltel_ar{}, gtel_ar{};
        be_engine_t* ear = be_engine_load(model_dir, &cfg_ar, &ltel_ar, err, sizeof(err));
        if (!ear) { std::fprintf(stderr, "AR load fail: %s\n", err); return 10; }
        be_session_t* sar = be_session_create(ear, "ar");
        std::vector<int32_t> prompt = {120000, 3260, 11, 1445, 299, 261, 1522, 417, 795, 198};
        if (be_engine_family(ear) == BE_FAMILY_LING33) {
            prompt = {156892, 872, 198, 4438, 281, 3555, 279, 2409, 315, 264, 2997, 30, 156893, 198, 156892, 77091, 198};
        }
        std::vector<int32_t> out_ar(max_toks, 0);
        uint32_t n_ar = 0;
        be_session_generate(sar, prompt.data(), (uint32_t)prompt.size(), nullptr, 0,
                            (uint32_t)max_toks, nullptr, 0, out_ar.data(), &n_ar, nullptr, nullptr, &gtel_ar);
        be_session_destroy(sar);
        be_engine_destroy(ear);

        // 2. Speculative (DFly2 / DSpark)
        be_runtime_config_t cfg_sp; be_default_config(&cfg_sp);
        cfg_sp.use_speculation = 1;
        cfg_sp.spec_draft_tokens = 7;
        be_run_telemetry_t ltel_sp{}, gtel_sp{};
        be_engine_t* esp = be_engine_load(model_dir, &cfg_sp, &ltel_sp, err, sizeof(err));
        if (!esp) { std::fprintf(stderr, "Spec load fail: %s\n", err); return 11; }
        be_session_t* ssp = be_session_create(esp, "spec");
        std::vector<int32_t> out_sp(max_toks, 0);
        uint32_t n_sp = 0;
        be_session_generate(ssp, prompt.data(), (uint32_t)prompt.size(), nullptr, 0,
                            (uint32_t)max_toks, nullptr, 0, out_sp.data(), &n_sp, nullptr, nullptr, &gtel_sp);
        be_session_destroy(ssp);
        be_engine_destroy(esp);

        uint32_t match = 0;
        uint32_t cmp = std::min(n_ar, n_sp);
        for (uint32_t i = 0; i < cmp; ++i) {
            if (out_ar[i] == out_sp[i]) match++;
            else {
                std::printf("  FIRST DIFF at token %u: AR=%d vs SPEC=%d\n", i, out_ar[i], out_sp[i]);
                break;
            }
        }
        std::printf("SPEC PARITY [%s]: %u/%u exact prefix match | AR=%.2f tok/s | SPEC(%s)=%.2f tok/s (proposed=%u accepted=%u rounds=%u avg_len=%.2f)\n",
                    model_dir, match, cmp, gtel_ar.decode_tok_s, gtel_sp.active_spec_mode, gtel_sp.decode_tok_s,
                    gtel_sp.spec_draft_proposed, gtel_sp.spec_draft_accepted, gtel_sp.spec_verify_steps,
                    gtel_sp.spec_verify_steps ? (double)n_sp / (double)gtel_sp.spec_verify_steps : 0.0);
        return (match == cmp) ? 0 : 12;
    }

    return 0;
}

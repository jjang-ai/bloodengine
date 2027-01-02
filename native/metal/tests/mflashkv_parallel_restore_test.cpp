/*
 * mflashkv_parallel_restore_test.cpp — Pure CPU-only C++20 unit test for BeMFlashKvMacAsync
 * & BeMFlashSlabRecycler parallel full-4K + single-contiguous-tail restore, targeted
 * per-key/per-block hazard synchronization, QSA in-place trailing-tail mutability safety,
 * corruption rejection, and strict 8 MiB fixed mmap bounce-ring bound.
 *
 * Build & run on macOS (CPU-only, zero GPU/Metal required):
 *   clang++ -std=c++20 -O2 -Wall -Wextra -Werror -pthread \
 *     -Inative/include native/metal/tests/mflashkv_parallel_restore_test.cpp \
 *     -o /tmp/mflashkv_parallel_restore_test && /tmp/mflashkv_parallel_restore_test
 */

#include "be_mflashkv_mac.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

static void fill_pattern(std::vector<uint8_t>& buf, uint64_t seed) {
    uint64_t x = seed ^ 0x9E3779B97F4A7C15ULL;
    uint8_t* p = buf.data();
    const size_t n = buf.size();
    for (size_t i = 0; i < n; ++i) {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        p[i] = static_cast<uint8_t>((x * 0x2545F4914F6CDD1DULL) >> 56);
    }
}

static size_t count_bkb_files(const fs::path& dir) {
    size_t cnt = 0;
    const fs::path blk_dir = dir / "blocks";
    if (!fs::exists(blk_dir)) return 0;
    for (const auto& entry : fs::directory_iterator(blk_dir)) {
        if (entry.is_regular_file() && entry.path().extension() == ".bkb") {
            ++cnt;
        }
    }
    return cnt;
}

int main() {
    const std::string base = "/tmp/be_mflashkv_parallel_test_" + std::to_string(static_cast<unsigned long long>(getpid()));
    std::error_code ec;
    fs::remove_all(base, ec);
    fs::create_directories(base, ec);

    const uint64_t model_tag = 0x5157454E345F3335ULL; /* "QWEN4_35" */
    const uint32_t kBlkTok = 4096u;
    const uint32_t n_4k = 4u; /* Simulate 16K + 1536 tail = 17,920 tokens */
    const uint32_t t1_tok = n_4k * kBlkTok + 768u;
    const uint32_t t2_tok = n_4k * kBlkTok + 1536u;

    std::vector<int32_t> toks(t2_tok);
    for (uint32_t i = 0; i < t2_tok; ++i) {
        toks[i] = static_cast<int32_t>((i * 2654435761u) % 151936u);
    }

    be_ssd_cache_t scache{};
    assert(be_ssd_cache_init(&scache, base.c_str(), 512ULL << 20, 64u, 1u) == 0);

    BeMFlashKvMacAsync mflash;
    assert(mflash.init(&scache, 2u) == 0);
    /* Verify strict 2-slot 8 MiB mmap bounce-ring ceiling (0 MiB unbounded growth) */
    assert(mflash.peak_ring_bytes() == (8ULL << 20));

    /* Build 4 immutable 4K blocks (2 MiB each, 2 IOV slices per block) */
    const size_t blk_slice_a = 1024u * 1024u;
    const size_t blk_slice_b = 1024u * 1024u;
    std::vector<std::vector<uint8_t>> blk_a(n_4k), blk_b(n_4k);
    std::vector<uint64_t> blk_hashes(n_4k);
    for (uint32_t b = 0; b < n_4k; ++b) {
        blk_a[b].resize(blk_slice_a);
        blk_b[b].resize(blk_slice_b);
        fill_pattern(blk_a[b], 0x1000ULL + b * 2ULL);
        fill_pattern(blk_b[b], 0x1001ULL + b * 2ULL);
        uint64_t blo = 0, bhi = 0;
        be_ssd_hash_tokens_128(toks.data(), static_cast<size_t>(b + 1u) * kBlkTok, model_tag, &blo, &bhi);
        blk_hashes[b] = blo ^ bhi;
    }

    /* Turn 1 single contiguous tail slab (768 KiB) */
    std::vector<uint8_t> tail1_kv(768u * 1024u), tail1_qsa(64u * 1024u);
    fill_pattern(tail1_kv, 0xA100ULL);
    fill_pattern(tail1_qsa, 0xA200ULL);
    uint64_t lo1 = 0, hi1 = 0;
    be_ssd_hash_tokens_128(toks.data(), t1_tok, model_tag, &lo1, &hi1);
    const uint64_t key1 = lo1 ^ hi1;

    be_ssd_iov_t blk_iovs[4][2];
    BeMFlashBlockSpec blk_specs[4];
    for (uint32_t b = 0; b < n_4k; ++b) {
        blk_iovs[b][0] = { blk_a[b].data(), blk_a[b].size() };
        blk_iovs[b][1] = { blk_b[b].data(), blk_b[b].size() };
        blk_specs[b] = { blk_hashes[b], blk_iovs[b], 2u, BE_SSD_FLAG_EXPSPLIT_BF16 };
    }
    be_ssd_iov_t tail1_iovs[2] = {
        { tail1_kv.data(), tail1_kv.size() },
        { tail1_qsa.data(), tail1_qsa.size() },
    };

    BeMFlashTurnFlushReq req1{};
    req1.key_hash      = key1;
    req1.model_tag     = model_tag;
    req1.token_hash_lo = lo1;
    req1.token_hash_hi = hi1;
    req1.token_count   = t1_tok;
    req1.blocks        = blk_specs;
    req1.n_blocks      = n_4k;
    req1.tail_iovs     = tail1_iovs;
    req1.n_tail_iovs   = 2u;
    req1.ssd_flags     = BE_SSD_FLAG_EXPSPLIT_BF16;

    const uint64_t tk1 = mflash.enqueue_turn_flush(req1);
    assert(tk1 != 0ULL);

    /* Turn 2: Mutate active trailing QSA block IN-PLACE (simulating enc_qsa_pool!) and grow tail to 1536 KiB.
     * Full 4K blocks are deduplicated via is_block_known_or_inflight; NO sub-4K .bkb delta files are written! */
    std::vector<uint8_t> tail2_kv(1536u * 1024u), tail2_qsa(64u * 1024u);
    fill_pattern(tail2_kv, 0xB100ULL);
    memcpy(tail2_kv.data(), tail1_kv.data(), tail1_kv.size());
    fill_pattern(tail2_qsa, 0xB200ULL); /* In-place updated pooled QSA tail! */
    uint64_t lo2 = 0, hi2 = 0;
    be_ssd_hash_tokens_128(toks.data(), t2_tok, model_tag, &lo2, &hi2);
    const uint64_t key2 = lo2 ^ hi2;
    be_ssd_iov_t tail2_iovs[2] = {
        { tail2_kv.data(), tail2_kv.size() },
        { tail2_qsa.data(), tail2_qsa.size() },
    };

    /* Verify targeted conflict join & known-or-inflight block skipping */
    std::vector<BeMFlashBlockSpec> t2_blocks;
    for (uint32_t b = 0; b < n_4k; ++b) {
        if (!mflash.is_block_known_or_inflight(blk_hashes[b], model_tag)) {
            t2_blocks.push_back(blk_specs[b]);
        }
    }
    assert(t2_blocks.empty()); /* All 4 full-4K blocks already known or in flight! */

    BeMFlashTurnFlushReq req2{};
    req2.key_hash      = key2;
    req2.parent_hash   = key1;
    req2.model_tag     = model_tag;
    req2.token_hash_lo = lo2;
    req2.token_hash_hi = hi2;
    req2.token_count   = t2_tok;
    req2.blocks        = nullptr;
    req2.n_blocks      = 0u;
    req2.tail_iovs     = tail2_iovs;
    req2.n_tail_iovs   = 2u;
    req2.ssd_flags     = BE_SSD_FLAG_NONE;

    const uint64_t tk2 = mflash.enqueue_turn_flush(req2);
    assert(tk2 > tk1);

    /* Targeted hazard join only (no drain_all!) */
    mflash.join_conflicting_hazards(key2, blk_hashes.data(), n_4k);
    assert(!mflash.has_key_in_flight(key2));
    for (uint32_t b = 0; b < n_4k; ++b) {
        assert(!mflash.is_block_in_flight(blk_hashes[b]));
    }
    /* Confirm EXACTLY 4 immutable full-4K .bkb files on disk (ZERO sub-4K delta .bkb fan-out!) */
    assert(count_bkb_files(base) == n_4k);

    be_ssd_slot_meta_t meta2{};
    assert(mflash.get_slot_meta_locked(key2, &meta2));
    assert(meta2.token_count == t2_tok);
    assert(meta2.payload_bytes == tail2_kv.size() + tail2_qsa.size());

    /* Parallel restore of ALL 4 full-4K blocks + single contiguous Turn 2 tail slab concurrently! */
    std::vector<std::vector<uint8_t>> dst_a(n_4k), dst_b(n_4k);
    be_ssd_iov_t dst_blk_iovs[4][2];
    BeMFlashBlockSpec dst_blk_specs[4];
    for (uint32_t b = 0; b < n_4k; ++b) {
        dst_a[b].assign(blk_slice_a, 0xCCu);
        dst_b[b].assign(blk_slice_b, 0xDDu);
        dst_blk_iovs[b][0] = { dst_a[b].data(), dst_a[b].size() };
        dst_blk_iovs[b][1] = { dst_b[b].data(), dst_b[b].size() };
        dst_blk_specs[b] = { blk_hashes[b], dst_blk_iovs[b], 2u, BE_SSD_FLAG_NONE };
    }
    std::vector<uint8_t> dst_t2_kv(tail2_kv.size(), 0xEEu), dst_t2_qsa(tail2_qsa.size(), 0xFFu);
    be_ssd_iov_t dst_t2_iovs[2] = {
        { dst_t2_kv.data(), dst_t2_kv.size() },
        { dst_t2_qsa.data(), dst_t2_qsa.size() },
    };

    size_t got_bytes = 0;
    uint32_t got_tok = 0;
    int rc = mflash.restore_turn_iov_parallel(
        key2, model_tag, lo2, hi2, t2_tok,
        dst_blk_specs, n_4k, dst_t2_iovs, 2u,
        4u, &got_bytes, &got_tok);
    assert(rc == 0);
    assert(got_tok == t2_tok);
    assert(got_bytes == tail2_kv.size() + tail2_qsa.size());
    for (uint32_t b = 0; b < n_4k; ++b) {
        assert(memcmp(dst_a[b].data(), blk_a[b].data(), blk_slice_a) == 0);
        assert(memcmp(dst_b[b].data(), blk_b[b].data(), blk_slice_b) == 0);
    }
    assert(memcmp(dst_t2_kv.data(), tail2_kv.data(), tail2_kv.size()) == 0);
    assert(memcmp(dst_t2_qsa.data(), tail2_qsa.data(), tail2_qsa.size()) == 0);

    /* Verify Turn 1 ALSO restores bit-exact with its original unmutated tail1_qsa (zero cross-turn clobber!) */
    std::vector<uint8_t> dst_t1_kv(tail1_kv.size(), 0), dst_t1_qsa(tail1_qsa.size(), 0);
    be_ssd_iov_t dst_t1_iovs[2] = {
        { dst_t1_kv.data(), dst_t1_kv.size() },
        { dst_t1_qsa.data(), dst_t1_qsa.size() },
    };
    got_bytes = 0;
    got_tok = 0;
    rc = mflash.restore_turn_iov_parallel(
        key1, model_tag, lo1, hi1, t1_tok,
        dst_blk_specs, n_4k, dst_t1_iovs, 2u,
        4u, &got_bytes, &got_tok);
    assert(rc == 0);
    assert(got_tok == t1_tok);
    assert(got_bytes == tail1_kv.size() + tail1_qsa.size());
    assert(memcmp(dst_t1_kv.data(), tail1_kv.data(), tail1_kv.size()) == 0);
    assert(memcmp(dst_t1_qsa.data(), tail1_qsa.data(), tail1_qsa.size()) == 0);

    /* Verify single-tail (< 4K, n_blocks == 0) path restores bit-exact with zero .bkb additions */
    const uint32_t short_tok = 1024u;
    uint64_t los = 0, his = 0;
    be_ssd_hash_tokens_128(toks.data(), short_tok, model_tag, &los, &his);
    const uint64_t keys = los ^ his;
    std::vector<uint8_t> short_src(512u * 1024u), short_dst(512u * 1024u, 0);
    fill_pattern(short_src, 0xC0DEULL);
    be_ssd_iov_t short_siov{ short_src.data(), short_src.size() };
    be_ssd_iov_t short_diov{ short_dst.data(), short_dst.size() };
    assert(mflash.put_iov_sync_locked(keys, 0ULL, short_tok, model_tag, los, his, &short_siov, 1u, 0u, BE_SSD_FLAG_NONE) == 0);
    assert(count_bkb_files(base) == n_4k); /* Still exactly 4 full-4K .bkb files! */
    rc = mflash.restore_turn_iov_parallel(keys, model_tag, los, his, short_tok, nullptr, 0u, &short_diov, 1u, 4u, &got_bytes, &got_tok);
    assert(rc == 0 && got_tok == short_tok && got_bytes == short_src.size());
    assert(memcmp(short_dst.data(), short_src.data(), short_src.size()) == 0);

    /* Test BeMFlashSlabRecycler async enqueue + targeted join_ticket + sync put_slab_iov + read_slab_iov */
    {
        BeMFlashSlabRecycler recycler;
        const std::string rdir = base + "/rslabs";
        assert(recycler.init(rdir.c_str(), 4u, 65536ULL, true, 4u) == 0);
        BeMFlashRecyclerPutReq r1{};
        r1.key_hash = key1; r1.model_tag = model_tag;
        r1.token_hash_lo = lo1; r1.token_hash_hi = hi1; r1.token_count = t1_tok;
        r1.iovs = tail1_iovs; r1.n_iovs = 2u; r1.ssd_flags = BE_SSD_FLAG_EXPSPLIT_BF16;
        const uint64_t rtk = recycler.enqueue_put_slab_iov(r1);
        assert(rtk != 0ULL);

        /* Concurrent sync put on a distinct key (joins only keys, mutex-protected write_bounce_mu_) */
        BeMFlashRecyclerPutReq r2{};
        r2.key_hash = key2; r2.parent_hash = key1; r2.model_tag = model_tag;
        r2.token_hash_lo = lo2; r2.token_hash_hi = hi2; r2.token_count = t2_tok;
        r2.iovs = tail2_iovs; r2.n_iovs = 2u; r2.ssd_flags = BE_SSD_FLAG_NONE;
        assert(recycler.put_slab_iov(r2) == 0);
        recycler.join_ticket(rtk);
        assert(!recycler.has_key_in_flight(key1));

        std::vector<uint8_t> rd_kv(tail1_kv.size(), 0), rd_qsa(tail1_qsa.size(), 0);
        be_ssd_iov_t rd_iovs[2] = { { rd_kv.data(), rd_kv.size() }, { rd_qsa.data(), rd_qsa.size() } };
        size_t rgot = 0; uint32_t rtok = 0;
        BeMFlashRecyclerReadReq rreq{};
        rreq.key_hash = key1; rreq.expected_model_tag = model_tag;
        rreq.expected_token_hash_lo = lo1; rreq.expected_token_hash_hi = hi1; rreq.expected_token_count = t1_tok;
        rreq.iovs = rd_iovs; rreq.n_iovs = 2u; rreq.out_bytes = &rgot; rreq.out_token_count = &rtok;
        assert(recycler.read_slab_iov(rreq) == 0);
        assert(rtok == t1_tok && rgot == tail1_kv.size() + tail1_qsa.size());
        assert(memcmp(rd_kv.data(), tail1_kv.data(), tail1_kv.size()) == 0);
        assert(memcmp(rd_qsa.data(), tail1_qsa.data(), tail1_qsa.size()) == 0);
        recycler.shutdown();
    }

    /* Verify corruption rejection: flip one byte in 4K block #2 and confirm restore_turn_iov_parallel returns -4 */
    {
        char bpath[592];
        be_ssd_block_path(&scache, blk_hashes[2], bpath, sizeof(bpath));
        FILE* f = fopen(bpath, "r+b");
        assert(f != nullptr);
        assert(fseek(f, static_cast<long>(sizeof(be_ssd_blk_hdr_t) + 128u), SEEK_SET) == 0);
        uint8_t bval = 0;
        assert(fread(&bval, 1, 1, f) == 1);
        bval ^= 0xFFu;
        assert(fseek(f, static_cast<long>(sizeof(be_ssd_blk_hdr_t) + 128u), SEEK_SET) == 0);
        assert(fwrite(&bval, 1, 1, f) == 1);
        fclose(f);

        int crc = mflash.restore_turn_iov_parallel(
            key2, model_tag, lo2, hi2, t2_tok,
            dst_blk_specs, n_4k, dst_t2_iovs, 2u,
            4u, &got_bytes, &got_tok);
        assert(crc == -4);
    }

    /* Ring must remain strictly bounded at 8 MiB after all turns & parallel restores */
    assert(mflash.peak_ring_bytes() == (8ULL << 20));
    be_ssd_cache_stats_t st{};
    mflash.get_stats_locked(&st);
    assert(st.checksum_rejects >= 1ULL);

    mflash.shutdown();
    be_ssd_cache_free(&scache);
    fs::remove_all(base, ec);

    printf("PASS mflashkv_parallel_restore_test (4x4K + single-tail bit-exact, QSA-safe, 0 sub-4K .bkb, 8.0 MiB ring-bounded, corrupt-reject OK)\n");
    return 0;
}

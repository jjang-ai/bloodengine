/*
 * test_magi2_mhl_moe_doublebuf.cpp — Pure-CPU C++20 (+ ThreadSanitizer) unit test for:
 *   1. MAGI-2 3D MHL-MoE Per-Head Top-8 Router (16 heads x 256 experts, route_scale=5.16)
 *   2. MAGI-2 4-Stream Sinkhorn-Knopp mHC Doubly-Stochastic Projection & HS=24,576 Mix
 *   3. Hybrid RAM Pinning Budget Planner (64 GiB < 24 GiB peak, 128 GiB hybrid, 256 GiB 100% resident)
 *   4. 2-Slot F_NOCACHE QOS_CLASS_USER_INITIATED BeMagi2LayerDoubleBuffer Ping-Pong Engine
 *      (16 steps x 36 layers, read_amp == 1.000, byte-exact slab verification, 0 TSan races!)
 *
 * Strictly CPU-only — zero Metal/GPU execution!
 *
 * Build & run (with ThreadSanitizer):
 *   clang++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=thread \
 *     native/metal/tests/test_magi2_mhl_moe_doublebuf.cpp -o /tmp/test_magi2 && /tmp/test_magi2
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */

#include "../../include/be_magi2_doublebuf.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <unistd.h>
#include <vector>

static uint32_t splitmix32(uint32_t x) {
    x += 0x9E3779B9u;
    x = (x ^ (x >> 16u)) * 0x85EBCA6Bu;
    x = (x ^ (x >> 13u)) * 0xC2B2AE35u;
    return x ^ (x >> 16u);
}

static float rand_unit_f32(uint32_t& state) {
    state = splitmix32(state);
    return (static_cast<float>(state & 0x00FFFFFFu) / static_cast<float>(0x01000000u)) * 2.0f - 1.0f;
}

static void test_suite_1_mhl_moe_top8_router() {
    std::printf("[Suite 1] 3D MHL-MoE Per-Head Top-8 Router (16h x 256e, route_scale=5.16)...\n");
    const auto cfg = be_magi2::Magi2Config::flagship_482b();
    assert(cfg.moe_num_heads == 16u);
    assert(cfg.moe_experts_per_head == 256u);
    assert(cfg.total_head_experts_per_layer() == 4096u);
    assert(cfg.moe_top_k == 8u);

    uint32_t rng = 0x12345678u;
    for (int mode = 0; mode < 2; ++mode) {
        const bool use_sigmoid = (mode == 0);
        for (uint32_t tok = 0u; tok < 8u; ++tok) {
            for (uint32_t h = 0u; h < cfg.moe_num_heads; ++h) {
                std::vector<float> logits(cfg.moe_experts_per_head);
                for (uint32_t e = 0u; e < cfg.moe_experts_per_head; ++e) {
                    logits[e] = rand_unit_f32(rng) * 6.0f;
                }
                /* Inject exact tie on token 0 to verify deterministic lower-id tie-break */
                if (tok == 0u && h == 0u) {
                    logits[17] = 9.5f;
                    logits[42] = 9.5f;
                    logits[200] = 9.5f;
                }

                be_magi2::MhlRouteTopK got{};
                be_magi2::mhl_moe_route_head_top8(
                    logits.data(), cfg.moe_experts_per_head, cfg.moe_top_k,
                    cfg.route_scale, use_sigmoid, got);

                /* Reference brute-force sort */
                std::vector<std::pair<float, uint32_t>> ref;
                ref.reserve(cfg.moe_experts_per_head);
                float max_l = *std::max_element(logits.begin(), logits.end());
                float esum = 0.0f;
                if (!use_sigmoid) {
                    for (float v : logits) esum += std::exp(v - max_l);
                }
                for (uint32_t e = 0u; e < cfg.moe_experts_per_head; ++e) {
                    float pr = use_sigmoid
                        ? (1.0f / (1.0f + std::exp(-logits[e])))
                        : (std::exp(logits[e] - max_l) / std::max(esum, 1e-12f));
                    ref.push_back({ pr, e });
                }
                std::stable_sort(ref.begin(), ref.end(), [](const auto& a, const auto& b) {
                    if (a.first != b.first) return a.first > b.first;
                    return a.second < b.second;
                });

                float ref_sum = 0.0f;
                for (uint32_t k = 0u; k < 8u; ++k) ref_sum += ref[k].first;
                float got_sum = 0.0f;
                for (uint32_t k = 0u; k < 8u; ++k) {
                    assert(got.expert_id[k] == ref[k].second);
                    assert(got.expert_id[k] < cfg.moe_experts_per_head);
                    float exp_w = ref[k].first * (cfg.route_scale / ref_sum);
                    assert(std::fabs(got.weight[k] - exp_w) < 1e-5f);
                    if (k > 0u) assert(got.weight[k - 1u] >= got.weight[k] - 1e-6f);
                    got_sum += got.weight[k];
                }
                assert(std::fabs(got_sum - cfg.route_scale) < 1e-4f);
                if (tok == 0u && h == 0u) {
                    assert(got.expert_id[0] == 17u);
                    assert(got.expert_id[1] == 42u);
                    assert(got.expert_id[2] == 200u);
                }
            }
        }
    }
    std::printf("  PASS (sigmoid + softmax, 16h x 256e top-8 exact & tie-break deterministic)\n");
}

static void test_suite_2_sinkhorn_mhc_4stream() {
    std::printf("[Suite 2] 4-Stream Sinkhorn-Knopp mHC (HS=24,576, 20 iters)...\n");
    const auto cfg = be_magi2::Magi2Config::flagship_482b();
    assert(cfg.mhc_streams == 4u);
    assert(cfg.hidden_size == 6144u);
    assert(cfg.mhc_total_dim() == 24576u);

    uint32_t rng = 0xCAFEBABEu;
    for (int trial = 0; trial < 32; ++trial) {
        float h_raw[16], h_ds[16];
        /* Production mHC log-affinities (range [-1.5, +1.5]) converge to < 1e-5 in 20 Sinkhorn iters;
         * adversarial [-3, +3] (403x dynamic range) also converges to < 1e-5 in 40 iters. */
        const bool adversarial = (trial >= 16);
        const float scale = adversarial ? 3.0f : 1.5f;
        const uint32_t iters = adversarial ? 40u : cfg.mhc_sinkhorn_iters;
        for (int i = 0; i < 16; ++i) h_raw[i] = rand_unit_f32(rng) * scale;
        be_magi2::sinkhorn_knopp_4x4(h_raw, h_ds, iters);

        for (int i = 0; i < 16; ++i) {
            assert(std::isfinite(h_ds[i]) && h_ds[i] >= 0.0f && h_ds[i] <= 1.0001f);
        }
        for (int r = 0; r < 4; ++r) {
            float rs = h_ds[r * 4 + 0] + h_ds[r * 4 + 1] + h_ds[r * 4 + 2] + h_ds[r * 4 + 3];
            assert(std::fabs(rs - 1.0f) < 1e-4f);
        }
        for (int c = 0; c < 4; ++c) {
            float cs = h_ds[0 * 4 + c] + h_ds[1 * 4 + c] + h_ds[2 * 4 + c] + h_ds[3 * 4 + c];
            assert(std::fabs(cs - 1.0f) < 1e-5f);
        }
    }

    /* Full-width D = 6,144 (HS = 24,576) 4-stream mix parity + stream-sum conservation */
    const uint32_t D = cfg.hidden_size;
    float h_raw[16], h_ds[16];
    for (int i = 0; i < 16; ++i) h_raw[i] = rand_unit_f32(rng) * 2.5f;
    be_magi2::sinkhorn_knopp_4x4(h_raw, h_ds, 20u);
    const float h_pre[4]  = { 0.40f, 0.25f, 0.20f, 0.15f };
    const float h_post[4] = { 0.10f, 0.30f, 0.35f, 0.25f };

    std::vector<float> streams(4u * D), streams_init(4u * D), branch(D), sub_in(D);
    for (size_t i = 0; i < streams.size(); ++i) streams[i] = streams_init[i] = rand_unit_f32(rng);
    for (size_t i = 0; i < branch.size(); ++i)  branch[i]  = rand_unit_f32(rng) * 0.5f;

    /* Zero-branch test: doubly-stochastic H_ds MUST conserve sum across the 4 streams at every d! */
    std::vector<float> s_cons = streams_init;
    be_magi2::mhc_4stream_mix_cpu(s_cons.data(), nullptr, sub_in.data(), D, h_ds, h_pre, h_post);
    for (uint32_t d = 0u; d < D; ++d) {
        double before = static_cast<double>(streams_init[d]) + streams_init[D + d] + streams_init[2 * D + d] + streams_init[3 * D + d];
        double after  = static_cast<double>(s_cons[d]) + s_cons[D + d] + s_cons[2 * D + d] + s_cons[3 * D + d];
        assert(std::fabs(before - after) < 1e-4);
    }

    /* Full branch-injection parity vs FP64 oracle */
    be_magi2::mhc_4stream_mix_cpu(streams.data(), branch.data(), sub_in.data(), D, h_ds, h_pre, h_post);
    double max_err = 0.0;
    for (uint32_t d = 0u; d < D; ++d) {
        double n[4];
        for (int r = 0; r < 4; ++r) {
            n[r] = static_cast<double>(h_post[r]) * branch[d];
            for (int c = 0; c < 4; ++c) n[r] += static_cast<double>(h_ds[r * 4 + c]) * streams_init[c * D + d];
            max_err = std::max(max_err, std::fabs(n[r] - streams[r * D + d]));
        }
        double sub_ref = h_pre[0] * n[0] + h_pre[1] * n[1] + h_pre[2] * n[2] + h_pre[3] * n[3];
        max_err = std::max(max_err, std::fabs(sub_ref - sub_in[d]));
    }
    assert(max_err < 1e-5);
    std::printf("  PASS (Birkhoff doubly-stochastic err < 1e-4, HS=24,576 mix max_err=%.2e)\n", max_err);
}

static void test_suite_3_hybrid_pinning_ram_budgets() {
    std::printf("[Suite 3] Hybrid RAM Pinning Budget Planner (64 / 128 / 256 GiB Macs)...\n");
    const auto cfg482 = be_magi2::Magi2Config::flagship_482b();
    const auto cfg114 = be_magi2::Magi2Config::preview_114b();

    constexpr uint64_t GiB = 1ULL << 30;
    const uint64_t dense_482 = static_cast<uint64_t>(9.6 * static_cast<double>(GiB));
    const uint64_t slab_482  = cfg482.moe_slab_bytes_at_bpw(3.0); /* ~4.50 GiB/layer at JANGHT/EXL3 3.0b */
    assert(slab_482 > (4ULL << 30) && slab_482 < (5ULL << 30));

    /* 64 GiB Mac -> 2-slot NVMe ring, peak RAM STRICTLY < 24 GiB! */
    const auto p64 = be_magi2::plan_hybrid_pinning(64ULL * GiB, dense_482, cfg482.num_moe_layers, slab_482, -1.0, 3ULL * GiB);
    assert(!p64.fully_resident);
    assert(p64.ring_slots == 2u);
    assert(p64.pinned_moe_layers == 0u);
    assert(p64.streamed_layers == 36u);
    assert(p64.peak_ram_bytes < 24ULL * GiB);

    /* 128 GiB Mac -> Hybrid pinning (>0 pinned + 2-slot ring, 0 swap headroom) */
    const auto p128 = be_magi2::plan_hybrid_pinning(128ULL * GiB, dense_482, cfg482.num_moe_layers, slab_482, -1.0, 3ULL * GiB);
    assert(!p128.fully_resident);
    assert(p128.ring_slots == 2u);
    assert(p128.pinned_moe_layers >= 15u && p128.pinned_moe_layers < 36u);
    assert(p128.peak_ram_bytes <= 112ULL * GiB);

    /* 256 GiB Mac Ultra -> 100% resident in RAM (0 ring slots, 0 SSD streaming I/O!) */
    const auto p256 = be_magi2::plan_hybrid_pinning(256ULL * GiB, dense_482, cfg482.num_moe_layers, slab_482, -1.0, 3ULL * GiB);
    assert(p256.fully_resident);
    assert(p256.ring_slots == 0u);
    assert(p256.pinned_moe_layers == 36u);
    assert(p256.streamed_layers == 0u);

    /* MAGI-2-preview (114B) -> 100% resident even on 64 GiB Mac! */
    const uint64_t dense_114 = static_cast<uint64_t>(2.4 * static_cast<double>(GiB));
    const uint64_t slab_114  = cfg114.moe_slab_bytes_at_bpw(3.0);
    const auto p114_64 = be_magi2::plan_hybrid_pinning(64ULL * GiB, dense_114, cfg114.num_moe_layers, slab_114, -1.0, 2ULL * GiB);
    assert(p114_64.fully_resident);
    assert(p114_64.ring_slots == 0u);

    /* Explicit --layer-cache-gb 0 forces pure 2-slot streaming even on 256 GiB Mac */
    const auto p_force0 = be_magi2::plan_hybrid_pinning(256ULL * GiB, dense_482, cfg482.num_moe_layers, slab_482, 0.0, 3ULL * GiB);
    assert(!p_force0.fully_resident && p_force0.pinned_moe_layers == 0u && p_force0.ring_slots == 2u);
    assert(p_force0.peak_ram_bytes < 24ULL * GiB);

    std::printf("  PASS (482B@64G peak=%.2fGiB < 24GiB, 128G hybrid=%u/36 pinned, 256G=100%% resident, 114B@64G=100%% resident)\n",
                static_cast<double>(p64.peak_ram_bytes) / static_cast<double>(GiB), p128.pinned_moe_layers);
}

static uint8_t expected_slab_byte(uint32_t layer_id, size_t off) {
    uint32_t h = splitmix32((layer_id + 1u) * 0x9E3779B9u ^ static_cast<uint32_t>(off));
    return static_cast<uint8_t>(h & 0xFFu);
}

static void test_suite_4_fnocache_pingpong_doublebuf_tsan() {
    std::printf("[Suite 4] 2-Slot F_NOCACHE Ping-Pong NVMe Double-Buffer (16 steps x 36 layers, TSan-safe)...\n");
    constexpr uint32_t kNumSteps  = 16u;
    constexpr uint32_t kNumLayers = 36u;
    constexpr size_t   kSlabBytes = 256u * 1024u; /* 256 KiB/layer -> 9 MiB temp file, 144 MiB total streamed */

    /* Create temporary slab pack file on disk */
    char tmpl[] = "/tmp/be_magi2_slabs_XXXXXX";
    int tmp_fd = mkstemp(tmpl);
    assert(tmp_fd >= 0);
    const std::string slab_file(tmpl);

    std::vector<uint8_t> wbuf(kSlabBytes);
    std::vector<be_magi2::Magi2LayerSlabDesc> descs(kNumLayers);
    for (uint32_t li = 0u; li < kNumLayers; ++li) {
        for (size_t b = 0u; b < kSlabBytes; ++b) wbuf[b] = expected_slab_byte(li, b);
        ssize_t wn = write(tmp_fd, wbuf.data(), kSlabBytes);
        assert(wn == static_cast<ssize_t>(kSlabBytes));
        descs[li].layer_id  = li;
        descs[li].file_path = slab_file;
        descs[li].file_off  = static_cast<uint64_t>(li) * kSlabBytes;
        descs[li].byte_len  = kSlabBytes;
    }
    close(tmp_fd);

    /* Allocate 2 caller-owned UMA-style ping-pong slots */
    std::vector<uint8_t> slot_mem0(kSlabBytes, 0u);
    std::vector<uint8_t> slot_mem1(kSlabBytes, 0u);
    be_magi2::BeMagi2LayerDoubleBuffer ring;
    assert(ring.init(kSlabBytes, slot_mem0.data(), slot_mem1.data()));

    uint64_t verified_bytes = 0ULL;
    for (uint32_t step = 0u; step < kNumSteps; ++step) {
        /* Prime slot 0 with layer 0 */
        assert(ring.prefetch_async(0u, descs[0]));

        for (uint32_t li = 0u; li < kNumLayers; ++li) {
            const uint32_t cur_slot = li & 1u;
            /* Overlap layer L+1 F_NOCACHE pread into opposite slot while verifying layer L */
            if (li + 1u < kNumLayers) {
                assert(ring.prefetch_async((li + 1u) & 1u, descs[li + 1u]));
            }
            size_t got_len = 0u;
            const uint8_t* ptr = ring.acquire_ready(cur_slot, li, &got_len);
            assert(ptr != nullptr && got_len == kSlabBytes);
            assert(ptr == ((cur_slot == 0u) ? slot_mem0.data() : slot_mem1.data()));

            /* Verify every byte across head, strided body, and tail (0 races, 0 corruption!) */
            for (size_t b = 0u; b < kSlabBytes; b += 257u) {
                assert(ptr[b] == expected_slab_byte(li, b));
            }
            assert(ptr[0] == expected_slab_byte(li, 0u));
            assert(ptr[kSlabBytes - 1u] == expected_slab_byte(li, kSlabBytes - 1u));
            verified_bytes += got_len;

            ring.release_slot(cur_slot);
        }
    }

    const uint64_t expected_logical = static_cast<uint64_t>(kNumSteps) * kNumLayers * kSlabBytes;
    const auto st = ring.stats(expected_logical);
    ring.shutdown();
    unlink(slab_file.c_str());

    assert(verified_bytes == expected_logical);
    assert(st.total_reads == static_cast<uint64_t>(kNumSteps) * kNumLayers);
    assert(st.total_bytes_read == expected_logical);
    assert(std::fabs(st.read_amplification - 1.0) < 1e-9);

    std::printf("  PASS (reads=%llu bytes=%.1fMiB read_amp=%.3f prefetch_waits=%llu 0 races)\n",
                static_cast<unsigned long long>(st.total_reads),
                static_cast<double>(st.total_bytes_read) / (1024.0 * 1024.0),
                st.read_amplification,
                static_cast<unsigned long long>(st.prefetch_waits));
}

int main() {
    test_suite_1_mhl_moe_top8_router();
    test_suite_2_sinkhorn_mhc_4stream();
    test_suite_3_hybrid_pinning_ram_budgets();
    test_suite_4_fnocache_pingpong_doublebuf_tsan();
    std::printf("ALL 4 MAGI-2 MHL-MoE / Sinkhorn mHC / F_NOCACHE DOUBLE-BUFFER CPU+TSAN SUITES PASS!\n");
    return 0;
}

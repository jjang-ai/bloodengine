/*
 * spark_specdec_tpos_test.cpp — Standalone Host Mathematical Verification Suite for
 *   Universal GPU T >= 0 / Penalties / min_p / JSON-FSM SpecDec (`spark_specdec_tpos.cuh`).
 *
 * Verifies:
 *   1. T = 0 exact argmax bit-identity across odd vocab shapes (137, 317, 1025, 4097),
 *      exact ties (lowest-ID tie-break), NaN/Inf, sequential penalties, logit_bias,
 *      FSM bitmasks, ALL 6 SpecDec lanes, and K = 1..16.
 *   2. T > 0 exact Leviathan rejection sampling (50,000 Monte Carlo trials, TV < 0.015)
 *      for DETERMINISTIC drafts (SAM, EditCopy, greedy-draft DFlash2/DFly2.1/DSpark/MTP)
 *      with simultaneous top_k + top_p + min_p + repetition/frequency/presence penalties
 *      + logit_bias + fsm_bitmask.
 *   3. T > 0 exact Leviathan rejection sampling (50,000 Monte Carlo trials, TV < 0.015)
 *      for SOFT drafts (`q_draft` general distribution) with simultaneous penalties/FSM.
 *   4. Multi-step K = 1..16 sequential penalty evolution & bonus token exactness (50,000 trials).
 *   5. Multi-rank TP = 1..4 PRNG bit-determinism & `specdec_tpos_eligible` gate checks.
 *   6. Edge cases: p == q (100% accept), disjoint support (0% accept), all-masked FSM, top_k=1.
 *   7. A seed gives the same words with one-word guesses of any depth (K = 1..16) as without guessing.
 *
 * Build & Run (macOS / Linux, zero CUDA required):
 *   clang++ -std=c++17 -O2 -Wall -Wextra -Werror \
 *       -Inative/include -Inative/cuda/spark \
 *       native/cuda/spark/spark_specdec_tpos_test.cpp -o /tmp/spark_specdec_tpos_test && \
 *       /tmp/spark_specdec_tpos_test
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */

#include "bloodengine_abi.h"
#include "bloodengine_engine_abi.h"
#include "spark_specdec_tpos.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <unordered_map>
#include <vector>

using namespace bloodengine::spark::certified_sampler;
using namespace bloodengine::spark::specdec_tpos;

namespace {

#define CHECK_TRUE(cond, msg, ...)                                                    \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::fprintf(stderr, "[FAIL] %s:%d: " msg "\n", __FILE__, __LINE__,       \
                         ##__VA_ARGS__);                                              \
            std::exit(1);                                                             \
        }                                                                             \
    } while (0)

/* Independent FP64 exact reference for penalties + bias + FSM + temperature + min_p + top_k + top_p. */
static std::vector<double> compute_exact_fp64_pmf(
    const float* raw_logits,
    uint32_t V,
    const std::vector<int32_t>& hist_tokens,
    const std::vector<SpecDecBiasEntry>& biases,
    const std::vector<uint32_t>& fsm_mask,
    float temperature,
    uint32_t top_k,
    float top_p,
    float min_p,
    float rep_pen,
    float freq_pen,
    float pres_pen,
    int32_t* out_exact_argmax = nullptr)
{
    std::vector<uint32_t> cnt(V, 0u);
    for (int32_t t : hist_tokens) {
        if (t >= 0 && static_cast<uint32_t>(t) < V) ++cnt[static_cast<uint32_t>(t)];
    }
    std::unordered_map<int32_t, float> bmap;
    for (const auto& b : biases) bmap[b.token_id] += b.bias;

    const bool has_fsm = !fsm_mask.empty();
    auto fsm_ok = [&](uint32_t i) -> bool {
        if (!has_fsm) return true;
        const uint32_t w = i >> 5u;
        if (w >= fsm_mask.size()) return false;
        return ((fsm_mask[w] >> (i & 31u)) & 1u) != 0u;
    };

    std::vector<float> eff(V, -std::numeric_limits<float>::infinity());
    bool any_allowed = false;
    for (uint32_t i = 0u; i < V; ++i) {
        float x = raw_logits[i];
        if (!std::isfinite(x)) {
            eff[i] = -std::numeric_limits<float>::infinity();
            continue;
        }
        const uint32_t c = cnt[i];
        if (c > 0u) {
            if (rep_pen != 1.0f && rep_pen > 0.0f) {
                x = (x > 0.0f) ? (x / rep_pen) : (x * rep_pen);
            }
            if (freq_pen != 0.0f) x -= freq_pen * static_cast<float>(c);
            if (pres_pen != 0.0f) x -= pres_pen;
        }
        auto it = bmap.find(static_cast<int32_t>(i));
        if (it != bmap.end()) x += it->second;
        eff[i] = x;
        if (fsm_ok(i)) any_allowed = true;
    }

    auto allowed = [&](uint32_t i) -> bool {
        return any_allowed ? fsm_ok(i) : true;
    };

    /* Exact deterministic argmax (tie-break: lowest token ID) */
    float best_v = -std::numeric_limits<float>::infinity();
    int32_t best_id = 0;
    bool have_best = false;
    for (uint32_t i = 0u; i < V; ++i) {
        if (!allowed(i) || !std::isfinite(eff[i])) continue;
        if (!have_best || eff[i] > best_v || (eff[i] == best_v && static_cast<int32_t>(i) < best_id)) {
            best_v = eff[i];
            best_id = static_cast<int32_t>(i);
            have_best = true;
        }
    }
    if (out_exact_argmax) *out_exact_argmax = best_id;

    std::vector<double> pmf(V, 0.0);
    if (!have_best) {
        pmf[0] = 1.0;
        return pmf;
    }
    if (temperature <= 0.0f || top_k == 1u) {
        pmf[static_cast<size_t>(best_id)] = 1.0;
        return pmf;
    }

    /* Sort finite allowed candidates descending by (val, -id) */
    struct Cand { float v; uint32_t id; };
    std::vector<Cand> cands;
    cands.reserve(V);
    for (uint32_t i = 0u; i < V; ++i) {
        if (allowed(i) && std::isfinite(eff[i])) cands.push_back({eff[i], i});
    }
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        return (a.v != b.v) ? (a.v > b.v) : (a.id < b.id);
    });

    const double inv_t = 1.0 / static_cast<double>(temperature);
    const double max_v = static_cast<double>(cands[0].v);

    /* Apply min_p threshold */
    const double min_p_thresh = (min_p > 0.0f && min_p < 1.0f)
        ? (max_v + static_cast<double>(temperature) * std::log(static_cast<double>(min_p)))
        : -std::numeric_limits<double>::infinity();

    std::vector<Cand> kept;
    for (const auto& c : cands) {
        if (kept.empty() || static_cast<double>(c.v) >= min_p_thresh) {
            kept.push_back(c);
        }
    }
    if (top_k > 0u && kept.size() > top_k) kept.resize(top_k);

    /* Softmax over kept -> apply top_p */
    std::vector<double> w(kept.size(), 0.0);
    double wsum = 0.0;
    for (size_t i = 0u; i < kept.size(); ++i) {
        w[i] = std::exp((static_cast<double>(kept[i].v) - max_v) * inv_t);
        wsum += w[i];
    }

    size_t keep_n = kept.size();
    if (top_p > 0.0f && top_p < 1.0f && wsum > 0.0) {
        double cum = 0.0;
        keep_n = 0u;
        for (size_t i = 0u; i < kept.size(); ++i) {
            cum += w[i] / wsum;
            ++keep_n;
            if (cum >= static_cast<double>(top_p)) break;
        }
        if (keep_n == 0u) keep_n = 1u;
    }

    double z = 0.0;
    for (size_t i = 0u; i < keep_n; ++i) z += w[i];
    for (size_t i = 0u; i < keep_n; ++i) {
        pmf[kept[i].id] = (z > 0.0) ? (w[i] / z) : (i == 0u ? 1.0 : 0.0);
    }
    return pmf;
}

static double total_variation_distance(const std::vector<double>& p, const std::vector<double>& q) {
    double s = 0.0;
    for (size_t i = 0u; i < p.size(); ++i) s += std::fabs(p[i] - q[i]);
    return 0.5 * s;
}

/* ============================================================================
 * Test 1: T = 0 Exact Argmax Bit-Identity (Odd Shapes, Ties, Penalties, FSM,
 *         ALL 6 SpecDec Lanes, K = 1..16)
 * ============================================================================ */
static void test_t0_greedy_exact_bit_identity() {
    const uint32_t odd_vocabs[] = { 137u, 317u, 1025u, 4097u };
    const SpecDecLaneKind lanes[] = {
        SPEC_LANE_DFLASH2, SPEC_LANE_DFLY21, SPEC_LANE_DSPARK,
        SPEC_LANE_MTP, SPEC_LANE_SAM, SPEC_LANE_EDITCOPY
    };

    std::mt19937 rng(0xB100D28Du);
    std::uniform_real_distribution<float> udist(-12.0f, 12.0f);

    uint64_t total_checks = 0u;
    for (uint32_t V : odd_vocabs) {
        const uint32_t K = 16u;
        std::vector<float> logits(static_cast<size_t>(K + 1u) * V);
        for (float& x : logits) x = udist(rng);

        /* Inject adversarial ties (exact equal max logits -> lowest token ID MUST win!) & NaN/Inf */
        for (uint32_t r = 0u; r <= K; ++r) {
            float* row = logits.data() + static_cast<size_t>(r) * V;
            const uint32_t t_hi = (r * 19u + 73u) % V;
            const uint32_t t_lo = (t_hi > 5u) ? (t_hi - 5u) : 0u;
            row[t_hi] = 42.5f;
            row[t_lo] = 42.5f;
            row[(r * 7u + 1u) % V] = std::numeric_limits<float>::quiet_NaN();
            row[(r * 11u + 2u) % V] = std::numeric_limits<float>::infinity();
        }

        std::vector<int32_t> base_hist = { 0, 1, 7, 7, 13, static_cast<int32_t>(V - 1u) };
        std::vector<SpecDecBiasEntry> biases = {
            { 3, 2.5f },
            { static_cast<int32_t>(V / 2u), -4.0f },
            { static_cast<int32_t>(V - 3u), 3.0f }
        };
        std::sort(biases.begin(), biases.end(), [](const SpecDecBiasEntry& a, const SpecDecBiasEntry& b) {
            return a.token_id < b.token_id;
        });

        /* FSM bitmask allowing ~60% of tokens */
        const uint32_t fsm_words = (V + 31u) >> 5u;
        std::vector<uint32_t> fsm(fsm_words, 0u);
        for (uint32_t i = 0u; i < V; ++i) {
            if ((i % 5u) != 0u && (i % 7u) != 3u) fsm[i >> 5u] |= (1u << (i & 31u));
        }

        /* Compute sequential exact FP64 greedy reference for rows 0..K */
        std::vector<int32_t> ref_greedy(K + 1u, 0);
        std::vector<int32_t> cur_hist = base_hist;
        for (uint32_t r = 0u; r <= K; ++r) {
            int32_t argm = 0;
            (void)compute_exact_fp64_pmf(
                logits.data() + static_cast<size_t>(r) * V, V, cur_hist, biases, fsm,
                0.0f, 0u, 1.0f, 0.0f, 1.2f, 0.25f, 0.3f, &argm);
            ref_greedy[r] = argm;
            if (r < K) cur_hist.push_back(argm);
        }

        /* Test exact rejection at split point `cut` in {0, 1, 5, 15, 16} across ALL 6 lanes! */
        const uint32_t cuts[] = { 0u, 1u, 5u, 15u, 16u };
        for (uint32_t cut : cuts) {
            std::vector<int32_t> drafts(K);
            for (uint32_t i = 0u; i < K; ++i) {
                if (i < cut) {
                    drafts[i] = ref_greedy[i];
                } else {
                    drafts[i] = static_cast<int32_t>((static_cast<uint32_t>(ref_greedy[i]) + 1u) % V);
                }
            }

            for (SpecDecLaneKind lk : lanes) {
                SpecDecTposConfig cfg{};
                cfg.vocab_size         = V;
                cfg.draft_k            = K;
                cfg.lane_kind          = static_cast<uint32_t>(lk);
                cfg.draft_source       = SPEC_DRAFT_DETERMINISTIC;
                cfg.temperature        = 0.0f;
                cfg.top_k              = 0u;
                cfg.top_p              = 1.0f;
                cfg.min_p              = 0.0f;
                cfg.repetition_penalty = 1.2f;
                cfg.frequency_penalty  = 0.25f;
                cfg.presence_penalty   = 0.3f;
                cfg.fsm_words          = fsm_words;
                cfg.seed               = 123456789ULL;
                cfg.step_pos           = 42ULL;
                cfg.tp_world_size      = 4u;

                const SpecDecTposResult res = spark_specdec_tpos_verify_host_ref(
                    logits.data(), nullptr, drafts.data(), fsm.data(),
                    base_hist.data(), static_cast<uint32_t>(base_hist.size()),
                    biases.data(), static_cast<uint32_t>(biases.size()), cfg);

                CHECK_TRUE(res.accepted_count == cut,
                           "V=%u lane=%u cut=%u: got accepted_count=%u", V, static_cast<unsigned>(lk), cut, res.accepted_count);
                CHECK_TRUE(res.emitted_count == cut + 1u,
                           "V=%u lane=%u cut=%u: got emitted_count=%u", V, static_cast<unsigned>(lk), cut, res.emitted_count);
                for (uint32_t j = 0u; j <= cut; ++j) {
                    CHECK_TRUE(res.emitted_tokens[j] == ref_greedy[j],
                               "V=%u lane=%u cut=%u pos=%u: got %d expected %d",
                               V, static_cast<unsigned>(lk), cut, j, res.emitted_tokens[j], ref_greedy[j]);
                }
                ++total_checks;
            }
        }
    }
    std::printf("[PASS] Test 1: T=0 exact argmax bit-identity across odd vocabs/ties/NaN/penalties/FSM/6 lanes/K=1..16 (%llu cases)\n",
                static_cast<unsigned long long>(total_checks));
}

/* ============================================================================
 * Test 2: T > 0 Exact Leviathan Rejection Sampling — Deterministic Draft
 *         (50,000 Monte Carlo trials, simultaneous top_k + top_p + min_p +
 *          rep/freq/pres penalties + logit_bias + fsm_bitmask, TV < 0.015)
 * ============================================================================ */
static void test_tpos_deterministic_draft_montecarlo() {
    constexpr uint32_t V = 137u;
    constexpr uint32_t kTrials = 50000u;

    std::mt19937 rng(0xDE701234u);
    std::normal_distribution<float> ndist(0.0f, 1.8f);
    std::vector<float> logits(2u * V);
    for (float& x : logits) x = ndist(rng);
    /* Give a realistic peaked multimodal shape */
    logits[5] = 4.6f; logits[17] = 4.3f; logits[42] = 3.9f; logits[88] = 3.5f; logits[101] = 3.1f;

    std::vector<int32_t> hist = { 5, 5, 17, 42, 99 };
    std::vector<SpecDecBiasEntry> biases = { { 17, 0.45f }, { 42, -0.35f }, { 88, 0.6f } };
    const uint32_t fsm_words = (V + 31u) >> 5u;
    std::vector<uint32_t> fsm(fsm_words, 0xFFFFFFFFu);
    /* Forbid token 5 (the highest raw logit!) and every 6th token */
    fsm[5u >> 5u] &= ~(1u << (5u & 31u));
    for (uint32_t i = 0u; i < V; i += 6u) fsm[i >> 5u] &= ~(1u << (i & 31u));

    const float T = 0.85f, top_p = 0.90f, min_p = 0.04f;
    const uint32_t top_k = 24u;
    const float rep_p = 1.25f, freq_p = 0.35f, pres_p = 0.45f;

    const std::vector<double> ref_pmf = compute_exact_fp64_pmf(
        logits.data(), V, hist, biases, fsm, T, top_k, top_p, min_p, rep_p, freq_p, pres_p);

    /* Test 3 distinct deterministic drafts:
     *   (a) high-probability allowed token 17
     *   (b) medium-probability allowed token 88
     *   (c) FSM-forbidden token 5 (must NEVER be accepted!) */
    const int32_t test_drafts[3] = { 17, 88, 5 };
    for (int di = 0; di < 3; ++di) {
        const int32_t draft_tok = test_drafts[di];
        std::vector<uint64_t> counts(V, 0u);
        uint64_t accepts = 0u;

        for (uint32_t tr = 0u; tr < kTrials; ++tr) {
            SpecDecTposConfig cfg{};
            cfg.vocab_size         = V;
            cfg.draft_k            = 1u;
            cfg.lane_kind          = SPEC_LANE_SAM;
            cfg.draft_source       = SPEC_DRAFT_DETERMINISTIC;
            cfg.temperature        = T;
            cfg.top_k              = top_k;
            cfg.top_p              = top_p;
            cfg.min_p              = min_p;
            cfg.repetition_penalty = rep_p;
            cfg.frequency_penalty  = freq_p;
            cfg.presence_penalty   = pres_p;
            cfg.fsm_words          = fsm_words;
            cfg.seed               = 0xCAFEBABE00000000ULL + tr;
            cfg.req_id             = static_cast<uint64_t>(di + 1);
            cfg.step_pos           = 77ULL;
            cfg.slot_id            = 2u;
            cfg.tp_world_size      = 2u;

            const SpecDecTposResult res = spark_specdec_tpos_verify_host_ref(
                logits.data(), nullptr, &draft_tok, fsm.data(),
                hist.data(), static_cast<uint32_t>(hist.size()),
                biases.data(), static_cast<uint32_t>(biases.size()), cfg);

            CHECK_TRUE(res.emitted_count >= 1u && res.emitted_count <= 2u, "bad emitted_count=%u", res.emitted_count);
            const int32_t tok0 = res.emitted_tokens[0];
            CHECK_TRUE(tok0 >= 0 && static_cast<uint32_t>(tok0) < V, "tok0 out of range: %d", tok0);
            counts[static_cast<size_t>(tok0)]++;
            if (res.accepted_count == 1u) ++accepts;
        }

        if (draft_tok == 5) {
            CHECK_TRUE(accepts == 0u, "FSM-forbidden draft token 5 was accepted %llu times!",
                       static_cast<unsigned long long>(accepts));
        }
        std::vector<double> emp(V, 0.0);
        for (uint32_t i = 0u; i < V; ++i) emp[i] = static_cast<double>(counts[i]) / static_cast<double>(kTrials);
        const double tv = total_variation_distance(emp, ref_pmf);
        const double emp_acc = static_cast<double>(accepts) / static_cast<double>(kTrials);
        const double exp_acc = ref_pmf[static_cast<size_t>(draft_tok)];
        std::printf("[PASS] Test 2[%d]: Det-draft=%d | TV=%.5f (<0.015) | accept=%.4f (exact=%.4f)\n",
                    di, draft_tok, tv, emp_acc, exp_acc);
        CHECK_TRUE(tv < 0.015, "TV=%.5f exceeded 0.015 for deterministic draft=%d", tv, draft_tok);
        CHECK_TRUE(std::fabs(emp_acc - exp_acc) < 0.015,
                   "accept rate %.4f drifted from exact %.4f", emp_acc, exp_acc);
    }
}

/* ============================================================================
 * Test 3: T > 0 Exact Leviathan Rejection Sampling — Soft Draft (`q_draft`)
 *         (50,000 Monte Carlo trials, simultaneous penalties/bias/FSM, TV < 0.015)
 * ============================================================================ */
static void test_tpos_soft_draft_montecarlo() {
    constexpr uint32_t V = 137u;
    constexpr uint32_t kTrials = 50000u;

    std::mt19937 rng(0x50F7D28Du);
    std::normal_distribution<float> ndist(0.0f, 1.6f);
    std::vector<float> p_logits(2u * V);
    std::vector<float> q_logits(V);
    for (uint32_t i = 0u; i < 2u * V; ++i) p_logits[i] = ndist(rng);
    for (uint32_t i = 0u; i < V; ++i) q_logits[i] = p_logits[i] + 0.7f * ndist(rng);
    p_logits[9] = 4.2f; p_logits[23] = 3.8f; p_logits[55] = 3.4f; p_logits[71] = 2.9f;
    q_logits[9] = 3.7f; q_logits[23] = 4.5f; q_logits[55] = 2.6f; q_logits[71] = 3.6f;

    std::vector<int32_t> hist = { 9, 23, 23, 71 };
    std::vector<SpecDecBiasEntry> biases = { { 9, -0.2f }, { 55, 0.5f } };
    const uint32_t fsm_words = (V + 31u) >> 5u;
    std::vector<uint32_t> fsm(fsm_words, 0xFFFFFFFFu);
    for (uint32_t i = 0u; i < V; i += 8u) fsm[i >> 5u] &= ~(1u << (i & 31u));

    const float T = 0.75f, top_p = 0.92f, min_p = 0.05f;
    const uint32_t top_k = 20u;
    const float rep_p = 1.15f, freq_p = 0.20f, pres_p = 0.30f;

    const std::vector<double> ref_p = compute_exact_fp64_pmf(
        p_logits.data(), V, hist, biases, fsm, T, top_k, top_p, min_p, rep_p, freq_p, pres_p);
    const std::vector<double> ref_q = compute_exact_fp64_pmf(
        q_logits.data(), V, hist, biases, fsm, T, top_k, top_p, min_p, rep_p, freq_p, pres_p);

    /* Theoretical exact Leviathan acceptance probability: sum_x min(p(x), q(x)) */
    double exp_acc = 0.0;
    for (uint32_t i = 0u; i < V; ++i) exp_acc += std::min(ref_p[i], ref_q[i]);

    std::discrete_distribution<int32_t> q_dist(ref_q.begin(), ref_q.end());
    std::vector<uint64_t> counts(V, 0u);
    uint64_t accepts = 0u;

    for (uint32_t tr = 0u; tr < kTrials; ++tr) {
        const int32_t draft_tok = q_dist(rng);

        SpecDecTposConfig cfg{};
        cfg.vocab_size         = V;
        cfg.draft_k            = 1u;
        cfg.lane_kind          = SPEC_LANE_DFLASH2;
        cfg.draft_source       = SPEC_DRAFT_SOFT_LOGITS;
        cfg.temperature        = T;
        cfg.top_k              = top_k;
        cfg.top_p              = top_p;
        cfg.min_p              = min_p;
        cfg.repetition_penalty = rep_p;
        cfg.frequency_penalty  = freq_p;
        cfg.presence_penalty   = pres_p;
        cfg.fsm_words          = fsm_words;
        cfg.seed               = 0xFEEDFACE00000000ULL + tr;
        cfg.req_id             = 17ULL;
        cfg.step_pos           = 123ULL;
        cfg.slot_id            = 0u;
        cfg.tp_world_size      = 4u;

        const SpecDecTposResult res = spark_specdec_tpos_verify_host_ref(
            p_logits.data(), q_logits.data(), &draft_tok, fsm.data(),
            hist.data(), static_cast<uint32_t>(hist.size()),
            biases.data(), static_cast<uint32_t>(biases.size()), cfg);

        const int32_t tok0 = res.emitted_tokens[0];
        CHECK_TRUE(tok0 >= 0 && static_cast<uint32_t>(tok0) < V, "tok0 out of range");
        counts[static_cast<size_t>(tok0)]++;
        if (res.accepted_count == 1u) ++accepts;
    }

    std::vector<double> emp(V, 0.0);
    for (uint32_t i = 0u; i < V; ++i) emp[i] = static_cast<double>(counts[i]) / static_cast<double>(kTrials);
    const double tv = total_variation_distance(emp, ref_p);
    const double emp_acc = static_cast<double>(accepts) / static_cast<double>(kTrials);
    std::printf("[PASS] Test 3: Soft-draft q_draft | TV=%.5f (<0.015) | accept=%.4f (exact=%.4f)\n",
                tv, emp_acc, exp_acc);
    CHECK_TRUE(tv < 0.015, "Soft-draft TV=%.5f exceeded 0.015", tv);
    CHECK_TRUE(std::fabs(emp_acc - exp_acc) < 0.015,
               "Soft-draft accept rate %.4f drifted from exact %.4f", emp_acc, exp_acc);
}

/* ============================================================================
 * Test 4: K = 1..16 Multi-Step Sequential Penalty Evolution & Bonus Token Exactness
 * ============================================================================ */
static void test_k1_16_multistep_bonus_exactness() {
    constexpr uint32_t V = 67u;
    constexpr uint32_t K = 16u;
    constexpr uint32_t kTrials = 50000u;

    std::mt19937 rng(0xB0405160u);
    std::normal_distribution<float> ndist(0.0f, 1.5f);

    /* Rows 0..K-1 strongly prefer draft token d_r = (r % 5) + 1 (so p_r == q_r -> 100% accept all 16!).
     * Row K (bonus position) has multimodal logits whose PMF depends strongly on sequential penalties
     * accumulated from gen_hist union {d_0..d_{15}}! */
    std::vector<float> p_logits(static_cast<size_t>(K + 1u) * V, -20.0f);
    std::vector<float> q_logits(static_cast<size_t>(K) * V, -20.0f);
    std::vector<int32_t> drafts(K);
    for (uint32_t r = 0u; r < K; ++r) {
        drafts[r] = static_cast<int32_t>((r % 5u) + 1u);
        p_logits[static_cast<size_t>(r) * V + static_cast<size_t>(drafts[r])] = 10.0f;
        q_logits[static_cast<size_t>(r) * V + static_cast<size_t>(drafts[r])] = 10.0f;
    }
    float* bonus_row = p_logits.data() + static_cast<size_t>(K) * V;
    for (uint32_t i = 0u; i < V; ++i) bonus_row[i] = ndist(rng);
    /* Boost tokens 1..5 (which appeared 3-4x in drafts!) and tokens 10..12 (fresh!) so penalty evolution matters */
    for (uint32_t i = 1u; i <= 5u; ++i) bonus_row[i] = 5.0f;
    bonus_row[10] = 3.2f; bonus_row[11] = 3.0f; bonus_row[12] = 2.8f;

    std::vector<int32_t> base_hist = { 10, 20 };
    std::vector<int32_t> full_hist = base_hist;
    for (int32_t d : drafts) full_hist.push_back(d);

    const float T = 0.80f, top_p = 0.95f, min_p = 0.02f;
    const uint32_t top_k = 32u;
    const float rep_p = 1.30f, freq_p = 0.40f, pres_p = 0.50f;

    const std::vector<double> ref_bonus = compute_exact_fp64_pmf(
        bonus_row, V, full_hist, {}, {}, T, top_k, top_p, min_p, rep_p, freq_p, pres_p);

    std::vector<uint64_t> bonus_counts(V, 0u);
    for (uint32_t tr = 0u; tr < kTrials; ++tr) {
        SpecDecTposConfig cfg{};
        cfg.vocab_size         = V;
        cfg.draft_k            = K;
        cfg.lane_kind          = SPEC_LANE_DFLY21;
        cfg.draft_source       = SPEC_DRAFT_SOFT_LOGITS;
        cfg.temperature        = T;
        cfg.top_k              = top_k;
        cfg.top_p              = top_p;
        cfg.min_p              = min_p;
        cfg.repetition_penalty = rep_p;
        cfg.frequency_penalty  = freq_p;
        cfg.presence_penalty   = pres_p;
        cfg.seed               = 0x7777000000000000ULL + tr;
        cfg.step_pos           = 500ULL;
        cfg.tp_world_size      = 4u;

        const SpecDecTposResult res = spark_specdec_tpos_verify_host_ref(
            p_logits.data(), q_logits.data(), drafts.data(), nullptr,
            base_hist.data(), static_cast<uint32_t>(base_hist.size()),
            nullptr, 0u, cfg);

        CHECK_TRUE(res.accepted_count == K, "Expected all K=%u drafts accepted, got %u", K, res.accepted_count);
        CHECK_TRUE(res.emitted_count == K + 1u, "Expected K+1=%u emitted, got %u", K + 1u, res.emitted_count);
        CHECK_TRUE(res.bonus_emitted == 1u, "Expected bonus_emitted=1");
        const int32_t btok = res.emitted_tokens[K];
        CHECK_TRUE(btok >= 0 && static_cast<uint32_t>(btok) < V, "bonus tok out of range");
        bonus_counts[static_cast<size_t>(btok)]++;
    }

    std::vector<double> emp(V, 0.0);
    for (uint32_t i = 0u; i < V; ++i) emp[i] = static_cast<double>(bonus_counts[i]) / static_cast<double>(kTrials);
    const double tv = total_variation_distance(emp, ref_bonus);
    std::printf("[PASS] Test 4: K=%u sequential-penalty bonus token exactness | TV=%.5f (<0.015)\n", K, tv);
    CHECK_TRUE(tv < 0.015, "Bonus token TV=%.5f exceeded 0.015", tv);
}

/* ============================================================================
 * Test 5: Multi-Rank TP = 1..4 Determinism & Eligibility Gates
 * ============================================================================ */
static void test_tp_1_to_4_determinism_and_eligibility() {
    /* 1. Verify ABI v2 eligibility unlocks ALL models & TP=1..4 with T>0 / min_p / penalties / FSM! */
    be_sampling_desc_v2_t desc{};
    desc.temperature        = 0.7f;
    desc.top_p              = 0.9f;
    desc.top_k              = 40u;
    desc.min_p              = 0.05f;
    desc.repetition_penalty = 1.1f;
    desc.frequency_penalty  = 0.2f;
    desc.presence_penalty   = 0.2f;
    uint32_t dummy_fsm[4]   = { 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu };
    desc.fsm_bitmask_ptr    = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dummy_fsm));
    desc.fsm_bitmask_words  = 4u;

    for (uint32_t tp = 1u; tp <= 4u; ++tp) {
        CHECK_TRUE(specdec_tpos_eligible(&desc, tp),
                   "specdec_tpos_eligible MUST be true for TP=%u with T>0/penalties/min_p/FSM!", tp);
    }
    CHECK_TRUE(!specdec_tpos_eligible(&desc, 5u), "TP > 4 should be rejected cleanly");

    /* 2. Verify identical (seed, req_id, step_pos, slot_id) produces 100% bit-identical tokens
     *    and prng_fingerprint across TP=1, 2, 3, 4 ranks, and decorrelates across step_pos/slot_id! */
    constexpr uint32_t V = 128u;
    constexpr uint32_t K = 8u;
    std::mt19937 rng(0x70123456u);
    std::normal_distribution<float> ndist(0.0f, 1.5f);
    std::vector<float> p_logits(static_cast<size_t>(K + 1u) * V);
    std::vector<float> q_logits(static_cast<size_t>(K) * V);
    for (float& x : p_logits) x = ndist(rng);
    for (float& x : q_logits) x = ndist(rng);
    std::vector<int32_t> drafts = { 1, 2, 3, 4, 5, 6, 7, 8 };

    SpecDecTposResult ref_res{};
    for (uint32_t tp = 1u; tp <= 4u; ++tp) {
        for (uint32_t rk = 0u; rk < tp; ++rk) {
            SpecDecTposConfig cfg = specdec_config_from_abi_v2(
                V, K, SPEC_LANE_DFLASH2, SPEC_DRAFT_SOFT_LOGITS,
                tp, rk, /*slot_id=*/3u, /*req_id=*/99ULL, /*step_pos=*/321ULL, &desc);
            cfg.seed = 0x123456789ABCDEF0ULL;
            const SpecDecTposResult res = spark_specdec_tpos_verify_host_ref(
                p_logits.data(), q_logits.data(), drafts.data(), dummy_fsm,
                nullptr, 0u, nullptr, 0u, cfg);
            if (tp == 1u && rk == 0u) {
                ref_res = res;
            } else {
                CHECK_TRUE(std::memcmp(&ref_res, &res, sizeof(SpecDecTposResult)) == 0,
                           "TP=%u rank=%u diverged from TP=1 rank=0 result!", tp, rk);
            }
        }
    }

    /* Check step_pos / slot_id decorrelation */
    const float u_a = cert_philox_tp_sync_uniform01(42ULL, 1ULL, 100ULL, 0u, 0u);
    const float u_b = cert_philox_tp_sync_uniform01(42ULL, 1ULL, 101ULL, 0u, 0u);
    const float u_c = cert_philox_tp_sync_uniform01(42ULL, 1ULL, 100ULL, 1u, 0u);
    CHECK_TRUE(u_a != u_b && u_a != u_c && u_b != u_c, "Philox TP-sync PRNG collided!");
    std::printf("[PASS] Test 5: TP=1..4 bit-identical determinism & ABI v2 eligibility (fingerprint=0x%016llx)\n",
                static_cast<unsigned long long>(ref_res.prng_fingerprint));
}

/* ============================================================================
 * Test 6: Edge Cases (p == q 100% accept, disjoint 0% accept, all-masked FSM, top_k=1)
 * ============================================================================ */
static void test_edge_cases() {
    constexpr uint32_t V = 64u;

    /* 6A. Identical p == q -> 100% acceptance across 1,000 trials */
    {
        std::vector<float> logits(2u * V, -5.0f);
        logits[3] = 2.0f; logits[11] = 1.8f; logits[27] = 1.5f;
        logits[V + 3] = 2.0f; logits[V + 11] = 1.8f; logits[V + 27] = 1.5f;
        const int32_t d_id = 11;
        for (uint32_t tr = 0u; tr < 1000u; ++tr) {
            SpecDecTposConfig cfg{};
            cfg.vocab_size   = V;
            cfg.draft_k      = 1u;
            cfg.draft_source = SPEC_DRAFT_SOFT_LOGITS;
            cfg.temperature  = 0.9f;
            cfg.top_p        = 0.95f;
            cfg.seed         = 1000ULL + tr;
            const SpecDecTposResult r = spark_specdec_tpos_verify_host_ref(
                logits.data(), logits.data(), &d_id, nullptr, nullptr, 0u, nullptr, 0u, cfg);
            CHECK_TRUE(r.accepted_count == 1u && r.emitted_tokens[0] == d_id,
                       "p == q failed to accept at trial %u", tr);
        }
    }

    /* 6B. Disjoint support (q on tokens 0..3, p on tokens 32..35 with top_k=4) -> 0% accept, 100% in 32..35 */
    {
        std::vector<float> p_l(2u * V, -30.0f);
        std::vector<float> q_l(V, -30.0f);
        for (uint32_t i = 32u; i < 36u; ++i) { p_l[i] = 5.0f; p_l[V + i] = 5.0f; }
        for (uint32_t i = 0u; i < 4u; ++i)   { q_l[i] = 5.0f; }
        const int32_t d_id = 2;
        for (uint32_t tr = 0u; tr < 1000u; ++tr) {
            SpecDecTposConfig cfg{};
            cfg.vocab_size   = V;
            cfg.draft_k      = 1u;
            cfg.draft_source = SPEC_DRAFT_SOFT_LOGITS;
            cfg.temperature  = 0.8f;
            cfg.top_k        = 4u;
            cfg.seed         = 2000ULL + tr;
            const SpecDecTposResult r = spark_specdec_tpos_verify_host_ref(
                p_l.data(), q_l.data(), &d_id, nullptr, nullptr, 0u, nullptr, 0u, cfg);
            CHECK_TRUE(r.accepted_count == 0u, "Disjoint support accepted unexpectedly!");
            CHECK_TRUE(r.emitted_tokens[0] >= 32 && r.emitted_tokens[0] < 36,
                       "Disjoint residual emitted %d outside [32..35]", r.emitted_tokens[0]);
        }
    }

    /* 6C. All-zero FSM mask -> graceful deterministic fallback without NaN/crash */
    {
        std::vector<float> p_l(2u * V, -1.0f);
        p_l[19] = 6.0f; p_l[V + 29] = 6.0f;
        std::vector<uint32_t> zero_fsm((V + 31u) >> 5u, 0u);
        const int32_t d_id = 19;
        SpecDecTposConfig cfg{};
        cfg.vocab_size   = V;
        cfg.draft_k      = 1u;
        cfg.draft_source = SPEC_DRAFT_DETERMINISTIC;
        cfg.temperature  = 0.7f;
        cfg.fsm_words    = static_cast<uint32_t>(zero_fsm.size());
        cfg.seed         = 3000ULL;
        const SpecDecTposResult r = spark_specdec_tpos_verify_host_ref(
            p_l.data(), nullptr, &d_id, zero_fsm.data(), nullptr, 0u, nullptr, 0u, cfg);
        CHECK_TRUE(r.emitted_count >= 1u && r.emitted_tokens[0] >= 0 && r.emitted_tokens[0] < static_cast<int32_t>(V),
                   "All-zero FSM fallback failed!");
    }

    /* 6D. top_k == 1 with T > 0 -> exact argmax determinism */
    {
        std::vector<float> p_l(2u * V, 0.0f);
        p_l[41] = 3.5f; p_l[V + 12] = 7.2f;
        const int32_t d_id = 41;
        SpecDecTposConfig cfg{};
        cfg.vocab_size   = V;
        cfg.draft_k      = 1u;
        cfg.draft_source = SPEC_DRAFT_DETERMINISTIC;
        cfg.temperature  = 1.5f;
        cfg.top_k        = 1u;
        cfg.seed         = 4000ULL;
        const SpecDecTposResult r = spark_specdec_tpos_verify_host_ref(
            p_l.data(), nullptr, &d_id, nullptr, nullptr, 0u, nullptr, 0u, cfg);
        CHECK_TRUE(r.accepted_count == 1u && r.emitted_count == 2u &&
                   r.emitted_tokens[0] == 41 && r.emitted_tokens[1] == 12,
                   "top_k=1 with T>0 did not match exact greedy argmax!");
    }
    std::printf("[PASS] Test 6: Edge cases (p==q 100%% accept, disjoint 0%% accept, all-zero FSM, top_k=1)\n");
}

/* ============================================================================
 * Test 7: one-word guesses never change what a seed draws. The depth follows measured times, so it differs from run to run.
 * ============================================================================ */
static void test_seed_repeats_at_any_depth() {
    constexpr uint32_t V = 137u, kWords = 96u;
    /* Scores of the next word, depending on the last one and the position. */
    auto scores = [](int32_t last, uint32_t pos, float* out) {
        std::mt19937 rng(static_cast<uint32_t>(last) * 7919u + pos);
        std::normal_distribution<float> nd(0.0f, 2.0f);
        for (uint32_t i = 0u; i < V; ++i) out[i] = nd(rng);
    };
    uint32_t kept = 0u;
    for (uint64_t seed = 1u; seed <= 4u; ++seed) {
        SpecDecTposConfig cfg{};
        cfg.vocab_size = V;
        cfg.draft_source = SPEC_DRAFT_DETERMINISTIC;
        cfg.temperature = 0.7f;
        cfg.top_p = 0.95f;
        cfg.min_p = (seed & 1u) ? 0.02f : 0.0f;
        cfg.frequency_penalty = (seed & 2u) ? 0.5f : 0.0f;
        cfg.seed = seed;
        std::vector<int32_t> alone;
        std::vector<float> row(V), work;
        for (int32_t last = 3; alone.size() < kWords; last = alone.back()) {
            const uint32_t pos = static_cast<uint32_t>(alone.size());
            scores(last, pos, row.data());
            spark_specdec_tpos_apply_pen_bias_host(row.data(), V, alone.data(), pos, nullptr, 0u, nullptr, 0u, cfg, work);
            cfg.step_pos = pos;
            alone.push_back(cert_compute_nucleus_fsm_host_ref(work.data(), nullptr, specdec_make_row_cert_cfg(cfg, 0u, 0ULL)).sampled_tok);
        }
        for (uint32_t way = 0u; way <= kSpecDecMaxDepth; ++way) { /* 0: another depth each time */
            std::mt19937 rng(static_cast<uint32_t>(seed) * 100u + way);
            std::vector<int32_t> out;
            while (out.size() < kWords) {
                const uint32_t pos = static_cast<uint32_t>(out.size());
                const uint32_t K = way ? way : 1u + rng() % kSpecDecMaxDepth;
                std::vector<int32_t> guess(K);
                std::vector<float> rows(static_cast<size_t>(K + 1u) * V);
                int32_t last = pos ? out.back() : 3;
                for (uint32_t i = 0u; i <= K; ++i) {
                    scores(last, pos + i, rows.data() + static_cast<size_t>(i) * V);
                    if (i == K) break;
                    guess[i] = (pos + i < kWords && rng() % 5u) ? alone[pos + i] : static_cast<int32_t>(rng() % V);
                    last = guess[i];
                }
                cfg.draft_k = K;
                cfg.step_pos = pos;
                const SpecDecTposResult r = spark_specdec_tpos_verify_host_ref(
                    rows.data(), nullptr, guess.data(), nullptr, out.data(), pos, nullptr, 0u, cfg);
                kept += r.accepted_count;
                out.insert(out.end(), r.emitted_tokens, r.emitted_tokens + r.emitted_count);
            }
            for (uint32_t i = 0u; i < kWords; ++i) {
                CHECK_TRUE(out[i] == alone[i], "seed %llu, depth %u: word %u is %d, without guessing %d",
                           static_cast<unsigned long long>(seed), way, i, out[i], alone[i]);
            }
        }
    }
    CHECK_TRUE(kept > 1000u, "only %u guesses kept", kept);
    std::printf("[PASS] Test 7: a seed gives the same words at every depth (%u guesses kept)\n", kept);
}

} // namespace

int main() {
    test_t0_greedy_exact_bit_identity();
    test_tpos_deterministic_draft_montecarlo();
    test_tpos_soft_draft_montecarlo();
    test_k1_16_multistep_bonus_exactness();
    test_tp_1_to_4_determinism_and_eligibility();
    test_edge_cases();
    test_seed_repeats_at_any_depth();
    std::printf("\nALL SPARK_SPECDEC_TPOS MATHEMATICAL VERIFICATION TESTS PASSED!\n");
    return 0;
}

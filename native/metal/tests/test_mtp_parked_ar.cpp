/*
 * CPU-only C++20/ObjC++20 unit test for Issue #282 (zero-tax parked MTP AR + catch-up guard).
 * Strictly CPU-only: never touches Metal devices, queues, or GPU execution.
 */
#define BE_MTP_CPU_ONLY 1
#include "../metal_mtp.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

struct SimResult {
    uint32_t total_tokens = 0u;
    uint32_t ar_steps = 0u;
    uint32_t parked_ar_steps = 0u;
    uint32_t parked_skipped_commit = 0u;
    uint32_t total_commits = 0u;
    uint32_t stale_commits = 0u;
    uint32_t stale_probes = 0u;
    uint32_t kv_len_mismatches = 0u;
    bool kv_gap = false;
    double total_ms = 0.0;
};

/* Deterministic fractional-acceptance accumulator matching expected acceptance rate `acc_rate`. */
static uint32_t det_accept(uint32_t k, double acc_rate, double& frac_carry) {
    /* Expected accepted tokens for depth k under geometric acceptance p = acc_rate:
     * E[acc] = sum_{j=1..k} p^j. */
    double e_acc = 0.0, p = 1.0;
    for (uint32_t j = 0u; j < k; ++j) {
        p *= acc_rate;
        e_acc += p;
    }
    frac_carry += e_acc;
    uint32_t a = (uint32_t)std::floor(frac_carry + 1e-9);
    if (a > k) a = k;
    frac_carry -= (double)a;
    return a;
}

static SimResult run_m2_max_sim(double off_tok_s, double acc_rate, uint32_t max_tokens,
                                bool use_fix, bool inject_shared_batch_step = false) {
    BeMtpDepthBySpeed ctrl;
    ctrl.reset(3u, 5u);

    const double pure_ar_ms = 1000.0 / off_tok_s; /* 52.5 tok/s -> 19.0476 ms */
    const double capture_tax_ms = pure_ar_ms * 0.015; /* allow_dh16 disabled + hidden copy */
    const double commit_cb_ms = pure_ar_ms * 0.14;    /* 2nd synchronous Metal CB (~14% tax) */
    /* 256E top-8 MoE + 1-layer MTP on M2 Max Metal 3: sublinear unique-expert fanout + 1.5 ms/draft. */
    auto spec_draft_ms = [&](uint32_t k) { return 1.5 * (double)k; };
    auto spec_verify_ms = [&](uint32_t k) { return pure_ar_ms * (1.0 + 0.38 * std::pow((double)k, 0.70)); };

    SimResult res{};
    uint32_t pos = 64u;
    uint32_t kv_len = pos - 1u; /* After cold prefill of 64 tokens, kv_len == 63, b_h_last == h[63]. */
    uint32_t h_last_pos = pos - 1u;
    bool catch_up = false;
    double frac_carry = 0.0;
    uint32_t step_idx = 0u;

    while (res.total_tokens < max_tokens) {
        const uint32_t rem = max_tokens - res.total_tokens;
        const uint32_t cap_out = (rem > 16u) ? 16u : rem;
        ++step_idx;

        if (inject_shared_batch_step && (step_idx == 10u || step_idx == 80u)) {
            /* Simulate PR #280 v2_slot0_stepped_plain() taking 1 shared plain step on slot 0. */
            pos += 1u;
            kv_len = pos - 1u;
            catch_up = true;
            res.kv_gap = true;
        }

        uint32_t k_want = 0u;
        if (cap_out >= 2u) {
            if (!catch_up) {
                k_want = ctrl.choose_depth(cap_out + 1u, 0u);
            } else if (use_fix && ctrl.is_parked_skip_commit()) {
                (void)ctrl.choose_depth(cap_out + 1u, 0u);
            }
        }
        uint32_t k_prop = (cap_out >= 2u) ? std::min<uint32_t>(k_want, std::min<uint32_t>(cap_out - 1u, 5u)) : 0u;

        if (k_prop >= 1u) {
            if (h_last_pos != pos - 1u) ++res.stale_probes;
            if (kv_len != pos - 1u) ++res.kv_len_mismatches;
            const double d_ms = spec_draft_ms(k_prop);
            const double v_ms = spec_verify_ms(k_prop);
            const uint32_t acc = det_accept(k_prop, acc_rate, frac_carry);
            const double post_commit_ms = (acc > 0u) ? (commit_cb_ms * 0.6) : 0.0;
            res.total_ms += d_ms + v_ms + post_commit_ms;
            kv_len = pos + acc;
            h_last_pos = pos + acc;
            ctrl.observe_spec(k_prop, acc, d_ms, v_ms + post_commit_ms);
            pos += 1u + acc;
            res.total_tokens += 1u + acc;
            continue;
        }

        ++res.ar_steps;
        const bool in_parked_block = ctrl.started && ctrl.best == 0u && ctrl.now == 0u && !ctrl.trying;
        if (in_parked_block) ++res.parked_ar_steps;

        const bool skip_commit = use_fix && ctrl.is_parked_skip_commit();
        const bool capture_mtp = !skip_commit;
        const double step_ms = pure_ar_ms + (capture_mtp ? capture_tax_ms : 0.0);
        res.total_ms += step_ms;

        double observed_ms = step_ms;
        if (skip_commit) {
            ++res.parked_skipped_commit;
            res.kv_gap = true;
            catch_up = true;
            kv_len = pos;
        } else {
            const bool do_commit = use_fix ? !catch_up : true;
            if (do_commit) {
                ++res.total_commits;
                if (h_last_pos != pos - 1u) ++res.stale_commits;
                res.total_ms += commit_cb_ms;
                if (!use_fix) observed_ms += commit_cb_ms;
                kv_len = pos;
            } else {
                kv_len = pos;
            }
            h_last_pos = pos;
            catch_up = false;
        }
        ctrl.observe_ar(observed_ms);
        pos += 1u;
        res.total_tokens += 1u;
    }
    return res;
}

} // namespace

int main() {
    const double off_tok_s = 52.5;
    const uint32_t max_tokens = 512u;

    /* 1. Chris's M2 Max low-acceptance profile across acc in [0.25, 0.34] */
    const double acc_cases[3] = { 0.25, 0.30, 0.34 };
    for (double acc : acc_cases) {
        SimResult fixed = run_m2_max_sim(off_tok_s, acc, max_tokens, /*use_fix=*/true);
        SimResult broken = run_m2_max_sim(off_tok_s, acc, max_tokens, /*use_fix=*/false);

        const double fixed_tok_s = (double)fixed.total_tokens * 1000.0 / fixed.total_ms;
        const double broken_tok_s = (double)broken.total_tokens * 1000.0 / broken.total_ms;
        const double skip_ratio = (fixed.parked_ar_steps > 0u)
            ? ((double)fixed.parked_skipped_commit / (double)fixed.parked_ar_steps) : 0.0;
        const double eff_ratio = fixed_tok_s / off_tok_s;

        std::printf("[acc=%.2f] off=%.2f broken=%.2f (%.1f%%) fixed=%.2f (%.1f%%) parked=%u skipped=%u (%.1f%%) commits=%u stale_c=%u stale_p=%u kv_mm=%u\n",
                    acc, off_tok_s, broken_tok_s, 100.0 * broken_tok_s / off_tok_s,
                    fixed_tok_s, 100.0 * eff_ratio, fixed.parked_ar_steps, fixed.parked_skipped_commit,
                    100.0 * skip_ratio, fixed.total_commits, fixed.stale_commits, fixed.stale_probes,
                    fixed.kv_len_mismatches);

        if (fixed.parked_ar_steps < 300u) {
            std::fprintf(stderr, "FAIL: acc=%.2f did not park cleanly (parked=%u)\n", acc, fixed.parked_ar_steps);
            return 1;
        }
        if (skip_ratio <= 0.95) {
            std::fprintf(stderr, "FAIL: acc=%.2f skip_ratio=%.4f <= 0.95\n", acc, skip_ratio);
            return 1;
        }
        if (eff_ratio < 0.97) {
            std::fprintf(stderr, "FAIL: acc=%.2f eff_ratio=%.4f < 0.97\n", acc, eff_ratio);
            return 1;
        }
        if (fixed.stale_commits != 0u || fixed.stale_probes != 0u || fixed.kv_len_mismatches != 0u) {
            std::fprintf(stderr, "FAIL: acc=%.2f invariant violation stale_c=%u stale_p=%u kv_mm=%u\n",
                         acc, fixed.stale_commits, fixed.stale_probes, fixed.kv_len_mismatches);
            return 1;
        }
    }

    /* 2. PR #280 shared-batch interleaving (catch-up step must NEVER commit stale b_h_last!) */
    {
        SimResult batch_fixed = run_m2_max_sim(off_tok_s, 0.30, max_tokens, /*use_fix=*/true, /*inject_shared_batch_step=*/true);
        if (batch_fixed.stale_commits != 0u || batch_fixed.stale_probes != 0u || batch_fixed.kv_len_mismatches != 0u) {
            std::fprintf(stderr, "FAIL: shared-batch catch-up invariant violation stale_c=%u stale_p=%u kv_mm=%u\n",
                         batch_fixed.stale_commits, batch_fixed.stale_probes, batch_fixed.kv_len_mismatches);
            return 1;
        }
        std::printf("[shared-batch] PASS stale_c=0 stale_p=0 kv_mm=0 parked=%u skipped=%u\n",
                    batch_fixed.parked_ar_steps, batch_fixed.parked_skipped_commit);
    }

    /* 3. High-acceptance stream (acc=0.90) on flatter verify (e.g. dense/small-MoE): MTP wins, stays active, never sets kv_gap! */
    {
        BeMtpDepthBySpeed ctrl;
        ctrl.reset(3u, 5u);
        const double pure_ar_ms = 1000.0 / off_tok_s;
        uint32_t toks = 0u, skipped = 0u;
        double ms_tot = 0.0, carry = 0.0;
        while (toks < max_tokens) {
            const uint32_t rem = max_tokens - toks;
            const uint32_t cap = (rem > 16u) ? 16u : rem;
            uint32_t kw = (cap >= 2u) ? ctrl.choose_depth(cap + 1u, 0u) : 0u;
            uint32_t kp = (cap >= 2u) ? std::min<uint32_t>(kw, std::min<uint32_t>(cap - 1u, 5u)) : 0u;
            if (kp >= 1u) {
                const double d_ms = 1.5 * (double)kp;
                const double v_ms = pure_ar_ms * (1.0 + 0.05 * (double)kp);
                const uint32_t acc = det_accept(kp, 0.90, carry);
                ms_tot += d_ms + v_ms;
                ctrl.observe_spec(kp, acc, d_ms, v_ms);
                toks += 1u + acc;
            } else {
                if (ctrl.is_parked_skip_commit()) ++skipped;
                ms_tot += pure_ar_ms;
                ctrl.observe_ar(pure_ar_ms);
                toks += 1u;
            }
        }
        const double fast_tok_s = (double)toks * 1000.0 / ms_tot;
        std::printf("[acc=0.90] fast=%.2f tok/s (%.2fx off) skipped=%u\n",
                    fast_tok_s, fast_tok_s / off_tok_s, skipped);
        if (skipped != 0u || fast_tok_s <= off_tok_s * 1.5) {
            std::fprintf(stderr, "FAIL: high-acceptance stream regressed (fast=%.2f skipped=%u)\n", fast_tok_s, skipped);
            return 1;
        }
    }

    std::printf("ALL_ISSUE_282_TESTS_PASS\n");
    return 0;
}

#pragma once
/* Who gets how many rows of one shared check, and how well each seat's guesses have done. Host only. */
#include "spark_ds41_seats.h"

namespace bloodengine::spark {

/* Time of a shared pass: 57, 66, 74, 80, 97 and 180 ms for 2, 3, 4, 6, 8 and 16 rows (one Spark, JANGHT1.4 pack,
 * 2,000 MHz, 2 Jan 2027), and the line through them. Fixed numbers, so the same chats always get the same rows. */
inline constexpr float kSeatPassMs = 35.9f;
inline constexpr float kSeatRowMs  = 8.7f;

/* seat-plan */
/* Running hit rate of one seat's guesses. */
struct SeatStats {
    float q[8]{1.0f, 0.78f, 0.68f, 0.58f, 0.48f, 0.38f, 0.28f, 0.22f}; /* q[j]: guess j (1..7) right after the ones before it */
    void observe(uint32_t drafted, uint32_t accepted) {
        const uint32_t k_obs = drafted < 7u ? drafted : 7u;
        if (k_obs == 0u) return;
        const uint32_t k_acc = accepted < k_obs ? accepted : k_obs;
        const float kAlpha = 0.25f;
        for (uint32_t j = 1u; j <= k_acc; ++j) {
            float c = q[j];
            if (!(c >= 0.0f && c <= 1.0f)) c = c > 1.0f ? 1.0f : 0.0f;
            q[j] = (1.0f - kAlpha) * c + kAlpha;
        }
        if (accepted < k_obs) {
            /* The first wrong guess only says something about itself. */
            const uint32_t jn = accepted + 1u;
            float c = q[jn];
            if (!(c >= 0.0f && c <= 1.0f)) c = c > 1.0f ? 1.0f : 0.0f;
            q[jn] = (1.0f - kAlpha) * c;
        } else if (accepted == k_obs && k_obs < 7u) {
            const uint32_t jn = k_obs + 1u;
            float c = q[jn];
            if (!(c >= 0.0f && c <= 1.0f)) c = c > 1.0f ? 1.0f : 0.0f;
            c += 0.12f;
            q[jn] = c > 0.95f ? 0.95f : c;
        }
    }
    uint32_t quiet = 0u; /* steps without guesses because they did not pay */
    /* Guessing pays, or it is time to try once more. */
    bool try_guess() {
        if (q[1] >= 0.30f) { quiet = 0u; return true; }
        if (++quiet < 7u) return false;
        quiet = 0u;
        return true;
    }
    void reset() { *this = SeatStats{}; }
};

/* rows[i] (1..8) for want[i]; their sum is at most row_budget. Every seat gets its one row first.
 * base_ms + row_ms * rows is the time of a pass. Returns the total. */
inline uint32_t plan_seat_rows(const SeatWant* want, uint32_t n, uint32_t row_budget,
                               float base_ms, float row_ms, uint32_t* rows) {
    if (rows == nullptr) return 0u;
    uint32_t total = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        rows[i] = 1u;
        ++total;
    }
    if (n == 0u || want == nullptr || row_budget <= total) return total;

    const double base_ms_d = base_ms > 0.0f ? double(base_ms) : 0.0;
    const double row_ms_d = row_ms > 0.0f ? double(row_ms) : 0.0;
    double words = double(total);
    while (total < row_budget) {
        uint32_t pick = n;
        double pick_surv = -1.0;
        for (uint32_t i = 0u; i < n; ++i) {
            uint32_t cap_rows = want[i].max_emit;
            if (cap_rows == 0u) cap_rows = 1u;
            if (cap_rows > 8u) cap_rows = 8u;
            uint32_t cap_guess = want[i].n_guess;
            if (cap_guess > 7u) cap_guess = 7u;
            if (cap_guess > cap_rows - 1u) cap_guess = cap_rows - 1u;
            const uint32_t g = rows[i] - 1u;
            if (g >= cap_guess) continue;
            /* Chance that guess g and all guesses before it are right. */
            double surv = 1.0;
            for (uint32_t h = 0u; h <= g; ++h) {
                float p = want[i].p_accept[h];
                if (!(p >= 0.0f && p <= 1.0f)) p = p > 1.0f ? 1.0f : 0.0f;
                surv *= double(p);
            }
            if (surv > pick_surv) {
                pick = i;
                pick_surv = surv;
            }
        }
        if (pick == n) break;
        const double now_ms = base_ms_d + row_ms_d * double(total);
        const double next_ms = base_ms_d + row_ms_d * double(total + 1u);
        const double lhs = (words + pick_surv) * now_ms;
        const double rhs = words * next_ms;
        if (!(lhs > rhs)) break;
        ++rows[pick];
        ++total;
        words += pick_surv;
    }
    return total;
}
/* The plan counts only the pass. Running the drafter costs each guessing seat draft_ms more: a seat whose guesses
 * don't earn that back at the pass's own rate goes back to one row. Returns the new total. */
inline uint32_t drop_costly_guesses(const SeatWant* want, uint32_t n, float base_ms, float row_ms, float draft_ms, uint32_t* rows) {
    uint32_t total = 0u;
    for (uint32_t i = 0u; i < n; ++i) total += rows[i];
    const double rate = double(n) / (double(base_ms) + double(row_ms) * double(n)); /* words per ms without guesses */
    for (uint32_t i = 0u; i < n; ++i) {
        if (rows[i] < 2u) continue;
        double surv = 1.0, gain = 0.0;
        for (uint32_t j = 0u; j + 1u < rows[i]; ++j) { surv *= double(want[i].p_accept[j]); gain += surv; }
        if (gain > rate * ((want[i].copied ? 0.0 : double(draft_ms)) + double(row_ms) * double(rows[i] - 1u))) continue;
        total -= rows[i] - 1u;
        rows[i] = 1u;
    }
    return total;
}
/* END seat-plan */

} // namespace bloodengine::spark

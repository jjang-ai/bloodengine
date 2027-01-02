"""CPU test for spark_seat_plan.h: the row plan against every possible split. Run: python3 tests/spark_seat_plan.py"""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

SRC = r"""
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include "spark_seat_plan.h"
using namespace bloodengine::spark;
static double words(const SeatWant& w, uint32_t rows) { double s = 1, t = 1; for (uint32_t j = 0; j + 1 < rows; ++j) { s *= w.p_accept[j]; t += s; } return t; }
int main() {
    std::mt19937 g(3); std::uniform_real_distribution<float> u(0, 1); double worst = 1;
    for (int it = 0; it < 3000; ++it) {
        const uint32_t n = 1 + g() % 4, budget = n + g() % (13 - n); SeatWant w[4]; uint32_t lim[4], rows[4];
        const float base = 20 + 40 * u(g), row = 1 + 9 * u(g);
        for (uint32_t i = 0; i < n; ++i) { w[i].max_emit = 1 + g() % 8; w[i].n_guess = g() % 8; for (float& p : w[i].p_accept) p = u(g); lim[i] = std::min(w[i].max_emit, w[i].n_guess + 1); }
        const uint32_t total = plan_seat_rows(w, n, budget, base, row, rows); uint32_t sum = 0; double got = 0;
        for (uint32_t i = 0; i < n; ++i) { assert(rows[i] >= 1 && rows[i] <= lim[i]); sum += rows[i]; got += words(w[i], rows[i]); }
        assert(sum == total && total <= budget); got /= base + row * total;
        double best = 0; uint32_t r[4] = {1, 1, 1, 1};
        for (r[0] = 1; r[0] <= lim[0]; ++r[0]) for (r[1] = 1; r[1] <= (n > 1 ? lim[1] : 1); ++r[1]) for (r[2] = 1; r[2] <= (n > 2 ? lim[2] : 1); ++r[2]) for (r[3] = 1; r[3] <= (n > 3 ? lim[3] : 1); ++r[3]) {
            uint32_t m = 0; double t = 0; for (uint32_t i = 0; i < n; ++i) { m += r[i]; t += words(w[i], r[i]); }
            if (m <= budget) best = std::max(best, t / (base + row * m));
        }
        worst = std::min(worst, got / best);
    }
    assert(worst > 0.9999);
    SeatWant many[12]; uint32_t rows[12]; for (auto& w : many) { w.max_emit = 8; w.n_guess = 7; for (float& p : w.p_accept) p = NAN; }
    assert(plan_seat_rows(many, 12, 8, 40, 5, rows) == 12 && rows[11] == 1 && plan_seat_rows(many, 2, 16, 40, 5, rows) == 2);
    SeatWant d[2]; uint32_t dr[2] = {3, 2}; for (auto& w : d) { w.max_emit = 8; w.n_guess = 7; } d[0].p_accept[0] = d[0].p_accept[1] = 0.9f; d[1].p_accept[0] = 0.1f;
    assert(drop_costly_guesses(d, 2, 46, 7, 4.5f, dr) == 4 && dr[0] == 3 && dr[1] == 1);
    SeatStats s; const float q3 = s.q[3]; s.observe(3, 1); assert(s.q[1] > 0.78f && s.q[2] < 0.68f && s.q[3] == q3);
    s.observe(3, 3); assert(s.q[3] > q3 && s.q[4] > 0.48f); s.observe(9, 99); for (float q : s.q) assert(q >= 0 && q <= 1);
    for (int i = 0; i < 9; ++i) s.observe(1, 0);
    int tries = 0; for (int i = 0; i < 70; ++i) tries += s.try_guess(); assert(tries == 10);
    s.reset(); assert(s.try_guess());
    std::printf("worst plan is %.4f of the best\nPASS\n", worst);
}
"""
with TemporaryDirectory() as d:
    (Path(d) / "t.cpp").write_text(SRC)
    subprocess.run(["c++", "-std=c++17", "-O1", "-Wall", "-Wextra", "-Werror", "-fsanitize=address,undefined", "-I", Path(__file__).resolve().parents[1] / "spark", f"{d}/t.cpp", "-o", f"{d}/t"], check=True)
    subprocess.run([f"{d}/t"], check=True)

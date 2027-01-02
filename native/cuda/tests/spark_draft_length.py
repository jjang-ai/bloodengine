"""Check that the draft length follows the text: close to the best fixed length on easy, hard and mixed text."""
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

SRC = Path(__file__).resolve().parents[1] / "spark" / "spark_dflash2.cuh"
MAIN = r"""
struct Case { const char* name; double easy, hard, change; };

int main() {
    using Cost = double (*)(int);
    /* ms for a check of W rows: as traced on Muse JANG_4M on one Spark, nearly flat, rising steeply, and as timed
       on dense NVFP4 Muse, where more than 8 rows take a dearer kernel. */
    const Cost costs[] = {
        [](int W) { return 88.0 + 2.5 * (W - 1); },
        [](int W) { return 88.0 * (1.0 + 0.0045 * (W - 1)); },
        [](int W) { return 88.0 * (1.0 + 0.05 * (W - 1)); },
        [](int W) { return W <= 8 ? 75.0 + 1.9 * (W - 1) : 124.0 + 4.1 * (W - 10); }};
    const Case cases[] = {{"prose", .63, .63, 0}, {"mixed prose", .85, .40, .08}, {"code", .87, .87, 0},
                          {"mixed code", .97, .60, .05}, {"copy", .99, .99, 0}, {"hopeless", .1, .1, 0}};
    const double draft_ms = 12.0;
    int bad = 0;
    for (int c = 0; c < 4; ++c) for (const Case& t : cases) {
        auto speed = [&](int fixed) {
            double ms = 0; int tokens = 0;
            for (int seed = 0; seed < 60; ++seed) {
                std::mt19937 g(seed);
                std::uniform_real_distribution<> u;
                SparkAdaptiveDraftController ctrl;
                ctrl.reset(15u);
                bool easy = true;
                for (int n = 0; n < 256;) {
                    const int K = fixed >= 0 ? std::min(fixed, 255 - n) : int(ctrl.choose_depth(256 - n, 0u));
                    auto right = [&] { if (u(g) < t.change) easy = !easy; return u(g) < (easy ? t.easy : t.hard); };
                    int ok = 0;
                    while (ok < K && right()) ++ok;
                    const double v = costs[c](K + 1);
                    if (fixed < 0) { if (K) ctrl.observe_spec(K, ok, draft_ms, v, false); else ctrl.observe_ar(v); }
                    ms += v + (K ? draft_ms : 0.0);
                    n += ok + 1; tokens += ok + 1;
                }
            }
            return 1000.0 * tokens / ms;
        };
        double best = 0;
        for (int k = 0; k <= 15; ++k) best = std::max(best, speed(k));
        const double got = speed(-1);
        printf("%d %-12s %6.1f of %6.1f tok/s\n", c, t.name, got, best);
        if (got < 0.93 * best) ++bad;
    }
    return bad;
}
"""

text = SRC.read_text()
start = text.index("class SparkAdaptiveDraftController {")
with TemporaryDirectory() as tmp:
    cpp = Path(tmp) / "t.cpp"
    heads = ("algorithm", "cmath", "cstdint", "cstdio", "cstring", "random", "unordered_map", "vector")
    cpp.write_text("".join(f"#include <{h}>\n" for h in heads) + text[start:text.index("\n};\n", start) + 4] + MAIN)
    subprocess.run(["c++", "-std=c++17", "-O2", "-Wall", "-Werror", str(cpp), "-o", tmp + "/t"], check=True)
    subprocess.run([tmp + "/t"], check=True)

"""Check where a draft is cut: close to the best fixed cutoff on any card, also when the drafter is too sure of itself."""
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

SRC = Path(__file__).resolve().parents[1] / "spark" / "spark_dflash2.cuh"
MAIN = r"""
struct Text { const char* name; double sure; }; /* share of the words that are easy to guess */
struct Card { const char* name; double first, row; }; /* ms for a check of 1 row, and for each one more */

int main() {
    const Card cards[] = {{"experts in RAM", 6.4, 0.7}, {"flat", 88.0, 0.4}, {"steep", 20.0, 6.0}};
    const Text texts[] = {{"prose", .35}, {"code", .75}, {"copy", .97}, {"hopeless", .02}};
    const int block = 7; const double draft_ms = 1.25;
    int bad = 0;
    for (const Card& c : cards) for (const Text& t : texts) for (double power : {1.0, 0.5}) { /* 0.5: says 0.5 where 0.25 is right */
        auto speed = [&](double fixed) {
            double ms = 0; int tokens = 0;
            SparkAdaptiveDraftController ctrl;
            for (int seed = 0; seed < 40; ++seed) {
                std::mt19937 g(seed); std::uniform_real_distribution<> u;
                ctrl.reset(block);
                for (int n = 0; n < 512;) {
                    float conf[block]; bool ok[block];
                    for (int j = 0; j < block; ++j) {
                        const double p = u(g) < t.sure ? 0.9 + 0.1 * u(g) : u(g);
                        conf[j] = float(std::pow(p, power)); ok[j] = u(g) < p;
                    }
                    int K = 0;
                    if (fixed < 0) K = int(ctrl.sure_depth(conf, block));
                    else { double reach = 1; while (K < block && (reach *= conf[K]) >= fixed) ++K; K = std::max(1, K); }
                    int right = 0; while (right < K && ok[right]) ++right;
                    const double v = (c.first + c.row * K) * (0.97 + 0.06 * u(g));
                    if (fixed < 0) ctrl.observe_sure(conf, K, right, draft_ms + v);
                    ms += v + draft_ms; n += right + 1; tokens += right + 1;
                }
            }
            return 1000.0 * tokens / ms;
        };
        double best = 0, at = 0;
        for (double f = 0; f <= 0.9; f += 0.05) if (const double s = speed(f); s > best) { best = s; at = f; }
        const double got = speed(-1);
        printf("%-14s %-9s %s  %6.1f of %6.1f tok/s (cutoff %.2f)\n", c.name, t.name, power < 1 ? "too sure" : "honest  ", got, best, at);
        if (got < 0.98 * best) ++bad;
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

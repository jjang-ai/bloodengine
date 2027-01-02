"""Copy drafts on a CPU: the words never change, edits are followed, and another chat is noticed."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]

CODE = r"""
#include "spark_copy_draft.h"
#include <cassert>
#include <cstdio>
#include <random>
using bloodengine::spark::CopyDraft;
using Ids = std::vector<int32_t>;

struct Run { Ids words; unsigned checks = 0, copies = 0, wrong = 0; };

// `target` is what the model would write. Without a copy a check yields one word.
static Run write(CopyDraft& c, Ids hist, const Ids& target, unsigned rows) {
    Run r;
    size_t at = 0;
    hist.push_back(target[at++]);
    r.words.push_back(hist.back());
    while (at < target.size()) {
        Ids d;
        const unsigned room = unsigned(target.size() - at) - 1u;
        unsigned acc = 0;
        if (c.propose(hist, rows, room, d)) {
            assert(!d.empty() && d.size() < rows && d.size() <= room);
            while (acc < d.size() && d[acc] == target[at + acc]) ++acc;
            c.observe(acc);
            ++r.copies;
            r.wrong += unsigned(d.size()) - acc;
        }
        for (unsigned i = 0; i <= acc; ++i) { hist.push_back(target[at]); r.words.push_back(target[at++]); }
        ++r.checks;
    }
    return r;
}

int main() {
    std::mt19937 rng(7);
    auto text = [&](size_t n, int vocab) { Ids t(n); for (auto& x : t) x = int(rng() % vocab); return t; };
    Ids file = text(2000, 50000);
    for (unsigned rows : {8u, 11u, 16u}) {
        // One word replaced, three put in, two taken out.
        Ids edited = file;
        edited[400] = 60001;
        edited.insert(edited.begin() + 900, {60002, 60003, 60004});
        edited.erase(edited.begin() + 1500, edited.begin() + 1502);
        CopyDraft c;
        Run r = write(c, file, edited, rows);
        assert(r.words == edited);
        const unsigned ideal = unsigned(edited.size() / rows);
        printf("edit, %u rows: %zu words in %u checks (at best %u), %u wrong\n", rows, edited.size(), r.checks, ideal, r.wrong);
        assert(r.checks < ideal + 60);

        // The same object, now another chat of the same length or longer.
        Ids other = text(2600, 50000);
        Run s = write(c, other, other, rows);
        assert(s.words == other && s.checks < other.size() / rows + 40);

        // New text has nothing to copy.
        CopyDraft n;
        Ids fresh = text(2000, 50000);
        Run f = write(n, file, fresh, rows);
        assert(f.words == fresh && f.copies == 0);

        // Repeats that keep breaking off: still the right words, and few wasted guesses.
        CopyDraft m;
        Ids src, want;
        for (int i = 0; i < 80; ++i) {
            Ids head = text(14, 50000);
            src.insert(src.end(), head.begin(), head.end());
            want.insert(want.end(), head.begin(), head.end());
            for (int j = 0; j < 20; ++j) { src.push_back(int(rng() % 50000)); want.push_back(int(rng() % 50000)); }
        }
        Run b = write(m, src, want, rows);
        assert(b.words == want);
        printf("broken repeats, %u rows: %u copies, %u wrong in %zu words\n", rows, b.copies, b.wrong, want.size());
        assert(b.wrong < want.size() / 2);

        // Two ranks with the same words pick the same drafts.
        CopyDraft a0, a1;
        Ids h = file, d0, d1;
        for (size_t i = 0; i < 300; ++i) {
            h.push_back(edited[i]);
            const bool p0 = a0.propose(h, rows, 99, d0), p1 = a1.propose(h, rows, 99, d1);
            assert(p0 == p1 && d0 == d1);
            a0.observe(unsigned(i % 5)); a1.observe(unsigned(i % 5));
        }
    }
    // Edges: short chats, no room, and a chat that was cut back.
    CopyDraft e;
    Ids d;
    for (size_t n = 0; n < 30; ++n) { Ids h(n, 5); e.propose(h, 16, 9, d); assert(d.size() <= 9); e.observe(0); }
    assert(!e.propose(Ids(50, 5), 16, 0, d) && !e.propose(Ids(50, 5), 1, 9, d));
    e.propose(Ids(50, 5), 16, 9, d);
    e.propose(Ids(20, 6), 16, 9, d);
    for (int x : d) assert(x == 6);

    // Short matches: dropped while they fail, back again when they hold, and trusted from the start in an edit.
    using bloodengine::spark::CopyTrust;
    CopyTrust t;
    for (int i = 0; i < 40; ++i) t.saw_draft(5u, 4u);
    assert(!t.alone(3u) && !t.alone(15u) && t.tail());
    unsigned tried = 0;
    for (int i = 0; i < 400; ++i) if (t.tail()) { ++tried; t.saw_tail(6u, 0u); }
    printf("useless tails: tried %u of 400 times\n", tried);
    assert(tried > 2u && tried < 40u);
    for (int i = 0; i < 20; ++i) t.saw_alone(15u, 15u);
    assert(t.alone(15u) && t.alone(3u));
    t.reset();
    for (int i = 0; i < 40; ++i) t.saw_draft(3u, 1u); /* a drafter that guesses badly */
    assert(t.alone(6u));
    // A limit above the start must not shut a match out for good: one try in a long while, and perfect ones stay.
    t.reset();
    for (int i = 0; i < 200; ++i) t.saw_draft(5u, 5u);
    assert(!t.tail());
    unsigned tails = 0, lone = 0, bad = 0;
    for (int i = 0; i < 1000; ++i) if (t.tail()) { ++tails; t.saw_tail(6u, 6u); }
    for (int i = 0; i < 1000; ++i) if (t.alone(15u)) { ++lone; t.saw_alone(15u, 15u); }
    CopyTrust w;
    for (int i = 0; i < 200; ++i) w.saw_draft(5u, 5u);
    for (int i = 0; i < 1000; ++i) { if (w.tail()) { ++bad; w.saw_tail(6u, 0u); } if (w.alone(15u)) { ++bad; w.saw_alone(15u, 0u); } }
    printf("behind a perfect drafter: %u tails, %u alone, %u useless ones in 1000\n", tails, lone, bad);
    assert(tails > 950u && lone > 800u && bad > 2u && bad < 60u);
    t.saw_alone(0u, 0u); t.saw_tail(0u, 0u); t.saw_draft(0u, 0u);
    CopyDraft u;
    Ids twice = file, got;
    twice.insert(twice.end(), file.begin(), file.begin() + 40);
    for (int i = 0; i < 40; ++i) u.trust.saw_draft(5u, 4u);
    assert(!u.trust.alone(8u));
    u = CopyDraft();
    for (int i = 0; i < 12; ++i) {
        assert(u.propose(twice, 16, 99, got));
        u.observe(unsigned(got.size()));
        u.trust.saw_draft(5u, 4u);
        twice.insert(twice.end(), file.begin() + (twice.size() - file.size()), file.begin() + (twice.size() - file.size()) + got.size() + 1);
    }
    assert(u.trust.alone(8u));
    u.propose(text(300, 50000), 16, 99, got); /* another chat starts from nothing */
    for (int i = 0; i < 40; ++i) u.trust.saw_draft(5u, 4u);
    assert(!u.trust.alone(8u));
    // A later round that has to win 4 words is tried now and then too, and stays when it wins them.
    for (unsigned won : {0u, 5u}) {
        Rounds r;
        unsigned rounds = 0;
        for (int i = 0; i < 1000; ++i) {
            const bool next = r.dsp_round_gain > 4.0f;
            rounds += next;
            r.dsp_last_rounds = next ? 2u : 1u;
            r.dsp_observe_step(next ? 10u : 5u, next ? 5u + won : 5u, 20.0f, 46.5f);
        }
        printf("later rounds that win %u words: %u of 1000\n", won, rounds);
        assert(won ? rounds > 800u : rounds > 2u && rounds < 60u);
    }
    puts("PASS");
}
"""

# The engine must not keep a narrower limit anywhere on the way of a 16-row check.
src = (ROOT / "spark/spark_frontier_ds41.cuh").read_text()
verify = src[src.index("void save_verify_snapshot("):src.index("bool verify_and_commit(")]
assert "kDsparkMaxBlk" not in verify, "an 8-row limit is left in the check"
assert verify.count("kVerifyMaxRows") >= 6
step = src[src.index("const bool has_valid_hist ="):src.index("Clean 1-token AR fallback")]
for call in ("trust.alone(", "trust.tail()", "trust.saw_alone(", "trust.saw_tail(", "trust.saw_draft("):
    assert step.count(call) == 1, call + " is missing in the DeepSeek step"

start = src.index("    void dsp_observe_step(")
observe = src[start:src.index("\n    }\n", start) + 7]
CODE = CODE.replace("int main() {", """
struct Rounds {
    uint32_t tp_ws = 1u, dsp_block_size = 5u, dsp_last_rounds = 1u, dsp_last_k = 0u;
    bool dsp_has_conf = false;
    float dsp_q_ema[16]{}, dsp_last_confs[16]{}, dsp_conf_bias = 0.0f, dsp_round_gain = 3.0f, dsp_draft_ms_ema = 2.6f, dsp_ver_base_ms = 15.5f, dsp_ver_slope_ms = 2.2f;
""" + observe + "};\nint main() {").replace("#include <cassert>", "#include <cassert>\n#include <cmath>")

with TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    (tmp / "t.cpp").write_text(CODE)
    subprocess.run(["g++", "-std=c++17", "-O1", "-g", "-Wall", "-Wextra", "-Werror", "-fsanitize=address,undefined",
                    f"-I{ROOT / 'spark'}", str(tmp / "t.cpp"), "-o", str(tmp / "t")], check=True)
    run = subprocess.run([str(tmp / "t")], capture_output=True, text=True)
    print(run.stdout + run.stderr, end="")
    assert run.returncode == 0

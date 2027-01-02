"""CPU test: chats that repeat their own text copy it together, in one check, and never write another word.

be_engine_decode_multi_slot_greedy is the real text of spark_engine.cu; planner and copy drafts are the real headers.
The model is a stand-in that knows what each chat will write. Run: python3 tests/spark_seat_copies.py
"""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

SPARK = Path(__file__).resolve().parents[1] / "spark"
SRC = (SPARK / "spark_engine.cu").read_text()
a = SRC.index('extern "C" int32_t be_engine_decode_multi_slot_greedy(')
STEP = SRC[a:SRC.index("/* END seat-step */", a)]

CODE = r"""
#include "spark_copy_draft.h"
#include "spark_seat_plan.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#define NEED(x) do { if (!(x)) { printf("line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)
enum { BE_OK = 0, BE_ERR_INVALID_ARG = -1, BE_ERR_UNAVAILABLE = -2, BE_ERR_COMM_FAILED = -3, BE_ERR_DISPATCH_FAILED = -4 };
using namespace bloodengine::spark;
using Ids = std::vector<int32_t>;
struct be_engine;
struct Ds41Runtime {
    uint32_t copy_rows = 0, drafts = 0, passes = 0, widest = 0, live = 0;
    float dsp_ver_base_ms = 28.0f, dsp_ver_slope_ms = 4.5f, dsp_draft_ms_ema = 3.5f;
    std::vector<Ids> text = std::vector<Ids>(64); // the whole chat as the model would write it
    std::vector<SeatCopy> seat_copies;
    SeatCopy& seat_copy(uint32_t s) { if (seat_copies.size() <= s) seat_copies.resize(s + 1); return seat_copies[s]; }
    bool seats_can_batch() const { return true; }
    bool has_native_spec() const { return true; }
    bool use_seat(be_engine*, uint32_t s) { live = s; return true; }
    bool dspark_propose(be_engine*, int32_t, uint32_t pos, uint32_t k, Ids& out) { // right two times, then wrong
        ++drafts;
        for (uint32_t j = 0; j < k && pos + 1 + j < text[live].size(); ++j) out.push_back(j < 2 ? text[live][pos + 1 + j] : -5);
        return true;
    }
    bool check_seats(be_engine*, const SeatBatch& b, int32_t, const uint32_t* max_emit, SeatOut* o) {
        ++passes; widest = std::max(widest, b.rows);
        uint32_t row = 0;
        for (size_t i = 0; i < b.parts.size(); ++i) {
            const SeatPart& p = b.parts[i]; const Ids& t = text[p.seat];
            NEED(p.row0 == row && p.rows >= 1 && p.rows <= 8 && p.rows <= max_emit[i] && p.pos + p.rows < t.size());
            NEED(p.tokens[0] == t[p.pos]);
            if (copy_rows) seat_copy(p.seat).note(p.pos, p.tokens, p.rows); // as forward_seats does
            o[i].drafted = p.rows - 1;
            while (o[i].accepted < o[i].drafted && p.tokens[o[i].accepted + 1] == t[p.pos + o[i].accepted + 1]) ++o[i].accepted;
            for (uint32_t j = 0; j <= o[i].accepted; ++j) o[i].emitted[o[i].n_emit++] = t[p.pos + 1 + j];
            row += p.rows;
        }
        NEED(row == b.rows);
        return true;
    }
};
struct be_engine {
    static constexpr uint32_t kMaxSparkBatchSlots = 64;
    bool is_bert = false, roce_fault = false;
    uint32_t frontier_kind = 4, slot_recurrent_pos[64]{};
    Ds41Runtime* ds41_rt = nullptr;
    struct { uint32_t max_batch_size = 64, max_seq_len = 9000; } opts;
    struct { uint32_t vocab_size = 100000; } info;
    SeatStats seat_stats[64]{};
    Ids step_history;
};
using be_engine_t = be_engine;
struct be_spark_seat_step_t { uint32_t slot_idx, pos; int32_t cur_token; uint32_t max_emit; };
static bool check_roce_synced(be_engine*, const char*) { return true; }
static uint32_t be_engine_max_batch_slots(const be_engine* e) { return e->opts.max_batch_size; }
STEP

struct Sum { uint32_t passes, drafts, widest; };
// n chats: the first `repeats` rewrite their prompt with a few changes, the others write new text.
static Sum write(uint32_t n, uint32_t repeats, uint32_t copy_rows, unsigned seed, bool lost_start = false) {
    std::mt19937 rng(seed);
    Ds41Runtime rt; rt.copy_rows = copy_rows;
    be_engine e; e.ds41_rt = &rt;
    std::vector<uint32_t> pos(n), end(n);
    for (uint32_t c = 0; c < n; ++c) {
        Ids file(600); for (auto& x : file) x = int32_t(rng() % 90000);
        Ids reply = file;
        if (c < repeats) { reply[100 + c] = 90001; reply.insert(reply.begin() + 300, {90002, 90003}); reply.erase(reply.begin() + 450); }
        else for (auto& x : reply) x = int32_t(rng() % 90000);
        Ids& t = rt.text[c * 3]; t = file; t.insert(t.end(), reply.begin(), reply.end());
        pos[c] = 600; end[c] = uint32_t(t.size()); t.resize(t.size() + 20, 7);
        if (copy_rows) rt.seat_copy(c * 3).note(lost_start ? 5u : 0u, t.data(), 600); // as forward_rows does
    }
    for (;;) {
        std::vector<be_spark_seat_step_t> st; std::vector<uint32_t> who;
        for (uint32_t c = 0; c < n; ++c) if (pos[c] < end[c]) {
            st.push_back({c * 3, pos[c], rt.text[c * 3][pos[c]], 1 + uint32_t(rng() % 16 ? 7 : rng() % 7)}); who.push_back(c);
        }
        if (st.empty()) break;
        int32_t out[16 * 8]; uint32_t cnt[16], dr[16], ac[16];
        NEED(be_engine_decode_multi_slot_greedy(&e, st.data(), uint32_t(st.size()), 1, out, cnt, dr, ac) == BE_OK);
        for (size_t i = 0; i < st.size(); ++i) {
            NEED(cnt[i] >= 1 && cnt[i] <= st[i].max_emit && cnt[i] == ac[i] + 1 && ac[i] <= dr[i]);
            for (uint32_t k = 0; k < cnt[i]; ++k) NEED(out[i * 8 + k] == rt.text[st[i].slot_idx][st[i].pos + 1 + k]);
            pos[who[i]] += cnt[i];
        }
    }
    return {rt.passes, rt.drafts, rt.widest};
}

int main() {
    unsetenv("BE_DS41_SEAT_ROWS");
    for (uint32_t n : {2u, 4u, 8u}) {
        const Sum off = write(n, n, 0, 1), r8 = write(n, n, 8, 1), r16 = write(n, n, 16, 1);
        printf("%u chats rewriting: %u checks without copying, %u at 8 rows, %u at 16; drafter runs %u / %u / %u\n",
               n, off.passes, r8.passes, r16.passes, off.drafts, r8.drafts, r16.drafts);
        NEED(off.widest <= 8 && r8.widest <= 8 && r16.widest <= 16 && r16.widest > 8);
        NEED(r8.passes * 100 <= off.passes * 103 && r16.passes * 10 < off.passes * 7);
        NEED(r16.drafts * 5 <= off.drafts + 10);
    }
    // New text next to it: nothing to copy, so nothing changes, not even the width.
    const Sum a = write(3, 0, 0, 2), b = write(3, 0, 16, 2);
    NEED(a.passes == b.passes && a.drafts == b.drafts && b.widest <= 8);
    write(4, 2, 16, 3);
    // The start of the chat was never seen: no copying, right words.
    const Sum c = write(2, 2, 16, 4, true), d = write(2, 2, 0, 4);
    NEED(c.passes == d.passes);
    // A set row count wins over the copy width.
    setenv("BE_DS41_SEAT_ROWS", "8", 1);
    NEED(write(4, 4, 16, 5).widest <= 8);
    setenv("BE_DS41_SEAT_ROWS", "3", 1);
    NEED(write(5, 5, 16, 6).widest <= 3);

    // One place, used by another chat after the first, and a guess that failed in between.
    SeatCopy s; Ids t(200), g;
    for (int i = 0; i < 200; ++i) t[size_t(i)] = i % 50;
    s.note(0, t.data(), 120);
    NEED(s.propose(t[120], 120, 8, 7, g) && g.size() == 7 && g[0] == t[121]);
    Ids bad = {t[120], 999, 998};
    s.note(120, bad.data(), 3); s.observe(2, 0);
    NEED(s.propose(t[121], 121, 8, 7, g) && g[0] == t[122]);
    Ids other(60, 3);
    s.note(0, other.data(), 60);
    NEED(s.propose(3, 60, 8, 7, g) && g[0] == 3);
    NEED(!s.propose(3, 99, 8, 7, g) && !s.propose(3, 0, 8, 7, g));
    puts("PASS");
}
""".replace("STEP\n", STEP + "\n", 1)

with TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    (tmp / "t.cpp").write_text(CODE)
    subprocess.run(["g++", "-std=c++17", "-O1", "-g", "-Wall", "-Wextra", "-Werror", "-fsanitize=address,undefined",
                    f"-I{SPARK}", str(tmp / "t.cpp"), "-o", str(tmp / "t")], check=True)
    run = subprocess.run([str(tmp / "t")], capture_output=True, text=True)
    print(run.stdout + run.stderr, end="")
    assert run.returncode == 0

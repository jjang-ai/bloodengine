"""CPU test: above temperature 0, Hy4.1, Ling 3.3 and DeepSeek V4.1 write the same words with the drafter as without it.

The engine's own step and sampling code runs on a stand-in model whose scores follow from the last two words, with a
drafter that always guesses 5, 6. The seed fixes the words, so a guess may only change how many come per step."""
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from host_loader import build_loader, forward_source
from spark_frontier_lost_link import SETUP, STUBS, instrument_frontiers, make_model

MODEL = r"""
static std::vector<int32_t> g_words(512);
static uint32_t g_row0 = 0u;
// Scores of the word after position p: some noise, and 5, 6 and 7 ahead of the rest.
static void model_scores(uint32_t V, uint32_t p, float* out) {
    for (uint32_t v = 0u; v < V; ++v) {
        uint32_t h = (g_words[p] * 31u + (p ? g_words[p - 1u] : 0u)) * 1000003u + v * 7919u;
        h ^= h >> 13; h *= 2654435761u; h ^= h >> 16;
        out[v] = (h & 1023u) / 512.0f + (v >= 5u && v <= 7u ? 4.0f : 0.0f);
    }
}
#define model_rows(e, ids, M, pos, last) do { \
    for (uint32_t i = 0u; i < (M); ++i) g_words[(pos) + i] = (ids)[i]; \
    g_row0 = (pos); \
    if (last) model_scores((e)->info.vocab_size, (pos) + (M) - 1u, (e)->d_logits); } while (0)
"""

HEAD = r"""
#define run_lm_head_logits(e, x, W) do { \
    for (uint32_t i = 0u; i < (W); ++i) model_scores((e)->info.vocab_size, g_row0 + i, (e)->d_logits + size_t(i) * (e)->info.vocab_size); } while (0)
"""

CHECK = r"""
    const uint32_t fk = static_cast<uint32_t>(atoi(getenv("FK")));
    e->frontier_kind = fk;
    e->can_graph_decode = false;
    e->info.num_experts = 4u;
    if (fk == 2u) e->hy41_rt = new Hy41Runtime();
    else if (fk == 3u) e->ling33_rt = new Ling33Runtime();
    else e->ds41_rt = new Ds41Runtime();

    auto reply = [&](be_sampling_desc_v2_t s, uint32_t spec, uint32_t& drafted, uint32_t& kept) {
        int32_t prompt[6] = {1, 2, 3, 4, 2, 3};
        std::vector<int32_t> w(1);
        drafted = kept = 0u;
        assert(be_engine_reset_state(e) == BE_OK);
        assert(be_engine_prefill_sampled_slot(e, 0, prompt, 6, 0, spec, 0, prompt, 6, &s, &w[0], nullptr, nullptr) == BE_OK);
        while (w.size() < 60u) {
            int32_t out[16];
            uint32_t n = 0u, d = 0u, k = 0u;
            assert(be_engine_decode_sampled_slot(e, 0, w.back(), 5u + w.size(), spec, 16, &s, w.data(), w.size(),
                                                 out, &n, &d, &k) == BE_OK && n > 0u && n == k + 1u);
            w.insert(w.end(), out, out + n);
            drafted += d;
            kept += k;
        }
        w.resize(60u);
        return w;
    };

    uint32_t drafted = 0u, kept = 0u, d, k, other = 0u;
    for (uint32_t seed = 1u; seed <= 40u; ++seed) {
        be_sampling_desc_v2_t s{};
        s.temperature = seed % 2u ? 0.7f : 1.0f;
        s.top_p = seed % 4u < 2u ? 0.95f : 1.0f;
        s.top_k = seed % 3u ? 0u : 20u;
        s.repetition_penalty = 1.0f;
        s.rng_seed = seed;
        const auto plain = reply(s, 0u, d, k);
        assert(d == 0u);
        assert(reply(s, 1u, d, k) == plain);
        drafted += d;
        kept += k;
        s.rng_seed = seed + 100u;
        other += reply(s, 1u, d, k) != plain;

        // These look back at the reply or need scores: one word at a time, as before.
        s.rng_seed = seed;
        s.frequency_penalty = 0.5f;
        const auto penal = reply(s, 0u, d, k);
        assert(reply(s, 1u, d, k) == penal && d == 0u);
        s.frequency_penalty = 0.0f;
        s.want_logprobs = 1u;
        assert(reply(s, 1u, d, k) == plain && d == 0u);
    }
    assert(other == 40u);
    printf("%u %u\n", kept, drafted);
"""


def instrument(source):
    source = instrument_frontiers(source)
    source = source.replace("const int32_t*, const int32_t*, uint32_t M,", "const int32_t* ids, const int32_t*, uint32_t M,")
    source = source.replace("if (compute_logits && e->d_argmax) e->d_argmax[0] = 5;",
                            "model_rows(e, ids, M, start_pos, compute_logits);")
    # As the real drafter does: it reads the rows it hasn't seen before it guesses.
    guess = "    bool dspark_propose(be_engine* e, int32_t, uint32_t, uint32_t K, std::vector<int32_t>& out_draft) {"
    at = source.index(guess, source.index("struct Ds41Runtime {"))
    source = source[:at] + guess.replace("int32_t, uint32_t,", "int32_t, uint32_t pos,") + \
        "\n        dspark_sync_win_from_taps(e, pos);" + source[at + len(guess):]
    return source


with TemporaryDirectory() as directory:
    tmp = Path(directory)
    extra = forward_source().replace("#define run_lm_head_logits(...) ((void)0)", HEAD)
    extra = extra.replace("#define run_lm_head_argmax(...) ((void)0)",
                          "static void fl_test_lm_head(be_engine*, const float*, uint32_t) {}\n"
                          "#define run_lm_head_argmax fl_test_lm_head")
    setup = SETUP.replace("tp_world_size = 2", "tp_world_size = 1")
    build_loader(tmp, CHECK, extra=extra, setup=setup, stubs=STUBS + MODEL, instrument=instrument)
    make_model(tmp / "m")
    for fk, name, more in ((2, "Hy4.1", {}), (3, "Ling 3.3", {}), (4, "DeepSeek V4.1", {}),
                           (4, "DeepSeek V4.1, copying", {"COPY": "1"})):
        env = dict(os.environ, FK=str(fk), DROP_PHASE="0", **more)
        p = subprocess.run([tmp / "loader", tmp / "m"], env=env, capture_output=True, text=True)
        assert p.returncode == 0, (name, p.returncode, p.stderr[-800:])
        kept, drafted = map(int, p.stdout.split()[-2:])
        assert 0.1 * drafted < kept < 0.9 * drafted, (name, kept, drafted)
        print(f"{name}: same words with and without guesses, 40 seeds, {kept} of {drafted} guesses kept")

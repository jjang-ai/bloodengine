"""Exercise the Spark slot API with a CPU stand-in for a stateful model."""
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from host_loader import build_loader, dense, forward_source, shard


def stateful(source):
    # Keep model selection, the forward dispatcher and all slot entry points.
    # A frontier runtime owns its recurrence, including across prefill chunks.
    source = source.replace("template <class... A> bool load(A&&...) { return false; }", r"""
    template<class E, class... A> bool load(E* e, A&&...) {
        e->info.hidden_size = e->info.head_dim = e->inter_loc = 32;
        e->info.num_kv_heads = e->info.num_q_heads = e->kv_heads_loc = e->q_heads_loc = 1;
        e->info.vocab_size = 137;
        return true;
    }""")
    q = source.index("struct Qwen4Runtime {")
    end = source.index("};", q)
    runtime = source[q:end].replace("template <class... A> bool forward_rows(A&&...) { return false; }", r"""
    unsigned state = 0;
    template<class E> bool forward_rows(E* e, const int32_t* ids, const int32_t*, unsigned n,
                                       unsigned pos, const int32_t*, bool logits) {
        for (unsigned i = 0; i < n; ++i) state = (state * 3 + ids[i] + pos + i) % 137;
        if (logits) e->d_argmax[0] = state;
        return true;
    }""")
    runtime = runtime.replace("void reset_state(A&&...) {}", "void reset_state(A&&...) { state = 0; }")
    runtime = runtime.replace("bool has_native_spec() const { return false; }",
                              "bool has_native_spec() const { return true; }")
    runtime = runtime.replace("template <class... A> bool generate_mtp_spec(A&&...) { return false; }", r"""
    template<class E> bool generate_mtp_spec(E* e, int32_t tok, unsigned pos,
                                            int32_t* out, unsigned& n, bool& accepted,
                                            int32_t = -1, unsigned = 2u) {
        forward_rows(e, &tok, nullptr, 1, pos, nullptr, true);
        out[0] = e->d_argmax[0];
        n = 1;
        accepted = false;
        return true;
    }""")
    source = source[:q] + runtime + source[end:]

    # Hy4.1 and DeepSeek V4.1 with one chat memory, as in the real runtimes, and each one's own word on several slots.
    spark = Path(__file__).resolve().parents[1] / "spark"
    for struct, file in (("Hy41Runtime", "spark_frontier_hy41.cuh"), ("Ds41Runtime", "spark_frontier_ds41.cuh")):
        real = (spark / file).read_text(encoding="utf-8")
        slots = re.search(r"bool supports_multi_slot\(\) const noexcept \{.*?\}", real, re.S).group()
        slots = slots.replace("bloodengine::spark::ds41::kNumLayers", "40")
        h = source.index(f"struct {struct} {{")
        end = source.index("\n};", h)
        rt = source[h:end].replace("bool supports_multi_slot() const { return false; }", slots)
        rt = rt.replace("    bool loaded = false;", """    bool loaded = true, use_bf16_act = true, use_int4_mla_kv = false, strata_enabled = false;
    unsigned tp_ws = 1, num_layers = 40, state = 0;""")
        rt = rt.replace("template <class... A> bool forward_rows(A&&...) { return false; }", r"""
    template<class E> bool forward_rows(E* e, const int32_t* ids, const int32_t*, unsigned n,
                                       unsigned pos, const int32_t*, bool logits) {
        for (unsigned i = 0; i < n; ++i) state = (state * 3 + ids[i] + pos + i) % 137;
        if (logits) e->d_argmax[0] = state;
        return true;
    }""")
        rt = rt.replace("void reset_state(A&&...) {}", "void reset_state(A&&...) { state = 0; }")
        assert slots in rt and "state * 3" in rt and "state = 0; }" in rt and "loaded = true" in rt, struct
        if struct == "Ds41Runtime":
            # With SEATS set, every chat has its own memory and one pass steps several of them.
            for name, text in SEATS.items():
                line = next(x for x in rt.splitlines() if f" {name}(" in x)
                rt = rt.replace(line, text)
        source = source[:h] + rt + source[end:]
    return source


SEATS = {
    "seats_can_batch": "    unsigned states[8] = {}, live = 0;\n    bool seats_can_batch() const { return getenv(\"SEATS\"); }",
    "seat_bytes": "    uint64_t seat_bytes() const { return 1; }",
    "use_seat": r"""
    template<class E> bool use_seat(E*, unsigned s) {
        if (s >= 8) return false;
        states[live] = state; live = s; state = states[s];
        return true;
    }""",
    "check_seats": r"""
    template<class E, class B, class O> bool check_seats(E* e, const B& batch, int32_t, const uint32_t*, O* out) {
        for (size_t i = 0; i < batch.parts.size(); ++i) {
            const auto& p = batch.parts[i];
            if (p.rows != 1 || !use_seat(e, p.seat) || !forward_rows(e, p.tokens, nullptr, 1, p.pos, nullptr, true)) return false;
            out[i].emitted[0] = out[i].bonus = state;
            out[i].n_emit = 1;
        }
        return true;
    }""",
}


CHECK = r"""
    const unsigned slots = be_engine_max_batch_slots(e);
    // The limit is reported, the requested option stays as the caller set it.
    assert(e->opts.max_batch_size == opts.max_batch_size);
    printf("slots %u\n", slots);
    if (e->frontier_kind == 1 || e->frontier_kind == 2 || e->frontier_kind == 4) {
        using IDs = std::vector<int32_t>;
        IDs prompts[] = {IDs(17, 3), IDs(137, 5), IDs(317, 7), IDs(4097, 9)};
        IDs words[4];
        auto start = [&](unsigned b, unsigned user) {
            const IDs& p = prompts[user];
            int32_t first;
            double ms;
            uint64_t bytes;
            assert(be_engine_reset_slot_state(e, b) == BE_OK);
            assert(be_engine_prefill_sampled_slot(e, b, p.data(), p.size(), 0, 1, 0, p.data(), p.size(),
                                                  nullptr, &first, &ms, &bytes) == BE_OK);
            words[user].push_back(first);
        };
        auto step = [&](unsigned b, unsigned user) {
            auto& w = words[user];
            unsigned n, drafted, accepted;
            int32_t out[16];
            assert(be_engine_decode_sampled_slot(e, b, w.back(), prompts[user].size() + w.size() - 1,
                1, 8, nullptr, nullptr, 0, out, &n, &drafted, &accepted) == BE_OK && n == 1);
            w.push_back(out[0]);
        };

        // Run each prompt on its own fresh engine for the reference.
        if (opts.max_batch_size == 1) {
            unsigned u = atoi(argv[3]);
            start(0, u);
            while (words[u].size() < 64) step(0, u);
        } else {
            // Admit up to the advertised limit. Repeat with the second
            // user leaving early and a fourth taking the next free slot.
            const bool cancel = argc == 4;
            const unsigned users = cancel ? 4 : 3;
            assert(slots == 1 || slots == 3);
            const bool together = getenv("SEATS");
            unsigned active[3] = {}, next = 0;
            for (unsigned b = 0; b < slots; ++b) {
                active[b] = next++;
                start(b, active[b]);
            }
            if (slots == 1) {
                // A caller ignoring the limit must not reset or advance slot zero.
                int32_t id = 3, out[16];
                unsigned n = 1;
                assert(be_engine_reset_slot_state(e, 1) == BE_ERR_INVALID_ARG);
                assert(be_engine_prefill_sampled_slot(e, 1, &id, 1, 0, 1, 0, &id, 1,
                    nullptr, out, nullptr, nullptr) == BE_ERR_INVALID_ARG);
                assert(be_engine_decode_sampled_slot(e, 2, id, 1, 1, 8, nullptr, nullptr, 0,
                    out, &n, nullptr, nullptr) == BE_ERR_INVALID_ARG && n == 0);
                be_spark_batch_slot_req_t r{};
                r.slot_idx = 1; r.token_count = 1; r.tokens = &id;
                assert(be_engine_step_multi_slot_async(e, &r, 1, nullptr, out, nullptr) == BE_ERR_INVALID_ARG);
            }
            unsigned finished = 0;
            for (unsigned turn = 0; finished < users; ++turn) {
                // Every other turn one pass steps all chats, last one first.
                int32_t shared[16 * 8];
                uint32_t counts[16], row_of[3] = {}, n = 0;
                const bool pass = together && turn % 2;
                if (pass) {
                    be_spark_seat_step_t st[3];
                    for (unsigned b = slots; b-- > 0;) {
                        if (active[b] == users) continue;
                        const auto& w = words[active[b]];
                        row_of[b] = n;
                        st[n++] = {b, uint32_t(prompts[active[b]].size() + w.size() - 1), w.back(), 8};
                    }
                    assert(be_engine_decode_multi_slot_greedy(e, st, n, 1, shared, counts, nullptr, nullptr) == BE_OK);
                }
                for (unsigned i = 0; i < slots; ++i) {
                    const unsigned b = (i + turn) % slots, u = active[b];
                    if (u == users) continue;
                    if (pass) {
                        assert(counts[row_of[b]] == 1);
                        words[u].push_back(shared[row_of[b] * 8]);
                    } else {
                        step(b, u);
                    }
                    if (words[u].size() == (cancel && u == 1 ? 4u : 64u)) {
                        ++finished;
                        active[b] = next;
                        if (next < users) start(b, next++);
                    }
                }
            }
        }
        for (auto& row : words) {
            if (row.empty()) continue;
            for (int32_t t : row) printf("%d ", t);
            puts("");
        }
    }
"""


with TemporaryDirectory() as directory:
    tmp = Path(directory)
    build_loader(tmp, CHECK, extra=forward_source(), instrument=stateful, setup="""
    opts.max_batch_size = atoi(argv[2]);
    opts.max_seq_len = 8192;
    """)
    cfg, weights = dense()
    shard(tmp / "model.safetensors", weights)

    def run(model, batch, *args, seats=False):
        cfg["model_type"] = model
        (tmp / "config.json").write_text(json.dumps(cfg))
        r = subprocess.run([tmp / "loader", tmp, str(batch), *args], capture_output=True, text=True,
                           env={k: v for k, v in os.environ.items() if k != "SEATS"} | ({"SEATS": "1"} if seats else {}))
        assert r.returncode == 0, (model, r.returncode, r.stderr)
        return r.stdout.splitlines(), r.stderr

    for chats in ("qwen4_moe", "hy_v4_flash", "deepseek_v41"):
        solo = []
        for u in range(4):
            lines, log = run(chats, 1, str(u))
            assert lines[0] == "slots 1" and "active decode slot" not in log
            solo.append(lines[1].split())
            assert len(solo[-1]) == 64

        kinds = (False, True) if chats == "deepseek_v41" else (False,)
        for args, seats in ((a, s) for a in ((), ("cancel",)) for s in kinds):
            group, warning = run(chats, 3, *args, seats=seats)
            assert len(group) == (5 if args else 4)
            for u, row in enumerate(group[1:]):
                want, got = solo[u][:4 if args and u == 1 else 64], row.split()
                assert len(want) == len(got)
                for j, pair in enumerate(zip(want, got)):
                    assert pair[0] == pair[1], (u + 1, j + 1, pair)
            if seats:
                assert group[0] == "slots 3" and "at once instead of" not in warning
            else:
                assert group[0] == "slots 1" and ("1 chat(s) at once instead of 3" if chats == "deepseek_v41" else "active decode slot") in warning

    for model in ("bailing_moe_v3", "glm_loop", "kimi_k31", "mistral5"):
        assert run(model, 3)[0] == ["slots 1"], model
    for model in ("llama", "muse_glimmer"):
        assert run(model, 3)[0] == ["slots 3"], model

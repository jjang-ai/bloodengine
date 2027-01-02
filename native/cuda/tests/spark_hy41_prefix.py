"""Check Spark file and pool restarts where Hy4.1 first selects sparse history."""
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from host_loader import build_loader, dense, forward_source, shard


RUNTIME = r"""
    unsigned kv_mode = 0;
    unsigned last_fwd_start_pos = 0, last_fwd_M = 0, last_h_pos = 0, last_seq_len = 0;
    std::vector<int32_t> eng_tok_history;
    struct { uint32_t last_topk_rows[5] = {}; void clear_topk_state() {} struct { void reset() {} void sync(...) {} } sam; } dfly;
    struct {
        unsigned kv_ring_cap = 0, kv_row_cap = 0, max_groups = 0;
        void *d_ckv_cache = nullptr, *d_kpe_cache = nullptr;
        float *d_ckv_scale = nullptr, *d_kpe_scale = nullptr;
        float *d_k_tok_cache = nullptr, *d_k_grp_cache = nullptr;
    } layers[1];
    std::vector<float> keys, groups;
    unsigned first_pos = UINT32_MAX;
    void rollback_if_needed(...) { abort(); }  // No speculative lookahead in this test.

    template<class E, class T, class... A>
    bool load(E* e, T& store, A&&...) {
        std::vector<uint8_t> weight;
        if (!store.read_tensor_host("model.norm.weight", weight)) return false;
        e->info.hidden_size = e->info.head_dim = e->inter_loc = 32;
        e->info.num_kv_heads = e->info.num_q_heads = e->kv_heads_loc = e->q_heads_loc = 1;
        e->info.vocab_size = 137;
        using namespace bloodengine::spark::hy41;
        layers[0].max_groups = (e->opts.max_seq_len + 3) / 4 + 1;
        keys.resize(e->opts.max_seq_len * kIdxHeadDim);
        groups.resize(layers[0].max_groups * kIdxHeadDim);
        layers[0].d_k_tok_cache = keys.data();
        layers[0].d_k_grp_cache = groups.data();
        return true;
    }
    template<class E> bool forward_rows(E* e, const int32_t* ids, const int32_t*, unsigned n,
                                       unsigned pos, const int32_t*, bool logits) {
        using namespace bloodengine::spark::hy41;
        if (first_pos == UINT32_MAX) first_pos = pos;
        assert(pos == last_seq_len && eng_tok_history.size() == pos);
        eng_tok_history.insert(eng_tok_history.end(), ids, ids + n);
        last_seq_len = pos + n;
        for (unsigned i = 0; i < n; ++i) {
            // Keep one nonzero channel. Only complete groups enter the index.
            unsigned p = pos + i, g = p / 4;
            keys[p * kIdxHeadDim] = ids[i] + 1;
            if (p % 4 == 3) {
                float sum = 0;
                for (unsigned j = 0; j < 4; ++j) sum += keys[(p-j) * kIdxHeadDim];
                groups[g * kIdxHeadDim] = sum;
            }
            if (logits && i + 1 == n) {
                // Score the historical groups. The strongest one is late in the prompt.
                unsigned best = 0;
                if (p >= kIdxTopK) {
                    for (unsigned j = 1; j < g; ++j)
                        if (groups[j*kIdxHeadDim] > groups[best*kIdxHeadDim]) best = j;
                }
                e->d_argmax[0] = int(keys[4 * best * kIdxHeadDim]);
            }
        }
        return true;
    }
"""


def enable_index(source):
    header = (Path(__file__).resolve().parents[1] / "spark/spark_hy41.cuh").read_text()
    names = "kKvModeFp8G32|kKvLoraRank|kQkRopeDim|kIdxHeadDim|kIdxCompress|kIdxTopK"
    constants = re.findall(r"inline constexpr uint32_t (?:" + names + r")\s*=[^;]+;", header)
    source = source.replace("struct Hy41Runtime {",
                            "namespace bloodengine::spark::hy41 {\n" + "\n".join(constants) +
                            "\n}\nstruct Hy41Runtime {")
    start = source.index("template <class... A> bool load", source.index("struct Hy41Runtime {"))
    source = source[:start] + RUNTIME + source[source.index("template <class... A> void reset_state", start):]
    source = source.replace("#if defined(__CUDACC__)\n    bool cacheable", "#if 1\n    bool cacheable")
    for fn in ("static size_t spark_state_tail_bytes(", "static bool spark_copy_state_tail("):
        guard = source.index("#if defined(__CUDACC__)", source.index(fn))
        start = source.index("if (e->frontier_kind == 1u", guard)
        hy = source.index("if (e->frontier_kind == 2u", start)
        other = source.index("} else if (e->frontier_kind == 3u", hy)
        end = source.rindex("}", other, source.index("#else", other))
        source = source[:guard] + "#if 1" + source[source.index("\n", guard):start] + source[hy:other] + source[end:]
    return source


CHECK = r"""
    std::vector<int32_t> ids(atoi(argv[2]), 3);
    std::fill_n(ids.begin() + 2044, 4, 99);
    int32_t words[8];
    unsigned n = 0;
    be_gen_stats_t st{};
    assert(be_engine_generate(e, ids.data(), ids.size(), 8, -1, 0, getenv("FILE"),
                              words, &n, &st) == BE_OK && n == 8);
    assert(e->hy41_rt->first_pos == st.prefix_hit_tokens);
    printf("%u", st.prefix_hit_tokens);
    for (auto token : words) printf(" %d", token);
    puts("");
"""

with TemporaryDirectory() as directory:
    tmp = Path(directory)
    build_loader(tmp, CHECK, extra=forward_source(), instrument=enable_index, setup="""
    opts.max_seq_len = 4608;
    opts.use_cuda_graph = 0;
    opts.ssd_cache_dir = getenv("POOL");
    """)
    cfg, weights = dense()
    cfg["model_type"] = "hy_v4_flash"
    (tmp / "config.json").write_text(json.dumps(cfg))
    shard(tmp / "model.safetensors", weights)

    def run(length, **env):
        p = subprocess.run([tmp / "loader", tmp, str(length)], env=dict(os.environ, **env),
                           capture_output=True, text=True)
        assert p.returncode == 0, p.stderr
        return list(map(int, p.stdout.split()))

    for saved in (2048, 2047, 2049, 2561, 4097):
        for key in ("FILE", "POOL"):
            cache = {key: tmp / f"{key}{saved}"}
            cold = run(saved + 1, **cache)
            assert cold[0] == 0
            hot = run(saved + 1, **cache)
            assert hot == [saved, *cold[1:]], (saved, key, cold, hot)
            # A group straddling the boundary must still use its earlier raw keys.
            assert run(saved + 9, **cache) == [saved, *run(saved + 9)[1:]]

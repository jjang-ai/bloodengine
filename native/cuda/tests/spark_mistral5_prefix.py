"""Restart a tiny Mistral 5 linear-attention model from file and folder prefixes."""
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from host_loader import build_loader, dense, forward_source, shard


RUNTIME = r"""
    bool loaded = true, has_last_h = false, use_bf16_kv = false;
    unsigned head_dim = 32, n_kv_heads = 1, dsa_head_dim = 128;
    struct {
        unsigned kind = 1, lin_conv_k = 4, lin_num_householder = 1;
        unsigned lin_hk_loc = 1, lin_dk = 16, lin_hv_loc = 2, lin_dv = 8;
        float *d_q_conv_st, *d_k_conv_st, *d_v_conv_st, *d_ssm_st;
        void *d_k_bf16, *d_v_bf16, *d_k_fp8, *d_v_fp8, *d_k_sc, *d_v_sc, *d_idx_k_fp8, *d_idx_k_sc;
    } nodes[2]{};
    std::vector<float> q, k, v, s;
    unsigned first_pos = UINT32_MAX;

    template<class E, class T, class C, class... A>
    bool load(E* e, T& store, C cfg, A&&...) {
        std::vector<uint8_t> weight;
        if (!store.read_tensor_host("model.norm.weight", weight)) return false;
        e->info.hidden_size = e->info.head_dim = e->inter_loc = 32;
        e->info.num_kv_heads = e->info.num_q_heads = e->kv_heads_loc = e->q_heads_loc = 1;
        e->info.vocab_size = 137;
        auto& nd = nodes[0];
        if constexpr (std::is_pointer_v<C>) {
            nd.lin_num_householder = cfg->get("gdp")->get_i64("num_householder", 1);
        }
        const unsigned km1 = nd.lin_conv_k - 1;
        q.resize(nd.lin_hk_loc * nd.lin_dk * km1);
        k.resize(q.size() * nd.lin_num_householder);
        v.resize(nd.lin_hv_loc * nd.lin_num_householder * nd.lin_dv * km1);
        s.resize(nd.lin_hv_loc * nd.lin_dk * nd.lin_dv);
        nd.d_q_conv_st = q.data();
        nd.d_k_conv_st = k.data();
        nd.d_v_conv_st = v.data();
        nd.d_ssm_st = s.data();
        return true;
    }
    template<class E> bool forward_rows(E* e, const int32_t* ids, const int32_t*, unsigned n,
                                       unsigned pos, const int32_t*, bool logits) {
        if (first_pos == UINT32_MAX) first_pos = pos;
        // Shift each channel's three input samples and consume the final
        // channel of each projection in the next recurrent update.
        auto shift = [](std::vector<float>& buf, int x) {
            const int last = int(buf.back());
            for (size_t j = 0; j < buf.size(); j += 3) {
                buf[j] = buf[j+1];
                buf[j+1] = buf[j+2];
                buf[j+2] = (x + j) % 97 + 1;
            }
            return last;
        };
        for (unsigned i = 0; i < n; ++i) {
            const int a = shift(q, ids[i]), b = shift(k, ids[i]+3), c = shift(v, ids[i]+7);
            s.back() = (3 * int(s.back()) + a + 2*b + 5*c + ids[i]) % 137;
        }
        if (logits) e->d_argmax[0] = int(s.back());
        return true;
    }
    // Two guesses per step, right unless MISS is set. As in the runtime, an accepted end word has been read too.
    template<class E> bool generate_mtp_spec(E* e, int tok, unsigned pos, unsigned max_emit, int eos, int32_t* out,
                                             unsigned& n, unsigned& drafted, unsigned& accepted) {
        drafted = std::min(2u, max_emit - 1);
        for (unsigned j = 0; j <= drafted; ++j) {
            forward_rows(e, &tok, nullptr, 1, pos + j, nullptr, true);
            out[n++] = tok = e->d_argmax[0];
            if (j == drafted || getenv("MISS")) break;
            ++accepted;
            if (tok == eos) { forward_rows(e, &tok, nullptr, 1, pos + j + 1, nullptr, false); break; }
        }
        return true;
    }
"""


def enable_mistral(source):
    source = source.replace("struct Mistral5Runtime {", """
namespace bloodengine::spark::mistral5_rt {
enum { M5_NODE_LINEAR_ATTN = 1, M5_NODE_SPARSE_ATTN = 2 };
}
struct Mistral5Runtime {""")
    start = source.index("bool loaded = false;", source.index("struct Mistral5Runtime {"))
    source = source[:start] + RUNTIME + source[source.index("template <class... A> void reset_state", start):]
    tail = source.index("template <class... A> void reset_state", start)
    source = source[:tail] + source[tail:].replace("has_native_spec() const { return false; }", "has_native_spec() const { return true; }", 1).replace(
        "    template <class... A> bool generate_mtp_spec(A&&...) { return false; }\n", "", 1).replace(
        "void reset_state(A&&...) {}", "void reset_state(A&&...) { for (auto* x : {&q, &k, &v, &s}) std::fill(x->begin(), x->end(), 0.f); }", 1)
    source = source.replace("#if defined(__CUDACC__)\n    bool cacheable", "#if 1\n    bool cacheable")
    for fn in ("static size_t spark_state_tail_bytes(", "static bool spark_copy_state_tail("):
        guard = source.index("#if defined(__CUDACC__)", source.index(fn))
        start = source.index("if (e->frontier_kind == 1u", guard)
        m5 = source.index("if (e->frontier_kind == 7u", start)
        other = source.index("} else if (e->frontier_kind == 8u", m5)
        end = source.rindex("}", other, source.index("#else", other))
        source = source[:guard] + "#if 1" + source[source.index("\n", guard):start] + source[m5:other] + source[end:]
    return source


CHECK = r"""
    std::vector<int32_t> ids(atoi(argv[2]));
    for (unsigned i = 0; i < ids.size(); ++i) ids[i] = (i*7+5) % 137;
    int32_t words[8];
    unsigned n = 0;
    be_gen_stats_t st{};
    if (getenv("RETRY")) {
        // Keep one sparse layer beside the linear layer. A retry must restore
        // its prompt rows, then only the opening row, plus both recurrent states.
        auto* rt = e->mistral5_rt;
        auto& sparse = rt->nodes[1];
        sparse.kind = bloodengine::spark::mistral5_rt::M5_NODE_SPARSE_ATTN;
        const unsigned len = ids.size();
        std::vector<uint8_t> k((len+2)*32, 7), index((len+2)*128, 11);
        std::vector<float> scale(len+2, 5.f);
        sparse.d_k_fp8 = k.data();
        sparse.d_idx_k_fp8 = index.data();
        sparse.d_idx_k_sc = scale.data();
        int first, second, expected, actual;
        assert(be_engine_prefill_greedy(e, ids.data(), len, 0, 0, &first, nullptr) == BE_OK);
        const size_t main = be_engine_retry_bytes(e, len, false);
        const size_t delta = be_engine_retry_bytes(e, len+1, true);
        assert(main && delta && delta == be_engine_retry_bytes(e, 1, false));
        auto* buf = be_engine_retry_storage(e, main + delta);
        assert(buf && be_engine_copy_retry(e, len, false, buf, main, false) == BE_OK);
        const auto prompt = std::make_tuple(rt->q, rt->k, rt->v, rt->s);
        assert(be_engine_prefill_greedy(e, &first, 1, len, 0, &second, nullptr) == BE_OK);
        k[32*len] = 19;
        index[128*len] = 23;
        scale[len] = 29.f;
        const auto opening = std::make_tuple(rt->q, rt->k, rt->v, rt->s);
        assert(be_engine_copy_retry(e, len+1, true, buf+main, delta, false) == BE_OK);
        assert(be_engine_prefill_greedy(e, &second, 1, len+1, 0, &expected, nullptr) == BE_OK);
        assert(be_engine_reset_state(e) == BE_OK);
        std::fill(k.begin(), k.end(), 0);
        std::fill(index.begin(), index.end(), 0);
        std::fill(scale.begin(), scale.end(), 0.f);
        assert(be_engine_copy_retry(e, len, false, buf, main-1, true) == BE_ERR_INVALID_ARG);
        assert(be_engine_copy_retry(e, len, false, buf, main, true) == BE_OK);
        assert(e->slot_recurrent_pos[0] == len && std::tie(rt->q, rt->k, rt->v, rt->s) == prompt);
        assert(k[32*len-1] == 7 && k[32*len] == 0 && scale[len-1] == 5.f && scale[len] == 0.f);
        assert(be_engine_copy_retry(e, len+1, true, buf+main, delta, true) == BE_OK);
        assert(e->slot_recurrent_pos[0] == len+1 && std::tie(rt->q, rt->k, rt->v, rt->s) == opening);
        assert(k[32*len-1] == 7 && k[32*len] == 19 && k[32*len+32] == 0);
        assert(index[128*len-1] == 11 && index[128*len] == 23 && index[128*len+128] == 0);
        assert(scale[len-1] == 5.f && scale[len] == 29.f && scale[len+1] == 0.f);
        assert(be_engine_prefill_greedy(e, &second, 1, len+1, 0, &actual, nullptr) == BE_OK);
        assert(actual == expected);
        return 0;
    }
    if (argc > 3) {
        // A reply that ends with word `end`, saved, then loaded and read on.
        const int end = atoi(argv[3]);
        assert(be_engine_generate(e, ids.data(), ids.size(), 8, end, 1, nullptr, words, &n, &st) == BE_OK);
        assert(words[n-1] == end);
        ids.insert(ids.end(), words, words + n);
        const unsigned saved = ids.size() - 1;
        const bool kept = be_engine_save_kv_ssd(e, getenv("FILE"), saved, nullptr) == BE_OK;
        int32_t cold, hot = -1;
        assert(be_engine_reset_state(e) == BE_OK);
        assert(be_engine_prefill_greedy(e, ids.data(), ids.size(), 0, 0, &cold, nullptr) == BE_OK);
        if (kept) {
            assert(be_engine_reset_state(e) == BE_OK);
            assert(be_engine_load_kv_ssd(e, getenv("FILE"), &n, nullptr) == BE_OK && n == saved);
            assert(be_engine_prefill_greedy(e, ids.data() + saved, 1, saved, 0, &hot, nullptr) == BE_OK);
        }
        printf("%d %d %d\n", kept, cold, hot);
        return 0;
    }
    assert(be_engine_generate(e, ids.data(), ids.size(), 8, -1, 0, getenv("FILE"),
                              words, &n, &st) == BE_OK && n == 8);
    assert(e->mistral5_rt->first_pos == st.prefix_hit_tokens);
    printf("%u", st.prefix_hit_tokens);
    for (auto token : words) printf(" %d", token);
    puts("");
"""

with TemporaryDirectory() as directory:
    tmp = Path(directory)
    build_loader(tmp, CHECK, extra=forward_source(), instrument=enable_mistral, setup="""
    opts.max_seq_len = 4608;
    opts.tp_world_size = 1;
    opts.max_batch_size = 1;
    opts.use_cuda_graph = 0;
    opts.ssd_cache_dir = getenv("POOL");
    """)
    cfg, weights = dense()
    cfg["model_type"] = "nemochonk"
    shard(tmp / "model.safetensors", weights)

    def run(length, **env):
        p = subprocess.run([tmp / "loader", tmp, str(length)],
                           env=dict(os.environ, **env),
                           capture_output=True, text=True)
        assert p.returncode == 0, p.stderr
        return list(map(int, p.stdout.split()))

    for count in (1, 3):
        cfg["gdp"] = {"num_householder": count}
        (tmp / "config.json").write_text(json.dumps(cfg))
        for length in (137, 317, 1025, 4097):
            run(length, RETRY="1", POOL=tmp / f"retry-{count}-{length}")
        for saved in (39, 3, 4, 5, 137, 317, 1025, 2047, 2048, 2049, 4097):
            for key in ("FILE", "POOL"):
                cache = {key: tmp / f"{key}{count}-{saved}"}
                cold = run(saved + 1, **cache)
                assert cold[0] == 0
                hot = run(saved + 1, **cache)
                assert hot == [saved, *cold[1:]], (count, saved, key, cold, hot)

    # A guessed end word has been read already: such a reply isn't saved one word short.
    words = run(40)[1:]
    for at, end in enumerate(words[1:5], 1):
        if end in words[:at]:
            continue
        for miss in (False, True):
            env = {"FILE": tmp / f"end{at}{miss}", **({"MISS": "1"} if miss else {})}
            p = subprocess.run([tmp / "loader", tmp, "40", str(end)], env=dict(os.environ, **env),
                               capture_output=True, text=True)
            assert p.returncode == 0, p.stderr
            kept, cold, hot = map(int, p.stdout.split())
            # Every step emits three words: a guess, a guess and the model's own.
            assert kept == (miss or at % 3 == 0), (at, miss)
            assert not kept or cold == hot, (at, miss, cold, hot)

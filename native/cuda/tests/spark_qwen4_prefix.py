"""Run the Spark file and folder prefix paths with a small stateful Qwen4 stand-in."""
import json
import os
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

from host_loader import build_loader, dense, forward_source, shard


RUNTIME = r"""
    bool loaded = true;
    unsigned idx_block_size = 4, idx_hd = 1, Hkv_loc = 1, Hd = 32, hc_flat = 1;
    unsigned gdn_conv_dim = 1, gdn_conv_k = 2, gdn_hv = 1, gdn_dk = 1, gdn_dv = 1;
    unsigned first_pos, last_h4_pos = 0;
    bool has_prev_h4 = false;
    float state = 0, last = 0, *d_last_h4 = &last;
    struct { unsigned kv_len; bool engaged; } mtp{};
    struct {
        bool active = false;
        unsigned hist, conv_k, ngram_size;
        float* d_conv_st = nullptr;
        void sync_hist_from_gpu(...) {}
        void sync_hist_to_gpu(...) {}
    } ple{};
    struct Layer {
        bool is_qsa = false;
        bool has_indexer = false;
        unsigned idx_pooled_done = 0;
        unsigned idx_raw_valid_from = 0;
        float *d_gdn_ssm_st = nullptr, *d_gdn_conv_st = nullptr;
        float *d_idx_k_cache_f32 = nullptr, *d_idx_k_pool = nullptr;
        void *d_k_cache = nullptr, *d_v_cache = nullptr, *d_k_scale = nullptr, *d_v_scale = nullptr;
    } layers[2];
    std::vector<float> keys, pool;

    template<class E, class T, class C, class... A>
    bool load(E* e, T& store, C cfg, A&&...) {
        std::vector<uint8_t> weight;
        if (!store.read_tensor_host("model.norm.weight", weight)) return false;
        if constexpr (std::is_pointer_v<C>) {
            constexpr unsigned kQwen4IdxBlockSize = 4;
            const auto* c = cfg;
            // READ_INDEX_WIDTH
            if (!c->get_i64("indexer_block_size", 4)) assert(idx_block_size == kQwen4IdxBlockSize);
        }
        e->info.hidden_size = e->info.head_dim = e->inter_loc = 32;
        e->info.num_kv_heads = e->info.num_q_heads = e->kv_heads_loc = e->q_heads_loc = 1;
        e->info.vocab_size = 137;
        keys.resize(e->opts.max_seq_len);
        pool.resize(keys.size() / idx_block_size);
        layers[0].d_gdn_ssm_st = &state;
        layers[1].is_qsa = true;
        layers[1].has_indexer = true;
        layers[1].d_idx_k_cache_f32 = keys.data();
        layers[1].d_idx_k_pool = pool.data();
        return true;
    }
    template<class... A> void reset_state(A&&...) {
        first_pos = UINT32_MAX;
        layers[1].idx_pooled_done = 0;
        layers[1].idx_raw_valid_from = 0;
        state = last = 0;
        std::fill(keys.begin(), keys.end(), 0);
        std::fill(pool.begin(), pool.end(), 0);
    }
    // READ_REWIND_GUARD
    template<class E> bool forward_rows(E* e, const int32_t* ids, const int32_t*, unsigned n,
                                       unsigned pos, const int32_t*, bool logits) {
        if (idx_rewind_blocked(pos)) return false;
        if (first_pos == UINT32_MAX) first_pos = pos;
        auto& done = layers[1].idx_pooled_done;
        done = std::min(done, pos / idx_block_size);
        for (unsigned i = 0; i < n; ++i) {
            const unsigned p = pos + i;
            keys[p] = ids[i] + 1;
            // Only completed blocks are pooled. Completing a split block
            // needs the raw keys from the saved part as well.
            if ((p + 1) % idx_block_size == 0) {
                float sum = 0;
                for (unsigned j = 0; j < idx_block_size; ++j) sum += keys[p - j];
                pool.at(done++) = sum;
            }
            state = (3 * int(state) + ids[i] + int(last)) % 137;
            last = (int(state) + (done ? int(pool[done - 1]) : 0)) % 137;
        }
        if (pos == 0u) clear_idx_raw_valid_from();
        if (logits) e->d_argmax[0] = int(last);
        return true;
    }
"""


def enable_qwen4(source):
    # host_loader normally strips all native state tails. Keep the production
    # size and copy branches for Qwen4 and the production cache identity.
    start = source.index("template <class... A> bool load", source.index("struct Qwen4Runtime {"))
    # Exercise the loader's width handling before the first allocation divides by it.
    native = (Path(__file__).resolve().parents[1] / "spark/spark_frontier_qwen4.cuh").read_text()
    read_width = native[native.index('idx_block_size = static_cast<uint32_t>(c->get_i64("indexer_block_size"'):
                        native.index("const uint32_t idx_budget =")].strip()
    rewind_guard = native[native.index("bool idx_rewind_blocked("):
                          native.index("bool forward_rows(")].strip()
    runtime = RUNTIME.replace("// READ_INDEX_WIDTH", read_width).replace("// READ_REWIND_GUARD", rewind_guard)
    source = source[:start] + runtime + source[source.index("    void free_gpu()", start):]
    source = source.replace("#if defined(__CUDACC__)\n    bool cacheable", "#if 1\n    bool cacheable")
    for func in ("static size_t spark_state_tail_bytes(", "static bool spark_copy_state_tail("):
        guard = source.index("#if defined(__CUDACC__)", source.index(func))
        other = source.index("} else if (e->frontier_kind == 2u", guard)
        end = source.rindex("}", other, source.index("#else", other))
        source = source[:guard] + "#if 1" + source[source.index("\n", guard):other] + source[end:]
    # Allow overriding the layout version to simulate older layout-3/4 files.
    # For short prompts (`saved < idx_block_size`), layout 4 and layout 5 have
    # identical byte sizes, so size checks alone would not catch them.
    source = source.replace("const uint64_t identity[] =", "uint64_t identity[] =")
    key = "uint64_t model = be_ssd_fnv1a_64(identity,"
    return source.replace(key, 'if (const char* ot = getenv("OLD_TAG")) identity[0] = strtoull(ot, nullptr, 10);\n    ' + key)


CHECK = r"""
    std::vector<int32_t> ids(atoi(argv[2]));
    for (unsigned i = 0; i < ids.size(); ++i) ids[i] = (i * 7 + 5) % 137;
    int32_t out[16];
    unsigned n = 0;
    be_gen_stats_t stats{};
    assert(e->prefix_model && e->qwen4_rt);
    if (getenv("DIRECT")) {
        const int result = be_engine_load_kv_ssd(e, getenv("FILE"), &n, nullptr);
        printf("%d %u\n", result, n);
        be_engine_free(e);
        return 0;
    }
    if (getenv("REWIND_CHECK")) {
        const int lrc = be_engine_load_kv_ssd(e, getenv("FILE"), &n, nullptr);
        assert(lrc == BE_OK && n > 2u);
        std::vector<float> logits(e->info.vocab_size, 0.0f);
        const unsigned w = e->qwen4_rt->idx_block_size;
        const unsigned tail_start = (n / w) * w;
        assert(tail_start >= 2u);
        const unsigned before_done = e->qwen4_rt->layers[1].idx_pooled_done;
        const int bad_rc = be_engine_forward_logits(e, ids.data() + (tail_start - 2u), 2u, tail_start - 2u, logits.data());
        assert(bad_rc != BE_OK && e->qwen4_rt->layers[1].idx_pooled_done == before_done);
        /* Unaligned valid floor inside a block must block rewinds into that partial block too */
        assert(w >= 2u && tail_start + 1u < ids.size());
        {
            const unsigned saved_valid_from = e->qwen4_rt->layers[1].idx_raw_valid_from;
            e->qwen4_rt->layers[1].idx_raw_valid_from = tail_start + 1u;
            const int unaligned_rc = be_engine_forward_logits(
                e, ids.data() + (tail_start + 1u), 1u, tail_start + 1u, logits.data());
            assert(unaligned_rc != BE_OK && e->qwen4_rt->layers[1].idx_pooled_done == before_done);
            e->qwen4_rt->layers[1].idx_raw_valid_from = saved_valid_from;
        }
        const int ok_cont = be_engine_forward_logits(e, ids.data() + n, 1u, n, logits.data());
        assert(ok_cont == BE_OK);
        const int ok_zero = be_engine_forward_logits(e, ids.data(), 2u, 0u, logits.data());
        assert(ok_zero == BE_OK && e->qwen4_rt->layers[1].idx_raw_valid_from == 0u);
        printf("1 %u\n", n);
        be_engine_free(e);
        return 0;
    }
    if (getenv("BAD_POOLED_SAVE")) {
        assert(be_engine_generate(e, ids.data(), ids.size(), 1, -1, 0, nullptr, out, &n, &stats) == BE_OK);
        e->slot_recurrent_pos[0] = ids.size() - 1u;
        e->qwen4_rt->layers[1].idx_pooled_done ^= 1u;
        const int src = be_engine_save_kv_ssd(e, getenv("FILE"), ids.size() - 1u, nullptr);
        printf("%d\n", src);
        be_engine_free(e);
        return 0;
    }
    if (getenv("SAME_PROCESS")) {
        assert(be_engine_generate(e, ids.data(), 1251, 16, -1, 0, getenv("FILE"),
                                  out, &n, &stats) == BE_OK && !stats.prefix_hit_tokens);
    }
    const unsigned req_gen = (ids.size() + 15u <= e->opts.max_seq_len) ? 16u : 1u;
    assert(be_engine_generate(e, ids.data(), ids.size(), req_gen, -1, 0, getenv("FILE"),
                              out, &n, &stats) == BE_OK && n == req_gen);
    assert(e->qwen4_rt->first_pos == stats.prefix_hit_tokens);
    printf("%u", stats.prefix_hit_tokens);
    for (unsigned i = 0; i < n; ++i) printf(" %d", out[i]);
    puts("");
"""


with TemporaryDirectory() as directory:
    tmp = Path(directory)
    build_loader(tmp, CHECK, extra=forward_source(), instrument=enable_qwen4, setup="""
    opts.max_seq_len = 8172;
    opts.use_cuda_graph = 0;
    opts.ssd_cache_dir = getenv("POOL");
    """)
    cfg, weights = dense(2)
    cfg["model_type"] = "qwen4_moe"
    shard(tmp / "model.safetensors", weights)

    def run(n, model=tmp, **paths):
        p = subprocess.run([tmp / "loader", model, str(n)], env=dict(os.environ, **paths),
                           text=True, capture_output=True)
        assert p.returncode == 0, (n, p.stderr)
        return list(map(int, p.stdout.split()))

    for configured in (4, 7, 0):
        width = configured or 4
        config = tmp / "config.json"
        config.write_text(json.dumps(dict(cfg, indexer_block_size=configured)))
        path = tmp / "chat"
        # max_seq_len = 8172 crosses a real 4 KiB page boundary for width = 4:
        # at seq = 8172 payload is 8192 B (aligns to 8192), while at saved = 8171
        # payload is 8200 B (aligns to 12288), requiring the upper-bound headroom.
        for saved in (39, width - 1, width, width + 1, 63, 64, 65, 137, 317, 1025, 1250,
                      2047, 2048, 2049, 4097, 8172 - (8172 % width) - 1, 8171):
            path.unlink(missing_ok=True)
            n = saved + 1
            assert run(n, FILE=path)[0] == 0 and path.exists()
            # Verify payload_bytes includes only (saved % width) raw indexer rows + (saved // width) pooled blocks.
            pay_bytes = struct.unpack_from("<Q", path.read_bytes(), 16)[0]
            # Toy runtime: 1 GDN f32 (4B) + (saved%width) raw idx f32 + idx_pooled_done u32 (4B)
            # + (saved//width) pooled idx f32 + last_h4_pos/has_prev_h4 (8B) + last_h4 f32 (4B).
            want_pay = 4 + (saved % width) * 4 + 4 + (saved // width) * 4 + 8 + 4
            assert pay_bytes == want_pay, (width, saved, pay_bytes, want_pay)
            assert run(n, FILE=path, DIRECT="1") == [0, saved], (width, saved)
            if n + 240 <= 8172:
                for length in (n, n + 240):
                    hit, *words = run(length, FILE=path)
                    assert hit == saved, (width, saved, hit)
                    assert words == run(length)[1:], (width, saved, length)

        # Verify rewind guard specifically at block-aligned (2*width) and partial (2*width+1) restores,
        # plus fail-closed rejection when idx_pooled_done disagrees with seq_len / idx_block_size on save.
        rw_path = tmp / "rewind_chat"
        for rw_saved in (2 * width, 2 * width + 1):
            rw_path.unlink(missing_ok=True)
            assert run(rw_saved + 1, FILE=rw_path)[0] == 0 and rw_path.exists()
            assert run(rw_saved + 3, FILE=rw_path, REWIND_CHECK="1") == [1, rw_saved], (width, rw_saved)
        bad_path = tmp / "bad_pooled_chat"
        bad_path.unlink(missing_ok=True)
        assert run(3 * width + 1, FILE=bad_path, BAD_POOLED_SAVE="1")[0] != 0 and not bad_path.exists()

        other = tmp / "other"
        other.mkdir(exist_ok=True)
        (other / "config.json").write_bytes(config.read_bytes())
        shard(other / "model.safetensors", weights, value=0.5)
        good = path.read_bytes()
        assert run(4250, other, FILE=path) == run(4250, other)
        path.write_bytes(good[:-1])
        assert run(4250, FILE=path) == run(4250)

        for old_tag, old_saved in (("3", width), ("4", width - 1), ("4", width + 1)):
            path.unlink(missing_ok=True)
            assert run(old_saved + 1, FILE=path, OLD_TAG=old_tag)[0] == 0 and path.exists()
            assert run(317, FILE=path, DIRECT="1")[1] == 0 and path.exists()
            assert run(317, FILE=path) == run(317)
        path.unlink(missing_ok=True)
        assert run(1491, FILE=path, SAME_PROCESS="1") == [1250, *run(1491)[1:]]
        assert run(1251, POOL=tmp / "pool")[0] == 0
        assert run(1491, POOL=tmp / "pool") == [1250, *run(1491)[1:]]

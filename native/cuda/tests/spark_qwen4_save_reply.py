"""Round-trip live Qwen4 state at the last consumed input, including a cut MTP pair."""
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from host_loader import build_loader, dense, forward_source, shard


# Keep the real MTP verification, rollback, generation, step and prefix code.
# Replace the model with two tiny layers. Only score a draft as a match when
# requested, so both outcomes exercise the same inputs and verification rows.
TOY = r"""
#define cudaMemcpyAsync(a,b,n,k,s) (memcpy(a,b,n),cudaSuccess)
#define run_lm_head_argmax(...) ((void)0)
namespace bloodengine::spark::qwen4 {
struct PleHistoryState { int prev2=0, prev1=0; };
}
struct Qwen4Runtime {
    using Hist = bloodengine::spark::qwen4::PleHistoryState;
    static constexpr unsigned max_seq=2112, idx_block_size=4, idx_hd=1, Hkv_loc=1, Hd=32;
    static constexpr unsigned hc_flat=1, gdn_conv_dim=1, gdn_conv_k=2, gdn_hv=1, gdn_dk=1, gdn_dv=1;
    bool loaded=true, has_prev_h4=false, snap_valid=false, snap_has_prev_h4=false;
    unsigned last_h4_pos=0, snap_last_h4_pos=0, snap_mtp_kv_len=0, snap_mtp_last_pos=0;
    int snap_mtp_last_anchor=-1;
    bool snap_mtp_prev_was_chunk=false;
    std::vector<unsigned> snap_idx_pooled, snap_mtp_idx_pooled;
    float *d_snap_ple_conv=nullptr, *d_snap_gdn_conv=nullptr, *d_snap_gdn_ssm=nullptr, *d_snap_last_h4=nullptr;
    Hist snap_ple_hist;
    float conv=0, state=0, tail=0, last=0, *d_last_h4=&last;
    float keys[max_seq]{}, pool[max_seq/idx_block_size]{};
    struct Layer {
        bool is_qsa=false;
        bool has_indexer=false;
        unsigned idx_pooled_done=0;
        unsigned idx_raw_valid_from=0;
        float *d_gdn_conv_st=nullptr, *d_gdn_ssm_st=nullptr;
        float *d_idx_k_cache_f32=nullptr, *d_idx_k_pool=nullptr;
        void *d_k_cache=nullptr, *d_v_cache=nullptr, *d_k_scale=nullptr, *d_v_scale=nullptr;
    };
    std::vector<Layer> layers{2};
    struct {
        bool loaded=true, engaged=false, prev_was_chunk=false;
        unsigned kv_len=0, kv_valid_start=0, last_pos=~0u;
        int last_anchor=-1;
        std::vector<Layer> layers{1};
    } mtp;
    struct {
        bool active=true;
        unsigned conv_k=2, ngram_size=1;
        float* d_conv_st=nullptr;
        Hist hist;
        bool sync_hist_from_gpu(...) { return true; }
        bool sync_hist_to_gpu(...) { return true; }
    } ple;
    template<class T, class... A> bool load(be_engine* e, T& store, A&&...) {
        std::vector<uint8_t> weight;
        if (!store.read_tensor_host("model.norm.weight", weight)) return false;
        e->info.hidden_size=e->info.head_dim=e->inter_loc=32;
        e->info.num_kv_heads=e->info.num_q_heads=e->kv_heads_loc=e->q_heads_loc=1;
        e->info.vocab_size=137;
        e->eos_ids={136};
        layers[0].d_gdn_conv_st=&conv;
        layers[0].d_gdn_ssm_st=&state;
        layers[1].is_qsa=true;
        layers[1].has_indexer=true;
        layers[1].d_idx_k_cache_f32=keys;
        layers[1].d_idx_k_pool=pool;
        ple.d_conv_st=&tail;
        zero_replay_supported=true;
        mtp.loaded=!getenv("PLAIN");
        e->info.num_experts=2;
        e->can_graph_decode=true;  // as the real load sets it when everything is in GPU memory
        return true;
    }
    void reset_state(...) {
        state=last=conv=tail=0;
        ple.hist={};
        layers[1].idx_pooled_done=mtp.layers[0].idx_pooled_done=mtp.kv_len=0;
        layers[1].idx_raw_valid_from=mtp.layers[0].idx_raw_valid_from=0;
        has_prev_h4=false;
    }
    void free_gpu() { free_snap_gpu(); }
    bool idx_rewind_blocked(uint32_t pos) const noexcept {
        if (pos == 0u) return false;
        if (idx_block_size == 0u) return true;
        const uint32_t blk_start = (pos / idx_block_size) * idx_block_size;
        for (const auto& L : layers) {
            if (L.is_qsa && L.has_indexer && blk_start < L.idx_raw_valid_from) return true;
        }
        return false;
    }
    bool has_native_spec() const { return mtp.loaded; }
    template <class... A> bool generate_mtp_spec_sampled(A&&...) { return false; }
    template <class... A> bool generate_dflash2_spec_step(A&&...) { return false; }
    int predict(int token, unsigned pos) {
        if (getenv("STOP") && pos==unsigned(atoi(getenv("PROMPT")))) return 136;
        return (token+int(state+conv+tail+last)+ple.hist.prev2+ple.hist.prev1+pos)%136;
    }
    const char* plan=getenv("STEPS");
    bool mtp_propose_one(be_engine*, int tok, unsigned pos, int& guess) {
        const bool miss=plan && *plan ? (*plan++=='1') : getenv("MISS")!=nullptr;
        guess=(predict(tok,pos)+miss)%137;
        mtp.last_anchor=tok;
        mtp.last_pos=pos-1;
        mtp.engaged=true;
        mtp.kv_len=pos;
        mtp.layers[0].idx_pooled_done=pos/idx_block_size;
        return true;
    }
    // The engine's own one-word graph: it moves the state on the GPU and knows nothing of the places kept here.
    bool launch_graph(be_engine* e) {
        const unsigned place=last_h4_pos;
        const bool ok=forward_rows(e,e->d_tok_in,nullptr,1,(*e->d_pos_dev)++,nullptr,true);
        last_h4_pos=place;
        return ok;
    }
    bool forward_rows(be_engine* e, const int* ids, const int*, unsigned n,
                      unsigned pos, const int* d_pos, bool logits) {
        if (d_pos) return true;  // only recorded
        auto& done=layers[1].idx_pooled_done;
        for (unsigned i=0; i<n; ++i) {
            unsigned p=pos+i;
            int t=ids[i], pred=predict(t,p);
            assert(done==p/idx_block_size);
            keys[p]=1+t;
            if ((p+1)%idx_block_size==0) {
                float sum=0;
                for (unsigned k=0;k<idx_block_size;++k) sum+=keys[p-k];
                pool[done++]=sum;
            }
            tail=(int(tail)+ple.hist.prev2+t)%97;
            ple.hist={ple.hist.prev1,t};
            conv=(int(conv)*3+t)%113;
            state=(int(state)*5+int(conv)+t)%131;
            last=(int(last)+int(state)+(done?int(pool[done-1]):0))%107;
            has_prev_h4=true;
            last_h4_pos=p;
            if (mtp.loaded) {
                mtp.kv_len=p;
                mtp.layers[0].idx_pooled_done=p/idx_block_size;
            }
            if (verify_capture_row0 && !i) {
                *d_snap_gdn_conv=conv;
                *d_snap_gdn_ssm=state;
                *d_snap_ple_conv=tail;
                *d_snap_last_h4=last;
            }
            if (logits || n==2) e->d_argmax[logits?0:i]=pred;
        }
        return true;
    }
    // MTP_BODY
};
#undef cudaMemcpyAsync
#undef run_lm_head_argmax
"""


def instrument(source):
    q = (Path(__file__).resolve().parents[1] / "spark/spark_frontier_qwen4.cuh").read_text()
    start = q.index("    /* Snapshot / Restore ALL recurrent state")
    body = q[start:q.index("    void reset_state(", start)]
    stub = source.index("struct Qwen4Runtime {")
    source = source[:stub] + "struct Qwen4Runtime;" + source[source.index("\n};", stub)+3:]
    load = source.index('extern "C" int32_t be_engine_load(')
    source = source[:load] + TOY.replace("// MTP_BODY", body) + source[load:]
    source = source.replace("#if defined(__CUDACC__)\n    bool cacheable", "#if 1\n    bool cacheable")
    for func in ("static size_t spark_state_tail_bytes(", "static bool spark_copy_state_tail("):
        guard = source.index("#if defined(__CUDACC__)", source.index(func))
        other = source.index("} else if (e->frontier_kind == 2u", guard)
        end = source.rindex("}", other, source.index("#else", other))
        source = source[:guard] + "#if 1" + source[source.index("\n", guard):other] + source[end:]
    # Saved chats in a folder are split: K/V rows, and everything else of the state.
    func = source.index("static inline bool spark_frontier_supports_kv_delta(")
    source = source[:func] + source[func:].replace("#if defined(__CUDACC__)", "#if 1", 1)
    source = re.sub(r"(        case [2-8]u: return e->\w+_rt != nullptr.*\n)", "", source)
    for func in ("static size_t spark_frontier_kv_delta_bytes(", "static bool spark_copy_frontier_kv_delta(",
                 "static bool spark_copy_frontier_compact_tail("):
        guard = source.index("#if defined(__CUDACC__)", source.index(func))
        other = source.index("} else if (e->frontier_kind == 2u", guard)
        tail = source.index("    if (cur_off != need", other) if "copy" in func else source.index("    return total;", other)
        end = source.rindex("    }\n", other, tail)
        source = source[:guard] + "#if 1" + source[source.index("\n", guard):other] + source[end:]
    return source


# The engine's own one-word graph, recorded and launched as on the GPU.
GRAPH = {
    "cudaStreamBeginCapture": "cudaSuccess",
    "cudaStreamEndCapture": "cudaSuccess",
    "cudaGraphInstantiate": "cudaSuccess",
    "cudaGraphLaunch": "(e->qwen4_rt->launch_graph(e)?cudaSuccess:cudaErrorUnknown)",
}


def forward():
    source = forward_source()
    for name, value in GRAPH.items():
        source, n = re.subn(rf"#define {name}\(.*", f"#define {name}(...) {value}", source)
        assert n == 1, name
    return source


CHECK = r"""
    const unsigned p=atoi(getenv("PROMPT"));
    const bool spec=!getenv("PLAIN");
    const char* file=getenv("FILE");
    const bool cut=getenv("STOP") || getenv("LIMIT");
    std::vector<int> ids(p);
    for (unsigned i=0; i<p; ++i) ids[i]=(7*i+5)%137;
    unsigned n=0, drafted=0, accepted=0;
    int first=0, out[16]{};
    auto prefill=[&](unsigned offset, unsigned len) {
        assert(be_engine_prefill_greedy(e,ids.data()+offset,len,offset,spec,&first,nullptr)==BE_OK);
    };
    auto* rt=e->qwen4_rt;
    assert(rt && e->prefix_model);
    assert(be_engine_reset_state(e)==BE_OK);
    if (argc==2) {
        if (getenv("WHOLE")) {
            be_gen_stats_t stats{};
            int reply[3]{};
            assert(be_engine_generate(e,ids.data(),p,getenv("LIMIT")?2:3,getenv("STOP")?136:-1,
                                      spec,nullptr,reply,&n,&stats)==BE_OK);
            assert(n==(cut?2u:3u));
            if (getenv("STOP")) assert(reply[1]==136);
            ids.insert(ids.end(),reply,reply+n);
            --n;
        } else {
            prefill(0,p);
            const char* steps=getenv("STEPS");
            ids.push_back(first);
            do {
                unsigned count=0;
                assert(be_engine_decode_step_greedy(e,ids.back(),p+n,spec,2,out,&count,&drafted,&accepted)==BE_OK);
                const bool match=steps ? *steps=='2' : spec && !getenv("MISS");
                assert(count==1u+unsigned(!cut && match) && accepted==unsigned(match));
                if (getenv("STOP")) assert(out[0]==136);
                assert(drafted==unsigned(spec));
                ids.insert(ids.end(),out,out+count);
                n+=count;
            } while (steps && *++steps);
            if (getenv("TAIL")) {
                unsigned one=0;
                assert(be_engine_decode_step_greedy(e,ids.back(),p+n,spec,1,out,&one,&drafted,&accepted)==BE_OK);
                assert(one==1 && !drafted && !accepted);
                ids.push_back(out[0]);
                ++n;
            }
        }
        const unsigned end=p+n;
        auto save=[&](unsigned len) {
            if (file) return be_engine_save_kv_ssd(e,file,len,nullptr);
            return be_engine_save_prefix_verified_slot(e,0,ids.data(),len,0,nullptr,nullptr,nullptr);
        };
        if (!getenv("COLD")) {
            int old=save(p), early=save(end-1), late=save(end+1), live=save(end);
            if (!old || !early || !late || live) {
                fprintf(stderr,"save old=%d early=%d late=%d live=%d pos=%u hidden=%u expected=%u\n",
                        old,early,late,live,e->slot_recurrent_pos[0],rt->last_h4_pos+1,end);
                return 3;
            }
        }
        assert(rt->last_h4_pos+1==end && rt->layers[1].idx_pooled_done==end/4);
        if (spec) assert(rt->mtp.kv_len==end-1 && rt->mtp.layers[0].idx_pooled_done==(end-1)/4);
        be_engine_drain_prefix_flusher(e);
        for (unsigned i=p;i<=end;++i) printf("%d ",ids[i]);
    } else {
        for (int i=2;i<argc;++i) ids.push_back(atoi(argv[i]));
        const unsigned end=ids.size()-1;
        if (file) assert(be_engine_load_kv_ssd(e,file,&n,nullptr)==BE_OK);
        else assert(be_engine_match_and_restore_prefix_slot(e,0,ids.data(),ids.size(),
                                                           nullptr,&n,nullptr,nullptr)==BE_OK);
        assert(n==end);
    }
    if (argc>2 || getenv("COLD")) {
        rt->plan=nullptr;
        const unsigned end=ids.size()-1;
        assert(rt->has_prev_h4 && rt->last_h4_pos+1==end && rt->layers[1].idx_pooled_done==end/4);
        printf("%.0f %.0f %.0f %.0f %d %d ",rt->state,rt->conv,rt->tail,rt->last,
               rt->ple.hist.prev2,rt->ple.hist.prev1);
        prefill(end,1);
        unsigned pos=end+1;
        for (int i=0;i<13;) {
            printf("%d ",first);
            ++i;
            assert(be_engine_decode_step_greedy(e,first,pos,spec,2,out,&n,nullptr,nullptr)==BE_OK);
            assert(n==1 || n==2);
            if (n==2 && i<13) { printf("%d ",out[0]); ++i; }
            first=out[n-1];
            pos+=n;
        }
    }
"""

with TemporaryDirectory() as directory:
    tmp = Path(directory)
    build_loader(tmp, CHECK, extra=forward(), instrument=instrument, setup="""
    opts.max_seq_len = 2112;
    opts.use_cuda_graph = 1;
    opts.ssd_cache_dir = getenv("POOL");
    """)
    cfg, weights = dense(2)
    cfg.update(model_type="qwen4_moe", indexer_block_size=4)
    (tmp / "config.json").write_text(json.dumps(cfg))
    shard(tmp / "model.safetensors", weights)

    def run(*args, **env):
        r = subprocess.run([tmp / "loader", tmp, *args], env=dict(os.environ, **env),
                           capture_output=True, text=True)
        assert r.returncode == 0, (env, r.stderr)
        return r.stdout.split()

    def compare(p, **options):
        opts = dict(PROMPT=str(p), **options)
        for zero in ("0", "1"):
            opts["BE_QWEN4_ZERO_REPLAY"] = zero
            for key in ("FILE", "POOL"):
                with TemporaryDirectory(dir=tmp) as work:
                    cache = {key: Path(work) / "chat"}
                    words = run(**opts, **cache)
                    restored = run(*words, **opts, **cache)
                    # Same cuts, including the prompt boundary for folder saves.
                    cold = run(**opts, COLD="1", **{key: Path(work) / "empty"})
                    assert len(restored) == 6 + 13
                    assert words + restored == cold, (opts, key)
                    if "STEPS" in opts:
                        assert p + len(words) - 1 == (143 if p == 137 else 2053)

    for p in (143, 2053, 2, 3, 4, 5, 141, 142, 2047, 2048, 2049, 2050, 2051, 2052):
        for mode in ("", "MISS", "STOP", "TAIL", "WHOLE", "WHOLE MISS", "WHOLE STOP",
                     "WHOLE LIMIT", "PLAIN", "WHOLE PLAIN"):
            compare(p, **{flag: "1" for flag in mode.split()})
    # End at 143 or 2053 after mixed bursts. 2 accepts the draft, 1 rejects it.
    for p, steps in ((137, "2121"), (137, "1212"), (2049, "121"), (2049, "112")):
        compare(p, STEPS=steps)

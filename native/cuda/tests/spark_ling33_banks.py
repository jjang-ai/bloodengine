"""Replay the Ling host snapshot and graph paths with tiny CPU recurrent layers."""
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

spark = Path(__file__).resolve().parents[1] / "spark"
src = (spark / "spark_frontier_ling33.cuh").read_text()
# The prefix cache's save and load of the recurrent layers.
engine = (spark / "spark_engine.cu").read_text()
tail = engine[engine.index("static bool spark_copy_state_tail("):]
tail = tail[tail.index("e->frontier_kind == 3u && e->ling33_rt"):]
tail = tail[tail.index("            const size_t conv_b"):]
tail = tail[:tail.index("                } else {")]


def section(start, end, after=""):
    i = src.index(start, src.index(after))
    return src[i:src.index(end, i)]


# Graph replay uses the original captured pointers even when a different bank is live.
cpp = r"""
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>
#include <algorithm>
namespace bloodengine::spark {
namespace ling33 { constexpr unsigned kKdaHeadDim=128, kCsaBlockSize=4, kCsaIdxDim=128; }
namespace ling33_rt {}
}
using namespace bloodengine::spark::ling33;
using Graph = std::vector<std::function<void()>>;
using cudaGraph_t = Graph*;
using cudaGraphExec_t = Graph*;
static Graph* capture;
static unsigned launches, replays, snapshots;
static bool fail, disagree;
constexpr int cudaSuccess=0, cudaMemcpyDeviceToDevice=1, cudaMemcpyHostToDevice=2, cudaStreamCaptureModeThreadLocal=0;
int cudaMalloc(uint8_t** p, size_t n) { *p = fail ? nullptr : (uint8_t*)calloc(1,n); return !*p; }
int cudaFree(void* p) { free(p); return 0; }
int cudaGetLastError() { return 0; }
int cudaMemcpyAsync(void* a,const void* b,size_t n,int,int) { memcpy(a,b,n); return 0; }
void cudaMemsetAsync(void* a,int v,size_t n,int) { memset(a,v,n); }
int cudaStreamSynchronize(int) { return 0; }
int cudaStreamBeginCapture(int,int) { capture=new Graph; return 0; }
int cudaStreamEndCapture(int,Graph** g) { *g=capture; capture=nullptr; return 0; }
int cudaGraphInstantiate(Graph** exec,Graph* g,void*,void*,int) { *exec=g; return 0; }
int cudaGraphLaunch(Graph* g,int) { ++launches; for (auto& op:*g) op(); return 0; }
void cudaGraphExecDestroy(Graph*) {}
void cudaGraphDestroy(Graph* g) { delete g; }
struct be_engine {
    struct { unsigned use_cuda_graph=1; } opts;
    bool prof_enabled=false, roce=false, graph_ready=false, cert_head_ready=false, need_all_logits=false;
    Graph *decode_exec=nullptr, *decode_graph=nullptr;
    int stream=0, cur_launches=0;
};
uint64_t l33_host_avail_bytes() { return 0; }
void l33_invalidate_fp8_x(be_engine*) {}
bool check_roce_rc(be_engine*,int rc,const char*) { return !rc; }
int be_roce_agree_ctrl_64b(bool,const void*,int* ok) { *ok=!disagree; return 0; }

void enqueue(std::function<void()> op) { if (capture) capture->push_back(op); else op(); }
// Each synthetic head has one live cell. Its output depends on the whole prefix.
void k_l33_kda_decode_vsplit(float* q,float* k,float* v,float* f,float* b,float*,float*,
        float* state,float* y,unsigned M,unsigned nh,float,float* out=nullptr,float* snap=nullptr) {
    enqueue([=]{
        if (!y) ++replays;
        for (unsigned h=0;h<nh;++h) {
            float x=state[h*128*128];
            for(unsigned m=0;m<M;++m) {
                const unsigned i=(m*nh+h)*128;
                x=std::fma(k[i],v[i]+b[m*nh+h],x*f[i]);
                if (y) y[i]=x*q[i];
                if (snap && m+1<M) { ++snapshots; snap[i*128]=x; }
            }
            (out ? out : state)[h*128*128]=x;
        }
    });
}
void launch_l33_kda_decode_vsplit(float* q,float* k,float* v,float* f,float* b,float* a,float* dt,
        float* state,float* y,unsigned M,unsigned nh,float low,float* out,float* snap,int,bool) {
    k_l33_kda_decode_vsplit(q,k,v,f,b,a,dt,state,y,M,nh,low,out,snap);
}

struct Model {
    struct Layer {
        bool is_mla=false, has_indexer=false;
        float *d_a_log=nullptr, *d_dt_bias=nullptr;
        float state[2*128*128]{}, conv[3][3*256]{}, stage[2][512]{};
        float *d_ssm_st=state, *d_q_conv_st=conv[0], *d_k_conv_st=conv[1], *d_v_conv_st=conv[2];
        float *d_csa_k_stage=stage[0], *d_csa_kg_stage=stage[1];
""" + section("        float* d_q_conv_snap", "        /* CSA-MLA") + r"""
        float *d_csa_k_snap=nullptr, *d_csa_kg_snap=nullptr;
    };
    std::vector<Layer> layers{3};
    uint32_t H_loc, dim_loc, tp_ws, last_tap_M=0, dsp_kv_len=0, dsp_block_size=5;
    int32_t pin=0, pos=0, *d_graph_pos=&pos, *h_l33_pin=&pin;
    bool loaded=true, dspark_loaded=true;
    bool strata_enabled=false, strata_prefill_dirty=false;
    std::vector<uint32_t> strata_prefill_hist;
    void ensure_l33_cert_head(be_engine*) {}
    void destroy_dsp_graphs() {}
    float kda_lower_bound=-5;
    uint8_t* d_rec_snap=nullptr;
    size_t rec_snap_bytes=0;
    float temp[6][16*256]{};
    Model(unsigned tp): H_loc(2/tp),dim_loc(128*H_loc),tp_ws(tp) {
        layers[2].is_mla=layers[2].has_indexer=true;
    }
    ~Model() { destroy_bb_graphs(); free(d_step_snap); free(d_rec_snap); }
    bool prealloc_bb_graph_scratch(be_engine*) { return true; }
    bool dspark_propose_block(be_engine*,int,int,int,unsigned n,std::vector<int>& draft,bool&) {
        draft.insert(draft.end(),n,7); return true;
    }
""" + section("    static constexpr uint32_t kL33MaxGraphM", "    int32_t* d_graph_pos") + section(
    "    struct AdaptiveCtrl", "    void destroy_dsp_graphs") + section(
    "    bool dspark_propose(", "    /* -------- B=4..16 Continuous Batching") + section(
    "    bool forward_rows(be_engine*", "    /* =================================================") + r"""
    bool forward_rows_body(be_engine* e,const int* ids,unsigned M,unsigned start,const int* p,
                           bool,bool,bool record_step_snap,bool) {
        float *d_kda_q=temp[0], *d_kda_k=temp[1], *d_kda_v=temp[2], *d_kda_f=temp[3],
              *d_kda_b=temp[4], *d_kda_y=temp[5];
        for (unsigned li=0;li<2;++li) {
            Layer& L=layers[li];
""" + section("                /* ---- KDA Block (", "                e->prof_mark") + section(
    "                const bool do_snap =", "                launch_l33_conv1d_silu_k4_qkv") + r"""
            enqueue([=,&L]{
                for(unsigned m=0;m<M;++m) {
                    for(unsigned j=0;j<3;++j) {
                        L.conv[j][0]=std::fmod(3*L.conv[j][0]+ids[m]+j,137.f);
                        float* buf=j==0?L.d_q_conv_snap:j==1?L.d_k_conv_snap:L.d_v_conv_snap;
                        if(do_snap && m+1<M) buf[m*3*dim_loc]=L.conv[j][0];
                    }
                    for(unsigned h=0;h<H_loc;++h) {
                        const unsigned i=(m*H_loc+h)*128;
                        d_kda_q[i]=1+h; d_kda_k[i]=L.conv[0][0]+li;
                        d_kda_v[i]=L.conv[1][0]+(li ? std::fmod(d_kda_y[i],17.f):0.f);
                        d_kda_f[i]=0.5f;
                        d_kda_b[m*H_loc+h]=L.conv[2][0]+h;
                    }
                }
            });
""" + section("                    launch_l33_kda_decode_vsplit(", "                } else if (!graph_mode",
              "    bool forward_rows_body(") + r"""
        }
        enqueue([=]{
            auto& L=layers[2];
            for(unsigned m=0;m<M;++m) {
                unsigned slot=((p?*p:start)+m)%4;
                L.stage[0][slot]=ids[m]; L.stage[1][slot]=ids[m]+1;
                if(record_step_snap && m+1<M) {
                    memcpy(L.d_csa_k_snap+512*m,L.stage[0],2048);
                    memcpy(L.d_csa_kg_snap+512*m,L.stage[1],2048);
                }
            }
        });
        last_tap_M=M;
        return true;
    }
};
"""
cpp += r"""
bool copy_state(Model* rt, std::vector<float>& host, bool restore) {
    const unsigned seq_len = 1;
    size_t off = 0;
    host.resize(1 << 18);
    auto xfer_dev = [&](void* dev, size_t bytes, bool, bool) {
        if (restore) memcpy(dev, host.data()+off, bytes);
        else memcpy(host.data()+off, dev, bytes);
        off += bytes/sizeof(float);
        return off <= host.size();
    };
""" + tail + r"""
                }
            }
    (void)stg_b; (void)blks;
    return true;
}

int main() {
    unsetenv("BE_DSPARK_STEP_SNAP");
    for (unsigned tp:{1,2}) for (unsigned graphs:{0,1}) {
        be_engine e;
        e.roce=tp>1; e.opts.use_cuda_graph=graphs;
        Model original(tp), banks(tp);
        int ids[16]{};
        unsigned pos=137;
        for (unsigned w=2;w<=16;++w) for(unsigned r=0;r<12;++r) {
            const unsigned keep=r%3==0?w:r%3==1?1:(w+1)/2;
            for(unsigned j=0;j<w;++j) ids[j]=(pos+7*j)%29;
            for(auto* m:{&original,&banks}) {
                setenv("BE_L33_STATE_BANKS",m==&banks?"1":"0",1);
                std::vector<int> draft;
                assert(m->dspark_propose(&e,ids[0],pos,w-1,draft));
                assert(m->save_recurrent_state(&e,w));
                snapshots=0;
                assert(m->forward_rows(&e,ids,ids,w,pos,nullptr,false,true));
                assert((snapshots==0)==(m==&banks));
                replays=0;
                if(keep<w) {
                    m->restore_recurrent_state(&e);
                    assert(m->forward_rows(&e,ids,ids,keep,pos,nullptr,false));
                }
                assert(m->last_tap_M==keep);
                assert(replays==(m==&banks && keep<w ? 2u:0u));
            }
            assert(banks.step_snap_bytes<original.step_snap_bytes);
            for(unsigned i=0;i<2;++i) assert(!memcmp(original.layers[i].conv,banks.layers[i].conv,sizeof banks.layers[i].conv));
            assert(!memcmp(original.layers[2].stage,banks.layers[2].stage,sizeof banks.layers[2].stage));
            // The next word and the next verify must both see the committed state.
            pos+=keep;
            for(auto* m:{&original,&banks}) assert(m->forward_rows(&e,ids,ids,1,pos,nullptr,true));
            assert(!memcmp(original.temp[5],banks.temp[5],banks.dim_loc*sizeof(float)));
            ++pos;
            // A later message in the same chat can save while either bank is live.
            std::vector<float> saved[2];
            assert(copy_state(&original,saved[0],false) && copy_state(&banks,saved[1],false));
            assert(saved[0]==saved[1]);
            if(r==5) for(auto* m:{&original,&banks}) {
                assert(m->forward_rows(&e,ids,ids,3,pos,nullptr,true));
                assert(copy_state(m,saved[0],true));
            }
            if(r==8) { original.reset_state(&e); banks.reset_state(&e); pos=317; }
        }
    }
    assert(launches>0);
    // Fail locally, then simulate a successful allocation with a peer failure.
    for(unsigned tp:{1,2}) for(bool peer:{false,true}) {
        be_engine e;
        e.roce=tp>1; disagree=peer && e.roce; fail=!disagree;
        Model m(tp);
        std::vector<int> draft;
        assert(!m.dspark_propose(&e,7,137,7,draft));
        assert(draft.empty() && !m.d_step_snap);
        int id=9;
        assert(m.forward_rows(&e,&id,&id,1,137,nullptr,true));
    }
    // Verify Rule-0 verify-cost gating: auto-parks when 512E verify_ms/(1+E[acc]) >= ar_ms,
    // and wakes up / scales freely to K=15 when acceptance justifies K!
    {
        Model::AdaptiveCtrl ctrl;
        ctrl.configure_moe(512u, 8u);
        ctrl.reset(5u);
        ctrl.observe_ar_ms(35.66);
        // Simulate low-acceptance 512E regime where W=6 verify costs 115ms (>> 35.66ms AR).
        for (int s = 0; s < 4; ++s) {
            ctrl.observe_timing(5u, 6.0, 115.0);
            ctrl.observe(5u, 0u);
        }
        assert(ctrl.choose_depth(64u, 0u) == 0u); // Auto-parked! Never degrades below AR!
        // Exhaust park cooldown, then simulate high-acceptance regime where verify wins easily.
        for (int i = 0; i < 40; ++i) (void)ctrl.choose_depth(64u, 0u);
        ctrl.reset(5u);
        ctrl.observe_ar_ms(35.66);
        for (int s = 0; s < 8; ++s) {
            const uint32_t k = ctrl.choose_depth(64u, 0u);
            assert(k >= 1u);
            ctrl.observe_timing(k, 4.0, 42.0 + 3.0 * k);
            ctrl.observe(k, k);
        }
        assert(ctrl.choose_depth(64u, 0u) >= 10u); // Scales freely beyond seed_k=5 without hard cap!
    }
}
"""
with TemporaryDirectory() as tmp:
    path = Path(tmp) / "banks.cpp"
    path.write_text(re.sub(r"<<<.*?>>>", "", cpp))
    subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Werror", str(path), "-o", tmp + "/banks"], check=True)
    subprocess.run([tmp + "/banks"], check=True)

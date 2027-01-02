"""Exercise the Qwen4 buffer-growth decision and graph cache with a CPU CUDA stub."""
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess

source=(Path(__file__).resolve().parents[1]/"spark/spark_frontier_qwen4.cuh").read_text()
body=source[source.index("    struct Q4GraphSlot"):source.index("    ~Qwen4Runtime")]
function=source[source.index("    bool forward_rows("):]
prefix=function[function.index("        if (!loaded"):function.index("        /* Fast Internal")]
test=r"""
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
using cudaGraph_t = int*;
using cudaGraphExec_t = int*;
int retired=0;
void cudaGraphExecDestroy(int*) {++retired;}
void cudaGraphDestroy(int*) {++retired;}
void cudaFree(void*){std::abort();}
void cudaFreeHost(void*){std::abort();}
struct Test {
    bool graph_ready=false;
    int *decode_exec=nullptr, *decode_graph=nullptr;
""" +body+ r"""
    int *stream=nullptr;
    struct {bool active() {return false;} bool tick(unsigned,int*) {return true;}} expert_cache; // models that fit on the card
    bool loaded=true;
    bool ensure_scratch(unsigned) {return true;}
    const unsigned* d_start_pos=nullptr;
    unsigned start_pos=0;
    bool idx_rewind_blocked(unsigned) {return false;}
    bool begin(unsigned M){
        Test *e=this;
""" +prefix+ r"""
        return true;
    }
};
int main(){
    Test t;
    int pos=1;
    t.d_graph_pos=&pos; t.h_graph_pos_pin=&pos;
    t.q4_graph_prealloc_done=t.q4_graph_eligible=t.q4_mtp_graph_eligible=true;
    auto &a=t.bb_graphs[2][0][0][1];
    auto &b=t.mtp_graphs[1][1];
    auto bind=[&](){a.ready=b.ready=true;a.exec=b.exec=&pos;a.graph=b.graph=&pos;
        t.graph_ready=true;t.decode_exec=t.decode_graph=&pos;};
    bind();
    unsigned largest=16;
    for(unsigned m:{1u,16u,45u,28u,54u,54u,41u,137u,144u,257u,317u,1025u,2048u,4u,2u}){
        bool growth=m>largest;
        int prev=retired;
        assert(t.begin(m));
        if(a.ready==growth||b.ready==growth||t.graph_ready==growth||retired-prev!=(growth?6:0)){
            std::printf("wrong graph lifetime M=%u previous=%u retired=%d\n",m,largest,retired-prev);
            return 1;
        }
        assert(t.q4_graph_prealloc_done&&t.q4_graph_eligible&&t.q4_mtp_graph_eligible);
        assert(t.d_graph_pos==&pos && t.h_graph_pos_pin==&pos);
        if(growth){largest=m;bind();}
    }
    std::puts("PASS trunk and draft graph lifetime");
}
"""
with TemporaryDirectory() as d:
    exe=Path(d)/"check"
    subprocess.run(["c++","-std=c++17","-include","initializer_list","-x","c++","-","-o",exe],input=test,text=True,check=True)
    subprocess.run([exe],check=True)

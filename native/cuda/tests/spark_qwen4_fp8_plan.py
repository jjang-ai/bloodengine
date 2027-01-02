"""Exercise the engine's real FP8 plan choice with two legal but unequal mock algorithms."""
import os
from pathlib import Path
import subprocess
import tempfile

root=Path(__file__).resolve().parents[1]/"spark"
fp=(root/"spark_fp8_int8_prefill.cuh").read_text()
qw=(root/"spark_frontier_qwen4.cuh").read_text()
loader=qw[qw.index("    bool load("):]
loader=loader[loader.index("        if (!e) return false;"):loader.index("        const uint32_t ws =")]
plan=fp[fp.index("    const SparkLtPlan* get_plan("):fp.index("    static bool matrix_fp8_eligible(")]
algos=fp[fp.index("    struct SparkLtAlgoBucketKey {"):fp.index("    /* A tuning call may fail without harm")]
fields=fp[fp.index("struct SparkFp8PrefillEngine {"):fp.index("    cudaStream_t     deq_stream")]
test=r"""
#include <algorithm>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <cstdint>
#include <cassert>
#include <unordered_map>
using cudaEvent_t=int*;
using cudaStream_t=int*;
using __nv_fp8_e4m3=unsigned char;
using __nv_bfloat16=unsigned short;
using cublasLtHandle_t=int*;
using cublasLtMatmulDesc_t=int*;
using cublasLtMatrixLayout_t=int*;
using cublasLtMatmulPreference_t=int*;
using cublasLtMatmulAlgo_t=int;
using cublasOperation_t=int;
struct cublasLtMatmulHeuristicResult_t {int algo;};
enum { CUBLAS_STATUS_SUCCESS=0, cudaSuccess=0, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUBLAS_OP_T,
       CUBLAS_OP_N, CUBLASLT_MATMUL_DESC_TRANSA, CUBLASLT_MATMUL_DESC_TRANSB,
       CUBLASLT_MATMUL_DESC_FAST_ACCUM, CUDA_R_8F_E4M3,
       CUDA_R_16BF, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, CUBLASLT_REDUCTION_SCHEME_NONE,
       CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK };
void cublasLtMatmulDescCreate(...){}
void cublasLtMatmulDescSetAttribute(...){}
void cublasLtMatrixLayoutCreate(...){}
void cublasLtMatmulPreferenceCreate(...){}
void cublasLtMatmulPreferenceSetAttribute(...){}
void cublasLtMatmulPreferenceDestroy(...){}
int cublasLtMatmulAlgoGetHeuristic(int*,int*,int*,int*,int*,int*,int*,int,
                                 cublasLtMatmulHeuristicResult_t *out,int* n){
    *n=3;out[0].algo=0;out[1].algo=1;out[2].algo=2;return 0;
}
int cublasLtMatmulAlgoCheck(int*,int*,int*,int*,int*,int*,int* algo,void*){return *algo==0;}
int chosen,fast;
int cublasLtMatmul(int*,int*,const float*,const void*,int*,const void*,int*,const float*,
                  void*,int*,void*,int*,int* algo,void*,size_t,int*){chosen=*algo;return 0;}
void cudaEventCreate(...){}
void cudaEventRecord(...){}
void cudaEventSynchronize(...){}
void cudaEventDestroy(...){}
int cudaEventElapsedTime(float *ms,int*,int*){*ms=chosen==fast?1.f:2.f;return 0;}
"""+fp[fp.index("struct SparkLtPlanKey {"):fp.index("struct SparkFp8PrefillEngine {")]+fields+r"""
    size_t ws_bytes=32u<<20;
    void* d_ws=nullptr;
"""+algos+plan+r"""
};
struct Engine {SparkFp8PrefillEngine fp8_pf;};
bool setup(Engine* e){
"""+loader+r"""
    return true;
}
int main(int argc,char** argv){
    assert(argc==2);
    bool locked=std::strcmp(argv[1],"locked")==0;
    int bad=0;
    for(bool qwen:{false,true})for(unsigned m:{32,144,272,2048})for(fast=1;fast<=2;fast++){
        Engine e;
        if(qwen)assert(setup(&e));
        unsigned char x=1;
        unsigned short y=0;
        int stream=1;
        auto *p=e.fp8_pf.get_plan(m,512,512,2048,&x,&x,&y,&stream);
        if(!p || !p->valid || p->algo!=(((qwen && locked)||m<64)?1:fast))++bad;
        if(qwen && m>=64) std::printf("%u/%d=%d ",m,fast,p->algo);
        assert(p==e.fp8_pf.get_plan(m,512,512,2048));
    }
    std::printf("plan checks=16 wrong=%d\n",bad);
    return bad!=0;
}
"""
with tempfile.TemporaryDirectory() as tmp:
    exe=Path(tmp)/"plans"
    subprocess.run(["c++","-std=c++17","-DBE_HAS_CUBLASLT","-x","c++","-","-o",exe],input=test,text=True,check=True)
    for switch in (None, "0", "10", "1"):
        env = dict(os.environ)
        env.pop("BE_QWEN4_STEADY_FP8", None)
        if switch is not None:
            env["BE_QWEN4_STEADY_FP8"] = switch
        mode = "locked" if switch=="1" else "tuned"
        outputs=[subprocess.check_output([exe,mode],env=env,text=True) for _ in range(3)]
        assert len(set(outputs))==1
        print("switch",switch,"3 clean starts",outputs[0].strip())

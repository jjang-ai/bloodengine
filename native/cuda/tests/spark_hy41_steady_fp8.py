"""Hy4.1's own FP8 routine choice, compiled from the engine with a fake cuBLASLt and timer.

Two legal routines swap places as the fastest one. The timed choice follows the timer;
with BE_HY41_STEADY_FP8=1 every start must take the same routine and time nothing.
"""
from pathlib import Path
import os
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1] / "spark"
src = (root / "spark_hy41.cuh").read_text()
code = src[src.index("struct Hy41LtKey {"):src.index("/* Native cuBLASLt Strided-Batched BF16 TC GEMM")]
load = (root / "spark_frontier_hy41.cuh").read_text()
load = load[load.index("    bool load(\n        be_engine* e,"):]
load = load[load.index("#ifdef BE_HAS_CUBLASLT"):load.index("#endif") + len("#endif")]

test = r"""
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
using cudaEvent_t=int*; using cudaStream_t=int*; using __nv_bfloat16=unsigned short;
using cublasLtHandle_t=int*; using cublasLtMatmulDesc_t=int*; using cublasLtMatrixLayout_t=int*;
using cublasLtMatmulPreference_t=int*; using cublasLtMatmulAlgo_t=int; using cublasOperation_t=int;
using cublasStatus_t=int; using cudaDataType_t=int; using cublasLtMatmulMatrixScale_t=int;
using cudaStreamCaptureStatus=int;
struct cublasLtMatmulHeuristicResult_t {int algo;};
enum { CUBLAS_STATUS_SUCCESS=0, cudaSuccess=0, cudaStreamCaptureStatusNone=0, CUBLAS_COMPUTE_32F,
       CUDA_R_32F, CUDA_R_16BF, CUDA_R_8F_E4M3, CUBLAS_OP_T, CUBLAS_OP_N, CUBLASLT_MATMUL_DESC_TRANSA,
       CUBLASLT_MATMUL_DESC_TRANSB, CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0,
       CUBLASLT_MATMUL_DESC_A_SCALE_MODE, CUBLASLT_MATMUL_DESC_B_SCALE_MODE,
       CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
       CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, CUBLASLT_REDUCTION_SCHEME_NONE,
       CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK };
template<class... T> int fine(T...) {return 0;}
#define cublasLtMatmulDescSetAttribute fine
#define cublasLtMatmulPreferenceSetAttribute fine
#define cublasLtMatmulPreferenceDestroy fine
#define cublasLtMatrixLayoutDestroy fine
#define cublasLtMatmulDescDestroy fine
int cublasLtMatmulDescCreate(int** d,int,int){*d=nullptr;return 0;}
int cublasLtMatmulPreferenceCreate(int** p){*p=nullptr;return 0;}
int types[3]; int made, rows, by_size;
int cublasLtMatrixLayoutCreate(int** d,int type,uint64_t,uint64_t m,int64_t){rows=int(m);types[made%3]=type;*d=&types[made++%3];return 0;}
int asked_type;
int cublasLtMatmulAlgoGetHeuristic(int*,int*,int*,int*,int* c,int*,int*,int,cublasLtMatmulHeuristicResult_t* o,int* n){
    asked_type=*c; *n=2; const int first=asked_type*10+(by_size && rows>200 ? 5 : 0);
    o[0].algo=first; o[1].algo=first+1; return 0;
}
int chosen,fast,capturing,timed,clock_now,events[2],next_event;
int cublasLtMatmul(int*,int*,const float*,const void*,int*,const void*,int*,const float*,void*,int*,void*,int*,
                   int* algo,void*,size_t,int*){chosen=*algo;clock_now+=chosen==fast?10:11;return 0;}
int cudaStreamIsCapturing(int*,int* s){*s=capturing;return 0;}
int cudaEventCreate(int** e){*e=&events[next_event++%2];return 0;}
int cudaEventRecord(int* e,int*){*e=clock_now;return 0;}
int cudaEventSynchronize(int*){return 0;}
int cudaEventDestroy(int*){return 0;}
int cudaEventElapsedTime(float* ms,int* a,int* b){++timed;*ms=float(*b-*a);return 0;}
struct Hy41MxFp8Workspace {
    int* lt=&made; void* d_lt_ws=&made; size_t lt_ws_bytes=1,act_fp8_bytes=0,act_sc_bytes=0;
    unsigned short cast[1]; unsigned short* d_bf16_tmp=cast;
    bool ensure(size_t,size_t,size_t){return true;}
};
void launch_hy41_bf16_to_f32_fast(const unsigned short*,float*,size_t,int*){}
""" + code + r"""
namespace hy { using ::hy41_steady_fp8; }
struct Engine {struct {bool tune_plans=true;} fp8_pf;};
void setup(Engine* e){
""" + load + r"""
}
int main(int argc,char** argv){
    const bool steady=argc>1 && !std::strcmp(argv[1],"steady");
    int bad=0;
    Engine e; setup(&e); bad+=e.fp8_pf.tune_plans==steady;
    for(bool f32:{false,true})for(int slow_type:{0,1}){
        Hy41MxFp8Workspace ws; uint8_t x[1]; float out[1]; int stream=0;
        hy41_lt_cache().clear(); timed=0;
        const int type=f32 && slow_type ? CUDA_R_32F : CUDA_R_16BF;
        fast=type*10+1;
        assert(hy41_run_cublaslt_mxfp8(ws,x,x,x,x,out,f32,256,256,512,512,&stream));
        const int want=steady ? CUDA_R_16BF*10 : fast;
        bad+=chosen!=want; bad+=steady && timed!=0;
        std::printf("%d ",chosen);
        /* A recorded step that comes first must not get another routine than a plain one. */
        if(steady){hy41_lt_cache().clear();capturing=1;
            assert(hy41_run_cublaslt_mxfp8(ws,x,x,x,x,out,f32,256,256,512,512,&stream));
            capturing=0;bad+=chosen!=want;}
    }
    /* cuBLASLt's first routine can differ by size. 144 rows must get the same one whatever size came before. */
    by_size=1; fast=-1;
    for(uint32_t before:{0u,320u}){
        Hy41MxFp8Workspace ws; uint8_t x[1]; float out[1]; int stream=0;
        hy41_lt_cache().clear();
        if(before)assert(hy41_run_cublaslt_mxfp8(ws,x,x,x,x,out,false,before,before,512,512,&stream));
        assert(hy41_run_cublaslt_mxfp8(ws,x,x,x,x,out,false,144,144,512,512,&stream));
        bad+=steady && chosen!=CUDA_R_16BF*10;
    }
    std::printf("wrong=%d\n",bad);
    return bad!=0;
}
"""
with tempfile.TemporaryDirectory() as tmp:
    exe = Path(tmp) / "choice"
    subprocess.run(["c++", "-std=c++17", "-DBE_HAS_CUBLASLT", "-x", "c++", "-", "-o", exe], input=test, text=True, check=True)
    for switch in (None, "0", "10", "1"):
        env = {k: v for k, v in os.environ.items() if k != "BE_HY41_STEADY_FP8"}
        if switch is not None:
            env["BE_HY41_STEADY_FP8"] = switch
        out = subprocess.run([exe, "steady" if switch == "1" else "timed"], env=env, text=True, capture_output=True)
        print("switch", switch, out.stdout.strip(), out.stderr.strip())
        assert out.returncode == 0
print("PASS")

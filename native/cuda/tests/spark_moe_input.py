"""Check on the CPU which input every GGUF expert reads when a token goes through several experts."""
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from host_loader import build_loader

engine = (Path(__file__).resolve().parents[1] / "spark/spark_engine.cu").read_text()


def cut(start, end):
    at = engine.index(start)
    return engine[at:engine.index(end, at)]


# The real expert loop for one token, with the real run_linear below it. Only the kernels are replaced.
loop = cut("                bool moe_q8_ready = false;", "            if (e->routed_scaling_factor != 1.0f) {")
loop = loop[:loop.rindex("            }\n")]
source = cut("static void run_linear(", "\n}\n") + "\n}\n" + cut("static inline bool launch_gguf_dp4a_linear(", "\n}\n") + "\n}\n"
source += "static void experts(be_engine* e, CausalLayer& L, const float* xm, const int32_t* h_ids, const float* h_wts, uint32_t H) {\n"
source += cut("            const uint32_t ep_s = L.ep_start;", "            const bool is_full_ep") + loop + "\n}\n"
source = re.sub(r"k_eng_mlp_act_f32<<<[^;]*;", "((void)0);", source)
source = re.sub(r"k_eng_gemv_gguf_\w+<<<[^;]*\(w\.d_w\), d_x,[^;]*;", "used(w.d_w, d_x);", source)
source = re.sub(r"(?:bloodengine::spark::)?(?:exl3|fast)::launch_\w+(?:<[^;<>]*>)?\([^;]*;", "((void)0);", source)
source = re.sub(r"k_\w+(?:<[^;<>]*>)?<<<[^;]*;", "((void)0);", source)

RECORD = r"""
#include <map>
static std::map<const void*, const void*> inputs;  // weights -> the input they were multiplied with
static std::map<const void*, const float*> held;   // 8-bit buffer -> what was quantized into it
static void used(const void* w, const void* x) { inputs[w] = x; }
namespace bloodengine::spark::gguf_dp4a {
template <class... A> static void quant(const float* x, void* q, A...) { held[q] = x; }
template <class... A> static void one(const void* w, const void* q, A...) { used(w, held[q]); }
template <class... A> static void fp4(const void* w, const void*, bool, float, const void* q, A...) { used(w, held[q]); }
template <class... A> static void two(const void* g, const void* u, const void* q, A...) { used(g, held[q]); used(u, held[q]); }
static const float* joined;
template <class... A> static void fused4(const void* g, const void* u, const void* q, const void*, const void*, std::nullptr_t, void* act, A...) { two(g, u, q); held[act] = joined; }
template <class... A> static void fused6(const void* g, const void* u, const void* q, const void*, std::nullptr_t, void* act, A...) { two(g, u, q); held[act] = joined; }
}
#define launch_gguf_quant_x_q8_g32 quant
#define launch_fp4_micro_dp4a fp4
#define launch_gguf_dp4a_q4_k one
#define launch_gguf_dp4a_q5_k one
#define launch_gguf_dp4a_q6_k one
#define launch_gguf_dp4a_q4_0 one
#define launch_gguf_dp4a_q8_0 one
#define launch_gguf_dp4a_iq4_nl one
#define launch_gguf_dp4a_q2_k one
#define launch_gguf_dp4a_q3_k one
#define launch_gguf_dp4a_q4_1 one
#define launch_gguf_dp4a_q5_0 one
#define launch_gguf_dp4a_q5_1 one
#define launch_gguf_dp4a_fused_gu_swiglu_q4_k fused4
#define launch_gguf_dp4a_fused_gu_swiglu_q6_k fused6
"""
CHECK = r"""
static int check() {
    static be_engine engine{};
    be_engine* e = &engine;
    static int8_t q8[1], act_q8[1];
    static float x[1], act[1];
    static char weights[3][3];
    e->d_xq8 = q8; e->d_act_q8 = act_q8; e->d_act = act;
    e->xq8_max_k = e->act_q8_max_k = 4096;
    e->info.top_k = e->info.num_experts = 3;
    bloodengine::spark::gguf_dp4a::joined = act;
    const MatKind kinds[] = {MAT_GGUF_Q4_K, MAT_GGUF_Q5_K, MAT_GGUF_Q6_K, MAT_GGUF_Q4_0, MAT_GGUF_Q8_0, MAT_GGUF_IQ4_NL, MAT_GGUF_Q3_K, MAT_FP4_MICRO};
    const char* names[] = {"Q4_K", "Q5_K", "Q6_K", "Q4_0", "Q8_0", "IQ4_NL", "Q3_K", "NVFP4"};
    int cases = 0, bad = 0;
    for (uint32_t act_kind : {0u, 1u}) for (int g = 0; g < 8; ++g) for (int u = 0; u < 8; ++u) for (int d = 0; d < 8; ++d) {
        CausalLayer L{};
        L.exp_gate.resize(3); L.exp_up.resize(3); L.exp_down.resize(3);
        for (int ex = 0; ex < 3; ++ex) {
            auto set = [&](BeMatrix& w, int part, int kind, uint32_t N, uint32_t K) {
                w.kind = kinds[kind]; w.N = N; w.K = K;
                w.d_w = reinterpret_cast<decltype(w.d_w)>(&weights[ex][part]);
            };
            set(L.exp_gate[ex], 0, g, 1024, 512); set(L.exp_up[ex], 1, u, 1024, 512); set(L.exp_down[ex], 2, d, 512, 1024);
        }
        const int32_t ids[] = {2, 0, 1};
        const float w[] = {.5f, .3f, .2f};
        e->mlp_act = act_kind;
        inputs.clear(); held.clear();
        experts(e, L, x, ids, w, 512);
        bool ok = inputs.size() == 9;
        for (auto& ex : weights) ok = ok && inputs[&ex[0]] == x && inputs[&ex[1]] == x && inputs[&ex[2]] == act;
        ++cases;
        if (!ok) { ++bad; if (g == u && u == d) fprintf(stderr, "%s, activation %u: an expert read the wrong input\n", names[g], act_kind); }
    }
    fprintf(stderr, "%d of %d type combinations wrong\n", bad, cases);
    // Qwen4's planar head scores one row with the unrounded input, so several rows of that head must do the same.
    for (bool keep : {false, true}) for (uint32_t rows : {1u, 2u, 3u, 16u, 17u}) for (bool exact : {false, true}) {
        BeMatrix w{};
        w.kind = MAT_FP4_MICRO; w.bits = 1; w.N = 512; w.K = 512; w.d_w = &weights[0][0]; w.keep_f32_x = keep;
        static float many[17 * 512], out[17 * 512];
        e->exact_prefill_parity = exact;
        held.clear();
        run_linear(e, w, many, out, rows, false);
        const bool rounded = !keep && (rows <= 16u || exact);
        if (held.empty() == rounded) { ++bad; fprintf(stderr, "NVFP4, %u rows, kept %d: wrong input\n", rows, keep); }
    }
    BeMatrix gone{};
    gone.keep_f32_x = true;
    gone.free_gpu();
    bad += gone.keep_f32_x;
    return bad != 0;
}
"""
qwen4 = (Path(__file__).resolve().parents[1] / "spark/spark_frontier_qwen4.cuh").read_text()
build = qwen4.index("if (planar_head.build(pl_desc")
assert build < qwen4.index("head_mat.keep_f32_x = true;", build) < qwen4.index("prewarm_specdec(e)", build)

with TemporaryDirectory() as directory:
    tmp = Path(directory)
    build_loader(tmp, extra=RECORD + source + CHECK, setup="return check();")
    run = subprocess.run([tmp / "loader", "none"], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr

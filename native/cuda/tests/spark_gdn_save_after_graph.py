#!/usr/bin/env python3
"""CPU regression test for gdn-save-after-graph in spark_engine.cu.

Extracts and compiles the real `forward_and_sample_slot` recorded-graph branches
and the real fail-closed `e->slot_recurrent_pos[slot] != seq` check from
`be_engine_save_prefix_verified_slot` in spark_engine.cu, proving:
  1. Recorded greedy slot graph steps advance `slot_recurrent_pos[slot]` so
     subsequent prefix saves on GDN/ShortConv recurrent models succeed.
  2. Recorded sampled/logits slot graph steps advance `slot_recurrent_pos[slot]`
     so subsequent prefix saves succeed.
  3. Recorded `decode_exec` steps in `be_engine_decode_step_greedy` advance
     `slot_recurrent_pos[0]` so subsequent saves succeed.
  4. Saving at a mismatched sequence length still fails closed (`BE_ERR_UNAVAILABLE`).

Before the fix, all three recorded-graph paths leave `slot_recurrent_pos`
stale because `forward_causal_internal` only updates it when `d_start_pos == nullptr`,
causing every GDN/ShortConv chat save after graph-decoded tokens to return BE_ERR_UNAVAILABLE.
"""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

REPO = Path(__file__).resolve().parents[3]
ENGINE = REPO / "native" / "cuda" / "spark" / "spark_engine.cu"


def extract_between(text: str, start_marker: str, end_marker: str) -> str:
    i = text.index(start_marker)
    j = text.index(end_marker, i)
    return text[i:j]


def main():
    src = ENGINE.read_text()

    # Extract real `spark_forward_and_sample_slot` verbatim
    slot_fn_hdr = "static bool spark_forward_and_sample_slot("
    slot_fn_i = src.index(slot_fn_hdr)
    slot_fn_end = src.index("\nextern \"C\" int32_t be_engine_match_and_restore_prefix_slot(", slot_fn_i)
    slot_fn = src[slot_fn_i:slot_fn_end]

    # Extract real `be_engine_decode_step_greedy` AR decode_exec launch block verbatim
    ar_anchor = src.index("    /* 3. CUDA-Graphed M=1 Greedy AR Decode")
    ar_i = src.index("        if (e->graph_ready) {", ar_anchor)
    ar_end = src.index("\n    } else {\n        if (!put_tokens(e, e->h_tok_pin, 1u))", ar_i)
    ar_block = src[ar_i:ar_end]

    # Extract real fail-closed check in `spark_save_delta_pool_slot`
    save_fn_i = src.index("static int32_t spark_save_delta_pool_slot(")
    save_check = extract_between(
        src[save_fn_i:],
        "    const bool has_rec = spark_has_recurrent_or_frontier_state(e);",
        "    const uint64_t tok_key =",
    )

    cpp = f'''
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>

using cudaError_t = int;
using cudaStream_t = void*;
using cudaGraph_t = void*;
using cudaGraphExec_t = void*;
static constexpr cudaError_t cudaSuccess = 0;
static constexpr int cudaStreamCaptureModeThreadLocal = 1;
static constexpr int cudaStreamCaptureModeGlobal = 0;
static constexpr int32_t BE_OK = 0;
static constexpr int32_t BE_ERR_UNAVAILABLE = -10;
static constexpr int32_t BE_ERR_DISPATCH_FAILED = -6;
static constexpr int32_t BE_ERR_COMM_FAILED = -7;

struct be_sampling_desc_v2_t {{
    float temperature = 0.0f;
}};

namespace bloodengine::spark::sampling {{
struct SparkGpuSampleResult {{
    int32_t sampled_token_id;
    float   sampled_logprob;
    uint32_t top_count;
    uint32_t surviving_candidates;
}};
}}

struct be_engine {{
    static constexpr uint32_t kMaxSparkBatchSlots = 128u;
    static constexpr uint32_t kMaxSlotGraphs = 16u;
    struct {{ uint32_t use_cuda_graph = 1u; uint32_t tp_world_size = 1u; }} opts;
    struct {{ uint32_t num_experts = 0u; uint32_t vocab_size = 16u; }} info;
    cudaStream_t stream = nullptr;
    int32_t d_tok_in_val = 0;
    int32_t* d_tok_in = &d_tok_in_val;
    int32_t h_pos_buf[4]{{}};
    int32_t* h_pos_pin = h_pos_buf;
    int32_t h_tok_buf[4]{{}};
    int32_t* h_tok_pin = h_tok_buf;
    int32_t d_pos_val = 0;
    int32_t* d_pos_dev = &d_pos_val;
    float d_logits_buf[16]{{}};
    float* d_logits = d_logits_buf;
    bool can_graph_decode = true;
    bool prof_enabled = false;
    uint32_t frontier_kind = 0u;
    bool strata_offload_active = false;
    bool cert_head_ready = false;
    bool need_all_logits = false;
    bool roce_fault = false;
    bool graph_ready = true;
    cudaGraph_t decode_graph = nullptr;
    cudaGraphExec_t decode_exec = reinterpret_cast<void*>(1);
    uint64_t cur_launches = 0;
    uint64_t graph_node_launches = 1;
    bool slot_greedy_graph_ready[kMaxSlotGraphs]{{}};
    cudaGraph_t slot_greedy_graphs[kMaxSlotGraphs]{{}};
    cudaGraphExec_t slot_greedy_execs[kMaxSlotGraphs]{{}};
    bool slot_logits_graph_ready[kMaxSlotGraphs]{{}};
    cudaGraph_t slot_logits_graphs[kMaxSlotGraphs]{{}};
    cudaGraphExec_t slot_logits_execs[kMaxSlotGraphs]{{}};
    uint32_t slot_recurrent_pos[kMaxSparkBatchSlots]{{}};
    bool has_gdn = true;
}};

static bool g_capturing = false;
static cudaError_t cudaStreamSynchronize(cudaStream_t) {{ return cudaSuccess; }}
static cudaError_t cudaStreamBeginCapture(cudaStream_t, int) {{ g_capturing = true; return cudaSuccess; }}
static cudaError_t cudaStreamEndCapture(cudaStream_t, cudaGraph_t* g) {{
    g_capturing = false;
    *g = reinterpret_cast<void*>(0x100);
    return cudaSuccess;
}}
static cudaError_t cudaGraphInstantiate(cudaGraphExec_t* ex, cudaGraph_t, void*, void*, size_t) {{
    *ex = reinterpret_cast<void*>(0x200);
    return cudaSuccess;
}}
static cudaError_t cudaGraphDestroy(cudaGraph_t) {{ return cudaSuccess; }}
static cudaError_t cudaGraphLaunch(cudaGraphExec_t, cudaStream_t) {{ return cudaSuccess; }}

static bool w26d_samp_graph_enabled() {{ return true; }}
static bool sampling_is_unconstrained_greedy(const be_sampling_desc_v2_t* s) {{
    return !s || s->temperature <= 0.0f;
}}
static bool put_position(be_engine* e, const int32_t* p) {{ e->d_pos_val = *p; return true; }}
static bool put_tokens(be_engine* e, const int32_t* t, uint32_t) {{ e->d_tok_in_val = *t; return true; }}
static bool get_tokens(be_engine*, int32_t* out, uint32_t) {{ *out = 5; return true; }}
static bool check_roce_synced(be_engine*, const char*) {{ return true; }}
static bool spark_has_recurrent_or_frontier_state(const be_engine* e) {{ return e->has_gdn; }}
static void spark_sample_logits_host(
    const float*, uint32_t, const be_sampling_desc_v2_t*,
    const int32_t*, uint32_t, uint64_t,
    bloodengine::spark::sampling::SparkGpuSampleResult* out)
{{
    out->sampled_token_id = 6;
    out->surviving_candidates = 1u;
}}
static bool spark_write_caller_logprobs(
    const be_sampling_desc_v2_t*, const bloodengine::spark::sampling::SparkGpuSampleResult&, uint32_t)
{{
    return true;
}}

/* Real spark_engine.cu invariant: forward_causal_internal updates slot_recurrent_pos
 * ONLY when d_start_pos == nullptr (eager host-position path), never during graph capture. */
static bool forward_causal_internal(
    be_engine* e, const int32_t*, uint32_t M, uint32_t start_pos,
    const int32_t* d_start_pos, uint32_t slot, bool, bool = false, const int32_t* = nullptr)
{{
    if (!d_start_pos && slot < be_engine::kMaxSparkBatchSlots) {{
        e->slot_recurrent_pos[slot] = start_pos + M;
    }}
    return true;
}}

{slot_fn}

static int32_t check_save_gate(const be_engine* e, uint32_t slot, uint32_t seq) {{
{save_check}
    return BE_OK;
}}

static int32_t run_ar_decode_graph_step(be_engine* e, int32_t cur_token, uint32_t pos) {{
    e->h_tok_pin[0] = cur_token;
    e->h_pos_pin[0] = static_cast<int32_t>(pos);
    // Avoid unused label/branch warnings in extracted block by setting graph_ready=true before entry.
{ar_block}
    return BE_OK;
}}

int main() {{
    be_engine e{{}};
    const uint32_t slot = 3u;

    /* 1. Prefill 8 tokens eagerly -> slot_recurrent_pos[3] == 8 -> save at 8 passes. */
    assert(forward_causal_internal(&e, e.d_tok_in, 8u, 0u, nullptr, slot, true));
    assert(check_save_gate(&e, slot, 8u) == BE_OK);

    /* 2. Run 3 recorded greedy slot graph steps (pos = 8, 9, 10 -> seq = 9, 10, 11). */
    be_sampling_desc_v2_t greedy{{0.0f}};
    bloodengine::spark::sampling::SparkGpuSampleResult res{{}};
    for (uint32_t p = 8u; p < 11u; ++p) {{
        assert(spark_forward_and_sample_slot(&e, slot, e.d_tok_in, nullptr, 1u, p, false, &greedy, nullptr, 0u, p, &res, true));
        assert(e.slot_greedy_graph_ready[slot]);
        const int32_t rc = check_save_gate(&e, slot, p + 1u);
        if (rc != BE_OK) {{
            std::fprintf(stderr, "FAIL greedy slot graph: pos=%u -> slot_recurrent_pos[%u]=%u, save(seq=%u) rc=%d\\n",
                         p, slot, e.slot_recurrent_pos[slot], p + 1u, rc);
            return 1;
        }}
    }}

    /* 3. Run 3 recorded sampled/logits slot graph steps (pos = 11, 12, 13 -> seq = 12, 13, 14). */
    be_sampling_desc_v2_t sampled{{0.7f}};
    for (uint32_t p = 11u; p < 14u; ++p) {{
        assert(spark_forward_and_sample_slot(&e, slot, e.d_tok_in, nullptr, 1u, p, false, &sampled, nullptr, 0u, p, &res, true));
        assert(e.slot_logits_graph_ready[slot]);
        const int32_t rc = check_save_gate(&e, slot, p + 1u);
        if (rc != BE_OK) {{
            std::fprintf(stderr, "FAIL sampled slot graph: pos=%u -> slot_recurrent_pos[%u]=%u, save(seq=%u) rc=%d\\n",
                         p, slot, e.slot_recurrent_pos[slot], p + 1u, rc);
            return 2;
        }}
    }}

    /* 4. Mismatched seq still fails closed. */
    assert(check_save_gate(&e, slot, 13u) == BE_ERR_UNAVAILABLE);

    /* 5. Recorded decode_exec AR step in be_engine_decode_step_greedy advances slot_recurrent_pos[0]. */
    e.slot_recurrent_pos[0] = 20u;
    assert(run_ar_decode_graph_step(&e, 7, 20u) == BE_OK);
    if (check_save_gate(&e, 0u, 21u) != BE_OK) {{
        std::fprintf(stderr, "FAIL AR decode_exec graph: pos=20 -> slot_recurrent_pos[0]=%u, expected 21\\n",
                     e.slot_recurrent_pos[0]);
        return 3;
    }}

    std::printf("PASS spark_gdn_save_after_graph: greedy slot graph + sampled slot graph + AR decode_exec all track slot_recurrent_pos\\n");
    return 0;
}}
'''
    with TemporaryDirectory() as tmp:
        p = Path(tmp)
        f = p / "test_gdn_save.cpp"
        exe = p / "test_gdn_save"
        f.write_text(cpp)
        subprocess.run(["c++", "-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                        "-Wno-unused-function", "-Wno-unused-parameter",
                        str(f), "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    main()

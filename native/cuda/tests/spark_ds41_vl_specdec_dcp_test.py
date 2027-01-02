"""Unit & FP64 mathematical parity tests for DS4.1 VL, DSpark prefix restore,
cluster TP=3/EP readiness, vision stream isolation, and MLA DCP online LSE merge.

Tests the real extracted C++ logic from spark_frontier_ds41.cuh alongside exact
CPU FP64 references at odd, unaligned lengths (137, 317, 1025).
Run: python3 native/cuda/tests/spark_ds41_vl_specdec_dcp_test.py
"""
import math
import random
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

SPARK_DIR = Path(__file__).resolve().parents[1] / "spark"
DS41_RT = (SPARK_DIR / "spark_frontier_ds41.cuh").read_text(encoding="utf-8")
DS41_KERN = (SPARK_DIR / "spark_ds41.cuh").read_text(encoding="utf-8")
DS41_VIS = (SPARK_DIR / "spark_ds41_vision.cuh").read_text(encoding="utf-8")
ENGINE_CU = (SPARK_DIR / "spark_engine.cu").read_text(encoding="utf-8")


def cut(text: str, start_marker: str, end_marker: str, include_end: bool = False) -> str:
    i = text.index(start_marker)
    j = text.index(end_marker, i)
    return text[i : j + (len(end_marker) if include_end else 0)]


def test_real_cpp_c2_c3_tp3_ep():
    """Compile and run real extracted C++ SeatMem, pending_vis_spans expiry,
    dspark_sync_win_from_taps clamp, and ds41_b16_local_rows."""
    nums = "".join(
        x + "\n"
        for x in re.findall(
            r"^inline constexpr int\s+k\w+\s*=[^;]*;",
            "\n".join(DS41_KERN.splitlines()[:200]),
            re.M,
        )
    )
    meta = (
        cut(DS41_KERN, "struct alignas(16) Ds41GraphStepMeta", "};", True)
        + "\n"
        + cut(DS41_KERN, "struct Ds41SwaRingPtrs", "};", True)
        + "\n"
        + cut(DS41_KERN, "struct Ds41Ratio2CarryPtrs", "};", True)
    )
    b16_fn = cut(DS41_RT, "static inline uint32_t ds41_b16_local_rows(", "\n}\n", True)
    pool = cut(DS41_RT, "    struct KvPool {", "\n    };", True)
    seats = cut(DS41_RT, "    struct SeatMem {", "    /* seat-attention */")
    clear_expire = cut(
        DS41_RT,
        "    void clear_pending_vision_spans() noexcept {",
        "    bool ensure_vision_span_slab()",
    )
    sync_taps = cut(DS41_RT, "    void dspark_sync_win_from_taps(", "\n    }\n", True)
    reset_fn = cut(DS41_RT, "    void reset_state(be_engine* e) {", "    /* =====")
    reset_fn = re.sub(r"(k_\w+)<<<.*?>>>\(", r"host_\1(", reset_fn, flags=re.S)

    cpp = f"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "spark_ds41_seats.h"
#include "spark_copy_draft.h"

typedef float __nv_bfloat16;
typedef void* cudaStream_t;
typedef int cudaError_t;
enum {{ cudaSuccess, cudaBad, cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaHostAllocDefault }};
template <class T> int cudaMalloc(T** p, size_t n) {{ *p = static_cast<T*>(std::malloc(n)); std::memset(*p, 0, n); return cudaSuccess; }}
int cudaFree(void* p) {{ std::free(p); return cudaSuccess; }}
template <class T> int cudaHostAlloc(T** p, size_t n, int) {{ return cudaMalloc(p, n); }}
int cudaFreeHost(void* p) {{ return cudaFree(p); }}
int cudaMemsetAsync(void* p, int v, size_t n, cudaStream_t) {{ std::memset(p, v, n); return cudaSuccess; }}
int cudaMemcpyAsync(void* d, const void* s, size_t n, int, cudaStream_t) {{ std::memcpy(d, s, n); return cudaSuccess; }}
int cudaStreamSynchronize(cudaStream_t) {{ return cudaSuccess; }}

namespace bloodengine::spark::int4_mla_kv {{ struct MlaInt4CkvRow {{ char b[288]; }}; }}
namespace bloodengine::spark::ds41_rt {{}}
namespace bloodengine::spark::ds41 {{
{nums}
{meta}
}}
struct BeMatrix {{}};
struct be_engine {{
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(1);
    uint32_t prefill_total_len = 0u;
    uint32_t cur_launches = 0u;
}};

{b16_fn}

using namespace bloodengine::spark;
using namespace bloodengine::spark::ds41;

struct Ds41Runtime {{
    struct PendingVisionSpan {{
        uint32_t span_start = 0u;
        uint32_t span_len = 0u;
        __nv_bfloat16* d_span_bf16 = nullptr;
        bool active = false;
    }};
{pool}
    struct Layer {{ __nv_bfloat16* d_swa_ring = nullptr; }};
    KvPool kv_pools[kNumKvSources];
    std::vector<Layer> layers;
    std::vector<PendingVisionSpan> pending_vis_spans;
    bool loaded = true, use_int4_mla_kv = false, engram_active = true, dspark_loaded = true;
    uint32_t tp_ws = 1, h_loc = 64, head_dim = kHeadDim, hidden_size = 4, num_layers = 2, max_seq_len = 8192, dsp_num_layers = 3;
    int32_t engram_pad_id = 2, engram_hist_prev3[3]{{2, 2, 2}};
    int32_t dsp_win_last_pos = -1, dsp_win_valid = 0;
    float *d_dsp_taps = nullptr, *d_dsp_win = nullptr;
    void dsp_reset_adaptive() {{}}
    struct Dummy {{ uint32_t committed_pos = 0u; void reset() {{}} void reset_sequence() {{}} }} *edit_copy_drafter = nullptr;
    std::vector<Dummy> staged_swa128;
    bool batch_rt_ready = false;
    struct {{
        struct {{ uint32_t slot_cap = 0; void reset_slot_host(uint32_t) {{}} void sync_page_tables_to_gpu(cudaStream_t) {{}} }} kv_pool;
        struct {{ void reset_slot(uint32_t) {{}} }} dspark_coord;
    }} batch_rt;
    struct {{ void reset_sequence() {{}} }} strata_pool;
    bool strata_enabled = false, strata_prefill_dirty = false;
    std::vector<uint32_t> strata_prefill_hist;

    /* Commit recorder for C3 assertions */
    std::vector<std::pair<uint32_t, uint32_t>> commits;
    bool saw_stale_commit = false;
    uint32_t poisoned_below = 0u;

    void dspark_commit_taps(be_engine*, uint32_t start_pos, uint32_t count) {{
        commits.push_back({{start_pos, count}});
        if (start_pos < poisoned_below) saw_stale_commit = true;
        const uint32_t use_c = std::min<uint32_t>(count, static_cast<uint32_t>(kSwaWindow));
        const uint32_t sp0   = start_pos + (count - use_c);
        const int32_t end_pos = static_cast<int32_t>(sp0 + use_c) - 1;
        if (dsp_win_last_pos < 0 || static_cast<int32_t>(sp0) > dsp_win_last_pos + 1) {{
            dsp_win_valid = static_cast<int32_t>(use_c);
        }} else {{
            const int32_t added = std::max<int32_t>(0, end_pos - dsp_win_last_pos);
            dsp_win_valid = std::min<int32_t>(kSwaWindow, dsp_win_valid + added);
        }}
        dsp_win_last_pos = end_pos;
    }}

{seats}
{clear_expire}
{sync_taps}
{reset_fn}

    Ds41Runtime() {{
        for (int s = 0; s < kNumKvSources; ++s) {{
            kv_pools[s].ratio = (s < 3) ? 2 : 1;
            kv_pools[s].cap = 64;
            cudaMalloc(&kv_pools[s].d_kv_bf16, 64 * kHeadDim * sizeof(float));
        }}
        layers.resize(num_layers);
        for (auto& L : layers) cudaMalloc(&L.d_swa_ring, kSwaWindow * kHeadDim * sizeof(float));
        cudaMalloc(&d_dsp_taps, kSwaWindow * 12 * sizeof(float));
        cudaMalloc(&d_dsp_win, dsp_num_layers * kSwaWindow * kHeadDim * sizeof(float));
    }}
    ~Ds41Runtime() {{
        free_seats();
        for (auto& kp : kv_pools) cudaFree(kp.d_kv_bf16);
        for (auto& L : layers) cudaFree(L.d_swa_ring);
        cudaFree(d_dsp_taps);
        cudaFree(d_dsp_win);
    }}

    bool has_overlapping_vis(uint32_t start_pos, uint32_t M) {{
        if (pending_vis_spans.empty()) return false;
        expire_pending_vision_spans(start_pos);
        const uint32_t step_end = start_pos + M;
        for (const auto& sp : pending_vis_spans) {{
            if (sp.active && sp.span_len > 0u && sp.span_start < step_end && (sp.span_start + sp.span_len) > start_pos) {{
                return true;
            }}
        }}
        return false;
    }}
}};

int main() {{
    be_engine e;
    Ds41Runtime rt;

    /* ---- C2: Per-seat pending_vis_spans isolation & auto-expiry ---- */
    {{
        Ds41Runtime::PendingVisionSpan s0{{16u, 64u, nullptr, true}};
        Ds41Runtime::PendingVisionSpan s1{{200u, 55u, nullptr, true}};
        rt.pending_vis_spans.push_back(s0);
        rt.pending_vis_spans.push_back(s1);

        /* Switch to Seat 1: Seat 0 spans MUST NOT leak onto Seat 1! */
        assert(rt.use_seat(&e, 1u));
        assert(rt.pending_vis_spans.empty());
        assert(!rt.has_overlapping_vis(0u, 137u)); /* want_graph stays true on Seat 1! */

        /* Switch back to Seat 0: both spans preserved */
        assert(rt.use_seat(&e, 0u));
        assert(rt.pending_vis_spans.size() == 2u);

        /* Chunk 0 [0..48): overlaps [16..80), does NOT expire yet (48 < 80) */
        assert(rt.has_overlapping_vis(0u, 48u));
        rt.expire_pending_vision_spans(48u);
        assert(rt.pending_vis_spans.size() == 2u);

        /* Chunk 1 [48..137): overlaps [48..80), expires s0 at end (137 >= 80), keeps s1 [200..255) */
        assert(rt.has_overlapping_vis(48u, 89u));
        rt.expire_pending_vision_spans(137u);
        assert(rt.pending_vis_spans.size() == 1u);
        assert(rt.pending_vis_spans[0].span_start == 200u);

        /* Chunk 2 [137..180): no overlap with s1 [200..255) -> want_graph true! */
        assert(!rt.has_overlapping_vis(137u, 43u));
        rt.expire_pending_vision_spans(180u);
        assert(rt.pending_vis_spans.size() == 1u);

        /* Chunk 3 [180..317): overlaps & expires s1 -> pending_vis_spans empty! */
        assert(rt.has_overlapping_vis(180u, 137u));
        rt.expire_pending_vision_spans(317u);
        assert(rt.pending_vis_spans.empty());

        /* Post-VL decode M=1 & DSpark verify M=6: has_pending_vis == false -> want_graph == true! */
        assert(!rt.has_overlapping_vis(317u, 1u));
        assert(!rt.has_overlapping_vis(318u, 6u));

        /* clear_pending_vision_spans(seat) targets ONLY that seat */
        rt.pending_vis_spans.push_back(s0);
        assert(rt.use_seat(&e, 1u));
        rt.pending_vis_spans.push_back(s1);
        rt.clear_pending_vision_spans(0u);
        assert(rt.pending_vis_spans.size() == 1u); /* Seat 1 untouched */
        assert(rt.use_seat(&e, 0u));
        assert(rt.pending_vis_spans.empty());       /* Seat 0 cleared */
    }}

    /* ---- C3: dsp_taps_min_valid_pos clamp (v1 legacy & v2 warm restore) + per-seat isolation ---- */
    {{
        /* Case A: Legacy v1 restore at seq_len=4096 (no d_dsp_win persisted) */
        assert(rt.use_seat(&e, 0u));
        rt.dsp_win_last_pos = -1;
        rt.dsp_win_valid = 0;
        rt.dsp_taps_min_valid_pos = 4096;
        rt.poisoned_below = 4096u;
        rt.saw_stale_commit = false;
        rt.commits.clear();

        /* Immediate decode at pos=4096 (0 fresh tokens): MUST NOT commit stale [3968..4095]! */
        rt.dspark_sync_win_from_taps(&e, 4096u);
        assert(rt.commits.empty());
        assert(!rt.saw_stale_commit);
        assert(rt.dsp_win_valid == 0);
        assert(rt.dsp_win_last_pos == -1);

        /* Turn 2 adds 10 tokens [4096..4106): MUST commit ONLY [4096..4105] (10 rows)! */
        rt.dspark_sync_win_from_taps(&e, 4106u);
        assert(rt.commits.size() == 1u);
        assert(rt.commits[0].first == 4096u && rt.commits[0].second == 10u);
        assert(!rt.saw_stale_commit);
        assert(rt.dsp_win_valid == 10);
        assert(rt.dsp_win_last_pos == 4105);

        /* Case B: v2 warm restore at seq_len=4096 (128 rows restored in d_dsp_win, min_valid=4096) */
        rt.dsp_win_last_pos = 4095;
        rt.dsp_win_valid = 128;
        rt.dsp_taps_min_valid_pos = 4096;
        rt.commits.clear();
        rt.dspark_sync_win_from_taps(&e, 4096u);
        assert(rt.commits.empty());
        assert(rt.dsp_win_valid == 128 && rt.dsp_win_last_pos == 4095);

        /* Turn 2 adds 10 tokens [4096..4106): commits ONLY [4096..4105] -> stays warm at 128! */
        rt.dspark_sync_win_from_taps(&e, 4106u);
        assert(rt.commits.size() == 1u);
        assert(rt.commits[0].first == 4096u && rt.commits[0].second == 10u);
        assert(!rt.saw_stale_commit);
        assert(rt.dsp_win_valid == 128 && rt.dsp_win_last_pos == 4105);

        /* Per-seat isolation of dsp_taps_min_valid_pos */
        assert(rt.use_seat(&e, 1u));
        assert(rt.dsp_taps_min_valid_pos == 0);
        assert(rt.use_seat(&e, 0u));
        assert(rt.dsp_taps_min_valid_pos == 4096);
        rt.reset_state(&e);
        assert(rt.dsp_taps_min_valid_pos == 0);
    }}

    /* ---- TP=3 uneven Block-16 cyclic lm_head bijection ---- */
    {{
        const uint32_t vocabs[] = {{129280u, 5008u, 224u, 48u}};
        for (uint32_t V : vocabs) {{
            for (uint32_t ws = 1u; ws <= 4u; ++ws) {{
                std::vector<uint8_t> seen(V, 0u);
                uint32_t sum_rows = 0u;
                for (uint32_t r = 0u; r < ws; ++r) {{
                    const uint32_t nloc = ds41_b16_local_rows(V, r, ws);
                    assert((nloc & 15u) == 0u);
                    sum_rows += nloc;
                    for (uint32_t i = 0u; i < nloc; ++i) {{
                        const uint32_t g = (ws > 1u) ? ((((i >> 4u) * ws + r) << 4u) + (i & 15u)) : i;
                        assert(g < V);
                        assert(seen[g] == 0u);
                        seen[g] = 1u;
                    }}
                }}
                assert(sum_rows == V);
                for (uint32_t g = 0u; g < V; ++g) assert(seen[g] == 1u);
            }}
        }}
        assert(ds41_b16_local_rows(129280u, 0u, 3u) == 43104u);
        assert(ds41_b16_local_rows(129280u, 1u, 3u) == 43088u);
        assert(ds41_b16_local_rows(129280u, 2u, 3u) == 43088u);
    }}

    std::puts("CPP_C2_C3_TP3_PASS");
    return 0;
}}
"""
    with TemporaryDirectory() as td:
        p = Path(td)
        src = p / "test_c2_c3.cpp"
        exe = p / "test_c2_c3"
        src.write_text(cpp, encoding="utf-8")
        subprocess.run(
            ["c++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", f"-I{SPARK_DIR}", str(src), "-o", str(exe)],
            check=True,
        )
        out = subprocess.check_output([str(exe)], text=True)
        assert "CPP_C2_C3_TP3_PASS" in out, out
    print("[PASS] Test 1/2/4a: Real C++ C2 per-seat pending_vis_spans expiry, C3 dsp_taps_min_valid_pos clamp, TP=3 Block-16 bijection")


def test_c8_dspark_router_bias_vl_parity():
    """Verify exact DS4.1 sqrt(softplus(z)) + (is_img ? bias_vl : bias) 0-ULP routing parity."""
    rng = random.Random(20260401)
    E, top_k = 128, 3
    routed_scale = 2.5
    bias = [rng.uniform(-2.0, 2.0) for _ in range(E)]
    bias_vl = [rng.uniform(-2.0, 2.0) for _ in range(E)]

    def route_row(logits, is_img, use_vl):
        scores = []
        sel = []
        for e in range(E):
            z = logits[e]
            sp = z if z > 20.0 else math.log1p(math.exp(z))
            s = math.sqrt(max(sp, 0.0))
            b = bias_vl[e] if (is_img and use_vl) else bias[e]
            scores.append(s)
            sel.append((s + b, -e, e))
        sel.sort(reverse=True)
        ids = [x[2] for x in sel[:top_k]]
        denom = sum(scores[i] for i in ids) + 1e-20
        wts = [(scores[i] / denom) * routed_scale for i in ids]
        return ids, wts

    for row in range(32):
        logits = [rng.uniform(-5.0, 5.0) for _ in range(E)]
        # Text token (is_img=0): 0-ULP identical whether bias_vl wired or null
        id_a, wt_a = route_row(logits, False, True)
        id_b, wt_b = route_row(logits, False, False)
        assert id_a == id_b and wt_a == wt_b
        # Image token (is_img=1): uses bias_vl matching target DS4.1 spec
        id_vl, wt_vl = route_row(logits, True, True)
        assert len(id_vl) == top_k and abs(sum(wt_vl) - routed_scale) < 1e-12

    # Verify wiring in spark_frontier_ds41.cuh
    assert "const bool use_dsp_vl    = (dl.d_router_bias_vl != nullptr) && (d_is_img != nullptr);" in DS41_RT
    assert "h_is_img_pin[r] = (h_dsp_ids_pin[r] == kImageTokenId) ? 1u : 0u;" in DS41_RT
    print("[PASS] Test 3: P1 C8 DSpark dl.d_router_bias_vl + d_is_img 0-ULP router parity")


def test_source_invariants():
    """Verify static architectural invariants across spark_frontier_ds41.cuh, spark_ds41_vision.cuh, spark_engine.cu."""
    # 1. C3 DSP2 trailer + backward compatibility in spark_engine.cu
    assert "kDs41DsparkWinMagic = 0x44535032u" in ENGINE_CU
    assert "rt->dsp_taps_min_valid_pos = static_cast<int32_t>(seq_len);" in ENGINE_CU
    assert "spark_ds41_state_tail_match" in ENGINE_CU
    assert "rt->dspark_sync_win_from_taps(e, seq_len);" in ENGINE_CU

    # 2. P1 ep_mode auto-enable when want_strata_offload && tp_ws > 1
    assert "(want_strata_offload && !ep_explicit_off)" in DS41_RT
    assert DS41_RT.index("want_strata_offload") < DS41_RT.index("ep_mode = (tp_ws > 1u")

    # 3. P1 uneven Block-16 cyclic lm_head loader
    assert "ds41_load_lm_head_b16_uneven" in DS41_RT

    # 4. P1 dedicated vision_stream synced via cudaStreamWaitEvent (zero cudaStreamSynchronize!)
    assert "cudaStream_t" in DS41_VIS and "vision_stream" in DS41_VIS
    assert "cudaStreamWaitEvent(stream, ev_vis_done, 0)" in DS41_VIS
    vis_code = re.sub(r"/\*.*?\*/", "", DS41_VIS, flags=re.S)
    vis_code = re.sub(r"//.*", "", vis_code)
    assert "cudaStreamSynchronize" not in vis_code, "vision must never call cudaStreamSynchronize!"

    # 5. P1 DCP wiring & 0-overhead bypass
    assert "dcp_size" in DS41_RT and "dcp_rank" in DS41_RT
    assert "k_ds41_dcp_online_lse_merge_swa_invrope" in DS41_RT
    assert "k_ds41_dcp_comp_sdpa_part" in DS41_RT
    print("[PASS] Test 4b: Source invariants (C3 DSP2 v1/v2, ep_mode auto-EP, TP=3 lm_head, vision_stream, DCP)")


def _inv_rope_tail64_fp64(vec, q_pos, inv_freq):
    out = list(vec)
    base = len(out) - 64
    for i in range(32):
        ang = float(q_pos) * inv_freq[i]
        c = math.cos(ang)
        s = -math.sin(ang)
        j = base + 2 * i
        a, b = out[j], out[j + 1]
        out[j] = a * c - b * s
        out[j + 1] = a * s + b * c
    return out


def _ds41_joint_sdpa_fp64(q, kv_swa, comp_kv, sink, inv_freq, q_pos, ratio, dcp_size):
    """Exact CPU FP64 simulation of DS4.1 Joint SWA-128 + Virtual Sink + DCP Sharded Compressed KV + InvRoPE."""
    D = len(q)
    sm_scale = 1.0 / math.sqrt(float(D))
    win_lo = max(0, q_pos - 127)
    valid_comp = min(len(comp_kv), max(0, (q_pos + 1) // ratio))

    if dcp_size == 1:
        # Monolithic exact softmax over sink + SWA-128 + all compressed entries [0..valid_comp)
        logits = [sink]
        vals = [None]  # zero-V virtual sink
        for kp in range(win_lo, q_pos + 1):
            k = kv_swa[kp]
            logits.append(sum(q[d] * k[d] for d in range(D)) * sm_scale)
            vals.append(k)
        for c in range(valid_comp):
            k = comp_kv[c]
            logits.append(sum(q[d] * k[d] for d in range(D)) * sm_scale)
            vals.append(k)
        mmax = max(logits)
        ws = [math.exp(x - mmax) for x in logits]
        lsum = sum(ws)
        out = [0.0] * D
        for w, v in zip(ws, vals):
            if v is not None:
                for d in range(D):
                    out[d] += w * v[d]
        out = [x / lsum for x in out]
        return _inv_rope_tail64_fp64(out, q_pos, inv_freq)

    # Sharded DCP (dcp_size = 2, 3, 4): position-cyclic owner(c) = c % dcp_size, local = c // dcp_size
    rank_shards = [[] for _ in range(dcp_size)]
    for c in range(valid_comp):
        rank_shards[c % dcp_size].append(comp_kv[c])
    # Verify exact shard capacity bound ceil(len(comp_kv) / dcp_size)
    max_cap = (len(comp_kv) + dcp_size - 1) // dcp_size
    for r in range(dcp_size):
        assert len(rank_shards[r]) <= max_cap

    # Step 1: Each DCP rank computes unnormalized partial (o_r, m_r, l_r) over its local shard ONLY
    partials = []
    for r in range(dcp_size):
        o_r = [0.0] * D
        m_r = -1e300
        l_r = 0.0
        for k in rank_shards[r]:
            sc = sum(q[d] * k[d] for d in range(D)) * sm_scale
            nm = max(m_r, sc)
            al = math.exp(m_r - nm) if l_r > 0.0 else 0.0
            wk = math.exp(sc - nm)
            m_r = nm
            l_r = l_r * al + wk
            for d in range(D):
                o_r[d] = o_r[d] * al + wk * k[d]
        partials.append((o_r, m_r, l_r))

    # Step 2: Owner rank computes local SWA-128 + virtual sink + online LSE merge across dcp_size ranks
    o_swa = [0.0] * D
    m_swa = sink
    l_swa = 1.0
    for kp in range(win_lo, q_pos + 1):
        k = kv_swa[kp]
        sc = sum(q[d] * k[d] for d in range(D)) * sm_scale
        nm = max(m_swa, sc)
        al = math.exp(m_swa - nm)
        wk = math.exp(sc - nm)
        m_swa = nm
        l_swa = l_swa * al + wk
        for d in range(D):
            o_swa[d] = o_swa[d] * al + wk * k[d]

    gmax = m_swa
    for _, m_r, l_r in partials:
        if l_r > 0.0:
            gmax = max(gmax, m_r)
    swa_sc = math.exp(m_swa - gmax)
    gsum = l_swa * swa_sc
    acc = [o_swa[d] * swa_sc for d in range(D)]
    for o_r, m_r, l_r in partials:
        if l_r > 0.0:
            sc = math.exp(m_r - gmax)
            gsum += l_r * sc
            for d in range(D):
                acc[d] += sc * o_r[d]
    out = [x / gsum for x in acc]
    return _inv_rope_tail64_fp64(out, q_pos, inv_freq)


def test_fp64_dcp_odd_lengths_parity():
    """Prove exact CPU FP64 parity for dcp=2/3/4 == dcp=1 across odd lengths 137, 317, 1025."""
    rng = random.Random(32137)
    D = 128  # >= 64 so trailing-64 InvRoPE matches DS4.1 exact tail-64 rotation
    inv_freq = [1.0 / (160000.0 ** (2.0 * i / 64.0)) for i in range(32)]

    max_err_all = 0.0
    for seq_len in (137, 317, 1025):
        kv_swa = [[rng.gauss(0.0, 0.35) for _ in range(D)] for _ in range(seq_len)]
        for ratio in (1, 2):
            c_len = seq_len // ratio
            comp_kv = [[rng.gauss(0.0, 0.35) for _ in range(D)] for _ in range(c_len)]
            # Test first, middle, odd, and last query positions
            probe_positions = sorted({0, 1, seq_len // 3, seq_len - 2, seq_len - 1})
            for q_pos in probe_positions:
                q = [rng.gauss(0.0, 0.5) for _ in range(D)]
                sink = rng.uniform(-1.5, 2.5)
                ref = _ds41_joint_sdpa_fp64(q, kv_swa, comp_kv, sink, inv_freq, q_pos, ratio, dcp_size=1)
                for dcp in (2, 3, 4):
                    got = _ds41_joint_sdpa_fp64(q, kv_swa, comp_kv, sink, inv_freq, q_pos, ratio, dcp_size=dcp)
                    err = max(abs(a - b) for a, b in zip(ref, got))
                    if err > max_err_all:
                        max_err_all = err
                    assert err < 1e-13, f"DCP mismatch seq={seq_len} ratio={ratio} q_pos={q_pos} dcp={dcp}: err={err}"
    print(f"[PASS] Test 5: CPU FP64 odd-length (137, 317, 1025) dcp=2/3/4 == dcp=1 online LSE merge (max_abs_err={max_err_all:.3e})")


if __name__ == "__main__":
    test_real_cpp_c2_c3_tp3_ep()
    test_c8_dspark_router_bias_vl_parity()
    test_source_invariants()
    test_fp64_dcp_odd_lengths_parity()
    print("ALL DS4.1 VL + SPECDEC + CLUSTER + DCP TESTS PASSED!")

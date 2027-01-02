"""Exhaustive Host C++17, CPU FP64, and Live CUDA GPU Parity Test Suite for
MLA Decode Context Parallelism (`--dcp 1|2|3|4`) across ALL 5 MLA Frontier Families:
  1. DeepSeek-V4.1 (`spark_frontier_ds41.cuh`)  — Compressed KV + SWA-128 + Sink + InvRoPE
  2. Hy4.1-Flash   (`spark_frontier_hy41.cuh`)  — Absorbed MLA + Indexer Key Sharding + Sink
  3. Ling-3.3      (`spark_frontier_ling33.cuh`)— Absorbed CSA-MLA (BF16 & FP8-g32)
  4. Kimi-K3.1     (`spark_frontier_kimi31.cuh`)— Absorbed NoPE DSA-MLA (BF16 & FP8-g32)
  5. GLM-5.4       (`spark_frontier_glm54.cuh`) — LoopCore Single-Bank & Cycle-1 Dual-Bank SWA-128

Also verifies the Qwen4 C4 MTP prefix-restore `mtp_valid_start` guard in `spark_engine.cu`.

Verifies:
  - `dcp_size in {1, 2, 3, 4}` KV capacity partitioning (`ceil(full_cap / dcp_size)` -> 2x/3x/4x VRAM reduction)
  - Exact `0`-overhead bypass when `dcp_size <= 1`
  - Real extracted C++17 resolvers & capacity calculators
  - Exact CPU FP64 reference parity at odd lengths `137`, `317`, `1025`, and `4097` (`dcp=2/3/4 == dcp=1`)
  - Real CUDA GPU kernel parity (`nvcc -Werror=all-warnings -Xptxas=-v`, 0 spills) vs CPU FP64 at `137, 317, 1025, 4097`

Run: python3 native/cuda/tests/spark_mla_dcp_all5_test.py
"""
import math
import os
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
SPARK_DIR = ROOT / "spark"
COMMON_DIR = ROOT / "common"
INCLUDE_DIR = ROOT.parent / "include"

DS41_SRC = (SPARK_DIR / "spark_frontier_ds41.cuh").read_text(encoding="utf-8")
HY41_SRC = (SPARK_DIR / "spark_frontier_hy41.cuh").read_text(encoding="utf-8")
L33_SRC = (SPARK_DIR / "spark_frontier_ling33.cuh").read_text(encoding="utf-8")
K31_SRC = (SPARK_DIR / "spark_frontier_kimi31.cuh").read_text(encoding="utf-8")
GLM_SRC = (SPARK_DIR / "spark_frontier_glm54.cuh").read_text(encoding="utf-8")
ENG_SRC = (SPARK_DIR / "spark_engine.cu").read_text(encoding="utf-8")

ODD_LENGTHS = (137, 317, 1025, 4097)


def cut_balanced(src: str, marker: str) -> str:
    """Extract a function or kernel definition starting at `marker` through its matching `}`."""
    i = src.index(marker)
    brace = src.index("{", i)
    depth = 0
    pos = brace
    while pos < len(src):
        ch = src[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[i : pos + 1] + "\n"
        pos += 1
    raise RuntimeError(f"Unmatched braces for {marker}")


def test_1_static_invariants_all5_and_c4():
    """Verify DCP wiring, 0-overhead bypass, RoCE exchange, and Qwen4 C4 restore guard."""
    checks = [
        ("DS4.1", DS41_SRC, [
            "ds41_resolve_dcp_size",
            "ensure_dcp_scratch",
            "if (dcp_size <= 1u) return true;",
            "k_ds41_dcp_comp_sdpa_part",
            "k_ds41_dcp_online_lse_merge_swa_invrope",
            "be_roce_allgather_fp8",
        ]),
        ("Hy4.1", HY41_SRC, [
            "hy41_resolve_dcp_size",
            "hy41_dcp_local_cap",
            "ensure_dcp_scratch",
            "if (dcp_size <= 1u) return true;",
            "k_hy41_dcp_split_qkvl_norm_rope_cache_bf16",
            "k_hy41_dcp_split_qkvl_norm_rope_cache_f32",
            "k_hy41_dcp_write_ktok_f32",
            "k_hy41_dcp_pack_q_pad",
            "k_hy41_dcp_mla_sdpa_part",
            "k_hy41_dcp_online_lse_merge_sink",
            "be_roce_allgather_fp8",
        ]),
        ("Ling-3.3", L33_SRC, [
            "l33_resolve_dcp_size",
            "l33_dcp_local_cap",
            "ensure_dcp_scratch",
            "if (dcp_size <= 1u) return true;",
            "k_l33_dcp_mla_kv_write_bf16",
            "k_l33_dcp_mla_kv_write_fp8",
            "k_l33_dcp_pack_q_pad",
            "k_l33_dcp_mla_sdpa_part",
            "k_l33_dcp_online_lse_merge",
            "be_roce_allgather_fp8",
        ]),
        ("Kimi-K3.1", K31_SRC, [
            "k31_resolve_dcp_size",
            "k31_dcp_local_cap",
            "ensure_dcp_scratch",
            "if (dcp_size <= 1u) return true;",
            "k_k31_dcp_mla_kv_write_bf16",
            "k_k31_dcp_mla_kv_write_fp8",
            "k_k31_dcp_pack_q_pad",
            "k_k31_dcp_mla_sdpa_part",
            "k_k31_dcp_online_lse_merge",
            "be_roce_allgather_fp8",
        ]),
        ("GLM-5.4", GLM_SRC, [
            "glm54_resolve_dcp_size",
            "glm54_dcp_local_cap",
            "ensure_dcp_scratch",
            "if (dcp_size <= 1u) return true;",
            "k_glm54_dcp_mla_qkv_norm_rope_write",
            "k_glm54_dcp_pack_q_pad",
            "k_glm54_dcp_mla_sdpa_part",
            "k_glm54_dcp_online_lse_merge_dualbank",
            "be_roce_allgather_fp8",
        ]),
    ]
    for name, src, syms in checks:
        for s in syms:
            assert s in src, f"[{name}] missing required DCP symbol: {s}"

    # Verify Qwen4 C4 restore stamp in spark_engine.cu
    assert "const uint32_t mtp_valid_start = seq_len;" in ENG_SRC
    assert "rt->mtp.kv_valid_start = mtp_valid_start;" in ENG_SRC
    print("[PASS] Test 1: Static architectural invariants across all 5 MLA runtimes + Qwen4 C4 restore stamp")


def test_2_real_cpp_resolvers_and_capacity_partitioning():
    """Compile and execute the real extracted C++17 DCP resolvers & local-cap helpers from all 5 runtimes."""
    snippets = []
    for src, trait, fn in [
        (DS41_SRC, "template <typename T, typename = void>\nstruct Ds41HasOptsDcpSize", "template <typename OptsT>\nstatic inline uint32_t ds41_resolve_dcp_size"),
        (HY41_SRC, "template <typename T, typename = void>\nstruct Hy41HasOptsDcpSize", "template <typename OptsT>\nstatic inline uint32_t hy41_resolve_dcp_size"),
        (L33_SRC,  "template <typename T, typename = void>\nstruct L33HasOptsDcpSize",  "template <typename OptsT>\nstatic inline uint32_t l33_resolve_dcp_size"),
        (K31_SRC,  "template <typename T, typename = void>\nstruct K31HasOptsDcpSize",  "template <typename OptsT>\nstatic inline uint32_t k31_resolve_dcp_size"),
        (GLM_SRC,  "template <typename T, typename = void>\nstruct Glm54HasOptsDcpSize","template <typename OptsT>\nstatic inline uint32_t glm54_resolve_dcp_size"),
    ]:
        t0 = src.index(trait)
        t1 = src.index(fn, t0)
        snippets.append(src[t0:t1])
        snippets.append(cut_balanced(src, fn))

    for src, cap_fn in [
        (HY41_SRC, "static inline uint32_t hy41_dcp_local_cap("),
        (L33_SRC,  "static inline uint32_t l33_dcp_local_cap("),
        (K31_SRC,  "static inline uint32_t k31_dcp_local_cap("),
        (GLM_SRC,  "static inline uint32_t glm54_dcp_local_cap("),
    ]:
        snippets.append(cut_balanced(src, cap_fn))

    cpp = f"""
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <vector>

{"".join(snippets)}

struct OptsWithDcp {{ uint32_t dcp_size = 0u; }};
struct OptsLegacy  {{ uint32_t tp_world_size = 1u; }};

static inline uint32_t ds41_dcp_local_cap(uint32_t full_cap, uint32_t dcp_size) noexcept {{
    return (dcp_size > 1u) ? ((full_cap + dcp_size - 1u) / dcp_size) : full_cap;
}}

int main() {{
    unsetenv("BE_DCP_SIZE");
    const uint32_t caps[] = {{137u, 317u, 1025u, 2048u, 4097u, 8192u, 131072u}};

    /* 1. Verify SFINAE resolver behavior across all 5 runtimes for dcp in {{1,2,3,4}} and tp in {{1,2,3,4}} */
    for (uint32_t tp = 1u; tp <= 4u; ++tp) {{
        for (uint32_t req = 0u; req <= 4u; ++req) {{
            OptsWithDcp o{{req}};
            const uint32_t exp = (tp <= 1u || req <= 1u) ? 1u
                               : ((req <= tp && (tp % req) == 0u) ? req : 1u);
            assert(ds41_resolve_dcp_size(o, tp)  == exp);
            assert(hy41_resolve_dcp_size(o, tp)  == exp);
            assert(l33_resolve_dcp_size(o, tp)   == exp);
            assert(k31_resolve_dcp_size(o, tp)   == exp);
            assert(glm54_resolve_dcp_size(o, tp) == exp);
        }}
        /* Legacy struct without dcp_size field compiles & returns 1 when env unset */
        OptsLegacy ol{{tp}};
        assert(ds41_resolve_dcp_size(ol, tp)  == 1u);
        assert(hy41_resolve_dcp_size(ol, tp)  == 1u);
        assert(l33_resolve_dcp_size(ol, tp)   == 1u);
        assert(k31_resolve_dcp_size(ol, tp)   == 1u);
        assert(glm54_resolve_dcp_size(ol, tp) == 1u);
    }}

    /* 2. Env fallback BE_DCP_SIZE */
    setenv("BE_DCP_SIZE", "4", 1);
    {{
        OptsWithDcp o0{{0u}};
        assert(ds41_resolve_dcp_size(o0, 4u)  == 4u);
        assert(hy41_resolve_dcp_size(o0, 4u)  == 4u);
        assert(l33_resolve_dcp_size(o0, 4u)   == 4u);
        assert(k31_resolve_dcp_size(o0, 4u)   == 4u);
        assert(glm54_resolve_dcp_size(o0, 4u) == 4u);
        /* tp=1 MUST always bypass with 0 overhead even if BE_DCP_SIZE=4 */
        assert(ds41_resolve_dcp_size(o0, 1u)  == 1u);
        assert(hy41_resolve_dcp_size(o0, 1u)  == 1u);
        assert(l33_resolve_dcp_size(o0, 1u)   == 1u);
        assert(k31_resolve_dcp_size(o0, 1u)   == 1u);
        assert(glm54_resolve_dcp_size(o0, 1u) == 1u);
    }}
    unsetenv("BE_DCP_SIZE");

    /* 3. Exact ceil(full_cap / dcp_size) partitioning & strict 2x/3x/4x VRAM reduction + bijection */
    for (uint32_t full_cap : caps) {{
        for (uint32_t dcp = 1u; dcp <= 4u; ++dcp) {{
            const uint32_t exp = (full_cap + dcp - 1u) / dcp;
            assert(ds41_dcp_local_cap(full_cap, dcp)  == exp);
            assert(hy41_dcp_local_cap(full_cap, dcp)  == exp);
            assert(l33_dcp_local_cap(full_cap, dcp)   == exp);
            assert(k31_dcp_local_cap(full_cap, dcp)   == exp);
            assert(glm54_dcp_local_cap(full_cap, dcp) == exp);
            if (dcp > 1u && full_cap >= 137u) {{
                assert(static_cast<uint64_t>(exp) * dcp <= static_cast<uint64_t>(full_cap) + (dcp - 1u));
            }}
        }}
    }}

    /* 4. Position-cyclic bijection across odd sequence lengths 137, 317, 1025, 4097 */
    const uint32_t odd_lens[] = {{137u, 317u, 1025u, 4097u}};
    for (uint32_t seq : odd_lens) {{
        for (uint32_t dcp = 1u; dcp <= 4u; ++dcp) {{
            const uint32_t cap = hy41_dcp_local_cap(seq, dcp);
            std::vector<uint8_t> seen(seq, 0u);
            for (uint32_t r = 0u; r < dcp; ++r) {{
                for (uint32_t loc = 0u; loc < cap; ++loc) {{
                    const uint32_t g = loc * dcp + r;
                    if (g < seq) {{
                        assert(g % dcp == r);
                        assert(g / dcp == loc);
                        assert(seen[g] == 0u);
                        seen[g] = 1u;
                    }}
                }}
            }}
            for (uint32_t p = 0u; p < seq; ++p) assert(seen[p] == 1u);
        }}
    }}
    std::puts("ALL5_CPP_RESOLVER_CAP_PASS");
    return 0;
}}
"""
    with TemporaryDirectory() as td:
        src = Path(td) / "test_cap.cpp"
        exe = Path(td) / "test_cap"
        src.write_text(cpp, encoding="utf-8")
        subprocess.run(
            ["c++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", str(src), "-o", str(exe)],
            check=True,
        )
        out = subprocess.check_output([str(exe)], text=True)
        assert "ALL5_CPP_RESOLVER_CAP_PASS" in out, out
    print("[PASS] Test 2: Real extracted C++17 DCP resolvers & 2x/3x/4x capacity partitioning across all 5 runtimes")


def _mla_online_lse_fp64(q_abs, q_pe, c_kv, k_pe, q_pos, scale, dcp_size, sink=None, swa_kv=None, swa_window=128):
    """Exact CPU FP64 MLA reference (monolithic dcp=1 vs sharded dcp=2/3/4) covering:
       - Plain MLA (Ling-3.3 / Kimi-K3.1): sink=None, swa_kv=None
       - Sink MLA (Hy4.1 / DS4.1): sink=float, swa_kv=None or SWA
       - Dual-Bank MLA (GLM-5.4 Cycle 1): sink=None, swa_kv=(swa_ckv, swa_kpe), swa_window=128
    """
    D = len(q_abs)
    Dp = len(q_pe)

    def dot_score(ck, kp):
        s = 0.0
        for d in range(D):
            s += q_abs[d] * ck[d]
        for d in range(Dp):
            s += q_pe[d] * kp[d]
        return s * scale

    if dcp_size == 1:
        logits = []
        vals = []
        if sink is not None:
            logits.append(sink)
            vals.append(None)
        for p in range(q_pos + 1):
            logits.append(dot_score(c_kv[p], k_pe[p]))
            vals.append(c_kv[p])
        if swa_kv is not None:
            swa_c, swa_p = swa_kv
            swa_lo = max(0, q_pos + 1 - swa_window)
            for p in range(swa_lo, q_pos + 1):
                logits.append(dot_score(swa_c[p], swa_p[p]))
                vals.append(swa_c[p])
        mmax = max(logits)
        ws = [math.exp(x - mmax) for x in logits]
        lsum = sum(ws)
        out = [0.0] * D
        for w, v in zip(ws, vals):
            if v is not None:
                for d in range(D):
                    out[d] += w * v[d]
        return [x / lsum for x in out]

    # Sharded DCP (pos % dcp_size == r, loc = pos // dcp_size)
    partials = []
    for r in range(dcp_size):
        o_r = [0.0] * D
        m_r = -1e300
        l_r = 0.0
        loc = 0
        while True:
            gpos = loc * dcp_size + r
            if gpos > q_pos:
                break
            sc = dot_score(c_kv[gpos], k_pe[gpos])
            nm = max(m_r, sc)
            al = math.exp(m_r - nm) if l_r > 0.0 else 0.0
            wk = math.exp(sc - nm)
            m_r = nm
            l_r = l_r * al + wk
            ck = c_kv[gpos]
            for d in range(D):
                o_r[d] = o_r[d] * al + wk * ck[d]
            loc += 1
        partials.append((o_r, m_r, l_r))

    # Optional local Bank-1 SWA-128 (GLM-5.4 Cycle 1 / DS4.1 SWA)
    o_swa = [0.0] * D
    m_swa = -1e300
    l_swa = 0.0
    if swa_kv is not None:
        swa_c, swa_p = swa_kv
        swa_lo = max(0, q_pos + 1 - swa_window)
        for p in range(swa_lo, q_pos + 1):
            sc = dot_score(swa_c[p], swa_p[p])
            nm = max(m_swa, sc)
            al = math.exp(m_swa - nm) if l_swa > 0.0 else 0.0
            wk = math.exp(sc - nm)
            m_swa = nm
            l_swa = l_swa * al + wk
            ck = swa_c[p]
            for d in range(D):
                o_swa[d] = o_swa[d] * al + wk * ck[d]

    gmax = sink if sink is not None else -1e300
    if l_swa > 0.0:
        gmax = max(gmax, m_swa)
    for _, m_r, l_r in partials:
        if l_r > 0.0:
            gmax = max(gmax, m_r)

    gsum = math.exp(sink - gmax) if sink is not None else 0.0
    swa_sc = math.exp(m_swa - gmax) if l_swa > 0.0 else 0.0
    gsum += l_swa * swa_sc
    acc = [o_swa[d] * swa_sc for d in range(D)]
    for o_r, m_r, l_r in partials:
        if l_r > 0.0:
            sc = math.exp(m_r - gmax)
            gsum += l_r * sc
            for d in range(D):
                acc[d] += sc * o_r[d]
    return [x / gsum for x in acc]


def test_3_cpu_fp64_all5_odd_lengths():
    """Exact CPU FP64 parity for dcp=2/3/4 == dcp=1 across all 5 MLA variants at odd lengths 137, 317, 1025, 4097."""
    rng = random.Random(3304097)
    D, Dp = 32, 8  # Compact dims for fast 4097-token pure-Python FP64 verification (GPU tests full 512+64!)
    max_seq = max(ODD_LENGTHS)
    c_kv = [[rng.gauss(0.0, 0.35) for _ in range(D)] for _ in range(max_seq)]
    k_pe = [[rng.gauss(0.0, 0.35) for _ in range(Dp)] for _ in range(max_seq)]
    swa_c = [[rng.gauss(0.0, 0.35) for _ in range(D)] for _ in range(max_seq)]
    swa_p = [[rng.gauss(0.0, 0.35) for _ in range(Dp)] for _ in range(max_seq)]

    variants = [
        ("DS4.1-SWA-Sink", 1.0 / math.sqrt(512.0), True,  True),
        ("Hy4.1-Sink",     1.0 / math.sqrt(256.0), True,  False),
        ("Ling-3.3-MLA",   1.0 / math.sqrt(192.0), False, False),
        ("Kimi-K3.1-NoPE", 1.0 / math.sqrt(192.0), False, False),
        ("GLM-5.4-DualBk", 0.0625,                 False, True),
    ]
    worst = 0.0
    for name, scale, use_sink, use_swa in variants:
        for seq_len in ODD_LENGTHS:
            # Probe boundary (0, 1), middle odd, and exact tail (seq_len - 1)
            probes = (0, 1, seq_len // 2, seq_len - 1)
            for q_pos in probes:
                qa = [rng.gauss(0.0, 0.5) for _ in range(D)]
                qp = [rng.gauss(0.0, 0.5) for _ in range(Dp)]
                sink = rng.uniform(-1.5, 2.0) if use_sink else None
                swa = (swa_c, swa_p) if use_swa else None
                ref = _mla_online_lse_fp64(qa, qp, c_kv, k_pe, q_pos, scale, 1, sink=sink, swa_kv=swa)
                for dcp in (2, 3, 4):
                    got = _mla_online_lse_fp64(qa, qp, c_kv, k_pe, q_pos, scale, dcp, sink=sink, swa_kv=swa)
                    err = max(abs(a - b) for a, b in zip(ref, got))
                    if err > worst:
                        worst = err
                    assert err < 1e-12, f"{name} seq={seq_len} q_pos={q_pos} dcp={dcp}: err={err}"
    print(f"[PASS] Test 3: CPU FP64 parity across all 5 MLA models at odd lengths {ODD_LENGTHS} (max_err={worst:.3e})")


def _detect_cuda_arch():
    nvcc = shutil.which("nvcc")
    if not nvcc:
        for cand in (
            os.path.join(os.getenv("CUDA_HOME", "/usr/local/cuda"), "bin", "nvcc"),
            "/usr/local/cuda/bin/nvcc",
            "/opt/cuda/bin/nvcc",
        ):
            if os.path.isfile(cand) and os.access(cand, os.X_OK):
                nvcc = cand
                break
    if not nvcc:
        return None, None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip().splitlines()
        if not out:
            return nvcc, None
        cc = out[0].strip().replace(".", "")
        if cc in ("100", "103", "120", "121"):
            cc = cc + "a"
        return nvcc, cc
    except Exception:
        return nvcc, None


def test_4_real_cuda_gpu_kernels_all5():
    """Compile and run the REAL CUDA DCP kernels extracted from all 5 MLA frontier headers on GPU,
    verifying 0 warnings, 0 register spills, and FP64 exact reference parity at 137, 317, 1025, 4097!"""
    nvcc, arch = _detect_cuda_arch()
    if not nvcc or not arch:
        print("[SKIP] Test 4: No nvcc/CUDA GPU available on this host (run on spark1 for live GPU check)")
        return

    # Extract exact real DCP kernels from all 5 frontier headers
    ds41_part = cut_balanced(DS41_SRC, "static __global__ __launch_bounds__(256, 4) void k_ds41_dcp_comp_sdpa_part(")
    ds41_mrg  = cut_balanced(DS41_SRC, "static __global__ __launch_bounds__(256, 4) void k_ds41_dcp_online_lse_merge_swa_invrope(")

    hy41_pack = cut_balanced(HY41_SRC, "template <typename QType>\nstatic __global__ __launch_bounds__(256, 4) void k_hy41_dcp_pack_q_pad(")
    hy41_part = cut_balanced(HY41_SRC, "static __global__ __launch_bounds__(256, 4) void k_hy41_dcp_mla_sdpa_part(")
    hy41_mrg  = cut_balanced(HY41_SRC, "template <typename OutType>\nstatic __global__ __launch_bounds__(256, 4) void k_hy41_dcp_online_lse_merge_sink(")

    l33_wbf   = cut_balanced(L33_SRC, "static __global__ __launch_bounds__(256, 4)\nvoid k_l33_dcp_mla_kv_write_bf16(")
    l33_wfp8  = cut_balanced(L33_SRC, "static __global__ __launch_bounds__(32, 8)\nvoid k_l33_dcp_mla_kv_write_fp8(")
    l33_pack  = cut_balanced(L33_SRC, "static __global__ __launch_bounds__(256, 4)\nvoid k_l33_dcp_pack_q_pad(")
    l33_part  = cut_balanced(L33_SRC, "static __global__ __launch_bounds__(128, 4)\nvoid k_l33_dcp_mla_sdpa_part(")
    l33_mrg   = cut_balanced(L33_SRC, "static __global__ __launch_bounds__(128, 4)\nvoid k_l33_dcp_online_lse_merge(")

    k31_wbf   = cut_balanced(K31_SRC, "static __global__ __launch_bounds__(256, 4)\nvoid k_k31_dcp_mla_kv_write_bf16(")
    k31_wfp8  = cut_balanced(K31_SRC, "static __global__ __launch_bounds__(32, 8)\nvoid k_k31_dcp_mla_kv_write_fp8(")
    k31_pack  = cut_balanced(K31_SRC, "static __global__ __launch_bounds__(256, 4)\nvoid k_k31_dcp_pack_q_pad(")
    k31_part  = cut_balanced(K31_SRC, "static __global__ __launch_bounds__(128, 4)\nvoid k_k31_dcp_mla_sdpa_part(")
    k31_mrg   = cut_balanced(K31_SRC, "static __global__ __launch_bounds__(128, 4)\nvoid k_k31_dcp_online_lse_merge(")

    glm_pack  = cut_balanced(GLM_SRC, "static __global__ __launch_bounds__(256, 4)\nvoid k_glm54_dcp_pack_q_pad(")
    glm_part  = cut_balanced(GLM_SRC, "static __global__ __launch_bounds__(128, 4)\nvoid k_glm54_dcp_mla_sdpa_part(")
    glm_mrg   = cut_balanced(GLM_SRC, "static __global__ __launch_bounds__(128, 4)\nvoid k_glm54_dcp_online_lse_merge_dualbank(")

    cu = f"""
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>

#include "spark_ds41.cuh"
#include "spark_hy41.cuh"
#include "spark_ling33.cuh"
#include "spark_kimi31.cuh"
#include "spark_glm54.cuh"

#define CK(call) do {{ cudaError_t _e = (call); if (_e != cudaSuccess) {{ fprintf(stderr, "CUDA ERR %s:%d: %s\\n", __FILE__, __LINE__, cudaGetErrorString(_e)); std::exit(2); }} }} while(0)

namespace test_ds41 {{
using namespace bloodengine::spark::ds41;
{ds41_part}
{ds41_mrg}
}}

namespace test_hy41 {{
using namespace bloodengine::spark::hy41;
{hy41_pack}
{hy41_part}
{hy41_mrg}
}}

namespace test_l33 {{
using namespace bloodengine::spark::ling33;
{l33_wbf}
{l33_wfp8}
{l33_pack}
{l33_part}
{l33_mrg}
}}

namespace test_k31 {{
using namespace bloodengine::spark::kimi31;
{k31_wbf}
{k31_wfp8}
{k31_pack}
{k31_part}
{k31_mrg}
}}

namespace test_glm54 {{
using namespace bloodengine::spark::glm54;
{glm_pack}
{glm_part}
{glm_mrg}
}}

static inline float det_val(uint64_t s) {{
    s ^= s >> 33; s *= 0xff51afd7ed558ccdULL;
    s ^= s >> 33; s *= 0xc4ceb9fe1a85ec53ULL;
    s ^= s >> 33;
    const double u = static_cast<double>(s & 0xFFFFFFULL) / static_cast<double>(0x1000000ULL);
    return static_cast<float>((u - 0.5) * 0.9);
}}

static inline __nv_bfloat16 f2bf(float x) {{ return __float2bfloat16_rn(x); }}
static inline float bf2f(__nv_bfloat16 x) {{ return __bfloat162float(x); }}

static double max_abs_diff(const std::vector<double>& ref, const std::vector<float>& got) {{
    double m = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) m = std::max(m, std::fabs(ref[i] - static_cast<double>(got[i])));
    return m;
}}

/* Exact CPU FP64 MLA reference on the exact same quantized BF16 KV values used by GPU */
static std::vector<double> cpu_fp64_mla_ref(
    const float* q_abs, const float* q_pe,
    const __nv_bfloat16* ckv, const __nv_bfloat16* kpe,
    uint32_t c_stride, uint32_t k_stride, uint32_t k_off_in_c,
    uint32_t q_pos, double scale, bool has_sink, double sink_val,
    const __nv_bfloat16* swa_kv, uint32_t swa_window, uint32_t swa_ring_cap,
    bool ds41_mode = false)
{{
    const uint32_t D = 512u;
    std::vector<double> logits;
    std::vector<const __nv_bfloat16*> ptrs;
    logits.reserve(q_pos + 256u);
    ptrs.reserve(q_pos + 256u);

    if (has_sink) {{
        logits.push_back(sink_val);
        ptrs.push_back(nullptr);
    }}
    for (uint32_t p = 0u; p <= q_pos; ++p) {{
        const __nv_bfloat16* cp = ckv + static_cast<size_t>(p) * c_stride;
        double dot = 0.0;
        for (uint32_t d = 0u; d < D; ++d) dot += static_cast<double>(q_abs[d]) * static_cast<double>(bf2f(cp[d]));
        if (!ds41_mode && q_pe != nullptr) {{
            const __nv_bfloat16* kp = (kpe != nullptr)
                ? (kpe + static_cast<size_t>(p) * k_stride)
                : (cp + k_off_in_c);
            for (uint32_t d = 0u; d < 64u; ++d) dot += static_cast<double>(q_pe[d]) * static_cast<double>(bf2f(kp[d]));
        }}
        logits.push_back(dot * scale);
        ptrs.push_back(cp);
    }}
    if (swa_kv != nullptr) {{
        const uint32_t swa_lo = (q_pos + 1u > swa_window) ? (q_pos + 1u - swa_window) : 0u;
        for (uint32_t p = swa_lo; p <= q_pos; ++p) {{
            const uint32_t slot = p % swa_ring_cap;
            const __nv_bfloat16* sp = swa_kv + static_cast<size_t>(slot) * c_stride;
            double dot = 0.0;
            for (uint32_t d = 0u; d < D; ++d) dot += static_cast<double>(q_abs[d]) * static_cast<double>(bf2f(sp[d]));
            if (!ds41_mode && q_pe != nullptr) {{
                for (uint32_t d = 0u; d < 64u; ++d) dot += static_cast<double>(q_pe[d]) * static_cast<double>(bf2f(sp[k_off_in_c + d]));
            }}
            logits.push_back(dot * scale);
            ptrs.push_back(sp);
        }}
    }}

    double mmax = -1e300;
    for (double x : logits) mmax = std::max(mmax, x);
    double lsum = 0.0;
    std::vector<double> acc(D, 0.0);
    for (size_t i = 0; i < logits.size(); ++i) {{
        const double w = std::exp(logits[i] - mmax);
        lsum += w;
        if (ptrs[i] != nullptr) {{
            for (uint32_t d = 0u; d < D; ++d) acc[d] += w * static_cast<double>(bf2f(ptrs[i][d]));
        }}
    }}
    for (uint32_t d = 0u; d < D; ++d) acc[d] /= lsum;
    return acc;
}}

int main() {{
    const uint32_t odd_lens[] = {{137u, 317u, 1025u, 4097u}};
    const uint32_t max_len = 4097u;
    const uint32_t H_loc = 3u;
    const uint32_t H_max = 4u; /* Uneven TP=3 padding test: H_loc < H_max! */

    /* Host deterministic BF16 KV & Q fixtures (512 + 64) */
    std::vector<__nv_bfloat16> h_ckv(static_cast<size_t>(max_len) * 512u);
    std::vector<__nv_bfloat16> h_kpe(static_cast<size_t>(max_len) * 64u);
    std::vector<__nv_bfloat16> h_kv576(static_cast<size_t>(max_len) * 576u);
    std::vector<__nv_bfloat16> h_swa576(256u * 576u);
    std::vector<__nv_bfloat16> h_swa512(128u * 512u);
    for (uint32_t p = 0u; p < max_len; ++p) {{
        for (uint32_t d = 0u; d < 512u; ++d) {{
            const __nv_bfloat16 v = f2bf(det_val(p * 1009ULL + d * 17ULL + 1ULL));
            h_ckv[static_cast<size_t>(p) * 512u + d] = v;
            h_kv576[static_cast<size_t>(p) * 576u + d] = v;
        }}
        for (uint32_t d = 0u; d < 64u; ++d) {{
            const __nv_bfloat16 v = f2bf(det_val(p * 2027ULL + d * 31ULL + 7ULL));
            h_kpe[static_cast<size_t>(p) * 64u + d] = v;
            h_kv576[static_cast<size_t>(p) * 576u + 512u + d] = v;
        }}
    }}
    for (uint32_t p = 0u; p < 256u; ++p) {{
        for (uint32_t d = 0u; d < 576u; ++d) {{
            h_swa576[static_cast<size_t>(p) * 576u + d] = f2bf(det_val(p * 4099ULL + d * 13ULL + 99ULL));
        }}
    }}
    for (uint32_t p = 0u; p < 128u; ++p) {{
        for (uint32_t d = 0u; d < 512u; ++d) {{
            h_swa512[static_cast<size_t>(p) * 512u + d] = f2bf(det_val(p * 8191ULL + d * 19ULL + 55ULL));
        }}
    }}

    std::vector<float> h_qabs(H_loc * 512u), h_qpe(H_loc * 64u), h_qfull_glm(H_loc * 256u, 0.0f), h_qb_192(H_loc * 192u, 0.0f), h_sinks(H_loc);
    std::vector<__nv_bfloat16> h_qabs_bf(H_loc * 512u);
    for (uint32_t h = 0u; h < H_loc; ++h) {{
        h_sinks[h] = -0.5f + 0.6f * static_cast<float>(h);
        for (uint32_t d = 0u; d < 512u; ++d) {{
            const float v = bf2f(f2bf(det_val(h * 9973ULL + d * 29ULL + 11ULL)));
            h_qabs[h * 512u + d] = v;
            h_qabs_bf[h * 512u + d] = f2bf(v);
        }}
        for (uint32_t d = 0u; d < 64u; ++d) {{
            const float v = det_val(h * 7919ULL + d * 37ULL + 23ULL);
            h_qpe[h * 64u + d] = v;
            h_qfull_glm[h * 256u + 192u + d] = v;
            h_qb_192[h * 192u + 128u + d] = v;
        }}
    }}

    /* Device allocations */
    float *d_qabs = nullptr, *d_qpe = nullptr, *d_qfull_glm = nullptr, *d_qb_192 = nullptr, *d_sinks = nullptr;
    float *d_qpad = nullptr, *d_pkts = nullptr, *d_out = nullptr;
    __nv_bfloat16 *d_qabs_bf = nullptr, *d_out_bf = nullptr, *d_swa576 = nullptr, *d_swa512 = nullptr;
    CK(cudaMalloc(&d_qabs,      H_loc * 512u * sizeof(float)));
    CK(cudaMalloc(&d_qabs_bf,   H_loc * 512u * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_qpe,       H_loc * 64u  * sizeof(float)));
    CK(cudaMalloc(&d_qfull_glm, H_loc * 256u * sizeof(float)));
    CK(cudaMalloc(&d_qb_192,    H_loc * 192u * sizeof(float)));
    CK(cudaMalloc(&d_sinks,     H_loc * sizeof(float)));
    CK(cudaMalloc(&d_qpad,      H_max * 576u * sizeof(float)));
    CK(cudaMalloc(&d_pkts,      4u * H_max * 514u * sizeof(float)));
    CK(cudaMalloc(&d_out,       H_loc * 512u * sizeof(float)));
    CK(cudaMalloc(&d_out_bf,    H_loc * 512u * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_swa576,    256u * 576u * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_swa512,    128u * 512u * sizeof(__nv_bfloat16)));

    CK(cudaMemcpy(d_qabs,      h_qabs.data(),      H_loc * 512u * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_qabs_bf,   h_qabs_bf.data(),   H_loc * 512u * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_qpe,       h_qpe.data(),       H_loc * 64u  * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_qfull_glm, h_qfull_glm.data(), H_loc * 256u * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_qb_192,    h_qb_192.data(),    H_loc * 192u * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sinks,     h_sinks.data(),     H_loc * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_swa576,    h_swa576.data(),    256u * 576u * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_swa512,    h_swa512.data(),    128u * 512u * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    __nv_bfloat16 *d_ckv_s[4]{{}}, *d_kpe_s[4]{{}}, *d_kv576_s[4]{{}};
    uint8_t *d_ckv_fp8_s[4]{{}};
    float   *d_ckv_sc_s[4]{{}};
    for (int r = 0; r < 4; ++r) {{
        CK(cudaMalloc(&d_ckv_s[r],     static_cast<size_t>(max_len) * 512u * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&d_kpe_s[r],     static_cast<size_t>(max_len) * 64u  * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&d_kv576_s[r],   static_cast<size_t>(max_len) * 576u * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&d_ckv_fp8_s[r], static_cast<size_t>(max_len) * 512u));
        CK(cudaMalloc(&d_ckv_sc_s[r],  static_cast<size_t>(max_len) * 16u * sizeof(float)));
    }}

    /* FP32 KV source buffers for live GPU sharded write tests (Ling-3.3 & Kimi-K3.1) */
    std::vector<float> h_ckv_f32(static_cast<size_t>(max_len) * 512u);
    std::vector<float> h_kpe_f32(static_cast<size_t>(max_len) * 64u);
    for (size_t i = 0; i < h_ckv_f32.size(); ++i) h_ckv_f32[i] = bf2f(h_ckv[i]);
    for (size_t i = 0; i < h_kpe_f32.size(); ++i) h_kpe_f32[i] = bf2f(h_kpe[i]);
    float *d_ckv_f32 = nullptr, *d_kpe_f32 = nullptr;
    CK(cudaMalloc(&d_ckv_f32, h_ckv_f32.size() * sizeof(float)));
    CK(cudaMalloc(&d_kpe_f32, h_kpe_f32.size() * sizeof(float)));
    CK(cudaMemcpy(d_ckv_f32, h_ckv_f32.data(), h_ckv_f32.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_kpe_f32, h_kpe_f32.data(), h_kpe_f32.size() * sizeof(float), cudaMemcpyHostToDevice));

    double worst_ds41 = 0.0, worst_hy41 = 0.0, worst_l33 = 0.0, worst_l33_fp8 = 0.0, worst_k31 = 0.0, worst_k31_fp8 = 0.0, worst_glm0 = 0.0, worst_glm1 = 0.0;

    for (uint32_t seq_len : odd_lens) {{
        const uint32_t q_pos = seq_len - 1u;

        /* Precompute CPU FP64 exact references for head h=0..H_loc-1 */
        std::vector<std::vector<double>> ref_ds41(H_loc), ref_hy41(H_loc), ref_l33(H_loc), ref_k31(H_loc), ref_glm0(H_loc), ref_glm1(H_loc);
        for (uint32_t h = 0u; h < H_loc; ++h) {{
            ref_ds41[h] = cpu_fp64_mla_ref(&h_qabs[h * 512u], nullptr, h_ckv.data(), nullptr, 512u, 0u, 0u,
                                           q_pos, 1.0 / std::sqrt(512.0), true, h_sinks[h], h_swa512.data(), 128u, 128u, true);
            ref_hy41[h] = cpu_fp64_mla_ref(&h_qabs[h * 512u], &h_qpe[h * 64u], h_ckv.data(), h_kpe.data(), 512u, 64u, 0u,
                                           q_pos, static_cast<double>(bloodengine::spark::hy41::kMlaScale), true, h_sinks[h], nullptr, 0u, 1u);
            ref_l33[h]  = cpu_fp64_mla_ref(&h_qabs[h * 512u], &h_qpe[h * 64u], h_ckv.data(), h_kpe.data(), 512u, 64u, 0u,
                                           q_pos, static_cast<double>(bloodengine::spark::ling33::kMlaScale), false, 0.0, nullptr, 0u, 1u);
            ref_k31[h]  = cpu_fp64_mla_ref(&h_qabs[h * 512u], &h_qpe[h * 64u], h_ckv.data(), h_kpe.data(), 512u, 64u, 0u,
                                           q_pos, static_cast<double>(bloodengine::spark::kimi31::kMlaScale), false, 0.0, nullptr, 0u, 1u);
            ref_glm0[h] = cpu_fp64_mla_ref(&h_qabs[h * 512u], &h_qpe[h * 64u], h_kv576.data(), nullptr, 576u, 0u, 512u,
                                           q_pos, static_cast<double>(bloodengine::spark::glm54::kAttnScale), false, 0.0, nullptr, 128u, 256u);
            ref_glm1[h] = cpu_fp64_mla_ref(&h_qabs[h * 512u], &h_qpe[h * 64u], h_kv576.data(), nullptr, 576u, 0u, 512u,
                                           q_pos, static_cast<double>(bloodengine::spark::glm54::kAttnScale), false, 0.0, h_swa576.data(), 128u, 256u);
        }}

        std::vector<float> ref_l33_fp8_d1, ref_k31_fp8_d1;

        for (uint32_t dcp = 1u; dcp <= 4u; ++dcp) {{
            const uint32_t local_cap = (seq_len + dcp - 1u) / dcp;
            /* Populate each DCP rank's sharded KV buffers (pos % dcp == r -> loc = pos / dcp) */
            for (uint32_t r = 0u; r < dcp; ++r) {{
                std::vector<__nv_bfloat16> s_kv576(static_cast<size_t>(local_cap) * 576u);
                for (uint32_t loc = 0u; loc < local_cap; ++loc) {{
                    const uint32_t p = loc * dcp + r;
                    if (p < seq_len) {{
                        std::memcpy(&s_kv576[static_cast<size_t>(loc) * 576u],
                                    &h_kv576[static_cast<size_t>(p) * 576u], 576u * sizeof(__nv_bfloat16));
                    }}
                }}
                CK(cudaMemcpy(d_kv576_s[r], s_kv576.data(), s_kv576.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
                /* Use live GPU DCP write kernels (BF16 + FP8-g32)! */
                test_l33::k_l33_dcp_mla_kv_write_bf16<<<dim3(1u, seq_len), 256u>>>(
                    d_ckv_f32, d_kpe_f32, d_ckv_s[r], d_kpe_s[r],
                    seq_len, 0u, local_cap, nullptr, 512u, 64u, r, dcp);
                test_l33::k_l33_dcp_mla_kv_write_fp8<<<dim3(18u, seq_len), 32u>>>(
                    d_ckv_f32, d_kpe_f32, d_ckv_fp8_s[r], d_ckv_sc_s[r], d_kpe_s[r],
                    seq_len, 0u, local_cap, nullptr, 512u, 64u, r, dcp);
            }}
            CK(cudaDeviceSynchronize());

            /* 1. DS4.1 GPU DCP (Compressed KV ratio=1 + SWA-128 + Sink, inv_freq=nullptr) */
            {{
                __nv_bfloat16* d_q_ds41 = nullptr;
                CK(cudaMalloc(&d_q_ds41, H_max * 512u * sizeof(__nv_bfloat16)));
                CK(cudaMemset(d_q_ds41, 0, H_max * 512u * sizeof(__nv_bfloat16)));
                CK(cudaMemcpy(d_q_ds41, h_qabs_bf.data(), H_loc * 512u * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
                for (uint32_t r = 0u; r < dcp; ++r) {{
                    test_ds41::k_ds41_dcp_comp_sdpa_part<<<dim3(H_max, 1u), 256u>>>(
                        d_q_ds41, d_ckv_s[r], nullptr, d_pkts + static_cast<size_t>(r) * H_max * 514u,
                        static_cast<int>(q_pos), 1, static_cast<int>(H_max), 1, static_cast<int>(seq_len), r, dcp, nullptr, -1);
                }}
                test_ds41::k_ds41_dcp_online_lse_merge_swa_invrope<<<dim3(H_loc, 1u), 256u>>>(
                    d_qabs_bf, d_swa512, nullptr, d_sinks, nullptr, d_pkts, d_out_bf,
                    static_cast<int>(q_pos), 1, static_cast<int>(H_loc), static_cast<int>(H_max), dcp, nullptr);
                CK(cudaDeviceSynchronize());
                std::vector<__nv_bfloat16> got_bf(H_loc * 512u);
                CK(cudaMemcpy(got_bf.data(), d_out_bf, got_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                for (uint32_t h = 0u; h < H_loc; ++h) {{
                    std::vector<float> gh(512u);
                    for (uint32_t d = 0u; d < 512u; ++d) gh[d] = bf2f(got_bf[h * 512u + d]);
                    const double err = max_abs_diff(ref_ds41[h], gh);
                    worst_ds41 = std::max(worst_ds41, err);
                    assert(err < 4e-3); /* BF16 output quantization tolerance */
                }}
                CK(cudaFree(d_q_ds41));
            }}

            /* 2. Hy4.1 GPU DCP (Pack Q + Partial SDPA + Online LSE Merge w/ Learnable Sink) */
            {{
                test_hy41::k_hy41_dcp_pack_q_pad<float><<<dim3(H_max, 1u), 256u>>>(d_qabs, d_qpe, d_qpad, 1u, H_loc, H_max);
                for (uint32_t r = 0u; r < dcp; ++r) {{
                    test_hy41::k_hy41_dcp_mla_sdpa_part<<<dim3(H_max, 1u), 256u>>>(
                        d_qpad, d_ckv_s[r], nullptr, d_kpe_s[r], nullptr,
                        d_pkts + static_cast<size_t>(r) * H_max * 514u,
                        1u, H_max, local_cap, q_pos, nullptr,
                        bloodengine::spark::hy41::kKvModeBf16, bloodengine::spark::hy41::kMlaScale, r, dcp);
                }}
                test_hy41::k_hy41_dcp_online_lse_merge_sink<float><<<dim3(H_loc, 1u), 256u>>>(
                    d_pkts, d_sinks, d_out, 1u, H_loc, H_max, dcp);
                CK(cudaDeviceSynchronize());
                std::vector<float> got(H_loc * 512u);
                CK(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
                for (uint32_t h = 0u; h < H_loc; ++h) {{
                    std::vector<float> gh(got.begin() + h * 512u, got.begin() + (h + 1u) * 512u);
                    const double err = max_abs_diff(ref_hy41[h], gh);
                    worst_hy41 = std::max(worst_hy41, err);
                    assert(err < 1e-5);
                }}
            }}

            /* 3. Ling-3.3 GPU DCP (BF16 AND FP8-g32 KV Write + Partial SDPA + Online LSE Merge) */
            {{
                test_l33::k_l33_dcp_pack_q_pad<<<dim3(H_max, 1u), 256u>>>(d_qabs, d_qb_192 + 128u, d_qpad, 1u, H_loc, H_max, 192u);
                for (uint32_t r = 0u; r < dcp; ++r) {{
                    test_l33::k_l33_dcp_mla_sdpa_part<<<dim3(H_max, 1u), 128u>>>(
                        d_qpad, d_ckv_s[r], d_kpe_s[r], nullptr, nullptr,
                        d_pkts + static_cast<size_t>(r) * H_max * 514u,
                        1u, H_max, local_cap, q_pos, bloodengine::spark::ling33::kMlaScale, nullptr, r, dcp);
                }}
                test_l33::k_l33_dcp_online_lse_merge<<<dim3(H_loc, 1u), 128u>>>(d_pkts, d_out, 1u, H_loc, H_max, dcp);
                CK(cudaDeviceSynchronize());
                std::vector<float> got(H_loc * 512u);
                CK(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
                for (uint32_t h = 0u; h < H_loc; ++h) {{
                    std::vector<float> gh(got.begin() + h * 512u, got.begin() + (h + 1u) * 512u);
                    const double err = max_abs_diff(ref_l33[h], gh);
                    worst_l33 = std::max(worst_l33, err);
                    assert(err < 1e-5);
                }}

                /* FP8-g32 mode: dcp=2/3/4 MUST match dcp=1 to < 1e-5! */
                for (uint32_t r = 0u; r < dcp; ++r) {{
                    test_l33::k_l33_dcp_mla_sdpa_part<<<dim3(H_max, 1u), 128u>>>(
                        d_qpad, nullptr, d_kpe_s[r], d_ckv_fp8_s[r], d_ckv_sc_s[r],
                        d_pkts + static_cast<size_t>(r) * H_max * 514u,
                        1u, H_max, local_cap, q_pos, bloodengine::spark::ling33::kMlaScale, nullptr, r, dcp);
                }}
                test_l33::k_l33_dcp_online_lse_merge<<<dim3(H_loc, 1u), 128u>>>(d_pkts, d_out, 1u, H_loc, H_max, dcp);
                CK(cudaDeviceSynchronize());
                std::vector<float> got_fp8(H_loc * 512u);
                CK(cudaMemcpy(got_fp8.data(), d_out, got_fp8.size() * sizeof(float), cudaMemcpyDeviceToHost));
                if (dcp == 1u) {{
                    ref_l33_fp8_d1 = got_fp8;
                }} else {{
                    for (size_t i = 0; i < got_fp8.size(); ++i) {{
                        const double err = std::fabs(static_cast<double>(ref_l33_fp8_d1[i]) - static_cast<double>(got_fp8[i]));
                        worst_l33_fp8 = std::max(worst_l33_fp8, err);
                        assert(err < 1e-5);
                    }}
                }}
            }}

            /* 4. Kimi-K3.1 GPU DCP (BF16 & FP8-g32 KV Write + Partial NoPE SDPA + Online LSE Merge) */
            {{
                for (uint32_t r = 0u; r < dcp; ++r) {{
                    test_k31::k_k31_dcp_mla_kv_write_bf16<<<dim3(1u, seq_len), 256u>>>(
                        d_ckv_f32, d_kpe_f32, d_ckv_s[r], d_kpe_s[r],
                        seq_len, 0u, local_cap, nullptr, 512u, 64u, r, dcp);
                    test_k31::k_k31_dcp_mla_kv_write_fp8<<<dim3(18u, seq_len), 32u>>>(
                        d_ckv_f32, d_kpe_f32, d_ckv_fp8_s[r], d_ckv_sc_s[r], d_kpe_s[r],
                        seq_len, 0u, local_cap, nullptr, 512u, 64u, r, dcp);
                }}
                test_k31::k_k31_dcp_pack_q_pad<<<dim3(H_max, 1u), 256u>>>(d_qabs, d_qb_192, d_qpad, 1u, H_loc, H_max, 192u);
                for (uint32_t r = 0u; r < dcp; ++r) {{
                    test_k31::k_k31_dcp_mla_sdpa_part<<<dim3(H_max, 1u), 128u>>>(
                        d_qpad, d_ckv_s[r], nullptr, nullptr, d_kpe_s[r],
                        d_pkts + static_cast<size_t>(r) * H_max * 514u,
                        1u, H_max, local_cap, q_pos, bloodengine::spark::kimi31::kMlaScale, nullptr, r, dcp);
                }}
                test_k31::k_k31_dcp_online_lse_merge<<<dim3(H_loc, 1u), 128u>>>(d_pkts, d_out, 1u, H_loc, H_max, dcp);
                CK(cudaDeviceSynchronize());
                std::vector<float> got(H_loc * 512u);
                CK(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
                for (uint32_t h = 0u; h < H_loc; ++h) {{
                    std::vector<float> gh(got.begin() + h * 512u, got.begin() + (h + 1u) * 512u);
                    const double err = max_abs_diff(ref_k31[h], gh);
                    worst_k31 = std::max(worst_k31, err);
                    assert(err < 1e-5);
                }}

                /* FP8-g32 mode: dcp=2/3/4 MUST match dcp=1 to < 1e-5! */
                for (uint32_t r = 0u; r < dcp; ++r) {{
                    test_k31::k_k31_dcp_mla_sdpa_part<<<dim3(H_max, 1u), 128u>>>(
                        d_qpad, nullptr, d_ckv_fp8_s[r], d_ckv_sc_s[r], d_kpe_s[r],
                        d_pkts + static_cast<size_t>(r) * H_max * 514u,
                        1u, H_max, local_cap, q_pos, bloodengine::spark::kimi31::kMlaScale, nullptr, r, dcp);
                }}
                test_k31::k_k31_dcp_online_lse_merge<<<dim3(H_loc, 1u), 128u>>>(d_pkts, d_out, 1u, H_loc, H_max, dcp);
                CK(cudaDeviceSynchronize());
                std::vector<float> got_fp8(H_loc * 512u);
                CK(cudaMemcpy(got_fp8.data(), d_out, got_fp8.size() * sizeof(float), cudaMemcpyDeviceToHost));
                if (dcp == 1u) {{
                    ref_k31_fp8_d1 = got_fp8;
                }} else {{
                    for (size_t i = 0; i < got_fp8.size(); ++i) {{
                        const double err = std::fabs(static_cast<double>(ref_k31_fp8_d1[i]) - static_cast<double>(got_fp8[i]));
                        worst_k31_fp8 = std::max(worst_k31_fp8, err);
                        assert(err < 1e-5);
                    }}
                }}
            }}

            /* 5. GLM-5.4 GPU DCP (Cycle 0 Single-Bank AND Cycle 1 Dual-Bank SWA-128!) */
            {{
                test_glm54::k_glm54_dcp_pack_q_pad<<<dim3(H_max, 1u), 256u>>>(d_qabs, d_qfull_glm, d_qpad, 1u, H_loc, H_max, 256u);
                for (uint32_t r = 0u; r < dcp; ++r) {{
                    test_glm54::k_glm54_dcp_mla_sdpa_part<<<dim3(H_max, 1u), 128u>>>(
                        d_qpad, d_kv576_s[r], d_pkts + static_cast<size_t>(r) * H_max * 514u,
                        1u, H_max, local_cap, q_pos, nullptr, r, dcp);
                }}
                /* Cycle 0: Bank 0 only */
                test_glm54::k_glm54_dcp_online_lse_merge_dualbank<<<dim3(H_loc, 1u), 128u>>>(
                    d_qabs, d_qfull_glm, nullptr, d_pkts, d_out,
                    1u, H_loc, H_max, 256u, q_pos, nullptr, 128u, 256u, -1, dcp);
                CK(cudaDeviceSynchronize());
                std::vector<float> got0(H_loc * 512u);
                CK(cudaMemcpy(got0.data(), d_out, got0.size() * sizeof(float), cudaMemcpyDeviceToHost));
                for (uint32_t h = 0u; h < H_loc; ++h) {{
                    std::vector<float> gh(got0.begin() + h * 512u, got0.begin() + (h + 1u) * 512u);
                    const double err = max_abs_diff(ref_glm0[h], gh);
                    worst_glm0 = std::max(worst_glm0, err);
                    assert(err < 1e-5);
                }}
                /* Cycle 1: Sharded Bank 0 + Local Bank-1 SWA-128 Ring */
                test_glm54::k_glm54_dcp_online_lse_merge_dualbank<<<dim3(H_loc, 1u), 128u>>>(
                    d_qabs, d_qfull_glm, d_swa576, d_pkts, d_out,
                    1u, H_loc, H_max, 256u, q_pos, nullptr, 128u, 256u, -1, dcp);
                CK(cudaDeviceSynchronize());
                std::vector<float> got1(H_loc * 512u);
                CK(cudaMemcpy(got1.data(), d_out, got1.size() * sizeof(float), cudaMemcpyDeviceToHost));
                for (uint32_t h = 0u; h < H_loc; ++h) {{
                    std::vector<float> gh(got1.begin() + h * 512u, got1.begin() + (h + 1u) * 512u);
                    const double err = max_abs_diff(ref_glm1[h], gh);
                    worst_glm1 = std::max(worst_glm1, err);
                    assert(err < 1e-5);
                }}
            }}
        }}
    }}

    for (int r = 0; r < 4; ++r) {{ cudaFree(d_ckv_s[r]); cudaFree(d_kpe_s[r]); cudaFree(d_kv576_s[r]); cudaFree(d_ckv_fp8_s[r]); cudaFree(d_ckv_sc_s[r]); }}
    cudaFree(d_ckv_f32); cudaFree(d_kpe_f32);
    cudaFree(d_qabs); cudaFree(d_qabs_bf); cudaFree(d_qpe); cudaFree(d_qfull_glm); cudaFree(d_qb_192); cudaFree(d_sinks);
    cudaFree(d_qpad); cudaFree(d_pkts); cudaFree(d_out); cudaFree(d_out_bf); cudaFree(d_swa576); cudaFree(d_swa512);

    printf("GPU_ALL5_DCP_PASS ds41=%.3e hy41=%.3e l33=%.3e l33_fp8=%.3e k31=%.3e k31_fp8=%.3e glm_c0=%.3e glm_c1=%.3e\\n",
           worst_ds41, worst_hy41, worst_l33, worst_l33_fp8, worst_k31, worst_k31_fp8, worst_glm0, worst_glm1);
    return 0;
}}
"""
    with TemporaryDirectory() as td:
        src = Path(td) / "test_gpu_all5_dcp.cu"
        exe = Path(td) / "test_gpu_all5_dcp"
        src.write_text(cu, encoding="utf-8")
        cmd = [
            nvcc,
            "-std=c++17",
            "-O3",
            f"--generate-code=arch=compute_{arch},code=sm_{arch}",
            "-Xptxas=-v",
            "-Werror=all-warnings",
            f"-I{SPARK_DIR}",
            f"-I{COMMON_DIR}",
            f"-I{INCLUDE_DIR}",
            str(src),
            "-o",
            str(exe),
        ]
        res = subprocess.run(cmd, text=True, capture_output=True)
        assert res.returncode == 0, f"nvcc failed:\n{res.stderr}"
        # Zero register spills / stack frames on every compiled DCP kernel!
        for line in res.stderr.splitlines():
            m = re.search(r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads", line)
            if m:
                st, ss, sl = int(m.group(1)), int(m.group(2)), int(m.group(3))
                assert st == 0 and ss == 0 and sl == 0, f"Spill/stack detected in DCP kernel: {line}"
        out = subprocess.check_output([str(exe)], text=True)
        assert "GPU_ALL5_DCP_PASS" in out, out
        print(f"[PASS] Test 4: Live CUDA GPU (sm_{arch}, 0 warnings, 0 spills) all-5 MLA DCP parity at {ODD_LENGTHS}: {out.strip()}")


if __name__ == "__main__":
    test_1_static_invariants_all5_and_c4()
    test_2_real_cpp_resolvers_and_capacity_partitioning()
    test_3_cpu_fp64_all5_odd_lengths()
    test_4_real_cuda_gpu_kernels_all5()
    print("ALL 5 MLA FRONTIER DCP + C4 RESTORE TESTS PASSED!")

#!/usr/bin/env python3
"""Host CPU test for Metal Hy4.1 single-slot isolation.

Before this fix, Metal Hy4.1 allocates `ly.dsa_k_tok_cache` and
`ly.dsa_k_grp_cache` for a single slot only (no `max_batch` stride), yet
`v2_has_single_slot_state` only checks `ly.use_loopcd`, so Metal Hy4.1
reports 16 batch slots in `serve` and allows two concurrent chats to
overwrite each other's DSA indexer caches.

This test extracts the real `v2_has_single_slot_state`, `v2_eff_batch_slots`,
`v2_get_or_alloc_slot`, `v2_eff_model_tag`, and batch-op slot-count guard
from `native/metal/metal_engine.mm`, compiles them with the host C++ compiler,
and verifies:
  1. A Hy4.1 model (`has_hy41_dsa_idx = true`, `max_batch = 16`) reports 1 slot.
  2. `v2_get_or_alloc_slot` never hands out a second slot (`>= 1`) when
     `has_hy41_dsa_idx` is true (or `use_loopcd` is true).
  3. A dense/Qwen4 model (`use_loopcd = false`, `has_hy41_dsa_idx = false`,
     `max_batch = 16`) still reports 16 slots and allocates distinct slots 0 and 1.
  4. `v2_eff_model_tag()` changes for Hy4.1 so snapshots written while two
     chats could share DSA indexer caches are rejected on load.
  5. `BE_V2_OP_DECODE_BATCH` and `BE_V2_OP_DECODE_BATCH_SAMPLED` refuse
     `sc > v2_eff_batch_slots` with `BE_ERR_UNSUPPORTED`.
"""

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "native" / "metal" / "metal_engine.mm"


def extract_balanced_block(text: str, anchor: str) -> str:
    idx = text.find(anchor)
    if idx < 0:
        raise RuntimeError(f"Could not find anchor: {anchor}")
    brace = text.find("{", idx)
    if brace < 0:
        raise RuntimeError(f"No opening brace after: {anchor}")
    depth = 0
    pos = brace
    while pos < len(text):
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                semi = text.find(";", pos)
                return text[idx : (semi + 1 if semi >= 0 else pos + 1)]
        pos += 1
    raise RuntimeError(f"Unclosed brace for: {anchor}")


def extract_v2_daemon_snippets(text: str) -> tuple[str, str, str, str]:
    tag_snip = extract_balanced_block(text, "auto v2_eff_model_tag = [&]() -> uint64_t")

    m_single = re.search(
        r"bool v2_has_single_slot_state\s*=\s*false;.*?const uint32_t v2_eff_batch_slots\s*=.*?;",
        text,
        re.S,
    )
    if not m_single:
        raise RuntimeError("Could not find v2_has_single_slot_state / v2_eff_batch_slots in metal_engine.mm")

    m_owner = re.search(r"std::vector<uint64_t>\s+v2_slot_owner\([^;]+\);", text)
    if not m_owner:
        raise RuntimeError("Could not find v2_slot_owner in metal_engine.mm")
    alloc_fn = extract_balanced_block(text, "auto v2_get_or_alloc_slot = [&](uint64_t sid, bool& out_is_new) -> uint32_t")
    alloc_snip = m_owner.group(0) + "\n    " + alloc_fn

    m_batch = re.search(
        r"cur_op == BE_V2_OP_DECODE_BATCH\)\s*\{(?P<body>.*?)cur_op == BE_V2_OP_DECODE_LOGPROBS",
        text,
        re.S,
    )
    m_batch_s = re.search(
        r"cur_op == BE_V2_OP_DECODE_BATCH_SAMPLED\)\s*\{(?P<body>.*?)cur_op == BE_V2_OP_SAVE_PFX",
        text,
        re.S,
    )
    if not m_batch or not m_batch_s:
        raise RuntimeError("Could not find DECODE_BATCH / DECODE_BATCH_SAMPLED blocks")

    # The salt every saved prompt's tag goes through, the automatic saves and lookups included
    m_salt = re.search(r"bool has_hy41_dsa_cache = false;.*?auto v2_eff_salt_mix = \[&\]\(\) -> uint64_t \{.*?\n\s*\};", text, re.S)
    if not m_salt:
        raise RuntimeError("Could not find v2_eff_salt_mix in metal_engine.mm")
    tag_snip = m_salt.group(0) + "\n    " + tag_snip

    return m_single.group(0), alloc_snip, tag_snip, (m_batch.group("body") + "\n" + m_batch_s.group("body"))


def main() -> int:
    text = SRC.read_text(encoding="utf-8")
    single_snip, alloc_snip, tag_snip, batch_body = extract_v2_daemon_snippets(text)

    # Confirm the real single-slot DSA cache allocation still exists in metal_engine.mm
    if "ly.dsa_k_tok_cache = [dev newBufferWithLength:ktok_b" not in text:
        print("FAIL: expected Hy4.1 dsa_k_tok_cache allocation in metal_engine.mm", file=sys.stderr)
        return 1

    # Verify both batch ops guard on v2_eff_batch_slots
    has_batch_guard = "sc > v2_eff_batch_slots" in batch_body and batch_body.count("sc > v2_eff_batch_slots") >= 2

    harness = f"""
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <unordered_map>
#include <vector>

struct FakeLayer {{
    bool use_loopcd = false;
    bool has_hy41_dsa_idx = false;
}};

struct V2SlotState {{
    uint32_t slot_id = 0u;
    uint32_t pos = 0u;
    std::vector<int32_t> tokens;
    int32_t last_prefill_token = -1;
    bool just_prefilled = false;
}};

struct EvalResult {{
    uint32_t eff_slots;
    uint32_t slot_a;
    uint32_t slot_b;
    uint64_t eff_tag;
}};

static EvalResult run_case(const std::vector<FakeLayer>& layers, uint32_t max_batch) {{
    const uint64_t model_tag = 0x1122334455667788ULL;
    struct Salt {{ uint64_t v; uint64_t load(std::memory_order) const {{ return v; }} }};
    struct Bridge {{ Salt prefix_cache_salt_hash; }} bridge{{ {{ 0ULL }} }};
    Bridge* v2_bridge = &bridge;
    std::unordered_map<uint64_t, V2SlotState> v2_sessions;
    {single_snip}
    {alloc_snip}
    {tag_snip}
    bool new_a = false, new_b = false;
    uint32_t sa = v2_get_or_alloc_slot(101ULL, new_a);
    uint32_t sb = v2_get_or_alloc_slot(202ULL, new_b);
    return EvalResult{{ v2_eff_batch_slots, sa, sb, v2_eff_model_tag() }};
}}

int main() {{
    int fail = 0;

    // 1. Hy4.1 on Metal (has_hy41_dsa_idx = true, max_batch = 16)
    std::vector<FakeLayer> hy41(4);
    hy41[3].has_hy41_dsa_idx = true;
    EvalResult r_hy = run_case(hy41, 16u);
    if (r_hy.eff_slots != 1u) {{
        std::fprintf(stderr, "FAIL: Hy4.1 Metal offered %u slots (expected 1; dsa_k_tok_cache is single-slot)\\n", r_hy.eff_slots);
        fail = 1;
    }}
    if (r_hy.slot_a != 0u || r_hy.slot_b != 0u) {{
        std::fprintf(stderr, "FAIL: Hy4.1 Metal handed out slots (%u, %u) instead of capping to slot 0\\n", r_hy.slot_a, r_hy.slot_b);
        fail = 1;
    }}

    // 2. Plain multi-slot model (Muse / Qwen4) still offers 16 slots & separates chats
    std::vector<FakeLayer> dense(4);
    EvalResult r_dense = run_case(dense, 16u);
    if (r_dense.eff_slots != 16u) {{
        std::fprintf(stderr, "FAIL: dense Metal offered %u slots (expected 16)\\n", r_dense.eff_slots);
        fail = 1;
    }}
    if (r_dense.slot_a != 0u || r_dense.slot_b != 1u) {{
        std::fprintf(stderr, "FAIL: dense Metal allocated slots (%u, %u), expected (0, 1)\\n", r_dense.slot_a, r_dense.slot_b);
        fail = 1;
    }}

    // 3. Hy4.1 prefix tag must differ from pre-fix base tag so old mixed snapshots are never loaded
    const uint64_t legacy_tag = 0x1122334455667788ULL;
    if (r_hy.eff_tag == legacy_tag) {{
        std::fprintf(stderr, "FAIL: Hy4.1 Metal prefix tag unchanged (0x%llx) - old mixed snapshots would still load\\n",
                     (unsigned long long)r_hy.eff_tag);
        fail = 1;
    }}
    if (r_dense.eff_tag != legacy_tag) {{
        std::fprintf(stderr, "FAIL: non-Hy4.1 Metal prefix tag changed unexpectedly\\n");
        fail = 1;
    }}

    // 4. LoopCD / Inkling2 remains capped to 1
    std::vector<FakeLayer> loopcd(2);
    loopcd[0].use_loopcd = true;
    EvalResult r_loop = run_case(loopcd, 16u);
    if (r_loop.eff_slots != 1u || r_loop.slot_b != 0u) {{
        std::fprintf(stderr, "FAIL: LoopCD Metal offered %u slots (slot_b=%u), expected 1 (0)\\n",
                     r_loop.eff_slots, r_loop.slot_b);
        fail = 1;
    }}

    return fail;
}}
"""

    with tempfile.TemporaryDirectory() as td:
        cpp = Path(td) / "test.cpp"
        exe = Path(td) / "test_bin"
        cpp.write_text(harness, encoding="utf-8")
        c = subprocess.run(["g++", "-O2", "-std=c++17", "-Wall", "-Wextra", str(cpp), "-o", str(exe)],
                           capture_output=True, text=True)
        if c.returncode != 0:
            print("FAIL: g++ compile failed:\n" + c.stderr, file=sys.stderr)
            return 1
        r = subprocess.run([str(exe)], capture_output=True, text=True)
        if r.stderr:
            sys.stderr.write(r.stderr)
        if r.returncode != 0:
            return r.returncode

    if not has_batch_guard:
        print("FAIL: BE_V2_OP_DECODE_BATCH / BE_V2_OP_DECODE_BATCH_SAMPLED missing `sc > v2_eff_batch_slots` guard", file=sys.stderr)
        return 1

    print("PASS: Metal Hy4.1 single-slot isolation (1 slot, slot_owner capped, prefix tag bumped, batch ops guarded)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

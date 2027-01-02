#!/usr/bin/env python3
"""Host CPU test for Metal slot-0 drafter/MTP invalidation after batch/logprobs steps.

On the code before this fix:
  - BE_V2_OP_DECODE_BATCH (ragged & fallback) advances slot 0 (`v2_sess_pos`,
    `v2_sess_tokens`) without clearing `v2_df_ready` or `v2_mtp_ready`.
  - BE_V2_OP_DECODE_BATCH_SAMPLED (ragged & fallback) and BE_V2_OP_DECODE_LOGPROBS
    clear `v2_df_ready` but leave `v2_mtp_ready = true`.
  - `v2_flush_slot0_lcp_checkpoint` sets `can_df_save` from `v2_df_ready` without
    requiring the drafter's `kv_len` to match `v2_sess_pos`.

When Chat A (slot 0) batches with Chat B (slot 1) and later resumes solo or saves
a prefix checkpoint, DFlash2/DSpark/MTP can run with stale drafter KV or persist a
desynchronized companion drafter snapshot.

The MTP layer only misses the last hidden state then: one single step fetches it, and drafting goes on.

This test extracts the exact C++ update blocks directly from
`native/metal/metal_engine.mm`, compiles them with `g++`, and executes them.
"""

import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "native" / "metal" / "metal_engine.mm"


def extract_if_block(region: str, condition: str) -> str:
    idx = region.find(condition)
    if idx < 0:
        raise RuntimeError(f"Could not find `{condition}` in region")
    brace = region.find("{", idx)
    if brace < 0:
        raise RuntimeError(f"No opening brace for `{condition}`")
    depth = 0
    pos = brace
    while pos < len(region):
        ch = region[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return region[idx : pos + 1]
        pos += 1
    raise RuntimeError(f"Unclosed brace for `{condition}`")


def main() -> int:
    text = SRC.read_text(encoding="utf-8")

    m_flush = re.search(
        r"auto v2_flush_slot0_lcp_checkpoint\s*=\s*\[&\]\(\)\s*\{(?P<body>.*?)\n\s*\};",
        text,
        re.S,
    )
    m_batch = re.search(
        r"cur_op == BE_V2_OP_DECODE_BATCH\)\s*\{(?P<body>.*?)cur_op == BE_V2_OP_DECODE_LOGPROBS",
        text,
        re.S,
    )
    m_lp = re.search(
        r"cur_op == BE_V2_OP_DECODE_LOGPROBS\)\s*\{(?P<body>.*?)cur_op == BE_V2_OP_DECODE_BATCH_SAMPLED",
        text,
        re.S,
    )
    m_batch_s = re.search(
        r"cur_op == BE_V2_OP_DECODE_BATCH_SAMPLED\)\s*\{(?P<body>.*?)cur_op == BE_V2_OP_SAVE_PFX",
        text,
        re.S,
    )
    if not (m_flush and m_batch and m_lp and m_batch_s):
        print("FAIL: could not locate Metal V2 op blocks", file=sys.stderr)
        return 1

    batch_body = m_batch.group("body")
    lp_body = m_lp.group("body")
    batch_s_body = m_batch_s.group("body")
    flush_body = m_flush.group("body")
    m_plain = re.search(r"auto v2_slot0_stepped_plain\s*=\s*\[&\]\(\)\s*\{.*?\n\s*\};", text, re.S)
    if not m_plain:
        print("FAIL: could not locate v2_slot0_stepped_plain", file=sys.stderr)
        return 1
    plain = "FakeDraft mtp{ true, 3u }; bool v2_mtp_catch_up = false, mtp_kv_gap = false;\n        " + m_plain.group(0)

    m_mkvl = re.search(r"bag\.mkvl = .*?;", text)
    resets = re.findall(r"v2_mtp_ready = true;.*", text)
    if len(resets) != 3 or sum("mtp_kv_gap = false" in line for line in resets) != 2:
        print("FAIL: a cold read must end the draft layer's gap", file=sys.stderr)
        return 1

    m_eval = re.search(r"cur_op == BE_V2_OP_EVAL_LOGITS\)\s*\{(?P<body>.*?)cur_op == BE_V2_OP_DECODE_BATCH\)", text, re.S)
    if not m_eval or "v2_slot0_stepped_plain();" not in extract_if_block(m_eval.group("body"), "if (sl == 0u)"):
        print("FAIL: EVAL_LOGITS steps slot 0 without telling the drafters", file=sys.stderr)
        return 1

    b_ragged = extract_if_block(batch_body, "if (st.slot_id == 0u)")
    b_fallback = extract_if_block(batch_body, "if (sl == 0u)")
    lp_block = extract_if_block(lp_body, "if (sl == 0u)")
    bs_ragged = extract_if_block(batch_s_body, "if (st.slot_id == 0u)")
    bs_fallback = extract_if_block(batch_s_body, "if (sl == 0u)")

    # Extract lines defining can_df_save inside v2_flush_slot0_lcp_checkpoint
    m_can = re.search(r"(const uint32_t df_kvl[^\n]*\n\s*)?const bool can_df_save\s*=.*?;", flush_body, re.S)
    if not m_can:
        print("FAIL: could not locate can_df_save in v2_flush_slot0_lcp_checkpoint", file=sys.stderr)
        return 1
    can_df_snip = m_can.group(0)

    harness = f"""
#include <cstdint>
#include <cstdio>
#include <vector>

struct SlotSt {{
    uint32_t slot_id = 0u;
    uint32_t pos = 5u;
    std::vector<int32_t> tokens{{1, 2, 3, 4, 5}};
}};

struct FakeDraft {{
    bool loaded = false;
    uint32_t kv_len = 0u;
}};

int main() {{
    int fail = 0;

    // 1. BE_V2_OP_DECODE_BATCH ragged path on slot 0
    {{
        SlotSt st;
        uint32_t v2_sess_pos = 4u;
        std::vector<int32_t> v2_sess_tokens{{1, 2, 3, 4}};
        bool v2_df_ready = true;
        bool v2_mtp_ready = true;
        {plain}
        {b_ragged}
        if (v2_df_ready || !v2_mtp_catch_up || mtp.kv_len + 1u != v2_sess_pos) {{
            std::fprintf(stderr, "FAIL: DECODE_BATCH ragged left v2_df_ready=%d v2_mtp_catch_up=%d mtp.kv_len=%u on slot 0\\n",
                         (int)v2_df_ready, (int)v2_mtp_catch_up, mtp.kv_len);
            fail = 1;
        }}
    }}

    // 2. BE_V2_OP_DECODE_BATCH fallback path on slot 0
    {{
        uint32_t sl = 0u;
        uint32_t cur_pos = 5u;
        int32_t tok_v = 42;
        uint32_t v2_sess_pos = 4u;
        std::vector<int32_t> v2_sess_tokens{{1, 2, 3, 4}};
        bool v2_df_ready = true;
        bool v2_mtp_ready = true;
        {plain}
        {b_fallback}
        if (v2_df_ready || !v2_mtp_catch_up || mtp.kv_len + 1u != v2_sess_pos) {{
            std::fprintf(stderr, "FAIL: DECODE_BATCH fallback left v2_df_ready=%d v2_mtp_catch_up=%d mtp.kv_len=%u on slot 0\\n",
                         (int)v2_df_ready, (int)v2_mtp_catch_up, mtp.kv_len);
            fail = 1;
        }}
    }}

    // 3. BE_V2_OP_DECODE_LOGPROBS on slot 0
    {{
        uint32_t sl = 0u;
        uint32_t cur_pos = 4u;
        int32_t tok_v = 42;
        uint32_t v2_sess_pos = 4u;
        std::vector<int32_t> v2_sess_tokens{{1, 2, 3, 4}};
        bool v2_df_ready = true;
        bool v2_mtp_ready = true;
        {plain}
        {lp_block}
        (void)cur_pos;
        if (v2_df_ready || !v2_mtp_catch_up || mtp.kv_len + 1u != v2_sess_pos) {{
            std::fprintf(stderr, "FAIL: DECODE_LOGPROBS left v2_df_ready=%d v2_mtp_catch_up=%d mtp.kv_len=%u on slot 0\\n",
                         (int)v2_df_ready, (int)v2_mtp_catch_up, mtp.kv_len);
            fail = 1;
        }}
    }}

    // 4. BE_V2_OP_DECODE_BATCH_SAMPLED ragged path on slot 0
    {{
        SlotSt st;
        uint32_t v2_sess_pos = 4u;
        std::vector<int32_t> v2_sess_tokens{{1, 2, 3, 4}};
        bool v2_df_ready = true;
        bool v2_mtp_ready = true;
        {plain}
        {bs_ragged}
        if (v2_df_ready || !v2_mtp_catch_up || mtp.kv_len + 1u != v2_sess_pos) {{
            std::fprintf(stderr, "FAIL: DECODE_BATCH_SAMPLED ragged left v2_df_ready=%d v2_mtp_catch_up=%d mtp.kv_len=%u on slot 0\\n",
                         (int)v2_df_ready, (int)v2_mtp_catch_up, mtp.kv_len);
            fail = 1;
        }}
    }}

    // 5. BE_V2_OP_DECODE_BATCH_SAMPLED fallback path on slot 0
    {{
        uint32_t sl = 0u;
        uint32_t cur_pos = 5u;
        int32_t tok_v = 42;
        uint32_t v2_sess_pos = 4u;
        std::vector<int32_t> v2_sess_tokens{{1, 2, 3, 4}};
        bool v2_df_ready = true;
        bool v2_mtp_ready = true;
        {plain}
        {bs_fallback}
        if (v2_df_ready || !v2_mtp_catch_up || mtp.kv_len + 1u != v2_sess_pos) {{
            std::fprintf(stderr, "FAIL: DECODE_BATCH_SAMPLED fallback left v2_df_ready=%d v2_mtp_catch_up=%d mtp.kv_len=%u on slot 0\\n",
                         (int)v2_df_ready, (int)v2_mtp_catch_up, mtp.kv_len);
            fail = 1;
        }}
    }}

    // A draft layer with a gap drafts on, but its K/V isn't saved with the prompt.
    {{
        bool v2_df_ready = true, v2_mtp_ready = true;
        uint32_t v2_sess_pos = 25u;
        {plain}
        struct {{ uint32_t mkvl = 9u; }} bag;
        const uint32_t sl = 0u;
        const bool save_mtp_kv = true;
        mtp.kv_len = 24u;
        {m_mkvl.group(0)}
        const uint32_t before = bag.mkvl;
        v2_slot0_stepped_plain();
        {m_mkvl.group(0)}
        if (before != 24u || bag.mkvl != 0u || !v2_mtp_catch_up) {{
            std::fprintf(stderr, "FAIL: saved draft K/V length %u before and %u after a shared step\\n", before, bag.mkvl);
            fail = 1;
        }}
    }}

    // 6. v2_flush_slot0_lcp_checkpoint must refuse companion drafter save when kv_len != v2_sess_pos
    {{
        bool spec_on = true;
        bool v2_df_ready = true;
        FakeDraft df2{{ true, 10u }};
        FakeDraft dspark{{ false, 0u }};
        uint32_t v2_sess_pos = 25u; // stale df2.kv_len (10 != 25)
        {can_df_snip}
        if (can_df_save) {{
            std::fprintf(stderr, "FAIL: can_df_save allowed saving stale drafter KV (kv_len=%u != v2_sess_pos=%u)\\n",
                         df2.kv_len, v2_sess_pos);
            fail = 1;
        }}
    }}

    // 7. v2_flush_slot0_lcp_checkpoint still allows companion drafter save when synchronized
    {{
        bool spec_on = true;
        bool v2_df_ready = true;
        FakeDraft df2{{ true, 25u }};
        FakeDraft dspark{{ false, 0u }};
        uint32_t v2_sess_pos = 25u;
        {can_df_snip}
        if (!can_df_save) {{
            std::fprintf(stderr, "FAIL: can_df_save unexpectedly rejected synchronized drafter KV\\n");
            fail = 1;
        }}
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

    print("PASS: Metal slot-0 batch/logprobs stops DFlash/DSpark, sends MTP through one catch-up step, and guards can_df_save")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

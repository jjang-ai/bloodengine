#!/usr/bin/env python3
"""T5: useful-output and needle-recall quality gate (docs/QUALITY-TEST.md).

Complements scripts/accuracy_test.py (pinned CPU greedy parity on one BF16 model)
by checking whether any chat model (GGUF or safetensors, any backend or quantization)
produces genuinely useful, non-degenerate answers across deterministic tasks:
  - reasoning_math: multi-step arithmetic word problem checking exact FINAL value.
  - json_extract_schema: strict JSON key/type/value extraction.
  - needle_1k_mid: ~1K-token needle-in-a-haystack passkey recall at 50% depth.
  - needle_2p8k_late: ~2.8K-token needle-in-a-haystack passkey recall at 70% depth.
  - needle_8k_{start,mid,end}: added automatically when --max-context >= 10240.
  - needle_16k_{start,mid,end}: added automatically when --max-context >= 20480.
  - coding_merge_intervals: opt-in (--run-code) pure-Python coding check run via
    python -I in an empty temp dir with a cleaned environment and CPU/memory/time
    limits (best-effort isolation only, NOT a security sandbox).

Every check uses a fixed nonce list for direct cross-run comparability, requires
natural EOS (finish_reason == "stop"), and rejects both doubled-word stutter and
4-gram repetition collapse. Optional --reference-url (e.g. a second server like
llama.cpp) or --reference-report compares against a baseline so "worse than
reference" fails while "wrong in both" is reported without failing.

Python 3.9+, standard library only.
Exit codes: 0 = passed (no regressions), 1 = regression or server error, 2 = bad arguments.
"""
import argparse
import ast
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

from server_test import Failed, OPENER, ROOT, Server, interrupted

FILLER_PARAGRAPH = (
    "In distributed storage clusters, periodic compaction merges immutable log "
    "segments into sorted runs while background scrubbers verify checksums "
    "across replicas. Telemetry pipelines aggregate latency histograms at "
    "ten-second intervals so operators can distinguish tail jitter from steady "
    "throughput drift. Scheduling queues balance short interactive queries "
    "against batch maintenance jobs without starving either workload."
)

# Fixed per-case nonces and passkeys keep prompts byte-identical across runs and servers
# so two engines can be compared directly without prompt-cache reuse between cases.
FIXED_CASES_META = {
    "reasoning_math": {"nonce": "Q1-7A3F"},
    "json_extract_schema": {"nonce": "Q2-4C9E"},
    "needle_1k_mid": {"nonce": "Q3-8B2D", "passkey": "4927-8135", "paragraphs": 16, "depth": 0.50},
    "needle_2p8k_late": {"nonce": "Q4-1F6A", "passkey": "7314-2689", "paragraphs": 42, "depth": 0.70},
    "needle_8k_start": {"nonce": "Q5-9D4C", "passkey": "3852-9140", "paragraphs": 110, "depth": 0.15},
    "needle_8k_mid": {"nonce": "Q6-2E7B", "passkey": "6419-5073", "paragraphs": 110, "depth": 0.50},
    "needle_8k_end": {"nonce": "Q7-5A8D", "passkey": "8293-4167", "paragraphs": 110, "depth": 0.88},
    "needle_16k_start": {"nonce": "Q8-3C1F", "passkey": "2741-6908", "paragraphs": 216, "depth": 0.15},
    "needle_16k_mid": {"nonce": "Q9-6F5B", "passkey": "5186-3429", "paragraphs": 216, "depth": 0.50},
    "needle_16k_end": {"nonce": "Q10-0E9A", "passkey": "9635-1842", "paragraphs": 216, "depth": 0.88},
    "coding_merge_intervals": {"nonce": "Q11-3B8E"},
}

FORBIDDEN_CODE_NAMES = frozenset({
    "__import__", "breakpoint", "compile", "delattr", "dir", "eval", "exec",
    "getattr", "globals", "input", "locals", "memoryview", "object", "open",
    "setattr", "type", "vars",
})

FORBIDDEN_CODE_ATTRS = frozenset({
    "ag_await", "ag_code", "ag_frame", "cr_await", "cr_code", "cr_frame",
    "f_back", "f_builtins", "f_code", "f_globals", "f_locals",
    "func_closure", "func_code", "func_globals",
    "gi_code", "gi_frame", "gi_yieldfrom", "tb_frame", "tb_next",
})

MAX_CANDIDATE_CODE_BYTES = 16384

CODE_HARNESS_TEMPLATE = r"""
import sys
try:
    import resource
except ImportError:
    resource = None

def _apply_limits():
    if resource is None:
        return
    for name, soft, hard in (
        ("RLIMIT_CPU", {cpu_limit}, {cpu_limit}),
        ("RLIMIT_CORE", 0, 0),
        ("RLIMIT_FSIZE", 0, 0),
        ("RLIMIT_AS", 512 * 1024 * 1024, 512 * 1024 * 1024),
    ):
        lim = getattr(resource, name, None)
        if lim is not None:
            try:
                cur_soft, cur_hard = resource.getrlimit(lim)
                if cur_hard != resource.RLIM_INFINITY:
                    hard = min(hard, cur_hard)
                soft = min(soft, hard)
                resource.setrlimit(lim, (soft, hard))
            except (OSError, ValueError):
                pass

_apply_limits()

_CODE = {code_repr}
_NS = {{"__builtins__": {{
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
    "divmod": divmod, "enumerate": enumerate, "filter": filter, "float": float,
    "int": int, "isinstance": isinstance, "iter": iter, "len": len,
    "list": list, "map": map, "max": max, "min": min, "next": next,
    "pow": pow, "range": range, "reversed": reversed, "round": round,
    "set": set, "slice": slice, "sorted": sorted, "str": str, "sum": sum,
    "tuple": tuple, "zip": zip, "IndexError": IndexError, "KeyError": KeyError,
    "StopIteration": StopIteration, "TypeError": TypeError, "ValueError": ValueError,
}}}}
exec(compile(_CODE, "<candidate>", "exec"), _NS, _NS)
_fn = _NS.get("merge_intervals")
if not callable(_fn):
    sys.stderr.write("merge_intervals is not defined or callable\n")
    sys.exit(2)

_TESTS = [
    ([], []),
    ([[5, 7]], [[5, 7]]),
    ([[1, 3], [8, 10], [2, 6], [15, 18]], [[1, 6], [8, 10], [15, 18]]),
    ([[1, 4], [4, 5]], [[1, 5]]),
    ([[1, 10], [2, 3], [4, 8]], [[1, 10]]),
    ([[-5, -1], [-3, 2], [-3, 2], [4, 6]], [[-5, 2], [4, 6]]),
]
for _idx, (_inp, _want) in enumerate(_TESTS):
    _got = _fn([list(pair) for pair in _inp])
    if type(_got) is not list:
        sys.stderr.write(f"case {{_idx}}: expected list, got {{type(_got).__name__}}\n")
        sys.exit(3)
    if _got != _want or any(
        type(item) is not list or len(item) != 2 or type(item[0]) is not int or type(item[1]) is not int
        for item in _got
    ):
        sys.stderr.write(f"case {{_idx}}: expected {{_want!r}}, got {{_got!r}}\n")
        sys.exit(4)

print({sentinel_repr})
"""


def repetition_issue(text, ngram=4, threshold=6):
    """Detect both doubled-word stutter (#285) and 4-gram repetition collapse."""
    lowered = text.lower()
    tripled = re.search(r"(?<![a-z0-9_/'-])([a-z]{2,})(?:[ \t]+\1){2,}(?![a-z0-9_/'-])", lowered)
    if tripled:
        return f"tripled word stutter detected ({tripled.group(1)!r})"
    doubled = re.findall(r"(?<![a-z0-9_/'-])([a-z]{2,})[ \t]+\1(?![a-z0-9_/'-])", lowered)
    words = re.findall(r"\S+", lowered)
    if len(doubled) >= 2 or (len(words) <= 24 and len(doubled) >= 1):
        return f"doubled word stutter detected ({len(doubled)} adjacent repeat(s): {doubled[0]!r})"

    if len(words) >= max(24, ngram * threshold):
        counts = Counter(tuple(words[i:i + ngram]) for i in range(len(words) - ngram + 1))
        top_gram, top_count = counts.most_common(1)[0]
        if top_count >= threshold:
            return f"repetition collapse detected ({top_count}x {' '.join(top_gram)!r})"
    return None


def verify_math_answer(text, expected=320):
    matches = re.findall(r"FINAL\s*:\s*[*`]*(-?\d+(?:[.,]\d+)*)[*`]*", text, re.IGNORECASE)
    if not matches:
        return False, "missing FINAL: <number> line"
    raw = matches[-1]
    if raw != str(expected):
        return False, f"expected FINAL: {expected}, got {raw}"
    return True, ""


def verify_json_schema(text):
    raw = text.strip()
    m = re.fullmatch(r"```(?:json)?\s*\n?(.*?)```", raw, re.DOTALL | re.IGNORECASE)
    if m:
        raw = m.group(1).strip()
    try:
        obj = json.loads(raw)
    except ValueError:
        return False, "response is not valid JSON"
    if not isinstance(obj, dict):
        return False, "JSON root must be an object"
    expected_keys = {"device", "memory_gb", "ports"}
    if set(obj.keys()) != expected_keys:
        return False, f"unexpected JSON keys: {sorted(obj.keys())}"
    if obj["device"] != "DemoGPU 3200":
        return False, f"wrong device value: {obj['device']!r}"
    if type(obj["memory_gb"]) is not int or obj["memory_gb"] != 32:
        return False, f"wrong memory_gb value: {obj['memory_gb']!r}"
    ports = obj["ports"]
    if not isinstance(ports, list) or not all(type(x) is int for x in ports) or ports != [8080, 9090]:
        return False, f"wrong ports value: {ports!r}"
    return True, ""


def extract_python_code(text):
    """Extract a Python function snippet from a fenced block or plain definition."""
    blocks = re.findall(r"```(?:python3?|py)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    for block in reversed(blocks):
        if "def merge_intervals" in block:
            return block.strip(), ""
    if blocks:
        return blocks[-1].strip(), ""
    if "def merge_intervals" in text:
        return text.strip(), ""
    return None, "missing Python merge_intervals function"


def _has_def_time_eval(expr):
    if expr is None:
        return False
    eval_nodes = (
        ast.Call, ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp,
        ast.Await, ast.Yield, ast.YieldFrom,
    )
    return any(isinstance(sub, eval_nodes) for sub in ast.walk(expr))


def check_code_ast(code):
    """Reject imports, dunder/frame attributes, forbidden builtins, decorators, and def-time eval."""
    if len(code.encode("utf-8")) > MAX_CANDIDATE_CODE_BYTES:
        return False, "candidate code exceeds size limit"
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"Python syntax error: {exc.msg}"
    except (ValueError, RecursionError, MemoryError) as exc:
        return False, f"Python parse error: {type(exc).__name__}"

    has_target = False
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef):
            if stmt.name == "merge_intervals":
                has_target = True
        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            continue
        else:
            return False, f"disallowed top-level statement: {type(stmt).__name__}"
    if not has_target:
        return False, "missing top-level def merge_intervals"

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return False, "imports are not allowed in coding check"
        if isinstance(node, (ast.ClassDef, ast.AsyncFunctionDef)):
            return False, f"disallowed construct: {type(node).__name__}"
        if isinstance(node, ast.FunctionDef):
            if node.decorator_list:
                return False, "decorators are not allowed in coding check"
            for default in list(node.args.defaults) + list(node.args.kw_defaults):
                if _has_def_time_eval(default):
                    return False, "disallowed executable default argument expression"
            ann_nodes = [node.returns] + [
                arg.annotation for arg in (
                    list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs)
                    + ([node.args.vararg] if node.args.vararg else [])
                    + ([node.args.kwarg] if node.args.kwarg else [])
                )
            ]
            for ann in ann_nodes:
                if _has_def_time_eval(ann):
                    return False, "disallowed executable annotation expression"
        if isinstance(node, ast.Attribute) and (node.attr.startswith("_") or node.attr in FORBIDDEN_CODE_ATTRS):
            return False, f"disallowed attribute: {node.attr}"
        if isinstance(node, ast.Name) and (node.id in FORBIDDEN_CODE_NAMES or node.id.startswith("__")):
            return False, f"disallowed identifier: {node.id}"
    return True, ""


def clean_code_env(tmpdir):
    """Build a minimal environment for isolated Python subprocess execution."""
    env = {"PYTHONDONTWRITEBYTECODE": "1", "TMPDIR": tmpdir, "TMP": tmpdir, "TEMP": tmpdir}
    if os.name == "nt":
        for key in ("SYSTEMROOT", "COMSPEC", "WINDIR"):
            if key in os.environ:
                env[key] = os.environ[key]
    else:
        env["LC_ALL"] = "C"
    return env


def verify_coding_merge_intervals(text, timeout_s=5.0):
    """Run model-written merge_intervals via python -I in an empty temp dir (not a sandbox)."""
    code, err = extract_python_code(text)
    if err:
        return False, err
    ok, ast_err = check_code_ast(code)
    if not ok:
        return False, ast_err

    sentinel = f"BE_CODE_OK_{secrets.token_hex(16)}"
    cpu_limit = max(1, int(math.ceil(timeout_s)))
    harness = CODE_HARNESS_TEMPLATE.format(
        cpu_limit=cpu_limit,
        code_repr=repr(code),
        sentinel_repr=repr(sentinel),
    )
    with tempfile.TemporaryDirectory(prefix="be-quality-code-") as tmpdir:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", harness],
                cwd=tmpdir,
                env=clean_code_env(tmpdir),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return False, f"candidate code timed out after {timeout_s:.1f}s"
        except OSError as exc:
            reason = exc.strerror or type(exc).__name__
            return False, f"failed to launch isolated Python subprocess: {reason}"

        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip().splitlines()
            msg = detail[-1][:160] if detail else f"exit code {proc.returncode}"
            for secret_path in (tmpdir, sys.executable):
                if secret_path:
                    msg = msg.replace(secret_path, "<redacted>")
            return False, f"candidate code failed tests: {msg}"
    if proc.stdout.strip() != sentinel:
        return False, "candidate code produced unexpected stdout"
    return True, ""


def build_haystack_prompt(nonce, paragraphs, depth_fraction, passkey):
    insert_at = max(1, min(paragraphs - 1, int(paragraphs * depth_fraction)))
    parts = []
    for idx in range(paragraphs):
        if idx == insert_at:
            parts.append(
                f"Section {idx + 1}: The verified archive passkey is {passkey}. "
                f"Record {passkey} accurately for the audit log."
            )
        else:
            parts.append(f"Section {idx + 1}: {FILLER_PARAGRAPH}")
    body = "\n\n".join(parts)
    return (
        f"[case {nonce}]\n\n"
        f"{body}\n\n"
        "Question: What is the exact verified archive passkey mentioned in the text above? "
        "Reply with ONLY the passkey digits and hyphen (for example 1234-5678)."
    )


def build_cases(max_context=4096, run_code=False):
    cases = [
        {
            "id": "reasoning_math",
            "nonce": FIXED_CASES_META["reasoning_math"]["nonce"],
            "prompt": (
                f"[case {FIXED_CASES_META['reasoning_math']['nonce']}] "
                "A workshop runs 4 machines. Each machine finishes 16 parts per hour. "
                "How many total parts do all 4 machines finish in 5 hours? "
                "Show brief steps and end your reply with `FINAL: <number>`."
            ),
            "max_tokens": 192,
            "verify": lambda text: verify_math_answer(text, 320),
        },
        {
            "id": "json_extract_schema",
            "nonce": FIXED_CASES_META["json_extract_schema"]["nonce"],
            "prompt": (
                f"[case {FIXED_CASES_META['json_extract_schema']['nonce']}] "
                "Extract the hardware specification below as ONLY a valid JSON object "
                'with exact keys "device" (string), "memory_gb" (integer), and '
                '"ports" (array of integers). Do not add any other keys or commentary.\n\n'
                "Text: The test node uses a DemoGPU 3200 with 32 GB of memory and "
                "listens on ports 8080 and 9090."
            ),
            "max_tokens": 128,
            "verify": verify_json_schema,
        },
    ]
    needle_ids = ["needle_1k_mid", "needle_2p8k_late"]
    if max_context >= 10240:
        needle_ids += ["needle_8k_start", "needle_8k_mid", "needle_8k_end"]
    if max_context >= 20480:
        needle_ids += ["needle_16k_start", "needle_16k_mid", "needle_16k_end"]
    for cid in needle_ids:
        meta = FIXED_CASES_META[cid]
        key = meta["passkey"]
        cases.append({
            "id": cid,
            "nonce": meta["nonce"],
            "prompt": build_haystack_prompt(meta["nonce"], meta["paragraphs"], meta["depth"], key),
            "max_tokens": 48,
            "verify": lambda text, expected=key: (
                (True, "")
                if re.search(rf"(?<!\d){re.escape(expected)}(?!\d)", text)
                else (False, f"passkey {expected} not found in reply")
            ),
        })
    if run_code:
        nonce = FIXED_CASES_META["coding_merge_intervals"]["nonce"]
        cases.append({
            "id": "coding_merge_intervals",
            "nonce": nonce,
            "prompt": (
                f"[case {nonce}] "
                "Write a Python function `merge_intervals(intervals)` that takes a list of "
                "`[start, end]` integer intervals (possibly unsorted, overlapping, or touching) "
                "and returns a new list of merged `[start, end]` integer lists sorted by start. "
                "Use only plain Python built-ins with no imports, no print statements, and no example usage. "
                "Reply with ONLY the function inside a single ```python code block."
            ),
            "max_tokens": 256,
            "verify": verify_coding_merge_intervals,
        })
    return cases


def post_chat(base_url, model_id, prompt, max_tokens, seed, timeout):
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "top_p": 1.0,
        "top_k": 0,
        "seed": seed,
        "max_tokens": max_tokens,
        "stream": False,
        "ignore_eos": False,
        "cache_prompt": False,
        "skip_prefix_cache": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    base = base_url.rstrip("/")
    url = (base + "/chat/completions") if base.endswith("/v1") else (base + "/v1/chat/completions")
    request = urllib.request.Request(
        url,
        json.dumps(payload).encode("utf-8"),
        {"Content-Type": "application/json"},
    )
    with OPENER.open(request, timeout=timeout) as response:
        return json.load(response)


def run_case(base_url, model_id, case, seed, timeout):
    prompt_sha = hashlib.sha256(case["prompt"].encode("utf-8")).hexdigest()[:16]
    row = {
        "case": case["id"],
        "nonce": case["nonce"],
        "prompt_sha256": prompt_sha,
        "max_tokens": case["max_tokens"],
    }
    errors = []
    transport_error = False
    t0 = time.perf_counter()
    try:
        answer = post_chat(base_url, model_id, case["prompt"], case["max_tokens"], seed, timeout)
        row["wall_s"] = round(time.perf_counter() - t0, 3)
        choice = answer["choices"][0]
        message = choice.get("message") or {}
        text = message.get("content")
        finish_reason = choice.get("finish_reason")
        usage = answer.get("usage") or {}
        row["finish_reason"] = finish_reason
        row["prompt_tokens"] = usage.get("prompt_tokens")
        row["completion_tokens"] = usage.get("completion_tokens")
        if not isinstance(text, str) or not text.strip():
            errors.append("empty completion content")
        else:
            row["preview"] = text.strip().replace("\n", " ")[:120]
            if finish_reason != "stop":
                errors.append(f"expected natural EOS finish_reason='stop', got {finish_reason!r}")
            rep_err = repetition_issue(text)
            if rep_err:
                errors.append(rep_err)
            ok, reason = case["verify"](text)
            if not ok:
                errors.append(reason)
    except urllib.error.HTTPError as exc:
        row["wall_s"] = round(time.perf_counter() - t0, 3)
        transport_error = True
        errors.append(f"API request failed (HTTP {exc.code})")
    except (OSError, ValueError, TypeError, KeyError, IndexError):
        row["wall_s"] = round(time.perf_counter() - t0, 3)
        transport_error = True
        errors.append("unexpected API response or connection failure")
    row["transport_error"] = transport_error
    row["errors"] = errors
    row["pass"] = not errors
    return row


def load_reference_report(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("reference report must be a JSON object")
    cases = data.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("reference report has no cases")
    by_id = {}
    for item in cases:
        if not isinstance(item, dict):
            raise ValueError("invalid case entry in reference report")
        cid = item.get("case")
        if not isinstance(cid, str) or type(item.get("pass")) is not bool:
            raise ValueError("invalid case entry in reference report")
        by_id[cid] = item
    return by_id


def classify_with_reference(cand_row, ref_row):
    """Compare candidate against reference: regressions and transport errors always fail."""
    if cand_row.get("transport_error"):
        return "candidate_error", True
    if ref_row is None:
        return ("pass" if cand_row["pass"] else "fail"), (not cand_row["pass"])
    if ref_row.get("transport_error"):
        return "reference_error", True
    cand_ok = cand_row["pass"]
    ref_ok = ref_row["pass"]
    if cand_ok and ref_ok:
        return "pass", False
    if (not cand_ok) and ref_ok:
        return "regression", True
    if (not cand_ok) and (not ref_ok):
        return "both_failed", False
    return "improved", False


def set_server_max_context(server, max_context):
    cmd = list(server.command)
    if "--max-context" in cmd:
        idx = cmd.index("--max-context")
        if idx + 1 < len(cmd):
            cmd[idx + 1] = str(max_context)
    else:
        cmd += ["--max-context", str(max_context)]
    server.command = cmd


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="local safetensors folder or .gguf file")
    parser.add_argument("--engine", help="bloodengine executable; defaults to repository build or PATH")
    parser.add_argument("--backend", default="auto", help="backend (auto, metal, cuda, vulkan)")
    parser.add_argument("--engine-lib", help="explicit native engine library path")
    parser.add_argument("--kv-cache", default="auto", help="KV cache mode (auto uses backend default)")
    parser.add_argument("--max-context", type=int, default=4096,
                        help="server context window (default 4096; >=10240 adds 8K recall, >=20480 adds 16K recall)")
    parser.add_argument("--seed", type=int, default=0, help="deterministic seed for greedy decoding")
    parser.add_argument("--checks", default="", help="comma-separated subset of checks to run")
    parser.add_argument(
        "--run-code",
        action="store_true",
        help=(
            "opt-in: add coding_merge_intervals and execute model-written Python with python -I "
            "in an empty temporary folder, cleaned environment, and CPU/memory/time limits "
            "(best-effort isolation only; NOT a security sandbox)"
        ),
    )
    parser.add_argument("--reference-url", default=None,
                        help="optional baseline OpenAI-compatible server URL (e.g. llama.cpp on same model)")
    parser.add_argument("--reference-model", default="reference",
                        help="model field sent to --reference-url (default: reference)")
    parser.add_argument("--reference-report", type=Path, default=None,
                        help="optional saved --json report from a baseline run to compare against")
    parser.add_argument("--timeout", type=float, default=180.0, help="startup/request timeout in seconds")
    parser.add_argument("--json", action="store_true", help="emit a path-free JSON report")
    args = parser.parse_args(argv)

    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("timeout must be positive")
    if args.max_context < 4096:
        parser.error("--max-context must be at least 4096")
    if args.reference_url and args.reference_report:
        parser.error("use either --reference-url or --reference-report, not both")
    if not args.model.exists():
        parser.error("model path does not exist")
    if args.model.is_file() and args.model.suffix.lower() != ".gguf":
        parser.error("model file must be a .gguf file or a safetensors directory")

    built = os.path.join(ROOT, "bloodengine.exe" if os.name == "nt" else "bloodengine")
    engine = args.engine or (built if os.path.isfile(built) else shutil.which("bloodengine"))
    if not engine or not os.path.isfile(engine):
        parser.error("bloodengine executable not found")

    cases = build_cases(args.max_context, run_code=args.run_code)
    valid_ids = tuple(c["id"] for c in cases)
    if args.checks:
        wanted = [c.strip() for c in args.checks.split(",") if c.strip()]
        if not wanted:
            parser.error("--checks must name at least one check")
        if "coding_merge_intervals" in wanted and not args.run_code:
            parser.error("coding_merge_intervals executes model-written code and requires --run-code")
        unknown = [c for c in wanted if c not in valid_ids]
        if unknown:
            parser.error(f"unknown check(s) for max-context={args.max_context}: {', '.join(unknown)}; valid: {', '.join(valid_ids)}")
        cases = [c for c in cases if c["id"] in wanted]

    ref_by_id = {}
    ref_mode = "none"
    if args.reference_report:
        try:
            ref_by_id = load_reference_report(args.reference_report)
            ref_mode = "report"
        except (OSError, ValueError) as exc:
            parser.error(f"invalid --reference-report: {exc}")
    elif args.reference_url:
        ref_mode = "server"

    for sig_name in ("SIGINT", "SIGTERM", "SIGHUP"):
        if hasattr(signal, sig_name):
            signal.signal(getattr(signal, sig_name), interrupted)

    serve_args = ["--host", "127.0.0.1", "--spec", "off"]
    if args.backend != "auto":
        serve_args += ["--backend", args.backend]
    if args.kv_cache != "auto":
        serve_args += ["--kv-cache", args.kv_cache]
    if args.engine_lib:
        serve_args += ["--engine-lib", args.engine_lib]

    fmt = "gguf" if args.model.is_file() else "safetensors"
    report = {
        "tool": "bloodengine quality gate (T5)",
        "model_name": args.model.resolve().name,
        "format": fmt,
        "backend": args.backend,
        "kv_cache": args.kv_cache,
        "max_context": args.max_context,
        "run_code": bool(args.run_code),
        "seed": args.seed,
        "reference_mode": ref_mode,
        "cases": [],
        "errors": [],
    }
    with tempfile.TemporaryFile(mode="w+") as log:
        server = Server(os.path.abspath(engine), str(args.model.resolve()), serve_args, args.timeout, log)
        set_server_max_context(server, args.max_context)
        try:
            server.start()
            cand_url = f"http://127.0.0.1:{server.port}"
            for case in cases:
                if not server.running():
                    report["errors"].append("isolated server exited before completing all checks")
                    break
                row = run_case(cand_url, "quality-test", case, args.seed, args.timeout)
                ref_row = None
                if ref_mode == "server":
                    ref_row = run_case(args.reference_url, args.reference_model, case, args.seed, args.timeout)
                elif ref_mode == "report":
                    ref_row = ref_by_id.get(case["id"])
                status, failed_gate = classify_with_reference(row, ref_row)
                row["status"] = status
                row["gate_failed"] = failed_gate
                if row.get("transport_error"):
                    report["errors"].append(f"candidate server request failed on {case['id']}")
                if ref_row is not None:
                    row["reference_pass"] = ref_row["pass"]
                    row["reference_errors"] = ref_row.get("errors", [])
                    if ref_row.get("transport_error"):
                        report["errors"].append(f"reference server request failed on {case['id']}")
                report["cases"].append(row)
            if server.running():
                server.stop_cleanly()
            else:
                report["errors"].append("isolated server exited unexpectedly")
        except (Failed, OSError, ValueError):
            report["errors"].append("isolated engine failed to start or stop cleanly")
        finally:
            try:
                server.stop()
            except (Failed, OSError):
                report["errors"].append("isolated engine required forced cleanup")

    report["passed"] = sum(row["pass"] for row in report["cases"])
    report["regressions"] = sum(row.get("status") == "regression" for row in report["cases"])
    report["both_failed"] = sum(row.get("status") == "both_failed" for row in report["cases"])
    report["total"] = len(cases)
    completed_all = len(report["cases"]) == len(cases)
    gate_failures = sum(bool(row.get("gate_failed")) for row in report["cases"])
    report["pass"] = completed_all and gate_failures == 0 and not report["errors"]

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        for row in report["cases"]:
            label = row["status"].upper()
            print(f"{label:11s} {row['case']} ({row.get('wall_s', 0):.2f}s)")
            for error in row["errors"]:
                print(f"  {error}")
        for error in report["errors"]:
            print(f"FAIL        {error}")
        if ref_mode != "none":
            print(
                f"{report['passed']}/{report['total']} passed, "
                f"{report['regressions']} regressions, {report['both_failed']} both-failed "
                f"({fmt}, {args.backend}, ref={ref_mode})"
            )
        else:
            print(f"{report['passed']}/{report['total']} quality checks passed ({fmt}, {args.backend})")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())

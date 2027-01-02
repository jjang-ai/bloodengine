#!/usr/bin/env python3
"""benchmark.py — T6: same benchmark for everyone.

One command that records machine, commit, model, flags and the median of N
runs, so results from two people can be compared directly (docs/ROADMAP.md T6).

What it does:
  1. Starts `bloodengine serve` on a free port with engine-default settings
     (plus `--max-context` sized to the suite, and any `--serve-args`).
  2. Waits for /health, then runs a fixed prompt suite over the
     OpenAI-compatible /v1/chat/completions SSE endpoint.
  3. Each request gets a unique `[bench ...]` nonce prefix so it cannot
     reuse the entire prompt; fixed chat-template tokens may still be cached.
  4. Reports per-test medians of client-visible TTFT, total wall time,
     end-to-end output tokens/s, and server-reported prefill/decode rates
     where available, plus a header block (machine, OS, git commit, binary,
     model, serve flags, date, reps, tier).

Usage:
  python3 scripts/benchmark.py --model /path/to/model
  python3 scripts/benchmark.py --model /path/to/model --tier full  # +29k/58k prefill
  python3 scripts/benchmark.py --model /path/to/model --reps 5 --serve-args "--spec mtp"
  python3 scripts/benchmark.py --model /path/to/model.gguf --engine ./bloodengine --json

Requires: Python 3.9+ (stdlib only), a built `bloodengine` binary
(`blood build bloodengine.cli.main -o ./bloodengine`) and a model path.
Progress goes to stderr; the report (table or --json) goes to stdout.
Serve logs go to the system temp dir as bloodengine-bench-serve.log.

Exit codes: 0 = all tests ok, 2 = one or more tests errored.

Copyright (c) 2026 Jinho Jang (jjang-ai)
Licensed under the MIT License.
"""

import argparse
import json
import math
import os
import platform
import shlex
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Fixed prompt corpus. Identical on every machine — do not "improve" it,
# comparability depends on byte-identical prompts.
PARA = ("The quick brown fox jumps over the lazy dog. Machine learning models "
        "process tokens through transformer layers with attention mechanisms. ")

# (name, target prompt tokens, max_tokens). Prefill tiers use tiny max_tokens
# because only TTFT/prefill rate matters there.
SUITE_DEFAULT = [
    ("decode_short", 64, 256),
    ("decode_med", 2000, 256),
    ("prefill_8k", 8000, 8),
]
SUITE_FULL = SUITE_DEFAULT + [
    ("prefill_29k", 29000, 8),
    ("prefill_58k", 58000, 8),
]


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def out(msg):
    print(msg, flush=True)


def shorten(p):
    """Replace $HOME with ~ so reports don't leak the user's name."""
    return p.replace(os.path.expanduser("~"), "~")


def machine_info():
    info = {"system": platform.system(), "release": platform.release(),
            "machine": platform.machine()}
    if info["system"] == "Darwin":
        for key, name in (("hw.model", "model"), ("machdep.cpu.brand_string", "cpu"),
                          ("hw.memsize", "mem_bytes")):
            try:
                out = subprocess.run(["sysctl", "-n", key], capture_output=True,
                                     text=True, timeout=5).stdout.strip()
                if key == "hw.memsize":
                    info[name] = "%.1f GB" % (int(out) / 2**30)
                else:
                    info[name] = out
            except Exception:
                pass
    elif info["system"] == "Linux":
        try:
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.startswith("model name"):
                        info["cpu"] = line.split(":", 1)[1].strip()
                        break
        except OSError:
            pass
        if shutil.which("nvidia-smi"):
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=name,memory.total",
                     "--format=csv,noheader"], capture_output=True, text=True,
                    timeout=10).stdout.strip()
                if out:
                    info["gpu"] = out.replace("\n", "; ")
            except Exception:
                pass
    info["processor"] = platform.processor() or "unknown"
    return info


def git_commit():
    """HEAD of the checkout containing this script — identifies the source
    tree the benchmark ran from, not necessarily the binary's build commit.
    '+dirty' marks uncommitted changes to tracked files."""
    try:
        res = subprocess.run(["git", "-C", REPO_ROOT, "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        if res.returncode == 0:
            sha = res.stdout.strip()
            st = subprocess.run(["git", "-C", REPO_ROOT, "status",
                                 "--porcelain", "--untracked-files=no"],
                                capture_output=True, text=True, timeout=10)
            if st.returncode == 0 and st.stdout.strip():
                sha += "+dirty"
            return sha
    except Exception:
        pass
    return "unknown"


def pick_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class Server:
    def __init__(self, argv, log_path, health_timeout):
        self.argv = argv
        self.log_path = log_path
        self.health_timeout = health_timeout
        self.proc = None
        self.base = None

    def start(self):
        logf = open(self.log_path, "w")
        # The engine library is looked for next to the program, also in
        # native/metal/build and native/cuda/build there. A program built
        # somewhere else needs BLOODENGINE_ENGINE_LIB.
        self.proc = subprocess.Popen(self.argv, stdout=logf,
                                     stderr=subprocess.STDOUT,
                                     cwd=REPO_ROOT)
        deadline = time.perf_counter() + self.health_timeout
        while time.perf_counter() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    "bloodengine exited during startup (code %s); "
                    "see %s" % (self.proc.returncode, self.log_path))
            try:
                with urllib.request.urlopen(self.base + "/health",
                                            timeout=5) as r:
                    if r.status == 200:
                        break
            except Exception:
                pass
            time.sleep(2)
        else:
            raise RuntimeError("server did not become healthy within %ds; "
                               "see %s" % (self.health_timeout, self.log_path))
        # /health can report ok before the live engine attaches — probe a
        # real chat completion until it stops returning 503.
        probe = {"model": MODEL_ID,
                 "messages": [{"role": "user", "content": "hi"}],
                 "max_tokens": 1, "temperature": 0, "ignore_eos": True}
        ready_deadline = time.perf_counter() + self.health_timeout
        while time.perf_counter() < ready_deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    "bloodengine exited during startup (code %s); "
                    "see %s" % (self.proc.returncode, self.log_path))
            try:
                http_json(self.base + "/v1/chat/completions", probe,
                          timeout=60)
                return
            except Exception:
                time.sleep(2)
        raise RuntimeError("engine did not become ready within %ds; "
                           "see %s" % (self.health_timeout, self.log_path))

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def http_json(path, payload, timeout=60):
    req = urllib.request.Request(
        path, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def tokenize(base, text):
    return http_json(base + "/tokenize",
                     {"model": MODEL_ID, "prompt": text}, timeout=300)["count"]


def token_count(value):
    """Reject bools, floats and negative values in token accounting."""
    return value if type(value) is int and 0 <= value <= 0xffffffff else None


def positive_ms(value):
    if type(value) not in (int, float):
        return None
    try:
        return value if math.isfinite(value) and value > 0 else None
    except OverflowError:
        return None


def phase_rate(count, duration_ms):
    if not count or duration_ms is None:
        return None
    rate = count * 1000 / duration_ms
    return rate if math.isfinite(rate) else None


def server_rates(usage, timings, wall_s):
    """Rates from engine durations, never from the spacing of SSE frames.

    The OpenAiTimings contract is prompt_n = prompt_tokens - cache_n and
    predicted_n = completion_tokens. The server may omit timings (or emit
    zero durations for an unavailable phase), so missing values stay None.
    Reject inconsistent counts/over-wall durations rather than borrowing
    unrelated client timings. A client stopwatch can measure delivery and
    total time, not phase boundaries in a buffered response.
    """
    if timings is None:
        return None, None, None, "absent"
    if not isinstance(timings, dict):
        return None, None, None, "invalid_metadata"
    pt = token_count(usage.get("prompt_tokens"))
    ct = token_count(usage.get("completion_tokens"))
    cached = token_count(timings.get("cache_n"))
    pn = token_count(timings.get("prompt_n"))
    dn = token_count(timings.get("predicted_n"))
    pm = positive_ms(timings.get("prompt_ms"))
    dm = positive_ms(timings.get("predicted_ms"))
    details = usage.get("prompt_tokens_details")
    # Details are optional; an explicitly supplied cached_tokens must be
    # a valid count, rather than being silently treated as missing.
    has_usage_cached = isinstance(details, dict) and "cached_tokens" in details
    usage_cached = (token_count(details["cached_tokens"]) if has_usage_cached else None)
    if (None in (pt, ct, cached, pn, dn) or pn + cached != pt or dn != ct
            or (has_usage_cached and (usage_cached is None or usage_cached != cached))):
        return None, None, None, "invalid_counts"
    # Allow small stopwatch/scheduling differences, but reject phase times
    # materially larger than the whole client-observed request.
    wall_ms = wall_s * 1000
    if (pm or 0) + (dm or 0) > wall_ms + max(5.0, wall_ms * 0.05):
        return None, None, cached, "invalid_duration"
    pf = phase_rate(pn, pm)
    dec = phase_rate(dn, dm)
    status = "valid" if pf is not None and dec is not None else "partial"
    return pf, dec, cached, status


def delivery_state(ct, chunks, ttft_s, span_s, wall_s):
    """Describe the observed delivery, not the cause of transport batching."""
    if not chunks:
        return "no_content"
    if ct <= 1:
        return "single_token"
    if chunks == 1:
        return "single_frame"
    # Heuristic, not a hardware speed limit: nearly all elapsed time before
    # the first content and nearly all subsequent content arriving at once.
    if (ct >= 8 and wall_s > 0 and ttft_s is not None and span_s is not None
            and ttft_s >= 0.9 * wall_s and span_s <= 0.1 * wall_s):
        return "buffered_looking"
    return "multi_frame"


def chat(base, prompt, max_tokens, request_timeout):
    body = {"model": MODEL_ID,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0, "stream": True,
            "ignore_eos": True,
            "stream_options": {"include_usage": True}}
    req = urllib.request.Request(base + "/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first = last = None
    content_frames = 0
    usage = timings = None
    completed = False
    with urllib.request.urlopen(req, timeout=request_timeout) as resp:
        for line in resp:
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                completed = True
                break
            try:
                j = json.loads(payload)
            except ValueError:
                continue
            if j.get("error"):
                raise RuntimeError("stream returned an error: %s" % j["error"])
            ch = (j.get("choices") or [{}])[0]
            d = ch.get("delta") or {}
            if d.get("content") or d.get("reasoning_content"):
                now = time.perf_counter()
                if first is None:
                    first = now
                last = now
                content_frames += 1
            if j.get("usage"):
                usage = j["usage"]
                # OpenAI-compatible timings belong to the same usage chunk.
                timings = j.get("timings")
    wall_s = time.perf_counter() - t0
    if not completed:
        raise RuntimeError("stream ended without [DONE]")
    if not isinstance(usage, dict):
        raise RuntimeError("stream ended without usage data")
    pt = token_count(usage.get("prompt_tokens"))
    ct = token_count(usage.get("completion_tokens"))
    if pt is None or ct is None:
        raise RuntimeError("stream returned invalid usage token counts")
    ttft_s = (first - t0) if first is not None else None
    span_s = (last - first) if first is not None else None
    pf, dec, cached, timing_status = server_rates(usage, timings, wall_s)
    return {"prompt_tok": pt, "compl_tok": ct, "ttft_s": ttft_s,
            "wall_s": wall_s,
            "completion_e2e_tps": ct / wall_s if wall_s > 0 else None,
            "stream_span_s": span_s, "content_frames": content_frames,
            "delivery": delivery_state(ct, content_frames, ttft_s, span_s, wall_s),
            "server_timing_status": timing_status, "cached_tok": cached,
            "prefill_tps": pf, "decode_tps": dec}


def make_prompt(base, target):
    """Size a PARA*n prompt to ~target tokens via /tokenize (one adjust pass)."""
    sample = PARA * 20
    per = tokenize(base, sample) / 20.0
    n = max(1, int(target / per))
    text = PARA * n
    c = tokenize(base, text)
    if abs(c - target) > target * 0.05:
        n = max(1, int(n * target / c))
        text = PARA * n
    return text


def bench_prefix(run_nonce, test, rep):
    """Opening text of one request. The test name is in it because every base
    is the same paragraph repeated: without it a longer test starts with the
    whole text of a shorter one, and the prefix cache can skip that part."""
    return "[bench %s %s %s] " % (run_nonce, test, rep)


def median_or_none(vals):
    vals = [v for v in vals if v is not None]
    return statistics.median(vals) if vals else None


def fmt(v, nd=1):
    return ("%.*f" % (nd, v)) if v is not None else "-"


def split_serve_args(text):
    """Split --serve-args, keeping backslashes in Windows paths."""
    if os.name != "nt":
        return shlex.split(text)
    args = shlex.split(text, posix=False)
    for i, arg in enumerate(args):
        if len(arg) >= 2 and arg[0] == arg[-1] and arg[0] in ("'", '"'):
            args[i] = arg[1:-1]
    return args


def main():
    ap = argparse.ArgumentParser(
        description="T6 benchmark: machine + commit + model + flags + median "
                    "of N runs, one command for everyone.")
    ap.add_argument("--model", required=True,
                    help="model directory or .gguf file")
    ap.add_argument("--engine", default=None,
                    help="bloodengine binary (default: ./bloodengine, then PATH)")
    ap.add_argument("--port", type=int, default=0, help="serve port (0=auto)")
    ap.add_argument("--reps", type=int, default=3, help="runs per test")
    ap.add_argument("--tier", choices=["default", "full"], default="default",
                    help="default: <=8k prompts; full: adds 29k/58k prefill")
    ap.add_argument("--serve-args", default="",
                    help="extra args appended to `bloodengine serve` "
                         "(e.g. '--spec mtp --kv-cache tq4')")
    ap.add_argument("--load-timeout", type=int, default=900,
                    help="seconds to wait for /health (default 900)")
    ap.add_argument("--request-timeout", type=int, default=1800,
                    help="seconds per request (default 1800)")
    ap.add_argument("--json", action="store_true",
                    help="print machine-readable JSON instead of a table")
    args = ap.parse_args()

    global MODEL_ID
    MODEL_ID = args.model

    # --- resolve engine binary ---
    engine = args.engine
    if engine is None:
        for cand in (os.path.join(REPO_ROOT, "bloodengine"),
                     shutil.which("bloodengine") or ""):
            if cand and os.path.exists(cand) and os.access(cand, os.X_OK):
                engine = cand
                break
    if not engine:
        log("error: no bloodengine binary found; build with "
            "`blood build bloodengine.cli.main -o ./bloodengine` "
            "or pass --engine")
        return 2

    suite = SUITE_FULL if args.tier == "full" else SUITE_DEFAULT
    max_ctx = "131072" if args.tier == "full" else "32768"
    port = args.port or pick_port()
    # --max-batch 1: the serve default of 16 slots can exhaust memory on
    # small machines; benchmarking is a B=1 workload anyway.
    serve_tail = ["serve", "--model", args.model, "--port", str(port),
                  "--max-context", max_ctx, "--max-batch", "1"]
    if args.serve_args:
        serve_tail += split_serve_args(args.serve_args)
    serve_argv = [engine] + serve_tail

    log_path = os.path.join(tempfile.gettempdir(),
                            "bloodengine-bench-serve.log")
    srv = Server(serve_argv, log_path, args.load_timeout)
    srv.base = "http://127.0.0.1:%d" % port

    mi = machine_info()
    header = {
        "tool": "bloodengine benchmark (T6)",
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "machine": mi,
        "repo_commit": git_commit(),
        "binary": shorten(engine),
        "model": shorten(args.model),
        "serve_args": shorten(" ".join(serve_tail[1:])),
        "tier": args.tier,
        "reps": args.reps,
        "timing_basis": "client TTFT/wall; server prefill/decode (null if unavailable)",
    }

    results = []
    errors = 0
    run_nonce = uuid.uuid4().hex[:8]
    try:
        log("starting server: %s" % " ".join(serve_argv))
        srv.start()
        log("server healthy on %s (log: %s)" % (srv.base, log_path))

        # Pre-build base prompts once per test (nonce is added per rep).
        bases = {}
        for name, target, _mt in suite:
            bases[name] = make_prompt(srv.base, target)
            log("prompt %-12s ~%d tokens" % (name, tokenize(srv.base, bases[name])))

        for name, _target, max_tokens in suite:
            # One warmup request per test, discarded (AGENTS.md: warmup
            # discarded, >=3 probes, median reported).
            try:
                chat(srv.base,
                     bench_prefix(run_nonce, name, "warm") + bases[name],
                     max_tokens, args.request_timeout)
                log("  %-12s warmup done" % name)
            except Exception as e:
                errors += 1
                log("  %-12s warmup ERROR: %s" % (name, e))
            reps = []
            for rep in range(args.reps):
                prompt = bench_prefix(run_nonce, name, "r%d" % rep) + bases[name]
                try:
                    r = chat(srv.base, prompt, max_tokens,
                             args.request_timeout)
                    reps.append(r)
                    log("  %-12s rep%d  pt=%-6d ct=%-4d ttft=%ss wall=%ss "
                        "e2e=%s t/s prefill=%s t/s decode=%s t/s [%s; %s]"
                        % (name, rep, r["prompt_tok"], r["compl_tok"],
                           fmt(r["ttft_s"], 3), fmt(r["wall_s"], 3),
                           fmt(r["completion_e2e_tps"]), fmt(r["prefill_tps"]),
                           fmt(r["decode_tps"]), r["delivery"],
                           r["server_timing_status"]))
                except Exception as e:
                    errors += 1
                    log("  %-12s rep%d  ERROR: %s" % (name, rep, e))
            show_decode = max_tokens >= 32
            results.append({
                "test": name,
                "reps": len(reps),
                "prompt_tok": median_or_none([r["prompt_tok"] for r in reps]),
                "compl_tok": median_or_none([r["compl_tok"] for r in reps]),
                "ttft_s": median_or_none([r["ttft_s"] for r in reps]),
                "wall_s": median_or_none([r["wall_s"] for r in reps]),
                "completion_e2e_tps": median_or_none([r["completion_e2e_tps"] for r in reps]),
                "stream_span_s": median_or_none([r["stream_span_s"] for r in reps]),
                "content_frames": median_or_none([r["content_frames"] for r in reps]),
                "server_timing_status_counts": {
                    status: sum(r["server_timing_status"] == status for r in reps)
                    for status in sorted({r["server_timing_status"] for r in reps})
                },
                "cached_tok": median_or_none([r["cached_tok"] for r in reps]),
                "buffered_reps": sum(r["delivery"] in ("buffered_looking", "single_frame")
                                     for r in reps),
                "prefill_timing_reps": sum(r["prefill_tps"] is not None for r in reps),
                "decode_timing_reps": sum(r["decode_tps"] is not None for r in reps)
                                      if show_decode else 0,
                "prefill_tps": median_or_none([r["prefill_tps"] for r in reps]),
                "decode_tps": (median_or_none([r["decode_tps"] for r in reps])
                               if show_decode else None),
            })
    finally:
        srv.stop()

    if args.json:
        out(json.dumps({"header": header, "results": results}, indent=2))
    else:
        out("\n" + "=" * 72)
        out("BloodEngine benchmark — T6")
        out("=" * 100)
        for k in ("machine", "repo_commit", "binary", "model",
                  "serve_args", "date_utc", "tier", "reps", "timing_basis"):
            v = header[k]
            if k == "machine":
                v = ", ".join("%s=%s" % (kk, vv) for kk, vv in sorted(v.items()))
            out("%-14s %s" % (k + ":", v))
        out("-" * 100)
        out("%-13s %4s %7s %8s %8s %9s %10s %10s %5s %5s" %
            ("test", "reps", "prompt", "ttft_s", "wall_s", "e2e_t/s",
             "prefill_t/s", "decode_t/s", "p/d", "burst"))
        for r in results:
            out("%-13s %4d %7s %8s %8s %9s %10s %10s %5s %5d" %
                (r["test"], r["reps"], fmt(r["prompt_tok"], 0),
                 fmt(r["ttft_s"], 3), fmt(r["wall_s"], 3),
                 fmt(r["completion_e2e_tps"]), fmt(r["prefill_tps"]),
                 fmt(r["decode_tps"]),
                 "%d/%d" % (r["prefill_timing_reps"], r["decode_timing_reps"]),
                 r["buffered_reps"]))
        out("p/d: reps with server phase timings; burst: single-frame or buffered-looking reps.")
        out("=" * 100)
        if errors:
            log("%d rep(s) errored — see %s" % (errors, log_path))
    return 2 if errors else 0


if __name__ == "__main__":
    sys.exit(main())

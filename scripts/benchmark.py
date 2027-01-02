#!/usr/bin/env python3
"""benchmark.py — T6: same benchmark for everyone.

One command that records machine, commit, model, flags and the median of N
runs, so results from two people can be compared directly (docs/ROADMAP.md T6).

What it does:
  1. Starts `bloodengine serve` on a free port with engine-default settings
     (plus `--max-context` sized to the suite, and any `--serve-args`).
  2. Waits for /health, then runs a fixed prompt suite over the
     OpenAI-compatible /v1/chat/completions SSE endpoint.
  3. Each request gets a unique `[bench ...]` nonce prefix so the prefix cache
     always misses — every rep measures a cold prefill.
  4. Reports per-test medians of prompt tokens, TTFT, prefill tok/s and
     decode tok/s, plus a header block (machine, OS, git commit, binary,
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
        # cwd=REPO_ROOT: the native engine dylib/.so is discovered relative
        # to the working directory (./native/metal/build, ./native/cuda/build),
        # so serve must run from a source checkout root to find it.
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
    usage = None
    with urllib.request.urlopen(req, timeout=request_timeout) as resp:
        for line in resp:
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                break
            try:
                j = json.loads(payload)
            except ValueError:
                continue
            ch = (j.get("choices") or [{}])[0]
            d = ch.get("delta") or {}
            if d.get("content") or d.get("reasoning_content"):
                now = time.perf_counter()
                if first is None:
                    first = now
                last = now
            if j.get("usage"):
                usage = j["usage"]
    if usage is None:
        raise RuntimeError("stream ended without usage data")
    ttft = (first - t0) if first is not None else None
    pt = usage.get("prompt_tokens") or 0
    ct = usage.get("completion_tokens") or 0
    # (ct - 1) intervals between ct generated tokens
    dec = ((ct - 1) / (last - first)) if (first is not None
                                        and last is not None
                                        and last > first
                                        and ct > 1) else None
    pf = (pt / ttft) if (ttft and pt) else None
    return {"prompt_tok": pt, "compl_tok": ct, "ttft_s": ttft,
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


def median_or_none(vals):
    vals = [v for v in vals if v is not None]
    return statistics.median(vals) if vals else None


def fmt(v, nd=1):
    return ("%.*f" % (nd, v)) if v is not None else "-"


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
        serve_tail += shlex.split(args.serve_args)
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
                     "[bench %s warm] " % run_nonce + bases[name],
                     max_tokens, args.request_timeout)
                log("  %-12s warmup done" % name)
            except Exception as e:
                errors += 1
                log("  %-12s warmup ERROR: %s" % (name, e))
            reps = []
            for rep in range(args.reps):
                prompt = "[bench %s r%d] " % (run_nonce, rep) + bases[name]
                try:
                    r = chat(srv.base, prompt, max_tokens,
                             args.request_timeout)
                    reps.append(r)
                    log("  %-12s rep%d  pt=%-6d ct=%-4d ttft=%7.2fs "
                        "prefill=%7.1f t/s decode=%6.1f t/s"
                        % (name, rep, r["prompt_tok"], r["compl_tok"],
                           r["ttft_s"] or -1, r["prefill_tps"] or -1,
                           r["decode_tps"] or -1))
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
        out("=" * 72)
        for k in ("machine", "repo_commit", "binary", "model",
                  "serve_args", "date_utc", "tier", "reps"):
            v = header[k]
            if k == "machine":
                v = ", ".join("%s=%s" % (kk, vv) for kk, vv in sorted(v.items()))
            out("%-14s %s" % (k + ":", v))
        out("-" * 72)
        out("%-13s %4s %9s %9s %11s %11s" %
            ("test", "reps", "prompt", "ttft_s", "prefill_t/s", "decode_t/s"))
        for r in results:
            out("%-13s %4d %9s %9s %11s %11s" %
                (r["test"], r["reps"], fmt(r["prompt_tok"], 0),
                 fmt(r["ttft_s"], 2), fmt(r["prefill_tps"], 1),
                 fmt(r["decode_tps"], 1)))
        out("=" * 72)
        if errors:
            log("%d rep(s) errored — see %s" % (errors, log_path))
    return 2 if errors else 0


if __name__ == "__main__":
    sys.exit(main())

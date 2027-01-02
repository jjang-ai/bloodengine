#!/usr/bin/env python3
"""Run the CUDA host tests in native/cuda/tests with one command. No GPU or model needed.

Each test is its own process. A test whose needs are missing is listed as not run, never as passed.
Setup and options: docs/HOST-TESTS.md. Standard library only.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import fnmatch
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "native" / "cuda" / "tests"
# Imported by the tests, not tests themselves.
HELPERS = {"host_block", "host_loader"}
# Needs a built program and model files, so it isn't a host test.
MANUAL = {"spark_magi2_test": "needs a built be_diffusion_cli (--cli)"}
# Arguments that leave out a part that needs a GPU.
ARGS = {"spark_w33e_cliffs_test": ["--contracts-only"]}
# These also build and run a GPU part as soon as nvcc is installed, and fail without a GPU.
GPU_WITH_NVCC = {"spark_frontier_tp34_ink_m5_q4gdn_test", "spark_ling33_e2e_test", "spark_qwen4_exl3_tp_test"}
CUDA_HEADERS = ("cuda_runtime.h", "cuda_bf16.h", "cuda_fp8.h")
COMPILERS = ("c++", "cc", "g++", "clang++")
HINTS = {
    "c++": "install a C and C++ compiler (Debian and Ubuntu: apt install build-essential)",
    "cc": "install a C and C++ compiler (Debian and Ubuntu: apt install build-essential)",
    "g++": "install GCC (Debian and Ubuntu: apt install g++)",
    "clang++": "install Clang (Debian and Ubuntu: apt install clang)",
    "CUDA headers": "install the CUDA Toolkit, or only its headers, and set CUDA_HOME (docs/HOST-TESTS.md)",
    "liburing.h": "install liburing (Debian and Ubuntu: apt install liburing-dev)",
}
SKIP_LINE = re.compile(r"^\W*(?:\[[\w ]+\]\W*|[\w.]+:\W*)*skip(?:ped)?\b", re.I)
SKIP_ANY = re.compile(r"(?:\b|_)skip(?:ped)?(?:\b|_)", re.I)


def find_cuda_include():
    """The folder with the CUDA headers, found the way host_loader.py finds it, or None."""
    for env in ("CUDA_HOME", "CUDA_PATH"):
        if os.getenv(env):
            path = Path(os.environ[env]) / "include"
            return path if has_cuda_headers(path) else None
    candidates = [Path("/usr/local/cuda/include"), Path("/opt/cuda/include")]
    nvcc = shutil.which("nvcc")
    if nvcc:
        candidates.insert(0, Path(nvcc).resolve().parent.parent / "include")
    return next((p for p in candidates if has_cuda_headers(p)), None)


def has_cuda_headers(path):
    return all((path / name).is_file() for name in CUDA_HEADERS)


def has_liburing():
    if not shutil.which("cc"):
        return False
    probe = subprocess.run(["cc", "-E", "-x", "c", "-"], input="#include <liburing.h>\n",
                           text=True, capture_output=True)
    return probe.returncode == 0


def has_nvcc():
    return bool(shutil.which("nvcc")) or Path("/usr/local/cuda/bin/nvcc").exists()


def has_gpu():
    smi = shutil.which("nvidia-smi")
    if not smi:
        return False
    try:
        probe = subprocess.run([smi, "-L"], text=True, capture_output=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return probe.returncode == 0 and "GPU " in probe.stdout


def look_around():
    """What this machine has: name -> where it is, or None."""
    found = {name: shutil.which(name) for name in COMPILERS}
    found["CUDA headers"] = find_cuda_include()
    found["liburing.h"] = "found" if has_liburing() else None
    found["GPU for nvcc"] = "found" if not has_nvcc() or has_gpu() else None
    return found


def needs(source):
    """What a test can't start without, read from its source."""
    out = []
    if re.search(r"^\s*(?:from|import)\s+(?:host_loader|host_block)\b", source, re.M):
        out.append("CUDA headers")
    for name in COMPILERS:
        # A test that looks a compiler up itself has a second choice.
        if re.search(r"\[\s*[\"']" + re.escape(name) + r"[\"']", source):
            out.append(name)
    return out


def find_tests(folder, patterns=()):
    """Tests in the folder by name, and the names of patterns that match nothing."""
    names = sorted(p.stem for p in folder.glob("*.py") if p.stem not in HELPERS)
    if not patterns:
        return names, []
    wanted, unknown = set(), []
    for pattern in patterns:
        key = Path(pattern).name
        key = key[:-3] if key.endswith(".py") else key
        hits = fnmatch.filter(names, key)
        wanted.update(hits)
        if not hits:
            unknown.append(pattern)
    return [n for n in names if n in wanted], unknown


def judge(code, output):
    """'passed', 'failed' or 'not run', with a reason, from a finished test."""
    if code:
        reason = f"stopped by signal {-code}" if code < 0 else f"exit code {code}"
        return "failed", reason
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    skips = [line for line in lines if SKIP_LINE.search(line)]
    if skips and len(skips) == len(lines):
        return "not run", skips[0]
    parts = [line for line in lines if SKIP_LINE.search(line) or
             (SKIP_ANY.search(line) and re.search(r"GPU|nvcc|^OK \(", line))]
    return "passed", "in part: " + parts[0] if parts else ""


def run_test(path, timeout, env):
    """Run one test in its own process group, so a time limit also ends what it started."""
    start = time.monotonic()
    with tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as log:
        proc = subprocess.Popen([sys.executable, str(path), *ARGS.get(path.stem, [])], cwd=ROOT, env=env,
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = proc.wait(timeout)
            late = False
        except subprocess.TimeoutExpired:
            late = True
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            proc.wait()
        log.seek(0)
        output = log.read()
    state, reason = ("failed", f"no end after {timeout:g} s") if late else judge(code, output)
    return state, reason, output, time.monotonic() - start


def positive(kind):
    def parse(text):
        value = kind(text)
        if not 0 < value < float("inf"):
            raise argparse.ArgumentTypeError("must be more than 0")
        return value
    return parse


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run the CUDA host tests. No GPU or model needed.")
    ap.add_argument("tests", nargs="*", help="names or patterns, such as spark_eos or 'spark_gguf_*'; default: all")
    ap.add_argument("--list", action="store_true", help="list the tests and what each one needs, and run nothing")
    ap.add_argument("-j", "--jobs", type=positive(int), default=min(4, os.cpu_count() or 1),
                    help="tests at once (default: %(default)s)")
    ap.add_argument("--timeout", type=positive(float), default=900, help="seconds per test (default: %(default)s)")
    ap.add_argument("--strict", action="store_true", help="also fail if a test could not run")
    ap.add_argument("-v", "--verbose", action="store_true", help="show the output of every test")
    args = ap.parse_args(argv)

    names, unknown = find_tests(TESTS, args.tests)
    if unknown or not names:
        print("no such test: " + ", ".join(unknown) if unknown else f"no tests in {TESTS}", file=sys.stderr)
        return 2
    wants = {n: needs((TESTS / f"{n}.py").read_text(encoding="utf-8")) for n in names}
    if args.list:
        for n in names:
            print(f"{n}: {MANUAL.get(n) or ', '.join(wants[n]) or 'nothing extra'}")
        return 0

    have = look_around()
    missing = [k for k in HINTS if not have[k] and (k == "liburing.h" or any(k in w for w in wants.values()))]
    for k in missing:
        print(f"missing {k}: {HINTS[k]}")
    results, ready = {}, []
    for n in names:
        gone = [k for k in wants[n] if not have[k]]
        if n in MANUAL:
            results[n] = ("not run", MANUAL[n])
        elif gone:
            results[n] = ("not run", "missing " + ", ".join(gone))
        elif n in GPU_WITH_NVCC and not have["GPU for nvcc"]:
            results[n] = ("not run", "nvcc is installed, so it also runs on a GPU, and there is none")
        else:
            ready.append(n)
    print(f"{len(ready)} of {len(names)} tests to run, {args.jobs} at once", flush=True)

    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        jobs = {pool.submit(run_test, TESTS / f"{n}.py", args.timeout, env): n for n in ready}
        for job in concurrent.futures.as_completed(jobs):
            n = jobs[job]
            state, reason, output, seconds = job.result()
            results[n] = (state, reason)
            print(f"{state:7} {n} ({seconds:.1f} s)" + (f": {reason}" if reason else ""), flush=True)
            if output and (args.verbose or state == "failed"):
                print("\n".join("    " + line for line in output.rstrip().splitlines()), flush=True)

    count = {s: sorted(n for n in names if results[n][0] == s) for s in ("passed", "failed", "not run")}
    for state in ("not run", "failed"):
        if count[state]:
            print(f"\n{state}:")
            for n in count[state]:
                print(f"  {n}: {results[n][1]}")
    print("\n" + ", ".join(f"{len(count[s])} {s}" for s in count))
    if count["failed"] or (args.strict and count["not run"]):
        return 1
    return 0 if count["passed"] else 3


if __name__ == "__main__":
    sys.exit(main())

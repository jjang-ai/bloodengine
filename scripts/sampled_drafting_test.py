#!/usr/bin/env python3
"""Sampled drafting speed test (docs/SAMPLED-DRAFTING-TEST.md).

Speculative drafting must keep most of its speed when a request samples (temperature above 0), because coding agents
sample. The test starts `bloodengine serve` with drafting on, sends the same code prompt greedy (temperature 0) and
sampled (temperature 1.0, top_p 0.95, top_k 20), takes the median decode speed of each, and fails when the sampled
speed falls below a share of the greedy speed. It also fails when /health shows that drafting never ran.

  python3 scripts/sampled_drafting_test.py --model /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf

Exit codes: 0 = passed, 1 = failed, 2 = wrong arguments. Python 3.9+, standard library only.
"""

import argparse
import json
import os
import shlex
import shutil
import signal
import statistics
import sys
import tempfile
import time

from server_test import ROOT, Failed, Server, check, interrupted

PROMPT = "Write a TypeScript React component for a todo list with add, toggle and delete, saved to localStorage. Output only code."
SAMPLER = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0}
DEFAULT_RATIO = 0.85   # sampled speed over greedy speed. Set between builds with and without sampled drafting; override with --ratio for other models or hardware
DEFAULT_TOKENS = 400
DEFAULT_REPEATS = 3


def median_tokens_per_second(samples):
    """samples: (completion_tokens, seconds) pairs. The median, so one slow start doesn't decide."""
    check(samples, "no samples")
    return statistics.median(tokens / seconds for tokens, seconds in samples)


def judge(greedy, sampled, ratio):
    """None when sampled decoding keeps at least `ratio` of the greedy speed, else the reason it doesn't."""
    if sampled >= ratio * greedy:
        return None
    return (f"sampled decoding runs at {sampled:.1f} tok/s, {sampled / greedy:.2f} of the greedy {greedy:.1f} tok/s; "
            f"at least {ratio:.2f} is expected")


def timed_chat(server, options, tokens):
    began = time.monotonic()
    with server.open_chat(PROMPT, max_tokens=tokens, ignore_eos=True, **options) as r:
        body = json.load(r)
    seconds = time.monotonic() - began
    generated = body["usage"]["completion_tokens"]
    check(generated >= tokens // 2, f"only {generated} tokens came back for a limit of {tokens}")
    return generated, seconds


def measure(server, options, tokens, repeats):
    timed_chat(server, options, 16)  # warm-up, not counted
    return median_tokens_per_second([timed_chat(server, options, tokens) for _ in range(repeats)])


def main():
    parser = argparse.ArgumentParser(description="Check that drafting keeps its speed when requests sample.")
    parser.add_argument("--model", required=True, help=".gguf file or model folder")
    parser.add_argument("--engine", help="bloodengine program (default: ./bloodengine in the repository, then PATH)")
    parser.add_argument("--serve-args", default="--spec mtp", help='arguments for serve (default: "--spec mtp")')
    parser.add_argument("--ratio", type=float, default=DEFAULT_RATIO, help=f"least sampled/greedy speed (default: {DEFAULT_RATIO})")
    parser.add_argument("--tokens", type=int, default=DEFAULT_TOKENS, help=f"tokens per request (default: {DEFAULT_TOKENS})")
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS, help=f"requests per mode (default: {DEFAULT_REPEATS})")
    parser.add_argument("--timeout", type=int, default=600, help="seconds to wait for a start or an answer (default: 600)")
    args = parser.parse_args()

    built = os.path.join(ROOT, "bloodengine")
    engine = args.engine or (built if os.path.isfile(built) else shutil.which("bloodengine"))
    if not engine or not os.path.isfile(engine):
        parser.error("bloodengine wasn't found. Build it with: blood build bloodengine.cli.main -o ./bloodengine")
    if not os.path.exists(args.model):
        parser.error(f"there is no model at {args.model}")
    if args.repeats < 3:
        parser.error("--repeats must be at least 3 (a median of fewer is not a measurement)")

    for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, interrupted)
    failed = False
    with tempfile.NamedTemporaryFile("w", prefix="bloodengine-sampled-drafting-", suffix=".log", delete=False) as log:
        server = Server(os.path.abspath(engine), os.path.abspath(args.model), shlex.split(args.serve_args), args.timeout, log)
        try:
            server.start()
            greedy = measure(server, {"temperature": 0}, args.tokens, args.repeats)
            sampled = measure(server, SAMPLER, args.tokens, args.repeats)
            print(f"greedy  {greedy:6.1f} tok/s (median of {args.repeats})\nsampled {sampled:6.1f} tok/s (median of {args.repeats})")
            accept = (server.health().get("specdec") or {}).get("accept_rate")
            check(accept and accept > 0, f"/health shows no drafting (specdec.accept_rate is {accept!r}); is --spec on?")
            reason = judge(greedy, sampled, args.ratio)
            check(reason is None, reason)
            print("PASS  sampled drafting")
        except Failed as e:
            failed = True
            print(f"FAIL  {e}")
        except Exception as e:
            failed = True
            print(f"FAIL  {type(e).__name__}: {e}")
        except SystemExit:
            print(f"Interrupted. The server log is {log.name}")
            raise
        finally:
            try:
                server.stop()
            except Failed as e:
                failed = True
                print(f"FAIL  {e}")
    if failed:
        with open(log.name, errors="replace") as f:
            print(f"\nLast lines of the server log ({log.name}):\n" + "".join(f.readlines()[-15:]))
        return 1
    os.remove(log.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())

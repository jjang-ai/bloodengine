#!/usr/bin/env python3
"""Expert cache test (docs/EXPERT-CACHE-TEST.md).

On an NVIDIA card that a Qwen4 GGUF doesn't fit on, the engine keeps the experts in normal memory and the busy ones on the card.
Where an expert is read from must not change a single word. The test asks the same questions of a server without the cache and of
one with it, at temperature 0, and compares the answers.

  python3 scripts/expert_cache_test.py --model /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf

Exit codes: 0 = passed, 1 = failed, 2 = wrong arguments. Python 3.9+, standard library only.
"""

import argparse
import os
import shlex
import shutil
import signal
import sys
import tempfile

from server_test import ROOT, Failed, Server, check, interrupted

CACHE_LINE = "[qwen4] experts:"  # the engine prints this when the cache is on


def stock_list(items):
    return ("Here is a stock list.\n" + "\n".join(f"Item {i}: {i * 37 % 101} boxes on shelf {i * 13 % 29}, price {i * 7 % 53}.{i % 10}0 euros."
                                                  for i in range(1, items + 1)) + "\nWhich five items have the most boxes? Show how you found them.")


# Ordinary ones, one that is read in one large step, and one of about 6,000 tokens that needs several of the largest.
PROMPTS = {
    "short": "Count from 1 to 40.",
    "explain": "Explain how a refrigerator moves heat from a cold place to a warm one. Use plain words and a short example.",
    "code": "Write a Python function that parses a CSV line with quoted fields and doubled quotes, without the csv module. Then show three calls and what they return.",
    "story": "Write the opening of a story about a lighthouse keeper who finds a letter addressed to someone who hasn't been born yet.",
    "long": stock_list(60),
    "longest": stock_list(240),
}


def first_difference(a, b):
    """None when the texts are the same, else where they part."""
    if a == b:
        return None
    n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return f"the answers part at character {n}: {a[max(0, n - 30):n + 30]!r} without the cache, {b[max(0, n - 30):n + 30]!r} with it"


def main():
    parser = argparse.ArgumentParser(description="Check that the expert cache doesn't change any answer.")
    parser.add_argument("--model", required=True, help="Qwen4 .gguf file")
    parser.add_argument("--engine", help="bloodengine program (default: ./bloodengine in the repository, then PATH)")
    parser.add_argument("--serve-args", default="", help='more arguments for serve, for example --serve-args="--spec on"')
    parser.add_argument("--reference", choices=("card", "ram"), default="card",
                        help="what to compare with: every expert on the card, or, where that doesn't fit, every expert in normal memory (default: card)")
    parser.add_argument("--tokens", type=int, default=256, help="longest answer (default: 256)")
    parser.add_argument("--timeout", type=int, default=900, help="seconds to wait for a start or an answer (default: 900)")
    args = parser.parse_args()

    built = os.path.join(ROOT, "bloodengine")
    engine = args.engine or (built if os.path.isfile(built) else shutil.which("bloodengine"))
    if not engine or not os.path.isfile(engine):
        parser.error("bloodengine wasn't found. Build it with: blood build bloodengine.cli.main -o ./bloodengine")
    if not os.path.exists(args.model):
        parser.error(f"there is no model at {args.model}")

    for signum in (signal.SIGINT, signal.SIGTERM, getattr(signal, "SIGHUP", signal.SIGTERM)):
        signal.signal(signum, interrupted)

    def answers(name, mode, environment):
        """Starts a server, asks every question, stops it."""
        with tempfile.NamedTemporaryFile("w", prefix=f"bloodengine-experts-{name}-", suffix=".log", delete=False) as log:
            logs.append(log.name)
            os.environ.update(environment)
            # The same prompt steps for both, and no drafting: each can change a word of a long answer without the cache too.
            serve_args = ["--max-context", "8192", "--prefix-cache", "off", "--prefill-chunk", "2048", "--spec", "off",
                          "--expert-offload", mode] + shlex.split(args.serve_args)
            server = Server(os.path.abspath(engine), os.path.abspath(args.model), serve_args, args.timeout, log)
            try:
                server.start()
                got = {k: server.chat(p, max_tokens=args.tokens)["message"]["content"] for k, p in PROMPTS.items()}
            finally:
                for k in environment:
                    del os.environ[k]
                server.stop()
        with open(log.name, errors="replace") as f:
            cached = CACHE_LINE in f.read()
        check(cached == (mode == "ram"), f"the expert cache was {'on' if cached else 'off'} in the {name} run. Is this a Qwen4 GGUF on an NVIDIA card?")
        check(all(got.values()), "an answer was empty")
        return got

    # The engine times NVIDIA's matrix routines at every start and takes the fastest. They round differently, so without this two
    # starts can give other words with or without the cache.
    os.environ["BE_QWEN4_STEADY_FP8"] = "1"
    logs, wrong = [], 0
    try:
        # Less than one expert fits in 1 MB, so nothing is kept on the card and nothing is copied there first.
        reference = (answers("reference", "off", {}) if args.reference == "card" else
                     answers("reference", "ram", {"BE_EXPERT_VRAM_MB": "1", "BE_Q4_FETCH": "0"}))
        cached = answers("cache", "ram", {})
        for name in PROMPTS:
            reason = first_difference(reference[name], cached[name])
            wrong += reason is not None
            print(f"{'PASS' if reason is None else 'FAIL'}  {name}" + (f": {reason}" if reason else ""))
    except Failed as e:
        wrong += 1
        print(f"FAIL  {e}")
    if wrong:
        for name in logs:
            with open(name, errors="replace") as f:
                print(f"\nLast lines of the server log ({name}):\n" + "".join(f.readlines()[-15:]))
        return 1
    for name in logs:
        os.remove(name)
    return 0


if __name__ == "__main__":
    sys.exit(main())

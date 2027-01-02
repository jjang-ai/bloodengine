#!/usr/bin/env python3
"""Long drafting test: at temperature 0, drafting must not change an answer in a long chat either.

Past about 2,050 tokens Qwen4 attends to selected blocks only, so short prompts say nothing about that code. The test starts
`bloodengine serve` once without drafting and once per fixed number of guesses, asks each about a prompt of roughly 6,000
tokens, and compares the texts. BE_QWEN4_STEADY_FP8=1 is set, because without it two starts can already read the prompt with
different rounding.

  python3 scripts/long_drafting_test.py --model /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf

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

PROMPT = ("Here is a stock list.\n" + "\n".join(f"Item {i}: {i * 37 % 101} boxes on shelf {i * 13 % 29}, price {i * 7 % 53}.{i % 10}0 euros."
                                                for i in range(1, 241)) + "\nWhich five items have the most boxes? Show how you found them.")


def main():
    parser = argparse.ArgumentParser(description="Check that drafting doesn't change the answer in a long chat.")
    parser.add_argument("--model", required=True, help="model file or folder with a drafter")
    parser.add_argument("--engine", help="bloodengine program (default: ./bloodengine in the repository, then PATH)")
    parser.add_argument("--guesses", default="1,2,3,5", help="numbers of guesses per step to try (default: 1,2,3,5)")
    parser.add_argument("--serve-args", default="", help='more arguments for serve, for example --serve-args="--expert-offload ram"')
    parser.add_argument("--tokens", type=int, default=200, help="longest answer (default: 200)")
    parser.add_argument("--timeout", type=int, default=900, help="seconds to wait for a start or an answer (default: 900)")
    args = parser.parse_args()

    built = os.path.join(ROOT, "bloodengine")
    engine = args.engine or (built if os.path.isfile(built) else shutil.which("bloodengine"))
    if not engine or not os.path.isfile(engine):
        parser.error("bloodengine wasn't found. Build it with: blood build bloodengine.cli.main -o ./bloodengine")
    if not os.path.exists(args.model):
        parser.error(f"there is no model at {args.model}")
    try:
        guesses = [int(k) for k in args.guesses.split(",")]
    except ValueError:
        parser.error("--guesses takes whole numbers with commas between them")

    for signum in (signal.SIGINT, signal.SIGTERM, getattr(signal, "SIGHUP", signal.SIGTERM)):
        signal.signal(signum, interrupted)
    os.environ["BE_QWEN4_STEADY_FP8"] = "1"

    def answer(spec):
        serve_args = ["--max-context", "8192", "--prefix-cache", "off", *spec] + shlex.split(args.serve_args)
        with tempfile.NamedTemporaryFile("w", prefix="bloodengine-long-drafting-", suffix=".log", delete=False) as log:
            server = Server(os.path.abspath(engine), os.path.abspath(args.model), serve_args, args.timeout, log)
            try:
                server.start()
                text = server.chat(PROMPT, max_tokens=args.tokens)["message"]["content"]
            except Failed as e:
                raise Failed(f"{e} (server log: {log.name})") from e
            finally:
                server.stop()
        check(text, f"the answer was empty (server log: {log.name})")
        os.remove(log.name)
        return text

    wrong = 0
    try:
        plain = answer(["--spec", "off"])
        for k in guesses:
            text = answer(["--spec", "on", "--draft-k", str(k)])
            n = next((i for i, (a, b) in enumerate(zip(plain, text)) if a != b), None if plain == text else min(len(plain), len(text)))
            wrong += n is not None
            print(f"PASS  {k} per step" if n is None else
                  f"FAIL  {k} per step: character {n}: {plain[max(0, n - 30):n + 30]!r} without drafting, {text[max(0, n - 30):n + 30]!r} with it", flush=True)
    except Failed as e:
        wrong += 1
        print(f"FAIL  {e}")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())

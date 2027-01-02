#!/usr/bin/env python3
"""Cold prefill floor test (docs/PREFILL-FLOOR-TEST.md).

Prefill speed on a long prompt must not fall back to a slow path. The test starts `bloodengine serve`, sends one long prompt
of text that cannot be in any cache (every word carries a random number), streams the reply, and takes the time to the first
token. Prompt tokens divided by that time is the cold prefill speed; the test fails below a floor.

  python3 scripts/prefill_floor_test.py --model /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf

Exit codes: 0 = passed, 1 = failed, 2 = wrong arguments. Python 3.9+, standard library only.
"""

import argparse
import json
import os
import random
import shlex
import shutil
import signal
import sys
import tempfile
import time

from server_test import ROOT, Failed, Server, check, interrupted

WORDS = "alpha beta gamma delta socket buffer parser lexer token stream cache index shard queue mutex thread latch ring page block frame pool arena slab".split()
WORDS_IN_PROMPT = 5000          # about 24,500 tokens with this word list and Qwen4's tokenizer
DEFAULT_FLOOR = 1500            # tok/s. Set well below a build with the dense GGUF path capped, and well above one with it uncapped; override with --floor for other hardware
DEFAULT_WINDOW = 32768          # must hold the prompt and the answer
SEED = 1


def unique_prompt(words=WORDS_IN_PROMPT, seed=SEED):
    rng = random.Random(seed)
    return " ".join(rng.choice(WORDS) + str(rng.randrange(10000)) for _ in range(words)) + "\n\nReply with the single word: done."


def prefill_speed(prompt_tokens, seconds):
    check(seconds > 0 and prompt_tokens > 0, f"no usable measurement ({prompt_tokens} tokens in {seconds} s)")
    return prompt_tokens / seconds


def judge(speed, floor):
    """None when the speed reaches the floor, else the reason it doesn't."""
    if speed >= floor:
        return None
    return f"cold prefill ran at {speed:.0f} tok/s; at least {floor:.0f} is expected"


def main():
    parser = argparse.ArgumentParser(description="Check that cold prefill on a long prompt stays fast.")
    parser.add_argument("--model", required=True, help=".gguf file or model folder")
    parser.add_argument("--engine", help="bloodengine program (default: ./bloodengine in the repository, then PATH)")
    parser.add_argument("--serve-args", default="", help='more arguments for serve, for example --serve-args="--kv-cache fp8"')
    parser.add_argument("--floor", type=float, default=DEFAULT_FLOOR, help=f"least prefill tok/s (default: {DEFAULT_FLOOR})")
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW, help=f"--max-context (default: {DEFAULT_WINDOW})")
    parser.add_argument("--timeout", type=int, default=900, help="seconds to wait for a start or an answer (default: 900)")
    args = parser.parse_args()

    built = os.path.join(ROOT, "bloodengine")
    engine = args.engine or (built if os.path.isfile(built) else shutil.which("bloodengine"))
    if not engine or not os.path.isfile(engine):
        parser.error("bloodengine wasn't found. Build it with: blood build bloodengine.cli.main -o ./bloodengine")
    if not os.path.exists(args.model):
        parser.error(f"there is no model at {args.model}")

    for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, interrupted)
    failed = False
    with tempfile.NamedTemporaryFile("w", prefix="bloodengine-prefill-floor-", suffix=".log", delete=False) as log:
        serve_args = ["--max-context", str(args.window), "--prefix-cache", "off"] + shlex.split(args.serve_args)
        server = Server(os.path.abspath(engine), os.path.abspath(args.model), serve_args, args.timeout, log)
        try:
            server.start()
            began = time.monotonic()
            first, usage = None, None
            with server.open_chat(unique_prompt(), max_tokens=16, stream=True, stream_options={"include_usage": True}) as r:
                for line in server.lines(r):
                    if not line.startswith("data:") or line == "data: [DONE]":
                        continue
                    data = json.loads(line[5:])
                    delta = (data["choices"][0].get("delta") or {}) if data.get("choices") else {}
                    if first is None and (delta.get("content") or delta.get("reasoning_content")):
                        first = time.monotonic() - began
                    usage = data.get("usage") or usage
            check(first is not None and usage, "the stream had no text or no usage")
            speed = prefill_speed(usage["prompt_tokens"], first)
            print(f"prefill {speed:7.0f} tok/s ({usage['prompt_tokens']} tokens, first token after {first:.1f} s)")
            reason = judge(speed, args.floor)
            check(reason is None, reason)
            print("PASS  prefill floor")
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

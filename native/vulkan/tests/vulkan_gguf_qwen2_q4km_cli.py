#!/usr/bin/env python3
"""Opt-in exact-file Qwen2.5 Q4_K_M CLI inspect/run regression for issue #339.

The raw-ID run compares all 16 generated IDs to a same-file llama.cpp JSON;
the natural-text "hi" smoke checks the actual entry point and records output.
No downloads, SSD prefix cache, speculation, or CPU fallback.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

from vulkan_gguf_qwen2_q4km_live import SHA256, CODER_PROMPT, DECODE_PROMPT, require


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for n in ("model", "library", "cli", "reference"):
        parser.add_argument("--" + n, type=Path, required=True)
    parser.add_argument("--variant", choices=list(SHA256), required=True)
    parser.add_argument("--device", type=int, default=0)
    c = parser.parse_args()
    with c.model.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == SHA256[c.variant], "wrong pinned GGUF")
    prompt_ids = CODER_PROMPT if c.variant == "coder-7b" else DECODE_PROMPT
    ref = json.loads(c.reference.read_text())[-1]
    require(ref["ids"] == prompt_ids and len(ref["reference"]["tokens"]) == 16, "wrong same-file reference prompt")
    env = dict(os.environ, BE_VULKAN_CPU_ONLY="0", BE_VULKAN_DEVICE=str(c.device),
               BE_VULKAN_KV_FP16="0", BE_VULKAN_COOPMAT="0",
               BLOODENGINE_VULKAN_LIB=str(c.library.resolve()))
    exe = str(c.cli.resolve())
    inspected = subprocess.run([exe, "inspect", str(c.model.resolve())], capture_output=True,
                               text=True, env=env, timeout=90)
    print(inspected.stdout + inspected.stderr, flush=True)
    require(inspected.returncode == 0, "CLI inspect failed")
    common = ["--model", str(c.model.resolve()), "--backend", "vulkan",
              "--max-context", "1024", "--spec", "off", "--prefix-cache", "off",
              "--expert-offload", "off", "--ple", "vram"]
    for args, expected in [
        (["--ids", ",".join(map(str, prompt_ids))], ref["reference"]["tokens"]),
        (["--prompt", "hi"], None),
    ]:
        run = subprocess.run([exe, "run", *common, *args, "--gen", "16"],
                             capture_output=True, text=True, env=env, timeout=600)
        output = run.stdout + run.stderr
        print(output, flush=True)
        require(run.returncode == 0 and "BloodEngine Vulkan: qwen2, GGUF Q4_K_M" in output,
                "CLI failed native Qwen2 Q4_K_M load")
        require("llvmpipe" not in output.lower() and "software driver" not in output.lower(),
                "not an actual GPU run")
        match = re.search(r"TOKENS=([0-9,]+)", output)
        require(match, "CLI did not emit token IDs")
        actual = list(map(int, match[1].split(",")))
        require(len(actual) == 16, "CLI did not generate 16 IDs")
        if expected is not None:
            require(actual == expected, "CLI raw-ID generation differs from same-file reference")
            print("CLI raw IDs: 16/16 same-file match", flush=True)
        else:
            print("CLI natural-text hi smoke: native load and 16 generated IDs", flush=True)


if __name__ == "__main__":
    main()

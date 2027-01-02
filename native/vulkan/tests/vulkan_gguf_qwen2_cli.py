#!/usr/bin/env python3
"""Opt-in same-file Qwen2.5 Q8_0 end-to-end CLI and loopback HTTP text test.

Expected tokens and text from the pinned file in llama.cpp Vulkan 2.89.0:
512 context, FP32 KV, greedy, unrestricted sampler, no cache or draft.
Requires a real Vulkan GPU and a built BloodEngine CLI; downloads nothing.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import tempfile
import time
import urllib.request

from vulkan_gguf_qwen2_live import SHA256, SHA15, DECODE_PROMPT, DECODE_IDS, DECODE15

TEXT = "The ocean tides are caused by"
TEXT_CASES = {
    "0.5b": ([279, 69919, 6815, 315, 279, 17788, 323, 279, 7015, 13, 576, 17788, 594, 69919, 6815, 374],
             " the gravitational pull of the moon and the sun. The moon's gravitational pull is"),
    "1.5b": ([279, 69919, 6815, 315, 279, 17788, 323, 279, 7015, 13, 576, 69919, 6815, 315, 279, 17788],
             " the gravitational pull of the moon and the sun. The gravitational pull of the moon"),
}


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--cli", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--variant", choices=TEXT_CASES, default="0.5b")
    cfg = parser.parse_args()
    large = cfg.variant == "1.5b"
    with cfg.model.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == (SHA15 if large else SHA256), "wrong pinned GGUF")
    env = dict(os.environ, BE_VULKAN_CPU_ONLY="0", BE_VULKAN_DEVICE=str(cfg.device),
               BE_VULKAN_KV_FP16="0", BLOODENGINE_VULKAN_LIB=str(cfg.library.resolve()))
    common = ["--model", str(cfg.model.resolve()), "--backend", "vulkan", "--max-context", "512",
              "--spec", "off", "--prefix-cache", "off", "--expert-offload", "off", "--ple", "vram"]
    exe = str(cfg.cli.resolve())
    want_tokens, want_text = TEXT_CASES[cfg.variant]
    for args, expected in [
        (["--ids", ",".join(map(str, DECODE_PROMPT))], DECODE15 if large else DECODE_IDS),
        (["--prompt", TEXT], want_tokens),
    ]:
        result = subprocess.run([exe, "run", *common, *args, "--gen", "16"],
                                capture_output=True, text=True, env=env, timeout=120)
        output = result.stdout + result.stderr
        require(result.returncode == 0 and "BloodEngine Vulkan: qwen2, GGUF Q8_0" in output, output)
        match = re.search(r"TOKENS=([0-9,]+)", output)
        require(match and list(map(int, match[1].split(","))) == expected, output)
        print(f"{args[0]}: 16/16 greedy IDs", flush=True)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    def call(path, body=None, timeout=60):
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                                     data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return json.load(response)

    with tempfile.TemporaryFile(mode="w+") as log:
        proc = subprocess.Popen([exe, "serve", *common, "--host", "127.0.0.1", "--port", str(port)],
                                stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            for _ in range(120):
                require(proc.poll() is None, f"server exited: {proc.returncode}")
                try:
                    call("/health", timeout=2)
                    break
                except OSError:
                    time.sleep(.25)
            else:
                raise RuntimeError("server startup timeout")
            response = call("/v1/completions", dict(model="m", prompt=TEXT, max_tokens=16,
                                                   temperature=0, top_p=1, stream=False))
            usage = response["usage"]
            require(response["choices"][0]["text"] == want_text and
                    usage["prompt_tokens"] == 7 and usage["completion_tokens"] == 16, response)
            print("serve: exact reference text, 7 prompt + 16 completion tokens")
        except BaseException:
            log.seek(0)
            print(log.read())
            raise
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    main()

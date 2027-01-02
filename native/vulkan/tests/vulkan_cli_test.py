#!/usr/bin/env python3
"""`bloodengine discover`, `run` and `serve` on Vulkan with a small random model, checked against transformers.

    python3 vulkan_cli_test.py path/to/bloodengine path/to/libbloodengine_vulkan.so
"""
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

import vulkan_models_test as t  # also picks the software driver

exe, lib = (str(Path(p).resolve()) for p in sys.argv[1:3])
ENV = {**os.environ, "BLOODENGINE_VULKAN_LIB": lib}


def run(*args, **env):
    r = subprocess.run([exe, *map(str, args)], capture_output=True, text=True, timeout=60, env={**ENV, **env})
    return r.returncode, r.stdout + r.stderr


def post(port, path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


with tempfile.TemporaryDirectory() as tmp:
    d = Path(tmp) / "model"
    model, V = t.build(d, t.CASES["qwen3-affine4"][0], **t.CASES["qwen3-affine4"][1])
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer, tok.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    tok.train_from_iterator(["the quick brown fox jumps over the lazy dog, again and again"] * 9,
                            trainers.BpeTrainer(vocab_size=V, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok.save(str(d / "tokenizer.json"))

    rc, out = run("discover")
    assert rc == 0 and "[4] Vulkan [dev0]" in out, out
    rc, out = run("discover", VK_DRIVER_FILES="/nonexistent")
    assert rc == 0 and re.search(r"\[4\] Vulkan: +unavailable", out), out
    print("ok   discover, with and without a driver")

    ids = t.prompt(137, V, 1)
    want, _ = t.reference(model, ids, 16)
    for how in (["--backend", "vulkan"], ["--engine-lib", lib]):
        rc, out = run("run", "--model", d, "--ids", ",".join(map(str, ids)), "--gen", 16, *how)
        assert rc == 0 and "TOKENS=" + ",".join(map(str, want)) in out, out
    rc, out = run("run", "--model", d, "--ids", "1,2", "--backend", "vulkan", VK_DRIVER_FILES="/nonexistent")
    assert rc != 0 and "no Vulkan d" in out, out
    print("ok   run: the same words; a clear error without a driver")

    text = "the quick brown fox jumps over"
    want, _ = t.reference(model, tok.encode(text).ids, 12)
    expect = tok.decode(want)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    log = open(Path(tmp) / "serve.log", "w+")
    srv = subprocess.Popen([exe, "serve", "--model", str(d), "--backend", "vulkan", "--port", str(port)], stdout=log, stderr=log, env=ENV)
    try:
        for _ in range(100):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5).read()
                break
            except OSError:
                time.sleep(0.1)
        body = dict(model="m", prompt=text, max_tokens=12, temperature=0)
        got = post(port, "/v1/completions", body)
        assert got["choices"][0]["text"].strip() == expect.strip(), (got, expect)
        out = [None] * 3
        def one(i): out[i] = post(port, "/v1/completions", body)["choices"][0]["text"]
        th = [threading.Thread(target=one, args=(i,)) for i in range(3)]
        [x.start() for x in th]; [x.join() for x in th]
        assert out == [got["choices"][0]["text"]] * 3, out
        chat = post(port, "/v1/chat/completions", dict(model="m", messages=[dict(role="user", content="hello fox")], max_tokens=8, temperature=0.8, seed=3))
        assert chat["choices"][0]["message"] and chat["usage"]["completion_tokens"] >= 1, chat
    except BaseException:
        log.seek(0)
        print(log.read())
        raise
    finally:
        srv.terminate()
        srv.wait(20)
    print("ok   serve: completions equal the reference, three at once, chat with sampling")

#!/usr/bin/env python3
"""Opt-in same-file qwen3moe (Q8_0 or Q4_K_M) native Vulkan test, e.g. for Qwen3-30B-A3B.

    python3 vulkan_gguf_moe_live.py --model Qwen3-30B-A3B-Q4_K_M.gguf --library <dll/so> --device 0 \\
        [--safetensors /path/to/Qwen3-30B-A3B] [--reference ref.npz]

No reference outputs are pinned. An independent CPU FP64 forward pass over the same GGUF (only the chosen
experts are dequantized) checks full-vocabulary logits and next tokens at several prompt lengths and along
the engine's own greedy continuation. Also checks that greedy decoding repeats and that RAM prefix reuse
matches a fresh session. --safetensors compares expert rows with the original model first (CPU only).
--reference reuses saved FP64 logits, or writes them there when the file doesn't exist yet.
Needs NumPy. No downloads, no model writes, no CPU fallback for the engine.
"""
import argparse
import ctypes as C
import os
from pathlib import Path
import time

import numpy as np
from vulkan_gguf_moe_expert_order_check import Gguf, Safetensors, check
from vulkan_gguf_moe_models_test import forward
from vulkan_gguf_q8_live import DECODE_PROMPT, VOCAB, Config, Engine, Stats, prompt, require

LENGTHS = (1, 5, 13)  # prefixes of DECODE_PROMPT; its full length and every decoded step are checked too


def settings(g):
    m = g.meta
    require(m.get("general.architecture") == "qwen3moe", "not a qwen3moe GGUF file")
    require(m.get("general.file_type") in (7, 15), "expected a Q8_0 or Q4_K_M file")
    require(m.get("split.count", 1) <= 1, "split GGUF files aren't supported")
    get = lambda k, d=None: m.get("qwen3moe." + k, d)
    H, Hq = get("embedding_length"), get("attention.head_count")
    return dict(H=H, L=get("block_count"), Hq=Hq, Hkv=get("attention.head_count_kv", Hq), D=get("attention.key_length", H // Hq),
                E=get("expert_count"), top=get("expert_used_count"), V=g.tensors["token_embd.weight"][0][0],
                eps=get("attention.layer_norm_rms_epsilon"), theta=get("rope.freq_base"), norm=bool(get("expert_weights_norm", True)))


class Lazy:
    """A GGUF tensor that is dequantized piece by piece."""
    __array_ufunc__ = None  # lets __rmatmul__ answer

    def __init__(self, g, name):
        self.g, self.name = g, name

    def __getitem__(self, i):
        if len(self.g.tensors[self.name][0]) == 3:
            return self.g.expert(self.name, int(i))
        return np.concatenate([self.g.rows(self.name, t, 1) for t in i])

    @property
    def T(self):
        return self

    def __rmatmul__(self, x):
        n = self.g.tensors[self.name][0][0]
        return np.concatenate([x @ self.g.rows(self.name, i, min(8192, n - i)).T for i in range(0, n, 8192)], -1)


class Weights:
    def __init__(self, g, layers):
        self.g, self.layers, self.t0 = g, layers, time.monotonic()

    def __contains__(self, name):
        return name in self.g.tensors

    def __getitem__(self, name):
        if name.endswith("_exps.weight") or name in ("token_embd.weight", "output.weight"):
            return Lazy(self.g, name)
        if name.endswith(".attn_norm.weight"):
            print(f"\rFP64 reference: layer {int(name.split('.')[1]) + 1}/{self.layers}, {time.monotonic() - self.t0:.0f} s", end="", flush=True)
        return self.g.array(name)


def positions(count):
    return sorted({n for n in LENGTHS if n < len(DECODE_PROMPT)} | set(range(len(DECODE_PROMPT), count + 1)))


def fp64(g, c, ids, path):
    """Logits after each checked prefix of `ids`, and the closest top-k cut."""
    at = positions(len(ids))
    stamp = np.array([len(g.map), c["L"], c["E"]])
    if path and path.exists():
        with np.load(path) as saved:
            require(np.array_equal(saved["stamp"], stamp) and saved["ids"].tolist() == ids,
                    f"{path} was made for another model or continuation")
            return saved["logits"], float(saved["gap"])
    gaps = []
    logits = forward(c, Weights(g, c["L"]), ids, gaps, keep=[n - 1 for n in at])
    print(flush=True)
    if path:
        with open(path, "xb") as f:
            np.savez(f, stamp=stamp, ids=np.array(ids), logits=logits, gap=min(gaps))
    return logits, min(gaps)


def generate(e, steps):
    e.reset()
    out = [e.read(DECODE_PROMPT)[0]]
    for i in range(steps - 1):
        out.append(e.decode(out[-1], len(DECODE_PROMPT) + i + 1))
    return out


def compare(e, ids, logits, tolerance):
    worst = 0.0
    for n, want in zip(positions(len(ids)), logits):
        e.reset()
        first, _, got = e.read(ids[:n])
        err = float(np.abs(np.array(got) - want).max())
        best = int(want.argmax())
        print(f"length {n}: token {first}, FP64 {best}, max logit error {err:.6g}", flush=True)
        require(err < tolerance, f"length {n}: logits are off by {err}, the limit is {tolerance}")
        # A near tie may fall either way; the engine's token still has to be that close to the best.
        require(want[best] - want[first] < 2 * tolerance, f"length {n}: token {first}, expected {best}")
        worst = max(worst, err)
    return worst


def prefix_reuse(e, tolerance):
    e.reset()
    e.read(prompt(137))
    b = prompt(317)
    c = b.copy()
    c[137] = 1234
    for name, ids, expect in (("partial", b, 137), ("full", b, 316), ("divergent", c, 137)):
        token, hit, reused = e.read(ids)
        e.reset(2)
        fresh_token, _, fresh = e.read(ids, 2)
        reused, fresh = np.array(reused), np.array(fresh)
        delta = float(np.abs(reused - fresh).max())
        require(hit == expect and delta < tolerance and fresh[fresh_token] - fresh[token] < 2 * tolerance,
                f"{name}: hit={hit}, fresh={fresh_token}, reused={token}, error={delta}")
        print(f"{name}: {hit} prefix hits, max logit delta {delta:.6g}", flush=True)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--model", type=Path, required=True)
    a.add_argument("--library", type=Path)
    a.add_argument("--device", type=int, default=0)
    a.add_argument("--safetensors", type=Path, help="original model directory or one shard, for the expert-order check")
    a.add_argument("--layer", type=int, help="layer of the expert-order check")
    a.add_argument("--reference", type=Path, help="saved FP64 logits (.npz); written when absent")
    a.add_argument("--reference-only", action="store_true", help="only compute and save the FP64 logits of the prompt, on the CPU")
    a.add_argument("--steps", type=int, default=8, help="greedy tokens to generate and check")
    a.add_argument("--context", type=int, default=2048)
    a.add_argument("--tolerance", type=float, default=0.05, help="largest accepted logit difference")
    cfg = a.parse_args()
    if cfg.reference_only and not cfg.reference:
        a.error("--reference-only needs --reference")
    if not cfg.reference_only and not cfg.library:
        a.error("--library is required")
    if cfg.steps < 1 or cfg.context < 320 + cfg.steps:
        a.error("--steps must be at least 1 and --context at least 320 + steps")

    model = cfg.model.resolve()
    g = Gguf(model)
    c = settings(g)
    require(c["V"] == VOCAB, f"expected the Qwen3 vocabulary of {VOCAB} tokens")
    print(f"qwen3moe: {c['L']} layers, {c['top']} of {c['E']} experts, norm_topk_prob={c['norm']}", flush=True)
    if cfg.safetensors:
        n = check(g, Safetensors(cfg.safetensors), cfg.layer)
        print(f"{n}/{n} expert comparisons passed", flush=True)
    if cfg.reference_only:
        logits, gap = fp64(g, c, DECODE_PROMPT, cfg.reference)
        print(f"FP64 next tokens {[int(r.argmax()) for r in logits]}, closest top-k cut {gap:.3g}")
        return

    require(C.sizeof(Config) == 128 and C.sizeof(Stats) == 64, "ABI structure mismatch")
    os.environ.update(BE_VULKAN_CPU_ONLY="0", BE_VULKAN_DEVICE=str(cfg.device), BE_VULKAN_KV_FP16="0")
    dll_dir = os.add_dll_directory(str(cfg.library.resolve().parent)) if os.name == "nt" else None
    libc = C.CDLL(str(cfg.library.resolve()))
    try:
        # One load for everything: these models are large. Two slots for the prefix comparison.
        with Engine(libc, model, 2, 2, cfg.context) as e:
            got = generate(e, cfg.steps)
            require(generate(e, cfg.steps) == got, "greedy decoding gave other tokens the second time")
            print(f"greedy IDs: {got}", flush=True)
            ids = DECODE_PROMPT + got[:-1]
            if cfg.reference and cfg.reference.exists():  # follow the saved continuation, whoever generated it
                with np.load(cfg.reference) as saved:
                    ids = saved["ids"].tolist()
                require(ids[:len(DECODE_PROMPT)] == DECODE_PROMPT, f"{cfg.reference} holds another prompt")
            logits, gap = fp64(g, c, ids, cfg.reference)
            print(f"closest top-k cut in the router: {gap:.3g}", flush=True)
            worst = compare(e, ids, logits, cfg.tolerance)
            prefix_reuse(e, cfg.tolerance)
    finally:
        if dll_dir:
            dll_dir.close()
    print(f"{len(logits)}/{len(logits)} FP64 checks (max logit error {worst:.6g}), repeated greedy decode and 3/3 RAM-prefix checks passed")


if __name__ == "__main__":
    main()

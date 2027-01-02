#!/usr/bin/env python3
"""Synthetic qwen3moe GGUF (Q8_0 and mixed Q4_K/Q6_K) compatibility vs exact dequantized FP64 reference.

Needs NumPy only. No network or model download. Default CPU Vulkan driver; set BE_VULKAN_CPU_ONLY=0 for real GPU.
python3 vulkan_gguf_moe_models_test.py path/to/libbloodengine_vulkan.so
"""
import contextlib
import ctypes as C
import json
import os
from pathlib import Path
import re
import struct
import sys
import tempfile

import numpy as np
from vulkan_gguf_moe_expert_order_check import Gguf, Safetensors, check
from vulkan_gguf_q8_live import Config, Stats

LVP = Path("/usr/share/vulkan/icd.d/lvp_icd.json")
OK, VULKAN = 0, 4
LIMIT = 2e-3


class Engine:
    def __init__(self, lib, path, context=256):
        self.lib, self.h, self.st = lib, C.c_void_p(), Stats()
        cfg = Config(abi_version=2, max_context=context, max_batch=1, prefix_cache_mode=1, model_dir=str(path).encode())
        self.rc = lib.be_engine_v2_create_configured(VULKAN, C.byref(cfg), C.byref(self.h))

    def __enter__(self):
        assert self.rc == OK, f"load failed: {self.rc}"
        return self

    def __exit__(self, *a):
        self.lib.be_engine_v2_destroy(self.h)

    def prefill(self, ids):
        out = C.c_int32()
        rc = self.lib.be_engine_v2_prefill_ids(self.h, C.c_uint64(1), (C.c_int32 * len(ids))(*ids), len(ids), C.byref(out), C.byref(self.st))
        assert rc == OK, rc
        return out.value

    def generate(self, ids, n):
        out = [self.prefill(ids)]
        while len(out) < n:
            t = C.c_int32()
            rc = self.lib.be_engine_v2_decode_next(self.h, C.c_uint64(1), out[-1], C.c_float(0), C.c_float(1), 0, C.c_uint64(0), C.byref(t), 1, C.byref(self.st))
            assert rc == OK, rc
            out.append(t.value)
        return out

    def logits(self, tok, vocab):
        buf, n = np.zeros(vocab, np.float32), C.c_uint32()
        rc = self.lib.be_engine_v2_eval_logits(self.h, C.c_uint64(1), tok, buf.ctypes.data_as(C.c_void_p), vocab, C.byref(n), C.byref(self.st))
        assert rc == OK and n.value == vocab, rc
        return buf


@contextlib.contextmanager
def env(**values):
    old = {k: os.environ.get(k) for k in values}
    os.environ.update({k: str(v) for k, v in values.items()})
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                del os.environ[k]
            else:
                os.environ[k] = v


@contextlib.contextmanager
def captured_stderr(log):
    """Collect what the library writes to file descriptor 2; the yielded list holds the text afterwards."""
    text, err = [], os.dup(2)
    try:
        with open(log, "wb") as f:
            sys.stderr.flush()
            os.dup2(f.fileno(), 2)
            try:
                yield text
            finally:
                os.dup2(err, 2)
    finally:
        os.close(err)
        text.append(log.read_text(errors="replace"))
        sys.stderr.write(text[0])
        sys.stderr.flush()


def halves(x):
    return x.astype("<f2").view(np.uint8).reshape(-1, 2)


# Independent GGML encoders. Each returns the blocks and the FP64 values they stand for.
def q8_0(w):
    g = w.reshape(-1, 32)
    d = (np.abs(g).max(1, keepdims=True) / 127).astype("<f2").astype(np.float64)
    q = np.clip(np.round(g / d), -127, 127).astype(np.int8)
    return np.concatenate([halves(d), q.view(np.uint8)], 1).tobytes(), (q * d).reshape(w.shape)


def q4_k(w):
    g = w.reshape(-1, 8, 32)
    lo, hi = np.minimum(g.min(2), 0), g.max(2)
    step, off = (hi - lo) / 15, -lo
    d = (step.max(1, keepdims=True) / 63).astype("<f2").astype(np.float64)
    dm = (off.max(1, keepdims=True) / 63).astype("<f2").astype(np.float64)
    sc, mn = (np.clip(np.round(v / s), 0, 63).astype(np.uint8) for v, s in ((step, d), (off, dm)))
    scale, bias = (d * sc)[..., None], (dm * mn)[..., None]
    q = np.clip(np.round((g + bias) / np.where(scale > 0, scale, 1)), 0, 15).astype(np.uint8)
    packed = np.concatenate([sc[:, :4] | ((sc[:, 4:] >> 4) << 6), mn[:, :4] | ((mn[:, 4:] >> 4) << 6),
                             (sc[:, 4:] & 15) | ((mn[:, 4:] & 15) << 4)], 1)
    qs = (q[:, ::2] | (q[:, 1::2] << 4)).reshape(-1, 128)
    return np.concatenate([halves(d), halves(dm), packed, qs], 1).tobytes(), (q * scale - bias).reshape(w.shape)


def q6_k(w):
    g = w.reshape(-1, 16, 16)
    peak = np.take_along_axis(g, np.abs(g).argmax(2)[..., None], 2)[..., 0]
    step = peak / -32  # signed sub-scales, as GGML writes them
    d = (step[np.arange(len(g)), np.abs(step).argmax(1)][:, None] / -128).astype("<f2").astype(np.float64)
    sc = np.clip(np.round(step / d), -128, 127).astype(np.int8)
    scale = (d * sc)[..., None]
    q = (np.clip(np.round(g / np.where(scale != 0, scale, 1)), -32, 31) + 32).astype(np.uint8)
    c = q.reshape(-1, 2, 2, 64)
    ql = ((c[:, :, 0] & 15) | ((c[:, :, 1] & 15) << 4)).reshape(-1, 128)
    c = q.reshape(-1, 2, 4, 32) >> 4
    qh = (c[:, :, 0] | (c[:, :, 1] << 2) | (c[:, :, 2] << 4) | (c[:, :, 3] << 6)).reshape(-1, 64)
    return np.concatenate([ql, qh, sc.view(np.uint8), halves(d)], 1).tobytes(), ((q - 32.0) * scale).reshape(w.shape)


def f32(w):
    f = w.astype("<f4")
    return f.tobytes(), f.astype(np.float64)


ENCODE = {0: f32, 8: q8_0, 12: q4_k, 14: q6_k}


def string(s):
    raw = s.encode()
    return struct.pack("<Q", len(raw)) + raw


def write_gguf(path, meta, tensors):
    entries, payload = [], bytearray()
    for name, (shape, ty, data) in tensors.items():
        payload.extend(bytes((-len(payload)) % 32))
        entries.append((name, tuple(reversed(shape)), ty, len(payload)))
        payload.extend(data)
    header = bytearray(struct.pack("<IIQQ", 0x46554747, 3, len(entries), len(meta)))
    for key, (ty, value) in meta.items():
        header.extend(string(key) + struct.pack("<I", ty))
        header.extend(string(value) if ty == 8 else struct.pack({6: "<f", 7: "<?"}.get(ty, "<I"), value))
    for name, shape, ty, offset in entries:
        header.extend(string(name) + struct.pack("<I", len(shape)))
        for v in shape:
            header.extend(struct.pack("<Q", v))
        header.extend(struct.pack("<IQ", ty, offset))
    header.extend(bytes((-len(header)) % 32))
    path.write_bytes(header + payload)


def write_safetensors(path, tensors):
    head, payload = {}, bytearray()
    for name, w in tensors.items():
        data = w.astype("<f4").tobytes()
        head[name] = dict(dtype="F32", shape=list(w.shape), data_offsets=[len(payload), len(payload) + len(data)])
        payload.extend(data)
    raw = json.dumps(head).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + payload)


def build(tmp, quant, seed, tied=False, norm=None):
    """Write a GGUF and return (path, settings, dequantized weights, unquantized safetensors)."""
    rng = np.random.default_rng(seed)
    k = quant == "Q4_K_M"
    # Unequal widths, so a transposed expert can't pass unnoticed. K-quants need multiples of 256.
    c = dict(H=512 if k else 96, F=256 if k else 64, L=2, Hq=8 if k else 4, Hkv=2, D=32, E=7 if k else 11, top=3, V=157,
             eps=float(np.float32(1e-5)), theta=1000000.0, norm=norm is not False)
    H, F, Q, KV, E = c["H"], c["F"], c["Hq"] * c["D"], c["Hkv"] * c["D"], c["E"]
    meta = {"general.architecture": (8, "qwen3moe"), "general.file_type": (4, 15 if k else 7), "general.alignment": (4, 32)}
    for key, v in {"embedding_length": H, "block_count": c["L"], "attention.head_count": c["Hq"], "attention.head_count_kv": c["Hkv"],
                   "attention.key_length": c["D"], "attention.value_length": c["D"], "feed_forward_length": F * c["top"],
                   "context_length": 512, "expert_count": E, "expert_used_count": c["top"], "expert_feed_forward_length": F}.items():
        meta["qwen3moe." + key] = (4, v)
    meta["qwen3moe.attention.layer_norm_rms_epsilon"] = (6, c["eps"])
    meta["qwen3moe.rope.freq_base"] = (6, c["theta"])
    if norm is not None:
        meta["qwen3moe.expert_weights_norm"] = (7, norm)

    tensors, weights, original = {}, {}, {}

    def add(name, w, ty):
        data, values = ENCODE[ty](w)
        tensors[name], weights[name] = (w.shape, ty, data), values
        return w

    def mat(name, *shape, more=False, gain=1.0):
        return add(name, rng.standard_normal(shape) * gain / np.sqrt(shape[-1]), (14 if more else 12) if k else 8)

    def vec(name, n):
        add(name, 1 + 0.2 * rng.standard_normal(n), 0)

    # A tied embedding is also the head, so it stays small and the layers outweigh it.
    mat("token_embd.weight", c["V"], H, more=tied, gain=3.0 if tied else np.sqrt(H))
    vec("output_norm.weight", H)
    if not tied:
        mat("output.weight", c["V"], H, more=True, gain=2.0)
    for l in range(c["L"]):
        p = f"blk.{l}."
        vec(p + "attn_norm.weight", H)
        vec(p + "ffn_norm.weight", H)
        vec(p + "attn_q_norm.weight", c["D"])
        vec(p + "attn_k_norm.weight", c["D"])
        mat(p + "attn_q.weight", Q, H)
        mat(p + "attn_k.weight", KV, H)
        mat(p + "attn_v.weight", KV, H, more=l == 0)
        mat(p + "attn_output.weight", H, Q, gain=0.5)
        add(p + "ffn_gate_inp.weight", rng.standard_normal((E, H)) * 2 / np.sqrt(H), 0)
        for proj, shape in (("gate", (E, F, H)), ("up", (E, F, H)), ("down", (E, H, F))):
            w = mat(p + f"ffn_{proj}_exps.weight", *shape, more=proj == "down" and l == 0, gain=1.5 if tied else 1.0)
            for e in range(E):
                original[f"model.layers.{l}.mlp.experts.{e}.{proj}_proj.weight"] = w[e]
    path, st = tmp / f"{quant}-{seed}.gguf", tmp / f"{quant}-{seed}.safetensors"
    write_gguf(path, meta, tensors)
    write_safetensors(st, original)
    g = Gguf(path)
    for name, w in weights.items():
        assert np.array_equal(g.array(name), w), f"{name}: decoder disagrees with encoder"
    return path, c, weights, st


def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def forward(c, w, ids, gaps=None, keep=slice(None)):
    """FP64 logits of every position (or those in `keep`). `gaps` collects how close each top-k cut was."""
    T, D = len(ids), c["D"]

    def rms(x, name):
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + c["eps"]) * w[name]

    ang = np.arange(T)[:, None, None] * c["theta"] ** (-np.arange(0, D, 2) / D)

    def rope(x):
        a, b = x[..., :D // 2], x[..., D // 2:]
        return np.concatenate([a * np.cos(ang) - b * np.sin(ang), b * np.cos(ang) + a * np.sin(ang)], -1)

    mask = np.triu(np.full((T, T), -np.inf), 1)
    x = w["token_embd.weight"][ids]
    for l in range(c["L"]):
        p = f"blk.{l}."
        a = rms(x, p + "attn_norm.weight")
        q = rope(rms((a @ w[p + "attn_q.weight"].T).reshape(T, -1, D), p + "attn_q_norm.weight"))
        k = rope(rms((a @ w[p + "attn_k.weight"].T).reshape(T, -1, D), p + "attn_k_norm.weight"))
        v = (a @ w[p + "attn_v.weight"].T).reshape(T, -1, D)
        k, v = (np.repeat(t, c["Hq"] // c["Hkv"], 1) for t in (k, v))
        att = softmax(np.einsum("thd,shd->hts", q, k) / np.sqrt(D) + mask)
        x = x + np.einsum("hts,shd->thd", att, v).reshape(T, -1) @ w[p + "attn_output.weight"].T

        a = rms(x, p + "ffn_norm.weight")
        logits = a @ w[p + "ffn_gate_inp.weight"].T
        probs = softmax(logits)
        order = np.argsort(-logits, 1, kind="stable")
        if gaps is not None:
            cut = np.take_along_axis(logits, order[:, c["top"] - 1:c["top"] + 1], 1)
            gaps.append(float((cut[:, 0] - cut[:, 1]).min()))
        chosen = order[:, :c["top"]]
        share = np.take_along_axis(probs, chosen, 1)
        if c["norm"]:
            share = share / share.sum(1, keepdims=True)
        out = np.zeros_like(x)
        for e in np.unique(chosen):
            t, s = np.nonzero(chosen == e)
            g = a[t] @ w[p + "ffn_gate_exps.weight"][e].T
            h = g / (1 + np.exp(-g)) * (a[t] @ w[p + "ffn_up_exps.weight"][e].T)
            out[t] += share[t, s, None] * (h @ w[p + "ffn_down_exps.weight"][e].T)
        x = x + out
    head = w["output.weight"] if "output.weight" in w else w["token_embd.weight"]
    return rms(x[keep], "output_norm.weight") @ head.T


def reference(c, w, n, steps=4):
    """A prompt, its greedy continuation and the logits. Prompts where FP32 rounding could flip a choice are skipped."""
    for seed in range(200):
        ids = np.random.default_rng(1000 * n + seed).integers(0, c["V"], n).tolist()
        want, rows = [], []
        for _ in range(steps):
            gaps = []
            r = forward(c, w, ids + want, gaps)[-1]
            top = np.sort(r)
            if min(gaps) < 1e-3 or top[-1] - top[-2] < 2 * LIMIT:
                break
            rows.append(r)
            want.append(int(r.argmax()))
        else:
            return ids, want, rows
    raise AssertionError(f"no stable prompt of length {n}")


def run(engine, c, cases, label):
    worst, words = 0.0, 0
    for ids, want, rows in cases:
        assert engine.generate(ids, len(want)) == want, f"{label}: greedy mismatch length {len(ids)}"
        engine.prefill(ids)
        last = ids[-1]
        for token, row in zip(want, rows):
            actual = engine.logits(last, c["V"])
            err = float(np.max(np.abs(actual - row)))
            assert err < LIMIT, f"{label}: FP64 mismatch {err} at length {len(ids)}"
            assert int(actual.argmax()) == token
            assert engine.st.ssd_r == engine.st.ssd_w == 0
            worst, last = max(worst, err), token
        words += len(want)
        print(f"{label} length={len(ids)} words={words} max error={worst:.6g}", flush=True)
    return words


def check_order(path, st):
    g, s = Gguf(path), Safetensors(st)
    assert check(g, s, layer=0, rows=16) == 9
    swapped = dict(s.tensors)
    for proj in ("gate", "up", "down"):
        a, b = (f"model.layers.0.mlp.experts.{e}.{proj}_proj.weight" for e in (0, 1))
        swapped[a], swapped[b] = s.tensors[b], s.tensors[a]
    s.tensors = swapped
    try:
        check(g, s, layer=0, experts=[0], rows=16)
    except RuntimeError:
        return
    raise AssertionError("swapped experts went unnoticed")


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    # Set here, so that vulkan_gguf_moe_live.py can import the reference without choosing a driver.
    os.environ.setdefault("BE_VULKAN_CPU_ONLY", "1")
    if os.environ["BE_VULKAN_CPU_ONLY"] == "1" and LVP.exists():
        os.environ.setdefault("VK_DRIVER_FILES", str(LVP))
    lib = C.CDLL(str(Path(sys.argv[1]).resolve()))
    words = 0
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name)
        for quant, seed, tied, norm in (("Q8_0", 1, False, None), ("Q8_0", 2, True, False), ("Q4_K_M", 3, False, None), ("Q4_K_M", 4, True, False)):
            label = f"{quant} tied={tied} norm={norm is not False}"
            path, c, w, st = build(tmp, quant, seed, tied, norm)
            check_order(path, st)
            cases = [reference(c, w, n) for n in (1, 5, 13, 37, 137)]
            with Engine(lib, path) as engine:
                words += run(engine, c, cases, label)
            if tied:
                continue
            # Room for about two and a half experts per buffer: every expert tensor is cut between experts.
            expert = c["F"] * c["H"] // (2 if quant == "Q4_K_M" else 1)
            with env(BE_VULKAN_MAX_BUFFER=expert * 5 // 2, BE_PREFILL_CHUNK=16), Engine(lib, path, context=64) as engine:
                assert lib.be_engine_v2_context_tokens(engine.h) >= 45
                words += run(engine, c, cases[:4], label + " split")
            # The memory estimate is advisory: too little reported memory gives a warning, and the model still loads.
            with env(BE_VULKAN_MOE_MEMORY=65536):
                with captured_stderr(tmp / "stderr.log") as log:
                    engine = Engine(lib, path)
                with engine:
                    size = r"\d+\.\d+ GiB \((\d+\.\d+) MiB\)"
                    found = re.search(rf"warning: this qwen3moe GGUF model needs {size} of device memory .*has only {size} available", log[0])
                    assert found, f"{label}: no memory warning in {log[0]!r}"
                    need, have = map(float, found.groups())
                    assert have == 0.1 and need > have, f"{label}: memory warning sizes {need} and {have}"
                    words += run(engine, c, cases, label + " memory warning")
    print(f"qwen3moe: {words}/{words} greedy words, full-vocabulary FP64, split-buffer and memory warning checks passed")


if __name__ == "__main__":
    main()

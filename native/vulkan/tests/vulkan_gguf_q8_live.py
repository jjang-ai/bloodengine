#!/usr/bin/env python3
"""Opt-in same-file Qwen3-0.6B Q8_0 native Vulkan test, Windows or Linux.
Usage: python3 vulkan_gguf_q8_live.py --model Qwen3-0.6B-Q8_0.gguf --library <dll/so> --device 0

Pinned real GGUF and raw IDs; reference from llama.cpp Vulkan 2.89.0,
8192 ctx, FP32 KV, one slot, greedy, prompt cache and speculation off.
Checks next-token identity and winning log probability (not bitwise logits),
16 generated IDs, and RAM-only prefix reuse against fresh sessions.
No downloads, no model writes, no CPU fallback. Synthetic exact FP64
reference is covered separately by vulkan_gguf_q8_models_test.py.
"""
import argparse
import ctypes as C
import hashlib
import math
import os
from pathlib import Path

P, U, U64, I, F = C.c_void_p, C.c_uint32, C.c_uint64, C.c_int32, C.c_float
SHA256 = "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031"
VOCAB = 151936
# Raw prompt sequence, exact IDs from the same-file reference.
MID = [9707, 11, 1879, 525, 498, 0, 16, 198, 785, 6722, 315, 9625, 374, 220]
CASES = [(1, 1479, -3.8491947650909424), (2, 358, -0.7293217778205872),
         (137, 9625, -0.0007021507481113076), (317, 6722, -0.00016619155940134078),
         (1025, 525, -5.579150456469506e-05), (4097, 6722, -6.449430657085031e-05)]
DECODE_PROMPT = [151644, 872, 198, 840, 20772, 304, 264, 2421, 22870, 1246, 17951,
                 259, 3341, 525, 8881, 13, 151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271]
DECODE_IDS = [96183, 259, 3341, 525, 8881, 553, 279, 69919, 6815, 315, 279, 17788, 323, 279, 7015, 389]


class Config(C.Structure):
    _fields_ = [(n, U) for n in (
        "abi_version max_context max_batch kv_mode expert_offload_mode expert_offload_pct prefix_cache_mode ram_cache_mb "
        "ssd_cache_mb engram_mode ple_mode spec_mode draft_k flags reserved0 reserved1").split()] + [
        (n, C.c_char_p) for n in "model_dir draft_dir prefix_cache_dir expert_ssd_dir engram_dir r0 r1 r2".split()]


class Stats(C.Structure):
    _fields_ = [("emitted", U), ("accepted", U), ("hit", U), ("status", I), ("us", C.c_double)] + [
        (n, U64) for n in "footprint kv ssd_r ssd_w ctx".split()]


def prompt(n):
    return (MID * ((n + len(MID) - 1) // len(MID)))[:n]


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


class Engine:
    def __init__(self, libc, model, prefix, slots, context=8192):
        def bind(s, ret, *a):
            fn = getattr(libc, "be_engine_v2_" + s)
            fn.restype, fn.argtypes = ret, a
            return fn
        self.destroy = bind("destroy", None, P)
        self.reset_impl = bind("reset_session", I, P, U64)
        self.prefill_impl = bind("prefill_ids", I, P, U64, C.POINTER(I), U, C.POINTER(I), C.POINTER(Stats))
        self.logits_impl = bind("eval_logits", I, P, U64, I, C.POINTER(F), U, C.POINTER(U), C.POINTER(Stats))
        self.decode_impl = bind("decode_next", I, P, U64, I, F, F, U, U64, C.POINTER(I), U, C.POINTER(Stats))
        create = bind("create_configured", I, U, C.POINTER(Config), C.POINTER(P))
        self.h = P()
        cfg = Config(abi_version=2, max_context=context, max_batch=slots, prefix_cache_mode=prefix,
                     expert_offload_mode=1, spec_mode=1, model_dir=str(model).encode())
        rc = create(4, C.byref(cfg), C.byref(self.h))
        require(rc == 0 and self.h.value, f"load failed: {rc}")

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.destroy(self.h)

    def reset(self, sid=1):
        require(self.reset_impl(self.h, sid) == 0, "reset failed")

    @staticmethod
    def stats(rc, st, n):
        require(rc == 0 and st.status == 0 and st.ctx == n and not(st.ssd_r or st.ssd_w),
                f"native status/context/cache error: {rc}, {st.status}, {st.ctx}, {st.ssd_r}/{st.ssd_w}")

    def read(self, ids, sid=1):
        first, st = I(), Stats()
        self.stats(self.prefill_impl(self.h, sid, (I * len(ids))(*ids), len(ids), C.byref(first), C.byref(st)), st, len(ids))
        values, count, st2 = (F * VOCAB)(), U(), Stats()
        self.stats(self.logits_impl(self.h, sid, ids[-1], values, VOCAB, C.byref(count), C.byref(st2)), st2, len(ids))
        require(count.value == VOCAB and all(math.isfinite(v) for v in values), "bad logit vector")
        require(first.value == max(range(VOCAB), key=values.__getitem__), "prefill/logits argmax mismatch")
        return first.value, st.hit, list(values)

    def decode(self, token, n, sid=1):
        out, st = I(), Stats()
        self.stats(self.decode_impl(self.h, sid, token, 0., 1., 0, 42, C.byref(out), 1, C.byref(st)), st, n)
        return out.value


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--model", type=Path, required=True)
    a.add_argument("--library", type=Path, required=True)
    a.add_argument("--device", type=int, default=0)
    cfg = a.parse_args()
    require(C.sizeof(Config) == 128 and C.sizeof(Stats) == 64, "ABI structure mismatch")
    digest = hashlib.sha256()
    with cfg.model.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            digest.update(chunk)
    require(digest.hexdigest() == SHA256, "wrong Q8_0 model file")
    os.environ.update(BE_VULKAN_CPU_ONLY="0", BE_VULKAN_DEVICE=str(cfg.device), BE_VULKAN_KV_FP16="0")
    os.environ.setdefault("BE_VULKAN_COOPMAT", "0")  # FP16 products: the limits below are for the exact shaders
    # Keep the Windows DLL search handle alive during the run.
    dll_dir = os.add_dll_directory(str(cfg.library.resolve().parent)) if os.name == "nt" else None
    libc = C.CDLL(str(cfg.library.resolve()))
    try:
        with Engine(libc, cfg.model.resolve(), 1, 1) as e:
            for n, token, lp in CASES:
                e.reset()
                first, _, scores = e.read(prompt(n))
                top = scores[first]
                actual = scores[token] - top - math.log(math.fsum(math.exp(x-top) for x in scores))
                require(first == token and abs(actual - lp) <= 0.10,
                        f"length {n}: token {first} expected {token}; logprob delta {abs(actual-lp)}")
                print(f"length {n}: first token {token}, logprob delta {abs(actual-lp):.6g}", flush=True)
            e.reset()
            first, _, _ = e.read(DECODE_PROMPT)
            generated = [first]
            for i in range(15):
                generated.append(e.decode(generated[-1], len(DECODE_PROMPT) + i + 1))
            require(generated == DECODE_IDS, f"greedy IDs differ: {generated}")
        with Engine(libc, cfg.model.resolve(), 2, 2) as e:
            e.read(prompt(137))
            b = prompt(317)
            c = b.copy()
            c[137] = 1234
            for name, ids, expect in [("partial", b, 137), ("full", b, 316), ("divergent", c, 137)]:
                token, hit, reused = e.read(ids)
                e.reset(2)
                fresh_token, _, fresh = e.read(ids, 2)
                delta = max(abs(x-y) for x,y in zip(reused, fresh))
                require(hit == expect and token == fresh_token and delta < 0.01,
                        f"{name}: hit={hit}, fresh={fresh_token}, reused={token}, error={delta}")
                print(f"{name}: {hit} prefix hits, max logit delta {delta:.6g}", flush=True)
    finally:
        if dll_dir:
            dll_dir.close()
    print("6/6 first-token, 16/16 greedy decode and 3/3 RAM-prefix checks passed")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Opt-in real-model regression for Muse Glimmer GGUF on native Metal.

Usage: python3 native/metal/tests/metal_muse_gguf.py --model /path/to/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --library /path/to/libbloodengine_metal.dylib

The expected first token IDs/log probabilities were captured on llama.cpp
Metal 2.90.0 with this exact GGUF, 4096 context, Q8_0 K/V, greedy,
one slot, no speculative decoding or prompt cache. It is a same-file
cross-engine parity check, not an FP64 or general model-quality test.
Raw token IDs (including BOS) bypass BloodEngine's tokenizer and chat
template, so the regression isolates the native GGUF execution path.
No models are downloaded. The 30B file needs sufficient unified memory.
"""
import argparse
import ctypes as C
import hashlib
import json
import math
import os
from pathlib import Path
import sys

SHA256 = "ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91"
VOCAB = 202048
LOGPROB_TOLERANCE = 0.10
PLAIN = [954, 7963, 323, 11698, 373]
MATH = [30, 584, 220, 30, 319]
BOS = 200000
MID = [19873, 368] + PLAIN + MATH + [368]


class Config(C.Structure):
    # be_runtime_config_v2_t
    _fields_ = [(name, C.c_uint32) for name in (
        "abi_version max_context max_batch kv_mode expert_offload_mode expert_offload_pct "
        "prefix_cache_mode ram_cache_mb ssd_cache_mb engram_mode ple_mode spec_mode draft_k "
        "flags reserved0 reserved1"
    ).split()] + [(name, C.c_char_p) for name in (
        "model_dir draft_dir prefix_cache_dir expert_ssd_dir engram_dir r0 r1 r2"
    ).split()]


class Stats(C.Structure):
    # be_session_step_out_v2_t
    _fields_ = [
        ("emitted_count", C.c_uint32), ("specdec_accepted", C.c_uint32),
        ("prefix_hit_tokens", C.c_uint32), ("status_code", C.c_int32),
        ("ttft_or_step_us", C.c_double), ("phys_footprint_bytes", C.c_uint64),
        ("kv_bytes_resident", C.c_uint64), ("ssd_read_bytes", C.c_uint64),
        ("ssd_write_bytes", C.c_uint64), ("total_tokens_in_ctx", C.c_uint64),
    ]


def odd_prompt(n):
    return [BOS] + (MID * ((n - len(PLAIN) - 1) // len(MID) + 1))[:n-len(PLAIN)-1] + PLAIN


CASES = [
    ("plain", [BOS] + PLAIN, 13796, -0.49269530177116394),
    ("math", [BOS] + MATH, 220, -0.9653218388557434),
    ("odd-137", odd_prompt(137), 30, -0.6448298096656799),
    ("odd-317", odd_prompt(317), 13796, -0.35422810912132263),
    ("odd-1025", odd_prompt(1025), 30, -0.6714112758636475),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    args = parser.parse_args()
    if sys.platform != "darwin" or C.sizeof(C.c_void_p) != 8:
        parser.error("native Metal on a 64-bit Mac is required")
    digest = hashlib.sha256()
    with args.model.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != SHA256:
        parser.error("GGUF SHA-256 differs from the pinned reference file")

    assert C.sizeof(Config) == 128 and C.sizeof(Stats) == 64
    # Keep this ctypes correctness probe on runtime-JIT shaders. On macOS, the
    # Metal binary-archive compiler can crash when hosted by Python; neither
    # archive reuse nor background AOT is part of this parity comparison.
    os.environ["BE_METAL_FORCE_JIT"] = "1"
    os.environ["BE_METAL_NO_BG_AOT"] = "1"
    lib = C.CDLL(str(args.library.resolve()))
    engine = C.c_void_p()
    def bind(name, args, restype=C.c_int32):
        fn = getattr(lib, "be_engine_v2_" + name)
        fn.argtypes, fn.restype = args, restype
        return fn
    def need(rc):
        if rc != 0:
            raise RuntimeError(f"native engine returned {rc}")
    create = bind("create_configured", [C.c_uint32, C.POINTER(Config), C.POINTER(C.c_void_p)])
    prefill = bind("prefill_ids", [C.c_void_p, C.c_uint64, C.POINTER(C.c_int32), C.c_uint32, C.POINTER(C.c_int32), C.POINTER(Stats)])
    logits = bind("eval_logits", [C.c_void_p, C.c_uint64, C.c_int32, C.POINTER(C.c_float), C.c_uint32, C.POINTER(C.c_uint32), C.POINTER(Stats)])
    reset = bind("reset_session", [C.c_void_p, C.c_uint64])
    destroy = bind("destroy", [C.c_void_p], None)
    config = Config(abi_version=2, max_context=4096, max_batch=1, kv_mode=1,
                    expert_offload_mode=1, prefix_cache_mode=1, engram_mode=3,
                    ple_mode=2, spec_mode=1, model_dir=str(args.model.resolve()).encode())
    need(create(0, C.byref(config), C.byref(engine)))
    if not engine.value:
        raise RuntimeError("native engine returned a null handle")
    failures = 0
    try:
        for name, ids, expected, ref_lp in CASES:
            need(reset(engine, 1))
            tokens = (C.c_int32 * len(ids))(*ids)
            first, n = C.c_int32(), C.c_uint32()
            st1, st2 = Stats(), Stats()
            scores = (C.c_float * VOCAB)()
            need(prefill(engine, 1, tokens, len(ids), C.byref(first), C.byref(st1)))
            need(logits(engine, 1, ids[-1], scores, VOCAB, C.byref(n), C.byref(st2)))
            if n.value != VOCAB or any(math.isnan(x) for x in scores):
                raise RuntimeError("unexpected logit shape or NaN")
            winner = max(range(VOCAB), key=scores.__getitem__)
            top = float(scores[winner])
            if not math.isfinite(top):
                raise RuntimeError("non-finite maximum logit")
            actual_lp = float(scores[expected]) - top - math.log(math.fsum(math.exp(float(x)-top) for x in scores))
            error = abs(actual_lp - ref_lp)
            no_ssd = not (st1.ssd_read_bytes or st1.ssd_write_bytes or st2.ssd_read_bytes or st2.ssd_write_bytes)
            ok = (first.value == expected == winner and math.isfinite(error) and error <= LOGPROB_TOLERANCE
                  and st1.total_tokens_in_ctx == len(ids) and no_ssd)
            print(json.dumps({"case": name, "prompt_len": len(ids), "expected": expected,
                              "prefill_token": first.value, "argmax": winner,
                              "expected_logprob": ref_lp, "actual_logprob": actual_lp,
                              "absolute_error": error, "no_ssd": no_ssd,
                              "context": st1.total_tokens_in_ctx, "pass": ok}), flush=True)
            failures += not ok
    finally:
        destroy(engine)
    print(f"{len(CASES)-failures}/{len(CASES)} native parity cases passed", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

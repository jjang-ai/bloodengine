"""Opt-in M5 prefill regression for ggml-org/Qwen4-35B-A3B-GGUF Q4_K_M.

Pass --library the Metal dylib and --model the first GGUF shard. The same
prompts can also run with BE_EMULATE_NO_NAX=1 to check the Metal 3 path.
"""
import argparse
import ctypes as C
import os
from pathlib import Path

from metal_issue230_prefix_parity import Config, Stats, bind_api


# Raw token IDs isolate prefill from tokenization, generation and speculation.
# Ask for a verbatim copy, supplying the answer through "Parcel 2: inspect".
HEADER = [248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198, 248045, 846, 198]
NOTE = [4109, 16665, 30137, 11, 76787, 19510, 7339, 321, 1433, 25158, 5524, 13]
START = [198, 21864, 198]
PASSAGE = [
    26844, 220, 16, 25, 23331, 22544, 12052, 11, 3150, 220, 19, 65166, 321, 1716, 279, 70038, 1500, 1518, 61665, 13, 198,
    26844, 220, 17, 25, 23331, 39812, 12052, 11, 3150, 220, 20, 65166, 321, 1716, 279, 70038, 1500, 1518, 61665, 13,
]
COPY = [198, 4537, 198, 11762, 1132, 279, 1414, 1881, 20357, 321, 10851, 2652, 52907, 11, 5732, 440,
        41574, 220, 16, 13, 2233, 16308, 11, 874, 48794, 13, 248046, 198, 248045, 74455, 198, 248068, 248069]


def prompt(n):
    tail = START + PASSAGE + COPY + PASSAGE[:26]
    pad = n - len(HEADER) - len(tail)
    return HEADER + (NOTE * (pad // len(NOTE) + 1))[:pad] + tail


def check(rc):
    if rc:
        raise RuntimeError(f"Metal engine returned {rc}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    os.environ["BE_METAL_FORCE_JIT"] = "1"
    os.environ["BE_METAL_NO_BG_AOT"] = "1"
    api = bind_api(C.CDLL(str(args.library.resolve())))
    cfg = Config(abi_version=2, max_context=8192, max_batch=1, kv_mode=1, prefix_cache_mode=1,
                 spec_mode=1, flags=1 << 9, model_dir=os.fsencode(args.model.resolve()))
    engine = C.c_void_p()
    check(api["create"](1, C.byref(cfg), C.byref(engine)))
    try:
        for n in (137, 317, 1025, 4097):
            check(api["reset"](engine, 1))
            ids = (C.c_int32 * n)(*prompt(n))
            first, stats = C.c_int32(), Stats()
            check(api["prefill"](engine, 1, ids, n, C.byref(first), C.byref(stats)))
            print(n, first.value, flush=True)
            if first.value != PASSAGE[26]:
                raise AssertionError(f"{n} tokens: expected ' plum' (39812), got {first.value}")
    finally:
        api["destroy"](engine)


if __name__ == "__main__":
    main()

"""Greedy Qwen4 MTP parity on M5, using a Q4_K_M GGUF with a native MTP head.

Pass --model the first shard (including the draft weights in the shard set)
and --library the Metal dylib. No tokenizer or network access is needed.
"""
import argparse
import ctypes as C
import os
from pathlib import Path

from metal_issue230_prefix_parity import Config, Stats, bind_api
from metal_qwen4_gdn import HEADER, NOTE, check


SPEC_OFF, SPEC_MTP = 1, 5  # be_runtime_config_v2_t
LENGTHS = (137, 317, 1025, 4097, 16385)

# Write a guide to orchard care with a heading and numbered steps.
WRITE = [198, 7734, 264, 11346, 8214, 310, 28536, 364, 264, 3809, 38813, 552, 13, 18037, 440,
         279, 14081, 80282, 10312, 11, 1179, 2873, 47193, 7123, 13, 248046, 198, 248045,
         74455, 198, 248068, 248069]


def generate(api, engine, length, cap):
    check(api["reset"](engine, 1))
    pad = length - len(HEADER) - len(WRITE)
    tokens = HEADER + (NOTE * (1 + pad // len(NOTE)))[:pad] + WRITE
    prompt = (C.c_int32 * length)(*tokens)
    first, stats = C.c_int32(), Stats()
    check(api["prefill"](engine, 1, prompt, length, C.byref(first), C.byref(stats)))
    output = [first.value]
    buf = (C.c_int32 * cap)()
    accepted = 0
    while len(output) < 128 and output[-1] != 248046:
        room = min(cap, 128 - len(output))
        check(api["decode"](engine, 1, output[-1], 0.0, 1.0, 1, 1, buf, room, C.byref(stats)))
        if not 1 <= stats.emitted_count <= room:
            raise AssertionError(f"invalid token count {stats.emitted_count}")
        accepted += stats.specdec_accepted
        output.extend(buf[:stats.emitted_count])
    return output, accepted


def run(api, model, mode):
    # Keep the shard filename intact when a model directory uses symlinks.
    cfg = Config(abi_version=2, max_context=32768, max_batch=1, kv_mode=1, prefix_cache_mode=1,
                 spec_mode=mode, draft_k=2 if mode == SPEC_MTP else 0, flags=1 << 9, model_dir=os.fsencode(model.absolute()))
    engine = C.c_void_p()
    check(api["create"](1, C.byref(cfg), C.byref(engine)))
    try:
        check(api["set_ctrl"](engine, 0, 1))
        return [generate(api, engine, n, 16) for n in LENGTHS]
    finally:
        api["destroy"](engine)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    api = bind_api(C.CDLL(str(args.library.resolve())))
    # Recreate the engine so the comparison covers prefill as well as decoding.
    baseline = run(api, args.model, SPEC_OFF)
    speculative = run(api, args.model, SPEC_MTP)
    for n, (plain, skipped), (draft, accepted) in zip(LENGTHS, baseline, speculative):
        if skipped or not accepted:
            raise AssertionError(f"{n} tokens: expected plain and speculative runs, got {skipped}, {accepted}")
        if plain != draft:
            pos = next((i for i, pair in enumerate(zip(plain, draft)) if pair[0] != pair[1]),
                       min(len(plain), len(draft)))
            raise AssertionError(f"{n} tokens: position {pos}, plain {plain[pos:pos+1]}, MTP {draft[pos:pos+1]}")
        print(f"{n} tokens: matched {len(plain)}, accepted {accepted}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Opt-in official Qwen3-4B Q5_0 same-file Vulkan check, Linux or Windows.
Qwen/Qwen3-4B-GGUF revision bc640142c66e1fdd12af0bd68f40445458f3869b.
Reference llama.cpp Vulkan 2.89.0, raw IDs, greedy, 4608 context, FP32 KV.
The independent CPU FP64 reference uses the same two forced prefixes as
vulkan_gguf_q4_reference.py --q50; full logits optional with NumPy.
"""
import argparse
import ctypes as C
import hashlib
import math
import os
from pathlib import Path
from vulkan_gguf_q8_live import Engine, prompt, require, DECODE_PROMPT
from vulkan_gguf_q4_live import DECODE_IDS as FORCED_IDS

SHA256 = "7f99c1aeefbcf991f04f67104e3d6f7b899e95170359ce081b0618d4f11878f5"
CASES = [(1, 10309, -4.215580463409424), (2, 358, -0.23658551275730133), (137, 9625, -0.0006519893067888916), (317, 6722, -2.0265784769435413e-05), (1025, 525, 0.0), (4097, 6722, -3.099446303167497e-06)]
DECODE_IDS = [96183, 259, 3341, 525, 15503, 8881, 553, 279, 69919, 6815, 315, 279, 17788, 323, 279, 7015]
SINGLE_FP64_TOP = [(10309, -4.23830182970863), (892, -4.321629189416929), (400, -4.633562509187002), (47158, -4.760700994978369), (3110, -4.80921112964682), (57960, -4.962916890024673), (6237, -5.096999733697859), (1128, -5.139997926803418)]
FP64_TOP = [[(96183, -8.650296115034187e-07), (21575, -13.977341024381296), (46, -18.29369390307775), (17951, -20.25913926036296), (51, -20.768559926639995), (85839, -22.485477500547933), (104419, -23.135770117738122), (59161, -23.211083243043625)], [(389, -0.2309460633029676), (13, -1.7753699464447532), (15358, -3.3118443970042453), (11, -8.328418789972245), (22266, -10.193867877337633), (72689, -10.344474875034392), (42744, -11.320793193065755), (2348, -11.565124796216773)]]

def logprob(scores, token):
    top = max(scores)
    return scores[token] - top - math.log(math.fsum(math.exp(x-top) for x in scores))

def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--model", type=Path, required=True)
    a.add_argument("--library", type=Path, required=True)
    a.add_argument("--device", type=int, default=0)
    a.add_argument("--fp64-logits", type=Path, help="optional independent full-vocabulary FP64 .npy")
    a.add_argument("--single-fp64-logits", type=Path, help="optional one-token independent FP64 .npy")
    a.add_argument("--single-only", action="store_true", help="only run the one-token FP64 regression")
    cfg = a.parse_args()
    with cfg.model.open("rb") as f:
        require(hashlib.file_digest(f,"sha256").hexdigest()==SHA256,"wrong Q5_0 file")
    os.environ.update(BE_VULKAN_CPU_ONLY="0", BE_VULKAN_DEVICE=str(cfg.device), BE_VULKAN_KV_FP16="0")
    os.environ.setdefault("BE_VULKAN_COOPMAT", "0")  # FP16 products: the limits below are for the exact shaders
    search = os.add_dll_directory(str(cfg.library.resolve().parent)) if os.name=="nt" else None
    libc = C.CDLL(str(cfg.library.resolve()))
    full_reference = None
    if cfg.fp64_logits:
        import numpy as np
        full_reference = np.load(cfg.fp64_logits,allow_pickle=False)
        require(full_reference.shape==(2,151936),"wrong reference shape")
    single_reference = None
    if cfg.single_fp64_logits:
        import numpy as np
        single_reference = np.load(cfg.single_fp64_logits,allow_pickle=False)
        require(single_reference.shape==(1,151936),"wrong single-token reference shape")
    def single_fp64(scores):
        rank=sorted(range(len(scores)),key=scores.__getitem__,reverse=True)[:len(SINGLE_FP64_TOP)]
        delta=max(abs(logprob(scores,t)-lp) for t,lp in SINGLE_FP64_TOP)
        require(rank==[t for t,_ in SINGLE_FP64_TOP] and delta<.002,f"single-token FP64 rank/logprob mismatch: {rank}, {delta}")
        if single_reference is not None:
            error=float(np.max(np.abs(np.asarray(scores)-single_reference[0])))
            require(error<.002,f"single-token full FP64 vector mismatch: {error}")
            print(f"FP64 1 ID: full-logit max abs error {error:.6g}",flush=True)
        else:
            print(f"FP64 1 ID: top-eight logprob delta {delta:.6g}",flush=True)
    try:
        with Engine(libc,cfg.model.resolve(),1,1,context=4608) as e:
            for n,expected,lp in CASES:
                e.reset()
                first,_,scores=e.read(prompt(n))
                delta=abs(logprob(scores,expected)-lp)
                require(first==expected and delta<=.10,f"length {n}: {first} vs {expected}, delta {delta}")
                print(f"length {n}: {first}, logprob delta {delta:.6g}",flush=True)
                if n==1:
                    single_fp64(scores)
                    if cfg.single_only: return
            e.reset()
            first,_,_=e.read(DECODE_PROMPT)
            got=[first]
            for i in range(15):
                got.append(e.decode(got[-1],len(DECODE_PROMPT)+i+1))
            require(got==DECODE_IDS,f"greedy IDs differ: {got}")
            print(f"decode 16/16: {got}",flush=True)
            for row,ids in enumerate((DECODE_PROMPT,DECODE_PROMPT+FORCED_IDS)):
                e.reset()
                first,_,scores=e.read(ids)
                top=FP64_TOP[row]
                rank=sorted(range(len(scores)),key=scores.__getitem__,reverse=True)[:len(top)]
                delta=max(abs(logprob(scores,t)-lp) for t,lp in top)
                require(rank==[t for t,_ in top] and delta<.002,f"FP64 rank/logprob mismatch: {len(ids)}, {rank}, {delta}")
                if full_reference is not None:
                    error=float(np.max(np.abs(np.asarray(scores)-full_reference[row])))
                    require(error<.002,f"full FP64 vector mismatch: {error}")
                    print(f"FP64 {len(ids)} IDs: full-logit max abs error {error:.6g}",flush=True)
                else:
                    print(f"FP64 {len(ids)} IDs: top-eight logprob delta {delta:.6g}",flush=True)
        # Smaller separate context for the two-slot cache test, not a VRAM fit claim.
        with Engine(libc,cfg.model.resolve(),2,2,context=512) as e:
            e.read(prompt(137))
            b=prompt(317)
            c=b.copy(); c[137]=1234
            for name,ids,expect in [("partial",b,137),("full",b,316),("divergent",c,137)]:
                token,hit,reused=e.read(ids)
                e.reset(2)
                fresh_token,_,fresh=e.read(ids,2)
                delta=max(abs(x-y) for x,y in zip(reused,fresh))
                require(hit==expect and token==fresh_token and delta<.01,f"{name}: {hit}, {token}, {fresh_token}, {delta}")
                print(f"{name}: {hit} prefix hits, max logit delta {delta:.6g}",flush=True)
    finally:
        if search:search.close()
    print("6/6 first tokens, 16/16 greedy IDs, 2/2 FP64 prefixes, 3/3 RAM prefix checks passed")

if __name__=="__main__":
    main()

#!/usr/bin/env python3
"""Opt-in official Qwen3-4B Q5_K_M same-file Vulkan check, Linux or Windows.
Qwen/Qwen3-4B-GGUF revision bc640142c66e1fdd12af0bd68f40445458f3869b.
Reference llama.cpp Vulkan 2.89.0, raw IDs, greedy, 4608 context, FP32 KV.
The independent CPU FP64 reference uses the same two forced prefixes as
vulkan_gguf_q4_reference.py --q5; full logits optional with NumPy.
"""
import argparse
import ctypes as C
import hashlib
import json
import math
import os
from pathlib import Path
from vulkan_gguf_q8_live import Engine, prompt, require, DECODE_PROMPT
from vulkan_gguf_q4_live import DECODE_IDS as FORCED_IDS

SHA256 = "aca596860e8cb40af6539e3f2ea40df305f42515deac56d49c08d39a02e6533f"
CASES = [(1, 25, -1.671746850013733), (2, 358, -0.2848528027534485), (137, 9625, -0.0002568693889770657), (317, 6722, -3.051804378628731e-05), (1025, 525, -7.152559646783629e-07), (4097, 6722, -3.337865791763761e-06)]
DECODE_IDS = [96183, 259, 3341, 525, 15503, 8881, 553, 279, 69919, 6815, 315, 279, 17330, 323, 279, 8059]
SINGLE_FP64_TOP = [(25, -1.6735728639067393), (264, -3.066303462818781), (46944, -3.783082881306645), (458, -4.020798405566905), (3405, -4.025638437846173), (12, -4.049080592247214), (384, -4.390002155959819), (3039, -4.4350388002308305)]
FP64_TOP = [[(96183, -5.913663591069574e-07), (21575, -14.792604711743), (46, -15.3969940067249), (51, -18.650436257120376), (17951, -21.22147585529914), (85839, -22.174361708958386), (59161, -22.519969720007946), (20353, -22.890965985738255)], [(389, -5.131411784530865e-07), (15358, -14.751723311415846), (13, -15.989840277919539), (7219, -20.096458345262075), (3488, -20.350373207451312), (72689, -20.457688979831214), (8630, -21.02904181254032), (11, -21.54645795180273)]]

def logprob(scores, token):
    top = max(scores)
    return scores[token] - top - math.log(math.fsum(math.exp(x-top) for x in scores))

def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--model", type=Path, required=True)
    a.add_argument("--library", type=Path, required=True)
    a.add_argument("--device", type=int, default=0)
    a.add_argument("--reference", type=Path, help="optional same-file llama.cpp raw-ID reference JSON to check against pinned outputs")
    a.add_argument("--fp64-logits", type=Path, help="optional independent full-vocabulary FP64 .npy")
    a.add_argument("--single-fp64-logits", type=Path, help="optional one-token independent FP64 .npy")
    a.add_argument("--single-only", action="store_true", help="only run the one-token FP64 regression")
    cfg = a.parse_args()
    with cfg.model.open("rb") as f:
        require(hashlib.file_digest(f,"sha256").hexdigest()==SHA256,"wrong Q5_K_M file")
    if cfg.reference:
        rows=json.loads(cfg.reference.read_text())
        require(len(rows)==7,"bad reference count")
        for (n,token,lp),row in zip(CASES,rows[:6]):
            ref=row["reference"]
            require(row["ids"]==prompt(n) and ref["tokens"]==[token] and
                    abs(ref["completion_probabilities"][0]["logprob"]-lp)<=.10,"wrong reference prompt/result")
        require(rows[6]["ids"]==DECODE_PROMPT and rows[6]["reference"]["tokens"]==DECODE_IDS,
                "wrong decode reference")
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

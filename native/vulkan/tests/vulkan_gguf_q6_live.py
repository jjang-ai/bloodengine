#!/usr/bin/env python3
"""Opt-in official Qwen3-4B Q6_K same-file Vulkan check, Linux or Windows.
Qwen/Qwen3-4B-GGUF revision bc640142c66e1fdd12af0bd68f40445458f3869b.
Reference llama.cpp Vulkan 2.89.0, raw IDs, greedy, 4608 context, FP32 KV.
The independent CPU FP64 reference uses the same two forced prefixes as
vulkan_gguf_q4_reference.py --q6-only; full logits optional with NumPy.
"""
import argparse
import ctypes as C
import hashlib
import math
import os
from pathlib import Path
from vulkan_gguf_q8_live import Engine, prompt, require, DECODE_PROMPT
from vulkan_gguf_q4_live import DECODE_IDS as FORCED_IDS

SHA256 = "8a08533841623c2a689763b9318d8e27b3e052ad5b38015d4be4c04fa96f68a3"
CASES = [(1,27,-3.243215560913086), (2,358,-0.24171890318393707),
         (137,9625,-0.0001264890597667545), (317,6722,-1.5735749911982566e-05),
         (1025,525,-3.576279254957626e-07), (4097,6722,-2.3841887468734058e-06)]
DECODE_IDS = [96183,259,3341,525,15503,8881,553,279,69919,6815,315,279,17330,323,279,8059]
FP64_TOP = [
    [(96183,-5.349488549026189e-07),(21575,-14.595719195049222),(46,-16.422043934906664),(51,-20.10595006084941),
     (17951,-21.525508129112247),(85839,-22.304193691545933),(59161,-23.18787759243415),(20353,-23.293539220776598)],
    [(389,-6.020862765475975e-07),(13,-14.734571034586475),(15358,-15.458285326970982),(3488,-19.720961017107843),
     (7219,-19.89524726939835),(8630,-20.356697347441415),(72689,-20.882795369652797),(128248,-21.267432061156555)]]

def logprob(scores, token):
    top = max(scores)
    return scores[token] - top - math.log(math.fsum(math.exp(x-top) for x in scores))

def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--model", type=Path, required=True)
    a.add_argument("--library", type=Path, required=True)
    a.add_argument("--device", type=int, default=0)
    a.add_argument("--fp64-logits", type=Path, help="optional independent full-vocabulary FP64 .npy")
    cfg = a.parse_args()
    with cfg.model.open("rb") as f:
        require(hashlib.file_digest(f,"sha256").hexdigest()==SHA256,"wrong Q6_K file")
    os.environ.update(BE_VULKAN_CPU_ONLY="0", BE_VULKAN_DEVICE=str(cfg.device), BE_VULKAN_KV_FP16="0")
    os.environ.setdefault("BE_VULKAN_COOPMAT", "0")  # FP16 products: the limits below are for the exact shaders
    search = os.add_dll_directory(str(cfg.library.resolve().parent)) if os.name=="nt" else None
    libc = C.CDLL(str(cfg.library.resolve()))
    full_reference = None
    if cfg.fp64_logits:
        import numpy as np
        full_reference = np.load(cfg.fp64_logits,allow_pickle=False)
        require(full_reference.shape==(2,151936),"wrong reference shape")
    try:
        with Engine(libc,cfg.model.resolve(),1,1,context=4608) as e:
            for n,expected,lp in CASES:
                e.reset()
                first,_,scores=e.read(prompt(n))
                delta=abs(logprob(scores,expected)-lp)
                require(first==expected and delta<=.10,f"length {n}: {first} vs {expected}, delta {delta}")
                print(f"length {n}: {first}, logprob delta {delta:.6g}",flush=True)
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

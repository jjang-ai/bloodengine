#!/usr/bin/env python3
"""Opt-in mixed Q4_K_M same-file Vulkan live check using pinned llama.cpp reference outputs.
Reference first six prompts: raw IDs, 1,2,137,317,1025,4097 tokens; final prompt 16 greedy IDs.
Publisher: Qwen/Qwen3-4B-GGUF, revision bc640142c66e1fdd12af0bd68f40445458f3869b.
Reference generated with llama.cpp Vulkan 2.89.0 at 8192 ctx, FP32 KV, no cache/spec.
No weights downloaded or modified. This is correctness, not a speed benchmark.
"""
import argparse
import ctypes as C
import hashlib
import json
import math
import os
from pathlib import Path
from vulkan_gguf_q8_live import Engine, prompt, require, DECODE_PROMPT, Config, Stats

SHA256 = "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5"
CASES = [(1,892,-2.5740303993225098), (2,358,-0.23790651559829712),
         (137,9625,-2.8968277547392063e-05), (317,6722,-2.467662670824211e-05),
         (1025,525,0.0), (4097,6722,-2.5033982637978625e-06)]
DECODE_IDS = [96183,259,3341,525,15503,8881,553,279,69919,6815,315,279,17788,323,279,7015]
# Independent CPU FP64 reference for the forced 41-ID prefix. Unlike the
# external Vulkan comparison, this result holds across both tested GPUs:
# llama.cpp Vulkan can reverse the top-two ranking on this particular prefix.
FP64_NEXT = 15358
FP64_TOP = [(15358,-0.7499652436603439),(389,-0.8437754349513034),
            (13,-2.3457945424163205),(22266,-7.306587443356849),
            (11,-7.4537224344538435),(72689,-8.206640093689536),
            (42744,-9.25123813926389),(34922,-9.613561091655232)]

def check_fp64(e, got):
    # Independent reference, not llama.cpp's path-dependent approximation.
    token17 = e.decode(got[-1], len(DECODE_PROMPT)+len(got))
    e.reset()
    forced, _, vals = e.read(DECODE_PROMPT+DECODE_IDS)
    peak = max(vals)
    logz = peak + math.log(math.fsum(math.exp(v-peak) for v in vals))
    rank = sorted(range(len(vals)), key=vals.__getitem__, reverse=True)[:len(FP64_TOP)]
    max_delta = max(abs(vals[t]-logz-lp) for t,lp in FP64_TOP)
    require(token17 == forced == FP64_NEXT and rank == [t for t,_ in FP64_TOP] and max_delta < 0.002,
            f"FP64 rank-flip regression: incremental={token17}, forced={forced}, delta={max_delta}")
    print(f"FP64 token-17 regression: {forced}, top-eight logprob delta {max_delta:.6g}", flush=True)


def decode_fixture(e):
    e.reset()
    first, _, _ = e.read(DECODE_PROMPT)
    got = [first]
    for i in range(15):
        got.append(e.decode(got[-1], len(DECODE_PROMPT)+i+1))
    require(got == DECODE_IDS, f"greedy decode mismatch: {got}")
    return got


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--model", type=Path, required=True)
    a.add_argument("--library", type=Path, required=True)
    a.add_argument("--reference", type=Path, help="optional saved reference JSON to check against pinned outputs")
    a.add_argument("--device",type=int,default=0)
    a.add_argument("--fp64-only", action="store_true", help="run just the short independent regression")
    cfg=a.parse_args()
    with cfg.model.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == SHA256, "wrong Q4_K_M file")
    require(C.sizeof(Config) == 128 and C.sizeof(Stats) == 64, "ABI size mismatch")
    if cfg.reference:
        rows=json.loads(cfg.reference.read_text())
        require(len(rows)==7,"wrong reference")
        for (n,token,lp), row in zip(CASES,rows[:6]):
            require(row["ids"]==prompt(n) and row["reference"]["tokens"]==[token] and
                    row["reference"]["completion_probabilities"][0]["logprob"]==lp,"unexpected reference")
        require(rows[6]["ids"]==DECODE_PROMPT and rows[6]["reference"]["tokens"]==DECODE_IDS,"unexpected decode reference")
    os.environ.update(BE_VULKAN_CPU_ONLY="0", BE_VULKAN_DEVICE=str(cfg.device), BE_VULKAN_KV_FP16="0")
    os.environ.setdefault("BE_VULKAN_COOPMAT", "0")  # FP16 products: the limits below are for the exact shaders
    dll_dir=os.add_dll_directory(str(cfg.library.resolve().parent)) if os.name=="nt" else None
    libc=C.CDLL(str(cfg.library.resolve()))
    failures=[]
    try:
        with Engine(libc,cfg.model.resolve(),1,1) as e:
            if cfg.fp64_only:
                check_fp64(e, decode_fixture(e))
                return
            for n,expected,lp in CASES:
                e.reset()
                first,_,scores=e.read(prompt(n))
                top=max(scores)
                actual=scores[expected]-top-math.log(math.fsum(math.exp(x-top) for x in scores))
                delta=abs(actual-lp)
                if first!=expected or delta>0.10:
                    failures.append(f"length {n}: {first} vs {expected}, logprob delta {delta:.6g}")
                print(f"length {n}: got {first}, expected {expected}, logprob delta {delta:.6g}",flush=True)
            got = decode_fixture(e)
            print(f"decode 16/16: {got}",flush=True)
            check_fp64(e, got)
        with Engine(libc,cfg.model.resolve(),2,2) as e:
            e.read(prompt(137))
            b=prompt(317)
            c=b.copy(); c[137]=1234
            for name,ids,expect in [("partial",b,137),("full",b,316),("divergent",c,137)]:
                token,hit,reused=e.read(ids)
                e.reset(2)
                fresh_token,_,fresh=e.read(ids,2)
                delta=max(abs(x-y) for x,y in zip(reused,fresh))
                print(f"{name}: {hit} prefix hits, max logit delta {delta:.6g}",flush=True)
                if hit != expect or token!=fresh_token or delta>=0.01: failures.append(f"{name}: cache parity")
    finally:
        if dll_dir: dll_dir.close()
    require(not failures,"; ".join(failures))
    print("6/6 first-token, 17/17 greedy including independent FP64 token-17, and 3/3 RAM-prefix checks passed")
if __name__=="__main__": main()

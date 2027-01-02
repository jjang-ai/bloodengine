#!/usr/bin/env python3
"""Opt-in official Qwen2.5-0.5B/1.5B-Instruct Q8_0 same-file Vulkan check, Linux or Windows.
Qwen/Qwen2.5-0.5B-Instruct-GGUF revision 9217f5db79a29953eb74d5343926648285ec7e67.
Qwen/Qwen2.5-1.5B-Instruct-GGUF revision 91cad51170dc346986eccefdc2dd33a9da36ead9.
Reference llama.cpp Vulkan 2.89.0, raw IDs, greedy, 4608 context, FP32 KV.
The independent CPU FP64 reference uses the same two forced prefixes as
vulkan_gguf_qwen2_reference.py; full logits optional with NumPy.
"""
import argparse
import ctypes as C
import hashlib
import math
import os
from pathlib import Path
from vulkan_gguf_q8_live import Engine, prompt, require, DECODE_PROMPT
from vulkan_gguf_q4_live import DECODE_IDS as FORCED_IDS

SHA256 = "ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e"
CASES = [(1, 271, -1.4851174354553223), (2, 358, -0.9339866042137146), (137, 9625, -0.0004651435883715749), (317, 6722, -0.0007939509232528508), (1025, 525, -0.0006989298271946609), (4097, 6722, -0.0009924924233928323)]
DECODE_IDS = [96183, 259, 3341, 525, 8881, 553, 279, 69919, 6815, 315, 279, 17788, 323, 279, 7015, 389]
FP64_TOP = [[(271, -1.4857592162391755), (11, -2.1043016899755287), (198, -2.7250411706270956), (3837, -3.230854650431491), (17091, -4.564505714397336), (18137, -4.754804775622615), (678, -4.791918433897875), (14, -4.801628259095267)], [(96183, -0.31443569885681444), (11206, -3.523155230166778), (785, -3.68714901176475), (21575, -4.4529889376516545), (17951, -4.563902508286255), (1986, -5.03493481039595), (4340, -5.125482316898595), (86477, -5.256804139270803)], [(389, -0.6248594776741241), (13, -1.2268134826987191), (11, -1.9439896909821135), (438, -5.010656891299106), (10856, -5.9155632616213785), (5193, -6.171996658734645), (320, -6.240643916153489), (15358, -6.3271872054616045)]]

SHA15="d7efb072e7724d25048a4fda0a3e10b04bdef5d06b1403a1c93bd9f1240a63c8"
CASES15 = [(1, 11, -1.364729881286621), (2, 358, -0.8559129238128662), (137, 9625, -0.0008278934983536601), (317, 6722, -0.0006324264104478061), (1025, 525, -0.0002777366025839001), (4097, 6722, -0.0005976555403321981)]
DECODE15 = [96183, 259, 3341, 525, 8881, 553, 279, 69919, 6815, 315, 279, 17788, 389, 279, 9237, 594]
FP6415 = [[(11, -1.365157547269665), (13, -1.508397993949889), (198, -2.773960148086233), (323, -2.9504004958469023), (358, -3.242924462139933), (0, -3.2464061324112192), (3837, -3.8059028974198137), (678, -3.89719294954213)], [(96183, -0.01601399194867411), (785, -5.171302108250631), (46, -5.304632115738218), (51, -6.655963620418517), (334, -6.833585066724168), (21575, -9.210433602565333), (1249, -9.223953403416171), (14374, -9.278261541186458)], [(389, -0.09941288953474484), (13, -2.8406643237735785), (11, -4.171091111847681), (15358, -4.6708881442215295), (5193, -5.131388197661015), (22266, -6.424784271650325), (42744, -7.075454245542997), (594, -7.285428485092997)]]

def logprob(scores, token):
    top = max(scores)
    return scores[token] - top - math.log(math.fsum(math.exp(x-top) for x in scores))

def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--model", type=Path, required=True)
    a.add_argument("--library", type=Path, required=True)
    a.add_argument("--device", type=int, default=0)
    a.add_argument("--fp64-logits", type=Path, help="optional independent full-vocabulary FP64 .npy")
    a.add_argument("--variant",choices=["0.5b","1.5b"],default="0.5b")
    cfg = a.parse_args()
    large=cfg.variant=="1.5b"
    cases, decode_ids, fp64_top = (CASES15,DECODE15,FP6415) if large else (CASES,DECODE_IDS,FP64_TOP)
    with cfg.model.open("rb") as f:
        require(hashlib.file_digest(f,"sha256").hexdigest()==(SHA15 if large else SHA256),"wrong Qwen2 Q8_0 file")
    os.environ.update(BE_VULKAN_CPU_ONLY="0", BE_VULKAN_DEVICE=str(cfg.device), BE_VULKAN_KV_FP16="0")
    os.environ.setdefault("BE_VULKAN_COOPMAT", "0")  # FP16 products: the limits below are for the exact shaders
    search = os.add_dll_directory(str(cfg.library.resolve().parent)) if os.name=="nt" else None
    libc = C.CDLL(str(cfg.library.resolve()))
    full_reference = None
    if cfg.fp64_logits:
        import numpy as np
        full_reference = np.load(cfg.fp64_logits,allow_pickle=False)
        require(full_reference.shape==(3,151936),"wrong reference shape")
    try:
        with Engine(libc,cfg.model.resolve(),1,1,context=4608) as e:
            for n,expected,lp in cases:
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
            require(got==decode_ids,f"greedy IDs differ: {got}")
            print(f"decode 16/16: {got}",flush=True)
            for row,ids in enumerate((prompt(1),DECODE_PROMPT,DECODE_PROMPT+FORCED_IDS)):
                e.reset()
                first,_,scores=e.read(ids)
                top=fp64_top[row]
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
    print("6/6 first tokens, 16/16 greedy IDs, 3/3 FP64 prefixes, 3/3 RAM prefix checks passed")

if __name__=="__main__":
    main()

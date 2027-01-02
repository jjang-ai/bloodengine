#!/usr/bin/env python3
"""Same-file Qwen2.5 Q4_K_M native Vulkan vs pinned llama.cpp and CPU FP64.
Generate independent reference with vulkan_gguf_qwen2_q4km_reference.py.
No model downloads, SSD cache, speculation or runtime weight changes.
"""
import argparse,ctypes as C,hashlib,json,math,os,subprocess,sys
from pathlib import Path
import numpy as np
from vulkan_gguf_q8_live import Engine,Stats,I,F,U,prompt,require,DECODE_PROMPT
from vulkan_gguf_q4_live import DECODE_IDS as FORCED_IDS
from vulkan_gguf_qwen2_q4km_contract import validate_library, physical_env, require_physical_gpu

SHA256 = {
    "0.5b":"74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db",
    "1.5b":"6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e",
    "coder-7b":"509287f78cb4d4cf6b3843734733b914b2c158e43e22a7f4bf5e963800894d3c",
}

# Actual Qwen2.5-Coder ChatML coding prompt, tokenized with the exact same file.
CODER_PROMPT=[151644,8948,198,2610,525,264,10950,10822,17847,13,151645,198,151644,872,198,7985,264,13027,729,429,15804,264,27445,1034,11,5203,6978,553,279,1156,2070,11,323,47417,279,5461,897,369,1817,1874,13,39565,1172,13027,2038,13,151645,198,151644,77091,198]
def read(e,ids,vocab,sid=1):
    first,st=I(),Stats()
    e.stats(e.prefill_impl(e.h,sid,(I*len(ids))(*ids),len(ids),C.byref(first),C.byref(st)),st,len(ids))
    values,count,st2=(F*vocab)(),U(),Stats()
    e.stats(e.logits_impl(e.h,sid,ids[-1],values,vocab,C.byref(count),C.byref(st2)),st2,len(ids))
    scores=np.ctypeslib.as_array(values).astype(np.float64)
    require(count.value==vocab and np.all(np.isfinite(scores)), "invalid logits vector")
    require(first.value==int(scores.argmax()), "prefill vs logits argmax mismatch")
    return first.value,st.hit,scores

def lp(scores,token):
    top=float(np.max(scores))
    return float(scores[token]-top-np.log(np.sum(np.exp(scores-top))))

def parse_args():
    a=argparse.ArgumentParser(description=__doc__)
    for n in ("model","library","fp64-logits","reference"):a.add_argument("--"+n,type=Path,required=True)
    a.add_argument("--variant",choices=list(SHA256),required=True)
    a.add_argument("--device",type=int,default=0)
    return a.parse_args()

def worker():
    c=parse_args()
    with c.model.open("rb") as f:require(hashlib.file_digest(f,"sha256").hexdigest()==SHA256[c.variant],"wrong model file")
    os.environ.update(BE_VULKAN_CPU_ONLY="0",BE_VULKAN_DEVICE=str(c.device),BE_VULKAN_KV_FP16="0",BE_VULKAN_COOPMAT="0")
    oracle=np.load(c.fp64_logits,allow_pickle=False)
    vocab = 152064 if c.variant=="coder-7b" else 151936
    decode_prompt=CODER_PROMPT if c.variant=="coder-7b" else DECODE_PROMPT
    require(oracle.shape==(3,vocab),"wrong independent FP64 reference shape")
    ref=json.loads(c.reference.read_text());lengths=(1,2,137,317,1025,4097)
    require(len(ref)==7 and all(r["ids"]==prompt(n) for r,n in zip(ref,lengths)) and ref[-1]["ids"]==decode_prompt,"wrong raw reference prompts")
    search=os.add_dll_directory(str(c.library.resolve().parent)) if os.name=="nt" else None
    lib=C.CDLL(str(c.library.resolve()))
    try:
        with Engine(lib,c.model.resolve(),1,1,context=4608) as e:
            for row,n in zip(ref,lengths):
                e.reset();first,_,scores=read(e,prompt(n),vocab)
                r=row["reference"];expected=r["tokens"][0];ref_lp=r["completion_probabilities"][0]["logprob"]
                delta=abs(lp(scores,expected)-ref_lp)
                require(first==expected and delta<=.10,f"length {n}: first={first} expected={expected}, delta={delta}")
                print(f"length {n}: {first}, reference logprob delta {delta:.6g}",flush=True)
            e.reset();first,_,_=read(e,decode_prompt,vocab);got=[first]
            for i in range(15):got.append(e.decode(got[-1],len(decode_prompt)+i+1))
            require(got==ref[-1]["reference"]["tokens"],f"greedy IDs mismatch: {got}")
            print(f"decode 16/16: {got}",flush=True)
            for row,ids in enumerate((prompt(1),DECODE_PROMPT,DECODE_PROMPT+FORCED_IDS)):
                e.reset();first,_,scores=read(e,ids,vocab)
                err=float(np.max(np.abs(scores-oracle[row])))
                require(first==int(oracle[row].argmax()) and err<.002,f"FP64 mismatch, prefix {len(ids)}, error {err}")
                print(f"FP64 {len(ids)} IDs: full-logit max abs error {err:.6g}",flush=True)
        with Engine(lib,c.model.resolve(),2,2,context=512) as e:
            read(e,prompt(137),vocab); b=prompt(317); d=b.copy(); d[137]=1234
            for name,ids,expected in (("partial",b,137),("full",b,316),("divergent",d,137)):
                token,hit,reused=read(e,ids,vocab);e.reset(2)
                fresh,_,scores=read(e,ids,vocab,2);delta=float(np.max(np.abs(scores-reused)))
                require(hit==expected and token==fresh and delta<.01,f"{name} hit={hit} expected={expected}, delta={delta}")
                print(f"{name}: {hit} prefix hits, max logit delta {delta:.6g}",flush=True)
    finally:
        if search:search.close()

def main():
    c=parse_args()
    library=validate_library(c.library)
    # Capture the worker's native stderr, including C/C++ driver warnings.
    # Python redirect_stderr does not capture native writes (notably on Windows).
    cmd=[sys.executable,"-c","import vulkan_gguf_qwen2_q4km_live as m; m.worker()",
         "--model",str(c.model.resolve()),"--library",str(library),
         "--fp64-logits",str(c.fp64_logits.resolve()),"--reference",str(c.reference.resolve()),
         "--variant",c.variant,"--device",str(c.device)]
    run=subprocess.run(cmd,cwd=Path(__file__).resolve().parent,env=physical_env(library,c.device),
                       capture_output=True,text=True,timeout=1800)
    print(run.stdout,end="",flush=True)
    print(run.stderr,end="",file=sys.stderr,flush=True)
    require(run.returncode==0,"native Vulkan reference worker failed")
    require_physical_gpu(run.stderr,expected_loads=2)
    print("6/6 first tokens, 16/16 greedy IDs, 3/3 FP64 prefixes, 3/3 RAM-prefix checks passed")
if __name__=="__main__":main()

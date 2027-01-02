"""Independent CPU FP64 Qwen3 forward: gguf 0.19.0, torch 2.9.1+cpu, NumPy. Test only.
No full-model dequantized tensor or output file. 768-row weight chunks in RAM.
"""
import argparse,gguf,torch,numpy as np,torch.nn.functional as F,pathlib,json,hashlib,time
from vulkan_gguf_q4_live import SHA256, DECODE_IDS, DECODE_PROMPT
args=argparse.ArgumentParser(description=__doc__)
args.add_argument("--model",type=pathlib.Path,required=True)
args.add_argument("--output",type=pathlib.Path,required=True)
args.add_argument("--q50",action="store_true",help="use official Qwen3-4B Q5_0 with the same forced prefixes")
args.add_argument("--q6-only",action="store_true",help="use the official Qwen3-4B Q6_K file on the same forced prefixes")
args.add_argument("--q5",action="store_true",help="use the official Qwen3-4B Q5_K_M file on the same forced prefixes")
args.add_argument("--single-token",action="store_true",help="reference for the first standard one-token prompt")
cfg=args.parse_args()
model=cfg.model
with model.open("rb") as f:
    expected = "7f99c1aeefbcf991f04f67104e3d6f7b899e95170359ce081b0618d4f11878f5" if cfg.q50 else "8a08533841623c2a689763b9318d8e27b3e052ad5b38015d4be4c04fa96f68a3" if cfg.q6_only else "aca596860e8cb40af6539e3f2ea40df305f42515deac56d49c08d39a02e6533f" if cfg.q5 else SHA256
    assert hashlib.file_digest(f,"sha256").hexdigest()==expected
from vulkan_gguf_q8_live import prompt
ids=prompt(1) if cfg.single_token else DECODE_PROMPT+DECODE_IDS
assert len(ids)==(1 if cfg.single_token else 41)
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
torch.set_grad_enabled(False)
R=gguf.GGUFReader(str(model))
T={t.name:t for t in R.tensors}
N=len(ids); H=2560; QH=32; KH=8; D=128; L=36; eps=9.999999974752427e-7
def weight(name,rows=None):
    t=T[name]
    data=t.data if rows is None else t.data[rows]
    return torch.from_numpy(np.array(gguf.dequantize(data,t.tensor_type),dtype=np.float64,copy=True))
def linear(x,name):
    t=T[name]; n=int(t.shape[1]); ys=[]
    for i in range(0,n,768):
        w=weight(name,slice(i,min(n,i+768)))
        ys.append(F.linear(x,w))
        del w
    return torch.cat(ys,dim=-1)
def norm(x,name):
    return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+eps)*weight(name)
def rotate(x):
    h=x.shape[-1]//2
    return torch.cat((-x[...,h:],x[...,:h]),dim=-1)
pos=torch.arange(N,dtype=torch.double)
freq=1.0/(1000000.0**(torch.arange(0,D,2,dtype=torch.double)/D))
ang=pos[:,None]*freq[None,:]
c=torch.cat((ang.cos(),ang.cos()),-1)[None,:,:]
s=torch.cat((ang.sin(),ang.sin()),-1)[None,:,:]
causal=torch.ones((N,N),dtype=torch.bool).triu(1)
x=weight("token_embd.weight",np.array(ids))
assert tuple(x.shape)==(N,H)
t0=time.monotonic()
for i in range(L):
    p=f"blk.{i}."
    a=norm(x,p+"attn_norm.weight")
    q=linear(a,p+"attn_q.weight").reshape(N,QH,D)
    k=linear(a,p+"attn_k.weight").reshape(N,KH,D)
    v=linear(a,p+"attn_v.weight").reshape(N,KH,D)
    q=norm(q,p+"attn_q_norm.weight").transpose(0,1)
    k=norm(k,p+"attn_k_norm.weight").transpose(0,1)
    v=v.transpose(0,1)
    q=q*c+rotate(q)*s
    k=k*c+rotate(k)*s
    k=k.repeat_interleave(QH//KH,dim=0)
    v=v.repeat_interleave(QH//KH,dim=0)
    attn=(q@k.transpose(-1,-2))/(D**0.5)
    attn=attn.masked_fill(causal,float("-inf")).softmax(-1)
    out=(attn@v).transpose(0,1).reshape(N,QH*D)
    x=x+linear(out,p+"attn_output.weight")
    a=norm(x,p+"ffn_norm.weight")
    x=x+linear(F.silu(linear(a,p+"ffn_gate.weight"))*linear(a,p+"ffn_up.weight"),p+"ffn_down.weight")
    assert torch.isfinite(x).all()
    if i%3==2 or i==0: print("layer",i+1,"elapsed",round(time.monotonic()-t0,2),flush=True)
x=norm(x[[0] if cfg.single_token else [24,40]],"output_norm.weight")
head="output.weight" if "output.weight" in T else "token_embd.weight"
logits=linear(x,head)
lps=logits.log_softmax(dim=-1)
results=[]
for i,prefix in enumerate([1] if cfg.single_token else [25,41]):
    values,indices=lps[i].topk(8)
    ans={"prefix":prefix,"winner":int(indices[0]),"top":[{"id":int(k),"logprob":float(v)} for k,v in zip(indices,values)]}
    print(ans,flush=True); results.append(ans)
out=cfg.output
out.mkdir(parents=True,exist_ok=False)
(out/"reference.json").write_text(json.dumps({"ids":ids,"results":results},indent=2))
np.save(out/"reference-logits.npy",logits.numpy())

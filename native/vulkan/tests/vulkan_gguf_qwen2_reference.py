"""Independent streamed CPU FP64 for official Qwen2.5-0.5B/1.5B Instruct Q8_0.
No whole-model dequantization or native BloodEngine code. gguf reader + torch.
"""
import argparse,hashlib,json,pathlib,time
import gguf,numpy as np,torch,torch.nn.functional as F
from vulkan_gguf_q8_live import DECODE_PROMPT, prompt
from vulkan_gguf_q4_live import DECODE_IDS as FORCED_IDS

SHA256={"0.5b":"ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e",
        "1.5b":"d7efb072e7724d25048a4fda0a3e10b04bdef5d06b1403a1c93bd9f1240a63c8"}

def forward(ids, tensors, cfg, output_positions):
    H,L,QH,KH,D,eps,theta=cfg
    N=len(ids)
    def weight(name,rows=None):
        t=tensors[name]; data=t.data if rows is None else t.data[rows]
        return torch.from_numpy(np.array(gguf.dequantize(data,t.tensor_type),dtype=np.float64,copy=True))
    def linear(x,name):
        t=tensors[name+".weight"]; n=int(t.shape[1]);ys=[]
        bias=weight(name+".bias") if name+".bias" in tensors else None
        for i in range(0,n,768):
            w=weight(name+".weight",slice(i,min(n,i+768)))
            ys.append(F.linear(x,w,bias[i:i+768] if bias is not None else None))
        return torch.cat(ys,dim=-1)
    def norm(x,name):return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+eps)*weight(name)
    def rotate(x):
        h=x.shape[-1]//2
        return torch.cat((-x[...,h:],x[...,:h]),dim=-1)
    pos=torch.arange(N,dtype=torch.double)
    freq=1.0/(theta**(torch.arange(0,D,2,dtype=torch.double)/D))
    ang=pos[:,None]*freq[None,:]
    c=torch.cat((ang.cos(),ang.cos()),-1)[None,:,:]
    s=torch.cat((ang.sin(),ang.sin()),-1)[None,:,:]
    causal=torch.ones((N,N),dtype=torch.bool).triu(1)
    x=weight("token_embd.weight",np.array(ids))
    assert tuple(x.shape)==(N,H)
    for i in range(L):
        p=f"blk.{i}."
        a=norm(x,p+"attn_norm.weight")
        q=linear(a,p+"attn_q").reshape(N,QH,D).transpose(0,1)
        k=linear(a,p+"attn_k").reshape(N,KH,D).transpose(0,1)
        v=linear(a,p+"attn_v").reshape(N,KH,D).transpose(0,1)
        q=q*c+rotate(q)*s
        k=k*c+rotate(k)*s
        k=k.repeat_interleave(QH//KH,dim=0)
        v=v.repeat_interleave(QH//KH,dim=0)
        attn=((q@k.transpose(-1,-2))/(D**0.5)).masked_fill(causal,float("-inf")).softmax(-1)
        out=(attn@v).transpose(0,1).reshape(N,QH*D)
        x=x+linear(out,p+"attn_output")
        a=norm(x,p+"ffn_norm.weight")
        x=x+linear(F.silu(linear(a,p+"ffn_gate"))*linear(a,p+"ffn_up"),p+"ffn_down")
    head="output" if "output.weight" in tensors else "token_embd"
    return linear(norm(x[output_positions],"output_norm.weight"),head)

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--model",type=pathlib.Path,required=True)
    a.add_argument("--output",type=pathlib.Path,required=True)
    a.add_argument("--variant",choices=list(SHA256),default="0.5b")
    c=a.parse_args()
    with c.model.open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==SHA256[c.variant]
    torch.set_grad_enabled(False);torch.set_num_threads(4);torch.set_num_interop_threads(1)
    r=gguf.GGUFReader(str(c.model))
    t={x.name:x for x in r.tensors}
    def meta(k):return r.fields["qwen2."+k].parts[-1][0].item()
    H=meta("embedding_length");QH=meta("attention.head_count");D=H//QH
    cfg=(H,meta("block_count"),QH,meta("attention.head_count_kv"),D,meta("attention.layer_norm_rms_epsilon"),meta("rope.freq_base"))
    first=forward(prompt(1),t,cfg,[0])
    natural=forward(DECODE_PROMPT+FORCED_IDS,t,cfg,[24,40])
    logits=torch.cat((first,natural),dim=0)
    rows=[]
    for prefix,lp in zip((1,25,41),logits.log_softmax(dim=-1)):
        vals,ks=lp.topk(8);row={"prefix":prefix,"winner":int(ks[0]),"top":[{"id":int(k),"logprob":float(v)} for v,k in zip(vals,ks)]}
        rows.append(row);print(row,flush=True)
    c.output.mkdir(parents=True,exist_ok=False)
    np.save(c.output/"reference-logits.npy",logits.numpy())
    (c.output/"reference.json").write_text(json.dumps({"first":prompt(1),"forced":DECODE_PROMPT+FORCED_IDS,"results":rows},indent=2))
if __name__=="__main__":main()

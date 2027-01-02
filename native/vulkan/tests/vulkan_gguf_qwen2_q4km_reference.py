"""Pinned official Qwen2.5 Q4_K_M independent CPU FP64 reference (no native ABI).
Each file can be checked without downloading or writing model weights.
"""
import argparse,hashlib,json,pathlib
import gguf,numpy as np,torch
from vulkan_gguf_qwen2_reference import forward
from vulkan_gguf_q8_live import DECODE_PROMPT,prompt
from vulkan_gguf_q4_live import DECODE_IDS as FORCED_IDS

SHA256 = {
    "0.5b":"74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db",
    "1.5b":"6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e",
    "coder-7b":"509287f78cb4d4cf6b3843734733b914b2c158e43e22a7f4bf5e963800894d3c",
}

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--model",type=pathlib.Path,required=True)
    a.add_argument("--output",type=pathlib.Path,required=True)
    a.add_argument("--variant",choices=list(SHA256),required=True)
    c=a.parse_args()
    with c.model.open("rb") as f: assert hashlib.file_digest(f,"sha256").hexdigest()==SHA256[c.variant]
    torch.set_grad_enabled(False);torch.set_num_threads(4);torch.set_num_interop_threads(1)
    r=gguf.GGUFReader(str(c.model))
    t={x.name:x for x in r.tensors}
    def meta(k):return r.fields["qwen2."+k].parts[-1][0].item()
    H=meta("embedding_length"); QH=meta("attention.head_count"); D=H//QH
    cfg=(H,meta("block_count"),QH,meta("attention.head_count_kv"),D,meta("attention.layer_norm_rms_epsilon"),meta("rope.freq_base"))
    logits=torch.cat((forward(prompt(1),t,cfg,[0]),forward(DECODE_PROMPT+FORCED_IDS,t,cfg,[24,40])),dim=0)
    entries=[]
    for prefix,lp in zip((1,25,41),logits.log_softmax(dim=-1)):
        vals,ids=lp.topk(8)
        row=dict(prefix=prefix,ids=ids.tolist(),logprobs=vals.tolist())
        entries.append(row); print(row,flush=True)
    c.output.mkdir(parents=True,exist_ok=False)
    np.save(c.output/"reference-logits.npy",logits.numpy())
    (c.output/"reference.json").write_text(json.dumps(dict(model_sha=SHA256[c.variant],variant=c.variant,results=entries),indent=2))
if __name__=="__main__":main()

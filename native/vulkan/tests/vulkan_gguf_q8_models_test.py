#!/usr/bin/env python3
"""Synthetic Q8_0 GGUF Qwen2/Qwen3 compatibility vs exact dequantized FP64 reference.

Uses the existing Vulkan model fixtures and shader test driver. No network or
model download. Default CPU Vulkan driver; set BE_VULKAN_CPU_ONLY=0 for real GPU.
python3 vulkan_gguf_q8_models_test.py path/to/libbloodengine_vulkan.so [--qwen2]
"""
import ctypes as C
import os
from pathlib import Path
import struct
import sys
import tempfile

import vulkan_models_test as m
import numpy as np
import torch

# Build a GGUF independently of the C++ loader: original signed int8 blocks
# and little-endian FP16 scales, never the engine's affine conversion.
def string(s):
    raw = s.encode()
    return struct.pack("<Q", len(raw)) + raw


def make_gguf(path, model):
    cfg = model.config
    arch = cfg.model_type
    head_dim = getattr(cfg,"head_dim",cfg.hidden_size//cfg.num_attention_heads)
    meta = {
        "general.architecture": (8, arch),
        "general.file_type": (4, 7),
        "general.alignment": (4, 32),
        arch + ".embedding_length": (4, cfg.hidden_size),
        arch + ".block_count": (4, cfg.num_hidden_layers),
        arch + ".attention.head_count": (4, cfg.num_attention_heads),
        arch + ".attention.head_count_kv": (4, cfg.num_key_value_heads),
        arch + ".attention.key_length": (4, head_dim),
        arch + ".attention.value_length": (4, head_dim),
        arch + ".rope.dimension_count": (4, head_dim),
        arch + ".feed_forward_length": (4, cfg.intermediate_size),
        arch + ".context_length": (4, cfg.max_position_embeddings),
        arch + ".attention.layer_norm_rms_epsilon": (6, cfg.rms_norm_eps),
        arch + ".rope.freq_base": (6, 1000000.0 if arch == "qwen2" else 10000.0),
    }
    front = {"model.embed_tokens.weight": "token_embd.weight",
             "model.norm.weight": "output_norm.weight", "lm_head.weight": "output.weight"}
    layers = {"input_layernorm.weight": "attn_norm.weight",
              "post_attention_layernorm.weight": "ffn_norm.weight",
              "self_attn.q_norm.weight": "attn_q_norm.weight",
              "self_attn.k_norm.weight": "attn_k_norm.weight",
              "self_attn.q_proj.bias": "attn_q.bias", "self_attn.k_proj.bias": "attn_k.bias", "self_attn.v_proj.bias": "attn_v.bias",
              "self_attn.q_proj.weight": "attn_q.weight", "self_attn.k_proj.weight": "attn_k.weight",
              "self_attn.v_proj.weight": "attn_v.weight", "self_attn.o_proj.weight": "attn_output.weight",
              "mlp.gate_proj.weight": "ffn_gate.weight", "mlp.up_proj.weight": "ffn_up.weight",
              "mlp.down_proj.weight": "ffn_down.weight"}
    entries, payload = [], bytearray()
    with torch.no_grad():
        for name, weight in model.state_dict().items():
            if name == "lm_head.weight" and cfg.tie_word_embeddings:
                continue
            if name in front:
                ggname = front[name]
            else:
                parts = name.split(".", 3)
                assert parts[:2] == ["model", "layers"] and parts[3] in layers, name
                ggname = "blk." + parts[2] + "." + layers[parts[3]]
            if weight.ndim == 2:
                groups = weight.reshape(weight.shape[0], -1, 32)
                d = groups.abs().amax(-1) / 127.0
                q = (groups / d[..., None]).round().clamp(-128, 127).to(torch.int8)
                half = d.half()
                # The FP64 reference sees only the actual stored signed codes and scale.
                weight.copy_((q.double() * half.double()[..., None]).reshape(weight.shape))
                scales = half.contiguous().numpy().astype("<f2").view(np.uint8).reshape(-1, 2)
                codes = q.contiguous().numpy().view(np.uint8).reshape(-1, 32)
                data = np.concatenate([scales, codes], 1).tobytes()
                ty = 8
            else:
                f = weight.float()
                weight.copy_(f.double())
                data = f.numpy().astype("<f4").tobytes()
                ty = 0
            payload.extend(bytes((-len(payload)) % 32))
            offset = len(payload)
            payload.extend(data)
            entries.append((ggname, tuple(reversed(weight.shape)), ty, offset))
    header = bytearray(struct.pack("<IIQQ", 0x46554747, 3, len(entries), len(meta)))
    for key, (ty, value) in meta.items():
        header.extend(string(key) + struct.pack("<I", ty))
        header.extend(string(value) if ty == 8 else struct.pack("<f" if ty == 6 else "<I", value))
    for name, shape, ty, offset in entries:
        header.extend(string(name) + struct.pack("<I", len(shape)))
        for v in shape:
            header.extend(struct.pack("<Q", v))
        header.extend(struct.pack("<IQ", ty, offset))
    header.extend(bytes((-len(header)) % 32))
    path.write_bytes(header + payload)


def main():
    if len(sys.argv) not in (2,3) or (len(sys.argv)==3 and sys.argv[2]!="--qwen2"):
        raise SystemExit(__doc__)
    qwen2 = len(sys.argv)==3
    arch = "qwen2" if qwen2 else "qwen3"
    m.lib = C.CDLL(str(Path(sys.argv[1]).resolve()))
    torch.set_num_threads(min(4, torch.get_num_threads()))
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name)
        for tied in (True, False):
            model, vocab = m.build(tmp / ("hf-tied" if tied else "hf-untied"),
                                  dict(model_type=arch, head_dim=32, rope_theta=1000000.0 if qwen2 else 10000.0,
                                       tie_word_embeddings=tied, **(dict(hidden_size=128,num_attention_heads=4) if qwen2 else {})))
            gguf = tmp / (arch+"-tied.gguf" if tied else arch+"-untied.gguf")
            make_gguf(gguf, model)
            worst, words = 0.0, 0
            with m.Engine(gguf, context=8192, prefix_mode=1) as engine:
                for n in (1, 2, 137, 317, 1025, 4097):
                    ids = m.prompt(n, vocab, n)
                    want, rows = m.reference(model, ids, 4)
                    assert engine.generate(ids, len(want)) == want, f"greedy mismatch length {n}"
                    engine.prefill(ids)
                    last = ids[-1]
                    for i, token in enumerate(want):
                        actual = engine.logits(last, vocab)
                        worst = max(worst, float(np.max(np.abs(actual - rows[i]))))
                        assert int(actual.argmax()) == token
                        assert engine.st.ssd_r == engine.st.ssd_w == 0
                        last = token
                    words += len(want)
                    print(f"tied={tied} length={n} words={words} max error={worst:.6g}", flush=True)
            assert worst < 2e-3, f"Q8_0 FP64 mismatch: {worst}"
    print(f"{arch}: 48/48 greedy words and full-vocabulary FP64 checks passed")


if __name__ == "__main__":
    main()

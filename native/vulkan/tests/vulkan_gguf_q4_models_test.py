#!/usr/bin/env python3
"""Synthetic mixed Q4_K/Q6_K, Q5_K/Q6_K, Q5_0/Q6_K or Q6_K-only GGUF dense Qwen3 and Qwen2 Q4_K_M compatibility vs exact dequantized FP64 reference.

Uses the existing Vulkan model fixtures and shader test driver. No network or
model download. Default CPU Vulkan driver; set BE_VULKAN_CPU_ONLY=0 for real GPU.
python3 vulkan_gguf_q4_models_test.py path/to/libbloodengine_vulkan.so [--q6-only] [--q5] [--q50] [--qwen2|--qwen2-aligned]
"""
import argparse
import ctypes as C
import os
from pathlib import Path
import struct
import sys
import tempfile

import vulkan_models_test as m
import numpy as np
import torch

# Independently encode GGML superblocks from known logical scales and codes.
# FP64 reference uses the known logical values, not the C++ repacker.
def string(s):
    raw = s.encode()
    return struct.pack("<Q", len(raw)) + raw


def make_gguf(path, model, *, rope_theta, q5=False, q6_only=False, q50=False):
    cfg = model.config
    arch = cfg.model_type
    meta = {
        "general.architecture": (8, arch),
        "general.file_type": (4, 8 if q50 else 18 if q6_only else 17 if q5 else 15),
        "general.alignment": (4, 32),
        arch + ".embedding_length": (4, cfg.hidden_size),
        arch + ".block_count": (4, cfg.num_hidden_layers),
        arch + ".attention.head_count": (4, cfg.num_attention_heads),
        arch + ".attention.head_count_kv": (4, cfg.num_key_value_heads),
        arch + ".attention.key_length": (4, cfg.head_dim),
        arch + ".attention.value_length": (4, cfg.head_dim),
        arch + ".rope.dimension_count": (4, cfg.head_dim),
        arch + ".feed_forward_length": (4, cfg.intermediate_size),
        arch + ".context_length": (4, cfg.max_position_embeddings),
        arch + ".attention.layer_norm_rms_epsilon": (6, cfg.rms_norm_eps),
        arch + ".rope.freq_base": (6, rope_theta),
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
    rng = np.random.default_rng(375)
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
                fallback = arch == "qwen2" and weight.shape[1] % 256 != 0
                assert fallback or weight.shape[1] % 256 == 0
                blocks = weight.numel() // (32 if fallback else 256)
                # Mixed Q6_K for embedding and V/down; Q4_K for the other matrices.
                use_q6 = not fallback and (q6_only or any(x in name for x in (("embed_tokens", "lm_head") if q50 else ("embed_tokens", "v_proj", "down_proj", "lm_head"))))
                if fallback and any(x in name for x in ("v_proj", "lm_head")):
                    q = rng.integers(-128,128,size=(blocks,32),dtype=np.int16).astype(np.int8)
                    d = rng.uniform(0.0001,0.002,size=blocks).astype("<f2")
                    data = np.concatenate([d.view(np.uint8).reshape(-1,2),q.view(np.uint8)],axis=1).tobytes()
                    values = q.astype(np.float64) * d.astype(np.float64)[:,None]
                    ty = 8
                elif use_q6:
                    q = rng.integers(0, 64, size=(blocks, 256), dtype=np.uint8)
                    sc = rng.integers(-128, 128, size=(blocks, 16), dtype=np.int16).astype(np.int8)
                    d = rng.uniform(0.00003, 0.00007, size=blocks).astype("<f2")
                    ql = np.zeros((blocks, 128), dtype=np.uint8)
                    qh = np.zeros((blocks, 64), dtype=np.uint8)
                    for chunk in range(2):
                        for quadrant in range(4):
                            pos = chunk * 128 + quadrant * 32
                            piece = q[:, pos:pos+32]
                            lo = chunk * 64 + (quadrant % 2) * 32
                            ql[:, lo:lo+32] |= (piece & 15) << (4*(quadrant//2))
                            qh[:, chunk*32:chunk*32+32] |= (piece >> 4) << (2*quadrant)
                    data = np.concatenate([ql, qh, sc.view(np.uint8), d.view(np.uint8).reshape(-1,2)],axis=1).tobytes()
                    values = (q.astype(np.float64).reshape(-1,16,16) - 32) * sc[...,None] * d.astype(np.float64)[:,None,None]
                    ty = 14
                elif q50 or fallback:
                    blocks = weight.numel() // 32
                    q = rng.integers(0,32,size=(blocks,32),dtype=np.uint8)
                    d = rng.uniform(-0.015,0.015,size=blocks).astype("<f2")
                    high = np.packbits(q >> 4, axis=-1, bitorder="little")
                    low = (q[:,:16] & 15) | ((q[:,16:] & 15) << 4)
                    data = np.concatenate([d.view(np.uint8).reshape(-1,2),high,low],axis=1).tobytes()
                    values = (q.astype(np.float64)-16) * d.astype(np.float64)[:,None]
                    ty = 6
                else:
                    q = rng.integers(0, 32 if q5 else 16, size=(blocks, 8, 32), dtype=np.uint8)
                    sc = rng.integers(0, 64, size=(blocks, 8), dtype=np.uint8)
                    mn = rng.integers(0, 64, size=(blocks, 8), dtype=np.uint8)
                    d = rng.uniform(0.0001, 0.0003, size=blocks).astype("<f2")
                    dm = rng.uniform(0.001, 0.002, size=blocks).astype("<f2")
                    packed = np.zeros((blocks,12), dtype=np.uint8)
                    packed[:,:4] = sc[:,:4] | ((sc[:,4:] >> 4) << 6)
                    packed[:,4:8] = mn[:,:4] | ((mn[:,4:] >> 4) << 6)
                    packed[:,8:] = (sc[:,4:] & 15) | ((mn[:,4:] & 15) << 4)
                    qs = ((q[:,::2]&15) | ((q[:,1::2]&15) << 4)).reshape(-1,128)
                    high = np.zeros((blocks,32),dtype=np.uint8)
                    if q5:
                        for g in range(8): high |= (q[:,g] >> 4) << g
                    data = np.concatenate([d.view(np.uint8).reshape(-1,2),dm.view(np.uint8).reshape(-1,2),packed] + ([high] if q5 else []) + [qs],axis=1).tobytes()
                    values = q.astype(np.float64) * sc[...,None] * d.astype(np.float64)[:,None,None] - mn[...,None] * dm.astype(np.float64)[:,None,None]
                    ty = 13 if q5 else 12
                weight.copy_(torch.from_numpy(values.reshape(tuple(weight.shape))))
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


def run_quant(library, quant, qwen2=False, width=256):
    arch = "qwen2" if qwen2 else "qwen3"
    # Transformers versions store this either directly or in rope_parameters.
    # Pass the same explicit fixture constant to both model and GGUF writer.
    rope_theta = 1000000.0 if qwen2 else 10000.0
    q6_only = quant == "Q6_K"
    q5 = quant == "Q5_K_M"
    q50 = quant == "Q5_0"
    m.lib = C.CDLL(str(Path(library).resolve()))
    torch.set_num_threads(min(4, torch.get_num_threads()))
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name)
        for tied in (True, False):
            model, vocab = m.build(tmp / ("hf-tied" if tied else "hf-untied"),
                                  dict(model_type=arch, hidden_size=width, intermediate_size=512, num_hidden_layers=2, num_attention_heads=width//32, num_key_value_heads=2, head_dim=32, rope_theta=rope_theta,
                                       tie_word_embeddings=tied))
            gguf = tmp / (arch + ("-tied.gguf" if tied else "-untied.gguf"))
            make_gguf(gguf, model, rope_theta=rope_theta, q5=q5, q6_only=q6_only, q50=q50)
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
            assert worst < 2e-3, f"{quant} FP64 mismatch: {worst}"
    print(f"{arch} {quant} width={width}: 48/48 greedy words and full-vocabulary FP64 checks passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library")
    parser.add_argument("--q6-only", action="store_true")
    parser.add_argument("--q5", action="store_true")
    parser.add_argument("--q50", action="store_true")
    family = parser.add_mutually_exclusive_group()
    family.add_argument("--qwen2", action="store_true", help="unaligned Qwen2 Q4_K_M with 32-value fallbacks")
    family.add_argument("--qwen2-aligned", action="store_true", help="aligned Qwen2 Q4_K_M")
    args = parser.parse_args()
    if args.qwen2 or args.qwen2_aligned:
        if args.q6_only or args.q5 or args.q50:
            parser.error("Qwen2 supports only Q4_K_M in this test")
        run_quant(args.library, "Q4_K_M", qwen2=True, width=128 if args.qwen2 else 256)
        return
    quants = [name for selected, name in (
        (args.q6_only, "Q6_K"),
        (args.q5, "Q5_K_M"),
        (args.q50, "Q5_0"),
    ) if selected]
    for quant in quants or ["Q4_K_M"]:
        run_quant(args.library, quant)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Qwen4 linear-attention models through the engine's C ABI, checked against Hugging Face transformers in FP64.

Needs torch, transformers and safetensors, and a software Vulkan driver (Mesa lavapipe). It picks CPU
drivers only, so it never touches a graphics card unless BE_VULKAN_CPU_ONLY=0 is set.

    python3 vulkan_qwen4_model_test.py path/to/libbloodengine_vulkan.so [name ...]
"""
import ctypes as C
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import warnings

LVP = Path("/usr/share/vulkan/icd.d/lvp_icd.json")
os.environ.setdefault("BE_VULKAN_CPU_ONLY", "1")
if os.environ["BE_VULKAN_CPU_ONLY"] == "1" and LVP.exists():
    os.environ.setdefault("VK_DRIVER_FILES", str(LVP))

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModelForCausalLM

warnings.filterwarnings("ignore")
OK, VULKAN = 0, 4
BE_ERR_INVALID_ARG = -2
BE_ERR_UNSUPPORTED = -10


class Config(C.Structure):
    _fields_ = [(n, C.c_uint32) for n in (
        "abi_version max_context max_batch kv_mode expert_offload_mode expert_offload_pct prefix_cache_mode ram_cache_mb "
        "ssd_cache_mb engram_mode ple_mode spec_mode draft_k flags r0 r1").split()] + [
        ("model_dir", C.c_char_p)] + [(f"p{i}", C.c_uint64) for i in range(7)]


class Stats(C.Structure):
    _fields_ = [("emitted", C.c_uint32), ("accepted", C.c_uint32), ("prefix_hit", C.c_uint32), ("status", C.c_int32),
                ("us", C.c_double)] + [(n, C.c_uint64) for n in "footprint kv ssd_r ssd_w ctx".split()]


lib = None


class Engine:
    def __init__(self, path, context=0, batch=1, prefix_mode=0):
        cfg = Config(abi_version=2, max_context=context, max_batch=batch, prefix_cache_mode=prefix_mode, model_dir=str(path).encode())
        self.h = C.c_void_p()
        self.rc = lib.be_engine_v2_create_configured(VULKAN, C.byref(cfg), C.byref(self.h))
        self.st = Stats()

    def __enter__(self):
        assert self.rc == OK, f"load failed: {self.rc}"
        return self

    def __exit__(self, *a):
        lib.be_engine_v2_destroy(self.h)

    def slots(self):
        return lib.be_engine_v2_batch_slots(self.h)

    def context_tokens(self):
        return lib.be_engine_v2_context_tokens(self.h)

    def prefill(self, ids, sid=1):
        out = C.c_int32()
        rc = lib.be_engine_v2_prefill_ids(self.h, C.c_uint64(sid), (C.c_int32 * len(ids))(*ids), len(ids), C.byref(out), C.byref(self.st))
        assert rc == OK, rc
        return out.value

    def next(self, tok, sid=1, temp=0.0, top_p=1.0, top_k=0, seed=0):
        out = C.c_int32()
        rc = lib.be_engine_v2_decode_next(self.h, C.c_uint64(sid), tok, C.c_float(temp), C.c_float(top_p), top_k, C.c_uint64(seed), C.byref(out), 1, C.byref(self.st))
        assert rc == OK, rc
        return out.value

    def logits(self, tok, vocab, sid=1):
        buf, n = np.zeros(vocab, np.float32), C.c_uint32()
        rc = lib.be_engine_v2_eval_logits(self.h, C.c_uint64(sid), tok, buf.ctypes.data_as(C.c_void_p), vocab, C.byref(n), C.byref(self.st))
        assert rc == OK and n.value == vocab, rc
        return buf

    def batch(self, sids, toks):
        n, out = len(sids), (C.c_int32 * len(sids))()
        rc = lib.be_engine_v2_decode_batch_v2(self.h, n, (C.c_uint64 * n)(*sids), (C.c_int32 * n)(*toks), out, C.byref(self.st))
        assert rc == OK, rc
        return list(out)

    def reset(self, sid=0):
        assert lib.be_engine_v2_reset_session(self.h, C.c_uint64(sid)) == OK

    def generate(self, ids, n, sid=1):
        out = [self.prefill(ids, sid)]
        while len(out) < n:
            out.append(self.next(out[-1], sid))
        return out


DT = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}
NWORDS = 8
TWO_LAYERS = ["linear_attention", "linear_attention"]

DENSE_BASE = dict(hidden_size=82, num_hidden_layers=2, linear_num_key_heads=2, linear_num_value_heads=4,
                  linear_key_head_dim=16, linear_value_head_dim=12, hc_count=3, hc_lowrank=17,
                  vocab_size=91, intermediate_size=76, max_position_embeddings=1024, layer_types=TWO_LAYERS)
MOE_BASE = dict(hidden_size=82, num_hidden_layers=2, linear_num_key_heads=2, linear_num_value_heads=4,
                linear_key_head_dim=16, linear_value_head_dim=12, hc_count=3, hc_lowrank=17,
                vocab_size=91, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=32,
                shared_expert_intermediate_size=24, max_position_embeddings=1024, layer_types=TWO_LAYERS)
AFFINE_BASE = dict(hidden_size=96, num_hidden_layers=2, linear_num_key_heads=2, linear_num_value_heads=4,
                   linear_key_head_dim=16, linear_value_head_dim=16, hc_count=3, hc_lowrank=32,
                   vocab_size=97, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=32,
                   shared_expert_intermediate_size=32, max_position_embeddings=1024, layer_types=TWO_LAYERS)

HYBRID_DENSE_BASE = dict(hidden_size=64, num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1, head_dim=32,
                         linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=12,
                         hc_count=3, hc_lowrank=17, vocab_size=91, intermediate_size=76, max_position_embeddings=1024,
                         rope_parameters=dict(rope_type="default", rope_theta=10007.0, partial_rotary_factor=0.5),
                         indexer_n_heads=8, indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=16, indexer_compress_ratio=4)
HYBRID_MOE_BASE = dict(hidden_size=82, num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1, head_dim=32,
                       linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=12,
                       hc_count=3, hc_lowrank=17, vocab_size=91, num_experts=4, num_experts_per_tok=2,
                       moe_intermediate_size=32, shared_expert_intermediate_size=24, max_position_embeddings=1024,
                       output_gate_type="sigmoid", norm_topk_prob=True,
                       layer_types=["linear_attention", "linear_attention", "linear_attention", "indexed_attention"],
                       rope_parameters=dict(rope_type="yarn", factor=2.0, original_max_position_embeddings=1024,
                                            rope_theta=10007.0, partial_rotary_factor=0.25),
                       indexer_n_heads=8, indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=16, indexer_compress_ratio=4)
HYBRID_AFFINE_BASE = dict(hidden_size=96, num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1, head_dim=32,
                          linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
                          hc_count=3, hc_lowrank=32, vocab_size=97, num_experts=4, num_experts_per_tok=2,
                          moe_intermediate_size=32, shared_expert_intermediate_size=32, max_position_embeddings=1024,
                          output_gate_type="sigmoid", norm_topk_prob=False,
                          layer_types=["linear_attention", "linear_attention", "linear_attention", "indexed_attention"],
                          rope_parameters=dict(rope_type="llama3", factor=8.0, low_freq_factor=1.0, high_freq_factor=4.0,
                                               original_max_position_embeddings=1024, rope_theta=10007.0, partial_rotary_factor=0.5),
                          indexer_n_heads=8, indexer_kv_heads=1, indexer_head_dim=32, indexer_budget=16, indexer_compress_ratio=4)
HYBRID_BIAS_BASE = dict(hidden_size=64, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=32,
                        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=12,
                        hc_count=3, hc_lowrank=17, vocab_size=91, intermediate_size=76, max_position_embeddings=1024,
                        layer_types=["linear_attention", "full_attention"], attention_bias=True,
                        rope_parameters=dict(rope_type="linear", factor=2.0, rope_theta=10007.0, partial_rotary_factor=0.5),
                        indexer_n_heads=8, indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=16, indexer_compress_ratio=4)
QSA_ONLY_BASE = dict(hidden_size=64, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=32,
                     linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=12,
                     hc_count=3, hc_lowrank=17, vocab_size=91, intermediate_size=76, max_position_embeddings=1024,
                     layer_types=["indexed_attention", "indexed_attention"],
                     rope_parameters=dict(rope_type="default", rope_theta=10007.0, partial_rotary_factor=0.5),
                     indexer_n_heads=8, indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=16, indexer_compress_ratio=4)

PLE_MOE_CONFIG = dict(HYBRID_MOE_BASE, ple_layer_ids=[1], ple_embed_dim=64, ngram_size=3,
                      heads_per_ngram=8, ple_conv_kernel_size=4, ngram_vocab_size_base=64,
                      make_ngram_vocab_size_divisible_by=128, seed=1234, eos_token_id=7)
PLE_AFFINE4_CONFIG = dict(
    hidden_size=64, num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1, head_dim=32,
    linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
    hc_count=3, hc_lowrank=32, vocab_size=97, num_experts=4, num_experts_per_tok=2,
    moe_intermediate_size=32, shared_expert_intermediate_size=32, max_position_embeddings=1024,
    output_gate_type="sigmoid", norm_topk_prob=False,
    layer_types=["linear_attention", "linear_attention", "linear_attention", "indexed_attention"],
    rope_parameters=dict(rope_type="default", rope_theta=10007.0, partial_rotary_factor=0.5),
    indexer_n_heads=8, indexer_kv_heads=1, indexer_head_dim=32, indexer_budget=16, indexer_compress_ratio=4,
    ple_layer_ids=[1, 3], ple_embed_dim=128, ngram_size=3, heads_per_ngram=2, ple_conv_kernel_size=4,
    ngram_vocab_size_base=64, make_ngram_vocab_size_divisible_by=128, seed=1234, eos_token_id=5)

CASES = {
    "dense-sigmoid": dict(cfg=dict(DENSE_BASE, output_gate_type="sigmoid"), dtype="BF16"),
    "dense-silu-default": dict(cfg=dict(DENSE_BASE), dtype="F32", omit_gate=True),
    "dense-tied-f32": dict(cfg=dict(DENSE_BASE, tie_word_embeddings=True, output_gate_type="sigmoid"), dtype="F32"),
    "moe-sigmoid": dict(cfg=dict(MOE_BASE, output_gate_type="sigmoid", norm_topk_prob=True), dtype="BF16"),
    "moe-wrapped-sharded": dict(cfg=dict(MOE_BASE, output_gate_type="sigmoid", norm_topk_prob=True), dtype="BF16",
                                wrap=True, shards=2, separate_experts=True, extra_visual=True),
    "moe-affine4": dict(cfg=dict(AFFINE_BASE, output_gate_type="sigmoid", norm_topk_prob=False),
                        dtype="BF16", bits=4, gs=32),
    "hybrid-dense-qsa": dict(cfg=dict(HYBRID_DENSE_BASE), dtype="BF16", strip_cfg_keys=("layer_types",)),
    "hybrid-moe-qsa": dict(cfg=dict(HYBRID_MOE_BASE), dtype="BF16"),
    "hybrid-moe-qsa-affine4": dict(cfg=dict(HYBRID_AFFINE_BASE), dtype="BF16", bits=4, gs=32),
    "hybrid-qsa-bias-full-alias": dict(cfg=dict(HYBRID_BIAS_BASE), dtype="BF16",
                                       saved_layer_types=["linear_attention", "full_attention"]),
    "qsa-only": dict(cfg=dict(QSA_ONLY_BASE), dtype="BF16"),
}


def pack_bits(q, bits):
    """MLX layout: codes follow each other from the lowest bit of little-endian 32-bit words."""
    b = ((q[..., None] >> np.arange(bits)) & 1).astype(np.uint8).reshape(q.shape[0], -1)
    return torch.from_numpy(np.packbits(b, axis=1, bitorder="little").view(np.uint32).copy())


def quantize(mat, bits, gs, dtype_t):
    K = mat.shape[-1]
    assert K % gs == 0 and (K * bits) % 32 == 0, (mat.shape, bits, gs)
    flat = mat.reshape(-1, K)
    G = K // gs
    groups = flat.reshape(-1, G, gs)
    lo, hi = groups.amin(-1), groups.amax(-1)
    s = ((hi - lo) / (2 ** bits - 1)).to(dtype_t).double()
    b = lo.to(dtype_t).double()
    q = ((groups - b[..., None]) / s[..., None]).round().clamp(0, 2 ** bits - 1).long()
    deq = (q.double() * s[..., None] + b[..., None]).reshape(flat.shape)
    packed = pack_bits(q.reshape(-1, K).numpy(), bits).reshape(*mat.shape[:-1], -1)
    scales = s.reshape(*mat.shape[:-1], G).to(dtype_t).contiguous()
    biases = b.reshape(*mat.shape[:-1], G).to(dtype_t).contiguous()
    return packed.contiguous(), scales, biases, deq.reshape(mat.shape)


def build(path, cfg=None, dtype="BF16", bits=0, gs=32, shards=1, wrap=False, omit_gate=False,
          separate_experts=False, extra_visual=False, in_proj_bias=False,
          strip_cfg_keys=(), saved_layer_types=None, ple_ngram_parts=1):
    """Write a Qwen4 model directory and return the FP64 reference that holds exactly the same weights."""
    kw = dict(cfg)
    model_type = "qwen4_moe_text" if "num_experts" in kw else "qwen4_text"
    config = AutoConfig.for_model(model_type, **kw)
    config._attn_implementation = config._experts_implementation = "eager"
    model = AutoModelForCausalLM.from_config(config).double()
    torch.manual_seed(1234)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n.endswith("linear_attn.A_log"):
                p.copy_(torch.empty_like(p).uniform_(0.02, 1.5).log().to(DT[dtype]).double())
            elif n.endswith("linear_attn.dt_bias"):
                p.copy_((torch.randn_like(p) * 0.3).to(DT[dtype]).double())
            elif n.endswith("hc_norm.weight"):
                p.copy_((torch.randn_like(p) * 0.2).to(DT[dtype]).double())
            elif n.endswith("linear_attn.norm.weight"):
                p.copy_((1.0 + torch.randn_like(p) * 0.2).to(DT[dtype]).double())
            elif p.dim() >= 2:
                p.copy_((torch.randn_like(p) * 0.14).to(DT[dtype]).double())
            else:
                p.copy_((1.0 + torch.randn_like(p) * 0.2).to(DT[dtype]).double())

    out, new_vals = {}, {}
    for n, p in model.state_dict().items():
        if n == "lm_head.weight" and config.tie_word_embeddings:
            continue
        if not p.is_floating_point():
            out[n] = p.contiguous()
            continue
        expert3d = n.endswith("mlp.experts.gate_up_proj") or n.endswith("mlp.experts.down_proj")
        if separate_experts and expert3d:
            prefix = n[: n.rindex("mlp.experts.")]
            if n.endswith("gate_up_proj"):
                half = p.shape[1] // 2
                for e in range(p.shape[0]):
                    out[f"{prefix}mlp.experts.{e}.gate_proj.weight"] = p[e, :half].to(DT[dtype]).contiguous()
                    out[f"{prefix}mlp.experts.{e}.up_proj.weight"] = p[e, half:].to(DT[dtype]).contiguous()
            else:
                for e in range(p.shape[0]):
                    out[f"{prefix}mlp.experts.{e}.down_proj.weight"] = p[e].to(DT[dtype]).contiguous()
            continue
        if bits and (p.dim() == 2 or expert3d):
            packed, scales, biases, deq = quantize(p, bits, gs, DT[dtype])
            if expert3d and n.endswith("down_proj"):
                out[n + ".weight"] = packed
            else:
                out[n] = packed
            base = n[:-len(".weight")] if n.endswith(".weight") else n
            out[base + ".scales"] = scales
            out[base + ".biases"] = biases
            new_vals[n] = deq
        else:
            out[n] = p.to(DT[dtype]).contiguous()
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n in new_vals:
                p.copy_(new_vals[n])
    if in_proj_bias:
        key = "model.layers.0.linear_attn.in_proj_qkv.weight"
        out["model.layers.0.linear_attn.in_proj_qkv.bias"] = torch.zeros(out[key].shape[0], dtype=torch.float32)

    text_cfg = config.to_dict()
    text_cfg["model_type"] = model_type
    for key in strip_cfg_keys:
        text_cfg.pop(key, None)
    if saved_layer_types is not None:
        text_cfg["layer_types"] = list(saved_layer_types)
    if omit_gate:
        text_cfg.pop("output_gate_type", None)
    if bits:
        text_cfg["quantization"] = dict(bits=bits, group_size=gs)
    if wrap:
        saved_cfg = dict(model_type="qwen4_moe", text_config=text_cfg, tie_word_embeddings=False)
        out = {("model.language_model." + n[len("model."):] if n.startswith("model.") else n): t for n, t in out.items()}
        if extra_visual:
            out["model.visual.merger.weight"] = torch.ones(4, dtype=torch.float32)
    else:
        saved_cfg = text_cfg
    if ple_ngram_parts > 1:
        suffix = "ple.ple_embedding.ngram_embedding"
        for k in [key for key in out if key.endswith(suffix + ".weight") or key.endswith(suffix)]:
            base = k[:-len(".weight")] if k.endswith(".weight") else k
            w = out.pop(k)
            scales = out.pop(base + ".scales", None)
            biases = out.pop(base + ".biases", None)
            rows = w.shape[0]
            step = (rows + ple_ngram_parts - 1) // ple_ngram_parts
            idx, start = 0, 0
            while start < rows:
                end = min(start + step, rows)
                out[f"{base}_{idx}.weight"] = w[start:end].contiguous()
                if scales is not None:
                    out[f"{base}_{idx}.scales"] = scales[start:end].contiguous()
                    out[f"{base}_{idx}.biases"] = biases[start:end].contiguous()
                idx += 1
                start = end

    path.mkdir(parents=True)
    (path / "config.json").write_text(json.dumps(saved_cfg))
    names = list(out)
    if shards == 1:
        save_file(out, str(path / "model.safetensors"))
    else:
        index = {}
        for i in range(shards):
            f = f"model-{i + 1:05d}-of-{shards:05d}.safetensors"
            part = {n: out[n] for n in names[i::shards]}
            save_file(part, str(path / f))
            index.update({n: f for n in part})
        (path / "model.safetensors.index.json").write_text(json.dumps(dict(metadata={}, weight_map=index)))
    return model.eval(), config.vocab_size


def prompt(n, vocab, seed):
    return np.random.default_rng(seed).integers(0, vocab, n).tolist()


def reference(model, ids, n):
    """Greedy words and the logits behind each of them, recomputing the full sequence without a cache."""
    toks, rows = [], []
    cur = list(ids)
    with torch.no_grad():
        for _ in range(n):
            r = model(input_ids=torch.tensor([cur]), use_cache=False)
            row = r.logits[0, -1].double().numpy()
            rows.append(row)
            t = int(np.argmax(row))
            toks.append(t)
            cur.append(t)
    return toks, np.array(rows)


def check_case(tmp, name):
    model, V = build(tmp / name, **CASES[name])
    limit, worst, words = 2e-3, 0.0, 0
    with Engine(tmp / name, context=1024) as e:
        assert e.slots() == 1, f"{name}: Qwen4 must advertise one slot"
        ctx = e.context_tokens()
        assert 0 < ctx <= 1024, f"{name}: context_tokens returned {ctx}"
        if not os.environ.get("BE_VULKAN_MAX_BUFFER"):
            assert ctx == 1024, f"{name}: context_tokens returned {ctx}, want 1024"
        ran = 0
        for n in (1, 2, 19, 25, 65, 137):
            if n + NWORDS > ctx:
                continue
            ran += 1
            ids = prompt(n, V, n * 17 + 3)
            want, rows = reference(model, ids, NWORDS)
            first = e.prefill(ids)
            assert first == want[0], f"{name} len {n}: prefill returned {first}, want {want[0]}"
            tok = ids[-1]
            for i in range(len(want)):
                got = e.logits(tok, V)
                off = float(np.abs(got - rows[i]).max())
                worst = max(worst, off)
                assert off < limit, f"{name} len {n} step {i}: logits off by {off}"
                tok = want[i]
            assert e.generate(ids, len(want)) == want, f"{name} len {n}: other words after a prompt"
            words += len(want)
        assert ran > 0, f"{name}: context {ctx} is too small for any prompt"
    assert worst < limit, f"{name}: logits off by {worst}, limit {limit}"
    print(f"ok   {name:22s} {words} words the same, logits within {worst:.1e}", flush=True)


def ensure_case(tmp, name):
    d = tmp / name
    if not (d / "config.json").exists():
        build(d, **CASES[name])
    for cand in (d / "model.safetensors", d / "model-00001-of-00002.safetensors"):
        if cand.exists():
            break
    cfg = json.loads((d / "config.json").read_text())
    return (cfg.get("text_config") or cfg)["vocab_size"]


def check_batch(tmp):
    name = "dense-sigmoid"
    V = ensure_case(tmp, name)
    d = tmp / name
    p = prompt(9, V, 12345)
    with Engine(d, context=128, batch=4) as e:
        assert e.slots() == 1, f"be_engine_v2_batch_slots returned {e.slots()}, want 1"
        first = e.prefill(p)
        s1 = e.next(first)
        s2 = e.next(s1)
    with Engine(d, context=128, batch=4) as e:
        assert e.slots() == 1
        first2 = e.prefill(p)
        assert first2 == first
        got = e.batch([1], [first2])
        assert got == [s1], f"batch=1 returned {got}, decode_next returned {[s1]}"
        ids2 = (C.c_uint64 * 2)(1, 2)
        toks2 = (C.c_int32 * 2)(first2, first2)
        out2 = (C.c_int32 * 2)()
        rc = lib.be_engine_v2_decode_batch_v2(e.h, 2, ids2, toks2, out2, C.byref(e.st))
        assert rc == BE_ERR_UNSUPPORTED, f"batch=2 returned {rc}, want {BE_ERR_UNSUPPORTED}"
        assert e.next(got[0]) == s2, "a refused batch=2 changed the session state"
    print("ok   single-slot batch=1 matches decode_next, batch=2 refused with BE_ERR_UNSUPPORTED", flush=True)


def check_reset(tmp):
    name = "moe-sigmoid"
    V = ensure_case(tmp, name)
    d = tmp / name
    p1 = prompt(11, V, 222)
    p2 = prompt(7, V, 333)

    with Engine(d, context=128) as ref:
        fresh_single = ref.logits(p2[0], V, sid=1)
    with Engine(d, context=128) as fresh:
        b_words = fresh.generate(p2, 5)

    with Engine(d, context=128) as e:
        # Cached eval_logits right after prefill must return the prefill row without rewinding state.
        first = e.prefill(p1)
        cached = e.logits(p1[-1], V)
        assert int(np.argmax(cached)) == first, "cached prefill logits disagree with the returned first token"
        toks = [first]
        while len(toks) < 5:
            toks.append(e.next(toks[-1]))
        # The cached read must not have shifted the sequence: the list equals a fresh generate.
        with Engine(d, context=128) as plain:
            assert plain.generate(p1, 5) == toks, "cached eval_logits changed the decode chain"

        # reset_session(0) zeroes the recurrent state and closes sessions.
        e.reset(0)
        rc = lib.be_engine_v2_decode_next(e.h, C.c_uint64(1), first, C.c_float(0), C.c_float(1), 0, C.c_uint64(0),
                                          C.byref(C.c_int32()), 1, None)
        assert rc == BE_ERR_INVALID_ARG, f"decode after reset_session returned {rc}"
        after0 = e.logits(p2[0], V)
        assert np.array_equal(after0, fresh_single), "reset_session(0) left recurrent state behind"
        assert e.generate(p2, 5) == b_words, "after reset_session(0) the model gave other words"

        # reset_session(sid) also zeroes the state for a later session.
        e.prefill(p1)
        e.reset(1)
        after1 = e.logits(p2[0], V)
        assert np.array_equal(after1, fresh_single), "reset_session(sid) left recurrent state behind"

    # A different prefill chunk size must give the same numbers.
    os.environ["BE_PREFILL_CHUNK"] = "7"
    try:
        with Engine(d, context=128) as e:
            assert e.prefill(p1) == toks[0]
            chunked = e.logits(p1[-1], V)
            assert np.array_equal(chunked, cached), "chunked prefill changed the logits"
            assert e.generate(p1, 5) == toks, "chunked prefill changed the words"
    finally:
        os.environ.pop("BE_PREFILL_CHUNK", None)
    print("ok   cached prefill logits without rewind, session reset zeroes state, chunked prefill matches", flush=True)


def check_new_session_state(tmp):
    name = "dense-sigmoid"
    V = ensure_case(tmp, name)
    d = tmp / name
    p = prompt(13, V, 777)
    tok = prompt(1, V, 999)[0]
    with Engine(d, context=128) as e:
        e.prefill(p)
        e.next(tok)
        got = e.logits(tok, V, sid=2)
    with Engine(d, context=128) as fresh:
        want = fresh.logits(tok, V, sid=1)
    diff = float(np.abs(got - want).max())
    assert diff == 0.0, f"a new session id reused the previous session's recurrent state (maxdiff {diff})"
    print("ok   eval_logits on a new session id matches a fresh engine (state reset on create)", flush=True)


def check_reset_unknown_session(tmp):
    name = "dense-sigmoid"
    V = ensure_case(tmp, name)
    d = tmp / name
    p = prompt(13, V, 888)
    with Engine(d, context=128) as base:
        first = base.prefill(p)
        want = [first]
        for _ in range(5):
            want.append(base.next(want[-1]))
    with Engine(d, context=128) as e:
        seq = [e.prefill(p)]
        for i in range(5):
            if i == 2:
                e.reset(9999)
            seq.append(e.next(seq[-1]))
        assert seq == want, f"reset_session(9999) changed the active session's decode output: {seq} vs {want}"
    print("ok   reset_session(unknown id) leaves the active session's decode output intact", flush=True)


def check_bias(tmp):
    name = "dense-sigmoid"
    V = ensure_case(tmp, name)
    bias_dir = tmp / "dense-bias"
    if not (bias_dir / "config.json").exists():
        _, vb = build(bias_dir, **CASES[name], in_proj_bias=True)
        assert vb == V
    p = prompt(17, V, 4242)
    with Engine(tmp / name, context=128) as plain, Engine(bias_dir, context=128) as biased:
        plain_first = plain.prefill(p)
        bias_first = biased.prefill(p)
        assert bias_first == plain_first, f"optional bias changed the first word: {bias_first} vs {plain_first}"
        plain_logits = plain.logits(p[-1], V)
        bias_logits = biased.logits(p[-1], V)
        diff = float(np.abs(bias_logits - plain_logits).max())
        assert diff == 0.0, f"optional in_proj_qkv.bias changed the logits by {diff}"
        plain_seq, bias_seq = [plain_first], [bias_first]
        for _ in range(5):
            plain_seq.append(plain.next(plain_seq[-1]))
            bias_seq.append(biased.next(bias_seq[-1]))
        assert bias_seq == plain_seq, f"optional bias changed the decode output: {bias_seq} vs {plain_seq}"
    print("ok   optional in_proj_qkv.bias loads without pool failure and matches the bias-free output", flush=True)


def check_decode_cross_budget(tmp):
    name = "qsa-decode-budget"
    model, V = build(tmp / name, **CASES["qsa-only"])
    start = prompt(15, V, 5150)

    def ref_row(seq):
        with torch.no_grad():
            return model(input_ids=torch.tensor([seq]), use_cache=False).logits[0, -1].double().numpy()

    seq = list(start)
    row14 = ref_row(seq)
    with Engine(tmp / name, context=128) as e:
        assert e.context_tokens() >= 24, f"decode-budget: context {e.context_tokens()} too small"
        first = e.prefill(seq)
        assert int(np.argmax(row14)) == first, f"decode-budget: prefill token {first} != {int(np.argmax(row14))}"
        cached = e.logits(seq[-1], V)
        worst = float(np.abs(cached - row14).max())
        assert worst < 2e-3, f"decode-budget cached prefill row off by {worst}"
        tok = first
        for step in range(8):
            got = e.logits(tok, V)
            seq.append(tok)
            row = ref_row(seq)
            off = float(np.abs(got - row).max())
            worst = max(worst, off)
            assert off < 2e-3, f"decode-budget step {step} len {len(seq)}: logits off by {off}"
            tok = int(np.argmax(row))
    chain = [first]
    seq2 = list(start)
    for _ in range(8):
        seq2.append(chain[-1])
        chain.append(int(np.argmax(ref_row(seq2))))
    with Engine(tmp / name, context=128) as e:
        assert e.generate(start, 9) == chain, "decode-budget greedy chain differs from transformers FP64"
    print(f"ok   qsa-only decode crosses block completion and dense->sparse at lengths 15..23, logits within {worst:.1e}", flush=True)


def check_hybrid_chunked_reset(tmp):
    name = "hybrid-dense-qsa"
    V = ensure_case(tmp, name)
    d = tmp / name
    p1 = prompt(23, V, 606)
    p2 = prompt(13, V, 707)
    with Engine(d, context=128) as e:
        first = e.prefill(p1)
        baseline = e.logits(p1[-1], V)
        assert int(np.argmax(baseline)) == first
        seq = [first]
        while len(seq) < 9:
            seq.append(e.next(seq[-1]))
        e.reset(0)
        after0 = e.logits(p2[0], V)
    with Engine(d, context=128) as fresh:
        want = fresh.logits(p2[0], V)
        fresh_seq = fresh.generate(p2, 9)
    assert np.array_equal(after0, want), "hybrid reset_session(0) left GDN or QSA state behind"
    with Engine(d, context=128) as e:
        e.prefill(p1)
        e.reset(1)
        after1 = e.logits(p2[0], V)
        assert np.array_equal(after1, want), "hybrid reset_session(sid) left GDN or QSA state behind"
        assert e.generate(p2, 9) == fresh_seq, "hybrid model gave other words after reset"
    old = os.environ.get("BE_PREFILL_CHUNK")
    os.environ["BE_PREFILL_CHUNK"] = "5"
    try:
        with Engine(d, context=128) as e:
            assert e.prefill(p1) == first
            chunked = e.logits(p1[-1], V)
            assert np.array_equal(chunked, baseline), "chunked hybrid prefill changed the logits"
            assert e.generate(p1, 9) == seq, "chunked hybrid prefill changed the words"
    finally:
        if old is None:
            os.environ.pop("BE_PREFILL_CHUNK", None)
        else:
            os.environ["BE_PREFILL_CHUNK"] = old
    print("ok   hybrid GDN+QSA chunked prefill matches and session reset isolates state", flush=True)


def check_default_budget(tmp):
    name = "hybrid-default-budget-2048"
    cfg = dict(hidden_size=48, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=16,
               linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8, linear_value_head_dim=8,
               hc_count=2, hc_lowrank=16, vocab_size=64, intermediate_size=48, max_position_embeddings=2560,
               layer_types=["linear_attention", "indexed_attention"],
               rope_parameters=dict(rope_type="default", rope_theta=10007.0, partial_rotary_factor=0.5),
               indexer_n_heads=16, indexer_kv_heads=1, indexer_head_dim=16,
               indexer_budget=2048, indexer_compress_ratio=4)
    model, V = build(tmp / name, cfg, "BF16")
    ids = prompt(2061, V, 2048)
    with Engine(tmp / name, context=2560) as e:
        ctx_toks = e.context_tokens()
        if ctx_toks < len(ids) + 4:
            assert os.environ.get("BE_VULKAN_MAX_BUFFER"), f"default-budget: context {ctx_toks} too small"
            print(f"ok   default budget 2048 skipped (context clamped to {ctx_toks} by BE_VULKAN_MAX_BUFFER)", flush=True)
            return
        want, rows = reference(model, ids, 4)
        first = e.prefill(ids)
        assert first == want[0], f"default-budget: prefill {first} != {want[0]}"
        tok, worst = ids[-1], 0.0
        for i in range(len(want)):
            got = e.logits(tok, V)
            off = float(np.abs(got - rows[i]).max())
            worst = max(worst, off)
            assert off < 2e-3, f"default-budget step {i}: logits off by {off}"
            tok = want[i]
        assert e.generate(ids, 4) == want, f"default-budget: generate mismatch"
    print(f"ok   default budget 2048 (prompt {len(ids)} + 4 words) matches FP64, logits within {worst:.1e}", flush=True)


def ple_prompt(n, vocab, eos, seed):
    ids = prompt(n, vocab, seed)
    if n >= 1:
        ids[0] = eos
    if n >= 4:
        ids[n // 3] = eos
        ids[n // 3 + 1] = eos
    if n >= 7:
        ids[n // 2] = eos
    if n >= 5:
        ids[-2] = eos
    return ids


def check_ple_case(tmp, name, cfg, dtype, lengths, limit, bits=0, gs=32, ple_ngram_parts=1):
    extra = dict(bits=bits, gs=gs) if bits else {}
    model, V = build(tmp / name, cfg, dtype, ple_ngram_parts=ple_ngram_parts, **extra)
    eos = cfg["eos_token_id"]
    worst, words, ran = 0.0, 0, 0
    with Engine(tmp / name, context=1024) as e:
        assert e.slots() == 1, f"{name}: Qwen4 must advertise one slot"
        ctx = e.context_tokens()
        assert 0 < ctx <= 1024, f"{name}: context_tokens returned {ctx}"
        if not os.environ.get("BE_VULKAN_MAX_BUFFER"):
            assert ctx == 1024, f"{name}: context_tokens returned {ctx}, want 1024"
        for n in lengths:
            if n + NWORDS > ctx:
                continue
            ran += 1
            ids = ple_prompt(n, V, eos, n * 17 + 3)
            want, rows = reference(model, ids, NWORDS)
            first = e.prefill(ids)
            assert first == want[0], f"{name} len {n}: prefill returned {first}, want {want[0]}"
            tok = ids[-1]
            for i in range(len(want)):
                got = e.logits(tok, V)
                off = float(np.abs(got - rows[i]).max())
                worst = max(worst, off)
                assert off < limit, f"{name} len {n} step {i}: logits off by {off}"
                tok = want[i]
            assert e.generate(ids, len(want)) == want, f"{name} len {n}: other words after a prompt"
            words += len(want)
        assert ran > 0, f"{name}: no prompt fit in context {ctx}"
    assert worst < limit, f"{name}: logits off by {worst}, limit {limit}"
    print(f"ok   {name:22s} {words} words the same, logits within {worst:.1e}", flush=True)


def check_ple_default(tmp):
    check_ple_case(tmp, "hybrid-moe-ple-default", PLE_MOE_CONFIG, "BF16", (1, 2, 19, 25, 41), 2e-3)


def check_ple_eos_boundary(tmp):
    name = "hybrid-moe-ple-eos-boundary"
    model, V = build(tmp / name, PLE_MOE_CONFIG, "F32", ple_ngram_parts=2)
    eos = PLE_MOE_CONFIG["eos_token_id"]
    ids = prompt(17, V, 909)
    ids[0] = eos
    ids[8] = eos
    ids[9] = eos
    ids[16] = eos
    want_toks, rows = [], []
    cur = list(ids)
    with torch.no_grad():
        for _ in range(9):
            row = model(input_ids=torch.tensor([cur]), use_cache=False).logits[0, -1].double().numpy()
            rows.append(row)
            t = int(np.argmax(row))
            want_toks.append(t)
            cur.append(t)
    with Engine(tmp / name, context=128) as e:
        first = e.prefill(ids)
        assert first == want_toks[0], f"eos-boundary: prefill returned {first}, want {want_toks[0]}"
        worst = float(np.abs(e.logits(ids[-1], V) - rows[0]).max())
        assert worst < 1e-4, f"eos-boundary prefill logits off by {worst}"
        tok = first
        for step in range(1, 9):
            got = e.logits(tok, V)
            off = float(np.abs(got - rows[step]).max())
            worst = max(worst, off)
            assert off < 1e-4, f"eos-boundary step {step}: logits off by {off}"
            tok = want_toks[step]
        assert e.generate(ids, 9) == want_toks, "eos-boundary decode chain differs from transformers FP64"
    print(f"ok   {name:22s} eos at 0/mid/consecutive/last, logits within {worst:.1e}", flush=True)


def check_ple_affine4_multi(tmp):
    check_ple_case(tmp, "hybrid-moe-ple-affine4-multi", PLE_AFFINE4_CONFIG, "BF16", (1, 2, 19, 25), 2e-3,
                    bits=4, gs=32)


def check_ple_chunked_reset(tmp):
    name = "hybrid-moe-ple-chunked-reset"
    cfg = dict(PLE_MOE_CONFIG, seed=4321)
    _, V = build(tmp / name, cfg, "BF16")
    eos = cfg["eos_token_id"]
    d = tmp / name
    p1 = ple_prompt(23, V, eos, 606)
    p2 = ple_prompt(13, V, eos, 707)

    old = os.environ.get("BE_PREFILL_CHUNK")
    results = {}
    try:
        for label, chunk in (("default", None), ("chunk5", 5), ("chunk1", 1)):
            if chunk is None:
                os.environ.pop("BE_PREFILL_CHUNK", None)
            else:
                os.environ["BE_PREFILL_CHUNK"] = str(chunk)
            with Engine(d, context=128) as e:
                first = e.prefill(p1)
                logits = e.logits(p1[-1], V)
                seq = [first]
                while len(seq) < 7:
                    seq.append(e.next(seq[-1]))
            results[label] = (first, logits, seq)
    finally:
        if old is None:
            os.environ.pop("BE_PREFILL_CHUNK", None)
        else:
            os.environ["BE_PREFILL_CHUNK"] = old
    base = results["default"]
    for label in ("chunk5", "chunk1"):
        assert results[label][0] == base[0], f"PLE {label} changed the first token"
        assert np.array_equal(results[label][1], base[1]), f"PLE {label} changed prefill logits"
        assert results[label][2] == base[2], f"PLE {label} changed decode words"

    with Engine(d, context=128) as e:
        first = e.prefill(p1)
        baseline = e.logits(p1[-1], V)
        assert int(np.argmax(baseline)) == first
        seq = [first]
        while len(seq) < 7:
            seq.append(e.next(seq[-1]))
        e.reset(0)
        after0 = e.logits(p2[0], V)
    with Engine(d, context=128) as fresh:
        want = fresh.logits(p2[0], V)
        fresh_seq = fresh.generate(p2, 7)
    assert np.array_equal(after0, want), "PLE reset_session(0) left hist or conv state behind"
    with Engine(d, context=128) as e:
        e.prefill(p1)
        e.reset(1)
        after1 = e.logits(p2[0], V)
        assert np.array_equal(after1, want), "PLE reset_session(sid) left hist or conv state behind"
        assert e.generate(p2, 7) == fresh_seq, "PLE model gave other words after reset"
    print("ok   PLE chunked prefill exact-bit match (default/5/1) and session reset isolates PLE state", flush=True)


def check_refusals(tmp):
    src = tmp / "dense-sigmoid"
    if not (src / "config.json").exists():
        build(src, **CASES["dense-sigmoid"])
    good_cfg = json.loads((src / "config.json").read_text())
    blob = (src / "model.safetensors").read_bytes()
    serial = 0

    def rc_of(cfg_obj=None, data=None, text=None):
        nonlocal serial
        serial += 1
        d = tmp / f"bad-qwen4-{serial}"
        d.mkdir()
        (d / "config.json").write_text(text if text is not None else json.dumps(cfg_obj))
        (d / "model.safetensors").write_bytes(blob if data is None else data)
        r = Engine(d, context=64)
        if r.h:
            lib.be_engine_v2_destroy(r.h)
        return r.rc

    n = int.from_bytes(blob[:8], "little")
    head, data = json.loads(blob[8:8 + n]), blob[8 + n:]
    extra = dict(head, **{"model.layers.0.bogus.weight": dict(dtype="F32", shape=[4], data_offsets=[len(data), len(data) + 16])})
    bad_extra = len(json.dumps(extra).encode()).to_bytes(8, "little") + json.dumps(extra).encode() + data + b"\0" * 16
    qsa_cfg = dict(good_cfg, layer_types=["linear_attention", "indexed_attention"])
    no_lt = dict(good_cfg)
    no_lt.pop("layer_types", None)
    ple_base = dict(good_cfg, ple_layer_ids=[1], ple_embed_dim=64, ngram_size=3, heads_per_ngram=8,
                    ple_conv_kernel_size=4, ngram_vocab_size_base=64,
                    make_ngram_vocab_size_divisible_by=128, seed=1234, eos_token_id=0)
    ple_no_eos = {k: v for k, v in ple_base.items() if k != "eos_token_id"}
    ple_qsa_layer = dict(ple_base, layer_types=["linear_attention", "indexed_attention"], ple_layer_ids=[2])
    bad = dict(
        layer_type=rc_of(dict(good_cfg, layer_types=["linear_attention", "sliding_attention"])),
        interval=rc_of(dict(no_lt, full_attention_interval=0)),
        indexer_n_heads=rc_of(dict(qsa_cfg, indexer_n_heads=65535)),
        indexer_kv_heads=rc_of(dict(qsa_cfg, indexer_kv_heads=2)),
        indexer_budget=rc_of(dict(qsa_cfg, indexer_budget=2047)),
        indexer_budget_small=rc_of(dict(qsa_cfg, indexer_budget=2, indexer_compress_ratio=4)),
        rotary_dim=rc_of(dict(qsa_cfg, head_dim=256, indexer_head_dim=128,
                              rope_parameters=dict(rope_type="default", partial_rotary_factor=1.0))),
        rope_type=rc_of(dict(qsa_cfg, rope_parameters=dict(rope_type="dynamic", partial_rotary_factor=1.0))),
        yarn_theta_one=rc_of(dict(qsa_cfg, rope_parameters=dict(
            rope_type="yarn", rope_theta=1.0, factor=2.0, original_max_position_embeddings=64, partial_rotary_factor=0.5))),
        ple=rc_of(dict(good_cfg, ple_layer_ids=[1])),
        ple_not_array=rc_of(dict(ple_base, ple_layer_ids=1)),
        ple_zero=rc_of(dict(ple_base, ple_layer_ids=[0])),
        ple_high=rc_of(dict(ple_base, ple_layer_ids=[99])),
        ple_qsa_layer=rc_of(ple_qsa_layer),
        ple_no_eos=rc_of(ple_no_eos),
        ple_indivisible=rc_of(dict(ple_base, ple_embed_dim=65)),
        ple_ngram_small=rc_of(dict(ple_base, ngram_size=1)),
        extra=rc_of(good_cfg, data=bad_extra),
    )
    assert all(v == BE_ERR_UNSUPPORTED for v in bad.values()), bad
    print("ok   refusals: bad layer type/interval, indexer config, rotary_dim, rope type, PLE config, unknown extra tensor", flush=True)


def main():
    global lib
    lib = C.CDLL(str(Path(sys.argv[1]).resolve()))
    t0, only = time.time(), sys.argv[2:]
    passed = failed = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        jobs = [(n, (lambda n=n: check_case(tmp, n))) for n in CASES]
        jobs += [("batch", lambda: check_batch(tmp)), ("reset", lambda: check_reset(tmp)),
                 ("new-session", lambda: check_new_session_state(tmp)),
                 ("unknown-reset", lambda: check_reset_unknown_session(tmp)),
                 ("bias", lambda: check_bias(tmp)),
                 ("decode-budget", lambda: check_decode_cross_budget(tmp)),
                 ("hybrid-chunked-reset", lambda: check_hybrid_chunked_reset(tmp)),
                 ("default-budget", lambda: check_default_budget(tmp)),
                 ("hybrid-moe-ple-default", lambda: check_ple_default(tmp)),
                 ("hybrid-moe-ple-eos-boundary", lambda: check_ple_eos_boundary(tmp)),
                 ("hybrid-moe-ple-affine4-multi", lambda: check_ple_affine4_multi(tmp)),
                 ("hybrid-moe-ple-chunked-reset", lambda: check_ple_chunked_reset(tmp)),
                 ("refusals", lambda: check_refusals(tmp))]
        for name, fn in jobs:
            if only and name not in only:
                continue
            try:
                fn()
                passed += 1
            except Exception as exc:
                failed += 1
                print(f"FAIL {name}: {exc}", flush=True)
    print(f"summary: {passed} ok, {failed} FAIL in {time.time() - t0:.0f} s")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

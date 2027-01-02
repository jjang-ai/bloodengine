#!/usr/bin/env python3
"""Small random models through the engine's C ABI, checked against Hugging Face transformers in FP64.

Needs torch, transformers and safetensors, and a software Vulkan driver (Mesa lavapipe). It picks CPU
drivers only, so it never touches a graphics card unless BE_VULKAN_CPU_ONLY=0 is set.

    python3 vulkan_models_test.py path/to/libbloodengine_vulkan.so [name ...]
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
# Cooperative matrices multiply in FP16, so the checks for exact numbers run without them. check_fast_reading tests them.
os.environ.setdefault("BE_VULKAN_COOPMAT", "0")

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.cache_utils import DynamicLayer

torch.manual_seed(7)
warnings.filterwarnings("ignore")
OK, VULKAN = 0, 4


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

    def generate(self, ids, n, sid=1):
        out = [self.prefill(ids, sid)]
        while len(out) < n:
            out.append(self.next(out[-1], sid))
        return out


BASE = dict(hidden_size=96, intermediate_size=160, num_hidden_layers=3, num_attention_heads=6, num_key_value_heads=2,
            vocab_size=331, max_position_embeddings=8192, rms_norm_eps=1e-5, tie_word_embeddings=False)
LLAMA3 = dict(rope_type="llama3", factor=8.0, low_freq_factor=1.0, high_freq_factor=4.0, original_max_position_embeddings=512)
MOE = dict(num_experts=11, num_experts_per_tok=3, moe_intermediate_size=64)
CASES = {
    "llama": (dict(model_type="llama"), dict(dtype="F32")),
    "llama-bf16-sharded": (dict(model_type="llama", num_key_value_heads=6), dict(dtype="BF16", shards=3)),
    "llama31-rope-tied": (dict(model_type="llama", rope_theta=500000.0, rope_scaling=LLAMA3, tie_word_embeddings=True), dict(dtype="F16")),
    "llama-linear-rope-biases": (dict(model_type="llama", rope_scaling=dict(rope_type="linear", factor=4.0), attention_bias=True, mlp_bias=True), dict(dtype="BF16")),
    "llama-yarn": (dict(model_type="llama", rope_scaling=dict(rope_type="yarn", factor=4.0, original_max_position_embeddings=128)), dict(dtype="BF16")),
    "llama-yarn-settings": (dict(model_type="llama", rope_theta=500000.0, rope_scaling=dict(rope_type="yarn", factor=2.0, original_max_position_embeddings=128, beta_fast=8.0, beta_slow=2.0, attention_factor=1.3)), dict(dtype="F32")),
    "llama-yarn-mscale": (dict(model_type="llama", rope_scaling=dict(rope_type="yarn", factor=2.0, original_max_position_embeddings=128, mscale=1.0, mscale_all_dim=0.707, truncate=False)), dict(dtype="F32")),
    "llama-fp16-kv": (dict(model_type="llama"), dict(dtype="BF16", kv_fp16=True)),
    "mistral-window": (dict(model_type="mistral", sliding_window=29, head_dim=20), dict(dtype="BF16")),
    "qwen2": (dict(model_type="qwen2", use_sliding_window=False, sliding_window=16, rope_theta=1000000.0), dict(dtype="BF16")),
    "qwen2-window": (dict(model_type="qwen2", use_sliding_window=True, sliding_window=40, max_window_layers=1), dict(dtype="F32")),
    "qwen3": (dict(model_type="qwen3", head_dim=32, tie_word_embeddings=True), dict(dtype="BF16")),
    "qwen3-affine4": (dict(model_type="qwen3", head_dim=32, tie_word_embeddings=True), dict(dtype="BF16", bits=4)),
    "olmo2": (dict(model_type="olmo2", rope_theta=500000.0), dict(dtype="BF16")),
    "olmo2-affine4": (dict(model_type="olmo2", rope_theta=500000.0, tie_word_embeddings=True), dict(dtype="BF16", bits=4)),
    "qwen2-affine8": (dict(model_type="qwen2"), dict(dtype="F16", bits=8)),
    "llama-affine6-gs32": (dict(model_type="llama"), dict(dtype="F32", bits=6, gs=32)),
    "llama-affine3-sharded": (dict(model_type="llama"), dict(dtype="BF16", bits=3, shards=2)),
    "gemma3": (dict(model_type="gemma3_text", head_dim=20, query_pre_attn_scalar=24, sliding_window=29, sliding_window_pattern=2,
                    rope_scaling=dict(rope_type="linear", factor=8.0), rope_theta=1000000.0), dict(dtype="BF16")),
    "gemma3-pictures-affine4": (dict(model_type="gemma3_text", tie_word_embeddings=True, head_dim=32, sliding_window=40, sliding_window_pattern=2),
                                dict(dtype="BF16", bits=4, wrap="language_model.model.")),
    "gemma3-pictures-new-names": (dict(model_type="gemma3_text", tie_word_embeddings=True, head_dim=32, sliding_window=40, sliding_window_pattern=3),
                                  dict(dtype="BF16", shards=2, wrap="model.language_model.")),
    "qwen3-moe": (dict(model_type="qwen3_moe", head_dim=32, **MOE, norm_topk_prob=True), dict(dtype="BF16")),
    "qwen3-moe-mixed-layers": (dict(model_type="qwen3_moe", head_dim=32, **MOE, mlp_only_layers=[1]), dict(dtype="F32")),
    "qwen3-moe-affine4": (dict(model_type="qwen3_moe", head_dim=32, **MOE, norm_topk_prob=True, decoder_sparse_step=2), dict(dtype="BF16", bits=4)),
    "qwen3-moe-affine4-stacked": (dict(model_type="qwen3_moe", head_dim=32, **MOE, norm_topk_prob=True), dict(dtype="BF16", bits=4, stacked=True)),
    "qwen3-moe-fp8": (dict(model_type="qwen3_moe", head_dim=32, **MOE, norm_topk_prob=True), dict(dtype="BF16", fp8="row")),
    "qwen3-fp8-per-row": (dict(model_type="qwen3", head_dim=32, tie_word_embeddings=True), dict(dtype="BF16", fp8="row")),
    "qwen2-fp8-per-tensor": (dict(model_type="qwen2", use_sliding_window=False, sliding_window=16), dict(dtype="BF16", fp8="tensor")),
    "granite": (dict(model_type="granite", embedding_multiplier=2.5, attention_multiplier=0.3, residual_multiplier=0.7,
                     logits_scaling=3.5, rope_theta=10000000.0), dict(dtype="BF16")),
}
DT = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}


def pack_bits(q, bits):
    """MLX layout: codes follow each other from the lowest bit of little-endian 32-bit words."""
    b = ((q[..., None] >> np.arange(bits)) & 1).astype(np.uint8).reshape(q.shape[0], -1)
    return torch.from_numpy(np.packbits(b, axis=1, bitorder="little").view(np.uint32).copy())


def build(path, overrides, dtype="F32", bits=0, gs=32, shards=1, fp8=None, wrap=None, stacked=False):
    """Write a model directory and return the FP64 reference that holds exactly the same weights."""
    o = {**BASE, **overrides}
    if bits:
        o.update(intermediate_size=192)
    cfg = AutoConfig.for_model(o.pop("model_type"), **o)
    cfg._attn_implementation = cfg._experts_implementation = "eager"
    model = AutoModelForCausalLM.from_config(cfg).double()
    with torch.no_grad():
        for p in model.parameters():  # wide enough that replies vary
            p.copy_((p if p.dim() == 1 else torch.randn_like(p) * 0.14).to(DT[dtype]).double())
        for n, p in model.named_parameters():
            if n.endswith(".bias"):
                p.copy_((torch.randn_like(p) * 0.3).to(DT[dtype]).double())
            elif p.dim() == 1:
                p.copy_((1 + torch.randn_like(p) * 0.2).to(DT[dtype]).double())
    out, tensors = {}, {}
    for n, p in model.state_dict().items():
        if n.endswith("mlp.experts.gate_up_proj"):  # transformers joins what the files keep per expert
            half = p.shape[1] // 2
            for e in range(p.shape[0]):
                tensors[n.replace("gate_up_proj", f"{e}.gate_proj.weight")] = p[e, :half]
                tensors[n.replace("gate_up_proj", f"{e}.up_proj.weight")] = p[e, half:]
        elif n.endswith("mlp.experts.down_proj"):
            for e in range(p.shape[0]):
                tensors[n.replace("down_proj", f"{e}.down_proj.weight")] = p[e]
        else:
            tensors[n] = p
    for n, p in tensors.items():
        if n == "lm_head.weight" and cfg.tie_word_embeddings:
            continue
        if fp8 and p.dim() == 2:
            # One E4M3 value per weight and one scale: for the whole matrix or for each row.
            sc = (p.abs().amax() if fp8 == "tensor" else p.abs().amax(-1, keepdim=True)) / 448.0
            q = (p / sc).to(torch.float8_e4m3fn)
            p.copy_((q.double() * sc.double()))
            base = n[: -len(".weight")]
            out[n] = q.contiguous()
            out[base + ".weight_scale"] = sc.reshape(-1 if fp8 == "row" else 1).to(torch.float32).contiguous()
            if fp8 == "tensor":
                out[base + ".input_scale"] = torch.ones(1, dtype=torch.float32)
        elif bits and p.dim() == 2:
            g = p.reshape(p.shape[0], -1, gs)
            lo, hi = g.min(-1).values, g.max(-1).values
            s = ((hi - lo) / (2 ** bits - 1)).to(DT[dtype])
            b = lo.to(DT[dtype])
            q = ((g - b.double()[..., None]) / s.double()[..., None]).round().clamp(0, 2 ** bits - 1)
            p.copy_((q * s.double()[..., None] + b.double()[..., None]).reshape(p.shape))
            base = n[: -len(".weight")]
            out[n] = pack_bits(q.reshape(p.shape).long().numpy(), bits)
            out[base + ".scales"], out[base + ".biases"] = s.contiguous(), b.contiguous()
        else:
            out[n] = p.to(DT[dtype]).contiguous()
    if stacked:  # MLX: one tensor for all experts
        for n in [n for n in out if ".experts.0." in n]:
            out[n.replace(".experts.0.", ".switch_mlp.")] = torch.stack([out.pop(n.replace(".experts.0.", f".experts.{e}.")) for e in range(cfg.num_experts)])
    path.mkdir(parents=True)
    c = cfg.to_dict()
    if bits:
        c["quantization"] = dict(bits=bits, group_size=gs)
    if fp8:
        c["quantization_config"] = dict(quant_method="fp8", activation_scheme="dynamic")
    if wrap:  # as Google's files: text settings inside, other names, and a picture part the engine leaves alone
        out = {n.replace("model.", wrap, 1): t for n, t in out.items()}
        out["vision_tower.vision_model.post_layernorm.weight"] = torch.ones(8)
        keep = ("hidden_size intermediate_size num_hidden_layers num_attention_heads num_key_value_heads head_dim vocab_size "
                "sliding_window sliding_window_pattern rope_scaling max_position_embeddings query_pre_attn_scalar rms_norm_eps").split()
        c = dict(model_type="gemma3", text_config=dict(model_type="gemma3_text", **{k: {**c, **o}[k] for k in keep if k in {**c, **o}}),
                 **{k: c[k] for k in ("quantization",) if k in c})
    (path / "config.json").write_text(json.dumps(c))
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
    return model.eval(), cfg.vocab_size


def to_fp16(t, toward_zero):
    t = t.float()  # the shader rounds an FP32 value
    n = t.half()
    if toward_zero:
        n = torch.where(n.float().abs() > t.abs(), torch.nextafter(n, torch.zeros_like(n)), n)
    return n.double()


def fp16_references(model, ids, n):
    """References that keep keys and values in FP16. Vulkan leaves the rounding to the driver: nearest or toward zero."""
    plain, out = DynamicLayer.update, []
    for zero in (False, True):
        DynamicLayer.update = lambda self, k, v, *a, _z=zero, **kw: plain(self, to_fp16(k, _z), to_fp16(v, _z), *a, **kw)
        try:
            out.append(reference(model, ids, n))
        finally:
            DynamicLayer.update = plain
    return out


def reference(model, ids, n):
    """Greedy words and the logits behind each of them."""
    rows, toks, past, x = [], [], None, torch.tensor([ids])
    with torch.no_grad():
        for _ in range(n):
            r = model(x, past_key_values=past, use_cache=True)
            past = r.past_key_values
            rows.append(r.logits[0, -1].numpy())
            toks.append(int(rows[-1].argmax()))
            x = torch.tensor([[toks[-1]]])
    return toks, np.array(rows)


def prompt(n, vocab, seed):
    return np.random.default_rng(seed).integers(0, vocab, n).tolist()


def check_case(tmp, name):
    overrides, how = CASES[name]
    how = dict(how)
    kv_fp16 = how.pop("kv_fp16", False)
    model, V = build(tmp / name, overrides, **how)
    worst, words, limit = 0.0, 0, 2e-3
    lengths = [1, 2, 137, 317] + ([1025] if name in ("llama", "llama-fp16-kv", "mistral-window", "qwen3-affine4") else [])
    if kv_fp16:
        os.environ["BE_VULKAN_KV_FP16"] = "1"
    try:
        with Engine(tmp / name, context=2048) as e:
            for n in lengths:
                ids = prompt(n, V, n)
                refs = fp16_references(model, ids, 12) if kv_fp16 else [reference(model, ids, 12)]
                want, rows = refs[0]
                assert all(words_ == want for words_, _ in refs), f"{name}: the two FP16 roundings give other words, pick another seed"
                if kv_fp16:
                    # A value next to a rounding border falls either way, and one such step moves the logits by up to
                    # 6e-3, also on the software driver. So the two roundings' own distance is the limit here, and
                    # be_vulkan_ops_test checks the stored bits and the attention that reads them.
                    limit = max(limit, float(np.abs(rows - refs[1][1]).max()))
                e.prefill(ids)
                tok, off = ids[-1], [0.0] * len(refs)
                for i in range(len(want)):
                    got = e.logits(tok, V)
                    off = [max(o, float(np.abs(got - f[1][i]).max())) for o, f in zip(off, refs)]
                    tok = want[i]
                worst = max(worst, min(off))
                words += len(want)
                assert e.generate(ids, len(want)) == want, f"{name}: other words after a prompt of {n}"
    finally:
        if kv_fp16:
            os.environ.pop("BE_VULKAN_KV_FP16", None)
    assert worst < limit, f"{name}: logits are off by {worst}, the limit is {limit}"
    print(f"ok   {name:26s} {words} words the same, logits within {worst:.1e} (spread {np.ptp(rows[-1]):.0f})", flush=True)


def check_long(tmp):
    model, V = build(tmp / "long", dict(model_type="llama", num_hidden_layers=2, hidden_size=48, num_attention_heads=3, num_key_value_heads=1, intermediate_size=64))
    ids = prompt(4097, V, 3)
    want, _ = reference(model, ids, 6)
    with Engine(tmp / "long") as e:
        assert e.generate(ids, 6) == want
    print("ok   prompt of 4,097 tokens, default context", flush=True)


def check_fast_reading(tmp):
    """Cooperative matrices, where the card uses them: the same words, and many chats in one step don't use them."""
    before, used = os.environ.get("BE_VULKAN_COOPMAT"), False

    def switch(on):  # "default": as a user gets it, unless the test was started with BE_VULKAN_COOPMAT=1
        os.environ.pop("BE_VULKAN_COOPMAT", None)
        if on == "0" or before == "1":
            os.environ["BE_VULKAN_COOPMAT"] = "0" if on == "0" else "1"

    try:
        for name in ("llama", "llama-bf16-sharded", "qwen3-affine4", "qwen2-affine8", "gemma3"):
            model, V = build(tmp / "fast" / name, CASES[name][0], **CASES[name][1])
            for n in (16, 137, 1025):
                ids, got = prompt(n, V, n), {}
                want, rows = reference(model, ids, 8)
                for on in ("0", "default"):
                    switch(on)
                    with Engine(tmp / "fast" / name, context=2048) as e:
                        e.prefill(ids)
                        got[on] = e.logits(ids[-1], V)
                        assert on == "0" or e.generate(ids, len(want)) == want, f"{name}: other words after a prompt of {n}"
                used |= not np.array_equal(got["0"], got["default"])
                off = float(np.abs(got["default"] - rows[0]).max())
                assert off < 0.01 * float(np.ptp(rows[0])), f"{name}: logits are off by {off} after a prompt of {n}"
        prompts, replies = {s: prompt(5 + s, V, s) for s in range(1, 33)}, []
        for on in ("0", "default"):  # prompts under 16 tokens and 32 chats in one step: no cooperative matrices, so the same bits
            switch(on)
            os.environ["BE_PREFILL_CHUNK"] = "8"
            with Engine(tmp / "fast" / name, context=300, batch=32) as e:
                toks = [e.prefill(p, s) for s, p in prompts.items()]
                for _ in range(4):
                    toks = e.batch(list(prompts), toks)
                replies.append([e.logits(t, V, s).tobytes() for s, t in zip(prompts, toks)])
        assert replies[0] == replies[1], "32 chats in one step gave other numbers with cooperative matrices on"
    finally:
        os.environ.pop("BE_PREFILL_CHUNK", None)
        os.environ.pop("BE_VULKAN_COOPMAT", None)
        if before is not None:
            os.environ["BE_VULKAN_COOPMAT"] = before
    print("ok   prompts read with cooperative matrices: the same words" if used else
          "ok   this device doesn't use cooperative matrices, so nothing changes", flush=True)


def check_sessions(tmp):
    """Several chats at once, prompt reuse, staging and no replay: always the same numbers."""
    d = tmp / "sessions"
    _, V = build(d, CASES["qwen3-affine4"][0], **CASES["qwen3-affine4"][1])
    prompts = {sid: prompt(n, V, sid) for sid, n in ((11, 5), (12, 301), (13, 77), (14, 256))}

    def words(**kw):
        with Engine(d, context=1024, **kw) as e:
            return {s: e.generate(p, 10, s) for s, p in prompts.items()}

    alone = words()
    with Engine(d, context=1024, batch=4) as e:
        got = {s: [e.prefill(p, s)] for s, p in prompts.items()}
        for i in range(9):
            order = list(prompts) if i % 2 else list(prompts)[::-1]
            for s, t in zip(order, e.batch(order, [got[s][-1] for s in order])):
                got[s].append(t)
        assert got == alone, "four chats in one step gave other words"
        # A fifth chat takes the place of the one that waited longest, the others go on.
        e.prefill(prompts[11], 99)
        longer = prompts[12] + got[12][:-1] + [3, 4]
        first = e.prefill(longer, 12)
        hit = e.st.prefix_hit
        assert hit == len(longer) - 2
    for asked, places in ((0, 1), (1, 1), (64, 64), (128, 64)):
        with Engine(d, context=300, batch=asked) as e:
            assert lib.be_engine_v2_batch_slots(e.h) == places and lib.be_engine_v2_context_tokens(e.h) == 300
            if asked == 64:  # every one of them keeps its place and its words
                many = {s: prompt(3 + s % 7, V, s) for s in range(1, 65)}
                got = {s: [e.prefill(p, s)] for s, p in many.items()}
                for _ in range(5):
                    for s, t in zip(many, e.batch(list(many), [got[s][-1] for s in many])):
                        got[s].append(t)
        if asked == 1:
            with Engine(d, context=300) as e:
                one = {s: e.generate(prompt(3 + s % 7, V, s), 6, s) for s in range(1, 65)}
        if asked == 64:
            assert got == one, "64 chats in one step gave other words"
    with Engine(d) as e:
        assert lib.be_engine_v2_context_tokens(e.h) == 8192
    print("ok   64 chats in one step, and the engine reports its places and context", flush=True)
    with Engine(d, context=1024, prefix_mode=1) as e:
        assert e.prefill(longer) == first and e.st.prefix_hit == 0
        base = e.logits(longer[-1], V)
    with Engine(d, context=1024) as e:
        e.prefill(longer[:200])
        assert e.prefill(longer) == first and e.st.prefix_hit == 200
        assert (e.logits(longer[-1], V) == base).all(), "reusing a prompt changed the numbers"
        e.prefill(longer)
        assert e.st.prefix_hit == len(longer) - 1
    print(f"ok   four chats in one step, prompt reuse ({hit} tokens kept)", flush=True)
    for env in (dict(BE_VULKAN_REPLAY="0"), dict(BE_PREFILL_CHUNK="1"), dict(BE_PREFILL_CHUNK="100"), dict(BE_VULKAN_FORCE_STAGING="1")):
        os.environ.update(env)
        try:
            assert words() == alone, f"{env} gave other words"
            with Engine(d, context=1024) as e:
                e.prefill(longer)
                assert (e.logits(longer[-1], V) == base).all(), f"{env} changed the numbers"
        finally:
            for k in env:
                del os.environ[k]
    print("ok   no replay, other prompt pieces, staging: the same bits", flush=True)
    os.environ["BE_VULKAN_KV_FP16"] = "1"
    try:
        alone16 = words()
        with Engine(d, context=1024, batch=4) as e:
            got = {s: [e.prefill(p, s)] for s, p in prompts.items()}
            for i in range(9):
                order = list(prompts) if i % 2 else list(prompts)[::-1]
                for s, t in zip(order, e.batch(order, [got[s][-1] for s in order])):
                    got[s].append(t)
            assert got == alone16, "four chats in one step gave other words with FP16 chat memory"
    finally:
        del os.environ["BE_VULKAN_KV_FP16"]
    print("ok   FP16 chat memory: four chats in one step match one chat at a time", flush=True)
    with Engine(d, context=1024) as e:
        p = prompts[13]
        t = e.prefill(p)
        rng = [e.next(t, temp=1.5, top_k=0, seed=s) for s in range(40) if e.prefill(p) == t]
        same = [e.next(t, temp=1.5, top_k=0, seed=s) for s in range(40) if e.prefill(p) == t]
        cold = {e.next(t, temp=1.5, top_p=1e-6, seed=s) for s in range(4) if e.prefill(p) == t}
        two = {e.next(t, temp=5.0, top_k=2, seed=s) for s in range(40) if e.prefill(p) == t}
        e.prefill(p)
        top = np.argsort(-e.logits(t, V), kind="stable")
        assert rng == same and len(set(rng)) > 5 and cold == {int(top[0])} and two == {int(top[0]), int(top[1])}
    print("ok   sampling: same seed same word, top-k and top-p hold", flush=True)


def check_restarts(tmp):
    """Twelve engines one after another stay on the same device. A driver that is unloaded each time may not come back."""
    build(tmp / "restarts", dict(model_type="llama", num_hidden_layers=1))
    log, err = tmp / "restarts.log", os.dup(2)
    with open(log, "w") as f:
        os.dup2(f.fileno(), 2)
        try:
            for _ in range(12):
                with Engine(tmp / "restarts", context=64) as e:
                    e.prefill([1, 2, 3])
        finally:
            os.dup2(err, 2)
            os.close(err)
    names = [line.split(" on ", 1)[1].split(", context")[0] for line in log.read_text().splitlines() if ", context" in line]
    assert len(names) == 12 and len(set(names)) == 1, names
    print(f"ok   12 engines in a row on {names[0]}", flush=True)


def check_split(tmp):
    """Matrices over the device's buffer limit are cut up. Real limits start at 128 MiB, here it is 200 KB."""
    llama = dict(model_type="llama", vocab_size=4001, num_hidden_layers=2)
    experts = dict(model_type="qwen3_moe", num_hidden_layers=2, **{**MOE, "num_experts": 40})
    for name, what, how in (("split-affine8", llama, dict(dtype="BF16", bits=8)), ("split-bf16", llama, dict(dtype="BF16")),
                            ("split-experts", experts, dict(dtype="BF16"))):
        model, V = build(tmp / name, what, **how)
        ids = prompt(150, V, 5)
        want, _ = reference(model, ids, 10)
        with Engine(tmp / name, context=512) as e:
            assert e.generate(ids, 10) == want
            e.prefill(ids)
            base = e.logits(ids[-1], V)
        os.environ.update(BE_VULKAN_MAX_BUFFER="200000", BE_PREFILL_CHUNK="64")
        try:
            with Engine(tmp / name, context=512) as e:
                assert e.generate(ids, 10) == want
                e.prefill(ids)
                assert (e.logits(ids[-1], V) == base).all(), "splitting changed the numbers"
        finally:
            del os.environ["BE_VULKAN_MAX_BUFFER"], os.environ["BE_PREFILL_CHUNK"]
    print("ok   matrices cut into parts: the same bits", flush=True)


def check_refusals(tmp):
    src = tmp / "good"
    build(src, CASES["llama"][0], **CASES["llama"][1])
    good = json.loads((src / "config.json").read_text())
    blob = (src / "model.safetensors").read_bytes()

    def rc(name, cfg=None, data=None, text=None):
        d = tmp / ("bad-" + name)
        d.mkdir()
        (d / "config.json").write_text(text if text is not None else json.dumps({**good, **(cfg or {})}))
        (d / "model.safetensors").write_bytes(blob if data is None else data)
        r = Engine(d, context=64)
        if r.h:
            lib.be_engine_v2_destroy(r.h)
        return r.rc

    n = int.from_bytes(blob[:8], "little")
    head = json.loads(blob[8:8 + n])
    extra = dict(head, **{"model.layers.0.self_attn.q_norm.weight": dict(dtype="F32", shape=[16], data_offsets=[0, 64])})
    far = json.loads(json.dumps(head))
    first = next(k for k in far if k != "__metadata__")
    far[first]["data_offsets"] = [2 ** 63, 2 ** 63 + 64]
    wrap = lambda h: len(json.dumps(h).encode()).to_bytes(8, "little") + json.dumps(h).encode() + blob[8 + n:]
    bad = dict(
        family=rc("family", dict(model_type="gemma3")), rope=rc("rope", dict(rope_parameters=dict(rope_type="longrope", rope_theta=1e4, factor=2.0))),
        act=rc("act", dict(hidden_act="gelu")), heads=rc("heads", dict(num_key_value_heads=4)), layers=rc("layers", dict(num_hidden_layers=2)),
        more_layers=rc("more", dict(num_hidden_layers=4)), vocab=rc("vocab", dict(vocab_size=332)), zero=rc("zero", dict(hidden_size=0)),
        huge=rc("huge", dict(num_hidden_layers=10 ** 30)), cut=rc("cut", data=blob[:-100]), head=rc("head", data=b"\xff" * 64),
        empty=rc("empty", data=b""), extra=rc("extra", data=wrap(extra)), far=rc("far", data=wrap(far)), text=rc("text", text='{"model_type": "llama"'),
        nested=rc("nested", text="[" * 200000), missing=Engine(tmp / "nowhere").rc)
    assert all(v != OK for v in bad.values()), bad
    with Engine(src, context=64) as e:
        out, one = C.c_int32(), (C.c_int32 * 65)(*([1] * 65))
        pre = lambda a, k: lib.be_engine_v2_prefill_ids(e.h, C.c_uint64(1), a, k, C.byref(out), None)
        assert pre(one, 65) == -2 and pre(one, 0) == -2 and pre((C.c_int32 * 1)(331), 1) == -2 and pre((C.c_int32 * 1)(-1), 1) == -2
        assert pre(one, 64) == OK and lib.be_engine_v2_decode_next(e.h, C.c_uint64(1), 1, C.c_float(0), C.c_float(1), 0, C.c_uint64(0), C.byref(out), 1, None) == -2
        assert lib.be_engine_v2_decode_next(e.h, C.c_uint64(5), 1, C.c_float(0), C.c_float(1), 0, C.c_uint64(0), C.byref(out), 1, None) == -2
        assert lib.be_engine_v2_reset_session(e.h, C.c_uint64(0)) == OK and pre(one, 3) == OK
    print(f"ok   {len(bad)} unknown or damaged models refused, full and unknown chats refused", flush=True)


def check_fp8_refusals(tmp):
    """Block FP8 scales and a missing weight scale are refused, not guessed at."""
    src = tmp / "fp8-row"
    build(src, dict(model_type="llama"), dtype="BF16", fp8="row")
    blob = (src / "model.safetensors").read_bytes()
    n = int.from_bytes(blob[:8], "little")
    head, data = json.loads(blob[8:8 + n]), blob[8 + n:]
    key = "model.layers.0.self_attn.q_proj.weight_scale"
    assert head[key]["shape"] == [96]
    for bad in ("block", "missing"):
        h = json.loads(json.dumps(head))
        if bad == "block":
            h[key]["shape"] = [48, 2]          # same 96 values, but a 2-D block layout
        else:
            del h[key]
        d = tmp / ("bad-fp8-" + bad)
        d.mkdir()
        (d / "config.json").write_text((src / "config.json").read_text())
        (d / "model.safetensors").write_bytes(len(json.dumps(h).encode()).to_bytes(8, "little") + json.dumps(h).encode() + data)
        r = Engine(d, context=64)
        if r.h:
            lib.be_engine_v2_destroy(r.h)
        assert r.rc != OK, bad
    print("ok   FP8 block scales and a missing weight scale refused", flush=True)


def main():
    global lib
    lib = C.CDLL(str(Path(sys.argv[1]).resolve()))
    t0, only = time.time(), sys.argv[2:]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        more = dict(restarts=check_restarts, long=check_long, fast_reading=check_fast_reading, split=check_split, sessions=check_sessions, refusals=check_refusals,
                    fp8_refusals=check_fp8_refusals)
        for name in only or [*CASES, *more]:
            if name in CASES:
                check_case(tmp, name)
            else:
                more[name](tmp)
    print(f"all model checks passed in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

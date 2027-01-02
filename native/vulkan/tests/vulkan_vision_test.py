#!/usr/bin/env python3
"""End-to-end Vulkan vision encoder + Gemma 3 multimodal prefill checked against Hugging Face transformers in FP64.

Tests both `be_engine_v2_encode_image` (SigLIP vision tower + Gemma 3 multimodal projector) and
`be_engine_v2_prefill_multimodal` + greedy decode + logits parity (including bidirectional attention
over contiguous image spans, single & multi-image prompts, HF 4.x/5.x tensor layouts, FP16 KV cache,
and quantized affine4 vision layers).

    python3 vulkan_vision_test.py path/to/libbloodengine_vulkan.so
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
from transformers import Gemma3Config, Gemma3ForConditionalGeneration

torch.manual_seed(17)
warnings.filterwarnings("ignore")

OK = 0
ERR_INVALID_ARG = -2
ERR_UNSUPPORTED = -10
VULKAN = 4
BE_CFG_FLAG_VISION_ON = 1 << 4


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
    def __init__(self, path, context=0, batch=1, vision=True):
        flags = BE_CFG_FLAG_VISION_ON if vision else 0
        cfg = Config(abi_version=2, max_context=context, max_batch=batch, flags=flags, model_dir=str(path).encode())
        self.h = C.c_void_p()
        self.rc = lib.be_engine_v2_create_configured(VULKAN, C.byref(cfg), C.byref(self.h))
        self.st = Stats()

    def __enter__(self):
        assert self.rc == OK, f"load failed: {self.rc}"
        return self

    def __exit__(self, *a):
        if self.h:
            lib.be_engine_v2_destroy(self.h)

    def query_vision(self):
        ntok, hdim = C.c_uint32(), C.c_uint32()
        rc = lib.be_engine_v2_encode_image(self.h, None, 0, 0, None, 0, C.byref(ntok), C.byref(hdim), C.byref(self.st))
        return rc, ntok.value, hdim.value

    def encode_image(self, rgb_chw: np.ndarray):
        assert rgb_chw.ndim == 3 and rgb_chw.dtype == np.float32
        rgb_chw = np.ascontiguousarray(rgb_chw)
        _, h, w = rgb_chw.shape
        rc, ntok, hdim = self.query_vision()
        assert rc == OK, rc
        out = np.zeros((ntok, hdim), np.float32)
        rc = lib.be_engine_v2_encode_image(
            self.h, rgb_chw.ctypes.data_as(C.c_void_p), h, w,
            out.ctypes.data_as(C.c_void_p), out.size, C.byref(C.c_uint32()), C.byref(C.c_uint32()), C.byref(self.st),
        )
        assert rc == OK, rc
        return out

    def prefill_multimodal(self, ids, embeds: np.ndarray, image_token_id: int, sid=1):
        out = C.c_int32()
        emb_ptr = np.ascontiguousarray(embeds, np.float32).ctypes.data_as(C.c_void_p) if embeds is not None and len(embeds) > 0 else None
        n_img = len(embeds) if embeds is not None else 0
        rc = lib.be_engine_v2_prefill_multimodal(
            self.h, C.c_uint64(sid), (C.c_int32 * len(ids))(*ids), len(ids),
            emb_ptr, n_img, C.c_int32(image_token_id), C.byref(out), C.byref(self.st),
        )
        assert rc == OK, rc
        return out.value

    def prefill_ids(self, ids, sid=1):
        out = C.c_int32()
        rc = lib.be_engine_v2_prefill_ids(self.h, C.c_uint64(sid), (C.c_int32 * len(ids))(*ids), len(ids), C.byref(out), C.byref(self.st))
        assert rc == OK, rc
        return out.value

    def next(self, tok, sid=1):
        out = C.c_int32()
        rc = lib.be_engine_v2_decode_next(self.h, C.c_uint64(sid), tok, C.c_float(0.0), C.c_float(1.0), 0, C.c_uint64(0), C.byref(out), 1, C.byref(self.st))
        assert rc == OK, rc
        return out.value

    def logits(self, tok, vocab, sid=1):
        buf, n = np.zeros(vocab, np.float32), C.c_uint32()
        rc = lib.be_engine_v2_eval_logits(self.h, C.c_uint64(sid), tok, buf.ctypes.data_as(C.c_void_p), vocab, C.byref(n), C.byref(self.st))
        assert rc == OK and n.value == vocab, rc
        return buf


DT = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}


def pack_bits(q, bits):
    b = ((q[..., None] >> np.arange(bits)) & 1).astype(np.uint8).reshape(q.shape[0], -1)
    return torch.from_numpy(np.packbits(b, axis=1, bitorder="little").view(np.uint32).copy())


def quantize_affine(w, bits, gs, dt):
    x = w.float().view(w.shape[0], -1, gs)
    lo = x.amin(-1, keepdim=True)
    hi = x.amax(-1, keepdim=True)
    sc = ((hi - lo) / ((1 << bits) - 1)).clamp(min=1e-6).to(dt)
    bi = lo.to(dt)
    q = torch.round((x - bi.float()) / sc.float()).clamp(0, (1 << bits) - 1).to(torch.uint8)
    deq = (q.float() * sc.float() + bi.float()).view_as(w)
    return pack_bits(q.numpy(), bits), sc.squeeze(-1), bi.squeeze(-1), deq


def build_gemma3_vlm(root: Path, dtype="BF16", legacy_names=False, image_size=28, patch_size=7,
                     mm_tokens=4, shards=1, quant_vit_bits=0):
    cfg = Gemma3Config(
        text_config=dict(
            hidden_size=96, intermediate_size=160, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, head_dim=32,
            vocab_size=331, max_position_embeddings=512,
            sliding_window=20, sliding_window_pattern=2,
            tie_word_embeddings=True, rms_norm_eps=1e-6,
            query_pre_attn_scalar=32,
        ),
        vision_config=dict(
            hidden_size=64, intermediate_size=128, num_hidden_layers=2,
            num_attention_heads=4, image_size=image_size, patch_size=patch_size,
            num_channels=3, layer_norm_eps=1e-6, hidden_act="gelu_pytorch_tanh",
        ),
        mm_tokens_per_image=mm_tokens,
        image_token_index=255,
        boi_token_index=254,
        eoi_token_index=256,
    )
    m = Gemma3ForConditionalGeneration(cfg).eval()
    # Small random init (matching transformers defaults scale, well-conditioned logits)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if p.ndim >= 2:
                p.normal_(0.0, 0.08)
            elif "norm" in name and "bias" not in name:
                p.normal_(0.0, 0.1)
            else:
                p.normal_(0.0, 0.05)

    dt = DT[dtype]
    saved = {}
    ref_sd = {}
    for k, v in m.state_dict().items():
        is_vit_linear = (
            "vision_tower.encoder.layers." in k
            and k.endswith(".weight")
            and v.ndim == 2
            and v.shape[1] % 32 == 0
        )
        out_k = k
        if legacy_names:
            if out_k.startswith("model.language_model."):
                out_k = "language_model.model." + out_k[len("model.language_model."):]
            elif out_k == "lm_head.weight":
                out_k = "language_model.lm_head.weight"
            elif out_k.startswith("model.vision_tower."):
                out_k = "vision_tower.vision_model." + out_k[len("model.vision_tower."):]
            elif out_k.startswith("model.multi_modal_projector."):
                out_k = "multi_modal_projector." + out_k[len("model.multi_modal_projector."):]

        if quant_vit_bits and is_vit_linear:
            qw, sc, bi, deq = quantize_affine(v, quant_vit_bits, 32, dt)
            base = out_k[:-len(".weight")]
            saved[base + ".weight"] = qw
            saved[base + ".scales"] = sc
            saved[base + ".biases"] = bi
            ref_sd[k] = deq.double()
        else:
            t = v.to(dt).clone().contiguous()
            if k != "lm_head.weight":
                saved[out_k] = t
            ref_sd[k] = t.double()

    m.double()
    m.load_state_dict(ref_sd, strict=True)
    m.eval()

    root.mkdir(parents=True, exist_ok=True)
    cfg.save_pretrained(root)
    if shards == 1:
        save_file(saved, str(root / "model.safetensors"))
    else:
        keys = list(saved.keys())
        wmap = {}
        for s in range(shards):
            part = {k: saved[k] for k in keys[s::shards]}
            fname = f"model-{s + 1:05d}-of-{shards:05d}.safetensors"
            save_file(part, str(root / fname))
            for k in part:
                wmap[k] = fname
        (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}))
    return m, cfg


def run_case(name, tmp: Path, dtype="BF16", legacy_names=False, image_size=28, patch_size=7,
             mm_tokens=4, shards=1, quant_vit_bits=0, num_images=1, kv_fp16=False, prefill_chunk=None):
    prev_kv = os.environ.get("BE_VULKAN_KV_FP16")
    prev_chunk = os.environ.get("BE_PREFILL_CHUNK")
    if kv_fp16:
        os.environ["BE_VULKAN_KV_FP16"] = "1"
    else:
        os.environ.pop("BE_VULKAN_KV_FP16", None)
    if prefill_chunk is not None:
        os.environ["BE_PREFILL_CHUNK"] = str(prefill_chunk)
    else:
        os.environ.pop("BE_PREFILL_CHUNK", None)

    try:
        mdir = tmp / name
        m, cfg = build_gemma3_vlm(
            mdir, dtype=dtype, legacy_names=legacy_names,
            image_size=image_size, patch_size=patch_size,
            mm_tokens=mm_tokens, shards=shards, quant_vit_bits=quant_vit_bits,
        )
        imgs = [torch.randn(3, image_size, image_size, dtype=torch.float32) for _ in range(num_images)]

        # Reference image embeddings in FP64
        with torch.no_grad():
            ref_embeds = [
                m.model.get_image_features(im.unsqueeze(0).double()).pooler_output.squeeze(0).numpy()
                for im in imgs
            ]

        # Build multimodal prompt: [text] [boi] [image_token * mm_tokens] [eoi] [text] ...
        img_tok = cfg.image_token_id
        boi = cfg.boi_token_index
        eoi = cfg.eoi_token_index
        prompt = [2, 11, 23]
        for idx in range(num_images):
            prompt += [boi] + [img_tok] * mm_tokens + [eoi, 31 + idx, 47 + idx]
        token_type_ids = [1 if t == img_tok else 0 for t in prompt]

        # Reference multimodal forward + 6 greedy decode steps in FP64
        with torch.no_grad():
            pv = torch.stack(imgs, dim=0).double()
            inp = torch.tensor([prompt], dtype=torch.long)
            tti = torch.tensor([token_type_ids], dtype=torch.long)
            out = m(input_ids=inp, pixel_values=pv, token_type_ids=tti, use_cache=True)
            ref_logits0 = out.logits[0, -1].numpy()
            ref_tokens = [int(np.argmax(ref_logits0))]
            cache = out.past_key_values
            cur = ref_tokens[0]
            for _ in range(5):
                step_out = m(
                    input_ids=torch.tensor([[cur]], dtype=torch.long),
                    past_key_values=cache,
                    use_cache=True,
                )
                cur = int(torch.argmax(step_out.logits[0, -1]).item())
                ref_tokens.append(cur)
                cache = step_out.past_key_values

        with Engine(mdir, context=256, batch=1, vision=True) as eng:
            vk_embeds = [eng.encode_image(im.numpy()) for im in imgs]
            vis_err = max(float(np.max(np.abs(v.astype(np.float64) - r))) for v, r in zip(vk_embeds, ref_embeds))
            assert vis_err < 2e-4, f"{name}: vision embed max error {vis_err:.2e} too large"

            all_emb = np.concatenate(vk_embeds, axis=0)
            first = eng.prefill_multimodal(prompt, all_emb, img_tok, sid=1)
            vk_logits0 = eng.logits(prompt[-1], cfg.text_config.vocab_size, sid=1)
            logit_err = float(np.max(np.abs(vk_logits0.astype(np.float64) - ref_logits0)))
            tol = 5e-3 if kv_fp16 else 2e-4
            assert logit_err < tol, f"{name}: multimodal logits max error {logit_err:.2e} >= {tol:.2e}"

            vk_tokens = [first]
            for _ in range(5):
                vk_tokens.append(eng.next(vk_tokens[-1], sid=1))
            assert vk_tokens == ref_tokens, f"{name}: tokens {vk_tokens} != {ref_tokens}"

            # Verify prefix isolation: text-only prefill on same session must not reuse image KV cache
            text_prompt = [2, 11, 23, 55, 66]
            with torch.no_grad():
                ref_text_tok = int(torch.argmax(m(input_ids=torch.tensor([text_prompt], dtype=torch.long)).logits[0, -1]).item())
            vk_text_tok = eng.prefill_ids(text_prompt, sid=1)
            assert vk_text_tok == ref_text_tok, f"{name}: post-image text prefill {vk_text_tok} != {ref_text_tok}"
            assert eng.st.prefix_hit == 0, f"{name}: unexpected prefix hit {eng.st.prefix_hit} after image turn"

        print(f"ok   {name:<34s} vision_err={vis_err:.2e} logits_err={logit_err:.2e} tokens={len(vk_tokens)}/{len(ref_tokens)}")
    finally:
        if prev_kv is None:
            os.environ.pop("BE_VULKAN_KV_FP16", None)
        else:
            os.environ["BE_VULKAN_KV_FP16"] = prev_kv
        if prev_chunk is None:
            os.environ.pop("BE_PREFILL_CHUNK", None)
        else:
            os.environ["BE_PREFILL_CHUNK"] = prev_chunk


def run_negative_checks(tmp: Path):
    mdir = tmp / "gemma3-vision-f32"
    # 1. Text-only load refuses encode_image cleanly with BE_ERR_UNSUPPORTED
    with Engine(mdir, context=128, batch=1, vision=False) as eng:
        rc, ntok, hdim = eng.query_vision()
        assert rc == ERR_UNSUPPORTED and ntok == 0 and hdim == 0, (rc, ntok, hdim)

    # 2. Bad image size and mismatched placeholder count are rejected cleanly
    with Engine(mdir, context=128, batch=1, vision=True) as eng:
        rc, ntok, hdim = eng.query_vision()
        assert rc == OK and ntok == 4 and hdim == 96
        bad_img = np.zeros((3, 14, 14), np.float32)
        out = np.zeros((ntok, hdim), np.float32)
        rc = lib.be_engine_v2_encode_image(
            eng.h, bad_img.ctypes.data_as(C.c_void_p), 14, 14,
            out.ctypes.data_as(C.c_void_p), out.size, None, None, C.byref(eng.st),
        )
        assert rc == ERR_UNSUPPORTED, f"wrong image size returned {rc}"

        # Mismatched count (prompt has 2 placeholders, caller supplies 4 embeddings)
        prompt = [2, 255, 255, 11]
        tok_out = C.c_int32()
        rc = lib.be_engine_v2_prefill_multimodal(
            eng.h, C.c_uint64(1), (C.c_int32 * len(prompt))(*prompt), len(prompt),
            out.ctypes.data_as(C.c_void_p), 4, C.c_int32(255), C.byref(tok_out), C.byref(eng.st),
        )
        assert rc == ERR_INVALID_ARG, f"mismatched placeholder count returned {rc}"
    print("ok   negative checks (text-only refusal, bad dimensions, placeholder mismatch)")


def main():
    global lib
    if len(sys.argv) < 2:
        sys.exit("usage: vulkan_vision_test.py path/to/libbloodengine_vulkan.{so,dll}")
    lib = C.CDLL(sys.argv[1])
    lib.be_engine_v2_create_configured.restype = C.c_int32
    lib.be_engine_v2_destroy.argtypes = [C.c_void_p]
    lib.be_engine_v2_encode_image.restype = C.c_int32
    lib.be_engine_v2_prefill_multimodal.restype = C.c_int32
    lib.be_engine_v2_prefill_ids.restype = C.c_int32
    lib.be_engine_v2_decode_next.restype = C.c_int32
    lib.be_engine_v2_eval_logits.restype = C.c_int32

    t0 = time.monotonic()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        run_case("gemma3-vision-f32", tmp, dtype="F32")
        run_case("gemma3-vision-bf16-legacy-sharded", tmp, dtype="BF16", legacy_names=True, shards=2)
        run_case("gemma3-vision-fp16-kv-2images", tmp, dtype="BF16", image_size=42, patch_size=7, mm_tokens=4, num_images=2, kv_fp16=True)
        run_case("gemma3-vision-paced-chunk2-2img", tmp, dtype="BF16", image_size=28, patch_size=7, mm_tokens=4, num_images=2, prefill_chunk=2)
        run_case("gemma3-vision-affine4-vit", tmp, dtype="BF16", quant_vit_bits=4)
        run_negative_checks(tmp)
    print(f"all Vulkan vision checks passed in {time.monotonic() - t0:.1f} s")


if __name__ == "__main__":
    main()

"""Adversarial model-file corruption, mixed-shard, NaN norm, and partial/scratch OOM tests."""
import json
import math
import os
import re
from pathlib import Path
import struct
from struct import pack
import subprocess
from tempfile import TemporaryDirectory

from host_loader import build_loader, dense, gguf, load, shard


def write_raw_safetensors(path, entries, payload):
    text = json.dumps(entries).encode()
    text += b" " * (-len(text) % 8)
    path.write_bytes(pack("<Q", len(text)) + text + payload)


def affine_model_bytes(q_rows=64, q_k=32, q_words=4, q_g=1, b_g=None, extra_tail=True):
    """Build a valid minimal 1-layer model with an Affine q_proj (optionally malformed)."""
    if b_g is None:
        b_g = q_g
    cfg, weights = dense(1)
    # Replace q_proj with Affine U32 + BF16 scales + BF16 biases.
    weights.pop("model.layers.0.self_attn.q_proj.weight")
    header, data = {}, bytearray()

    def put_f32(name, shape, val=0.25):
        s0 = len(data)
        data.extend(pack("<f", val) * math.prod(shape))
        header[name] = dict(dtype="F32", shape=shape, data_offsets=[s0, len(data)])

    def put_bytes(name, dtype, shape, raw):
        s0 = len(data)
        data.extend(raw)
        header[name] = dict(dtype=dtype, shape=shape, data_offsets=[s0, len(data)])

    qp = "model.layers.0.self_attn.q_proj."
    put_bytes(qp + "weight", "U32", [q_rows, q_words], b"\x11\x22\x33\x44" * (q_rows * q_words))
    put_bytes(qp + "scales", "BF16", [q_rows, q_g], b"\x00\x3f" * (q_rows * q_g))
    put_bytes(qp + "biases", "BF16", [q_rows, b_g], b"\x00\x00" * (q_rows * b_g))
    for name, shape in weights.items():
        put_f32(name, shape)
    if extra_tail:
        put_f32("extra.padding.tensor", [256, 32])
    return cfg, header, bytes(data)


def test_corrupt_and_mixed_models():
    with TemporaryDirectory() as directory:
        tmp = Path(directory)
        build_loader(tmp)

        # 0. Sanity: valid affine model loads cleanly.
        cfg, hdr, payload = affine_model_bytes(q_rows=64, q_words=4, q_g=1)
        (tmp / "config.json").write_text(json.dumps(cfg))
        write_raw_safetensors(tmp / "model.safetensors", hdr, payload)
        load(tmp, tmp)

        # 1. Mixed-up shard: q_proj has only 32 rows while config expects 64 (adjacent tensor bytes follow!).
        cfg, hdr, payload = affine_model_bytes(q_rows=32, q_words=4, q_g=1, extra_tail=True)
        (tmp / "config.json").write_text(json.dumps(cfg))
        write_raw_safetensors(tmp / "model.safetensors", hdr, payload)
        load(tmp, tmp, "q_proj")

        # 2. Malformed Affine: full_g > full_K (gs == 0 -> previously SIGFPE!) and full_g == 0.
        for bad_g in (0, 64):
            cfg, hdr, payload = affine_model_bytes(q_rows=64, q_words=4, q_g=bad_g)
            (tmp / "config.json").write_text(json.dumps(cfg))
            write_raw_safetensors(tmp / "model.safetensors", hdr, payload)
            p = subprocess.run([tmp / "loader", tmp, "buffered"], capture_output=True, text=True)
            assert p.returncode == 1, (bad_g, p.returncode, p.stderr)

        # 3. Malformed Affine: scales/biases shape mismatch and invalid bit width (bits == 0).
        cfg, hdr, payload = affine_model_bytes(q_rows=64, q_words=4, q_g=1, b_g=2)
        (tmp / "config.json").write_text(json.dumps(cfg))
        write_raw_safetensors(tmp / "model.safetensors", hdr, payload)
        load(tmp, tmp, "q_proj")

        cfg, hdr, payload = affine_model_bytes(q_rows=64, q_words=0, q_g=1)
        (tmp / "config.json").write_text(json.dumps(cfg))
        write_raw_safetensors(tmp / "model.safetensors", hdr, payload)
        load(tmp, tmp, "q_proj")

        # 4. Safetensors inverted data_offsets [s1, s0] (previously uint64 underflow!)
        cfg, weights = dense(1)
        (tmp / "config.json").write_text(json.dumps(cfg))
        shard(tmp / "model.safetensors", weights)
        raw = (tmp / "model.safetensors").read_bytes()
        hlen = struct.unpack("<Q", raw[:8])[0]
        jhdr = json.loads(raw[8:8 + hlen])
        s0, s1 = jhdr["model.norm.weight"]["data_offsets"]
        jhdr["model.norm.weight"]["data_offsets"] = [s1, s0]
        write_raw_safetensors(tmp / "model.safetensors", jhdr, raw[8 + hlen:])
        p = subprocess.run([tmp / "loader", tmp, "buffered"], capture_output=True, text=True)
        assert p.returncode != 0 and "out-of-bounds data_offsets" in p.stderr, (p.returncode, p.stderr)

        # 5. Safetensors truncated payload (base + s1 > file_size)
        shard(tmp / "model.safetensors", weights, cut=64)
        p = subprocess.run([tmp / "loader", tmp, "buffered"], capture_output=True, text=True)
        assert p.returncode != 0 and "out-of-bounds data_offsets" in p.stderr, (p.returncode, p.stderr)

        # 6. NaN and +Inf in 1D norm weights (must reject, not poison forward pass)
        for bad_val in (float("nan"), float("inf")):
            shard(tmp / "model.safetensors", weights, value={"model.norm.weight": bad_val})
            load(tmp, tmp, "non-finite weight value in model.norm.weight")

        # 6b. Wrong-length 1D norm weight (half of hidden_size -> must reject, not read OOB on GPU)
        bad_norm_weights = dict(weights)
        bad_norm_weights["model.norm.weight"] = [16]
        shard(tmp / "model.safetensors", bad_norm_weights)
        load(tmp, tmp, "model.norm.weight")
        bad_layer_norm = dict(weights)
        bad_layer_norm["model.layers.0.input_layernorm.weight"] = [16]
        shard(tmp / "model.safetensors", bad_layer_norm)
        load(tmp, tmp, "input_layernorm.weight")

        # 7. GGUF unknown gtype on a layer weight (blk.0.attn_q.weight)
        gpath = tmp / "bad_layer.gguf"
        gguf(gpath, "llama", layers=1)
        entry = b"blk.0.attn_q.weight" + pack("<IQQ", 2, 32, 32)
        gdata = gpath.read_bytes()
        assert gdata.count(entry) == 1
        gpath.write_bytes(gdata.replace(entry + pack("<I", 0), entry + pack("<I", 99)))
        load(tmp, gpath, "Spark cannot read GGUF type 99 of blk.0.attn_q.weight")

        # 8. GGUF truncated payload (tensor extends past EOF)
        gpath2 = tmp / "trunc.gguf"
        gguf(gpath2, "llama", layers=1)
        gbytes = gpath2.read_bytes()
        gpath2.write_bytes(gbytes[:-32])
        p = subprocess.run([tmp / "loader", gpath2, "buffered"], capture_output=True, text=True)
        assert p.returncode != 0 and "exceeds file size" in p.stderr, (p.returncode, p.stderr)

        # 9. GGUF 64-bit element count multiplication overflow
        gpath3 = tmp / "overflow.gguf"
        gguf(gpath3, "llama", layers=1)
        gbytes3 = gpath3.read_bytes()
        old_dim = b"blk.0.attn_q.weight" + pack("<IQQ", 2, 32, 32)
        bad_dim = b"blk.0.attn_q.weight" + pack("<IQQ", 2, 1 << 40, 1 << 40)
        assert gbytes3.count(old_dim) == 1
        gpath3.write_bytes(gbytes3.replace(old_dim, bad_dim))
        p = subprocess.run([tmp / "loader", gpath3, "buffered"], capture_output=True, text=True)
        assert p.returncode != 0 and "overflows 64-bit" in p.stderr, (p.returncode, p.stderr)

        # 10. Four malformed safetensors headers: each must print the file name AND reason.
        cfg, weights = dense(1)
        (tmp / "config.json").write_text(json.dumps(cfg))
        for label, raw_bytes, want_reason in (
            ("empty", b"", "empty"),
            ("cut-in-header", pack("<Q", 512) + b'{"model.norm.weight":', "truncated inside header"),
            ("header-size-huge", pack("<Q", 256 << 20) + b"{}", "exceeds 128 MiB"),
            ("header-not-json", pack("<Q", 12) + b"not json!!!!", "not a valid JSON"),
        ):
            (tmp / "model.safetensors").write_bytes(raw_bytes)
            p = subprocess.run([tmp / "loader", tmp, "buffered"], capture_output=True, text=True)
            assert p.returncode != 0 and "model.safetensors" in p.stderr and want_reason in p.stderr, (
                label, p.returncode, p.stderr
            )

        # 11. OLMo 2 has no input_layernorm (and Spark doesn't run OLMo 2 post-norms yet, so do not
        #     require OLMo 2 to succeed — only verify it isn't refused for a missing input_layernorm).
        olmo_cfg, olmo_w = dense(1)
        olmo_cfg["model_type"] = "olmo2"
        olmo_w.pop("model.layers.0.input_layernorm.weight")
        olmo_w["model.layers.0.post_feedforward_layernorm.weight"] = [32]
        (tmp / "config.json").write_text(json.dumps(olmo_cfg))
        shard(tmp / "model.safetensors", olmo_w)
        p = subprocess.run([tmp / "loader", tmp, "buffered"], capture_output=True, text=True)
        assert "input_layernorm.weight" not in p.stderr, (p.returncode, p.stderr)

        # 12. Missing lm_head.weight when config explicitly sets tie_word_embeddings=false (no index):
        #     must refuse naming lm_head.weight. Shared (tie_word_embeddings=true) and Gemma without the
        #     setting must still load cleanly.
        cfg, weights = dense(1)
        shard(tmp / "model.safetensors", weights)
        untied_cfg = dict(cfg, tie_word_embeddings=False)
        (tmp / "config.json").write_text(json.dumps(untied_cfg))
        load(tmp, tmp, "lm_head.weight")
        tied_cfg = dict(cfg, tie_word_embeddings=True)
        (tmp / "config.json").write_text(json.dumps(tied_cfg))
        load(tmp, tmp)
        gemma_cfg = dict(cfg, model_type="gemma2")
        gemma_cfg.pop("tie_word_embeddings", None)
        (tmp / "config.json").write_text(json.dumps(gemma_cfg))
        load(tmp, tmp)

        # 13. Zero or negative config fields must be refused by field name before any division (no SIGFPE!).
        for field, bad_val in (
            ("num_attention_heads", 0),
            ("num_attention_heads", -4),
            ("num_key_value_heads", 0),
            ("hidden_size", 0),
            ("num_hidden_layers", 0),
            ("intermediate_size", 0),
            ("head_dim", 0),
            ("vocab_size", 0),
        ):
            bad_cfg = dict(cfg, **{field: bad_val})
            (tmp / "config.json").write_text(json.dumps(bad_cfg))
            p = subprocess.run([tmp / "loader", tmp, "buffered"], capture_output=True, text=True)
            assert p.returncode == 2 and field in p.stderr, (field, bad_val, p.returncode, p.stderr)

        # BERT path: num_attention_heads=0 must also refuse by field name instead of crashing with SIGFPE.
        bert_cfg = dict(model_type="bert", num_hidden_layers=1, hidden_size=32, intermediate_size=64,
                        num_attention_heads=0, vocab_size=64)
        (tmp / "config.json").write_text(json.dumps(bert_cfg))
        p = subprocess.run([tmp / "loader", tmp, "buffered"], capture_output=True, text=True)
        assert p.returncode == 2 and "num_attention_heads" in p.stderr, (p.returncode, p.stderr)

        # GGUF path: head_count=0 must refuse by field name instead of dividing by zero.
        g_zero = tmp / "zero_heads.gguf"
        gguf(g_zero, "llama", layers=1, **{"llama.attention.head_count": pack("<II", 4, 0)})
        p = subprocess.run([tmp / "loader", g_zero, "buffered"], capture_output=True, text=True)
        assert p.returncode == 2 and "llama.attention.head_count" in p.stderr, (p.returncode, p.stderr)

        # 14. Missing config.json, non-JSON config.json, truncated GGUF header, and non-GGUF file
        #     must all print the file name AND reason.
        (tmp / "config.json").unlink()
        p = subprocess.run([tmp / "loader", tmp, "buffered"], capture_output=True, text=True)
        assert p.returncode != 0 and "config.json" in p.stderr and "cannot read" in p.stderr, (p.returncode, p.stderr)

        (tmp / "config.json").write_text("not json {{{")
        p = subprocess.run([tmp / "loader", tmp, "buffered"], capture_output=True, text=True)
        assert p.returncode != 0 and "config.json" in p.stderr and "not a valid JSON" in p.stderr, (p.returncode, p.stderr)

        g_cut = tmp / "cut_header.gguf"
        gguf(g_cut, "llama", layers=1)
        g_cut.write_bytes(g_cut.read_bytes()[:40])
        p = subprocess.run([tmp / "loader", g_cut, "buffered"], capture_output=True, text=True)
        assert p.returncode != 0 and "cut_header.gguf" in p.stderr and "truncated" in p.stderr, (p.returncode, p.stderr)

        g_not = tmp / "not_a_gguf.gguf"
        g_not.write_bytes(b"NOPE" + b"\x00" * 64)
        p = subprocess.run([tmp / "loader", g_not, "buffered"], capture_output=True, text=True)
        assert p.returncode != 0 and "not_a_gguf.gguf" in p.stderr and "not a GGUF" in p.stderr, (p.returncode, p.stderr)

        # 15. Index naming a missing shard warns with the missing file name (and falls back cleanly
        #     when the real shard in the directory has all weights).
        (tmp / "config.json").write_text(json.dumps(cfg))
        shard(tmp / "model.safetensors", weights)
        wmap = {k: "model.safetensors" for k in weights}
        wmap["extra.missing.weight"] = "model-00002-of-00002.safetensors"
        (tmp / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map=wmap)))
        p = subprocess.run([tmp / "loader", tmp, "buffered"], capture_output=True, text=True)
        assert p.returncode == 0 and "model-00002-of-00002.safetensors" in p.stderr and "warning" in p.stderr, (
            p.returncode, p.stderr
        )
        (tmp / "model.safetensors.index.json").unlink()

        # 16. Exhaustive single-file sweep over the small dense model:
        #     - missing tensor -> refused by name (including embed_tokens & model.norm on 3fb5456+)
        #     - wrong number of axes (3D matrix [1,N,K] or 2D/3D norm [1,H]) -> refused by name
        #     - unknown dtype ("Q3") -> refused by name and dtype
        cfg, weights = dense(1)
        (tmp / "config.json").write_text(json.dumps(cfg))
        for tname in sorted(weights):
            dropped = {k: v for k, v in weights.items() if k != tname}
            shard(tmp / "model.safetensors", dropped)
            load(tmp, tmp, tname)

            # Wrong number of axes (insert leading axis 1 so byte length stays identical!).
            bad_axes = dict(weights)
            bad_axes[tname] = [1, *weights[tname]]
            shard(tmp / "model.safetensors", bad_axes)
            load(tmp, tmp, tname)

            # Unknown dtype "Q3" (preserve exact byte length).
            shard(tmp / "model.safetensors", weights)
            raw = (tmp / "model.safetensors").read_bytes()
            hlen = struct.unpack("<Q", raw[:8])[0]
            jhdr = json.loads(raw[8:8 + hlen])
            jhdr[tname]["dtype"] = "Q3"
            write_raw_safetensors(tmp / "model.safetensors", jhdr, raw[8 + hlen:])
            p = subprocess.run([tmp / "loader", tmp, "buffered"], capture_output=True, text=True)
            assert p.returncode == 1 and tname in p.stderr and "Q3" in p.stderr, (
                tname, p.returncode, p.stderr
            )


def test_oom_paths():
    """Fail cleanly on exact OOM at: (a) Affine scales/biases, (b) KV scales, (c) scratch buffers."""
    stubs = r"""
static size_t fail_nth = strtoull(getenv("FAIL_NTH"), nullptr, 10);
static size_t alloc_idx = 0;
template<class T> static cudaError_t nth_alloc(T** ptr, size_t bytes) {
    ++alloc_idx;
    if (fail_nth > 0 && alloc_idx == fail_nth) {
        *ptr = nullptr;
        return cudaErrorMemoryAllocation;
    }
    return allocate(ptr, bytes);
}
#undef cudaMalloc
#undef cudaHostAlloc
#undef cudaMemcpy
#undef cudaMemset
#undef cudaMemGetInfo
#define cudaMemGetInfo(f,t) (*(f)=(7u<<20)+5u, *(t)=15u<<20, cudaSuccess)
#define cudaMalloc nth_alloc
#define cudaHostAlloc(p,n,f) nth_alloc(p,n)
#define cudaMemcpy(a,b,n,k) ((a) ? (memcpy(a,b,n), cudaSuccess) : cudaErrorInvalidValue)
#define cudaMemset(a,v,n) ((a) ? (void)memset(a,v,n) : (void)0)
"""
    setup = r"""
    opts.max_seq_len = 64;
    opts.kv_mode = BE_KV_FP8_DEFAULT;
"""
    with TemporaryDirectory() as directory:
        tmp = Path(directory)
        build_loader(tmp, 'printf("ALLOCS=%zu\\n", alloc_idx);', setup=setup, stubs=stubs)
        cfg, hdr, payload = affine_model_bytes(q_rows=64, q_words=4, q_g=1, extra_tail=False)
        (tmp / "config.json").write_text(json.dumps(cfg))
        write_raw_safetensors(tmp / "model.safetensors", hdr, payload)

        # First run with no fault injection to learn exact total allocation count N.
        p0 = subprocess.run([tmp / "loader", tmp, "buffered"],
                            env=dict(os.environ, FAIL_NTH="0"), capture_output=True, text=True)
        assert p0.returncode == 0, p0.stderr
        total_allocs = int(p0.stdout.strip().split("ALLOCS=")[1])
        assert total_allocs >= 30, total_allocs

        # Inject OOM at EVERY single allocation index 1..total_allocs!
        # Every single one (weights, affine scales/biases, norms, KV caches, KV scales,
        # pinned host buffers, and every device scratch buffer) MUST fail cleanly with
        # BE_ERR_ALLOC_FAILED (rc == 2) and never return BE_OK (rc == 0) or crash!
        numbers = set()
        for nth in range(1, total_allocs + 1):
            p = subprocess.run([tmp / "loader", tmp, "buffered"],
                               env=dict(os.environ, FAIL_NTH=str(nth)),
                               capture_output=True, text=True)
            assert p.returncode == 2 and "not enough memory" in p.stderr, (
                f"OOM at alloc #{nth}/{total_allocs} was not caught cleanly: "
                f"rc={p.returncode}, stdout={p.stdout!r}, stderr={p.stderr!r}"
            )
            if "scratch buffers" in p.stderr:
                found = re.search(r"not enough memory for scratch buffers( in the computer's own memory)? \((\d+) MiB asked, "
                                  r"7 of 15 MiB free on CUDA device 0: cudaErrorMemoryAllocation\)\n", p.stderr)
                assert found, p.stderr
                numbers.add((found[1] is not None, int(found[2])))
        # Graphics memory and pinned memory are told apart, and a small size still counts as 1 MiB.
        assert {own for own, _ in numbers} == {False, True} and min(asked for _, asked in numbers) >= 1, numbers


def test_drafter_zero_fields():
    """Verify DFlash2 drafter config refuses 0 / negative fields by name instead of dividing by zero."""
    def with_drafter(source):
        start = source.index("static bool df2_load(")
        return source[:start] + source[start:].replace("#ifndef BE_HAS_CUBLASLT", "#if 0", 1)

    with TemporaryDirectory() as directory:
        tmp = Path(directory)
        build_loader(tmp, 'printf("%d", e->df2.loaded);', instrument=with_drafter)
        cfg, weights = dense()
        cfg["head_dim"] = 128
        for name in weights:
            if name.endswith("q_proj.weight"):
                weights[name] = [256, 32]
            elif name.endswith(("k_proj.weight", "v_proj.weight")):
                weights[name] = [128, 32]
            elif name.endswith("o_proj.weight"):
                weights[name] = [32, 256]
        (tmp / "config.json").write_text(json.dumps(cfg))
        shard(tmp / "model.safetensors", weights)

        draft = tmp / "dflash2"
        draft.mkdir()
        for field, bad_val, in_dflash in (
            ("num_attention_heads", 0, False),
            ("num_key_value_heads", 0, False),
            ("num_hidden_layers", -1, False),
            ("conv_group_size", 0, True),
        ):
            dc = dict(target_layer_ids=[0], mask_token_id=5)
            dcfg = dict(num_hidden_layers=1, hidden_size=32, intermediate_size=64,
                        num_attention_heads=4, num_key_value_heads=1, head_dim=128, vocab_size=137)
            if in_dflash:
                dc["conv_kernel_size"] = 2
                dc[field] = bad_val
            else:
                dcfg[field] = bad_val
            dcfg["dflash_config"] = dc
            (draft / "config.json").write_text(json.dumps(dcfg))
            for result in load(tmp, tmp):
                assert result.stdout == "0" and field in result.stderr, (field, result.stdout, result.stderr)


def test_good_layouts():
    """Valid files with an unusual layout must still load."""
    with TemporaryDirectory() as directory:
        tmp = Path(directory)
        build_loader(tmp)

        # A null head_dim or tie_word_embeddings counts as not given.
        cfg, weights = dense(1)
        cfg.update(num_key_value_heads=2, head_dim=None, tie_word_embeddings=None)
        weights["model.layers.0.self_attn.q_proj.weight"] = [32, 32]
        weights["model.layers.0.self_attn.o_proj.weight"] = [32, 32]
        (tmp / "config.json").write_text(json.dumps(cfg))
        shard(tmp / "model.safetensors", weights)
        load(tmp, tmp)

        # GGUF experts are stacked in one tensor: (columns, rows, experts) in file order.
        # Its tools also drop the last axis when it is 1, as in the shared expert's gate.
        p, path = "blk.0.ffn_", tmp / "experts.gguf"
        meta = {"qwen2moe." + k: pack("<II", 4, v) for k, v in
                (("expert_count", 4), ("expert_used_count", 2), ("expert_feed_forward_length", 64))}
        stacks = {p + "gate_exps": (32, 64, 4), p + "up_exps": (32, 64, 4), p + "down_exps": (64, 32, 4)}
        shared = {p + "gate_shexp": (32, 64), p + "up_shexp": (32, 64), p + "down_shexp": (64, 32)}
        for kind in (0, 1, 30):  # F32, F16, BF16
            for gate in ((32,), (32, 1)):
                extra = {p + "gate_inp": (32, 4), p + "gate_inp_shexp": gate, **stacks, **shared}
                gguf(path, "qwen2moe", layers=1, extra=extra, kinds=dict.fromkeys(stacks, kind), **meta)
                load(tmp, path)

        # A stack with its axes in the wrong order is still refused.
        extra = {p + "gate_inp": (32, 4), **stacks, p + "up_exps": (64, 32, 4)}
        gguf(path, "qwen2moe", layers=1, extra=extra, **meta)
        load(tmp, path, p + "up_exps.weight")


if __name__ == "__main__":
    test_corrupt_and_mixed_models()
    test_oom_paths()
    test_drafter_zero_fields()
    test_good_layouts()

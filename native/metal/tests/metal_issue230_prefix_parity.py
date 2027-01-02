#!/usr/bin/env python3
"""Issue #230 regression: 0-ULP prefix-cache parity (Symptoms A & B) on Metal V2.

Builds a tiny (< 3 MB) synthetic Qwen3 Q8_0 GGUF and verifies under BOTH Metal 3
(`BE_EMULATE_NO_NAX=1`) and native Apple Silicon (M5 NAX when available), across
BOTH `auto` (RAM+SSD) and `ssd` (SSD-only) modes, and with/without a pre-`<think>`
save cutoff (`cut=0` and `cut=4`):
  1. Symptom B: Run 1 with `--prefix-cache on` (empty cache dir) is 0.000e+00 ULP
     identical to `--prefix-cache off` (logits + 16 greedy decode tokens).
  2. Symptom A: Exact retries (Runs 2-4 via LoadPrefixSsd + Prefill, direct LCP
     Prefill, and cross-restart SSD-only reload) are 0.000e+00 ULP identical to
     Run 1 and `--prefix-cache off` (logits + 16 greedy decode tokens).
  3. Safety: edited prompts miss exact match; `bypass_cache_read` and
     `cache_salt_hash` isolate cache reads; multi-turn `strip_key` stays intact.
"""
import ctypes as C
import math
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

METAL = Path(__file__).resolve().parents[1]
GGUF_MAGIC = 0x46554747
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_STRING = 8
GGML_TYPE_F32 = 0
GGML_TYPE_Q8_0 = 8


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _q8_0_quant(vals):
    out = bytearray()
    for i in range(0, len(vals), 32):
        blk = vals[i : i + 32]
        mx = max(abs(v) for v in blk)
        d = mx / 127.0 if mx > 0 else 0.0
        dh = struct.pack("<e", d)
        d_f = struct.unpack("<e", dh)[0]
        inv = (1.0 / d_f) if d_f != 0.0 else 0.0
        out += dh
        for v in blk:
            q = int(round(v * inv))
            q = 127 if q > 127 else (-127 if q < -127 else q)
            out.append(q & 0xFF)
    return bytes(out)


def write_tiny_qwen3_q8(path: Path, L=4, H=256, I=512, QH=4, KVH=2, HD=64, V=512, seed=42):
    rng = random.Random(seed)
    kvs = [
        ("general.architecture", GGUF_TYPE_STRING, "qwen3"),
        ("qwen3.block_count", GGUF_TYPE_UINT32, L),
        ("qwen3.embedding_length", GGUF_TYPE_UINT32, H),
        ("qwen3.feed_forward_length", GGUF_TYPE_UINT32, I),
        ("qwen3.attention.head_count", GGUF_TYPE_UINT32, QH),
        ("qwen3.attention.head_count_kv", GGUF_TYPE_UINT32, KVH),
        ("qwen3.attention.key_length", GGUF_TYPE_UINT32, HD),
        ("qwen3.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, 1e-6),
        ("qwen3.rope.freq_base", GGUF_TYPE_FLOAT32, 1000000.0),
    ]
    tensors = []

    def add_f32(name, shape, scale=0.1, bias=1.0):
        n = math.prod(shape)
        data = struct.pack(f"<{n}f", *[bias + scale * rng.gauss(0, 1) for _ in range(n)])
        tensors.append((name, shape, GGML_TYPE_F32, data))

    def add_q8(name, rows, cols):
        s = 1.0 / math.sqrt(cols)
        vals = [s * rng.gauss(0, 1) for _ in range(rows * cols)]
        tensors.append((name, (cols, rows), GGML_TYPE_Q8_0, _q8_0_quant(vals)))

    add_q8("token_embd.weight", V, H)
    add_f32("output_norm.weight", (H,), 0.05, 1.0)
    add_q8("output.weight", V, H)
    for li in range(L):
        p = f"blk.{li}"
        add_f32(f"{p}.attn_norm.weight", (H,), 0.05, 1.0)
        add_f32(f"{p}.ffn_norm.weight", (H,), 0.05, 1.0)
        add_f32(f"{p}.attn_q_norm.weight", (HD,), 0.05, 1.0)
        add_f32(f"{p}.attn_k_norm.weight", (HD,), 0.05, 1.0)
        add_q8(f"{p}.attn_q.weight", QH * HD, H)
        add_q8(f"{p}.attn_k.weight", KVH * HD, H)
        add_q8(f"{p}.attn_v.weight", KVH * HD, H)
        add_q8(f"{p}.attn_output.weight", H, QH * HD)
        add_q8(f"{p}.ffn_gate.weight", I, H)
        add_q8(f"{p}.ffn_up.weight", I, H)
        add_q8(f"{p}.ffn_down.weight", H, I)

    hdr = bytearray()
    hdr += struct.pack("<IIQQ", GGUF_MAGIC, 3, len(tensors), len(kvs))
    for k, vt, val in kvs:
        hdr += _pack_str(k) + struct.pack("<I", vt)
        if vt == GGUF_TYPE_STRING:
            hdr += _pack_str(val)
        elif vt == GGUF_TYPE_UINT32:
            hdr += struct.pack("<I", val)
        elif vt == GGUF_TYPE_FLOAT32:
            hdr += struct.pack("<f", val)

    align = 32
    off = 0
    offsets = []
    for _, _, _, data in tensors:
        offsets.append(off)
        off += len(data)
        if off % align:
            off += align - (off % align)
    for (name, shape, gtype, _), toff in zip(tensors, offsets):
        hdr += _pack_str(name) + struct.pack("<I", len(shape))
        for d in shape:
            hdr += struct.pack("<Q", d)
        hdr += struct.pack("<IQ", gtype, toff)
    if len(hdr) % align:
        hdr += b"\x00" * (align - (len(hdr) % align))

    with open(path, "wb") as f:
        f.write(hdr)
        for _, _, _, data in tensors:
            f.write(data)
            rem = len(data) % align
            if rem:
                f.write(b"\x00" * (align - rem))


class Config(C.Structure):
    _fields_ = [(n, C.c_uint32) for n in (
        "abi_version max_context max_batch kv_mode expert_offload_mode expert_offload_pct prefix_cache_mode ram_cache_mb "
        "ssd_cache_mb engram_mode ple_mode spec_mode draft_k flags reserved0 reserved1"
    ).split()] + [(n, C.c_char_p) for n in (
        "model_dir draft_dir prefix_cache_dir expert_ssd_dir engram_dir r0 r1 r2"
    ).split()]


class Stats(C.Structure):
    _fields_ = [
        ("emitted_count", C.c_uint32), ("specdec_accepted", C.c_uint32),
        ("prefix_hit_tokens", C.c_uint32), ("status_code", C.c_int32),
        ("ttft_or_step_us", C.c_double), ("phys_footprint_bytes", C.c_uint64),
        ("kv_bytes_resident", C.c_uint64), ("ssd_read_bytes", C.c_uint64),
        ("ssd_write_bytes", C.c_uint64), ("total_tokens_in_ctx", C.c_uint64),
    ]


def bind_api(lib):
    def bind(name, args, restype=C.c_int32):
        fn = getattr(lib, "be_engine_v2_" + name)
        fn.argtypes, fn.restype = args, restype
        return fn

    return {
        "create": bind("create_configured", [C.c_uint32, C.POINTER(Config), C.POINTER(C.c_void_p)]),
        "prefill": bind("prefill_ids", [C.c_void_p, C.c_uint64, C.POINTER(C.c_int32), C.c_uint32, C.POINTER(C.c_int32), C.POINTER(Stats)]),
        "decode": bind("decode_next", [C.c_void_p, C.c_uint64, C.c_int32, C.c_float, C.c_float, C.c_uint32, C.c_uint64, C.POINTER(C.c_int32), C.c_uint32, C.POINTER(Stats)]),
        "eval_logits": bind("eval_logits", [C.c_void_p, C.c_uint64, C.c_int32, C.POINTER(C.c_float), C.c_uint32, C.POINTER(C.c_uint32), C.POINTER(Stats)]),
        "save_pfx": bind("save_prefix_ssd", [C.c_void_p, C.c_uint64, C.c_char_p, C.POINTER(Stats)]),
        "load_pfx": bind("load_prefix_ssd", [C.c_void_p, C.c_uint64, C.c_char_p, C.POINTER(C.c_uint32), C.POINTER(Stats)]),
        "set_cut": bind("set_prefix_save_cutoff", [C.c_void_p, C.c_uint64, C.c_uint32]),
        "set_ctrl": bind("set_prefix_controls", [C.c_void_p, C.c_uint64, C.c_uint32]),
        "reset": bind("reset_session", [C.c_void_p, C.c_uint64]),
        "destroy": bind("destroy", [C.c_void_p], None),
    }


def decode_greedy(api, eng, sid, first_tok, n_steps=16):
    out = [first_tok]
    cur = first_tok
    buf = (C.c_int32 * 4)()
    st = Stats()
    while len(out) < n_steps:
        assert api["decode"](eng, sid, cur, 0.0, 1.0, 0, 0, buf, 1, C.byref(st)) == 0
        assert st.emitted_count >= 1
        cur = buf[0]
        out.append(cur)
    return out


def mdiff(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


def run_child(lib_path: str, gguf_path: str, no_nax: bool):
    os.environ["BE_METAL_FORCE_JIT"] = "1"
    os.environ["BE_METAL_NO_BG_AOT"] = "1"
    if no_nax:
        os.environ["BE_EMULATE_NO_NAX"] = "1"
    else:
        os.environ.pop("BE_EMULATE_NO_NAX", None)

    api = bind_api(C.CDLL(lib_path))
    V = 512
    with TemporaryDirectory() as td:
        tmp = Path(td)
        for pfx_mode, mode_name in ((0, "auto"), (3, "ssd")):
            for plen in (20, 26, 40):
                rng = random.Random(100 + plen)
                prompt = [rng.randrange(2, V) for _ in range(plen)]
                arr = (C.c_int32 * plen)(*prompt)
                for cut_delta in (0, 4):
                    eng_off = C.c_void_p()
                    cfg_off = Config(abi_version=2, max_context=256, max_batch=1, kv_mode=1,
                                     prefix_cache_mode=1, ram_cache_mb=0, ssd_cache_mb=0,
                                     spec_mode=0, model_dir=gguf_path.encode())
                    assert api["create"](0, C.byref(cfg_off), C.byref(eng_off)) == 0
                    ft_off, st_off, st_oe, vn = C.c_int32(), Stats(), Stats(), C.c_uint32()
                    lg_off = (C.c_float * V)()
                    assert api["prefill"](eng_off, 1, arr, plen, C.byref(ft_off), C.byref(st_off)) == 0
                    assert api["eval_logits"](eng_off, 1, prompt[-1], lg_off, V, C.byref(vn), C.byref(st_oe)) == 0
                    ref_log = list(lg_off)
                    ref_toks = decode_greedy(api, eng_off, 1, ft_off.value, 16)
                    api["destroy"](eng_off)

                    cdir = tmp / f"c_{pfx_mode}_{plen}_{cut_delta}"
                    cdir.mkdir()
                    eng_on = C.c_void_p()
                    cfg_on = Config(abi_version=2, max_context=256, max_batch=1, kv_mode=1,
                                    prefix_cache_mode=pfx_mode, ram_cache_mb=64, ssd_cache_mb=64,
                                    spec_mode=0, model_dir=gguf_path.encode(),
                                    prefix_cache_dir=str(cdir).encode())
                    assert api["create"](0, C.byref(cfg_on), C.byref(eng_on)) == 0

                    key = f"deadbeef{plen:04x}{cut_delta:02x}".encode()
                    strip_key = f"cafe{plen:04x}{cut_delta:02x}".encode()
                    for r_i in range(4):
                        sid = r_i + 1
                        restored, st_l = C.c_uint32(0), Stats()
                        assert api["load_pfx"](eng_on, sid, key, C.byref(restored), C.byref(st_l)) == 0
                        cached = restored.value
                        if cached >= plen:
                            api["reset"](eng_on, sid)
                            cached = 0
                        sub = prompt[cached:]
                        raw_cut = (plen - cut_delta) if cut_delta > 0 else 0
                        eff_cut = raw_cut if (raw_cut > cached and raw_cut < plen) else 0
                        if eff_cut > 0:
                            api["set_cut"](eng_on, sid, eff_cut)
                        ft, st_p, st_e, vn2 = C.c_int32(), Stats(), Stats(), C.c_uint32()
                        lg = (C.c_float * V)()
                        sarr = (C.c_int32 * len(sub))(*sub)
                        assert api["prefill"](eng_on, sid, sarr, len(sub), C.byref(ft), C.byref(st_p)) == 0
                        assert api["eval_logits"](eng_on, sid, prompt[-1], lg, V, C.byref(vn2), C.byref(st_e)) == 0
                        toks = decode_greedy(api, eng_on, sid, ft.value, 16)
                        st_s = Stats()
                        assert api["save_pfx"](eng_on, sid, key, C.byref(st_s)) == 0
                        if cut_delta > 0 and st_s.total_tokens_in_ctx <= raw_cut:
                            st_s2 = Stats()
                            assert api["save_pfx"](eng_on, sid, strip_key, C.byref(st_s2)) == 0
                        assert mdiff(ref_log, list(lg)) == 0.0, f"no_nax={no_nax} {mode_name} N={plen} cut={cut_delta} run={r_i+1} logit diff"
                        assert toks == ref_toks, f"no_nax={no_nax} {mode_name} N={plen} cut={cut_delta} run={r_i+1} token diff"
                        if r_i >= 1:
                            assert st_p.prefix_hit_tokens == plen

                    # Direct LCP exact retry + edited prompt miss + bypass/salt isolation + strip_key check
                    ft_lcp, st_lcp, st_le, vn3 = C.c_int32(), Stats(), Stats(), C.c_uint32()
                    lg_lcp = (C.c_float * V)()
                    assert api["prefill"](eng_on, 99, arr, plen, C.byref(ft_lcp), C.byref(st_lcp)) == 0
                    assert api["eval_logits"](eng_on, 99, prompt[-1], lg_lcp, V, C.byref(vn3), C.byref(st_le)) == 0
                    assert st_lcp.prefix_hit_tokens == plen and mdiff(ref_log, list(lg_lcp)) == 0.0
                    assert decode_greedy(api, eng_on, 99, ft_lcp.value, 16) == ref_toks

                    edited = list(prompt)
                    edited[-1] = (edited[-1] + 7) % (V - 2) + 2
                    ft_ed, st_ed = C.c_int32(), Stats()
                    assert api["prefill"](eng_on, 100, (C.c_int32 * plen)(*edited), plen, C.byref(ft_ed), C.byref(st_ed)) == 0
                    assert st_ed.prefix_hit_tokens < plen

                    api["set_ctrl"](eng_on, 0, 1)
                    ft_bp, st_bp = C.c_int32(), Stats()
                    assert api["prefill"](eng_on, 101, arr, plen, C.byref(ft_bp), C.byref(st_bp)) == 0
                    api["set_ctrl"](eng_on, 0, 0)
                    assert st_bp.prefix_hit_tokens == 0

                    api["set_ctrl"](eng_on, 0x123456789ABCDEF0, 0)
                    ft_sl, st_sl = C.c_int32(), Stats()
                    assert api["prefill"](eng_on, 102, arr, plen, C.byref(ft_sl), C.byref(st_sl)) == 0
                    api["set_ctrl"](eng_on, 0, 0)
                    assert st_sl.prefix_hit_tokens == 0

                    if cut_delta > 0:
                        rs_mt, st_mt = C.c_uint32(0), Stats()
                        assert api["load_pfx"](eng_on, 103, strip_key, C.byref(rs_mt), C.byref(st_mt)) == 0
                        assert rs_mt.value == plen - cut_delta

                    api["destroy"](eng_on)

                    # Cross-restart SSD exact retry (fresh engine, empty RAM cache)
                    eng_ssd = C.c_void_p()
                    cfg_ssd = Config(abi_version=2, max_context=256, max_batch=1, kv_mode=1,
                                     prefix_cache_mode=pfx_mode, ram_cache_mb=64, ssd_cache_mb=64,
                                     spec_mode=0, model_dir=gguf_path.encode(),
                                     prefix_cache_dir=str(cdir).encode())
                    assert api["create"](0, C.byref(cfg_ssd), C.byref(eng_ssd)) == 0
                    rs_s, st_ls = C.c_uint32(0), Stats()
                    assert api["load_pfx"](eng_ssd, 1, key, C.byref(rs_s), C.byref(st_ls)) == 0
                    sub_s = prompt[rs_s.value :] if rs_s.value < plen else prompt
                    if rs_s.value >= plen:
                        api["reset"](eng_ssd, 1)
                    ft_s, st_ps, st_es, vn_s = C.c_int32(), Stats(), Stats(), C.c_uint32()
                    lg_s = (C.c_float * V)()
                    assert api["prefill"](eng_ssd, 1, (C.c_int32 * len(sub_s))(*sub_s), len(sub_s), C.byref(ft_s), C.byref(st_ps)) == 0
                    assert api["eval_logits"](eng_ssd, 1, prompt[-1], lg_s, V, C.byref(vn_s), C.byref(st_es)) == 0
                    assert st_ps.prefix_hit_tokens == plen and mdiff(ref_log, list(lg_s)) == 0.0
                    assert decode_greedy(api, eng_ssd, 1, ft_s.value, 16) == ref_toks
                    api["destroy"](eng_ssd)

        print(f"ok issue230_prefix_parity no_nax={no_nax}: 12/12 cases 0.000e+00 ULP + 16/16 greedy tokens", flush=True)


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "--child":
        run_child(sys.argv[2], sys.argv[3], no_nax=(os.environ.get("BE_CHILD_NO_NAX") == "1"))
        return 0
    with TemporaryDirectory() as td:
        tmp = Path(td)
        library = os.environ.get("BLOODENGINE_ENGINE_LIB")
        if not library:
            library = str(tmp / "libbloodengine_metal.dylib")
            subprocess.run(
                ["clang++", "-std=c++17", "-O2", "-fobjc-arc", "-DBLOODENGINE_METAL_LIB", "-dynamiclib",
                 str(METAL / "metal_engine.mm"), "-framework", "Metal", "-framework", "Foundation",
                 "-framework", "Accelerate", "-o", library],
                check=True,
            )
        gguf = tmp / "tiny_qwen3_q8.gguf"
        write_tiny_qwen3_q8(gguf)
        for no_nax in ("1", "0"):
            env = dict(os.environ, BE_CHILD_NO_NAX=no_nax)
            subprocess.run([sys.executable, __file__, "--child", library, str(gguf)], env=env, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

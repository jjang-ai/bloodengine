#!/usr/bin/env python3
"""Verify BloodEngine native Metal unpackers (Affine Q8, JANGH3, JANGT15 K=1.0/1.5/2.0)
directly against vmlx_engine's actual unpackers on real sampled tensors from all four
Lyber packages (hy41, hy41-cyber, ling33, ling33-cyber)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from vmlx_engine.jangh import format as jhf
from vmlx_engine.jangt import v2l

WORK = Path(__file__).resolve().parent
M = Path(os.environ.get("BE_MODELS_DIR", "./models"))
SCRATCH = Path(os.environ.get("BE_SCRATCH_DIR", "/tmp/be_quant_parity"))
D = Path(os.environ.get("BE_EVAL_OUT_DIR", "/tmp/be_quant_parity"))


def load_st_tensor(pkg: Path, name: str):
    idx_path = pkg / "model.safetensors.index.json"
    if idx_path.exists():
        wm = json.loads(idx_path.read_text())["weight_map"]
        if name in wm:
            st = mx.load(str(pkg / wm[name]))
            return st[name]
    ds = pkg / "dspark" / "dspark.safetensors"
    if ds.exists():
        st = mx.load(str(ds))
        if name in st:
            return st[name]
    raise KeyError(name)


def check_diff(label: str, got: np.ndarray, ref: np.ndarray) -> dict:
    got = got.astype(np.float32).reshape(-1)
    ref = ref.astype(np.float32).reshape(-1)
    diff = np.abs(got - ref)
    max_abs = float(diff.max())
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    cos = float(np.dot(got, ref) / (np.linalg.norm(got) * np.linalg.norm(ref) + 1e-12))
    ok = bool(max_abs < 2e-4 and cos > 0.999999)
    print(f"  [{label}] shape={got.shape} max_abs={max_abs:.6g} rmse={rmse:.6g} cos={cos:.9f} {'PASS' if ok else 'FAIL'}")
    return {"label": label, "max_abs": max_abs, "rmse": rmse, "cos": cos, "pass": ok}


def main():
    results = []

    # 1. HY4.1 & HY4.1-Cyber: Affine Q8 + JANGH3 (gate_up_proj & down_proj)
    for key, dname in [
        ("hy41", "Hy4.1-flash-UNCENSORED-JANGH3-vmlx"),
        ("hy41-cyber", "Hy4.1-Flash-Cyber-JANGH3-vmlx"),
    ]:
        pkg = M / dname
        print(f"=== PARITY: {key} ===")
        pref = "model.layers.1.mlp.shared_experts.down_proj"
        out_bin = SCRATCH / f"{key}_q8.bin"
        subprocess.run(
            [str(WORK / "test_quant_parity"), "--dequant", str(pkg), "affine", pref, "0", "0", "16", "0", str(out_bin)],
            check=True,
        )
        got = np.fromfile(out_bin, dtype=np.float32)
        w = load_st_tensor(pkg, pref + ".weight")[:16]
        sc = load_st_tensor(pkg, pref + ".scales")[:16]
        bi = load_st_tensor(pkg, pref + ".biases")[:16]
        ref = np.array(mx.dequantize(w, sc.astype(mx.float32), bi.astype(mx.float32), group_size=64, bits=8, mode="affine"))
        results.append(check_diff(f"{key}:affine_q8:shared_down_proj", got, ref))

        for proj in ("gate_up_proj", "down_proj"):
            pref = f"model.layers.1.mlp.experts.{proj}"
            out_bin = SCRATCH / f"{key}_{proj}.bin"
            subprocess.run(
                [str(WORK / "test_quant_parity"), "--dequant", str(pkg), "jangh3", pref, "7", "0", "16", "0", str(out_bin)],
                check=True,
            )
            got = np.fromfile(out_bin, dtype=np.float32)
            p = load_st_tensor(pkg, pref + ".tq2_packed")[7, :16]
            s = load_st_tensor(pkg, pref + ".tq2_scales")[7, :16]
            K = int(p.shape[-1]) * 32 // 3
            q = jhf.unpack_bitstream(p, 3, K)
            wr = jhf.dequant_rows(q, s, 3)
            ref = np.array(jhf.h32(wr).astype(mx.float32))
            results.append(check_diff(f"{key}:jangh3:{proj}", got, ref))

    # 2. Ling-3.3 & Ling-3.3-Cyber: JANGT15 (K=1.0, K=1.5, K=2.0 + jt_cs + outliers!)
    for key, dname in [
        ("ling33", "Ling-3.3-flash-UNCENSORED-JANGT15-vmlx"),
        ("ling33-cyber", "Ling-3.3-Flash-Cyber-JANGT15-vmlx"),
    ]:
        pkg = M / dname
        print(f"=== PARITY: {key} ===")
        wm = json.loads((pkg / "model.safetensors.index.json").read_text())["weight_map"]
        ds = mx.load(str(pkg / "dspark" / "dspark.safetensors"))

        def infer_kbits(pref: str, K: int):
            p = ds[pref + ".jt_packed"] if pref.startswith("dspark.") else load_st_tensor(pkg, pref + ".jt_packed")
            wpr = int(p.shape[-1])
            for cand in (1, 1.5, 2, 2.5, 3):
                if int(v2l.words_per_row(K, cand, 12)) == wpr or int(v2l.words_per_row(K, 12, cand)) == wpr:
                    return float(cand)
            # Exact formula: wpr = ceil((K * kbits + 12) / 32) + 1 -> infer from (wpr - 2)*32 / K
            est = round(((wpr - 2) * 32.0 / K) * 2.0) / 2.0
            if est in (1.0, 1.5, 2.0, 2.5, 3.0):
                return float(est)
            raise ValueError(f"cannot infer kbits for {pref} K={K} wpr={wpr}")

        tests = [
            ("model.layers.4.mlp.switch_mlp.gate_proj", 5),
            ("model.layers.4.mlp.switch_mlp.down_proj", 5),
            ("model.layers.20.mlp.switch_mlp.gate_proj", 13),
            ("model.layers.20.mlp.switch_mlp.down_proj", 13),
            ("dspark.layers.0.mlp.experts.gate_proj", 3),
            ("dspark.layers.0.mlp.experts.down_proj", 3),
        ]
        for pref, exp in tests:
            is_ds = pref.startswith("dspark.")
            su = ds[pref + ".jt_su"] if is_ds else load_st_tensor(pkg, pref + ".jt_su")
            K_dim = int(su.shape[0])
            kb = infer_kbits(pref, K_dim)
            out_bin = SCRATCH / f"{key}_{pref.replace('.', '_')}.bin"
            subprocess.run(
                [str(WORK / "test_quant_parity"), "--dequant", str(pkg), "jangt", pref, str(exp), "0", "16", str(kb), str(out_bin)],
                check=True,
            )
            got = np.fromfile(out_bin, dtype=np.float32)

            p = np.array((ds[pref + ".jt_packed"] if is_ds else load_st_tensor(pkg, pref + ".jt_packed"))[exp, :16])
            sc = np.array((ds[pref + ".jt_scale"] if is_ds else load_st_tensor(pkg, pref + ".jt_scale"))[exp, :16].astype(mx.float32))
            kb_key = int(kb) if kb == int(kb) else kb
            states = v2l.unpack_states(p, K_dim, 12, kb_key)
            wr = v2l.values_of(mx.array(states), 1.0, 12, kb_key).astype(mx.float32) * mx.array(sc[:, None])
            wr_h = mx.hadamard_transform(wr.astype(mx.float32).reshape(16, K_dim // 128, 128)).reshape(16, K_dim)
            w = wr_h * su.astype(mx.float32)[None, :]
            has_cs = (pref + ".jt_cs") in (ds if is_ds else wm)
            if has_cs:
                cs = (ds[pref + ".jt_cs"] if is_ds else load_st_tensor(pkg, pref + ".jt_cs"))[exp]
                w = w * cs.astype(mx.float32)[None, :]
            ref = np.array(w.astype(mx.float32))
            has_oc = (pref + ".jt_ocol") in (ds if is_ds else wm)
            if has_oc:
                oc = np.array((ds[pref + ".jt_ocol"] if is_ds else load_st_tensor(pkg, pref + ".jt_ocol"))[exp])
                wo = np.array((ds[pref + ".jt_wout"] if is_ds else load_st_tensor(pkg, pref + ".jt_wout"))[exp, :16].astype(mx.float32))
                for j, c in enumerate(oc):
                    if c >= 0:
                        ref[:, int(c)] = wo[:, j]
            results.append(check_diff(f"{key}:jangt(K={kb}):{pref}", got, ref))

    all_pass = all(r["pass"] for r in results)
    print(f"\nALL QUANT UNPACK PARITY CHECKS PASSED: {all_pass} ({sum(r['pass'] for r in results)}/{len(results)})")
    (D / "runs" / "quant_unpack_parity.json").write_text(json.dumps({"all_pass": all_pass, "checks": results}, indent=2))
    if not all_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()

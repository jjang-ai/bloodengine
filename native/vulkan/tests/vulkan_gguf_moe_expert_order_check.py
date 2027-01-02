#!/usr/bin/env python3
"""Check that expert e of a qwen3moe GGUF holds the same rows as expert e of the original safetensors model.

    python3 vulkan_gguf_moe_expert_order_check.py --model Qwen3-30B-A3B-Q4_K_M.gguf --safetensors /path/to/Qwen3-30B-A3B

CPU and NumPy only. --safetensors is a model directory or one shard; a directory may hold only some of the
shards its index lists. Each checked expert has to match the same expert and be unlike its neighbour.
"""
import argparse
import json
import mmap
from pathlib import Path
import re
import struct

import numpy as np

# GGUF type -> (name, values per block, bytes per block)
TYPES = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 30: ("BF16", 1, 2), 8: ("Q8_0", 32, 34), 12: ("Q4_K", 256, 144), 14: ("Q6_K", 256, 210)}
SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def half(b):
    return np.ascontiguousarray(b).view("<f2").astype(np.float64)


def bf16(raw):
    return (np.frombuffer(raw, "<u2").astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def dequantize(raw, ty):
    """FP64 values of whole GGUF blocks, decoded independently of the C++ repackers."""
    if ty == 0:
        return np.frombuffer(raw, "<f4").astype(np.float64)
    if ty == 1:
        return np.frombuffer(raw, "<f2").astype(np.float64)
    if ty == 30:
        return bf16(raw)
    b = np.frombuffer(raw, np.uint8).reshape(-1, TYPES[ty][2])
    if ty == 8:
        return (b[:, 2:].view(np.int8) * half(b[:, :2])).ravel()
    if ty == 12:
        d, dm, s = half(b[:, 0:2]), half(b[:, 2:4]), b[:, 4:16]
        sc = np.concatenate([s[:, :4] & 63, (s[:, 8:] & 15) | ((s[:, :4] >> 6) << 4)], 1)
        mn = np.concatenate([s[:, 4:8] & 63, (s[:, 8:] >> 4) | ((s[:, 4:8] >> 6) << 4)], 1)
        qs = b[:, 16:].reshape(-1, 4, 32)
        q = np.stack([qs & 15, qs >> 4], 2).reshape(-1, 8, 32)
        return ((d * sc)[..., None] * q - (dm * mn)[..., None]).ravel()
    if ty == 14:
        ql, qh = b[:, :128].reshape(-1, 2, 1, 64), b[:, 128:192].reshape(-1, 2, 32)
        low = np.concatenate([ql & 15, ql >> 4], 2).reshape(-1, 2, 4, 32)
        high = (qh[:, :, None, :] >> np.array([0, 2, 4, 6], np.uint8)[:, None]) & 3
        q = (low | (high << 4)).reshape(-1, 16, 16).astype(np.float64) - 32
        sc = b[:, 192:208].view(np.int8) * half(b[:, 208:])
        return (q * sc[..., None]).ravel()
    raise ValueError(f"unsupported GGUF type {ty}")


class Gguf:
    def __init__(self, path):
        with open(path, "rb") as f:
            self.map = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        magic, version, nt, nk = struct.unpack_from("<4sIQQ", self.map, 0)
        if magic != b"GGUF" or version != 3:
            raise ValueError("not a GGUF v3 file")
        self.at = 24
        self.meta = {}
        for _ in range(nk):
            key = self.string()
            self.meta[key] = self.value(self.read("I"))
        index = {}
        for _ in range(nt):
            name = self.string()
            ne = [self.read("Q") for _ in range(self.read("I"))]
            index[name] = (tuple(reversed(ne)), self.read("I"), self.read("Q"))  # [E, N, K]
        align = self.meta.get("general.alignment", 32)
        base = (self.at + align - 1) // align * align
        self.tensors = {n: (shape, ty, base + off) for n, (shape, ty, off) in index.items()}

    def read(self, fmt):
        v = struct.unpack_from("<" + fmt, self.map, self.at)[0]
        self.at += struct.calcsize("<" + fmt)
        return v

    def string(self):
        n = self.read("Q")
        self.at += n
        return self.map[self.at - n:self.at].decode("utf-8", "replace")

    def value(self, ty):
        if ty == 8:
            return self.string()
        if ty != 9:
            return self.read(SCALARS[ty])
        et, n = self.read("I"), self.read("Q")
        if et == 8:  # tokenizer tables: skipped
            for _ in range(n):
                self.at += 8 + struct.unpack_from("<Q", self.map, self.at)[0]
        else:
            self.at += n * struct.calcsize("<" + SCALARS[et])
        return None

    def rows(self, name, first=0, count=None):
        """`count` rows from row `first`, counted across experts: row n of expert e is e * N + n."""
        shape, ty, off = self.tensors[name]
        if ty not in TYPES:
            raise ValueError(f"{name}: unsupported GGUF type {ty}")
        _, block, size = TYPES[ty]
        row = shape[-1] // block * size
        total = int(np.prod(shape[:-1]))
        count = total - first if count is None else count
        if first < 0 or count < 0 or first + count > total:
            raise ValueError(f"{name}: rows out of range")
        return dequantize(self.map[off + first * row:off + (first + count) * row], ty).reshape(count, shape[-1])

    def expert(self, name, e, count=None):
        E, N, _ = self.tensors[name][0]
        if not 0 <= e < E:
            raise ValueError(f"{name}: no expert {e}")
        return self.rows(name, e * N, N if count is None else min(count, N))

    def array(self, name):
        return self.rows(name).reshape(self.tensors[name][0])


class Safetensors:
    def __init__(self, path):
        path = Path(path)
        files = sorted(path.glob("*.safetensors")) if path.is_dir() else [path]
        self.tensors = {}
        for f in files:
            with open(f, "rb") as h:
                n = struct.unpack("<Q", h.read(8))[0]
                for name, t in json.loads(h.read(n)).items():
                    if name != "__metadata__":
                        self.tensors[name] = (f, 8 + n, t)

    def locate(self, layer, e, proj):
        """(name, first row, rows) in per-expert, MLX stacked or fused transformers layouts."""
        p = f"model.layers.{layer}.mlp."
        name = f"{p}experts.{e}.{proj}_proj.weight"
        if name in self.tensors:
            return name, 0, self.tensors[name][2]["shape"][0]
        for name in (f"{p}switch_mlp.{proj}_proj.weight", f"{p}experts.{proj}_proj"):
            if name in self.tensors:
                E, N, _ = self.tensors[name][2]["shape"]
                return (name, e * N, N) if e < E else None
        name = f"{p}experts.gate_up_proj"
        if proj != "down" and name in self.tensors:
            E, N, _ = self.tensors[name][2]["shape"]
            return (name, e * N + (N // 2 if proj == "up" else 0), N // 2) if e < E else None
        return None

    def expert(self, layer, e, proj, count=None):
        name, first, rows = self.locate(layer, e, proj)
        f, base, t = self.tensors[name]
        size = {"F32": 4, "F16": 2, "BF16": 2}.get(t["dtype"])
        if not size:
            raise ValueError(f"{name}: {t['dtype']} isn't supported, use BF16, F16 or F32 weights")
        rows = rows if count is None else min(rows, count)
        row = t["shape"][-1] * size
        with open(f, "rb") as h:
            h.seek(base + t["data_offsets"][0] + first * row)
            raw = h.read(rows * row)
        v = bf16(raw) if t["dtype"] == "BF16" else np.frombuffer(raw, "<f4" if size == 4 else "<f2").astype(np.float64)
        return v.reshape(rows, -1)

    def layers(self):
        return sorted({int(m.group(1)) for n in self.tensors for m in [re.match(r"model\.layers\.(\d+)\.mlp\.", n)] if m})


def compare(a, b):
    a, b = a.ravel(), b.ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-300)), float(np.abs(a - b).max())


def check(gguf, st, layer=None, experts=None, rows=64, min_cosine=0.95):
    """Returns the number of comparisons; raises when an expert doesn't match its counterpart best."""
    def present(l):
        E = gguf.tensors.get(f"blk.{l}.ffn_gate_exps.weight", ((0,),))[0][0]
        return [e for e in range(E) if all(st.locate(l, e, p) for p in ("gate", "up", "down"))]
    if layer is None:
        layer = next((l for l in st.layers() if len(present(l)) >= 2), None)
        if layer is None:
            raise RuntimeError("the safetensors files hold fewer than two experts of any layer")
    have = present(layer)
    if len(have) < 2:
        raise RuntimeError(f"the safetensors files hold fewer than two experts of layer {layer}")
    if experts is None:
        experts = sorted({have[0], have[1], have[-1]})
    done = 0
    for e in experts:
        if e not in have:
            raise RuntimeError(f"expert {e} of layer {layer} isn't in the safetensors files")
        other = have[(have.index(e) + 1) % len(have)]
        for proj in ("gate", "up", "down"):
            name = f"blk.{layer}.ffn_{proj}_exps.weight"
            got, want = gguf.expert(name, e, rows), st.expert(layer, e, proj, rows)
            if got.shape != want.shape:
                raise RuntimeError(f"{name}: GGUF rows {got.shape}, safetensors rows {want.shape}")
            same, diff = compare(got, want)
            wrong, wrong_diff = compare(got, st.expert(layer, other, proj, rows))
            per_row = min(compare(x, y)[0] for x, y in zip(got, want))
            kind = TYPES[gguf.tensors[name][1]][0]
            print(f"layer {layer} {proj:4s} {kind} expert {e}: cosine {same:.5f} (worst row {per_row:.5f}), max diff {diff:.4g}; "
                  f"vs expert {other}: cosine {wrong:.5f}, max diff {wrong_diff:.4g}", flush=True)
            if not (same >= min_cosine and per_row >= min_cosine - 0.1 and same - wrong > 0.2):
                raise RuntimeError(f"{name}: expert {e} doesn't match expert {e} of the safetensors model")
            done += 1
    return done


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--model", type=Path, required=True)
    a.add_argument("--safetensors", type=Path, required=True)
    a.add_argument("--layer", type=int)
    a.add_argument("--experts", help="comma-separated; default: first two and last available")
    a.add_argument("--rows", type=int, default=64, help="rows compared per expert")
    a.add_argument("--min-cosine", type=float, default=0.95)
    cfg = a.parse_args()
    experts = [int(x) for x in cfg.experts.split(",")] if cfg.experts else None
    n = check(Gguf(cfg.model), Safetensors(cfg.safetensors), cfg.layer, experts, cfg.rows, cfg.min_cosine)
    print(f"{n}/{n} expert comparisons passed")


if __name__ == "__main__":
    main()

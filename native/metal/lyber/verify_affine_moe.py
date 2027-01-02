"""Compare the native MLX Q4 MoE path with FP32 mlx.core.gather_qmm.

Run without arguments for synthetic cases. Pass one or more converted
safetensors shards to test a real routed layer from each, without creating
another copy of the shard. All projections must be in the same shard.
"""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np


def synthetic(path, fused, e, k, i, bits=4):
    arrays = {}
    projections = {"down_proj": (k, i)}
    if fused:
        projections["gate_up_proj"] = (2*i, k)
    else:
        projections["gate_proj"] = projections["up_proj"] = (i, k)
    for proj, (n, width) in projections.items():
        w = (mx.random.normal((e, n, width)) * width**-0.5).astype(mx.bfloat16)
        triple = mx.quantize(w, group_size=64, bits=bits, mode="affine")
        for name, tensor in zip(("weight", "scales", "biases"), triple):
            arrays[f"synthetic.{proj}.{name}"] = tensor
    mx.save_safetensors(str(path), arrays)


def verify(binary, folder, path, wide=False, requested_prefix=None, boundary=False):
    print(f"Testing {path.name}", flush=True)
    with path.open("rb") as f:
        length = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(length))
        prefix = requested_prefix or next(
            name.removesuffix(".down_proj.weight") for name, meta in header.items()
            if name.endswith(".down_proj.weight") and len(meta["shape"]) == 3
            and meta["dtype"] == "U32"
        )
        fused = f"{prefix}.gate_up_proj.weight" in header
        e, k, _ = header[f"{prefix}.down_proj.weight"]["shape"]
        if wide:
            ids = np.random.default_rng(33).permutation(e).reshape(-1, 8)
        else:
            ids = np.array([[0, e-1, e//2], [e-1, 0, e//2]])
        if boundary: ids=np.resize(ids,(65,ids.shape[1]))
        unique, inverse = np.unique(ids.ravel(), return_inverse=True)

        def projection(proj):
            def selected(suffix):
                meta = header[f"{prefix}.{proj}.{suffix}"]
                start, end = meta["data_offsets"]
                stride = (end - start) // e
                chunk = bytearray()
                for idx in unique:
                    f.seek(8 + length + start + int(idx)*stride)
                    chunk.extend(f.read(stride))
                dtype = {"U32": np.uint32, "BF16": np.uint16}[meta["dtype"]]
                a = mx.array(np.frombuffer(chunk, dtype=dtype).reshape(-1, *meta["shape"][1:]))
                return a if dtype == np.uint32 else a.view(mx.bfloat16)

            return selected("weight"), selected("scales"), selected("biases")

        gate = projection("gate_up_proj" if fused else "gate_proj")
        up = None if fused else projection("up_proj")
        down = projection("down_proj")

    for t, limit in ([(1,0.),(63,0.5),(64,0.5),(65,0.5)] if boundary else [(1,0.),(len(ids),0.5)]):
        routing = mx.array(ids[:t].astype(np.uint32))
        local = mx.array(inverse.reshape(ids.shape)[:t].astype(np.uint32))
        weights = mx.softmax(mx.random.normal(routing.shape), axis=-1)
        x = mx.random.normal((t, k))
        def matmul(values, triple, lhs=None):
            bits=triple[0].shape[-1]*32//(triple[1].shape[-1]*64)
            assert bits in (2,3,4)
            return mx.gather_qmm(values, *triple, lhs_indices=lhs, rhs_indices=local,
                                 group_size=64, bits=bits, mode="affine")[..., 0, :]

        src = mx.arange(t, dtype=mx.uint32)[:, None]
        g = matmul(x[:, None, :], gate, src)
        if fused:
            g, u = mx.split(g, 2, axis=-1)
        else:
            u = matmul(x[:, None, :], up, src)
        if limit:
            u = mx.clip(u, -limit, limit)
            if fused:
                g = mx.minimum(g, limit)
        activated = g * mx.sigmoid(g)
        if limit and not fused:
            activated = mx.minimum(activated, limit)
        y = matmul((activated * u)[..., None, :], down)
        expected = mx.sum(y * weights[..., None], axis=1)
        case = folder / "input.safetensors"
        mx.save_safetensors(str(case), dict(x=x, ids=routing, weights=weights, expected=expected))
        for mode in (("resident", "demand") if boundary else ("resident", "demand", "hot", "l1")):
            for portable in ((0,1) if boundary else (int(t>1),)):
                subprocess.run([binary, path, prefix, case, mode, str(limit), str(portable)], check=True)


def reject_malformed(binary, folder):
    # A wrong dtype or absent bias must fail before dispatch in both paths.
    good = folder / "valid.safetensors"
    bad = folder / "invalid.safetensors"
    synthetic(good, True, 3, 128, 192)
    for suffix in ("scales", "biases", "weight"):
        data = mx.load(str(good))
        key = "synthetic.gate_up_proj." + suffix
        if suffix == "scales":
            data[key] = data[key].astype(mx.float16)
        elif suffix == "biases":
            del data[key]
        else:
            data[key] = data[key][..., :-1]
        mx.save_safetensors(str(bad), data)
        for mode in ("resident", "hot"):
            r = subprocess.run([binary, bad, "synthetic", folder / "input.safetensors", mode, "0", "0"],
                               capture_output=True, text=True)
            if r.returncode != 1 or "MLX affine" not in r.stderr:
                raise RuntimeError(f"invalid {suffix} was not safely rejected in {mode}: {r.stderr}")
            print(f"Rejected invalid {suffix} in {mode}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shards", type=Path, nargs="*")
    parser.add_argument("--binary", type=Path, default=Path(__file__).with_name("test_affine_moe"))
    parser.add_argument("--prefix", help="test a specific layer within each shard")
    args = parser.parse_args()
    mx.random.seed(42)
    print(f"MLX {mx.__version__}", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        if args.shards:
            for path in args.shards:
                if path.name == "dspark.safetensors":
                    subprocess.run([args.binary.resolve(), "--load-dspark", path.parent], check=True)
                verify(args.binary.resolve(), folder, path, requested_prefix=args.prefix)
        else:
            for fused in (True, False):
                for e, k, i in ((40, 128, 192), (3, 1536, 1536) if fused else (3, 4096, 1280)):
                    path = folder / f"synthetic-{fused}-{e}.safetensors"
                    synthetic(path, fused, e, k, i)
                    verify(args.binary.resolve(), folder, path, wide=e == 40)
            reject_malformed(args.binary.resolve(), folder)
            for fused in (True,False):
                for bits in (2,3,4):
                    path=folder/f"boundary-{fused}-{bits}.safetensors"
                    synthetic(path,fused,3,256,256,bits)
                    verify(args.binary.resolve(),folder,path,boundary=True)


if __name__ == "__main__":
    main()
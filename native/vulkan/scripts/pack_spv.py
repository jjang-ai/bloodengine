#!/usr/bin/env python3
"""Compile GLSL 450 compute shaders -> AOT SPIR-V, validate with spirv-val, and emit embedded C++ header."""
import argparse
from pathlib import Path
import struct
import subprocess
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shaders-dir", required=True)
    ap.add_argument("--spv-dir", required=True)
    ap.add_argument("--out-header", required=True)
    ap.add_argument("--glslang", default="glslangValidator")
    ap.add_argument("--spirv-val", default="spirv-val")
    args = ap.parse_args()

    sdir = Path(args.shaders_dir)
    odir = Path(args.spv_dir)
    odir.mkdir(parents=True, exist_ok=True)
    out_h = Path(args.out_header)
    out_h.parent.mkdir(parents=True, exist_ok=True)

    shaders = sorted(sdir.glob("*.comp"))
    if not shaders:
        print(f"No .comp shaders found in {sdir}", file=sys.stderr)
        sys.exit(1)

    lines = [
        "/* Auto-generated AOT SPIR-V bytecode (validated with spirv-val). Do not edit. */",
        "#pragma once",
        "#include <cstddef>",
        "#include <cstdint>",
        "namespace bloodengine::vulkan::spv {",
    ]

    for sh in shaders:
        spv = odir / f"{sh.stem}.spv"
        src = sh.read_text(encoding="utf-8")
        target_env = "vulkan1.2" if "GL_KHR_cooperative_matrix" in src else "vulkan1.1"
        subprocess.run(
            [args.glslang, "-V", "--target-env", target_env, f"-I{sdir}", "-o", str(spv), str(sh)],
            check=True,
        )
        subprocess.run(
            [args.spirv_val, "--target-env", target_env, str(spv)],
            check=True,
        )
        raw = spv.read_bytes()
        assert len(raw) % 4 == 0, f"{spv} size not multiple of 4"
        words = struct.unpack(f"<{len(raw)//4}I", raw)
        ident = f"k_{sh.stem}"
        lines.append(f"static constexpr uint32_t {ident}[] = {{")
        for i in range(0, len(words), 8):
            chunk = ", ".join(f"0x{w:08x}u" for w in words[i : i + 8])
            lines.append(f"    {chunk},")
        lines.append("};")
        lines.append(f"static constexpr size_t {ident}_bytes = sizeof({ident});")

    lines.append("} // namespace bloodengine::vulkan::spv")
    out_h.write_text("\n".join(lines) + "\n")
    print(f"Compiled & spirv-val verified {len(shaders)} compute shaders -> {out_h}")


if __name__ == "__main__":
    main()

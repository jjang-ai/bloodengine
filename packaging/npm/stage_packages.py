#!/usr/bin/env python3
"""
stage_packages.py — Stage root `bloodengine` and `@bloodengine/*` npm packages from release tarballs.
"""

from __future__ import annotations

import argparse
import json
import shutil
import stat
import sys
import tarfile
import tempfile
from pathlib import Path

TARGETS = [
    ("@bloodengine/darwin-arm64", "darwin", "arm64", "darwin-arm64"),
    ("@bloodengine/linux-x64", "linux", "x64", "linux-x86_64-vulkan"),
    ("@bloodengine/linux-arm64", "linux", "arm64", "linux-arm64-vulkan"),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="Release tag, e.g. v0.1.0-beta.2")
    ap.add_argument("--tarballs-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("dist/npm"))
    args = ap.parse_args()

    ver = args.tag.lstrip("v")
    src_root = Path(__file__).resolve().parent / "bloodengine"
    if args.out.exists():
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True, exist_ok=True)

    # 1. Root package
    root_dst = args.out / "bloodengine"
    shutil.copytree(src_root, root_dst)
    pkg = json.loads((root_dst / "package.json").read_text(encoding="utf-8"))
    pkg["version"] = ver
    for name in list(pkg.get("optionalDependencies", {}).keys()):
        pkg["optionalDependencies"][name] = ver
    (root_dst / "package.json").write_text(json.dumps(pkg, indent=2) + "\n", encoding="utf-8")

    # 2. Platform packages
    for npm_name, os_name, cpu_name, slug in TARGETS:
        tb = args.tarballs_dir / f"bloodengine-{args.tag}-{slug}.tar.gz"
        if not tb.is_file():
            print(f"Skipping {npm_name} (missing {tb.name})")
            continue
        dir_name = npm_name.split("/")[-1]
        pdir = args.out / dir_name
        (pdir / "bin").mkdir(parents=True, exist_ok=True)
        (pdir / "lib").mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            with tarfile.open(tb, "r:gz") as tf:
                tf.extractall(tp, filter="data") if sys.version_info >= (3, 12) else tf.extractall(tp)
            for f in tp.rglob("*"):
                if not f.is_file():
                    continue
                if f.name == "bloodengine":
                    dst = pdir / "bin/bloodengine"
                    shutil.copy2(f, dst)
                    dst.chmod(dst.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
                elif f.name.startswith("libbloodengine_"):
                    shutil.copy2(f, pdir / "lib" / f.name)
                elif f.suffix in (".metallib", ".sha256"):
                    (pdir / "metallib").mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, pdir / "metallib" / f.name)

        plat_pkg = {
            "name": npm_name,
            "version": ver,
            "description": f"Native BloodEngine binary for {os_name}/{cpu_name}",
            "license": "MIT",
            "os": [os_name],
            "cpu": [cpu_name],
            "repository": {"type": "git", "url": "git+https://github.com/jjang-ai/bloodengine.git"},
            "files": ["bin", "lib", "metallib"],
        }
        (pdir / "package.json").write_text(json.dumps(plat_pkg, indent=2) + "\n", encoding="utf-8")
        print(f"Staged {npm_name}@{ver}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

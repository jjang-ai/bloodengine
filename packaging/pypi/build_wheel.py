#!/usr/bin/env python3
"""
build_wheel.py — Build a platform-specific PyPI wheel from a BloodEngine release tarball.

Usage:
  python3 packaging/pypi/build_wheel.py --version 0.1.0b2 --tarball dist/bloodengine-v0.1.0-beta.2-darwin-arm64.tar.gz --plat macosx_15_0_arm64 --out dist/wheels
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path


def retag_wheel(whl_path: Path, plat: str) -> Path:
    """Rewrite WHEEL Tag metadata, RECORD digest, and filename for strict PyPI acceptance."""
    new_tag = f"py3-none-{plat}"
    new_path = whl_path.with_name(whl_path.name.replace("py3-none-any.whl", f"{new_tag}.whl"))
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        with zipfile.ZipFile(whl_path, "r") as zin:
            zin.extractall(tdp)
        dist_info = next(tdp.glob("*.dist-info"))
        wheel_meta = dist_info / "WHEEL"
        txt = wheel_meta.read_text(encoding="utf-8")
        txt = re.sub(r"^Tag:\s*.*$", f"Tag: {new_tag}", txt, flags=re.M)
        txt = re.sub(r"^Root-Is-Purelib:\s*.*$", "Root-Is-Purelib: false", txt, flags=re.M)
        wheel_meta.write_text(txt, encoding="utf-8")

        record_file = dist_info / "RECORD"
        rec_lines = []
        for f in sorted(tdp.rglob("*")):
            if not f.is_file():
                continue
            rel = f.relative_to(tdp).as_posix()
            if f == record_file:
                rec_lines.append(f"{rel},,")
            else:
                raw = f.read_bytes()
                digest = base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).rstrip(b"=").decode("ascii")
                rec_lines.append(f"{rel},sha256={digest},{len(raw)}")
        record_file.write_text("\n".join(rec_lines) + "\n", encoding="utf-8")

        with zipfile.ZipFile(new_path, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for f in sorted(tdp.rglob("*")):
                if f.is_file():
                    rel = f.relative_to(tdp).as_posix()
                    zi = zipfile.ZipInfo(rel)
                    mode = f.stat().st_mode
                    if rel.endswith("/_bin/bloodengine") or rel.endswith(".dylib") or rel.endswith(".so"):
                        mode |= 0o755
                    zi.external_attr = (mode & 0xFFFF) << 16
                    zout.writestr(zi, f.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    whl_path.unlink()
    return new_path


def pep440_from_tag(tag: str) -> str:
    t = tag.lstrip("v")
    t = re.sub(r"-beta\.(\d+)", r"b\1", t)
    t = re.sub(r"-alpha\.(\d+)", r"a\1", t)
    t = re.sub(r"-rc\.(\d+)", r"rc\1", t)
    return t


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="Git release tag, e.g. v0.1.0-beta.2")
    ap.add_argument("--tarball", type=Path, default=None, help="Release tarball to bundle (omit for pure-Python fallback wheel)")
    ap.add_argument("--plat", default=None, help="Wheel platform tag, e.g. macosx_15_0_arm64 or manylinux_2_28_x86_64")
    ap.add_argument("--out", type=Path, default=Path("dist/wheels"))
    args = ap.parse_args()

    ver = pep440_from_tag(args.tag)
    src_dir = Path(__file__).resolve().parent
    args.out.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "pkg"
        shutil.copytree(src_dir, stage, ignore=shutil.ignore_patterns("_bin", "build", "dist", "*.egg-info"))

        # Stamp PEP 440 version & default release tag
        pyproj = stage / "pyproject.toml"
        pyproj.write_text(
            re.sub(r'^version\s*=\s*"[^"]+"', f'version = "{ver}"', pyproj.read_text(encoding="utf-8"), flags=re.M),
            encoding="utf-8",
        )
        cli_py = stage / "bloodengine/cli.py"
        txt = cli_py.read_text(encoding="utf-8")
        txt = re.sub(r'^__version__\s*=\s*"[^"]+"', f'__version__ = "{ver}"', txt, flags=re.M)
        txt = re.sub(r'^RELEASE_TAG_DEFAULT\s*=\s*"[^"]+"', f'RELEASE_TAG_DEFAULT = "{args.tag}"', txt, flags=re.M)
        cli_py.write_text(txt, encoding="utf-8")

        if args.tarball:
            bin_dst = stage / "bloodengine/_bin"
            meta_dst = bin_dst / "metallib"
            bin_dst.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory() as ext:
                ext_p = Path(ext)
                with tarfile.open(args.tarball, "r:gz") as tf:
                    tf.extractall(ext_p, filter="data") if sys.version_info >= (3, 12) else tf.extractall(ext_p)
                for p in ext_p.rglob("*"):
                    if not p.is_file():
                        continue
                    if p.name in ("bloodengine", "bloodengine.exe") or p.name.startswith(("libbloodengine_", "bloodengine_")):
                        dst = bin_dst / p.name
                        shutil.copy2(p, dst)
                        if p.name == "bloodengine":
                            dst.chmod(dst.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
                    elif p.suffix in (".metallib", ".sha256"):
                        meta_dst.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(p, meta_dst / p.name)

        subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps", "-w", str(args.out), str(stage)], check=True)

        if args.plat:
            for whl in list(args.out.glob(f"bloodengine-{ver}-py3-none-any.whl")):
                new_whl = retag_wheel(whl, args.plat)
                print(f"Built platform wheel: {new_whl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""BloodEngine CLI wrapper for PyPI (`pip install bloodengine` / `uvx bloodengine`)."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

__version__ = "0.1.0b2"
RELEASE_TAG_DEFAULT = "v0.1.0-beta.2"
REPO = os.environ.get("BLOODENGINE_REPO", "jjang-ai/bloodengine")


def _is_native_executable(path: Path) -> bool:
    """Return True if path begins with ELF, Mach-O, or PE executable magic bytes."""
    try:
        with path.open("rb") as f:
            magic = f.read(4)
    except OSError:
        return False
    return (
        magic.startswith(b"\x7fELF")
        or magic in (b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe", b"\xfe\xed\xfa\xcf", b"\xfe\xed\xfa\xce", b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca")
        or magic.startswith(b"MZ")
    )


def _ensure_executable(path: Path) -> None:
    if platform.system() != "Windows":
        try:
            mode = path.stat().st_mode
            if not (mode & stat.S_IXUSR):
                path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        except OSError:
            pass


def install_home() -> Path:
    return Path(os.environ.get("BLOODENGINE_HOME", str(Path.home() / ".bloodengine")))


def bundled_bin_dir() -> Path:
    return Path(__file__).resolve().parent / "_bin"


# The pip launchers that ran so far, for the program this one starts on Windows.
LAUNCHERS = "BLOODENGINE_PIP_LAUNCHERS"


def _launchers() -> list[str]:
    """On Windows pip's launcher is a real .exe that starts this file. Running one again, this one or that of
    another Python environment on PATH, would go on without end."""
    earlier = os.environ.get(LAUNCHERS, "").split(os.pathsep)
    return [x for x in earlier if x] + [_without_exe(Path(sys.argv[0]).resolve())]


def _without_exe(path: Path) -> str:
    return os.path.normcase(str(path.with_suffix("") if path.suffix.lower() == ".exe" else path))


def find_binary() -> Path | None:
    exe = "bloodengine.exe" if platform.system() == "Windows" else "bloodengine"
    candidates = [
        bundled_bin_dir() / exe,
        install_home() / "bin" / exe,
    ]
    for c in candidates:
        if c.is_file() and _is_native_executable(c):
            _ensure_executable(c)
            return c
    search = os.environ.get("PATH", os.defpath)
    for folder in search.split(os.pathsep) if search else []:
        # An empty entry means the current directory, as in a shell.
        on_path = shutil.which(exe, path=folder or os.curdir)
        if on_path:
            resolved = Path(on_path).resolve()
            if _is_native_executable(resolved) and _without_exe(resolved) not in _launchers():
                return resolved
    return None


def detect_backend() -> str:
    sys_name = platform.system()
    if sys_name == "Darwin":
        return "metal"
    if sys_name == "Linux":
        if shutil.which("nvidia-smi"):
            proc = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                check=False,
            )
            gpus = proc.stdout or ""
            if re.search(r"GB10|DGX Spark", gpus, re.I):
                return "cuda-spark"
            if re.search(r"GB300|B300|B200|RTX PRO [56]000|RTX 50\d0|Blackwell", gpus, re.I):
                return "cuda-blackwell"
        return "vulkan"
    return "vulkan"


def asset_slug_for(backend: str) -> str:
    sys_name = platform.system()
    arch = platform.machine().lower()
    norm_arch = "arm64" if arch in ("arm64", "aarch64") else ("x86_64" if arch in ("x86_64", "amd64") else arch)
    if sys_name == "Darwin" and norm_arch == "arm64":
        return "darwin-arm64"
    if sys_name == "Linux":
        return f"linux-{norm_arch}-{backend}"
    return f"{sys_name.lower()}-{norm_arch}-{backend}"


def resolve_tag(version: str | None) -> str:
    if version and version != "latest":
        return version
    try:
        req = urllib.request.Request(
            f"https://api.github.com/repos/{REPO}/releases?per_page=3",
            headers={"Accept": "application/vnd.github+json", "User-Agent": "bloodengine-pypi"},
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            items = json.loads(resp.read().decode("utf-8"))
            if items and items[0].get("tag_name"):
                return str(items[0]["tag_name"])
    except Exception:
        pass
    return RELEASE_TAG_DEFAULT


USAGE = """Usage: bloodengine install-backend [BACKEND] [VERSION]

Downloads a prebuilt engine into ~/.bloodengine and checks it.

BACKEND: auto (default), metal, vulkan, cuda-spark or cuda-blackwell
VERSION: a release such as v0.1.0-beta.5; the newest one if left out"""


def _no_download_message(tarball: str) -> str:
    how = ("irm https://bloodengine.ai/install.ps1 | iex" if platform.system() == "Windows"
           else "curl -fsSL https://bloodengine.ai/install.sh | sh -s -- --from-source")
    return (f"There is no download named {tarball}.\n"
            f"  Build from source : {how}\n"
            "  Guide             : https://bloodengine.ai/install.md")


def install_backend(backend: str = "auto", version: str | None = None) -> Path:
    """Download and verify the matching GitHub Release tarball into ~/.bloodengine."""
    chosen = detect_backend() if backend == "auto" else backend
    slug = asset_slug_for(chosen)
    tag = resolve_tag(version)
    tarball = f"bloodengine-{tag}-{slug}.tar.gz"
    base_url = f"https://github.com/{REPO}/releases/download/{tag}"
    url = f"{base_url}/{tarball}"

    home = install_home()
    bin_dir = home / "bin"
    lib_dir = home / "lib"
    meta_dir = home / "metallib"
    bin_dir.mkdir(parents=True, exist_ok=True)
    lib_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    print(f"[bloodengine] Downloading {tarball} ({tag})...")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        archive_path = tmp_path / tarball
        try:
            urllib.request.urlretrieve(url, archive_path)
        except urllib.error.URLError as exc:
            if isinstance(exc, urllib.error.HTTPError) and exc.code == 404:
                raise RuntimeError(_no_download_message(tarball)) from exc
            raise RuntimeError(f"Could not download {url}: {exc}\n  Guide: https://bloodengine.ai/install.md") from exc

        # Verify SHA256SUMS.txt if present on release
        try:
            sums_path = tmp_path / "SHA256SUMS.txt"
            urllib.request.urlretrieve(f"{base_url}/SHA256SUMS.txt", sums_path)
            expected = None
            for line in sums_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) == 2 and parts[1].lstrip("*") == tarball:
                    expected = parts[0].lower()
                    break
            if expected:
                actual = hashlib.sha256(archive_path.read_bytes()).hexdigest().lower()
                if actual != expected:
                    raise RuntimeError(f"SHA-256 mismatch for {tarball}: expected {expected}, got {actual}")
                print("[bloodengine] SHA-256 verified.")
        except urllib.error.URLError:
            pass

        with tarfile.open(archive_path, "r:gz") as tf:
            tf.extractall(tmp_path, filter="data") if sys.version_info >= (3, 12) else tf.extractall(tmp_path)

        copied_bin = None
        for p in tmp_path.rglob("*"):
            if not p.is_file():
                continue
            if p.name in ("bloodengine", "bloodengine.exe"):
                dst = bin_dir / p.name
                shutil.copy2(p, dst)
                dst.chmod(dst.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
                copied_bin = dst
            elif p.name.startswith("libbloodengine_") or p.name.startswith("bloodengine_"):
                shutil.copy2(p, lib_dir / p.name)
            elif p.suffix in (".metallib", ".sha256"):
                shutil.copy2(p, meta_dir / p.name)

    if not copied_bin:
        raise RuntimeError(f"Archive {tarball} did not contain a bloodengine executable.")
    print(f"[bloodengine] Installed {chosen} runtime into {home}")
    return copied_bin


def run_doctor() -> int:
    print(f"BloodEngine Python wrapper v{__version__}")
    print(f"Host       : {platform.system()} {platform.machine()}")
    print(f"Backend    : {detect_backend()} (slug: {asset_slug_for(detect_backend())})")
    binary = find_binary()
    print(f"Binary     : {binary or 'not installed yet (run: bloodengine install-backend auto)'}")
    print("Install    : https://bloodengine.ai/install.md")
    print("Contribute : https://bloodengine.ai/contribute.md")
    if binary:
        env = os.environ.copy()
        bundled = bundled_bin_dir()
        if (bundled / "metallib").is_dir():
            env.setdefault("BLOODENGINE_AOT_DIR", str(bundled / "metallib"))
        env[LAUNCHERS] = os.pathsep.join(_launchers())
        return subprocess.call([str(binary), "discover"], env=env)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "install-backend":
        if any(a in ("-h", "--help") for a in args[1:]):
            print(USAGE)
            return 0
        backend = args[1] if len(args) > 1 else "auto"
        ver = args[2] if len(args) > 2 else None
        try:
            install_backend(backend, ver)
            return 0
        except RuntimeError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
    if args and args[0] == "doctor":
        return run_doctor()

    binary = find_binary()
    if not binary:
        print(
            "[bloodengine] Native binary is not installed yet.\n"
            "  Install prebuilt backend : bloodengine install-backend auto\n"
            "  Or follow install guide  : https://bloodengine.ai/install.md",
            file=sys.stderr,
        )
        return 1

    env = os.environ.copy()
    bundled = bundled_bin_dir()
    if bundled.is_dir():
        env.setdefault("BLOODENGINE_AOT_DIR", str(bundled / "metallib"))
    if os.name != "nt":
        for sig in (signal.SIGPIPE, signal.SIGXFSZ):  # Python ignores these, and the engine would inherit that
            signal.signal(sig, signal.SIG_DFL)
        os.execve(str(binary), [str(binary), *args], env)  # become the engine: a stop signal to this process reaches it
    env[LAUNCHERS] = os.pathsep.join(_launchers())
    return subprocess.call([str(binary), *args], env=env)


if __name__ == "__main__":
    raise SystemExit(main())

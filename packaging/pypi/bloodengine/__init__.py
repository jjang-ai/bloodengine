"""BloodEngine Python CLI wrapper, backend installer, and lightweight launcher API."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Sequence

from .cli import find_binary, install_backend, __version__

__all__ = ["__version__", "find_binary", "install_backend", "discover", "serve"]


def discover() -> str:
    """Run `bloodengine discover` and return its text report."""
    binary = find_binary()
    if not binary:
        raise FileNotFoundError(
            "BloodEngine native binary not found. Run `bloodengine install-backend auto` first."
        )
    proc = subprocess.run([str(binary), "discover"], capture_output=True, text=True, check=False)
    return (proc.stdout or "") + (proc.stderr or "")


def serve(
    model: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8080,
    backend: str = "auto",
    extra_args: Sequence[str] = (),
) -> subprocess.Popen[str]:
    """Launch `bloodengine serve` in the background and return the Popen handle."""
    binary = find_binary()
    if not binary:
        raise FileNotFoundError(
            "BloodEngine native binary not found. Run `bloodengine install-backend auto` first."
        )
    cmd = [
        str(binary),
        "serve",
        "--model",
        str(model),
        "--host",
        host,
        "--port",
        str(port),
        "--backend",
        backend,
        *extra_args,
    ]
    return subprocess.Popen(cmd, text=True)

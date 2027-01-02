"""A GGUF file that Spark can't load names the real reason."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from host_loader import build_loader, gguf, load

with TemporaryDirectory() as directory:
    tmp = Path(directory)
    build_loader(tmp)
    path = tmp / "test.gguf"
    for arch in ("gemma4", "gemma3n"):
        gguf(path, arch)
        run = subprocess.run([tmp / "loader", path], capture_output=True, text=True)
        assert run.returncode and f"{arch} GGUF files are not supported yet" in run.stderr, run
        assert "missing" not in run.stderr
    gguf(path, "llama", extra={"blk.0.attn_q": (48, 32)})
    load(tmp, path, "tensor blk.0.attn_q.weight has the shape [32, 48], expected [32, 32]")
    gguf(path, "llama", extra={"blk.2.ffn_up": (32, 200)})
    load(tmp, path, "tensor blk.2.ffn_up.weight has the shape [200, 32], expected [317, 32]")
    gguf(path, "llama")
    load(tmp, path)

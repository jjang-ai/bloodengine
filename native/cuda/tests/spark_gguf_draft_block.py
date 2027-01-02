"""A GGUF file counts its draft blocks in block_count. They aren't layers of the model."""
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory

from host_loader import build_loader, gguf, load

with TemporaryDirectory() as directory:
    tmp = Path(directory)
    build_loader(tmp, 'printf("%u %zu", e->info.num_layers, e->layers.size());')
    path = tmp / "test.gguf"

    def layers(**kwargs):
        gguf(path, "qwen3", **kwargs)
        return [result.stdout for result in load(tmp, path)]

    block = {"blk.6.nextn.enorm": (32,), "blk.6.nextn.eh_proj": (64, 32)}
    two = {**block, "blk.5.nextn.enorm": (32,)}
    key = {"qwen3.nextn_predict_layers": pack("<II", 4, 1)}
    assert layers() == ["7 7"] * 2
    assert layers(extra=block, **key) == ["6 6"] * 2
    assert layers(extra=block) == ["6 6"] * 2  # Some files leave the key out.
    assert layers(extra=two) == ["5 5"] * 2
    assert layers(**{"qwen3.nextn_predict_layers": pack("<II", 4, 0)}) == ["7 7"] * 2

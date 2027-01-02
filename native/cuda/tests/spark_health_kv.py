"""The KV mode exported for /health is the cache the engine really allocated (#285)."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from host_loader import build_loader, gguf, load

FP8, BF16, TQ4 = range(3)

with TemporaryDirectory() as directory:
    tmp = Path(directory)
    build_loader(tmp, 'printf("%u %zu", be_engine_kv_mode(e), e->layers[0].kv_layer_bytes / e->opts.max_seq_len);',
                 setup='opts.kv_mode = atoi(getenv("KV_MODE")); opts.max_seq_len = 137; opts.max_batch_size = 1;')
    path = tmp / "test.gguf"
    size = {FP8: 2 * (32 + 4), BF16: 2 * 64, TQ4: 2 * (16 + 4)}
    for arch, asked, expected in (("qwen2", FP8, BF16), ("qwen2", BF16, BF16), ("qwen2", TQ4, TQ4), ("qwen2moe", FP8, BF16),
                                  ("qwen3", FP8, FP8), ("qwen3", BF16, BF16), ("llama", FP8, FP8), ("llama", TQ4, TQ4)):
        os.environ["KV_MODE"] = str(asked)
        gguf(path, arch)
        for result in load(tmp, path):
            assert [int(v) for v in result.stdout.split()] == [expected, size[expected]], (arch, asked, result.stdout)

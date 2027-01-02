"""Qwen2 and Qwen2.5 get the BF16 chat memory by themselves: with FP8 their answers are garbled (#285)."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from host_loader import build_loader, gguf, load

FP8, BF16, TQ4 = range(3)

with TemporaryDirectory() as directory:
    tmp = Path(directory)
    build_loader(tmp, 'printf("%u %zu", e->opts.kv_mode, e->layers[0].kv_layer_bytes / e->opts.max_seq_len);',
                 setup='opts.kv_mode = atoi(getenv("KV_MODE")); opts.max_seq_len = 137; opts.max_batch_size = 1;')
    path = tmp / "test.gguf"
    # Bytes a token for the keys and values of one 32-wide head, with a scale for each of the two in FP8 and TQ4.
    size = {FP8: 2 * (32 + 4), BF16: 2 * 64, TQ4: 2 * (16 + 4)}
    for arch, asked, expected in (("qwen2", FP8, BF16), ("qwen2", BF16, BF16), ("qwen2", TQ4, TQ4), ("qwen2moe", FP8, BF16),
                                  ("qwen3", FP8, FP8), ("llama", FP8, FP8), ("llama", TQ4, TQ4)):
        os.environ["KV_MODE"] = str(asked)
        gguf(path, arch)
        for result in load(tmp, path):
            assert json.loads("[" + result.stdout.replace(" ", ",") + "]") == [expected, size[expected]], (arch, asked, result.stdout)

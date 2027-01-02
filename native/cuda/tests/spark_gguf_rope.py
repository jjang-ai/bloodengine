"""Check scalar GGUF scaling and compare Llama 3 rotary frequencies with safetensors."""
import json
import math
from pathlib import Path
from struct import pack, unpack
from tempfile import TemporaryDirectory

from host_loader import build_loader, dense, gguf, load, shard


with TemporaryDirectory() as directory:
    tmp = Path(directory)
    build_loader(tmp, """
    for (const auto& layer : e->layers) {
        printf(" %g", layer.rope_scale);
        if (layer.d_rope_inv_freq)
            for (unsigned p = 0; p < e->info.head_dim / 2; ++p)
                printf(" %.9g", layer.d_rope_inv_freq[p]);
    }
    """)
    path = tmp / "test.gguf"

    def check(kind=None, factor=None, expected=1, arch="llama"):
        fields = {}
        if kind:
            fields["llama.rope.scaling.type"] = pack("<IQ", 8, len(kind)) + kind.encode()
        if factor is not None:
            fields["llama.rope.scaling.factor"] = pack("<If", 6, factor)
        gguf(path, arch, **fields)
        for result in load(tmp, path):
            actual = list(map(float, result.stdout.split()))
            assert actual == [expected] * 7, (kind, factor, actual)

    check()
    check("linear")
    check("linear", 0)
    check("linear", -2)
    check("linear", float("inf"))
    check("linear", 2.5, 2.5)
    check("linear", 3, arch="qwen2")
    check("yarn", 3)

    # Match the GGUF fixture's seven one-head layers, odd FFN and tied vocabulary.
    config, weights = dense(7)
    config.update(num_attention_heads=1, rope_theta=500000)
    for name in weights:
        if "self_attn" in name:
            weights[name] = [32, 32]
    shard(tmp / "model.safetensors", weights, value=0)
    base = [config["rope_theta"] ** (-p / 16) for p in range(16)]
    fields = {"llama.rope.freq_base": pack("<If", 6, config["rope_theta"])}

    def f32(x):
        return unpack("<f", pack("<f", x))[0]

    def compare(model, expected):
        for result in load(tmp, model):
            values = [f32(float(s)) for s in result.stdout.split()]
            assert values == ([1] + expected) * 7, (model.name, values[:17], expected)

    # Llama 3.1 and 3.2. Interpolate in cycles per original context (1 to 4).
    for key, factor in (("type", 8), ("rope_type", 32)):
        config["rope_scaling"] = {key: "llama3", "factor": factor, "low_freq_factor": 1,
                                  "high_freq_factor": 4, "original_max_position_embeddings": 8192}
        (tmp / "config.json").write_text(json.dumps(config))
        cycles = [x * 8192 / math.tau for x in base]
        blend = [min(1, max(0, (c - 1) / 3)) for c in cycles]
        ratios = [(1 + (factor - 1) * b) / factor for b in blend]
        expected = [f32(x * r) for x, r in zip(base, ratios)]
        compare(tmp, expected)
        gguf(path, "llama", rope_freqs=[1 / r for r in ratios], **fields)
        compare(path, expected)

    # A nonstandard table checks that the file supplies every divisor.
    factors = list(range(1, 17))
    gguf(path, "llama", rope_freqs=factors, **fields)
    compare(path, [f32(x / d) for x, d in zip(base, factors)])
    fields.update({"llama.rope.scaling.type": pack("<IQ6s", 8, 6, b"linear"),
                   "llama.rope.scaling.factor": pack("<If", 6, 2)})
    gguf(path, "llama", rope_freqs=factors, **fields)
    compare(path, [f32(x / (2 * d)) for x, d in zip(base, factors)])
    for bad in (factors[:-1], factors + [2], factors[:-1] + [0], factors[:-1] + [math.nan]):
        gguf(path, "llama", rope_freqs=bad, **fields)
        for result in load(tmp, path):
            assert list(map(float, result.stdout.split())) == [2] * 7
    gguf(path, "llama", rope_freqs=factors, **fields)
    path.write_bytes(path.read_bytes()[:-1])
    for result in load(tmp, path):
        assert list(map(float, result.stdout.split())) == [2] * 7
    gguf(path, "gemma3", rope_freqs=factors)
    compare(path, [])

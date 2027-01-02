"""Without a named context the engine picks one: 32,768 tokens, less if the model or the free memory holds less."""
import json
import os
from pathlib import Path
from struct import pack
import subprocess
from tempfile import TemporaryDirectory

from host_loader import build_loader, dense, gguf, shard

STUBS = r"""
static FILE* meminfo(const char* path, const char* mode) {
    if (strcmp(path, "/proc/meminfo")) return (fopen)(path, mode);
    FILE* f = tmpfile();
    fprintf(f, "MemFree: 1 kB\nMemAvailable: %s kB\n", getenv("FREE_KB"));
    rewind(f);
    return f;
}
#define fopen(path, mode) meminfo(path, mode)
#undef cudaDeviceGetAttribute
#undef cudaMemGetInfo
#define cudaDeviceGetAttribute(v, a, d) (*(v) = atoi(getenv("SPARK")), cudaSuccess)
#define cudaMemGetInfo(f, t) (*(f) = strtoull(getenv("CARD"), nullptr, 10), *(t) = *(f), cudaSuccess)
"""
SETUP = r"""
    opts.max_seq_len = atoi(getenv("CONTEXT"));
    opts.max_batch_size = 16;
    opts.kv_mode = atoi(getenv("KV"));
"""
CHECK = r"""
    size_t cache = 0;
    for (const auto& L : e->layers) cache += L.kv_layer_bytes;
    const float* rope = e->layers[0].d_rope_inv_freq;
    printf("%u %zu %u %d %g %llu\n", be_engine_context_tokens(e), cache, e->max_m, e->can_graph_decode, rope ? rope[3] : 0.0f,
           static_cast<unsigned long long>(e->prefix_model));
"""

with TemporaryDirectory() as directory:
    tmp = Path(directory)
    build_loader(tmp, CHECK, setup=SETUP, stubs=STUBS)

    def load(path, named=0, free=1 << 40, kv=0, card=None):
        env = dict(os.environ, CONTEXT=str(named), FREE_KB=str(free >> 10), KV=str(kv),
                   SPARK=str(int(card is None)), CARD=str(card or 0), BE_FAST_PAGES="0")
        p = subprocess.run([tmp / "loader", path], env=env, capture_output=True, text=True)
        assert p.returncode == 0, (p.returncode, p.stderr)
        return [float(v) if "." in v or "e" in v else int(v) for v in p.stdout.split()]

    def context(*args, **options):
        return tuple(load(*args, **options)[:2])

    for trained, want in ((None, 32768), (131072, 32768), (4096, 4096), (1024, 1024)):
        path = tmp / f"st{trained}"
        path.mkdir()
        cfg, weights = dense(3)
        if trained:
            cfg["max_position_embeddings"] = trained
        (path / "config.json").write_text(json.dumps(cfg))
        shard(path / "model.safetensors", weights)
        assert context(path)[0] == want, trained
        assert context(path, named=8192)[0] == 8192, trained

    for trained, want in ((None, 32768), (4096, 4096)):
        path = tmp / f"{trained}.gguf"
        gguf(path, "llama", layers=1, **({"llama.context_length": pack("<II", 4, trained)} if trained else {}))
        assert context(path)[0] == want, trained

    path = tmp / "stNone"
    for kv in range(3):
        full = context(path, kv=kv)[1]
        # Exactly enough, then one kB less, a fourth of it, and next to nothing.
        assert context(path, free=2 * full, kv=kv)[0] == 32768
        tokens, cache = context(path, free=2 * full - 1024, kv=kv)
        assert tokens == 32768 - 256 and cache <= full, (kv, tokens)
        tokens, cache = context(path, free=full // 2, kv=kv)
        assert tokens == 8192 and cache == full // 4, (kv, tokens)
        assert context(path, free=1 << 20, kv=kv)[0] == 2048
        # A named context stays, and so does the automatic one when the free memory is unknown.
        assert context(path, named=32768, free=1 << 20, kv=kv)[0] == 32768
        assert context(path, free=0, kv=kv)[0] == 32768
        # On a PC the card's memory counts, not the machine's.
        assert context(path, card=full // 2, kv=kv)[0] == 8192

    # What follows from the context follows the final one: pass size, rotations, recorded steps and the saved prompts' tag.
    for scaling in (None, {"rope_type": "longrope", "short_factor": [1.0] * 16, "long_factor": [3.0] * 16},
                    {"rope_type": "dynamic", "factor": 2.0}):
        path = tmp / (scaling["rope_type"] if scaling else "plain")
        path.mkdir()
        cfg, weights = dense(3)
        if scaling:
            cfg.update(rope_scaling=scaling, original_max_position_embeddings=4096, max_position_embeddings=131072)
        (path / "config.json").write_text(json.dumps(cfg))
        shard(path / "model.safetensors", weights)
        full = context(path)[1]
        for free, tokens in ((1 << 40, 32768), (full // 2, 8192), (full // 4, 4096), (full // 8, 2048), (1 << 20, 2048)):
            auto = load(path, free=free)
            assert auto[0] == tokens and auto == load(path, named=tokens, free=free), (scaling, tokens, auto)
    big, small = (load(tmp / "longrope", named=n) for n in (32768, 4096))
    assert big[5] != small[5] and abs(small[4] / big[4] - 3) < 1e-4, (big, small)
    assert load(tmp / "dynamic", named=8192)[3] == 0 and load(tmp / "dynamic", named=4096)[3] == 1

    dyn = {"llama.context_length": pack("<II", 4, 131072), "llama.rope.scaling.orig_ctx_len": pack("<II", 4, 4096),
           "llama.rope.scaling.type": pack("<IQ", 8, 7) + b"dynamic", "llama.rope.scaling.factor": pack("<If", 6, 2.0)}
    path = tmp / "dynamic.gguf"
    gguf(path, "llama", layers=1, **dyn)
    full = context(path)[1]
    for free, tokens, graph in ((1 << 40, 32768, 0), (full // 4, 4096, 1), (full // 8, 2048, 1)):
        auto = load(path, free=free)
        assert auto[:1] + auto[3:4] == [tokens, graph] and auto[:5] == load(path, named=tokens, free=free)[:5], auto

    # A model trained for less than one pass gets passes of its own size.
    assert load(tmp / "st1024")[2] == load(tmp / "st1024", named=1024)[2] == 1024

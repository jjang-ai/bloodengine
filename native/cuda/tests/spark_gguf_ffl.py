"""FFN-length fallback keys, the dense-layer guard, and array-valued FFL in the Spark GGUF planner."""
from pathlib import Path
from struct import pack, unpack_from
from tempfile import TemporaryDirectory

from host_loader import build_loader, gguf, load

INSPECT = 'printf("FFL %u\\n", e->info.intermediate_size);\n'
ARCH = "qwen35moe"


def drop_kv(path, key, vtype=4, value=317):
    """Remove one scalar KV entry, fix kv_count, and re-align the padding
    between tensor info and tensor data (the engine expects data at
    align32(end of tensor info))."""
    f = path.read_bytes()
    kb = key.encode()
    entry = pack("<Q", len(kb)) + kb + pack("<I", vtype) + pack("<I" if vtype == 4 else "<Q", value)
    assert f.count(entry) == 1, key
    i = f.index(entry)
    magic, ver, nt, nkv = unpack_from("<4sIQQ", f, 0)
    assert magic == b"GGUF" and ver == 3
    widths = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def skip(o, vt):
        if vt == 8:
            (sl,) = unpack_from("<Q", f, o)
            return o + 8 + sl
        if vt == 9:
            et, cnt = unpack_from("<IQ", f, o)
            return o + 12 + cnt * widths[et]
        return o + widths[vt]

    off = 24
    for _ in range(nkv):
        (nlen,) = unpack_from("<Q", f, off)
        off += 8 + nlen
        (vt,) = unpack_from("<I", f, off)
        off += 4
        off = skip(off, vt)
    kv_end = off
    assert 24 <= i < kv_end, "entry must live in the KV section"
    for _ in range(nt):
        (nlen,) = unpack_from("<Q", f, off)
        off += 8 + nlen
        (nd,) = unpack_from("<I", f, off)
        off += 4 + 8 * nd + 4 + 8
    ti_end = off
    data_start = (ti_end + 31) & ~31
    new_ti_end = ti_end - len(entry)
    new_pad = (-new_ti_end) % 32
    out = (f[:16] + pack("<Q", nkv - 1) + f[24:i] + f[i + len(entry):ti_end]
           + bytes(new_pad) + f[data_start:])
    path.write_bytes(out)


def u32(v):
    return pack("<II", 4, v)


with TemporaryDirectory() as directory:
    tmp = Path(directory)
    build_loader(tmp, INSPECT)
    path = tmp / "test.gguf"

    def run(expect=None, error=None, **metadata):
        gguf(path, ARCH, **metadata)
        results = load(tmp, path, error=error)
        if expect is not None:
            assert f"FFL {expect}" in results[0].stdout, results[0].stdout
        return results

    # 1. Generic key wins when present, expert keys ignored for the size.
    run(expect=317, **{ARCH + ".expert_shared_feed_forward_length": u32(64),
                       ARCH + ".expert_feed_forward_length": u32(96)})

    # 2. Generic missing -> shared-expert key used (and reported).
    #    (Value 317 matches the default ffn_gate rows so the guard passes;
    #    the info line proves which key won.)
    gguf(path, ARCH, **{ARCH + ".expert_shared_feed_forward_length": u32(317),
                        ARCH + ".expert_feed_forward_length": u32(96)})
    drop_kv(path, ARCH + ".feed_forward_length")
    results = load(tmp, path)
    assert "FFL 317" in results[0].stdout, results[0].stdout
    assert "using " + ARCH + ".expert_shared_feed_forward_length = 317" in results[0].stderr, results[0].stderr

    # 3. Generic and shared missing -> per-expert key used.
    gguf(path, ARCH, **{ARCH + ".expert_shared_feed_forward_length": u32(317),
                        ARCH + ".expert_feed_forward_length": u32(317)})
    drop_kv(path, ARCH + ".feed_forward_length")
    drop_kv(path, ARCH + ".expert_shared_feed_forward_length")
    results = load(tmp, path)
    assert "FFL 317" in results[0].stdout, results[0].stdout
    assert "using " + ARCH + ".expert_feed_forward_length = 317" in results[0].stderr, results[0].stderr

    # 4. None of the three keys -> refused, naming the generic key.
    gguf(path, ARCH, **{ARCH + ".expert_shared_feed_forward_length": u32(317),
                        ARCH + ".expert_feed_forward_length": u32(317)})
    drop_kv(path, ARCH + ".feed_forward_length")
    drop_kv(path, ARCH + ".expert_shared_feed_forward_length")
    drop_kv(path, ARCH + ".expert_feed_forward_length")
    load(tmp, path, error="invalid " + ARCH + ".feed_forward_length (0)", rc=2)

    # 5. Fallback size disagrees with the dense ffn_gate rows -> refused.
    #    (blk.0.ffn_gate.weight has 317 rows by default; fallback says 64.)
    gguf(path, ARCH, **{ARCH + ".expert_shared_feed_forward_length": u32(64)})
    drop_kv(path, ARCH + ".feed_forward_length")
    load(tmp, path, error="blk.0.ffn_gate.weight has 317 rows but fallback "
                          + ARCH + ".expert_shared_feed_forward_length gives intermediate_size 64", rc=2)

    # 6. Fallback size agrees with the dense ffn_gate rows -> accepted.
    gguf(path, ARCH, **{ARCH + ".expert_shared_feed_forward_length": u32(317)})
    drop_kv(path, ARCH + ".feed_forward_length")
    results = load(tmp, path)
    assert "FFL 317" in results[0].stdout, results[0].stdout

    # 7. feed_forward_length as a per-layer list -> found via the array lookup.
    arr = pack("<IIQ", 9, 4, 3) + pack("<III", 317, 317, 317)  # ARRAY of 3x UINT32
    run(expect=317, **{ARCH + ".feed_forward_length": arr})

    # 8. Array-valued expert key fallback -> first entry used.
    gguf(path, ARCH, **{ARCH + ".expert_shared_feed_forward_length": arr})
    drop_kv(path, ARCH + ".feed_forward_length")
    results = load(tmp, path)
    assert "FFL 317" in results[0].stdout, results[0].stdout
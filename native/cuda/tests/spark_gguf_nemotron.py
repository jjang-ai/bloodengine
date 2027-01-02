"""Spark reads Nemotron GGUF feed-forward widths as scalars or one value per layer (#450)."""
import math
from pathlib import Path
from struct import pack
import subprocess
from tempfile import TemporaryDirectory

from host_loader import build_loader, load


def string(s):
    b = s.encode()
    return pack("<Q", len(b)) + b


def u32(v):
    return pack("<II", 4, v)


def array(values, unsigned=False):
    if unsigned:
        return pack("<IIQ", 9, 4, len(values)) + pack(f"<{len(values)}I", *values)
    return pack("<IIQ", 9, 5, len(values)) + pack(f"<{len(values)}i", *values)


def fixture(path, arch="nemotron_h_moe", width=None, hybrid=True, gated=False, changes=None, **metadata):
    widths = [0, 137, 0, 317] if hybrid else [317, 317, 317, 317]
    fields = {
        "general.architecture": pack("<I", 8) + string(arch),
        arch + ".block_count": u32(len(widths)),
        arch + ".embedding_length": u32(32),
        arch + ".feed_forward_length": array(widths) if width is None else width,
        arch + ".attention.head_count": u32(1),
        arch + ".attention.head_count_kv": array([1, 0, 1, 0]) if hybrid else array([1] * 4),
    }
    tensors = {"token_embd": (32, 137), "output_norm": (32,)}
    moe = hybrid and arch == "nemotron_h_moe"
    if moe:
        fields.update({
            arch + ".expert_count": u32(2),
            arch + ".expert_used_count": u32(1),
            arch + ".expert_feed_forward_length": u32(137),
        })
    for i, w in enumerate(widths):
        p = f"blk.{i}."
        tensors[p + "attn_norm"] = (32,)
        # Supply attention tensors so this fixture can exercise FFN metadata loading.
        for name in ("attn_q", "attn_k", "attn_v", "attn_output"):
            tensors[p + name] = (32, 32)
        if w == 0:
            continue
        tensors[p + "ffn_norm"] = (32,)
        if moe:
            w = 137
            tensors[p + "ffn_gate_inp"] = (32, 2)
            tensors[p + "ffn_up_exps"] = (32, w, 2)
            tensors[p + "ffn_down_exps"] = (w, 32, 2)
            if gated:
                tensors[p + "ffn_gate_exps"] = (32, w, 2)
                tensors[p + "ffn_gate_shexp"] = (32, 271)
                tensors[p + "ffn_up_shexp"] = (32, 271)
                tensors[p + "ffn_down_shexp"] = (271, 32)
                fields[arch + ".expert_shared_feed_forward_length"] = u32(271)
            else:
                tensors[p + "ffn_up_shexp"] = (32, 271)
                tensors[p + "ffn_down_shexp"] = (271, 32)
                fields[arch + ".expert_shared_feed_forward_length"] = u32(271)
        else:
            tensors[p + "ffn_gate"] = (32, w)
            tensors[p + "ffn_up"] = (32, w)
            tensors[p + "ffn_down"] = (w, 32)
    tensors.update(changes or {})
    for key, value in metadata.items():
        full = arch + "." + key
        if value is None:
            fields.pop(full, None)
        else:
            fields[full] = value
    header = pack("<4sIQQ", b"GGUF", 3, len(tensors), len(fields))
    header += b"".join(string(k) + v for k, v in fields.items())
    offset = 0
    data = bytearray()
    for name, dims in tensors.items():
        size = 4 * math.prod(dims)
        header += string(name + ".weight") + pack("<I" + "Q" * len(dims) + "IQ", len(dims), *dims, 0, offset)
        padding = -size % 32
        data.extend(bytes(size + padding))
        offset += size + padding
    path.write_bytes(header + bytes(-len(header) % 32) + data)


with TemporaryDirectory() as directory:
    tmp = Path(directory)
    build_loader(tmp, r"""
    printf("%u", e->info.intermediate_size);
    for (const auto& L : e->layers)
        printf(" %u,%u,%u", L.up_proj.N, L.is_moe ? L.moe_inter_loc : 0u, L.shared_up.N);
    putchar('\n');
    """)
    path = tmp / "test.gguf"

    def ok(expected, **kwargs):
        fixture(path, **kwargs)
        for result in load(tmp, path):
            assert result.stdout.strip() == expected, (kwargs, expected, result.stdout, result.stderr)

    def bad(**kwargs):
        fixture(path, **kwargs)
        for args in ([], ["buffered"]):
            result = subprocess.run([tmp / "loader", path, *args], capture_output=True, text=True)
            assert result.returncode != 0 and "Spark:" in result.stderr, (kwargs, result)
            assert "not supported yet" not in result.stderr, (kwargs, result)

    dense = "317 0,0,0 137,0,0 0,0,0 317,0,0"
    ok(dense, arch="nemotron_h")
    ok(dense, arch="nemotron_h", width=array([0, 137, 0, 317], unsigned=True))

    def unsupported(expected, **kwargs):
        fixture(path, **kwargs)
        for args in ([], ["buffered"]):
            result = subprocess.run([tmp / "loader", path, *args], capture_output=True, text=True)
            assert result.returncode != 0 and expected in result.stderr, (kwargs, result)
            assert "missing" not in result.stderr

    unsupported("nemotron_h_moe GGUF files are not supported yet", width=array([0, 137, 0, 137]))
    mamba = {"blk.0.ssm_in": (32, 64)}
    unsupported("nemotron_h_moe GGUF files are not supported yet", width=array([0, 137, 0, 137]),
                gated=True, changes=mamba)
    unsupported("nemotron_h GGUF files are not supported yet", arch="nemotron_h", changes=mamba)
    unsupported("nemotron_h GGUF files are not supported yet", arch="nemotron_h",
                hybrid=False, width=u32(317), changes=mamba)
    ok("137 0,0,0 0,137,271 0,0,0 0,137,271", width=array([0, 137, 0, 137]), gated=True)
    ok("137 0,0,0 0,137,271 0,0,0 0,137,271", width=array([0, 137, 0, 137]), gated=True,
       expert_feed_forward_length=None)

    uniform = "317 " + " ".join(["317,0,0"] * 4)
    for arch in ("nemotron_h", "nemotron_h_moe", "llama"):
        ok(uniform, arch=arch, hybrid=False, width=u32(317))
    ok(uniform, arch="nemotron_h", hybrid=False, width=array([317] * 4))
    bad(hybrid=False, arch="llama")
    bad(hybrid=False, arch="llama", width=u32(0))

    bad(arch="nemotron_h", width=array([0, 137, 317]))
    bad(arch="nemotron_h", width=array([0, 137, 0, 317, 0]))
    bad(arch="nemotron_h", width=array([]))
    bad(arch="nemotron_h", width=array([0, 0, 0, 0]))
    bad(arch="nemotron_h", width=array([0, -1, 0, 317]))
    bad(arch="nemotron_h", width=array([0, (1 << 24) + 1, 0, 317]))
    bad(arch="nemotron_h", width=pack("<IIQ", 9, 6, 4) + pack("<4f", 0, 137, 0, 317))
    bad(arch="nemotron_h", width=array([0, 0, 0, 317]))
    bad(arch="nemotron_h", changes={"blk.1.ffn_up": (32, 100)})
    bad(width=array([0, 137, 0, 137]), expert_feed_forward_length=u32(0))
    bad(width=array([0, 137, 0, 137]), expert_feed_forward_length=u32(100))
    bad(width=array([0, 137, 0, 137]), expert_shared_feed_forward_length=u32(100))
    bad(width=array([0, 137, 0, 137]), changes={"blk.1.ffn_down_exps": (100, 32, 2)})
    bad(width=array([0, 0, 0, 137]))
    print("Nemotron feed-forward metadata tests passed")


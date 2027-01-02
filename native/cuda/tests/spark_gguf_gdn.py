"""GDN (Gated DeltaNet) hybrid layer with 2 key heads and 4 value heads.

Exercises the Spark GGUF loader's GDN path on the CPU host loader (no GPU):
  * ssm_a stores -exp(A_log); the loader must convert back to
    A_log = log(max(-x, 1e-30)) before the kernels apply exp themselves.
  * GGUF tiles value heads over key heads (value head v pairs with key head
    v % HK); the loader must regroup them into the grouped order the kernels
    expect, grouped[k*G + j] = tiled[k + j*HK] with G = HV/HK.
  * ssm_out value-head columns are regrouped too -- once in plain F32 and
    once as a Q4_K tensor whose 128-column heads are half of a 256-value
    K-quant block, which forces the loader to decode before moving columns.

With HK=2 / HV=4 the regrouping is non-trivial, so a missing sign conversion,
a wrong permutation or split quant scales show up in the printed values.
"""
import math
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory

import host_loader

ARCH = "qwen35"
HK = 2          # <arch>.ssm.group_count    (key heads)
HV = 4          # <arch>.ssm.time_step_rank (value heads)
DK = 8          # <arch>.ssm.state_size     (key head dim)
DV = 8          # state_size                (value head dim)
CONV_K = 4      # <arch>.ssm.conv_kernel
H = 32          # embedding_length

# Q4_K variant: state_size=128 makes each value head 128 columns wide --
# half of a K-quant super-block, so the loader must decode to BF16 first.
DK_Q4K = DV_Q4K = 128
V_DIM_Q4K = HV * DV_Q4K                     # 512 columns -> two blocks per row

CONV_DIM = HK * DK * 2 + HV * DV            # 2*8*2 + 4*8 = 64
V_DIM = HV * DV                             # 4*8 = 32
CONV_DIM_Q4K = HK * DK_Q4K * 2 + HV * DV_Q4K   # 1024

# ssm_a = -exp(A_log); one distinct value per value head so the tiled->grouped
# regrouping is observable in the printed A_LOG values.
SSM_A = [-0.5, -0.6, -0.7, -0.8]

# F32 ssm_out column ramp: column c holds RAMP[c]; after the grouped permutation
# row 0 must read the tiled head v slice at slot(v).
RAMP = [float(100 + c) for c in range(V_DIM)]

# Q4_K head levels: tiled head v gets nibble q_v with uniform scale fields s=16,
# d=1.0 and dmin=0.0 -> decoded value d*s*q = 16*(v+1) per head.
Q4K_LEVEL = [16.0 * (v + 1) for v in range(HV)]

INSPECT = r'''
    {
        auto& l0 = e->layers[0];
        printf("GDN_HK %u\n", l0.gdn_hk);
        printf("GDN_HV %u\n", l0.gdn_hv);
        printf("GDN_A_PTR %d\n", l0.d_gdn_a_log ? 1 : 0);
        if (l0.d_gdn_a_log) {
            for (uint32_t i = 0; i < l0.gdn_hv; ++i)
                printf("A_LOG %.6f\n", static_cast<double>(l0.d_gdn_a_log[i]));
        }
        printf("OUT_NK %u %u\n", l0.gdn_out.N, l0.gdn_out.K);
        if (l0.gdn_out.d_w) {
            const char* odt = (l0.gdn_out.kind == MAT_F32) ? "F32" : "BF16";
            for (uint32_t c = 0; c < l0.gdn_out.K; ++c)
                printf("OUT_COL %.9g\n", static_cast<double>(
                    host_elem_to_f32(static_cast<const uint8_t*>(l0.gdn_out.d_w), odt, c)));
        }
    }
'''


def grouped_slot(v):
    """slot(v) = (v % HK) * (HV // HK) + (v // HK)."""
    return (v % HK) * (HV // HK) + (v // HK)


def expected_a_log():
    """A_log = log(max(-ssm_a, 1e-30)), value heads regrouped tiled->grouped."""
    transformed = [math.log(max(-x, 1e-30)) for x in SSM_A]
    grouped = [0.0] * HV
    for v in range(HV):
        grouped[grouped_slot(v)] = transformed[v]
    return grouped


def expected_out_cols_f32():
    """Regrouped row 0: tiled head v's DV-column slice moves to slot(v)."""
    row = [0.0] * V_DIM
    for v in range(HV):
        s = grouped_slot(v)
        row[s * DV:(s + 1) * DV] = RAMP[v * DV:(v + 1) * DV]
    return row


def expected_out_cols_q4k():
    """Grouped-order Q4_K levels: slot(v) holds Q4K_LEVEL[v]."""
    row = []
    for s in range(HV):
        v = next(t for t in range(HV) if grouped_slot(t) == s)
        row.extend([Q4K_LEVEL[v]] * DV_Q4K)
    return row


def q4k_blocks(levels_per_head, head_width=128, rows=H):
    """Q4_K block bytes decoding to levels_per_head[v] in tiled head v.

    Block layout (EngGgufQ4K): d@0, dmin@2, scales[12]@4, qs[128]@16. Uniform
    scale fields s=16 are encoded by filling every scale byte with 0x50; the
    kernel unpack yields 16 for all eight sub-blocks from that constant. Values
    land per column as the engine's Q4_K GEMV reads them: group grp covers
    columns grp*64..+63, low nibbles of qs[grp*32+l] at +l, high nibbles at
    +32+l. Level -> nibble: q = level / (d*s) = level / 16.
    """
    assert head_width * len(levels_per_head) % 256 == 0
    nibbles = [int(lv // 16) for lv in levels_per_head]
    assert all(0 <= qn <= 15 for qn in nibbles), nibbles
    rows_blob = bytearray()
    n_cols = head_width * len(levels_per_head)
    for _row in range(rows):                       # ssm_out has H rows (full_N = H)
        blk = bytearray()
        for b in range(n_cols // 256):             # two blocks per 512-column row
            qs = bytearray(128)
            for grp in range(4):
                for l in range(32):
                    col_lo = b * 256 + grp * 64 + l
                    col_hi = col_lo + 32
                    qs[grp * 32 + l] = (nibbles[col_lo // head_width] & 15) | \
                                       ((nibbles[col_hi // head_width] & 15) << 4)
            blk += pack("<HH", 0x3C00, 0x0000)     # d=1.0, dmin=0.0 (fp16 bits)
            blk += bytes([0x50]) * 12              # uniform scale fields = 16
            blk += qs
        rows_blob += blk
    return bytes(rows_blob)


def check(result, out_cols_want, nk_want):
    out = result.stdout
    assert "GDN_HK 2" in out, out
    assert "GDN_HV 4" in out, out
    assert "GDN_A_PTR 1" in out, out
    a_logs = [float(ln.split()[1]) for ln in out.splitlines() if ln.startswith("A_LOG")]
    assert len(a_logs) == HV, (a_logs, out)
    for got, exp in zip(a_logs, expected_a_log()):
        assert abs(got - exp) < 1e-5, (got, exp, out)
    assert f"OUT_NK {nk_want[0]} {nk_want[1]}" in out, out
    cols = [float(ln.split()[1]) for ln in out.splitlines() if ln.startswith("OUT_COL")]
    assert len(cols) == nk_want[1], (len(cols), out)
    for got, exp in zip(cols, out_cols_want):      # row 0 carries the permutation
        assert abs(got - exp) < 1e-2, (got, exp, out)


def main():
    with TemporaryDirectory() as directory:
        tmp = Path(directory)
        host_loader.build_loader(tmp, INSPECT)

        layers = 2
        extra, norms, bare = {}, {}, set()
        for i in range(layers):
            p = f"blk.{i}."
            extra[p + "attn_qkv"]    = (H, CONV_DIM)       # [k=H, n=conv_dim]
            extra[p + "attn_gate"]   = (H, V_DIM)          # [k=H, n=v_dim]
            extra[p + "ssm_alpha"]   = (H, HV)             # [k=H, n=hv]
            extra[p + "ssm_beta"]    = (H, HV)             # [k=H, n=hv]
            extra[p + "ssm_out"]     = (V_DIM, H)          # [k=v_dim, n=H]
            extra[p + "ssm_conv1d"]  = (CONV_K, CONV_DIM)  # [conv_k, conv_dim]
            extra[p + "ssm_a"]       = (HV,)               # bare vector
            extra[p + "ssm_dt.bias"] = (HV,)               # bare vector
            extra[p + "ssm_norm"]    = (DV,)
            norms[p + "ssm_a"] = SSM_A                     # distinct per value head
            norms[p + "ssm_out"] = RAMP                    # column ramp, observable after regrouping
            bare.add(p + "ssm_a")                          # loader reads it bare
            bare.add(p + "ssm_dt.bias")

        host_loader.gguf(
            tmp / "gdn.gguf", ARCH,
            layers=layers, extra=extra, norms=norms, bare=bare,
            **{
                f"{ARCH}.ssm.group_count":    pack("<II", 4, HK),
                f"{ARCH}.ssm.time_step_rank": pack("<II", 4, HV),
                f"{ARCH}.ssm.state_size":     pack("<II", 4, DK),
                f"{ARCH}.ssm.conv_kernel":    pack("<II", 4, CONV_K),
            },
        )
        for p in host_loader.load(tmp, tmp / "gdn.gguf"):
            check(p, expected_out_cols_f32(), (H, V_DIM))

        # Second model: state_size=128 and a Q4_K ssm_out whose 128-column heads
        # are half of a K-quant block -> the loader must decode to BF16 before
        # regrouping the value-head columns.
        extra_q, norms_q, bare_q, blobs_q = {}, {}, set(), {}
        for i in range(layers):
            p = f"blk.{i}."
            extra_q[p + "attn_qkv"]    = (H, CONV_DIM_Q4K)
            extra_q[p + "attn_gate"]   = (H, V_DIM_Q4K)
            extra_q[p + "ssm_alpha"]   = (H, HV)
            extra_q[p + "ssm_beta"]    = (H, HV)
            extra_q[p + "ssm_out"]     = (V_DIM_Q4K, H)    # blob below overrides the fill
            extra_q[p + "ssm_conv1d"]  = (CONV_K, CONV_DIM_Q4K)
            extra_q[p + "ssm_a"]       = (HV,)
            extra_q[p + "ssm_dt.bias"] = (HV,)
            extra_q[p + "ssm_norm"]    = (DV_Q4K,)
            norms_q[p + "ssm_a"] = SSM_A
            norms_q[p + "ssm_out"] = RAMP                   # unused: blob bytes take precedence
            bare_q.add(p + "ssm_a")
            bare_q.add(p + "ssm_dt.bias")
            blobs_q[p + "ssm_out"] = q4k_blocks(Q4K_LEVEL)

        host_loader.gguf(
            tmp / "gdn_q4k.gguf", ARCH,
            layers=layers, extra=extra_q, norms=norms_q, bare=bare_q, blobs=blobs_q,
            kinds={f"blk.{i}.ssm_out": 12 for i in range(layers)},   # 12 = GGUF_Q4_K
            **{
                f"{ARCH}.ssm.group_count":    pack("<II", 4, HK),
                f"{ARCH}.ssm.time_step_rank": pack("<II", 4, HV),
                f"{ARCH}.ssm.state_size":     pack("<II", 4, DK_Q4K),
                f"{ARCH}.ssm.conv_kernel":    pack("<II", 4, CONV_K),
            },
        )
        for p in host_loader.load(tmp, tmp / "gdn_q4k.gguf"):
            check(p, expected_out_cols_q4k(), (H, V_DIM_Q4K))

        print("spark_gguf_gdn: OK")


if __name__ == "__main__":
    main()
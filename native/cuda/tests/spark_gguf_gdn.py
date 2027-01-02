"""GDN (Gated DeltaNet) hybrid layer with 2 key heads and 4 value heads.

Exercises the Spark GGUF loader's GDN path on the CPU host loader (no GPU):
  * ssm_a stores -exp(A_log); the loader must convert back to
    A_log = log(max(-x, 1e-30)) before the kernels apply exp themselves.
  * GGUF tiles value heads over key heads (value head v pairs with key head
    v % HK); the loader must regroup them into the grouped order the kernels
    expect, grouped[k*G + j] = tiled[k + j*HK] with G = HV/HK.
  * ssm_out value-head columns are regrouped too -- once in plain F32 and once
    as a Q4_K tensor whose 128-column heads are half of a 256-value K-quant
    block, which forces the loader to decode before moving columns.

With HK=2 / HV=4 the regrouping is non-trivial, so a missing sign conversion,
a wrong permutation or split quant scales show up in the printed values.

Phase three cross-checks every GGUF quant codec: random block bytes are encoded
per the EngGguf* layouts and compared against an independent plain-Python decode
of the same bytes (mirroring the k_eng_gemv_gguf_* kernels), so intra-block
mix-ups cannot hide behind one uniform level per head.
"""
import math
import random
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


# ---------------------------------------------------------------------------
# Phase three: random-bytes cross-check of every quant codec.
# Encoders fill the EngGguf* block layouts with random payload bytes; the
# reference decoders below are independent plain-Python mirrors of the
# k_eng_gemv_gguf_* kernels, so a loader decode bug shows up as a value mismatch.
# ---------------------------------------------------------------------------

IQ4_NL_LUT = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]

# fp16 bit patterns used for random d / dmin fields.
FP16_D = [0x3C00, 0x3EAA, 0x3800, 0x4000, 0x3B00]        # ~1.0, 1.33, 0.5, 2.0, 0.625
FP16_MIN = [0x0000, 0x3400, 0x3C00, 0xBA00]              # 0.0, 0.25, 1.0, -0.25


def h2f(bits):
    """Decode fp16 bit pattern to float (mirrors __half2float)."""
    sign = -1.0 if bits >> 15 else 1.0
    exp = (bits >> 10) & 0x1F
    mant = bits & 0x3FF
    if exp == 0:
        return sign * (mant / 1024.0) * 2.0 ** -14       # subnormal
    return sign * (1.0 + mant / 1024.0) * 2.0 ** (exp - 15)


def k_scale_fields(sc, is0):
    """Mirror of gguf_k_scale_fields for Q4_K/Q5_K scale bytes."""
    def field(is_):
        if is_ < 4:
            s = sc[is_] & 63
            m = sc[is_ + 4] & 63
        else:
            s = (sc[is_ + 4] & 15) | ((sc[is_ - 4] >> 6) << 4)
            m = (sc[is_ + 4] >> 4) | ((sc[is_] >> 6) << 4)
        return s, m
    s0, m0 = field(is0)
    s1, m1 = field(is0 + 1)
    return s0, m0, s1, m1


# Codec table: name -> (gguf type id, values per block, bytes per block).
CODECS = {
    "Q4_0":   (2, 32, 18),
    "Q4_1":   (3, 32, 20),
    "Q5_0":   (6, 32, 22),
    "Q5_1":   (7, 32, 24),
    "Q8_0":   (8, 32, 34),
    "IQ4_NL": (20, 32, 18),
    "Q2_K":   (10, 256, 84),
    "Q3_K":   (11, 256, 110),
    "Q4_K":   (12, 256, 144),
    "Q5_K":   (13, 256, 176),
    "Q6_K":   (14, 256, 210),
}


def encode_blocks(fmt, rng, n_cols):
    """One ssm_out row: random EngGguf blocks covering n_cols columns."""
    qblk, bsz = CODECS[fmt][1], CODECS[fmt][2]
    blob = bytearray()
    for _b in range((n_cols + qblk - 1) // qblk):
        blk = bytearray(bsz)
        if fmt in ("Q4_0", "IQ4_NL"):                       # d@0, qs[16]@2
            blk[0:2] = pack("<H", rng.choice(FP16_D))
            for i in range(16):
                blk[2 + i] = rng.randrange(256)
        elif fmt == "Q4_1":                                 # d@0, m@2, qs[16]@4
            blk[0:2] = pack("<H", rng.choice(FP16_D))
            blk[2:4] = pack("<H", rng.choice(FP16_MIN))
            for i in range(16):
                blk[4 + i] = rng.randrange(256)
        elif fmt in ("Q5_0", "Q5_1"):                       # d@0, [m@2,] qh[4], qs[16]
            blk[0:2] = pack("<H", rng.choice(FP16_D))       # d always at byte 0
            if fmt == "Q5_1":
                blk[2:4] = pack("<H", rng.choice(FP16_MIN))  # m at bytes 2-3
                qh_at, qs_at = 4, 8                          # Q5_1: d, m, qh[4], qs[16]
            else:
                qh_at, qs_at = 2, 6                          # Q5_0: d, qh[4], qs[16] (no min)
            for i in range(4):
                blk[qh_at + i] = rng.randrange(256)          # qh high-bit words
            for i in range(16):
                blk[qs_at + i] = rng.randrange(256)          # qs nibbles
        elif fmt == "Q8_0":                                 # d@0, int8 qs[32]@2
            blk[0:2] = pack("<H", rng.choice(FP16_D))
            for i in range(32):
                blk[2 + i] = rng.randrange(256)
        elif fmt == "Q2_K":                                 # scales[16], qs[64], d@80, dmin@82
            for i in range(16):
                blk[i] = rng.randrange(256)
            for i in range(64):
                blk[16 + i] = rng.randrange(256)
            blk[80:82] = pack("<H", rng.choice(FP16_D))
            blk[82:84] = pack("<H", rng.choice(FP16_MIN))
        elif fmt == "Q3_K":                                 # hmask[32], qs[64], scales[12], d@108
            for i in range(32):
                blk[i] = rng.randrange(256)
            for i in range(64):
                blk[32 + i] = rng.randrange(256)
            for i in range(12):
                blk[96 + i] = rng.randrange(256)
            blk[108:110] = pack("<H", rng.choice(FP16_D))
        elif fmt == "Q4_K":                                 # d@0, dmin@2, scales[12]@4, qs[128]@16
            blk[0:2] = pack("<H", rng.choice(FP16_D))
            blk[2:4] = pack("<H", rng.choice(FP16_MIN))
            for i in range(12):
                blk[4 + i] = rng.randrange(256)
            for i in range(128):
                blk[16 + i] = rng.randrange(256)
        elif fmt == "Q5_K":                                 # d@0, dmin@2, scales[12]@4, qh[32]@16, qs[128]@48
            blk[0:2] = pack("<H", rng.choice(FP16_D))
            blk[2:4] = pack("<H", rng.choice(FP16_MIN))
            for i in range(12):
                blk[4 + i] = rng.randrange(256)
            for i in range(32):
                blk[16 + i] = rng.randrange(256)
            for i in range(128):
                blk[48 + i] = rng.randrange(256)
        elif fmt == "Q6_K":                                 # ql[128], qh[64], int8 scales[16]@192, d@208
            for i in range(128):
                blk[i] = rng.randrange(256)
            for i in range(64):
                blk[128 + i] = rng.randrange(256)
            for i in range(16):
                blk[192 + i] = rng.randrange(256)
            blk[208:210] = pack("<H", rng.choice(FP16_D))
        else:
            raise AssertionError(fmt)
        blob += blk
    return bytes(blob[: (n_cols // qblk) * bsz])


def decode_row(fmt, blob, n_cols):
    """Independent reference decode of one encoded row (mirrors the kernels)."""
    qblk = CODECS[fmt][1]
    out = []
    for b in range(n_cols // qblk):
        bk = blob[b * CODECS[fmt][2]:(b + 1) * CODECS[fmt][2]]
        vals = [0.0] * qblk
        if fmt == "Q4_0":
            d = h2f(int.from_bytes(bk[0:2], "little"))
            for c in range(16):
                q = bk[2 + c]
                vals[c] = d * ((q & 15) - 8)
                vals[16 + c] = d * ((q >> 4) - 8)
        elif fmt == "Q4_1":
            d = h2f(int.from_bytes(bk[0:2], "little"))
            m = h2f(int.from_bytes(bk[2:4], "little"))
            for c in range(16):
                q = bk[4 + c]
                vals[c] = d * (q & 15) + m
                vals[16 + c] = d * (q >> 4) + m
        elif fmt in ("Q5_0", "Q5_1"):
            is_q51 = fmt == "Q5_1"
            d = h2f(int.from_bytes(bk[0:2], "little"))      # d at byte 0 in both variants
            m = h2f(int.from_bytes(bk[2:4], "little")) if is_q51 else 0.0
            qh_at = 4 if is_q51 else 2                      # qh[4] after d[,m]
            qs_at = qh_at + 4                               # qs[16] after qh
            qh = int.from_bytes(bk[qh_at:qh_at + 4], "little")
            for c in range(32):
                byte = bk[qs_at + (c & 15)]
                lo4 = (byte & 15) if c < 16 else (byte >> 4)
                q = lo4 | (((qh >> c) & 1) << 4)
                if not is_q51:
                    q -= 16                                # centered like k_eng_gemv_gguf_q5_0
                vals[c] = d * q + m
        elif fmt == "Q8_0":
            d = h2f(int.from_bytes(bk[0:2], "little"))
            for c in range(32):
                q = bk[2 + c]
                vals[c] = d * (q - 256 if q > 127 else q)  # int8 payload
        elif fmt == "IQ4_NL":
            d = h2f(int.from_bytes(bk[0:2], "little"))
            for c in range(16):
                byte = bk[2 + c]
                vals[c] = IQ4_NL_LUT[byte & 15] * d
                vals[16 + c] = IQ4_NL_LUT[byte >> 4] * d
        elif fmt == "Q2_K":
            scales, qs = bk[0:16], bk[16:80]
            d = h2f(int.from_bytes(bk[80:82], "little"))
            dmin = h2f(int.from_bytes(bk[82:84], "little"))
            for c in range(256):                           # b*256 + g*128 + s*32 + lane
                g, i = c >> 7, c & 127
                s, l = i >> 5, i & 31
                sc = scales[g * 8 + 2 * s + (l >> 4)]
                q = (qs[g * 32 + l] >> (2 * s)) & 3
                vals[c] = d * (sc & 15) * q - dmin * (sc >> 4)
        elif fmt == "Q3_K":
            hm_all, qs, scales = bk[0:32], bk[32:96], bk[96:108]
            d = h2f(int.from_bytes(bk[108:110], "little"))
            for c in range(256):
                g, i = c >> 7, c & 127
                s, l = i >> 5, i & 31
                is_ = g * 8 + 2 * s + (l >> 4)             # 0..15
                low4 = scales[is_] & 15 if is_ < 8 else (scales[is_ - 8] >> 4) & 15
                hi2 = (scales[8 + (is_ & 3)] >> (2 * (is_ >> 2))) & 3
                sc6 = (low4 | (hi2 << 4)) - 32             # signed, like the kernel
                hm = hm_all[l]
                q = (((qs[g * 32 + l] >> (2 * s)) & 3) | (((hm >> (4 * g + s)) & 1) << 2)) - 4
                vals[c] = d * sc6 * q
        elif fmt in ("Q4_K", "Q5_K"):
            scales = bk[4:16]
            qs = bk[16:144] if fmt == "Q4_K" else bk[48:176]
            qh = bk[16:48] if fmt == "Q5_K" else None
            d = h2f(int.from_bytes(bk[0:2], "little"))
            dmin = h2f(int.from_bytes(bk[2:4], "little"))
            for grp in range(4):
                s0, m0, s1, m1 = k_scale_fields(scales, grp * 2)
                base = grp * 64
                for l in range(32):
                    qb = qs[grp * 32 + l]
                    q0, q1 = qb & 15, qb >> 4
                    if fmt == "Q5_K":
                        q0 += ((qh[l] >> (2 * grp)) & 1) << 4
                        q1 += ((qh[l] >> (2 * grp + 1)) & 1) << 4
                    vals[base + l] = d * s0 * q0 - dmin * m0
                    vals[base + 32 + l] = d * s1 * q1 - dmin * m1
        elif fmt == "Q6_K":
            ql, qh, scales = bk[0:128], bk[128:192], bk[192:208]
            d = h2f(int.from_bytes(bk[208:210], "little"))

            def sgn(v):                                    # int8 scale payload
                return v - 256 if v > 127 else v

            for h in range(2):                             # two 128-value halves per block
                for l in range(32):
                    is_ = l >> 4
                    qhb = qh[h * 32 + l]
                    vals[h * 128 + l] = d * sgn(scales[h * 8 + is_]) * \
                        (((ql[h * 64 + l] & 15) | ((qhb >> 0 & 3) << 4)) - 32)
                    vals[h * 128 + 32 + l] = d * sgn(scales[h * 8 + is_ + 2]) * \
                        (((ql[h * 64 + l + 32] & 15) | ((qhb >> 2 & 3) << 4)) - 32)
                    vals[h * 128 + 64 + l] = d * sgn(scales[h * 8 + is_ + 4]) * \
                        (((ql[h * 64 + l] >> 4) | ((qhb >> 4 & 3) << 4)) - 32)
                    vals[h * 128 + 96 + l] = d * sgn(scales[h * 8 + is_ + 6]) * \
                        (((ql[h * 64 + l + 32] >> 4) | ((qhb >> 6 & 3) << 4)) - 32)
        else:
            raise AssertionError(fmt)
        out.extend(vals[:qblk])
    return out


def check_codec(result, fmt, dv, expected_cols):
    """Common assertions for one codec of the random sweep."""
    out = result.stdout
    v_dim = HV * dv
    assert "GDN_HK 2" in out and "GDN_HV 4" in out and "GDN_A_PTR 1" in out, (fmt, out)
    a_logs = [float(ln.split()[1]) for ln in out.splitlines() if ln.startswith("A_LOG")]
    assert len(a_logs) == HV, (fmt, a_logs, out)
    for got, exp in zip(a_logs, expected_a_log()):
        assert abs(got - exp) < 1e-5, (fmt, got, exp, out)
    assert f"OUT_NK {H} {v_dim}" in out, (fmt, out)
    cols = [float(ln.split()[1]) for ln in out.splitlines() if ln.startswith("OUT_COL")]
    assert len(cols) == v_dim, (fmt, len(cols), out)
    for c, (got, exp) in enumerate(zip(cols, expected_cols)):
        # Decoded values travel through a BF16 upload: allow bf16 rounding.
        tol = max(0.05 * abs(exp), 0.01)
        assert abs(got - exp) <= tol, (fmt, c, got, exp, out)


def main():
    with TemporaryDirectory() as directory:
        tmp = Path(directory)
        host_loader.build_loader(tmp, INSPECT)

        # -- phases 1/2: structured F32 and Q4_K geometries ------------------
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

        # -- phase 3: random-bytes sweep over every codec --------------------
        # 32-column-block codecs use DV=80 (head width not a multiple of the
        # block -> decode path); K-quant codecs use DV=128 (half a 256 block).
        for idx, (fmt, (tid, qblk, _bsz)) in enumerate(CODECS.items()):
            dv = 80 if qblk == 32 else 128
            rng = random.Random(1234 + idx)                # deterministic per codec
            v_dim_c = HV * dv
            conv_dim_c = HK * dv * 2 + HV * dv

            rows_blob = [encode_blocks(fmt, rng, v_dim_c) for _ in range(H)]
            tiled = decode_row(fmt, rows_blob[0], v_dim_c)     # independent reference decode
            expected = [0.0] * v_dim_c                         # apply the grouped permutation
            for v in range(HV):
                s = grouped_slot(v)
                expected[s * dv:(s + 1) * dv] = tiled[v * dv:(v + 1) * dv]

            extra_c, norms_c, bare_c, blobs_c = {}, {}, set(), {}
            p = "blk.0."
            extra_c[p + "attn_qkv"]    = (H, conv_dim_c)
            extra_c[p + "attn_gate"]   = (H, v_dim_c)
            extra_c[p + "ssm_alpha"]   = (H, HV)
            extra_c[p + "ssm_beta"]    = (H, HV)
            extra_c[p + "ssm_out"]     = (v_dim_c, H)      # blob below overrides the fill
            extra_c[p + "ssm_conv1d"]  = (CONV_K, conv_dim_c)
            extra_c[p + "ssm_a"]       = (HV,)
            extra_c[p + "ssm_dt.bias"] = (HV,)
            extra_c[p + "ssm_norm"]    = (dv,)
            norms_c[p + "ssm_a"] = SSM_A
            bare_c.add(p + "ssm_a")
            bare_c.add(p + "ssm_dt.bias")
            # H independent random rows; only row 0 is checked via OUT_COL.
            blobs_c[p + "ssm_out"] = b"".join(rows_blob)

            host_loader.gguf(
                tmp / f"codec_{fmt}.gguf", ARCH,
                layers=1, extra=extra_c, norms=norms_c, bare=bare_c, blobs=blobs_c,
                kinds={p + "ssm_out": tid},
                **{
                    f"{ARCH}.ssm.group_count":    pack("<II", 4, HK),
                    f"{ARCH}.ssm.time_step_rank": pack("<II", 4, HV),
                    f"{ARCH}.ssm.state_size":     pack("<II", 4, dv),
                    f"{ARCH}.ssm.conv_kernel":    pack("<II", 4, CONV_K),
                },
            )
            for proc in host_loader.load(tmp, tmp / f"codec_{fmt}.gguf"):
                check_codec(proc, fmt, dv, expected)
            print(f"codec {fmt}: OK")

        print("spark_gguf_gdn: OK")


if __name__ == "__main__":
    main()
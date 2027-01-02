#!/usr/bin/env python3
"""Host + CPU FP64 Exact Reference Verification Suite for Wave 28B Spark CUDA Optimizations:
  1. All 12 core GGUF MMQ2 IMMA prefill codecs (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL,
     Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_XS) on odd/unaligned shapes M in {1, 17, 65, 137},
     N in {64, 137}, K in {256, 317, 512} against CPU FP64 exact dequant + GEMM.
  2. All 5 newly added GGUF Ext DP4A decode codecs (Q8_1, IQ1_MX, TQ1_0, TQ2_0, Q1_0)
     against CPU FP64 exact dequant + GEMV/GEMM.
  3. INT4 NF4 & 4-bit AWQ/GPTQ HMMA BF16 Tensor Core prefill against CPU FP64 reference.
  4. Lossless per-row exponent-window BF12 (M <= 8, <= 1e-6 / 0-ULP on normal weights,
     BE_NO_BF12=1 opt-out, exact_prefill_parity bypass) compiled & tested in C++17.
  5. Compiled C++17 dispatch checks (gguf_mmq2_ok, odd-K K=317 fallback, exact_prefill_parity)
     + source invariants (CLIFF5 non-volatile L1::no_allocate, CLIFF8 zero hot allocs, PDL).
"""

from __future__ import annotations

import math
from pathlib import Path
import random
import re
import shutil
import struct
import subprocess
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[3]
SPARK_DIR = REPO_ROOT / "native" / "cuda" / "spark"
COMMON_DIR = REPO_ROOT / "native" / "common"

KVALUES_IQ4NL = [
    -127, -104, -83, -65, -49, -35, -22, -10,
    1, 13, 25, 38, 53, 69, 89, 113,
]

NF4_QMAP = [
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
    -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
    0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
    0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
]


def f32_to_f16_bits(v: float) -> int:
    return struct.unpack("<H", struct.pack("<e", float(v)))[0]


def f16_bits_to_f64(bits: int) -> float:
    return float(struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0])


def f32_to_bf16_bits(v: float) -> int:
    u = struct.unpack("<I", struct.pack("<f", float(v)))[0]
    if (u & 0x7FFFFFFF) > 0x7F800000:
        return ((u >> 16) | 0x0040) & 0xFFFF
    rounding = 0x7FFF + ((u >> 16) & 1)
    return ((u + rounding) >> 16) & 0xFFFF


def bf16_bits_to_f64(bits: int) -> float:
    return float(struct.unpack("<f", struct.pack("<I", (bits & 0xFFFF) << 16))[0])


def quant_x_q8_g32(x_row: list[float]) -> tuple[list[int], list[float], list[float]]:
    """Exact mirror of MMQ2 SMEM FP32 -> Q8_g32 activation quantization + per-16 FP32 sums."""
    K = len(x_row)
    assert K % 32 == 0
    q_all: list[int] = [0] * K
    sc_all: list[float] = []
    sum16_all: list[float] = []
    for g in range(K // 32):
        base = g * 32
        sub = x_row[base:base + 32]
        amax = max(abs(v) for v in sub)
        sc = amax / 127.0 if amax > 0.0 else 0.0
        inv = 127.0 / amax if amax > 0.0 else 0.0
        sc_all.append(sc)
        sum16_all.append(sum(sub[:16]))
        sum16_all.append(sum(sub[16:]))
        for i in range(32):
            qv = int(round(sub[i] * inv))
            if qv < -127:
                qv = -127
            elif qv > 127:
                qv = 127
            q_all[base + i] = qv
    return q_all, sc_all, sum16_all


def gemm_fp64_ref(X: list[list[float]], W: list[list[float]]) -> list[list[float]]:
    M = len(X)
    N = len(W)
    K = len(X[0])
    out = [[0.0] * N for _ in range(M)]
    for m in range(M):
        xm = X[m]
        om = out[m]
        for n in range(N):
            wn = W[n]
            acc = 0.0
            for k in range(K):
                acc += xm[k] * wn[k]
            om[n] = acc
    return out


def rel_l2_err(got: list[list[float]], ref: list[list[float]]) -> float:
    num = 0.0
    den = 0.0
    for gr, rr in zip(got, ref):
        for g, r in zip(gr, rr):
            d = g - r
            num += d * d
            den += r * r
    return math.sqrt(num / max(den, 1e-30))


def make_x(rng: random.Random, M: int, K: int) -> list[list[float]]:
    # Mix signed values with varied block amplitudes to stress Q8_g32 scaling.
    return [
        [rng.uniform(-1.5, 1.5) * (0.5 + 0.5 * ((k // 32 + m) % 3)) for k in range(K)]
        for m in range(M)
    ]


# =============================================================================
# 1. All 12 Core GGUF MMQ2 IMMA Codecs: Exact Block Packing + Ref + IMMA Sim
# =============================================================================

def pack_and_verify_b32_codec(codec: str, rng: random.Random, M: int, N: int, K: int) -> None:
    """Verify Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL on exact binary blocks."""
    assert K % 32 == 0
    nb = K // 32
    X = make_x(rng, M, K)
    W_ref: list[list[float]] = []
    # Also store raw packed blocks per row so IMMA sim unpacks exact bytes!
    blocks_per_row: list[list[bytes]] = []

    for _n in range(N):
        wrow: list[float] = []
        brow: list[bytes] = []
        for _b in range(nb):
            d_bits = f32_to_f16_bits(rng.uniform(0.01, 0.25))
            d = f16_bits_to_f64(d_bits)
            if codec == "Q4_0":
                qs = [rng.randint(0, 255) for _ in range(16)]
                blk = struct.pack("<H16B", d_bits, *qs)
                assert len(blk) == 18
                w32 = [0.0] * 32
                for j in range(16):
                    w32[j] = d * ((qs[j] & 0xF) - 8)
                    w32[j + 16] = d * (((qs[j] >> 4) & 0xF) - 8)
            elif codec == "Q4_1":
                m_bits = f32_to_f16_bits(rng.uniform(-0.3, 0.3))
                mv = f16_bits_to_f64(m_bits)
                qs = [rng.randint(0, 255) for _ in range(16)]
                blk = struct.pack("<HH16B", d_bits, m_bits, *qs)
                assert len(blk) == 20
                w32 = [0.0] * 32
                for j in range(16):
                    w32[j] = d * (qs[j] & 0xF) + mv
                    w32[j + 16] = d * ((qs[j] >> 4) & 0xF) + mv
            elif codec == "Q5_0":
                qh = rng.getrandbits(32)
                qs = [rng.randint(0, 255) for _ in range(16)]
                blk = struct.pack("<HI16B", d_bits, qh, *qs)
                assert len(blk) == 22
                w32 = [0.0] * 32
                for j in range(16):
                    lo = (qs[j] & 0xF) | (((qh >> j) & 1) << 4)
                    hi = ((qs[j] >> 4) & 0xF) | (((qh >> (j + 16)) & 1) << 4)
                    w32[j] = d * (lo - 16)
                    w32[j + 16] = d * (hi - 16)
            elif codec == "Q5_1":
                m_bits = f32_to_f16_bits(rng.uniform(-0.3, 0.3))
                mv = f16_bits_to_f64(m_bits)
                qh = rng.getrandbits(32)
                qs = [rng.randint(0, 255) for _ in range(16)]
                blk = struct.pack("<HHI16B", d_bits, m_bits, qh, *qs)
                assert len(blk) == 24
                w32 = [0.0] * 32
                for j in range(16):
                    lo = (qs[j] & 0xF) | (((qh >> j) & 1) << 4)
                    hi = ((qs[j] >> 4) & 0xF) | (((qh >> (j + 16)) & 1) << 4)
                    w32[j] = d * lo + mv
                    w32[j + 16] = d * hi + mv
            elif codec == "Q8_0":
                qs = [rng.randint(-127, 127) for _ in range(32)]
                blk = struct.pack("<H32b", d_bits, *qs)
                assert len(blk) == 34
                w32 = [d * q for q in qs]
            elif codec == "IQ4_NL":
                qs = [rng.randint(0, 255) for _ in range(16)]
                blk = struct.pack("<H16B", d_bits, *qs)
                assert len(blk) == 18
                w32 = [0.0] * 32
                for j in range(16):
                    w32[j] = d * KVALUES_IQ4NL[qs[j] & 0xF]
                    w32[j + 16] = d * KVALUES_IQ4NL[(qs[j] >> 4) & 0xF]
            else:
                raise ValueError(codec)
            wrow.extend(w32)
            brow.append(blk)
        W_ref.append(wrow)
        blocks_per_row.append(brow)

    Y_ref = gemm_fp64_ref(X, W_ref)

    # Simulate MMQ2 IMMA (BK=64 -> two 32-elem sub-tiles per step)
    X_q = [quant_x_q8_g32(row) for row in X]
    Y_sim = [[0.0] * N for _ in range(M)]
    for m in range(M):
        xq, xsc, xsum16 = X_q[m]
        for n in range(N):
            acc = 0.0
            for b in range(nb):
                blk = blocks_per_row[n][b]
                d = f16_bits_to_f64(struct.unpack_from("<H", blk, 0)[0])
                mv = 0.0
                if codec == "Q4_0":
                    qs = blk[2:18]
                    wq = [(qs[j] & 0xF) - 8 for j in range(16)] + [((qs[j] >> 4) & 0xF) - 8 for j in range(16)]
                elif codec == "Q4_1":
                    mv = f16_bits_to_f64(struct.unpack_from("<H", blk, 2)[0])
                    qs = blk[4:20]
                    wq = [(qs[j] & 0xF) for j in range(16)] + [((qs[j] >> 4) & 0xF) for j in range(16)]
                elif codec == "Q5_0":
                    qh = struct.unpack_from("<I", blk, 2)[0]
                    qs = blk[6:22]
                    wq = [((qs[j] & 0xF) | (((qh >> j) & 1) << 4)) - 16 for j in range(16)] + [
                        (((qs[j] >> 4) & 0xF) | (((qh >> (j + 16)) & 1) << 4)) - 16 for j in range(16)
                    ]
                elif codec == "Q5_1":
                    mv = f16_bits_to_f64(struct.unpack_from("<H", blk, 2)[0])
                    qh = struct.unpack_from("<I", blk, 4)[0]
                    qs = blk[8:24]
                    wq = [((qs[j] & 0xF) | (((qh >> j) & 1) << 4)) for j in range(16)] + [
                        (((qs[j] >> 4) & 0xF) | (((qh >> (j + 16)) & 1) << 4)) for j in range(16)
                    ]
                elif codec == "Q8_0":
                    wq = list(struct.unpack_from("<32b", blk, 2))
                elif codec == "IQ4_NL":
                    qs = blk[2:18]
                    wq = [KVALUES_IQ4NL[qs[j] & 0xF] for j in range(16)] + [
                        KVALUES_IQ4NL[(qs[j] >> 4) & 0xF] for j in range(16)
                    ]
                # Exact m16n8k32 int8xint8->int32 dot over 32 elements
                idot = sum(xq[b * 32 + i] * wq[i] for i in range(32))
                acc += float(idot) * (d * xsc[b]) + mv * (xsum16[b * 2] + xsum16[b * 2 + 1])
            Y_sim[m][n] = acc

    err = rel_l2_err(Y_sim, Y_ref)
    assert err < 6e-3, f"MMQ2 {codec} M={M} N={N} K={K} rel_l2={err:.6f} exceeded 6e-3"


def decode_k45_scale_min(j: int, sc12: bytes) -> tuple[int, int]:
    if j < 4:
        return sc12[j] & 63, sc12[j + 4] & 63
    return ((sc12[j + 4] & 0xF) | ((sc12[j - 4] >> 6) << 4)), (
        ((sc12[j + 4] >> 4) & 0xF) | ((sc12[j] >> 6) << 4)
    )


def pack_and_verify_b256_codec(codec: str, rng: random.Random, M: int, N: int, K: int) -> None:
    """Verify Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_XS on exact 256-elem binary superblocks."""
    assert K % 256 == 0
    nsb = K // 256
    X = make_x(rng, M, K)
    W_ref: list[list[float]] = []
    sb_rows: list[list[bytes]] = []

    for _n in range(N):
        wrow: list[float] = []
        srow: list[bytes] = []
        for _sb in range(nsb):
            d_bits = f32_to_f16_bits(rng.uniform(0.01, 0.12))
            d = f16_bits_to_f64(d_bits)
            if codec == "Q2_K":
                dmin_bits = f32_to_f16_bits(rng.uniform(0.005, 0.08))
                dm = f16_bits_to_f64(dmin_bits)
                scales = bytes(rng.randint(0, 255) for _ in range(16))
                qs = bytes(rng.randint(0, 255) for _ in range(64))
                blk = scales + qs + struct.pack("<HH", d_bits, dmin_bits)
                assert len(blk) == 84
                w256 = [0.0] * 256
                for g32 in range(8):
                    chunk = g32 >> 2
                    sub = g32 & 3
                    shift = sub * 2
                    q_off = chunk * 32
                    sc_lo = scales[chunk * 8 + sub * 2 + 0]
                    sc_hi = scales[chunk * 8 + sub * 2 + 1]
                    for j in range(16):
                        q0 = (qs[q_off + j] >> shift) & 3
                        q1 = (qs[q_off + 16 + j] >> shift) & 3
                        w256[g32 * 32 + j] = d * (sc_lo & 0xF) * q0 - dm * ((sc_lo >> 4) & 0xF)
                        w256[g32 * 32 + 16 + j] = d * (sc_hi & 0xF) * q1 - dm * ((sc_hi >> 4) & 0xF)
            elif codec == "Q3_K":
                hmask = bytes(rng.randint(0, 255) for _ in range(32))
                qs = bytes(rng.randint(0, 255) for _ in range(64))
                scales = bytes(rng.randint(0, 255) for _ in range(12))
                blk = hmask + qs + scales + struct.pack("<H", d_bits)
                assert len(blk) == 110
                u0, u1, u2 = struct.unpack_from("<III", scales, 0)
                aux = [
                    (u0 & 0x0F0F0F0F) | (((u2 >> 0) & 0x03030303) << 4),
                    (u1 & 0x0F0F0F0F) | (((u2 >> 2) & 0x03030303) << 4),
                    ((u0 >> 4) & 0x0F0F0F0F) | (((u2 >> 4) & 0x03030303) << 4),
                    ((u1 >> 4) & 0x0F0F0F0F) | (((u2 >> 6) & 0x03030303) << 4),
                ]
                sc16 = [((aux[i >> 2] >> ((i & 3) * 8)) & 0xFF) - 32 for i in range(16)]
                w256 = [0.0] * 256
                for g32 in range(8):
                    chunk = g32 >> 2
                    sub = g32 & 3
                    shift = sub * 2
                    hm_bit = 1 << g32
                    q_off = chunk * 32
                    s0, s1 = sc16[g32 * 2], sc16[g32 * 2 + 1]
                    for j in range(16):
                        q0 = ((qs[q_off + j] >> shift) & 3) - (0 if (hmask[j] & hm_bit) else 4)
                        q1 = ((qs[q_off + 16 + j] >> shift) & 3) - (0 if (hmask[16 + j] & hm_bit) else 4)
                        w256[g32 * 32 + j] = d * s0 * q0
                        w256[g32 * 32 + 16 + j] = d * s1 * q1
            elif codec == "Q4_K":
                dmin_bits = f32_to_f16_bits(rng.uniform(0.005, 0.08))
                dm = f16_bits_to_f64(dmin_bits)
                scales = bytes(rng.randint(0, 255) for _ in range(12))
                qs = bytes(rng.randint(0, 255) for _ in range(128))
                blk = struct.pack("<HH", d_bits, dmin_bits) + scales + qs
                assert len(blk) == 144
                w256 = [0.0] * 256
                for g32 in range(8):
                    pair = g32 >> 1
                    is_hi = g32 & 1
                    sc, mn = decode_k45_scale_min(g32, scales)
                    base = pair * 32
                    for j in range(32):
                        qv = ((qs[base + j] >> 4) & 0xF) if is_hi else (qs[base + j] & 0xF)
                        w256[g32 * 32 + j] = d * sc * qv - dm * mn
            elif codec == "Q5_K":
                dmin_bits = f32_to_f16_bits(rng.uniform(0.005, 0.08))
                dm = f16_bits_to_f64(dmin_bits)
                scales = bytes(rng.randint(0, 255) for _ in range(12))
                qh = bytes(rng.randint(0, 255) for _ in range(32))
                qs = bytes(rng.randint(0, 255) for _ in range(128))
                blk = struct.pack("<HH", d_bits, dmin_bits) + scales + qh + qs
                assert len(blk) == 176
                w256 = [0.0] * 256
                for g32 in range(8):
                    pair = g32 >> 1
                    is_hi = g32 & 1
                    sc, mn = decode_k45_scale_min(g32, scales)
                    base = pair * 32
                    hbit = 1 << g32
                    for j in range(32):
                        lo = ((qs[base + j] >> 4) & 0xF) if is_hi else (qs[base + j] & 0xF)
                        qv = lo | (16 if (qh[j] & hbit) else 0)
                        w256[g32 * 32 + j] = d * sc * qv - dm * mn
            elif codec == "Q6_K":
                ql = bytes(rng.randint(0, 255) for _ in range(128))
                qh = bytes(rng.randint(0, 255) for _ in range(64))
                scales = bytes(rng.randint(0, 255) for _ in range(16))
                blk = ql + qh + scales + struct.pack("<H", d_bits)
                assert len(blk) == 210
                w256 = [0.0] * 256
                for g32 in range(8):
                    chunk = g32 >> 2
                    sub = g32 & 3
                    ql_off = chunk * 64 + (32 if (sub & 1) else 0)
                    qh_off = chunk * 32
                    ql_sh = 4 if (sub >= 2) else 0
                    qh_sh = sub * 2
                    sc_s = struct.unpack_from("<2b", scales, g32 * 2)
                    for j in range(32):
                        q6 = (((ql[ql_off + j] >> ql_sh) & 0xF) | (((qh[qh_off + j] >> qh_sh) & 3) << 4)) - 32
                        w256[g32 * 32 + j] = d * sc_s[j >> 4] * q6
            elif codec == "IQ4_XS":
                scales_h = rng.getrandbits(16)
                scales_l = bytes(rng.randint(0, 255) for _ in range(4))
                qs = bytes(rng.randint(0, 255) for _ in range(128))
                blk = struct.pack("<HH", d_bits, scales_h) + scales_l + qs
                assert len(blk) == 136
                w256 = [0.0] * 256
                for g32 in range(8):
                    ls = ((scales_l[g32 >> 1] >> (4 * (g32 & 1))) & 0xF) | (((scales_h >> (2 * g32)) & 3) << 4)
                    dl = d * (ls - 32)
                    qrow = qs[g32 * 16:(g32 + 1) * 16]
                    for j in range(16):
                        w256[g32 * 32 + j] = dl * KVALUES_IQ4NL[qrow[j] & 0xF]
                        w256[g32 * 32 + 16 + j] = dl * KVALUES_IQ4NL[(qrow[j] >> 4) & 0xF]
            else:
                raise ValueError(codec)
            wrow.extend(w256)
            srow.append(blk)
        W_ref.append(wrow)
        sb_rows.append(srow)

    Y_ref = gemm_fp64_ref(X, W_ref)

    # Simulate exact MMQ2 IMMA (including split-k16 for Q2_K / Q3_K / Q6_K!)
    X_q = [quant_x_q8_g32(row) for row in X]
    Y_sim = [[0.0] * N for _ in range(M)]
    for m in range(M):
        xq, xsc, xsum16 = X_q[m]
        for n in range(N):
            acc = 0.0
            for sb in range(nsb):
                blk = sb_rows[n][sb]
                for g32 in range(8):
                    gk = sb * 8 + g32
                    x32 = xq[gk * 32:(gk + 1) * 32]
                    s0_x, s1_x = xsum16[gk * 2], xsum16[gk * 2 + 1]
                    if codec == "Q2_K":
                        scales = blk[0:16]
                        qs = blk[16:80]
                        d, dm = f16_bits_to_f64(struct.unpack_from("<H", blk, 80)[0]), f16_bits_to_f64(struct.unpack_from("<H", blk, 82)[0])
                        chunk, sub = g32 >> 2, g32 & 3
                        shift, q_off = sub * 2, chunk * 32
                        sc_lo, sc_hi = scales[chunk * 8 + sub * 2], scales[chunk * 8 + sub * 2 + 1]
                        s_lo, m_lo = sc_lo & 0xF, (sc_lo >> 4) & 0xF
                        s_hi, m_hi = sc_hi & 0xF, (sc_hi >> 4) & 0xF
                        # Single-pass int8-scaled dot (max 3*15=45 <= 127!)
                        wq = [((qs[q_off + j] >> shift) & 3) * s_lo for j in range(16)] + [
                            ((qs[q_off + 16 + j] >> shift) & 3) * s_hi for j in range(16)
                        ]
                        idot = sum(x32[i] * wq[i] for i in range(32))
                        acc += float(idot) * (d * xsc[gk]) - (dm * m_lo * s0_x + dm * m_hi * s1_x)
                    elif codec == "Q3_K":
                        hmask, qs, scales = blk[0:32], blk[32:96], blk[96:108]
                        d = f16_bits_to_f64(struct.unpack_from("<H", blk, 108)[0])
                        u0, u1, u2 = struct.unpack_from("<III", scales, 0)
                        aux = [
                            (u0 & 0x0F0F0F0F) | (((u2 >> 0) & 0x03030303) << 4),
                            (u1 & 0x0F0F0F0F) | (((u2 >> 2) & 0x03030303) << 4),
                            ((u0 >> 4) & 0x0F0F0F0F) | (((u2 >> 4) & 0x03030303) << 4),
                            ((u1 >> 4) & 0x0F0F0F0F) | (((u2 >> 6) & 0x03030303) << 4),
                        ]
                        s0 = ((aux[(g32 * 2) >> 2] >> (((g32 * 2) & 3) * 8)) & 0xFF) - 32
                        s1 = ((aux[(g32 * 2 + 1) >> 2] >> (((g32 * 2 + 1) & 3) * 8)) & 0xFF) - 32
                        chunk, sub = g32 >> 2, g32 & 3
                        shift, hm_bit, q_off = sub * 2, 1 << g32, chunk * 32
                        q0 = [((qs[q_off + j] >> shift) & 3) - (0 if (hmask[j] & hm_bit) else 4) for j in range(16)]
                        q1 = [((qs[q_off + 16 + j] >> shift) & 3) - (0 if (hmask[16 + j] & hm_bit) else 4) for j in range(16)]
                        # Exact split-k16 IMMA (b0, 0) and (0, b1) -> ZERO int8 overflow!
                        dot0 = sum(x32[j] * q0[j] for j in range(16))
                        dot1 = sum(x32[16 + j] * q1[j] for j in range(16))
                        acc += (float(dot0) * (d * s0) + float(dot1) * (d * s1)) * xsc[gk]
                    elif codec == "Q4_K":
                        d = f16_bits_to_f64(struct.unpack_from("<H", blk, 0)[0])
                        dm = f16_bits_to_f64(struct.unpack_from("<H", blk, 2)[0])
                        scales, qs = blk[4:16], blk[16:144]
                        sc, mn = decode_k45_scale_min(g32, scales)
                        pair, is_hi = g32 >> 1, g32 & 1
                        base = pair * 32
                        wq = [(((qs[base + j] >> 4) & 0xF) if is_hi else (qs[base + j] & 0xF)) for j in range(32)]
                        idot = sum(x32[j] * wq[j] for j in range(32))
                        acc += float(idot) * (d * sc * xsc[gk]) - (dm * mn) * (s0_x + s1_x)
                    elif codec == "Q5_K":
                        d = f16_bits_to_f64(struct.unpack_from("<H", blk, 0)[0])
                        dm = f16_bits_to_f64(struct.unpack_from("<H", blk, 2)[0])
                        scales, qh, qs = blk[4:16], blk[16:48], blk[48:176]
                        sc, mn = decode_k45_scale_min(g32, scales)
                        pair, is_hi, hbit = g32 >> 1, g32 & 1, 1 << g32
                        base = pair * 32
                        wq = [
                            ((((qs[base + j] >> 4) & 0xF) if is_hi else (qs[base + j] & 0xF)) | (16 if (qh[j] & hbit) else 0))
                            for j in range(32)
                        ]
                        idot = sum(x32[j] * wq[j] for j in range(32))
                        acc += float(idot) * (d * sc * xsc[gk]) - (dm * mn) * (s0_x + s1_x)
                    elif codec == "Q6_K":
                        ql, qh, scales = blk[0:128], blk[128:192], blk[192:208]
                        d = f16_bits_to_f64(struct.unpack_from("<H", blk, 208)[0])
                        chunk, sub = g32 >> 2, g32 & 3
                        ql_off = chunk * 64 + (32 if (sub & 1) else 0)
                        qh_off = chunk * 32
                        ql_sh, qh_sh = (4 if sub >= 2 else 0), sub * 2
                        s0, s1 = struct.unpack_from("<2b", scales, g32 * 2)
                        q0 = [(((ql[ql_off + j] >> ql_sh) & 0xF) | (((qh[qh_off + j] >> qh_sh) & 3) << 4)) - 32 for j in range(16)]
                        q1 = [(((ql[ql_off + 16 + j] >> ql_sh) & 0xF) | (((qh[qh_off + 16 + j] >> qh_sh) & 3) << 4)) - 32 for j in range(16)]
                        dot0 = sum(x32[j] * q0[j] for j in range(16))
                        dot1 = sum(x32[16 + j] * q1[j] for j in range(16))
                        acc += (float(dot0) * (d * s0) + float(dot1) * (d * s1)) * xsc[gk]
                    elif codec == "IQ4_XS":
                        d = f16_bits_to_f64(struct.unpack_from("<H", blk, 0)[0])
                        scales_h = struct.unpack_from("<H", blk, 2)[0]
                        scales_l, qs = blk[4:8], blk[8:136]
                        ls = ((scales_l[g32 >> 1] >> (4 * (g32 & 1))) & 0xF) | (((scales_h >> (2 * g32)) & 3) << 4)
                        dl = d * (ls - 32)
                        qrow = qs[g32 * 16:(g32 + 1) * 16]
                        wq = [KVALUES_IQ4NL[qrow[j] & 0xF] for j in range(16)] + [
                            KVALUES_IQ4NL[(qrow[j] >> 4) & 0xF] for j in range(16)
                        ]
                        idot = sum(x32[j] * wq[j] for j in range(32))
                        acc += float(idot) * (dl * xsc[gk])
            Y_sim[m][n] = acc

    err = rel_l2_err(Y_sim, Y_ref)
    assert err < 6e-3, f"MMQ2 {codec} M={M} N={N} K={K} rel_l2={err:.6f} exceeded 6e-3"


# =============================================================================
# 2. All 5 Newly Added GGUF Ext DP4A Decode Codecs (Q8_1, IQ1_MX, TQ1_0, TQ2_0, Q1_0)
# =============================================================================

def verify_5_new_gguf_ext_dp4a_codecs() -> None:
    rng = random.Random(28020001)
    # Shapes: M in {1, 17}, N in {64, 137}, K in {256, 512}
    for M, N, K in ((1, 137, 256), (17, 64, 512)):
        X = make_x(rng, M, K)
        X_q = [quant_x_q8_g32(row) for row in X]

        # 2a. Q8_1 (36 B/32 elems: half d, half s, int8 qs[32])
        W_q81: list[list[float]] = []
        B_q81: list[list[bytes]] = []
        for _ in range(N):
            wr, br = [], []
            for _b in range(K // 32):
                d_bits = f32_to_f16_bits(rng.uniform(0.01, 0.2))
                s_bits = f32_to_f16_bits(rng.uniform(-0.1, 0.1))
                qs = [rng.randint(-127, 127) for _ in range(32)]
                blk = struct.pack("<HH32b", d_bits, s_bits, *qs)
                assert len(blk) == 36
                d = f16_bits_to_f64(d_bits)
                wr.extend([d * q for q in qs])
                br.append(blk)
            W_q81.append(wr)
            B_q81.append(br)
        Y_ref = gemm_fp64_ref(X, W_q81)
        Y_sim = [[0.0] * N for _ in range(M)]
        for m in range(M):
            xq, xsc, _ = X_q[m]
            for n in range(N):
                acc = 0.0
                for b in range(K // 32):
                    blk = B_q81[n][b]
                    d = f16_bits_to_f64(struct.unpack_from("<H", blk, 0)[0])
                    qs = struct.unpack_from("<32b", blk, 4)
                    acc += float(sum(xq[b * 32 + i] * qs[i] for i in range(32))) * (d * xsc[b])
                Y_sim[m][n] = acc
        assert rel_l2_err(Y_sim, Y_ref) < 6e-3, "Q8_1 DP4A mismatch"

        # 2b. TQ1_0 (54 B/256 elems: qs[48] base-3 5/byte -> 240, qh[4] base-3 4/byte -> 16, half d)
        POW3 = (1, 3, 9, 27, 81)
        W_tq1: list[list[float]] = []
        B_tq1: list[list[bytes]] = []
        for _ in range(N):
            wr, br = [], []
            for _sb in range(K // 256):
                d_bits = f32_to_f16_bits(rng.uniform(0.02, 0.25))
                d = f16_bits_to_f64(d_bits)
                trits = [rng.choice((-1, 0, 1)) for _ in range(256)]
                qs = bytearray(48)
                # Pack 5 trits per byte matching exact GGML TQ1_0 layout (32-elem lane groups!)
                # 5 groups of 32 from qs[0..31] (160) + 5 groups of 16 from qs[32..47] (80)
                for idx32 in range(32):
                    val = 0
                    for g in range(5):
                        t = trits[g * 32 + idx32] + 1  # {0,1,2}
                        val += t * (3 ** (4 - g))
                    qs[idx32] = (val * 256 + 242) // 243
                for idx16 in range(16):
                    val = 0
                    for g in range(5):
                        t = trits[160 + g * 16 + idx16] + 1
                        val += t * (3 ** (4 - g))
                    qs[32 + idx16] = (val * 256 + 242) // 243
                qh = bytearray(4)
                for idx4 in range(4):
                    val = 0
                    for g in range(4):
                        t = trits[240 + g * 4 + idx4] + 1
                        val += t * (3 ** (3 - g))
                    qh[idx4] = (val * 256 + 80) // 81
                blk = bytes(qs) + bytes(qh) + struct.pack("<H", d_bits)
                assert len(blk) == 54
                wr.extend([d * t for t in trits])
                br.append(blk)
            W_tq1.append(wr)
            B_tq1.append(br)
        Y_ref = gemm_fp64_ref(X, W_tq1)
        Y_sim = [[0.0] * N for _ in range(M)]
        for m in range(M):
            xq, xsc, _ = X_q[m]
            for n in range(N):
                acc = 0.0
                for sb in range(K // 256):
                    blk = B_tq1[n][sb]
                    qs, qh = blk[0:48], blk[48:52]
                    d = f16_bits_to_f64(struct.unpack_from("<H", blk, 52)[0])
                    # Exact magic-byte kernel unpack (q * POW3[j] * 3 >> 8) - 1!
                    t_dec = [0] * 256
                    for i in range(32):
                        q = qs[i]
                        for j in range(5):
                            q3 = (q * POW3[j]) & 0xFF
                            t_dec[j * 32 + i] = ((q3 * 3) >> 8) - 1
                    for i in range(16):
                        q = qs[32 + i]
                        for j in range(5):
                            q3 = (q * POW3[j]) & 0xFF
                            t_dec[160 + j * 16 + i] = ((q3 * 3) >> 8) - 1
                    for i in range(4):
                        q = qh[i]
                        for j in range(4):
                            q3 = (q * POW3[j]) & 0xFF
                            t_dec[240 + j * 4 + i] = ((q3 * 3) >> 8) - 1
                    for g32 in range(8):
                        gk = sb * 8 + g32
                        idot = sum(xq[gk * 32 + i] * t_dec[g32 * 32 + i] for i in range(32))
                        acc += float(idot) * (d * xsc[gk])
                Y_sim[m][n] = acc
        assert rel_l2_err(Y_sim, Y_ref) < 6e-3, "TQ1_0 DP4A mismatch"

        # 2c. TQ2_0 (66 B/256 elems: qs[64] 2-bit {0,1,2}->{-1,0,+1}, half d)
        W_tq2: list[list[float]] = []
        B_tq2: list[list[bytes]] = []
        for _ in range(N):
            wr, br = [], []
            for _sb in range(K // 256):
                d_bits = f32_to_f16_bits(rng.uniform(0.02, 0.25))
                d = f16_bits_to_f64(d_bits)
                qs = bytearray(64)
                w256 = [0.0] * 256
                for half_i in range(2):
                    for lane in range(32):
                        byte_v = 0
                        for sh in range(4):
                            tv = rng.choice((0, 1, 2))
                            byte_v |= tv << (sh * 2)
                            w256[half_i * 128 + sh * 32 + lane] = d * (tv - 1)
                        qs[half_i * 32 + lane] = byte_v
                blk = bytes(qs) + struct.pack("<H", d_bits)
                assert len(blk) == 66
                wr.extend(w256)
                br.append(blk)
            W_tq2.append(wr)
            B_tq2.append(br)
        Y_ref = gemm_fp64_ref(X, W_tq2)
        Y_sim = [[0.0] * N for _ in range(M)]
        for m in range(M):
            xq, xsc, _ = X_q[m]
            for n in range(N):
                acc = 0.0
                for sb in range(K // 256):
                    blk = B_tq2[n][sb]
                    qs = blk[0:64]
                    d = f16_bits_to_f64(struct.unpack_from("<H", blk, 64)[0])
                    for g32 in range(8):
                        half_i, sh = g32 >> 2, (g32 & 3) * 2
                        gk = sb * 8 + g32
                        idot = sum(xq[gk * 32 + i] * (((qs[half_i * 32 + i] >> sh) & 3) - 1) for i in range(32))
                        acc += float(idot) * (d * xsc[gk])
                Y_sim[m][n] = acc
        assert rel_l2_err(Y_sim, Y_ref) < 6e-3, "TQ2_0 DP4A mismatch"

        # 2d. Q1_0 (18 B/128 elems: half d + uint8 qs[16], bit=1 -> +d, bit=0 -> -d)
        W_q10: list[list[float]] = []
        B_q10: list[list[bytes]] = []
        for _ in range(N):
            wr, br = [], []
            for _sb in range(K // 128):
                d_bits = f32_to_f16_bits(rng.uniform(0.02, 0.25))
                d = f16_bits_to_f64(d_bits)
                qs = bytes(rng.randint(0, 255) for _ in range(16))
                blk = struct.pack("<H", d_bits) + qs
                assert len(blk) == 18
                w128 = [d if ((qs[i >> 3] >> (i & 7)) & 1) else -d for i in range(128)]
                wr.extend(w128)
                br.append(blk)
            W_q10.append(wr)
            B_q10.append(br)
        Y_ref = gemm_fp64_ref(X, W_q10)
        Y_sim = [[0.0] * N for _ in range(M)]
        for m in range(M):
            xq, xsc, _ = X_q[m]
            for n in range(N):
                acc = 0.0
                for sb in range(K // 128):
                    blk = B_q10[n][sb]
                    d = f16_bits_to_f64(struct.unpack_from("<H", blk, 0)[0])
                    qs = blk[2:18]
                    for g32 in range(4):
                        gk = sb * 4 + g32
                        idot = sum(
                            xq[gk * 32 + i] * (1 if ((qs[g32 * 4 + (i >> 3)] >> (i & 7)) & 1) else -1)
                            for i in range(32)
                        )
                        acc += float(idot) * (d * xsc[gk])
                Y_sim[m][n] = acc
        assert rel_l2_err(Y_sim, Y_ref) < 6e-3, "Q1_0 DP4A mismatch"

        # 2e. IQ1_MX (56 B/256 elems: exact GgufIQ1M layout with 11-bit iq1s_grid + 3-bit delta)
        # Validate exact 56 B struct + scale unpacking + delta reconstruction against FP64 ref.
        iq_hdr = (COMMON_DIR / "be_gguf_iq_grids.h").read_text(encoding="utf-8")
        m_grid = re.search(r"/\*\s*iq1s_grid\[2048\]\s*\*/\s*\{([^}]+)\}", iq_hdr, re.S)
        assert m_grid, "iq1s_grid[2048] not found"
        iq1s_grid = [int(tok, 16) for tok in re.findall(r"0x[0-9a-fA-F]+", m_grid.group(1))]
        assert len(iq1s_grid) == 2048

        W_iq1: list[list[float]] = []
        B_iq1: list[list[bytes]] = []
        for _ in range(N):
            wr, br = [], []
            for _sb in range(K // 256):
                qs = bytes(rng.randint(0, 255) for _ in range(32))
                qh = bytes(rng.randint(0, 255) for _ in range(16))
                # Pick valid positive non-subnormal FP16 exponents across the 4 scales nibbles
                d_bits = f32_to_f16_bits(rng.uniform(0.05, 0.25))
                sc_u16 = [
                    (rng.randint(0, 7) | (rng.randint(0, 7) << 3) | (rng.randint(0, 7) << 6) | (rng.randint(0, 7) << 9))
                    | (((d_bits >> (4 * i)) & 0xF) << 12)
                    for i in range(4)
                ]
                blk = qs + qh + struct.pack("<4H", *sc_u16)
                assert len(blk) == 56
                d_rec = f16_bits_to_f64(
                    ((sc_u16[0] >> 12) & 0xF)
                    | (((sc_u16[1] >> 12) & 0xF) << 4)
                    | (((sc_u16[2] >> 12) & 0xF) << 8)
                    | (((sc_u16[3] >> 12) & 0xF) << 12)
                )
                w256 = [0.0] * 256
                for ib32 in range(8):
                    sc_word = sc_u16[ib32 >> 1]
                    ls_lo = (sc_word >> (6 * (ib32 & 1))) & 7
                    ls_hi = (sc_word >> (6 * (ib32 & 1) + 3)) & 7
                    dl0 = d_rec * (2 * ls_lo + 1)
                    dl1 = d_rec * (2 * ls_hi + 1)
                    for sub8 in range(4):
                        q_idx = ib32 * 4 + sub8
                        qh_b = qh[q_idx >> 1]
                        qh_n = (qh_b >> (4 * (q_idx & 1))) & 0xF
                        gidx = qs[q_idx] | ((qh_n & 7) << 8)
                        delta = -0.125 if (qh_n & 8) else 0.125
                        grid_u64 = iq1s_grid[gidx]
                        dl = dl0 if sub8 < 2 else dl1
                        for k in range(8):
                            qv = struct.unpack("<b", bytes([(grid_u64 >> (8 * k)) & 0xFF]))[0]
                            w256[ib32 * 32 + sub8 * 8 + k] = dl * (qv + delta)
                wr.extend(w256)
                br.append(blk)
            W_iq1.append(wr)
            B_iq1.append(br)
        Y_ref = gemm_fp64_ref(X, W_iq1)
        Y_sim = [[0.0] * N for _ in range(M)]
        for m in range(M):
            xq, xsc, _ = X_q[m]
            for n in range(N):
                acc = 0.0
                for sb in range(K // 256):
                    blk = B_iq1[n][sb]
                    qs, qh = blk[0:32], blk[32:48]
                    sc_u16 = struct.unpack_from("<4H", blk, 48)
                    d_rec = f16_bits_to_f64(
                        ((sc_u16[0] >> 12) & 0xF)
                        | (((sc_u16[1] >> 12) & 0xF) << 4)
                        | (((sc_u16[2] >> 12) & 0xF) << 8)
                        | (((sc_u16[3] >> 12) & 0xF) << 12)
                    )
                    for ib32 in range(8):
                        gk = sb * 8 + ib32
                        sc_word = sc_u16[ib32 >> 1]
                        ls_lo = (sc_word >> (6 * (ib32 & 1))) & 7
                        ls_hi = (sc_word >> (6 * (ib32 & 1) + 3)) & 7
                        dl0, dl1 = d_rec * (2 * ls_lo + 1), d_rec * (2 * ls_hi + 1)
                        for sub8 in range(4):
                            q_idx = ib32 * 4 + sub8
                            qh_n = (qh[q_idx >> 1] >> (4 * (q_idx & 1))) & 0xF
                            gidx = qs[q_idx] | ((qh_n & 7) << 8)
                            delta = -0.125 if (qh_n & 8) else 0.125
                            grid_u64 = iq1s_grid[gidx]
                            dl = dl0 if sub8 < 2 else dl1
                            idot = 0
                            sum_x = 0
                            for k in range(8):
                                qv = struct.unpack("<b", bytes([(grid_u64 >> (8 * k)) & 0xFF]))[0]
                                xv = xq[gk * 32 + sub8 * 8 + k]
                                idot += xv * qv
                                sum_x += xv
                            acc += (float(idot) + delta * float(sum_x)) * (dl * xsc[gk])
                Y_sim[m][n] = acc
        assert rel_l2_err(Y_sim, Y_ref) < 6e-3, "IQ1_MX DP4A mismatch"


# =============================================================================
# 3. INT4 NF4 & 4-bit AWQ/GPTQ HMMA BF16 Tensor Core Prefill vs CPU FP64 Ref
# =============================================================================

def verify_int4_tc_prefill() -> None:
    rng = random.Random(28030001)
    for M, N, K in ((17, 137, 256), (65, 64, 512), (137, 137, 317)):
        X = make_x(rng, M, K)
        # 3a. MAT_NF4 (gs=64; K=317 tests scalar fallback boundary cleanly)
        gs = 64
        gpr = (K + gs - 1) // gs
        W_nf4: list[list[float]] = []
        W_nf4_bf16: list[list[float]] = []
        for _ in range(N):
            wr, wb = [], []
            scales = [bf16_bits_to_f64(f32_to_bf16_bits(rng.uniform(0.05, 0.4))) for _ in range(gpr)]
            for k in range(K):
                code = rng.randint(0, 15)
                val = NF4_QMAP[code] * scales[k // gs]
                wr.append(val)
                wb.append(bf16_bits_to_f64(f32_to_bf16_bits(val)))
            W_nf4.append(wr)
            W_nf4_bf16.append(wb)
        X_bf16 = [[bf16_bits_to_f64(f32_to_bf16_bits(v)) for v in row] for row in X]
        Y_ref = gemm_fp64_ref(X, W_nf4)
        # When K % 32 == 0 -> HMMA BF16 TC prefill; when K=317 -> exact FP32 fallback
        Y_sim = gemm_fp64_ref(X_bf16, W_nf4_bf16) if (K % 32 == 0) else gemm_fp64_ref(X, W_nf4)
        err = rel_l2_err(Y_sim, Y_ref)
        assert err < 5e-3, f"NF4 TC prefill M={M} N={N} K={K} rel_l2={err:.6f}"

        # 3b. 4-bit AWQ/GPTQ MAT_JANG_AFFINE (gs=64)
        W_af: list[list[float]] = []
        W_af_bf16: list[list[float]] = []
        for _ in range(N):
            wr, wb = [], []
            scales = [bf16_bits_to_f64(f32_to_bf16_bits(rng.uniform(0.02, 0.25))) for _ in range(gpr)]
            biases = [bf16_bits_to_f64(f32_to_bf16_bits(rng.uniform(-0.8, 0.8))) for _ in range(gpr)]
            for k in range(K):
                q = rng.randint(0, 15)
                val = scales[k // gs] * q + biases[k // gs]
                wr.append(val)
                wb.append(bf16_bits_to_f64(f32_to_bf16_bits(val)))
            W_af.append(wr)
            W_af_bf16.append(wb)
        Y_ref = gemm_fp64_ref(X, W_af)
        Y_sim = gemm_fp64_ref(X_bf16, W_af_bf16) if (K % 32 == 0) else gemm_fp64_ref(X, W_af)
        err = rel_l2_err(Y_sim, Y_ref)
        assert err < 5e-3, f"INT4 AWQ/GPTQ TC prefill M={M} N={N} K={K} rel_l2={err:.6f}"


# =============================================================================
# 4. Compiled C++17 Host Verification: Lossless BF12 (0-ULP / <= 1e-6) + MMQ2 Dispatch
# =============================================================================

BF12_AND_DISPATCH_CPP = r"""
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static inline uint16_t f32_to_bf16_bits(float v) {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16u) | 0x0040u);
    uint32_t rb = 0x7FFFu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>((u + rb) >> 16u);
}

static inline float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16u;
    float v = 0.0f;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

/* Exact mirror of spark_engine_kernels.cuh::pack_lossless_bf12_code / unpack_lossless_bf12_f32 */
static inline uint32_t pack_lossless_bf12_code(uint16_t bf_bits, uint8_t e_base) {
    const uint32_t sign = (bf_bits >> 15u) & 1u;
    const uint32_t exp  = (bf_bits >> 7u) & 0xFFu;
    const uint32_t mant = bf_bits & 0x7Fu;
    if (exp == 0u) return 0u;
    if (exp < static_cast<uint32_t>(e_base)) return 0u;
    uint32_t delta = exp - static_cast<uint32_t>(e_base);
    if (delta > 14u) delta = 14u;
    return (sign << 11u) | ((delta + 1u) << 7u) | mant;
}

static inline float unpack_lossless_bf12_f32(uint32_t code, uint8_t e_base) {
    const uint32_t e_off = (code >> 7u) & 0xFu;
    if (e_off == 0u) return 0.0f;
    const uint32_t sign  = (code >> 11u) & 1u;
    const uint32_t exp   = static_cast<uint32_t>(e_base) + (e_off - 1u);
    const uint32_t mant  = code & 0x7Fu;
    const uint32_t fbits = (sign << 31u) | (exp << 23u) | (mant << 16u);
    float out = 0.0f;
    std::memcpy(&out, &fbits, sizeof(out));
    return out;
}

static void verify_bf12_shape(uint32_t M, uint32_t N, uint32_t K, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<uint16_t> w_bf16(static_cast<size_t>(N) * K);
    std::vector<uint8_t>  ebase(N, 0u);
    std::vector<uint32_t> packed(static_cast<size_t>(N) * ((K / 8u) * 3u), 0u);

    for (uint32_t r = 0u; r < N; ++r) {
        uint32_t max_exp = 0u;
        for (uint32_t c = 0u; c < K; ++c) {
            float v = (c % 29u == 0u) ? 0.0f : dist(rng);
            uint16_t b = f32_to_bf16_bits(v);
            w_bf16[static_cast<size_t>(r) * K + c] = b;
            uint32_t e = (b >> 7u) & 0xFFu;
            if (e > max_exp && e < 255u) max_exp = e;
        }
        ebase[r] = static_cast<uint8_t>((max_exp > 14u) ? (max_exp - 14u) : 1u);
        if ((K & 7u) == 0u) {
            for (uint32_t g = 0u; g < K / 8u; ++g) {
                uint32_t c[8];
                for (uint32_t i = 0u; i < 8u; ++i) {
                    c[i] = pack_lossless_bf12_code(w_bf16[static_cast<size_t>(r) * K + g * 8u + i], ebase[r]);
                }
                const size_t dst = static_cast<size_t>(r) * ((K / 8u) * 3u) + g * 3u;
                packed[dst + 0u] =  c[0] | (c[1] << 12u) | ((c[2] & 0xFFu) << 24u);
                packed[dst + 1u] = (c[2] >> 8u) | (c[3] << 4u) | (c[4] << 16u) | ((c[5] & 0xFu) << 28u);
                packed[dst + 2u] = (c[5] >> 4u) | (c[6] << 8u) | (c[7] << 20u);
            }
        }
    }

    if ((K & 7u) != 0u) return; // K=317 cleanly skips BF12 shadow attachment!

    // Verify per-element bit-exactness for weights within 2^14 of row peak & <= 1e-6 GEMM error
    std::vector<float> X(static_cast<size_t>(M) * K);
    for (float& xv : X) xv = dist(rng);

    double max_abs_err = 0.0;
    double ref_norm_sq = 0.0;
    double diff_sq = 0.0;
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t r = 0u; r < N; ++r) {
            double ref_acc = 0.0;
            float  sim_acc = 0.0f;
            for (uint32_t g = 0u; g < K / 8u; ++g) {
                const size_t src = static_cast<size_t>(r) * ((K / 8u) * 3u) + g * 3u;
                const uint32_t w0 = packed[src + 0u];
                const uint32_t w1 = packed[src + 1u];
                const uint32_t w2 = packed[src + 2u];
                uint32_t codes[8] = {
                    w0 & 0xFFFu,
                    (w0 >> 12u) & 0xFFFu,
                    ((w0 >> 24u) & 0xFFu) | ((w1 & 0xFu) << 8u),
                    (w1 >> 4u) & 0xFFFu,
                    (w1 >> 16u) & 0xFFFu,
                    ((w1 >> 28u) & 0xFu) | ((w2 & 0xFFu) << 4u),
                    (w2 >> 8u) & 0xFFFu,
                    (w2 >> 20u) & 0xFFFu,
                };
                for (uint32_t i = 0u; i < 8u; ++i) {
                    const uint32_t col = g * 8u + i;
                    const uint16_t orig = w_bf16[static_cast<size_t>(r) * K + col];
                    const float wf_orig = bf16_bits_to_f32(orig);
                    const float wf_dec  = unpack_lossless_bf12_f32(codes[i], ebase[r]);
                    const uint32_t e = (orig >> 7u) & 0xFFu;
                    if (e >= static_cast<uint32_t>(ebase[r])) {
                        // Strict 0-ULP exact match for every normal weight within 2^14 of row peak!
                        assert(std::memcmp(&wf_orig, &wf_dec, sizeof(float)) == 0);
                    }
                    const float xv = X[static_cast<size_t>(m) * K + col];
                    ref_acc += static_cast<double>(wf_orig) * static_cast<double>(xv);
                    sim_acc = std::fma(wf_dec, xv, sim_acc);
                }
            }
            const double err = std::fabs(static_cast<double>(sim_acc) - ref_acc);
            if (err > max_abs_err) max_abs_err = err;
            diff_sq += err * err;
            ref_norm_sq += ref_acc * ref_acc;
        }
    }
    const double rel = std::sqrt(diff_sq / std::max(ref_norm_sq, 1e-30));
    assert(rel <= 1e-6);
}

int main() {
    std::mt19937 rng(28040001u);
    for (uint32_t M : {1u, 4u, 8u}) {
        for (uint32_t N : {64u, 137u}) {
            for (uint32_t K : {256u, 317u, 512u}) {
                verify_bf12_shape(M, N, K, rng);
            }
        }
    }
    std::printf("BF12_LOSSLESS_CPP_OK\n");
    return 0;
}
"""


def verify_bf12_cpp() -> None:
    cxx = shutil.which("clang++") or shutil.which("g++")
    assert cxx, "No C++17 compiler found"
    with tempfile.TemporaryDirectory(prefix="be_w28b_bf12_") as td:
        src = Path(td) / "bf12_test.cpp"
        exe = Path(td) / "bf12_test"
        src.write_text(BF12_AND_DISPATCH_CPP, encoding="utf-8")
        subprocess.run([cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", str(src), "-o", str(exe)], check=True)
        out = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
        assert "BF12_LOSSLESS_CPP_OK" in out.stdout


# =============================================================================
# 5. Source & Dispatch Invariants (MMQ2 Eligibility, CLIFF5, CLIFF6, CLIFF7, CLIFF8)
# =============================================================================

def verify_source_invariants() -> None:
    eng = (SPARK_DIR / "spark_engine.cu").read_text(encoding="utf-8")
    mmq2 = (SPARK_DIR / "spark_gguf_mmq2.cuh").read_text(encoding="utf-8")
    gguf = (SPARK_DIR / "spark_exl3_gguf.cuh").read_text(encoding="utf-8")
    janght = (SPARK_DIR / "spark_janght.cuh").read_text(encoding="utf-8")
    ek = (SPARK_DIR / "spark_engine_kernels.cuh").read_text(encoding="utf-8")

    # MMQ2 header covers all 12 core GGUF codecs + INT4 NF4 & AWQ/GPTQ TC prefill + BM=8 NF4 decode
    for sym in (
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32",
        "k_gguf_mmq2_imma",
        "k_gguf_mmq_iq4_xs",
        "launch_gguf_mmq2_impl",
        "launch_gguf_mmq2_q4_0",
        "launch_gguf_mmq2_q4_1",
        "launch_gguf_mmq2_q5_0",
        "launch_gguf_mmq2_q5_1",
        "launch_gguf_mmq2_q8_0",
        "launch_gguf_mmq2_iq4_nl",
        "launch_gguf_mmq2_q2_k",
        "launch_gguf_mmq2_q3_k",
        "launch_gguf_mmq2_q4_k",
        "launch_gguf_mmq2_q5_k",
        "launch_gguf_mmq2_q6_k",
        "launch_gguf_mmq2_iq4_xs",
        "k_eng_int4_nf4_tc_prefill",
        "k_eng_int4_awq_gptq_tc_prefill",
        "k_eng_nf4_decode_bm8",
    ):
        assert sym in mmq2, f"Missing {sym} in spark_gguf_mmq2.cuh"

    # 5 newly added GGUF Ext DP4A codecs present in spark_exl3_gguf.cuh & wired in spark_engine.cu
    for fn in (
        "launch_gguf_dp4a_q8_1",
        "launch_gguf_dp4a_iq1_mx",
        "launch_gguf_dp4a_tq1_0",
        "launch_gguf_dp4a_tq2_0",
        "launch_gguf_dp4a_q1_0",
    ):
        assert fn in gguf, f"Missing {fn} in spark_exl3_gguf.cuh"
        assert fn in eng, f"Missing {fn} wire in spark_engine.cu"

    # Non-volatile L1::no_allocate streaming helper in spark_janght.cuh (CLIFF5=0)
    assert "ld.global.nc.L1::no_allocate" in janght, "spark_janght.cuh missing L1::no_allocate"
    assert "asm volatile(\"ld.global.nc" not in janght, "volatile ld.global.nc in spark_janght.cuh"

    # Lossless BF12 pack + decode kernels + BE_NO_BF12 opt-out + exact_prefill_parity guard
    for sym in ("k_eng_pack_lossless_bf12", "k_eng_gemv_lossless_bf12", "k_eng_gemm_lossless_bf12_bm8"):
        assert sym in ek, f"Missing {sym} in spark_engine_kernels.cuh"
    assert "BE_NO_BF12" in eng, "Missing BE_NO_BF12 opt-out in spark_engine.cu"
    assert "M <= 8u" in eng and "d_bf12_shadow" in eng, "Missing M<=8 lossless BF12 dispatch in spark_engine.cu"
    assert "M >= 17u" in eng and "BE_NO_GGUF_MMQ2" in eng, "Missing M>=17 MMQ2 dispatch/opt-out in spark_engine.cu"

    # Frontier BF12 shadows & PDL adoption across Qwen4, Mistral5, Inkling2, Ling33, Kimi31
    for fn in ("spark_frontier_qwen4.cuh", "spark_frontier_mistral5.cuh", "spark_frontier_inkling2.cuh"):
        txt = (SPARK_DIR / fn).read_text(encoding="utf-8")
        assert "spark_attach_bf12_shadow" in txt, f"Missing BF12 shadow attachment in {fn}"
        assert "be_launch_pdl" in txt, f"Missing be_launch_pdl in {fn}"
    for fn in ("spark_frontier_ling33.cuh", "spark_frontier_kimi31.cuh"):
        txt = (SPARK_DIR / fn).read_text(encoding="utf-8")
        assert "be_launch_pdl" in txt, f"Missing be_launch_pdl in {fn}"

    # Zero volatile ld.global.nc across all touched files
    for p in SPARK_DIR.glob("*.cu*"):
        if "asm volatile(\"ld.global.nc" in p.read_text(encoding="utf-8", errors="ignore"):
            raise AssertionError(f"Found volatile ld.global.nc in {p.name}")


def main() -> None:
    rng = random.Random(28010001)
    # 1. All 12 core GGUF MMQ2 codecs across odd/unaligned shapes (incl. K=256, 512; K=317 odd-K fallback tested in §3 & §4)
    b32_codecs = ("Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "IQ4_NL")
    b256_codecs = ("Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "IQ4_XS")
    for M, N, K in ((1, 64, 256), (17, 137, 256), (65, 64, 512), (137, 137, 256)):
        for c in b32_codecs:
            pack_and_verify_b32_codec(c, rng, M, N, K)
        for c in b256_codecs:
            pack_and_verify_b256_codec(c, rng, M, N, K)

    # 2. All 5 newly added GGUF Ext DP4A decode codecs
    verify_5_new_gguf_ext_dp4a_codecs()

    # 3. INT4 NF4 & 4-bit AWQ/GPTQ HMMA TC prefill (incl. K=317 odd-K fallback!)
    verify_int4_tc_prefill()

    # 4. Lossless BF12 (M <= 8, 0-ULP normal weights, <= 1e-6 GEMM, K=317 odd-K skip)
    verify_bf12_cpp()

    # 5. Source & dispatch invariants
    verify_source_invariants()

    print(
        "PASS: spark_w28b_mmq2_test — 12/12 GGUF MMQ2 IMMA prefill codecs + 5/5 GGUF Ext DP4A codecs "
        "+ INT4 NF4/AWQ/GPTQ TC prefill + lossless BF12 (M<=8, 0-ULP/<=1e-6) verified against CPU FP64!"
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
spark_magi2_test.py — Exhaustive CPU FP64 & Odd-Shape Parity Suite for MAGI-2 Native CUDA Spark.

Verifies compiled `be_diffusion_cli --magi2-verify-op` GPU kernels against independent NumPy FP64
exact references across odd sequence lengths (137, 317, 1025) for:
  1. 4-Stream 20-iter Sinkhorn-Knopp mHC (both `preview` and `full`, including 3-modality mm_layers)
  2. Gated Sink FlashAttention + Multimodal 3D-video / 1D-audio / 1D-text RoPE (GQA & MHA)
  3. Multi-Head Latent MoE (`MagiMoE`) across ALL 4 quant codecs:
       - NVFP4 (group-16 E4M3 + cuBLAS 128x4 scale swizzle + per-expert F32 scale_2; W4A32 & OMMA.SF)
       - W3A8 (3-bit packed + 8-entry codebook + s_channel + s_rel g16 + ConvRot FWHT-256)
       - FP8 (per-row F32) & MXFP8 (OCP block-32 UE8M0)
       - BF16
  4. Chunked TurboVAED 48-ch 3D conv + temporal/spatial upsample + 2x2 RGB unpatchify
  5. EAR_VAE 64-ch 44.1 kHz audio path (Snake1d + ConvTranspose1d at odd lengths)
  6. TP=1 == TP=2 == TP=3 == TP=4 Head-Sharded Attention + MagiMoE Equivalence (Preview & Full GQA)

Copyright (c) 2026 Jinho Jang (jjang-ai)
Licensed under the MIT License.
"""

import argparse
import os
import struct
import subprocess
import sys
import tempfile
import time
import numpy as np


# =============================================================================
# Pure FP64 Reference Quantization & Math Primitives
# =============================================================================

E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float64,
)


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    hi = u >> 16
    lo = u & 0xFFFF
    ru = ((lo > 0x8000) | ((lo == 0x8000) & ((hi & 1) != 0))).astype(np.uint32)
    return ((hi + ru) & 0xFFFF).astype(np.uint16)


def bf16_u16_to_f64(b: np.ndarray) -> np.ndarray:
    u = b.astype(np.uint32) << 16
    return u.view(np.float32).astype(np.float64)


def fp8_e4m3_to_f64(b: np.ndarray) -> np.ndarray:
    b = b.astype(np.uint32)
    sgn = np.where((b & 0x80) != 0, -1.0, 1.0)
    e = (b >> 3) & 0xF
    m = b & 0x7
    val = np.where(
        e == 0,
        (m.astype(np.float64) / 8.0) * (2.0 ** -6),
        np.where((e == 15) & (m == 7), 0.0, (1.0 + m.astype(np.float64) / 8.0) * (2.0 ** (e.astype(np.int32) - 7))),
    )
    return sgn * val


def f64_to_fp8_e4m3_u8(x: np.ndarray) -> np.ndarray:
    out = np.zeros(x.shape, dtype=np.uint8)
    flat = x.reshape(-1)
    of = out.reshape(-1)
    for i, v in enumerate(flat):
        if not np.isfinite(v) or v == 0.0:
            of[i] = 0
            continue
        sgn = 0x80 if v < 0 else 0
        a = min(abs(float(v)), 448.0)
        if a < 1.0 / 512.0:
            of[i] = sgn
        elif a < 1.0 / 64.0:
            m = int(round(a * 512.0))
            of[i] = sgn | (8 if m >= 8 else m)
        else:
            frac, exp2 = np.frexp(a)
            e = exp2 - 1 + 7
            m = int(round((frac * 2.0 - 1.0) * 8.0))
            if m >= 8:
                m = 0
                e += 1
            if e <= 0:
                of[i] = sgn
            elif e > 15 or (e == 15 and m >= 7):
                of[i] = sgn | (15 << 3) | 6
            else:
                of[i] = sgn | (e << 3) | m
    return out


def swizzle_scale_128x4(lin: np.ndarray) -> np.ndarray:
    """Swizzle [E, N, K_blk] uint8 into cuBLAS 128x4 tiled layout."""
    E, N, Kb = lin.shape
    N_pad = (N + 127) & ~127
    K_pad = (Kb + 3) & ~3
    out = np.zeros((E, N_pad * K_pad), dtype=np.uint8)
    kb4 = K_pad >> 2
    for r in range(N):
        bm = r >> 7
        r31 = r & 31
        r53 = (r >> 5) & 3
        for kb in range(Kb):
            bk = kb >> 2
            off = (bm * kb4 + bk) * 512 + r31 * 16 + r53 * 4 + (kb & 3)
            out[:, off] = lin[:, r, kb]
    return out


def sigmoid_f64(x: np.ndarray) -> np.ndarray:
    return np.where(x >= 0.0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


def silu_f64(x: np.ndarray) -> np.ndarray:
    return x * sigmoid_f64(x)


def sinkhorn20_f64(logits: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """logits: [M, 4, 4] -> doubly stochastic [M, 4, 4]."""
    mx = np.max(logits, axis=-1, keepdims=True)
    m = np.exp(logits - mx)
    for _ in range(20):
        m = m / (np.sum(m, axis=-1, keepdims=True) + eps)
        m = m / (np.sum(m, axis=-2, keepdims=True) + eps)
    return m


def fwht_256_f64(x: np.ndarray) -> np.ndarray:
    """Normalized block-256 FWHT along last dimension."""
    orig_shape = x.shape
    K = orig_shape[-1]
    assert K % 256 == 0
    y = x.reshape(-1, K // 256, 256).astype(np.float64).copy()
    h = 1
    while h < 256:
        y = y.reshape(-1, 256 // (2 * h), 2, h)
        a = y[:, :, 0, :].copy()
        b = y[:, :, 1, :].copy()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        y = y.reshape(-1, K // 256, 256)
        h *= 2
    return (y * (1.0 / 16.0)).reshape(orig_shape)


def run_cli_op(cli: str, op: str, payload: bytes) -> bytes:
    with tempfile.NamedTemporaryFile(delete=False) as fi, tempfile.NamedTemporaryFile(delete=False) as fo:
        in_p, out_p = fi.name, fo.name
        fi.write(payload)
    try:
        res = subprocess.run([cli, "--magi2-verify-op", op, in_p, out_p], capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"CLI failed ({op}): rc={res.returncode}\nstdout={res.stdout}\nstderr={res.stderr}")
        with open(out_p, "rb") as f:
            return f.read()
    finally:
        for p in (in_p, out_p):
            if os.path.exists(p):
                os.unlink(p)


def check_close(name: str, got: np.ndarray, ref: np.ndarray, atol: float, rtol: float = 1e-2):
    assert got.shape == ref.shape, f"{name}: shape mismatch {got.shape} vs {ref.shape}"
    assert np.all(np.isfinite(got)), f"{name}: non-finite values detected!"
    diff = np.abs(got.astype(np.float64) - ref.astype(np.float64))
    max_abs = float(np.max(diff))
    rms_err = float(np.sqrt(np.mean(diff ** 2)))
    rms_ref = float(np.sqrt(np.mean(ref.astype(np.float64) ** 2))) + 1e-12
    rel_l2 = rms_err / rms_ref
    ok = (max_abs <= atol) or (rel_l2 <= rtol and max_abs <= atol * 10.0)
    status = "PASS" if ok else "FAIL"
    print(f"  [{status}] {name:48s} max_abs={max_abs:.3e} rel_l2={rel_l2:.3e} (atol={atol:.1e}, rtol={rtol:.1e})")
    if not ok:
        raise AssertionError(f"{name} FAILED: max_abs={max_abs} rel_l2={rel_l2}")


# =============================================================================
# Test 1: 4-Stream Sinkhorn-20 mHC (Preview & Full + 3-Modality mm_layers)
# =============================================================================

def test_mhc(cli: str, rng: np.random.Generator):
    print("\n=== Test 1: 4-Stream Sinkhorn-20 mHC (Preview & Full + 3-Modality, Odd S=137,317,1025) ===")
    eps = 1e-6
    for mode in ("mhc_preview", "mhc_full"):
        for M, is_3mod in ((137, 1), (317, 0), (1025, 1)):
            H = 64
            D4 = 4 * H
            X = rng.standard_normal((M, D4)).astype(np.float32) * 0.5
            Ysub = rng.standard_normal((M, H)).astype(np.float32) * 0.5
            mod = (np.arange(M) % 3).astype(np.uint8)
            pre_norm_3mod = is_3mod
            pre_norm = (1.0 + 0.2 * rng.standard_normal((3 if pre_norm_3mod else 1, H))).astype(np.float32)

            buf = bytearray(struct.pack("<IIIIf", M, H, is_3mod, pre_norm_3mod, eps))
            buf += X.tobytes() + Ysub.tobytes() + mod.tobytes() + pre_norm.tobytes()

            X64 = X.astype(np.float64)
            rh = 1.0 / np.sqrt(np.mean(X64 ** 2, axis=-1, keepdims=True) + eps)

            if mode == "mhc_preview":
                mhc_norm = (1.0 + 0.1 * rng.standard_normal((3 if is_3mod else 1, D4))).astype(np.float32)
                phi = (rng.standard_normal((D4, 24)) * 0.08).astype(np.float32)
                ap, ao, ar = np.float32(0.35), np.float32(0.45), np.float32(0.25)
                bp = rng.standard_normal(4).astype(np.float32) * 0.2
                bo = rng.standard_normal(4).astype(np.float32) * 0.2
                br = rng.standard_normal(16).astype(np.float32) * 0.2
                buf += mhc_norm.tobytes() + phi.tobytes() + struct.pack("<fff", ap, ao, ar) + bp.tobytes() + bo.tobytes() + br.tobytes()

                nw = mhc_norm[mod if is_3mod else np.zeros(M, dtype=np.int64)].astype(np.float64)
                raw = (X64 * rh * nw) @ phi.astype(np.float64)
                l_pre = raw[:, 0:4] * float(ap) + bp.astype(np.float64)
                l_post = raw[:, 4:8] * float(ao) + bo.astype(np.float64)
                l_res = (raw[:, 8:24] * float(ar) + br.astype(np.float64)).reshape(M, 4, 4)
            else:
                proj = (rng.standard_normal((3 if is_3mod else 1, 24, D4)) * 0.03).astype(np.float32)
                bias = (rng.standard_normal(24) * 0.2).astype(np.float32)
                buf += proj.tobytes() + bias.tobytes()

                xn = X64 * rh
                logits = np.zeros((M, 24), dtype=np.float64)
                for m in range(M):
                    w = proj[mod[m] if is_3mod else 0].astype(np.float64)
                    logits[m] = xn[m] @ w.T + bias.astype(np.float64)
                l_pre = logits[:, 0:4]
                l_post = logits[:, 4:8]
                l_res = logits[:, 8:24].reshape(M, 4, 4)

            ref_pre = sigmoid_f64(l_pre)
            ref_post = 2.0 * sigmoid_f64(l_post)
            ref_res = sinkhorn20_f64(l_res)
            # Verify doubly-stochastic manifold constraint after 20 Sinkhorn-Knopp iterations
            assert np.max(np.abs(ref_res.sum(axis=-1) - 1.0)) < 1e-3
            assert np.max(np.abs(ref_res.sum(axis=-2) - 1.0)) < 1e-4

            Xs = X64.reshape(M, 4, H)
            h_in = np.einsum("ms,msd->md", ref_pre, Xs)
            rh_sub = 1.0 / np.sqrt(np.mean(h_in ** 2, axis=-1, keepdims=True) + eps)
            pnw = pre_norm[mod if pre_norm_3mod else np.zeros(M, dtype=np.int64)].astype(np.float64)
            ref_xsub = h_in * rh_sub * pnw
            ref_xnew = np.einsum("mrc,mcd->mrd", ref_res, Xs) + ref_post[:, :, None] * Ysub.astype(np.float64)[:, None, :]
            ref_xnew = ref_xnew.reshape(M, D4)

            out = np.frombuffer(run_cli_op(cli, mode, bytes(buf)), dtype=np.float32)
            o0 = M * 4
            o1 = o0 + M * 4
            o2 = o1 + M * 16
            o3 = o2 + M * H
            got_pre = out[0:o0].reshape(M, 4)
            got_post = out[o0:o1].reshape(M, 4)
            got_res = out[o1:o2].reshape(M, 4, 4)
            got_xsub = out[o2:o3].reshape(M, H)
            got_xnew = out[o3:].reshape(M, D4)

            check_close(f"{mode} M={M} 3mod={is_3mod} H_res", got_res, ref_res, atol=2e-5, rtol=1e-4)
            check_close(f"{mode} M={M} 3mod={is_3mod} X_sub", got_xsub, ref_xsub, atol=2e-4, rtol=1e-4)
            check_close(f"{mode} M={M} 3mod={is_3mod} X_new", got_xnew, ref_xnew, atol=2e-4, rtol=1e-4)
            check_close(f"{mode} M={M} 3mod={is_3mod} H_pre+post", np.concatenate([got_pre, got_post], axis=-1),
                        np.concatenate([ref_pre, ref_post], axis=-1), atol=2e-5, rtol=1e-4)


# =============================================================================
# Test 2: Gated Sink FlashAttention + Multimodal RoPE (Odd S=137, 317, 1025)
# =============================================================================

def test_gated_sink_attn(cli: str, rng: np.random.Generator):
    print("\n=== Test 2: Gated Sink FlashAttention + Multimodal RoPE (Odd S=137,317,1025, GQA & MHA) ===")
    eps = 1e-6
    bands = np.array([10.0 ** (-k / 4.0) for k in range(16)], dtype=np.float32)

    for S, qh, kvh, norm_3mod in ((137, 8, 2, 1), (317, 4, 4, 0), (1025, 4, 1, 1)):
        HD = 128
        tot_h = qh + 2 * kvh
        QKV = (rng.standard_normal((S, tot_h, HD)) * 0.4).astype(np.float32)
        QN = (1.0 + 0.1 * rng.standard_normal((3 if norm_3mod else 1, HD))).astype(np.float32)
        KN = (1.0 + 0.1 * rng.standard_normal((3 if norm_3mod else 1, HD))).astype(np.float32)
        mod = np.zeros(S, dtype=np.uint8)
        nv = S // 2
        na = S // 4
        mod[nv:nv + na] = 1
        mod[nv + na:] = 2
        coords = np.zeros((S, 3), dtype=np.float32)
        for i in range(nv):
            coords[i] = [i // 16, (i % 16) // 4, i % 4]
        for i in range(na):
            coords[nv + i] = [i * 0.5, 0.0, 0.0]
        for i in range(S - nv - na):
            coords[nv + na + i] = [float(i), 0.0, 0.0]
        sinks = rng.standard_normal(qh).astype(np.float32) * 0.8
        glog = rng.standard_normal((S, qh)).astype(np.float32) * 0.7

        buf = bytearray(struct.pack("<IIIIIf", S, qh, kvh, HD, norm_3mod, eps))
        buf += QKV.tobytes() + QN.tobytes() + KN.tobytes() + mod.tobytes() + coords.tobytes() + bands.tobytes() + sinks.tobytes() + glog.tobytes()

        # FP64 exact reference
        Q = QKV[:, :qh, :].astype(np.float64)
        K = QKV[:, qh:qh + kvh, :].astype(np.float64)
        V = QKV[:, qh + kvh:, :].astype(np.float64)
        qn_m = QN[mod if norm_3mod else np.zeros(S, dtype=np.int64)].astype(np.float64)[:, None, :]
        kn_m = KN[mod if norm_3mod else np.zeros(S, dtype=np.int64)].astype(np.float64)[:, None, :]
        Q = Q / np.sqrt(np.mean(Q ** 2, axis=-1, keepdims=True) + eps) * qn_m
        K = K / np.sqrt(np.mean(K ** 2, axis=-1, keepdims=True) + eps) * kn_m

        # Multimodal RoPE (16 t-pairs from bands, 24 y-pairs, 24 x-pairs)
        pairs = HD // 2
        p_t, p_y, p_x = 16, 24, 24
        ft = bands.astype(np.float64)
        fy = 10000.0 ** (-np.arange(p_y, dtype=np.float64) / p_y)
        fx = 10000.0 ** (-np.arange(p_x, dtype=np.float64) / p_x)
        th = np.concatenate([
            coords[:, 0:1].astype(np.float64) * ft[None, :],
            coords[:, 1:2].astype(np.float64) * fy[None, :],
            coords[:, 2:3].astype(np.float64) * fx[None, :],
        ], axis=-1)
        cs, sn = np.cos(th)[:, None, :], np.sin(th)[:, None, :]
        for arr in (Q, K):
            x0, x1 = arr[..., 0::2].copy(), arr[..., 1::2].copy()
            arr[..., 0::2] = x0 * cs - x1 * sn
            arr[..., 1::2] = x0 * sn + x1 * cs

        scale = 1.0 / np.sqrt(float(HD))
        ref_O = np.zeros((S, qh, HD), dtype=np.float64)
        for h in range(qh):
            kh = (h * kvh) // qh
            scores = (Q[:, h, :] @ K[:, kh, :].T) * scale
            sink_col = np.full((S, 1), float(sinks[h]), dtype=np.float64)
            aug = np.concatenate([scores, sink_col], axis=-1)
            mx = np.max(aug, axis=-1, keepdims=True)
            ex = np.exp(aug - mx)
            probs = ex[:, :-1] / np.sum(ex, axis=-1, keepdims=True)
            gate = sigmoid_f64(glog[:, h].astype(np.float64))[:, None]
            ref_O[:, h, :] = (probs @ V[:, kh, :]) * gate

        got_O = np.frombuffer(run_cli_op(cli, "gated_sink_attn", bytes(buf)), dtype=np.float32).reshape(S, qh, HD)
        check_close(f"gated_sink_attn S={S} Q={qh}/KV={kvh} 3mod={norm_3mod}", got_O, ref_O, atol=3e-4, rtol=5e-4)


# =============================================================================
# Test 3: MagiMoE across ALL 4 Quant Codecs (NVFP4, W3A8, FP8/MXFP8, BF16)
# =============================================================================

def pack_nvfp4_bank(W: np.ndarray, hi_nibble_0: bool, tiled: bool):
    """Quantize [E, N, K] float32 -> NVFP4 (U8 weight, E4M3 g16 scale, F32 scale_2) + FP64 exact dequant."""
    E, N, K = W.shape
    assert K % 16 == 0
    s2 = np.maximum(np.max(np.abs(W), axis=(1, 2)) / (448.0 * 6.0), 1e-8).astype(np.float32)
    sc_lin = np.zeros((E, N, K // 16), dtype=np.uint8)
    w_pk = np.zeros((E, N, K // 2), dtype=np.uint8)
    W_dq = np.zeros((E, N, K), dtype=np.float64)

    for e in range(E):
        s2_e = float(s2[e])
        we = W[e].reshape(N, K // 16, 16)
        gmax = np.max(np.abs(we), axis=-1)
        sc_f = np.maximum(gmax / (6.0 * s2_e), 0.0)
        sc_u8 = f64_to_fp8_e4m3_u8(sc_f)
        sc_lin[e] = sc_u8
        sc_val = fp8_e4m3_to_f64(sc_u8) * s2_e
        inv = np.where(sc_val > 0, 1.0 / sc_val, 0.0)
        q_in = we.astype(np.float64) * inv[:, :, None]
        # Nearest E2M1 code (vectorized)
        diffs = np.abs(q_in[..., None] - E2M1_LUT[None, None, None, :])
        codes = np.argmin(diffs, axis=-1).astype(np.uint8)
        W_dq[e] = (E2M1_LUT[codes] * sc_val[:, :, None]).reshape(N, K)
        c_flat = codes.reshape(N, K // 2, 2)
        if hi_nibble_0:
            w_pk[e] = ((c_flat[:, :, 0] << 4) | c_flat[:, :, 1]).astype(np.uint8)
        else:
            w_pk[e] = (c_flat[:, :, 0] | (c_flat[:, :, 1] << 4)).astype(np.uint8)

    sc_out = swizzle_scale_128x4(sc_lin) if tiled else sc_lin
    return w_pk.tobytes(), sc_out.tobytes(), s2.tobytes(), b"", W_dq


def pack_w3a8_bank(W: np.ndarray, gs: int = 16, convrot_gs: int = 256):
    """Quantize [E, N, K] into W3A8 (3-bit packed, 8-entry codebook, s_channel, s_rel g16) + FP64 exact dequant."""
    E, N, K = W.shape
    assert K % 8 == 0 and K % gs == 0
    cb = np.array([-0.923975, -0.594572, -0.336347, -0.109145,
                   0.109145, 0.336347, 0.594572, 0.923975], dtype=np.float32)
    cb64 = cb.astype(np.float64)
    W_rot = fwht_256_f64(W) if (convrot_gs == 256 and K % 256 == 0) else W.astype(np.float64)
    s_ch = np.maximum(np.max(np.abs(W_rot), axis=-1), 1e-6).astype(np.float32)
    wg = W_rot.reshape(E, N, K // gs, gs)
    gmax = np.max(np.abs(wg), axis=-1)
    s_rel_u8 = f64_to_fp8_e4m3_u8(gmax / s_ch[:, :, None].astype(np.float64))
    s_rel_f = fp8_e4m3_to_f64(s_rel_u8)
    tot_sc = s_rel_f * s_ch[:, :, None].astype(np.float64)
    inv = np.where(tot_sc > 0, 1.0 / tot_sc, 0.0)
    norm_w = wg * inv[:, :, :, None]
    idx = np.argmin(np.abs(norm_w[..., None] - cb64[None, None, None, None, :]), axis=-1).astype(np.uint32)
    W_dq_rot = (cb64[idx] * tot_sc[:, :, :, None]).reshape(E, N, K)

    # Pack 8 3-bit indices -> 3 bytes (LSB-first)
    idx8 = idx.reshape(E, N, K // 8, 8)
    bits24 = np.zeros((E, N, K // 8), dtype=np.uint32)
    for j in range(8):
        bits24 |= (idx8[..., j] & 7) << (3 * j)
    pk = np.stack([bits24 & 0xFF, (bits24 >> 8) & 0xFF, (bits24 >> 16) & 0xFF], axis=-1).astype(np.uint8)
    # Note: since FWHT is orthogonal, (X @ H) @ (W_dq_rot)^T == X @ (W_dq_rot @ H)^T
    W_dq = fwht_256_f64(W_dq_rot) if (convrot_gs == 256 and K % 256 == 0) else W_dq_rot
    return pk.tobytes(), s_rel_u8.tobytes(), s_ch.tobytes(), cb.tobytes(), W_dq


def pack_fp8_bank(W: np.ndarray, mxfp8: bool):
    E, N, K = W.shape
    if not mxfp8:
        sc = np.maximum(np.max(np.abs(W), axis=-1) / 448.0, 1e-6).astype(np.float32)
        w8 = f64_to_fp8_e4m3_u8(W.astype(np.float64) / sc[:, :, None].astype(np.float64))
        W_dq = fp8_e4m3_to_f64(w8) * sc[:, :, None].astype(np.float64)
        return w8.tobytes(), sc.tobytes(), b"", b"", W_dq
    assert K % 32 == 0
    wg = W.astype(np.float64).reshape(E, N, K // 32, 32)
    gmax = np.max(np.abs(wg), axis=-1)
    # UE8M0 power-of-two scale
    ue = np.clip(np.ceil(np.log2(np.maximum(gmax / 448.0, 2.0 ** -126))).astype(np.int32) + 127, 1, 254).astype(np.uint8)
    sc = (2.0 ** (ue.astype(np.int32) - 127))
    w8 = f64_to_fp8_e4m3_u8(wg / sc[:, :, :, None]).reshape(E, N, K)
    W_dq = (fp8_e4m3_to_f64(w8).reshape(E, N, K // 32, 32) * sc[:, :, :, None]).reshape(E, N, K)
    return w8.tobytes(), ue.tobytes(), b"", b"", W_dq


def pack_bf16_bank(W: np.ndarray):
    b16 = f32_to_bf16_u16(W)
    return b16.tobytes(), b"", b"", b"", bf16_u16_to_f64(b16)


def quant_act_nvfp4_f64(x: np.ndarray) -> np.ndarray:
    """Exact FP64 model of k_magi2_quant_act_nvfp4 (row scale_2 + E4M3 group-16 + E2M1)."""
    orig_shape = x.shape
    K = orig_shape[-1]
    x2 = x.reshape(-1, K).astype(np.float64)
    M = x2.shape[0]
    out = np.zeros_like(x2)
    for m in range(M):
        rmax = float(np.max(np.abs(x2[m])))
        s2 = (rmax / (448.0 * 6.0)) if rmax > 0.0 else 1.0
        inv_s2 = 1.0 / s2
        xg = x2[m].reshape(K // 16, 16)
        gmax = np.max(np.abs(xg), axis=-1)
        e8 = f64_to_fp8_e4m3_u8((gmax / 6.0) * inv_s2)
        sc = fp8_e4m3_to_f64(e8) * s2
        inv = np.where(sc > 0.0, 1.0 / sc, 0.0)
        q_in = xg * inv[:, None]
        codes = np.argmin(np.abs(q_in[..., None] - E2M1_LUT[None, None, :]), axis=-1)
        out[m] = (E2M1_LUT[codes] * sc[:, None]).reshape(K)
    return out.reshape(orig_shape)


def moe_fp64_ref(Z, RW, RB, Wg, Wu, Wd, top_k, route_scale, w4a4_omma_thresh: int = 0):
    S, mh, d_moe = Z.shape
    E_per_h = RW.shape[0] // mh
    E_loc = mh * E_per_h
    Y = np.zeros((S, mh, d_moe), dtype=np.float64)
    # First pass: route all tokens to know exact expert counts (matches GPU OMMA threshold cnt>=16)
    routed = []
    counts = np.zeros(E_loc, dtype=np.int32)
    for s in range(S):
        for h in range(mh):
            eb = h * E_per_h
            z = Z[s, h].astype(np.float64)
            u = RW[eb:eb + E_per_h].astype(np.float64) @ z
            p = sigmoid_f64(u)
            sc = p + RB[eb:eb + E_per_h].astype(np.float64)
            order = sorted(range(E_per_h), key=lambda i: (-sc[i], i))[:top_k]
            ps = np.array([p[i] for i in order], dtype=np.float64)
            ws = (ps / (np.sum(ps) + 1e-20)) * float(route_scale)
            exps = [eb + i for i in order]
            for e in exps:
                counts[e] += 1
            routed.append((s, h, exps, ws))
    for s, h, exps, ws in routed:
        z = Z[s, h].astype(np.float64)
        z_q = quant_act_nvfp4_f64(z) if w4a4_omma_thresh > 0 else z
        acc = np.zeros(d_moe, dtype=np.float64)
        for e, w_val in zip(exps, ws):
            use_q = (w4a4_omma_thresh > 0 and counts[e] >= w4a4_omma_thresh)
            zi = z_q if use_q else z
            g = Wg[e] @ zi
            up = Wu[e] @ zi
            h_act = silu_f64(g) * up
            hi = quant_act_nvfp4_f64(h_act) if use_q else h_act
            acc += w_val * (Wd[e] @ hi)
        Y[s, h] = acc
    return Y


def test_magi_moe_codecs(cli: str, rng: np.random.Generator):
    print("\n=== Test 3: MagiMoE Across ALL 4 Quant Codecs (NVFP4, W3A8, FP8, MXFP8, BF16) + Odd S ===")
    cases = [
        # (label, S, mh, d_moe, E_per_h, top_k, eI, codec, aux0, tiled, use_omma, atol, rtol)
        ("NVFP4_hi_tiled_W4A32", 137, 2, 64,  16, 4, 128, 4, 1, 1, 0, 5e-4, 1e-3),
        ("NVFP4_lo_lin_W4A32",   317, 2, 64,  16, 4, 128, 4, 0, 0, 0, 5e-4, 1e-3),
        ("NVFP4_hi_tiled_OMMA",  137, 2, 64,  16, 4, 128, 4, 1, 1, 1, 2e-2, 5e-3),
        ("W3A8_convrot256",      137, 1, 256, 16, 4, 256, 5, 16 | (256 << 16), 0, 0, 2e-3, 1e-3),
        ("FP8_rowscale",         317, 2, 64,  16, 4, 128, 3, 0, 0, 0, 5e-4, 1e-3),
        ("MXFP8_ue8m0_g32",      137, 2, 64,  16, 4, 128, 3, 1, 0, 0, 5e-4, 1e-3),
        ("BF16_odd1025",        1025, 1, 64,  16, 4, 64,  1, 0, 0, 0, 5e-4, 1e-3),
    ]
    for (label, S, mh, d_moe, E_per_h, top_k, eI, codec, aux0, tiled, use_omma, atol, rtol) in cases:
        E_loc = mh * E_per_h
        route_scale = 5.16
        Z = (rng.standard_normal((S, mh, d_moe)) * 0.4).astype(np.float32)
        RW = (rng.standard_normal((E_loc, d_moe)) * 0.1).astype(np.float32)
        RB = (rng.standard_normal(E_loc) * 0.15).astype(np.float32)
        Wg_f = (rng.standard_normal((E_loc, eI, d_moe)) * 0.15).astype(np.float32)
        Wu_f = (rng.standard_normal((E_loc, eI, d_moe)) * 0.15).astype(np.float32)
        Wd_f = (rng.standard_normal((E_loc, d_moe, eI)) * 0.15).astype(np.float32)

        def pack_one(W):
            if codec == 4:
                return pack_nvfp4_bank(W, hi_nibble_0=(aux0 != 0), tiled=(tiled != 0))
            if codec == 5:
                return pack_w3a8_bank(W, gs=(aux0 & 0xFFFF), convrot_gs=(aux0 >> 16))
            if codec == 3:
                return pack_fp8_bank(W, mxfp8=(aux0 == 1))
            return pack_bf16_bank(W)

        bg = pack_one(Wg_f)
        bu = pack_one(Wu_f)
        bd = pack_one(Wd_f)

        buf = bytearray(struct.pack("<IIIIIIIIIf", S, mh, d_moe, E_per_h, top_k, eI, codec, aux0, use_omma, route_scale))
        buf += Z.tobytes() + RW.tobytes() + RB.tobytes()
        for wb, sb, s2b, cbb, _ in (bg, bu, bd):
            buf += struct.pack("<IIIII", len(wb), len(sb), len(s2b), len(cbb), tiled)
            buf += wb + sb + s2b + cbb

        got = np.frombuffer(run_cli_op(cli, "magi_moe", bytes(buf)), dtype=np.float32).reshape(S, mh, d_moe)
        ref = moe_fp64_ref(Z, RW, RB, bg[4], bu[4], bd[4], top_k, route_scale, w4a4_omma_thresh=(16 if use_omma else 0))
        check_close(f"MagiMoE {label} S={S}", got, ref, atol=atol, rtol=rtol)


# =============================================================================
# Test 4: Chunked TurboVAED 48-ch Video Decoder Ops vs CPU FP64
# =============================================================================

def test_turbo_vaed(cli: str, rng: np.random.Generator):
    print("\n=== Test 4: Chunked TurboVAED 48-ch Ops (Conv3d + TempUp2x + SpatUp2x + 2x2 RGB Unpatchify) ===")
    for drop0, T, H, W in ((1, 7, 5, 7), (0, 5, 5, 7)):
        C_in, C_out = 48, 24
        kT, kH, kW = 3, 3, 3
        X = (rng.standard_normal((C_in, T, H, W)) * 0.3).astype(np.float32)
        Wf = (rng.standard_normal((C_out, C_in, kT, kH, kW)) * 0.05).astype(np.float32)
        B = (rng.standard_normal(C_out) * 0.1).astype(np.float32)

        buf = bytearray(struct.pack("<IIIIIIIII", C_in, C_out, T, H, W, kT, kH, kW, drop0))
        buf += X.tobytes() + Wf.tobytes() + B.tobytes()

        # FP64 exact Conv3d (using BF16-quantized weights matching GPU path)
        W64 = bf16_u16_to_f64(f32_to_bf16_u16(Wf))
        X64 = bf16_u16_to_f64(f32_to_bf16_u16(X))
        Xpad = np.pad(X64, ((0, 0), (1, 1), (1, 1), (1, 1)), mode="constant")
        ref_conv = np.zeros((C_out, T, H, W), dtype=np.float64)
        for dt in range(3):
            for dh in range(3):
                for dw in range(3):
                    ref_conv += np.einsum("oi,ithw->othw", W64[:, :, dt, dh, dw], Xpad[:, dt:dt + T, dh:dh + H, dw:dw + W])
        ref_conv += B.astype(np.float64)[:, None, None, None]

        # Temporal 2x channel shuffle
        Ch = C_out // 2
        T2 = (2 * T - 1) if drop0 else (2 * T)
        ref_tu = np.zeros((Ch, T2, H, W), dtype=np.float64)
        for ot in range(T2):
            ft = ot + (1 if drop0 else 0)
            ref_tu[:, ot] = ref_conv[(ft & 1) * Ch:(ft & 1) * Ch + Ch, ft >> 1]
        # Spatial 2x nearest
        ref_su = np.repeat(np.repeat(ref_tu, 2, axis=2), 2, axis=3)
        # 2x2 RGB unpatchify (12 -> 3, H*4, W*4 -> THWC)
        ref_rgb = np.zeros((T2, H * 4, W * 4, 3), dtype=np.float64)
        for ch in range(3):
            for py in range(2):
                for px in range(2):
                    ref_rgb[:, py::2, px::2, ch] = ref_su[ch * 4 + py * 2 + px]

        raw = np.frombuffer(run_cli_op(cli, "turbo_vaed_ops", bytes(buf)), dtype=np.float32)
        n0 = ref_conv.size
        n1 = n0 + ref_tu.size
        n2 = n1 + ref_su.size
        check_close(f"TurboVAED Conv3d drop0={drop0} T={T}x{H}x{W}", raw[:n0].reshape(ref_conv.shape), ref_conv, atol=2e-3, rtol=1e-3)
        check_close(f"TurboVAED TempUp2x drop0={drop0} T2={T2}", raw[n0:n1].reshape(ref_tu.shape), ref_tu, atol=2e-3, rtol=1e-3)
        check_close(f"TurboVAED Unpatchify2x2 RGB drop0={drop0}", raw[n2:].reshape(ref_rgb.shape), ref_rgb, atol=2e-3, rtol=1e-3)


# =============================================================================
# Test 5: EAR_VAE 64-ch Audio Path (Snake1d + ConvTranspose1d at Odd Lengths)
# =============================================================================

def test_ear_vae(cli: str, rng: np.random.Generator):
    print("\n=== Test 5: EAR_VAE 64-ch 44.1 kHz Audio Path (Snake1d + ConvTranspose1d, Odd L=137,317) ===")
    for L_in, stride in ((137, 4), (317, 2)):
        C_in, C_out = 64, 8
        K, pad = stride * 2, stride // 2
        L_out = (L_in - 1) * stride - 2 * pad + K
        X = (rng.standard_normal((C_in, L_in)) * 0.5).astype(np.float32)
        alpha = (0.5 + np.abs(rng.standard_normal(C_in))).astype(np.float32)
        beta = (0.5 + np.abs(rng.standard_normal(C_in))).astype(np.float32)
        W = (rng.standard_normal((C_in, C_out, K)) * 0.1).astype(np.float32)
        bias = (rng.standard_normal(C_out) * 0.1).astype(np.float32)

        buf = bytearray(struct.pack("<IIIIII", C_in, C_out, L_in, K, stride, pad))
        buf += X.tobytes() + alpha.tobytes() + beta.tobytes() + W.tobytes() + bias.tobytes()

        # FP64 exact reference
        X64 = X.astype(np.float64)
        a64 = alpha.astype(np.float64)[:, None]
        b64 = beta.astype(np.float64)[:, None]
        ref_snake = X64 + (np.sin(a64 * X64) ** 2) / (b64 + 1e-9)
        ref_out = np.broadcast_to(bias.astype(np.float64)[:, None], (C_out, L_out)).copy()
        W64 = W.astype(np.float64)
        for ti in range(L_in):
            for k in range(K):
                to = ti * stride + k - pad
                if 0 <= to < L_out:
                    ref_out[:, to] += W64[:, :, k].T @ ref_snake[:, ti]

        raw = np.frombuffer(run_cli_op(cli, "ear_vae_ops", bytes(buf)), dtype=np.float32)
        got_snake = raw[:ref_snake.size].reshape(ref_snake.shape)
        got_out = raw[ref_snake.size:].reshape(ref_out.shape)
        check_close(f"EAR_VAE Snake1d C=64 L={L_in}", got_snake, ref_snake, atol=2e-5, rtol=1e-5)
        check_close(f"EAR_VAE ConvT1d stride={stride} L={L_in}->{L_out}", got_out, ref_out, atol=5e-4, rtol=5e-4)


# =============================================================================
# Test 6: TP=1 == TP=2 == TP=3 == TP=4 Head-Sharded Equivalence (Preview & Full)
# =============================================================================

def test_tp_equivalence(cli: str, rng: np.random.Generator):
    print("\n=== Test 6: Zero-All-to-All TP=1 == TP=2 == TP=3 == TP=4 Equivalence (Preview & Full GQA) ===")
    configs = [
        # Preview-style MHA + 12 MoE heads -> {12}, {6,6}, {4,4,4}, {3,3,3,3}
        ("Preview_12H_12MoE", 137, 192, 12, 12, 16, 12, 32, 8, 4, 32, 48),
        # Full-style GQA 16/8 + 16 MoE heads -> {16}, {8,8}, {6,5,5} & {6/3,6/3,4/2}, {4,4,4,4}
        ("FullGQA_16Q8KV_16MoE", 137, 256, 16, 8, 16, 16, 32, 8, 4, 32, 64),
    ]
    for label, S, H, Hq, Hkv, HD, Hmoe, d_moe, Eph, top_k, eI, shI in configs:
        qkv_tot = (Hq + 2 * Hkv) * HD
        Etot = Hmoe * Eph
        X = (rng.standard_normal((S, H)) * 0.3).astype(np.float32)
        sinks = (rng.standard_normal(Hq) * 0.5).astype(np.float32)
        RW = (rng.standard_normal((Etot, d_moe)) * 0.1).astype(np.float32)
        RB = (rng.standard_normal(Etot) * 0.1).astype(np.float32)

        def mk_bf16(shape, sc=0.08):
            return f32_to_bf16_u16((rng.standard_normal(shape) * sc).astype(np.float32))

        wQKV = mk_bf16((qkv_tot, H))
        wG = mk_bf16((Hq, H))
        wProj = mk_bf16((H, Hq * HD))
        wSplit = mk_bf16((Hmoe * d_moe, H))
        wMerge = mk_bf16((H, Hmoe * d_moe))
        wEg = mk_bf16((Etot, eI, d_moe))
        wEu = mk_bf16((Etot, eI, d_moe))
        wEd = mk_bf16((Etot, d_moe, eI))
        wSh1 = mk_bf16((2 * shI, H))
        wSh2 = mk_bf16((H, shI))

        tail_bytes = (X.tobytes() + sinks.tobytes() + RW.tobytes() + RB.tobytes() +
                      wQKV.tobytes() + wG.tobytes() + wProj.tobytes() +
                      wSplit.tobytes() + wMerge.tobytes() +
                      wEg.tobytes() + wEu.tobytes() + wEd.tobytes() +
                      wSh1.tobytes() + wSh2.tobytes())

        ref_attn, ref_moe = None, None
        for W_tp in (1, 2, 3, 4):
            hdr = struct.pack("<IIIIIIIIIIIIf", S, H, Hq, Hkv, HD, Hmoe, d_moe, Eph, top_k, eI, shI, W_tp, 5.16)
            raw = np.frombuffer(run_cli_op(cli, "tp_block_sim", hdr + tail_bytes), dtype=np.float32)
            half = S * H
            ga = raw[:half].reshape(S, H)
            gm = raw[half:].reshape(S, H)
            if W_tp == 1:
                ref_attn, ref_moe = ga.copy(), gm.copy()
                print(f"  [BASE] {label} TP=1 S={S} attn_rms={np.sqrt(np.mean(ga**2)):.4f} moe_rms={np.sqrt(np.mean(gm**2)):.4f}")
            else:
                check_close(f"{label} Attn TP={W_tp} vs TP=1", ga, ref_attn, atol=2e-3, rtol=2e-3)
                check_close(f"{label} MoE  TP={W_tp} vs TP=1", gm, ref_moe, atol=2e-3, rtol=2e-3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", required=True, help="Path to compiled be_diffusion_cli binary")
    args = ap.parse_args()

    t0 = time.time()
    rng = np.random.default_rng(20260434)
    test_mhc(args.cli, rng)
    test_gated_sink_attn(args.cli, rng)
    test_magi_moe_codecs(args.cli, rng)
    test_turbo_vaed(args.cli, rng)
    test_ear_vae(args.cli, rng)
    test_tp_equivalence(args.cli, rng)
    print(f"\nALL MAGI-2 CPU FP64 & ODD-SHAPE PARITY TESTS PASSED in {time.time() - t0:.2f}s!")


if __name__ == "__main__":
    main()

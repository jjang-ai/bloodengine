"""GDN (Gated DeltaNet) hybrid layer with 2 key heads and 4 value heads.

Exercises the Spark GGUF loader's GDN path on the CPU host loader (no GPU):
  * ssm_a stores -exp(A_log); the loader must convert back to
    A_log = log(max(-x, 1e-30)) before the kernels apply exp themselves.
  * GGUF tiles value heads over key heads (value head v pairs with key head
    v % HK); the loader must regroup them into the grouped order the kernels
    expect, grouped[k*G + j] = tiled[k + j*HK] with G = HV/HK.

With HK=2 / HV=4 the regrouping is non-trivial, so a missing sign conversion
or a wrong permutation shows up in the printed A_LOG values.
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

CONV_DIM = HK * DK * 2 + HV * DV    # 2*8*2 + 4*8 = 64
V_DIM = HV * DV                      # 4*8 = 32

# ssm_a = -exp(A_log); one distinct value per value head so the tiled->grouped
# regrouping is observable in the printed A_LOG values.
SSM_A = [-0.5, -0.6, -0.7, -0.8]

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
    }
'''


def expected_a_log():
    """A_log = log(max(-ssm_a, 1e-30)), value heads regrouped tiled->grouped:
    grouped[slot(v)] with slot(v) = (v % HK) * (HV // HK) + (v // HK)."""
    g = HV // HK
    transformed = [math.log(max(-x, 1e-30)) for x in SSM_A]
    grouped = [0.0] * HV
    for v in range(HV):
        grouped[(v % HK) * g + (v // HK)] = transformed[v]
    return grouped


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
            bare.add(p + "ssm_a")                          # loader reads it bare
            bare.add(p + "ssm_dt.bias")

        host_loader.gguf(
            tmp / "gdn.gguf", ARCH,
            layers=layers,
            extra=extra,
            norms=norms,
            bare=bare,
            **{
                f"{ARCH}.ssm.group_count":    pack("<II", 4, HK),
                f"{ARCH}.ssm.time_step_rank": pack("<II", 4, HV),
                f"{ARCH}.ssm.state_size":     pack("<II", 4, DK),
                f"{ARCH}.ssm.conv_kernel":    pack("<II", 4, CONV_K),
            },
        )
        results = host_loader.load(tmp, tmp / "gdn.gguf")

        want = expected_a_log()
        for p in results:
            out = p.stdout
            assert "GDN_HK 2" in out, out
            assert "GDN_HV 4" in out, out
            assert "GDN_A_PTR 1" in out, out
            a_logs = [float(ln.split()[1]) for ln in out.splitlines() if ln.startswith("A_LOG")]
            assert len(a_logs) == HV, (a_logs, out)
            for got, exp in zip(a_logs, want):
                assert abs(got - exp) < 1e-5, (got, exp, out)
        print("spark_gguf_gdn: OK")


if __name__ == "__main__":
    main()
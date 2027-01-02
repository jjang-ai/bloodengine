"""Compare Gemma GGUF and safetensors settings and run row math serially on CPU."""
import json
import math
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory

from host_loader import build_loader, dense, gguf, load, rmsnorm_block, shard

kernels = (Path(__file__).resolve().parents[1] / "spark/spark_engine_kernels.cuh").read_text()


def kernel(name):
    start = kernels.rindex("static __global__", 0, kernels.index("void " + name + "("))
    return kernels[start:kernels.index("\n}", start) + 2]


# RMSNorm runs all lanes of a block. In the other kernels one thread visits every element.
cpu = r"""
struct { unsigned x, y; } blockIdx{}, threadIdx{}, blockDim{1, 1};
#define __launch_bounds__(x,y)
#define __syncthreads() ((void)0)
#define BE_PDL_ENTRY() ((void)0)
#define BE_PDL_TAIL() ((void)0)
#define warp_reduce_sum(x) (x)
#define rsqrtf(x) (1.f / sqrtf(x))
#define be_sincosf_zerostack sincosf
""" + "\n".join(map(kernel, ("k_eng_rope_rows", "k_eng_final_logits_post"))) + rmsnorm_block(("k_eng_rmsnorm_rows",), kernels)

inspect = r"""
    printf("%d %.9g %.9g %.9g %.9g %.9g %u", e->has_sandwich_norm, e->attn_softcap,
           e->final_softcap, e->rms_eps, e->post_norm_eps, e->embed_scale, e->mlp_act);
    auto norm = [&](const float* w, float eps) {
        float x[32]{}, y[32];
        x[31] = 0.01f;
        k_eng_rmsnorm_rows(x, w, y, 1, 32, eps, e->rmsnorm_unit_offset);
        printf(" %.9g", w ? y[31] : 0.f);
    };
    norm(e->d_final_norm, e->rms_eps);
    float logit = 60;
    k_eng_final_logits_post(&logit, 1, e->output_mult, e->final_softcap);
    printf(" %.9g", logit);
    for (const auto& l : e->layers) {
        float q[32]{};
        q[8] = 1;
        k_eng_rope_rows(q, nullptr, 1, 1, 32, 32, 137, nullptr,
                        l.rope_theta, l.rope_scale, l.rope_mscale, 0);
        printf(" %u %.9g %.9g", l.is_sliding ? l.window : 0u, l.rope_theta, q[24]);
        norm(l.d_in_norm, e->rms_eps);
        norm(l.d_post_attn_norm, e->post_norm_eps);
        norm(l.d_pre_ff_norm, e->rms_eps);
        norm(l.d_post_ff_norm, e->post_norm_eps);
        norm(l.d_q_norm, e->rms_eps);
        norm(l.d_k_norm, e->rms_eps);
    }
    printf(" %.9g", e->attn_scale_mult);
"""

with TemporaryDirectory() as directory:
    tmp = Path(directory)
    build_loader(tmp, inspect, extra=cpu)
    path = tmp / "gemma.gguf"

    def read(model):
        direct, buffered = load(tmp, model)
        assert direct.stdout == buffered.stdout
        return list(map(float, direct.stdout.split()))

    for arch, period in (("gemma2", 2), ("gemma3", 6)):
        theta = 10000 if period == 2 else 1000000
        eps = 1e-6
        cfg, weights = dense(7)
        cfg.update(model_type=arch, num_attention_heads=1, sliding_window=317,
                   rms_norm_eps=eps, rope_theta=theta)
        fields = {arch + ".attention.sliding_window": pack("<II", 4, 317),
                  arch + ".attention.layer_norm_rms_epsilon": pack("<If", 6, eps),
                  arch + ".rope.freq_base": pack("<If", 6, theta)}
        norms = [("input_layernorm", "attn_norm"), ("post_attention_layernorm", "post_attention_norm"),
                 ("pre_feedforward_layernorm", "ffn_norm"), ("post_feedforward_layernorm", "post_ffw_norm")]
        if arch == "gemma2":
            cfg.update(attn_logit_softcapping=50, final_logit_softcapping=30)
            fields["gemma2.attn_logit_softcapping"] = pack("<If", 6, 50)
            fields["gemma2.final_logit_softcapping"] = pack("<If", 6, 30)
        else:
            cfg.update(rope_local_base_freq=10000, layer_types=["sliding_attention"] * 5 +
                       ["full_attention", "sliding_attention"])
            fields["gemma3.rope.freq_base_swa"] = pack("<If", 6, 10000)
            norms += [("self_attn.q_norm", "attn_q_norm"), ("self_attn.k_norm", "attn_k_norm")]

        # GGUF has already folded the unit offset into each norm.
        st = {"model.norm.weight": -0.25}
        gg = {"output_norm": 0.75}
        for i in range(7):
            prefix = f"model.layers.{i}."
            for proj in ("q_proj", "o_proj"):
                weights[prefix + "self_attn." + proj + ".weight"] = [32, 32]
            for j, (name, key) in enumerate(norms):
                weight = prefix + name + ".weight"
                weights[weight] = [32]
                st[weight] = (j + 1) / 8
                gg[f"blk.{i}.{key}"] = 1 + st[weight]
        (tmp / "config.json").write_text(json.dumps(cfg))
        shard(tmp / "model.safetensors", weights, value=st)
        gguf(path, arch, norms=gg, **fields)
        expected = read(tmp)
        actual = read(path)
        assert actual == expected, (arch, actual[:18], expected[:18])

        rms = 0.01 / math.sqrt(0.01**2 / 32 + eps)
        caps = [50, 30] if period == 2 else [0, 0]
        reference = [1, *caps, eps, eps, math.sqrt(32), 1, 0.75 * rms,
                     30 * math.tanh(2) if period == 2 else 60]
        for i in range(7):
            local = (i + 1) % period != 0
            base = 10000 if local else theta
            reference.extend([317 if local else 0, base, math.sin(137 / math.sqrt(base))])
            reference.extend(rms * (1 + (j + 1) / 8) if j < len(norms) else 0 for j in range(6))
        reference.append(1)
        assert len(actual) == len(reference)
        for got, want in zip(actual, reference):
            assert math.isclose(got, want, rel_tol=1e-6), (arch, got, want)

        # Old minimal files have neither extra norms nor optional caps or local base.
        gguf(path, arch, **{arch + ".attention.sliding_window": pack("<II", 4, 137),
                            arch + ".rope.freq_base": pack("<If", 6, theta)})
        fallback = read(path)
        assert fallback[1:3] == [0, 0] and fallback[10] == 10000
        assert fallback[7] > 0 and fallback[14:16] == [0, 0]

    # Gemma 3 from 4B up stretches only the global layers. Files from before the
    # local rotary key use 10000 for the local ones. Gemma 2 stretches all layers.
    errors = []
    for arch, period, theta in (("gemma3", 6, 1000000), ("gemma2", 2, 10000)):
        cfg, weights = dense(7)
        full = [(i + 1) % period == 0 for i in range(7)]
        cfg.update(model_type=arch, num_attention_heads=1, sliding_window=317, rope_theta=theta,
                   rope_scaling=dict(rope_type="linear", factor=8),
                   layer_types=["full_attention" if f else "sliding_attention" for f in full])
        for i in range(7):
            for proj in ("q_proj", "o_proj"):
                weights[f"model.layers.{i}.self_attn.{proj}.weight"] = [32, 32]
        (tmp / "config.json").write_text(json.dumps(cfg))
        shard(tmp / "model.safetensors", weights)
        gguf(path, arch, **{arch + ".attention.sliding_window": pack("<II", 4, 317),
                            arch + ".rope.freq_base": pack("<If", 6, theta),
                            arch + ".rope.scaling.type": pack("<IQ6s", 8, 6, b"linear"),
                            arch + ".rope.scaling.factor": pack("<If", 6, 8)})
        for model in (tmp, path):
            got = read(model)
            for i in range(7):
                base = theta if full[i] else 10000
                pos = 137 / 8 if full[i] or arch == "gemma2" else 137
                want = [0 if full[i] else 317, base, math.sin(pos / math.sqrt(base))]
                row = got[9 + 9 * i:12 + 9 * i]
                if not all(math.isclose(a, b, rel_tol=1e-6) for a, b in zip(row, want)):
                    errors.append((arch, model.name, i, row, want))

    # Only 27B divides attention scores by another width than the head's.
    # The file has no key for it, so the layer count tells.
    for arch, layers in (("gemma2", 46), ("gemma3", 62), ("gemma2", 42), ("gemma3", 48)):
        gguf(path, arch, layers=layers, **{arch + ".attention.head_count": pack("<II", 4, 2),
                                          arch + ".attention.head_count_kv": pack("<II", 4, 2),
                                          arch + ".attention.key_length": pack("<II", 4, 32),
                                          arch + ".attention.value_length": pack("<II", 4, 32)}, heads=2)
        want = math.sqrt(2) if layers in (46, 62) else 1
        if not math.isclose(read(path)[-1], want, rel_tol=1e-6):
            errors.append((arch, layers, read(path)[-1], want))
    assert not errors, errors

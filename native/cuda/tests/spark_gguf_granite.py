"""Run the scale-dependent parts of Spark's ordinary and ragged Granite paths on CPU."""
import json
import math
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory

from host_loader import build_loader, dense, forward_source, gguf, load, rmsnorm_block, shard

kernels = (Path(__file__).resolve().parents[1] / "spark/spark_engine_kernels.cuh").read_text()
ops = ("k_eng_embed_dense", "k_eng_add_rmsnorm_rows", "k_eng_add_f32",
       "k_eng_add_scaled_f32", "k_eng_final_logits_post", "k_eng_sdpa_fp8")


def launch(match):
    name, args = match.group().split("<<<", 1)
    if name in ops:
        return name + args.split(">>>", 1)[1]
    if name == "k_spark_fp8_sdpa_ragged_batch":
        return "scale = bd.inv_sqrt_d;"
    return "(void)0;"


# Visit the first channel of row zero. The fused RMSNorm runs all lanes of its block.
cpu = r"""
static dim3 blockIdx(0,0), threadIdx(0,0), blockDim(1);
static float scale;
static float fp8_e4m3_to_f32(uint8_t v) { return v == 0x38 ? 1.f : 0.f; }
static float sigmoid_f32(float x) { return 1.f / (1.f + expf(-x)); }
#define BE_PDL_ENTRY() ((void)0)
#define BE_PDL_TAIL() ((void)0)
#define __syncthreads() ((void)0)
#define warp_reduce_sum(x) (x)
#define rsqrtf(x) (1.f / sqrtf(x))
"""
cpu += rmsnorm_block(("k_eng_add_rmsnorm_rows",), kernels)
for op in ops:
    if op == "k_eng_add_rmsnorm_rows":
        continue
    start = kernels.index("void " + op + "(")
    cpu += kernels[start:kernels.index("\n}", start) + 2] + "\n"

# Stand in for the attention output, feed-forward and vocabulary projections.
host = forward_source(launch).replace("#define run_linear(...) ((void)0)", r"""
#define run_linear(e,w,x,y,...) do { \
    if ((y) == e->d_o) *(y) = 2; \
    if ((y) == e->d_down) *(y) = -0.5f; \
    if ((y) == e->d_logits) *(y) = 24; \
} while (0)
""").replace("#define run_lm_head_argmax(...) ((void)0)", r"""
#define run_lm_head_argmax(e,x,w) do { \
    *e->d_logits = 24; \
    k_eng_final_logits_post(e->d_logits, 1, e->output_mult, e->final_softcap); \
} while (0)
""")
check = r"""
    printf("%.9g %.9g %.9g %.9g", e->embed_scale, e->direct_attn_scale,
           e->residual_mult, e->output_mult);
    assert(e->embed_tokens.kind == MAT_F32);
    static_cast<float*>(e->embed_tokens.d_w)[0] = 0.25f;
    int32_t ids[137] = {};
    // Two keys and values, 0 and 1. Only lane zero contributes to the dot product.
    e->d_q[0] = 16;
    for (auto& layer : e->layers) {
        static_cast<uint8_t*>(layer.d_k_cache)[32] = 0x38;
        static_cast<uint8_t*>(layer.d_v_cache)[32] = 0x38;
        layer.d_k_scale[1] = layer.d_v_scale[1] = 1;
    }
    assert(forward_causal_internal(e, ids, 1, 1, nullptr, 0, true));
    printf(" %.9g %.9g %.9g", e->d_x[0], e->d_attn[0], e->d_logits[0]);
    scale = 0;
    assert(be_engine_bench_batch(e, 3, ids, 137, 1, nullptr, nullptr) == BE_OK);
    printf(" %.9g %.9g %.9g", e->d_x[0], scale, e->d_logits[0]);
"""

with TemporaryDirectory() as directory:
    tmp = Path(directory)
    build_loader(tmp, check, setup="opts.max_batch_size=3;", extra=cpu + host)
    cfg, weights = dense(7)
    cfg.update(model_type="granite", num_attention_heads=1)
    for name in weights:
        if "self_attn" in name:
            weights[name] = [32, 32]
    shard(tmp / "model.safetensors", weights, value=0)
    path = tmp / "granite.gguf"

    def read(model):
        direct, buffered = load(tmp, model)
        assert direct.stdout == buffered.stdout
        return list(map(float, direct.stdout.split()))

    def compare(embed=1, attn=0, residual=1, divisor=1, arch="granite"):
        fields = {}
        for name, value, default in (("embedding_scale", embed, 1), ("attention.scale", attn, 0),
                                     ("residual_scale", residual, 1), ("logit_scale", divisor, 1)):
            if value != default:
                fields[arch + "." + name] = pack("<If", 6, value)
        gguf(path, arch, **fields)
        if arch != "granite":
            embed, attn, residual, divisor = 1, 0, 1, 1
        config = dict(cfg, model_type=arch, embedding_multiplier=embed, attention_multiplier=attn,
                      residual_multiplier=residual, logits_scaling=divisor)
        (tmp / "config.json").write_text(json.dumps(config))
        actual, expected = read(path), read(tmp)
        assert actual == expected, (actual, expected)
        # Seven blocks, each adding the two scaled projection outputs.
        row = [0.25 * embed + 7 * residual * (2 - 0.5), attn or 1 / math.sqrt(32), 24 / divisor]
        attention = 1 / (1 + math.exp(-16 * row[1]))
        reference = [embed, attn, residual, 1 / divisor, row[0], attention, row[2]] + row
        assert len(reference) == len(actual)
        for got, want in zip(actual, reference):
            assert math.isclose(got, want, rel_tol=1e-6), (got, want)

    compare(12, 0.015625, 0.22, 8)
    compare(4, 0.1, 0.2, 3)
    compare(embed=4)
    compare(attn=0.1)
    compare(residual=0.2)
    compare(divisor=8)
    compare()
    compare(4, 0.1, 0.2, 1, "llama")
    defaults = read(path)
    gguf(path, "granite", **{"granite.logit_scale": pack("<If", 6, 0),
                            "granite.attention.scale": pack("<If", 6, math.inf),
                            "granite.embedding_scale": pack("<If", 6, math.nan)})
    assert read(path) == defaults

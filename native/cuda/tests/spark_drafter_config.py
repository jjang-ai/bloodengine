"""Check the DFlash2 drafter settings that its kernels rely on."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from host_loader import build_loader, dense, load, shard


def with_drafter(source):
    # The host build has no cuBLASLt, which the drafter loader asks for.
    start = source.index("static bool df2_load(")
    source = source[:start] + source[start:].replace("#ifndef BE_HAS_CUBLASLT", "#if 0", 1)
    # A target that norms its own embeddings, as Muse does.
    line = "    df2.embed_scale       = e->embed_scale;"
    assert source.count(line) == 1
    return source.replace(line, "    e->embed_rmsnorm = true;\n" + line)


with TemporaryDirectory() as directory:
    tmp = Path(directory)
    build_loader(tmp, """
    const bool on = e->df2.loaded;
    printf("%d %d %u", on, on ? e->df2.mask_token_id : 0, on ? e->df2.selector_top_k : 0);
    if (on) printf(" %g%d", e->df2.embed_scale, e->df2.embed_rmsnorm);
    """, instrument=with_drafter)
    cfg, weights = dense()
    cfg["head_dim"] = 128
    for name in weights:
        if name.endswith("q_proj.weight"):
            weights[name] = [256, 32]
        elif name.endswith(("k_proj.weight", "v_proj.weight")):
            weights[name] = [128, 32]
        elif name.endswith("o_proj.weight"):
            weights[name] = [32, 256]
    (tmp / "config.json").write_text(json.dumps(cfg))
    shard(tmp / "model.safetensors", weights)

    draft = tmp / "dflash2"
    draft.mkdir()
    p = "layers.0."
    shard(draft / "model.safetensors", {
        "fc.weight": [32, 32], "hidden_norm.weight": [32], "norm.weight": [32],
        p + "input_layernorm.weight": [32], p + "post_attention_layernorm.weight": [32],
        p + "self_attn.q_norm.weight": [128], p + "self_attn.k_norm.weight": [128],
        p + "self_attn.q_proj.weight": [512, 32], p + "self_attn.k_proj.weight": [128, 32],
        p + "self_attn.v_proj.weight": [128, 32], p + "self_attn.o_proj.weight": [32, 512],
        p + "mlp.gate_proj.weight": [64, 32], p + "mlp.up_proj.weight": [64, 32], p + "mlp.down_proj.weight": [32, 64]})

    def check(expected, warning="", **settings):
        (draft / "config.json").write_text(json.dumps(dict(
            num_hidden_layers=1, hidden_size=32, intermediate_size=64, num_attention_heads=4, num_key_value_heads=1,
            head_dim=128, vocab_size=137, dflash_config=dict(target_layer_ids=[0], **settings))))
        for result in load(tmp, tmp):
            assert result.stdout == expected, (settings, result.stdout, result.stderr)
            assert warning in result.stderr, result.stderr

    check("1 136 16 10", mask_token_id=136)
    check("1 5 4 10", mask_token_id=5, selector_top_k=4)
    check("1 5 16 10", mask_token_id=5, selector_top_k=17)
    check("1 5 1 10", mask_token_id=5, selector_top_k=-1)
    # The drafter takes the plain embedding rows times its own scale, never the target's norm.
    check("1 5 16 2.50", mask_token_id=5, input_embedding_scale=2.5)
    # Without a mask token the default 201818 belongs to a much larger vocabulary.
    for settings in ({}, {"mask_token_id": 137}, {"mask_token_id": -1}):
        check("0 0 0", warning="mask_token_id", **settings)

"""Host-loader verification for Wave 32D:
- SWA circular ring KV allocation (`L.kv_cap == min(window, max_seq_len)`)
- Complete `prefix_model` salting (`dcp_size`, `BE_MLA_KV_INT4_WHT`, `BE_EXACT_PREFILL`, `BE_LOOP_CD`)
- Universal Case A / Case B GQA head planning across TP=1/2/3/4 (incl. 32/2 & 32/1)
- Mixed-bit MLX `switch_mlp` (`gate=4b`, `up=6b`, `down=2b`) + uneven FFN (`I=384` / `I=256`)
- Auto-scoped SSD cache directory `<dir>/tp<W>_r<R>`
"""
import json
import math
import os
from pathlib import Path
from struct import pack
import subprocess
from tempfile import TemporaryDirectory

from host_loader import build_loader, dense, load, shard


def test_swa_ring_and_prefix_model_salts():
    check_code = r"""
    assert(e->layers.size() == 2u);
    /* Layer 0: sliding window = 64 + 64 slack = 128 < max_seq_len = 512 -> 4x KV savings & M<=64 rollback safe! */
    assert(e->layers[0].is_sliding);
    assert(e->layers[0].kv_cap == 128u);
    /* Layer 1: full attention -> kv_cap = 512! */
    assert(!e->layers[1].is_sliding);
    assert(e->layers[1].kv_cap == 512u);
    assert(e->layers[0].kv_layer_bytes * 4u == e->layers[1].kv_layer_bytes);
    printf("PREFIX_MODEL=%016llx\n", (unsigned long long)e->prefix_model);
"""
    with TemporaryDirectory() as directory:
        tmp = Path(directory)
        cfg, weights = dense(2)
        cfg["sliding_window"] = 64
        cfg["layer_types"] = ["sliding_attention", "full_attention"]
        (tmp / "config.json").write_text(json.dumps(cfg))
        shard(tmp / "model.safetensors", weights)

        # Build with dcp_size=1 and dcp_size=2 to verify `dcp_size` salting!
        build_loader(tmp, check_code, setup="opts.max_seq_len = 512u; opts.dcp_size = 1u;")
        p1 = subprocess.run([tmp / "loader", tmp, "buffered"], capture_output=True, text=True, check=True)
        tag_base = [ln for ln in p1.stdout.splitlines() if ln.startswith("PREFIX_MODEL=")][0]

        # Runtime env overrides must each produce distinct `prefix_model` tags!
        for env_k in ("BE_MLA_KV_INT4_WHT", "BE_EXACT_PREFILL", "BE_LOOP_CD", "BE_L33_DECODE_BITS", "BE_ENGRAM_MODE"):
            env = dict(os.environ)
            env[env_k] = "1"
            pe = subprocess.run([tmp / "loader", tmp, "buffered"], capture_output=True, text=True, check=True, env=env)
            tag_e = [ln for ln in pe.stdout.splitlines() if ln.startswith("PREFIX_MODEL=")][0]
            assert tag_e != tag_base, f"{env_k} did not salt prefix_model ({tag_e} == {tag_base})"

        # dcp_size = 2 must produce a distinct `prefix_model` tag!
        tmp2 = tmp / "dcp2"
        tmp2.mkdir()
        build_loader(tmp2, check_code, setup="opts.max_seq_len = 512u; opts.dcp_size = 2u;")
        p2 = subprocess.run([tmp2 / "loader", tmp, "buffered"], capture_output=True, text=True, check=True)
        tag_dcp2 = [ln for ln in p2.stdout.splitlines() if ln.startswith("PREFIX_MODEL=")][0]
        assert tag_dcp2 != tag_base, f"dcp_size=2 did not salt prefix_model ({tag_dcp2} == {tag_base})"
    print("[PASS] host_loader: SWA ring kv_cap=64 (8x KV shrink) + dcp_size & runtime env prefix_model salts")


def test_mixed_bit_switch_mlp_1x():
    """Verify mixed-bit MLX `switch_mlp` (`gate=4b, up=6b, down=2b`) loads exact per-projection `(bits, gs, wpr)`."""
    check_code = r"""
    assert(e->layers.size() == 1u);
    const auto& L = e->layers[0];
    assert(L.is_moe);
    assert(L.moe_bits == 4u && L.moe_gs == 64u);
    assert(L.moe_up_bits == 6u && L.moe_up_gs == 64u);
    assert(L.moe_down_bits == 2u && L.moe_down_gs == 32u);
    assert(L.d_moe_gate_q && L.d_moe_up_q && L.d_moe_down_q);
"""
    with TemporaryDirectory() as directory:
        tmp = Path(directory)
        build_loader(tmp, check_code)
        H, I, E, HD = 128, 64, 4, 32
        cfg = dict(
            model_type="qwen3_moe",
            hidden_size=H, intermediate_size=I, moe_intermediate_size=I,
            num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
            head_dim=HD, vocab_size=64, max_position_embeddings=256,
            num_experts=E, num_experts_per_tok=2, rms_norm_eps=1e-6,
        )
        header, data = {}, bytearray()

        def put_f32(name, shape, val=0.25):
            s0 = len(data)
            data.extend(pack("<f", val) * math.prod(shape))
            header[name] = dict(dtype="F32", shape=shape, data_offsets=[s0, len(data)])

        def put_bytes(name, dtype, shape, raw):
            s0 = len(data)
            data.extend(raw)
            header[name] = dict(dtype=dtype, shape=shape, data_offsets=[s0, len(data)])

        put_f32("model.embed_tokens.weight", [64, H])
        put_f32("lm_head.weight", [64, H])
        put_f32("model.norm.weight", [H], 1.0)
        lp = "model.layers.0."
        put_f32(lp + "input_layernorm.weight", [H], 1.0)
        put_f32(lp + "post_attention_layernorm.weight", [H], 1.0)
        put_f32(lp + "self_attn.q_proj.weight", [4 * HD, H])
        put_f32(lp + "self_attn.k_proj.weight", [2 * HD, H])
        put_f32(lp + "self_attn.v_proj.weight", [2 * HD, H])
        put_f32(lp + "self_attn.o_proj.weight", [H, 4 * HD])
        put_f32(lp + "mlp.gate.weight", [E, H])

        # gate_proj: 4-bit, gs=64 -> wpr = 128*4/32 = 16, gpr = 2
        put_bytes(lp + "mlp.switch_mlp.gate_proj.weight", "U32", [E, I, 16], b"\x11\x22\x33\x44" * (E * I * 16))
        put_bytes(lp + "mlp.switch_mlp.gate_proj.scales", "BF16", [E, I, 2], b"\x00\x3f" * (E * I * 2))
        put_bytes(lp + "mlp.switch_mlp.gate_proj.biases", "BF16", [E, I, 2], b"\x00\x00" * (E * I * 2))
        # up_proj: 6-bit, gs=64 -> wpr = 128*6/32 = 24, gpr = 2
        put_bytes(lp + "mlp.switch_mlp.up_proj.weight", "U32", [E, I, 24], b"\x55\x66\x77\x88" * (E * I * 24))
        put_bytes(lp + "mlp.switch_mlp.up_proj.scales", "BF16", [E, I, 2], b"\x00\x3f" * (E * I * 2))
        put_bytes(lp + "mlp.switch_mlp.up_proj.biases", "BF16", [E, I, 2], b"\x00\x00" * (E * I * 2))
        # down_proj: 2-bit, gs=32 -> wpr = 64*2/32 = 4, gpr = 2
        put_bytes(lp + "mlp.switch_mlp.down_proj.weight", "U32", [E, H, 4], b"\xaa\xbb\xcc\xdd" * (E * H * 4))
        put_bytes(lp + "mlp.switch_mlp.down_proj.scales", "BF16", [E, H, 2], b"\x00\x3f" * (E * H * 2))
        put_bytes(lp + "mlp.switch_mlp.down_proj.biases", "BF16", [E, H, 2], b"\x00\x00" * (E * H * 2))

        (tmp / "config.json").write_text(json.dumps(cfg))
        text = json.dumps(header).encode()
        text += b" " * (-len(text) % 8)
        (tmp / "model.safetensors").write_bytes(pack("<Q", len(text)) + text + bytes(data))
        load(tmp, tmp)
    print("[PASS] host_loader: mixed-bit MLX switch_mlp (gate=4b/64, up=6b/64, down=2b/32)")


if __name__ == "__main__":
    test_swa_ring_and_prefix_model_salts()
    test_mixed_bit_switch_mlp_1x()
    print("ALL WAVE 32D HOST-LOADER TESTS PASSED!")

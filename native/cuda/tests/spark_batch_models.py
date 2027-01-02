"""Check on the CPU that batch decode runs models beyond plain dense attention through the full forward pass."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from host_loader import build_loader, dense, forward_source, load, shard

CHECK = r"""
    int32_t ids[137] = {1, 2, 0, 3, 1, 2}, first[3];
    const uint32_t B = 3, steps = 4, H = e->info.hidden_size;
    auto& layer = e->layers[0];
    // Two layer sums per prompt, then two per step: batched rows together, others one slot at a time.
    auto check = [&](const char* name, bool batched) {
        calls = heads = 0;
        const int rc = be_engine_bench_batch(e, B, ids, 137, steps, first, nullptr);
        const unsigned want = 2 * B + 2 * steps * (batched ? 1 : B);
        if (rc != BE_OK || calls != want || heads != B * (steps + 1) || elems != (batched ? B : 1) * H) {
            fprintf(stderr, "%s: rc %d, %u sums, expected %u\n", name, rc, calls, want);
            exit(3);
        }
    };
    check("dense", true);
    // The heads fail to join in the last step.
    heads = 0;
    head_fails = B * (steps + 1);
    assert(be_engine_bench_batch(e, B, ids, 137, steps, first, nullptr) == BE_ERR_COMM_FAILED);
    head_fails = 0;
    #define CASE(field, value) { auto old = field; field = value; check(#field, false); field = old; }
    CASE(layer.is_moe, true)
    CASE(layer.fused_q_gate, true)
    CASE(layer.qk_norm_full_row, true)
    CASE(e->embed_tokens.d_signs, e->d_x)
    CASE(e->embed_tokens.kind, MAT_MXFP8)
    CASE(e->opts.kv_mode, BE_KV_TQ4)
    // NVFP4 and MXFP4 files may hold the embeddings in 4 bits too.
    const auto kind = e->embed_tokens.kind;
    e->embed_tokens.kind = MAT_FP4_MICRO;
    check("4-bit embeddings", true);
    e->embed_tokens.kind = kind;
    // BF16 chat memory: up to 16 chats, when the build has the kernels a lone chat takes. 4 bits never.
    assert(batch_decode_kv_ok(e, 64));
    e->opts.kv_mode = BE_KV_BF16;
#ifdef BE_HAS_CUBLASLT
    assert(batch_decode_kv_ok(e, 16) && !batch_decode_kv_ok(e, 17));
    layer.interleaved_rope = true;
    assert(!batch_decode_kv_ok(e, 1));
    layer.interleaved_rope = false;
    // A sliding-window ring, or K/V that every Spark keeps in full: for heads of 128 only.
    const uint32_t hd = e->info.head_dim, rope_dim = e->rope_dim, kv_cap = layer.kv_cap;
    for (const bool ring : {true, false}) {
        layer.kv_cap = ring ? e->opts.max_seq_len - 1 : kv_cap;
        e->kv_replicated_all_ranks = !ring;
        e->rope_dim = e->info.head_dim = 64;
        assert(!batch_decode_kv_ok(e, 2));
        e->rope_dim = e->info.head_dim = 128;
        assert(batch_decode_kv_ok(e, 2));
    }
    e->kv_replicated_all_ranks = false; e->info.head_dim = hd; e->rope_dim = rope_dim; layer.kv_cap = kv_cap;
#else
    assert(!batch_decode_kv_ok(e, 1));
#endif
    e->opts.kv_mode = BE_KV_TQ4;
    assert(!batch_decode_kv_ok(e, 1));
    e->opts.kv_mode = BE_KV_FP8_DEFAULT;
    for (uint32_t kind = 1; kind <= 4; ++kind) {
        e->frontier_kind = kind;
        assert(be_engine_bench_batch(e, B, ids, 137, steps, first, nullptr) == BE_ERR_UNAVAILABLE);
        assert(!batch_decode_covers(e));
    }
    e->frontier_kind = 0;
    layer.kind = LAYER_MLA;
    e->mla_q_lora = 1;
    check("latent attention", false);
    for (auto kind : {LAYER_SHORTCONV, LAYER_GDN}) {
        layer.kind = kind;
        assert(be_engine_bench_batch(e, B, ids, 137, steps, first, nullptr) == BE_ERR_UNAVAILABLE);
        assert(be_engine_bench_batch(e, 1, ids, 137, steps, first, nullptr) == BE_OK);
    }
"""

with TemporaryDirectory() as directory:
    tmp = Path(directory)
    # Every token must come from the shared head, which also joins the parts of several Sparks.
    source = forward_source().replace("#define run_lm_head_argmax(...) ((void)0)",
                                      "static unsigned heads, head_fails;\n"
                                      "#define run_lm_head_argmax(e, ...) ((void)(++heads == head_fails && (e->roce_fault = true)))")
    build_loader(tmp, CHECK, extra=source, setup="opts.tp_world_size=2; opts.max_batch_size=3;")
    cfg, weights = dense()
    cfg.update(num_key_value_heads=2, intermediate_size=318)
    for name in weights:
        if ".mlp." in name:
            weights[name] = [318 if d == 317 else d for d in weights[name]]
        elif ".k_proj." in name or ".v_proj." in name:
            weights[name] = [64, 32]
    (tmp / "config.json").write_text(json.dumps(cfg))
    shard(tmp / "model.safetensors", weights)
    load(tmp, tmp)

"""Check on the CPU that forward_logits returns every logit with the short-list head and with a split head,
and that it reports a stopped GPU instead of handing out the numbers of an earlier call."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from host_loader import build_loader, dense, forward_source, load, shard

CHECK = r"""
    const uint32_t vocab = e->info.vocab_size;
    int32_t id = 1;
    std::vector<float> logits(vocab, -1.f);
    assert(e->lm_head_sharded_b16 && e->lm_head.N == vocab / 2);
    for (unsigned rank : {0u, 1u}) for (bool short_list : {false, true}) {
        e->opts.tp_rank = rank;
        e->cert_head_ready = short_list;
        memset(e->d_logits, 0, vocab * 4);
        assert(be_engine_forward_logits(e, &id, 1, 0, logits.data()) == BE_OK && e->cert_head_ready == short_list);
        // The other rank's part stays 0 here, because the sum over the ranks is only counted.
        assert(last_sum == e->d_logits && elems == vocab);
        for (uint32_t i = 0; i < vocab; ++i) assert(logits[i] == (i / 16 % 2 == rank ? float(i + 1) : 0.f));
    }
    fail_at = calls + 3;  // two layer sums, then the logits
    assert(be_engine_forward_logits(e, &id, 1, 0, logits.data()) == BE_ERR_COMM_FAILED);
    fail_at = 0;
    e->roce_fault = false;
    assert(be_engine_forward_logits(e, &id, 1, 0, logits.data()) == BE_OK);
    gpu_stopped = true;
    assert(be_engine_forward_logits(e, &id, 1, 0, logits.data()) == BE_ERR_DISPATCH_FAILED);
    gpu_stopped = false;
"""
# The head's own rows get the number of the token they stand for.
HEAD = """static bool gpu_stopped = false;
#undef cudaStreamSynchronize
#define cudaStreamSynchronize(x) (gpu_stopped ? cudaErrorUnknown : cudaSuccess)
static void fill_logits(be_engine* e) {
    if (e->cert_head_ready) return;
    for (uint32_t r = 0; r < e->lm_head.N; ++r) e->d_logits[r] = float((r / 16 * 2 + e->opts.tp_rank) * 16 + r % 16 + 1);
}
#define run_lm_head_argmax(e, ...) fill_logits(e)
"""

with TemporaryDirectory() as directory:
    tmp = Path(directory)
    source = forward_source().replace("#define run_lm_head_argmax(...) ((void)0)\n", HEAD)
    build_loader(tmp, CHECK, extra=source, setup="opts.tp_world_size = 2;")
    cfg, weights = dense()
    cfg.update(vocab_size=96, num_key_value_heads=2, intermediate_size=318, tie_word_embeddings=False)
    for name in weights:
        if ".mlp." in name:
            weights[name] = [318 if d == 317 else d for d in weights[name]]
        elif ".k_proj." in name or ".v_proj." in name:
            weights[name] = [64, 32]
    weights["model.embed_tokens.weight"] = weights["lm_head.weight"] = [96, 32]
    (tmp / "config.json").write_text(json.dumps(cfg))
    shard(tmp / "model.safetensors", weights)
    load(tmp, tmp)

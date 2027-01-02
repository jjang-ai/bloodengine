"""CPU file tests for the public snapshot API and both generation caches."""
import json
import os
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

from host_loader import build_loader, dense, forward_source, shard

STUBS = r"""
// Swap the actual control messages between two CPU processes over local pipes.
static int32_t peer_vote(const void* msg, int* same) {
    if (!memcmp(msg, "BE_LOAD_READY_V1", 16) || !memcmp(msg, "BE_DRAFT_READY", 14) || !getenv("SEND") || !getenv("RECV")) {
        *same = 1;
        return BE_OK;
    }
    if (getenv("FAIL_VOTE")) return BE_ERR_COMM_FAILED;
    unsigned char peer[64];
    if (write(atoi(getenv("SEND")), msg, 64) != 64 ||
        read(atoi(getenv("RECV")), peer, 64) != 64) abort();
    *same = !memcmp(msg, peer, 64);
    return BE_OK;
}
#undef be_roce_agree_ctrl_64b
#define be_roce_agree_ctrl_64b(comm,msg,same) peer_vote(msg,same)
"""

SETUP = r"""
    opts.use_cuda_graph = 0;
    opts.max_seq_len = 317;
    opts.max_batch_size = 2;
    opts.kv_mode = atoi(getenv("KV"));
    opts.tp_world_size = atoi(getenv("TP"));
    opts.tp_rank = atoi(getenv("RANK"));
    opts.ssd_cache_dir = getenv("POOL");
"""

CHECK = r"""
    const char* path = getenv("PREFIX");
    int32_t prompt[317] = {}, token;
    prompt[0] = atoi(getenv("FIRST"));
    const uint32_t length = atoi(getenv("LENGTH"));
    uint32_t n = 0;
    be_gen_stats_t stats{};
    if (getenv("PARTIAL")) {
        // Fail the second GDN copy after the convolution has already landed.
        const bool pool = getenv("POOL") != nullptr;
        const unsigned slot = pool ? 1 : 0;
        auto& L = e->layers[1];
        assert(L.gdn_state_slots == 2 && L.d_gdn_ssm_st && L.d_gdn_conv_st);
        const size_t stride = (2 * L.gdn_hk * L.gdn_dk + L.gdn_hv * L.gdn_dv) * (L.gdn_conv_k - 1);
        float& conv = L.d_gdn_conv_st[stride * slot];
        float& peer = L.d_gdn_conv_st[stride * (1 - slot)];
        conv = 42;
        peer = 17;
        e->slot_recurrent_pos[slot] = length;
        if (pool) {
            assert(be_engine_save_prefix_verified_slot(e, slot, prompt, length, 0, nullptr,
                                                        nullptr, nullptr) == BE_OK);
            be_engine_drain_prefix_flusher(e);
        } else {
            assert(be_engine_save_kv_ssd(e, path, length, nullptr) == BE_OK);
        }
        auto load = [&] {
            if (!pool) return be_engine_load_kv_ssd(e, path, &n, nullptr);
            return be_engine_match_and_restore_prefix_slot(e, slot, prompt, length + 1,
                                                            nullptr, &n, nullptr, nullptr);
        };
        assert(be_engine_reset_slot_state(e, slot) == BE_OK);
        assert(load() == BE_OK && n == length && conv == 42);
        assert(be_engine_reset_slot_state(e, slot) == BE_OK && conv == 0);
        fail_dst = L.d_gdn_ssm_st + slot * L.gdn_hv * L.gdn_dk * L.gdn_dv;
        assert(load() == (pool ? BE_OK : BE_ERR_IO_FAILED));
        assert(!fail_dst && !n && !e->slot_recurrent_pos[slot]);
        const int after_tail = int(conv);
        if (!pool) {
            assert(be_engine_reset_slot_state(e, slot) == BE_OK);
            e->slot_recurrent_pos[slot] = length;
            assert(be_engine_save_kv_ssd(e, path, length, nullptr) == BE_OK);
        }
        // Repeat with a failure in the attention layer of the same slot.
        conv = 43;
        e->slot_recurrent_pos[slot] = length;
        auto& attn = e->layers[0];
        fail_dst = static_cast<uint8_t*>(attn.d_v_cache) +
                   size_t(slot) * opts.max_seq_len * e->kv_heads_loc * e->info.head_dim;
        assert(load() == (pool ? BE_OK : BE_ERR_IO_FAILED));
        assert(!fail_dst && !n);
        printf("%d %d %d\n", after_tail, int(conv), int(peer));
        be_engine_free(e);
        return 0;
    }
    // Give every byte of slot zero its own value in each layer, loop and buffer.
    // Prints 1 if exactly the first count positions hold them, 0 if all is empty, else 2.
    auto cache = [&](uint32_t count, bool fill) {
        const size_t heads = e->kv_heads_loc, dim = e->info.head_dim, scale = heads*(dim/32)*4;
        const size_t data = opts.kv_mode == BE_KV_BF16 ? heads*dim*2 :
                            opts.kv_mode == BE_KV_TQ4 ? heads*(dim/32)*16 : heads*dim;
        bool same = true, empty = true;
        for (size_t li = 0; li < e->layers.size(); ++li) {
            auto& L = e->layers[li];
            if (L.kind != LAYER_ATTN) continue;
            void* bases[] = {L.d_k_cache, L.d_v_cache, L.d_k_scale, L.d_v_scale};
            for (size_t b = 0; b < 4; ++b) {
                auto* p = static_cast<uint8_t*>(bases[b]);
                if (!p) { assert(b > 1 && opts.kv_mode == BE_KV_BF16); continue; }
                const size_t stride = b < 2 ? data : scale, slot = opts.max_seq_len*stride;
                for (size_t loop = 0; loop < e->num_loops; ++loop) {
                    for (size_t i = 0; i < slot*opts.max_batch_size; ++i) {
                        uint8_t& got = p[loop*opts.max_batch_size*slot+i];
                        const uint8_t want = i < count*stride ? 1+(i+i/251*7+li*31+b*57+loop*101)%251 : 0;
                        if (fill) got = want;
                        same &= got == want;
                        empty &= got == 0;
                    }
                }
            }
        }
        return empty ? 0 : same ? 1 : 2;
    };
    const bool seeded = getenv("SEED") != nullptr;
    if (seeded) cache(opts.max_seq_len, true);
    int status;
    if (getenv("RECURRENT")) {
        auto& rec = e->layers[1];
        float* state = rec.d_sc_state ? rec.d_sc_state : rec.d_gdn_ssm_st;
        state[0] = 42;
        status = be_engine_save_kv_ssd(e, path, length, nullptr);
        state[0] = 0;
        if (status == BE_OK) status = be_engine_load_kv_ssd(e, path, &n, nullptr);
        printf("%d %u %d %d\n", status, n, int(state[0]), int(rec.kind));
        be_engine_free(e);
        return 0;
    } else if (getenv("SAVE")) {
        status = be_engine_save_kv_ssd(e, path, length, nullptr);
    } else if (getenv("LEGACY_REHASH")) {
        FILE* fp = fopen(path, "r+b");
        assert(fp != nullptr);
        fseek(fp, 0, SEEK_END);
        const long fsz = ftell(fp);
        assert(fsz >= 4096);
        fseek(fp, 0, SEEK_SET);
        std::vector<uint8_t> raw(static_cast<size_t>(fsz));
        assert(fread(raw.data(), 1u, raw.size(), fp) == raw.size());
        auto* hdr = reinterpret_cast<SsdKvHeader*>(raw.data());
        hdr->flags &= ~kSsdKvFlagSum128;
        hdr->checksum  = be_ssd_fnv1a_64(raw.data() + sizeof(*hdr), hdr->payload_bytes);
        hdr->checksum2 = be_ssd_mix_64(raw.data() + sizeof(*hdr), hdr->payload_bytes);
        fseek(fp, 0, SEEK_SET);
        assert(fwrite(raw.data(), 1u, raw.size(), fp) == raw.size());
        fclose(fp);
        be_engine_free(e);
        printf("0 0 0\n");
        return 0;
    } else if (getenv("LOAD")) {
        status = be_engine_load_kv_ssd(e, path, &n, nullptr);
    } else {
        status = be_engine_generate(e, prompt, length, 1, -1, 0, path, &token, &n, &stats);
        n = stats.prefix_hit_tokens;
    }
    printf("%d %u %d\n", status, n, cache(seeded ? opts.max_seq_len : n, false));
"""


def model(path, kind="dense", value=0.25):
    path.mkdir(exist_ok=True)
    cfg, weights = dense(2)
    cfg.update(num_attention_heads=2, head_dim=32, intermediate_size=318, num_loops=2 if kind == "loop" else 1)
    for key in weights:
        if ".self_attn." in key:
            weights[key] = [64,32] if ".q_proj." in key else [32,64] if ".o_proj." in key else [32,32]
        elif ".mlp." in key:
            weights[key] = [318 if d == 317 else d for d in weights[key]]
    if kind in ("conv", "linear_attention"):
        cfg.update(layer_types=["full_attention", kind], linear_num_key_heads=1,
                   linear_num_value_heads=1, linear_key_head_dim=32, linear_value_head_dim=32)
        p = "model.layers.1."
        weights = {k: v for k, v in weights.items() if not k.startswith(p+"self_attn.")}
        if kind == "conv":
            weights.update({p+"conv.in_proj.weight": [96,32], p+"conv.conv.weight": [32,1,3],
                            p+"conv.out_proj.weight": [32,32]})
        else:
            for key, dims in (("in_proj_qkv.weight", [96,32]), ("in_proj_z.weight", [32,32]),
                              ("in_proj_a.weight", [1,32]), ("in_proj_b.weight", [1,32]),
                              ("out_proj.weight", [32,32]), ("conv1d.weight", [96,1,4]),
                              ("A_log", [1]), ("dt_bias", [1]), ("norm.weight", [32])):
                weights[p+"linear_attn."+key] = dims
    (path/"config.json").write_text(json.dumps(cfg))
    shard(path/"model.safetensors", weights, value=value)


def test(tmp):
    # Enable the real recurrent serializer for the partial-copy test only.
    extra = forward_source().replace(
        "#define cudaMemcpyAsync(a,b,n,k,s) (memcpy(a,b,n),cudaSuccess)",
        """static void* fail_dst;
static cudaError_t copy_data(void* dst, const void* src, size_t n) {
    if (fail_dst && dst == fail_dst) {
        fail_dst = nullptr;
        return cudaErrorInvalidValue;
    }
    memcpy(dst, src, n);
    return cudaSuccess;
}
#define cudaMemcpyAsync(a,b,n,k,s) copy_data(a,b,n)""")
    build_loader(tmp, CHECK, extra=extra, setup=SETUP, stubs=STUBS,
                 instrument=lambda s: s.replace("if (cacheable) e->prefix_model",
                                                'if (cacheable || getenv("PARTIAL")) e->prefix_model'))
    a, b = tmp/"a", tmp/"b"
    model(a)
    model(b, value=0.5)
    errors = []

    def run(src=a, *, kv=0, tp=1, rank=0, length=137, first=1, seed=False, api=None, pool=False):
        env = dict(os.environ, KV=str(kv), TP=str(tp), RANK=str(rank),
                   LENGTH=str(length), FIRST=str(first))
        if seed:
            env["SEED"] = "1"
        if api:
            env[api] = "1"
        env["POOL" if pool else "PREFIX"] = str(tmp/("pool" if pool else "prefix"))
        p = subprocess.run([tmp/"loader", src], env=env, capture_output=True, text=True)
        assert p.returncode == 0, p.stderr
        return tuple(map(int, p.stdout.strip().splitlines()[-1].split()))

    def check(label, got, expected):
        if got != expected:
            errors.append((label, got, expected))

    for pool in (False, True):
        for kv in range(3):
            opts = dict(kv=kv, pool=pool)
            check("cold", run(seed=True, **opts), (0,0,1))
            check("hit", run(**opts), (0,136,1))
            if not pool:
                check("extension", run(length=317, **opts), (0,136,1))
            check("other model", run(b, **opts), (0,0,0))
            check("changed prompt", run(first=2, **opts), (0,0,0))
        for kind in ("conv", "linear_attention", "loop"):
            path = tmp/kind
            model(path, kind)
            if not pool:
                (tmp/"prefix").unlink(missing_ok=True)
                if kind != "loop":
                    probe = run(path, api="RECURRENT")
                    if probe[0] == 0:
                        errors.append(("incomplete recurrent snapshot", probe))
            for kv in range(3 if kind == "loop" else 1):
                run(path, kv=kv, pool=pool, seed=True)
                expected = (0,136,1) if kind == "loop" else (0,0,0)
                check(kind, run(path, kv=kv, pool=pool), expected)

        check("partial pool" if pool else "partial file",
              run(tmp/"linear_attention", api="PARTIAL", pool=pool), (0, 0, 17))

    file = tmp/"prefix"
    check("manual save", run(api="SAVE", seed=True), (0,0,1))
    check("manual hit", run(api="LOAD"), (0,137,1))
    check("unknown prompt", run(length=317), (0,0,0))
    run(api="SAVE", seed=True)
    with (a/"model.safetensors").open("r+b") as f:
        f.seek(-4, 2)
        f.write(struct.pack("<f", 0.75))
    check("changed weights", run(api="LOAD")[1:], (0,0))
    run(api="SAVE", seed=True, tp=2)
    check("own rank", run(api="LOAD", tp=2), (0,137,1))
    check("other rank", run(api="LOAD", tp=2, rank=1)[1:], (0,0))
    check("other split", run(api="LOAD")[1:], (0,0))
    # Per-rank local files, one shared prompt. A missing or shorter hit must
    # make both ranks start at zero before any forward collective is issued.
    def pair(pool=False, seed=False, length=137, fail=False):
        pipes = [os.pipe(), os.pipe()]
        procs = []
        for rank in range(2):
            recv, send = pipes[rank][0], pipes[1-rank][1]
            env = dict(os.environ, KV="0", TP="2", RANK=str(rank), LENGTH=str(length),
                       FIRST="1", RECV=str(recv), SEND=str(send))
            env["POOL" if pool else "PREFIX"] = str(tmp / (("dir" if pool else "file")+str(rank)))
            if seed:
                env["SEED"] = "1"
            if fail:
                env["FAIL_VOTE"] = "1"
            procs.append(subprocess.Popen([tmp/"loader", a], env=env, pass_fds=(recv,send),
                                          stdout=subprocess.PIPE, text=True))
        for pipe in pipes:
            for fd in pipe:
                os.close(fd)
        results = []
        for proc in procs:
            out, _ = proc.communicate(timeout=15)
            assert proc.returncode == 0
            status, hit, key = map(int, out.strip().splitlines()[-1].split())
            results.append((status, hit, key))
        return results

    for pool in (True, False):
        check("cold pair", pair(pool, seed=True), [(0,0,1)]*2)
        check("matching pair", pair(pool), [(0,136,1)]*2)
    check("extended pair", pair(length=317), [(0,136,1)]*2)
    check("control failure", [r[0] for r in pair(fail=True)], [-7,-7])
    short = (tmp/"file0").read_bytes() if (tmp/"file0").exists() else None
    (tmp/"file1").unlink(missing_ok=True)
    check("one miss", [r[:2] for r in pair(length=317)], [(0,0)]*2)
    if short:
        (tmp/"file0").write_bytes(short)
        check("different boundaries", [r[:2] for r in pair(length=317)], [(0,0)]*2)
    assert not errors, errors

    # Malformed snapshots must fail before any device copy.
    run(api="SAVE", seed=True)
    good = file.read_bytes()
    flags = struct.unpack_from("<I", good, 84)[0]
    assert (flags & 2) == 2, f"expected kSsdKvFlagSum128 set, got flags={flags:#x}"
    for bad in (
        struct.pack("<I", 0x42454B56) + good[4:],
        good[:4096],
        good[:-1],
        good[:12] + struct.pack("<I", 318) + good[16:],
        good[:48] + bytes([good[48] ^ 1]) + good[49:],
        good[:56] + bytes([good[56] ^ 1]) + good[57:],
        good[:84] + struct.pack("<I", flags | 4) + good[88:],
        good[:84] + struct.pack("<I", flags ^ 1) + good[88:],
        good[:4096] + bytes([good[4096] ^ 1]) + good[4097:],
    ):
        file.write_bytes(bad)
        rc, *out = run(api="LOAD")
        assert rc != 0 and out == [0, 0]

    # Legacy pre-sum128 snapshots (flags bit 1 clear, FNV-1a + mix64) still load and reject corruption.
    file.write_bytes(good)
    run(api="LEGACY_REHASH")
    legacy = file.read_bytes()
    assert (struct.unpack_from("<I", legacy, 84)[0] & 2) == 0
    assert run(api="LOAD") == (0, 137, 1)
    file.write_bytes(legacy[:4096] + bytes([legacy[4096] ^ 1]) + legacy[4097:])
    rc, *out = run(api="LOAD")
    assert rc != 0 and out == [0, 0]


with TemporaryDirectory() as directory:
    test(Path(directory))

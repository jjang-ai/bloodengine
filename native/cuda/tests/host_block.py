"""Exercise one loaded dense block on CPU, following every row of each launch."""
import json
import math
import os
import re
from pathlib import Path
import struct
import subprocess
from contextlib import ExitStack
from functools import cache

from host_loader import build_loader, forward_source, rmsnorm_block


def checkpoint(tmp, cfg, weights):
    data, header = bytearray(), {}
    for name, rows in weights.items():
        start = len(data)
        shape = [len(rows)]
        if isinstance(rows[0], list):
            shape.append(len(rows[0]))
            rows = [x for row in rows for x in row]
        data.extend(struct.pack(f"<{len(rows)}f", *rows))
        header[name] = dict(dtype="F32", shape=shape, data_offsets=[start, len(data)])
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 8)
    (tmp / "model.safetensors").write_bytes(struct.pack("<Q", len(text)) + text + data)
    (tmp / "config.json").write_text(json.dumps(cfg))


def rms(x, w, eps):
    scale = math.sqrt(sum(v*v for v in x) / len(x) + eps)
    return [v * a / scale for v, a in zip(x, w)]


def linear(x, w):
    return [sum(a*b for a, b in zip(x, row)) for row in w]


# Run the real normalization bodies with all lanes of a block, and the rotation body serially.
# Use a fixed attention output to check the residuals independently of Q/K.
cpu = r"""
static dim3 blockIdx(0,0), threadIdx(0,0), blockDim(1);
#define __syncthreads() ((void)0)
#define BE_PDL_ENTRY() ((void)0)
#define BE_PDL_TAIL() ((void)0)
#define warp_reduce_sum(x) (x)
#define rsqrtf(x) (1.f / sqrtf(x))
#define be_sincosf_zerostack(x,s,c) sincosf(x,s,c)
static void project(const BeMatrix& w, const float* x, float* y, unsigned rows) {
    assert(w.kind == MAT_F32);
    for (; rows--; x += w.K, y += w.N) for (unsigned i = 0; i < w.N; ++i) {
        double v = w.d_bias ? w.d_bias[i] : 0;
        for (unsigned j = 0; j < w.K; ++j) v += static_cast<float*>(w.d_w)[i*w.K+j] * x[j];
        y[i] = v;
    }
}
// Two CPU processes exchange their rows using pipes, in parts that fit a pipe.
static int join(float* x, unsigned n) {
    float other[256];
    for (; n; ) {
        const unsigned part = n < 256 ? n : 256;
        assert(write(atoi(getenv("SEND")), x, part*4) == part*4);
        assert(read(atoi(getenv("RECV")), other, part*4) == part*4);
        for (unsigned j = 0; j < part; ++j) x[j] += other[j];
        x += part, n -= part;
    }
    return BE_OK;
}
static void embed(const void* table, const int32_t* ids, float* out, unsigned rows, unsigned h, unsigned kind, float scale) {
    assert(kind == 0);
    for (unsigned m = 0; m < rows; ++m)
        for (unsigned i = 0; i < h; ++i) out[m*h+i] = static_cast<const float*>(table)[ids[m]*h+i] * scale;
}
"""
kernels = (Path(__file__).resolve().parents[1] / "spark/spark_engine_kernels.cuh").read_text()
ops = ("k_eng_rmsnorm_rows", "k_eng_add_rmsnorm_rows", "k_eng_rope_rows")
start = kernels.index("void k_eng_rope_rows(")
cpu += kernels[start:kernels.index("\n}", start)+2] + "\n" + rmsnorm_block(ops[:2], kernels)

cpu += r"""
static int joined(float* d, float* x, const float* post, const float* pre,
                  float* out, unsigned rows, unsigned h, float mult, float pe, float ne, unsigned offset) {
    join(d,rows*h);
    for (blockIdx.x=0; blockIdx.x<rows; ++blockIdx.x) {
        if (post) k_eng_rmsnorm_rows(d,post,d,rows,h,pe,offset);
        if (pre) k_eng_add_rmsnorm_rows(x,d,pre,out,rows,h,mult,ne,offset);
    }
    blockIdx.x=0;
    if (!pre) for (unsigned i=0; i<rows*h; ++i) x[i] += mult*d[i];
    return BE_OK;
}
#define k_eng_add_scaled_f32(x,d,m,n) do { for (size_t i=0; i<(n); ++i) (x)[i]+=(m)*(d)[i]; } while(0)
#define k_eng_mlp_act_f32(g,u,a,n,k,c) do { assert((k)==0); for (size_t i=0; i<(n); ++i) \
    (a)[i]=(g)[i]*(u)[i]/(1.f+expf(-(g)[i])); } while(0)
"""


def launch(match):
    name, args = match.group().split("<<<", 1)
    grid, args = args.split(">>>", 1)
    if name in ("k_eng_add_scaled_f32", "k_eng_mlp_act_f32"):
        return name + args
    if name == "k_eng_embed_dense":
        return "embed" + args
    dims = re.match(r"dim3\((.+?), (\w+)\),|(\w+),", grid)
    if name in ("k_eng_sdpa_fp8", "k_spark_fp8_sdpa_ragged_batch"):
        return (f"for (size_t i=0; i<size_t({dims[2]})*e->q_heads_loc*HD; ++i) "
                "e->d_attn[i]=float(int(i%(e->q_heads_loc*HD)%8)-3)/8;")
    if name in ops:
        x, y = (dims[1], dims[2]) if dims[1] else (dims[3], "1")
        return (f"{{ for (blockIdx.y=0; blockIdx.y<({y}); ++blockIdx.y) for (blockIdx.x=0; blockIdx.x<({x}); ++blockIdx.x) "
                + name + args + " blockIdx=dim3(0,0); }")
    return "(void)0;"


def build(tmp, extra="", trace=launch, inspect=""):
    source = forward_source(trace).replace("#define run_linear(...) ((void)0)",
                                          "#define run_linear(e,w,x,y,rows,...) project(w,x,y,rows)")
    pos = source.index("static bool roce_allreduce_hidden")
    source = source[:pos] + cpu + r"""
#undef be_roce_allreduce_f32_bf16wire_resnorm
#define be_roce_allreduce_f32_bf16wire_resnorm(c,d,x,p,w,o,f,s,m,b,h,r,pe,ne,u,a,t) joined(d,x,p,w,o,m,h,r,pe,ne,u)
#undef be_roce_allreduce_f32
#define be_roce_allreduce_f32(c,x,n,s) join(x,n)
""" + extra + source[pos:]
    build_loader(tmp, inspect + r"""
    int32_t ids[317] = {};
    for (int i=0; i<317; ++i) ids[i] = i*7%137;
    const size_t hd = e->info.head_dim, nq = e->q_heads_loc*hd, nk = e->kv_heads_loc*hd, h = e->info.hidden_size;
    auto show = [&](unsigned rows) {
        for (unsigned m=0; m<rows; ++m) {
            for (auto x : {e->d_q+m*nq, e->d_k+m*nk, e->d_v+m*nk, e->d_x+m*h})
                for (int i=0; i<32; ++i) printf("%.9g ",x[i]);
            puts("");
        }
    };
    auto pass = [&](unsigned m, int pos, bool dynamic=false) {
        assert(forward_causal_internal(e,ids+pos,m,pos,dynamic?&pos:nullptr,0,true));
        show(m);
    };
    pass(137,0);
    auto file = std::string(argv[1]) + "/prefix-" + std::to_string(opts.tp_rank);
    assert(be_engine_save_kv_ssd(e,file.c_str(),137,nullptr)==BE_OK);
    uint32_t n=0;
    assert(be_engine_load_kv_ssd(e,file.c_str(),&n,nullptr)==BE_OK && n==137);
    pass(1,n,true);
    pass(63,0);
    pass(74,63);
    for (unsigned m=1; m<=16; ++m) pass(m,137,true);
    assert(be_engine_bench_batch(e,3,ids,137,1,nullptr,nullptr)==BE_OK);
    show(1);
""", setup=r"""
    opts.tp_world_size=atoi(getenv("WORLD"));
    opts.tp_rank=atoi(getenv("RANK"));
    opts.max_batch_size=3;
    opts.max_seq_len=317;
""", extra=source)


def compare(tmp, reference, batch_pos=137):
    reference = cache(reference)
    passes = [(0,137), (137,1), (0,63), (63,74)] + [(137,m) for m in range(1,17)]
    for world in (1, 2):
        a, b = os.pipe(), os.pipe()
        with ExitStack() as stack:
            procs = []
            for rank in range(world):
                recv, send = (a[0], b[1]) if rank else (b[0], a[1])
                env = dict(os.environ, RANK=str(rank), WORLD=str(world), SEND=str(send), RECV=str(recv))
                # Each rank can finish writing its rows while the other is still in a collective.
                out = stack.enter_context((tmp/str(rank)).open("w"))
                proc = subprocess.Popen([tmp/"loader", tmp], env=env, pass_fds=(send,recv), stdout=out)
                procs.append(stack.enter_context(proc))
            for fd in a+b:
                os.close(fd)
            try:
                for proc in procs:
                    proc.wait(timeout=30)
            finally:
                for proc in procs:
                    if proc.poll() is None:
                        proc.kill()
        for rank, proc in enumerate(procs):
            lines = (tmp/str(rank)).read_text().splitlines()
            # The batch ends with the token that the stand-in output head writes, 0.
            want_rows = [(pos+m, (pos+m)*7%137) for pos, rows in passes for m in range(rows)] + [(batch_pos, 0)]
            assert proc.returncode == 0 and len(lines) == len(want_rows), (world, rank, proc.returncode, len(lines))
            for (pos, token), line in zip(want_rows, lines):
                want = reference(rank, world, pos, token)
                got = list(map(float, line.split()))
                assert len(got) == len(want)
                for i, (x, y) in enumerate(zip(got, want)):
                    assert math.isclose(x, y, rel_tol=2e-5, abs_tol=2e-6), (world, rank, pos, i, x, y)

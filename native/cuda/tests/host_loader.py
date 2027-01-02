"""Run Spark checkpoint loading on a CPU with CUDA headers and no CUDA runtime."""
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
from struct import pack
import subprocess
import sys


def cuda_include_dir():
    for env in ("CUDA_HOME", "CUDA_PATH"):
        val = os.getenv(env)
        if val:
            return Path(val) / "include"
    candidates = []
    nvcc = shutil.which("nvcc")
    if nvcc:
        candidates.append(Path(nvcc).resolve().parent.parent / "include")
    candidates.extend([Path("/usr/local/cuda/include"), Path("/opt/cuda/include")])
    for path in candidates:
        if (path / "cuda_bf16.h").is_file():
            return path
    return Path("/usr/local/cuda/include")


def io_uring_link_flags(includes=()):
    if not sys.platform.startswith("linux"):
        return []
    flags = ["-I" + str(d) for d in includes]
    probe = subprocess.run(
        ["cc", *flags, "-dM", "-E", "-x", "c", "-"],
        input=(
            "#if defined(__linux__) && defined(__has_include)\n"
            "#if __has_include(<liburing.h>)\n"
            "#define BE_PROBE_LIBURING 1\n"
            "#endif\n"
            "#endif\n"
        ),
        text=True,
        capture_output=True,
    )
    if probe.returncode == 0 and "#define BE_PROBE_LIBURING 1" in probe.stdout.splitlines():
        return ["-luring"]
    return []


def rmsnorm_block(names, kernels):
    """Cut out RMSNorm kernels and run all 256 lanes of a block, each to its next barrier, on one CPU thread."""
    def cut(mark):
        start = kernels.index(mark)
        return kernels[start:kernels.index("\n}", start) + 2] + "\n"

    out = r"""
#include <functional>
#include <ucontext.h>
static ucontext_t lanes_main, lanes[256];
static char lane_stacks[256][16384];
static std::function<void()> lane_work;
static int lanes_done;
static void lane_entry() { lane_work(); ++lanes_done; }
static void lane_sync() { swapcontext(&lanes[threadIdx.x], &lanes_main); }
static float lane_sum(float v) {
    static float all[256];
    const unsigned warp = threadIdx.x / 32 * 32;
    all[threadIdx.x] = v;
    lane_sync();
    v = 0;
    for (unsigned i = 0; i < 32; ++i) v += all[warp + i];
    return v;
}
static void run_block(std::function<void()> f) {
    lane_work = f;
    for (unsigned i = 0; i < 256; ++i) {
        getcontext(&lanes[i]);
        lanes[i].uc_stack.ss_sp = lane_stacks[i];
        lanes[i].uc_stack.ss_size = sizeof lane_stacks[i];
        lanes[i].uc_link = &lanes_main;
        makecontext(&lanes[i], lane_entry, 0);
    }
    lanes_done = 0;
    do {
        for (threadIdx.x = 0; threadIdx.x < 256; ++threadIdx.x) swapcontext(&lanes_main, &lanes[threadIdx.x]);
        assert(lanes_done == 0 || lanes_done == 256);
    } while (!lanes_done);
    threadIdx.x = 0;
}
"""
    # The CPU adds floats in the order written, as __fadd_rn does.
    body = "static float " + cut("eng_sum8_exact(const float")
    for name in names:
        body += "static void lane_" + cut(name + "(")
    for old, new in (("__fadd_rn(", "std::plus<float>()("), ("__shared__", "static"), ("__syncthreads()", "lane_sync()"),
                     ("warp_reduce_sum(", "lane_sum("), ("__ldg(", "*("), ("eng_prefetch_l2(", "(void)(")):
        body = body.replace(old, new)
    for name in names:
        body += ("template <class... A> static void " + name + "(A... a) { run_block([=] { lane_" + name + "(a...); }); }\n")
    return out + body


def build_loader(tmp, inspect="", *, extra="", setup="", stubs="", instrument=None):
    cuda = Path(__file__).resolve().parents[1]
    spark = cuda / "spark"
    engine = (spark / "spark_engine.cu").read_text()
    kernels = (spark / "spark_engine_kernels.cuh").read_text()
    # Keep host parsing, tensor reads, weight selection, initialization and cleanup.
    headers = engine[engine.index('#include "spark_engine.h"'):engine.index("using namespace")]
    headers = re.sub(r'#include "spark.*kernels.cuh"', '', headers)
    structs = re.findall(r'^struct EngGguf.*', kernels, re.M)
    structs.append(re.search(r'^struct MoeGroups \{.*?^\};', (spark / "spark_kernels.cuh").read_text(), re.M | re.S).group())
    host = engine[engine.index("namespace {"):engine.index("static void run_linear(")]
    host += engine[engine.index('extern "C" int32_t be_engine_load('):
                   engine.index('extern "C" int32_t be_engine_reset_state(')]
    # Keep the draft controller and host state, excluding device kernels.
    df = (spark / "spark_dflash2.cuh").read_text()
    state = df[df.index("namespace bloodengine"):df.index("/* ===", df.index("struct Df2TopKCand"))]
    state += df[df.index("class SparkAdaptiveDraftController"):]
    host = host.replace('#include "spark_dflash2.cuh"', state)
    host = host.replace('#include "spark_fast_verify.cuh"', '')
    host = host.replace('#include "spark_dp4a_decode.cuh"', '')
    host = host.replace('#include "spark_exl3_gguf.cuh"', '')
    host = host.replace('extern "C" int32_t be_engine_load(',
                        engine[engine.index("static bool df2_load("):engine.index("static void df2_commit_taps(")]
                        + 'extern "C" int32_t be_engine_load(')
    # Fail if a fixture would execute a packing or router conversion kernel.
    host = re.sub(r'k_(?:spark_bf12_pack|eng_dequant_affine_to_bf16)<<<[^;]*;', 'abort();', host)
    source = headers + "\n".join(structs) + r'''
#include "be_gguf_iq_grids.h"
#include <type_traits>
namespace bloodengine::spark {
namespace dp4a {
static inline uint32_t dp4a_q8_g64_groups(uint32_t k) { return (k + 63u) >> 6u; }
static inline void launch_dp4a_rmsnorm_q8_g64(...) {}
static inline void launch_dp4a_quant_f32_to_q8_g64(...) {}
static inline void launch_dp4a_affine_qkva_fused_g64(...) {}
static inline void launch_dp4a_affine_linear_g64(...) {}
static inline void launch_dp4a_jangh2_linear_g64(...) {}
static inline void launch_dp4a_affine_fused_gu_swiglu_g64(...) {}
static inline void launch_dp4a_jangh2_fused_gu_swiglu_h32_q8(...) {}
}
namespace gguf_dp4a {
static inline void launch_gguf_quant_x_q8_g32(...) {}
static inline void launch_gguf_dp4a_q4_k(...) {}
static inline void launch_gguf_dp4a_q5_k(...) {}
static inline void launch_gguf_dp4a_q6_k(...) {}
static inline void launch_gguf_dp4a_q4_0(...) {}
static inline void launch_gguf_dp4a_q8_0(...) {}
static inline void launch_gguf_dp4a_iq4_nl(...) {}
static inline void launch_gguf_dp4a_q2_k(...) {}
static inline void launch_gguf_dp4a_q3_k(...) {}
static inline void launch_gguf_dp4a_q4_1(...) {}
static inline void launch_gguf_dp4a_q5_0(...) {}
static inline void launch_gguf_dp4a_q5_1(...) {}
static inline void launch_gguf_dp4a_fused_gu_swiglu_q4_k(...) {}
static inline void launch_gguf_dp4a_fused_gu_swiglu_q6_k(...) {}
}
namespace fast {
static inline void launch_fast_jangh2_fused_gu_swiglu_h32_hmma(...) {}
template <int B> static inline void launch_fast_affine_fused_gu_swiglu_hmma(...) {}
struct SparkCertifiedLmHead {
    bool build(...) { return false; }
    int build_bf16(...) { return 1; }
    int build_affine(...) { return 1; }
    void destroy() {}
};
}
}
namespace bloodengine::cuda_math {}
#define cudaFreeHost free
#define cudaHostAlloc(p,n,f) allocate(p,n)
#define df2_commit_taps(...) abort()
#define df2_propose(...) abort()
#define be_fast_page_begin(...) ((void)0)
#define be_fast_page_end(...) ((void)0)
using namespace bloodengine::spark;
#include <cassert>
template<class T> cudaError_t allocate(T** ptr, size_t bytes) {
    *ptr = static_cast<T*>(calloc(1, bytes));
    return *ptr ? cudaSuccess : cudaErrorMemoryAllocation;
}
#define cudaMalloc allocate
#define cudaFree free
#define cudaMemcpy(a,b,n,k) (memcpy(a,b,n),cudaSuccess)
#define cudaMemset memset
#define cudaDeviceSynchronize() ((void)0)
#define cudaStreamCreate(x) ((void)0)
#define cudaStreamDestroy(x) ((void)0)
#define cudaGraphExecDestroy(x) abort()
#define cudaGraphDestroy(x) (abort(),cudaSuccess)
#define cudaEventCreate(x) abort()
#define cudaEventDestroy(x) abort()
#define cudaEventRecord(x,y) abort()
#define cudaEventElapsedTime(x,y,z) (abort(),cudaSuccess)
#define cudaStreamSynchronize(x) cudaSuccess
#define cudaGetLastError() cudaSuccess
#define cudaDeviceGetAttribute(v,a,d) (*(v)=0, cudaSuccess)
#define cudaMemGetInfo(f,t) (*(f)=0, *(t)=0, cudaSuccess)
#define cudaGetDeviceCount(c) (*(c)=0, cudaSuccess)
#define cudaGetDevice(d) (*(d)=0, cudaSuccess)
#define cudaGetErrorName(rc) ((rc)==cudaErrorMemoryAllocation ? "cudaErrorMemoryAllocation" : "another error")
static be_roce_config_t comm;
#define be_roce_init(a,b) (comm = *(a), *(b) = reinterpret_cast<be_roce_comm_t*>(&comm), BE_OK)
#define be_roce_close(x) ((void)0)
#define be_roce_check_fault(x) BE_OK
#define be_roce_agree_ctrl_64b(comm,msg,same) (*(same)=1, BE_OK)
#define be_roce_bcast_ctrl_64b(comm,msg) BE_OK
#define be_roce_argmax_allgather_u64(comm,in,out,cnt,st) BE_OK
struct Qwen4Runtime {
    template <class... A> bool load(A&&...) { return false; }
    template <class... A> bool forward_rows(A&&...) { return false; }
    template <class... A> void reset_state(A&&...) {}
    void free_gpu() {}
    bool has_native_spec() const { return false; }
    template <class... A> bool prepare_spec_rollback(A&&...) { return true; }
    template <class... A> bool generate_mtp_spec(A&&...) { return false; }
    template <class... A> bool generate_mtp_spec_sampled(A&&...) { return false; }
    template <class... A> bool generate_dflash2_spec_step(A&&...) { return false; }
};
struct Hy41Runtime {
    bool loaded = false;
    bool supports_multi_slot() const { return false; }
    template <class... A> bool load(A&&...) { return false; }
    template <class... A> bool forward_rows(A&&...) { return false; }
    template <class... A> void reset_state(A&&...) {}
    template <class... A> void reset_slot_state(A&&...) {}
    template <class... A> bool sync_slot_kv_from_solo(A&&...) { return true; }
    template <class... A> bool bind_slot_kv_to_solo(A&&...) { return true; }
    template <class E, class... A> bool forward_rows_slot(E* e, uint32_t, A&&... a) {
        return forward_rows(e, std::forward<A>(a)...);
    }
    template <class... A> void rollback_if_needed(A&&...) {}
    template <class... A> bool forward_batched_decode_slots(A&&...) { return false; }
    void free_gpu() {}
    bool has_native_spec() const { return false; }
    template <class... A> bool dfly_propose(A&&...) { return false; }
};
struct Ling33Runtime {
    bool loaded = false;
    template <class... A> bool load(A&&...) { return false; }
    template <class... A> bool forward_rows(A&&...) { return false; }
    template <class... A> void reset_state(A&&...) {}
    void free_gpu() {}
    bool has_native_spec() const { return false; }
    uint32_t choose_spec_depth(uint32_t budget, uint32_t fixed_k) const {
        return (budget > 1u) ? std::min(fixed_k ? fixed_k : 4u, budget - 1u) : 0u;
    }
    template <class... A> void observe_spec(A&&...) {}
    template <class... A> bool dspark_propose(A&&...) { return false; }
    template <class... A> void dspark_commit_taps(A&&...) {}
    template <class... A> bool prepare_spec_rollback(A&&...) { return true; }
    template <class... A> bool save_recurrent_state(A&&...) { return true; }
    template <class... A> bool restore_recurrent_state(A&&...) { return true; }
};
struct Ds41Runtime {
    bool loaded = false;
    void* d_ctrl_i8_slab = nullptr;
    void* d_dense_w4 = nullptr;
    bool supports_multi_slot() const { return false; }
    uint32_t max_batch_slots() const { return supports_multi_slot() ? 32u : 1u; }
    bool has_native_vision() const { return false; }
    template <class... A> bool load(A&&...) { return false; }
    template <class... A> bool forward_rows(A&&...) { return false; }
    template <class... A> void reset_state(A&&...) {}
    template <class... A> void reset_slot_state(A&&...) {}
    template <class... A> bool sync_slot_kv_from_solo(A&&...) { return true; }
    template <class... A> bool forward_batched_decode_slots(A&&...) { return false; }
    template <class... A> bool run_lm_head_argmax(A&&...) { return false; }
    template <class... A> bool encode_vision_forward_compat(A&&...) { return false; }
    void free_gpu() {}
    bool has_native_spec() const { return false; }
    template <class... A> bool dspark_step(A&&...) { return false; }
    float dsp_ver_base_ms = 1.0f, dsp_ver_slope_ms = 1.0f, dsp_draft_ms_ema = 1.0f;
    bool seats_can_batch() const { return false; }
    uint64_t seat_bytes() const { return 0ULL; }
    uint64_t engram_cache_to_fill = 0u;
    uint32_t copy_rows = 0u;
    struct Copies {
        template <class... A> bool propose(A&&...) { return false; }
        template <class... A> void observe(A&&...) {}
        float hit() const { return 1.0f; }
    } no_copies;
    Copies& seat_copy(uint32_t) { return no_copies; }
    template <class... A> bool use_seat(A&&...) { return true; }
    template <class... A> void reset_all_seats(A&&...) {}
    template <class... A> bool dspark_propose(A&&...) { return false; }
    template <class... A> bool forward_seats(A&&...) { return false; }
    template <class... A> bool check_seats(A&&...) { return false; }
};
struct Glm54Runtime {
    template <class... A> bool load(A&&...) { return false; }
    template <class... A> bool forward_rows(A&&...) { return false; }
    template <class... A> void reset_state(A&&...) {}
    void free_gpu() {}
    bool has_native_spec() const { return false; }
    template <class... A> void commit_taps(A&&...) {}
    template <class... A> uint32_t choose_spec_depth(A&&...) { return 0u; }
    template <class... A> bool propose_spec(A&&...) { return false; }
    template <class... A> bool verify_and_commit(A&&...) { return false; }
};
struct Kimi31Runtime {
    template <class... A> bool load(A&&...) { return false; }
    template <class... A> bool forward_rows(A&&...) { return false; }
    template <class... A> void reset_state(A&&...) {}
    void free_gpu() {}
    bool has_native_spec() const { return false; }
    uint32_t choose_spec_depth(uint32_t budget, uint32_t fixed_k) const {
        return (budget > 1u) ? std::min(fixed_k ? fixed_k : 4u, budget - 1u) : 0u;
    }
    template <class... A> void observe_spec(A&&...) {}
    template <class... A> bool dflash_propose(A&&...) { return false; }
    template <class... A> void dflash_commit_taps(A&&...) {}
    template <class... A> bool prepare_spec_rollback(A&&...) { return true; }
    template <class... A> bool save_recurrent_state(A&&...) { return true; }
    template <class... A> bool restore_recurrent_state(A&&...) { return true; }
};
''' + stubs + host + extra + r'''
int main(int argc, char** argv) {
    be_engine_opts_t opts{};
    opts.struct_size = sizeof(opts);
    opts.abi_version = BE_SPARK_ENGINE_OPTS_ABI_VERSION;
    opts.model_path = argv[1];
    opts.use_direct_io = argc == 2;
    opts.use_cuda_graph = 1;
''' + setup + r'''
    be_engine* e = nullptr;
    int rc = be_engine_load(&opts, &e, nullptr);
    if (rc != BE_OK) return rc == BE_ERR_IO_FAILED && !e ? 1 : 2;
    if (!e) return 2;
''' + inspect + r'''
    be_engine_free(e);
}
'''
    includes = [spark, cuda / "common", cuda.parent / "common", cuda.parent / "include",
                cuda_include_dir()]
    flags = ["-Werror", *("-I" + str(d) for d in includes)]
    (tmp / "loader.cpp").write_text(instrument(source) if instrument else source)
    subprocess.run(["cc", *flags, "-c", spark / "spark_io_uring.c", "-o", tmp / "io.o"], check=True)
    subprocess.run(["c++", "-std=c++17", *flags, tmp / "loader.cpp", tmp / "io.o",
                    *io_uring_link_flags(includes), "-o", tmp / "loader"], check=True)


def forward_source(launch="(void)0;"):
    spark = Path(__file__).resolve().parents[1] / "spark"
    engine = (spark / "spark_engine.cu").read_text()
    kernels = (spark / "spark_kernels.cuh").read_text()
    desc = re.search(r"struct Fp8RaggedBatchDesc \{.*?\n\};", kernels, re.S).group()
    host = engine[engine.rindex("static ", 0, engine.index("roce_allreduce_hidden(")):
                  engine.index("static bool df2_load(")]
    host += engine[engine.index(" */", engine.index("6. Causal Forward Step")) + 3:
                  engine.index('extern "C" int32_t be_engine_load(')]
    host += engine[engine.index('extern "C" int32_t be_engine_reset_state('):
                   engine.index('extern "C" int32_t be_engine_embed(')]
    host += engine[engine.index('extern "C" int32_t be_engine_forward_logits('):
                   engine.index('extern "C" int32_t be_engine_selftest_codecs(')]
    host = re.sub(r'#include "spark_frontier_[^"]+"', '', host)
    host = re.sub(r'(?:bloodengine::spark::dflash2::)?k_\w+(?:<[^;<>]*>)?<<<[^;]*;', launch, host)
    return desc + r"""
#define run_linear(...) ((void)0)
#define run_lm_head_argmax(...) ((void)0)
#define be_launch_pdl(...) ((void)0)
static constexpr int k_eng_sandwich_res_rmsnorm_q8_g64 = 0;
#define be_roce_allreduce_f32_bf16wire_resnorm_q8(comm,d,x,pw,nw,on,q8,qs,qm,M,H,rm,pe,ne,uo,h32,st) sum((M >= 17u && e->d_bf16_x) ? static_cast<void*>(e->d_bf16_x) : static_cast<void*>(d), size_t(M)*H)
#define be_roce_allreduce_f32_bf16wire_resnorm(comm,d,x,pw,nw,on,fp8,sx,M,Mp,H,rm,pe,ne,uo,h32,st) sum((M >= 17u && e->d_bf16_x) ? static_cast<void*>(e->d_bf16_x) : static_cast<void*>(d), size_t(M)*H)
#define be_roce_allreduce_f32_bf16wire(comm,ptr,size,stream) sum(ptr,size)
#define be_roce_argmax_allgather_u64(comm,in,out,cnt,st) BE_OK
#define cudaFuncSetAttribute(...) cudaSuccess
#define cudaMemcpyAsync(a,b,n,k,s) (memcpy(a,b,n),cudaSuccess)
#define cudaMemsetAsync(a,b,n,s) memset(a,b,n)
#define cudaStreamBeginCapture(...) cudaErrorNotSupported
#define cudaStreamEndCapture(...) (abort(),cudaSuccess)
#define cudaGraphInstantiate(...) (abort(),cudaSuccess)
#define cudaGraphLaunch(...) (abort(),cudaSuccess)
static unsigned calls, fail_at;
static void* last_sum;
static size_t elems;
static int32_t sum(void* ptr, size_t size) {
    last_sum = ptr;
    elems = size;
    return ++calls == fail_at ? BE_ERR_COMM_FAILED : BE_OK;
}
#define be_roce_allreduce_bf16(comm,ptr,size,stream) sum(ptr,size)
#define be_roce_allreduce_f32(comm,ptr,size,stream) sum(ptr,size)
""" + host


def shard(path, shapes, value=0.25, cut=0):
    header, data = {}, bytearray()
    for name, shape in shapes.items():
        start = len(data)
        scalar = value.get(name, 0) if isinstance(value, dict) else value
        data.extend(struct.pack("<f", scalar) * math.prod(shape))
        header[name] = dict(dtype="F32", shape=shape, data_offsets=[start, len(data)])
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 8)
    path.write_bytes(struct.pack("<Q", len(text)) + text + data[:len(data) - cut])


def load(tmp, path, error=None):
    results = []
    for args in ([], ["buffered"]):
        p = subprocess.run([tmp / "loader", path, *args], capture_output=True, text=True)
        assert p.returncode == (1 if error else 0), (error, p.returncode, p.stderr)
        if error:
            assert error in p.stderr, (error, p.stderr)
        results.append(p)
    return results


def dense(layers=1):
    cfg = dict(model_type="llama", vocab_size=137, hidden_size=32, intermediate_size=317,
               num_hidden_layers=layers, num_attention_heads=2, num_key_value_heads=1, head_dim=32,
               tie_word_embeddings=True)
    weights = {"model.embed_tokens.weight": [137, 32], "model.norm.weight": [32]}
    for i in range(layers):
        p = f"model.layers.{i}."
        for name, dims in (("input_layernorm", [32]), ("post_attention_layernorm", [32]),
                           ("self_attn.q_proj", [64, 32]), ("self_attn.k_proj", [32, 32]),
                           ("self_attn.v_proj", [32, 32]), ("self_attn.o_proj", [32, 64]),
                           ("mlp.gate_proj", [317, 32]), ("mlp.up_proj", [317, 32]),
                           ("mlp.down_proj", [32, 317])):
            weights[p + name + ".weight"] = dims
    return cfg, weights


def gguf(path, arch, *, layers=7, heads=1, rope_freqs=None, norms=None, extra=None, kinds=None, **metadata):
    def string(s):
        return pack("<Q", len(s)) + s.encode()

    fields = {"general.architecture": pack("<I", 8) + string(arch)}
    for key, value in [("block_count", layers), ("embedding_length", 32), ("feed_forward_length", 317),
                       ("attention.head_count", 1), ("attention.head_count_kv", 1)]:
        fields[arch + "." + key] = pack("<II", 4, value)
    fields.update(metadata)

    tensors = {"token_embd": (32, 137), "output_norm": (32,)}
    for i in range(layers):
        for name in ("attn_norm", "ffn_norm", "attn_q", "attn_k", "attn_v", "attn_output",
                     "ffn_gate", "ffn_up", "ffn_down"):
            dims = (32,) if name.endswith("norm") else (32, 32)
            if name in ("attn_q", "attn_k", "attn_v"):
                dims = (32, 32 * heads)
            elif name == "attn_output":
                dims = (32 * heads, 32)
            if name.startswith("ffn_") and name != "ffn_norm":
                dims = (317, 32) if name == "ffn_down" else (32, 317)
            tensors[f"blk.{i}.{name}"] = dims
    if norms:
        tensors.update({name: (32,) for name in norms})
    if rope_freqs is not None:
        tensors["rope_freqs"] = (len(rope_freqs),)
    tensors.update(extra or {})
    header = pack("<4sIQQ", b"GGUF", 3, len(tensors), len(fields))
    header += b"".join(string(key) + data for key, data in fields.items())
    data = bytearray()
    for name, dims in tensors.items():
        kind = (kinds or {}).get(name, 0)
        header += string(name + ".weight") + pack("<I" + len(dims) * "Q" + "IQ", len(dims), *dims, kind, len(data))
        if name == "rope_freqs":
            data.extend(pack(f"<{len(rope_freqs)}f", *rope_freqs))
        elif kind:  # F16 or BF16
            data.extend(bytes(2 * math.prod(dims)))
            data.extend(bytes(-len(data) % 32))
        else:
            data.extend(pack("<f", (norms or {}).get(name, 0)) * math.prod(dims))
    path.write_bytes(header + bytes(-len(header) % 32) + data)


if __name__ == "__main__":
    from tempfile import TemporaryDirectory
    saved_env = {k: os.environ.get(k) for k in ("CUDA_HOME", "CUDA_PATH")}
    try:
        os.environ.pop("CUDA_HOME", None)
        os.environ["CUDA_PATH"] = "/tmp/be_cuda_path_test"
        assert cuda_include_dir() == Path("/tmp/be_cuda_path_test/include")
        os.environ["CUDA_HOME"] = "/tmp/be_cuda_home_test"
        assert cuda_include_dir() == Path("/tmp/be_cuda_home_test/include")
    finally:
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    with TemporaryDirectory() as directory:
        tmp = Path(directory)
        build_loader(tmp)
        config, weights = dense()
        (tmp / "config.json").write_text(json.dumps(config))
        shard(tmp / "model.safetensors", weights)
        load(tmp, tmp)
        gguf(tmp / "test.gguf", "llama")
        load(tmp, tmp / "test.gguf")

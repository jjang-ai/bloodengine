"""Run Spark's four expert routers on the CPU and compare their choice with DeepSeek's group rule."""
import json
import math
from pathlib import Path
import random
import re
import subprocess
from tempfile import TemporaryDirectory

from host_loader import build_loader, cuda_include_dir, dense, load, shard

spark = Path(__file__).resolve().parents[1] / "spark"
shared, engine, prefill = ((spark / name).read_text() for name in
                           ("spark_kernels.cuh", "spark_engine_kernels.cuh", "spark_fp8_int8_prefill.cuh"))


def cut(code, start, end="\n}\n"):
    at = code.index(start)
    return code[at:code.index(end, at) + len(end)]


source = r'''
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>
#include <pthread.h>
#include <cuda_bf16.h>
#undef __shared__
#undef __global__
#undef __device__
#undef __forceinline__
#undef __launch_bounds__
#undef __grid_constant__
#define __shared__ static
#define __global__
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __grid_constant__
#define BE_PDL_ENTRY()
struct Index { uint32_t x, y; };
static thread_local Index threadIdx, blockIdx;
static const Index blockDim{256, 1};
static pthread_barrier_t block, warps[8];
static void __syncthreads() { pthread_barrier_wait(&block); }
static void __syncwarp() { pthread_barrier_wait(&warps[threadIdx.x / 32]); }
template <class T> static T shuffle(T v, uint32_t from) {
    static T all[256];
    all[threadIdx.x] = v; __syncwarp();
    v = all[threadIdx.x / 32 * 32 + from]; __syncwarp();
    return v;
}
#define __shfl_sync(mask, v, lane) shuffle(v, lane)
#define __shfl_xor_sync(mask, v, bits) shuffle(v, threadIdx.x % 32 ^ (bits))
static float warp_reduce_sum(float v) { for (int o = 16; o; o /= 2) v += __shfl_xor_sync(0, v, o); return v; }
static float warp_reduce_max(float v) { for (int o = 16; o; o /= 2) v = fmaxf(v, __shfl_xor_sync(0, v, o)); return v; }
template <class F> static float reduce(float v, F f) {
    static float all[256], out;
    all[threadIdx.x] = v; __syncthreads();
    if (!threadIdx.x) { out = all[0]; for (int i = 1; i < 256; ++i) out = f(out, all[i]); }
    __syncthreads(); v = out; __syncthreads();
    return v;
}
static float pf_block_sum_256(float v) { return reduce(v, [](float a, float b) { return a + b; }); }
static float pf_block_max_256(float v) { return reduce(v, [](float a, float b) { return fmaxf(a, b); }); }
static float sigmoid_f32(float x) { return 1.f / (1.f + expf(-x)); }
struct PfPdlGuard { PfPdlGuard() {} };
static uint4 load_u4_l1_noalloc(const uint4* p, size_t i) { return p[i]; }
static uint32_t load_u32_l1_noalloc(const uint32_t* p, size_t i) { return p[i]; }
static float __uint_as_float(uint32_t) { abort(); }
static float unpack_bf12_to_f32(uint32_t) { abort(); }
''' + cut(shared, "struct MoeGroups {", "\n};\n") \
    + cut(shared, "static __device__ __forceinline__ void moe_keep_best_groups(") \
    + cut(shared, "struct MoeRouteDesc {", "\n};\n") \
    + cut(shared, "static __global__ __launch_bounds__(256, 2) void k_spark_moe_route(") \
    + cut(engine, "static __global__ __launch_bounds__(256, 4) void k_eng_moe_fused_router_topk(") \
    + cut(engine, "static __global__ __launch_bounds__(256, 2) void k_eng_moe_route_batch(") \
    + cut(prefill, "__global__ __launch_bounds__(256, 3) void k_fp8pf_moe_topk_batch(") + r'''
template <class F> static void launch(uint32_t blocks, F kernel) {
    for (uint32_t x = 0; x < blocks; ++x) {
        std::vector<std::thread> threads;
        for (uint32_t t = 0; t < 256; ++t)
            threads.emplace_back([=] { threadIdx = {t, 0}; blockIdx = {x, 0}; kernel(); });
        for (auto& thread : threads) thread.join();
    }
}
int main() {
    pthread_barrier_init(&block, nullptr, 256);
    for (auto& warp : warps) pthread_barrier_init(&warp, nullptr, 32);
    uint32_t E, K, groups, keep, two, sigmoid;
    while (scanf("%u %u %u %u %u %u", &E, &K, &groups, &keep, &two, &sigmoid) == 6) {
        std::vector<float> logits(2 * E), bias(E), w(2 * K);
        std::vector<int32_t> ids(2 * K);
        for (float& v : logits) if (scanf("%f", &v) != 1) return 1;
        for (float& v : bias) if (scanf("%f", &v) != 1) return 1;
        const float* b = sigmoid ? bias.data() : nullptr;
        const MoeGroups g{groups, keep, two};
        const float one = 1;
        auto show = [&](uint32_t rows) {
            for (uint32_t i = 0; i < rows * K; ++i) printf("%d %.7g ", ids[i], w[i]);
            puts("");
        };
        launch(1, [&] { k_spark_moe_route(MoeRouteDesc{logits.data(), b, ids.data(), w.data(), E, K, sigmoid, 1.f, g}); });
        show(1);
        // A router of one column turns its weights into the logits.
        launch(1, [&] { k_eng_moe_fused_router_topk(logits.data(), nullptr, b, &one, ids.data(), w.data(), E, 1, K, 0, 1, sigmoid, g); });
        show(1);
        launch(2, [&] { k_eng_moe_route_batch(logits.data(), b, ids.data(), w.data(), 2, E, K, sigmoid, 1.f, g); });
        show(2);
        launch(2, [&] { k_fp8pf_moe_topk_batch(logits.data(), b, ids.data(), w.data(), 2, E, K, sigmoid, 1, 0, 1.f, g); });
        show(2);
    }
}
'''


def expected(logits, bias, k, groups, keep, two, sigmoid):
    """The rule of transformers' DeepseekV3TopkRouter and DeepseekV2TopkRouter, weights normalized."""
    if sigmoid:
        weights = [1 / (1 + math.exp(-v)) for v in logits]
        scores = [p + b for p, b in zip(weights, bias)]
    else:
        total = sum(map(math.exp, logits))
        weights = scores = [math.exp(v) / total for v in logits]
    allowed = range(len(logits))
    if groups:
        size = len(logits) // groups
        rate = lambda g: sum(sorted(scores[g * size:(g + 1) * size], reverse=True)[:2 if two else 1])
        best = sorted(range(groups), key=rate, reverse=True)[:keep]
        allowed = [e for e in allowed if e // size in best]
    ids = sorted(allowed, key=lambda e: scores[e], reverse=True)[:k]
    total = sum(weights[e] for e in ids)
    return ids, [weights[e] / total for e in ids]


random.seed(7)
# DeepSeek V3's own sizes first, then V2's, the smallest and largest group counts, and no groups.
cases = [(256, 8, 8, 4, 1, 1), (160, 6, 8, 3, 0, 0), (64, 4, 2, 1, 1, 1), (64, 6, 32, 3, 1, 1), (32, 2, 32, 2, 1, 1),
         (256, 8, 0, 0, 0, 1), (160, 6, 0, 0, 0, 0)]
text, answers, changed = "", [], 0
for case in cases:
    experts, k, *rest = case
    rows = [[random.gauss(0, 1) for _ in range(experts)] for _ in range(2)]
    bias = [random.gauss(0, 0.1) for _ in range(experts)]
    text += " ".join(map(str, (*case, *rows[0], *rows[1], *bias))) + "\n"
    pair = [expected(row, bias, k, *rest) for row in rows]
    answers += [pair[:1], pair[:1], pair, pair]
    changed += pair[0][0] != expected(rows[0], bias, k, 0, 0, 0, rest[-1])[0]
assert changed >= 3  # the groups matter in these inputs

with TemporaryDirectory() as directory:
    tmp = Path(directory)
    (tmp / "route.cpp").write_text(source)
    include = cuda_include_dir()
    subprocess.run(["c++", "-std=c++17", "-O1", "-pthread", f"-I{include}", tmp / "route.cpp", "-o", tmp / "route"], check=True)
    output = subprocess.run([tmp / "route"], input=text, capture_output=True, text=True, check=True).stdout.splitlines()
    assert len(output) == len(answers)
    for i, (line, rows) in enumerate(zip(output, answers)):
        numbers = list(map(float, line.split()))
        ids = [e for row in rows for e in row[0]]
        weights = [w for row in rows for w in row[1]]
        assert numbers[::2] == ids, (cases[i // 4], i % 4, numbers[::2], ids)
        assert all(abs(a - b) < 1e-5 for a, b in zip(numbers[1::2], weights)), (cases[i // 4], i % 4)

    build_loader(tmp, 'printf("%u %u %u", e->moe_groups.count, e->moe_groups.keep, e->moe_groups.best_two);')
    cfg, weights = dense()
    # Only the settings are read here, so the layer itself stays a plain one, in DeepSeek's head sizes.
    cfg.update(num_key_value_heads=2, qk_nope_head_dim=16, qk_rope_head_dim=16, v_head_dim=32, kv_lora_rank=0,
               n_routed_experts=64, num_experts_per_tok=4, first_k_dense_replace=1)
    for name in "kv":
        weights[f"model.layers.0.self_attn.{name}_proj.weight"] = [64, 32]
    shard(tmp / "model.safetensors", weights)

    def check(model, result, error=None, **settings):
        text = dict(cfg, **settings)
        (tmp / "config.json").write_text(json.dumps(dict(text, model_type=model)))
        for args in ([], ["buffered"]):
            p = subprocess.run([tmp / "loader", tmp, *args], capture_output=True, text=True)
            assert (p.stdout == result) if error is None else (p.returncode and error in p.stderr), (model, settings, p)

    check("deepseek_v3", "8 4 1", n_group=8, topk_group=4)
    check("deepseek_v3", "8 4 1")
    check("deepseek_v3", "0 0 0", n_group=1, topk_group=1)
    check("deepseek_v2", "8 3 0", n_group=8, topk_group=3, topk_method="group_limited_greedy")
    check("deepseek_v2", "0 0 0", n_group=1, topk_group=1, topk_method="greedy")
    check("glm4_moe", "0 0 0", n_group=8, topk_group=4)
    check("deepseek_v3", "", error="Spark cannot pick", n_group=7, topk_group=4)
    check("deepseek_v3", "", error="Spark cannot pick", n_group=32, topk_group=1)

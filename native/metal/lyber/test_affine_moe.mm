#import "be_ops.h"
#import "be_expert_pager.h"
#import "be_spec.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace be;

// Exercise production projection loading, optional paging, gate/up, down,
// and weighted reduction against independent MLX results from verify_affine_moe.py.
int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc == 3 && std::string(argv[1]) == "--load-dspark") {
            MetalContext ctx;
            Ops ops(ctx);
            Ling33DSparkDrafter drafter(ctx, ops);
            QuantMatrix emb, head; // The parent is only consulted when drafting tokens.
            std::string err;
            if (!ctx.init(0, err) || !ops.init(err) || !drafter.load(argv[2], emb, head, err)) {
                fprintf(stderr, "FAIL %s\n", err.c_str());
                return 1;
            }
            printf("DSpark load passed\n");
            return 0;
        }
        if (argc != 7) {
            fprintf(stderr, "usage: %s shard prefix case mode limit force_m3\n", argv[0]);
            return 2;
        }
        std::string err, prefix = argv[2], mode = argv[4];
        auto fail = [&] { fprintf(stderr, "FAIL %s\n", err.c_str()); return 1; };
        const float limit = atof(argv[5]);
        const bool resident = mode == "resident";
        MetalContext ctx;
        Ops ops(ctx);
        SafetensorsRepo repo, test;
        if (!repo.open_single_file(argv[1], err) || !test.open_single_file(argv[3], err) ||
            !ctx.init(atoi(argv[6]), err) || !ops.init(err)) return fail();
        const bool hy = repo.find(prefix + ".gate_up_proj.weight") != nullptr;
        auto gate_key = prefix + (hy ? ".gate_up_proj" : ".gate_proj");
        auto info = repo.find(gate_key + ".weight");
        auto routes = test.find("ids");
        if (!info || info->shape.size() != 3 || !routes || routes->shape.size() != 2)
            return 2;
        auto down_info=repo.find(prefix+".down_proj.weight");
        if (!down_info || down_info->shape.size()!=3) return 2;
        const uint32_t E = info->shape[0], I = info->shape[1] / (hy ? 2 : 1), K = down_info->shape[1];
        const uint32_t T = routes->shape[0], top_k = routes->shape[1], slots = T * top_k;
        std::vector<std::string> keys;
        auto paged_keys = resident ? nullptr : &keys;
        QuantMatrix gate, up, down;
        if (!ctx.load_affine_expert(repo, gate_key, gate, E, hy ? I*2 : I, K, err, paged_keys) ||
            (!hy && !ctx.load_affine_expert(repo, prefix + ".up_proj", up, E, I, K, err, paged_keys)) ||
            !ctx.load_affine_expert(repo, prefix + ".down_proj", down, E, K, I, err, paged_keys)) return fail();
        auto x = ctx.load_tensor_buf(test, "x", nullptr, true, err);
        auto ids = ctx.load_tensor_buf(test, "ids", nullptr, true, err);
        auto weights = ctx.load_tensor_buf(test, "weights", nullptr, true, err);
        auto expected = ctx.load_tensor_buf(test, "expected", nullptr, true, err);
        if (!x || !ids || !weights || !expected) return fail();
        ExpertPager pager;
        if (!resident) {
            auto policy = mode == "demand" ? EXP_PREFETCH_DEMAND :
                          mode == "l1" ? EXP_PREFETCH_L1 : EXP_PREFETCH_HOT_LRU;
            auto raw = static_cast<const uint32_t*>(ids.contents);
            std::vector<id<MTLBuffer>> buffers;
            std::vector<uint32_t> remap;
            const uint64_t budget = E == 40 ? 1ULL << 20 : 64ULL << 20;
            if (!pager.init(ctx, budget, policy, EXP_IO_PREAD_NOCACHE, 64, err) ||
                !pager.register_layer(repo, 0, keys, err)) return fail();
            if (mode == "l1") pager.hint_prefetch(0, raw, slots, 1);
            if (!pager.gather_layer_experts(0, raw, slots, buffers, remap, err)) return fail();
            if (mode == "hot" && !pager.gather_layer_experts(0, raw, slots, buffers, remap, err)) return fail();
            const uint32_t count = *std::max_element(remap.begin(), remap.end()) + 1;
            ids = ctx.alloc_shared(slots * sizeof(uint32_t), remap.data());
            gate = gate.staged_affine(buffers, 0, count);
            if (!hy) up = up.staged_affine(buffers, 3, count);
            down = down.staged_affine(buffers, hy ? 3 : 6, count);
        }
        auto h = ctx.alloc_shared(slots * I * sizeof(float));
        auto y = ctx.alloc_shared(slots * K * sizeof(float));
        auto out = ctx.alloc_shared(T * K * sizeof(float));
        const auto start_nax=ctx.counters.m4_nax_bf16_dispatches.load();
        auto cb = [ctx.queue() commandBuffer];
        auto enc = [cb computeCommandEncoder];
        if (hy) {
            ops.jangh3_moe(enc, gate, down, x, ids, weights, h, y, out, T, top_k, limit, true);
        } else {
            ops.jangt_moe(enc, gate, up, down, x, ids, weights, nil, nil, nil,
                          h, nil, nil, resident ? nil : y, out, T, top_k, limit, true);
        }
        [enc endEncoding];
        ctx.commit_and_wait(cb);
        if (cb.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "Metal error: %s\n", cb.error.description.UTF8String);
            return 1;
        }
        auto actual = static_cast<const float*>(out.contents);
        auto ref = static_cast<const float*>(expected.contents);
        double sq_diff = 0, sq_ref = 0, max_abs = 0;
        for (uint32_t i = 0; i < T*K; i++) {
            double diff = actual[i] - ref[i];
            sq_diff += diff * diff;
            sq_ref += ref[i] * ref[i];
            max_abs = std::max(max_abs, std::abs(diff));
        }
        double rel = sqrt(sq_diff / sq_ref);
        printf("%s %s E=%u K=%u I=%u T=%u top_k=%u clamp=%.3g force_m3=%s max_abs=%.6g rel_l2=%.6g\n",
               prefix.c_str(), mode.c_str(), E, K, I, T, top_k, limit, argv[6], max_abs, rel);
        const auto nax=ctx.counters.m4_nax_bf16_dispatches.load()-start_nax;
        printf("gate_q%u down_q%u nax_dispatches=%llu\n",gate.bits,down.bits,(unsigned long long)nax);
        if (atoi(argv[6]) && nax) return 3;
        if (ctx.use_nax_bf16() && T>=64 && !nax) return 4;
        // BF16 cooperative matmuls round inputs; leave the existing portable limit intact.
        return std::isfinite(rel) && rel < (nax ? 0.01 : 1e-4) ? 0 : 1;
    }
}
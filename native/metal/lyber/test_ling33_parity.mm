// BloodEngine — Ling-3.3-Flash Native Metal Parity & Benchmark Runner
#import "be_ling33.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

static double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

int main(int argc, char** argv) {
    @autoreleasepool {
        const char* env_model = std::getenv("BE_LING33_MODEL_DIR");
        std::string model_dir = env_model ? env_model : "";
        std::string tokens_csv = "156892,156893,9125,198,2610,525,264,10950,17847,13,156895,198,156893,872,198,3838,374,279,6722,315,9625,30,156895,198,156893,77091,198";
        uint32_t gen_n = 32;
        bool force_m3 = false;
        bool unfused_moe = false;
        uint64_t pager_gb = 0;
        bool kv_bf16 = false;
        bool test_rollback = false;

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--model" && i + 1 < argc) model_dir = argv[++i];
            else if (a == "--tokens" && i + 1 < argc) tokens_csv = argv[++i];
            else if (a == "--gen" && i + 1 < argc) gen_n = (uint32_t)atoi(argv[++i]);
            else if (a == "--force-metal3") force_m3 = true;
            else if (a == "--unfused-moe") unfused_moe = true;
            else if (a == "--pager-gb" && i + 1 < argc) pager_gb = (uint64_t)atoll(argv[++i]);
            else if (a == "--kv-bf16") kv_bf16 = true;
            else if (a == "--test-rollback") test_rollback = true;
        }

        std::vector<uint32_t> prompt;
        {
            std::stringstream ss(tokens_csv);
            std::string item;
            while (std::getline(ss, item, ',')) {
                if (!item.empty()) prompt.push_back((uint32_t)strtoul(item.c_str(), nullptr, 10));
            }
        }

        std::string err;
        be::MetalContext ctx;
        if (!ctx.init(force_m3 ? 1u : 0u, err)) {
            fprintf(stderr, "MetalContext init failed: %s\n", err.c_str());
            return 1;
        }
        be::Ops ops(ctx);
        if (!ops.init(err)) {
            fprintf(stderr, "Ops init failed: %s\n", err.c_str());
            return 1;
        }

        be::Ling33RuntimeOptions opts;
        opts.force_metal3 = force_m3;
        opts.use_nax = !force_m3;
        opts.use_fused_moe = !unfused_moe;
        opts.kv_quant_q8 = !kv_bf16;
        opts.expert_budget_bytes = pager_gb * 1024ULL * 1024ULL * 1024ULL;

        double t_load0 = now_ms();
        be::Ling33Model model(ctx, ops);
        if (!model.load(model_dir, opts, err)) {
            fprintf(stderr, "LOAD FAILED: %s\n", err.c_str());
            return 1;
        }
        double load_s = (now_ms() - t_load0) / 1000.0;

        be::Ling33State state;
        model.init_state(state);

        std::vector<float> logits;
        uint32_t next_tok = 0;
        be::Ling33StepStats st_pre;
        if (!model.forward_tokens(prompt.data(), (uint32_t)prompt.size(), state,
                                  &logits, &next_tok, &st_pre, err)) {
            fprintf(stderr, "PREFILL FAILED: %s\n", err.c_str());
            return 1;
        }

        // Top-10 logits
        std::vector<uint32_t> idx(logits.size());
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + 10, idx.end(),
                          [&](uint32_t a, uint32_t b) { return logits[a] > logits[b]; });

        // Optional KDA/MLA state serialize+restore & rollback self-test
        if (test_rollback) {
            auto blob = state.serialize_to_bytes();
            be::Ling33State s2;
            model.init_state(s2);
            if (!s2.deserialize_from_bytes(ctx, blob.data(), blob.size(), err)) {
                fprintf(stderr, "DESERIALIZE FAILED: %s\n", err.c_str());
                return 2;
            }
            uint32_t tok_a = 0, tok_b = 0;
            std::vector<float> la, lb;
            model.forward_tokens(&next_tok, 1, state, &la, &tok_a, nullptr, err);
            model.forward_tokens(&next_tok, 1, s2,    &lb, &tok_b, nullptr, err);
            float max_diff = 0.0f;
            for (size_t i = 0; i < la.size(); ++i) max_diff = std::max(max_diff, fabsf(la[i] - lb[i]));
            fprintf(stderr, "[STATE-ROUNDTRIP] blob=%.2f MiB tok_a=%u tok_b=%u max_logit_diff=%.2e\n",
                    blob.size() / (1024.0 * 1024.0), tok_a, tok_b, max_diff);
            // Reset state back to prefill
            state.deserialize_from_bytes(ctx, blob.data(), blob.size(), err);
        }

        std::vector<uint32_t> gen;
        gen.push_back(next_tok);
        double t_dec0 = now_ms();
        uint64_t total_m3 = st_pre.m3_dispatches, total_m4 = st_pre.m4_nax_dispatches;
        uint64_t total_ssd = st_pre.pager_ssd_bytes;
        for (uint32_t g = 1; g < gen_n; ++g) {
            be::Ling33StepStats st;
            uint32_t cur = gen.back();
            if (!model.forward_tokens(&cur, 1, state, nullptr, &next_tok, &st, err)) {
                fprintf(stderr, "DECODE FAILED at step %u: %s\n", g, err.c_str());
                return 1;
            }
            total_m3 += st.m3_dispatches;
            total_m4 += st.m4_nax_dispatches;
            total_ssd += st.pager_ssd_bytes;
            gen.push_back(next_tok);
        }
        double dec_ms = now_ms() - t_dec0;
        double dec_tps = (gen_n > 1) ? ((gen_n - 1) * 1000.0 / dec_ms) : 0.0;

        printf("{\n");
        printf("  \"model\": \"%s\",\n", model_dir.c_str());
        printf("  \"load_s\": %.3f,\n", load_s);
        printf("  \"prefill_ms\": %.2f,\n", st_pre.wall_ms);
        printf("  \"prefill_tps\": %.2f,\n", prompt.size() * 1000.0 / st_pre.wall_ms);
        printf("  \"decode_tps\": %.2f,\n", dec_tps);
        printf("  \"pager_ssd_bytes\": %llu,\n", (unsigned long long)total_ssd);
        printf("  \"m3_dispatches\": %llu,\n", (unsigned long long)total_m3);
        printf("  \"m4_nax_dispatches\": %llu,\n", (unsigned long long)total_m4);
        printf("  \"top10_ids\": [");
        for (int i = 0; i < 10; ++i) printf("%s%u", i ? "," : "", idx[i]);
        printf("],\n  \"top10_logits\": [");
        for (int i = 0; i < 10; ++i) printf("%s%.6f", i ? "," : "", logits[idx[i]]);
        printf("],\n  \"generated_ids\": [");
        for (size_t i = 0; i < gen.size(); ++i) printf("%s%u", i ? "," : "", gen[i]);
        printf("]\n}\n");
        return 0;
    }
}

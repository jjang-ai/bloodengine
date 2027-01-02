#import "be_hy41.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace be;

static std::vector<uint32_t> parse_ids(const std::string& s) {
    std::vector<uint32_t> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back((uint32_t)std::stoul(tok));
    }
    return out;
}

int main(int argc, char** argv) {
    const char* env_model = std::getenv("BE_HY41_MODEL_DIR");
    std::string model_dir = env_model ? env_model : "";
    std::vector<uint32_t> prompt = {120000, 120006, 9125, 198, 2675, 525, 264, 10950, 17847, 13, 120007, 198};
    uint32_t gen_tokens = 16;
    bool force_m3 = false;
    bool use_q8_kv = false;
    bool unfused_moe = false;
    bool use_dfly2 = false;
    bool probe_layers = false;
    uint64_t pager_gb = 0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--tokens" && i + 1 < argc) prompt = parse_ids(argv[++i]);
        else if (a == "--gen" && i + 1 < argc) gen_tokens = (uint32_t)std::stoul(argv[++i]);
        else if (a == "--force-metal3") force_m3 = true;
        else if (a == "--q8-kv") use_q8_kv = true;
        else if (a == "--unfused-moe") unfused_moe = true;
        else if (a == "--dfly2") use_dfly2 = true;
        else if (a == "--probe") probe_layers = true;
        else if (a == "--pager-gb" && i + 1 < argc) pager_gb = std::stoull(argv[++i]);
    }

    Hy41Options opts;
    opts.max_seq_len = 4096;
    opts.kv_quant_q8 = use_q8_kv;
    opts.use_fused_moe = !unfused_moe;
    opts.force_metal3 = force_m3;
    opts.use_dfly2 = use_dfly2;
    opts.expert_budget_bytes = pager_gb * 1024ULL * 1024ULL * 1024ULL;

    auto t0 = std::chrono::steady_clock::now();
    Hy41Model model;
    std::string err;
    if (!model.load(model_dir, opts, err)) {
        fprintf(stderr, "LOAD FAILED: %s\n", err.c_str());
        return 1;
    }
    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    // Verify Engram multipliers match NumPy PCG64 bit-for-bit!
    fprintf(stderr, "[HY41] Loaded in %.2fs | GPU=%s | NAX=%d | resident=%.2f GiB | EngramSSD=%.2f GiB\n",
            load_s, model.ctx().caps().device_name, (int)model.ctx().use_nax_bf16(),
            model.resident_weight_bytes() / (1024.0 * 1024.0 * 1024.0),
            model.engram().total_table_bytes() / (1024.0 * 1024.0 * 1024.0));
    for (uint32_t zidx : {1u, 11u, 21u, 31u}) {
        const auto& m = model.engram().multipliers_for(zidx);
        fprintf(stderr, "  Engram L%u mults=[%lld, %lld, %lld]\n",
                zidx, (long long)m[0], (long long)m[1], (long long)m[2]);
    }

    auto state = model.create_state(4096);
    std::vector<float> logits;
    Hy41StepStats pf_st;
    Hy41DebugProbe probe;
    probe.capture_layers = probe_layers;
    probe.capture_router = probe_layers;

    if (!model.forward(*state, prompt.data(), (uint32_t)prompt.size(), logits, false, &pf_st,
                       probe_layers ? &probe : nullptr, err)) {
        fprintf(stderr, "PREFILL FAILED: %s\n", err.c_str());
        return 2;
    }

    // Top-10 logits from prefill
    std::vector<uint32_t> order(logits.size());
    for (uint32_t i = 0; i < (uint32_t)logits.size(); ++i) order[i] = i;
    std::partial_sort(order.begin(), order.begin() + 10, order.end(), [&](uint32_t a, uint32_t b) {
        return logits[a] > logits[b];
    });
    uint32_t next_tok = order[0];

    // Generate `gen_tokens` greedy tokens
    std::vector<uint32_t> generated;
    generated.push_back(next_tok);
    double dec_t0 = std::chrono::steady_clock::now().time_since_epoch().count() * 1e-9;
    double dec_ms_sum = 0.0;
    uint64_t total_m3 = pf_st.m3_dispatches, total_m4 = pf_st.m4_nax_dispatches;

    for (uint32_t step = 1; step < gen_tokens; ++step) {
        Hy41StepStats st;
        if (use_dfly2) {
            std::vector<uint32_t> batch_toks;
            if (!model.generate_step_dfly2(*state, next_tok, batch_toks, &st, err)) {
                fprintf(stderr, "DFLY2 STEP FAILED: %s\n", err.c_str());
                return 3;
            }
            dec_ms_sum += st.prefill_or_step_ms;
            total_m3 += st.m3_dispatches; total_m4 += st.m4_nax_dispatches;
            for (uint32_t tk : batch_toks) {
                if (generated.size() < gen_tokens) generated.push_back(tk);
                next_tok = tk;
            }
            if (generated.size() >= gen_tokens) break;
        } else {
            std::vector<float> step_logits;
            if (!model.forward(*state, &next_tok, 1, step_logits, false, &st, nullptr, err)) {
                fprintf(stderr, "DECODE STEP %u FAILED: %s\n", step, err.c_str());
                return 3;
            }
            dec_ms_sum += st.prefill_or_step_ms;
            total_m3 += st.m3_dispatches; total_m4 += st.m4_nax_dispatches;
            next_tok = (uint32_t)(std::max_element(step_logits.begin(), step_logits.end()) - step_logits.begin());
            generated.push_back(next_tok);
        }
    }
    (void)dec_t0;
    double dec_tps = (generated.size() > 1 && dec_ms_sum > 0.0)
                     ? ((double)(generated.size() - 1) * 1000.0 / dec_ms_sum) : 0.0;

    // Emit clean JSON to stdout for parity comparison with vMLX!
    printf("{\n");
    printf("  \"model\": \"%s\",\n", model_dir.c_str());
    printf("  \"load_s\": %.3f,\n", load_s);
    printf("  \"prefill_ms\": %.2f,\n", pf_st.prefill_or_step_ms);
    printf("  \"prefill_tps\": %.2f,\n", (double)prompt.size() * 1000.0 / std::max(pf_st.prefill_or_step_ms, 0.001));
    printf("  \"decode_tps\": %.2f,\n", dec_tps);
    printf("  \"engram_ssd_bytes\": %llu,\n", (unsigned long long)pf_st.engram_ssd_bytes);
    printf("  \"m3_dispatches\": %llu,\n", (unsigned long long)total_m3);
    printf("  \"m4_nax_dispatches\": %llu,\n", (unsigned long long)total_m4);
    printf("  \"top10_ids\": [");
    for (int i = 0; i < 10; ++i) printf("%s%u", i ? "," : "", order[i]);
    printf("],\n");
    printf("  \"top10_logits\": [");
    for (int i = 0; i < 10; ++i) printf("%s%.6f", i ? "," : "", logits[order[i]]);
    printf("],\n");
    printf("  \"generated_ids\": [");
    for (size_t i = 0; i < generated.size(); ++i) printf("%s%u", i ? "," : "", generated[i]);
    printf("]");
    if (probe_layers) {
        printf(",\n  \"layer_l2\": [");
        for (size_t i = 0; i < probe.layer_norm_l2.size(); ++i)
            printf("%s%.5f", i ? "," : "", probe.layer_norm_l2[i]);
        printf("],\n  \"router_l1_ids\": [");
        for (size_t i = 0; i < probe.router_ids[1].size(); ++i)
            printf("%s%u", i ? "," : "", probe.router_ids[1][i]);
        printf("],\n  \"router_l1_wts\": [");
        for (size_t i = 0; i < probe.router_wts[1].size(); ++i)
            printf("%s%.5f", i ? "," : "", probe.router_wts[1][i]);
        printf("]");
    }
    printf("\n}\n");
    return 0;
}

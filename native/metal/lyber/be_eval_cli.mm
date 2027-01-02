#include "be_lyber_api.h"
#include <cstdio>
#include <charconv>
#include <cmath>
#include <iomanip>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static std::vector<int32_t> parse_csv_ids(const std::string& s) {
    std::vector<int32_t> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        int32_t v=-1;
        auto r=std::from_chars(tok.data(),tok.data()+tok.size(),v);
        if (v<0 || r.ec!=std::errc{} || r.ptr!=tok.data()+tok.size()) return {-1};
        out.push_back(v);
    }
    if (s.empty() || s.back()==',') return {-1};
    return out;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: be_eval_cli <model_dir> [--spec] [--force-metal3] [--kv bf16|q8] [--expert-budget-gb N] [--prefetch resident|l1|demand]\n");
        return 1;
    }
    const char* model_dir = argv[1];
    be_runtime_config_t cfg{};
    cfg.force_metal3 = 0;
    cfg.use_fused_kernels = 1;
    cfg.use_speculation = 0;
    cfg.kv_quant = BE_KV_Q8;
    cfg.max_context_len = 36864;
    cfg.expert_budget_bytes = 0;
    cfg.expert_prefetch_mode = BE_PREFETCH_RESIDENT;
    cfg.expert_io_mode = BE_IO_PREAD_NOCACHE;
    cfg.temperature = 0.0f;
    cfg.seed = 42;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--spec") cfg.use_speculation = 1;
        else if (a == "--force-metal3") cfg.force_metal3 = 1;
        else if (a == "--kv" && i + 1 < argc) {
            std::string kv = argv[++i];
            if(kv!="q8" && kv!="bf16") return 64;
            cfg.kv_quant = (kv == "bf16") ? BE_KV_BF16 : BE_KV_Q8;
        } else if (a == "--max-seq" && i + 1 < argc) {
            std::string s=argv[++i]; auto r=std::from_chars(s.data(),s.data()+s.size(),cfg.max_context_len);
            if(r.ec!=std::errc{} || r.ptr!=s.data()+s.size() || !cfg.max_context_len || cfg.max_context_len>36864) return 64;
        } else if (a == "--expert-budget-gb" && i + 1 < argc) {
            char* end=nullptr; double b=std::strtod(argv[++i],&end);
            if(!std::isfinite(b) || b<=0 || b>128 || !end || *end) return 64;
            cfg.expert_budget_bytes=uint64_t(b*1073741824.0);
        } else if (a == "--prefetch" && i + 1 < argc) {
            std::string pm = argv[++i];
            if (pm == "demand") cfg.expert_prefetch_mode = BE_PREFETCH_DEMAND;
            else if (pm == "l1") cfg.expert_prefetch_mode = BE_PREFETCH_L1_PRED;
            else if (pm=="hotset") cfg.expert_prefetch_mode=BE_PREFETCH_HOT_SET;
            else if (pm=="adaptive") cfg.expert_prefetch_mode=BE_PREFETCH_ADAPTIVE;
            else if (pm=="spec_aware") cfg.expert_prefetch_mode=BE_PREFETCH_SPEC_AWARE;
            else if (pm=="resident") cfg.expert_prefetch_mode=BE_PREFETCH_RESIDENT;
            else return 64;
        } else if (a == "--io" && i + 1 < argc) {
            std::string io = argv[++i];
            if (io == "mmap") cfg.expert_io_mode = BE_IO_MMAP;
            else if(io=="pread_nocache") cfg.expert_io_mode=BE_IO_PREAD_NOCACHE;
            else return 64;
        } else return 64;
    }
    if ((cfg.expert_budget_bytes==0)!=(cfg.expert_prefetch_mode==BE_PREFETCH_RESIDENT)) return 64;

    char err[512] = {0};
    be_run_telemetry_t ltel{};
    be_engine_t* eng = be_engine_load(model_dir, &cfg, &ltel, err, sizeof(err));
    if (!eng) {
        std::printf("{\"ok\":false,\"error\":\"%s\"}\n", err);
        std::fflush(stdout);
        return 2;
    }
    char jbuf[8192];
    be_telemetry_to_json(&ltel, jbuf, sizeof(jbuf));
    std::printf("{\"ok\":true,\"event\":\"loaded\",\"load_telemetry\":%s}\n", jbuf);
    std::fflush(stdout);

    // Line-protocol commands:
    //   PPL <comma-separated-token-ids>
    //   GEN <max_tokens> <stop_ids_csv_or_none> <comma-separated-token-ids>
    //   QUIT
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        if (line == "QUIT") break;
        std::istringstream iss(line);
        std::string cmd;
        iss >> cmd;
        if (cmd=="LOGITS") {
            std::string ids_str; iss>>ids_str;auto ids=parse_csv_ids(ids_str);
            auto sess=be_session_create(eng,"reference"); std::vector<float> row(be_engine_vocab_size(eng));
            int rc=be_session_eval_logits(sess,ids.data(),ids.size(),0,row.data(),row.size(),nullptr,nullptr,nullptr);
            if(sess) be_session_destroy(sess);
            if(rc) std::cout<<"{\"ok\":false,\"rc\":"<<rc<<"}"<<std::endl;
            else {std::cout<<"{\"ok\":true,\"logits\":["<<std::setprecision(9);
                for(size_t i=0;i<row.size();i++) std::cout<<(i?",":"")<<row[i];
                std::cout<<"]}"<<std::endl;}
        } else if (cmd == "PPL") {
            std::string ids_str;
            iss >> ids_str;
            auto ids = parse_csv_ids(ids_str);
            double nll = 0.0, pms = 0.0;
            uint32_t scored = 0;
            int32_t last_argm = -1;
            err[0] = 0;
            int rc = be_engine_score_tokens(eng, ids.data(), (uint32_t)ids.size(),
                                            &nll, &scored, &last_argm, &pms, err, sizeof(err));
            if (rc != 0) {
                std::printf("{\"ok\":false,\"rc\":%d,\"error\":\"%s\"}\n", rc, err);
            } else {
                std::printf("{\"ok\":true,\"nll_sum\":%.9f,\"scored_tokens\":%u,\"last_argmax\":%d,\"prefill_ms\":%.3f}\n",
                            nll, scored, last_argm, pms);
            }
            std::fflush(stdout);
        } else if (cmd == "GEN") {
            uint32_t max_tok = 64;
            std::string stop_str, ids_str;
            if(!(iss >> max_tok >> stop_str >> ids_str) || !max_tok || max_tok>cfg.max_context_len) {
                std::cout<<"{\"ok\":false,\"rc\":-1}"<<std::endl;continue;
            }
            auto ids = parse_csv_ids(ids_str);
            std::vector<int32_t> stops;
            if (stop_str != "none" && stop_str != "-") stops = parse_csv_ids(stop_str);

            be_session_t* sess = be_session_create(eng, "eval");
            std::vector<int32_t> out(max_tok + 16, 0);
            uint32_t n_out = 0;
            be_run_telemetry_t gtel{};
            int rc = be_session_generate(sess, ids.data(), (uint32_t)ids.size(),
                                         nullptr, 0, max_tok,
                                         stops.empty() ? nullptr : stops.data(), (uint32_t)stops.size(),
                                         out.data(), &n_out, nullptr, nullptr, &gtel);
            be_session_destroy(sess);
            if (rc != 0) {
                std::printf("{\"ok\":false,\"rc\":%d}\n", rc);
            } else {
                gtel.load_ms = ltel.load_ms;
                be_telemetry_to_json(&gtel, jbuf, sizeof(jbuf));
                std::printf("{\"ok\":true,\"tokens\":[");
                for (uint32_t i = 0; i < n_out; ++i) std::printf("%s%d", i ? "," : "", out[i]);
                std::printf("],\"telemetry\":%s}\n", jbuf);
            }
            std::fflush(stdout);
        }
    }
    be_engine_destroy(eng);
    return 0;
}
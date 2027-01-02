// BloodEngine — Native Metal Ling-3.3-Flash (BailingMoeV3-VL / JANGT15_128G) Engine
#import "be_ling33.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>

namespace be {

static double now_ms_l33() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

bool Ling33Config::parse_from_json(const JsonVal& root, std::string& err) {
    const JsonVal& c = root.has("text_config") ? root.get("text_config") : root;
    auto gi = [&](const char* k, uint32_t def) -> uint32_t {
        return c.has(k) ? (uint32_t)c.get(k).as_i64(def) : def;
    };
    auto gf = [&](const char* k, float def) -> float {
        return c.has(k) ? (float)c.get(k).as_f64(def) : def;
    };
    auto gb = [&](const char* k, bool def) -> bool {
        return c.has(k) ? c.get(k).as_bool(def) : def;
    };

    num_hidden_layers = gi("num_hidden_layers", 72);
    hidden_size = gi("hidden_size", 4096);
    intermediate_size = gi("intermediate_size", 10240);
    moe_intermediate_size = gi("moe_intermediate_size", 1280);
    moe_shared_intermediate_size = gi("moe_shared_expert_intermediate_size", 1280);
    first_k_dense_replace = gi("first_k_dense_replace", 4);
    vocab_size = gi("vocab_size", 157184);
    num_experts = gi("num_experts", 512);
    num_experts_per_tok = gi("num_experts_per_tok", 8);
    n_group = gi("n_group", 8);
    topk_group = gi("topk_group", 4);
    norm_topk_prob = gb("norm_topk_prob", true);
    routed_scaling_factor = gf("routed_scaling_factor", 2.5f);

    num_attention_heads = gi("num_attention_heads", 64);
    head_dim = gi("head_dim", 128);
    q_lora_rank = gi("q_lora_rank", 1536);
    kv_lora_rank = gi("kv_lora_rank", 512);
    qk_nope_head_dim = gi("qk_nope_head_dim", 128);
    qk_rope_head_dim = gi("qk_rope_head_dim", 64);
    v_head_dim = gi("v_head_dim", 128);
    short_conv_kernel_size = gi("short_conv_kernel_size", 4);
    rope_theta = gf("rope_theta", 20000000.0f);
    rms_norm_eps = gf("rms_norm_eps", 1e-6f);
    kda_lower_bound = gf("kda_lower_bound", -5.0f);
    eos_token_id = gi("eos_token_id", 156895);

    is_mla_layer.assign(num_hidden_layers, false);
    if (c.has("layer_group_size")) {
        const JsonVal& lgs = c.get("layer_group_size");
        if (lgs.type == JsonVal::J_ARR) {
            for (size_t i = 0; i < lgs.arr.size() && i < num_hidden_layers; ++i) {
                is_mla_layer[i] = (lgs.arr[i].as_i64(1) == 0);
            }
        }
    } else {
        for (uint32_t i = 0; i < num_hidden_layers; ++i) {
            is_mla_layer[i] = (((i + 1u) % 8u) == 0u);
        }
    }

    expert_swiglu_limit.assign(num_hidden_layers, 0.0f);
    if (c.has("expert_swiglu_limit_list")) {
        const JsonVal& el = c.get("expert_swiglu_limit_list");
        if (el.type == JsonVal::J_ARR) {
            for (size_t i = 0; i < el.arr.size() && i < num_hidden_layers; ++i) {
                expert_swiglu_limit[i] = (float)el.arr[i].as_f64(0.0);
            }
        }
    }
    share_swiglu_limit.assign(num_hidden_layers, 0.0f);
    if (c.has("share_expert_swiglu_limit_list")) {
        const JsonVal& sl = c.get("share_expert_swiglu_limit_list");
        if (sl.type == JsonVal::J_ARR) {
            for (size_t i = 0; i < sl.arr.size() && i < num_hidden_layers; ++i) {
                share_swiglu_limit[i] = (float)sl.arr[i].as_f64(0.0);
            }
        }
    }
    (void)err;
    return true;
}

void Ling33State::reset() {
    position = 0;
    token_history.clear();
    for (auto& ls : layers) {
        ls.seq_len = 0;
        ls.snap_len = 0;
        if (!ls.is_mla) {
            if (ls.conv_q) memset([ls.conv_q contents], 0, [ls.conv_q length]);
            if (ls.conv_k) memset([ls.conv_k contents], 0, [ls.conv_k length]);
            if (ls.conv_v) memset([ls.conv_v contents], 0, [ls.conv_v length]);
            if (ls.S)      memset([ls.S contents], 0, [ls.S length]);
        }
    }
}

bool Ling33State::clone_from(MetalContext& ctx, const Ling33State& src) {
    position = src.position;
    token_history = src.token_history;
    layers.resize(src.layers.size());
    for (size_t i = 0; i < src.layers.size(); ++i) {
        const auto& s = src.layers[i];
        auto& d = layers[i];
        d.is_mla = s.is_mla;
        d.max_seq = s.max_seq;
        d.seq_len = s.seq_len;
        d.quant_q8 = s.quant_q8;
        d.snap_len = 0;
        if (!s.is_mla) {
            d.conv_q = ctx.alloc_shared([s.conv_q length], [s.conv_q contents]);
            d.conv_k = ctx.alloc_shared([s.conv_k length], [s.conv_k contents]);
            d.conv_v = ctx.alloc_shared([s.conv_v length], [s.conv_v contents]);
            d.S      = ctx.alloc_shared([s.S length],      [s.S contents]);
        } else {
            d.ckv = ctx.alloc_shared([s.ckv length]);
            if (s.seq_len > 0) {
                size_t row_b = s.quant_q8 ? 512 : 1024;
                memcpy([d.ckv contents], [s.ckv contents], (size_t)s.seq_len * row_b);
            }
            if (s.ckv_sc) {
                d.ckv_sc = ctx.alloc_shared([s.ckv_sc length]);
                if (s.seq_len > 0) memcpy([d.ckv_sc contents], [s.ckv_sc contents], (size_t)s.seq_len * 4);
            }
            d.kpe = ctx.alloc_shared([s.kpe length]);
            if (s.seq_len > 0) memcpy([d.kpe contents], [s.kpe contents], (size_t)s.seq_len * 128);
        }
    }
    return true;
}

bool Ling33State::rollback_speculative(uint32_t keep_count, MetalContext* ctx) {
    if (keep_count == 0) return false;
    uint32_t idx = keep_count - 1u;
    uint32_t drop_tokens = 0;
    const size_t c_sz = 3ULL * 8192ULL * sizeof(float);
    const size_t s_sz = 64ULL * 128ULL * 128ULL * sizeof(float);
    id<MTLCommandBuffer> cb = (ctx && ctx->queue()) ? [ctx->queue() commandBuffer] : nil;
    id<MTLBlitCommandEncoder> blit = cb ? [cb blitCommandEncoder] : nil;
    for (auto& ls : layers) {
        if (ls.is_mla) {
            if (ls.seq_len >= ls.snap_len && keep_count <= ls.snap_len) {
                uint32_t drop = ls.snap_len - keep_count;
                ls.seq_len -= drop;
                drop_tokens = drop;
            }
            ls.snap_len = 0;
        } else {
            if (idx >= ls.snap_len || !ls.snap_S || !ls.snap_conv_q) {
                if (blit) [blit endEncoding];
                return false;
            }
            drop_tokens = ls.snap_len - keep_count;
            if (blit) {
                [blit copyFromBuffer:ls.snap_conv_q sourceOffset:idx * c_sz toBuffer:ls.conv_q destinationOffset:0 size:c_sz];
                [blit copyFromBuffer:ls.snap_conv_k sourceOffset:idx * c_sz toBuffer:ls.conv_k destinationOffset:0 size:c_sz];
                [blit copyFromBuffer:ls.snap_conv_v sourceOffset:idx * c_sz toBuffer:ls.conv_v destinationOffset:0 size:c_sz];
                [blit copyFromBuffer:ls.snap_S      sourceOffset:idx * s_sz toBuffer:ls.S      destinationOffset:0 size:s_sz];
            } else {
                memcpy([ls.conv_q contents], (const uint8_t*)[ls.snap_conv_q contents] + idx * c_sz, c_sz);
                memcpy([ls.conv_k contents], (const uint8_t*)[ls.snap_conv_k contents] + idx * c_sz, c_sz);
                memcpy([ls.conv_v contents], (const uint8_t*)[ls.snap_conv_v contents] + idx * c_sz, c_sz);
                memcpy([ls.S contents],      (const uint8_t*)[ls.snap_S contents]      + idx * s_sz, s_sz);
            }
            ls.snap_len = 0;
        }
    }
    if (blit) {
        [blit endEncoding];
        ctx->commit_and_wait(cb);
    }
    if (drop_tokens > 0) {
        if (position >= drop_tokens) position -= drop_tokens;
        if (token_history.size() >= drop_tokens) token_history.resize(token_history.size() - drop_tokens);
    }
    return true;
}

std::vector<uint8_t> Ling33State::serialize_to_bytes() const {
    std::vector<uint8_t> out;
    auto push = [&](const void* p, size_t n) {
        const uint8_t* b = (const uint8_t*)p;
        out.insert(out.end(), b, b + n);
    };
    uint32_t magic = 0x4C333353u; // "L33S"
    uint32_t ver = 1u;
    uint32_t nlayers = (uint32_t)layers.size();
    uint32_t nhist = (uint32_t)token_history.size();
    push(&magic, 4); push(&ver, 4); push(&position, 4); push(&nlayers, 4); push(&nhist, 4);
    if (nhist) push(token_history.data(), nhist * 4);
    for (const auto& ls : layers) {
        uint8_t mla = ls.is_mla ? 1 : 0;
        uint8_t q8 = ls.quant_q8 ? 1 : 0;
        push(&mla, 1); push(&q8, 1);
        push(&ls.seq_len, 4);
        if (!ls.is_mla) {
            push([ls.conv_q contents], [ls.conv_q length]);
            push([ls.conv_k contents], [ls.conv_k length]);
            push([ls.conv_v contents], [ls.conv_v length]);
            push([ls.S contents],      [ls.S length]);
        } else {
            size_t row_b = ls.quant_q8 ? 512 : 1024;
            if (ls.seq_len > 0) {
                push([ls.ckv contents], (size_t)ls.seq_len * row_b);
                if (ls.quant_q8) push([ls.ckv_sc contents], (size_t)ls.seq_len * 4);
                push([ls.kpe contents], (size_t)ls.seq_len * 128);
            }
        }
    }
    return out;
}

bool Ling33State::deserialize_from_bytes(MetalContext& ctx, const uint8_t* data, size_t nbytes, std::string& err) {
    size_t off = 0;
    auto pop = [&](void* dst, size_t n) -> bool {
        if (off + n > nbytes) { err = "truncated Ling33State"; return false; }
        memcpy(dst, data + off, n);
        off += n;
        return true;
    };
    uint32_t magic = 0, ver = 0, nlayers = 0, nhist = 0;
    if (!pop(&magic, 4) || !pop(&ver, 4) || !pop(&position, 4) || !pop(&nlayers, 4) || !pop(&nhist, 4)) return false;
    if (magic != 0x4C333353u || ver != 1u || nlayers != layers.size()) { err = "invalid Ling33State header"; return false; }
    token_history.resize(nhist);
    if (nhist && !pop(token_history.data(), nhist * 4)) return false;
    for (uint32_t i = 0; i < nlayers; ++i) {
        auto& ls = layers[i];
        uint8_t mla = 0, q8 = 0;
        uint32_t sl = 0;
        if (!pop(&mla, 1) || !pop(&q8, 1) || !pop(&sl, 4)) return false;
        if ((mla != 0) != ls.is_mla) { err = "layer type mismatch"; return false; }
        ls.seq_len = sl;
        if (!ls.is_mla) {
            if (!pop([ls.conv_q contents], [ls.conv_q length])) return false;
            if (!pop([ls.conv_k contents], [ls.conv_k length])) return false;
            if (!pop([ls.conv_v contents], [ls.conv_v length])) return false;
            if (!pop([ls.S contents],      [ls.S length])) return false;
        } else {
            if (sl > ls.max_seq || (q8 != 0) != ls.quant_q8) { err = "MLA cache geometry mismatch"; return false; }
            size_t row_b = ls.quant_q8 ? 512 : 1024;
            if (sl > 0) {
                if (!pop([ls.ckv contents], (size_t)sl * row_b)) return false;
                if (ls.quant_q8 && !pop([ls.ckv_sc contents], (size_t)sl * 4)) return false;
                if (!pop([ls.kpe contents], (size_t)sl * 128)) return false;
            }
        }
    }
    (void)ctx;
    return true;
}

Ling33Model::Ling33Model(MetalContext& ctx, Ops& ops) : ctx_(ctx), ops_(ops) {}
Ling33Model::~Ling33Model() {}

bool Ling33Model::load(const std::string& model_dir, const Ling33RuntimeOptions& opts, std::string& err) {
    double t0 = now_ms_l33();
    model_dir_ = model_dir;
    opts_ = opts;
    resident_bytes_ = 0;

    if (!repo_.open(model_dir, err)) return false;

    std::ifstream cf(model_dir + "/config.json");
    if (!cf) { err = "Cannot open config.json"; return false; }
    std::stringstream ss; ss << cf.rdbuf();
    JsonVal cfg_json;
    if (!parse_json(ss.str(), cfg_json, err)) return false;
    if (!cfg_.parse_from_json(cfg_json, err)) return false;

    auto load_qm = [&](const std::string& prefix, QuantMatrix& out, bool skip_w = false) -> bool {
        return ctx_.load_quant_matrix(repo_, prefix, out, opts_.load_nocache, err, &resident_bytes_, false, skip_w);
    };
    auto load_buf = [&](const std::string& name) -> id<MTLBuffer> {
        return ctx_.load_tensor_buf(repo_, name, nullptr, opts_.load_nocache, err, &resident_bytes_);
    };

    if (!load_qm("model.word_embeddings", embed_tokens_)) return false;
    final_norm_ = load_buf("model.norm.weight");
    if (!final_norm_) return false;
    if (!load_qm("lm_head", lm_head_)) return false;

    std::vector<float> zsink(cfg_.num_attention_heads, -1e9f);
    zero_sinks_ = ctx_.alloc_shared(zsink.size() * 4, zsink.data());

    bool use_pager = (opts_.expert_budget_bytes > 0);
    if (use_pager) {
        pager_ = std::make_unique<ExpertPager>();
        if (!pager_->init(ctx_, opts_.expert_budget_bytes, opts_.expert_prefetch_mode,
                          opts_.expert_io_backend, 64, err)) return false;
    }

    layers_.clear();
    layers_.resize(cfg_.num_hidden_layers);
    affine_experts_ = repo_.has("model.layers." + std::to_string(cfg_.first_k_dense_replace) +
                               ".mlp.switch_mlp.gate_proj.weight");

    for (uint32_t L = 0; L < cfg_.num_hidden_layers; ++L) {
        Ling33LayerWeights& lw = layers_[L];
        lw.layer_idx = L;
        lw.is_mla = cfg_.is_mla_layer[L];
        lw.is_moe = (L >= cfg_.first_k_dense_replace);
        lw.expert_swiglu_lim = cfg_.expert_swiglu_limit[L];
        lw.share_swiglu_lim = cfg_.share_swiglu_limit[L];

        std::string p = "model.layers." + std::to_string(L);
        lw.input_ln = load_buf(p + ".input_layernorm.weight");
        lw.post_attn_ln = load_buf(p + ".post_attention_layernorm.weight");
        if (!lw.input_ln || !lw.post_attn_ln) return false;

        if (!lw.is_mla) {
            if (!load_qm(p + ".attention.q_proj", lw.q_proj)) return false;
            if (!load_qm(p + ".attention.k_proj", lw.k_proj)) return false;
            if (!load_qm(p + ".attention.v_proj", lw.v_proj)) return false;
            if (!load_qm(p + ".attention.f_proj", lw.f_proj)) return false;
            if (!load_qm(p + ".attention.g_proj", lw.g_proj)) return false;
            if (!load_qm(p + ".attention.b_proj", lw.b_proj)) return false;
            if (!load_qm(p + ".attention.o_proj", lw.o_proj)) return false;
            lw.q_conv1d = load_buf(p + ".attention.q_conv1d.weight");
            lw.k_conv1d = load_buf(p + ".attention.k_conv1d.weight");
            lw.v_conv1d = load_buf(p + ".attention.v_conv1d.weight");
            lw.A_log    = load_buf(p + ".attention.A_log");
            lw.dt_bias  = load_buf(p + ".attention.dt_bias");
            lw.o_norm   = load_buf(p + ".attention.o_norm.weight");
            if (!lw.q_conv1d || !lw.k_conv1d || !lw.v_conv1d || !lw.A_log || !lw.dt_bias || !lw.o_norm) return false;
        } else {
            if (!load_qm(p + ".attention.q_a_proj", lw.q_a_proj)) return false;
            if (!load_qm(p + ".attention.q_b_proj", lw.q_b_proj)) return false;
            if (!load_qm(p + ".attention.kv_a_proj_with_mqa", lw.kv_a_proj)) return false;
            if (!load_qm(p + ".attention.g_proj", lw.mla_g_proj)) return false;
            if (!load_qm(p + ".attention.dense", lw.mla_dense)) return false;
            lw.q_a_ln  = load_buf(p + ".attention.q_a_layernorm.weight");
            lw.kv_a_ln = load_buf(p + ".attention.kv_a_layernorm.weight");
            lw.kv_b_bf16 = load_buf(p + ".attention.kv_b_proj.weight");
            if (!lw.q_a_ln || !lw.kv_a_ln || !lw.kv_b_bf16) return false;
        }

        if (!lw.is_moe) {
            if (!load_qm(p + ".mlp.gate_proj", lw.mlp_gate)) return false;
            if (!load_qm(p + ".mlp.up_proj", lw.mlp_up)) return false;
            if (!load_qm(p + ".mlp.down_proj", lw.mlp_down)) return false;
        } else {
            if (!load_qm(p + ".mlp.gate", lw.router)) return false;
            lw.router_bias = load_buf(p + ".mlp.gate.expert_bias");
            if (!lw.router_bias) return false;
            if (!load_qm(p + ".mlp.shared_experts.gate_proj", lw.shared_gate)) return false;
            if (!load_qm(p + ".mlp.shared_experts.up_proj", lw.shared_up)) return false;
            if (!load_qm(p + ".mlp.shared_experts.down_proj", lw.shared_down)) return false;

            lw.experts_paged = use_pager;
            if (affine_experts_) {
                const uint32_t E = cfg_.num_experts, I = cfg_.moe_intermediate_size, K = cfg_.hidden_size;
                std::vector<std::string> keys;
                auto* paged = use_pager ? &keys : nullptr;
                const std::string base = p + ".mlp.switch_mlp.";
                if (!ctx_.load_affine_expert(repo_, base + "gate_proj", lw.exp_gate, E, I, K, err, paged, &resident_bytes_) ||
                    !ctx_.load_affine_expert(repo_, base + "up_proj", lw.exp_up, E, I, K, err, paged, &resident_bytes_) ||
                    !ctx_.load_affine_expert(repo_, base + "down_proj", lw.exp_down, E, K, I, err, paged, &resident_bytes_)) return false;
                if (use_pager && !pager_->register_layer(repo_, L, keys, err)) return false;
                continue;
            }
            if (!load_qm(p + ".mlp.switch_mlp.gate_proj", lw.exp_gate, use_pager)) return false;
            if (!load_qm(p + ".mlp.switch_mlp.up_proj", lw.exp_up, use_pager)) return false;
            if (!load_qm(p + ".mlp.switch_mlp.down_proj", lw.exp_down, use_pager)) return false;
            if (use_pager) {
                std::string dn_key = (lw.exp_down.kind == QuantMatrix::JANGH3)
                    ? (p + ".mlp.switch_mlp.down_proj.tq2_packed")
                    : (p + ".mlp.switch_mlp.down_proj.jt_packed");
                if (!pager_->register_layer(repo_, L,
                        {p + ".mlp.switch_mlp.gate_proj.jt_packed",
                         p + ".mlp.switch_mlp.up_proj.jt_packed",
                         dn_key}, err)) return false;
            }
        }
    }

    double dt = (now_ms_l33() - t0) / 1000.0;
    fprintf(stderr, "[LING33] Loaded in %.2fs | GPU=%s | NAX=%d | resident=%.2f GiB | layers=%u (63 KDA + 9 MLA, 68 MoE)\n",
            dt, ctx_.caps().device_name, ctx_.use_nax_bf16() ? 1 : 0,
            resident_bytes_ / (1024.0 * 1024.0 * 1024.0), cfg_.num_hidden_layers);
    return true;
}

bool Ling33Model::init_state(Ling33State& st, uint32_t max_seq) {
    uint32_t ms = max_seq ? max_seq : opts_.max_seq;
    st.position = 0;
    st.token_history.clear();
    st.layers.clear();
    st.layers.resize(cfg_.num_hidden_layers);
    uint32_t proj = cfg_.num_attention_heads * cfg_.head_dim;
    for (uint32_t L = 0; L < cfg_.num_hidden_layers; ++L) {
        auto& ls = st.layers[L];
        ls.is_mla = (L < cfg_.is_mla_layer.size()) ? cfg_.is_mla_layer[L] : (((L + 1u) % 8u) == 0u);
        ls.max_seq = ms;
        ls.seq_len = 0;
        ls.quant_q8 = opts_.kv_quant_q8;
        if (!ls.is_mla) {
            ls.conv_q = ctx_.alloc_shared((size_t)3 * proj * sizeof(float));
            ls.conv_k = ctx_.alloc_shared((size_t)3 * proj * sizeof(float));
            ls.conv_v = ctx_.alloc_shared((size_t)3 * proj * sizeof(float));
            ls.S      = ctx_.alloc_shared((size_t)cfg_.num_attention_heads * cfg_.head_dim * cfg_.head_dim * sizeof(float));
            if (!ls.conv_q || !ls.conv_k || !ls.conv_v || !ls.S) { st.layers.clear(); return false; }
            memset([ls.conv_q contents], 0, [ls.conv_q length]);
            memset([ls.conv_k contents], 0, [ls.conv_k length]);
            memset([ls.conv_v contents], 0, [ls.conv_v length]);
            memset([ls.S contents], 0, [ls.S length]);
        } else {
            size_t ckv_bytes = (size_t)ms * cfg_.kv_lora_rank * (ls.quant_q8 ? 1 : 2);
            ls.ckv = ctx_.alloc_shared(ckv_bytes);
            if (!ls.ckv) { st.layers.clear(); return false; }
            if (ls.quant_q8) {
                ls.ckv_sc = ctx_.alloc_shared((size_t)ms * sizeof(float));
                if (!ls.ckv_sc) { st.layers.clear(); return false; }
            }
            ls.kpe = ctx_.alloc_shared((size_t)ms * cfg_.qk_rope_head_dim * 2);
            if (!ls.kpe) { st.layers.clear(); return false; }
        }
    }
    return true;
}

bool Ling33Model::ensure_scratch(uint32_t T) {
    if (T <= scratch_T_) return true;
    uint32_t M = std::max(T, 32u);
    scratch_T_ = M;
    uint32_t D = cfg_.hidden_size;
    uint32_t proj = cfg_.num_attention_heads * cfg_.head_dim;
    uint32_t K_top = cfg_.num_experts_per_tok;
    uint32_t I_moe = cfg_.moe_intermediate_size;

    buf_toks_    = ctx_.alloc_shared((size_t)M * 4);
    buf_x_       = ctx_.alloc_shared((size_t)M * D * 4);
    buf_norm_    = ctx_.alloc_shared((size_t)M * D * 4);
    buf_q_       = ctx_.alloc_shared((size_t)M * cfg_.num_attention_heads * (cfg_.qk_nope_head_dim + cfg_.qk_rope_head_dim) * 4);
    buf_k_       = ctx_.alloc_shared((size_t)M * proj * 4);
    buf_v_       = ctx_.alloc_shared((size_t)M * proj * 4);
    buf_f_       = ctx_.alloc_shared((size_t)M * proj * 4);
    buf_g_       = ctx_.alloc_shared((size_t)M * proj * 4);
    buf_b_       = ctx_.alloc_shared((size_t)M * cfg_.num_attention_heads * 4);
    buf_qc_      = ctx_.alloc_shared((size_t)M * proj * 4);
    buf_kc_      = ctx_.alloc_shared((size_t)M * proj * 4);
    buf_vc_      = ctx_.alloc_shared((size_t)M * proj * 4);
    buf_kda_y_   = ctx_.alloc_shared((size_t)M * proj * 4);
    buf_kda_o_   = ctx_.alloc_shared((size_t)M * proj * 4);
    buf_tmp_     = ctx_.alloc_shared((size_t)M * D * 4);

    buf_q_a_     = ctx_.alloc_shared((size_t)M * cfg_.q_lora_rank * 4);
    buf_kv_a_    = ctx_.alloc_shared((size_t)M * (cfg_.kv_lora_rank + cfg_.qk_rope_head_dim) * 4);
    buf_c_kv_    = ctx_.alloc_shared((size_t)M * cfg_.kv_lora_rank * 4);
    buf_k_pe_    = ctx_.alloc_shared((size_t)M * cfg_.qk_rope_head_dim * 4);
    buf_q_abs_   = ctx_.alloc_shared((size_t)M * cfg_.num_attention_heads * cfg_.kv_lora_rank * 4);
    buf_attn_lat_= ctx_.alloc_shared((size_t)M * cfg_.num_attention_heads * cfg_.kv_lora_rank * 4);
    buf_mla_out_ = ctx_.alloc_shared((size_t)M * proj * 4);

    buf_mlp_g_   = ctx_.alloc_shared((size_t)M * cfg_.intermediate_size * 4);
    buf_mlp_u_   = ctx_.alloc_shared((size_t)M * cfg_.intermediate_size * 4);
    buf_r_logits_= ctx_.alloc_shared((size_t)M * cfg_.num_experts * 4);
    buf_r_ids_   = ctx_.alloc_shared((size_t)M * K_top * 4);
    buf_r_wts_   = ctx_.alloc_shared((size_t)M * K_top * 4);
    buf_xr_g_    = ctx_.alloc_shared((size_t)M * K_top * D * 4);
    buf_xr_u_    = ctx_.alloc_shared((size_t)M * K_top * D * 4);
    buf_xr_d_    = ctx_.alloc_shared((size_t)M * K_top * I_moe * 4);
    buf_moe_h_   = ctx_.alloc_shared((size_t)M * K_top * I_moe * 4);
    buf_moe_g_   = ctx_.alloc_shared((size_t)M * K_top * I_moe * 4);
    buf_moe_u_   = ctx_.alloc_shared((size_t)M * K_top * I_moe * 4);
    buf_moe_d_   = ctx_.alloc_shared((size_t)M * K_top * D * 4);
    buf_moe_y_   = ctx_.alloc_shared((size_t)M * D * 4);

    buf_arg_id_  = ctx_.alloc_shared(4);
    buf_arg_val_ = ctx_.alloc_shared(4);
    buf_h55_     = ctx_.alloc_shared((size_t)M * D * 4);
    buf_h63_     = ctx_.alloc_shared((size_t)M * D * 4);
    buf_h71_     = ctx_.alloc_shared((size_t)M * D * 4);
    return true;
}

bool Ling33Model::forward_tokens(const uint32_t* token_ids, uint32_t T,
                                 Ling33State& state,
                                 std::vector<float>* out_last_logits,
                                 uint32_t* out_argmax,
                                 Ling33StepStats* stats,
                                 std::string& err,
                                 bool save_kda_snaps,
                                 const float* override_embeds_f32,
                                 bool return_all_logits,
                                 std::vector<float>* out_all_logits) try {
    MetalContext::ForwardChecks checked(ctx_);
    if (T == 0) { err = "T == 0"; return false; }

    const uint32_t kChunkMax = jang_prefill_size();
    if (!kChunkMax) { err = "invalid BE_JANG_CHUNK"; return false; }
    if (T > kChunkMax) {
        double tw0 = now_ms_l33();
        if (out_all_logits) out_all_logits->clear();
        Ling33StepStats tot{};
        for (uint32_t off = 0; off < T; off += kChunkMax) {
            uint32_t chunk = std::min(kChunkMax, T - off);
            bool is_last = (off + chunk >= T);
            const float* ov = override_embeds_f32 ? (override_embeds_f32 + (size_t)off * cfg_.hidden_size) : nullptr;
            std::vector<float> sub_all;
            Ling33StepStats sub_st{};
            if (!forward_tokens(token_ids + off, chunk, state,
                                is_last ? out_last_logits : nullptr,
                                is_last ? out_argmax : nullptr,
                                &sub_st, err, save_kda_snaps, ov,
                                return_all_logits, return_all_logits ? &sub_all : nullptr)) {
                return false;
            }
            if (return_all_logits && out_all_logits) {
                out_all_logits->insert(out_all_logits->end(), sub_all.begin(), sub_all.end());
            }
            tot.gpu_ms += sub_st.gpu_ms;
            tot.pager_stall_ms += sub_st.pager_stall_ms;
            tot.pager_ssd_bytes += sub_st.pager_ssd_bytes;
            tot.m3_dispatches += sub_st.m3_dispatches;
            tot.m4_nax_dispatches += sub_st.m4_nax_dispatches;
        }
        if (stats) {
            tot.wall_ms = now_ms_l33() - tw0;
            *stats = tot;
        }
        return true;
    }

    if (!ensure_scratch(T)) { err = "scratch alloc failed"; return false; }

    uint32_t logits_T = return_all_logits ? T : 1u;
    if (logits_T > logits_cap_T_) {
        buf_logits_ = ctx_.alloc_shared((size_t)logits_T * cfg_.vocab_size * 4);
        logits_cap_T_ = logits_T;
    }

    double t_wall0 = now_ms_l33();
    uint64_t m3_0 = ctx_.counters.metal3_dispatches.load(std::memory_order_relaxed);
    uint64_t m4_0 = ctx_.counters.m4_nax_bf16_dispatches.load(std::memory_order_relaxed) +
                    ctx_.counters.m4_nax_int8_dispatches.load(std::memory_order_relaxed);
    uint32_t start_pos = state.position;
    uint32_t D = cfg_.hidden_size;
    uint32_t H = cfg_.num_attention_heads;
    uint32_t HD = cfg_.head_dim;
    uint32_t proj = H * HD;
    float kda_scale = 1.0f / sqrtf((float)HD);
    float mla_scale = 1.0f / sqrtf((float)(cfg_.qk_nope_head_dim + cfg_.qk_rope_head_dim));
    bool do_prof = (getenv("BE_PROFILE") != nullptr);
    double prof_kda_proj = 0, prof_kda_rec = 0, prof_mla = 0, prof_mlp = 0, prof_router = 0, prof_moe = 0, prof_shared = 0, prof_head = 0;

    bool sparse_override = false;
    if (override_embeds_f32) {
        for (uint32_t t = 0; t < T; ++t) {
            if (std::isnan(override_embeds_f32[(size_t)t * D])) { sparse_override = true; break; }
        }
        if (sparse_override) {
            memcpy([buf_toks_ contents], token_ids, (size_t)T * sizeof(uint32_t));
        } else {
            memcpy([buf_x_ contents], override_embeds_f32, (size_t)T * D * sizeof(float));
        }
    } else {
        memcpy([buf_toks_ contents], token_ids, (size_t)T * sizeof(uint32_t));
    }

    double gpu_ms_acc = 0.0;
    double pager_stall_ms = 0.0;
    uint64_t pager_ssd_0 = pager_ ? pager_->snapshot_stats().ssd_bytes_read : 0;

    @autoreleasepool {
        static const bool serial_enc = (std::getenv("BE_SERIAL_ENC") && std::getenv("BE_SERIAL_ENC")[0] == '1');
        auto new_enc = [&](id<MTLCommandBuffer> cbuf) -> id<MTLComputeCommandEncoder> {
            return serial_enc ? [cbuf computeCommandEncoder]
                              : [cbuf computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        };
        auto bar = [&](id<MTLComputeCommandEncoder> e) {
            if (!serial_enc) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        };

        id<MTLCommandBuffer> cb = [ctx_.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = new_enc(cb);

        auto mark = [&](double& bucket) {
            if (!do_prof) return;
            [enc endEncoding];
            double g = 0.0;
            ctx_.commit_and_wait(cb, &g);
            gpu_ms_acc += g;
            bucket += g;
            cb = [ctx_.queue() commandBuffer];
            enc = new_enc(cb);
        };

        if (!override_embeds_f32) {
            ops_.embed(enc, embed_tokens_, buf_toks_, 0, buf_x_, 0, T);
            bar(enc);
        } else if (sparse_override) {
            ops_.embed(enc, embed_tokens_, buf_toks_, 0, buf_x_, 0, T);
            [enc endEncoding];
            double ge = 0.0;
            ctx_.commit_and_wait(cb, &ge);
            gpu_ms_acc += ge;
            float* xb = (float*)[buf_x_ contents];
            for (uint32_t t = 0; t < T; ++t) {
                const float* row = override_embeds_f32 + (size_t)t * D;
                if (!std::isnan(row[0])) memcpy(xb + (size_t)t * D, row, (size_t)D * sizeof(float));
            }
            cb = [ctx_.queue() commandBuffer];
            enc = new_enc(cb);
        }

        for (uint32_t L = 0; L < cfg_.num_hidden_layers; ++L) {
            const Ling33LayerWeights& lw = layers_[L];
            Ling33LayerState& ls = state.layers[L];

            // 1. Input RMSNorm
            ops_.rmsnorm(enc, buf_x_, 0, lw.input_ln, 0, false, buf_norm_, 0, T, D, cfg_.rms_norm_eps);
            bar(enc);

            // 2. Attention: KDA (63 layers) or Gated Absorbed MLA (9 layers)
            if (!lw.is_mla) {
                const QuantMatrix* kda_mats[6] = {&lw.q_proj, &lw.k_proj, &lw.v_proj, &lw.f_proj, &lw.g_proj, &lw.b_proj};
                id<MTLBuffer>      kda_outs[6] = {buf_q_, buf_k_, buf_v_, buf_f_, buf_g_, buf_b_};
                ops_.linear_multi(enc, buf_norm_, T, kda_mats, kda_outs, 6u);
                bar(enc);
                mark(prof_kda_proj);

                if (save_kda_snaps) {
                    size_t c_need = (size_t)T * 3ULL * proj * sizeof(float);
                    size_t s_need = (size_t)T * H * HD * HD * sizeof(float);
                    if (!ls.snap_conv_q || [ls.snap_conv_q length] < c_need) {
                        ls.snap_conv_q = ctx_.alloc_shared(c_need);
                        ls.snap_conv_k = ctx_.alloc_shared(c_need);
                        ls.snap_conv_v = ctx_.alloc_shared(c_need);
                        ls.snap_S      = ctx_.alloc_shared(s_need);
                    }
                    ls.snap_len = T;
                }
                if (!save_kda_snaps) {
                    ops_.kda_short_conv_silu_qkv(enc, buf_q_, buf_k_, buf_v_,
                                                 lw.q_conv1d, lw.k_conv1d, lw.v_conv1d,
                                                 ls.conv_q, ls.conv_k, ls.conv_v,
                                                 buf_qc_, buf_kc_, buf_vc_, T, proj);
                } else {
                    ops_.kda_short_conv_silu(enc, buf_q_, lw.q_conv1d, ls.conv_q, buf_qc_,
                                             ls.snap_conv_q, T, proj, true);
                    ops_.kda_short_conv_silu(enc, buf_k_, lw.k_conv1d, ls.conv_k, buf_kc_,
                                             ls.snap_conv_k, T, proj, true);
                    ops_.kda_short_conv_silu(enc, buf_v_, lw.v_conv1d, ls.conv_v, buf_vc_,
                                             ls.snap_conv_v, T, proj, true);
                }
                bar(enc);
                ops_.kda_recurrent(enc, buf_qc_, buf_kc_, buf_vc_, buf_f_, buf_b_,
                                   lw.A_log, lw.dt_bias, ls.S, buf_kda_y_,
                                   save_kda_snaps ? ls.snap_S : nil,
                                   T, H, HD, save_kda_snaps, kda_scale);
                bar(enc);
                ops_.kda_o_norm_gate(enc, buf_kda_y_, buf_g_, lw.o_norm, buf_kda_o_, T, H, HD, cfg_.rms_norm_eps);
                bar(enc);
                mark(prof_kda_rec);

                ops_.linear(enc, lw.o_proj, buf_kda_o_, 0, buf_x_, 0, T, true);
                bar(enc);
                mark(prof_kda_proj);
            } else {
                uint32_t q_stride = cfg_.qk_nope_head_dim + cfg_.qk_rope_head_dim; // 192
                // Concurrent: q_a_proj + kv_a_proj + mla_g_proj (all read buf_norm_!)
                ops_.linear(enc, lw.q_a_proj, buf_norm_, 0, buf_q_a_, 0, T, false);
                ops_.linear(enc, lw.kv_a_proj, buf_norm_, 0, buf_kv_a_, 0, T, false);
                ops_.linear(enc, lw.mla_g_proj, buf_norm_, 0, buf_b_, 0, T, false);
                bar(enc);
                // Concurrent: rmsnorm(q_a) + split_2d(kv_a)
                ops_.rmsnorm(enc, buf_q_a_, 0, lw.q_a_ln, 0, false, buf_q_a_, 0, T, cfg_.q_lora_rank, cfg_.rms_norm_eps);
                ops_.split_2d(enc, buf_kv_a_, buf_c_kv_, buf_k_pe_, T,
                              cfg_.kv_lora_rank, cfg_.qk_rope_head_dim);
                bar(enc);
                // Concurrent: q_b_proj + rmsnorm(c_kv) + rope(k_pe)
                ops_.linear(enc, lw.q_b_proj, buf_q_a_, 0, buf_q_, 0, T, false);
                ops_.rmsnorm(enc, buf_c_kv_, 0, lw.kv_a_ln, 0, false, buf_c_kv_, 0, T, cfg_.kv_lora_rank, cfg_.rms_norm_eps);
                ops_.rope_interleaved(enc, buf_k_pe_, 0, T, 1, cfg_.qk_rope_head_dim, 0,
                                      cfg_.qk_rope_head_dim, start_pos, cfg_.rope_theta);
                bar(enc);

                if (start_pos + T > ls.max_seq) { err = "MLA KV cache overflow"; return false; }
                // Concurrent: rope(q) + kv_cache_append
                ops_.rope_interleaved(enc, buf_q_, 0, T, H, q_stride, cfg_.qk_nope_head_dim,
                                      cfg_.qk_rope_head_dim, start_pos, cfg_.rope_theta);
                ops_.kv_cache_append(enc, buf_c_kv_, buf_k_pe_,
                                     ls.quant_q8 ? nil : ls.ckv,
                                     ls.quant_q8 ? ls.ckv : nil,
                                     ls.quant_q8 ? ls.ckv_sc : nil,
                                     ls.kpe,
                                     T, cfg_.kv_lora_rank, cfg_.qk_rope_head_dim,
                                     start_pos, ls.max_seq, false, ls.quant_q8);
                ls.seq_len = start_pos + T;
                if (save_kda_snaps) ls.snap_len = T;
                bar(enc);

                if (!ops_.mla_prefill_nonabs(enc, buf_q_, lw.kv_b_bf16,
                                             ls.quant_q8 ? nil : ls.ckv,
                                             ls.quant_q8 ? ls.ckv : nil,
                                             ls.quant_q8 ? ls.ckv_sc : nil,
                                             ls.kpe, zero_sinks_, buf_mla_out_,
                                             T, H, cfg_.qk_nope_head_dim, cfg_.qk_rope_head_dim,
                                             cfg_.v_head_dim, cfg_.kv_lora_rank, q_stride,
                                             start_pos, ls.seq_len, ls.max_seq, 0u,
                                             ls.quant_q8, false, mla_scale)) {
                    ops_.mla_absorb_q(enc, buf_q_, lw.kv_b_bf16, buf_q_abs_,
                                      T, H, cfg_.qk_nope_head_dim, cfg_.v_head_dim, cfg_.kv_lora_rank, q_stride);
                    bar(enc);
                    ops_.mla_flash_attn(enc, buf_q_abs_, buf_q_,
                                        ls.quant_q8 ? nil : ls.ckv,
                                        ls.quant_q8 ? ls.ckv : nil,
                                        ls.quant_q8 ? ls.ckv_sc : nil,
                                        ls.kpe, zero_sinks_, nil, buf_attn_lat_,
                                        T, H, cfg_.kv_lora_rank, cfg_.qk_rope_head_dim,
                                        q_stride, cfg_.qk_nope_head_dim, start_pos,
                                        ls.seq_len, ls.max_seq, 0u,
                                        ls.quant_q8, false, false, 0u, mla_scale);
                    bar(enc);
                    ops_.mla_unembed_out(enc, buf_attn_lat_, lw.kv_b_bf16, buf_mla_out_,
                                         T, H, cfg_.qk_nope_head_dim, cfg_.v_head_dim, cfg_.kv_lora_rank, q_stride);
                }
                bar(enc);

                ops_.head_sigmoid_gate_mul(enc, buf_mla_out_, buf_b_, buf_mla_out_, T, H, cfg_.v_head_dim);
                bar(enc);
                ops_.linear(enc, lw.mla_dense, buf_mla_out_, 0, buf_x_, 0, T, true);
                bar(enc);
                mark(prof_mla);
            }

            // 3. Post-Attention RMSNorm
            ops_.rmsnorm(enc, buf_x_, 0, lw.post_attn_ln, 0, false, buf_norm_, 0, T, D, cfg_.rms_norm_eps);
            bar(enc);

            // 4. MLP (Dense L0..L3 or 512-expert JANGHT MoE L4..L71) — concurrent shared + routed!
            if (!lw.is_moe) {
                ops_.linear(enc, lw.mlp_gate, buf_norm_, 0, buf_mlp_g_, 0, T, false);
                ops_.linear(enc, lw.mlp_up,   buf_norm_, 0, buf_mlp_u_, 0, T, false);
                bar(enc);
                ops_.swiglu(enc, buf_mlp_g_, buf_mlp_u_, buf_mlp_g_, T * cfg_.intermediate_size, 0u, 0.0f);
                bar(enc);
                ops_.linear(enc, lw.mlp_down, buf_mlp_g_, 0, buf_x_, 0, T, true);
                bar(enc);
                mark(prof_mlp);
            } else {
                // Concurrent: router + shared_gate + shared_up (all read buf_norm_!)
                ops_.linear(enc, lw.router, buf_norm_, 0, buf_r_logits_, 0, T, false);
                const QuantMatrix* sh_mats[2] = {&lw.shared_gate, &lw.shared_up};
                id<MTLBuffer>      sh_outs[2] = {buf_mlp_g_, buf_mlp_u_};
                ops_.linear_multi(enc, buf_norm_, T, sh_mats, sh_outs, 2u);
                bar(enc);

                // Concurrent: router_topk + shared swiglu
                ops_.router_topk(enc, buf_r_logits_, lw.router_bias, buf_r_ids_, buf_r_wts_,
                                 T, cfg_.num_experts, cfg_.num_experts_per_tok,
                                 cfg_.n_group, cfg_.topk_group,
                                 cfg_.norm_topk_prob, cfg_.routed_scaling_factor);
                ops_.swiglu(enc, buf_mlp_g_, buf_mlp_u_, buf_mlp_g_, T * cfg_.moe_shared_intermediate_size,
                            (lw.share_swiglu_lim > 0.0f) ? 2u : 0u, lw.share_swiglu_lim);
                bar(enc);
                mark(prof_router);

                // Concurrent: shared_down (accum into buf_x_) runs IN PARALLEL with jangt_moe (writes buf_moe_y_)!
                ops_.linear(enc, lw.shared_down, buf_mlp_g_, 0, buf_x_, 0, T, true);
                if (!lw.experts_paged) {
                    ops_.jangt_moe(enc, lw.exp_gate, lw.exp_up, lw.exp_down,
                                   buf_norm_, buf_r_ids_, buf_r_wts_,
                                   buf_xr_g_, buf_xr_u_, buf_xr_d_,
                                   buf_moe_h_, buf_moe_g_, buf_moe_u_, buf_moe_d_,
                                   buf_moe_y_,
                                   T, cfg_.num_experts_per_tok, lw.expert_swiglu_lim, opts_.use_fused_moe);
                    bar(enc);
                    ops_.add_inplace(enc, buf_x_, buf_moe_y_, T * D);
                    bar(enc);
                    mark(prof_moe);
                } else {
                    bar(enc);
                    [enc endEncoding];
                    double g0 = 0.0;
                    ctx_.commit_and_wait(cb, &g0);
                    gpu_ms_acc += g0;

                    uint32_t M = T * cfg_.num_experts_per_tok;
                    const uint32_t* rids = (const uint32_t*)[buf_r_ids_ contents];
                    pager_token_gen_++;
                    double ps0 = now_ms_l33();
                    std::vector<id<MTLBuffer>> gathered_w;
                    std::vector<uint32_t> remapped_ids;
                    if (!pager_->gather_layer_experts(L, rids, M, gathered_w, remapped_ids, err)) return false;
                    pager_stall_ms += (now_ms_l33() - ps0);
                    if (opts_.expert_prefetch_mode >= EXP_PREFETCH_L1) {
                        pager_->observe_and_predict_next(L, rids, M, cfg_.num_hidden_layers,
                                                         pager_token_gen_, cfg_.num_experts_per_tok);
                    }

                    // Build unique ordered expert list matching remapped_ids to slice scales/cs/ocol/wout
                    uint32_t Eu = 0;
                    for (uint32_t v : remapped_ids) Eu = std::max(Eu, v + 1u);
                    std::vector<uint32_t> local_to_orig(Eu, 0);
                    for (uint32_t m = 0; m < M; ++m) local_to_orig[remapped_ids[m]] = rids[m];

                    auto make_staged = [&](const QuantMatrix& orig, id<MTLBuffer> wbuf) -> QuantMatrix {
                        QuantMatrix st = orig;
                        st.E = Eu;
                        st.weight = wbuf;
                        size_t s_per_e = (size_t)orig.N * 4ULL;
                        st.scales = ctx_.alloc_shared((size_t)Eu * s_per_e);
                        if (orig.jt_cs) st.jt_cs = ctx_.alloc_shared((size_t)Eu * orig.K * 4ULL);
                        if (orig.jt_ocol && orig.jt_n_out > 0) {
                            st.jt_ocol = ctx_.alloc_shared((size_t)Eu * orig.jt_n_out * 4ULL);
                            st.jt_wout = ctx_.alloc_shared((size_t)Eu * orig.N * orig.jt_n_out * 2ULL);
                        }
                        for (uint32_t i = 0; i < Eu; ++i) {
                            uint32_t eid = local_to_orig[i];
                            memcpy((uint8_t*)[st.scales contents] + i * s_per_e,
                                   (const uint8_t*)[orig.scales contents] + (size_t)eid * s_per_e, s_per_e);
                            if (orig.jt_cs) {
                                memcpy((uint8_t*)[st.jt_cs contents] + i * orig.K * 4ULL,
                                       (const uint8_t*)[orig.jt_cs contents] + (size_t)eid * orig.K * 4ULL, orig.K * 4ULL);
                            }
                            if (orig.jt_ocol && orig.jt_n_out > 0) {
                                memcpy((uint8_t*)[st.jt_ocol contents] + i * orig.jt_n_out * 4ULL,
                                       (const uint8_t*)[orig.jt_ocol contents] + (size_t)eid * orig.jt_n_out * 4ULL, orig.jt_n_out * 4ULL);
                                memcpy((uint8_t*)[st.jt_wout contents] + i * orig.N * orig.jt_n_out * 2ULL,
                                       (const uint8_t*)[orig.jt_wout contents] + (size_t)eid * orig.N * orig.jt_n_out * 2ULL, orig.N * orig.jt_n_out * 2ULL);
                            }
                        }
                        return st;
                    };

                    QuantMatrix sg = affine_experts_ ? lw.exp_gate.staged_affine(gathered_w, 0, Eu) : make_staged(lw.exp_gate, gathered_w[0]);
                    QuantMatrix su = affine_experts_ ? lw.exp_up.staged_affine(gathered_w, 3, Eu) : make_staged(lw.exp_up, gathered_w[1]);
                    QuantMatrix sd = affine_experts_ ? lw.exp_down.staged_affine(gathered_w, 6, Eu) : make_staged(lw.exp_down, gathered_w[2]);
                    id<MTLBuffer> local_ids = ctx_.alloc_shared(M * 4, remapped_ids.data());

                    cb = [ctx_.queue() commandBuffer];
                    enc = [cb computeCommandEncoder];
                    ops_.jangt_moe(enc, sg, su, sd,
                                   buf_norm_, local_ids, buf_r_wts_,
                                   buf_xr_g_, buf_xr_u_, buf_xr_d_,
                                   buf_moe_h_, buf_moe_g_, buf_moe_u_, buf_moe_d_,
                                   buf_moe_y_,
                                   T, cfg_.num_experts_per_tok, lw.expert_swiglu_lim, opts_.use_fused_moe);
                    ops_.add_inplace(enc, buf_x_, buf_moe_y_, T * D);
                    [enc endEncoding];
                    double g1 = 0.0;
                    ctx_.commit_and_wait(cb, &g1);
                    gpu_ms_acc += g1;

                    cb = [ctx_.queue() commandBuffer];
                    enc = new_enc(cb);
                }
            }
            if (dspark_ && dspark_->is_loaded() && (L == 55 || L == 63 || L == 71)) {
                [enc endEncoding];
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                id<MTLBuffer> dst_h = (L == 55) ? buf_h55_ : (L == 63 ? buf_h63_ : buf_h71_);
                [blit copyFromBuffer:buf_x_ sourceOffset:0 toBuffer:dst_h destinationOffset:0
                                size:(NSUInteger)((size_t)T * D * sizeof(float))];
                [blit endEncoding];
                enc = new_enc(cb);
                last_captured_T_ = T;
            }
            if (getenv("BE_DUMP_LAYERS") && L < 10) {
                [enc endEncoding];
                double gd = 0; ctx_.commit_and_wait(cb, &gd);
                const float* xp = (const float*)[buf_x_ contents] + (size_t)(T - 1) * D;
                double sq = 0; for (uint32_t d = 0; d < D; ++d) sq += (double)xp[d] * xp[d];
                fprintf(stderr, "L%2u (mla=%d): norm=%.4f first4=[%.4f, %.4f, %.4f, %.4f]\n",
                        L, lw.is_mla ? 1 : 0, sqrt(sq), xp[0], xp[1], xp[2], xp[3]);
                cb = [ctx_.queue() commandBuffer];
                enc = new_enc(cb);
            }
        }
        if (return_all_logits) {
            ops_.rmsnorm(enc, buf_x_, 0, final_norm_, 0, false, buf_norm_, 0, T, D, cfg_.rms_norm_eps);
            bar(enc);
            ops_.linear(enc, lm_head_, buf_norm_, 0, buf_logits_, 0, T, false);
            bar(enc);
            ops_.argmax(enc, buf_logits_, (uint64_t)(T - 1u) * cfg_.vocab_size * 4ULL,
                        buf_arg_id_, buf_arg_val_, cfg_.vocab_size);
        } else {
            uint64_t last_off = (uint64_t)(T - 1u) * D * 4ULL;
            ops_.rmsnorm(enc, buf_x_, last_off, final_norm_, 0, false, buf_norm_, 0, 1, D, cfg_.rms_norm_eps);
            bar(enc);
            ops_.linear(enc, lm_head_, buf_norm_, 0, buf_logits_, 0, 1, false);
            bar(enc);
            ops_.argmax(enc, buf_logits_, 0, buf_arg_id_, buf_arg_val_, cfg_.vocab_size);
        }

        [enc endEncoding];
        double g_end = 0.0;
        ctx_.commit_and_wait(cb, &g_end);
        gpu_ms_acc += g_end;
        if (do_prof) {
            prof_head += g_end;
            fprintf(stderr, "[L33 PROF T=%u] gpu_tot=%.2fms | kda_proj=%.2f kda_rec=%.2f mla=%.2f mlp=%.2f router=%.2f shared=%.2f moe=%.2f head=%.2f\n",
                    T, gpu_ms_acc, prof_kda_proj, prof_kda_rec, prof_mla, prof_mlp, prof_router, prof_shared, prof_moe, prof_head);
        }
    }

    if (pager_) pager_->end_token_accounting(pager_stall_ms);

    state.position = start_pos + T;
    if (token_ids) {
        state.token_history.insert(state.token_history.end(), token_ids, token_ids + T);
    }

    if (out_argmax) {
        *out_argmax = ((const uint32_t*)[buf_arg_id_ contents])[0];
    }
    if (out_last_logits) {
        out_last_logits->resize(cfg_.vocab_size);
        size_t off_f = return_all_logits ? (size_t)(T - 1u) * cfg_.vocab_size : 0;
        memcpy(out_last_logits->data(), (const float*)[buf_logits_ contents] + off_f, cfg_.vocab_size * 4);
    }
    if (return_all_logits && out_all_logits) {
        out_all_logits->resize((size_t)T * cfg_.vocab_size);
        memcpy(out_all_logits->data(), [buf_logits_ contents], (size_t)T * cfg_.vocab_size * 4);
    }

    if (stats) {
        stats->wall_ms = now_ms_l33() - t_wall0;
        stats->gpu_ms = gpu_ms_acc;
        stats->pager_stall_ms = pager_stall_ms;
        stats->pager_ssd_bytes = pager_ ? (pager_->snapshot_stats().ssd_bytes_read - pager_ssd_0) : 0;
        stats->m3_dispatches = ctx_.counters.metal3_dispatches.load(std::memory_order_relaxed) - m3_0;
        stats->m4_nax_dispatches = (ctx_.counters.m4_nax_bf16_dispatches.load(std::memory_order_relaxed) +
                                    ctx_.counters.m4_nax_int8_dispatches.load(std::memory_order_relaxed)) - m4_0;
    }
    return true;
} catch (const MetalContext::ForwardError& ex) {
    err = ex.what();
    return false;
}

bool Ling33Model::load_vision(std::string& err) {
    if (vision_ && vision_->is_loaded()) return true;
    vision_ = std::make_unique<Ling33VisionTower>(ctx_, ops_);
    if (!vision_->load(repo_, model_dir_, err)) {
        vision_.reset();
        return false;
    }
    return true;
}

bool Ling33Model::load_dspark(std::string& err) {
    if (dspark_ && dspark_->is_loaded()) return true;
    if (getenv("BE_SPEC_DBG")) { fprintf(stderr, "[L33-SPEC] load_dspark start\n"); fflush(stderr); }
    dspark_ = std::make_unique<Ling33DSparkDrafter>(ctx_, ops_);
    if (!dspark_->load(model_dir_ + "/dspark", embed_tokens_, lm_head_, err)) {
        dspark_.reset();
        return false;
    }
    if (getenv("BE_SPEC_DBG")) { fprintf(stderr, "[L33-SPEC] load_dspark done!\n"); fflush(stderr); }
    return true;
}

bool Ling33Model::dspark_seed_last(uint32_t count, std::string& err) {
    if (!dspark_ || !dspark_->is_loaded() || count == 0) return true;
    if (count > last_captured_T_) count = last_captured_T_;
    if (getenv("BE_SPEC_DBG")) { fprintf(stderr, "[L33-SPEC] seed_last count=%u\n", count); fflush(stderr); }
    bool ok = dspark_->add_context(buf_h55_, buf_h63_, buf_h71_, count, err);
    if (getenv("BE_SPEC_DBG")) { fprintf(stderr, "[L33-SPEC] seed_last done ok=%d\n", ok?1:0); fflush(stderr); }
    return ok;
}

bool Ling33Model::generate_step_dspark(Ling33State& state,
                                       uint32_t last_token,
                                       std::vector<uint32_t>& out_tokens,
                                       Ling33StepStats* stats,
                                       uint32_t* out_drafted,
                                       uint32_t* out_accepted,
                                       std::string& err) {
    if (!dspark_ || !dspark_->is_loaded()) {
        uint32_t next_tok = 0;
        if (!forward_tokens(&last_token, 1, state, nullptr, &next_tok, stats, err)) return false;
        out_tokens = {next_tok};
        if (out_drafted) *out_drafted = 0;
        if (out_accepted) *out_accepted = 0;
        return true;
    }

    if (getenv("BE_SPEC_DBG")) { fprintf(stderr, "[L33-SPEC] draft start pos=%u last=%u\n", state.position, last_token); fflush(stderr); }
    std::vector<int32_t> proposed;
    double draft_ms = 0.0;
    if (!dspark_->draft((int32_t)last_token, 4, 0.15f, proposed, draft_ms, err)) return false;
    if (getenv("BE_SPEC_DBG")) { fprintf(stderr, "[L33-SPEC] drafted %zu in %.2fms -> verify\n", proposed.size(), draft_ms); fflush(stderr); }

    std::vector<uint32_t> verify_seq;
    verify_seq.reserve(proposed.size() + 1);
    verify_seq.push_back(last_token);
    for (int32_t t : proposed) verify_seq.push_back((uint32_t)t);
    uint32_t n_draft = (uint32_t)proposed.size();

    // 2. Single target verification forward pass with KDA snapshots enabled!
    std::vector<float> all_logits;
    uint32_t dummy_arg = 0;
    if (!forward_tokens(verify_seq.data(), (uint32_t)verify_seq.size(), state,
                        nullptr, &dummy_arg, stats, err,
                        true /* save_kda_snaps */, nullptr,
                        true /* return_all_logits */, &all_logits)) {
        return false;
    }

    // 3. Exact greedy verification + exact KDA/conv/MLA rollback + DSpark context advance!
    out_tokens.clear();
    uint32_t accepted = 0;
    uint32_t V = cfg_.vocab_size;
    for (uint32_t i = 0; i < n_draft; ++i) {
        const float* lp = all_logits.data() + (size_t)i * V;
        uint32_t target_tok = (uint32_t)(std::max_element(lp, lp + V) - lp);
        out_tokens.push_back(target_tok);
        if (target_tok == verify_seq[i + 1]) {
            accepted++;
        } else {
            // Keep positions [0 .. i] -> keep_count = i + 1
            if (!state.rollback_speculative(i + 1, &ctx_)) {
                err = "Ling33State::rollback_speculative failed";
                return false;
            }
            // Feed ONLY the accepted (i + 1) hidden states into DSpark context!
            if (!dspark_->add_context(buf_h55_, buf_h63_, buf_h71_, i + 1, err)) return false;
            if (out_drafted) *out_drafted = n_draft;
            if (out_accepted) *out_accepted = accepted;
            return true;
        }
    }

    // All n_draft accepted! Add bonus token and feed all (n_draft + 1) hidden states into DSpark!
    const float* lp_bonus = all_logits.data() + (size_t)n_draft * V;
    uint32_t bonus_tok = (uint32_t)(std::max_element(lp_bonus, lp_bonus + V) - lp_bonus);
    out_tokens.push_back(bonus_tok);
    if (!dspark_->add_context(buf_h55_, buf_h63_, buf_h71_, n_draft + 1, err)) return false;
    if (out_drafted) *out_drafted = n_draft;
    if (out_accepted) *out_accepted = accepted;
    return true;
}

} // namespace be

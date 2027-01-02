#import "be_hy41.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>

namespace be {

// ============================================================================
// Hy41State
// ============================================================================
void Hy41State::reset() {
    seq_len = 0;
    dfly_seq_len = 0;
    engram_tail.clear();
    last_hidden_pre_norm.clear();
    token_history.clear();
}

void Hy41State::trim(uint32_t n_tokens) {
    if (n_tokens >= seq_len) {
        reset();
        return;
    }
    seq_len -= n_tokens;
    if (dfly_seq_len > seq_len) dfly_seq_len = seq_len;
    if (token_history.size() > seq_len) {
        token_history.resize(seq_len);
    }
    engram_tail.clear();
}

bool Hy41State::serialize(std::vector<uint8_t>& out, std::string& err) const {
    out.clear();
    auto push = [&](const void* p, size_t n) {
        size_t o = out.size();
        out.resize(o + n);
        memcpy(out.data() + o, p, n);
    };
    uint32_t magic = 0x48593431u; // "HY41"
    uint32_t ver = 1;
    uint32_t n_layers = (uint32_t)layer_kv.size();
    uint32_t q8 = kv_quant_q8 ? 1u : 0u;
    uint32_t tail_n = (uint32_t)engram_tail.size();
    uint32_t hist_n = (uint32_t)token_history.size();
    push(&magic, 4); push(&ver, 4); push(&seq_len, 4); push(&n_layers, 4); push(&q8, 4);
    push(&tail_n, 4);
    if (tail_n) push(engram_tail.data(), tail_n * sizeof(int64_t));
    push(&hist_n, 4);
    if (hist_n) push(token_history.data(), hist_n * sizeof(uint32_t));

    for (const auto& lk : layer_kv) {
        uint32_t valid = lk.is_ring ? std::min(seq_len, lk.max_slots) : seq_len;
        uint32_t is_r = lk.is_ring ? 1u : 0u;
        uint32_t lq8  = lk.quant_q8 ? 1u : 0u;
        push(&valid, 4); push(&lk.max_slots, 4); push(&is_r, 4); push(&lq8, 4);
        if (valid == 0) continue;
        uint32_t n_save = lk.is_ring ? (seq_len >= lk.max_slots ? lk.max_slots : seq_len) : seq_len;
        push(&n_save, 4);
        if (!lk.quant_q8) {
            push([lk.ckv_bf16 contents], (size_t)n_save * 512 * 2);
        } else {
            push([lk.ckv_q8 contents], (size_t)n_save * 512);
            push([lk.ckv_sc contents], (size_t)n_save * 4);
        }
        push([lk.kpe_bf16 contents], (size_t)n_save * 64 * 2);
    }
    return true;
}

bool Hy41State::deserialize(const uint8_t* data, size_t nbytes, std::string& err) {
    size_t pos = 0;
    auto pop = [&](void* dst, size_t n) -> bool {
        if (pos + n > nbytes) { err = "Hy41State::deserialize truncated"; return false; }
        memcpy(dst, data + pos, n);
        pos += n;
        return true;
    };
    uint32_t magic = 0, ver = 0, sl = 0, nl = 0, q8 = 0, tail_n = 0, hist_n = 0;
    if (!pop(&magic, 4) || !pop(&ver, 4) || !pop(&sl, 4) || !pop(&nl, 4) || !pop(&q8, 4)) return false;
    if (magic != 0x48593431u || ver != 1 || nl != layer_kv.size()) {
        err = "Hy41State::deserialize header mismatch";
        return false;
    }
    if (sl > max_seq) { err = "Hy41State::deserialize seq_len exceeds max_seq"; return false; }
    seq_len = sl;
    kv_quant_q8 = (q8 != 0);
    if (!pop(&tail_n, 4)) return false;
    engram_tail.resize(tail_n);
    if (tail_n && !pop(engram_tail.data(), tail_n * sizeof(int64_t))) return false;
    if (!pop(&hist_n, 4)) return false;
    token_history.resize(hist_n);
    if (hist_n && !pop(token_history.data(), hist_n * sizeof(uint32_t))) return false;

    for (auto& lk : layer_kv) {
        uint32_t valid = 0, ms = 0, is_r = 0, lq8 = 0;
        if (!pop(&valid, 4) || !pop(&ms, 4) || !pop(&is_r, 4) || !pop(&lq8, 4)) return false;
        if ((lq8 != 0) != lk.quant_q8) { err = "Hy41State::deserialize quant mode mismatch"; return false; }
        if (valid == 0) continue;
        uint32_t n_save = 0;
        if (!pop(&n_save, 4)) return false;
        if (n_save > lk.max_slots) { err = "Hy41State::deserialize n_save overflow"; return false; }
        if (!lk.quant_q8) {
            if (!pop([lk.ckv_bf16 contents], (size_t)n_save * 512 * 2)) return false;
        } else {
            if (!pop([lk.ckv_q8 contents], (size_t)n_save * 512)) return false;
            if (!pop([lk.ckv_sc contents], (size_t)n_save * 4)) return false;
        }
        if (!pop([lk.kpe_bf16 contents], (size_t)n_save * 64 * 2)) return false;
    }
    return true;
}

// ============================================================================
// Hy41Model
// ============================================================================
Hy41Model::~Hy41Model() {
    pager_.shutdown();
}

static uint64_t qmat_bytes(const QuantMatrix& m) {
    uint64_t b = 0;
    if (m.weight) b += [m.weight length];
    if (m.scales) b += [m.scales length];
    if (m.biases) b += [m.biases length];
    if (m.bias)   b += [m.bias length];
    return b;
}

bool Hy41Model::load(const std::string& model_dir, const Hy41Options& opts, std::string& err) {
    opts_ = opts;
    model_dir_ = model_dir;
    uint32_t force_m3 = (opts.force_metal3 || !opts.use_nax) ? 1u : 0u;
    if (!ctx_.init(force_m3, err)) return false;
    if (!ops_.init(err)) return false;
    if (!repo_.open(model_dir, err)) return false;

    JsonVal root;
    if (!load_json_file(model_dir + "/config.json", root, err)) return false;
    const JsonVal& tc = root.has("text_config") ? root.get("text_config") : root;

    cfg_.vocab_size              = (uint32_t)tc.get("vocab_size").as_i64(120832);
    cfg_.hidden_size             = (uint32_t)tc.get("hidden_size").as_i64(3072);
    cfg_.num_hidden_layers       = (uint32_t)tc.get("num_hidden_layers").as_i64(42);
    cfg_.num_attention_heads     = (uint32_t)tc.get("num_attention_heads").as_i64(32);
    cfg_.swa_num_attention_heads = (uint32_t)tc.get("swa_num_attention_heads").as_i64(64);
    cfg_.q_lora_rank             = (uint32_t)tc.get("q_lora_rank").as_i64(1024);
    cfg_.kv_lora_rank            = (uint32_t)tc.get("kv_lora_rank").as_i64(512);
    cfg_.qk_nope_head_dim        = (uint32_t)tc.get("qk_nope_head_dim").as_i64(192);
    cfg_.qk_rope_head_dim        = (uint32_t)tc.get("qk_rope_head_dim").as_i64(64);
    cfg_.v_head_dim              = (uint32_t)tc.get("v_head_dim").as_i64(256);
    cfg_.sliding_window          = (uint32_t)tc.get("sliding_window").as_i64(512);
    cfg_.rms_norm_eps            = (float)tc.get("rms_norm_eps").as_f64(1e-6);
    cfg_.hc_eps                  = (float)tc.get("hc_eps").as_f64(1e-6);
    cfg_.hc_mag                  = (float)tc.get("hc_mag").as_f64(2.0);
    cfg_.hc_mult                 = (uint32_t)tc.get("hc_mult").as_i64(4);
    cfg_.intermediate_size       = (uint32_t)tc.get("intermediate_size").as_i64(13824);
    cfg_.moe_intermediate_size   = (uint32_t)tc.get("moe_intermediate_size").as_i64(1536);
    cfg_.routed_expert_hidden_size = (uint32_t)tc.get("routed_expert_hidden_size").as_i64(1536);
    cfg_.n_routed_experts        = (uint32_t)tc.get("n_routed_experts").as_i64(512);
    cfg_.num_experts_per_tok     = (uint32_t)tc.get("num_experts_per_tok").as_i64(16);
    cfg_.routed_scaling_factor   = (float)tc.get("routed_scaling_factor").as_f64(3.998);
    cfg_.norm_topk_prob          = tc.get("norm_topk_prob").as_bool(true);
    cfg_.swiglu_limit            = (float)tc.get("swiglu_limit").as_f64(10.0);
    cfg_.pad_token_id            = (uint32_t)tc.get("pad_token_id").as_i64(120002);
    cfg_.eos_token_id            = (uint32_t)tc.get("eos_token_id").as_i64(120020);
    cfg_.image_token_id          = (uint32_t)root.get("image_token_id").as_i64(120120);
    cfg_.video_token_id          = (uint32_t)root.get("video_token_id").as_i64(120124);

    if (tc.has("rope_parameters")) {
        const JsonVal& rp = tc.get("rope_parameters");
        if (rp.has("deepseek_sparse_attention")) cfg_.rope_theta_dsa = (float)rp.get("deepseek_sparse_attention").get("rope_theta").as_f64(1e7);
        else if (rp.has("full_attention")) cfg_.rope_theta_dsa = (float)rp.get("full_attention").get("rope_theta").as_f64(1e7);
        if (rp.has("sliding_attention")) cfg_.rope_theta_swa = (float)rp.get("sliding_attention").get("rope_theta").as_f64(1e4);
    }

    cfg_.is_dsa_layer.assign(cfg_.num_hidden_layers, false);
    if (tc.has("layer_types") && tc.get("layer_types").type == JsonVal::J_ARR) {
        const auto& lt = tc.get("layer_types").arr;
        for (size_t i = 0; i < lt.size() && i < cfg_.num_hidden_layers; ++i) {
            const std::string& s = lt[i].as_str();
            cfg_.is_dsa_layer[i] = (s == "deepseek_sparse_attention" || s == "full_attention");
        }
    } else {
        for (uint32_t L = 0; L < cfg_.num_hidden_layers; ++L) {
            cfg_.is_dsa_layer[L] = (repo_.find("model.layers." + std::to_string(L) + ".self_attn.compressed_indexer.query_projection.weight") != nullptr);
        }
    }

    resident_weight_bytes_ = 0;
    auto track = [&](id<MTLBuffer> b) { if (b) resident_weight_bytes_ += [b length]; };

    // Global weights
    if (!ctx_.load_quant_matrix(repo_, "model.embed_tokens", embed_tokens_, false, err)) return false;
    resident_weight_bytes_ += qmat_bytes(embed_tokens_);

    hc_head_fn_    = ctx_.load_tensor_buf(repo_, "model.hc_head.hc_head_fn", nullptr, false, err); if (!hc_head_fn_) return false;
    hc_head_base_  = ctx_.load_tensor_buf(repo_, "model.hc_head.hc_head_base", nullptr, false, err); if (!hc_head_base_) return false;
    hc_head_scale_ = ctx_.load_tensor_buf(repo_, "model.hc_head.hc_head_scale", nullptr, false, err); if (!hc_head_scale_) return false;
    final_norm_    = ctx_.load_tensor_buf(repo_, "model.norm.weight", nullptr, false, err); if (!final_norm_) return false;
    track(hc_head_fn_); track(hc_head_base_); track(hc_head_scale_); track(final_norm_);

    if (!ctx_.load_quant_matrix(repo_, "lm_head", lm_head_, false, err)) return false;
    resident_weight_bytes_ += qmat_bytes(lm_head_);

    // Initialize 4 SSD Engram tables (118.02 GiB addressable directly on SSD!)
    if (!engram_.init(ctx_, repo_, tc, cfg_.pad_token_id, cfg_.image_token_id, cfg_.video_token_id,
                      opts_.engram_nocache, err)) {
        return false;
    }

    // Initialize SSD ExpertPager if constrained memory budget requested!
    bool use_pager = (opts_.expert_budget_bytes > 0);
    if (use_pager) {
        if (!pager_.init(ctx_, opts_.expert_budget_bytes, opts_.expert_prefetch, opts_.expert_io, 128, err)) {
            return false;
        }
    }

    affine_experts_ = repo_.has("model.layers.1.mlp.experts.gate_up_proj.weight");
    // Load all 42 layers
    layers_.resize(cfg_.num_hidden_layers);
    for (uint32_t L = 0; L < cfg_.num_hidden_layers; ++L) {
        Hy41LayerWeights& lw = layers_[L];
        lw.layer_idx = L;
        lw.is_dsa = cfg_.is_dsa_layer[L];
        lw.n_heads = lw.is_dsa ? cfg_.num_attention_heads : cfg_.swa_num_attention_heads;
        std::string pfx = "model.layers." + std::to_string(L) + ".";

        lw.hc_attn_fn    = ctx_.load_tensor_buf(repo_, pfx + "hc_attn_layer.hc_pre.hc_fn", nullptr, false, err); if (!lw.hc_attn_fn) return false;
        lw.hc_attn_base  = ctx_.load_tensor_buf(repo_, pfx + "hc_attn_layer.hc_pre.hc_base", nullptr, false, err); if (!lw.hc_attn_base) return false;
        lw.hc_attn_scale = ctx_.load_tensor_buf(repo_, pfx + "hc_attn_layer.hc_pre.hc_scale", nullptr, false, err); if (!lw.hc_attn_scale) return false;
        lw.input_layernorm = ctx_.load_tensor_buf(repo_, pfx + "input_layernorm.weight", nullptr, false, err); if (!lw.input_layernorm) return false;

        lw.hc_mlp_fn     = ctx_.load_tensor_buf(repo_, pfx + "hc_mlp_layer.hc_pre.hc_fn", nullptr, false, err); if (!lw.hc_mlp_fn) return false;
        lw.hc_mlp_base   = ctx_.load_tensor_buf(repo_, pfx + "hc_mlp_layer.hc_pre.hc_base", nullptr, false, err); if (!lw.hc_mlp_base) return false;
        lw.hc_mlp_scale  = ctx_.load_tensor_buf(repo_, pfx + "hc_mlp_layer.hc_pre.hc_scale", nullptr, false, err); if (!lw.hc_mlp_scale) return false;
        lw.post_attn_norm = ctx_.load_tensor_buf(repo_, pfx + "post_attention_layernorm.weight", nullptr, false, err); if (!lw.post_attn_norm) return false;

        std::string apfx = pfx + "self_attn.";
        if (!ctx_.load_quant_matrix(repo_, apfx + "q_a_proj", lw.q_a_proj, false, err)) return false;
        lw.q_a_layernorm = ctx_.load_tensor_buf(repo_, apfx + "q_a_layernorm.weight", nullptr, false, err); if (!lw.q_a_layernorm) return false;
        if (!ctx_.load_quant_matrix(repo_, apfx + "q_b_proj", lw.q_b_proj, false, err)) return false;
        if (!ctx_.load_quant_matrix(repo_, apfx + "kv_a_proj_with_mqa", lw.kv_a_proj_with_mqa, false, err)) return false;
        lw.kv_a_layernorm = ctx_.load_tensor_buf(repo_, apfx + "kv_a_layernorm.weight", nullptr, false, err); if (!lw.kv_a_layernorm) return false;

        QuantMatrix kvb_q;
        if (!ctx_.load_quant_matrix(repo_, apfx + "kv_b_proj", kvb_q, false, err)) return false;
        lw.kv_b_bf16 = ops_.materialize_bf16(kvb_q, err);
        if (!lw.kv_b_bf16) return false;

        if (!ctx_.load_quant_matrix(repo_, apfx + "linear_gate", lw.linear_gate, false, err)) return false;
        if (!ctx_.load_quant_matrix(repo_, apfx + "o_proj", lw.o_proj, false, err)) return false;
        lw.post_proj_norm = ctx_.load_tensor_buf(repo_, apfx + "post_proj_norm.weight", nullptr, false, err); if (!lw.post_proj_norm) return false;
        lw.learnable_sink_param = ctx_.load_tensor_buf(repo_, apfx + "learnable_sink_param", nullptr, false, err); if (!lw.learnable_sink_param) return false;

        resident_weight_bytes_ += qmat_bytes(lw.q_a_proj) + qmat_bytes(lw.q_b_proj) +
            qmat_bytes(lw.kv_a_proj_with_mqa) + qmat_bytes(lw.linear_gate) + qmat_bytes(lw.o_proj);
        track(lw.kv_b_bf16); track(lw.hc_attn_fn); track(lw.hc_mlp_fn);

        lw.is_moe = (repo_.find(pfx + "mlp.gate.weight") != nullptr);
        if (!lw.is_moe) {
            if (!ctx_.load_quant_matrix(repo_, pfx + "mlp.gate_proj", lw.dense_gate, false, err)) return false;
            if (!ctx_.load_quant_matrix(repo_, pfx + "mlp.up_proj", lw.dense_up, false, err)) return false;
            if (!ctx_.load_quant_matrix(repo_, pfx + "mlp.down_proj", lw.dense_down, false, err)) return false;
            lw.post_fc2_norm = ctx_.load_tensor_buf(repo_, pfx + "mlp.post_fc2_norm.weight", nullptr, false, err);
            if (!lw.post_fc2_norm) return false;
            resident_weight_bytes_ += qmat_bytes(lw.dense_gate) + qmat_bytes(lw.dense_up) + qmat_bytes(lw.dense_down);
        } else {
            if (!ctx_.load_quant_matrix(repo_, pfx + "mlp.gate", lw.router_gate, false, err)) return false;
            lw.router_bias = ctx_.load_tensor_buf(repo_, pfx + "mlp.gate.e_score_correction_bias", nullptr, false, err);
            if (!lw.router_bias) return false;
            if (!ctx_.load_quant_matrix(repo_, pfx + "mlp.routed_expert_down_proj", lw.routed_down_proj, false, err)) return false;
            if (!ctx_.load_quant_matrix(repo_, pfx + "mlp.routed_expert_up_proj", lw.routed_up_proj, false, err)) return false;
            if (!ctx_.load_quant_matrix(repo_, pfx + "mlp.shared_experts.gate_proj", lw.shared_gate, false, err)) return false;
            if (!ctx_.load_quant_matrix(repo_, pfx + "mlp.shared_experts.up_proj", lw.shared_up, false, err)) return false;
            if (!ctx_.load_quant_matrix(repo_, pfx + "mlp.shared_experts.down_proj", lw.shared_down, false, err)) return false;
            lw.combine_output_norm = ctx_.load_tensor_buf(repo_, pfx + "mlp.combine_output_norm.weight", nullptr, false, err);
            if (!lw.combine_output_norm) return false;

            resident_weight_bytes_ += qmat_bytes(lw.router_gate) + qmat_bytes(lw.routed_down_proj) +
                qmat_bytes(lw.routed_up_proj) + qmat_bytes(lw.shared_gate) + qmat_bytes(lw.shared_up) + qmat_bytes(lw.shared_down);

            const bool is_split_jt = repo_.has(pfx + "mlp.experts.gate_proj.jt_packed");
            lw.experts_split_jangt = is_split_jt;
            if (is_split_jt) has_jangt_experts_ = true;

            if (is_split_jt && !use_pager) {
                if (!ctx_.load_quant_matrix(repo_, pfx + "mlp.experts.gate_proj", lw.experts_gate, false, err)) return false;
                if (!ctx_.load_quant_matrix(repo_, pfx + "mlp.experts.up_proj", lw.experts_up, false, err)) return false;
                if (!ctx_.load_quant_matrix(repo_, pfx + "mlp.experts.down_proj", lw.experts_down, false, err)) return false;
                resident_weight_bytes_ += qmat_bytes(lw.experts_gate) + qmat_bytes(lw.experts_up) + qmat_bytes(lw.experts_down);
                lw.experts_paged = false;
            } else if (is_split_jt && use_pager) {
                err = "HY4.1 split JANGHT paging not yet enabled; run resident";
                return false;
            } else if (affine_experts_) {
                std::vector<std::string> keys;
                auto* paged = use_pager ? &keys : nullptr;
                const uint32_t E = cfg_.n_routed_experts, I = cfg_.moe_intermediate_size;
                const uint32_t K = cfg_.routed_expert_hidden_size;
                if (!ctx_.load_affine_expert(repo_, pfx + "mlp.experts.gate_up_proj", lw.experts_gate_up,
                                             E, 2*I, K, err, paged, &resident_weight_bytes_) ||
                    !ctx_.load_affine_expert(repo_, pfx + "mlp.experts.down_proj", lw.experts_down,
                                             E, K, I, err, paged, &resident_weight_bytes_)) return false;
                lw.experts_paged = use_pager;
                if (use_pager && !pager_.register_layer(repo_, L, keys, err)) return false;
            } else if (!use_pager) {
                if (!ctx_.load_quant_matrix(repo_, pfx + "mlp.experts.gate_up_proj", lw.experts_gate_up, false, err)) return false;
                if (!ctx_.load_quant_matrix(repo_, pfx + "mlp.experts.down_proj", lw.experts_down, false, err)) return false;
                resident_weight_bytes_ += qmat_bytes(lw.experts_gate_up) + qmat_bytes(lw.experts_down);
                lw.experts_paged = false;
            } else {
                lw.experts_paged = true;
                // Keep tiny per-expert scales resident (only 9 KiB/expert = 4.5 MB/layer), page large packed indices on SSD!
                std::vector<std::string> keys = {
                    pfx + "mlp.experts.gate_up_proj.tq2_packed",
                    pfx + "mlp.experts.gate_up_proj.tq2_scales",
                    pfx + "mlp.experts.down_proj.tq2_packed",
                    pfx + "mlp.experts.down_proj.tq2_scales",
                };
                if (!pager_.register_layer(repo_, L, keys, err)) return false;
            }
        }
    }

    if (repo_.find("model.dfly_layers.0.self_attn.q_a_proj.weight") != nullptr ||
        repo_.find("model.dfly_layers.0.self_attn.q_proj.weight") != nullptr) {
        cfg_.has_dfly2 = true;
        if (opts_.use_dfly2) {
            if (!load_dfly2(err)) return false;
        }
    }
    return true;
}

bool Hy41Model::load_dfly2(std::string& err) {
    if (dfly_drafter_ && dfly_drafter_->is_loaded()) return true;
    dfly_drafter_ = std::make_unique<Hy4DFly2Drafter>(ctx_, ops_);
    if (!dfly_drafter_->load(repo_, embed_tokens_, lm_head_, err)) {
        dfly_drafter_.reset();
        return false;
    }
    buf_dfly_h_ = ctx_.alloc_shared((size_t)cfg_.hidden_size * sizeof(float));
    dfly_.loaded = true;
    return true;
}

bool Hy41Model::load_vision(std::string& err) {
    if (vision_ && vision_->is_loaded()) return true;
    vision_ = std::make_unique<Hy4VisionTower>(ctx_, ops_);
    if (!vision_->load(repo_, model_dir_, err)) {
        vision_.reset();
        return false;
    }
    return true;
}

std::unique_ptr<Hy41State> Hy41Model::create_state(uint32_t max_seq) const {
    auto st = std::make_unique<Hy41State>();
    st->max_seq = (max_seq > 0) ? max_seq : opts_.max_seq_len;
    st->kv_quant_q8 = opts_.kv_quant_q8;
    st->layer_kv.resize(cfg_.num_hidden_layers);

    for (uint32_t L = 0; L < cfg_.num_hidden_layers; ++L) {
        auto& lk = st->layer_kv[L];
        bool is_dsa = (L < cfg_.is_dsa_layer.size()) ? cfg_.is_dsa_layer[L] : false;
        // Keep full linear KV slots (max_slots = max_seq) for BOTH DSA and SWA layers while
        // mla_flash_attn_m3 still enforces swa_window = 512. This guarantees 100% exact causal
        // prefix rewind at any position up to max_seq without SWA ring overwrite.
        lk.is_ring = false;
        lk.max_slots = st->max_seq;
        lk.quant_q8 = is_dsa && opts_.kv_quant_q8;
        if (!lk.quant_q8) {
            lk.ckv_bf16 = const_cast<MetalContext&>(ctx_).alloc_shared((size_t)lk.max_slots * 512 * 2);
            if (!lk.ckv_bf16) return nullptr;
        } else {
            lk.ckv_q8 = const_cast<MetalContext&>(ctx_).alloc_shared((size_t)lk.max_slots * 512);
            lk.ckv_sc = const_cast<MetalContext&>(ctx_).alloc_shared((size_t)lk.max_slots * 4);
            if (!lk.ckv_q8 || !lk.ckv_sc) return nullptr;
        }
        lk.kpe_bf16 = const_cast<MetalContext&>(ctx_).alloc_shared((size_t)lk.max_slots * 64 * 2);
        if (!lk.kpe_bf16) return nullptr;
    }
    return st;
}

void Hy41Model::ensure_scratch(uint32_t T) {
    const bool is_decode = (T <= 16u);
    ScratchSet& target = is_decode ? decode_set_ : prefill_set_;
    if (T > target.capacity) {
        uint32_t M = is_decode
            ? 16u
            : std::min(jang_prefill_size(), std::max(T, std::max(target.capacity * 2u, 64u)));
        target.capacity = M;
        uint32_t D = cfg_.hidden_size;
        uint32_t Hmax = std::max(cfg_.num_attention_heads, cfg_.swa_num_attention_heads);

        // CPU-touched buffers remain StorageModeShared; GPU-only intermediates use StorageModePrivate.
        target.toks       = ctx_.alloc_shared((size_t)M * 4);
        target.embed      = ctx_.alloc_shared((size_t)M * D * 4);
        target.hc         = ctx_.alloc_shared((size_t)M * 4 * D * 4);
        target.u          = ctx_.alloc_private((size_t)M * D * 4);
        target.gpost      = ctx_.alloc_private((size_t)M * 4 * 4);
        target.engram_raw = ctx_.alloc_shared((size_t)4 * M * 16 * 96 * 4);
        target.engram_vk  = ctx_.alloc_private((size_t)M * 5 * D * 4);
        target.engram_msk = ctx_.alloc_shared((size_t)M * 4);
        target.qc         = ctx_.alloc_private((size_t)M * cfg_.q_lora_rank * 4);
        target.kva        = ctx_.alloc_private((size_t)M * (cfg_.kv_lora_rank + cfg_.qk_rope_head_dim) * 4);
        target.ckv        = ctx_.alloc_private((size_t)M * cfg_.kv_lora_rank * 4);
        target.kpe        = ctx_.alloc_private((size_t)M * cfg_.qk_rope_head_dim * 4);
        target.qfull      = ctx_.alloc_private((size_t)M * Hmax * (cfg_.qk_nope_head_dim + cfg_.qk_rope_head_dim) * 4);
        target.qabs       = ctx_.alloc_private((size_t)M * Hmax * cfg_.kv_lora_rank * 4);
        target.attn_lat   = ctx_.alloc_private((size_t)M * Hmax * cfg_.kv_lora_rank * 4);
        target.attn_out   = ctx_.alloc_private((size_t)M * Hmax * cfg_.v_head_dim * 4);
        target.attn_gate  = ctx_.alloc_private((size_t)M * Hmax * cfg_.v_head_dim * 4);
        target.o_out      = ctx_.alloc_private((size_t)M * D * 4);
        target.dense_g    = ctx_.alloc_private((size_t)M * cfg_.intermediate_size * 4);
        target.dense_u    = ctx_.alloc_private((size_t)M * cfg_.intermediate_size * 4);
        target.router_l   = ctx_.alloc_private((size_t)M * cfg_.n_routed_experts * 4);
        target.exp_ids    = ctx_.alloc_shared((size_t)M * cfg_.num_experts_per_tok * 4);
        target.exp_wts    = ctx_.alloc_shared((size_t)M * cfg_.num_experts_per_tok * 4);
        target.z_lat      = ctx_.alloc_private((size_t)M * cfg_.routed_expert_hidden_size * 4);
        target.moe_h      = ctx_.alloc_private((size_t)M * cfg_.num_experts_per_tok * cfg_.moe_intermediate_size * 4);
        target.moe_y      = ctx_.alloc_private((size_t)M * cfg_.num_experts_per_tok * cfg_.routed_expert_hidden_size * 4);
        target.routed_lat = ctx_.alloc_private((size_t)M * cfg_.routed_expert_hidden_size * 4);
        target.routed_out = ctx_.alloc_private((size_t)M * D * 4);
        target.shared_g   = ctx_.alloc_private((size_t)M * cfg_.moe_intermediate_size * 4);
        target.shared_u   = ctx_.alloc_private((size_t)M * cfg_.moe_intermediate_size * 4);
        target.shared_out = ctx_.alloc_private((size_t)M * D * 4);
        target.final_h    = ctx_.alloc_shared((size_t)M * D * 4);
        if (has_jangt_experts_) {
            size_t jt_bytes = (size_t)M * cfg_.num_experts_per_tok * std::max(cfg_.routed_expert_hidden_size, cfg_.moe_intermediate_size) * 4;
            target.jt_xrg = ctx_.alloc_private(jt_bytes);
            target.jt_xru = ctx_.alloc_private(jt_bytes);
            target.jt_xrd = ctx_.alloc_private(jt_bytes);
        }
        active_set_ = nullptr; // force rebind below
    }
    if (active_set_ != &target) {
        buf_toks_       = target.toks;
        buf_embed_      = target.embed;
        buf_hc_         = target.hc;
        buf_u_          = target.u;
        buf_gpost_      = target.gpost;
        buf_engram_raw_ = target.engram_raw;
        buf_engram_vk_  = target.engram_vk;
        buf_engram_msk_ = target.engram_msk;
        buf_qc_         = target.qc;
        buf_kva_        = target.kva;
        buf_ckv_        = target.ckv;
        buf_kpe_        = target.kpe;
        buf_qfull_      = target.qfull;
        buf_qabs_       = target.qabs;
        buf_attn_lat_   = target.attn_lat;
        buf_attn_out_   = target.attn_out;
        buf_attn_gate_  = target.attn_gate;
        buf_o_out_      = target.o_out;
        buf_dense_g_    = target.dense_g;
        buf_dense_u_    = target.dense_u;
        buf_router_l_   = target.router_l;
        buf_exp_ids_    = target.exp_ids;
        buf_exp_wts_    = target.exp_wts;
        buf_z_lat_      = target.z_lat;
        buf_moe_h_      = target.moe_h;
        buf_moe_y_      = target.moe_y;
        buf_routed_lat_ = target.routed_lat;
        buf_routed_out_ = target.routed_out;
        buf_shared_g_   = target.shared_g;
        buf_shared_u_   = target.shared_u;
        buf_shared_out_ = target.shared_out;
        buf_final_h_    = target.final_h;
        buf_jt_xrg_     = target.jt_xrg;
        buf_jt_xru_     = target.jt_xru;
        buf_jt_xrd_     = target.jt_xrd;
        scratch_T_      = target.capacity;
        active_set_     = &target;
    }
    // Generation needs only the last row; teacher forcing grows logits independently.
}

bool Hy41Model::forward(Hy41State& state,
                        const uint32_t* token_ids,
                        uint32_t T,
                        std::vector<float>& out_logits,
                        bool all_token_logits,
                        Hy41StepStats* stats,
                        Hy41DebugProbe* probe,
                        std::string& err,
                        const float* override_embeds_f32) try {
    MetalContext::ForwardChecks checked(ctx_);
    if (T == 0) { err = "Hy41Model::forward T==0"; return false; }
    if (state.seq_len + T > state.max_seq) {
        err = "Hy41Model::forward exceeds max_seq";
        return false;
    }

    double t0 = now_ms();
    uint64_t m3_0 = ctx_.counters.metal3_dispatches.load();
    uint64_t m4_0 = ctx_.counters.m4_nax_bf16_dispatches.load() + ctx_.counters.m4_nax_int8_dispatches.load();
    double engram_wait_ms = 0.0;
    uint64_t eng_ssd = 0, eng_hits = 0, eng_miss = 0;

    const uint32_t kChunkMax = jang_prefill_size();
    if (!kChunkMax) { err = "invalid BE_JANG_CHUNK"; return false; }
    if (T > kChunkMax) {
        std::vector<float> all_out;
        if (all_token_logits) all_out.reserve((size_t)T * cfg_.vocab_size);
        for (uint32_t off = 0; off < T; off += kChunkMax) {
            uint32_t chunk = std::min(kChunkMax, T - off);
            std::vector<float> sub;
            bool is_last = (off + chunk >= T);
            const float* ov = override_embeds_f32 ? (override_embeds_f32 + (size_t)off * cfg_.hidden_size) : nullptr;
            Hy41StepStats sub_st;
            if (!forward(state, token_ids + off, chunk, sub, all_token_logits,
                         &sub_st, is_last ? probe : nullptr, err, ov)) {
                return false;
            }
            if (all_token_logits) all_out.insert(all_out.end(), sub.begin(), sub.end());
            else if (is_last) out_logits = std::move(sub);
            if (stats) {
                stats->gpu_ms += sub_st.gpu_ms;
                stats->engram_wait_ms += sub_st.engram_wait_ms;
                stats->engram_ssd_bytes += sub_st.engram_ssd_bytes;
                stats->engram_hits += sub_st.engram_hits;
                stats->engram_misses += sub_st.engram_misses;
                stats->pager_stall_ms += sub_st.pager_stall_ms;
                stats->pager_ssd_bytes += sub_st.pager_ssd_bytes;
                stats->pager_hits += sub_st.pager_hits;
                stats->pager_misses += sub_st.pager_misses;
                stats->m3_dispatches += sub_st.m3_dispatches;
                stats->m4_nax_dispatches += sub_st.m4_nax_dispatches;
            }
        }
        if (all_token_logits) out_logits = std::move(all_out);
        if (stats) stats->prefill_or_step_ms = now_ms() - t0;
        return true;
    }

    ensure_scratch(T);
    const size_t logits_bytes = size_t(all_token_logits ? T : 1u) * cfg_.vocab_size * sizeof(float);
    if (!buf_logits_ || [buf_logits_ length] < logits_bytes)
        buf_logits_ = ctx_.alloc_shared(logits_bytes);
    pager_token_gen_++;

    // Rebuild engram tail if cleared by speculative trim
    if (state.engram_tail.empty() && !state.token_history.empty()) {
        uint32_t n_hist = (uint32_t)state.token_history.size();
        uint32_t take = std::min(2u, n_hist);
        auto dummy_b = engram_.start_prefetch(state.token_history.data() + (n_hist - take), take, {});
        state.engram_tail = dummy_b.new_tail;
        for (auto& kv : dummy_b.futures) kv.second.wait();
    }

    // 1. Launch async SSD Engram prefetch for all 4 tables immediately (overlaps GPU compute!)
    auto eng_batch = engram_.start_prefetch(token_ids, T, state.engram_tail);
    state.engram_tail = eng_batch.new_tail;
    float* msk_ptr = (float*)[buf_engram_msk_ contents];
    for (uint32_t t = 0; t < T; ++t) msk_ptr[t] = eng_batch.valid_mask[t] ? 1.0f : 0.0f;

    memcpy([buf_toks_ contents], token_ids, (size_t)T * sizeof(uint32_t));
    if (override_embeds_f32) {
        memcpy([buf_embed_ contents], override_embeds_f32, (size_t)T * cfg_.hidden_size * sizeof(float));
    }

    uint32_t D = cfg_.hidden_size;
    uint32_t q_pos0 = state.seq_len;
    uint32_t kv_len_after = q_pos0 + T;

    if (probe && probe->capture_layers) probe->layer_norm_l2.assign(cfg_.num_hidden_layers, 0.0f);
    if (probe && probe->capture_router) {
        probe->router_ids.resize(cfg_.num_hidden_layers);
        probe->router_wts.resize(cfg_.num_hidden_layers);
    }

    double gpu_ms_acc = 0.0;
    ExpertPagerStats p0 = pager_.enabled() ? pager_.snapshot_stats() : ExpertPagerStats{};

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

        auto flush_and_reopen = [&]() {
            [enc endEncoding];
            double g_ms = 0.0;
            ctx_.commit_and_wait(cb, &g_ms);
            gpu_ms_acc += g_ms;
            cb = [ctx_.queue() commandBuffer];
            enc = new_enc(cb);
        };

        bool do_prof = (getenv("BE_PROFILE") != nullptr);
        double prof_eng = 0, prof_ihc = 0, prof_qkv = 0, prof_mla = 0, prof_ogate = 0;
        double prof_router = 0, prof_moe = 0, prof_shared = 0, prof_head = 0;
        auto mark = [&](double& bucket) {
            if (!do_prof) return;
            [enc endEncoding];
            double g_ms = 0.0;
            ctx_.commit_and_wait(cb, &g_ms);
            gpu_ms_acc += g_ms;
            bucket += g_ms;
            cb = [ctx_.queue() commandBuffer];
            enc = new_enc(cb);
        };

        // Non-blocking pipelined Engram overlap: we NEVER call waitUntilCompleted mid-token!
        // Metal command buffers execute in strict FIFO order on the GPU, so committing CB_prev
        // without blocking lets the GPU run Layers 0..10 while CPU waits on L11/L21/L31 SSD I/O!
        std::vector<id<MTLCommandBuffer>> in_flight_cbs;
        uint32_t eng_slot_idx = 0;
        size_t eng_slot_bytes = (size_t)T * 1536ULL * sizeof(float);

        if (!override_embeds_f32) {
            ops_.embed(enc, embed_tokens_, buf_toks_, 0, buf_embed_, 0, T);
        } else {
            // Embed text tokens first, then scatter any non-NaN vision embeddings onto placeholder rows!
            bool has_nan = false;
            for (uint32_t t = 0; t < T; ++t) {
                if (std::isnan(override_embeds_f32[(size_t)t * D])) { has_nan = true; break; }
            }
            if (has_nan) {
                ops_.embed(enc, embed_tokens_, buf_toks_, 0, buf_embed_, 0, T);
                [enc endEncoding];
                double ge = 0.0;
                ctx_.commit_and_wait(cb, &ge);
                gpu_ms_acc += ge;
                float* eb = (float*)[buf_embed_ contents];
                for (uint32_t t = 0; t < T; ++t) {
                    const float* row = override_embeds_f32 + (size_t)t * D;
                    if (!std::isnan(row[0])) memcpy(eb + (size_t)t * D, row, (size_t)D * sizeof(float));
                }
                cb = [ctx_.queue() commandBuffer];
                enc = new_enc(cb);
            }
        }
        bar(enc);
        ops_.ihc_broadcast(enc, buf_embed_, 0, buf_hc_, 0, T, D);
        bar(enc);
        mark(prof_ihc);

        for (uint32_t L = 0; L < cfg_.num_hidden_layers; ++L) {
            const Hy41LayerWeights& lw = layers_[L];
            Hy41LayerKV& lk = state.layer_kv[L];

            // (A) SSD Engram injection on layers [1, 11, 21, 31] — NON-BLOCKING GPU pipeline!
            if (engram_.has_layer(L)) {
                const EngramLayerWeights* elw = engram_.layer(L);
                // Commit preceding layers asynchronously so GPU stays 100% busy while we collect SSD Engram!
                [enc endEncoding];
                [cb commit];
                in_flight_cbs.push_back(cb);
                ctx_.counters.cmd_buffers.fetch_add(1, std::memory_order_relaxed);

                double ew0 = now_ms();
                EngramPrefetchResult eres = eng_batch.futures[L].get();
                engram_wait_ms += (now_ms() - ew0);
                if (!eres.ok) { err = eres.err; return false; }
                eng_ssd  += eres.ssd_bytes;
                eng_hits += eres.hits;
                eng_miss += eres.misses;

                uint64_t raw_off = (uint64_t)eng_slot_idx * eng_slot_bytes;
                eng_slot_idx++;
                memcpy((uint8_t*)[buf_engram_raw_ contents] + raw_off,
                       eres.raw_embeds.data(), eres.raw_embeds.size() * sizeof(float));

                cb = [ctx_.queue() commandBuffer];
                enc = new_enc(cb);

                ops_.rmsnorm_heads(enc, buf_engram_raw_, raw_off, elw->head_norm_stack, 0, true,
                                   buf_engram_raw_, raw_off, T, elw->n_heads, elw->head_dim, 1.1920929e-7f);
                bar(enc);
                ops_.linear(enc, elw->vk_proj, buf_engram_raw_, raw_off, buf_engram_vk_, 0, T, false);
                bar(enc);
                ops_.engram_val_prenorm(enc, buf_engram_vk_, elw->pre_gamma, T, D, cfg_.rms_norm_eps);
                bar(enc);
                ops_.engram_gate_add(enc, buf_hc_, buf_engram_vk_,
                                     elw->norm_key_stack, elw->norm_query_stack, elw->hc_scales_stack,
                                     buf_engram_msk_, T, D, cfg_.rms_norm_eps);
                bar(enc);
                mark(prof_eng);
            }

            // (B) iHC Pre-Attention Reduce + RMSNorm
            ops_.ihc_pre_norm(enc, buf_hc_, lw.hc_attn_fn, lw.hc_attn_base, lw.hc_attn_scale,
                              lw.input_layernorm, buf_u_, buf_gpost_, T, D,
                              cfg_.rms_norm_eps, cfg_.hc_eps, cfg_.hc_mag, cfg_.rms_norm_eps);
            bar(enc);
            mark(prof_ihc);

            // (C) MLA Attention (DSA 32H or SWA 64H) — concurrent Q/KV/Gate paths!
            uint32_t H = lw.n_heads;
            uint32_t q_stride = cfg_.qk_nope_head_dim + cfg_.qk_rope_head_dim; // 256
            float rope_theta = lw.is_dsa ? cfg_.rope_theta_dsa : cfg_.rope_theta_swa;
            float attn_scale = 1.0f / std::sqrt((float)q_stride);

            const QuantMatrix* qa_mats[3] = {&lw.q_a_proj, &lw.kv_a_proj_with_mqa, &lw.linear_gate};
            id<MTLBuffer>      qa_outs[3] = {buf_qc_, buf_kva_, buf_attn_gate_};
            ops_.linear_multi(enc, buf_u_, T, qa_mats, qa_outs, 3u);
            bar(enc);
            // Concurrent: rmsnorm(qc) + split_2d(kva)
            ops_.rmsnorm(enc, buf_qc_, 0, lw.q_a_layernorm, 0, false, buf_qc_, 0, T, cfg_.q_lora_rank, cfg_.rms_norm_eps);
            ops_.split_2d(enc, buf_kva_, buf_ckv_, buf_kpe_, T, cfg_.kv_lora_rank, cfg_.qk_rope_head_dim);
            bar(enc);
            // Concurrent: q_b_proj + rmsnorm(ckv) + rope(kpe)
            ops_.linear(enc, lw.q_b_proj, buf_qc_, 0, buf_qfull_, 0, T);
            ops_.rmsnorm(enc, buf_ckv_, 0, lw.kv_a_layernorm, 0, false, buf_ckv_, 0, T, cfg_.kv_lora_rank, cfg_.rms_norm_eps);
            ops_.rope_interleaved(enc, buf_kpe_, 0, T, 1, cfg_.qk_rope_head_dim, 0,
                                  cfg_.qk_rope_head_dim, q_pos0, rope_theta);
            bar(enc);
            // Concurrent: rope(qfull) + kv_cache_append
            ops_.rope_interleaved(enc, buf_qfull_, 0, T, H, q_stride, cfg_.qk_nope_head_dim,
                                  cfg_.qk_rope_head_dim, q_pos0, rope_theta);
            ops_.kv_cache_append(enc, buf_ckv_, buf_kpe_, lk.ckv_bf16, lk.ckv_q8, lk.ckv_sc, lk.kpe_bf16,
                                 T, cfg_.kv_lora_rank, cfg_.qk_rope_head_dim, q_pos0, lk.max_slots,
                                 lk.is_ring, lk.quant_q8);
            bar(enc);
            mark(prof_qkv);

            if (!ops_.mla_prefill_nonabs(enc, buf_qfull_, lw.kv_b_bf16,
                                         lk.ckv_bf16, lk.ckv_q8, lk.ckv_sc, lk.kpe_bf16,
                                         lw.learnable_sink_param, buf_attn_out_,
                                         T, H, cfg_.qk_nope_head_dim, cfg_.qk_rope_head_dim,
                                         cfg_.v_head_dim, cfg_.kv_lora_rank, q_stride,
                                         q_pos0, kv_len_after, lk.max_slots,
                                         lw.is_dsa ? 0u : cfg_.sliding_window,
                                         lk.quant_q8, true, attn_scale)) {
                ops_.mla_absorb_q(enc, buf_qfull_, lw.kv_b_bf16, buf_qabs_,
                                  T, H, cfg_.qk_nope_head_dim, cfg_.v_head_dim, cfg_.kv_lora_rank, q_stride);
                bar(enc);

                ops_.mla_flash_attn(enc, buf_qabs_, buf_qfull_,
                                    lk.ckv_bf16, lk.ckv_q8, lk.ckv_sc, lk.kpe_bf16,
                                    lw.learnable_sink_param, nil, buf_attn_lat_,
                                    T, H, cfg_.kv_lora_rank, cfg_.qk_rope_head_dim, q_stride, cfg_.qk_nope_head_dim,
                                    q_pos0, kv_len_after, lk.max_slots,
                                    lw.is_dsa ? 0u : cfg_.sliding_window,
                                    lk.quant_q8, true, false, 0, attn_scale);
                bar(enc);

                ops_.mla_unembed_out(enc, buf_attn_lat_, lw.kv_b_bf16, buf_attn_out_,
                                     T, H, cfg_.qk_nope_head_dim, cfg_.v_head_dim, cfg_.kv_lora_rank, q_stride);
            }
            bar(enc);
            mark(prof_mla);

            ops_.sigmoid_gate_mul(enc, buf_attn_out_, buf_attn_gate_, buf_attn_out_, T * H * cfg_.v_head_dim);
            bar(enc);
            ops_.linear(enc, lw.o_proj, buf_attn_out_, 0, buf_o_out_, 0, T);
            bar(enc);
            ops_.rmsnorm(enc, buf_o_out_, 0, lw.post_proj_norm, 0, false, buf_o_out_, 0, T, D, cfg_.rms_norm_eps);
            bar(enc);
            ops_.ihc_post_add(enc, buf_hc_, buf_o_out_, buf_gpost_, T, D);
            bar(enc);
            mark(prof_ogate);

            // (D) iHC Pre-MLP Reduce + RMSNorm
            ops_.ihc_pre_norm(enc, buf_hc_, lw.hc_mlp_fn, lw.hc_mlp_base, lw.hc_mlp_scale,
                              lw.post_attn_norm, buf_u_, buf_gpost_, T, D,
                              cfg_.rms_norm_eps, cfg_.hc_eps, cfg_.hc_mag, cfg_.rms_norm_eps);
            bar(enc);
            mark(prof_ihc);

            // (E) Dense MLP (layer 0) OR LatentMoE (layers 1..41) — concurrent shared + routed!
            if (!lw.is_moe) {
                ops_.linear(enc, lw.dense_gate, buf_u_, 0, buf_dense_g_, 0, T);
                ops_.linear(enc, lw.dense_up,   buf_u_, 0, buf_dense_u_, 0, T);
                bar(enc);
                ops_.swiglu(enc, buf_dense_g_, buf_dense_u_, buf_dense_g_, T * cfg_.intermediate_size, 0, 0.0f);
                bar(enc);
                ops_.linear(enc, lw.dense_down, buf_dense_g_, 0, buf_o_out_, 0, T);
                bar(enc);
                ops_.rmsnorm(enc, buf_o_out_, 0, lw.post_fc2_norm, 0, false, buf_o_out_, 0, T, D, cfg_.rms_norm_eps);
                bar(enc);
                ops_.ihc_post_add(enc, buf_hc_, buf_o_out_, buf_gpost_, T, D);
                bar(enc);
                mark(prof_shared);
            } else {
                // Concurrent: router_gate + routed_down_proj + shared_gate + shared_up (all read buf_u_!)
                ops_.linear(enc, lw.router_gate, buf_u_, 0, buf_router_l_, 0, T);
                ops_.linear(enc, lw.routed_down_proj, buf_u_, 0, buf_z_lat_, 0, T);
                const QuantMatrix* sh_mats[2] = {&lw.shared_gate, &lw.shared_up};
                id<MTLBuffer>      sh_outs[2] = {buf_shared_g_, buf_shared_u_};
                ops_.linear_multi(enc, buf_u_, T, sh_mats, sh_outs, 2u);
                bar(enc);

                // Concurrent: router_topk + shared swiglu
                ops_.router_topk(enc, buf_router_l_, lw.router_bias, buf_exp_ids_, buf_exp_wts_,
                                 T, cfg_.n_routed_experts, cfg_.num_experts_per_tok,
                                 1, 1, cfg_.norm_topk_prob, cfg_.routed_scaling_factor);
                ops_.swiglu(enc, buf_shared_g_, buf_shared_u_, buf_shared_g_, T * cfg_.moe_intermediate_size, 0, 0.0f);
                bar(enc);
                mark(prof_router);

                // Concurrent: shared_down runs IN PARALLEL with jangt_moe (disjoint buffers!)
                ops_.linear(enc, lw.shared_down, buf_shared_g_, 0, buf_shared_out_, 0, T);
                if (!lw.experts_paged) {
                    if (lw.experts_split_jangt) {
                        ops_.jangt_moe(enc, lw.experts_gate, lw.experts_up, lw.experts_down,
                                       buf_z_lat_, buf_exp_ids_, buf_exp_wts_,
                                       buf_jt_xrg_, buf_jt_xru_, buf_jt_xrd_,
                                       buf_moe_h_, nil, nil, buf_moe_y_, buf_routed_lat_,
                                       T, cfg_.num_experts_per_tok, cfg_.swiglu_limit, opts_.use_fused_moe);
                    } else {
                        ops_.jangh3_moe(enc, lw.experts_gate_up, lw.experts_down,
                                        buf_z_lat_, buf_exp_ids_, buf_exp_wts_,
                                        buf_moe_h_, buf_moe_y_, buf_routed_lat_,
                                        T, cfg_.num_experts_per_tok, cfg_.swiglu_limit, opts_.use_fused_moe);
                    }
                } else {
                    bar(enc);
                    if (!forward_layer_moe_paged(cb, enc, lw, T, err)) return false;
                }
                bar(enc);
                mark(prof_moe);

                ops_.linear(enc, lw.routed_up_proj, buf_routed_lat_, 0, buf_routed_out_, 0, T);
                bar(enc);
                ops_.add_inplace(enc, buf_routed_out_, buf_shared_out_, T * D);
                bar(enc);
                ops_.rmsnorm(enc, buf_routed_out_, 0, lw.combine_output_norm, 0, false, buf_routed_out_, 0, T, D, cfg_.rms_norm_eps);
                bar(enc);
                ops_.ihc_post_add(enc, buf_hc_, buf_routed_out_, buf_gpost_, T, D);
                bar(enc);
                mark(prof_shared);
            }

            if (probe && (probe->capture_layers || probe->capture_router)) {
                flush_and_reopen();
                if (probe->capture_layers) {
                    const float* hc_last = (const float*)[buf_hc_ contents] + (size_t)(T - 1) * 4 * D;
                    double s2 = 0.0;
                    for (uint32_t d = 0; d < D; ++d) s2 += (double)hc_last[d] * (double)hc_last[d];
                    probe->layer_norm_l2[L] = (float)std::sqrt(s2);
                }
                if (probe->capture_router && lw.is_moe) {
                    const uint32_t* ids = (const uint32_t*)[buf_exp_ids_ contents] + (size_t)(T - 1) * cfg_.num_experts_per_tok;
                    const float*    wts = (const float*)[buf_exp_wts_ contents]    + (size_t)(T - 1) * cfg_.num_experts_per_tok;
                    probe->router_ids[L].assign(ids, ids + cfg_.num_experts_per_tok);
                    probe->router_wts[L].assign(wts, wts + cfg_.num_experts_per_tok);
                }
            }
        }

        // (F) Final hc_head collapse [T, 4, D] -> [T, D] + final RMSNorm + lm_head!
        ops_.ihc_head_collapse(enc, buf_hc_, hc_head_fn_, hc_head_base_, hc_head_scale_,
                               final_norm_, buf_final_h_, T, D,
                               cfg_.rms_norm_eps, cfg_.hc_eps, cfg_.rms_norm_eps);
        bar(enc);

        if (all_token_logits) {
            ops_.linear(enc, lm_head_, buf_final_h_, 0, buf_logits_, 0, T);
        } else {
            ops_.linear(enc, lm_head_, buf_final_h_, (uint64_t)(T - 1) * D * sizeof(float),
                        buf_logits_, 0, 1);
        }

        [enc endEncoding];
        double g_ms = 0.0;
        ctx_.commit_and_wait(cb, &g_ms);
        for (id<MTLCommandBuffer> pcb : in_flight_cbs) {
            ctx_.require_completed(pcb);
            if (pcb.GPUEndTime > pcb.GPUStartTime) gpu_ms_acc += (pcb.GPUEndTime - pcb.GPUStartTime) * 1000.0;
        }
        gpu_ms_acc += g_ms;
        if (do_prof) {
            prof_head += g_ms;
            fprintf(stderr, "[PROF T=%u] gpu_tot=%.2fms | eng=%.2f ihc=%.2f qkv=%.2f mla=%.2f ogate=%.2f router=%.2f moe=%.2f shared=%.2f head=%.2f | eng_wait=%.2fms\n",
                    T, gpu_ms_acc, prof_eng, prof_ihc, prof_qkv, prof_mla, prof_ogate, prof_router, prof_moe, prof_shared, prof_head, engram_wait_ms);
        }
    }

    state.seq_len = kv_len_after;
    state.token_history.insert(state.token_history.end(), token_ids, token_ids + T);
    state.last_hidden_pre_norm.resize(D);
    memcpy(state.last_hidden_pre_norm.data(),
           (const float*)[buf_final_h_ contents] + (size_t)(T - 1) * D,
           D * sizeof(float));
    if (all_token_logits) {
        state.last_batch_hiddens.resize((size_t)T * D);
        memcpy(state.last_batch_hiddens.data(), [buf_final_h_ contents], (size_t)T * D * sizeof(float));
    }

    size_t n_logits = all_token_logits ? ((size_t)T * cfg_.vocab_size) : (size_t)cfg_.vocab_size;
    out_logits.resize(n_logits);
    memcpy(out_logits.data(), [buf_logits_ contents], n_logits * sizeof(float));

    if (probe) {
        probe->last_logits.assign(out_logits.end() - cfg_.vocab_size, out_logits.end());
    }

    if (stats) {
        ExpertPagerStats p1 = pager_.enabled() ? pager_.snapshot_stats() : ExpertPagerStats{};
        stats->prefill_or_step_ms = now_ms() - t0;
        stats->gpu_ms = gpu_ms_acc;
        stats->engram_wait_ms = engram_wait_ms;
        stats->engram_ssd_bytes = eng_ssd;
        stats->engram_hits = eng_hits;
        stats->engram_misses = eng_miss;
        stats->pager_stall_ms = p1.stall_ms_total - p0.stall_ms_total;
        stats->pager_ssd_bytes = p1.ssd_bytes_read - p0.ssd_bytes_read;
        stats->pager_hits = (p1.demand_hits + p1.prefetch_hits) - (p0.demand_hits + p0.prefetch_hits);
        stats->pager_misses = p1.demand_misses - p0.demand_misses;
        stats->m3_dispatches = ctx_.counters.metal3_dispatches.load() - m3_0;
        stats->m4_nax_dispatches = (ctx_.counters.m4_nax_bf16_dispatches.load() + ctx_.counters.m4_nax_int8_dispatches.load()) - m4_0;
    }
    return true;
} catch (const MetalContext::ForwardError& ex) {
    err = ex.what();
    return false;
}

bool Hy41Model::forward_layer_moe_paged(__strong id<MTLCommandBuffer>& cb,
                                        __strong id<MTLComputeCommandEncoder>& enc,
                                        const Hy41LayerWeights& lw,
                                        uint32_t T,
                                        std::string& err) {
    [enc endEncoding];
    ctx_.commit_and_wait(cb);

    uint32_t K_top = cfg_.num_experts_per_tok;
    const uint32_t* ids = (const uint32_t*)[buf_exp_ids_ contents];

    // Causal next-layer prefetch based on each target layer's EWMA hotness (never alters routing!)
    if (opts_.expert_prefetch >= EXP_PREFETCH_L1) {
        pager_.observe_and_predict_next(lw.layer_idx, ids, T * K_top,
                                        cfg_.num_hidden_layers, pager_token_gen_, K_top);
    }

    std::vector<id<MTLBuffer>> proj_bufs;
    std::vector<uint32_t> remapped;
    if (!pager_.gather_layer_experts(lw.layer_idx, ids, T * K_top, proj_bufs, remapped, err)) {
        return false;
    }

    QuantMatrix tmp_gu, tmp_dn;
    if (affine_experts_) {
        uint32_t Eu = *std::max_element(remapped.begin(), remapped.end()) + 1u;
        tmp_gu = lw.experts_gate_up.staged_affine(proj_bufs, 0, Eu);
        tmp_dn = lw.experts_down.staged_affine(proj_bufs, 3, Eu);
    } else {
        tmp_gu.kind = QuantMatrix::JANGH3;
        tmp_gu.E = (uint32_t)([proj_bufs[1] length] / (2u * cfg_.moe_intermediate_size * 2u));
        tmp_gu.N = 2u * cfg_.moe_intermediate_size;
        tmp_gu.K = cfg_.routed_expert_hidden_size;
        tmp_gu.weight = proj_bufs[0];
        tmp_gu.scales = proj_bufs[1];

        tmp_dn.kind = QuantMatrix::JANGH3;
        tmp_dn.E = tmp_gu.E;
        tmp_dn.N = cfg_.routed_expert_hidden_size;
        tmp_dn.K = cfg_.moe_intermediate_size;
        tmp_dn.weight = proj_bufs[2];
        tmp_dn.scales = proj_bufs[3];
    }

    id<MTLBuffer> local_ids = ctx_.alloc_shared(remapped.size() * 4, remapped.data());

    cb = [ctx_.queue() commandBuffer];
    enc = [cb computeCommandEncoder];
    ops_.jangh3_moe(enc, tmp_gu, tmp_dn,
                    buf_z_lat_, local_ids, buf_exp_wts_,
                    buf_moe_h_, buf_moe_y_, buf_routed_lat_,
                    T, K_top, cfg_.swiglu_limit, opts_.use_fused_moe);
    return true;
}

bool Hy41Model::generate_step_dfly2(Hy41State& state,
                                    uint32_t last_token,
                                    std::vector<uint32_t>& out_tokens,
                                    Hy41StepStats* stats,
                                    std::string& err) {
    if (!dfly_drafter_ || !dfly_drafter_->is_loaded() || !opts_.use_dfly2) {
        std::vector<float> logits;
        if (!forward(state, &last_token, 1, logits, false, stats, nullptr, err)) return false;
        uint32_t next_tok = (uint32_t)(std::max_element(logits.begin(), logits.end()) - logits.begin());
        out_tokens = {next_tok};
        return true;
    }

    uint32_t K = std::min(std::max(1u, opts_.dfly_k), 7u);
    uint32_t D = cfg_.hidden_size;

    // 1. Zero-copy reference to target DSA KV layers [25, 29, 33, 37, 41]
    TargetKvRef tkv[5];
    for (int i = 0; i < 5; ++i) {
        const auto& lk = state.layer_kv[Hy4DFly2Drafter::TARGET_KV_LAYERS[i]];
        tkv[i].k_lat_bf16 = lk.ckv_bf16;
        tkv[i].k_lat_q8   = lk.ckv_q8;
        tkv[i].k_lat_sc   = lk.ckv_sc;
        tkv[i].k_pe_bf16  = lk.kpe_bf16;
        tkv[i].max_seq    = lk.max_slots;
        tkv[i].quant_q8   = lk.quant_q8;
    }

    if (state.last_hidden_pre_norm.size() != D) state.last_hidden_pre_norm.assign(D, 0.0f);
    memcpy([buf_dfly_h_ contents], state.last_hidden_pre_norm.data(), D * sizeof(float));

    // 2. Run 5-layer DFly2.1 drafter + rank-128 logit correction + confidence gating
    if (getenv("BE_SPEC_DBG")) { fprintf(stderr, "[HY41-SPEC] draft seq_len=%u last=%u K=%u\n", state.seq_len, last_token, K); fflush(stderr); }
    std::vector<int32_t> proposed;
    double draft_ms = 0.0;
    float conf_thr = 0.45f;
    if (const char* cs = std::getenv("BE_DFLY_CONF")) conf_thr = std::strtof(cs, nullptr);
    if (!dfly_drafter_->draft((int32_t)last_token, buf_dfly_h_, 0, tkv, state.seq_len,
                              K, conf_thr, proposed, draft_ms, err)) {
        return false;
    }
    if (getenv("BE_SPEC_DBG")) { fprintf(stderr, "[HY41-SPEC] drafted %zu in %.2fms -> verify\n", proposed.size(), draft_ms); fflush(stderr); }

    std::vector<uint32_t> draft_seq;
    draft_seq.reserve(proposed.size() + 1);
    draft_seq.push_back(last_token);
    for (int32_t t : proposed) draft_seq.push_back((uint32_t)t);
    uint32_t n_draft = (uint32_t)proposed.size();

    // 3. Single target verification forward pass (overwrites transient draft KV cleanly!)
    uint32_t pre_len = state.seq_len;
    std::vector<float> all_logits;
    if (!forward(state, draft_seq.data(), (uint32_t)draft_seq.size(), all_logits, true, stats, nullptr, err)) {
        return false;
    }

    // 4. Exact greedy verification + exact state + hidden rollback!
    out_tokens.clear();
    uint32_t accepted = 0;
    for (uint32_t i = 0; i < n_draft; ++i) {
        const float* lp = all_logits.data() + (size_t)i * cfg_.vocab_size;
        uint32_t target_tok = (uint32_t)(std::max_element(lp, lp + cfg_.vocab_size) - lp);
        out_tokens.push_back(target_tok);
        if (target_tok == draft_seq[i + 1]) {
            accepted++;
        } else {
            uint32_t keep_len = pre_len + i + 1;
            uint32_t to_trim = state.seq_len - keep_len;
            if (to_trim > 0) state.trim(to_trim);
            // Restore exact hidden state of slot `i` (the last accepted/verified token!)
            if (state.last_batch_hiddens.size() >= (size_t)(i + 1) * D) {
                memcpy(state.last_hidden_pre_norm.data(),
                       state.last_batch_hiddens.data() + (size_t)i * D,
                       D * sizeof(float));
            }
            if (stats) { stats->dfly_drafted = n_draft; stats->dfly_accepted = accepted; }
            return true;
        }
    }
    const float* lp_bonus = all_logits.data() + (size_t)n_draft * cfg_.vocab_size;
    uint32_t bonus_tok = (uint32_t)(std::max_element(lp_bonus, lp_bonus + cfg_.vocab_size) - lp_bonus);
    out_tokens.push_back(bonus_tok);
    if (stats) { stats->dfly_drafted = n_draft; stats->dfly_accepted = accepted; }
    return true;
}

} // namespace be

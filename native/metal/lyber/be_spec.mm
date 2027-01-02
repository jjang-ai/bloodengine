// BloodEngine Lyber Native Metal — Speculative Drafters (HY4.1 DFly2.1 + Ling-3.3 DSpark)

#include "be_spec.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace be {

static inline float bf16_u16_f32_s(uint16_t u) {
    uint32_t bits = uint32_t(u) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

static id<MTLBuffer> repo_load_mtl_s(MetalContext& ctx, SafetensorsRepo& st,
                                     const std::string& name, std::string& err) {
    const TensorInfo* ti = st.find(name);
    if (!ti) { err = "Spec missing tensor: " + name; return nil; }
    ti->consumed = true;
    id<MTLBuffer> buf = ctx.alloc_shared(std::max<size_t>(ti->nbytes, 16));
    if (!buf) { err = "Spec OOM alloc: " + name; return nil; }
    if (!st.read_tensor_bytes(*ti, [buf contents], 0, ti->nbytes, false, err)) return nil;
    return buf;
}

static bool repo_read_vec_s(SafetensorsRepo& st, const std::string& name,
                            std::vector<uint8_t>& out, std::string& err) {
    const TensorInfo* ti = st.find(name);
    if (!ti) { err = "Spec missing tensor: " + name; return false; }
    ti->consumed = true;
    out.resize(ti->nbytes);
    return st.read_tensor_bytes(*ti, out.data(), 0, ti->nbytes, false, err);
}

static bool load_qm_spec(MetalContext& ctx, SafetensorsRepo& st,
                         const std::string& pfx, QuantMatrix& out, std::string& err) {
    const TensorInfo* wm = st.find(pfx + ".weight");
    if (!wm) { err = "Spec missing tensor: " + pfx + ".weight"; return false; }
    out.weight = repo_load_mtl_s(ctx, st, pfx + ".weight", err);
    if (!out.weight) return false;
    const TensorInfo* sm = st.find(pfx + ".scales");
    if (sm) {
        out.kind = QuantMatrix::AFFINE_Q8;
        out.N = (uint32_t)wm->shape[0];
        out.K = (uint32_t)wm->shape[1] * 4u;
        out.group_size = (uint32_t)(out.K / sm->shape[1]);
        out.scales = repo_load_mtl_s(ctx, st, pfx + ".scales", err);
        out.biases = repo_load_mtl_s(ctx, st, pfx + ".biases", err);
        if (!out.scales || !out.biases) return false;
    } else {
        out.kind = QuantMatrix::BF16;
        out.N = (uint32_t)wm->shape[0];
        out.K = (uint32_t)wm->shape[1];
    }
    return true;
}

static bool load_jangt_spec(MetalContext& ctx, SafetensorsRepo& st,
                            const std::string& pfx, QuantMatrix& out, std::string& err) {
    return ctx.load_quant_matrix(st, pfx, out, false, err);
}

// ============================================================================
// 1. HY4.1 Inline DFly2.1 Drafter
// ============================================================================

Hy4DFly2Drafter::Hy4DFly2Drafter(MetalContext& ctx, Ops& ops) : ctx_(ctx), ops_(ops) {}

bool Hy4DFly2Drafter::load(SafetensorsRepo& st, const QuantMatrix& embed_tokens,
                           const QuantMatrix& lm_head, std::string& err) {
    if (!st.has("model.dfly_layers.0.input_layernorm.weight")) {
        err = "HY4.1 package does not contain model.dfly_layers.*";
        return false;
    }
    embed_tokens_ = &embed_tokens;
    lm_head_ = &lm_head;

    mtp_enorm_ = repo_load_mtl_s(ctx_, st, "model.dfly_layers.mtp_fusion.enorm.weight", err);
    mtp_hnorm_ = repo_load_mtl_s(ctx_, st, "model.dfly_layers.mtp_fusion.hnorm.weight", err);
    mtp_g0_    = repo_load_mtl_s(ctx_, st, "model.dfly_layers.mtp_fusion.gate", err);
    mtp_g1_    = repo_load_mtl_s(ctx_, st, "model.dfly_layers.mtp_fusion.gate1", err);
    mtp_g2_    = repo_load_mtl_s(ctx_, st, "model.dfly_layers.mtp_fusion.gate2", err);
    if (!mtp_enorm_ || !mtp_hnorm_ || !mtp_g0_ || !mtp_g1_ || !mtp_g2_) return false;
    if (!load_qm_spec(ctx_, st, "model.dfly_layers.mtp_fusion.eh_proj", mtp_eh_proj_, err)) return false;

    layers_.resize(NUM_LAYERS);
    for (uint32_t l = 0; l < NUM_LAYERS; ++l) {
        std::string lp = "model.dfly_layers." + std::to_string(l) + ".";
        auto& lw = layers_[l];
        lw.in_ln = repo_load_mtl_s(ctx_, st, lp + "input_layernorm.weight", err);
        lw.post_ln = repo_load_mtl_s(ctx_, st, lp + "post_attention_layernorm.weight", err);
        lw.post_proj_norm = repo_load_mtl_s(ctx_, st, lp + "self_attn.post_proj_norm.weight", err);
        lw.qa_ln = repo_load_mtl_s(ctx_, st, lp + "self_attn.q_a_layernorm.weight", err);
        lw.kva_ln = repo_load_mtl_s(ctx_, st, lp + "self_attn.kv_a_layernorm.weight", err);
        if (!lw.in_ln || !lw.post_ln || !lw.post_proj_norm || !lw.qa_ln || !lw.kva_ln) return false;

        // Sink param BF16 -> FP32 [32]
        std::vector<uint8_t> sb;
        if (!repo_read_vec_s(st, lp + "self_attn.learnable_sink_param", sb, err)) return false;
        lw.sink_f32 = ctx_.alloc_shared(H * sizeof(float));
        float* sf = (float*)[lw.sink_f32 contents];
        const uint16_t* su = reinterpret_cast<const uint16_t*>(sb.data());
        for (uint32_t h = 0; h < H; ++h) sf[h] = bf16_u16_f32_s(su[h]);

        if (!load_qm_spec(ctx_, st, lp + "self_attn.q_a_proj", lw.q_a, err)) return false;
        if (!load_qm_spec(ctx_, st, lp + "self_attn.q_b_proj", lw.q_b, err)) return false;
        if (!load_qm_spec(ctx_, st, lp + "self_attn.kv_a_proj_with_mqa", lw.kv_a, err)) return false;
        if (!load_qm_spec(ctx_, st, lp + "self_attn.linear_gate", lw.linear_gate, err)) return false;
        if (!load_qm_spec(ctx_, st, lp + "self_attn.o_proj", lw.o_proj, err)) return false;

        QuantMatrix kv_b_q;
        if (!load_qm_spec(ctx_, st, lp + "self_attn.kv_b_proj", kv_b_q, err)) return false;
        lw.kv_b_bf16 = ops_.materialize_bf16(kv_b_q, err);
        if (!lw.kv_b_bf16) return false;

        if (!load_qm_spec(ctx_, st, lp + "mlp.gate_proj", lw.gate_proj, err)) return false;
        if (!load_qm_spec(ctx_, st, lp + "mlp.up_proj", lw.up_proj, err)) return false;
        if (!load_qm_spec(ctx_, st, lp + "mlp.down_proj", lw.down_proj, err)) return false;
    }

    final_norm_ = repo_load_mtl_s(ctx_, st, "model.dfly_layers.final_norm.weight", err);
    if (!final_norm_) return false;

    lc_hnorm_ = repo_load_mtl_s(ctx_, st, "model.dfly_layers.logit_correction.hidden_norm.weight", err);
    lc_enorm_ = repo_load_mtl_s(ctx_, st, "model.dfly_layers.logit_correction.embed_norm.weight", err);
    if (!lc_hnorm_ || !lc_enorm_) return false;
    if (!load_qm_spec(ctx_, st, "model.dfly_layers.logit_correction.gate_proj", lc_gate_, err)) return false;
    if (!load_qm_spec(ctx_, st, "model.dfly_layers.logit_correction.up_proj", lc_up_, err)) return false;
    if (!load_qm_spec(ctx_, st, "model.dfly_layers.logit_correction.down_proj", lc_down_, err)) return false;
    lc_out_bf16_ = repo_load_mtl_s(ctx_, st, "model.dfly_layers.logit_correction.out_proj.weight", err);
    if (!lc_out_bf16_) return false;

    std::vector<uint8_t> ss_raw, cw_raw, cb_raw;
    if (!repo_read_vec_s(st, "model.dfly_layers.logit_correction.slot_scale", ss_raw, err)) return false;
    lc_slot_scale_.resize(7);
    for (int i = 0; i < 7; ++i) lc_slot_scale_[i] = bf16_u16_f32_s(((const uint16_t*)ss_raw.data())[i]);

    if (!repo_read_vec_s(st, "model.dfly_layers.confidence_head.proj.weight", cw_raw, err)) return false;
    if (!repo_read_vec_s(st, "model.dfly_layers.confidence_head.proj.bias", cb_raw, err)) return false;
    size_t cw_n = cw_raw.size() / 2;
    conf_w_.resize(cw_n);
    for (size_t i = 0; i < cw_n; ++i) conf_w_[i] = bf16_u16_f32_s(((const uint16_t*)cw_raw.data())[i]);
    conf_b_ = bf16_u16_f32_s(((const uint16_t*)cb_raw.data())[0]);

    // Allocate reusable block scratch (W = 8)
    uint32_t W = BLOCK_SIZE;
    tok_buf_    = ctx_.alloc_shared(W * 4);
    e_block_    = ctx_.alloc_shared(W * D * 4);
    h_rep_      = ctx_.alloc_shared(W * D * 4);
    e_norm_     = ctx_.alloc_shared(W * D * 4);
    h_norm_     = ctx_.alloc_shared(W * D * 4);
    eh_cat_     = ctx_.alloc_shared(W * 2 * D * 4);
    fused_      = ctx_.alloc_shared(W * D * 4);
    x_buf_      = ctx_.alloc_shared(W * D * 4);
    norm_buf_   = ctx_.alloc_shared(W * D * 4);
    qa_buf_     = ctx_.alloc_shared(W * Q_LORA * 4);
    q_buf_      = ctx_.alloc_shared(W * H * (NOPE + ROPE) * 4);
    q_abs_      = ctx_.alloc_shared(W * H * KV_LORA * 4);
    kva_buf_    = ctx_.alloc_shared(W * (KV_LORA + ROPE) * 4);
    ckv_buf_    = ctx_.alloc_shared(W * KV_LORA * 4);
    kpe_buf_    = ctx_.alloc_shared(W * ROPE * 4);
    attn_lat_   = ctx_.alloc_shared(W * H * KV_LORA * 4);
    attn_v_     = ctx_.alloc_shared(W * H * VDIM * 4);
    attn_gate_  = ctx_.alloc_shared(W * H * VDIM * 4);
    attn_out_   = ctx_.alloc_shared(W * D * 4);
    mlp_g_      = ctx_.alloc_shared(W * INTER * 4);
    mlp_u_      = ctx_.alloc_shared(W * INTER * 4);
    mlp_h_      = ctx_.alloc_shared(W * INTER * 4);
    h_final_    = ctx_.alloc_shared(W * D * 4);
    logits_buf_ = ctx_.alloc_shared(W * VOCAB * 4);

    lc_h_buf_   = ctx_.alloc_shared(D * 4);
    lc_e_buf_   = ctx_.alloc_shared(D * 4);
    lc_cat_     = ctx_.alloc_shared(2 * D * 4);
    lc_g_       = ctx_.alloc_shared(LC_INTER * 4);
    lc_u_       = ctx_.alloc_shared(LC_INTER * 4);
    lc_low_     = ctx_.alloc_shared(LC_RANK * 4);
    prev_tok_buf_ = ctx_.alloc_shared(4);
    prev_emb_buf_ = ctx_.alloc_shared(D * 4);

    loaded_ = true;
    return true;
}

bool Hy4DFly2Drafter::draft(int32_t anchor_tok,
                            id<MTLBuffer> anchor_hidden, uint64_t anchor_h_off,
                            const TargetKvRef target_kv[5], uint32_t ctx_len,
                            uint32_t max_draft, float conf_threshold,
                            std::vector<int32_t>& out_draft,
                            double& draft_ms, std::string& err) try {
    MetalContext::ForwardChecks checked(ctx_);
    if (!loaded_) { err = "Hy4DFly2Drafter not loaded"; return false; }
    out_draft.clear();
    if (max_draft == 0) { draft_ms = 0.0; return true; }
    if (max_draft > BLOCK_SIZE) max_draft = BLOCK_SIZE;
    // Hy4.1 DFly2.1 uses sample_from_anchor=True: W = max_draft ([anchor_tok, MASK*(W-1)]), slot_offset = 0!
    uint32_t W = max_draft;
    if (ctx_len + W >= target_kv[0].max_seq) { draft_ms = 0.0; return true; }

    auto t0 = std::chrono::steady_clock::now();

    // 1. Prepare block tokens [anchor_tok, MASK, MASK, ...] and slot-0 target post-norm hidden
    int32_t* tids = (int32_t*)[tok_buf_ contents];
    tids[0] = anchor_tok;
    for (uint32_t s = 1; s < W; ++s) tids[s] = (int32_t)MASK_TOKEN_ID;

    const float* ah = (const float*)((const uint8_t*)[anchor_hidden contents] + anchor_h_off);
    float* hr = (float*)[h_rep_ contents];
    std::memcpy(hr, ah, D * sizeof(float));

    // 2. Single command buffer for MTP fusion (slot 0 -> fuse012 into slots 0..2) + 5 DFly2 layers + base lm_head!
    id<MTLCommandBuffer> cb = [ctx_.queue() commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    ops_.embed(enc, *embed_tokens_, tok_buf_, 0, e_block_, 0, W);
    ops_.rmsnorm(enc, e_block_, 0, mtp_enorm_, 0, false, e_norm_, 0, 1, D, 1e-5f);
    ops_.rmsnorm(enc, h_rep_, 0, mtp_hnorm_, 0, false, h_norm_, 0, 1, D, 1e-5f);
    ops_.concat_last_dim(enc, e_norm_, h_norm_, nil, eh_cat_, 1, D, 2);
    ops_.linear(enc, mtp_eh_proj_, eh_cat_, 0, fused_, 0, 1, false, 16);
    ops_.hy4_dfly_fuse012(enc, e_block_, fused_, mtp_g0_, mtp_g1_, mtp_g2_, x_buf_, W, D);

    const float attn_scale = 1.0f / 16.0f;
    const float rope_theta = 10000000.0f; // rope_theta_dsa = 1e7!

    for (uint32_t l = 0; l < NUM_LAYERS; ++l) {
        auto& lw = layers_[l];
        const auto& tkv = target_kv[l];

        ops_.rmsnorm(enc, x_buf_, 0, lw.in_ln, 0, false, norm_buf_, 0, W, D, 1e-5f);

        // MLA Q path
        ops_.linear(enc, lw.q_a, norm_buf_, 0, qa_buf_, 0, W, false, 16);
        ops_.rmsnorm(enc, qa_buf_, 0, lw.qa_ln, 0, false, qa_buf_, 0, W, Q_LORA, 1e-5f);
        ops_.linear(enc, lw.q_b, qa_buf_, 0, q_buf_, 0, W, false, 16);
        ops_.rope_interleaved(enc, q_buf_, 0, W, H, NOPE + ROPE, NOPE, ROPE, ctx_len, rope_theta);

        // MLA KV path -> transiently append into target layer's KV cache at [ctx_len .. ctx_len+W-1]
        ops_.linear(enc, lw.kv_a, norm_buf_, 0, kva_buf_, 0, W, false, 16);
        ops_.split_2d(enc, kva_buf_, ckv_buf_, kpe_buf_, W, KV_LORA, ROPE);
        ops_.rmsnorm(enc, ckv_buf_, 0, lw.kva_ln, 0, false, ckv_buf_, 0, W, KV_LORA, 1e-5f);
        ops_.rope_interleaved(enc, kpe_buf_, 0, W, 1, ROPE, 0, ROPE, ctx_len, rope_theta);

        ops_.kv_cache_append(enc, ckv_buf_, kpe_buf_,
                             tkv.k_lat_bf16, tkv.k_lat_q8, tkv.k_lat_sc, tkv.k_pe_bf16,
                             W, KV_LORA, ROPE, ctx_len, tkv.max_seq, false, tkv.quant_q8);

        // Absorbed Flash-MLA causal over [0 .. ctx_len + W - 1]
        ops_.mla_absorb_q(enc, q_buf_, lw.kv_b_bf16, q_abs_, W, H, NOPE, VDIM, KV_LORA, NOPE + ROPE);
        ops_.mla_flash_attn(enc, q_abs_, q_buf_,
                            tkv.k_lat_bf16, tkv.k_lat_q8, tkv.k_lat_sc, tkv.k_pe_bf16,
                            lw.sink_f32, nil, attn_lat_,
                            W, H, KV_LORA, ROPE, NOPE + ROPE, NOPE,
                            ctx_len, ctx_len + W, tkv.max_seq, 0,
                            tkv.quant_q8, true, false, 0, attn_scale);
        ops_.mla_unembed_out(enc, attn_lat_, lw.kv_b_bf16, attn_v_, W, H, NOPE, VDIM, KV_LORA, NOPE + ROPE);

        // Attention output gate + o_proj + post_proj_norm + residual
        ops_.linear(enc, lw.linear_gate, norm_buf_, 0, attn_gate_, 0, W, false, 16);
        ops_.sigmoid_gate_mul(enc, attn_v_, attn_gate_, attn_v_, W * H * VDIM);
        ops_.linear(enc, lw.o_proj, attn_v_, 0, attn_out_, 0, W, false, 16);
        ops_.rmsnorm(enc, attn_out_, 0, lw.post_proj_norm, 0, false, attn_out_, 0, W, D, 1e-5f);
        ops_.add_inplace(enc, x_buf_, attn_out_, W * D);

        // Dense SwiGLU MLP
        ops_.rmsnorm(enc, x_buf_, 0, lw.post_ln, 0, false, norm_buf_, 0, W, D, 1e-5f);
        ops_.linear(enc, lw.gate_proj, norm_buf_, 0, mlp_g_, 0, W, false, 16);
        ops_.linear(enc, lw.up_proj, norm_buf_, 0, mlp_u_, 0, W, false, 16);
        ops_.swiglu(enc, mlp_g_, mlp_u_, mlp_h_, W * INTER, 0, 0.0f);
        ops_.linear(enc, lw.down_proj, mlp_h_, 0, x_buf_, 0, W, true, 16);
    }

    // Final norm on slots 0..W-1 -> base lm_head logits [W, VOCAB] (sample_from_anchor=True!)
    ops_.rmsnorm(enc, x_buf_, 0, final_norm_, 0, false, h_final_, 0, W, D, 1e-5f);
    ops_.linear(enc, *lm_head_, h_final_, 0, logits_buf_, 0, W, false, 16);

    [enc endEncoding];
    ctx_.commit_and_wait(cb);

    // 3. Sequential rank-128 logit correction + confidence gating over top-32 candidates per slot!
    const uint32_t TOPC = 32;
    const float* base_logits = (const float*)[logits_buf_ contents];
    const float* hf_ptr = (const float*)[h_final_ contents];
    const uint16_t* lcout_u16 = (const uint16_t*)[lc_out_bf16_ contents];
    int32_t prev_tok = anchor_tok;

    for (uint32_t slot = 0; slot < W; ++slot) {
        const float* row = base_logits + (size_t)slot * VOCAB;
        // Extract top-32 candidate indices from base logits
        std::pair<float, uint32_t> top[TOPC];
        for (uint32_t j = 0; j < TOPC; ++j) top[j] = {-1e30f, 0u};
        for (uint32_t v = 0; v < VOCAB; ++v) {
            float lv = row[v];
            if (lv > top[TOPC - 1].first) {
                uint32_t pos = TOPC - 1;
                while (pos > 0 && lv > top[pos - 1].first) {
                    top[pos] = top[pos - 1];
                    --pos;
                }
                top[pos] = {lv, v};
            }
        }

        // Compute low-rank [128] correction for (h_final[slot], embed(prev_tok))
        *(int32_t*)[prev_tok_buf_ contents] = prev_tok;
        id<MTLCommandBuffer> lcb = [ctx_.queue() commandBuffer];
        id<MTLComputeCommandEncoder> lenc = [lcb computeCommandEncoder];
        ops_.embed(lenc, *embed_tokens_, prev_tok_buf_, 0, prev_emb_buf_, 0, 1);
        ops_.rmsnorm(lenc, h_final_, (uint64_t)slot * D * 4, lc_hnorm_, 0, false, lc_h_buf_, 0, 1, D, 1e-5f);
        ops_.rmsnorm(lenc, prev_emb_buf_, 0, lc_enorm_, 0, false, lc_e_buf_, 0, 1, D, 1e-5f);
        ops_.concat_last_dim(lenc, lc_h_buf_, lc_e_buf_, nil, lc_cat_, 1, D, 2);
        ops_.linear(lenc, lc_gate_, lc_cat_, 0, lc_g_, 0, 1, false, 16);
        ops_.linear(lenc, lc_up_, lc_cat_, 0, lc_u_, 0, 1, false, 16);
        ops_.swiglu(lenc, lc_g_, lc_u_, lc_g_, LC_INTER, 0, 0.0f);
        ops_.linear(lenc, lc_down_, lc_g_, 0, lc_low_, 0, 1, false, 16);
        [lenc endEncoding];
        ctx_.commit_and_wait(lcb);

        float low[LC_RANK];
        float sscale = lc_slot_scale_[std::min<uint32_t>(slot, 6)];
        const float* lp = (const float*)[lc_low_ contents];
        for (uint32_t r = 0; r < LC_RANK; ++r) low[r] = lp[r] * sscale;

        // Confidence score: sigmoid(dot([h_final[slot], low], conf_w_) + conf_b_)
        if (conf_threshold > 0.0f && conf_w_.size() == D + LC_RANK) {
            const float* hs = hf_ptr + (size_t)slot * D;
            float acc = conf_b_;
            for (uint32_t i = 0; i < D; ++i) acc += hs[i] * conf_w_[i];
            for (uint32_t i = 0; i < LC_RANK; ++i) acc += low[i] * conf_w_[D + i];
            float conf = 1.0f / (1.0f + std::exp(-acc));
            if (slot > 0 && conf < conf_threshold) break;
        }

        // Rerank top-32 candidates with exact rank-128 delta!
        float best_val = -1e30f;
        uint32_t best_id = top[0].second;
        for (uint32_t j = 0; j < TOPC; ++j) {
            uint32_t vid = top[j].second;
            const uint16_t* wr = lcout_u16 + (size_t)vid * LC_RANK;
            float delta = 0.0f;
            for (uint32_t r = 0; r < LC_RANK; ++r) delta += bf16_u16_f32_s(wr[r]) * low[r];
            float total = top[j].first + delta;
            if (total > best_val) { best_val = total; best_id = vid; }
        }
        out_draft.push_back((int32_t)best_id);
        prev_tok = (int32_t)best_id;
    }

    draft_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    return true;
} catch (const MetalContext::ForwardError& ex) {
    err = ex.what();
    return false;
}

// ============================================================================
// 2. Ling-3.3 Bundled DSpark Drafter
// ============================================================================

Ling33DSparkDrafter::Ling33DSparkDrafter(MetalContext& ctx, Ops& ops) : ctx_(ctx), ops_(ops) {}

bool Ling33DSparkDrafter::load(const std::string& dspark_dir,
                               const QuantMatrix& word_embeddings,
                               const QuantMatrix& lm_head, std::string& err) {
    SafetensorsRepo st;
    if (!st.open_single_file(dspark_dir + "/dspark.safetensors", err)) return false;

    word_embeddings_ = &word_embeddings;
    lm_head_ = &lm_head;

    if (!load_qm_spec(ctx_, st, "dspark.target_proj", target_proj_, err)) return false;
    target_norm_ = repo_load_mtl_s(ctx_, st, "dspark.target_norm.weight", err);
    final_norm_  = repo_load_mtl_s(ctx_, st, "dspark.final_layernorm.weight", err);
    if (!target_norm_ || !final_norm_) return false;

    layers_.resize(NUM_LAYERS);
    for (uint32_t l = 0; l < NUM_LAYERS; ++l) {
        std::string lp = "dspark.layers." + std::to_string(l) + ".";
        auto& lw = layers_[l];
        lw.in_ln   = repo_load_mtl_s(ctx_, st, lp + "input_layernorm.weight", err);
        lw.post_ln = repo_load_mtl_s(ctx_, st, lp + "post_attention_layernorm.weight", err);
        lw.qa_ln   = repo_load_mtl_s(ctx_, st, lp + "attention.q_a_layernorm.weight", err);
        lw.kva_ln  = repo_load_mtl_s(ctx_, st, lp + "attention.kv_a_layernorm.weight", err);
        if (!lw.in_ln || !lw.post_ln || !lw.qa_ln || !lw.kva_ln) return false;

        if (!load_qm_spec(ctx_, st, lp + "attention.q_a_proj", lw.q_a, err)) return false;
        if (!load_qm_spec(ctx_, st, lp + "attention.q_b_proj", lw.q_b, err)) return false;
        if (!load_qm_spec(ctx_, st, lp + "attention.kv_a_proj_with_mqa", lw.kv_a, err)) return false;
        if (!load_qm_spec(ctx_, st, lp + "attention.g_proj", lw.g_proj, err)) return false;
        if (!load_qm_spec(ctx_, st, lp + "attention.dense", lw.o_proj, err)) return false;
        QuantMatrix kv_b_q;
        if (!load_qm_spec(ctx_, st, lp + "attention.kv_b_proj", kv_b_q, err)) return false;
        lw.kv_b_bf16 = ops_.materialize_bf16(kv_b_q, err);
        if (!lw.kv_b_bf16) return false;

        // MoE router + shared + 128 routed experts
        if (!load_qm_spec(ctx_, st, lp + "mlp.gate", lw.router_gate, err)) return false;
        lw.router_bias = repo_load_mtl_s(ctx_, st, lp + "mlp.gate.expert_bias", err);
        if (!lw.router_bias) return false;
        if (!load_qm_spec(ctx_, st, lp + "mlp.shared_experts.gate_proj", lw.sh_gate, err)) return false;
        if (!load_qm_spec(ctx_, st, lp + "mlp.shared_experts.up_proj", lw.sh_up, err)) return false;
        if (!load_qm_spec(ctx_, st, lp + "mlp.shared_experts.down_proj", lw.sh_down, err)) return false;
        if (st.has(lp + "mlp.experts.gate_proj.weight")) {
            if (!ctx_.load_affine_expert(st, lp + "mlp.experts.gate_proj", lw.exp_gate, NUM_EXP, EXP_INTER, D, err) ||
                !ctx_.load_affine_expert(st, lp + "mlp.experts.up_proj", lw.exp_up, NUM_EXP, EXP_INTER, D, err) ||
                !ctx_.load_affine_expert(st, lp + "mlp.experts.down_proj", lw.exp_down, NUM_EXP, D, EXP_INTER, err)) return false;
        } else {
            if (!load_jangt_spec(ctx_, st, lp + "mlp.experts.gate_proj", lw.exp_gate, err)) return false;
            if (!load_jangt_spec(ctx_, st, lp + "mlp.experts.up_proj", lw.exp_up, err)) return false;
            if (!load_jangt_spec(ctx_, st, lp + "mlp.experts.down_proj", lw.exp_down, err)) return false;
        }

        lw.k_lat_bf16 = ctx_.alloc_shared((size_t)MAX_CTX * KV_LORA * 2);
        lw.k_pe_bf16  = ctx_.alloc_shared((size_t)MAX_CTX * ROPE * 2);
    }

    markov_w1_bf16_ = repo_load_mtl_s(ctx_, st, "dspark.markov_head.markov_w1.weight", err);
    markov_w2_bf16_ = repo_load_mtl_s(ctx_, st, "dspark.markov_head.markov_w2.weight", err);
    if (!markov_w1_bf16_ || !markov_w2_bf16_) return false;

    std::vector<uint8_t> cw_raw, cb_raw;
    if (!repo_read_vec_s(st, "dspark.confidence_head.proj.weight", cw_raw, err)) return false;
    if (!repo_read_vec_s(st, "dspark.confidence_head.proj.bias", cb_raw, err)) return false;
    conf_w_.resize(cw_raw.size() / 2);
    for (size_t i = 0; i < conf_w_.size(); ++i) conf_w_[i] = bf16_u16_f32_s(((const uint16_t*)cw_raw.data())[i]);
    conf_b_ = bf16_u16_f32_s(((const uint16_t*)cb_raw.data())[0]);

    // Reusable scratch (up to chunk=64 for add_context, W=5 for draft)
    const uint32_t MAX_T = 64;
    cat_buf_       = ctx_.alloc_shared((size_t)MAX_T * 3 * D * 4);
    proj_buf_      = ctx_.alloc_shared((size_t)MAX_T * D * 4);
    tok_buf_       = ctx_.alloc_shared(BLOCK_SIZE * 4);
    x_buf_         = ctx_.alloc_shared((size_t)BLOCK_SIZE * D * 4);
    norm_buf_      = ctx_.alloc_shared((size_t)MAX_T * D * 4);
    pre_norm_h_    = ctx_.alloc_shared((size_t)BLOCK_SIZE * D * 4);
    post_norm_h_   = ctx_.alloc_shared((size_t)BLOCK_SIZE * D * 4);
    qa_buf_        = ctx_.alloc_shared((size_t)BLOCK_SIZE * Q_LORA * 4);
    q_buf_         = ctx_.alloc_shared((size_t)BLOCK_SIZE * H * (NOPE + ROPE) * 4);
    q_abs_         = ctx_.alloc_shared((size_t)BLOCK_SIZE * H * KV_LORA * 4);
    kva_buf_       = ctx_.alloc_shared((size_t)MAX_T * (KV_LORA + ROPE) * 4);
    ckv_buf_       = ctx_.alloc_shared((size_t)MAX_T * KV_LORA * 4);
    kpe_buf_       = ctx_.alloc_shared((size_t)MAX_T * ROPE * 4);
    attn_lat_      = ctx_.alloc_shared((size_t)BLOCK_SIZE * H * KV_LORA * 4);
    attn_v_        = ctx_.alloc_shared((size_t)BLOCK_SIZE * H * VDIM * 4);
    attn_g_        = ctx_.alloc_shared((size_t)BLOCK_SIZE * H * 4);
    attn_out_      = ctx_.alloc_shared((size_t)BLOCK_SIZE * D * 4);
    router_logits_ = ctx_.alloc_shared((size_t)BLOCK_SIZE * NUM_EXP * 4);
    router_ids_    = ctx_.alloc_shared((size_t)BLOCK_SIZE * TOP_K * 4);
    router_w_      = ctx_.alloc_shared((size_t)BLOCK_SIZE * TOP_K * 4);
    sh_g_          = ctx_.alloc_shared((size_t)BLOCK_SIZE * SH_INTER * 4);
    sh_u_          = ctx_.alloc_shared((size_t)BLOCK_SIZE * SH_INTER * 4);
    sh_h_          = ctx_.alloc_shared((size_t)BLOCK_SIZE * SH_INTER * 4);
    sh_y_          = ctx_.alloc_shared((size_t)BLOCK_SIZE * D * 4);
    xr_g_          = ctx_.alloc_shared((size_t)BLOCK_SIZE * TOP_K * D * 4);
    xr_u_          = ctx_.alloc_shared((size_t)BLOCK_SIZE * TOP_K * D * 4);
    xr_d_          = ctx_.alloc_shared((size_t)BLOCK_SIZE * TOP_K * EXP_INTER * 4);
    exp_h_         = ctx_.alloc_shared((size_t)BLOCK_SIZE * TOP_K * EXP_INTER * 4);
    exp_y_         = ctx_.alloc_shared((size_t)BLOCK_SIZE * D * 4);
    logits_buf_    = ctx_.alloc_shared((size_t)(BLOCK_SIZE - 1) * VOCAB * 4);

    ctx_len_ = 0;
    loaded_ = true;
    return true;
}

void Ling33DSparkDrafter::reset() { ctx_len_ = 0; }
void Ling33DSparkDrafter::trim_context(uint32_t new_ctx_len) {
    if (new_ctx_len <= ctx_len_) ctx_len_ = new_ctx_len;
}

bool Ling33DSparkDrafter::add_context(id<MTLBuffer> h55, id<MTLBuffer> h63, id<MTLBuffer> h71,
                                      uint32_t T, std::string& err) try {
    MetalContext::ForwardChecks checked(ctx_);
    if (!loaded_ || T == 0) return true;
    const float rope_theta = 20000000.0f;

    // Process in chunks of <= 64
    uint32_t done = 0;
    while (done < T) {
        uint32_t chunk = std::min<uint32_t>(64, T - done);
        // Copy slices into temporary offset if done > 0
        id<MTLCommandBuffer> cb = [ctx_.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        // If done == 0 we can concat directly; otherwise blit slice first
        if (done == 0) {
            ops_.concat_last_dim(enc, h55, h63, h71, cat_buf_, chunk, D, 3);
        } else {
            // Simple CPU slice into unified memory cat_buf_ (tiny for context chunks)
            [enc endEncoding];
            const float* p0 = (const float*)[h55 contents] + (size_t)done * D;
            const float* p1 = (const float*)[h63 contents] + (size_t)done * D;
            const float* p2 = (const float*)[h71 contents] + (size_t)done * D;
            float* cd = (float*)[cat_buf_ contents];
            for (uint32_t t = 0; t < chunk; ++t) {
                std::memcpy(cd + (size_t)t * 3 * D,         p0 + (size_t)t * D, D * 4);
                std::memcpy(cd + (size_t)t * 3 * D + D,     p1 + (size_t)t * D, D * 4);
                std::memcpy(cd + (size_t)t * 3 * D + 2 * D, p2 + (size_t)t * D, D * 4);
            }
            enc = [cb computeCommandEncoder];
        }

        ops_.linear(enc, target_proj_, cat_buf_, 0, proj_buf_, 0, chunk, false, 16);
        ops_.rmsnorm(enc, proj_buf_, 0, target_norm_, 0, false, proj_buf_, 0, chunk, D, 1e-6f);

        for (uint32_t l = 0; l < NUM_LAYERS; ++l) {
            auto& lw = layers_[l];
            ops_.linear(enc, lw.kv_a, proj_buf_, 0, kva_buf_, 0, chunk, false, 16);
            ops_.split_2d(enc, kva_buf_, ckv_buf_, kpe_buf_, chunk, KV_LORA, ROPE);
            ops_.rmsnorm(enc, ckv_buf_, 0, lw.kva_ln, 0, false, ckv_buf_, 0, chunk, KV_LORA, 1e-6f);
            ops_.rope_interleaved(enc, kpe_buf_, 0, chunk, 1, ROPE, 0, ROPE, ctx_len_, rope_theta);
            ops_.kv_cache_append(enc, ckv_buf_, kpe_buf_,
                                 lw.k_lat_bf16, nil, nil, lw.k_pe_bf16,
                                 chunk, KV_LORA, ROPE, ctx_len_, MAX_CTX, true /* ring! */, false);
        }
        [enc endEncoding];
        ctx_.commit_and_wait(cb);
        ctx_len_ += chunk;
        done += chunk;
    }
    return true;
} catch (const MetalContext::ForwardError& ex) {
    err = ex.what();
    return false;
}

bool Ling33DSparkDrafter::draft(int32_t anchor_tok, uint32_t max_draft, float conf_threshold,
                                std::vector<int32_t>& out_draft, double& draft_ms, std::string& err) try {
    MetalContext::ForwardChecks checked(ctx_);
    if (!loaded_) { err = "Ling33DSparkDrafter not loaded"; return false; }
    out_draft.clear();
    if (max_draft == 0) { draft_ms = 0.0; return true; }
    if (max_draft > BLOCK_SIZE - 1) max_draft = BLOCK_SIZE - 1;
    uint32_t W = max_draft + 1;

    auto t0 = std::chrono::steady_clock::now();

    int32_t* tids = (int32_t*)[tok_buf_ contents];
    tids[0] = anchor_tok;
    for (uint32_t s = 1; s < W; ++s) tids[s] = (int32_t)MASK_TOKEN_ID;

    const float attn_scale = 1.0f / std::sqrt((float)(NOPE + ROPE));
    const float rope_theta = 20000000.0f;

    id<MTLCommandBuffer> cb = [ctx_.queue() commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    ops_.embed(enc, *word_embeddings_, tok_buf_, 0, x_buf_, 0, W);

    for (uint32_t l = 0; l < NUM_LAYERS; ++l) {
        auto& lw = layers_[l];
        ops_.rmsnorm(enc, x_buf_, 0, lw.in_ln, 0, false, norm_buf_, 0, W, D, 1e-6f);

        // MLA Q
        ops_.linear(enc, lw.q_a, norm_buf_, 0, qa_buf_, 0, W, false, 16);
        ops_.rmsnorm(enc, qa_buf_, 0, lw.qa_ln, 0, false, qa_buf_, 0, W, Q_LORA, 1e-6f);
        ops_.linear(enc, lw.q_b, qa_buf_, 0, q_buf_, 0, W, false, 16);
        ops_.rope_interleaved(enc, q_buf_, 0, W, H, NOPE + ROPE, NOPE, ROPE, ctx_len_, rope_theta);

        // Transiently append block KV at [ctx_len_ .. ctx_len_ + W - 1] in the ring buffer
        ops_.linear(enc, lw.kv_a, norm_buf_, 0, kva_buf_, 0, W, false, 16);
        ops_.split_2d(enc, kva_buf_, ckv_buf_, kpe_buf_, W, KV_LORA, ROPE);
        ops_.rmsnorm(enc, ckv_buf_, 0, lw.kva_ln, 0, false, ckv_buf_, 0, W, KV_LORA, 1e-6f);
        ops_.rope_interleaved(enc, kpe_buf_, 0, W, 1, ROPE, 0, ROPE, ctx_len_, rope_theta);
        ops_.kv_cache_append(enc, ckv_buf_, kpe_buf_,
                             lw.k_lat_bf16, nil, nil, lw.k_pe_bf16,
                             W, KV_LORA, ROPE, ctx_len_, MAX_CTX, true, false);

        // Non-causal MLA with 2048 SWA window!
        ops_.mla_absorb_q(enc, q_buf_, lw.kv_b_bf16, q_abs_, W, H, NOPE, VDIM, KV_LORA, NOPE + ROPE);
        ops_.mla_flash_attn_noncausal(enc, q_abs_, q_buf_,
                                      lw.k_lat_bf16, nil, nil, lw.k_pe_bf16, attn_lat_,
                                      W, H, KV_LORA, ROPE, NOPE + ROPE, NOPE,
                                      ctx_len_, ctx_len_ + W, MAX_CTX, SWA_WINDOW,
                                      false, attn_scale);
        ops_.mla_unembed_out(enc, attn_lat_, lw.kv_b_bf16, attn_v_, W, H, NOPE, VDIM, KV_LORA, NOPE + ROPE);
        ops_.linear(enc, lw.g_proj, norm_buf_, 0, attn_g_, 0, W, false, 16);
        ops_.head_sigmoid_gate_mul(enc, attn_v_, attn_g_, attn_v_, W, H, VDIM);
        ops_.linear(enc, lw.o_proj, attn_v_, 0, x_buf_, 0, W, true, 16);

        // MoE (router + 1 shared + top-4 of 128 JANGT15 1.0-bit experts)
        ops_.rmsnorm(enc, x_buf_, 0, lw.post_ln, 0, false, norm_buf_, 0, W, D, 1e-6f);
        ops_.linear(enc, lw.router_gate, norm_buf_, 0, router_logits_, 0, W, false, 16);
        ops_.router_topk(enc, router_logits_, lw.router_bias, router_ids_, router_w_,
                         W, NUM_EXP, TOP_K, 8, 4, true, 2.5f);

        // Shared expert
        ops_.linear(enc, lw.sh_gate, norm_buf_, 0, sh_g_, 0, W, false, 16);
        ops_.linear(enc, lw.sh_up, norm_buf_, 0, sh_u_, 0, W, false, 16);
        ops_.swiglu(enc, sh_g_, sh_u_, sh_h_, W * SH_INTER, 0, 0.0f);
        ops_.linear(enc, lw.sh_down, sh_h_, 0, sh_y_, 0, W, false, 16);

        // Routed JANGT15 1.0-bit experts
        ops_.jangt_moe(enc, lw.exp_gate, lw.exp_up, lw.exp_down,
                       norm_buf_, router_ids_, router_w_,
                       xr_g_, xr_u_, xr_d_, exp_h_, nil, nil, nil, exp_y_,
                       W, TOP_K, 0.0f, true);

        ops_.add_inplace(enc, x_buf_, sh_y_, W * D);
        ops_.add_inplace(enc, x_buf_, exp_y_, W * D);
    }

    // Save pre-norm hidden (for confidence_head_pre_norm = true) + apply final_norm -> lm_head
    ops_.rmsnorm(enc, x_buf_, 0, final_norm_, 0, false, post_norm_h_, 0, W, D, 1e-6f);
    ops_.linear(enc, *lm_head_, post_norm_h_, 0, logits_buf_, 0, max_draft, false, 16);

    [enc endEncoding];
    ctx_.commit_and_wait(cb);

    // Sequential Markov chain + confidence head over top-32 candidates per slot!
    // Note: DSpark predicts positions 0..max_draft-1 directly from block positions 0..max_draft-1!
    const uint32_t TOPC = 32;
    const float* base_logits = (const float*)[logits_buf_ contents];
    const float* pre_h = (const float*)[x_buf_ contents];
    const uint16_t* w1_u16 = (const uint16_t*)[markov_w1_bf16_ contents];
    const uint16_t* w2_u16 = (const uint16_t*)[markov_w2_bf16_ contents];
    int32_t prev = anchor_tok;

    for (uint32_t i = 0; i < max_draft; ++i) {
        const float* row = base_logits + (size_t)i * VOCAB;
        std::pair<float, uint32_t> top[TOPC];
        for (uint32_t j = 0; j < TOPC; ++j) top[j] = {-1e30f, 0u};
        for (uint32_t v = 0; v < VOCAB; ++v) {
            float lv = row[v];
            if (lv > top[TOPC - 1].first) {
                uint32_t pos = TOPC - 1;
                while (pos > 0 && lv > top[pos - 1].first) {
                    top[pos] = top[pos - 1];
                    --pos;
                }
                top[pos] = {lv, v};
            }
        }

        float lat[MARKOV_RANK];
        const uint16_t* w1r = w1_u16 + (size_t)std::max(0, prev) * MARKOV_RANK;
        for (uint32_t r = 0; r < MARKOV_RANK; ++r) lat[r] = bf16_u16_f32_s(w1r[r]);

        // Confidence: sigmoid([pre_norm_h[i], lat] . conf_w + conf_b)
        if (conf_threshold > 0.0f && conf_w_.size() == D + MARKOV_RANK) {
            const float* hs = pre_h + (size_t)i * D;
            float acc = conf_b_;
            for (uint32_t d = 0; d < D; ++d) acc += hs[d] * conf_w_[d];
            for (uint32_t r = 0; r < MARKOV_RANK; ++r) acc += lat[r] * conf_w_[D + r];
            float conf = 1.0f / (1.0f + std::exp(-acc));
            if (i > 0 && conf < conf_threshold) break;
        }

        float best_val = -1e30f;
        uint32_t best_id = top[0].second;
        for (uint32_t j = 0; j < TOPC; ++j) {
            uint32_t vid = top[j].second;
            const uint16_t* w2r = w2_u16 + (size_t)vid * MARKOV_RANK;
            float mdelta = 0.0f;
            for (uint32_t r = 0; r < MARKOV_RANK; ++r) mdelta += bf16_u16_f32_s(w2r[r]) * lat[r];
            float total = top[j].first + mdelta;
            if (total > best_val) { best_val = total; best_id = vid; }
        }
        out_draft.push_back((int32_t)best_id);
        prev = (int32_t)best_id;
    }

    draft_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    return true;
} catch (const MetalContext::ForwardError& ex) {
    err = ex.what();
    return false;
}

} // namespace be

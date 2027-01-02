// BloodEngine Lyber Native Metal — Speculative Drafters:
//   1. HY4.1 Inline DFly2.1 (5 MLA+Dense layers sharing target KV [25,29,33,37,41], fuse012,
//      rank-128 logit correction + confidence gating)
//   2. Ling-3.3 Bundled DSpark (3 MLA+128-expert layers, 2048 SWA context,
//      target layers [55,63,71] projection, rank-256 Markov head + confidence gating)

#ifndef BLOODENGINE_SPEC_H
#define BLOODENGINE_SPEC_H

#include "be_metal_ctx.h"
#include "be_ops.h"
#include "be_safetensors.h"

#include <cstdint>
#include <string>
#include <vector>

namespace be {

struct SpecStats {
    uint64_t rounds = 0;
    uint64_t drafted_tokens = 0;
    uint64_t accepted_tokens = 0;
    uint64_t bonus_tokens = 0;
    uint64_t rollbacks = 0;
    double draft_ms = 0.0;
    double verify_ms = 0.0;
    double avg_accept_len() const {
        return rounds ? (double)(accepted_tokens + bonus_tokens) / (double)rounds : 0.0;
    }
    double accept_rate() const {
        return drafted_tokens ? (double)accepted_tokens / (double)drafted_tokens : 0.0;
    }
};

// Reference to a target layer's KV cache buffers for zero-copy DFly2 attention
struct TargetKvRef {
    id<MTLBuffer> k_lat_bf16 = nil;
    id<MTLBuffer> k_lat_q8 = nil;
    id<MTLBuffer> k_lat_sc = nil;
    id<MTLBuffer> k_pe_bf16 = nil;
    uint32_t max_seq = 0;
    bool quant_q8 = false;
};

// ============================================================================
// HY4.1 Inline DFly2.1 Drafter
// ============================================================================
class Hy4DFly2Drafter {
public:
    Hy4DFly2Drafter(MetalContext& ctx, Ops& ops);

    bool load(SafetensorsRepo& st, const QuantMatrix& embed_tokens,
              const QuantMatrix& lm_head, std::string& err);
    bool is_loaded() const { return loaded_; }

    static constexpr uint32_t NUM_LAYERS = 5;
    static constexpr uint32_t BLOCK_SIZE = 8;
    static constexpr uint32_t MASK_TOKEN_ID = 120009;
    static constexpr uint32_t TARGET_KV_LAYERS[5] = {25, 29, 33, 37, 41};

    // Propose up to max_draft (<= 7) tokens starting after `anchor_tok` given
    // `anchor_hidden` [D] (pre-final-norm hidden state from target layer 41)
    // and target layers [25,29,33,37,41] KV caches at logical length `ctx_len`.
    // Returns proposed tokens (1..max_draft) trimmed by confidence threshold.
    bool draft(int32_t anchor_tok,
               id<MTLBuffer> anchor_hidden, uint64_t anchor_h_off,
               const TargetKvRef target_kv[5], uint32_t ctx_len,
               uint32_t max_draft, float conf_threshold,
               std::vector<int32_t>& out_draft,
               double& draft_ms, std::string& err);

private:
    struct LayerW {
        id<MTLBuffer> in_ln = nil;
        id<MTLBuffer> post_ln = nil;
        id<MTLBuffer> post_proj_norm = nil;
        id<MTLBuffer> qa_ln = nil;
        id<MTLBuffer> kva_ln = nil;
        id<MTLBuffer> sink_f32 = nil;
        QuantMatrix q_a, q_b, kv_a, linear_gate, o_proj;
        id<MTLBuffer> kv_b_bf16 = nil;
        QuantMatrix gate_proj, up_proj, down_proj;
    };

    MetalContext& ctx_;
    Ops& ops_;
    bool loaded_ = false;

    const QuantMatrix* embed_tokens_ = nullptr;
    const QuantMatrix* lm_head_ = nullptr;

    static constexpr uint32_t D = 3072;
    static constexpr uint32_t INTER = 9216;
    static constexpr uint32_t H = 32;
    static constexpr uint32_t Q_LORA = 1024;
    static constexpr uint32_t KV_LORA = 512;
    static constexpr uint32_t NOPE = 192;
    static constexpr uint32_t ROPE = 64;
    static constexpr uint32_t VDIM = 256;
    static constexpr uint32_t LC_RANK = 128;
    static constexpr uint32_t LC_INTER = 3072;
    static constexpr uint32_t VOCAB = 120832;

    // MTP fusion (fuse012)
    id<MTLBuffer> mtp_enorm_ = nil, mtp_hnorm_ = nil;
    id<MTLBuffer> mtp_g0_ = nil, mtp_g1_ = nil, mtp_g2_ = nil;
    QuantMatrix mtp_eh_proj_; // [3072, 6144] BF16

    std::vector<LayerW> layers_;
    id<MTLBuffer> final_norm_ = nil;

    // Logit correction + confidence head
    id<MTLBuffer> lc_hnorm_ = nil, lc_enorm_ = nil;
    QuantMatrix lc_gate_, lc_up_, lc_down_;
    std::vector<float> lc_slot_scale_; // [7]
    id<MTLBuffer> lc_out_bf16_ = nil;  // [120832, 128] BF16 (read directly on CPU for top-K candidates!)
    std::vector<float> conf_w_;        // [3200]
    float conf_b_ = 0.0f;

    // Reusable scratch buffers
    id<MTLBuffer> tok_buf_ = nil;
    id<MTLBuffer> e_block_ = nil, h_rep_ = nil, e_norm_ = nil, h_norm_ = nil;
    id<MTLBuffer> eh_cat_ = nil, fused_ = nil, x_buf_ = nil, norm_buf_ = nil;
    id<MTLBuffer> qa_buf_ = nil, q_buf_ = nil, q_abs_ = nil;
    id<MTLBuffer> kva_buf_ = nil, ckv_buf_ = nil, kpe_buf_ = nil;
    id<MTLBuffer> attn_lat_ = nil, attn_v_ = nil, attn_gate_ = nil, attn_out_ = nil;
    id<MTLBuffer> mlp_g_ = nil, mlp_u_ = nil, mlp_h_ = nil;
    id<MTLBuffer> h_final_ = nil, logits_buf_ = nil;
    id<MTLBuffer> lc_h_buf_ = nil, lc_e_buf_ = nil, lc_cat_ = nil, lc_g_ = nil, lc_u_ = nil, lc_low_ = nil;
    id<MTLBuffer> prev_tok_buf_ = nil, prev_emb_buf_ = nil;
};

// ============================================================================
// Ling-3.3 Bundled DSpark Drafter (dspark/dspark.safetensors)
// ============================================================================
class Ling33DSparkDrafter {
public:
    Ling33DSparkDrafter(MetalContext& ctx, Ops& ops);

    bool load(const std::string& dspark_dir, const QuantMatrix& word_embeddings,
              const QuantMatrix& lm_head, std::string& err);
    bool is_loaded() const { return loaded_; }

    static constexpr uint32_t NUM_LAYERS = 3;
    static constexpr uint32_t BLOCK_SIZE = 5;
    static constexpr uint32_t MASK_TOKEN_ID = 156894;
    static constexpr uint32_t SWA_WINDOW = 2048;
    static constexpr uint32_t TARGET_LAYERS[3] = {55, 63, 71};

    void reset();
    void trim_context(uint32_t new_ctx_len);
    uint32_t ctx_len() const { return ctx_len_; }

    // Append `T` target hidden states (from layers 55, 63, 71) into DSpark's 3-layer KV context
    bool add_context(id<MTLBuffer> h55, id<MTLBuffer> h63, id<MTLBuffer> h71,
                     uint32_t T, std::string& err);

    // Propose up to max_draft (<= 4) tokens after `anchor_tok`
    bool draft(int32_t anchor_tok, uint32_t max_draft, float conf_threshold,
               std::vector<int32_t>& out_draft, double& draft_ms, std::string& err);

private:
    struct LayerW {
        id<MTLBuffer> in_ln = nil;
        id<MTLBuffer> post_ln = nil;
        id<MTLBuffer> qa_ln = nil;
        id<MTLBuffer> kva_ln = nil;
        QuantMatrix q_a, q_b, kv_a, g_proj, o_proj;
        id<MTLBuffer> kv_b_bf16 = nil;

        // 128-expert MoE + 1 shared expert
        QuantMatrix router_gate;
        id<MTLBuffer> router_bias = nil;
        QuantMatrix sh_gate, sh_up, sh_down;
        QuantMatrix exp_gate, exp_up, exp_down;

        // Persistent sliding-window MLA KV cache (ring of max_seq = 2560)
        id<MTLBuffer> k_lat_bf16 = nil;
        id<MTLBuffer> k_pe_bf16 = nil;
    };

    MetalContext& ctx_;
    Ops& ops_;
    bool loaded_ = false;

    const QuantMatrix* word_embeddings_ = nullptr;
    const QuantMatrix* lm_head_ = nullptr;

    static constexpr uint32_t D = 4096;
    static constexpr uint32_t H = 64;
    static constexpr uint32_t Q_LORA = 1536;
    static constexpr uint32_t KV_LORA = 512;
    static constexpr uint32_t NOPE = 128;
    static constexpr uint32_t ROPE = 64;
    static constexpr uint32_t VDIM = 128;
    static constexpr uint32_t NUM_EXP = 128;
    static constexpr uint32_t TOP_K = 4;
    static constexpr uint32_t EXP_INTER = 1280;
    static constexpr uint32_t SH_INTER = 1280;
    static constexpr uint32_t MARKOV_RANK = 256;
    static constexpr uint32_t VOCAB = 157184;
    static constexpr uint32_t MAX_CTX = 4096;

    uint32_t ctx_len_ = 0;

    QuantMatrix target_proj_;          // [4096, 12288] BF16
    id<MTLBuffer> target_norm_ = nil;  // [4096] BF16
    id<MTLBuffer> final_norm_ = nil;   // [4096] BF16
    std::vector<LayerW> layers_;

    // Markov head + confidence head (BF16 weights held on unified memory for O(K*256) CPU chain!)
    id<MTLBuffer> markov_w1_bf16_ = nil; // [157184, 256] BF16
    id<MTLBuffer> markov_w2_bf16_ = nil; // [157184, 256] BF16
    std::vector<float> conf_w_;          // [4352]
    float conf_b_ = 0.0f;

    // Reusable scratch
    id<MTLBuffer> cat_buf_ = nil, proj_buf_ = nil, tok_buf_ = nil;
    id<MTLBuffer> x_buf_ = nil, norm_buf_ = nil, pre_norm_h_ = nil, post_norm_h_ = nil;
    id<MTLBuffer> qa_buf_ = nil, q_buf_ = nil, q_abs_ = nil;
    id<MTLBuffer> kva_buf_ = nil, ckv_buf_ = nil, kpe_buf_ = nil;
    id<MTLBuffer> attn_lat_ = nil, attn_v_ = nil, attn_g_ = nil, attn_out_ = nil;
    id<MTLBuffer> router_logits_ = nil, router_ids_ = nil, router_w_ = nil;
    id<MTLBuffer> sh_g_ = nil, sh_u_ = nil, sh_h_ = nil, sh_y_ = nil;
    id<MTLBuffer> xr_g_ = nil, xr_u_ = nil, xr_d_ = nil, exp_h_ = nil, exp_y_ = nil;
    id<MTLBuffer> logits_buf_ = nil;
};

} // namespace be

#endif // BLOODENGINE_SPEC_H

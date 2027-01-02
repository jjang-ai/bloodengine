// BloodEngine — Native Metal Ling-3.3-Flash (BailingMoeV3-VL / JANGT15_128G or MLX Q4) Engine
// Complete 72-layer hybrid KDA + Gated Absorbed MLA + 512-expert MoE
// + bounded SSD expert pager + exact KDA/MLA state serialization & rollback + DSpark hooks.
#ifndef BLOODENGINE_LING33_H
#define BLOODENGINE_LING33_H

#import <Metal/Metal.h>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "be_expert_pager.h"
#include "be_metal_ctx.h"
#include "be_ops.h"
#include "be_safetensors.h"
#include "be_spec.h"
#include "be_vision.h"

namespace be {

struct Ling33Config {
    uint32_t num_hidden_layers = 72;
    uint32_t hidden_size = 4096;
    uint32_t intermediate_size = 10240;
    uint32_t moe_intermediate_size = 1280;
    uint32_t moe_shared_intermediate_size = 1280;
    uint32_t first_k_dense_replace = 4;
    uint32_t vocab_size = 157184;
    uint32_t num_experts = 512;
    uint32_t num_experts_per_tok = 8;
    uint32_t n_group = 8;
    uint32_t topk_group = 4;
    bool     norm_topk_prob = true;
    float    routed_scaling_factor = 2.5f;

    uint32_t num_attention_heads = 64;
    uint32_t head_dim = 128;
    uint32_t q_lora_rank = 1536;
    uint32_t kv_lora_rank = 512;
    uint32_t qk_nope_head_dim = 128;
    uint32_t qk_rope_head_dim = 64;
    uint32_t v_head_dim = 128;
    uint32_t short_conv_kernel_size = 4;
    float    rope_theta = 20000000.0f;
    float    rms_norm_eps = 1e-6f;
    float    kda_lower_bound = -5.0f;
    uint32_t eos_token_id = 156895;

    std::vector<bool>  is_mla_layer;
    std::vector<float> expert_swiglu_limit;
    std::vector<float> share_swiglu_limit;

    bool parse_from_json(const JsonVal& root, std::string& err);
};

struct Ling33RuntimeOptions {
    uint32_t max_seq = 8192;
    bool     kv_quant_q8 = true;
    bool     use_fused_moe = true;
    bool     use_nax = true;
    bool     force_metal3 = false;
    bool     use_dspark = false;
    uint32_t dspark_k = 4;

    // Constrained-memory SSD expert pager options (0 = fully resident in unified memory)
    uint64_t expert_budget_bytes = 0;
    ExpertPrefetchMode expert_prefetch_mode = EXP_PREFETCH_ADAPTIVE;
    ExpertIoBackend    expert_io_backend = EXP_IO_PREAD_NOCACHE;
    uint32_t expert_prefetch_horizon = 2;
    bool     load_nocache = false;
};

struct Ling33LayerWeights {
    uint32_t layer_idx = 0;
    bool     is_mla = false;
    bool     is_moe = false;
    float    expert_swiglu_lim = 0.0f;
    float    share_swiglu_lim = 0.0f;

    id<MTLBuffer> input_ln = nil;       // [4096] bf16
    id<MTLBuffer> post_attn_ln = nil;   // [4096] bf16

    // KDA linear-attention weights (63 layers)
    QuantMatrix q_proj, k_proj, v_proj, f_proj, g_proj, b_proj, o_proj;
    id<MTLBuffer> q_conv1d = nil;       // [8192, 4] bf16
    id<MTLBuffer> k_conv1d = nil;       // [8192, 4] bf16
    id<MTLBuffer> v_conv1d = nil;       // [8192, 4] bf16
    id<MTLBuffer> A_log = nil;          // [64] f32
    id<MTLBuffer> dt_bias = nil;        // [8192] f32
    id<MTLBuffer> o_norm = nil;         // [128] bf16

    // Gated MLA weights (9 layers: 7, 15, 23, 31, 39, 47, 55, 63, 71)
    QuantMatrix q_a_proj, q_b_proj, kv_a_proj, mla_g_proj, mla_dense;
    id<MTLBuffer> q_a_ln = nil;         // [1536] bf16
    id<MTLBuffer> kv_a_ln = nil;        // [512] bf16
    id<MTLBuffer> kv_b_bf16 = nil;      // [64, 256, 512] bf16

    // Dense MLP (layers 0..3)
    QuantMatrix mlp_gate, mlp_up, mlp_down;

    // MoE (layers 4..71)
    QuantMatrix router;                 // [512, 4096] f32
    id<MTLBuffer> router_bias = nil;    // [512] f32
    QuantMatrix shared_gate, shared_up, shared_down;
    QuantMatrix exp_gate, exp_up, exp_down; // JANGT15_128G (mixed K=1.0/1.5/2.0) or MLX Q4
    bool experts_paged = false;
};

struct Ling33LayerState {
    bool is_mla = false;
    // KDA recurrent + causal conv state (exact 4.09 MB/layer)
    id<MTLBuffer> conv_q = nil;  // [3, 8192] f32
    id<MTLBuffer> conv_k = nil;  // [3, 8192] f32
    id<MTLBuffer> conv_v = nil;  // [3, 8192] f32
    id<MTLBuffer> S = nil;       // [64, 128, 128] f32

    // Optional speculative verification snapshots for O(1) exact rollback
    id<MTLBuffer> snap_conv_q = nil;
    id<MTLBuffer> snap_conv_k = nil;
    id<MTLBuffer> snap_conv_v = nil;
    id<MTLBuffer> snap_S = nil;
    uint32_t      snap_len = 0;

    // MLA absorbed KV cache
    id<MTLBuffer> ckv = nil;
    id<MTLBuffer> ckv_sc = nil;
    id<MTLBuffer> kpe = nil;
    uint32_t      max_seq = 0;
    uint32_t      seq_len = 0;
    bool          quant_q8 = true;
};

struct Ling33State {
    std::vector<Ling33LayerState> layers;
    uint32_t position = 0;
    std::vector<uint32_t> token_history;

    void reset();
    bool clone_from(MetalContext& ctx, const Ling33State& src);
    bool rollback_speculative(uint32_t keep_count, MetalContext* ctx = nullptr);
    std::vector<uint8_t> serialize_to_bytes() const;
    bool deserialize_from_bytes(MetalContext& ctx, const uint8_t* data, size_t nbytes, std::string& err);
};

struct Ling33StepStats {
    double wall_ms = 0.0;
    double gpu_ms = 0.0;
    double pager_stall_ms = 0.0;
    uint64_t pager_ssd_bytes = 0;
    uint64_t m3_dispatches = 0;
    uint64_t m4_nax_dispatches = 0;
};

class Ling33Model {
public:
    Ling33Model(MetalContext& ctx, Ops& ops);
    ~Ling33Model();

    bool load(const std::string& model_dir, const Ling33RuntimeOptions& opts, std::string& err);
    bool init_state(Ling33State& st, uint32_t max_seq = 0);

    bool forward_tokens(const uint32_t* token_ids, uint32_t T,
                        Ling33State& state,
                        std::vector<float>* out_last_logits,
                        uint32_t* out_argmax,
                        Ling33StepStats* stats,
                        std::string& err,
                        bool save_kda_snaps = false,
                        const float* override_embeds_f32 = nullptr,
                        bool return_all_logits = false,
                        std::vector<float>* out_all_logits = nullptr);

    bool uses_affine_experts() const { return affine_experts_; }
    std::string affine_label() const {
        unsigned mask=0;
        for (const auto& l : layers_) {
            for (auto q : {&l.exp_gate, &l.exp_up, &l.exp_down}) {
                if (q->kind == QuantMatrix::NONE) continue;
                if (!q->is_affine_lowbit() || q->group_size!=64 || q->bits<2 || q->bits>4) return "invalid_affine";
                mask |= 1u << q->bits;
            }
        }
        if (!mask) return "invalid_affine";
        std::string label="mlx_affine_q";
        for (unsigned n=2;n<=4;++n) if (mask & (1u<<n)) label+=std::to_string(n);
        return label+"_g64";
    }
    const Ling33Config& cfg() const { return cfg_; }
    const Ling33RuntimeOptions& opts() const { return opts_; }
    MetalContext& ctx() { return ctx_; }
    Ops& ops() { return ops_; }
    const SafetensorsRepo& repo() const { return repo_; }
    uint64_t resident_bytes() const { return resident_bytes_; }
    ExpertPager* pager() { return pager_.get(); }

    bool load_vision(std::string& err);
    Ling33VisionTower* vision() { return vision_.get(); }
    bool load_dspark(std::string& err);
    Ling33DSparkDrafter* dspark() { return dspark_.get(); }
    bool dspark_loaded() const { return dspark_ && dspark_->is_loaded(); }
    bool dspark_seed_last(uint32_t count, std::string& err);
    bool generate_step_dspark(Ling33State& state,
                              uint32_t last_token,
                              std::vector<uint32_t>& out_tokens,
                              Ling33StepStats* stats,
                              uint32_t* out_drafted,
                              uint32_t* out_accepted,
                              std::string& err);

private:
    bool ensure_scratch(uint32_t T);

    MetalContext& ctx_;
    Ops& ops_;
    SafetensorsRepo repo_;
    Ling33Config cfg_;
    Ling33RuntimeOptions opts_;
    std::string model_dir_;

    QuantMatrix embed_tokens_;
    id<MTLBuffer> final_norm_ = nil;
    QuantMatrix lm_head_;
    id<MTLBuffer> zero_sinks_ = nil;
    bool affine_experts_ = false;
    std::vector<Ling33LayerWeights> layers_;

    std::unique_ptr<Ling33VisionTower> vision_;
    std::unique_ptr<Ling33DSparkDrafter> dspark_;
    id<MTLBuffer> buf_h55_ = nil;
    id<MTLBuffer> buf_h63_ = nil;
    id<MTLBuffer> buf_h71_ = nil;
    uint32_t last_captured_T_ = 0;

    std::unique_ptr<ExpertPager> pager_;
    uint64_t pager_token_gen_ = 0;
    uint64_t resident_bytes_ = 0;

    // Reusable scratch buffers
    uint32_t scratch_T_ = 0;
    id<MTLBuffer> buf_toks_ = nil;
    id<MTLBuffer> buf_x_ = nil;        // [T, 4096]
    id<MTLBuffer> buf_norm_ = nil;     // [T, 4096]
    id<MTLBuffer> buf_q_ = nil;        // [T, 12288] (8192 KDA or 12288 MLA q_b)
    id<MTLBuffer> buf_k_ = nil;        // [T, 8192]
    id<MTLBuffer> buf_v_ = nil;        // [T, 8192]
    id<MTLBuffer> buf_f_ = nil;        // [T, 8192]
    id<MTLBuffer> buf_g_ = nil;        // [T, 8192]
    id<MTLBuffer> buf_b_ = nil;        // [T, 64]
    id<MTLBuffer> buf_qc_ = nil;       // [T, 8192] post-conv q
    id<MTLBuffer> buf_kc_ = nil;       // [T, 8192] post-conv k
    id<MTLBuffer> buf_vc_ = nil;       // [T, 8192] post-conv v
    id<MTLBuffer> buf_kda_y_ = nil;    // [T, 8192]
    id<MTLBuffer> buf_kda_o_ = nil;    // [T, 8192]
    id<MTLBuffer> buf_tmp_ = nil;      // [T, 4096]
    // MLA scratch
    id<MTLBuffer> buf_q_a_ = nil;      // [T, 1536]
    id<MTLBuffer> buf_kv_a_ = nil;     // [T, 576]
    id<MTLBuffer> buf_c_kv_ = nil;     // [T, 512]
    id<MTLBuffer> buf_k_pe_ = nil;     // [T, 64]
    id<MTLBuffer> buf_q_abs_ = nil;    // [T, 64, 512]
    id<MTLBuffer> buf_attn_lat_ = nil; // [T, 64, 512]
    id<MTLBuffer> buf_mla_out_ = nil;  // [T, 8192]
    // MLP / MoE scratch
    id<MTLBuffer> buf_mlp_g_ = nil;    // [T, 10240]
    id<MTLBuffer> buf_mlp_u_ = nil;    // [T, 10240]
    id<MTLBuffer> buf_r_logits_ = nil; // [T, 512]
    id<MTLBuffer> buf_r_ids_ = nil;    // [T, 8]
    id<MTLBuffer> buf_r_wts_ = nil;    // [T, 8]
    id<MTLBuffer> buf_xr_g_ = nil;     // [T*8, 4096]
    id<MTLBuffer> buf_xr_u_ = nil;     // [T*8, 4096]
    id<MTLBuffer> buf_xr_d_ = nil;     // [T*8, 1280]
    id<MTLBuffer> buf_moe_h_ = nil;    // [T*8, 1280]
    id<MTLBuffer> buf_moe_g_ = nil;    // [T*8, 1280]
    id<MTLBuffer> buf_moe_u_ = nil;    // [T*8, 1280]
    id<MTLBuffer> buf_moe_d_ = nil;    // [T*8, 4096]
    id<MTLBuffer> buf_moe_y_ = nil;    // [T, 4096]
    // Output
    id<MTLBuffer> buf_logits_ = nil;   // [T, vocab] (or [1, vocab])
    id<MTLBuffer> buf_arg_id_ = nil;
    id<MTLBuffer> buf_arg_val_ = nil;
    uint32_t logits_cap_T_ = 0;
};

} // namespace be

#endif // BLOODENGINE_LING33_H

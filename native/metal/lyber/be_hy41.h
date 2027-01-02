#ifndef BLOODENGINE_HY41_H
#define BLOODENGINE_HY41_H

#include "be_engram.h"
#include "be_expert_pager.h"
#include "be_metal_ctx.h"
#include "be_ops.h"
#include "be_safetensors.h"
#include "be_spec.h"
#include "be_vision.h"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace be {

struct Hy41Config {
    uint32_t vocab_size = 120832;
    uint32_t hidden_size = 3072;
    uint32_t num_hidden_layers = 42;
    uint32_t num_attention_heads = 32;      // DSA
    uint32_t swa_num_attention_heads = 64;  // SWA
    uint32_t q_lora_rank = 1024;
    uint32_t kv_lora_rank = 512;
    uint32_t qk_nope_head_dim = 192;
    uint32_t qk_rope_head_dim = 64;
    uint32_t v_head_dim = 256;
    uint32_t sliding_window = 512;
    float    rope_theta_dsa = 1e7f;
    float    rope_theta_swa = 1e5f;
    float    rms_norm_eps = 1e-6f;
    float    hc_eps = 1e-6f;
    float    hc_mag = 2.0f;
    uint32_t hc_mult = 4;

    uint32_t intermediate_size = 13824;           // Layer 0 dense MLP
    uint32_t moe_intermediate_size = 1536;
    uint32_t routed_expert_hidden_size = 1536;
    uint32_t n_routed_experts = 512;
    uint32_t num_experts_per_tok = 16;
    float    routed_scaling_factor = 3.998f;
    bool     norm_topk_prob = true;
    float    swiglu_limit = 10.0f;

    uint32_t pad_token_id = 120002;
    uint32_t eos_token_id = 120020;
    uint32_t image_token_id = 120120;
    uint32_t video_token_id = 120124;

    // DSA layers (12 full attention layers; others are SWA)
    std::vector<bool> is_dsa_layer;
    // Compressed Indexer params (active on DSA layers when kv_len > candidate_topk)
    uint32_t index_n_heads = 64;
    uint32_t index_head_dim = 128;
    uint32_t idx_compress_ratio = 4;
    uint32_t idx_group_topk = 512;
    uint32_t idx_candidate_topk = 2048;

    // DFly2 inline drafter config
    bool     has_dfly2 = false;
    uint32_t dfly_num_layers = 5;
    uint32_t dfly_num_heads = 32;
    uint32_t dfly_num_kv_heads = 8;
    uint32_t dfly_head_dim = 128;
    uint32_t dfly_intermediate = 9216;
    uint32_t dfly_draft_steps = 5;
    float    dfly_rope_theta = 1e6f;
    float    dfly_conf_thresh = 0.0f;
};

struct Hy41Options {
    uint32_t max_seq_len = 36864;       // Supports 32K + generation headroom
    bool     kv_quant_q8 = true;        // Q8 latent KV cache for DSA layers
    bool     use_fused_moe = true;      // Switchable unfused reference for ablations
    bool     use_nax = true;            // M5 Metal 4 NAX tensor ops (auto-disabled if unsupported)
    bool     force_metal3 = false;      // Force portable Metal 3.2 path (M1-M4 compatibility test)
    bool     engram_async = true;       // Async background SSD Engram prefetch
    bool     engram_nocache = false;        // switchable via --engram-nocache for strict cold-SSD benchmarks     // F_NOCACHE direct SSD reads for 118 GiB Engram
    bool     use_dfly2 = false;         // Enable DFly2 speculative decode
    uint32_t dfly_k = 5;                // Speculative draft depth (1..6)
    bool     use_compressed_indexer = true; // Active when DSA kv_len > 2048

    // Constrained-memory SSD expert pager settings (0 = fully resident!)
    uint64_t expert_budget_bytes = 0;
    ExpertPrefetchMode expert_prefetch = EXP_PREFETCH_ADAPTIVE;
    ExpertIoBackend expert_io = EXP_IO_PREAD_NOCACHE;
};

struct Hy41LayerWeights {
    uint32_t layer_idx = 0;
    bool     is_dsa = false;
    bool     is_moe = false;
    uint32_t n_heads = 32;

    // 4-stream iHC pre-attention & pre-MLP
    id<MTLBuffer> hc_attn_fn = nil;    // [8, 12288] f32
    id<MTLBuffer> hc_attn_base = nil;  // [8] f32
    id<MTLBuffer> hc_attn_scale = nil; // [2] f32
    id<MTLBuffer> input_layernorm = nil; // [3072] bf16

    id<MTLBuffer> hc_mlp_fn = nil;     // [8, 12288] f32
    id<MTLBuffer> hc_mlp_base = nil;   // [8] f32
    id<MTLBuffer> hc_mlp_scale = nil;  // [2] f32
    id<MTLBuffer> post_attn_norm = nil;  // [3072] bf16

    // Gated MLA Attention
    QuantMatrix   q_a_proj;
    id<MTLBuffer> q_a_layernorm = nil;
    QuantMatrix   q_b_proj;
    QuantMatrix   kv_a_proj_with_mqa;
    id<MTLBuffer> kv_a_layernorm = nil;
    id<MTLBuffer> kv_b_bf16 = nil;     // [H, 192+256, 512] materialized BF16 for absorbed MLA!
    QuantMatrix   linear_gate;
    QuantMatrix   o_proj;
    id<MTLBuffer> post_proj_norm = nil;
    id<MTLBuffer> learnable_sink_param = nil; // [H] f32

    // Dense MLP (layer 0)
    QuantMatrix   dense_gate;
    QuantMatrix   dense_up;
    QuantMatrix   dense_down;
    id<MTLBuffer> post_fc2_norm = nil;

    // LatentMoE (layers 1..41)
    QuantMatrix   router_gate;
    id<MTLBuffer> router_bias = nil;   // [512] f32
    QuantMatrix   routed_down_proj;    // [1536, 3072]
    QuantMatrix   routed_up_proj;      // [3072, 1536]
    QuantMatrix   shared_gate;
    QuantMatrix   shared_up;
    QuantMatrix   shared_down;
    id<MTLBuffer> combine_output_norm = nil;

    // Routed JANGH3, MLX Q4, or split JANGHT (JANGT gate/up + JANGH3/JANGT down) experts
    QuantMatrix   experts_gate_up;     // [512, 3072, 1536] (fused JANGH3/MLX4)
    QuantMatrix   experts_gate;        // [512, 1536, 1536] (split JANGT/JANGHT)
    QuantMatrix   experts_up;          // [512, 1536, 1536] (split JANGT/JANGHT)
    QuantMatrix   experts_down;        // [512, 1536, 1536] (JANGH3, JANGT, or MLX4)
    bool          experts_split_jangt = false;
    bool          experts_paged = false;
};

// DFly2 inline speculative drafter weights (5 GQA transformer layers + MTP fusion + rank-128 logit corr)
struct Hy41DFlyLayerWeights {
    id<MTLBuffer> input_norm = nil;
    id<MTLBuffer> post_attn_norm = nil;
    QuantMatrix   q_proj, k_proj, v_proj, o_proj;
    id<MTLBuffer> q_norm = nil, k_norm = nil;
    QuantMatrix   gate_proj, up_proj, down_proj;
};

struct Hy41DFlyWeights {
    bool loaded = false;
    id<MTLBuffer> enorm = nil, hnorm = nil;
    QuantMatrix   eh_proj; // [3072, 6144]
    id<MTLBuffer> gate = nil, gate1 = nil, gate2 = nil;
    std::vector<Hy41DFlyLayerWeights> layers;
    id<MTLBuffer> final_norm = nil;
    // Logit correction
    id<MTLBuffer> lc_embed_norm = nil, lc_hidden_norm = nil, lc_slot_scale = nil;
    QuantMatrix   lc_gate, lc_up, lc_down, lc_out;
    // Confidence head
    QuantMatrix   conf_proj;
};

// Per-session mutable inference state (supports snapshot/restore/rollback!)
struct Hy41LayerKV {
    id<MTLBuffer> ckv_bf16 = nil; // [max_slots, 512] bf16 (if !q8)
    id<MTLBuffer> ckv_q8   = nil; // [max_slots, 512] int8 (if q8)
    id<MTLBuffer> ckv_sc   = nil; // [max_slots] f32 (if q8)
    id<MTLBuffer> kpe_bf16 = nil; // [max_slots, 64] bf16
    uint32_t max_slots = 0;
    bool is_ring = false;
    bool quant_q8 = false;
};

struct Hy41DFlyKV {
    id<MTLBuffer> k_bf16 = nil; // [max_seq, kv_heads * head_dim] bf16
    id<MTLBuffer> v_bf16 = nil;
};

struct Hy41State {
    uint32_t seq_len = 0;
    uint32_t max_seq = 0;
    bool     kv_quant_q8 = true;
    std::vector<int64_t> engram_tail; // length 2
    std::vector<Hy41LayerKV> layer_kv;
    std::vector<Hy41DFlyKV>  dfly_kv;
    uint32_t dfly_seq_len = 0;

    // Last hidden state [3072] f32 (post-hc_head + final_norm) for DFly2 seeding
    std::vector<float> last_hidden_pre_norm;
    std::vector<float> last_batch_hiddens; // [T * 3072] when all_token_logits=true for exact DFly2 rollback
    std::vector<uint32_t> token_history;

    void reset();
    void trim(uint32_t n_tokens); // Exact rollback for speculative verification!
    // Export/import complete KV + Engram + DFly state to raw byte blob for SSD prefix caching!
    bool serialize(std::vector<uint8_t>& out, std::string& err) const;
    bool deserialize(const uint8_t* data, size_t nbytes, std::string& err);
};

struct Hy41DebugProbe {
    bool capture_layers = false;
    bool capture_router = false;
    std::vector<float> layer_norm_l2;        // L2 norm of post-layer stream-0 last token
    std::vector<std::vector<uint32_t>> router_ids;   // [42][16] last token
    std::vector<std::vector<float>>    router_wts;   // [42][16] last token
    std::vector<float> last_logits;          // [vocab_size]
};

struct Hy41StepStats {
    double prefill_or_step_ms = 0.0;
    double gpu_ms = 0.0;
    double engram_wait_ms = 0.0;
    uint64_t engram_ssd_bytes = 0;
    uint64_t engram_hits = 0;
    uint64_t engram_misses = 0;
    double pager_stall_ms = 0.0;
    uint64_t pager_ssd_bytes = 0;
    uint64_t pager_hits = 0;
    uint64_t pager_misses = 0;
    uint64_t m3_dispatches = 0;
    uint64_t m4_nax_dispatches = 0;
    uint32_t dfly_drafted = 0;
    uint32_t dfly_accepted = 0;
};

class Hy41Model {
public:
    Hy41Model() = default;
    ~Hy41Model();

    bool load(const std::string& model_dir,
              const Hy41Options& opts,
              std::string& err);

    std::unique_ptr<Hy41State> create_state(uint32_t max_seq = 0) const;

    // Forward `T` tokens through all 42 layers, updating `state` and writing final-token logits [vocab_size]
    // (or all T tokens' logits if `all_token_logits` is true — needed for speculative verify & PPL!).
    bool forward(Hy41State& state,
                 const uint32_t* token_ids,
                 uint32_t T,
                 std::vector<float>& out_logits,
                 bool all_token_logits,
                 Hy41StepStats* stats,
                 Hy41DebugProbe* probe,
                 std::string& err,
                 const float* override_embeds_f32 = nullptr); // For multimodal vision injection!

    // Greedy / Top-P autoregressive step (with optional DFly2 speculative decode!)
    bool generate_step_dfly2(Hy41State& state,
                             uint32_t last_token,
                             std::vector<uint32_t>& out_tokens,
                             Hy41StepStats* stats,
                             std::string& err);

    bool uses_affine_experts() const { return affine_experts_; }
    std::string affine_label() const {
        unsigned mask=0;
        for (const auto& l : layers_) {
            for (auto q : {&l.experts_gate_up, &l.experts_down}) {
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
    const Hy41Config& config() const { return cfg_; }
    const Hy41Options& options() const { return opts_; }
    MetalContext& ctx() { return ctx_; }
    Ops& ops() { return ops_; }
    const EngramManager& engram() const { return engram_; }
    const SafetensorsRepo& repo() const { return repo_; }
    uint64_t resident_weight_bytes() const { return resident_weight_bytes_; }
    ExpertPager& pager() { return pager_; }

    bool load_vision(std::string& err);
    Hy4VisionTower* vision() { return vision_.get(); }
    Hy4DFly2Drafter* dfly_drafter() { return dfly_drafter_.get(); }
    bool dfly_loaded() const { return dfly_drafter_ && dfly_drafter_->is_loaded(); }

private:
    void ensure_scratch(uint32_t T);
    bool load_dfly2(std::string& err);
    bool forward_layer_moe_paged(__strong id<MTLCommandBuffer>& cb,
                                 __strong id<MTLComputeCommandEncoder>& enc,
                                 const Hy41LayerWeights& lw,
                                 uint32_t T,
                                 std::string& err);

    Hy41Config cfg_;
    Hy41Options opts_;
    std::string model_dir_;
    SafetensorsRepo repo_;
    MetalContext ctx_;
    Ops ops_{ctx_};
    EngramManager engram_;
    ExpertPager pager_;

    // Global weights
    QuantMatrix   embed_tokens_;
    id<MTLBuffer> hc_head_fn_ = nil;
    id<MTLBuffer> hc_head_base_ = nil;
    id<MTLBuffer> hc_head_scale_ = nil;
    id<MTLBuffer> final_norm_ = nil;
    QuantMatrix   lm_head_;

    bool affine_experts_ = false;
    std::vector<Hy41LayerWeights> layers_;
    Hy41DFlyWeights dfly_;
    std::unique_ptr<Hy4DFly2Drafter> dfly_drafter_;
    std::unique_ptr<Hy4VisionTower> vision_;
    id<MTLBuffer> buf_dfly_h_ = nil;

    uint64_t pager_token_gen_ = 0;
    uint64_t resident_weight_bytes_ = 0;

    // Dual-tier reusable activation scratch buffers:
    //   decode_set_ (T <= 16, ~13 MiB) keeps decode free of wide-chunk buffer residency overhead;
    //   prefill_set_ (T > 16, grown lazily up to jang_prefill_size()) handles wide prefill chunks.
    struct ScratchSet {
        uint32_t capacity = 0;
        id<MTLBuffer> toks = nil, embed = nil, hc = nil, u = nil, gpost = nil;
        id<MTLBuffer> engram_raw = nil, engram_vk = nil, engram_msk = nil;
        id<MTLBuffer> qc = nil, kva = nil, ckv = nil, kpe = nil;
        id<MTLBuffer> qfull = nil, qabs = nil, attn_lat = nil, attn_out = nil, attn_gate = nil;
        id<MTLBuffer> o_out = nil, dense_g = nil, dense_u = nil;
        id<MTLBuffer> router_l = nil, exp_ids = nil, exp_wts = nil;
        id<MTLBuffer> z_lat = nil, moe_h = nil, moe_y = nil, routed_lat = nil, routed_out = nil;
        id<MTLBuffer> shared_g = nil, shared_u = nil, shared_out = nil, final_h = nil;
        id<MTLBuffer> jt_xrg = nil, jt_xru = nil, jt_xrd = nil;
    };
    bool has_jangt_experts_ = false;
    ScratchSet decode_set_;
    ScratchSet prefill_set_;
    ScratchSet* active_set_ = nullptr;
    uint32_t scratch_T_ = 0;
    id<MTLBuffer> buf_toks_       = nil; // [T] u32
    id<MTLBuffer> buf_embed_      = nil; // [T, D]
    id<MTLBuffer> buf_hc_         = nil; // [T, 4, D]
    id<MTLBuffer> buf_u_          = nil; // [T, D]
    id<MTLBuffer> buf_gpost_      = nil; // [T, 4]
    id<MTLBuffer> buf_engram_raw_ = nil; // [T, 16, 96]
    id<MTLBuffer> buf_engram_vk_  = nil; // [T, 5, D]
    id<MTLBuffer> buf_engram_msk_ = nil; // [T] f32
    id<MTLBuffer> buf_qc_         = nil; // [T, 1024]
    id<MTLBuffer> buf_kva_        = nil; // [T, 576]
    id<MTLBuffer> buf_ckv_        = nil; // [T, 512]
    id<MTLBuffer> buf_kpe_        = nil; // [T, 64]
    id<MTLBuffer> buf_qfull_      = nil; // [T, 64 * 256]
    id<MTLBuffer> buf_qabs_       = nil; // [T, 64 * 512]
    id<MTLBuffer> buf_attn_lat_   = nil; // [T, 64 * 512]
    id<MTLBuffer> buf_attn_out_   = nil; // [T, 64 * 256]
    id<MTLBuffer> buf_attn_gate_  = nil; // [T, 64 * 256]
    id<MTLBuffer> buf_o_out_      = nil; // [T, D]
    id<MTLBuffer> buf_dense_g_    = nil; // [T, 13824]
    id<MTLBuffer> buf_dense_u_    = nil; // [T, 13824]
    id<MTLBuffer> buf_router_l_   = nil; // [T, 512]
    id<MTLBuffer> buf_exp_ids_    = nil; // [T, 16] u32
    id<MTLBuffer> buf_exp_wts_    = nil; // [T, 16] f32
    id<MTLBuffer> buf_z_lat_      = nil; // [T, 1536]
    id<MTLBuffer> buf_moe_h_      = nil; // [T, 16, 1536]
    id<MTLBuffer> buf_moe_y_      = nil; // [T, 16, 1536]
    id<MTLBuffer> buf_routed_lat_ = nil; // [T, 1536]
    id<MTLBuffer> buf_routed_out_ = nil; // [T, D]
    id<MTLBuffer> buf_shared_g_   = nil; // [T, 1536]
    id<MTLBuffer> buf_shared_u_   = nil; // [T, 1536]
    id<MTLBuffer> buf_shared_out_ = nil; // [T, D]
    id<MTLBuffer> buf_final_h_    = nil; // [T, D]
    id<MTLBuffer> buf_jt_xrg_     = nil; // [T*K, 1536] (only if has_jangt_experts_)
    id<MTLBuffer> buf_jt_xru_     = nil; // [T*K, 1536]
    id<MTLBuffer> buf_jt_xrd_     = nil; // [T*K, 1536]
    id<MTLBuffer> buf_logits_     = nil; // [T, vocab_size] or [1, vocab_size]
};

} // namespace be

#endif // BLOODENGINE_HY41_H

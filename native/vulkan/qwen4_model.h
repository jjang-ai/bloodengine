/*
 * qwen4_model.h — Qwen4 models (hyper-connections, Gated DeltaNet, QSA indexed attention, MoE) on Vulkan.
 *
 * Licensed under the MIT License.
 */
#ifndef BLOODENGINE_VULKAN_QWEN4_MODEL_H
#define BLOODENGINE_VULKAN_QWEN4_MODEL_H

#include "json_min.h"
#include "weights.h"

#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace bloodengine::vulkan {

/* True when config.json names one of the Qwen4 model types. Missing or unparseable configs are not Qwen4. */
inline bool is_qwen4_model_dir(const std::string& dir) {
    std::string text;
    if (!read_text_file(dir + "/config.json", text)) return false;
    try {
        const Json root = JsonParser::parse(text.data(), text.size());
        const Json* t = root.get("model_type");
        if (!t || t->kind != Json::String) return false;
        const std::string& s = t->str;
        return s == "qwen4" || s == "qwen4_text" || s == "qwen4_moe" || s == "qwen4_moe_text" ||
               s == "qwen4_exp" || s == "qwen4_exp_text";
    } catch (...) {
        return false;
    }
}

class Qwen4Model {
public:
    Qwen4Model(const std::string& dir, uint32_t max_context);
    ~Qwen4Model();
    Qwen4Model(const Qwen4Model&) = delete;
    Qwen4Model& operator=(const Qwen4Model&) = delete;

    uint32_t vocab() const { return V_; }
    uint32_t max_context() const { return max_seq_; }
    uint32_t max_slots() const { return 1u; }
    uint32_t max_rows() const { return cap_; }
    uint32_t prompt_rows() const { return prompt_rows_; }
    uint64_t kv_bytes() const { return state_bytes_; }
    const be_device_info_t& device() const { return ctx_.info; }

    /* Run `rows` tokens; the last row also gets a greedy token and, when asked, its logits. */
    void step(const int32_t* tokens, uint32_t rows, uint32_t outputs, bool want_logits);
    /* Zero every layer's conv and Gated DeltaNet recurrent state. */
    void reset_state();
    int32_t greedy_token(uint32_t output) const { int32_t t; std::memcpy(&t, out_tok_.mapped + 4u * output, 4); return t; }
    const float* logits(uint32_t output) const { return reinterpret_cast<const float*>(logits_back_.mapped) + static_cast<size_t>(output) * V_; }

private:
    /* Host-mapped n-gram embedding table of one PLE layer. Rows are dequantized on the CPU into ple_emb. */
    struct PleTable {
        struct Shard {
            const Tensor* w = nullptr;
            const Tensor* s = nullptr; /* scales, or the FP8 weight scale */
            const Tensor* b = nullptr; /* affine biases */
            uint64_t row0 = 0, rows = 0;
        };
        std::vector<Shard> shards;
        std::vector<uint64_t> row_ends;
        uint64_t rows = 0;
        uint32_t fmt = FMT_BF16, bits = 0, gs = 1, wpr = 0, gpr = 0, sb_fmt = FMT_F32;
        bool fp8_per_row = false;
    };

    struct Layer {
        bool is_qsa = false;
        bool has_ple = false;
        uint32_t ple_layer_index = 0;
        Matrix ple_key_proj, ple_value_proj;
        Buf ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv_w, ple_conv_state, ple_emb;
        PleTable ple_table;
        std::vector<int32_t> ple_hist;
        std::vector<int64_t> ple_mults, ple_vocab_sizes;
        std::vector<uint64_t> ple_head_offsets;
        Buf attn_hc_norm;
        Matrix attn_mix_down, attn_mix_up, attn_inject;
        Buf gdn_norm, A_log, dt_bias, conv_w, conv_state, gdn_state;
        Matrix in_qkv, in_z, in_b, in_a, out_proj;
        /* QSA (indexed_attention) layer weights and caches. */
        Matrix q_proj, k_proj, v_proj, o_proj, idx_qk_proj;
        Buf q_norm, k_norm, idx_q_norm, idx_k_norm;
        Buf k_cache, v_cache, idx_k_raw, idx_k_pool;
        Buf mlp_hc_norm;
        Matrix mlp_mix_down, mlp_mix_up, mlp_inject;
        Matrix gate, up, down; /* dense MLP */
        Matrix router;         /* MoE gate */
        Matrix exp_gate, exp_up, exp_down;
        Matrix sh_gate, sh_up, sh_down, sh_gate_scalar;
    };

    /* ctx_ is first so the config test stub can stop construction before Vulkan starts. */
    Context ctx_;
    uint32_t D_ = 0, L_ = 0, V_ = 0, hc_ = 0, hc_lowrank_ = 0;
    uint32_t K_conv_ = 0, H_k_ = 0, H_v_ = 0, D_k_ = 0, D_v_ = 0, conv_dim_ = 0, v_dim_ = 0;
    uint32_t experts_ = 0, chosen_ = 0, moe_inter_ = 0, shared_inter_ = 0, inter_ = 0;
    uint32_t Hq_ = 0, Hkv_ = 0, Hd_ = 0;
    uint32_t idx_hq_ = 0, idx_hd_ = 0, idx_compress_ = 0, idx_budget_ = 0, block_top_k_ = 0;
    uint32_t rotary_dim_ = 0, max_blocks_ = 0, pos_ = 0;
    uint32_t max_seq_ = 0, cap_ = 0;
    bool moe_ = false, norm_topk_ = false, tied_ = false, z_sigmoid_ = false;
    bool has_gdn_ = false, has_qsa_ = false, attn_bias_ = false;
    bool has_ple_ = false, fixed_rows_ = false;
    uint32_t prompt_rows_ = 0;
    uint32_t ple_embed_dim_ = 0, ple_head_dim_ = 0, ple_ngram_size_ = 0, ple_dilation_ = 0;
    uint32_t ple_heads_per_ngram_ = 0, ple_ngram_heads_ = 0, ple_conv_k_ = 0, ple_hist_len_ = 0;
    uint64_t ple_seed_ = 1234, ple_vocab_base_ = 20000000, ple_divisible_by_ = 128;
    int32_t ple_eos_id_ = -1;
    std::vector<uint32_t> ple_layer_ids_;
    std::unique_ptr<SafetensorsModel> st_ple_;
    float eps_ = 1e-6f;
    double rope_scale_ = 1.0;
    std::vector<double> inv_freq_;
    uint64_t state_bytes_ = 0;
    Matrix embed_, head_;
    std::vector<Layer> layers_;
    Buf final_hc_norm;
    Matrix final_mix_down, final_mix_up;

    Buf rows_, rope_, idx_block_rope_;
    Buf x_emb_, h_, hc_normed_, hc_low_, hc_mix_raw_, x_sub_, hc_inj_raw_;
    Buf ple_k_, ple_k_normed_, ple_v_, ple_g_, ple_u_;
    Buf qkv_proj_, qkv_, z_, bproj_, aproj_, gdn_y_, gdn_out_, sub_out_;
    Buf q_gate_, k_proj_, v_proj_, q_rot_, attn_gate_, attn_out_, idx_qk_proj_, idx_q_rot_, idx_scores_, top_blocks_;
    Buf gate_, up_, act_;
    Buf router_, expert_ids_, expert_w_, exp_gate_, exp_up_, exp_act_, exp_out_;
    Buf sh_gate_, sh_up_, sh_act_, sh_out_, sh_logit_;
    Buf logits_, logits_back_, out_tok_, zero_, dummy_;
    VkCommandBuffer cb_ = nullptr;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;

    PleTable load_ple_table(SafetensorsModel& st, const std::string& base, uint64_t total_vocab) const;
    void gather_ple_row(const PleTable& t, uint64_t row, float* dst) const;
    void pace(uint32_t rows, double slowest_ms);
    void release();
    void load(const std::string& dir, uint32_t max_context);
};

} // namespace bloodengine::vulkan

#endif

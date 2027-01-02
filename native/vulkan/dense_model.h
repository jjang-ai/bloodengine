/*
 * dense_model.h — dense decoder models (Llama, Mistral, Qwen2, Qwen3, OLMo 2) on a Vulkan compute device.
 *
 * Licensed under the MIT License.
 */
#ifndef BLOODENGINE_VULKAN_DENSE_MODEL_H
#define BLOODENGINE_VULKAN_DENSE_MODEL_H

#include "vision_siglip.h"
#include "weights.h"

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace bloodengine::vulkan {

/* inv_freq[d] for d < head_dim / 2, plus rows of (cos, sin) pairs, all worked out in FP64. */
void fill_rope_row(const std::vector<double>& inv_freq, uint32_t pos, float* out, double attention_scale = 1.0);

class DenseModel {
public:
    /* `rows` of one step that belong to one chat. They must be consecutive positions. */
    struct Group { uint32_t slot, row0, rows; };

    DenseModel(const std::string& dir, uint32_t max_context, uint32_t max_slots);
    DenseModel(const std::string& dir, uint32_t max_context, uint32_t max_slots, bool load_vision);
    ~DenseModel();
    DenseModel(const DenseModel&) = delete;
    DenseModel& operator=(const DenseModel&) = delete;

    uint32_t vocab() const { return V_; }
    uint32_t hidden() const { return H_; }
    uint32_t max_context() const { return max_seq_; }
    uint32_t max_slots() const { return static_cast<uint32_t>(slots_.size()); }
    uint32_t max_rows() const { return cap_; }
    /* Rows the next piece of a prompt should have, so that no single submission runs long on this device. */
    uint32_t prompt_rows() const { return prompt_rows_; }
    uint64_t kv_bytes() const { return kv_bytes_; }
    const be_device_info_t& device() const { return ctx_.info; }
    bool has_vision() const { return vision_ != nullptr; }
    uint32_t vision_tokens() const;
    void encode_image(const float* rgb_chw, uint32_t height, uint32_t width, float* out_embeds);

    /* Run `rows` tokens. The last `outputs` rows also get a greedy token, and their logits when asked. */
    void step(const int32_t* tokens, const uint32_t* positions, uint32_t rows,
              const Group* groups, uint32_t n_groups, uint32_t outputs, bool want_logits);
    /* Run `rows` tokens with optional GPU image-embedding scatter and per-row bidirectional attention spans. */
    void step_multimodal(const int32_t* tokens, const uint32_t* positions,
                         const uint32_t* attn_ends, const uint32_t* img_rows_plus1,
                         const float* img_embeds, uint32_t n_img_embeds,
                         uint32_t rows, const Group* groups, uint32_t n_groups,
                         uint32_t outputs, bool want_logits);
    int32_t greedy_token(uint32_t output) const { int32_t t; std::memcpy(&t, out_tok_.mapped + 4u * output, 4); return t; }
    const float* logits(uint32_t output) const { return reinterpret_cast<const float*>(logits_back_.mapped) + static_cast<size_t>(output) * V_; }

private:
    struct Layer {
        Buf norm_attn, norm_mlp, norm_attn_out, norm_mlp_out, q_norm, k_norm;
        Matrix q, k, v, o, gate, up, down;
        Matrix router; /* expert layers only: gate, up and down then hold every expert, one below the other */
        uint32_t window = 0;
    };
    struct Slot { std::vector<Buf> k, v; };
    struct Recorded { VkCommandBuffer cb = nullptr; VkDescriptorPool pool = VK_NULL_HANDLE; };

    Context ctx_;
    uint32_t H_ = 0, L_ = 0, Hq_ = 0, Hkv_ = 0, Hd_ = 0, inter_ = 0, V_ = 0, max_seq_ = 0, cap_ = 0;
    uint32_t experts_ = 0, chosen_ = 0, expert_inter_ = 0;
    bool expert_norm_ = false; /* the chosen experts' weights add up to 1 */
    float eps_ = 1e-6f;
    /* Granite scales the input embedding, the attention scores, the sublayer outputs and the logits, Gemma 3 the first two. */
    float emb_scale_ = 1.0f, attn_scale_ = 1.0f, resid_scale_ = 1.0f, logit_scale_ = 1.0f;
    std::vector<double> inv_freq_, inv_freq_local_; /* local: Gemma 3's sliding layers */
    double rope_scale_ = 1.0, rope_local_scale_ = 1.0; /* YaRN attention factor, multiplied into cos and sin */
    Matrix embed_, head_;
    bool tied_ = false;
    Buf final_norm_;
    std::vector<Layer> layers_;
    std::vector<Slot> slots_;
    uint64_t kv_bytes_ = 0;
    uint32_t sets_fixed_ = 0;
    bool replay_ = true;
    bool fixed_rows_ = false; /* BE_PREFILL_CHUNK is set: pieces always have that size */
    uint32_t prompt_rows_ = 0;
    bool norm_in_ = true, norm_out_ = false, qk_norm_whole_ = false, gelu_ = false;
    uint32_t norm_offset_ = 0; /* 1: the files hold norm weights minus one (Gemma 3) */
    bool kv_fp16_ = false; /* BE_VULKAN_KV_FP16=1: 2 bytes per K/V value instead of 4 */
    uint64_t steps_replayed_ = 0, steps_recorded_ = 0;

    Buf rows_, rope_, rope_local_, out_tok_, logits_back_, img_embeds_;
    Buf x_, norm_, q_, k_, v_, qn_, kn_, attn_, parts_, o_, gate_, up_, act_, logits_, router_, expert_ids_, expert_w_;
    std::unique_ptr<SiglipVisionEncoder> vision_;
    VkCommandBuffer cb_ = nullptr;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    uint32_t pool_sets_ = 0;
    std::map<uint32_t, Recorded> recorded_;

    void release();
    void pace(uint32_t rows, double slowest_ms);
    void load(const std::string& dir, uint32_t max_context, uint32_t max_slots, bool load_vision);
    void open_slot(uint32_t slot);
    void record_experts(VkCommandBuffer cb, VkDescriptorPool pool, const Layer& l, uint32_t M);
    void record_front(VkCommandBuffer cb, VkDescriptorPool pool, uint32_t M, bool has_img);
    void record_layer(VkCommandBuffer cb, VkDescriptorPool pool, uint32_t li, uint32_t M, const Group* g, uint32_t ng);
    void record_back(VkCommandBuffer cb, VkDescriptorPool pool, uint32_t M, uint32_t outputs, bool want_logits);
    void norm(VkCommandBuffer cb, VkDescriptorPool pool, const Buf& x, const Buf& w, const Buf& y, uint32_t M, uint32_t D, uint32_t x_row0 = 0);
};

} // namespace bloodengine::vulkan

#endif

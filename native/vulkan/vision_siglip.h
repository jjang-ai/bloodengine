/*
 * vision_siglip.h — SigLIP vision tower + Gemma 3 multimodal projector on a Vulkan 1.1 compute device.
 *
 * Shares the caller's Vulkan Context and weights.h matrix/linear infrastructure so vision layers
 * automatically reuse wide/split-K linear shaders, BF16/FP16/FP32/FP8/affine weight formats, and
 * device memory blocks without duplicating Vulkan setup.
 *
 * Licensed under the MIT License.
 */
#ifndef BLOODENGINE_VULKAN_VISION_SIGLIP_H
#define BLOODENGINE_VULKAN_VISION_SIGLIP_H

#include "weights.h"

#include <string>
#include <vector>

namespace bloodengine::vulkan {

class SiglipVisionEncoder {
public:
    SiglipVisionEncoder(Context& ctx, TensorModel& st, const Json& root, uint32_t text_hidden);
    ~SiglipVisionEncoder();
    SiglipVisionEncoder(const SiglipVisionEncoder&) = delete;
    SiglipVisionEncoder& operator=(const SiglipVisionEncoder&) = delete;

    uint32_t image_size() const { return image_size_; }
    uint32_t channels() const { return channels_; }
    uint32_t num_tokens() const { return mm_tokens_; }
    uint32_t out_dim() const { return H_text_; }

    /* Encode one normalized RGB CHW FP32 image [channels, height, width] into
     * out_embeds[num_tokens() * out_dim()]. */
    void encode(const float* rgb_chw, uint32_t height, uint32_t width, float* out_embeds);

private:
    struct Layer {
        Buf ln1_w, ln1_b, ln2_w, ln2_b;
        Matrix q, k, v, o, fc1, fc2;
    };

    Context& ctx_;
    uint32_t H_ = 0, inter_ = 0, L_ = 0, heads_ = 0, Hd_ = 0;
    uint32_t image_size_ = 0, patch_size_ = 0, channels_ = 0;
    uint32_t grid_ = 0, num_patches_ = 0;
    uint32_t mm_tokens_ = 0, tokens_per_side_ = 0, pool_k_ = 0;
    uint32_t H_text_ = 0;
    float eps_ = 1e-6f;
    float attn_scale_ = 1.0f;

    Matrix patch_embed_;
    Buf pos_embed_;
    std::vector<Layer> layers_;
    Buf post_ln_w_, post_ln_b_;
    Buf mm_norm_;
    Matrix mm_proj_;

    /* Persistent device scratch & staging buffers (zero per-call allocations). */
    Buf patches_in_, x_, norm_, q_, k_, v_, attn_, o_, mlp_, mlp_act_, pooled_, pooled_norm_, proj_out_, readback_;
    VkCommandBuffer cb_ = nullptr;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    uint32_t pool_sets_ = 0;

    void release();
    void load(TensorModel& st, const Json& root, uint32_t text_hidden);
    void record_layer(VkCommandBuffer cb, VkDescriptorPool pool, uint32_t li, double& slowest_ms);
};

} // namespace bloodengine::vulkan

#endif

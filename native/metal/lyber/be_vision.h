// BloodEngine Lyber Native Metal — Vision Encoders (HY4.1 ViT + Ling-3.3 Qwen3-MoE ViT)
// + Content-Addressed Media Embedding Cache (SHA-256 keyed by model + pixels + grid + preproc)

#ifndef BLOODENGINE_VISION_H
#define BLOODENGINE_VISION_H

#include "be_metal_ctx.h"
#include "be_ops.h"
#include "be_safetensors.h"

#include <cstdint>
#include <list>
#include <string>
#include <unordered_map>
#include <vector>

namespace be {

struct MediaCacheStats {
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t evictions = 0;
    uint64_t resident_bytes = 0;
    uint64_t budget_bytes = 512ULL * 1024 * 1024;
    double last_encode_ms = 0.0;
    double last_lookup_ms = 0.0;
};

struct MediaCacheEntry {
    std::string key;
    uint32_t num_tokens = 0;
    uint32_t dim = 0;
    std::vector<float> embeds;
};

class MediaEmbedCache {
public:
    explicit MediaEmbedCache(uint64_t budget_bytes = 512ULL * 1024 * 1024)
        : budget_bytes_(budget_bytes) { stats_.budget_bytes = budget_bytes; }

    static std::string make_key(const std::string& model_tag,
                                const void* data, size_t bytes,
                                uint32_t gh, uint32_t gw, uint32_t preproc_ver);

    bool lookup(const std::string& key, std::vector<float>& out_embeds,
                uint32_t& out_tokens, uint32_t& out_dim);

    void insert(const std::string& key, const std::vector<float>& embeds,
                uint32_t num_tokens, uint32_t dim);

    void clear();
    MediaCacheStats stats() const { return stats_; }

private:
    uint64_t budget_bytes_;
    MediaCacheStats stats_;
    std::list<MediaCacheEntry> lru_;
    std::unordered_map<std::string, std::list<MediaCacheEntry>::iterator> map_;
};

// ============================================================================
// HY4.1 Vision Tower (vit.*: 27-layer ViT + 2D RoPE + Perceive 2x2 Conv2d)
// Input: RGB patches float32 [gh*gw, 3*16*16 = 768] in CHW patch order (normalized)
// Output: float32 [(gh/2)*(gw/2 + 1), 3072] (includes image_newline per row!)
// ============================================================================
class Hy4VisionTower {
public:
    Hy4VisionTower(MetalContext& ctx, Ops& ops);

    bool load(SafetensorsRepo& st, const std::string& model_tag, std::string& err);
    bool is_loaded() const { return loaded_; }

    // Encodes image patches [gh*gw, 768] -> out_embeds [(gh/2)*(gw/2+1), 3072]
    bool encode(const float* patches_768, uint32_t gh, uint32_t gw,
                uint32_t preproc_ver, bool bypass_cache,
                std::vector<float>& out_embeds, uint32_t& out_tokens,
                double& encode_ms, bool& cache_hit, std::string& err);

    MediaCacheStats cache_stats() const { return cache_.stats(); }
    void clear_cache() { cache_.clear(); }

private:
    struct LayerW {
        id<MTLBuffer> ln1_w = nil, ln1_b = nil;
        id<MTLBuffer> ln2_w = nil, ln2_b = nil;
        QuantMatrix q_proj, k_proj, v_proj, o_proj;
        QuantMatrix fc1, fc2;
    };

    MetalContext& ctx_;
    Ops& ops_;
    MediaEmbedCache cache_;
    std::string model_tag_;
    bool loaded_ = false;

    static constexpr uint32_t NUM_LAYERS = 27;
    static constexpr uint32_t H_DIM = 1152;
    static constexpr uint32_t INTER = 4304;
    static constexpr uint32_t HEADS = 16;
    static constexpr uint32_t HEAD_DIM = 72;
    static constexpr uint32_t OUT_DIM = 3072;

    QuantMatrix patch_proj_;     // [1152, 768] BF16 + bias
    std::vector<float> pos_emb_; // [16385, 1152] CPU FP32 for exact bilinear interp
    std::vector<LayerW> layers_;
    id<MTLBuffer> perc_norm_w_ = nil; // [1152] BF16 RMSNorm
    QuantMatrix perc_proj0_;          // [4608, 4608] BF16 + bias (reordered from [4608,1152,2,2])
    QuantMatrix perc_proj2_;          // [3072, 4608] BF16 + bias
    std::vector<float> image_newline_;// [3072] FP32
};

// ============================================================================
// Ling-3.3 Vision Tower (model.visual.* + linear_proj.*: 27-layer Qwen3-MoE ViT)
// Input: patches float32 [N, 3*2*16*16 = 1536] already ordered in 2x2 merge blocks!
//        (t=1, gh, gw even; N = gh*gw; output = (gh/2)*(gw/2) tokens of dim 4096)
// ============================================================================
class Ling33VisionTower {
public:
    Ling33VisionTower(MetalContext& ctx, Ops& ops);

    bool load(SafetensorsRepo& st, const std::string& model_tag, std::string& err);
    bool is_loaded() const { return loaded_; }

    bool encode(const float* patches_1536, uint32_t gh, uint32_t gw,
                uint32_t preproc_ver, bool bypass_cache,
                std::vector<float>& out_embeds, uint32_t& out_tokens,
                double& encode_ms, bool& cache_hit, std::string& err);

    MediaCacheStats cache_stats() const { return cache_.stats(); }
    void clear_cache() { cache_.clear(); }

private:
    struct BlockW {
        id<MTLBuffer> norm1_w = nil, norm1_b = nil;
        id<MTLBuffer> norm2_w = nil, norm2_b = nil;
        QuantMatrix qkv, proj, fc1, fc2;
    };

    MetalContext& ctx_;
    Ops& ops_;
    MediaEmbedCache cache_;
    std::string model_tag_;
    bool loaded_ = false;

    static constexpr uint32_t NUM_LAYERS = 27;
    static constexpr uint32_t H_DIM = 1152;
    static constexpr uint32_t INTER = 4304;
    static constexpr uint32_t HEADS = 16;
    static constexpr uint32_t HEAD_DIM = 72;
    static constexpr uint32_t MERGE_DIM = 4608;
    static constexpr uint32_t OUT_DIM = 4096;

    QuantMatrix patch_proj_;     // [1152, 1536] BF16 + bias
    std::vector<float> pos_emb_; // [2304, 1152] CPU FP32 (48x48 grid)
    std::vector<BlockW> blocks_;
    id<MTLBuffer> merger_nw_ = nil, merger_nb_ = nil; // [1152] BF16 LayerNorm
    QuantMatrix lin_proj0_;      // [4096, 4608] BF16 + bias
    QuantMatrix lin_proj2_;      // [4096, 4096] BF16 + bias
};

} // namespace be

#endif // BLOODENGINE_VISION_H

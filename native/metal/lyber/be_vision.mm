// BloodEngine Lyber Native Metal — Vision Encoders (HY4.1 + Ling-3.3) + Media Cache

#include "be_vision.h"

#include <CommonCrypto/CommonDigest.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace be {

static inline float bf16_u16_to_f32_v(uint16_t u) {
    uint32_t bits = uint32_t(u) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

static id<MTLBuffer> repo_load_mtl_v(MetalContext& ctx, SafetensorsRepo& st,
                                     const std::string& name, std::string& err) {
    const TensorInfo* ti = st.find(name);
    if (!ti) { err = "Vision missing tensor: " + name; return nil; }
    ti->consumed = true;
    id<MTLBuffer> buf = ctx.alloc_shared(std::max<size_t>(ti->nbytes, 16));
    if (!buf) { err = "Vision OOM alloc: " + name; return nil; }
    if (!st.read_tensor_bytes(*ti, [buf contents], 0, ti->nbytes, false, err)) return nil;
    return buf;
}

static bool repo_read_vec_v(SafetensorsRepo& st, const std::string& name,
                            std::vector<uint8_t>& out, std::string& err) {
    const TensorInfo* ti = st.find(name);
    if (!ti) { err = "Vision missing tensor: " + name; return false; }
    ti->consumed = true;
    out.resize(ti->nbytes);
    return st.read_tensor_bytes(*ti, out.data(), 0, ti->nbytes, false, err);
}

static bool load_qm_vis(MetalContext& ctx, SafetensorsRepo& st,
                        const std::string& pfx, QuantMatrix& out,
                        bool load_bias, std::string& err) {
    const TensorInfo* wm = st.find(pfx + ".weight");
    if (!wm) { err = "Vision missing tensor: " + pfx + ".weight"; return false; }
    out.weight = repo_load_mtl_v(ctx, st, pfx + ".weight", err);
    if (!out.weight) return false;

    const TensorInfo* sm = st.find(pfx + ".scales");
    if (sm) {
        out.kind = QuantMatrix::AFFINE_Q8;
        out.N = (uint32_t)wm->shape[0];
        out.K = (uint32_t)wm->shape[1] * 4u;
        out.group_size = (uint32_t)(out.K / sm->shape[1]);
        out.scales = repo_load_mtl_v(ctx, st, pfx + ".scales", err);
        out.biases = repo_load_mtl_v(ctx, st, pfx + ".biases", err);
        if (!out.scales || !out.biases) return false;
    } else {
        out.kind = QuantMatrix::BF16;
        out.N = (uint32_t)wm->shape[0];
        uint64_t k = 1;
        for (size_t i = 1; i < wm->shape.size(); ++i) k *= (uint64_t)wm->shape[i];
        out.K = (uint32_t)k;
    }
    if (load_bias && st.has(pfx + ".bias")) {
        out.bias = repo_load_mtl_v(ctx, st, pfx + ".bias", err);
        if (!out.bias) return false;
    }
    return true;
}

// ============================================================================
// MediaEmbedCache (SHA-256 keyed bounded LRU)
// ============================================================================

std::string MediaEmbedCache::make_key(const std::string& model_tag,
                                      const void* data, size_t bytes,
                                      uint32_t gh, uint32_t gw, uint32_t preproc_ver) {
    CC_SHA256_CTX sha;
    CC_SHA256_Init(&sha);
    CC_SHA256_Update(&sha, model_tag.data(), (CC_LONG)model_tag.size());
    uint32_t hdr[3] = {gh, gw, preproc_ver};
    CC_SHA256_Update(&sha, hdr, sizeof(hdr));
    if (data && bytes > 0) CC_SHA256_Update(&sha, data, (CC_LONG)bytes);
    uint8_t digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &sha);
    char hex[CC_SHA256_DIGEST_LENGTH * 2 + 1];
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i)
        std::snprintf(hex + i * 2, 3, "%02x", digest[i]);
    return std::string(hex, CC_SHA256_DIGEST_LENGTH * 2);
}

bool MediaEmbedCache::lookup(const std::string& key, std::vector<float>& out_embeds,
                             uint32_t& out_tokens, uint32_t& out_dim) {
    auto t0 = std::chrono::steady_clock::now();
    auto it = map_.find(key);
    if (it == map_.end()) {
        stats_.misses++;
        stats_.last_lookup_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        return false;
    }
    lru_.splice(lru_.begin(), lru_, it->second);
    out_embeds = it->second->embeds;
    out_tokens = it->second->num_tokens;
    out_dim = it->second->dim;
    stats_.hits++;
    stats_.last_lookup_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    return true;
}

void MediaEmbedCache::insert(const std::string& key, const std::vector<float>& embeds,
                             uint32_t num_tokens, uint32_t dim) {
    size_t sz = embeds.size() * sizeof(float);
    if (sz > budget_bytes_) return;
    auto it = map_.find(key);
    if (it != map_.end()) {
        stats_.resident_bytes -= it->second->embeds.size() * sizeof(float);
        lru_.erase(it->second);
        map_.erase(it);
    }
    while (stats_.resident_bytes + sz > budget_bytes_ && !lru_.empty()) {
        auto& back = lru_.back();
        stats_.resident_bytes -= back.embeds.size() * sizeof(float);
        map_.erase(back.key);
        lru_.pop_back();
        stats_.evictions++;
    }
    lru_.push_front(MediaCacheEntry{key, num_tokens, dim, embeds});
    map_[key] = lru_.begin();
    stats_.resident_bytes += sz;
}

void MediaEmbedCache::clear() {
    lru_.clear();
    map_.clear();
    stats_.resident_bytes = 0;
}

// ============================================================================
// HY4.1 Vision Tower
// ============================================================================

Hy4VisionTower::Hy4VisionTower(MetalContext& ctx, Ops& ops) : ctx_(ctx), ops_(ops) {}

bool Hy4VisionTower::load(SafetensorsRepo& st, const std::string& model_tag, std::string& err) {
    if (!st.has("vit.embeddings.patch_embedding.weight")) {
        err = "HY4.1 package does not contain vit.* weights";
        return false;
    }
    model_tag_ = model_tag;
    if (!load_qm_vis(ctx_, st, "vit.embeddings.patch_embedding", patch_proj_, true, err)) return false;

    // Position embedding [16385, 1152] BF16 -> CPU FP32 for exact bilinear interp
    std::vector<uint8_t> raw_pos;
    if (!repo_read_vec_v(st, "vit.embeddings.position_embedding.weight", raw_pos, err)) return false;
    size_t n_pe = raw_pos.size() / 2;
    pos_emb_.resize(n_pe);
    const uint16_t* pu = reinterpret_cast<const uint16_t*>(raw_pos.data());
    for (size_t i = 0; i < n_pe; ++i) pos_emb_[i] = bf16_u16_to_f32_v(pu[i]);

    layers_.resize(NUM_LAYERS);
    for (uint32_t l = 0; l < NUM_LAYERS; ++l) {
        std::string lp = "vit.layers." + std::to_string(l) + ".";
        auto& lw = layers_[l];
        lw.ln1_w = repo_load_mtl_v(ctx_, st, lp + "input_layernorm.weight", err);
        lw.ln1_b = repo_load_mtl_v(ctx_, st, lp + "input_layernorm.bias", err);
        lw.ln2_w = repo_load_mtl_v(ctx_, st, lp + "post_attention_layernorm.weight", err);
        lw.ln2_b = repo_load_mtl_v(ctx_, st, lp + "post_attention_layernorm.bias", err);
        if (!lw.ln1_w || !lw.ln1_b || !lw.ln2_w || !lw.ln2_b) return false;
        if (!load_qm_vis(ctx_, st, lp + "self_attn.q_proj", lw.q_proj, true, err)) return false;
        if (!load_qm_vis(ctx_, st, lp + "self_attn.k_proj", lw.k_proj, true, err)) return false;
        if (!load_qm_vis(ctx_, st, lp + "self_attn.v_proj", lw.v_proj, true, err)) return false;
        if (!load_qm_vis(ctx_, st, lp + "self_attn.o_proj", lw.o_proj, true, err)) return false;
        if (!load_qm_vis(ctx_, st, lp + "mlp.dense_h_to_4h", lw.fc1, true, err)) return false;
        if (!load_qm_vis(ctx_, st, lp + "mlp.dense_4h_to_h", lw.fc2, true, err)) return false;
    }

    // Perceive projector
    perc_norm_w_ = repo_load_mtl_v(ctx_, st, "vit.perceive.norm.weight", err);
    if (!perc_norm_w_) return false;
    // vit.perceive.proj.0.weight is [4608, 1152, 2, 2] OIHW -> transpose to [4608, 2, 2, 1152] = [4608, 4608]
    // so each 2x2 spatial block of [1152] tokens is contiguous!
    std::vector<uint8_t> raw_p0;
    if (!repo_read_vec_v(st, "vit.perceive.proj.0.weight", raw_p0, err)) return false;
    const uint16_t* p0_src = reinterpret_cast<const uint16_t*>(raw_p0.data());
    id<MTLBuffer> p0_buf = ctx_.alloc_shared(raw_p0.size());
    uint16_t* p0_dst = (uint16_t*)[p0_buf contents];
    for (uint32_t oc = 0; oc < 4608; ++oc) {
        for (uint32_t kh = 0; kh < 2; ++kh) {
            for (uint32_t kw = 0; kw < 2; ++kw) {
                for (uint32_t ic = 0; ic < H_DIM; ++ic) {
                    size_t src_i = (((size_t)oc * H_DIM + ic) * 2 + kh) * 2 + kw;
                    size_t dst_i = (size_t)oc * 4608 + (kh * 2 + kw) * H_DIM + ic;
                    p0_dst[dst_i] = p0_src[src_i];
                }
            }
        }
    }
    perc_proj0_.kind = QuantMatrix::BF16;
    perc_proj0_.N = 4608;
    perc_proj0_.K = 4608;
    perc_proj0_.weight = p0_buf;
    perc_proj0_.bias = repo_load_mtl_v(ctx_, st, "vit.perceive.proj.0.bias", err);
    if (!perc_proj0_.bias) return false;

    if (!load_qm_vis(ctx_, st, "vit.perceive.proj.2", perc_proj2_, true, err)) return false;

    std::vector<uint8_t> raw_nl;
    if (!repo_read_vec_v(st, "vit.perceive.image_newline", raw_nl, err)) return false;
    image_newline_.resize(OUT_DIM);
    const uint16_t* nlu = reinterpret_cast<const uint16_t*>(raw_nl.data());
    for (uint32_t i = 0; i < OUT_DIM; ++i) image_newline_[i] = bf16_u16_to_f32_v(nlu[i]);

    loaded_ = true;
    return true;
}

bool Hy4VisionTower::encode(const float* patches_768, uint32_t gh, uint32_t gw,
                            uint32_t preproc_ver, bool bypass_cache,
                            std::vector<float>& out_embeds, uint32_t& out_tokens,
                            double& encode_ms, bool& cache_hit, std::string& err) try {
    MetalContext::ForwardChecks checked(ctx_);
    if (!loaded_) { err = "Hy4VisionTower not loaded"; return false; }
    if (gh == 0 || gw == 0 || (gh & 1u) || (gw & 1u)) {
        err = "HY4.1 Vision requires even non-zero grid dimensions";
        return false;
    }
    uint32_t N = gh * gw;
    size_t in_bytes = (size_t)N * 768 * sizeof(float);
    std::string key = MediaEmbedCache::make_key(model_tag_, patches_768, in_bytes, gh, gw, preproc_ver);

    if (!bypass_cache) {
        uint32_t dim = 0;
        if (cache_.lookup(key, out_embeds, out_tokens, dim)) {
            cache_hit = true;
            encode_ms = 0.0;
            return true;
        }
    }
    cache_hit = false;
    auto t0 = std::chrono::steady_clock::now();

    // 1. Upload patches + bilinear pos_embed [N, 1152] + 2D RoPE cos/sin [N, 72]
    id<MTLBuffer> b_in   = ctx_.alloc_shared(in_bytes);
    id<MTLBuffer> b_x    = ctx_.alloc_shared((size_t)N * H_DIM * 4);
    id<MTLBuffer> b_pos  = ctx_.alloc_shared((size_t)N * H_DIM * 4);
    id<MTLBuffer> b_norm = ctx_.alloc_shared((size_t)N * H_DIM * 4);
    id<MTLBuffer> b_q    = ctx_.alloc_shared((size_t)N * H_DIM * 4);
    id<MTLBuffer> b_k    = ctx_.alloc_shared((size_t)N * H_DIM * 4);
    id<MTLBuffer> b_v    = ctx_.alloc_shared((size_t)N * H_DIM * 4);
    id<MTLBuffer> b_ao   = ctx_.alloc_shared((size_t)N * H_DIM * 4);
    id<MTLBuffer> b_ff   = ctx_.alloc_shared((size_t)N * INTER * 4);
    id<MTLBuffer> b_cos  = ctx_.alloc_shared((size_t)N * HEAD_DIM * 4);
    id<MTLBuffer> b_sin  = ctx_.alloc_shared((size_t)N * HEAD_DIM * 4);

    std::memcpy([b_in contents], patches_768, in_bytes);

    // Bilinear interpolate pos_emb_[1..16384] (128x128) -> (gh, gw) matching align_corners=False
    float* pos_dst = (float*)[b_pos contents];
    const uint32_t orig = 128;
    for (uint32_t y = 0; y < gh; ++y) {
        float sy = ((float)y + 0.5f) * ((float)orig / (float)gh) - 0.5f;
        sy = std::max(0.0f, std::min(sy, (float)(orig - 1)));
        uint32_t y0 = (uint32_t)std::floor(sy);
        uint32_t y1 = std::min(y0 + 1, orig - 1);
        float wy = sy - (float)y0;
        for (uint32_t x = 0; x < gw; ++x) {
            float sx = ((float)x + 0.5f) * ((float)orig / (float)gw) - 0.5f;
            sx = std::max(0.0f, std::min(sx, (float)(orig - 1)));
            uint32_t x0 = (uint32_t)std::floor(sx);
            uint32_t x1 = std::min(x0 + 1, orig - 1);
            float wx = sx - (float)x0;
            const float* p00 = &pos_emb_[(1 + y0 * orig + x0) * H_DIM];
            const float* p01 = &pos_emb_[(1 + y0 * orig + x1) * H_DIM];
            const float* p10 = &pos_emb_[(1 + y1 * orig + x0) * H_DIM];
            const float* p11 = &pos_emb_[(1 + y1 * orig + x1) * H_DIM];
            float* dst = pos_dst + (size_t)(y * gw + x) * H_DIM;
            float w00 = (1.0f - wy) * (1.0f - wx), w01 = (1.0f - wy) * wx;
            float w10 = wy * (1.0f - wx), w11 = wy * wx;
            for (uint32_t d = 0; d < H_DIM; ++d) {
                dst[d] = w00 * p00[d] + w01 * p01[d] + w10 * p10[d] + w11 * p11[d];
            }
        }
    }

    // 2D RoPE cos/sin [N, 72]: half_dim=36 -> freqs = 1 / 10000^(2i / 36) for i=0..17
    // freq_row [18] + freq_col [18] -> concat twice -> [72]
    float inv_freq[18];
    for (int i = 0; i < 18; ++i) inv_freq[i] = 1.0f / std::pow(10000.0f, (2.0f * i) / 36.0f);
    float* cs_ptr = (float*)[b_cos contents];
    float* sn_ptr = (float*)[b_sin contents];
    for (uint32_t y = 0; y < gh; ++y) {
        for (uint32_t x = 0; x < gw; ++x) {
            float* cr = cs_ptr + (size_t)(y * gw + x) * HEAD_DIM;
            float* sr = sn_ptr + (size_t)(y * gw + x) * HEAD_DIM;
            for (int i = 0; i < 18; ++i) {
                float ay = (float)y * inv_freq[i];
                float ax = (float)x * inv_freq[i];
                cr[i]      = cr[i + 36] = std::cos(ay);
                sr[i]      = sr[i + 36] = std::sin(ay);
                cr[i + 18] = cr[i + 54] = std::cos(ax);
                sr[i + 18] = sr[i + 54] = std::sin(ax);
            }
        }
    }

    // 2. Run patch embed + 27 ViT layers natively on Metal GPU (using M5 NAX GEMM!)
    id<MTLCommandBuffer> cb = [ctx_.queue() commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    ops_.linear(enc, patch_proj_, b_in, 0, b_x, 0, N, false, 16);
    ops_.add_inplace(enc, b_x, b_pos, N * H_DIM);

    float attn_scale = 1.0f / std::sqrt((float)HEAD_DIM);
    for (uint32_t l = 0; l < NUM_LAYERS; ++l) {
        auto& lw = layers_[l];
        ops_.layernorm(enc, b_x, 0, lw.ln1_w, 0, lw.ln1_b, 0, b_norm, 0, N, H_DIM, 1e-5f);
        ops_.linear(enc, lw.q_proj, b_norm, 0, b_q, 0, N, false, 16);
        ops_.linear(enc, lw.k_proj, b_norm, 0, b_k, 0, N, false, 16);
        ops_.linear(enc, lw.v_proj, b_norm, 0, b_v, 0, N, false, 16);
        ops_.vit_rope_2d(enc, b_q, b_cos, b_sin, N, HEADS, HEAD_DIM);
        ops_.vit_rope_2d(enc, b_k, b_cos, b_sin, N, HEADS, HEAD_DIM);
        ops_.vit_bidir_attn(enc, b_q, b_k, b_v, b_ao, N, HEADS, HEAD_DIM, attn_scale);
        ops_.linear(enc, lw.o_proj, b_ao, 0, b_x, 0, N, true, 16);

        ops_.layernorm(enc, b_x, 0, lw.ln2_w, 0, lw.ln2_b, 0, b_norm, 0, N, H_DIM, 1e-5f);
        ops_.linear(enc, lw.fc1, b_norm, 0, b_ff, 0, N, false, 16);
        ops_.gelu_exact(enc, b_ff, N * INTER);
        ops_.linear(enc, lw.fc2, b_ff, 0, b_x, 0, N, true, 16);
    }

    // Perceive pre-norm (RMSNorm eps=1e-5)
    ops_.rmsnorm(enc, b_x, 0, perc_norm_w_, 0, false, b_norm, 0, N, H_DIM, 1e-5f);
    [enc endEncoding];
    ctx_.commit_and_wait(cb);

    // 3. Gather 2x2 spatial blocks [mh*mw, 4608] -> perc_proj0 -> gelu_exact -> perc_proj2 -> [mh*mw, 3072]
    uint32_t mh = gh / 2, mw = gw / 2, M = mh * mw;
    id<MTLBuffer> b_2x2  = ctx_.alloc_shared((size_t)M * 4608 * 4);
    id<MTLBuffer> b_p0   = ctx_.alloc_shared((size_t)M * 4608 * 4);
    id<MTLBuffer> b_p2   = ctx_.alloc_shared((size_t)M * OUT_DIM * 4);
    const float* norm_ptr = (const float*)[b_norm contents];
    float* blk_ptr = (float*)[b_2x2 contents];
    for (uint32_t by = 0; by < mh; ++by) {
        for (uint32_t bx = 0; bx < mw; ++bx) {
            float* dst = blk_ptr + (size_t)(by * mw + bx) * 4608;
            for (uint32_t kh = 0; kh < 2; ++kh) {
                for (uint32_t kw = 0; kw < 2; ++kw) {
                    const float* src = norm_ptr + (size_t)((by * 2 + kh) * gw + (bx * 2 + kw)) * H_DIM;
                    std::memcpy(dst + (kh * 2 + kw) * H_DIM, src, H_DIM * sizeof(float));
                }
            }
        }
    }

    cb = [ctx_.queue() commandBuffer];
    enc = [cb computeCommandEncoder];
    ops_.linear(enc, perc_proj0_, b_2x2, 0, b_p0, 0, M, false, 16);
    ops_.gelu_exact(enc, b_p0, M * 4608);
    ops_.linear(enc, perc_proj2_, b_p0, 0, b_p2, 0, M, false, 16);
    [enc endEncoding];
    ctx_.commit_and_wait(cb);

    // Append image_newline after each row of mw tokens -> mh * (mw + 1) tokens of dim 3072
    out_tokens = mh * (mw + 1);
    out_embeds.resize((size_t)out_tokens * OUT_DIM);
    const float* p2_ptr = (const float*)[b_p2 contents];
    for (uint32_t by = 0; by < mh; ++by) {
        float* row_dst = out_embeds.data() + (size_t)by * (mw + 1) * OUT_DIM;
        std::memcpy(row_dst, p2_ptr + (size_t)by * mw * OUT_DIM, (size_t)mw * OUT_DIM * sizeof(float));
        std::memcpy(row_dst + (size_t)mw * OUT_DIM, image_newline_.data(), OUT_DIM * sizeof(float));
    }

    encode_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    if (!bypass_cache) cache_.insert(key, out_embeds, out_tokens, OUT_DIM);
    return true;
} catch (const MetalContext::ForwardError& ex) {
    err = ex.what();
    return false;
}

// ============================================================================
// Ling-3.3 Vision Tower (Qwen3-MoE ViT + linear_proj)
// ============================================================================

Ling33VisionTower::Ling33VisionTower(MetalContext& ctx, Ops& ops) : ctx_(ctx), ops_(ops) {}

bool Ling33VisionTower::load(SafetensorsRepo& st, const std::string& model_tag, std::string& err) {
    if (!st.has("model.visual.patch_embed.proj.weight")) {
        err = "Ling-3.3 package does not contain model.visual.* weights";
        return false;
    }
    model_tag_ = model_tag;
    if (!load_qm_vis(ctx_, st, "model.visual.patch_embed.proj", patch_proj_, true, err)) return false;

    std::vector<uint8_t> raw_pos;
    if (!repo_read_vec_v(st, "model.visual.pos_embed.weight", raw_pos, err)) return false;
    size_t n_pe = raw_pos.size() / 2;
    pos_emb_.resize(n_pe);
    const uint16_t* pu = reinterpret_cast<const uint16_t*>(raw_pos.data());
    for (size_t i = 0; i < n_pe; ++i) pos_emb_[i] = bf16_u16_to_f32_v(pu[i]);

    blocks_.resize(NUM_LAYERS);
    for (uint32_t l = 0; l < NUM_LAYERS; ++l) {
        std::string lp = "model.visual.blocks." + std::to_string(l) + ".";
        auto& bw = blocks_[l];
        bw.norm1_w = repo_load_mtl_v(ctx_, st, lp + "norm1.weight", err);
        bw.norm1_b = repo_load_mtl_v(ctx_, st, lp + "norm1.bias", err);
        bw.norm2_w = repo_load_mtl_v(ctx_, st, lp + "norm2.weight", err);
        bw.norm2_b = repo_load_mtl_v(ctx_, st, lp + "norm2.bias", err);
        if (!bw.norm1_w || !bw.norm1_b || !bw.norm2_w || !bw.norm2_b) return false;
        if (!load_qm_vis(ctx_, st, lp + "attn.qkv", bw.qkv, true, err)) return false;
        if (!load_qm_vis(ctx_, st, lp + "attn.proj", bw.proj, true, err)) return false;
        if (!load_qm_vis(ctx_, st, lp + "mlp.linear_fc1", bw.fc1, true, err)) return false;
        if (!load_qm_vis(ctx_, st, lp + "mlp.linear_fc2", bw.fc2, true, err)) return false;
    }

    merger_nw_ = repo_load_mtl_v(ctx_, st, "model.visual.merger.norm.weight", err);
    merger_nb_ = repo_load_mtl_v(ctx_, st, "model.visual.merger.norm.bias", err);
    if (!merger_nw_ || !merger_nb_) return false;
    if (!load_qm_vis(ctx_, st, "linear_proj.0", lin_proj0_, true, err)) return false;
    if (!load_qm_vis(ctx_, st, "linear_proj.2", lin_proj2_, true, err)) return false;

    loaded_ = true;
    return true;
}

bool Ling33VisionTower::encode(const float* patches_1536, uint32_t gh, uint32_t gw,
                               uint32_t preproc_ver, bool bypass_cache,
                               std::vector<float>& out_embeds, uint32_t& out_tokens,
                               double& encode_ms, bool& cache_hit, std::string& err) try {
    MetalContext::ForwardChecks checked(ctx_);
    if (!loaded_) { err = "Ling33VisionTower not loaded"; return false; }
    if (gh == 0 || gw == 0 || (gh & 1u) || (gw & 1u)) {
        err = "Ling-3.3 Vision requires even non-zero grid dimensions";
        return false;
    }
    uint32_t N = gh * gw;
    size_t in_bytes = (size_t)N * 1536 * sizeof(float);
    std::string key = MediaEmbedCache::make_key(model_tag_, patches_1536, in_bytes, gh, gw, preproc_ver);

    if (!bypass_cache) {
        uint32_t dim = 0;
        if (cache_.lookup(key, out_embeds, out_tokens, dim)) {
            cache_hit = true;
            encode_ms = 0.0;
            return true;
        }
    }
    cache_hit = false;
    auto t0 = std::chrono::steady_clock::now();

    id<MTLBuffer> b_in   = ctx_.alloc_shared(in_bytes);
    id<MTLBuffer> b_x    = ctx_.alloc_shared((size_t)N * H_DIM * 4);
    id<MTLBuffer> b_pos  = ctx_.alloc_shared((size_t)N * H_DIM * 4);
    id<MTLBuffer> b_norm = ctx_.alloc_shared((size_t)N * H_DIM * 4);
    id<MTLBuffer> b_qkv  = ctx_.alloc_shared((size_t)N * 3 * H_DIM * 4);
    id<MTLBuffer> b_q    = ctx_.alloc_shared((size_t)N * H_DIM * 4);
    id<MTLBuffer> b_k    = ctx_.alloc_shared((size_t)N * H_DIM * 4);
    id<MTLBuffer> b_v    = ctx_.alloc_shared((size_t)N * H_DIM * 4);
    id<MTLBuffer> b_ao   = ctx_.alloc_shared((size_t)N * H_DIM * 4);
    id<MTLBuffer> b_ff   = ctx_.alloc_shared((size_t)N * INTER * 4);
    id<MTLBuffer> b_cos  = ctx_.alloc_shared((size_t)N * HEAD_DIM * 4);
    id<MTLBuffer> b_sin  = ctx_.alloc_shared((size_t)N * HEAD_DIM * 4);

    std::memcpy([b_in contents], patches_1536, in_bytes);

    // Bilinear interpolate 48x48 pos_emb_ (align_corners=True matching Qwen3-VL!) in 2x2 merge block order!
    uint32_t mh = gh / 2, mw = gw / 2;
    const uint32_t gorig = 48;
    float* pos_dst = (float*)[b_pos contents];
    float* cs_ptr = (float*)[b_cos contents];
    float* sn_ptr = (float*)[b_sin contents];

    float inv_freq[18];
    for (int i = 0; i < 18; ++i) inv_freq[i] = 1.0f / std::pow(10000.0f, (2.0f * i) / 36.0f);

    uint32_t idx = 0;
    for (uint32_t by = 0; by < mh; ++by) {
        for (uint32_t bx = 0; bx < mw; ++bx) {
            for (uint32_t kh = 0; kh < 2; ++kh) {
                for (uint32_t kw = 0; kw < 2; ++kw) {
                    uint32_t y = by * 2 + kh;
                    uint32_t x = bx * 2 + kw;
                    float sy = (gh > 1) ? ((float)y * (float)(gorig - 1) / (float)(gh - 1)) : 0.0f;
                    float sx = (gw > 1) ? ((float)x * (float)(gorig - 1) / (float)(gw - 1)) : 0.0f;
                    uint32_t y0 = (uint32_t)std::floor(sy), y1 = std::min(y0 + 1, gorig - 1);
                    uint32_t x0 = (uint32_t)std::floor(sx), x1 = std::min(x0 + 1, gorig - 1);
                    float wy = sy - (float)y0, wx = sx - (float)x0;
                    const float* p00 = &pos_emb_[(y0 * gorig + x0) * H_DIM];
                    const float* p01 = &pos_emb_[(y0 * gorig + x1) * H_DIM];
                    const float* p10 = &pos_emb_[(y1 * gorig + x0) * H_DIM];
                    const float* p11 = &pos_emb_[(y1 * gorig + x1) * H_DIM];
                    float* dst = pos_dst + (size_t)idx * H_DIM;
                    float w00 = (1.0f - wy) * (1.0f - wx), w01 = (1.0f - wy) * wx;
                    float w10 = wy * (1.0f - wx), w11 = wy * wx;
                    for (uint32_t d = 0; d < H_DIM; ++d)
                        dst[d] = w00 * p00[d] + w01 * p01[d] + w10 * p10[d] + w11 * p11[d];

                    float* cr = cs_ptr + (size_t)idx * HEAD_DIM;
                    float* sr = sn_ptr + (size_t)idx * HEAD_DIM;
                    for (int i = 0; i < 18; ++i) {
                        float ay = (float)y * inv_freq[i];
                        float ax = (float)x * inv_freq[i];
                        cr[i]      = cr[i + 36] = std::cos(ay);
                        sr[i]      = sr[i + 36] = std::sin(ay);
                        cr[i + 18] = cr[i + 54] = std::cos(ax);
                        sr[i + 18] = sr[i + 54] = std::sin(ax);
                    }
                    idx++;
                }
            }
        }
    }

    // Run 27 BF16 ViT blocks + merger.norm + linear_proj.0 -> GELU -> linear_proj.2 on Metal GPU!
    uint32_t M = mh * mw;
    id<MTLBuffer> b_m0  = ctx_.alloc_shared((size_t)M * OUT_DIM * 4);
    id<MTLBuffer> b_out = ctx_.alloc_shared((size_t)M * OUT_DIM * 4);

    id<MTLCommandBuffer> cb = [ctx_.queue() commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    ops_.linear(enc, patch_proj_, b_in, 0, b_x, 0, N, false, 16);
    ops_.add_inplace(enc, b_x, b_pos, N * H_DIM);

    float attn_scale = 1.0f / std::sqrt((float)HEAD_DIM);
    for (uint32_t l = 0; l < NUM_LAYERS; ++l) {
        auto& bw = blocks_[l];
        ops_.layernorm(enc, b_x, 0, bw.norm1_w, 0, bw.norm1_b, 0, b_norm, 0, N, H_DIM, 1e-6f);
        ops_.linear(enc, bw.qkv, b_norm, 0, b_qkv, 0, N, false, 16);
        ops_.vit_qkv_split(enc, b_qkv, b_q, b_k, b_v, N, H_DIM);
        ops_.vit_rope_2d(enc, b_q, b_cos, b_sin, N, HEADS, HEAD_DIM);
        ops_.vit_rope_2d(enc, b_k, b_cos, b_sin, N, HEADS, HEAD_DIM);
        ops_.vit_bidir_attn(enc, b_q, b_k, b_v, b_ao, N, HEADS, HEAD_DIM, attn_scale);
        ops_.linear(enc, bw.proj, b_ao, 0, b_x, 0, N, true, 16);

        ops_.layernorm(enc, b_x, 0, bw.norm2_w, 0, bw.norm2_b, 0, b_norm, 0, N, H_DIM, 1e-6f);
        ops_.linear(enc, bw.fc1, b_norm, 0, b_ff, 0, N, false, 16);
        ops_.gelu_tanh(enc, b_ff, N * INTER);
        ops_.linear(enc, bw.fc2, b_ff, 0, b_x, 0, N, true, 16);
    }

    // Merger norm [N, 1152] -> viewed as [M, 4608] (already in 2x2 block order!) -> linear_proj
    ops_.layernorm(enc, b_x, 0, merger_nw_, 0, merger_nb_, 0, b_norm, 0, N, H_DIM, 1e-6f);
    ops_.linear(enc, lin_proj0_, b_norm, 0, b_m0, 0, M, false, 16);
    ops_.gelu_exact(enc, b_m0, M * OUT_DIM);
    ops_.linear(enc, lin_proj2_, b_m0, 0, b_out, 0, M, false, 16);

    [enc endEncoding];
    ctx_.commit_and_wait(cb);

    out_tokens = M;
    out_embeds.resize((size_t)M * OUT_DIM);
    std::memcpy(out_embeds.data(), [b_out contents], (size_t)M * OUT_DIM * sizeof(float));
    if (getenv("BE_VIS_DBG")) {
        float mn = 1e30f, mx = -1e30f, sum = 0.0f; int nans = 0;
        for (float v : out_embeds) {
            if (std::isnan(v) || std::isinf(v)) { nans++; continue; }
            if (v < mn) mn = v; if (v > mx) mx = v; sum += v;
        }
        const float* px = (const float*)[b_x contents];
        const float* pm0 = (const float*)[b_m0 contents];
        fprintf(stderr, "[BE_VIS_DBG Ling33] N=%u M=%u nans=%d min=%.4f max=%.4f mean=%.5f | out[0..3]=%.4f %.4f %.4f %.4f | bx[0..3]=%.4f %.4f %.4f %.4f | m0[0..3]=%.4f %.4f %.4f %.4f\n",
                N, M, nans, mn, mx, sum / std::max<size_t>(1, out_embeds.size()),
                out_embeds[0], out_embeds[1], out_embeds[2], out_embeds[3],
                px[0], px[1], px[2], px[3], pm0[0], pm0[1], pm0[2], pm0[3]);
    }

    encode_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    if (!bypass_cache) cache_.insert(key, out_embeds, out_tokens, OUT_DIM);
    return true;
} catch (const MetalContext::ForwardError& ex) {
    err = ex.what();
    return false;
}

} // namespace be

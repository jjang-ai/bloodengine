/*
 * vision_siglip.cpp — SigLIP vision encoder + Gemma 3 multimodal projector on Vulkan 1.1.
 *
 * Supports both Hugging Face 4.x (`vision_tower.vision_model.*`, `multi_modal_projector.*`)
 * and 5.x (`model.vision_tower.*`, `model.multi_modal_projector.*`) safetensors layouts.
 *
 * Licensed under the MIT License.
 */
#include "vision_siglip.h"

#include <chrono>
#include <cmath>
#include <cstring>

namespace bloodengine::vulkan {

namespace {

uint32_t float_fmt(const std::string& dtype, const std::string& name) {
    if (dtype == "BF16") return FMT_BF16;
    if (dtype == "F16") return FMT_F16;
    if (dtype == "F32") return FMT_F32;
    refuse(name + ": type " + dtype + " isn't supported for vision projection weights");
}

float unpack_elem(const uint8_t* data, const std::string& dtype, uint64_t idx) {
    if (dtype == "F32") {
        float v;
        std::memcpy(&v, data + idx * 4, 4);
        return v;
    }
    uint16_t h;
    std::memcpy(&h, data + idx * 2, 2);
    if (dtype == "BF16") {
        const uint32_t u = static_cast<uint32_t>(h) << 16;
        float v;
        std::memcpy(&v, &u, 4);
        return v;
    }
    const int e = (h >> 10) & 31, f = h & 1023;
    const float mag = e == 0 ? std::ldexp(static_cast<float>(f), -24)
                    : e == 31 ? (f ? NAN : INFINITY) : std::ldexp(static_cast<float>(f + 1024), e - 25);
    return (h & 0x8000) ? -mag : mag;
}

/* Upload a contiguous row-major [N, K] float buffer (BF16/F16/F32) into a split-safe Matrix. */
Matrix upload_dense_matrix(Context& ctx, const uint8_t* raw, uint32_t fmt, uint32_t N, uint32_t K) {
    Matrix m;
    m.N = N;
    m.K = K;
    m.fmt = fmt;
    const uint64_t elem_bytes = (fmt == FMT_F32) ? 4ull : 2ull;
    const uint64_t row_bytes = static_cast<uint64_t>(K) * elem_bytes;
    const uint64_t max_rows = std::max<uint64_t>(1, ctx.max_buffer / std::max<uint64_t>(1, row_bytes));
    try {
        for (uint32_t r = 0; r < N;) {
            const uint32_t rows = static_cast<uint32_t>(std::min<uint64_t>(max_rows, N - r));
            Matrix::Part p;
            p.row0 = r;
            p.rows = rows;
            p.w = ctx.alloc(static_cast<uint64_t>(rows) * row_bytes, Mem::Device, true);
            ctx.upload(p.w, 0, raw + static_cast<uint64_t>(r) * row_bytes, static_cast<uint64_t>(rows) * row_bytes);
            m.parts.push_back(p);
            r += rows;
        }
    } catch (...) {
        free_matrix(ctx, m);
        throw;
    }
    return m;
}

/* Load a 4D Conv2d kernel [N, C, kh, kw] as a 2D Matrix [N, C*kh*kw] (plus optional bias). */
Matrix load_conv2d_matrix(Context& ctx, TensorModel& st, const std::string& base,
                          uint32_t N, uint32_t C, uint32_t kh, uint32_t kw) {
    const std::string wname = base + ".weight";
    Tensor* w = st.find(wname);
    if (!w) refuse("the model has no " + wname);
    if (w->shape != std::vector<uint64_t>{N, C, kh, kw}) refuse(wname + " has an unexpected shape");
    const uint32_t fmt = float_fmt(w->dtype, wname);
    w->used = true;
    const uint32_t K = C * kh * kw;
    Matrix m = upload_dense_matrix(ctx, w->data, fmt, N, K);
    try {
        if (st.find(base + ".bias")) m.bias = load_vector(ctx, st, base + ".bias", N);
    } catch (...) {
        free_matrix(ctx, m);
        throw;
    }
    return m;
}

/* Load a 2D tensor [K, N] transposed into a Matrix [N, K] (for matmul(x, W) where W is [K, N]). */
Matrix load_transposed_matrix(Context& ctx, TensorModel& st, const std::string& name, uint32_t N, uint32_t K) {
    Tensor* w = st.find(name);
    if (!w) refuse("the model has no " + name);
    if (w->shape != std::vector<uint64_t>{K, N}) refuse(name + " has an unexpected shape");
    const uint32_t fmt = float_fmt(w->dtype, name);
    w->used = true;
    const size_t eb = (fmt == FMT_F32) ? 4u : 2u;
    std::vector<uint8_t> trans(static_cast<size_t>(N) * K * eb);
    for (uint32_t k = 0; k < K; ++k) {
        for (uint32_t n = 0; n < N; ++n) {
            const size_t src = (static_cast<size_t>(k) * N + n) * eb;
            const size_t dst = (static_cast<size_t>(n) * K + k) * eb;
            std::memcpy(trans.data() + dst, w->data + src, eb);
        }
    }
    return upload_dense_matrix(ctx, trans.data(), fmt, N, K);
}

/* Load a 2D FP32/FP16/BF16 table [rows, cols] into a flat FP32 device buffer. */
Buf load_f32_table(Context& ctx, TensorModel& st, const std::string& name, uint64_t rows, uint64_t cols) {
    Tensor* t = st.find(name);
    if (!t) refuse("the model has no " + name);
    if (t->shape != std::vector<uint64_t>{rows, cols}) refuse(name + " has an unexpected shape");
    if (t->dtype != "F32" && t->dtype != "BF16" && t->dtype != "F16") refuse(name + ": type " + t->dtype + " isn't supported here");
    t->used = true;
    const uint64_t n = rows * cols;
    std::vector<float> v(n);
    if (t->dtype == "F32") std::memcpy(v.data(), t->data, n * 4);
    else for (uint64_t i = 0; i < n; ++i) v[i] = unpack_elem(t->data, t->dtype, i);
    Buf b = ctx.alloc(n * 4, Mem::Device, true);
    ctx.upload(b, 0, v.data(), n * 4);
    return b;
}

uint32_t exact_isqrt(uint32_t v, const char* what) {
    const uint32_t r = static_cast<uint32_t>(std::lround(std::sqrt(static_cast<double>(v))));
    if (r == 0 || r * r != v) refuse(std::string("config.json: ") + what + " must be a positive square");
    return r;
}

} // namespace

SiglipVisionEncoder::SiglipVisionEncoder(Context& ctx, TensorModel& st, const Json& root, uint32_t text_hidden)
    : ctx_(ctx) {
    try { load(st, root, text_hidden); } catch (...) { release(); throw; }
}

SiglipVisionEncoder::~SiglipVisionEncoder() { release(); }

void SiglipVisionEncoder::release() {
    ctx_.free_cmd(cb_);
    ctx_.free_pool(pool_);
    pool_sets_ = 0;
    free_matrix(ctx_, patch_embed_);
    free_matrix(ctx_, mm_proj_);
    for (Layer& l : layers_) {
        for (Buf* b : {&l.ln1_w, &l.ln1_b, &l.ln2_w, &l.ln2_b}) ctx_.free(*b);
        for (Matrix* m : {&l.q, &l.k, &l.v, &l.o, &l.fc1, &l.fc2}) free_matrix(ctx_, *m);
    }
    layers_.clear();
    for (Buf* b : {&pos_embed_, &post_ln_w_, &post_ln_b_, &mm_norm_,
                   &patches_in_, &x_, &norm_, &q_, &k_, &v_, &attn_, &o_,
                   &mlp_, &mlp_act_, &pooled_, &pooled_norm_, &proj_out_, &readback_}) {
        ctx_.free(*b);
    }
}

void SiglipVisionEncoder::load(TensorModel& st, const Json& root, uint32_t text_hidden) {
    const Json* vc = root.get("vision_config");
    if (!vc || vc->kind != Json::Object) refuse("config.json: vision requested without vision_config");
    const std::string vtype = cfg_str(vc, "model_type", "siglip_vision_model");
    if (vtype != "siglip_vision_model") {
        refuse("vision model type '" + vtype + "' isn't supported on Vulkan yet (siglip_vision_model is)");
    }
    const std::string act = cfg_str(vc, "hidden_act", "gelu_pytorch_tanh");
    if (act != "gelu_pytorch_tanh") refuse("vision activation '" + act + "' isn't supported yet");

    H_ = cfg_u32(*vc, "hidden_size", 1152, 1u << 16);
    inter_ = cfg_u32(*vc, "intermediate_size", 4304, 1u << 18);
    L_ = cfg_u32(*vc, "num_hidden_layers", 27, 256);
    heads_ = cfg_u32(*vc, "num_attention_heads", 16, 256);
    if (H_ % heads_ != 0) refuse("config.json: vision hidden_size must divide evenly by num_attention_heads");
    Hd_ = H_ / heads_;
    if (Hd_ == 0 || Hd_ > 512) refuse("config.json: vision head_dim out of range (1..512)");
    image_size_ = cfg_u32(*vc, "image_size", 896, 8192);
    patch_size_ = cfg_u32(*vc, "patch_size", 14, 256);
    channels_ = cfg_u32(*vc, "num_channels", 3, 16);
    if (image_size_ % patch_size_ != 0) refuse("config.json: vision image_size must be divisible by patch_size");
    grid_ = image_size_ / patch_size_;
    num_patches_ = grid_ * grid_;
    if (num_patches_ > ctx_.max_groups_x() || num_patches_ > 65535u ||
        (static_cast<uint64_t>(num_patches_) * H_ + 255u) / 256u > ctx_.max_groups_x()) {
        refuse("vision patch count exceeds this Vulkan device's workgroup limit");
    }
    eps_ = static_cast<float>(cfg_num(vc, "layer_norm_eps", 1e-6));
    attn_scale_ = static_cast<float>(1.0 / std::sqrt(static_cast<double>(Hd_)));

    mm_tokens_ = cfg_u32(root, "mm_tokens_per_image", 256, 65536);
    tokens_per_side_ = exact_isqrt(mm_tokens_, "mm_tokens_per_image");
    if (grid_ % tokens_per_side_ != 0) refuse("config.json: vision patch grid must divide evenly by sqrt(mm_tokens_per_image)");
    pool_k_ = grid_ / tokens_per_side_;
    H_text_ = text_hidden;

    /* Detect safetensors prefix layout across HF transformers 4.x and 5.x checkpoints. */
    std::string vp;
    for (const char* cand : {"model.vision_tower.", "model.vision_tower.vision_model.",
                             "vision_tower.vision_model.", "vision_tower."}) {
        if (st.find(std::string(cand) + "embeddings.patch_embedding.weight")) { vp = cand; break; }
    }
    if (vp.empty()) refuse("the model has no vision_tower patch_embedding.weight");

    std::string mp;
    for (const char* cand : {"model.multi_modal_projector.", "multi_modal_projector."}) {
        if (st.find(std::string(cand) + "mm_input_projection_weight")) { mp = cand; break; }
    }
    if (mp.empty()) refuse("the model has no multi_modal_projector.mm_input_projection_weight");

    patch_embed_ = load_conv2d_matrix(ctx_, st, vp + "embeddings.patch_embedding", H_, channels_, patch_size_, patch_size_);
    pos_embed_ = load_f32_table(ctx_, st, vp + "embeddings.position_embedding.weight", num_patches_, H_);

    uint32_t sets = static_cast<uint32_t>(patch_embed_.parts.size()) + 3; /* patch_embed (+bias) + pos_add + post_ln */
    const uint32_t sdpa_chunks = (num_patches_ + 255u) / 256u;
    layers_.resize(L_);
    for (uint32_t i = 0; i < L_; ++i) {
        const std::string lp = vp + "encoder.layers." + std::to_string(i) + ".";
        Layer& l = layers_[i];
        l.ln1_w = load_vector(ctx_, st, lp + "layer_norm1.weight", H_);
        l.ln1_b = load_vector(ctx_, st, lp + "layer_norm1.bias", H_);
        l.q = load_matrix(ctx_, st, lp + "self_attn.q_proj", H_, H_, true);
        l.k = load_matrix(ctx_, st, lp + "self_attn.k_proj", H_, H_, true);
        l.v = load_matrix(ctx_, st, lp + "self_attn.v_proj", H_, H_, true);
        l.o = load_matrix(ctx_, st, lp + "self_attn.out_proj", H_, H_, true);
        l.ln2_w = load_vector(ctx_, st, lp + "layer_norm2.weight", H_);
        l.ln2_b = load_vector(ctx_, st, lp + "layer_norm2.bias", H_);
        l.fc1 = load_matrix(ctx_, st, lp + "mlp.fc1", inter_, H_, true);
        l.fc2 = load_matrix(ctx_, st, lp + "mlp.fc2", H_, inter_, true);
        sets += 5 + sdpa_chunks; /* 2 LN + chunked SDPA + GELU + 2 residual adds */
        for (const Matrix* m : {&l.q, &l.k, &l.v, &l.o, &l.fc1, &l.fc2}) {
            sets += static_cast<uint32_t>(m->parts.size()) + 1; /* +1 for bias */
        }
    }

    post_ln_w_ = load_vector(ctx_, st, vp + "post_layernorm.weight", H_);
    post_ln_b_ = load_vector(ctx_, st, vp + "post_layernorm.bias", H_);
    mm_norm_ = load_vector(ctx_, st, mp + "mm_soft_emb_norm.weight", H_);
    mm_proj_ = load_transposed_matrix(ctx_, st, mp + "mm_input_projection_weight", H_text_, H_);
    sets += 2 + static_cast<uint32_t>(mm_proj_.parts.size()) + 1; /* avgpool + rmsnorm + mm_proj */

    /* Gemma 3 VLM does not run SigLIP's classification pooling head, though checkpoints may store it. */
    const std::string head_prefix = vp + "head.";
    for (const auto& kv : st.all()) {
        if (kv.first.compare(0, head_prefix.size(), head_prefix) == 0) {
            if (Tensor* t = st.find(kv.first)) t->used = true;
        }
    }

    const uint64_t patch_dim = static_cast<uint64_t>(channels_) * patch_size_ * patch_size_;
    const uint64_t vis_bytes = static_cast<uint64_t>(num_patches_) * H_ * 4;
    const uint64_t mlp_bytes = static_cast<uint64_t>(num_patches_) * inter_ * 4;
    const uint64_t mm_vis_bytes = static_cast<uint64_t>(mm_tokens_) * H_ * 4;
    const uint64_t mm_out_bytes = static_cast<uint64_t>(mm_tokens_) * H_text_ * 4;

    patches_in_ = ctx_.alloc(static_cast<uint64_t>(num_patches_) * patch_dim * 4, Mem::Upload);
    x_ = ctx_.alloc(vis_bytes, Mem::Device);
    norm_ = ctx_.alloc(vis_bytes, Mem::Device);
    q_ = ctx_.alloc(vis_bytes, Mem::Device);
    k_ = ctx_.alloc(vis_bytes, Mem::Device);
    v_ = ctx_.alloc(vis_bytes, Mem::Device);
    attn_ = ctx_.alloc(vis_bytes, Mem::Device);
    o_ = ctx_.alloc(vis_bytes, Mem::Device);
    mlp_ = ctx_.alloc(mlp_bytes, Mem::Device);
    mlp_act_ = ctx_.alloc(mlp_bytes, Mem::Device);
    pooled_ = ctx_.alloc(mm_vis_bytes, Mem::Device);
    pooled_norm_ = ctx_.alloc(mm_vis_bytes, Mem::Device);
    proj_out_ = ctx_.alloc(mm_out_bytes, Mem::Device);
    readback_ = ctx_.alloc(mm_out_bytes, Mem::Readback);

    cb_ = ctx_.new_cmd();
    pool_ = ctx_.new_pool(sets);
    pool_sets_ = sets;
}

void SiglipVisionEncoder::record_layer(VkCommandBuffer cb, VkDescriptorPool pool, uint32_t li, double& slowest_ms) {
    const Layer& l = layers_[li];
    const uint32_t vis_count = num_patches_ * H_;
    const uint32_t gelu_pc[2] = {num_patches_, inter_};
    const struct { uint32_t M, D, has_bias; float eps; } ln_pc{num_patches_, H_, 1u, eps_};
    const struct { uint32_t count; float mult; } res_pc{vis_count, 1.0f};
    constexpr uint32_t sdpa_chunk = 256u;
    const auto submit = [&] {
        const auto t0 = std::chrono::steady_clock::now();
        ctx_.end_submit_wait(cb);
        slowest_ms = std::max(slowest_ms, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    };

    ctx_.dispatch(cb, pool, PIPE_VISION_LAYERNORM, {&x_, &l.ln1_w, &l.ln1_b, &norm_}, &ln_pc, sizeof(ln_pc), num_patches_);
    ctx_.compute_barrier(cb);

    record_linear(ctx_, cb, pool, l.q, norm_, q_, num_patches_, 0);
    record_linear(ctx_, cb, pool, l.k, norm_, k_, num_patches_, 0);
    record_linear(ctx_, cb, pool, l.v, norm_, v_, num_patches_, 0);
    ctx_.compute_barrier(cb);

    if (num_patches_ > sdpa_chunk) {
        /* Split large full-attention grids across submissions (256 query rows each) so slow/iGPU drivers never TDR. */
        submit();
        for (uint32_t r0 = 0; r0 < num_patches_; r0 += sdpa_chunk) {
            const uint32_t rows = std::min(sdpa_chunk, num_patches_ - r0);
            const struct { uint32_t N, H, Hd; float scale; uint32_t row0; } sdpa_pc{num_patches_, heads_, Hd_, attn_scale_, r0};
            ctx_.begin(cb, true);
            ctx_.dispatch(cb, pool, PIPE_VISION_SDPA_FULL, {&q_, &k_, &v_, &attn_}, &sdpa_pc, sizeof(sdpa_pc), heads_, rows);
            submit();
        }
        ctx_.begin(cb, true);
    } else {
        const struct { uint32_t N, H, Hd; float scale; uint32_t row0; } sdpa_pc{num_patches_, heads_, Hd_, attn_scale_, 0u};
        ctx_.dispatch(cb, pool, PIPE_VISION_SDPA_FULL, {&q_, &k_, &v_, &attn_}, &sdpa_pc, sizeof(sdpa_pc), heads_, num_patches_);
        ctx_.compute_barrier(cb);
    }

    record_linear(ctx_, cb, pool, l.o, attn_, o_, num_patches_, 0);
    ctx_.compute_barrier(cb);

    ctx_.dispatch(cb, pool, PIPE_RESIDUAL_ADD, {&x_, &o_}, &res_pc, sizeof(res_pc), (vis_count + 255) / 256);
    ctx_.compute_barrier(cb);

    ctx_.dispatch(cb, pool, PIPE_VISION_LAYERNORM, {&x_, &l.ln2_w, &l.ln2_b, &norm_}, &ln_pc, sizeof(ln_pc), num_patches_);
    ctx_.compute_barrier(cb);

    record_linear(ctx_, cb, pool, l.fc1, norm_, mlp_, num_patches_, 0);
    ctx_.compute_barrier(cb);

    ctx_.dispatch(cb, pool, PIPE_VISION_GELU_TANH, {&mlp_, &mlp_act_}, gelu_pc, sizeof(gelu_pc), (inter_ + 255) / 256, num_patches_);
    ctx_.compute_barrier(cb);

    record_linear(ctx_, cb, pool, l.fc2, mlp_act_, o_, num_patches_, 0);
    ctx_.compute_barrier(cb);

    ctx_.dispatch(cb, pool, PIPE_RESIDUAL_ADD, {&x_, &o_}, &res_pc, sizeof(res_pc), (vis_count + 255) / 256);
    ctx_.compute_barrier(cb);
}

void SiglipVisionEncoder::encode(const float* rgb_chw, uint32_t height, uint32_t width, float* out_embeds) {
    if (!rgb_chw || !out_embeds) throw std::invalid_argument("vision encode requires input pixels and output buffer");
    if (height != image_size_ || width != image_size_) {
        throw std::invalid_argument("vision input must be " + std::to_string(image_size_) + "x" + std::to_string(image_size_));
    }

    /* Pack CHW [C, H, W] -> patch rows [grid*grid, C*P*P] matching Conv2d kernel [H_vis, C, P, P]. */
    float* dst = reinterpret_cast<float*>(patches_in_.mapped);
    const size_t plane = static_cast<size_t>(height) * width;
    const size_t patch_dim = static_cast<size_t>(channels_) * patch_size_ * patch_size_;
    for (uint32_t gy = 0; gy < grid_; ++gy) {
        for (uint32_t gx = 0; gx < grid_; ++gx) {
            float* row = dst + (static_cast<size_t>(gy) * grid_ + gx) * patch_dim;
            size_t off = 0;
            for (uint32_t c = 0; c < channels_; ++c) {
                const float* ch = rgb_chw + c * plane;
                for (uint32_t py = 0; py < patch_size_; ++py) {
                    const float* line = ch + static_cast<size_t>(gy * patch_size_ + py) * width + gx * patch_size_;
                    std::memcpy(row + off, line, patch_size_ * sizeof(float));
                    off += patch_size_;
                }
            }
        }
    }

    ctx_.reset_pool(pool_);
    const uint32_t vis_count = num_patches_ * H_;
    const struct { uint32_t count; float mult; } res_pc{vis_count, 1.0f};
    const struct { uint32_t M, D, has_bias; float eps; } ln_pc{num_patches_, H_, 1u, eps_};
    const struct { uint32_t grid_h, grid_w, D, k, out_w; } pool_pc{grid_, grid_, H_, pool_k_, tokens_per_side_};
    const struct { uint32_t M, D, unit_offset; float eps; uint32_t x_row0; } rms_pc{mm_tokens_, H_, 1u, eps_, 0u};

    /* Split per layer (and per 256-row attention slice) on large patch grids so desktop/iGPU drivers never TDR. */
    const bool split = num_patches_ > 256;
    double slowest_ms = 0.0;
    const auto submit = [&] {
        const auto t0 = std::chrono::steady_clock::now();
        ctx_.end_submit_wait(cb_);
        slowest_ms = std::max(slowest_ms, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    };
    ctx_.begin(cb_, true);
    record_linear(ctx_, cb_, pool_, patch_embed_, patches_in_, x_, num_patches_, 0);
    ctx_.compute_barrier(cb_);
    ctx_.dispatch(cb_, pool_, PIPE_RESIDUAL_ADD, {&x_, &pos_embed_}, &res_pc, sizeof(res_pc), (vis_count + 255) / 256);
    ctx_.compute_barrier(cb_);
    for (uint32_t i = 0; i < L_; ++i) {
        record_layer(cb_, pool_, i, slowest_ms);
        if (split) { submit(); ctx_.begin(cb_, true); }
    }
    ctx_.dispatch(cb_, pool_, PIPE_VISION_LAYERNORM, {&x_, &post_ln_w_, &post_ln_b_, &norm_}, &ln_pc, sizeof(ln_pc), num_patches_);
    ctx_.compute_barrier(cb_);
    ctx_.dispatch(cb_, pool_, PIPE_VISION_AVGPOOL2D, {&norm_, &pooled_}, &pool_pc, sizeof(pool_pc), (H_ + 63) / 64, mm_tokens_);
    ctx_.compute_barrier(cb_);
    ctx_.dispatch(cb_, pool_, PIPE_RMSNORM, {&pooled_, &mm_norm_, &pooled_norm_}, &rms_pc, sizeof(rms_pc), mm_tokens_);
    ctx_.compute_barrier(cb_);
    record_linear(ctx_, cb_, pool_, mm_proj_, pooled_norm_, proj_out_, mm_tokens_, 0);
    ctx_.barrier(cb_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                 VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    const uint64_t out_bytes = static_cast<uint64_t>(mm_tokens_) * H_text_ * 4;
    ctx_.copy(cb_, proj_out_, readback_, out_bytes);
    ctx_.barrier(cb_, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                 VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    submit();
    ctx_.invalidate(readback_);
    std::memcpy(out_embeds, readback_.mapped, out_bytes);
    if (env_u64("BE_VULKAN_VERBOSE", 0)) {
        std::fprintf(stderr, "BloodEngine Vulkan: vision %ux%u (%u patches, %u layers) slowest submission %.1f ms\n",
                     height, width, num_patches_, L_, slowest_ms);
    }
}

} // namespace bloodengine::vulkan

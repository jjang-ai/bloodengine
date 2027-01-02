/*
 * qwen4_model.cpp — loader and forward pass for Qwen4 linear-attention models on Vulkan.
 *
 * The loader refuses what it cannot compute (indexed attention layers, PLE, unsupported activations,
 * malformed or leftover tensors), because running such a model anyway gives fluent nonsense.
 *
 * Licensed under the MIT License.
 */
#include "qwen4_model.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace bloodengine::vulkan {
namespace {

std::string strip_weight_suffix(const std::string& name) {
    static const char kSuffix[] = ".weight";
    const size_t n = sizeof(kSuffix) - 1;
    return (name.size() > n && name.compare(name.size() - n, n, kSuffix) == 0) ? name.substr(0, name.size() - n) : name;
}

float half_to_float(uint16_t h) {
    const int e = (h >> 10) & 31, f = h & 1023;
    const float mag = e == 0 ? std::ldexp(static_cast<float>(f), -24)
                    : e == 31 ? (f ? NAN : INFINITY) : std::ldexp(static_cast<float>(f + 1024), e - 25);
    return (h & 0x8000) ? -mag : mag;
}

struct TensorViews final : public TensorModel {
    void put(const std::string& name, Tensor t) { tensors_.emplace(name, std::move(t)); }
};

Tensor view_tensor(const Tensor& src, std::vector<uint64_t> shape, uint64_t byte_offset, uint64_t bytes) {
    Tensor t;
    t.dtype = src.dtype;
    t.shape = std::move(shape);
    t.data = src.data + byte_offset;
    t.bytes = bytes;
    return t;
}

/* A Qwen4 MoE layer stores its experts as one 3D tensor without a .weight suffix. This splits the
 * tensor into 2D views so the shared weight loader can read every format it supports. */
struct Stack3D {
    Tensor* w = nullptr;
    Tensor* s = nullptr;
    Tensor* b = nullptr;
    Tensor* fs = nullptr;
    uint64_t rows = 0;
    uint64_t w_row = 0;
    uint64_t s_g = 0;
    uint64_t s_row = 0;
    uint64_t fs_count = 0;
    uint64_t fs_elem = 0;
    bool quant = false;
    bool fp8 = false;
};

Stack3D open_stack3d(SafetensorsModel& st, const std::string& base, uint32_t E, uint64_t R, uint64_t K) {
    const std::string wname = st.find(base + ".weight") ? base + ".weight" : base;
    Tensor* w = st.find(wname);
    if (!w) refuse("the model has no " + wname);
    if (w->shape.size() != 3 || w->shape[0] != E || w->shape[1] != R) refuse(wname + " has an unexpected shape");
    if (w->shape[2] == 0) refuse(wname + " has an unexpected shape");
    Stack3D t;
    t.w = w;
    t.rows = uint64_t(E) * R;
    const std::string sb_base = strip_weight_suffix(wname);
    t.s = st.find(sb_base + ".scales");
    t.b = st.find(sb_base + ".biases");
    if (t.s || t.b) {
        if (!t.s || !t.b || w->dtype != "U32") refuse(sb_base + ": only affine weights with scales and biases are supported");
        const bool shaped = t.s->shape.size() == 3 && t.s->shape[0] == E && t.s->shape[1] == R;
        const bool flat = t.s->shape.size() == 2 && t.s->shape[0] == t.rows;
        t.s_g = t.s->shape.empty() ? 0 : t.s->shape.back();
        if ((!shaped && !flat) || t.s_g == 0 || t.s->shape != t.b->shape || t.s->dtype != t.b->dtype) {
            refuse(sb_base + ": scales and biases don't match");
        }
        const uint64_t item = dtype_bytes(t.s->dtype);
        if (item == 0) refuse(sb_base + ".scales: type " + t.s->dtype + " isn't supported here");
        t.s_row = t.s_g * item;
        t.w_row = w->shape[2] * sizeof(uint32_t);
        if (t.rows > UINT64_MAX / t.s_row || t.rows * t.s_row > t.s->bytes ||
            t.rows > UINT64_MAX / t.w_row || t.rows * t.w_row > w->bytes) {
            refuse(wname + " has an unexpected shape");
        }
        t.quant = true;
        t.s->used = t.b->used = true;
    } else if (w->dtype == "F8_E4M3" || w->dtype == "F8_E5M2") {
        if (w->dtype != "F8_E4M3") refuse(wname + ": type " + w->dtype + " isn't supported yet");
        if (w->shape[2] != K) refuse(wname + " has an unexpected shape");
        Tensor* fs = st.find(sb_base + ".weight_scale");
        if (!fs) fs = st.find(sb_base + ".weight_scale_inv");
        if (!fs) refuse(sb_base + ": F8_E4M3 weights need a " + sb_base + ".weight_scale");
        const uint64_t item = dtype_bytes(fs->dtype);
        if (item == 0) refuse(sb_base + ".weight_scale: type " + fs->dtype + " isn't supported here");
        uint64_t count = 1;
        for (const uint64_t dim : fs->shape) count *= dim;
        if (count != 1 && count != t.rows) refuse(sb_base + ".weight_scale: block FP8 scales aren't supported yet");
        fs->used = true;
        t.fs = fs;
        t.fs_count = count;
        t.fs_elem = item;
        t.fp8 = true;
        t.w_row = K;
        if (t.rows > UINT64_MAX / t.w_row || t.rows * t.w_row > w->bytes) refuse(wname + " has an unexpected shape");
    } else {
        if (w->dtype != "BF16" && w->dtype != "F16" && w->dtype != "F32") {
            refuse(wname + ": type " + w->dtype + " isn't supported yet");
        }
        if (w->shape[2] != K) refuse(wname + " has an unexpected shape");
        t.w_row = K * dtype_bytes(w->dtype);
        if (t.rows > UINT64_MAX / t.w_row || t.rows * t.w_row > w->bytes) refuse(wname + " has an unexpected shape");
    }
    w->used = true;
    return t;
}

void put_slice(TensorViews& v, const std::string& base, const Stack3D& t, uint64_t first_row, uint64_t rows) {
    const uint64_t raw_last = t.w->shape[2];
    v.put(base + ".weight", view_tensor(*t.w, {rows, raw_last}, first_row * t.w_row, rows * t.w_row));
    if (t.quant) {
        v.put(base + ".scales", view_tensor(*t.s, {rows, t.s_g}, first_row * t.s_row, rows * t.s_row));
        v.put(base + ".biases", view_tensor(*t.b, {rows, t.s_g}, first_row * t.s_row, rows * t.s_row));
    } else if (t.fp8) {
        if (t.fs_count == 1) v.put(base + ".weight_scale", view_tensor(*t.fs, {1}, 0, t.fs_elem));
        else v.put(base + ".weight_scale", view_tensor(*t.fs, {rows}, first_row * t.fs_elem, rows * t.fs_elem));
    }
}

void load_moe_gate_up(Context& ctx, SafetensorsModel& st, const std::string& base, uint32_t E, uint64_t I, uint64_t K,
                      Matrix& gate, Matrix& up) {
    const uint64_t R = uint64_t(2) * I;
    Stack3D t = open_stack3d(st, base, E, R, K);
    TensorViews views;
    std::vector<std::string> gate_bases, up_bases;
    gate_bases.reserve(E);
    up_bases.reserve(E);
    for (uint32_t e = 0; e < E; ++e) {
        const std::string g = "q4.gate." + std::to_string(e);
        const std::string u = "q4.up." + std::to_string(e);
        put_slice(views, g, t, uint64_t(e) * R, I);
        put_slice(views, u, t, uint64_t(e) * R + I, I);
        gate_bases.push_back(g);
        up_bases.push_back(u);
    }
    gate = load_stack(ctx, views, gate_bases, I, K, false);
    up = load_stack(ctx, views, up_bases, I, K, false);
}

Matrix load_moe_down(Context& ctx, SafetensorsModel& st, const std::string& base, uint32_t E, uint64_t D, uint64_t K) {
    Stack3D t = open_stack3d(st, base, E, D, K);
    const uint64_t rows = uint64_t(E) * D;
    TensorViews views;
    put_slice(views, "q4.down", t, 0, rows);
    return load_matrix(ctx, views, "q4.down", rows, K, false);
}

Buf load_conv_f32(Context& ctx, SafetensorsModel& st, const std::string& name, uint64_t C, uint64_t K) {
    Tensor* t = st.find(name);
    if (!t) refuse("the model has no " + name);
    const std::vector<uint64_t> a = {C, 1, K}, b = {C, K};
    if (t->shape != a && t->shape != b) refuse(name + " has an unexpected shape");
    t->used = true;
    const uint64_t n = C * K;
    std::vector<float> v(static_cast<size_t>(n));
    if (t->dtype == "F32") {
        std::memcpy(v.data(), t->data, static_cast<size_t>(n) * 4);
    } else if (t->dtype == "BF16" || t->dtype == "F16") {
        for (uint64_t i = 0; i < n; ++i) {
            uint16_t h = 0;
            std::memcpy(&h, t->data + 2 * i, 2);
            if (t->dtype == "BF16") {
                const uint32_t u = static_cast<uint32_t>(h) << 16;
                float f = 0.0f;
                std::memcpy(&f, &u, 4);
                v[static_cast<size_t>(i)] = f;
            } else {
                v[static_cast<size_t>(i)] = half_to_float(h);
            }
        }
    } else {
        refuse(name + ": type " + t->dtype + " isn't supported here");
    }
    Buf buf = ctx.alloc(n * 4, Mem::Device, true);
    try {
        ctx.upload(buf, 0, v.data(), n * 4);
    } catch (...) {
        ctx.free(buf);
        throw;
    }
    return buf;
}

uint64_t parts_of(const Matrix& m) { return m.parts.size(); }
uint64_t recorded_parts_of(const Matrix& m) { return m.parts.size() + (m.bias.buf ? 1u : 0u); }

} // namespace

Qwen4Model::Qwen4Model(const std::string& dir, uint32_t max_context) {
    try { load(dir, max_context); } catch (...) { release(); throw; }
}

Qwen4Model::~Qwen4Model() { release(); }

void Qwen4Model::release() {
    ctx_.free_cmd(cb_);
    ctx_.free_pool(pool_);
    free_matrix(ctx_, embed_);
    free_matrix(ctx_, head_);
    for (Layer& l : layers_) {
        for (Buf* b : {&l.attn_hc_norm, &l.gdn_norm, &l.A_log, &l.dt_bias, &l.conv_w, &l.conv_state, &l.gdn_state, &l.mlp_hc_norm}) {
            ctx_.free(*b);
        }
        for (Matrix* m : {&l.attn_mix_down, &l.attn_mix_up, &l.attn_inject, &l.in_qkv, &l.in_z, &l.in_b, &l.in_a, &l.out_proj,
                          &l.mlp_mix_down, &l.mlp_mix_up, &l.mlp_inject, &l.gate, &l.up, &l.down, &l.router,
                          &l.exp_gate, &l.exp_up, &l.exp_down, &l.sh_gate, &l.sh_up, &l.sh_down, &l.sh_gate_scalar}) {
            free_matrix(ctx_, *m);
        }
    }
    layers_.clear();
    ctx_.free(final_hc_norm);
    free_matrix(ctx_, final_mix_down);
    free_matrix(ctx_, final_mix_up);
    for (Buf* b : {&rows_, &x_emb_, &h_, &hc_normed_, &hc_low_, &hc_mix_raw_, &x_sub_, &hc_inj_raw_,
                   &qkv_proj_, &qkv_, &z_, &bproj_, &aproj_, &gdn_y_, &gdn_out_, &sub_out_,
                   &gate_, &up_, &act_, &router_, &expert_ids_, &expert_w_, &exp_gate_, &exp_up_, &exp_act_, &exp_out_,
                   &sh_gate_, &sh_up_, &sh_act_, &sh_out_, &sh_logit_, &logits_, &logits_back_, &out_tok_, &zero_, &dummy_}) {
        ctx_.free(*b);
    }
}

void Qwen4Model::reset_state() {
    if (!zero_.buf || !cb_) return;
    const uint64_t conv_len = K_conv_ > 0 ? K_conv_ - 1 : 0;
    const uint64_t conv_bytes = conv_len * conv_dim_ * 4;
    const uint64_t gdn_bytes = uint64_t(H_v_) * D_k_ * D_v_ * 4;
    if (!conv_bytes && !gdn_bytes) return;
    ctx_.begin(cb_, true);
    for (Layer& l : layers_) {
        if (conv_bytes) ctx_.copy(cb_, zero_, l.conv_state, conv_bytes);
        if (gdn_bytes) ctx_.copy(cb_, zero_, l.gdn_state, gdn_bytes);
    }
    ctx_.barrier(cb_, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    ctx_.end_submit_wait(cb_);
}

void Qwen4Model::load(const std::string& dir, uint32_t max_context) {
    std::string text;
    if (!read_text_file(dir + "/config.json", text)) refuse("no config.json in " + dir + " (GGUF files aren't supported on Vulkan yet)");
    const Json root = JsonParser::parse(text.data(), text.size());
    const std::string root_type = cfg_str(&root, "model_type", "");
    const bool root_ok = root_type == "qwen4" || root_type == "qwen4_text" || root_type == "qwen4_moe" ||
                         root_type == "qwen4_moe_text" || root_type == "qwen4_exp" || root_type == "qwen4_exp_text";
    if (!root_ok) refuse("model type '" + root_type + "' isn't supported on Vulkan yet");
    const Json* inner = root.get("text_config");
    if (inner && inner->kind != Json::Object) refuse("config.json: text_config must be an object");
    const Json& cfg = inner ? *inner : root;
    const std::string base_type = cfg_str(&cfg, "model_type", root_type.c_str());
    moe_ = base_type == "qwen4_moe_text" || base_type == "qwen4_moe" || base_type == "qwen4_exp_text" || base_type == "qwen4_exp";

    D_ = cfg_u32(cfg, "hidden_size", 0, 1u << 20);
    L_ = cfg_u32(cfg, "num_hidden_layers", 0, 4096);
    V_ = cfg_u32(cfg, "vocab_size", 0, 1u << 24);
    eps_ = static_cast<float>(cfg_num(&cfg, "rms_norm_eps", 1e-6));
    if (!(eps_ > 0.0f) || !std::isfinite(eps_)) refuse("config.json: rms_norm_eps must be above 0");
    hc_ = cfg_u32(cfg, "hc_count", 4, 4096);
    if (hc_ < 2) refuse("config.json: hc_count must be above 1");
    hc_lowrank_ = cfg_u32(cfg, "hc_lowrank", 320, 1u << 20);
    K_conv_ = cfg_u32(cfg, "linear_conv_kernel_dim", 4, 8);
    D_k_ = cfg_u32(cfg, "linear_key_head_dim", 128, 256);
    D_v_ = cfg_u32(cfg, "linear_value_head_dim", 128, 1u << 20);
    H_k_ = cfg_u32(cfg, "linear_num_key_heads", 16, 65535);
    H_v_ = cfg_u32(cfg, "linear_num_value_heads", 32, 65535);
    if (H_v_ < H_k_ || H_v_ % H_k_ != 0) refuse("config.json: linear value heads must be a multiple of key heads");

    const std::string hidden_act = cfg_str(&cfg, "hidden_act", "silu");
    if (hidden_act != "silu" && hidden_act != "swish") refuse("activation '" + hidden_act + "' isn't supported yet");
    std::string gate_type = cfg_str(&cfg, "output_gate_type", "");
    if (gate_type.empty()) gate_type = hidden_act;
    if (gate_type == "sigmoid") z_sigmoid_ = true;
    else if (gate_type == "silu" || gate_type == "swish") z_sigmoid_ = false;
    else refuse("output gate activation '" + gate_type + "' isn't supported yet");

    if (const Json* lt = cfg.get("layer_types")) {
        if (lt->kind != Json::Array || lt->arr.size() != L_) refuse("config.json: layer_types doesn't match the number of layers");
        for (const Json& v : lt->arr) {
            if (v.kind != Json::String || v.str != "linear_attention") {
                refuse("layer type '" + (v.kind == Json::String ? v.str : std::string("?")) + "' isn't supported yet");
            }
        }
    } else {
        const Json* fi = cfg.get("full_attention_interval");
        const uint64_t interval = fi ? fi->as_u64("full_attention_interval") : 4;
        for (uint32_t i = 0; i < L_; ++i) {
            if (interval == 0 || (i + 1) % interval == 0) refuse("config.json: only linear_attention layers are supported yet");
        }
    }
    if (const Json* ple = cfg.get("ple_layer_ids")) {
        if (ple->kind != Json::Array || !ple->arr.empty()) refuse("config.json: PLE layers aren't supported yet");
    }

    if (!moe_) {
        inter_ = cfg_u32(cfg, "intermediate_size", 0, 1u << 22);
    } else {
        experts_ = cfg_u32(cfg, "num_experts", 512, 4096);
        chosen_ = cfg_u32(cfg, "num_experts_per_tok", 10, experts_);
        moe_inter_ = cfg_u32(cfg, "moe_intermediate_size", 512, 1u << 22);
        shared_inter_ = cfg_u32(cfg, "shared_expert_intermediate_size", 512, 1u << 22);
        norm_topk_ = cfg_bool(cfg, "norm_topk_prob", false);
    }

    const uint64_t conv_dim64 = 2u * uint64_t(H_k_) * D_k_ + uint64_t(H_v_) * D_v_;
    const uint64_t v_dim64 = uint64_t(H_v_) * D_v_;
    if (conv_dim64 > UINT32_MAX || v_dim64 > UINT32_MAX) refuse("config.json: linear attention dimensions are too large");
    conv_dim_ = static_cast<uint32_t>(conv_dim64);
    v_dim_ = static_cast<uint32_t>(v_dim64);

    const uint32_t trained = cfg_u32(cfg, "max_position_embeddings", 32768, UINT32_MAX);
    max_seq_ = max_context ? max_context : trained;
    if (max_seq_ > (1u << 24)) max_seq_ = 1u << 24;

    SafetensorsModel st(dir);

    std::string front = "model.";
    if (st.find("model.language_model.embed_tokens.weight")) front = "model.language_model.";
    else if (st.find("language_model.model.embed_tokens.weight")) front = "language_model.model.";

    const bool cfg_tied = cfg_bool(cfg, "tie_word_embeddings", false);
    std::string head_base;
    if (st.find("lm_head.weight")) head_base = "lm_head";
    else if (st.find(front + "lm_head.weight")) head_base = front + "lm_head";
    else if (st.find("language_model.lm_head.weight")) head_base = "language_model.lm_head";
    tied_ = cfg_tied || head_base.empty();
    if (!tied_) head_ = load_matrix(ctx_, st, head_base, V_, D_, false);
    embed_ = load_matrix(ctx_, st, front + "embed_tokens", V_, D_, false);

    layers_.resize(L_);
    for (uint32_t i = 0; i < L_; ++i) {
        const std::string p = front + "layers." + std::to_string(i) + ".";
        Layer& l = layers_[i];
        const uint64_t hcs = uint64_t(hc_) * D_;
        l.attn_hc_norm = load_vector(ctx_, st, p + "attn_hyper_connection.hc_norm.weight", hcs);
        l.attn_mix_down = load_matrix(ctx_, st, p + "attn_hyper_connection.input_mix_weight_down", hc_lowrank_, hcs, false);
        l.attn_mix_up = load_matrix(ctx_, st, p + "attn_hyper_connection.input_mix_weight_up", hcs, hc_lowrank_, false);
        l.attn_inject = load_matrix(ctx_, st, p + "attn_hyper_connection.block_inject_weight", hc_, hcs, false);
        l.in_qkv = load_matrix(ctx_, st, p + "linear_attn.in_proj_qkv", conv_dim_, D_, false);
        l.in_z = load_matrix(ctx_, st, p + "linear_attn.in_proj_z", v_dim_, D_, false);
        l.in_b = load_matrix(ctx_, st, p + "linear_attn.in_proj_b", H_v_, D_, false);
        l.in_a = load_matrix(ctx_, st, p + "linear_attn.in_proj_a", H_v_, D_, false);
        l.out_proj = load_matrix(ctx_, st, p + "linear_attn.out_proj", D_, v_dim_, false);
        l.conv_w = load_conv_f32(ctx_, st, p + "linear_attn.conv1d.weight", conv_dim_, K_conv_);
        l.A_log = load_vector(ctx_, st, p + "linear_attn.A_log", H_v_);
        l.dt_bias = load_vector(ctx_, st, p + "linear_attn.dt_bias", H_v_);
        l.gdn_norm = load_vector(ctx_, st, p + "linear_attn.norm.weight", D_v_);
        l.conv_state = ctx_.alloc(uint64_t(K_conv_ - 1) * conv_dim_ * 4, Mem::Device);
        l.gdn_state = ctx_.alloc(uint64_t(H_v_) * D_k_ * D_v_ * 4, Mem::Device);

        l.mlp_hc_norm = load_vector(ctx_, st, p + "mlp_hyper_connection.hc_norm.weight", hcs);
        l.mlp_mix_down = load_matrix(ctx_, st, p + "mlp_hyper_connection.input_mix_weight_down", hc_lowrank_, hcs, false);
        l.mlp_mix_up = load_matrix(ctx_, st, p + "mlp_hyper_connection.input_mix_weight_up", hcs, hc_lowrank_, false);
        l.mlp_inject = load_matrix(ctx_, st, p + "mlp_hyper_connection.block_inject_weight", hc_, hcs, false);

        if (!moe_) {
            l.gate = load_matrix(ctx_, st, p + "mlp.gate_proj", inter_, D_, false);
            l.up = load_matrix(ctx_, st, p + "mlp.up_proj", inter_, D_, false);
            l.down = load_matrix(ctx_, st, p + "mlp.down_proj", D_, inter_, false);
        } else {
            l.router = load_matrix(ctx_, st, p + "mlp.gate", experts_, D_, false);
            const bool stacked = st.find(p + "mlp.experts.gate_up_proj") != nullptr ||
                                 st.find(p + "mlp.experts.gate_up_proj.weight") != nullptr;
            if (stacked) {
                load_moe_gate_up(ctx_, st, p + "mlp.experts.gate_up_proj", experts_, moe_inter_, D_, l.exp_gate, l.exp_up);
                l.exp_down = load_moe_down(ctx_, st, p + "mlp.experts.down_proj", experts_, D_, moe_inter_);
            } else {
                std::vector<std::string> gate_bases, up_bases, down_bases;
                gate_bases.reserve(experts_);
                up_bases.reserve(experts_);
                down_bases.reserve(experts_);
                for (uint32_t e = 0; e < experts_; ++e) {
                    const std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
                    gate_bases.push_back(ep + "gate_proj");
                    up_bases.push_back(ep + "up_proj");
                    down_bases.push_back(ep + "down_proj");
                }
                l.exp_gate = load_stack(ctx_, st, gate_bases, moe_inter_, D_, false);
                l.exp_up = load_stack(ctx_, st, up_bases, moe_inter_, D_, false);
                l.exp_down = load_stack(ctx_, st, down_bases, D_, moe_inter_, false);
            }
            l.sh_gate = load_matrix(ctx_, st, p + "mlp.shared_expert.gate_proj", shared_inter_, D_, false);
            l.sh_up = load_matrix(ctx_, st, p + "mlp.shared_expert.up_proj", shared_inter_, D_, false);
            l.sh_down = load_matrix(ctx_, st, p + "mlp.shared_expert.down_proj", D_, shared_inter_, false);
            l.sh_gate_scalar = load_matrix(ctx_, st, p + "mlp.shared_expert_gate", 1, D_, false);
        }
    }
    final_hc_norm = load_vector(ctx_, st, front + "hyper_connection_mixer.hc_norm.weight", uint64_t(hc_) * D_);
    final_mix_down = load_matrix(ctx_, st, front + "hyper_connection_mixer.input_mix_weight_down", hc_lowrank_, uint64_t(hc_) * D_, false);
    final_mix_up = load_matrix(ctx_, st, front + "hyper_connection_mixer.input_mix_weight_up", uint64_t(hc_) * D_, hc_lowrank_, false);

    for (const auto& kv : st.all()) {
        const std::string& n = kv.first;
        if (kv.second.used) continue;
        if (n.size() > 19 && n.compare(n.size() - 19, 19, "rotary_emb.inv_freq") == 0) continue;
        if (n.size() > 12 && n.compare(n.size() - 12, 12, ".input_scale") == 0) continue;
        if (inner && (n.rfind("model.visual.", 0) == 0 || n.rfind("visual.", 0) == 0 ||
                      n.rfind("vision_tower.", 0) == 0 || n.rfind("multi_modal_projector.", 0) == 0)) continue;
        if (tied_ && !head_base.empty() && n.rfind(head_base + ".", 0) == 0) continue;
        refuse("the model holds " + n + ", which this engine doesn't know how to use");
    }

    /* Limits: chunk size, scratch memory, and workgroup counts (Vulkan guarantees at least 65535). */
    const uint64_t requested = std::min<uint64_t>(std::max<uint64_t>(env_u64("BE_PREFILL_CHUNK", 256), 1), 4096);
    uint64_t wsum = 0;
    auto addw = [&](uint64_t w) { wsum += w; };
    addw(D_);
    addw(uint64_t(hc_) * D_);
    addw(uint64_t(hc_) * D_);
    addw(hc_lowrank_);
    addw(uint64_t(hc_) * D_);
    addw(D_);
    addw(hc_);
    addw(conv_dim_);
    addw(conv_dim_);
    addw(v_dim_);
    addw(H_v_);
    addw(H_v_);
    addw(v_dim_);
    addw(v_dim_);
    addw(D_);
    if (!moe_) {
        addw(inter_); addw(inter_); addw(inter_);
    } else {
        addw(experts_);
        addw(chosen_);
        addw(chosen_);
        addw(uint64_t(chosen_) * moe_inter_);
        addw(uint64_t(chosen_) * moe_inter_);
        addw(uint64_t(chosen_) * moe_inter_);
        addw(uint64_t(chosen_) * D_);
        addw(shared_inter_);
        addw(shared_inter_);
        addw(shared_inter_);
        addw(D_);
        addw(1);
    }
    const uint64_t per_row_bytes = wsum * 4 + 16;
    uint64_t cap = requested;
    if (per_row_bytes) cap = std::min(cap, ctx_.max_buffer / per_row_bytes);
    cap = std::min<uint64_t>(cap, 65535);
    if (hc_ && D_) cap = std::min(cap, (uint64_t(65535) * 64) / (uint64_t(hc_) * D_));
    cap = std::min(cap, (uint64_t(65535) * 64) / hc_lowrank_);
    cap = std::min(cap, (uint64_t(65535) * 64) / D_);
    cap = std::min(cap, (uint64_t(65535) * 256) / D_);
    const uint64_t sw_width = moe_ ? uint64_t(chosen_) * moe_inter_ : inter_;
    if (sw_width) cap = std::min(cap, (uint64_t(65535) * 256) / sw_width);
    if (moe_) cap = std::min<uint64_t>(cap, 65535u / std::max(chosen_, 1u));
    if (cap == 0) refuse("this device's limits are too small for a Qwen4 step");
    cap_ = static_cast<uint32_t>(cap);
    if (uint64_t(V_) * 4 > ctx_.max_buffer) refuse("vocab_size is larger than this device's buffers");

    auto scratch = [&](uint64_t width) { return ctx_.alloc(uint64_t(cap_) * width * 4, Mem::Device); };
    rows_ = ctx_.alloc(uint64_t(cap_) * 16, Mem::Upload);
    x_emb_ = scratch(D_);
    h_ = scratch(uint64_t(hc_) * D_);
    hc_normed_ = scratch(uint64_t(hc_) * D_);
    hc_low_ = scratch(hc_lowrank_);
    hc_mix_raw_ = scratch(uint64_t(hc_) * D_);
    x_sub_ = scratch(D_);
    hc_inj_raw_ = scratch(hc_);
    qkv_proj_ = scratch(conv_dim_);
    qkv_ = scratch(conv_dim_);
    z_ = scratch(v_dim_);
    bproj_ = scratch(H_v_);
    aproj_ = scratch(H_v_);
    gdn_y_ = scratch(v_dim_);
    gdn_out_ = scratch(v_dim_);
    sub_out_ = scratch(D_);
    if (!moe_) {
        gate_ = scratch(inter_);
        up_ = scratch(inter_);
        act_ = scratch(inter_);
    } else {
        router_ = scratch(experts_);
        expert_ids_ = scratch(chosen_);
        expert_w_ = scratch(chosen_);
        exp_gate_ = scratch(uint64_t(chosen_) * moe_inter_);
        exp_up_ = scratch(uint64_t(chosen_) * moe_inter_);
        exp_act_ = scratch(uint64_t(chosen_) * moe_inter_);
        exp_out_ = scratch(uint64_t(chosen_) * D_);
        sh_gate_ = scratch(shared_inter_);
        sh_up_ = scratch(shared_inter_);
        sh_act_ = scratch(shared_inter_);
        sh_out_ = scratch(D_);
        sh_logit_ = scratch(1);
    }
    logits_ = ctx_.alloc(uint64_t(V_) * 4, Mem::Device);
    logits_back_ = ctx_.alloc(uint64_t(V_) * 4, Mem::Readback);
    out_tok_ = ctx_.alloc(4, Mem::Readback);

    const uint64_t conv_bytes = uint64_t(K_conv_ - 1) * conv_dim_ * 4;
    const uint64_t gdn_bytes = uint64_t(H_v_) * D_k_ * D_v_ * 4;
    state_bytes_ = uint64_t(L_) * (conv_bytes + gdn_bytes);
    const uint64_t zbytes = std::max<uint64_t>({uint64_t(cap_) * D_ * 4, conv_bytes, gdn_bytes});
    zero_ = ctx_.alloc(zbytes, Mem::Device);
    std::vector<float> zeros(static_cast<size_t>(zbytes / 4), 0.0f);
    ctx_.upload(zero_, 0, zeros.data(), zbytes);
    dummy_ = ctx_.alloc(4, Mem::Device);
    const float zero_f = 0.0f;
    ctx_.upload(dummy_, 0, &zero_f, 4);

    uint64_t sets = parts_of(embed_) + 1; /* embed + repeat */
    for (const Layer& l : layers_) {
        sets += 1 + recorded_parts_of(l.attn_mix_down) + recorded_parts_of(l.attn_mix_up) + recorded_parts_of(l.attn_inject) + 2;
        sets += recorded_parts_of(l.in_qkv) + recorded_parts_of(l.in_z) + recorded_parts_of(l.in_b) +
                recorded_parts_of(l.in_a) + recorded_parts_of(l.out_proj) + 4;
        sets += 1 + recorded_parts_of(l.mlp_mix_down) + recorded_parts_of(l.mlp_mix_up) + recorded_parts_of(l.mlp_inject) + 2;
        if (!moe_) {
            sets += recorded_parts_of(l.gate) + recorded_parts_of(l.up) + recorded_parts_of(l.down) + 1;
        } else {
            sets += recorded_parts_of(l.router) + 1 + parts_of(l.exp_gate) + parts_of(l.exp_up) + parts_of(l.exp_down) + 1 +
                    recorded_parts_of(l.sh_gate) + recorded_parts_of(l.sh_up) + recorded_parts_of(l.sh_down) +
                    recorded_parts_of(l.sh_gate_scalar) + 1 + 2;
        }
        sets += 1; /* mlp inject */
    }
    sets += 3 + recorded_parts_of(final_mix_down) + recorded_parts_of(final_mix_up);
    sets += recorded_parts_of(tied_ ? embed_ : head_) + 1;
    if (sets > UINT32_MAX) refuse("this model needs too many descriptor sets for one step");

    cb_ = ctx_.new_cmd();
    pool_ = ctx_.new_pool(static_cast<uint32_t>(sets));
    reset_state();

    std::fprintf(stderr, "BloodEngine Vulkan: Qwen4 %s on %.*s, context %u, recurrent state %.2f MiB\n",
                 base_type.c_str(), static_cast<int>(ctx_.info.name_len), reinterpret_cast<const char*>(ctx_.info.name),
                 max_seq_, static_cast<double>(state_bytes_) / (1024.0 * 1024.0));
}

void Qwen4Model::step(const int32_t* tokens, uint32_t rows, uint32_t outputs, bool want_logits) {
    if (rows == 0 || rows > cap_ || outputs > 1 || outputs > rows) throw std::logic_error("bad step size");
    if (!pool_) throw std::runtime_error("model is not loaded");
    const uint32_t M = rows;
    for (uint32_t m = 0; m < M; ++m) {
        if (tokens[m] < 0 || static_cast<uint32_t>(tokens[m]) >= V_) throw std::logic_error("token out of range");
        const uint32_t r[4] = {static_cast<uint32_t>(tokens[m]), 0u, 0u, 0u};
        std::memcpy(rows_.mapped + 16u * m, r, 16);
    }

    ctx_.reset_pool(pool_);
    ctx_.begin(cb_, true);
    VkCommandBuffer cb = cb_;
    VkDescriptorPool pool = pool_;
    const auto barrier = [&]() { ctx_.compute_barrier(cb); };

    auto act_add = [&](uint32_t mode, uint32_t n0, uint32_t n1, uint32_t n2, const Buf& a, const Buf& b, const Buf& c) {
        const struct { uint32_t mode, n0, n1, n2; } pc{mode, n0, n1, n2};
        const uint64_t count = mode == 0u ? uint64_t(n0) * n1 * n2 : (mode == 1u ? n0 : uint64_t(n0) * n1);
        const uint32_t gx = static_cast<uint32_t>((count + 63u) / 64u);
        if (gx == 0) return;
        ctx_.dispatch(cb, pool, PIPE_QWEN4_ACT_ADD, {&a, &b, &c}, &pc, sizeof(pc), gx);
    };
    auto hc_norm = [&](const Buf& x, const Buf& w, const Buf& y, uint32_t m_rows) {
        const struct { uint32_t M, hc_count, D; float eps; } pc{m_rows, hc_, D_, eps_};
        ctx_.dispatch(cb, pool, PIPE_QWEN4_HC_NORM, {&x, &w, &y}, &pc, sizeof(pc), hc_, m_rows);
    };
    auto hc_mix = [&](const Buf& normed, const Buf& mix_raw, const Buf& mixed, uint32_t m_rows) {
        const struct { uint32_t M, hc_count, D; } pc{m_rows, hc_, D_};
        ctx_.dispatch(cb, pool, PIPE_QWEN4_HC_MIX, {&normed, &mix_raw, &mixed}, &pc, sizeof(pc), (D_ + 63u) / 64u, m_rows);
    };
    auto hc_inject = [&](const Buf& hbuf, const Buf& sub, const Buf& inj, uint32_t m_rows) {
        const struct { uint32_t M, hc_count, D; float scale; } pc{m_rows, hc_, D_, 1.0f / static_cast<float>(hc_)};
        ctx_.dispatch(cb, pool, PIPE_QWEN4_HC_INJECT, {&hbuf, &sub, &inj}, &pc, sizeof(pc), (D_ + 63u) / 64u, m_rows);
    };

    for (const auto& p : embed_.parts) {
        const struct { uint32_t M, N, K, fmt, bits, gs, wpr, gpr, sb_fmt, row0; float emb_scale; } pc{
            M, p.rows, embed_.K, embed_.fmt, embed_.bits, embed_.gs, embed_.wpr, embed_.gpr, embed_.sb_fmt, p.row0, 1.0f};
        const Buf& s = (embed_.fmt == FMT_AFFINE || embed_.fmt == FMT_FP8) ? p.s : p.w;
        const Buf& b = embed_.fmt == FMT_AFFINE ? p.b : p.w;
        ctx_.dispatch(cb, pool, PIPE_EMBED, {&rows_, &p.w, &s, &b, &x_emb_}, &pc, sizeof(pc), (D_ + 63u) / 64u, M);
    }
    barrier();
    act_add(0, M, hc_, D_, h_, x_emb_, dummy_);
    barrier();

    for (uint32_t li = 0; li < L_; ++li) {
        const Layer& l = layers_[li];
        const uint32_t hc_rows = M * hc_lowrank_;

        /* Attention hyper-connection. */
        hc_norm(h_, l.attn_hc_norm, hc_normed_, M);
        barrier();
        record_linear(ctx_, cb, pool, l.attn_mix_down, hc_normed_, hc_low_, M, 0, 1.0f / static_cast<float>(hc_));
        record_linear(ctx_, cb, pool, l.attn_inject, hc_normed_, hc_inj_raw_, M, 0);
        barrier();
        act_add(1, hc_rows, 0, 0, hc_low_, dummy_, dummy_);
        barrier();
        record_linear(ctx_, cb, pool, l.attn_mix_up, hc_low_, hc_mix_raw_, M, 0);
        barrier();
        hc_mix(hc_normed_, hc_mix_raw_, x_sub_, M);
        barrier();

        /* Gated DeltaNet linear attention. */
        record_linear(ctx_, cb, pool, l.in_qkv, x_sub_, qkv_proj_, M, 0);
        record_linear(ctx_, cb, pool, l.in_z, x_sub_, z_, M, 0);
        record_linear(ctx_, cb, pool, l.in_b, x_sub_, bproj_, M, 0);
        record_linear(ctx_, cb, pool, l.in_a, x_sub_, aproj_, M, 0);
        barrier();
        const struct { uint32_t M, C, K_conv, apply_silu; } conv_pc{M, conv_dim_, K_conv_, 1u};
        ctx_.dispatch(cb, pool, PIPE_QWEN4_CONV1D_SILU, {&qkv_proj_, &l.conv_w, &l.conv_state, &qkv_},
                      &conv_pc, sizeof(conv_pc), (conv_dim_ + 63u) / 64u);
        barrier();
        const struct { uint32_t M, H_k, H_v, D_k, D_v, tiled_v; float l2_eps; } gdn_pc{
            M, H_k_, H_v_, D_k_, D_v_, 0u, 1e-6f};
        ctx_.dispatch(cb, pool, PIPE_QWEN4_GDN_RECURRENCE,
                      {&qkv_, &aproj_, &bproj_, &l.A_log, &l.dt_bias, &l.gdn_state, &gdn_y_},
                      &gdn_pc, sizeof(gdn_pc), H_v_);
        barrier();
        const struct { uint32_t M, H_v, D_v; float eps; uint32_t z_sigmoid; } norm_pc{
            M, H_v_, D_v_, eps_, z_sigmoid_ ? 1u : 0u};
        ctx_.dispatch(cb, pool, PIPE_QWEN4_GATED_RMSNORM, {&gdn_y_, &z_, &l.gdn_norm, &gdn_out_},
                      &norm_pc, sizeof(norm_pc), H_v_, M);
        barrier();
        record_linear(ctx_, cb, pool, l.out_proj, gdn_out_, sub_out_, M, 0);
        barrier();
        hc_inject(h_, sub_out_, hc_inj_raw_, M);
        barrier();

        /* MLP hyper-connection. */
        hc_norm(h_, l.mlp_hc_norm, hc_normed_, M);
        barrier();
        record_linear(ctx_, cb, pool, l.mlp_mix_down, hc_normed_, hc_low_, M, 0, 1.0f / static_cast<float>(hc_));
        record_linear(ctx_, cb, pool, l.mlp_inject, hc_normed_, hc_inj_raw_, M, 0);
        barrier();
        act_add(1, hc_rows, 0, 0, hc_low_, dummy_, dummy_);
        barrier();
        record_linear(ctx_, cb, pool, l.mlp_mix_up, hc_low_, hc_mix_raw_, M, 0);
        barrier();
        hc_mix(hc_normed_, hc_mix_raw_, x_sub_, M);
        barrier();

        if (!moe_) {
            record_linear(ctx_, cb, pool, l.gate, x_sub_, gate_, M, 0);
            record_linear(ctx_, cb, pool, l.up, x_sub_, up_, M, 0);
            barrier();
            const uint32_t cnt = M * inter_;
            ctx_.dispatch(cb, pool, PIPE_SWIGLU, {&gate_, &up_, &act_}, &cnt, 4, (cnt + 255u) / 256u);
            barrier();
            record_linear(ctx_, cb, pool, l.down, act_, sub_out_, M, 0);
            barrier();
        } else {
            record_linear(ctx_, cb, pool, l.router, x_sub_, router_, M, 0);
            barrier();
            const uint32_t choose_pc[4] = {M, experts_, chosen_, norm_topk_ ? 1u : 0u};
            ctx_.dispatch(cb, pool, PIPE_EXPERT_CHOOSE, {&router_, &expert_ids_, &expert_w_}, choose_pc, sizeof(choose_pc), M);
            barrier();
            const auto through = [&](const Matrix& mat, const Buf& x, const Buf& y, uint32_t out_rows, bool x_per_choice) {
                for (const auto& p : mat.parts) {
                    const uint32_t pc[13] = {M * chosen_, p.rows, mat.K, mat.fmt, mat.bits, mat.gs, mat.wpr, mat.gpr,
                                             mat.sb_fmt, out_rows, p.row0, chosen_, x_per_choice ? 1u : 0u};
                    const Buf& s = (mat.fmt == FMT_AFFINE || mat.fmt == FMT_FP8) ? p.s : p.w;
                    const Buf& b = mat.fmt == FMT_AFFINE ? p.b : p.w;
                    ctx_.dispatch(cb, pool, PIPE_EXPERT_LINEAR, {&x, &p.w, &s, &b, &y, &expert_ids_}, pc, sizeof(pc),
                                  (out_rows + 63u) / 64u, M * chosen_);
                }
            };
            through(l.exp_gate, x_sub_, exp_gate_, moe_inter_, false);
            through(l.exp_up, x_sub_, exp_up_, moe_inter_, false);
            barrier();
            const uint32_t exp_cnt = M * chosen_ * moe_inter_;
            ctx_.dispatch(cb, pool, PIPE_SWIGLU, {&exp_gate_, &exp_up_, &exp_act_}, &exp_cnt, 4, (exp_cnt + 255u) / 256u);
            barrier();
            through(l.exp_down, exp_act_, exp_out_, D_, true);
            barrier();

            record_linear(ctx_, cb, pool, l.sh_gate, x_sub_, sh_gate_, M, 0);
            record_linear(ctx_, cb, pool, l.sh_up, x_sub_, sh_up_, M, 0);
            record_linear(ctx_, cb, pool, l.sh_gate_scalar, x_sub_, sh_logit_, M, 0);
            barrier();
            const uint32_t sh_cnt = M * shared_inter_;
            ctx_.dispatch(cb, pool, PIPE_SWIGLU, {&sh_gate_, &sh_up_, &sh_act_}, &sh_cnt, 4, (sh_cnt + 255u) / 256u);
            barrier();
            record_linear(ctx_, cb, pool, l.sh_down, sh_act_, sh_out_, M, 0);
            barrier();

            ctx_.barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
            ctx_.copy(cb, zero_, sub_out_, uint64_t(M) * D_ * 4);
            ctx_.barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            const uint32_t add_pc[3] = {M * D_, D_, chosen_};
            ctx_.dispatch(cb, pool, PIPE_EXPERT_ADD, {&sub_out_, &exp_out_, &expert_w_}, add_pc, sizeof(add_pc),
                          (M * D_ + 255u) / 256u);
            barrier();
            act_add(2, M, D_, 0, sub_out_, sh_out_, sh_logit_);
            barrier();
        }

        hc_inject(h_, sub_out_, hc_inj_raw_, M);
        barrier();
    }

    /* Final hyper-connection mix (no injection, use_combine = false). */
    hc_norm(h_, final_hc_norm, hc_normed_, M);
    barrier();
    record_linear(ctx_, cb, pool, final_mix_down, hc_normed_, hc_low_, M, 0, 1.0f / static_cast<float>(hc_));
    barrier();
    act_add(1, M * hc_lowrank_, 0, 0, hc_low_, dummy_, dummy_);
    barrier();
    record_linear(ctx_, cb, pool, final_mix_up, hc_low_, hc_mix_raw_, M, 0);
    barrier();
    hc_mix(hc_normed_, hc_mix_raw_, x_sub_, M);

    if (outputs > 0) {
        barrier();
        const Matrix& hd = tied_ ? embed_ : head_;
        record_linear(ctx_, cb, pool, hd, x_sub_, logits_, 1, M - 1);
        ctx_.barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                     VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT);
        const uint32_t arg_pc[2] = {V_, 1u};
        ctx_.dispatch(cb, pool, PIPE_ARGMAX, {&logits_, &out_tok_}, arg_pc, sizeof(arg_pc), 1);
        if (want_logits) ctx_.copy(cb, logits_, logits_back_, uint64_t(V_) * 4);
        ctx_.barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                     VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                     VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    } else {
        barrier();
    }
    ctx_.end_submit_wait(cb_);
    if (outputs > 0) {
        ctx_.invalidate(out_tok_);
        if (want_logits) ctx_.invalidate(logits_back_);
    }
}

} // namespace bloodengine::vulkan

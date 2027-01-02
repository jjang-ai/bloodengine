#pragma once
/* ============================================================================
 * metal_deepseek_v41.h — DeepSeek-V4.1-Flash-1214 Extreme Apple Silicon Suite
 *                        (M5 Metal 4.0 NAX + M1-M4 Metal 3.2 GOLD)
 *
 * Self-contained production header for `bloodengine` covering:
 *   1. `BeDS41Config` & `BeJangTq2Config` (`jang_config.json` v2 parser for
 *      per-layer `expert_widths[layer].{gu, dn}` mixing `jt1/1.5/2/2.5/3` and
 *      `jh2/jh4`, YaRN 1M & `compress_rope_theta=160000` tables, cross-layer
 *      KV sharing `[2,8,14,20]` and index source map `[2,8,14,20,24,28,32,36]`)
 *   2. JANGHT / `jangtq2` v2 MoE Extreme Kernels:
 *      - M5 NAX grouped prefill (`be_m5_ds41_jangtq2_moe_nax_b2..b6`, `jh2`, `jh4`, `cb2`)
 *      - Metal 3.2 GOLD `simdgroup_half8x8` grouped prefill (`be_m3_ds41_jangtq2_moe_h8x8`)
 *      - 2-Launch fused decode/verify megakernels (`M=1` & `M=2..8`):
 *        * Launch 1 (`be_ds41_jangtq2_moe_pair_swiglu_m1/m8`): inline H128/H32
 *          rotation + fused gate/up + clamped SwiGLU (`limit=10.0`)
 *        * Launch 2 (`be_ds41_jangtq2_moe_down_combine_m1/m8`): fused down +
 *          router-weighted accumulation across `top_k=6` routes (0 atomics)
 *   3. NVFP4 (`gs=16, E4M3+FP32`) & MXFP4 (`gs=32, UE8M0`) 384E MoE Kernels:
 *      - Branchless register E2M1 unpack into M5 NAX `bm64` (`5.0 KiB` TG, GOLD)
 *        and Metal 3.2 `h8x8` (`7.6 KiB` TG, GOLD) grouped prefill
 *      - Fused `pair_swiglu(limit=10.0)` & `down_combine` `M=1` & `M=2..8`
 *   4. DeepSeek-V4.1 Architecture Megakernels:
 *      - Router (`be_ds41_router_sqrtsoftplus_noaux_tc`)
 *      - 2-Launch Ping-Pong Sinkhorn-20 4-Stream mHC (`be_ds41_hc_up_mix` +
 *        `be_ds41_hc_down_sinkhorn`, `0-ULP` `M=1 == M=2..16`)
 *      - Ratio-2 KV Compression (`be_ds41_compress_kv_r2`), DSA 32h x 128
 *        Sparse Indexer (`be_ds41_dsa_index_nax` + `be_m3_ds41_dsa_index_h8x8`),
 *        Candidate-2048 Block Thinning & Top-512 Selection (`be_ds41_dsa_topk_512`)
 *      - Fused `d512` Sparse+SWA-128 Attention (`be_ds41_attend_nax`,
 *        `be_ds41_attend_split_decode`, `be_ds41_attend_split_merge`,
 *        `be_m3_ds41_attend_h8x8`, `be_ds41_o_group_proj`)
 *      - Engram 4-Stream Gate (`be_ds41_engram_gate`) + Async 512 B-Aligned
 *        `F_NOCACHE` L1->L14 Overlapped SSD Runtime (`BeDS41EngramRuntime`)
 *        with bit-identical `--engram vram` switch
 *      - Configless Standalone `dspark/dspark.safetensors` Helper
 *        (`BeDS41DSparkHelper`) with BF16-Fused Markov + 2-Bit Proxy-Rescore
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 * ============================================================================ */

#ifdef __OBJC__
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#endif

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __APPLE__
#include <pthread.h>
#include <pthread/qos.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef __OBJC__
#include "../include/be_metal_aot.h"
#endif

/* ============================================================================
 * PART 0: Exact DeepSeek-V4.1-Flash-1214 & JANGHT/jangtq2 v2 Specification
 * ============================================================================ */

enum BeDS41ExpertCodec : uint32_t {
    BE_DS41_CODEC_NONE  = 0u,
    BE_DS41_CODEC_JT1   = 2u,   /* bits_x2 = 2 (1.0 bpw trellis, H128) */
    BE_DS41_CODEC_JT1_5 = 3u,   /* bits_x2 = 3 (1.5 bpw trellis, H128) */
    BE_DS41_CODEC_JT2   = 4u,   /* bits_x2 = 4 (2.0 bpw trellis, H128) */
    BE_DS41_CODEC_JT2_5 = 5u,   /* bits_x2 = 5 (2.5 bpw trellis, H128) */
    BE_DS41_CODEC_JT3   = 6u,   /* bits_x2 = 6 (3.0 bpw trellis, H128) */
    BE_DS41_CODEC_JT3_5 = 7u,   /* bits_x2 = 7 (3.5 bpw trellis, H128) */
    BE_DS41_CODEC_JT4   = 8u,   /* bits_x2 = 8 (4.0 bpw trellis, H128) */
    BE_DS41_CODEC_JH2   = 12u,  /* 2-bit odd-cubic v2 JANGH, H32       */
    BE_DS41_CODEC_JH3   = 13u,  /* 3-bit odd-cubic v2 JANGH, H32       */
    BE_DS41_CODEC_JH4   = 14u,  /* 4-bit odd-cubic v2 JANGH, H32       */
    BE_DS41_CODEC_CB2   = 16u,  /* 2-bit 4-entry codebook jangtq2      */
    BE_DS41_CODEC_NVFP4 = 20u,  /* E2M1 gs=16, FP8 E4M3 + FP32 scale   */
    BE_DS41_CODEC_MXFP4 = 21u,  /* E2M1 gs=32, UE8M0 scale             */
    BE_DS41_CODEC_FP8   = 22u   /* FP8 E4M3FN                          */
};

struct BeDS41LayerWidth {
    BeDS41ExpertCodec gu = BE_DS41_CODEC_JT1;
    BeDS41ExpertCodec dn = BE_DS41_CODEC_JT1_5;
};

static inline uint32_t be_ds41_jangt_mult(uint32_t bits_x2) {
    switch (bits_x2) {
        case 2u: return 590428815u;
        case 3u: return 2124823417u;
        case 4u:
        case 5u: return 636231159u;
        case 6u: return 668265263u;
        default: return 636231159u;
    }
}

static inline void be_ds41_jangt_stats(uint32_t bits_x2,
                                       float &mean0, float &mean1,
                                       float &inv_std0, float &inv_std1) {
    auto f32_from_bits = [](uint32_t u) -> float {
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(float));
        return f;
    };
    uint32_t m0 = 0u, m1 = 0u, s0 = 0u, s1 = 0u;
    switch (bits_x2) {
        case 2u:
            m0 = 975997952u;  m1 = 973625856u;
            s0 = 1066498029u; s1 = 1066470590u;
            break;
        case 3u:
            m0 = 3104522240u; m1 = 972209152u;
            s0 = 1066498020u; s1 = 1066437080u;
            break;
        case 4u:
        case 5u:
            m0 = 3137594880u; m1 = 3158043328u;
            s0 = 1066498050u; s1 = 1066506414u;
            break;
        case 6u:
        default:
            m0 = 3089367040u; m1 = 983143936u;
            s0 = 1066498020u; s1 = 1066489146u;
            break;
    }
    mean0 = f32_from_bits(m0);
    mean1 = f32_from_bits(m1);
    inv_std0 = f32_from_bits(s0);
    inv_std1 = f32_from_bits(s1);
}

static inline uint32_t be_ds41_jangt_state_offset(uint32_t t, uint32_t bits_x2) {
    return t * bits_x2 - ((bits_x2 & 1u) ? (t & 1u) : 0u);
}

static inline uint32_t be_ds41_jangt_words_per_row(uint32_t K, uint32_t bits_x2) {
    if (K == 0u || (K % 128u) != 0u || bits_x2 < 2u || bits_x2 > 8u) return 0u;
    uint32_t last_off = be_ds41_jangt_state_offset((K / 2u) - 1u, bits_x2);
    return ((last_off + 12u + 31u) / 32u) + 1u;
}

static inline uint32_t be_ds41_jangh_words_per_row(uint32_t K, uint32_t bits) {
    if (K == 0u || (K % 32u) != 0u) return 0u;
    return (K / 32u) * bits;
}

static inline void be_ds41_jangh_odd_cubic_levels(uint32_t bits, float *out_levels) {
    double a = 0.0, b = 0.0;
    if (bits == 2u) { a = 0.8929999999999999; b = 0.05065; }
    else if (bits == 3u) { a = 0.47124999999999995; b = 0.011599999999999997; }
    else if (bits == 4u) { a = 0.2405; b = 0.002100000000000002; }
    else if (bits == 6u) { a = 0.10413533834586466; b = 0.0; }
    else { a = 0.030780075187969925; b = 0.0; }
    uint32_t count = 1u << bits;
    double half_c = 0.5 * double(count - 1u);
    for (uint32_t i = 0u; i < count; ++i) {
        double u = double(i) - half_c;
        out_levels[i] = float(u * (a + b * u * u));
    }
}

struct BeDS41Config {
    uint32_t num_hidden_layers = 40u;
    uint32_t hidden_size = 5120u;
    uint32_t moe_intermediate_size = 2304u;
    uint32_t n_routed_experts = 384u;
    uint32_t n_shared_experts = 1u;
    uint32_t num_experts_per_tok = 6u;
    bool norm_topk_prob = true;
    float routed_scaling_factor = 1.5f;
    float swiglu_limit = 10.0f;
    float rms_norm_eps = 1e-20f;
    uint32_t vocab_size = 129280u;

    /* Attention & MLA / DSA */
    uint32_t num_attention_heads = 64u;
    uint32_t num_key_value_heads = 1u;
    uint32_t head_dim = 512u;
    uint32_t qk_rope_head_dim = 64u;
    uint32_t q_lora_rank = 1280u;
    uint32_t o_lora_rank = 1024u;
    uint32_t o_groups = 8u;
    uint32_t sliding_window = 128u;
    double rope_theta = 10000.0;
    double compress_rope_theta = 160000.0;
    std::array<uint32_t, 40> compress_ratios{};
    std::vector<uint32_t> kv_source_layer_ids = {2u, 8u, 14u, 20u};
    std::vector<uint32_t> index_source_layer_ids = {2u, 8u, 14u, 20u, 24u, 28u, 32u, 36u};
    uint32_t index_n_heads = 32u;
    uint32_t index_head_dim = 128u;
    uint32_t index_topk = 512u;
    uint32_t candidate_source_layer_id = 20u;
    uint32_t candidate_topk_blocks = 2048u;
    uint32_t candidate_block_size = 8u;

    /* 1M YaRN RoPE */
    double yarn_factor = 16.0;
    uint32_t yarn_orig_max_pos = 65536u;
    double yarn_beta_fast = 32.0;
    double yarn_beta_slow = 1.0;

    /* Manifold Hyper-Connections */
    uint32_t hc_mult = 4u;
    uint32_t hc_sinkhorn_iters = 20u;
    float hc_eps = 1e-6f;

    /* Engram */
    std::vector<uint32_t> engram_layer_ids = {1u, 14u};
    uint32_t engram_max_ngram_size = 4u;
    uint32_t engram_n_heads = 8u;
    uint32_t engram_head_dim = 256u;
    uint32_t engram_pad_token_id = 2u;
    uint32_t engram_compressed_vocab_size = 99092u;

    /* DSpark Sidecar */
    uint32_t dspark_block_size = 5u;
    uint32_t dspark_noise_token_id = 128799u;
    uint32_t dspark_n_routed_experts = 128u;
    uint32_t dspark_num_experts_per_tok = 3u;
    uint32_t dspark_markov_rank = 256u;
    std::vector<uint32_t> dspark_target_layer_ids = {37u, 38u, 39u};

    BeDS41Config() {
        compress_ratios.fill(1u);
        compress_ratios[0] = 0u;
        compress_ratios[1] = 0u;
        for (uint32_t l = 2u; l < 20u; ++l) compress_ratios[l] = 2u;
        for (uint32_t l = 20u; l < 40u; ++l) compress_ratios[l] = 1u;
    }

    int kv_source_for_layer(uint32_t layer) const {
        if (layer < num_hidden_layers && compress_ratios[layer] == 0u) return -1;
        int best = -1;
        for (uint32_t src : kv_source_layer_ids) {
            if (src <= layer) best = int(src);
        }
        return best;
    }

    int index_source_for_layer(uint32_t layer) const {
        if (layer < num_hidden_layers && compress_ratios[layer] == 0u) return -1;
        int best = -1;
        for (uint32_t src : index_source_layer_ids) {
            if (src <= layer) best = int(src);
        }
        return best;
    }

    bool uses_candidate_pruning(uint32_t layer) const {
        return layer > candidate_source_layer_id &&
               index_source_for_layer(layer) == int(layer);
    }

    std::vector<float> build_std_inv_freq() const {
        const uint32_t half_d = qk_rope_head_dim / 2u;
        std::vector<float> inv(half_d, 0.0f);
        for (uint32_t i = 0u; i < half_d; ++i) {
            inv[i] = float(std::pow(rope_theta, -2.0 * double(i) / double(qk_rope_head_dim)));
        }
        return inv;
    }

    std::vector<float> build_yarn_inv_freq() const {
        const uint32_t half_d = qk_rope_head_dim / 2u;
        std::vector<float> inv(half_d, 0.0f);
        const double ytheta = (compress_rope_theta > 1.0) ? compress_rope_theta : rope_theta;
        auto find_correction_dim = [&](double num_rot) -> double {
            return (double(qk_rope_head_dim) *
                    std::log(double(yarn_orig_max_pos) / (num_rot * 2.0 * M_PI))) /
                   (2.0 * std::log(ytheta));
        };
        double low = std::floor(find_correction_dim(yarn_beta_fast));
        double high = std::ceil(find_correction_dim(yarn_beta_slow));
        low = std::max(low, 0.0);
        high = std::min(high, double(half_d - 1u));
        if (low == high) high += 0.001;
        for (uint32_t i = 0u; i < half_d; ++i) {
            double base_inv = std::pow(ytheta, -2.0 * double(i) / double(qk_rope_head_dim));
            double extra_inv = base_inv / yarn_factor;
            double linear = (double(i) - low) / (high - low);
            double ramp = std::clamp(linear, 0.0, 1.0);
            double smooth = 1.0 - ramp;
            inv[i] = float(extra_inv * (1.0 - smooth) + base_inv * smooth);
        }
        return inv;
    }

    std::vector<float> build_compress_inv_freq() const {
        const uint32_t half_d = qk_rope_head_dim / 2u;
        std::vector<float> inv(half_d, 0.0f);
        for (uint32_t i = 0u; i < half_d; ++i) {
            inv[i] = float(std::pow(compress_rope_theta,
                                    -2.0 * double(i) / double(qk_rope_head_dim)));
        }
        return inv;
    }
};

/* Minimal zero-dependency `jang_config.json` parser for `format == "jangtq2"` v2 */
struct BeJangTq2Config {
    std::string format;
    std::string format_name;
    int format_version = 0;
    double bpw = 0.0;
    std::unordered_map<uint32_t, BeDS41LayerWidth> expert_widths;

    static BeDS41ExpertCodec parse_width_token(const std::string &tok) {
        std::string s;
        s.reserve(tok.size());
        for (char c : tok) {
            if (!std::isspace(static_cast<unsigned char>(c)) && c != '"') {
                s.push_back(char(std::tolower(static_cast<unsigned char>(c))));
            }
        }
        if (s == "jt1" || s == "1" || s == "1.0") return BE_DS41_CODEC_JT1;
        if (s == "jt1.5" || s == "1.5") return BE_DS41_CODEC_JT1_5;
        if (s == "jt2" || s == "2" || s == "2.0") return BE_DS41_CODEC_JT2;
        if (s == "jt2.5" || s == "2.5") return BE_DS41_CODEC_JT2_5;
        if (s == "jt3" || s == "3" || s == "3.0") return BE_DS41_CODEC_JT3;
        if (s == "jt3.5" || s == "3.5") return BE_DS41_CODEC_JT3_5;
        if (s == "jt4" || s == "4" || s == "4.0") return BE_DS41_CODEC_JT4;
        if (s == "jh2" || s == "jangh2" || s == "jangtq2:2" || s == "jangtq2-2") return BE_DS41_CODEC_JH2;
        if (s == "jh3" || s == "jangh3" || s == "jangtq2:3" || s == "jangtq2-3") return BE_DS41_CODEC_JH3;
        if (s == "jh4" || s == "jangh4" || s == "jangtq2:4" || s == "jangtq2-4") return BE_DS41_CODEC_JH4;
        if (s == "cb2" || s == "tq2") return BE_DS41_CODEC_CB2;
        if (s == "nvfp4") return BE_DS41_CODEC_NVFP4;
        if (s == "mxfp4") return BE_DS41_CODEC_MXFP4;
        return BE_DS41_CODEC_NONE;
    }

    static bool extract_json_string(const std::string &src, const std::string &key,
                                    size_t from, size_t to, std::string &out) {
        std::string needle = "\"" + key + "\"";
        size_t pos = src.find(needle, from);
        if (pos == std::string::npos || pos >= to) return false;
        pos = src.find(':', pos + needle.size());
        if (pos == std::string::npos || pos >= to) return false;
        ++pos;
        while (pos < to && std::isspace(static_cast<unsigned char>(src[pos]))) ++pos;
        if (pos >= to || src[pos] != '"') return false;
        size_t end = src.find('"', pos + 1);
        if (end == std::string::npos || end > to) return false;
        out = src.substr(pos + 1, end - pos - 1);
        return true;
    }

    static bool extract_json_token(const std::string &src, const std::string &key,
                                   size_t from, size_t to, std::string &out) {
        std::string needle = "\"" + key + "\"";
        size_t pos = src.find(needle, from);
        if (pos == std::string::npos || pos >= to) return false;
        pos = src.find(':', pos + needle.size());
        if (pos == std::string::npos || pos >= to) return false;
        ++pos;
        while (pos < to && std::isspace(static_cast<unsigned char>(src[pos]))) ++pos;
        if (pos >= to) return false;
        if (src[pos] == '"') {
            size_t end = src.find('"', pos + 1);
            if (end == std::string::npos || end > to) return false;
            out = src.substr(pos + 1, end - pos - 1);
            return true;
        }
        size_t end = pos;
        while (end < to && src[end] != ',' && src[end] != '}' && src[end] != ']' &&
               !std::isspace(static_cast<unsigned char>(src[end]))) {
            ++end;
        }
        out = src.substr(pos, end - pos);
        return !out.empty();
    }

    static size_t find_matching_brace(const std::string &src, size_t open_pos) {
        if (open_pos >= src.size() || src[open_pos] != '{') return std::string::npos;
        int depth = 0;
        bool in_str = false;
        for (size_t i = open_pos; i < src.size(); ++i) {
            char c = src[i];
            if (c == '"' && (i == 0 || src[i - 1] != '\\')) in_str = !in_str;
            if (in_str) continue;
            if (c == '{') ++depth;
            else if (c == '}') {
                --depth;
                if (depth == 0) return i;
            }
        }
        return std::string::npos;
    }

    bool parse_json(const std::string &json_text) {
        format.clear();
        format_name.clear();
        format_version = 0;
        bpw = 0.0;
        expert_widths.clear();

        size_t scope_lo = 0u, scope_hi = json_text.size();
        size_t jc_key = json_text.find("\"jang_config\"");
        if (jc_key != std::string::npos) {
            size_t ob = json_text.find('{', jc_key);
            size_t cb = find_matching_brace(json_text, ob);
            if (ob != std::string::npos && cb != std::string::npos) {
                scope_lo = ob;
                scope_hi = cb + 1;
            }
        }

        extract_json_string(json_text, "format", scope_lo, scope_hi, format);
        extract_json_string(json_text, "format_name", scope_lo, scope_hi, format_name);
        std::string tok;
        if (extract_json_token(json_text, "format_version", scope_lo, scope_hi, tok)) {
            format_version = std::atoi(tok.c_str());
        }
        if (extract_json_token(json_text, "bpw", scope_lo, scope_hi, tok)) {
            bpw = std::atof(tok.c_str());
        }
        if (format != "jangtq2") return false;

        size_t ew_key = json_text.find("\"expert_widths\"", scope_lo);
        if (ew_key != std::string::npos && ew_key < scope_hi) {
            size_t ew_ob = json_text.find('{', ew_key);
            size_t ew_cb = find_matching_brace(json_text, ew_ob);
            if (ew_ob != std::string::npos && ew_cb != std::string::npos && ew_cb <= scope_hi) {
                size_t p = ew_ob + 1;
                while (p < ew_cb) {
                    size_t q0 = json_text.find('"', p);
                    if (q0 == std::string::npos || q0 >= ew_cb) break;
                    size_t q1 = json_text.find('"', q0 + 1);
                    if (q1 == std::string::npos || q1 >= ew_cb) break;
                    std::string layer_str = json_text.substr(q0 + 1, q1 - q0 - 1);
                    size_t lob = json_text.find('{', q1);
                    size_t lcb = find_matching_brace(json_text, lob);
                    if (lob == std::string::npos || lcb == std::string::npos || lcb > ew_cb) break;
                    bool is_digits = !layer_str.empty();
                    for (char c : layer_str) {
                        if (!std::isdigit(static_cast<unsigned char>(c))) is_digits = false;
                    }
                    if (is_digits) {
                        uint32_t layer_id = uint32_t(std::strtoul(layer_str.c_str(), nullptr, 10));
                        BeDS41LayerWidth lw;
                        std::string gu_tok, dn_tok;
                        if (extract_json_token(json_text, "gu", lob, lcb + 1, gu_tok)) {
                            BeDS41ExpertCodec c = parse_width_token(gu_tok);
                            if (c != BE_DS41_CODEC_NONE) lw.gu = c;
                        }
                        if (extract_json_token(json_text, "dn", lob, lcb + 1, dn_tok)) {
                            BeDS41ExpertCodec c = parse_width_token(dn_tok);
                            if (c != BE_DS41_CODEC_NONE) lw.dn = c;
                        }
                        expert_widths[layer_id] = lw;
                    }
                    p = lcb + 1;
                }
            }
        }
        return true;
    }

    bool load_file(const std::string &path) {
        std::ifstream ifs(path);
        if (!ifs.is_open()) return false;
        std::string content((std::istreambuf_iterator<char>(ifs)),
                            std::istreambuf_iterator<char>());
        return parse_json(content);
    }

    BeDS41LayerWidth width_for_layer(uint32_t layer) const {
        auto it = expert_widths.find(layer);
        if (it != expert_widths.end()) return it->second;
        return BeDS41LayerWidth{};
    }
};

/* ============================================================================
 * PART 1: Metal 3.2 GOLD Shader Suite (M1-M5 Compatible, <= 8 KiB TG, 0 BC, 0 Spill)
 * ============================================================================ */

static const char *kMetalDS41M3MSL = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

/* ---- Exact Precision & Quantization Helpers ---- */

inline float ds41_log1p(float x) {
    float y = 1.0f + x;
    return (y == 1.0f) ? x : (x * (metal::precise::log(y) / (y - 1.0f)));
}

inline float ds41_sqrtsoftplus(float x) {
    return metal::precise::sqrt(max(x, 0.0f) + ds41_log1p(metal::precise::exp(-fabs(x))));
}

inline float ds41_sigmoid_precise(float x) {
    float y = 1.0f / (1.0f + metal::precise::exp(fabs(x)));
    return (x < 0.0f) ? y : (1.0f - y);
}

inline float ds41_clamped_swiglu(float g, float u, float limit) {
    if (limit > 0.0f) {
        g = min(g, limit);
        u = clamp(u, -limit, limit);
    }
    return (g * ds41_sigmoid_precise(g)) * u;
}

inline float ds41_half_step_scale(float step_amax) {
    if (!isfinite(step_amax) || step_amax == 0.0f ||
        (step_amax <= 32768.0f && step_amax >= 6.103515625e-5f)) {
        return 1.0f;
    }
    uint bits = as_type<uint>(step_amax);
    int exp_unbiased = int((bits >> 23u) & 0xFFu) - 126;
    if ((bits & 0x7F800000u) == 0u) {
        uint nb = as_type<uint>(step_amax * 16777216.0f);
        exp_unbiased = int((nb >> 23u) & 0xFFu) - 150;
    }
    int shift = clamp(exp_unbiased - 10, -50, 110);
    return as_type<float>(uint(shift + 127) << 23u);
}

/* Exact IEEE-754 RNE f32->bf16 rounding without uniform bfloat(const) AGX G17S hazard */
inline float ds41_round_bf16_rne(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7F800000u) == 0x7F800000u) return x;
    uint lsb = (u >> 16u) & 1u;
    u += 0x7FFFu + lsb;
    return as_type<float>(u & 0xFFFF0000u);
}

/* Branchless register-only FP4 E2M1 -> half4 (0 LUT, 0 branches) */
inline half4 ds41_e2m1x4_to_half4(uint u16) {
    ushort b0 = ushort(u16 & 0xFFu);
    ushort b1 = ushort((u16 >> 8u) & 0xFFu);
    ushort h0 = ((b0 & 0x0008u) << 12u) | ((b0 & 0x0007u) << 9u);
    ushort h1 = ((b0 & 0x0080u) << 8u)  | ((b0 & 0x0070u) << 5u);
    ushort h2 = ((b1 & 0x0008u) << 12u) | ((b1 & 0x0007u) << 9u);
    ushort h3 = ((b1 & 0x0080u) << 8u)  | ((b1 & 0x0070u) << 5u);
    return as_type<half4>(ushort4(h0, h1, h2, h3)) * half4(16384.0h);
}

/* Branchless FP8 E4M3FN -> float (exact across subnormals + normals, NaN -> 0) */
inline float ds41_fp8_e4m3(uint8_t b) {
    uint v = uint(b) & 0x7Fu;
    if (v == 0x7Fu) return 0.0f;
    ushort h = ushort(((uint(b) & 0x80u) << 8u) | (v << 7u));
    return float(as_type<half>(h) * half(256.0h));
}

/* Exact UE8M0 -> float (including subnormal s=0 -> 2^-127, 255 -> 0) */
inline float ds41_ue8m0(uint8_t s) {
    if (s == 255u) return 0.0f;
    return as_type<float>((s == 0u) ? 0x00400000u : (uint(s) << 23u));
}

/* Clamp float/bfloat -> half casts to finite FP16 range [-65504, 65504] to avoid +/-inf -> NaN */
inline half ds41_clamp_half(float v) {
    return half(clamp(v, -65504.0f, 65504.0f));
}

/* Exact JANGT 12-bit trellis state decode -> raw half2 */
inline half2 ds41_jangt_raw_code(uint state, uint mult) {
    return as_type<half2>((((state & 4095u) * mult) & 0x8fff8fffu) | 0x30003000u);
}

inline half2 ds41_jangt_norm_code(uint state, uint mult, half2 inv_std_h, half2 neg_mu_isd_h) {
    half2 raw_h = ds41_jangt_raw_code(state, mult);
    return fma(raw_h, inv_std_h, neg_mu_isd_h);
}

/* Exact JANGH odd-cubic v2 branchless register decode (0 LUT memory reads) */
inline float ds41_jangh2_level(uint q) {
    float u = float(q & 3u) - 1.5f;
    return u * fma(0.05065f, u * u, 0.8929999999999999f);
}

inline float ds41_jangh4_level(uint q) {
    float u = float(q & 15u) - 7.5f;
    return u * fma(0.002100000000000002f, u * u, 0.2405f);
}

/* In-register normalized Sylvester Walsh-Hadamard H128 (32 lanes x 4 floats) */
inline void ds41_fwht128_fp32(thread float &v0, thread float &v1,
                              thread float &v2, thread float &v3, ushort lane) {
    float a0 = v0 + v1, a1 = v0 - v1;
    float a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v1 = a1 + a3;
    v2 = a0 - a2; v3 = a1 - a3;
    #pragma clang loop unroll(full)
    for (ushort mask = 1u; mask <= 16u; mask <<= 1u) {
        bool hi = (lane & mask) != 0u;
        float p0 = simd_shuffle_xor(v0, mask);
        float p1 = simd_shuffle_xor(v1, mask);
        float p2 = simd_shuffle_xor(v2, mask);
        float p3 = simd_shuffle_xor(v3, mask);
        v0 = hi ? (p0 - v0) : (v0 + p0);
        v1 = hi ? (p1 - v1) : (v1 + p1);
        v2 = hi ? (p2 - v2) : (v2 + p2);
        v3 = hi ? (p3 - v3) : (v3 + p3);
    }
    constexpr float INV_SQRT_128 = 0.08838834764831845f;
    v0 *= INV_SQRT_128; v1 *= INV_SQRT_128;
    v2 *= INV_SQRT_128; v3 *= INV_SQRT_128;
}

/* In-register normalized Sylvester Walsh-Hadamard H32 (32 lanes x 1 float) */
inline float ds41_fwht32_fp32(float v, ushort lane) {
    #pragma clang loop unroll(full)
    for (ushort mask = 1u; mask <= 16u; mask <<= 1u) {
        float peer = simd_shuffle_xor(v, mask);
        v = (lane & mask) ? (peer - v) : (v + peer);
    }
    return v * 0.1767766952966369f;
}

/* Zero-dynamic-shuffle sorted segment scheduler (by-value return -> 0 B stack alloca!) */
struct Ds41TileInfo { int row; int expert; short tgp_bm; bool ok; };

template <int BM>
inline Ds41TileInfo ds41_schedule_row_tile(
    const device int *offsets, int experts, int routes, int tile, uint lane)
{
    int tiles_before = 0;
    for (int e = 0; e < experts; e += 32) {
        int g = e + int(lane);
        int start = routes, end = routes;
        if (g < experts) {
            start = offsets[g];
            end = (g + 1 < experts) ? offsets[g + 1] : routes;
        }
        int cnt = max(0, end - start);
        int n_tiles = (cnt + BM - 1) / BM;
        int tiles_through = tiles_before + simd_prefix_inclusive_sum(n_tiles);
        int owner = int(simd_sum(int(tiles_through <= tile)));
        if (owner < 32) {
            int expert = e + owner;
            if (expert >= experts) return Ds41TileInfo{0, 0, 0, false};
            int g_start = offsets[expert];
            int g_end = (expert + 1 < experts) ? offsets[expert + 1] : routes;
            int g_before = simd_sum(int(lane) == owner ? (tiles_through - n_tiles) : 0);
            int row = g_start + (tile - g_before) * BM;
            short tgp_bm = short(min(BM, g_end - row));
            return Ds41TileInfo{row, expert, tgp_bm, tgp_bm > 0};
        }
        tiles_before += simd_sum(n_tiles);
    }
    return Ds41TileInfo{0, 0, 0, false};
}

/* ============================================================================
 * 1. JANGHT / jangtq2 v2 Rotation + Metal 3.2 GOLD MoE Prefill + Fused Decode
 * ============================================================================ */

struct Ds41JangRotP {
    uint K; uint routes; uint in_rows; uint div;
    uint experts; uint outliers; uint has_cs; uint use_h32;
    uint use_perm; uint use_expert_id; uint pad0; uint pad1;
};

/* 1a. H128 (su * cs + zero ocol + FWHT128) or H32 (FWHT32) row rotation */
kernel void be_ds41_jangtq2_rot_h128(
    const device float *x [[buffer(0)]],
    const device float *su [[buffer(1)]],
    const device float *cs [[buffer(2)]],
    const device int *ocol [[buffer(3)]],
    const device int *perm [[buffer(4)]],
    const device int *sorted_ids [[buffer(5)]],
    device float *x_rot [[buffer(6)]],
    constant Ds41JangRotP &p [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    if (row >= p.routes) return;
    uint src_row = row;
    if (p.use_perm != 0u) {
        int pr = perm[row];
        src_row = (pr >= 0) ? (uint(pr) / max(p.div, 1u)) : 0u;
    }
    uint expert = (p.use_expert_id != 0u) ? uint(max(0, sorted_ids[row])) : 0u;
    const device float *xr = x + ulong(min(src_row, p.in_rows - 1u)) * p.K;
    device float *dst = x_rot + ulong(row) * p.K;

    if (p.use_h32 != 0u) {
        uint nblk = p.K >> 5u;
        for (uint b = uint(sg); b < nblk; b += 4u) {
            uint col = b * 32u + uint(lane);
            dst[col] = ds41_fwht32_fp32(xr[col], lane);
        }
        return;
    }

    threadgroup int tg_oc[32];
    uint n_out = min(p.outliers, 32u);
    uint tid = uint(sg) * 32u + uint(lane);
    if (tid < n_out) {
        tg_oc[tid] = ocol[ulong(expert) * p.outliers + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint nblk = p.K >> 7u;
    const device float *cs_e = cs + ulong(expert) * p.K;
    for (uint b = uint(sg); b < nblk; b += 4u) {
        uint base = b * 128u + uint(lane) * 4u;
        float s0 = su[base + 0u], s1 = su[base + 1u], s2 = su[base + 2u], s3 = su[base + 3u];
        if (p.has_cs != 0u) {
            s0 *= cs_e[base + 0u]; s1 *= cs_e[base + 1u];
            s2 *= cs_e[base + 2u]; s3 *= cs_e[base + 3u];
        }
        float v0 = xr[base + 0u] * s0;
        float v1 = xr[base + 1u] * s1;
        float v2 = xr[base + 2u] * s2;
        float v3 = xr[base + 3u] * s3;
        for (uint o = 0u; o < p.outliers; ++o) {
            int c = (o < 32u) ? tg_oc[o] : ocol[ulong(expert) * p.outliers + o];
            if (c >= 0 && (uint(c) >> 7u) == b) {
                if (uint(c) == base + 0u) v0 = 0.0f;
                if (uint(c) == base + 1u) v1 = 0.0f;
                if (uint(c) == base + 2u) v2 = 0.0f;
                if (uint(c) == base + 3u) v3 = 0.0f;
            }
        }
        ds41_fwht128_fp32(v0, v1, v2, v3, lane);
        dst[base + 0u] = v0; dst[base + 1u] = v1;
        dst[base + 2u] = v2; dst[base + 3u] = v3;
    }
}

struct Ds41JangMoeP {
    uint N; uint K; uint words; uint experts;
    uint routes; uint codec; uint mult; uint outliers;
    float mean0; float mean1; float inv_std0; float inv_std1;
    uint has_outliers; uint in_div; float swiglu_limit; uint use_in_perm;
};

/* Helper: decode 16 columns of one row (JANGT b2..b6, JANGH jh2/jh4, or CB2) into 4B-aligned threadgroup half* */
inline void ds41_decode_16cols_half(
    const device uint *row_ptr, uint step_idx, uint win, uint codec, uint mult,
    half2 inv_std_h, half2 neg_mu_isd_h, const device float *codebook,
    threadgroup half *out_p)
{
    threadgroup uint *out_u = reinterpret_cast<threadgroup uint *>(out_p);
    if (codec >= 2u && codec <= 6u) {
        uint u0 = 0u, u1 = 0u;
        if (codec == 2u) {
            uint w0 = row_ptr[step_idx];
            uint w1 = (win != 0u) ? row_ptr[step_idx + 1u] : 0u;
            u0 = (win == 0u) ? w0 : ((w0 >> 16u) | (w1 << 16u));
            #define DS_JT2_PAIR(SH) as_type<uint>(ds41_jangt_norm_code(u0 >> (SH), mult, inv_std_h, neg_mu_isd_h))
            out_u[0] = DS_JT2_PAIR(0u);  out_u[1] = DS_JT2_PAIR(2u);
            out_u[2] = DS_JT2_PAIR(4u);  out_u[3] = DS_JT2_PAIR(6u);
            out_u[4] = DS_JT2_PAIR(8u);  out_u[5] = DS_JT2_PAIR(10u);
            out_u[6] = DS_JT2_PAIR(12u); out_u[7] = DS_JT2_PAIR(14u);
            #undef DS_JT2_PAIR
        } else if (codec == 3u) {
            uint bit0 = 48u * step_idx + 24u * win;
            uint word0 = bit0 >> 5u, rem = bit0 & 31u;
            uint w0 = row_ptr[word0];
            uint w1 = (rem != 0u) ? row_ptr[word0 + 1u] : 0u;
            u0 = (rem == 0u) ? w0 : ((w0 >> rem) | (w1 << (32u - rem)));
            #define DS_JT3_PAIR(SH) as_type<uint>(ds41_jangt_norm_code(u0 >> (SH), mult, inv_std_h, neg_mu_isd_h))
            out_u[0] = DS_JT3_PAIR(0u);  out_u[1] = DS_JT3_PAIR(2u);
            out_u[2] = DS_JT3_PAIR(6u);  out_u[3] = DS_JT3_PAIR(8u);
            out_u[4] = DS_JT3_PAIR(12u); out_u[5] = DS_JT3_PAIR(14u);
            out_u[6] = DS_JT3_PAIR(18u); out_u[7] = DS_JT3_PAIR(20u);
            #undef DS_JT3_PAIR
        } else if (codec == 4u) {
            const device uint *rp = row_ptr + (step_idx << 1u) + win;
            uint w0 = rp[0], w1 = rp[1];
            u0 = w0;
            u1 = (w0 >> 24u) | (w1 << 8u);
            #define DS_JT4_PAIR(U, SH) as_type<uint>(ds41_jangt_norm_code((U) >> (SH), mult, inv_std_h, neg_mu_isd_h))
            out_u[0] = DS_JT4_PAIR(u0, 0u);  out_u[1] = DS_JT4_PAIR(u0, 4u);
            out_u[2] = DS_JT4_PAIR(u0, 8u);  out_u[3] = DS_JT4_PAIR(u0, 12u);
            out_u[4] = DS_JT4_PAIR(u0, 16u); out_u[5] = DS_JT4_PAIR(u0, 20u);
            out_u[6] = DS_JT4_PAIR(u1, 0u);  out_u[7] = DS_JT4_PAIR(u1, 4u);
            #undef DS_JT4_PAIR
        } else if (codec == 5u) {
            uint bit0 = 80u * step_idx + 40u * win;
            uint word0 = bit0 >> 5u, rem = bit0 & 31u;
            uint w0 = row_ptr[word0], w1 = row_ptr[word0 + 1u];
            uint w2 = (rem > 16u) ? row_ptr[word0 + 2u] : 0u;
            uint lsh = (32u - rem) & 31u;
            uint v0 = (rem == 0u) ? w0 : ((w0 >> rem) | (w1 << lsh));
            uint v1 = (rem == 0u) ? w1 : ((rem > 16u) ? ((w1 >> rem) | (w2 << lsh)) : (w1 >> rem));
            u1 = (v0 >> 24u) | (v1 << 8u);
            #define DS_JT5_PAIR(U, SH) as_type<uint>(ds41_jangt_norm_code((U) >> (SH), mult, inv_std_h, neg_mu_isd_h))
            out_u[0] = DS_JT5_PAIR(v0, 0u);  out_u[1] = DS_JT5_PAIR(v0, 4u);
            out_u[2] = DS_JT5_PAIR(v0, 10u); out_u[3] = DS_JT5_PAIR(v0, 14u);
            out_u[4] = DS_JT5_PAIR(v0, 20u); out_u[5] = DS_JT5_PAIR(u1, 0u);
            out_u[6] = DS_JT5_PAIR(u1, 6u);  out_u[7] = DS_JT5_PAIR(u1, 10u);
            #undef DS_JT5_PAIR
        } else {
            const device uint *rp = row_ptr + 3u * step_idx + win;
            uint w0 = rp[0], w1 = rp[1], w2 = (win != 0u) ? rp[2] : 0u;
            uint v0 = (win == 0u) ? w0 : ((w0 >> 16u) | (w1 << 16u));
            uint v1 = (win == 0u) ? w1 : ((w1 >> 16u) | (w2 << 16u));
            u1 = (v0 >> 24u) | (v1 << 8u);
            #define DS_JT6_PAIR(U, SH) as_type<uint>(ds41_jangt_norm_code((U) >> (SH), mult, inv_std_h, neg_mu_isd_h))
            out_u[0] = DS_JT6_PAIR(v0, 0u);  out_u[1] = DS_JT6_PAIR(v0, 6u);
            out_u[2] = DS_JT6_PAIR(v0, 12u); out_u[3] = DS_JT6_PAIR(v0, 18u);
            out_u[4] = DS_JT6_PAIR(u1, 0u);  out_u[5] = DS_JT6_PAIR(u1, 6u);
            out_u[6] = DS_JT6_PAIR(u1, 12u); out_u[7] = DS_JT6_PAIR(u1, 18u);
            #undef DS_JT6_PAIR
        }
        return;
    }
    threadgroup half2 *out_h2 = reinterpret_cast<threadgroup half2 *>(out_p);
    if (codec == 12u) {
        uint w = row_ptr[step_idx * 2u + win];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            out_h2[k] = half2(half(ds41_jangh2_level(w >> (4u * k))),
                              half(ds41_jangh2_level(w >> (4u * k + 2u))));
        }
    } else if (codec == 14u) {
        uint w0 = row_ptr[step_idx * 4u + win * 2u + 0u];
        uint w1 = row_ptr[step_idx * 4u + win * 2u + 1u];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            out_h2[k]      = half2(half(ds41_jangh4_level(w0 >> (8u * k))),
                                   half(ds41_jangh4_level(w0 >> (8u * k + 4u))));
            out_h2[4u + k] = half2(half(ds41_jangh4_level(w1 >> (8u * k))),
                                   half(ds41_jangh4_level(w1 >> (8u * k + 4u))));
        }
    } else {
        uint w = row_ptr[step_idx * 2u + win];
        half c0 = half(codebook[0]), c1 = half(codebook[1]);
        half c2 = half(codebook[2]), c3 = half(codebook[3]);
        #define DS_CB2(Q) (((Q) & 2u) ? (((Q) & 1u) ? c3 : c2) : (((Q) & 1u) ? c1 : c0))
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            out_h2[k] = half2(DS_CB2(w >> (4u * k)), DS_CB2(w >> (4u * k + 2u)));
        }
        #undef DS_CB2
    }
}

/* 1b. Metal 3.2 GOLD `simdgroup_half8x8` Grouped MoE Prefill for JANGHT / jangtq2 v2
 *     BM=32, BN=64, BK=32, 4 SGs (128 threads, WM=2, WN=2):
 *     Ws[64][34] (4,352 B, 1-way 0 BC!) + Xs[32][40] (2,560 B, 1-way 0 BC!) + row_scale[32] (128 B) = 7,040 B (GOLD!). */
kernel void be_m3_ds41_jangtq2_moe_h8x8(
    const device float *x_rot [[buffer(0)]],
    const device uint *packed [[buffer(1)]],
    const device float *scales_f32 [[buffer(2)]],
    const device half *scales_f16 [[buffer(3)]],
    const device float *codebook [[buffer(4)]],
    const device int *offsets [[buffer(5)]],
    const device float *x_orig [[buffer(6)]],
    const device int *ocol [[buffer(7)]],
    const device half *wout [[buffer(8)]],
    const device int *in_perm [[buffer(9)]],
    device float *out [[buffer(10)]],
    constant Ds41JangMoeP &p [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    constexpr int BM = 32;
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int W_PAD = 34;
    constexpr int X_PAD = 40;
    const uint y_col = tgid.x * uint(BN);
    if (y_col >= p.N) return;

    Ds41TileInfo ti = ds41_schedule_row_tile<BM>(offsets, int(p.experts), int(p.routes), int(tgid.y), uint(lane));
    if (!ti.ok) return;
    const int y_row = ti.row, expert = ti.expert;
    const short tgp_bm = ti.tgp_bm;

    alignas(16) threadgroup half Ws[BN][W_PAD]; /* 4,352 B (1-way 0 BC!) */
    alignas(16) threadgroup half Xs[BM][X_PAD]; /* 2,560 B (1-way 0 BC!) */
    threadgroup float row_scale[BM];            /*   128 B -> 7,040 B (GOLD!) */

    const uint tid = uint(sg) * 32u + uint(lane);
    /* 1-way bank-free mapping: each SG writes 32 distinct rows at 1 window (stride 68 B = 17 banks, gcd(17,32)=1!) */
    const uint w_row_local = (uint(sg) >> 1u) * 32u + uint(lane);
    const uint w_win = uint(sg) & 1u;
    /* 1-way bank-free X load: 8 rows/SG, 4 interleaved lanes/row (stride 80 B = 20 banks + lane4 -> 1-way!) */
    const uint x_row_local = tid >> 2u;
    const uint x_lane4 = tid & 3u;
    const half2 inv_std_h = half2(half(p.inv_std0), half(p.inv_std1));
    const half2 neg_mu_isd_h = half2(half(-p.mean0 * p.inv_std0), half(-p.mean1 * p.inv_std1));
    const device uint *w_exp = packed + ulong(expert) * ulong(p.N) * ulong(p.words);
    const uint w_gn = y_col + w_row_local;
    const device uint *w_rp = (w_gn < p.N) ? (w_exp + ulong(w_gn) * ulong(p.words)) : w_exp;

    const uint wm = uint(sg) >> 1u;
    const uint wn = uint(sg) & 1u;

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint steps = p.K >> 5u;
    for (uint st = 0u; st < steps; ++st) {
        uint k_base = st * uint(BK);
        float2 x0(0.0f), x1(0.0f), x2(0.0f), x3(0.0f);
        if (int(x_row_local) < int(tgp_bm)) {
            const device float *xp = x_rot + ulong(y_row + int(x_row_local)) * ulong(p.K) + k_base + x_lane4 * 2u;
            x0 = *(const device float2 *)(xp + 0u);
            x1 = *(const device float2 *)(xp + 8u);
            x2 = *(const device float2 *)(xp + 16u);
            x3 = *(const device float2 *)(xp + 24u);
        }
        float am = max(max(max(fabs(x0.x), fabs(x0.y)), max(fabs(x1.x), fabs(x1.y))),
                       max(max(fabs(x2.x), fabs(x2.y)), max(fabs(x3.x), fabs(x3.y))));
        am = max(am, simd_shuffle_xor(am, ushort(1)));
        am = max(am, simd_shuffle_xor(am, ushort(2)));
        float sc_step = ds41_half_step_scale(am);
        float inv_s = (sc_step == 1.0f) ? 1.0f : (1.0f / sc_step);
        if (x_lane4 == 0u) row_scale[x_row_local] = sc_step;
        *(threadgroup half2 *)(&Xs[x_row_local][0u  + x_lane4 * 2u]) = half2(x0 * inv_s);
        *(threadgroup half2 *)(&Xs[x_row_local][8u  + x_lane4 * 2u]) = half2(x1 * inv_s);
        *(threadgroup half2 *)(&Xs[x_row_local][16u + x_lane4 * 2u]) = half2(x2 * inv_s);
        *(threadgroup half2 *)(&Xs[x_row_local][24u + x_lane4 * 2u]) = half2(x3 * inv_s);

        threadgroup half *wp_dst = &Ws[w_row_local][w_win * 16u];
        if (w_gn < p.N) {
            ds41_decode_16cols_half(w_rp, st, w_win, p.codec, p.mult, inv_std_h, neg_mu_isd_h, codebook, wp_dst);
        } else {
            threadgroup uint *zu = reinterpret_cast<threadgroup uint *>(wp_dst);
            #pragma clang loop unroll(full)
            for (uint z = 0u; z < 8u; ++z) zu[z] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool any_tg_scale = false;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 32u; ++r) {
            if (row_scale[r] != 1.0f) any_tg_scale = true;
        }
        if (!any_tg_scale) {
            #pragma clang loop unroll(full)
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
                simdgroup_load(a0, &Xs[wm * 16u + 0u][ks], X_PAD);
                simdgroup_load(a1, &Xs[wm * 16u + 8u][ks], X_PAD);
                simdgroup_load(b0, &Ws[wn * 32u + 0u][ks], W_PAD, ulong2(0, 0), true);
                simdgroup_load(b1, &Ws[wn * 32u + 8u][ks], W_PAD, ulong2(0, 0), true);
                simdgroup_load(b2, &Ws[wn * 32u + 16u][ks], W_PAD, ulong2(0, 0), true);
                simdgroup_load(b3, &Ws[wn * 32u + 24u][ks], W_PAD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                simdgroup_multiply_accumulate(acc02, a0, b2, acc02);
                simdgroup_multiply_accumulate(acc03, a0, b3, acc03);
                simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
                simdgroup_multiply_accumulate(acc12, a1, b2, acc12);
                simdgroup_multiply_accumulate(acc13, a1, b3, acc13);
            }
        } else {
            /* Exact per-row dynamic half-step scaling via Ws scratch (0 extra TG, 0 alloca) */
            simdgroup_float8x8 t00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 t01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 t02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 t03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 t10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 t11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 t12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 t13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
                simdgroup_load(a0, &Xs[wm * 16u + 0u][ks], X_PAD);
                simdgroup_load(a1, &Xs[wm * 16u + 8u][ks], X_PAD);
                simdgroup_load(b0, &Ws[wn * 32u + 0u][ks], W_PAD, ulong2(0, 0), true);
                simdgroup_load(b1, &Ws[wn * 32u + 8u][ks], W_PAD, ulong2(0, 0), true);
                simdgroup_load(b2, &Ws[wn * 32u + 16u][ks], W_PAD, ulong2(0, 0), true);
                simdgroup_load(b3, &Ws[wn * 32u + 24u][ks], W_PAD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(t00, a0, b0, t00);
                simdgroup_multiply_accumulate(t01, a0, b1, t01);
                simdgroup_multiply_accumulate(t02, a0, b2, t02);
                simdgroup_multiply_accumulate(t03, a0, b3, t03);
                simdgroup_multiply_accumulate(t10, a1, b0, t10);
                simdgroup_multiply_accumulate(t11, a1, b1, t11);
                simdgroup_multiply_accumulate(t12, a1, b2, t12);
                simdgroup_multiply_accumulate(t13, a1, b3, t13);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup float *sc_buf = reinterpret_cast<threadgroup float *>(&Ws[0][0]) + uint(sg) * 128u;
            #define DS_M3_SCALE_ACC(ACC, TMP, RBASE) do { \
                simdgroup_store((ACC), sc_buf, 8u); \
                simdgroup_store((TMP), sc_buf + 64u, 8u); \
                simdgroup_barrier(mem_flags::mem_threadgroup); \
                uint i0 = uint(lane), i1 = uint(lane) + 32u; \
                sc_buf[i0] = fma(sc_buf[64u + i0], row_scale[(RBASE) + (i0 >> 3u)], sc_buf[i0]); \
                sc_buf[i1] = fma(sc_buf[64u + i1], row_scale[(RBASE) + (i1 >> 3u)], sc_buf[i1]); \
                simdgroup_barrier(mem_flags::mem_threadgroup); \
                simdgroup_load((ACC), sc_buf, 8u); \
            } while (0)
            DS_M3_SCALE_ACC(acc00, t00, wm * 16u + 0u);
            DS_M3_SCALE_ACC(acc01, t01, wm * 16u + 0u);
            DS_M3_SCALE_ACC(acc02, t02, wm * 16u + 0u);
            DS_M3_SCALE_ACC(acc03, t03, wm * 16u + 0u);
            DS_M3_SCALE_ACC(acc10, t10, wm * 16u + 8u);
            DS_M3_SCALE_ACC(acc11, t11, wm * 16u + 8u);
            DS_M3_SCALE_ACC(acc12, t12, wm * 16u + 8u);
            DS_M3_SCALE_ACC(acc13, t13, wm * 16u + 8u);
            #undef DS_M3_SCALE_ACC
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* Epilogue: alias Ws[64][34] (4,352 B >= 4,096 B) as stage[4][256] floats (1024 B/SG) */
    threadgroup float *stage = reinterpret_cast<threadgroup float *>(&Ws[0][0]);
    threadgroup float *sg_st = stage + uint(sg) * 256u;

    const bool use_f32_scale = (p.codec >= 2u && p.codec <= 6u);
    const device float *sc32_e = scales_f32 + ulong(expert) * ulong(p.N);
    const device half *sc16_e = scales_f16 + ulong(expert) * ulong(p.N);
    const device int *oc_e = ocol + ulong(expert) * ulong(p.outliers);

    #pragma clang loop unroll(full)
    for (uint nh = 0u; nh < 2u; ++nh) {
        if (nh == 0u) {
            simdgroup_store(acc00, sg_st + 0u * 16u + 0u, 16u);
            simdgroup_store(acc01, sg_st + 0u * 16u + 8u, 16u);
            simdgroup_store(acc10, sg_st + 8u * 16u + 0u, 16u);
            simdgroup_store(acc11, sg_st + 8u * 16u + 8u, 16u);
        } else {
            simdgroup_store(acc02, sg_st + 0u * 16u + 0u, 16u);
            simdgroup_store(acc03, sg_st + 0u * 16u + 8u, 16u);
            simdgroup_store(acc12, sg_st + 8u * 16u + 0u, 16u);
            simdgroup_store(acc13, sg_st + 8u * 16u + 8u, 16u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = uint(lane); idx < 256u; idx += 32u) {
            uint lr = idx >> 4u;
            uint lc = idx & 15u;
            uint r_abs = uint(y_row) + wm * 16u + lr;
            uint c_abs = y_col + wn * 32u + nh * 16u + lc;
            if (int(wm * 16u + lr) < int(tgp_bm) && c_abs < p.N) {
                float sc = use_f32_scale ? sc32_e[c_abs] : float(sc16_e[c_abs]);
                float val = sg_st[idx] * sc;
                if (p.has_outliers != 0u && p.outliers > 0u) {
                    uint src_r = (p.use_in_perm != 0u)
                        ? (uint(in_perm[r_abs]) / max(p.in_div, 1u))
                        : r_abs;
                    const device half *wo = wout + (ulong(expert) * ulong(p.N) + c_abs) * ulong(p.outliers);
                    for (uint o = 0u; o < p.outliers; ++o) {
                        int col = oc_e[o];
                        if (col >= 0 && uint(col) < p.K) {
                            val = fma(x_orig[ulong(src_r) * p.K + uint(col)], float(wo[o]), val);
                        }
                    }
                }
                out[ulong(r_abs) * ulong(p.N) + c_abs] = val;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* Helper: fast 32-bit 16-col dot against register float4 (x0..x3) for JANGT b2..b6, JANGH jh2/jh4, or CB2 */
inline float ds41_dot16_jang_reg(
    const device uint *wr, uint first_col, uint words, uint codec, uint mult,
    half2 inv_std_h, half2 neg_mu_isd_h, float4 cb,
    float4 x0, float4 x1, float4 x2, float4 x3)
{
    if (codec == 3u) {
        /* jt1.5 (bits_x2 = 3): 24 bits/window */
        uint bit0 = (first_col >> 1u) * 3u;
        uint widx = bit0 >> 5u, rem = bit0 & 31u;
        uint w0 = wr[widx];
        uint w1 = (rem != 0u && widx + 1u < words) ? wr[widx + 1u] : 0u;
        uint u0 = (rem == 0u) ? w0 : ((w0 >> rem) | (w1 << (32u - rem)));
        #define DS_J3(SH, A, B) do { \
            half2 wn = ds41_jangt_norm_code(metal::extract_bits(u0, (SH), 12u), mult, inv_std_h, neg_mu_isd_h); \
            acc = fma((A), float(wn.x), fma((B), float(wn.y), acc)); \
        } while (0)
        float acc = 0.0f;
        DS_J3(0u,  x0.x, x0.y); DS_J3(2u,  x0.z, x0.w);
        DS_J3(6u,  x1.x, x1.y); DS_J3(8u,  x1.z, x1.w);
        DS_J3(12u, x2.x, x2.y); DS_J3(14u, x2.z, x2.w);
        DS_J3(18u, x3.x, x3.y); DS_J3(20u, x3.z, x3.w);
        #undef DS_J3
        return acc;
    }
    if (codec == 4u) {
        /* jt2 (bits_x2 = 4): 32 bits/window (exact word aligned!) */
        uint widx = first_col >> 4u;
        uint w0 = wr[widx];
        uint w1 = (widx + 1u < words) ? wr[widx + 1u] : 0u;
        uint u1 = (w0 >> 24u) | (w1 << 8u);
        #define DS_J4(U, SH, A, B) do { \
            half2 wn = ds41_jangt_norm_code(metal::extract_bits((U), (SH), 12u), mult, inv_std_h, neg_mu_isd_h); \
            acc = fma((A), float(wn.x), fma((B), float(wn.y), acc)); \
        } while (0)
        float acc = 0.0f;
        DS_J4(w0, 0u,  x0.x, x0.y); DS_J4(w0, 4u,  x0.z, x0.w);
        DS_J4(w0, 8u,  x1.x, x1.y); DS_J4(w0, 12u, x1.z, x1.w);
        DS_J4(w0, 16u, x2.x, x2.y); DS_J4(w0, 20u, x2.z, x2.w);
        DS_J4(u1, 0u,  x3.x, x3.y); DS_J4(u1, 4u,  x3.z, x3.w);
        #undef DS_J4
        return acc;
    }
    if (codec == 2u) {
        /* jt1 (bits_x2 = 2): 16 bits/window */
        uint widx = first_col >> 5u;
        uint win = (first_col >> 4u) & 1u;
        uint w0 = wr[widx];
        uint w1 = (win != 0u && widx + 1u < words) ? wr[widx + 1u] : 0u;
        uint u0 = (win == 0u) ? w0 : ((w0 >> 16u) | (w1 << 16u));
        #define DS_J2(SH, A, B) do { \
            half2 wn = ds41_jangt_norm_code(metal::extract_bits(u0, (SH), 12u), mult, inv_std_h, neg_mu_isd_h); \
            acc = fma((A), float(wn.x), fma((B), float(wn.y), acc)); \
        } while (0)
        float acc = 0.0f;
        DS_J2(0u,  x0.x, x0.y); DS_J2(2u,  x0.z, x0.w);
        DS_J2(4u,  x1.x, x1.y); DS_J2(6u,  x1.z, x1.w);
        DS_J2(8u,  x2.x, x2.y); DS_J2(10u, x2.z, x2.w);
        DS_J2(12u, x3.x, x3.y); DS_J2(14u, x3.z, x3.w);
        #undef DS_J2
        return acc;
    }
    if (codec == 5u || codec == 6u) {
        uint bit0 = (first_col >> 1u) * codec;
        uint word0 = bit0 >> 5u, sh0 = bit0 & 31u;
        uint w0 = wr[word0];
        uint w1 = (word0 + 1u < words) ? wr[word0 + 1u] : 0u;
        uint w2 = (word0 + 2u < words) ? wr[word0 + 2u] : 0u;
        uint lsh = (32u - sh0) & 31u;
        uint v0 = (sh0 == 0u) ? w0 : ((w0 >> sh0) | (w1 << lsh));
        uint v1 = (sh0 == 0u) ? w1 : ((w1 >> sh0) | (w2 << lsh));
        uint u1 = (v0 >> 24u) | (v1 << 8u);
        float acc = 0.0f;
        #define DS_J56(U, SH, A, B) do { \
            half2 wn = ds41_jangt_norm_code(metal::extract_bits((U), (SH), 12u), mult, inv_std_h, neg_mu_isd_h); \
            acc = fma((A), float(wn.x), fma((B), float(wn.y), acc)); \
        } while (0)
        if (codec == 5u) {
            DS_J56(v0, 0u,  x0.x, x0.y); DS_J56(v0, 4u,  x0.z, x0.w);
            DS_J56(v0, 10u, x1.x, x1.y); DS_J56(v0, 14u, x1.z, x1.w);
            DS_J56(v0, 20u, x2.x, x2.y); DS_J56(u1, 0u,  x2.z, x2.w);
            DS_J56(u1, 6u,  x3.x, x3.y); DS_J56(u1, 10u, x3.z, x3.w);
        } else {
            DS_J56(v0, 0u,  x0.x, x0.y); DS_J56(v0, 6u,  x0.z, x0.w);
            DS_J56(v0, 12u, x1.x, x1.y); DS_J56(v0, 18u, x1.z, x1.w);
            DS_J56(u1, 0u,  x2.x, x2.y); DS_J56(u1, 6u,  x2.z, x2.w);
            DS_J56(u1, 12u, x3.x, x3.y); DS_J56(u1, 18u, x3.z, x3.w);
        }
        #undef DS_J56
        return acc;
    }
    if (codec == 12u) {
        uint w = wr[first_col >> 4u];
        float acc = 0.0f;
        acc = fma(x0.x, ds41_jangh2_level(w >> 0u),  fma(x0.y, ds41_jangh2_level(w >> 2u),  fma(x0.z, ds41_jangh2_level(w >> 4u),  fma(x0.w, ds41_jangh2_level(w >> 6u),  acc))));
        acc = fma(x1.x, ds41_jangh2_level(w >> 8u),  fma(x1.y, ds41_jangh2_level(w >> 10u), fma(x1.z, ds41_jangh2_level(w >> 12u), fma(x1.w, ds41_jangh2_level(w >> 14u), acc))));
        acc = fma(x2.x, ds41_jangh2_level(w >> 16u), fma(x2.y, ds41_jangh2_level(w >> 18u), fma(x2.z, ds41_jangh2_level(w >> 20u), fma(x2.w, ds41_jangh2_level(w >> 22u), acc))));
        acc = fma(x3.x, ds41_jangh2_level(w >> 24u), fma(x3.y, ds41_jangh2_level(w >> 26u), fma(x3.z, ds41_jangh2_level(w >> 28u), fma(x3.w, ds41_jangh2_level(w >> 30u), acc))));
        return acc;
    }
    if (codec == 14u) {
        uint2 w01 = *(const device uint2 *)(wr + (first_col >> 3u));
        float acc = 0.0f;
        acc = fma(x0.x, ds41_jangh4_level(w01.x >> 0u),  fma(x0.y, ds41_jangh4_level(w01.x >> 4u),  fma(x0.z, ds41_jangh4_level(w01.x >> 8u),  fma(x0.w, ds41_jangh4_level(w01.x >> 12u), acc))));
        acc = fma(x1.x, ds41_jangh4_level(w01.x >> 16u), fma(x1.y, ds41_jangh4_level(w01.x >> 20u), fma(x1.z, ds41_jangh4_level(w01.x >> 24u), fma(x1.w, ds41_jangh4_level(w01.x >> 28u), acc))));
        acc = fma(x2.x, ds41_jangh4_level(w01.y >> 0u),  fma(x2.y, ds41_jangh4_level(w01.y >> 4u),  fma(x2.z, ds41_jangh4_level(w01.y >> 8u),  fma(x2.w, ds41_jangh4_level(w01.y >> 12u), acc))));
        acc = fma(x3.x, ds41_jangh4_level(w01.y >> 16u), fma(x3.y, ds41_jangh4_level(w01.y >> 20u), fma(x3.z, ds41_jangh4_level(w01.y >> 24u), fma(x3.w, ds41_jangh4_level(w01.y >> 28u), acc))));
        return acc;
    }
    uint w = wr[first_col >> 4u];
    #define DS_CB2R(Q) (((Q) & 2u) ? (((Q) & 1u) ? cb.w : cb.z) : (((Q) & 1u) ? cb.y : cb.x))
    float acc = 0.0f;
    acc = fma(x0.x, DS_CB2R(w >> 0u),  fma(x0.y, DS_CB2R(w >> 2u),  fma(x0.z, DS_CB2R(w >> 4u),  fma(x0.w, DS_CB2R(w >> 6u),  acc))));
    acc = fma(x1.x, DS_CB2R(w >> 8u),  fma(x1.y, DS_CB2R(w >> 10u), fma(x1.z, DS_CB2R(w >> 12u), fma(x1.w, DS_CB2R(w >> 14u), acc))));
    acc = fma(x2.x, DS_CB2R(w >> 16u), fma(x2.y, DS_CB2R(w >> 18u), fma(x2.z, DS_CB2R(w >> 20u), fma(x2.w, DS_CB2R(w >> 22u), acc))));
    acc = fma(x3.x, DS_CB2R(w >> 24u), fma(x3.y, DS_CB2R(w >> 26u), fma(x3.z, DS_CB2R(w >> 28u), fma(x3.w, DS_CB2R(w >> 30u), acc))));
    #undef DS_CB2R
    return acc;
}

struct Ds41JangDecP {
    uint M; uint N; uint K; uint words;
    uint experts; uint topk; uint codec; uint mult;
    uint outliers; uint has_cs; uint has_outliers; uint use_h32;
    float mean0; float mean1; float inv_std0; float inv_std1;
    float swiglu_limit; uint pad0; uint pad1; uint pad2;
};

/* 1c. Launch 1 Fused M=1 JANGHT/jangtq2 Gate+Up+ClampedSwiGLU(10.0) Decode Megakernel
 *     16 output rows/TG (4 rows/SG): H128/H32 rotation computed ONCE per 512 cols and reused
 *     across 32 dot products (4 Gate + 4 Up rows per SG from registers!), TG = 2,240 B (GOLD!).
 *     Grid: [ceil_div(N, 16), topk, 1], Group: [128, 1, 1]. */
kernel void be_ds41_jangtq2_moe_pair_swiglu_m1(
    const device float *x [[buffer(0)]],
    const device float *su [[buffer(1)]],
    const device float *cs [[buffer(2)]],
    const device int *ocol [[buffer(3)]],
    const device uint *w_gate [[buffer(4)]],
    const device float *sc_gate_f32 [[buffer(5)]],
    const device half *sc_gate_f16 [[buffer(6)]],
    const device half *wo_gate [[buffer(7)]],
    const device uint *w_up [[buffer(8)]],
    const device float *sc_up_f32 [[buffer(9)]],
    const device half *sc_up_f16 [[buffer(10)]],
    const device half *wo_up [[buffer(11)]],
    const device float *cb_gate [[buffer(12)]],
    const device float *cb_up [[buffer(13)]],
    const device int *route_ids [[buffer(14)]],
    device float *inter_out [[buffer(15)]],
    constant Ds41JangDecP &p [[buffer(16)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n0 = tgid.x * 16u + uint(sg) * 4u;
    uint slot = tgid.y;
    if (slot >= p.topk) return;
    int e_id = route_ids[slot];
    if (e_id < 0 || uint(e_id) >= p.experts) {
        if (lane == 0u) {
            for (uint r = 0u; r < 4u; ++r)
                if (n0 + r < p.N) inter_out[ulong(slot) * p.N + n0 + r] = NAN;
        }
        return;
    }
    uint expert = uint(e_id);

    alignas(16) threadgroup float xrot_blk[16][33]; /* 2,112 B (1-way 0 BC!) */
    threadgroup int tg_oc[32];                      /*   128 B -> 2,240 B (GOLD!) */

    uint tid = uint(sg) * 32u + uint(lane);
    uint n_out = min(p.outliers, 32u);
    if (p.has_outliers != 0u && tid < n_out) {
        tg_oc[tid] = ocol[ulong(expert) * p.outliers + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong exp_base = ulong(expert) * ulong(p.N);
    const ulong ri0 = exp_base + min(n0 + 0u, p.N - 1u);
    const ulong ri1 = exp_base + min(n0 + 1u, p.N - 1u);
    const ulong ri2 = exp_base + min(n0 + 2u, p.N - 1u);
    const ulong ri3 = exp_base + min(n0 + 3u, p.N - 1u);
    const device uint *wg0 = w_gate + ri0 * ulong(p.words), *wu0 = w_up + ri0 * ulong(p.words);
    const device uint *wg1 = w_gate + ri1 * ulong(p.words), *wu1 = w_up + ri1 * ulong(p.words);
    const device uint *wg2 = w_gate + ri2 * ulong(p.words), *wu2 = w_up + ri2 * ulong(p.words);
    const device uint *wg3 = w_gate + ri3 * ulong(p.words), *wu3 = w_up + ri3 * ulong(p.words);
    const device float *cs_e = cs + ulong(expert) * p.K;
    const half2 inv_std_h = half2(half(p.inv_std0), half(p.inv_std1));
    const half2 neg_mu_isd_h = half2(half(-p.mean0 * p.inv_std0), half(-p.mean1 * p.inv_std1));
    const float4 cbg = (p.codec == 16u) ? *(const device float4 *)(cb_gate) : float4(0.0f);
    const float4 cbu = (p.codec == 16u) ? *(const device float4 *)(cb_up)   : float4(0.0f);

    float4 ag(0.0f), au(0.0f);

    for (uint block = 0u; block < p.K; block += 512u) {
        uint sg_base = block + uint(sg) * 128u;
        if (sg_base < p.K) {
            if (p.use_h32 != 0u) {
                #pragma clang loop unroll(full)
                for (uint sb = 0u; sb < 4u; ++sb) {
                    uint col = sg_base + sb * 32u + uint(lane);
                    xrot_blk[uint(sg) * 4u + sb][lane] =
                        (col < p.K) ? ds41_fwht32_fp32(x[col], lane) : 0.0f;
                }
            } else {
                uint col4 = sg_base + uint(lane) * 4u;
                float4 sv = *(const device float4 *)(su + col4);
                if (p.has_cs != 0u) sv *= *(const device float4 *)(cs_e + col4);
                float4 vv = *(const device float4 *)(x + col4) * sv;
                float v0 = vv.x, v1 = vv.y, v2 = vv.z, v3 = vv.w;
                if (p.has_outliers != 0u) {
                    uint b_id = sg_base >> 7u;
                    for (uint o = 0u; o < n_out; ++o) {
                        int c = tg_oc[o];
                        if (c >= 0 && (uint(c) >> 7u) == b_id) {
                            if (uint(c) == col4 + 0u) v0 = 0.0f;
                            if (uint(c) == col4 + 1u) v1 = 0.0f;
                            if (uint(c) == col4 + 2u) v2 = 0.0f;
                            if (uint(c) == col4 + 3u) v3 = 0.0f;
                        }
                    }
                }
                ds41_fwht128_fp32(v0, v1, v2, v3, lane);
                uint xr = uint(sg) * 4u + (uint(lane) >> 3u);
                uint xc = (uint(lane) & 7u) * 4u;
                xrot_blk[xr][xc + 0u] = v0; xrot_blk[xr][xc + 1u] = v1;
                xrot_blk[xr][xc + 2u] = v2; xrot_blk[xr][xc + 3u] = v3;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint first = block + uint(lane) * 16u;
        if (n0 < p.N && first < p.K) {
            const threadgroup float *xp = &xrot_blk[uint(lane) >> 1u][(uint(lane) & 1u) * 16u];
            float4 x0(xp[0], xp[1], xp[2], xp[3]), x1(xp[4], xp[5], xp[6], xp[7]);
            float4 x2(xp[8], xp[9], xp[10], xp[11]), x3(xp[12], xp[13], xp[14], xp[15]);
            ag.x += ds41_dot16_jang_reg(wg0, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbg, x0, x1, x2, x3);
            au.x += ds41_dot16_jang_reg(wu0, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbu, x0, x1, x2, x3);
            if (n0 + 1u < p.N) {
                ag.y += ds41_dot16_jang_reg(wg1, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbg, x0, x1, x2, x3);
                au.y += ds41_dot16_jang_reg(wu1, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbu, x0, x1, x2, x3);
            }
            if (n0 + 2u < p.N) {
                ag.z += ds41_dot16_jang_reg(wg2, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbg, x0, x1, x2, x3);
                au.z += ds41_dot16_jang_reg(wu2, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbu, x0, x1, x2, x3);
            }
            if (n0 + 3u < p.N) {
                ag.w += ds41_dot16_jang_reg(wg3, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbg, x0, x1, x2, x3);
                au.w += ds41_dot16_jang_reg(wu3, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbu, x0, x1, x2, x3);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (n0 >= p.N) return;
    bool f32_sc = (p.codec >= 2u && p.codec <= 6u);
    #define DS_J_EMIT(R, AGV, AUV, RI) do { \
        if (n0 + (R) < p.N) { \
            float dg = simd_sum((AGV)); \
            float du = simd_sum((AUV)); \
            float eg = 0.0f, eu = 0.0f; \
            if (p.has_outliers != 0u && uint(lane) < p.outliers) { \
                int c = (uint(lane) < 32u) ? tg_oc[lane] : ocol[ulong(expert) * p.outliers + lane]; \
                if (c >= 0 && uint(c) < p.K) { \
                    float xv = x[uint(c)]; \
                    eg = xv * float(wo_gate[(RI) * ulong(p.outliers) + lane]); \
                    eu = xv * float(wo_up[(RI) * ulong(p.outliers) + lane]); \
                } \
            } \
            eg = simd_sum(eg); eu = simd_sum(eu); \
            if (lane == 0u) { \
                float sg_v = f32_sc ? sc_gate_f32[(RI)] : float(sc_gate_f16[(RI)]); \
                float su_v = f32_sc ? sc_up_f32[(RI)]   : float(sc_up_f16[(RI)]); \
                inter_out[ulong(slot) * p.N + n0 + (R)] = ds41_clamped_swiglu(fma(dg, sg_v, eg), fma(du, su_v, eu), p.swiglu_limit); \
            } \
        } \
    } while (0)
    DS_J_EMIT(0u, ag.x, au.x, ri0);
    DS_J_EMIT(1u, ag.y, au.y, ri1);
    DS_J_EMIT(2u, ag.z, au.z, ri2);
    DS_J_EMIT(3u, ag.w, au.w, ri3);
    #undef DS_J_EMIT
}

/* 1d. Launch 1 Fused M=2..8 JANGHT/jangtq2 Gate+Up+ClampedSwiGLU(10.0) Decode/Verify
 *     Grid: [ceil_div(N, 16), topk, 1], Group: [128, 1, 1], TG = 2,240 B (GOLD!). */
kernel void be_ds41_jangtq2_moe_pair_swiglu_m8(
    const device float *x [[buffer(0)]],
    const device float *su [[buffer(1)]],
    const device float *cs [[buffer(2)]],
    const device int *ocol [[buffer(3)]],
    const device uint *w_gate [[buffer(4)]],
    const device float *sc_gate_f32 [[buffer(5)]],
    const device half *sc_gate_f16 [[buffer(6)]],
    const device half *wo_gate [[buffer(7)]],
    const device uint *w_up [[buffer(8)]],
    const device float *sc_up_f32 [[buffer(9)]],
    const device half *sc_up_f16 [[buffer(10)]],
    const device half *wo_up [[buffer(11)]],
    const device float *cb_gate [[buffer(12)]],
    const device float *cb_up [[buffer(13)]],
    const device int *route_ids [[buffer(14)]],
    device float *inter_out [[buffer(15)]],
    constant Ds41JangDecP &p [[buffer(16)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n0 = tgid.x * 16u + uint(sg) * 4u;
    uint slot = tgid.y;
    uint M = p.M;
    if (slot >= p.topk || M == 0u) return;

    alignas(16) threadgroup float xrot_blk[16][33]; /* 2,112 B (1-way 0 BC!) */
    threadgroup int tg_oc[32];                      /*   128 B -> 2,240 B (GOLD!) */

    const half2 inv_std_h = half2(half(p.inv_std0), half(p.inv_std1));
    const half2 neg_mu_isd_h = half2(half(-p.mean0 * p.inv_std0), half(-p.mean1 * p.inv_std1));
    const float4 cbg = (p.codec == 16u) ? *(const device float4 *)(cb_gate) : float4(0.0f);
    const float4 cbu = (p.codec == 16u) ? *(const device float4 *)(cb_up)   : float4(0.0f);
    const bool f32_sc = (p.codec >= 2u && p.codec <= 6u);

    for (uint m = 0u; m < M; ++m) {
        int e_id = route_ids[m * p.topk + slot];
        if (e_id < 0 || uint(e_id) >= p.experts) {
            if (lane == 0u) {
                for (uint r = 0u; r < 4u; ++r)
                    if (n0 + r < p.N) inter_out[ulong(m * p.topk + slot) * p.N + n0 + r] = NAN;
            }
            continue;
        }
        uint expert = uint(e_id);
        uint tid = uint(sg) * 32u + uint(lane);
        uint n_out = min(p.outliers, 32u);
        if (p.has_outliers != 0u && tid < n_out) {
            tg_oc[tid] = ocol[ulong(expert) * p.outliers + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const device float *xm = x + ulong(m) * p.K;
        const device float *cs_e = cs + ulong(expert) * p.K;
        const ulong exp_base = ulong(expert) * ulong(p.N);
        const ulong ri0 = exp_base + min(n0 + 0u, p.N - 1u);
        const ulong ri1 = exp_base + min(n0 + 1u, p.N - 1u);
        const ulong ri2 = exp_base + min(n0 + 2u, p.N - 1u);
        const ulong ri3 = exp_base + min(n0 + 3u, p.N - 1u);
        const device uint *wg0 = w_gate + ri0 * ulong(p.words), *wu0 = w_up + ri0 * ulong(p.words);
        const device uint *wg1 = w_gate + ri1 * ulong(p.words), *wu1 = w_up + ri1 * ulong(p.words);
        const device uint *wg2 = w_gate + ri2 * ulong(p.words), *wu2 = w_up + ri2 * ulong(p.words);
        const device uint *wg3 = w_gate + ri3 * ulong(p.words), *wu3 = w_up + ri3 * ulong(p.words);

        float4 ag(0.0f), au(0.0f);
        for (uint block = 0u; block < p.K; block += 512u) {
            uint sg_base = block + uint(sg) * 128u;
            if (sg_base < p.K) {
                if (p.use_h32 != 0u) {
                    #pragma clang loop unroll(full)
                    for (uint sb = 0u; sb < 4u; ++sb) {
                        uint col = sg_base + sb * 32u + uint(lane);
                        xrot_blk[uint(sg) * 4u + sb][lane] =
                            (col < p.K) ? ds41_fwht32_fp32(xm[col], lane) : 0.0f;
                    }
                } else {
                    uint col4 = sg_base + uint(lane) * 4u;
                    float4 sv = *(const device float4 *)(su + col4);
                    if (p.has_cs != 0u) sv *= *(const device float4 *)(cs_e + col4);
                    float4 vv = *(const device float4 *)(xm + col4) * sv;
                    float v0 = vv.x, v1 = vv.y, v2 = vv.z, v3 = vv.w;
                    if (p.has_outliers != 0u) {
                        uint b_id = sg_base >> 7u;
                        for (uint o = 0u; o < n_out; ++o) {
                            int c = tg_oc[o];
                            if (c >= 0 && (uint(c) >> 7u) == b_id) {
                                if (uint(c) == col4 + 0u) v0 = 0.0f;
                                if (uint(c) == col4 + 1u) v1 = 0.0f;
                                if (uint(c) == col4 + 2u) v2 = 0.0f;
                                if (uint(c) == col4 + 3u) v3 = 0.0f;
                            }
                        }
                    }
                    ds41_fwht128_fp32(v0, v1, v2, v3, lane);
                    uint xr = uint(sg) * 4u + (uint(lane) >> 3u);
                    uint xc = (uint(lane) & 7u) * 4u;
                    xrot_blk[xr][xc + 0u] = v0; xrot_blk[xr][xc + 1u] = v1;
                    xrot_blk[xr][xc + 2u] = v2; xrot_blk[xr][xc + 3u] = v3;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint first = block + uint(lane) * 16u;
            if (n0 < p.N && first < p.K) {
                const threadgroup float *xp = &xrot_blk[uint(lane) >> 1u][(uint(lane) & 1u) * 16u];
                float4 x0(xp[0], xp[1], xp[2], xp[3]), x1(xp[4], xp[5], xp[6], xp[7]);
                float4 x2(xp[8], xp[9], xp[10], xp[11]), x3(xp[12], xp[13], xp[14], xp[15]);
                ag.x += ds41_dot16_jang_reg(wg0, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbg, x0, x1, x2, x3);
                au.x += ds41_dot16_jang_reg(wu0, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbu, x0, x1, x2, x3);
                if (n0 + 1u < p.N) {
                    ag.y += ds41_dot16_jang_reg(wg1, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbg, x0, x1, x2, x3);
                    au.y += ds41_dot16_jang_reg(wu1, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbu, x0, x1, x2, x3);
                }
                if (n0 + 2u < p.N) {
                    ag.z += ds41_dot16_jang_reg(wg2, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbg, x0, x1, x2, x3);
                    au.z += ds41_dot16_jang_reg(wu2, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbu, x0, x1, x2, x3);
                }
                if (n0 + 3u < p.N) {
                    ag.w += ds41_dot16_jang_reg(wg3, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbg, x0, x1, x2, x3);
                    au.w += ds41_dot16_jang_reg(wu3, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbu, x0, x1, x2, x3);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (n0 < p.N) {
            #define DS_J_EMIT8(R, AGV, AUV, RI) do { \
                if (n0 + (R) < p.N) { \
                    float dg = simd_sum((AGV)); \
                    float du = simd_sum((AUV)); \
                    float eg = 0.0f, eu = 0.0f; \
                    if (p.has_outliers != 0u && uint(lane) < p.outliers) { \
                        int c = (uint(lane) < 32u) ? tg_oc[lane] : ocol[ulong(expert) * p.outliers + lane]; \
                        if (c >= 0 && uint(c) < p.K) { \
                            float xv = xm[uint(c)]; \
                            eg = xv * float(wo_gate[(RI) * ulong(p.outliers) + lane]); \
                            eu = xv * float(wo_up[(RI) * ulong(p.outliers) + lane]); \
                        } \
                    } \
                    eg = simd_sum(eg); eu = simd_sum(eu); \
                    if (lane == 0u) { \
                        float sg_v = f32_sc ? sc_gate_f32[(RI)] : float(sc_gate_f16[(RI)]); \
                        float su_v = f32_sc ? sc_up_f32[(RI)]   : float(sc_up_f16[(RI)]); \
                        inter_out[ulong(m * p.topk + slot) * p.N + n0 + (R)] = ds41_clamped_swiglu(fma(dg, sg_v, eg), fma(du, su_v, eu), p.swiglu_limit); \
                    } \
                } \
            } while (0)
            DS_J_EMIT8(0u, ag.x, au.x, ri0);
            DS_J_EMIT8(1u, ag.y, au.y, ri1);
            DS_J_EMIT8(2u, ag.z, au.z, ri2);
            DS_J_EMIT8(3u, ag.w, au.w, ri3);
            #undef DS_J_EMIT8
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* 1e. Launch 2 Fused M=1 JANGHT/jangtq2 Down + Router-Weighted Combine (16 rows/TG, 0 atomics!)
 *     Grid: [ceil_div(H, 16), 1, 1], Group: [128, 1, 1], TG = 2,240 B (GOLD!). */
kernel void be_ds41_jangtq2_moe_down_combine_m1(
    const device float *inter [[buffer(0)]],
    const device float *su [[buffer(1)]],
    const device float *cs [[buffer(2)]],
    const device int *ocol [[buffer(3)]],
    const device uint *w_down [[buffer(4)]],
    const device float *sc_f32 [[buffer(5)]],
    const device half *sc_f16 [[buffer(6)]],
    const device half *wo_down [[buffer(7)]],
    const device float *cb_down [[buffer(8)]],
    const device int *route_ids [[buffer(9)]],
    const device float *route_weights [[buffer(10)]],
    device float *out [[buffer(11)]],
    constant Ds41JangDecP &p [[buffer(12)]],
    uint tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n0 = tgid * 16u + uint(sg) * 4u;
    alignas(16) threadgroup float xrot_blk[16][33]; /* 2,112 B (1-way 0 BC!) */
    threadgroup int tg_oc[32];                      /*   128 B -> 2,240 B (GOLD!) */

    const half2 inv_std_h = half2(half(p.inv_std0), half(p.inv_std1));
    const half2 neg_mu_isd_h = half2(half(-p.mean0 * p.inv_std0), half(-p.mean1 * p.inv_std1));
    const float4 cbd = (p.codec == 16u) ? *(const device float4 *)(cb_down) : float4(0.0f);
    const bool f32_sc = (p.codec >= 2u && p.codec <= 6u);
    uint tid = uint(sg) * 32u + uint(lane);
    uint n_out = min(p.outliers, 32u);

    float4 total(0.0f);
    for (uint slot = 0u; slot < p.topk; ++slot) {
        int e_id = route_ids[slot];
        if (e_id < 0 || uint(e_id) >= p.experts) { total = float4(NAN); continue; }
        uint expert = uint(e_id);
        float rw = route_weights[slot];
        if (p.has_outliers != 0u && tid < n_out) {
            tg_oc[tid] = ocol[ulong(expert) * p.outliers + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const device float *xs = inter + ulong(slot) * p.K;
        const device float *cs_e = cs + ulong(expert) * p.K;
        const ulong exp_base = ulong(expert) * ulong(p.N);
        const ulong ri0 = exp_base + min(n0 + 0u, p.N - 1u);
        const ulong ri1 = exp_base + min(n0 + 1u, p.N - 1u);
        const ulong ri2 = exp_base + min(n0 + 2u, p.N - 1u);
        const ulong ri3 = exp_base + min(n0 + 3u, p.N - 1u);
        const device uint *wd0 = w_down + ri0 * ulong(p.words);
        const device uint *wd1 = w_down + ri1 * ulong(p.words);
        const device uint *wd2 = w_down + ri2 * ulong(p.words);
        const device uint *wd3 = w_down + ri3 * ulong(p.words);

        float4 acc(0.0f);
        for (uint block = 0u; block < p.K; block += 512u) {
            uint sg_base = block + uint(sg) * 128u;
            if (sg_base < p.K) {
                if (p.use_h32 != 0u) {
                    #pragma clang loop unroll(full)
                    for (uint sb = 0u; sb < 4u; ++sb) {
                        uint col = sg_base + sb * 32u + uint(lane);
                        xrot_blk[uint(sg) * 4u + sb][lane] =
                            (col < p.K) ? ds41_fwht32_fp32(xs[col], lane) : 0.0f;
                    }
                } else {
                    uint col4 = sg_base + uint(lane) * 4u;
                    float4 sv = *(const device float4 *)(su + col4);
                    if (p.has_cs != 0u) sv *= *(const device float4 *)(cs_e + col4);
                    float4 vv = *(const device float4 *)(xs + col4) * sv;
                    float v0 = vv.x, v1 = vv.y, v2 = vv.z, v3 = vv.w;
                    if (p.has_outliers != 0u) {
                        uint b_id = sg_base >> 7u;
                        for (uint o = 0u; o < n_out; ++o) {
                            int c = tg_oc[o];
                            if (c >= 0 && (uint(c) >> 7u) == b_id) {
                                if (uint(c) == col4 + 0u) v0 = 0.0f;
                                if (uint(c) == col4 + 1u) v1 = 0.0f;
                                if (uint(c) == col4 + 2u) v2 = 0.0f;
                                if (uint(c) == col4 + 3u) v3 = 0.0f;
                            }
                        }
                    }
                    ds41_fwht128_fp32(v0, v1, v2, v3, lane);
                    uint xr = uint(sg) * 4u + (uint(lane) >> 3u);
                    uint xc = (uint(lane) & 7u) * 4u;
                    xrot_blk[xr][xc + 0u] = v0; xrot_blk[xr][xc + 1u] = v1;
                    xrot_blk[xr][xc + 2u] = v2; xrot_blk[xr][xc + 3u] = v3;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint first = block + uint(lane) * 16u;
            if (n0 < p.N && first < p.K) {
                const threadgroup float *xp = &xrot_blk[uint(lane) >> 1u][(uint(lane) & 1u) * 16u];
                float4 x0(xp[0], xp[1], xp[2], xp[3]), x1(xp[4], xp[5], xp[6], xp[7]);
                float4 x2(xp[8], xp[9], xp[10], xp[11]), x3(xp[12], xp[13], xp[14], xp[15]);
                acc.x += ds41_dot16_jang_reg(wd0, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbd, x0, x1, x2, x3);
                if (n0 + 1u < p.N) acc.y += ds41_dot16_jang_reg(wd1, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbd, x0, x1, x2, x3);
                if (n0 + 2u < p.N) acc.z += ds41_dot16_jang_reg(wd2, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbd, x0, x1, x2, x3);
                if (n0 + 3u < p.N) acc.w += ds41_dot16_jang_reg(wd3, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbd, x0, x1, x2, x3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (n0 < p.N) {
            #define DS_J_DN(R, AV, RI, TOT) do { \
                if (n0 + (R) < p.N) { \
                    float dsum = simd_sum((AV)); \
                    float ex = 0.0f; \
                    if (p.has_outliers != 0u && uint(lane) < p.outliers) { \
                        int c = (uint(lane) < 32u) ? tg_oc[lane] : ocol[ulong(expert) * p.outliers + lane]; \
                        if (c >= 0 && uint(c) < p.K) ex = xs[uint(c)] * float(wo_down[(RI) * ulong(p.outliers) + lane]); \
                    } \
                    ex = simd_sum(ex); \
                    if (lane == 0u) { \
                        float sc = f32_sc ? sc_f32[(RI)] : float(sc_f16[(RI)]); \
                        (TOT) = fma(rw, fma(dsum, sc, ex), (TOT)); \
                    } \
                } \
            } while (0)
            DS_J_DN(0u, acc.x, ri0, total.x);
            DS_J_DN(1u, acc.y, ri1, total.y);
            DS_J_DN(2u, acc.z, ri2, total.z);
            DS_J_DN(3u, acc.w, ri3, total.w);
            #undef DS_J_DN
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0u) {
        if (n0 + 0u < p.N) out[n0 + 0u] = total.x;
        if (n0 + 1u < p.N) out[n0 + 1u] = total.y;
        if (n0 + 2u < p.N) out[n0 + 2u] = total.z;
        if (n0 + 3u < p.N) out[n0 + 3u] = total.w;
    }
}

/* 1f. Launch 2 Fused M=2..8 JANGHT/jangtq2 Down + Weighted Combine (16 rows/TG, 0 atomics!)
 *     Grid: [ceil_div(H, 16), M, 1], Group: [128, 1, 1], TG = 2,240 B (GOLD!). */
kernel void be_ds41_jangtq2_moe_down_combine_m8(
    const device float *inter [[buffer(0)]],
    const device float *su [[buffer(1)]],
    const device float *cs [[buffer(2)]],
    const device int *ocol [[buffer(3)]],
    const device uint *w_down [[buffer(4)]],
    const device float *sc_f32 [[buffer(5)]],
    const device half *sc_f16 [[buffer(6)]],
    const device half *wo_down [[buffer(7)]],
    const device float *cb_down [[buffer(8)]],
    const device int *route_ids [[buffer(9)]],
    const device float *route_weights [[buffer(10)]],
    device float *out [[buffer(11)]],
    constant Ds41JangDecP &p [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n0 = tgid.x * 16u + uint(sg) * 4u;
    uint m = tgid.y;
    if (m >= p.M) return;
    alignas(16) threadgroup float xrot_blk[16][33]; /* 2,112 B (1-way 0 BC!) */
    threadgroup int tg_oc[32];                      /*   128 B -> 2,240 B (GOLD!) */

    const half2 inv_std_h = half2(half(p.inv_std0), half(p.inv_std1));
    const half2 neg_mu_isd_h = half2(half(-p.mean0 * p.inv_std0), half(-p.mean1 * p.inv_std1));
    const float4 cbd = (p.codec == 16u) ? *(const device float4 *)(cb_down) : float4(0.0f);
    const bool f32_sc = (p.codec >= 2u && p.codec <= 6u);
    uint tid = uint(sg) * 32u + uint(lane);
    uint n_out = min(p.outliers, 32u);

    float4 total(0.0f);
    for (uint slot = 0u; slot < p.topk; ++slot) {
        uint route = m * p.topk + slot;
        int e_id = route_ids[route];
        if (e_id < 0 || uint(e_id) >= p.experts) { total = float4(NAN); continue; }
        uint expert = uint(e_id);
        float rw = route_weights[route];
        if (p.has_outliers != 0u && tid < n_out) {
            tg_oc[tid] = ocol[ulong(expert) * p.outliers + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const device float *xs = inter + ulong(route) * p.K;
        const device float *cs_e = cs + ulong(expert) * p.K;
        const ulong exp_base = ulong(expert) * ulong(p.N);
        const ulong ri0 = exp_base + min(n0 + 0u, p.N - 1u);
        const ulong ri1 = exp_base + min(n0 + 1u, p.N - 1u);
        const ulong ri2 = exp_base + min(n0 + 2u, p.N - 1u);
        const ulong ri3 = exp_base + min(n0 + 3u, p.N - 1u);
        const device uint *wd0 = w_down + ri0 * ulong(p.words);
        const device uint *wd1 = w_down + ri1 * ulong(p.words);
        const device uint *wd2 = w_down + ri2 * ulong(p.words);
        const device uint *wd3 = w_down + ri3 * ulong(p.words);

        float4 acc(0.0f);
        for (uint block = 0u; block < p.K; block += 512u) {
            uint sg_base = block + uint(sg) * 128u;
            if (sg_base < p.K) {
                if (p.use_h32 != 0u) {
                    #pragma clang loop unroll(full)
                    for (uint sb = 0u; sb < 4u; ++sb) {
                        uint col = sg_base + sb * 32u + uint(lane);
                        xrot_blk[uint(sg) * 4u + sb][lane] =
                            (col < p.K) ? ds41_fwht32_fp32(xs[col], lane) : 0.0f;
                    }
                } else {
                    uint col4 = sg_base + uint(lane) * 4u;
                    float4 sv = *(const device float4 *)(su + col4);
                    if (p.has_cs != 0u) sv *= *(const device float4 *)(cs_e + col4);
                    float4 vv = *(const device float4 *)(xs + col4) * sv;
                    float v0 = vv.x, v1 = vv.y, v2 = vv.z, v3 = vv.w;
                    if (p.has_outliers != 0u) {
                        uint b_id = sg_base >> 7u;
                        for (uint o = 0u; o < n_out; ++o) {
                            int c = tg_oc[o];
                            if (c >= 0 && (uint(c) >> 7u) == b_id) {
                                if (uint(c) == col4 + 0u) v0 = 0.0f;
                                if (uint(c) == col4 + 1u) v1 = 0.0f;
                                if (uint(c) == col4 + 2u) v2 = 0.0f;
                                if (uint(c) == col4 + 3u) v3 = 0.0f;
                            }
                        }
                    }
                    ds41_fwht128_fp32(v0, v1, v2, v3, lane);
                    uint xr = uint(sg) * 4u + (uint(lane) >> 3u);
                    uint xc = (uint(lane) & 7u) * 4u;
                    xrot_blk[xr][xc + 0u] = v0; xrot_blk[xr][xc + 1u] = v1;
                    xrot_blk[xr][xc + 2u] = v2; xrot_blk[xr][xc + 3u] = v3;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint first = block + uint(lane) * 16u;
            if (n0 < p.N && first < p.K) {
                const threadgroup float *xp = &xrot_blk[uint(lane) >> 1u][(uint(lane) & 1u) * 16u];
                float4 x0(xp[0], xp[1], xp[2], xp[3]), x1(xp[4], xp[5], xp[6], xp[7]);
                float4 x2(xp[8], xp[9], xp[10], xp[11]), x3(xp[12], xp[13], xp[14], xp[15]);
                acc.x += ds41_dot16_jang_reg(wd0, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbd, x0, x1, x2, x3);
                if (n0 + 1u < p.N) acc.y += ds41_dot16_jang_reg(wd1, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbd, x0, x1, x2, x3);
                if (n0 + 2u < p.N) acc.z += ds41_dot16_jang_reg(wd2, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbd, x0, x1, x2, x3);
                if (n0 + 3u < p.N) acc.w += ds41_dot16_jang_reg(wd3, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbd, x0, x1, x2, x3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (n0 < p.N) {
            #define DS_J_DN8(R, AV, RI, TOT) do { \
                if (n0 + (R) < p.N) { \
                    float dsum = simd_sum((AV)); \
                    float ex = 0.0f; \
                    if (p.has_outliers != 0u && uint(lane) < p.outliers) { \
                        int c = (uint(lane) < 32u) ? tg_oc[lane] : ocol[ulong(expert) * p.outliers + lane]; \
                        if (c >= 0 && uint(c) < p.K) ex = xs[uint(c)] * float(wo_down[(RI) * ulong(p.outliers) + lane]); \
                    } \
                    ex = simd_sum(ex); \
                    if (lane == 0u) { \
                        float sc = f32_sc ? sc_f32[(RI)] : float(sc_f16[(RI)]); \
                        (TOT) = fma(rw, fma(dsum, sc, ex), (TOT)); \
                    } \
                } \
            } while (0)
            DS_J_DN8(0u, acc.x, ri0, total.x);
            DS_J_DN8(1u, acc.y, ri1, total.y);
            DS_J_DN8(2u, acc.z, ri2, total.z);
            DS_J_DN8(3u, acc.w, ri3, total.w);
            #undef DS_J_DN8
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0u) {
        ulong base = ulong(m) * p.N;
        if (n0 + 0u < p.N) out[base + n0 + 0u] = total.x;
        if (n0 + 1u < p.N) out[base + n0 + 1u] = total.y;
        if (n0 + 2u < p.N) out[base + n0 + 2u] = total.z;
        if (n0 + 3u < p.N) out[base + n0 + 3u] = total.w;
    }
}

/* ============================================================================
 * 2. NVFP4 (gs=16, E4M3+FP32) & MXFP4 (gs=32, UE8M0) 384E MoE Metal 3.2 Kernels
 * ============================================================================ */

struct Ds41Fp4MoeP {
    uint M; uint N; uint K; uint experts;
    uint routes; uint topk; uint is_nvfp4; float swiglu_limit;
};

/* 2a. Metal 3.2 GOLD `simdgroup_half8x8` NVFP4/MXFP4 Grouped MoE Prefill
 *     BM=32, BN=64, BK=32, 4 SGs -> Ws[64][34] (4,352 B) + Xs[32][40] (2,560 B) = 6,912 B (GOLD, 0 BC!) */
kernel void be_m3_ds41_fp4_moe_h8x8(
    const device bfloat *x [[buffer(0)]],
    const device uint *w_packed [[buffer(1)]],
    const device uint8_t *w_scales [[buffer(2)]],
    const device float *w_global_scale [[buffer(3)]],
    const device int *offsets [[buffer(4)]],
    device float *out [[buffer(5)]],
    constant Ds41Fp4MoeP &p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    constexpr int BM = 32;
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int W_PAD = 34;
    constexpr int X_PAD = 40;
    const uint y_col = tgid.x * uint(BN);
    if (y_col >= p.N) return;

    Ds41TileInfo ti = ds41_schedule_row_tile<BM>(offsets, int(p.experts), int(p.routes), int(tgid.y), uint(lane));
    if (!ti.ok) return;
    const int y_row = ti.row, expert = ti.expert;
    const short tgp_bm = ti.tgp_bm;

    alignas(16) threadgroup half Ws[BN][W_PAD]; /* 4,352 B (1-way 0 BC!) */
    alignas(16) threadgroup half Xs[BM][X_PAD]; /* 2,560 B (1-way 0 BC!) -> 6,912 B (GOLD!) */

    const uint tid = uint(sg) * 32u + uint(lane);
    const uint w_row_local = (uint(sg) >> 1u) * 32u + uint(lane); /* 32 distinct rows/SG -> 1-way! */
    const uint w_half = uint(sg) & 1u;                           /* 0..1 (16 cols each) */
    const uint x_row_local = tid >> 2u;                          /* 0..31 */
    const uint x_lane4 = tid & 3u;
    const uint w_words = p.K >> 3u;
    const uint s_cols = (p.is_nvfp4 != 0u) ? (p.K >> 4u) : (p.K >> 5u);
    const uint w_gn = y_col + w_row_local;
    const device uint *w_rp = w_packed + (ulong(expert) * p.N + min(w_gn, p.N - 1u)) * w_words;
    const device uint8_t *s_rp = w_scales + (ulong(expert) * p.N + min(w_gn, p.N - 1u)) * s_cols;
    const float g_sc = (p.is_nvfp4 != 0u) ? w_global_scale[expert] : 1.0f;

    const uint wm = uint(sg) >> 1u;
    const uint wn = uint(sg) & 1u;

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint steps = p.K >> 5u;
    for (uint st = 0u; st < steps; ++st) {
        uint k_base = st * uint(BK);
        half2 h0(0.0h), h1(0.0h), h2(0.0h), h3(0.0h);
        if (int(x_row_local) < int(tgp_bm)) {
            const device bfloat *xp = x + ulong(y_row + int(x_row_local)) * ulong(p.K) + k_base + x_lane4 * 2u;
            h0 = half2(ds41_clamp_half(float(xp[0])),  ds41_clamp_half(float(xp[1])));
            h1 = half2(ds41_clamp_half(float(xp[8])),  ds41_clamp_half(float(xp[9])));
            h2 = half2(ds41_clamp_half(float(xp[16])), ds41_clamp_half(float(xp[17])));
            h3 = half2(ds41_clamp_half(float(xp[24])), ds41_clamp_half(float(xp[25])));
        }
        *(threadgroup half2 *)(&Xs[x_row_local][0u  + x_lane4 * 2u]) = h0;
        *(threadgroup half2 *)(&Xs[x_row_local][8u  + x_lane4 * 2u]) = h1;
        *(threadgroup half2 *)(&Xs[x_row_local][16u + x_lane4 * 2u]) = h2;
        *(threadgroup half2 *)(&Xs[x_row_local][24u + x_lane4 * 2u]) = h3;

        threadgroup half2 *wp_h2 = reinterpret_cast<threadgroup half2 *>(&Ws[w_row_local][w_half * 16u]);
        if (w_gn < p.N) {
            uint2 q01 = *(const device uint2 *)(w_rp + st * 4u + w_half * 2u);
            uint q0 = q01.x, q1 = q01.y;
            float sc = (p.is_nvfp4 != 0u)
                ? ds41_fp8_e4m3(s_rp[st * 2u + w_half])
                : ds41_ue8m0(s_rp[st]);
            half4 hsc = half4(ds41_clamp_half(sc));
            half4 d0 = clamp(ds41_e2m1x4_to_half4(q0) * hsc, half4(-65504.0h), half4(65504.0h));
            half4 d1 = clamp(ds41_e2m1x4_to_half4(q0 >> 16u) * hsc, half4(-65504.0h), half4(65504.0h));
            half4 d2 = clamp(ds41_e2m1x4_to_half4(q1) * hsc, half4(-65504.0h), half4(65504.0h));
            half4 d3 = clamp(ds41_e2m1x4_to_half4(q1 >> 16u) * hsc, half4(-65504.0h), half4(65504.0h));
            wp_h2[0] = d0.xy; wp_h2[1] = d0.zw;
            wp_h2[2] = d1.xy; wp_h2[3] = d1.zw;
            wp_h2[4] = d2.xy; wp_h2[5] = d2.zw;
            wp_h2[6] = d3.xy; wp_h2[7] = d3.zw;
        } else {
            #pragma clang loop unroll(full)
            for (uint z = 0u; z < 8u; ++z) wp_h2[z] = half2(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, &Xs[wm * 16u + 0u][ks], X_PAD);
            simdgroup_load(a1, &Xs[wm * 16u + 8u][ks], X_PAD);
            simdgroup_load(b0, &Ws[wn * 32u + 0u][ks], W_PAD, ulong2(0, 0), true);
            simdgroup_load(b1, &Ws[wn * 32u + 8u][ks], W_PAD, ulong2(0, 0), true);
            simdgroup_load(b2, &Ws[wn * 32u + 16u][ks], W_PAD, ulong2(0, 0), true);
            simdgroup_load(b3, &Ws[wn * 32u + 24u][ks], W_PAD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc02, a0, b2, acc02);
            simdgroup_multiply_accumulate(acc03, a0, b3, acc03);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            simdgroup_multiply_accumulate(acc12, a1, b2, acc12);
            simdgroup_multiply_accumulate(acc13, a1, b3, acc13);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *stage = reinterpret_cast<threadgroup float *>(&Ws[0][0]);
    threadgroup float *sg_st = stage + uint(sg) * 256u;
    #pragma clang loop unroll(full)
    for (uint nh = 0u; nh < 2u; ++nh) {
        if (nh == 0u) {
            simdgroup_store(acc00, sg_st + 0u * 16u + 0u, 16u);
            simdgroup_store(acc01, sg_st + 0u * 16u + 8u, 16u);
            simdgroup_store(acc10, sg_st + 8u * 16u + 0u, 16u);
            simdgroup_store(acc11, sg_st + 8u * 16u + 8u, 16u);
        } else {
            simdgroup_store(acc02, sg_st + 0u * 16u + 0u, 16u);
            simdgroup_store(acc03, sg_st + 0u * 16u + 8u, 16u);
            simdgroup_store(acc12, sg_st + 8u * 16u + 0u, 16u);
            simdgroup_store(acc13, sg_st + 8u * 16u + 8u, 16u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = uint(lane); idx < 256u; idx += 32u) {
            uint lr = idx >> 4u, lc = idx & 15u;
            uint r_abs = uint(y_row) + wm * 16u + lr;
            uint c_abs = y_col + wn * 32u + nh * 16u + lc;
            if (int(wm * 16u + lr) < int(tgp_bm) && c_abs < p.N) {
                out[ulong(r_abs) * ulong(p.N) + c_abs] = sg_st[idx] * g_sc;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* Helper: 32-nibble FP4 dot against 8x float4 registers (0 TG SRAM, 0 barriers, 0 BC!) */
inline float ds41_fp4_dot32_reg(
    uint4 q, uint8_t s0_b, uint8_t s1_b, bool is_nvfp4,
    float4 x0, float4 x1, float4 x2, float4 x3,
    float4 x4, float4 x5, float4 x6, float4 x7)
{
    float sc0 = is_nvfp4 ? ds41_fp8_e4m3(s0_b) : ds41_ue8m0(s0_b);
    float sc1 = is_nvfp4 ? ds41_fp8_e4m3(s1_b) : sc0;
    float d0 = 0.0f, d1 = 0.0f;
    #define DS_FP4_R(WORD, XA, XB, ACC) do { \
        float4 wlo = float4(ds41_e2m1x4_to_half4((WORD))); \
        float4 whi = float4(ds41_e2m1x4_to_half4((WORD) >> 16u)); \
        (ACC) = fma((XA).x, wlo.x, fma((XA).y, wlo.y, fma((XA).z, wlo.z, fma((XA).w, wlo.w, (ACC))))); \
        (ACC) = fma((XB).x, whi.x, fma((XB).y, whi.y, fma((XB).z, whi.z, fma((XB).w, whi.w, (ACC))))); \
    } while (0)
    DS_FP4_R(q.x, x0, x1, d0);
    DS_FP4_R(q.y, x2, x3, d0);
    DS_FP4_R(q.z, x4, x5, d1);
    DS_FP4_R(q.w, x6, x7, d1);
    #undef DS_FP4_R
    return fma(d0, sc0, d1 * sc1);
}

/* 2b. Fused M=1 NVFP4/MXFP4 Gate+Up+ClampedSwiGLU(10.0) Decode Megakernel (0 B TG, 0 barriers, >=85% HBM BW!)
 *     2 rows/SG (8 rows/TG): x (<=20 KiB, L1-resident!) loaded once into float4 regs & reused across 4 dots!
 *     Grid: [ceil_div(N, 8), topk, 1], Group: [128, 1, 1], TG = 0 B (GOLD!). */
kernel void be_ds41_fp4_moe_pair_swiglu_m1(
    const device float *x [[buffer(0)]],
    const device uint *w_gate [[buffer(1)]],
    const device uint8_t *s_gate [[buffer(2)]],
    const device float *gs_gate [[buffer(3)]],
    const device uint *w_up [[buffer(4)]],
    const device uint8_t *s_up [[buffer(5)]],
    const device float *gs_up [[buffer(6)]],
    const device int *route_ids [[buffer(7)]],
    device float *inter_out [[buffer(8)]],
    constant Ds41Fp4MoeP &p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n0 = tgid.x * 8u + uint(sg) * 2u;
    uint slot = tgid.y;
    if (slot >= p.topk || n0 >= p.N) return;
    int e_id = route_ids[slot];
    if (e_id < 0 || uint(e_id) >= p.experts) {
        if (lane == 0u) {
            inter_out[ulong(slot) * p.N + n0] = NAN;
            if (n0 + 1u < p.N) inter_out[ulong(slot) * p.N + n0 + 1u] = NAN;
        }
        return;
    }
    uint expert = uint(e_id);
    const bool has_r1 = (n0 + 1u < p.N);
    const bool is_nv = (p.is_nvfp4 != 0u);
    const uint n32 = p.K >> 5u;
    const uint s_cols = is_nv ? (p.K >> 4u) : n32;
    const ulong ri0 = ulong(expert) * ulong(p.N) + n0;
    const ulong ri1 = ulong(expert) * ulong(p.N) + min(n0 + 1u, p.N - 1u);
    const device uint4 *wg0 = (const device uint4 *)(w_gate + ri0 * (p.K >> 3u));
    const device uint4 *wg1 = (const device uint4 *)(w_gate + ri1 * (p.K >> 3u));
    const device uint4 *wu0 = (const device uint4 *)(w_up + ri0 * (p.K >> 3u));
    const device uint4 *wu1 = (const device uint4 *)(w_up + ri1 * (p.K >> 3u));
    const device uint8_t *sg0 = s_gate + ri0 * s_cols, *sg1 = s_gate + ri1 * s_cols;
    const device uint8_t *su0 = s_up + ri0 * s_cols,   *su1 = s_up + ri1 * s_cols;
    const device float4 *x4 = (const device float4 *)x;

    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    for (uint blk32 = uint(lane); blk32 < n32; blk32 += 32u) {
        const device float4 *xp = x4 + blk32 * 8u;
        float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float4 x4v = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
        uint s_i0 = is_nv ? (blk32 * 2u) : blk32;
        uint s_i1 = is_nv ? (blk32 * 2u + 1u) : blk32;
        ag0 += ds41_fp4_dot32_reg(wg0[blk32], sg0[s_i0], sg0[s_i1], is_nv, x0, x1, x2, x3, x4v, x5, x6, x7);
        au0 += ds41_fp4_dot32_reg(wu0[blk32], su0[s_i0], su0[s_i1], is_nv, x0, x1, x2, x3, x4v, x5, x6, x7);
        if (has_r1) {
            ag1 += ds41_fp4_dot32_reg(wg1[blk32], sg1[s_i0], sg1[s_i1], is_nv, x0, x1, x2, x3, x4v, x5, x6, x7);
            au1 += ds41_fp4_dot32_reg(wu1[blk32], su1[s_i0], su1[s_i1], is_nv, x0, x1, x2, x3, x4v, x5, x6, x7);
        }
    }

    float gsc = is_nv ? gs_gate[expert] : 1.0f;
    float usc = is_nv ? gs_up[expert] : 1.0f;
    float dg0 = simd_sum(ag0) * gsc, du0 = simd_sum(au0) * usc;
    float dg1 = simd_sum(ag1) * gsc, du1 = simd_sum(au1) * usc;
    if (lane == 0u) {
        inter_out[ulong(slot) * p.N + n0] = ds41_clamped_swiglu(dg0, du0, p.swiglu_limit);
        if (has_r1) inter_out[ulong(slot) * p.N + n0 + 1u] = ds41_clamped_swiglu(dg1, du1, p.swiglu_limit);
    }
}

/* 2c. Fused M=2..8 NVFP4/MXFP4 Gate+Up+ClampedSwiGLU(10.0) Decode/Verify (0 B TG, 0 barriers!)
 *     Grid: [ceil_div(N, 8), topk, M], Group: [128, 1, 1], TG = 0 B (GOLD!). */
kernel void be_ds41_fp4_moe_pair_swiglu_m8(
    const device float *x [[buffer(0)]],
    const device uint *w_gate [[buffer(1)]],
    const device uint8_t *s_gate [[buffer(2)]],
    const device float *gs_gate [[buffer(3)]],
    const device uint *w_up [[buffer(4)]],
    const device uint8_t *s_up [[buffer(5)]],
    const device float *gs_up [[buffer(6)]],
    const device int *route_ids [[buffer(7)]],
    device float *inter_out [[buffer(8)]],
    constant Ds41Fp4MoeP &p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n0 = tgid.x * 8u + uint(sg) * 2u;
    uint slot = tgid.y;
    uint m = tgid.z;
    if (slot >= p.topk || m >= p.M || n0 >= p.N) return;
    uint route = m * p.topk + slot;
    int e_id = route_ids[route];
    if (e_id < 0 || uint(e_id) >= p.experts) {
        if (lane == 0u) {
            inter_out[ulong(route) * p.N + n0] = NAN;
            if (n0 + 1u < p.N) inter_out[ulong(route) * p.N + n0 + 1u] = NAN;
        }
        return;
    }
    uint expert = uint(e_id);
    const bool has_r1 = (n0 + 1u < p.N);
    const bool is_nv = (p.is_nvfp4 != 0u);
    const uint n32 = p.K >> 5u;
    const uint s_cols = is_nv ? (p.K >> 4u) : n32;
    const ulong ri0 = ulong(expert) * ulong(p.N) + n0;
    const ulong ri1 = ulong(expert) * ulong(p.N) + min(n0 + 1u, p.N - 1u);
    const device uint4 *wg0 = (const device uint4 *)(w_gate + ri0 * (p.K >> 3u));
    const device uint4 *wg1 = (const device uint4 *)(w_gate + ri1 * (p.K >> 3u));
    const device uint4 *wu0 = (const device uint4 *)(w_up + ri0 * (p.K >> 3u));
    const device uint4 *wu1 = (const device uint4 *)(w_up + ri1 * (p.K >> 3u));
    const device uint8_t *sg0 = s_gate + ri0 * s_cols, *sg1 = s_gate + ri1 * s_cols;
    const device uint8_t *su0 = s_up + ri0 * s_cols,   *su1 = s_up + ri1 * s_cols;
    const device float4 *x4 = (const device float4 *)(x + ulong(m) * p.K);

    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    for (uint blk32 = uint(lane); blk32 < n32; blk32 += 32u) {
        const device float4 *xp = x4 + blk32 * 8u;
        float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float4 x4v = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
        uint s_i0 = is_nv ? (blk32 * 2u) : blk32;
        uint s_i1 = is_nv ? (blk32 * 2u + 1u) : blk32;
        ag0 += ds41_fp4_dot32_reg(wg0[blk32], sg0[s_i0], sg0[s_i1], is_nv, x0, x1, x2, x3, x4v, x5, x6, x7);
        au0 += ds41_fp4_dot32_reg(wu0[blk32], su0[s_i0], su0[s_i1], is_nv, x0, x1, x2, x3, x4v, x5, x6, x7);
        if (has_r1) {
            ag1 += ds41_fp4_dot32_reg(wg1[blk32], sg1[s_i0], sg1[s_i1], is_nv, x0, x1, x2, x3, x4v, x5, x6, x7);
            au1 += ds41_fp4_dot32_reg(wu1[blk32], su1[s_i0], su1[s_i1], is_nv, x0, x1, x2, x3, x4v, x5, x6, x7);
        }
    }

    float gsc = is_nv ? gs_gate[expert] : 1.0f;
    float usc = is_nv ? gs_up[expert] : 1.0f;
    float dg0 = simd_sum(ag0) * gsc, du0 = simd_sum(au0) * usc;
    float dg1 = simd_sum(ag1) * gsc, du1 = simd_sum(au1) * usc;
    if (lane == 0u) {
        inter_out[ulong(route) * p.N + n0] = ds41_clamped_swiglu(dg0, du0, p.swiglu_limit);
        if (has_r1) inter_out[ulong(route) * p.N + n0 + 1u] = ds41_clamped_swiglu(dg1, du1, p.swiglu_limit);
    }
}

/* 2d. Fused M=1 NVFP4/MXFP4 Down + Router-Weighted Combine (0 B TG, 0 barriers, 0 atomics!)
 *     2 rows/SG (8 rows/TG): Grid: [ceil_div(H, 8), 1, 1], Group: [128, 1, 1], TG = 0 B (GOLD!). */
kernel void be_ds41_fp4_moe_down_combine_m1(
    const device float *inter [[buffer(0)]],
    const device uint *w_down [[buffer(1)]],
    const device uint8_t *s_down [[buffer(2)]],
    const device float *gs_down [[buffer(3)]],
    const device int *route_ids [[buffer(4)]],
    const device float *route_weights [[buffer(5)]],
    device float *out [[buffer(6)]],
    constant Ds41Fp4MoeP &p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n0 = tgid * 8u + uint(sg) * 2u;
    if (n0 >= p.N) return;
    const bool has_r1 = (n0 + 1u < p.N);
    const bool is_nv = (p.is_nvfp4 != 0u);
    const uint n32 = p.K >> 5u;
    const uint s_cols = is_nv ? (p.K >> 4u) : n32;

    float total0 = 0.0f, total1 = 0.0f;
    for (uint slot = 0u; slot < p.topk; ++slot) {
        int e_id = route_ids[slot];
        if (e_id < 0 || uint(e_id) >= p.experts) { total0 = NAN; total1 = NAN; continue; }
        uint expert = uint(e_id);
        float rw = route_weights[slot];
        const device float4 *x4 = (const device float4 *)(inter + ulong(slot) * p.K);
        const ulong ri0 = ulong(expert) * ulong(p.N) + n0;
        const ulong ri1 = ulong(expert) * ulong(p.N) + min(n0 + 1u, p.N - 1u);
        const device uint4 *wd0 = (const device uint4 *)(w_down + ri0 * (p.K >> 3u));
        const device uint4 *wd1 = (const device uint4 *)(w_down + ri1 * (p.K >> 3u));
        const device uint8_t *sd0 = s_down + ri0 * s_cols, *sd1 = s_down + ri1 * s_cols;

        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint blk32 = uint(lane); blk32 < n32; blk32 += 32u) {
            const device float4 *xp = x4 + blk32 * 8u;
            float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            float4 x4v = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            uint s_i0 = is_nv ? (blk32 * 2u) : blk32;
            uint s_i1 = is_nv ? (blk32 * 2u + 1u) : blk32;
            acc0 += ds41_fp4_dot32_reg(wd0[blk32], sd0[s_i0], sd0[s_i1], is_nv, x0, x1, x2, x3, x4v, x5, x6, x7);
            if (has_r1) acc1 += ds41_fp4_dot32_reg(wd1[blk32], sd1[s_i0], sd1[s_i1], is_nv, x0, x1, x2, x3, x4v, x5, x6, x7);
        }
        float dsc = is_nv ? gs_down[expert] : 1.0f;
        float d0 = simd_sum(acc0) * dsc;
        float d1 = simd_sum(acc1) * dsc;
        if (lane == 0u) {
            total0 = fma(rw, d0, total0);
            total1 = fma(rw, d1, total1);
        }
    }
    if (lane == 0u) {
        out[n0] = total0;
        if (has_r1) out[n0 + 1u] = total1;
    }
}

/* 2e. Fused M=2..8 NVFP4/MXFP4 Down + Weighted Combine (0 B TG, 0 barriers, 0 atomics!)
 *     Grid: [ceil_div(H, 8), M, 1], Group: [128, 1, 1], TG = 0 B (GOLD!). */
kernel void be_ds41_fp4_moe_down_combine_m8(
    const device float *inter [[buffer(0)]],
    const device uint *w_down [[buffer(1)]],
    const device uint8_t *s_down [[buffer(2)]],
    const device float *gs_down [[buffer(3)]],
    const device int *route_ids [[buffer(4)]],
    const device float *route_weights [[buffer(5)]],
    device float *out [[buffer(6)]],
    constant Ds41Fp4MoeP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n0 = tgid.x * 8u + uint(sg) * 2u;
    uint m = tgid.y;
    if (m >= p.M || n0 >= p.N) return;
    const bool has_r1 = (n0 + 1u < p.N);
    const bool is_nv = (p.is_nvfp4 != 0u);
    const uint n32 = p.K >> 5u;
    const uint s_cols = is_nv ? (p.K >> 4u) : n32;

    float total0 = 0.0f, total1 = 0.0f;
    for (uint slot = 0u; slot < p.topk; ++slot) {
        uint route = m * p.topk + slot;
        int e_id = route_ids[route];
        if (e_id < 0 || uint(e_id) >= p.experts) { total0 = NAN; total1 = NAN; continue; }
        uint expert = uint(e_id);
        float rw = route_weights[route];
        const device float4 *x4 = (const device float4 *)(inter + ulong(route) * p.K);
        const ulong ri0 = ulong(expert) * ulong(p.N) + n0;
        const ulong ri1 = ulong(expert) * ulong(p.N) + min(n0 + 1u, p.N - 1u);
        const device uint4 *wd0 = (const device uint4 *)(w_down + ri0 * (p.K >> 3u));
        const device uint4 *wd1 = (const device uint4 *)(w_down + ri1 * (p.K >> 3u));
        const device uint8_t *sd0 = s_down + ri0 * s_cols, *sd1 = s_down + ri1 * s_cols;

        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint blk32 = uint(lane); blk32 < n32; blk32 += 32u) {
            const device float4 *xp = x4 + blk32 * 8u;
            float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            float4 x4v = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            uint s_i0 = is_nv ? (blk32 * 2u) : blk32;
            uint s_i1 = is_nv ? (blk32 * 2u + 1u) : blk32;
            acc0 += ds41_fp4_dot32_reg(wd0[blk32], sd0[s_i0], sd0[s_i1], is_nv, x0, x1, x2, x3, x4v, x5, x6, x7);
            if (has_r1) acc1 += ds41_fp4_dot32_reg(wd1[blk32], sd1[s_i0], sd1[s_i1], is_nv, x0, x1, x2, x3, x4v, x5, x6, x7);
        }
        float dsc = is_nv ? gs_down[expert] : 1.0f;
        float d0 = simd_sum(acc0) * dsc;
        float d1 = simd_sum(acc1) * dsc;
        if (lane == 0u) {
            total0 = fma(rw, d0, total0);
            total1 = fma(rw, d1, total1);
        }
    }
    if (lane == 0u) {
        ulong base = ulong(m) * p.N;
        out[base + n0] = total0;
        if (has_r1) out[base + n0 + 1u] = total1;
    }
}

/* ============================================================================
 * 3. DS4.1 Architecture Megakernels (Router, 2-Launch Sinkhorn-20 mHC,
 *    Ratio-2 KV Compress, DSA Sparse Indexer/TopK, d512 Attention, Engram, DSpark)
 * ============================================================================ */

/* 3a. Exact SqrtSoftplus + noaux_tc Top-6 Router in 1 Threadgroup (TG = 4,360 B, GOLD!) */
struct Ds41RouterP {
    uint rows; uint experts; uint topk; uint norm_topk; float scale;
};

kernel void be_ds41_router_sqrtsoftplus_noaux_tc(
    const device float *logits [[buffer(0)]],
    const device float *bias [[buffer(1)]],
    device int *ids [[buffer(2)]],
    device float *weights [[buffer(3)]],
    constant Ds41RouterP &p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.rows) return;
    threadgroup float values[16][33]; /* 2,112 B (1-way 0 BC!) */
    threadgroup float scores[16][33]; /* 2,112 B (1-way 0 BC!) */
    threadgroup float maxima[8];
    threadgroup uint indices[8];
    threadgroup float selected[16];
    threadgroup int chosen[16];
    threadgroup uint choice_tg;
    threadgroup atomic_uint bad_tg;

    if (tid == 0u) atomic_store_explicit(&bad_tg, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = uint(tid); e < p.experts; e += 256u) {
        float x = logits[ulong(row) * p.experts + e];
        float b = bias[e];
        if (!isfinite(x) || !isfinite(b)) {
            atomic_store_explicit(&bad_tg, 1u, memory_order_relaxed);
        }
        float v = ds41_sqrtsoftplus(x);
        values[e >> 5u][e & 31u] = v;
        scores[e >> 5u][e & 31u] = v + b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0u; k < p.topk; ++k) {
        float best = -INFINITY;
        uint which = 0xffffffffu;
        for (uint e = uint(tid); e < p.experts; e += 256u) {
            float s = scores[e >> 5u][e & 31u];
            if (s > best || (s == best && e < which)) {
                best = s;
                which = e;
            }
        }
        float m = simd_max(best);
        uint id = simd_min((best == m) ? which : 0xffffffffu);
        if (lane == 0u) {
            maxima[sg] = m;
            indices[sg] = id;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float b = (lane < 8u) ? maxima[lane] : -INFINITY;
            uint i = (lane < 8u) ? indices[lane] : 0xffffffffu;
            float gm = simd_max(b);
            uint gid = simd_min((b == gm) ? i : 0xffffffffu);
            if (lane == 0u) {
                choice_tg = gid;
                chosen[k] = (gid < p.experts) ? int(gid) : -1;
                selected[k] = (gid < p.experts) ? values[gid >> 5u][gid & 31u] : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u && choice_tg < p.experts) scores[choice_tg >> 5u][choice_tg & 31u] = -INFINITY;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float den = 0.0f;
        for (uint k = 0u; k < p.topk; ++k) den += selected[k];
        bool ok = (atomic_load_explicit(&bad_tg, memory_order_relaxed) == 0u);
        float dscale = (p.norm_topk != 0u && p.topk > 1u) ? (den + 1e-20f) : 1.0f;
        for (uint k = 0u; k < p.topk; ++k) {
            ids[ulong(row) * p.topk + k] = ok ? chosen[k] : -1;
            weights[ulong(row) * p.topk + k] = ok ? ((selected[k] / dscale) * p.scale) : NAN;
        }
    }
}

/* 3b. 2-Launch Ping-Pong Sinkhorn-20 4-Stream mHC (0-ULP M=1 == M=2..16, GOLD!) */
struct Ds41HcMixP { uint rows; uint dim; uint expand; uint groups; };
struct Ds41HcSinkP { uint rows; uint dim; uint groups; uint iters; float norm_eps; float hc_eps; };

/* Launch 1: Optional 4-stream expand + collapse + fn/RMS partial reductions (TG = 1,888 B, GOLD!) */
kernel void be_ds41_hc_up_mix(
    const device bfloat *x [[buffer(0)]],
    const device bfloat *branch [[buffer(1)]],
    const device float *post [[buffer(2)]],
    const device float *comb [[buffer(3)]],
    device bfloat *xout [[buffer(4)]],
    const device float *pre_in [[buffer(5)]],
    const device float *fn [[buffer(6)]],
    device bfloat *collapsed [[buffer(7)]],
    device float *partial [[buffer(8)]],
    constant Ds41HcMixP &p [[buffer(9)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    #pragma clang fp contract(off)
    constexpr int HC = 4;
    constexpr int MIX = 24;
    constexpr int NV = 26;
    threadgroup float xs[HC * 64];     /* 1,024 B */
    threadgroup float red[8][27];      /*   864 B (padded 27 -> 0 BC!) => 1,888 B (GOLD!) */

    uint g = gid.x, row = gid.y;
    if (row >= p.rows || g >= p.groups) return;
    uint h = uint(tid) >> 6u;
    uint jj = uint(tid) & 63u;
    uint j = g * 64u + jj;
    uint d = p.dim;
    ulong at = (ulong(row) * HC + h) * d + j;

    float v = 0.0f;
    if (p.expand != 0u) {
        float a = 0.0f;
        #pragma clang loop unroll(full)
        for (int r = 0; r < HC; ++r) {
            a = fma(comb[(ulong(row) * HC + uint(r)) * HC + h],
                    float(x[(ulong(row) * HC + uint(r)) * d + j]), a);
        }
        a += post[ulong(row) * HC + h] * float(branch[ulong(row) * d + j]);
        bfloat o = bfloat(a);
        xout[at] = o;
        v = float(o);
    } else {
        v = float(x[at]);
    }
    xs[h * 64u + jj] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float c2 = 0.0f;
    if (tid < 64u) {
        float c = 0.0f;
        #pragma clang loop unroll(full)
        for (int r = 0; r < HC; ++r) {
            c += xs[uint(r) * 64u + jj] * pre_in[ulong(row) * HC + uint(r)];
        }
        bfloat cb = bfloat(c);
        collapsed[ulong(row) * d + j] = cb;
        float cf = float(cb);
        c2 = cf * cf;
    }

    const device float *f = fn + ulong(h) * d + j;
    ulong width = ulong(HC) * d;
    for (int m = 0; m < MIX; m += 4) {
        float s0 = simd_sum(v * f[ulong(m + 0) * width]);
        float s1 = simd_sum(v * f[ulong(m + 1) * width]);
        float s2 = simd_sum(v * f[ulong(m + 2) * width]);
        float s3 = simd_sum(v * f[ulong(m + 3) * width]);
        if (lane == 0u) {
            red[sg][m + 0] = s0; red[sg][m + 1] = s1;
            red[sg][m + 2] = s2; red[sg][m + 3] = s3;
        }
    }
    {
        float s_sq = simd_sum(v * v);
        float s_c2 = simd_sum(c2);
        if (lane == 0u) {
            red[sg][MIX] = s_sq;
            red[sg][MIX + 1] = s_c2;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < uint(NV)) {
        float s = 0.0f;
        #pragma clang loop unroll(full)
        for (int k = 0; k < 8; ++k) s += red[k][tid];
        partial[(ulong(row) * p.groups + g) * NV + uint(tid)] = s;
    }
}

/* Launch 2: Exact partial sum + 20-iter Sinkhorn-Knopp (hc_eps=1e-6) + RMSNorm (eps=1e-20)
 *           TG = 108 B (GOLD!), 0-ULP M=1 == M=2..16! */
kernel void be_ds41_hc_down_sinkhorn(
    const device float *partial [[buffer(0)]],
    const device float *scale [[buffer(1)]],
    const device float *base [[buffer(2)]],
    device float *mixes [[buffer(3)]],
    device float *pre [[buffer(4)]],
    device float *post [[buffer(5)]],
    device float *comb [[buffer(6)]],
    const device bfloat *collapsed [[buffer(7)]],
    const device bfloat *rms_weight [[buffer(8)]],
    device bfloat *normed_out [[buffer(9)]],
    constant Ds41HcSinkP &p [[buffer(10)]],
    uint row [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort nt [[threads_per_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort nsg [[simdgroups_per_threadgroup]])
{
    #pragma clang fp contract(off)
    if (row >= p.rows) return;
    constexpr uint HC = 4u, MIX = 24u, NV = 26u;
    threadgroup float tot[NV + 1u]; /* 108 B (GOLD!) */

    for (uint m = uint(sg); m < NV; m += uint(nsg)) {
        float s = 0.0f;
        for (uint g = uint(lane); g < p.groups; g += 32u) {
            s += partial[(ulong(row) * p.groups + g) * NV + m];
        }
        s = simd_sum(s);
        if (lane == 0u) tot[m] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32u) {
        uint width = HC * p.dim;
        float rs = metal::precise::rsqrt(tot[MIX] * (1.0f / float(width)) + p.norm_eps);
        float eps = p.hc_eps;
        if (tid < MIX) mixes[ulong(row) * MIX + uint(tid)] = tot[tid] * rs;
        if (tid < HC) {
            float mv = tot[tid] * rs;
            pre[ulong(row) * HC + uint(tid)] =
                1.0f / (1.0f + metal::precise::exp(-(mv * scale[0] + base[tid]))) + eps;
        } else if (tid < 2u * HC) {
            uint k = uint(tid) - HC;
            float mv = tot[HC + k] * rs;
            post[ulong(row) * HC + k] =
                2.0f / (1.0f + metal::precise::exp(-(mv * scale[1] + base[HC + k])));
        }
        uint q = uint(tid) & 15u;
        float mv = tot[2u * HC + q] * rs;
        float c = mv * scale[2] + base[2u * HC + q];
        float mx = c;
        mx = max(mx, simd_shuffle_xor(mx, ushort(1)));
        mx = max(mx, simd_shuffle_xor(mx, ushort(2)));
        float e = metal::precise::exp(c - mx);
        float den = e;
        den += simd_shuffle_xor(den, ushort(1));
        den += simd_shuffle_xor(den, ushort(2));
        c = e / den + eps;
        for (uint it = 0u; it < p.iters; ++it) {
            if (it > 0u) {
                float sr = c;
                sr += simd_shuffle_xor(sr, ushort(1));
                sr += simd_shuffle_xor(sr, ushort(2));
                c /= (sr + eps);
            }
            float sc = c;
            sc += simd_shuffle_xor(sc, ushort(4));
            sc += simd_shuffle_xor(sc, ushort(8));
            c /= (sc + eps);
        }
        if (tid < 16u) comb[ulong(row) * 16u + uint(tid)] = c;
        if (tid == 0u) tot[NV] = metal::precise::rsqrt(tot[MIX + 1u] / float(p.dim) + p.norm_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv = tot[NV];
    for (uint j = uint(tid); j < p.dim; j += uint(nt)) {
        bfloat n = bfloat(float(collapsed[ulong(row) * p.dim + j]) * inv);
        normed_out[ulong(row) * p.dim + j] = bfloat(float(rms_weight[j]) * float(n));
    }
}

/* 3d. DSA Top-512 Bitonic Tile Sort + Merge (GOLD!) */
struct Ds41SelectP {
    uint rows; uint keys; uint topk; uint start;
    uint ratio; uint block; uint mask_blocks; uint candidates;
};

inline uint ds41_score_order(float x) {
    uint bits = as_type<uint>(x);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

inline bool ds41_before(int a, int b, const device float *scores) {
    if (a == -2 || b == -2) return (a == -2 && b != -2);
    if (a < 0 || b < 0) return (a >= 0 && b < 0);
    uint av = ds41_score_order(scores[a]);
    uint bv = ds41_score_order(scores[b]);
    return (av > bv) || (av == bv && a < b);
}

/* Top-512 (or Top-2048 candidate blocks) Bitonic Tile Sort: TG = 4,096 B (GOLD!) */
kernel void be_ds41_dsa_topk_512(
    const device float *scores [[buffer(0)]],
    const device int *mask [[buffer(1)]],
    device int *out [[buffer(2)]],
    constant Ds41SelectP &p [[buffer(3)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup int ids[1024]; /* 4,096 B (GOLD!) */
    const device float *s = scores + ulong(g.y) * p.keys;
    uint visible = (p.start + g.y + 1u) / max(p.ratio, 1u);
    if (p.candidates != 0u) visible = (visible + p.block - 1u) / p.block;

    for (uint j = tid; j < 1024u; j += 256u) {
        uint k = g.x * 1024u + j;
        int id = -1;
        if (k < p.keys) {
            float v = s[k];
            bool m_bad = (p.mask_blocks != 0u) && (mask[ulong(g.y) * p.mask_blocks + k / p.block] < 0);
            bool m_ok  = (p.mask_blocks == 0u) || (mask[ulong(g.y) * p.mask_blocks + k / p.block] > 0);
            if (isnan(v) || (p.candidates == 0u && !isfinite(v)) || m_bad) id = -2;
            else if (k < visible && m_ok) id = int(k);
        }
        ids[j] = id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint size = 2u; size <= 1024u; size <<= 1u) {
        for (uint stride = size >> 1u; stride > 0u; stride >>= 1u) {
            for (uint j = tid; j < 1024u; j += 256u) {
                uint k = j ^ stride;
                if (k > j) {
                    int a = ids[j], b = ids[k];
                    bool sw = ((j & size) != 0u) ? ds41_before(a, b, s) : ds41_before(b, a, s);
                    if (sw) { ids[j] = b; ids[k] = a; }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint width = min(p.topk, 1024u);
    uint tiles = (p.keys + 1023u) >> 10u;
    for (uint j = tid; j < width; j += 256u) {
        out[(ulong(g.y) * tiles + g.x) * width + j] = ids[j];
    }
}

struct Ds41MergeP { uint rows; uint keys; uint lists; uint width; uint keep; };

kernel void be_ds41_dsa_select_merge(
    const device float *scores [[buffer(0)]],
    const device int *input [[buffer(1)]],
    device int *out [[buffer(2)]],
    constant Ds41MergeP &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint lists = (p.lists + 1u) >> 1u;
    uint list = gid.x / p.keep;
    uint r = gid.x % p.keep;
    if (list >= lists || gid.y >= p.rows) return;
    const device int *a = input + (ulong(gid.y) * p.lists + list * 2u) * p.width;
    const device int *b = a + p.width;
    uint bn = (list * 2u + 1u < p.lists) ? p.width : 0u;
    const device float *s = scores + ulong(gid.y) * p.keys;

    uint lo = (r > bn) ? (r - bn) : 0u;
    uint hi = min(r, p.width);
    while (lo < hi) {
        uint m = (lo + hi) >> 1u;
        uint j = r - m;
        if (j > 0u && m < p.width && ds41_before(a[m], b[j - 1u], s)) lo = m + 1u;
        else hi = m;
    }
    uint ai = lo, bi = r - lo;
    int v = (ai < p.width) ? a[ai] : -1;
    if (bi < bn && (ai >= p.width || ds41_before(b[bi], v, s))) v = b[bi];
    out[(ulong(gid.y) * lists + list) * p.keep + r] = v;
}

/* 3e. Metal 3.2 GOLD DSA 32h x 128 Sparse Indexer (Full Dense OR Candidate-2048 Thinned!)
 *     Union: Qs[32*40] (2,560 B) + Ks[64*40] (5,120 B) = 7,680 B aliased with prod[32*32] (4,096 B)
 *     + slot_key[64] (256 B) + flags (8 B) = 7,944 B (<= 8,192 B = GOLD!) */
struct Ds41IndexP {
    uint rows; uint heads; uint dim; uint keys;
    float scale; uint use_cand; uint cand_blocks_per_row; uint block_size;
};

union alignas(16) Ds41IndexM3Union {
    struct {
        half Qs[32 * 40];  /* 2,560 B */
        half Ks[64 * 40];  /* 5,120 B -> 7,680 B */
    } qk;
    float prod[32 * 32];   /* 4,096 B (2 passes for 64 keys) */
};

kernel void be_m3_ds41_dsa_index_h8x8(
    const device bfloat *q [[buffer(0)]],
    const device bfloat *k_dense [[buffer(1)]],
    const device bfloat *weights [[buffer(2)]],
    const device int *cand_blocks [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant Ds41IndexP &p [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    const uint token = gid.y;
    const uint total_slots = (p.use_cand != 0u) ? (p.cand_blocks_per_row * p.block_size) : p.keys;
    const uint ck0 = gid.x * 64u;
    if (token >= p.rows || ck0 >= total_slots) return;

    threadgroup Ds41IndexM3Union sm;
    threadgroup int slot_key[64];
    threadgroup atomic_uint any_act;
    threadgroup atomic_uint row_bad;

    const uint tid = uint(sg) * 32u + uint(lane);
    if (tid == 0u) {
        atomic_store_explicit(&any_act, 0u, memory_order_relaxed);
        atomic_store_explicit(&row_bad, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        uint ck = ck0 + tid;
        int sk = -1;
        if (ck < total_slots) {
            if (p.use_cand != 0u) {
                uint cb = ck / p.block_size;
                uint off = ck - cb * p.block_size;
                int blk = cand_blocks[ulong(token) * p.cand_blocks_per_row + cb];
                if (blk == -2) { sk = -2; atomic_store_explicit(&row_bad, 1u, memory_order_relaxed); }
                else if (blk >= 0) {
                    ulong ki = ulong(uint(blk)) * p.block_size + off;
                    if (ki < p.keys) { sk = int(ki); atomic_store_explicit(&any_act, 1u, memory_order_relaxed); }
                }
            } else {
                sk = int(ck);
                atomic_store_explicit(&any_act, 1u, memory_order_relaxed);
            }
        }
        slot_key[tid] = sk;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (atomic_load_explicit(&row_bad, memory_order_relaxed) != 0u) {
        if (tid == 0u && p.keys > 0u) out[ulong(token) * p.keys] = NAN;
        return;
    }
    if (atomic_load_explicit(&any_act, memory_order_relaxed) == 0u) return;

    const uint sg_m = uint(sg) >> 1u; /* 0..1 (16 heads each) */
    const uint sg_n = uint(sg) & 1u;  /* 0..1 (32 keys each)  */
    const uint r32 = tid >> 2u;
    const uint c8 = (tid & 3u) * 8u;
    const int k_idx0 = slot_key[r32];
    const int k_idx1 = slot_key[r32 + 32u];
    const float bf_scale = ds41_round_bf16_rne(p.scale);
    const device bfloat *q_row = q + ulong(token) * p.heads * p.dim;
    const device bfloat *w_row = weights + ulong(token) * p.heads;

    float sum_k = 0.0f;
    for (uint base = 0u; base < p.heads; base += 32u) {
        uint h_lim = min(32u, p.heads - base);
        simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 c02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 c03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 c12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 c13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k = 0u; k < p.dim; k += 32u) {
            half4 q0(0.0h), q1(0.0h), k0a(0.0h), k0b(0.0h), k1a(0.0h), k1b(0.0h);
            if (r32 < h_lim) {
                const device bfloat *qp = q_row + ulong(base + r32) * p.dim + k + c8;
                q0 = half4(ds41_clamp_half(float(qp[0])), ds41_clamp_half(float(qp[1])), ds41_clamp_half(float(qp[2])), ds41_clamp_half(float(qp[3])));
                q1 = half4(ds41_clamp_half(float(qp[4])), ds41_clamp_half(float(qp[5])), ds41_clamp_half(float(qp[6])), ds41_clamp_half(float(qp[7])));
            }
            *(threadgroup half4 *)(sm.qk.Qs + r32 * 40u + c8 + 0u) = q0;
            *(threadgroup half4 *)(sm.qk.Qs + r32 * 40u + c8 + 4u) = q1;

            if (k_idx0 >= 0) {
                const device bfloat *kp = k_dense + ulong(k_idx0) * p.dim + k + c8;
                k0a = half4(ds41_clamp_half(float(kp[0])), ds41_clamp_half(float(kp[1])), ds41_clamp_half(float(kp[2])), ds41_clamp_half(float(kp[3])));
                k0b = half4(ds41_clamp_half(float(kp[4])), ds41_clamp_half(float(kp[5])), ds41_clamp_half(float(kp[6])), ds41_clamp_half(float(kp[7])));
            }
            *(threadgroup half4 *)(sm.qk.Ks + r32 * 40u + c8 + 0u) = k0a;
            *(threadgroup half4 *)(sm.qk.Ks + r32 * 40u + c8 + 4u) = k0b;

            if (k_idx1 >= 0) {
                const device bfloat *kp = k_dense + ulong(k_idx1) * p.dim + k + c8;
                k1a = half4(ds41_clamp_half(float(kp[0])), ds41_clamp_half(float(kp[1])), ds41_clamp_half(float(kp[2])), ds41_clamp_half(float(kp[3])));
                k1b = half4(ds41_clamp_half(float(kp[4])), ds41_clamp_half(float(kp[5])), ds41_clamp_half(float(kp[6])), ds41_clamp_half(float(kp[7])));
            }
            *(threadgroup half4 *)(sm.qk.Ks + (r32 + 32u) * 40u + c8 + 0u) = k1a;
            *(threadgroup half4 *)(sm.qk.Ks + (r32 + 32u) * 40u + c8 + 4u) = k1b;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
                simdgroup_load(a0, sm.qk.Qs + (sg_m * 16u + 0u) * 40u + ks, 40u);
                simdgroup_load(a1, sm.qk.Qs + (sg_m * 16u + 8u) * 40u + ks, 40u);
                simdgroup_load(b0, sm.qk.Ks + (sg_n * 32u + 0u) * 40u + ks, 40u, ulong2(0, 0), true);
                simdgroup_load(b1, sm.qk.Ks + (sg_n * 32u + 8u) * 40u + ks, 40u, ulong2(0, 0), true);
                simdgroup_load(b2, sm.qk.Ks + (sg_n * 32u + 16u) * 40u + ks, 40u, ulong2(0, 0), true);
                simdgroup_load(b3, sm.qk.Ks + (sg_n * 32u + 24u) * 40u + ks, 40u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c02, a0, b2, c02);
                simdgroup_multiply_accumulate(c03, a0, b3, c03);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
                simdgroup_multiply_accumulate(c12, a1, b2, c12);
                simdgroup_multiply_accumulate(c13, a1, b3, c13);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        /* 2 passes over prod[32 * 32] (keys 0..31 then keys 32..63) */
        for (uint kp = 0u; kp < 2u; ++kp) {
            if (sg_n == kp) {
                simdgroup_store(c00, sm.prod + (sg_m * 16u + 0u) * 32u + 0u, 32u);
                simdgroup_store(c01, sm.prod + (sg_m * 16u + 0u) * 32u + 8u, 32u);
                simdgroup_store(c02, sm.prod + (sg_m * 16u + 0u) * 32u + 16u, 32u);
                simdgroup_store(c03, sm.prod + (sg_m * 16u + 0u) * 32u + 24u, 32u);
                simdgroup_store(c10, sm.prod + (sg_m * 16u + 8u) * 32u + 0u, 32u);
                simdgroup_store(c11, sm.prod + (sg_m * 16u + 8u) * 32u + 8u, 32u);
                simdgroup_store(c12, sm.prod + (sg_m * 16u + 8u) * 32u + 16u, 32u);
                simdgroup_store(c13, sm.prod + (sg_m * 16u + 8u) * 32u + 24u, 32u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_m == 0u && sg_n == kp) {
                for (uint h = 0u; h < h_lim; ++h) {
                    float dot = float(bfloat(sm.prod[h * 32u + uint(lane)]));
                    float w = float(bfloat(float(w_row[base + h]) * bf_scale));
                    float v = (isfinite(dot) && isfinite(w)) ? float(bfloat(max(dot, 0.0f) * w)) : NAN;
                    sum_k += v;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (sg_m == 0u) {
        int key = slot_key[sg_n * 32u + uint(lane)];
        if (key >= 0) out[ulong(token) * p.keys + uint(key)] = float(bfloat(sum_k));
    }
}

/* 3f. Split-KV Decode Attention (Q=64, KV=1, D=512): 8 heads/TG sharing 4-key TG cache
 *     ks[4][514] (4,112 B, 1-way interleaved bfloat2 -> 0 BC!) + k_state[4] (4 B) = 4,116 B (GOLD!) */
struct Ds41SplitAttnP {
    uint rows; uint heads; uint dim; uint raw_rows;
    uint window; uint picks; uint pool_rows; float scale;
    uint slots; uint blocks; uint window_blocks; uint pool_stride;
    uint first; uint ratio; uint topk; uint pool_is_bf16;
};

struct Ds41Vec16 { float4 a, b, c, d; };

inline Ds41Vec16 ds41_v16_zero() {
    return Ds41Vec16{float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
}

inline float ds41_v16_dot(Ds41Vec16 q, Ds41Vec16 k) {
    #pragma clang fp contract(off)
    float s = 0.0f;
    s = fma(q.a.x, k.a.x, fma(q.a.y, k.a.y, fma(q.a.z, k.a.z, fma(q.a.w, k.a.w, s))));
    s = fma(q.b.x, k.b.x, fma(q.b.y, k.b.y, fma(q.b.z, k.b.z, fma(q.b.w, k.b.w, s))));
    s = fma(q.c.x, k.c.x, fma(q.c.y, k.c.y, fma(q.c.z, k.c.z, fma(q.c.w, k.c.w, s))));
    s = fma(q.d.x, k.d.x, fma(q.d.y, k.d.y, fma(q.d.z, k.d.z, fma(q.d.w, k.d.w, s))));
    return s;
}

inline void ds41_v16_scale(thread Ds41Vec16 &acc, float a) {
    acc.a *= a; acc.b *= a; acc.c *= a; acc.d *= a;
}

inline void ds41_v16_fma(thread Ds41Vec16 &acc, float w, Ds41Vec16 k) {
    #pragma clang fp contract(off)
    acc.a = fma(float4(w), k.a, acc.a);
    acc.b = fma(float4(w), k.b, acc.b);
    acc.c = fma(float4(w), k.c, acc.c);
    acc.d = fma(float4(w), k.d, acc.d);
}

/* 1-way bank-free interleaved bfloat2 load: lane l reads (s*64 + l*2, s*64 + l*2 + 1) for s=0..7 */
inline Ds41Vec16 ds41_load_tg_striped(const threadgroup bfloat *kp, uint lane2) {
    bfloat2 k0 = *(const threadgroup bfloat2 *)(kp + 0u   + lane2);
    bfloat2 k1 = *(const threadgroup bfloat2 *)(kp + 64u  + lane2);
    bfloat2 k2 = *(const threadgroup bfloat2 *)(kp + 128u + lane2);
    bfloat2 k3 = *(const threadgroup bfloat2 *)(kp + 192u + lane2);
    bfloat2 k4 = *(const threadgroup bfloat2 *)(kp + 256u + lane2);
    bfloat2 k5 = *(const threadgroup bfloat2 *)(kp + 320u + lane2);
    bfloat2 k6 = *(const threadgroup bfloat2 *)(kp + 384u + lane2);
    bfloat2 k7 = *(const threadgroup bfloat2 *)(kp + 448u + lane2);
    return Ds41Vec16{
        float4(float(k0.x), float(k0.y), float(k1.x), float(k1.y)),
        float4(float(k2.x), float(k2.y), float(k3.x), float(k3.y)),
        float4(float(k4.x), float(k4.y), float(k5.x), float(k5.y)),
        float4(float(k6.x), float(k6.y), float(k7.x), float(k7.y))
    };
}

inline Ds41Vec16 ds41_load_q_striped(const device bfloat *rq, uint lane2) {
    return Ds41Vec16{
        float4(float(rq[0u   + lane2]), float(rq[1u   + lane2]), float(rq[64u  + lane2]), float(rq[65u  + lane2])),
        float4(float(rq[128u + lane2]), float(rq[129u + lane2]), float(rq[192u + lane2]), float(rq[193u + lane2])),
        float4(float(rq[256u + lane2]), float(rq[257u + lane2]), float(rq[320u + lane2]), float(rq[321u + lane2])),
        float4(float(rq[384u + lane2]), float(rq[385u + lane2]), float(rq[448u + lane2]), float(rq[449u + lane2]))
    };
}

/* 0-BC striped-quarter bfloat4 load: lane l reads (q*128 + l*4 .. +3) for q=0..3 */
inline Ds41Vec16 ds41_load_tg_q4(const threadgroup bfloat *kp, uint lane4) {
    bfloat4 k0 = *(const threadgroup bfloat4 *)(kp + 0u   + lane4);
    bfloat4 k1 = *(const threadgroup bfloat4 *)(kp + 128u + lane4);
    bfloat4 k2 = *(const threadgroup bfloat4 *)(kp + 256u + lane4);
    bfloat4 k3 = *(const threadgroup bfloat4 *)(kp + 384u + lane4);
    return Ds41Vec16{ float4(k0), float4(k1), float4(k2), float4(k3) };
}

inline Ds41Vec16 ds41_load_q_q4(const device bfloat *rq, uint lane4) {
    bfloat4 q0 = *(const device bfloat4 *)(rq + 0u   + lane4);
    bfloat4 q1 = *(const device bfloat4 *)(rq + 128u + lane4);
    bfloat4 q2 = *(const device bfloat4 *)(rq + 256u + lane4);
    bfloat4 q3 = *(const device bfloat4 *)(rq + 384u + lane4);
    return Ds41Vec16{ float4(q0), float4(q1), float4(q2), float4(q3) };
}

/* 3f. Split-KV Decode/Verify Attention v2 (Q=64, KV=1, D=512): 8 heads/TG sharing 8-key TG cache
 *     ks[8][512] (8,192 B, coalesced ulong2 16B loads, 0-BC bfloat4 striped quarters) + k_state[8] (8 B) = 8,200 B (SILVER 3 TGs/core!) */
kernel void be_ds41_attend_split_decode(
    const device bfloat *q [[buffer(0)]],
    const device bfloat *raw [[buffer(1)]],
    const device uint *codes [[buffer(2)]],
    const device bfloat *sc [[buffer(3)]],
    const device bfloat *bi [[buffer(4)]],
    const device int *wi [[buffer(5)]],
    const device int *ci [[buffer(6)]],
    device float2 *stats [[buffer(7)]],
    device float *numer [[buffer(8)]],
    constant Ds41SplitAttnP &p [[buffer(9)]],
    uint3 gid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    #pragma clang fp contract(off)
    alignas(16) threadgroup bfloat ks[8][512]; /* 8,192 B (0-BC bfloat4 quarters, SILVER!) */
    threadgroup uchar k_state[8];              /*     8 B -> 8,200 B total (3 TGs/core!) */

    const uint block = gid.x;
    const uint h = gid.y * 8u + uint(sg);
    const uint row = gid.z;
    const bool head_active = (h < p.heads);

    const bool pool_block = (block >= p.window_blocks);
    const uint width = (p.ratio > 0u) ? min(p.topk, (p.first + row + 1u) / p.ratio) : 0u;
    uint first = 0u, last = 0u;
    if (pool_block) {
        uint b = block - p.window_blocks;
        first = p.window + b * p.slots;
        last = p.window + min(min((b + 1u) * p.slots, p.picks), width);
    } else {
        first = block * p.slots;
        last = min(first + p.slots, p.window);
    }

    const uint lane4 = uint(lane) * 4u;
    const uint lane8 = uint(lane) * 8u;
    const float LOG2E = 1.4426950408889634f;
    const float LN2 = 0.6931471805599453f;
    const float scale2 = p.scale * LOG2E;

    Ds41Vec16 qv = ds41_v16_zero();
    if (head_active) {
        qv = ds41_load_q_q4(q + (ulong(row) * p.heads + h) * 512ul, lane4);
    }

    Ds41Vec16 acc = ds41_v16_zero();
    float m = -INFINITY, l = 0.0f;
    bool poisoned = false;

    /* 8 SGs load 8 keys in parallel: 1 SG per key, 2 coalesced ulong2 (16B = 8 bfloats) loads per lane! */
    const uint lr = uint(sg);

    for (uint t0 = first; t0 < last; t0 += 8u) {
        uint t = t0 + lr;
        uchar st = 0u;
        uint ix_u = 0u;
        if (t < last) {
            int ix = pool_block ? ci[ulong(row) * p.pool_stride + (t - p.window)]
                                : wi[ulong(row) * p.window + t];
            if (ix == -1) st = 0u;
            else if (ix < 0 || uint(ix) >= (pool_block ? p.pool_rows : p.raw_rows)) st = 2u;
            else { st = 1u; ix_u = uint(ix); }
        }
        if (lane == 0u) k_state[lr] = st;
        if (st == 1u) {
            if (!pool_block || p.pool_is_bf16 != 0u) {
                const device bfloat *src = (!pool_block ? raw : ((const device bfloat *)codes)) + ulong(ix_u) * 512ul;
                *(threadgroup ulong2 *)(&ks[lr][lane8])        = *(const device ulong2 *)(src + lane8);
                *(threadgroup ulong2 *)(&ks[lr][256u + lane8]) = *(const device ulong2 *)(src + 256u + lane8);
            } else {
                #pragma clang loop unroll(full)
                for (uint half_i = 0u; half_i < 2u; ++half_i) {
                    uint col = half_i * 256u + lane8;
                    uint g_idx = ix_u * 8u + (col >> 6u);
                    float sv = float(sc[g_idx]), bv = float(bi[g_idx]);
                    uint w = codes[ulong(ix_u) * 64ul + (col >> 3u)];
                    bfloat4 lo(bfloat(fma(sv, float((w >> 0u)  & 15u), bv)), bfloat(fma(sv, float((w >> 4u)  & 15u), bv)),
                               bfloat(fma(sv, float((w >> 8u)  & 15u), bv)), bfloat(fma(sv, float((w >> 12u) & 15u), bv)));
                    bfloat4 hi(bfloat(fma(sv, float((w >> 16u) & 15u), bv)), bfloat(fma(sv, float((w >> 20u) & 15u), bv)),
                               bfloat(fma(sv, float((w >> 24u) & 15u), bv)), bfloat(fma(sv, float((w >> 28u) & 15u), bv)));
                    *(threadgroup bfloat4 *)(&ks[lr][col])      = lo;
                    *(threadgroup bfloat4 *)(&ks[lr][col + 4u]) = hi;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (head_active) {
            uint cn = min(8u, last - t0);
            for (uint sub = 0u; sub < cn; sub += 4u) {
                uint rem = min(4u, cn - sub);
                Ds41Vec16 kv0 = ds41_v16_zero(), kv1 = ds41_v16_zero(), kv2 = ds41_v16_zero(), kv3 = ds41_v16_zero();
                float s0 = -INFINITY, s1 = -INFINITY, s2 = -INFINITY, s3 = -INFINITY;
                #define DS_EVAL_K(IDX, KV, SV) do { \
                    if ((IDX) < rem) { \
                        uchar kst = k_state[sub + (IDX)]; \
                        if (kst == 2u) poisoned = true; \
                        else if (kst == 1u) { \
                            (KV) = ds41_load_tg_q4(&ks[sub + (IDX)][0], lane4); \
                            float dt = simd_sum(ds41_v16_dot(qv, (KV))) * scale2; \
                            if (!isfinite(dt)) poisoned = true; \
                            else (SV) = dt; \
                        } \
                    } \
                } while (0)
                DS_EVAL_K(0u, kv0, s0);
                DS_EVAL_K(1u, kv1, s1);
                DS_EVAL_K(2u, kv2, s2);
                DS_EVAL_K(3u, kv3, s3);
                #undef DS_EVAL_K
                float cm = max(max(s0, s1), max(s2, s3));
                if (cm > -INFINITY) {
                    if (cm > m) {
                        if (m != -INFINITY) {
                            float a = metal::fast::exp2(m - cm);
                            l *= a;
                            ds41_v16_scale(acc, a);
                        }
                        m = cm;
                    }
                    if (s0 > -INFINITY) { float w = metal::fast::exp2(s0 - m); l += w; ds41_v16_fma(acc, w, kv0); }
                    if (s1 > -INFINITY) { float w = metal::fast::exp2(s1 - m); l += w; ds41_v16_fma(acc, w, kv1); }
                    if (s2 > -INFINITY) { float w = metal::fast::exp2(s2 - m); l += w; ds41_v16_fma(acc, w, kv2); }
                    if (s3 > -INFINITY) { float w = metal::fast::exp2(s3 - m); l += w; ds41_v16_fma(acc, w, kv3); }
                }
            }
        }
        if (t0 + 8u < last) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!head_active) return;
    ulong o = (ulong(row) * p.heads + h) * p.blocks + block;
    if (lane == 0u) {
        float m_e = (m == -INFINITY) ? -INFINITY : (m * LN2);
        stats[o] = poisoned ? float2(NAN) : float2(m_e, l);
    }
    device float *np = numer + o * 512ul;
    float4 nan4(NAN);
    *(device float4 *)(np + 0u   + lane4) = poisoned ? nan4 : acc.a;
    *(device float4 *)(np + 128u + lane4) = poisoned ? nan4 : acc.b;
    *(device float4 *)(np + 256u + lane4) = poisoned ? nan4 : acc.c;
    *(device float4 *)(np + 384u + lane4) = poisoned ? nan4 : acc.d;
}

struct Ds41SplitMergeP { uint rope; uint rotary; };

/* 3g. Split-KV Online Softmax Merge v2 + Sink Fold + Inverse RoPE BF16 Store (256 threads x 2 dims = 512,
 *     1-barrier fast path for blocks <= 32!, TG = 1,120 B, GOLD!) */
kernel void be_ds41_attend_split_merge(
    const device float2 *stats [[buffer(0)]],
    const device float *numer [[buffer(1)]],
    const device float *sink [[buffer(2)]],
    device float *out_f32 [[buffer(3)]],
    constant Ds41SplitAttnP &p [[buffer(4)]],
    const device int *pos [[buffer(5)]],
    const device float *inv [[buffer(6)]],
    device bfloat *out_bf16 [[buffer(7)]],
    constant Ds41SplitMergeP &r [[buffer(8)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    #pragma clang fp contract(off)
    threadgroup float w_tg[256];
    threadgroup float red_mx[8];
    threadgroup uint red_bad[8];
    threadgroup float red_den[8];

    uint row = gid.x, h = gid.y;
    uint d0 = uint(tid) * 2u;
    ulong base = (ulong(row) * p.heads + h) * p.blocks;
    float sk = sink[h];

    float v0 = 0.0f, v1 = 0.0f;
    if (p.blocks <= 32u) {
        /* 1-barrier single-SG fast path for all decode/verify splits (blocks <= 32)! */
        if (sg == 0u) {
            float2 my_s = float2(-INFINITY, 0.0f);
            bool my_bad = !isfinite(sk);
            float my_mx = sk;
            if (uint(lane) < p.blocks) {
                my_s = stats[base + uint(lane)];
                if (isnan(my_s.y)) my_bad = true;
                if (my_s.y > 0.0f) my_mx = max(my_mx, my_s.x);
            }
            float mx = simd_max(my_mx);
            uint bad_u = simd_any(my_bad) ? 1u : 0u;
            float my_lw = 0.0f;
            if (uint(lane) < p.blocks) {
                if (my_s.y > 0.0f) {
                    float w = metal::precise::exp(my_s.x - mx);
                    w_tg[lane] = w;
                    my_lw = my_s.y * w;
                } else {
                    w_tg[lane] = -1.0f;
                }
            }
            float den = metal::precise::exp(sk - mx) + simd_sum(my_lw);
            if (lane == 0u) { red_den[0] = den; red_bad[0] = bad_u; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float den = red_den[0];
        uint bad_u = red_bad[0];
        float acc0 = 0.0f, acc1 = 0.0f;
        const device float *np = numer + base * 512ul + d0;
        for (uint b = 0u; b < p.blocks; ++b) {
            float w = w_tg[b];
            if (w >= 0.0f) {
                float2 nv = *(const device float2 *)(np + ulong(b) * 512ul);
                acc0 = fma(nv.x, w, acc0);
                acc1 = fma(nv.y, w, acc1);
            }
        }
        v0 = (bad_u != 0u) ? NAN : (acc0 / den);
        v1 = (bad_u != 0u) ? NAN : (acc1 / den);
    } else if (p.blocks <= 256u) {
        float2 my_s = float2(-INFINITY, 0.0f);
        bool my_bad = false;
        float my_mx = -INFINITY;
        if (uint(tid) < p.blocks) {
            my_s = stats[base + uint(tid)];
            my_bad = isnan(my_s.y);
            if (my_s.y > 0.0f) my_mx = my_s.x;
        }
        float sg_mx = simd_max(my_mx);
        uint sg_bad = simd_any(my_bad) ? 1u : 0u;
        if (lane == 0u && sg < 8u) { red_mx[sg] = sg_mx; red_bad[sg] = sg_bad; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float mx = sk;
        uint bad_u = isfinite(sk) ? 0u : 1u;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) { mx = max(mx, red_mx[i]); bad_u |= red_bad[i]; }
        float my_lw = 0.0f;
        if (uint(tid) < p.blocks) {
            if (my_s.y > 0.0f) {
                float w = metal::precise::exp(my_s.x - mx);
                w_tg[tid] = w;
                my_lw = my_s.y * w;
            } else {
                w_tg[tid] = -1.0f;
            }
        }
        float sg_den = simd_sum(my_lw);
        if (lane == 0u && sg < 8u) red_den[sg] = sg_den;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float den = metal::precise::exp(sk - mx);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) den += red_den[i];

        float acc0 = 0.0f, acc1 = 0.0f;
        const device float *np = numer + base * 512ul + d0;
        for (uint b = 0u; b < p.blocks; ++b) {
            float w = w_tg[b];
            if (w >= 0.0f) {
                float2 nv = *(const device float2 *)(np + ulong(b) * 512ul);
                acc0 = fma(nv.x, w, acc0);
                acc1 = fma(nv.y, w, acc1);
            }
        }
        v0 = (bad_u != 0u) ? NAN : (acc0 / den);
        v1 = (bad_u != 0u) ? NAN : (acc1 / den);
    } else {
        float mx = sk;
        bool bad = !isfinite(sk);
        for (uint b = 0u; b < p.blocks; ++b) {
            float2 s = stats[base + b];
            bad = bad || isnan(s.y);
            if (s.y > 0.0f) mx = max(mx, s.x);
        }
        float den = metal::precise::exp(sk - mx), acc0 = 0.0f, acc1 = 0.0f;
        const device float *np = numer + base * 512ul + d0;
        for (uint b = 0u; b < p.blocks; ++b) {
            float2 s = stats[base + b];
            if (!(s.y > 0.0f)) continue;
            float w = metal::precise::exp(s.x - mx);
            den = fma(s.y, w, den);
            float2 nv = *(const device float2 *)(np + ulong(b) * 512ul);
            acc0 = fma(nv.x, w, acc0);
            acc1 = fma(nv.y, w, acc1);
        }
        v0 = bad ? NAN : (acc0 / den);
        v1 = bad ? NAN : (acc1 / den);
    }

    ulong out_idx = (ulong(row) * p.heads + h) * 512ul + d0;
    if ((r.rope & 2u) == 0u) *(device float2 *)(out_f32 + out_idx) = float2(v0, v1);
    if ((r.rope & 1u) != 0u) {
        uint first = 512u - r.rotary;
        float y0 = v0, y1 = v1;
        if (r.rotary > 0u && d0 >= first) {
            uint k_pair = (d0 - first) >> 1u;
            float angle = float(pos[row]) * inv[k_pair];
            float c = metal::precise::cos(angle);
            float sn = -metal::precise::sin(angle);
            y0 = v0 * c - v1 * sn;
            y1 = v0 * sn + v1 * c;
        }
        *(device bfloat2 *)(out_bf16 + out_idx) = bfloat2(bfloat(y0), bfloat(y1));
    }
}

/* 3h. Metal 3.2 GOLD `d512` Fused Sparse + SWA-128 Attention (TG = 4,116 B, 0 BC, GOLD!) */
struct Ds41AttendP {
    uint rows; uint heads; uint raw_rows; uint window;
    uint picks; uint pool_rows; uint rotary; uint write_f32;
    float scale; uint pool_is_bf16; uint pad0; uint pad1;
};

kernel void be_m3_ds41_attend_h8x8(
    const device bfloat *q [[buffer(0)]],
    const device bfloat *raw [[buffer(1)]],
    const device uint *codes [[buffer(2)]],
    const device bfloat *sc [[buffer(3)]],
    const device bfloat *bi [[buffer(4)]],
    const device int *wi [[buffer(5)]],
    const device int *ci [[buffer(6)]],
    const device float *sink [[buffer(7)]],
    const device int *pos [[buffer(8)]],
    const device float *inv [[buffer(9)]],
    device float *out_f32 [[buffer(10)]],
    device bfloat *out_bf16 [[buffer(11)]],
    constant Ds41AttendP &p [[buffer(12)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    #pragma clang fp contract(off)
    uint row = gid.x;
    uint h = gid.y * 8u + uint(sg);
    uint tid = uint(sg) * 32u + uint(lane);
    if (row >= p.rows) return;
    const bool head_active = (h < p.heads);

    alignas(16) threadgroup bfloat ks[4][514]; /* 4,112 B (1-way 0 BC, GOLD!) */
    threadgroup uchar k_state[4];

    const uint lane2 = uint(lane) * 2u;
    Ds41Vec16 qv = ds41_v16_zero();
    if (head_active) {
        qv = ds41_load_q_striped(q + (ulong(row) * p.heads + h) * 512ul, lane2);
    }

    Ds41Vec16 acc = ds41_v16_zero();
    float m = head_active ? sink[h] : 0.0f;
    float den = 1.0f;
    bool invalid = head_active ? !isfinite(m) : false;

    const uint total_k = p.window + p.picks;
    const uint lr = tid >> 6u;
    const uint sub_base = ((tid >> 5u) & 1u) * 256u + lane2;

    for (uint t0 = 0u; t0 < total_k; t0 += 4u) {
        uint t = t0 + lr;
        uchar st = 0u;
        uint ix_u = 0u;
        bool is_pool = (t >= p.window);
        if (t < total_k) {
            int ix = is_pool ? ci[ulong(row) * p.picks + (t - p.window)]
                             : wi[ulong(row) * p.window + t];
            if (ix == -1) st = 0u;
            else if (ix < 0 || uint(ix) >= (is_pool ? p.pool_rows : p.raw_rows)) st = 2u;
            else { st = 1u; ix_u = uint(ix); }
        }
        if ((tid & 63u) == 0u) k_state[lr] = st;
        if (st == 1u) {
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 4u; ++s) {
                uint col = sub_base + s * 64u;
                if (!is_pool || p.pool_is_bf16 != 0u) {
                    const device bfloat *src = (!is_pool ? raw : ((const device bfloat *)codes)) + ulong(ix_u) * 512ul + col;
                    *(threadgroup bfloat2 *)(&ks[lr][col]) = bfloat2(src[0], src[1]);
                } else {
                    uint g_idx = ix_u * 8u + (col >> 6u);
                    float sv = float(sc[g_idx]), bv = float(bi[g_idx]);
                    uint w = codes[ulong(ix_u) * 64ul + (col >> 3u)];
                    uint sh = (col & 7u) * 4u;
                    *(threadgroup bfloat2 *)(&ks[lr][col]) = bfloat2(
                        bfloat(fma(sv, float((w >> sh) & 15u), bv)),
                        bfloat(fma(sv, float((w >> (sh + 4u)) & 15u), bv)));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (head_active) {
            uint cn = min(4u, total_k - t0);
            for (uint c = 0u; c < cn; ++c) {
                uchar kst = k_state[c];
                if (kst == 0u) continue;
                if (kst == 2u) { invalid = true; continue; }
                Ds41Vec16 kv = ds41_load_tg_striped(&ks[c][0], lane2);
                float dot = simd_sum(ds41_v16_dot(qv, kv)) * p.scale;
                if (!isfinite(dot)) { invalid = true; continue; }
                float nm = max(m, dot);
                float a = metal::precise::exp(m - nm);
                float w = metal::precise::exp(dot - nm);
                den = fma(den, a, w);
                ds41_v16_scale(acc, a);
                ds41_v16_fma(acc, w, kv);
                m = nm;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!head_active) return;
    ulong base = (ulong(row) * p.heads + h) * 512ul;
    float inv_den = invalid ? NAN : (1.0f / den);
    float4 o0 = invalid ? float4(NAN) : (acc.a * inv_den);
    float4 o1 = invalid ? float4(NAN) : (acc.b * inv_den);
    float4 o2 = invalid ? float4(NAN) : (acc.c * inv_den);
    float4 o3 = invalid ? float4(NAN) : (acc.d * inv_den);
    if (p.write_f32 != 0u) {
        *(device float2 *)(out_f32 + base + 0u   + lane2) = o0.xy;
        *(device float2 *)(out_f32 + base + 64u  + lane2) = o0.zw;
        *(device float2 *)(out_f32 + base + 128u + lane2) = o1.xy;
        *(device float2 *)(out_f32 + base + 192u + lane2) = o1.zw;
        *(device float2 *)(out_f32 + base + 256u + lane2) = o2.xy;
        *(device float2 *)(out_f32 + base + 320u + lane2) = o2.zw;
        *(device float2 *)(out_f32 + base + 384u + lane2) = o3.xy;
        *(device float2 *)(out_f32 + base + 448u + lane2) = o3.zw;
    }
    *(device bfloat2 *)(out_bf16 + base + 0u   + lane2) = bfloat2(o0.xy);
    *(device bfloat2 *)(out_bf16 + base + 64u  + lane2) = bfloat2(o0.zw);
    *(device bfloat2 *)(out_bf16 + base + 128u + lane2) = bfloat2(o1.xy);
    *(device bfloat2 *)(out_bf16 + base + 192u + lane2) = bfloat2(o1.zw);
    *(device bfloat2 *)(out_bf16 + base + 256u + lane2) = bfloat2(o2.xy);
    *(device bfloat2 *)(out_bf16 + base + 320u + lane2) = bfloat2(o2.zw);
    *(device bfloat2 *)(out_bf16 + base + 384u + lane2) = bfloat2(o3.xy);
    /* Inverse RoPE on trailing `rotary <= 64` dims (segment 7 = cols 448..511: exact RoPE pair in o3.zw!) */
    uint c7 = 448u + lane2;
    uint rope_start = 512u - p.rotary;
    if (p.rotary > 0u && c7 >= rope_start) {
        float ang = float(pos[row]) * inv[(c7 - rope_start) >> 1u];
        float cs = metal::precise::cos(ang), sn = -metal::precise::sin(ang);
        float2 rv(o3.z * cs - o3.w * sn, o3.z * sn + o3.w * cs);
        *(device bfloat2 *)(out_bf16 + base + c7) = bfloat2(rv);
    } else {
        *(device bfloat2 *)(out_bf16 + base + c7) = bfloat2(o3.zw);
    }
}

/* 3i. Grouped Output LoRA Projection (`o_groups=8, o_lora_rank=1024`, 0 B TG, GOLD!) */
struct Ds41OGroupP { uint rows; uint o_groups; uint o_lora_rank; uint group_in; };

kernel void be_ds41_o_group_proj(
    const device bfloat *x [[buffer(0)]],      /* [rows, o_groups * group_in] */
    const device bfloat *wo_a [[buffer(1)]],   /* [o_groups, o_lora_rank, group_in] */
    device bfloat *out [[buffer(2)]],          /* [rows, o_groups * o_lora_rank] */
    constant Ds41OGroupP &p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint r_out = tgid.x * 4u + uint(sg);
    uint grp = tgid.y;
    uint row = tgid.z;
    if (row >= p.rows || grp >= p.o_groups || r_out >= p.o_lora_rank) return;
    const device bfloat *xr = x + (ulong(row) * p.o_groups + grp) * p.group_in;
    const device bfloat *wr = wo_a + (ulong(grp) * p.o_lora_rank + r_out) * p.group_in;
    float acc = 0.0f;
    for (uint j = uint(lane) * 4u; j < p.group_in; j += 128u) {
        acc = fma(float(xr[j + 0u]), float(wr[j + 0u]), acc);
        acc = fma(float(xr[j + 1u]), float(wr[j + 1u]), acc);
        acc = fma(float(xr[j + 2u]), float(wr[j + 2u]), acc);
        acc = fma(float(xr[j + 3u]), float(wr[j + 3u]), acc);
    }
    float s = simd_sum(acc);
    if (lane == 0u) out[(ulong(row) * p.o_groups + grp) * p.o_lora_rank + r_out] = bfloat(s);
}

/* 3j. Engram 4-Stream RMS-Normalized Signed-Sqrt Sigmoid Gate (TG = 384 B, GOLD!) */
struct Ds41EngramP { uint rows; uint dim; uint hc; float eps; float inv_dim; float inv_sqrt_dim; };

kernel void be_ds41_engram_gate(
    const device bfloat *x [[buffer(0)]],
    const device bfloat *kv [[buffer(1)]],
    const device bfloat *qw [[buffer(2)]],
    const device bfloat *kw [[buffer(3)]],
    device bfloat *out [[buffer(4)]],
    constant Ds41EngramP &p [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint2 nt_v [[threads_per_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort nsg [[simdgroups_per_threadgroup]])
{
    #pragma clang fp contract(off)
    uint row = gid.x, h = gid.y;
    if (row >= p.rows || h >= p.hc) return;
    uint nt = nt_v.x;
    threadgroup float a_tg[32], b_tg[32], c_tg[32]; /* 384 B (GOLD!) */

    float dot = 0.0f, sx = 0.0f, sk = 0.0f;
    for (uint base = lid * 4u; base < p.dim; base += nt * 4u) {
        uint lim = min(4u, p.dim - base);
        for (uint q = 0u; q < lim; ++q) {
            uint j = base + q;
            float v = float(x[(ulong(row) * p.hc + h) * p.dim + j]);
            float k = float(kv[(ulong(row) * (p.hc + 1u) + h) * p.dim + j]);
            float w = float(qw[ulong(h) * p.dim + j]) * float(kw[ulong(h) * p.dim + j]);
            dot += (v * w) * k;
            sx += v * v;
            sk += k * k;
        }
    }
    #define DS41_TG_SUM(VAL, BUF) do { \
        float _s = simd_sum((VAL)); \
        if (lane == 0u) (BUF)[sg] = _s; \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        if (sg == 0u) { \
            float _t = simd_sum((lane < nsg) ? (BUF)[lane] : 0.0f); \
            if (lane == 0u) (BUF)[0] = _t; \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        (VAL) = (BUF)[0]; \
    } while (0)
    DS41_TG_SUM(dot, a_tg);
    DS41_TG_SUM(sx, b_tg);
    DS41_TG_SUM(sk, c_tg);
    #undef DS41_TG_SUM

    float rstd = metal::precise::rsqrt(sx * p.inv_dim + p.eps) *
                 metal::precise::rsqrt(sk * p.inv_dim + p.eps);
    dot = (dot * rstd) * p.inv_sqrt_dim;
    float root = (dot == 0.0f) ? 0.0f : copysign(metal::precise::sqrt(max(fabs(dot), 1e-6f)), dot);
    float gate = ds41_sigmoid_precise(root);

    ulong xbase = (ulong(row) * p.hc + h) * p.dim;
    ulong vbase = (ulong(row) * (p.hc + 1u) + p.hc) * p.dim;
    for (uint j = lid; j < p.dim; j += nt) {
        out[xbase + j] = bfloat(float(x[xbase + j]) + gate * float(kv[vbase + j]));
    }
}

/* 3j2. GPU-Direct Engram Gather+Dequant (MXFP8/MXFP4/BF16, VRAM or SSD-staged -> 0-bit-diff! 0 B TG GOLD!) */
struct Ds41EngramGatherP {
    uint num_lookups; uint head_dim; uint codec; uint table_rows;
    uint use_row_ids; uint pad0; uint pad1; uint pad2;
};

kernel void be_ds41_engram_gather_dequant(
    const device uint8_t *weights [[buffer(0)]],
    const device uint8_t *scales [[buffer(1)]],
    const device uint *row_ids [[buffer(2)]],
    device bfloat *out_bf16 [[buffer(3)]],
    constant Ds41EngramGatherP &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint li = gid.y;
    if (li >= p.num_lookups || d >= p.head_dim) return;
    uint rid = (p.use_row_ids != 0u) ? (row_ids[li] % max(p.table_rows, 1u)) : li;
    if (p.codec == 2u) {
        const device bfloat *wb = reinterpret_cast<const device bfloat *>(weights);
        out_bf16[ulong(li) * p.head_dim + d] = wb[ulong(rid) * p.head_dim + d];
        return;
    }
    uint g = d >> 5u;
    float sc = ds41_ue8m0(scales[ulong(rid) * (p.head_dim >> 5u) + g]);
    if (p.codec == 0u) {
        float wv = ds41_fp8_e4m3(weights[ulong(rid) * p.head_dim + d]);
        out_bf16[ulong(li) * p.head_dim + d] = bfloat(wv * sc);
    } else {
        uint8_t byte_v = weights[ulong(rid) * (p.head_dim >> 1u) + (d >> 1u)];
        uint nib = ((d & 1u) == 0u) ? (uint(byte_v) & 0x0Fu) : ((uint(byte_v) >> 4u) & 0x0Fu);
        ushort h = ushort(((nib & 8u) << 12u) | ((nib & 7u) << 9u));
        float wv = float(as_type<half>(h) * half(16384.0h));
        out_bf16[ulong(li) * p.head_dim + d] = bfloat(wv * sc);
    }
}

/* 3k. DSpark 2-Bit Proxy Builder + Logits + Exact Rescore + Confidence Head (GOLD!) */
inline bool ds41_better_cand(float a, int ai, float b, int bi) {
    return ai >= 0 && (bi < 0 || a > b || (a == b && ai < bi));
}

struct Ds41Proxy2P {
    uint vocab; uint K; uint rows; uint group_size;
    uint words; uint groups; uint bits; uint gsh;
};

/* One-time GPU build of 2-bit affine proxy (gs=64) from 2/4/6/8-bit affine LM head (0 B TG, 0 B alloca, GOLD!) */
kernel void be_ds41_build_proxy2_from_aff(
    const device uint *w_aff [[buffer(0)]],
    const device bfloat *sc_aff [[buffer(1)]],
    const device bfloat *bi_aff [[buffer(2)]],
    device uint *w_proxy [[buffer(3)]],
    device uint *sb_proxy [[buffer(4)]],
    constant Ds41Proxy2P &p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint g = gid.x, v = gid.y;
    if (g >= p.groups || v >= p.vocab) return;
    const uint wpr = (p.K * p.bits) >> 5u;
    const uint gpr = p.K >> p.gsh;
    const device uint *wr = w_aff + ulong(v) * wpr;
    const device bfloat *sr = sc_aff + ulong(v) * gpr;
    const device bfloat *br = bi_aff + ulong(v) * gpr;
    const uint c0 = g * 64u;
    float lo = 1e30f, hi = -1e30f;
    #define DS_DEC16_AFF(BI16, SC, BI, F0, F1, F2, F3) do { \
        if (p.bits == 6u) { \
            uint _wi = (BI16) * 3u; \
            uint _w0 = wr[_wi], _w1 = wr[_wi + 1u], _w2 = wr[_wi + 2u]; \
            (F0) = fma(float4(SC), float4(float(_w0 & 63u), float((_w0 >> 6u) & 63u), float((_w0 >> 12u) & 63u), float((_w0 >> 18u) & 63u)), float4(BI)); \
            (F1) = fma(float4(SC), float4(float((_w0 >> 24u) & 63u), float(((_w0 >> 30u) | (_w1 << 2u)) & 63u), float((_w1 >> 4u) & 63u), float((_w1 >> 10u) & 63u)), float4(BI)); \
            (F2) = fma(float4(SC), float4(float((_w1 >> 16u) & 63u), float((_w1 >> 22u) & 63u), float(((_w1 >> 28u) | (_w2 << 4u)) & 63u), float((_w2 >> 2u) & 63u)), float4(BI)); \
            (F3) = fma(float4(SC), float4(float((_w2 >> 8u) & 63u), float((_w2 >> 14u) & 63u), float((_w2 >> 20u) & 63u), float((_w2 >> 26u) & 63u)), float4(BI)); \
        } else if (p.bits == 4u) { \
            uint _w0 = wr[(BI16) * 2u], _w1 = wr[(BI16) * 2u + 1u]; \
            (F0) = fma(float4(SC), float4(float(_w0 & 15u), float((_w0 >> 4u) & 15u), float((_w0 >> 8u) & 15u), float((_w0 >> 12u) & 15u)), float4(BI)); \
            (F1) = fma(float4(SC), float4(float((_w0 >> 16u) & 15u), float((_w0 >> 20u) & 15u), float((_w0 >> 24u) & 15u), float((_w0 >> 28u) & 15u)), float4(BI)); \
            (F2) = fma(float4(SC), float4(float(_w1 & 15u), float((_w1 >> 4u) & 15u), float((_w1 >> 8u) & 15u), float((_w1 >> 12u) & 15u)), float4(BI)); \
            (F3) = fma(float4(SC), float4(float((_w1 >> 16u) & 15u), float((_w1 >> 20u) & 15u), float((_w1 >> 24u) & 15u), float((_w1 >> 28u) & 15u)), float4(BI)); \
        } else if (p.bits == 8u) { \
            uint4 _wq = *(const device uint4 *)(wr + ((BI16) << 2u)); \
            (F0) = fma(float4(SC), float4(float(_wq.x & 255u), float((_wq.x >> 8u) & 255u), float((_wq.x >> 16u) & 255u), float(_wq.x >> 24u)), float4(BI)); \
            (F1) = fma(float4(SC), float4(float(_wq.y & 255u), float((_wq.y >> 8u) & 255u), float((_wq.y >> 16u) & 255u), float(_wq.y >> 24u)), float4(BI)); \
            (F2) = fma(float4(SC), float4(float(_wq.z & 255u), float((_wq.z >> 8u) & 255u), float((_wq.z >> 16u) & 255u), float(_wq.z >> 24u)), float4(BI)); \
            (F3) = fma(float4(SC), float4(float(_wq.w & 255u), float((_wq.w >> 8u) & 255u), float((_wq.w >> 16u) & 255u), float(_wq.w >> 24u)), float4(BI)); \
        } else { \
            uint _w0 = wr[(BI16)]; \
            (F0) = fma(float4(SC), float4(float(_w0 & 3u), float((_w0 >> 2u) & 3u), float((_w0 >> 4u) & 3u), float((_w0 >> 6u) & 3u)), float4(BI)); \
            (F1) = fma(float4(SC), float4(float((_w0 >> 8u) & 3u), float((_w0 >> 10u) & 3u), float((_w0 >> 12u) & 3u), float((_w0 >> 14u) & 3u)), float4(BI)); \
            (F2) = fma(float4(SC), float4(float((_w0 >> 16u) & 3u), float((_w0 >> 18u) & 3u), float((_w0 >> 20u) & 3u), float((_w0 >> 22u) & 3u)), float4(BI)); \
            (F3) = fma(float4(SC), float4(float((_w0 >> 24u) & 3u), float((_w0 >> 26u) & 3u), float((_w0 >> 28u) & 3u), float((_w0 >> 30u) & 3u)), float4(BI)); \
        } \
    } while (0)
    for (uint b = 0u; b < 4u; ++b) {
        uint cb = c0 + b * 16u;
        uint ag = cb >> p.gsh;
        float sc = float(sr[ag]), bi = float(br[ag]);
        float4 f0, f1, f2, f3;
        DS_DEC16_AFF(cb >> 4u, sc, bi, f0, f1, f2, f3);
        float4 mn = min(min(f0, f1), min(f2, f3));
        float4 mx = max(max(f0, f1), max(f2, f3));
        lo = min(lo, min(min(mn.x, mn.y), min(mn.z, mn.w)));
        hi = max(hi, max(max(mx.x, mx.y), max(mx.z, mx.w)));
    }
    float psc = max((hi - lo) * (1.0f / 3.0f), 1e-7f);
    sb_proxy[ulong(v) * p.groups + g] = as_type<uint>(half2(half(psc), half(lo)));
    float inv = 1.0f / psc;
    for (uint b = 0u; b < 4u; ++b) {
        uint cb = c0 + b * 16u;
        uint ag = cb >> p.gsh;
        float sc = float(sr[ag]), bi = float(br[ag]);
        float4 f0, f1, f2, f3;
        DS_DEC16_AFF(cb >> 4u, sc, bi, f0, f1, f2, f3);
        uint4 q0 = uint4(clamp(rint((f0 - lo) * inv), 0.0f, 3.0f));
        uint4 q1 = uint4(clamp(rint((f1 - lo) * inv), 0.0f, 3.0f));
        uint4 q2 = uint4(clamp(rint((f2 - lo) * inv), 0.0f, 3.0f));
        uint4 q3 = uint4(clamp(rint((f3 - lo) * inv), 0.0f, 3.0f));
        uint pk = q0.x | (q0.y << 2u) | (q0.z << 4u) | (q0.w << 6u)
                | (q1.x << 8u) | (q1.y << 10u) | (q1.z << 12u) | (q1.w << 14u)
                | (q2.x << 16u) | (q2.y << 18u) | (q2.z << 20u) | (q2.w << 22u)
                | (q3.x << 24u) | (q3.y << 26u) | (q3.z << 28u) | (q3.w << 30u);
        w_proxy[ulong(v) * p.words + g * 4u + b] = pk;
    }
    #undef DS_DEC16_AFF
}

/* 2-Bit Affine Proxy LM Head Logits + Top-32 Shortlist Stage 1 (0 B TG, GOLD!)
 *   2D Grid: [ceil_div(vocab, 4), ceil_div(rows, 8), 1], Group: [128, 1, 1]
 *   Reads 165 MB 2-bit proxy weights ONCE per 8 token rows (6x-8x less DRAM!) */
kernel void be_ds41_dspark_proxy2_logits(
    const device bfloat *x [[buffer(0)]],
    const device uint *w_proxy [[buffer(1)]],
    const device uint *sb_proxy [[buffer(2)]],
    device float *logits_f32 [[buffer(3)]],
    constant Ds41Proxy2P &p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint v = tg.x * 4u + uint(sg);
    uint r0 = tg.y * 8u;
    if (v >= p.vocab || r0 >= p.rows) return;
    uint nr = min(8u, p.rows - r0);
    const device uint *wp = w_proxy + ulong(v) * p.words;
    const device uint *sbp = sb_proxy + ulong(v) * p.groups;
    bool gs128 = (p.group_size == 128u);
    uint words_per_g = gs128 ? 8u : 4u;
    uint groups_per_step = gs128 ? 4u : 8u;
    uint gg = gs128 ? (uint(lane) >> 3u) : (uint(lane) >> 2u);
    uint w_in_g = gs128 ? (uint(lane) & 7u) : (uint(lane) & 3u);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (uint g0 = 0u; g0 < p.groups; g0 += groups_per_step) {
        uint g = g0 + gg;
        if (g < p.groups) {
            uint wi = g * words_per_g + w_in_g;
            uint pk = wp[wi];
            float2 sb = float2(as_type<half2>(sbp[g]));
            uint eb = wi * 16u;
            float4 q0(fma(sb.x, float((pk >> 0u)  & 3u), sb.y), fma(sb.x, float((pk >> 2u)  & 3u), sb.y),
                      fma(sb.x, float((pk >> 4u)  & 3u), sb.y), fma(sb.x, float((pk >> 6u)  & 3u), sb.y));
            float4 q1(fma(sb.x, float((pk >> 8u)  & 3u), sb.y), fma(sb.x, float((pk >> 10u) & 3u), sb.y),
                      fma(sb.x, float((pk >> 12u) & 3u), sb.y), fma(sb.x, float((pk >> 14u) & 3u), sb.y));
            float4 q2(fma(sb.x, float((pk >> 16u) & 3u), sb.y), fma(sb.x, float((pk >> 18u) & 3u), sb.y),
                      fma(sb.x, float((pk >> 20u) & 3u), sb.y), fma(sb.x, float((pk >> 22u) & 3u), sb.y));
            float4 q3(fma(sb.x, float((pk >> 24u) & 3u), sb.y), fma(sb.x, float((pk >> 26u) & 3u), sb.y),
                      fma(sb.x, float((pk >> 28u) & 3u), sb.y), fma(sb.x, float((pk >> 30u) & 3u), sb.y));
            #define DS_P2_ACC(RI, ACC) do { \
                if ((RI) < nr) { \
                    const device uint4 *xp = (const device uint4 *)(x + ulong(r0 + (RI)) * p.K + eb); \
                    uint4 u0 = xp[0], u1 = xp[1]; \
                    (ACC) += dot(q0, float4(as_type<bfloat4>(u0.xy))) + dot(q1, float4(as_type<bfloat4>(u0.zw))) \
                           + dot(q2, float4(as_type<bfloat4>(u1.xy))) + dot(q3, float4(as_type<bfloat4>(u1.zw))); \
                } \
            } while (0)
            DS_P2_ACC(0u, a0); DS_P2_ACC(1u, a1); DS_P2_ACC(2u, a2); DS_P2_ACC(3u, a3);
            DS_P2_ACC(4u, a4); DS_P2_ACC(5u, a5); DS_P2_ACC(6u, a6); DS_P2_ACC(7u, a7);
            #undef DS_P2_ACC
        }
    }
    #define DS_P2_EMIT(RI, ACC) do { \
        if ((RI) < nr) { \
            float s = simd_sum((ACC)); \
            if (lane == 0u) logits_f32[ulong(r0 + (RI)) * p.vocab + v] = s; \
        } \
    } while (0)
    DS_P2_EMIT(0u, a0); DS_P2_EMIT(1u, a1); DS_P2_EMIT(2u, a2); DS_P2_EMIT(3u, a3);
    DS_P2_EMIT(4u, a4); DS_P2_EMIT(5u, a5); DS_P2_EMIT(6u, a6); DS_P2_EMIT(7u, a7);
    #undef DS_P2_EMIT
}

/* Top-32 shortlist extractor per row from proxy logits (TG = 2,048 B GOLD!) */
kernel void be_ds41_dspark_top32_shortlist(
    const device float *logits [[buffer(0)]],
    device int *shortlist [[buffer(1)]], /* [rows, 32] */
    constant uint2 &rv [[buffer(2)]],    /* (rows, vocab) */
    uint row [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= rv.x) return;
    threadgroup float sv[256];
    threadgroup int si[256];
    const device float *lr = logits + ulong(row) * rv.y;
    float bv = -INFINITY; int bi = -1;
    for (uint v = uint(tid); v < rv.y; v += 256u) {
        float x = lr[v];
        if (ds41_better_cand(x, int(v), bv, bi)) { bv = x; bi = int(v); }
    }
    sv[tid] = bv; si[tid] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        for (uint k = 0u; k < 32u; ++k) {
            float mv = -INFINITY; int mi = -1; uint ms = 0u;
            for (uint j = uint(lane); j < 256u; j += 32u) {
                if (ds41_better_cand(sv[j], si[j], mv, mi)) { mv = sv[j]; mi = si[j]; ms = j; }
            }
            #define DS_T32_SH(OFF) { \
                float ov = simd_shuffle_xor(mv, ushort(OFF)); \
                int oi = simd_shuffle_xor(mi, ushort(OFF)); \
                uint os = simd_shuffle_xor(ms, ushort(OFF)); \
                if (ds41_better_cand(ov, oi, mv, mi)) { mv = ov; mi = oi; ms = os; } \
            }
            DS_T32_SH(16); DS_T32_SH(8); DS_T32_SH(4); DS_T32_SH(2); DS_T32_SH(1);
            #undef DS_T32_SH
            if (lane == 0u) {
                shortlist[ulong(row) * 32u + k] = (mi >= 0) ? mi : 0;
                if (mi >= 0) { sv[ms] = -INFINITY; si[ms] = -1; }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

struct Ds41RescoreP {
    uint rows; uint vocab; uint hidden; uint rank;
    uint anchor; uint shortlist_k; float conf_bias; uint aff_bits;
    uint aff_gsh; uint aff_wpr; uint has_conf; uint pad0;
};

/* Exact BF16 OR Affine Shortlist Rescore + Rank-256 Markov + Confidence Walk (TG = 1,024 B, GOLD!) */
kernel void be_ds41_dspark_proxy_rescore(
    const device bfloat *hidden [[buffer(0)]],      /* [rows, hidden] */
    const device uint *lm_w [[buffer(1)]],          /* BF16 [vocab, hidden] OR Affine packed [vocab, wpr] */
    const device bfloat *lm_sc [[buffer(2)]],       /* Affine scales [vocab, gpr] */
    const device bfloat *lm_bi [[buffer(3)]],       /* Affine biases [vocab, gpr] */
    const device int *shortlist [[buffer(4)]],      /* [rows, shortlist_k] (<= 32) */
    const device bfloat *markov_w1 [[buffer(5)]],   /* [vocab, rank] */
    const device bfloat *markov_w2 [[buffer(6)]],   /* [vocab, rank] */
    const device bfloat *conf_proj [[buffer(7)]],   /* [hidden + rank] BF16 */
    device int *out_tokens [[buffer(8)]],           /* [rows] */
    device float *out_conf [[buffer(9)]],           /* [rows] */
    constant Ds41RescoreP &p [[buffer(10)]],
    ushort lane [[thread_index_in_simdgroup]])
{
    #pragma clang fp contract(off)
    threadgroup float sx[256]; /* 1,024 B (GOLD!) */
    uint prev = p.anchor;
    bool valid = true;
    const uint gpr = p.hidden >> p.aff_gsh;

    for (uint row = 0u; row < p.rows; ++row) {
        const device bfloat *hr = hidden + ulong(row) * p.hidden;
        for (uint j = uint(lane); j < min(p.rank, 256u); j += 32u) {
            sx[j] = float(markov_w1[ulong(prev) * p.rank + j]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        int cand = (uint(lane) < p.shortlist_k) ? shortlist[row * p.shortlist_k + lane] : -1;
        float score = -INFINITY;
        bool bad = false;
        if (valid && uint(lane) < p.shortlist_k) {
            if (cand < 0 || uint(cand) >= p.vocab) {
                bad = true;
            } else {
                float logit = 0.0f;
                if (p.aff_bits == 0u) {
                    const device bfloat *lh = reinterpret_cast<const device bfloat *>(lm_w) + ulong(cand) * p.hidden;
                    for (uint j = 0u; j < p.hidden; ++j) logit = fma(float(hr[j]), float(lh[j]), logit);
                } else {
                    const device uint *wr = lm_w + ulong(cand) * p.aff_wpr;
                    const device bfloat *sr = lm_sc + ulong(cand) * gpr;
                    const device bfloat *br = lm_bi + ulong(cand) * gpr;
                    for (uint b = 0u; b < (p.hidden >> 4u); ++b) {
                        uint c0 = b << 4u;
                        uint ag = c0 >> p.aff_gsh;
                        float sv = float(sr[ag]), bv = float(br[ag]);
                        const device uint4 *xp = (const device uint4 *)(hr + c0);
                        uint4 u0 = xp[0], u1 = xp[1];
                        float4 x0 = float4(as_type<bfloat4>(u0.xy)), x1 = float4(as_type<bfloat4>(u0.zw));
                        float4 x2 = float4(as_type<bfloat4>(u1.xy)), x3 = float4(as_type<bfloat4>(u1.zw));
                        float xs = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w)
                                 + (x2.x + x2.y + x2.z + x2.w) + (x3.x + x3.y + x3.z + x3.w);
                        float dq = 0.0f;
                        if (p.aff_bits == 6u) {
                            uint wi = b * 3u;
                            uint w0 = wr[wi], w1 = wr[wi + 1u], w2 = wr[wi + 2u];
                            float4 q0(float(w0 & 63u), float((w0 >> 6u) & 63u), float((w0 >> 12u) & 63u), float((w0 >> 18u) & 63u));
                            float4 q1(float((w0 >> 24u) & 63u), float(((w0 >> 30u) | (w1 << 2u)) & 63u), float((w1 >> 4u) & 63u), float((w1 >> 10u) & 63u));
                            float4 q2(float((w1 >> 16u) & 63u), float((w1 >> 22u) & 63u), float(((w1 >> 28u) | (w2 << 4u)) & 63u), float((w2 >> 2u) & 63u));
                            float4 q3(float((w2 >> 8u) & 63u), float((w2 >> 14u) & 63u), float((w2 >> 20u) & 63u), float((w2 >> 26u) & 63u));
                            dq = dot(q0, x0) + dot(q1, x1) + dot(q2, x2) + dot(q3, x3);
                        } else if (p.aff_bits == 4u) {
                            uint2 w01 = *(const device uint2 *)(wr + (b << 1u));
                            float4 q0(float(w01.x & 15u), float((w01.x >> 4u) & 15u), float((w01.x >> 8u) & 15u), float((w01.x >> 12u) & 15u));
                            float4 q1(float((w01.x >> 16u) & 15u), float((w01.x >> 20u) & 15u), float((w01.x >> 24u) & 15u), float((w01.x >> 28u) & 15u));
                            float4 q2(float(w01.y & 15u), float((w01.y >> 4u) & 15u), float((w01.y >> 8u) & 15u), float((w01.y >> 12u) & 15u));
                            float4 q3(float((w01.y >> 16u) & 15u), float((w01.y >> 20u) & 15u), float((w01.y >> 24u) & 15u), float((w01.y >> 28u) & 15u));
                            dq = dot(q0, x0) + dot(q1, x1) + dot(q2, x2) + dot(q3, x3);
                        } else if (p.aff_bits == 8u) {
                            uint4 wq = *(const device uint4 *)(wr + (b << 2u));
                            float4 q0(float(wq.x & 255u), float((wq.x >> 8u) & 255u), float((wq.x >> 16u) & 255u), float(wq.x >> 24u));
                            float4 q1(float(wq.y & 255u), float((wq.y >> 8u) & 255u), float((wq.y >> 16u) & 255u), float(wq.y >> 24u));
                            float4 q2(float(wq.z & 255u), float((wq.z >> 8u) & 255u), float((wq.z >> 16u) & 255u), float(wq.z >> 24u));
                            float4 q3(float(wq.w & 255u), float((wq.w >> 8u) & 255u), float((wq.w >> 16u) & 255u), float(wq.w >> 24u));
                            dq = dot(q0, x0) + dot(q1, x1) + dot(q2, x2) + dot(q3, x3);
                        } else {
                            uint w0 = wr[b];
                            float4 q0(float(w0 & 3u), float((w0 >> 2u) & 3u), float((w0 >> 4u) & 3u), float((w0 >> 6u) & 3u));
                            float4 q1(float((w0 >> 8u) & 3u), float((w0 >> 10u) & 3u), float((w0 >> 12u) & 3u), float((w0 >> 14u) & 3u));
                            float4 q2(float((w0 >> 16u) & 3u), float((w0 >> 18u) & 3u), float((w0 >> 20u) & 3u), float((w0 >> 22u) & 3u));
                            float4 q3(float((w0 >> 24u) & 3u), float((w0 >> 26u) & 3u), float((w0 >> 28u) & 3u), float((w0 >> 30u) & 3u));
                            dq = dot(q0, x0) + dot(q1, x1) + dot(q2, x2) + dot(q3, x3);
                        }
                        logit += fma(dq, sv, bv * xs);
                    }
                }
                const device bfloat *w2 = markov_w2 + ulong(cand) * p.rank;
                float mdot = 0.0f;
                for (uint r = 0u; r < p.rank; ++r) {
                    float w1v = (r < 256u) ? sx[r] : float(markov_w1[ulong(prev) * p.rank + r]);
                    mdot = fma(w1v, float(w2[r]), mdot);
                }
                score = logit + mdot;
                bad = !isfinite(score);
            }
        }
        if (lane == 0u && valid) {
            if (p.has_conf != 0u) {
                float cs = 0.0f;
                for (uint j = 0u; j < p.hidden; ++j) cs = fma(float(hr[j]), float(conf_proj[j]), cs);
                for (uint r = 0u; r < p.rank; ++r) {
                    float w1v = (r < 256u) ? sx[r] : float(markov_w1[ulong(prev) * p.rank + r]);
                    cs = fma(w1v, float(conf_proj[p.hidden + r]), cs);
                }
                float z = p.conf_bias + cs;
                bad = bad || !isfinite(z);
                out_conf[row] = z;
            } else {
                out_conf[row] = 4.0f;
            }
        }
        valid = valid && !simd_any(bad);
        float best = simd_max(score);
        uint chosen = simd_min((uint(lane) < p.shortlist_k && score == best) ? uint(cand) : 0xffffffffu);
        if (lane == 0u) out_tokens[row] = valid ? int(chosen) : -1;
        prev = valid ? chosen : p.anchor;
    }
}

/* Parallel DSpark confidence head scorer for direct NAX/Cauchy-Schwarz draft path (0 B TG, GOLD!) */
kernel void be_ds41_dspark_conf_scores(
    const device bfloat *hidden [[buffer(0)]],      /* [rows, hidden] */
    const device int *draft_toks [[buffer(1)]],     /* [rows] (slot s uses prev = s==0 ? anchor : draft[s-1]) */
    const device bfloat *markov_emb [[buffer(2)]],  /* [vocab, rank] */
    const device bfloat *conf_proj [[buffer(3)]],   /* [hidden + rank] BF16 */
    device float *out_conf [[buffer(4)]],           /* [rows] */
    constant uint4 &p [[buffer(5)]],                /* (rows, hidden, rank, anchor) */
    uint row [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.x) return;
    threadgroup float sm[4];
    int prev = (row == 0u) ? int(p.w) : draft_toks[row - 1u];
    if (prev < 0) prev = 0;
    const device bfloat *hr = hidden + ulong(row) * p.y;
    const device bfloat *mr = markov_emb + ulong(uint(prev)) * p.z;
    float acc = 0.0f;
    for (uint j = uint(tid); j < p.y; j += 128u) {
        acc = fma(float(hr[j]), float(conf_proj[j]), acc);
    }
    for (uint r = uint(tid); r < p.z; r += 128u) {
        acc = fma(float(mr[r]), float(conf_proj[p.y + r]), acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) sm[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) out_conf[row] = (sm[0] + sm[1]) + (sm[2] + sm[3]);
}

/* ============================================================================
 * 3l. Wave 21A Glue Kernels for Full 40-Layer DS4.1 Forward Pass (ALL GOLD, 0 BC)
 * ============================================================================ */

kernel void be_ds41_init_h4_f32(
    const device float *emb_f32 [[buffer(0)]],
    device bfloat *h4_bf16 [[buffer(1)]],
    device float *pre_init [[buffer(2)]],
    constant uint2 &md [[buffer(3)]], /* (M, D) */
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x, m = gid.y;
    if (d >= md.y || m >= md.x) return;
    bfloat v = bfloat(emb_f32[ulong(m) * md.y + d]);
    ulong base = ulong(m) * 4ul * md.y + d;
    h4_bf16[base + 0ul * md.y] = v;
    h4_bf16[base + 1ul * md.y] = v;
    h4_bf16[base + 2ul * md.y] = v;
    h4_bf16[base + 3ul * md.y] = v;
    if (d < 4u) pre_init[ulong(m) * 4ul + d] = 0.25f;
}

kernel void be_ds41_f32_to_bf16(
    const device float *src [[buffer(0)]],
    device bfloat *dst [[buffer(1)]],
    constant uint &n [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < n) dst[gid] = bfloat(src[gid]);
}

kernel void be_ds41_bf16_to_f32(
    const device bfloat *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant uint &n [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < n) dst[gid] = float(src[gid]);
}

struct Ds41RmsP { uint rows; uint dim; float eps; uint out_f32; };

kernel void be_ds41_rmsnorm_bf16(
    const device bfloat *x [[buffer(0)]],
    const device bfloat *w [[buffer(1)]],
    device bfloat *out_bf16 [[buffer(2)]],
    device float *out_f32 [[buffer(3)]],
    constant Ds41RmsP &p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.rows) return;
    threadgroup float sm[8];
    const device bfloat *xr = x + ulong(row) * p.dim;
    float sq = 0.0f;
    for (uint i = tid; i < p.dim; i += 256u) { float v = float(xr[i]); sq = fma(v, v, sq); }
    sq = simd_sum(sq);
    if (lane == 0u) sm[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sm[lane] : 0.0f);
        if (lane == 0u) sm[0] = metal::precise::rsqrt(tot / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    device bfloat *ob = out_bf16 + ulong(row) * p.dim;
    device float *of = out_f32 + ulong(row) * p.dim;
    for (uint i = tid; i < p.dim; i += 256u) {
        bfloat nb = bfloat(float(xr[i]) * inv);
        bfloat y = bfloat(float(w[i]) * float(nb));
        ob[i] = y;
        if (p.out_f32 != 0u) of[i] = float(y);
    }
}

struct Ds41RopeTailP { uint rows; uint heads; uint dim; uint rotary; uint start_pos; uint inverse; uint pad0; uint pad1; };

kernel void be_ds41_rope_tail64_bf16(
    device bfloat *x [[buffer(0)]],
    const device float *inv_freq [[buffer(1)]],
    constant Ds41RopeTailP &p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    #pragma clang fp contract(off)
    uint pair = gid.x, h = gid.y, m = gid.z;
    if (pair >= (p.rotary >> 1u) || h >= p.heads || m >= p.rows) return;
    uint col = (p.dim - p.rotary) + pair * 2u;
    ulong idx = (ulong(m) * p.heads + h) * p.dim + col;
    float a = float(x[idx]), b = float(x[idx + 1ul]);
    float ang = float(p.start_pos + m) * inv_freq[pair];
    float cs = metal::precise::cos(ang);
    float sn = (p.inverse != 0u) ? (-metal::precise::sin(ang)) : metal::precise::sin(ang);
    x[idx]       = bfloat(a * cs - b * sn);
    x[idx + 1ul] = bfloat(a * sn + b * cs);
}

kernel void be_ds41_hc_post_expand_only(
    const device bfloat *x_in [[buffer(0)]],
    const device bfloat *branch [[buffer(1)]],
    const device float *post [[buffer(2)]],
    const device float *comb [[buffer(3)]],
    device bfloat *x_out [[buffer(4)]],
    constant uint2 &md [[buffer(5)]], /* (M, D) */
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x, m = gid.y;
    if (d >= md.y || m >= md.x) return;
    float bv = float(branch[ulong(m) * md.y + d]);
    float x0 = float(x_in[(ulong(m) * 4ul + 0ul) * md.y + d]);
    float x1 = float(x_in[(ulong(m) * 4ul + 1ul) * md.y + d]);
    float x2 = float(x_in[(ulong(m) * 4ul + 2ul) * md.y + d]);
    float x3 = float(x_in[(ulong(m) * 4ul + 3ul) * md.y + d]);
    const device float *cm = comb + ulong(m) * 16ul;
    const device float *pm = post + ulong(m) * 4ul;
    #pragma clang loop unroll(full)
    for (uint h = 0u; h < 4u; ++h) {
        float a = fma(cm[0u * 4u + h], x0, fma(cm[1u * 4u + h], x1, fma(cm[2u * 4u + h], x2, cm[3u * 4u + h] * x3)));
        x_out[(ulong(m) * 4ul + h) * md.y + d] = bfloat(fma(pm[h], bv, a));
    }
}

kernel void be_ds41_hc_final_collapse_norm(
    const device bfloat *h4 [[buffer(0)]],
    const device float *pre [[buffer(1)]],
    const device bfloat *norm_w [[buffer(2)]],
    device float *out_f32 [[buffer(3)]],
    device bfloat *out_bf16 [[buffer(4)]],
    constant Ds41RmsP &p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.rows) return;
    threadgroup float sm[8];
    const device float *pr = pre + ulong(row) * 4ul;
    float p0 = pr[0], p1 = pr[1], p2 = pr[2], p3 = pr[3];
    ulong hb = ulong(row) * 4ul * p.dim;
    float sq = 0.0f;
    for (uint i = tid; i < p.dim; i += 256u) {
        float c = float(h4[hb + 0ul * p.dim + i]) * p0 + float(h4[hb + 1ul * p.dim + i]) * p1
                + float(h4[hb + 2ul * p.dim + i]) * p2 + float(h4[hb + 3ul * p.dim + i]) * p3;
        float cb = float(bfloat(c));
        sq = fma(cb, cb, sq);
    }
    sq = simd_sum(sq);
    if (lane == 0u) sm[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sm[lane] : 0.0f);
        if (lane == 0u) sm[0] = metal::precise::rsqrt(tot / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    for (uint i = tid; i < p.dim; i += 256u) {
        float c = float(h4[hb + 0ul * p.dim + i]) * p0 + float(h4[hb + 1ul * p.dim + i]) * p1
                + float(h4[hb + 2ul * p.dim + i]) * p2 + float(h4[hb + 3ul * p.dim + i]) * p3;
        bfloat nb = bfloat(float(bfloat(c)) * inv);
        bfloat y = bfloat(float(norm_w[i]) * float(nb));
        out_f32[ulong(row) * p.dim + i] = float(y);
        if (p.out_f32 != 0u) out_bf16[ulong(row) * p.dim + i] = y;
    }
}

/* Ratio-2 / Ratio-1 KV Compressor + comp_norm + idx_wk + idx_k_norm + YaRN RoPE (TG = 2,592 B, GOLD!) */
struct Ds41CompFinP {
    uint ratio; uint comp_start; uint has_carry; uint n_out;
    uint do_ik; float rms_eps; uint pad0; uint pad1;
};

kernel void be_ds41_kv_compress_finalize(
    const device bfloat *ckv_in [[buffer(0)]],
    const device bfloat *cgate_in [[buffer(1)]],
    const device float *carry_ckv [[buffer(2)]],
    const device float *carry_cgate [[buffer(3)]],
    const device bfloat *comp_norm [[buffer(4)]],
    const device bfloat *idx_wk [[buffer(5)]],
    const device bfloat *idx_k_norm [[buffer(6)]],
    const device float *yarn_inv [[buffer(7)]],
    device bfloat *kv_pool_bf16 [[buffer(8)]],
    device bfloat *ik_pool_bf16 [[buffer(9)]],
    constant Ds41CompFinP &p [[buffer(10)]],
    uint o [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    if (o >= p.n_out) return;
    /* Even/odd split guarantees 100% stride-1 0-BC access across ALL stages (incl. RoPE pairs!) */
    threadgroup float s_kv_e[256]; /* 1,024 B (0 BC!) */
    threadgroup float s_kv_o[256]; /* 1,024 B (0 BC!) */
    threadgroup float s_ik_e[64];  /*   256 B (0 BC!) */
    threadgroup float s_ik_o[64];  /*   256 B (0 BC!) */
    threadgroup float s_w[8];      /*    32 B -> 2,592 B (GOLD, 0 BC!) */

    /* Each thread tid (0..255) owns pair (2*tid, 2*tid+1) */
    uint d0 = uint(tid) * 2u;
    float p_e = 0.0f, p_o = 0.0f;
    if (p.ratio == 2u) {
        float ka0, sa0, kb0, sb0, ka1, sa1, kb1, sb1;
        if (p.has_carry != 0u && o == 0u) {
            ka0 = float(bfloat(carry_ckv[d0]));      sa0 = float(bfloat(carry_cgate[d0]));
            kb0 = float(ckv_in[d0]);                 sb0 = float(cgate_in[d0]);
            ka1 = float(bfloat(carry_ckv[d0 + 1u])); sa1 = float(bfloat(carry_cgate[d0 + 1u]));
            kb1 = float(ckv_in[d0 + 1u]);            sb1 = float(cgate_in[d0 + 1u]);
        } else {
            uint ma = (p.has_carry != 0u) ? (2u * o - 1u) : (2u * o);
            uint mb = ma + 1u;
            ulong ba = ulong(ma) * 512ul + d0;
            ulong bb = ulong(mb) * 512ul + d0;
            ka0 = float(ckv_in[ba]);      sa0 = float(cgate_in[ba]);
            kb0 = float(ckv_in[bb]);      sb0 = float(cgate_in[bb]);
            ka1 = float(ckv_in[ba + 1u]); sa1 = float(cgate_in[ba + 1u]);
            kb1 = float(ckv_in[bb + 1u]); sb1 = float(cgate_in[bb + 1u]);
        }
        float mx0 = max(sa0, sb0);
        float ea0 = metal::precise::exp(sa0 - mx0), eb0 = metal::precise::exp(sb0 - mx0);
        p_e = float(bfloat((ka0 * ea0 + kb0 * eb0) / (ea0 + eb0)));
        float mx1 = max(sa1, sb1);
        float ea1 = metal::precise::exp(sa1 - mx1), eb1 = metal::precise::exp(sb1 - mx1);
        p_o = float(bfloat((ka1 * ea1 + kb1 * eb1) / (ea1 + eb1)));
    } else {
        ulong bo = ulong(o) * 512ul + d0;
        p_e = float(ckv_in[bo]);
        p_o = float(ckv_in[bo + 1u]);
    }
    s_kv_e[tid] = p_e;
    s_kv_o[tid] = p_o;
    float sq = simd_sum(fma(p_e, p_e, p_o * p_o));
    if (lane == 0u) s_w[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? s_w[lane] : 0.0f);
        if (lane == 0u) s_w[0] = metal::precise::rsqrt(tot / 512.0f + p.rms_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_kv = s_w[0];
    s_kv_e[tid] = float(bfloat(p_e * inv_kv * float(comp_norm[d0])));
    s_kv_o[tid] = float(bfloat(p_o * inv_kv * float(comp_norm[d0 + 1u])));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.do_ik != 0u) {
        for (uint h = sg; h < 128u; h += 8u) {
            const device bfloat *wr = idx_wk + ulong(h) * 512ul;
            float acc = 0.0f;
            for (uint k = lane; k < 256u; k += 32u) {
                acc = fma(s_kv_e[k], float(wr[k * 2u]), fma(s_kv_o[k], float(wr[k * 2u + 1u]), acc));
            }
            acc = simd_sum(acc);
            if (lane == 0u) {
                float rv = float(bfloat(acc));
                if ((h & 1u) == 0u) s_ik_e[h >> 1u] = rv;
                else                s_ik_o[h >> 1u] = rv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ie = (tid < 64u) ? s_ik_e[tid] : 0.0f;
        float io = (tid < 64u) ? s_ik_o[tid] : 0.0f;
        float sq_ik = simd_sum(fma(ie, ie, io * io));
        if (lane == 0u) s_w[sg] = sq_ik;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < 2u) ? s_w[lane] : 0.0f);
            if (lane == 0u) s_w[0] = metal::precise::rsqrt(tot / 128.0f + p.rms_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 64u) {
            float inv_ik = s_w[0];
            s_ik_e[tid] = float(bfloat(ie * inv_ik * float(idx_k_norm[d0])));
            s_ik_o[tid] = float(bfloat(io * inv_ik * float(idx_k_norm[d0 + 1u])));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < 32u) {
        float rope_pos = float((p.comp_start + o) * p.ratio);
        float ang = rope_pos * yarn_inv[tid];
        float cs = metal::precise::cos(ang), sn = metal::precise::sin(ang);
        uint kp = 224u + uint(tid);
        float a = s_kv_e[kp], b = s_kv_o[kp];
        s_kv_e[kp] = a * cs - b * sn;
        s_kv_o[kp] = a * sn + b * cs;
        if (p.do_ik != 0u) {
            uint ip = 32u + uint(tid);
            float ia = s_ik_e[ip], ib = s_ik_o[ip];
            s_ik_e[ip] = ia * cs - ib * sn;
            s_ik_o[ip] = ia * sn + ib * cs;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong dst_o = ulong(p.comp_start + o);
    *(device bfloat2 *)(kv_pool_bf16 + dst_o * 512ul + d0) = bfloat2(bfloat(s_kv_e[tid]), bfloat(s_kv_o[tid]));
    if (p.do_ik != 0u && tid < 64u) {
        *(device bfloat2 *)(ik_pool_bf16 + dst_o * 128ul + d0) = bfloat2(bfloat(s_ik_e[tid]), bfloat(s_ik_o[tid]));
    }
}

kernel void be_ds41_swiglu_clamp10_f32(
    const device float *g [[buffer(0)]],
    const device float *u [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant uint &n [[buffer(3)]],
    constant float &lim [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < n) out[gid] = ds41_clamped_swiglu(g[gid], u[gid], lim);
}

kernel void be_ds41_add_f32_to_bf16(
    const device float *a [[buffer(0)]],
    const device float *b [[buffer(1)]],
    device bfloat *out [[buffer(2)]],
    constant uint &n [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < n) out[gid] = bfloat(a[gid] + b[gid]);
}

/* Wave 26E: Safe RNE F32 -> BF16 bit-pack helper (0 AGX_G17S hazard!) */
static inline ushort ds41_f32_to_bf16_u16(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return ushort((u >> 16u) | 0x0040u);
    return ushort((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}

/* Wave 26E: Vectorized Top-K Route Sum + Optional Shared Add -> BF16 (0 B TG GOLD, 0 AGX_G17S hazard!)
 *   Grid: (ceil(D/512), M, 1), Group: (128, 1, 1) -> reduces [M, top_k, D] in L2 in ~4 us! */
struct Ds41SumTopkP { uint M; uint D; uint top_k; uint has_sh; };
kernel void be_ds41_moe_sum_topk_bf16(
    const device float *route_dn [[buffer(0)]],
    const device float *sh_out [[buffer(1)]],
    device ushort *out_bf16 [[buffer(2)]],
    constant Ds41SumTopkP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint col = (tgid.x * 128u + tid) * 4u;
    const uint m = tgid.y;
    if (m >= p.M || col >= p.D) return;
    float4 acc = (p.has_sh != 0u) ? *(const device float4 *)(sh_out + ulong(m) * p.D + col) : float4(0.0f);
    const ulong base_r = ulong(m) * p.top_k;
    for (uint k = 0u; k < p.top_k; ++k) {
        acc += *(const device float4 *)(route_dn + (base_r + k) * p.D + col);
    }
    *(device ushort4 *)(out_bf16 + ulong(m) * p.D + col) =
        ushort4(ds41_f32_to_bf16_u16(acc.x), ds41_f32_to_bf16_u16(acc.y),
                ds41_f32_to_bf16_u16(acc.z), ds41_f32_to_bf16_u16(acc.w));
}

/* Capture 4-stream mean tap into 128-slot circular ring for DSpark (0 B TG, GOLD!) */
kernel void be_ds41_capture_mean_tap(
    const device bfloat *h4 [[buffer(0)]],
    device bfloat *taps_ring [[buffer(1)]], /* [128, 3, D] */
    constant uint4 &p [[buffer(2)]],        /* (M, D, start_pos, tap_idx) */
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x, m = gid.y;
    if (d >= p.y || m >= p.x) return;
    if (m + 128u < p.x) return; /* only the newest 128 rows: older ones share their slot */
    ulong hb = ulong(m) * 4ul * p.y + d;
    float mean = 0.25f * (float(h4[hb + 0ul * p.y]) + float(h4[hb + 1ul * p.y])
                        + float(h4[hb + 2ul * p.y]) + float(h4[hb + 3ul * p.y]));
    uint slot = (p.z + m) & 127u;
    taps_ring[(ulong(slot) * 3ul + p.w) * p.y + d] = bfloat(mean);
}

/* Vectorized float4 Grouped MoE Prefill Weighted Scatter + Shared Add -> BF16 (0 B TG, GOLD!) */
kernel void be_ds41_moe_prefill_scatter_add(
    const device float *sorted_dn [[buffer(0)]], /* [routes, D] */
    const device int *sorted_route [[buffer(1)]],/* [routes] -> inverse map m*topk+slot -> sorted_pos */
    const device float *route_w [[buffer(2)]],   /* [routes] */
    const device float *shared_f32 [[buffer(3)]],/* [M, D] */
    device bfloat *out_bf16 [[buffer(4)]],       /* [M, D] */
    constant uint4 &p [[buffer(5)]],             /* (M, D, topk, has_shared) */
    uint2 gid [[thread_position_in_grid]])
{
    uint d4 = gid.x * 4u, m = gid.y;
    if (d4 >= p.y || m >= p.x) return;
    float4 acc = (p.w != 0u) ? *(const device float4 *)(shared_f32 + ulong(m) * p.y + d4) : float4(0.0f);
    for (uint s = 0u; s < p.z; ++s) {
        uint r = m * p.z + s;
        int sp = sorted_route[r];
        if (sp >= 0) {
            float4 dn4 = *(const device float4 *)(sorted_dn + ulong(sp) * p.y + d4);
            acc = fma(float4(route_w[r]), dn4, acc);
        }
    }
    *(device bfloat4 *)(out_bf16 + ulong(m) * p.y + d4) = bfloat4(acc);
}

/* F32 -> sorted BF16 gather via route perm (perm[r] / topk -> m) for FP4 prefill (0 B TG, GOLD!) */
kernel void be_ds41_moe_pf_gather_f32_to_bf16(
    const device float *x_f32 [[buffer(0)]],
    const device int *perm [[buffer(1)]],
    device bfloat *x_sorted [[buffer(2)]],
    constant uint4 &p [[buffer(3)]], /* (routes, K, topk, in_rows) */
    uint2 gid [[thread_position_in_grid]])
{
    uint k = gid.x, r = gid.y;
    if (k >= p.y || r >= p.x) return;
    int pr = perm[r];
    uint m = (pr >= 0) ? min(uint(pr) / max(p.z, 1u), p.w - 1u) : 0u;
    x_sorted[ulong(r) * p.y + k] = bfloat(x_f32[ulong(m) * p.y + k]);
}

/* ============================================================================
 * 3m. Wave 23A Extreme Roofline Kernels (ALL GOLD, 0 BC, 0 Alloca, 0-ULP M1==M8!)
 * ============================================================================ */

/* Branchless 2-at-a-time exact FP8 E4M3FN -> half2 (bit-exact across all 256 byte values!) */
inline half2 ds41_mx8_lo(uint w) {
    uint v = w & 0x007f007fu;
    uint nan_m = (v + 0x00010001u) & 0x00800080u;
    uint keep = ~(nan_m - (nan_m >> 7u));
    v &= keep;
    uint sgn = (w & 0x00800080u) & ~nan_m;
    uint u = (v << 7u) | (sgn << 8u);
    return as_type<half2>(u) * half2(256.0h);
}

inline half2 ds41_mx8_hi(uint w) {
    uint v = w & 0x7f007f00u;
    uint nan_m = (v + 0x01000100u) & 0x80008000u;
    uint keep = ~(nan_m - (nan_m >> 7u));
    v &= keep;
    uint sgn = (w & 0x80008000u) & ~nan_m;
    uint u = (v >> 1u) | sgn;
    return as_type<half2>(u) * half2(256.0h);
}

inline float4 ds41_mx8_decode4_f32(uint w) {
    half2 lo = ds41_mx8_lo(w);
    half2 hi = ds41_mx8_hi(w);
    return float4(float(lo.x), float(hi.x), float(lo.y), float(hi.y));
}

/* Exact UE8M0 * 256.0f with P0 s >= 247 saturation guard (never wraps sign bit / exponent!) */
inline float ds41_ue8m0_x256(uint8_t s) {
    if (s == 255u) return 0.0f;
    if (s == 0u) return as_type<float>(0x04000000u); /* 2^-127 * 2^8 = 2^-119 */
    if (s >= 247u) return as_type<float>(uint(s) << 23u) * 256.0f;
    return as_type<float>((uint(s) + 8u) << 23u);
}

inline half2 ds41_mx8_lo_raw(uint w) {
    uint v = w & 0x007f007fu;
    uint nan_m = (v + 0x00010001u) & 0x00800080u;
    uint keep = ~(nan_m - (nan_m >> 7u));
    v &= keep;
    uint sgn = (w & 0x00800080u) & ~nan_m;
    return as_type<half2>((v << 7u) | (sgn << 8u));
}

inline half2 ds41_mx8_hi_raw(uint w) {
    uint v = w & 0x7f007f00u;
    uint nan_m = (v + 0x01000100u) & 0x80008000u;
    uint keep = ~(nan_m - (nan_m >> 7u));
    v &= keep;
    uint sgn = (w & 0x80008000u) & ~nan_m;
    return as_type<half2>((v >> 1u) | sgn);
}

inline float4 ds41_mx8_decode4_raw(uint w) {
    half2 lo = ds41_mx8_lo_raw(w);
    half2 hi = ds41_mx8_hi_raw(w);
    return float4(float(lo.x), float(hi.x), float(lo.y), float(hi.y));
}

/* (1) Zero-host-sync DSA direct top-k index fill when pool_rows <= idx_topk (0 B TG, GOLD!) */
struct Ds41FillCiP { uint M; uint picks; uint pool_rows; uint start_pos; uint ratio; uint pad0; };

kernel void be_ds41_dsa_fill_direct_ci(
    device int *ci [[buffer(0)]],
    constant Ds41FillCiP &p [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint k = gid.x, m = gid.y;
    if (k >= p.picks || m >= p.M) return;
    uint vis = (p.start_pos + m + 1u) / max(p.ratio, 1u);
    if (p.pad0 != 0u && vis > p.picks) return;
    uint lim = min(vis, p.pool_rows);
    ci[ulong(m) * p.picks + k] = (k < lim) ? int(k) : -1;
}

/* (2) Zero-copy 2*SWA+32 linear SWA slab append & lazy compaction (0 copies/step, O(1) CPU rollback!) */
kernel void be_ds41_swa_commit_linear(
    const device uint4 *kv_bf16 [[buffer(0)]],
    device uint4 *swa_slab [[buffer(1)]],
    constant uint4 &p [[buffer(2)]], /* (M, dst_head, HD, 0) */
    uint2 gid [[thread_position_in_grid]])
{
    uint n_u4 = p.z >> 3u;
    uint c = gid.x, m = gid.y;
    if (c >= n_u4 || m >= p.x) return;
    swa_slab[ulong(p.y + m) * n_u4 + c] = kv_bf16[ulong(m) * n_u4 + c];
}

kernel void be_ds41_swa_compact_linear(
    device uint4 *swa_slab [[buffer(0)]],
    constant uint4 &p [[buffer(1)]], /* (SWA, src_start, HD, 0) */
    uint2 gid [[thread_position_in_grid]])
{
    uint n_u4 = p.z >> 3u;
    uint c = gid.x, r = gid.y;
    if (c >= n_u4 || r >= p.x) return;
    swa_slab[ulong(r) * n_u4 + c] = swa_slab[ulong(p.y + r) * n_u4 + c];
}

/* Prefill stage from linear SWA slab [0..head-1] + kv_bf16[0..M-1] -> raw_cat (0 B TG, GOLD!) */
kernel void be_ds41_swa_stage_linear(
    const device uint4 *kv_bf16 [[buffer(0)]],
    const device uint4 *swa_slab [[buffer(1)]],
    device uint4 *raw_cat [[buffer(2)]],
    constant uint4 &p [[buffer(3)]], /* (M, hist_cnt, hist_start, HD) */
    uint2 gid [[thread_position_in_grid]])
{
    uint n_u4 = p.w >> 3u;
    uint c = gid.x, r = gid.y;
    if (c >= n_u4) return;
    if (r < p.y) {
        raw_cat[ulong(r) * n_u4 + c] = swa_slab[ulong(p.z + r) * n_u4 + c];
    } else if (r < p.y + p.x) {
        raw_cat[ulong(r) * n_u4 + c] = kv_bf16[ulong(r - p.y) * n_u4 + c];
    }
}

/* Prefill tail reset into linear SWA slab [0..keep-1] from raw_cat[total-keep..total-1] (0 B TG, GOLD!) */
kernel void be_ds41_swa_reset_linear_from_cat(
    const device uint4 *raw_cat [[buffer(0)]],
    device uint4 *swa_slab [[buffer(1)]],
    constant uint4 &p [[buffer(2)]], /* (keep, src_off, HD, 0) */
    uint2 gid [[thread_position_in_grid]])
{
    uint n_u4 = p.z >> 3u;
    uint c = gid.x, r = gid.y;
    if (c >= n_u4 || r >= p.x) return;
    swa_slab[ulong(r) * n_u4 + c] = raw_cat[ulong(p.y + r) * n_u4 + c];
}

/* (3) Zero-host-sync GPU transposes for grouped wo_a fallback / EXL3 / non-MXFP8 (0 B TG, GOLD!) */
struct Ds41OTrP { uint M; uint o_grp; uint dim; uint pad0; };

kernel void be_ds41_o_group_transpose_in_bf16_to_f32(
    const device bfloat *src [[buffer(0)]], /* [M, o_grp, dim] */
    device float *dst [[buffer(1)]],        /* [o_grp, M, dim] */
    constant Ds41OTrP &p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint j4 = gid.x * 4u, m = gid.y, g = gid.z;
    if (j4 >= p.dim || m >= p.M || g >= p.o_grp) return;
    const device bfloat *sp = src + (ulong(m) * p.o_grp + g) * p.dim + j4;
    device float4 *dp = reinterpret_cast<device float4 *>(dst + (ulong(g) * p.M + m) * p.dim + j4);
    *dp = float4(float(sp[0]), float(sp[1]), float(sp[2]), float(sp[3]));
}

kernel void be_ds41_o_group_transpose_out_f32(
    const device float *src [[buffer(0)]],  /* [o_grp, M, dim] */
    device float *dst [[buffer(1)]],        /* [M, o_grp, dim] */
    constant Ds41OTrP &p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint j4 = gid.x * 4u, m = gid.y, g = gid.z;
    if (j4 >= p.dim || m >= p.M || g >= p.o_grp) return;
    const device float4 *sp = reinterpret_cast<const device float4 *>(src + (ulong(g) * p.M + m) * p.dim + j4);
    device float4 *dp = reinterpret_cast<device float4 *>(dst + (ulong(m) * p.o_grp + g) * p.dim + j4);
    *dp = *sp;
}

/* (4) Zero-host-sync GPU MoE Route Counting Sort + Indirect Dispatch Args (TG = 4,104 B, GOLD 0 BC!) */
struct Ds41SortRoutesP { uint routes; uint n_exp; uint I; uint D; };

kernel void be_ds41_moe_sort_routes(
    const device int *rids [[buffer(0)]],
    device int *offsets [[buffer(1)]],
    device int *perm [[buffer(2)]],
    device int *sids [[buffer(3)]],
    device int *inv [[buffer(4)]],
    device uint *ind_args [[buffer(5)]], /* 8 x uint3 = 24 uints: bm32/64 bn64 + bm16/64 bn32 */
    constant Ds41SortRoutesP &p [[buffer(6)]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup atomic_uint cnt_tg[513]; /* 2,052 B (0 BC!) */
    threadgroup atomic_uint cur_tg[513]; /* 2,052 B (0 BC!) -> 4,104 B (GOLD!) */

    for (uint e = uint(tid); e <= p.n_exp; e += 256u) {
        atomic_store_explicit(&cnt_tg[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = uint(tid); r < p.routes; r += 256u) {
        int e = rids[r];
        if (e >= 0 && uint(e) < p.n_exp) {
            atomic_fetch_add_explicit(&cnt_tg[uint(e)], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint acc = 0u, t16 = 0u, t32 = 0u, t64 = 0u;
        for (uint e = 0u; e < p.n_exp; ++e) {
            uint c = atomic_load_explicit(&cnt_tg[e], memory_order_relaxed);
            offsets[e] = int(acc);
            atomic_store_explicit(&cur_tg[e], acc, memory_order_relaxed);
            t16 += (c + 15u) >> 4u;
            t32 += (c + 31u) >> 5u;
            t64 += (c + 63u) >> 6u;
            acc += c;
        }
        offsets[p.n_exp] = int(acc);
        uint gu64 = (p.I + 63u) >> 6u, dn64 = (p.D + 63u) >> 6u;
        uint gu32 = (p.I + 31u) >> 5u, dn32 = (p.D + 31u) >> 5u;
        uint gu128 = (p.I + 127u) >> 7u, dn128 = (p.D + 127u) >> 7u;
        ind_args[0]  = gu64;  ind_args[1]  = max(t32, 1u); ind_args[2]  = 1u;
        ind_args[3]  = dn64;  ind_args[4]  = max(t32, 1u); ind_args[5]  = 1u;
        ind_args[6]  = gu64;  ind_args[7]  = max(t64, 1u); ind_args[8]  = 1u;
        ind_args[9]  = dn64;  ind_args[10] = max(t64, 1u); ind_args[11] = 1u;
        ind_args[12] = gu32;  ind_args[13] = max(t16, 1u); ind_args[14] = 1u;
        ind_args[15] = dn32;  ind_args[16] = max(t16, 1u); ind_args[17] = 1u;
        ind_args[18] = gu32;  ind_args[19] = max(t64, 1u); ind_args[20] = 1u;
        ind_args[21] = dn32;  ind_args[22] = max(t64, 1u); ind_args[23] = 1u;
        ind_args[24] = gu64;  ind_args[25] = max(t16, 1u); ind_args[26] = 1u;
        ind_args[27] = dn64;  ind_args[28] = max(t16, 1u); ind_args[29] = 1u;
        ind_args[30] = gu128; ind_args[31] = max(t64, 1u); ind_args[32] = 1u;
        ind_args[33] = dn128; ind_args[34] = max(t64, 1u); ind_args[35] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = uint(tid); r < p.routes; r += 256u) {
        int e = rids[r];
        if (e >= 0 && uint(e) < p.n_exp) {
            uint dst = atomic_fetch_add_explicit(&cur_tg[uint(e)], 1u, memory_order_relaxed);
            perm[dst] = int(r);
            sids[dst] = e;
            inv[r] = int(dst);
        } else {
            inv[r] = -1;
        }
    }
}

/* (5a) Wave 26E Vectorized Multi-Row mHC Up-Mix + Parallel Pre-Collapse + sq_c (80 TGs at M=1!)
 *      Grid: [D/64, ceil(M/8), 1], Group: [128, 1, 1], 5,056 B TG (GOLD, 0 BC, 0-ULP M1==M8==M512!)
 *      Computes collapsed[row, D] & partial[..., 25]=sq_c across 80 TGs -> cuts Sinkhorn DRAM 8x! */
kernel void be_ds41_hc_up_mix_fast(
    const device bfloat *x [[buffer(0)]],
    const device bfloat *branch [[buffer(1)]],
    const device float *post [[buffer(2)]],
    const device float *comb [[buffer(3)]],
    device bfloat *xout [[buffer(4)]],
    const device float *fn [[buffer(5)]],
    device float *partial [[buffer(6)]],
    constant Ds41HcMixP &p [[buffer(7)]],
    const device float *pre_in [[buffer(8)]],
    device ushort *collapsed [[buffer(9)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    #pragma clang fp contract(off)
    constexpr uint HC = 4u, MIX = 24u, NV = 26u;
    threadgroup float red[8][25][5]; /* 4,000 B (stride-5 -> 1-way 0 BC) */
    threadgroup float2 s_col[4][33]; /* 1,056 B (stride-33 -> 0 BC) -> Total 5,056 B GOLD! */

    const uint g = gid.x;
    const uint row0 = gid.y * 8u;
    if (g >= p.groups || row0 >= p.rows) return;
    const uint n_r = min(8u, p.rows - row0);
    const uint h = uint(sg);              /* 0..3 stream (1 SG per stream!) */
    const uint j2 = g * 64u + uint(lane) * 2u; /* 64 elements/group -> 80 groups at D=5120! */
    const uint d = p.dim;
    const ulong width = ulong(HC) * d;

    if (n_r == 1u) {
        ulong at = (ulong(row0) * HC + h) * d + j2;
        float2 v;
        if (p.expand != 0u) {
            ulong rb = ulong(row0) * HC;
            float2 a = float2(comb[(rb + 0ul) * HC + h]) * float2(*(const device bfloat2 *)(x + (rb + 0ul) * d + j2));
            a = fma(float2(comb[(rb + 1ul) * HC + h]), float2(*(const device bfloat2 *)(x + (rb + 1ul) * d + j2)), a);
            a = fma(float2(comb[(rb + 2ul) * HC + h]), float2(*(const device bfloat2 *)(x + (rb + 2ul) * d + j2)), a);
            a = fma(float2(comb[(rb + 3ul) * HC + h]), float2(*(const device bfloat2 *)(x + (rb + 3ul) * d + j2)), a);
            bfloat2 bv = *(const device bfloat2 *)(branch + ulong(row0) * d + j2);
            a += float2(post[rb + h]) * float2(bv);
            bfloat2 ov = bfloat2(a);
            *(device bfloat2 *)(xout + at) = ov;
            v = float2(ov);
        } else {
            v = float2(*(const device bfloat2 *)(x + at));
        }
        float sq = simd_sum(dot(v, v));
        if (lane == 0u) red[0][MIX][sg] = sq;
        s_col[h][lane] = v * pre_in[ulong(row0) * HC + h];
        const device float *f_base = fn + ulong(h) * d + j2;
        for (uint m = 0u; m < MIX; m += 4u) {
            float2 fm0 = *(const device float2 *)(f_base + ulong(m + 0u) * width);
            float2 fm1 = *(const device float2 *)(f_base + ulong(m + 1u) * width);
            float2 fm2 = *(const device float2 *)(f_base + ulong(m + 2u) * width);
            float2 fm3 = *(const device float2 *)(f_base + ulong(m + 3u) * width);
            float s0 = simd_sum(dot(v, fm0));
            float s1 = simd_sum(dot(v, fm1));
            float s2 = simd_sum(dot(v, fm2));
            float s3 = simd_sum(dot(v, fm3));
            if (lane == 0u) {
                red[0][m + 0u][sg] = s0; red[0][m + 1u][sg] = s1;
                red[0][m + 2u][sg] = s2; red[0][m + 3u][sg] = s3;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float2 cv = ((s_col[0][lane] + s_col[1][lane]) + s_col[2][lane]) + s_col[3][lane];
            ushort c0 = ds41_f32_to_bf16_u16(cv.x), c1 = ds41_f32_to_bf16_u16(cv.y);
            *(device ushort2 *)(collapsed + ulong(row0) * d + j2) = ushort2(c0, c1);
            float cf0 = as_type<float>(uint(c0) << 16u);
            float cf1 = as_type<float>(uint(c1) << 16u);
            float sq_c = simd_sum(fma(cf0, cf0, cf1 * cf1));
            if (uint(lane) <= MIX) {
                float s = (red[0][lane][0] + red[0][lane][1]) + (red[0][lane][2] + red[0][lane][3]);
                partial[(ulong(row0) * p.groups + g) * NV + uint(lane)] = s;
            } else if (uint(lane) == MIX + 1u) {
                partial[(ulong(row0) * p.groups + g) * NV + (MIX + 1u)] = sq_c;
            }
        }
        return;
    }

    float2 v0(0.0f), v1(0.0f), v2(0.0f), v3(0.0f);
    float2 v4(0.0f), v5(0.0f), v6(0.0f), v7(0.0f);

    #define DS_HC_LOAD_ROW(IDX, VOUT) do { \
        if ((IDX) < n_r) { \
            uint r_abs = row0 + (IDX); \
            ulong at = (ulong(r_abs) * HC + h) * d + j2; \
            if (p.expand != 0u) { \
                ulong rb = ulong(r_abs) * HC; \
                float2 a = float2(comb[(rb + 0ul) * HC + h]) * float2(*(const device bfloat2 *)(x + (rb + 0ul) * d + j2)); \
                a = fma(float2(comb[(rb + 1ul) * HC + h]), float2(*(const device bfloat2 *)(x + (rb + 1ul) * d + j2)), a); \
                a = fma(float2(comb[(rb + 2ul) * HC + h]), float2(*(const device bfloat2 *)(x + (rb + 2ul) * d + j2)), a); \
                a = fma(float2(comb[(rb + 3ul) * HC + h]), float2(*(const device bfloat2 *)(x + (rb + 3ul) * d + j2)), a); \
                bfloat2 bv = *(const device bfloat2 *)(branch + ulong(r_abs) * d + j2); \
                a += float2(post[rb + h]) * float2(bv); \
                bfloat2 ov = bfloat2(a); \
                *(device bfloat2 *)(xout + at) = ov; \
                (VOUT) = float2(ov); \
            } else { \
                bfloat2 xv = *(const device bfloat2 *)(x + at); \
                (VOUT) = float2(xv); \
            } \
            float sq = simd_sum(dot((VOUT), (VOUT))); \
            if (lane == 0u) red[(IDX)][MIX][sg] = sq; \
        } \
    } while (0)
    DS_HC_LOAD_ROW(0u, v0); DS_HC_LOAD_ROW(1u, v1); DS_HC_LOAD_ROW(2u, v2); DS_HC_LOAD_ROW(3u, v3);
    DS_HC_LOAD_ROW(4u, v4); DS_HC_LOAD_ROW(5u, v5); DS_HC_LOAD_ROW(6u, v6); DS_HC_LOAD_ROW(7u, v7);
    #undef DS_HC_LOAD_ROW

    const device float *f_base = fn + ulong(h) * d + j2;
    for (uint m = 0u; m < MIX; ++m) {
        float2 fm = *(const device float2 *)(f_base + ulong(m) * width);
        #define DS_HC_DOT(IDX, V) do { \
            if ((IDX) < n_r) { \
                float s = simd_sum(dot((V), fm)); \
                if (lane == 0u) red[(IDX)][m][sg] = s; \
            } \
        } while (0)
        DS_HC_DOT(0u, v0); DS_HC_DOT(1u, v1); DS_HC_DOT(2u, v2); DS_HC_DOT(3u, v3);
        DS_HC_DOT(4u, v4); DS_HC_DOT(5u, v5); DS_HC_DOT(6u, v6); DS_HC_DOT(7u, v7);
        #undef DS_HC_DOT
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* 4 SGs x 2 passes = 8 rows, lane 0..24 = mix/sq index */
    for (uint pass = 0u; pass < 2u; ++pass) {
        uint ri = pass * 4u + uint(sg);
        if (ri < n_r && uint(lane) <= MIX) {
            float s = (red[ri][lane][0] + red[ri][lane][1]) + (red[ri][lane][2] + red[ri][lane][3]);
            partial[(ulong(row0 + ri) * p.groups + g) * NV + uint(lane)] = s;
        }
    }

    /* Emit collapsed[row, j2..j2+1] + partial[..., 25]=sq_c for each row in the tile */
    #define DS_HC_COLL_ROW(IDX, V) do { \
        if ((IDX) < n_r) { \
            uint r_abs = row0 + (IDX); \
            s_col[h][lane] = (V) * pre_in[ulong(r_abs) * HC + h]; \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            if (sg == 0u) { \
                float2 cv = ((s_col[0][lane] + s_col[1][lane]) + s_col[2][lane]) + s_col[3][lane]; \
                ushort c0 = ds41_f32_to_bf16_u16(cv.x), c1 = ds41_f32_to_bf16_u16(cv.y); \
                *(device ushort2 *)(collapsed + ulong(r_abs) * d + j2) = ushort2(c0, c1); \
                float cf0 = as_type<float>(uint(c0) << 16u); \
                float cf1 = as_type<float>(uint(c1) << 16u); \
                float sq_c = simd_sum(fma(cf0, cf0, cf1 * cf1)); \
                if (lane == 0u) partial[(ulong(r_abs) * p.groups + g) * NV + (MIX + 1u)] = sq_c; \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        } \
    } while (0)
    DS_HC_COLL_ROW(0u, v0); DS_HC_COLL_ROW(1u, v1); DS_HC_COLL_ROW(2u, v2); DS_HC_COLL_ROW(3u, v3);
    DS_HC_COLL_ROW(4u, v4); DS_HC_COLL_ROW(5u, v5); DS_HC_COLL_ROW(6u, v6); DS_HC_COLL_ROW(7u, v7);
    #undef DS_HC_COLL_ROW
}

/* (5b) Prefill BM=32 mHC Up-Mix + Batched Collapse (4x less fn DRAM, 4,224 B GOLD, 0 BC, 0-ULP exact!)
 *      Grid: [D/64, ceil(M/32), 1], Group: [128, 1, 1] (32 bfloat2 rows in 32 regs, union TG = 4,224 B!) */
union alignas(16) Ds41HcPfTg {
    float2 s_col[4][4][33]; /* 4,224 B (4 rows batched per barrier -> 8 barriers total!) */
    float  red[4][32][5];   /* 2,560 B (4 mix cols batched per barrier -> 6 barriers total!) */
};

kernel void be_ds41_hc_up_mix_prefill(
    const device bfloat *x [[buffer(0)]],
    const device bfloat *branch [[buffer(1)]],
    const device float *post [[buffer(2)]],
    const device float *comb [[buffer(3)]],
    device bfloat *xout [[buffer(4)]],
    const device float *fn [[buffer(5)]],
    device float *partial [[buffer(6)]],
    constant Ds41HcMixP &p [[buffer(7)]],
    const device float *pre_in [[buffer(8)]],
    device ushort *collapsed [[buffer(9)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    #pragma clang fp contract(off)
    constexpr uint HC = 4u, MIX = 24u, NV = 26u;
    threadgroup Ds41HcPfTg tg; /* 4,224 B (GOLD 4 TGs/core, 0 BC!) */

    const uint g = gid.x;
    const uint row0 = gid.y * 32u;
    if (g >= p.groups || row0 >= p.rows) return;
    const uint n_r = min(32u, p.rows - row0);
    const uint h = uint(sg);
    const uint j2 = g * 64u + uint(lane) * 2u;
    const uint d = p.dim;
    const ulong width = ulong(HC) * d;

    /* Hold all 32 rows as bfloat2 in 32 scalar registers (0 spill, 0-ULP bit-exact!) */
    bfloat2 vr0(0.0bf), vr1(0.0bf), vr2(0.0bf), vr3(0.0bf), vr4(0.0bf), vr5(0.0bf), vr6(0.0bf), vr7(0.0bf);
    bfloat2 vr8(0.0bf), vr9(0.0bf), vr10(0.0bf), vr11(0.0bf), vr12(0.0bf), vr13(0.0bf), vr14(0.0bf), vr15(0.0bf);
    bfloat2 vr16(0.0bf), vr17(0.0bf), vr18(0.0bf), vr19(0.0bf), vr20(0.0bf), vr21(0.0bf), vr22(0.0bf), vr23(0.0bf);
    bfloat2 vr24(0.0bf), vr25(0.0bf), vr26(0.0bf), vr27(0.0bf), vr28(0.0bf), vr29(0.0bf), vr30(0.0bf), vr31(0.0bf);

    #define DS_PF_LOAD4(B, A0, A1, A2, A3) do { \
        for (uint _k = 0u; _k < 4u; ++_k) { \
            uint _idx = (B) + _k; \
            if (_idx < n_r) { \
                uint _r = row0 + _idx; \
                ulong _at = (ulong(_r) * HC + h) * d + j2; \
                bfloat2 _ov; \
                if (p.expand != 0u) { \
                    ulong _rb = ulong(_r) * HC; \
                    float2 _a = float2(comb[(_rb + 0ul) * HC + h]) * float2(*(const device bfloat2 *)(x + (_rb + 0ul) * d + j2)); \
                    _a = fma(float2(comb[(_rb + 1ul) * HC + h]), float2(*(const device bfloat2 *)(x + (_rb + 1ul) * d + j2)), _a); \
                    _a = fma(float2(comb[(_rb + 2ul) * HC + h]), float2(*(const device bfloat2 *)(x + (_rb + 2ul) * d + j2)), _a); \
                    _a = fma(float2(comb[(_rb + 3ul) * HC + h]), float2(*(const device bfloat2 *)(x + (_rb + 3ul) * d + j2)), _a); \
                    _a += float2(post[_rb + h]) * float2(*(const device bfloat2 *)(branch + ulong(_r) * d + j2)); \
                    _ov = bfloat2(_a); \
                    *(device bfloat2 *)(xout + _at) = _ov; \
                } else { \
                    _ov = *(const device bfloat2 *)(x + _at); \
                } \
                if (_k == 0u) (A0) = _ov; else if (_k == 1u) (A1) = _ov; else if (_k == 2u) (A2) = _ov; else (A3) = _ov; \
                float2 _fv = float2(_ov); \
                tg.s_col[_k][h][lane] = _fv * pre_in[ulong(_r) * HC + h]; \
            } \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        if ((B) + uint(sg) < n_r) { \
            uint _r = row0 + (B) + uint(sg); \
            float2 _cv = ((tg.s_col[sg][0][lane] + tg.s_col[sg][1][lane]) + tg.s_col[sg][2][lane]) + tg.s_col[sg][3][lane]; \
            ushort _c0 = ds41_f32_to_bf16_u16(_cv.x), _c1 = ds41_f32_to_bf16_u16(_cv.y); \
            *(device ushort2 *)(collapsed + ulong(_r) * d + j2) = ushort2(_c0, _c1); \
            float _cf0 = as_type<float>(uint(_c0) << 16u), _cf1 = as_type<float>(uint(_c1) << 16u); \
            float _sqc = simd_sum(fma(_cf0, _cf0, _cf1 * _cf1)); \
            if (lane == 0u) partial[(ulong(_r) * p.groups + g) * NV + (MIX + 1u)] = _sqc; \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } while (0)
    DS_PF_LOAD4(0u,  vr0,  vr1,  vr2,  vr3);
    DS_PF_LOAD4(4u,  vr4,  vr5,  vr6,  vr7);
    DS_PF_LOAD4(8u,  vr8,  vr9,  vr10, vr11);
    DS_PF_LOAD4(12u, vr12, vr13, vr14, vr15);
    DS_PF_LOAD4(16u, vr16, vr17, vr18, vr19);
    DS_PF_LOAD4(20u, vr20, vr21, vr22, vr23);
    DS_PF_LOAD4(24u, vr24, vr25, vr26, vr27);
    DS_PF_LOAD4(28u, vr28, vr29, vr30, vr31);
    #undef DS_PF_LOAD4

    /* Emit sq (col MIX=24) for all 32 rows in 1 barrier */
    #define DS_PF_SQ(IDX, V) do { \
        if ((IDX) < n_r) { \
            float2 _f = float2((V)); \
            float _s = simd_sum(dot(_f, _f)); \
            if (lane == 0u) tg.red[0][(IDX)][sg] = _s; \
        } \
    } while (0)
    DS_PF_SQ(0u, vr0); DS_PF_SQ(1u, vr1); DS_PF_SQ(2u, vr2); DS_PF_SQ(3u, vr3);
    DS_PF_SQ(4u, vr4); DS_PF_SQ(5u, vr5); DS_PF_SQ(6u, vr6); DS_PF_SQ(7u, vr7);
    DS_PF_SQ(8u, vr8); DS_PF_SQ(9u, vr9); DS_PF_SQ(10u, vr10); DS_PF_SQ(11u, vr11);
    DS_PF_SQ(12u, vr12); DS_PF_SQ(13u, vr13); DS_PF_SQ(14u, vr14); DS_PF_SQ(15u, vr15);
    DS_PF_SQ(16u, vr16); DS_PF_SQ(17u, vr17); DS_PF_SQ(18u, vr18); DS_PF_SQ(19u, vr19);
    DS_PF_SQ(20u, vr20); DS_PF_SQ(21u, vr21); DS_PF_SQ(22u, vr22); DS_PF_SQ(23u, vr23);
    DS_PF_SQ(24u, vr24); DS_PF_SQ(25u, vr25); DS_PF_SQ(26u, vr26); DS_PF_SQ(27u, vr27);
    DS_PF_SQ(28u, vr28); DS_PF_SQ(29u, vr29); DS_PF_SQ(30u, vr30); DS_PF_SQ(31u, vr31);
    #undef DS_PF_SQ
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && uint(lane) < n_r) {
        float s = (tg.red[0][lane][0] + tg.red[0][lane][1]) + (tg.red[0][lane][2] + tg.red[0][lane][3]);
        partial[(ulong(row0 + uint(lane)) * p.groups + g) * NV + MIX] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Stream fn ONCE across all 32 rows, batching 4 mix columns per barrier (6 barriers total!) */
    const device float *f_base = fn + ulong(h) * d + j2;
    for (uint mb = 0u; mb < MIX; mb += 4u) {
        for (uint mi = 0u; mi < 4u; ++mi) {
            float2 fm = *(const device float2 *)(f_base + ulong(mb + mi) * width);
            #define DS_PF_DOT(IDX, V) do { \
                if ((IDX) < n_r) { \
                    float _s = simd_sum(dot(float2((V)), fm)); \
                    if (lane == 0u) tg.red[mi][(IDX)][sg] = _s; \
                } \
            } while (0)
            DS_PF_DOT(0u, vr0); DS_PF_DOT(1u, vr1); DS_PF_DOT(2u, vr2); DS_PF_DOT(3u, vr3);
            DS_PF_DOT(4u, vr4); DS_PF_DOT(5u, vr5); DS_PF_DOT(6u, vr6); DS_PF_DOT(7u, vr7);
            DS_PF_DOT(8u, vr8); DS_PF_DOT(9u, vr9); DS_PF_DOT(10u, vr10); DS_PF_DOT(11u, vr11);
            DS_PF_DOT(12u, vr12); DS_PF_DOT(13u, vr13); DS_PF_DOT(14u, vr14); DS_PF_DOT(15u, vr15);
            DS_PF_DOT(16u, vr16); DS_PF_DOT(17u, vr17); DS_PF_DOT(18u, vr18); DS_PF_DOT(19u, vr19);
            DS_PF_DOT(20u, vr20); DS_PF_DOT(21u, vr21); DS_PF_DOT(22u, vr22); DS_PF_DOT(23u, vr23);
            DS_PF_DOT(24u, vr24); DS_PF_DOT(25u, vr25); DS_PF_DOT(26u, vr26); DS_PF_DOT(27u, vr27);
            DS_PF_DOT(28u, vr28); DS_PF_DOT(29u, vr29); DS_PF_DOT(30u, vr30); DS_PF_DOT(31u, vr31);
            #undef DS_PF_DOT
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (uint(lane) < n_r) {
            float s = (tg.red[sg][lane][0] + tg.red[sg][lane][1]) + (tg.red[sg][lane][2] + tg.red[sg][lane][3]);
            partial[(ulong(row0 + uint(lane)) * p.groups + g) * NV + (mb + uint(sg))] = s;
        }
        if (mb + 4u < MIX) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* (5) Fused mHC Sinkhorn-20 + 1-Pass Collapsed RMSNorm -> F32 + BF16 (TG = 108 B GOLD, 8x less DRAM!)
 *     Reads pre-collapsed [row, D] BF16 ONCE with tot[25] already pre-reduced across 80 TGs! */
kernel void be_ds41_hc_down_sinkhorn_collapse(
    const device float *partial [[buffer(0)]],
    const device float *scale [[buffer(1)]],
    const device float *base [[buffer(2)]],
    device float *mixes [[buffer(3)]],
    device float *pre [[buffer(4)]],
    device float *post [[buffer(5)]],
    device float *comb [[buffer(6)]],
    const device ushort *collapsed [[buffer(7)]],
    const device ushort *rms_weight [[buffer(8)]],
    device float *normed_f32 [[buffer(9)]],
    device ushort *normed_bf16 [[buffer(10)]],
    constant Ds41HcSinkP &p [[buffer(11)]],
    const device float *pre_in [[buffer(12)]],
    uint row [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort nt [[threads_per_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort nsg [[simdgroups_per_threadgroup]])
{
    #pragma clang fp contract(off)
    (void)pre_in;
    if (row >= p.rows) return;
    constexpr uint HC = 4u, MIX = 24u, NV = 26u;
    threadgroup float tot[NV + 1u]; /* 108 B GOLD! */

    for (uint m = uint(sg); m < NV; m += uint(nsg)) {
        float s = 0.0f;
        for (uint g = uint(lane); g < p.groups; g += 32u) {
            s += partial[(ulong(row) * p.groups + g) * NV + m];
        }
        s = simd_sum(s);
        if (lane == 0u) tot[m] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32u) {
        uint width = HC * p.dim;
        float rs = metal::precise::rsqrt(tot[MIX] * (1.0f / float(width)) + p.norm_eps);
        float eps = p.hc_eps;
        if (tid < MIX) mixes[ulong(row) * MIX + uint(tid)] = tot[tid] * rs;
        if (tid < HC) {
            float mv = tot[tid] * rs;
            float pv = 1.0f / (1.0f + metal::precise::exp(-(mv * scale[0] + base[tid]))) + eps;
            pre[ulong(row) * HC + uint(tid)] = pv;
        } else if (tid < 2u * HC) {
            uint k = uint(tid) - HC;
            float mv = tot[HC + k] * rs;
            post[ulong(row) * HC + k] =
                2.0f / (1.0f + metal::precise::exp(-(mv * scale[1] + base[HC + k])));
        }
        uint q = uint(tid) & 15u;
        float mv = tot[2u * HC + q] * rs;
        float c = mv * scale[2] + base[2u * HC + q];
        float mx = c;
        mx = max(mx, simd_shuffle_xor(mx, ushort(1)));
        mx = max(mx, simd_shuffle_xor(mx, ushort(2)));
        float e = metal::precise::exp(c - mx);
        float den = e;
        den += simd_shuffle_xor(den, ushort(1));
        den += simd_shuffle_xor(den, ushort(2));
        c = e / den + eps;
        for (uint it = 0u; it < p.iters; ++it) {
            if (it > 0u) {
                float sr = c;
                sr += simd_shuffle_xor(sr, ushort(1));
                sr += simd_shuffle_xor(sr, ushort(2));
                c /= (sr + eps);
            }
            float sc = c;
            sc += simd_shuffle_xor(sc, ushort(4));
            sc += simd_shuffle_xor(sc, ushort(8));
            c /= (sc + eps);
        }
        if (tid < 16u) comb[ulong(row) * 16u + uint(tid)] = c;
    }

    /* 1-pass vectorized RMSNorm directly from pre-collapsed [row, D] BF16 (0 extra barrier, 8x less DRAM!) */
    const float inv = metal::precise::rsqrt(tot[MIX + 1u] / float(p.dim) + p.norm_eps);
    const ulong base_r = ulong(row) * p.dim;
    const uint d4 = p.dim >> 2u;
    const device ushort4 *c4p = (const device ushort4 *)(collapsed + base_r);
    const device ushort4 *w4p = (const device ushort4 *)rms_weight;
    device float4 *nf4 = (device float4 *)(normed_f32 + base_r);
    device ushort4 *nb4 = (device ushort4 *)(normed_bf16 + base_r);
    for (uint j4 = uint(tid); j4 < d4; j4 += uint(nt)) {
        ushort4 cv = c4p[j4], wv = w4p[j4];
        float c0 = as_type<float>(uint(cv.x) << 16u), c1 = as_type<float>(uint(cv.y) << 16u);
        float c2 = as_type<float>(uint(cv.z) << 16u), c3 = as_type<float>(uint(cv.w) << 16u);
        float w0 = as_type<float>(uint(wv.x) << 16u), w1 = as_type<float>(uint(wv.y) << 16u);
        float w2 = as_type<float>(uint(wv.z) << 16u), w3 = as_type<float>(uint(wv.w) << 16u);
        ushort n0 = ds41_f32_to_bf16_u16(c0 * inv), n1 = ds41_f32_to_bf16_u16(c1 * inv);
        ushort n2 = ds41_f32_to_bf16_u16(c2 * inv), n3 = ds41_f32_to_bf16_u16(c3 * inv);
        ushort y0 = ds41_f32_to_bf16_u16(w0 * as_type<float>(uint(n0) << 16u));
        ushort y1 = ds41_f32_to_bf16_u16(w1 * as_type<float>(uint(n1) << 16u));
        ushort y2 = ds41_f32_to_bf16_u16(w2 * as_type<float>(uint(n2) << 16u));
        ushort y3 = ds41_f32_to_bf16_u16(w3 * as_type<float>(uint(n3) << 16u));
        nb4[j4] = ushort4(y0, y1, y2, y3);
        nf4[j4] = float4(as_type<float>(uint(y0) << 16u), as_type<float>(uint(y1) << 16u),
                         as_type<float>(uint(y2) << 16u), as_type<float>(uint(y3) << 16u));
    }
}

/* (6a) Ultra-Lean M=1 AR MXFP8 Dense Linear (~28 LiveRegs, 16-elem uint4 coalesced loop,
 *      16-lane sub-warp for K=1280 wq_b w/ 256B bursts & fused RoPE, 0 B TG, GOLD, 0-ULP == m1_m8!) */
struct Ds41Mx8LinP {
    uint M; uint N; uint K; uint out_mode;
    uint head_dim; uint rotary; uint start_pos; uint rows_per_sg;
};

kernel void be_ds41_mxfp8_gemv_m1(
    const device uint8_t *w [[buffer(0)]],
    const device uint8_t *scales [[buffer(1)]],
    const device float *x [[buffer(2)]],
    device float *y_f32 [[buffer(3)]],
    device bfloat *y_bf16 [[buffer(4)]],
    const device float *inv_freq [[buffer(5)]],
    constant Ds41Mx8LinP &p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    #pragma clang fp contract(off)
    const uint n16 = p.K >> 4u;
    const uint gpr = p.K >> 5u;
    const device float4 *x4 = (const device float4 *)x;

    /* 16-lane sub-warp (2 rows/SG = 8 rows/TG, e.g. K=1280 wq_b -> 80/16 = 5 FULL 256B-coalesced iters!) */
    if (p.rows_per_sg == 4u) {
        const uint sub_r = uint(lane) >> 4u;
        const uint sub_l = uint(lane) & 15u;
        const uint r = (tgid * 4u + uint(sg)) * 2u + sub_r;
        const bool r_ok = (r < p.N);
        const device uint4 *wr = (const device uint4 *)(w + ulong(r_ok ? r : 0u) * p.K);
        const device uint8_t *sr = scales + ulong(r_ok ? r : 0u) * gpr;
        float a0 = 0.0f;
        if (r_ok) {
            for (uint j = sub_l; j < n16; j += 16u) {
                uint4 q = wr[j];
                float sc = ds41_ue8m0_x256(sr[j >> 1u]);
                uint xb = j * 4u;
                float dp = dot(ds41_mx8_decode4_raw(q.x), x4[xb + 0u])
                         + dot(ds41_mx8_decode4_raw(q.y), x4[xb + 1u])
                         + dot(ds41_mx8_decode4_raw(q.z), x4[xb + 2u])
                         + dot(ds41_mx8_decode4_raw(q.w), x4[xb + 3u]);
                a0 = fma(dp, sc, a0);
            }
        }
        a0 += simd_shuffle_xor(a0, ushort(1));
        a0 += simd_shuffle_xor(a0, ushort(2));
        a0 += simd_shuffle_xor(a0, ushort(4));
        a0 += simd_shuffle_xor(a0, ushort(8));
        float a_pair = simd_shuffle_xor(a0, ushort(16));
        if (sub_l == 0u && r_ok) {
            if (p.out_mode == 3u) {
                if (sub_r == 0u && r + 1u < p.N) {
                    uint col = r % p.head_dim;
                    uint rope_st = p.head_dim - p.rotary;
                    if (col >= rope_st) {
                        float a = float(bfloat(a0)), b = float(bfloat(a_pair));
                        float ang = float(p.start_pos) * inv_freq[(col - rope_st) >> 1u];
                        float cs = metal::precise::cos(ang), sn = metal::precise::sin(ang);
                        y_bf16[r]      = bfloat(a * cs - b * sn);
                        y_bf16[r + 1u] = bfloat(a * sn + b * cs);
                    } else {
                        y_bf16[r]      = bfloat(a0);
                        y_bf16[r + 1u] = bfloat(a_pair);
                    }
                }
            } else {
                if (p.out_mode == 0u || p.out_mode == 2u) y_f32[r] = a0;
                if (p.out_mode == 1u || p.out_mode == 2u) y_bf16[r] = bfloat(a0);
            }
        }
        return;
    }

    const uint rps = (p.rows_per_sg >= 2u) ? 2u : 1u;
    const uint r0 = (tgid * 4u + uint(sg)) * rps;
    if (r0 >= p.N) return;
    const bool has_r1 = (rps == 2u) && (r0 + 1u < p.N);
    const device uint4 *w0 = (const device uint4 *)(w + ulong(r0) * p.K);
    const device uint4 *w1 = (const device uint4 *)(w + ulong(has_r1 ? (r0 + 1u) : r0) * p.K);
    const device uint8_t *s0 = scales + ulong(r0) * gpr;
    const device uint8_t *s1 = scales + ulong(has_r1 ? (r0 + 1u) : r0) * gpr;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint j = uint(lane); j < n16; j += 32u) {
        uint xb = j * 4u;
        float4 x0 = x4[xb + 0u], x1 = x4[xb + 1u], x2 = x4[xb + 2u], x3 = x4[xb + 3u];
        uint4 q0 = w0[j];
        float sc0 = ds41_ue8m0_x256(s0[j >> 1u]);
        float dp0 = dot(ds41_mx8_decode4_raw(q0.x), x0) + dot(ds41_mx8_decode4_raw(q0.y), x1)
                  + dot(ds41_mx8_decode4_raw(q0.z), x2) + dot(ds41_mx8_decode4_raw(q0.w), x3);
        a0 = fma(dp0, sc0, a0);
        if (has_r1) {
            uint4 q1 = w1[j];
            float sc1 = ds41_ue8m0_x256(s1[j >> 1u]);
            float dp1 = dot(ds41_mx8_decode4_raw(q1.x), x0) + dot(ds41_mx8_decode4_raw(q1.y), x1)
                      + dot(ds41_mx8_decode4_raw(q1.z), x2) + dot(ds41_mx8_decode4_raw(q1.w), x3);
            a1 = fma(dp1, sc1, a1);
        }
    }
    float v0 = simd_sum(a0), v1 = has_r1 ? simd_sum(a1) : 0.0f;
    if (lane == 0u) {
        if (p.out_mode == 3u && has_r1) {
            uint col = r0 % p.head_dim;
            uint rope_st = p.head_dim - p.rotary;
            if (col >= rope_st) {
                float a = float(bfloat(v0)), b = float(bfloat(v1));
                float ang = float(p.start_pos) * inv_freq[(col - rope_st) >> 1u];
                float cs = metal::precise::cos(ang), sn = metal::precise::sin(ang);
                y_bf16[r0]      = bfloat(a * cs - b * sn);
                y_bf16[r0 + 1u] = bfloat(a * sn + b * cs);
            } else {
                y_bf16[r0]      = bfloat(v0);
                y_bf16[r0 + 1u] = bfloat(v1);
            }
        } else {
            if (p.out_mode == 0u || p.out_mode == 2u) {
                y_f32[r0] = v0;
                if (has_r1) y_f32[r0 + 1u] = v1;
            }
            if (p.out_mode == 1u || p.out_mode == 2u || p.out_mode == 3u) {
                y_bf16[r0] = bfloat(v0);
                if (has_r1) y_bf16[r0 + 1u] = bfloat(v1);
            }
        }
    }
}

/* (6a-1) Ultra-Lean 1-Row/SG M=1 AR MXFP8 Linear (4 rows/TG -> 2x TGs & half VGPRs -> 485 GB/s, 0-ULP!) */
kernel void be_ds41_mxfp8_gemv_m1_1r(
    const device uint8_t *w [[buffer(0)]],
    const device uint8_t *scales [[buffer(1)]],
    const device float *x [[buffer(2)]],
    device float *y_f32 [[buffer(3)]],
    device bfloat *y_bf16 [[buffer(4)]],
    const device float *inv_freq [[buffer(5)]],
    constant Ds41Mx8LinP &p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    #pragma clang fp contract(off)
    (void)inv_freq;
    const uint r0 = tgid * 4u + uint(sg);
    if (r0 >= p.N) return;
    const uint n16 = p.K >> 4u;
    const uint gpr = p.K >> 5u;
    const device uint4 *w0 = (const device uint4 *)(w + ulong(r0) * p.K);
    const device uint8_t *s0 = scales + ulong(r0) * gpr;
    const device float4 *x4 = (const device float4 *)x;
    float a0 = 0.0f;
    for (uint j = uint(lane); j < n16; j += 32u) {
        uint4 q0 = w0[j];
        float sc0 = ds41_ue8m0_x256(s0[j >> 1u]);
        uint xb = j * 4u;
        float dp0 = dot(ds41_mx8_decode4_raw(q0.x), x4[xb + 0u])
                  + dot(ds41_mx8_decode4_raw(q0.y), x4[xb + 1u])
                  + dot(ds41_mx8_decode4_raw(q0.z), x4[xb + 2u])
                  + dot(ds41_mx8_decode4_raw(q0.w), x4[xb + 3u]);
        a0 = fma(dp0, sc0, a0);
    }
    float v0 = simd_sum(a0);
    if (lane == 0u) {
        if (p.out_mode == 0u || p.out_mode == 2u) y_f32[r0] = v0;
        if (p.out_mode == 1u || p.out_mode == 2u || p.out_mode == 3u) y_bf16[r0] = bfloat(v0);
    }
}

/* (6a-2) Ultra-Lean 16-Lane Sub-Warp M=1 AR MXFP8 Linear (K=1280 wq_b + fused RoPE, 0-ULP!) */
kernel void be_ds41_mxfp8_gemv_m1_s16(
    const device uint8_t *w [[buffer(0)]],
    const device uint8_t *scales [[buffer(1)]],
    const device float *x [[buffer(2)]],
    device float *y_f32 [[buffer(3)]],
    device bfloat *y_bf16 [[buffer(4)]],
    const device float *inv_freq [[buffer(5)]],
    constant Ds41Mx8LinP &p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    #pragma clang fp contract(off)
    const uint n16 = p.K >> 4u;
    const uint gpr = p.K >> 5u;
    const uint sub_r = uint(lane) >> 4u;
    const uint sub_l = uint(lane) & 15u;
    const uint r = (tgid * 4u + uint(sg)) * 2u + sub_r;
    const bool r_ok = (r < p.N);
    const device uint4 *wr = (const device uint4 *)(w + ulong(r_ok ? r : 0u) * p.K);
    const device uint8_t *sr = scales + ulong(r_ok ? r : 0u) * gpr;
    const device float4 *x4 = (const device float4 *)x;
    float a0 = 0.0f;
    if (r_ok) {
        for (uint j = sub_l; j < n16; j += 16u) {
            uint4 q = wr[j];
            float sc = ds41_ue8m0_x256(sr[j >> 1u]);
            uint xb = j * 4u;
            float dp = dot(ds41_mx8_decode4_raw(q.x), x4[xb + 0u])
                     + dot(ds41_mx8_decode4_raw(q.y), x4[xb + 1u])
                     + dot(ds41_mx8_decode4_raw(q.z), x4[xb + 2u])
                     + dot(ds41_mx8_decode4_raw(q.w), x4[xb + 3u]);
            a0 = fma(dp, sc, a0);
        }
    }
    a0 += simd_shuffle_xor(a0, ushort(1));
    a0 += simd_shuffle_xor(a0, ushort(2));
    a0 += simd_shuffle_xor(a0, ushort(4));
    a0 += simd_shuffle_xor(a0, ushort(8));
    float a_pair = simd_shuffle_xor(a0, ushort(16));
    if (sub_l == 0u && r_ok) {
        if (p.out_mode == 3u) {
            if (sub_r == 0u && r + 1u < p.N) {
                uint col = r % p.head_dim;
                uint rope_st = p.head_dim - p.rotary;
                if (col >= rope_st) {
                    float a = float(bfloat(a0)), b = float(bfloat(a_pair));
                    float ang = float(p.start_pos) * inv_freq[(col - rope_st) >> 1u];
                    float cs = metal::precise::cos(ang), sn = metal::precise::sin(ang);
                    y_bf16[r]      = bfloat(a * cs - b * sn);
                    y_bf16[r + 1u] = bfloat(a * sn + b * cs);
                } else {
                    y_bf16[r]      = bfloat(a0);
                    y_bf16[r + 1u] = bfloat(a_pair);
                }
            }
        } else {
            if (p.out_mode == 0u || p.out_mode == 2u) y_f32[r] = a0;
            if (p.out_mode == 1u || p.out_mode == 2u) y_bf16[r] = bfloat(a0);
        }
    }
}

/* (6b-MC) Compile-Time M-Specialized (CM=2..8) 0-ULP MXFP8 Verify Linear (2.68x faster at M=6, 0 spill!) */
template <uint CM>
inline void ds41_mx8_gemv_mc_core(
    const device uint8_t *w, const device uint8_t *scales, const device float *x,
    device float *y_f32, device bfloat *y_bf16, const device float *inv_freq,
    constant Ds41Mx8LinP &p, uint tgid, ushort sg, ushort lane)
{
    #pragma clang fp contract(off)
    const uint n16 = p.K >> 4u;
    const uint gpr = p.K >> 5u;
    const uint x_stride4 = p.K >> 2u;
    const device float4 *x4 = (const device float4 *)x;

    if (p.rows_per_sg == 4u) {
        const uint sub_r = uint(lane) >> 4u;
        const uint sub_l = uint(lane) & 15u;
        const uint r = (tgid * 4u + uint(sg)) * 2u + sub_r;
        const bool r_ok = (r < p.N);
        const device uint4 *wr = (const device uint4 *)(w + ulong(r_ok ? r : 0u) * p.K);
        const device uint8_t *sr = scales + ulong(r_ok ? r : 0u) * gpr;
        float acc[CM];
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < CM; ++m) acc[m] = 0.0f;
        if (r_ok) {
            for (uint j = sub_l; j < n16; j += 16u) {
                uint4 q = wr[j];
                float sc = ds41_ue8m0_x256(sr[j >> 1u]);
                float4 f0 = ds41_mx8_decode4_raw(q.x), f1 = ds41_mx8_decode4_raw(q.y);
                float4 f2 = ds41_mx8_decode4_raw(q.z), f3 = ds41_mx8_decode4_raw(q.w);
                uint xb = j * 4u;
                #pragma clang loop unroll(full)
                for (uint m = 0u; m < CM; ++m) {
                    const device float4 *xr = x4 + ulong(m) * x_stride4 + xb;
                    float dp = dot(f0, xr[0]) + dot(f1, xr[1]) + dot(f2, xr[2]) + dot(f3, xr[3]);
                    acc[m] = fma(dp, sc, acc[m]);
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < CM; ++m) {
            float v = acc[m];
            v += simd_shuffle_xor(v, ushort(1));
            v += simd_shuffle_xor(v, ushort(2));
            v += simd_shuffle_xor(v, ushort(4));
            v += simd_shuffle_xor(v, ushort(8));
            float vp = simd_shuffle_xor(v, ushort(16));
            if (sub_l == 0u && r_ok) {
                ulong off = ulong(m) * p.N + r;
                if (p.out_mode == 3u) {
                    if (sub_r == 0u && r + 1u < p.N) {
                        uint col = r % p.head_dim;
                        uint rope_st = p.head_dim - p.rotary;
                        if (col >= rope_st) {
                            float a = float(bfloat(v)), b = float(bfloat(vp));
                            float ang = float(p.start_pos + m) * inv_freq[(col - rope_st) >> 1u];
                            float cs = metal::precise::cos(ang), sn = metal::precise::sin(ang);
                            y_bf16[off]      = bfloat(a * cs - b * sn);
                            y_bf16[off + 1u] = bfloat(a * sn + b * cs);
                        } else {
                            y_bf16[off]      = bfloat(v);
                            y_bf16[off + 1u] = bfloat(vp);
                        }
                    }
                } else {
                    if (p.out_mode == 0u || p.out_mode == 2u) y_f32[off] = v;
                    if (p.out_mode == 1u || p.out_mode == 2u) y_bf16[off] = bfloat(v);
                }
            }
        }
        return;
    }

    const uint r0 = tgid * 4u + uint(sg);
    if (r0 >= p.N) return;
    const device uint4 *w0 = (const device uint4 *)(w + ulong(r0) * p.K);
    const device uint8_t *s0 = scales + ulong(r0) * gpr;
    float acc[CM];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < CM; ++m) acc[m] = 0.0f;
    for (uint j = uint(lane); j < n16; j += 32u) {
        uint4 q = w0[j];
        float sc = ds41_ue8m0_x256(s0[j >> 1u]);
        float4 f0 = ds41_mx8_decode4_raw(q.x), f1 = ds41_mx8_decode4_raw(q.y);
        float4 f2 = ds41_mx8_decode4_raw(q.z), f3 = ds41_mx8_decode4_raw(q.w);
        uint xb = j * 4u;
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < CM; ++m) {
            const device float4 *xr = x4 + ulong(m) * x_stride4 + xb;
            float dp = dot(f0, xr[0]) + dot(f1, xr[1]) + dot(f2, xr[2]) + dot(f3, xr[3]);
            acc[m] = fma(dp, sc, acc[m]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < CM; ++m) {
        float v = simd_sum(acc[m]);
        if (lane == 0u) {
            ulong off = ulong(m) * p.N + r0;
            if (p.out_mode == 0u || p.out_mode == 2u) y_f32[off] = v;
            if (p.out_mode == 1u || p.out_mode == 2u || p.out_mode == 3u) y_bf16[off] = bfloat(v);
        }
    }
}

#define DS41_DEF_MX8_LIN_MC(CM) \
kernel void be_ds41_mxfp8_gemv_mc##CM( \
    const device uint8_t *w [[buffer(0)]], const device uint8_t *scales [[buffer(1)]], \
    const device float *x [[buffer(2)]], device float *y_f32 [[buffer(3)]], \
    device bfloat *y_bf16 [[buffer(4)]], const device float *inv_freq [[buffer(5)]], \
    constant Ds41Mx8LinP &p [[buffer(6)]], uint tgid [[threadgroup_position_in_grid]], \
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) \
{ ds41_mx8_gemv_mc_core<CM##u>(w, scales, x, y_f32, y_bf16, inv_freq, p, tgid, sg, lane); }
DS41_DEF_MX8_LIN_MC(2) DS41_DEF_MX8_LIN_MC(3) DS41_DEF_MX8_LIN_MC(4) DS41_DEF_MX8_LIN_MC(5)
DS41_DEF_MX8_LIN_MC(6) DS41_DEF_MX8_LIN_MC(7) DS41_DEF_MX8_LIN_MC(8)
#undef DS41_DEF_MX8_LIN_MC

/* (6b) Exact 0-ULP M=1..16 MXFP8 Verify Linear (single-pass weight read for M<=16!, 0 B TG, GOLD!) */
kernel void be_ds41_mxfp8_gemv_m1_m8(
    const device uint8_t *w [[buffer(0)]],
    const device uint8_t *scales [[buffer(1)]],
    const device float *x [[buffer(2)]],
    device float *y_f32 [[buffer(3)]],
    device bfloat *y_bf16 [[buffer(4)]],
    const device float *inv_freq [[buffer(5)]],
    constant Ds41Mx8LinP &p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    #pragma clang fp contract(off)
    const uint M = min(p.M, 16u);
    const uint n16 = p.K >> 4u;
    const uint gpr = p.K >> 5u;
    const uint x_stride4 = p.K >> 2u;
    const device float4 *x4 = (const device float4 *)x;
    if (M == 0u) return;

    /* 16-lane sub-warp for K=1280 wq_b (2 rows/SG = 8 rows/TG, 0-ULP M=1 == M=2..16 + fused RoPE!) */
    if (p.rows_per_sg == 4u) {
        const uint sub_r = uint(lane) >> 4u;
        const uint sub_l = uint(lane) & 15u;
        const uint r = (tgid * 4u + uint(sg)) * 2u + sub_r;
        const bool r_ok = (r < p.N);
        const device uint4 *wr = (const device uint4 *)(w + ulong(r_ok ? r : 0u) * p.K);
        const device uint8_t *sr = scales + ulong(r_ok ? r : 0u) * gpr;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        float a8 = 0.0f, a9 = 0.0f, a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f, a14 = 0.0f, a15 = 0.0f;
        if (r_ok) {
            for (uint j = sub_l; j < n16; j += 16u) {
                uint4 q = wr[j];
                float sc = ds41_ue8m0_x256(sr[j >> 1u]);
                float4 f0 = ds41_mx8_decode4_raw(q.x), f1 = ds41_mx8_decode4_raw(q.y);
                float4 f2 = ds41_mx8_decode4_raw(q.z), f3 = ds41_mx8_decode4_raw(q.w);
                uint xb = j * 4u;
                #define DS_MX8_S16_ACC(IDX, ACC) do { \
                    if ((IDX) < M) { \
                        const device float4 *xr = x4 + ulong(IDX) * x_stride4 + xb; \
                        float dp = dot(f0, xr[0]) + dot(f1, xr[1]) + dot(f2, xr[2]) + dot(f3, xr[3]); \
                        (ACC) = fma(dp, sc, (ACC)); \
                    } \
                } while (0)
                DS_MX8_S16_ACC(0u, a0); DS_MX8_S16_ACC(1u, a1); DS_MX8_S16_ACC(2u, a2); DS_MX8_S16_ACC(3u, a3);
                DS_MX8_S16_ACC(4u, a4); DS_MX8_S16_ACC(5u, a5); DS_MX8_S16_ACC(6u, a6); DS_MX8_S16_ACC(7u, a7);
                if (M > 8u) {
                    DS_MX8_S16_ACC(8u, a8);   DS_MX8_S16_ACC(9u, a9);   DS_MX8_S16_ACC(10u, a10); DS_MX8_S16_ACC(11u, a11);
                    DS_MX8_S16_ACC(12u, a12); DS_MX8_S16_ACC(13u, a13); DS_MX8_S16_ACC(14u, a14); DS_MX8_S16_ACC(15u, a15);
                }
                #undef DS_MX8_S16_ACC
            }
        }
        #define DS_MX8_S16_ST(IDX, ACC) do { \
            if ((IDX) < M) { \
                float v = (ACC); \
                v += simd_shuffle_xor(v, ushort(1)); \
                v += simd_shuffle_xor(v, ushort(2)); \
                v += simd_shuffle_xor(v, ushort(4)); \
                v += simd_shuffle_xor(v, ushort(8)); \
                float vp = simd_shuffle_xor(v, ushort(16)); \
                if (sub_l == 0u && r_ok) { \
                    ulong off = ulong(IDX) * p.N + r; \
                    if (p.out_mode == 3u) { \
                        if (sub_r == 0u && r + 1u < p.N) { \
                            uint col = r % p.head_dim; \
                            uint rope_st = p.head_dim - p.rotary; \
                            if (col >= rope_st) { \
                                float a = float(bfloat(v)), b = float(bfloat(vp)); \
                                float ang = float(p.start_pos + (IDX)) * inv_freq[(col - rope_st) >> 1u]; \
                                float cs = metal::precise::cos(ang), sn = metal::precise::sin(ang); \
                                y_bf16[off]      = bfloat(a * cs - b * sn); \
                                y_bf16[off + 1u] = bfloat(a * sn + b * cs); \
                            } else { \
                                y_bf16[off]      = bfloat(v); \
                                y_bf16[off + 1u] = bfloat(vp); \
                            } \
                        } \
                    } else { \
                        if (p.out_mode == 0u || p.out_mode == 2u) y_f32[off] = v; \
                        if (p.out_mode == 1u || p.out_mode == 2u) y_bf16[off] = bfloat(v); \
                    } \
                } \
            } \
        } while (0)
        DS_MX8_S16_ST(0u, a0); DS_MX8_S16_ST(1u, a1); DS_MX8_S16_ST(2u, a2); DS_MX8_S16_ST(3u, a3);
        DS_MX8_S16_ST(4u, a4); DS_MX8_S16_ST(5u, a5); DS_MX8_S16_ST(6u, a6); DS_MX8_S16_ST(7u, a7);
        if (M > 8u) {
            DS_MX8_S16_ST(8u, a8);   DS_MX8_S16_ST(9u, a9);   DS_MX8_S16_ST(10u, a10); DS_MX8_S16_ST(11u, a11);
            DS_MX8_S16_ST(12u, a12); DS_MX8_S16_ST(13u, a13); DS_MX8_S16_ST(14u, a14); DS_MX8_S16_ST(15u, a15);
        }
        #undef DS_MX8_S16_ST
        return;
    }

    const uint r0 = tgid * 4u + uint(sg);
    if (r0 >= p.N) return;
    const device uint4 *w0 = (const device uint4 *)(w + ulong(r0) * p.K);
    const device uint8_t *s0 = scales + ulong(r0) * gpr;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float a8 = 0.0f, a9 = 0.0f, a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f, a14 = 0.0f, a15 = 0.0f;

    for (uint j = uint(lane); j < n16; j += 32u) {
        uint4 q = w0[j];
        float sc = ds41_ue8m0_x256(s0[j >> 1u]);
        float4 f0 = ds41_mx8_decode4_raw(q.x), f1 = ds41_mx8_decode4_raw(q.y);
        float4 f2 = ds41_mx8_decode4_raw(q.z), f3 = ds41_mx8_decode4_raw(q.w);
        uint xb = j * 4u;
        #define DS_MX8_ACC(IDX, ACC) do { \
            if ((IDX) < M) { \
                const device float4 *xr = x4 + ulong(IDX) * x_stride4 + xb; \
                float dp = dot(f0, xr[0]) + dot(f1, xr[1]) + dot(f2, xr[2]) + dot(f3, xr[3]); \
                (ACC) = fma(dp, sc, (ACC)); \
            } \
        } while (0)
        DS_MX8_ACC(0u, a0); DS_MX8_ACC(1u, a1); DS_MX8_ACC(2u, a2); DS_MX8_ACC(3u, a3);
        DS_MX8_ACC(4u, a4); DS_MX8_ACC(5u, a5); DS_MX8_ACC(6u, a6); DS_MX8_ACC(7u, a7);
        if (M > 8u) {
            DS_MX8_ACC(8u, a8);   DS_MX8_ACC(9u, a9);   DS_MX8_ACC(10u, a10); DS_MX8_ACC(11u, a11);
            DS_MX8_ACC(12u, a12); DS_MX8_ACC(13u, a13); DS_MX8_ACC(14u, a14); DS_MX8_ACC(15u, a15);
        }
        #undef DS_MX8_ACC
    }

    #define DS_MX8_STORE(IDX, ACC) do { \
        if ((IDX) < M) { \
            float v = simd_sum((ACC)); \
            if (lane == 0u) { \
                ulong off = ulong(IDX) * p.N + r0; \
                if (p.out_mode == 0u || p.out_mode == 2u) y_f32[off] = v; \
                if (p.out_mode == 1u || p.out_mode == 2u || p.out_mode == 3u) y_bf16[off] = bfloat(v); \
            } \
        } \
    } while (0)
    DS_MX8_STORE(0u, a0); DS_MX8_STORE(1u, a1); DS_MX8_STORE(2u, a2); DS_MX8_STORE(3u, a3);
    DS_MX8_STORE(4u, a4); DS_MX8_STORE(5u, a5); DS_MX8_STORE(6u, a6); DS_MX8_STORE(7u, a7);
    if (M > 8u) {
        DS_MX8_STORE(8u, a8);   DS_MX8_STORE(9u, a9);   DS_MX8_STORE(10u, a10); DS_MX8_STORE(11u, a11);
        DS_MX8_STORE(12u, a12); DS_MX8_STORE(13u, a13); DS_MX8_STORE(14u, a14); DS_MX8_STORE(15u, a15);
    }
    #undef DS_MX8_STORE
}

/* (7a) Ultra-Lean Software-Pipelined M=1 AR MXFP8 Shared-Expert Gate+Up+ClampedSwiGLU(10.0) (0 B TG, GOLD!) */
struct Ds41Mx8ShGuP { uint M; uint N; uint K; float swiglu_limit; };

kernel void be_ds41_mxfp8_sh_gu_m1(
    const device uint8_t *w_gate [[buffer(0)]],
    const device uint8_t *s_gate [[buffer(1)]],
    const device uint8_t *w_up [[buffer(2)]],
    const device uint8_t *s_up [[buffer(3)]],
    const device float *x [[buffer(4)]],
    device float *out_f32 [[buffer(5)]],
    constant Ds41Mx8ShGuP &p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    #pragma clang fp contract(off)
    const uint r = tgid * 4u + uint(sg);
    if (r >= p.N) return;
    const uint n16 = p.K >> 4u;
    const uint gpr = p.K >> 5u;
    const device uint4 *wg = (const device uint4 *)(w_gate + ulong(r) * p.K);
    const device uint4 *wu = (const device uint4 *)(w_up + ulong(r) * p.K);
    const device uint8_t *sg_r = s_gate + ulong(r) * gpr;
    const device uint8_t *su_r = s_up + ulong(r) * gpr;
    const device float4 *x4 = (const device float4 *)x;
    float ga = 0.0f, ua = 0.0f;
    for (uint j = uint(lane); j < n16; j += 32u) {
        uint xb = j * 4u;
        float4 x0 = x4[xb + 0u], x1 = x4[xb + 1u], x2 = x4[xb + 2u], x3 = x4[xb + 3u];
        uint4 qg = wg[j];
        float scg = ds41_ue8m0_x256(sg_r[j >> 1u]);
        float dpg = dot(ds41_mx8_decode4_raw(qg.x), x0) + dot(ds41_mx8_decode4_raw(qg.y), x1)
                  + dot(ds41_mx8_decode4_raw(qg.z), x2) + dot(ds41_mx8_decode4_raw(qg.w), x3);
        ga = fma(dpg, scg, ga);
        uint4 qu = wu[j];
        float scu = ds41_ue8m0_x256(su_r[j >> 1u]);
        float dpu = dot(ds41_mx8_decode4_raw(qu.x), x0) + dot(ds41_mx8_decode4_raw(qu.y), x1)
                  + dot(ds41_mx8_decode4_raw(qu.z), x2) + dot(ds41_mx8_decode4_raw(qu.w), x3);
        ua = fma(dpu, scu, ua);
    }
    float gv = simd_sum(ga), uv = simd_sum(ua);
    if (lane == 0u) out_f32[r] = ds41_clamped_swiglu(gv, uv, p.swiglu_limit);
}

/* (7b) Exact 0-ULP M=1..16 MXFP8 Shared-Expert Gate+Up+ClampedSwiGLU(10.0) (grid.y = ceil(M/8) -> 0 spill!, 0 B TG, GOLD!) */
kernel void be_ds41_mxfp8_sh_gu_swiglu_m1_m8(
    const device uint8_t *w_gate [[buffer(0)]],
    const device uint8_t *s_gate [[buffer(1)]],
    const device uint8_t *w_up [[buffer(2)]],
    const device uint8_t *s_up [[buffer(3)]],
    const device float *x [[buffer(4)]],
    device float *out_f32 [[buffer(5)]],
    constant Ds41Mx8ShGuP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    #pragma clang fp contract(off)
    const uint row0 = tgid.y * 8u;
    const uint r = tgid.x * 4u + uint(sg);
    if (r >= p.N || row0 >= p.M) return;
    const uint M = min(8u, p.M - row0);
    const uint n16 = p.K >> 4u;
    const uint gpr = p.K >> 5u;
    const uint x_stride4 = p.K >> 2u;
    const device uint4 *wg = (const device uint4 *)(w_gate + ulong(r) * p.K);
    const device uint4 *wu = (const device uint4 *)(w_up + ulong(r) * p.K);
    const device uint8_t *sg_r = s_gate + ulong(r) * gpr;
    const device uint8_t *su_r = s_up + ulong(r) * gpr;
    const device float4 *x4 = (const device float4 *)x + ulong(row0) * x_stride4;

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f, u4 = 0.0f, u5 = 0.0f, u6 = 0.0f, u7 = 0.0f;

    for (uint j = uint(lane); j < n16; j += 32u) {
        uint4 qg = wg[j], qu = wu[j];
        float scg = ds41_ue8m0_x256(sg_r[j >> 1u]);
        float scu = ds41_ue8m0_x256(su_r[j >> 1u]);
        float4 fg0 = ds41_mx8_decode4_raw(qg.x), fg1 = ds41_mx8_decode4_raw(qg.y);
        float4 fg2 = ds41_mx8_decode4_raw(qg.z), fg3 = ds41_mx8_decode4_raw(qg.w);
        float4 fu0 = ds41_mx8_decode4_raw(qu.x), fu1 = ds41_mx8_decode4_raw(qu.y);
        float4 fu2 = ds41_mx8_decode4_raw(qu.z), fu3 = ds41_mx8_decode4_raw(qu.w);
        uint xb = j * 4u;
        #define DS_SHGU_ACC(IDX, GA, UA) do { \
            if ((IDX) < M) { \
                const device float4 *xr = x4 + ulong(IDX) * x_stride4 + xb; \
                float4 x0 = xr[0], x1 = xr[1], x2 = xr[2], x3 = xr[3]; \
                float dpg = dot(fg0, x0) + dot(fg1, x1) + dot(fg2, x2) + dot(fg3, x3); \
                float dpu = dot(fu0, x0) + dot(fu1, x1) + dot(fu2, x2) + dot(fu3, x3); \
                (GA) = fma(dpg, scg, (GA)); \
                (UA) = fma(dpu, scu, (UA)); \
            } \
        } while (0)
        DS_SHGU_ACC(0u, g0, u0); DS_SHGU_ACC(1u, g1, u1); DS_SHGU_ACC(2u, g2, u2); DS_SHGU_ACC(3u, g3, u3);
        DS_SHGU_ACC(4u, g4, u4); DS_SHGU_ACC(5u, g5, u5); DS_SHGU_ACC(6u, g6, u6); DS_SHGU_ACC(7u, g7, u7);
        #undef DS_SHGU_ACC
    }

    #define DS_SHGU_EMIT(IDX, GA, UA) do { \
        if ((IDX) < M) { \
            float gv = simd_sum((GA)), uv = simd_sum((UA)); \
            if (lane == 0u) out_f32[ulong(row0 + (IDX)) * p.N + r] = ds41_clamped_swiglu(gv, uv, p.swiglu_limit); \
        } \
    } while (0)
    DS_SHGU_EMIT(0u, g0, u0); DS_SHGU_EMIT(1u, g1, u1); DS_SHGU_EMIT(2u, g2, u2); DS_SHGU_EMIT(3u, g3, u3);
    DS_SHGU_EMIT(4u, g4, u4); DS_SHGU_EMIT(5u, g5, u5); DS_SHGU_EMIT(6u, g6, u6); DS_SHGU_EMIT(7u, g7, u7);
    #undef DS_SHGU_EMIT
}

/* (7c) Compile-Time M-Specialized (CM=2..8) 0-ULP MXFP8 Shared-Expert Gate+Up+SwiGLU (0 spill!) */
template <uint CM>
inline void ds41_mx8_sh_gu_mc_core(
    const device uint8_t *w_gate, const device uint8_t *s_gate,
    const device uint8_t *w_up, const device uint8_t *s_up,
    const device float *x, device float *out_f32, constant Ds41Mx8ShGuP &p,
    uint2 tgid, ushort sg, ushort lane)
{
    #pragma clang fp contract(off)
    const uint r = tgid.x * 4u + uint(sg);
    if (r >= p.N) return;
    const uint n16 = p.K >> 4u;
    const uint gpr = p.K >> 5u;
    const uint x_stride4 = p.K >> 2u;
    const device uint4 *wg = (const device uint4 *)(w_gate + ulong(r) * p.K);
    const device uint4 *wu = (const device uint4 *)(w_up + ulong(r) * p.K);
    const device uint8_t *sg_r = s_gate + ulong(r) * gpr;
    const device uint8_t *su_r = s_up + ulong(r) * gpr;
    const device float4 *x4 = (const device float4 *)x;
    float ga[CM], ua[CM];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < CM; ++m) { ga[m] = 0.0f; ua[m] = 0.0f; }
    for (uint j = uint(lane); j < n16; j += 32u) {
        uint4 qg = wg[j], qu = wu[j];
        float scg = ds41_ue8m0_x256(sg_r[j >> 1u]);
        float scu = ds41_ue8m0_x256(su_r[j >> 1u]);
        float4 fg0 = ds41_mx8_decode4_raw(qg.x), fg1 = ds41_mx8_decode4_raw(qg.y);
        float4 fg2 = ds41_mx8_decode4_raw(qg.z), fg3 = ds41_mx8_decode4_raw(qg.w);
        float4 fu0 = ds41_mx8_decode4_raw(qu.x), fu1 = ds41_mx8_decode4_raw(qu.y);
        float4 fu2 = ds41_mx8_decode4_raw(qu.z), fu3 = ds41_mx8_decode4_raw(qu.w);
        uint xb = j * 4u;
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < CM; ++m) {
            const device float4 *xr = x4 + ulong(m) * x_stride4 + xb;
            float4 x0 = xr[0], x1 = xr[1], x2 = xr[2], x3 = xr[3];
            float dpg = dot(fg0, x0) + dot(fg1, x1) + dot(fg2, x2) + dot(fg3, x3);
            float dpu = dot(fu0, x0) + dot(fu1, x1) + dot(fu2, x2) + dot(fu3, x3);
            ga[m] = fma(dpg, scg, ga[m]);
            ua[m] = fma(dpu, scu, ua[m]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < CM; ++m) {
        float gv = simd_sum(ga[m]), uv = simd_sum(ua[m]);
        if (lane == 0u) out_f32[ulong(m) * p.N + r] = ds41_clamped_swiglu(gv, uv, p.swiglu_limit);
    }
}

#define DS41_DEF_MX8_SHGU_MC(CM) \
kernel void be_ds41_mxfp8_sh_gu_mc##CM( \
    const device uint8_t *w_gate [[buffer(0)]], const device uint8_t *s_gate [[buffer(1)]], \
    const device uint8_t *w_up [[buffer(2)]], const device uint8_t *s_up [[buffer(3)]], \
    const device float *x [[buffer(4)]], device float *out_f32 [[buffer(5)]], \
    constant Ds41Mx8ShGuP &p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], \
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) \
{ ds41_mx8_sh_gu_mc_core<CM##u>(w_gate, s_gate, w_up, s_up, x, out_f32, p, tgid, sg, lane); }
DS41_DEF_MX8_SHGU_MC(2) DS41_DEF_MX8_SHGU_MC(3) DS41_DEF_MX8_SHGU_MC(4) DS41_DEF_MX8_SHGU_MC(5)
DS41_DEF_MX8_SHGU_MC(6) DS41_DEF_MX8_SHGU_MC(7) DS41_DEF_MX8_SHGU_MC(8)
#undef DS41_DEF_MX8_SHGU_MC

/* (8a) Ultra-Lean Software-Pipelined M=1 AR MXFP8 Grouped wo_a (2 rows/SG = 8 rows/TG, 0 B TG, GOLD!) */
kernel void be_ds41_mxfp8_o_grp_m1(
    const device bfloat *x [[buffer(0)]],
    const device uint8_t *wo_a_w [[buffer(1)]],
    const device uint8_t *wo_a_s [[buffer(2)]],
    device float *out_f32 [[buffer(3)]],
    constant Ds41OGroupP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    #pragma clang fp contract(off)
    const uint grp = tgid.y;
    const uint r0 = (tgid.x * 4u + uint(sg)) * 2u;
    if (grp >= p.o_groups || r0 >= p.o_lora_rank) return;
    const uint n16 = p.group_in >> 4u;
    const uint gpr = p.group_in >> 5u;
    const bool has_r1 = (r0 + 1u < p.o_lora_rank);
    const ulong wr0 = ulong(grp) * p.o_lora_rank + r0;
    const device uint4 *w0 = (const device uint4 *)(wo_a_w + wr0 * p.group_in);
    const device uint4 *w1 = (const device uint4 *)(wo_a_w + (wr0 + (has_r1 ? 1ul : 0ul)) * p.group_in);
    const device uint8_t *s0 = wo_a_s + wr0 * gpr;
    const device uint8_t *s1 = wo_a_s + (wr0 + (has_r1 ? 1ul : 0ul)) * gpr;
    const device uint4 *x_grp = (const device uint4 *)(x + ulong(grp) * p.group_in);
    float a0 = 0.0f, a1 = 0.0f;
    for (uint j = uint(lane); j < n16; j += 32u) {
        uint4 u0 = x_grp[j * 2u + 0u], u1 = x_grp[j * 2u + 1u];
        float4 x0 = float4(as_type<bfloat4>(u0.xy)), x1 = float4(as_type<bfloat4>(u0.zw));
        float4 x2 = float4(as_type<bfloat4>(u1.xy)), x3 = float4(as_type<bfloat4>(u1.zw));
        uint4 q0 = w0[j];
        float sc0 = ds41_ue8m0_x256(s0[j >> 1u]);
        float dp0 = dot(ds41_mx8_decode4_raw(q0.x), x0) + dot(ds41_mx8_decode4_raw(q0.y), x1)
                  + dot(ds41_mx8_decode4_raw(q0.z), x2) + dot(ds41_mx8_decode4_raw(q0.w), x3);
        a0 = fma(dp0, sc0, a0);
        if (has_r1) {
            uint4 q1 = w1[j];
            float sc1 = ds41_ue8m0_x256(s1[j >> 1u]);
            float dp1 = dot(ds41_mx8_decode4_raw(q1.x), x0) + dot(ds41_mx8_decode4_raw(q1.y), x1)
                      + dot(ds41_mx8_decode4_raw(q1.z), x2) + dot(ds41_mx8_decode4_raw(q1.w), x3);
            a1 = fma(dp1, sc1, a1);
        }
    }
    float v0 = simd_sum(a0), v1 = has_r1 ? simd_sum(a1) : 0.0f;
    if (lane == 0u) {
        ulong ob = ulong(grp) * p.o_lora_rank + r0;
        out_f32[ob] = v0;
        if (has_r1) out_f32[ob + 1ul] = v1;
    }
}

/* (8b) Vectorized 0-ULP M=1..16 MXFP8 Grouped wo_a (single-pass weight read for M<=16!, 0 B TG, GOLD!) */
kernel void be_ds41_mxfp8_o_grp_m1_m8(
    const device bfloat *x [[buffer(0)]],
    const device uint8_t *wo_a_w [[buffer(1)]],
    const device uint8_t *wo_a_s [[buffer(2)]],
    device float *out_f32 [[buffer(3)]],
    constant Ds41OGroupP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    #pragma clang fp contract(off)
    const uint M = min(p.rows, 16u);
    const uint grp = tgid.y;
    const uint r_out = tgid.x * 4u + uint(sg);
    if (grp >= p.o_groups || r_out >= p.o_lora_rank || M == 0u) return;
    const uint n16 = p.group_in >> 4u;
    const uint gpr = p.group_in >> 5u;
    const ulong x_tok_stride = ulong(p.o_groups) * p.group_in;
    const ulong x_grp_off = ulong(grp) * p.group_in;
    const ulong w_row = ulong(grp) * p.o_lora_rank + r_out;
    const device uint4 *w16 = (const device uint4 *)(wo_a_w + w_row * p.group_in);
    const device uint8_t *sr = wo_a_s + w_row * gpr;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float a8 = 0.0f, a9 = 0.0f, a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f, a14 = 0.0f, a15 = 0.0f;

    for (uint j = uint(lane); j < n16; j += 32u) {
        uint4 q = w16[j];
        float sc = ds41_ue8m0_x256(sr[j >> 1u]);
        float4 f0 = ds41_mx8_decode4_raw(q.x), f1 = ds41_mx8_decode4_raw(q.y);
        float4 f2 = ds41_mx8_decode4_raw(q.z), f3 = ds41_mx8_decode4_raw(q.w);
        uint col = j << 4u;
        #define DS_OGRP_ACC(IDX, ACC) do { \
            if ((IDX) < M) { \
                const device uint4 *xp = (const device uint4 *)(x + ulong(IDX) * x_tok_stride + x_grp_off + col); \
                uint4 u0 = xp[0], u1 = xp[1]; \
                float dp = dot(f0, float4(as_type<bfloat4>(u0.xy))) + dot(f1, float4(as_type<bfloat4>(u0.zw))) \
                         + dot(f2, float4(as_type<bfloat4>(u1.xy))) + dot(f3, float4(as_type<bfloat4>(u1.zw))); \
                (ACC) = fma(dp, sc, (ACC)); \
            } \
        } while (0)
        DS_OGRP_ACC(0u, a0); DS_OGRP_ACC(1u, a1); DS_OGRP_ACC(2u, a2); DS_OGRP_ACC(3u, a3);
        DS_OGRP_ACC(4u, a4); DS_OGRP_ACC(5u, a5); DS_OGRP_ACC(6u, a6); DS_OGRP_ACC(7u, a7);
        if (M > 8u) {
            DS_OGRP_ACC(8u, a8);   DS_OGRP_ACC(9u, a9);   DS_OGRP_ACC(10u, a10); DS_OGRP_ACC(11u, a11);
            DS_OGRP_ACC(12u, a12); DS_OGRP_ACC(13u, a13); DS_OGRP_ACC(14u, a14); DS_OGRP_ACC(15u, a15);
        }
        #undef DS_OGRP_ACC
    }

    #define DS_OGRP_STORE(IDX, ACC) do { \
        if ((IDX) < M) { \
            float s = simd_sum((ACC)); \
            if (lane == 0u) out_f32[(ulong(IDX) * p.o_groups + grp) * p.o_lora_rank + r_out] = s; \
        } \
    } while (0)
    DS_OGRP_STORE(0u, a0); DS_OGRP_STORE(1u, a1); DS_OGRP_STORE(2u, a2); DS_OGRP_STORE(3u, a3);
    DS_OGRP_STORE(4u, a4); DS_OGRP_STORE(5u, a5); DS_OGRP_STORE(6u, a6); DS_OGRP_STORE(7u, a7);
    if (M > 8u) {
        DS_OGRP_STORE(8u, a8);   DS_OGRP_STORE(9u, a9);   DS_OGRP_STORE(10u, a10); DS_OGRP_STORE(11u, a11);
        DS_OGRP_STORE(12u, a12); DS_OGRP_STORE(13u, a13); DS_OGRP_STORE(14u, a14); DS_OGRP_STORE(15u, a15);
    }
    #undef DS_OGRP_STORE
}

/* (8c) Compile-Time M-Specialized (CM=2..8) 0-ULP MXFP8 Grouped wo_a (0 spill!) */
template <uint CM>
inline void ds41_mx8_ogrp_mc_core(
    const device bfloat *x, const device uint8_t *wo_a_w, const device uint8_t *wo_a_s,
    device float *out_f32, constant Ds41OGroupP &p, uint2 tgid, ushort sg, ushort lane)
{
    #pragma clang fp contract(off)
    const uint grp = tgid.y;
    const uint r_out = tgid.x * 4u + uint(sg);
    if (grp >= p.o_groups || r_out >= p.o_lora_rank) return;
    const uint n16 = p.group_in >> 4u;
    const uint gpr = p.group_in >> 5u;
    const ulong x_tok_stride = ulong(p.o_groups) * p.group_in;
    const ulong x_grp_off = ulong(grp) * p.group_in;
    const ulong w_row = ulong(grp) * p.o_lora_rank + r_out;
    const device uint4 *w16 = (const device uint4 *)(wo_a_w + w_row * p.group_in);
    const device uint8_t *sr = wo_a_s + w_row * gpr;
    float acc[CM];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < CM; ++m) acc[m] = 0.0f;
    for (uint j = uint(lane); j < n16; j += 32u) {
        uint4 q = w16[j];
        float sc = ds41_ue8m0_x256(sr[j >> 1u]);
        float4 f0 = ds41_mx8_decode4_raw(q.x), f1 = ds41_mx8_decode4_raw(q.y);
        float4 f2 = ds41_mx8_decode4_raw(q.z), f3 = ds41_mx8_decode4_raw(q.w);
        uint col = j << 4u;
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < CM; ++m) {
            const device uint4 *xp = (const device uint4 *)(x + ulong(m) * x_tok_stride + x_grp_off + col);
            uint4 u0 = xp[0], u1 = xp[1];
            float dp = dot(f0, float4(as_type<bfloat4>(u0.xy))) + dot(f1, float4(as_type<bfloat4>(u0.zw)))
                     + dot(f2, float4(as_type<bfloat4>(u1.xy))) + dot(f3, float4(as_type<bfloat4>(u1.zw)));
            acc[m] = fma(dp, sc, acc[m]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < CM; ++m) {
        float s = simd_sum(acc[m]);
        if (lane == 0u) out_f32[(ulong(m) * p.o_groups + grp) * p.o_lora_rank + r_out] = s;
    }
}

#define DS41_DEF_MX8_OGRP_MC(CM) \
kernel void be_ds41_mxfp8_o_grp_mc##CM( \
    const device bfloat *x [[buffer(0)]], const device uint8_t *wo_a_w [[buffer(1)]], \
    const device uint8_t *wo_a_s [[buffer(2)]], device float *out_f32 [[buffer(3)]], \
    constant Ds41OGroupP &p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]], \
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) \
{ ds41_mx8_ogrp_mc_core<CM##u>(x, wo_a_w, wo_a_s, out_f32, p, tgid, sg, lane); }
DS41_DEF_MX8_OGRP_MC(2) DS41_DEF_MX8_OGRP_MC(3) DS41_DEF_MX8_OGRP_MC(4) DS41_DEF_MX8_OGRP_MC(5)
DS41_DEF_MX8_OGRP_MC(6) DS41_DEF_MX8_OGRP_MC(7) DS41_DEF_MX8_OGRP_MC(8)
#undef DS41_DEF_MX8_OGRP_MC

/* (9) Vectorized 0-ULP M=1..16 BF16 Linear (2 rows/SG on M=1, single-pass weight read M<=16, 0 B TG, GOLD!) */
struct Ds41Bf16LinP { uint M; uint N; uint K; uint out_mode; };

kernel void be_ds41_bf16_gemv_m1_m8(
    const device bfloat *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y_f32 [[buffer(2)]],
    device bfloat *y_bf16 [[buffer(3)]],
    constant Ds41Bf16LinP &p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    #pragma clang fp contract(off)
    const uint M = min(p.M, 16u);
    if (M == 0u) return;
    const uint n8 = p.K >> 3u;
    const device float4 *x4 = (const device float4 *)x;

    if (M == 1u && (p.N & 1u) == 0u) {
        const uint r0 = (tgid * 4u + uint(sg)) * 2u;
        if (r0 >= p.N) return;
        const device uint4 *w0 = (const device uint4 *)(w + ulong(r0) * p.K);
        const device uint4 *w1 = (const device uint4 *)(w + ulong(r0 + 1u) * p.K);
        float a0 = 0.0f, a1 = 0.0f;
        for (uint b = uint(lane); b < n8; b += 32u) {
            float4 x0 = x4[b * 2u + 0u], x1 = x4[b * 2u + 1u];
            uint4 u0 = w0[b];
            a0 += dot(float4(as_type<bfloat4>(u0.xy)), x0) + dot(float4(as_type<bfloat4>(u0.zw)), x1);
            uint4 u1 = w1[b];
            a1 += dot(float4(as_type<bfloat4>(u1.xy)), x0) + dot(float4(as_type<bfloat4>(u1.zw)), x1);
        }
        float v0 = simd_sum(a0), v1 = simd_sum(a1);
        if (lane == 0u) {
            if (p.out_mode == 0u || p.out_mode == 2u) { y_f32[r0] = v0; y_f32[r0 + 1u] = v1; }
            if (p.out_mode == 1u || p.out_mode == 2u) { y_bf16[r0] = bfloat(v0); y_bf16[r0 + 1u] = bfloat(v1); }
        }
        return;
    }

    const uint r = tgid * 4u + uint(sg);
    if (r >= p.N) return;
    const device uint4 *w8 = (const device uint4 *)(w + ulong(r) * p.K);
    const uint x_stride4 = p.K >> 2u;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float a8 = 0.0f, a9 = 0.0f, a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f, a14 = 0.0f, a15 = 0.0f;

    for (uint b = uint(lane); b < n8; b += 32u) {
        uint4 u = w8[b];
        float4 f0 = float4(as_type<bfloat4>(u.xy));
        float4 f1 = float4(as_type<bfloat4>(u.zw));
        uint xb = b * 2u;
        #define DS_BF_ACC(IDX, ACC) do { \
            if ((IDX) < M) { \
                const device float4 *xr = x4 + ulong(IDX) * x_stride4 + xb; \
                (ACC) += dot(f0, xr[0]) + dot(f1, xr[1]); \
            } \
        } while (0)
        DS_BF_ACC(0u, a0); DS_BF_ACC(1u, a1); DS_BF_ACC(2u, a2); DS_BF_ACC(3u, a3);
        DS_BF_ACC(4u, a4); DS_BF_ACC(5u, a5); DS_BF_ACC(6u, a6); DS_BF_ACC(7u, a7);
        if (M > 8u) {
            DS_BF_ACC(8u, a8);   DS_BF_ACC(9u, a9);   DS_BF_ACC(10u, a10); DS_BF_ACC(11u, a11);
            DS_BF_ACC(12u, a12); DS_BF_ACC(13u, a13); DS_BF_ACC(14u, a14); DS_BF_ACC(15u, a15);
        }
        #undef DS_BF_ACC
    }

    #define DS_BF_STORE(IDX, ACC) do { \
        if ((IDX) < M) { \
            float v = simd_sum((ACC)); \
            if (lane == 0u) { \
                ulong off = ulong(IDX) * p.N + r; \
                if (p.out_mode == 0u || p.out_mode == 2u) y_f32[off] = v; \
                if (p.out_mode == 1u || p.out_mode == 2u) y_bf16[off] = bfloat(v); \
            } \
        } \
    } while (0)
    DS_BF_STORE(0u, a0); DS_BF_STORE(1u, a1); DS_BF_STORE(2u, a2); DS_BF_STORE(3u, a3);
    DS_BF_STORE(4u, a4); DS_BF_STORE(5u, a5); DS_BF_STORE(6u, a6); DS_BF_STORE(7u, a7);
    if (M > 8u) {
        DS_BF_STORE(8u, a8);   DS_BF_STORE(9u, a9);   DS_BF_STORE(10u, a10); DS_BF_STORE(11u, a11);
        DS_BF_STORE(12u, a12); DS_BF_STORE(13u, a13); DS_BF_STORE(14u, a14); DS_BF_STORE(15u, a15);
    }
    #undef DS_BF_STORE
}

/* (10) Vectorized 0-ULP M=1..8 Affine 6-bit (and 2/4/8-bit) Linear + Optional Fused Argmax (TG = 32 B, GOLD!)
 *      Reads `head` (517 MB) ONCE across M=1..8 -> 5x faster DSpark verify & 4x faster DSpark draft! */
struct Ds41AffLinP {
    uint M; uint N; uint K; uint bits;
    uint gs_shift; uint wpr; uint write_logits; uint write_argmax;
};

inline float ds41_aff_dot16_u32(uint bits, const device uint *wr, uint c0, float4 x0, float4 x1, float4 x2, float4 x3,
                                float sc, float bi) {
    #pragma clang fp contract(off)
    float xs = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w)
             + (x2.x + x2.y + x2.z + x2.w) + (x3.x + x3.y + x3.z + x3.w);
    float dq = 0.0f;
    if (bits == 6u) {
        /* 16 x 6 bits = 96 bits = 3 uint32 words! */
        uint wi = (c0 >> 4u) * 3u;
        uint w0 = wr[wi + 0u], w1 = wr[wi + 1u], w2 = wr[wi + 2u];
        float4 q0(float(w0 & 63u), float((w0 >> 6u) & 63u), float((w0 >> 12u) & 63u), float((w0 >> 18u) & 63u));
        float4 q1(float((w0 >> 24u) & 63u), float(((w0 >> 30u) | (w1 << 2u)) & 63u), float((w1 >> 4u) & 63u), float((w1 >> 10u) & 63u));
        float4 q2(float((w1 >> 16u) & 63u), float((w1 >> 22u) & 63u), float(((w1 >> 28u) | (w2 << 4u)) & 63u), float((w2 >> 2u) & 63u));
        float4 q3(float((w2 >> 8u) & 63u), float((w2 >> 14u) & 63u), float((w2 >> 20u) & 63u), float((w2 >> 26u) & 63u));
        dq = dot(q0, x0) + dot(q1, x1) + dot(q2, x2) + dot(q3, x3);
    } else if (bits == 4u) {
        uint2 w01 = *(const device uint2 *)(wr + (c0 >> 3u));
        float4 q0(float(w01.x & 15u), float((w01.x >> 4u) & 15u), float((w01.x >> 8u) & 15u), float((w01.x >> 12u) & 15u));
        float4 q1(float((w01.x >> 16u) & 15u), float((w01.x >> 20u) & 15u), float((w01.x >> 24u) & 15u), float((w01.x >> 28u) & 15u));
        float4 q2(float(w01.y & 15u), float((w01.y >> 4u) & 15u), float((w01.y >> 8u) & 15u), float((w01.y >> 12u) & 15u));
        float4 q3(float((w01.y >> 16u) & 15u), float((w01.y >> 20u) & 15u), float((w01.y >> 24u) & 15u), float((w01.y >> 28u) & 15u));
        dq = dot(q0, x0) + dot(q1, x1) + dot(q2, x2) + dot(q3, x3);
    } else if (bits == 8u) {
        uint4 wq = *(const device uint4 *)(wr + (c0 >> 2u));
        float4 q0(float(wq.x & 255u), float((wq.x >> 8u) & 255u), float((wq.x >> 16u) & 255u), float(wq.x >> 24u));
        float4 q1(float(wq.y & 255u), float((wq.y >> 8u) & 255u), float((wq.y >> 16u) & 255u), float(wq.y >> 24u));
        float4 q2(float(wq.z & 255u), float((wq.z >> 8u) & 255u), float((wq.z >> 16u) & 255u), float(wq.z >> 24u));
        float4 q3(float(wq.w & 255u), float((wq.w >> 8u) & 255u), float((wq.w >> 16u) & 255u), float(wq.w >> 24u));
        dq = dot(q0, x0) + dot(q1, x1) + dot(q2, x2) + dot(q3, x3);
    } else {
        uint w0 = wr[c0 >> 4u];
        float4 q0(float(w0 & 3u), float((w0 >> 2u) & 3u), float((w0 >> 4u) & 3u), float((w0 >> 6u) & 3u));
        float4 q1(float((w0 >> 8u) & 3u), float((w0 >> 10u) & 3u), float((w0 >> 12u) & 3u), float((w0 >> 14u) & 3u));
        float4 q2(float((w0 >> 16u) & 3u), float((w0 >> 18u) & 3u), float((w0 >> 20u) & 3u), float((w0 >> 22u) & 3u));
        float4 q3(float((w0 >> 24u) & 3u), float((w0 >> 26u) & 3u), float((w0 >> 28u) & 3u), float((w0 >> 30u) & 3u));
        dq = dot(q0, x0) + dot(q1, x1) + dot(q2, x2) + dot(q3, x3);
    }
    return fma(dq, sc, bi * xs);
}

kernel void be_ds41_aff_gemv_m1_m8(
    const device uint *w [[buffer(0)]],
    const device bfloat *scales [[buffer(1)]],
    const device bfloat *biases [[buffer(2)]],
    const device float *x [[buffer(3)]],
    device float *y_f32 [[buffer(4)]],
    device float *part_val [[buffer(5)]],
    device int *part_id [[buffer(6)]],
    constant Ds41AffLinP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 grid_sz [[threadgroups_per_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    #pragma clang fp contract(off)
    const uint row0 = tgid.y * 8u;
    if (row0 >= p.M) return;
    const uint M = min(8u, p.M - row0);
    const uint grid_x = grid_sz.x;
    const uint gpr = p.K >> p.gs_shift;
    const uint n16 = p.K >> 4u;
    const uint x_stride4 = p.K >> 2u;
    const device float4 *x4 = (const device float4 *)x + ulong(row0) * x_stride4;

    threadgroup float tg_v[8][5]; /* 160 B (stride-5 -> 0 BC!) */
    threadgroup int tg_i[8][5];   /* 160 B -> 320 B (GOLD, 0 B alloca!) */

    float bv0 = -INFINITY, bv1 = -INFINITY, bv2 = -INFINITY, bv3 = -INFINITY;
    float bv4 = -INFINITY, bv5 = -INFINITY, bv6 = -INFINITY, bv7 = -INFINITY;
    int bi0 = -1, bi1 = -1, bi2 = -1, bi3 = -1, bi4 = -1, bi5 = -1, bi6 = -1, bi7 = -1;

    for (uint r = tgid.x * 4u + uint(sg); r < p.N; r += grid_x * 4u) {
        const device uint *wr = w + ulong(r) * p.wpr;
        const device bfloat *sr = scales + ulong(r) * gpr;
        const device bfloat *br = biases + ulong(r) * gpr;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

        for (uint b = uint(lane); b < n16; b += 32u) {
            uint c0 = b << 4u;
            uint g = c0 >> p.gs_shift;
            float sc = float(sr[g]), bi = float(br[g]);
            float4 q0, q1, q2, q3;
            if (p.bits == 6u) {
                uint wi = b * 3u;
                uint w0 = wr[wi + 0u], w1 = wr[wi + 1u], w2 = wr[wi + 2u];
                q0 = float4(float(w0 & 63u), float((w0 >> 6u) & 63u), float((w0 >> 12u) & 63u), float((w0 >> 18u) & 63u));
                q1 = float4(float((w0 >> 24u) & 63u), float(((w0 >> 30u) | (w1 << 2u)) & 63u), float((w1 >> 4u) & 63u), float((w1 >> 10u) & 63u));
                q2 = float4(float((w1 >> 16u) & 63u), float((w1 >> 22u) & 63u), float(((w1 >> 28u) | (w2 << 4u)) & 63u), float((w2 >> 2u) & 63u));
                q3 = float4(float((w2 >> 8u) & 63u), float((w2 >> 14u) & 63u), float((w2 >> 20u) & 63u), float((w2 >> 26u) & 63u));
            } else if (p.bits == 4u) {
                uint2 w01 = *(const device uint2 *)(wr + (b << 1u));
                q0 = float4(float(w01.x & 15u), float((w01.x >> 4u) & 15u), float((w01.x >> 8u) & 15u), float((w01.x >> 12u) & 15u));
                q1 = float4(float((w01.x >> 16u) & 15u), float((w01.x >> 20u) & 15u), float((w01.x >> 24u) & 15u), float((w01.x >> 28u) & 15u));
                q2 = float4(float(w01.y & 15u), float((w01.y >> 4u) & 15u), float((w01.y >> 8u) & 15u), float((w01.y >> 12u) & 15u));
                q3 = float4(float((w01.y >> 16u) & 15u), float((w01.y >> 20u) & 15u), float((w01.y >> 24u) & 15u), float((w01.y >> 28u) & 15u));
            } else if (p.bits == 8u) {
                uint4 wq = *(const device uint4 *)(wr + (b << 2u));
                q0 = float4(float(wq.x & 255u), float((wq.x >> 8u) & 255u), float((wq.x >> 16u) & 255u), float(wq.x >> 24u));
                q1 = float4(float(wq.y & 255u), float((wq.y >> 8u) & 255u), float((wq.y >> 16u) & 255u), float(wq.y >> 24u));
                q2 = float4(float(wq.z & 255u), float((wq.z >> 8u) & 255u), float((wq.z >> 16u) & 255u), float(wq.z >> 24u));
                q3 = float4(float(wq.w & 255u), float((wq.w >> 8u) & 255u), float((wq.w >> 16u) & 255u), float(wq.w >> 24u));
            } else {
                uint w0 = wr[b];
                q0 = float4(float(w0 & 3u), float((w0 >> 2u) & 3u), float((w0 >> 4u) & 3u), float((w0 >> 6u) & 3u));
                q1 = float4(float((w0 >> 8u) & 3u), float((w0 >> 10u) & 3u), float((w0 >> 12u) & 3u), float((w0 >> 14u) & 3u));
                q2 = float4(float((w0 >> 16u) & 3u), float((w0 >> 18u) & 3u), float((w0 >> 20u) & 3u), float((w0 >> 22u) & 3u));
                q3 = float4(float((w0 >> 24u) & 3u), float((w0 >> 26u) & 3u), float((w0 >> 28u) & 3u), float((w0 >> 30u) & 3u));
            }
            uint xb = b * 4u;
            #define DS_AFF_ACC(IDX, ACC) do { \
                if ((IDX) < M) { \
                    const device float4 *xr = x4 + ulong(IDX) * x_stride4 + xb; \
                    float4 x0 = xr[0], x1 = xr[1], x2 = xr[2], x3 = xr[3]; \
                    float xs = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w) \
                             + (x2.x + x2.y + x2.z + x2.w) + (x3.x + x3.y + x3.z + x3.w); \
                    float dq = dot(q0, x0) + dot(q1, x1) + dot(q2, x2) + dot(q3, x3); \
                    (ACC) += fma(dq, sc, bi * xs); \
                } \
            } while (0)
            DS_AFF_ACC(0u, a0); DS_AFF_ACC(1u, a1); DS_AFF_ACC(2u, a2); DS_AFF_ACC(3u, a3);
            DS_AFF_ACC(4u, a4); DS_AFF_ACC(5u, a5); DS_AFF_ACC(6u, a6); DS_AFF_ACC(7u, a7);
            #undef DS_AFF_ACC
        }

        #define DS_AFF_EMIT(IDX, ACC, BV, BI) do { \
            if ((IDX) < M) { \
                float v = simd_sum((ACC)); \
                if (lane == 0u) { \
                    if (p.write_logits != 0u) y_f32[ulong(row0 + (IDX)) * p.N + r] = v; \
                    if (p.write_argmax != 0u && ds41_better_cand(v, int(r), (BV), (BI))) { \
                        (BV) = v; (BI) = int(r); \
                    } \
                } \
            } \
        } while (0)
        DS_AFF_EMIT(0u, a0, bv0, bi0); DS_AFF_EMIT(1u, a1, bv1, bi1);
        DS_AFF_EMIT(2u, a2, bv2, bi2); DS_AFF_EMIT(3u, a3, bv3, bi3);
        DS_AFF_EMIT(4u, a4, bv4, bi4); DS_AFF_EMIT(5u, a5, bv5, bi5);
        DS_AFF_EMIT(6u, a6, bv6, bi6); DS_AFF_EMIT(7u, a7, bv7, bi7);
        #undef DS_AFF_EMIT
    }

    if (p.write_argmax != 0u) {
        if (lane == 0u) {
            if (M > 0u) { tg_v[0][sg] = bv0; tg_i[0][sg] = bi0; }
            if (M > 1u) { tg_v[1][sg] = bv1; tg_i[1][sg] = bi1; }
            if (M > 2u) { tg_v[2][sg] = bv2; tg_i[2][sg] = bi2; }
            if (M > 3u) { tg_v[3][sg] = bv3; tg_i[3][sg] = bi3; }
            if (M > 4u) { tg_v[4][sg] = bv4; tg_i[4][sg] = bi4; }
            if (M > 5u) { tg_v[5][sg] = bv5; tg_i[5][sg] = bi5; }
            if (M > 6u) { tg_v[6][sg] = bv6; tg_i[6][sg] = bi6; }
            if (M > 7u) { tg_v[7][sg] = bv7; tg_i[7][sg] = bi7; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && uint(lane) < M) {
            float bval = tg_v[lane][0]; int bid = tg_i[lane][0];
            #pragma clang loop unroll(full)
            for (uint s = 1u; s < 4u; ++s) {
                if (ds41_better_cand(tg_v[lane][s], tg_i[lane][s], bval, bid)) {
                    bval = tg_v[lane][s]; bid = tg_i[lane][s];
                }
            }
            part_val[ulong(row0 + uint(lane)) * grid_x + tgid.x] = bval;
            part_id[ulong(row0 + uint(lane)) * grid_x + tgid.x] = bid;
        }
    }
}

/* (11) Multi-Row Parallel GPU Argmax (stage 1: 64 TGs/row; stage 2: 1 TG/row, TG = 64 B, GOLD!) */
struct Ds41ArgmaxP { uint M; uint V; uint parts; uint pad0; };

kernel void be_ds41_argmax_rows_stage1(
    const device float *logits [[buffer(0)]],
    device float *part_val [[buffer(1)]],
    device int *part_id [[buffer(2)]],
    constant Ds41ArgmaxP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint part = tgid.x, m = tgid.y;
    if (part >= p.parts || m >= p.M) return;
    threadgroup float sv[8];
    threadgroup int si[8];
    const device float *row = logits + ulong(m) * p.V;
    float bv = -INFINITY; int bi = -1;
    uint stride = p.parts * 256u;
    for (uint v = part * 256u + uint(tid); v < p.V; v += stride) {
        float val = row[v];
        if (ds41_better_cand(val, int(v), bv, bi)) { bv = val; bi = int(v); }
    }
    #define DS_AMX_SH(OFF) { \
        float ov = simd_shuffle_xor(bv, ushort(OFF)); \
        int oi = simd_shuffle_xor(bi, ushort(OFF)); \
        if (ds41_better_cand(ov, oi, bv, bi)) { bv = ov; bi = oi; } \
    }
    DS_AMX_SH(16); DS_AMX_SH(8); DS_AMX_SH(4); DS_AMX_SH(2); DS_AMX_SH(1);
    if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        bv = (lane < 8u) ? sv[lane] : -INFINITY;
        bi = (lane < 8u) ? si[lane] : -1;
        DS_AMX_SH(4); DS_AMX_SH(2); DS_AMX_SH(1);
        if (lane == 0u) {
            part_val[ulong(m) * p.parts + part] = bv;
            part_id[ulong(m) * p.parts + part] = bi;
        }
    }
    #undef DS_AMX_SH
}

kernel void be_ds41_argmax_rows_reduce(
    const device float *part_val [[buffer(0)]],
    const device int *part_id [[buffer(1)]],
    device int *out_ids [[buffer(2)]],
    constant Ds41ArgmaxP &p [[buffer(3)]],
    uint m [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    if (m >= p.M) return;
    threadgroup float sv[8];
    threadgroup int si[8];
    float bv = -INFINITY; int bi = -1;
    const device float *pv = part_val + ulong(m) * p.parts;
    const device int *pi = part_id + ulong(m) * p.parts;
    for (uint i = uint(tid); i < p.parts; i += 256u) {
        if (ds41_better_cand(pv[i], pi[i], bv, bi)) { bv = pv[i]; bi = pi[i]; }
    }
    #define DS_AMR_SH(OFF) { \
        float ov = simd_shuffle_xor(bv, ushort(OFF)); \
        int oi = simd_shuffle_xor(bi, ushort(OFF)); \
        if (ds41_better_cand(ov, oi, bv, bi)) { bv = ov; bi = oi; } \
    }
    DS_AMR_SH(16); DS_AMR_SH(8); DS_AMR_SH(4); DS_AMR_SH(2); DS_AMR_SH(1);
    if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        bv = (lane < 8u) ? sv[lane] : -INFINITY;
        bi = (lane < 8u) ? si[lane] : -1;
        DS_AMR_SH(4); DS_AMR_SH(2); DS_AMR_SH(1);
        if (lane == 0u) out_ids[m] = (bi >= 0) ? bi : 0;
    }
    #undef DS_AMR_SH
}

/* (12) Wave 23A Round 2 Ultra-Fast FP16 Pre-Rotate + Unique-Expert Dedup + 32-Col JANGT Decode/Verify!
 *      - `be_ds41_jangtq2_rot_dec` emits pre-scaled half x_rot_h + row_sc + precomputed float2 x_sum_eo
 *      - ZERO fabs/log2/exp2/div/se/so inside pair_fast/down_fast K-loops!
 *      - `be_ds41_moe_dedup_m8` deduplicates M=2..8 verify experts so EVERY unique expert is read & decoded ONCE!
 *      - Shared `ds41_unpack16_jt` + `ds41_dot8_h2` guarantees 100% 0-ULP M=1 == M=2..8 parity! */
struct Ds41JangRotDecP {
    uint M; uint K; uint experts; uint topk;
    uint outliers; uint has_cs; uint has_outliers; uint use_h32;
    uint is_down; uint pad0; uint pad1; uint pad2;
};

kernel void be_ds41_jangtq2_rot_dec(
    const device float *x [[buffer(0)]],
    const device float *su [[buffer(1)]],
    const device float *cs [[buffer(2)]],
    const device int *ocol [[buffer(3)]],
    const device int *route_ids [[buffer(4)]],
    device half *x_rot_h [[buffer(5)]],
    device float *x_row_sc [[buffer(6)]],
    device float2 *x_sum_eo [[buffer(7)]],
    constant Ds41JangRotDecP &p [[buffer(8)]],
    uint route [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    #pragma clang fp contract(off)
    uint routes = p.M * p.topk;
    if (route >= routes) return;
    int e_id = route_ids[route];
    if (e_id < 0 || uint(e_id) >= p.experts) {
        if (sg == 0u && lane == 0u) { x_row_sc[route] = 1.0f; x_sum_eo[route] = float2(0.0f); }
        return;
    }
    uint expert = uint(e_id);
    uint src_row = (p.is_down != 0u) ? route : (route / p.topk);
    const device float *xr = x + ulong(src_row) * p.K;
    device half *dst = x_rot_h + ulong(route) * p.K;

    threadgroup int tg_oc[32];    /* 128 B */
    threadgroup float tg_am[4];   /*  16 B */
    threadgroup float2 tg_eo[4];  /*  32 B -> 176 B (GOLD!) */
    uint tid = uint(sg) * 32u + uint(lane);
    uint n_out = min(p.outliers, 32u);
    if (p.use_h32 == 0u && p.has_outliers != 0u && tid < n_out) {
        tg_oc[tid] = ocol[ulong(expert) * p.outliers + tid];
    }
    const device float *cs_e = cs + ulong(expert) * p.K;
    float am = 0.0f;
    for (uint j = tid * 4u; j < p.K; j += 512u) {
        float4 xv = *(const device float4 *)(xr + j);
        if (p.use_h32 == 0u && p.has_cs != 0u) xv *= *(const device float4 *)(cs_e + j);
        am = max(am, max(max(fabs(xv.x), fabs(xv.y)), max(fabs(xv.z), fabs(xv.w))));
    }
    am = simd_max(am);
    if (lane == 0u) tg_am[sg] = am;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r_am = max(max(tg_am[0], tg_am[1]), max(tg_am[2], tg_am[3])) * 512.0f;
    float sc = ds41_half_step_scale(r_am);
    float inv_sc = (sc == 1.0f) ? 1.0f : (1.0f / sc);
    if (tid == 0u) x_row_sc[route] = sc;

    float se = 0.0f, so = 0.0f;
    if (p.use_h32 != 0u) {
        uint nblk = p.K >> 5u;
        for (uint b = uint(sg); b < nblk; b += 4u) {
            uint col = b * 32u + uint(lane);
            half hv = ds41_clamp_half(ds41_fwht32_fp32(xr[col] * inv_sc, lane));
            dst[col] = hv;
            if ((col & 1u) == 0u) se += float(hv);
            else                  so += float(hv);
        }
    } else {
        uint nblk = p.K >> 7u;
        for (uint b = uint(sg); b < nblk; b += 4u) {
            uint col4 = b * 128u + uint(lane) * 4u;
            float4 sv = *(const device float4 *)(su + col4);
            if (p.has_cs != 0u) sv *= *(const device float4 *)(cs_e + col4);
            float4 vv = *(const device float4 *)(xr + col4) * (sv * inv_sc);
            float v0 = vv.x, v1 = vv.y, v2 = vv.z, v3 = vv.w;
            if (p.has_outliers != 0u) {
                for (uint o = 0u; o < p.outliers; ++o) {
                    int c = (o < 32u) ? tg_oc[o] : ocol[ulong(expert) * p.outliers + o];
                    if (c >= 0 && (uint(c) >> 7u) == b) {
                        if (uint(c) == col4 + 0u) v0 = 0.0f;
                        if (uint(c) == col4 + 1u) v1 = 0.0f;
                        if (uint(c) == col4 + 2u) v2 = 0.0f;
                        if (uint(c) == col4 + 3u) v3 = 0.0f;
                    }
                }
            }
            ds41_fwht128_fp32(v0, v1, v2, v3, lane);
            half4 hv = half4(ds41_clamp_half(v0), ds41_clamp_half(v1), ds41_clamp_half(v2), ds41_clamp_half(v3));
            *(device half4 *)(dst + col4) = hv;
            se += float(hv.x) + float(hv.z);
            so += float(hv.y) + float(hv.w);
        }
    }
    se = simd_sum(se); so = simd_sum(so);
    if (lane == 0u) tg_eo[sg] = float2(se, so);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        x_sum_eo[route] = tg_eo[0] + tg_eo[1] + tg_eo[2] + tg_eo[3];
    }
}

/* Unique-expert deduplicator for M=2..16 verify (<= 96 routes, 1 TG of 32 threads, TG = 768 B, GOLD!) */
struct Ds41DedupM8P { uint routes; uint experts; uint tgs_gu; uint tgs_dn; };

kernel void be_ds41_moe_dedup_m8(
    const device int *route_ids [[buffer(0)]],
    device int *u_exp [[buffer(1)]],       /* [96] */
    device int *u_routes [[buffer(2)]],    /* [96 * 16] */
    device uint *u_cnt [[buffer(3)]],      /* [96] */
    device uint *ind_args [[buffer(4)]],   /* [6]: {tgs_gu, n_uniq, 1, tgs_dn, n_uniq, 1} */
    constant Ds41DedupM8P &p [[buffer(5)]],
    ushort lane [[thread_index_in_simdgroup]])
{
    threadgroup int tg_exp[96];
    threadgroup uint tg_cnt[96];
    if (lane == 0u) {
        uint n_uniq = 0u;
        uint n_r = min(p.routes, 96u);
        for (uint r = 0u; r < n_r; ++r) {
            int e = route_ids[r];
            uint found = n_uniq;
            for (uint u = 0u; u < n_uniq; ++u) {
                if (tg_exp[u] == e) { found = u; break; }
            }
            if (found == n_uniq) {
                tg_exp[n_uniq] = e;
                tg_cnt[n_uniq] = 1u;
                u_exp[n_uniq] = e;
                u_routes[n_uniq * 16u] = int(r);
                u_cnt[n_uniq] = 1u;
                n_uniq++;
            } else {
                uint c = tg_cnt[found];
                if (c < 16u) {
                    u_routes[found * 16u + c] = int(r);
                    tg_cnt[found] = c + 1u;
                    u_cnt[found] = c + 1u;
                }
            }
        }
        ind_args[0] = p.tgs_gu; ind_args[1] = n_uniq; ind_args[2] = 1u;
        ind_args[3] = p.tgs_dn; ind_args[4] = n_uniq; ind_args[5] = 1u;
    }
}

/* Vectorized float4 Exact 0-ULP weighted combine + shared add -> BF16 matching M=1 down_fast FMA order! */
kernel void be_ds41_moe_dedup_scatter(
    const device float *route_dn [[buffer(0)]], /* [routes, D] */
    const device float *route_w [[buffer(1)]],  /* [routes] */
    const device float *sh_out [[buffer(2)]],   /* [M, D] */
    device bfloat *out_bf16 [[buffer(3)]],      /* [M, D] */
    constant uint4 &p [[buffer(4)]],            /* (M, D, topk, has_shared) */
    uint2 gid [[thread_position_in_grid]])
{
    #pragma clang fp contract(off)
    uint d4 = gid.x * 4u, m = gid.y;
    if (d4 >= p.y || m >= p.x) return;
    float4 total(0.0f);
    for (uint s = 0u; s < p.z; ++s) {
        uint r = m * p.z + s;
        float4 dn4 = *(const device float4 *)(route_dn + ulong(r) * p.y + d4);
        total = fma(float4(route_w[r]), dn4, total);
    }
    if (p.w != 0u) total += *(const device float4 *)(sh_out + ulong(m) * p.y + d4);
    *(device bfloat4 *)(out_bf16 + ulong(m) * p.y + d4) = bfloat4(total);
}

/* By-value 16-col raw JANGT unpack + FP16x2 dot (0 B stack alloca, reused across deduped routes -> 0-ULP M1==M8!) */
struct Ds41Raw8 { half2 c0, c1, c2, c3, c4, c5, c6, c7; };

template <uint CODEC>
inline Ds41Raw8 ds41_unpack16_jt(const device uint *wr, uint first_col, uint words, uint mult) {
    Ds41Raw8 r;
    if (CODEC == 2u) {
        uint widx = first_col >> 5u;
        uint win = (first_col >> 4u) & 1u;
        uint w0 = wr[widx];
        uint w1 = (win != 0u && widx + 1u < words) ? wr[widx + 1u] : 0u;
        uint u0 = (win == 0u) ? w0 : ((w0 >> 16u) | (w1 << 16u));
        r.c0 = ds41_jangt_raw_code(u0 >> 0u,  mult); r.c1 = ds41_jangt_raw_code(u0 >> 2u,  mult);
        r.c2 = ds41_jangt_raw_code(u0 >> 4u,  mult); r.c3 = ds41_jangt_raw_code(u0 >> 6u,  mult);
        r.c4 = ds41_jangt_raw_code(u0 >> 8u,  mult); r.c5 = ds41_jangt_raw_code(u0 >> 10u, mult);
        r.c6 = ds41_jangt_raw_code(u0 >> 12u, mult); r.c7 = ds41_jangt_raw_code(u0 >> 14u, mult);
    } else if (CODEC == 3u) {
        uint bit0 = (first_col >> 1u) * 3u;
        uint widx = bit0 >> 5u, rem = bit0 & 31u;
        uint w0 = wr[widx];
        uint w1 = (rem != 0u && widx + 1u < words) ? wr[widx + 1u] : 0u;
        uint u0 = (rem == 0u) ? w0 : ((w0 >> rem) | (w1 << (32u - rem)));
        r.c0 = ds41_jangt_raw_code(u0 >> 0u,  mult); r.c1 = ds41_jangt_raw_code(u0 >> 2u,  mult);
        r.c2 = ds41_jangt_raw_code(u0 >> 6u,  mult); r.c3 = ds41_jangt_raw_code(u0 >> 8u,  mult);
        r.c4 = ds41_jangt_raw_code(u0 >> 12u, mult); r.c5 = ds41_jangt_raw_code(u0 >> 14u, mult);
        r.c6 = ds41_jangt_raw_code(u0 >> 18u, mult); r.c7 = ds41_jangt_raw_code(u0 >> 20u, mult);
    } else if (CODEC == 4u) {
        uint widx = first_col >> 4u;
        uint w0 = wr[widx];
        uint w1 = (widx + 1u < words) ? wr[widx + 1u] : 0u;
        uint u1 = (w0 >> 24u) | (w1 << 8u);
        r.c0 = ds41_jangt_raw_code(w0 >> 0u,  mult); r.c1 = ds41_jangt_raw_code(w0 >> 4u,  mult);
        r.c2 = ds41_jangt_raw_code(w0 >> 8u,  mult); r.c3 = ds41_jangt_raw_code(w0 >> 12u, mult);
        r.c4 = ds41_jangt_raw_code(w0 >> 16u, mult); r.c5 = ds41_jangt_raw_code(w0 >> 20u, mult);
        r.c6 = ds41_jangt_raw_code(u1 >> 0u,  mult); r.c7 = ds41_jangt_raw_code(u1 >> 4u,  mult);
    } else if (CODEC == 5u) {
        uint bit0 = (first_col >> 1u) * 5u;
        uint word0 = bit0 >> 5u, sh0 = bit0 & 31u;
        uint w0 = wr[word0];
        uint w1 = (word0 + 1u < words) ? wr[word0 + 1u] : 0u;
        uint w2 = (sh0 > 16u && word0 + 2u < words) ? wr[word0 + 2u] : 0u;
        uint lsh = (32u - sh0) & 31u;
        uint v0 = (sh0 == 0u) ? w0 : ((w0 >> sh0) | (w1 << lsh));
        uint v1 = (sh0 == 0u) ? w1 : ((sh0 > 16u) ? ((w1 >> sh0) | (w2 << lsh)) : (w1 >> sh0));
        uint u1 = (v0 >> 24u) | (v1 << 8u);
        r.c0 = ds41_jangt_raw_code(v0 >> 0u,  mult); r.c1 = ds41_jangt_raw_code(v0 >> 4u,  mult);
        r.c2 = ds41_jangt_raw_code(v0 >> 10u, mult); r.c3 = ds41_jangt_raw_code(v0 >> 14u, mult);
        r.c4 = ds41_jangt_raw_code(v0 >> 20u, mult); r.c5 = ds41_jangt_raw_code(u1 >> 0u,  mult);
        r.c6 = ds41_jangt_raw_code(u1 >> 6u,  mult); r.c7 = ds41_jangt_raw_code(u1 >> 10u, mult);
    } else {
        uint bit0 = (first_col >> 1u) * 6u;
        uint word0 = bit0 >> 5u, sh0 = bit0 & 31u;
        uint w0 = wr[word0];
        uint w1 = (word0 + 1u < words) ? wr[word0 + 1u] : 0u;
        uint w2 = (sh0 != 0u && word0 + 2u < words) ? wr[word0 + 2u] : 0u;
        uint lsh = (32u - sh0) & 31u;
        uint v0 = (sh0 == 0u) ? w0 : ((w0 >> sh0) | (w1 << lsh));
        uint v1 = (sh0 == 0u) ? w1 : ((w1 >> sh0) | (w2 << lsh));
        uint u1 = (v0 >> 24u) | (v1 << 8u);
        r.c0 = ds41_jangt_raw_code(v0 >> 0u,  mult); r.c1 = ds41_jangt_raw_code(v0 >> 6u,  mult);
        r.c2 = ds41_jangt_raw_code(v0 >> 12u, mult); r.c3 = ds41_jangt_raw_code(v0 >> 18u, mult);
        r.c4 = ds41_jangt_raw_code(u1 >> 0u,  mult); r.c5 = ds41_jangt_raw_code(u1 >> 6u,  mult);
        r.c6 = ds41_jangt_raw_code(u1 >> 12u, mult); r.c7 = ds41_jangt_raw_code(u1 >> 18u, mult);
    }
    return r;
}

/* Native FP16x2 16-col dot (two 4-element half2 FMA chains -> float2, 11x-360x FP16 headroom via r_am*512, 0-ULP M1==M8!) */
inline float2 ds41_dot8_h2f(Ds41Raw8 w, half4 x0, half4 x1, half4 x2, half4 x3) {
    #pragma clang fp contract(off)
    half2 a0 = x0.xy * w.c0;
    a0 = fma(x0.zw, w.c1, a0);
    a0 = fma(x1.xy, w.c2, a0);
    a0 = fma(x1.zw, w.c3, a0);
    half2 a1 = x2.xy * w.c4;
    a1 = fma(x2.zw, w.c5, a1);
    a1 = fma(x3.xy, w.c6, a1);
    a1 = fma(x3.zw, w.c7, a1);
    return float2(a0) + float2(a1);
}

/* (12a) Ultra-Lean M=1 Pair Gate+Up+SwiGLU (1 row/SG = 4 rows/TG -> 2x occupancy & MLP, 0 B TG, GOLD, 0-ULP == dedup!)
 *       Grid: [ceil_div(I, 4), topk, 1], Group: [128, 1, 1] */
template <uint CODEC>
inline void ds41_jangt_pair_fast_core(
    const device half *x_rot_h, const device float *x_row_sc, const device float2 *x_sum_eo,
    const device float *x_orig, const device int *ocol,
    const device uint *w_gate, const device float *sc_gate, const device half *wo_gate,
    const device uint *w_up, const device float *sc_up, const device half *wo_up,
    const device int *route_ids, device float *inter_out, constant Ds41JangDecP &p,
    uint2 tgid, ushort sg, ushort lane)
{
    #pragma clang fp contract(off)
    const uint n0 = tgid.x * 4u + uint(sg);
    const uint route = tgid.y;
    if (route >= p.topk || n0 >= p.N) return;
    const int e_id = route_ids[route];
    if (e_id < 0 || uint(e_id) >= p.experts) {
        if (lane == 0u) inter_out[ulong(route) * p.N + n0] = NAN;
        return;
    }
    const uint expert = uint(e_id);
    const ulong ri0 = ulong(expert) * ulong(p.N) + n0;
    const device uint *wg0 = w_gate + ri0 * ulong(p.words);
    const device uint *wu0 = w_up   + ri0 * ulong(p.words);
    const device half4 *xh4 = (const device half4 *)(x_rot_h + ulong(route) * p.K);

    float ge0 = 0.0f, go0 = 0.0f, ue0 = 0.0f, uo0 = 0.0f;

    for (uint first = uint(lane) * 32u; first < p.K; first += 1024u) {
        const device half4 *xp = xh4 + (first >> 2u);
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
        float2 dg = ds41_dot8_h2f(ds41_unpack16_jt<CODEC>(wg0, first, p.words, p.mult), x0, x1, x2, x3)
                  + ds41_dot8_h2f(ds41_unpack16_jt<CODEC>(wg0, first + 16u, p.words, p.mult), x4, x5, x6, x7);
        float2 du = ds41_dot8_h2f(ds41_unpack16_jt<CODEC>(wu0, first, p.words, p.mult), x0, x1, x2, x3)
                  + ds41_dot8_h2f(ds41_unpack16_jt<CODEC>(wu0, first + 16u, p.words, p.mult), x4, x5, x6, x7);
        ge0 += dg.x; go0 += dg.y; ue0 += du.x; uo0 += du.y;
    }

    const float rsc = x_row_sc[route];
    const float2 seo = x_sum_eo[route];
    float dg = ((simd_sum(ge0) - p.mean0 * seo.x) * p.inv_std0 + (simd_sum(go0) - p.mean1 * seo.y) * p.inv_std1) * rsc;
    float du = ((simd_sum(ue0) - p.mean0 * seo.x) * p.inv_std0 + (simd_sum(uo0) - p.mean1 * seo.y) * p.inv_std1) * rsc;
    float eg = 0.0f, eu = 0.0f;
    if (p.has_outliers != 0u) {
        for (uint o = uint(lane); o < p.outliers; o += 32u) {
            int oc = ocol[ulong(expert) * p.outliers + o];
            if (oc >= 0 && uint(oc) < p.K) {
                float xv = x_orig[uint(oc)];
                eg = fma(xv, float(wo_gate[ri0 * ulong(p.outliers) + o]), eg);
                eu = fma(xv, float(wo_up[ri0 * ulong(p.outliers) + o]), eu);
            }
        }
        eg = simd_sum(eg); eu = simd_sum(eu);
    }
    if (lane == 0u) {
        inter_out[ulong(route) * p.N + n0] = ds41_clamped_swiglu(fma(dg, sc_gate[ri0], eg), fma(du, sc_up[ri0], eu), p.swiglu_limit);
    }
}

/* (12b) Low-Reg Unique-Expert Deduplicated M=2..8 Pair Gate+Up+SwiGLU (1 row/SG = 4 rows/TG, FP16x2 dot, cnt==1 fast path, 0-ULP M1==M8!)
 *       Indirect Grid: [ceil_div(I, 4), n_uniq, 1], Group: [128, 1, 1], 0 B TG, 0 B alloca, GOLD! */
template <uint CODEC>
inline void ds41_jangt_pair_dedup_core(
    const device half *x_rot_h, const device float *x_row_sc, const device float2 *x_sum_eo,
    const device float *x_orig, const device int *ocol,
    const device uint *w_gate, const device float *sc_gate, const device half *wo_gate,
    const device uint *w_up, const device float *sc_up, const device half *wo_up,
    const device int *u_exp, const device int *u_routes, const device uint *u_cnt,
    device float *inter_out, constant Ds41JangDecP &p,
    uint2 tgid, ushort sg, ushort lane)
{
    #pragma clang fp contract(off)
    const uint n0 = tgid.x * 4u + uint(sg);
    const uint u = tgid.y;
    if (n0 >= p.N) return;
    const int e_id = u_exp[u];
    const uint cnt = u_cnt[u];
    if (e_id < 0 || uint(e_id) >= p.experts) {
        if (lane == 0u) {
            for (uint k = 0u; k < cnt; ++k) {
                uint rt = uint(u_routes[u * 16u + k]);
                inter_out[ulong(rt) * p.N + n0] = NAN;
            }
        }
        return;
    }
    const uint expert = uint(e_id);
    const ulong ri0 = ulong(expert) * ulong(p.N) + n0;
    const device uint *wg0 = w_gate + ri0 * ulong(p.words), *wu0 = w_up + ri0 * ulong(p.words);

    if (cnt == 1u) {
        uint rt0 = uint(u_routes[u * 16u]);
        const device half4 *xh0 = (const device half4 *)(x_rot_h + ulong(rt0) * p.K);
        float g0e = 0.0f, g0o = 0.0f, u0e = 0.0f, u0o = 0.0f;
        for (uint first = uint(lane) * 32u; first < p.K; first += 1024u) {
            const device half4 *p_ = xh0 + (first >> 2u);
            half4 a0 = p_[0], a1 = p_[1], a2 = p_[2], a3 = p_[3];
            half4 a4 = p_[4], a5 = p_[5], a6 = p_[6], a7 = p_[7];
            float2 dg = ds41_dot8_h2f(ds41_unpack16_jt<CODEC>(wg0, first, p.words, p.mult), a0, a1, a2, a3)
                      + ds41_dot8_h2f(ds41_unpack16_jt<CODEC>(wg0, first + 16u, p.words, p.mult), a4, a5, a6, a7);
            float2 du = ds41_dot8_h2f(ds41_unpack16_jt<CODEC>(wu0, first, p.words, p.mult), a0, a1, a2, a3)
                      + ds41_dot8_h2f(ds41_unpack16_jt<CODEC>(wu0, first + 16u, p.words, p.mult), a4, a5, a6, a7);
            g0e += dg.x; g0o += dg.y; u0e += du.x; u0o += du.y;
        }
        float rsc = x_row_sc[rt0];
        float2 seo = x_sum_eo[rt0];
        const device float *xm = x_orig + ulong(rt0 / p.topk) * p.K;
        float dg = ((simd_sum(g0e) - p.mean0 * seo.x) * p.inv_std0 + (simd_sum(g0o) - p.mean1 * seo.y) * p.inv_std1) * rsc;
        float du = ((simd_sum(u0e) - p.mean0 * seo.x) * p.inv_std0 + (simd_sum(u0o) - p.mean1 * seo.y) * p.inv_std1) * rsc;
        float eg = 0.0f, eu = 0.0f;
        if (p.has_outliers != 0u) {
            for (uint o = uint(lane); o < p.outliers; o += 32u) {
                int oc = ocol[ulong(expert) * p.outliers + o];
                if (oc >= 0 && uint(oc) < p.K) {
                    float xv = xm[uint(oc)];
                    eg = fma(xv, float(wo_gate[ri0 * ulong(p.outliers) + o]), eg);
                    eu = fma(xv, float(wo_up[ri0 * ulong(p.outliers) + o]), eu);
                }
            }
            eg = simd_sum(eg); eu = simd_sum(eu);
        }
        if (lane == 0u) inter_out[ulong(rt0) * p.N + n0] = ds41_clamped_swiglu(fma(dg, sc_gate[ri0], eg), fma(du, sc_up[ri0], eu), p.swiglu_limit);
        return;
    }

    for (uint base = 0u; base < cnt; base += 4u) {
        uint nb = min(4u, cnt - base);
        uint rt0 = uint(u_routes[u * 16u + base + 0u]);
        uint rt1 = (nb > 1u) ? uint(u_routes[u * 16u + base + 1u]) : rt0;
        uint rt2 = (nb > 2u) ? uint(u_routes[u * 16u + base + 2u]) : rt0;
        uint rt3 = (nb > 3u) ? uint(u_routes[u * 16u + base + 3u]) : rt0;
        const device half4 *xh0 = (const device half4 *)(x_rot_h + ulong(rt0) * p.K);
        const device half4 *xh1 = (const device half4 *)(x_rot_h + ulong(rt1) * p.K);
        const device half4 *xh2 = (const device half4 *)(x_rot_h + ulong(rt2) * p.K);
        const device half4 *xh3 = (const device half4 *)(x_rot_h + ulong(rt3) * p.K);

        float g0e = 0.0f, g0o = 0.0f, u0e = 0.0f, u0o = 0.0f;
        float g1e = 0.0f, g1o = 0.0f, u1e = 0.0f, u1o = 0.0f;
        float g2e = 0.0f, g2o = 0.0f, u2e = 0.0f, u2o = 0.0f;
        float g3e = 0.0f, g3o = 0.0f, u3e = 0.0f, u3o = 0.0f;

        for (uint first = uint(lane) * 32u; first < p.K; first += 1024u) {
            uint f4 = first >> 2u;
            Ds41Raw8 ga = ds41_unpack16_jt<CODEC>(wg0, first, p.words, p.mult);
            Ds41Raw8 gb = ds41_unpack16_jt<CODEC>(wg0, first + 16u, p.words, p.mult);
            Ds41Raw8 ua = ds41_unpack16_jt<CODEC>(wu0, first, p.words, p.mult);
            Ds41Raw8 ub = ds41_unpack16_jt<CODEC>(wu0, first + 16u, p.words, p.mult);
            #define DS_JPD_DOT0(COND, XP, GE, GO, UE, UO) do { \
                if ((COND)) { \
                    const device half4 *p_ = (XP) + f4; \
                    half4 a0 = p_[0], a1 = p_[1], a2 = p_[2], a3 = p_[3]; \
                    half4 a4 = p_[4], a5 = p_[5], a6 = p_[6], a7 = p_[7]; \
                    float2 dg = ds41_dot8_h2f(ga, a0, a1, a2, a3) + ds41_dot8_h2f(gb, a4, a5, a6, a7); \
                    float2 du = ds41_dot8_h2f(ua, a0, a1, a2, a3) + ds41_dot8_h2f(ub, a4, a5, a6, a7); \
                    (GE) += dg.x; (GO) += dg.y; (UE) += du.x; (UO) += du.y; \
                } \
            } while (0)
            DS_JPD_DOT0(true,    xh0, g0e, g0o, u0e, u0o);
            DS_JPD_DOT0(nb > 1u, xh1, g1e, g1o, u1e, u1o);
            DS_JPD_DOT0(nb > 2u, xh2, g2e, g2o, u2e, u2o);
            DS_JPD_DOT0(nb > 3u, xh3, g3e, g3o, u3e, u3o);
            #undef DS_JPD_DOT0
        }

        const float scg = sc_gate[ri0], scu = sc_up[ri0];
        #define DS_JPD_EMIT_RT(COND, RT, GE, GO, UE, UO) do { \
            if ((COND)) { \
                float rsc = x_row_sc[(RT)]; \
                float2 seo = x_sum_eo[(RT)]; \
                const device float *xm = x_orig + ulong((RT) / p.topk) * p.K; \
                float dg = ((simd_sum((GE)) - p.mean0 * seo.x) * p.inv_std0 + (simd_sum((GO)) - p.mean1 * seo.y) * p.inv_std1) * rsc; \
                float du = ((simd_sum((UE)) - p.mean0 * seo.x) * p.inv_std0 + (simd_sum((UO)) - p.mean1 * seo.y) * p.inv_std1) * rsc; \
                float eg = 0.0f, eu = 0.0f; \
                if (p.has_outliers != 0u) { \
                    for (uint o = uint(lane); o < p.outliers; o += 32u) { \
                        int oc = ocol[ulong(expert) * p.outliers + o]; \
                        if (oc >= 0 && uint(oc) < p.K) { \
                            float xv = xm[uint(oc)]; \
                            eg = fma(xv, float(wo_gate[ri0 * ulong(p.outliers) + o]), eg); \
                            eu = fma(xv, float(wo_up[ri0 * ulong(p.outliers) + o]), eu); \
                        } \
                    } \
                    eg = simd_sum(eg); eu = simd_sum(eu); \
                } \
                if (lane == 0u) inter_out[ulong((RT)) * p.N + n0] = ds41_clamped_swiglu(fma(dg, scg, eg), fma(du, scu, eu), p.swiglu_limit); \
            } \
        } while (0)
        DS_JPD_EMIT_RT(true,    rt0, g0e, g0o, u0e, u0o);
        DS_JPD_EMIT_RT(nb > 1u, rt1, g1e, g1o, u1e, u1o);
        DS_JPD_EMIT_RT(nb > 2u, rt2, g2e, g2o, u2e, u2o);
        DS_JPD_EMIT_RT(nb > 3u, rt3, g3e, g3o, u3e, u3o);
        #undef DS_JPD_EMIT_RT
    }
}

kernel void be_ds41_jangtq2_pair_fast_b2(
    const device half *x_rot_h [[buffer(0)]], const device float *x_row_sc [[buffer(1)]], const device float2 *x_sum_eo [[buffer(2)]],
    const device float *x_orig [[buffer(3)]], const device int *ocol [[buffer(4)]],
    const device uint *w_gate [[buffer(5)]], const device float *sc_gate [[buffer(6)]], const device half *wo_gate [[buffer(7)]],
    const device uint *w_up [[buffer(8)]], const device float *sc_up [[buffer(9)]], const device half *wo_up [[buffer(10)]],
    const device int *route_ids [[buffer(11)]], device float *inter_out [[buffer(12)]], constant Ds41JangDecP &p [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ ds41_jangt_pair_fast_core<2u>(x_rot_h, x_row_sc, x_sum_eo, x_orig, ocol, w_gate, sc_gate, wo_gate, w_up, sc_up, wo_up, route_ids, inter_out, p, tgid, sg, lane); }

kernel void be_ds41_jangtq2_pair_fast_b3(
    const device half *x_rot_h [[buffer(0)]], const device float *x_row_sc [[buffer(1)]], const device float2 *x_sum_eo [[buffer(2)]],
    const device float *x_orig [[buffer(3)]], const device int *ocol [[buffer(4)]],
    const device uint *w_gate [[buffer(5)]], const device float *sc_gate [[buffer(6)]], const device half *wo_gate [[buffer(7)]],
    const device uint *w_up [[buffer(8)]], const device float *sc_up [[buffer(9)]], const device half *wo_up [[buffer(10)]],
    const device int *route_ids [[buffer(11)]], device float *inter_out [[buffer(12)]], constant Ds41JangDecP &p [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ ds41_jangt_pair_fast_core<3u>(x_rot_h, x_row_sc, x_sum_eo, x_orig, ocol, w_gate, sc_gate, wo_gate, w_up, sc_up, wo_up, route_ids, inter_out, p, tgid, sg, lane); }

kernel void be_ds41_jangtq2_pair_fast_b4(
    const device half *x_rot_h [[buffer(0)]], const device float *x_row_sc [[buffer(1)]], const device float2 *x_sum_eo [[buffer(2)]],
    const device float *x_orig [[buffer(3)]], const device int *ocol [[buffer(4)]],
    const device uint *w_gate [[buffer(5)]], const device float *sc_gate [[buffer(6)]], const device half *wo_gate [[buffer(7)]],
    const device uint *w_up [[buffer(8)]], const device float *sc_up [[buffer(9)]], const device half *wo_up [[buffer(10)]],
    const device int *route_ids [[buffer(11)]], device float *inter_out [[buffer(12)]], constant Ds41JangDecP &p [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ ds41_jangt_pair_fast_core<4u>(x_rot_h, x_row_sc, x_sum_eo, x_orig, ocol, w_gate, sc_gate, wo_gate, w_up, sc_up, wo_up, route_ids, inter_out, p, tgid, sg, lane); }

kernel void be_ds41_jangtq2_pair_fast_b5(
    const device half *x_rot_h [[buffer(0)]], const device float *x_row_sc [[buffer(1)]], const device float2 *x_sum_eo [[buffer(2)]],
    const device float *x_orig [[buffer(3)]], const device int *ocol [[buffer(4)]],
    const device uint *w_gate [[buffer(5)]], const device float *sc_gate [[buffer(6)]], const device half *wo_gate [[buffer(7)]],
    const device uint *w_up [[buffer(8)]], const device float *sc_up [[buffer(9)]], const device half *wo_up [[buffer(10)]],
    const device int *route_ids [[buffer(11)]], device float *inter_out [[buffer(12)]], constant Ds41JangDecP &p [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ ds41_jangt_pair_fast_core<5u>(x_rot_h, x_row_sc, x_sum_eo, x_orig, ocol, w_gate, sc_gate, wo_gate, w_up, sc_up, wo_up, route_ids, inter_out, p, tgid, sg, lane); }

kernel void be_ds41_jangtq2_pair_fast_b6(
    const device half *x_rot_h [[buffer(0)]], const device float *x_row_sc [[buffer(1)]], const device float2 *x_sum_eo [[buffer(2)]],
    const device float *x_orig [[buffer(3)]], const device int *ocol [[buffer(4)]],
    const device uint *w_gate [[buffer(5)]], const device float *sc_gate [[buffer(6)]], const device half *wo_gate [[buffer(7)]],
    const device uint *w_up [[buffer(8)]], const device float *sc_up [[buffer(9)]], const device half *wo_up [[buffer(10)]],
    const device int *route_ids [[buffer(11)]], device float *inter_out [[buffer(12)]], constant Ds41JangDecP &p [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ ds41_jangt_pair_fast_core<6u>(x_rot_h, x_row_sc, x_sum_eo, x_orig, ocol, w_gate, sc_gate, wo_gate, w_up, sc_up, wo_up, route_ids, inter_out, p, tgid, sg, lane); }

kernel void be_ds41_jangtq2_pair_dedup_b2(
    const device half *x_rot_h [[buffer(0)]], const device float *x_row_sc [[buffer(1)]], const device float2 *x_sum_eo [[buffer(2)]],
    const device float *x_orig [[buffer(3)]], const device int *ocol [[buffer(4)]],
    const device uint *w_gate [[buffer(5)]], const device float *sc_gate [[buffer(6)]], const device half *wo_gate [[buffer(7)]],
    const device uint *w_up [[buffer(8)]], const device float *sc_up [[buffer(9)]], const device half *wo_up [[buffer(10)]],
    const device int *u_exp [[buffer(11)]], const device int *u_routes [[buffer(12)]], const device uint *u_cnt [[buffer(13)]],
    device float *inter_out [[buffer(14)]], constant Ds41JangDecP &p [[buffer(15)]],
    uint2 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ ds41_jangt_pair_dedup_core<2u>(x_rot_h, x_row_sc, x_sum_eo, x_orig, ocol, w_gate, sc_gate, wo_gate, w_up, sc_up, wo_up, u_exp, u_routes, u_cnt, inter_out, p, tgid, sg, lane); }

kernel void be_ds41_jangtq2_pair_dedup_b3(
    const device half *x_rot_h [[buffer(0)]], const device float *x_row_sc [[buffer(1)]], const device float2 *x_sum_eo [[buffer(2)]],
    const device float *x_orig [[buffer(3)]], const device int *ocol [[buffer(4)]],
    const device uint *w_gate [[buffer(5)]], const device float *sc_gate [[buffer(6)]], const device half *wo_gate [[buffer(7)]],
    const device uint *w_up [[buffer(8)]], const device float *sc_up [[buffer(9)]], const device half *wo_up [[buffer(10)]],
    const device int *u_exp [[buffer(11)]], const device int *u_routes [[buffer(12)]], const device uint *u_cnt [[buffer(13)]],
    device float *inter_out [[buffer(14)]], constant Ds41JangDecP &p [[buffer(15)]],
    uint2 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ ds41_jangt_pair_dedup_core<3u>(x_rot_h, x_row_sc, x_sum_eo, x_orig, ocol, w_gate, sc_gate, wo_gate, w_up, sc_up, wo_up, u_exp, u_routes, u_cnt, inter_out, p, tgid, sg, lane); }

kernel void be_ds41_jangtq2_pair_dedup_b4(
    const device half *x_rot_h [[buffer(0)]], const device float *x_row_sc [[buffer(1)]], const device float2 *x_sum_eo [[buffer(2)]],
    const device float *x_orig [[buffer(3)]], const device int *ocol [[buffer(4)]],
    const device uint *w_gate [[buffer(5)]], const device float *sc_gate [[buffer(6)]], const device half *wo_gate [[buffer(7)]],
    const device uint *w_up [[buffer(8)]], const device float *sc_up [[buffer(9)]], const device half *wo_up [[buffer(10)]],
    const device int *u_exp [[buffer(11)]], const device int *u_routes [[buffer(12)]], const device uint *u_cnt [[buffer(13)]],
    device float *inter_out [[buffer(14)]], constant Ds41JangDecP &p [[buffer(15)]],
    uint2 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ ds41_jangt_pair_dedup_core<4u>(x_rot_h, x_row_sc, x_sum_eo, x_orig, ocol, w_gate, sc_gate, wo_gate, w_up, sc_up, wo_up, u_exp, u_routes, u_cnt, inter_out, p, tgid, sg, lane); }

kernel void be_ds41_jangtq2_pair_dedup_b5(
    const device half *x_rot_h [[buffer(0)]], const device float *x_row_sc [[buffer(1)]], const device float2 *x_sum_eo [[buffer(2)]],
    const device float *x_orig [[buffer(3)]], const device int *ocol [[buffer(4)]],
    const device uint *w_gate [[buffer(5)]], const device float *sc_gate [[buffer(6)]], const device half *wo_gate [[buffer(7)]],
    const device uint *w_up [[buffer(8)]], const device float *sc_up [[buffer(9)]], const device half *wo_up [[buffer(10)]],
    const device int *u_exp [[buffer(11)]], const device int *u_routes [[buffer(12)]], const device uint *u_cnt [[buffer(13)]],
    device float *inter_out [[buffer(14)]], constant Ds41JangDecP &p [[buffer(15)]],
    uint2 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ ds41_jangt_pair_dedup_core<5u>(x_rot_h, x_row_sc, x_sum_eo, x_orig, ocol, w_gate, sc_gate, wo_gate, w_up, sc_up, wo_up, u_exp, u_routes, u_cnt, inter_out, p, tgid, sg, lane); }

kernel void be_ds41_jangtq2_pair_dedup_b6(
    const device half *x_rot_h [[buffer(0)]], const device float *x_row_sc [[buffer(1)]], const device float2 *x_sum_eo [[buffer(2)]],
    const device float *x_orig [[buffer(3)]], const device int *ocol [[buffer(4)]],
    const device uint *w_gate [[buffer(5)]], const device float *sc_gate [[buffer(6)]], const device half *wo_gate [[buffer(7)]],
    const device uint *w_up [[buffer(8)]], const device float *sc_up [[buffer(9)]], const device half *wo_up [[buffer(10)]],
    const device int *u_exp [[buffer(11)]], const device int *u_routes [[buffer(12)]], const device uint *u_cnt [[buffer(13)]],
    device float *inter_out [[buffer(14)]], constant Ds41JangDecP &p [[buffer(15)]],
    uint2 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ ds41_jangt_pair_dedup_core<6u>(x_rot_h, x_row_sc, x_sum_eo, x_orig, ocol, w_gate, sc_gate, wo_gate, w_up, sc_up, wo_up, u_exp, u_routes, u_cnt, inter_out, p, tgid, sg, lane); }

/* (12c) Lean 16-Lane Sub-Warp M=1 Down + Weighted Combine + Shared-Add -> BF16
 *       2 rows/SG = 8 rows/TG, EXACT 9 full iters at I=2304 (0 idle lanes!), 0-ULP == down_dedup, 0 B TG, GOLD!
 *       Grid: [ceil_div(D, 8), 1, 1], Group: [128, 1, 1] */
inline float ds41_sub16_sum(float v) {
    v += simd_shuffle_xor(v, ushort(1));
    v += simd_shuffle_xor(v, ushort(2));
    v += simd_shuffle_xor(v, ushort(4));
    v += simd_shuffle_xor(v, ushort(8));
    return v;
}

template <uint CODEC>
inline void ds41_jangt_down_fast_core(
    const device half *inter_rot_h, const device float *x_row_sc, const device float2 *x_sum_eo,
    const device float *inter_orig, const device int *ocol,
    const device uint *w_down, const device float *sc_down, const device half *wo_down,
    const device int *route_ids, const device float *route_weights,
    const device float *sh_out, device bfloat *out_bf16, constant Ds41JangDecP &p,
    uint tgid, ushort sg, ushort lane)
{
    #pragma clang fp contract(off)
    const uint n0 = tgid * 4u + uint(sg);
    if (n0 >= p.N) return;

    float tot0 = 0.0f;
    for (uint slot = 0u; slot < p.topk; ++slot) {
        int e_id = route_ids[slot];
        if (e_id < 0 || uint(e_id) >= p.experts) { tot0 = NAN; continue; }
        uint expert = uint(e_id);
        float rw = route_weights[slot];
        const ulong ri0 = ulong(expert) * ulong(p.N) + n0;
        const device uint *wd0 = w_down + ri0 * ulong(p.words);
        const device half4 *xh4 = (const device half4 *)(inter_rot_h + ulong(slot) * p.K);

        float e0 = 0.0f, o0 = 0.0f;
        for (uint first = uint(lane) * 16u; first < p.K; first += 512u) {
            const device half4 *xp = xh4 + (first >> 2u);
            float2 dd = ds41_dot8_h2f(ds41_unpack16_jt<CODEC>(wd0, first, p.words, p.mult), xp[0], xp[1], xp[2], xp[3]);
            e0 += dd.x; o0 += dd.y;
        }

        const float rsc = x_row_sc[slot];
        const float2 seo = x_sum_eo[slot];
        const device float *xs_orig = inter_orig + ulong(slot) * p.K;
        float ex0 = 0.0f;
        if (p.has_outliers != 0u) {
            for (uint o = uint(lane); o < p.outliers; o += 32u) {
                int oc = ocol[ulong(expert) * p.outliers + o];
                if (oc >= 0 && uint(oc) < p.K) {
                    ex0 = fma(xs_orig[uint(oc)], float(wo_down[ri0 * ulong(p.outliers) + o]), ex0);
                }
            }
            ex0 = simd_sum(ex0);
        }
        float d0 = ((simd_sum(e0) - p.mean0 * seo.x) * p.inv_std0 + (simd_sum(o0) - p.mean1 * seo.y) * p.inv_std1) * rsc;
        if (lane == 0u) tot0 = fma(rw, fma(d0, sc_down[ri0], ex0), tot0);
    }

    if (lane == 0u) {
        bool add_sh = (p.pad0 != 0u);
        out_bf16[n0] = bfloat(add_sh ? (tot0 + sh_out[n0]) : tot0);
    }
}

/* (12d) Full-Warp Coalesced Unique-Expert Deduplicated M=2..16 Down Projection
 *       4 rows/TG, 256B coalesced per warp, 0-ULP bit-exact M=1 == M=2..16!, 0 B TG, GOLD!
 *       Indirect Grid: [ceil_div(D, 4), n_uniq, 1], Group: [128, 1, 1] */
template <uint CODEC>
inline void ds41_jangt_down_dedup_core(
    const device half *inter_rot_h, const device float *x_row_sc, const device float2 *x_sum_eo,
    const device float *inter_orig, const device int *ocol,
    const device uint *w_down, const device float *sc_down, const device half *wo_down,
    const device int *u_exp, const device int *u_routes, const device uint *u_cnt,
    device float *route_dn_out, constant Ds41JangDecP &p,
    uint2 tgid, ushort sg, ushort lane)
{
    #pragma clang fp contract(off)
    const uint n0 = tgid.x * 4u + uint(sg);
    const uint u = tgid.y;
    if (n0 >= p.N) return;
    const int e_id = u_exp[u];
    const uint cnt = u_cnt[u];
    if (e_id < 0 || uint(e_id) >= p.experts) {
        if (lane == 0u) {
            for (uint k = 0u; k < cnt; ++k) {
                uint rt = uint(u_routes[u * 16u + k]);
                route_dn_out[ulong(rt) * p.N + n0] = NAN;
            }
        }
        return;
    }
    const uint expert = uint(e_id);
    const ulong ri0 = ulong(expert) * ulong(p.N) + n0;
    const device uint *wd0 = w_down + ri0 * ulong(p.words);

    if (cnt == 1u) {
        uint rt0 = uint(u_routes[u * 16u]);
        const device half4 *xh0 = (const device half4 *)(inter_rot_h + ulong(rt0) * p.K);
        float e0 = 0.0f, o0 = 0.0f;
        for (uint first = uint(lane) * 16u; first < p.K; first += 512u) {
            const device half4 *p_ = xh0 + (first >> 2u);
            float2 dd = ds41_dot8_h2f(ds41_unpack16_jt<CODEC>(wd0, first, p.words, p.mult), p_[0], p_[1], p_[2], p_[3]);
            e0 += dd.x; o0 += dd.y;
        }
        float rsc = x_row_sc[rt0];
        float2 seo = x_sum_eo[rt0];
        const device float *xs = inter_orig + ulong(rt0) * p.K;
        float ex = 0.0f;
        if (p.has_outliers != 0u) {
            for (uint o = uint(lane); o < p.outliers; o += 32u) {
                int oc = ocol[ulong(expert) * p.outliers + o];
                if (oc >= 0 && uint(oc) < p.K) {
                    ex = fma(xs[uint(oc)], float(wo_down[ri0 * ulong(p.outliers) + o]), ex);
                }
            }
            ex = simd_sum(ex);
        }
        float d0 = ((simd_sum(e0) - p.mean0 * seo.x) * p.inv_std0 + (simd_sum(o0) - p.mean1 * seo.y) * p.inv_std1) * rsc;
        if (lane == 0u) route_dn_out[ulong(rt0) * p.N + n0] = fma(d0, sc_down[ri0], ex);
        return;
    }

    for (uint base = 0u; base < cnt; base += 4u) {
        uint nb = min(4u, cnt - base);
        uint rt0 = uint(u_routes[u * 16u + base + 0u]);
        uint rt1 = (nb > 1u) ? uint(u_routes[u * 16u + base + 1u]) : rt0;
        uint rt2 = (nb > 2u) ? uint(u_routes[u * 16u + base + 2u]) : rt0;
        uint rt3 = (nb > 3u) ? uint(u_routes[u * 16u + base + 3u]) : rt0;
        const device half4 *xh0 = (const device half4 *)(inter_rot_h + ulong(rt0) * p.K);
        const device half4 *xh1 = (const device half4 *)(inter_rot_h + ulong(rt1) * p.K);
        const device half4 *xh2 = (const device half4 *)(inter_rot_h + ulong(rt2) * p.K);
        const device half4 *xh3 = (const device half4 *)(inter_rot_h + ulong(rt3) * p.K);

        float e0 = 0.0f, o0 = 0.0f, e1 = 0.0f, o1 = 0.0f;
        float e2 = 0.0f, o2 = 0.0f, e3 = 0.0f, o3 = 0.0f;

        for (uint first = uint(lane) * 16u; first < p.K; first += 512u) {
            uint f4 = first >> 2u;
            Ds41Raw8 da = ds41_unpack16_jt<CODEC>(wd0, first, p.words, p.mult);
            #define DS_JDD_DOT0(COND, XP, EV, OV) do { \
                if ((COND)) { \
                    const device half4 *p_ = (XP) + f4; \
                    float2 dd = ds41_dot8_h2f(da, p_[0], p_[1], p_[2], p_[3]); \
                    (EV) += dd.x; (OV) += dd.y; \
                } \
            } while (0)
            DS_JDD_DOT0(true,    xh0, e0, o0);
            DS_JDD_DOT0(nb > 1u, xh1, e1, o1);
            DS_JDD_DOT0(nb > 2u, xh2, e2, o2);
            DS_JDD_DOT0(nb > 3u, xh3, e3, o3);
            #undef DS_JDD_DOT0
        }

        const float scd = sc_down[ri0];
        #define DS_JDD_EMIT_RT(COND, RT, EV, OV) do { \
            if ((COND)) { \
                float rsc = x_row_sc[(RT)]; \
                float2 seo = x_sum_eo[(RT)]; \
                const device float *xs = inter_orig + ulong((RT)) * p.K; \
                float ex = 0.0f; \
                if (p.has_outliers != 0u) { \
                    for (uint o = uint(lane); o < p.outliers; o += 32u) { \
                        int oc = ocol[ulong(expert) * p.outliers + o]; \
                        if (oc >= 0 && uint(oc) < p.K) { \
                            ex = fma(xs[uint(oc)], float(wo_down[ri0 * ulong(p.outliers) + o]), ex); \
                        } \
                    } \
                    ex = simd_sum(ex); \
                } \
                float d0 = ((simd_sum((EV)) - p.mean0 * seo.x) * p.inv_std0 + (simd_sum((OV)) - p.mean1 * seo.y) * p.inv_std1) * rsc; \
                if (lane == 0u) route_dn_out[ulong((RT)) * p.N + n0] = fma(d0, scd, ex); \
            } \
        } while (0)
        DS_JDD_EMIT_RT(true,    rt0, e0, o0);
        DS_JDD_EMIT_RT(nb > 1u, rt1, e1, o1);
        DS_JDD_EMIT_RT(nb > 2u, rt2, e2, o2);
        DS_JDD_EMIT_RT(nb > 3u, rt3, e3, o3);
        #undef DS_JDD_EMIT_RT
    }
}

kernel void be_ds41_jangtq2_down_fast_b2(
    const device half *inter_rot_h [[buffer(0)]], const device float *x_row_sc [[buffer(1)]], const device float2 *x_sum_eo [[buffer(2)]],
    const device float *inter_orig [[buffer(3)]], const device int *ocol [[buffer(4)]],
    const device uint *w_down [[buffer(5)]], const device float *sc_down [[buffer(6)]], const device half *wo_down [[buffer(7)]],
    const device int *route_ids [[buffer(8)]], const device float *route_weights [[buffer(9)]],
    const device float *sh_out [[buffer(10)]], device bfloat *out_bf16 [[buffer(11)]], constant Ds41JangDecP &p [[buffer(12)]],
    uint tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ ds41_jangt_down_fast_core<2u>(inter_rot_h, x_row_sc, x_sum_eo, inter_orig, ocol, w_down, sc_down, wo_down, route_ids, route_weights, sh_out, out_bf16, p, tgid, sg, lane); }

kernel void be_ds41_jangtq2_down_fast_b3(
    const device half *inter_rot_h [[buffer(0)]], const device float *x_row_sc [[buffer(1)]], const device float2 *x_sum_eo [[buffer(2)]],
    const device float *inter_orig [[buffer(3)]], const device int *ocol [[buffer(4)]],
    const device uint *w_down [[buffer(5)]], const device float *sc_down [[buffer(6)]], const device half *wo_down [[buffer(7)]],
    const device int *route_ids [[buffer(8)]], const device float *route_weights [[buffer(9)]],
    const device float *sh_out [[buffer(10)]], device bfloat *out_bf16 [[buffer(11)]], constant Ds41JangDecP &p [[buffer(12)]],
    uint tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ ds41_jangt_down_fast_core<3u>(inter_rot_h, x_row_sc, x_sum_eo, inter_orig, ocol, w_down, sc_down, wo_down, route_ids, route_weights, sh_out, out_bf16, p, tgid, sg, lane); }

kernel void be_ds41_jangtq2_down_fast_b4(
    const device half *inter_rot_h [[buffer(0)]], const device float *x_row_sc [[buffer(1)]], const device float2 *x_sum_eo [[buffer(2)]],
    const device float *inter_orig [[buffer(3)]], const device int *ocol [[buffer(4)]],
    const device uint *w_down [[buffer(5)]], const device float *sc_down [[buffer(6)]], const device half *wo_down [[buffer(7)]],
    const device int *route_ids [[buffer(8)]], const device float *route_weights [[buffer(9)]],
    const device float *sh_out [[buffer(10)]], device bfloat *out_bf16 [[buffer(11)]], constant Ds41JangDecP &p [[buffer(12)]],
    uint tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ ds41_jangt_down_fast_core<4u>(inter_rot_h, x_row_sc, x_sum_eo, inter_orig, ocol, w_down, sc_down, wo_down, route_ids, route_weights, sh_out, out_bf16, p, tgid, sg, lane); }

kernel void be_ds41_jangtq2_down_fast_b5(
    const device half *inter_rot_h [[buffer(0)]], const device float *x_row_sc [[buffer(1)]], const device float2 *x_sum_eo [[buffer(2)]],
    const device float *inter_orig [[buffer(3)]], const device int *ocol [[buffer(4)]],
    const device uint *w_down [[buffer(5)]], const device float *sc_down [[buffer(6)]], const device half *wo_down [[buffer(7)]],
    const device int *route_ids [[buffer(8)]], const device float *route_weights [[buffer(9)]],
    const device float *sh_out [[buffer(10)]], device bfloat *out_bf16 [[buffer(11)]], constant Ds41JangDecP &p [[buffer(12)]],
    uint tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ ds41_jangt_down_fast_core<5u>(inter_rot_h, x_row_sc, x_sum_eo, inter_orig, ocol, w_down, sc_down, wo_down, route_ids, route_weights, sh_out, out_bf16, p, tgid, sg, lane); }

kernel void be_ds41_jangtq2_down_fast_b6(
    const device half *inter_rot_h [[buffer(0)]], const device float *x_row_sc [[buffer(1)]], const device float2 *x_sum_eo [[buffer(2)]],
    const device float *inter_orig [[buffer(3)]], const device int *ocol [[buffer(4)]],
    const device uint *w_down [[buffer(5)]], const device float *sc_down [[buffer(6)]], const device half *wo_down [[buffer(7)]],
    const device int *route_ids [[buffer(8)]], const device float *route_weights [[buffer(9)]],
    const device float *sh_out [[buffer(10)]], device bfloat *out_bf16 [[buffer(11)]], constant Ds41JangDecP &p [[buffer(12)]],
    uint tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ ds41_jangt_down_fast_core<6u>(inter_rot_h, x_row_sc, x_sum_eo, inter_orig, ocol, w_down, sc_down, wo_down, route_ids, route_weights, sh_out, out_bf16, p, tgid, sg, lane); }

kernel void be_ds41_jangtq2_down_dedup_b2(
    const device half *inter_rot_h [[buffer(0)]], const device float *x_row_sc [[buffer(1)]], const device float2 *x_sum_eo [[buffer(2)]],
    const device float *inter_orig [[buffer(3)]], const device int *ocol [[buffer(4)]],
    const device uint *w_down [[buffer(5)]], const device float *sc_down [[buffer(6)]], const device half *wo_down [[buffer(7)]],
    const device int *u_exp [[buffer(8)]], const device int *u_routes [[buffer(9)]], const device uint *u_cnt [[buffer(10)]],
    device float *route_dn_out [[buffer(11)]], constant Ds41JangDecP &p [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ ds41_jangt_down_dedup_core<2u>(inter_rot_h, x_row_sc, x_sum_eo, inter_orig, ocol, w_down, sc_down, wo_down, u_exp, u_routes, u_cnt, route_dn_out, p, tgid, sg, lane); }

kernel void be_ds41_jangtq2_down_dedup_b3(
    const device half *inter_rot_h [[buffer(0)]], const device float *x_row_sc [[buffer(1)]], const device float2 *x_sum_eo [[buffer(2)]],
    const device float *inter_orig [[buffer(3)]], const device int *ocol [[buffer(4)]],
    const device uint *w_down [[buffer(5)]], const device float *sc_down [[buffer(6)]], const device half *wo_down [[buffer(7)]],
    const device int *u_exp [[buffer(8)]], const device int *u_routes [[buffer(9)]], const device uint *u_cnt [[buffer(10)]],
    device float *route_dn_out [[buffer(11)]], constant Ds41JangDecP &p [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ ds41_jangt_down_dedup_core<3u>(inter_rot_h, x_row_sc, x_sum_eo, inter_orig, ocol, w_down, sc_down, wo_down, u_exp, u_routes, u_cnt, route_dn_out, p, tgid, sg, lane); }

kernel void be_ds41_jangtq2_down_dedup_b4(
    const device half *inter_rot_h [[buffer(0)]], const device float *x_row_sc [[buffer(1)]], const device float2 *x_sum_eo [[buffer(2)]],
    const device float *inter_orig [[buffer(3)]], const device int *ocol [[buffer(4)]],
    const device uint *w_down [[buffer(5)]], const device float *sc_down [[buffer(6)]], const device half *wo_down [[buffer(7)]],
    const device int *u_exp [[buffer(8)]], const device int *u_routes [[buffer(9)]], const device uint *u_cnt [[buffer(10)]],
    device float *route_dn_out [[buffer(11)]], constant Ds41JangDecP &p [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ ds41_jangt_down_dedup_core<4u>(inter_rot_h, x_row_sc, x_sum_eo, inter_orig, ocol, w_down, sc_down, wo_down, u_exp, u_routes, u_cnt, route_dn_out, p, tgid, sg, lane); }

kernel void be_ds41_jangtq2_down_dedup_b5(
    const device half *inter_rot_h [[buffer(0)]], const device float *x_row_sc [[buffer(1)]], const device float2 *x_sum_eo [[buffer(2)]],
    const device float *inter_orig [[buffer(3)]], const device int *ocol [[buffer(4)]],
    const device uint *w_down [[buffer(5)]], const device float *sc_down [[buffer(6)]], const device half *wo_down [[buffer(7)]],
    const device int *u_exp [[buffer(8)]], const device int *u_routes [[buffer(9)]], const device uint *u_cnt [[buffer(10)]],
    device float *route_dn_out [[buffer(11)]], constant Ds41JangDecP &p [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ ds41_jangt_down_dedup_core<5u>(inter_rot_h, x_row_sc, x_sum_eo, inter_orig, ocol, w_down, sc_down, wo_down, u_exp, u_routes, u_cnt, route_dn_out, p, tgid, sg, lane); }

kernel void be_ds41_jangtq2_down_dedup_b6(
    const device half *inter_rot_h [[buffer(0)]], const device float *x_row_sc [[buffer(1)]], const device float2 *x_sum_eo [[buffer(2)]],
    const device float *inter_orig [[buffer(3)]], const device int *ocol [[buffer(4)]],
    const device uint *w_down [[buffer(5)]], const device float *sc_down [[buffer(6)]], const device half *wo_down [[buffer(7)]],
    const device int *u_exp [[buffer(8)]], const device int *u_routes [[buffer(9)]], const device uint *u_cnt [[buffer(10)]],
    device float *route_dn_out [[buffer(11)]], constant Ds41JangDecP &p [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ ds41_jangt_down_dedup_core<6u>(inter_rot_h, x_row_sc, x_sum_eo, inter_orig, ocol, w_down, sc_down, wo_down, u_exp, u_routes, u_cnt, route_dn_out, p, tgid, sg, lane); }

/* (13) Ultra-Fast DSpark Single-CB Kernels: GPU Tap Gather + Cauchy-Schwarz Pruned Exact Markov-256! */
struct Ds41DspGatherP { uint cnt; uint from; uint SWA; uint D3; };

kernel void be_ds41_dspark_gather_taps(
    const device bfloat *taps_ring [[buffer(0)]], /* [SWA, 3*D] */
    device float *out_cat [[buffer(1)]],          /* [cnt, 3*D] */
    constant Ds41DspGatherP &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint j4 = gid.x * 4u, i = gid.y;
    if (j4 >= p.D3 || i >= p.cnt) return;
    uint slot = (p.from + i) & (p.SWA - 1u);
    const device bfloat *sp = taps_ring + ulong(slot) * p.D3 + j4;
    *(device float4 *)(out_cat + ulong(i) * p.D3 + j4) = float4(float(sp[0]), float(sp[1]), float(sp[2]), float(sp[3]));
}

struct Ds41MarkovCsP { uint vocab; uint rank; uint parts; uint slot; };

/* One-time GPU L2 row norms of mh_head [V, rank] for Cauchy-Schwarz exact pruning (0 B TG, GOLD!) */
kernel void be_ds41_dspark_markov_l2_norms(
    const device bfloat *mh_head [[buffer(0)]],
    device float *out_l2 [[buffer(1)]],
    constant uint2 &vr [[buffer(2)]], /* (vocab, rank) */
    uint tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint v = tgid * 4u + uint(sg);
    if (v >= vr.x) return;
    const device bfloat *row = mh_head + ulong(v) * vr.y;
    float sq = 0.0f;
    for (uint j = uint(lane); j < vr.y; j += 32u) {
        float w = float(row[j]);
        sq = fma(w, w, sq);
    }
    sq = simd_sum(sq);
    if (lane == 0u) out_l2[v] = sqrt(sq);
}

/* Seed: compute ||mh_embed[prev]||_2 and lower-bound score at base argmax (TG = 32 B, GOLD!) */
kernel void be_ds41_dspark_markov_cs_seed(
    const device float *logits [[buffer(0)]],
    const device int *prev_tok_buf [[buffer(1)]],
    const device int *base_argmax_buf [[buffer(2)]],
    const device bfloat *mh_embed [[buffer(3)]],
    const device bfloat *mh_head [[buffer(4)]],
    device float *seed_out [[buffer(5)]], /* [0]=x_norm, [1]=best_score, [2]=best_id_as_f32 */
    constant Ds41MarkovCsP &p [[buffer(6)]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    #pragma clang fp contract(off)
    threadgroup float2 sm[8]; /* 64 B (0 WAR, 1 barrier, GOLD!) */
    int prev = prev_tok_buf[0];
    int v0 = base_argmax_buf[p.slot];
    if (prev < 0 || uint(prev) >= p.vocab) prev = 0;
    if (v0 < 0 || uint(v0) >= p.vocab) v0 = 0;
    const device bfloat *er = mh_embed + ulong(uint(prev)) * p.rank;
    const device bfloat *hr = mh_head + ulong(uint(v0)) * p.rank;
    float sq = 0.0f, dp = 0.0f;
    for (uint j = uint(tid); j < p.rank; j += 256u) {
        float ev = float(er[j]);
        sq = fma(ev, ev, sq);
        dp = fma(ev, float(hr[j]), dp);
    }
    sq = simd_sum(sq); dp = simd_sum(dp);
    if (lane == 0u) sm[sg] = float2(sq, dp);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float2 v = (lane < 8u) ? sm[lane] : float2(0.0f);
        float ts = simd_sum(v.x);
        float td = simd_sum(v.y);
        if (lane == 0u) {
            seed_out[0] = sqrt(ts) * 1.0001f + 1e-5f;
            seed_out[1] = logits[ulong(p.slot) * p.vocab + uint(v0)] + td;
            seed_out[2] = as_type<float>(v0);
        }
    }
}

/* Pruned Exact Markov-256: skips >99.9% of mh_head rows via Cauchy-Schwarz! (TG = 1,120 B, GOLD!) */
kernel void be_ds41_dspark_markov_cs_pruned(
    const device float *logits [[buffer(0)]],
    const device int *prev_tok_buf [[buffer(1)]],
    const device bfloat *mh_embed [[buffer(2)]],
    const device bfloat *mh_head [[buffer(3)]],
    const device float *mh_head_l2 [[buffer(4)]],
    const device float *seed_in [[buffer(5)]],
    device float *part_val [[buffer(6)]],
    device int *part_id [[buffer(7)]],
    constant Ds41MarkovCsP &p [[buffer(8)]],
    uint tg [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    #pragma clang fp contract(off)
    threadgroup float sx[8][33]; /* 1,056 B (1-way 0 BC!) */
    threadgroup float sv[8];     /*    32 B */
    threadgroup int si[8];       /*    32 B -> 1,120 B (GOLD!) */

    int prev = prev_tok_buf[0];
    if (prev < 0 || uint(prev) >= p.vocab) prev = 0;
    if (uint(tid) < p.rank && uint(tid) < 256u) {
        sx[uint(tid) >> 5u][uint(tid) & 31u] = float(mh_embed[ulong(uint(prev)) * p.rank + uint(tid)]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float x_norm = seed_in[0];
    float bv = seed_in[1];
    int bi = as_type<int>(seed_in[2]);
    const device float *lrow = logits + ulong(p.slot) * p.vocab;
    const uint stride = p.parts * 256u;

    for (uint v = tg * 256u + uint(tid); v < p.vocab; v += stride) {
        float base_l = lrow[v];
        float ub = fma(x_norm, mh_head_l2[v], base_l);
        if (ub >= bv) {
            const device bfloat *hr = mh_head + ulong(v) * p.rank;
            float dot = 0.0f;
            const device uint4 *hr8 = (const device uint4 *)hr;
            for (uint j8 = 0u; j8 < (p.rank >> 3u); ++j8) {
                uint4 raw = hr8[j8];
                bfloat4 w0 = as_type<bfloat4>(raw.xy), w1 = as_type<bfloat4>(raw.zw);
                uint j = j8 << 3u;
                uint r0 = j >> 5u, c0 = j & 31u;
                dot = fma(sx[r0][c0 + 0u], float(w0.x), dot);
                dot = fma(sx[r0][c0 + 1u], float(w0.y), dot);
                dot = fma(sx[r0][c0 + 2u], float(w0.z), dot);
                dot = fma(sx[r0][c0 + 3u], float(w0.w), dot);
                dot = fma(sx[r0][c0 + 4u], float(w1.x), dot);
                dot = fma(sx[r0][c0 + 5u], float(w1.y), dot);
                dot = fma(sx[r0][c0 + 6u], float(w1.z), dot);
                dot = fma(sx[r0][c0 + 7u], float(w1.w), dot);
            }
            float sc = base_l + dot;
            if (ds41_better_cand(sc, int(v), bv, bi)) { bv = sc; bi = int(v); }
        }
    }

    #define DS_MCS_SH(OFF) { \
        float ov = simd_shuffle_xor(bv, ushort(OFF)); \
        int oi = simd_shuffle_xor(bi, ushort(OFF)); \
        if (ds41_better_cand(ov, oi, bv, bi)) { bv = ov; bi = oi; } \
    }
    DS_MCS_SH(16); DS_MCS_SH(8); DS_MCS_SH(4); DS_MCS_SH(2); DS_MCS_SH(1);
    if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        bv = (lane < 8u) ? sv[lane] : -INFINITY;
        bi = (lane < 8u) ? si[lane] : -1;
        DS_MCS_SH(4); DS_MCS_SH(2); DS_MCS_SH(1);
        if (lane == 0u) { part_val[tg] = bv; part_id[tg] = bi; }
    }
    #undef DS_MCS_SH
}

kernel void be_ds41_dspark_markov_cs_reduce(
    const device float *part_val [[buffer(0)]],
    const device int *part_id [[buffer(1)]],
    device int *prev_tok_buf [[buffer(2)]],
    device int *out_draft [[buffer(3)]],
    constant Ds41MarkovCsP &p [[buffer(4)]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sv[8];
    threadgroup int si[8];
    float bv = -INFINITY; int bi = -1;
    for (uint i = uint(tid); i < p.parts; i += 256u) {
        if (ds41_better_cand(part_val[i], part_id[i], bv, bi)) { bv = part_val[i]; bi = part_id[i]; }
    }
    #define DS_MCR_SH(OFF) { \
        float ov = simd_shuffle_xor(bv, ushort(OFF)); \
        int oi = simd_shuffle_xor(bi, ushort(OFF)); \
        if (ds41_better_cand(ov, oi, bv, bi)) { bv = ov; bi = oi; } \
    }
    DS_MCR_SH(16); DS_MCR_SH(8); DS_MCR_SH(4); DS_MCR_SH(2); DS_MCR_SH(1);
    if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        bv = (lane < 8u) ? sv[lane] : -INFINITY;
        bi = (lane < 8u) ? si[lane] : -1;
        DS_MCR_SH(4); DS_MCR_SH(2); DS_MCR_SH(1);
        if (lane == 0u) {
            int chosen = (bi >= 0) ? bi : 0;
            prev_tok_buf[0] = chosen;
            out_draft[p.slot] = chosen;
        }
    }
    #undef DS_MCR_SH
}

/* (14) Row-Wise Symmetric INT8 Activation Quantizer (FP32 or BF16 -> int8_t + float row_sc, 32 B TG, GOLD!) */
struct Ds41QuantRowI8P { uint M; uint K; uint is_bf; uint pad0; };

kernel void be_ds41_quant_x_row_i8(
    const device uchar *src_raw [[buffer(0)]],
    device char *dst_i8 [[buffer(1)]],
    device float *row_sc [[buffer(2)]],
    constant Ds41QuantRowI8P &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.M) return;
    threadgroup float sm[8]; /* 32 B GOLD! */
    const uint k4 = p.K >> 2u;
    float am = 0.0f;
    if (p.is_bf != 0u) {
        const device bfloat4 *xb = reinterpret_cast<const device bfloat4 *>(src_raw) + ulong(row) * k4;
        for (uint j = uint(tid); j < k4; j += 256u) {
            float4 v = fabs(float4(xb[j]));
            am = max(am, max(max(v.x, v.y), max(v.z, v.w)));
        }
    } else {
        const device float4 *xf = reinterpret_cast<const device float4 *>(src_raw) + ulong(row) * k4;
        for (uint j = uint(tid); j < k4; j += 256u) {
            float4 v = fabs(xf[j]);
            am = max(am, max(max(v.x, v.y), max(v.z, v.w)));
        }
    }
    am = simd_max(am);
    if (lane == 0u) sm[sg] = am;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r_am = max(max(max(sm[0], sm[1]), max(sm[2], sm[3])), max(max(sm[4], sm[5]), max(sm[6], sm[7])));
    float sc = (r_am > 0.0f) ? (r_am * (1.0f / 127.0f)) : 0.0f;
    float inv = (r_am > 0.0f) ? (127.0f / r_am) : 0.0f;
    if (tid == 0u) row_sc[row] = sc;
    device char4 *d4 = reinterpret_cast<device char4 *>(dst_i8) + ulong(row) * k4;
    if (p.is_bf != 0u) {
        const device bfloat4 *xb = reinterpret_cast<const device bfloat4 *>(src_raw) + ulong(row) * k4;
        for (uint j = uint(tid); j < k4; j += 256u) {
            float4 q = clamp(rint(float4(xb[j]) * inv), -127.0f, 127.0f);
            d4[j] = char4(char(q.x), char(q.y), char(q.z), char(q.w));
        }
    } else {
        const device float4 *xf = reinterpret_cast<const device float4 *>(src_raw) + ulong(row) * k4;
        for (uint j = uint(tid); j < k4; j += 256u) {
            float4 q = clamp(rint(xf[j] * inv), -127.0f, 127.0f);
            d4[j] = char4(char(q.x), char(q.y), char(q.z), char(q.w));
        }
    }
}

/* (15) Fused H128/H32 Rotation + Outlier Zero + Row-Wise INT8 Quantizer for MoE INT8 NAX!
 *      Uses rot_tg[5120] half (10,240 B) + tg_oc[32] (128 B) + tg_am[4] (16 B) = 10,384 B (SILVER 3 TGs/core, 1 DRAM pass!) */
kernel void be_ds41_jangt_rot_q8(
    const device float *x [[buffer(0)]],
    const device float *su [[buffer(1)]],
    const device float *cs [[buffer(2)]],
    const device int *ocol [[buffer(3)]],
    const device int *perm [[buffer(4)]],
    const device int *sorted_ids [[buffer(5)]],
    device char *x_rot_i8 [[buffer(6)]],
    device float *row_sc [[buffer(7)]],
    constant Ds41JangRotP &p [[buffer(8)]],
    uint row [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    if (row >= p.routes) return;
    uint src_row = row;
    if (p.use_perm != 0u) {
        int pr = perm[row];
        src_row = (pr >= 0) ? (uint(pr) / max(p.div, 1u)) : 0u;
    }
    uint expert = (p.use_expert_id != 0u) ? uint(max(0, sorted_ids[row])) : 0u;
    const device float *xr = x + ulong(min(src_row, p.in_rows - 1u)) * p.K;
    device char *dst = x_rot_i8 + ulong(row) * p.K;

    alignas(16) threadgroup half rot_tg[5120]; /* 10,240 B (fits K=5120 and K=2304 in 1 pass!) */
    threadgroup int tg_oc[32];                 /*    128 B */
    threadgroup float tg_am0[4];               /*     16 B */
    threadgroup float tg_am1[4];               /*     16 B -> 10,400 B (SILVER, 0 BC!) */
    const uint tid = uint(sg) * 32u + uint(lane);
    if (p.use_h32 == 0u && tid < min(p.outliers, 32u)) {
        tg_oc[tid] = ocol[ulong(expert) * p.outliers + tid];
    }
    const device float *cs_e = cs + ulong(expert) * p.K;
    float xam = 0.0f;
    for (uint j = tid * 4u; j < p.K; j += 512u) {
        float4 xv = *(const device float4 *)(xr + j);
        if (p.use_h32 == 0u && p.has_cs != 0u) xv *= *(const device float4 *)(cs_e + j);
        xam = max(xam, max(max(fabs(xv.x), fabs(xv.y)), max(fabs(xv.z), fabs(xv.w))));
    }
    xam = simd_max(xam);
    if (lane == 0u) tg_am0[sg] = xam;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float pre_sc = ds41_half_step_scale(max(max(tg_am0[0], tg_am0[1]), max(tg_am0[2], tg_am0[3])) * 512.0f);
    float inv_pre = (pre_sc == 1.0f) ? 1.0f : (1.0f / pre_sc);

    float ram = 0.0f;
    if (p.K <= 5120u) {
        if (p.use_h32 != 0u) {
            uint nblk = p.K >> 5u;
            for (uint b = uint(sg); b < nblk; b += 4u) {
                uint col = b * 32u + uint(lane);
                float rv = ds41_fwht32_fp32(xr[col] * inv_pre, lane);
                rot_tg[col] = ds41_clamp_half(rv);
                ram = max(ram, fabs(rv));
            }
        } else {
            uint nblk = p.K >> 7u;
            for (uint b = uint(sg); b < nblk; b += 4u) {
                uint base = b * 128u + uint(lane) * 4u;
                float4 sv = *(const device float4 *)(su + base);
                if (p.has_cs != 0u) sv *= *(const device float4 *)(cs_e + base);
                float4 vv = *(const device float4 *)(xr + base) * (sv * inv_pre);
                float v0 = vv.x, v1 = vv.y, v2 = vv.z, v3 = vv.w;
                for (uint o = 0u; o < p.outliers; ++o) {
                    int c = (o < 32u) ? tg_oc[o] : ocol[ulong(expert) * p.outliers + o];
                    if (c >= 0 && (uint(c) >> 7u) == b) {
                        if (uint(c) == base + 0u) v0 = 0.0f;
                        if (uint(c) == base + 1u) v1 = 0.0f;
                        if (uint(c) == base + 2u) v2 = 0.0f;
                        if (uint(c) == base + 3u) v3 = 0.0f;
                    }
                }
                ds41_fwht128_fp32(v0, v1, v2, v3, lane);
                *(threadgroup half4 *)(&rot_tg[base]) = half4(ds41_clamp_half(v0), ds41_clamp_half(v1), ds41_clamp_half(v2), ds41_clamp_half(v3));
                ram = max(ram, max(max(fabs(v0), fabs(v1)), max(fabs(v2), fabs(v3))));
            }
        }
        ram = simd_max(ram);
        if (lane == 0u) tg_am1[sg] = ram;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_am = max(max(tg_am1[0], tg_am1[1]), max(tg_am1[2], tg_am1[3]));
        float q_inv = (tot_am > 0.0f) ? (127.0f / tot_am) : 0.0f;
        if (tid == 0u) row_sc[row] = (tot_am * pre_sc) * (1.0f / 127.0f);
        uint k4 = p.K >> 2u;
        const threadgroup half4 *r4 = reinterpret_cast<const threadgroup half4 *>(rot_tg);
        device char4 *d4 = reinterpret_cast<device char4 *>(dst);
        for (uint j = tid; j < k4; j += 128u) {
            float4 q = clamp(rint(float4(r4[j]) * q_inv), -127.0f, 127.0f);
            d4[j] = char4(char(q.x), char(q.y), char(q.z), char(q.w));
        }
    } else {
        /* Fallback for K > 5120: 2-pass FWHT */
        uint nblk = (p.use_h32 != 0u) ? (p.K >> 5u) : (p.K >> 7u);
        for (uint b = uint(sg); b < nblk; b += 4u) {
            if (p.use_h32 != 0u) {
                uint col = b * 32u + uint(lane);
                ram = max(ram, fabs(ds41_fwht32_fp32(xr[col] * inv_pre, lane)));
            } else {
                uint base = b * 128u + uint(lane) * 4u;
                float4 sv = *(const device float4 *)(su + base);
                if (p.has_cs != 0u) sv *= *(const device float4 *)(cs_e + base);
                float4 vv = *(const device float4 *)(xr + base) * (sv * inv_pre);
                float v0 = vv.x, v1 = vv.y, v2 = vv.z, v3 = vv.w;
                ds41_fwht128_fp32(v0, v1, v2, v3, lane);
                ram = max(ram, max(max(fabs(v0), fabs(v1)), max(fabs(v2), fabs(v3))));
            }
        }
        ram = simd_max(ram);
        if (lane == 0u) tg_am1[sg] = ram;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_am = max(max(tg_am1[0], tg_am1[1]), max(tg_am1[2], tg_am1[3]));
        float q_inv = (tot_am > 0.0f) ? (127.0f / tot_am) : 0.0f;
        if (tid == 0u) row_sc[row] = (tot_am * pre_sc) * (1.0f / 127.0f);
        for (uint b = uint(sg); b < nblk; b += 4u) {
            if (p.use_h32 != 0u) {
                uint col = b * 32u + uint(lane);
                float rv = ds41_fwht32_fp32(xr[col] * inv_pre, lane);
                dst[col] = char(clamp(rint(rv * q_inv), -127.0f, 127.0f));
            } else {
                uint base = b * 128u + uint(lane) * 4u;
                float4 sv = *(const device float4 *)(su + base);
                if (p.has_cs != 0u) sv *= *(const device float4 *)(cs_e + base);
                float4 vv = *(const device float4 *)(xr + base) * (sv * inv_pre);
                float v0 = vv.x, v1 = vv.y, v2 = vv.z, v3 = vv.w;
                ds41_fwht128_fp32(v0, v1, v2, v3, lane);
                *(device char4 *)(dst + base) = char4(char(clamp(rint(v0 * q_inv), -127.0f, 127.0f)),
                                                      char(clamp(rint(v1 * q_inv), -127.0f, 127.0f)),
                                                      char(clamp(rint(v2 * q_inv), -127.0f, 127.0f)),
                                                      char(clamp(rint(v3 * q_inv), -127.0f, 127.0f)));
            }
        }
    }
}

/* (16) Fused BF16/FP32 Router GEMV + SqrtSoftplus + Bias + Top-K for M<=16 (0-ULP == unfused, 0 B TG!) */
struct Ds41RouterFusedP {
    uint M; uint E; uint K; uint topk;
    uint norm_topk; float scale; uint is_f32; uint pad0;
};

/* (16a) Ultra-Lean M=1 AR Router GEMV + SqrtSoftplus + Bias (ZERO a0..a15 bloat, 1 SG/TG -> 384 TGs, 0-ULP!) */
kernel void be_ds41_router_fused_part_m1(
    const device uchar *w_raw [[buffer(0)]],
    const device float *x [[buffer(1)]],
    const device float *bias [[buffer(2)]],
    device float *rt_val [[buffer(3)]],
    device float *rt_sc [[buffer(4)]],
    constant Ds41RouterFusedP &p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    #pragma clang fp contract(off)
    const uint e = tgid;
    if (e >= p.E) return;
    const uint n8 = p.K >> 3u;
    const device float4 *x4 = (const device float4 *)x;
    float acc = 0.0f;
    if (p.is_f32 != 0u) {
        const device float4 *wf = reinterpret_cast<const device float4 *>(w_raw) + ulong(e) * (p.K >> 2u);
        for (uint b = uint(lane); b < n8; b += 32u) {
            uint xb = b * 2u;
            acc += dot(wf[xb + 0u], x4[xb + 0u]) + dot(wf[xb + 1u], x4[xb + 1u]);
        }
    } else {
        const device uint4 *w8 = reinterpret_cast<const device uint4 *>(w_raw) + ulong(e) * n8;
        for (uint b = uint(lane); b < n8; b += 32u) {
            uint4 u = w8[b];
            uint xb = b * 2u;
            acc += dot(float4(as_type<bfloat4>(u.xy)), x4[xb + 0u])
                 + dot(float4(as_type<bfloat4>(u.zw)), x4[xb + 1u]);
        }
    }
    float lg = simd_sum(acc);
    if (lane == 0u) {
        float b_e = bias[e];
        float v = (isfinite(lg) && isfinite(b_e)) ? ds41_sqrtsoftplus(lg) : NAN;
        rt_val[e] = v;
        rt_sc[e] = v + b_e;
    }
}

kernel void be_ds41_router_fused_part(
    const device uchar *w_raw [[buffer(0)]],
    const device float *x [[buffer(1)]],
    const device float *bias [[buffer(2)]],
    device float *rt_val [[buffer(3)]], /* [M, E] sqrtsoftplus values */
    device float *rt_sc [[buffer(4)]],  /* [M, E] sqrtsoftplus + bias scores */
    constant Ds41RouterFusedP &p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    #pragma clang fp contract(off)
    const uint M = min(p.M, 16u);
    const uint e = tgid * 4u + uint(sg);
    if (e >= p.E || M == 0u) return;
    const uint n8 = p.K >> 3u;
    const uint x_stride4 = p.K >> 2u;
    const device float4 *x4 = (const device float4 *)x;
    const float b_e = bias[e];

    /* Ultra-lean M=1 AR fast path (zero inner branches, low live regs, full BW!) */
    if (M == 1u) {
        float acc = 0.0f;
        if (p.is_f32 != 0u) {
            const device float4 *wf = reinterpret_cast<const device float4 *>(w_raw) + ulong(e) * (p.K >> 2u);
            for (uint b = uint(lane); b < n8; b += 32u) {
                uint xb = b * 2u;
                acc += dot(wf[xb + 0u], x4[xb + 0u]) + dot(wf[xb + 1u], x4[xb + 1u]);
            }
        } else {
            const device uint4 *w8 = reinterpret_cast<const device uint4 *>(w_raw) + ulong(e) * n8;
            for (uint b = uint(lane); b < n8; b += 32u) {
                uint4 u = w8[b];
                float4 f0 = float4(as_type<bfloat4>(u.xy));
                float4 f1 = float4(as_type<bfloat4>(u.zw));
                uint xb = b * 2u;
                acc += dot(f0, x4[xb + 0u]) + dot(f1, x4[xb + 1u]);
            }
        }
        float lg = simd_sum(acc);
        if (lane == 0u) {
            float v = (isfinite(lg) && isfinite(b_e)) ? ds41_sqrtsoftplus(lg) : NAN;
            rt_val[e] = v;
            rt_sc[e] = v + b_e;
        }
        return;
    }

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float a8 = 0.0f, a9 = 0.0f, a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f, a14 = 0.0f, a15 = 0.0f;

    if (p.is_f32 != 0u) {
        const device float4 *wf = reinterpret_cast<const device float4 *>(w_raw) + ulong(e) * (p.K >> 2u);
        for (uint b = uint(lane); b < n8; b += 32u) {
            float4 f0 = wf[b * 2u + 0u], f1 = wf[b * 2u + 1u];
            uint xb = b * 2u;
            #define DS_RT_ACC(IDX, ACC) do { \
                if ((IDX) < M) { \
                    const device float4 *xr = x4 + ulong(IDX) * x_stride4 + xb; \
                    (ACC) += dot(f0, xr[0]) + dot(f1, xr[1]); \
                } \
            } while (0)
            DS_RT_ACC(0u, a0); DS_RT_ACC(1u, a1); DS_RT_ACC(2u, a2); DS_RT_ACC(3u, a3);
            DS_RT_ACC(4u, a4); DS_RT_ACC(5u, a5); DS_RT_ACC(6u, a6); DS_RT_ACC(7u, a7);
            if (M > 8u) {
                DS_RT_ACC(8u, a8); DS_RT_ACC(9u, a9); DS_RT_ACC(10u, a10); DS_RT_ACC(11u, a11);
                DS_RT_ACC(12u, a12); DS_RT_ACC(13u, a13); DS_RT_ACC(14u, a14); DS_RT_ACC(15u, a15);
            }
            #undef DS_RT_ACC
        }
    } else {
        const device uint4 *w8 = reinterpret_cast<const device uint4 *>(w_raw) + ulong(e) * n8;
        for (uint b = uint(lane); b < n8; b += 32u) {
            uint4 u = w8[b];
            float4 f0 = float4(as_type<bfloat4>(u.xy));
            float4 f1 = float4(as_type<bfloat4>(u.zw));
            uint xb = b * 2u;
            #define DS_RT_ACC(IDX, ACC) do { \
                if ((IDX) < M) { \
                    const device float4 *xr = x4 + ulong(IDX) * x_stride4 + xb; \
                    (ACC) += dot(f0, xr[0]) + dot(f1, xr[1]); \
                } \
            } while (0)
            DS_RT_ACC(0u, a0); DS_RT_ACC(1u, a1); DS_RT_ACC(2u, a2); DS_RT_ACC(3u, a3);
            DS_RT_ACC(4u, a4); DS_RT_ACC(5u, a5); DS_RT_ACC(6u, a6); DS_RT_ACC(7u, a7);
            if (M > 8u) {
                DS_RT_ACC(8u, a8); DS_RT_ACC(9u, a9); DS_RT_ACC(10u, a10); DS_RT_ACC(11u, a11);
                DS_RT_ACC(12u, a12); DS_RT_ACC(13u, a13); DS_RT_ACC(14u, a14); DS_RT_ACC(15u, a15);
            }
            #undef DS_RT_ACC
        }
    }

    #define DS_RT_EMIT(IDX, ACC) do { \
        if ((IDX) < M) { \
            float lg = simd_sum((ACC)); \
            if (lane == 0u) { \
                float v = (isfinite(lg) && isfinite(b_e)) ? ds41_sqrtsoftplus(lg) : NAN; \
                ulong off = ulong(IDX) * p.E + e; \
                rt_val[off] = v; \
                rt_sc[off] = v + b_e; \
            } \
        } \
    } while (0)
    DS_RT_EMIT(0u, a0); DS_RT_EMIT(1u, a1); DS_RT_EMIT(2u, a2); DS_RT_EMIT(3u, a3);
    DS_RT_EMIT(4u, a4); DS_RT_EMIT(5u, a5); DS_RT_EMIT(6u, a6); DS_RT_EMIT(7u, a7);
    if (M > 8u) {
        DS_RT_EMIT(8u, a8); DS_RT_EMIT(9u, a9); DS_RT_EMIT(10u, a10); DS_RT_EMIT(11u, a11);
        DS_RT_EMIT(12u, a12); DS_RT_EMIT(13u, a13); DS_RT_EMIT(14u, a14); DS_RT_EMIT(15u, a15);
    }
    #undef DS_RT_EMIT
}

kernel void be_ds41_router_fused_reduce(
    const device float *rt_val [[buffer(0)]],
    const device float *rt_sc [[buffer(1)]],
    device int *ids [[buffer(2)]],
    device float *weights [[buffer(3)]],
    constant Ds41RouterFusedP &p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.M) return;
    threadgroup float scores[16][33]; /* 2,112 B */
    threadgroup float maxima[8];
    threadgroup uint indices[8];
    threadgroup float selected[16];
    threadgroup int chosen[16];
    threadgroup uint choice_tg;
    threadgroup atomic_uint bad_tg;

    if (tid == 0u) atomic_store_explicit(&bad_tg, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = uint(tid); e < p.E; e += 256u) {
        float sc = rt_sc[ulong(row) * p.E + e];
        if (!isfinite(sc)) atomic_store_explicit(&bad_tg, 1u, memory_order_relaxed);
        scores[e >> 5u][e & 31u] = sc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0u; k < p.topk; ++k) {
        float best = -INFINITY;
        uint which = 0xffffffffu;
        for (uint e = uint(tid); e < p.E; e += 256u) {
            float s = scores[e >> 5u][e & 31u];
            if (s > best || (s == best && e < which)) { best = s; which = e; }
        }
        float m = simd_max(best);
        uint id = simd_min((best == m) ? which : 0xffffffffu);
        if (lane == 0u) { maxima[sg] = m; indices[sg] = id; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float b = (lane < 8u) ? maxima[lane] : -INFINITY;
            uint i = (lane < 8u) ? indices[lane] : 0xffffffffu;
            float gm = simd_max(b);
            uint gid = simd_min((b == gm) ? i : 0xffffffffu);
            if (lane == 0u) {
                choice_tg = gid;
                chosen[k] = (gid < p.E) ? int(gid) : -1;
                selected[k] = (gid < p.E) ? rt_val[ulong(row) * p.E + gid] : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u && choice_tg < p.E) scores[choice_tg >> 5u][choice_tg & 31u] = -INFINITY;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float den = 0.0f;
        for (uint k = 0u; k < p.topk; ++k) den += selected[k];
        bool ok = (atomic_load_explicit(&bad_tg, memory_order_relaxed) == 0u);
        float dscale = (p.norm_topk != 0u && p.topk > 1u) ? (den + 1e-20f) : 1.0f;
        for (uint k = 0u; k < p.topk; ++k) {
            ids[ulong(row) * p.topk + k] = ok ? chosen[k] : -1;
            weights[ulong(row) * p.topk + k] = ok ? ((selected[k] / dscale) * p.scale) : NAN;
        }
    }
}

/* Wave 33A: Native 0-ULP M=1..16 GGUF Q1_0 (gt=41, 18 B / 128 weights, +/- d) 3D Routed MoE Gate+Up & Down!
 * 0 B TG SRAM, 0 BC, coalesced float4 x loads shared across Gate & Up, exact clamp-10 SwiGLU. */
struct Ds41MoeQ10P { uint top_k; uint N; uint K; uint bsz_row; float swiglu_limit; uint pad0; };

kernel void be_ds41_moe_q1_0_gu(
    const device uint8_t *gw [[buffer(0)]],
    const device uint8_t *uw [[buffer(1)]],
    const device int *top_ids [[buffer(2)]],
    const device float *x [[buffer(3)]],
    device float *act [[buffer(4)]],
    constant Ds41MoeQ10P &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + uint(sg);
    uint gslot = tgid.y;
    if (row >= p.N) return;
    uint m_tok = gslot / p.top_k;
    uint ex = uint(max(top_ids[gslot], 0));
    ulong er = ulong(ex) * p.N + row;
    const device uint8_t *gb = gw + er * p.bsz_row;
    const device uint8_t *ub = uw + er * p.bsz_row;
    const device float4 *x4 = reinterpret_cast<const device float4 *>(x + ulong(m_tok) * p.K);
    uint bpr = p.K >> 7u;
    uint boff = 2u + (uint(lane) >> 1u);
    uint nsh  = (uint(lane) & 1u) * 4u;
    float ag = 0.0f, au = 0.0f;
    for (uint b = 0u; b < bpr; ++b) {
        float4 xv = x4[b * 32u + uint(lane)];
        const device uint8_t *gp = gb + ulong(b) * 18ul;
        const device uint8_t *up = ub + ulong(b) * 18ul;
        float dg = float(as_type<half>(ushort(uint(gp[0]) | (uint(gp[1]) << 8u))));
        float du = float(as_type<half>(ushort(uint(up[0]) | (uint(up[1]) << 8u))));
        uint ng = (uint(gp[boff]) >> nsh) & 15u;
        uint nu = (uint(up[boff]) >> nsh) & 15u;
        float4 sg4 = float4((ng & 1u) ? 1.0f : -1.0f, (ng & 2u) ? 1.0f : -1.0f,
                            (ng & 4u) ? 1.0f : -1.0f, (ng & 8u) ? 1.0f : -1.0f);
        float4 su4 = float4((nu & 1u) ? 1.0f : -1.0f, (nu & 2u) ? 1.0f : -1.0f,
                            (nu & 4u) ? 1.0f : -1.0f, (nu & 8u) ? 1.0f : -1.0f);
        ag = fma(dg, dot(sg4, xv), ag);
        au = fma(du, dot(su4, xv), au);
    }
    ag = simd_sum(ag);
    au = simd_sum(au);
    if (lane == 0u) act[ulong(gslot) * p.N + row] = ds41_clamped_swiglu(ag, au, p.swiglu_limit);
}

kernel void be_ds41_moe_q1_0_dn(
    const device uint8_t *dw [[buffer(0)]],
    const device int *top_ids [[buffer(1)]],
    const device float *top_w [[buffer(2)]],
    const device float *act [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant Ds41MoeQ10P &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + uint(sg);
    uint m_tok = tgid.y;
    if (row >= p.N) return;
    uint bpr = p.K >> 7u;
    uint boff = 2u + (uint(lane) >> 1u);
    uint nsh  = (uint(lane) & 1u) * 4u;
    float acc = 0.0f;
    for (uint s = 0u; s < p.top_k; ++s) {
        uint gslot = m_tok * p.top_k + s;
        uint ex = uint(max(top_ids[gslot], 0));
        float rw = top_w[gslot];
        const device uint8_t *db = dw + (ulong(ex) * p.N + row) * p.bsz_row;
        const device float4 *a4 = reinterpret_cast<const device float4 *>(act + ulong(gslot) * p.K);
        float ad = 0.0f;
        for (uint b = 0u; b < bpr; ++b) {
            float4 av = a4[b * 32u + uint(lane)];
            const device uint8_t *dp = db + ulong(b) * 18ul;
            float dd = float(as_type<half>(ushort(uint(dp[0]) | (uint(dp[1]) << 8u))));
            uint nd = (uint(dp[boff]) >> nsh) & 15u;
            float4 sd4 = float4((nd & 1u) ? 1.0f : -1.0f, (nd & 2u) ? 1.0f : -1.0f,
                                (nd & 4u) ? 1.0f : -1.0f, (nd & 8u) ? 1.0f : -1.0f);
            ad = fma(dd, dot(sd4, av), ad);
        }
        acc = fma(rw, simd_sum(ad), acc);
    }
    if (lane == 0u) out[ulong(m_tok) * p.N + row] = acc;
}

/* Universal Strided-Slot Offload Kernels for DS4.1 Routed Experts (JANGT/JANGH/CB2, NVFP4/MXFP4, GGUF Q1_0):
 *   - 0 extra VRAM, fixed global slab arena, exact 0-ULP parity with resident DS4.1 decode/prefill kernels! */
struct Ds41OffJangP {
    ulong slot_stride; ulong off_g; ulong off_u; ulong off_d;
    uint M; uint N; uint K; uint words;
    uint experts; uint topk; uint codec; uint mult;
    uint outliers; uint has_cs; uint has_outliers; uint use_h32;
    float mean0; float mean1; float inv_std0; float inv_std1;
    float swiglu_limit; uint pad0; uint pad1; uint pad2;
};

kernel void be_ds41_offload_jang_pair_swiglu(
    const device float *x [[buffer(0)]],
    const device float *su [[buffer(1)]],
    const device float *cs [[buffer(2)]],
    const device int *ocol [[buffer(3)]],
    const device uint8_t *pool [[buffer(4)]],
    const device float *sc_gate_f32 [[buffer(5)]],
    const device half *sc_gate_f16 [[buffer(6)]],
    const device half *wo_gate [[buffer(7)]],
    const device float *sc_up_f32 [[buffer(8)]],
    const device half *sc_up_f16 [[buffer(9)]],
    const device half *wo_up [[buffer(10)]],
    const device float *cb_gate [[buffer(11)]],
    const device float *cb_up [[buffer(12)]],
    const device int *moe_slots [[buffer(13)]],
    const device int *route_ids [[buffer(14)]],
    device float *inter_out [[buffer(15)]],
    constant Ds41OffJangP &p [[buffer(16)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n0 = tgid.x * 16u + uint(sg) * 4u;
    uint gslot = tgid.y;
    if (gslot >= p.M * p.topk) return;
    uint m_tok = gslot / p.topk;
    int e_id = route_ids[gslot];
    if (e_id < 0 || uint(e_id) >= p.experts) {
        if (lane == 0u) {
            for (uint r = 0u; r < 4u; ++r)
                if (n0 + r < p.N) inter_out[ulong(gslot) * p.N + n0 + r] = NAN;
        }
        return;
    }
    uint expert = uint(e_id);
    uint sid = uint(max(moe_slots[gslot], 0));
    ulong sb = ulong(sid) * p.slot_stride;

    alignas(16) threadgroup float xrot_blk[16][33]; /* 2,112 B (1-way 0 BC!) */
    threadgroup int tg_oc[32];                      /*   128 B -> 2,240 B (GOLD!) */

    uint tid = uint(sg) * 32u + uint(lane);
    uint n_out = min(p.outliers, 32u);
    if (p.has_outliers != 0u && tid < n_out) {
        tg_oc[tid] = ocol[ulong(expert) * p.outliers + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device float *xm = x + ulong(m_tok) * p.K;
    const device float *cs_e = cs + ulong(expert) * p.K;
    const ulong exp_base = ulong(expert) * ulong(p.N);
    const uint r0 = min(n0 + 0u, p.N - 1u);
    const uint r1 = min(n0 + 1u, p.N - 1u);
    const uint r2 = min(n0 + 2u, p.N - 1u);
    const uint r3 = min(n0 + 3u, p.N - 1u);
    const ulong ri0 = exp_base + r0, ri1 = exp_base + r1, ri2 = exp_base + r2, ri3 = exp_base + r3;
    const device uint *g_base = (const device uint *)(pool + sb + p.off_g);
    const device uint *u_base = (const device uint *)(pool + sb + p.off_u);
    const device uint *wg0 = g_base + ulong(r0) * ulong(p.words), *wu0 = u_base + ulong(r0) * ulong(p.words);
    const device uint *wg1 = g_base + ulong(r1) * ulong(p.words), *wu1 = u_base + ulong(r1) * ulong(p.words);
    const device uint *wg2 = g_base + ulong(r2) * ulong(p.words), *wu2 = u_base + ulong(r2) * ulong(p.words);
    const device uint *wg3 = g_base + ulong(r3) * ulong(p.words), *wu3 = u_base + ulong(r3) * ulong(p.words);
    const half2 inv_std_h = half2(half(p.inv_std0), half(p.inv_std1));
    const half2 neg_mu_isd_h = half2(half(-p.mean0 * p.inv_std0), half(-p.mean1 * p.inv_std1));
    const float4 cbg = (p.codec == 16u) ? *(const device float4 *)(cb_gate) : float4(0.0f);
    const float4 cbu = (p.codec == 16u) ? *(const device float4 *)(cb_up)   : float4(0.0f);

    float4 ag(0.0f), au(0.0f);
    for (uint block = 0u; block < p.K; block += 512u) {
        uint sg_base = block + uint(sg) * 128u;
        if (sg_base < p.K) {
            if (p.use_h32 != 0u) {
                #pragma clang loop unroll(full)
                for (uint sb_i = 0u; sb_i < 4u; ++sb_i) {
                    uint col = sg_base + sb_i * 32u + uint(lane);
                    xrot_blk[uint(sg) * 4u + sb_i][lane] =
                        (col < p.K) ? ds41_fwht32_fp32(xm[col], lane) : 0.0f;
                }
            } else {
                uint col4 = sg_base + uint(lane) * 4u;
                float4 sv = *(const device float4 *)(su + col4);
                if (p.has_cs != 0u) sv *= *(const device float4 *)(cs_e + col4);
                float4 vv = *(const device float4 *)(xm + col4) * sv;
                float v0 = vv.x, v1 = vv.y, v2 = vv.z, v3 = vv.w;
                if (p.has_outliers != 0u) {
                    uint b_id = sg_base >> 7u;
                    for (uint o = 0u; o < n_out; ++o) {
                        int c = tg_oc[o];
                        if (c >= 0 && (uint(c) >> 7u) == b_id) {
                            if (uint(c) == col4 + 0u) v0 = 0.0f;
                            if (uint(c) == col4 + 1u) v1 = 0.0f;
                            if (uint(c) == col4 + 2u) v2 = 0.0f;
                            if (uint(c) == col4 + 3u) v3 = 0.0f;
                        }
                    }
                }
                ds41_fwht128_fp32(v0, v1, v2, v3, lane);
                uint xr = uint(sg) * 4u + (uint(lane) >> 3u);
                uint xc = (uint(lane) & 7u) * 4u;
                xrot_blk[xr][xc + 0u] = v0; xrot_blk[xr][xc + 1u] = v1;
                xrot_blk[xr][xc + 2u] = v2; xrot_blk[xr][xc + 3u] = v3;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint first = block + uint(lane) * 16u;
        if (n0 < p.N && first < p.K) {
            const threadgroup float *xp = &xrot_blk[uint(lane) >> 1u][(uint(lane) & 1u) * 16u];
            float4 x0(xp[0], xp[1], xp[2], xp[3]), x1(xp[4], xp[5], xp[6], xp[7]);
            float4 x2(xp[8], xp[9], xp[10], xp[11]), x3(xp[12], xp[13], xp[14], xp[15]);
            ag.x += ds41_dot16_jang_reg(wg0, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbg, x0, x1, x2, x3);
            au.x += ds41_dot16_jang_reg(wu0, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbu, x0, x1, x2, x3);
            if (n0 + 1u < p.N) {
                ag.y += ds41_dot16_jang_reg(wg1, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbg, x0, x1, x2, x3);
                au.y += ds41_dot16_jang_reg(wu1, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbu, x0, x1, x2, x3);
            }
            if (n0 + 2u < p.N) {
                ag.z += ds41_dot16_jang_reg(wg2, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbg, x0, x1, x2, x3);
                au.z += ds41_dot16_jang_reg(wu2, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbu, x0, x1, x2, x3);
            }
            if (n0 + 3u < p.N) {
                ag.w += ds41_dot16_jang_reg(wg3, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbg, x0, x1, x2, x3);
                au.w += ds41_dot16_jang_reg(wu3, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbu, x0, x1, x2, x3);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (n0 >= p.N) return;
    bool f32_sc = (p.codec >= 2u && p.codec <= 6u);
    #define DS_OFF_J_EMIT(R, AGV, AUV, RI) do { \
        if (n0 + (R) < p.N) { \
            float dg = simd_sum((AGV)); \
            float du = simd_sum((AUV)); \
            float eg = 0.0f, eu = 0.0f; \
            if (p.has_outliers != 0u && uint(lane) < p.outliers) { \
                int c = (uint(lane) < 32u) ? tg_oc[lane] : ocol[ulong(expert) * p.outliers + lane]; \
                if (c >= 0 && uint(c) < p.K) { \
                    float xv = xm[uint(c)]; \
                    eg = xv * float(wo_gate[(RI) * ulong(p.outliers) + lane]); \
                    eu = xv * float(wo_up[(RI) * ulong(p.outliers) + lane]); \
                } \
            } \
            eg = simd_sum(eg); eu = simd_sum(eu); \
            if (lane == 0u) { \
                float sg_v = f32_sc ? sc_gate_f32[(RI)] : float(sc_gate_f16[(RI)]); \
                float su_v = f32_sc ? sc_up_f32[(RI)]   : float(sc_up_f16[(RI)]); \
                inter_out[ulong(gslot) * p.N + n0 + (R)] = ds41_clamped_swiglu(fma(dg, sg_v, eg), fma(du, su_v, eu), p.swiglu_limit); \
            } \
        } \
    } while (0)
    DS_OFF_J_EMIT(0u, ag.x, au.x, ri0);
    DS_OFF_J_EMIT(1u, ag.y, au.y, ri1);
    DS_OFF_J_EMIT(2u, ag.z, au.z, ri2);
    DS_OFF_J_EMIT(3u, ag.w, au.w, ri3);
    #undef DS_OFF_J_EMIT
}

kernel void be_ds41_offload_jang_down_combine(
    const device float *inter [[buffer(0)]],
    const device float *su [[buffer(1)]],
    const device float *cs [[buffer(2)]],
    const device int *ocol [[buffer(3)]],
    const device uint8_t *pool [[buffer(4)]],
    const device float *sc_f32 [[buffer(5)]],
    const device half *sc_f16 [[buffer(6)]],
    const device half *wo_down [[buffer(7)]],
    const device float *cb_down [[buffer(8)]],
    const device int *moe_slots [[buffer(9)]],
    const device int *route_ids [[buffer(10)]],
    const device float *route_weights [[buffer(11)]],
    device float *out [[buffer(12)]],
    constant Ds41OffJangP &p [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n0 = tgid.x * 16u + uint(sg) * 4u;
    uint m_tok = tgid.y;
    if (m_tok >= p.M) return;
    alignas(16) threadgroup float xrot_blk[16][33]; /* 2,112 B (1-way 0 BC!) */
    threadgroup int tg_oc[32];                      /*   128 B -> 2,240 B (GOLD!) */

    const half2 inv_std_h = half2(half(p.inv_std0), half(p.inv_std1));
    const half2 neg_mu_isd_h = half2(half(-p.mean0 * p.inv_std0), half(-p.mean1 * p.inv_std1));
    const float4 cbd = (p.codec == 16u) ? *(const device float4 *)(cb_down) : float4(0.0f);
    const bool f32_sc = (p.codec >= 2u && p.codec <= 6u);
    uint tid = uint(sg) * 32u + uint(lane);
    uint n_out = min(p.outliers, 32u);
    const uint r0 = min(n0 + 0u, p.N - 1u);
    const uint r1 = min(n0 + 1u, p.N - 1u);
    const uint r2 = min(n0 + 2u, p.N - 1u);
    const uint r3 = min(n0 + 3u, p.N - 1u);

    float4 total(0.0f);
    for (uint s = 0u; s < p.topk; ++s) {
        uint gslot = m_tok * p.topk + s;
        int e_id = route_ids[gslot];
        if (e_id < 0 || uint(e_id) >= p.experts) { total = float4(NAN); continue; }
        uint expert = uint(e_id);
        uint sid = uint(max(moe_slots[gslot], 0));
        float rw = route_weights[gslot];
        if (p.has_outliers != 0u && tid < n_out) {
            tg_oc[tid] = ocol[ulong(expert) * p.outliers + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const device float *xs = inter + ulong(gslot) * p.K;
        const device float *cs_e = cs + ulong(expert) * p.K;
        const ulong exp_base = ulong(expert) * ulong(p.N);
        const ulong ri0 = exp_base + r0, ri1 = exp_base + r1, ri2 = exp_base + r2, ri3 = exp_base + r3;
        const device uint *d_base = (const device uint *)(pool + ulong(sid) * p.slot_stride + p.off_d);
        const device uint *wd0 = d_base + ulong(r0) * ulong(p.words);
        const device uint *wd1 = d_base + ulong(r1) * ulong(p.words);
        const device uint *wd2 = d_base + ulong(r2) * ulong(p.words);
        const device uint *wd3 = d_base + ulong(r3) * ulong(p.words);

        float4 acc(0.0f);
        for (uint block = 0u; block < p.K; block += 512u) {
            uint sg_base = block + uint(sg) * 128u;
            if (sg_base < p.K) {
                if (p.use_h32 != 0u) {
                    #pragma clang loop unroll(full)
                    for (uint sb_i = 0u; sb_i < 4u; ++sb_i) {
                        uint col = sg_base + sb_i * 32u + uint(lane);
                        xrot_blk[uint(sg) * 4u + sb_i][lane] =
                            (col < p.K) ? ds41_fwht32_fp32(xs[col], lane) : 0.0f;
                    }
                } else {
                    uint col4 = sg_base + uint(lane) * 4u;
                    float4 sv = *(const device float4 *)(su + col4);
                    if (p.has_cs != 0u) sv *= *(const device float4 *)(cs_e + col4);
                    float4 vv = *(const device float4 *)(xs + col4) * sv;
                    float v0 = vv.x, v1 = vv.y, v2 = vv.z, v3 = vv.w;
                    if (p.has_outliers != 0u) {
                        uint b_id = sg_base >> 7u;
                        for (uint o = 0u; o < n_out; ++o) {
                            int c = tg_oc[o];
                            if (c >= 0 && (uint(c) >> 7u) == b_id) {
                                if (uint(c) == col4 + 0u) v0 = 0.0f;
                                if (uint(c) == col4 + 1u) v1 = 0.0f;
                                if (uint(c) == col4 + 2u) v2 = 0.0f;
                                if (uint(c) == col4 + 3u) v3 = 0.0f;
                            }
                        }
                    }
                    ds41_fwht128_fp32(v0, v1, v2, v3, lane);
                    uint xr = uint(sg) * 4u + (uint(lane) >> 3u);
                    uint xc = (uint(lane) & 7u) * 4u;
                    xrot_blk[xr][xc + 0u] = v0; xrot_blk[xr][xc + 1u] = v1;
                    xrot_blk[xr][xc + 2u] = v2; xrot_blk[xr][xc + 3u] = v3;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint first = block + uint(lane) * 16u;
            if (n0 < p.N && first < p.K) {
                const threadgroup float *xp = &xrot_blk[uint(lane) >> 1u][(uint(lane) & 1u) * 16u];
                float4 x0(xp[0], xp[1], xp[2], xp[3]), x1(xp[4], xp[5], xp[6], xp[7]);
                float4 x2(xp[8], xp[9], xp[10], xp[11]), x3(xp[12], xp[13], xp[14], xp[15]);
                acc.x += ds41_dot16_jang_reg(wd0, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbd, x0, x1, x2, x3);
                if (n0 + 1u < p.N) acc.y += ds41_dot16_jang_reg(wd1, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbd, x0, x1, x2, x3);
                if (n0 + 2u < p.N) acc.z += ds41_dot16_jang_reg(wd2, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbd, x0, x1, x2, x3);
                if (n0 + 3u < p.N) acc.w += ds41_dot16_jang_reg(wd3, first, p.words, p.codec, p.mult, inv_std_h, neg_mu_isd_h, cbd, x0, x1, x2, x3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (n0 < p.N) {
            #define DS_OFF_J_DN(R, AV, RI, TOT) do { \
                if (n0 + (R) < p.N) { \
                    float dsum = simd_sum((AV)); \
                    float exv = 0.0f; \
                    if (p.has_outliers != 0u && uint(lane) < p.outliers) { \
                        int c = (uint(lane) < 32u) ? tg_oc[lane] : ocol[ulong(expert) * p.outliers + lane]; \
                        if (c >= 0 && uint(c) < p.K) exv = xs[uint(c)] * float(wo_down[(RI) * ulong(p.outliers) + lane]); \
                    } \
                    exv = simd_sum(exv); \
                    if (lane == 0u) { \
                        float sc = f32_sc ? sc_f32[(RI)] : float(sc_f16[(RI)]); \
                        (TOT) = fma(rw, fma(dsum, sc, exv), (TOT)); \
                    } \
                } \
            } while (0)
            DS_OFF_J_DN(0u, acc.x, ri0, total.x);
            DS_OFF_J_DN(1u, acc.y, ri1, total.y);
            DS_OFF_J_DN(2u, acc.z, ri2, total.z);
            DS_OFF_J_DN(3u, acc.w, ri3, total.w);
            #undef DS_OFF_J_DN
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0u) {
        device float *om = out + ulong(m_tok) * p.N;
        if (n0 + 0u < p.N) om[n0 + 0u] = total.x;
        if (n0 + 1u < p.N) om[n0 + 1u] = total.y;
        if (n0 + 2u < p.N) om[n0 + 2u] = total.z;
        if (n0 + 3u < p.N) om[n0 + 3u] = total.w;
    }
}

/* 0-ULP FP16x2 Strided-Slot Offload JANGT Pair Gate+Up+SwiGLU (bit-exact with be_ds41_jangtq2_pair_fast_b{2..6}!)
 *   Grid: [ceil_div(I, 4), w_m * topk, 1], Group: [128, 1, 1], 0 B TG SRAM, 0 B alloca. */
template <uint CODEC>
inline void ds41_offload_jangt_pair_fast_core(
    const device half *x_rot_h, const device float *x_row_sc, const device float2 *x_sum_eo,
    const device float *x_orig, const device int *ocol,
    const device uint8_t *pool, const device float *sc_gate, const device half *wo_gate,
    const device float *sc_up, const device half *wo_up,
    const device int *moe_slots, const device int *route_ids,
    device float *inter_out, constant Ds41OffJangP &p,
    uint2 tgid, ushort sg, ushort lane)
{
    #pragma clang fp contract(off)
    const uint n0 = tgid.x * 4u + uint(sg);
    const uint route = tgid.y;
    if (n0 >= p.N || route >= p.M * p.topk) return;
    int e_id = route_ids[route];
    if (e_id < 0 || uint(e_id) >= p.experts) {
        if (lane == 0u) inter_out[ulong(route) * p.N + n0] = NAN;
        return;
    }
    const uint expert = uint(e_id);
    const uint sid = uint(max(moe_slots[route], 0));
    const ulong sb = ulong(sid) * p.slot_stride;
    const ulong ri0 = ulong(expert) * ulong(p.N) + n0;
    const device uint *wg0 = (const device uint *)(pool + sb + p.off_g) + ulong(n0) * ulong(p.words);
    const device uint *wu0 = (const device uint *)(pool + sb + p.off_u) + ulong(n0) * ulong(p.words);
    const device half4 *xh4 = (const device half4 *)(x_rot_h + ulong(route) * p.K);

    float ge0 = 0.0f, go0 = 0.0f, ue0 = 0.0f, uo0 = 0.0f;
    for (uint first = uint(lane) * 32u; first < p.K; first += 1024u) {
        const device half4 *xp = xh4 + (first >> 2u);
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
        float2 dg = ds41_dot8_h2f(ds41_unpack16_jt<CODEC>(wg0, first, p.words, p.mult), x0, x1, x2, x3)
                  + ds41_dot8_h2f(ds41_unpack16_jt<CODEC>(wg0, first + 16u, p.words, p.mult), x4, x5, x6, x7);
        float2 du = ds41_dot8_h2f(ds41_unpack16_jt<CODEC>(wu0, first, p.words, p.mult), x0, x1, x2, x3)
                  + ds41_dot8_h2f(ds41_unpack16_jt<CODEC>(wu0, first + 16u, p.words, p.mult), x4, x5, x6, x7);
        ge0 += dg.x; go0 += dg.y; ue0 += du.x; uo0 += du.y;
    }

    const float rsc = x_row_sc[route];
    const float2 seo = x_sum_eo[route];
    float dg = ((simd_sum(ge0) - p.mean0 * seo.x) * p.inv_std0 + (simd_sum(go0) - p.mean1 * seo.y) * p.inv_std1) * rsc;
    float du = ((simd_sum(ue0) - p.mean0 * seo.x) * p.inv_std0 + (simd_sum(uo0) - p.mean1 * seo.y) * p.inv_std1) * rsc;
    float eg = 0.0f, eu = 0.0f;
    if (p.has_outliers != 0u) {
        const device float *xm = x_orig + ulong(route / p.topk) * p.K;
        for (uint o = uint(lane); o < p.outliers; o += 32u) {
            int oc = ocol[ulong(expert) * p.outliers + o];
            if (oc >= 0 && uint(oc) < p.K) {
                float xv = xm[uint(oc)];
                eg = fma(xv, float(wo_gate[ri0 * ulong(p.outliers) + o]), eg);
                eu = fma(xv, float(wo_up[ri0 * ulong(p.outliers) + o]), eu);
            }
        }
        eg = simd_sum(eg); eu = simd_sum(eu);
    }
    if (lane == 0u) {
        inter_out[ulong(route) * p.N + n0] = ds41_clamped_swiglu(fma(dg, sc_gate[ri0], eg), fma(du, sc_up[ri0], eu), p.swiglu_limit);
    }
}

/* 0-ULP FP16x2 Strided-Slot Offload JANGT Down+Combine (bit-exact with be_ds41_jangtq2_down_fast_b{2..6}!)
 *   Grid: [ceil_div(D, 4), w_m, 1], Group: [128, 1, 1], 0 B TG SRAM, 0 B alloca. */
template <uint CODEC>
inline void ds41_offload_jangt_down_fast_core(
    const device half *inter_rot_h, const device float *x_row_sc, const device float2 *x_sum_eo,
    const device float *inter_orig, const device int *ocol,
    const device uint8_t *pool, const device float *sc_down, const device half *wo_down,
    const device int *moe_slots, const device int *route_ids, const device float *route_weights,
    device float *out_f32, constant Ds41OffJangP &p,
    uint2 tgid, ushort sg, ushort lane)
{
    #pragma clang fp contract(off)
    const uint n0 = tgid.x * 4u + uint(sg);
    const uint m_tok = tgid.y;
    if (n0 >= p.N || m_tok >= p.M) return;

    float tot0 = 0.0f;
    for (uint s = 0u; s < p.topk; ++s) {
        uint gslot = m_tok * p.topk + s;
        int e_id = route_ids[gslot];
        if (e_id < 0 || uint(e_id) >= p.experts) { tot0 = NAN; continue; }
        uint expert = uint(e_id);
        uint sid = uint(max(moe_slots[gslot], 0));
        float rw = route_weights[gslot];
        const ulong ri0 = ulong(expert) * ulong(p.N) + n0;
        const device uint *wd0 = (const device uint *)(pool + ulong(sid) * p.slot_stride + p.off_d) + ulong(n0) * ulong(p.words);
        const device half4 *xh4 = (const device half4 *)(inter_rot_h + ulong(gslot) * p.K);

        float e0 = 0.0f, o0 = 0.0f;
        for (uint first = uint(lane) * 16u; first < p.K; first += 512u) {
            const device half4 *xp = xh4 + (first >> 2u);
            float2 dd = ds41_dot8_h2f(ds41_unpack16_jt<CODEC>(wd0, first, p.words, p.mult), xp[0], xp[1], xp[2], xp[3]);
            e0 += dd.x; o0 += dd.y;
        }

        const float rsc = x_row_sc[gslot];
        const float2 seo = x_sum_eo[gslot];
        const device float *xs_orig = inter_orig + ulong(gslot) * p.K;
        float ex0 = 0.0f;
        if (p.has_outliers != 0u) {
            for (uint o = uint(lane); o < p.outliers; o += 32u) {
                int oc = ocol[ulong(expert) * p.outliers + o];
                if (oc >= 0 && uint(oc) < p.K) {
                    ex0 = fma(xs_orig[uint(oc)], float(wo_down[ri0 * ulong(p.outliers) + o]), ex0);
                }
            }
            ex0 = simd_sum(ex0);
        }
        float d0 = ((simd_sum(e0) - p.mean0 * seo.x) * p.inv_std0 + (simd_sum(o0) - p.mean1 * seo.y) * p.inv_std1) * rsc;
        if (lane == 0u) tot0 = fma(rw, fma(d0, sc_down[ri0], ex0), tot0);
    }

    if (lane == 0u) out_f32[ulong(m_tok) * p.N + n0] = tot0;
}

#define DS41_DEF_OFF_JANG_FAST(B) \
kernel void be_ds41_offload_jang_pair_fast_b##B( \
    const device half *x_rot_h [[buffer(0)]], const device float *x_row_sc [[buffer(1)]], const device float2 *x_sum_eo [[buffer(2)]], \
    const device float *x_orig [[buffer(3)]], const device int *ocol [[buffer(4)]], \
    const device uint8_t *pool [[buffer(5)]], const device float *sc_gate [[buffer(6)]], const device half *wo_gate [[buffer(7)]], \
    const device float *sc_up [[buffer(8)]], const device half *wo_up [[buffer(9)]], \
    const device int *moe_slots [[buffer(10)]], const device int *route_ids [[buffer(11)]], \
    device float *inter_out [[buffer(12)]], constant Ds41OffJangP &p [[buffer(13)]], \
    uint2 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) \
{ ds41_offload_jangt_pair_fast_core<B##u>(x_rot_h, x_row_sc, x_sum_eo, x_orig, ocol, pool, sc_gate, wo_gate, sc_up, wo_up, moe_slots, route_ids, inter_out, p, tgid, sg, lane); } \
kernel void be_ds41_offload_jang_down_fast_b##B( \
    const device half *inter_rot_h [[buffer(0)]], const device float *x_row_sc [[buffer(1)]], const device float2 *x_sum_eo [[buffer(2)]], \
    const device float *inter_orig [[buffer(3)]], const device int *ocol [[buffer(4)]], \
    const device uint8_t *pool [[buffer(5)]], const device float *sc_down [[buffer(6)]], const device half *wo_down [[buffer(7)]], \
    const device int *moe_slots [[buffer(8)]], const device int *route_ids [[buffer(9)]], const device float *route_weights [[buffer(10)]], \
    device float *out_f32 [[buffer(11)]], constant Ds41OffJangP &p [[buffer(12)]], \
    uint2 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) \
{ ds41_offload_jangt_down_fast_core<B##u>(inter_rot_h, x_row_sc, x_sum_eo, inter_orig, ocol, pool, sc_down, wo_down, moe_slots, route_ids, route_weights, out_f32, p, tgid, sg, lane); }

DS41_DEF_OFF_JANG_FAST(2)
DS41_DEF_OFF_JANG_FAST(3)
DS41_DEF_OFF_JANG_FAST(4)
DS41_DEF_OFF_JANG_FAST(5)
DS41_DEF_OFF_JANG_FAST(6)
#undef DS41_DEF_OFF_JANG_FAST

struct Ds41OffFp4P {
    ulong slot_stride; ulong off_w0; ulong off_s0; ulong off_w1; ulong off_s1;
    uint M; uint N; uint K; uint experts; uint topk; uint is_nvfp4;
    float swiglu_limit; uint pad0;
};

kernel void be_ds41_offload_fp4_pair_swiglu(
    const device float *x [[buffer(0)]],
    const device uint8_t *pool [[buffer(1)]],
    const device float *gs_gate [[buffer(2)]],
    const device float *gs_up [[buffer(3)]],
    const device int *moe_slots [[buffer(4)]],
    const device int *route_ids [[buffer(5)]],
    device float *inter_out [[buffer(6)]],
    constant Ds41OffFp4P &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n0 = tgid.x * 8u + uint(sg) * 2u;
    uint gslot = tgid.y;
    if (gslot >= p.M * p.topk || n0 >= p.N) return;
    uint m_tok = gslot / p.topk;
    int e_id = route_ids[gslot];
    if (e_id < 0 || uint(e_id) >= p.experts) {
        if (lane == 0u) {
            inter_out[ulong(gslot) * p.N + n0] = NAN;
            if (n0 + 1u < p.N) inter_out[ulong(gslot) * p.N + n0 + 1u] = NAN;
        }
        return;
    }
    uint expert = uint(e_id);
    uint sid = uint(max(moe_slots[gslot], 0));
    ulong sb = ulong(sid) * p.slot_stride;
    const bool has_r1 = (n0 + 1u < p.N);
    const bool is_nv = (p.is_nvfp4 != 0u);
    const uint n32 = p.K >> 5u;
    const uint s_cols = is_nv ? (p.K >> 4u) : n32;
    const uint r1 = has_r1 ? (n0 + 1u) : n0;
    const device uint *w_gate = (const device uint *)(pool + sb + p.off_w0);
    const device uint *w_up   = (const device uint *)(pool + sb + p.off_w1);
    const device uint8_t *s_gate = pool + sb + p.off_s0;
    const device uint8_t *s_up   = pool + sb + p.off_s1;
    const device uint4 *wg0 = (const device uint4 *)(w_gate + ulong(n0) * (p.K >> 3u));
    const device uint4 *wg1 = (const device uint4 *)(w_gate + ulong(r1) * (p.K >> 3u));
    const device uint4 *wu0 = (const device uint4 *)(w_up + ulong(n0) * (p.K >> 3u));
    const device uint4 *wu1 = (const device uint4 *)(w_up + ulong(r1) * (p.K >> 3u));
    const device uint8_t *sg0 = s_gate + ulong(n0) * s_cols, *sg1 = s_gate + ulong(r1) * s_cols;
    const device uint8_t *su0 = s_up + ulong(n0) * s_cols,   *su1 = s_up + ulong(r1) * s_cols;
    const device float4 *x4 = (const device float4 *)(x + ulong(m_tok) * p.K);

    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    for (uint blk32 = uint(lane); blk32 < n32; blk32 += 32u) {
        const device float4 *xp = x4 + blk32 * 8u;
        float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float4 x4v = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
        uint s_i0 = is_nv ? (blk32 * 2u) : blk32;
        uint s_i1 = is_nv ? (blk32 * 2u + 1u) : blk32;
        ag0 += ds41_fp4_dot32_reg(wg0[blk32], sg0[s_i0], sg0[s_i1], is_nv, x0, x1, x2, x3, x4v, x5, x6, x7);
        au0 += ds41_fp4_dot32_reg(wu0[blk32], su0[s_i0], su0[s_i1], is_nv, x0, x1, x2, x3, x4v, x5, x6, x7);
        if (has_r1) {
            ag1 += ds41_fp4_dot32_reg(wg1[blk32], sg1[s_i0], sg1[s_i1], is_nv, x0, x1, x2, x3, x4v, x5, x6, x7);
            au1 += ds41_fp4_dot32_reg(wu1[blk32], su1[s_i0], su1[s_i1], is_nv, x0, x1, x2, x3, x4v, x5, x6, x7);
        }
    }
    float gsc = is_nv ? gs_gate[expert] : 1.0f;
    float usc = is_nv ? gs_up[expert] : 1.0f;
    float dg0 = simd_sum(ag0) * gsc, du0 = simd_sum(au0) * usc;
    float dg1 = simd_sum(ag1) * gsc, du1 = simd_sum(au1) * usc;
    if (lane == 0u) {
        inter_out[ulong(gslot) * p.N + n0] = ds41_clamped_swiglu(dg0, du0, p.swiglu_limit);
        if (has_r1) inter_out[ulong(gslot) * p.N + n0 + 1u] = ds41_clamped_swiglu(dg1, du1, p.swiglu_limit);
    }
}

kernel void be_ds41_offload_fp4_down_combine(
    const device float *inter [[buffer(0)]],
    const device uint8_t *pool [[buffer(1)]],
    const device float *gs_down [[buffer(2)]],
    const device int *moe_slots [[buffer(3)]],
    const device int *route_ids [[buffer(4)]],
    const device float *route_weights [[buffer(5)]],
    device float *out [[buffer(6)]],
    constant Ds41OffFp4P &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n0 = tgid.x * 8u + uint(sg) * 2u;
    uint m_tok = tgid.y;
    if (m_tok >= p.M || n0 >= p.N) return;
    const bool has_r1 = (n0 + 1u < p.N);
    const bool is_nv = (p.is_nvfp4 != 0u);
    const uint n32 = p.K >> 5u;
    const uint s_cols = is_nv ? (p.K >> 4u) : n32;
    const uint r1 = has_r1 ? (n0 + 1u) : n0;

    float total0 = 0.0f, total1 = 0.0f;
    for (uint s = 0u; s < p.topk; ++s) {
        uint gslot = m_tok * p.topk + s;
        int e_id = route_ids[gslot];
        if (e_id < 0 || uint(e_id) >= p.experts) { total0 = NAN; total1 = NAN; continue; }
        uint expert = uint(e_id);
        uint sid = uint(max(moe_slots[gslot], 0));
        ulong sb = ulong(sid) * p.slot_stride;
        float rw = route_weights[gslot];
        const device float4 *x4 = (const device float4 *)(inter + ulong(gslot) * p.K);
        const device uint *w_down = (const device uint *)(pool + sb + p.off_w0);
        const device uint8_t *s_down = pool + sb + p.off_s0;
        const device uint4 *wd0 = (const device uint4 *)(w_down + ulong(n0) * (p.K >> 3u));
        const device uint4 *wd1 = (const device uint4 *)(w_down + ulong(r1) * (p.K >> 3u));
        const device uint8_t *sd0 = s_down + ulong(n0) * s_cols, *sd1 = s_down + ulong(r1) * s_cols;

        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint blk32 = uint(lane); blk32 < n32; blk32 += 32u) {
            const device float4 *xp = x4 + blk32 * 8u;
            float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            float4 x4v = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            uint s_i0 = is_nv ? (blk32 * 2u) : blk32;
            uint s_i1 = is_nv ? (blk32 * 2u + 1u) : blk32;
            acc0 += ds41_fp4_dot32_reg(wd0[blk32], sd0[s_i0], sd0[s_i1], is_nv, x0, x1, x2, x3, x4v, x5, x6, x7);
            if (has_r1) acc1 += ds41_fp4_dot32_reg(wd1[blk32], sd1[s_i0], sd1[s_i1], is_nv, x0, x1, x2, x3, x4v, x5, x6, x7);
        }
        float dsc = is_nv ? gs_down[expert] : 1.0f;
        float d0 = simd_sum(acc0) * dsc;
        float d1 = simd_sum(acc1) * dsc;
        if (lane == 0u) {
            total0 = fma(rw, d0, total0);
            total1 = fma(rw, d1, total1);
        }
    }
    if (lane == 0u) {
        device float *om = out + ulong(m_tok) * p.N;
        om[n0] = total0;
        if (has_r1) om[n0 + 1u] = total1;
    }
}

struct Ds41OffQ10P {
    ulong slot_stride; ulong off_w0; ulong off_w1;
    uint top_k; uint N; uint K; uint bsz_row;
    float swiglu_limit; uint pad0;
};

kernel void be_ds41_offload_q1_0_gu(
    const device uint8_t *pool [[buffer(0)]],
    const device int *moe_slots [[buffer(1)]],
    const device float *x [[buffer(2)]],
    device float *act [[buffer(3)]],
    constant Ds41OffQ10P &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + uint(sg);
    uint gslot = tgid.y;
    if (row >= p.N) return;
    uint m_tok = gslot / p.top_k;
    uint sid = uint(max(moe_slots[gslot], 0));
    ulong sb = ulong(sid) * p.slot_stride;
    const device uint8_t *gb = pool + sb + p.off_w0 + ulong(row) * p.bsz_row;
    const device uint8_t *ub = pool + sb + p.off_w1 + ulong(row) * p.bsz_row;
    const device float4 *x4 = reinterpret_cast<const device float4 *>(x + ulong(m_tok) * p.K);
    uint bpr = p.K >> 7u;
    uint boff = 2u + (uint(lane) >> 1u);
    uint nsh  = (uint(lane) & 1u) * 4u;
    float ag = 0.0f, au = 0.0f;
    for (uint b = 0u; b < bpr; ++b) {
        float4 xv = x4[b * 32u + uint(lane)];
        const device uint8_t *gp = gb + ulong(b) * 18ul;
        const device uint8_t *up = ub + ulong(b) * 18ul;
        float dg = float(as_type<half>(ushort(uint(gp[0]) | (uint(gp[1]) << 8u))));
        float du = float(as_type<half>(ushort(uint(up[0]) | (uint(up[1]) << 8u))));
        uint ng = (uint(gp[boff]) >> nsh) & 15u;
        uint nu = (uint(up[boff]) >> nsh) & 15u;
        float4 sg4 = float4((ng & 1u) ? 1.0f : -1.0f, (ng & 2u) ? 1.0f : -1.0f,
                            (ng & 4u) ? 1.0f : -1.0f, (ng & 8u) ? 1.0f : -1.0f);
        float4 su4 = float4((nu & 1u) ? 1.0f : -1.0f, (nu & 2u) ? 1.0f : -1.0f,
                            (nu & 4u) ? 1.0f : -1.0f, (nu & 8u) ? 1.0f : -1.0f);
        ag = fma(dg, dot(sg4, xv), ag);
        au = fma(du, dot(su4, xv), au);
    }
    ag = simd_sum(ag);
    au = simd_sum(au);
    if (lane == 0u) act[ulong(gslot) * p.N + row] = ds41_clamped_swiglu(ag, au, p.swiglu_limit);
}

kernel void be_ds41_offload_q1_0_dn(
    const device uint8_t *pool [[buffer(0)]],
    const device int *moe_slots [[buffer(1)]],
    const device float *top_w [[buffer(2)]],
    const device float *act [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant Ds41OffQ10P &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + uint(sg);
    uint m_tok = tgid.y;
    if (row >= p.N) return;
    uint bpr = p.K >> 7u;
    uint boff = 2u + (uint(lane) >> 1u);
    uint nsh  = (uint(lane) & 1u) * 4u;
    float acc = 0.0f;
    for (uint s = 0u; s < p.top_k; ++s) {
        uint gslot = m_tok * p.top_k + s;
        uint sid = uint(max(moe_slots[gslot], 0));
        float rw = top_w[gslot];
        const device uint8_t *db = pool + ulong(sid) * p.slot_stride + p.off_w0 + ulong(row) * p.bsz_row;
        const device float4 *a4 = reinterpret_cast<const device float4 *>(act + ulong(gslot) * p.K);
        float ad = 0.0f;
        for (uint b = 0u; b < bpr; ++b) {
            float4 av = a4[b * 32u + uint(lane)];
            const device uint8_t *dp = db + ulong(b) * 18ul;
            float dd = float(as_type<half>(ushort(uint(dp[0]) | (uint(dp[1]) << 8u))));
            uint nd = (uint(dp[boff]) >> nsh) & 15u;
            float4 sd4 = float4((nd & 1u) ? 1.0f : -1.0f, (nd & 2u) ? 1.0f : -1.0f,
                                (nd & 4u) ? 1.0f : -1.0f, (nd & 8u) ? 1.0f : -1.0f);
            ad = fma(dd, dot(sd4, av), ad);
        }
        acc = fma(rw, simd_sum(ad), acc);
    }
    if (lane == 0u) out[ulong(m_tok) * p.N + row] = acc;
}
)MSL";

/* ============================================================================
 * PART 2: Metal 4.0 NAX Extreme Roofline Shader Suite (Apple10 M5, GOLD!)
 *   - ALL kernels <= 8,192 B TG SRAM (GOLD 4 TGs/core), 0 B alloca, 0 BC, MaxT=1024
 *   - ZERO DRAM weight materialization; direct register/TG decode into NAX tiles
 * ============================================================================ */

static const char *kMetalDS41NaxMSL = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp;
using namespace mpp::tensor_ops;

/* M5 NAX 16x16 Fragment Coordinate Mapping (zero get_multidimensional_index -> 0 B alloca!) */
inline short2 ds41_nax_frag_coord(uint lane) {
    short qid = short(lane >> 2u);
    short fm  = (qid & 4) | short((lane >> 1u) & 3u);
    short fn  = ((qid & 2) | short(lane & 1u)) * 4;
    return short2(fn, fm);
}

inline float ds41_nax_sigmoid(float x) {
    float y = 1.0f / (1.0f + metal::precise::exp(fabs(x)));
    return (x < 0.0f) ? y : (1.0f - y);
}

inline float ds41_nax_sqrtsoftplus(float x) {
    float ax = fabs(x);
    float sp = max(x, 0.0f) + metal::precise::log(1.0f + metal::precise::exp(-ax));
    return metal::precise::sqrt(max(sp, 0.0f));
}

inline float ds41_nax_clamped_swiglu(float g, float u, float limit) {
    if (limit > 0.0f) {
        g = min(g, limit);
        u = clamp(u, -limit, limit);
    }
    return (g * ds41_nax_sigmoid(g)) * u;
}

inline float ds41_nax_round_bf16_rne(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7F800000u) == 0x7F800000u) return x;
    uint lsb = (u >> 16u) & 1u;
    u += 0x7FFFu + lsb;
    return as_type<float>(u & 0xFFFF0000u);
}

inline float ds41_nax_idx_eval(float raw_dot, float wv, bool wok, bool hok) {
    if (!hok) return 0.0f;
    float d = float(bfloat(raw_dot));
    return (isfinite(d) && wok) ? float(bfloat(max(d, 0.0f) * wv)) : NAN;
}

inline half4 ds41_nax_e2m1x4_to_half4(uint u16) {
    ushort b0 = ushort(u16 & 0xFFu);
    ushort b1 = ushort((u16 >> 8u) & 0xFFu);
    ushort h0 = ((b0 & 0x0008u) << 12u) | ((b0 & 0x0007u) << 9u);
    ushort h1 = ((b0 & 0x0080u) << 8u)  | ((b0 & 0x0070u) << 5u);
    ushort h2 = ((b1 & 0x0008u) << 12u) | ((b1 & 0x0007u) << 9u);
    ushort h3 = ((b1 & 0x0080u) << 8u)  | ((b1 & 0x0070u) << 5u);
    return as_type<half4>(ushort4(h0, h1, h2, h3)) * half4(16384.0h);
}

inline float ds41_nax_fp8_e4m3(uint8_t b) {
    uint v = uint(b) & 0x7Fu;
    if (v == 0x7Fu) return 0.0f;
    ushort h = ushort(((uint(b) & 0x80u) << 8u) | (v << 7u));
    return float(as_type<half>(h) * half(256.0h));
}

inline float ds41_nax_ue8m0(uint8_t s) {
    if (s == 255u) return 0.0f;
    return as_type<float>((s == 0u) ? 0x00400000u : (uint(s) << 23u));
}

inline float ds41_nax_ue8m0_x256(uint8_t s) {
    if (s == 255u) return 0.0f;
    if (s == 0u) return as_type<float>(0x04000000u);
    if (s >= 247u) return as_type<float>(uint(s) << 23u) * 256.0f;
    return as_type<float>((uint(s) + 8u) << 23u);
}

inline half2 ds41_nax_mx8_lo_raw(uint w) {
    uint v = w & 0x007f007fu;
    uint nan_m = (v + 0x00010001u) & 0x00800080u;
    uint keep = ~(nan_m - (nan_m >> 7u));
    v &= keep;
    uint sgn = (w & 0x00800080u) & ~nan_m;
    return as_type<half2>((v << 7u) | (sgn << 8u));
}

inline half2 ds41_nax_mx8_hi_raw(uint w) {
    uint v = w & 0x7f007f00u;
    uint nan_m = (v + 0x01000100u) & 0x80008000u;
    uint keep = ~(nan_m - (nan_m >> 7u));
    v &= keep;
    uint sgn = (w & 0x80008000u) & ~nan_m;
    return as_type<half2>((v >> 1u) | sgn);
}

inline uint2 ds41_nax_ld_u2(const device uint *rp, uint idx, uint words) {
    const device uint *ptr = rp + idx;
    if ((ulong(ptr) & 7ul) == 0ul && idx + 1u < words) {
        return *(const device uint2 *)ptr;
    }
    return uint2((idx < words) ? ptr[0] : 0u, (idx + 1u < words) ? ptr[1] : 0u);
}

/* Constant odd-cubic INT8 LUTs for JANGH (jh2/jh3/jh4) -> 0 B alloca, 0 float math in K-loop! */
constant char kDs41Jh2I8[4]  = { -127, -38, 38, 127 };
constant char kDs41Jh3I8[8]  = { -127, -80, -44, -14, 14, 44, 80, 127 };
constant char kDs41Jh4I8[16] = { -127, -101, -79, -60, -44, -30, -17, -6, 6, 17, 30, 44, 60, 79, 101, 127 };

template <uint CODEC>
inline float ds41_nax_jang_inv_q() {
    if constexpr (CODEC == 12u) return 1.5105f / 127.0f;
    else if constexpr (CODEC == 13u) return 2.146725f / 127.0f;
    else if constexpr (CODEC == 14u) return 2.6896875f / 127.0f;
    else return 1.0f / 55.0f;
}

/* JANGT trellis pair decode directly to INT8 (Q_JT = 55.0 -> max |w*55| = 125.65 <= 127, ZERO clamp!) */
template <uint SH>
inline char2 ds41_nax_jt_pair_i8(uint u, uint mult, half2 inv_std_q, half2 neg_mu_isd_q) {
    uint state = (SH == 0u) ? (u & 4095u) : metal::extract_bits(u, SH, 12u);
    half2 raw_h = as_type<half2>(((state * mult) & 0x8fff8fffu) | 0x30003000u);
    half2 q = rint(fma(raw_h, inv_std_q, neg_mu_isd_q));
    return char2(char(q.x), char(q.y));
}

template <uint CODEC>
inline void ds41_nax_decode_16cols_i8(
    const device uint *rp, uint st32, uint win, uint words, uint mult,
    half2 inv_std_q, half2 neg_mu_isd_q,
    threadgroup int8_t *out_p)
{
    threadgroup char2 *out_c2 = reinterpret_cast<threadgroup char2 *>(out_p);
    if constexpr (CODEC == 2u) {
        uint2 ww = ds41_nax_ld_u2(rp, st32, words);
        uint u0 = (win == 0u) ? ww.x : ((ww.x >> 16u) | (ww.y << 16u));
        out_c2[0] = ds41_nax_jt_pair_i8<0u>(u0, mult, inv_std_q, neg_mu_isd_q);
        out_c2[1] = ds41_nax_jt_pair_i8<2u>(u0, mult, inv_std_q, neg_mu_isd_q);
        out_c2[2] = ds41_nax_jt_pair_i8<4u>(u0, mult, inv_std_q, neg_mu_isd_q);
        out_c2[3] = ds41_nax_jt_pair_i8<6u>(u0, mult, inv_std_q, neg_mu_isd_q);
        out_c2[4] = ds41_nax_jt_pair_i8<8u>(u0, mult, inv_std_q, neg_mu_isd_q);
        out_c2[5] = ds41_nax_jt_pair_i8<10u>(u0, mult, inv_std_q, neg_mu_isd_q);
        out_c2[6] = ds41_nax_jt_pair_i8<12u>(u0, mult, inv_std_q, neg_mu_isd_q);
        out_c2[7] = ds41_nax_jt_pair_i8<14u>(u0, mult, inv_std_q, neg_mu_isd_q);
    } else if constexpr (CODEC == 3u) {
        uint bit0 = 48u * st32 + 24u * win;
        uint word0 = bit0 >> 5u, rem = bit0 & 31u;
        uint2 ww = ds41_nax_ld_u2(rp, word0, words);
        uint u0 = (rem == 0u) ? ww.x : ((ww.x >> rem) | (ww.y << (32u - rem)));
        out_c2[0] = ds41_nax_jt_pair_i8<0u>(u0, mult, inv_std_q, neg_mu_isd_q);
        out_c2[1] = ds41_nax_jt_pair_i8<2u>(u0, mult, inv_std_q, neg_mu_isd_q);
        out_c2[2] = ds41_nax_jt_pair_i8<6u>(u0, mult, inv_std_q, neg_mu_isd_q);
        out_c2[3] = ds41_nax_jt_pair_i8<8u>(u0, mult, inv_std_q, neg_mu_isd_q);
        out_c2[4] = ds41_nax_jt_pair_i8<12u>(u0, mult, inv_std_q, neg_mu_isd_q);
        out_c2[5] = ds41_nax_jt_pair_i8<14u>(u0, mult, inv_std_q, neg_mu_isd_q);
        out_c2[6] = ds41_nax_jt_pair_i8<18u>(u0, mult, inv_std_q, neg_mu_isd_q);
        out_c2[7] = ds41_nax_jt_pair_i8<20u>(u0, mult, inv_std_q, neg_mu_isd_q);
    } else if constexpr (CODEC == 4u) {
        uint word0 = (st32 << 1u) + win;
        uint2 ww = ds41_nax_ld_u2(rp, word0, words);
        uint u1 = (ww.x >> 24u) | (ww.y << 8u);
        out_c2[0] = ds41_nax_jt_pair_i8<0u>(ww.x, mult, inv_std_q, neg_mu_isd_q);
        out_c2[1] = ds41_nax_jt_pair_i8<4u>(ww.x, mult, inv_std_q, neg_mu_isd_q);
        out_c2[2] = ds41_nax_jt_pair_i8<8u>(ww.x, mult, inv_std_q, neg_mu_isd_q);
        out_c2[3] = ds41_nax_jt_pair_i8<12u>(ww.x, mult, inv_std_q, neg_mu_isd_q);
        out_c2[4] = ds41_nax_jt_pair_i8<16u>(ww.x, mult, inv_std_q, neg_mu_isd_q);
        out_c2[5] = ds41_nax_jt_pair_i8<20u>(ww.x, mult, inv_std_q, neg_mu_isd_q);
        out_c2[6] = ds41_nax_jt_pair_i8<0u>(u1, mult, inv_std_q, neg_mu_isd_q);
        out_c2[7] = ds41_nax_jt_pair_i8<4u>(u1, mult, inv_std_q, neg_mu_isd_q);
    } else if constexpr (CODEC == 5u) {
        uint bit0 = 80u * st32 + 40u * win;
        uint word0 = bit0 >> 5u, rem = bit0 & 31u;
        uint2 ww = ds41_nax_ld_u2(rp, word0, words);
        uint w2 = (rem > 16u && word0 + 2u < words) ? rp[word0 + 2u] : 0u;
        uint lsh = (32u - rem) & 31u;
        uint v0 = (rem == 0u) ? ww.x : ((ww.x >> rem) | (ww.y << lsh));
        uint v1 = (rem == 0u) ? ww.y : ((rem > 16u) ? ((ww.y >> rem) | (w2 << lsh)) : (ww.y >> rem));
        uint u1 = (v0 >> 24u) | (v1 << 8u);
        out_c2[0] = ds41_nax_jt_pair_i8<0u>(v0, mult, inv_std_q, neg_mu_isd_q);
        out_c2[1] = ds41_nax_jt_pair_i8<4u>(v0, mult, inv_std_q, neg_mu_isd_q);
        out_c2[2] = ds41_nax_jt_pair_i8<10u>(v0, mult, inv_std_q, neg_mu_isd_q);
        out_c2[3] = ds41_nax_jt_pair_i8<14u>(v0, mult, inv_std_q, neg_mu_isd_q);
        out_c2[4] = ds41_nax_jt_pair_i8<20u>(v0, mult, inv_std_q, neg_mu_isd_q);
        out_c2[5] = ds41_nax_jt_pair_i8<0u>(u1, mult, inv_std_q, neg_mu_isd_q);
        out_c2[6] = ds41_nax_jt_pair_i8<6u>(u1, mult, inv_std_q, neg_mu_isd_q);
        out_c2[7] = ds41_nax_jt_pair_i8<10u>(u1, mult, inv_std_q, neg_mu_isd_q);
    } else if constexpr (CODEC == 6u) {
        uint word0 = 3u * st32 + win;
        uint2 ww = ds41_nax_ld_u2(rp, word0, words);
        uint w2 = (win != 0u && word0 + 2u < words) ? rp[word0 + 2u] : 0u;
        uint v0 = (win == 0u) ? ww.x : ((ww.x >> 16u) | (ww.y << 16u));
        uint v1 = (win == 0u) ? ww.y : ((ww.y >> 16u) | (w2 << 16u));
        uint u1 = (v0 >> 24u) | (v1 << 8u);
        out_c2[0] = ds41_nax_jt_pair_i8<0u>(v0, mult, inv_std_q, neg_mu_isd_q);
        out_c2[1] = ds41_nax_jt_pair_i8<6u>(v0, mult, inv_std_q, neg_mu_isd_q);
        out_c2[2] = ds41_nax_jt_pair_i8<12u>(v0, mult, inv_std_q, neg_mu_isd_q);
        out_c2[3] = ds41_nax_jt_pair_i8<18u>(v0, mult, inv_std_q, neg_mu_isd_q);
        out_c2[4] = ds41_nax_jt_pair_i8<0u>(u1, mult, inv_std_q, neg_mu_isd_q);
        out_c2[5] = ds41_nax_jt_pair_i8<6u>(u1, mult, inv_std_q, neg_mu_isd_q);
        out_c2[6] = ds41_nax_jt_pair_i8<12u>(u1, mult, inv_std_q, neg_mu_isd_q);
        out_c2[7] = ds41_nax_jt_pair_i8<18u>(u1, mult, inv_std_q, neg_mu_isd_q);
    } else if constexpr (CODEC == 12u) {
        uint2 ww = ds41_nax_ld_u2(rp, st32 * 2u, words);
        uint w = (win == 0u) ? ww.x : ww.y;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            out_c2[k] = char2(kDs41Jh2I8[(w >> (4u * k)) & 3u], kDs41Jh2I8[(w >> (4u * k + 2u)) & 3u]);
        }
    } else if constexpr (CODEC == 13u) {
        uint2 w01 = ds41_nax_ld_u2(rp, st32 * 3u, words);
        uint w2 = (st32 * 3u + 2u < words) ? rp[st32 * 3u + 2u] : 0u;
        uint a = (win == 0u) ? w01.x : ((w01.y >> 16u) | (w2 << 16u));
        uint c = (win == 0u) ? w01.y : (w2 >> 16u);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            uint b6 = k * 6u;
            uint p6 = (b6 < 32u) ? ((a >> b6) | ((b6 > 26u) ? (c << (32u - b6)) : 0u)) : (c >> (b6 - 32u));
            out_c2[k] = char2(kDs41Jh3I8[p6 & 7u], kDs41Jh3I8[(p6 >> 3u) & 7u]);
        }
    } else {
        uint2 ww = ds41_nax_ld_u2(rp, st32 * 4u + win * 2u, words);
        uint w0 = ww.x, w1 = ww.y;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            out_c2[k]      = char2(kDs41Jh4I8[(w0 >> (8u * k)) & 15u], kDs41Jh4I8[(w0 >> (8u * k + 4u)) & 15u]);
            out_c2[4u + k] = char2(kDs41Jh4I8[(w1 >> (8u * k)) & 15u], kDs41Jh4I8[(w1 >> (8u * k + 4u)) & 15u]);
        }
    }
}

struct Ds41NaxI8x32 { uint4 lo; uint4 hi; };

template <uint SH>
inline uint ds41_nax_jt_pair_u16(uint u, uint mult, half2 inv_std_q, half2 neg_mu_isd_q) {
    uint state = (SH == 0u) ? (u & 4095u) : metal::extract_bits(u, SH, 12u);
    half2 raw_h = as_type<half2>(((state * mult) & 0x8fff8fffu) | 0x30003000u);
    half2 q = rint(fma(raw_h, inv_std_q, neg_mu_isd_q));
    return uint(as_type<ushort>(char2(char(q.x), char(q.y))));
}

inline uint ds41_nax_pack2_u16(uint p0, uint p1) { return p0 | (p1 << 16u); }

inline uint ds41_nax_pack4_i8(char c0, char c1, char c2, char c3) {
    return as_type<uint>(char4(c0, c1, c2, c3));
}

template <uint CODEC>
inline Ds41NaxI8x32 ds41_nax_decode_32cols_reg_alu(
    const device uint *rp, uint st32, uint words, uint mult,
    half2 isd, half2 nmu)
{
    Ds41NaxI8x32 out;
    if constexpr (CODEC == 2u) {
        uint w0 = (st32 < words) ? rp[st32] : 0u;
        uint w1 = (st32 + 1u < words) ? rp[st32 + 1u] : 0u;
        uint u0 = w0, u1 = (w0 >> 16u) | (w1 << 16u);
        out.lo.x = ds41_nax_pack2_u16(ds41_nax_jt_pair_u16<0u>(u0, mult, isd, nmu),  ds41_nax_jt_pair_u16<2u>(u0, mult, isd, nmu));
        out.lo.y = ds41_nax_pack2_u16(ds41_nax_jt_pair_u16<4u>(u0, mult, isd, nmu),  ds41_nax_jt_pair_u16<6u>(u0, mult, isd, nmu));
        out.lo.z = ds41_nax_pack2_u16(ds41_nax_jt_pair_u16<8u>(u0, mult, isd, nmu),  ds41_nax_jt_pair_u16<10u>(u0, mult, isd, nmu));
        out.lo.w = ds41_nax_pack2_u16(ds41_nax_jt_pair_u16<12u>(u0, mult, isd, nmu), ds41_nax_jt_pair_u16<14u>(u0, mult, isd, nmu));
        out.hi.x = ds41_nax_pack2_u16(ds41_nax_jt_pair_u16<0u>(u1, mult, isd, nmu),  ds41_nax_jt_pair_u16<2u>(u1, mult, isd, nmu));
        out.hi.y = ds41_nax_pack2_u16(ds41_nax_jt_pair_u16<4u>(u1, mult, isd, nmu),  ds41_nax_jt_pair_u16<6u>(u1, mult, isd, nmu));
        out.hi.z = ds41_nax_pack2_u16(ds41_nax_jt_pair_u16<8u>(u1, mult, isd, nmu),  ds41_nax_jt_pair_u16<10u>(u1, mult, isd, nmu));
        out.hi.w = ds41_nax_pack2_u16(ds41_nax_jt_pair_u16<12u>(u1, mult, isd, nmu), ds41_nax_jt_pair_u16<14u>(u1, mult, isd, nmu));
    } else if constexpr (CODEC == 3u) {
        uint word0 = (st32 * 3u) >> 1u;
        uint w0 = (word0 < words) ? rp[word0] : 0u;
        uint w1 = (word0 + 1u < words) ? rp[word0 + 1u] : 0u;
        uint w2 = (word0 + 2u < words) ? rp[word0 + 2u] : 0u;
        uint u0 = ((st32 & 1u) == 0u) ? w0 : ((w0 >> 16u) | (w1 << 16u));
        uint u1 = ((st32 & 1u) == 0u) ? ((w0 >> 24u) | (w1 << 8u)) : ((w1 >> 8u) | (w2 << 24u));
        out.lo.x = ds41_nax_pack2_u16(ds41_nax_jt_pair_u16<0u>(u0, mult, isd, nmu),  ds41_nax_jt_pair_u16<2u>(u0, mult, isd, nmu));
        out.lo.y = ds41_nax_pack2_u16(ds41_nax_jt_pair_u16<6u>(u0, mult, isd, nmu),  ds41_nax_jt_pair_u16<8u>(u0, mult, isd, nmu));
        out.lo.z = ds41_nax_pack2_u16(ds41_nax_jt_pair_u16<12u>(u0, mult, isd, nmu), ds41_nax_jt_pair_u16<14u>(u0, mult, isd, nmu));
        out.lo.w = ds41_nax_pack2_u16(ds41_nax_jt_pair_u16<18u>(u0, mult, isd, nmu), ds41_nax_jt_pair_u16<20u>(u0, mult, isd, nmu));
        out.hi.x = ds41_nax_pack2_u16(ds41_nax_jt_pair_u16<0u>(u1, mult, isd, nmu),  ds41_nax_jt_pair_u16<2u>(u1, mult, isd, nmu));
        out.hi.y = ds41_nax_pack2_u16(ds41_nax_jt_pair_u16<6u>(u1, mult, isd, nmu),  ds41_nax_jt_pair_u16<8u>(u1, mult, isd, nmu));
        out.hi.z = ds41_nax_pack2_u16(ds41_nax_jt_pair_u16<12u>(u1, mult, isd, nmu), ds41_nax_jt_pair_u16<14u>(u1, mult, isd, nmu));
        out.hi.w = ds41_nax_pack2_u16(ds41_nax_jt_pair_u16<18u>(u1, mult, isd, nmu), ds41_nax_jt_pair_u16<20u>(u1, mult, isd, nmu));
    } else if constexpr (CODEC == 4u) {
        uint word0 = st32 << 1u;
        uint w0 = (word0 < words) ? rp[word0] : 0u;
        uint w1 = (word0 + 1u < words) ? rp[word0 + 1u] : 0u;
        uint w2 = (word0 + 2u < words) ? rp[word0 + 2u] : 0u;
        uint u01 = (w0 >> 24u) | (w1 << 8u);
        uint u11 = (w1 >> 24u) | (w2 << 8u);
        out.lo.x = ds41_nax_pack2_u16(ds41_nax_jt_pair_u16<0u>(w0, mult, isd, nmu),  ds41_nax_jt_pair_u16<4u>(w0, mult, isd, nmu));
        out.lo.y = ds41_nax_pack2_u16(ds41_nax_jt_pair_u16<8u>(w0, mult, isd, nmu),  ds41_nax_jt_pair_u16<12u>(w0, mult, isd, nmu));
        out.lo.z = ds41_nax_pack2_u16(ds41_nax_jt_pair_u16<16u>(w0, mult, isd, nmu), ds41_nax_jt_pair_u16<20u>(w0, mult, isd, nmu));
        out.lo.w = ds41_nax_pack2_u16(ds41_nax_jt_pair_u16<0u>(u01, mult, isd, nmu), ds41_nax_jt_pair_u16<4u>(u01, mult, isd, nmu));
        out.hi.x = ds41_nax_pack2_u16(ds41_nax_jt_pair_u16<0u>(w1, mult, isd, nmu),  ds41_nax_jt_pair_u16<4u>(w1, mult, isd, nmu));
        out.hi.y = ds41_nax_pack2_u16(ds41_nax_jt_pair_u16<8u>(w1, mult, isd, nmu),  ds41_nax_jt_pair_u16<12u>(w1, mult, isd, nmu));
        out.hi.z = ds41_nax_pack2_u16(ds41_nax_jt_pair_u16<16u>(w1, mult, isd, nmu), ds41_nax_jt_pair_u16<20u>(w1, mult, isd, nmu));
        out.hi.w = ds41_nax_pack2_u16(ds41_nax_jt_pair_u16<0u>(u11, mult, isd, nmu), ds41_nax_jt_pair_u16<4u>(u11, mult, isd, nmu));
    } else if constexpr (CODEC == 5u) {
        uint word0 = (st32 * 5u) >> 1u;
        bool odd = (st32 & 1u) != 0u;
        uint w0 = (word0 < words) ? rp[word0] : 0u;
        uint w1 = (word0 + 1u < words) ? rp[word0 + 1u] : 0u;
        uint w2 = (word0 + 2u < words) ? rp[word0 + 2u] : 0u;
        uint w3 = (odd && word0 + 3u < words) ? rp[word0 + 3u] : 0u;
        uint v0_0 = odd ? ((w0 >> 16u) | (w1 << 16u)) : w0;
        uint u1_0 = odd ? (w1 >> 8u) : ((w0 >> 24u) | (w1 << 8u));
        uint v0_1 = odd ? ((w1 >> 24u) | (w2 << 8u)) : ((w1 >> 8u) | (w2 << 24u));
        uint u1_1 = odd ? ((w2 >> 16u) | (w3 << 16u)) : w2;
        out.lo.x = ds41_nax_pack2_u16(ds41_nax_jt_pair_u16<0u>(v0_0, mult, isd, nmu),  ds41_nax_jt_pair_u16<4u>(v0_0, mult, isd, nmu));
        out.lo.y = ds41_nax_pack2_u16(ds41_nax_jt_pair_u16<10u>(v0_0, mult, isd, nmu), ds41_nax_jt_pair_u16<14u>(v0_0, mult, isd, nmu));
        out.lo.z = ds41_nax_pack2_u16(ds41_nax_jt_pair_u16<20u>(v0_0, mult, isd, nmu), ds41_nax_jt_pair_u16<0u>(u1_0, mult, isd, nmu));
        out.lo.w = ds41_nax_pack2_u16(ds41_nax_jt_pair_u16<6u>(u1_0, mult, isd, nmu),  ds41_nax_jt_pair_u16<10u>(u1_0, mult, isd, nmu));
        out.hi.x = ds41_nax_pack2_u16(ds41_nax_jt_pair_u16<0u>(v0_1, mult, isd, nmu),  ds41_nax_jt_pair_u16<4u>(v0_1, mult, isd, nmu));
        out.hi.y = ds41_nax_pack2_u16(ds41_nax_jt_pair_u16<10u>(v0_1, mult, isd, nmu), ds41_nax_jt_pair_u16<14u>(v0_1, mult, isd, nmu));
        out.hi.z = ds41_nax_pack2_u16(ds41_nax_jt_pair_u16<20u>(v0_1, mult, isd, nmu), ds41_nax_jt_pair_u16<0u>(u1_1, mult, isd, nmu));
        out.hi.w = ds41_nax_pack2_u16(ds41_nax_jt_pair_u16<6u>(u1_1, mult, isd, nmu),  ds41_nax_jt_pair_u16<10u>(u1_1, mult, isd, nmu));
    } else if constexpr (CODEC == 6u) {
        uint word0 = 3u * st32;
        uint w0 = (word0 < words) ? rp[word0] : 0u;
        uint w1 = (word0 + 1u < words) ? rp[word0 + 1u] : 0u;
        uint w2 = (word0 + 2u < words) ? rp[word0 + 2u] : 0u;
        uint w3 = (word0 + 3u < words) ? rp[word0 + 3u] : 0u;
        uint u01 = (w0 >> 24u) | (w1 << 8u);
        uint v10 = (w1 >> 16u) | (w2 << 16u);
        uint v11 = (w2 >> 16u) | (w3 << 16u);
        uint u11 = (v10 >> 24u) | (v11 << 8u);
        out.lo.x = ds41_nax_pack2_u16(ds41_nax_jt_pair_u16<0u>(w0, mult, isd, nmu),   ds41_nax_jt_pair_u16<6u>(w0, mult, isd, nmu));
        out.lo.y = ds41_nax_pack2_u16(ds41_nax_jt_pair_u16<12u>(w0, mult, isd, nmu),  ds41_nax_jt_pair_u16<18u>(w0, mult, isd, nmu));
        out.lo.z = ds41_nax_pack2_u16(ds41_nax_jt_pair_u16<0u>(u01, mult, isd, nmu),  ds41_nax_jt_pair_u16<6u>(u01, mult, isd, nmu));
        out.lo.w = ds41_nax_pack2_u16(ds41_nax_jt_pair_u16<12u>(u01, mult, isd, nmu), ds41_nax_jt_pair_u16<18u>(u01, mult, isd, nmu));
        out.hi.x = ds41_nax_pack2_u16(ds41_nax_jt_pair_u16<0u>(v10, mult, isd, nmu),  ds41_nax_jt_pair_u16<6u>(v10, mult, isd, nmu));
        out.hi.y = ds41_nax_pack2_u16(ds41_nax_jt_pair_u16<12u>(v10, mult, isd, nmu), ds41_nax_jt_pair_u16<18u>(v10, mult, isd, nmu));
        out.hi.z = ds41_nax_pack2_u16(ds41_nax_jt_pair_u16<0u>(u11, mult, isd, nmu),  ds41_nax_jt_pair_u16<6u>(u11, mult, isd, nmu));
        out.hi.w = ds41_nax_pack2_u16(ds41_nax_jt_pair_u16<12u>(u11, mult, isd, nmu), ds41_nax_jt_pair_u16<18u>(u11, mult, isd, nmu));
    } else if constexpr (CODEC == 12u) {
        uint word0 = st32 * 2u;
        uint w0 = (word0 < words) ? rp[word0] : 0u;
        uint w1 = (word0 + 1u < words) ? rp[word0 + 1u] : 0u;
        auto pk4 = [&](uint w, uint s) -> uint {
            return ds41_nax_pack4_i8(kDs41Jh2I8[(w >> s) & 3u], kDs41Jh2I8[(w >> (s + 2u)) & 3u],
                                     kDs41Jh2I8[(w >> (s + 4u)) & 3u], kDs41Jh2I8[(w >> (s + 6u)) & 3u]);
        };
        out.lo = uint4(pk4(w0, 0u), pk4(w0, 8u), pk4(w0, 16u), pk4(w0, 24u));
        out.hi = uint4(pk4(w1, 0u), pk4(w1, 8u), pk4(w1, 16u), pk4(w1, 24u));
    } else if constexpr (CODEC == 13u) {
        uint word0 = st32 * 3u;
        uint w0 = (word0 < words) ? rp[word0] : 0u;
        uint w1 = (word0 + 1u < words) ? rp[word0 + 1u] : 0u;
        uint w2 = (word0 + 2u < words) ? rp[word0 + 2u] : 0u;
        auto dec13_16 = [&](uint a, uint c) -> uint4 {
            uint r[4];
            #pragma clang loop unroll(full)
            for (uint q = 0u; q < 4u; ++q) {
                uint b0 = (q * 2u) * 6u, b1 = (q * 2u + 1u) * 6u;
                uint p0 = (b0 < 32u) ? ((a >> b0) | ((b0 > 26u) ? (c << (32u - b0)) : 0u)) : (c >> (b0 - 32u));
                uint p1 = (b1 < 32u) ? ((a >> b1) | ((b1 > 26u) ? (c << (32u - b1)) : 0u)) : (c >> (b1 - 32u));
                r[q] = ds41_nax_pack4_i8(kDs41Jh3I8[p0 & 7u], kDs41Jh3I8[(p0 >> 3u) & 7u],
                                         kDs41Jh3I8[p1 & 7u], kDs41Jh3I8[(p1 >> 3u) & 7u]);
            }
            return uint4(r[0], r[1], r[2], r[3]);
        };
        out.lo = dec13_16(w0, w1);
        out.hi = dec13_16((w1 >> 16u) | (w2 << 16u), w2 >> 16u);
    } else {
        uint word0 = st32 * 4u;
        uint w0 = (word0 < words) ? rp[word0] : 0u;
        uint w1 = (word0 + 1u < words) ? rp[word0 + 1u] : 0u;
        uint w2 = (word0 + 2u < words) ? rp[word0 + 2u] : 0u;
        uint w3 = (word0 + 3u < words) ? rp[word0 + 3u] : 0u;
        auto pk4 = [&](uint w, uint s) -> uint {
            return ds41_nax_pack4_i8(kDs41Jh4I8[(w >> s) & 15u], kDs41Jh4I8[(w >> (s + 4u)) & 15u],
                                     kDs41Jh4I8[(w >> (s + 8u)) & 15u], kDs41Jh4I8[(w >> (s + 12u)) & 15u]);
        };
        out.lo = uint4(pk4(w0, 0u), pk4(w0, 16u), pk4(w1, 0u), pk4(w1, 16u));
        out.hi = uint4(pk4(w2, 0u), pk4(w2, 16u), pk4(w3, 0u), pk4(w3, 16u));
    }
    return out;
}

template <uint CODEC>
inline Ds41NaxI8x32 ds41_nax_decode_32cols_reg_lut(
    const device uint *rp, uint st32, uint words, uint mult,
    half2 isd, half2 nmu, constant ushort *lut)
{
    if constexpr (CODEC >= 12u) {
        return ds41_nax_decode_32cols_reg_alu<CODEC>(rp, st32, words, mult, isd, nmu);
    }
    Ds41NaxI8x32 out;
    if constexpr (CODEC == 2u) {
        uint w0 = (st32 < words) ? rp[st32] : 0u;
        uint w1 = (st32 + 1u < words) ? rp[st32 + 1u] : 0u;
        uint u0 = w0, u1 = (w0 >> 16u) | (w1 << 16u);
        out.lo.x = uint(lut[u0 & 4095u])                       | (uint(lut[metal::extract_bits(u0, 2u, 12u)])  << 16u);
        out.lo.y = uint(lut[metal::extract_bits(u0, 4u, 12u)]) | (uint(lut[metal::extract_bits(u0, 6u, 12u)])  << 16u);
        out.lo.z = uint(lut[metal::extract_bits(u0, 8u, 12u)]) | (uint(lut[metal::extract_bits(u0, 10u, 12u)]) << 16u);
        out.lo.w = uint(lut[metal::extract_bits(u0, 12u, 12u)])| (uint(lut[metal::extract_bits(u0, 14u, 12u)]) << 16u);
        out.hi.x = uint(lut[u1 & 4095u])                       | (uint(lut[metal::extract_bits(u1, 2u, 12u)])  << 16u);
        out.hi.y = uint(lut[metal::extract_bits(u1, 4u, 12u)]) | (uint(lut[metal::extract_bits(u1, 6u, 12u)])  << 16u);
        out.hi.z = uint(lut[metal::extract_bits(u1, 8u, 12u)]) | (uint(lut[metal::extract_bits(u1, 10u, 12u)]) << 16u);
        out.hi.w = uint(lut[metal::extract_bits(u1, 12u, 12u)])| (uint(lut[metal::extract_bits(u1, 14u, 12u)]) << 16u);
    } else if constexpr (CODEC == 3u) {
        uint word0 = (st32 * 3u) >> 1u;
        uint w0 = (word0 < words) ? rp[word0] : 0u;
        uint w1 = (word0 + 1u < words) ? rp[word0 + 1u] : 0u;
        uint w2 = (word0 + 2u < words) ? rp[word0 + 2u] : 0u;
        uint u0 = ((st32 & 1u) == 0u) ? w0 : ((w0 >> 16u) | (w1 << 16u));
        uint u1 = ((st32 & 1u) == 0u) ? ((w0 >> 24u) | (w1 << 8u)) : ((w1 >> 8u) | (w2 << 24u));
        out.lo.x = uint(lut[u0 & 4095u])                       | (uint(lut[metal::extract_bits(u0, 2u, 12u)])  << 16u);
        out.lo.y = uint(lut[metal::extract_bits(u0, 6u, 12u)]) | (uint(lut[metal::extract_bits(u0, 8u, 12u)])  << 16u);
        out.lo.z = uint(lut[metal::extract_bits(u0, 12u, 12u)])| (uint(lut[metal::extract_bits(u0, 14u, 12u)]) << 16u);
        out.lo.w = uint(lut[metal::extract_bits(u0, 18u, 12u)])| (uint(lut[metal::extract_bits(u0, 20u, 12u)]) << 16u);
        out.hi.x = uint(lut[u1 & 4095u])                       | (uint(lut[metal::extract_bits(u1, 2u, 12u)])  << 16u);
        out.hi.y = uint(lut[metal::extract_bits(u1, 6u, 12u)]) | (uint(lut[metal::extract_bits(u1, 8u, 12u)])  << 16u);
        out.hi.z = uint(lut[metal::extract_bits(u1, 12u, 12u)])| (uint(lut[metal::extract_bits(u1, 14u, 12u)]) << 16u);
        out.hi.w = uint(lut[metal::extract_bits(u1, 18u, 12u)])| (uint(lut[metal::extract_bits(u1, 20u, 12u)]) << 16u);
    } else if constexpr (CODEC == 4u) {
        uint word0 = st32 << 1u;
        uint w0 = (word0 < words) ? rp[word0] : 0u;
        uint w1 = (word0 + 1u < words) ? rp[word0 + 1u] : 0u;
        uint w2 = (word0 + 2u < words) ? rp[word0 + 2u] : 0u;
        uint u01 = (w0 >> 24u) | (w1 << 8u);
        uint u11 = (w1 >> 24u) | (w2 << 8u);
        out.lo.x = uint(lut[w0 & 4095u])                       | (uint(lut[metal::extract_bits(w0, 4u, 12u)])  << 16u);
        out.lo.y = uint(lut[metal::extract_bits(w0, 8u, 12u)]) | (uint(lut[metal::extract_bits(w0, 12u, 12u)]) << 16u);
        out.lo.z = uint(lut[metal::extract_bits(w0, 16u, 12u)])| (uint(lut[metal::extract_bits(w0, 20u, 12u)]) << 16u);
        out.lo.w = uint(lut[u01 & 4095u])                      | (uint(lut[metal::extract_bits(u01, 4u, 12u)]) << 16u);
        out.hi.x = uint(lut[w1 & 4095u])                       | (uint(lut[metal::extract_bits(w1, 4u, 12u)])  << 16u);
        out.hi.y = uint(lut[metal::extract_bits(w1, 8u, 12u)]) | (uint(lut[metal::extract_bits(w1, 12u, 12u)]) << 16u);
        out.hi.z = uint(lut[metal::extract_bits(w1, 16u, 12u)])| (uint(lut[metal::extract_bits(w1, 20u, 12u)]) << 16u);
        out.hi.w = uint(lut[u11 & 4095u])                      | (uint(lut[metal::extract_bits(u11, 4u, 12u)]) << 16u);
    } else if constexpr (CODEC == 5u) {
        uint word0 = (st32 * 5u) >> 1u;
        bool odd = (st32 & 1u) != 0u;
        uint w0 = (word0 < words) ? rp[word0] : 0u;
        uint w1 = (word0 + 1u < words) ? rp[word0 + 1u] : 0u;
        uint w2 = (word0 + 2u < words) ? rp[word0 + 2u] : 0u;
        uint w3 = (odd && word0 + 3u < words) ? rp[word0 + 3u] : 0u;
        uint v0_0 = odd ? ((w0 >> 16u) | (w1 << 16u)) : w0;
        uint u1_0 = odd ? (w1 >> 8u) : ((w0 >> 24u) | (w1 << 8u));
        uint v0_1 = odd ? ((w1 >> 24u) | (w2 << 8u)) : ((w1 >> 8u) | (w2 << 24u));
        uint u1_1 = odd ? ((w2 >> 16u) | (w3 << 16u)) : w2;
        out.lo.x = uint(lut[v0_0 & 4095u])                       | (uint(lut[metal::extract_bits(v0_0, 4u, 12u)])  << 16u);
        out.lo.y = uint(lut[metal::extract_bits(v0_0, 10u, 12u)])| (uint(lut[metal::extract_bits(v0_0, 14u, 12u)]) << 16u);
        out.lo.z = uint(lut[metal::extract_bits(v0_0, 20u, 12u)])| (uint(lut[u1_0 & 4095u])                        << 16u);
        out.lo.w = uint(lut[metal::extract_bits(u1_0, 6u, 12u)]) | (uint(lut[metal::extract_bits(u1_0, 10u, 12u)]) << 16u);
        out.hi.x = uint(lut[v0_1 & 4095u])                       | (uint(lut[metal::extract_bits(v0_1, 4u, 12u)])  << 16u);
        out.hi.y = uint(lut[metal::extract_bits(v0_1, 10u, 12u)])| (uint(lut[metal::extract_bits(v0_1, 14u, 12u)]) << 16u);
        out.hi.z = uint(lut[metal::extract_bits(v0_1, 20u, 12u)])| (uint(lut[u1_1 & 4095u])                        << 16u);
        out.hi.w = uint(lut[metal::extract_bits(u1_1, 6u, 12u)]) | (uint(lut[metal::extract_bits(u1_1, 10u, 12u)]) << 16u);
    } else {
        uint word0 = 3u * st32;
        uint w0 = (word0 < words) ? rp[word0] : 0u;
        uint w1 = (word0 + 1u < words) ? rp[word0 + 1u] : 0u;
        uint w2 = (word0 + 2u < words) ? rp[word0 + 2u] : 0u;
        uint w3 = (word0 + 3u < words) ? rp[word0 + 3u] : 0u;
        uint u01 = (w0 >> 24u) | (w1 << 8u);
        uint v10 = (w1 >> 16u) | (w2 << 16u);
        uint v11 = (w2 >> 16u) | (w3 << 16u);
        uint u11 = (v10 >> 24u) | (v11 << 8u);
        out.lo.x = uint(lut[w0 & 4095u])                       | (uint(lut[metal::extract_bits(w0, 6u, 12u)])   << 16u);
        out.lo.y = uint(lut[metal::extract_bits(w0, 12u, 12u)])| (uint(lut[metal::extract_bits(w0, 18u, 12u)])  << 16u);
        out.lo.z = uint(lut[u01 & 4095u])                      | (uint(lut[metal::extract_bits(u01, 6u, 12u)])  << 16u);
        out.lo.w = uint(lut[metal::extract_bits(u01, 12u, 12u)])|(uint(lut[metal::extract_bits(u01, 18u, 12u)]) << 16u);
        out.hi.x = uint(lut[v10 & 4095u])                      | (uint(lut[metal::extract_bits(v10, 6u, 12u)])  << 16u);
        out.hi.y = uint(lut[metal::extract_bits(v10, 12u, 12u)])|(uint(lut[metal::extract_bits(v10, 18u, 12u)]) << 16u);
        out.hi.z = uint(lut[u11 & 4095u])                      | (uint(lut[metal::extract_bits(u11, 6u, 12u)])  << 16u);
        out.hi.w = uint(lut[metal::extract_bits(u11, 12u, 12u)])|(uint(lut[metal::extract_bits(u11, 18u, 12u)]) << 16u);
    }
    return out;
}

template <uint CODEC>
inline void ds41_nax_decode_32cols_i8(
    const device uint *rp, uint st32, uint words, uint mult,
    half2 inv_std_q, half2 neg_mu_isd_q,
    threadgroup int8_t *out_p)
{
    if constexpr (CODEC == 2u) {
        threadgroup char2 *out_c2 = reinterpret_cast<threadgroup char2 *>(out_p);
        uint2 ww = ds41_nax_ld_u2(rp, st32, words);
        uint u0 = ww.x;
        uint u1 = (ww.x >> 16u) | (ww.y << 16u);
        out_c2[0]  = ds41_nax_jt_pair_i8<0u>(u0, mult, inv_std_q, neg_mu_isd_q);
        out_c2[1]  = ds41_nax_jt_pair_i8<2u>(u0, mult, inv_std_q, neg_mu_isd_q);
        out_c2[2]  = ds41_nax_jt_pair_i8<4u>(u0, mult, inv_std_q, neg_mu_isd_q);
        out_c2[3]  = ds41_nax_jt_pair_i8<6u>(u0, mult, inv_std_q, neg_mu_isd_q);
        out_c2[4]  = ds41_nax_jt_pair_i8<8u>(u0, mult, inv_std_q, neg_mu_isd_q);
        out_c2[5]  = ds41_nax_jt_pair_i8<10u>(u0, mult, inv_std_q, neg_mu_isd_q);
        out_c2[6]  = ds41_nax_jt_pair_i8<12u>(u0, mult, inv_std_q, neg_mu_isd_q);
        out_c2[7]  = ds41_nax_jt_pair_i8<14u>(u0, mult, inv_std_q, neg_mu_isd_q);
        out_c2[8]  = ds41_nax_jt_pair_i8<0u>(u1, mult, inv_std_q, neg_mu_isd_q);
        out_c2[9]  = ds41_nax_jt_pair_i8<2u>(u1, mult, inv_std_q, neg_mu_isd_q);
        out_c2[10] = ds41_nax_jt_pair_i8<4u>(u1, mult, inv_std_q, neg_mu_isd_q);
        out_c2[11] = ds41_nax_jt_pair_i8<6u>(u1, mult, inv_std_q, neg_mu_isd_q);
        out_c2[12] = ds41_nax_jt_pair_i8<8u>(u1, mult, inv_std_q, neg_mu_isd_q);
        out_c2[13] = ds41_nax_jt_pair_i8<10u>(u1, mult, inv_std_q, neg_mu_isd_q);
        out_c2[14] = ds41_nax_jt_pair_i8<12u>(u1, mult, inv_std_q, neg_mu_isd_q);
        out_c2[15] = ds41_nax_jt_pair_i8<14u>(u1, mult, inv_std_q, neg_mu_isd_q);
    } else if constexpr (CODEC == 12u) {
        threadgroup char2 *out_c2 = reinterpret_cast<threadgroup char2 *>(out_p);
        uint2 ww = ds41_nax_ld_u2(rp, st32 * 2u, words);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            out_c2[k]      = char2(kDs41Jh2I8[(ww.x >> (4u * k)) & 3u], kDs41Jh2I8[(ww.x >> (4u * k + 2u)) & 3u]);
            out_c2[8u + k] = char2(kDs41Jh2I8[(ww.y >> (4u * k)) & 3u], kDs41Jh2I8[(ww.y >> (4u * k + 2u)) & 3u]);
        }
    } else {
        ds41_nax_decode_16cols_i8<CODEC>(rp, st32, 0u, words, mult, inv_std_q, neg_mu_isd_q, out_p);
        ds41_nax_decode_16cols_i8<CODEC>(rp, st32, 1u, words, mult, inv_std_q, neg_mu_isd_q, out_p + 16);
    }
}

struct Ds41NaxTileInfo { int row; int expert; short tgp_bm; bool ok; };

template <int BM>
inline Ds41NaxTileInfo ds41_nax_schedule_tile(
    const device int *offsets, int experts, int routes, int tile, uint lane)
{
    int tiles_before = 0;
    for (int e = 0; e < experts; e += 32) {
        int g = e + int(lane);
        int start = routes, end = routes;
        if (g < experts) {
            start = offsets[g];
            end = (g + 1 < experts) ? offsets[g + 1] : routes;
        }
        int cnt = max(0, end - start);
        int n_tiles = (cnt + BM - 1) / BM;
        int tiles_through = tiles_before + simd_prefix_inclusive_sum(n_tiles);
        int owner = int(simd_sum(int(tiles_through <= tile)));
        if (owner < 32) {
            int expert = e + owner;
            if (expert >= experts) return Ds41NaxTileInfo{0, 0, 0, false};
            int g_start = offsets[expert];
            int g_end = (expert + 1 < experts) ? offsets[expert + 1] : routes;
            int g_before = simd_sum(int(lane) == owner ? (tiles_through - n_tiles) : 0);
            int row = g_start + (tile - g_before) * BM;
            short tgp_bm = short(min(BM, g_end - row));
            return Ds41NaxTileInfo{row, expert, tgp_bm, tgp_bm > 0};
        }
        tiles_before = simd_broadcast(tiles_through, ushort(31));
    }
    return Ds41NaxTileInfo{0, 0, 0, false};
}

/* ============================================================================
 * 1. M5 NAX NVFP4 & MXFP4 BM=64 Grouped MoE (4,352 B GOLD, 0 BC, 0 spills!)
 * ============================================================================ */

struct Ds41NaxFp4MoeP {
    uint M; uint N; uint K; uint experts;
    uint routes; uint topk; uint is_nvfp4; float swiglu_limit;
};

template <bool IS_NVFP4>
inline void ds41_nax_fp4_moe_bm64_core(
    const device bfloat *x,
    const device uint *w_packed,
    const device uint8_t *w_scales,
    const device float *w_global_scale,
    const device int *offsets,
    device float *out,
    constant Ds41NaxFp4MoeP &p,
    threadgroup bfloat (*Ws)[34],
    uint3 tgid,
    ushort sg,
    ushort lane)
{
    constexpr int BM = 64, BN = 64, BK = 32, W_PAD = 34;
    const uint y_col = tgid.x * uint(BN);
    if (y_col >= p.N) return;

    Ds41NaxTileInfo ti = ds41_nax_schedule_tile<BM>(offsets, int(p.experts), int(p.routes), int(tgid.y), uint(lane));
    if (!ti.ok) return;
    const int y_row = ti.row, expert = ti.expert;
    const short tgp_bm = ti.tgp_bm;

    const uint w_row_local = (uint(sg) >> 1u) * 32u + uint(lane);
    const uint w_half = uint(sg) & 1u;
    const uint w_words = p.K >> 3u;
    const uint s_cols = IS_NVFP4 ? (p.K >> 4u) : (p.K >> 5u);
    const uint w_gn = y_col + w_row_local;
    const device uint *w_rp = w_packed + (ulong(expert) * p.N + min(w_gn, p.N - 1u)) * w_words;
    const device uint8_t *s_rp = w_scales + (ulong(expert) * p.N + min(w_gn, p.N - 1u)) * s_cols;
    const float g_sc = IS_NVFP4 ? w_global_scale[expert] : 1.0f;

    const uint sm = uint(sg) * 16u;
    const bool sg_active = (int(sm) < int(tgp_bm));
    const uint sg_rows = sg_active ? uint(min(16, int(tgp_bm) - int(sm))) : 0u;
    const short2 sc = ds41_nax_frag_coord(uint(lane));
    const uint fm = uint(sc.y), fn = uint(sc.x);

    constexpr auto desc = matmul2d_descriptor(
        16, 64, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using a_ext = dextents<int, 2>;
    using a_ten = tensor<device bfloat, a_ext, tensor_inline>;
    using b_ext = extents<int, 32, 64>;
    using b_ten = tensor<threadgroup bfloat, b_ext, tensor_inline>;

    auto ct_c = op.template get_destination_cooperative_tensor<a_ten, b_ten, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < ct_c.get_capacity(); ++i) ct_c[i] = 0.0f;

    const uint steps = p.K >> 5u;
    for (uint st = 0u; st < steps; ++st) {
        threadgroup bfloat2 *wp_b2 = reinterpret_cast<threadgroup bfloat2 *>(&Ws[w_row_local][w_half * 16u]);
        if (w_gn < p.N) {
            uint2 q01 = *(const device uint2 *)(w_rp + st * 4u + w_half * 2u);
            uint q0 = q01.x, q1 = q01.y;
            float sc_f = IS_NVFP4 ? ds41_nax_fp8_e4m3(s_rp[st * 2u + w_half]) : ds41_nax_ue8m0(s_rp[st]);
            float4 s4(sc_f);
            float4 d0 = float4(ds41_nax_e2m1x4_to_half4(q0)) * s4;
            float4 d1 = float4(ds41_nax_e2m1x4_to_half4(q0 >> 16u)) * s4;
            float4 d2 = float4(ds41_nax_e2m1x4_to_half4(q1)) * s4;
            float4 d3 = float4(ds41_nax_e2m1x4_to_half4(q1 >> 16u)) * s4;
            wp_b2[0] = bfloat2(d0.xy); wp_b2[1] = bfloat2(d0.zw);
            wp_b2[2] = bfloat2(d1.xy); wp_b2[3] = bfloat2(d1.zw);
            wp_b2[4] = bfloat2(d2.xy); wp_b2[5] = bfloat2(d2.zw);
            wp_b2[6] = bfloat2(d3.xy); wp_b2[7] = bfloat2(d3.zw);
        } else {
            #pragma clang loop unroll(full)
            for (uint z = 0u; z < 8u; ++z) wp_b2[z] = as_type<bfloat2>(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_active) {
            uint gk = st * uint(BK);
            a_ten tA(const_cast<device bfloat *>(x + ulong(y_row + int(sm)) * ulong(p.K) + gk),
                     a_ext(32, int(sg_rows)), array<int, 2>{1, int(p.K)});
            b_ten tB(&Ws[0][0], b_ext(), array<int, 2>{1, W_PAD});
            op.run(tA, tB, ct_c);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!sg_active) return;
    const uint rm0 = uint(y_row) + sm + fm, rm1 = rm0 + 8u;
    const bool vr0 = (fm < sg_rows), vr1 = (fm + 8u < sg_rows);
    #pragma clang loop unroll(full)
    for (uint nt = 0u; nt < 4u; ++nt) {
        uint cn_base = y_col + nt * 16u + fn;
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            uint gn = cn_base + c;
            if (gn < p.N) {
                if (vr0) out[ulong(rm0) * ulong(p.N) + gn] = ct_c[nt * 8u + c] * g_sc;
                if (vr1) out[ulong(rm1) * ulong(p.N) + gn] = ct_c[nt * 8u + 4u + c] * g_sc;
            }
        }
    }
}

kernel void be_m5_ds41_nvfp4_moe_nax_bm64(
    const device bfloat *x [[buffer(0)]], const device uint *w_packed [[buffer(1)]],
    const device uint8_t *w_scales [[buffer(2)]], const device float *w_global_scale [[buffer(3)]],
    const device int *offsets [[buffer(4)]], device float *out [[buffer(5)]],
    constant Ds41NaxFp4MoeP &p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ alignas(16) threadgroup bfloat Ws[64][34]; ds41_nax_fp4_moe_bm64_core<true>(x, w_packed, w_scales, w_global_scale, offsets, out, p, Ws, tgid, sg, lane); }

kernel void be_m5_ds41_mxfp4_moe_nax_bm64(
    const device bfloat *x [[buffer(0)]], const device uint *w_packed [[buffer(1)]],
    const device uint8_t *w_scales [[buffer(2)]], const device float *w_global_scale [[buffer(3)]],
    const device int *offsets [[buffer(4)]], device float *out [[buffer(5)]],
    constant Ds41NaxFp4MoeP &p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ alignas(16) threadgroup bfloat Ws[64][34]; ds41_nax_fp4_moe_bm64_core<false>(x, w_packed, w_scales, w_global_scale, offsets, out, p, Ws, tgid, sg, lane); }

kernel void be_m5_ds41_fp4_moe_gu_nax_bm64(
    const device bfloat *x [[buffer(0)]],
    const device uint *wg_packed [[buffer(1)]], const device uint8_t *sg_scales [[buffer(2)]], const device float *gs_gate [[buffer(3)]],
    const device uint *wu_packed [[buffer(4)]], const device uint8_t *su_scales [[buffer(5)]], const device float *gs_up [[buffer(6)]],
    const device int *offsets [[buffer(7)]], device bfloat *out [[buffer(8)]], constant Ds41NaxFp4MoeP &p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    constexpr int BM = 64, BN = 64, BK = 32, W_PAD = 34;
    const uint y_col = tgid.x * uint(BN);
    if (y_col >= p.N) return;

    Ds41NaxTileInfo ti = ds41_nax_schedule_tile<BM>(offsets, int(p.experts), int(p.routes), int(tgid.y), uint(lane));
    if (!ti.ok) return;
    const int y_row = ti.row, expert = ti.expert;
    const short tgp_bm = ti.tgp_bm;

    alignas(16) threadgroup bfloat Ws[BN][W_PAD];
    const bool is_nv = (p.is_nvfp4 != 0u);
    const uint w_row_local = (uint(sg) >> 1u) * 32u + uint(lane);
    const uint w_half = uint(sg) & 1u;
    const uint w_words = p.K >> 3u;
    const uint s_cols = is_nv ? (p.K >> 4u) : (p.K >> 5u);
    const uint w_gn = y_col + w_row_local;
    const ulong row_idx = ulong(expert) * p.N + min(w_gn, p.N - 1u);
    const device uint *wg_rp = wg_packed + row_idx * w_words;
    const device uint *wu_rp = wu_packed + row_idx * w_words;
    const device uint8_t *sg_rp = sg_scales + row_idx * s_cols;
    const device uint8_t *su_rp = su_scales + row_idx * s_cols;
    const float g_sc = is_nv ? gs_gate[expert] : 1.0f;
    const float u_sc = is_nv ? gs_up[expert] : 1.0f;

    const uint sm = uint(sg) * 16u;
    const bool sg_active = (int(sm) < int(tgp_bm));
    const uint sg_rows = sg_active ? uint(min(16, int(tgp_bm) - int(sm))) : 0u;
    const short2 sc = ds41_nax_frag_coord(uint(lane));
    const uint fm = uint(sc.y), fn = uint(sc.x);

    constexpr auto desc = matmul2d_descriptor(
        16, 64, 32, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, metal::execution_simdgroup> op;
    using a_ext = dextents<int, 2>;
    using a_ten = tensor<device bfloat, a_ext, tensor_inline>;
    using b_ext = extents<int, 32, 64>;
    using b_ten = tensor<threadgroup bfloat, b_ext, tensor_inline>;

    auto ct_step = op.template get_destination_cooperative_tensor<a_ten, b_ten, float>();
    float4 g0(0.0f), g1(0.0f), g2(0.0f), g3(0.0f), g4(0.0f), g5(0.0f), g6(0.0f), g7(0.0f);
    float4 u0(0.0f), u1(0.0f), u2(0.0f), u3(0.0f), u4(0.0f), u5(0.0f), u6(0.0f), u7(0.0f);

    const uint steps = p.K >> 5u;
    for (uint st = 0u; st < steps; ++st) {
        uint gk = st * uint(BK);
        #pragma clang loop unroll_count(1)
        for (uint pass = 0u; pass < 2u; ++pass) {
            threadgroup bfloat2 *wp_b2 = reinterpret_cast<threadgroup bfloat2 *>(&Ws[w_row_local][w_half * 16u]);
            if (w_gn < p.N) {
                const device uint *wr = (pass == 0u) ? wg_rp : wu_rp;
                const device uint8_t *sr = (pass == 0u) ? sg_rp : su_rp;
                uint2 q01 = *(const device uint2 *)(wr + st * 4u + w_half * 2u);
                uint q0 = q01.x, q1 = q01.y;
                float sc_f = is_nv ? ds41_nax_fp8_e4m3(sr[st * 2u + w_half]) : ds41_nax_ue8m0(sr[st]);
                float4 s4(sc_f);
                float4 d0 = float4(ds41_nax_e2m1x4_to_half4(q0)) * s4;
                float4 d1 = float4(ds41_nax_e2m1x4_to_half4(q0 >> 16u)) * s4;
                float4 d2 = float4(ds41_nax_e2m1x4_to_half4(q1)) * s4;
                float4 d3 = float4(ds41_nax_e2m1x4_to_half4(q1 >> 16u)) * s4;
                wp_b2[0] = bfloat2(d0.xy); wp_b2[1] = bfloat2(d0.zw);
                wp_b2[2] = bfloat2(d1.xy); wp_b2[3] = bfloat2(d1.zw);
                wp_b2[4] = bfloat2(d2.xy); wp_b2[5] = bfloat2(d2.zw);
                wp_b2[6] = bfloat2(d3.xy); wp_b2[7] = bfloat2(d3.zw);
            } else {
                #pragma clang loop unroll(full)
                for (uint z = 0u; z < 8u; ++z) wp_b2[z] = as_type<bfloat2>(0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_active) {
                a_ten tA(const_cast<device bfloat *>(x + ulong(y_row + int(sm)) * ulong(p.K) + gk),
                         a_ext(32, int(sg_rows)), array<int, 2>{1, int(p.K)});
                b_ten tB(&Ws[0][0], b_ext(), array<int, 2>{1, W_PAD});
                op.run(tA, tB, ct_step);
                float4 c0(ct_step[0],  ct_step[1],  ct_step[2],  ct_step[3]);
                float4 c1(ct_step[4],  ct_step[5],  ct_step[6],  ct_step[7]);
                float4 c2(ct_step[8],  ct_step[9],  ct_step[10], ct_step[11]);
                float4 c3(ct_step[12], ct_step[13], ct_step[14], ct_step[15]);
                float4 c4(ct_step[16], ct_step[17], ct_step[18], ct_step[19]);
                float4 c5(ct_step[20], ct_step[21], ct_step[22], ct_step[23]);
                float4 c6(ct_step[24], ct_step[25], ct_step[26], ct_step[27]);
                float4 c7(ct_step[28], ct_step[29], ct_step[30], ct_step[31]);
                if (pass == 0u) { g0 += c0; g1 += c1; g2 += c2; g3 += c3; g4 += c4; g5 += c5; g6 += c6; g7 += c7; }
                else            { u0 += c0; u1 += c1; u2 += c2; u3 += c3; u4 += c4; u5 += c5; u6 += c6; u7 += c7; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (!sg_active) return;
    const uint rm0 = uint(y_row) + sm + fm, rm1 = rm0 + 8u;
    const bool vr0 = (fm < sg_rows), vr1 = (fm + 8u < sg_rows);
    #define DS_FP4_GU_STORE(NT, G0, G1, U0, U1) do { \
        uint cn_base = y_col + (NT) * 16u + fn; \
        if (vr0) { \
            if (cn_base + 0u < p.N) out[ulong(rm0) * p.N + cn_base + 0u] = bfloat(ds41_nax_clamped_swiglu((G0).x * g_sc, (U0).x * u_sc, p.swiglu_limit)); \
            if (cn_base + 1u < p.N) out[ulong(rm0) * p.N + cn_base + 1u] = bfloat(ds41_nax_clamped_swiglu((G0).y * g_sc, (U0).y * u_sc, p.swiglu_limit)); \
            if (cn_base + 2u < p.N) out[ulong(rm0) * p.N + cn_base + 2u] = bfloat(ds41_nax_clamped_swiglu((G0).z * g_sc, (U0).z * u_sc, p.swiglu_limit)); \
            if (cn_base + 3u < p.N) out[ulong(rm0) * p.N + cn_base + 3u] = bfloat(ds41_nax_clamped_swiglu((G0).w * g_sc, (U0).w * u_sc, p.swiglu_limit)); \
        } \
        if (vr1) { \
            if (cn_base + 0u < p.N) out[ulong(rm1) * p.N + cn_base + 0u] = bfloat(ds41_nax_clamped_swiglu((G1).x * g_sc, (U1).x * u_sc, p.swiglu_limit)); \
            if (cn_base + 1u < p.N) out[ulong(rm1) * p.N + cn_base + 1u] = bfloat(ds41_nax_clamped_swiglu((G1).y * g_sc, (U1).y * u_sc, p.swiglu_limit)); \
            if (cn_base + 2u < p.N) out[ulong(rm1) * p.N + cn_base + 2u] = bfloat(ds41_nax_clamped_swiglu((G1).z * g_sc, (U1).z * u_sc, p.swiglu_limit)); \
            if (cn_base + 3u < p.N) out[ulong(rm1) * p.N + cn_base + 3u] = bfloat(ds41_nax_clamped_swiglu((G1).w * g_sc, (U1).w * u_sc, p.swiglu_limit)); \
        } \
    } while (0)
    DS_FP4_GU_STORE(0u, g0, g1, u0, u1);
    DS_FP4_GU_STORE(1u, g2, g3, u2, u3);
    DS_FP4_GU_STORE(2u, g4, g5, u4, u5);
    DS_FP4_GU_STORE(3u, g6, g7, u6, u7);
    #undef DS_FP4_GU_STORE
}

/* ============================================================================
 * 2. M5 NAX DSA 32h x 128 Sparse Indexer
 *    (a) `be_ds41_dsa_index_nax`: Candidate-thinned & small-M (7,944 B GOLD)
 *    (b) `be_ds41_dsa_index_nax_bq4`: 4-Query-Token DB 1-Barrier (10,240 B SILVER,
 *        direct device Q, 0 epilogue SRAM, in-register xor(2,4,16) head sum!)
 * ============================================================================ */

struct Ds41NaxIndexP {
    uint rows; uint heads; uint dim; uint keys;
    float scale; uint use_cand; uint cand_blocks_per_row; uint block_size;
};

union alignas(16) Ds41IndexNaxUnion {
    struct {
        bfloat Qs[32 * 40]; /* 2,560 B */
        bfloat Ks[64 * 40]; /* 5,120 B -> 7,680 B */
    } qk;
    float prod[32 * 32];    /* 4,096 B */
};

kernel void be_ds41_dsa_index_nax(
    const device bfloat *q [[buffer(0)]],
    const device bfloat *k_dense [[buffer(1)]],
    const device bfloat *weights [[buffer(2)]],
    const device int *cand_blocks [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant Ds41NaxIndexP &p [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    const uint token = gid.y;
    const uint total_slots = (p.use_cand != 0u) ? (p.cand_blocks_per_row * p.block_size) : p.keys;
    const uint ck0 = gid.x * 64u;
    if (token >= p.rows || ck0 >= total_slots) return;

    threadgroup Ds41IndexNaxUnion sm;
    threadgroup int slot_key[64];
    threadgroup atomic_uint any_act;
    threadgroup atomic_uint row_bad;

    const uint tid = uint(sg) * 32u + uint(lane);
    if (tid == 0u) {
        atomic_store_explicit(&any_act, 0u, memory_order_relaxed);
        atomic_store_explicit(&row_bad, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        uint ck = ck0 + tid;
        int sk = -1;
        if (ck < total_slots) {
            if (p.use_cand != 0u) {
                uint cb = ck / p.block_size;
                uint off = ck - cb * p.block_size;
                int blk = cand_blocks[ulong(token) * p.cand_blocks_per_row + cb];
                if (blk == -2) { sk = -2; atomic_store_explicit(&row_bad, 1u, memory_order_relaxed); }
                else if (blk >= 0) {
                    ulong ki = ulong(uint(blk)) * p.block_size + off;
                    if (ki < p.keys) { sk = int(ki); atomic_store_explicit(&any_act, 1u, memory_order_relaxed); }
                }
            } else {
                sk = int(ck);
                atomic_store_explicit(&any_act, 1u, memory_order_relaxed);
            }
        }
        slot_key[tid] = sk;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (atomic_load_explicit(&row_bad, memory_order_relaxed) != 0u) {
        if (tid == 0u && p.keys > 0u) out[ulong(token) * p.keys] = NAN;
        return;
    }
    if (atomic_load_explicit(&any_act, memory_order_relaxed) == 0u) return;

    const uint sg_m = uint(sg) >> 1u;
    const uint sg_n = uint(sg) & 1u;
    const uint r32 = tid >> 2u;
    const uint c8 = (tid & 3u) * 8u;
    const int k_idx0 = slot_key[r32];
    const int k_idx1 = slot_key[r32 + 32u];
    const short2 sc = ds41_nax_frag_coord(uint(lane));
    const float bf_scale = ds41_nax_round_bf16_rne(p.scale);
    const device bfloat *q_row = q + ulong(token) * p.heads * p.dim;
    const device bfloat *w_row = weights + ulong(token) * p.heads;

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using q_ext = extents<int, 32, 16>;
    using k_ext = extents<int, 32, 32>;
    using q_ten = tensor<threadgroup bfloat, q_ext, tensor_inline>;
    using k_ten = tensor<threadgroup bfloat, k_ext, tensor_inline>;

    float sum_k = 0.0f;
    for (uint base = 0u; base < p.heads; base += 32u) {
        uint h_lim = min(32u, p.heads - base);
        auto ct = op.template get_destination_cooperative_tensor<q_ten, k_ten, float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < ct.get_capacity(); ++i) ct[i] = 0.0f;

        for (uint k = 0u; k < p.dim; k += 32u) {
            if (r32 < h_lim) {
                const device bfloat *qp = q_row + ulong(base + r32) * p.dim + k + c8;
                *(threadgroup uint4 *)(sm.qk.Qs + r32 * 40u + c8) = *(const device uint4 *)qp;
            } else {
                *(threadgroup uint4 *)(sm.qk.Qs + r32 * 40u + c8) = uint4(0u);
            }
            if (k_idx0 >= 0) {
                const device bfloat *kp = k_dense + ulong(k_idx0) * p.dim + k + c8;
                *(threadgroup uint4 *)(sm.qk.Ks + r32 * 40u + c8) = *(const device uint4 *)kp;
            } else {
                *(threadgroup uint4 *)(sm.qk.Ks + r32 * 40u + c8) = uint4(0u);
            }
            if (k_idx1 >= 0) {
                const device bfloat *kp = k_dense + ulong(k_idx1) * p.dim + k + c8;
                *(threadgroup uint4 *)(sm.qk.Ks + (r32 + 32u) * 40u + c8) = *(const device uint4 *)kp;
            } else {
                *(threadgroup uint4 *)(sm.qk.Ks + (r32 + 32u) * 40u + c8) = uint4(0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            q_ten tQ(sm.qk.Qs + sg_m * 16u * 40u, q_ext(), array<int, 2>{1, 40});
            k_ten tK(sm.qk.Ks + sg_n * 32u * 40u, k_ext(), array<int, 2>{1, 40});
            op.run(tQ, tK, ct);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const uint h0 = sg_m * 16u + uint(sc.y);
        const uint h1 = h0 + 8u;
        const bool h0_ok = (base + h0 < p.heads);
        const bool h1_ok = (base + h1 < p.heads);
        const float w0 = h0_ok ? float(bfloat(float(w_row[base + h0]) * bf_scale)) : 0.0f;
        const float w1 = h1_ok ? float(bfloat(float(w_row[base + h1]) * bf_scale)) : 0.0f;
        const bool w0_ok = isfinite(w0), w1_ok = isfinite(w1);

        for (uint kp = 0u; kp < 2u; ++kp) {
            if (sg_n == kp) {
                uint j0 = uint(sc.x), j1 = j0 + 16u;
                *(threadgroup float4 *)(sm.prod + h0 * 32u + j0) = float4(
                    ds41_nax_idx_eval(ct[0], w0, w0_ok, h0_ok), ds41_nax_idx_eval(ct[1], w0, w0_ok, h0_ok),
                    ds41_nax_idx_eval(ct[2], w0, w0_ok, h0_ok), ds41_nax_idx_eval(ct[3], w0, w0_ok, h0_ok));
                *(threadgroup float4 *)(sm.prod + h1 * 32u + j0) = float4(
                    ds41_nax_idx_eval(ct[4], w1, w1_ok, h1_ok), ds41_nax_idx_eval(ct[5], w1, w1_ok, h1_ok),
                    ds41_nax_idx_eval(ct[6], w1, w1_ok, h1_ok), ds41_nax_idx_eval(ct[7], w1, w1_ok, h1_ok));
                *(threadgroup float4 *)(sm.prod + h0 * 32u + j1) = float4(
                    ds41_nax_idx_eval(ct[8], w0, w0_ok, h0_ok), ds41_nax_idx_eval(ct[9], w0, w0_ok, h0_ok),
                    ds41_nax_idx_eval(ct[10], w0, w0_ok, h0_ok), ds41_nax_idx_eval(ct[11], w0, w0_ok, h0_ok));
                *(threadgroup float4 *)(sm.prod + h1 * 32u + j1) = float4(
                    ds41_nax_idx_eval(ct[12], w1, w1_ok, h1_ok), ds41_nax_idx_eval(ct[13], w1, w1_ok, h1_ok),
                    ds41_nax_idx_eval(ct[14], w1, w1_ok, h1_ok), ds41_nax_idx_eval(ct[15], w1, w1_ok, h1_ok));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_m == 0u && sg_n == kp) {
                for (uint h = 0u; h < h_lim; ++h) sum_k += sm.prod[h * 32u + uint(lane)];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (sg_m == 0u) {
        int key = slot_key[sg_n * 32u + uint(lane)];
        if (key >= 0) out[ulong(token) * p.keys + uint(key)] = float(bfloat(sum_k));
    }
}

/* BQ=4 Multi-Query DSA Indexer: 8 SGs (256t) = 4 queries x 2 key-halves (32 keys each),
 * Ks[2][64][40] = 10,240 B (SILVER), direct device Q, 1 barrier/K-step, 0 epilogue SRAM! */
kernel void be_ds41_dsa_index_nax_bq4(
    const device bfloat *q [[buffer(0)]],
    const device bfloat *k_dense [[buffer(1)]],
    const device bfloat *weights [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Ds41NaxIndexP &p [[buffer(4)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    const uint ck0 = gid.x * 64u;
    const uint tok0 = gid.y * 4u;
    if (ck0 >= p.keys || tok0 >= p.rows) return;

    alignas(16) threadgroup bfloat Ks[2][64][34]; /* 8,704 B (SILVER, 1-barrier DB, 0 BC!) */
    const uint tid = uint(sg) * 32u + uint(lane);
    const uint load_r = tid >> 2u;         /* 0..63 */
    const uint load_c8 = (tid & 3u) * 8u;  /* 0, 8, 16, 24 */
    const uint load_key = ck0 + load_r;
    const bool load_ok = (load_key < p.keys);

    const uint sg_q = uint(sg) >> 1u;      /* 0..3 query tokens */
    const uint sg_k = uint(sg) & 1u;       /* 0..1 key halves (32 keys each) */
    const uint token = tok0 + sg_q;
    const bool tok_ok = (token < p.rows);
    const device bfloat *q_row = tok_ok ? (q + ulong(token) * p.heads * p.dim) : q;

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using q_ext = extents<int, 32, 16>;
    using q_ten = tensor<device bfloat, q_ext, tensor_inline>;
    using k_ext = extents<int, 32, 32>;
    using k_ten = tensor<threadgroup bfloat, k_ext, tensor_inline>;

    auto ct0 = op.template get_destination_cooperative_tensor<q_ten, k_ten, float>();
    auto ct1 = op.template get_destination_cooperative_tensor<q_ten, k_ten, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < ct0.get_capacity(); ++i) { ct0[i] = 0.0f; ct1[i] = 0.0f; }

    /* Prologue: load k=0 into buf 0 */
    *(threadgroup uint4 *)(&Ks[0][load_r][load_c8]) = load_ok
        ? *(const device uint4 *)(k_dense + ulong(load_key) * p.dim + load_c8) : uint4(0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint steps = p.dim >> 5u;
    for (uint st = 0u; st < steps; ++st) {
        uint cur = st & 1u;
        uint nxt = cur ^ 1u;
        if (st + 1u < steps) {
            uint kn = (st + 1u) * 32u + load_c8;
            *(threadgroup uint4 *)(&Ks[nxt][load_r][load_c8]) = load_ok
                ? *(const device uint4 *)(k_dense + ulong(load_key) * p.dim + kn) : uint4(0u);
        }
        if (tok_ok) {
            uint kc = st * 32u;
            k_ten tK(&Ks[cur][sg_k * 32u][0], k_ext(), array<int, 2>{1, 34});
            #pragma clang loop unroll_count(1)
            for (uint hh = 0u; hh < 2u; ++hh) {
                q_ten tQ(const_cast<device bfloat *>(q_row + ulong(hh) * 16ul * p.dim + kc),
                         extents<int, 32, 16>(), array<int, 2>{1, int(p.dim)});
                if (hh == 0u) op.run(tQ, tK, ct0);
                else          op.run(tQ, tK, ct1);
            }
        }
        if (st + 1u < steps) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!tok_ok) return;
    const short2 sc = ds41_nax_frag_coord(uint(lane));
    const uint fm = uint(sc.y), fn = uint(sc.x);
    const float bf_scale = ds41_nax_round_bf16_rne(p.scale);
    const device bfloat *w_row = weights + ulong(token) * p.heads;

    const float w00 = float(bfloat(float(w_row[fm])       * bf_scale));
    const float w01 = float(bfloat(float(w_row[fm + 8u])  * bf_scale));
    const float w10 = float(bfloat(float(w_row[fm + 16u]) * bf_scale));
    const float w11 = float(bfloat(float(w_row[fm + 24u]) * bf_scale));
    const bool ok00 = isfinite(w00), ok01 = isfinite(w01), ok10 = isfinite(w10), ok11 = isfinite(w11);

    /* Disjoint fm bits {1,2,4} vs fn bits {0,3} -> 3-step xor(2,4,16) reduces all 32 heads in regs! */
    #pragma clang loop unroll(full)
    for (uint nt = 0u; nt < 2u; ++nt) {
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            float s = (ds41_nax_idx_eval(ct0[nt * 8u + c],      w00, ok00, true)
                     + ds41_nax_idx_eval(ct0[nt * 8u + 4u + c], w01, ok01, true))
                    + (ds41_nax_idx_eval(ct1[nt * 8u + c],      w10, ok10, true)
                     + ds41_nax_idx_eval(ct1[nt * 8u + 4u + c], w11, ok11, true));
            s += simd_shuffle_xor(s, ushort(2));
            s += simd_shuffle_xor(s, ushort(4));
            s += simd_shuffle_xor(s, ushort(16));
            if (fm == 0u) {
                uint key = ck0 + sg_k * 32u + nt * 16u + fn + c;
                if (key < p.keys) out[ulong(token) * p.keys + key] = float(bfloat(s));
            }
        }
    }
}

/* ============================================================================
 * 3. Single-Pass V4 BK=16 32H x 16K x 128D Sparse + SWA-128 Attention on M5 NAX
 *    Grid: [rows, ceil_div(heads, 32), 1], Group: [256, 1, 1] (2 head-halves x 4 d-groups)
 *    Direct device Q, ONE 16x16x128 QK + ONE 16x128x16 PV per block, ZERO KV reload,
 *    ZERO Q_sub copy, ZERO simdgroup_barriers, 4 TG barriers/block, 36 B alloca CLEAN!
 * ============================================================================ */

struct Ds41NaxAttendP {
    uint rows; uint heads; uint raw_rows; uint window;
    uint picks; uint pool_rows; uint rotary; uint write_f32;
    float scale; uint pool_is_bf16; uint pad0; uint pad1;
};

kernel void be_ds41_attend_nax(
    const device bfloat *q [[buffer(0)]],
    const device bfloat *raw [[buffer(1)]],
    const device uint *codes [[buffer(2)]],
    const device bfloat *sc [[buffer(3)]],
    const device bfloat *bi [[buffer(4)]],
    const device int *wi [[buffer(5)]],
    const device int *ci [[buffer(6)]],
    const device float *sink [[buffer(7)]],
    const device int *pos [[buffer(8)]],
    const device float *inv [[buffer(9)]],
    device float *out_f32 [[buffer(10)]],
    device bfloat *out_bf16 [[buffer(11)]],
    constant Ds41NaxAttendP &p [[buffer(12)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    const uint row = gid.x;
    const uint h_tile = gid.y * 32u;
    if (row >= p.rows || h_tile >= p.heads) return;

    const uint tid = uint(sg) * 32u + uint(lane);
    const uint h_half = uint(sg) >> 2u;  /* 0..1 (16 heads each -> 32 heads/TG) */
    const uint d_group = uint(sg) & 3u;  /* 0..3 (128 dims each) */
    const uint h_base = h_tile + h_half * 16u;
    const uint valid_h = (h_base < p.heads) ? min(16u, p.heads - h_base) : 0u;
    const uint col0 = d_group * 128u;

    alignas(16) threadgroup bfloat K_tg[4][16][136];   /* 17,408 B (stride 136 -> 0 BC, -14.6 ms vs 128!) */
    alignas(16) threadgroup float  s_xchg[2][4][16][16]; /* 8,192 B (4-way parallel softmax!) */
    alignas(16) threadgroup bfloat P_tg[2][16][16];    /*  1,024 B */
    threadgroup float factor_tg[2][16];                /*    128 B */
    threadgroup float den_tg[2][16];                   /*    128 B */
    threadgroup uint  head_bad_tg[2][16];              /*    128 B */
    threadgroup uint  slot_state[16];                  /*     64 B */
    threadgroup atomic_uint rescale_tg[2];             /*      8 B */
    threadgroup atomic_uint row_bad_tg;                /*      4 B -> 27,084 B (< 32 KiB, 0 BC!) */

    if (tid == 0u) atomic_store_explicit(&row_bad_tg, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2   = 0.6931471805599453f;
    const float scale2 = p.scale * LOG2E;
    const short2 fc = ds41_nax_frag_coord(uint(lane));
    const uint fm = uint(fc.y), fn = uint(fc.x);

    /* Single-shot 16x16x128 QK (direct device Q!) + 16x128x16 PV (full 128-dim tile in 1 MMA!) */
    constexpr auto d_qk = matmul2d_descriptor(
        16, 16, 128, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto d_pv = matmul2d_descriptor(
        16, 128, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d_qk, metal::execution_simdgroup> op_qk;
    matmul2d<d_pv, metal::execution_simdgroup> op_pv;
    using q_ext = extents<int, 128, 16>;
    using q_ten = tensor<device bfloat, q_ext, tensor_inline>;
    using k_ext = extents<int, 128, 16>;
    using k_ten = tensor<threadgroup bfloat, k_ext, tensor_inline>;
    using p_ext = extents<int, 16, 16>;
    using p_ten = tensor<threadgroup bfloat, p_ext, tensor_inline>;

    auto o_acc = op_pv.template get_destination_cooperative_tensor<p_ten, k_ten, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < o_acc.get_capacity(); ++i) o_acc[i] = 0.0f;

    const uint sm_head = d_group * 4u + (uint(lane) >> 3u);
    const uint sm_k0 = (uint(lane) & 7u) * 2u;
    const bool sm_head_valid = (h_base + sm_head) < p.heads;
    float max_score = -INFINITY, sum_score = 0.0f;
    uint head_poison = 0u, any_valid_seen = 0u;

    const device bfloat *q_row_base = q + (ulong(row) * p.heads + h_base) * 512ul;
    const device int *wrow = wi + ulong(row) * p.window;
    const device int *crow = ci + ulong(row) * p.picks;
    const uint n_win = (p.window + 15u) >> 4u;
    const uint n_pool = (p.picks + 15u) >> 4u;
    const uint n_blocks = n_win + n_pool;

    /* Cooperative 128-dim KV load: 64 threads per d_group -> each thread loads 32 contiguous BF16s (4 uint4)! */
    const uint lk_tid = h_half * 32u + uint(lane);
    const uint lk_row = lk_tid >> 2u;          /* 0..15 */
    const uint lk_c32 = (lk_tid & 3u) * 32u;   /* 0, 32, 64, 96 */

    for (uint kb = 0u; kb < n_blocks; ++kb) {
        const bool is_win = (kb < n_win);
        /* Uniform warp-wide all-(-1) empty-block skip: 0 barriers & 0 K_tg zero-fills on causal padding (poison-safe!) */
        int probe_ix = -1;
        if (lane < 16u) {
            if (is_win) {
                uint c = kb * 16u + uint(lane);
                if (c < p.window) probe_ix = wrow[c];
            } else {
                uint i = (kb - n_win) * 16u + uint(lane);
                if (i < p.picks) probe_ix = crow[i];
            }
        }
        if (!simd_any(probe_ix != -1)) continue;

        const device bfloat *kv_src = is_win ? raw : ((const device bfloat *)codes);
        const bool kv_is_bf = is_win || (p.pool_is_bf16 != 0u);

        /* Direct L1 index lookup + full 128-dim K_tg load BEFORE Barrier 1 (eliminates index-sync barrier!) */
        uint l_st = 0u, l_ix = 0u;
        if (is_win) {
            uint c = kb * 16u + lk_row;
            if (c < p.window) {
                int ix = wrow[c];
                if (ix == -1) l_st = 0u;
                else if (ix < 0 || uint(ix) >= p.raw_rows) l_st = 2u;
                else { l_st = 1u; l_ix = uint(ix); }
            }
        } else {
            uint i = (kb - n_win) * 16u + lk_row;
            if (i < p.picks) {
                int ix = crow[i];
                if (ix == -1) l_st = 0u;
                else if (ix < 0 || uint(ix) >= p.pool_rows) l_st = 2u;
                else { l_st = 1u; l_ix = uint(ix); }
            }
        }
        if (d_group == 0u && (lk_tid & 3u) == 0u) {
            slot_state[lk_row] = l_st;
            if (l_st == 2u) atomic_store_explicit(&row_bad_tg, 1u, memory_order_relaxed);
        }
        if (tid < 2u) atomic_store_explicit(&rescale_tg[tid], 0u, memory_order_relaxed);

        threadgroup uint4 *kdst = reinterpret_cast<threadgroup uint4 *>(&K_tg[d_group][lk_row][lk_c32]);
        if (l_st == 1u) {
            uint gcol = col0 + lk_c32;
            if (kv_is_bf) {
                const device uint4 *ksrc = reinterpret_cast<const device uint4 *>(kv_src + ulong(l_ix) * 512ul + gcol);
                kdst[0] = ksrc[0]; kdst[1] = ksrc[1]; kdst[2] = ksrc[2]; kdst[3] = ksrc[3];
            } else {
                uint g = l_ix * 8u + (gcol >> 6u);
                float sv = float(sc[g]), bv = float(bi[g]);
                uint4 cw = *(const device uint4 *)(codes + ulong(l_ix) * 64ul + (gcol >> 3u));
                threadgroup bfloat4 *db = reinterpret_cast<threadgroup bfloat4 *>(&K_tg[d_group][lk_row][lk_c32]);
                #define DS41_V4_DEC8(W, OFF) do { \
                    uint _w = (W); \
                    db[(OFF) + 0u] = bfloat4(bfloat(fma(sv, float(_w & 15u), bv)), bfloat(fma(sv, float((_w >> 4u) & 15u), bv)), \
                                             bfloat(fma(sv, float((_w >> 8u) & 15u), bv)), bfloat(fma(sv, float((_w >> 12u) & 15u), bv))); \
                    db[(OFF) + 1u] = bfloat4(bfloat(fma(sv, float((_w >> 16u) & 15u), bv)), bfloat(fma(sv, float((_w >> 20u) & 15u), bv)), \
                                             bfloat(fma(sv, float((_w >> 24u) & 15u), bv)), bfloat(fma(sv, float((_w >> 28u) & 15u), bv))); \
                } while (0)
                DS41_V4_DEC8(cw.x, 0u); DS41_V4_DEC8(cw.y, 2u);
                DS41_V4_DEC8(cw.z, 4u); DS41_V4_DEC8(cw.w, 6u);
                #undef DS41_V4_DEC8
            }
        } else {
            kdst[0] = uint4(0u); kdst[1] = uint4(0u); kdst[2] = uint4(0u); kdst[3] = uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup); /* Barrier 1: K_tg + slot_state ready */

        bool any_valid = false;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 16u; ++r) any_valid = any_valid || (slot_state[r] == 1u);
        if (any_valid) {
            any_valid_seen = 1u;

            /* Single-shot 16x16x128 Q@K^T directly from device Q x K_tg! */
            auto cc = op_qk.template get_destination_cooperative_tensor<q_ten, k_ten, float>();
            if (valid_h > 0u) {
                q_ten tQ(const_cast<device bfloat *>(q_row_base + col0), q_ext(), array<int, 2>{1, 512});
                k_ten tK(&K_tg[d_group][0][0], k_ext(), array<int, 2>{1, 136});
                op_qk.run(tQ, tK, cc);
                *(threadgroup float4 *)(&s_xchg[h_half][d_group][fm][fn])      = float4(cc[0], cc[1], cc[2], cc[3]);
                *(threadgroup float4 *)(&s_xchg[h_half][d_group][fm + 8u][fn]) = float4(cc[4], cc[5], cc[6], cc[7]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup); /* Barrier 2: all 4 d_group QK partials ready */

            /* 4-way parallel online softmax (each d_group handles 4 heads x 16 keys!) */
            if (sm_head_valid) {
                uint st0 = slot_state[sm_k0], st1 = slot_state[sm_k0 + 1u];
                float dot0 = (s_xchg[h_half][0][sm_head][sm_k0] + s_xchg[h_half][1][sm_head][sm_k0])
                           + (s_xchg[h_half][2][sm_head][sm_k0] + s_xchg[h_half][3][sm_head][sm_k0]);
                float dot1 = (s_xchg[h_half][0][sm_head][sm_k0 + 1u] + s_xchg[h_half][1][sm_head][sm_k0 + 1u])
                           + (s_xchg[h_half][2][sm_head][sm_k0 + 1u] + s_xchg[h_half][3][sm_head][sm_k0 + 1u]);
                float v0 = (st0 == 1u) ? (dot0 * scale2) : -INFINITY;
                float v1 = (st1 == 1u) ? (dot1 * scale2) : -INFINITY;
                if (st0 == 1u && !isfinite(v0)) { head_poison = 1u; v0 = -INFINITY; }
                if (st1 == 1u && !isfinite(v1)) { head_poison = 1u; v1 = -INFINITY; }

                float m = max(v0, v1);
                m = max(m, simd_shuffle_xor(m, ushort(1)));
                m = max(m, simd_shuffle_xor(m, ushort(2)));
                m = max(m, simd_shuffle_xor(m, ushort(4)));

                float new_max = max(max_score, m);
                float factor = 1.0f;
                bool need_rescale = false;
                if (sum_score == 0.0f || new_max == -INFINITY) factor = 0.0f;
                else if (new_max > max_score) { factor = metal::fast::exp2(max_score - new_max); need_rescale = true; }
                max_score = new_max;
                sum_score *= factor;

                float p0 = (v0 == -INFINITY) ? 0.0f : metal::fast::exp2(v0 - new_max);
                float p1 = (v1 == -INFINITY) ? 0.0f : metal::fast::exp2(v1 - new_max);
                P_tg[h_half][sm_head][sm_k0] = bfloat(p0);
                P_tg[h_half][sm_head][sm_k0 + 1u] = bfloat(p1);

                float rsum = p0 + p1;
                rsum += simd_shuffle_xor(rsum, ushort(1));
                rsum += simd_shuffle_xor(rsum, ushort(2));
                rsum += simd_shuffle_xor(rsum, ushort(4));
                sum_score += rsum;

                if ((lane & 7u) == 0u) factor_tg[h_half][sm_head] = factor;
                if (simd_any(need_rescale) && lane == 0u) atomic_store_explicit(&rescale_tg[h_half], 1u, memory_order_relaxed);
            } else {
                P_tg[h_half][sm_head][sm_k0] = as_type<bfloat>(ushort(0u));
                P_tg[h_half][sm_head][sm_k0 + 1u] = as_type<bfloat>(ushort(0u));
                if ((lane & 7u) == 0u) factor_tg[h_half][sm_head] = 1.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup); /* Barrier 3: P_tg + factor_tg ready */

            if (valid_h > 0u) {
                if (atomic_load_explicit(&rescale_tg[h_half], memory_order_relaxed) != 0u) {
                    float f0 = factor_tg[h_half][fm], f1 = factor_tg[h_half][fm + 8u];
                    #pragma clang loop unroll(full)
                    for (uint nt = 0u; nt < 8u; ++nt) {
                        #pragma clang loop unroll(full)
                        for (uint c = 0u; c < 4u; ++c) {
                            o_acc[nt * 8u + c]      *= f0;
                            o_acc[nt * 8u + 4u + c] *= f1;
                        }
                    }
                }
                /* Single-shot 16x128x16 P@V reusing K_tg directly (ZERO KV reload!) */
                p_ten tP(&P_tg[h_half][0][0], p_ext());
                k_ten tK(&K_tg[d_group][0][0], k_ext(), array<int, 2>{1, 136});
                op_pv.run(tP, tK, o_acc);
            }
        }
        if (kb + 1u < n_blocks) threadgroup_barrier(mem_flags::mem_threadgroup); /* Barrier 4: protect K_tg/slot_state */
    }

    /* Final sink fold + divide + inverse RoPE on trailing `rotary <= 64` dims */
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row_bad = atomic_load_explicit(&row_bad_tg, memory_order_relaxed);
    head_poison |= simd_shuffle_xor(head_poison, ushort(1));
    head_poison |= simd_shuffle_xor(head_poison, ushort(2));
    head_poison |= simd_shuffle_xor(head_poison, ushort(4));
    if ((lane & 7u) == 0u) {
        if (sm_head_valid) {
            float sk = sink[h_base + sm_head];
            bool force_bad = (row_bad != 0u) || (any_valid_seen != 0u && head_poison != 0u);
            bool bad_h = force_bad || isnan(sk) || (sk == INFINITY);
            float alpha_fin = 0.0f, den_fin = 1.0f;
            if (!bad_h) {
                if (max_score == -INFINITY && sum_score == 0.0f) {
                    if (sk == -INFINITY) bad_h = true;
                } else {
                    float m_e = (max_score == -INFINITY) ? -INFINITY : (max_score * LN2);
                    float mf = max(m_e, sk);
                    alpha_fin = (max_score == -INFINITY) ? 0.0f : metal::precise::exp(m_e - mf);
                    float sw = (sk == -INFINITY) ? 0.0f : metal::precise::exp(sk - mf);
                    den_fin = fma(sum_score, alpha_fin, sw);
                    if (!(den_fin > 0.0f) || !isfinite(den_fin)) bad_h = true;
                }
            }
            factor_tg[h_half][sm_head] = alpha_fin;
            den_tg[h_half][sm_head] = den_fin;
            head_bad_tg[h_half][sm_head] = bad_h ? 1u : 0u;
        } else {
            factor_tg[h_half][sm_head] = 0.0f;
            den_tg[h_half][sm_head] = 1.0f;
            head_bad_tg[h_half][sm_head] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid_h == 0u) return;
    const float s0 = (head_bad_tg[h_half][fm] != 0u) ? NAN : (factor_tg[h_half][fm] / den_tg[h_half][fm]);
    const float s1 = (head_bad_tg[h_half][fm + 8u] != 0u) ? NAN : (factor_tg[h_half][fm + 8u] / den_tg[h_half][fm + 8u]);
    const uint rope_start = 512u - p.rotary;
    const float pos_f = float(pos[row]);

    #pragma clang loop unroll(full)
    for (uint nt = 0u; nt < 8u; ++nt) {
        uint c_base = col0 + nt * 16u + fn;
        #pragma clang loop unroll(full)
        for (uint pair = 0u; pair < 2u; ++pair) {
            uint c0 = c_base + pair * 2u;
            float a0 = o_acc[nt * 8u + pair * 2u + 0u] * s0;
            float a1 = o_acc[nt * 8u + pair * 2u + 1u] * s0;
            float b0 = o_acc[nt * 8u + 4u + pair * 2u + 0u] * s1;
            float b1 = o_acc[nt * 8u + 4u + pair * 2u + 1u] * s1;
            if (fm < valid_h) {
                ulong off = (ulong(row) * p.heads + (h_base + fm)) * 512ul + c0;
                if (p.write_f32 != 0u) *(device float2 *)(out_f32 + off) = float2(a0, a1);
                if (p.rotary > 0u && c0 >= rope_start) {
                    float ang = pos_f * inv[(c0 - rope_start) >> 1u];
                    float cs = metal::precise::cos(ang), sn = -metal::precise::sin(ang);
                    *(device bfloat2 *)(out_bf16 + off) = bfloat2(float2(a0 * cs - a1 * sn, a0 * sn + a1 * cs));
                } else {
                    *(device bfloat2 *)(out_bf16 + off) = bfloat2(float2(a0, a1));
                }
            }
            if (fm + 8u < valid_h) {
                ulong off = (ulong(row) * p.heads + (h_base + fm + 8u)) * 512ul + c0;
                if (p.write_f32 != 0u) *(device float2 *)(out_f32 + off) = float2(b0, b1);
                if (p.rotary > 0u && c0 >= rope_start) {
                    float ang = pos_f * inv[(c0 - rope_start) >> 1u];
                    float cs = metal::precise::cos(ang), sn = -metal::precise::sin(ang);
                    *(device bfloat2 *)(out_bf16 + off) = bfloat2(float2(b0 * cs - b1 * sn, b0 * sn + b1 * cs));
                } else {
                    *(device bfloat2 *)(out_bf16 + off) = bfloat2(float2(b0, b1));
                }
            }
        }
    }
}

/* ============================================================================
 * 4. 1-Pass Double-Buffered 1-Barrier MXFP8 & Affine NAX Trunk Kernels
 *    ZERO b_nax_w DRAM round-trips!
 *    - Large MXFP8 (M >= 128 && N*K >= 4M): INT8xINT8->INT32 BK=64 (10,752 B SILVER)
 *    - Smaller MXFP8 (16 < M < 128 or N*K < 4M): BF16 NAX BK=32 (8,704 B SILVER)
 *    - Affine 2/4/6/8-bit: BF16 NAX BM=16 (DSpark readout!) & BM=64 (8,704 B SILVER)
 * ============================================================================ */

struct Ds41NaxMx8DenseP { uint M; uint N; uint K; uint pad0; };
struct Ds41NaxMx8OGrpP  { uint M; uint o_groups; uint o_lora; uint grp_in; };
struct Ds41NaxAffP      { uint M; uint N; uint K; uint bits; uint gsh; uint wpr; uint has_bias; uint pad0; };

/* Decode 16 FP8 E4M3FN weights (half MXFP8 block) into 1 aligned uint4 threadgroup store (256-thr BM=128!) */
inline void ds41_nax_dec_mx8_16_i8_u4(
    const device uint4 *w16_p, uint8_t blk_s, int max_exp, threadgroup int8_t *dst)
{
    threadgroup uint4 *du4 = reinterpret_cast<threadgroup uint4 *>(dst);
    if (blk_s == 255u || max_exp < 0) { *du4 = uint4(0u); return; }
    int ediff = max_exp - int(blk_s);
    if (ediff >= 20) { *du4 = uint4(0u); return; }
    float rel = as_type<float>(uint(127 - ediff) << 23u) * 72.57142857f;
    half2 rs = half2(half(rel));
    uint4 q = *w16_p;
    half2 l0 = ds41_nax_mx8_lo_raw(q.x), h0 = ds41_nax_mx8_hi_raw(q.x);
    half2 l1 = ds41_nax_mx8_lo_raw(q.y), h1 = ds41_nax_mx8_hi_raw(q.y);
    half2 l2 = ds41_nax_mx8_lo_raw(q.z), h2 = ds41_nax_mx8_hi_raw(q.z);
    half2 l3 = ds41_nax_mx8_lo_raw(q.w), h3 = ds41_nax_mx8_hi_raw(q.w);
    half2 a0 = rint(half2(l0.x, h0.x) * rs), a1 = rint(half2(l0.y, h0.y) * rs);
    half2 a2 = rint(half2(l1.x, h1.x) * rs), a3 = rint(half2(l1.y, h1.y) * rs);
    half2 a4 = rint(half2(l2.x, h2.x) * rs), a5 = rint(half2(l2.y, h2.y) * rs);
    half2 a6 = rint(half2(l3.x, h3.x) * rs), a7 = rint(half2(l3.y, h3.y) * rs);
    uint u0 = as_type<uint>(char4(char(a0.x), char(a0.y), char(a1.x), char(a1.y)));
    uint u1 = as_type<uint>(char4(char(a2.x), char(a2.y), char(a3.x), char(a3.y)));
    uint u2 = as_type<uint>(char4(char(a4.x), char(a4.y), char(a5.x), char(a5.y)));
    uint u3 = as_type<uint>(char4(char(a6.x), char(a6.y), char(a7.x), char(a7.y)));
    *du4 = uint4(u0, u1, u2, u3);
}

template <int BM>
inline void ds41_nax_mx8_i8_core(
    const device int8_t *x_i8, const device float *x_sc,
    const device uint8_t *w_fp8, const device uint8_t *w_sc,
    device float *out, device bfloat *out_bf16, uint out_mode,
    uint M, uint N, uint K,
    uint x_ld, ulong x_base_off, uint out_ld, ulong out_base_off,
    ulong w_row_base,
    threadgroup int8_t (*Wsh)[64][80],
    threadgroup float *w_row_sc_tg,
    threadgroup int *w_max_exp_tg,
    uint3 tgid, ushort sg, ushort lane)
{
    constexpr int BN = 64, BK = 64, W_STRIDE = 80;
    const uint y_col = tgid.x * uint(BN);
    const uint y_row = tgid.y * uint(BM);
    if (y_col >= N || y_row >= M) return;
    const uint tgp_bm = min(uint(BM), M - y_row);
    const uint tid = uint(sg) * 32u + uint(lane);
    const uint n_sblks = K >> 5u;

    /* Scale-only init scan (64 threads scan 64 rows in parallel -> 32x less DRAM than weight scan!) */
    if (tid < 64u) {
        uint gn = y_col + tid;
        int me = -1;
        if (gn < N) {
            const device uint8_t *sr = w_sc + (w_row_base + gn) * n_sblks;
            for (uint g = 0u; g < n_sblks; ++g) {
                uint8_t s = sr[g];
                if (s != 255u) me = max(me, int(s));
            }
        }
        w_max_exp_tg[tid] = me;
        float rsc = 0.0f;
        if (me >= 0) {
            float p2 = (me == 0) ? as_type<float>(0x00400000u) : as_type<float>(uint(me) << 23u);
            rsc = p2 * (448.0f / 127.0f);
        }
        w_row_sc_tg[tid] = rsc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* ALL-256-thread (BM=128) or 128-thread (BM=64) uint4 cooperative load of 64x64 INT8 tile */
    const uint w_row  = (BM == 128) ? (tid >> 2u) : ((tid >> 1u) & 63u);
    const uint w_q    = (BM == 128) ? (tid & 3u)  : ((tid & 1u) * 2u);
    const uint w_gn   = y_col + w_row;
    const bool w_ok   = (w_gn < N);
    const int w_me    = w_max_exp_tg[w_row];
    const device uint4 *w16 = w_ok ? reinterpret_cast<const device uint4 *>(w_fp8 + (w_row_base + w_gn) * K) : nullptr;
    const device uint8_t *sr = w_ok ? (w_sc + (w_row_base + w_gn) * n_sblks) : nullptr;

    const uint sm = uint(sg) * 16u;
    const bool sg_act = (sm < tgp_bm);
    const uint sg_rows = sg_act ? min(16u, tgp_bm - sm) : 0u;

    constexpr auto desc = matmul2d_descriptor(
        16, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using a_ext = dextents<int, 2>;
    using a_ten = tensor<device int8_t, a_ext, tensor_inline>;
    using b_ext = extents<int, 64, 64>;
    using b_ten = tensor<threadgroup int8_t, b_ext, tensor_inline>;

    auto ct = op.template get_destination_cooperative_tensor<a_ten, b_ten, int>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < ct.get_capacity(); ++i) ct[i] = 0;

    /* Prologue: decode st=0 into buf 0 */
    if (BM == 128) {
        threadgroup int8_t *dst = &Wsh[0][w_row][w_q * 16u];
        if (w_ok) ds41_nax_dec_mx8_16_i8_u4(w16 + w_q, sr[w_q >> 1u], w_me, dst);
        else      *reinterpret_cast<threadgroup uint4 *>(dst) = uint4(0u);
    } else {
        threadgroup int8_t *dst = &Wsh[0][w_row][w_q * 16u];
        if (w_ok) {
            uint8_t bs = sr[w_q >> 1u];
            ds41_nax_dec_mx8_16_i8_u4(w16 + w_q + 0u, bs, w_me, dst);
            ds41_nax_dec_mx8_16_i8_u4(w16 + w_q + 1u, bs, w_me, dst + 16u);
        } else {
            reinterpret_cast<threadgroup uint4 *>(dst)[0] = uint4(0u);
            reinterpret_cast<threadgroup uint4 *>(dst)[1] = uint4(0u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint steps = K >> 6u;
    const device int8_t *xb = x_i8 + x_base_off + ulong(y_row + sm) * ulong(x_ld);
    for (uint st = 0u; st < steps; ++st) {
        uint cur = st & 1u, nxt = cur ^ 1u;
        if (st + 1u < steps) {
            uint ns = st + 1u;
            threadgroup int8_t *dst = &Wsh[nxt][w_row][w_q * 16u];
            if (BM == 128) {
                if (w_ok) ds41_nax_dec_mx8_16_i8_u4(w16 + ns * 4u + w_q, sr[ns * 2u + (w_q >> 1u)], w_me, dst);
                else      *reinterpret_cast<threadgroup uint4 *>(dst) = uint4(0u);
            } else {
                if (w_ok) {
                    uint8_t bs = sr[ns * 2u + (w_q >> 1u)];
                    ds41_nax_dec_mx8_16_i8_u4(w16 + ns * 4u + w_q + 0u, bs, w_me, dst);
                    ds41_nax_dec_mx8_16_i8_u4(w16 + ns * 4u + w_q + 1u, bs, w_me, dst + 16u);
                } else {
                    reinterpret_cast<threadgroup uint4 *>(dst)[0] = uint4(0u);
                    reinterpret_cast<threadgroup uint4 *>(dst)[1] = uint4(0u);
                }
            }
        }
        if (sg_act) {
            a_ten tA(const_cast<device int8_t *>(xb + st * uint(BK)), a_ext(64, int(sg_rows)), array<int, 2>{1, int(x_ld)});
            b_ten tB(&Wsh[cur][0][0], b_ext(), array<int, 2>{1, W_STRIDE});
            op.run(tA, tB, ct);
        }
        if (st + 1u < steps) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!sg_act) return;
    const short2 sc = ds41_nax_frag_coord(uint(lane));
    const uint fm = uint(sc.y), fn = uint(sc.x);
    const uint rm0 = y_row + sm + fm, rm1 = rm0 + 8u;
    const bool vr0 = (fm < sg_rows), vr1 = (fm + 8u < sg_rows);
    const float xs0 = vr0 ? x_sc[rm0] : 0.0f;
    const float xs1 = vr1 ? x_sc[rm1] : 0.0f;
    const bool wr_f32 = (out_mode == 0u || out_mode == 2u);
    const bool wr_bf  = (out_mode == 1u || out_mode == 2u);
    #pragma clang loop unroll(full)
    for (uint nt = 0u; nt < 4u; ++nt) {
        uint ln0 = nt * 16u + fn;
        uint gn0 = y_col + ln0;
        if (gn0 + 3u < N) {
            float4 ws = float4(w_row_sc_tg[ln0 + 0u], w_row_sc_tg[ln0 + 1u], w_row_sc_tg[ln0 + 2u], w_row_sc_tg[ln0 + 3u]);
            if (vr0) {
                float4 v0 = float4(float(ct[nt * 8u + 0u]), float(ct[nt * 8u + 1u]),
                                   float(ct[nt * 8u + 2u]), float(ct[nt * 8u + 3u])) * (xs0 * ws);
                ulong off0 = out_base_off + ulong(rm0) * ulong(out_ld) + gn0;
                if (wr_f32) *(device float4 *)(out + off0) = v0;
                if (wr_bf)  *(device bfloat4 *)(out_bf16 + off0) = bfloat4(v0);
            }
            if (vr1) {
                float4 v1 = float4(float(ct[nt * 8u + 4u]), float(ct[nt * 8u + 5u]),
                                   float(ct[nt * 8u + 6u]), float(ct[nt * 8u + 7u])) * (xs1 * ws);
                ulong off1 = out_base_off + ulong(rm1) * ulong(out_ld) + gn0;
                if (wr_f32) *(device float4 *)(out + off1) = v1;
                if (wr_bf)  *(device bfloat4 *)(out_bf16 + off1) = bfloat4(v1);
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 4u; ++c) {
                uint gn = gn0 + c;
                if (gn < N) {
                    float ws = w_row_sc_tg[ln0 + c];
                    if (vr0) {
                        float v0 = float(ct[nt * 8u + c]) * (xs0 * ws);
                        ulong off0 = out_base_off + ulong(rm0) * ulong(out_ld) + gn;
                        if (wr_f32) out[off0] = v0;
                        if (wr_bf)  out_bf16[off0] = bfloat(v0);
                    }
                    if (vr1) {
                        float v1 = float(ct[nt * 8u + 4u + c]) * (xs1 * ws);
                        ulong off1 = out_base_off + ulong(rm1) * ulong(out_ld) + gn;
                        if (wr_f32) out[off1] = v1;
                        if (wr_bf)  out_bf16[off1] = bfloat(v1);
                    }
                }
            }
        }
    }
}

kernel void be_m5_ds41_mxfp8_i8_nax_bm64(
    const device int8_t *x_i8 [[buffer(0)]], const device float *x_sc [[buffer(1)]],
    const device uint8_t *w_fp8 [[buffer(2)]], const device uint8_t *w_sc [[buffer(3)]],
    device float *out [[buffer(4)]], constant Ds41NaxMx8DenseP &p [[buffer(5)]],
    device bfloat *out_bf16 [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    alignas(16) threadgroup int8_t Wsh[2][64][80];
    threadgroup float w_row_sc_tg[64];
    threadgroup int w_max_exp_tg[64];
    ds41_nax_mx8_i8_core<64>(x_i8, x_sc, w_fp8, w_sc, out, out_bf16, p.pad0, p.M, p.N, p.K,
                             p.K, 0ul, p.N, 0ul, 0ul, Wsh, w_row_sc_tg, w_max_exp_tg, tgid, sg, lane);
}

kernel void be_m5_ds41_mxfp8_i8_nax_bm128(
    const device int8_t *x_i8 [[buffer(0)]], const device float *x_sc [[buffer(1)]],
    const device uint8_t *w_fp8 [[buffer(2)]], const device uint8_t *w_sc [[buffer(3)]],
    device float *out [[buffer(4)]], constant Ds41NaxMx8DenseP &p [[buffer(5)]],
    device bfloat *out_bf16 [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    alignas(16) threadgroup int8_t Wsh[2][64][80];
    threadgroup float w_row_sc_tg[64];
    threadgroup int w_max_exp_tg[64];
    ds41_nax_mx8_i8_core<128>(x_i8, x_sc, w_fp8, w_sc, out, out_bf16, p.pad0, p.M, p.N, p.K,
                              p.K, 0ul, p.N, 0ul, 0ul, Wsh, w_row_sc_tg, w_max_exp_tg, tgid, sg, lane);
}

template <int BM>
inline void ds41_nax_mx8_ogrp_i8_core(
    const device int8_t *x_i8, const device float *x_sc,
    const device uint8_t *wo_w, const device uint8_t *wo_s,
    device float *out, constant Ds41NaxMx8OGrpP &p,
    threadgroup int8_t (*Wsh)[64][80],
    threadgroup float *w_row_sc_tg,
    threadgroup int *w_max_exp_tg,
    uint3 tgid, ushort sg, ushort lane)
{
    constexpr int BN = 64, BK = 64, W_STRIDE = 80;
    const uint y_col = tgid.x * uint(BN);
    const uint y_row = tgid.y * uint(BM);
    const uint grp = tgid.z;
    if (y_col >= p.o_lora || y_row >= p.M || grp >= p.o_groups) return;
    const uint tgp_bm = min(uint(BM), p.M - y_row);
    const uint tid = uint(sg) * 32u + uint(lane);
    const uint n_sblks = p.grp_in >> 5u;
    const ulong w_row_base = ulong(grp) * p.o_lora;

    if (tid < 64u) {
        uint gn = y_col + tid;
        int me = -1;
        if (gn < p.o_lora) {
            const device uint8_t *sr = wo_s + (w_row_base + gn) * n_sblks;
            for (uint g = 0u; g < n_sblks; ++g) {
                uint8_t s = sr[g];
                if (s != 255u) me = max(me, int(s));
            }
        }
        w_max_exp_tg[tid] = me;
        float rsc = 0.0f;
        if (me >= 0) {
            float p2 = (me == 0) ? as_type<float>(0x00400000u) : as_type<float>(uint(me) << 23u);
            rsc = p2 * (448.0f / 127.0f);
        }
        w_row_sc_tg[tid] = rsc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint w_row  = (BM == 128) ? (tid >> 2u) : ((tid >> 1u) & 63u);
    const uint w_q    = (BM == 128) ? (tid & 3u)  : ((tid & 1u) * 2u);
    const uint w_gn   = y_col + w_row;
    const bool w_ok   = (w_gn < p.o_lora);
    const int w_me    = w_max_exp_tg[w_row];
    const device uint4 *w16 = w_ok ? reinterpret_cast<const device uint4 *>(wo_w + (w_row_base + w_gn) * p.grp_in) : nullptr;
    const device uint8_t *sr = w_ok ? (wo_s + (w_row_base + w_gn) * n_sblks) : nullptr;

    const uint sm = uint(sg) * 16u;
    const bool sg_act = (sm < tgp_bm);
    const uint sg_rows = sg_act ? min(16u, tgp_bm - sm) : 0u;

    constexpr auto desc = matmul2d_descriptor(
        16, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using a_ext = dextents<int, 2>;
    using a_ten = tensor<device int8_t, a_ext, tensor_inline>;
    using b_ext = extents<int, 64, 64>;
    using b_ten = tensor<threadgroup int8_t, b_ext, tensor_inline>;

    auto ct = op.template get_destination_cooperative_tensor<a_ten, b_ten, int>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < ct.get_capacity(); ++i) ct[i] = 0;

    if (BM == 128) {
        threadgroup int8_t *dst = &Wsh[0][w_row][w_q * 16u];
        if (w_ok) ds41_nax_dec_mx8_16_i8_u4(w16 + w_q, sr[w_q >> 1u], w_me, dst);
        else      *reinterpret_cast<threadgroup uint4 *>(dst) = uint4(0u);
    } else {
        threadgroup int8_t *dst = &Wsh[0][w_row][w_q * 16u];
        if (w_ok) {
            uint8_t bs = sr[w_q >> 1u];
            ds41_nax_dec_mx8_16_i8_u4(w16 + w_q + 0u, bs, w_me, dst);
            ds41_nax_dec_mx8_16_i8_u4(w16 + w_q + 1u, bs, w_me, dst + 16u);
        } else {
            reinterpret_cast<threadgroup uint4 *>(dst)[0] = uint4(0u);
            reinterpret_cast<threadgroup uint4 *>(dst)[1] = uint4(0u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint x_ld = p.o_groups * p.grp_in;
    const device int8_t *xb = x_i8 + ulong(y_row + sm) * ulong(x_ld) + ulong(grp) * p.grp_in;
    const uint steps = p.grp_in >> 6u;
    for (uint st = 0u; st < steps; ++st) {
        uint cur = st & 1u, nxt = cur ^ 1u;
        if (st + 1u < steps) {
            uint ns = st + 1u;
            threadgroup int8_t *dst = &Wsh[nxt][w_row][w_q * 16u];
            if (BM == 128) {
                if (w_ok) ds41_nax_dec_mx8_16_i8_u4(w16 + ns * 4u + w_q, sr[ns * 2u + (w_q >> 1u)], w_me, dst);
                else      *reinterpret_cast<threadgroup uint4 *>(dst) = uint4(0u);
            } else {
                if (w_ok) {
                    uint8_t bs = sr[ns * 2u + (w_q >> 1u)];
                    ds41_nax_dec_mx8_16_i8_u4(w16 + ns * 4u + w_q + 0u, bs, w_me, dst);
                    ds41_nax_dec_mx8_16_i8_u4(w16 + ns * 4u + w_q + 1u, bs, w_me, dst + 16u);
                } else {
                    reinterpret_cast<threadgroup uint4 *>(dst)[0] = uint4(0u);
                    reinterpret_cast<threadgroup uint4 *>(dst)[1] = uint4(0u);
                }
            }
        }
        if (sg_act) {
            a_ten tA(const_cast<device int8_t *>(xb + st * uint(BK)), a_ext(64, int(sg_rows)), array<int, 2>{1, int(x_ld)});
            b_ten tB(&Wsh[cur][0][0], b_ext(), array<int, 2>{1, W_STRIDE});
            op.run(tA, tB, ct);
        }
        if (st + 1u < steps) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!sg_act) return;
    const short2 sc = ds41_nax_frag_coord(uint(lane));
    const uint fm = uint(sc.y), fn = uint(sc.x);
    const uint rm0 = y_row + sm + fm, rm1 = rm0 + 8u;
    const bool vr0 = (fm < sg_rows), vr1 = (fm + 8u < sg_rows);
    const float xs0 = vr0 ? x_sc[ulong(rm0) * p.o_groups + grp] : 0.0f;
    const float xs1 = vr1 ? x_sc[ulong(rm1) * p.o_groups + grp] : 0.0f;
    const ulong out_ld = ulong(p.o_groups) * p.o_lora;
    #pragma clang loop unroll(full)
    for (uint nt = 0u; nt < 4u; ++nt) {
        uint ln0 = nt * 16u + fn;
        uint gn0 = y_col + ln0;
        if (gn0 + 3u < p.o_lora) {
            float4 ws = float4(w_row_sc_tg[ln0 + 0u], w_row_sc_tg[ln0 + 1u], w_row_sc_tg[ln0 + 2u], w_row_sc_tg[ln0 + 3u]);
            if (vr0) {
                *(device float4 *)(out + ulong(rm0) * out_ld + ulong(grp) * p.o_lora + gn0) =
                    float4(float(ct[nt * 8u + 0u]), float(ct[nt * 8u + 1u]),
                           float(ct[nt * 8u + 2u]), float(ct[nt * 8u + 3u])) * (xs0 * ws);
            }
            if (vr1) {
                *(device float4 *)(out + ulong(rm1) * out_ld + ulong(grp) * p.o_lora + gn0) =
                    float4(float(ct[nt * 8u + 4u]), float(ct[nt * 8u + 5u]),
                           float(ct[nt * 8u + 6u]), float(ct[nt * 8u + 7u])) * (xs1 * ws);
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 4u; ++c) {
                uint gn = gn0 + c;
                if (gn < p.o_lora) {
                    float ws = w_row_sc_tg[ln0 + c];
                    if (vr0) out[ulong(rm0) * out_ld + ulong(grp) * p.o_lora + gn] = float(ct[nt * 8u + c])      * (xs0 * ws);
                    if (vr1) out[ulong(rm1) * out_ld + ulong(grp) * p.o_lora + gn] = float(ct[nt * 8u + 4u + c]) * (xs1 * ws);
                }
            }
        }
    }
}

kernel void be_m5_ds41_mxfp8_ogrp_i8_nax_bm64(
    const device int8_t *x_i8 [[buffer(0)]], const device float *x_sc [[buffer(1)]],
    const device uint8_t *wo_w [[buffer(2)]], const device uint8_t *wo_s [[buffer(3)]],
    device float *out [[buffer(4)]], constant Ds41NaxMx8OGrpP &p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    alignas(16) threadgroup int8_t Wsh[2][64][80];
    threadgroup float w_row_sc_tg[64];
    threadgroup int w_max_exp_tg[64];
    ds41_nax_mx8_ogrp_i8_core<64>(x_i8, x_sc, wo_w, wo_s, out, p, Wsh, w_row_sc_tg, w_max_exp_tg, tgid, sg, lane);
}

kernel void be_m5_ds41_mxfp8_ogrp_i8_nax_bm128(
    const device int8_t *x_i8 [[buffer(0)]], const device float *x_sc [[buffer(1)]],
    const device uint8_t *wo_w [[buffer(2)]], const device uint8_t *wo_s [[buffer(3)]],
    device float *out [[buffer(4)]], constant Ds41NaxMx8OGrpP &p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    alignas(16) threadgroup int8_t Wsh[2][64][80];
    threadgroup float w_row_sc_tg[64];
    threadgroup int w_max_exp_tg[64];
    ds41_nax_mx8_ogrp_i8_core<128>(x_i8, x_sc, wo_w, wo_s, out, p, Wsh, w_row_sc_tg, w_max_exp_tg, tgid, sg, lane);
}

/* 1-Pass DB 1-Barrier BF16 NAX for smaller MXFP8 (M < 128 or N*K < 4M): 8,704 B SILVER! */
inline void ds41_nax_dec_mx8_16_bf(const device uint4 *w16, uint8_t s, threadgroup bfloat *dst) {
    threadgroup bfloat2 *wp_b2 = reinterpret_cast<threadgroup bfloat2 *>(dst);
    uint4 q = *w16;
    float2 s2(ds41_nax_ue8m0_x256(s));
    half2 l0 = ds41_nax_mx8_lo_raw(q.x), h0 = ds41_nax_mx8_hi_raw(q.x);
    half2 l1 = ds41_nax_mx8_lo_raw(q.y), h1 = ds41_nax_mx8_hi_raw(q.y);
    half2 l2 = ds41_nax_mx8_lo_raw(q.z), h2 = ds41_nax_mx8_hi_raw(q.z);
    half2 l3 = ds41_nax_mx8_lo_raw(q.w), h3 = ds41_nax_mx8_hi_raw(q.w);
    wp_b2[0] = bfloat2(float2(float(l0.x), float(h0.x)) * s2);
    wp_b2[1] = bfloat2(float2(float(l0.y), float(h0.y)) * s2);
    wp_b2[2] = bfloat2(float2(float(l1.x), float(h1.x)) * s2);
    wp_b2[3] = bfloat2(float2(float(l1.y), float(h1.y)) * s2);
    wp_b2[4] = bfloat2(float2(float(l2.x), float(h2.x)) * s2);
    wp_b2[5] = bfloat2(float2(float(l2.y), float(h2.y)) * s2);
    wp_b2[6] = bfloat2(float2(float(l3.x), float(h3.x)) * s2);
    wp_b2[7] = bfloat2(float2(float(l3.y), float(h3.y)) * s2);
}

kernel void be_m5_ds41_mxfp8_bf16_nax_bm64(
    const device bfloat *x [[buffer(0)]],
    const device uint8_t *w_fp8 [[buffer(1)]],
    const device uint8_t *w_sc [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Ds41NaxMx8DenseP &p [[buffer(4)]],
    device bfloat *out_bf16 [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    constexpr int BM = 64, BN = 64, BK = 32, W_PAD = 34;
    const uint y_col = tgid.x * uint(BN);
    const uint y_row = tgid.y * uint(BM);
    if (y_col >= p.N || y_row >= p.M) return;
    const uint tgp_bm = min(uint(BM), p.M - y_row);

    alignas(16) threadgroup bfloat Ws[2][BN][W_PAD]; /* 8,704 B (SILVER, 1-barrier DB!) */
    const uint w_row = (uint(sg) >> 1u) * 32u + uint(lane);
    const uint w_half = uint(sg) & 1u;
    const uint w_gn = y_col + w_row;
    const bool w_ok = (w_gn < p.N);
    const device uint4 *w16 = w_ok ? reinterpret_cast<const device uint4 *>(w_fp8 + ulong(w_gn) * p.K) : nullptr;
    const device uint8_t *sr = w_ok ? (w_sc + ulong(w_gn) * (p.K >> 5u)) : nullptr;

    const uint sm = uint(sg) * 16u;
    const bool sg_act = (sm < tgp_bm);
    const uint sg_rows = sg_act ? min(16u, tgp_bm - sm) : 0u;

    constexpr auto desc = matmul2d_descriptor(
        16, 64, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using a_ext = dextents<int, 2>;
    using a_ten = tensor<device bfloat, a_ext, tensor_inline>;
    using b_ext = extents<int, 32, 64>;
    using b_ten = tensor<threadgroup bfloat, b_ext, tensor_inline>;

    auto ct = op.template get_destination_cooperative_tensor<a_ten, b_ten, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < ct.get_capacity(); ++i) ct[i] = 0.0f;

    if (w_ok) ds41_nax_dec_mx8_16_bf(w16 + w_half, sr[0], &Ws[0][w_row][w_half * 16u]);
    else {
        threadgroup uint *zu = reinterpret_cast<threadgroup uint *>(&Ws[0][w_row][w_half * 16u]);
        for (uint z = 0u; z < 8u; ++z) zu[z] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint steps = p.K >> 5u;
    const device bfloat *xb = x + ulong(y_row + sm) * ulong(p.K);
    for (uint st = 0u; st < steps; ++st) {
        uint cur = st & 1u, nxt = cur ^ 1u;
        if (st + 1u < steps) {
            if (w_ok) ds41_nax_dec_mx8_16_bf(w16 + (st + 1u) * 2u + w_half, sr[st + 1u], &Ws[nxt][w_row][w_half * 16u]);
            else {
                threadgroup uint *zu = reinterpret_cast<threadgroup uint *>(&Ws[nxt][w_row][w_half * 16u]);
                for (uint z = 0u; z < 8u; ++z) zu[z] = 0u;
            }
        }
        if (sg_act) {
            a_ten tA(const_cast<device bfloat *>(xb + st * uint(BK)), a_ext(32, int(sg_rows)), array<int, 2>{1, int(p.K)});
            b_ten tB(&Ws[cur][0][0], b_ext(), array<int, 2>{1, W_PAD});
            op.run(tA, tB, ct);
        }
        if (st + 1u < steps) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!sg_act) return;
    const short2 sc = ds41_nax_frag_coord(uint(lane));
    const uint fm = uint(sc.y), fn = uint(sc.x);
    const uint rm0 = y_row + sm + fm, rm1 = rm0 + 8u;
    const bool vr0 = (fm < sg_rows), vr1 = (fm + 8u < sg_rows);
    const bool wr_f32 = (p.pad0 == 0u || p.pad0 == 2u);
    const bool wr_bf  = (p.pad0 == 1u || p.pad0 == 2u);
    #pragma clang loop unroll(full)
    for (uint nt = 0u; nt < 4u; ++nt) {
        uint cn_base = y_col + nt * 16u + fn;
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            uint gn = cn_base + c;
            if (gn < p.N) {
                if (vr0) {
                    float v0 = ct[nt * 8u + c];
                    if (wr_f32) out[ulong(rm0) * p.N + gn] = v0;
                    if (wr_bf)  out_bf16[ulong(rm0) * p.N + gn] = bfloat(v0);
                }
                if (vr1) {
                    float v1 = ct[nt * 8u + 4u + c];
                    if (wr_f32) out[ulong(rm1) * p.N + gn] = v1;
                    if (wr_bf)  out_bf16[ulong(rm1) * p.N + gn] = bfloat(v1);
                }
            }
        }
    }
}

kernel void be_m5_ds41_mxfp8_o_grp_nax(
    const device bfloat *x [[buffer(0)]],
    const device uint8_t *wo_w [[buffer(1)]],
    const device uint8_t *wo_s [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Ds41NaxMx8OGrpP &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    constexpr int BM = 64, BN = 64, BK = 32, W_PAD = 34;
    const uint y_col = tgid.x * uint(BN);
    const uint y_row = tgid.y * uint(BM);
    const uint grp = tgid.z;
    if (y_col >= p.o_lora || y_row >= p.M || grp >= p.o_groups) return;
    const uint tgp_bm = min(uint(BM), p.M - y_row);

    alignas(16) threadgroup bfloat Ws[2][BN][W_PAD]; /* 8,704 B (SILVER, 1-barrier DB!) */
    const uint w_row = (uint(sg) >> 1u) * 32u + uint(lane);
    const uint w_half = uint(sg) & 1u;
    const uint w_gn = y_col + w_row;
    const bool w_ok = (w_gn < p.o_lora);
    const ulong w_abs = ulong(grp) * p.o_lora + min(w_gn, p.o_lora - 1u);
    const device uint4 *w16 = reinterpret_cast<const device uint4 *>(wo_w + w_abs * p.grp_in);
    const device uint8_t *sr = wo_s + w_abs * (p.grp_in >> 5u);

    const uint sm = uint(sg) * 16u;
    const bool sg_act = (sm < tgp_bm);
    const uint sg_rows = sg_act ? min(16u, tgp_bm - sm) : 0u;

    constexpr auto desc = matmul2d_descriptor(
        16, 64, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using a_ext = dextents<int, 2>;
    using a_ten = tensor<device bfloat, a_ext, tensor_inline>;
    using b_ext = extents<int, 32, 64>;
    using b_ten = tensor<threadgroup bfloat, b_ext, tensor_inline>;

    auto ct = op.template get_destination_cooperative_tensor<a_ten, b_ten, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < ct.get_capacity(); ++i) ct[i] = 0.0f;

    if (w_ok) ds41_nax_dec_mx8_16_bf(w16 + w_half, sr[0], &Ws[0][w_row][w_half * 16u]);
    else {
        threadgroup uint *zu = reinterpret_cast<threadgroup uint *>(&Ws[0][w_row][w_half * 16u]);
        for (uint z = 0u; z < 8u; ++z) zu[z] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int x_ld = int(p.o_groups * p.grp_in);
    const device bfloat *xb = x + ulong(y_row + sm) * ulong(x_ld) + ulong(grp) * p.grp_in;
    const uint steps = p.grp_in >> 5u;
    for (uint st = 0u; st < steps; ++st) {
        uint cur = st & 1u, nxt = cur ^ 1u;
        if (st + 1u < steps) {
            if (w_ok) ds41_nax_dec_mx8_16_bf(w16 + (st + 1u) * 2u + w_half, sr[st + 1u], &Ws[nxt][w_row][w_half * 16u]);
            else {
                threadgroup uint *zu = reinterpret_cast<threadgroup uint *>(&Ws[nxt][w_row][w_half * 16u]);
                for (uint z = 0u; z < 8u; ++z) zu[z] = 0u;
            }
        }
        if (sg_act) {
            a_ten tA(const_cast<device bfloat *>(xb + st * uint(BK)), a_ext(32, int(sg_rows)), array<int, 2>{1, x_ld});
            b_ten tB(&Ws[cur][0][0], b_ext(), array<int, 2>{1, W_PAD});
            op.run(tA, tB, ct);
        }
        if (st + 1u < steps) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!sg_act) return;
    const short2 sc = ds41_nax_frag_coord(uint(lane));
    const uint fm = uint(sc.y), fn = uint(sc.x);
    const uint rm0 = y_row + sm + fm, rm1 = rm0 + 8u;
    const bool vr0 = (fm < sg_rows), vr1 = (fm + 8u < sg_rows);
    const ulong out_ld = ulong(p.o_groups) * p.o_lora;
    #pragma clang loop unroll(full)
    for (uint nt = 0u; nt < 4u; ++nt) {
        uint cn_base = y_col + nt * 16u + fn;
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            uint gn = cn_base + c;
            if (gn < p.o_lora) {
                if (vr0) out[ulong(rm0) * out_ld + ulong(grp) * p.o_lora + gn] = ct[nt * 8u + c];
                if (vr1) out[ulong(rm1) * out_ld + ulong(grp) * p.o_lora + gn] = ct[nt * 8u + 4u + c];
            }
        }
    }
}

/* 1-Pass DB 1-Barrier M=4..16 MXFP8 BF16 NAX (exact MXFP8->BF16, FP32 acc, dual out_f32/out_bf16!)
 *   BN=64: 4 SGs=128t, 8,704 B SILVER (wq_b, wo_b, sh_w2)
 *   BN=32: 2 SGs=64t,  4,352 B GOLD   (wq_a, wkv, sh_w1, sh_w3 — 2x TGs for full 40-core saturation!) */
template <int BN>
inline void ds41_nax_mx8_bf16_bm16_core(
    const device bfloat *x, const device uint8_t *w_fp8, const device uint8_t *w_sc,
    device float *out_f32, device bfloat *out_bf16, constant Ds41NaxMx8DenseP &p,
    threadgroup bfloat (&Ws)[2][BN][34], uint3 tgid, ushort sg, ushort lane)
{
    constexpr int BM = 16, BK = 32, W_PAD = 34;
    const uint y_col = tgid.x * uint(BN);
    const uint y_row = tgid.y * uint(BM);
    if (y_col >= p.N || y_row >= p.M) return;
    const uint tgp_bm = min(uint(BM), p.M - y_row);

    const uint w_row  = (BN == 64) ? ((uint(sg) >> 1u) * 32u + uint(lane)) : uint(lane);
    const uint w_half = uint(sg) & 1u;
    const uint w_gn   = y_col + w_row;
    const bool w_ok   = (w_gn < p.N);
    const device uint4 *w16 = w_ok ? reinterpret_cast<const device uint4 *>(w_fp8 + ulong(w_gn) * p.K) : nullptr;
    const device uint8_t *sr = w_ok ? (w_sc + ulong(w_gn) * (p.K >> 5u)) : nullptr;

    constexpr auto desc = matmul2d_descriptor(
        16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using a_ext = dextents<int, 2>;
    using a_ten = tensor<device bfloat, a_ext, tensor_inline>;
    using b_ext = extents<int, 32, 16>;
    using b_ten = tensor<threadgroup bfloat, b_ext, tensor_inline>;

    auto ct = op.template get_destination_cooperative_tensor<a_ten, b_ten, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < ct.get_capacity(); ++i) ct[i] = 0.0f;

    if (w_ok) ds41_nax_dec_mx8_16_bf(w16 + w_half, sr[0], &Ws[0][w_row][w_half * 16u]);
    else {
        threadgroup uint *zu = reinterpret_cast<threadgroup uint *>(&Ws[0][w_row][w_half * 16u]);
        for (uint z = 0u; z < 8u; ++z) zu[z] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint steps = p.K >> 5u;
    const device bfloat *xb = x + ulong(y_row) * ulong(p.K);
    for (uint st = 0u; st < steps; ++st) {
        uint cur = st & 1u, nxt = cur ^ 1u;
        if (st + 1u < steps) {
            if (w_ok) ds41_nax_dec_mx8_16_bf(w16 + (st + 1u) * 2u + w_half, sr[st + 1u], &Ws[nxt][w_row][w_half * 16u]);
            else {
                threadgroup uint *zu = reinterpret_cast<threadgroup uint *>(&Ws[nxt][w_row][w_half * 16u]);
                for (uint z = 0u; z < 8u; ++z) zu[z] = 0u;
            }
        }
        a_ten tA(const_cast<device bfloat *>(xb + st * uint(BK)), a_ext(32, int(tgp_bm)), array<int, 2>{1, int(p.K)});
        b_ten tB(&Ws[cur][uint(sg) * 16u][0], b_ext(), array<int, 2>{1, W_PAD});
        op.run(tA, tB, ct);
        if (st + 1u < steps) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const short2 sc = ds41_nax_frag_coord(uint(lane));
    const uint fm = uint(sc.y), fn = uint(sc.x);
    const uint rm0 = y_row + fm, rm1 = rm0 + 8u;
    const bool vr0 = (fm < tgp_bm), vr1 = (fm + 8u < tgp_bm);
    const uint col_sg = y_col + uint(sg) * 16u;
    const uint om = p.pad0; /* 0=f32, 1=bf16, 2=both */
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 4u; ++c) {
        uint gn = col_sg + fn + c;
        if (gn < p.N) {
            float v0 = ct[c], v1 = ct[4u + c];
            if (vr0) {
                if (om == 0u || om == 2u) out_f32[ulong(rm0) * p.N + gn] = v0;
                if (om == 1u || om == 2u) out_bf16[ulong(rm0) * p.N + gn] = bfloat(v0);
            }
            if (vr1) {
                if (om == 0u || om == 2u) out_f32[ulong(rm1) * p.N + gn] = v1;
                if (om == 1u || om == 2u) out_bf16[ulong(rm1) * p.N + gn] = bfloat(v1);
            }
        }
    }
}

kernel void be_m5_ds41_mxfp8_bf16_nax_bm16(
    const device bfloat *x [[buffer(0)]], const device uint8_t *w_fp8 [[buffer(1)]],
    const device uint8_t *w_sc [[buffer(2)]], device float *out_f32 [[buffer(3)]],
    device bfloat *out_bf16 [[buffer(4)]], constant Ds41NaxMx8DenseP &p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    alignas(16) threadgroup bfloat Ws[2][64][34];
    ds41_nax_mx8_bf16_bm16_core<64>(x, w_fp8, w_sc, out_f32, out_bf16, p, Ws, tgid, sg, lane);
}

kernel void be_m5_ds41_mxfp8_bf16_nax_bm16_bn32(
    const device bfloat *x [[buffer(0)]], const device uint8_t *w_fp8 [[buffer(1)]],
    const device uint8_t *w_sc [[buffer(2)]], device float *out_f32 [[buffer(3)]],
    device bfloat *out_bf16 [[buffer(4)]], constant Ds41NaxMx8DenseP &p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    alignas(16) threadgroup bfloat Ws[2][32][34];
    ds41_nax_mx8_bf16_bm16_core<32>(x, w_fp8, w_sc, out_f32, out_bf16, p, Ws, tgid, sg, lane);
}

/* 1-Pass DB 1-Barrier M=4..16 Grouped wo_a MXFP8 BF16 NAX (4 SGs=128t, 8,704 B SILVER, 128 TGs!) */
kernel void be_m5_ds41_mxfp8_ogrp_bf16_nax_bm16(
    const device bfloat *x [[buffer(0)]],
    const device uint8_t *wo_w [[buffer(1)]],
    const device uint8_t *wo_s [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Ds41NaxMx8OGrpP &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    constexpr int BM = 16, BN = 64, BK = 32, W_PAD = 34;
    const uint y_col = tgid.x * uint(BN);
    const uint y_row = tgid.y * uint(BM);
    const uint grp = tgid.z;
    if (y_col >= p.o_lora || y_row >= p.M || grp >= p.o_groups) return;
    const uint tgp_bm = min(uint(BM), p.M - y_row);

    alignas(16) threadgroup bfloat Ws[2][BN][W_PAD];
    const uint w_row = (uint(sg) >> 1u) * 32u + uint(lane);
    const uint w_half = uint(sg) & 1u;
    const uint w_gn = y_col + w_row;
    const bool w_ok = (w_gn < p.o_lora);
    const ulong w_abs = ulong(grp) * p.o_lora + min(w_gn, p.o_lora - 1u);
    const device uint4 *w16 = reinterpret_cast<const device uint4 *>(wo_w + w_abs * p.grp_in);
    const device uint8_t *sr = wo_s + w_abs * (p.grp_in >> 5u);

    constexpr auto desc = matmul2d_descriptor(
        16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using a_ext = dextents<int, 2>;
    using a_ten = tensor<device bfloat, a_ext, tensor_inline>;
    using b_ext = extents<int, 32, 16>;
    using b_ten = tensor<threadgroup bfloat, b_ext, tensor_inline>;

    auto ct = op.template get_destination_cooperative_tensor<a_ten, b_ten, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < ct.get_capacity(); ++i) ct[i] = 0.0f;

    if (w_ok) ds41_nax_dec_mx8_16_bf(w16 + w_half, sr[0], &Ws[0][w_row][w_half * 16u]);
    else {
        threadgroup uint *zu = reinterpret_cast<threadgroup uint *>(&Ws[0][w_row][w_half * 16u]);
        for (uint z = 0u; z < 8u; ++z) zu[z] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int x_ld = int(p.o_groups * p.grp_in);
    const device bfloat *xb = x + ulong(y_row) * ulong(x_ld) + ulong(grp) * p.grp_in;
    const uint steps = p.grp_in >> 5u;
    for (uint st = 0u; st < steps; ++st) {
        uint cur = st & 1u, nxt = cur ^ 1u;
        if (st + 1u < steps) {
            if (w_ok) ds41_nax_dec_mx8_16_bf(w16 + (st + 1u) * 2u + w_half, sr[st + 1u], &Ws[nxt][w_row][w_half * 16u]);
            else {
                threadgroup uint *zu = reinterpret_cast<threadgroup uint *>(&Ws[nxt][w_row][w_half * 16u]);
                for (uint z = 0u; z < 8u; ++z) zu[z] = 0u;
            }
        }
        a_ten tA(const_cast<device bfloat *>(xb + st * uint(BK)), a_ext(32, int(tgp_bm)), array<int, 2>{1, x_ld});
        b_ten tB(&Ws[cur][uint(sg) * 16u][0], b_ext(), array<int, 2>{1, W_PAD});
        op.run(tA, tB, ct);
        if (st + 1u < steps) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const short2 sc = ds41_nax_frag_coord(uint(lane));
    const uint fm = uint(sc.y), fn = uint(sc.x);
    const uint rm0 = y_row + fm, rm1 = rm0 + 8u;
    const bool vr0 = (fm < tgp_bm), vr1 = (fm + 8u < tgp_bm);
    const uint col_sg = y_col + uint(sg) * 16u;
    const ulong out_ld = ulong(p.o_groups) * p.o_lora;
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 4u; ++c) {
        uint gn = col_sg + fn + c;
        if (gn < p.o_lora) {
            if (vr0) out[ulong(rm0) * out_ld + ulong(grp) * p.o_lora + gn] = ct[c];
            if (vr1) out[ulong(rm1) * out_ld + ulong(grp) * p.o_lora + gn] = ct[4u + c];
        }
    }
}

/* 1-Pass DB 1-Barrier M5 NAX mHC Prefill Up+Mix (BM=64, split-K=8/16, 4,352 B GOLD, 10x less partial DRAM!) */
struct Ds41NaxHcMixP { uint rows; uint dim; uint expand; uint groups; };

kernel void be_m5_ds41_hc_prefill_nax(
    const device bfloat *x [[buffer(0)]],
    const device bfloat *branch [[buffer(1)]],
    const device float *post [[buffer(2)]],
    const device float *comb [[buffer(3)]],
    device bfloat *xout [[buffer(4)]],
    const device float *fn [[buffer(5)]],
    device float *partial [[buffer(6)]],
    constant Ds41NaxHcMixP &p [[buffer(7)]],
    const device float *pre_in [[buffer(8)]],
    device ushort *collapsed [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    const uint g = tgid.x;
    const uint row0 = tgid.y * 64u;
    if (g >= p.groups || row0 >= p.rows) return;
    const uint tgp_bm = min(64u, p.rows - row0);
    const uint d = p.dim;
    const uint chunk_d = d / p.groups;
    const uint j_start = g * chunk_d;
    const uint j_end = j_start + chunk_d;
    const uint sm = uint(sg) * 16u;
    const bool sg_act = (sm < tgp_bm);
    const uint sg_rows = sg_act ? min(16u, tgp_bm - sm) : 0u;

    /* Phase 1: Per-SG streaming expand + collapse + sq + sqc (ZERO TG barriers!) */
    if (sg_act) {
        for (uint rk = 0u; rk < sg_rows; ++rk) {
            const uint r = row0 + sm + rk;
            const ulong rb = ulong(r) * 4ul;
            const float pre0 = pre_in[rb + 0ul], pre1 = pre_in[rb + 1ul];
            const float pre2 = pre_in[rb + 2ul], pre3 = pre_in[rb + 3ul];
            const device bfloat *xr0 = x + (rb + 0ul) * d;
            const device bfloat *xr1 = x + (rb + 1ul) * d;
            const device bfloat *xr2 = x + (rb + 2ul) * d;
            const device bfloat *xr3 = x + (rb + 3ul) * d;
            device bfloat *colr = reinterpret_cast<device bfloat *>(collapsed + ulong(r) * d);
            float sq = 0.0f, sqc = 0.0f;
            if (p.expand != 0u) {
                const float p0 = post[rb + 0ul], p1 = post[rb + 1ul], p2 = post[rb + 2ul], p3 = post[rb + 3ul];
                const float c00 = comb[(rb + 0ul) * 4ul + 0ul], c01 = comb[(rb + 0ul) * 4ul + 1ul], c02 = comb[(rb + 0ul) * 4ul + 2ul], c03 = comb[(rb + 0ul) * 4ul + 3ul];
                const float c10 = comb[(rb + 1ul) * 4ul + 0ul], c11 = comb[(rb + 1ul) * 4ul + 1ul], c12 = comb[(rb + 1ul) * 4ul + 2ul], c13 = comb[(rb + 1ul) * 4ul + 3ul];
                const float c20 = comb[(rb + 2ul) * 4ul + 0ul], c21 = comb[(rb + 2ul) * 4ul + 1ul], c22 = comb[(rb + 2ul) * 4ul + 2ul], c23 = comb[(rb + 2ul) * 4ul + 3ul];
                const float c30 = comb[(rb + 3ul) * 4ul + 0ul], c31 = comb[(rb + 3ul) * 4ul + 1ul], c32 = comb[(rb + 3ul) * 4ul + 2ul], c33 = comb[(rb + 3ul) * 4ul + 3ul];
                const device bfloat *brr = branch + ulong(r) * d;
                device bfloat *xo0 = xout + (rb + 0ul) * d;
                device bfloat *xo1 = xout + (rb + 1ul) * d;
                device bfloat *xo2 = xout + (rb + 2ul) * d;
                device bfloat *xo3 = xout + (rb + 3ul) * d;
                for (uint j = j_start + uint(lane) * 4u; j < j_end; j += 128u) {
                    if (j + 3u < j_end) {
                        float4 v0 = float4(*(const device bfloat4 *)(xr0 + j));
                        float4 v1 = float4(*(const device bfloat4 *)(xr1 + j));
                        float4 v2 = float4(*(const device bfloat4 *)(xr2 + j));
                        float4 v3 = float4(*(const device bfloat4 *)(xr3 + j));
                        float4 bv = float4(*(const device bfloat4 *)(brr + j));
                        float4 a0 = fma(float4(c30), v3, fma(float4(c20), v2, fma(float4(c10), v1, float4(c00) * v0))) + float4(p0) * bv;
                        float4 a1 = fma(float4(c31), v3, fma(float4(c21), v2, fma(float4(c11), v1, float4(c01) * v0))) + float4(p1) * bv;
                        float4 a2 = fma(float4(c32), v3, fma(float4(c22), v2, fma(float4(c12), v1, float4(c02) * v0))) + float4(p2) * bv;
                        float4 a3 = fma(float4(c33), v3, fma(float4(c23), v2, fma(float4(c13), v1, float4(c03) * v0))) + float4(p3) * bv;
                        bfloat4 o0 = bfloat4(a0), o1 = bfloat4(a1), o2 = bfloat4(a2), o3 = bfloat4(a3);
                        *(device bfloat4 *)(xo0 + j) = o0;
                        *(device bfloat4 *)(xo1 + j) = o1;
                        *(device bfloat4 *)(xo2 + j) = o2;
                        *(device bfloat4 *)(xo3 + j) = o3;
                        float4 f0 = float4(o0), f1 = float4(o1), f2 = float4(o2), f3 = float4(o3);
                        sq += dot(f0, f0) + dot(f1, f1) + dot(f2, f2) + dot(f3, f3);
                        bfloat4 cb = bfloat4(((f0 * pre0 + f1 * pre1) + f2 * pre2) + f3 * pre3);
                        *(device bfloat4 *)(colr + j) = cb;
                        float4 cf = float4(cb);
                        sqc += dot(cf, cf);
                    }
                }
            } else {
                for (uint j = j_start + uint(lane) * 4u; j < j_end; j += 128u) {
                    if (j + 3u < j_end) {
                        float4 f0 = float4(*(const device bfloat4 *)(xr0 + j));
                        float4 f1 = float4(*(const device bfloat4 *)(xr1 + j));
                        float4 f2 = float4(*(const device bfloat4 *)(xr2 + j));
                        float4 f3 = float4(*(const device bfloat4 *)(xr3 + j));
                        sq += dot(f0, f0) + dot(f1, f1) + dot(f2, f2) + dot(f3, f3);
                        bfloat4 cb = bfloat4(((f0 * pre0 + f1 * pre1) + f2 * pre2) + f3 * pre3);
                        *(device bfloat4 *)(colr + j) = cb;
                        float4 cf = float4(cb);
                        sqc += dot(cf, cf);
                    }
                }
            }
            sq = simd_sum(sq);
            sqc = simd_sum(sqc);
            if (lane == 0u) {
                ulong po = (ulong(r) * p.groups + g) * 26ul;
                partial[po + 24ul] = sq;
                partial[po + 25ul] = sqc;
            }
        }
    }

    /* Phase 2: 1-Barrier DB NAX [64, 4*chunk_d] x [24, 4*chunk_d]^T -> partial[..., 0..23] (4,352 B GOLD!) */
    alignas(16) threadgroup bfloat F_tg[2][32][34];
    const uint f_row = uint(sg) * 8u + (uint(lane) >> 2u);
    const uint f_c8  = (uint(lane) & 3u) * 8u;
    const bool f_ok  = (f_row < 24u);
    const ulong width = 4ul * ulong(d);
    const device float *fn_r = f_ok ? (fn + ulong(f_row) * width) : nullptr;
    const uint steps_h = chunk_d >> 5u;
    const uint total_steps = 4u * steps_h;

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using a_ext = dextents<int, 2>;
    using a_ten = tensor<device bfloat, a_ext, tensor_inline>;
    using b_ext = extents<int, 32, 32>;
    using b_ten = tensor<threadgroup bfloat, b_ext, tensor_inline>;

    auto ct = op.template get_destination_cooperative_tensor<a_ten, b_ten, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < ct.get_capacity(); ++i) ct[i] = 0.0f;

    {
        threadgroup bfloat4 *dst_f = reinterpret_cast<threadgroup bfloat4 *>(&F_tg[0][f_row][f_c8]);
        if (f_ok) {
            const device float4 *src_f = reinterpret_cast<const device float4 *>(fn_r + j_start + f_c8);
            dst_f[0] = bfloat4(src_f[0]);
            dst_f[1] = bfloat4(src_f[1]);
        } else {
            dst_f[0] = bfloat4(0.0bf);
            dst_f[1] = bfloat4(0.0bf);
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    const device bfloat *x_src = (p.expand != 0u) ? (const device bfloat *)xout : x;
    const device bfloat *xb_sg = x_src + ulong(row0 + sm) * width;
    for (uint st = 0u; st < total_steps; ++st) {
        uint cur = st & 1u, nxt = cur ^ 1u;
        if (st + 1u < total_steps) {
            uint sn = st + 1u;
            uint hn = sn / steps_h;
            uint kn = j_start + (sn - hn * steps_h) * 32u;
            threadgroup bfloat4 *dst_f = reinterpret_cast<threadgroup bfloat4 *>(&F_tg[nxt][f_row][f_c8]);
            if (f_ok) {
                const device float4 *src_f = reinterpret_cast<const device float4 *>(fn_r + ulong(hn) * d + kn + f_c8);
                dst_f[0] = bfloat4(src_f[0]);
                dst_f[1] = bfloat4(src_f[1]);
            } else {
                dst_f[0] = bfloat4(0.0bf);
                dst_f[1] = bfloat4(0.0bf);
            }
        }
        if (sg_act) {
            uint hc = st / steps_h;
            uint kc = j_start + (st - hc * steps_h) * 32u;
            a_ten tA(const_cast<device bfloat *>(xb_sg + ulong(hc) * d + kc), a_ext(32, int(sg_rows)), array<int, 2>{1, int(width)});
            b_ten tB(&F_tg[cur][0][0], b_ext(), array<int, 2>{1, 34});
            op.run(tA, tB, ct);
        }
        if (st + 1u < total_steps) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!sg_act) return;
    const short2 sc = ds41_nax_frag_coord(uint(lane));
    const uint fm = uint(sc.y), fn_c = uint(sc.x);
    const uint rm0 = row0 + sm + fm, rm1 = rm0 + 8u;
    const bool vr0 = (fm < sg_rows), vr1 = (fm + 8u < sg_rows);
    #pragma clang loop unroll(full)
    for (uint nt = 0u; nt < 2u; ++nt) {
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            uint gn = nt * 16u + fn_c + c;
            if (gn < 24u) {
                if (vr0) partial[(ulong(rm0) * p.groups + g) * 26ul + gn] = ct[nt * 8u + c];
                if (vr1) partial[(ulong(rm1) * p.groups + g) * 26ul + gn] = ct[nt * 8u + 4u + c];
            }
        }
    }
}

/* 1-Pass DB 1-Barrier Affine (2/4/6/8-bit) BF16 NAX: BM=16 (4 SGs=128t, 16 weights/thr!) & BM=64 (prefill) */
inline void ds41_nax_dec_aff_16_bf(
    const device uint *wr, const device bfloat *sr, const device bfloat *br,
    uint bi16, uint bits, uint gsh, threadgroup bfloat *dst)
{
    uint g = (bi16 << 4u) >> gsh;
    float sc = float(sr[g]), bi = float(br[g]);
    float4 f0, f1, f2, f3;
    if (bits == 6u) {
        uint wi = bi16 * 3u;
        uint w0 = wr[wi], w1 = wr[wi + 1u], w2 = wr[wi + 2u];
        f0 = fma(float4(sc), float4(float(w0 & 63u), float((w0 >> 6u) & 63u), float((w0 >> 12u) & 63u), float((w0 >> 18u) & 63u)), float4(bi));
        f1 = fma(float4(sc), float4(float((w0 >> 24u) & 63u), float(((w0 >> 30u) | (w1 << 2u)) & 63u), float((w1 >> 4u) & 63u), float((w1 >> 10u) & 63u)), float4(bi));
        f2 = fma(float4(sc), float4(float((w1 >> 16u) & 63u), float((w1 >> 22u) & 63u), float(((w1 >> 28u) | (w2 << 4u)) & 63u), float((w2 >> 2u) & 63u)), float4(bi));
        f3 = fma(float4(sc), float4(float((w2 >> 8u) & 63u), float((w2 >> 14u) & 63u), float((w2 >> 20u) & 63u), float((w2 >> 26u) & 63u)), float4(bi));
    } else if (bits == 4u) {
        uint2 w01 = *(const device uint2 *)(wr + (bi16 << 1u));
        f0 = fma(float4(sc), float4(float(w01.x & 15u), float((w01.x >> 4u) & 15u), float((w01.x >> 8u) & 15u), float((w01.x >> 12u) & 15u)), float4(bi));
        f1 = fma(float4(sc), float4(float((w01.x >> 16u) & 15u), float((w01.x >> 20u) & 15u), float((w01.x >> 24u) & 15u), float((w01.x >> 28u) & 15u)), float4(bi));
        f2 = fma(float4(sc), float4(float(w01.y & 15u), float((w01.y >> 4u) & 15u), float((w01.y >> 8u) & 15u), float((w01.y >> 12u) & 15u)), float4(bi));
        f3 = fma(float4(sc), float4(float((w01.y >> 16u) & 15u), float((w01.y >> 20u) & 15u), float((w01.y >> 24u) & 15u), float((w01.y >> 28u) & 15u)), float4(bi));
    } else if (bits == 8u) {
        uint4 wq = *(const device uint4 *)(wr + (bi16 << 2u));
        f0 = fma(float4(sc), float4(float(wq.x & 255u), float((wq.x >> 8u) & 255u), float((wq.x >> 16u) & 255u), float(wq.x >> 24u)), float4(bi));
        f1 = fma(float4(sc), float4(float(wq.y & 255u), float((wq.y >> 8u) & 255u), float((wq.y >> 16u) & 255u), float(wq.y >> 24u)), float4(bi));
        f2 = fma(float4(sc), float4(float(wq.z & 255u), float((wq.z >> 8u) & 255u), float((wq.z >> 16u) & 255u), float(wq.z >> 24u)), float4(bi));
        f3 = fma(float4(sc), float4(float(wq.w & 255u), float((wq.w >> 8u) & 255u), float((wq.w >> 16u) & 255u), float(wq.w >> 24u)), float4(bi));
    } else {
        uint w0 = wr[bi16];
        f0 = fma(float4(sc), float4(float(w0 & 3u), float((w0 >> 2u) & 3u), float((w0 >> 4u) & 3u), float((w0 >> 6u) & 3u)), float4(bi));
        f1 = fma(float4(sc), float4(float((w0 >> 8u) & 3u), float((w0 >> 10u) & 3u), float((w0 >> 12u) & 3u), float((w0 >> 14u) & 3u)), float4(bi));
        f2 = fma(float4(sc), float4(float((w0 >> 16u) & 3u), float((w0 >> 18u) & 3u), float((w0 >> 20u) & 3u), float((w0 >> 22u) & 3u)), float4(bi));
        f3 = fma(float4(sc), float4(float((w0 >> 24u) & 3u), float((w0 >> 26u) & 3u), float((w0 >> 28u) & 3u), float((w0 >> 30u) & 3u)), float4(bi));
    }
    threadgroup bfloat4 *db = reinterpret_cast<threadgroup bfloat4 *>(dst);
    db[0] = bfloat4(f0); db[1] = bfloat4(f1); db[2] = bfloat4(f2); db[3] = bfloat4(f3);
}

/* BM=16, BN=64, BK=32 (4 SGs = 128t, 16 weights/thr, 1-barrier DB 8,704 B SILVER, DSpark + Verify LM Head!) */
kernel void be_m5_ds41_aff_bf16_nax_bm16(
    const device bfloat *x [[buffer(0)]],
    const device uint *w [[buffer(1)]],
    const device bfloat *scales [[buffer(2)]],
    const device bfloat *biases [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant Ds41NaxAffP &p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    constexpr int BM = 16, BN = 64, BK = 32, W_PAD = 34;
    const uint y_col = tgid.x * uint(BN);
    const uint y_row = tgid.y * uint(BM);
    if (y_col >= p.N || y_row >= p.M) return;
    const uint tgp_bm = min(uint(BM), p.M - y_row);

    alignas(16) threadgroup bfloat Ws[2][BN][W_PAD]; /* 8,704 B (SILVER, 1-barrier DB!) */
    const uint w_row = (uint(sg) >> 1u) * 32u + uint(lane);
    const uint w_half = uint(sg) & 1u;
    const uint w_gn = y_col + w_row;
    const bool w_ok = (w_gn < p.N);
    const uint gpr = p.K >> p.gsh;
    const device uint *wr = w_ok ? (w + ulong(w_gn) * p.wpr) : nullptr;
    const device bfloat *sr = w_ok ? (scales + ulong(w_gn) * gpr) : nullptr;
    const device bfloat *br = w_ok ? (biases + ulong(w_gn) * gpr) : nullptr;

    constexpr auto desc = matmul2d_descriptor(
        16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using a_ext = dextents<int, 2>;
    using a_ten = tensor<device bfloat, a_ext, tensor_inline>;
    using b_ext = extents<int, 32, 16>;
    using b_ten = tensor<threadgroup bfloat, b_ext, tensor_inline>;

    auto ct = op.template get_destination_cooperative_tensor<a_ten, b_ten, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < ct.get_capacity(); ++i) ct[i] = 0.0f;

    if (w_ok) ds41_nax_dec_aff_16_bf(wr, sr, br, w_half, p.bits, p.gsh, &Ws[0][w_row][w_half * 16u]);
    else {
        threadgroup uint *zu = reinterpret_cast<threadgroup uint *>(&Ws[0][w_row][w_half * 16u]);
        for (uint z = 0u; z < 8u; ++z) zu[z] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint steps = p.K >> 5u;
    const device bfloat *xb = x + ulong(y_row) * ulong(p.K);
    for (uint st = 0u; st < steps; ++st) {
        uint cur = st & 1u, nxt = cur ^ 1u;
        if (st + 1u < steps) {
            uint b16 = (st + 1u) * 2u + w_half;
            if (w_ok) ds41_nax_dec_aff_16_bf(wr, sr, br, b16, p.bits, p.gsh, &Ws[nxt][w_row][w_half * 16u]);
            else {
                threadgroup uint *zu = reinterpret_cast<threadgroup uint *>(&Ws[nxt][w_row][w_half * 16u]);
                for (uint z = 0u; z < 8u; ++z) zu[z] = 0u;
            }
        }
        a_ten tA(const_cast<device bfloat *>(xb + st * uint(BK)), a_ext(32, int(tgp_bm)), array<int, 2>{1, int(p.K)});
        b_ten tB(&Ws[cur][uint(sg) * 16u][0], b_ext(), array<int, 2>{1, W_PAD});
        op.run(tA, tB, ct);
        if (st + 1u < steps) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const short2 sc = ds41_nax_frag_coord(uint(lane));
    const uint fm = uint(sc.y), fn = uint(sc.x);
    const uint rm0 = y_row + fm, rm1 = rm0 + 8u;
    const bool vr0 = (fm < tgp_bm), vr1 = (fm + 8u < tgp_bm);
    const uint col_sg = y_col + uint(sg) * 16u;
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 4u; ++c) {
        uint gn = col_sg + fn + c;
        if (gn < p.N) {
            if (vr0) out[ulong(rm0) * p.N + gn] = ct[c];
            if (vr1) out[ulong(rm1) * p.N + gn] = ct[4u + c];
        }
    }
}

/* BM=64, BN=64, BK=32 (4 SGs = 128t, 1-barrier DB 8,704 B SILVER, for prefill affine!) */
kernel void be_m5_ds41_aff_bf16_nax_bm64(
    const device bfloat *x [[buffer(0)]],
    const device uint *w [[buffer(1)]],
    const device bfloat *scales [[buffer(2)]],
    const device bfloat *biases [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant Ds41NaxAffP &p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    constexpr int BM = 64, BN = 64, BK = 32, W_PAD = 34;
    const uint y_col = tgid.x * uint(BN);
    const uint y_row = tgid.y * uint(BM);
    if (y_col >= p.N || y_row >= p.M) return;
    const uint tgp_bm = min(uint(BM), p.M - y_row);

    alignas(16) threadgroup bfloat Ws[2][BN][W_PAD]; /* 8,704 B (SILVER, 1-barrier DB!) */
    const uint w_row = (uint(sg) >> 1u) * 32u + uint(lane);
    const uint w_half = uint(sg) & 1u;
    const uint w_gn = y_col + w_row;
    const bool w_ok = (w_gn < p.N);
    const uint gpr = p.K >> p.gsh;
    const device uint *wr = w_ok ? (w + ulong(w_gn) * p.wpr) : nullptr;
    const device bfloat *sr = w_ok ? (scales + ulong(w_gn) * gpr) : nullptr;
    const device bfloat *br = w_ok ? (biases + ulong(w_gn) * gpr) : nullptr;

    const uint sm = uint(sg) * 16u;
    const bool sg_act = (sm < tgp_bm);
    const uint sg_rows = sg_act ? min(16u, tgp_bm - sm) : 0u;

    constexpr auto desc = matmul2d_descriptor(
        16, 64, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using a_ext = dextents<int, 2>;
    using a_ten = tensor<device bfloat, a_ext, tensor_inline>;
    using b_ext = extents<int, 32, 64>;
    using b_ten = tensor<threadgroup bfloat, b_ext, tensor_inline>;

    auto ct = op.template get_destination_cooperative_tensor<a_ten, b_ten, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < ct.get_capacity(); ++i) ct[i] = 0.0f;

    if (w_ok) ds41_nax_dec_aff_16_bf(wr, sr, br, w_half, p.bits, p.gsh, &Ws[0][w_row][w_half * 16u]);
    else {
        threadgroup uint *zu = reinterpret_cast<threadgroup uint *>(&Ws[0][w_row][w_half * 16u]);
        for (uint z = 0u; z < 8u; ++z) zu[z] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint steps = p.K >> 5u;
    const device bfloat *xb = x + ulong(y_row + sm) * ulong(p.K);
    for (uint st = 0u; st < steps; ++st) {
        uint cur = st & 1u, nxt = cur ^ 1u;
        if (st + 1u < steps) {
            uint b16 = (st + 1u) * 2u + w_half;
            if (w_ok) ds41_nax_dec_aff_16_bf(wr, sr, br, b16, p.bits, p.gsh, &Ws[nxt][w_row][w_half * 16u]);
            else {
                threadgroup uint *zu = reinterpret_cast<threadgroup uint *>(&Ws[nxt][w_row][w_half * 16u]);
                for (uint z = 0u; z < 8u; ++z) zu[z] = 0u;
            }
        }
        if (sg_act) {
            a_ten tA(const_cast<device bfloat *>(xb + st * uint(BK)), a_ext(32, int(sg_rows)), array<int, 2>{1, int(p.K)});
            b_ten tB(&Ws[cur][0][0], b_ext(), array<int, 2>{1, W_PAD});
            op.run(tA, tB, ct);
        }
        if (st + 1u < steps) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!sg_act) return;
    const short2 sc = ds41_nax_frag_coord(uint(lane));
    const uint fm = uint(sc.y), fn = uint(sc.x);
    const uint rm0 = y_row + sm + fm, rm1 = rm0 + 8u;
    const bool vr0 = (fm < sg_rows), vr1 = (fm + 8u < sg_rows);
    #pragma clang loop unroll(full)
    for (uint nt = 0u; nt < 4u; ++nt) {
        uint cn_base = y_col + nt * 16u + fn;
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            uint gn = cn_base + c;
            if (gn < p.N) {
                if (vr0) out[ulong(rm0) * p.N + gn] = ct[nt * 8u + c];
                if (vr1) out[ulong(rm1) * p.N + gn] = ct[nt * 8u + 4u + c];
            }
        }
    }
}

/* ============================================================================
 * 5. 1-Dispatch Fused BF16 NAX Router + SqrtSoftplus + Bias + Top-K (9,792 B SILVER!)
 *    Grid: [ceil_div(M, 16), 1, 1], Group: [128, 1, 1] (4 SGs x 16 experts = 64 experts/chunk)
 *    Direct device x_bf16 & w_bf16 -> ZERO intermediate logit DRAM, ZERO K-loop barriers!
 * ============================================================================ */

struct Ds41NaxRouterP {
    uint M; uint E; uint K; uint topk;
    uint norm_topk; float scale; uint pad0; uint pad1;
};

/* M=4..16 Zero-TG Direct Device BF16 NAX Router Part (24 TGs x 32t for E=384, 0 B TG, 0 barriers!) */
kernel void be_m5_ds41_router_part_nax(
    const device bfloat *x_bf [[buffer(0)]],
    const device bfloat *w_bf [[buffer(1)]],
    const device float *bias [[buffer(2)]],
    device float *rt_val [[buffer(3)]],
    device float *rt_sc [[buffer(4)]],
    constant Ds41NaxRouterP &p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    const uint e0 = tgid * 16u;
    if (e0 >= p.E || p.M == 0u) return;
    const uint tgp_bm = min(16u, p.M);
    const uint valid_e = min(16u, p.E - e0);

    constexpr auto desc = matmul2d_descriptor(
        16, 16, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using a_ext = dextents<int, 2>;
    using a_ten = tensor<device bfloat, a_ext, tensor_inline>;

    auto ct = op.template get_destination_cooperative_tensor<a_ten, a_ten, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < ct.get_capacity(); ++i) ct[i] = 0.0f;

    const device bfloat *wb = w_bf + ulong(e0) * ulong(p.K);
    const uint steps64 = p.K >> 6u;
    for (uint st = 0u; st < steps64; ++st) {
        uint gk = st * 64u;
        a_ten tA(const_cast<device bfloat *>(x_bf + gk), a_ext(64, int(tgp_bm)), array<int, 2>{1, int(p.K)});
        a_ten tB(const_cast<device bfloat *>(wb + gk), a_ext(64, int(valid_e)), array<int, 2>{1, int(p.K)});
        op.run(tA, tB, ct);
    }

    const short2 sc = ds41_nax_frag_coord(uint(lane));
    const uint fm = uint(sc.y), fn = uint(sc.x);
    const bool vr0 = (fm < tgp_bm), vr1 = (fm + 8u < tgp_bm);
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 4u; ++c) {
        uint ge = e0 + fn + c;
        if (ge < p.E) {
            float be = bias[ge];
            bool ok_b = isfinite(be);
            if (vr0) {
                float lg0 = ct[c];
                float v0 = (ok_b && isfinite(lg0)) ? ds41_nax_sqrtsoftplus(lg0) : NAN;
                ulong off0 = ulong(fm) * p.E + ge;
                rt_val[off0] = v0; rt_sc[off0] = v0 + be;
            }
            if (vr1) {
                float lg1 = ct[4u + c];
                float v1 = (ok_b && isfinite(lg1)) ? ds41_nax_sqrtsoftplus(lg1) : NAN;
                ulong off1 = ulong(fm + 8u) * p.E + ge;
                rt_val[off1] = v1; rt_sc[off1] = v1 + be;
            }
        }
    }
}

kernel void be_m5_ds41_router_fused_topk_nax(
    const device bfloat *x_bf [[buffer(0)]],
    const device bfloat *w_bf [[buffer(1)]],
    const device float *bias [[buffer(2)]],
    device int *ids [[buffer(3)]],
    device float *weights [[buffer(4)]],
    constant Ds41NaxRouterP &p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    const uint row0 = tgid * 16u;
    if (row0 >= p.M) return;
    const uint tgp_bm = min(16u, p.M - row0);
    const uint tid = uint(sg) * 32u + uint(lane);

    alignas(16) threadgroup float chunk_val[16][64]; /* 4,096 B */
    alignas(16) threadgroup float chunk_sc[16][64];  /* 4,096 B -> 8,192 B (GOLD 4 TGs/core!) */

    const uint rr = tid >> 3u; /* 0..15 */
    const uint l8 = tid & 7u;  /* 0..7 */
    /* Per-row running Top-K in registers on l8 == 0 (0 B TG, 0 B alloca, 0 WAR races!) */
    float ts0 = -INFINITY, ts1 = -INFINITY, ts2 = -INFINITY, ts3 = -INFINITY;
    float ts4 = -INFINITY, ts5 = -INFINITY, ts6 = -INFINITY, ts7 = -INFINITY;
    float tv0 = 0.0f, tv1 = 0.0f, tv2 = 0.0f, tv3 = 0.0f, tv4 = 0.0f, tv5 = 0.0f, tv6 = 0.0f, tv7 = 0.0f;
    int   ti0 = -1, ti1 = -1, ti2 = -1, ti3 = -1, ti4 = -1, ti5 = -1, ti6 = -1, ti7 = -1;
    uint  bad_r = 0u;

    constexpr auto desc = matmul2d_descriptor(
        16, 16, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using a_ext = dextents<int, 2>;
    using a_ten = tensor<device bfloat, a_ext, tensor_inline>;

    const short2 sc = ds41_nax_frag_coord(uint(lane));
    const uint fm = uint(sc.y), fn = uint(sc.x);
    const uint steps64 = p.K >> 6u;
    const device bfloat *xb = x_bf + ulong(row0) * ulong(p.K);

    for (uint e0 = 0u; e0 < p.E; e0 += 64u) {
        const uint e_sg = e0 + uint(sg) * 16u;
        const uint valid_e = (e_sg < p.E) ? min(16u, p.E - e_sg) : 0u;
        auto ct = op.template get_destination_cooperative_tensor<a_ten, a_ten, float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < ct.get_capacity(); ++i) ct[i] = 0.0f;

        if (valid_e > 0u) {
            const device bfloat *wb = w_bf + ulong(e_sg) * ulong(p.K);
            for (uint st = 0u; st < steps64; ++st) {
                uint gk = st * 64u;
                a_ten tA(const_cast<device bfloat *>(xb + gk), a_ext(64, int(tgp_bm)), array<int, 2>{1, int(p.K)});
                a_ten tB(const_cast<device bfloat *>(wb + gk), a_ext(64, int(valid_e)), array<int, 2>{1, int(p.K)});
                op.run(tA, tB, ct);
            }
        }

        const uint c_base = uint(sg) * 16u + fn;
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            uint ge = e_sg + fn + c;
            float be = (ge < p.E) ? bias[ge] : 0.0f;
            bool ok_e = (ge < p.E) && isfinite(be);
            float lg0 = ct[c], lg1 = ct[4u + c];
            float v0 = (ok_e && isfinite(lg0)) ? ds41_nax_sqrtsoftplus(lg0) : (ge < p.E ? NAN : 0.0f);
            float v1 = (ok_e && isfinite(lg1)) ? ds41_nax_sqrtsoftplus(lg1) : (ge < p.E ? NAN : 0.0f);
            chunk_val[fm][c_base + c] = v0;
            chunk_sc[fm][c_base + c]  = (ge < p.E) ? (v0 + be) : -INFINITY;
            chunk_val[fm + 8u][c_base + c] = v1;
            chunk_sc[fm + 8u][c_base + c]  = (ge < p.E) ? (v1 + be) : -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* Extract top-K candidates from this 64-expert chunk per row (8 lanes/row, 0 barriers!) */
        if (rr < tgp_bm) {
            for (uint j = 0u; j < 8u; ++j) {
                uint c = l8 * 8u + j;
                if (e0 + c < p.E && !isfinite(chunk_sc[rr][c])) bad_r = 1u;
            }
            for (uint k = 0u; k < p.topk; ++k) {
                float bv = -INFINITY;
                uint bi = 0xffffffffu;
                uint bc = 0u;
                for (uint j = 0u; j < 8u; ++j) {
                    uint c = l8 * 8u + j;
                    float s = chunk_sc[rr][c];
                    uint ge = e0 + c;
                    if (ge < p.E && (s > bv || (s == bv && ge < bi))) { bv = s; bi = ge; bc = c; }
                }
                #define DS_RN_SH(OFF) do { \
                    float ov = simd_shuffle_xor(bv, ushort(OFF)); \
                    uint oi  = simd_shuffle_xor(bi, ushort(OFF)); \
                    uint oc  = simd_shuffle_xor(bc, ushort(OFF)); \
                    if (oi != 0xffffffffu && (bi == 0xffffffffu || ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; bc = oc; } \
                } while (0)
                DS_RN_SH(1); DS_RN_SH(2); DS_RN_SH(4);
                #undef DS_RN_SH
                if (l8 == 0u && bi != 0xffffffffu) {
                    float vs = chunk_val[rr][bc];
                    chunk_sc[rr][bc] = -INFINITY;
                    int idi = int(bi);
                    /* Branchless register insertion into sorted top-8 (0 B alloca!) */
                    #define DS_RN_INS(TS, TV, TI) do { \
                        if ((TI) < 0 || bv > (TS) || (bv == (TS) && idi < (TI))) { \
                            float _os = (TS), _ov = (TV); int _oi = (TI); \
                            (TS) = bv; (TV) = vs; (TI) = idi; \
                            bv = _os; vs = _ov; idi = _oi; \
                        } \
                    } while (0)
                    DS_RN_INS(ts0, tv0, ti0); DS_RN_INS(ts1, tv1, ti1);
                    DS_RN_INS(ts2, tv2, ti2); DS_RN_INS(ts3, tv3, ti3);
                    DS_RN_INS(ts4, tv4, ti4); DS_RN_INS(ts5, tv5, ti5);
                    DS_RN_INS(ts6, tv6, ti6); DS_RN_INS(ts7, tv7, ti7);
                    #undef DS_RN_INS
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (rr < tgp_bm) {
        bad_r |= simd_shuffle_xor(bad_r, ushort(1));
        bad_r |= simd_shuffle_xor(bad_r, ushort(2));
        bad_r |= simd_shuffle_xor(bad_r, ushort(4));
        if (l8 == 0u) {
            float den = 0.0f;
            if (p.topk > 0u) den += tv0;
            if (p.topk > 1u) den += tv1;
            if (p.topk > 2u) den += tv2;
            if (p.topk > 3u) den += tv3;
            if (p.topk > 4u) den += tv4;
            if (p.topk > 5u) den += tv5;
            if (p.topk > 6u) den += tv6;
            if (p.topk > 7u) den += tv7;
            bool ok = (bad_r == 0u);
            float dscale = (p.norm_topk != 0u && p.topk > 1u) ? (den + 1e-20f) : 1.0f;
            ulong base_o = ulong(row0 + rr) * p.topk;
            #define DS_RN_OUT(K, TV, TI) do { \
                if (p.topk > (K)) { \
                    ids[base_o + (K)] = ok ? (TI) : -1; \
                    weights[base_o + (K)] = ok ? (((TV) / dscale) * p.scale) : NAN; \
                } \
            } while (0)
            DS_RN_OUT(0u, tv0, ti0); DS_RN_OUT(1u, tv1, ti1);
            DS_RN_OUT(2u, tv2, ti2); DS_RN_OUT(3u, tv3, ti3);
            DS_RN_OUT(4u, tv4, ti4); DS_RN_OUT(5u, tv5, ti5);
            DS_RN_OUT(6u, tv6, ti6); DS_RN_OUT(7u, tv7, ti7);
            #undef DS_RN_OUT
        }
    }
}

/* ============================================================================
 * 6. M5 NAX INT8 x INT8 -> INT32 JANGT (b2..b6) & JANGH (jh2..jh4) MoE Suite
 *    (a) `bm16`: BM=16, BN=64, BK=64 (2 SGs / 64t, 5,120 B GOLD, ZERO TG barriers!)
 *    (b) `bn128`: BM=64, BN=128, BK=64 (8 SGs / 256t, 10,240 B SILVER, 119 TOPS!)
 *    Direct device x_rot_i8 -> ZERO As TG SRAM, ZERO G_ep SRAM, ZERO clamp!
 * ============================================================================ */

struct Ds41NaxJangMoeP {
    uint N; uint K; uint words; uint experts;
    uint routes; uint codec; uint mult; uint outliers;
    float mean0; float mean1; float inv_std0; float inv_std1;
    uint has_outliers; uint in_div; float swiglu_limit; uint use_in_perm;
};

template <uint CODEC>
inline void ds41_jang_gu_i8_bm16_core(
    const device int8_t *x_rot_i8, const device float *x_row_sc,
    const device uint *w_gate, const device float *sc_gate, const device half *wo_gate,
    const device uint *w_up, const device float *sc_up, const device half *wo_up,
    const device int *offsets, const device float *x_orig,
    const device int *ocol, const device int *in_perm,
    device float *out_inter, constant Ds41NaxJangMoeP &p,
    threadgroup int8_t (*Ws)[32][80],
    uint3 tgid, ushort sg, ushort lane)
{
    const uint y_col = tgid.x * 64u + uint(sg) * 32u;
    if (y_col >= p.N) return;

    Ds41NaxTileInfo ti = ds41_nax_schedule_tile<16>(offsets, int(p.experts), int(p.routes), int(tgid.y), uint(lane));
    if (!ti.ok) return;
    const int y_row = ti.row, expert = ti.expert;
    const short tgp_bm = ti.tgp_bm;

    const uint r_in = uint(lane);
    const bool vr = (y_col + r_in < p.N);
    const ulong exp_off = ulong(expert) * ulong(p.N) * ulong(p.words);
    const device uint *wg = w_gate + exp_off + (vr ? ulong(y_col + r_in) * ulong(p.words) : 0ul);
    const device uint *wu = w_up   + exp_off + (vr ? ulong(y_col + r_in) * ulong(p.words) : 0ul);

    const half2 inv_std_q = half2(half(p.inv_std0 * 55.0f), half(p.inv_std1 * 55.0f));
    const half2 neg_mu_isd_q = half2(half(-p.mean0 * p.inv_std0 * 55.0f), half(-p.mean1 * p.inv_std1 * 55.0f));
    const float inv_q = ds41_nax_jang_inv_q<CODEC>();

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using a_ext = dextents<int, 2>;
    using a_ten = tensor<device int8_t, a_ext, tensor_inline>;
    using b_ext = extents<int, 64, 32>;
    using b_ten = tensor<threadgroup int8_t, b_ext, tensor_inline>;

    auto ct_g = op.template get_destination_cooperative_tensor<a_ten, b_ten, int>();
    auto ct_u = op.template get_destination_cooperative_tensor<a_ten, b_ten, int>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < ct_g.get_capacity(); ++i) { ct_g[i] = 0; ct_u[i] = 0; }

    b_ten tB(&Ws[sg][0][0], b_ext(), array<int, 2>{1, 80});
    const device int8_t *xb = x_rot_i8 + ulong(y_row) * ulong(p.K);
    const int k_ld = int(p.K);
    const uint steps64 = p.K >> 6u;
    threadgroup uint4 *wp4 = reinterpret_cast<threadgroup uint4 *>(&Ws[sg][r_in][0]);

    Ds41NaxI8x32 g_lo = vr ? ds41_nax_decode_32cols_reg_alu<CODEC>(wg, 0u, p.words, p.mult, inv_std_q, neg_mu_isd_q) : Ds41NaxI8x32{uint4(0u), uint4(0u)};
    Ds41NaxI8x32 g_hi = vr ? ds41_nax_decode_32cols_reg_alu<CODEC>(wg, 1u, p.words, p.mult, inv_std_q, neg_mu_isd_q) : Ds41NaxI8x32{uint4(0u), uint4(0u)};
    wp4[0] = g_lo.lo; wp4[1] = g_lo.hi; wp4[2] = g_hi.lo; wp4[3] = g_hi.hi;
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint st = 0u; st < steps64; ++st) {
        a_ten tA(const_cast<device int8_t *>(xb + st * 64u), a_ext(64, int(tgp_bm)), array<int, 2>{1, k_ld});
        op.run(tA, tB, ct_g);
        Ds41NaxI8x32 u_lo = vr ? ds41_nax_decode_32cols_reg_alu<CODEC>(wu, st * 2u, p.words, p.mult, inv_std_q, neg_mu_isd_q) : Ds41NaxI8x32{uint4(0u), uint4(0u)};
        Ds41NaxI8x32 u_hi = vr ? ds41_nax_decode_32cols_reg_alu<CODEC>(wu, st * 2u + 1u, p.words, p.mult, inv_std_q, neg_mu_isd_q) : Ds41NaxI8x32{uint4(0u), uint4(0u)};
        simdgroup_barrier(mem_flags::mem_threadgroup);
        wp4[0] = u_lo.lo; wp4[1] = u_lo.hi; wp4[2] = u_hi.lo; wp4[3] = u_hi.hi;
        simdgroup_barrier(mem_flags::mem_threadgroup);

        op.run(tA, tB, ct_u);
        if (st + 1u < steps64) {
            g_lo = vr ? ds41_nax_decode_32cols_reg_alu<CODEC>(wg, (st + 1u) * 2u, p.words, p.mult, inv_std_q, neg_mu_isd_q) : Ds41NaxI8x32{uint4(0u), uint4(0u)};
            g_hi = vr ? ds41_nax_decode_32cols_reg_alu<CODEC>(wg, (st + 1u) * 2u + 1u, p.words, p.mult, inv_std_q, neg_mu_isd_q) : Ds41NaxI8x32{uint4(0u), uint4(0u)};
            simdgroup_barrier(mem_flags::mem_threadgroup);
            wp4[0] = g_lo.lo; wp4[1] = g_lo.hi; wp4[2] = g_hi.lo; wp4[3] = g_hi.hi;
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const short2 sc = ds41_nax_frag_coord(uint(lane));
    const uint fm = uint(sc.y), fn = uint(sc.x);
    const uint rm0 = uint(y_row) + fm, rm1 = rm0 + 8u;
    const bool vr0 = (int(fm) < int(tgp_bm)), vr1 = (int(fm + 8u) < int(tgp_bm));
    const float rsc0 = vr0 ? (x_row_sc[rm0] * inv_q) : 0.0f;
    const float rsc1 = vr1 ? (x_row_sc[rm1] * inv_q) : 0.0f;
    const device float *scg_e = sc_gate + ulong(expert) * ulong(p.N);
    const device float *scu_e = sc_up   + ulong(expert) * ulong(p.N);
    const device int *oc_e = ocol + ulong(expert) * ulong(p.outliers);
    const uint sr0 = (vr0 && p.has_outliers != 0u) ? ((p.use_in_perm != 0u) ? (uint(in_perm[rm0]) / max(p.in_div, 1u)) : rm0) : 0u;
    const uint sr1 = (vr1 && p.has_outliers != 0u) ? ((p.use_in_perm != 0u) ? (uint(in_perm[rm1]) / max(p.in_div, 1u)) : rm1) : 0u;

    #pragma clang loop unroll(full)
    for (uint nt = 0u; nt < 2u; ++nt) {
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            uint gn = y_col + nt * 16u + fn + c;
            if (gn < p.N) {
                float sg_w = scg_e[gn], su_w = scu_e[gn];
                float g0 = float(ct_g[nt * 8u + c])      * (rsc0 * sg_w);
                float g1 = float(ct_g[nt * 8u + 4u + c]) * (rsc1 * sg_w);
                float u0 = float(ct_u[nt * 8u + c])      * (rsc0 * su_w);
                float u1 = float(ct_u[nt * 8u + 4u + c]) * (rsc1 * su_w);
                if (p.has_outliers != 0u && p.outliers > 0u) {
                    ulong wo_off = (ulong(expert) * ulong(p.N) + gn) * ulong(p.outliers);
                    const device half *wog = wo_gate + wo_off;
                    const device half *wou = wo_up   + wo_off;
                    for (uint o = 0u; o < p.outliers; ++o) {
                        int col = oc_e[o];
                        if (col >= 0 && uint(col) < p.K) {
                            float wgv = float(wog[o]), wuv = float(wou[o]);
                            if (vr0) { float xv = x_orig[ulong(sr0) * p.K + uint(col)]; g0 = fma(xv, wgv, g0); u0 = fma(xv, wuv, u0); }
                            if (vr1) { float xv = x_orig[ulong(sr1) * p.K + uint(col)]; g1 = fma(xv, wgv, g1); u1 = fma(xv, wuv, u1); }
                        }
                    }
                }
                if (vr0) out_inter[ulong(rm0) * ulong(p.N) + gn] = ds41_nax_clamped_swiglu(g0, u0, p.swiglu_limit);
                if (vr1) out_inter[ulong(rm1) * ulong(p.N) + gn] = ds41_nax_clamped_swiglu(g1, u1, p.swiglu_limit);
            }
        }
    }
}

template <uint CODEC>
inline void ds41_jang_dn_i8_bm16_core(
    const device int8_t *x_rot_i8, const device float *x_row_sc,
    const device uint *packed, const device float *scales_f32, const device half *wout,
    const device int *offsets, const device float *x_orig, const device int *ocol,
    device float *out, constant Ds41NaxJangMoeP &p,
    threadgroup int8_t (*Ws)[32][80],
    uint3 tgid, ushort sg, ushort lane)
{
    const uint y_col = tgid.x * 64u + uint(sg) * 32u;
    if (y_col >= p.N) return;

    Ds41NaxTileInfo ti = ds41_nax_schedule_tile<16>(offsets, int(p.experts), int(p.routes), int(tgid.y), uint(lane));
    if (!ti.ok) return;
    const int y_row = ti.row, expert = ti.expert;
    const short tgp_bm = ti.tgp_bm;

    const uint r_in = uint(lane);
    const bool vr = (y_col + r_in < p.N);
    const ulong exp_off = ulong(expert) * ulong(p.N) * ulong(p.words);
    const device uint *wd = packed + exp_off + (vr ? ulong(y_col + r_in) * ulong(p.words) : 0ul);

    const half2 inv_std_q = half2(half(p.inv_std0 * 55.0f), half(p.inv_std1 * 55.0f));
    const half2 neg_mu_isd_q = half2(half(-p.mean0 * p.inv_std0 * 55.0f), half(-p.mean1 * p.inv_std1 * 55.0f));
    const float inv_q = ds41_nax_jang_inv_q<CODEC>();

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using a_ext = dextents<int, 2>;
    using a_ten = tensor<device int8_t, a_ext, tensor_inline>;
    using b_ext = extents<int, 64, 32>;
    using b_ten = tensor<threadgroup int8_t, b_ext, tensor_inline>;

    auto ct = op.template get_destination_cooperative_tensor<a_ten, b_ten, int>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < ct.get_capacity(); ++i) ct[i] = 0;

    b_ten tB(&Ws[sg][0][0], b_ext(), array<int, 2>{1, 80});
    const device int8_t *xb = x_rot_i8 + ulong(y_row) * ulong(p.K);
    const int k_ld = int(p.K);
    const uint steps64 = p.K >> 6u;
    threadgroup uint4 *wp4 = reinterpret_cast<threadgroup uint4 *>(&Ws[sg][r_in][0]);

    Ds41NaxI8x32 d_lo = vr ? ds41_nax_decode_32cols_reg_alu<CODEC>(wd, 0u, p.words, p.mult, inv_std_q, neg_mu_isd_q) : Ds41NaxI8x32{uint4(0u), uint4(0u)};
    Ds41NaxI8x32 d_hi = vr ? ds41_nax_decode_32cols_reg_alu<CODEC>(wd, 1u, p.words, p.mult, inv_std_q, neg_mu_isd_q) : Ds41NaxI8x32{uint4(0u), uint4(0u)};
    wp4[0] = d_lo.lo; wp4[1] = d_lo.hi; wp4[2] = d_hi.lo; wp4[3] = d_hi.hi;
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint st = 0u; st < steps64; ++st) {
        a_ten tA(const_cast<device int8_t *>(xb + st * 64u), a_ext(64, int(tgp_bm)), array<int, 2>{1, k_ld});
        op.run(tA, tB, ct);
        if (st + 1u < steps64) {
            d_lo = vr ? ds41_nax_decode_32cols_reg_alu<CODEC>(wd, (st + 1u) * 2u, p.words, p.mult, inv_std_q, neg_mu_isd_q) : Ds41NaxI8x32{uint4(0u), uint4(0u)};
            d_hi = vr ? ds41_nax_decode_32cols_reg_alu<CODEC>(wd, (st + 1u) * 2u + 1u, p.words, p.mult, inv_std_q, neg_mu_isd_q) : Ds41NaxI8x32{uint4(0u), uint4(0u)};
            simdgroup_barrier(mem_flags::mem_threadgroup);
            wp4[0] = d_lo.lo; wp4[1] = d_lo.hi; wp4[2] = d_hi.lo; wp4[3] = d_hi.hi;
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const short2 sc = ds41_nax_frag_coord(uint(lane));
    const uint fm = uint(sc.y), fn = uint(sc.x);
    const uint rm0 = uint(y_row) + fm, rm1 = rm0 + 8u;
    const bool vr0 = (int(fm) < int(tgp_bm)), vr1 = (int(fm + 8u) < int(tgp_bm));
    const float rsc0 = vr0 ? (x_row_sc[rm0] * inv_q) : 0.0f;
    const float rsc1 = vr1 ? (x_row_sc[rm1] * inv_q) : 0.0f;
    const device float *sc_e = scales_f32 + ulong(expert) * ulong(p.N);
    const device int *oc_e = ocol + ulong(expert) * ulong(p.outliers);

    #pragma clang loop unroll(full)
    for (uint nt = 0u; nt < 2u; ++nt) {
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            uint gn = y_col + nt * 16u + fn + c;
            if (gn < p.N) {
                float sc_w = sc_e[gn];
                float v0 = float(ct[nt * 8u + c])      * (rsc0 * sc_w);
                float v1 = float(ct[nt * 8u + 4u + c]) * (rsc1 * sc_w);
                if (p.has_outliers != 0u && p.outliers > 0u) {
                    const device half *wo = wout + (ulong(expert) * ulong(p.N) + gn) * ulong(p.outliers);
                    for (uint o = 0u; o < p.outliers; ++o) {
                        int col = oc_e[o];
                        if (col >= 0 && uint(col) < p.K) {
                            float wv = float(wo[o]);
                            if (vr0) v0 = fma(x_orig[ulong(rm0) * p.K + uint(col)], wv, v0);
                            if (vr1) v1 = fma(x_orig[ulong(rm1) * p.K + uint(col)], wv, v1);
                        }
                    }
                }
                if (vr0) out[ulong(rm0) * ulong(p.N) + gn] = v0;
                if (vr1) out[ulong(rm1) * ulong(p.N) + gn] = v1;
            }
        }
    }
}

/* 8-SG (256t) BM=64, BN=128, BK=64 INT8xINT8->INT32 NAX MoE (15,360 B, 0 BC, 8KB L1-const LUT + Reg-Prefetch + Hoisted x_rot_q8!) */
template <uint CODEC>
inline void ds41_jang_gu_i8_bn128_core(
    const device int8_t *x_rot_i8, const device float *x_row_sc,
    const device uint *w_gate, const device float *sc_gate, const device half *wo_gate,
    const device uint *w_up, const device float *sc_up, const device half *wo_up,
    const device int *offsets, const device float *x_orig,
    const device int *ocol, const device int *in_perm,
    device float *out_inter, constant Ds41NaxJangMoeP &p,
    constant ushort *jt_lut,
    threadgroup int8_t (*As)[80], threadgroup int8_t (*Ws)[80],
    uint3 tgid, ushort sg, ushort lane)
{
    const uint y_col = tgid.x * 128u;
    if (y_col >= p.N) return;

    Ds41NaxTileInfo ti = ds41_nax_schedule_tile<64>(offsets, int(p.experts), int(p.routes), int(tgid.y), uint(lane));
    if (!ti.ok) return;
    const int y_row = ti.row, expert = ti.expert;
    const short tgp_bm = ti.tgp_bm;

    /* 8 SGs (256t): sg_m = sg>>1 (0..3 -> 4x16=64 rows), sg_n = sg&1 (0..1 -> 2x64=128 cols) */
    const uint sg_m = uint(sg) >> 1u;
    const uint sg_n = uint(sg) & 1u;
    const uint w_row = sg_m * 32u + uint(lane);
    const uint w_half = sg_n;
    const bool vr = (y_col + w_row < p.N);
    const ulong exp_off = ulong(expert) * ulong(p.N) * ulong(p.words);
    const device uint *wg = w_gate + exp_off + (vr ? ulong(y_col + w_row) * ulong(p.words) : 0ul);
    const device uint *wu = w_up   + exp_off + (vr ? ulong(y_col + w_row) * ulong(p.words) : 0ul);

    const uint a_row = uint(sg) * 8u + (uint(lane) >> 2u); /* 0..63 */
    const uint a_c4  = uint(lane) & 3u;                    /* 0..3 -> 16B coalesced uint4/thread! */
    const bool a_ok  = (int(a_row) < int(tgp_bm));
    const uint a_src_row = a_ok
        ? ((p.use_in_perm == 2u) ? (uint(in_perm[y_row + int(a_row)]) / max(p.in_div, 1u)) : uint(y_row + int(a_row)))
        : 0u;
    const device uint4 *xa4 = a_ok ? reinterpret_cast<const device uint4 *>(x_rot_i8 + ulong(a_src_row) * ulong(p.K)) : nullptr;
    threadgroup uint4 *as_dst = reinterpret_cast<threadgroup uint4 *>(&As[a_row][a_c4 * 16u]);
    threadgroup uint4 *wp4 = reinterpret_cast<threadgroup uint4 *>(&Ws[w_row][w_half * 32u]);

    const half2 inv_std_q = half2(half(p.inv_std0 * 55.0f), half(p.inv_std1 * 55.0f));
    const half2 neg_mu_isd_q = half2(half(-p.mean0 * p.inv_std0 * 55.0f), half(-p.mean1 * p.inv_std1 * 55.0f));
    const float inv_q = ds41_nax_jang_inv_q<CODEC>();

    const uint sm = sg_m * 16u;
    const bool sg_act = (int(sm) < int(tgp_bm));
    const uint sg_rows = sg_act ? uint(min(16, int(tgp_bm) - int(sm))) : 0u;

    /* TG-to-TG relaxed=false NAX: 0 BC on BOTH As[64][80] & Ws[128][80], L1 const LUT + Reg-Prefetch! */
    constexpr auto desc = matmul2d_descriptor(
        16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using a_ext = extents<int, 64, 16>;
    using a_ten = tensor<threadgroup int8_t, a_ext, tensor_inline>;
    using b_ext = extents<int, 64, 64>;
    using b_ten = tensor<threadgroup int8_t, b_ext, tensor_inline>;

    auto ct_g = op.template get_destination_cooperative_tensor<a_ten, b_ten, int>();
    auto ct_u = op.template get_destination_cooperative_tensor<a_ten, b_ten, int>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < ct_g.get_capacity(); ++i) { ct_g[i] = 0; ct_u[i] = 0; }

    a_ten tA(&As[sm][0], a_ext(), array<int, 2>{1, 80});
    b_ten tB(&Ws[sg_n * 64u][0], b_ext(), array<int, 2>{1, 80});
    const uint steps64 = p.K >> 6u;

    *as_dst = a_ok ? xa4[a_c4] : uint4(0u);
    Ds41NaxI8x32 w0 = vr ? ds41_nax_decode_32cols_reg_lut<CODEC>(wg, w_half, p.words, p.mult, inv_std_q, neg_mu_isd_q, jt_lut)
                         : Ds41NaxI8x32{uint4(0u), uint4(0u)};
    wp4[0] = w0.lo; wp4[1] = w0.hi;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint st = 0u; st < steps64; ++st) {
        uint st32 = st * 2u + w_half;
        if (sg_act) op.run(tA, tB, ct_g);
        Ds41NaxI8x32 wu_r = vr ? ds41_nax_decode_32cols_reg_lut<CODEC>(wu, st32, p.words, p.mult, inv_std_q, neg_mu_isd_q, jt_lut)
                               : Ds41NaxI8x32{uint4(0u), uint4(0u)};
        threadgroup_barrier(mem_flags::mem_threadgroup);
        wp4[0] = wu_r.lo; wp4[1] = wu_r.hi;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_act) op.run(tA, tB, ct_u);
        if (st + 1u < steps64) {
            uint4 na = a_ok ? xa4[(st + 1u) * 4u + a_c4] : uint4(0u);
            Ds41NaxI8x32 wg_r = vr ? ds41_nax_decode_32cols_reg_lut<CODEC>(wg, st32 + 2u, p.words, p.mult, inv_std_q, neg_mu_isd_q, jt_lut)
                                   : Ds41NaxI8x32{uint4(0u), uint4(0u)};
            threadgroup_barrier(mem_flags::mem_threadgroup);
            *as_dst = na;
            wp4[0] = wg_r.lo; wp4[1] = wg_r.hi;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (!sg_act) return;
    const short2 sc = ds41_nax_frag_coord(uint(lane));
    const uint fm = uint(sc.y), fn = uint(sc.x);
    const uint rm0 = uint(y_row) + sm + fm, rm1 = rm0 + 8u;
    const bool vr0 = (fm < sg_rows), vr1 = (fm + 8u < sg_rows);
    const uint sc_i0 = (vr0 && p.use_in_perm == 2u) ? (uint(in_perm[rm0]) / max(p.in_div, 1u)) : rm0;
    const uint sc_i1 = (vr1 && p.use_in_perm == 2u) ? (uint(in_perm[rm1]) / max(p.in_div, 1u)) : rm1;
    const float rsc0 = vr0 ? (x_row_sc[sc_i0] * inv_q) : 0.0f;
    const float rsc1 = vr1 ? (x_row_sc[sc_i1] * inv_q) : 0.0f;
    const device float *scg_e = sc_gate + ulong(expert) * ulong(p.N);
    const device float *scu_e = sc_up   + ulong(expert) * ulong(p.N);
    const device int *oc_e = ocol + ulong(expert) * ulong(p.outliers);
    const uint sr0 = (vr0 && p.has_outliers != 0u) ? ((p.use_in_perm != 0u) ? (uint(in_perm[rm0]) / max(p.in_div, 1u)) : rm0) : 0u;
    const uint sr1 = (vr1 && p.has_outliers != 0u) ? ((p.use_in_perm != 0u) ? (uint(in_perm[rm1]) / max(p.in_div, 1u)) : rm1) : 0u;
    const uint col_sg = y_col + sg_n * 64u;

    #pragma clang loop unroll(full)
    for (uint nt = 0u; nt < 4u; ++nt) {
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            uint gn = col_sg + nt * 16u + fn + c;
            if (gn < p.N) {
                float sg_w = scg_e[gn], su_w = scu_e[gn];
                float g0 = float(ct_g[nt * 8u + c])      * (rsc0 * sg_w);
                float g1 = float(ct_g[nt * 8u + 4u + c]) * (rsc1 * sg_w);
                float u0 = float(ct_u[nt * 8u + c])      * (rsc0 * su_w);
                float u1 = float(ct_u[nt * 8u + 4u + c]) * (rsc1 * su_w);
                if (p.has_outliers != 0u && p.outliers > 0u) {
                    ulong wo_off = (ulong(expert) * ulong(p.N) + gn) * ulong(p.outliers);
                    const device half *wog = wo_gate + wo_off;
                    const device half *wou = wo_up   + wo_off;
                    for (uint o = 0u; o < p.outliers; ++o) {
                        int col = oc_e[o];
                        if (col >= 0 && uint(col) < p.K) {
                            float wgv = float(wog[o]), wuv = float(wou[o]);
                            if (vr0) { float xv = x_orig[ulong(sr0) * p.K + uint(col)]; g0 = fma(xv, wgv, g0); u0 = fma(xv, wuv, u0); }
                            if (vr1) { float xv = x_orig[ulong(sr1) * p.K + uint(col)]; g1 = fma(xv, wgv, g1); u1 = fma(xv, wuv, u1); }
                        }
                    }
                }
                if (vr0) out_inter[ulong(rm0) * ulong(p.N) + gn] = ds41_nax_clamped_swiglu(g0, u0, p.swiglu_limit);
                if (vr1) out_inter[ulong(rm1) * ulong(p.N) + gn] = ds41_nax_clamped_swiglu(g1, u1, p.swiglu_limit);
            }
        }
    }
}

template <uint CODEC>
inline void ds41_jang_dn_i8_bn128_core(
    const device int8_t *x_rot_i8, const device float *x_row_sc,
    const device uint *packed, const device float *scales_f32, const device half *wout,
    const device int *offsets, const device float *x_orig, const device int *ocol,
    device float *out, constant Ds41NaxJangMoeP &p, constant ushort *jt_lut,
    threadgroup int8_t (*Ws)[80],
    uint3 tgid, ushort sg, ushort lane)
{
    const uint y_col = tgid.x * 128u;
    if (y_col >= p.N) return;

    Ds41NaxTileInfo ti = ds41_nax_schedule_tile<64>(offsets, int(p.experts), int(p.routes), int(tgid.y), uint(lane));
    if (!ti.ok) return;
    const int y_row = ti.row, expert = ti.expert;
    const short tgp_bm = ti.tgp_bm;

    const uint sg_m = uint(sg) >> 1u;
    const uint sg_n = uint(sg) & 1u;
    const uint w_row = sg_m * 32u + uint(lane);
    const uint w_half = sg_n;
    const bool vr = (y_col + w_row < p.N);
    const ulong exp_off = ulong(expert) * ulong(p.N) * ulong(p.words);
    const device uint *wd = packed + exp_off + (vr ? ulong(y_col + w_row) * ulong(p.words) : 0ul);

    const half2 inv_std_q = half2(half(p.inv_std0 * 55.0f), half(p.inv_std1 * 55.0f));
    const half2 neg_mu_isd_q = half2(half(-p.mean0 * p.inv_std0 * 55.0f), half(-p.mean1 * p.inv_std1 * 55.0f));
    const float inv_q = ds41_nax_jang_inv_q<CODEC>();

    const uint sm = sg_m * 16u;
    const bool sg_act = (int(sm) < int(tgp_bm));
    const uint sg_rows = sg_act ? uint(min(16, int(tgp_bm) - int(sm))) : 0u;

    /* Direct device tA + Ws[128][80] (10,240 B SILVER, 3 TGs/core -> -13.1 ms faster for Down!) */
    constexpr auto desc = matmul2d_descriptor(
        16, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using a_ext = dextents<int, 2>;
    using a_ten = tensor<device int8_t, a_ext, tensor_inline>;
    using b_ext = extents<int, 64, 64>;
    using b_ten = tensor<threadgroup int8_t, b_ext, tensor_inline>;

    auto ct = op.template get_destination_cooperative_tensor<a_ten, b_ten, int>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < ct.get_capacity(); ++i) ct[i] = 0;

    const device int8_t *xb = x_rot_i8 + ulong(y_row + int(sm)) * ulong(p.K);
    b_ten tB(&Ws[sg_n * 64u][0], b_ext(), array<int, 2>{1, 80});
    const uint steps64 = p.K >> 6u;
    threadgroup uint4 *wp4 = reinterpret_cast<threadgroup uint4 *>(&Ws[w_row][w_half * 32u]);

    Ds41NaxI8x32 w0 = vr ? ds41_nax_decode_32cols_reg_lut<CODEC>(wd, w_half, p.words, p.mult, inv_std_q, neg_mu_isd_q, jt_lut)
                         : Ds41NaxI8x32{uint4(0u), uint4(0u)};
    wp4[0] = w0.lo; wp4[1] = w0.hi;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint st = 0u; st < steps64; ++st) {
        if (sg_act) {
            a_ten tA(const_cast<device int8_t *>(xb + st * 64u), a_ext(64, int(sg_rows)), array<int, 2>{1, int(p.K)});
            op.run(tA, tB, ct);
        }
        if (st + 1u < steps64) {
            Ds41NaxI8x32 wn = vr ? ds41_nax_decode_32cols_reg_lut<CODEC>(wd, (st + 1u) * 2u + w_half, p.words, p.mult, inv_std_q, neg_mu_isd_q, jt_lut)
                                 : Ds41NaxI8x32{uint4(0u), uint4(0u)};
            threadgroup_barrier(mem_flags::mem_threadgroup);
            wp4[0] = wn.lo; wp4[1] = wn.hi;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (!sg_act) return;
    const short2 sc = ds41_nax_frag_coord(uint(lane));
    const uint fm = uint(sc.y), fn = uint(sc.x);
    const uint rm0 = uint(y_row) + sm + fm, rm1 = rm0 + 8u;
    const bool vr0 = (fm < sg_rows), vr1 = (fm + 8u < sg_rows);
    const float rsc0 = vr0 ? (x_row_sc[rm0] * inv_q) : 0.0f;
    const float rsc1 = vr1 ? (x_row_sc[rm1] * inv_q) : 0.0f;
    const device float *sc_e = scales_f32 + ulong(expert) * ulong(p.N);
    const device int *oc_e = ocol + ulong(expert) * ulong(p.outliers);
    const uint col_sg = y_col + sg_n * 64u;

    #pragma clang loop unroll(full)
    for (uint nt = 0u; nt < 4u; ++nt) {
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            uint gn = col_sg + nt * 16u + fn + c;
            if (gn < p.N) {
                float sc_w = sc_e[gn];
                float v0 = float(ct[nt * 8u + c])      * (rsc0 * sc_w);
                float v1 = float(ct[nt * 8u + 4u + c]) * (rsc1 * sc_w);
                if (p.has_outliers != 0u && p.outliers > 0u) {
                    const device half *wo = wout + (ulong(expert) * ulong(p.N) + gn) * ulong(p.outliers);
                    for (uint o = 0u; o < p.outliers; ++o) {
                        int col = oc_e[o];
                        if (col >= 0 && uint(col) < p.K) {
                            float wv = float(wo[o]);
                            if (vr0) v0 = fma(x_orig[ulong(rm0) * p.K + uint(col)], wv, v0);
                            if (vr1) v1 = fma(x_orig[ulong(rm1) * p.K + uint(col)], wv, v1);
                        }
                    }
                }
                if (vr0) out[ulong(rm0) * ulong(p.N) + gn] = v0;
                if (vr1) out[ulong(rm1) * ulong(p.N) + gn] = v1;
            }
        }
    }
}

kernel void be_m5_ds41_jang_gu_i8_bm16_b2(
    const device int8_t *x_rot_i8 [[buffer(0)]], const device float *x_row_sc [[buffer(1)]],
    const device uint *w_gate [[buffer(2)]], const device float *sc_gate [[buffer(3)]], const device half *wo_gate [[buffer(4)]],
    const device uint *w_up [[buffer(5)]], const device float *sc_up [[buffer(6)]], const device half *wo_up [[buffer(7)]],
    const device int *offsets [[buffer(8)]], const device float *x_orig [[buffer(9)]],
    const device int *ocol [[buffer(10)]], const device int *in_perm [[buffer(11)]],
    device float *out_inter [[buffer(12)]], constant Ds41NaxJangMoeP &p [[buffer(13)]],
    uint3 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ alignas(16) threadgroup int8_t Ws[2][32][80]; ds41_jang_gu_i8_bm16_core<2u>(x_rot_i8, x_row_sc, w_gate, sc_gate, wo_gate, w_up, sc_up, wo_up, offsets, x_orig, ocol, in_perm, out_inter, p, Ws, tgid, sg, lane); }

kernel void be_m5_ds41_jang_gu_i8_bm16_b3(
    const device int8_t *x_rot_i8 [[buffer(0)]], const device float *x_row_sc [[buffer(1)]],
    const device uint *w_gate [[buffer(2)]], const device float *sc_gate [[buffer(3)]], const device half *wo_gate [[buffer(4)]],
    const device uint *w_up [[buffer(5)]], const device float *sc_up [[buffer(6)]], const device half *wo_up [[buffer(7)]],
    const device int *offsets [[buffer(8)]], const device float *x_orig [[buffer(9)]],
    const device int *ocol [[buffer(10)]], const device int *in_perm [[buffer(11)]],
    device float *out_inter [[buffer(12)]], constant Ds41NaxJangMoeP &p [[buffer(13)]],
    uint3 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ alignas(16) threadgroup int8_t Ws[2][32][80]; ds41_jang_gu_i8_bm16_core<3u>(x_rot_i8, x_row_sc, w_gate, sc_gate, wo_gate, w_up, sc_up, wo_up, offsets, x_orig, ocol, in_perm, out_inter, p, Ws, tgid, sg, lane); }

kernel void be_m5_ds41_jang_gu_i8_bm16_b4(
    const device int8_t *x_rot_i8 [[buffer(0)]], const device float *x_row_sc [[buffer(1)]],
    const device uint *w_gate [[buffer(2)]], const device float *sc_gate [[buffer(3)]], const device half *wo_gate [[buffer(4)]],
    const device uint *w_up [[buffer(5)]], const device float *sc_up [[buffer(6)]], const device half *wo_up [[buffer(7)]],
    const device int *offsets [[buffer(8)]], const device float *x_orig [[buffer(9)]],
    const device int *ocol [[buffer(10)]], const device int *in_perm [[buffer(11)]],
    device float *out_inter [[buffer(12)]], constant Ds41NaxJangMoeP &p [[buffer(13)]],
    uint3 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ alignas(16) threadgroup int8_t Ws[2][32][80]; ds41_jang_gu_i8_bm16_core<4u>(x_rot_i8, x_row_sc, w_gate, sc_gate, wo_gate, w_up, sc_up, wo_up, offsets, x_orig, ocol, in_perm, out_inter, p, Ws, tgid, sg, lane); }

kernel void be_m5_ds41_jang_gu_i8_bm16_b5(
    const device int8_t *x_rot_i8 [[buffer(0)]], const device float *x_row_sc [[buffer(1)]],
    const device uint *w_gate [[buffer(2)]], const device float *sc_gate [[buffer(3)]], const device half *wo_gate [[buffer(4)]],
    const device uint *w_up [[buffer(5)]], const device float *sc_up [[buffer(6)]], const device half *wo_up [[buffer(7)]],
    const device int *offsets [[buffer(8)]], const device float *x_orig [[buffer(9)]],
    const device int *ocol [[buffer(10)]], const device int *in_perm [[buffer(11)]],
    device float *out_inter [[buffer(12)]], constant Ds41NaxJangMoeP &p [[buffer(13)]],
    uint3 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ alignas(16) threadgroup int8_t Ws[2][32][80]; ds41_jang_gu_i8_bm16_core<5u>(x_rot_i8, x_row_sc, w_gate, sc_gate, wo_gate, w_up, sc_up, wo_up, offsets, x_orig, ocol, in_perm, out_inter, p, Ws, tgid, sg, lane); }

kernel void be_m5_ds41_jang_gu_i8_bm16_b6(
    const device int8_t *x_rot_i8 [[buffer(0)]], const device float *x_row_sc [[buffer(1)]],
    const device uint *w_gate [[buffer(2)]], const device float *sc_gate [[buffer(3)]], const device half *wo_gate [[buffer(4)]],
    const device uint *w_up [[buffer(5)]], const device float *sc_up [[buffer(6)]], const device half *wo_up [[buffer(7)]],
    const device int *offsets [[buffer(8)]], const device float *x_orig [[buffer(9)]],
    const device int *ocol [[buffer(10)]], const device int *in_perm [[buffer(11)]],
    device float *out_inter [[buffer(12)]], constant Ds41NaxJangMoeP &p [[buffer(13)]],
    uint3 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ alignas(16) threadgroup int8_t Ws[2][32][80]; ds41_jang_gu_i8_bm16_core<6u>(x_rot_i8, x_row_sc, w_gate, sc_gate, wo_gate, w_up, sc_up, wo_up, offsets, x_orig, ocol, in_perm, out_inter, p, Ws, tgid, sg, lane); }

kernel void be_m5_ds41_jang_gu_i8_bm16_jh2(
    const device int8_t *x_rot_i8 [[buffer(0)]], const device float *x_row_sc [[buffer(1)]],
    const device uint *w_gate [[buffer(2)]], const device float *sc_gate [[buffer(3)]], const device half *wo_gate [[buffer(4)]],
    const device uint *w_up [[buffer(5)]], const device float *sc_up [[buffer(6)]], const device half *wo_up [[buffer(7)]],
    const device int *offsets [[buffer(8)]], const device float *x_orig [[buffer(9)]],
    const device int *ocol [[buffer(10)]], const device int *in_perm [[buffer(11)]],
    device float *out_inter [[buffer(12)]], constant Ds41NaxJangMoeP &p [[buffer(13)]],
    uint3 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ alignas(16) threadgroup int8_t Ws[2][32][80]; ds41_jang_gu_i8_bm16_core<12u>(x_rot_i8, x_row_sc, w_gate, sc_gate, wo_gate, w_up, sc_up, wo_up, offsets, x_orig, ocol, in_perm, out_inter, p, Ws, tgid, sg, lane); }

kernel void be_m5_ds41_jang_gu_i8_bm16_jh3(
    const device int8_t *x_rot_i8 [[buffer(0)]], const device float *x_row_sc [[buffer(1)]],
    const device uint *w_gate [[buffer(2)]], const device float *sc_gate [[buffer(3)]], const device half *wo_gate [[buffer(4)]],
    const device uint *w_up [[buffer(5)]], const device float *sc_up [[buffer(6)]], const device half *wo_up [[buffer(7)]],
    const device int *offsets [[buffer(8)]], const device float *x_orig [[buffer(9)]],
    const device int *ocol [[buffer(10)]], const device int *in_perm [[buffer(11)]],
    device float *out_inter [[buffer(12)]], constant Ds41NaxJangMoeP &p [[buffer(13)]],
    uint3 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ alignas(16) threadgroup int8_t Ws[2][32][80]; ds41_jang_gu_i8_bm16_core<13u>(x_rot_i8, x_row_sc, w_gate, sc_gate, wo_gate, w_up, sc_up, wo_up, offsets, x_orig, ocol, in_perm, out_inter, p, Ws, tgid, sg, lane); }

kernel void be_m5_ds41_jang_gu_i8_bm16_jh4(
    const device int8_t *x_rot_i8 [[buffer(0)]], const device float *x_row_sc [[buffer(1)]],
    const device uint *w_gate [[buffer(2)]], const device float *sc_gate [[buffer(3)]], const device half *wo_gate [[buffer(4)]],
    const device uint *w_up [[buffer(5)]], const device float *sc_up [[buffer(6)]], const device half *wo_up [[buffer(7)]],
    const device int *offsets [[buffer(8)]], const device float *x_orig [[buffer(9)]],
    const device int *ocol [[buffer(10)]], const device int *in_perm [[buffer(11)]],
    device float *out_inter [[buffer(12)]], constant Ds41NaxJangMoeP &p [[buffer(13)]],
    uint3 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ alignas(16) threadgroup int8_t Ws[2][32][80]; ds41_jang_gu_i8_bm16_core<14u>(x_rot_i8, x_row_sc, w_gate, sc_gate, wo_gate, w_up, sc_up, wo_up, offsets, x_orig, ocol, in_perm, out_inter, p, Ws, tgid, sg, lane); }

kernel void be_m5_ds41_jang_dn_i8_bm16_b2(
    const device int8_t *x_rot_i8 [[buffer(0)]], const device float *x_row_sc [[buffer(1)]],
    const device uint *packed [[buffer(2)]], const device float *scales_f32 [[buffer(3)]], const device half *wout [[buffer(4)]],
    const device int *offsets [[buffer(5)]], const device float *x_orig [[buffer(6)]], const device int *ocol [[buffer(7)]],
    device float *out [[buffer(8)]], constant Ds41NaxJangMoeP &p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ alignas(16) threadgroup int8_t Ws[2][32][80]; ds41_jang_dn_i8_bm16_core<2u>(x_rot_i8, x_row_sc, packed, scales_f32, wout, offsets, x_orig, ocol, out, p, Ws, tgid, sg, lane); }

kernel void be_m5_ds41_jang_dn_i8_bm16_b3(
    const device int8_t *x_rot_i8 [[buffer(0)]], const device float *x_row_sc [[buffer(1)]],
    const device uint *packed [[buffer(2)]], const device float *scales_f32 [[buffer(3)]], const device half *wout [[buffer(4)]],
    const device int *offsets [[buffer(5)]], const device float *x_orig [[buffer(6)]], const device int *ocol [[buffer(7)]],
    device float *out [[buffer(8)]], constant Ds41NaxJangMoeP &p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ alignas(16) threadgroup int8_t Ws[2][32][80]; ds41_jang_dn_i8_bm16_core<3u>(x_rot_i8, x_row_sc, packed, scales_f32, wout, offsets, x_orig, ocol, out, p, Ws, tgid, sg, lane); }

kernel void be_m5_ds41_jang_dn_i8_bm16_b4(
    const device int8_t *x_rot_i8 [[buffer(0)]], const device float *x_row_sc [[buffer(1)]],
    const device uint *packed [[buffer(2)]], const device float *scales_f32 [[buffer(3)]], const device half *wout [[buffer(4)]],
    const device int *offsets [[buffer(5)]], const device float *x_orig [[buffer(6)]], const device int *ocol [[buffer(7)]],
    device float *out [[buffer(8)]], constant Ds41NaxJangMoeP &p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ alignas(16) threadgroup int8_t Ws[2][32][80]; ds41_jang_dn_i8_bm16_core<4u>(x_rot_i8, x_row_sc, packed, scales_f32, wout, offsets, x_orig, ocol, out, p, Ws, tgid, sg, lane); }

kernel void be_m5_ds41_jang_dn_i8_bm16_b5(
    const device int8_t *x_rot_i8 [[buffer(0)]], const device float *x_row_sc [[buffer(1)]],
    const device uint *packed [[buffer(2)]], const device float *scales_f32 [[buffer(3)]], const device half *wout [[buffer(4)]],
    const device int *offsets [[buffer(5)]], const device float *x_orig [[buffer(6)]], const device int *ocol [[buffer(7)]],
    device float *out [[buffer(8)]], constant Ds41NaxJangMoeP &p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ alignas(16) threadgroup int8_t Ws[2][32][80]; ds41_jang_dn_i8_bm16_core<5u>(x_rot_i8, x_row_sc, packed, scales_f32, wout, offsets, x_orig, ocol, out, p, Ws, tgid, sg, lane); }

kernel void be_m5_ds41_jang_dn_i8_bm16_b6(
    const device int8_t *x_rot_i8 [[buffer(0)]], const device float *x_row_sc [[buffer(1)]],
    const device uint *packed [[buffer(2)]], const device float *scales_f32 [[buffer(3)]], const device half *wout [[buffer(4)]],
    const device int *offsets [[buffer(5)]], const device float *x_orig [[buffer(6)]], const device int *ocol [[buffer(7)]],
    device float *out [[buffer(8)]], constant Ds41NaxJangMoeP &p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ alignas(16) threadgroup int8_t Ws[2][32][80]; ds41_jang_dn_i8_bm16_core<6u>(x_rot_i8, x_row_sc, packed, scales_f32, wout, offsets, x_orig, ocol, out, p, Ws, tgid, sg, lane); }

kernel void be_m5_ds41_jang_dn_i8_bm16_jh2(
    const device int8_t *x_rot_i8 [[buffer(0)]], const device float *x_row_sc [[buffer(1)]],
    const device uint *packed [[buffer(2)]], const device float *scales_f32 [[buffer(3)]], const device half *wout [[buffer(4)]],
    const device int *offsets [[buffer(5)]], const device float *x_orig [[buffer(6)]], const device int *ocol [[buffer(7)]],
    device float *out [[buffer(8)]], constant Ds41NaxJangMoeP &p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ alignas(16) threadgroup int8_t Ws[2][32][80]; ds41_jang_dn_i8_bm16_core<12u>(x_rot_i8, x_row_sc, packed, scales_f32, wout, offsets, x_orig, ocol, out, p, Ws, tgid, sg, lane); }

kernel void be_m5_ds41_jang_dn_i8_bm16_jh3(
    const device int8_t *x_rot_i8 [[buffer(0)]], const device float *x_row_sc [[buffer(1)]],
    const device uint *packed [[buffer(2)]], const device float *scales_f32 [[buffer(3)]], const device half *wout [[buffer(4)]],
    const device int *offsets [[buffer(5)]], const device float *x_orig [[buffer(6)]], const device int *ocol [[buffer(7)]],
    device float *out [[buffer(8)]], constant Ds41NaxJangMoeP &p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ alignas(16) threadgroup int8_t Ws[2][32][80]; ds41_jang_dn_i8_bm16_core<13u>(x_rot_i8, x_row_sc, packed, scales_f32, wout, offsets, x_orig, ocol, out, p, Ws, tgid, sg, lane); }

kernel void be_m5_ds41_jang_dn_i8_bm16_jh4(
    const device int8_t *x_rot_i8 [[buffer(0)]], const device float *x_row_sc [[buffer(1)]],
    const device uint *packed [[buffer(2)]], const device float *scales_f32 [[buffer(3)]], const device half *wout [[buffer(4)]],
    const device int *offsets [[buffer(5)]], const device float *x_orig [[buffer(6)]], const device int *ocol [[buffer(7)]],
    device float *out [[buffer(8)]], constant Ds41NaxJangMoeP &p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ alignas(16) threadgroup int8_t Ws[2][32][80]; ds41_jang_dn_i8_bm16_core<14u>(x_rot_i8, x_row_sc, packed, scales_f32, wout, offsets, x_orig, ocol, out, p, Ws, tgid, sg, lane); }

kernel void be_m5_ds41_jang_gu_i8_bn128_b2(
    const device int8_t *x_rot_i8 [[buffer(0)]], const device float *x_row_sc [[buffer(1)]],
    const device uint *w_gate [[buffer(2)]], const device float *sc_gate [[buffer(3)]], const device half *wo_gate [[buffer(4)]],
    const device uint *w_up [[buffer(5)]], const device float *sc_up [[buffer(6)]], const device half *wo_up [[buffer(7)]],
    const device int *offsets [[buffer(8)]], const device float *x_orig [[buffer(9)]],
    const device int *ocol [[buffer(10)]], const device int *in_perm [[buffer(11)]],
    device float *out_inter [[buffer(12)]], constant Ds41NaxJangMoeP &p [[buffer(13)]], constant ushort *jt_lut [[buffer(14)]],
    uint3 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ alignas(16) threadgroup int8_t As[64][80]; alignas(16) threadgroup int8_t Ws[128][80]; ds41_jang_gu_i8_bn128_core<2u>(x_rot_i8, x_row_sc, w_gate, sc_gate, wo_gate, w_up, sc_up, wo_up, offsets, x_orig, ocol, in_perm, out_inter, p, jt_lut, As, Ws, tgid, sg, lane); }

kernel void be_m5_ds41_jang_gu_i8_bn128_b3(
    const device int8_t *x_rot_i8 [[buffer(0)]], const device float *x_row_sc [[buffer(1)]],
    const device uint *w_gate [[buffer(2)]], const device float *sc_gate [[buffer(3)]], const device half *wo_gate [[buffer(4)]],
    const device uint *w_up [[buffer(5)]], const device float *sc_up [[buffer(6)]], const device half *wo_up [[buffer(7)]],
    const device int *offsets [[buffer(8)]], const device float *x_orig [[buffer(9)]],
    const device int *ocol [[buffer(10)]], const device int *in_perm [[buffer(11)]],
    device float *out_inter [[buffer(12)]], constant Ds41NaxJangMoeP &p [[buffer(13)]], constant ushort *jt_lut [[buffer(14)]],
    uint3 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ alignas(16) threadgroup int8_t As[64][80]; alignas(16) threadgroup int8_t Ws[128][80]; ds41_jang_gu_i8_bn128_core<3u>(x_rot_i8, x_row_sc, w_gate, sc_gate, wo_gate, w_up, sc_up, wo_up, offsets, x_orig, ocol, in_perm, out_inter, p, jt_lut, As, Ws, tgid, sg, lane); }

kernel void be_m5_ds41_jang_gu_i8_bn128_b4(
    const device int8_t *x_rot_i8 [[buffer(0)]], const device float *x_row_sc [[buffer(1)]],
    const device uint *w_gate [[buffer(2)]], const device float *sc_gate [[buffer(3)]], const device half *wo_gate [[buffer(4)]],
    const device uint *w_up [[buffer(5)]], const device float *sc_up [[buffer(6)]], const device half *wo_up [[buffer(7)]],
    const device int *offsets [[buffer(8)]], const device float *x_orig [[buffer(9)]],
    const device int *ocol [[buffer(10)]], const device int *in_perm [[buffer(11)]],
    device float *out_inter [[buffer(12)]], constant Ds41NaxJangMoeP &p [[buffer(13)]], constant ushort *jt_lut [[buffer(14)]],
    uint3 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ alignas(16) threadgroup int8_t As[64][80]; alignas(16) threadgroup int8_t Ws[128][80]; ds41_jang_gu_i8_bn128_core<4u>(x_rot_i8, x_row_sc, w_gate, sc_gate, wo_gate, w_up, sc_up, wo_up, offsets, x_orig, ocol, in_perm, out_inter, p, jt_lut, As, Ws, tgid, sg, lane); }

kernel void be_m5_ds41_jang_gu_i8_bn128_b5(
    const device int8_t *x_rot_i8 [[buffer(0)]], const device float *x_row_sc [[buffer(1)]],
    const device uint *w_gate [[buffer(2)]], const device float *sc_gate [[buffer(3)]], const device half *wo_gate [[buffer(4)]],
    const device uint *w_up [[buffer(5)]], const device float *sc_up [[buffer(6)]], const device half *wo_up [[buffer(7)]],
    const device int *offsets [[buffer(8)]], const device float *x_orig [[buffer(9)]],
    const device int *ocol [[buffer(10)]], const device int *in_perm [[buffer(11)]],
    device float *out_inter [[buffer(12)]], constant Ds41NaxJangMoeP &p [[buffer(13)]], constant ushort *jt_lut [[buffer(14)]],
    uint3 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ alignas(16) threadgroup int8_t As[64][80]; alignas(16) threadgroup int8_t Ws[128][80]; ds41_jang_gu_i8_bn128_core<5u>(x_rot_i8, x_row_sc, w_gate, sc_gate, wo_gate, w_up, sc_up, wo_up, offsets, x_orig, ocol, in_perm, out_inter, p, jt_lut, As, Ws, tgid, sg, lane); }

kernel void be_m5_ds41_jang_gu_i8_bn128_b6(
    const device int8_t *x_rot_i8 [[buffer(0)]], const device float *x_row_sc [[buffer(1)]],
    const device uint *w_gate [[buffer(2)]], const device float *sc_gate [[buffer(3)]], const device half *wo_gate [[buffer(4)]],
    const device uint *w_up [[buffer(5)]], const device float *sc_up [[buffer(6)]], const device half *wo_up [[buffer(7)]],
    const device int *offsets [[buffer(8)]], const device float *x_orig [[buffer(9)]],
    const device int *ocol [[buffer(10)]], const device int *in_perm [[buffer(11)]],
    device float *out_inter [[buffer(12)]], constant Ds41NaxJangMoeP &p [[buffer(13)]], constant ushort *jt_lut [[buffer(14)]],
    uint3 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ alignas(16) threadgroup int8_t As[64][80]; alignas(16) threadgroup int8_t Ws[128][80]; ds41_jang_gu_i8_bn128_core<6u>(x_rot_i8, x_row_sc, w_gate, sc_gate, wo_gate, w_up, sc_up, wo_up, offsets, x_orig, ocol, in_perm, out_inter, p, jt_lut, As, Ws, tgid, sg, lane); }

kernel void be_m5_ds41_jang_gu_i8_bn128_jh2(
    const device int8_t *x_rot_i8 [[buffer(0)]], const device float *x_row_sc [[buffer(1)]],
    const device uint *w_gate [[buffer(2)]], const device float *sc_gate [[buffer(3)]], const device half *wo_gate [[buffer(4)]],
    const device uint *w_up [[buffer(5)]], const device float *sc_up [[buffer(6)]], const device half *wo_up [[buffer(7)]],
    const device int *offsets [[buffer(8)]], const device float *x_orig [[buffer(9)]],
    const device int *ocol [[buffer(10)]], const device int *in_perm [[buffer(11)]],
    device float *out_inter [[buffer(12)]], constant Ds41NaxJangMoeP &p [[buffer(13)]], constant ushort *jt_lut [[buffer(14)]],
    uint3 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ alignas(16) threadgroup int8_t As[64][80]; alignas(16) threadgroup int8_t Ws[128][80]; ds41_jang_gu_i8_bn128_core<12u>(x_rot_i8, x_row_sc, w_gate, sc_gate, wo_gate, w_up, sc_up, wo_up, offsets, x_orig, ocol, in_perm, out_inter, p, jt_lut, As, Ws, tgid, sg, lane); }

kernel void be_m5_ds41_jang_gu_i8_bn128_jh3(
    const device int8_t *x_rot_i8 [[buffer(0)]], const device float *x_row_sc [[buffer(1)]],
    const device uint *w_gate [[buffer(2)]], const device float *sc_gate [[buffer(3)]], const device half *wo_gate [[buffer(4)]],
    const device uint *w_up [[buffer(5)]], const device float *sc_up [[buffer(6)]], const device half *wo_up [[buffer(7)]],
    const device int *offsets [[buffer(8)]], const device float *x_orig [[buffer(9)]],
    const device int *ocol [[buffer(10)]], const device int *in_perm [[buffer(11)]],
    device float *out_inter [[buffer(12)]], constant Ds41NaxJangMoeP &p [[buffer(13)]], constant ushort *jt_lut [[buffer(14)]],
    uint3 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ alignas(16) threadgroup int8_t As[64][80]; alignas(16) threadgroup int8_t Ws[128][80]; ds41_jang_gu_i8_bn128_core<13u>(x_rot_i8, x_row_sc, w_gate, sc_gate, wo_gate, w_up, sc_up, wo_up, offsets, x_orig, ocol, in_perm, out_inter, p, jt_lut, As, Ws, tgid, sg, lane); }

kernel void be_m5_ds41_jang_gu_i8_bn128_jh4(
    const device int8_t *x_rot_i8 [[buffer(0)]], const device float *x_row_sc [[buffer(1)]],
    const device uint *w_gate [[buffer(2)]], const device float *sc_gate [[buffer(3)]], const device half *wo_gate [[buffer(4)]],
    const device uint *w_up [[buffer(5)]], const device float *sc_up [[buffer(6)]], const device half *wo_up [[buffer(7)]],
    const device int *offsets [[buffer(8)]], const device float *x_orig [[buffer(9)]],
    const device int *ocol [[buffer(10)]], const device int *in_perm [[buffer(11)]],
    device float *out_inter [[buffer(12)]], constant Ds41NaxJangMoeP &p [[buffer(13)]], constant ushort *jt_lut [[buffer(14)]],
    uint3 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ alignas(16) threadgroup int8_t As[64][80]; alignas(16) threadgroup int8_t Ws[128][80]; ds41_jang_gu_i8_bn128_core<14u>(x_rot_i8, x_row_sc, w_gate, sc_gate, wo_gate, w_up, sc_up, wo_up, offsets, x_orig, ocol, in_perm, out_inter, p, jt_lut, As, Ws, tgid, sg, lane); }

kernel void be_m5_ds41_jang_dn_i8_bn128_b2(
    const device int8_t *x_rot_i8 [[buffer(0)]], const device float *x_row_sc [[buffer(1)]],
    const device uint *packed [[buffer(2)]], const device float *scales_f32 [[buffer(3)]], const device half *wout [[buffer(4)]],
    const device int *offsets [[buffer(5)]], const device float *x_orig [[buffer(6)]], const device int *ocol [[buffer(7)]],
    device float *out [[buffer(8)]], constant Ds41NaxJangMoeP &p [[buffer(9)]], constant ushort *jt_lut [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ alignas(16) threadgroup int8_t Ws[128][80]; ds41_jang_dn_i8_bn128_core<2u>(x_rot_i8, x_row_sc, packed, scales_f32, wout, offsets, x_orig, ocol, out, p, jt_lut, Ws, tgid, sg, lane); }

kernel void be_m5_ds41_jang_dn_i8_bn128_b3(
    const device int8_t *x_rot_i8 [[buffer(0)]], const device float *x_row_sc [[buffer(1)]],
    const device uint *packed [[buffer(2)]], const device float *scales_f32 [[buffer(3)]], const device half *wout [[buffer(4)]],
    const device int *offsets [[buffer(5)]], const device float *x_orig [[buffer(6)]], const device int *ocol [[buffer(7)]],
    device float *out [[buffer(8)]], constant Ds41NaxJangMoeP &p [[buffer(9)]], constant ushort *jt_lut [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ alignas(16) threadgroup int8_t Ws[128][80]; ds41_jang_dn_i8_bn128_core<3u>(x_rot_i8, x_row_sc, packed, scales_f32, wout, offsets, x_orig, ocol, out, p, jt_lut, Ws, tgid, sg, lane); }

kernel void be_m5_ds41_jang_dn_i8_bn128_b4(
    const device int8_t *x_rot_i8 [[buffer(0)]], const device float *x_row_sc [[buffer(1)]],
    const device uint *packed [[buffer(2)]], const device float *scales_f32 [[buffer(3)]], const device half *wout [[buffer(4)]],
    const device int *offsets [[buffer(5)]], const device float *x_orig [[buffer(6)]], const device int *ocol [[buffer(7)]],
    device float *out [[buffer(8)]], constant Ds41NaxJangMoeP &p [[buffer(9)]], constant ushort *jt_lut [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ alignas(16) threadgroup int8_t Ws[128][80]; ds41_jang_dn_i8_bn128_core<4u>(x_rot_i8, x_row_sc, packed, scales_f32, wout, offsets, x_orig, ocol, out, p, jt_lut, Ws, tgid, sg, lane); }

kernel void be_m5_ds41_jang_dn_i8_bn128_b5(
    const device int8_t *x_rot_i8 [[buffer(0)]], const device float *x_row_sc [[buffer(1)]],
    const device uint *packed [[buffer(2)]], const device float *scales_f32 [[buffer(3)]], const device half *wout [[buffer(4)]],
    const device int *offsets [[buffer(5)]], const device float *x_orig [[buffer(6)]], const device int *ocol [[buffer(7)]],
    device float *out [[buffer(8)]], constant Ds41NaxJangMoeP &p [[buffer(9)]], constant ushort *jt_lut [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ alignas(16) threadgroup int8_t Ws[128][80]; ds41_jang_dn_i8_bn128_core<5u>(x_rot_i8, x_row_sc, packed, scales_f32, wout, offsets, x_orig, ocol, out, p, jt_lut, Ws, tgid, sg, lane); }

kernel void be_m5_ds41_jang_dn_i8_bn128_b6(
    const device int8_t *x_rot_i8 [[buffer(0)]], const device float *x_row_sc [[buffer(1)]],
    const device uint *packed [[buffer(2)]], const device float *scales_f32 [[buffer(3)]], const device half *wout [[buffer(4)]],
    const device int *offsets [[buffer(5)]], const device float *x_orig [[buffer(6)]], const device int *ocol [[buffer(7)]],
    device float *out [[buffer(8)]], constant Ds41NaxJangMoeP &p [[buffer(9)]], constant ushort *jt_lut [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ alignas(16) threadgroup int8_t Ws[128][80]; ds41_jang_dn_i8_bn128_core<6u>(x_rot_i8, x_row_sc, packed, scales_f32, wout, offsets, x_orig, ocol, out, p, jt_lut, Ws, tgid, sg, lane); }

kernel void be_m5_ds41_jang_dn_i8_bn128_jh2(
    const device int8_t *x_rot_i8 [[buffer(0)]], const device float *x_row_sc [[buffer(1)]],
    const device uint *packed [[buffer(2)]], const device float *scales_f32 [[buffer(3)]], const device half *wout [[buffer(4)]],
    const device int *offsets [[buffer(5)]], const device float *x_orig [[buffer(6)]], const device int *ocol [[buffer(7)]],
    device float *out [[buffer(8)]], constant Ds41NaxJangMoeP &p [[buffer(9)]], constant ushort *jt_lut [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ alignas(16) threadgroup int8_t Ws[128][80]; ds41_jang_dn_i8_bn128_core<12u>(x_rot_i8, x_row_sc, packed, scales_f32, wout, offsets, x_orig, ocol, out, p, jt_lut, Ws, tgid, sg, lane); }

kernel void be_m5_ds41_jang_dn_i8_bn128_jh3(
    const device int8_t *x_rot_i8 [[buffer(0)]], const device float *x_row_sc [[buffer(1)]],
    const device uint *packed [[buffer(2)]], const device float *scales_f32 [[buffer(3)]], const device half *wout [[buffer(4)]],
    const device int *offsets [[buffer(5)]], const device float *x_orig [[buffer(6)]], const device int *ocol [[buffer(7)]],
    device float *out [[buffer(8)]], constant Ds41NaxJangMoeP &p [[buffer(9)]], constant ushort *jt_lut [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ alignas(16) threadgroup int8_t Ws[128][80]; ds41_jang_dn_i8_bn128_core<13u>(x_rot_i8, x_row_sc, packed, scales_f32, wout, offsets, x_orig, ocol, out, p, jt_lut, Ws, tgid, sg, lane); }

kernel void be_m5_ds41_jang_dn_i8_bn128_jh4(
    const device int8_t *x_rot_i8 [[buffer(0)]], const device float *x_row_sc [[buffer(1)]],
    const device uint *packed [[buffer(2)]], const device float *scales_f32 [[buffer(3)]], const device half *wout [[buffer(4)]],
    const device int *offsets [[buffer(5)]], const device float *x_orig [[buffer(6)]], const device int *ocol [[buffer(7)]],
    device float *out [[buffer(8)]], constant Ds41NaxJangMoeP &p [[buffer(9)]], constant ushort *jt_lut [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{ alignas(16) threadgroup int8_t Ws[128][80]; ds41_jang_dn_i8_bn128_core<14u>(x_rot_i8, x_row_sc, packed, scales_f32, wout, offsets, x_orig, ocol, out, p, jt_lut, Ws, tgid, sg, lane); }
)MSL";

/* ============================================================================
 * PART 3: C++ / Obj-C++ Host Runtimes
 *   - `BeDS41SafeTensorsIndex` (header-only SafeTensors parser)
 *   - `BeDS41EngramRuntime` (512 B-aligned `F_NOCACHE` 8-thread async SSD + VRAM switch)
 *   - `BeDS41DSparkHelper` (configless standalone `dspark/dspark.safetensors` + 2-bit proxy)
 *   - `BeMetalDS41` (Metal 3.2 + Metal 4.0 NAX pipelines & dispatchers)
 * ============================================================================ */

struct BeDS41TensorInfo {
    std::string name;
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t file_offset = 0; /* absolute byte offset in file (8 + header_len + lo) */
    uint64_t byte_length = 0;
};

struct BeDS41SafeTensorsIndex {
    std::string file_path;
    uint64_t data_start = 0;
    std::unordered_map<std::string, BeDS41TensorInfo> tensors;

    bool open(const std::string &path) {
        file_path = path;
        tensors.clear();
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        uint64_t header_len = 0;
        ssize_t n = ::pread(fd, &header_len, 8, 0);
        if (n != 8 || header_len == 0 || header_len > (256ULL << 20)) {
            ::close(fd);
            return false;
        }
        std::string hdr(size_t(header_len), '\0');
        ssize_t nr = ::pread(fd, &hdr[0], size_t(header_len), 8);
        ::close(fd);
        if (nr != ssize_t(header_len)) return false;
        data_start = 8ULL + header_len;
        return parse_header(hdr);
    }

    bool parse_header(const std::string &hdr) {
        size_t p = 0;
        while (p < hdr.size()) {
            size_t q0 = hdr.find('"', p);
            if (q0 == std::string::npos) break;
            size_t q1 = hdr.find('"', q0 + 1);
            if (q1 == std::string::npos) break;
            std::string key = hdr.substr(q0 + 1, q1 - q0 - 1);
            size_t ob = hdr.find('{', q1);
            if (ob == std::string::npos) break;
            size_t cb = BeJangTq2Config::find_matching_brace(hdr, ob);
            if (cb == std::string::npos) break;
            if (key != "__metadata__") {
                BeDS41TensorInfo info;
                info.name = key;
                BeJangTq2Config::extract_json_string(hdr, "dtype", ob, cb + 1, info.dtype);
                /* Parse shape array */
                size_t sk = hdr.find("\"shape\"", ob);
                if (sk != std::string::npos && sk < cb) {
                    size_t sb = hdr.find('[', sk);
                    size_t se = hdr.find(']', sb);
                    if (sb != std::string::npos && se != std::string::npos && se < cb) {
                        size_t cur = sb + 1;
                        while (cur < se) {
                            while (cur < se && !std::isdigit(static_cast<unsigned char>(hdr[cur]))) ++cur;
                            if (cur >= se) break;
                            char *endp = nullptr;
                            uint64_t dim = std::strtoull(hdr.c_str() + cur, &endp, 10);
                            info.shape.push_back(dim);
                            cur = size_t(endp - hdr.c_str());
                        }
                    }
                }
                /* Parse data_offsets [lo, hi] */
                size_t dk = hdr.find("\"data_offsets\"", ob);
                if (dk != std::string::npos && dk < cb) {
                    size_t db = hdr.find('[', dk);
                    size_t de = hdr.find(']', db);
                    if (db != std::string::npos && de != std::string::npos && de < cb) {
                        uint64_t lo = 0, hi = 0;
                        if (std::sscanf(hdr.c_str() + db + 1, "%llu , %llu", &lo, &hi) == 2 && hi >= lo) {
                            info.file_offset = data_start + lo;
                            info.byte_length = hi - lo;
                        }
                    }
                }
                tensors[key] = std::move(info);
            }
            p = cb + 1;
        }
        return !tensors.empty();
    }

    const BeDS41TensorInfo *find(const std::string &name) const {
        auto it = tensors.find(name);
        return (it == tensors.end()) ? nullptr : &it->second;
    }

    bool has_prefix(const std::string &prefix) const {
        for (const auto &kv : tensors) {
            if (kv.first.compare(0, prefix.size(), prefix) == 0) return true;
        }
        return false;
    }
};

/* ---- Bit-Exact FP8/FP4/BF16 Host Decoders (shared between SSD & VRAM Engram!) ---- */

static inline uint16_t be_ds41_f32_to_bf16_rne(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16u) | 0x0040u);
    uint32_t rounded = u + 0x7FFFu + ((u >> 16u) & 1u);
    return uint16_t(rounded >> 16u);
}

static inline float be_ds41_bf16_to_f32(uint16_t h) {
    uint32_t u = uint32_t(h) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline float be_ds41_host_fp8_e4m3(uint8_t b) {
    uint32_t s = (uint32_t(b) & 0x80u) << 24u;
    uint32_t e = (uint32_t(b) >> 3u) & 0x0Fu;
    uint32_t m = uint32_t(b) & 0x07u;
    if (e == 15u && m == 7u) return 0.0f;
    if (e == 0u) {
        float sign = (s != 0u) ? -1.0f : 1.0f;
        return sign * (float(m) * (1.0f / 512.0f));
    }
    uint32_t bits = s | ((e + 120u) << 23u) | (m << 20u);
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

static inline float be_ds41_host_ue8m0(uint8_t s) {
    if (s == 255u) return 0.0f;
    uint32_t bits = (s == 0u) ? 0x00400000u : (uint32_t(s) << 23u);
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

static inline float be_ds41_host_e2m1(uint8_t nib) {
    static constexpr float kE2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = kE2M1[nib & 7u];
    return (nib & 8u) ? -v : v;
}

/* ============================================================================
 * Async 512 B-Aligned F_NOCACHE L1->L14 Overlapped SSD Engram + VRAM Switch
 * ============================================================================ */

enum class BeDS41EngramMode : uint8_t {
    SSD_NOCACHE = 0, /* 512-byte sector-aligned F_NOCACHE pread + 8-thread async pool */
    VRAM        = 1, /* In-memory/GPU resident tables (0 disk I/O, bit-identical!)    */
    RAM_TIER    = 2  /* Dynamic --engram-ram-gb tiered hot-row cache + SSD fallback   */
};

enum class BeDS41EngramTableCodec : uint8_t {
    MXFP8 = 0, /* F8_E4M3 [N, D] + F8_E8M0 [N, D/32] */
    MXFP4 = 1, /* U8 [N, D/2]    + F8_E8M0 [N, D/32] */
    BF16  = 2  /* BF16 [N, D]                        */
};

class BeDS41EngramRuntime {
public:
    static constexpr size_t kSectorAlign = 512;
    static constexpr size_t kNumWorkers = 8;

    struct LayerTable {
        uint32_t layer_id = 0;
        uint64_t num_rows = 0;
        uint32_t head_dim = 256;
        BeDS41EngramTableCodec codec = BeDS41EngramTableCodec::MXFP8;
        int fd = -1;
        uint64_t weight_off = 0;
        uint64_t scale_off = 0;
        uint32_t weight_row_bytes = 256;
        uint32_t scale_row_bytes = 8;
        /* Resident VRAM/RAM mirror when mode == VRAM, or bounded prefix cache when mode == RAM_TIER */
        uint64_t cached_rows = 0;
        std::vector<uint8_t> weight_ram;
        std::vector<uint8_t> scale_ram;
        /* Hash layout */
        std::vector<int64_t> primes;
        std::vector<int64_t> offsets;
        std::array<int64_t, 4> multipliers{};
    };

    BeDS41EngramRuntime() = default;
    ~BeDS41EngramRuntime() { shutdown(); }

    BeDS41EngramRuntime(const BeDS41EngramRuntime &) = delete;
    BeDS41EngramRuntime &operator=(const BeDS41EngramRuntime &) = delete;

    static bool is_prime_i64(int64_t n) {
        if (n < 2) return false;
        if ((n & 1) == 0) return n == 2;
        for (int64_t d = 3; d * d <= n; d += 2) {
            if (n % d == 0) return false;
        }
        return true;
    }

    static bool pread_sector_aligned_512(int fd, uint64_t offset, size_t len, uint8_t *dst) {
        if (fd < 0 || len == 0) return false;
        uint64_t aligned_off = offset & ~uint64_t(kSectorAlign - 1u);
        uint64_t aligned_end = (offset + len + kSectorAlign - 1u) & ~uint64_t(kSectorAlign - 1u);
        size_t aligned_len = size_t(aligned_end - aligned_off);
        void *slab = nullptr;
        if (::posix_memalign(&slab, kSectorAlign, aligned_len) != 0 || !slab) return false;
        size_t total = 0;
        while (total < aligned_len) {
            ssize_t r = ::pread(fd, static_cast<uint8_t *>(slab) + total,
                                aligned_len - total, off_t(aligned_off + total));
            if (r == 0) break; /* EOF before 512B tail padding */
            if (r < 0) {
                if (errno == EINTR) continue;
                std::free(slab);
                return false;
            }
            total += size_t(r);
        }
        const size_t need = size_t(offset - aligned_off) + len;
        if (total < need) {
            std::free(slab);
            return false;
        }
        std::memcpy(dst, static_cast<const uint8_t *>(slab) + size_t(offset - aligned_off), len);
        std::free(slab);
        return true;
    }

    static void decode_row_bf16(BeDS41EngramTableCodec codec, uint32_t dim,
                                const uint8_t *w_row, const uint8_t *s_row,
                                uint16_t *out_bf16) {
        if (codec == BeDS41EngramTableCodec::BF16) {
            std::memcpy(out_bf16, w_row, size_t(dim) * 2u);
            return;
        }
        if (codec == BeDS41EngramTableCodec::MXFP8) {
            for (uint32_t g = 0u; g < dim / 32u; ++g) {
                float sc = be_ds41_host_ue8m0(s_row[g]);
                for (uint32_t j = 0u; j < 32u; ++j) {
                    uint32_t idx = g * 32u + j;
                    float v = be_ds41_host_fp8_e4m3(w_row[idx]) * sc;
                    out_bf16[idx] = be_ds41_f32_to_bf16_rne(v);
                }
            }
            return;
        }
        /* MXFP4 */
        for (uint32_t g = 0u; g < dim / 32u; ++g) {
            float sc = be_ds41_host_ue8m0(s_row[g]);
            for (uint32_t j = 0u; j < 16u; ++j) {
                uint8_t byte_v = w_row[g * 16u + j];
                float v0 = be_ds41_host_e2m1(byte_v & 0x0Fu) * sc;
                float v1 = be_ds41_host_e2m1((byte_v >> 4u) & 0x0Fu) * sc;
                out_bf16[g * 32u + j * 2u + 0u] = be_ds41_f32_to_bf16_rne(v0);
                out_bf16[g * 32u + j * 2u + 1u] = be_ds41_f32_to_bf16_rne(v1);
            }
        }
    }

    bool init(const std::string &safetensors_path,
              const std::vector<uint32_t> &layer_ids,
              uint32_t n_heads,
              uint32_t head_dim,
              uint32_t pad_token_id,
              const std::vector<int64_t> &token_map,
              int64_t vocab_bucket_base,
              BeDS41EngramMode mode,
              uint64_t ram_tier_budget_bytes = 0) {
        shutdown();
        mode_ = mode;
        n_heads_ = n_heads;
        head_dim_ = head_dim;
        token_map_ = token_map;
        pad_id_ = (pad_token_id < token_map_.size()) ? token_map_[pad_token_id] : int64_t(pad_token_id);
        uint64_t per_layer_budget = (!layer_ids.empty()) ? (ram_tier_budget_bytes / layer_ids.size()) : 0;

        BeDS41SafeTensorsIndex st;
        if (!st.open(safetensors_path)) return false;

        static constexpr int64_t kDS41Mult[2][4] = {
            {76632096046245LL, 4839876093313LL, 35959672319349LL, 73987337458391LL},
            {67716810739261LL, 51510806800915LL, 30921347202721LL, 82619226485591LL}
        };

        std::unordered_map<int64_t, bool> seen_primes;
        for (size_t li = 0; li < layer_ids.size(); ++li) {
            uint32_t layer = layer_ids[li];
            std::string wname = "layers." + std::to_string(layer) + ".engram.embed.weight";
            std::string sname = "layers." + std::to_string(layer) + ".engram.embed.scale";
            const BeDS41TensorInfo *wt = st.find(wname);
            if (!wt || wt->shape.size() != 2) return false;
            const BeDS41TensorInfo *sct = st.find(sname);

            LayerTable tbl;
            tbl.layer_id = layer;
            tbl.num_rows = wt->shape[0];
            tbl.head_dim = head_dim;
            tbl.weight_off = wt->file_offset;
            if (wt->dtype == "BF16") {
                tbl.codec = BeDS41EngramTableCodec::BF16;
                tbl.weight_row_bytes = head_dim * 2u;
                tbl.scale_row_bytes = 0u;
            } else if (wt->dtype == "U8" && sct) {
                tbl.codec = BeDS41EngramTableCodec::MXFP4;
                tbl.weight_row_bytes = head_dim / 2u;
                tbl.scale_off = sct->file_offset;
                tbl.scale_row_bytes = head_dim / 32u;
            } else if (sct) {
                tbl.codec = BeDS41EngramTableCodec::MXFP8;
                tbl.weight_row_bytes = head_dim;
                tbl.scale_off = sct->file_offset;
                tbl.scale_row_bytes = head_dim / 32u;
            } else {
                return false;
            }

            /* Allocate distinct prime buckets covering 3 n-gram orders x n_heads */
            int64_t acc_off = 0;
            for (uint32_t ord = 0u; ord < 3u; ++ord) {
                int64_t cur = vocab_bucket_base - 1;
                for (uint32_t h = 0u; h < n_heads; ++h) {
                    ++cur;
                    while (!is_prime_i64(cur) || seen_primes.count(cur)) ++cur;
                    seen_primes[cur] = true;
                    tbl.primes.push_back(cur);
                    tbl.offsets.push_back(acc_off);
                    acc_off += cur;
                }
            }
            for (int k = 0; k < 4; ++k) {
                tbl.multipliers[size_t(k)] = kDS41Mult[li & 1u][k];
            }

            int fd = ::open(safetensors_path.c_str(), O_RDONLY);
            if (fd < 0) return false;
            if (mode_ == BeDS41EngramMode::SSD_NOCACHE) {
                ::fcntl(fd, F_NOCACHE, 1);
                tbl.fd = fd;
                tbl.cached_rows = 0;
            } else if (mode_ == BeDS41EngramMode::RAM_TIER) {
                ::fcntl(fd, F_NOCACHE, 1);
                tbl.fd = fd;
                uint64_t row_total = uint64_t(tbl.weight_row_bytes) + uint64_t(tbl.scale_row_bytes);
                uint64_t max_rows = (row_total > 0) ? std::min<uint64_t>(tbl.num_rows, per_layer_budget / row_total) : 0;
                tbl.cached_rows = max_rows;
                if (max_rows > 0) {
                    tbl.weight_ram.resize(size_t(max_rows) * tbl.weight_row_bytes);
                    if (!pread_sector_aligned_512(fd, tbl.weight_off, tbl.weight_ram.size(), tbl.weight_ram.data())) {
                        ::close(fd);
                        return false;
                    }
                    if (tbl.scale_row_bytes > 0u) {
                        tbl.scale_ram.resize(size_t(max_rows) * tbl.scale_row_bytes);
                        if (!pread_sector_aligned_512(fd, tbl.scale_off, tbl.scale_ram.size(), tbl.scale_ram.data())) {
                            ::close(fd);
                            return false;
                        }
                    }
                }
            } else {
                /* VRAM mode: load table bytes once and close fd */
                tbl.cached_rows = tbl.num_rows;
                tbl.weight_ram.resize(size_t(tbl.num_rows) * tbl.weight_row_bytes);
                if (!pread_sector_aligned_512(fd, tbl.weight_off, tbl.weight_ram.size(), tbl.weight_ram.data())) {
                    ::close(fd);
                    return false;
                }
                if (tbl.scale_row_bytes > 0u) {
                    tbl.scale_ram.resize(size_t(tbl.num_rows) * tbl.scale_row_bytes);
                    if (!pread_sector_aligned_512(fd, tbl.scale_off, tbl.scale_ram.size(), tbl.scale_ram.data())) {
                        ::close(fd);
                        return false;
                    }
                }
                ::close(fd);
                tbl.fd = -1;
            }
            layer_order_.push_back(layer);
            tables_[layer] = std::move(tbl);
        }

        if (mode_ == BeDS41EngramMode::SSD_NOCACHE || mode_ == BeDS41EngramMode::RAM_TIER) {
            stop_workers_ = false;
            workers_.reserve(kNumWorkers);
            for (size_t w = 0; w < kNumWorkers; ++w) {
                workers_.emplace_back([this]() { worker_loop(); });
            }
        }
        return true;
    }

    /* Multi-file `engram/` directory loader (reads exact `engram_aux.safetensors` + per-layer shards!) */
    bool init_from_dir(const std::string &engram_dir,
                       const std::vector<uint32_t> &layer_ids,
                       uint32_t n_heads,
                       uint32_t head_dim,
                       BeDS41EngramMode mode,
                       uint64_t ram_tier_budget_bytes = 0) {
        shutdown();
        mode_ = mode;
        n_heads_ = n_heads;
        head_dim_ = head_dim;

        /* 1. Read exact engram_aux.safetensors */
        std::string aux_path = engram_dir + "/engram_aux.safetensors";
        BeDS41SafeTensorsIndex aux_st;
        if (!aux_st.open(aux_path)) return false;
        int aux_fd = ::open(aux_path.c_str(), O_RDONLY);
        if (aux_fd < 0) return false;
        auto read_aux_i64 = [&](const char *name, std::vector<int64_t> &out) -> bool {
            const BeDS41TensorInfo *ti = aux_st.find(name);
            if (!ti || ti->byte_length == 0) return false;
            if (ti->dtype == "I64") {
                out.resize(size_t(ti->byte_length / 8u));
                return pread_sector_aligned_512(aux_fd, ti->file_offset, size_t(ti->byte_length),
                                                reinterpret_cast<uint8_t *>(out.data()));
            }
            if (ti->dtype == "I32") {
                std::vector<int32_t> tmp(size_t(ti->byte_length / 4u));
                if (!pread_sector_aligned_512(aux_fd, ti->file_offset, size_t(ti->byte_length),
                                              reinterpret_cast<uint8_t *>(tmp.data()))) return false;
                out.resize(tmp.size());
                for (size_t i = 0; i < tmp.size(); ++i) out[i] = int64_t(tmp[i]);
                return true;
            }
            return false;
        };
        std::vector<int64_t> aux_mult, aux_primes, aux_offsets, aux_pad;
        bool ok_aux = read_aux_i64("token_map", token_map_) &&
                      read_aux_i64("multipliers", aux_mult) &&
                      read_aux_i64("primes", aux_primes) &&
                      read_aux_i64("offsets", aux_offsets);
        if (read_aux_i64("pad_id", aux_pad) && !aux_pad.empty()) pad_id_ = aux_pad[0];
        else pad_id_ = (2u < token_map_.size()) ? token_map_[2u] : 2LL;
        ::close(aux_fd);
        if (!ok_aux || token_map_.empty()) return false;

        /* 2. Scan engram directory safetensors for layers.{lid}.engram.embed.{weight,scale} */
        std::vector<std::string> st_files;
        DIR *dir = ::opendir(engram_dir.c_str());
        if (!dir) return false;
        while (struct dirent *ent = ::readdir(dir)) {
            std::string fn = ent->d_name;
            if (fn.size() > 12u && fn.substr(fn.size() - 12u) == ".safetensors" && fn != "engram_aux.safetensors") {
                st_files.push_back(engram_dir + "/" + fn);
            }
        }
        ::closedir(dir);
        std::sort(st_files.begin(), st_files.end());

        std::vector<BeDS41SafeTensorsIndex> shard_idxs(st_files.size());
        for (size_t i = 0; i < st_files.size(); ++i) shard_idxs[i].open(st_files[i]);

        uint64_t per_layer_budget = (!layer_ids.empty()) ? (ram_tier_budget_bytes / layer_ids.size()) : 0;
        const size_t nh3 = size_t(3u * n_heads);
        for (size_t li = 0; li < layer_ids.size(); ++li) {
            uint32_t layer = layer_ids[li];
            std::string wname = "layers." + std::to_string(layer) + ".engram.embed.weight";
            std::string sname = "layers." + std::to_string(layer) + ".engram.embed.scale";
            const BeDS41TensorInfo *wt = nullptr;
            const BeDS41TensorInfo *sct = nullptr;
            std::string wfile;
            for (size_t fi = 0; fi < shard_idxs.size(); ++fi) {
                if (const BeDS41TensorInfo *t = shard_idxs[fi].find(wname)) {
                    wt = t;
                    sct = shard_idxs[fi].find(sname);
                    wfile = st_files[fi];
                    break;
                }
            }
            if (!wt || wt->shape.size() != 2) return false;

            LayerTable tbl;
            tbl.layer_id = layer;
            tbl.num_rows = wt->shape[0];
            tbl.head_dim = head_dim;
            tbl.weight_off = wt->file_offset;
            if (wt->dtype == "BF16") {
                tbl.codec = BeDS41EngramTableCodec::BF16;
                tbl.weight_row_bytes = head_dim * 2u;
                tbl.scale_row_bytes = 0u;
            } else if (wt->dtype == "U8" && sct) {
                tbl.codec = BeDS41EngramTableCodec::MXFP4;
                tbl.weight_row_bytes = head_dim / 2u;
                tbl.scale_off = sct->file_offset;
                tbl.scale_row_bytes = head_dim / 32u;
            } else if (sct) {
                tbl.codec = BeDS41EngramTableCodec::MXFP8;
                tbl.weight_row_bytes = head_dim;
                tbl.scale_off = sct->file_offset;
                tbl.scale_row_bytes = head_dim / 32u;
            } else {
                return false;
            }
            if (aux_mult.size() >= (li + 1u) * 4u) {
                for (size_t k = 0; k < 4u; ++k) tbl.multipliers[k] = aux_mult[li * 4u + k];
            }
            if (aux_primes.size() >= (li + 1u) * nh3 && aux_offsets.size() >= (li + 1u) * nh3) {
                tbl.primes.assign(aux_primes.begin() + li * nh3, aux_primes.begin() + (li + 1u) * nh3);
                tbl.offsets.assign(aux_offsets.begin() + li * nh3, aux_offsets.begin() + (li + 1u) * nh3);
            } else {
                return false;
            }

            int fd = ::open(wfile.c_str(), O_RDONLY);
            if (fd < 0) return false;
            if (mode_ == BeDS41EngramMode::SSD_NOCACHE) {
                ::fcntl(fd, F_NOCACHE, 1);
#ifdef F_RDAHEAD
                ::fcntl(fd, F_RDAHEAD, 0);
#endif
                tbl.fd = fd;
                tbl.cached_rows = 0;
            } else if (mode_ == BeDS41EngramMode::RAM_TIER) {
                ::fcntl(fd, F_NOCACHE, 1);
#ifdef F_RDAHEAD
                ::fcntl(fd, F_RDAHEAD, 0);
#endif
                tbl.fd = fd;
                uint64_t row_total = uint64_t(tbl.weight_row_bytes) + uint64_t(tbl.scale_row_bytes);
                uint64_t max_rows = (row_total > 0) ? std::min<uint64_t>(tbl.num_rows, per_layer_budget / row_total) : 0;
                tbl.cached_rows = max_rows;
                if (max_rows > 0) {
                    tbl.weight_ram.resize(size_t(max_rows) * tbl.weight_row_bytes);
                    if (!pread_sector_aligned_512(fd, tbl.weight_off, tbl.weight_ram.size(), tbl.weight_ram.data())) { ::close(fd); return false; }
                    if (tbl.scale_row_bytes > 0u) {
                        tbl.scale_ram.resize(size_t(max_rows) * tbl.scale_row_bytes);
                        if (!pread_sector_aligned_512(fd, tbl.scale_off, tbl.scale_ram.size(), tbl.scale_ram.data())) { ::close(fd); return false; }
                    }
                }
            } else {
                tbl.cached_rows = tbl.num_rows;
                tbl.weight_ram.resize(size_t(tbl.num_rows) * tbl.weight_row_bytes);
                if (!pread_sector_aligned_512(fd, tbl.weight_off, tbl.weight_ram.size(), tbl.weight_ram.data())) { ::close(fd); return false; }
                if (tbl.scale_row_bytes > 0u) {
                    tbl.scale_ram.resize(size_t(tbl.num_rows) * tbl.scale_row_bytes);
                    if (!pread_sector_aligned_512(fd, tbl.scale_off, tbl.scale_ram.size(), tbl.scale_ram.data())) { ::close(fd); return false; }
                }
                ::close(fd);
                tbl.fd = -1;
            }
            layer_order_.push_back(layer);
            tables_[layer] = std::move(tbl);
        }

        if (mode_ == BeDS41EngramMode::SSD_NOCACHE || mode_ == BeDS41EngramMode::RAM_TIER) {
            stop_workers_ = false;
            workers_.reserve(kNumWorkers);
            for (size_t w = 0; w < kNumWorkers; ++w) {
                workers_.emplace_back([this]() { worker_loop(); });
            }
        }
        return !tables_.empty();
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lk(q_mu_);
            stop_workers_ = true;
        }
        q_cv_.notify_all();
        for (auto &t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
        for (auto &kv : tables_) {
            if (kv.second.fd >= 0) {
                ::close(kv.second.fd);
                kv.second.fd = -1;
            }
        }
        tables_.clear();
        layer_order_.clear();
        history_mirror_.clear();
        pending_.clear();
        pending_next_.clear();
    }

    void reset_history() {
        history_mirror_.clear();
        pending_next_.clear();
    }

    static uint64_t sig_tokens(const std::vector<int32_t> &tokens) {
        uint64_t h = 14695981039346656037ULL;
        for (int32_t t : tokens) {
            h ^= static_cast<uint64_t>(static_cast<uint32_t>(t));
            h *= 1099511628211ULL;
        }
        return h;
    }

    /* Hash `tokens` at `start_pos` with explicit up-to-3 preceding compressed token IDs (0-ULP exact!) */
    std::vector<uint64_t> hash_layer_rows_with_prefix(uint32_t layer_id,
                                                      const std::vector<int32_t> &tokens,
                                                      size_t start_pos,
                                                      const std::vector<int64_t> &prev_compressed) const {
        auto it = tables_.find(layer_id);
        if (it == tables_.end()) return {};
        const LayerTable &tbl = it->second;
        const size_t n_tok = tokens.size();
        const size_t prev_len = prev_compressed.size();
        std::vector<int64_t> hist;
        hist.reserve(prev_len + n_tok);
        for (size_t i = 0; i < prev_len; ++i) hist.push_back(prev_compressed[i]);
        for (int32_t tid : tokens) {
            int64_t cid = (tid >= 0 && size_t(tid) < token_map_.size()) ? token_map_[size_t(tid)] : pad_id_;
            hist.push_back(cid);
        }

        std::vector<uint64_t> rows;
        rows.reserve(n_tok * 3u * n_heads_);
        for (size_t t = 0; t < n_tok; ++t) {
            int64_t toks[4] = {pad_id_, pad_id_, pad_id_, pad_id_};
            bool blocked = false;
            for (size_t shift = 0; shift < 4; ++shift) {
                if (start_pos + t < shift) blocked = true;
                int64_t src = (prev_len + t >= shift) ? hist[prev_len + t - shift] : pad_id_;
                if (src == -1) blocked = true;
                if (!blocked) toks[shift] = src;
            }
            int64_t hval = int64_t(uint64_t(toks[0]) * uint64_t(tbl.multipliers[0]));
            for (size_t shift = 1; shift < 4; ++shift) {
                hval ^= int64_t(uint64_t(toks[shift]) * uint64_t(tbl.multipliers[shift]));
                for (uint32_t h = 0u; h < n_heads_; ++h) {
                    size_t col = (shift - 1) * n_heads_ + h;
                    int64_t p = tbl.primes[col];
                    int64_t r = hval % p;
                    if (r < 0) r += p;
                    uint64_t rid = uint64_t(r + tbl.offsets[col]);
                    if (tbl.num_rows > 0) rid %= tbl.num_rows;
                    rows.push_back(rid);
                }
            }
        }
        return rows;
    }

    /* Hash `tokens` at `start_pos` using host-mirrored compressed history (0 GPU sync!) */
    std::vector<uint64_t> hash_layer_rows(uint32_t layer_id,
                                          const std::vector<int32_t> &tokens,
                                          size_t start_pos) const {
        const size_t prev_len = std::min(start_pos, size_t(3));
        std::vector<int64_t> prev_c;
        prev_c.reserve(prev_len);
        for (size_t i = 0; i < prev_len; ++i) {
            size_t pos = start_pos - prev_len + i;
            prev_c.push_back((pos < history_mirror_.size()) ? history_mirror_[pos] : pad_id_);
        }
        return hash_layer_rows_with_prefix(layer_id, tokens, start_pos, prev_c);
    }

    void commit_tokens(const std::vector<int32_t> &tokens, size_t start_pos) {
        if (history_mirror_.size() < start_pos) history_mirror_.resize(start_pos, pad_id_);
        history_mirror_.resize(start_pos);
        for (int32_t tid : tokens) {
            int64_t cid = (tid >= 0 && size_t(tid) < token_map_.size()) ? token_map_[size_t(tid)] : pad_id_;
            history_mirror_.push_back(cid);
        }
    }

    /* Cross-chunk c+1 L1 read-ahead prefetch during multi-chunk prefill (M > 512):
     * Overlaps chunk c+1's L1 SSD Engram gather behind chunk c's L2..L39 GPU compute! */
    void begin_prefetch_next_chunk(uint32_t layer_id,
                                   const std::vector<int32_t> &next_tokens,
                                   size_t next_start_pos,
                                   const std::vector<int32_t> &cur_tokens,
                                   size_t cur_start_pos) {
        if (next_tokens.empty() || tables_.find(layer_id) == tables_.end()) return;
        const size_t prev_len = std::min(next_start_pos, size_t(3));
        std::vector<int64_t> prev_c;
        prev_c.reserve(prev_len);
        for (size_t i = 0; i < prev_len; ++i) {
            size_t pos = next_start_pos - prev_len + i;
            int64_t v = pad_id_;
            if (pos >= cur_start_pos && pos < cur_start_pos + cur_tokens.size()) {
                int32_t tid = cur_tokens[pos - cur_start_pos];
                v = (tid >= 0 && size_t(tid) < token_map_.size()) ? token_map_[size_t(tid)] : pad_id_;
            } else if (pos < history_mirror_.size()) {
                v = history_mirror_[pos];
            }
            prev_c.push_back(v);
        }
        std::vector<uint64_t> row_ids = hash_layer_rows_with_prefix(layer_id, next_tokens, next_start_pos, prev_c);
        NextChunkPrefetch entry;
        entry.start_pos = next_start_pos;
        entry.n_tokens  = next_tokens.size();
        entry.tok_sig   = sig_tokens(next_tokens);
        entry.fut       = launch_prefetch_rows_future(layer_id, std::move(row_ids));
        pending_next_[layer_id] = std::move(entry);
        next_chunk_prefetch_issued_.fetch_add(1ULL, std::memory_order_relaxed);
    }

    /* Launch async prefetch for ALL Engram layers (L1 + L14) upfront; promotes c+1 L1 lookahead with 0 extra I/O! */
    void begin_prefetch_all(const std::vector<int32_t> &tokens, size_t start_pos) {
        pending_.clear();
        const uint64_t sig = sig_tokens(tokens);
        for (uint32_t layer : layer_order_) {
            auto nit = pending_next_.find(layer);
            if (nit != pending_next_.end()) {
                if (nit->second.start_pos == start_pos &&
                    nit->second.n_tokens == tokens.size() &&
                    nit->second.tok_sig == sig) {
                    pending_[layer] = std::move(nit->second.fut);
                    pending_next_.erase(nit);
                    next_chunk_prefetch_hits_.fetch_add(1ULL, std::memory_order_relaxed);
                    continue;
                }
                pending_next_.erase(nit);
                next_chunk_prefetch_misses_.fetch_add(1ULL, std::memory_order_relaxed);
            }
            std::vector<uint64_t> row_ids = hash_layer_rows(layer, tokens, start_pos);
            begin_prefetch_rows(layer, std::move(row_ids));
        }
        pending_next_.clear();
    }

    void begin_prefetch_rows(uint32_t layer_id, std::vector<uint64_t> row_ids) {
        if (tables_.find(layer_id) == tables_.end()) return;
        pending_[layer_id] = launch_prefetch_rows_future(layer_id, std::move(row_ids));
    }

    std::future<std::shared_ptr<std::vector<uint16_t>>> launch_prefetch_rows_future(
        uint32_t layer_id, std::vector<uint64_t> row_ids) {
        auto it = tables_.find(layer_id);
        if (it == tables_.end()) {
            std::promise<std::shared_ptr<std::vector<uint16_t>>> pr;
            pr.set_value(nullptr);
            return pr.get_future();
        }
        const LayerTable *tbl = &it->second;
        auto out = std::make_shared<std::vector<uint16_t>>(row_ids.size() * tbl->head_dim, 0u);
        if (mode_ == BeDS41EngramMode::VRAM) {
            for (size_t i = 0; i < row_ids.size(); ++i) {
                uint64_t rid = row_ids[i] % tbl->num_rows;
                const uint8_t *wp = tbl->weight_ram.data() + rid * tbl->weight_row_bytes;
                const uint8_t *sp = (tbl->scale_row_bytes > 0u)
                    ? (tbl->scale_ram.data() + rid * tbl->scale_row_bytes) : nullptr;
                decode_row_bf16(tbl->codec, tbl->head_dim, wp, sp,
                                out->data() + i * tbl->head_dim);
            }
            std::promise<std::shared_ptr<std::vector<uint16_t>>> pr;
            pr.set_value(out);
            return pr.get_future();
        }

        /* SSD_NOCACHE mode: fan out row reads across the 8-thread QOS_CLASS_USER_INITIATED worker pool */
        auto pr = std::make_shared<std::promise<std::shared_ptr<std::vector<uint16_t>>>>();
        auto fut = pr->get_future();
        const size_t n_rows = row_ids.size();
        if (n_rows == 0) {
            pr->set_value(out);
            return fut;
        }
        auto rids = std::make_shared<std::vector<uint64_t>>(std::move(row_ids));
        const size_t chunks = std::min(kNumWorkers, n_rows);
        auto rem = std::make_shared<std::atomic<size_t>>(chunks);
        for (size_t c = 0; c < chunks; ++c) {
            size_t lo = (n_rows * c) / chunks;
            size_t hi = (n_rows * (c + 1)) / chunks;
            enqueue_task([tbl, rids, out, lo, hi, rem, pr]() {
                std::vector<uint8_t> wbuf(tbl->weight_row_bytes);
                std::vector<uint8_t> sbuf(std::max<uint32_t>(tbl->scale_row_bytes, 1u));
                for (size_t i = lo; i < hi; ++i) {
                    uint64_t rid = (*rids)[i] % tbl->num_rows;
                    if (rid < tbl->cached_rows) {
                        const uint8_t *wp = tbl->weight_ram.data() + rid * tbl->weight_row_bytes;
                        const uint8_t *sp = (tbl->scale_row_bytes > 0u)
                            ? (tbl->scale_ram.data() + rid * tbl->scale_row_bytes) : nullptr;
                        decode_row_bf16(tbl->codec, tbl->head_dim, wp, sp,
                                        out->data() + i * tbl->head_dim);
                    } else {
                        pread_sector_aligned_512(tbl->fd,
                                                 tbl->weight_off + rid * tbl->weight_row_bytes,
                                                 tbl->weight_row_bytes, wbuf.data());
                        if (tbl->scale_row_bytes > 0u) {
                            pread_sector_aligned_512(tbl->fd,
                                                     tbl->scale_off + rid * tbl->scale_row_bytes,
                                                     tbl->scale_row_bytes, sbuf.data());
                        }
                        decode_row_bf16(tbl->codec, tbl->head_dim, wbuf.data(), sbuf.data(),
                                        out->data() + i * tbl->head_dim);
                    }
                }
                if (rem->fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    pr->set_value(out);
                }
            });
        }
        return fut;
    }

    uint64_t next_chunk_prefetch_issued() const { return next_chunk_prefetch_issued_.load(std::memory_order_relaxed); }
    uint64_t next_chunk_prefetch_hits()   const { return next_chunk_prefetch_hits_.load(std::memory_order_relaxed); }
    uint64_t next_chunk_prefetch_misses() const { return next_chunk_prefetch_misses_.load(std::memory_order_relaxed); }

    std::shared_ptr<std::vector<uint16_t>> wait_layer(uint32_t layer_id) {
        auto it = pending_.find(layer_id);
        if (it == pending_.end()) return nullptr;
        auto res = it->second.get();
        pending_.erase(it);
        return res;
    }

    BeDS41EngramMode mode() const { return mode_; }
    size_t history_size() const { return history_mirror_.size(); }
    const LayerTable *table(uint32_t layer_id) const {
        auto it = tables_.find(layer_id);
        return (it == tables_.end()) ? nullptr : &it->second;
    }

private:
    void enqueue_task(std::function<void()> fn) {
        {
            std::lock_guard<std::mutex> lk(q_mu_);
            tasks_.push(std::move(fn));
        }
        q_cv_.notify_one();
    }

    void worker_loop() {
#ifdef __APPLE__
        (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
        while (true) {
            std::function<void()> job;
            {
                std::unique_lock<std::mutex> lk(q_mu_);
                q_cv_.wait(lk, [this]() { return stop_workers_ || !tasks_.empty(); });
                if (stop_workers_ && tasks_.empty()) return;
                job = std::move(tasks_.front());
                tasks_.pop();
            }
            job();
        }
    }

    struct NextChunkPrefetch {
        size_t start_pos = 0u;
        size_t n_tokens  = 0u;
        uint64_t tok_sig = 0ULL;
        std::future<std::shared_ptr<std::vector<uint16_t>>> fut;
    };

    BeDS41EngramMode mode_ = BeDS41EngramMode::SSD_NOCACHE;
    uint32_t n_heads_ = 8u;
    uint32_t head_dim_ = 256u;
    int64_t pad_id_ = 2;
    std::vector<int64_t> token_map_;
    std::vector<int64_t> history_mirror_;
    std::vector<uint32_t> layer_order_;
    std::unordered_map<uint32_t, LayerTable> tables_;
    std::unordered_map<uint32_t, std::future<std::shared_ptr<std::vector<uint16_t>>>> pending_;
    std::unordered_map<uint32_t, NextChunkPrefetch> pending_next_;
    std::atomic<uint64_t> next_chunk_prefetch_issued_{0ULL};
    std::atomic<uint64_t> next_chunk_prefetch_hits_{0ULL};
    std::atomic<uint64_t> next_chunk_prefetch_misses_{0ULL};

    std::vector<std::thread> workers_;
    std::mutex q_mu_;
    std::condition_variable q_cv_;
    std::queue<std::function<void()>> tasks_;
    bool stop_workers_ = false;
};

/* ============================================================================
 * Configless Standalone `dspark/dspark.safetensors` + 2-Bit Proxy Helper
 * ============================================================================ */

struct BeDS41DSparkHelper {
    uint32_t block_size = 5u;
    uint32_t n_routed_experts = 128u;
    uint32_t num_experts_per_tok = 3u;
    uint32_t markov_rank = 256u;
    std::vector<uint32_t> target_layer_ids = {37u, 38u, 39u};
    std::string sidecar_path;
    BeDS41SafeTensorsIndex index;
    bool loaded = false;

    /* Detects standalone `dspark/dspark.safetensors` WITHOUT requiring `dspark/config.json` */
    bool open_configless(const std::string &model_dir, const BeDS41Config &cfg) {
        block_size = cfg.dspark_block_size;
        n_routed_experts = cfg.dspark_n_routed_experts;
        num_experts_per_tok = cfg.dspark_num_experts_per_tok;
        markov_rank = cfg.dspark_markov_rank;
        target_layer_ids = cfg.dspark_target_layer_ids;
        loaded = false;

        const std::string candidates[4] = {
            model_dir + "/dspark/dspark.safetensors",
            model_dir + "/dspark/mtp.safetensors",
            model_dir + "/dspark.safetensors",
            model_dir + "/model.safetensors"
        };
        for (const std::string &cand : candidates) {
            struct stat st_buf{};
            if (::stat(cand.c_str(), &st_buf) == 0 && S_ISREG(st_buf.st_mode)) {
                if (index.open(cand) && index.has_prefix("mtp.")) {
                    sidecar_path = cand;
                    loaded = true;
                    return true;
                }
            }
        }
        return false;
    }

    /* Quantize BF16 LM-head [vocab, K] -> 2-bit affine proxy (gs=64 or 128) for shortlist generation */
    static void build_proxy2_from_bf16(const uint16_t *lm_head_bf16,
                                       uint32_t vocab, uint32_t K, uint32_t group_size,
                                       std::vector<uint32_t> &w_proxy,
                                       std::vector<uint32_t> &sb_proxy) {
        const uint32_t words_per_row = K / 16u;
        const uint32_t groups_per_row = K / group_size;
        w_proxy.assign(size_t(vocab) * words_per_row, 0u);
        sb_proxy.assign(size_t(vocab) * groups_per_row, 0u);
        auto f32_to_f16_bits = [](float x) -> uint16_t {
            __fp16 h = __fp16(x);
            uint16_t u = 0;
            std::memcpy(&u, &h, 2);
            return u;
        };
        for (uint32_t v = 0u; v < vocab; ++v) {
            const uint16_t *row = lm_head_bf16 + size_t(v) * K;
            for (uint32_t g = 0u; g < groups_per_row; ++g) {
                float lo = 1e30f, hi = -1e30f;
                for (uint32_t j = 0u; j < group_size; ++j) {
                    float val = be_ds41_bf16_to_f32(row[g * group_size + j]);
                    lo = std::min(lo, val);
                    hi = std::max(hi, val);
                }
                float sc = std::max((hi - lo) / 3.0f, 1e-7f);
                uint16_t sh = f32_to_f16_bits(sc);
                uint16_t bh = f32_to_f16_bits(lo);
                sb_proxy[size_t(v) * groups_per_row + g] = uint32_t(sh) | (uint32_t(bh) << 16u);
                float inv = 1.0f / sc;
                uint32_t w_per_g = group_size / 16u;
                for (uint32_t wi = 0u; wi < w_per_g; ++wi) {
                    uint32_t packed = 0u;
                    for (uint32_t j = 0u; j < 16u; ++j) {
                        float val = be_ds41_bf16_to_f32(row[g * group_size + wi * 16u + j]);
                        int q = int(std::lrintf((val - lo) * inv));
                        q = std::clamp(q, 0, 3);
                        packed |= (uint32_t(q) << (2u * j));
                    }
                    w_proxy[size_t(v) * words_per_row + g * w_per_g + wi] = packed;
                }
            }
        }
    }
};

/* ============================================================================
 * Host Param Structs (ABI-matched 1:1 with MSL structs)
 * ============================================================================ */

struct BeDS41JangRotP {
    uint32_t K, routes, in_rows, div;
    uint32_t experts, outliers, has_cs, use_h32;
    uint32_t use_perm, use_expert_id, pad0, pad1;
};

struct BeDS41JangMoeP {
    uint32_t N, K, words, experts;
    uint32_t routes, codec, mult, outliers;
    float mean0, mean1, inv_std0, inv_std1;
    uint32_t has_outliers, in_div; float swiglu_limit; uint32_t use_in_perm;
};

struct BeDS41JangDecP {
    uint32_t M, N, K, words;
    uint32_t experts, topk, codec, mult;
    uint32_t outliers, has_cs, has_outliers, use_h32;
    float mean0, mean1, inv_std0, inv_std1;
    float swiglu_limit; uint32_t pad0, pad1, pad2;
};

struct BeDS41Fp4MoeP {
    uint32_t M, N, K, experts;
    uint32_t routes, topk, is_nvfp4; float swiglu_limit;
};

struct BeDS41RouterP {
    uint32_t rows, experts, topk, norm_topk; float scale;
};

struct BeDS41HcMixP { uint32_t rows, dim, expand, groups; };
struct BeDS41HcSinkP { uint32_t rows, dim, groups, iters; float norm_eps, hc_eps; };
struct BeDS41CompressP { uint32_t rows, dim, ratio, rotary, apply_rope, start_group, pad0, pad1; };
struct BeDS41SelectP { uint32_t rows, keys, topk, start, ratio, block, mask_blocks, candidates; };
struct BeDS41MergeP { uint32_t rows, keys, lists, width, keep; };
struct BeDS41IndexP { uint32_t rows, heads, dim, keys; float scale; uint32_t use_cand, cand_blocks_per_row, block_size; };
struct BeDS41SplitAttnP {
    uint32_t rows, heads, dim, raw_rows;
    uint32_t window, picks, pool_rows; float scale;
    uint32_t slots, blocks, window_blocks, pool_stride;
    uint32_t first, ratio, topk, pool_is_bf16;
};
struct BeDS41SplitMergeP { uint32_t rope, rotary; };
struct BeDS41AttendP {
    uint32_t rows, heads, raw_rows, window;
    uint32_t picks, pool_rows, rotary, write_f32;
    float scale; uint32_t pool_is_bf16, pad0, pad1;
};
struct BeDS41OGroupP { uint32_t rows, o_groups, o_lora_rank, group_in; };
struct BeDS41EngramP { uint32_t rows, dim, hc; float eps, inv_dim, inv_sqrt_dim; };
struct BeDS41EngramGatherP { uint32_t num_lookups, head_dim, codec, table_rows, use_row_ids, pad0, pad1, pad2; };
struct BeDS41MarkovP { uint32_t vocab, rank, mode, per_block; };
struct BeDS41Proxy2P { uint32_t vocab, K, rows, group_size, words, groups, bits, gsh; };
struct BeDS41RescoreP {
    uint32_t rows, vocab, hidden, rank, anchor, shortlist_k;
    float conf_bias; uint32_t aff_bits, aff_gsh, aff_wpr, has_conf, pad0;
};
struct BeDS41FillCiP { uint32_t M, picks, pool_rows, start_pos, ratio, pad0; };
struct BeDS41SwaP { uint32_t M, SWA, HD, start_pos, save_undo, undo_layer_off; };
struct BeDS41SwaUndoP { uint32_t n_commit, vm, SWA, HD, base_pos, undo_layer_off; };
struct BeDS41OTrP { uint32_t M, o_grp, dim, pad0; };
struct BeDS41SortRoutesP { uint32_t routes, n_exp, I, D; };
struct BeDS41Mx8LinP { uint32_t M, N, K, out_mode, head_dim, rotary, start_pos, rows_per_sg; };
struct BeDS41Mx8ShGuP { uint32_t M, N, K; float swiglu_limit; };
struct BeDS41Bf16LinP { uint32_t M, N, K, out_mode; };
struct BeDS41AffLinP { uint32_t M, N, K, bits, gs_shift, wpr, write_logits, write_argmax; };
struct BeDS41ArgmaxP { uint32_t M, V, parts, pad0; };
struct BeDS41JangRotDecP { uint32_t M, K, experts, topk, outliers, has_cs, has_outliers, use_h32, is_down, pad0, pad1, pad2; };
struct BeDS41DedupM8P { uint32_t routes, experts, tgs_gu, tgs_dn; };
struct BeDS41DspGatherP { uint32_t cnt, from, SWA, D3; };
struct BeDS41MarkovCsP { uint32_t vocab, rank, parts, slot; };
struct BeDS41QuantRowI8P { uint32_t M, K, is_bf, pad0; };
struct BeDS41RouterFusedP { uint32_t M, E, K, topk, norm_topk; float scale; uint32_t is_f32, pad0; };
struct BeDS41NaxMx8DenseP { uint32_t M, N, K, pad0; };
struct BeDS41NaxMx8OGrpP { uint32_t M, o_groups, o_lora, grp_in; };
struct BeDS41NaxAffP { uint32_t M, N, K, bits, gsh, wpr, has_bias, pad0; };
struct BeDS41NaxRouterP { uint32_t M, E, K, topk, norm_topk; float scale; uint32_t pad0, pad1; };

#ifdef __OBJC__
/* ============================================================================
 * `BeMetalDS41` — Complete Metal 4.0 NAX + Metal 3.2 GOLD Pipeline & Dispatcher
 * ============================================================================ */

struct BeMetalDS41 {
    id<MTLDevice> dev = nil;
    bool has_m5_nax = false;
    BeDS41Config cfg;
    BeJangTq2Config jangtq2_cfg;

    /* Metal 3.2 GOLD pipelines */
    id<MTLComputePipelineState> p_jang_rot = nil;
    id<MTLComputePipelineState> p_m3_jang_moe = nil;
    id<MTLComputePipelineState> p_jang_pair_m1 = nil;
    id<MTLComputePipelineState> p_jang_pair_m8 = nil;
    id<MTLComputePipelineState> p_jang_down_m1 = nil;
    id<MTLComputePipelineState> p_jang_down_m8 = nil;

    id<MTLComputePipelineState> p_m3_fp4_moe = nil;
    id<MTLComputePipelineState> p_fp4_pair_m1 = nil;
    id<MTLComputePipelineState> p_fp4_pair_m8 = nil;
    id<MTLComputePipelineState> p_fp4_down_m1 = nil;
    id<MTLComputePipelineState> p_fp4_down_m8 = nil;

    id<MTLComputePipelineState> p_router = nil;
    id<MTLComputePipelineState> p_hc_up_mix = nil;
    id<MTLComputePipelineState> p_hc_down_sinkhorn = nil;
    id<MTLComputePipelineState> p_dsa_topk_512 = nil;
    id<MTLComputePipelineState> p_dsa_select_merge = nil;
    id<MTLComputePipelineState> p_m3_dsa_index = nil;
    id<MTLComputePipelineState> p_attend_split_dec = nil;
    id<MTLComputePipelineState> p_attend_split_mrg = nil;
    id<MTLComputePipelineState> p_m3_attend = nil;
    id<MTLComputePipelineState> p_o_group_proj = nil;
    id<MTLComputePipelineState> p_engram_gate = nil;
    id<MTLComputePipelineState> p_engram_gather_dequant = nil;
    id<MTLComputePipelineState> p_build_proxy2_aff = nil;
    id<MTLComputePipelineState> p_dspark_proxy2 = nil;
    id<MTLComputePipelineState> p_dspark_top32 = nil;
    id<MTLComputePipelineState> p_dspark_rescore = nil;
    id<MTLComputePipelineState> p_dspark_conf_scores = nil;
    id<MTLComputePipelineState> p_init_h4_f32 = nil;
    id<MTLComputePipelineState> p_f32_to_bf16 = nil;
    id<MTLComputePipelineState> p_bf16_to_f32 = nil;
    id<MTLComputePipelineState> p_rmsnorm_bf16 = nil;
    id<MTLComputePipelineState> p_rope_tail64 = nil;
    id<MTLComputePipelineState> p_hc_post_expand = nil;
    id<MTLComputePipelineState> p_hc_final_col = nil;
    id<MTLComputePipelineState> p_kv_comp_fin = nil;
    id<MTLComputePipelineState> p_swiglu_clamp10 = nil;
    id<MTLComputePipelineState> p_add_f32_bf16 = nil;
    id<MTLComputePipelineState> p_moe_sum_topk_bf16 = nil;
    id<MTLComputePipelineState> p_capture_tap = nil;
    id<MTLComputePipelineState> p_moe_pf_scatter = nil;

    /* Extreme Roofline Metal 3.2 pipelines */
    id<MTLComputePipelineState> p_moe_pf_gather_f32 = nil;
    id<MTLComputePipelineState> p_dsa_fill_ci = nil;
    id<MTLComputePipelineState> p_swa_commit_linear = nil;
    id<MTLComputePipelineState> p_swa_compact_linear = nil;
    id<MTLComputePipelineState> p_swa_stage_linear = nil;
    id<MTLComputePipelineState> p_swa_reset_linear_from_cat = nil;
    id<MTLComputePipelineState> p_o_tr_in = nil;
    id<MTLComputePipelineState> p_o_tr_out = nil;
    id<MTLComputePipelineState> p_moe_sort_routes = nil;
    id<MTLComputePipelineState> p_hc_up_mix_fast = nil;
    id<MTLComputePipelineState> p_hc_up_mix_prefill = nil;
    id<MTLComputePipelineState> p_hc_down_sinkhorn_col = nil;
    id<MTLComputePipelineState> p_mx8_lin_m1 = nil;
    id<MTLComputePipelineState> p_mx8_lin_m1_1r = nil;
    id<MTLComputePipelineState> p_mx8_lin_m1_s16 = nil;
    id<MTLComputePipelineState> p_mx8_sh_gu_m1 = nil;
    id<MTLComputePipelineState> p_mx8_ogrp_m1 = nil;
    id<MTLComputePipelineState> p_mx8_lin_m1_m8 = nil;
    id<MTLComputePipelineState> p_mx8_sh_gu_m1_m8 = nil;
    id<MTLComputePipelineState> p_mx8_ogrp_m1_m8 = nil;
    id<MTLComputePipelineState> p_mx8_lin_mc[9] = {};
    id<MTLComputePipelineState> p_mx8_sh_gu_mc[9] = {};
    id<MTLComputePipelineState> p_mx8_ogrp_mc[9] = {};
    id<MTLComputePipelineState> p_bf16_lin_m1_m8 = nil;
    id<MTLComputePipelineState> p_aff_lin_m1_m8 = nil;
    id<MTLComputePipelineState> p_argmax_s1 = nil;
    id<MTLComputePipelineState> p_argmax_red = nil;
    id<MTLComputePipelineState> p_jang_rot_dec = nil;
    id<MTLComputePipelineState> p_moe_dedup_m8 = nil;
    id<MTLComputePipelineState> p_moe_dedup_scat = nil;
    id<MTLComputePipelineState> p_jang_pair_fast[7] = { nil, nil, nil, nil, nil, nil, nil };
    id<MTLComputePipelineState> p_jang_down_fast[7] = { nil, nil, nil, nil, nil, nil, nil };
    id<MTLComputePipelineState> p_jang_pair_dedup[7] = { nil, nil, nil, nil, nil, nil, nil };
    id<MTLComputePipelineState> p_jang_down_dedup[7] = { nil, nil, nil, nil, nil, nil, nil };
    id<MTLComputePipelineState> p_dsp_gather_taps = nil;
    id<MTLComputePipelineState> p_dsp_mk_l2 = nil;
    id<MTLComputePipelineState> p_dsp_mk_cs_seed = nil;
    id<MTLComputePipelineState> p_dsp_mk_cs_pruned = nil;
    id<MTLComputePipelineState> p_dsp_mk_cs_reduce = nil;
    id<MTLComputePipelineState> p_quant_x_row_i8 = nil;
    id<MTLComputePipelineState> p_jang_rot_q8 = nil;
    id<MTLComputePipelineState> p_router_fused_part_m1 = nil;
    id<MTLComputePipelineState> p_router_fused_part = nil;
    id<MTLComputePipelineState> p_router_fused_reduce = nil;
    id<MTLComputePipelineState> p_moe_q1_0_gu = nil;
    id<MTLComputePipelineState> p_moe_q1_0_dn = nil;
    id<MTLComputePipelineState> p_off_jang_pair = nil;
    id<MTLComputePipelineState> p_off_jang_down = nil;
    id<MTLComputePipelineState> p_off_jang_pair_fast[7] = { nil, nil, nil, nil, nil, nil, nil };
    id<MTLComputePipelineState> p_off_jang_down_fast[7] = { nil, nil, nil, nil, nil, nil, nil };
    id<MTLComputePipelineState> p_off_fp4_pair = nil;
    id<MTLComputePipelineState> p_off_fp4_down = nil;
    id<MTLComputePipelineState> p_off_q1_0_gu = nil;
    id<MTLComputePipelineState> p_off_q1_0_dn = nil;

    /* Metal 4.0 NAX pipelines (Apple10 M5) */
    id<MTLComputePipelineState> p_nax_nvfp4_bm64 = nil;
    id<MTLComputePipelineState> p_nax_mxfp4_bm64 = nil;
    id<MTLComputePipelineState> p_nax_fp4_gu_bm64 = nil;
    id<MTLComputePipelineState> p_nax_dsa_index = nil;
    id<MTLComputePipelineState> p_nax_dsa_index_bq4 = nil;
    id<MTLComputePipelineState> p_nax_attend = nil;
    id<MTLComputePipelineState> p_nax_mx8_i8_bm64 = nil;
    id<MTLComputePipelineState> p_nax_mx8_i8_bm128 = nil;
    id<MTLComputePipelineState> p_nax_mx8_ogrp_i8_bm64 = nil;
    id<MTLComputePipelineState> p_nax_mx8_ogrp_i8_bm128 = nil;
    id<MTLComputePipelineState> p_nax_mx8_bf16_bm16 = nil;
    id<MTLComputePipelineState> p_nax_mx8_bf16_bm16_bn32 = nil;
    id<MTLComputePipelineState> p_nax_mx8_ogrp_bf16_bm16 = nil;
    id<MTLComputePipelineState> p_nax_mx8_bf16_bm64 = nil;
    id<MTLComputePipelineState> p_nax_mx8_ogrp = nil;
    id<MTLComputePipelineState> p_nax_hc_prefill = nil;
    id<MTLComputePipelineState> p_nax_aff_bf16_bm16 = nil;
    id<MTLComputePipelineState> p_nax_aff_bf16_bm64 = nil;
    id<MTLComputePipelineState> p_nax_router_part = nil;
    id<MTLComputePipelineState> p_nax_router_fused = nil;
    id<MTLComputePipelineState> p_nax_jang_gu_bm16[16] = {};
    id<MTLComputePipelineState> p_nax_jang_dn_bm16[16] = {};
    id<MTLComputePipelineState> p_nax_jang_gu_bn128[16] = {};
    id<MTLComputePipelineState> p_nax_jang_dn_bn128[16] = {};
    id<MTLBuffer> b_jt_lut[16] = {};

    static bool detect_m5_nax(id<MTLDevice> device) {
        if (be_metal_emulate_no_nax()) return false;
        if (!device) return false;
        const char *name = [[device name] UTF8String];
        if (name && std::strstr(name, "M5")) return true;
        char hw[128] = {0};
        size_t sz = sizeof(hw) - 1;
        if (::sysctlbyname("hw.model", hw, &sz, nullptr, 0) == 0) {
            const char *q = hw;
            while (*q && !(*q >= '0' && *q <= '9')) ++q;
            if (*q) {
                int gen = std::atoi(q);
                if (gen >= 17) return true;
            }
        }
        return false;
    }

    template <typename AotCacheT = void>
    bool init(id<MTLDevice> device, AotCacheT *aot_cache = nullptr) {
        dev = device;
        if (!dev) return false;

        NSError *err = nil;
        id<MTLLibrary> lib3 = nil;
        if constexpr (!std::is_void_v<AotCacheT>) {
            if (aot_cache) {
                lib3 = aot_cache->load_library("deepseek_v41", kMetalDS41M3MSL, false, false, true, nullptr, &err);
            }
        }
        if (!lib3) {
            MTLCompileOptions *opt3 = [MTLCompileOptions new];
            if (@available(macOS 15.0, iOS 18.0, *)) {
                opt3.languageVersion = MTLLanguageVersion3_2;
            } else {
                opt3.languageVersion = MTLLanguageVersion3_1;
            }
            lib3 = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalDS41M3MSL]
                                     options:opt3 error:&err];
        }
        if (!lib3) {
            fprintf(stderr, "[BeMetalDS41] Metal 3.2 compile error: %s\n",
                    err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }

        auto mk_pso = [&](id<MTLLibrary> lib, const char *unit_name, const char *fn_name, bool is_nax) -> id<MTLComputePipelineState> {
            if constexpr (!std::is_void_v<AotCacheT>) {
                if (aot_cache) {
                    id<MTLComputePipelineState> ps = aot_cache->get_pso(unit_name, lib, fn_name, is_nax);
                    if (ps) return ps;
                }
            }
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:fn_name]];
            if (!fn) {
                fprintf(stderr, "[BeMetalDS41] Missing function: %s\n", fn_name);
                return nil;
            }
            NSError *pe = nil;
            id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&pe];
            if (!ps && pe) {
                fprintf(stderr, "[BeMetalDS41] PSO error (%s): %s\n", fn_name,
                        [[pe localizedDescription] UTF8String]);
            }
            return ps;
        };

        p_jang_rot       = mk_pso(lib3, "deepseek_v41", "be_ds41_jangtq2_rot_h128", false);
        p_m3_jang_moe    = mk_pso(lib3, "deepseek_v41", "be_m3_ds41_jangtq2_moe_h8x8", false);
        p_jang_pair_m1   = mk_pso(lib3, "deepseek_v41", "be_ds41_jangtq2_moe_pair_swiglu_m1", false);
        p_jang_pair_m8   = mk_pso(lib3, "deepseek_v41", "be_ds41_jangtq2_moe_pair_swiglu_m8", false);
        p_jang_down_m1   = mk_pso(lib3, "deepseek_v41", "be_ds41_jangtq2_moe_down_combine_m1", false);
        p_jang_down_m8   = mk_pso(lib3, "deepseek_v41", "be_ds41_jangtq2_moe_down_combine_m8", false);

        p_m3_fp4_moe     = mk_pso(lib3, "deepseek_v41", "be_m3_ds41_fp4_moe_h8x8", false);
        p_fp4_pair_m1    = mk_pso(lib3, "deepseek_v41", "be_ds41_fp4_moe_pair_swiglu_m1", false);
        p_fp4_pair_m8    = mk_pso(lib3, "deepseek_v41", "be_ds41_fp4_moe_pair_swiglu_m8", false);
        p_fp4_down_m1    = mk_pso(lib3, "deepseek_v41", "be_ds41_fp4_moe_down_combine_m1", false);
        p_fp4_down_m8    = mk_pso(lib3, "deepseek_v41", "be_ds41_fp4_moe_down_combine_m8", false);

        p_router         = mk_pso(lib3, "deepseek_v41", "be_ds41_router_sqrtsoftplus_noaux_tc", false);
        p_hc_up_mix      = mk_pso(lib3, "deepseek_v41", "be_ds41_hc_up_mix", false);
        p_hc_down_sinkhorn = mk_pso(lib3, "deepseek_v41", "be_ds41_hc_down_sinkhorn", false);
        p_dsa_topk_512   = mk_pso(lib3, "deepseek_v41", "be_ds41_dsa_topk_512", false);
        p_dsa_select_merge = mk_pso(lib3, "deepseek_v41", "be_ds41_dsa_select_merge", false);
        p_m3_dsa_index   = mk_pso(lib3, "deepseek_v41", "be_m3_ds41_dsa_index_h8x8", false);
        p_attend_split_dec = mk_pso(lib3, "deepseek_v41", "be_ds41_attend_split_decode", false);
        p_attend_split_mrg = mk_pso(lib3, "deepseek_v41", "be_ds41_attend_split_merge", false);
        p_m3_attend      = mk_pso(lib3, "deepseek_v41", "be_m3_ds41_attend_h8x8", false);
        p_o_group_proj   = mk_pso(lib3, "deepseek_v41", "be_ds41_o_group_proj", false);
        p_engram_gate    = mk_pso(lib3, "deepseek_v41", "be_ds41_engram_gate", false);
        p_engram_gather_dequant = mk_pso(lib3, "deepseek_v41", "be_ds41_engram_gather_dequant", false);
        p_build_proxy2_aff = mk_pso(lib3, "deepseek_v41", "be_ds41_build_proxy2_from_aff", false);
        p_dspark_proxy2  = mk_pso(lib3, "deepseek_v41", "be_ds41_dspark_proxy2_logits", false);
        p_dspark_top32   = mk_pso(lib3, "deepseek_v41", "be_ds41_dspark_top32_shortlist", false);
        p_dspark_rescore = mk_pso(lib3, "deepseek_v41", "be_ds41_dspark_proxy_rescore", false);
        p_dspark_conf_scores = mk_pso(lib3, "deepseek_v41", "be_ds41_dspark_conf_scores", false);
        p_init_h4_f32    = mk_pso(lib3, "deepseek_v41", "be_ds41_init_h4_f32", false);
        p_f32_to_bf16    = mk_pso(lib3, "deepseek_v41", "be_ds41_f32_to_bf16", false);
        p_bf16_to_f32    = mk_pso(lib3, "deepseek_v41", "be_ds41_bf16_to_f32", false);
        p_rmsnorm_bf16   = mk_pso(lib3, "deepseek_v41", "be_ds41_rmsnorm_bf16", false);
        p_rope_tail64    = mk_pso(lib3, "deepseek_v41", "be_ds41_rope_tail64_bf16", false);
        p_hc_post_expand = mk_pso(lib3, "deepseek_v41", "be_ds41_hc_post_expand_only", false);
        p_hc_final_col   = mk_pso(lib3, "deepseek_v41", "be_ds41_hc_final_collapse_norm", false);
        p_kv_comp_fin    = mk_pso(lib3, "deepseek_v41", "be_ds41_kv_compress_finalize", false);
        p_swiglu_clamp10 = mk_pso(lib3, "deepseek_v41", "be_ds41_swiglu_clamp10_f32", false);
        p_add_f32_bf16   = mk_pso(lib3, "deepseek_v41", "be_ds41_add_f32_to_bf16", false);
        p_moe_sum_topk_bf16 = mk_pso(lib3, "deepseek_v41", "be_ds41_moe_sum_topk_bf16", false);
        p_capture_tap    = mk_pso(lib3, "deepseek_v41", "be_ds41_capture_mean_tap", false);
        p_moe_pf_scatter = mk_pso(lib3, "deepseek_v41", "be_ds41_moe_prefill_scatter_add", false);

        p_moe_pf_gather_f32 = mk_pso(lib3, "deepseek_v41", "be_ds41_moe_pf_gather_f32_to_bf16", false);
        p_dsa_fill_ci    = mk_pso(lib3, "deepseek_v41", "be_ds41_dsa_fill_direct_ci", false);
        p_swa_commit_linear = mk_pso(lib3, "deepseek_v41", "be_ds41_swa_commit_linear", false);
        p_swa_compact_linear = mk_pso(lib3, "deepseek_v41", "be_ds41_swa_compact_linear", false);
        p_swa_stage_linear = mk_pso(lib3, "deepseek_v41", "be_ds41_swa_stage_linear", false);
        p_swa_reset_linear_from_cat = mk_pso(lib3, "deepseek_v41", "be_ds41_swa_reset_linear_from_cat", false);
        p_o_tr_in        = mk_pso(lib3, "deepseek_v41", "be_ds41_o_group_transpose_in_bf16_to_f32", false);
        p_o_tr_out       = mk_pso(lib3, "deepseek_v41", "be_ds41_o_group_transpose_out_f32", false);
        p_moe_sort_routes= mk_pso(lib3, "deepseek_v41", "be_ds41_moe_sort_routes", false);
        p_hc_up_mix_fast = mk_pso(lib3, "deepseek_v41", "be_ds41_hc_up_mix_fast", false);
        p_hc_up_mix_prefill = mk_pso(lib3, "deepseek_v41", "be_ds41_hc_up_mix_prefill", false);
        p_hc_down_sinkhorn_col = mk_pso(lib3, "deepseek_v41", "be_ds41_hc_down_sinkhorn_collapse", false);
        p_mx8_lin_m1     = mk_pso(lib3, "deepseek_v41", "be_ds41_mxfp8_gemv_m1", false);
        p_mx8_lin_m1_1r  = mk_pso(lib3, "deepseek_v41", "be_ds41_mxfp8_gemv_m1_1r", false);
        p_mx8_lin_m1_s16 = mk_pso(lib3, "deepseek_v41", "be_ds41_mxfp8_gemv_m1_s16", false);
        p_mx8_sh_gu_m1   = mk_pso(lib3, "deepseek_v41", "be_ds41_mxfp8_sh_gu_m1", false);
        p_mx8_ogrp_m1    = mk_pso(lib3, "deepseek_v41", "be_ds41_mxfp8_o_grp_m1", false);
        p_mx8_lin_m1_m8  = mk_pso(lib3, "deepseek_v41", "be_ds41_mxfp8_gemv_m1_m8", false);
        p_mx8_sh_gu_m1_m8= mk_pso(lib3, "deepseek_v41", "be_ds41_mxfp8_sh_gu_swiglu_m1_m8", false);
        p_mx8_ogrp_m1_m8 = mk_pso(lib3, "deepseek_v41", "be_ds41_mxfp8_o_grp_m1_m8", false);
        {
            static const char *kLinMc[9]  = { nullptr, nullptr, "be_ds41_mxfp8_gemv_mc2", "be_ds41_mxfp8_gemv_mc3", "be_ds41_mxfp8_gemv_mc4", "be_ds41_mxfp8_gemv_mc5", "be_ds41_mxfp8_gemv_mc6", "be_ds41_mxfp8_gemv_mc7", "be_ds41_mxfp8_gemv_mc8" };
            static const char *kShMc[9]   = { nullptr, nullptr, "be_ds41_mxfp8_sh_gu_mc2", "be_ds41_mxfp8_sh_gu_mc3", "be_ds41_mxfp8_sh_gu_mc4", "be_ds41_mxfp8_sh_gu_mc5", "be_ds41_mxfp8_sh_gu_mc6", "be_ds41_mxfp8_sh_gu_mc7", "be_ds41_mxfp8_sh_gu_mc8" };
            static const char *kOgrpMc[9] = { nullptr, nullptr, "be_ds41_mxfp8_o_grp_mc2", "be_ds41_mxfp8_o_grp_mc3", "be_ds41_mxfp8_o_grp_mc4", "be_ds41_mxfp8_o_grp_mc5", "be_ds41_mxfp8_o_grp_mc6", "be_ds41_mxfp8_o_grp_mc7", "be_ds41_mxfp8_o_grp_mc8" };
            for (uint32_t cm = 2u; cm <= 8u; ++cm) {
                p_mx8_lin_mc[cm]   = mk_pso(lib3, "deepseek_v41", kLinMc[cm], false);
                p_mx8_sh_gu_mc[cm] = mk_pso(lib3, "deepseek_v41", kShMc[cm], false);
                p_mx8_ogrp_mc[cm]  = mk_pso(lib3, "deepseek_v41", kOgrpMc[cm], false);
            }
        }
        p_bf16_lin_m1_m8 = mk_pso(lib3, "deepseek_v41", "be_ds41_bf16_gemv_m1_m8", false);
        p_aff_lin_m1_m8  = mk_pso(lib3, "deepseek_v41", "be_ds41_aff_gemv_m1_m8", false);
        p_argmax_s1      = mk_pso(lib3, "deepseek_v41", "be_ds41_argmax_rows_stage1", false);
        p_argmax_red     = mk_pso(lib3, "deepseek_v41", "be_ds41_argmax_rows_reduce", false);
        p_jang_rot_dec   = mk_pso(lib3, "deepseek_v41", "be_ds41_jangtq2_rot_dec", false);
        p_moe_dedup_m8   = mk_pso(lib3, "deepseek_v41", "be_ds41_moe_dedup_m8", false);
        p_moe_dedup_scat = mk_pso(lib3, "deepseek_v41", "be_ds41_moe_dedup_scatter", false);
        p_jang_pair_fast[2] = mk_pso(lib3, "deepseek_v41", "be_ds41_jangtq2_pair_fast_b2", false);
        p_jang_pair_fast[3] = mk_pso(lib3, "deepseek_v41", "be_ds41_jangtq2_pair_fast_b3", false);
        p_jang_pair_fast[4] = mk_pso(lib3, "deepseek_v41", "be_ds41_jangtq2_pair_fast_b4", false);
        p_jang_pair_fast[5] = mk_pso(lib3, "deepseek_v41", "be_ds41_jangtq2_pair_fast_b5", false);
        p_jang_pair_fast[6] = mk_pso(lib3, "deepseek_v41", "be_ds41_jangtq2_pair_fast_b6", false);
        p_jang_down_fast[2] = mk_pso(lib3, "deepseek_v41", "be_ds41_jangtq2_down_fast_b2", false);
        p_jang_down_fast[3] = mk_pso(lib3, "deepseek_v41", "be_ds41_jangtq2_down_fast_b3", false);
        p_jang_down_fast[4] = mk_pso(lib3, "deepseek_v41", "be_ds41_jangtq2_down_fast_b4", false);
        p_jang_down_fast[5] = mk_pso(lib3, "deepseek_v41", "be_ds41_jangtq2_down_fast_b5", false);
        p_jang_down_fast[6] = mk_pso(lib3, "deepseek_v41", "be_ds41_jangtq2_down_fast_b6", false);
        p_jang_pair_dedup[2] = mk_pso(lib3, "deepseek_v41", "be_ds41_jangtq2_pair_dedup_b2", false);
        p_jang_pair_dedup[3] = mk_pso(lib3, "deepseek_v41", "be_ds41_jangtq2_pair_dedup_b3", false);
        p_jang_pair_dedup[4] = mk_pso(lib3, "deepseek_v41", "be_ds41_jangtq2_pair_dedup_b4", false);
        p_jang_pair_dedup[5] = mk_pso(lib3, "deepseek_v41", "be_ds41_jangtq2_pair_dedup_b5", false);
        p_jang_pair_dedup[6] = mk_pso(lib3, "deepseek_v41", "be_ds41_jangtq2_pair_dedup_b6", false);
        p_jang_down_dedup[2] = mk_pso(lib3, "deepseek_v41", "be_ds41_jangtq2_down_dedup_b2", false);
        p_jang_down_dedup[3] = mk_pso(lib3, "deepseek_v41", "be_ds41_jangtq2_down_dedup_b3", false);
        p_jang_down_dedup[4] = mk_pso(lib3, "deepseek_v41", "be_ds41_jangtq2_down_dedup_b4", false);
        p_jang_down_dedup[5] = mk_pso(lib3, "deepseek_v41", "be_ds41_jangtq2_down_dedup_b5", false);
        p_jang_down_dedup[6] = mk_pso(lib3, "deepseek_v41", "be_ds41_jangtq2_down_dedup_b6", false);
        p_dsp_gather_taps  = mk_pso(lib3, "deepseek_v41", "be_ds41_dspark_gather_taps", false);
        p_dsp_mk_l2        = mk_pso(lib3, "deepseek_v41", "be_ds41_dspark_markov_l2_norms", false);
        p_dsp_mk_cs_seed   = mk_pso(lib3, "deepseek_v41", "be_ds41_dspark_markov_cs_seed", false);
        p_dsp_mk_cs_pruned = mk_pso(lib3, "deepseek_v41", "be_ds41_dspark_markov_cs_pruned", false);
        p_dsp_mk_cs_reduce = mk_pso(lib3, "deepseek_v41", "be_ds41_dspark_markov_cs_reduce", false);
        p_quant_x_row_i8   = mk_pso(lib3, "deepseek_v41", "be_ds41_quant_x_row_i8", false);
        p_jang_rot_q8      = mk_pso(lib3, "deepseek_v41", "be_ds41_jangt_rot_q8", false);
        p_router_fused_part_m1 = mk_pso(lib3, "deepseek_v41", "be_ds41_router_fused_part_m1", false);
        p_router_fused_part    = mk_pso(lib3, "deepseek_v41", "be_ds41_router_fused_part", false);
        p_router_fused_reduce  = mk_pso(lib3, "deepseek_v41", "be_ds41_router_fused_reduce", false);
        p_moe_q1_0_gu         = mk_pso(lib3, "deepseek_v41", "be_ds41_moe_q1_0_gu", false);
        p_moe_q1_0_dn         = mk_pso(lib3, "deepseek_v41", "be_ds41_moe_q1_0_dn", false);
        p_off_jang_pair       = mk_pso(lib3, "deepseek_v41", "be_ds41_offload_jang_pair_swiglu", false);
        p_off_jang_down       = mk_pso(lib3, "deepseek_v41", "be_ds41_offload_jang_down_combine", false);
        p_off_jang_pair_fast[2] = mk_pso(lib3, "deepseek_v41", "be_ds41_offload_jang_pair_fast_b2", false);
        p_off_jang_pair_fast[3] = mk_pso(lib3, "deepseek_v41", "be_ds41_offload_jang_pair_fast_b3", false);
        p_off_jang_pair_fast[4] = mk_pso(lib3, "deepseek_v41", "be_ds41_offload_jang_pair_fast_b4", false);
        p_off_jang_pair_fast[5] = mk_pso(lib3, "deepseek_v41", "be_ds41_offload_jang_pair_fast_b5", false);
        p_off_jang_pair_fast[6] = mk_pso(lib3, "deepseek_v41", "be_ds41_offload_jang_pair_fast_b6", false);
        p_off_jang_down_fast[2] = mk_pso(lib3, "deepseek_v41", "be_ds41_offload_jang_down_fast_b2", false);
        p_off_jang_down_fast[3] = mk_pso(lib3, "deepseek_v41", "be_ds41_offload_jang_down_fast_b3", false);
        p_off_jang_down_fast[4] = mk_pso(lib3, "deepseek_v41", "be_ds41_offload_jang_down_fast_b4", false);
        p_off_jang_down_fast[5] = mk_pso(lib3, "deepseek_v41", "be_ds41_offload_jang_down_fast_b5", false);
        p_off_jang_down_fast[6] = mk_pso(lib3, "deepseek_v41", "be_ds41_offload_jang_down_fast_b6", false);
        p_off_fp4_pair        = mk_pso(lib3, "deepseek_v41", "be_ds41_offload_fp4_pair_swiglu", false);
        p_off_fp4_down        = mk_pso(lib3, "deepseek_v41", "be_ds41_offload_fp4_down_combine", false);
        p_off_q1_0_gu         = mk_pso(lib3, "deepseek_v41", "be_ds41_offload_q1_0_gu", false);
        p_off_q1_0_dn         = mk_pso(lib3, "deepseek_v41", "be_ds41_offload_q1_0_dn", false);

        /* 2. Compile Metal 4.0 NAX library on Apple10 M5 (unless BE_EMULATE_NO_NAX=1) */
        has_m5_nax = detect_m5_nax(dev);
        if (has_m5_nax) {
            NSError *e4 = nil;
            id<MTLLibrary> lib4 = nil;
            if constexpr (!std::is_void_v<AotCacheT>) {
                if (aot_cache) {
                    lib4 = aot_cache->load_library("deepseek_v41", kMetalDS41NaxMSL, true, false, true, nullptr, &e4);
                }
            }
            if (!lib4) {
                MTLCompileOptions *opt4 = [MTLCompileOptions new];
                opt4.languageVersion = (MTLLanguageVersion)0x40000;
                lib4 = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalDS41NaxMSL]
                                         options:opt4 error:&e4];
            }
            if (!lib4) {
                fprintf(stderr, "[BeMetalDS41] Metal 4.0 NAX compile error: %s\n",
                        e4 ? [[e4 localizedDescription] UTF8String] : "unknown");
                has_m5_nax = false;
            } else {
                p_nax_nvfp4_bm64        = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_nvfp4_moe_nax_bm64", true);
                p_nax_mxfp4_bm64        = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_mxfp4_moe_nax_bm64", true);
                p_nax_fp4_gu_bm64       = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_fp4_moe_gu_nax_bm64", true);
                p_nax_dsa_index         = mk_pso(lib4, "deepseek_v41", "be_ds41_dsa_index_nax", true);
                p_nax_dsa_index_bq4     = mk_pso(lib4, "deepseek_v41", "be_ds41_dsa_index_nax_bq4", true);
                p_nax_attend            = mk_pso(lib4, "deepseek_v41", "be_ds41_attend_nax", true);
                p_nax_mx8_i8_bm64       = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_mxfp8_i8_nax_bm64", true);
                p_nax_mx8_i8_bm128      = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_mxfp8_i8_nax_bm128", true);
                p_nax_mx8_ogrp_i8_bm64  = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_mxfp8_ogrp_i8_nax_bm64", true);
                p_nax_mx8_ogrp_i8_bm128 = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_mxfp8_ogrp_i8_nax_bm128", true);
                p_nax_mx8_bf16_bm16     = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_mxfp8_bf16_nax_bm16", true);
                p_nax_mx8_bf16_bm16_bn32 = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_mxfp8_bf16_nax_bm16_bn32", true);
                p_nax_mx8_ogrp_bf16_bm16 = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_mxfp8_ogrp_bf16_nax_bm16", true);
                p_nax_mx8_bf16_bm64     = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_mxfp8_bf16_nax_bm64", true);
                p_nax_mx8_ogrp          = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_mxfp8_o_grp_nax", true);
                p_nax_hc_prefill        = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_hc_prefill_nax", true);
                p_nax_aff_bf16_bm16     = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_aff_bf16_nax_bm16", true);
                p_nax_aff_bf16_bm64     = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_aff_bf16_nax_bm64", true);
                p_nax_router_part       = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_router_part_nax", true);
                p_nax_router_fused      = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_router_fused_topk_nax", true);
                p_nax_jang_gu_bm16[2]   = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_jang_gu_i8_bm16_b2", true);
                p_nax_jang_gu_bm16[3]   = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_jang_gu_i8_bm16_b3", true);
                p_nax_jang_gu_bm16[4]   = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_jang_gu_i8_bm16_b4", true);
                p_nax_jang_gu_bm16[5]   = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_jang_gu_i8_bm16_b5", true);
                p_nax_jang_gu_bm16[6]   = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_jang_gu_i8_bm16_b6", true);
                p_nax_jang_gu_bm16[12]  = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_jang_gu_i8_bm16_jh2", true);
                p_nax_jang_gu_bm16[13]  = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_jang_gu_i8_bm16_jh3", true);
                p_nax_jang_gu_bm16[14]  = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_jang_gu_i8_bm16_jh4", true);
                p_nax_jang_dn_bm16[2]   = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_jang_dn_i8_bm16_b2", true);
                p_nax_jang_dn_bm16[3]   = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_jang_dn_i8_bm16_b3", true);
                p_nax_jang_dn_bm16[4]   = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_jang_dn_i8_bm16_b4", true);
                p_nax_jang_dn_bm16[5]   = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_jang_dn_i8_bm16_b5", true);
                p_nax_jang_dn_bm16[6]   = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_jang_dn_i8_bm16_b6", true);
                p_nax_jang_dn_bm16[12]  = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_jang_dn_i8_bm16_jh2", true);
                p_nax_jang_dn_bm16[13]  = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_jang_dn_i8_bm16_jh3", true);
                p_nax_jang_dn_bm16[14]  = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_jang_dn_i8_bm16_jh4", true);
                p_nax_jang_gu_bn128[2]  = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_jang_gu_i8_bn128_b2", true);
                p_nax_jang_gu_bn128[3]  = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_jang_gu_i8_bn128_b3", true);
                p_nax_jang_gu_bn128[4]  = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_jang_gu_i8_bn128_b4", true);
                p_nax_jang_gu_bn128[5]  = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_jang_gu_i8_bn128_b5", true);
                p_nax_jang_gu_bn128[6]  = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_jang_gu_i8_bn128_b6", true);
                p_nax_jang_gu_bn128[12] = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_jang_gu_i8_bn128_jh2", true);
                p_nax_jang_gu_bn128[13] = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_jang_gu_i8_bn128_jh3", true);
                p_nax_jang_gu_bn128[14] = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_jang_gu_i8_bn128_jh4", true);
                p_nax_jang_dn_bn128[2]  = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_jang_dn_i8_bn128_b2", true);
                p_nax_jang_dn_bn128[3]  = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_jang_dn_i8_bn128_b3", true);
                p_nax_jang_dn_bn128[4]  = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_jang_dn_i8_bn128_b4", true);
                p_nax_jang_dn_bn128[5]  = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_jang_dn_i8_bn128_b5", true);
                p_nax_jang_dn_bn128[6]  = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_jang_dn_i8_bn128_b6", true);
                p_nax_jang_dn_bn128[12] = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_jang_dn_i8_bn128_jh2", true);
                p_nax_jang_dn_bn128[13] = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_jang_dn_i8_bn128_jh3", true);
                p_nax_jang_dn_bn128[14] = mk_pso(lib4, "deepseek_v41", "be_m5_ds41_jang_dn_i8_bn128_jh4", true);
                /* Precompute 8 KiB L1-constant 12-bit JANGT INT8 pair LUTs (b2..b6 = 40 KiB total, 0-ULP bit-exact!) */
                for (uint32_t cd = 2u; cd <= 6u; ++cd) {
                    b_jt_lut[cd] = [dev newBufferWithLength:4096u * sizeof(uint16_t) options:MTLResourceStorageModeShared];
                    uint16_t *dst = (uint16_t *)[b_jt_lut[cd] contents];
                    const uint32_t mult = be_ds41_jangt_mult(cd);
                    float m0 = 0.0f, m1 = 0.0f, s0 = 0.0f, s1 = 0.0f;
                    be_ds41_jangt_stats(cd, m0, m1, s0, s1);
                    const _Float16 isd0 = (_Float16)(s0 * 55.0f), isd1 = (_Float16)(s1 * 55.0f);
                    const _Float16 nmu0 = (_Float16)(-m0 * s0 * 55.0f), nmu1 = (_Float16)(-m1 * s1 * 55.0f);
                    for (uint32_t st = 0u; st < 4096u; ++st) {
                        const uint32_t raw_u = ((st * mult) & 0x8fff8fffu) | 0x30003000u;
                        const uint16_t h0_u = (uint16_t)(raw_u & 0xFFFFu), h1_u = (uint16_t)(raw_u >> 16u);
                        _Float16 rh0, rh1;
                        std::memcpy(&rh0, &h0_u, 2);
                        std::memcpy(&rh1, &h1_u, 2);
                        const _Float16 f0 = (_Float16)std::fma((double)rh0, (double)isd0, (double)nmu0);
                        const _Float16 f1 = (_Float16)std::fma((double)rh1, (double)isd1, (double)nmu1);
                        const int8_t c0 = (int8_t)(int)std::nearbyintf((float)f0);
                        const int8_t c1 = (int8_t)(int)std::nearbyintf((float)f1);
                        dst[st] = (uint16_t)((uint8_t)c0) | ((uint16_t)((uint8_t)c1) << 8u);
                    }
                }
            }
        }
        return (p_m3_jang_moe != nil && p_router != nil && p_hc_up_mix != nil && p_hc_down_sinkhorn != nil);
    }

    /* ---- Clean Production Dispatch Helpers ---- */

    void encode_router(id<MTLComputeCommandEncoder> enc,
                       id<MTLBuffer> logits, id<MTLBuffer> bias,
                       id<MTLBuffer> out_ids, id<MTLBuffer> out_weights,
                       uint32_t rows, uint32_t experts = 384u, uint32_t topk = 6u,
                       bool norm_topk = true, float scale = 1.5f) const {
        BeDS41RouterP p{rows, experts, topk, norm_topk ? 1u : 0u, scale};
        [enc setComputePipelineState:p_router];
        [enc setBuffer:logits offset:0 atIndex:0];
        [enc setBuffer:bias offset:0 atIndex:1];
        [enc setBuffer:out_ids offset:0 atIndex:2];
        [enc setBuffer:out_weights offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    /* Fused Router GEMM/GEMV + SqrtSoftplus + Bias + Top-K (eliminates router+topk chain!) */
    bool encode_router_fused(id<MTLComputeCommandEncoder> enc,
                             id<MTLBuffer> x_f32, id<MTLBuffer> x_bf16,
                             id<MTLBuffer> w_raw, bool w_is_f32,
                             id<MTLBuffer> bias,
                             id<MTLBuffer> rt_val, id<MTLBuffer> rt_sc,
                             id<MTLBuffer> out_ids, id<MTLBuffer> out_weights,
                             uint32_t rows, uint32_t experts, uint32_t K,
                             uint32_t topk = 6u, bool norm_topk = true,
                             float scale = 1.5f, bool concurrent_enc = false,
                             bool allow_m16_nax = false) const {
        if (has_m5_nax && !w_is_f32 && x_bf16 != nil && rows >= 32u && (K & 63u) == 0u &&
            topk <= 8u && p_nax_router_fused != nil) {
            BeDS41NaxRouterP np{rows, experts, K, topk, norm_topk ? 1u : 0u, scale, 0u, 0u};
            [enc setComputePipelineState:p_nax_router_fused];
            [enc setBuffer:x_bf16 offset:0 atIndex:0];
            [enc setBuffer:w_raw offset:0 atIndex:1];
            [enc setBuffer:bias offset:0 atIndex:2];
            [enc setBuffer:out_ids offset:0 atIndex:3];
            [enc setBuffer:out_weights offset:0 atIndex:4];
            [enc setBytes:&np length:sizeof(np) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((rows + 15u) / 16u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return true;
        }
        if (allow_m16_nax && has_m5_nax && !w_is_f32 && x_bf16 != nil && rows >= 4u && rows <= 16u && (K & 63u) == 0u &&
            experts <= 512u && topk <= 16u && p_nax_router_part != nil && p_router_fused_reduce != nil) {
            BeDS41NaxRouterP np{rows, experts, K, topk, norm_topk ? 1u : 0u, scale, 0u, 0u};
            [enc setComputePipelineState:p_nax_router_part];
            [enc setBuffer:x_bf16 offset:0 atIndex:0];
            [enc setBuffer:w_raw offset:0 atIndex:1];
            [enc setBuffer:bias offset:0 atIndex:2];
            [enc setBuffer:rt_val offset:0 atIndex:3];
            [enc setBuffer:rt_sc offset:0 atIndex:4];
            [enc setBytes:&np length:sizeof(np) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((experts + 15u) / 16u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            if (concurrent_enc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            BeDS41RouterFusedP rp{rows, experts, K, topk, norm_topk ? 1u : 0u, scale, 0u, 0u};
            [enc setComputePipelineState:p_router_fused_reduce];
            [enc setBuffer:rt_val offset:0 atIndex:0];
            [enc setBuffer:rt_sc offset:0 atIndex:1];
            [enc setBuffer:out_ids offset:0 atIndex:2];
            [enc setBuffer:out_weights offset:0 atIndex:3];
            [enc setBytes:&rp length:sizeof(rp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            return true;
        }
        if (rows <= 16u && (K & 7u) == 0u && experts <= 512u && topk <= 16u &&
            p_router_fused_part != nil && p_router_fused_reduce != nil) {
            BeDS41RouterFusedP rp{rows, experts, K, topk, norm_topk ? 1u : 0u, scale, w_is_f32 ? 1u : 0u, 0u};
            if (rows == 1u && p_router_fused_part_m1 != nil) {
                [enc setComputePipelineState:p_router_fused_part_m1];
                [enc setBuffer:w_raw offset:0 atIndex:0];
                [enc setBuffer:x_f32 offset:0 atIndex:1];
                [enc setBuffer:bias offset:0 atIndex:2];
                [enc setBuffer:rt_val offset:0 atIndex:3];
                [enc setBuffer:rt_sc offset:0 atIndex:4];
                [enc setBytes:&rp length:sizeof(rp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(experts, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else {
                [enc setComputePipelineState:p_router_fused_part];
                [enc setBuffer:w_raw offset:0 atIndex:0];
                [enc setBuffer:x_f32 offset:0 atIndex:1];
                [enc setBuffer:bias offset:0 atIndex:2];
                [enc setBuffer:rt_val offset:0 atIndex:3];
                [enc setBuffer:rt_sc offset:0 atIndex:4];
                [enc setBytes:&rp length:sizeof(rp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((experts + 3u) / 4u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            if (concurrent_enc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:p_router_fused_reduce];
            [enc setBuffer:rt_val offset:0 atIndex:0];
            [enc setBuffer:rt_sc offset:0 atIndex:1];
            [enc setBuffer:out_ids offset:0 atIndex:2];
            [enc setBuffer:out_weights offset:0 atIndex:3];
            [enc setBytes:&rp length:sizeof(rp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            return true;
        }
        return false;
    }

    void encode_hc_boundary(id<MTLComputeCommandEncoder> enc,
                            id<MTLBuffer> x_in, id<MTLBuffer> branch_in,
                            id<MTLBuffer> post_in, id<MTLBuffer> comb_in,
                            id<MTLBuffer> x_out, id<MTLBuffer> pre_in,
                            id<MTLBuffer> fn_w, id<MTLBuffer> collapsed,
                            id<MTLBuffer> partial, id<MTLBuffer> scale,
                            id<MTLBuffer> base, id<MTLBuffer> mixes_out,
                            id<MTLBuffer> pre_out, id<MTLBuffer> post_out,
                            id<MTLBuffer> comb_out, id<MTLBuffer> rms_w,
                            id<MTLBuffer> normed_out,
                            uint32_t rows, uint32_t dim, bool do_expand,
                            uint32_t sinkhorn_iters = 20u,
                            float rms_eps = 1e-20f, float hc_eps = 1e-6f) const {
        uint32_t groups = dim / 64u;
        BeDS41HcMixP pm{rows, dim, do_expand ? 1u : 0u, groups};
        [enc setComputePipelineState:p_hc_up_mix];
        [enc setBuffer:x_in offset:0 atIndex:0];
        [enc setBuffer:branch_in offset:0 atIndex:1];
        [enc setBuffer:post_in offset:0 atIndex:2];
        [enc setBuffer:comb_in offset:0 atIndex:3];
        [enc setBuffer:x_out offset:0 atIndex:4];
        [enc setBuffer:pre_in offset:0 atIndex:5];
        [enc setBuffer:fn_w offset:0 atIndex:6];
        [enc setBuffer:collapsed offset:0 atIndex:7];
        [enc setBuffer:partial offset:0 atIndex:8];
        [enc setBytes:&pm length:sizeof(pm) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(groups, rows, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        BeDS41HcSinkP ps{rows, dim, groups, sinkhorn_iters, rms_eps, hc_eps};
        [enc setComputePipelineState:p_hc_down_sinkhorn];
        [enc setBuffer:partial offset:0 atIndex:0];
        [enc setBuffer:scale offset:0 atIndex:1];
        [enc setBuffer:base offset:0 atIndex:2];
        [enc setBuffer:mixes_out offset:0 atIndex:3];
        [enc setBuffer:pre_out offset:0 atIndex:4];
        [enc setBuffer:post_out offset:0 atIndex:5];
        [enc setBuffer:comb_out offset:0 atIndex:6];
        [enc setBuffer:collapsed offset:0 atIndex:7];
        [enc setBuffer:rms_w offset:0 atIndex:8];
        [enc setBuffer:normed_out offset:0 atIndex:9];
        [enc setBytes:&ps length:sizeof(ps) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encode_hc_boundary_fused(id<MTLComputeCommandEncoder> enc,
                                  id<MTLBuffer> x_in, id<MTLBuffer> branch_in,
                                  id<MTLBuffer> post_in, id<MTLBuffer> comb_in,
                                  id<MTLBuffer> x_out, id<MTLBuffer> pre_in,
                                  id<MTLBuffer> fn_w, id<MTLBuffer> collapsed,
                                  id<MTLBuffer> partial, id<MTLBuffer> scale,
                                  id<MTLBuffer> base, id<MTLBuffer> mixes_out,
                                  id<MTLBuffer> pre_out, id<MTLBuffer> post_out,
                                  id<MTLBuffer> comb_out, id<MTLBuffer> rms_w,
                                  id<MTLBuffer> normed_f32_out, id<MTLBuffer> normed_bf16_out,
                                  uint32_t rows, uint32_t dim, bool do_expand,
                                  bool concurrent_enc = false,
                                  uint32_t sinkhorn_iters = 20u,
                                  float rms_eps = 1e-20f, float hc_eps = 1e-6f) const {
        uint32_t groups = dim / 64u;
        const bool use_nax_hc = (has_m5_nax && rows >= 32u && (dim % 512u) == 0u && p_nax_hc_prefill != nil);
        if (use_nax_hc) {
            groups = (rows >= 512u) ? 8u : 16u;
        }
        BeDS41HcMixP pm{rows, dim, do_expand ? 1u : 0u, groups};
        if (use_nax_hc) {
            [enc setComputePipelineState:p_nax_hc_prefill];
            [enc setBuffer:x_in offset:0 atIndex:0];
            [enc setBuffer:branch_in offset:0 atIndex:1];
            [enc setBuffer:post_in offset:0 atIndex:2];
            [enc setBuffer:comb_in offset:0 atIndex:3];
            [enc setBuffer:x_out offset:0 atIndex:4];
            [enc setBuffer:fn_w offset:0 atIndex:5];
            [enc setBuffer:partial offset:0 atIndex:6];
            [enc setBytes:&pm length:sizeof(pm) atIndex:7];
            [enc setBuffer:pre_in offset:0 atIndex:8];
            [enc setBuffer:collapsed offset:0 atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(groups, (rows + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if ((dim & 63u) == 0u && rows > 16u && p_hc_up_mix_prefill != nil) {
            [enc setComputePipelineState:p_hc_up_mix_prefill];
            [enc setBuffer:x_in offset:0 atIndex:0];
            [enc setBuffer:branch_in offset:0 atIndex:1];
            [enc setBuffer:post_in offset:0 atIndex:2];
            [enc setBuffer:comb_in offset:0 atIndex:3];
            [enc setBuffer:x_out offset:0 atIndex:4];
            [enc setBuffer:fn_w offset:0 atIndex:5];
            [enc setBuffer:partial offset:0 atIndex:6];
            [enc setBytes:&pm length:sizeof(pm) atIndex:7];
            [enc setBuffer:pre_in offset:0 atIndex:8];
            [enc setBuffer:collapsed offset:0 atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(groups, (rows + 31u) / 32u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if ((dim & 63u) == 0u && p_hc_up_mix_fast != nil) {
            [enc setComputePipelineState:p_hc_up_mix_fast];
            [enc setBuffer:x_in offset:0 atIndex:0];
            [enc setBuffer:branch_in offset:0 atIndex:1];
            [enc setBuffer:post_in offset:0 atIndex:2];
            [enc setBuffer:comb_in offset:0 atIndex:3];
            [enc setBuffer:x_out offset:0 atIndex:4];
            [enc setBuffer:fn_w offset:0 atIndex:5];
            [enc setBuffer:partial offset:0 atIndex:6];
            [enc setBytes:&pm length:sizeof(pm) atIndex:7];
            [enc setBuffer:pre_in offset:0 atIndex:8];
            [enc setBuffer:collapsed offset:0 atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(groups, (rows + 7u) / 8u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:p_hc_up_mix];
            [enc setBuffer:x_in offset:0 atIndex:0];
            [enc setBuffer:branch_in offset:0 atIndex:1];
            [enc setBuffer:post_in offset:0 atIndex:2];
            [enc setBuffer:comb_in offset:0 atIndex:3];
            [enc setBuffer:x_out offset:0 atIndex:4];
            [enc setBuffer:pre_in offset:0 atIndex:5];
            [enc setBuffer:fn_w offset:0 atIndex:6];
            [enc setBuffer:collapsed offset:0 atIndex:7];
            [enc setBuffer:partial offset:0 atIndex:8];
            [enc setBytes:&pm length:sizeof(pm) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(groups, rows, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        if (concurrent_enc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        BeDS41HcSinkP ps{rows, dim, groups, sinkhorn_iters, rms_eps, hc_eps};
        [enc setComputePipelineState:p_hc_down_sinkhorn_col];
        [enc setBuffer:partial offset:0 atIndex:0];
        [enc setBuffer:scale offset:0 atIndex:1];
        [enc setBuffer:base offset:0 atIndex:2];
        [enc setBuffer:mixes_out offset:0 atIndex:3];
        [enc setBuffer:pre_out offset:0 atIndex:4];
        [enc setBuffer:post_out offset:0 atIndex:5];
        [enc setBuffer:comb_out offset:0 atIndex:6];
        [enc setBuffer:collapsed offset:0 atIndex:7];
        [enc setBuffer:rms_w offset:0 atIndex:8];
        [enc setBuffer:normed_f32_out offset:0 atIndex:9];
        [enc setBuffer:normed_bf16_out offset:0 atIndex:10];
        [enc setBytes:&ps length:sizeof(ps) atIndex:11];
        [enc setBuffer:pre_in offset:0 atIndex:12];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encode_jangtq2_moe_prefill_indirect(id<MTLComputeCommandEncoder> enc,
                                             id<MTLBuffer> x_rot, id<MTLBuffer> packed,
                                             id<MTLBuffer> scales_f32, id<MTLBuffer> scales_f16,
                                             id<MTLBuffer> codebook, id<MTLBuffer> offsets,
                                             id<MTLBuffer> x_orig, id<MTLBuffer> ocol,
                                             id<MTLBuffer> wout, id<MTLBuffer> in_perm,
                                             id<MTLBuffer> out, const BeDS41JangMoeP &p,
                                             id<MTLBuffer> ind_args, NSUInteger ind_off) const {
        [enc setComputePipelineState:p_m3_jang_moe];
        [enc setBuffer:x_rot offset:0 atIndex:0];
        [enc setBuffer:packed offset:0 atIndex:1];
        [enc setBuffer:scales_f32 offset:0 atIndex:2];
        [enc setBuffer:scales_f16 offset:0 atIndex:3];
        [enc setBuffer:codebook offset:0 atIndex:4];
        [enc setBuffer:offsets offset:0 atIndex:5];
        [enc setBuffer:x_orig offset:0 atIndex:6];
        [enc setBuffer:ocol offset:0 atIndex:7];
        [enc setBuffer:wout offset:0 atIndex:8];
        [enc setBuffer:in_perm offset:0 atIndex:9];
        [enc setBuffer:out offset:0 atIndex:10];
        [enc setBytes:&p length:sizeof(p) atIndex:11];
        [enc dispatchThreadgroupsWithIndirectBuffer:ind_args indirectBufferOffset:ind_off
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void encode_fp4_moe_prefill_indirect(id<MTLComputeCommandEncoder> enc,
                                         id<MTLBuffer> x_bf16, id<MTLBuffer> w_packed,
                                         id<MTLBuffer> w_scales, id<MTLBuffer> w_global_scale,
                                         id<MTLBuffer> offsets, id<MTLBuffer> out,
                                         const BeDS41Fp4MoeP &p,
                                         id<MTLBuffer> ind_args, NSUInteger ind_off,
                                         bool force_m3 = false) const {
        bool use_nax = has_m5_nax && !force_m3;
        if (use_nax) {
            if (p.is_nvfp4) [enc setComputePipelineState:p_nax_nvfp4_bm64];
            else            [enc setComputePipelineState:p_nax_mxfp4_bm64];
        } else {
            [enc setComputePipelineState:p_m3_fp4_moe];
        }
        [enc setBuffer:x_bf16 offset:0 atIndex:0];
        [enc setBuffer:w_packed offset:0 atIndex:1];
        [enc setBuffer:w_scales offset:0 atIndex:2];
        [enc setBuffer:w_global_scale offset:0 atIndex:3];
        [enc setBuffer:offsets offset:0 atIndex:4];
        [enc setBuffer:out offset:0 atIndex:5];
        [enc setBytes:&p length:sizeof(p) atIndex:6];
        [enc dispatchThreadgroupsWithIndirectBuffer:ind_args indirectBufferOffset:ind_off
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void encode_fp4_moe_gu_prefill_indirect(id<MTLComputeCommandEncoder> enc,
                                            id<MTLBuffer> x_bf16,
                                            id<MTLBuffer> g_pk, id<MTLBuffer> g_sc, id<MTLBuffer> g_gs,
                                            id<MTLBuffer> u_pk, id<MTLBuffer> u_sc, id<MTLBuffer> u_gs,
                                            id<MTLBuffer> offsets, id<MTLBuffer> out_mid,
                                            const BeDS41Fp4MoeP &p,
                                            id<MTLBuffer> ind_args, NSUInteger ind_off) const {
        [enc setComputePipelineState:p_nax_fp4_gu_bm64];
        [enc setBuffer:x_bf16 offset:0 atIndex:0];
        [enc setBuffer:g_pk offset:0 atIndex:1];
        [enc setBuffer:g_sc offset:0 atIndex:2];
        [enc setBuffer:g_gs offset:0 atIndex:3];
        [enc setBuffer:u_pk offset:0 atIndex:4];
        [enc setBuffer:u_sc offset:0 atIndex:5];
        [enc setBuffer:u_gs offset:0 atIndex:6];
        [enc setBuffer:offsets offset:0 atIndex:7];
        [enc setBuffer:out_mid offset:0 atIndex:8];
        [enc setBytes:&p length:sizeof(p) atIndex:9];
        [enc dispatchThreadgroupsWithIndirectBuffer:ind_args indirectBufferOffset:ind_off
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void encode_dsa_index(id<MTLComputeCommandEncoder> enc,
                          id<MTLBuffer> q_bf16, id<MTLBuffer> k_bf16,
                          id<MTLBuffer> weights_bf16, id<MTLBuffer> cand_blocks,
                          id<MTLBuffer> out_scores, const BeDS41IndexP &p,
                          bool force_m3 = false) const {
        if (has_m5_nax && !force_m3 && p.use_cand == 0u && p.heads == 32u && p.dim == 128u &&
            p.rows > 16u && p_nax_dsa_index_bq4 != nil) {
            [enc setComputePipelineState:p_nax_dsa_index_bq4];
            [enc setBuffer:q_bf16 offset:0 atIndex:0];
            [enc setBuffer:k_bf16 offset:0 atIndex:1];
            [enc setBuffer:weights_bf16 offset:0 atIndex:2];
            [enc setBuffer:out_scores offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((p.keys + 63u) / 64u, (p.rows + 3u) / 4u, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            return;
        }
        uint32_t total_slots = (p.use_cand != 0u) ? (p.cand_blocks_per_row * p.block_size) : p.keys;
        if (has_m5_nax && !force_m3 && p_nax_dsa_index != nil) {
            [enc setComputePipelineState:p_nax_dsa_index];
        } else {
            [enc setComputePipelineState:p_m3_dsa_index];
        }
        [enc setBuffer:q_bf16 offset:0 atIndex:0];
        [enc setBuffer:k_bf16 offset:0 atIndex:1];
        [enc setBuffer:weights_bf16 offset:0 atIndex:2];
        [enc setBuffer:cand_blocks offset:0 atIndex:3];
        [enc setBuffer:out_scores offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((total_slots + 63u) / 64u, p.rows, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void encode_attend(id<MTLComputeCommandEncoder> enc,
                       id<MTLBuffer> q, id<MTLBuffer> raw_kv,
                       id<MTLBuffer> pool_codes, id<MTLBuffer> pool_sc, id<MTLBuffer> pool_bi,
                       id<MTLBuffer> wi, id<MTLBuffer> ci, id<MTLBuffer> sink,
                       id<MTLBuffer> pos, id<MTLBuffer> inv_freq,
                       id<MTLBuffer> out_f32, id<MTLBuffer> out_bf16,
                       const BeDS41AttendP &p, bool force_m3 = false) const {
        bool use_nax = has_m5_nax && !force_m3 && (p_nax_attend != nil);
        if (use_nax) [enc setComputePipelineState:p_nax_attend];
        else         [enc setComputePipelineState:p_m3_attend];
        [enc setBuffer:q offset:0 atIndex:0];
        [enc setBuffer:raw_kv offset:0 atIndex:1];
        [enc setBuffer:pool_codes offset:0 atIndex:2];
        [enc setBuffer:pool_sc offset:0 atIndex:3];
        [enc setBuffer:pool_bi offset:0 atIndex:4];
        [enc setBuffer:wi offset:0 atIndex:5];
        [enc setBuffer:ci offset:0 atIndex:6];
        [enc setBuffer:sink offset:0 atIndex:7];
        [enc setBuffer:pos offset:0 atIndex:8];
        [enc setBuffer:inv_freq offset:0 atIndex:9];
        [enc setBuffer:out_f32 offset:0 atIndex:10];
        [enc setBuffer:out_bf16 offset:0 atIndex:11];
        [enc setBytes:&p length:sizeof(p) atIndex:12];
        if (use_nax) {
            [enc dispatchThreadgroups:MTLSizeMake(p.rows, (p.heads + 31u) / 32u, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc dispatchThreadgroups:MTLSizeMake(p.rows, (p.heads + 7u) / 8u, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    void encode_attend_split_decode(id<MTLComputeCommandEncoder> enc,
                                    id<MTLBuffer> q, id<MTLBuffer> raw_kv,
                                    id<MTLBuffer> pool_codes, id<MTLBuffer> pool_sc, id<MTLBuffer> pool_bi,
                                    id<MTLBuffer> wi, id<MTLBuffer> ci,
                                    id<MTLBuffer> stats, id<MTLBuffer> numer,
                                    id<MTLBuffer> sink, id<MTLBuffer> pos, id<MTLBuffer> inv_freq,
                                    id<MTLBuffer> out_f32, id<MTLBuffer> out_bf16,
                                    const BeDS41SplitAttnP &p, const BeDS41SplitMergeP &m) const {
        [enc setComputePipelineState:p_attend_split_dec];
        [enc setBuffer:q offset:0 atIndex:0];
        [enc setBuffer:raw_kv offset:0 atIndex:1];
        [enc setBuffer:pool_codes offset:0 atIndex:2];
        [enc setBuffer:pool_sc offset:0 atIndex:3];
        [enc setBuffer:pool_bi offset:0 atIndex:4];
        [enc setBuffer:wi offset:0 atIndex:5];
        [enc setBuffer:ci offset:0 atIndex:6];
        [enc setBuffer:stats offset:0 atIndex:7];
        [enc setBuffer:numer offset:0 atIndex:8];
        [enc setBytes:&p length:sizeof(p) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(p.blocks, (p.heads + 7u) / 8u, p.rows)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:p_attend_split_mrg];
        [enc setBuffer:stats offset:0 atIndex:0];
        [enc setBuffer:numer offset:0 atIndex:1];
        [enc setBuffer:sink offset:0 atIndex:2];
        [enc setBuffer:out_f32 offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc setBuffer:pos offset:0 atIndex:5];
        [enc setBuffer:inv_freq offset:0 atIndex:6];
        [enc setBuffer:out_bf16 offset:0 atIndex:7];
        [enc setBytes:&m length:sizeof(m) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(p.rows, p.heads, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encode_engram_gather_dequant(id<MTLComputeCommandEncoder> enc,
                                      id<MTLBuffer> weights, id<MTLBuffer> scales,
                                      id<MTLBuffer> row_ids, id<MTLBuffer> out_bf16,
                                      const BeDS41EngramGatherP &p) const {
        [enc setComputePipelineState:p_engram_gather_dequant];
        [enc setBuffer:weights offset:0 atIndex:0];
        [enc setBuffer:scales offset:0 atIndex:1];
        [enc setBuffer:row_ids offset:0 atIndex:2];
        [enc setBuffer:out_bf16 offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(p.head_dim, p.num_lookups, 1)
            threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(p.head_dim, 256u), 1, 1)];
    }
};
#endif /* __OBJC__ */

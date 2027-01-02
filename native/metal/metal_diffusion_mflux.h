/*
 * metal_diffusion_mflux.h — Multi-Family Native Apple Silicon Metal Diffusion Pipelines.
 *
 * Included inside the anonymous namespace of metal_diffusion.mm. Implements:
 *   - Auto-detection across FLUX.2, Z-Image, FLUX.1, FLUX.3-Image-Klein,
 *     Ideogram 4, Qwen-Image/Edit, ERNIE-Image-Turbo, and Wan 2.1 (1.3B/14B)
 *   - Unified Parameterized Causal Decoder Text Encoder (Qwen3 / Qwen3-VL / Qwen2.5-VL / Mistral-3B)
 *   - T5-XXL (24L shared block-0 rel bias, quantized embedding/bias support) & CLIP-L (12L QuickGELU)
 *   - Full native Metal 3 + Metal 4.0 M5 NAX (119 TOPS INT8 + D=64/128/256 NAX FA) execution
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

/* ============================================================================
 * A. Auto-Detection & Shared Timestep / Math Utilities
 * ============================================================================ */
static std::string detect_diffusion_pipeline(const std::string& dit_path) {
    JVal midx;
    const bool has_midx = read_json_file(dit_path + "/../model_index.json", midx);
    const bool has_wan22_dual =
        dir_has_safetensors(dit_path + "/../transformer_2") ||
        dir_has_safetensors(dit_path + "/../low_noise_model");
    bool midx_has_wan22 = false;
    bool midx_has_magi2 = false;
    bool midx_magi2_preview = false;
    bool midx_has_hunyuan = false;
    bool midx_hunyuan_15 = false;
    if (has_midx) {
        std::string mcls = midx.get_str("_class_name");
        if (mcls.find("MiniMaxH3") != std::string::npos || mcls.find("MinimaxH3") != std::string::npos) return "minimax_h3";
        if (mcls.find("Magi2") != std::string::npos || mcls.find("MAGI2") != std::string::npos ||
            mcls.find("Magi-2") != std::string::npos || mcls.find("MAGI-2") != std::string::npos) {
            midx_has_magi2 = true;
            if (mcls.find("Preview") != std::string::npos || mcls.find("preview") != std::string::npos) midx_magi2_preview = true;
        }
        if (mcls.find("HunyuanVideo") != std::string::npos) {
            midx_has_hunyuan = true;
            if (mcls.find("15") != std::string::npos || mcls.find("1.5") != std::string::npos) midx_hunyuan_15 = true;
        }
        if (mcls.find("Wan22") != std::string::npos || mcls.find("Wan2.2") != std::string::npos) midx_has_wan22 = true;
        if (const JVal* br = midx.get("boundary_ratio")) {
            if (br->kind == JVal::Num && br->num > 0.0) midx_has_wan22 = true;
        }
        if (const JVal* t2 = midx.get("transformer_2")) {
            if (t2->kind == JVal::Arr && !t2->arr.empty() && t2->arr[0].kind == JVal::Str && !t2->arr[0].str.empty()) {
                midx_has_wan22 = true;
            }
        }
    }
    JVal cfg;
    if (read_json_file(dit_path + "/config.json", cfg)) {
        std::string cls = cfg.get_str("_class_name");
        const JVal* moe_eph = cfg.get("moe_experts_per_head");
        const JVal* moe_nh  = cfg.get("moe_num_heads");
        const JVal* mhc_s   = cfg.get("mhc_streams");
        const JVal* hsz     = cfg.get("hidden_size");
        const JVal* nly     = cfg.get("num_layers");
        const bool cfg_is_magi2 = midx_has_magi2 ||
            cls.find("Magi2") != std::string::npos || cls.find("MAGI2") != std::string::npos ||
            cls.find("Magi-2") != std::string::npos || cls.find("MAGI-2") != std::string::npos ||
            (moe_eph && moe_eph->kind == JVal::Num && moe_eph->num >= 128.0 && moe_nh && moe_nh->kind == JVal::Num && moe_nh->num >= 8.0) ||
            (mhc_s && mhc_s->kind == JVal::Num && mhc_s->num >= 4.0 && moe_nh && moe_nh->kind == JVal::Num);
        if (cfg_is_magi2) {
            const bool is_prev = midx_magi2_preview ||
                cls.find("Preview") != std::string::npos || cls.find("preview") != std::string::npos ||
                (hsz && hsz->kind == JVal::Num && hsz->num > 0.0 && hsz->num <= 4096.0) ||
                (nly && nly->kind == JVal::Num && nly->num > 0.0 && nly->num <= 32.0);
            return is_prev ? "magi2_preview" : "magi2";
        }
        if (midx_has_hunyuan || cls.find("HunyuanVideo") != std::string::npos) {
            const JVal* mm_d = cfg.get("mm_double_blocks_depth");
            const JVal* outc = cfg.get("out_channels");
            const bool is_v15 = midx_hunyuan_15 ||
                cls.find("15") != std::string::npos || cls.find("1.5") != std::string::npos ||
                (mm_d && mm_d->kind == JVal::Num && static_cast<uint32_t>(mm_d->num) == 54u) ||
                (outc && outc->kind == JVal::Num && static_cast<uint32_t>(outc->num) == 32u);
            return is_v15 ? "hunyuan_video_15" : "hunyuan_video";
        }
        if (cls.find("Flux3") != std::string::npos) return "flux3";
        if (cls.find("ZImage") != std::string::npos) return "zimage";
        if (cls.find("Ideogram") != std::string::npos) return "ideogram4";
        if (cls.find("QwenImage21") != std::string::npos) return "qwen_image21";
        if (cls.find("QwenImage") != std::string::npos) return "qwen_image";
        if (cls.find("Ernie") != std::string::npos) return "ernie_image";
        if (cls.find("Flux2") != std::string::npos) return "flux2";
        if (cls.find("FluxTransformer") != std::string::npos) return "flux1";
        if (cls.find("Wan") != std::string::npos) {
            const JVal* inc = cfg.get("in_channels");
            const JVal* outc = cfg.get("out_channels");
            const bool is_48ch = (inc && inc->kind == JVal::Num && static_cast<uint32_t>(inc->num) == 48u) ||
                                 (outc && outc->kind == JVal::Num && static_cast<uint32_t>(outc->num) == 48u);
            if (is_48ch || has_wan22_dual || midx_has_wan22 ||
                cls.find("Wan22") != std::string::npos || cls.find("Wan2.2") != std::string::npos) {
                return "wan22";
            }
            return "wan";
        }
        if (cls.find("MiniMaxH3") != std::string::npos || cls.find("MinimaxH3") != std::string::npos ||
            cls.find("MiniMax-H3") != std::string::npos) return "minimax_h3";
    }
    if (midx_has_magi2) return midx_magi2_preview ? "magi2_preview" : "magi2";
    if (midx_has_hunyuan) return midx_hunyuan_15 ? "hunyuan_video_15" : "hunyuan_video";
    SafetensorStore st;
    if (!st.index_path(dit_path)) return "flux2";
    if (st.has("blocks.2.mhl_moe.router.weight") || st.has("layers.2.moe.split_linear.weight") ||
        st.has("blocks.2.moe.split_linear.weight") || st.has("layers.0.mhc_h_res.weight") ||
        st.has("blocks.0.mhc_h_res.weight")) {
        const TensorEntry* tsp = st.get("layers.2.moe.split_linear.weight");
        if (!tsp) tsp = st.get("blocks.2.moe.split_linear.weight");
        if (tsp && !tsp->shape.empty() && tsp->shape[0] <= 4096u) return "magi2_preview";
        return "magi2";
    }
    if (st.has("double_blocks.0.img_attn_qkv.weight") || st.has("double_blocks.0.img_attn_qkv.jh_packed") ||
        st.has("double_blocks.0.img_attn_qkv.scales")) {
        if (st.has("double_blocks.53.img_attn_qkv.weight") || st.has("double_blocks.53.img_attn_qkv.scales")) {
            return "hunyuan_video_15";
        }
        if (st.has("single_blocks.0.linear1.weight") || st.has("single_blocks.0.linear1.scales")) {
            return "hunyuan_video";
        }
    }
    if (st.has("all_x_embedder.2-1.weight") || st.has("noise_refiner.0.attention.to_q.weight")) return "zimage";
    if (st.has("early_stream_modulations.image.linear.weight") || st.has("mode_blocks.image.0.attn.to_q.weight")) return "flux3";
    if (st.has("llm_cond_proj.weight") || st.has("embed_image_indicator.weight")) return "ideogram4";
    if (st.has("modulation.layers.1.weight") && (st.has("txt_in.in_layer.weight") || st.has("transformer_blocks.0.img_mlp.gate_layer.weight"))) return "qwen_image21";
    if (st.has("transformer_blocks.0.img_mod_linear.weight") || (st.has("img_in.weight") && st.has("txt_norm.weight"))) return "qwen_image";
    if (st.has("layers.0.adaLN_sa_ln.weight") || (st.has("final_norm.linear.weight") && st.has("text_proj.weight"))) return "ernie_image";
    if (st.has("single_transformer_blocks.0.proj_mlp.weight")) return "flux1";
    if (st.has("double_stream_modulation_img.linear.weight") || st.has("single_transformer_blocks.0.attn.to_qkv_mlp_proj.weight")) return "flux2";
    if (st.has("blocks.0.self_attn.q.weight") || st.has("blocks.0.attn1.to_q.weight") ||
        st.has("model.diffusion_model.blocks.0.self_attn.q.weight") || st.has("model.diffusion_model.blocks.0.attn1.to_q.weight")) {
        const TensorEntry* tpe = st.get("patch_embedding.weight");
        if (!tpe) tpe = st.get("model.diffusion_model.patch_embedding.weight");
        bool is_48ch = false;
        if (tpe && tpe->shape.size() == 5u && (tpe->shape[1] == 48u || tpe->shape[4] == 48u)) is_48ch = true;
        if (is_48ch || has_wan22_dual || midx_has_wan22) return "wan22";
        return "wan";
    }
    return "flux2";
}

static uint32_t count_indexed_blocks(const SafetensorStore& st, const std::string& prefix, const std::string& suffix, uint32_t max_n = 128u) {
    uint32_t n = 0;
    while (n < max_n) {
        std::string k = prefix + std::to_string(n) + suffix;
        if (!st.has(k) && !st.has(k + ".weight") && !st.has(k + "._weight_qdata")) break;
        ++n;
    }
    return n;
}

static void host_timestep_sinusoidal(float t_scaled, uint32_t dim, float* out, bool sin_first = false, bool denom_hm1 = false) {
    const uint32_t half = dim >> 1u;
    const double denom = denom_hm1 ? static_cast<double>(std::max(1u, half - 1u)) : static_cast<double>(half);
    const double log_max = std::log(10000.0);
    for (uint32_t i = 0; i < half; ++i) {
        double freq = std::exp(-log_max * static_cast<double>(i) / denom);
        double ang = static_cast<double>(t_scaled) * freq;
        if (sin_first) {
            out[i]        = static_cast<float>(std::sin(ang));
            out[half + i] = static_cast<float>(std::cos(ang));
        } else {
            out[i]        = static_cast<float>(std::cos(ang));
            out[half + i] = static_cast<float>(std::sin(ang));
        }
    }
}

/* Beasley-Springer-Moro inverse standard normal CDF for Ideogram 4 LogitNormal schedule */
static double host_norm_inv_cdf(double p) {
    if (p <= 1e-15) return -8.0;
    if (p >= 1.0 - 1e-15) return 8.0;
    static const double a[4] = { 2.50662823884, -18.61500062529, 41.39119773534, -25.44106049637 };
    static const double b[4] = { -8.47351093090, 23.08336743743, -21.06224101826, 3.13082909833 };
    static const double c[9] = { 0.3374754822726147, 0.9761690190917186, 0.1607979714918209,
                                 0.0276438810333863, 0.0038405729373609, 0.0003951896511919,
                                 0.0000321767881768, 0.0000002888167364, 0.0000003960315187 };
    double y = p - 0.5;
    if (std::fabs(y) < 0.42) {
        double r = y * y;
        return y * (((a[3] * r + a[2]) * r + a[1]) * r + a[0]) /
                   ((((b[3] * r + b[2]) * r + b[1]) * r + b[0]) * r + 1.0);
    }
    double r = (y > 0.0) ? (1.0 - p) : p;
    r = std::log(-std::log(r));
    double x = c[0] + r * (c[1] + r * (c[2] + r * (c[3] + r * (c[4] + r * (c[5] + r * (c[6] + r * (c[7] + r * c[8])))))));
    return (y < 0.0) ? -x : x;
}

static bool compute_psnr_cosine(const std::vector<float>& rgb, const std::string& ref_path, double& psnr, double& cos_sim) {
    psnr = 0.0; cos_sim = 0.0;
    if (ref_path.empty()) return false;
    FILE* f = std::fopen(ref_path.c_str(), "rb");
    if (!f) return false;
    std::vector<float> ref(rgb.size());
    size_t got = std::fread(ref.data(), 4, ref.size(), f);
    std::fclose(f);
    if (got != ref.size()) return false;
    double mse = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < rgb.size(); ++i) {
        double a = rgb[i], b = ref[i], d = a - b;
        mse += d * d;
        dot += a * b; na += a * a; nb += b * b;
    }
    mse /= static_cast<double>(rgb.size());
    psnr = (mse <= 1e-12) ? 99.99 : (10.0 * std::log10(1.0 / mse));
    cos_sim = (na > 1e-12 && nb > 1e-12) ? (dot / std::sqrt(na * nb)) : 0.0;
    return true;
}

static std::string diff_ascii_lower(const std::string& s) {
    std::string out = s;
    for (char& ch : out) {
        if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
    }
    return out;
}

/* Normalize output format aliases: supports "jpg" -> "jpeg", "jpeg", "png", "f32"/"raw"/"bin".
 * Returns empty string on unrecognized format. */
static std::string normalize_diff_output_format(const std::string& fmt) {
    std::string low = diff_ascii_lower(fmt);
    if (low.empty()) return "";
    if (low == "png") return "png";
    if (low == "jpeg" || low == "jpg") return "jpeg";
    if (low == "f32" || low == "raw" || low == "bin") return "f32";
    return "";
}

static std::string resolve_diff_output_format(const std::string& out_path, const std::string& explicit_fmt) {
    if (!explicit_fmt.empty()) {
        std::string norm = normalize_diff_output_format(explicit_fmt);
        if (!norm.empty()) return norm;
    }
    std::string low = diff_ascii_lower(out_path);
    if (low.size() >= 4u && low.compare(low.size() - 4u, 4u, ".png") == 0) return "png";
    if ((low.size() >= 4u && low.compare(low.size() - 4u, 4u, ".jpg") == 0) ||
        (low.size() >= 5u && low.compare(low.size() - 5u, 5u, ".jpeg") == 0)) return "jpeg";
    return "f32";
}

/* Wave 27A/27D Edit Strength:
 * - Omitted (!has_strength || strength < 0.0f): use pure reference-conditioning path (start_step=0, unmixed noise).
 * - Explicit strength in (0, 1]: partial-noise flow-matching edit starting at floor((1 - strength) * steps). */
static uint32_t resolve_edit_start_step(bool has_strength, float strength, uint32_t steps) {
    if (!has_strength || strength < 0.0f || steps <= 1u) return 0u;
    float s = std::max(0.0f, std::min(1.0f, strength));
    uint32_t st = static_cast<uint32_t>(std::floor((1.0f - s) * static_cast<float>(steps)));
    return (st >= steps) ? (steps - 1u) : st;
}

static void mix_edit_latent_for_strength(std::vector<float>& lat_noise, const std::vector<float>& ref_lat, float sigma_start) {
    if (ref_lat.size() != lat_noise.size()) return;
    float a = 1.0f - sigma_start;
    for (size_t i = 0; i < lat_noise.size(); ++i) {
        lat_noise[i] = a * ref_lat[i] + sigma_start * lat_noise[i];
    }
}

/* Zero-dependency standard 8-bit RGB PNG encoder (RFC 1950 zlib uncompressed stored blocks + IEEE CRC-32) */
static bool write_rgb_f32_as_png(const std::string& path, const std::vector<float>& rgb, uint32_t W, uint32_t H) {
    if (W == 0u || H == 0u || rgb.size() < static_cast<size_t>(W) * H * 3u) return false;
    auto put_be32 = [](std::vector<uint8_t>& buf, uint32_t v) {
        buf.push_back(static_cast<uint8_t>((v >> 24u) & 0xFFu));
        buf.push_back(static_cast<uint8_t>((v >> 16u) & 0xFFu));
        buf.push_back(static_cast<uint8_t>((v >>  8u) & 0xFFu));
        buf.push_back(static_cast<uint8_t>(v & 0xFFu));
    };
    auto crc32_png = [](const uint8_t* data, size_t len) -> uint32_t {
        uint32_t c = 0xFFFFFFFFu;
        for (size_t i = 0; i < len; ++i) {
            c ^= static_cast<uint32_t>(data[i]);
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1u)) : (c >> 1u);
        }
        return c ^ 0xFFFFFFFFu;
    };
    auto append_chunk = [&](std::vector<uint8_t>& out, const char type[4], const uint8_t* payload, size_t len) {
        put_be32(out, static_cast<uint32_t>(len));
        size_t type_pos = out.size();
        out.insert(out.end(), type, type + 4);
        if (len > 0u && payload) out.insert(out.end(), payload, payload + len);
        uint32_t crc = crc32_png(out.data() + type_pos, 4u + len);
        put_be32(out, crc);
    };

    const size_t row_bytes = 1u + static_cast<size_t>(W) * 3u;
    std::vector<uint8_t> raw(static_cast<size_t>(H) * row_bytes, 0u);
    for (uint32_t y = 0u; y < H; ++y) {
        uint8_t* dst = raw.data() + static_cast<size_t>(y) * row_bytes;
        dst[0] = 0u; /* PNG filter: None */
        for (uint32_t x = 0u; x < W; ++x) {
            const float* sp = rgb.data() + (static_cast<size_t>(y) * W + x) * 3u;
            for (uint32_t c = 0u; c < 3u; ++c) {
                float v = std::isfinite(sp[c]) ? std::max(0.0f, std::min(1.0f, sp[c])) : 0.0f;
                dst[1u + static_cast<size_t>(x) * 3u + c] = static_cast<uint8_t>(std::lround(v * 255.0f));
            }
        }
    }

    uint32_t s1 = 1u, s2 = 0u;
    for (uint8_t b : raw) {
        s1 = (s1 + b) % 65521u;
        s2 = (s2 + s1) % 65521u;
    }
    std::vector<uint8_t> zstream;
    zstream.reserve(raw.size() + (raw.size() / 65535u + 2u) * 5u + 6u);
    zstream.push_back(0x78u);
    zstream.push_back(0x01u);
    size_t pos = 0u;
    while (pos < raw.size()) {
        size_t blk = std::min<size_t>(65535u, raw.size() - pos);
        uint8_t bfinal = (pos + blk == raw.size()) ? 1u : 0u;
        uint16_t len16 = static_cast<uint16_t>(blk);
        uint16_t nlen16 = static_cast<uint16_t>(~len16);
        zstream.push_back(bfinal);
        zstream.push_back(static_cast<uint8_t>(len16 & 0xFFu));
        zstream.push_back(static_cast<uint8_t>(len16 >> 8u));
        zstream.push_back(static_cast<uint8_t>(nlen16 & 0xFFu));
        zstream.push_back(static_cast<uint8_t>(nlen16 >> 8u));
        zstream.insert(zstream.end(), raw.begin() + static_cast<ptrdiff_t>(pos), raw.begin() + static_cast<ptrdiff_t>(pos + blk));
        pos += blk;
    }
    put_be32(zstream, (s2 << 16u) | s1);

    std::vector<uint8_t> png;
    static const uint8_t kPngSig[8] = { 0x89u, 'P', 'N', 'G', 0x0Du, 0x0Au, 0x1Au, 0x0Au };
    png.insert(png.end(), kPngSig, kPngSig + 8);
    std::vector<uint8_t> ihdr;
    put_be32(ihdr, W);
    put_be32(ihdr, H);
    ihdr.push_back(8u); ihdr.push_back(2u); ihdr.push_back(0u); ihdr.push_back(0u); ihdr.push_back(0u);
    append_chunk(png, "IHDR", ihdr.data(), ihdr.size());
    append_chunk(png, "IDAT", zstream.data(), zstream.size());
    append_chunk(png, "IEND", nullptr, 0u);

    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    bool ok = (std::fwrite(png.data(), 1, png.size(), f) == png.size());
    std::fclose(f);
    return ok;
}

/* Zero-dependency standard Baseline JFIF JPEG encoder (4:4:4 YCbCr, ITU-T T.81 Annex K Huffman tables) */
static bool write_rgb_f32_as_jpeg(const std::string& path, const std::vector<float>& rgb, uint32_t W, uint32_t H, int quality = 92) {
    if (W == 0u || H == 0u || W > 65535u || H > 65535u || rgb.size() < static_cast<size_t>(W) * H * 3u) return false;
    static const uint8_t kZigZag[64] = {
         0, 1, 5, 6,14,15,27,28,  2, 4, 7,13,16,26,29,42,  3, 8,12,17,25,30,41,43,  9,11,18,24,31,40,44,53,
        10,19,23,32,39,45,52,54, 20,22,33,38,46,51,55,60, 21,34,37,47,50,56,59,61, 35,36,48,49,57,58,62,63
    };
    static const uint8_t kStdLumQ[64] = {
        16,11,10,16,24,40,51,61, 12,12,14,19,26,58,60,55, 14,13,16,24,40,57,69,56, 14,17,22,29,51,87,80,62,
        18,22,37,56,68,109,103,77, 24,35,55,64,81,104,113,92, 49,64,78,87,103,121,120,101, 72,92,95,98,112,100,103,99
    };
    static const uint8_t kStdChrQ[64] = {
        17,18,24,47,99,99,99,99, 18,21,26,66,99,99,99,99, 24,26,56,99,99,99,99,99, 47,66,99,99,99,99,99,99,
        99,99,99,99,99,99,99,99, 99,99,99,99,99,99,99,99, 99,99,99,99,99,99,99,99, 99,99,99,99,99,99,99,99
    };
    static const uint8_t kDcLumBits[16] = { 0,1,5,1,1,1,1,1,1,0,0,0,0,0,0,0 };
    static const uint8_t kDcLumVals[12] = { 0,1,2,3,4,5,6,7,8,9,10,11 };
    static const uint8_t kDcChrBits[16] = { 0,3,1,1,1,1,1,1,1,1,1,0,0,0,0,0 };
    static const uint8_t kDcChrVals[12] = { 0,1,2,3,4,5,6,7,8,9,10,11 };
    static const uint8_t kAcLumBits[16] = { 0,2,1,3,3,2,4,3,5,5,4,4,0,0,1,125 };
    static const uint8_t kAcLumVals[162] = {
        0x01,0x02,0x03,0x00,0x04,0x11,0x05,0x12,0x21,0x31,0x41,0x06,0x13,0x51,0x61,0x07,
        0x22,0x71,0x14,0x32,0x81,0x91,0xa1,0x08,0x23,0x42,0xb1,0xc1,0x15,0x52,0xd1,0xf0,
        0x24,0x33,0x62,0x72,0x82,0x09,0x0a,0x16,0x17,0x18,0x19,0x1a,0x25,0x26,0x27,0x28,
        0x29,0x2a,0x34,0x35,0x36,0x37,0x38,0x39,0x3a,0x43,0x44,0x45,0x46,0x47,0x48,0x49,
        0x4a,0x53,0x54,0x55,0x56,0x57,0x58,0x59,0x5a,0x63,0x64,0x65,0x66,0x67,0x68,0x69,
        0x6a,0x73,0x74,0x75,0x76,0x77,0x78,0x79,0x7a,0x83,0x84,0x85,0x86,0x87,0x88,0x89,
        0x8a,0x92,0x93,0x94,0x95,0x96,0x97,0x98,0x99,0x9a,0xa2,0xa3,0xa4,0xa5,0xa6,0xa7,
        0xa8,0xa9,0xaa,0xb2,0xb3,0xb4,0xb5,0xb6,0xb7,0xb8,0xb9,0xba,0xc2,0xc3,0xc4,0xc5,
        0xc6,0xc7,0xc8,0xc9,0xca,0xd2,0xd3,0xd4,0xd5,0xd6,0xd7,0xd8,0xd9,0xda,0xe1,0xe2,
        0xe3,0xe4,0xe5,0xe6,0xe7,0xe8,0xe9,0xea,0xf1,0xf2,0xf3,0xf4,0xf5,0xf6,0xf7,0xf8,0xf9,0xfa
    };
    static const uint8_t kAcChrBits[16] = { 0,2,1,2,4,4,3,4,7,5,4,4,0,1,2,119 };
    static const uint8_t kAcChrVals[162] = {
        0x00,0x01,0x02,0x03,0x11,0x04,0x05,0x21,0x31,0x06,0x12,0x41,0x51,0x07,0x61,0x71,
        0x13,0x22,0x32,0x81,0x08,0x14,0x42,0x91,0xa1,0xb1,0xc1,0x09,0x23,0x33,0x52,0xf0,
        0x15,0x62,0x72,0xd1,0x0a,0x16,0x24,0x34,0xe1,0x25,0xf1,0x17,0x18,0x19,0x1a,0x26,
        0x27,0x28,0x29,0x2a,0x35,0x36,0x37,0x38,0x39,0x3a,0x43,0x44,0x45,0x46,0x47,0x48,
        0x49,0x4a,0x53,0x54,0x55,0x56,0x57,0x58,0x59,0x5a,0x63,0x64,0x65,0x66,0x67,0x68,
        0x69,0x6a,0x73,0x74,0x75,0x76,0x77,0x78,0x79,0x7a,0x82,0x83,0x84,0x85,0x86,0x87,
        0x88,0x89,0x8a,0x92,0x93,0x94,0x95,0x96,0x97,0x98,0x99,0x9a,0xa2,0xa3,0xa4,0xa5,
        0xa6,0xa7,0xa8,0xa9,0xaa,0xb2,0xb3,0xb4,0xb5,0xb6,0xb7,0xb8,0xb9,0xba,0xc2,0xc3,
        0xc4,0xc5,0xc6,0xc7,0xc8,0xc9,0xca,0xd2,0xd3,0xd4,0xd5,0xd6,0xd7,0xd8,0xd9,0xda,
        0xe2,0xe3,0xe4,0xe5,0xe6,0xe7,0xe8,0xe9,0xea,0xf2,0xf3,0xf4,0xf5,0xf6,0xf7,0xf8,0xf9,0xfa
    };

    int q = std::max(1, std::min(100, quality));
    int scale = (q < 50) ? (5000 / q) : (200 - q * 2);
    uint8_t qy[64], qc[64];
    for (int i = 0; i < 64; ++i) {
        int vy = (static_cast<int>(kStdLumQ[i]) * scale + 50) / 100;
        int vc = (static_cast<int>(kStdChrQ[i]) * scale + 50) / 100;
        qy[kZigZag[i]] = static_cast<uint8_t>(std::max(1, std::min(255, vy)));
        qc[kZigZag[i]] = static_cast<uint8_t>(std::max(1, std::min(255, vc)));
    }
    struct HuffTab { uint16_t code[256]{}; uint8_t bits[256]{}; };
    auto build_huff = [](const uint8_t counts[16], const uint8_t* vals) -> HuffTab {
        HuffTab t{};
        uint16_t code = 0u;
        int p = 0;
        for (int len = 1; len <= 16; ++len) {
            for (int i = 0; i < counts[len - 1]; ++i) {
                uint8_t sym = vals[p++];
                t.code[sym] = code++;
                t.bits[sym] = static_cast<uint8_t>(len);
            }
            code <<= 1u;
        }
        return t;
    };
    HuffTab h_dc_y = build_huff(kDcLumBits, kDcLumVals);
    HuffTab h_dc_c = build_huff(kDcChrBits, kDcChrVals);
    HuffTab h_ac_y = build_huff(kAcLumBits, kAcLumVals);
    HuffTab h_ac_c = build_huff(kAcChrBits, kAcChrVals);

    float cos_t[8][8];
    for (int u = 0; u < 8; ++u)
        for (int x = 0; x < 8; ++x)
            cos_t[u][x] = static_cast<float>(std::cos((2.0 * x + 1.0) * u * M_PI / 16.0));
    const float inv_s2 = 0.7071067811865475f;

    std::vector<uint8_t> out;
    out.reserve(static_cast<size_t>(W) * H + 1024u);
    auto put16 = [&](uint16_t v) { out.push_back(static_cast<uint8_t>(v >> 8u)); out.push_back(static_cast<uint8_t>(v & 0xFFu)); };
    auto put_marker = [&](uint8_t m) { out.push_back(0xFFu); out.push_back(m); };

    put_marker(0xD8u); /* SOI */
    put_marker(0xE0u); put16(16u);
    static const uint8_t kJfif[14] = { 'J','F','I','F',0, 1,1, 0, 0,1, 0,1, 0,0 };
    out.insert(out.end(), kJfif, kJfif + 14);
    put_marker(0xDBu); put16(67u); out.push_back(0u); out.insert(out.end(), qy, qy + 64);
    put_marker(0xDBu); put16(67u); out.push_back(1u); out.insert(out.end(), qc, qc + 64);
    put_marker(0xC0u); put16(17u); out.push_back(8u); put16(static_cast<uint16_t>(H)); put16(static_cast<uint16_t>(W));
    out.push_back(3u);
    out.push_back(1u); out.push_back(0x11u); out.push_back(0u);
    out.push_back(2u); out.push_back(0x11u); out.push_back(1u);
    out.push_back(3u); out.push_back(0x11u); out.push_back(1u);
    auto write_dht = [&](uint8_t cls_id, const uint8_t bits[16], const uint8_t* vals, size_t nvals) {
        put_marker(0xC4u); put16(static_cast<uint16_t>(19u + nvals));
        out.push_back(cls_id);
        out.insert(out.end(), bits, bits + 16);
        out.insert(out.end(), vals, vals + nvals);
    };
    write_dht(0x00u, kDcLumBits, kDcLumVals, 12u);
    write_dht(0x10u, kAcLumBits, kAcLumVals, 162u);
    write_dht(0x01u, kDcChrBits, kDcChrVals, 12u);
    write_dht(0x11u, kAcChrBits, kAcChrVals, 162u);
    put_marker(0xDAu); put16(12u); out.push_back(3u);
    out.push_back(1u); out.push_back(0x00u);
    out.push_back(2u); out.push_back(0x11u);
    out.push_back(3u); out.push_back(0x11u);
    out.push_back(0u); out.push_back(63u); out.push_back(0u);

    uint32_t bitbuf = 0u;
    int bitcnt = 0;
    auto emit_bits = [&](uint32_t val, int nbits) {
        bitbuf = (bitbuf << nbits) | (val & ((1u << nbits) - 1u));
        bitcnt += nbits;
        while (bitcnt >= 8) {
            bitcnt -= 8;
            uint8_t byte = static_cast<uint8_t>((bitbuf >> bitcnt) & 0xFFu);
            out.push_back(byte);
            if (byte == 0xFFu) out.push_back(0x00u);
        }
    };
    auto encode_block = [&](const float blk[64], const uint8_t qtab[64], const HuffTab& hdc, const HuffTab& hac, int& prev_dc) {
        float tmp[64];
        for (int r = 0; r < 8; ++r) {
            for (int u = 0; u < 8; ++u) {
                float s = 0.0f;
                for (int x = 0; x < 8; ++x) s += blk[r * 8 + x] * cos_t[u][x];
                tmp[r * 8 + u] = s * ((u == 0) ? inv_s2 : 1.0f) * 0.5f;
            }
        }
        int zz[64];
        for (int v = 0; v < 8; ++v) {
            float cv = (v == 0) ? inv_s2 : 1.0f;
            for (int u = 0; u < 8; ++u) {
                float s = 0.0f;
                for (int r = 0; r < 8; ++r) s += tmp[r * 8 + u] * cos_t[v][r];
                float val = s * cv * 0.5f;
                uint8_t zi = kZigZag[v * 8 + u];
                zz[zi] = static_cast<int>(std::lround(val / static_cast<float>(qtab[zi])));
            }
        }
        auto bit_len_and_code = [](int v, int& nbits, uint32_t& bits) {
            int av = (v < 0) ? -v : v;
            nbits = 0;
            while (av > 0) { ++nbits; av >>= 1; }
            bits = (v < 0) ? static_cast<uint32_t>(v + ((1 << nbits) - 1)) : static_cast<uint32_t>(v);
        };
        int diff = zz[0] - prev_dc;
        prev_dc = zz[0];
        int nb = 0; uint32_t bc = 0u;
        bit_len_and_code(diff, nb, bc);
        emit_bits(hdc.code[nb], hdc.bits[nb]);
        if (nb > 0) emit_bits(bc, nb);

        int last_nz = 63;
        while (last_nz > 0 && zz[last_nz] == 0) --last_nz;
        int run = 0;
        for (int i = 1; i <= last_nz; ++i) {
            if (zz[i] == 0) {
                ++run;
                if (run == 16) { emit_bits(hac.code[0xF0u], hac.bits[0xF0u]); run = 0; }
            } else {
                bit_len_and_code(zz[i], nb, bc);
                uint8_t sym = static_cast<uint8_t>((run << 4) | nb);
                emit_bits(hac.code[sym], hac.bits[sym]);
                emit_bits(bc, nb);
                run = 0;
            }
        }
        if (last_nz < 63) emit_bits(hac.code[0x00u], hac.bits[0x00u]);
    };

    int dc_y = 0, dc_cb = 0, dc_cr = 0;
    float by_b[64], bcb_b[64], bcr_b[64];
    for (uint32_t y0 = 0u; y0 < H; y0 += 8u) {
        for (uint32_t x0 = 0u; x0 < W; x0 += 8u) {
            for (uint32_t dy = 0u; dy < 8u; ++dy) {
                uint32_t sy = std::min(H - 1u, y0 + dy);
                for (uint32_t dx = 0u; dx < 8u; ++dx) {
                    uint32_t sx = std::min(W - 1u, x0 + dx);
                    const float* sp = rgb.data() + (static_cast<size_t>(sy) * W + sx) * 3u;
                    float r = (std::isfinite(sp[0]) ? std::max(0.0f, std::min(1.0f, sp[0])) : 0.0f) * 255.0f;
                    float g = (std::isfinite(sp[1]) ? std::max(0.0f, std::min(1.0f, sp[1])) : 0.0f) * 255.0f;
                    float b = (std::isfinite(sp[2]) ? std::max(0.0f, std::min(1.0f, sp[2])) : 0.0f) * 255.0f;
                    by_b[dy * 8u + dx]  =  0.2990f * r + 0.5870f * g + 0.1140f * b - 128.0f;
                    bcb_b[dy * 8u + dx] = -0.168736f * r - 0.331264f * g + 0.5000f * b;
                    bcr_b[dy * 8u + dx] =  0.5000f * r - 0.418688f * g - 0.081312f * b;
                }
            }
            encode_block(by_b,  qy, h_dc_y, h_ac_y, dc_y);
            encode_block(bcb_b, qc, h_dc_c, h_ac_c, dc_cb);
            encode_block(bcr_b, qc, h_dc_c, h_ac_c, dc_cr);
        }
    }
    if (bitcnt > 0) emit_bits((1u << (8 - bitcnt)) - 1u, 8 - bitcnt);
    put_marker(0xD9u); /* EOI */

    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    bool ok = (std::fwrite(out.data(), 1, out.size(), f) == out.size());
    std::fclose(f);
    return ok;
}

static void print_image_stats_and_save(
    const char* pipeline, const char* mode, const char* qlabel,
    uint32_t W_img, uint32_t H_img, uint32_t steps, size_t dit_bytes,
    double te_ms, double dit_load_ms, double dit_ms, double vae_enc_ms, double vae_dec_ms,
    const std::vector<float>& out_rgb, const std::string& out_path, const std::string& psnr_ref,
    double edit_mae, bool nax_on, bool fp16_nax, bool& ok_out,
    uint32_t teacache_skips = 0u, float teacache_thresh = 0.0f,
    const std::string& explicit_fmt = "")
{
    double sum = 0.0, sq = 0.0;
    size_t finite_cnt = 0;
    for (float v : out_rgb) {
        if (std::isfinite(v)) ++finite_cnt;
        sum += v; sq += static_cast<double>(v) * v;
    }
    double mean = sum / static_cast<double>(out_rgb.size());
    double stdv = std::sqrt(std::max(0.0, sq / static_cast<double>(out_rgb.size()) - mean * mean));
    bool save_ok = true;
    if (!out_path.empty()) {
        std::string fmt = resolve_diff_output_format(out_path, explicit_fmt);
        if (fmt == "png") {
            save_ok = write_rgb_f32_as_png(out_path, out_rgb, W_img, H_img);
        } else if (fmt == "jpeg") {
            save_ok = write_rgb_f32_as_jpeg(out_path, out_rgb, W_img, H_img, 92);
        } else {
            FILE* f = std::fopen(out_path.c_str(), "wb");
            if (f) {
                save_ok = (std::fwrite(out_rgb.data(), 4, out_rgb.size(), f) == out_rgb.size());
                std::fclose(f);
            } else {
                save_ok = false;
            }
        }
        if (!save_ok) {
            std::fprintf(stderr, "[DIFF-IO] failed writing %s output to '%s'\n", fmt.c_str(), out_path.c_str());
        }
    }
    double psnr = 0.0, cos_sim = 0.0;
    bool has_ref = compute_psnr_cosine(out_rgb, psnr_ref, psnr, cos_sim);
    const char* tier = !nax_on ? "M3" : (fp16_nax ? "NAX-FP16" : "NAX-INT8");
    std::printf("DIFF_RESULT engine=Metal tier=%s pipeline=%s mode=%s quant=%s res=%ux%u steps=%u teacache_skips=%u wt=%.2fGB te_ms=%.1f dit_load_ms=%.1f dit_ms=%.1f (%.1fms/step) vae_enc_ms=%.1f vae_dec_ms=%.1f finite=%zu/%zu rgb_mean=%.4f rgb_std=%.4f edit_mae=%.4f",
                tier, pipeline, mode, qlabel, W_img, H_img, steps, teacache_skips,
                static_cast<double>(dit_bytes) / (1024.0 * 1024.0 * 1024.0),
                te_ms, dit_load_ms, dit_ms, dit_ms / std::max(1u, steps),
                vae_enc_ms, vae_dec_ms, finite_cnt, out_rgb.size(), mean, stdv, edit_mae);
    if (teacache_thresh > 0.0f) std::printf(" teacache_skipped=%u/%u", teacache_skips, steps);
    if (has_ref) std::printf(" psnr=%.2fdB cos=%.6f", psnr, cos_sim);
    std::printf("\n");
    ok_out = (save_ok && finite_cnt == out_rgb.size() && stdv > 0.005);
}

/* ============================================================================
 * B. Unified Parameterized Causal Decoder Text Encoder
 *    (Qwen3-4B / Qwen3-8B / Qwen3-VL-4B / Qwen2.5-VL-7B / Mistral-3B / Mistral-24B)
 * ============================================================================ */
struct MtlCausalTeCfg {
    uint32_t V = 151936u, H = 2560u, I = 9728u, QH = 32u, KVH = 8u, HD = 128u, L = 27u;
    float rope_theta = 1000000.0f;
    float rms_eps = 1e-6f;
    int32_t pad_id = 151643;
    bool apply_final_norm = false;
    bool interleave_taps = false;
    std::vector<uint32_t> tap_layers; /* 0-indexed layers to tap; if empty -> last layer */
};

static bool run_causal_decoder_te_mtl(
    MtlDiffCtx& ctx, const std::string& te_path, const MtlCausalTeCfg& default_cfg,
    const std::vector<int32_t>& valid_ids, uint32_t L_txt,
    id<MTLBuffer> b_out, uint32_t& out_dim, double& te_ms,
    const std::string& requant = "none")
{
    auto t0 = std::chrono::steady_clock::now();
    MtlCausalTeCfg cfg = default_cfg;

    /* P0-15: Enable non-clamping HDR BF16 NAX (M5) / power-of-two scaled-FP16 (M1-M4) across ALL causal-LLM TEs! */
    struct TeHdrScope {
        MtlDiffCtx& c;
        bool prev;
        explicit TeHdrScope(MtlDiffCtx& ctx_) : c(ctx_), prev(ctx_.in_causal_te_hdr) { c.in_causal_te_hdr = true; }
        ~TeHdrScope() { c.in_causal_te_hdr = prev; }
    } hdr_scope(ctx);
    const std::string te_requant = (requant == "w8a8_wht") ? "none" : requant;

    if (te_path.empty()) {
        uint32_t n_taps = cfg.tap_layers.empty() ? 1u : static_cast<uint32_t>(cfg.tap_layers.size());
        out_dim = cfg.H * n_taps;
        DetRng rng(2026ULL + (valid_ids.empty() ? 0ULL : static_cast<uint64_t>(valid_ids[0])));
        rng.fill_randn(static_cast<float*>([b_out contents]), static_cast<size_t>(L_txt) * out_dim);
        te_ms = 0.1;
        return true;
    }

    SafetensorStore st;
    if (!st.index_path(te_path)) return false;

    /* Read config.json if present (handling nested text_config for VL models) */
    JVal jc;
    if (read_json_file(te_path + "/config.json", jc)) {
        const JVal* tc = jc.get("text_config");
        if (!tc || tc->kind != JVal::Obj) tc = &jc;
        auto gi = [&](const char* k, uint32_t d) -> uint32_t {
            const JVal* v = tc->get(k);
            if (!v || v->kind != JVal::Num) v = jc.get(k);
            return (v && v->kind == JVal::Num && v->num > 0.0) ? static_cast<uint32_t>(std::llround(v->num)) : d;
        };
        auto gf = [&](const char* k, float d) -> float {
            const JVal* v = tc->get(k);
            if (!v || v->kind != JVal::Num) v = jc.get(k);
            return (v && v->kind == JVal::Num && v->num > 0.0) ? static_cast<float>(v->num) : d;
        };
        cfg.V = gi("vocab_size", cfg.V);
        cfg.H = gi("hidden_size", cfg.H);
        cfg.I = gi("intermediate_size", cfg.I);
        cfg.QH = gi("num_attention_heads", cfg.QH);
        cfg.KVH = gi("num_key_value_heads", cfg.KVH);
        cfg.HD = gi("head_dim", cfg.H / std::max(1u, cfg.QH));
        cfg.L = gi("num_hidden_layers", cfg.L);
        cfg.rope_theta = gf("rope_theta", cfg.rope_theta);
        cfg.rms_eps = gf("rms_norm_eps", cfg.rms_eps);
    }

    /* Detect prefix automatically */
    std::string mp;
    for (const char* cand : { "", "model.", "language_model.", "language_model.model.", "encoder." }) {
        std::string c(cand);
        if (st.has(c + "embed_tokens.weight") || st.has(c + "layers.0.self_attn.q_proj.weight")) { mp = c; break; }
    }

    /* Infer exact shapes from safetensors (overrides stale/missing config.json!) */
    uint32_t det_N = 0, det_K = 0;
    if (linear_shape_from_st(st, mp + "embed_tokens", det_N, det_K)) { cfg.V = det_N; cfg.H = det_K; }
    if (linear_shape_from_st(st, mp + "layers.0.mlp.gate_proj", det_N, det_K)) { cfg.I = det_N; }
    uint32_t q_out = 0, k_out = 0;
    if (linear_shape_from_st(st, mp + "layers.0.self_attn.q_proj", q_out, det_K) &&
        linear_shape_from_st(st, mp + "layers.0.self_attn.k_proj", k_out, det_K)) {
        if (const TensorEntry* tqn = st.get(mp + "layers.0.self_attn.q_norm.weight")) {
            cfg.HD = static_cast<uint32_t>(tqn->shape.back());
        } else if (const TensorEntry* tif = st.get(mp + "rotary_emb.inv_freq")) {
            cfg.HD = static_cast<uint32_t>(tif->shape.back()) * 2u;
        }
        if (cfg.HD > 0u) {
            cfg.QH = q_out / cfg.HD;
            cfg.KVH = k_out / cfg.HD;
        }
    }
    uint32_t actual_L = count_indexed_blocks(st, mp + "layers.", ".input_layernorm.weight", 96u);
    if (actual_L > 0u) cfg.L = actual_L;

    uint32_t max_layer = cfg.L;
    if (!cfg.tap_layers.empty()) {
        uint32_t max_tap = 0u;
        for (uint32_t t : cfg.tap_layers) max_tap = std::max(max_tap, t);
        if (!cfg.apply_final_norm) max_layer = std::min(cfg.L, max_tap + 1u);
    }

    uint32_t n_taps = cfg.tap_layers.empty() ? 1u : static_cast<uint32_t>(cfg.tap_layers.size());
    out_dim = cfg.H * n_taps;
    size_t tb = 0;

    MtlLinear emb;
    if (!load_mtl_linear(ctx.dev, st, mp + "embed_tokens", cfg.V, cfg.H, emb, tb, "none", false)) return false;

    std::vector<int32_t> padded(L_txt, cfg.pad_id);
    uint32_t n_val = std::min<uint32_t>(L_txt, static_cast<uint32_t>(valid_ids.size()));
    for (uint32_t i = 0; i < n_val; ++i) {
        int32_t id = valid_ids[i];
        padded[i] = std::max(0, std::min<int32_t>(static_cast<int32_t>(cfg.V - 1u), id));
    }

    id<MTLBuffer> b_ids = [ctx.dev newBufferWithBytes:padded.data() length:L_txt * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_x = ctx.alloc_f32(static_cast<size_t>(L_txt) * cfg.H);
    id<MTLBuffer> b_n = ctx.alloc_f32(static_cast<size_t>(L_txt) * cfg.H);
    id<MTLBuffer> b_q = ctx.alloc_f32(static_cast<size_t>(L_txt) * cfg.QH * cfg.HD);
    id<MTLBuffer> b_k = ctx.alloc_f32(static_cast<size_t>(L_txt) * cfg.KVH * cfg.HD);
    id<MTLBuffer> b_v = ctx.alloc_f32(static_cast<size_t>(L_txt) * cfg.KVH * cfg.HD);
    id<MTLBuffer> b_att = ctx.alloc_f32(static_cast<size_t>(L_txt) * cfg.QH * cfg.HD);
    id<MTLBuffer> b_o = ctx.alloc_f32(static_cast<size_t>(L_txt) * cfg.H);
    id<MTLBuffer> b_g = ctx.alloc_f32(static_cast<size_t>(L_txt) * cfg.I);
    id<MTLBuffer> b_u = ctx.alloc_f32(static_cast<size_t>(L_txt) * cfg.I);

    {
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        struct { uint32_t kind, M, H, bits, gs, wpr; } ep = { emb.kind, L_txt, cfg.H, emb.bits, emb.gs, emb.wpr };
        [enc setComputePipelineState:ctx.p_embed];
        [enc setBuffer:emb.w offset:0 atIndex:0];
        [enc setBuffer:(emb.s ? emb.s : ctx.dummy) offset:0 atIndex:1];
        [enc setBuffer:(emb.b ? emb.b : ctx.dummy) offset:0 atIndex:2];
        [enc setBuffer:b_ids offset:0 atIndex:3];
        [enc setBuffer:b_x offset:0 atIndex:4];
        [enc setBytes:&ep length:sizeof(ep) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(cfg.H, L_txt, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding]; [cb commit];
        if (!ctx.wait_cb(cb, "causal_te_emb")) return false;
    }

    for (uint32_t li = 0; li < max_layer; ++li) {
        @autoreleasepool {
            std::string lp = mp + "layers." + std::to_string(li);
            id<MTLBuffer> in_nw = load_vec_f32_mtl(ctx.dev, st, lp + ".input_layernorm.weight", tb);
            id<MTLBuffer> post_nw = load_vec_f32_mtl(ctx.dev, st, lp + ".post_attention_layernorm.weight", tb);
            id<MTLBuffer> q_nw = load_vec_f32_mtl(ctx.dev, st, lp + ".self_attn.q_norm.weight", tb);
            id<MTLBuffer> k_nw = load_vec_f32_mtl(ctx.dev, st, lp + ".self_attn.k_norm.weight", tb);
            MtlLinear q_p, k_p, v_p, o_p, g_p, u_p, d_p;
            load_mtl_linear(ctx.dev, st, lp + ".self_attn.q_proj", cfg.QH * cfg.HD, cfg.H, q_p, tb, te_requant);
            load_mtl_linear(ctx.dev, st, lp + ".self_attn.k_proj", cfg.KVH * cfg.HD, cfg.H, k_p, tb, te_requant);
            load_mtl_linear(ctx.dev, st, lp + ".self_attn.v_proj", cfg.KVH * cfg.HD, cfg.H, v_p, tb, te_requant);
            load_mtl_linear(ctx.dev, st, lp + ".self_attn.o_proj", cfg.H, cfg.QH * cfg.HD, o_p, tb, te_requant);
            load_mtl_linear(ctx.dev, st, lp + ".mlp.gate_proj", cfg.I, cfg.H, g_p, tb, te_requant);
            load_mtl_linear(ctx.dev, st, lp + ".mlp.up_proj",   cfg.I, cfg.H, u_p, tb, te_requant);
            load_mtl_linear(ctx.dev, st, lp + ".mlp.down_proj", cfg.H, cfg.I, d_p, tb, te_requant);

            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            struct { uint32_t M, H; float eps; uint32_t hw; } rp = { L_txt, cfg.H, cfg.rms_eps, 1u };
            [enc setComputePipelineState:ctx.p_rms];
            [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:in_nw offset:0 atIndex:1]; [enc setBuffer:b_n offset:0 atIndex:2];
            [enc setBytes:&rp length:sizeof(rp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(L_txt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            ctx.encode_linear(enc, q_p, b_n, 0, b_q, 0, L_txt);
            ctx.encode_linear(enc, k_p, b_n, 0, b_k, 0, L_txt);
            ctx.encode_linear(enc, v_p, b_n, 0, b_v, 0, L_txt);

            if (q_nw && k_nw) {
                struct { uint32_t M, nh, hd; float eps; } hqp = { L_txt, cfg.QH, cfg.HD, cfg.rms_eps }, hkp = { L_txt, cfg.KVH, cfg.HD, cfg.rms_eps };
                [enc setComputePipelineState:ctx.p_hrms];
                [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:q_nw offset:0 atIndex:1]; [enc setBytes:&hqp length:sizeof(hqp) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(cfg.QH, L_txt, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc setBuffer:b_k offset:0 atIndex:0]; [enc setBuffer:k_nw offset:0 atIndex:1]; [enc setBytes:&hkp length:sizeof(hkp) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(cfg.KVH, L_txt, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }

            struct { uint32_t M, vl, nh, hd; float th; } qrp = { L_txt, n_val, cfg.QH, cfg.HD, cfg.rope_theta }, krp = { L_txt, n_val, cfg.KVH, cfg.HD, cfg.rope_theta };
            [enc setComputePipelineState:ctx.p_qrope];
            [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBytes:&qrp length:sizeof(qrp) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(cfg.QH, L_txt, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc setBuffer:b_k offset:0 atIndex:0]; [enc setBytes:&krp length:sizeof(krp) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(cfg.KVH, L_txt, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            ctx.encode_sdpa(enc, b_q, 0, b_k, 0, b_v, 0, nil, b_att, L_txt, L_txt, n_val, cfg.QH, cfg.KVH, cfg.HD, 1.0f / std::sqrt(static_cast<float>(cfg.HD)), 1u, 0u);

            ctx.encode_linear(enc, o_p, b_att, 0, b_o, 0, L_txt);
            struct { uint32_t M, H, hg, go, ut, gs; float al; } rg = { L_txt, cfg.H, 0u, 0u, 0u, 0u, 1.0f };
            [enc setComputePipelineState:ctx.p_res_g];
            [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1]; [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rg length:sizeof(rg) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(L_txt * cfg.H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:ctx.p_rms];
            [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:post_nw offset:0 atIndex:1]; [enc setBuffer:b_n offset:0 atIndex:2];
            [enc setBytes:&rp length:sizeof(rp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(L_txt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            ctx.encode_linear(enc, g_p, b_n, 0, b_g, 0, L_txt);
            ctx.encode_linear(enc, u_p, b_n, 0, b_u, 0, L_txt);
            struct { uint32_t n, k; } ap = { L_txt * cfg.I, 0u };
            [enc setComputePipelineState:ctx.p_act_pair];
            [enc setBuffer:b_g offset:0 atIndex:0]; [enc setBuffer:b_u offset:0 atIndex:1]; [enc setBuffer:b_g offset:0 atIndex:2]; [enc setBytes:&ap length:sizeof(ap) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(L_txt * cfg.I, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            ctx.encode_linear(enc, d_p, b_g, 0, b_o, 0, L_txt);
            [enc setComputePipelineState:ctx.p_res_g];
            [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1]; [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rg length:sizeof(rg) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(L_txt * cfg.H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc endEncoding]; [cb commit];
            if (!ctx.wait_cb(cb, "causal_te_layer")) return false;

            for (size_t ti = 0; ti < cfg.tap_layers.size(); ++ti) {
                if (cfg.tap_layers[ti] == li) {
                    const float* src = static_cast<const float*>([b_x contents]);
                    float* dst = static_cast<float*>([b_out contents]);
                    if (cfg.interleave_taps) {
                        for (uint32_t m = 0; m < L_txt; ++m)
                            for (uint32_t h = 0; h < cfg.H; ++h)
                                dst[(static_cast<size_t>(m) * cfg.H + h) * n_taps + ti] = src[static_cast<size_t>(m) * cfg.H + h];
                    } else {
                        for (uint32_t m = 0; m < L_txt; ++m)
                            std::memcpy(dst + static_cast<size_t>(m) * out_dim + ti * cfg.H, src + static_cast<size_t>(m) * cfg.H, cfg.H * 4);
                    }
                }
            }
        }
    }

    if (cfg.tap_layers.empty()) {
        if (cfg.apply_final_norm && st.has(mp + "norm.weight")) {
            id<MTLBuffer> fn = load_vec_f32_mtl(ctx.dev, st, mp + "norm.weight", tb);
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            struct { uint32_t M, H; float eps; uint32_t hw; } rp = { L_txt, cfg.H, cfg.rms_eps, 1u };
            [enc setComputePipelineState:ctx.p_rms];
            [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:fn offset:0 atIndex:1]; [enc setBuffer:b_out offset:0 atIndex:2];
            [enc setBytes:&rp length:sizeof(rp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(L_txt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding]; [cb commit];
            if (!ctx.wait_cb(cb, "causal_te_final_norm")) return false;
        } else {
            std::memcpy([b_out contents], [b_x contents], static_cast<size_t>(L_txt) * cfg.H * 4);
        }
    }

    te_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

/* ============================================================================
 * C. FLUX.1 T5-XXL (24L, shared block-0 rel bias, t5_blocks.* / encoder.block.*)
 *    & CLIP-L (12L QuickGELU, argmax pool)
 * ============================================================================ */
static bool run_t5_xxl_mtl(
    MtlDiffCtx& ctx, const std::string& t5_path, const std::vector<int32_t>& valid_ids,
    uint32_t L_txt, id<MTLBuffer> b_out_4096, double& te_ms)
{
    auto t0 = std::chrono::steady_clock::now();
    std::memset([b_out_4096 contents], 0, static_cast<size_t>(L_txt) * 4096u * 4);
    if (t5_path.empty()) {
        DetRng rng(5151ULL);
        rng.fill_randn(static_cast<float*>([b_out_4096 contents]), static_cast<size_t>(L_txt) * 4096u);
        te_ms = 0.1;
        return true;
    }
    SafetensorStore st;
    if (!st.index_path(t5_path)) return false;
    const bool is_mflux = st.has("t5_blocks.0.attention.SelfAttention.q.weight");
    const uint32_t H = 4096u, NH = 64u, HD = 64u, FF = 10240u;
    uint32_t V = 32128u, dummy_k = H;
    if (linear_shape_from_st(st, "shared", V, dummy_k)) {}
    else if (linear_shape_from_st(st, "encoder.embed_tokens", V, dummy_k)) {}
    size_t tb = 0;

    MtlLinear emb;
    if (!load_mtl_linear_alias(ctx.dev, st, "shared", "encoder.embed_tokens", V, H, emb, tb, "none", false)) return false;

    std::vector<int32_t> ids(L_txt, 0);
    uint32_t n_val = std::min<uint32_t>(L_txt, static_cast<uint32_t>(valid_ids.size()));
    for (uint32_t i = 0; i < n_val; ++i) ids[i] = std::max(0, std::min<int32_t>(static_cast<int32_t>(V - 1u), valid_ids[i]));
    id<MTLBuffer> b_ids = [ctx.dev newBufferWithBytes:ids.data() length:L_txt * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_x = ctx.alloc_f32(static_cast<size_t>(L_txt) * H);
    {
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        struct { uint32_t kind, M, H, bits, gs, wpr; } ep = { emb.kind, L_txt, H, emb.bits, emb.gs, emb.wpr };
        [enc setComputePipelineState:ctx.p_embed];
        [enc setBuffer:emb.w offset:0 atIndex:0]; [enc setBuffer:(emb.s ? emb.s : ctx.dummy) offset:0 atIndex:1];
        [enc setBuffer:(emb.b ? emb.b : ctx.dummy) offset:0 atIndex:2]; [enc setBuffer:b_ids offset:0 atIndex:3];
        [enc setBuffer:b_x offset:0 atIndex:4]; [enc setBytes:&ep length:sizeof(ep) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(H, L_txt, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding]; [cb commit];
        if (!ctx.wait_cb(cb, "t5_emb")) return false;
    }

    /* Block-0 shared relative attention bias [32, 64] (supports quantized MFLUX-Q8 too!) */
    id<MTLBuffer> b_rb = ctx.alloc_f32(static_cast<size_t>(L_txt) * L_txt * NH);
    std::memset([b_rb contents], 0, static_cast<size_t>(L_txt) * L_txt * NH * 4);
    {
        std::string rb_pref = is_mflux ? "t5_blocks.0.attention.SelfAttention.relative_attention_bias"
                                       : "encoder.block.0.layer.0.SelfAttention.relative_attention_bias";
        MtlLinear rb_emb;
        if (load_mtl_linear(ctx.dev, st, rb_pref, 32u, NH, rb_emb, tb, "none", false)) {
            int32_t bidx[32]; for (int32_t i = 0; i < 32; ++i) bidx[i] = i;
            id<MTLBuffer> b_bidx = [ctx.dev newBufferWithBytes:bidx length:32 * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_pe = ctx.alloc_f32(32u * NH);
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            struct { uint32_t kind, M, H, bits, gs, wpr; } ep = { rb_emb.kind, 32u, NH, rb_emb.bits, rb_emb.gs, rb_emb.wpr };
            [enc setComputePipelineState:ctx.p_embed];
            [enc setBuffer:rb_emb.w offset:0 atIndex:0]; [enc setBuffer:(rb_emb.s ? rb_emb.s : ctx.dummy) offset:0 atIndex:1];
            [enc setBuffer:(rb_emb.b ? rb_emb.b : ctx.dummy) offset:0 atIndex:2]; [enc setBuffer:b_bidx offset:0 atIndex:3];
            [enc setBuffer:b_pe offset:0 atIndex:4]; [enc setBytes:&ep length:sizeof(ep) atIndex:5];
            [enc dispatchThreads:MTLSizeMake(NH, 32u, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc endEncoding]; [cb commit];
            if (!ctx.wait_cb(cb, "t5_rel_bias")) return false;
            const float* h_pe = static_cast<const float*>([b_pe contents]);
            float* h_rb = static_cast<float*>([b_rb contents]);
            for (uint32_t q = 0; q < L_txt; ++q)
                for (uint32_t k = 0; k < L_txt; ++k) {
                    uint32_t bkt = t5_rel_bucket_bidir(static_cast<int32_t>(k) - static_cast<int32_t>(q));
                    std::memcpy(&h_rb[(static_cast<size_t>(q) * L_txt + k) * NH], &h_pe[bkt * NH], NH * 4);
                }
        }
    }

    id<MTLBuffer> b_n = ctx.alloc_f32(static_cast<size_t>(L_txt) * H), b_q = ctx.alloc_f32(static_cast<size_t>(L_txt) * H);
    id<MTLBuffer> b_k = ctx.alloc_f32(static_cast<size_t>(L_txt) * H), b_v = ctx.alloc_f32(static_cast<size_t>(L_txt) * H);
    id<MTLBuffer> b_att = ctx.alloc_f32(static_cast<size_t>(L_txt) * H), b_o = ctx.alloc_f32(static_cast<size_t>(L_txt) * H);
    id<MTLBuffer> b_g = ctx.alloc_f32(static_cast<size_t>(L_txt) * FF), b_u = ctx.alloc_f32(static_cast<size_t>(L_txt) * FF);

    for (uint32_t li = 0; li < 24u; ++li) {
        @autoreleasepool {
            std::string bp = is_mflux ? ("t5_blocks." + std::to_string(li)) : ("encoder.block." + std::to_string(li));
            std::string ap = is_mflux ? (bp + ".attention.SelfAttention") : (bp + ".layer.0.SelfAttention");
            std::string fp = is_mflux ? (bp + ".ff.DenseReluDense") : (bp + ".layer.1.DenseReluDense");
            id<MTLBuffer> n1 = load_vec_f32_mtl(ctx.dev, st, is_mflux ? (bp + ".attention.layer_norm.weight") : (bp + ".layer.0.layer_norm.weight"), tb);
            id<MTLBuffer> n2 = load_vec_f32_mtl(ctx.dev, st, is_mflux ? (bp + ".ff.layer_norm.weight") : (bp + ".layer.1.layer_norm.weight"), tb);
            MtlLinear ql, kl, vl, ol, w0, w1, wo;
            load_mtl_linear(ctx.dev, st, ap + ".q", H, H, ql, tb, "none", false);
            load_mtl_linear(ctx.dev, st, ap + ".k", H, H, kl, tb, "none", false);
            load_mtl_linear(ctx.dev, st, ap + ".v", H, H, vl, tb, "none", false);
            load_mtl_linear(ctx.dev, st, ap + ".o", H, H, ol, tb, "none", false);
            load_mtl_linear(ctx.dev, st, fp + ".wi_0", FF, H, w0, tb, "none", false);
            load_mtl_linear(ctx.dev, st, fp + ".wi_1", FF, H, w1, tb, "none", false);
            load_mtl_linear(ctx.dev, st, fp + ".wo",   H, FF, wo, tb, "none", false);

            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            struct { uint32_t M, H; float eps; uint32_t hw; } rp = { L_txt, H, 1e-6f, 1u };
            [enc setComputePipelineState:ctx.p_rms];
            [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:n1 offset:0 atIndex:1]; [enc setBuffer:b_n offset:0 atIndex:2]; [enc setBytes:&rp length:sizeof(rp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(L_txt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            ctx.encode_linear(enc, ql, b_n, 0, b_q, 0, L_txt);
            ctx.encode_linear(enc, kl, b_n, 0, b_k, 0, L_txt);
            ctx.encode_linear(enc, vl, b_n, 0, b_v, 0, L_txt);
            ctx.encode_sdpa(enc, b_q, 0, b_k, 0, b_v, 0, b_rb, b_att, L_txt, L_txt, L_txt, NH, NH, HD, 1.0f, 0u, 1u);
            ctx.encode_linear(enc, ol, b_att, 0, b_o, 0, L_txt);

            struct { uint32_t M, H, hg, go, ut, gs; float al; } rg = { L_txt, H, 0u, 0u, 0u, 0u, 1.0f };
            [enc setComputePipelineState:ctx.p_res_g];
            [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1]; [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rg length:sizeof(rg) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(L_txt * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:ctx.p_rms];
            [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:n2 offset:0 atIndex:1]; [enc setBuffer:b_n offset:0 atIndex:2]; [enc setBytes:&rp length:sizeof(rp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(L_txt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            ctx.encode_linear(enc, w0, b_n, 0, b_g, 0, L_txt);
            ctx.encode_linear(enc, w1, b_n, 0, b_u, 0, L_txt);
            struct { uint32_t n, k; } ap_p = { L_txt * FF, 1u };
            [enc setComputePipelineState:ctx.p_act_pair];
            [enc setBuffer:b_g offset:0 atIndex:0]; [enc setBuffer:b_u offset:0 atIndex:1]; [enc setBuffer:b_g offset:0 atIndex:2]; [enc setBytes:&ap_p length:sizeof(ap_p) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(L_txt * FF, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ctx.encode_linear(enc, wo, b_g, 0, b_o, 0, L_txt);
            [enc setComputePipelineState:ctx.p_res_g];
            [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1]; [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rg length:sizeof(rg) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(L_txt * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding]; [cb commit];
            if (!ctx.wait_cb(cb, "t5_layer")) return false;
        }
    }
    id<MTLBuffer> fn = load_vec_f32_alias_mtl(ctx.dev, st, "final_layer_norm.weight", "encoder.final_layer_norm.weight", tb);
    id<MTLCommandBuffer> cb = [ctx.queue commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    struct { uint32_t M, H; float eps; uint32_t hw; } rp = { L_txt, H, 1e-6f, 1u };
    [enc setComputePipelineState:ctx.p_rms];
    [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:fn offset:0 atIndex:1]; [enc setBuffer:b_out_4096 offset:0 atIndex:2]; [enc setBytes:&rp length:sizeof(rp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(L_txt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding]; [cb commit];
    if (!ctx.wait_cb(cb, "t5_final_norm")) return false;
    te_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

static bool run_clip_l_mtl(
    MtlDiffCtx& ctx, const std::string& clip_path, const std::vector<int32_t>& clip_ids,
    id<MTLBuffer> b_pooled_768, double& te_ms)
{
    auto t0 = std::chrono::steady_clock::now();
    const uint32_t S = 77u, H = 768u, NH = 12u, HD = 64u, MLP = 3072u;
    if (clip_path.empty()) {
        DetRng rng(7680ULL);
        rng.fill_randn(static_cast<float*>([b_pooled_768 contents]), H);
        te_ms = 0.1;
        return true;
    }
    SafetensorStore st;
    if (!st.index_path(clip_path)) return false;
    size_t tb = 0;

    std::vector<int32_t> ids(S, 49407);
    if (clip_ids.empty()) {
        ids[0] = 49406; ids[1] = 320; ids[2] = 2368; ids[3] = 49407;
    } else {
        uint32_t nv = std::min<uint32_t>(S, static_cast<uint32_t>(clip_ids.size()));
        for (uint32_t i = 0; i < nv; ++i) ids[i] = std::max(0, std::min(49407, clip_ids[i]));
    }
    uint32_t argmax_idx = 0u;
    for (uint32_t i = 1u; i < S; ++i) if (ids[i] > ids[argmax_idx]) argmax_idx = i;
    int32_t pos_ids[77]; for (int32_t i = 0; i < 77; ++i) pos_ids[i] = i;

    MtlLinear tok_e, pos_e;
    if (!load_mtl_linear(ctx.dev, st, "text_model.embeddings.token_embedding", 49408u, H, tok_e, tb, "none", false)) return false;
    if (!load_mtl_linear(ctx.dev, st, "text_model.embeddings.position_embedding", S, H, pos_e, tb, "none", false)) return false;

    id<MTLBuffer> b_ids = [ctx.dev newBufferWithBytes:ids.data() length:S * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_pids = [ctx.dev newBufferWithBytes:pos_ids length:S * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_x = ctx.alloc_f32(S * H), b_pe = ctx.alloc_f32(S * H), b_n = ctx.alloc_f32(S * H);
    id<MTLBuffer> b_q = ctx.alloc_f32(S * H), b_k = ctx.alloc_f32(S * H), b_v = ctx.alloc_f32(S * H);
    id<MTLBuffer> b_att = ctx.alloc_f32(S * H), b_o = ctx.alloc_f32(S * H), b_m = ctx.alloc_f32(S * MLP);

    {
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        struct { uint32_t kind, M, H, bits, gs, wpr; } ep1 = { tok_e.kind, S, H, tok_e.bits, tok_e.gs, tok_e.wpr };
        struct { uint32_t kind, M, H, bits, gs, wpr; } ep2 = { pos_e.kind, S, H, pos_e.bits, pos_e.gs, pos_e.wpr };
        [enc setComputePipelineState:ctx.p_embed];
        [enc setBuffer:tok_e.w offset:0 atIndex:0]; [enc setBuffer:(tok_e.s ? tok_e.s : ctx.dummy) offset:0 atIndex:1];
        [enc setBuffer:(tok_e.b ? tok_e.b : ctx.dummy) offset:0 atIndex:2]; [enc setBuffer:b_ids offset:0 atIndex:3];
        [enc setBuffer:b_x offset:0 atIndex:4]; [enc setBytes:&ep1 length:sizeof(ep1) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(H, S, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc setBuffer:pos_e.w offset:0 atIndex:0]; [enc setBuffer:(pos_e.s ? pos_e.s : ctx.dummy) offset:0 atIndex:1];
        [enc setBuffer:(pos_e.b ? pos_e.b : ctx.dummy) offset:0 atIndex:2]; [enc setBuffer:b_pids offset:0 atIndex:3];
        [enc setBuffer:b_pe offset:0 atIndex:4]; [enc setBytes:&ep2 length:sizeof(ep2) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(H, S, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        struct { uint32_t M, H, mode; } arp = { S, H, 1u };
        [enc setComputePipelineState:ctx.p_add_row];
        [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_pe offset:0 atIndex:1]; [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&arp length:sizeof(arp) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(S * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding]; [cb commit];
        if (!ctx.wait_cb(cb, "clip_emb")) return false;
    }

    for (uint32_t li = 0; li < 12u; ++li) {
        @autoreleasepool {
            std::string lp = "text_model.encoder.layers." + std::to_string(li);
            id<MTLBuffer> ln1w = load_vec_f32_mtl(ctx.dev, st, lp + ".layer_norm1.weight", tb);
            id<MTLBuffer> ln1b = load_vec_f32_mtl(ctx.dev, st, lp + ".layer_norm1.bias", tb);
            id<MTLBuffer> ln2w = load_vec_f32_mtl(ctx.dev, st, lp + ".layer_norm2.weight", tb);
            id<MTLBuffer> ln2b = load_vec_f32_mtl(ctx.dev, st, lp + ".layer_norm2.bias", tb);
            MtlLinear qp, kp, vp, op, fc1, fc2;
            load_mtl_linear(ctx.dev, st, lp + ".self_attn.q_proj", H, H, qp, tb);
            load_mtl_linear(ctx.dev, st, lp + ".self_attn.k_proj", H, H, kp, tb);
            load_mtl_linear(ctx.dev, st, lp + ".self_attn.v_proj", H, H, vp, tb);
            load_mtl_linear(ctx.dev, st, lp + ".self_attn.out_proj", H, H, op, tb);
            load_mtl_linear(ctx.dev, st, lp + ".mlp.fc1", MLP, H, fc1, tb);
            load_mtl_linear(ctx.dev, st, lp + ".mlp.fc2", H, MLP, fc2, tb);

            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            struct { uint32_t M, H; float eps; uint32_t wb, hm, sco, sho, ms; } ln = { S, H, 1e-5f, 1u, 0u, 0u, 0u, 0u };
            [enc setComputePipelineState:ctx.p_ln_mod];
            [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:ln1w offset:0 atIndex:1]; [enc setBuffer:ln1b offset:0 atIndex:2];
            [enc setBuffer:ctx.dummy offset:0 atIndex:3]; [enc setBuffer:b_n offset:0 atIndex:4]; [enc setBytes:&ln length:sizeof(ln) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(S, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            ctx.encode_linear(enc, qp, b_n, 0, b_q, 0, S);
            ctx.encode_linear(enc, kp, b_n, 0, b_k, 0, S);
            ctx.encode_linear(enc, vp, b_n, 0, b_v, 0, S);
            ctx.encode_sdpa(enc, b_q, 0, b_k, 0, b_v, 0, nil, b_att, S, S, S, NH, NH, HD, 1.0f / std::sqrt(64.0f), 1u, 0u);
            ctx.encode_linear(enc, op, b_att, 0, b_o, 0, S);
            struct { uint32_t M, H, hg, go, ut, gs; float al; } rg = { S, H, 0u, 0u, 0u, 0u, 1.0f };
            [enc setComputePipelineState:ctx.p_res_g];
            [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1]; [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rg length:sizeof(rg) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(S * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:ctx.p_ln_mod];
            [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:ln2w offset:0 atIndex:1]; [enc setBuffer:ln2b offset:0 atIndex:2];
            [enc setBuffer:ctx.dummy offset:0 atIndex:3]; [enc setBuffer:b_n offset:0 atIndex:4]; [enc setBytes:&ln length:sizeof(ln) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(S, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            ctx.encode_linear(enc, fc1, b_n, 0, b_m, 0, S);
            struct { uint32_t n, k; } ua = { S * MLP, 3u }; /* QuickGELU! */
            [enc setComputePipelineState:ctx.p_uact];
            [enc setBuffer:b_m offset:0 atIndex:0]; [enc setBytes:&ua length:sizeof(ua) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(S * MLP, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ctx.encode_linear(enc, fc2, b_m, 0, b_o, 0, S);
            [enc setComputePipelineState:ctx.p_res_g];
            [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1]; [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rg length:sizeof(rg) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(S * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding]; [cb commit];
            if (!ctx.wait_cb(cb, "clip_layer")) return false;
        }
    }
    id<MTLBuffer> fnw = load_vec_f32_mtl(ctx.dev, st, "text_model.final_layer_norm.weight", tb);
    id<MTLBuffer> fnb = load_vec_f32_mtl(ctx.dev, st, "text_model.final_layer_norm.bias", tb);
    id<MTLCommandBuffer> cb = [ctx.queue commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    struct { uint32_t M, H; float eps; uint32_t wb, hm, sco, sho, ms; } ln = { S, H, 1e-5f, 1u, 0u, 0u, 0u, 0u };
    [enc setComputePipelineState:ctx.p_ln_mod];
    [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:fnw offset:0 atIndex:1]; [enc setBuffer:fnb offset:0 atIndex:2];
    [enc setBuffer:ctx.dummy offset:0 atIndex:3]; [enc setBuffer:b_n offset:0 atIndex:4]; [enc setBytes:&ln length:sizeof(ln) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(S, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding]; [cb commit];
    if (!ctx.wait_cb(cb, "clip_final_norm")) return false;

    const float* hn = static_cast<const float*>([b_n contents]);
    std::memcpy([b_pooled_768 contents], hn + static_cast<size_t>(argmax_idx) * H, H * 4);
    te_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

/* ============================================================================
 * D. Pipeline 1 (Parameterized): FLUX.2 (klein-4B / klein-9B / klein-9b-kv / base / dev)
 * ============================================================================ */
struct MtlFlux2Double {
    MtlLinear to_q, to_k, to_v, to_out, add_q, add_k, add_v, to_add_out;
    id<MTLBuffer> nq = nil, nk = nil, naq = nil, nak = nil;
    MtlLinear ff_in, ff_out, ffc_in, ffc_out;
};

struct MtlFlux2Single {
    MtlLinear qkv_mlp, to_out;
    id<MTLBuffer> nq = nil, nk = nil;
};

static int run_flux2_pipeline_mtl(
    MtlDiffCtx& ctx, const std::string& mode, const std::string& dit_path,
    const std::string& te_path, const std::string& vae_path,
    const std::vector<int32_t>& tok_ids, uint32_t L_txt, uint32_t H_img, uint32_t W_img,
    uint32_t steps, float guidance, float teacache_thresh, bool kv_edit, uint64_t seed, const std::string& requant,
    const std::string& ref_in, const std::string& out_path, const std::string& psnr_ref)
{
    SafetensorStore st_probe;
    if (!st_probe.index_path(dit_path)) return 1;
    uint32_t D = 3072u, HD = 128u, NH = 24u, MLP = 9216u, J_DIM = 7680u, N_DBL = 5u, N_SNG = 20u;
    uint32_t pn = 0, pk = 0;
    if (linear_shape_from_st(st_probe, "x_embedder", pn, pk)) D = pn;
    if (linear_shape_from_st(st_probe, "context_embedder", pn, pk)) J_DIM = pk;
    if (linear_shape_from_st(st_probe, "transformer_blocks.0.ff.linear_out", pn, pk)) MLP = pk;
    if (const TensorEntry* tnq = st_probe.get("transformer_blocks.0.attn.norm_q.weight")) HD = static_cast<uint32_t>(tnq->shape.back());
    NH = D / std::max(1u, HD);
    uint32_t c_dbl = count_indexed_blocks(st_probe, "transformer_blocks.", ".attn.to_q", 32u);
    uint32_t c_sng = count_indexed_blocks(st_probe, "single_transformer_blocks.", ".attn.to_qkv_mlp_proj", 80u);
    if (c_dbl > 0u) N_DBL = c_dbl;
    if (c_sng > 0u) N_SNG = c_sng;

    const uint32_t Hp = H_img / 16u, Wp = W_img / 16u, N_tgt = Hp * Wp;
    bool is_edit = (mode == "edit");

    std::vector<float> ref_rgb(static_cast<size_t>(H_img * W_img) * 3u, 0.0f), ref_lat_n128;
    double vae_enc_ms = 0.0;
    if (is_edit) {
        bool loaded = false;
        if (!ref_in.empty() && ref_in != "circle") {
            FILE* rf = std::fopen(ref_in.c_str(), "rb");
            if (rf) { size_t got = std::fread(ref_rgb.data(), 4, ref_rgb.size(), rf); std::fclose(rf); loaded = (got == ref_rgb.size()); }
        }
        if (!loaded) {
            float cy = H_img * 0.5f, cx = W_img * 0.5f, rad = std::min(H_img, W_img) * 0.28f;
            for (uint32_t y = 0; y < H_img; ++y)
                for (uint32_t x = 0; x < W_img; ++x) {
                    float dy = static_cast<float>(y) - cy, dx = static_cast<float>(x) - cx;
                    bool in_c = (dx * dx + dy * dy) <= (rad * rad);
                    float* p = ref_rgb.data() + (static_cast<size_t>(y) * W_img + x) * 3u;
                    p[0] = in_c ? 0.10f : 0.06f; p[1] = in_c ? 0.85f : 0.08f; p[2] = in_c ? 0.92f : 0.20f;
                }
        }
        if (!run_mtl_flux2_vae_encode(ctx, vae_path, ref_rgb, H_img, W_img, ref_lat_n128, vae_enc_ms)) return 1;
    }

    MtlCausalTeCfg te_cfg;
    te_cfg.tap_layers = (J_DIM == 15360u) ? std::vector<uint32_t>{ 9u, 19u, 29u } : std::vector<uint32_t>{ 8u, 17u, 26u };
    id<MTLBuffer> b_txt_in = ctx.alloc_f32(static_cast<size_t>(L_txt) * J_DIM);
    uint32_t te_dim = J_DIM;
    double te_ms = 0.0;
    if (!run_causal_decoder_te_mtl(ctx, te_path, te_cfg, tok_ids, L_txt, b_txt_in, te_dim, te_ms)) return 1;

    DetRng rng(seed);
    std::vector<float> lat(static_cast<size_t>(N_tgt) * 128u);
    rng.fill_randn(lat.data(), lat.size());

    double dit_load_ms = 0.0, dit_ms = 0.0;
    size_t dit_bytes = 0;
    const char* qlabel = "BF16";
    uint32_t tea_skips = 0u;

    @autoreleasepool {
        auto tl0 = std::chrono::steady_clock::now();
        SafetensorStore st;
        if (!st.index_path(dit_path)) return 1;
        MtlLinear x_emb, ctx_emb, t_lin1, t_lin2, g_lin1, g_lin2, mod_img, mod_txt, mod_sng, norm_out_lin, proj_out;
        load_mtl_linear(ctx.dev, st, "x_embedder", D, 128u, x_emb, dit_bytes, requant);
        load_mtl_linear(ctx.dev, st, "context_embedder", D, J_DIM, ctx_emb, dit_bytes, requant);
        load_mtl_linear_alias(ctx.dev, st, "time_guidance_embed.linear_1", "time_guidance_embed.timestep_embedder.linear_1", D, 256u, t_lin1, dit_bytes, requant);
        load_mtl_linear_alias(ctx.dev, st, "time_guidance_embed.linear_2", "time_guidance_embed.timestep_embedder.linear_2", D, D, t_lin2, dit_bytes, requant);
        bool has_guid = load_mtl_linear(ctx.dev, st, "time_guidance_embed.guidance_embedder.linear_1", D, 256u, g_lin1, dit_bytes, requant) &&
                        load_mtl_linear(ctx.dev, st, "time_guidance_embed.guidance_embedder.linear_2", D, D, g_lin2, dit_bytes, requant);
        load_mtl_linear(ctx.dev, st, "double_stream_modulation_img.linear", 6u * D, D, mod_img, dit_bytes, requant);
        load_mtl_linear(ctx.dev, st, "double_stream_modulation_txt.linear", 6u * D, D, mod_txt, dit_bytes, requant);
        load_mtl_linear(ctx.dev, st, "single_stream_modulation.linear", 3u * D, D, mod_sng, dit_bytes, requant);
        load_mtl_linear(ctx.dev, st, "norm_out.linear", 2u * D, D, norm_out_lin, dit_bytes, requant);
        load_mtl_linear(ctx.dev, st, "proj_out", 128u, D, proj_out, dit_bytes, requant);

        std::vector<MtlFlux2Double> dbl(N_DBL);
        for (uint32_t i = 0; i < N_DBL; ++i) {
            std::string bp = "transformer_blocks." + std::to_string(i);
            load_mtl_linear(ctx.dev, st, bp + ".attn.to_q", D, D, dbl[i].to_q, dit_bytes, requant);
            load_mtl_linear(ctx.dev, st, bp + ".attn.to_k", D, D, dbl[i].to_k, dit_bytes, requant);
            load_mtl_linear(ctx.dev, st, bp + ".attn.to_v", D, D, dbl[i].to_v, dit_bytes, requant);
            load_mtl_linear_alias(ctx.dev, st, bp + ".attn.to_out", bp + ".attn.to_out.0", D, D, dbl[i].to_out, dit_bytes, requant);
            load_mtl_linear(ctx.dev, st, bp + ".attn.add_q_proj", D, D, dbl[i].add_q, dit_bytes, requant);
            load_mtl_linear(ctx.dev, st, bp + ".attn.add_k_proj", D, D, dbl[i].add_k, dit_bytes, requant);
            load_mtl_linear(ctx.dev, st, bp + ".attn.add_v_proj", D, D, dbl[i].add_v, dit_bytes, requant);
            load_mtl_linear(ctx.dev, st, bp + ".attn.to_add_out", D, D, dbl[i].to_add_out, dit_bytes, requant);
            dbl[i].nq  = load_vec_f32_mtl(ctx.dev, st, bp + ".attn.norm_q.weight", dit_bytes);
            dbl[i].nk  = load_vec_f32_mtl(ctx.dev, st, bp + ".attn.norm_k.weight", dit_bytes);
            dbl[i].naq = load_vec_f32_mtl(ctx.dev, st, bp + ".attn.norm_added_q.weight", dit_bytes);
            dbl[i].nak = load_vec_f32_mtl(ctx.dev, st, bp + ".attn.norm_added_k.weight", dit_bytes);
            load_mtl_linear(ctx.dev, st, bp + ".ff.linear_in",  2u * MLP, D, dbl[i].ff_in, dit_bytes, requant);
            load_mtl_linear(ctx.dev, st, bp + ".ff.linear_out", D, MLP, dbl[i].ff_out, dit_bytes, requant);
            load_mtl_linear(ctx.dev, st, bp + ".ff_context.linear_in",  2u * MLP, D, dbl[i].ffc_in, dit_bytes, requant);
            load_mtl_linear(ctx.dev, st, bp + ".ff_context.linear_out", D, MLP, dbl[i].ffc_out, dit_bytes, requant);
        }
        std::vector<MtlFlux2Single> sng(N_SNG);
        for (uint32_t i = 0; i < N_SNG; ++i) {
            std::string bp = "single_transformer_blocks." + std::to_string(i);
            load_mtl_linear(ctx.dev, st, bp + ".attn.to_qkv_mlp_proj", 3u * D + 2u * MLP, D, sng[i].qkv_mlp, dit_bytes, requant);
            load_mtl_linear_alias(ctx.dev, st, bp + ".attn.to_out", bp + ".attn.to_out.0", D, D + MLP, sng[i].to_out, dit_bytes, requant);
            sng[i].nq = load_vec_f32_mtl(ctx.dev, st, bp + ".attn.norm_q.weight", dit_bytes);
            sng[i].nk = load_vec_f32_mtl(ctx.dev, st, bp + ".attn.norm_k.weight", dit_bytes);
        }
        dit_load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
        qlabel = weight_kind_str(sng[0].qkv_mlp.kind, sng[0].qkv_mlp.bits);

        uint32_t N_img = is_edit ? (2u * N_tgt) : N_tgt, S_tot = L_txt + N_img;
        std::vector<std::vector<float>> coords(S_tot, std::vector<float>(4, 0.0f));
        for (uint32_t l = 0; l < L_txt; ++l) coords[l] = { 0.0f, 0.0f, 0.0f, static_cast<float>(l) };
        for (uint32_t y = 0; y < Hp; ++y)
            for (uint32_t x = 0; x < Wp; ++x) {
                coords[L_txt + y * Wp + x] = { 0.0f, static_cast<float>(y), static_cast<float>(x), 0.0f };
                if (is_edit) coords[L_txt + N_tgt + y * Wp + x] = { 10.0f, static_cast<float>(y), static_cast<float>(x), 0.0f };
            }
        std::vector<float> h_cos, h_sin;
        host_build_nd_rope(coords, { 32u, 32u, 32u, 32u }, 2000.0, h_cos, h_sin);
        id<MTLBuffer> b_cos = [ctx.dev newBufferWithBytes:h_cos.data() length:h_cos.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_sin = [ctx.dev newBufferWithBytes:h_sin.data() length:h_sin.size() * 4 options:MTLResourceStorageModeShared];

        float mu = compute_flux2_empirical_mu(N_tgt, steps);
        std::vector<float> sigmas(steps + 1);
        for (uint32_t i = 0; i < steps; ++i) {
            float raw_s = (steps == 1u) ? 1.0f : (1.0f - static_cast<float>(i) * (1.0f - 1.0f / static_cast<float>(steps)) / static_cast<float>(steps - 1u));
            float em = std::exp(mu);
            sigmas[i] = em / (em + (1.0f / raw_s - 1.0f));
        }
        sigmas[steps] = 0.0f;

        id<MTLBuffer> b_lat_in = ctx.alloc_f32(static_cast<size_t>(N_img) * 128u);
        id<MTLBuffer> b_img = ctx.alloc_f32(static_cast<size_t>(N_img) * D);
        id<MTLBuffer> b_txt = ctx.alloc_f32(static_cast<size_t>(L_txt) * D);
        id<MTLBuffer> b_all = ctx.alloc_f32(static_cast<size_t>(S_tot) * D);
        id<MTLBuffer> b_n_img = ctx.alloc_f32(static_cast<size_t>(S_tot) * D);
        id<MTLBuffer> b_n_txt = ctx.alloc_f32(static_cast<size_t>(L_txt) * D);
        id<MTLBuffer> b_q = ctx.alloc_f32(static_cast<size_t>(S_tot) * D);
        id<MTLBuffer> b_k = ctx.alloc_f32(static_cast<size_t>(S_tot) * D);
        id<MTLBuffer> b_v = ctx.alloc_f32(static_cast<size_t>(S_tot) * D);
        id<MTLBuffer> b_att = ctx.alloc_f32(static_cast<size_t>(S_tot) * D);
        id<MTLBuffer> b_proj = ctx.alloc_f32(static_cast<size_t>(S_tot) * D);
        id<MTLBuffer> b_ff2 = ctx.alloc_f32(static_cast<size_t>(S_tot) * 2u * MLP);
        id<MTLBuffer> b_ff1 = ctx.alloc_f32(static_cast<size_t>(S_tot) * MLP);
        id<MTLBuffer> b_sng_p = ctx.alloc_f32(static_cast<size_t>(S_tot) * (3u * D + 2u * MLP));
        id<MTLBuffer> b_cat = ctx.alloc_f32(static_cast<size_t>(S_tot) * (D + MLP));
        id<MTLBuffer> b_t256 = ctx.alloc_f32(256), b_g256 = ctx.alloc_f32(256);
        id<MTLBuffer> b_temb = ctx.alloc_f32(D), b_tsilu = ctx.alloc_f32(D), b_gemb = ctx.alloc_f32(D);
        id<MTLBuffer> b_mi = ctx.alloc_f32(6u * D), b_mt = ctx.alloc_f32(6u * D), b_ms = ctx.alloc_f32(3u * D), b_mo = ctx.alloc_f32(2u * D);
        id<MTLBuffer> b_vout = ctx.alloc_f32(static_cast<size_t>(N_tgt) * 128u);
        id<MTLBuffer> b_tea_snap = (teacache_thresh > 0.0f) ? ctx.alloc_f32(static_cast<size_t>(N_tgt) * D) : nil;
        id<MTLBuffer> b_tea_res  = (teacache_thresh > 0.0f) ? ctx.alloc_f32(static_cast<size_t>(N_tgt) * D) : nil;
        id<MTLBuffer> b_tea_mod0 = (teacache_thresh > 0.0f) ? ctx.alloc_f32(static_cast<size_t>(N_tgt) * D) : nil;
        DiffTeaCache tea;
        tea.reset(teacache_thresh, steps);
        bool has_tea_res = false;

        /* Klein-9B-KV Edit Reference KV Cache (steps 1..N-1 skip reference QKV & FFN projections!) */
        std::vector<id<MTLBuffer>> kv_dbl_k, kv_dbl_v, kv_sng_k, kv_sng_v;
        const bool use_kv_cache = is_edit && kv_edit;
        if (use_kv_cache) {
            for (uint32_t i = 0; i < N_DBL; ++i) {
                kv_dbl_k.push_back(ctx.alloc_f32(static_cast<size_t>(N_tgt) * D));
                kv_dbl_v.push_back(ctx.alloc_f32(static_cast<size_t>(N_tgt) * D));
            }
            for (uint32_t i = 0; i < N_SNG; ++i) {
                kv_sng_k.push_back(ctx.alloc_f32(static_cast<size_t>(N_tgt) * D));
                kv_sng_v.push_back(ctx.alloc_f32(static_cast<size_t>(N_tgt) * D));
            }
        }

        uint32_t start_step = 0u;
        if (is_edit) {
            std::memcpy(static_cast<float*>([b_lat_in contents]) + static_cast<size_t>(N_tgt) * 128u, ref_lat_n128.data(), ref_lat_n128.size() * 4);
            if (ctx.has_edit_strength) {
                start_step = resolve_edit_start_step(true, ctx.edit_strength, steps);
                mix_edit_latent_for_strength(lat, ref_lat_n128, sigmas[start_step]);
            }
        }
        tea.reset(teacache_thresh, (steps > start_step) ? (steps - start_step) : 1u);

        auto td0 = std::chrono::steady_clock::now();
        for (uint32_t st_i = start_step; st_i < steps; ++st_i) {
            float sig = sigmas[st_i], sig_nxt = sigmas[st_i + 1u];
            host_timestep_sinusoidal(sig * 1000.0f, 256u, static_cast<float*>([b_t256 contents]));
            if (has_guid) host_timestep_sinusoidal((guidance > 0.0f ? guidance : 4.0f) * 1000.0f, 256u, static_cast<float*>([b_g256 contents]));
            std::memcpy([b_lat_in contents], lat.data(), lat.size() * 4);

            const bool cache_fill = use_kv_cache && (st_i == start_step);
            const bool cache_read = use_kv_cache && (st_i > start_step);
            const uint32_t cur_img = cache_read ? N_tgt : N_img;
            const uint32_t cur_sq  = L_txt + cur_img;
            const uint32_t cur_sk  = S_tot;
            const size_t txt_byte_off = static_cast<size_t>(L_txt) * D * 4;
            const size_t ref_byte_off = static_cast<size_t>(L_txt + N_tgt) * D * 4;

            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            ctx.encode_linear(enc, t_lin1, b_t256, 0, b_temb, 0, 1u);
            struct { uint32_t n, k; } ua = { D, 0u };
            [enc setComputePipelineState:ctx.p_uact]; [enc setBuffer:b_temb offset:0 atIndex:0]; [enc setBytes:&ua length:sizeof(ua) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ctx.encode_linear(enc, t_lin2, b_temb, 0, b_tsilu, 0, 1u);
            if (has_guid) {
                ctx.encode_linear(enc, g_lin1, b_g256, 0, b_temb, 0, 1u);
                [enc setComputePipelineState:ctx.p_uact]; [enc setBuffer:b_temb offset:0 atIndex:0]; [enc setBytes:&ua length:sizeof(ua) atIndex:1];
                [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                ctx.encode_linear(enc, g_lin2, b_temb, 0, b_gemb, 0, 1u);
                struct { uint32_t M, H, hg, go, ut, gs; float al; } rgg = { 1u, D, 0u, 0u, 0u, 0u, 1.0f };
                [enc setComputePipelineState:ctx.p_res_g];
                [enc setBuffer:b_tsilu offset:0 atIndex:0]; [enc setBuffer:b_gemb offset:0 atIndex:1]; [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rgg length:sizeof(rgg) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [enc setComputePipelineState:ctx.p_uact]; [enc setBuffer:b_tsilu offset:0 atIndex:0]; [enc setBytes:&ua length:sizeof(ua) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            ctx.encode_linear(enc, mod_img, b_tsilu, 0, b_mi, 0, 1u);
            ctx.encode_linear(enc, mod_txt, b_tsilu, 0, b_mt, 0, 1u);
            ctx.encode_linear(enc, mod_sng, b_tsilu, 0, b_ms, 0, 1u);
            ctx.encode_linear(enc, norm_out_lin, b_tsilu, 0, b_mo, 0, 1u);

            ctx.encode_linear(enc, x_emb,   b_lat_in, 0, b_img, 0, cur_img);
            ctx.encode_linear(enc, ctx_emb, b_txt_in, 0, b_txt, 0, L_txt);

            bool reuse_tea = false;
            if (teacache_thresh > 0.0f) {
                struct { uint32_t M, H; float eps; uint32_t wb, hm, sco, sho, ms; } lnm0 = { N_tgt, D, 1e-6f, 0u, 1u, D, 0u, 0u };
                [enc setComputePipelineState:ctx.p_ln_mod];
                [enc setBuffer:b_img offset:0 atIndex:0]; [enc setBuffer:ctx.dummy offset:0 atIndex:1]; [enc setBuffer:ctx.dummy offset:0 atIndex:2];
                [enc setBuffer:b_mi offset:0 atIndex:3]; [enc setBuffer:b_tea_mod0 offset:0 atIndex:4]; [enc setBytes:&lnm0 length:sizeof(lnm0) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(N_tgt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding]; [cb commit];
                if (!ctx.wait_cb(cb, "flux2_teacache")) return 1;
                reuse_tea = tea.should_skip(st_i - start_step, static_cast<const float*>([b_tea_mod0 contents]), static_cast<size_t>(N_tgt) * D);
                cb = [ctx.queue commandBuffer];
                enc = [cb computeCommandEncoder];
            }

            const size_t tgt_byte_sz = static_cast<size_t>(N_tgt) * D * 4u;
            if (reuse_tea && has_tea_res) {
                [enc endEncoding];
                id<MTLBlitCommandEncoder> blt = [cb blitCommandEncoder];
                [blt copyFromBuffer:b_img sourceOffset:0 toBuffer:b_all destinationOffset:txt_byte_off size:tgt_byte_sz];
                [blt endEncoding];
                enc = [cb computeCommandEncoder];
                struct { uint32_t M, H, hg, go, ut, gs; float al; } rgt = { N_tgt, D, 0u, 0u, 0u, 0u, 1.0f };
                [enc setComputePipelineState:ctx.p_res_g];
                [enc setBuffer:b_all offset:txt_byte_off atIndex:0]; [enc setBuffer:b_tea_res offset:0 atIndex:1];
                [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rgt length:sizeof(rgt) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(N_tgt * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                if (teacache_thresh > 0.0f) {
                    [enc endEncoding];
                    id<MTLBlitCommandEncoder> bls = [cb blitCommandEncoder];
                    [bls copyFromBuffer:b_img sourceOffset:0 toBuffer:b_tea_snap destinationOffset:0 size:tgt_byte_sz];
                    [bls endEncoding];
                    enc = [cb computeCommandEncoder];
                }

                for (uint32_t bi = 0; bi < N_DBL; ++bi) {
                    const auto& b = dbl[bi];
                    /* Fused AdaLN1 + INT8/WHT-256 quant -> Text QKV (3x -> 1x quant!) & Img QKV (3x -> 1x quant!) */
                    MtlDiffCtx::PreQuantProj txt_qkv[3] = { { &b.add_q, b_q, 0u }, { &b.add_k, b_k, 0u }, { &b.add_v, b_v, 0u } };
                    ctx.encode_adaln_linears(enc, b_txt, 0u, nil, nil, b_mt, b_n_txt,
                                             L_txt, D, 1e-6f, false, false, false, true, true, D, 0u, 0u, txt_qkv, 3u);
                    MtlDiffCtx::PreQuantProj img_qkv[3] = {
                        { &b.to_q, b_q, txt_byte_off }, { &b.to_k, b_k, txt_byte_off }, { &b.to_v, b_v, txt_byte_off }
                    };
                    ctx.encode_adaln_linears(enc, b_img, 0u, nil, nil, b_mi, b_n_img,
                                             cur_img, D, 1e-6f, false, false, false, true, true, D, 0u, 0u, img_qkv, 3u);

                    if (!cache_fill && !cache_read && cur_sq == cur_sk && ctx.can_use_flux2_fused_fa_d128(cur_sq, cur_sk, HD)) {
                        ctx.ensure_fa_qkv(static_cast<size_t>(cur_sq) * D);
                        ctx.encode_head_rms_rope_bf16(enc, b_q, L_txt, D, 0u, 0u, 0u, NH, HD, b.naq, 1e-6f, b_cos, b_sin, ctx.b_fa_qbf, true, true);
                        ctx.encode_head_rms_rope_bf16(enc, b_k, L_txt, D, 0u, 0u, 0u, NH, HD, b.nak, 1e-6f, b_cos, b_sin, ctx.b_fa_kbf, true, true);
                        ctx.encode_head_rms_rope_bf16(enc, b_q, cur_img, D, L_txt * D, L_txt, L_txt, NH, HD, b.nq, 1e-6f, b_cos, b_sin, ctx.b_fa_qbf, true, true);
                        ctx.encode_head_rms_rope_bf16(enc, b_k, cur_img, D, L_txt * D, L_txt, L_txt, NH, HD, b.nk, 1e-6f, b_cos, b_sin, ctx.b_fa_kbf, true, true);
                        uint32_t nv = cur_sk * D;
                        [enc setComputePipelineState:ctx.p_nax_f2bf];
                        [enc setBuffer:b_v offset:0 atIndex:0]; [enc setBuffer:ctx.b_fa_vbf offset:0 atIndex:1]; [enc setBytes:&nv length:4 atIndex:2];
                        [enc dispatchThreads:MTLSizeMake((nv + 3u) >> 2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        ctx.encode_nax_fa_d128_prebf16(enc, b_att, 0u, cur_sq, cur_sk, NH, 1.0f / std::sqrt(static_cast<float>(HD)));
                    } else {
                        struct { uint32_t M, nh, hd; float eps; } hrt = { L_txt, NH, HD, 1e-6f }, hri = { cur_img, NH, HD, 1e-6f };
                        [enc setComputePipelineState:ctx.p_hrms];
                        [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b.naq offset:0 atIndex:1]; [enc setBytes:&hrt length:sizeof(hrt) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(NH, L_txt, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        [enc setBuffer:b_k offset:0 atIndex:0]; [enc setBuffer:b.nak offset:0 atIndex:1]; [enc setBytes:&hrt length:sizeof(hrt) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(NH, L_txt, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        [enc setBuffer:b_q offset:txt_byte_off atIndex:0]; [enc setBuffer:b.nq offset:0 atIndex:1]; [enc setBytes:&hri length:sizeof(hri) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(NH, cur_img, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        [enc setBuffer:b_k offset:txt_byte_off atIndex:0]; [enc setBuffer:b.nk offset:0 atIndex:1]; [enc setBytes:&hri length:sizeof(hri) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(NH, cur_img, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                        struct { uint32_t S, nh, hd; } rpp = { cur_sq, NH, HD };
                        [enc setComputePipelineState:ctx.p_rpair];
                        [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b_cos offset:0 atIndex:1]; [enc setBuffer:b_sin offset:0 atIndex:2]; [enc setBytes:&rpp length:sizeof(rpp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(NH, cur_sq, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        [enc setBuffer:b_k offset:0 atIndex:0];
                        [enc dispatchThreadgroups:MTLSizeMake(NH, cur_sq, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                        if (cache_fill || cache_read) {
                            [enc endEncoding];
                            id<MTLBlitCommandEncoder> bkv = [cb blitCommandEncoder];
                            size_t ref_sz = static_cast<size_t>(N_tgt) * D * 4;
                            if (cache_fill) {
                                [bkv copyFromBuffer:b_k sourceOffset:ref_byte_off toBuffer:kv_dbl_k[bi] destinationOffset:0 size:ref_sz];
                                [bkv copyFromBuffer:b_v sourceOffset:ref_byte_off toBuffer:kv_dbl_v[bi] destinationOffset:0 size:ref_sz];
                            } else {
                                [bkv copyFromBuffer:kv_dbl_k[bi] sourceOffset:0 toBuffer:b_k destinationOffset:ref_byte_off size:ref_sz];
                                [bkv copyFromBuffer:kv_dbl_v[bi] sourceOffset:0 toBuffer:b_v destinationOffset:ref_byte_off size:ref_sz];
                            }
                            [bkv endEncoding];
                            enc = [cb computeCommandEncoder];
                        }

                        ctx.encode_sdpa(enc, b_q, 0, b_k, 0, b_v, 0, nil, b_att, cur_sq, cur_sk, cur_sk, NH, NH, HD, 1.0f / std::sqrt(static_cast<float>(HD)), 0u, 0u);
                    }

                    ctx.encode_linear(enc, b.to_add_out, b_att, 0, b_proj, 0, L_txt);
                    struct { uint32_t M, H, hg, go, ut, gs; float al; }
                        rgt1 = { L_txt, D, 1u, 2u * D, 0u, 0u, 1.0f }, rgi1 = { cur_img, D, 1u, 2u * D, 0u, 0u, 1.0f },
                        rgi2 = { cur_img, D, 1u, 5u * D, 0u, 0u, 1.0f }, rgt2 = { L_txt, D, 1u, 5u * D, 0u, 0u, 1.0f };
                    [enc setComputePipelineState:ctx.p_res_g];
                    [enc setBuffer:b_txt offset:0 atIndex:0]; [enc setBuffer:b_proj offset:0 atIndex:1]; [enc setBuffer:b_mt offset:0 atIndex:2]; [enc setBytes:&rgt1 length:sizeof(rgt1) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(L_txt * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    ctx.encode_linear(enc, b.to_out, b_att, txt_byte_off, b_proj, 0, cur_img);
                    [enc setComputePipelineState:ctx.p_res_g];
                    [enc setBuffer:b_img offset:0 atIndex:0]; [enc setBuffer:b_proj offset:0 atIndex:1]; [enc setBuffer:b_mi offset:0 atIndex:2]; [enc setBytes:&rgi1 length:sizeof(rgi1) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(cur_img * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    MtlDiffCtx::PreQuantProj img_ff = { &b.ff_in, b_ff2, 0u };
                    ctx.encode_adaln_linears(enc, b_img, 0u, nil, nil, b_mi, b_n_img,
                                             cur_img, D, 1e-6f, false, false, false, true, true, 4u * D, 3u * D, 0u, &img_ff, 1u);
                    if (!ctx.try_encode_swiglu_concat_linear(enc, b.ff_out, nil, b_ff2, b_proj, 0u, cur_img, 0u, MLP, 0u, 2u * MLP)) {
                        struct { uint32_t M, I; } swi = { cur_img, MLP };
                        [enc setComputePipelineState:ctx.p_swiglu];
                        [enc setBuffer:b_ff2 offset:0 atIndex:0]; [enc setBuffer:b_ff1 offset:0 atIndex:1]; [enc setBytes:&swi length:sizeof(swi) atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(cur_img * MLP, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        ctx.encode_linear(enc, b.ff_out, b_ff1, 0, b_proj, 0, cur_img);
                    }
                    [enc setComputePipelineState:ctx.p_res_g];
                    [enc setBuffer:b_img offset:0 atIndex:0]; [enc setBuffer:b_proj offset:0 atIndex:1]; [enc setBuffer:b_mi offset:0 atIndex:2]; [enc setBytes:&rgi2 length:sizeof(rgi2) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(cur_img * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    MtlDiffCtx::PreQuantProj txt_ff = { &b.ffc_in, b_ff2, 0u };
                    ctx.encode_adaln_linears(enc, b_txt, 0u, nil, nil, b_mt, b_n_txt,
                                             L_txt, D, 1e-6f, false, false, false, true, true, 4u * D, 3u * D, 0u, &txt_ff, 1u);
                    if (!ctx.try_encode_swiglu_concat_linear(enc, b.ffc_out, nil, b_ff2, b_proj, 0u, L_txt, 0u, MLP, 0u, 2u * MLP)) {
                        struct { uint32_t M, I; } swt = { L_txt, MLP };
                        [enc setComputePipelineState:ctx.p_swiglu];
                        [enc setBuffer:b_ff2 offset:0 atIndex:0]; [enc setBuffer:b_ff1 offset:0 atIndex:1]; [enc setBytes:&swt length:sizeof(swt) atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(L_txt * MLP, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        ctx.encode_linear(enc, b.ffc_out, b_ff1, 0, b_proj, 0, L_txt);
                    }
                    [enc setComputePipelineState:ctx.p_res_g];
                    [enc setBuffer:b_txt offset:0 atIndex:0]; [enc setBuffer:b_proj offset:0 atIndex:1]; [enc setBuffer:b_mt offset:0 atIndex:2]; [enc setBytes:&rgt2 length:sizeof(rgt2) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(L_txt * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                [enc endEncoding];
                id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                [bl copyFromBuffer:b_txt sourceOffset:0 toBuffer:b_all destinationOffset:0 size:txt_byte_off];
                [bl copyFromBuffer:b_img sourceOffset:0 toBuffer:b_all destinationOffset:txt_byte_off size:static_cast<size_t>(cur_img) * D * 4];
                [bl endEncoding];
                enc = [cb computeCommandEncoder];

                const uint32_t SNG_STRIDE = 3u * D + 2u * MLP;
                for (uint32_t bi = 0; bi < N_SNG; ++bi) {
                    const auto& b = sng[bi];
                    MtlDiffCtx::PreQuantProj sng_p = { &b.qkv_mlp, b_sng_p, 0u };
                    ctx.encode_adaln_linears(enc, b_all, 0u, nil, nil, b_ms, b_n_img,
                                             cur_sq, D, 1e-6f, false, false, false, true, true, D, 0u, 0u, &sng_p, 1u);
                    if (!cache_fill && !cache_read && cur_sq == cur_sk && ctx.can_use_flux2_fused_fa_d128(cur_sq, cur_sk, HD)) {
                        ctx.ensure_fa_qkv(static_cast<size_t>(cur_sq) * D);
                        ctx.encode_head_rms_rope_bf16(enc, b_sng_p, cur_sq, SNG_STRIDE, 0u, 0u, 0u, NH, HD, b.nq, 1e-6f, b_cos, b_sin, ctx.b_fa_qbf, true, true);
                        ctx.encode_head_rms_rope_bf16(enc, b_sng_p, cur_sq, SNG_STRIDE, D, 0u, 0u, NH, HD, b.nk, 1e-6f, b_cos, b_sin, ctx.b_fa_kbf, true, true);
                        ctx.encode_head_rms_rope_bf16(enc, b_sng_p, cur_sq, SNG_STRIDE, 2u * D, 0u, 0u, NH, HD, nil, 1e-6f, nil, nil, ctx.b_fa_vbf, false, false);
                        ctx.encode_nax_fa_d128_prebf16(enc, b_att, 0u, cur_sq, cur_sk, NH, 1.0f / std::sqrt(static_cast<float>(HD)));
                    } else {
                        struct { uint32_t M, ss, co, dc; }
                            slq = { cur_sq, SNG_STRIDE, 0u, D }, slk = { cur_sq, SNG_STRIDE, D, D },
                            slv = { cur_sq, SNG_STRIDE, 2u * D, D };
                        [enc setComputePipelineState:ctx.p_slice];
                        [enc setBuffer:b_sng_p offset:0 atIndex:0]; [enc setBuffer:b_q offset:0 atIndex:1]; [enc setBytes:&slq length:sizeof(slq) atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(cur_sq * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc setBuffer:b_k offset:0 atIndex:1]; [enc setBytes:&slk length:sizeof(slk) atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(cur_sq * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc setBuffer:b_v offset:0 atIndex:1]; [enc setBytes:&slv length:sizeof(slv) atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(cur_sq * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        struct { uint32_t M, nh, hd; float eps; } hrs = { cur_sq, NH, HD, 1e-6f };
                        [enc setComputePipelineState:ctx.p_hrms];
                        [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b.nq offset:0 atIndex:1]; [enc setBytes:&hrs length:sizeof(hrs) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(NH, cur_sq, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        [enc setBuffer:b_k offset:0 atIndex:0]; [enc setBuffer:b.nk offset:0 atIndex:1]; [enc setBytes:&hrs length:sizeof(hrs) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(NH, cur_sq, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                        struct { uint32_t S, nh, hd; } rpp = { cur_sq, NH, HD };
                        [enc setComputePipelineState:ctx.p_rpair];
                        [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b_cos offset:0 atIndex:1]; [enc setBuffer:b_sin offset:0 atIndex:2]; [enc setBytes:&rpp length:sizeof(rpp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(NH, cur_sq, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        [enc setBuffer:b_k offset:0 atIndex:0];
                        [enc dispatchThreadgroups:MTLSizeMake(NH, cur_sq, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                        if (cache_fill || cache_read) {
                            [enc endEncoding];
                            id<MTLBlitCommandEncoder> bkv = [cb blitCommandEncoder];
                            size_t ref_sz = static_cast<size_t>(N_tgt) * D * 4;
                            if (cache_fill) {
                                [bkv copyFromBuffer:b_k sourceOffset:ref_byte_off toBuffer:kv_sng_k[bi] destinationOffset:0 size:ref_sz];
                                [bkv copyFromBuffer:b_v sourceOffset:ref_byte_off toBuffer:kv_sng_v[bi] destinationOffset:0 size:ref_sz];
                            } else {
                                [bkv copyFromBuffer:kv_sng_k[bi] sourceOffset:0 toBuffer:b_k destinationOffset:ref_byte_off size:ref_sz];
                                [bkv copyFromBuffer:kv_sng_v[bi] sourceOffset:0 toBuffer:b_v destinationOffset:ref_byte_off size:ref_sz];
                            }
                            [bkv endEncoding];
                            enc = [cb computeCommandEncoder];
                        }

                        ctx.encode_sdpa(enc, b_q, 0, b_k, 0, b_v, 0, nil, b_att, cur_sq, cur_sk, cur_sk, NH, NH, HD, 1.0f / std::sqrt(static_cast<float>(HD)), 0u, 0u);
                    }

                    if (!ctx.try_encode_swiglu_concat_linear(enc, b.to_out, b_att, b_sng_p, b_proj, 0u, cur_sq, D, MLP, 3u * D, SNG_STRIDE)) {
                        struct { uint32_t M, ss, co, dc; } slm = { cur_sq, SNG_STRIDE, 3u * D, 2u * MLP };
                        [enc setComputePipelineState:ctx.p_slice];
                        [enc setBuffer:b_sng_p offset:0 atIndex:0]; [enc setBuffer:b_ff2 offset:0 atIndex:1]; [enc setBytes:&slm length:sizeof(slm) atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(cur_sq * 2u * MLP, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        struct { uint32_t M, I; } sws = { cur_sq, MLP };
                        [enc setComputePipelineState:ctx.p_swiglu];
                        [enc setBuffer:b_ff2 offset:0 atIndex:0]; [enc setBuffer:b_ff1 offset:0 atIndex:1]; [enc setBytes:&sws length:sizeof(sws) atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(cur_sq * MLP, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        struct { uint32_t M, ca, cb; } cp = { cur_sq, D, MLP };
                        [enc setComputePipelineState:ctx.p_concat];
                        [enc setBuffer:b_att offset:0 atIndex:0]; [enc setBuffer:b_ff1 offset:0 atIndex:1]; [enc setBuffer:b_cat offset:0 atIndex:2]; [enc setBytes:&cp length:sizeof(cp) atIndex:3];
                        [enc dispatchThreads:MTLSizeMake(cur_sq * (D + MLP), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        ctx.encode_linear(enc, b.to_out, b_cat, 0, b_proj, 0, cur_sq);
                    }
                    struct { uint32_t M, H, hg, go, ut, gs; float al; } rgs = { cur_sq, D, 1u, 2u * D, 0u, 0u, 1.0f };
                    [enc setComputePipelineState:ctx.p_res_g];
                    [enc setBuffer:b_all offset:0 atIndex:0]; [enc setBuffer:b_proj offset:0 atIndex:1]; [enc setBuffer:b_ms offset:0 atIndex:2]; [enc setBytes:&rgs length:sizeof(rgs) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(cur_sq * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                if (teacache_thresh > 0.0f) {
                    [enc endEncoding];
                    id<MTLBlitCommandEncoder> blr = [cb blitCommandEncoder];
                    [blr copyFromBuffer:b_all sourceOffset:txt_byte_off toBuffer:b_tea_res destinationOffset:0 size:tgt_byte_sz];
                    [blr endEncoding];
                    enc = [cb computeCommandEncoder];
                    struct { uint32_t M, H, hg, go, ut, gs; float al; } rgs = { N_tgt, D, 0u, 0u, 0u, 0u, -1.0f };
                    [enc setComputePipelineState:ctx.p_res_g];
                    [enc setBuffer:b_tea_res offset:0 atIndex:0]; [enc setBuffer:b_tea_snap offset:0 atIndex:1];
                    [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rgs length:sizeof(rgs) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(N_tgt * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    has_tea_res = true;
                }
            }

            MtlDiffCtx::PreQuantProj out_p = { &proj_out, b_vout, 0u };
            ctx.encode_adaln_linears(enc, b_all, txt_byte_off, nil, nil, b_mo, b_n_img,
                                     N_tgt, D, 1e-6f, false, false, false, true, true, 0u, D, 0u, &out_p, 1u);

            [enc endEncoding]; [cb commit];
            if (!ctx.wait_cb(cb, "flux2_step")) return 1;
            const float* v_pred = static_cast<const float*>([b_vout contents]);
            float dt = sig_nxt - sig;
            for (size_t i = 0; i < lat.size(); ++i) lat[i] += dt * v_pred[i];
        }
        tea_skips = tea.skipped;
        dit_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    }

    std::vector<float> out_rgb;
    double vae_dec_ms = 0.0;
    if (!run_mtl_flux2_vae_decode(ctx, vae_path, lat, H_img, W_img, out_rgb, vae_dec_ms)) return 1;

    double edit_mae = 0.0;
    if (is_edit) {
        for (size_t i = 0; i < out_rgb.size(); ++i) edit_mae += std::fabs(out_rgb[i] - ref_rgb[i]);
        edit_mae /= static_cast<double>(out_rgb.size());
    }
    bool ok = false;
    print_image_stats_and_save("flux2", mode.c_str(), qlabel, W_img, H_img, steps, dit_bytes,
                               te_ms, dit_load_ms, dit_ms, vae_enc_ms, vae_dec_ms,
                               out_rgb, out_path, psnr_ref, edit_mae, ctx.has_m5_nax, ctx.force_nax_fp16, ok,
                               tea_skips, teacache_thresh, ctx.out_format);
    return ok ? 0 : 2;
}

/* ============================================================================
 * E. Pipeline 2: Z-Image / Z-Image-Turbo (S3-DiT + Flux1VAE + Qwen3-4B 36L)
 * ============================================================================ */
struct MtlZImageBlock {
    MtlLinear to_q, to_k, to_v, to_out, w1, w2, w3, adaln;
    id<MTLBuffer> nq = nil, nk = nil, an1 = nil, an2 = nil, fn1 = nil, fn2 = nil;
    bool has_mod = false;
};

static bool load_zimage_block(id<MTLDevice> dev, const SafetensorStore& st, const std::string& bp,
                              uint32_t D, uint32_t FFN, uint32_t T_DIM, bool with_mod,
                              MtlZImageBlock& blk, size_t& tb, const std::string& rq)
{
    blk.has_mod = with_mod;
    load_mtl_linear(dev, st, bp + ".attention.to_q", D, D, blk.to_q, tb, rq, false);
    load_mtl_linear(dev, st, bp + ".attention.to_k", D, D, blk.to_k, tb, rq, false);
    load_mtl_linear(dev, st, bp + ".attention.to_v", D, D, blk.to_v, tb, rq, false);
    load_mtl_linear_alias(dev, st, bp + ".attention.to_out.0", bp + ".attention.to_out", D, D, blk.to_out, tb, rq, false);
    blk.nq  = load_vec_f32_mtl(dev, st, bp + ".attention.norm_q.weight", tb);
    blk.nk  = load_vec_f32_mtl(dev, st, bp + ".attention.norm_k.weight", tb);
    blk.an1 = load_vec_f32_mtl(dev, st, bp + ".attention_norm1.weight", tb);
    blk.an2 = load_vec_f32_mtl(dev, st, bp + ".attention_norm2.weight", tb);
    blk.fn1 = load_vec_f32_mtl(dev, st, bp + ".ffn_norm1.weight", tb);
    blk.fn2 = load_vec_f32_mtl(dev, st, bp + ".ffn_norm2.weight", tb);
    load_mtl_linear(dev, st, bp + ".feed_forward.w1", FFN, D, blk.w1, tb, rq, false);
    load_mtl_linear(dev, st, bp + ".feed_forward.w2", D, FFN, blk.w2, tb, rq, false);
    load_mtl_linear(dev, st, bp + ".feed_forward.w3", FFN, D, blk.w3, tb, rq, false);
    if (with_mod) load_mtl_linear_alias(dev, st, bp + ".adaLN_modulation.0", bp + ".adaLN_modulation", 4u * D, T_DIM, blk.adaln, tb, rq, true);
    return true;
}

static void encode_zimage_block(
    MtlDiffCtx& ctx, id<MTLComputeCommandEncoder> enc, const MtlZImageBlock& b,
    id<MTLBuffer> b_x, id<MTLBuffer> b_n, id<MTLBuffer> b_q, id<MTLBuffer> b_k, id<MTLBuffer> b_v,
    id<MTLBuffer> b_att, id<MTLBuffer> b_o, id<MTLBuffer> b_w1, id<MTLBuffer> b_w3,
    id<MTLBuffer> b_mod, id<MTLBuffer> b_temb, id<MTLBuffer> b_cos, id<MTLBuffer> b_sin,
    uint32_t S, uint32_t D, uint32_t NH, uint32_t HD, uint32_t FFN)
{
    if (b.has_mod) ctx.encode_linear(enc, b.adaln, b_temb, 0, b_mod, 0, 1u);
    /* 1. Fused RMSNorm + AdaLN + INT8/WHT-256 quant -> QKV (3x -> 1x quant!) */
    MtlDiffCtx::PreQuantProj qkv_p[3] = { { &b.to_q, b_q, 0u }, { &b.to_k, b_k, 0u }, { &b.to_v, b_v, 0u } };
    ctx.encode_adaln_linears(enc, b_x, 0u, b.an1, nil, b.has_mod ? b_mod : nil, b_n,
                             S, D, 1e-5f, true, true, false, b.has_mod, false,
                             0u, 0u, 0u, qkv_p, 3u);

    if (b.nq && b.nk) {
        struct { uint32_t M, nh, hd; float eps; } hr = { S, NH, HD, 1e-5f };
        [enc setComputePipelineState:ctx.p_hrms];
        [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b.nq offset:0 atIndex:1]; [enc setBytes:&hr length:sizeof(hr) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(NH, S, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc setBuffer:b_k offset:0 atIndex:0]; [enc setBuffer:b.nk offset:0 atIndex:1]; [enc setBytes:&hr length:sizeof(hr) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(NH, S, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    struct { uint32_t S, nh, hd; } rpp = { S, NH, HD };
    [enc setComputePipelineState:ctx.p_rpair];
    [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b_cos offset:0 atIndex:1]; [enc setBuffer:b_sin offset:0 atIndex:2]; [enc setBytes:&rpp length:sizeof(rpp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(NH, S, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [enc setBuffer:b_k offset:0 atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(NH, S, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

    ctx.encode_sdpa(enc, b_q, 0, b_k, 0, b_v, 0, nil, b_att, S, S, S, NH, NH, HD, 1.0f / std::sqrt(static_cast<float>(HD)), 0u, 0u);
    ctx.encode_linear(enc, b.to_out, b_att, 0, b_o, 0, S);

    /* Post-attn RMSNorm + tanh(gate_msa) residual */
    struct { uint32_t M, H; float eps; uint32_t hw; } rp = { S, D, 1e-5f, 1u };
    [enc setComputePipelineState:ctx.p_rms];
    [enc setBuffer:b_o offset:0 atIndex:0]; [enc setBuffer:b.an2 offset:0 atIndex:1]; [enc setBuffer:b_n offset:0 atIndex:2]; [enc setBytes:&rp length:sizeof(rp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(S, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    struct { uint32_t M, H, hg, go, ut, gs; float al; }
        rg1 = { S, D, b.has_mod ? 1u : 0u, D, 1u, 0u, 1.0f },
        rg2 = { S, D, b.has_mod ? 1u : 0u, 3u * D, 1u, 0u, 1.0f };
    [enc setComputePipelineState:ctx.p_res_g];
    [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_n offset:0 atIndex:1]; [enc setBuffer:(b.has_mod ? b_mod : ctx.dummy) offset:0 atIndex:2]; [enc setBytes:&rg1 length:sizeof(rg1) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(S * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    /* 2. Fused RMSNorm + AdaLN + INT8/WHT-256 quant -> w1/w3 (2x -> 1x quant!) -> SwiGLU -> w2 */
    MtlDiffCtx::PreQuantProj ff_p[2] = { { &b.w1, b_w1, 0u }, { &b.w3, b_w3, 0u } };
    ctx.encode_adaln_linears(enc, b_x, 0u, b.fn1, nil, b.has_mod ? b_mod : nil, b_n,
                             S, D, 1e-5f, true, true, false, b.has_mod, false,
                             2u * D, 0u, 0u, ff_p, 2u);
    struct { uint32_t n, k; } ap = { S * FFN, 0u };
    [enc setComputePipelineState:ctx.p_act_pair];
    [enc setBuffer:b_w1 offset:0 atIndex:0]; [enc setBuffer:b_w3 offset:0 atIndex:1]; [enc setBuffer:b_w1 offset:0 atIndex:2]; [enc setBytes:&ap length:sizeof(ap) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(S * FFN, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    ctx.encode_linear(enc, b.w2, b_w1, 0, b_o, 0, S);

    [enc setComputePipelineState:ctx.p_rms];
    [enc setBuffer:b_o offset:0 atIndex:0]; [enc setBuffer:b.fn2 offset:0 atIndex:1]; [enc setBuffer:b_n offset:0 atIndex:2]; [enc setBytes:&rp length:sizeof(rp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(S, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:ctx.p_res_g];
    [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_n offset:0 atIndex:1]; [enc setBuffer:(b.has_mod ? b_mod : ctx.dummy) offset:0 atIndex:2]; [enc setBytes:&rg2 length:sizeof(rg2) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(S * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static int run_zimage_pipeline_mtl(
    MtlDiffCtx& ctx, const std::string& dit_path, const std::string& te_path, const std::string& vae_path,
    const std::vector<int32_t>& tok_ids, uint32_t L_cap_in, uint32_t H_img, uint32_t W_img,
    uint32_t steps, float shift, float teacache_thresh, uint64_t seed, const std::string& requant,
    const std::string& out_path, const std::string& psnr_ref)
{
    const uint32_t D = 3840u, NH = 30u, HD = 128u, FFN = 10240u, T_DIM = 256u, CAP_DIM = 2560u;
    const uint32_t H_lat = H_img / 8u, W_lat = W_img / 8u, Hp = H_lat / 2u, Wp = W_lat / 2u;
    const uint32_t N_img_ori = Hp * Wp;
    const uint32_t N_img_pad = ((N_img_ori + 31u) / 32u) * 32u;
    const uint32_t L_cap_ori = std::max(1u, L_cap_in);
    const uint32_t L_cap_pad = ((L_cap_ori + 31u) / 32u) * 32u;
    const uint32_t S_tot = N_img_pad + L_cap_pad;

    /* Qwen3-4B 36-layer TE tapping hidden_states[-2] (output of 0-indexed layer 34!) */
    MtlCausalTeCfg te_cfg;
    te_cfg.H = CAP_DIM; te_cfg.I = 9728u; te_cfg.QH = 32u; te_cfg.KVH = 8u; te_cfg.HD = 128u; te_cfg.L = 36u;
    te_cfg.tap_layers = { 34u };
    id<MTLBuffer> b_cap_ori = ctx.alloc_f32(static_cast<size_t>(L_cap_ori) * CAP_DIM);
    uint32_t te_dim = CAP_DIM;
    double te_ms = 0.0;
    if (!run_causal_decoder_te_mtl(ctx, te_path, te_cfg, tok_ids, L_cap_ori, b_cap_ori, te_dim, te_ms)) return 1;

    DetRng rng(seed);
    std::vector<float> lat_c16(16ULL * H_lat * W_lat);
    rng.fill_randn(lat_c16.data(), lat_c16.size());

    double dit_load_ms = 0.0, dit_ms = 0.0;
    size_t dit_bytes = 0;
    const char* qlabel = "MFLUX-Q8";
    uint32_t tea_skips = 0u;

    @autoreleasepool {
        auto tl0 = std::chrono::steady_clock::now();
        SafetensorStore st;
        if (!st.index_path(dit_path)) return 1;
        MtlLinear x_emb, cap_emb1, t_lin1, t_lin2, fin_adaln, fin_lin;
        id<MTLBuffer> cap_norm0 = load_vec_f32_mtl(ctx.dev, st, "cap_embedder.0.weight", dit_bytes);
        id<MTLBuffer> x_pad_tok = load_vec_f32_mtl(ctx.dev, st, "x_pad_token", dit_bytes);
        id<MTLBuffer> c_pad_tok = load_vec_f32_mtl(ctx.dev, st, "cap_pad_token", dit_bytes);
        load_mtl_linear(ctx.dev, st, "all_x_embedder.2-1", D, 64u, x_emb, dit_bytes, requant);
        load_mtl_linear(ctx.dev, st, "cap_embedder.1", D, CAP_DIM, cap_emb1, dit_bytes, requant);
        load_mtl_linear(ctx.dev, st, "t_embedder.linear1", 1024u, 256u, t_lin1, dit_bytes, "none");
        load_mtl_linear(ctx.dev, st, "t_embedder.linear2", T_DIM, 1024u, t_lin2, dit_bytes, "none");
        load_mtl_linear(ctx.dev, st, "all_final_layer.2-1.adaLN_modulation.0", D, T_DIM, fin_adaln, dit_bytes, "none");
        load_mtl_linear(ctx.dev, st, "all_final_layer.2-1.linear", 64u, D, fin_lin, dit_bytes, "none");

        uint32_t n_ref = std::max(1u, count_indexed_blocks(st, "noise_refiner.", ".attention.to_q", 8u));
        uint32_t n_lay = std::max(1u, count_indexed_blocks(st, "layers.", ".attention.to_q", 64u));
        std::vector<MtlZImageBlock> noise_ref(n_ref), ctx_ref(n_ref), layers(n_lay);
        for (uint32_t i = 0; i < n_ref; ++i) {
            load_zimage_block(ctx.dev, st, "noise_refiner." + std::to_string(i), D, FFN, T_DIM, true, noise_ref[i], dit_bytes, requant);
            load_zimage_block(ctx.dev, st, "context_refiner." + std::to_string(i), D, FFN, T_DIM, false, ctx_ref[i], dit_bytes, requant);
        }
        for (uint32_t i = 0; i < n_lay; ++i) {
            load_zimage_block(ctx.dev, st, "layers." + std::to_string(i), D, FFN, T_DIM, true, layers[i], dit_bytes, requant);
        }
        dit_load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
        qlabel = weight_kind_str(layers[0].w1.kind, layers[0].w1.bits);

        /* Build 3D RoPE tables [32, 48, 48], theta=256.0 */
        std::vector<std::vector<float>> cap_coords(L_cap_pad, std::vector<float>(3, 0.0f));
        for (uint32_t i = 0; i < L_cap_pad; ++i) cap_coords[i] = { static_cast<float>(i + 1u), 0.0f, 0.0f };
        std::vector<std::vector<float>> img_coords(N_img_pad, std::vector<float>(3, 0.0f));
        for (uint32_t y = 0; y < Hp; ++y)
            for (uint32_t x = 0; x < Wp; ++x)
                img_coords[y * Wp + x] = { static_cast<float>(L_cap_pad + 1u), static_cast<float>(y), static_cast<float>(x) };
        std::vector<std::vector<float>> uni_coords;
        uni_coords.reserve(S_tot);
        uni_coords.insert(uni_coords.end(), img_coords.begin(), img_coords.end());
        uni_coords.insert(uni_coords.end(), cap_coords.begin(), cap_coords.end());

        std::vector<float> c_cos, c_sin, i_cos, i_sin, u_cos, u_sin;
        host_build_nd_rope(cap_coords, { 32u, 48u, 48u }, 256.0, c_cos, c_sin);
        host_build_nd_rope(img_coords, { 32u, 48u, 48u }, 256.0, i_cos, i_sin);
        host_build_nd_rope(uni_coords, { 32u, 48u, 48u }, 256.0, u_cos, u_sin);
        id<MTLBuffer> b_ccos = [ctx.dev newBufferWithBytes:c_cos.data() length:c_cos.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_csin = [ctx.dev newBufferWithBytes:c_sin.data() length:c_sin.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_icos = [ctx.dev newBufferWithBytes:i_cos.data() length:i_cos.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_isin = [ctx.dev newBufferWithBytes:i_sin.data() length:i_sin.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ucos = [ctx.dev newBufferWithBytes:u_cos.data() length:u_cos.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_usin = [ctx.dev newBufferWithBytes:u_sin.data() length:u_sin.size() * 4 options:MTLResourceStorageModeShared];

        id<MTLBuffer> b_cap_pad_in = ctx.alloc_f32(static_cast<size_t>(L_cap_pad) * CAP_DIM);
        {
            const float* src = static_cast<const float*>([b_cap_ori contents]);
            float* dst = static_cast<float*>([b_cap_pad_in contents]);
            std::memcpy(dst, src, static_cast<size_t>(L_cap_ori) * CAP_DIM * 4);
            for (uint32_t i = L_cap_ori; i < L_cap_pad; ++i)
                std::memcpy(dst + static_cast<size_t>(i) * CAP_DIM, src + static_cast<size_t>(L_cap_ori - 1u) * CAP_DIM, CAP_DIM * 4);
        }

        id<MTLBuffer> b_cap_n = ctx.alloc_f32(static_cast<size_t>(L_cap_pad) * CAP_DIM);
        id<MTLBuffer> b_cap = ctx.alloc_f32(static_cast<size_t>(L_cap_pad) * D);
        id<MTLBuffer> b_img_p = ctx.alloc_f32(static_cast<size_t>(N_img_pad) * 64u);
        id<MTLBuffer> b_img = ctx.alloc_f32(static_cast<size_t>(N_img_pad) * D);
        id<MTLBuffer> b_uni = ctx.alloc_f32(static_cast<size_t>(S_tot) * D);
        id<MTLBuffer> b_n   = ctx.alloc_f32(static_cast<size_t>(S_tot) * D);
        id<MTLBuffer> b_q   = ctx.alloc_f32(static_cast<size_t>(S_tot) * D);
        id<MTLBuffer> b_k   = ctx.alloc_f32(static_cast<size_t>(S_tot) * D);
        id<MTLBuffer> b_v   = ctx.alloc_f32(static_cast<size_t>(S_tot) * D);
        id<MTLBuffer> b_att = ctx.alloc_f32(static_cast<size_t>(S_tot) * D);
        id<MTLBuffer> b_o   = ctx.alloc_f32(static_cast<size_t>(S_tot) * D);
        id<MTLBuffer> b_w1  = ctx.alloc_f32(static_cast<size_t>(S_tot) * FFN);
        id<MTLBuffer> b_w3  = ctx.alloc_f32(static_cast<size_t>(S_tot) * FFN);
        id<MTLBuffer> b_mod = ctx.alloc_f32(4u * D);
        id<MTLBuffer> b_fmod = ctx.alloc_f32(2u * D);
        std::memset([b_fmod contents], 0, static_cast<size_t>(2u * D) * 4u);
        id<MTLBuffer> b_t256 = ctx.alloc_f32(256u), b_t1024 = ctx.alloc_f32(1024u), b_temb = ctx.alloc_f32(T_DIM), b_tsilu = ctx.alloc_f32(T_DIM);
        id<MTLBuffer> b_fout = ctx.alloc_f32(static_cast<size_t>(N_img_pad) * 64u);
        id<MTLBuffer> b_tea_snap = (teacache_thresh > 0.0f) ? ctx.alloc_f32(static_cast<size_t>(N_img_ori) * D) : nil;
        id<MTLBuffer> b_tea_res  = (teacache_thresh > 0.0f) ? ctx.alloc_f32(static_cast<size_t>(N_img_ori) * D) : nil;
        id<MTLBuffer> b_tea_mod0 = (teacache_thresh > 0.0f) ? ctx.alloc_f32(static_cast<size_t>(N_img_ori) * D) : nil;
        DiffTeaCache tea;
        tea.reset(teacache_thresh, steps);
        bool has_tea_res = false;

        /* Pre-compute context_refiner ONCE (independent of timestep t!) */
        {
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            struct { uint32_t M, H; float eps; uint32_t hw; } rp = { L_cap_pad, CAP_DIM, 1e-5f, 1u };
            [enc setComputePipelineState:ctx.p_rms];
            [enc setBuffer:b_cap_pad_in offset:0 atIndex:0]; [enc setBuffer:cap_norm0 offset:0 atIndex:1]; [enc setBuffer:b_cap_n offset:0 atIndex:2]; [enc setBytes:&rp length:sizeof(rp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(L_cap_pad, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ctx.encode_linear(enc, cap_emb1, b_cap_n, 0, b_cap, 0, L_cap_pad);
            [enc endEncoding]; [cb commit];
            if (!ctx.wait_cb(cb, "zimage_ctx_proj")) return 1;
            if (c_pad_tok && L_cap_pad > L_cap_ori) {
                const float* pt = static_cast<const float*>([c_pad_tok contents]);
                float* cd = static_cast<float*>([b_cap contents]);
                for (uint32_t i = L_cap_ori; i < L_cap_pad; ++i) std::memcpy(cd + static_cast<size_t>(i) * D, pt, D * 4);
            }
            id<MTLCommandBuffer> cb2 = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
            for (uint32_t i = 0; i < n_ref; ++i)
                encode_zimage_block(ctx, enc2, ctx_ref[i], b_cap, b_n, b_q, b_k, b_v, b_att, b_o, b_w1, b_w3, b_mod, b_temb, b_ccos, b_csin, L_cap_pad, D, NH, HD, FFN);
            [enc2 endEncoding]; [cb2 commit];
            if (!ctx.wait_cb(cb2, "zimage_ctx_ref")) return 1;
        }

        /* Linear shifted schedule (shift=3.0 default for Z-Image-Turbo) */
        if (shift <= 0.0f) shift = 3.0f;
        std::vector<float> sigmas(steps + 1);
        for (uint32_t i = 0; i < steps; ++i) {
            float raw = 1.0f - static_cast<float>(i) / static_cast<float>(steps);
            sigmas[i] = (shift * raw) / (1.0f + (shift - 1.0f) * raw);
        }
        sigmas[steps] = 0.0f;

        auto td0 = std::chrono::steady_clock::now();
        for (uint32_t st_i = 0; st_i < steps; ++st_i) {
            float sig = sigmas[st_i], sig_nxt = sigmas[st_i + 1u];
            /* Z-Image timestep contract: t = (1 - sigma) * 1000! */
            host_timestep_sinusoidal((1.0f - sig) * 1000.0f, 256u, static_cast<float*>([b_t256 contents]));

            /* Patchify (C=16, H, W) -> (Hp*Wp, 2*2*16) with layout (dy*2+dx)*16 + c */
            float* hp64 = static_cast<float*>([b_img_p contents]);
            for (uint32_t py = 0; py < Hp; ++py)
                for (uint32_t px = 0; px < Wp; ++px) {
                    float* dst = hp64 + static_cast<size_t>(py * Wp + px) * 64u;
                    for (uint32_t dy = 0; dy < 2u; ++dy)
                        for (uint32_t dx = 0; dx < 2u; ++dx)
                            for (uint32_t c = 0; c < 16u; ++c)
                                dst[(dy * 2u + dx) * 16u + c] = lat_c16[(static_cast<size_t>(c) * H_lat + (py * 2u + dy)) * W_lat + (px * 2u + dx)];
                }
            for (uint32_t i = N_img_ori; i < N_img_pad; ++i)
                std::memcpy(hp64 + static_cast<size_t>(i) * 64u, hp64 + static_cast<size_t>(N_img_ori - 1u) * 64u, 64u * 4);

            /* Embed x + apply x_pad_token + compute t_emb */
            {
                id<MTLCommandBuffer> cb0 = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc0 = [cb0 computeCommandEncoder];
                ctx.encode_linear(enc0, t_lin1, b_t256, 0, b_t1024, 0, 1u);
                struct { uint32_t n, k; } ua1 = { 1024u, 0u };
                [enc0 setComputePipelineState:ctx.p_uact]; [enc0 setBuffer:b_t1024 offset:0 atIndex:0]; [enc0 setBytes:&ua1 length:sizeof(ua1) atIndex:1];
                [enc0 dispatchThreads:MTLSizeMake(1024u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                ctx.encode_linear(enc0, t_lin2, b_t1024, 0, b_temb, 0, 1u);
                ctx.encode_linear(enc0, x_emb, b_img_p, 0, b_img, 0, N_img_pad);
                [enc0 endEncoding]; [cb0 commit];
                if (!ctx.wait_cb(cb0, "zimage_step_emb")) return 1;
                if (x_pad_tok && N_img_pad > N_img_ori) {
                    const float* pt = static_cast<const float*>([x_pad_tok contents]);
                    float* xd = static_cast<float*>([b_img contents]);
                    for (uint32_t i = N_img_ori; i < N_img_pad; ++i) std::memcpy(xd + static_cast<size_t>(i) * D, pt, D * 4);
                }
            }

            bool reuse_tea = false;
            if (teacache_thresh > 0.0f) {
                id<MTLCommandBuffer> cbt = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enct = [cbt computeCommandEncoder];
                if (noise_ref[0].has_mod) ctx.encode_linear(enct, noise_ref[0].adaln, b_temb, 0, b_mod, 0, 1u);
                struct { uint32_t M, H; float eps; uint32_t hw, hs, hsh, so, sho, ms; } rmm0 = {
                    N_img_ori, D, 1e-5f, 1u, noise_ref[0].has_mod ? 1u : 0u, 0u, 0u, 0u, 0u
                };
                [enct setComputePipelineState:ctx.p_rms_mod];
                [enct setBuffer:b_img offset:0 atIndex:0]; [enct setBuffer:noise_ref[0].an1 offset:0 atIndex:1];
                [enct setBuffer:(noise_ref[0].has_mod ? b_mod : ctx.dummy) offset:0 atIndex:2]; [enct setBuffer:b_tea_mod0 offset:0 atIndex:3];
                [enct setBytes:&rmm0 length:sizeof(rmm0) atIndex:4];
                [enct dispatchThreadgroups:MTLSizeMake(N_img_ori, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enct endEncoding]; [cbt commit];
                if (!ctx.wait_cb(cbt, "zimage_teacache")) return 1;
                reuse_tea = tea.should_skip(st_i, static_cast<const float*>([b_tea_mod0 contents]), static_cast<size_t>(N_img_ori) * D);
            }

            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            const size_t img_ori_bytes = static_cast<size_t>(N_img_ori) * D * 4u;
            id<MTLComputeCommandEncoder> enc = nil;
            if (reuse_tea && has_tea_res) {
                id<MTLBlitCommandEncoder> blt = [cb blitCommandEncoder];
                [blt copyFromBuffer:b_img sourceOffset:0 toBuffer:b_uni destinationOffset:0 size:img_ori_bytes];
                [blt copyFromBuffer:b_temb sourceOffset:0 toBuffer:b_tsilu destinationOffset:0 size:T_DIM * 4];
                [blt endEncoding];
                enc = [cb computeCommandEncoder];
                struct { uint32_t M, H, hg, go, ut, gs; float al; } rgt = { N_img_ori, D, 0u, 0u, 0u, 0u, 1.0f };
                [enc setComputePipelineState:ctx.p_res_g];
                [enc setBuffer:b_uni offset:0 atIndex:0]; [enc setBuffer:b_tea_res offset:0 atIndex:1];
                [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rgt length:sizeof(rgt) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(N_img_ori * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                if (teacache_thresh > 0.0f) {
                    id<MTLBlitCommandEncoder> bls = [cb blitCommandEncoder];
                    [bls copyFromBuffer:b_img sourceOffset:0 toBuffer:b_tea_snap destinationOffset:0 size:img_ori_bytes];
                    [bls endEncoding];
                }
                enc = [cb computeCommandEncoder];
                for (uint32_t i = 0; i < n_ref; ++i)
                    encode_zimage_block(ctx, enc, noise_ref[i], b_img, b_n, b_q, b_k, b_v, b_att, b_o, b_w1, b_w3, b_mod, b_temb, b_icos, b_isin, N_img_pad, D, NH, HD, FFN);

                [enc endEncoding];
                id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                [bl copyFromBuffer:b_img sourceOffset:0 toBuffer:b_uni destinationOffset:0 size:static_cast<size_t>(N_img_pad) * D * 4];
                [bl copyFromBuffer:b_cap sourceOffset:0 toBuffer:b_uni destinationOffset:static_cast<size_t>(N_img_pad) * D * 4 size:static_cast<size_t>(L_cap_pad) * D * 4];
                [bl copyFromBuffer:b_temb sourceOffset:0 toBuffer:b_tsilu destinationOffset:0 size:T_DIM * 4];
                [bl endEncoding];
                enc = [cb computeCommandEncoder];

                for (uint32_t i = 0; i < n_lay; ++i)
                    encode_zimage_block(ctx, enc, layers[i], b_uni, b_n, b_q, b_k, b_v, b_att, b_o, b_w1, b_w3, b_mod, b_temb, b_ucos, b_usin, S_tot, D, NH, HD, FFN);

                if (teacache_thresh > 0.0f) {
                    [enc endEncoding];
                    id<MTLBlitCommandEncoder> blr = [cb blitCommandEncoder];
                    [blr copyFromBuffer:b_uni sourceOffset:0 toBuffer:b_tea_res destinationOffset:0 size:img_ori_bytes];
                    [blr endEncoding];
                    enc = [cb computeCommandEncoder];
                    struct { uint32_t M, H, hg, go, ut, gs; float al; } rgs = { N_img_ori, D, 0u, 0u, 0u, 0u, -1.0f };
                    [enc setComputePipelineState:ctx.p_res_g];
                    [enc setBuffer:b_tea_res offset:0 atIndex:0]; [enc setBuffer:b_tea_snap offset:0 atIndex:1];
                    [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rgs length:sizeof(rgs) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(N_img_ori * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    has_tea_res = true;
                }
            }

            /* FinalLayer: norm(no-affine LN 1e-6) * (1 + adaLN_modulation(silu(t_emb))) -> linear */
            struct { uint32_t n, k; } uat = { T_DIM, 0u };
            [enc setComputePipelineState:ctx.p_uact]; [enc setBuffer:b_tsilu offset:0 atIndex:0]; [enc setBytes:&uat length:sizeof(uat) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(T_DIM, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ctx.encode_linear(enc, fin_adaln, b_tsilu, 0, b_fmod, 0, 1u);
            /* b_fmod[D..2D-1] is permanently zero -> norm(x) * (1 + fmod[0..D-1]) + 0 */
            MtlDiffCtx::PreQuantProj fin_p = { &fin_lin, b_fout, 0u };
            ctx.encode_adaln_linears(enc, b_uni, 0u, nil, nil, b_fmod, b_n,
                                     N_img_ori, D, 1e-6f, false, false, false, true, false, 0u, D, 0u, &fin_p, 1u);

            [enc endEncoding];
            [cb commit];
            if (!ctx.wait_cb(cb, "zimage_step")) return 1;

            /* Unpatchify & NEGATE FinalLayer output! */
            const float* fout = static_cast<const float*>([b_fout contents]);
            float dt = sig_nxt - sig;
            for (uint32_t py = 0; py < Hp; ++py)
                for (uint32_t px = 0; px < Wp; ++px) {
                    const float* src = fout + static_cast<size_t>(py * Wp + px) * 64u;
                    for (uint32_t dy = 0; dy < 2u; ++dy)
                        for (uint32_t dx = 0; dx < 2u; ++dx)
                            for (uint32_t c = 0; c < 16u; ++c)
                                lat_c16[(static_cast<size_t>(c) * H_lat + (py * 2u + dy)) * W_lat + (px * 2u + dx)] += dt * (-src[(dy * 2u + dx) * 16u + c]);
                }
        }
        tea_skips = tea.skipped;
        dit_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    }

    std::vector<float> out_rgb;
    double vae_dec_ms = 0.0;
    if (!run_mtl_flux1_vae_decode(ctx, vae_path, lat_c16, H_img, W_img, out_rgb, vae_dec_ms)) return 1;
    bool ok = false;
    print_image_stats_and_save("zimage", "txt2img", qlabel, W_img, H_img, steps, dit_bytes,
                               te_ms, dit_load_ms, dit_ms, 0.0, vae_dec_ms,
                               out_rgb, out_path, psnr_ref, 0.0, ctx.has_m5_nax, ctx.force_nax_fp16, ok,
                               tea_skips, teacache_thresh, ctx.out_format);
    return ok ? 0 : 2;
}

/* ============================================================================
 * F. Pipeline 3: FLUX.1 (schnell / dev / Kontext + T5-XXL + CLIP-L + Flux1VAE)
 * ============================================================================ */
struct MtlFlux1Double {
    MtlLinear n1_lin, nc_lin, to_q, to_k, to_v, to_out, add_q, add_k, add_v, to_add_out;
    MtlLinear ff1, ff2, ffc1, ffc2;
    id<MTLBuffer> nq = nil, nk = nil, naq = nil, nak = nil;
};

struct MtlFlux1Single {
    MtlLinear n_lin, to_q, to_k, to_v, proj_mlp, proj_out;
    id<MTLBuffer> nq = nil, nk = nil;
};

static int run_flux1_pipeline_mtl(
    MtlDiffCtx& ctx, const std::string& mode, const std::string& dit_path,
    const std::string& clip_path, const std::string& t5_path, const std::string& vae_path,
    const std::vector<int32_t>& clip_ids, const std::vector<int32_t>& t5_ids, uint32_t L_txt, uint32_t H_img, uint32_t W_img,
    uint32_t steps, float guidance, float teacache_thresh, uint64_t seed, const std::string& requant,
    const std::string& ref_in, const std::string& out_path, const std::string& psnr_ref)
{
    const uint32_t D = 3072u, NH = 24u, HD = 128u, FFN = 12288u;
    const uint32_t H_lat = H_img / 8u, W_lat = W_img / 8u, Hp = H_lat / 2u, Wp = W_lat / 2u, N_tgt = Hp * Wp;
    const bool is_edit = (mode == "edit");

    double te1_ms = 0.0, te2_ms = 0.0, vae_enc_ms = 0.0;
    id<MTLBuffer> b_clip_pool = ctx.alloc_f32(768u);
    id<MTLBuffer> b_t5_4096 = ctx.alloc_f32(static_cast<size_t>(L_txt) * 4096u);
    if (!run_clip_l_mtl(ctx, clip_path, clip_ids, b_clip_pool, te1_ms)) return 1;
    if (!run_t5_xxl_mtl(ctx, t5_path, t5_ids, L_txt, b_t5_4096, te2_ms)) return 1;

    std::vector<float> ref_lat_n64;
    if (is_edit) {
        std::vector<float> ref_rgb(static_cast<size_t>(H_img * W_img) * 3u, 0.5f), ref_c16;
        if (!ref_in.empty()) {
            FILE* rf = std::fopen(ref_in.c_str(), "rb");
            if (rf) { (void)std::fread(ref_rgb.data(), 4, ref_rgb.size(), rf); std::fclose(rf); }
        }
        if (!run_mtl_flux1_vae_encode(ctx, vae_path, ref_rgb, H_img, W_img, ref_c16, vae_enc_ms)) return 1;
        ref_lat_n64.resize(static_cast<size_t>(N_tgt) * 64u);
        for (uint32_t py = 0; py < Hp; ++py)
            for (uint32_t px = 0; px < Wp; ++px) {
                float* dst = ref_lat_n64.data() + static_cast<size_t>(py * Wp + px) * 64u;
                for (uint32_t c = 0; c < 16u; ++c)
                    for (uint32_t dy = 0; dy < 2u; ++dy)
                        for (uint32_t dx = 0; dx < 2u; ++dx)
                            dst[c * 4u + dy * 2u + dx] = ref_c16[(static_cast<size_t>(c) * H_lat + (py * 2u + dy)) * W_lat + (px * 2u + dx)];
            }
    }

    DetRng rng(seed);
    std::vector<float> lat_n64(static_cast<size_t>(N_tgt) * 64u);
    rng.fill_randn(lat_n64.data(), lat_n64.size());

    double dit_load_ms = 0.0, dit_ms = 0.0;
    size_t dit_bytes = 0;
    const char* qlabel = "MFLUX-Q8";
    uint32_t tea_skips = 0u;

    @autoreleasepool {
        auto tl0 = std::chrono::steady_clock::now();
        SafetensorStore st;
        if (!st.index_path(dit_path)) return 1;
        MtlLinear x_emb, ctx_emb, t1, t2, g1, g2, p1, p2, norm_out_lin, proj_out;
        load_mtl_linear(ctx.dev, st, "x_embedder", D, 64u, x_emb, dit_bytes, requant);
        load_mtl_linear(ctx.dev, st, "context_embedder", D, 4096u, ctx_emb, dit_bytes, requant);
        load_mtl_linear(ctx.dev, st, "time_text_embed.timestep_embedder.linear_1", D, 256u, t1, dit_bytes, "none");
        load_mtl_linear(ctx.dev, st, "time_text_embed.timestep_embedder.linear_2", D, D, t2, dit_bytes, "none");
        bool has_guid = load_mtl_linear(ctx.dev, st, "time_text_embed.guidance_embedder.linear_1", D, 256u, g1, dit_bytes, "none") &&
                        load_mtl_linear(ctx.dev, st, "time_text_embed.guidance_embedder.linear_2", D, D, g2, dit_bytes, "none");
        load_mtl_linear(ctx.dev, st, "time_text_embed.text_embedder.linear_1", D, 768u, p1, dit_bytes, "none");
        load_mtl_linear(ctx.dev, st, "time_text_embed.text_embedder.linear_2", D, D, p2, dit_bytes, "none");
        load_mtl_linear(ctx.dev, st, "norm_out.linear", 2u * D, D, norm_out_lin, dit_bytes, "none");
        load_mtl_linear(ctx.dev, st, "proj_out", 64u, D, proj_out, dit_bytes, "none");

        uint32_t n_dbl = std::max(1u, count_indexed_blocks(st, "transformer_blocks.", ".attn.to_q", 32u));
        uint32_t n_sng = std::max(1u, count_indexed_blocks(st, "single_transformer_blocks.", ".attn.to_q", 64u));
        std::vector<MtlFlux1Double> dbl(n_dbl);
        for (uint32_t i = 0; i < n_dbl; ++i) {
            std::string bp = "transformer_blocks." + std::to_string(i);
            load_mtl_linear(ctx.dev, st, bp + ".norm1.linear", 6u * D, D, dbl[i].n1_lin, dit_bytes, requant);
            load_mtl_linear(ctx.dev, st, bp + ".norm1_context.linear", 6u * D, D, dbl[i].nc_lin, dit_bytes, requant);
            load_mtl_linear(ctx.dev, st, bp + ".attn.to_q", D, D, dbl[i].to_q, dit_bytes, requant);
            load_mtl_linear(ctx.dev, st, bp + ".attn.to_k", D, D, dbl[i].to_k, dit_bytes, requant);
            load_mtl_linear(ctx.dev, st, bp + ".attn.to_v", D, D, dbl[i].to_v, dit_bytes, requant);
            load_mtl_linear_alias(ctx.dev, st, bp + ".attn.to_out.0", bp + ".attn.to_out", D, D, dbl[i].to_out, dit_bytes, requant);
            load_mtl_linear(ctx.dev, st, bp + ".attn.add_q_proj", D, D, dbl[i].add_q, dit_bytes, requant);
            load_mtl_linear(ctx.dev, st, bp + ".attn.add_k_proj", D, D, dbl[i].add_k, dit_bytes, requant);
            load_mtl_linear(ctx.dev, st, bp + ".attn.add_v_proj", D, D, dbl[i].add_v, dit_bytes, requant);
            load_mtl_linear(ctx.dev, st, bp + ".attn.to_add_out", D, D, dbl[i].to_add_out, dit_bytes, requant);
            dbl[i].nq  = load_vec_f32_mtl(ctx.dev, st, bp + ".attn.norm_q.weight", dit_bytes);
            dbl[i].nk  = load_vec_f32_mtl(ctx.dev, st, bp + ".attn.norm_k.weight", dit_bytes);
            dbl[i].naq = load_vec_f32_mtl(ctx.dev, st, bp + ".attn.norm_added_q.weight", dit_bytes);
            dbl[i].nak = load_vec_f32_mtl(ctx.dev, st, bp + ".attn.norm_added_k.weight", dit_bytes);
            load_mtl_linear_alias(ctx.dev, st, bp + ".ff.linear1", bp + ".ff.net.0.proj", FFN, D, dbl[i].ff1, dit_bytes, requant);
            load_mtl_linear_alias(ctx.dev, st, bp + ".ff.linear2", bp + ".ff.net.2",      D, FFN, dbl[i].ff2, dit_bytes, requant);
            load_mtl_linear_alias(ctx.dev, st, bp + ".ff_context.linear1", bp + ".ff_context.net.0.proj", FFN, D, dbl[i].ffc1, dit_bytes, requant);
            load_mtl_linear_alias(ctx.dev, st, bp + ".ff_context.linear2", bp + ".ff_context.net.2",      D, FFN, dbl[i].ffc2, dit_bytes, requant);
        }
        std::vector<MtlFlux1Single> sng(n_sng);
        for (uint32_t i = 0; i < n_sng; ++i) {
            std::string bp = "single_transformer_blocks." + std::to_string(i);
            load_mtl_linear(ctx.dev, st, bp + ".norm.linear", 3u * D, D, sng[i].n_lin, dit_bytes, requant);
            load_mtl_linear(ctx.dev, st, bp + ".attn.to_q", D, D, sng[i].to_q, dit_bytes, requant);
            load_mtl_linear(ctx.dev, st, bp + ".attn.to_k", D, D, sng[i].to_k, dit_bytes, requant);
            load_mtl_linear(ctx.dev, st, bp + ".attn.to_v", D, D, sng[i].to_v, dit_bytes, requant);
            load_mtl_linear(ctx.dev, st, bp + ".proj_mlp", FFN, D, sng[i].proj_mlp, dit_bytes, requant);
            load_mtl_linear(ctx.dev, st, bp + ".proj_out", D, D + FFN, sng[i].proj_out, dit_bytes, requant);
            sng[i].nq = load_vec_f32_mtl(ctx.dev, st, bp + ".attn.norm_q.weight", dit_bytes);
            sng[i].nk = load_vec_f32_mtl(ctx.dev, st, bp + ".attn.norm_k.weight", dit_bytes);
        }
        dit_load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
        qlabel = weight_kind_str(sng[0].proj_mlp.kind, sng[0].proj_mlp.bits);

        uint32_t N_img = is_edit ? (2u * N_tgt) : N_tgt, S_tot = L_txt + N_img;
        std::vector<std::vector<float>> coords(S_tot, std::vector<float>(3, 0.0f));
        for (uint32_t y = 0; y < Hp; ++y)
            for (uint32_t x = 0; x < Wp; ++x) {
                coords[L_txt + y * Wp + x] = { 0.0f, static_cast<float>(y), static_cast<float>(x) };
                if (is_edit) coords[L_txt + N_tgt + y * Wp + x] = { 1.0f, static_cast<float>(y), static_cast<float>(x) };
            }
        std::vector<float> h_cos, h_sin;
        host_build_nd_rope(coords, { 16u, 56u, 56u }, 10000.0, h_cos, h_sin);
        id<MTLBuffer> b_cos = [ctx.dev newBufferWithBytes:h_cos.data() length:h_cos.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_sin = [ctx.dev newBufferWithBytes:h_sin.data() length:h_sin.size() * 4 options:MTLResourceStorageModeShared];

        std::vector<float> sigmas(steps + 1);
        for (uint32_t i = 0; i < steps; ++i) sigmas[i] = 1.0f - static_cast<float>(i) / static_cast<float>(steps);
        sigmas[steps] = 0.0f;

        id<MTLBuffer> b_lat_in = ctx.alloc_f32(static_cast<size_t>(N_img) * 64u);
        id<MTLBuffer> b_img = ctx.alloc_f32(static_cast<size_t>(N_img) * D);
        id<MTLBuffer> b_txt = ctx.alloc_f32(static_cast<size_t>(L_txt) * D);
        id<MTLBuffer> b_all = ctx.alloc_f32(static_cast<size_t>(S_tot) * D);
        id<MTLBuffer> b_ni  = ctx.alloc_f32(static_cast<size_t>(S_tot) * D);
        id<MTLBuffer> b_nt  = ctx.alloc_f32(static_cast<size_t>(L_txt) * D);
        id<MTLBuffer> b_q   = ctx.alloc_f32(static_cast<size_t>(S_tot) * D);
        id<MTLBuffer> b_k   = ctx.alloc_f32(static_cast<size_t>(S_tot) * D);
        id<MTLBuffer> b_v   = ctx.alloc_f32(static_cast<size_t>(S_tot) * D);
        id<MTLBuffer> b_att = ctx.alloc_f32(static_cast<size_t>(S_tot) * D);
        id<MTLBuffer> b_o   = ctx.alloc_f32(static_cast<size_t>(S_tot) * D);
        id<MTLBuffer> b_ff  = ctx.alloc_f32(static_cast<size_t>(S_tot) * FFN);
        id<MTLBuffer> b_cat = ctx.alloc_f32(static_cast<size_t>(S_tot) * (D + FFN));
        id<MTLBuffer> b_t256 = ctx.alloc_f32(256u), b_g256 = ctx.alloc_f32(256u);
        id<MTLBuffer> b_tmp = ctx.alloc_f32(D), b_cond = ctx.alloc_f32(D), b_csilu = ctx.alloc_f32(D);
        id<MTLBuffer> b_mi = ctx.alloc_f32(6u * D), b_mt = ctx.alloc_f32(6u * D), b_ms = ctx.alloc_f32(3u * D), b_mo = ctx.alloc_f32(2u * D);
        id<MTLBuffer> b_vout = ctx.alloc_f32(static_cast<size_t>(N_tgt) * 64u);
        id<MTLBuffer> b_tea_snap = (teacache_thresh > 0.0f) ? ctx.alloc_f32(static_cast<size_t>(N_tgt) * D) : nil;
        id<MTLBuffer> b_tea_res  = (teacache_thresh > 0.0f) ? ctx.alloc_f32(static_cast<size_t>(N_tgt) * D) : nil;
        id<MTLBuffer> b_tea_mod0 = (teacache_thresh > 0.0f) ? ctx.alloc_f32(static_cast<size_t>(N_tgt) * D) : nil;
        DiffTeaCache tea;
        tea.reset(teacache_thresh, steps);
        bool has_tea_res = false;

        uint32_t start_step = 0u;
        if (is_edit) {
            std::memcpy(static_cast<float*>([b_lat_in contents]) + static_cast<size_t>(N_tgt) * 64u, ref_lat_n64.data(), ref_lat_n64.size() * 4);
            if (ctx.has_edit_strength) {
                start_step = resolve_edit_start_step(true, ctx.edit_strength, steps);
                mix_edit_latent_for_strength(lat_n64, ref_lat_n64, sigmas[start_step]);
            }
        }
        tea.reset(teacache_thresh, (steps > start_step) ? (steps - start_step) : 1u);

        auto td0 = std::chrono::steady_clock::now();
        for (uint32_t st_i = start_step; st_i < steps; ++st_i) {
            float sig = sigmas[st_i], sig_nxt = sigmas[st_i + 1u];
            host_timestep_sinusoidal(sig * 1000.0f, 256u, static_cast<float*>([b_t256 contents]));
            if (has_guid) host_timestep_sinusoidal((guidance > 0.0f ? guidance : 3.5f) * 1000.0f, 256u, static_cast<float*>([b_g256 contents]));
            std::memcpy([b_lat_in contents], lat_n64.data(), lat_n64.size() * 4);

            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            /* time_text_embed */
            struct { uint32_t n, k; } ua = { D, 0u };
            struct { uint32_t M, H, hg, go, ut, gs; float al; } rg1d = { 1u, D, 0u, 0u, 0u, 0u, 1.0f };
            ctx.encode_linear(enc, t1, b_t256, 0, b_tmp, 0, 1u);
            [enc setComputePipelineState:ctx.p_uact]; [enc setBuffer:b_tmp offset:0 atIndex:0]; [enc setBytes:&ua length:sizeof(ua) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ctx.encode_linear(enc, t2, b_tmp, 0, b_cond, 0, 1u);

            if (has_guid) {
                ctx.encode_linear(enc, g1, b_g256, 0, b_tmp, 0, 1u);
                [enc setComputePipelineState:ctx.p_uact]; [enc setBuffer:b_tmp offset:0 atIndex:0]; [enc setBytes:&ua length:sizeof(ua) atIndex:1];
                [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                ctx.encode_linear(enc, g2, b_tmp, 0, b_csilu, 0, 1u);
                [enc setComputePipelineState:ctx.p_res_g];
                [enc setBuffer:b_cond offset:0 atIndex:0]; [enc setBuffer:b_csilu offset:0 atIndex:1]; [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rg1d length:sizeof(rg1d) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            ctx.encode_linear(enc, p1, b_clip_pool, 0, b_tmp, 0, 1u);
            [enc setComputePipelineState:ctx.p_uact]; [enc setBuffer:b_tmp offset:0 atIndex:0]; [enc setBytes:&ua length:sizeof(ua) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ctx.encode_linear(enc, p2, b_tmp, 0, b_csilu, 0, 1u);
            [enc setComputePipelineState:ctx.p_res_g];
            [enc setBuffer:b_cond offset:0 atIndex:0]; [enc setBuffer:b_csilu offset:0 atIndex:1]; [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rg1d length:sizeof(rg1d) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc endEncoding];
            id<MTLBlitCommandEncoder> bl0 = [cb blitCommandEncoder];
            [bl0 copyFromBuffer:b_cond sourceOffset:0 toBuffer:b_csilu destinationOffset:0 size:D * 4];
            [bl0 endEncoding];
            enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:ctx.p_uact]; [enc setBuffer:b_csilu offset:0 atIndex:0]; [enc setBytes:&ua length:sizeof(ua) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            ctx.encode_linear(enc, x_emb, b_lat_in, 0, b_img, 0, N_img);
            ctx.encode_linear(enc, ctx_emb, b_t5_4096, 0, b_txt, 0, L_txt);

            const size_t txt_byte_off = static_cast<size_t>(L_txt) * D * 4u;
            const size_t tgt_byte_sz  = static_cast<size_t>(N_tgt) * D * 4u;
            bool reuse_tea = false;
            if (teacache_thresh > 0.0f) {
                ctx.encode_linear(enc, dbl[0].n1_lin, b_csilu, 0, b_mi, 0, 1u);
                struct { uint32_t M, H; float eps; uint32_t wb, hm, sco, sho, ms; } lnm0 = { N_tgt, D, 1e-6f, 0u, 1u, D, 0u, 0u };
                [enc setComputePipelineState:ctx.p_ln_mod];
                [enc setBuffer:b_img offset:0 atIndex:0]; [enc setBuffer:ctx.dummy offset:0 atIndex:1]; [enc setBuffer:ctx.dummy offset:0 atIndex:2];
                [enc setBuffer:b_mi offset:0 atIndex:3]; [enc setBuffer:b_tea_mod0 offset:0 atIndex:4]; [enc setBytes:&lnm0 length:sizeof(lnm0) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(N_tgt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding]; [cb commit];
                if (!ctx.wait_cb(cb, "flux1_teacache")) return 1;
                reuse_tea = tea.should_skip(st_i - start_step, static_cast<const float*>([b_tea_mod0 contents]), static_cast<size_t>(N_tgt) * D);
                cb = [ctx.queue commandBuffer];
                enc = [cb computeCommandEncoder];
            }

            if (reuse_tea && has_tea_res) {
                [enc endEncoding];
                id<MTLBlitCommandEncoder> blt = [cb blitCommandEncoder];
                [blt copyFromBuffer:b_img sourceOffset:0 toBuffer:b_all destinationOffset:txt_byte_off size:tgt_byte_sz];
                [blt endEncoding];
                enc = [cb computeCommandEncoder];
                struct { uint32_t M, H, hg, go, ut, gs; float al; } rgt = { N_tgt, D, 0u, 0u, 0u, 0u, 1.0f };
                [enc setComputePipelineState:ctx.p_res_g];
                [enc setBuffer:b_all offset:txt_byte_off atIndex:0]; [enc setBuffer:b_tea_res offset:0 atIndex:1];
                [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rgt length:sizeof(rgt) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(N_tgt * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                if (teacache_thresh > 0.0f) {
                    [enc endEncoding];
                    id<MTLBlitCommandEncoder> bls = [cb blitCommandEncoder];
                    [bls copyFromBuffer:b_img sourceOffset:0 toBuffer:b_tea_snap destinationOffset:0 size:tgt_byte_sz];
                    [bls endEncoding];
                    enc = [cb computeCommandEncoder];
                }

                for (uint32_t bi = 0; bi < n_dbl; ++bi) {
                    const auto& b = dbl[bi];
                    ctx.encode_linear(enc, b.n1_lin, b_csilu, 0, b_mi, 0, 1u);
                    ctx.encode_linear(enc, b.nc_lin, b_csilu, 0, b_mt, 0, 1u);

                    MtlDiffCtx::PreQuantProj txt_qkv[3] = { { &b.add_q, b_q, 0u }, { &b.add_k, b_k, 0u }, { &b.add_v, b_v, 0u } };
                    ctx.encode_adaln_linears(enc, b_txt, 0u, nil, nil, b_mt, b_nt,
                                             L_txt, D, 1e-6f, false, false, false, true, true, D, 0u, 0u, txt_qkv, 3u);
                    MtlDiffCtx::PreQuantProj img_qkv[3] = {
                        { &b.to_q, b_q, txt_byte_off }, { &b.to_k, b_k, txt_byte_off }, { &b.to_v, b_v, txt_byte_off }
                    };
                    ctx.encode_adaln_linears(enc, b_img, 0u, nil, nil, b_mi, b_ni,
                                             N_img, D, 1e-6f, false, false, false, true, true, D, 0u, 0u, img_qkv, 3u);

                    struct { uint32_t M, nh, hd; float eps; } hrt = { L_txt, NH, HD, 1e-6f }, hri = { N_img, NH, HD, 1e-6f };
                    [enc setComputePipelineState:ctx.p_hrms];
                    [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b.naq offset:0 atIndex:1]; [enc setBytes:&hrt length:sizeof(hrt) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(NH, L_txt, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [enc setBuffer:b_k offset:0 atIndex:0]; [enc setBuffer:b.nak offset:0 atIndex:1]; [enc setBytes:&hrt length:sizeof(hrt) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(NH, L_txt, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [enc setBuffer:b_q offset:txt_byte_off atIndex:0]; [enc setBuffer:b.nq offset:0 atIndex:1]; [enc setBytes:&hri length:sizeof(hri) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(NH, N_img, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [enc setBuffer:b_k offset:txt_byte_off atIndex:0]; [enc setBuffer:b.nk offset:0 atIndex:1]; [enc setBytes:&hri length:sizeof(hri) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(NH, N_img, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    struct { uint32_t S, nh, hd; } rpp = { S_tot, NH, HD };
                    [enc setComputePipelineState:ctx.p_rpair];
                    [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b_cos offset:0 atIndex:1]; [enc setBuffer:b_sin offset:0 atIndex:2]; [enc setBytes:&rpp length:sizeof(rpp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(NH, S_tot, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [enc setBuffer:b_k offset:0 atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(NH, S_tot, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                    ctx.encode_sdpa(enc, b_q, 0, b_k, 0, b_v, 0, nil, b_att, S_tot, S_tot, S_tot, NH, NH, HD, 1.0f / std::sqrt(128.0f), 0u, 0u);

                    struct { uint32_t M, H, hg, go, ut, gs; float al; }
                        rgt1 = { L_txt, D, 1u, 2u * D, 0u, 0u, 1.0f }, rgi1 = { N_img, D, 1u, 2u * D, 0u, 0u, 1.0f },
                        rgi2 = { N_img, D, 1u, 5u * D, 0u, 0u, 1.0f }, rgt2 = { L_txt, D, 1u, 5u * D, 0u, 0u, 1.0f };
                    ctx.encode_linear(enc, b.to_add_out, b_att, 0, b_o, 0, L_txt);
                    [enc setComputePipelineState:ctx.p_res_g];
                    [enc setBuffer:b_txt offset:0 atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1]; [enc setBuffer:b_mt offset:0 atIndex:2]; [enc setBytes:&rgt1 length:sizeof(rgt1) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(L_txt * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    ctx.encode_linear(enc, b.to_out, b_att, txt_byte_off, b_o, 0, N_img);
                    [enc setComputePipelineState:ctx.p_res_g];
                    [enc setBuffer:b_img offset:0 atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1]; [enc setBuffer:b_mi offset:0 atIndex:2]; [enc setBytes:&rgi1 length:sizeof(rgi1) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(N_img * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    MtlDiffCtx::PreQuantProj img_ff = { &b.ff1, b_ff, 0u };
                    ctx.encode_adaln_linears(enc, b_img, 0u, nil, nil, b_mi, b_ni,
                                             N_img, D, 1e-6f, false, false, false, true, true, 4u * D, 3u * D, 0u, &img_ff, 1u);
                    struct { uint32_t n, k; } uafi = { N_img * FFN, 1u }, uaft = { L_txt * FFN, 1u };
                    [enc setComputePipelineState:ctx.p_uact]; [enc setBuffer:b_ff offset:0 atIndex:0]; [enc setBytes:&uafi length:sizeof(uafi) atIndex:1];
                    [enc dispatchThreads:MTLSizeMake(N_img * FFN, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    ctx.encode_linear(enc, b.ff2, b_ff, 0, b_o, 0, N_img);
                    [enc setComputePipelineState:ctx.p_res_g];
                    [enc setBuffer:b_img offset:0 atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1]; [enc setBuffer:b_mi offset:0 atIndex:2]; [enc setBytes:&rgi2 length:sizeof(rgi2) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(N_img * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    MtlDiffCtx::PreQuantProj txt_ff = { &b.ffc1, b_ff, 0u };
                    ctx.encode_adaln_linears(enc, b_txt, 0u, nil, nil, b_mt, b_nt,
                                             L_txt, D, 1e-6f, false, false, false, true, true, 4u * D, 3u * D, 0u, &txt_ff, 1u);
                    [enc setComputePipelineState:ctx.p_uact]; [enc setBuffer:b_ff offset:0 atIndex:0]; [enc setBytes:&uaft length:sizeof(uaft) atIndex:1];
                    [enc dispatchThreads:MTLSizeMake(L_txt * FFN, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    ctx.encode_linear(enc, b.ffc2, b_ff, 0, b_o, 0, L_txt);
                    [enc setComputePipelineState:ctx.p_res_g];
                    [enc setBuffer:b_txt offset:0 atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1]; [enc setBuffer:b_mt offset:0 atIndex:2]; [enc setBytes:&rgt2 length:sizeof(rgt2) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(L_txt * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                [enc endEncoding];
                id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                [bl copyFromBuffer:b_txt sourceOffset:0 toBuffer:b_all destinationOffset:0 size:txt_byte_off];
                [bl copyFromBuffer:b_img sourceOffset:0 toBuffer:b_all destinationOffset:txt_byte_off size:static_cast<size_t>(N_img) * D * 4];
                [bl endEncoding];
                enc = [cb computeCommandEncoder];

                for (uint32_t bi = 0; bi < n_sng; ++bi) {
                    const auto& b = sng[bi];
                    ctx.encode_linear(enc, b.n_lin, b_csilu, 0, b_ms, 0, 1u);
                    /* Fused AdaLN + quant shared across ALL 4 single-block projections (Q/K/V + proj_mlp: 4x -> 1x!) */
                    MtlDiffCtx::PreQuantProj sng_qkv_mlp[4] = {
                        { &b.to_q, b_q, 0u }, { &b.to_k, b_k, 0u }, { &b.to_v, b_v, 0u }, { &b.proj_mlp, b_ff, 0u }
                    };
                    ctx.encode_adaln_linears(enc, b_all, 0u, nil, nil, b_ms, b_ni,
                                             S_tot, D, 1e-6f, false, false, false, true, true, D, 0u, 0u, sng_qkv_mlp, 4u);
                    struct { uint32_t M, nh, hd; float eps; } hrs = { S_tot, NH, HD, 1e-6f };
                    [enc setComputePipelineState:ctx.p_hrms];
                    [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b.nq offset:0 atIndex:1]; [enc setBytes:&hrs length:sizeof(hrs) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(NH, S_tot, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [enc setBuffer:b_k offset:0 atIndex:0]; [enc setBuffer:b.nk offset:0 atIndex:1]; [enc setBytes:&hrs length:sizeof(hrs) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(NH, S_tot, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    struct { uint32_t S, nh, hd; } rpp = { S_tot, NH, HD };
                    [enc setComputePipelineState:ctx.p_rpair];
                    [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b_cos offset:0 atIndex:1]; [enc setBuffer:b_sin offset:0 atIndex:2]; [enc setBytes:&rpp length:sizeof(rpp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(NH, S_tot, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [enc setBuffer:b_k offset:0 atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(NH, S_tot, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                    ctx.encode_sdpa(enc, b_q, 0, b_k, 0, b_v, 0, nil, b_att, S_tot, S_tot, S_tot, NH, NH, HD, 1.0f / std::sqrt(128.0f), 0u, 0u);

                    struct { uint32_t n, k; } uas = { S_tot * FFN, 1u };
                    [enc setComputePipelineState:ctx.p_uact]; [enc setBuffer:b_ff offset:0 atIndex:0]; [enc setBytes:&uas length:sizeof(uas) atIndex:1];
                    [enc dispatchThreads:MTLSizeMake(S_tot * FFN, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    struct { uint32_t M, ca, cb; } cp = { S_tot, D, FFN };
                    [enc setComputePipelineState:ctx.p_concat];
                    [enc setBuffer:b_att offset:0 atIndex:0]; [enc setBuffer:b_ff offset:0 atIndex:1]; [enc setBuffer:b_cat offset:0 atIndex:2]; [enc setBytes:&cp length:sizeof(cp) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(S_tot * (D + FFN), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    ctx.encode_linear(enc, b.proj_out, b_cat, 0, b_o, 0, S_tot);
                    struct { uint32_t M, H, hg, go, ut, gs; float al; } rgs = { S_tot, D, 1u, 2u * D, 0u, 0u, 1.0f };
                    [enc setComputePipelineState:ctx.p_res_g];
                    [enc setBuffer:b_all offset:0 atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1]; [enc setBuffer:b_ms offset:0 atIndex:2]; [enc setBytes:&rgs length:sizeof(rgs) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(S_tot * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                if (teacache_thresh > 0.0f) {
                    [enc endEncoding];
                    id<MTLBlitCommandEncoder> blr = [cb blitCommandEncoder];
                    [blr copyFromBuffer:b_all sourceOffset:txt_byte_off toBuffer:b_tea_res destinationOffset:0 size:tgt_byte_sz];
                    [blr endEncoding];
                    enc = [cb computeCommandEncoder];
                    struct { uint32_t M, H, hg, go, ut, gs; float al; } rgs = { N_tgt, D, 0u, 0u, 0u, 0u, -1.0f };
                    [enc setComputePipelineState:ctx.p_res_g];
                    [enc setBuffer:b_tea_res offset:0 atIndex:0]; [enc setBuffer:b_tea_snap offset:0 atIndex:1];
                    [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rgs length:sizeof(rgs) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(N_tgt * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    has_tea_res = true;
                }
            }

            ctx.encode_linear(enc, norm_out_lin, b_csilu, 0, b_mo, 0, 1u);
            MtlDiffCtx::PreQuantProj out_p = { &proj_out, b_vout, 0u };
            ctx.encode_adaln_linears(enc, b_all, txt_byte_off, nil, nil, b_mo, b_ni,
                                     N_tgt, D, 1e-6f, false, false, false, true, true, 0u, D, 0u, &out_p, 1u);
            [enc endEncoding]; [cb commit];
            if (!ctx.wait_cb(cb, "flux1_step")) return 1;

            const float* vp = static_cast<const float*>([b_vout contents]);
            float dt = sig_nxt - sig;
            for (size_t i = 0; i < lat_n64.size(); ++i) lat_n64[i] += dt * vp[i];
        }
        tea_skips = tea.skipped;
        dit_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    }

    std::vector<float> lat_c16(16ULL * H_lat * W_lat);
    for (uint32_t py = 0; py < Hp; ++py)
        for (uint32_t px = 0; px < Wp; ++px) {
            const float* src = lat_n64.data() + static_cast<size_t>(py * Wp + px) * 64u;
            for (uint32_t c = 0; c < 16u; ++c)
                for (uint32_t dy = 0; dy < 2u; ++dy)
                    for (uint32_t dx = 0; dx < 2u; ++dx)
                        lat_c16[(static_cast<size_t>(c) * H_lat + (py * 2u + dy)) * W_lat + (px * 2u + dx)] = src[c * 4u + dy * 2u + dx];
        }
    std::vector<float> out_rgb;
    double vae_dec_ms = 0.0;
    if (!run_mtl_flux1_vae_decode(ctx, vae_path, lat_c16, H_img, W_img, out_rgb, vae_dec_ms)) return 1;
    bool ok = false;
    print_image_stats_and_save("flux1", mode.c_str(), qlabel, W_img, H_img, steps, dit_bytes,
                               te1_ms + te2_ms, dit_load_ms, dit_ms, vae_enc_ms, vae_dec_ms,
                               out_rgb, out_path, psnr_ref, 0.0, ctx.has_m5_nax, ctx.force_nax_fp16, ok,
                               tea_skips, teacache_thresh, ctx.out_format);
    return ok ? 0 : 2;
}

/* ============================================================================
 * G. Pipeline 4: FLUX.3-Image-Klein (5 Parallel Mode + 28 Single + Flow-Map)
 * ============================================================================ */
struct MtlFlux3Block {
    MtlLinear to_q, to_k, to_v, to_out, ff_in, ff_out;
    id<MTLBuffer> nq = nil, nk = nil;
};

static bool load_flux3_block(id<MTLDevice> dev, const SafetensorStore& st, const std::string& bp,
                             uint32_t D, uint32_t MLP, MtlFlux3Block& b, size_t& tb, const std::string& rq)
{
    load_mtl_linear(dev, st, bp + ".attn.to_q", D, D, b.to_q, tb, rq, false);
    load_mtl_linear(dev, st, bp + ".attn.to_k", D, D, b.to_k, tb, rq, false);
    load_mtl_linear(dev, st, bp + ".attn.to_v", D, D, b.to_v, tb, rq, false);
    load_mtl_linear_alias(dev, st, bp + ".attn.to_out", bp + ".attn.to_out.0", D, D, b.to_out, tb, rq, false);
    b.nq = load_vec_f32_mtl(dev, st, bp + ".attn.norm_q.weight", tb);
    b.nk = load_vec_f32_mtl(dev, st, bp + ".attn.norm_k.weight", tb);
    load_mtl_linear(dev, st, bp + ".ff.linear_in",  2u * MLP, D, b.ff_in, tb, rq, false);
    load_mtl_linear(dev, st, bp + ".ff.linear_out", D, MLP, b.ff_out, tb, rq, false);
    return true;
}

static void encode_flux3_block(
    MtlDiffCtx& ctx, id<MTLComputeCommandEncoder> enc, const MtlFlux3Block& b,
    id<MTLBuffer> b_x, id<MTLBuffer> b_n, id<MTLBuffer> b_q, id<MTLBuffer> b_k, id<MTLBuffer> b_v,
    id<MTLBuffer> b_att, id<MTLBuffer> b_o, id<MTLBuffer> b_ff2, id<MTLBuffer> b_ff1, id<MTLBuffer> b_ffo,
    id<MTLBuffer> b_mod, uint32_t mod_stride, id<MTLBuffer> b_cos, id<MTLBuffer> b_sin,
    uint32_t S, uint32_t D, uint32_t NH, uint32_t HD, uint32_t MLP)
{
    /* Fused AdaLN + quant shared across ALL 4 parallel block projections (Q/K/V + ff_in: 4x -> 1x!) */
    MtlDiffCtx::PreQuantProj qkv_ff[4] = {
        { &b.to_q, b_q, 0u }, { &b.to_k, b_k, 0u }, { &b.to_v, b_v, 0u }, { &b.ff_in, b_ff2, 0u }
    };
    ctx.encode_adaln_linears(enc, b_x, 0u, nil, nil, b_mod, b_n,
                             S, D, 1e-6f, false, false, false, true, true, D, 0u, mod_stride, qkv_ff, 4u);
    struct { uint32_t M, nh, hd; float eps; } hr = { S, NH, HD, 1e-6f };
    [enc setComputePipelineState:ctx.p_hrms];
    [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b.nq offset:0 atIndex:1]; [enc setBytes:&hr length:sizeof(hr) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(NH, S, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [enc setBuffer:b_k offset:0 atIndex:0]; [enc setBuffer:b.nk offset:0 atIndex:1]; [enc setBytes:&hr length:sizeof(hr) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(NH, S, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    struct { uint32_t S, nh, hd; } rpp = { S, NH, HD };
    [enc setComputePipelineState:ctx.p_rpair];
    [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b_cos offset:0 atIndex:1]; [enc setBuffer:b_sin offset:0 atIndex:2]; [enc setBytes:&rpp length:sizeof(rpp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(NH, S, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [enc setBuffer:b_k offset:0 atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(NH, S, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

    ctx.encode_sdpa(enc, b_q, 0, b_k, 0, b_v, 0, nil, b_att, S, S, S, NH, NH, HD, 1.0f / std::sqrt(static_cast<float>(HD)), 0u, 0u);
    ctx.encode_linear(enc, b.to_out, b_att, 0, b_o, 0, S);

    struct { uint32_t M, I; } sw = { S, MLP };
    [enc setComputePipelineState:ctx.p_swiglu];
    [enc setBuffer:b_ff2 offset:0 atIndex:0]; [enc setBuffer:b_ff1 offset:0 atIndex:1]; [enc setBytes:&sw length:sizeof(sw) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(S * MLP, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    ctx.encode_linear(enc, b.ff_out, b_ff1, 0, b_ffo, 0, S);

    /* Parallel residual: x += gate * (attn_out + ff_out) */
    struct { uint32_t M, H, hg, go, ut, gs; float al; }
        radd = { S, D, 0u, 0u, 0u, 0u, 1.0f },
        rgat = { S, D, 1u, 2u * D, 0u, mod_stride, 1.0f };
    [enc setComputePipelineState:ctx.p_res_g];
    [enc setBuffer:b_o offset:0 atIndex:0]; [enc setBuffer:b_ffo offset:0 atIndex:1]; [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&radd length:sizeof(radd) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(S * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1]; [enc setBuffer:b_mod offset:0 atIndex:2]; [enc setBytes:&rgat length:sizeof(rgat) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(S * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static int run_flux3_pipeline_mtl(
    MtlDiffCtx& ctx, const std::string& mode, const std::string& dit_path,
    const std::string& te_path, const std::string& vae_path,
    const std::vector<int32_t>& tok_ids, uint32_t L_txt, uint32_t H_img, uint32_t W_img,
    uint32_t steps, float teacache_thresh, uint64_t seed, const std::string& requant,
    const std::string& out_path, const std::string& psnr_ref)
{
    const uint32_t D = 3072u, NH = 24u, HD = 128u, MLP = 9216u, J_DIM = 20480u;
    const uint32_t Hp = H_img / 16u, Wp = W_img / 16u, N_img = Hp * Wp, S_tot = N_img + L_txt;

    /* 32L Qwen3-VL-4B TE tapping 8 layers [4,8,12,16,20,24,28,32] (0-indexed 3..31) -> 20480 */
    MtlCausalTeCfg te_cfg;
    te_cfg.H = 2560u; te_cfg.I = 9728u; te_cfg.QH = 32u; te_cfg.KVH = 8u; te_cfg.HD = 128u; te_cfg.L = 32u;
    te_cfg.rope_theta = 5000000.0f;
    te_cfg.tap_layers = { 3u, 7u, 11u, 15u, 19u, 23u, 27u, 31u };
    id<MTLBuffer> b_txt_20480 = ctx.alloc_f32(static_cast<size_t>(L_txt) * J_DIM);
    uint32_t te_dim = J_DIM;
    double te_ms = 0.0;
    if (!run_causal_decoder_te_mtl(ctx, te_path, te_cfg, tok_ids, L_txt, b_txt_20480, te_dim, te_ms)) return 1;

    DetRng rng(seed);
    std::vector<float> lat(static_cast<size_t>(N_img) * 128u);
    rng.fill_randn(lat.data(), lat.size());

    double dit_load_ms = 0.0, dit_ms = 0.0;
    size_t dit_bytes = 0;
    const char* qlabel = "MFLUX-Q6";
    uint32_t tea_skips = 0u;

    @autoreleasepool {
        auto tl0 = std::chrono::steady_clock::now();
        SafetensorStore st;
        if (!st.index_path(dit_path)) return 1;
        MtlLinear x_emb_img, ctx_emb, t1, t2, tt1, tt2;
        MtlLinear emod_img, emod_txt, smod_img, smod_txt, norm_out_lin, proj_out;
        load_mtl_linear(ctx.dev, st, "x_embedders.image", D, 128u, x_emb_img, dit_bytes, requant, false);
        load_mtl_linear(ctx.dev, st, "context_embedder", D, J_DIM, ctx_emb, dit_bytes, requant, false);
        load_mtl_linear(ctx.dev, st, "timestep_embedder.linear_1", D, 256u, t1, dit_bytes, "none", false);
        load_mtl_linear(ctx.dev, st, "timestep_embedder.linear_2", D, D, t2, dit_bytes, "none", false);
        load_mtl_linear(ctx.dev, st, "target_timestep_embedder.linear_1", D, 256u, tt1, dit_bytes, "none", false);
        load_mtl_linear(ctx.dev, st, "target_timestep_embedder.linear_2", D, D, tt2, dit_bytes, "none", false);
        load_mtl_linear(ctx.dev, st, "early_stream_modulations.image.linear", 3u * D, D, emod_img, dit_bytes, requant, false);
        load_mtl_linear(ctx.dev, st, "early_stream_modulations.txt.linear",   3u * D, D, emod_txt, dit_bytes, requant, false);
        load_mtl_linear(ctx.dev, st, "single_stream_modulations.image.linear", 3u * D, D, smod_img, dit_bytes, requant, false);
        load_mtl_linear(ctx.dev, st, "single_stream_modulations.txt.linear",   3u * D, D, smod_txt, dit_bytes, requant, false);
        load_mtl_linear(ctx.dev, st, "norm_out.linear", 2u * D, D, norm_out_lin, dit_bytes, "none", false);
        load_mtl_linear(ctx.dev, st, "proj_out", 128u, D, proj_out, dit_bytes, "none", false);

        uint32_t n_mode = std::max(1u, count_indexed_blocks(st, "mode_blocks.image.", ".attn.to_q", 16u));
        uint32_t n_sng  = std::max(1u, count_indexed_blocks(st, "single_transformer_blocks.", ".attn.to_q", 64u));
        std::vector<MtlFlux3Block> img_blks(n_mode), txt_blks(n_mode), sng_blks(n_sng);
        for (uint32_t i = 0; i < n_mode; ++i) {
            load_flux3_block(ctx.dev, st, "mode_blocks.image." + std::to_string(i), D, MLP, img_blks[i], dit_bytes, requant);
            load_flux3_block(ctx.dev, st, "txt_mode_blocks." + std::to_string(i), D, MLP, txt_blks[i], dit_bytes, requant);
        }
        for (uint32_t i = 0; i < n_sng; ++i)
            load_flux3_block(ctx.dev, st, "single_transformer_blocks." + std::to_string(i), D, MLP, sng_blks[i], dit_bytes, requant);

        dit_load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
        qlabel = weight_kind_str(sng_blks[0].ff_in.kind, sng_blks[0].ff_in.bits);

        /* 4D RoPE [32,32,32,32], theta=10000: image=(0, y*0.5, x*0.5, 0), txt=(0, 0, 0, l), image FIRST! */
        std::vector<std::vector<float>> img_coords(N_img, std::vector<float>(4, 0.0f));
        for (uint32_t y = 0; y < Hp; ++y)
            for (uint32_t x = 0; x < Wp; ++x)
                img_coords[y * Wp + x] = { 0.0f, static_cast<float>(y) * 0.5f, static_cast<float>(x) * 0.5f, 0.0f };
        std::vector<std::vector<float>> txt_coords(L_txt, std::vector<float>(4, 0.0f));
        for (uint32_t l = 0; l < L_txt; ++l) txt_coords[l] = { 0.0f, 0.0f, 0.0f, static_cast<float>(l) };
        std::vector<std::vector<float>> all_coords;
        all_coords.reserve(S_tot);
        all_coords.insert(all_coords.end(), img_coords.begin(), img_coords.end());
        all_coords.insert(all_coords.end(), txt_coords.begin(), txt_coords.end());

        std::vector<float> ic, is, tc, ts_, ac, as_;
        host_build_nd_rope(img_coords, { 32u, 32u, 32u, 32u }, 10000.0, ic, is);
        host_build_nd_rope(txt_coords, { 32u, 32u, 32u, 32u }, 10000.0, tc, ts_);
        host_build_nd_rope(all_coords, { 32u, 32u, 32u, 32u }, 10000.0, ac, as_);
        id<MTLBuffer> b_ic = [ctx.dev newBufferWithBytes:ic.data() length:ic.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_is = [ctx.dev newBufferWithBytes:is.data() length:is.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_tc = [ctx.dev newBufferWithBytes:tc.data() length:tc.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ts = [ctx.dev newBufferWithBytes:ts_.data() length:ts_.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ac = [ctx.dev newBufferWithBytes:ac.data() length:ac.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_as = [ctx.dev newBufferWithBytes:as_.data() length:as_.size() * 4 options:MTLResourceStorageModeShared];

        /* Flux3FlowMapScheduler: alpha = 6.93 */
        const float alpha = 6.93f;
        std::vector<float> t_sched(steps + 1);
        for (uint32_t i = 0; i <= steps; ++i) {
            float u = 1.0f - static_cast<float>(i) / static_cast<float>(steps);
            t_sched[i] = (alpha * u) / (1.0f + (alpha - 1.0f) * u);
        }

        id<MTLBuffer> b_lat_in = ctx.alloc_f32(static_cast<size_t>(N_img) * 128u);
        id<MTLBuffer> b_img = ctx.alloc_f32(static_cast<size_t>(N_img) * D);
        id<MTLBuffer> b_txt = ctx.alloc_f32(static_cast<size_t>(L_txt) * D);
        id<MTLBuffer> b_all = ctx.alloc_f32(static_cast<size_t>(S_tot) * D);
        id<MTLBuffer> b_n   = ctx.alloc_f32(static_cast<size_t>(S_tot) * D);
        id<MTLBuffer> b_q   = ctx.alloc_f32(static_cast<size_t>(S_tot) * D);
        id<MTLBuffer> b_k   = ctx.alloc_f32(static_cast<size_t>(S_tot) * D);
        id<MTLBuffer> b_v   = ctx.alloc_f32(static_cast<size_t>(S_tot) * D);
        id<MTLBuffer> b_att = ctx.alloc_f32(static_cast<size_t>(S_tot) * D);
        id<MTLBuffer> b_o   = ctx.alloc_f32(static_cast<size_t>(S_tot) * D);
        id<MTLBuffer> b_ff2 = ctx.alloc_f32(static_cast<size_t>(S_tot) * 2u * MLP);
        id<MTLBuffer> b_ff1 = ctx.alloc_f32(static_cast<size_t>(S_tot) * MLP);
        id<MTLBuffer> b_ffo = ctx.alloc_f32(static_cast<size_t>(S_tot) * D);
        id<MTLBuffer> b_t256 = ctx.alloc_f32(256u), b_t0_256 = ctx.alloc_f32(256u), b_tt256 = ctx.alloc_f32(256u);
        id<MTLBuffer> b_tmp = ctx.alloc_f32(D), b_tcur = ctx.alloc_f32(D), b_t0 = ctx.alloc_f32(D), b_tt = ctx.alloc_f32(D);
        id<MTLBuffer> b_img_v = ctx.alloc_f32(D), b_ctx_v = ctx.alloc_f32(D);
        id<MTLBuffer> b_emi = ctx.alloc_f32(3u * D), b_emt = ctx.alloc_f32(3u * D);
        id<MTLBuffer> b_smi = ctx.alloc_f32(3u * D), b_smt = ctx.alloc_f32(3u * D), b_smod = ctx.alloc_f32(static_cast<size_t>(S_tot) * 3u * D);
        id<MTLBuffer> b_mo = ctx.alloc_f32(2u * D), b_vout = ctx.alloc_f32(static_cast<size_t>(N_img) * 128u);
        id<MTLBuffer> b_tea_snap = (teacache_thresh > 0.0f) ? ctx.alloc_f32(static_cast<size_t>(N_img) * D) : nil;
        id<MTLBuffer> b_tea_res  = (teacache_thresh > 0.0f) ? ctx.alloc_f32(static_cast<size_t>(N_img) * D) : nil;
        id<MTLBuffer> b_tea_mod0 = (teacache_thresh > 0.0f) ? ctx.alloc_f32(static_cast<size_t>(N_img) * D) : nil;
        DiffTeaCache tea;
        tea.reset(teacache_thresh, steps);
        bool has_tea_res = false;
        host_timestep_sinusoidal(0.0f, 256u, static_cast<float*>([b_t0_256 contents]));

        auto td0 = std::chrono::steady_clock::now();
        for (uint32_t st_i = 0; st_i < steps; ++st_i) {
            float tc_v = t_sched[st_i], tn_v = t_sched[st_i + 1u];
            host_timestep_sinusoidal(tc_v * 1000.0f, 256u, static_cast<float*>([b_t256 contents]));
            host_timestep_sinusoidal(tn_v * 1000.0f, 256u, static_cast<float*>([b_tt256 contents]));
            std::memcpy([b_lat_in contents], lat.data(), lat.size() * 4);

            /* 1. Compute time vectors & modulations */
            {
                id<MTLCommandBuffer> cb0 = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb0 computeCommandEncoder];
                struct { uint32_t n, k; } ua = { D, 0u };
                auto run_temb = [&](const MtlLinear& l1, const MtlLinear& l2, id<MTLBuffer> in256, id<MTLBuffer> dst) {
                    ctx.encode_linear(enc, l1, in256, 0, b_tmp, 0, 1u);
                    [enc setComputePipelineState:ctx.p_uact]; [enc setBuffer:b_tmp offset:0 atIndex:0]; [enc setBytes:&ua length:sizeof(ua) atIndex:1];
                    [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    ctx.encode_linear(enc, l2, b_tmp, 0, dst, 0, 1u);
                };
                run_temb(t1, t2, b_t256, b_tcur);
                run_temb(t1, t2, b_t0_256, b_t0);
                run_temb(tt1, tt2, b_tt256, b_tt);
                [enc endEncoding];
                id<MTLBlitCommandEncoder> bl = [cb0 blitCommandEncoder];
                [bl copyFromBuffer:b_tcur sourceOffset:0 toBuffer:b_img_v destinationOffset:0 size:D * 4];
                [bl copyFromBuffer:b_t0   sourceOffset:0 toBuffer:b_ctx_v destinationOffset:0 size:D * 4];
                [bl endEncoding];
                enc = [cb0 computeCommandEncoder];
                struct { uint32_t M, H, hg, go, ut, gs; float al; } rg1 = { 1u, D, 0u, 0u, 0u, 0u, 1.0f };
                [enc setComputePipelineState:ctx.p_res_g];
                [enc setBuffer:b_img_v offset:0 atIndex:0]; [enc setBuffer:b_tt offset:0 atIndex:1]; [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rg1 length:sizeof(rg1) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setBuffer:b_ctx_v offset:0 atIndex:0];
                [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setComputePipelineState:ctx.p_uact];
                [enc setBuffer:b_img_v offset:0 atIndex:0]; [enc setBytes:&ua length:sizeof(ua) atIndex:1];
                [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setBuffer:b_ctx_v offset:0 atIndex:0];
                [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                ctx.encode_linear(enc, emod_img, b_img_v, 0, b_emi, 0, 1u);
                ctx.encode_linear(enc, emod_txt, b_ctx_v, 0, b_emt, 0, 1u);
                ctx.encode_linear(enc, smod_img, b_img_v, 0, b_smi, 0, 1u);
                ctx.encode_linear(enc, smod_txt, b_ctx_v, 0, b_smt, 0, 1u);
                ctx.encode_linear(enc, norm_out_lin, b_img_v, 0, b_mo, 0, 1u);
                [enc endEncoding]; [cb0 commit];
                if (!ctx.wait_cb(cb0, "flux3_time_mod")) return 1;
                /* Broadcast per-mode single-stream modulations into b_smod[S_tot, 3*D] */
                const float* hsmi = static_cast<const float*>([b_smi contents]);
                const float* hsmt = static_cast<const float*>([b_smt contents]);
                float* hsmod = static_cast<float*>([b_smod contents]);
                for (uint32_t m = 0; m < N_img; ++m) std::memcpy(hsmod + static_cast<size_t>(m) * 3u * D, hsmi, 3u * D * 4);
                for (uint32_t m = 0; m < L_txt; ++m) std::memcpy(hsmod + static_cast<size_t>(N_img + m) * 3u * D, hsmt, 3u * D * 4);
            }

            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            ctx.encode_linear(enc, x_emb_img, b_lat_in, 0, b_img, 0, N_img);
            ctx.encode_linear(enc, ctx_emb, b_txt_20480, 0, b_txt, 0, L_txt);

            const size_t img_byte_sz = static_cast<size_t>(N_img) * D * 4u;
            bool reuse_tea = false;
            if (teacache_thresh > 0.0f) {
                struct { uint32_t M, H; float eps; uint32_t wb, hm, sco, sho, ms; } lnm0 = { N_img, D, 1e-6f, 0u, 1u, D, 0u, 0u };
                [enc setComputePipelineState:ctx.p_ln_mod];
                [enc setBuffer:b_img offset:0 atIndex:0]; [enc setBuffer:ctx.dummy offset:0 atIndex:1]; [enc setBuffer:ctx.dummy offset:0 atIndex:2];
                [enc setBuffer:b_emi offset:0 atIndex:3]; [enc setBuffer:b_tea_mod0 offset:0 atIndex:4]; [enc setBytes:&lnm0 length:sizeof(lnm0) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(N_img, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding]; [cb commit];
                if (!ctx.wait_cb(cb, "flux3_teacache")) return 1;
                reuse_tea = tea.should_skip(st_i, static_cast<const float*>([b_tea_mod0 contents]), static_cast<size_t>(N_img) * D);
                cb = [ctx.queue commandBuffer];
                enc = [cb computeCommandEncoder];
            }

            if (reuse_tea && has_tea_res) {
                [enc endEncoding];
                id<MTLBlitCommandEncoder> blt = [cb blitCommandEncoder];
                [blt copyFromBuffer:b_img sourceOffset:0 toBuffer:b_all destinationOffset:0 size:img_byte_sz];
                [blt endEncoding];
                enc = [cb computeCommandEncoder];
                struct { uint32_t M, H, hg, go, ut, gs; float al; } rgt = { N_img, D, 0u, 0u, 0u, 0u, 1.0f };
                [enc setComputePipelineState:ctx.p_res_g];
                [enc setBuffer:b_all offset:0 atIndex:0]; [enc setBuffer:b_tea_res offset:0 atIndex:1];
                [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rgt length:sizeof(rgt) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(N_img * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                if (teacache_thresh > 0.0f) {
                    [enc endEncoding];
                    id<MTLBlitCommandEncoder> bls = [cb blitCommandEncoder];
                    [bls copyFromBuffer:b_img sourceOffset:0 toBuffer:b_tea_snap destinationOffset:0 size:img_byte_sz];
                    [bls endEncoding];
                    enc = [cb computeCommandEncoder];
                }

                /* 5 Parallel Mode Blocks (independent streams!) */
                for (uint32_t bi = 0; bi < n_mode; ++bi)
                    encode_flux3_block(ctx, enc, img_blks[bi], b_img, b_n, b_q, b_k, b_v, b_att, b_o, b_ff2, b_ff1, b_ffo, b_emi, 0u, b_ic, b_is, N_img, D, NH, HD, MLP);
                for (uint32_t bi = 0; bi < n_mode; ++bi)
                    encode_flux3_block(ctx, enc, txt_blks[bi], b_txt, b_n, b_q, b_k, b_v, b_att, b_o, b_ff2, b_ff1, b_ffo, b_emt, 0u, b_tc, b_ts, L_txt, D, NH, HD, MLP);

                [enc endEncoding];
                id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                [bl copyFromBuffer:b_img sourceOffset:0 toBuffer:b_all destinationOffset:0 size:img_byte_sz];
                [bl copyFromBuffer:b_txt sourceOffset:0 toBuffer:b_all destinationOffset:img_byte_sz size:static_cast<size_t>(L_txt) * D * 4];
                [bl endEncoding];
                enc = [cb computeCommandEncoder];

                /* 28 Single Blocks on [image, txt] with per-token mode modulations */
                for (uint32_t bi = 0; bi < n_sng; ++bi)
                    encode_flux3_block(ctx, enc, sng_blks[bi], b_all, b_n, b_q, b_k, b_v, b_att, b_o, b_ff2, b_ff1, b_ffo, b_smod, 3u * D, b_ac, b_as, S_tot, D, NH, HD, MLP);

                if (teacache_thresh > 0.0f) {
                    [enc endEncoding];
                    id<MTLBlitCommandEncoder> blr = [cb blitCommandEncoder];
                    [blr copyFromBuffer:b_all sourceOffset:0 toBuffer:b_tea_res destinationOffset:0 size:img_byte_sz];
                    [blr endEncoding];
                    enc = [cb computeCommandEncoder];
                    struct { uint32_t M, H, hg, go, ut, gs; float al; } rgs = { N_img, D, 0u, 0u, 0u, 0u, -1.0f };
                    [enc setComputePipelineState:ctx.p_res_g];
                    [enc setBuffer:b_tea_res offset:0 atIndex:0]; [enc setBuffer:b_tea_snap offset:0 atIndex:1];
                    [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rgs length:sizeof(rgs) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(N_img * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    has_tea_res = true;
                }
            }

            MtlDiffCtx::PreQuantProj out_p = { &proj_out, b_vout, 0u };
            ctx.encode_adaln_linears(enc, b_all, 0u, nil, nil, b_mo, b_n,
                                     N_img, D, 1e-6f, false, false, false, true, true, 0u, D, 0u, &out_p, 1u);
            [enc endEncoding]; [cb commit];
            if (!ctx.wait_cb(cb, "flux3_step")) return 1;

            const float* vp = static_cast<const float*>([b_vout contents]);
            float dt = tn_v - tc_v;
            for (size_t i = 0; i < lat.size(); ++i) lat[i] += dt * vp[i];
        }
        tea_skips = tea.skipped;
        dit_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    }

    std::vector<float> out_rgb;
    double vae_dec_ms = 0.0;
    if (!run_mtl_flux2_vae_decode(ctx, vae_path, lat, H_img, W_img, out_rgb, vae_dec_ms)) return 1;
    bool ok = false;
    print_image_stats_and_save("flux3", mode.c_str(), qlabel, W_img, H_img, steps, dit_bytes,
                               te_ms, dit_load_ms, dit_ms, 0.0, vae_dec_ms,
                               out_rgb, out_path, psnr_ref, 0.0, ctx.has_m5_nax, ctx.force_nax_fp16, ok,
                               tea_skips, teacache_thresh, ctx.out_format);
    return ok ? 0 : 2;
}

/* ============================================================================
 * H. Pipeline 5: Ideogram 4 (34 Single Blocks D=4608, 18x256 HD=256 NAX FA,
 *    U8 FP8, Interleaved MRoPE rotate_half, Dual Cond/Uncond, 13-tap Qwen3-8B)
 * ============================================================================ */
struct MtlIdeo4Block {
    MtlLinear adaln, qkv, o, w1, w2, w3;
    id<MTLBuffer> an1 = nil, an2 = nil, fn1 = nil, fn2 = nil, nq = nil, nk = nil;
};

struct MtlIdeo4Net {
    MtlLinear input_proj, llm_cond_proj, t_in, t_out, adaln_proj, fin_adaln, fin_lin;
    id<MTLBuffer> llm_cond_norm = nil, img_ind = nil;
    std::vector<MtlIdeo4Block> layers;
    bool loaded = false;
};

static bool load_ideo4_net(id<MTLDevice> dev, const std::string& path, MtlIdeo4Net& net, size_t& tb, const std::string& rq) {
    SafetensorStore st;
    if (!st.index_path(path)) return false;
    const uint32_t D = 4608u, FFN = 12288u, AD = 512u, LLM_D = 53248u;
    load_mtl_linear(dev, st, "input_proj", D, 128u, net.input_proj, tb, rq);
    net.llm_cond_norm = load_vec_f32_mtl(dev, st, "llm_cond_norm.weight", tb);
    load_mtl_linear(dev, st, "llm_cond_proj", D, LLM_D, net.llm_cond_proj, tb, rq);
    load_mtl_linear(dev, st, "t_embedding.mlp_in", D, D, net.t_in, tb, rq);
    load_mtl_linear(dev, st, "t_embedding.mlp_out", D, D, net.t_out, tb, rq);
    load_mtl_linear(dev, st, "adaln_proj", AD, D, net.adaln_proj, tb, rq);
    net.img_ind = load_vec_f32_mtl(dev, st, "embed_image_indicator.weight", tb);
    load_mtl_linear(dev, st, "final_layer.adaln_modulation", D, AD, net.fin_adaln, tb, rq);
    load_mtl_linear(dev, st, "final_layer.linear", 128u, D, net.fin_lin, tb, rq);
    uint32_t nl = std::max(1u, count_indexed_blocks(st, "layers.", ".attention.qkv", 64u));
    net.layers.resize(nl);
    for (uint32_t i = 0; i < nl; ++i) {
        std::string bp = "layers." + std::to_string(i);
        load_mtl_linear(dev, st, bp + ".adaln_modulation", 4u * D, AD, net.layers[i].adaln, tb, rq);
        load_mtl_linear(dev, st, bp + ".attention.qkv", 3u * D, D, net.layers[i].qkv, tb, rq, false);
        load_mtl_linear(dev, st, bp + ".attention.o", D, D, net.layers[i].o, tb, rq, false);
        load_mtl_linear(dev, st, bp + ".feed_forward.w1", FFN, D, net.layers[i].w1, tb, rq, false);
        load_mtl_linear(dev, st, bp + ".feed_forward.w2", D, FFN, net.layers[i].w2, tb, rq, false);
        load_mtl_linear(dev, st, bp + ".feed_forward.w3", FFN, D, net.layers[i].w3, tb, rq, false);
        net.layers[i].an1 = load_vec_f32_mtl(dev, st, bp + ".attention_norm1.weight", tb);
        net.layers[i].an2 = load_vec_f32_mtl(dev, st, bp + ".attention_norm2.weight", tb);
        net.layers[i].fn1 = load_vec_f32_mtl(dev, st, bp + ".ffn_norm1.weight", tb);
        net.layers[i].fn2 = load_vec_f32_mtl(dev, st, bp + ".ffn_norm2.weight", tb);
        net.layers[i].nq  = load_vec_f32_mtl(dev, st, bp + ".attention.norm_q.weight", tb);
        net.layers[i].nk  = load_vec_f32_mtl(dev, st, bp + ".attention.norm_k.weight", tb);
    }
    net.loaded = true;
    return true;
}

static void build_ideo4_mrope(const std::vector<std::vector<float>>& pos3, std::vector<float>& cos_out, std::vector<float>& sin_out) {
    const uint32_t S = static_cast<uint32_t>(pos3.size()), half_d = 128u;
    const double base = 5000000.0;
    double inv_f[128];
    for (uint32_t i = 0; i < half_d; ++i) inv_f[i] = 1.0 / std::pow(base, static_cast<double>(2u * i) / 256.0);
    uint32_t sel[128];
    for (uint32_t i = 0; i < half_d; ++i) sel[i] = 0u;
    for (uint32_t i = 1u; i < 60u; i += 3u) sel[i] = 1u; /* mrope_section[1] = 20 */
    for (uint32_t i = 2u; i < 60u; i += 3u) sel[i] = 2u; /* mrope_section[2] = 20 */
    cos_out.resize(static_cast<size_t>(S) * half_d);
    sin_out.resize(static_cast<size_t>(S) * half_d);
    for (uint32_t s = 0; s < S; ++s) {
        for (uint32_t i = 0; i < half_d; ++i) {
            double ang = static_cast<double>(pos3[s][sel[i]]) * inv_f[i];
            cos_out[static_cast<size_t>(s) * half_d + i] = static_cast<float>(std::cos(ang));
            sin_out[static_cast<size_t>(s) * half_d + i] = static_cast<float>(std::sin(ang));
        }
    }
}

static int run_ideogram4_pipeline_mtl(
    MtlDiffCtx& ctx, const std::string& dit_path, const std::string& uncond_path,
    const std::string& te_path, const std::string& vae_path,
    const std::vector<int32_t>& tok_ids, uint32_t L_txt, uint32_t H_img, uint32_t W_img,
    uint32_t steps, float guidance, float teacache_thresh, uint64_t seed, const std::string& requant,
    const std::string& out_path, const std::string& psnr_ref)
{
    static const float kIdeoShift[128] = {
         0.01984364f,  0.10149707f,  0.29689495f,  0.27188619f, -0.21445648f, -0.15979549f,  0.05021099f, -0.15083604f,
        -0.15360136f, -0.20131799f,  0.01922352f,  0.06226260f,  0.10140969f, -0.06739428f,  0.37582610f, -0.23371200f,
         0.35164491f, -0.02590912f, -0.02719350f, -0.10833897f, -0.14768480f, -0.01130957f, -0.22983720f,  0.23526423f,
        -0.10893522f,  0.11957631f,  0.04047799f,  0.31345890f, -0.17225064f, -0.18646109f, -0.34691978f, -0.03571246f,
         0.02583857f,  0.10190072f,  0.28402294f,  0.26952152f, -0.21634675f, -0.17938656f,  0.04358909f, -0.15007621f,
        -0.15485020f, -0.18971131f,  0.02710861f,  0.05609494f,  0.10697846f, -0.06854968f,  0.38167698f, -0.24269937f,
         0.35705471f, -0.03063305f, -0.02946109f, -0.11244286f, -0.14336038f, -0.01362137f, -0.21863696f,  0.23228983f,
        -0.11739769f,  0.11693044f,  0.02563311f,  0.31356594f, -0.17420591f, -0.19006285f, -0.34905377f, -0.04025005f,
         0.01924137f,  0.07652984f,  0.29956080f,  0.26280570f, -0.22011674f, -0.12715361f,  0.04879879f, -0.14075719f,
        -0.15935895f, -0.21235840f,  0.01974813f,  0.05523547f,  0.10011992f, -0.06428964f,  0.37781868f, -0.21491644f,
         0.34254215f, -0.03153528f, -0.03100820f, -0.10761415f, -0.14730405f, -0.02475182f, -0.22855880f,  0.25150810f,
        -0.10445128f,  0.12446000f,  0.07062869f,  0.30880162f, -0.18016875f, -0.18869164f, -0.34533499f, -0.01291770f,
         0.02578168f,  0.07993659f,  0.28642181f,  0.26038408f, -0.22459419f, -0.14820155f,  0.04059549f, -0.14043529f,
        -0.16111187f, -0.20203050f,  0.02602069f,  0.04852717f,  0.10432153f, -0.06309942f,  0.38402443f, -0.22397003f,
         0.34814481f, -0.03774432f, -0.03381438f, -0.11245691f, -0.14128767f, -0.02853208f, -0.21752016f,  0.24872463f,
        -0.11399775f,  0.12226870f,  0.05620835f,  0.30917800f, -0.18065738f, -0.19401479f, -0.34495114f, -0.01760592f
    };
    static const float kIdeoScale[128] = {
        1.63933691f, 1.70204478f, 1.73642566f, 1.90004803f, 1.66753160f, 1.69059584f, 1.56853198f, 1.62314944f,
        1.89106626f, 1.58086668f, 1.60822129f, 1.60962993f, 1.63322129f, 1.56074359f, 1.73419528f, 1.79192650f,
        1.64040632f, 1.66802808f, 1.60390303f, 1.75480492f, 1.63187587f, 1.64334594f, 1.61722884f, 1.60146046f,
        1.63459219f, 1.55291476f, 1.68771497f, 1.68415657f, 1.78966054f, 1.66631641f, 1.65626686f, 1.65976433f,
        1.63487607f, 1.69513249f, 1.72933756f, 1.91310663f, 1.67035057f, 1.72286863f, 1.56719251f, 1.61934825f,
        1.88628859f, 1.56911539f, 1.59455129f, 1.60829869f, 1.62470611f, 1.56052853f, 1.73677003f, 1.77563606f,
        1.63732541f, 1.66370527f, 1.59508952f, 1.75153949f, 1.63029275f, 1.64517667f, 1.61659342f, 1.59722044f,
        1.64103121f, 1.54085310f, 1.68610394f, 1.67772755f, 1.78998563f, 1.66621713f, 1.65458955f, 1.66041308f,
        1.64710857f, 1.68163503f, 1.74000294f, 1.92784786f, 1.67411194f, 1.67395548f, 1.57406532f, 1.62199356f,
        1.87618195f, 1.55843750f, 1.57438785f, 1.61711053f, 1.63094305f, 1.55644029f, 1.73124302f, 1.80666627f,
        1.64636210f, 1.65932006f, 1.60816188f, 1.75682671f, 1.64695873f, 1.63121722f, 1.61380832f, 1.60478651f,
        1.63396035f, 1.53505068f, 1.65534289f, 1.67132281f, 1.80317197f, 1.67673140f, 1.65700938f, 1.68426259f,
        1.65339716f, 1.67540638f, 1.73298504f, 1.94067348f, 1.67893609f, 1.70635117f, 1.57309060f, 1.61928553f,
        1.87148809f, 1.56244866f, 1.56697152f, 1.61584394f, 1.62759496f, 1.55480378f, 1.73484107f, 1.79055143f,
        1.64688773f, 1.66121492f, 1.60135887f, 1.75254572f, 1.64798332f, 1.62989921f, 1.61381592f, 1.60792883f,
        1.63939668f, 1.53075757f, 1.65371318f, 1.66801185f, 1.80029087f, 1.67591476f, 1.65655173f, 1.68533454f
    };

    const uint32_t D = 4608u, NH = 18u, HD = 256u, FFN = 12288u, AD = 512u, LLM_D = 53248u;
    const uint32_t Hp = H_img / 16u, Wp = W_img / 16u, N_img = Hp * Wp;
    const uint32_t S_cond = L_txt + N_img;

    /* 13-tap Qwen3-8B TE (interleaved [S, 4096, 13] -> 53248, U8 FP8 weights!) */
    MtlCausalTeCfg te_cfg;
    te_cfg.H = 4096u; te_cfg.I = 12288u; te_cfg.QH = 32u; te_cfg.KVH = 8u; te_cfg.HD = 128u; te_cfg.L = 36u;
    te_cfg.rope_theta = 5000000.0f;
    te_cfg.interleave_taps = true;
    te_cfg.tap_layers = { 0u, 3u, 6u, 9u, 12u, 15u, 18u, 21u, 24u, 27u, 30u, 33u, 35u };
    id<MTLBuffer> b_llm_feat = ctx.alloc_f32(static_cast<size_t>(L_txt) * LLM_D);
    uint32_t te_dim = LLM_D;
    double te_ms = 0.0;
    if (!run_causal_decoder_te_mtl(ctx, te_path, te_cfg, tok_ids, L_txt, b_llm_feat, te_dim, te_ms)) return 1;

    DetRng rng(seed);
    std::vector<float> z(static_cast<size_t>(N_img) * 128u);
    rng.fill_randn(z.data(), z.size());

    double dit_load_ms = 0.0, dit_ms = 0.0;
    size_t dit_bytes = 0;
    uint32_t tea_skips = 0u;
    const char* qlabel = "FP8_E4M3";

    @autoreleasepool {
        auto tl0 = std::chrono::steady_clock::now();
        MtlIdeo4Net cond_net, uncond_net;
        if (!load_ideo4_net(ctx.dev, dit_path, cond_net, dit_bytes, requant)) return 1;
        bool use_uncond = false;
        if (guidance != 1.0f && !uncond_path.empty()) {
            struct stat ust{};
            if (stat(uncond_path.c_str(), &ust) == 0) {
                use_uncond = load_ideo4_net(ctx.dev, uncond_path, uncond_net, dit_bytes, requant);
            }
        }
        dit_load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
        qlabel = weight_kind_str(cond_net.layers[0].qkv.kind, cond_net.layers[0].qkv.bits);

        /* Interleaved MRoPE position_ids: text=(i,i,i), image=(65536, y+65536, x+65536) */
        std::vector<std::vector<float>> pos_cond(S_cond, std::vector<float>(3, 0.0f));
        std::vector<std::vector<float>> pos_uncond(N_img, std::vector<float>(3, 0.0f));
        for (uint32_t i = 0; i < L_txt; ++i) pos_cond[i] = { static_cast<float>(i), static_cast<float>(i), static_cast<float>(i) };
        for (uint32_t y = 0; y < Hp; ++y)
            for (uint32_t x = 0; x < Wp; ++x) {
                std::vector<float> p = { 65536.0f, static_cast<float>(y + 65536u), static_cast<float>(x + 65536u) };
                pos_cond[L_txt + y * Wp + x] = p;
                pos_uncond[y * Wp + x] = p;
            }
        std::vector<float> cc, cs, uc, us;
        build_ideo4_mrope(pos_cond, cc, cs);
        build_ideo4_mrope(pos_uncond, uc, us);
        id<MTLBuffer> b_cc = [ctx.dev newBufferWithBytes:cc.data() length:cc.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_cs = [ctx.dev newBufferWithBytes:cs.data() length:cs.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_uc = [ctx.dev newBufferWithBytes:uc.data() length:uc.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_us = [ctx.dev newBufferWithBytes:us.data() length:us.size() * 4 options:MTLResourceStorageModeShared];

        std::vector<int32_t> ind_cond(S_cond, 0), ind_uncond(N_img, 1);
        for (uint32_t i = L_txt; i < S_cond; ++i) ind_cond[i] = 1;
        id<MTLBuffer> b_ind_c = [ctx.dev newBufferWithBytes:ind_cond.data() length:S_cond * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ind_u = [ctx.dev newBufferWithBytes:ind_uncond.data() length:N_img * 4 options:MTLResourceStorageModeShared];

        /* Ideogram 4 LogitNormal resolution-shifted schedule */
        double mean_ln = 0.0 + 0.5 * std::log(static_cast<double>(H_img) * W_img / (512.0 * 512.0));
        double std_ln = 1.75;
        double t_min = 1.0 / (1.0 + std::exp(9.0)), t_max = 1.0 / (1.0 + std::exp(-7.5));
        auto sched_fn = [&](double u) -> float {
            double z0 = (u <= 0.0) ? -1e9 : ((u >= 1.0) ? 1e9 : host_norm_inv_cdf(u));
            double y = mean_ln + std_ln * z0;
            double sh = 1.0 - (1.0 / (1.0 + std::exp(-y)));
            return static_cast<float>(std::max(t_min, std::min(t_max, sh)));
        };
        std::vector<float> t_vals(steps), s_vals(steps);
        for (uint32_t i = 0; i < steps; ++i) {
            double u0 = static_cast<double>(i) / static_cast<double>(steps);
            double u1 = static_cast<double>(i + 1u) / static_cast<double>(steps);
            s_vals[i] = sched_fn(u0);
            t_vals[i] = sched_fn(u1);
        }

        id<MTLBuffer> b_z   = ctx.alloc_f32(static_cast<size_t>(N_img) * 128u);
        id<MTLBuffer> b_llmn = ctx.alloc_f32(static_cast<size_t>(L_txt) * LLM_D);
        id<MTLBuffer> b_h   = ctx.alloc_f32(static_cast<size_t>(S_cond) * D);
        id<MTLBuffer> b_n   = ctx.alloc_f32(static_cast<size_t>(S_cond) * D);
        id<MTLBuffer> b_qkv = ctx.alloc_f32(static_cast<size_t>(S_cond) * 3u * D);
        id<MTLBuffer> b_q   = ctx.alloc_f32(static_cast<size_t>(S_cond) * D);
        id<MTLBuffer> b_k   = ctx.alloc_f32(static_cast<size_t>(S_cond) * D);
        id<MTLBuffer> b_v   = ctx.alloc_f32(static_cast<size_t>(S_cond) * D);
        id<MTLBuffer> b_att = ctx.alloc_f32(static_cast<size_t>(S_cond) * D);
        id<MTLBuffer> b_o   = ctx.alloc_f32(static_cast<size_t>(S_cond) * D);
        id<MTLBuffer> b_w1  = ctx.alloc_f32(static_cast<size_t>(S_cond) * FFN);
        id<MTLBuffer> b_w3  = ctx.alloc_f32(static_cast<size_t>(S_cond) * FFN);
        id<MTLBuffer> b_mod = ctx.alloc_f32(4u * D);
        id<MTLBuffer> b_fmod = ctx.alloc_f32(2u * D);
        std::memset([b_fmod contents], 0, static_cast<size_t>(2u * D) * 4u);
        id<MTLBuffer> b_tsin = ctx.alloc_f32(D), b_t1 = ctx.alloc_f32(D), b_t2 = ctx.alloc_f32(D);
        id<MTLBuffer> b_ad = ctx.alloc_f32(AD), b_ads = ctx.alloc_f32(AD);
        id<MTLBuffer> b_vpos = ctx.alloc_f32(static_cast<size_t>(N_img) * 128u);
        id<MTLBuffer> b_vneg = ctx.alloc_f32(static_cast<size_t>(N_img) * 128u);
        id<MTLBuffer> b_tea_snap_c = (teacache_thresh > 0.0f) ? ctx.alloc_f32(static_cast<size_t>(N_img) * D) : nil;
        id<MTLBuffer> b_tea_res_c  = (teacache_thresh > 0.0f) ? ctx.alloc_f32(static_cast<size_t>(N_img) * D) : nil;
        id<MTLBuffer> b_tea_snap_u = (teacache_thresh > 0.0f && use_uncond) ? ctx.alloc_f32(static_cast<size_t>(N_img) * D) : nil;
        id<MTLBuffer> b_tea_res_u  = (teacache_thresh > 0.0f && use_uncond) ? ctx.alloc_f32(static_cast<size_t>(N_img) * D) : nil;
        DiffTeaCache tea;
        tea.reset(teacache_thresh, steps);
        bool has_tea_res_c = false, has_tea_res_u = false;

        auto run_pass = [&](const MtlIdeo4Net& net, bool is_cond, uint32_t st_i, float t_val,
                            id<MTLBuffer> b_vout, id<MTLBuffer> b_tea_snap, id<MTLBuffer> b_tea_res,
                            bool& has_tea_res, bool& skip_step_io) -> bool {
            uint32_t S = is_cond ? S_cond : N_img;
            uint32_t img_off_tok = is_cond ? L_txt : 0u;
            size_t img_off_b = static_cast<size_t>(img_off_tok) * D * 4;
            size_t img_byte_sz = static_cast<size_t>(N_img) * D * 4;
            host_timestep_sinusoidal(t_val * 10000.0f, D, static_cast<float*>([b_tsin contents]), true, true);

            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            /* t_embedding -> silu -> adaln_proj -> silu */
            ctx.encode_linear(enc, net.t_in, b_tsin, 0, b_t1, 0, 1u);
            struct { uint32_t n, k; } uad = { D, 0u }, uaa = { AD, 0u };
            [enc setComputePipelineState:ctx.p_uact]; [enc setBuffer:b_t1 offset:0 atIndex:0]; [enc setBytes:&uad length:sizeof(uad) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ctx.encode_linear(enc, net.t_out, b_t1, 0, b_t2, 0, 1u);
            ctx.encode_linear(enc, net.adaln_proj, b_t2, 0, b_ad, 0, 1u);
            [enc setComputePipelineState:ctx.p_uact]; [enc setBuffer:b_ad offset:0 atIndex:0]; [enc setBytes:&uaa length:sizeof(uaa) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(AD, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            if (is_cond) {
                struct { uint32_t M, H; float eps; uint32_t hw; } rpl = { L_txt, LLM_D, 1e-6f, 1u };
                [enc setComputePipelineState:ctx.p_rms];
                [enc setBuffer:b_llm_feat offset:0 atIndex:0]; [enc setBuffer:net.llm_cond_norm offset:0 atIndex:1]; [enc setBuffer:b_llmn offset:0 atIndex:2];
                [enc setBytes:&rpl length:sizeof(rpl) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(L_txt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                ctx.encode_linear(enc, net.llm_cond_proj, b_llmn, 0, b_h, 0, L_txt);
            }
            ctx.encode_linear(enc, net.input_proj, b_z, 0, b_h, img_off_b, N_img);

            /* Add embed_image_indicator[(indicator == 2)] */
            struct { uint32_t M, H, mode; } arp = { S, D, 2u };
            [enc setComputePipelineState:ctx.p_add_row];
            [enc setBuffer:b_h offset:0 atIndex:0]; [enc setBuffer:net.img_ind offset:0 atIndex:1];
            [enc setBuffer:(is_cond ? b_ind_c : b_ind_u) offset:0 atIndex:2]; [enc setBytes:&arp length:sizeof(arp) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(S * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            bool skip_blocks = false;
            if (teacache_thresh > 0.0f && !net.layers.empty()) {
                if (is_cond) {
                    ctx.encode_linear(enc, net.layers[0].adaln, b_ad, 0, b_mod, 0, 1u);
                    struct { uint32_t M, H; float eps; uint32_t hw, hs, hsh, so, sho, ms; }
                        rmp = { N_img, D, 1e-5f, 1u, 1u, 0u, 0u, 0u, 0u };
                    [enc setComputePipelineState:ctx.p_rms_mod];
                    [enc setBuffer:b_h offset:img_off_b atIndex:0]; [enc setBuffer:net.layers[0].an1 offset:0 atIndex:1];
                    [enc setBuffer:b_mod offset:0 atIndex:2]; [enc setBuffer:b_n offset:0 atIndex:3]; [enc setBytes:&rmp length:sizeof(rmp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(N_img, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding]; [cb commit];
                    if (!ctx.wait_cb(cb, "ideo4_teacache")) return false;
                    skip_step_io = tea.should_skip(st_i, static_cast<const float*>([b_n contents]), static_cast<size_t>(N_img) * D);
                    skip_blocks = skip_step_io && has_tea_res;
                    cb = [ctx.queue commandBuffer];
                    enc = [cb computeCommandEncoder];
                } else {
                    skip_blocks = skip_step_io && has_tea_res;
                }
            }

            id<MTLBuffer> cur_c = is_cond ? b_cc : b_uc;
            id<MTLBuffer> cur_s = is_cond ? b_cs : b_us;

            if (skip_blocks) {
                struct { uint32_t M, H, hg, go, ut, gs; float al; } rgt = { N_img, D, 0u, 0u, 0u, 0u, 1.0f };
                [enc setComputePipelineState:ctx.p_res_g];
                [enc setBuffer:b_h offset:img_off_b atIndex:0]; [enc setBuffer:b_tea_res offset:0 atIndex:1];
                [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rgt length:sizeof(rgt) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(N_img * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                if (teacache_thresh > 0.0f) {
                    [enc endEncoding];
                    id<MTLBlitCommandEncoder> bls = [cb blitCommandEncoder];
                    [bls copyFromBuffer:b_h sourceOffset:img_off_b toBuffer:b_tea_snap destinationOffset:0 size:img_byte_sz];
                    [bls endEncoding];
                    enc = [cb computeCommandEncoder];
                }

                for (size_t bi = 0; bi < net.layers.size(); ++bi) {
                    const auto& b = net.layers[bi];
                    ctx.encode_linear(enc, b.adaln, b_ad, 0, b_mod, 0, 1u);

                    /* Fused RMSNorm+AdaLN -> QKV [S, 3*D] -> slice Q/K/V -> head RMSNorm -> rotate_half MRoPE -> HD=256 NAX FA! */
                    MtlDiffCtx::PreQuantProj qkv_p = { &b.qkv, b_qkv, 0u };
                    ctx.encode_adaln_linears(enc, b_h, 0u, b.an1, nil, b_mod, b_n,
                                             S, D, 1e-5f, true, true, false, true, false, 0u, 0u, 0u, &qkv_p, 1u);
                    struct { uint32_t M, ss, co, dc; }
                        slq = { S, 3u * D, 0u, D }, slk = { S, 3u * D, D, D }, slv = { S, 3u * D, 2u * D, D };
                    [enc setComputePipelineState:ctx.p_slice];
                    [enc setBuffer:b_qkv offset:0 atIndex:0]; [enc setBuffer:b_q offset:0 atIndex:1]; [enc setBytes:&slq length:sizeof(slq) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(S * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setBuffer:b_k offset:0 atIndex:1]; [enc setBytes:&slk length:sizeof(slk) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(S * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setBuffer:b_v offset:0 atIndex:1]; [enc setBytes:&slv length:sizeof(slv) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(S * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    struct { uint32_t M, nh, hd; float eps; } hr = { S, NH, HD, 1e-5f };
                    [enc setComputePipelineState:ctx.p_hrms];
                    [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b.nq offset:0 atIndex:1]; [enc setBytes:&hr length:sizeof(hr) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(NH, S, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [enc setBuffer:b_k offset:0 atIndex:0]; [enc setBuffer:b.nk offset:0 atIndex:1]; [enc setBytes:&hr length:sizeof(hr) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(NH, S, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    struct { uint32_t S, nh, hd, ft; } rhp = { S, NH, HD, 0u };
                    [enc setComputePipelineState:ctx.p_rhalf];
                    [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:cur_c offset:0 atIndex:1]; [enc setBuffer:cur_s offset:0 atIndex:2]; [enc setBytes:&rhp length:sizeof(rhp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(NH, S, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [enc setBuffer:b_k offset:0 atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(NH, S, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                    ctx.encode_sdpa(enc, b_q, 0, b_k, 0, b_v, 0, nil, b_att, S, S, S, NH, NH, HD, 1.0f / std::sqrt(256.0f), 0u, 0u);
                    ctx.encode_linear(enc, b.o, b_att, 0, b_o, 0, S);

                    struct { uint32_t M, H; float eps; uint32_t hw; } rp = { S, D, 1e-5f, 1u };
                    [enc setComputePipelineState:ctx.p_rms];
                    [enc setBuffer:b_o offset:0 atIndex:0]; [enc setBuffer:b.an2 offset:0 atIndex:1]; [enc setBuffer:b_n offset:0 atIndex:2]; [enc setBytes:&rp length:sizeof(rp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(S, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    struct { uint32_t M, H, hg, go, ut, gs; float al; }
                        rg1 = { S, D, 1u, D, 1u, 0u, 1.0f }, rg2 = { S, D, 1u, 3u * D, 1u, 0u, 1.0f };
                    [enc setComputePipelineState:ctx.p_res_g];
                    [enc setBuffer:b_h offset:0 atIndex:0]; [enc setBuffer:b_n offset:0 atIndex:1]; [enc setBuffer:b_mod offset:0 atIndex:2]; [enc setBytes:&rg1 length:sizeof(rg1) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(S * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    MtlDiffCtx::PreQuantProj ff_p[2] = { { &b.w1, b_w1, 0u }, { &b.w3, b_w3, 0u } };
                    ctx.encode_adaln_linears(enc, b_h, 0u, b.fn1, nil, b_mod, b_n,
                                             S, D, 1e-5f, true, true, false, true, false, 2u * D, 0u, 0u, ff_p, 2u);
                    struct { uint32_t n, k; } ap = { S * FFN, 0u };
                    [enc setComputePipelineState:ctx.p_act_pair];
                    [enc setBuffer:b_w1 offset:0 atIndex:0]; [enc setBuffer:b_w3 offset:0 atIndex:1]; [enc setBuffer:b_w1 offset:0 atIndex:2]; [enc setBytes:&ap length:sizeof(ap) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(S * FFN, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    ctx.encode_linear(enc, b.w2, b_w1, 0, b_o, 0, S);

                    [enc setComputePipelineState:ctx.p_rms];
                    [enc setBuffer:b_o offset:0 atIndex:0]; [enc setBuffer:b.fn2 offset:0 atIndex:1]; [enc setBuffer:b_n offset:0 atIndex:2]; [enc setBytes:&rp length:sizeof(rp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(S, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setComputePipelineState:ctx.p_res_g];
                    [enc setBuffer:b_h offset:0 atIndex:0]; [enc setBuffer:b_n offset:0 atIndex:1]; [enc setBuffer:b_mod offset:0 atIndex:2]; [enc setBytes:&rg2 length:sizeof(rg2) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(S * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                if (teacache_thresh > 0.0f) {
                    [enc endEncoding];
                    id<MTLBlitCommandEncoder> blr = [cb blitCommandEncoder];
                    [blr copyFromBuffer:b_h sourceOffset:img_off_b toBuffer:b_tea_res destinationOffset:0 size:img_byte_sz];
                    [blr endEncoding];
                    enc = [cb computeCommandEncoder];
                    struct { uint32_t M, H, hg, go, ut, gs; float al; } rgs = { N_img, D, 0u, 0u, 0u, 0u, -1.0f };
                    [enc setComputePipelineState:ctx.p_res_g];
                    [enc setBuffer:b_tea_res offset:0 atIndex:0]; [enc setBuffer:b_tea_snap offset:0 atIndex:1];
                    [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rgs length:sizeof(rgs) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(N_img * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    has_tea_res = true;
                }
            }

            /* FinalLayer: norm_final (no-affine LN 1e-6) * (1 + final_layer.adaln_modulation(silu(adaln_input))) */
            [enc endEncoding];
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            [bl copyFromBuffer:b_ad sourceOffset:0 toBuffer:b_ads destinationOffset:0 size:AD * 4];
            [bl endEncoding];
            enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:ctx.p_uact]; [enc setBuffer:b_ads offset:0 atIndex:0]; [enc setBytes:&uaa length:sizeof(uaa) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(AD, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ctx.encode_linear(enc, net.fin_adaln, b_ads, 0, b_fmod, 0, 1u);
            MtlDiffCtx::PreQuantProj fin_p = { &net.fin_lin, b_vout, 0u };
            ctx.encode_adaln_linears(enc, b_h, img_off_b, nil, nil, b_fmod, b_n,
                                     N_img, D, 1e-6f, false, false, false, true, false, 0u, D, 0u, &fin_p, 1u);
            [enc endEncoding];
            [cb commit];
            return ctx.wait_cb(cb, is_cond ? "ideo4_cond" : "ideo4_uncond");
        };

        auto td0 = std::chrono::steady_clock::now();
        for (uint32_t st_i = 0; st_i < steps; ++st_i) {
            uint32_t si = steps - 1u - st_i;
            float tv = t_vals[si], sv = s_vals[si];
            std::memcpy([b_z contents], z.data(), z.size() * 4);
            bool skip_step = false;
            if (!run_pass(cond_net, true, st_i, tv, b_vpos, b_tea_snap_c, b_tea_res_c, has_tea_res_c, skip_step)) return 1;
            const float* vp = static_cast<const float*>([b_vpos contents]);
            float dt = sv - tv;
            if (use_uncond) {
                if (!run_pass(uncond_net, false, st_i, tv, b_vneg, b_tea_snap_u, b_tea_res_u, has_tea_res_u, skip_step)) return 1;
                const float* vn = static_cast<const float*>([b_vneg contents]);
                float g = (guidance > 0.0f) ? guidance : 7.0f;
                for (size_t i = 0; i < z.size(); ++i) z[i] += dt * (g * vp[i] + (1.0f - g) * vn[i]);
            } else {
                for (size_t i = 0; i < z.size(); ++i) z[i] += dt * vp[i];
            }
        }
        tea_skips = tea.skipped;
        dit_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    }

    /* Ideogram 4 custom latent norm & (gh, gw, 2, 2, 32) unpack -> Flux2VAE decode (bypassing BN) */
    uint32_t h = H_img / 8u, w = W_img / 8u;
    std::vector<float> z32(static_cast<size_t>(32u) * h * w);
    for (uint32_t py = 0; py < Hp; ++py)
        for (uint32_t px = 0; px < Wp; ++px) {
            const float* src = z.data() + static_cast<size_t>(py * Wp + px) * 128u;
            for (uint32_t dy = 0; dy < 2u; ++dy)
                for (uint32_t dx = 0; dx < 2u; ++dx)
                    for (uint32_t c = 0; c < 32u; ++c) {
                        uint32_t c128 = (dy * 2u + dx) * 32u + c;
                        z32[(static_cast<size_t>(c) * h + (py * 2u + dy)) * w + (px * 2u + dx)] = src[c128] * kIdeoScale[c128] + kIdeoShift[c128];
                    }
        }
    std::vector<float> out_rgb;
    double vae_dec_ms = 0.0;
    if (!run_mtl_flux2_vae_decode(ctx, vae_path, z, H_img, W_img, out_rgb, vae_dec_ms, z32.data())) return 1;
    bool ok = false;
    print_image_stats_and_save("ideogram4", "txt2img", qlabel, W_img, H_img, steps, dit_bytes,
                               te_ms, dit_load_ms, dit_ms, 0.0, vae_dec_ms,
                               out_rgb, out_path, psnr_ref, 0.0, ctx.has_m5_nax, ctx.force_nax_fp16, ok,
                               tea_skips, teacache_thresh, ctx.out_format);
    return ok ? 0 : 2;
}

/* ============================================================================
 * I. Pipeline 6: Qwen-Image / Qwen-Image-Edit (60 Double Blocks + Centered 3D
 *    RoPE + Norm-Preserving CFG + Qwen2.5-VL TE + WanVAE3D T=1)
 * ============================================================================ */
struct MtlQwenImgBlock {
    MtlLinear img_mod, txt_mod, to_q, to_k, to_v, to_out, add_q, add_k, add_v, to_add_out;
    MtlLinear iff_in, iff_out, tff_in, tff_out;
    id<MTLBuffer> nq = nil, nk = nil, naq = nil, nak = nil;
};

static int run_qwen_image_pipeline_mtl(
    MtlDiffCtx& ctx, const std::string& mode, const std::string& dit_path,
    const std::string& te_path, const std::string& vae_path,
    const std::vector<int32_t>& tok_ids, const std::vector<int32_t>& cli_neg_ids,
    uint32_t L_txt, uint32_t H_img, uint32_t W_img,
    uint32_t steps, float guidance, float teacache_thresh, uint64_t seed, const std::string& requant,
    const std::string& ref_in, const std::string& out_path, const std::string& psnr_ref)
{
    const uint32_t D = 3072u, NH = 24u, HD = 128u, FFN = 12288u, TXT_D = 3584u;
    const uint32_t H_lat = H_img / 8u, W_lat = W_img / 8u, Hp = H_lat / 2u, Wp = W_lat / 2u;
    const uint32_t N_img = Hp * Wp, S_tot = L_txt + N_img;

    double vae_enc_ms = 0.0;
    std::vector<float> ref_lat_c16;
    if (mode == "edit") {
        std::vector<float> ref_rgb(static_cast<size_t>(H_img * W_img) * 3u, 0.5f);
        if (!ref_in.empty()) {
            FILE* rf = std::fopen(ref_in.c_str(), "rb");
            if (rf) { (void)std::fread(ref_rgb.data(), 4, ref_rgb.size(), rf); std::fclose(rf); }
        }
        if (!run_mtl_wan_vae3d_encode(ctx, vae_path, ref_rgb, H_img, W_img, ref_lat_c16, vae_enc_ms)) return 1;
    }

    /* Qwen2.5-VL-7B TE (28L, H=3584, I=18944, QH=28, KVH=4, QKV bias, prefix encoder., final norm) */
    MtlCausalTeCfg te_cfg;
    te_cfg.V = 152064u; te_cfg.H = TXT_D; te_cfg.I = 18944u; te_cfg.QH = 28u; te_cfg.KVH = 4u; te_cfg.HD = 128u; te_cfg.L = 28u;
    te_cfg.rope_theta = 1000000.0f; te_cfg.rms_eps = 1e-6f; te_cfg.apply_final_norm = true;
    id<MTLBuffer> b_txt_pos = ctx.alloc_f32(static_cast<size_t>(L_txt) * TXT_D);
    id<MTLBuffer> b_txt_neg = ctx.alloc_f32(static_cast<size_t>(L_txt) * TXT_D);
    uint32_t te_dim = TXT_D;
    double te_ms = 0.0, te_neg_ms = 0.0;
    if (!run_causal_decoder_te_mtl(ctx, te_path, te_cfg, tok_ids, L_txt, b_txt_pos, te_dim, te_ms)) return 1;
    const bool use_cfg = (guidance > 1.0f);
    if (use_cfg) {
        std::vector<int32_t> neg_ids = cli_neg_ids.empty()
            ? std::vector<int32_t>{ 151644, 872, 198, 220, 151645, 198, 151644, 77091, 198 }
            : cli_neg_ids;
        if (!run_causal_decoder_te_mtl(ctx, te_path, te_cfg, neg_ids, L_txt, b_txt_neg, te_dim, te_neg_ms)) return 1;
        te_ms += te_neg_ms;
    }

    DetRng rng(seed);
    std::vector<float> lat_n64(static_cast<size_t>(N_img) * 64u);
    rng.fill_randn(lat_n64.data(), lat_n64.size());

    double dit_load_ms = 0.0, dit_ms = 0.0;
    size_t dit_bytes = 0;
    uint32_t tea_skips = 0u;
    const char* qlabel = "MFLUX-Q8";

    @autoreleasepool {
        auto tl0 = std::chrono::steady_clock::now();
        SafetensorStore st;
        if (!st.index_path(dit_path)) return 1;
        MtlLinear img_in, txt_in, t1, t2, norm_out_lin, proj_out;
        id<MTLBuffer> txt_norm = load_vec_f32_mtl(ctx.dev, st, "txt_norm.weight", dit_bytes);
        load_mtl_linear(ctx.dev, st, "img_in", D, 64u, img_in, dit_bytes, requant);
        load_mtl_linear(ctx.dev, st, "txt_in", D, TXT_D, txt_in, dit_bytes, requant);
        load_mtl_linear(ctx.dev, st, "time_text_embed.timestep_embedder.linear_1", D, 256u, t1, dit_bytes, "none");
        load_mtl_linear(ctx.dev, st, "time_text_embed.timestep_embedder.linear_2", D, D, t2, dit_bytes, "none");
        load_mtl_linear(ctx.dev, st, "norm_out.linear", 2u * D, D, norm_out_lin, dit_bytes, "none");
        load_mtl_linear(ctx.dev, st, "proj_out", 64u, D, proj_out, dit_bytes, "none");

        uint32_t n_blks = std::max(1u, count_indexed_blocks(st, "transformer_blocks.", ".attn.to_q", 80u));
        std::vector<MtlQwenImgBlock> blks(n_blks);
        for (uint32_t i = 0; i < n_blks; ++i) {
            std::string bp = "transformer_blocks." + std::to_string(i);
            load_mtl_linear_alias(ctx.dev, st, bp + ".img_mod_linear", bp + ".img_mod.1", 6u * D, D, blks[i].img_mod, dit_bytes, requant);
            load_mtl_linear_alias(ctx.dev, st, bp + ".txt_mod_linear", bp + ".txt_mod.1", 6u * D, D, blks[i].txt_mod, dit_bytes, requant);
            load_mtl_linear(ctx.dev, st, bp + ".attn.to_q", D, D, blks[i].to_q, dit_bytes, requant);
            load_mtl_linear(ctx.dev, st, bp + ".attn.to_k", D, D, blks[i].to_k, dit_bytes, requant);
            load_mtl_linear(ctx.dev, st, bp + ".attn.to_v", D, D, blks[i].to_v, dit_bytes, requant);
            load_mtl_linear_alias(ctx.dev, st, bp + ".attn.attn_to_out.0", bp + ".attn.to_out.0", D, D, blks[i].to_out, dit_bytes, requant);
            load_mtl_linear(ctx.dev, st, bp + ".attn.add_q_proj", D, D, blks[i].add_q, dit_bytes, requant);
            load_mtl_linear(ctx.dev, st, bp + ".attn.add_k_proj", D, D, blks[i].add_k, dit_bytes, requant);
            load_mtl_linear(ctx.dev, st, bp + ".attn.add_v_proj", D, D, blks[i].add_v, dit_bytes, requant);
            load_mtl_linear(ctx.dev, st, bp + ".attn.to_add_out", D, D, blks[i].to_add_out, dit_bytes, requant);
            blks[i].nq  = load_vec_f32_mtl(ctx.dev, st, bp + ".attn.norm_q.weight", dit_bytes);
            blks[i].nk  = load_vec_f32_mtl(ctx.dev, st, bp + ".attn.norm_k.weight", dit_bytes);
            blks[i].naq = load_vec_f32_mtl(ctx.dev, st, bp + ".attn.norm_added_q.weight", dit_bytes);
            blks[i].nak = load_vec_f32_mtl(ctx.dev, st, bp + ".attn.norm_added_k.weight", dit_bytes);
            load_mtl_linear_alias(ctx.dev, st, bp + ".img_ff.mlp_in",  bp + ".img_mlp.net.0.proj", FFN, D, blks[i].iff_in,  dit_bytes, requant);
            load_mtl_linear_alias(ctx.dev, st, bp + ".img_ff.mlp_out", bp + ".img_mlp.net.2",      D, FFN, blks[i].iff_out, dit_bytes, requant);
            load_mtl_linear_alias(ctx.dev, st, bp + ".txt_ff.mlp_in",  bp + ".txt_mlp.net.0.proj", FFN, D, blks[i].tff_in,  dit_bytes, requant);
            load_mtl_linear_alias(ctx.dev, st, bp + ".txt_ff.mlp_out", bp + ".txt_mlp.net.2",      D, FFN, blks[i].tff_out, dit_bytes, requant);
        }
        dit_load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
        qlabel = weight_kind_str(blks[0].iff_in.kind, blks[0].iff_in.bits);

        /* Centered 3D RoPE [16,56,56], theta=10000: txt FIRST at max(Hp/2,Wp/2)+l; img centered [-(H-H/2)..H/2-1]! */
        int32_t max_vid = static_cast<int32_t>(std::max(Hp / 2u, Wp / 2u));
        int32_t y_start = -static_cast<int32_t>(Hp - Hp / 2u);
        int32_t x_start = -static_cast<int32_t>(Wp - Wp / 2u);
        std::vector<std::vector<float>> coords(S_tot, std::vector<float>(3, 0.0f));
        for (uint32_t l = 0; l < L_txt; ++l) {
            float tp = static_cast<float>(max_vid + static_cast<int32_t>(l));
            coords[l] = { tp, tp, tp };
        }
        for (uint32_t y = 0; y < Hp; ++y)
            for (uint32_t x = 0; x < Wp; ++x)
                coords[L_txt + y * Wp + x] = { 0.0f, static_cast<float>(y_start + static_cast<int32_t>(y)), static_cast<float>(x_start + static_cast<int32_t>(x)) };
        std::vector<float> h_cos, h_sin;
        host_build_nd_rope(coords, { 16u, 56u, 56u }, 10000.0, h_cos, h_sin);
        id<MTLBuffer> b_cos = [ctx.dev newBufferWithBytes:h_cos.data() length:h_cos.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_sin = [ctx.dev newBufferWithBytes:h_sin.data() length:h_sin.size() * 4 options:MTLResourceStorageModeShared];

        /* Adaptive Batched B=2 CFG (uncond=batch 0, cond=batch 1) + 48 MiB SLC-Fit FFN Protection */
        const uint32_t B_cfg = use_cfg ? 2u : 1u;
        const uint32_t N_img_b = B_cfg * N_img;
        const uint32_t L_txt_b = B_cfg * L_txt;
        const uint32_t S_tot_b = B_cfg * S_tot;
        const bool ffn_slc_fit = !use_cfg || (static_cast<uint64_t>(N_img_b) * FFN * 4ULL <= (48ULL << 20));
        const bool tff_slc_fit = !use_cfg || (static_cast<uint64_t>(L_txt_b) * FFN * 4ULL <= (48ULL << 20));
        id<MTLBuffer> b_cos_t = nil, b_sin_t = nil, b_cos_i = nil, b_sin_i = nil;
        if (use_cfg) {
            const uint32_t hd2 = HD >> 1u;
            std::vector<float> ct(static_cast<size_t>(L_txt_b) * hd2), st_r(static_cast<size_t>(L_txt_b) * hd2);
            std::vector<float> ci(static_cast<size_t>(N_img_b) * hd2), si_r(static_cast<size_t>(N_img_b) * hd2);
            for (uint32_t bi = 0u; bi < B_cfg; ++bi) {
                std::memcpy(ct.data() + static_cast<size_t>(bi) * L_txt * hd2, h_cos.data(), static_cast<size_t>(L_txt) * hd2 * 4u);
                std::memcpy(st_r.data() + static_cast<size_t>(bi) * L_txt * hd2, h_sin.data(), static_cast<size_t>(L_txt) * hd2 * 4u);
                std::memcpy(ci.data() + static_cast<size_t>(bi) * N_img * hd2, h_cos.data() + static_cast<size_t>(L_txt) * hd2, static_cast<size_t>(N_img) * hd2 * 4u);
                std::memcpy(si_r.data() + static_cast<size_t>(bi) * N_img * hd2, h_sin.data() + static_cast<size_t>(L_txt) * hd2, static_cast<size_t>(N_img) * hd2 * 4u);
            }
            b_cos_t = [ctx.dev newBufferWithBytes:ct.data() length:ct.size() * 4 options:MTLResourceStorageModeShared];
            b_sin_t = [ctx.dev newBufferWithBytes:st_r.data() length:st_r.size() * 4 options:MTLResourceStorageModeShared];
            b_cos_i = [ctx.dev newBufferWithBytes:ci.data() length:ci.size() * 4 options:MTLResourceStorageModeShared];
            b_sin_i = [ctx.dev newBufferWithBytes:si_r.data() length:si_r.size() * 4 options:MTLResourceStorageModeShared];
        }

        /* Shifted terminal schedule (base_shift=0.5, max_shift=1.15, shift_terminal=0.02) */
        double m_sh = (1.15 - 0.5) / (4096.0 - 256.0), b_sh = 0.5 - m_sh * 256.0;
        double mu = m_sh * static_cast<double>(N_img) + b_sh, em = std::exp(mu);
        std::vector<float> sigmas(steps + 1);
        for (uint32_t i = 0; i < steps; ++i) {
            double raw = (steps == 1u) ? 1.0 : (1.0 - static_cast<double>(i) * (1.0 - 1.0 / steps) / (steps - 1.0));
            sigmas[i] = static_cast<float>(em / (em + (1.0 / raw - 1.0)));
        }
        double om_last = 1.0 - sigmas[steps - 1u], scale_t = om_last / (1.0 - 0.02);
        if (scale_t > 1e-6) for (uint32_t i = 0; i < steps; ++i) sigmas[i] = static_cast<float>(1.0 - (1.0 - sigmas[i]) / scale_t);
        sigmas[steps] = 0.0f;

        id<MTLBuffer> b_txt_raw_b = ctx.alloc_f32(static_cast<size_t>(L_txt_b) * TXT_D);
        {
            const size_t txt_raw_bytes = static_cast<size_t>(L_txt) * TXT_D * 4u;
            uint8_t* td = static_cast<uint8_t*>([b_txt_raw_b contents]);
            if (use_cfg) {
                std::memcpy(td,                 [b_txt_neg contents], txt_raw_bytes);
                std::memcpy(td + txt_raw_bytes, [b_txt_pos contents], txt_raw_bytes);
            } else {
                std::memcpy(td, [b_txt_pos contents], txt_raw_bytes);
            }
        }
        const uint32_t ff_rows = std::max(ffn_slc_fit ? N_img_b : N_img, tff_slc_fit ? L_txt_b : L_txt);
        id<MTLBuffer> b_lat_in = ctx.alloc_f32(static_cast<size_t>(N_img_b) * 64u);
        id<MTLBuffer> b_tn_in  = ctx.alloc_f32(static_cast<size_t>(L_txt_b) * TXT_D);
        id<MTLBuffer> b_img    = ctx.alloc_f32(static_cast<size_t>(N_img_b) * D);
        id<MTLBuffer> b_txt    = ctx.alloc_f32(static_cast<size_t>(L_txt_b) * D);
        id<MTLBuffer> b_ni     = ctx.alloc_f32(static_cast<size_t>(N_img_b) * D);
        id<MTLBuffer> b_nt     = ctx.alloc_f32(static_cast<size_t>(L_txt_b) * D);
        id<MTLBuffer> b_q      = ctx.alloc_f32(static_cast<size_t>(S_tot_b) * D);
        id<MTLBuffer> b_k      = ctx.alloc_f32(static_cast<size_t>(S_tot_b) * D);
        id<MTLBuffer> b_v      = ctx.alloc_f32(static_cast<size_t>(S_tot_b) * D);
        id<MTLBuffer> b_att    = ctx.alloc_f32(static_cast<size_t>(S_tot_b) * D);
        id<MTLBuffer> b_qt     = use_cfg ? ctx.alloc_f32(static_cast<size_t>(L_txt_b) * D) : nil;
        id<MTLBuffer> b_kt     = use_cfg ? ctx.alloc_f32(static_cast<size_t>(L_txt_b) * D) : nil;
        id<MTLBuffer> b_vt     = use_cfg ? ctx.alloc_f32(static_cast<size_t>(L_txt_b) * D) : nil;
        id<MTLBuffer> b_att_t  = use_cfg ? ctx.alloc_f32(static_cast<size_t>(L_txt_b) * D) : nil;
        id<MTLBuffer> b_qi     = use_cfg ? ctx.alloc_f32(static_cast<size_t>(N_img_b) * D) : nil;
        id<MTLBuffer> b_ki     = use_cfg ? ctx.alloc_f32(static_cast<size_t>(N_img_b) * D) : nil;
        id<MTLBuffer> b_vi     = use_cfg ? ctx.alloc_f32(static_cast<size_t>(N_img_b) * D) : nil;
        id<MTLBuffer> b_att_i  = use_cfg ? ctx.alloc_f32(static_cast<size_t>(N_img_b) * D) : nil;
        id<MTLBuffer> b_o      = ctx.alloc_f32(static_cast<size_t>(std::max(N_img_b, L_txt_b)) * D);
        id<MTLBuffer> b_ff     = ctx.alloc_f32(static_cast<size_t>(ff_rows) * FFN);
        id<MTLBuffer> b_t256 = ctx.alloc_f32(256u), b_tmp = ctx.alloc_f32(D), b_temb = ctx.alloc_f32(D);
        id<MTLBuffer> b_mi = ctx.alloc_f32(6u * D), b_mt = ctx.alloc_f32(6u * D), b_mo = ctx.alloc_f32(2u * D);
        id<MTLBuffer> b_vout_bat = ctx.alloc_f32(static_cast<size_t>(N_img_b) * 64u);
        id<MTLBuffer> b_vout_cfg = use_cfg ? ctx.alloc_f32(static_cast<size_t>(N_img) * 64u) : nil;
        id<MTLBuffer> b_tea_snap = (teacache_thresh > 0.0f) ? ctx.alloc_f32(static_cast<size_t>(N_img_b) * D) : nil;
        id<MTLBuffer> b_tea_res  = (teacache_thresh > 0.0f) ? ctx.alloc_f32(static_cast<size_t>(N_img_b) * D) : nil;
        DiffTeaCache tea;
        tea.reset(teacache_thresh, steps);
        bool has_tea_res = false;

        const size_t txt_byte_off  = static_cast<size_t>(L_txt) * D * 4u;
        const size_t img_half_bytes = static_cast<size_t>(N_img) * D * 4u;
        const size_t tot_half_bytes = static_cast<size_t>(S_tot) * D * 4u;
        const size_t img_bat_bytes  = static_cast<size_t>(N_img_b) * D * 4u;
        const size_t vout_half_bytes = static_cast<size_t>(N_img) * 64u * 4u;

        uint32_t start_step = 0u;
        if (mode == "edit" && ctx.has_edit_strength && !ref_lat_c16.empty()) {
            start_step = resolve_edit_start_step(true, ctx.edit_strength, steps);
            std::vector<float> ref_lat_n64(static_cast<size_t>(N_img) * 64u);
            for (uint32_t py = 0; py < Hp; ++py)
                for (uint32_t px = 0; px < Wp; ++px) {
                    float* dst = ref_lat_n64.data() + static_cast<size_t>(py * Wp + px) * 64u;
                    for (uint32_t c = 0; c < 16u; ++c)
                        for (uint32_t dy = 0; dy < 2u; ++dy)
                            for (uint32_t dx = 0; dx < 2u; ++dx)
                                dst[c * 4u + dy * 2u + dx] = ref_lat_c16[(static_cast<size_t>(c) * H_lat + (py * 2u + dy)) * W_lat + (px * 2u + dx)];
                }
            mix_edit_latent_for_strength(lat_n64, ref_lat_n64, sigmas[start_step]);
        }
        tea.reset(teacache_thresh, (steps > start_step) ? (steps - start_step) : 1u);

        auto td0 = std::chrono::steady_clock::now();
        for (uint32_t st_i = start_step; st_i < steps; ++st_i) {
            float sig = sigmas[st_i], sig_nxt = sigmas[st_i + 1u];
            host_timestep_sinusoidal(sig * 1000.0f, 256u, static_cast<float*>([b_t256 contents]));
            {
                uint8_t* ld = static_cast<uint8_t*>([b_lat_in contents]);
                std::memcpy(ld, lat_n64.data(), vout_half_bytes);
                if (use_cfg) std::memcpy(ld + vout_half_bytes, lat_n64.data(), vout_half_bytes);
            }

            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            struct { uint32_t n, k; } ua = { D, 0u };
            ctx.encode_linear(enc, t1, b_t256, 0, b_tmp, 0, 1u);
            [enc setComputePipelineState:ctx.p_uact]; [enc setBuffer:b_tmp offset:0 atIndex:0]; [enc setBytes:&ua length:sizeof(ua) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ctx.encode_linear(enc, t2, b_tmp, 0, b_temb, 0, 1u);
            [enc setComputePipelineState:ctx.p_uact]; [enc setBuffer:b_temb offset:0 atIndex:0]; [enc setBytes:&ua length:sizeof(ua) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            struct { uint32_t M, H; float eps; uint32_t hw; } rpt = { L_txt_b, TXT_D, 1e-6f, 1u };
            [enc setComputePipelineState:ctx.p_rms];
            [enc setBuffer:b_txt_raw_b offset:0 atIndex:0]; [enc setBuffer:txt_norm offset:0 atIndex:1]; [enc setBuffer:b_tn_in offset:0 atIndex:2]; [enc setBytes:&rpt length:sizeof(rpt) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(L_txt_b, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ctx.encode_linear(enc, txt_in, b_tn_in, 0, b_txt, 0, L_txt_b);
            ctx.encode_linear(enc, img_in, b_lat_in, 0, b_img, 0, N_img_b);

            bool skip_blocks = false;
            if (teacache_thresh > 0.0f && !blks.empty()) {
                ctx.encode_linear(enc, blks[0].img_mod, b_temb, 0, b_mi, 0, 1u);
                const size_t cond_img_off = use_cfg ? img_half_bytes : 0u;
                struct { uint32_t M, H; float eps; uint32_t wb, hm, sco, sho, ms; }
                    lnp = { N_img, D, 1e-6f, 0u, 1u, D, 0u, 0u };
                [enc setComputePipelineState:ctx.p_ln_mod];
                [enc setBuffer:b_img offset:cond_img_off atIndex:0]; [enc setBuffer:ctx.dummy offset:0 atIndex:1]; [enc setBuffer:ctx.dummy offset:0 atIndex:2];
                [enc setBuffer:b_mi offset:0 atIndex:3]; [enc setBuffer:b_ni offset:0 atIndex:4]; [enc setBytes:&lnp length:sizeof(lnp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(N_img, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding]; [cb commit];
                if (!ctx.wait_cb(cb, "qwen_image_teacache")) return 1;
                skip_blocks = tea.should_skip(st_i - start_step, static_cast<const float*>([b_ni contents]), static_cast<size_t>(N_img) * D) && has_tea_res;
                cb = [ctx.queue commandBuffer];
                enc = [cb computeCommandEncoder];
            }

            if (skip_blocks) {
                struct { uint32_t M, H, hg, go, ut, gs; float al; } rgt = { N_img_b, D, 0u, 0u, 0u, 0u, 1.0f };
                [enc setComputePipelineState:ctx.p_res_g];
                [enc setBuffer:b_img offset:0 atIndex:0]; [enc setBuffer:b_tea_res offset:0 atIndex:1];
                [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rgt length:sizeof(rgt) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(N_img_b * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                if (teacache_thresh > 0.0f) {
                    [enc endEncoding];
                    id<MTLBlitCommandEncoder> bls = [cb blitCommandEncoder];
                    [bls copyFromBuffer:b_img sourceOffset:0 toBuffer:b_tea_snap destinationOffset:0 size:img_bat_bytes];
                    [bls endEncoding];
                    enc = [cb computeCommandEncoder];
                }

                for (size_t bi = 0; bi < blks.size(); ++bi) {
                    const auto& b = blks[bi];
                    ctx.encode_linear(enc, b.img_mod, b_temb, 0, b_mi, 0, 1u);
                    ctx.encode_linear(enc, b.txt_mod, b_temb, 0, b_mt, 0, 1u);

                    id<MTLBuffer> dst_qt = use_cfg ? b_qt : b_q;
                    id<MTLBuffer> dst_kt = use_cfg ? b_kt : b_k;
                    id<MTLBuffer> dst_vt = use_cfg ? b_vt : b_v;
                    id<MTLBuffer> dst_qi = use_cfg ? b_qi : b_q;
                    id<MTLBuffer> dst_ki = use_cfg ? b_ki : b_k;
                    id<MTLBuffer> dst_vi = use_cfg ? b_vi : b_v;
                    const size_t dst_qi_off = use_cfg ? 0u : txt_byte_off;

                    /* Fused AdaLN + QKV (3x -> 1x quant, batched B=2 across cond+uncond!) */
                    MtlDiffCtx::PreQuantProj tqkv[3] = { { &b.add_q, dst_qt, 0u }, { &b.add_k, dst_kt, 0u }, { &b.add_v, dst_vt, 0u } };
                    ctx.encode_adaln_linears(enc, b_txt, 0u, nil, nil, b_mt, b_nt,
                                             L_txt_b, D, 1e-6f, false, false, false, true, true, D, 0u, 0u, tqkv, 3u);
                    MtlDiffCtx::PreQuantProj iqkv[3] = { { &b.to_q, dst_qi, dst_qi_off }, { &b.to_k, dst_ki, dst_qi_off }, { &b.to_v, dst_vi, dst_qi_off } };
                    ctx.encode_adaln_linears(enc, b_img, 0u, nil, nil, b_mi, b_ni,
                                             N_img_b, D, 1e-6f, false, false, false, true, true, D, 0u, 0u, iqkv, 3u);

                    struct { uint32_t M, nh, hd; float eps; } hrt = { L_txt_b, NH, HD, 1e-6f }, hri = { N_img_b, NH, HD, 1e-6f };
                    [enc setComputePipelineState:ctx.p_hrms];
                    [enc setBuffer:dst_qt offset:0 atIndex:0]; [enc setBuffer:b.naq offset:0 atIndex:1]; [enc setBytes:&hrt length:sizeof(hrt) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(NH, L_txt_b, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [enc setBuffer:dst_kt offset:0 atIndex:0]; [enc setBuffer:b.nak offset:0 atIndex:1]; [enc setBytes:&hrt length:sizeof(hrt) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(NH, L_txt_b, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [enc setBuffer:dst_qi offset:dst_qi_off atIndex:0]; [enc setBuffer:b.nq offset:0 atIndex:1]; [enc setBytes:&hri length:sizeof(hri) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(NH, N_img_b, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [enc setBuffer:dst_ki offset:dst_qi_off atIndex:0]; [enc setBuffer:b.nk offset:0 atIndex:1]; [enc setBytes:&hri length:sizeof(hri) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(NH, N_img_b, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    if (!use_cfg) {
                        struct { uint32_t S, nh, hd; } rpp = { S_tot, NH, HD };
                        [enc setComputePipelineState:ctx.p_rpair];
                        [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b_cos offset:0 atIndex:1]; [enc setBuffer:b_sin offset:0 atIndex:2]; [enc setBytes:&rpp length:sizeof(rpp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(NH, S_tot, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        [enc setBuffer:b_k offset:0 atIndex:0];
                        [enc dispatchThreadgroups:MTLSizeMake(NH, S_tot, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        ctx.encode_sdpa(enc, b_q, 0, b_k, 0, b_v, 0, nil, b_att, S_tot, S_tot, S_tot, NH, NH, HD, 1.0f / std::sqrt(128.0f), 0u, 0u);
                    } else {
                        struct { uint32_t S, nh, hd; } rpt_p = { L_txt_b, NH, HD }, rpi_p = { N_img_b, NH, HD };
                        [enc setComputePipelineState:ctx.p_rpair];
                        [enc setBuffer:b_qt offset:0 atIndex:0]; [enc setBuffer:b_cos_t offset:0 atIndex:1]; [enc setBuffer:b_sin_t offset:0 atIndex:2]; [enc setBytes:&rpt_p length:sizeof(rpt_p) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(NH, L_txt_b, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        [enc setBuffer:b_kt offset:0 atIndex:0];
                        [enc dispatchThreadgroups:MTLSizeMake(NH, L_txt_b, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        [enc setBuffer:b_qi offset:0 atIndex:0]; [enc setBuffer:b_cos_i offset:0 atIndex:1]; [enc setBuffer:b_sin_i offset:0 atIndex:2]; [enc setBytes:&rpi_p length:sizeof(rpi_p) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(NH, N_img_b, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        [enc setBuffer:b_ki offset:0 atIndex:0];
                        [enc dispatchThreadgroups:MTLSizeMake(NH, N_img_b, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                        [enc endEncoding];
                        id<MTLBlitCommandEncoder> blq = [cb blitCommandEncoder];
                        for (uint32_t bc = 0u; bc < B_cfg; ++bc) {
                            const size_t t_src = static_cast<size_t>(bc) * txt_byte_off;
                            const size_t i_src = static_cast<size_t>(bc) * img_half_bytes;
                            const size_t s_dst = static_cast<size_t>(bc) * tot_half_bytes;
                            [blq copyFromBuffer:b_qt sourceOffset:t_src toBuffer:b_q destinationOffset:s_dst size:txt_byte_off];
                            [blq copyFromBuffer:b_qi sourceOffset:i_src toBuffer:b_q destinationOffset:s_dst + txt_byte_off size:img_half_bytes];
                            [blq copyFromBuffer:b_kt sourceOffset:t_src toBuffer:b_k destinationOffset:s_dst size:txt_byte_off];
                            [blq copyFromBuffer:b_ki sourceOffset:i_src toBuffer:b_k destinationOffset:s_dst + txt_byte_off size:img_half_bytes];
                            [blq copyFromBuffer:b_vt sourceOffset:t_src toBuffer:b_v destinationOffset:s_dst size:txt_byte_off];
                            [blq copyFromBuffer:b_vi sourceOffset:i_src toBuffer:b_v destinationOffset:s_dst + txt_byte_off size:img_half_bytes];
                        }
                        [blq endEncoding];
                        enc = [cb computeCommandEncoder];

                        for (uint32_t bc = 0u; bc < B_cfg; ++bc) {
                            const size_t sb = static_cast<size_t>(bc) * tot_half_bytes;
                            ctx.encode_sdpa(enc, b_q, sb, b_k, sb, b_v, sb, nil, b_att, S_tot, S_tot, S_tot, NH, NH, HD, 1.0f / std::sqrt(128.0f), 0u, 0u, nil, 0u, sb);
                        }

                        [enc endEncoding];
                        id<MTLBlitCommandEncoder> bla = [cb blitCommandEncoder];
                        for (uint32_t bc = 0u; bc < B_cfg; ++bc) {
                            const size_t s_src = static_cast<size_t>(bc) * tot_half_bytes;
                            [bla copyFromBuffer:b_att sourceOffset:s_src                toBuffer:b_att_t destinationOffset:static_cast<size_t>(bc) * txt_byte_off   size:txt_byte_off];
                            [bla copyFromBuffer:b_att sourceOffset:s_src + txt_byte_off toBuffer:b_att_i destinationOffset:static_cast<size_t>(bc) * img_half_bytes size:img_half_bytes];
                        }
                        [bla endEncoding];
                        enc = [cb computeCommandEncoder];
                    }

                    struct { uint32_t M, H, hg, go, ut, gs; float al; }
                        rgt1 = { L_txt_b, D, 1u, 2u * D, 0u, 0u, 1.0f }, rgi1 = { N_img_b, D, 1u, 2u * D, 0u, 0u, 1.0f };
                    ctx.encode_linear(enc, b.to_add_out, use_cfg ? b_att_t : b_att, 0, b_o, 0, L_txt_b);
                    [enc setComputePipelineState:ctx.p_res_g];
                    [enc setBuffer:b_txt offset:0 atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1]; [enc setBuffer:b_mt offset:0 atIndex:2]; [enc setBytes:&rgt1 length:sizeof(rgt1) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(L_txt_b * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    ctx.encode_linear(enc, b.to_out, use_cfg ? b_att_i : b_att, use_cfg ? 0u : txt_byte_off, b_o, 0, N_img_b);
                    [enc setComputePipelineState:ctx.p_res_g];
                    [enc setBuffer:b_img offset:0 atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1]; [enc setBuffer:b_mi offset:0 atIndex:2]; [enc setBytes:&rgi1 length:sizeof(rgi1) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(N_img_b * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    /* Image FFN: batched B=2 when 2*N_img*FFN*4 <= 48 MiB SLC, else tiled per batch half! */
                    if (ffn_slc_fit) {
                        MtlDiffCtx::PreQuantProj iff_p = { &b.iff_in, b_ff, 0u };
                        ctx.encode_adaln_linears(enc, b_img, 0u, nil, nil, b_mi, b_ni,
                                                 N_img_b, D, 1e-6f, false, false, false, true, true, 4u * D, 3u * D, 0u, &iff_p, 1u);
                        struct { uint32_t n, k; } uafi = { N_img_b * FFN, 1u };
                        [enc setComputePipelineState:ctx.p_uact]; [enc setBuffer:b_ff offset:0 atIndex:0]; [enc setBytes:&uafi length:sizeof(uafi) atIndex:1];
                        [enc dispatchThreads:MTLSizeMake(N_img_b * FFN, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        ctx.encode_linear(enc, b.iff_out, b_ff, 0, b_o, 0, N_img_b);
                        struct { uint32_t M, H, hg, go, ut, gs; float al; } rgi2 = { N_img_b, D, 1u, 5u * D, 0u, 0u, 1.0f };
                        [enc setComputePipelineState:ctx.p_res_g];
                        [enc setBuffer:b_img offset:0 atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1]; [enc setBuffer:b_mi offset:0 atIndex:2]; [enc setBytes:&rgi2 length:sizeof(rgi2) atIndex:3];
                        [enc dispatchThreads:MTLSizeMake(N_img_b * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else {
                        for (uint32_t bc = 0u; bc < B_cfg; ++bc) {
                            const size_t ioff = static_cast<size_t>(bc) * img_half_bytes;
                            MtlDiffCtx::PreQuantProj iff_p = { &b.iff_in, b_ff, 0u };
                            ctx.encode_adaln_linears(enc, b_img, ioff, nil, nil, b_mi, b_ni,
                                                     N_img, D, 1e-6f, false, false, false, true, true, 4u * D, 3u * D, 0u, &iff_p, 1u);
                            struct { uint32_t n, k; } uafi = { N_img * FFN, 1u };
                            [enc setComputePipelineState:ctx.p_uact]; [enc setBuffer:b_ff offset:0 atIndex:0]; [enc setBytes:&uafi length:sizeof(uafi) atIndex:1];
                            [enc dispatchThreads:MTLSizeMake(N_img * FFN, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            ctx.encode_linear(enc, b.iff_out, b_ff, 0, b_o, 0, N_img);
                            struct { uint32_t M, H, hg, go, ut, gs; float al; } rgi2 = { N_img, D, 1u, 5u * D, 0u, 0u, 1.0f };
                            [enc setComputePipelineState:ctx.p_res_g];
                            [enc setBuffer:b_img offset:ioff atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1]; [enc setBuffer:b_mi offset:0 atIndex:2]; [enc setBytes:&rgi2 length:sizeof(rgi2) atIndex:3];
                            [enc dispatchThreads:MTLSizeMake(N_img * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                    }

                    /* Text FFN: batched B=2 when 2*L_txt*FFN*4 <= 48 MiB SLC, else tiled per batch half! */
                    if (tff_slc_fit) {
                        MtlDiffCtx::PreQuantProj tff_p = { &b.tff_in, b_ff, 0u };
                        ctx.encode_adaln_linears(enc, b_txt, 0u, nil, nil, b_mt, b_nt,
                                                 L_txt_b, D, 1e-6f, false, false, false, true, true, 4u * D, 3u * D, 0u, &tff_p, 1u);
                        struct { uint32_t n, k; } uaft = { L_txt_b * FFN, 1u };
                        [enc setComputePipelineState:ctx.p_uact]; [enc setBuffer:b_ff offset:0 atIndex:0]; [enc setBytes:&uaft length:sizeof(uaft) atIndex:1];
                        [enc dispatchThreads:MTLSizeMake(L_txt_b * FFN, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        ctx.encode_linear(enc, b.tff_out, b_ff, 0, b_o, 0, L_txt_b);
                        struct { uint32_t M, H, hg, go, ut, gs; float al; } rgt2 = { L_txt_b, D, 1u, 5u * D, 0u, 0u, 1.0f };
                        [enc setComputePipelineState:ctx.p_res_g];
                        [enc setBuffer:b_txt offset:0 atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1]; [enc setBuffer:b_mt offset:0 atIndex:2]; [enc setBytes:&rgt2 length:sizeof(rgt2) atIndex:3];
                        [enc dispatchThreads:MTLSizeMake(L_txt_b * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else {
                        for (uint32_t bc = 0u; bc < B_cfg; ++bc) {
                            const size_t toff = static_cast<size_t>(bc) * txt_byte_off;
                            MtlDiffCtx::PreQuantProj tff_p = { &b.tff_in, b_ff, 0u };
                            ctx.encode_adaln_linears(enc, b_txt, toff, nil, nil, b_mt, b_nt,
                                                     L_txt, D, 1e-6f, false, false, false, true, true, 4u * D, 3u * D, 0u, &tff_p, 1u);
                            struct { uint32_t n, k; } uaft = { L_txt * FFN, 1u };
                            [enc setComputePipelineState:ctx.p_uact]; [enc setBuffer:b_ff offset:0 atIndex:0]; [enc setBytes:&uaft length:sizeof(uaft) atIndex:1];
                            [enc dispatchThreads:MTLSizeMake(L_txt * FFN, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            ctx.encode_linear(enc, b.tff_out, b_ff, 0, b_o, 0, L_txt);
                            struct { uint32_t M, H, hg, go, ut, gs; float al; } rgt2 = { L_txt, D, 1u, 5u * D, 0u, 0u, 1.0f };
                            [enc setComputePipelineState:ctx.p_res_g];
                            [enc setBuffer:b_txt offset:toff atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1]; [enc setBuffer:b_mt offset:0 atIndex:2]; [enc setBytes:&rgt2 length:sizeof(rgt2) atIndex:3];
                            [enc dispatchThreads:MTLSizeMake(L_txt * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                    }
                }

                if (teacache_thresh > 0.0f) {
                    [enc endEncoding];
                    id<MTLBlitCommandEncoder> blr = [cb blitCommandEncoder];
                    [blr copyFromBuffer:b_img sourceOffset:0 toBuffer:b_tea_res destinationOffset:0 size:img_bat_bytes];
                    [blr endEncoding];
                    enc = [cb computeCommandEncoder];
                    struct { uint32_t M, H, hg, go, ut, gs; float al; } rgs = { N_img_b, D, 0u, 0u, 0u, 0u, -1.0f };
                    [enc setComputePipelineState:ctx.p_res_g];
                    [enc setBuffer:b_tea_res offset:0 atIndex:0]; [enc setBuffer:b_tea_snap offset:0 atIndex:1];
                    [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rgs length:sizeof(rgs) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(N_img_b * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    has_tea_res = true;
                }
            }

            ctx.encode_linear(enc, norm_out_lin, b_temb, 0, b_mo, 0, 1u);
            MtlDiffCtx::PreQuantProj out_p = { &proj_out, b_vout_bat, 0u };
            ctx.encode_adaln_linears(enc, b_img, 0u, nil, nil, b_mo, b_ni,
                                     N_img_b, D, 1e-6f, false, false, false, true, true, 0u, D, 0u, &out_p, 1u);
            if (use_cfg) {
                ctx.encode_cfg_combine_norm(enc, b_vout_bat, 0u, b_vout_bat, vout_half_bytes, b_vout_cfg, 0u, N_img, 64u, guidance);
            }
            [enc endEncoding]; [cb commit];
            if (!ctx.wait_cb(cb, "qwen_image_step")) return 1;

            const float* vp = static_cast<const float*>([(use_cfg ? b_vout_cfg : b_vout_bat) contents]);
            float dt = sig_nxt - sig;
            for (size_t i = 0; i < lat_n64.size(); ++i) lat_n64[i] += dt * vp[i];
        }
        tea_skips = tea.skipped;
        dit_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    }

    /* Unpack [N_img, 64] -> [16, T=1, H/8, W/8] -> WanVAE3D T=1 decode! */
    std::vector<float> lat_cthw(16ULL * H_lat * W_lat);
    for (uint32_t py = 0; py < Hp; ++py)
        for (uint32_t px = 0; px < Wp; ++px) {
            const float* src = lat_n64.data() + static_cast<size_t>(py * Wp + px) * 64u;
            for (uint32_t c = 0; c < 16u; ++c)
                for (uint32_t dy = 0; dy < 2u; ++dy)
                    for (uint32_t dx = 0; dx < 2u; ++dx)
                        lat_cthw[(static_cast<size_t>(c) * H_lat + (py * 2u + dy)) * W_lat + (px * 2u + dx)] = src[c * 4u + dy * 2u + dx];
        }
    std::vector<float> out_rgb;
    double vae_dec_ms = 0.0;
    if (!run_mtl_wan_vae3d_decode(ctx, vae_path, lat_cthw, 1u, H_lat, W_lat, out_rgb, vae_dec_ms)) return 1;
    bool ok = false;
    print_image_stats_and_save("qwen_image", mode.c_str(), qlabel, W_img, H_img, steps, dit_bytes,
                               te_ms, dit_load_ms, dit_ms, vae_enc_ms, vae_dec_ms,
                               out_rgb, out_path, psnr_ref, 0.0, ctx.has_m5_nax, ctx.force_nax_fp16, ok,
                               tea_skips, teacache_thresh, ctx.out_format);
    return ok ? 0 : 2;
}

/* ============================================================================
 * J. Pipeline 7: ERNIE-Image-Turbo (36 Single Blocks D=4096, 32x128, GeGLU Exact
 *    GELU, Shared Global AdaLN, RMSNorm 1e-6, rotate_half 3D RoPE, Mistral-3B)
 * ============================================================================ */
struct MtlErnieBlock {
    MtlLinear to_q, to_k, to_v, to_out, gate_proj, up_proj, fc2;
    id<MTLBuffer> sa_ln = nil, mlp_ln = nil, nq = nil, nk = nil;
};

static int run_ernie_image_pipeline_mtl(
    MtlDiffCtx& ctx, const std::string& dit_path, const std::string& te_path, const std::string& vae_path,
    const std::vector<int32_t>& tok_ids, uint32_t L_txt, uint32_t H_img, uint32_t W_img,
    uint32_t steps, float teacache_thresh, uint64_t seed, const std::string& requant,
    const std::string& out_path, const std::string& psnr_ref)
{
    const uint32_t D = 4096u, NH = 32u, HD = 128u, FFN = 12288u, TXT_D = 3072u;
    const uint32_t Hp = H_img / 16u, Wp = W_img / 16u, N_img = Hp * Wp, S_tot = N_img + L_txt;

    /* Mistral-3B TE (26L, H=3072, I=9216, QH=32, KVH=8, HD=128, no QK-norm, rms_eps=1e-5, tap=24) */
    MtlCausalTeCfg te_cfg;
    te_cfg.V = 131072u; te_cfg.H = TXT_D; te_cfg.I = 9216u; te_cfg.QH = 32u; te_cfg.KVH = 8u; te_cfg.HD = 128u; te_cfg.L = 26u;
    te_cfg.rope_theta = 1000000.0f; te_cfg.rms_eps = 1e-5f; te_cfg.pad_id = 0; te_cfg.tap_layers = { 24u };
    id<MTLBuffer> b_txt_in = ctx.alloc_f32(static_cast<size_t>(L_txt) * TXT_D);
    uint32_t te_dim = TXT_D;
    double te_ms = 0.0;
    if (!run_causal_decoder_te_mtl(ctx, te_path, te_cfg, tok_ids, L_txt, b_txt_in, te_dim, te_ms)) return 1;

    DetRng rng(seed);
    std::vector<float> lat(static_cast<size_t>(N_img) * 128u);
    rng.fill_randn(lat.data(), lat.size());

    double dit_load_ms = 0.0, dit_ms = 0.0;
    size_t dit_bytes = 0;
    uint32_t tea_skips = 0u;
    const char* qlabel = "BF16";

    @autoreleasepool {
        auto tl0 = std::chrono::steady_clock::now();
        SafetensorStore st;
        if (!st.index_path(dit_path)) return 1;
        MtlLinear x_emb, text_proj, t1, t2, global_adaln, fin_norm_lin, fin_lin;
        load_mtl_linear_alias(ctx.dev, st, "x_embedder.proj", "x_embedder", D, 128u, x_emb, dit_bytes, requant);
        load_mtl_linear(ctx.dev, st, "text_proj", D, TXT_D, text_proj, dit_bytes, requant, false);
        load_mtl_linear(ctx.dev, st, "time_embedding.linear_1", D, D, t1, dit_bytes, "none");
        load_mtl_linear(ctx.dev, st, "time_embedding.linear_2", D, D, t2, dit_bytes, "none");
        load_mtl_linear_alias(ctx.dev, st, "adaLN_modulation.1", "adaln_modulation", 6u * D, D, global_adaln, dit_bytes, requant);
        load_mtl_linear(ctx.dev, st, "final_norm.linear", 2u * D, D, fin_norm_lin, dit_bytes, "none");
        load_mtl_linear(ctx.dev, st, "final_linear", 128u, D, fin_lin, dit_bytes, "none");

        uint32_t nl = std::max(1u, count_indexed_blocks(st, "layers.", ".self_attention.to_q", 64u));
        std::vector<MtlErnieBlock> blks(nl);
        for (uint32_t i = 0; i < nl; ++i) {
            std::string bp = "layers." + std::to_string(i);
            blks[i].sa_ln  = load_vec_f32_mtl(ctx.dev, st, bp + ".adaLN_sa_ln.weight", dit_bytes);
            blks[i].mlp_ln = load_vec_f32_mtl(ctx.dev, st, bp + ".adaLN_mlp_ln.weight", dit_bytes);
            load_mtl_linear(ctx.dev, st, bp + ".self_attention.to_q", D, D, blks[i].to_q, dit_bytes, requant, false);
            load_mtl_linear(ctx.dev, st, bp + ".self_attention.to_k", D, D, blks[i].to_k, dit_bytes, requant, false);
            load_mtl_linear(ctx.dev, st, bp + ".self_attention.to_v", D, D, blks[i].to_v, dit_bytes, requant, false);
            load_mtl_linear_alias(ctx.dev, st, bp + ".self_attention.to_out.0", bp + ".self_attention.to_out", D, D, blks[i].to_out, dit_bytes, requant, false);
            blks[i].nq = load_vec_f32_mtl(ctx.dev, st, bp + ".self_attention.norm_q.weight", dit_bytes);
            blks[i].nk = load_vec_f32_mtl(ctx.dev, st, bp + ".self_attention.norm_k.weight", dit_bytes);
            load_mtl_linear(ctx.dev, st, bp + ".mlp.gate_proj", FFN, D, blks[i].gate_proj, dit_bytes, requant, false);
            load_mtl_linear(ctx.dev, st, bp + ".mlp.up_proj",   FFN, D, blks[i].up_proj,   dit_bytes, requant, false);
            load_mtl_linear(ctx.dev, st, bp + ".mlp.linear_fc2", D, FFN, blks[i].fc2,      dit_bytes, requant, false);
        }
        dit_load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
        qlabel = weight_kind_str(blks[0].gate_proj.kind, blks[0].gate_proj.bits);

        /* ERNIE 3D rotate_half RoPE [32,48,48], theta=256: img=(L_txt, y, x) FIRST, txt=(l, 0, 0) SECOND.
         * ErnieRopeEmbedder interleaves-duplicates each frequency [f0,f0,f1,f1,...] into full HD=128 table! */
        std::vector<std::vector<float>> coords(S_tot, std::vector<float>(3, 0.0f));
        for (uint32_t y = 0; y < Hp; ++y)
            for (uint32_t x = 0; x < Wp; ++x)
                coords[y * Wp + x] = { static_cast<float>(L_txt), static_cast<float>(y), static_cast<float>(x) };
        for (uint32_t l = 0; l < L_txt; ++l) coords[N_img + l] = { static_cast<float>(l), 0.0f, 0.0f };
        std::vector<float> h_cos_half, h_sin_half;
        host_build_nd_rope(coords, { 32u, 48u, 48u }, 256.0, h_cos_half, h_sin_half);
        std::vector<float> h_cos(static_cast<size_t>(S_tot) * HD), h_sin(static_cast<size_t>(S_tot) * HD);
        for (uint32_t s = 0; s < S_tot; ++s) {
            for (uint32_t p = 0; p < (HD >> 1u); ++p) {
                float cv = h_cos_half[static_cast<size_t>(s) * (HD >> 1u) + p];
                float sv = h_sin_half[static_cast<size_t>(s) * (HD >> 1u) + p];
                h_cos[static_cast<size_t>(s) * HD + 2u * p]      = cv;
                h_cos[static_cast<size_t>(s) * HD + 2u * p + 1u] = cv;
                h_sin[static_cast<size_t>(s) * HD + 2u * p]      = sv;
                h_sin[static_cast<size_t>(s) * HD + 2u * p + 1u] = sv;
            }
        }
        id<MTLBuffer> b_cos = [ctx.dev newBufferWithBytes:h_cos.data() length:h_cos.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_sin = [ctx.dev newBufferWithBytes:h_sin.data() length:h_sin.size() * 4 options:MTLResourceStorageModeShared];

        std::vector<float> sigmas(steps + 1);
        for (uint32_t i = 0; i < steps; ++i) sigmas[i] = 1.0f - static_cast<float>(i) / static_cast<float>(steps);
        sigmas[steps] = 0.0f;

        id<MTLBuffer> b_lat_in = ctx.alloc_f32(static_cast<size_t>(N_img) * 128u);
        id<MTLBuffer> b_x   = ctx.alloc_f32(static_cast<size_t>(S_tot) * D);
        id<MTLBuffer> b_n   = ctx.alloc_f32(static_cast<size_t>(S_tot) * D);
        id<MTLBuffer> b_q   = ctx.alloc_f32(static_cast<size_t>(S_tot) * D);
        id<MTLBuffer> b_k   = ctx.alloc_f32(static_cast<size_t>(S_tot) * D);
        id<MTLBuffer> b_v   = ctx.alloc_f32(static_cast<size_t>(S_tot) * D);
        id<MTLBuffer> b_att = ctx.alloc_f32(static_cast<size_t>(S_tot) * D);
        id<MTLBuffer> b_o   = ctx.alloc_f32(static_cast<size_t>(S_tot) * D);
        id<MTLBuffer> b_g   = ctx.alloc_f32(static_cast<size_t>(S_tot) * FFN);
        id<MTLBuffer> b_u   = ctx.alloc_f32(static_cast<size_t>(S_tot) * FFN);
        id<MTLBuffer> b_tsin = ctx.alloc_f32(D), b_t1 = ctx.alloc_f32(D), b_c = ctx.alloc_f32(D), b_cs = ctx.alloc_f32(D);
        id<MTLBuffer> b_mod = ctx.alloc_f32(6u * D), b_mo = ctx.alloc_f32(2u * D);
        id<MTLBuffer> b_vout = ctx.alloc_f32(static_cast<size_t>(N_img) * 128u);
        id<MTLBuffer> b_tea_snap = (teacache_thresh > 0.0f) ? ctx.alloc_f32(static_cast<size_t>(N_img) * D) : nil;
        id<MTLBuffer> b_tea_res  = (teacache_thresh > 0.0f) ? ctx.alloc_f32(static_cast<size_t>(N_img) * D) : nil;
        DiffTeaCache tea;
        tea.reset(teacache_thresh, steps);
        bool has_tea_res = false;
        const size_t img_byte_sz = static_cast<size_t>(N_img) * D * 4u;

        auto td0 = std::chrono::steady_clock::now();
        for (uint32_t st_i = 0; st_i < steps; ++st_i) {
            float sig = sigmas[st_i], sig_nxt = sigmas[st_i + 1u];
            host_timestep_sinusoidal(sig * 1000.0f, D, static_cast<float*>([b_tsin contents]), true, false);
            std::memcpy([b_lat_in contents], lat.data(), lat.size() * 4);

            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            struct { uint32_t n, k; } uad = { D, 0u };
            ctx.encode_linear(enc, t1, b_tsin, 0, b_t1, 0, 1u);
            [enc setComputePipelineState:ctx.p_uact]; [enc setBuffer:b_t1 offset:0 atIndex:0]; [enc setBytes:&uad length:sizeof(uad) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ctx.encode_linear(enc, t2, b_t1, 0, b_c, 0, 1u);
            [enc endEncoding];
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            [bl copyFromBuffer:b_c sourceOffset:0 toBuffer:b_cs destinationOffset:0 size:D * 4];
            [bl endEncoding];
            enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:ctx.p_uact]; [enc setBuffer:b_cs offset:0 atIndex:0]; [enc setBytes:&uad length:sizeof(uad) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ctx.encode_linear(enc, global_adaln, b_cs, 0, b_mod, 0, 1u);

            ctx.encode_linear(enc, x_emb, b_lat_in, 0, b_x, 0, N_img);
            ctx.encode_linear(enc, text_proj, b_txt_in, 0, b_x, static_cast<size_t>(N_img) * D * 4, L_txt);

            bool skip_blocks = false;
            if (teacache_thresh > 0.0f && !blks.empty()) {
                struct { uint32_t M, H; float eps; uint32_t hw, hs, hsh, so, sho, ms; }
                    rmp = { N_img, D, 1e-6f, 1u, 1u, 1u, D, 0u, 0u };
                [enc setComputePipelineState:ctx.p_rms_mod];
                [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:blks[0].sa_ln offset:0 atIndex:1];
                [enc setBuffer:b_mod offset:0 atIndex:2]; [enc setBuffer:b_n offset:0 atIndex:3]; [enc setBytes:&rmp length:sizeof(rmp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(N_img, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding]; [cb commit];
                if (!ctx.wait_cb(cb, "ernie_teacache")) return 1;
                skip_blocks = tea.should_skip(st_i, static_cast<const float*>([b_n contents]), static_cast<size_t>(N_img) * D) && has_tea_res;
                cb = [ctx.queue commandBuffer];
                enc = [cb computeCommandEncoder];
            }

            if (skip_blocks) {
                struct { uint32_t M, H, hg, go, ut, gs; float al; } rgt = { N_img, D, 0u, 0u, 0u, 0u, 1.0f };
                [enc setComputePipelineState:ctx.p_res_g];
                [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_tea_res offset:0 atIndex:1];
                [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rgt length:sizeof(rgt) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(N_img * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                if (teacache_thresh > 0.0f) {
                    [enc endEncoding];
                    id<MTLBlitCommandEncoder> bls = [cb blitCommandEncoder];
                    [bls copyFromBuffer:b_x sourceOffset:0 toBuffer:b_tea_snap destinationOffset:0 size:img_byte_sz];
                    [bls endEncoding];
                    enc = [cb computeCommandEncoder];
                }

                for (size_t bi = 0; bi < blks.size(); ++bi) {
                    const auto& b = blks[bi];
                    MtlDiffCtx::PreQuantProj qkv_p[3] = { { &b.to_q, b_q, 0u }, { &b.to_k, b_k, 0u }, { &b.to_v, b_v, 0u } };
                    ctx.encode_adaln_linears(enc, b_x, 0u, b.sa_ln, nil, b_mod, b_n,
                                             S_tot, D, 1e-6f, true, true, false, true, true, D, 0u, 0u, qkv_p, 3u);
                    if (b.nq && b.nk) {
                        struct { uint32_t M, nh, hd; float eps; } hr = { S_tot, NH, HD, 1e-6f };
                        [enc setComputePipelineState:ctx.p_hrms];
                        [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b.nq offset:0 atIndex:1]; [enc setBytes:&hr length:sizeof(hr) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(NH, S_tot, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        [enc setBuffer:b_k offset:0 atIndex:0]; [enc setBuffer:b.nk offset:0 atIndex:1]; [enc setBytes:&hr length:sizeof(hr) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(NH, S_tot, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }
                    struct { uint32_t S, nh, hd, ft; } rhp = { S_tot, NH, HD, 1u };
                    [enc setComputePipelineState:ctx.p_rhalf];
                    [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b_cos offset:0 atIndex:1]; [enc setBuffer:b_sin offset:0 atIndex:2]; [enc setBytes:&rhp length:sizeof(rhp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(NH, S_tot, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [enc setBuffer:b_k offset:0 atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(NH, S_tot, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                    ctx.encode_sdpa(enc, b_q, 0, b_k, 0, b_v, 0, nil, b_att, S_tot, S_tot, S_tot, NH, NH, HD, 1.0f / std::sqrt(128.0f), 0u, 0u);
                    ctx.encode_linear(enc, b.to_out, b_att, 0, b_o, 0, S_tot);
                    struct { uint32_t M, H, hg, go, ut, gs; float al; }
                        rg1 = { S_tot, D, 1u, 2u * D, 0u, 0u, 1.0f }, rg2 = { S_tot, D, 1u, 5u * D, 0u, 0u, 1.0f };
                    [enc setComputePipelineState:ctx.p_res_g];
                    [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1]; [enc setBuffer:b_mod offset:0 atIndex:2]; [enc setBytes:&rg1 length:sizeof(rg1) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(S_tot * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    MtlDiffCtx::PreQuantProj mlp_p[2] = { { &b.gate_proj, b_g, 0u }, { &b.up_proj, b_u, 0u } };
                    ctx.encode_adaln_linears(enc, b_x, 0u, b.mlp_ln, nil, b_mod, b_n,
                                             S_tot, D, 1e-6f, true, true, false, true, true, 4u * D, 3u * D, 0u, mlp_p, 2u);
                    struct { uint32_t n, k; } ap = { S_tot * FFN, 2u }; /* Exact GeGLU! */
                    [enc setComputePipelineState:ctx.p_act_pair];
                    [enc setBuffer:b_g offset:0 atIndex:0]; [enc setBuffer:b_u offset:0 atIndex:1]; [enc setBuffer:b_g offset:0 atIndex:2]; [enc setBytes:&ap length:sizeof(ap) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(S_tot * FFN, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    ctx.encode_linear(enc, b.fc2, b_g, 0, b_o, 0, S_tot);
                    [enc setComputePipelineState:ctx.p_res_g];
                    [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1]; [enc setBuffer:b_mod offset:0 atIndex:2]; [enc setBytes:&rg2 length:sizeof(rg2) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(S_tot * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                if (teacache_thresh > 0.0f) {
                    [enc endEncoding];
                    id<MTLBlitCommandEncoder> blr = [cb blitCommandEncoder];
                    [blr copyFromBuffer:b_x sourceOffset:0 toBuffer:b_tea_res destinationOffset:0 size:img_byte_sz];
                    [blr endEncoding];
                    enc = [cb computeCommandEncoder];
                    struct { uint32_t M, H, hg, go, ut, gs; float al; } rgs = { N_img, D, 0u, 0u, 0u, 0u, -1.0f };
                    [enc setComputePipelineState:ctx.p_res_g];
                    [enc setBuffer:b_tea_res offset:0 atIndex:0]; [enc setBuffer:b_tea_snap offset:0 atIndex:1];
                    [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rgs length:sizeof(rgs) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(N_img * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    has_tea_res = true;
                }
            }

            ctx.encode_linear(enc, fin_norm_lin, b_c, 0, b_mo, 0, 1u);
            MtlDiffCtx::PreQuantProj out_p = { &fin_lin, b_vout, 0u };
            ctx.encode_adaln_linears(enc, b_x, 0u, nil, nil, b_mo, b_n,
                                     N_img, D, 1e-6f, false, false, false, true, true, 0u, D, 0u, &out_p, 1u);
            [enc endEncoding]; [cb commit];
            if (!ctx.wait_cb(cb, "ernie_step")) return 1;

            const float* vp = static_cast<const float*>([b_vout contents]);
            float dt = sig_nxt - sig;
            for (size_t i = 0; i < lat.size(); ++i) lat[i] += dt * vp[i];
        }
        tea_skips = tea.skipped;
        dit_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    }

    std::vector<float> out_rgb;
    double vae_dec_ms = 0.0;
    if (!run_mtl_flux2_vae_decode(ctx, vae_path, lat, H_img, W_img, out_rgb, vae_dec_ms)) return 1;
    bool ok = false;
    print_image_stats_and_save("ernie_image", "txt2img", qlabel, W_img, H_img, steps, dit_bytes,
                               te_ms, dit_load_ms, dit_ms, 0.0, vae_dec_ms,
                               out_rgb, out_path, psnr_ref, 0.0, ctx.has_m5_nax, ctx.force_nax_fp16, ok,
                               tea_skips, teacache_thresh, ctx.out_format);
    return ok ? 0 : 2;
}

/* ============================================================================
 * K. Pipeline 8: Qwen-Image-2.1 / Qwen-Image-2.1-Turbo
 *    (32 Single-Stream Blocks D=4096, 32x128, SwiGLU FFN=12288, Shared Global
 *     Scale-Only AdaLN + tanh Gate, Causal Text Prefix KV Cache, Centered 3D
 *     Pairwise RoPE [16,56,56], Qwen3-VL-8B TE, AutoencoderKLQwenImage21 64-ch)
 * ============================================================================ */
static bool run_mtl_qwen21_vae_decode(
    MtlDiffCtx& ctx, const std::string& vae_path, const std::vector<float>& lat_n64,
    uint32_t H_img, uint32_t W_img, std::vector<float>& out_rgb_hwc, double& dec_ms)
{
    static const float kQ21Mean[64] = {
        0.5126f, 0.7721f, -0.0631f, 1.3506f, -0.7855f, -2.1025f, -0.3458f, 1.3722f,
        1.8873f, -1.7177f, -0.6510f, 0.2732f, 0.7562f, -0.6163f, -1.0277f, 3.8363f,
        2.0210f, 0.0472f, 0.9320f, 2.0087f, 2.4954f, -0.1391f, -1.4249f, 1.8464f,
        -0.5236f, 1.2826f, 3.7046f, -1.3035f, 2.7286f, -1.4518f, -1.9036f, -1.9955f,
        -0.0342f, -1.0265f, -0.7636f, 3.0555f, 0.0746f, -3.0751f, -0.1076f, 1.7376f,
        -1.0914f, -1.9435f, -0.2784f, -1.3680f, 0.4809f, -0.4433f, 0.3764f, 0.5729f,
        -2.0595f, 1.0960f, -1.3260f, -2.0211f, -5.0179f, 0.5275f, 4.0162f, 1.8505f,
        0.3026f, 1.9373f, 1.4937f, 0.2632f, 0.5547f, -1.7121f, -0.1562f, 0.0304f
    };
    static const float kQ21Std[64] = {
        3.2001f, 3.2936f, 3.4321f, 3.0091f, 3.1061f, 4.0379f, 4.0705f, 3.7910f,
        3.0785f, 3.6500f, 3.9308f, 3.0904f, 2.8778f, 3.7675f, 3.7320f, 5.0756f,
        3.2864f, 4.0397f, 3.1317f, 4.0443f, 2.9249f, 3.9454f, 3.0988f, 4.2489f,
        3.4896f, 3.8513f, 3.9323f, 3.4719f, 3.7498f, 4.2830f, 3.5694f, 4.2467f,
        3.9037f, 3.2947f, 5.0770f, 3.5075f, 3.2700f, 3.4767f, 2.8063f, 5.1125f,
        3.5327f, 4.7833f, 3.1286f, 4.1819f, 3.8527f, 3.8312f, 3.5605f, 4.3875f,
        3.9624f, 4.0168f, 3.5643f, 4.0550f, 5.5614f, 4.2963f, 4.4080f, 3.4959f,
        3.8747f, 3.7608f, 3.5735f, 3.1490f, 3.7662f, 3.6746f, 3.4563f, 3.8161f
    };
    @autoreleasepool {
        auto t0 = std::chrono::steady_clock::now();
        SafetensorStore st;
        if (!st.index_path(vae_path)) return false;
        size_t tb = 0;

        float lmean[64], lstd[64];
        std::memcpy(lmean, kQ21Mean, sizeof(lmean));
        std::memcpy(lstd, kQ21Std, sizeof(lstd));
        JVal vcfg;
        if (read_json_file(vae_path + "/config.json", vcfg)) {
            if (const JVal* mv = vcfg.get("latents_mean"); mv && mv->kind == JVal::Arr && mv->arr.size() >= 64u)
                for (uint32_t c = 0; c < 64u; ++c) lmean[c] = static_cast<float>(mv->arr[c].num);
            if (const JVal* sv = vcfg.get("latents_std"); sv && sv->kind == JVal::Arr && sv->arr.size() >= 64u)
                for (uint32_t c = 0; c < 64u; ++c) lstd[c] = static_cast<float>(sv->arr[c].num);
        }

        const uint32_t H_lat = H_img / 16u, W_lat = W_img / 16u;
        std::vector<float> z_full(static_cast<size_t>(64u) * H_lat * W_lat);
        for (uint32_t y = 0; y < H_lat; ++y)
            for (uint32_t x = 0; x < W_lat; ++x) {
                const float* src = lat_n64.data() + static_cast<size_t>(y * W_lat + x) * 64u;
                for (uint32_t c = 0; c < 64u; ++c)
                    z_full[(static_cast<size_t>(c) * H_lat + y) * W_lat + x] = src[c] * lstd[c] + lmean[c];
            }

        auto run_res2d = [&](const std::string& p, id<MTLBuffer> bx, id<MTLBuffer> by,
                             id<MTLBuffer> bt1, id<MTLBuffer> bt2, uint32_t& C_cur, uint32_t h, uint32_t w) -> bool {
            @autoreleasepool {
                id<MTLBuffer> g1 = load_vec_f32_alias_mtl(ctx.dev, st, p + ".norm1.gamma", p + ".norm1.weight", tb);
                id<MTLBuffer> g2 = load_vec_f32_alias_mtl(ctx.dev, st, p + ".norm2.gamma", p + ".norm2.weight", tb);
                MtlConv2d c1, c2, sc;
                load_mtl_conv2d(ctx.dev, st, p + ".conv1", c1, tb);
                load_mtl_conv2d(ctx.dev, st, p + ".conv2", c2, tb);
                bool has_sc = has_conv2d_key(st, p + ".conv_shortcut");
                if (has_sc) load_mtl_conv2d(ctx.dev, st, p + ".conv_shortcut", sc, tb);

                uint32_t hw = h * w;
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                struct { uint32_t C, S, s; } wp1 = { c1.C_in, hw, 1u }, wp2 = { c2.C_in, hw, 1u };
                [enc setComputePipelineState:ctx.p_wrms];
                [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:g1 offset:0 atIndex:1]; [enc setBuffer:bt1 offset:0 atIndex:2]; [enc setBytes:&wp1 length:sizeof(wp1) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(hw, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                encode_conv2d(ctx, enc, c1, bt1, bt2, h, w, 1, 1, 1, 1, 1u);

                [enc setComputePipelineState:ctx.p_wrms];
                [enc setBuffer:bt2 offset:0 atIndex:0]; [enc setBuffer:g2 offset:0 atIndex:1]; [enc setBuffer:bt1 offset:0 atIndex:2]; [enc setBytes:&wp2 length:sizeof(wp2) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(hw, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                encode_conv2d(ctx, enc, c2, bt1, bt2, h, w, 1, 1, 1, 1, 1u);

                if (has_sc) {
                    encode_conv2d(ctx, enc, sc, bx, by, h, w, 0, 0, 0, 0, 1u);
                } else {
                    [enc endEncoding];
                    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                    [bl copyFromBuffer:bx sourceOffset:0 toBuffer:by destinationOffset:0 size:static_cast<size_t>(c2.C_out) * hw * 4u];
                    [bl endEncoding];
                    enc = [cb computeCommandEncoder];
                }
                struct { uint32_t M, H, hg, go, ut, gs; float al; } rg = { c2.C_out, hw, 0u, 0u, 0u, 0u, 1.0f };
                [enc setComputePipelineState:ctx.p_res_g];
                [enc setBuffer:by offset:0 atIndex:0]; [enc setBuffer:bt2 offset:0 atIndex:1]; [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rg length:sizeof(rg) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(c2.C_out * hw, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding]; [cb commit];
                if (!ctx.wait_cb(cb, "qwen21_vae_res2d")) return false;
                C_cur = c2.C_out;
                return true;
            }
        };

        auto decode_tile_2d = [&](const float* z_in, uint32_t th, uint32_t tw, std::vector<float>& tile_rgb) -> bool {
            uint32_t H_t = th * 16u, W_t = tw * 16u;
            /* Max activation size across stages: 288 * H_t * W_t (up_blocks.3 out -> up_blocks.4 in) */
            size_t max_act = std::max<size_t>(static_cast<size_t>(288u) * H_t * W_t, static_cast<size_t>(1152u) * (th * 4u) * (tw * 4u));
            id<MTLBuffer> b_a = ctx.alloc_f32(max_act), b_b = ctx.alloc_f32(max_act);
            id<MTLBuffer> b_t1 = ctx.alloc_f32(max_act), b_t2 = ctx.alloc_f32(max_act);
            id<MTLBuffer> b_orig = ctx.alloc_f32(max_act);
            if (!b_a || !b_b || !b_t1 || !b_t2 || !b_orig) return false;
            std::memcpy([b_a contents], z_in, static_cast<size_t>(64u) * th * tw * 4u);

            uint32_t h = th, w = tw, C = 1152u;
            {
                MtlConv2d pqc, cin;
                load_mtl_conv2d(ctx.dev, st, "post_quant_conv", pqc, tb);
                load_mtl_conv2d(ctx.dev, st, "decoder.conv_in", cin, tb);
                C = cin.C_out;
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                encode_conv2d(ctx, enc, pqc, b_a, b_b, h, w, 0, 0, 0, 0, 1u);
                encode_conv2d(ctx, enc, cin, b_b, b_a, h, w, 1, 1, 1, 1, 1u);
                [enc endEncoding]; [cb commit];
                if (!ctx.wait_cb(cb, "qwen21_vae_in")) return false;
            }
            /* Mid block: resnet0 -> single-head ChannelNorm+QKV attention -> resnet1 */
            if (!run_res2d("decoder.mid_block.resnets.0", b_a, b_b, b_t1, b_t2, C, h, w)) return false;
            std::swap(b_a, b_b);
            run_mtl_wan_mid_attn3d(ctx, st, "decoder.mid_block.attentions.0", b_a, C, 1u, h, w, tb);
            if (ctx.gpu_faulted) return false;
            if (!run_res2d("decoder.mid_block.resnets.1", b_a, b_b, b_t1, b_t2, C, h, w)) return false;
            std::swap(b_a, b_b);

            /* 5 Residual UpBlocks: temporal_upsample = [true, true, true, false, false] */
            static const uint32_t kFt[5] = { 2u, 2u, 2u, 1u, 1u };
            for (uint32_t bi = 0; bi < 5u; ++bi) {
                std::string bp = "decoder.up_blocks." + std::to_string(bi);
                uint32_t C_in_blk = C;
                bool has_up = has_conv2d_key(st, bp + ".upsampler.resample.1");
                if (has_up) {
                    id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                    [bl copyFromBuffer:b_a sourceOffset:0 toBuffer:b_orig destinationOffset:0 size:static_cast<size_t>(C_in_blk) * h * w * 4u];
                    [bl endEncoding]; [cb commit];
                    if (!ctx.wait_cb(cb, "qwen21_vae_copy")) return false;
                }
                for (uint32_t ri = 0; ri < 3u; ++ri) {
                    if (!run_res2d(bp + ".resnets." + std::to_string(ri), b_a, b_b, b_t1, b_t2, C, h, w)) return false;
                    std::swap(b_a, b_b);
                }
                if (has_up) {
                    MtlConv2d us; load_mtl_conv2d(ctx.dev, st, bp + ".upsampler.resample.1", us, tb);
                    uint32_t h2 = h * 2u, w2 = w * 2u;
                    id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    struct { uint32_t BC, H, W; } upp = { us.C_in, h, w };
                    [enc setComputePipelineState:ctx.p_up2x];
                    [enc setBuffer:b_a offset:0 atIndex:0]; [enc setBuffer:b_b offset:0 atIndex:1]; [enc setBytes:&upp length:sizeof(upp) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(us.C_in * h2 * w2, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    encode_conv2d(ctx, enc, us, b_b, b_a, h2, w2, 1, 1, 1, 1, 1u);

                    uint32_t ft = kFt[bi];
                    uint32_t repeats = (us.C_out * ft * 4u) / C_in_blk;
                    struct { uint32_t ci, co, H, W, ft, rep; } dp = { C_in_blk, us.C_out, h, w, ft, repeats };
                    [enc setComputePipelineState:ctx.p_q21_dup];
                    [enc setBuffer:b_orig offset:0 atIndex:0]; [enc setBuffer:b_a offset:0 atIndex:1]; [enc setBytes:&dp length:sizeof(dp) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(us.C_out * h2 * w2, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding]; [cb commit];
                    if (!ctx.wait_cb(cb, "qwen21_vae_up")) return false;
                    C = us.C_out; h = h2; w = w2;
                }
            }
            {
                id<MTLBuffer> ng = load_vec_f32_alias_mtl(ctx.dev, st, "decoder.norm_out.gamma", "decoder.norm_out.weight", tb);
                MtlConv2d cout; load_mtl_conv2d(ctx.dev, st, "decoder.conv_out", cout, tb);
                uint32_t hw = h * w;
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                struct { uint32_t C, S, s; } wp = { C, hw, 1u };
                [enc setComputePipelineState:ctx.p_wrms];
                [enc setBuffer:b_a offset:0 atIndex:0]; [enc setBuffer:ng offset:0 atIndex:1]; [enc setBuffer:b_b offset:0 atIndex:2]; [enc setBytes:&wp length:sizeof(wp) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(hw, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                encode_conv2d(ctx, enc, cout, b_b, b_a, h, w, 1, 1, 1, 1, 1u);
                [enc endEncoding]; [cb commit];
                if (!ctx.wait_cb(cb, "qwen21_vae_out")) return false;
            }
            const float* chw = static_cast<const float*>([b_a contents]);
            size_t hw = static_cast<size_t>(h) * w;
            tile_rgb.resize(hw * 3u);
            for (size_t i = 0; i < hw; ++i)
                for (uint32_t c = 0; c < 3u; ++c)
                    tile_rgb[i * 3u + c] = std::max(-1.0f, std::min(1.0f, chw[static_cast<size_t>(c) * hw + i])) * 0.5f + 0.5f;
            return true;
        };

        const uint64_t est_q21_bytes = static_cast<uint64_t>(5ULL) * 288ULL * H_img * W_img * 4ULL;
        const uint32_t q21_tile_lat = std::max(16u, ctx.tiled_vae.tile_lat / 2u);
        const uint32_t q21_ov_lat   = std::max(4u,  ctx.tiled_vae.overlap_lat / 2u);
        if (!be_vae_should_tile(ctx.dev, H_lat, W_lat, H_img, W_img, ctx.tiled_vae, 16u, est_q21_bytes)) {
            if (!decode_tile_2d(z_full.data(), H_lat, W_lat, out_rgb_hwc)) return false;
        } else {
            const auto y_starts = be_vae_tile_starts(H_lat, q21_tile_lat, q21_ov_lat);
            const auto x_starts = be_vae_tile_starts(W_lat, q21_tile_lat, q21_ov_lat);
            out_rgb_hwc.assign(static_cast<size_t>(H_img) * W_img * 3u, 0.0f);
            std::vector<float> w_acc(static_cast<size_t>(H_img) * W_img, 0.0f);
            for (size_t iy = 0u; iy < y_starts.size(); ++iy) {
                const uint32_t ty0 = y_starts[iy];
                const uint32_t th  = std::min(q21_tile_lat, H_lat - ty0);
                const auto wy_tab  = be_vae_feather_weights_1d(y_starts, iy, th, 16u);
                for (size_t ix = 0u; ix < x_starts.size(); ++ix) {
                    const uint32_t tx0 = x_starts[ix];
                    const uint32_t tw  = std::min(q21_tile_lat, W_lat - tx0);
                    const auto wx_tab  = be_vae_feather_weights_1d(x_starts, ix, tw, 16u);
                    std::vector<float> z_tile(static_cast<size_t>(64u) * th * tw);
                    for (uint32_t c = 0u; c < 64u; ++c)
                        for (uint32_t y = 0u; y < th; ++y)
                            std::memcpy(&z_tile[(static_cast<size_t>(c) * th + y) * tw],
                                        &z_full[(static_cast<size_t>(c) * H_lat + (ty0 + y)) * W_lat + tx0], tw * 4u);
                    std::vector<float> t_rgb;
                    if (!decode_tile_2d(z_tile.data(), th, tw, t_rgb)) return false;
                    const uint32_t py0 = ty0 * 16u, px0 = tx0 * 16u, pH = th * 16u, pW = tw * 16u;
                    for (uint32_t y = 0u; y < pH; ++y) {
                        const float wy = wy_tab[y];
                        for (uint32_t x = 0u; x < pW; ++x) {
                            const float ww = wy * wx_tab[x];
                            size_t di = static_cast<size_t>(py0 + y) * W_img + (px0 + x);
                            size_t si = static_cast<size_t>(y) * pW + x;
                            w_acc[di] += ww;
                            for (uint32_t c = 0u; c < 3u; ++c) out_rgb_hwc[di * 3u + c] += ww * t_rgb[si * 3u + c];
                        }
                    }
                }
            }
            for (size_t i = 0; i < w_acc.size(); ++i) {
                float inv = (w_acc[i] > 0.0f) ? (1.0f / w_acc[i]) : 1.0f;
                for (uint32_t c = 0u; c < 3u; ++c) out_rgb_hwc[i * 3u + c] *= inv;
            }
        }
        dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }
}

struct MtlQwen21Block {
    MtlLinear to_q, to_k, to_v, to_out, gate_layer, proj, mlp_out;
    id<MTLBuffer> nq = nil, nk = nil;
};

static int run_qwen_image21_pipeline_mtl(
    MtlDiffCtx& ctx, const std::string& dit_path, const std::string& te_path, const std::string& vae_path,
    const std::vector<int32_t>& tok_ids, uint32_t L_txt, uint32_t H_img, uint32_t W_img,
    uint32_t steps, float teacache_thresh, uint64_t seed, const std::string& requant,
    const std::string& out_path, const std::string& psnr_ref)
{
    const uint32_t D = 4096u, NH = 32u, HD = 128u, FFN = 12288u, TXT_D = 4096u;
    const uint32_t Hp = H_img / 16u, Wp = W_img / 16u, N_img = Hp * Wp, S_tot = L_txt + N_img;

    /* Qwen3-VL-8B text stack (36L, H=4096, I=12288, QH=32, KVH=8, HD=128, rope_theta=5e6, final norm).
     * run_causal_decoder_te_mtl runs non-clamping HDR BF16 NAX (M5) / scaled-FP16 (M1-M4) automatically. */
    MtlCausalTeCfg te_cfg;
    te_cfg.V = 151936u; te_cfg.H = TXT_D; te_cfg.I = 12288u; te_cfg.QH = 32u; te_cfg.KVH = 8u; te_cfg.HD = 128u; te_cfg.L = 36u;
    te_cfg.rope_theta = 5000000.0f; te_cfg.rms_eps = 1e-6f; te_cfg.apply_final_norm = true;
    id<MTLBuffer> b_txt_raw = ctx.alloc_f32(static_cast<size_t>(L_txt) * TXT_D);
    uint32_t te_dim = TXT_D;
    double te_ms = 0.0;
    if (!run_causal_decoder_te_mtl(ctx, te_path, te_cfg, tok_ids, L_txt, b_txt_raw, te_dim, te_ms)) return 1;

    DetRng rng(seed);
    std::vector<float> lat_n64(static_cast<size_t>(N_img) * 64u);
    rng.fill_randn(lat_n64.data(), lat_n64.size());

    double dit_load_ms = 0.0, dit_ms = 0.0;
    size_t dit_bytes = 0;
    uint32_t tea_skips = 0u;
    const char* qlabel = "MFLUX-Q6";

    @autoreleasepool {
        auto tl0 = std::chrono::steady_clock::now();
        SafetensorStore st;
        if (!st.index_path(dit_path)) return 1;

        MtlLinear img_in, txt_in1, txt_in2, t1, t2, mod_lin, norm_out_lin, proj_out;
        /* Qwen21ZeroCenterRMSNorm: effective scale = weight + 1.0 */
        id<MTLBuffer> txt_norm = load_vec_f32_mtl(ctx.dev, st, "txt_in.text_norm.weight", dit_bytes);
        if (txt_norm) {
            float* p = static_cast<float*>([txt_norm contents]);
            for (uint32_t c = 0; c < TXT_D; ++c) p[c] += 1.0f;
        }
        load_mtl_linear(ctx.dev, st, "txt_in.in_layer",  D, TXT_D, txt_in1, dit_bytes, requant, false);
        load_mtl_linear(ctx.dev, st, "txt_in.out_layer", D, D,     txt_in2, dit_bytes, requant, false);
        load_mtl_linear(ctx.dev, st, "img_in",           D, 64u,   img_in,  dit_bytes, requant, false);
        load_mtl_linear(ctx.dev, st, "time_text_embed.timestep_embedder.linear_1", D, 256u, t1, dit_bytes, "none", false);
        load_mtl_linear(ctx.dev, st, "time_text_embed.timestep_embedder.linear_2", D, D,    t2, dit_bytes, "none", false);
        load_mtl_linear_alias(ctx.dev, st, "modulation.layers.1", "modulation.1", 4u * D, D, mod_lin, dit_bytes, "none", false);
        load_mtl_linear(ctx.dev, st, "norm_out.linear",  D, D,   norm_out_lin, dit_bytes, "none", false);
        load_mtl_linear(ctx.dev, st, "proj_out",         64u, D, proj_out,     dit_bytes, "none", false);

        uint32_t n_blks = std::max(1u, count_indexed_blocks(st, "transformer_blocks.", ".attn.to_q", 64u));
        std::vector<MtlQwen21Block> blks(n_blks);
        for (uint32_t i = 0; i < n_blks; ++i) {
            std::string bp = "transformer_blocks." + std::to_string(i);
            load_mtl_linear(ctx.dev, st, bp + ".attn.to_q",     D, D, blks[i].to_q,   dit_bytes, requant, false);
            load_mtl_linear(ctx.dev, st, bp + ".attn.to_k",     D, D, blks[i].to_k,   dit_bytes, requant, false);
            load_mtl_linear(ctx.dev, st, bp + ".attn.to_v",     D, D, blks[i].to_v,   dit_bytes, requant, false);
            load_mtl_linear(ctx.dev, st, bp + ".attn.to_out.0", D, D, blks[i].to_out, dit_bytes, requant, false);
            blks[i].nq = load_vec_f32_mtl(ctx.dev, st, bp + ".attn.norm_q.weight", dit_bytes);
            blks[i].nk = load_vec_f32_mtl(ctx.dev, st, bp + ".attn.norm_k.weight", dit_bytes);
            load_mtl_linear(ctx.dev, st, bp + ".img_mlp.gate_layer", FFN, D,   blks[i].gate_layer, dit_bytes, requant, false);
            load_mtl_linear(ctx.dev, st, bp + ".img_mlp.proj",       FFN, D,   blks[i].proj,       dit_bytes, requant, false);
            load_mtl_linear(ctx.dev, st, bp + ".img_mlp.out",        D,   FFN, blks[i].mlp_out,    dit_bytes, requant, false);
        }
        dit_load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
        qlabel = weight_kind_str(blks[0].gate_layer.kind, blks[0].gate_layer.bits);

        /* Qwen21 3D Pairwise RoPE [16, 56, 56], theta=10000:
         *   text l in [0..L_txt-1]: (l, l, l)
         *   image (y, x):           (L_txt, y - (Hp - Hp/2), x - (Wp - Wp/2)) */
        int32_t y_start = -static_cast<int32_t>(Hp - Hp / 2u);
        int32_t x_start = -static_cast<int32_t>(Wp - Wp / 2u);
        std::vector<std::vector<float>> coords_t(L_txt, std::vector<float>(3, 0.0f));
        for (uint32_t l = 0; l < L_txt; ++l) coords_t[l] = { static_cast<float>(l), static_cast<float>(l), static_cast<float>(l) };
        std::vector<std::vector<float>> coords_i(N_img, std::vector<float>(3, 0.0f));
        for (uint32_t y = 0; y < Hp; ++y)
            for (uint32_t x = 0; x < Wp; ++x)
                coords_i[y * Wp + x] = { static_cast<float>(L_txt), static_cast<float>(y_start + static_cast<int32_t>(y)), static_cast<float>(x_start + static_cast<int32_t>(x)) };
        std::vector<float> hc_t, hs_t, hc_i, hs_i;
        host_build_nd_rope(coords_t, { 16u, 56u, 56u }, 10000.0, hc_t, hs_t);
        host_build_nd_rope(coords_i, { 16u, 56u, 56u }, 10000.0, hc_i, hs_i);
        id<MTLBuffer> b_cos_t = [ctx.dev newBufferWithBytes:hc_t.data() length:hc_t.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_sin_t = [ctx.dev newBufferWithBytes:hs_t.data() length:hs_t.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_cos_i = [ctx.dev newBufferWithBytes:hc_i.data() length:hc_i.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_sin_i = [ctx.dev newBufferWithBytes:hs_i.data() length:hs_i.size() * 4 options:MTLResourceStorageModeShared];

        /* Read Turbo sample_sigmas from parent model_index.json if available */
        std::vector<float> grid;
        {
            size_t sl = dit_path.find_last_of('/');
            std::string root = (sl == std::string::npos) ? "." : dit_path.substr(0, sl);
            JVal mi;
            if (read_json_file(root + "/model_index.json", mi)) {
                if (const JVal* ss = mi.get("sample_sigmas"); ss && ss->kind == JVal::Arr && !ss->arr.empty())
                    for (const auto& v : ss->arr) grid.push_back(static_cast<float>(v.num));
            }
        }
        std::vector<float> sigmas(steps + 1u);
        if (!grid.empty()) {
            if (steps == grid.size()) {
                for (uint32_t i = 0; i < steps; ++i) sigmas[i] = grid[i];
            } else {
                for (uint32_t i = 0; i < steps; ++i) {
                    double u = (steps == 1u) ? 0.0 : (static_cast<double>(i) * static_cast<double>(grid.size() - 1u) / static_cast<double>(steps - 1u));
                    size_t i0 = static_cast<size_t>(std::floor(u)), i1 = std::min(grid.size() - 1u, i0 + 1u);
                    double f = u - static_cast<double>(i0);
                    sigmas[i] = static_cast<float>(grid[i0] * (1.0 - f) + grid[i1] * f);
                }
            }
        } else {
            for (uint32_t i = 0; i < steps; ++i) sigmas[i] = 1.0f - static_cast<float>(i) / static_cast<float>(steps);
        }
        sigmas[steps] = 0.0f;

        /* Pre-allocate scratch & per-block cached Text Prefix K/V (causal_condition: t=0, invariant across steps!) */
        uint32_t M_max = std::max(L_txt, N_img);
        id<MTLBuffer> b_lat_in = ctx.alloc_f32(static_cast<size_t>(N_img) * 64u);
        id<MTLBuffer> b_x      = ctx.alloc_f32(static_cast<size_t>(M_max) * D);
        id<MTLBuffer> b_n      = ctx.alloc_f32(static_cast<size_t>(M_max) * D);
        id<MTLBuffer> b_q      = ctx.alloc_f32(static_cast<size_t>(M_max) * D);
        id<MTLBuffer> b_k      = ctx.alloc_f32(static_cast<size_t>(S_tot) * D);
        id<MTLBuffer> b_v      = ctx.alloc_f32(static_cast<size_t>(S_tot) * D);
        id<MTLBuffer> b_att    = ctx.alloc_f32(static_cast<size_t>(M_max) * D);
        id<MTLBuffer> b_o      = ctx.alloc_f32(static_cast<size_t>(M_max) * D);
        id<MTLBuffer> b_g      = ctx.alloc_f32(static_cast<size_t>(M_max) * FFN);
        id<MTLBuffer> b_u      = ctx.alloc_f32(static_cast<size_t>(M_max) * FFN);
        id<MTLBuffer> b_t256   = ctx.alloc_f32(256u), b_tmp = ctx.alloc_f32(D), b_temb = ctx.alloc_f32(D);
        id<MTLBuffer> b_mod    = ctx.alloc_f32(5u * D); /* [scale1, gate1, scale2, gate2, zeros(D)] */
        id<MTLBuffer> b_mo     = ctx.alloc_f32(2u * D); /* [scale_out, zeros(D)] */
        id<MTLBuffer> b_vout   = ctx.alloc_f32(static_cast<size_t>(N_img) * 64u);
        std::memset([b_mod contents], 0, 5u * D * 4u);
        std::memset([b_mo contents],  0, 2u * D * 4u);

        std::vector<id<MTLBuffer>> txt_k_cache(n_blks), txt_v_cache(n_blks);
        for (uint32_t i = 0; i < n_blks; ++i) {
            txt_k_cache[i] = ctx.alloc_f32(static_cast<size_t>(L_txt) * D);
            txt_v_cache[i] = ctx.alloc_f32(static_cast<size_t>(L_txt) * D);
        }

        auto td0 = std::chrono::steady_clock::now();

        /* 1. Compute Text Prefix K/V Cache ONCE at t = 0 (causal attention over text only;
         *    use NAX-FP16 for the one-shot L_txt prefix to preserve conditioning outlier fidelity). */
        {
            bool prev_fp16 = ctx.force_nax_fp16;
            ctx.force_nax_fp16 = true;
            host_timestep_sinusoidal(0.0f, 256u, static_cast<float*>([b_t256 contents]), false, false);
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            struct { uint32_t n, k; } uas = { D, 0u }, uag = { L_txt * D, 1u };
            ctx.encode_linear(enc, t1, b_t256, 0, b_tmp, 0, 1u);
            [enc setComputePipelineState:ctx.p_uact]; [enc setBuffer:b_tmp offset:0 atIndex:0]; [enc setBytes:&uas length:sizeof(uas) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ctx.encode_linear(enc, t2, b_tmp, 0, b_temb, 0, 1u);
            [enc setComputePipelineState:ctx.p_uact]; [enc setBuffer:b_temb offset:0 atIndex:0]; [enc setBytes:&uas length:sizeof(uas) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ctx.encode_linear(enc, mod_lin, b_temb, 0, b_mod, 0, 1u);

            struct { uint32_t M, H; float eps; uint32_t hw; } rpt = { L_txt, TXT_D, 1e-6f, 1u };
            [enc setComputePipelineState:ctx.p_rms];
            [enc setBuffer:b_txt_raw offset:0 atIndex:0]; [enc setBuffer:txt_norm offset:0 atIndex:1]; [enc setBuffer:b_n offset:0 atIndex:2]; [enc setBytes:&rpt length:sizeof(rpt) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(L_txt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ctx.encode_linear(enc, txt_in1, b_n, 0, b_o, 0, L_txt);
            [enc setComputePipelineState:ctx.p_uact]; [enc setBuffer:b_o offset:0 atIndex:0]; [enc setBytes:&uag length:sizeof(uag) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(L_txt * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ctx.encode_linear(enc, txt_in2, b_o, 0, b_x, 0, L_txt);

            for (uint32_t bi = 0; bi < n_blks; ++bi) {
                const auto& b = blks[bi];
                MtlDiffCtx::PreQuantProj qkv_p[3] = { { &b.to_q, b_q, 0u }, { &b.to_k, txt_k_cache[bi], 0u }, { &b.to_v, txt_v_cache[bi], 0u } };
                ctx.encode_adaln_linears(enc, b_x, 0u, nil, nil, b_mod, b_n,
                                         L_txt, D, 1e-6f, false, false, false, true, false, 0u, 4u * D, 0u, qkv_p, 3u);

                struct { uint32_t M, nh, hd; float eps; } hr = { L_txt, NH, HD, 1e-6f };
                [enc setComputePipelineState:ctx.p_hrms];
                [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b.nq offset:0 atIndex:1]; [enc setBytes:&hr length:sizeof(hr) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(NH, L_txt, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc setBuffer:txt_k_cache[bi] offset:0 atIndex:0]; [enc setBuffer:b.nk offset:0 atIndex:1]; [enc setBytes:&hr length:sizeof(hr) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(NH, L_txt, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                struct { uint32_t S, nh, hd; } rpp = { L_txt, NH, HD };
                [enc setComputePipelineState:ctx.p_rpair];
                [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b_cos_t offset:0 atIndex:1]; [enc setBuffer:b_sin_t offset:0 atIndex:2]; [enc setBytes:&rpp length:sizeof(rpp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(NH, L_txt, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [enc setBuffer:txt_k_cache[bi] offset:0 atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(NH, L_txt, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                ctx.encode_sdpa(enc, b_q, 0, txt_k_cache[bi], 0, txt_v_cache[bi], 0, nil, b_att, L_txt, L_txt, L_txt, NH, NH, HD, 1.0f / std::sqrt(128.0f), 1u, 0u);
                ctx.encode_linear(enc, b.to_out, b_att, 0, b_o, 0, L_txt);

                struct { uint32_t M, H, hg, go, ut, gs; float al; }
                    rg1 = { L_txt, D, 1u, D,      1u, 0u, 1.0f },
                    rg2 = { L_txt, D, 1u, 3u * D, 1u, 0u, 1.0f };
                [enc setComputePipelineState:ctx.p_res_g];
                [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1]; [enc setBuffer:b_mod offset:0 atIndex:2]; [enc setBytes:&rg1 length:sizeof(rg1) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(L_txt * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                MtlDiffCtx::PreQuantProj mlp_p[2] = { { &b.gate_layer, b_g, 0u }, { &b.proj, b_u, 0u } };
                ctx.encode_adaln_linears(enc, b_x, 0u, nil, nil, b_mod, b_n,
                                         L_txt, D, 1e-6f, false, false, false, true, false, 2u * D, 4u * D, 0u, mlp_p, 2u);
                struct { uint32_t n, k; } ap = { L_txt * FFN, 0u };
                [enc setComputePipelineState:ctx.p_act_pair];
                [enc setBuffer:b_g offset:0 atIndex:0]; [enc setBuffer:b_u offset:0 atIndex:1]; [enc setBuffer:b_g offset:0 atIndex:2]; [enc setBytes:&ap length:sizeof(ap) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(L_txt * FFN, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                ctx.encode_linear(enc, b.mlp_out, b_g, 0, b_o, 0, L_txt);
                [enc setComputePipelineState:ctx.p_res_g];
                [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1]; [enc setBuffer:b_mod offset:0 atIndex:2]; [enc setBytes:&rg2 length:sizeof(rg2) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(L_txt * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [enc endEncoding]; [cb commit];
            const bool pref_ok = ctx.wait_cb(cb, "qwen21_txt_prefix");
            ctx.force_nax_fp16 = prev_fp16;
            if (!pref_ok) return 1;
        }

        /* 2. Denoising Loop over Image Tokens Only (reusing cached Text K/V + DiffTeaCache!) */
        const size_t txt_kv_bytes = static_cast<size_t>(L_txt) * D * 4u;
        const size_t img_byte_sz = static_cast<size_t>(N_img) * D * 4u;
        id<MTLBuffer> b_tea_snap = (teacache_thresh > 0.0f) ? ctx.alloc_f32(static_cast<size_t>(N_img) * D) : nil;
        id<MTLBuffer> b_tea_res  = (teacache_thresh > 0.0f) ? ctx.alloc_f32(static_cast<size_t>(N_img) * D) : nil;
        DiffTeaCache tea;
        tea.reset(teacache_thresh, steps);
        bool has_tea_res = false;

        for (uint32_t st_i = 0; st_i < steps; ++st_i) {
            float sig = sigmas[st_i], sig_nxt = sigmas[st_i + 1u];
            host_timestep_sinusoidal(sig * 1000.0f, 256u, static_cast<float*>([b_t256 contents]), false, false);
            std::memcpy([b_lat_in contents], lat_n64.data(), lat_n64.size() * 4u);

            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            struct { uint32_t n, k; } uas = { D, 0u };
            ctx.encode_linear(enc, t1, b_t256, 0, b_tmp, 0, 1u);
            [enc setComputePipelineState:ctx.p_uact]; [enc setBuffer:b_tmp offset:0 atIndex:0]; [enc setBytes:&uas length:sizeof(uas) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ctx.encode_linear(enc, t2, b_tmp, 0, b_temb, 0, 1u);
            [enc setComputePipelineState:ctx.p_uact]; [enc setBuffer:b_temb offset:0 atIndex:0]; [enc setBytes:&uas length:sizeof(uas) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ctx.encode_linear(enc, mod_lin, b_temb, 0, b_mod, 0, 1u);
            ctx.encode_linear(enc, img_in, b_lat_in, 0, b_x, 0, N_img);

            bool skip_blocks = false;
            if (teacache_thresh > 0.0f) {
                struct { uint32_t M, H; float eps; uint32_t wb, hm, sco, sho, ms; }
                    lnp = { N_img, D, 1e-6f, 0u, 1u, 0u, 4u * D, 0u };
                [enc setComputePipelineState:ctx.p_ln_mod];
                [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:ctx.dummy offset:0 atIndex:1]; [enc setBuffer:ctx.dummy offset:0 atIndex:2];
                [enc setBuffer:b_mod offset:0 atIndex:3]; [enc setBuffer:b_n offset:0 atIndex:4]; [enc setBytes:&lnp length:sizeof(lnp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(N_img, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding]; [cb commit];
                if (!ctx.wait_cb(cb, "qwen21_teacache")) return 1;
                skip_blocks = tea.should_skip(st_i, static_cast<const float*>([b_n contents]), static_cast<size_t>(N_img) * D) && has_tea_res;
                cb = [ctx.queue commandBuffer];
                enc = [cb computeCommandEncoder];
            }

            if (skip_blocks) {
                struct { uint32_t M, H, hg, go, ut, gs; float al; } rgt = { N_img, D, 0u, 0u, 0u, 0u, 1.0f };
                [enc setComputePipelineState:ctx.p_res_g];
                [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_tea_res offset:0 atIndex:1];
                [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rgt length:sizeof(rgt) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(N_img * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                if (teacache_thresh > 0.0f) {
                    [enc endEncoding];
                    id<MTLBlitCommandEncoder> bls = [cb blitCommandEncoder];
                    [bls copyFromBuffer:b_x sourceOffset:0 toBuffer:b_tea_snap destinationOffset:0 size:img_byte_sz];
                    [bls endEncoding];
                    enc = [cb computeCommandEncoder];
                }

                for (uint32_t bi = 0; bi < n_blks; ++bi) {
                    const auto& b = blks[bi];
                    MtlDiffCtx::PreQuantProj qkv_p[3] = { { &b.to_q, b_q, 0u }, { &b.to_k, b_k, txt_kv_bytes }, { &b.to_v, b_v, txt_kv_bytes } };
                    ctx.encode_adaln_linears(enc, b_x, 0u, nil, nil, b_mod, b_n,
                                             N_img, D, 1e-6f, false, false, false, true, false, 0u, 4u * D, 0u, qkv_p, 3u);

                    struct { uint32_t M, nh, hd; float eps; } hr = { N_img, NH, HD, 1e-6f };
                    [enc setComputePipelineState:ctx.p_hrms];
                    [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b.nq offset:0 atIndex:1]; [enc setBytes:&hr length:sizeof(hr) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(NH, N_img, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [enc setBuffer:b_k offset:txt_kv_bytes atIndex:0]; [enc setBuffer:b.nk offset:0 atIndex:1]; [enc setBytes:&hr length:sizeof(hr) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(NH, N_img, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    struct { uint32_t S, nh, hd; } rpp = { N_img, NH, HD };
                    [enc setComputePipelineState:ctx.p_rpair];
                    [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b_cos_i offset:0 atIndex:1]; [enc setBuffer:b_sin_i offset:0 atIndex:2]; [enc setBytes:&rpp length:sizeof(rpp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(NH, N_img, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [enc setBuffer:b_k offset:txt_kv_bytes atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(NH, N_img, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                    [enc endEncoding];
                    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                    [bl copyFromBuffer:txt_k_cache[bi] sourceOffset:0 toBuffer:b_k destinationOffset:0 size:txt_kv_bytes];
                    [bl copyFromBuffer:txt_v_cache[bi] sourceOffset:0 toBuffer:b_v destinationOffset:0 size:txt_kv_bytes];
                    [bl endEncoding];
                    enc = [cb computeCommandEncoder];

                    ctx.encode_sdpa(enc, b_q, 0, b_k, 0, b_v, 0, nil, b_att, N_img, S_tot, S_tot, NH, NH, HD, 1.0f / std::sqrt(128.0f), 0u, 0u);
                    ctx.encode_linear(enc, b.to_out, b_att, 0, b_o, 0, N_img);

                    struct { uint32_t M, H, hg, go, ut, gs; float al; }
                        rg1 = { N_img, D, 1u, D,      1u, 0u, 1.0f },
                        rg2 = { N_img, D, 1u, 3u * D, 1u, 0u, 1.0f };
                    [enc setComputePipelineState:ctx.p_res_g];
                    [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1]; [enc setBuffer:b_mod offset:0 atIndex:2]; [enc setBytes:&rg1 length:sizeof(rg1) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(N_img * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    MtlDiffCtx::PreQuantProj mlp_p[2] = { { &b.gate_layer, b_g, 0u }, { &b.proj, b_u, 0u } };
                    ctx.encode_adaln_linears(enc, b_x, 0u, nil, nil, b_mod, b_n,
                                             N_img, D, 1e-6f, false, false, false, true, false, 2u * D, 4u * D, 0u, mlp_p, 2u);
                    struct { uint32_t n, k; } ap = { N_img * FFN, 0u };
                    [enc setComputePipelineState:ctx.p_act_pair];
                    [enc setBuffer:b_g offset:0 atIndex:0]; [enc setBuffer:b_u offset:0 atIndex:1]; [enc setBuffer:b_g offset:0 atIndex:2]; [enc setBytes:&ap length:sizeof(ap) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(N_img * FFN, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    ctx.encode_linear(enc, b.mlp_out, b_g, 0, b_o, 0, N_img);
                    [enc setComputePipelineState:ctx.p_res_g];
                    [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_o offset:0 atIndex:1]; [enc setBuffer:b_mod offset:0 atIndex:2]; [enc setBytes:&rg2 length:sizeof(rg2) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(N_img * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                if (teacache_thresh > 0.0f) {
                    [enc endEncoding];
                    id<MTLBlitCommandEncoder> blr = [cb blitCommandEncoder];
                    [blr copyFromBuffer:b_x sourceOffset:0 toBuffer:b_tea_res destinationOffset:0 size:img_byte_sz];
                    [blr endEncoding];
                    enc = [cb computeCommandEncoder];
                    struct { uint32_t M, H, hg, go, ut, gs; float al; } rgs = { N_img, D, 0u, 0u, 0u, 0u, -1.0f };
                    [enc setComputePipelineState:ctx.p_res_g];
                    [enc setBuffer:b_tea_res offset:0 atIndex:0]; [enc setBuffer:b_tea_snap offset:0 atIndex:1];
                    [enc setBuffer:ctx.dummy offset:0 atIndex:2]; [enc setBytes:&rgs length:sizeof(rgs) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(N_img * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    has_tea_res = true;
                }
            }

            /* norm_out: scale = norm_out.linear(SiLU(temb)) (b_temb already has SiLU applied!) */
            ctx.encode_linear(enc, norm_out_lin, b_temb, 0, b_mo, 0, 1u);
            MtlDiffCtx::PreQuantProj out_p = { &proj_out, b_vout, 0u };
            ctx.encode_adaln_linears(enc, b_x, 0u, nil, nil, b_mo, b_n,
                                     N_img, D, 1e-6f, false, false, false, true, false, 0u, D, 0u, &out_p, 1u);
            [enc endEncoding]; [cb commit];
            if (!ctx.wait_cb(cb, "qwen21_step")) return 1;

            const float* vp = static_cast<const float*>([b_vout contents]);
            float dt = sig_nxt - sig;
            for (size_t i = 0; i < lat_n64.size(); ++i) lat_n64[i] += dt * vp[i];
        }
        tea_skips = tea.skipped;
        dit_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    }

    std::vector<float> out_rgb;
    double vae_dec_ms = 0.0;
    if (!run_mtl_qwen21_vae_decode(ctx, vae_path, lat_n64, H_img, W_img, out_rgb, vae_dec_ms)) return 1;
    bool ok = false;
    print_image_stats_and_save("qwen_image21", "txt2img", qlabel, W_img, H_img, steps, dit_bytes,
                               te_ms, dit_load_ms, dit_ms, 0.0, vae_dec_ms,
                               out_rgb, out_path, psnr_ref, 0.0, ctx.has_m5_nax, ctx.force_nax_fp16, ok,
                               tea_skips, teacache_thresh, ctx.out_format);
    return ok ? 0 : 2;
}

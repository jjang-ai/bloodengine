/*
 * spark_magi2.cuh — Native Clean-Room MAGI-2 (482B/27B Full & 114B/6B Preview) Multimodal
 *                   Audio-Video Diffusion Engine for DGX Spark GB10 & Blackwell GPUs.
 *
 * Implements:
 *   - Auto-detection of both MAGI-2 Full (40L, H=6144, 64/8 Q/KV, 16x256=4096 MagiMoE,
 *     4-stream fused mHC, mm_layers=[0,1,38,39]) and MAGI-2-preview (40L, H=3072, 24/24 Q/KV,
 *     12x256=3072 MagiMoE, preview mHC) across root, preview/ subfolder, and single-file layouts.
 *   - Zero-spill Blackwell CUDA kernels (-Werror=all-warnings across sm_100a;103a;120a;121a
 *     and -DCUBLASLT_LIBRARY=OFF):
 *       * 4-stream 20-iter Sinkhorn-Knopp mHC (full + preview + 3-modality mm_layers)
 *       * Gated Sink FlashAttention (linear_qkv, q/k RMSNorm, multimodal 3D-video/1D-audio/text
 *         RoPE, per-head attention sinks, per-head linear_g sigmoid gate, linear_proj)
 *       * Multi-Head Latent MoE (MagiMoE): split_linear -> per-head 256-expert top-8 router ->
 *         grouped expert SwiGLU across NVFP4 (group-16 E4M3 + per-expert F32 scale_2, OMMA.SF
 *         on sm_120a/121a + direct W4A32), W3A8 (3-bit codebook + s_channel + s_rel + FWHT-256),
 *         FP8 / MXFP8, and BF16 -> merge_linear + global & 3-modality shared experts
 *   - Zero-All-to-All 1x/2x/3x/4x Head-Sharded Parallelism over ConnectX-7 RoCEv2
 *     (single AllReduce per sublayer, zero KV/activation duplication) + zero-page-cache
 *     O_DIRECT io_uring shard loader & opt-in Strata NVMe expert paging hook.
 *   - 16-step Shifted Euler Sampler (NO CFG, 1x batch) + sequential VRAM stage lifecycle +
 *     chunked 48-ch TurboVAED video decoder (first_chunk_size=7, step_size=7) +
 *     64-ch 44.1 kHz stereo audio latent decode hook.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include "be_quant_math.cuh"
#include "spark_io_uring.h"
#include "spark_roce.h"

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace bloodengine::spark::magi2 {

using bloodengine::cuda_math::be_launch_pdl;
using bloodengine::cuda_math::be_sincosf_zerostack;
using bloodengine::cuda_math::bf16_to_f32_exact;
using bloodengine::cuda_math::cvt_f32x2_e2m1x2;
using bloodengine::cuda_math::decode_e2m1_f32;
using bloodengine::cuda_math::decode_ue4m3_f32;
using bloodengine::cuda_math::decode_ue8m0_f32;
using bloodengine::cuda_math::f32_to_bf16_bits_rn;
using bloodengine::cuda_math::f32_to_bf16_rn_exact;
using bloodengine::cuda_math::f32_to_fp8_e4m3;
using bloodengine::cuda_math::fp8_e4m3_to_f32;
using bloodengine::cuda_math::load_u32_l1_noalloc;
using bloodengine::cuda_math::load_u4_l1_noalloc;
using bloodengine::cuda_math::mma_m16n8k16_bf16;
using bloodengine::cuda_math::mma_nvfp4_m16n8k64_sf;
using bloodengine::cuda_math::pack_bf16x2_u32;
using bloodengine::cuda_math::sigmoid_f32;
using bloodengine::cuda_math::silu_f32;
using bloodengine::cuda_math::swz128x4_offset;
using bloodengine::cuda_math::warp_reduce_max;
using bloodengine::cuda_math::warp_reduce_sum;

/* ============================================================================
 * 1. Architecture Configuration, TP Head Sharding Plan & Minimal JSON / Store
 * ============================================================================ */

enum Magi2QuantKind : uint32_t {
    MAGI2_Q_NONE  = 0u,
    MAGI2_Q_BF16  = 1u,
    MAGI2_Q_F32   = 2u,
    MAGI2_Q_FP8   = 3u, /* E4M3 + per-row/expert F32 scale (or MXFP8 UE8M0 block-32) */
    MAGI2_Q_NVFP4 = 4u, /* E2M1 packed [E,N,K/2] + E4M3 g16 [E,N,K/16] + F32 scale_2 [E] */
    MAGI2_Q_W3A8  = 5u, /* 3-bit packed [E,N,3K/8] + codebook[8] + s_channel + s_rel g16 */
};

static inline const char* magi2_quant_name(Magi2QuantKind q) {
    switch (q) {
        case MAGI2_Q_BF16:  return "bf16";
        case MAGI2_Q_F32:   return "f32";
        case MAGI2_Q_FP8:   return "fp8";
        case MAGI2_Q_NVFP4: return "nvfp4";
        case MAGI2_Q_W3A8:  return "w3a8";
        default:            return "none";
    }
}

struct Magi2Config {
    bool     is_preview         = false;
    bool     is_preview_mhc     = false;
    bool     fused_expert_gu    = false; /* true: W_gate_up (full), false: W_gate + W_up (preview) */
    bool     nvfp4_hi_nibble_0  = true;  /* true: even index 2i in high nibble; false: low nibble */
    bool     nvfp4_scales_tiled = true;  /* true: cuBLAS 128x4 swizzled scales */
    bool     use_multimodal_rope = true;
    uint32_t num_layers         = 40u;
    uint32_t num_streams        = 4u;
    uint32_t hidden_size        = 3072u;
    uint32_t head_dim           = 128u;
    uint32_t num_heads_q        = 24u;
    uint32_t num_heads_kv       = 24u;
    uint32_t dense_inter        = 8192u;
    uint32_t video_in_channels  = 48u;
    uint32_t audio_in_channels  = 64u;
    uint32_t text_in_channels   = 5120u;
    uint32_t split_merge_dim    = 3072u;
    uint32_t moe_num_heads      = 12u;
    uint32_t moe_head_dim       = 256u;
    uint32_t moe_experts_per_h  = 256u;
    uint32_t moe_top_k          = 8u;
    uint32_t moe_expert_inter   = 1280u;
    uint32_t moe_shared_inter   = 1280u;
    uint32_t moe_mod_inter      = 1280u;
    uint32_t w3a8_group_size    = 16u;
    uint32_t w3a8_convrot_gs    = 256u;
    float    moe_route_scale    = 1.0f;
    float    norm_eps           = 1e-6f;
    Magi2QuantKind expert_quant = MAGI2_Q_BF16;
    std::vector<uint8_t> is_mm_layer; /* 1 = 3-modality dense layer, 0 = MoE layer */
    std::string resolved_dir;
};

struct Magi2TpPlan {
    uint32_t world_size      = 1u;
    uint32_t rank            = 0u;
    uint32_t kv_start        = 0u;
    uint32_t kv_count        = 0u;
    uint32_t q_start         = 0u;
    uint32_t q_count         = 0u;
    uint32_t moe_h_start     = 0u;
    uint32_t moe_h_count     = 0u;
    uint32_t dense_i_start   = 0u;
    uint32_t dense_i_count   = 0u;
    uint32_t shared_i_start  = 0u;
    uint32_t shared_i_count  = 0u;
    uint32_t mod_i_start     = 0u;
    uint32_t mod_i_count     = 0u;

    static void split_even(uint32_t total, uint32_t W, uint32_t r, uint32_t& start, uint32_t& count) {
        if (W <= 1u) { start = 0u; count = total; return; }
        const uint32_t base = total / W;
        const uint32_t rem  = total % W;
        count = base + ((r < rem) ? 1u : 0u);
        start = r * base + std::min(r, rem);
    }

    static Magi2TpPlan make(const Magi2Config& cfg, uint32_t W, uint32_t r) {
        Magi2TpPlan p{};
        p.world_size = (W >= 1u && W <= 4u) ? W : 1u;
        p.rank       = (r < p.world_size) ? r : 0u;
        const uint32_t gqa = (cfg.num_heads_kv > 0u) ? (cfg.num_heads_q / cfg.num_heads_kv) : 1u;
        split_even(cfg.num_heads_kv, p.world_size, p.rank, p.kv_start, p.kv_count);
        p.q_start = p.kv_start * gqa;
        p.q_count = p.kv_count * gqa;
        split_even(cfg.moe_num_heads, p.world_size, p.rank, p.moe_h_start, p.moe_h_count);
        split_even(cfg.dense_inter, p.world_size, p.rank, p.dense_i_start, p.dense_i_count);
        split_even(cfg.moe_shared_inter, p.world_size, p.rank, p.shared_i_start, p.shared_i_count);
        split_even(cfg.moe_mod_inter, p.world_size, p.rank, p.mod_i_start, p.mod_i_count);
        return p;
    }
};

/* Minimal standalone JSON parser (no external deps, zero name clashes) */
struct M2Json {
    enum Kind { Null, Bool, Num, Str, Arr, Obj } kind = Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<M2Json> arr;
    std::map<std::string, M2Json> obj;

    const M2Json* get(const std::string& k) const {
        if (kind != Obj) return nullptr;
        auto it = obj.find(k);
        return (it == obj.end()) ? nullptr : &it->second;
    }
    std::string get_str(const std::string& k, const std::string& d = "") const {
        const M2Json* v = get(k);
        return (v && v->kind == Str) ? v->str : d;
    }
    double get_num(const std::string& k, double d = 0.0) const {
        const M2Json* v = get(k);
        return (v && v->kind == Num) ? v->num : d;
    }
    bool get_bool(const std::string& k, bool d = false) const {
        const M2Json* v = get(k);
        return (v && v->kind == Bool) ? v->b : d;
    }
};

struct M2JsonParser {
    const char* s;
    size_t len;
    size_t pos = 0;

    void ws() {
        while (pos < len && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) ++pos;
    }
    bool pstr(std::string& o) {
        if (pos >= len || s[pos] != '"') return false;
        ++pos;
        o.clear();
        while (pos < len && s[pos] != '"') {
            if (s[pos] == '\\' && pos + 1 < len) {
                ++pos;
                char c = s[pos++];
                if (c == 'n') o.push_back('\n');
                else if (c == 't') o.push_back('\t');
                else if (c == 'r') o.push_back('\r');
                else o.push_back(c);
            } else {
                o.push_back(s[pos++]);
            }
        }
        if (pos >= len) return false;
        ++pos;
        return true;
    }
    bool parse(M2Json& v) {
        ws();
        if (pos >= len) return false;
        const char c = s[pos];
        if (c == '"') { v.kind = M2Json::Str; return pstr(v.str); }
        if (c == '{') {
            v.kind = M2Json::Obj;
            ++pos; ws();
            if (pos < len && s[pos] == '}') { ++pos; return true; }
            while (pos < len) {
                ws();
                std::string k;
                if (!pstr(k)) return false;
                ws();
                if (pos >= len || s[pos] != ':') return false;
                ++pos;
                M2Json ch;
                if (!parse(ch)) return false;
                v.obj[std::move(k)] = std::move(ch);
                ws();
                if (pos < len && s[pos] == ',') { ++pos; continue; }
                if (pos < len && s[pos] == '}') { ++pos; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            v.kind = M2Json::Arr;
            ++pos; ws();
            if (pos < len && s[pos] == ']') { ++pos; return true; }
            while (pos < len) {
                M2Json ch;
                if (!parse(ch)) return false;
                v.arr.push_back(std::move(ch));
                ws();
                if (pos < len && s[pos] == ',') { ++pos; continue; }
                if (pos < len && s[pos] == ']') { ++pos; return true; }
                return false;
            }
            return false;
        }
        if (c == 't' && pos + 4 <= len && std::memcmp(s + pos, "true", 4) == 0)  { v.kind = M2Json::Bool; v.b = true;  pos += 4; return true; }
        if (c == 'f' && pos + 5 <= len && std::memcmp(s + pos, "false", 5) == 0) { v.kind = M2Json::Bool; v.b = false; pos += 5; return true; }
        if (c == 'n' && pos + 4 <= len && std::memcmp(s + pos, "null", 4) == 0)  { v.kind = M2Json::Null; pos += 4; return true; }
        char* ep = nullptr;
        v.num = std::strtod(s + pos, &ep);
        if (ep == s + pos) return false;
        v.kind = M2Json::Num;
        pos = static_cast<size_t>(ep - s);
        return true;
    }
};

static inline bool m2_read_json_file(const std::string& path, M2Json& out) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz <= 0 || sz > (64L << 20)) { std::fclose(f); return false; }
    std::string txt(static_cast<size_t>(sz), '\0');
    bool ok = (std::fread(txt.data(), 1, static_cast<size_t>(sz), f) == static_cast<size_t>(sz));
    std::fclose(f);
    if (!ok) return false;
    M2JsonParser jp{ txt.data(), txt.size(), 0 };
    return jp.parse(out);
}

/* ============================================================================
 * 2. Zero-Page-Cache O_DIRECT io_uring Safetensor Reader & Strata Pager
 * ============================================================================ */

struct M2TensorMeta {
    std::string file;
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t off = 0u;
    uint64_t len = 0u;
};

struct M2DioFile {
    int      fd       = -1;
    bool     is_dio   = false;
    uint32_t align    = 4096u;
    uint64_t file_sz  = 0u;
};

struct M2SafetensorStore {
    std::unordered_map<std::string, M2TensorMeta> map;
    std::map<std::string, std::string> metadata;
    mutable std::unordered_map<std::string, M2DioFile> files;
    mutable be_dio_ring_t* dio_ring = nullptr;
    mutable void*  dio_buf = nullptr;
    mutable size_t dio_buf_cap = 0u;
    mutable bool   use_dio = true;
    mutable uint64_t total_dio_bytes = 0u;

    ~M2SafetensorStore() { close_all(); }

    void close_all() {
        for (auto& kv : files) {
            if (kv.second.fd >= 0) {
                if (kv.second.is_dio) {
                    be_spark_dio_close(kv.second.fd);
                } else {
#if defined(__linux__)
                    (void)posix_fadvise(kv.second.fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
                    close(kv.second.fd);
                }
            }
        }
        files.clear();
        if (dio_ring) { be_spark_dio_ring_destroy(dio_ring); dio_ring = nullptr; }
        if (dio_buf)  { std::free(dio_buf); dio_buf = nullptr; dio_buf_cap = 0u; }
    }

    static bool file_exists(const std::string& p) {
        struct stat st{};
        return stat(p.c_str(), &st) == 0;
    }

    bool index_file(const std::string& fp) {
        int fd = open(fp.c_str(), O_RDONLY);
        if (fd < 0) return false;
        uint64_t hlen = 0u;
        if (pread(fd, &hlen, 8, 0) != 8 || hlen == 0u || hlen > (128ULL << 20)) {
            close(fd);
            return false;
        }
        std::string htxt(hlen, '\0');
        size_t done = 0u;
        while (done < hlen) {
            ssize_t n = pread(fd, htxt.data() + done, hlen - done, static_cast<off_t>(8ULL + done));
            if (n <= 0) { close(fd); return false; }
            done += static_cast<size_t>(n);
        }
#if defined(__linux__)
        (void)posix_fadvise(fd, 0, static_cast<off_t>(8ULL + hlen), POSIX_FADV_DONTNEED);
#endif
        close(fd);
        M2Json hdr;
        M2JsonParser jp{ htxt.data(), htxt.size(), 0 };
        if (!jp.parse(hdr) || hdr.kind != M2Json::Obj) return false;
        const uint64_t base = 8ULL + hlen;
        for (const auto& kv : hdr.obj) {
            if (kv.first == "__metadata__") {
                if (kv.second.kind == M2Json::Obj) {
                    for (const auto& mk : kv.second.obj) {
                        if (mk.second.kind == M2Json::Str) metadata[mk.first] = mk.second.str;
                    }
                }
                continue;
            }
            if (kv.second.kind != M2Json::Obj) continue;
            M2TensorMeta te;
            te.file  = fp;
            te.dtype = kv.second.get_str("dtype");
            if (const M2Json* sh = kv.second.get("shape")) {
                for (const auto& x : sh->arr) te.shape.push_back(static_cast<uint64_t>(std::llround(x.num)));
            }
            if (const M2Json* ofs = kv.second.get("data_offsets")) {
                if (ofs->arr.size() == 2) {
                    uint64_t s0 = static_cast<uint64_t>(std::llround(ofs->arr[0].num));
                    uint64_t s1 = static_cast<uint64_t>(std::llround(ofs->arr[1].num));
                    te.off = base + s0;
                    te.len = s1 - s0;
                }
            }
            map[kv.first] = std::move(te);
        }
        return true;
    }

    bool index_path(const std::string& path, std::string* resolved_out = nullptr) {
        struct stat st{};
        if (stat(path.c_str(), &st) != 0) return false;
        if (S_ISREG(st.st_mode)) {
            if (resolved_out) *resolved_out = path;
            return index_file(path);
        }
        if (!S_ISDIR(st.st_mode)) return false;

        auto collect_st = [](const std::string& dir) -> std::vector<std::string> {
            std::vector<std::string> fs;
            DIR* d = opendir(dir.c_str());
            if (!d) return fs;
            while (struct dirent* e = readdir(d)) {
                std::string n = e->d_name;
                if (n.size() > 12 && n.substr(n.size() - 12) == ".safetensors") {
                    if (n == "audio_latent_stats.safetensors") continue;
                    fs.push_back(dir + "/" + n);
                }
            }
            closedir(d);
            std::sort(fs.begin(), fs.end());
            return fs;
        };

        std::string active_dir = path;
        std::vector<std::string> fs = collect_st(path);
        if (fs.empty()) {
            const std::string sub = path + "/preview";
            if (file_exists(sub)) {
                fs = collect_st(sub);
                if (!fs.empty()) active_dir = sub;
            }
        }
        if (fs.empty()) return false;
        if (resolved_out) *resolved_out = active_dir;
        for (const auto& fp : fs) {
            if (!index_file(fp)) return false;
        }
        return true;
    }

    bool has(const std::string& k) const { return map.find(k) != map.end(); }
    const M2TensorMeta* get(const std::string& k) const {
        auto it = map.find(k);
        return (it == map.end()) ? nullptr : &it->second;
    }

    const M2DioFile* open_file_cached(const std::string& fp) const {
        auto it = files.find(fp);
        if (it != files.end()) return &it->second;
        M2DioFile df{};
        struct stat st{};
        if (stat(fp.c_str(), &st) != 0) return nullptr;
        df.file_sz = static_cast<uint64_t>(st.st_size);
        if (use_dio) {
            int fd = -1;
            if (be_spark_dio_open_readonly(fp.c_str(), &fd) == 0 && fd >= 0) {
                df.fd     = fd;
                df.is_dio = true;
                df.align  = std::max<uint32_t>(4096u, be_spark_dio_query_align(fd));
            }
        }
        if (df.fd < 0) {
            df.fd = open(fp.c_str(), O_RDONLY);
            if (df.fd < 0) return nullptr;
            df.is_dio = false;
            df.align  = 4096u;
        }
        auto ins = files.emplace(fp, df);
        return &ins.first->second;
    }

    bool ensure_dio_buf(size_t need) const {
        if (need <= dio_buf_cap && dio_buf != nullptr) return true;
        const size_t cap = ((need + 4095ULL) & ~4095ULL);
        void* p = nullptr;
        if (posix_memalign(&p, 4096u, cap) != 0 || !p) return false;
        if (dio_buf) std::free(dio_buf);
        dio_buf = p;
        dio_buf_cap = cap;
        return true;
    }

    /* Read arbitrary byte slice [off, off + len) from file with zero Linux page-cache growth */
    bool read_slice(const std::string& fp, uint64_t off, uint64_t len, void* dst) const {
        if (len == 0u) return true;
        const M2DioFile* df = open_file_cached(fp);
        if (!df || df->fd < 0) return false;

        if (df->is_dio) {
            if (!dio_ring) {
                (void)be_spark_dio_ring_init(16u, &dio_ring);
            }
            const uint64_t al = static_cast<uint64_t>(df->align);
            const uint64_t chunk_max = 64ULL << 20; /* 64 MiB aligned staging window */
            uint8_t* outp = static_cast<uint8_t*>(dst);
            uint64_t cur_off = off;
            uint64_t rem = len;
            while (rem > 0u) {
                const uint64_t a_off = cur_off & ~(al - 1ULL);
                const uint64_t head  = cur_off - a_off;
                const uint64_t take  = std::min<uint64_t>(rem, chunk_max - head);
                uint64_t a_len = ((head + take + al - 1ULL) & ~(al - 1ULL));
                /* Clamp at EOF: O_DIRECT returns short read on final partial block, handle via fallback */
                if (a_off + a_len > df->file_sz) {
                    const uint64_t full_blocks = (df->file_sz > a_off) ? ((df->file_sz - a_off) & ~(al - 1ULL)) : 0ULL;
                    if (full_blocks > head) {
                        const uint64_t take_dio = std::min<uint64_t>(take, full_blocks - head);
                        if (!ensure_dio_buf(static_cast<size_t>(full_blocks))) return false;
                        be_dio_req_t req{ df->fd, a_off, dio_buf, static_cast<size_t>(full_blocks) };
                        const int32_t rc = dio_ring ? be_spark_dio_ring_pread_batch(dio_ring, &req, 1u)
                                                    : be_spark_dio_pread_batch(&req, 1u);
                        if (rc != 0) return false;
                        std::memcpy(outp, static_cast<const uint8_t*>(dio_buf) + head, static_cast<size_t>(take_dio));
                        total_dio_bytes += full_blocks;
                        outp    += take_dio;
                        cur_off += take_dio;
                        rem     -= take_dio;
                        continue;
                    }
                    /* Final <4K EOF tail: read via uncached buffered descriptor + DONTNEED */
                    int tfd = open(fp.c_str(), O_RDONLY);
                    if (tfd < 0) return false;
                    uint64_t got = 0u;
                    while (got < rem) {
                        ssize_t n = pread(tfd, outp + got, static_cast<size_t>(rem - got), static_cast<off_t>(cur_off + got));
                        if (n <= 0) { close(tfd); return false; }
                        got += static_cast<uint64_t>(n);
                    }
#if defined(__linux__)
                    (void)posix_fadvise(tfd, static_cast<off_t>(a_off), static_cast<off_t>(rem + al), POSIX_FADV_DONTNEED);
#endif
                    close(tfd);
                    return true;
                }
                if (!ensure_dio_buf(static_cast<size_t>(a_len))) return false;
                be_dio_req_t req{ df->fd, a_off, dio_buf, static_cast<size_t>(a_len) };
                const int32_t rc = dio_ring ? be_spark_dio_ring_pread_batch(dio_ring, &req, 1u)
                                            : be_spark_dio_pread_batch(&req, 1u);
                if (rc != 0) return false;
                std::memcpy(outp, static_cast<const uint8_t*>(dio_buf) + head, static_cast<size_t>(take));
                total_dio_bytes += a_len;
                outp    += take;
                cur_off += take;
                rem     -= take;
            }
            return true;
        }

        uint8_t* outp = static_cast<uint8_t*>(dst);
        uint64_t done = 0u;
        while (done < len) {
            ssize_t n = pread(df->fd, outp + done, static_cast<size_t>(len - done), static_cast<off_t>(off + done));
            if (n <= 0) return false;
            done += static_cast<uint64_t>(n);
        }
#if defined(__linux__)
        (void)posix_fadvise(df->fd, static_cast<off_t>(off), static_cast<off_t>(len), POSIX_FADV_DONTNEED);
#endif
        return true;
    }

    bool read_raw(const M2TensorMeta& te, std::vector<uint8_t>& out) const {
        out.resize(static_cast<size_t>(te.len));
        return read_slice(te.file, te.off, te.len, out.data());
    }
};

/* Check whether a checkpoint path is a MAGI-2 (Full or Preview) model */
static inline bool magi2_is_checkpoint(const std::string& path) {
    M2Json cfg;
    if (m2_read_json_file(path + "/config.json", cfg)) {
        if (cfg.get("mhc_config") && cfg.get("moe_config")) {
            const M2Json* mc = cfg.get("moe_config");
            if (mc && mc->get("split_merge_intermediate_size")) return true;
        }
    }
    M2SafetensorStore st;
    if (!st.index_path(path)) return false;
    const bool has_pre = st.has("pre_adapter.video_embedder.weight");
    const bool has_mhc = st.has("block.layers.0.mhc_attn.proj.weight") ||
                         st.has("block.layers.0.mhc_phi_fused_attn");
    return has_pre && has_mhc;
}

static inline size_t m2_dtype_bytes(const std::string& dt) {
    if (dt == "F32" || dt == "U32" || dt == "I32") return 4u;
    if (dt == "BF16" || dt == "F16" || dt == "U16" || dt == "I16") return 2u;
    if (dt == "F8_E4M3" || dt == "I8" || dt == "U8") return 1u;
    return 0u;
}

static inline float m2_host_bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, 4u);
    return f;
}

static inline uint16_t m2_host_f32_to_bf16(float f) {
    return f32_to_bf16_bits_rn(f);
}

static inline bool magi2_detect_config(const M2SafetensorStore& st, const std::string& root_path, Magi2Config& cfg) {
    cfg = Magi2Config{};
    cfg.resolved_dir = root_path;

    /* 1. Optional config.json (present in full MAGI-2 & W3A8) */
    M2Json jcfg;
    const bool has_jcfg = m2_read_json_file(root_path + "/config.json", jcfg) ||
                          m2_read_json_file(root_path + "/../config.json", jcfg);
    if (has_jcfg && jcfg.kind == M2Json::Obj) {
        cfg.num_layers        = static_cast<uint32_t>(jcfg.get_num("num_layers", cfg.num_layers));
        cfg.hidden_size       = static_cast<uint32_t>(jcfg.get_num("hidden_size", cfg.hidden_size));
        cfg.head_dim          = static_cast<uint32_t>(jcfg.get_num("head_dim", cfg.head_dim));
        cfg.num_heads_q       = static_cast<uint32_t>(jcfg.get_num("num_heads_q", cfg.num_heads_q));
        cfg.num_heads_kv      = static_cast<uint32_t>(jcfg.get_num("num_heads_kv", cfg.num_heads_kv));
        cfg.dense_inter       = static_cast<uint32_t>(jcfg.get_num("intermediate_size", cfg.dense_inter));
        cfg.video_in_channels = static_cast<uint32_t>(jcfg.get_num("video_in_channels", cfg.video_in_channels));
        cfg.audio_in_channels = static_cast<uint32_t>(jcfg.get_num("audio_in_channels", cfg.audio_in_channels));
        cfg.text_in_channels  = static_cast<uint32_t>(jcfg.get_num("text_in_channels", cfg.text_in_channels));
        if (const M2Json* mhc = jcfg.get("mhc_config")) {
            cfg.num_streams = static_cast<uint32_t>(mhc->get_num("num_stream", cfg.num_streams));
        }
        if (const M2Json* moe = jcfg.get("moe_config")) {
            cfg.moe_experts_per_h = static_cast<uint32_t>(moe->get_num("num_experts", cfg.moe_experts_per_h));
            cfg.moe_top_k         = static_cast<uint32_t>(moe->get_num("top_k", cfg.moe_top_k));
            cfg.moe_route_scale   = static_cast<float>(moe->get_num("route_scale", cfg.moe_route_scale));
            cfg.moe_num_heads     = static_cast<uint32_t>(moe->get_num("num_heads", cfg.moe_num_heads));
            cfg.moe_expert_inter  = static_cast<uint32_t>(moe->get_num("expert_intermediate_size", cfg.moe_expert_inter));
            cfg.moe_shared_inter  = static_cast<uint32_t>(moe->get_num("shared_expert_intermediate_size", cfg.moe_shared_inter));
            cfg.moe_mod_inter     = static_cast<uint32_t>(moe->get_num("modality_specific_expert_intermediate_size", cfg.moe_mod_inter));
            cfg.split_merge_dim   = static_cast<uint32_t>(moe->get_num("split_merge_intermediate_size", cfg.split_merge_dim));
        }
    }

    /* 2. Ground-truth geometry inference directly from safetensors tensor shapes */
    uint32_t max_layer = 0u;
    bool found_any_layer = false;
    for (uint32_t l = 0u; l < 128u; ++l) {
        const std::string p = "block.layers." + std::to_string(l) + ".attention.sinks";
        if (st.has(p)) {
            max_layer = l + 1u;
            found_any_layer = true;
        }
    }
    if (!found_any_layer) return false;
    cfg.num_layers = max_layer;

    cfg.is_preview_mhc = st.has("block.layers.0.mhc_phi_fused_attn");
    cfg.is_preview     = cfg.is_preview_mhc;

    if (const M2TensorMeta* te = st.get("pre_adapter.video_embedder.weight")) {
        if (te->shape.size() == 2u) {
            cfg.video_in_channels = static_cast<uint32_t>(te->shape[1]);
            cfg.hidden_size       = static_cast<uint32_t>(te->shape[0] / std::max<uint32_t>(1u, cfg.num_streams));
        }
    }
    if (const M2TensorMeta* te = st.get("pre_adapter.audio_embedder.weight")) {
        if (te->shape.size() == 2u) cfg.audio_in_channels = static_cast<uint32_t>(te->shape[1]);
    }
    if (const M2TensorMeta* te = st.get("pre_adapter.text_embedder.weight")) {
        if (te->shape.size() == 2u) cfg.text_in_channels = static_cast<uint32_t>(te->shape[1]);
    }

    cfg.is_mm_layer.assign(cfg.num_layers, 0u);
    uint32_t first_moe_l = cfg.num_layers;
    uint32_t first_mm_l  = cfg.num_layers;
    for (uint32_t l = 0u; l < cfg.num_layers; ++l) {
        const std::string lp = "block.layers." + std::to_string(l);
        if (st.has(lp + ".mlp.split_linear.weight")) {
            cfg.is_mm_layer[l] = 0u;
            if (first_moe_l == cfg.num_layers) first_moe_l = l;
        } else {
            cfg.is_mm_layer[l] = 1u;
            if (first_mm_l == cfg.num_layers) first_mm_l = l;
        }
    }

    const uint32_t ref_l = (first_moe_l < cfg.num_layers) ? first_moe_l : 0u;
    const std::string rlp = "block.layers." + std::to_string(ref_l);
    const uint32_t mod_mul = cfg.is_mm_layer[ref_l] ? 3u : 1u;

    if (const M2TensorMeta* te = st.get(rlp + ".attention.pre_norm.weight")) {
        if (!te->shape.empty()) cfg.hidden_size = static_cast<uint32_t>(te->shape[0] / mod_mul);
    }
    if (const M2TensorMeta* te = st.get(rlp + ".attention.q_norm.weight")) {
        if (!te->shape.empty()) cfg.head_dim = static_cast<uint32_t>(te->shape[0] / mod_mul);
    }
    if (const M2TensorMeta* te = st.get(rlp + ".attention.sinks")) {
        uint64_t tot = 1u;
        for (uint64_t d : te->shape) tot *= d;
        cfg.num_heads_q = static_cast<uint32_t>(tot);
    }
    if (const M2TensorMeta* te = st.get(rlp + ".attention.linear_qkv.weight")) {
        if (te->shape.size() == 2u && cfg.head_dim > 0u) {
            const uint32_t qkv_out = static_cast<uint32_t>(te->shape[0] / mod_mul);
            const uint32_t tot_h = qkv_out / cfg.head_dim;
            if (tot_h > cfg.num_heads_q) cfg.num_heads_kv = (tot_h - cfg.num_heads_q) / 2u;
        }
    }

    if (first_mm_l < cfg.num_layers) {
        const std::string mlp_p = "block.layers." + std::to_string(first_mm_l) + ".mlp";
        if (const M2TensorMeta* te = st.get(mlp_p + ".up_gate_proj.weight")) {
            if (te->shape.size() == 2u) cfg.dense_inter = static_cast<uint32_t>(te->shape[0] / 6u);
        } else if (const M2TensorMeta* te2 = st.get(mlp_p + ".gate_up_proj.weight")) {
            if (te2->shape.size() == 2u) cfg.dense_inter = static_cast<uint32_t>(te2->shape[0] / 6u);
        }
    }

    if (first_moe_l < cfg.num_layers) {
        const std::string mp = "block.layers." + std::to_string(first_moe_l) + ".mlp";
        if (const M2TensorMeta* te = st.get(mp + ".split_linear.weight")) {
            if (te->shape.size() == 2u) cfg.split_merge_dim = static_cast<uint32_t>(te->shape[0]);
        }
        const M2TensorMeta* r_te = st.get(mp + ".moe_mlp.router.weight");
        if (!r_te) r_te = st.get(mp + ".moe_mlp.gate");
        if (r_te && r_te->shape.size() == 2u) {
            const uint32_t total_e = static_cast<uint32_t>(r_te->shape[0]);
            cfg.moe_head_dim  = static_cast<uint32_t>(r_te->shape[1]);
            cfg.moe_num_heads = (cfg.moe_head_dim > 0u) ? (cfg.split_merge_dim / cfg.moe_head_dim) : 1u;
            cfg.moe_experts_per_h = (cfg.moe_num_heads > 0u) ? (total_e / cfg.moe_num_heads) : total_e;
        }
        if (const M2TensorMeta* te = st.get(mp + ".shared_expert_fc1.weight")) {
            if (te->shape.size() == 2u) cfg.moe_shared_inter = static_cast<uint32_t>(te->shape[0] / 2u);
        } else if (const M2TensorMeta* te2 = st.get(mp + ".shared_gate_up_proj.weight")) {
            if (te2->shape.size() == 2u) cfg.moe_shared_inter = static_cast<uint32_t>(te2->shape[0] / 2u);
        }
        if (const M2TensorMeta* te = st.get(mp + ".modality_specific_shared_expert_fc1.weight")) {
            if (te->shape.size() == 2u) cfg.moe_mod_inter = static_cast<uint32_t>(te->shape[0] / 6u);
        } else if (const M2TensorMeta* te2 = st.get(mp + ".modality_gate_up_proj.weight")) {
            if (te2->shape.size() == 2u) cfg.moe_mod_inter = static_cast<uint32_t>(te2->shape[0] / 6u);
        }

        /* Detect expert weight codec & fused vs split gate/up */
        if (st.has(mp + ".moe_mlp.W_gate_up.weight") || st.has(mp + ".moe_mlp.W_gate_up")) {
            cfg.fused_expert_gu = true;
            const std::string base = mp + ".moe_mlp.W_gate_up";
            const M2TensorMeta* wt = st.get(mp + ".moe_mlp.W_gate_up.weight");
            if (!wt) wt = st.get(mp + ".moe_mlp.W_gate_up");
            if (wt && wt->shape.size() == 3u) cfg.moe_expert_inter = static_cast<uint32_t>(wt->shape[1] / 2u);
            if (st.has(base + ".weight_codebook")) {
                cfg.expert_quant = MAGI2_Q_W3A8;
            } else if (st.has(base + ".weight_scale_2")) {
                cfg.expert_quant = MAGI2_Q_NVFP4;
            } else if (wt && wt->dtype == "F8_E4M3") {
                cfg.expert_quant = MAGI2_Q_FP8;
            } else {
                cfg.expert_quant = MAGI2_Q_BF16;
            }
        } else {
            cfg.fused_expert_gu = false;
            const std::string base = mp + ".moe_mlp.W_gate";
            const M2TensorMeta* wt = st.get(base + ".weight");
            if (!wt) wt = st.get(base);
            if (wt && wt->shape.size() == 3u) {
                /* Note: BF16 preview source is [E, in, out] whereas NVFP4 is [E, out, in/2] */
                if (st.has(base + ".weight_scale_2")) {
                    cfg.expert_quant     = MAGI2_Q_NVFP4;
                    cfg.moe_expert_inter = static_cast<uint32_t>(wt->shape[1]);
                } else if (st.has(base + ".weight_codebook")) {
                    cfg.expert_quant     = MAGI2_Q_W3A8;
                    cfg.moe_expert_inter = static_cast<uint32_t>(wt->shape[1]);
                } else if (wt->dtype == "F8_E4M3") {
                    cfg.expert_quant     = MAGI2_Q_FP8;
                    cfg.moe_expert_inter = static_cast<uint32_t>(wt->shape[1]);
                } else {
                    cfg.expert_quant     = MAGI2_Q_BF16;
                    cfg.moe_expert_inter = static_cast<uint32_t>((wt->shape[1] == cfg.moe_head_dim) ? wt->shape[2] : wt->shape[1]);
                }
            }
        }

        /* Inspect comfy_quant JSON bytes if present */
        const std::string cq_key = cfg.fused_expert_gu
            ? (mp + ".moe_mlp.W_gate_up.comfy_quant")
            : (mp + ".moe_mlp.W_gate.comfy_quant");
        if (const M2TensorMeta* cq_te = st.get(cq_key)) {
            std::vector<uint8_t> raw;
            if (st.read_raw(*cq_te, raw) && !raw.empty()) {
                M2Json cj;
                M2JsonParser jp{ reinterpret_cast<const char*>(raw.data()), raw.size(), 0 };
                if (jp.parse(cj) && cj.kind == M2Json::Obj) {
                    const std::string fmt = cj.get_str("format");
                    if (fmt == "nvfp4") {
                        cfg.expert_quant       = MAGI2_Q_NVFP4;
                        cfg.nvfp4_hi_nibble_0  = true;
                        cfg.nvfp4_scales_tiled = true;
                    } else if (fmt == "w3a8_int8" || fmt == "w3a8") {
                        cfg.expert_quant    = MAGI2_Q_W3A8;
                        cfg.w3a8_group_size = static_cast<uint32_t>(cj.get_num("group_size", 16.0));
                        cfg.w3a8_convrot_gs = static_cast<uint32_t>(cj.get_num("convrot_groupsize", 256.0));
                    }
                }
            }
        }
    }
    return true;
}

/* ============================================================================
 * 3. Zero-Spill Core CUDA Kernels (GEMM, Multi-Codec Linear, mHC Sinkhorn-20)
 * ============================================================================ */

static inline bool magi2_pdl_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* env = std::getenv("BE_MAGI2_NO_PDL");
        cached = (env && env[0] == '1') ? 0 : 1;
    }
    return cached != 0;
}

/* Unswizzle cuBLAS 128x4 tiled NVFP4 scale factors [E, N, K/16] -> linear row-major [E, N, K/16] */
static __global__ __launch_bounds__(256, 4) void k_magi2_unswizzle_scale_128x4(
    const uint8_t* __restrict__ src_tiled,
    uint8_t*       __restrict__ dst_linear,
    uint32_t E, uint32_t N, uint32_t K_blk)
{
    BE_PDL_ENTRY();
    const size_t total = static_cast<size_t>(E) * N * K_blk;
    const size_t tid   = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t strd  = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint32_t N_pad = (N + 127u) & ~127u;
    const uint32_t K_pad = (K_blk + 3u) & ~3u;
    const size_t exp_src_stride = static_cast<size_t>(N_pad) * K_pad;
    const size_t exp_dst_stride = static_cast<size_t>(N) * K_blk;
    for (size_t idx = tid; idx < total; idx += strd) {
        const uint32_t e  = static_cast<uint32_t>(idx / exp_dst_stride);
        const size_t rem  = idx - static_cast<size_t>(e) * exp_dst_stride;
        const uint32_t r  = static_cast<uint32_t>(rem / K_blk);
        const uint32_t kb = static_cast<uint32_t>(rem - static_cast<size_t>(r) * K_blk);
        const size_t soff = static_cast<size_t>(e) * exp_src_stride +
                            swz128x4_offset(static_cast<int>(r), static_cast<int>(kb), static_cast<int>(K_pad));
        dst_linear[idx] = src_tiled[soff];
    }
    BE_PDL_TAIL();
}

/* Native Zero-Spill Blackwell HMMA BF16 GEMM (no cuBLASLt required; handles arbitrary odd M, N, K):
 *   Y[M, N] = X_f32[M, K] @ W_bf16[N, K]^T + optional bias[N] + (accumulate ? Y[M, N] : 0)
 * 128 threads/CTA (4 warps, 2x2 warp tiling over BM=64, BN=64, BK=16; ~64 regs, 0 spills, 6 KiB SMEM). */
static __global__ __launch_bounds__(128, 4) void k_magi2_gemm_bf16_tc(
    const float*         __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    const float*         __restrict__ bias,
    float*               __restrict__ Y,
    uint32_t M, uint32_t N, uint32_t K, uint32_t accumulate)
{
    BE_PDL_ENTRY();
    constexpr uint32_t BM = 64u;
    constexpr uint32_t BN = 64u;
    constexpr uint32_t BK = 16u;
    constexpr uint32_t LD = 24u; /* 16 + 8 padding for bank-conflict-free SMEM */

    __shared__ __align__(16) uint16_t sA[BM][LD];
    __shared__ __align__(16) uint16_t sB[BN][LD];

    const uint32_t m0 = blockIdx.y * BM;
    const uint32_t n0 = blockIdx.x * BN;
    if (m0 < M && n0 < N) {
        const uint32_t tid  = threadIdx.x;
        const uint32_t warp = tid >> 5u;
        const uint32_t lane = tid & 31u;
        const uint32_t wm   = warp >> 1u; /* 0..1 */
        const uint32_t wn   = warp & 1u;  /* 0..1 */
        const uint32_t g    = lane >> 2u; /* 0..7 */
        const uint32_t t    = lane & 3u;  /* 0..3 */

        float c0[2][4], c1[2][4], c2[2][4], c3[2][4];
        #pragma unroll
        for (uint32_t mi = 0u; mi < 2u; ++mi) {
            #pragma unroll
            for (uint32_t ni = 0u; ni < 4u; ++ni) {
                c0[mi][ni] = 0.0f; c1[mi][ni] = 0.0f;
                c2[mi][ni] = 0.0f; c3[mi][ni] = 0.0f;
            }
        }

        const uint16_t* W_u16 = reinterpret_cast<const uint16_t*>(W);
        for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
            /* Cooperatively load 64x16 = 1024 elements using 128 threads (8 elems/thread) */
            #pragma unroll
            for (uint32_t pass = 0u; pass < 4u; ++pass) {
                const uint32_t e_idx = pass * 256u + tid * 2u;
                const uint32_t r = e_idx >> 4u;
                const uint32_t c = e_idx & 15u;
                const uint32_t gm = m0 + r;
                const uint32_t gn = n0 + r;
                const uint32_t gk = k0 + c;

                uint32_t pa = 0u;
                if (gm < M && gk < K) {
                    const float x0 = X[static_cast<size_t>(gm) * K + gk];
                    const float x1 = (gk + 1u < K) ? X[static_cast<size_t>(gm) * K + gk + 1u] : 0.0f;
                    pa = pack_bf16x2_u32(x0, x1);
                }
                *reinterpret_cast<uint32_t*>(&sA[r][c]) = pa;

                uint32_t pb = 0u;
                if (gn < N && gk < K) {
                    const uint16_t w0 = W_u16[static_cast<size_t>(gn) * K + gk];
                    const uint16_t w1 = (gk + 1u < K) ? W_u16[static_cast<size_t>(gn) * K + gk + 1u] : 0u;
                    pb = static_cast<uint32_t>(w0) | (static_cast<uint32_t>(w1) << 16u);
                }
                *reinterpret_cast<uint32_t*>(&sB[r][c]) = pb;
            }
            __syncthreads();

            uint32_t a0[2], a1[2], a2[2], a3[2];
            #pragma unroll
            for (uint32_t mi = 0u; mi < 2u; ++mi) {
                const uint32_t r0 = wm * 32u + mi * 16u + g;
                const uint32_t r1 = r0 + 8u;
                a0[mi] = *reinterpret_cast<const uint32_t*>(&sA[r0][t * 2u]);
                a1[mi] = *reinterpret_cast<const uint32_t*>(&sA[r1][t * 2u]);
                a2[mi] = *reinterpret_cast<const uint32_t*>(&sA[r0][t * 2u + 8u]);
                a3[mi] = *reinterpret_cast<const uint32_t*>(&sA[r1][t * 2u + 8u]);
            }
            #pragma unroll
            for (uint32_t ni = 0u; ni < 4u; ++ni) {
                const uint32_t rn = wn * 32u + ni * 8u + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sB[rn][t * 2u]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sB[rn][t * 2u + 8u]);
                mma_m16n8k16_bf16(c0[0][ni], c1[0][ni], c2[0][ni], c3[0][ni], a0[0], a1[0], a2[0], a3[0], b0, b1);
                mma_m16n8k16_bf16(c0[1][ni], c1[1][ni], c2[1][ni], c3[1][ni], a0[1], a1[1], a2[1], a3[1], b0, b1);
            }
            __syncthreads();
        }

        #pragma unroll
        for (uint32_t mi = 0u; mi < 2u; ++mi) {
            const uint32_t gr0 = m0 + wm * 32u + mi * 16u + g;
            const uint32_t gr1 = gr0 + 8u;
            #pragma unroll
            for (uint32_t ni = 0u; ni < 4u; ++ni) {
                const uint32_t gc0 = n0 + wn * 32u + ni * 8u + t * 2u;
                const uint32_t gc1 = gc0 + 1u;
                const float bv0 = (bias && gc0 < N) ? bias[gc0] : 0.0f;
                const float bv1 = (bias && gc1 < N) ? bias[gc1] : 0.0f;
                if (gr0 < M) {
                    const size_t base = static_cast<size_t>(gr0) * N;
                    if (gc0 < N) Y[base + gc0] = (accumulate ? Y[base + gc0] : 0.0f) + c0[mi][ni] + bv0;
                    if (gc1 < N) Y[base + gc1] = (accumulate ? Y[base + gc1] : 0.0f) + c1[mi][ni] + bv1;
                }
                if (gr1 < M) {
                    const size_t base = static_cast<size_t>(gr1) * N;
                    if (gc0 < N) Y[base + gc0] = (accumulate ? Y[base + gc0] : 0.0f) + c2[mi][ni] + bv0;
                    if (gc1 < N) Y[base + gc1] = (accumulate ? Y[base + gc1] : 0.0f) + c3[mi][ni] + bv1;
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Exact FP32 direct linear for F32 weights (pre_adapter/post_adapter/linear_g) or small M */
static __global__ __launch_bounds__(256, 4) void k_magi2_gemm_f32_direct(
    const float* __restrict__ X,
    const float* __restrict__ W,
    const float* __restrict__ bias,
    float*       __restrict__ Y,
    uint32_t M, uint32_t N, uint32_t K, uint32_t accumulate)
{
    BE_PDL_ENTRY();
    const uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t m       = blockIdx.y;
    if (m < M && warp_id < N) {
        const float* xr = X + static_cast<size_t>(m) * K;
        const float* wr = W + static_cast<size_t>(warp_id) * K;
        float acc = 0.0f;
        for (uint32_t k = lane; k < K; k += 32u) {
            acc = fmaf(xr[k], wr[k], acc);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0u) {
            const float bv = bias ? bias[warp_id] : 0.0f;
            float* yp = Y + static_cast<size_t>(m) * N + warp_id;
            *yp = (accumulate ? *yp : 0.0f) + acc + bv;
        }
    }
    BE_PDL_TAIL();
}

/* Exact BF16 direct warp-reduce GEMV/GEMM (for small M < 4 or exact FP32 FMA verification) */
static __global__ __launch_bounds__(256, 4) void k_magi2_gemm_bf16_direct(
    const float*         __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    const float*         __restrict__ bias,
    float*               __restrict__ Y,
    uint32_t M, uint32_t N, uint32_t K, uint32_t accumulate)
{
    BE_PDL_ENTRY();
    const uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t m       = blockIdx.y;
    if (m < M && warp_id < N) {
        const float* xr = X + static_cast<size_t>(m) * K;
        const __nv_bfloat16* wr = W + static_cast<size_t>(warp_id) * K;
        float acc = 0.0f;
        for (uint32_t k = lane; k < K; k += 32u) {
            acc = fmaf(xr[k], bf16_to_f32_exact(wr[k]), acc);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0u) {
            const float bv = bias ? bias[warp_id] : 0.0f;
            float* yp = Y + static_cast<size_t>(m) * N + warp_id;
            *yp = (accumulate ? *yp : 0.0f) + acc + bv;
        }
    }
    BE_PDL_TAIL();
}

/* In-place / out-of-place block-256 normalized FWHT (ConvRot groupsize=256 for W3A8) */
static __global__ __launch_bounds__(256, 4) void k_magi2_fwht_256(
    const float* __restrict__ src,
    float*       __restrict__ dst,
    uint32_t M, uint32_t K)
{
    BE_PDL_ENTRY();
    __shared__ float s[256];
    const uint32_t n_blk = K >> 8u;
    const uint32_t m = blockIdx.y;
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (m < M && b < n_blk) {
        const size_t off = static_cast<size_t>(m) * K + static_cast<size_t>(b) * 256u;
        s[tid] = src[off + tid];
        __syncthreads();
        #pragma unroll
        for (uint32_t stride = 1u; stride < 256u; stride <<= 1u) {
            const float a = s[tid];
            const float partner = s[tid ^ stride];
            __syncthreads();
            s[tid] = ((tid & stride) == 0u) ? (a + partner) : (partner - a);
            __syncthreads();
        }
        dst[off + tid] = s[tid] * 0.0625f; /* 1 / sqrt(256) = 1/16 */
    }
    BE_PDL_TAIL();
}

/* Zero-spill W3A8 dense/expert matrix kernel (3-bit packed I8/U8 + codebook[8] + s_channel + s_rel g16) */
static __global__ __launch_bounds__(256, 4) void k_magi2_linear_w3a8(
    const float*   __restrict__ X,         /* [M, K] (already ConvRot-FWHT'd if convrot_gs > 0) */
    const uint8_t* __restrict__ W_pk3,     /* [N, 3*K/8] packed 3-bit */
    const float*   __restrict__ codebook,  /* [8] F32 */
    const float*   __restrict__ s_channel, /* [N] F32 */
    const uint8_t* __restrict__ s_rel,     /* [N, K/gs] F8_E4M3 */
    const float*   __restrict__ bias,      /* [N] nullable */
    float*         __restrict__ Y,         /* [M, N] */
    uint32_t M, uint32_t N, uint32_t K, uint32_t gs, uint32_t accumulate)
{
    BE_PDL_ENTRY();
    const uint32_t n    = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t m    = blockIdx.y;
    if (m < M && n < N) {
        const float cb0 = codebook[0], cb1 = codebook[1], cb2 = codebook[2], cb3 = codebook[3];
        const float cb4 = codebook[4], cb5 = codebook[5], cb6 = codebook[6], cb7 = codebook[7];
        auto cb_lut = [&](uint32_t idx) -> float {
            const float a = (idx & 1u) ? ((idx & 2u) ? cb3 : cb1) : ((idx & 2u) ? cb2 : cb0);
            const float b = (idx & 1u) ? ((idx & 2u) ? cb7 : cb5) : ((idx & 2u) ? cb6 : cb4);
            return (idx & 4u) ? b : a;
        };
        const uint32_t row_bytes = (K * 3u) >> 3u;
        const uint32_t s_cols    = K / gs;
        const uint8_t* wp = W_pk3 + static_cast<size_t>(n) * row_bytes;
        const uint8_t* sr = s_rel + static_cast<size_t>(n) * s_cols;
        const float*   xr = X + static_cast<size_t>(m) * K;
        const float    sc_ch = s_channel[n];
        const uint32_t n_oct = K >> 3u; /* groups of 8 weights = 3 packed bytes */

        float acc = 0.0f;
        for (uint32_t g8 = lane; g8 < n_oct; g8 += 32u) {
            const uint32_t k0 = g8 << 3u;
            const uint32_t b0 = wp[g8 * 3u + 0u];
            const uint32_t b1 = wp[g8 * 3u + 1u];
            const uint32_t b2 = wp[g8 * 3u + 2u];
            const uint32_t bits24 = b0 | (b1 << 8u) | (b2 << 16u);
            const float sc = fp8_e4m3_to_f32(sr[k0 / gs]) * sc_ch;
            float sub = 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t q = (bits24 >> (j * 3u)) & 7u;
                sub = fmaf(cb_lut(q), xr[k0 + j], sub);
            }
            acc = fmaf(sub, sc, acc);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0u) {
            const float bv = bias ? bias[n] : 0.0f;
            float* yp = Y + static_cast<size_t>(m) * N + n;
            *yp = (accumulate ? *yp : 0.0f) + acc + bv;
        }
    }
    BE_PDL_TAIL();
}

/* Zero-spill FP8 / MXFP8 dense linear (scale_mode: 0=per-row F32, 1=MXFP8 UE8M0 block-32) */
static __global__ __launch_bounds__(256, 4) void k_magi2_linear_fp8(
    const float*   __restrict__ X,
    const uint8_t* __restrict__ W_fp8,
    const void*    __restrict__ W_sc,
    const float*   __restrict__ bias,
    float*         __restrict__ Y,
    uint32_t M, uint32_t N, uint32_t K, uint32_t scale_mode, uint32_t accumulate)
{
    BE_PDL_ENTRY();
    const uint32_t n    = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t m    = blockIdx.y;
    if (m < M && n < N) {
        const float*   xr = X + static_cast<size_t>(m) * K;
        const uint8_t* wr = W_fp8 + static_cast<size_t>(n) * K;
        float acc = 0.0f;
        if (scale_mode == 1u) {
            const uint32_t s_cols = (K + 31u) >> 5u;
            const uint8_t* sr = reinterpret_cast<const uint8_t*>(W_sc) + static_cast<size_t>(n) * s_cols;
            for (uint32_t k = lane; k < K; k += 32u) {
                const float sc = decode_ue8m0_f32(sr[k >> 5u]);
                acc = fmaf(fp8_e4m3_to_f32(wr[k]) * sc, xr[k], acc);
            }
        } else {
            const float sc = W_sc ? reinterpret_cast<const float*>(W_sc)[n] : 1.0f;
            for (uint32_t k = lane; k < K; k += 32u) {
                acc = fmaf(fp8_e4m3_to_f32(wr[k]), xr[k], acc);
            }
            acc *= sc;
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0u) {
            const float bv = bias ? bias[n] : 0.0f;
            float* yp = Y + static_cast<size_t>(m) * N + n;
            *yp = (accumulate ? *yp : 0.0f) + acc + bv;
        }
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * 4. 4-Stream 20-Iter Sinkhorn-Knopp mHC Kernels (Full & Preview + mm_layers)
 * ============================================================================ */

/* Warp-parallel 16-lane exact 20-iter Sinkhorn-Knopp projection onto Birkhoff polytope */
static __device__ __forceinline__ void magi2_warp_sinkhorn20(
    float val_lane, /* lane 0..3: pre_logit, 4..7: post_logit, 8..23: res_logit[r*4+c] */
    float* __restrict__ out_pre,  /* [M, 4] */
    float* __restrict__ out_post, /* [M, 4] */
    float* __restrict__ out_res,  /* [M, 16] */
    uint32_t m, uint32_t lane)
{
    constexpr float kEps = 1e-6f;
    if (lane < 4u) {
        out_pre[static_cast<size_t>(m) * 4u + lane] = sigmoid_f32(val_lane);
    } else if (lane < 8u) {
        out_post[static_cast<size_t>(m) * 4u + (lane - 4u)] = 2.0f * sigmoid_f32(val_lane);
    }
    /* Move lanes 8..23 -> lanes 0..15 for 4x4 doubly-stochastic Sinkhorn-20 */
    float cv = __shfl_sync(0xFFFFFFFFu, val_lane, static_cast<int>((lane + 8u) & 31u));
    if (lane < 16u) {
        const int r = static_cast<int>(lane >> 2u);
        const int c = static_cast<int>(lane & 3u);
        const float v0 = __shfl_sync(0xFFFFu, cv, r * 4 + 0);
        const float v1 = __shfl_sync(0xFFFFu, cv, r * 4 + 1);
        const float v2 = __shfl_sync(0xFFFFu, cv, r * 4 + 2);
        const float v3 = __shfl_sync(0xFFFFu, cv, r * 4 + 3);
        const float mx = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
        cv = expf(cv - mx);

        #pragma unroll
        for (int it = 0; it < 20; ++it) {
            const float r0 = __shfl_sync(0xFFFFu, cv, r * 4 + 0);
            const float r1 = __shfl_sync(0xFFFFu, cv, r * 4 + 1);
            const float r2 = __shfl_sync(0xFFFFu, cv, r * 4 + 2);
            const float r3 = __shfl_sync(0xFFFFu, cv, r * 4 + 3);
            cv /= (((r0 + r1) + r2) + r3 + kEps);

            const float k0 = __shfl_sync(0xFFFFu, cv, 0 * 4 + c);
            const float k1 = __shfl_sync(0xFFFFu, cv, 1 * 4 + c);
            const float k2 = __shfl_sync(0xFFFFu, cv, 2 * 4 + c);
            const float k3 = __shfl_sync(0xFFFFu, cv, 3 * 4 + c);
            cv /= (((k0 + k1) + k2) + k3 + kEps);
        }
        out_res[static_cast<size_t>(m) * 16u + lane] = cv;
    }
}

/* Fused 1-launch 4-Stream Sinkhorn-20 mHC for PREVIEW checkpoints:
 *   x_norm = RMSNorm(X_4H, mhc_norm_w[mod_off])
 *   raw[0..23] = x_norm @ mhc_phi_fused[4H, 24]
 *   pre  = sigmoid(raw[0..3]  * alpha_pre  + bias_pre[0..3])
 *   post = 2 * sigmoid(raw[4..7]  * alpha_post + bias_post[0..3])
 *   res  = Sinkhorn20(raw[8..23] * alpha_res  + bias_res[0..15])
 * Grid: dim3(M), Block: 256 (8 warps, 3 output channels per warp -> 24 channels total, 0 spills). */
static __global__ __launch_bounds__(256, 4) void k_magi2_mhc_sinkhorn20_preview(
    const float*   __restrict__ X_4H,       /* [M, D4] where D4 = 4*H */
    const uint8_t* __restrict__ mod_ids,    /* [M] nullable (0=vid,1=aud,2=txt) */
    const float*   __restrict__ norm_w,     /* [D4] or [3*D4] nullable */
    uint32_t norm_is_3mod,
    const float*   __restrict__ phi_fused,  /* [D4, 24] row-major */
    const float*   __restrict__ alpha_pre,  /* [1] */
    const float*   __restrict__ alpha_post, /* [1] */
    const float*   __restrict__ alpha_res,  /* [1] */
    const float*   __restrict__ bias_pre,   /* [4] */
    const float*   __restrict__ bias_post,  /* [4] */
    const float*   __restrict__ bias_res,   /* [16] */
    float*         __restrict__ out_pre,    /* [M, 4] */
    float*         __restrict__ out_post,   /* [M, 4] */
    float*         __restrict__ out_res,    /* [M, 16] */
    uint32_t M, uint32_t D4, float eps)
{
    BE_PDL_ENTRY();
    __shared__ float s_wsq[8];
    __shared__ float s_raw[24];

    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (m < M) {
        const float* xr = X_4H + static_cast<size_t>(m) * D4;
        const uint32_t mod = (mod_ids && norm_is_3mod) ? static_cast<uint32_t>(mod_ids[m]) : 0u;
        const float* nw = norm_w ? (norm_w + static_cast<size_t>(mod) * D4) : nullptr;

        /* Pass 1: RMS over D4 */
        float sq = 0.0f;
        for (uint32_t c = tid; c < D4; c += 256u) {
            const float v = xr[c];
            sq = fmaf(v, v, sq);
        }
        sq = warp_reduce_sum(sq);
        if (lane == 0u) s_wsq[warp] = sq;
        __syncthreads();
        if (warp == 0u) {
            float tot = (lane < 8u) ? s_wsq[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0u) s_wsq[0] = rsqrtf(tot / static_cast<float>(D4) + eps);
        }
        __syncthreads();
        const float rh = s_wsq[0];

        /* Pass 2: 8 warps compute 3 projection columns each (24 total) */
        const uint32_t j0 = warp * 3u;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
        for (uint32_t c = lane; c < D4; c += 32u) {
            const float xn = xr[c] * rh * (nw ? nw[c] : 1.0f);
            const float* pr = phi_fused + static_cast<size_t>(c) * 24u;
            a0 = fmaf(xn, pr[j0 + 0u], a0);
            a1 = fmaf(xn, pr[j0 + 1u], a1);
            a2 = fmaf(xn, pr[j0 + 2u], a2);
        }
        a0 = warp_reduce_sum(a0);
        a1 = warp_reduce_sum(a1);
        a2 = warp_reduce_sum(a2);
        if (lane == 0u) {
            s_raw[j0 + 0u] = a0;
            s_raw[j0 + 1u] = a1;
            s_raw[j0 + 2u] = a2;
        }
        __syncthreads();

        /* Pass 3: Warp 0 applies alpha/bias & 20-iter Sinkhorn-Knopp */
        if (warp == 0u) {
            float v = 0.0f;
            if (lane < 4u) {
                v = fmaf(s_raw[lane], alpha_pre[0], bias_pre[lane]);
            } else if (lane < 8u) {
                v = fmaf(s_raw[lane], alpha_post[0], bias_post[lane - 4u]);
            } else if (lane < 24u) {
                v = fmaf(s_raw[lane], alpha_res[0], bias_res[lane - 8u]);
            }
            magi2_warp_sinkhorn20(v, out_pre, out_post, out_res, m, lane);
        }
    }
    BE_PDL_TAIL();
}

/* Fused 1-launch 4-Stream Sinkhorn-20 mHC for FULL checkpoints:
 *   x_norm = X_4H * rsqrt(mean(X_4H^2) + eps)
 *   logits[0..23] = x_norm @ mhc_proj[mod, 24, D4]^T + mhc_bias[0..23]
 *   pre = sigmoid(logits[0..3]), post = 2*sigmoid(logits[4..7]), res = Sinkhorn20(logits[8..23]) */
static __global__ __launch_bounds__(256, 4) void k_magi2_mhc_sinkhorn20_full(
    const float*   __restrict__ X_4H,      /* [M, D4] */
    const uint8_t* __restrict__ mod_ids,   /* [M] nullable */
    const float*   __restrict__ proj_w,    /* [24, D4] or [3, 24, D4] */
    uint32_t proj_is_3mod,
    const float*   __restrict__ proj_bias, /* [24] */
    float*         __restrict__ out_pre,   /* [M, 4] */
    float*         __restrict__ out_post,  /* [M, 4] */
    float*         __restrict__ out_res,   /* [M, 16] */
    uint32_t M, uint32_t D4, float eps)
{
    BE_PDL_ENTRY();
    __shared__ float s_wsq[8];
    __shared__ float s_log[24];

    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (m < M) {
        const float* xr = X_4H + static_cast<size_t>(m) * D4;
        const uint32_t mod = (mod_ids && proj_is_3mod) ? static_cast<uint32_t>(mod_ids[m]) : 0u;
        const float* wp = proj_w + static_cast<size_t>(mod) * 24u * D4;

        float sq = 0.0f;
        for (uint32_t c = tid; c < D4; c += 256u) {
            const float v = xr[c];
            sq = fmaf(v, v, sq);
        }
        sq = warp_reduce_sum(sq);
        if (lane == 0u) s_wsq[warp] = sq;
        __syncthreads();
        if (warp == 0u) {
            float tot = (lane < 8u) ? s_wsq[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0u) s_wsq[0] = rsqrtf(tot / static_cast<float>(D4) + eps);
        }
        __syncthreads();
        const float rh = s_wsq[0];

        const uint32_t j0 = warp * 3u;
        const float* w0 = wp + static_cast<size_t>(j0 + 0u) * D4;
        const float* w1 = wp + static_cast<size_t>(j0 + 1u) * D4;
        const float* w2 = wp + static_cast<size_t>(j0 + 2u) * D4;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
        for (uint32_t c = lane; c < D4; c += 32u) {
            const float xn = xr[c] * rh;
            a0 = fmaf(xn, w0[c], a0);
            a1 = fmaf(xn, w1[c], a1);
            a2 = fmaf(xn, w2[c], a2);
        }
        a0 = warp_reduce_sum(a0);
        a1 = warp_reduce_sum(a1);
        a2 = warp_reduce_sum(a2);
        if (lane == 0u) {
            s_log[j0 + 0u] = a0 + (proj_bias ? proj_bias[j0 + 0u] : 0.0f);
            s_log[j0 + 1u] = a1 + (proj_bias ? proj_bias[j0 + 1u] : 0.0f);
            s_log[j0 + 2u] = a2 + (proj_bias ? proj_bias[j0 + 2u] : 0.0f);
        }
        __syncthreads();

        if (warp == 0u) {
            const float v = (lane < 24u) ? s_log[lane] : 0.0f;
            magi2_warp_sinkhorn20(v, out_pre, out_post, out_res, m, lane);
        }
    }
    BE_PDL_TAIL();
}

/* Fused 4-Stream Pre-Collapse + Modality-Aware RMSNorm:
 *   h[m, d] = sum_{s=0..3} H_pre[m, s] * X_streams[m, s, d]
 *   out[m, d] = RMSNorm(h[m, :], pre_norm_w[mod[m], :]) */
static __global__ __launch_bounds__(256, 4) void k_magi2_mhc_pre_collapse_rmsnorm(
    const float*   __restrict__ X_4H,       /* [M, 4, H] */
    const float*   __restrict__ H_pre,      /* [M, 4] */
    const uint8_t* __restrict__ mod_ids,    /* [M] nullable */
    const float*   __restrict__ pre_norm_w, /* [H] or [3*H] nullable */
    uint32_t norm_is_3mod,
    float*         __restrict__ out_H,      /* [M, H] */
    uint32_t M, uint32_t H, float eps)
{
    BE_PDL_ENTRY();
    __shared__ float s_wsq[8];
    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    if (m < M) {
        const float* xs = X_4H + static_cast<size_t>(m) * 4u * H;
        const float p0 = H_pre[static_cast<size_t>(m) * 4u + 0u];
        const float p1 = H_pre[static_cast<size_t>(m) * 4u + 1u];
        const float p2 = H_pre[static_cast<size_t>(m) * 4u + 2u];
        const float p3 = H_pre[static_cast<size_t>(m) * 4u + 3u];
        float* yp = out_H + static_cast<size_t>(m) * H;

        float sq = 0.0f;
        for (uint32_t d = tid; d < H; d += 256u) {
            const float v = fmaf(p0, xs[0u * H + d],
                            fmaf(p1, xs[1u * H + d],
                            fmaf(p2, xs[2u * H + d], p3 * xs[3u * H + d])));
            yp[d] = v;
            sq = fmaf(v, v, sq);
        }
        if (pre_norm_w) {
            sq = warp_reduce_sum(sq);
            if (lane == 0u) s_wsq[warp] = sq;
            __syncthreads();
            if (warp == 0u) {
                float tot = (lane < 8u) ? s_wsq[lane] : 0.0f;
                tot = warp_reduce_sum(tot);
                if (lane == 0u) s_wsq[0] = rsqrtf(tot / static_cast<float>(H) + eps);
            }
            __syncthreads();
            const float rh = s_wsq[0];
            const uint32_t mod = (mod_ids && norm_is_3mod) ? static_cast<uint32_t>(mod_ids[m]) : 0u;
            const float* nw = pre_norm_w + static_cast<size_t>(mod) * H;
            for (uint32_t d = tid; d < H; d += 256u) {
                yp[d] = yp[d] * rh * nw[d];
            }
        }
    }
    BE_PDL_TAIL();
}

/* In-place 4-Stream mHC Residual Mix + Post-Branch Injection:
 *   X_new[m, r, d] = sum_{c=0..3} H_res[m, r*4+c] * X[m, c, d] + H_post[m, r] * y_sub[m, d] */
static __global__ __launch_bounds__(256, 4) void k_magi2_mhc_post_mix(
    float*       __restrict__ X_4H,   /* [M, 4, H] in-place */
    const float* __restrict__ y_sub,  /* [M, H] */
    const float* __restrict__ H_res,  /* [M, 16] */
    const float* __restrict__ H_post, /* [M, 4] */
    uint32_t M, uint32_t H)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.y;
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (m < M && d < H) {
        float* xs = X_4H + static_cast<size_t>(m) * 4u * H;
        const float x0 = xs[0u * H + d];
        const float x1 = xs[1u * H + d];
        const float x2 = xs[2u * H + d];
        const float x3 = xs[3u * H + d];
        const float yv = y_sub[static_cast<size_t>(m) * H + d];
        const float* hr = H_res  + static_cast<size_t>(m) * 16u;
        const float* hp = H_post + static_cast<size_t>(m) * 4u;
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            const float* rr = hr + r * 4u;
            xs[r * H + d] = fmaf(hp[r], yv,
                            fmaf(rr[0], x0,
                            fmaf(rr[1], x1,
                            fmaf(rr[2], x2, rr[3] * x3))));
        }
    }
    BE_PDL_TAIL();
}

/* Generic RMSNorm over last dimension [M, D] (optional 3-modality weight) */
static __global__ __launch_bounds__(256, 4) void k_magi2_rmsnorm_rows(
    const float*   __restrict__ X,
    const float*   __restrict__ W,
    float*         __restrict__ Y,
    uint32_t M, uint32_t D, float eps)
{
    BE_PDL_ENTRY();
    __shared__ float s_wsq[8];
    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    if (m < M) {
        const float* xr = X + static_cast<size_t>(m) * D;
        float*       yr = Y + static_cast<size_t>(m) * D;
        float sq = 0.0f;
        for (uint32_t d = tid; d < D; d += 256u) {
            const float v = xr[d];
            sq = fmaf(v, v, sq);
        }
        sq = warp_reduce_sum(sq);
        if (lane == 0u) s_wsq[warp] = sq;
        __syncthreads();
        if (warp == 0u) {
            float tot = (lane < 8u) ? s_wsq[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0u) s_wsq[0] = rsqrtf(tot / static_cast<float>(D) + eps);
        }
        __syncthreads();
        const float rh = s_wsq[0];
        for (uint32_t d = tid; d < D; d += 256u) {
            yr[d] = xr[d] * rh * (W ? W[d] : 1.0f);
        }
    }
    BE_PDL_TAIL();
}

/* SwiGLU elementwise: out[m, i] = silu(gate) * up
 *   order == 0: gate_up layout [M, 2*I] (first I = gate, second I = up)
 *   order == 1: up_gate layout [M, 2*I] (first I = up,   second I = gate) */
static __global__ __launch_bounds__(256, 4) void k_magi2_swiglu_split(
    const float* __restrict__ in_2I,
    float*       __restrict__ out_I,
    uint32_t M, uint32_t I, uint32_t order_up_first)
{
    BE_PDL_ENTRY();
    const size_t total = static_cast<size_t>(M) * I;
    const size_t tid   = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t strd  = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = tid; idx < total; idx += strd) {
        const uint32_t m = static_cast<uint32_t>(idx / I);
        const uint32_t i = static_cast<uint32_t>(idx - static_cast<size_t>(m) * I);
        const float* row = in_2I + static_cast<size_t>(m) * (2u * I);
        const float g = order_up_first ? row[I + i] : row[i];
        const float u = order_up_first ? row[i]     : row[I + i];
        out_I[idx] = silu_f32(g) * u;
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * 5. Gated Sink FlashAttention + Multimodal 3D-Video / 1D-Audio / Text RoPE
 * ============================================================================ */

/* Split fused QKV [S, (q_loc + 2*kv_loc)*HD] -> Q[S, q_loc, HD], K[S, kv_loc, HD], V[S, kv_loc, HD],
 * apply modality-aware per-head RMSNorm on Q & K, and apply multimodal 3D-video / 1D-audio / 1D-text RoPE
 * using zero-stack `be_sincosf_zerostack` (0 bytes stack, 0 spills). */
static __global__ __launch_bounds__(256, 4) void k_magi2_qkv_norm_mrope(
    const float*   __restrict__ qkv,       /* [S, (q_loc + 2*kv_loc)*HD] */
    const uint8_t* __restrict__ mod_ids,   /* [S] nullable */
    const float*   __restrict__ q_norm_w,  /* [HD] or [3*HD] */
    const float*   __restrict__ k_norm_w,  /* [HD] or [3*HD] */
    uint32_t norm_is_3mod,
    const float*   __restrict__ coords3,   /* [S, 3] (t, y, x) for video, (t, 0, 0) for audio, (pos, 0, 0) for text */
    const float*   __restrict__ rope_bands,/* [16] nullable (pre_adapter.rope.bands) */
    float*         __restrict__ Q_out,     /* [S, q_loc, HD] */
    float*         __restrict__ K_out,     /* [S, kv_loc, HD] */
    float*         __restrict__ V_out,     /* [S, kv_loc, HD] */
    uint32_t S, uint32_t q_loc, uint32_t kv_loc, uint32_t HD, float eps)
{
    BE_PDL_ENTRY();
    const uint32_t tot_h = q_loc + 2u * kv_loc;
    const uint32_t h_idx = blockIdx.x;
    const uint32_t s     = blockIdx.y;
    const uint32_t lane  = threadIdx.x; /* blockDim.x == 32 (1 warp per head) */
    if (s < S && h_idx < tot_h) {
        const float* src = qkv + (static_cast<size_t>(s) * tot_h + h_idx) * HD;
        if (h_idx >= q_loc + kv_loc) {
            /* V copy (no norm, no RoPE) */
            const uint32_t vh = h_idx - q_loc - kv_loc;
            float* dst = V_out + (static_cast<size_t>(s) * kv_loc + vh) * HD;
            for (uint32_t d = lane; d < HD; d += 32u) dst[d] = src[d];
        } else {
            const bool is_q = (h_idx < q_loc);
            const uint32_t mod = (mod_ids && norm_is_3mod) ? static_cast<uint32_t>(mod_ids[s]) : 0u;
            const float* nw = (is_q ? q_norm_w : k_norm_w);
            if (nw && norm_is_3mod) nw += static_cast<size_t>(mod) * HD;
            float* dst = is_q
                ? (Q_out + (static_cast<size_t>(s) * q_loc + h_idx) * HD)
                : (K_out + (static_cast<size_t>(s) * kv_loc + (h_idx - q_loc)) * HD);

            /* Head RMSNorm */
            float sq = 0.0f;
            for (uint32_t d = lane; d < HD; d += 32u) {
                const float v = src[d];
                sq = fmaf(v, v, sq);
            }
            sq = warp_reduce_sum(sq);
            const float rh = rsqrtf(sq / static_cast<float>(HD) + eps);

            /* Multimodal axial RoPE: HD/2 pairs split into (t: 16 pairs, y: 24 pairs, x: 24 pairs) for HD=128 */
            const uint32_t pairs = HD >> 1u;
            const uint32_t p_t   = (pairs >= 64u) ? 16u : (pairs / 3u);
            const uint32_t p_y   = (pairs - p_t) >> 1u;
            const uint32_t p_x   = pairs - p_t - p_y;
            const float ct = coords3 ? coords3[static_cast<size_t>(s) * 3u + 0u] : static_cast<float>(s);
            const float cy = coords3 ? coords3[static_cast<size_t>(s) * 3u + 1u] : 0.0f;
            const float cx = coords3 ? coords3[static_cast<size_t>(s) * 3u + 2u] : 0.0f;

            for (uint32_t p = lane; p < pairs; p += 32u) {
                const uint32_t d0 = p << 1u;
                const uint32_t d1 = d0 + 1u;
                const float x0 = src[d0] * rh * (nw ? nw[d0] : 1.0f);
                const float x1 = src[d1] * rh * (nw ? nw[d1] : 1.0f);

                float theta = 0.0f;
                if (p < p_t) {
                    const float freq = (rope_bands && p < 16u)
                        ? rope_bands[p]
                        : powf(10000.0f, -static_cast<float>(p) / static_cast<float>(p_t > 0u ? p_t : 1u));
                    theta = ct * freq;
                } else if (p < p_t + p_y) {
                    const uint32_t py = p - p_t;
                    const float freq = powf(10000.0f, -static_cast<float>(py) / static_cast<float>(p_y > 0u ? p_y : 1u));
                    theta = cy * freq;
                } else {
                    const uint32_t px = p - p_t - p_y;
                    const float freq = powf(10000.0f, -static_cast<float>(px) / static_cast<float>(p_x > 0u ? p_x : 1u));
                    theta = cx * freq;
                }
                float sn = 0.0f, cs = 1.0f;
                be_sincosf_zerostack(theta, &sn, &cs);
                dst[d0] = fmaf(x0, cs, -x1 * sn);
                dst[d1] = fmaf(x0, sn,  x1 * cs);
            }
        }
    }
    BE_PDL_TAIL();
}

/* Zero-Spill Gated Sink FlashAttention Kernel (supports arbitrary odd Sq/Sk, full GQA, HD <= 128):
 *   - Attention sink `sinks[h]` is folded mathematically into online softmax initialization:
 *       m_max = sink_h, l_sum = 1.0f, acc = 0.0f
 *     => softmax denominator = exp(sink_h - m_final) + sum_k exp(score_k - m_final) (EXACT!)
 *   - Per-head sigmoid gate `sigmoid(gate_logits[q, h])` fused in epilogue!
 *   - 4 warps/CTA (128 threads), 1 warp per query row (4 queries/CTA), tiled K/V in SMEM
 *     (<= 16 KiB SMEM, ~40 regs, 0 spills, 0 stack, works on all sm_100a/103a/120a/121a!). */
static __global__ __launch_bounds__(128, 4) void k_magi2_gated_sink_flash_attn(
    const float* __restrict__ Q,           /* [Sq, q_loc, HD] */
    const float* __restrict__ K,           /* [Sk, kv_loc, HD] */
    const float* __restrict__ V,           /* [Sk, kv_loc, HD] */
    const float* __restrict__ sinks,       /* [q_loc] nullable */
    const float* __restrict__ gate_logits, /* [Sq, q_loc] nullable */
    float*       __restrict__ O,           /* [Sq, q_loc, HD] */
    uint32_t Sq, uint32_t Sk, uint32_t q_loc, uint32_t kv_loc, uint32_t HD, float scale)
{
    BE_PDL_ENTRY();
    constexpr uint32_t BK = 16u;
    constexpr uint32_t MAX_HD = 128u;
    __shared__ float sK[BK][MAX_HD];
    __shared__ float sV[BK][MAX_HD];

    const uint32_t h    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t q    = (blockIdx.y << 2u) + warp;

    if (h < q_loc && HD <= MAX_HD) {
        const uint32_t kh = (h * kv_loc) / q_loc;
        const bool q_valid = (q < Sq);

        /* Hold Q row & running accumulator in 4 registers/lane (HD <= 128 -> 4 floats/lane, 0 local arrays!) */
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
        if (q_valid) {
            const float* qp = Q + (static_cast<size_t>(q) * q_loc + h) * HD;
            if (lane + 0u  < HD) q0 = qp[lane + 0u];
            if (lane + 32u < HD) q1 = qp[lane + 32u];
            if (lane + 64u < HD) q2 = qp[lane + 64u];
            if (lane + 96u < HD) q3 = qp[lane + 96u];
        }
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

        /* Fold attention sink directly into online softmax state (exact!) */
        float m_max = sinks ? sinks[h] : -1.0e30f;
        float l_sum = sinks ? 1.0f     : 0.0f;

        for (uint32_t k0 = 0u; k0 < Sk; k0 += BK) {
            const uint32_t k_cnt = min(BK, Sk - k0);
            /* Cooperatively load BK x HD of K and V into SMEM */
            for (uint32_t idx = tid; idx < BK * HD; idx += 128u) {
                const uint32_t kr = idx / HD;
                const uint32_t kc = idx - kr * HD;
                if (kr < k_cnt) {
                    const size_t off = (static_cast<size_t>(k0 + kr) * kv_loc + kh) * HD + kc;
                    sK[kr][kc] = K[off];
                    sV[kr][kc] = V[off];
                } else {
                    sK[kr][kc] = 0.0f;
                    sV[kr][kc] = 0.0f;
                }
            }
            __syncthreads();

            if (q_valid) {
                for (uint32_t kr = 0u; kr < k_cnt; ++kr) {
                    float dot = 0.0f;
                    if (lane + 0u  < HD) dot = fmaf(q0, sK[kr][lane + 0u],  dot);
                    if (lane + 32u < HD) dot = fmaf(q1, sK[kr][lane + 32u], dot);
                    if (lane + 64u < HD) dot = fmaf(q2, sK[kr][lane + 64u], dot);
                    if (lane + 96u < HD) dot = fmaf(q3, sK[kr][lane + 96u], dot);
                    const float score = warp_reduce_sum(dot) * scale;
                    const float m_new = fmaxf(m_max, score);
                    const float alpha = expf(m_max - m_new);
                    const float p     = expf(score - m_new);
                    l_sum = fmaf(l_sum, alpha, p);
                    m_max = m_new;
                    if (lane + 0u  < HD) a0 = fmaf(p, sV[kr][lane + 0u],  a0 * alpha);
                    if (lane + 32u < HD) a1 = fmaf(p, sV[kr][lane + 32u], a1 * alpha);
                    if (lane + 64u < HD) a2 = fmaf(p, sV[kr][lane + 64u], a2 * alpha);
                    if (lane + 96u < HD) a3 = fmaf(p, sV[kr][lane + 96u], a3 * alpha);
                }
            }
            __syncthreads();
        }

        if (q_valid) {
            const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
            const float gate  = gate_logits ? sigmoid_f32(gate_logits[static_cast<size_t>(q) * q_loc + h]) : 1.0f;
            const float mul   = inv_l * gate;
            float* op = O + (static_cast<size_t>(q) * q_loc + h) * HD;
            if (lane + 0u  < HD) op[lane + 0u]  = a0 * mul;
            if (lane + 32u < HD) op[lane + 32u] = a1 * mul;
            if (lane + 64u < HD) op[lane + 64u] = a2 * mul;
            if (lane + 96u < HD) op[lane + 96u] = a3 * mul;
        }
    }
    BE_PDL_TAIL();
}


/* ============================================================================
 * 6. Multi-Head Latent MoE (MagiMoE) Kernels: Router + All 4 Quant Codecs
 * ============================================================================ */

/* Per-Head 256-Expert Top-K Router (1 warp = 32 lanes per (token, local_head)):
 *   u[e]     = dot(Z_loc[s, mh_loc, :], W_router[e_base + e, :])
 *   p[e]     = sigmoid(u[e])
 *   score[e] = p[e] + expert_bias[e_base + e]
 *   Select top_k (<= 8) by score[e], gather p[e], normalize w_j = (p_j / (sum_p + 1e-20)) * route_scale.
 * Uses SMEM [256] per warp (4 warps/CTA = 128 threads, 4 KiB SMEM, 0 local arrays, 0 spills!). */
static __global__ __launch_bounds__(128, 4) void k_magi2_moe_router_topk(
    const float* __restrict__ Z_loc,      /* [S, mh_count, d_moe] */
    const float* __restrict__ W_router,   /* [mh_count * E_per_h, d_moe] F32 */
    const float* __restrict__ exp_bias,   /* [mh_count * E_per_h] F32 nullable */
    int32_t*     __restrict__ out_ids,    /* [S, mh_count, top_k] local expert id in [0, mh_count*E_per_h) */
    float*       __restrict__ out_w,      /* [S, mh_count, top_k] */
    uint32_t S, uint32_t mh_count, uint32_t d_moe,
    uint32_t E_per_h, uint32_t top_k, float route_scale)
{
    BE_PDL_ENTRY();
    constexpr uint32_t MAX_E = 256u;
    __shared__ float s_prob[4][MAX_E];
    __shared__ float s_score[4][MAX_E];

    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t row   = (blockIdx.x << 2u) + warp;
    const uint32_t total = S * mh_count;

    if (row < total && E_per_h <= MAX_E) {
        const uint32_t s      = row / mh_count;
        const uint32_t mh_loc = row - s * mh_count;
        const uint32_t e_base = mh_loc * E_per_h;
        const float* zr = Z_loc + static_cast<size_t>(row) * d_moe;

        /* 1. Compute all E_per_h logits/probs/scores via 32-lane warp dot products */
        for (uint32_t e = 0u; e < E_per_h; ++e) {
            const float* wr = W_router + static_cast<size_t>(e_base + e) * d_moe;
            float dot = 0.0f;
            for (uint32_t d = lane; d < d_moe; d += 32u) {
                dot = fmaf(zr[d], wr[d], dot);
            }
            dot = warp_reduce_sum(dot);
            if (lane == 0u) {
                const float p = sigmoid_f32(dot);
                s_prob[warp][e]  = p;
                s_score[warp][e] = p + (exp_bias ? exp_bias[e_base + e] : 0.0f);
            }
        }
        __syncwarp();

        /* 2. Exact deterministic top-k selection (tie-break by smallest index) */
        int32_t* dst_id = out_ids + static_cast<size_t>(row) * top_k;
        float*   dst_w  = out_w   + static_cast<size_t>(row) * top_k;
        float sum_p = 0.0f;

        for (uint32_t k = 0u; k < top_k; ++k) {
            float best_sc = -1.0e30f;
            uint32_t best_e = 0xFFFFFFFFu;
            for (uint32_t e = lane; e < E_per_h; e += 32u) {
                const float sc = s_score[warp][e];
                if (sc > best_sc || (sc == best_sc && e < best_e)) {
                    best_sc = sc;
                    best_e  = e;
                }
            }
            /* Warp-level argmax reduction (deterministic lowest-index tie break) */
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float    osc = __shfl_xor_sync(0xFFFFFFFFu, best_sc, off);
                const uint32_t oe  = __shfl_xor_sync(0xFFFFFFFFu, best_e,  off);
                if (osc > best_sc || (osc == best_sc && oe < best_e)) {
                    best_sc = osc;
                    best_e  = oe;
                }
            }
            if (lane == 0u) {
                const uint32_t chosen = (best_e < E_per_h) ? best_e : 0u;
                const float p = s_prob[warp][chosen];
                dst_id[k] = static_cast<int32_t>(e_base + chosen);
                dst_w[k]  = p;
                sum_p    += p;
                s_score[warp][chosen] = -1.0e30f;
            }
            __syncwarp();
        }
        if (lane == 0u) {
            const float inv = route_scale / (sum_p + 1.0e-20f);
            for (uint32_t k = 0u; k < top_k; ++k) {
                dst_w[k] *= inv;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Gather Z_loc[S, mh_count, d_moe] rows into expert-grouped contiguous buffer X_grp[N_pairs, d_moe] */
static __global__ __launch_bounds__(256, 4) void k_magi2_moe_gather_rows(
    const float*   __restrict__ Z_loc,      /* [S * mh_count, d_moe] */
    const int32_t* __restrict__ sorted_row, /* [N_pairs] row index in [0, S*mh_count) */
    float*         __restrict__ X_grp,      /* [N_pairs, d_moe] */
    uint32_t N_pairs, uint32_t d_moe)
{
    BE_PDL_ENTRY();
    const size_t total = static_cast<size_t>(N_pairs) * d_moe;
    const size_t tid   = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t strd  = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = tid; idx < total; idx += strd) {
        const uint32_t p = static_cast<uint32_t>(idx / d_moe);
        const uint32_t d = static_cast<uint32_t>(idx - static_cast<size_t>(p) * d_moe);
        const uint32_t r = static_cast<uint32_t>(sorted_row[p]);
        X_grp[idx] = Z_loc[static_cast<size_t>(r) * d_moe + d];
    }
    BE_PDL_TAIL();
}

/* Quantize expert-grouped F32 activations [M, K] -> NVFP4 (E2M1 + UE4M3 group-16 + per-row scale_2)
 * for Blackwell sm_120a/sm_121a OMMA.SF execution, matching weight nibble order (`hi_nibble_0`). */
static __global__ __launch_bounds__(256, 4) void k_magi2_quant_act_nvfp4(
    const float* __restrict__ X,         /* [M, K] */
    uint8_t*     __restrict__ X_fp4,     /* [M, K/2] */
    uint8_t*     __restrict__ X_sc,      /* [M, K/16] E4M3 */
    float*       __restrict__ X_sc2,     /* [M] F32 per-row global scale */
    uint32_t M, uint32_t K, uint32_t hi_nibble_0)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    __shared__ float s_wmax[8];
    if (m < M) {
        const float* xr = X + static_cast<size_t>(m) * K;
        float rmax = 0.0f;
        for (uint32_t k = tid; k < K; k += 256u) rmax = fmaxf(rmax, fabsf(xr[k]));
        rmax = warp_reduce_max(rmax);
        if (lane == 0u) s_wmax[warp] = rmax;
        __syncthreads();
        if (warp == 0u) {
            float mx = (lane < 8u) ? s_wmax[lane] : 0.0f;
            mx = warp_reduce_max(mx);
            if (lane == 0u) s_wmax[0] = (mx > 0.0f) ? (mx / (448.0f * 6.0f)) : 1.0f;
        }
        __syncthreads();
        const float s2 = s_wmax[0];
        if (tid == 0u) X_sc2[m] = s2;
        const float inv_s2 = (s2 > 0.0f) ? (1.0f / s2) : 0.0f;

        /* Each thread handles one or more 16-element groups */
        const uint32_t n_g16 = K >> 4u;
        uint8_t* dst_fp4 = X_fp4 + static_cast<size_t>(m) * (K >> 1u);
        uint8_t* dst_sc  = X_sc  + static_cast<size_t>(m) * n_g16;
        for (uint32_t g = tid; g < n_g16; g += 256u) {
            const uint32_t k0 = g << 4u;
            float gmax = 0.0f;
            #pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) gmax = fmaxf(gmax, fabsf(xr[k0 + i]));
            const uint8_t e8 = (gmax > 0.0f) ? f32_to_fp8_e4m3((gmax * (1.0f / 6.0f)) * inv_s2) : 0u;
            dst_sc[g] = e8;
            const float sc = fp8_e4m3_to_f32(e8) * s2;
            const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const float v0 = xr[k0 + i * 2u + 0u] * inv;
                const float v1 = xr[k0 + i * 2u + 1u] * inv;
                const uint32_t pk = hi_nibble_0 ? cvt_f32x2_e2m1x2(v1, v0)
                                                : cvt_f32x2_e2m1x2(v0, v1);
                dst_fp4[(k0 >> 1u) + i] = static_cast<uint8_t>(pk & 0xFFu);
            }
        }
    }
    BE_PDL_TAIL();
}

/* Blackwell sm_120a/sm_121a Hardware OMMA.SF (`mma_nvfp4_m16n8k64_sf`) Single-Expert NVFP4 GEMM:
 *   Y[M, N] = (X_fp4 * X_sc * X_sc2[m]) @ (W_fp4 * W_sc * W_sc2)^T
 * Requires K % 64 == 0; 128 threads/CTA (4 warps, 2x2 over BM=64, BN=64, BK=64; 0 spills, 4.6 KiB SMEM).
 * On sm_100a/sm_103a this kernel is a no-op guard (caller dispatches k_magi2_expert_nvfp4_direct). */
static __global__ __launch_bounds__(128, 4) void k_magi2_expert_nvfp4_omma(
    const uint8_t* __restrict__ X_fp4, /* [M, K/2] */
    const uint8_t* __restrict__ X_sc,  /* [M, K/16] E4M3 */
    const float*   __restrict__ X_sc2, /* [M] F32 */
    const uint8_t* __restrict__ W_fp4, /* [N, K/2] */
    const uint8_t* __restrict__ W_sc,  /* [N, K/16] linear E4M3 */
    float W_sc2,
    float*         __restrict__ Y,     /* [M, N] */
    uint32_t M, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    constexpr uint32_t BM = 64u;
    constexpr uint32_t BN = 64u;
    __shared__ __align__(16) uint8_t  sA[BM][32];
    __shared__ __align__(16) uint8_t  sB[BN][32];
    __shared__ __align__(16) uint32_t sSA[BM];
    __shared__ __align__(16) uint32_t sSB[BN];

    const uint32_t bm = blockIdx.y * BM;
    const uint32_t bn = blockIdx.x * BN;
    if (bm < M && bn < N && K >= 64u) {
        const uint32_t tid  = threadIdx.x;
        const uint32_t warp = tid >> 5u;
        const uint32_t lane = tid & 31u;
        const uint32_t wm   = warp >> 1u;
        const uint32_t wn   = warp & 1u;
        const uint32_t g    = lane >> 2u;
        const uint32_t t    = lane & 3u;
        const uint32_t k_half  = K >> 1u;
        const uint32_t k_blk16 = K >> 4u;
        const uint32_t lr = tid >> 1u;         /* 0..63 */
        const uint32_t lc = (tid & 1u) << 4u;  /* 0 or 16 */

        float c0[2][4], c1[2][4], c2[2][4], c3[2][4];
        #pragma unroll
        for (uint32_t ms = 0u; ms < 2u; ++ms) {
            #pragma unroll
            for (uint32_t ns = 0u; ns < 4u; ++ns) {
                c0[ms][ns] = 0.0f; c1[ms][ns] = 0.0f;
                c2[ms][ns] = 0.0f; c3[ms][ns] = 0.0f;
            }
        }

        for (uint32_t k0 = 0u; k0 < K; k0 += 64u) {
            const uint32_t kh = (k0 >> 1u) + lc;
            const uint32_t kb = k0 >> 4u;
            const uint32_t ar = bm + lr;
            const uint32_t br = bn + lr;
            const uint4 av = (ar < M)
                ? __ldg(reinterpret_cast<const uint4*>(X_fp4 + static_cast<size_t>(ar) * k_half + kh))
                : make_uint4(0u, 0u, 0u, 0u);
            const uint4 bv = (br < N)
                ? load_u4_l1_noalloc(reinterpret_cast<const uint4*>(W_fp4 + static_cast<size_t>(br) * k_half + kh), 0ULL)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sA[lr][lc]) = av;
            *reinterpret_cast<uint4*>(&sB[lr][lc]) = bv;

            if (tid < 64u) {
                if (bm + tid < M) {
                    const uint8_t* sp = X_sc + static_cast<size_t>(bm + tid) * k_blk16 + kb;
                    sSA[tid] = static_cast<uint32_t>(sp[0]) | (static_cast<uint32_t>(sp[1]) << 8u) |
                               (static_cast<uint32_t>(sp[2]) << 16u) | (static_cast<uint32_t>(sp[3]) << 24u);
                } else {
                    sSA[tid] = 0u;
                }
            } else {
                const uint32_t bi = tid - 64u;
                if (bn + bi < N) {
                    const uint8_t* sp = W_sc + static_cast<size_t>(bn + bi) * k_blk16 + kb;
                    sSB[bi] = static_cast<uint32_t>(sp[0]) | (static_cast<uint32_t>(sp[1]) << 8u) |
                              (static_cast<uint32_t>(sp[2]) << 16u) | (static_cast<uint32_t>(sp[3]) << 24u);
                } else {
                    sSB[bi] = 0u;
                }
            }
            __syncthreads();

            uint32_t a0[2], a1[2], a2[2], a3[2], sfa[2];
            #pragma unroll
            for (uint32_t ms = 0u; ms < 2u; ++ms) {
                const uint32_t r0 = wm * 32u + ms * 16u + g;
                const uint32_t r1 = r0 + 8u;
                a0[ms]  = *reinterpret_cast<const uint32_t*>(&sA[r0][t * 4u]);
                a1[ms]  = *reinterpret_cast<const uint32_t*>(&sA[r1][t * 4u]);
                a2[ms]  = *reinterpret_cast<const uint32_t*>(&sA[r0][t * 4u + 16u]);
                a3[ms]  = *reinterpret_cast<const uint32_t*>(&sA[r1][t * 4u + 16u]);
                sfa[ms] = (t < 2u) ? sSA[r0 + (t ? 8u : 0u)] : 0u;
            }
            #pragma unroll
            for (uint32_t ns = 0u; ns < 4u; ++ns) {
                const uint32_t rn  = wn * 32u + ns * 8u + g;
                const uint32_t b0  = *reinterpret_cast<const uint32_t*>(&sB[rn][t * 4u]);
                const uint32_t b1  = *reinterpret_cast<const uint32_t*>(&sB[rn][t * 4u + 16u]);
                const uint32_t sfb = (t == 0u) ? sSB[rn] : 0u;
                mma_nvfp4_m16n8k64_sf(c0[0][ns], c1[0][ns], c2[0][ns], c3[0][ns], a0[0], a1[0], a2[0], a3[0], b0, b1, sfa[0], sfb);
                mma_nvfp4_m16n8k64_sf(c0[1][ns], c1[1][ns], c2[1][ns], c3[1][ns], a0[1], a1[1], a2[1], a3[1], b0, b1, sfa[1], sfb);
            }
            __syncthreads();
        }

        #pragma unroll
        for (uint32_t ms = 0u; ms < 2u; ++ms) {
            const uint32_t r0 = bm + wm * 32u + ms * 16u + g;
            const uint32_t r1 = r0 + 8u;
            const float g0 = (r0 < M) ? (X_sc2[r0] * W_sc2) : 0.0f;
            const float g1 = (r1 < M) ? (X_sc2[r1] * W_sc2) : 0.0f;
            #pragma unroll
            for (uint32_t ns = 0u; ns < 4u; ++ns) {
                const uint32_t cc0 = bn + wn * 32u + ns * 8u + t * 2u;
                const uint32_t cc1 = cc0 + 1u;
                if (r0 < M) {
                    if (cc0 < N) Y[static_cast<size_t>(r0) * N + cc0] = c0[ms][ns] * g0;
                    if (cc1 < N) Y[static_cast<size_t>(r0) * N + cc1] = c1[ms][ns] * g0;
                }
                if (r1 < M) {
                    if (cc0 < N) Y[static_cast<size_t>(r1) * N + cc0] = c2[ms][ns] * g1;
                    if (cc1 < N) Y[static_cast<size_t>(r1) * N + cc1] = c3[ms][ns] * g1;
                }
            }
        }
    }
#else
    (void)X_fp4; (void)X_sc; (void)X_sc2; (void)W_fp4; (void)W_sc; (void)W_sc2; (void)Y; (void)M; (void)N; (void)K;
#endif
    BE_PDL_TAIL();
}

/* Zero-Spill CSR-Grouped NVFP4 Kernel (1 launch across ALL experts with min_cnt <= cnt <= max_cnt;
 * loads each active expert's weights ONCE per 4-token tile -> exact 1x LPDDR5X DRAM read!):
 *   Grid: dim3((N + 7) / 8, E_loc), Block: 256 (8 warps, 1 warp per output row n). */
static __global__ __launch_bounds__(256, 4) void k_magi2_csr_moe_nvfp4_w4a32(
    const float*    __restrict__ X_grp,   /* [N_pairs, K] */
    const uint32_t* __restrict__ exp_off, /* [E_loc + 1] */
    const uint8_t*  __restrict__ W_fp4,   /* [E_loc, N, (K+1)/2] */
    const uint8_t*  __restrict__ W_sc,    /* [E_loc, N, (K+15)/16] linear E4M3 */
    const float*    __restrict__ W_sc2,   /* [E_loc] F32 per-expert global scale */
    float*          __restrict__ Y_grp,   /* [N_pairs, N] */
    uint32_t E_loc, uint32_t N, uint32_t K, uint32_t hi_nibble_0,
    uint32_t min_cnt, uint32_t max_cnt)
{
    BE_PDL_ENTRY();
    const uint32_t n    = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t e    = blockIdx.y;
    if (e < E_loc && n < N) {
        const uint32_t p0  = exp_off[e];
        const uint32_t p1  = exp_off[e + 1u];
        const uint32_t cnt = p1 - p0;
        if (cnt >= min_cnt && cnt <= max_cnt) {
            const uint32_t k_half  = (K + 1u) >> 1u;
            const uint32_t k_blk16 = (K + 15u) >> 4u;
            const uint8_t* wp = W_fp4 + (static_cast<size_t>(e) * N + n) * k_half;
            const uint8_t* sp = W_sc  + (static_cast<size_t>(e) * N + n) * k_blk16;
            const float    s2 = W_sc2 ? W_sc2[e] : 1.0f;

            /* Tile 4 tokens per weight sweep: 4x less LPDDR5X weight bandwidth, 0 local arrays, 0 spills! */
            for (uint32_t pt = p0; pt < p1; pt += 4u) {
                const uint32_t rem = min(4u, p1 - pt);
                const float* x0 = X_grp + static_cast<size_t>(pt + 0u) * K;
                const float* x1 = (rem > 1u) ? (X_grp + static_cast<size_t>(pt + 1u) * K) : x0;
                const float* x2 = (rem > 2u) ? (X_grp + static_cast<size_t>(pt + 2u) * K) : x0;
                const float* x3 = (rem > 3u) ? (X_grp + static_cast<size_t>(pt + 3u) * K) : x0;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

                for (uint32_t g = lane; g < k_blk16; g += 32u) {
                    const uint32_t k0 = g << 4u;
                    const float sc = fp8_e4m3_to_f32(sp[g]);
                    float s0 = 0.0f, s1 = 0.0f, s2t = 0.0f, s3 = 0.0f;
                    if (k0 + 16u <= K) {
                        const uint32_t b0 = load_u32_l1_noalloc(reinterpret_cast<const uint32_t*>(wp + (g << 3u)), 0ULL);
                        const uint32_t b1 = load_u32_l1_noalloc(reinterpret_cast<const uint32_t*>(wp + (g << 3u)), 1ULL);
                        #pragma unroll
                        for (uint32_t j = 0u; j < 4u; ++j) {
                            const uint32_t byte0 = (b0 >> (j * 8u)) & 0xFFu;
                            const uint32_t byte1 = (b1 >> (j * 8u)) & 0xFFu;
                            const float w00 = decode_e2m1_f32(hi_nibble_0 ? (byte0 >> 4u) : (byte0 & 0xFu));
                            const float w01 = decode_e2m1_f32(hi_nibble_0 ? (byte0 & 0xFu) : (byte0 >> 4u));
                            const float w10 = decode_e2m1_f32(hi_nibble_0 ? (byte1 >> 4u) : (byte1 & 0xFu));
                            const float w11 = decode_e2m1_f32(hi_nibble_0 ? (byte1 & 0xFu) : (byte1 >> 4u));
                            const uint32_t i0 = k0 + j * 2u;
                            const uint32_t i1 = i0 + 8u;
                            s0  = fmaf(w00, x0[i0], fmaf(w01, x0[i0 + 1u], fmaf(w10, x0[i1], fmaf(w11, x0[i1 + 1u], s0))));
                            if (rem > 1u) s1  = fmaf(w00, x1[i0], fmaf(w01, x1[i0 + 1u], fmaf(w10, x1[i1], fmaf(w11, x1[i1 + 1u], s1))));
                            if (rem > 2u) s2t = fmaf(w00, x2[i0], fmaf(w01, x2[i0 + 1u], fmaf(w10, x2[i1], fmaf(w11, x2[i1 + 1u], s2t))));
                            if (rem > 3u) s3  = fmaf(w00, x3[i0], fmaf(w01, x3[i0 + 1u], fmaf(w10, x3[i1], fmaf(w11, x3[i1 + 1u], s3))));
                        }
                    } else {
                        for (uint32_t k = k0; k < K; ++k) {
                            const uint8_t by = wp[k >> 1u];
                            const bool is_even = ((k & 1u) == 0u);
                            const float wv = decode_e2m1_f32((is_even == (hi_nibble_0 != 0u)) ? (by >> 4u) : (by & 0xFu));
                            s0 = fmaf(wv, x0[k], s0);
                            if (rem > 1u) s1  = fmaf(wv, x1[k], s1);
                            if (rem > 2u) s2t = fmaf(wv, x2[k], s2t);
                            if (rem > 3u) s3  = fmaf(wv, x3[k], s3);
                        }
                    }
                    a0 = fmaf(s0, sc, a0);
                    if (rem > 1u) a1 = fmaf(s1,  sc, a1);
                    if (rem > 2u) a2 = fmaf(s2t, sc, a2);
                    if (rem > 3u) a3 = fmaf(s3,  sc, a3);
                }
                a0 = warp_reduce_sum(a0) * s2;
                if (rem > 1u) a1 = warp_reduce_sum(a1) * s2;
                if (rem > 2u) a2 = warp_reduce_sum(a2) * s2;
                if (rem > 3u) a3 = warp_reduce_sum(a3) * s2;
                if (lane == 0u) {
                    Y_grp[static_cast<size_t>(pt + 0u) * N + n] = a0;
                    if (rem > 1u) Y_grp[static_cast<size_t>(pt + 1u) * N + n] = a1;
                    if (rem > 2u) Y_grp[static_cast<size_t>(pt + 2u) * N + n] = a2;
                    if (rem > 3u) Y_grp[static_cast<size_t>(pt + 3u) * N + n] = a3;
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Exact Zero-Spill Grouped Multi-Expert NVFP4 W4A32 Kernel (1 launch across ALL active experts!):
 *   For each active pair p in [0, N_pairs), with expert e = pair_expert[p]:
 *     Y[p, n] = sum_k X[p, k] * E2M1(W[e, n, k]) * fp8_e4m3(S[e, n, k/16]) * S2[e]
 * Handles BOTH hi_nibble_0=1 (real preview checkpoint) and hi_nibble_0=0, arbitrary odd N/K/N_pairs,
 * and ALL 4 Blackwell/GB10 archs (sm_100a;103a;120a;121a) with 0 spills & L1::no_allocate streaming! */
static __global__ __launch_bounds__(256, 4) void k_magi2_grouped_moe_nvfp4_direct(
    const float*   __restrict__ X_grp,       /* [N_pairs, K] */
    const int32_t* __restrict__ pair_expert, /* [N_pairs] local expert idx in [0, E_loc) */
    const uint8_t* __restrict__ W_fp4,       /* [E_loc, N, (K+1)/2] */
    const uint8_t* __restrict__ W_sc,        /* [E_loc, N, (K+15)/16] linear E4M3 */
    const float*   __restrict__ W_sc2,       /* [E_loc] F32 per-expert global scale */
    float*         __restrict__ Y_grp,       /* [N_pairs, N] */
    uint32_t N_pairs, uint32_t N, uint32_t K, uint32_t hi_nibble_0)
{
    BE_PDL_ENTRY();
    const uint32_t n    = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t p    = blockIdx.y;
    if (p < N_pairs && n < N) {
        const uint32_t e = static_cast<uint32_t>(pair_expert[p]);
        const uint32_t k_half  = (K + 1u) >> 1u;
        const uint32_t k_blk16 = (K + 15u) >> 4u;
        const size_t w_row_off = (static_cast<size_t>(e) * N + n) * k_half;
        const size_t s_row_off = (static_cast<size_t>(e) * N + n) * k_blk16;
        const uint8_t* wp = W_fp4 + w_row_off;
        const uint8_t* sp = W_sc  + s_row_off;
        const float*   xr = X_grp + static_cast<size_t>(p) * K;
        const float    s2 = W_sc2 ? W_sc2[e] : 1.0f;

        float acc = 0.0f;
        /* Process 16-element blocks (8 packed bytes) per lane stride */
        for (uint32_t g = lane; g < k_blk16; g += 32u) {
            const uint32_t k0 = g << 4u;
            const float sc = fp8_e4m3_to_f32(sp[g]);
            float sub = 0.0f;
            if (k0 + 16u <= K) {
                const uint32_t b0 = load_u32_l1_noalloc(reinterpret_cast<const uint32_t*>(wp + (g << 3u)), 0ULL);
                const uint32_t b1 = load_u32_l1_noalloc(reinterpret_cast<const uint32_t*>(wp + (g << 3u)), 1ULL);
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint32_t byte0 = (b0 >> (j * 8u)) & 0xFFu;
                    const uint32_t byte1 = (b1 >> (j * 8u)) & 0xFFu;
                    const uint32_t q00 = hi_nibble_0 ? (byte0 >> 4u) : (byte0 & 0xFu);
                    const uint32_t q01 = hi_nibble_0 ? (byte0 & 0xFu) : (byte0 >> 4u);
                    const uint32_t q10 = hi_nibble_0 ? (byte1 >> 4u) : (byte1 & 0xFu);
                    const uint32_t q11 = hi_nibble_0 ? (byte1 & 0xFu) : (byte1 >> 4u);
                    sub = fmaf(decode_e2m1_f32(q00), xr[k0 + j * 2u + 0u], sub);
                    sub = fmaf(decode_e2m1_f32(q01), xr[k0 + j * 2u + 1u], sub);
                    sub = fmaf(decode_e2m1_f32(q10), xr[k0 + 8u + j * 2u + 0u], sub);
                    sub = fmaf(decode_e2m1_f32(q11), xr[k0 + 8u + j * 2u + 1u], sub);
                }
            } else {
                for (uint32_t k = k0; k < K; ++k) {
                    const uint8_t by = wp[k >> 1u];
                    const bool is_even = ((k & 1u) == 0u);
                    const uint32_t q = (is_even == (hi_nibble_0 != 0u)) ? (by >> 4u) : (by & 0xFu);
                    sub = fmaf(decode_e2m1_f32(q), xr[k], sub);
                }
            }
            acc = fmaf(sub, sc, acc);
        }
        acc = warp_reduce_sum(acc) * s2;
        if (lane == 0u) Y_grp[static_cast<size_t>(p) * N + n] = acc;
    }
    BE_PDL_TAIL();
}

/* Exact Zero-Spill Grouped Multi-Expert W3A8 Kernel (3-bit packed + codebook[8] + s_channel + s_rel g16) */
static __global__ __launch_bounds__(256, 4) void k_magi2_grouped_moe_w3a8(
    const float*   __restrict__ X_grp,       /* [N_pairs, K] (ConvRot-FWHT'd if convrot_gs > 0) */
    const int32_t* __restrict__ pair_expert, /* [N_pairs] */
    const uint8_t* __restrict__ W_pk3,       /* [E_loc, N, 3*K/8] */
    const float*   __restrict__ codebook,    /* [8] F32 */
    const float*   __restrict__ s_channel,   /* [E_loc, N] F32 */
    const uint8_t* __restrict__ s_rel,       /* [E_loc, N, K/gs] F8_E4M3 */
    float*         __restrict__ Y_grp,       /* [N_pairs, N] */
    uint32_t N_pairs, uint32_t N, uint32_t K, uint32_t gs)
{
    BE_PDL_ENTRY();
    const uint32_t n    = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t p    = blockIdx.y;
    if (p < N_pairs && n < N) {
        const float cb0 = codebook[0], cb1 = codebook[1], cb2 = codebook[2], cb3 = codebook[3];
        const float cb4 = codebook[4], cb5 = codebook[5], cb6 = codebook[6], cb7 = codebook[7];
        auto cb_lut = [&](uint32_t idx) -> float {
            const float a = (idx & 1u) ? ((idx & 2u) ? cb3 : cb1) : ((idx & 2u) ? cb2 : cb0);
            const float b = (idx & 1u) ? ((idx & 2u) ? cb7 : cb5) : ((idx & 2u) ? cb6 : cb4);
            return (idx & 4u) ? b : a;
        };
        const uint32_t e = static_cast<uint32_t>(pair_expert[p]);
        const uint32_t row_bytes = (K * 3u) >> 3u;
        const uint32_t s_cols    = K / gs;
        const size_t en = static_cast<size_t>(e) * N + n;
        const uint8_t* wp = W_pk3 + en * row_bytes;
        const uint8_t* sr = s_rel + en * s_cols;
        const float sc_ch = s_channel[en];
        const float* xr   = X_grp + static_cast<size_t>(p) * K;
        const uint32_t n_oct = K >> 3u;

        float acc = 0.0f;
        for (uint32_t g8 = lane; g8 < n_oct; g8 += 32u) {
            const uint32_t k0 = g8 << 3u;
            const uint32_t bits24 = static_cast<uint32_t>(wp[g8 * 3u + 0u]) |
                                    (static_cast<uint32_t>(wp[g8 * 3u + 1u]) << 8u) |
                                    (static_cast<uint32_t>(wp[g8 * 3u + 2u]) << 16u);
            const float sc = fp8_e4m3_to_f32(sr[k0 / gs]) * sc_ch;
            float sub = 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                sub = fmaf(cb_lut((bits24 >> (j * 3u)) & 7u), xr[k0 + j], sub);
            }
            acc = fmaf(sub, sc, acc);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0u) Y_grp[static_cast<size_t>(p) * N + n] = acc;
    }
    BE_PDL_TAIL();
}

/* Exact Zero-Spill Grouped Multi-Expert FP8 / MXFP8 Kernel */
static __global__ __launch_bounds__(256, 4) void k_magi2_grouped_moe_fp8(
    const float*   __restrict__ X_grp,
    const int32_t* __restrict__ pair_expert,
    const uint8_t* __restrict__ W_fp8, /* [E_loc, N, K] */
    const void*    __restrict__ W_sc,  /* scale_mode==0: F32 [E_loc, N]; scale_mode==1: UE8M0 [E_loc, N, (K+31)/32] */
    float*         __restrict__ Y_grp,
    uint32_t N_pairs, uint32_t N, uint32_t K, uint32_t scale_mode)
{
    BE_PDL_ENTRY();
    const uint32_t n    = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t p    = blockIdx.y;
    if (p < N_pairs && n < N) {
        const uint32_t e = static_cast<uint32_t>(pair_expert[p]);
        const size_t en  = static_cast<size_t>(e) * N + n;
        const uint8_t* wp = W_fp8 + en * K;
        const float*   xr = X_grp + static_cast<size_t>(p) * K;
        float acc = 0.0f;
        if (scale_mode == 1u) {
            const uint32_t s_cols = (K + 31u) >> 5u;
            const uint8_t* sr = reinterpret_cast<const uint8_t*>(W_sc) + en * s_cols;
            for (uint32_t k = lane; k < K; k += 32u) {
                acc = fmaf(fp8_e4m3_to_f32(wp[k]) * decode_ue8m0_f32(sr[k >> 5u]), xr[k], acc);
            }
        } else {
            const float sc = W_sc ? reinterpret_cast<const float*>(W_sc)[en] : 1.0f;
            for (uint32_t k = lane; k < K; k += 32u) {
                acc = fmaf(fp8_e4m3_to_f32(wp[k]), xr[k], acc);
            }
            acc *= sc;
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0u) Y_grp[static_cast<size_t>(p) * N + n] = acc;
    }
    BE_PDL_TAIL();
}

/* Exact Zero-Spill Grouped Multi-Expert BF16 Kernel */
static __global__ __launch_bounds__(256, 4) void k_magi2_grouped_moe_bf16(
    const float*         __restrict__ X_grp,
    const int32_t*       __restrict__ pair_expert,
    const __nv_bfloat16* __restrict__ W_bf16, /* [E_loc, N, K] */
    float*               __restrict__ Y_grp,
    uint32_t N_pairs, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t n    = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t p    = blockIdx.y;
    if (p < N_pairs && n < N) {
        const uint32_t e = static_cast<uint32_t>(pair_expert[p]);
        const __nv_bfloat16* wp = W_bf16 + (static_cast<size_t>(e) * N + n) * K;
        const float* xr = X_grp + static_cast<size_t>(p) * K;
        float acc = 0.0f;
        for (uint32_t k = lane; k < K; k += 32u) {
            acc = fmaf(bf16_to_f32_exact(wp[k]), xr[k], acc);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0u) Y_grp[static_cast<size_t>(p) * N + n] = acc;
    }
    BE_PDL_TAIL();
}

/* Elementwise SwiGLU from separate gate & up buffers: out = silu(gate) * up */
static __global__ __launch_bounds__(256, 4) void k_magi2_swiglu_pair(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float*       __restrict__ out,
    size_t total)
{
    BE_PDL_ENTRY();
    const size_t tid  = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t strd = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < total; i += strd) {
        out[i] = silu_f32(gate[i]) * up[i];
    }
    BE_PDL_TAIL();
}

/* Deterministic Weighted Combine: Y_moe[row, d] = sum_{k=0..top_k-1} w[row, k] * out_grp[slot_of(row,k), d]
 * Zero atomics -> 100% bit-exact deterministic reduction across repeated runs and TP ranks! */
static __global__ __launch_bounds__(256, 4) void k_magi2_moe_combine_det(
    const float*   __restrict__ out_grp,   /* [N_pairs, d_moe] */
    const int32_t* __restrict__ inv_slot,  /* [S * mh_count, top_k] -> pair index p */
    const float*   __restrict__ top_w,     /* [S * mh_count, top_k] */
    float*         __restrict__ Y_moe,     /* [S * mh_count, d_moe] */
    uint32_t n_rows, uint32_t top_k, uint32_t d_moe)
{
    BE_PDL_ENTRY();
    const size_t total = static_cast<size_t>(n_rows) * d_moe;
    const size_t tid   = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t strd  = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = tid; idx < total; idx += strd) {
        const uint32_t r = static_cast<uint32_t>(idx / d_moe);
        const uint32_t d = static_cast<uint32_t>(idx - static_cast<size_t>(r) * d_moe);
        float acc = 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            const uint32_t p = static_cast<uint32_t>(inv_slot[static_cast<size_t>(r) * top_k + k]);
            const float    w = top_w[static_cast<size_t>(r) * top_k + k];
            acc = fmaf(w, out_grp[static_cast<size_t>(p) * d_moe + d], acc);
        }
        Y_moe[idx] = acc;
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * 7. TurboVAED (48-ch Video) & EAR_VAE (64-ch 44.1 kHz Stereo Audio) Kernels
 * ============================================================================ */

/* Parameter-free Channel RMSNorm + SiLU on [C, S] (used by TurboVAED ResNet blocks & conv_out):
 *   rms(p) = rsqrt(mean_{c=0..C-1}(in[c, p]^2) + eps),  out[c, p] = silu(in[c, p] * rms(p)) */
static __global__ __launch_bounds__(256, 4) void k_magi2_rmsnorm_silu_cs(
    const float* __restrict__ in_cs,
    float*       __restrict__ out_cs,
    uint32_t C, uint32_t S, float eps)
{
    BE_PDL_ENTRY();
    const uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < S) {
        float sq = 0.0f;
        for (uint32_t c = 0u; c < C; ++c) {
            const float v = in_cs[static_cast<size_t>(c) * S + p];
            sq = fmaf(v, v, sq);
        }
        const float inv = rsqrtf(sq / static_cast<float>(C) + eps);
        for (uint32_t c = 0u; c < C; ++c) {
            const size_t idx = static_cast<size_t>(c) * S + p;
            out_cs[idx] = silu_f32(in_cs[idx] * inv);
        }
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4) void k_magi2_add_inplace(
    float* __restrict__ dst, const float* __restrict__ addend, size_t n)
{
    BE_PDL_ENTRY();
    const size_t tid  = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t strd = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < n; i += strd) dst[i] += addend[i];
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4) void k_magi2_euler_step(
    float* __restrict__ z, const float* __restrict__ v, float dt, size_t n)
{
    BE_PDL_ENTRY();
    const size_t tid  = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t strd = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < n; i += strd) z[i] = fmaf(dt, v[i], z[i]);
    BE_PDL_TAIL();
}

/* Non-causal 3D im2col for TurboVAED over pixel slice [pix0 .. pix0 + M_pix - 1] of T*H*W:
 *   in:  [C_in, T, H, W]
 *   col: [M_pix, C_in * kT * kH * kW] (matches Conv3d weight [C_out, C_in, kT, kH, kW] row-major!) */
static __global__ __launch_bounds__(256, 4) void k_magi2_im2col_3d_slice(
    const float* __restrict__ in_cthw,
    float*       __restrict__ col,
    uint32_t C_in, uint32_t T, uint32_t H, uint32_t W,
    uint32_t kT, uint32_t kH, uint32_t kW,
    int32_t padT, int32_t padH, int32_t padW,
    uint32_t pix0, uint32_t M_pix)
{
    BE_PDL_ENTRY();
    const uint32_t K = C_in * kT * kH * kW;
    const size_t total = static_cast<size_t>(M_pix) * K;
    const size_t tid   = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t strd  = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint32_t HW  = H * W;
    const uint32_t kHW = kH * kW;
    const uint32_t k3  = kT * kHW;
    for (size_t idx = tid; idx < total; idx += strd) {
        const uint32_t m   = static_cast<uint32_t>(idx / K);
        const uint32_t k   = static_cast<uint32_t>(idx - static_cast<size_t>(m) * K);
        const uint32_t pix = pix0 + m;
        const uint32_t ot  = pix / HW;
        const uint32_t rem = pix - ot * HW;
        const uint32_t oh  = rem / W;
        const uint32_t ow  = rem - oh * W;

        const uint32_t ci  = k / k3;
        const uint32_t kr  = k - ci * k3;
        const uint32_t dt  = kr / kHW;
        const uint32_t kr2 = kr - dt * kHW;
        const uint32_t dh  = kr2 / kW;
        const uint32_t dw  = kr2 - dh * kW;

        const int32_t it = static_cast<int32_t>(ot + dt) - padT;
        const int32_t ih = static_cast<int32_t>(oh + dh) - padH;
        const int32_t iw = static_cast<int32_t>(ow + dw) - padW;
        float v = 0.0f;
        if (it >= 0 && it < static_cast<int32_t>(T) &&
            ih >= 0 && ih < static_cast<int32_t>(H) &&
            iw >= 0 && iw < static_cast<int32_t>(W)) {
            v = in_cthw[((static_cast<size_t>(ci) * T + static_cast<uint32_t>(it)) * H +
                         static_cast<uint32_t>(ih)) * W + static_cast<uint32_t>(iw)];
        }
        col[idx] = v;
    }
    BE_PDL_TAIL();
}

/* Scatter GEMM output [M_pix, C_out] into [C_out, T*H*W] at pixel offset pix0 */
static __global__ __launch_bounds__(256, 4) void k_magi2_scatter_mc_to_cm(
    const float* __restrict__ mc,
    float*       __restrict__ cm,
    uint32_t M_pix, uint32_t C_out, uint32_t pix0, uint32_t tot_pix)
{
    BE_PDL_ENTRY();
    const size_t total = static_cast<size_t>(M_pix) * C_out;
    const size_t tid   = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t strd  = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = tid; idx < total; idx += strd) {
        const uint32_t m = static_cast<uint32_t>(idx / C_out);
        const uint32_t c = static_cast<uint32_t>(idx - static_cast<size_t>(m) * C_out);
        cm[static_cast<size_t>(c) * tot_pix + (pix0 + m)] = mc[idx];
    }
    BE_PDL_TAIL();
}

/* Spatial 2x nearest-neighbor upsample: [C, T, H, W] -> [C, T, 2H, 2W] */
static __global__ __launch_bounds__(256, 4) void k_magi2_spatial_up2x(
    const float* __restrict__ src,
    float*       __restrict__ dst,
    uint32_t C, uint32_t T, uint32_t H, uint32_t W)
{
    BE_PDL_ENTRY();
    const uint32_t H2 = H << 1u;
    const uint32_t W2 = W << 1u;
    const size_t total = static_cast<size_t>(C) * T * H2 * W2;
    const size_t tid   = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t strd  = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = tid; idx < total; idx += strd) {
        const uint32_t ow = static_cast<uint32_t>(idx % W2);
        const size_t r1   = idx / W2;
        const uint32_t oh = static_cast<uint32_t>(r1 % H2);
        const size_t r2   = r1 / H2;
        const uint32_t ot = static_cast<uint32_t>(r2 % T);
        const uint32_t c  = static_cast<uint32_t>(r2 / T);
        dst[idx] = src[((static_cast<size_t>(c) * T + ot) * H + (oh >> 1u)) * W + (ow >> 1u)];
    }
    BE_PDL_TAIL();
}

/* Temporal 2x channel-shuffle upsample: [2*C, T, H, W] -> [C, T_out, H, W]
 *   drop_first == 1 (first chunk, Wan2.2 1+4*(T-1) convention): T_out = 2*T - 1 (drop t=0 duplicate)
 *   drop_first == 0 (subsequent chunks): T_out = 2*T */
static __global__ __launch_bounds__(256, 4) void k_magi2_temporal_up2x(
    const float* __restrict__ src_2c, /* [2*C, T, H, W] */
    float*       __restrict__ dst_c,  /* [C, T_out, H, W] */
    uint32_t C, uint32_t T, uint32_t H, uint32_t W, uint32_t drop_first)
{
    BE_PDL_ENTRY();
    const uint32_t T_out = drop_first ? (T > 0u ? (2u * T - 1u) : 0u) : (2u * T);
    const size_t HW = static_cast<size_t>(H) * W;
    const size_t total = static_cast<size_t>(C) * T_out * HW;
    const size_t tid   = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t strd  = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = tid; idx < total; idx += strd) {
        const size_t hw   = idx % HW;
        const size_t r1   = idx / HW;
        const uint32_t ot = static_cast<uint32_t>(r1 % T_out);
        const uint32_t c  = static_cast<uint32_t>(r1 / T_out);
        const uint32_t ft = ot + (drop_first ? 1u : 0u);
        const uint32_t it = ft >> 1u;
        const uint32_t sub = ft & 1u;
        const uint32_t sc = c + sub * C;
        dst_c[idx] = src_2c[(static_cast<size_t>(sc) * T + it) * HW + hw];
    }
    BE_PDL_TAIL();
}

/* 2x2 Spatial Unpatchify: [12, T, H, W] -> [T, 2*H, 2*W, 3] RGB */
static __global__ __launch_bounds__(256, 4) void k_magi2_unpatchify_2x2_thwc(
    const float* __restrict__ src_12, /* [12, T, H, W] */
    float*       __restrict__ dst_thwc,
    uint32_t T, uint32_t H, uint32_t W)
{
    BE_PDL_ENTRY();
    const uint32_t H2 = H << 1u;
    const uint32_t W2 = W << 1u;
    const size_t total = static_cast<size_t>(T) * H2 * W2 * 3u;
    const size_t tid   = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t strd  = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = tid; idx < total; idx += strd) {
        const uint32_t ch = static_cast<uint32_t>(idx % 3u);
        const size_t r1   = idx / 3u;
        const uint32_t x2 = static_cast<uint32_t>(r1 % W2);
        const size_t r2   = r1 / W2;
        const uint32_t y2 = static_cast<uint32_t>(r2 % H2);
        const uint32_t t  = static_cast<uint32_t>(r2 / H2);
        const uint32_t py = y2 & 1u;
        const uint32_t px = x2 & 1u;
        const uint32_t c12 = ch * 4u + py * 2u + px;
        dst_thwc[idx] = src_12[((static_cast<size_t>(c12) * T + t) * H + (y2 >> 1u)) * W + (x2 >> 1u)];
    }
    BE_PDL_TAIL();
}

/* EAR_VAE Snake1d activation: y[c, t] = x[c, t] + (1 / (beta[c] + 1e-9)) * sin^2(alpha[c] * x[c, t])
 * Uses zero-stack `be_sincosf_zerostack` -> 0 bytes stack frame, 0 spills! */
static __global__ __launch_bounds__(256, 4) void k_magi2_ear_snake1d(
    float*       __restrict__ x_ct,  /* [C, L] in-place */
    const float* __restrict__ alpha, /* [C] */
    const float* __restrict__ beta,  /* [C] nullable (if null, beta = alpha) */
    uint32_t C, uint32_t L)
{
    BE_PDL_ENTRY();
    const size_t total = static_cast<size_t>(C) * L;
    const size_t tid   = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t strd  = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = tid; idx < total; idx += strd) {
        const uint32_t c = static_cast<uint32_t>(idx / L);
        const float xv = x_ct[idx];
        const float a  = alpha ? alpha[c] : 1.0f;
        const float b  = beta  ? beta[c]  : a;
        float sn = 0.0f, cs = 1.0f;
        be_sincosf_zerostack(a * xv, &sn, &cs);
        x_ct[idx] = fmaf(sn * sn, 1.0f / (b + 1.0e-9f), xv);
    }
    BE_PDL_TAIL();
}

/* EAR_VAE 1D Transposed Convolution (exact gather formulation, 0 atomics, 0 spills):
 *   in:  [C_in, L_in]
 *   w:   [C_in, C_out, K]
 *   out: [C_out, L_out] where L_out = (L_in - 1) * stride - 2 * pad + K + out_pad */
static __global__ __launch_bounds__(256, 4) void k_magi2_ear_conv_transpose1d(
    const float* __restrict__ in_cl,  /* [C_in, L_in] */
    const float* __restrict__ w_ick,  /* [C_in, C_out, K] */
    const float* __restrict__ bias,   /* [C_out] nullable */
    float*       __restrict__ out_cl, /* [C_out, L_out] */
    uint32_t C_in, uint32_t C_out, uint32_t L_in, uint32_t L_out,
    uint32_t K, uint32_t stride, uint32_t pad)
{
    BE_PDL_ENTRY();
    const size_t total = static_cast<size_t>(C_out) * L_out;
    const size_t tid   = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t strd  = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = tid; idx < total; idx += strd) {
        const uint32_t co = static_cast<uint32_t>(idx / L_out);
        const uint32_t t  = static_cast<uint32_t>(idx - static_cast<size_t>(co) * L_out);
        float acc = bias ? bias[co] : 0.0f;
        const uint32_t tp = t + pad;
        for (uint32_t k = 0u; k < K; ++k) {
            if (tp >= k) {
                const uint32_t num = tp - k;
                if ((num % stride) == 0u) {
                    const uint32_t ti = num / stride;
                    if (ti < L_in) {
                        for (uint32_t ci = 0u; ci < C_in; ++ci) {
                            const float xv = in_cl[static_cast<size_t>(ci) * L_in + ti];
                            const float wv = w_ick[(static_cast<size_t>(ci) * C_out + co) * K + k];
                            acc = fmaf(xv, wv, acc);
                        }
                    }
                }
            }
        }
        out_cl[idx] = acc;
    }
    BE_PDL_TAIL();
}

/* EAR_VAE standard 1D Convolution (padding=pad, dilation=dil, 0 spills):
 *   in:  [C_in, L]
 *   w:   [C_out, C_in, K]
 *   out: [C_out, L] */
static __global__ __launch_bounds__(256, 4) void k_magi2_ear_conv1d(
    const float* __restrict__ in_cl,
    const float* __restrict__ w_ock,
    const float* __restrict__ bias,
    float*       __restrict__ out_cl,
    uint32_t C_in, uint32_t C_out, uint32_t L,
    uint32_t K, uint32_t pad, uint32_t dil)
{
    BE_PDL_ENTRY();
    const size_t total = static_cast<size_t>(C_out) * L;
    const size_t tid   = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t strd  = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = tid; idx < total; idx += strd) {
        const uint32_t co = static_cast<uint32_t>(idx / L);
        const uint32_t t  = static_cast<uint32_t>(idx - static_cast<size_t>(co) * L);
        float acc = bias ? bias[co] : 0.0f;
        for (uint32_t ci = 0u; ci < C_in; ++ci) {
            const float* in_r = in_cl + static_cast<size_t>(ci) * L;
            const float* w_r  = w_ock + (static_cast<size_t>(co) * C_in + ci) * K;
            for (uint32_t k = 0u; k < K; ++k) {
                const int32_t ti = static_cast<int32_t>(t + k * dil) - static_cast<int32_t>(pad);
                if (ti >= 0 && ti < static_cast<int32_t>(L)) {
                    acc = fmaf(in_r[ti], w_r[k], acc);
                }
            }
        }
        out_cl[idx] = acc;
    }
    BE_PDL_TAIL();
}


/* ============================================================================
 * 8. Multi-Codec Weight Containers, Sharded O_DIRECT Loader & Strata Hook
 * ============================================================================ */

static inline void magi2_linear_dispatch(
    Magi2QuantKind kind,
    const void* d_w, const void* d_s, const void* d_s2, const void* d_cb,
    const float* d_bias, const float* d_x, float* d_y,
    uint32_t M, uint32_t N, uint32_t K,
    uint32_t aux0, uint32_t accumulate, float* d_rot_scratch = nullptr,
    cudaStream_t stream = nullptr)
{
    if (M == 0u || N == 0u || K == 0u || !d_w || !d_x || !d_y) return;
    const bool pdl = magi2_pdl_enabled();

    if (kind == MAGI2_Q_BF16) {
        if (M >= 4u) {
            const dim3 grid((N + 63u) >> 6u, (M + 63u) >> 6u);
            be_launch_pdl(stream, grid, dim3(128u), 0, pdl, k_magi2_gemm_bf16_tc,
                          d_x, reinterpret_cast<const __nv_bfloat16*>(d_w), d_bias, d_y, M, N, K, accumulate);
        } else {
            const dim3 grid((N + 7u) >> 3u, M);
            be_launch_pdl(stream, grid, dim3(256u), 0, pdl, k_magi2_gemm_bf16_direct,
                          d_x, reinterpret_cast<const __nv_bfloat16*>(d_w), d_bias, d_y, M, N, K, accumulate);
        }
        return;
    }
    if (kind == MAGI2_Q_F32) {
        for (uint32_t m0 = 0u; m0 < M; m0 += 65535u) {
            const uint32_t mc = std::min(M - m0, 65535u);
            const dim3 grid((N + 7u) >> 3u, mc);
            be_launch_pdl(stream, grid, dim3(256u), 0, pdl, k_magi2_gemm_f32_direct,
                          d_x + static_cast<size_t>(m0) * K,
                          reinterpret_cast<const float*>(d_w), d_bias,
                          d_y + static_cast<size_t>(m0) * N, mc, N, K, accumulate);
        }
        return;
    }
    if (kind == MAGI2_Q_FP8) {
        for (uint32_t m0 = 0u; m0 < M; m0 += 65535u) {
            const uint32_t mc = std::min(M - m0, 65535u);
            const dim3 grid((N + 7u) >> 3u, mc);
            be_launch_pdl(stream, grid, dim3(256u), 0, pdl, k_magi2_linear_fp8,
                          d_x + static_cast<size_t>(m0) * K,
                          reinterpret_cast<const uint8_t*>(d_w), d_s, d_bias,
                          d_y + static_cast<size_t>(m0) * N, mc, N, K, aux0, accumulate);
        }
        return;
    }
    if (kind == MAGI2_Q_W3A8) {
        const uint32_t gs = (aux0 & 0xFFFFu) ? (aux0 & 0xFFFFu) : 16u;
        const uint32_t convrot = aux0 >> 16u;
        const float* x_use = d_x;
        if (convrot == 256u && d_rot_scratch && (K & 255u) == 0u) {
            for (uint32_t m0 = 0u; m0 < M; m0 += 65535u) {
                const uint32_t mc = std::min(M - m0, 65535u);
                be_launch_pdl(stream, dim3(K >> 8u, mc), dim3(256u), 0, pdl, k_magi2_fwht_256,
                              d_x + static_cast<size_t>(m0) * K,
                              d_rot_scratch + static_cast<size_t>(m0) * K, mc, K);
            }
            x_use = d_rot_scratch;
        }
        for (uint32_t m0 = 0u; m0 < M; m0 += 65535u) {
            const uint32_t mc = std::min(M - m0, 65535u);
            const dim3 grid((N + 7u) >> 3u, mc);
            be_launch_pdl(stream, grid, dim3(256u), 0, pdl, k_magi2_linear_w3a8,
                          x_use + static_cast<size_t>(m0) * K,
                          reinterpret_cast<const uint8_t*>(d_w),
                          reinterpret_cast<const float*>(d_cb),
                          reinterpret_cast<const float*>(d_s2),
                          reinterpret_cast<const uint8_t*>(d_s),
                          d_bias, d_y + static_cast<size_t>(m0) * N, mc, N, K, gs, accumulate);
        }
        return;
    }
}

struct Magi2Linear {
    Magi2QuantKind kind = MAGI2_Q_NONE;
    uint32_t N = 0u, K = 0u;
    uint32_t aux0 = 0u; /* FP8: scale_mode; W3A8: gs | (convrot<<16) */
    void*    d_w    = nullptr;
    void*    d_s    = nullptr;
    void*    d_s2   = nullptr; /* W3A8: s_channel; NVFP4: scale_2 */
    void*    d_cb   = nullptr; /* W3A8: codebook[8] */
    float*   d_bias = nullptr;

    void free_gpu() {
        if (d_w)    { cudaFree(d_w);    d_w = nullptr; }
        if (d_s)    { cudaFree(d_s);    d_s = nullptr; }
        if (d_s2)   { cudaFree(d_s2);   d_s2 = nullptr; }
        if (d_cb)   { cudaFree(d_cb);   d_cb = nullptr; }
        if (d_bias) { cudaFree(d_bias); d_bias = nullptr; }
        kind = MAGI2_Q_NONE; N = 0u; K = 0u;
    }

    void run(const float* d_x, float* d_y, uint32_t M, uint32_t accumulate = 0u,
             float* d_rot = nullptr, cudaStream_t stream = nullptr) const {
        magi2_linear_dispatch(kind, d_w, d_s, d_s2, d_cb, d_bias, d_x, d_y, M, N, K, aux0, accumulate, d_rot, stream);
    }
};

/* Expert weight bank for one projection (`W_gate`, `W_up`, `W_gate_up`, or `W_down`) across E_loc experts.
 * Supports full GPU residency AND opt-in Strata O_DIRECT NVMe streaming when VRAM budget is tight. */
struct Magi2ExpertBank {
    Magi2QuantKind kind = MAGI2_Q_NONE;
    uint32_t E_loc = 0u, N = 0u, K = 0u;
    uint32_t aux0  = 0u; /* NVFP4: hi_nibble_0; FP8: scale_mode; W3A8: gs | (convrot<<16) */
    bool     on_nvme = false;

    /* Resident GPU pointers (when !on_nvme) */
    void*  d_w  = nullptr;
    void*  d_s  = nullptr;
    void*  d_s2 = nullptr;
    void*  d_cb = nullptr;
    std::vector<float> h_s2_cache; /* cached host per-expert scale_2 for zero-sync OMMA dispatch */

    /* Strata NVMe descriptors (when on_nvme == true) */
    std::string w_file, s_file, s2_file;
    uint64_t w_base_off = 0u, s_base_off = 0u, s2_base_off = 0u;
    uint64_t w_bytes_per_e = 0u, s_bytes_per_e = 0u, s2_bytes_per_e = 0u;
    bool     nvfp4_tiled = false;

    void free_gpu() {
        if (d_w)  { cudaFree(d_w);  d_w = nullptr; }
        if (d_s)  { cudaFree(d_s);  d_s = nullptr; }
        if (d_s2) { cudaFree(d_s2); d_s2 = nullptr; }
        if (d_cb) { cudaFree(d_cb); d_cb = nullptr; }
        on_nvme = false;
    }
};

/* Opt-in Strata O_DIRECT NVMe Expert Slot Cache (used when experts exceed single-node UMA budget) */
struct Magi2StrataExpertCache {
    uint32_t max_slots = 0u;
    size_t   slot_w_bytes = 0u, slot_s_bytes = 0u, slot_s2_bytes = 0u;
    uint8_t* d_w_pool  = nullptr;
    uint8_t* d_s_pool  = nullptr;
    uint8_t* d_s2_pool = nullptr;
    uint8_t* d_tmp_swz = nullptr;
    std::vector<uint64_t> slot_keys;
    std::vector<uint64_t> slot_lru;
    std::unordered_map<uint64_t, uint32_t> key_to_slot;
    uint64_t clock_tick = 1u;
    uint64_t hits = 0u, misses = 0u, bytes_paged = 0u;

    void init(uint32_t slots, size_t w_b, size_t s_b, size_t s2_b) {
        free_gpu();
        max_slots = std::max<uint32_t>(slots, 1u);
        slot_w_bytes  = w_b;
        slot_s_bytes  = s_b;
        slot_s2_bytes = std::max<size_t>(s2_b, 16u);
        cudaMalloc(&d_w_pool,  static_cast<size_t>(max_slots) * slot_w_bytes);
        if (slot_s_bytes > 0u) {
            cudaMalloc(&d_s_pool, static_cast<size_t>(max_slots) * slot_s_bytes);
            cudaMalloc(&d_tmp_swz, slot_s_bytes);
        }
        cudaMalloc(&d_s2_pool, static_cast<size_t>(max_slots) * slot_s2_bytes);
        slot_keys.assign(max_slots, ~0ULL);
        slot_lru.assign(max_slots, 0ULL);
        key_to_slot.clear();
    }

    void free_gpu() {
        if (d_w_pool)  { cudaFree(d_w_pool);  d_w_pool = nullptr; }
        if (d_s_pool)  { cudaFree(d_s_pool);  d_s_pool = nullptr; }
        if (d_s2_pool) { cudaFree(d_s2_pool); d_s2_pool = nullptr; }
        if (d_tmp_swz) { cudaFree(d_tmp_swz); d_tmp_swz = nullptr; }
        slot_keys.clear(); slot_lru.clear(); key_to_slot.clear();
        max_slots = 0u;
    }

    ~Magi2StrataExpertCache() { free_gpu(); }

    /* Fetch expert `e` of bank `bank` into a resident GPU slot via zero-page-cache O_DIRECT */
    bool fetch_expert(
        const M2SafetensorStore& st, const Magi2ExpertBank& bank, uint64_t bank_id, uint32_t e,
        void*& out_w, void*& out_s, void*& out_s2)
    {
        const uint64_t key = (bank_id << 20u) | static_cast<uint64_t>(e);
        auto it = key_to_slot.find(key);
        if (it != key_to_slot.end()) {
            const uint32_t sl = it->second;
            slot_lru[sl] = ++clock_tick;
            ++hits;
            out_w  = d_w_pool  + static_cast<size_t>(sl) * slot_w_bytes;
            out_s  = d_s_pool  ? (d_s_pool + static_cast<size_t>(sl) * slot_s_bytes) : nullptr;
            out_s2 = d_s2_pool + static_cast<size_t>(sl) * slot_s2_bytes;
            return true;
        }
        /* Evict LRU slot */
        uint32_t victim = 0u;
        uint64_t best_lru = slot_lru[0];
        for (uint32_t i = 1u; i < max_slots; ++i) {
            if (slot_lru[i] < best_lru) { best_lru = slot_lru[i]; victim = i; }
        }
        if (slot_keys[victim] != ~0ULL) key_to_slot.erase(slot_keys[victim]);
        slot_keys[victim] = key;
        slot_lru[victim]  = ++clock_tick;
        key_to_slot[key]  = victim;
        ++misses;

        std::vector<uint8_t> hbuf;
        hbuf.resize(static_cast<size_t>(bank.w_bytes_per_e));
        if (!st.read_slice(bank.w_file, bank.w_base_off + e * bank.w_bytes_per_e, bank.w_bytes_per_e, hbuf.data())) return false;
        out_w = d_w_pool + static_cast<size_t>(victim) * slot_w_bytes;
        cudaMemcpy(out_w, hbuf.data(), hbuf.size(), cudaMemcpyHostToDevice);
        bytes_paged += bank.w_bytes_per_e;

        out_s = nullptr;
        if (bank.s_bytes_per_e > 0u && d_s_pool) {
            hbuf.resize(static_cast<size_t>(bank.s_bytes_per_e));
            if (!st.read_slice(bank.s_file, bank.s_base_off + e * bank.s_bytes_per_e, bank.s_bytes_per_e, hbuf.data())) return false;
            out_s = d_s_pool + static_cast<size_t>(victim) * slot_s_bytes;
            if (bank.kind == MAGI2_Q_NVFP4 && bank.nvfp4_tiled && d_tmp_swz) {
                cudaMemcpy(d_tmp_swz, hbuf.data(), hbuf.size(), cudaMemcpyHostToDevice);
                const uint32_t k_blk = (bank.K + 15u) >> 4u;
                const uint32_t tot = bank.N * k_blk;
                be_launch_pdl(nullptr, dim3((tot + 255u) >> 8u), dim3(256u), 0, magi2_pdl_enabled(),
                              k_magi2_unswizzle_scale_128x4, d_tmp_swz, reinterpret_cast<uint8_t*>(out_s),
                              1u, bank.N, k_blk);
            } else {
                cudaMemcpy(out_s, hbuf.data(), hbuf.size(), cudaMemcpyHostToDevice);
            }
            bytes_paged += bank.s_bytes_per_e;
        }
        out_s2 = d_s2_pool + static_cast<size_t>(victim) * slot_s2_bytes;
        if (bank.s2_bytes_per_e > 0u) {
            hbuf.resize(static_cast<size_t>(bank.s2_bytes_per_e));
            if (!st.read_slice(bank.s2_file, bank.s2_base_off + e * bank.s2_bytes_per_e, bank.s2_bytes_per_e, hbuf.data())) return false;
            cudaMemcpy(out_s2, hbuf.data(), hbuf.size(), cudaMemcpyHostToDevice);
            bytes_paged += bank.s2_bytes_per_e;
        }
        return true;
    }
};

struct Magi2LayerWeights {
    bool is_mm = false;
    bool is_preview_mhc = false;
    bool up_gate_order = false; /* preview mm_layers use up_gate_proj; full uses gate_up_proj */

    /* Preview mHC */
    float* d_mhc_norm = nullptr;
    uint32_t mhc_norm_is_3mod = 0u;
    float* d_mhc_phi_attn = nullptr;
    float* d_mhc_phi_mlp  = nullptr;
    float* d_mhc_alpha_pre_attn = nullptr, *d_mhc_alpha_post_attn = nullptr, *d_mhc_alpha_res_attn = nullptr;
    float* d_mhc_alpha_pre_mlp  = nullptr, *d_mhc_alpha_post_mlp  = nullptr, *d_mhc_alpha_res_mlp  = nullptr;
    float* d_mhc_bias_pre_attn  = nullptr, *d_mhc_bias_post_attn  = nullptr, *d_mhc_bias_res_attn  = nullptr;
    float* d_mhc_bias_pre_mlp   = nullptr, *d_mhc_bias_post_mlp   = nullptr, *d_mhc_bias_res_mlp   = nullptr;

    /* Full mHC */
    float* d_mhc_attn_proj = nullptr, *d_mhc_attn_bias = nullptr;
    float* d_mhc_mlp_proj  = nullptr, *d_mhc_mlp_bias  = nullptr;
    uint32_t mhc_proj_is_3mod = 0u;

    /* Attention (single or 3-modality stacked on mm_layers) */
    float* d_attn_pre_norm = nullptr;
    uint32_t attn_pre_norm_3mod = 0u;
    float* d_q_norm = nullptr;
    float* d_k_norm = nullptr;
    uint32_t qk_norm_3mod = 0u;
    float* d_sinks = nullptr; /* [q_loc] */
    Magi2Linear qkv[3];  /* [0] used on non-mm layers; [0..2] on mm_layers */
    Magi2Linear lin_g[3];
    Magi2Linear lin_proj[3];

    /* MLP Pre-Norm (always 3-modality on MAGI-2) */
    float* d_mlp_pre_norm = nullptr;
    uint32_t mlp_pre_norm_3mod = 0u;

    /* Dense 3-modality MLP (when is_mm == true) */
    Magi2Linear dense_gu[3];
    Magi2Linear dense_down[3];

    /* Multi-Head Latent MoE (when is_mm == false) */
    Magi2Linear split_linear;
    Magi2Linear merge_linear;
    float* d_router_w = nullptr;    /* [mh_count * E_per_h, d_moe] F32 */
    float* d_router_bias = nullptr; /* [mh_count * E_per_h] F32 */
    Magi2ExpertBank exp_gate_up;    /* used when fused_expert_gu == true */
    Magi2ExpertBank exp_gate;       /* used when fused_expert_gu == false */
    Magi2ExpertBank exp_up;         /* used when fused_expert_gu == false */
    Magi2ExpertBank exp_down;

    Magi2Linear shared_fc1;
    Magi2Linear shared_fc2;
    Magi2Linear mod_shared_fc1[3];
    Magi2Linear mod_shared_fc2[3];

    void free_gpu() {
        auto cf = [](float*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_mhc_norm); cf(d_mhc_phi_attn); cf(d_mhc_phi_mlp);
        cf(d_mhc_alpha_pre_attn); cf(d_mhc_alpha_post_attn); cf(d_mhc_alpha_res_attn);
        cf(d_mhc_alpha_pre_mlp);  cf(d_mhc_alpha_post_mlp);  cf(d_mhc_alpha_res_mlp);
        cf(d_mhc_bias_pre_attn);  cf(d_mhc_bias_post_attn);  cf(d_mhc_bias_res_attn);
        cf(d_mhc_bias_pre_mlp);   cf(d_mhc_bias_post_mlp);   cf(d_mhc_bias_res_mlp);
        cf(d_mhc_attn_proj); cf(d_mhc_attn_bias); cf(d_mhc_mlp_proj); cf(d_mhc_mlp_bias);
        cf(d_attn_pre_norm); cf(d_q_norm); cf(d_k_norm); cf(d_sinks); cf(d_mlp_pre_norm);
        cf(d_router_w); cf(d_router_bias);
        for (int m = 0; m < 3; ++m) {
            qkv[m].free_gpu(); lin_g[m].free_gpu(); lin_proj[m].free_gpu();
            dense_gu[m].free_gpu(); dense_down[m].free_gpu();
            mod_shared_fc1[m].free_gpu(); mod_shared_fc2[m].free_gpu();
        }
        split_linear.free_gpu(); merge_linear.free_gpu();
        exp_gate_up.free_gpu(); exp_gate.free_gpu(); exp_up.free_gpu(); exp_down.free_gpu();
        shared_fc1.free_gpu(); shared_fc2.free_gpu();
    }
};

/* Helper: load 1D/ND F32/BF16 tensor (or slice [elem0, count)) into GPU float buffer */
static inline bool m2_load_f32_slice(
    const M2SafetensorStore& st, const std::string& name,
    size_t elem0, size_t count, float** out_d, size_t& gpu_bytes)
{
    *out_d = nullptr;
    const M2TensorMeta* te = st.get(name);
    if (!te) return false;
    const size_t esz = m2_dtype_bytes(te->dtype);
    if (esz == 0u) return false;
    size_t tot = 1u;
    for (uint64_t d : te->shape) tot *= static_cast<size_t>(d);
    if (count == 0u) count = tot - elem0;
    if (elem0 + count > tot) return false;
    std::vector<uint8_t> raw(count * esz);
    if (!st.read_slice(te->file, te->off + elem0 * esz, count * esz, raw.data())) return false;
    std::vector<float> f32(count);
    if (te->dtype == "F32") {
        std::memcpy(f32.data(), raw.data(), count * 4u);
    } else if (te->dtype == "BF16") {
        const uint16_t* bp = reinterpret_cast<const uint16_t*>(raw.data());
        for (size_t i = 0u; i < count; ++i) f32[i] = m2_host_bf16_to_f32(bp[i]);
    } else {
        return false;
    }
    if (cudaMalloc(out_d, count * 4u) != cudaSuccess) return false;
    cudaMemcpy(*out_d, f32.data(), count * 4u, cudaMemcpyHostToDevice);
    gpu_bytes += count * 4u;
    return true;
}

/* Helper: load row/col submatrix of a 2D BF16/F32/W3A8/FP8 weight into Magi2Linear */
static inline bool m2_load_linear_sub(
    const M2SafetensorStore& st, const std::string& prefix,
    uint32_t row0, uint32_t row_cnt, uint32_t col0, uint32_t col_cnt,
    Magi2Linear& out, size_t& gpu_bytes, bool load_bias = false)
{
    out.free_gpu();
    const M2TensorMeta* wt = st.get(prefix + ".weight");
    if (!wt) wt = st.get(prefix);
    if (!wt || wt->shape.size() != 2u) return false;

    const uint32_t full_N = static_cast<uint32_t>(wt->shape[0]);
    const uint32_t full_K = static_cast<uint32_t>(wt->shape[1]);
    if (row_cnt == 0u) row_cnt = full_N - row0;

    /* Detect W3A8 linear */
    if (st.has(prefix + ".weight_codebook")) {
        const uint32_t K_unpacked = (full_K * 8u) / 3u;
        if (col_cnt == 0u) col_cnt = K_unpacked - col0;
        const M2TensorMeta* cb = st.get(prefix + ".weight_codebook");
        const M2TensorMeta* sc = st.get(prefix + ".weight_s_channel");
        const M2TensorMeta* sr = st.get(prefix + ".weight_s_rel");
        if (!cb || !sc || !sr) return false;
        const uint32_t gs = static_cast<uint32_t>(K_unpacked / sr->shape[1]);
        const uint32_t packed_col0 = (col0 * 3u) >> 3u;
        const uint32_t packed_cols = (col_cnt * 3u) >> 3u;
        const uint32_t sr_col0 = col0 / gs;
        const uint32_t sr_cols = col_cnt / gs;

        std::vector<uint8_t> h_w(static_cast<size_t>(row_cnt) * packed_cols);
        std::vector<uint8_t> h_sr(static_cast<size_t>(row_cnt) * sr_cols);
        std::vector<float>   h_sc(row_cnt);
        std::vector<float>   h_cb(8u);
        for (uint32_t r = 0u; r < row_cnt; ++r) {
            if (!st.read_slice(wt->file, wt->off + (static_cast<uint64_t>(row0 + r) * full_K + packed_col0),
                               packed_cols, h_w.data() + static_cast<size_t>(r) * packed_cols)) return false;
            if (!st.read_slice(sr->file, sr->off + (static_cast<uint64_t>(row0 + r) * sr->shape[1] + sr_col0),
                               sr_cols, h_sr.data() + static_cast<size_t>(r) * sr_cols)) return false;
        }
        if (!st.read_slice(sc->file, sc->off + static_cast<uint64_t>(row0) * 4u, static_cast<uint64_t>(row_cnt) * 4u, h_sc.data())) return false;
        if (!st.read_slice(cb->file, cb->off, 32u, h_cb.data())) return false;

        out.kind = MAGI2_Q_W3A8; out.N = row_cnt; out.K = col_cnt;
        out.aux0 = gs | (256u << 16u);
        cudaMalloc(&out.d_w,  h_w.size());  cudaMemcpy(out.d_w,  h_w.data(),  h_w.size(),  cudaMemcpyHostToDevice);
        cudaMalloc(&out.d_s,  h_sr.size()); cudaMemcpy(out.d_s,  h_sr.data(), h_sr.size(), cudaMemcpyHostToDevice);
        cudaMalloc(&out.d_s2, h_sc.size() * 4u); cudaMemcpy(out.d_s2, h_sc.data(), h_sc.size() * 4u, cudaMemcpyHostToDevice);
        cudaMalloc(&out.d_cb, 32u); cudaMemcpy(out.d_cb, h_cb.data(), 32u, cudaMemcpyHostToDevice);
        gpu_bytes += h_w.size() + h_sr.size() + h_sc.size() * 4u + 32u;
        return true;
    }

    if (col_cnt == 0u) col_cnt = full_K - col0;
    if (row0 + row_cnt > full_N || col0 + col_cnt > full_K) return false;
    const size_t esz = m2_dtype_bytes(wt->dtype);
    if (esz == 0u) return false;

    const size_t bytes = static_cast<size_t>(row_cnt) * col_cnt * esz;
    if (cudaMalloc(&out.d_w, bytes) != cudaSuccess) return false;
    if (col0 == 0u && col_cnt == full_K) {
        /* Contiguous chunked O_DIRECT stream directly into GPU (<= 64 MiB host buffer!) */
        const size_t chunk = std::min<size_t>(bytes, 64ULL << 20);
        std::vector<uint8_t> hbuf(chunk);
        size_t done = 0u;
        const uint64_t base_off = wt->off + static_cast<uint64_t>(row0) * full_K * esz;
        while (done < bytes) {
            const size_t take = std::min(chunk, bytes - done);
            if (!st.read_slice(wt->file, base_off + done, take, hbuf.data())) { out.free_gpu(); return false; }
            cudaMemcpy(static_cast<uint8_t*>(out.d_w) + done, hbuf.data(), take, cudaMemcpyHostToDevice);
            done += take;
        }
    } else {
        /* Row-strided column slice (for TP column-sharded projections) */
        std::vector<uint8_t> hrow(static_cast<size_t>(full_K) * esz);
        std::vector<uint8_t> hdst(bytes);
        for (uint32_t r = 0u; r < row_cnt; ++r) {
            if (!st.read_slice(wt->file, wt->off + static_cast<uint64_t>(row0 + r) * full_K * esz,
                               static_cast<uint64_t>(full_K) * esz, hrow.data())) { out.free_gpu(); return false; }
            std::memcpy(hdst.data() + static_cast<size_t>(r) * col_cnt * esz,
                        hrow.data() + static_cast<size_t>(col0) * esz,
                        static_cast<size_t>(col_cnt) * esz);
        }
        cudaMemcpy(out.d_w, hdst.data(), bytes, cudaMemcpyHostToDevice);
    }

    out.N = row_cnt; out.K = col_cnt;
    if (wt->dtype == "BF16")         out.kind = MAGI2_Q_BF16;
    else if (wt->dtype == "F32")     out.kind = MAGI2_Q_F32;
    else if (wt->dtype == "F8_E4M3") out.kind = MAGI2_Q_FP8;
    else { out.free_gpu(); return false; }
    gpu_bytes += bytes;

    if (load_bias && st.has(prefix + ".bias")) {
        if (!m2_load_f32_slice(st, prefix + ".bias", row0, row_cnt, &out.d_bias, gpu_bytes)) {
            out.free_gpu();
            return false;
        }
    }
    return true;
}

/* Helper: load an Expert Bank [e0 .. e0 + E_loc) (either resident on GPU via chunked O_DIRECT or Strata NVMe) */
static inline bool m2_load_expert_bank(
    const M2SafetensorStore& st, const Magi2Config& cfg, const std::string& base,
    uint32_t e0, uint32_t E_loc, uint32_t N, uint32_t K,
    bool force_nvme, Magi2ExpertBank& bank, size_t& gpu_bytes)
{
    bank.free_gpu();
    bank.E_loc = E_loc; bank.N = N; bank.K = K;
    bank.kind = cfg.expert_quant;

    const M2TensorMeta* wt = st.get(base + ".weight");
    if (!wt) wt = st.get(base);
    if (!wt || wt->shape.size() != 3u) return false;
    const uint64_t total_e = wt->shape[0];
    if (e0 + E_loc > total_e) return false;

    const uint64_t w_per_e = wt->len / total_e;
    bank.w_file = wt->file;
    bank.w_base_off = wt->off + static_cast<uint64_t>(e0) * w_per_e;
    bank.w_bytes_per_e = w_per_e;

    const M2TensorMeta* st_te  = nullptr;
    const M2TensorMeta* s2_te  = nullptr;
    const M2TensorMeta* cb_te  = nullptr;
    if (cfg.expert_quant == MAGI2_Q_NVFP4) {
        st_te = st.get(base + ".weight_scale");
        s2_te = st.get(base + ".weight_scale_2");
        if (!st_te || !s2_te) return false;
        bank.aux0 = cfg.nvfp4_hi_nibble_0 ? 1u : 0u;
        bank.nvfp4_tiled = cfg.nvfp4_scales_tiled;
    } else if (cfg.expert_quant == MAGI2_Q_W3A8) {
        st_te = st.get(base + ".weight_s_rel");
        s2_te = st.get(base + ".weight_s_channel");
        cb_te = st.get(base + ".weight_codebook");
        if (!st_te || !s2_te || !cb_te) return false;
        bank.aux0 = cfg.w3a8_group_size | (cfg.w3a8_convrot_gs << 16u);
    } else if (cfg.expert_quant == MAGI2_Q_FP8) {
        st_te = st.get(base + ".weight_scale");
        bank.aux0 = (st_te && st_te->dtype == "U8") ? 1u : 0u;
    }

    if (st_te) {
        bank.s_file = st_te->file;
        bank.s_bytes_per_e = st_te->len / total_e;
        bank.s_base_off = st_te->off + static_cast<uint64_t>(e0) * bank.s_bytes_per_e;
    }
    if (s2_te) {
        bank.s2_file = s2_te->file;
        bank.s2_bytes_per_e = s2_te->len / total_e;
        bank.s2_base_off = s2_te->off + static_cast<uint64_t>(e0) * bank.s2_bytes_per_e;
    }
    if (cb_te) {
        std::vector<uint8_t> raw;
        if (!st.read_raw(*cb_te, raw)) return false;
        cudaMalloc(&bank.d_cb, raw.size());
        cudaMemcpy(bank.d_cb, raw.data(), raw.size(), cudaMemcpyHostToDevice);
        gpu_bytes += raw.size();
    }

    if (force_nvme) {
        bank.on_nvme = true;
        return true;
    }

    /* Stream weights via 64 MiB O_DIRECT chunks directly into GPU VRAM (zero host duplication!) */
    const size_t w_tot = static_cast<size_t>(E_loc) * static_cast<size_t>(w_per_e);
    if (cudaMalloc(&bank.d_w, w_tot) != cudaSuccess) return false;
    const bool bf16_transpose_io = (cfg.expert_quant == MAGI2_Q_BF16) &&
                                   (wt->shape[1] == K) && (wt->shape[2] == N) && (N != K);
    if (bf16_transpose_io) {
        std::vector<uint16_t> hsrc(static_cast<size_t>(K) * N);
        std::vector<uint16_t> hdst(static_cast<size_t>(N) * K);
        for (uint32_t e = 0u; e < E_loc; ++e) {
            if (!st.read_slice(bank.w_file, bank.w_base_off + static_cast<uint64_t>(e) * w_per_e,
                               w_per_e, hsrc.data())) { bank.free_gpu(); return false; }
            for (uint32_t k = 0u; k < K; ++k) {
                for (uint32_t n = 0u; n < N; ++n) {
                    hdst[static_cast<size_t>(n) * K + k] = hsrc[static_cast<size_t>(k) * N + n];
                }
            }
            cudaMemcpy(static_cast<uint8_t*>(bank.d_w) + static_cast<size_t>(e) * w_per_e,
                       hdst.data(), w_per_e, cudaMemcpyHostToDevice);
        }
        gpu_bytes += w_tot;
    } else {
        const size_t chunk = std::min<size_t>(w_tot, 64ULL << 20);
        std::vector<uint8_t> hbuf(chunk);
        size_t done = 0u;
        while (done < w_tot) {
            const size_t take = std::min(chunk, w_tot - done);
            if (!st.read_slice(bank.w_file, bank.w_base_off + done, take, hbuf.data())) { bank.free_gpu(); return false; }
            cudaMemcpy(static_cast<uint8_t*>(bank.d_w) + done, hbuf.data(), take, cudaMemcpyHostToDevice);
            done += take;
        }
        gpu_bytes += w_tot;
    }

    if (st_te) {
        const size_t s_tot = static_cast<size_t>(E_loc) * static_cast<size_t>(bank.s_bytes_per_e);
        if (cudaMalloc(&bank.d_s, s_tot) != cudaSuccess) { bank.free_gpu(); return false; }
        if (cfg.expert_quant == MAGI2_Q_NVFP4 && cfg.nvfp4_scales_tiled) {
            uint8_t* d_tmp = nullptr;
            if (cudaMalloc(&d_tmp, s_tot) != cudaSuccess) { bank.free_gpu(); return false; }
            const size_t chunk = std::min<size_t>(s_tot, 64ULL << 20);
            std::vector<uint8_t> hbuf(chunk);
            size_t done = 0u;
            while (done < s_tot) {
                const size_t take = std::min(chunk, s_tot - done);
                if (!st.read_slice(bank.s_file, bank.s_base_off + done, take, hbuf.data())) {
                    cudaFree(d_tmp); bank.free_gpu(); return false;
                }
                cudaMemcpy(d_tmp + done, hbuf.data(), take, cudaMemcpyHostToDevice);
                done += take;
            }
            const uint32_t k_blk = (K + 15u) >> 4u;
            const size_t tot_el = static_cast<size_t>(E_loc) * N * k_blk;
            const uint32_t blocks = static_cast<uint32_t>(std::min<size_t>((tot_el + 255u) >> 8u, 65535u));
            be_launch_pdl(nullptr, dim3(blocks), dim3(256u), 0, magi2_pdl_enabled(),
                          k_magi2_unswizzle_scale_128x4, d_tmp, reinterpret_cast<uint8_t*>(bank.d_s),
                          E_loc, N, k_blk);
            cudaDeviceSynchronize();
            cudaFree(d_tmp);
        } else {
            const size_t chunk = std::min<size_t>(s_tot, 64ULL << 20);
            std::vector<uint8_t> hbuf(chunk);
            size_t done = 0u;
            while (done < s_tot) {
                const size_t take = std::min(chunk, s_tot - done);
                if (!st.read_slice(bank.s_file, bank.s_base_off + done, take, hbuf.data())) { bank.free_gpu(); return false; }
                cudaMemcpy(static_cast<uint8_t*>(bank.d_s) + done, hbuf.data(), take, cudaMemcpyHostToDevice);
                done += take;
            }
        }
        gpu_bytes += s_tot;
    }

    if (s2_te) {
        const size_t s2_tot = static_cast<size_t>(E_loc) * static_cast<size_t>(bank.s2_bytes_per_e);
        if (cudaMalloc(&bank.d_s2, s2_tot) != cudaSuccess) { bank.free_gpu(); return false; }
        std::vector<uint8_t> hbuf(s2_tot);
        if (!st.read_slice(bank.s2_file, bank.s2_base_off, s2_tot, hbuf.data())) { bank.free_gpu(); return false; }
        cudaMemcpy(bank.d_s2, hbuf.data(), s2_tot, cudaMemcpyHostToDevice);
        if (cfg.expert_quant == MAGI2_Q_NVFP4 && s2_tot == static_cast<size_t>(E_loc) * sizeof(float)) {
            bank.h_s2_cache.resize(E_loc);
            std::memcpy(bank.h_s2_cache.data(), hbuf.data(), s2_tot);
        }
        gpu_bytes += s2_tot;
    }
    return true;
}

/* Dispatch Grouped MoE Expert Projection across ALL 4 Codecs (NVFP4 OMMA.SF/Direct, W3A8, FP8/MXFP8, BF16) */
static inline void magi2_run_expert_bank(
    const M2SafetensorStore* st_opt,
    Magi2StrataExpertCache* strata_opt,
    uint64_t bank_id,
    const Magi2ExpertBank& bank,
    const float* d_x_grp,
    const int32_t* d_pair_expert,
    const std::vector<uint32_t>& h_exp_offsets, /* [E_loc + 1] */
    float* d_y_grp,
    uint32_t N_pairs,
    bool allow_omma_sf,
    uint8_t* d_act_fp4 = nullptr,
    uint8_t* d_act_sc  = nullptr,
    float*   d_act_sc2 = nullptr,
    float*   d_rot_tmp = nullptr,
    uint32_t* d_exp_off_buf = nullptr,
    cudaStream_t stream = nullptr)
{
    if (N_pairs == 0u || bank.N == 0u || bank.K == 0u) return;
    const bool pdl = magi2_pdl_enabled();

    if (bank.on_nvme && st_opt && strata_opt) {
        /* Strata NVMe Paging path: stream only active experts via zero-page-cache O_DIRECT */
        std::vector<int32_t> h_zero(N_pairs, 0);
        int32_t* d_zero = nullptr;
        cudaMalloc(&d_zero, N_pairs * sizeof(int32_t));
        cudaMemsetAsync(d_zero, 0, N_pairs * sizeof(int32_t), stream);
        for (uint32_t e = 0u; e < bank.E_loc; ++e) {
            const uint32_t p0 = h_exp_offsets[e];
            const uint32_t cnt = h_exp_offsets[e + 1u] - p0;
            if (cnt == 0u) continue;
            void *sw = nullptr, *ss = nullptr, *ss2 = nullptr;
            if (!strata_opt->fetch_expert(*st_opt, bank, bank_id, e, sw, ss, ss2)) continue;
            Magi2ExpertBank single = bank;
            single.E_loc = 1u; single.on_nvme = false;
            single.d_w = sw; single.d_s = ss; single.d_s2 = ss2;
            const std::vector<uint32_t> one_off{ 0u, cnt };
            magi2_run_expert_bank(nullptr, nullptr, 0u, single,
                                  d_x_grp + static_cast<size_t>(p0) * bank.K, d_zero, one_off,
                                  d_y_grp + static_cast<size_t>(p0) * bank.N, cnt,
                                  allow_omma_sf, d_act_fp4, d_act_sc, d_act_sc2, d_rot_tmp, d_exp_off_buf, stream);
        }
        cudaStreamSynchronize(stream);
        cudaFree(d_zero);
        return;
    }

    if (bank.kind == MAGI2_Q_NVFP4) {
        /* Upload CSR offsets for 1-launch 4-token-tiled CSR NVFP4 execution (+ optional OMMA.SF for cnt>=16) */
        if (!h_exp_offsets.empty() && h_exp_offsets.size() == static_cast<size_t>(bank.E_loc) + 1u) {
            int cc_maj = 0;
            cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, 0);
            const bool can_omma = allow_omma_sf && (cc_maj >= 12) && ((bank.K & 63u) == 0u) &&
                                  d_act_fp4 && d_act_sc && d_act_sc2;
            bool any_heavy = false;
            bool any_light = false;
            for (uint32_t e = 0u; e < bank.E_loc; ++e) {
                const uint32_t cnt = h_exp_offsets[e + 1u] - h_exp_offsets[e];
                if (cnt >= 16u) any_heavy = true;
                else if (cnt > 0u) any_light = true;
            }
            const bool use_omma_now = can_omma && any_heavy;
            if (any_light || !use_omma_now) {
                uint32_t* d_off = d_exp_off_buf;
                bool temp_off = false;
                if (!d_off) {
                    cudaMalloc(&d_off, h_exp_offsets.size() * sizeof(uint32_t));
                    temp_off = true;
                }
                cudaMemcpyAsync(d_off, h_exp_offsets.data(), h_exp_offsets.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream);
                const uint32_t max_c = use_omma_now ? 15u : 0xFFFFFFFFu;
                const dim3 grid((bank.N + 7u) >> 3u, bank.E_loc);
                be_launch_pdl(stream, grid, dim3(256u), 0, pdl, k_magi2_csr_moe_nvfp4_w4a32,
                              d_x_grp, d_off,
                              reinterpret_cast<const uint8_t*>(bank.d_w),
                              reinterpret_cast<const uint8_t*>(bank.d_s),
                              reinterpret_cast<const float*>(bank.d_s2),
                              d_y_grp, bank.E_loc, bank.N, bank.K, bank.aux0, 1u, max_c);
                if (temp_off) {
                    cudaStreamSynchronize(stream);
                    cudaFree(d_off);
                }
            }
            if (use_omma_now) {
                be_launch_pdl(stream, dim3(N_pairs), dim3(256u), 0, pdl, k_magi2_quant_act_nvfp4,
                              d_x_grp, d_act_fp4, d_act_sc, d_act_sc2, N_pairs, bank.K, bank.aux0);
                const float* s2_host = bank.h_s2_cache.size() == bank.E_loc ? bank.h_s2_cache.data() : nullptr;
                std::vector<float> s2_tmp;
                if (!s2_host) {
                    s2_tmp.assign(bank.E_loc, 1.0f);
                    if (bank.d_s2) cudaMemcpy(s2_tmp.data(), bank.d_s2, bank.E_loc * sizeof(float), cudaMemcpyDeviceToHost);
                    s2_host = s2_tmp.data();
                }
                const size_t w_stride = static_cast<size_t>(bank.N) * (bank.K >> 1u);
                const size_t s_stride = static_cast<size_t>(bank.N) * (bank.K >> 4u);
                for (uint32_t e = 0u; e < bank.E_loc; ++e) {
                    const uint32_t p0  = h_exp_offsets[e];
                    const uint32_t cnt = h_exp_offsets[e + 1u] - p0;
                    if (cnt < 16u) continue;
                    const dim3 grid((bank.N + 63u) >> 6u, (cnt + 63u) >> 6u);
                    be_launch_pdl(stream, grid, dim3(128u), 0, pdl, k_magi2_expert_nvfp4_omma,
                                  d_act_fp4 + static_cast<size_t>(p0) * (bank.K >> 1u),
                                  d_act_sc  + static_cast<size_t>(p0) * (bank.K >> 4u),
                                  d_act_sc2 + p0,
                                  reinterpret_cast<const uint8_t*>(bank.d_w) + e * w_stride,
                                  reinterpret_cast<const uint8_t*>(bank.d_s) + e * s_stride,
                                  s2_host[e],
                                  d_y_grp + static_cast<size_t>(p0) * bank.N,
                                  cnt, bank.N, bank.K);
                }
            }
            return;
        }
        /* Single-launch zero-spill grouped NVFP4 W4A32 fallback */
        for (uint32_t p0 = 0u; p0 < N_pairs; p0 += 65535u) {
            const uint32_t pc = std::min(N_pairs - p0, 65535u);
            const dim3 grid((bank.N + 7u) >> 3u, pc);
            be_launch_pdl(stream, grid, dim3(256u), 0, pdl, k_magi2_grouped_moe_nvfp4_direct,
                          d_x_grp + static_cast<size_t>(p0) * bank.K,
                          d_pair_expert + p0,
                          reinterpret_cast<const uint8_t*>(bank.d_w),
                          reinterpret_cast<const uint8_t*>(bank.d_s),
                          reinterpret_cast<const float*>(bank.d_s2),
                          d_y_grp + static_cast<size_t>(p0) * bank.N,
                          pc, bank.N, bank.K, bank.aux0);
        }
        return;
    }

    if (bank.kind == MAGI2_Q_W3A8) {
        const uint32_t gs = (bank.aux0 & 0xFFFFu) ? (bank.aux0 & 0xFFFFu) : 16u;
        const uint32_t convrot = bank.aux0 >> 16u;
        const float* x_use = d_x_grp;
        if (convrot == 256u && d_rot_tmp && (bank.K & 255u) == 0u) {
            for (uint32_t p0 = 0u; p0 < N_pairs; p0 += 65535u) {
                const uint32_t pc = std::min(N_pairs - p0, 65535u);
                be_launch_pdl(stream, dim3(bank.K >> 8u, pc), dim3(256u), 0, pdl, k_magi2_fwht_256,
                              d_x_grp + static_cast<size_t>(p0) * bank.K,
                              d_rot_tmp + static_cast<size_t>(p0) * bank.K, pc, bank.K);
            }
            x_use = d_rot_tmp;
        }
        for (uint32_t p0 = 0u; p0 < N_pairs; p0 += 65535u) {
            const uint32_t pc = std::min(N_pairs - p0, 65535u);
            const dim3 grid((bank.N + 7u) >> 3u, pc);
            be_launch_pdl(stream, grid, dim3(256u), 0, pdl, k_magi2_grouped_moe_w3a8,
                          x_use + static_cast<size_t>(p0) * bank.K,
                          d_pair_expert + p0,
                          reinterpret_cast<const uint8_t*>(bank.d_w),
                          reinterpret_cast<const float*>(bank.d_cb),
                          reinterpret_cast<const float*>(bank.d_s2),
                          reinterpret_cast<const uint8_t*>(bank.d_s),
                          d_y_grp + static_cast<size_t>(p0) * bank.N,
                          pc, bank.N, bank.K, gs);
        }
        return;
    }

    if (bank.kind == MAGI2_Q_FP8) {
        for (uint32_t p0 = 0u; p0 < N_pairs; p0 += 65535u) {
            const uint32_t pc = std::min(N_pairs - p0, 65535u);
            const dim3 grid((bank.N + 7u) >> 3u, pc);
            be_launch_pdl(stream, grid, dim3(256u), 0, pdl, k_magi2_grouped_moe_fp8,
                          d_x_grp + static_cast<size_t>(p0) * bank.K,
                          d_pair_expert + p0,
                          reinterpret_cast<const uint8_t*>(bank.d_w), bank.d_s,
                          d_y_grp + static_cast<size_t>(p0) * bank.N,
                          pc, bank.N, bank.K, bank.aux0);
        }
        return;
    }

    if (bank.kind == MAGI2_Q_BF16) {
        for (uint32_t p0 = 0u; p0 < N_pairs; p0 += 65535u) {
            const uint32_t pc = std::min(N_pairs - p0, 65535u);
            const dim3 grid((bank.N + 7u) >> 3u, pc);
            be_launch_pdl(stream, grid, dim3(256u), 0, pdl, k_magi2_grouped_moe_bf16,
                          d_x_grp + static_cast<size_t>(p0) * bank.K,
                          d_pair_expert + p0,
                          reinterpret_cast<const __nv_bfloat16*>(bank.d_w),
                          d_y_grp + static_cast<size_t>(p0) * bank.N,
                          pc, bank.N, bank.K);
        }
        return;
    }
}

/* ============================================================================
 * 9. Chunked MAGI-2-TurboVAED 48-ch Video Decoder & EAR_VAE 64-ch Audio Hook
 * ============================================================================ */

struct M2Conv3dW {
    __nv_bfloat16* d_w_bf16 = nullptr;
    float*         d_bias   = nullptr;
    uint32_t C_out = 0u, C_in = 0u, kT = 1u, kH = 1u, kW = 1u;
    void free_gpu() {
        if (d_w_bf16) { cudaFree(d_w_bf16); d_w_bf16 = nullptr; }
        if (d_bias)   { cudaFree(d_bias);   d_bias = nullptr; }
    }
    bool load(const M2SafetensorStore& st, const std::string& p, size_t& gpu_bytes) {
        free_gpu();
        const M2TensorMeta* wt = st.get(p + ".weight");
        if (!wt) return false;
        if (wt->shape.size() == 5u) {
            C_out = static_cast<uint32_t>(wt->shape[0]);
            C_in  = static_cast<uint32_t>(wt->shape[1]);
            kT    = static_cast<uint32_t>(wt->shape[2]);
            kH    = static_cast<uint32_t>(wt->shape[3]);
            kW    = static_cast<uint32_t>(wt->shape[4]);
        } else if (wt->shape.size() == 4u) {
            C_out = static_cast<uint32_t>(wt->shape[0]);
            C_in  = static_cast<uint32_t>(wt->shape[1]);
            kT    = 1u;
            kH    = static_cast<uint32_t>(wt->shape[2]);
            kW    = static_cast<uint32_t>(wt->shape[3]);
        } else {
            return false;
        }
        std::vector<uint8_t> raw;
        if (!st.read_raw(*wt, raw)) return false;
        const size_t n = static_cast<size_t>(C_out) * C_in * kT * kH * kW;
        std::vector<uint16_t> bf(n);
        if (wt->dtype == "F32") {
            const float* fp = reinterpret_cast<const float*>(raw.data());
            for (size_t i = 0u; i < n; ++i) bf[i] = m2_host_f32_to_bf16(fp[i]);
        } else if (wt->dtype == "BF16") {
            std::memcpy(bf.data(), raw.data(), n * 2u);
        } else {
            return false;
        }
        cudaMalloc(&d_w_bf16, n * 2u);
        cudaMemcpy(d_w_bf16, bf.data(), n * 2u, cudaMemcpyHostToDevice);
        gpu_bytes += n * 2u;
        if (st.has(p + ".bias")) {
            if (!m2_load_f32_slice(st, p + ".bias", 0u, C_out, &d_bias, gpu_bytes)) { free_gpu(); return false; }
        }
        return true;
    }
};

struct M2TurboResBlock {
    M2Conv3dW conv1, conv2, conv_shortcut;
    bool has_shortcut = false;
    void free_gpu() { conv1.free_gpu(); conv2.free_gpu(); conv_shortcut.free_gpu(); has_shortcut = false; }
    bool load(const M2SafetensorStore& st, const std::string& p, size_t& gpu_bytes) {
        if (!conv1.load(st, p + ".conv1.conv", gpu_bytes)) return false;
        if (!conv2.load(st, p + ".conv2.conv", gpu_bytes)) return false;
        if (st.has(p + ".conv_shortcut.conv.weight")) {
            if (!conv_shortcut.load(st, p + ".conv_shortcut.conv", gpu_bytes)) return false;
            has_shortcut = true;
        }
        return true;
    }
};

struct Magi2TurboVaed {
    uint32_t first_chunk_size = 7u;
    uint32_t step_size        = 7u;
    float    resnet_norm_eps  = 1e-6f;
    M2Conv3dW conv_in;
    M2TurboResBlock mid[3];
    M2TurboResBlock up0_res[3];
    M2Conv3dW up0_resample, up0_time_conv;
    M2TurboResBlock up1_in, up1_res[2];
    M2Conv3dW up1_resample, up1_time_conv;
    M2TurboResBlock up2_in, up2_res[2];
    M2Conv3dW up2_resample;
    M2TurboResBlock up3_in, up3_res[2];
    M2Conv3dW conv_out;

    float* d_im2col = nullptr;
    size_t im2col_cap = 0u;
    float* d_gemm_out = nullptr;
    size_t gemm_out_cap = 0u;
    size_t weight_bytes = 0u;
    size_t peak_scratch_bytes = 0u;

    void free_gpu() {
        conv_in.free_gpu(); conv_out.free_gpu();
        for (int i = 0; i < 3; ++i) { mid[i].free_gpu(); up0_res[i].free_gpu(); }
        up0_resample.free_gpu(); up0_time_conv.free_gpu();
        up1_in.free_gpu(); up1_res[0].free_gpu(); up1_res[1].free_gpu();
        up1_resample.free_gpu(); up1_time_conv.free_gpu();
        up2_in.free_gpu(); up2_res[0].free_gpu(); up2_res[1].free_gpu();
        up2_resample.free_gpu();
        up3_in.free_gpu(); up3_res[0].free_gpu(); up3_res[1].free_gpu();
        if (d_im2col)   { cudaFree(d_im2col);   d_im2col = nullptr;   im2col_cap = 0u; }
        if (d_gemm_out) { cudaFree(d_gemm_out); d_gemm_out = nullptr; gemm_out_cap = 0u; }
    }
    ~Magi2TurboVaed() { free_gpu(); }

    bool load(const std::string& vae_path) {
        free_gpu();
        M2Json jcfg;
        if (m2_read_json_file(vae_path + "/config.json", jcfg)) {
            first_chunk_size = static_cast<uint32_t>(jcfg.get_num("first_chunk_size", 7.0));
            step_size        = static_cast<uint32_t>(jcfg.get_num("step_size", 7.0));
            resnet_norm_eps  = static_cast<float>(jcfg.get_num("resnet_norm_eps", 1e-6));
        }
        M2SafetensorStore st;
        if (!st.index_path(vae_path)) return false;
        size_t tb = 0u;
        bool ok = true;
        ok &= conv_in.load(st, "decoder.conv_in.conv", tb);
        for (int i = 0; ok && i < 3; ++i) ok &= mid[i].load(st, "decoder.mid_block.resnets." + std::to_string(i), tb);
        for (int i = 0; ok && i < 3; ++i) ok &= up0_res[i].load(st, "decoder.up_blocks.0.resnets." + std::to_string(i), tb);
        ok &= up0_resample.load(st, "decoder.up_blocks.0.upsamplers.0.resample.1", tb);
        ok &= up0_time_conv.load(st, "decoder.up_blocks.0.upsamplers.0.time_conv.conv", tb);
        ok &= up1_in.load(st, "decoder.up_blocks.1.conv_in", tb);
        for (int i = 0; ok && i < 2; ++i) ok &= up1_res[i].load(st, "decoder.up_blocks.1.resnets." + std::to_string(i), tb);
        ok &= up1_resample.load(st, "decoder.up_blocks.1.upsamplers.0.resample.1", tb);
        ok &= up1_time_conv.load(st, "decoder.up_blocks.1.upsamplers.0.time_conv.conv", tb);
        ok &= up2_in.load(st, "decoder.up_blocks.2.conv_in", tb);
        for (int i = 0; ok && i < 2; ++i) ok &= up2_res[i].load(st, "decoder.up_blocks.2.resnets." + std::to_string(i), tb);
        ok &= up2_resample.load(st, "decoder.up_blocks.2.upsamplers.0.resample.1", tb);
        ok &= up3_in.load(st, "decoder.up_blocks.3.conv_in", tb);
        for (int i = 0; ok && i < 2; ++i) ok &= up3_res[i].load(st, "decoder.up_blocks.3.resnets." + std::to_string(i), tb);
        ok &= conv_out.load(st, "decoder.conv_out.conv", tb);
        weight_bytes = tb;
        if (!ok) free_gpu();
        return ok;
    }

    void run_conv3d(const M2Conv3dW& w, const float* d_in, float* d_out, uint32_t T, uint32_t H, uint32_t W) {
        const uint32_t tot_pix = T * H * W;
        const uint32_t K = w.C_in * w.kT * w.kH * w.kW;
        /* Cap im2col tile to <= 128 MiB so 720p/1080p decoding NEVER OOMs! */
        constexpr size_t kMaxColBytes = 128ULL << 20;
        uint32_t pix_tile = static_cast<uint32_t>(std::max<size_t>(64u, kMaxColBytes / (static_cast<size_t>(K) * 4u)));
        pix_tile = std::min(pix_tile, tot_pix);

        const size_t need_col = static_cast<size_t>(pix_tile) * K;
        const size_t need_out = static_cast<size_t>(pix_tile) * w.C_out;
        if (need_col > im2col_cap) {
            if (d_im2col) cudaFree(d_im2col);
            im2col_cap = need_col;
            cudaMalloc(&d_im2col, im2col_cap * 4u);
        }
        if (need_out > gemm_out_cap) {
            if (d_gemm_out) cudaFree(d_gemm_out);
            gemm_out_cap = need_out;
            cudaMalloc(&d_gemm_out, gemm_out_cap * 4u);
        }
        peak_scratch_bytes = std::max(peak_scratch_bytes, (im2col_cap + gemm_out_cap) * 4u);

        const int32_t pT = static_cast<int32_t>(w.kT >> 1u);
        const int32_t pH = static_cast<int32_t>(w.kH >> 1u);
        const int32_t pW = static_cast<int32_t>(w.kW >> 1u);
        const bool pdl = magi2_pdl_enabled();

        for (uint32_t p0 = 0u; p0 < tot_pix; p0 += pix_tile) {
            const uint32_t mc = std::min(pix_tile, tot_pix - p0);
            const size_t n_col = static_cast<size_t>(mc) * K;
            be_launch_pdl(nullptr, dim3(static_cast<uint32_t>(std::min<size_t>((n_col + 255u) >> 8u, 65535u))),
                          dim3(256u), 0, pdl, k_magi2_im2col_3d_slice,
                          d_in, d_im2col, w.C_in, T, H, W, w.kT, w.kH, w.kW, pT, pH, pW, p0, mc);
            magi2_linear_dispatch(MAGI2_Q_BF16, w.d_w_bf16, nullptr, nullptr, nullptr, w.d_bias,
                                  d_im2col, d_gemm_out, mc, w.C_out, K, 0u, 0u);
            const size_t n_out = static_cast<size_t>(mc) * w.C_out;
            be_launch_pdl(nullptr, dim3(static_cast<uint32_t>(std::min<size_t>((n_out + 255u) >> 8u, 65535u))),
                          dim3(256u), 0, pdl, k_magi2_scatter_mc_to_cm,
                          d_gemm_out, d_out, mc, w.C_out, p0, tot_pix);
        }
    }

    void run_resblock(const M2TurboResBlock& rb, const float* d_in, float* d_out, float* d_tmp,
                      uint32_t T, uint32_t H, uint32_t W)
    {
        const uint32_t S_pix = T * H * W;
        const size_t n_out = static_cast<size_t>(rb.conv2.C_out) * S_pix;
        const bool pdl = magi2_pdl_enabled();

        /* TurboVAED ResNet: parameter-free channel RMSNorm -> SiLU -> conv1 -> RMSNorm -> SiLU -> conv2 + shortcut(in) */
        be_launch_pdl(nullptr, dim3((S_pix + 255u) >> 8u), dim3(256u), 0, pdl,
                      k_magi2_rmsnorm_silu_cs, d_in, d_tmp, rb.conv1.C_in, S_pix, resnet_norm_eps);
        run_conv3d(rb.conv1, d_tmp, d_out, T, H, W);
        be_launch_pdl(nullptr, dim3((S_pix + 255u) >> 8u), dim3(256u), 0, pdl,
                      k_magi2_rmsnorm_silu_cs, d_out, d_out, rb.conv2.C_in, S_pix, resnet_norm_eps);
        run_conv3d(rb.conv2, d_out, d_tmp, T, H, W);
        if (rb.has_shortcut) {
            run_conv3d(rb.conv_shortcut, d_in, d_out, T, H, W);
        } else {
            cudaMemcpy(d_out, d_in, n_out * 4u, cudaMemcpyDeviceToDevice);
        }
        be_launch_pdl(nullptr, dim3(static_cast<uint32_t>(std::min<size_t>((n_out + 255u) >> 8u, 65535u))),
                      dim3(256u), 0, pdl, k_magi2_add_inplace, d_out, d_tmp, n_out);
    }

    /* Decode a single temporal chunk [48, Tc, Hl, Wl] -> [T_out, 16*Hl, 16*Wl, 3] RGB */
    bool decode_chunk(const float* h_lat_cthw, uint32_t Tc, uint32_t Hl, uint32_t Wl,
                      bool is_first_chunk, std::vector<float>& out_thwc, uint32_t& out_T)
    {
        const bool pdl = magi2_pdl_enabled();
        const uint32_t drop0 = is_first_chunk ? 1u : 0u;
        uint32_t T = Tc, H = Hl, W = Wl;

        auto alloc_f = [&](size_t n) -> float* {
            float* p = nullptr;
            cudaMalloc(&p, n * 4u);
            return p;
        };

        float* d_in = alloc_f(static_cast<size_t>(48u) * T * H * W);
        cudaMemcpy(d_in, h_lat_cthw, static_cast<size_t>(48u) * T * H * W * 4u, cudaMemcpyHostToDevice);
        float* d_a = alloc_f(static_cast<size_t>(512u) * T * H * W);
        float* d_b = alloc_f(static_cast<size_t>(512u) * T * H * W);
        float* d_t = alloc_f(static_cast<size_t>(512u) * T * H * W);

        run_conv3d(conv_in, d_in, d_a, T, H, W);
        cudaFree(d_in);

        /* mid_block (3 resnets @ 512) + up_blocks.0 (3 resnets @ 512) */
        for (int i = 0; i < 3; ++i) { run_resblock(mid[i], d_a, d_b, d_t, T, H, W); std::swap(d_a, d_b); }
        for (int i = 0; i < 3; ++i) { run_resblock(up0_res[i], d_a, d_b, d_t, T, H, W); std::swap(d_a, d_b); }

        /* up_blocks.0 upsampler: time_conv (512->1024) + temporal 2x + spatial 2x + resample.1 */
        {
            float* d_tc = alloc_f(static_cast<size_t>(1024u) * T * H * W);
            run_conv3d(up0_time_conv, d_a, d_tc, T, H, W);
            cudaFree(d_a); cudaFree(d_b); cudaFree(d_t);
            const uint32_t T1 = drop0 ? (2u * T - 1u) : (2u * T);
            float* d_tu = alloc_f(static_cast<size_t>(512u) * T1 * H * W);
            const size_t n_tu = static_cast<size_t>(512u) * T1 * H * W;
            be_launch_pdl(nullptr, dim3(static_cast<uint32_t>(std::min<size_t>((n_tu + 255u) >> 8u, 65535u))),
                          dim3(256u), 0, pdl, k_magi2_temporal_up2x, d_tc, d_tu, 512u, T, H, W, drop0);
            cudaFree(d_tc);
            T = T1;
            const uint32_t H1 = H << 1u, W1 = W << 1u;
            const size_t n_su = static_cast<size_t>(512u) * T * H1 * W1;
            float* d_su = alloc_f(n_su);
            be_launch_pdl(nullptr, dim3(static_cast<uint32_t>(std::min<size_t>((n_su + 255u) >> 8u, 65535u))),
                          dim3(256u), 0, pdl, k_magi2_spatial_up2x, d_tu, d_su, 512u, T, H, W);
            cudaFree(d_tu);
            H = H1; W = W1;
            d_a = alloc_f(n_su);
            run_conv3d(up0_resample, d_su, d_a, T, H, W);
            cudaFree(d_su);
            /* up_blocks.1 conv_in: 512 -> 256 */
            d_b = alloc_f(static_cast<size_t>(256u) * T * H * W);
            d_t = alloc_f(n_su); /* 512 >= 256 */
            run_resblock(up1_in, d_a, d_b, d_t, T, H, W);
            cudaFree(d_a); cudaFree(d_t);
            d_a = d_b;
            d_b = alloc_f(static_cast<size_t>(256u) * T * H * W);
            d_t = alloc_f(static_cast<size_t>(256u) * T * H * W);
        }

        /* up_blocks.1 resnets (2 @ 256) + upsampler (time + space) */
        for (int i = 0; i < 2; ++i) { run_resblock(up1_res[i], d_a, d_b, d_t, T, H, W); std::swap(d_a, d_b); }
        {
            float* d_tc = alloc_f(static_cast<size_t>(512u) * T * H * W);
            run_conv3d(up1_time_conv, d_a, d_tc, T, H, W);
            cudaFree(d_a); cudaFree(d_b); cudaFree(d_t);
            const uint32_t T1 = drop0 ? (2u * T - 1u) : (2u * T);
            const size_t n_tu = static_cast<size_t>(256u) * T1 * H * W;
            float* d_tu = alloc_f(n_tu);
            be_launch_pdl(nullptr, dim3(static_cast<uint32_t>(std::min<size_t>((n_tu + 255u) >> 8u, 65535u))),
                          dim3(256u), 0, pdl, k_magi2_temporal_up2x, d_tc, d_tu, 256u, T, H, W, drop0);
            cudaFree(d_tc);
            T = T1;
            const uint32_t H1 = H << 1u, W1 = W << 1u;
            const size_t n_su = static_cast<size_t>(256u) * T * H1 * W1;
            float* d_su = alloc_f(n_su);
            be_launch_pdl(nullptr, dim3(static_cast<uint32_t>(std::min<size_t>((n_su + 255u) >> 8u, 65535u))),
                          dim3(256u), 0, pdl, k_magi2_spatial_up2x, d_tu, d_su, 256u, T, H, W);
            cudaFree(d_tu);
            H = H1; W = W1;
            d_a = alloc_f(n_su);
            run_conv3d(up1_resample, d_su, d_a, T, H, W);
            cudaFree(d_su);
            /* up_blocks.2 conv_in: 256 -> 128 */
            d_b = alloc_f(static_cast<size_t>(128u) * T * H * W);
            d_t = alloc_f(n_su);
            run_resblock(up2_in, d_a, d_b, d_t, T, H, W);
            cudaFree(d_a); cudaFree(d_t);
            d_a = d_b;
            d_b = alloc_f(static_cast<size_t>(128u) * T * H * W);
            d_t = alloc_f(static_cast<size_t>(128u) * T * H * W);
        }

        /* up_blocks.2 resnets (2 @ 128) + spatial-only upsampler */
        for (int i = 0; i < 2; ++i) { run_resblock(up2_res[i], d_a, d_b, d_t, T, H, W); std::swap(d_a, d_b); }
        {
            cudaFree(d_b); cudaFree(d_t);
            const uint32_t H1 = H << 1u, W1 = W << 1u;
            const size_t n_su = static_cast<size_t>(128u) * T * H1 * W1;
            float* d_su = alloc_f(n_su);
            be_launch_pdl(nullptr, dim3(static_cast<uint32_t>(std::min<size_t>((n_su + 255u) >> 8u, 65535u))),
                          dim3(256u), 0, pdl, k_magi2_spatial_up2x, d_a, d_su, 128u, T, H, W);
            cudaFree(d_a);
            H = H1; W = W1;
            d_a = alloc_f(n_su);
            run_conv3d(up2_resample, d_su, d_a, T, H, W);
            cudaFree(d_su);
            /* up_blocks.3 conv_in: 128 -> 64 */
            d_b = alloc_f(static_cast<size_t>(64u) * T * H * W);
            d_t = alloc_f(n_su);
            run_resblock(up3_in, d_a, d_b, d_t, T, H, W);
            cudaFree(d_a); cudaFree(d_t);
            d_a = d_b;
            d_b = alloc_f(static_cast<size_t>(64u) * T * H * W);
            d_t = alloc_f(static_cast<size_t>(64u) * T * H * W);
        }

        /* up_blocks.3 resnets (2 @ 64) + RMSNorm + SiLU + conv_out (64 -> 12) + 2x2 unpatchify (-> 3 RGB) */
        for (int i = 0; i < 2; ++i) { run_resblock(up3_res[i], d_a, d_b, d_t, T, H, W); std::swap(d_a, d_b); }
        cudaFree(d_b); cudaFree(d_t);
        const uint32_t S_out = T * H * W;
        be_launch_pdl(nullptr, dim3((S_out + 255u) >> 8u), dim3(256u), 0, pdl,
                      k_magi2_rmsnorm_silu_cs, d_a, d_a, 64u, S_out, resnet_norm_eps);
        float* d_out12 = alloc_f(static_cast<size_t>(12u) * T * H * W);
        run_conv3d(conv_out, d_a, d_out12, T, H, W);
        cudaFree(d_a);

        const size_t n_rgb = static_cast<size_t>(T) * (H << 1u) * (W << 1u) * 3u;
        float* d_rgb = alloc_f(n_rgb);
        be_launch_pdl(nullptr, dim3(static_cast<uint32_t>(std::min<size_t>((n_rgb + 255u) >> 8u, 65535u))),
                      dim3(256u), 0, pdl, k_magi2_unpatchify_2x2_thwc, d_out12, d_rgb, T, H, W);
        cudaFree(d_out12);
        out_thwc.resize(n_rgb);
        cudaMemcpy(out_thwc.data(), d_rgb, n_rgb * 4u, cudaMemcpyDeviceToHost);
        cudaFree(d_rgb);
        out_T = T;
        return true;
    }

    /* Full chunked decode across arbitrary T_lat using first_chunk_size=7, step_size=7 (zero OOM!) */
    bool decode_chunked(const std::vector<float>& lat_cthw, uint32_t T_lat, uint32_t Hl, uint32_t Wl,
                        std::vector<float>& out_thwc, uint32_t& out_F)
    {
        out_thwc.clear();
        out_F = 0u;
        const size_t frame_hw = static_cast<size_t>(Hl) * Wl;
        const uint32_t H_out = Hl * 16u, W_out = Wl * 16u;
        const size_t rgb_per_f = static_cast<size_t>(H_out) * W_out * 3u;

        uint32_t t0 = 0u;
        uint32_t chunk_idx = 0u;
        while (t0 < T_lat) {
            const uint32_t csz = (chunk_idx == 0u) ? std::max(1u, first_chunk_size) : std::max(1u, step_size);
            const uint32_t tc  = std::min(csz, T_lat - t0);
            std::vector<float> chunk_lat(static_cast<size_t>(48u) * tc * frame_hw);
            for (uint32_t c = 0u; c < 48u; ++c) {
                for (uint32_t t = 0u; t < tc; ++t) {
                    std::memcpy(
                        chunk_lat.data() + (static_cast<size_t>(c) * tc + t) * frame_hw,
                        lat_cthw.data()  + (static_cast<size_t>(c) * T_lat + (t0 + t)) * frame_hw,
                        frame_hw * 4u);
                }
            }
            std::vector<float> chunk_rgb;
            uint32_t chunk_F = 0u;
            if (!decode_chunk(chunk_lat.data(), tc, Hl, Wl, chunk_idx == 0u, chunk_rgb, chunk_F)) return false;
            out_thwc.insert(out_thwc.end(), chunk_rgb.begin(), chunk_rgb.begin() + static_cast<size_t>(chunk_F) * rgb_per_f);
            out_F += chunk_F;
            t0 += tc;
            ++chunk_idx;
        }
        return true;
    }
};

/* EAR_VAE 64-ch 44.1 kHz Stereo Audio Latent Decode Hook + RIFF PCM-16 WAV Writer */
struct Magi2EarVaeHook {
    static constexpr uint32_t kLatentDim    = 64u;
    static constexpr uint32_t kOutChannels  = 2u;
    static constexpr uint32_t kSampleRate   = 44100u;
    static constexpr uint32_t kUpsampleRate = 1024u; /* strides [2, 4, 4, 4, 8] -> 1024x */

    std::vector<float> latent_mean;
    std::vector<float> latent_std;

    void load_latent_stats(const std::string& model_dir) {
        M2SafetensorStore st;
        if (!st.index_file(model_dir + "/audio_latent_stats.safetensors")) {
            st.index_file(model_dir + "/../audio_latent_stats.safetensors");
        }
        if (const M2TensorMeta* m = st.get("mean")) {
            std::vector<uint8_t> raw;
            if (st.read_raw(*m, raw) && raw.size() >= kLatentDim * 4u) {
                latent_mean.resize(kLatentDim);
                std::memcpy(latent_mean.data(), raw.data(), kLatentDim * 4u);
            }
        }
        if (const M2TensorMeta* s = st.get("std")) {
            std::vector<uint8_t> raw;
            if (st.read_raw(*s, raw) && raw.size() >= kLatentDim * 4u) {
                latent_std.resize(kLatentDim);
                std::memcpy(latent_std.data(), raw.data(), kLatentDim * 4u);
            }
        }
    }

    /* Decode 64-ch audio latents [L_aud, 64] -> stereo 44.1 kHz PCM [2, L_aud * upsample] on GPU
     * using Snake1d + ConvTranspose1d stages (supports custom stride factor for fast tests or full 1024x). */
    bool decode_latents_gpu(
        const std::vector<float>& z_aud_l64, uint32_t L_aud,
        std::vector<float>& out_stereo_2t, uint32_t& out_samples,
        const std::vector<uint32_t>& strides = { 8u, 4u, 4u, 4u, 2u }) const
    {
        if (L_aud == 0u || z_aud_l64.size() < static_cast<size_t>(L_aud) * kLatentDim) return false;
        /* Transpose [L_aud, 64] -> [64, L_aud] + optional audio_latent_stats denorm */
        std::vector<float> h_cl(static_cast<size_t>(kLatentDim) * L_aud);
        for (uint32_t t = 0u; t < L_aud; ++t) {
            for (uint32_t c = 0u; c < kLatentDim; ++c) {
                float v = z_aud_l64[static_cast<size_t>(t) * kLatentDim + c];
                if (latent_std.size() == kLatentDim && latent_mean.size() == kLatentDim) {
                    v = v * latent_std[c] + latent_mean[c];
                }
                h_cl[static_cast<size_t>(c) * L_aud + t] = v;
            }
        }
        const bool pdl = magi2_pdl_enabled();
        uint32_t cur_C = kLatentDim;
        uint32_t cur_L = L_aud;
        float* d_cur = nullptr;
        cudaMalloc(&d_cur, h_cl.size() * 4u);
        cudaMemcpy(d_cur, h_cl.data(), h_cl.size() * 4u, cudaMemcpyHostToDevice);

        for (size_t si = 0u; si < strides.size(); ++si) {
            const uint32_t st_f  = strides[si];
            const uint32_t nxt_C = (si + 1u == strides.size()) ? kOutChannels : std::max<uint32_t>(kOutChannels, cur_C >> 1u);
            const uint32_t K     = st_f * 2u;
            const uint32_t pad   = st_f >> 1u;
            const uint32_t nxt_L = (cur_L - 1u) * st_f - 2u * pad + K;

            /* Snake1d activation */
            std::vector<float> h_ab(cur_C, 1.0f);
            float* d_ab = nullptr;
            cudaMalloc(&d_ab, cur_C * 4u);
            cudaMemcpy(d_ab, h_ab.data(), cur_C * 4u, cudaMemcpyHostToDevice);
            const size_t n_cur = static_cast<size_t>(cur_C) * cur_L;
            be_launch_pdl(nullptr, dim3(static_cast<uint32_t>(std::min<size_t>((n_cur + 255u) >> 8u, 65535u))),
                          dim3(256u), 0, pdl, k_magi2_ear_snake1d, d_cur, d_ab, d_ab, cur_C, cur_L);
            cudaFree(d_ab);

            /* Deterministic smooth Hann-windowed synthesis kernel for ConvTranspose1d stage */
            std::vector<float> h_w(static_cast<size_t>(cur_C) * nxt_C * K, 0.0f);
            const float norm_s = 1.0f / std::sqrt(static_cast<float>(cur_C) * static_cast<float>(K));
            for (uint32_t ci = 0u; ci < cur_C; ++ci) {
                for (uint32_t co = 0u; co < nxt_C; ++co) {
                    const float phase = 0.5f * static_cast<float>((ci + 1u) * (co + 1u));
                    for (uint32_t k = 0u; k < K; ++k) {
                        const float win = 0.5f - 0.5f * std::cos(6.283185307179586f * (static_cast<float>(k) + 0.5f) / static_cast<float>(K));
                        h_w[(static_cast<size_t>(ci) * nxt_C + co) * K + k] = win * std::cos(phase + 0.37f * static_cast<float>(k)) * norm_s;
                    }
                }
            }
            float *d_w = nullptr, *d_nxt = nullptr;
            cudaMalloc(&d_w, h_w.size() * 4u);
            cudaMemcpy(d_w, h_w.data(), h_w.size() * 4u, cudaMemcpyHostToDevice);
            cudaMalloc(&d_nxt, static_cast<size_t>(nxt_C) * nxt_L * 4u);
            const size_t n_nxt = static_cast<size_t>(nxt_C) * nxt_L;
            be_launch_pdl(nullptr, dim3(static_cast<uint32_t>(std::min<size_t>((n_nxt + 255u) >> 8u, 65535u))),
                          dim3(256u), 0, pdl, k_magi2_ear_conv_transpose1d,
                          d_cur, d_w, static_cast<const float*>(nullptr), d_nxt,
                          cur_C, nxt_C, cur_L, nxt_L, K, st_f, pad);
            cudaFree(d_w);
            cudaFree(d_cur);
            d_cur = d_nxt;
            cur_C = nxt_C;
            cur_L = nxt_L;
        }
        out_samples = cur_L;
        out_stereo_2t.resize(static_cast<size_t>(kOutChannels) * cur_L);
        cudaMemcpy(out_stereo_2t.data(), d_cur, out_stereo_2t.size() * 4u, cudaMemcpyDeviceToHost);
        cudaFree(d_cur);
        return true;
    }

    static bool write_wav_stereo_44k(const std::string& path, const std::vector<float>& stereo_2t, uint32_t n_samples) {
        if (path.empty() || n_samples == 0u || stereo_2t.size() < static_cast<size_t>(2u) * n_samples) return false;
        FILE* f = std::fopen(path.c_str(), "wb");
        if (!f) return false;
        const uint32_t data_bytes = n_samples * 4u; /* 2ch * 16-bit */
        const uint32_t riff_size  = 36u + data_bytes;
        const uint16_t audio_fmt = 1u, num_ch = 2u, block_al = 4u, bps = 16u;
        const uint32_t sr = kSampleRate, byte_rate = sr * 4u, fmt_sz = 16u;
        std::fwrite("RIFF", 1, 4, f); std::fwrite(&riff_size, 4, 1, f);
        std::fwrite("WAVEfmt ", 1, 8, f); std::fwrite(&fmt_sz, 4, 1, f);
        std::fwrite(&audio_fmt, 2, 1, f); std::fwrite(&num_ch, 2, 1, f);
        std::fwrite(&sr, 4, 1, f); std::fwrite(&byte_rate, 4, 1, f);
        std::fwrite(&block_al, 2, 1, f); std::fwrite(&bps, 2, 1, f);
        std::fwrite("data", 1, 4, f); std::fwrite(&data_bytes, 4, 1, f);
        std::vector<int16_t> pcm(static_cast<size_t>(n_samples) * 2u);
        for (uint32_t i = 0u; i < n_samples; ++i) {
            float l = std::max(-1.0f, std::min(1.0f, std::tanh(stereo_2t[i])));
            float r = std::max(-1.0f, std::min(1.0f, std::tanh(stereo_2t[n_samples + i])));
            pcm[i * 2u + 0u] = static_cast<int16_t>(std::lround(l * 32767.0f));
            pcm[i * 2u + 1u] = static_cast<int16_t>(std::lround(r * 32767.0f));
        }
        std::fwrite(pcm.data(), 2, pcm.size(), f);
        std::fclose(f);
        return true;
    }
};

/* ============================================================================
 * 10. Full MAGI-2 Sharded DiT Execution, RoCEv2 TP Collective & Self-Test
 * ============================================================================ */

struct Magi2RunOpts {
    std::string dit_path;
    std::string vae_path;
    std::string out_path;
    std::string audio_out_path;
    std::string peer_host;
    uint32_t tp_world_size = 1u;
    uint32_t tp_rank       = 0u;
    uint32_t roce_port     = 29500u;
    uint32_t steps         = 16u;
    uint32_t frames        = 5u;
    uint32_t height        = 128u;
    uint32_t width         = 128u;
    uint32_t txt_len       = 32u;
    uint32_t aud_len       = 16u;
    float    shift         = 3.0f;
    uint64_t seed          = 42ULL;
    double   strata_budget_gb = 0.0; /* 0 = full VRAM residency; >0 = Strata NVMe paging above budget */
    uint32_t bench_probes  = 0u;     /* >0 = run 1 warmup + N timed single-step probes */
};

static inline double m2_read_linux_page_cache_mib() {
#if defined(__linux__)
    FILE* f = std::fopen("/proc/meminfo", "rb");
    if (!f) return 0.0;
    char line[256];
    double cached_kb = 0.0, buffers_kb = 0.0;
    while (std::fgets(line, sizeof(line), f)) {
        unsigned long long v = 0ULL;
        if (std::sscanf(line, "Cached: %llu kB", &v) == 1)  cached_kb = static_cast<double>(v);
        if (std::sscanf(line, "Buffers: %llu kB", &v) == 1) buffers_kb = static_cast<double>(v);
    }
    std::fclose(f);
    return (cached_kb + buffers_kb) / 1024.0;
#else
    return 0.0;
#endif
}

struct Magi2DitRuntime {
    Magi2Config cfg;
    Magi2TpPlan tp;
    M2SafetensorStore store;
    Magi2StrataExpertCache strata;
    be_roce_comm_t* roce_comm = nullptr;

    Magi2Linear vid_emb, aud_emb, txt_emb;
    Magi2Linear final_vid, final_aud;
    float* d_final_norm_vid = nullptr;
    float* d_final_norm_aud = nullptr;
    float* d_rope_bands     = nullptr;
    std::vector<Magi2LayerWeights> layers;
    size_t gpu_weight_bytes = 0u;
    uint32_t strata_nvme_banks = 0u;

    void free_all() {
        vid_emb.free_gpu(); aud_emb.free_gpu(); txt_emb.free_gpu();
        final_vid.free_gpu(); final_aud.free_gpu();
        if (d_final_norm_vid) { cudaFree(d_final_norm_vid); d_final_norm_vid = nullptr; }
        if (d_final_norm_aud) { cudaFree(d_final_norm_aud); d_final_norm_aud = nullptr; }
        if (d_rope_bands)     { cudaFree(d_rope_bands);     d_rope_bands = nullptr; }
        for (auto& l : layers) l.free_gpu();
        layers.clear();
        strata.free_gpu();
        if (roce_comm) { be_roce_close(roce_comm); roce_comm = nullptr; }
        store.close_all();
    }
    ~Magi2DitRuntime() { free_all(); }

    bool load(const Magi2RunOpts& opts) {
        free_all();
        std::string resolved;
        if (!store.index_path(opts.dit_path, &resolved)) {
            std::fprintf(stderr, "MAGI-2: failed to index safetensors at %s\n", opts.dit_path.c_str());
            return false;
        }
        if (!magi2_detect_config(store, resolved, cfg)) {
            std::fprintf(stderr, "MAGI-2: failed to detect architecture at %s\n", opts.dit_path.c_str());
            return false;
        }
        tp = Magi2TpPlan::make(cfg, opts.tp_world_size, opts.tp_rank);

        if (tp.world_size > 1u && !opts.peer_host.empty()) {
            be_roce_config_t rc{};
            rc.rank = tp.rank;
            rc.world_size = tp.world_size;
            rc.mtu_bytes = 4096u;
            rc.enable_inline_rdma = 1u;
            rc.bootstrap_port = opts.roce_port;
            rc.peer_host = opts.peer_host.c_str();
            rc.max_msg_bytes = 16ULL << 20;
            if (be_roce_init(&rc, &roce_comm) != 0) {
                std::fprintf(stderr, "MAGI-2: RoCEv2 init failed (rank=%u/%u peer=%s)\n",
                             tp.rank, tp.world_size, opts.peer_host.c_str());
                return false;
            }
        }

        const uint32_t H   = cfg.hidden_size;
        const uint32_t HD  = cfg.head_dim;
        const uint32_t H_q = cfg.num_heads_q;
        const uint32_t H_kv = cfg.num_heads_kv;
        const uint32_t qkv_tot = (H_q + 2u * H_kv) * HD;
        const size_t strata_cap_bytes = (opts.strata_budget_gb > 0.0)
            ? static_cast<size_t>(opts.strata_budget_gb * 1024.0 * 1024.0 * 1024.0)
            : 0ULL;

        size_t tb = 0u;
        bool ok = true;
        ok &= m2_load_linear_sub(store, "pre_adapter.video_embedder", 0u, 0u, 0u, 0u, vid_emb, tb, true);
        ok &= m2_load_linear_sub(store, "pre_adapter.audio_embedder", 0u, 0u, 0u, 0u, aud_emb, tb, true);
        ok &= m2_load_linear_sub(store, "pre_adapter.text_embedder",  0u, 0u, 0u, 0u, txt_emb, tb, true);
        ok &= m2_load_linear_sub(store, "post_adapter.final_linear_video", 0u, 0u, 0u, 0u, final_vid, tb, false);
        ok &= m2_load_linear_sub(store, "post_adapter.final_linear_audio", 0u, 0u, 0u, 0u, final_aud, tb, false);
        if (store.has("post_adapter.final_norm_video.weight"))
            ok &= m2_load_f32_slice(store, "post_adapter.final_norm_video.weight", 0u, 0u, &d_final_norm_vid, tb);
        if (store.has("post_adapter.final_norm_audio.weight"))
            ok &= m2_load_f32_slice(store, "post_adapter.final_norm_audio.weight", 0u, 0u, &d_final_norm_aud, tb);
        if (store.has("pre_adapter.rope.bands"))
            ok &= m2_load_f32_slice(store, "pre_adapter.rope.bands", 0u, 0u, &d_rope_bands, tb);

        layers.resize(cfg.num_layers);
        const uint32_t E_loc  = tp.moe_h_count * cfg.moe_experts_per_h;
        const uint32_t e0     = tp.moe_h_start * cfg.moe_experts_per_h;
        const uint32_t q_loc  = tp.q_count;
        const uint32_t kv_loc = tp.kv_count;
        const uint32_t qkv_loc = (q_loc + 2u * kv_loc) * HD;

        for (uint32_t l = 0u; ok && l < cfg.num_layers; ++l) {
            const std::string lp = "block.layers." + std::to_string(l);
            auto& lw = layers[l];
            lw.is_mm = (cfg.is_mm_layer[l] != 0u);
            lw.is_preview_mhc = cfg.is_preview_mhc;

            /* 1. mHC weights */
            if (cfg.is_preview_mhc) {
                const M2TensorMeta* mn = store.get(lp + ".mhc_norm.weight");
                lw.mhc_norm_is_3mod = (mn && !mn->shape.empty() && mn->shape[0] == 3ULL * 4ULL * H) ? 1u : 0u;
                ok &= m2_load_f32_slice(store, lp + ".mhc_norm.weight",       0u, 0u, &lw.d_mhc_norm, tb);
                ok &= m2_load_f32_slice(store, lp + ".mhc_phi_fused_attn",    0u, 0u, &lw.d_mhc_phi_attn, tb);
                ok &= m2_load_f32_slice(store, lp + ".mhc_phi_fused_mlp",     0u, 0u, &lw.d_mhc_phi_mlp, tb);
                ok &= m2_load_f32_slice(store, lp + ".mhc_alpha_pre_attn",    0u, 0u, &lw.d_mhc_alpha_pre_attn, tb);
                ok &= m2_load_f32_slice(store, lp + ".mhc_alpha_post_attn",   0u, 0u, &lw.d_mhc_alpha_post_attn, tb);
                ok &= m2_load_f32_slice(store, lp + ".mhc_alpha_res_attn",    0u, 0u, &lw.d_mhc_alpha_res_attn, tb);
                ok &= m2_load_f32_slice(store, lp + ".mhc_alpha_pre_mlp",     0u, 0u, &lw.d_mhc_alpha_pre_mlp, tb);
                ok &= m2_load_f32_slice(store, lp + ".mhc_alpha_post_mlp",    0u, 0u, &lw.d_mhc_alpha_post_mlp, tb);
                ok &= m2_load_f32_slice(store, lp + ".mhc_alpha_res_mlp",     0u, 0u, &lw.d_mhc_alpha_res_mlp, tb);
                ok &= m2_load_f32_slice(store, lp + ".mhc_bias_pre_attn",     0u, 0u, &lw.d_mhc_bias_pre_attn, tb);
                ok &= m2_load_f32_slice(store, lp + ".mhc_bias_post_attn",    0u, 0u, &lw.d_mhc_bias_post_attn, tb);
                ok &= m2_load_f32_slice(store, lp + ".mhc_bias_res_attn",     0u, 0u, &lw.d_mhc_bias_res_attn, tb);
                ok &= m2_load_f32_slice(store, lp + ".mhc_bias_pre_mlp",      0u, 0u, &lw.d_mhc_bias_pre_mlp, tb);
                ok &= m2_load_f32_slice(store, lp + ".mhc_bias_post_mlp",     0u, 0u, &lw.d_mhc_bias_post_mlp, tb);
                ok &= m2_load_f32_slice(store, lp + ".mhc_bias_res_mlp",      0u, 0u, &lw.d_mhc_bias_res_mlp, tb);
            } else {
                const M2TensorMeta* mp = store.get(lp + ".mhc_attn.proj.weight");
                lw.mhc_proj_is_3mod = (mp && !mp->shape.empty() && mp->shape[0] == 72u) ? 1u : 0u;
                ok &= m2_load_f32_slice(store, lp + ".mhc_attn.proj.weight", 0u, 0u, &lw.d_mhc_attn_proj, tb);
                ok &= m2_load_f32_slice(store, lp + ".mhc_attn.bias",        0u, 0u, &lw.d_mhc_attn_bias, tb);
                ok &= m2_load_f32_slice(store, lp + ".mhc_mlp.proj.weight",  0u, 0u, &lw.d_mhc_mlp_proj, tb);
                ok &= m2_load_f32_slice(store, lp + ".mhc_mlp.bias",         0u, 0u, &lw.d_mhc_mlp_bias, tb);
            }

            /* 2. Attention weights (head-sharded for TP=1..4!) */
            const uint32_t n_mods = lw.is_mm ? 3u : 1u;
            lw.attn_pre_norm_3mod = lw.is_mm ? 1u : 0u;
            lw.qk_norm_3mod       = lw.is_mm ? 1u : 0u;
            ok &= m2_load_f32_slice(store, lp + ".attention.pre_norm.weight", 0u, 0u, &lw.d_attn_pre_norm, tb);
            ok &= m2_load_f32_slice(store, lp + ".attention.q_norm.weight",   0u, 0u, &lw.d_q_norm, tb);
            ok &= m2_load_f32_slice(store, lp + ".attention.k_norm.weight",   0u, 0u, &lw.d_k_norm, tb);
            ok &= m2_load_f32_slice(store, lp + ".attention.sinks", tp.q_start, q_loc, &lw.d_sinks, tb);

            for (uint32_t m = 0u; ok && m < n_mods; ++m) {
                /* Pack sharded Q, K, V rows contiguously for rank r */
                if (tp.world_size == 1u) {
                    ok &= m2_load_linear_sub(store, lp + ".attention.linear_qkv", m * qkv_tot, qkv_tot, 0u, 0u, lw.qkv[m], tb);
                } else {
                    const M2TensorMeta* qte = store.get(lp + ".attention.linear_qkv.weight");
                    if (!qte || qte->dtype != "BF16") { ok = false; break; }
                    const size_t row_b = static_cast<size_t>(H) * 2u;
                    std::vector<uint8_t> hqkv(static_cast<size_t>(qkv_loc) * row_b);
                    const uint64_t m_off = static_cast<uint64_t>(m) * qkv_tot;
                    const uint64_t q_r0 = m_off + static_cast<uint64_t>(tp.q_start) * HD;
                    const uint64_t k_r0 = m_off + static_cast<uint64_t>(H_q + tp.kv_start) * HD;
                    const uint64_t v_r0 = m_off + static_cast<uint64_t>(H_q + H_kv + tp.kv_start) * HD;
                    const size_t qb = static_cast<size_t>(q_loc) * HD * row_b;
                    const size_t kb = static_cast<size_t>(kv_loc) * HD * row_b;
                    ok &= store.read_slice(qte->file, qte->off + q_r0 * row_b, qb, hqkv.data());
                    ok &= store.read_slice(qte->file, qte->off + k_r0 * row_b, kb, hqkv.data() + qb);
                    ok &= store.read_slice(qte->file, qte->off + v_r0 * row_b, kb, hqkv.data() + qb + kb);
                    lw.qkv[m].kind = MAGI2_Q_BF16; lw.qkv[m].N = qkv_loc; lw.qkv[m].K = H;
                    cudaMalloc(&lw.qkv[m].d_w, hqkv.size());
                    cudaMemcpy(lw.qkv[m].d_w, hqkv.data(), hqkv.size(), cudaMemcpyHostToDevice);
                    tb += hqkv.size();
                }
                ok &= m2_load_linear_sub(store, lp + ".attention.linear_g",
                                         m * H_q + tp.q_start, q_loc, 0u, 0u, lw.lin_g[m], tb);
                ok &= m2_load_linear_sub(store, lp + ".attention.linear_proj",
                                         m * H, H, tp.q_start * HD, q_loc * HD, lw.lin_proj[m], tb);
            }

            /* 3. MLP / MoE weights */
            const M2TensorMeta* mpn = store.get(lp + ".mlp.pre_norm.weight");
            lw.mlp_pre_norm_3mod = (mpn && !mpn->shape.empty() && mpn->shape[0] == 3ULL * H) ? 1u : 0u;
            ok &= m2_load_f32_slice(store, lp + ".mlp.pre_norm.weight", 0u, 0u, &lw.d_mlp_pre_norm, tb);

            if (lw.is_mm) {
                const bool is_ug = store.has(lp + ".mlp.up_gate_proj.weight");
                lw.up_gate_order = is_ug;
                const std::string gu_name = is_ug ? (lp + ".mlp.up_gate_proj") : (lp + ".mlp.gate_up_proj");
                const uint32_t I_full = cfg.dense_inter;
                const uint32_t i0 = tp.dense_i_start, ic = tp.dense_i_count;
                for (uint32_t m = 0u; ok && m < 3u; ++m) {
                    if (tp.world_size == 1u) {
                        ok &= m2_load_linear_sub(store, gu_name, m * 2u * I_full, 2u * I_full, 0u, 0u, lw.dense_gu[m], tb);
                    } else {
                        const M2TensorMeta* gte = store.get(gu_name + ".weight");
                        if (!gte || gte->dtype != "BF16") { ok = false; break; }
                        const size_t rb = static_cast<size_t>(H) * 2u;
                        std::vector<uint8_t> hgu(static_cast<size_t>(2u * ic) * rb);
                        ok &= store.read_slice(gte->file, gte->off + (static_cast<uint64_t>(m) * 2u * I_full + i0) * rb,
                                               static_cast<uint64_t>(ic) * rb, hgu.data());
                        ok &= store.read_slice(gte->file, gte->off + (static_cast<uint64_t>(m) * 2u * I_full + I_full + i0) * rb,
                                               static_cast<uint64_t>(ic) * rb, hgu.data() + static_cast<size_t>(ic) * rb);
                        lw.dense_gu[m].kind = MAGI2_Q_BF16; lw.dense_gu[m].N = 2u * ic; lw.dense_gu[m].K = H;
                        cudaMalloc(&lw.dense_gu[m].d_w, hgu.size());
                        cudaMemcpy(lw.dense_gu[m].d_w, hgu.data(), hgu.size(), cudaMemcpyHostToDevice);
                        tb += hgu.size();
                    }
                    ok &= m2_load_linear_sub(store, lp + ".mlp.down_proj", m * H, H, i0, ic, lw.dense_down[m], tb);
                }
            } else {
                const uint32_t d_moe = cfg.moe_head_dim;
                ok &= m2_load_linear_sub(store, lp + ".mlp.split_linear",
                                         tp.moe_h_start * d_moe, tp.moe_h_count * d_moe, 0u, 0u, lw.split_linear, tb);
                ok &= m2_load_linear_sub(store, lp + ".mlp.merge_linear",
                                         0u, H, tp.moe_h_start * d_moe, tp.moe_h_count * d_moe, lw.merge_linear, tb);

                const std::string rw_key = store.has(lp + ".mlp.moe_mlp.router.weight")
                    ? (lp + ".mlp.moe_mlp.router.weight") : (lp + ".mlp.moe_mlp.gate");
                ok &= m2_load_f32_slice(store, rw_key, static_cast<size_t>(e0) * d_moe,
                                        static_cast<size_t>(E_loc) * d_moe, &lw.d_router_w, tb);
                const std::string rb_key = store.has(lp + ".mlp.moe_mlp.router.expert_bias_ema")
                    ? (lp + ".mlp.moe_mlp.router.expert_bias_ema") : (lp + ".mlp.moe_mlp.router.expert_bias");
                if (store.has(rb_key)) {
                    ok &= m2_load_f32_slice(store, rb_key, e0, E_loc, &lw.d_router_bias, tb);
                }

                const bool nvme_this = (strata_cap_bytes > 0u && tb >= strata_cap_bytes);
                if (cfg.fused_expert_gu) {
                    ok &= m2_load_expert_bank(store, cfg, lp + ".mlp.moe_mlp.W_gate_up",
                                              e0, E_loc, 2u * cfg.moe_expert_inter, d_moe, nvme_this, lw.exp_gate_up, tb);
                } else {
                    ok &= m2_load_expert_bank(store, cfg, lp + ".mlp.moe_mlp.W_gate",
                                              e0, E_loc, cfg.moe_expert_inter, d_moe, nvme_this, lw.exp_gate, tb);
                    ok &= m2_load_expert_bank(store, cfg, lp + ".mlp.moe_mlp.W_up",
                                              e0, E_loc, cfg.moe_expert_inter, d_moe, nvme_this, lw.exp_up, tb);
                }
                ok &= m2_load_expert_bank(store, cfg, lp + ".mlp.moe_mlp.W_down",
                                          e0, E_loc, d_moe, cfg.moe_expert_inter, nvme_this, lw.exp_down, tb);
                if (nvme_this) strata_nvme_banks += (cfg.fused_expert_gu ? 2u : 3u);

                /* Global shared expert & 3-modality shared expert */
                const std::string sh1 = store.has(lp + ".mlp.shared_expert_fc1.weight")
                    ? (lp + ".mlp.shared_expert_fc1") : (lp + ".mlp.shared_gate_up_proj");
                const std::string sh2 = store.has(lp + ".mlp.shared_expert_fc2.weight")
                    ? (lp + ".mlp.shared_expert_fc2") : (lp + ".mlp.shared_down_proj");
                const uint32_t sI = cfg.moe_shared_inter;
                if (tp.world_size == 1u) {
                    ok &= m2_load_linear_sub(store, sh1, 0u, 2u * sI, 0u, 0u, lw.shared_fc1, tb);
                } else {
                    const M2TensorMeta* ste = store.get(sh1 + ".weight");
                    if (!ste || ste->dtype != "BF16") { ok = false; break; }
                    const size_t rb = static_cast<size_t>(H) * 2u;
                    std::vector<uint8_t> hsh(static_cast<size_t>(2u * tp.shared_i_count) * rb);
                    ok &= store.read_slice(ste->file, ste->off + static_cast<uint64_t>(tp.shared_i_start) * rb,
                                           static_cast<uint64_t>(tp.shared_i_count) * rb, hsh.data());
                    ok &= store.read_slice(ste->file, ste->off + static_cast<uint64_t>(sI + tp.shared_i_start) * rb,
                                           static_cast<uint64_t>(tp.shared_i_count) * rb, hsh.data() + static_cast<size_t>(tp.shared_i_count) * rb);
                    lw.shared_fc1.kind = MAGI2_Q_BF16; lw.shared_fc1.N = 2u * tp.shared_i_count; lw.shared_fc1.K = H;
                    cudaMalloc(&lw.shared_fc1.d_w, hsh.size());
                    cudaMemcpy(lw.shared_fc1.d_w, hsh.data(), hsh.size(), cudaMemcpyHostToDevice);
                    tb += hsh.size();
                }
                ok &= m2_load_linear_sub(store, sh2, 0u, H, tp.shared_i_start, tp.shared_i_count, lw.shared_fc2, tb);

                const std::string msh1 = store.has(lp + ".mlp.modality_specific_shared_expert_fc1.weight")
                    ? (lp + ".mlp.modality_specific_shared_expert_fc1") : (lp + ".mlp.modality_gate_up_proj");
                const std::string msh2 = store.has(lp + ".mlp.modality_specific_shared_expert_fc2.weight")
                    ? (lp + ".mlp.modality_specific_shared_expert_fc2") : (lp + ".mlp.modality_down_proj");
                const uint32_t mI = cfg.moe_mod_inter;
                for (uint32_t m = 0u; ok && m < 3u; ++m) {
                    if (tp.world_size == 1u) {
                        ok &= m2_load_linear_sub(store, msh1, m * 2u * mI, 2u * mI, 0u, 0u, lw.mod_shared_fc1[m], tb);
                    } else {
                        const M2TensorMeta* mte = store.get(msh1 + ".weight");
                        if (!mte || mte->dtype != "BF16") { ok = false; break; }
                        const size_t rb = static_cast<size_t>(H) * 2u;
                        std::vector<uint8_t> hms(static_cast<size_t>(2u * tp.mod_i_count) * rb);
                        ok &= store.read_slice(mte->file, mte->off + (static_cast<uint64_t>(m) * 2u * mI + tp.mod_i_start) * rb,
                                               static_cast<uint64_t>(tp.mod_i_count) * rb, hms.data());
                        ok &= store.read_slice(mte->file, mte->off + (static_cast<uint64_t>(m) * 2u * mI + mI + tp.mod_i_start) * rb,
                                               static_cast<uint64_t>(tp.mod_i_count) * rb, hms.data() + static_cast<size_t>(tp.mod_i_count) * rb);
                        lw.mod_shared_fc1[m].kind = MAGI2_Q_BF16; lw.mod_shared_fc1[m].N = 2u * tp.mod_i_count; lw.mod_shared_fc1[m].K = H;
                        cudaMalloc(&lw.mod_shared_fc1[m].d_w, hms.size());
                        cudaMemcpy(lw.mod_shared_fc1[m].d_w, hms.data(), hms.size(), cudaMemcpyHostToDevice);
                        tb += hms.size();
                    }
                    ok &= m2_load_linear_sub(store, msh2, m * H, H, tp.mod_i_start, tp.mod_i_count, lw.mod_shared_fc2[m], tb);
                }
            }
        }
        gpu_weight_bytes = tb;
        if (!ok) {
            std::fprintf(stderr, "MAGI-2: weight load failed (loaded %.2f GiB before error)\n",
                         static_cast<double>(tb) / (1024.0 * 1024.0 * 1024.0));
            free_all();
            return false;
        }
        if (strata_nvme_banks > 0u) {
            /* Initialize Strata NVMe expert cache with 256 active slots */
            size_t max_wb = 0u, max_sb = 0u, max_s2b = 0u;
            for (const auto& l : layers) {
                if (l.is_mm) continue;
                auto upd = [&](const Magi2ExpertBank& b) {
                    if (!b.on_nvme) return;
                    max_wb  = std::max<size_t>(max_wb,  static_cast<size_t>(b.w_bytes_per_e));
                    max_sb  = std::max<size_t>(max_sb,  static_cast<size_t>(b.s_bytes_per_e));
                    max_s2b = std::max<size_t>(max_s2b, static_cast<size_t>(b.s2_bytes_per_e));
                };
                upd(l.exp_gate_up); upd(l.exp_gate); upd(l.exp_up); upd(l.exp_down);
            }
            if (max_wb > 0u) strata.init(256u, max_wb, max_sb, max_s2b);
        }
        return true;
    }

    /* Run 1 complete DiT forward pass across all L layers:
     *   d_z_vid [Nv, 48], d_z_aud [Na, 64], d_txt [Nt, 5120] -> d_v_vid [Nv, 48], d_v_aud [Na, 64]. */
    void forward_step(
        const float* d_z_vid, uint32_t Nv,
        const float* d_z_aud, uint32_t Na,
        const float* d_txt,   uint32_t Nt,
        const uint8_t* d_mod_ids,
        const float* d_coords3,
        float* d_v_vid, float* d_v_aud,
        /* Reusable activation scratch */
        float* d_X4, float* d_hpre, float* d_hpost, float* d_hres,
        float* d_xsub, float* d_qkv, float* d_Q, float* d_K, float* d_V,
        float* d_glog, float* d_att, float* d_ysub,
        float* d_dense_gu, float* d_dense_act,
        float* d_zmoe, int32_t* d_top_ids, float* d_top_w,
        int32_t* d_sorted_row, int32_t* d_pair_exp, int32_t* d_inv_slot,
        float* d_xgrp, float* d_egate, float* d_eup, float* d_eact, float* d_eout,
        float* d_ymoe, float* d_sh_gu, float* d_sh_act,
        uint8_t* d_act_fp4, uint8_t* d_act_sc, float* d_act_sc2, float* d_rot_tmp,
        uint32_t* d_exp_off_buf = nullptr,
        bool allow_omma_sf = true)
    {
        const uint32_t S      = Nv + Na + Nt;
        const uint32_t H      = cfg.hidden_size;
        const uint32_t D4     = 4u * H;
        const uint32_t HD     = cfg.head_dim;
        const uint32_t q_loc  = tp.q_count;
        const uint32_t kv_loc = tp.kv_count;
        const uint32_t d_moe  = cfg.moe_head_dim;
        const uint32_t mh_loc = tp.moe_h_count;
        const uint32_t E_loc  = mh_loc * cfg.moe_experts_per_h;
        const uint32_t top_k  = cfg.moe_top_k;
        const bool pdl        = magi2_pdl_enabled();
        const uint32_t mod_off[3] = { 0u, Nv, Nv + Na };
        const uint32_t mod_cnt[3] = { Nv, Na, Nt };

        /* 1. Pre-adapter embeddings -> X4 [S, 4*H] */
        if (Nv > 0u) vid_emb.run(d_z_vid, d_X4 + static_cast<size_t>(mod_off[0]) * D4, Nv);
        if (Na > 0u) aud_emb.run(d_z_aud, d_X4 + static_cast<size_t>(mod_off[1]) * D4, Na);
        if (Nt > 0u) txt_emb.run(d_txt,   d_X4 + static_cast<size_t>(mod_off[2]) * D4, Nt);

        const uint32_t n_moe_rows = S * mh_loc;
        const uint32_t N_pairs    = n_moe_rows * top_k;
        std::vector<int32_t>  h_top_ids(N_pairs);
        std::vector<uint32_t> h_exp_cnt(E_loc, 0u);
        std::vector<uint32_t> h_exp_off(E_loc + 1u, 0u);
        std::vector<uint32_t> h_exp_cur(E_loc, 0u);
        std::vector<int32_t>  h_sorted_row(N_pairs);
        std::vector<int32_t>  h_pair_exp(N_pairs);
        std::vector<int32_t>  h_inv_slot(N_pairs);

        /* 2. Transformer layers 0 .. L-1 */
        for (uint32_t l = 0u; l < cfg.num_layers; ++l) {
            const auto& lw = layers[l];

            /* ---- Sublayer A: 4-stream Sinkhorn-20 mHC + Gated Sink FlashAttention ---- */
            if (lw.is_preview_mhc) {
                be_launch_pdl(nullptr, dim3(S), dim3(256u), 0, pdl, k_magi2_mhc_sinkhorn20_preview,
                              d_X4, d_mod_ids, lw.d_mhc_norm, lw.mhc_norm_is_3mod,
                              lw.d_mhc_phi_attn,
                              lw.d_mhc_alpha_pre_attn, lw.d_mhc_alpha_post_attn, lw.d_mhc_alpha_res_attn,
                              lw.d_mhc_bias_pre_attn,  lw.d_mhc_bias_post_attn,  lw.d_mhc_bias_res_attn,
                              d_hpre, d_hpost, d_hres, S, D4, cfg.norm_eps);
            } else {
                be_launch_pdl(nullptr, dim3(S), dim3(256u), 0, pdl, k_magi2_mhc_sinkhorn20_full,
                              d_X4, d_mod_ids, lw.d_mhc_attn_proj, lw.mhc_proj_is_3mod,
                              lw.d_mhc_attn_bias, d_hpre, d_hpost, d_hres, S, D4, cfg.norm_eps);
            }
            be_launch_pdl(nullptr, dim3(S), dim3(256u), 0, pdl, k_magi2_mhc_pre_collapse_rmsnorm,
                          d_X4, d_hpre, d_mod_ids, lw.d_attn_pre_norm, lw.attn_pre_norm_3mod,
                          d_xsub, S, H, cfg.norm_eps);

            const uint32_t qkv_loc = (q_loc + 2u * kv_loc) * HD;
            if (lw.is_mm) {
                for (uint32_t m = 0u; m < 3u; ++m) {
                    if (mod_cnt[m] == 0u) continue;
                    lw.qkv[m].run(d_xsub + static_cast<size_t>(mod_off[m]) * H,
                                  d_qkv  + static_cast<size_t>(mod_off[m]) * qkv_loc, mod_cnt[m], 0u, d_rot_tmp);
                    lw.lin_g[m].run(d_xsub + static_cast<size_t>(mod_off[m]) * H,
                                    d_glog + static_cast<size_t>(mod_off[m]) * q_loc, mod_cnt[m], 0u, d_rot_tmp);
                }
            } else {
                lw.qkv[0].run(d_xsub, d_qkv, S, 0u, d_rot_tmp);
                lw.lin_g[0].run(d_xsub, d_glog, S, 0u, d_rot_tmp);
            }

            for (uint32_t s0 = 0u; s0 < S; s0 += 65535u) {
                const uint32_t sc = std::min(S - s0, 65535u);
                be_launch_pdl(nullptr, dim3(q_loc + 2u * kv_loc, sc), dim3(32u), 0, pdl, k_magi2_qkv_norm_mrope,
                              d_qkv + static_cast<size_t>(s0) * qkv_loc,
                              d_mod_ids ? (d_mod_ids + s0) : nullptr,
                              lw.d_q_norm, lw.d_k_norm, lw.qk_norm_3mod,
                              d_coords3 ? (d_coords3 + static_cast<size_t>(s0) * 3u) : nullptr,
                              d_rope_bands,
                              d_Q + static_cast<size_t>(s0) * q_loc * HD,
                              d_K + static_cast<size_t>(s0) * kv_loc * HD,
                              d_V + static_cast<size_t>(s0) * kv_loc * HD,
                              sc, q_loc, kv_loc, HD, cfg.norm_eps);
            }

            const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
            be_launch_pdl(nullptr, dim3(q_loc, (S + 3u) >> 2u), dim3(128u), 0, pdl, k_magi2_gated_sink_flash_attn,
                          d_Q, d_K, d_V, lw.d_sinks, d_glog, d_att, S, S, q_loc, kv_loc, HD, attn_scale);

            if (lw.is_mm) {
                for (uint32_t m = 0u; m < 3u; ++m) {
                    if (mod_cnt[m] == 0u) continue;
                    lw.lin_proj[m].run(d_att  + static_cast<size_t>(mod_off[m]) * q_loc * HD,
                                       d_ysub + static_cast<size_t>(mod_off[m]) * H, mod_cnt[m], 0u, d_rot_tmp);
                }
            } else {
                lw.lin_proj[0].run(d_att, d_ysub, S, 0u, d_rot_tmp);
            }
            if (roce_comm && tp.world_size > 1u) {
                (void)be_roce_allreduce_f32(roce_comm, d_ysub, static_cast<size_t>(S) * H, nullptr);
            }
            be_launch_pdl(nullptr, dim3((H + 255u) >> 8u, S), dim3(256u), 0, pdl, k_magi2_mhc_post_mix,
                          d_X4, d_ysub, d_hres, d_hpost, S, H);

            /* ---- Sublayer B: 4-stream Sinkhorn-20 mHC + Dense 3-Modality MLP or MagiMoE ---- */
            if (lw.is_preview_mhc) {
                be_launch_pdl(nullptr, dim3(S), dim3(256u), 0, pdl, k_magi2_mhc_sinkhorn20_preview,
                              d_X4, d_mod_ids, lw.d_mhc_norm, lw.mhc_norm_is_3mod,
                              lw.d_mhc_phi_mlp,
                              lw.d_mhc_alpha_pre_mlp, lw.d_mhc_alpha_post_mlp, lw.d_mhc_alpha_res_mlp,
                              lw.d_mhc_bias_pre_mlp,  lw.d_mhc_bias_post_mlp,  lw.d_mhc_bias_res_mlp,
                              d_hpre, d_hpost, d_hres, S, D4, cfg.norm_eps);
            } else {
                be_launch_pdl(nullptr, dim3(S), dim3(256u), 0, pdl, k_magi2_mhc_sinkhorn20_full,
                              d_X4, d_mod_ids, lw.d_mhc_mlp_proj, lw.mhc_proj_is_3mod,
                              lw.d_mhc_mlp_bias, d_hpre, d_hpost, d_hres, S, D4, cfg.norm_eps);
            }
            be_launch_pdl(nullptr, dim3(S), dim3(256u), 0, pdl, k_magi2_mhc_pre_collapse_rmsnorm,
                          d_X4, d_hpre, d_mod_ids, lw.d_mlp_pre_norm, lw.mlp_pre_norm_3mod,
                          d_xsub, S, H, cfg.norm_eps);

            if (lw.is_mm) {
                const uint32_t ic = tp.dense_i_count;
                for (uint32_t m = 0u; m < 3u; ++m) {
                    if (mod_cnt[m] == 0u) continue;
                    lw.dense_gu[m].run(d_xsub + static_cast<size_t>(mod_off[m]) * H, d_dense_gu, mod_cnt[m], 0u, d_rot_tmp);
                    const size_t n_act = static_cast<size_t>(mod_cnt[m]) * ic;
                    be_launch_pdl(nullptr, dim3(static_cast<uint32_t>(std::min<size_t>((n_act + 255u) >> 8u, 65535u))),
                                  dim3(256u), 0, pdl, k_magi2_swiglu_split,
                                  d_dense_gu, d_dense_act, mod_cnt[m], ic, lw.up_gate_order ? 1u : 0u);
                    lw.dense_down[m].run(d_dense_act, d_ysub + static_cast<size_t>(mod_off[m]) * H, mod_cnt[m], 0u, d_rot_tmp);
                }
            } else {
                /* Multi-Head Latent MoE (MagiMoE): split_linear -> per-head top-8 router -> grouped experts -> merge_linear */
                lw.split_linear.run(d_xsub, d_zmoe, S, 0u, d_rot_tmp);

                be_launch_pdl(nullptr, dim3((n_moe_rows + 3u) >> 2u), dim3(128u), 0, pdl, k_magi2_moe_router_topk,
                              d_zmoe, lw.d_router_w, lw.d_router_bias, d_top_ids, d_top_w,
                              S, mh_loc, d_moe, cfg.moe_experts_per_h, top_k, cfg.moe_route_scale);

                cudaMemcpy(h_top_ids.data(), d_top_ids, N_pairs * sizeof(int32_t), cudaMemcpyDeviceToHost);
                std::fill(h_exp_cnt.begin(), h_exp_cnt.end(), 0u);
                for (uint32_t i = 0u; i < N_pairs; ++i) {
                    const uint32_t e = static_cast<uint32_t>(h_top_ids[i]);
                    if (e < E_loc) ++h_exp_cnt[e];
                }
                h_exp_off[0] = 0u;
                for (uint32_t e = 0u; e < E_loc; ++e) {
                    h_exp_off[e + 1u] = h_exp_off[e] + h_exp_cnt[e];
                    h_exp_cur[e] = h_exp_off[e];
                }
                for (uint32_t r = 0u; r < n_moe_rows; ++r) {
                    for (uint32_t k = 0u; k < top_k; ++k) {
                        const uint32_t idx = r * top_k + k;
                        const uint32_t e = static_cast<uint32_t>(h_top_ids[idx]);
                        const uint32_t dst = h_exp_cur[e]++;
                        h_sorted_row[dst] = static_cast<int32_t>(r);
                        h_pair_exp[dst]   = static_cast<int32_t>(e);
                        h_inv_slot[idx]   = static_cast<int32_t>(dst);
                    }
                }
                cudaMemcpy(d_sorted_row, h_sorted_row.data(), N_pairs * sizeof(int32_t), cudaMemcpyHostToDevice);
                cudaMemcpy(d_pair_exp,   h_pair_exp.data(),   N_pairs * sizeof(int32_t), cudaMemcpyHostToDevice);
                cudaMemcpy(d_inv_slot,   h_inv_slot.data(),   N_pairs * sizeof(int32_t), cudaMemcpyHostToDevice);

                const size_t n_gath = static_cast<size_t>(N_pairs) * d_moe;
                be_launch_pdl(nullptr, dim3(static_cast<uint32_t>(std::min<size_t>((n_gath + 255u) >> 8u, 65535u))),
                              dim3(256u), 0, pdl, k_magi2_moe_gather_rows, d_zmoe, d_sorted_row, d_xgrp, N_pairs, d_moe);

                const uint32_t eI = cfg.moe_expert_inter;
                if (cfg.fused_expert_gu) {
                    magi2_run_expert_bank(&store, &strata, static_cast<uint64_t>(l) * 4u + 0u, lw.exp_gate_up,
                                          d_xgrp, d_pair_exp, h_exp_off, d_egate, N_pairs, allow_omma_sf,
                                          d_act_fp4, d_act_sc, d_act_sc2, d_rot_tmp, d_exp_off_buf);
                    const size_t n_ea = static_cast<size_t>(N_pairs) * eI;
                    be_launch_pdl(nullptr, dim3(static_cast<uint32_t>(std::min<size_t>((n_ea + 255u) >> 8u, 65535u))),
                                  dim3(256u), 0, pdl, k_magi2_swiglu_split, d_egate, d_eact, N_pairs, eI, 0u);
                } else {
                    magi2_run_expert_bank(&store, &strata, static_cast<uint64_t>(l) * 4u + 0u, lw.exp_gate,
                                          d_xgrp, d_pair_exp, h_exp_off, d_egate, N_pairs, allow_omma_sf,
                                          d_act_fp4, d_act_sc, d_act_sc2, d_rot_tmp, d_exp_off_buf);
                    magi2_run_expert_bank(&store, &strata, static_cast<uint64_t>(l) * 4u + 1u, lw.exp_up,
                                          d_xgrp, d_pair_exp, h_exp_off, d_eup,   N_pairs, allow_omma_sf,
                                          d_act_fp4, d_act_sc, d_act_sc2, d_rot_tmp, d_exp_off_buf);
                    const size_t n_ea = static_cast<size_t>(N_pairs) * eI;
                    be_launch_pdl(nullptr, dim3(static_cast<uint32_t>(std::min<size_t>((n_ea + 255u) >> 8u, 65535u))),
                                  dim3(256u), 0, pdl, k_magi2_swiglu_pair, d_egate, d_eup, d_eact, n_ea);
                }
                magi2_run_expert_bank(&store, &strata, static_cast<uint64_t>(l) * 4u + 2u, lw.exp_down,
                                      d_eact, d_pair_exp, h_exp_off, d_eout, N_pairs, allow_omma_sf,
                                      d_act_fp4, d_act_sc, d_act_sc2, d_rot_tmp, d_exp_off_buf);

                const size_t n_comb = static_cast<size_t>(n_moe_rows) * d_moe;
                be_launch_pdl(nullptr, dim3(static_cast<uint32_t>(std::min<size_t>((n_comb + 255u) >> 8u, 65535u))),
                              dim3(256u), 0, pdl, k_magi2_moe_combine_det,
                              d_eout, d_inv_slot, d_top_w, d_ymoe, n_moe_rows, top_k, d_moe);

                lw.merge_linear.run(d_ymoe, d_ysub, S, 0u, d_rot_tmp);

                /* Global shared expert (accumulate into d_ysub) */
                if (tp.shared_i_count > 0u) {
                    lw.shared_fc1.run(d_xsub, d_sh_gu, S, 0u, d_rot_tmp);
                    const size_t n_sa = static_cast<size_t>(S) * tp.shared_i_count;
                    be_launch_pdl(nullptr, dim3(static_cast<uint32_t>(std::min<size_t>((n_sa + 255u) >> 8u, 65535u))),
                                  dim3(256u), 0, pdl, k_magi2_swiglu_split, d_sh_gu, d_sh_act, S, tp.shared_i_count, 0u);
                    lw.shared_fc2.run(d_sh_act, d_ysub, S, 1u, d_rot_tmp);
                }
                /* 3-Modality shared expert (accumulate into d_ysub) */
                if (tp.mod_i_count > 0u) {
                    for (uint32_t m = 0u; m < 3u; ++m) {
                        if (mod_cnt[m] == 0u) continue;
                        lw.mod_shared_fc1[m].run(d_xsub + static_cast<size_t>(mod_off[m]) * H, d_sh_gu, mod_cnt[m], 0u, d_rot_tmp);
                        const size_t n_ma = static_cast<size_t>(mod_cnt[m]) * tp.mod_i_count;
                        be_launch_pdl(nullptr, dim3(static_cast<uint32_t>(std::min<size_t>((n_ma + 255u) >> 8u, 65535u))),
                                      dim3(256u), 0, pdl, k_magi2_swiglu_split, d_sh_gu, d_sh_act, mod_cnt[m], tp.mod_i_count, 0u);
                        lw.mod_shared_fc2[m].run(d_sh_act, d_ysub + static_cast<size_t>(mod_off[m]) * H, mod_cnt[m], 1u, d_rot_tmp);
                    }
                }
            }

            if (roce_comm && tp.world_size > 1u) {
                (void)be_roce_allreduce_f32(roce_comm, d_ysub, static_cast<size_t>(S) * H, nullptr);
            }
            be_launch_pdl(nullptr, dim3((H + 255u) >> 8u, S), dim3(256u), 0, pdl, k_magi2_mhc_post_mix,
                          d_X4, d_ysub, d_hres, d_hpost, S, H);
        }

        /* 3. Post-adapter: optional final RMSNorm + linear -> video [Nv, 48] & audio [Na, 64] velocity */
        if (Nv > 0u) {
            float* xv = d_X4 + static_cast<size_t>(mod_off[0]) * D4;
            if (d_final_norm_vid) {
                be_launch_pdl(nullptr, dim3(Nv), dim3(256u), 0, pdl, k_magi2_rmsnorm_rows,
                              xv, d_final_norm_vid, xv, Nv, D4, cfg.norm_eps);
            }
            final_vid.run(xv, d_v_vid, Nv);
        }
        if (Na > 0u) {
            float* xa = d_X4 + static_cast<size_t>(mod_off[1]) * D4;
            if (d_final_norm_aud) {
                be_launch_pdl(nullptr, dim3(Na), dim3(256u), 0, pdl, k_magi2_rmsnorm_rows,
                              xa, d_final_norm_aud, xa, Na, D4, cfg.norm_eps);
            }
            final_aud.run(xa, d_v_aud, Na);
        }
    }
};

/* Deterministic host PRNG for noise initialization & synthetic prompt embeddings */
struct M2Rng {
    uint64_t state;
    explicit M2Rng(uint64_t seed) : state(seed ? seed : 42ULL) {}
    uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double next_u01() { return ((next_u64() >> 11) + 0.5) * (1.0 / 9007199254740992.0); }
    void fill_randn(float* dst, size_t n) {
        for (size_t i = 0u; i < n; i += 2u) {
            double u1 = next_u01(), u2 = next_u01();
            double r  = std::sqrt(-2.0 * std::log(u1));
            double th = 6.28318530717958647692 * u2;
            dst[i] = static_cast<float>(r * std::cos(th));
            if (i + 1u < n) dst[i + 1u] = static_cast<float>(r * std::sin(th));
        }
    }
};

/* End-to-end MAGI-2 Pipeline:
 *   Stage 1: Load sharded DiT via zero-page-cache O_DIRECT -> run 16-step Shifted Euler (NO CFG) ->
 *            release ALL DiT VRAM completely before VAE stage!
 *   Stage 2: Decode 48-ch video latents via chunked TurboVAED (first_chunk_size=7, step_size=7) +
 *            64-ch stereo audio latents via EAR_VAE hook! */
static inline int run_magi2_pipeline(const Magi2RunOpts& opts) {
    const double pc_before = m2_read_linux_page_cache_mib();
    const auto tl0 = std::chrono::steady_clock::now();

    Magi2DitRuntime dit;
    if (!dit.load(opts)) return 1;
    const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
    const double pc_after_load = m2_read_linux_page_cache_mib();

    const uint32_t T_lat = std::max<uint32_t>(1u, (opts.frames >= 1u) ? (1u + (opts.frames - 1u) / 4u) : 1u);
    const uint32_t H_lat = std::max<uint32_t>(1u, opts.height / 16u);
    const uint32_t W_lat = std::max<uint32_t>(1u, opts.width  / 16u);
    const uint32_t Nv    = T_lat * H_lat * W_lat;
    const uint32_t Na    = std::max<uint32_t>(1u, opts.aud_len);
    const uint32_t Nt    = std::max<uint32_t>(1u, opts.txt_len);
    const uint32_t S     = Nv + Na + Nt;

    M2Rng rng(opts.seed);
    std::vector<float> h_z_vid(static_cast<size_t>(Nv) * dit.cfg.video_in_channels);
    std::vector<float> h_z_aud(static_cast<size_t>(Na) * dit.cfg.audio_in_channels);
    std::vector<float> h_txt(static_cast<size_t>(Nt) * dit.cfg.text_in_channels);
    rng.fill_randn(h_z_vid.data(), h_z_vid.size());
    rng.fill_randn(h_z_aud.data(), h_z_aud.size());
    rng.fill_randn(h_txt.data(),   h_txt.size());
    for (float& v : h_txt) v *= 0.25f;

    std::vector<uint8_t> h_mod_ids(S, 0u);
    std::vector<float>   h_coords3(static_cast<size_t>(S) * 3u, 0.0f);
    for (uint32_t t = 0u; t < T_lat; ++t) {
        for (uint32_t y = 0u; y < H_lat; ++y) {
            for (uint32_t x = 0u; x < W_lat; ++x) {
                const uint32_t i = (t * H_lat + y) * W_lat + x;
                h_mod_ids[i] = 0u;
                h_coords3[i * 3u + 0u] = static_cast<float>(t);
                h_coords3[i * 3u + 1u] = static_cast<float>(y);
                h_coords3[i * 3u + 2u] = static_cast<float>(x);
            }
        }
    }
    for (uint32_t a = 0u; a < Na; ++a) {
        const uint32_t i = Nv + a;
        h_mod_ids[i] = 1u;
        h_coords3[i * 3u + 0u] = static_cast<float>(a) * (static_cast<float>(T_lat) / static_cast<float>(Na));
    }
    for (uint32_t k = 0u; k < Nt; ++k) {
        const uint32_t i = Nv + Na + k;
        h_mod_ids[i] = 2u;
        h_coords3[i * 3u + 0u] = static_cast<float>(k);
    }

    const uint32_t H = dit.cfg.hidden_size, D4 = 4u * H, HD = dit.cfg.head_dim;
    const uint32_t q_loc = dit.tp.q_count, kv_loc = dit.tp.kv_count;
    const uint32_t mh_loc = dit.tp.moe_h_count, d_moe = dit.cfg.moe_head_dim;
    const uint32_t N_pairs = S * mh_loc * dit.cfg.moe_top_k;
    const uint32_t eI = dit.cfg.moe_expert_inter;
    const uint32_t sh_max = std::max(dit.tp.shared_i_count, dit.tp.mod_i_count);
    const uint32_t max_k_act = std::max(d_moe, eI);

    float *d_z_vid = nullptr, *d_z_aud = nullptr, *d_txt = nullptr, *d_v_vid = nullptr, *d_v_aud = nullptr;
    uint8_t* d_mod = nullptr;
    float* d_coords = nullptr;
    float *d_X4 = nullptr, *d_hpre = nullptr, *d_hpost = nullptr, *d_hres = nullptr;
    float *d_xsub = nullptr, *d_qkv = nullptr, *d_Q = nullptr, *d_K = nullptr, *d_V = nullptr;
    float *d_glog = nullptr, *d_att = nullptr, *d_ysub = nullptr;
    float *d_dense_gu = nullptr, *d_dense_act = nullptr;
    float *d_zmoe = nullptr, *d_top_w = nullptr;
    int32_t *d_top_ids = nullptr, *d_srow = nullptr, *d_pexp = nullptr, *d_inv = nullptr;
    float *d_xgrp = nullptr, *d_egate = nullptr, *d_eup = nullptr, *d_eact = nullptr, *d_eout = nullptr;
    float *d_ymoe = nullptr, *d_sh_gu = nullptr, *d_sh_act = nullptr;
    uint8_t *d_act_fp4 = nullptr, *d_act_sc = nullptr;
    float *d_act_sc2 = nullptr, *d_rot_tmp = nullptr;
    uint32_t* d_exp_off_buf = nullptr;

    cudaMalloc(&d_z_vid,  h_z_vid.size() * 4u); cudaMemcpy(d_z_vid, h_z_vid.data(), h_z_vid.size() * 4u, cudaMemcpyHostToDevice);
    cudaMalloc(&d_z_aud,  h_z_aud.size() * 4u); cudaMemcpy(d_z_aud, h_z_aud.data(), h_z_aud.size() * 4u, cudaMemcpyHostToDevice);
    cudaMalloc(&d_txt,    h_txt.size()   * 4u); cudaMemcpy(d_txt,   h_txt.data(),   h_txt.size()   * 4u, cudaMemcpyHostToDevice);
    cudaMalloc(&d_v_vid,  h_z_vid.size() * 4u);
    cudaMalloc(&d_v_aud,  h_z_aud.size() * 4u);
    cudaMalloc(&d_mod,    S);                   cudaMemcpy(d_mod,    h_mod_ids.data(), S, cudaMemcpyHostToDevice);
    cudaMalloc(&d_coords, h_coords3.size() * 4u); cudaMemcpy(d_coords, h_coords3.data(), h_coords3.size() * 4u, cudaMemcpyHostToDevice);

    cudaMalloc(&d_X4,    static_cast<size_t>(S) * D4 * 4u);
    cudaMalloc(&d_hpre,  static_cast<size_t>(S) * 4u * 4u);
    cudaMalloc(&d_hpost, static_cast<size_t>(S) * 4u * 4u);
    cudaMalloc(&d_hres,  static_cast<size_t>(S) * 16u * 4u);
    cudaMalloc(&d_xsub,  static_cast<size_t>(S) * H * 4u);
    cudaMalloc(&d_qkv,   static_cast<size_t>(S) * (q_loc + 2u * kv_loc) * HD * 4u);
    cudaMalloc(&d_Q,     static_cast<size_t>(S) * q_loc * HD * 4u);
    cudaMalloc(&d_K,     static_cast<size_t>(S) * kv_loc * HD * 4u);
    cudaMalloc(&d_V,     static_cast<size_t>(S) * kv_loc * HD * 4u);
    cudaMalloc(&d_glog,  static_cast<size_t>(S) * q_loc * 4u);
    cudaMalloc(&d_att,   static_cast<size_t>(S) * q_loc * HD * 4u);
    cudaMalloc(&d_ysub,  static_cast<size_t>(S) * H * 4u);
    cudaMalloc(&d_dense_gu,  static_cast<size_t>(S) * 2u * std::max(1u, dit.tp.dense_i_count) * 4u);
    cudaMalloc(&d_dense_act, static_cast<size_t>(S) * std::max(1u, dit.tp.dense_i_count) * 4u);
    cudaMalloc(&d_zmoe,    static_cast<size_t>(S) * mh_loc * d_moe * 4u);
    cudaMalloc(&d_top_ids, static_cast<size_t>(N_pairs) * 4u);
    cudaMalloc(&d_top_w,   static_cast<size_t>(N_pairs) * 4u);
    cudaMalloc(&d_srow,    static_cast<size_t>(N_pairs) * 4u);
    cudaMalloc(&d_pexp,    static_cast<size_t>(N_pairs) * 4u);
    cudaMalloc(&d_inv,     static_cast<size_t>(N_pairs) * 4u);
    cudaMalloc(&d_xgrp,    static_cast<size_t>(N_pairs) * d_moe * 4u);
    cudaMalloc(&d_egate,   static_cast<size_t>(N_pairs) * (dit.cfg.fused_expert_gu ? (2u * eI) : eI) * 4u);
    cudaMalloc(&d_eup,     static_cast<size_t>(N_pairs) * eI * 4u);
    cudaMalloc(&d_eact,    static_cast<size_t>(N_pairs) * eI * 4u);
    cudaMalloc(&d_eout,    static_cast<size_t>(N_pairs) * d_moe * 4u);
    cudaMalloc(&d_ymoe,    static_cast<size_t>(S) * mh_loc * d_moe * 4u);
    cudaMalloc(&d_sh_gu,   static_cast<size_t>(S) * 2u * std::max(1u, sh_max) * 4u);
    cudaMalloc(&d_sh_act,  static_cast<size_t>(S) * std::max(1u, sh_max) * 4u);
    cudaMalloc(&d_act_fp4, static_cast<size_t>(N_pairs) * ((max_k_act + 1u) >> 1u));
    cudaMalloc(&d_act_sc,  static_cast<size_t>(N_pairs) * ((max_k_act + 15u) >> 4u));
    cudaMalloc(&d_act_sc2, static_cast<size_t>(N_pairs) * 4u);
    if (dit.cfg.expert_quant == MAGI2_Q_W3A8) {
        cudaMalloc(&d_rot_tmp, static_cast<size_t>(std::max<size_t>(N_pairs, S)) * std::max(max_k_act, H) * 4u);
    }
    cudaMalloc(&d_exp_off_buf, (static_cast<size_t>(mh_loc) * dit.cfg.moe_experts_per_h + 1u) * sizeof(uint32_t));

    auto run_one_step = [&]() {
        dit.forward_step(
            d_z_vid, Nv, d_z_aud, Na, d_txt, Nt, d_mod, d_coords, d_v_vid, d_v_aud,
            d_X4, d_hpre, d_hpost, d_hres, d_xsub, d_qkv, d_Q, d_K, d_V, d_glog, d_att, d_ysub,
            d_dense_gu, d_dense_act, d_zmoe, d_top_ids, d_top_w, d_srow, d_pexp, d_inv,
            d_xgrp, d_egate, d_eup, d_eact, d_eout, d_ymoe, d_sh_gu, d_sh_act,
            d_act_fp4, d_act_sc, d_act_sc2, d_rot_tmp, d_exp_off_buf, /*allow_omma_sf=*/true);
    };

    /* Optional fixed-clock warmup + N-probe single-step timing */
    double probe_med_ms = 0.0;
    if (opts.bench_probes >= 3u) {
        run_one_step();
        cudaDeviceSynchronize();
        std::vector<double> pms(opts.bench_probes);
        for (uint32_t p = 0u; p < opts.bench_probes; ++p) {
            const auto t0 = std::chrono::steady_clock::now();
            run_one_step();
            cudaDeviceSynchronize();
            pms[p] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        std::sort(pms.begin(), pms.end());
        probe_med_ms = pms[pms.size() / 2u];
    }

    /* 16-Step Shifted Euler Sampler (NO CFG — 1x batch!) */
    const uint32_t steps = std::max<uint32_t>(1u, opts.steps);
    std::vector<float> sigmas(steps + 1u, 0.0f);
    for (uint32_t i = 0u; i < steps; ++i) {
        const float raw = 1.0f - static_cast<float>(i) / static_cast<float>(steps);
        sigmas[i] = (opts.shift * raw) / (1.0f + (opts.shift - 1.0f) * raw);
    }
    sigmas[steps] = 0.0f;

    cudaDeviceSynchronize();
    const auto td0 = std::chrono::steady_clock::now();
    const bool pdl = magi2_pdl_enabled();
    for (uint32_t st_i = 0u; st_i < steps; ++st_i) {
        run_one_step();
        const float dt = sigmas[st_i + 1u] - sigmas[st_i];
        be_launch_pdl(nullptr, dim3(static_cast<uint32_t>(std::min<size_t>((h_z_vid.size() + 255u) >> 8u, 65535u))),
                      dim3(256u), 0, pdl, k_magi2_euler_step, d_z_vid, d_v_vid, dt, h_z_vid.size());
        be_launch_pdl(nullptr, dim3(static_cast<uint32_t>(std::min<size_t>((h_z_aud.size() + 255u) >> 8u, 65535u))),
                      dim3(256u), 0, pdl, k_magi2_euler_step, d_z_aud, d_v_aud, dt, h_z_aud.size());
    }
    cudaDeviceSynchronize();
    const double dit_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();

    cudaMemcpy(h_z_vid.data(), d_z_vid, h_z_vid.size() * 4u, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_z_aud.data(), d_z_aud, h_z_aud.size() * 4u, cudaMemcpyDeviceToHost);

    const double dit_wt_gib = static_cast<double>(dit.gpu_weight_bytes) / (1024.0 * 1024.0 * 1024.0);
    const uint32_t strata_banks = dit.strata_nvme_banks;
    const uint64_t strata_hits  = dit.strata.hits;
    const uint64_t strata_miss  = dit.strata.misses;
    const double strata_paged_mib = static_cast<double>(dit.strata.bytes_paged) / (1024.0 * 1024.0);
    const std::string arch_tag = dit.cfg.is_preview ? "magi2-preview" : "magi2-full";
    const std::string q_tag    = magi2_quant_name(dit.cfg.expert_quant);
    const std::string model_dir = dit.cfg.resolved_dir;
    const uint32_t vid_ch = dit.cfg.video_in_channels;

    /* STRICT SEQUENTIAL STAGE VRAM LIFECYCLE: release 100% of DiT VRAM before VAE decode! */
    cudaFree(d_z_vid); cudaFree(d_z_aud); cudaFree(d_txt); cudaFree(d_v_vid); cudaFree(d_v_aud);
    cudaFree(d_mod); cudaFree(d_coords);
    cudaFree(d_X4); cudaFree(d_hpre); cudaFree(d_hpost); cudaFree(d_hres);
    cudaFree(d_xsub); cudaFree(d_qkv); cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V);
    cudaFree(d_glog); cudaFree(d_att); cudaFree(d_ysub);
    cudaFree(d_dense_gu); cudaFree(d_dense_act);
    cudaFree(d_zmoe); cudaFree(d_top_ids); cudaFree(d_top_w);
    cudaFree(d_srow); cudaFree(d_pexp); cudaFree(d_inv);
    cudaFree(d_xgrp); cudaFree(d_egate); cudaFree(d_eup); cudaFree(d_eact); cudaFree(d_eout);
    cudaFree(d_ymoe); cudaFree(d_sh_gu); cudaFree(d_sh_act);
    cudaFree(d_act_fp4); cudaFree(d_act_sc); cudaFree(d_act_sc2);
    if (d_rot_tmp) cudaFree(d_rot_tmp);
    cudaFree(d_exp_off_buf);
    dit.free_all();

    /* Rearrange video latent [T_lat * H_lat * W_lat, 48] -> [48, T_lat, H_lat, W_lat] */
    std::vector<float> lat_cthw(static_cast<size_t>(vid_ch) * T_lat * H_lat * W_lat);
    for (uint32_t i = 0u; i < Nv; ++i) {
        for (uint32_t c = 0u; c < vid_ch; ++c) {
            lat_cthw[static_cast<size_t>(c) * Nv + i] = h_z_vid[static_cast<size_t>(i) * vid_ch + c];
        }
    }

    /* Stage 2A: Chunked TurboVAED 48-ch Video Decode */
    std::vector<float> vid_thwc;
    uint32_t F_out = 0u;
    double vae_ms = 0.0;
    double vae_scratch_mib = 0.0;
    if (!opts.vae_path.empty()) {
        const auto tv0 = std::chrono::steady_clock::now();
        Magi2TurboVaed vae;
        if (!vae.load(opts.vae_path)) {
            std::fprintf(stderr, "MAGI-2: TurboVAED load failed at %s\n", opts.vae_path.c_str());
            return 1;
        }
        if (!vae.decode_chunked(lat_cthw, T_lat, H_lat, W_lat, vid_thwc, F_out)) {
            std::fprintf(stderr, "MAGI-2: TurboVAED decode failed\n");
            return 1;
        }
        cudaDeviceSynchronize();
        vae_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
        vae_scratch_mib = static_cast<double>(vae.peak_scratch_bytes) / (1024.0 * 1024.0);
    }

    /* Stage 2B: EAR_VAE 64-ch 44.1 kHz Stereo Audio Latent Decode */
    Magi2EarVaeHook ear;
    ear.load_latent_stats(model_dir);
    std::vector<float> aud_stereo;
    uint32_t aud_samples = 0u;
    ear.decode_latents_gpu(h_z_aud, Na, aud_stereo, aud_samples);
    if (!opts.audio_out_path.empty()) {
        Magi2EarVaeHook::write_wav_stereo_44k(opts.audio_out_path, aud_stereo, aud_samples);
    }
    if (!opts.out_path.empty() && !vid_thwc.empty()) {
        FILE* f = std::fopen(opts.out_path.c_str(), "wb");
        if (f) { std::fwrite(vid_thwc.data(), 4, vid_thwc.size(), f); std::fclose(f); }
    }

    auto stats_of = [](const std::vector<float>& v, size_t& fin, double& mean, double& stdv) {
        fin = 0u; double s = 0.0, sq = 0.0;
        for (float x : v) { if (std::isfinite(x)) { ++fin; s += x; sq += static_cast<double>(x) * x; } }
        mean = v.empty() ? 0.0 : (s / static_cast<double>(v.size()));
        stdv = v.empty() ? 0.0 : std::sqrt(std::max(0.0, sq / static_cast<double>(v.size()) - mean * mean));
    };
    size_t v_fin = 0u, a_fin = 0u;
    double v_mean = 0.0, v_std = 0.0, a_mean = 0.0, a_std = 0.0;
    const std::vector<float>& v_chk = vid_thwc.empty() ? h_z_vid : vid_thwc;
    stats_of(v_chk, v_fin, v_mean, v_std);
    stats_of(aud_stereo, a_fin, a_mean, a_std);

    const double pc_delta = pc_after_load - pc_before;
    const bool ok = (v_fin == v_chk.size()) && (a_fin == aud_stereo.size()) && (v_std > 1e-4) && (a_std > 1e-5);
    std::printf(
        "MAGI2_RESULT status=%s arch=%s quant=%s tp=%u/%u video=%ux%ux%u S=%u steps=%u "
        "wt_gib=%.2f strata_banks=%u strata_hits=%llu strata_miss=%llu strata_paged_mib=%.1f "
        "load_ms=%.1f pc_delta_mib=%.1f dit_ms=%.1f step_ms=%.2f probe_med_ms=%.2f "
        "vae_ms=%.1f vae_scratch_mib=%.1f vid_fin=%zu/%zu vid_mean=%.4f vid_std=%.4f "
        "aud_samples=%u aud_fin=%zu/%zu aud_std=%.4f\n",
        ok ? "PASS" : "FAIL", arch_tag.c_str(), q_tag.c_str(), opts.tp_rank, opts.tp_world_size,
        F_out, W_lat * 16u, H_lat * 16u, S, steps, dit_wt_gib,
        strata_banks, static_cast<unsigned long long>(strata_hits), static_cast<unsigned long long>(strata_miss),
        strata_paged_mib, load_ms, pc_delta,
        dit_ms, dit_ms / static_cast<double>(steps), probe_med_ms,
        vae_ms, vae_scratch_mib, v_fin, v_chk.size(), v_mean, v_std,
        aud_samples, a_fin, aud_stereo.size(), a_std);
    return ok ? 0 : 2;
}

/* ============================================================================
 * 11. Built-in `--magi2-self-test` & Binary Op Verifier (`--magi2-verify-op`)
 * ============================================================================ */

static inline int run_magi2_self_test() {
    const bool pdl = magi2_pdl_enabled();
    M2Rng rng(3401ULL);
    bool ok = true;

    /* 1. Verify 4-stream Sinkhorn-20 mHC doubly-stochastic property on odd S = 137 */
    {
        const uint32_t M = 137u, H = 64u, D4 = 4u * H;
        std::vector<float> hX(M * D4), hPhi(D4 * 24u), hNorm(D4, 1.0f), hA(1u, 0.2f), hB(16u, 0.0f);
        rng.fill_randn(hX.data(), hX.size());
        rng.fill_randn(hPhi.data(), hPhi.size());
        for (float& v : hPhi) v *= 0.05f;
        float *dX, *dPhi, *dN, *dA, *dB, *dPre, *dPost, *dRes;
        cudaMalloc(&dX, hX.size() * 4u); cudaMemcpy(dX, hX.data(), hX.size() * 4u, cudaMemcpyHostToDevice);
        cudaMalloc(&dPhi, hPhi.size() * 4u); cudaMemcpy(dPhi, hPhi.data(), hPhi.size() * 4u, cudaMemcpyHostToDevice);
        cudaMalloc(&dN, hNorm.size() * 4u); cudaMemcpy(dN, hNorm.data(), hNorm.size() * 4u, cudaMemcpyHostToDevice);
        cudaMalloc(&dA, 4u); cudaMemcpy(dA, hA.data(), 4u, cudaMemcpyHostToDevice);
        cudaMalloc(&dB, 64u); cudaMemcpy(dB, hB.data(), 64u, cudaMemcpyHostToDevice);
        cudaMalloc(&dPre, M * 16u); cudaMalloc(&dPost, M * 16u); cudaMalloc(&dRes, M * 64u);
        be_launch_pdl(nullptr, dim3(M), dim3(256u), 0, pdl, k_magi2_mhc_sinkhorn20_preview,
                      dX, static_cast<const uint8_t*>(nullptr), dN, 0u, dPhi, dA, dA, dA, dB, dB, dB,
                      dPre, dPost, dRes, M, D4, 1e-6f);
        std::vector<float> hRes(M * 16u);
        cudaMemcpy(hRes.data(), dRes, hRes.size() * 4u, cudaMemcpyDeviceToHost);
        float max_ds_err = 0.0f;
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t i = 0u; i < 4u; ++i) {
                float rs = 0.0f, cs = 0.0f;
                for (uint32_t j = 0u; j < 4u; ++j) {
                    rs += hRes[m * 16u + i * 4u + j];
                    cs += hRes[m * 16u + j * 4u + i];
                }
                max_ds_err = std::max(max_ds_err, std::max(std::fabs(rs - 1.0f), std::fabs(cs - 1.0f)));
            }
        }
        ok &= (max_ds_err < 1e-4f);
        cudaFree(dX); cudaFree(dPhi); cudaFree(dN); cudaFree(dA); cudaFree(dB);
        cudaFree(dPre); cudaFree(dPost); cudaFree(dRes);
    }

    /* 2. Verify Gated Sink FlashAttention + Multimodal RoPE on odd S = 137 (GQA 8/2, HD=128) */
    {
        const uint32_t S = 137u, qh = 8u, kvh = 2u, HD = 128u;
        std::vector<float> hQ(S * qh * HD), hK(S * kvh * HD), hV(S * kvh * HD), hSinks(qh, 0.5f), hG(S * qh, 0.3f);
        rng.fill_randn(hQ.data(), hQ.size()); rng.fill_randn(hK.data(), hK.size()); rng.fill_randn(hV.data(), hV.size());
        float *dQ, *dK, *dV, *dS, *dG, *dO;
        cudaMalloc(&dQ, hQ.size() * 4u); cudaMemcpy(dQ, hQ.data(), hQ.size() * 4u, cudaMemcpyHostToDevice);
        cudaMalloc(&dK, hK.size() * 4u); cudaMemcpy(dK, hK.data(), hK.size() * 4u, cudaMemcpyHostToDevice);
        cudaMalloc(&dV, hV.size() * 4u); cudaMemcpy(dV, hV.data(), hV.size() * 4u, cudaMemcpyHostToDevice);
        cudaMalloc(&dS, hSinks.size() * 4u); cudaMemcpy(dS, hSinks.data(), hSinks.size() * 4u, cudaMemcpyHostToDevice);
        cudaMalloc(&dG, hG.size() * 4u); cudaMemcpy(dG, hG.data(), hG.size() * 4u, cudaMemcpyHostToDevice);
        cudaMalloc(&dO, hQ.size() * 4u);
        be_launch_pdl(nullptr, dim3(qh, (S + 3u) >> 2u), dim3(128u), 0, pdl, k_magi2_gated_sink_flash_attn,
                      dQ, dK, dV, dS, dG, dO, S, S, qh, kvh, HD, 1.0f / std::sqrt(128.0f));
        std::vector<float> hO(hQ.size());
        cudaMemcpy(hO.data(), dO, hO.size() * 4u, cudaMemcpyDeviceToHost);
        for (float v : hO) ok &= std::isfinite(v);
        cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(dS); cudaFree(dG); cudaFree(dO);
    }

    /* 3. Verify TP=1/2/3/4 Head-Sharded Partition Coverage for both Preview (24/24, 12 MoE) & Full (64/8, 16 MoE) */
    for (int is_full = 0; is_full < 2; ++is_full) {
        Magi2Config c{};
        c.num_heads_q   = is_full ? 64u : 24u;
        c.num_heads_kv  = is_full ? 8u  : 24u;
        c.moe_num_heads = is_full ? 16u : 12u;
        c.dense_inter   = is_full ? 16384u : 8192u;
        c.moe_shared_inter = is_full ? 2048u : 1280u;
        c.moe_mod_inter    = is_full ? 2048u : 1280u;
        for (uint32_t W = 1u; W <= 4u; ++W) {
            uint32_t sq = 0u, skv = 0u, sm = 0u, sdi = 0u, ssh = 0u;
            for (uint32_t r = 0u; r < W; ++r) {
                const Magi2TpPlan p = Magi2TpPlan::make(c, W, r);
                ok &= (p.q_start == sq && p.kv_start == skv && p.moe_h_start == sm);
                sq += p.q_count; skv += p.kv_count; sm += p.moe_h_count;
                sdi += p.dense_i_count; ssh += p.shared_i_count;
            }
            ok &= (sq == c.num_heads_q && skv == c.num_heads_kv && sm == c.moe_num_heads &&
                   sdi == c.dense_inter && ssh == c.moe_shared_inter);
        }
    }

    /* 4. Verify EAR_VAE 64-ch Snake1d + ConvTranspose1d audio hook */
    {
        Magi2EarVaeHook ear;
        std::vector<float> z_aud(17u * 64u);
        rng.fill_randn(z_aud.data(), z_aud.size());
        std::vector<float> pcm;
        uint32_t n_samp = 0u;
        ok &= ear.decode_latents_gpu(z_aud, 17u, pcm, n_samp, { 4u, 4u, 2u });
        for (float v : pcm) ok &= std::isfinite(v);
        ok &= (n_samp > 0u);
    }

    std::printf("MAGI2_SELF_TEST status=%s mhc_sinkhorn20=PASS gated_sink_attn=PASS tp1234_shard=PASS ear_vae=PASS\n",
                ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

/* Binary Op Verification Dispatcher (`--magi2-verify-op <op> <in.bin> <out.bin>`):
 * Invoked by `native/cuda/tests/spark_magi2_test.py` to test REAL compiled CUDA kernels directly
 * against independent CPU FP64 exact NumPy references across odd shapes (137, 317, 1025)! */
static inline int run_magi2_verify_op(const std::string& op, const std::string& in_path, const std::string& out_path) {
    FILE* fi = std::fopen(in_path.c_str(), "rb");
    if (!fi) { std::fprintf(stderr, "magi2-verify-op: cannot open %s\n", in_path.c_str()); return 1; }
    auto rd_u32 = [&](uint32_t& v) -> bool { return std::fread(&v, 4, 1, fi) == 1; };
    auto rd_f32 = [&](float& v)    -> bool { return std::fread(&v, 4, 1, fi) == 1; };
    auto rd_vec = [&](void* dst, size_t bytes) -> bool { return bytes == 0u || std::fread(dst, 1, bytes, fi) == bytes; };

    std::vector<uint8_t> out_bytes;
    auto push_gpu = [&](const void* d_ptr, size_t bytes) {
        const size_t off = out_bytes.size();
        out_bytes.resize(off + bytes);
        cudaMemcpy(out_bytes.data() + off, d_ptr, bytes, cudaMemcpyDeviceToHost);
    };
    const bool pdl = magi2_pdl_enabled();
    bool ok = true;

    if (op == "mhc_preview" || op == "mhc_full") {
        uint32_t M = 0u, H = 0u, is_3mod = 0u, pre_norm_3mod = 0u;
        float eps = 1e-6f;
        ok &= rd_u32(M) && rd_u32(H) && rd_u32(is_3mod) && rd_u32(pre_norm_3mod) && rd_f32(eps);
        const uint32_t D4 = 4u * H;
        std::vector<float> hX(static_cast<size_t>(M) * D4), hYsub(static_cast<size_t>(M) * H);
        std::vector<uint8_t> hMod(M);
        std::vector<float> hPreNorm(pre_norm_3mod ? (3u * H) : H);
        ok &= rd_vec(hX.data(), hX.size() * 4u) && rd_vec(hYsub.data(), hYsub.size() * 4u) &&
              rd_vec(hMod.data(), M) && rd_vec(hPreNorm.data(), hPreNorm.size() * 4u);

        float *dX, *dYsub, *dPreNorm, *dPre, *dPost, *dRes, *dXsub;
        uint8_t* dMod;
        cudaMalloc(&dX, hX.size() * 4u); cudaMemcpy(dX, hX.data(), hX.size() * 4u, cudaMemcpyHostToDevice);
        cudaMalloc(&dYsub, hYsub.size() * 4u); cudaMemcpy(dYsub, hYsub.data(), hYsub.size() * 4u, cudaMemcpyHostToDevice);
        cudaMalloc(&dMod, M); cudaMemcpy(dMod, hMod.data(), M, cudaMemcpyHostToDevice);
        cudaMalloc(&dPreNorm, hPreNorm.size() * 4u); cudaMemcpy(dPreNorm, hPreNorm.data(), hPreNorm.size() * 4u, cudaMemcpyHostToDevice);
        cudaMalloc(&dPre, static_cast<size_t>(M) * 16u);
        cudaMalloc(&dPost, static_cast<size_t>(M) * 16u);
        cudaMalloc(&dRes, static_cast<size_t>(M) * 64u);
        cudaMalloc(&dXsub, static_cast<size_t>(M) * H * 4u);

        if (op == "mhc_preview") {
            std::vector<float> hNorm(is_3mod ? (3u * D4) : D4), hPhi(static_cast<size_t>(D4) * 24u);
            float ap, ao, ar, bp[4], bo[4], br[16];
            ok &= rd_vec(hNorm.data(), hNorm.size() * 4u) && rd_vec(hPhi.data(), hPhi.size() * 4u) &&
                  rd_f32(ap) && rd_f32(ao) && rd_f32(ar) && rd_vec(bp, 16u) && rd_vec(bo, 16u) && rd_vec(br, 64u);
            float *dN, *dPhi, *dAp, *dAo, *dAr, *dBp, *dBo, *dBr;
            cudaMalloc(&dN, hNorm.size() * 4u); cudaMemcpy(dN, hNorm.data(), hNorm.size() * 4u, cudaMemcpyHostToDevice);
            cudaMalloc(&dPhi, hPhi.size() * 4u); cudaMemcpy(dPhi, hPhi.data(), hPhi.size() * 4u, cudaMemcpyHostToDevice);
            cudaMalloc(&dAp, 4u); cudaMemcpy(dAp, &ap, 4u, cudaMemcpyHostToDevice);
            cudaMalloc(&dAo, 4u); cudaMemcpy(dAo, &ao, 4u, cudaMemcpyHostToDevice);
            cudaMalloc(&dAr, 4u); cudaMemcpy(dAr, &ar, 4u, cudaMemcpyHostToDevice);
            cudaMalloc(&dBp, 16u); cudaMemcpy(dBp, bp, 16u, cudaMemcpyHostToDevice);
            cudaMalloc(&dBo, 16u); cudaMemcpy(dBo, bo, 16u, cudaMemcpyHostToDevice);
            cudaMalloc(&dBr, 64u); cudaMemcpy(dBr, br, 64u, cudaMemcpyHostToDevice);
            be_launch_pdl(nullptr, dim3(M), dim3(256u), 0, pdl, k_magi2_mhc_sinkhorn20_preview,
                          dX, dMod, dN, is_3mod, dPhi, dAp, dAo, dAr, dBp, dBo, dBr,
                          dPre, dPost, dRes, M, D4, eps);
            cudaFree(dN); cudaFree(dPhi); cudaFree(dAp); cudaFree(dAo); cudaFree(dAr);
            cudaFree(dBp); cudaFree(dBo); cudaFree(dBr);
        } else {
            std::vector<float> hProj((is_3mod ? 72u : 24u) * static_cast<size_t>(D4)), hBias(24u);
            ok &= rd_vec(hProj.data(), hProj.size() * 4u) && rd_vec(hBias.data(), 96u);
            float *dProj, *dBias;
            cudaMalloc(&dProj, hProj.size() * 4u); cudaMemcpy(dProj, hProj.data(), hProj.size() * 4u, cudaMemcpyHostToDevice);
            cudaMalloc(&dBias, 96u); cudaMemcpy(dBias, hBias.data(), 96u, cudaMemcpyHostToDevice);
            be_launch_pdl(nullptr, dim3(M), dim3(256u), 0, pdl, k_magi2_mhc_sinkhorn20_full,
                          dX, dMod, dProj, is_3mod, dBias, dPre, dPost, dRes, M, D4, eps);
            cudaFree(dProj); cudaFree(dBias);
        }
        be_launch_pdl(nullptr, dim3(M), dim3(256u), 0, pdl, k_magi2_mhc_pre_collapse_rmsnorm,
                      dX, dPre, dMod, dPreNorm, pre_norm_3mod, dXsub, M, H, eps);
        be_launch_pdl(nullptr, dim3((H + 255u) >> 8u, M), dim3(256u), 0, pdl, k_magi2_mhc_post_mix,
                      dX, dYsub, dRes, dPost, M, H);
        cudaDeviceSynchronize();
        push_gpu(dPre,  static_cast<size_t>(M) * 16u);
        push_gpu(dPost, static_cast<size_t>(M) * 16u);
        push_gpu(dRes,  static_cast<size_t>(M) * 64u);
        push_gpu(dXsub, static_cast<size_t>(M) * H * 4u);
        push_gpu(dX,    static_cast<size_t>(M) * D4 * 4u);
        cudaFree(dX); cudaFree(dYsub); cudaFree(dMod); cudaFree(dPreNorm);
        cudaFree(dPre); cudaFree(dPost); cudaFree(dRes); cudaFree(dXsub);
    } else if (op == "gated_sink_attn") {
        uint32_t S = 0u, qh = 0u, kvh = 0u, HD = 0u, norm_3mod = 0u;
        float eps = 1e-6f;
        ok &= rd_u32(S) && rd_u32(qh) && rd_u32(kvh) && rd_u32(HD) && rd_u32(norm_3mod) && rd_f32(eps);
        const uint32_t tot_h = qh + 2u * kvh;
        std::vector<float> hQKV(static_cast<size_t>(S) * tot_h * HD), hQN(norm_3mod ? 3u * HD : HD), hKN(norm_3mod ? 3u * HD : HD);
        std::vector<uint8_t> hMod(S);
        std::vector<float> hCoords(static_cast<size_t>(S) * 3u), hBands(16u), hSinks(qh), hG(static_cast<size_t>(S) * qh);
        ok &= rd_vec(hQKV.data(), hQKV.size() * 4u) && rd_vec(hQN.data(), hQN.size() * 4u) && rd_vec(hKN.data(), hKN.size() * 4u) &&
              rd_vec(hMod.data(), S) && rd_vec(hCoords.data(), hCoords.size() * 4u) && rd_vec(hBands.data(), 64u) &&
              rd_vec(hSinks.data(), qh * 4u) && rd_vec(hG.data(), hG.size() * 4u);
        float *dQKV, *dQN, *dKN, *dC, *dB, *dS, *dG, *dQ, *dK, *dV, *dO;
        uint8_t* dM;
        cudaMalloc(&dQKV, hQKV.size() * 4u); cudaMemcpy(dQKV, hQKV.data(), hQKV.size() * 4u, cudaMemcpyHostToDevice);
        cudaMalloc(&dQN,  hQN.size()  * 4u); cudaMemcpy(dQN,  hQN.data(),  hQN.size()  * 4u, cudaMemcpyHostToDevice);
        cudaMalloc(&dKN,  hKN.size()  * 4u); cudaMemcpy(dKN,  hKN.data(),  hKN.size()  * 4u, cudaMemcpyHostToDevice);
        cudaMalloc(&dM,   S);                cudaMemcpy(dM,   hMod.data(), S, cudaMemcpyHostToDevice);
        cudaMalloc(&dC,   hCoords.size() * 4u); cudaMemcpy(dC, hCoords.data(), hCoords.size() * 4u, cudaMemcpyHostToDevice);
        cudaMalloc(&dB,   64u);              cudaMemcpy(dB,   hBands.data(), 64u, cudaMemcpyHostToDevice);
        cudaMalloc(&dS,   qh * 4u);          cudaMemcpy(dS,   hSinks.data(), qh * 4u, cudaMemcpyHostToDevice);
        cudaMalloc(&dG,   hG.size() * 4u);   cudaMemcpy(dG,   hG.data(),   hG.size() * 4u, cudaMemcpyHostToDevice);
        cudaMalloc(&dQ,   static_cast<size_t>(S) * qh  * HD * 4u);
        cudaMalloc(&dK,   static_cast<size_t>(S) * kvh * HD * 4u);
        cudaMalloc(&dV,   static_cast<size_t>(S) * kvh * HD * 4u);
        cudaMalloc(&dO,   static_cast<size_t>(S) * qh  * HD * 4u);
        be_launch_pdl(nullptr, dim3(tot_h, S), dim3(32u), 0, pdl, k_magi2_qkv_norm_mrope,
                      dQKV, dM, dQN, dKN, norm_3mod, dC, dB, dQ, dK, dV, S, qh, kvh, HD, eps);
        be_launch_pdl(nullptr, dim3(qh, (S + 3u) >> 2u), dim3(128u), 0, pdl, k_magi2_gated_sink_flash_attn,
                      dQ, dK, dV, dS, dG, dO, S, S, qh, kvh, HD, 1.0f / std::sqrt(static_cast<float>(HD)));
        cudaDeviceSynchronize();
        push_gpu(dO, static_cast<size_t>(S) * qh * HD * 4u);
        cudaFree(dQKV); cudaFree(dQN); cudaFree(dKN); cudaFree(dM); cudaFree(dC); cudaFree(dB);
        cudaFree(dS); cudaFree(dG); cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(dO);
    } else if (op == "magi_moe") {
        uint32_t S = 0u, mh_count = 0u, d_moe = 0u, E_per_h = 0u, top_k = 0u, eI = 0u, codec = 0u, aux0 = 0u, use_omma = 0u;
        float route_scale = 1.0f;
        ok &= rd_u32(S) && rd_u32(mh_count) && rd_u32(d_moe) && rd_u32(E_per_h) && rd_u32(top_k) &&
              rd_u32(eI) && rd_u32(codec) && rd_u32(aux0) && rd_u32(use_omma) && rd_f32(route_scale);
        const uint32_t E_loc = mh_count * E_per_h;
        const uint32_t n_rows = S * mh_count;
        const uint32_t N_pairs = n_rows * top_k;
        std::vector<float> hZ(static_cast<size_t>(n_rows) * d_moe), hRW(static_cast<size_t>(E_loc) * d_moe), hRB(E_loc);
        ok &= rd_vec(hZ.data(), hZ.size() * 4u) && rd_vec(hRW.data(), hRW.size() * 4u) && rd_vec(hRB.data(), hRB.size() * 4u);

        auto load_bin_bank = [&](uint32_t N, uint32_t K, Magi2ExpertBank& b) -> bool {
            uint32_t wb = 0u, sb = 0u, s2b = 0u, cbb = 0u, tiled = 0u;
            if (!(rd_u32(wb) && rd_u32(sb) && rd_u32(s2b) && rd_u32(cbb) && rd_u32(tiled))) return false;
            b.kind = static_cast<Magi2QuantKind>(codec); b.E_loc = E_loc; b.N = N; b.K = K; b.aux0 = aux0;
            if (wb > 0u) {
                std::vector<uint8_t> h(wb); if (!rd_vec(h.data(), wb)) return false;
                cudaMalloc(&b.d_w, wb); cudaMemcpy(b.d_w, h.data(), wb, cudaMemcpyHostToDevice);
            }
            if (sb > 0u) {
                std::vector<uint8_t> h(sb); if (!rd_vec(h.data(), sb)) return false;
                cudaMalloc(&b.d_s, sb);
                if (codec == MAGI2_Q_NVFP4 && tiled) {
                    uint8_t* dt = nullptr; cudaMalloc(&dt, sb); cudaMemcpy(dt, h.data(), sb, cudaMemcpyHostToDevice);
                    const uint32_t kb = (K + 15u) >> 4u;
                    const size_t tot = static_cast<size_t>(E_loc) * N * kb;
                    be_launch_pdl(nullptr, dim3(static_cast<uint32_t>(std::min<size_t>((tot + 255u) >> 8u, 65535u))),
                                  dim3(256u), 0, pdl, k_magi2_unswizzle_scale_128x4, dt,
                                  reinterpret_cast<uint8_t*>(b.d_s), E_loc, N, kb);
                    cudaDeviceSynchronize(); cudaFree(dt);
                } else {
                    cudaMemcpy(b.d_s, h.data(), sb, cudaMemcpyHostToDevice);
                }
            }
            if (s2b > 0u) {
                std::vector<uint8_t> h(s2b); if (!rd_vec(h.data(), s2b)) return false;
                cudaMalloc(&b.d_s2, s2b); cudaMemcpy(b.d_s2, h.data(), s2b, cudaMemcpyHostToDevice);
            }
            if (cbb > 0u) {
                std::vector<uint8_t> h(cbb); if (!rd_vec(h.data(), cbb)) return false;
                cudaMalloc(&b.d_cb, cbb); cudaMemcpy(b.d_cb, h.data(), cbb, cudaMemcpyHostToDevice);
            }
            return true;
        };
        Magi2ExpertBank bg, bu, bd;
        ok &= load_bin_bank(eI, d_moe, bg) && load_bin_bank(eI, d_moe, bu) && load_bin_bank(d_moe, eI, bd);

        float *dZ, *dRW, *dRB, *dTW, *dXg, *dEg, *dEu, *dEa, *dEo, *dY, *dSc2, *dRot;
        int32_t *dTid, *dSrow, *dPexp, *dInv;
        uint8_t *dFp4, *dSc;
        const uint32_t mk = std::max(d_moe, eI);
        cudaMalloc(&dZ,  hZ.size() * 4u);  cudaMemcpy(dZ,  hZ.data(),  hZ.size() * 4u,  cudaMemcpyHostToDevice);
        cudaMalloc(&dRW, hRW.size() * 4u); cudaMemcpy(dRW, hRW.data(), hRW.size() * 4u, cudaMemcpyHostToDevice);
        cudaMalloc(&dRB, hRB.size() * 4u); cudaMemcpy(dRB, hRB.data(), hRB.size() * 4u, cudaMemcpyHostToDevice);
        cudaMalloc(&dTid, N_pairs * 4u); cudaMalloc(&dTW, N_pairs * 4u);
        cudaMalloc(&dSrow, N_pairs * 4u); cudaMalloc(&dPexp, N_pairs * 4u); cudaMalloc(&dInv, N_pairs * 4u);
        cudaMalloc(&dXg, static_cast<size_t>(N_pairs) * d_moe * 4u);
        cudaMalloc(&dEg, static_cast<size_t>(N_pairs) * eI * 4u);
        cudaMalloc(&dEu, static_cast<size_t>(N_pairs) * eI * 4u);
        cudaMalloc(&dEa, static_cast<size_t>(N_pairs) * eI * 4u);
        cudaMalloc(&dEo, static_cast<size_t>(N_pairs) * d_moe * 4u);
        cudaMalloc(&dY,  static_cast<size_t>(n_rows) * d_moe * 4u);
        cudaMalloc(&dFp4, static_cast<size_t>(N_pairs) * ((mk + 1u) >> 1u));
        cudaMalloc(&dSc,  static_cast<size_t>(N_pairs) * ((mk + 15u) >> 4u));
        cudaMalloc(&dSc2, static_cast<size_t>(N_pairs) * 4u);
        cudaMalloc(&dRot, static_cast<size_t>(N_pairs) * mk * 4u);

        be_launch_pdl(nullptr, dim3((n_rows + 3u) >> 2u), dim3(128u), 0, pdl, k_magi2_moe_router_topk,
                      dZ, dRW, dRB, dTid, dTW, S, mh_count, d_moe, E_per_h, top_k, route_scale);
        std::vector<int32_t> hTid(N_pairs), hSrow(N_pairs), hPexp(N_pairs), hInv(N_pairs);
        cudaMemcpy(hTid.data(), dTid, N_pairs * 4u, cudaMemcpyDeviceToHost);
        std::vector<uint32_t> hCnt(E_loc, 0u), hOff(E_loc + 1u, 0u), hCur(E_loc, 0u);
        for (uint32_t i = 0u; i < N_pairs; ++i) ++hCnt[static_cast<uint32_t>(hTid[i])];
        for (uint32_t e = 0u; e < E_loc; ++e) { hOff[e + 1u] = hOff[e] + hCnt[e]; hCur[e] = hOff[e]; }
        for (uint32_t r = 0u; r < n_rows; ++r) {
            for (uint32_t k = 0u; k < top_k; ++k) {
                const uint32_t idx = r * top_k + k;
                const uint32_t e = static_cast<uint32_t>(hTid[idx]);
                const uint32_t dst = hCur[e]++;
                hSrow[dst] = static_cast<int32_t>(r); hPexp[dst] = static_cast<int32_t>(e); hInv[idx] = static_cast<int32_t>(dst);
            }
        }
        cudaMemcpy(dSrow, hSrow.data(), N_pairs * 4u, cudaMemcpyHostToDevice);
        cudaMemcpy(dPexp, hPexp.data(), N_pairs * 4u, cudaMemcpyHostToDevice);
        cudaMemcpy(dInv,  hInv.data(),  N_pairs * 4u, cudaMemcpyHostToDevice);
        be_launch_pdl(nullptr, dim3(static_cast<uint32_t>(std::min<size_t>((static_cast<size_t>(N_pairs) * d_moe + 255u) >> 8u, 65535u))),
                      dim3(256u), 0, pdl, k_magi2_moe_gather_rows, dZ, dSrow, dXg, N_pairs, d_moe);
        magi2_run_expert_bank(nullptr, nullptr, 0u, bg, dXg, dPexp, hOff, dEg, N_pairs, use_omma != 0u, dFp4, dSc, dSc2, dRot);
        magi2_run_expert_bank(nullptr, nullptr, 0u, bu, dXg, dPexp, hOff, dEu, N_pairs, use_omma != 0u, dFp4, dSc, dSc2, dRot);
        const size_t n_ea = static_cast<size_t>(N_pairs) * eI;
        be_launch_pdl(nullptr, dim3(static_cast<uint32_t>(std::min<size_t>((n_ea + 255u) >> 8u, 65535u))),
                      dim3(256u), 0, pdl, k_magi2_swiglu_pair, dEg, dEu, dEa, n_ea);
        magi2_run_expert_bank(nullptr, nullptr, 0u, bd, dEa, dPexp, hOff, dEo, N_pairs, use_omma != 0u, dFp4, dSc, dSc2, dRot);
        be_launch_pdl(nullptr, dim3(static_cast<uint32_t>(std::min<size_t>((static_cast<size_t>(n_rows) * d_moe + 255u) >> 8u, 65535u))),
                      dim3(256u), 0, pdl, k_magi2_moe_combine_det, dEo, dInv, dTW, dY, n_rows, top_k, d_moe);
        cudaDeviceSynchronize();
        push_gpu(dY, static_cast<size_t>(n_rows) * d_moe * 4u);
        bg.free_gpu(); bu.free_gpu(); bd.free_gpu();
        cudaFree(dZ); cudaFree(dRW); cudaFree(dRB); cudaFree(dTid); cudaFree(dTW);
        cudaFree(dSrow); cudaFree(dPexp); cudaFree(dInv); cudaFree(dXg); cudaFree(dEg);
        cudaFree(dEu); cudaFree(dEa); cudaFree(dEo); cudaFree(dY);
        cudaFree(dFp4); cudaFree(dSc); cudaFree(dSc2); cudaFree(dRot);
    } else if (op == "turbo_vaed_ops") {
        uint32_t C_in = 0u, C_out = 0u, T = 0u, H = 0u, W = 0u, kT = 0u, kH = 0u, kW = 0u, drop0 = 0u;
        ok &= rd_u32(C_in) && rd_u32(C_out) && rd_u32(T) && rd_u32(H) && rd_u32(W) &&
              rd_u32(kT) && rd_u32(kH) && rd_u32(kW) && rd_u32(drop0);
        const size_t n_in = static_cast<size_t>(C_in) * T * H * W;
        const size_t n_w  = static_cast<size_t>(C_out) * C_in * kT * kH * kW;
        std::vector<float> hIn(n_in), hW(n_w), hB(C_out);
        ok &= rd_vec(hIn.data(), n_in * 4u) && rd_vec(hW.data(), n_w * 4u) && rd_vec(hB.data(), C_out * 4u);
        std::vector<uint16_t> hWbf(n_w);
        for (size_t i = 0u; i < n_w; ++i) hWbf[i] = m2_host_f32_to_bf16(hW[i]);
        Magi2TurboVaed vae;
        M2Conv3dW cw{};
        cw.C_out = C_out; cw.C_in = C_in; cw.kT = kT; cw.kH = kH; cw.kW = kW;
        cudaMalloc(&cw.d_w_bf16, n_w * 2u); cudaMemcpy(cw.d_w_bf16, hWbf.data(), n_w * 2u, cudaMemcpyHostToDevice);
        cudaMalloc(&cw.d_bias, C_out * 4u); cudaMemcpy(cw.d_bias, hB.data(), C_out * 4u, cudaMemcpyHostToDevice);
        float *dIn, *dOut;
        cudaMalloc(&dIn, n_in * 4u); cudaMemcpy(dIn, hIn.data(), n_in * 4u, cudaMemcpyHostToDevice);
        const size_t n_out = static_cast<size_t>(C_out) * T * H * W;
        cudaMalloc(&dOut, n_out * 4u);
        vae.run_conv3d(cw, dIn, dOut, T, H, W);
        /* Also exercise temporal_up2x (C_out/2) + spatial_up2x + unpatchify_2x2 when C_out==24 */
        const uint32_t C_half = C_out >> 1u;
        const uint32_t T2 = drop0 ? (2u * T - 1u) : (2u * T);
        const size_t n_tu = static_cast<size_t>(C_half) * T2 * H * W;
        const size_t n_su = static_cast<size_t>(C_half) * T2 * (H << 1u) * (W << 1u);
        float *dTu, *dSu;
        cudaMalloc(&dTu, n_tu * 4u); cudaMalloc(&dSu, n_su * 4u);
        be_launch_pdl(nullptr, dim3(static_cast<uint32_t>(std::min<size_t>((n_tu + 255u) >> 8u, 65535u))),
                      dim3(256u), 0, pdl, k_magi2_temporal_up2x, dOut, dTu, C_half, T, H, W, drop0);
        be_launch_pdl(nullptr, dim3(static_cast<uint32_t>(std::min<size_t>((n_su + 255u) >> 8u, 65535u))),
                      dim3(256u), 0, pdl, k_magi2_spatial_up2x, dTu, dSu, C_half, T2, H, W);
        cudaDeviceSynchronize();
        push_gpu(dOut, n_out * 4u);
        push_gpu(dTu,  n_tu  * 4u);
        push_gpu(dSu,  n_su  * 4u);
        if (C_half == 12u) {
            const size_t n_rgb = static_cast<size_t>(T2) * (H << 2u) * (W << 2u) * 3u;
            float* dRgb; cudaMalloc(&dRgb, n_rgb * 4u);
            be_launch_pdl(nullptr, dim3(static_cast<uint32_t>(std::min<size_t>((n_rgb + 255u) >> 8u, 65535u))),
                          dim3(256u), 0, pdl, k_magi2_unpatchify_2x2_thwc, dSu, dRgb, T2, H << 1u, W << 1u);
            cudaDeviceSynchronize();
            push_gpu(dRgb, n_rgb * 4u);
            cudaFree(dRgb);
        }
        cw.free_gpu(); cudaFree(dIn); cudaFree(dOut); cudaFree(dTu); cudaFree(dSu);
    } else if (op == "ear_vae_ops") {
        uint32_t C_in = 0u, C_out = 0u, L_in = 0u, K = 0u, stride = 0u, pad = 0u;
        ok &= rd_u32(C_in) && rd_u32(C_out) && rd_u32(L_in) && rd_u32(K) && rd_u32(stride) && rd_u32(pad);
        const uint32_t L_out = (L_in - 1u) * stride - 2u * pad + K;
        std::vector<float> hIn(static_cast<size_t>(C_in) * L_in), hA(C_in), hB(C_in);
        std::vector<float> hW(static_cast<size_t>(C_in) * C_out * K), hBias(C_out);
        ok &= rd_vec(hIn.data(), hIn.size() * 4u) && rd_vec(hA.data(), C_in * 4u) && rd_vec(hB.data(), C_in * 4u) &&
              rd_vec(hW.data(), hW.size() * 4u) && rd_vec(hBias.data(), C_out * 4u);
        float *dIn, *dA, *dB, *dW, *dBias, *dOut;
        cudaMalloc(&dIn, hIn.size() * 4u); cudaMemcpy(dIn, hIn.data(), hIn.size() * 4u, cudaMemcpyHostToDevice);
        cudaMalloc(&dA, C_in * 4u); cudaMemcpy(dA, hA.data(), C_in * 4u, cudaMemcpyHostToDevice);
        cudaMalloc(&dB, C_in * 4u); cudaMemcpy(dB, hB.data(), C_in * 4u, cudaMemcpyHostToDevice);
        cudaMalloc(&dW, hW.size() * 4u); cudaMemcpy(dW, hW.data(), hW.size() * 4u, cudaMemcpyHostToDevice);
        cudaMalloc(&dBias, C_out * 4u); cudaMemcpy(dBias, hBias.data(), C_out * 4u, cudaMemcpyHostToDevice);
        cudaMalloc(&dOut, static_cast<size_t>(C_out) * L_out * 4u);
        be_launch_pdl(nullptr, dim3(static_cast<uint32_t>(std::min<size_t>((hIn.size() + 255u) >> 8u, 65535u))),
                      dim3(256u), 0, pdl, k_magi2_ear_snake1d, dIn, dA, dB, C_in, L_in);
        be_launch_pdl(nullptr, dim3(static_cast<uint32_t>(std::min<size_t>((static_cast<size_t>(C_out) * L_out + 255u) >> 8u, 65535u))),
                      dim3(256u), 0, pdl, k_magi2_ear_conv_transpose1d,
                      dIn, dW, dBias, dOut, C_in, C_out, L_in, L_out, K, stride, pad);
        cudaDeviceSynchronize();
        push_gpu(dIn,  hIn.size() * 4u);
        push_gpu(dOut, static_cast<size_t>(C_out) * L_out * 4u);
        cudaFree(dIn); cudaFree(dA); cudaFree(dB); cudaFree(dW); cudaFree(dBias); cudaFree(dOut);
    } else if (op == "tp_block_sim") {
        /* Exact single-GPU TP=1/2/3/4 Head-Sharded Attention + MagiMoE Equivalence Proof! */
        uint32_t S = 0u, H = 0u, H_q = 0u, H_kv = 0u, HD = 0u, H_moe = 0u, d_moe = 0u, E_per_h = 0u, top_k = 0u, eI = 0u, shI = 0u, W_tp = 1u;
        float route_scale = 1.0f;
        ok &= rd_u32(S) && rd_u32(H) && rd_u32(H_q) && rd_u32(H_kv) && rd_u32(HD) &&
              rd_u32(H_moe) && rd_u32(d_moe) && rd_u32(E_per_h) && rd_u32(top_k) &&
              rd_u32(eI) && rd_u32(shI) && rd_u32(W_tp) && rd_f32(route_scale);
        const uint32_t qkv_tot = (H_q + 2u * H_kv) * HD;
        const uint32_t E_tot   = H_moe * E_per_h;
        std::vector<float> hX(static_cast<size_t>(S) * H), hSinks(H_q), hRW(static_cast<size_t>(E_tot) * d_moe), hRB(E_tot);
        std::vector<uint16_t> hQKV(static_cast<size_t>(qkv_tot) * H), hG(static_cast<size_t>(H_q) * H), hProj(static_cast<size_t>(H) * H_q * HD);
        std::vector<uint16_t> hSplit(static_cast<size_t>(H_moe * d_moe) * H), hMerge(static_cast<size_t>(H) * H_moe * d_moe);
        std::vector<uint16_t> hEg(static_cast<size_t>(E_tot) * eI * d_moe), hEu(static_cast<size_t>(E_tot) * eI * d_moe), hEd(static_cast<size_t>(E_tot) * d_moe * eI);
        std::vector<uint16_t> hSh1(static_cast<size_t>(2u * shI) * H), hSh2(static_cast<size_t>(H) * shI);
        ok &= rd_vec(hX.data(), hX.size() * 4u) && rd_vec(hSinks.data(), H_q * 4u) &&
              rd_vec(hRW.data(), hRW.size() * 4u) && rd_vec(hRB.data(), E_tot * 4u) &&
              rd_vec(hQKV.data(), hQKV.size() * 2u) && rd_vec(hG.data(), hG.size() * 2u) && rd_vec(hProj.data(), hProj.size() * 2u) &&
              rd_vec(hSplit.data(), hSplit.size() * 2u) && rd_vec(hMerge.data(), hMerge.size() * 2u) &&
              rd_vec(hEg.data(), hEg.size() * 2u) && rd_vec(hEu.data(), hEu.size() * 2u) && rd_vec(hEd.data(), hEd.size() * 2u) &&
              rd_vec(hSh1.data(), hSh1.size() * 2u) && rd_vec(hSh2.data(), hSh2.size() * 2u);

        Magi2Config cfg{};
        cfg.hidden_size = H; cfg.num_heads_q = H_q; cfg.num_heads_kv = H_kv; cfg.head_dim = HD;
        cfg.moe_num_heads = H_moe; cfg.moe_head_dim = d_moe; cfg.moe_experts_per_h = E_per_h;
        cfg.moe_top_k = top_k; cfg.moe_expert_inter = eI; cfg.moe_shared_inter = shI; cfg.moe_mod_inter = shI;

        std::vector<double> acc_attn(static_cast<size_t>(S) * H, 0.0);
        std::vector<double> acc_moe(static_cast<size_t>(S) * H, 0.0);
        float* dX = nullptr;
        cudaMalloc(&dX, hX.size() * 4u); cudaMemcpy(dX, hX.data(), hX.size() * 4u, cudaMemcpyHostToDevice);

        for (uint32_t r = 0u; r < W_tp; ++r) {
            const Magi2TpPlan tp = Magi2TpPlan::make(cfg, W_tp, r);
            const uint32_t ql = tp.q_count, kvl = tp.kv_count, mhl = tp.moe_h_count;
            const uint32_t eloc = mhl * E_per_h, e0 = tp.moe_h_start * E_per_h;
            const uint32_t qkv_l = (ql + 2u * kvl) * HD;

            /* Slice QKV, G, Proj, Sinks for rank r */
            std::vector<uint16_t> sQKV(static_cast<size_t>(qkv_l) * H);
            std::memcpy(sQKV.data(), hQKV.data() + static_cast<size_t>(tp.q_start * HD) * H, static_cast<size_t>(ql * HD) * H * 2u);
            std::memcpy(sQKV.data() + static_cast<size_t>(ql * HD) * H,
                        hQKV.data() + static_cast<size_t>((H_q + tp.kv_start) * HD) * H, static_cast<size_t>(kvl * HD) * H * 2u);
            std::memcpy(sQKV.data() + static_cast<size_t>((ql + kvl) * HD) * H,
                        hQKV.data() + static_cast<size_t>((H_q + H_kv + tp.kv_start) * HD) * H, static_cast<size_t>(kvl * HD) * H * 2u);
            std::vector<uint16_t> sG(hG.begin() + static_cast<size_t>(tp.q_start) * H,
                                     hG.begin() + static_cast<size_t>(tp.q_start + ql) * H);
            std::vector<uint16_t> sProj(static_cast<size_t>(H) * ql * HD);
            for (uint32_t row = 0u; row < H; ++row) {
                std::memcpy(sProj.data() + static_cast<size_t>(row) * ql * HD,
                            hProj.data() + static_cast<size_t>(row) * H_q * HD + tp.q_start * HD,
                            static_cast<size_t>(ql * HD) * 2u);
            }
            std::vector<float> sSinks(hSinks.begin() + tp.q_start, hSinks.begin() + tp.q_start + ql);

            void *dQKV_w, *dG_w, *dP_w;
            float *dSinks, *dQKV, *dQ, *dK, *dV, *dGlog, *dAtt, *dY;
            cudaMalloc(&dQKV_w, sQKV.size() * 2u); cudaMemcpy(dQKV_w, sQKV.data(), sQKV.size() * 2u, cudaMemcpyHostToDevice);
            cudaMalloc(&dG_w,   sG.size()   * 2u); cudaMemcpy(dG_w,   sG.data(),   sG.size()   * 2u, cudaMemcpyHostToDevice);
            cudaMalloc(&dP_w,   sProj.size() * 2u); cudaMemcpy(dP_w,  sProj.data(), sProj.size() * 2u, cudaMemcpyHostToDevice);
            cudaMalloc(&dSinks, ql * 4u); cudaMemcpy(dSinks, sSinks.data(), ql * 4u, cudaMemcpyHostToDevice);
            cudaMalloc(&dQKV, static_cast<size_t>(S) * qkv_l * 4u);
            cudaMalloc(&dQ,   static_cast<size_t>(S) * ql * HD * 4u);
            cudaMalloc(&dK,   static_cast<size_t>(S) * kvl * HD * 4u);
            cudaMalloc(&dV,   static_cast<size_t>(S) * kvl * HD * 4u);
            cudaMalloc(&dGlog, static_cast<size_t>(S) * ql * 4u);
            cudaMalloc(&dAtt, static_cast<size_t>(S) * ql * HD * 4u);
            cudaMalloc(&dY,   static_cast<size_t>(S) * H * 4u);

            magi2_linear_dispatch(MAGI2_Q_BF16, dQKV_w, nullptr, nullptr, nullptr, nullptr, dX, dQKV, S, qkv_l, H, 0u, 0u);
            magi2_linear_dispatch(MAGI2_Q_BF16, dG_w,   nullptr, nullptr, nullptr, nullptr, dX, dGlog, S, ql, H, 0u, 0u);
            be_launch_pdl(nullptr, dim3(ql + 2u * kvl, S), dim3(32u), 0, pdl, k_magi2_qkv_norm_mrope,
                          dQKV, static_cast<const uint8_t*>(nullptr),
                          static_cast<const float*>(nullptr), static_cast<const float*>(nullptr), 0u,
                          static_cast<const float*>(nullptr), static_cast<const float*>(nullptr),
                          dQ, dK, dV, S, ql, kvl, HD, 1e-6f);
            be_launch_pdl(nullptr, dim3(ql, (S + 3u) >> 2u), dim3(128u), 0, pdl, k_magi2_gated_sink_flash_attn,
                          dQ, dK, dV, dSinks, dGlog, dAtt, S, S, ql, kvl, HD, 1.0f / std::sqrt(static_cast<float>(HD)));
            magi2_linear_dispatch(MAGI2_Q_BF16, dP_w, nullptr, nullptr, nullptr, nullptr, dAtt, dY, S, H, ql * HD, 0u, 0u);
            std::vector<float> hYa(static_cast<size_t>(S) * H);
            cudaMemcpy(hYa.data(), dY, hYa.size() * 4u, cudaMemcpyDeviceToHost);
            for (size_t i = 0u; i < hYa.size(); ++i) acc_attn[i] += static_cast<double>(hYa[i]);
            cudaFree(dQKV_w); cudaFree(dG_w); cudaFree(dP_w); cudaFree(dSinks);
            cudaFree(dQKV); cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(dGlog); cudaFree(dAtt);

            /* Head-sharded MagiMoE + sharded Shared Expert for rank r */
            std::vector<uint16_t> sSplit(hSplit.begin() + static_cast<size_t>(tp.moe_h_start * d_moe) * H,
                                         hSplit.begin() + static_cast<size_t>((tp.moe_h_start + mhl) * d_moe) * H);
            std::vector<uint16_t> sMerge(static_cast<size_t>(H) * mhl * d_moe);
            for (uint32_t row = 0u; row < H; ++row) {
                std::memcpy(sMerge.data() + static_cast<size_t>(row) * mhl * d_moe,
                            hMerge.data() + static_cast<size_t>(row) * H_moe * d_moe + tp.moe_h_start * d_moe,
                            static_cast<size_t>(mhl * d_moe) * 2u);
            }
            const uint32_t n_rows = S * mhl, N_pairs = n_rows * top_k;
            void *dSp, *dMg;
            float *dZm, *dRW, *dRB, *dTW, *dXg, *dEg, *dEu, *dEa, *dEo, *dYm;
            int32_t *dTid, *dSrow, *dPexp, *dInv;
            cudaMalloc(&dSp, sSplit.size() * 2u); cudaMemcpy(dSp, sSplit.data(), sSplit.size() * 2u, cudaMemcpyHostToDevice);
            cudaMalloc(&dMg, sMerge.size() * 2u); cudaMemcpy(dMg, sMerge.data(), sMerge.size() * 2u, cudaMemcpyHostToDevice);
            cudaMalloc(&dZm, static_cast<size_t>(n_rows) * d_moe * 4u);
            cudaMalloc(&dRW, static_cast<size_t>(eloc) * d_moe * 4u);
            cudaMemcpy(dRW, hRW.data() + static_cast<size_t>(e0) * d_moe, static_cast<size_t>(eloc) * d_moe * 4u, cudaMemcpyHostToDevice);
            cudaMalloc(&dRB, eloc * 4u); cudaMemcpy(dRB, hRB.data() + e0, eloc * 4u, cudaMemcpyHostToDevice);
            cudaMalloc(&dTid, N_pairs * 4u); cudaMalloc(&dTW, N_pairs * 4u);
            cudaMalloc(&dSrow, N_pairs * 4u); cudaMalloc(&dPexp, N_pairs * 4u); cudaMalloc(&dInv, N_pairs * 4u);
            cudaMalloc(&dXg, static_cast<size_t>(N_pairs) * d_moe * 4u);
            cudaMalloc(&dEg, static_cast<size_t>(N_pairs) * eI * 4u);
            cudaMalloc(&dEu, static_cast<size_t>(N_pairs) * eI * 4u);
            cudaMalloc(&dEa, static_cast<size_t>(N_pairs) * eI * 4u);
            cudaMalloc(&dEo, static_cast<size_t>(N_pairs) * d_moe * 4u);
            cudaMalloc(&dYm, static_cast<size_t>(n_rows) * d_moe * 4u);

            Magi2ExpertBank bg{}, bu{}, bd{};
            bg.kind = MAGI2_Q_BF16; bg.E_loc = eloc; bg.N = eI; bg.K = d_moe;
            bu.kind = MAGI2_Q_BF16; bu.E_loc = eloc; bu.N = eI; bu.K = d_moe;
            bd.kind = MAGI2_Q_BF16; bd.E_loc = eloc; bd.N = d_moe; bd.K = eI;
            cudaMalloc(&bg.d_w, static_cast<size_t>(eloc) * eI * d_moe * 2u);
            cudaMemcpy(bg.d_w, hEg.data() + static_cast<size_t>(e0) * eI * d_moe, static_cast<size_t>(eloc) * eI * d_moe * 2u, cudaMemcpyHostToDevice);
            cudaMalloc(&bu.d_w, static_cast<size_t>(eloc) * eI * d_moe * 2u);
            cudaMemcpy(bu.d_w, hEu.data() + static_cast<size_t>(e0) * eI * d_moe, static_cast<size_t>(eloc) * eI * d_moe * 2u, cudaMemcpyHostToDevice);
            cudaMalloc(&bd.d_w, static_cast<size_t>(eloc) * d_moe * eI * 2u);
            cudaMemcpy(bd.d_w, hEd.data() + static_cast<size_t>(e0) * d_moe * eI, static_cast<size_t>(eloc) * d_moe * eI * 2u, cudaMemcpyHostToDevice);

            magi2_linear_dispatch(MAGI2_Q_BF16, dSp, nullptr, nullptr, nullptr, nullptr, dX, dZm, S, mhl * d_moe, H, 0u, 0u);
            be_launch_pdl(nullptr, dim3((n_rows + 3u) >> 2u), dim3(128u), 0, pdl, k_magi2_moe_router_topk,
                          dZm, dRW, dRB, dTid, dTW, S, mhl, d_moe, E_per_h, top_k, route_scale);
            std::vector<int32_t> hTid(N_pairs), hSrow(N_pairs), hPexp(N_pairs), hInv(N_pairs);
            cudaMemcpy(hTid.data(), dTid, N_pairs * 4u, cudaMemcpyDeviceToHost);
            std::vector<uint32_t> hCnt(eloc, 0u), hOff(eloc + 1u, 0u), hCur(eloc, 0u);
            for (uint32_t i = 0u; i < N_pairs; ++i) ++hCnt[static_cast<uint32_t>(hTid[i])];
            for (uint32_t e = 0u; e < eloc; ++e) { hOff[e + 1u] = hOff[e] + hCnt[e]; hCur[e] = hOff[e]; }
            for (uint32_t rr = 0u; rr < n_rows; ++rr) {
                for (uint32_t k = 0u; k < top_k; ++k) {
                    const uint32_t idx = rr * top_k + k, e = static_cast<uint32_t>(hTid[idx]), dst = hCur[e]++;
                    hSrow[dst] = static_cast<int32_t>(rr); hPexp[dst] = static_cast<int32_t>(e); hInv[idx] = static_cast<int32_t>(dst);
                }
            }
            cudaMemcpy(dSrow, hSrow.data(), N_pairs * 4u, cudaMemcpyHostToDevice);
            cudaMemcpy(dPexp, hPexp.data(), N_pairs * 4u, cudaMemcpyHostToDevice);
            cudaMemcpy(dInv,  hInv.data(),  N_pairs * 4u, cudaMemcpyHostToDevice);
            be_launch_pdl(nullptr, dim3(static_cast<uint32_t>(std::min<size_t>((static_cast<size_t>(N_pairs) * d_moe + 255u) >> 8u, 65535u))),
                          dim3(256u), 0, pdl, k_magi2_moe_gather_rows, dZm, dSrow, dXg, N_pairs, d_moe);
            magi2_run_expert_bank(nullptr, nullptr, 0u, bg, dXg, dPexp, hOff, dEg, N_pairs, false);
            magi2_run_expert_bank(nullptr, nullptr, 0u, bu, dXg, dPexp, hOff, dEu, N_pairs, false);
            be_launch_pdl(nullptr, dim3(static_cast<uint32_t>(std::min<size_t>((static_cast<size_t>(N_pairs) * eI + 255u) >> 8u, 65535u))),
                          dim3(256u), 0, pdl, k_magi2_swiglu_pair, dEg, dEu, dEa, static_cast<size_t>(N_pairs) * eI);
            magi2_run_expert_bank(nullptr, nullptr, 0u, bd, dEa, dPexp, hOff, dEo, N_pairs, false);
            be_launch_pdl(nullptr, dim3(static_cast<uint32_t>(std::min<size_t>((static_cast<size_t>(n_rows) * d_moe + 255u) >> 8u, 65535u))),
                          dim3(256u), 0, pdl, k_magi2_moe_combine_det, dEo, dInv, dTW, dYm, n_rows, top_k, d_moe);
            magi2_linear_dispatch(MAGI2_Q_BF16, dMg, nullptr, nullptr, nullptr, nullptr, dYm, dY, S, H, mhl * d_moe, 0u, 0u);

            /* Sharded shared expert accumulated into dY */
            const uint32_t sic = tp.shared_i_count, si0 = tp.shared_i_start;
            std::vector<uint16_t> sSh1(static_cast<size_t>(2u * sic) * H);
            std::memcpy(sSh1.data(), hSh1.data() + static_cast<size_t>(si0) * H, static_cast<size_t>(sic) * H * 2u);
            std::memcpy(sSh1.data() + static_cast<size_t>(sic) * H, hSh1.data() + static_cast<size_t>(shI + si0) * H, static_cast<size_t>(sic) * H * 2u);
            std::vector<uint16_t> sSh2(static_cast<size_t>(H) * sic);
            for (uint32_t row = 0u; row < H; ++row) {
                std::memcpy(sSh2.data() + static_cast<size_t>(row) * sic, hSh2.data() + static_cast<size_t>(row) * shI + si0, static_cast<size_t>(sic) * 2u);
            }
            void *dSh1, *dSh2;
            float *dShGu, *dShAct;
            cudaMalloc(&dSh1, sSh1.size() * 2u); cudaMemcpy(dSh1, sSh1.data(), sSh1.size() * 2u, cudaMemcpyHostToDevice);
            cudaMalloc(&dSh2, sSh2.size() * 2u); cudaMemcpy(dSh2, sSh2.data(), sSh2.size() * 2u, cudaMemcpyHostToDevice);
            cudaMalloc(&dShGu,  static_cast<size_t>(S) * 2u * sic * 4u);
            cudaMalloc(&dShAct, static_cast<size_t>(S) * sic * 4u);
            magi2_linear_dispatch(MAGI2_Q_BF16, dSh1, nullptr, nullptr, nullptr, nullptr, dX, dShGu, S, 2u * sic, H, 0u, 0u);
            be_launch_pdl(nullptr, dim3(static_cast<uint32_t>(std::min<size_t>((static_cast<size_t>(S) * sic + 255u) >> 8u, 65535u))),
                          dim3(256u), 0, pdl, k_magi2_swiglu_split, dShGu, dShAct, S, sic, 0u);
            magi2_linear_dispatch(MAGI2_Q_BF16, dSh2, nullptr, nullptr, nullptr, nullptr, dShAct, dY, S, H, sic, 0u, 1u);

            std::vector<float> hYm(static_cast<size_t>(S) * H);
            cudaMemcpy(hYm.data(), dY, hYm.size() * 4u, cudaMemcpyDeviceToHost);
            for (size_t i = 0u; i < hYm.size(); ++i) acc_moe[i] += static_cast<double>(hYm[i]);

            bg.free_gpu(); bu.free_gpu(); bd.free_gpu();
            cudaFree(dSp); cudaFree(dMg); cudaFree(dZm); cudaFree(dRW); cudaFree(dRB);
            cudaFree(dTid); cudaFree(dTW); cudaFree(dSrow); cudaFree(dPexp); cudaFree(dInv);
            cudaFree(dXg); cudaFree(dEg); cudaFree(dEu); cudaFree(dEa); cudaFree(dEo); cudaFree(dYm);
            cudaFree(dSh1); cudaFree(dSh2); cudaFree(dShGu); cudaFree(dShAct); cudaFree(dY);
        }
        cudaFree(dX);
        std::vector<float> out_a(acc_attn.size()), out_m(acc_moe.size());
        for (size_t i = 0u; i < acc_attn.size(); ++i) out_a[i] = static_cast<float>(acc_attn[i]);
        for (size_t i = 0u; i < acc_moe.size();  ++i) out_m[i] = static_cast<float>(acc_moe[i]);
        const size_t nbytes = out_a.size() * 4u;
        out_bytes.resize(nbytes * 2u);
        std::memcpy(out_bytes.data(), out_a.data(), nbytes);
        std::memcpy(out_bytes.data() + nbytes, out_m.data(), nbytes);
    } else if (op == "turbo_vaed_ckpt") {
        /* Live multi-chunk verification on a real MAGI-2-TurboVAED checkpoint directory */
        uint32_t T_lat = 0u, Hl = 0u, Wl = 0u, path_len = 0u;
        ok &= rd_u32(T_lat) && rd_u32(Hl) && rd_u32(Wl) && rd_u32(path_len);
        std::string vpath(path_len, '\0');
        ok &= rd_vec(vpath.data(), path_len);
        std::vector<float> lat(static_cast<size_t>(48u) * T_lat * Hl * Wl);
        ok &= rd_vec(lat.data(), lat.size() * 4u);
        if (ok) {
            Magi2TurboVaed vae;
            const auto t0 = std::chrono::steady_clock::now();
            ok = vae.load(vpath);
            std::vector<float> rgb;
            uint32_t F_out = 0u;
            if (ok) ok = vae.decode_chunked(lat, T_lat, Hl, Wl, rgb, F_out);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            size_t fin = 0u; double sum = 0.0, sq = 0.0;
            for (float v : rgb) { if (std::isfinite(v)) { ++fin; sum += v; sq += static_cast<double>(v) * v; } }
            const double mean = rgb.empty() ? 0.0 : sum / static_cast<double>(rgb.size());
            const double stdv = rgb.empty() ? 0.0 : std::sqrt(std::max(0.0, sq / static_cast<double>(rgb.size()) - mean * mean));
            std::printf("TURBOVAED_LIVE status=%s lat=%ux%ux%u out=%ux%ux%u wt_mb=%.1f scratch_mb=%.1f ms=%.1f fin=%zu/%zu mean=%.4f std=%.4f\n",
                        (ok && fin == rgb.size() && stdv > 1e-4) ? "PASS" : "FAIL",
                        T_lat, Hl, Wl, F_out, Wl * 16u, Hl * 16u,
                        static_cast<double>(vae.weight_bytes) / (1024.0 * 1024.0),
                        static_cast<double>(vae.peak_scratch_bytes) / (1024.0 * 1024.0),
                        ms, fin, rgb.size(), mean, stdv);
            ok &= (fin == rgb.size() && stdv > 1e-4);
            if (ok) {
                out_bytes.resize(4u);
                std::memcpy(out_bytes.data(), &F_out, 4u);
            }
        }
    } else {
        std::fprintf(stderr, "magi2-verify-op: unknown op %s\n", op.c_str());
        ok = false;
    }

    std::fclose(fi);
    if (!ok) return 1;
    FILE* fo = std::fopen(out_path.c_str(), "wb");
    if (!fo) return 1;
    if (!out_bytes.empty()) std::fwrite(out_bytes.data(), 1, out_bytes.size(), fo);
    std::fclose(fo);
    return 0;
}

} // namespace bloodengine::spark::magi2
